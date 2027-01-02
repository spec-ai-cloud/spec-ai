//! Tolerant, prefix-cache-preserving OpenAI-compatible HTTP transport
//! (Groq, OpenAI, MLX, LM Studio, vLLM).

use super::{
    ChatMessage, GenerationParams, LlmCompletion, LlmTransport, TokenCounts, ToolCallSpec,
    ToolChoicePolicy, ToolFailure, ToolSpec, TransportError, split_think_tags,
};
use crate::config::EndpointConfig;
use anyhow::{Context, anyhow};
use async_trait::async_trait;
use serde_json::{Value, json};
use std::time::Duration;

pub struct OpenAiCompatTransport {
    client: reqwest::Client,
    base_url: String,
    api_key: String,
}

impl OpenAiCompatTransport {
    pub fn from_endpoint(cfg: &EndpointConfig) -> anyhow::Result<Self> {
        let api_key = std::env::var(&cfg.api_key_env).unwrap_or_default();
        Self::new(
            cfg.base_url.clone(),
            api_key,
            Duration::from_secs(cfg.request_timeout_secs.max(5)),
        )
    }

    pub fn new(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        timeout: Duration,
    ) -> anyhow::Result<Self> {
        let client = reqwest::Client::builder()
            .timeout(timeout)
            .build()
            .context("Failed to construct OpenAI-compatible HTTP client")?;
        Ok(Self {
            client,
            base_url: base_url.into().trim_end_matches('/').to_string(),
            api_key: api_key.into(),
        })
    }

    /// Construct the exact JSON body sent to `/chat/completions`.
    /// Exposed publicly so bounded tests can verify wire-level projection without network calls.
    pub fn build_payload(
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        params: &GenerationParams,
    ) -> Value {
        let wire_messages: Vec<Value> = messages
            .iter()
            .map(|m| match m {
                ChatMessage::System { content } => json!({
                    "role": "system",
                    "content": content,
                }),
                ChatMessage::User { content } => json!({
                    "role": "user",
                    "content": content,
                }),
                ChatMessage::Assistant {
                    content,
                    tool_calls,
                    ..
                } => {
                    if tool_calls.is_empty() {
                        json!({
                            "role": "assistant",
                            "content": content,
                        })
                    } else {
                        let calls: Vec<Value> = tool_calls
                            .iter()
                            .map(|tc| {
                                json!({
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.name,
                                        "arguments": serde_json::to_string(&tc.arguments)
                                            .unwrap_or_else(|_| "{}".to_string()),
                                    }
                                })
                            })
                            .collect();
                        json!({
                            "role": "assistant",
                            "content": if content.is_empty() { Value::Null } else { Value::String(content.clone()) },
                            "tool_calls": calls,
                        })
                    }
                },
                ChatMessage::Tool {
                    tool_call_id,
                    content,
                    ..
                } => json!({
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": content,
                }),
            })
            .collect();

        let mut body = json!({
            "model": params.model,
            "messages": wire_messages,
            "max_completion_tokens": params.max_output_tokens,
        });

        if !model_omits_temperature(&params.model) {
            body["temperature"] = json!(params.temperature);
        }

        if params.send_reasoning_effort && model_supports_reasoning_effort(&params.model) {
            body["reasoning_effort"] = json!(params.effort.as_str());
        }

        if let Some(ref cache_key) = params.prompt_cache_key
            && !cache_key.is_empty()
        {
            body["prompt_cache_key"] = json!(cache_key);
        }

        if !tools.is_empty() {
            let wire_tools: Vec<Value> = tools
                .iter()
                .map(|t| {
                    json!({
                        "type": "function",
                        "function": {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters,
                        }
                    })
                })
                .collect();
            body["tools"] = Value::Array(wire_tools);
            body["tool_choice"] = match &params.tool_choice {
                ToolChoicePolicy::Auto => json!("auto"),
                ToolChoicePolicy::None => json!("none"),
                ToolChoicePolicy::Required => json!("required"),
                ToolChoicePolicy::Function(name) => json!({
                    "type": "function",
                    "function": { "name": name }
                }),
            };
        }

        body
    }
}

fn classify_rejection(error: &Value) -> ToolFailure {
    let generation = &error["failed_generation"];
    let reason = format!(
        "{} {}",
        error["message"].as_str().unwrap_or_default(),
        generation["reason"].as_str().unwrap_or_default()
    )
    .to_ascii_lowercase();
    if reason.contains("not in request.tools")
        || reason.contains("unknown tool")
        || reason.contains("not in the request.tools")
    {
        return ToolFailure::Undeclared;
    }
    if reason.contains("json") {
        // Groq may return an incomplete JSON string. Inspect only its leading
        // tool name, never execute or echo any rejected arguments.
        let shell = generation["name"].as_str() == Some("shell")
            || generation.as_str().is_some_and(|raw| {
                raw.split_once(':').is_some_and(|(key, value)| {
                    key.trim()
                        .strip_prefix('{')
                        .is_some_and(|k| k.trim() == "\"name\"")
                        && value.trim_start().starts_with("\"shell\"")
                })
            });
        return if shell {
            ToolFailure::ShellJson
        } else {
            ToolFailure::ArgumentJson
        };
    }
    ToolFailure::Validation
}

#[async_trait]
impl LlmTransport for OpenAiCompatTransport {
    async fn complete(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        params: &GenerationParams,
        _step_index: usize,
        _delegation_depth: usize,
    ) -> std::result::Result<LlmCompletion, TransportError> {
        let url = format!("{}/chat/completions", self.base_url);
        let mut payload = Self::build_payload(messages, tools, params);
        // Groq validates top-level body fields strictly and routes via headers/implicit prefix;
        // keep `prompt_cache_key` in the JSON body for OpenAI / vLLM / SGLang / LiteLLM while
        // always forwarding `x-prompt-cache-key` as an HTTP affinity header.
        if self.base_url.to_ascii_lowercase().contains("api.groq.com")
            && let Some(obj) = payload.as_object_mut()
        {
            obj.remove("prompt_cache_key");
        }

        let mut req = self
            .client
            .post(&url)
            .header("content-type", "application/json");
        if let Some(ref cache_key) = params.prompt_cache_key
            && !cache_key.is_empty()
        {
            req = req.header("x-prompt-cache-key", cache_key.as_str());
        }
        let mut req = req.json(&payload);
        if !self.api_key.is_empty() {
            req = req.bearer_auth(&self.api_key);
        }

        let resp = req.send().await.map_err(|e| {
            TransportError::Other(anyhow::Error::new(e).context("Model HTTP request failed"))
        })?;
        let status = resp.status().as_u16();
        let raw_text = resp.text().await.map_err(|e| {
            TransportError::Other(anyhow::Error::new(e).context("Failed reading response body"))
        })?;

        if !(200..300).contains(&status) {
            if status == 400
                && let Ok(err_json) = serde_json::from_str::<Value>(&raw_text)
                && err_json["error"]["code"].as_str() == Some("tool_use_failed")
            {
                return Err(classify_rejection(&err_json["error"]).into());
            }
            return Err(TransportError::Http {
                status,
                message: raw_text,
            });
        }

        parse_completion_json(&raw_text, &params.model)
    }

    fn system_name(&self) -> &str {
        "openai_compat"
    }
}

pub fn parse_completion_json(
    raw_text: &str,
    fallback_model: &str,
) -> std::result::Result<LlmCompletion, TransportError> {
    let val: Value = serde_json::from_str(raw_text)
        .map_err(|e| TransportError::Other(anyhow!("Invalid completion JSON: {e}")))?;

    let model = val["model"].as_str().unwrap_or(fallback_model).to_string();
    let choice = val["choices"]
        .as_array()
        .and_then(|c| c.first())
        .ok_or_else(|| TransportError::Other(anyhow!("No choices in completion response")))?;

    let finish_reason = choice["finish_reason"]
        .as_str()
        .unwrap_or("stop")
        .to_string();
    let msg = &choice["message"];
    let raw_content = msg["content"].as_str().unwrap_or("");
    let explicit_reasoning = msg["reasoning"]
        .as_str()
        .or_else(|| msg["reasoning_content"].as_str())
        .map(str::to_string)
        .filter(|s| !s.is_empty());

    let (tag_reasoning, clean_content) = split_think_tags(raw_content);
    let reasoning = explicit_reasoning.or(tag_reasoning);

    let mut tool_calls = Vec::new();
    if let Some(arr) = msg["tool_calls"].as_array() {
        for (idx, item) in arr.iter().enumerate() {
            let id = item["id"]
                .as_str()
                .map(str::to_string)
                .unwrap_or_else(|| format!("call_{idx}"));
            let name = item["function"]["name"]
                .as_str()
                .filter(|name| !name.trim().is_empty())
                .ok_or(ToolFailure::LocalArguments)?;
            let arguments: Value = match &item["function"]["arguments"] {
                Value::String(raw) => {
                    serde_json::from_str(raw).map_err(|_| ToolFailure::LocalArguments)?
                },
                object @ Value::Object(_) => object.clone(),
                _ => return Err(ToolFailure::LocalArguments.into()),
            };
            if !arguments.is_object() {
                return Err(ToolFailure::LocalArguments.into());
            }
            tool_calls.push(ToolCallSpec {
                id,
                name: name.to_string(),
                arguments,
            });
        }
    }

    let usage_obj = &val["usage"];
    let prompt_tokens = usage_obj["prompt_tokens"].as_u64().unwrap_or(0) as u32;
    let completion_tokens = usage_obj["completion_tokens"].as_u64().unwrap_or(0) as u32;
    let total_tokens = usage_obj["total_tokens"]
        .as_u64()
        .unwrap_or(u64::from(prompt_tokens + completion_tokens)) as u32;
    let cached_tokens = usage_obj["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or(0) as u32;

    Ok(LlmCompletion {
        model,
        content: clean_content,
        reasoning,
        tool_calls,
        finish_reason,
        usage: TokenCounts {
            prompt_tokens,
            completion_tokens,
            total_tokens,
            cached_tokens,
            reasoning_tokens: usage_obj["completion_tokens_details"]["reasoning_tokens"]
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n <= completion_tokens),
        },
    })
}

fn model_omits_temperature(model: &str) -> bool {
    let m = model.to_ascii_lowercase();
    let base = m.rsplit('/').next().unwrap_or(&m);
    base.starts_with("gpt-5")
        || base.starts_with("o1")
        || base.starts_with("o3")
        || base.starts_with("o4")
}

fn model_supports_reasoning_effort(model: &str) -> bool {
    let m = model.to_ascii_lowercase();
    m.contains("gpt-oss")
        || m.contains("gpt-5")
        || m.contains("o1")
        || m.contains("o3")
        || m.contains("o4")
        || m.contains("qwq")
        || m.contains("deepseek-r1")
}

#[cfg(test)]
mod tests {
    #[test]
    fn provider_rejections_are_classified_without_recording_generated_code() {
        for (error, expected) in [
            (
                json!({"message":"Failed to parse tool call arguments as JSON",
                    "failed_generation":r#"{"name": "shell", "arguments": {"command":"private"]}"#}),
                ToolFailure::ShellJson,
            ),
            (
                json!({"message":"attempted to call tool 'private' which was not in request.tools"}),
                ToolFailure::Undeclared,
            ),
            (
                json!({"failed_generation":{"reason":"Arguments are not valid JSON",
                    "attempted_arguments":"private"}}),
                ToolFailure::ArgumentJson,
            ),
            (json!({"message":"invalid schema"}), ToolFailure::Validation),
        ] {
            let reason = classify_rejection(&error);
            assert_eq!(reason, expected);
            let recorded = crate::RecordedTransportError::from_transport_error(&reason.into());
            assert!(
                !serde_json::to_string(&recorded)
                    .unwrap()
                    .contains("private")
            );
            assert!(
                matches!(recorded.into_transport_error(), TransportError::ToolCall(r) if r == expected)
            );
        }
    }

    #[test]
    fn local_argument_parse_failures_are_distinct_from_provider_rejections() {
        let payload = json!({"choices":[{"message":{"tool_calls":[{"function":{
            "name":"shell", "arguments":"{invalid"
        }}]}}]});
        assert!(matches!(
            parse_completion_json(&payload.to_string(), "test"),
            Err(TransportError::ToolCall(ToolFailure::LocalArguments))
        ));
    }

    #[test]
    fn reasoning_usage_is_optional_and_already_included_in_output() {
        let usage = |count: serde_json::Value| {
            let raw = serde_json::json!({
                "choices":[{"message":{"content":"ok"}}],
                "usage":{"prompt_tokens":734,"completion_tokens":53,
                    "completion_tokens_details":{"reasoning_tokens":count}}
            });
            super::parse_completion_json(&raw.to_string(), "test")
                .unwrap()
                .usage
        };
        let mut sum = super::TokenCounts::default();
        sum.accumulate(usage(30.into()));
        assert_eq!(sum.total_tokens, 787);
        assert_eq!(sum.reasoning_tokens, Some(30));
        assert_eq!(usage(0.into()).reasoning_tokens, Some(0));
        assert_eq!(usage(54.into()).reasoning_tokens, None);
        sum.accumulate(usage(serde_json::Value::Null));
        assert_eq!(sum.reasoning_tokens, None);
    }

    use super::*;
    use tokio::{io::AsyncReadExt, net::TcpListener};

    #[tokio::test]
    async fn https_provider_starts_a_tls_handshake() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("https://{}", listener.local_addr().unwrap());
        let transport = OpenAiCompatTransport::new(&url, "", Duration::from_secs(5)).unwrap();
        let request = transport.client.post(url).send();
        let handshake = async {
            let (mut socket, _) = listener.accept().await.unwrap();
            // TLS handshake record. No external connection or provider key is needed.
            assert_eq!(socket.read_u8().await.unwrap(), 0x16);
        };
        tokio::select! {
            result = request => panic!("Request ended before the TLS handshake: {result:?}"),
            () = handshake => {}
        }
    }
}
