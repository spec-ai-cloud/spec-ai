//! Message-native LLM transport abstraction for `spec-ai-next`.
//!
//! Preserves true multi-turn `ChatMessage` structure (`system`, `user`, `assistant`
//! with structured `tool_calls`, and `tool` responses) so append-only tool loops
//! retain 100% provider KV prefix-cache hits on every step.

pub mod cache_meter;
pub mod cassette;
pub mod failover;
pub mod openai_compat;
pub mod scripted;
pub mod streaming;

pub use cache_meter::{KvCacheTelemetry, KvPrefixCacheMeter, pct as cache_hit_pct};
pub use cassette::{
    CASSETTE_SCHEMA_VERSION, CassetteData, CassetteEntry, CassetteMode, CassetteTransport,
    ParameterDrift, RecordedTransportError,
};
pub use failover::QuotaFailoverTransport;
pub use openai_compat::OpenAiCompatTransport;
pub use scripted::{RecordedTransportCall, ScriptedCallContext, ScriptedStep, ScriptedTransport};
pub use streaming::{
    ScriptedSseTransport, StreamChunk, StreamDirective, StreamHealthMonitor, StreamHealthTrace,
    build_gemini_contents_payload, debug_stream_spin_tripwire,
};

use crate::config::ReasoningEffort;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallSpec {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "lowercase")]
pub enum ChatMessage {
    System {
        content: String,
    },
    User {
        content: String,
    },
    Assistant {
        #[serde(default)]
        content: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reasoning: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        tool_calls: Vec<ToolCallSpec>,
    },
    Tool {
        tool_call_id: String,
        name: String,
        content: String,
    },
}

impl ChatMessage {
    pub fn approx_bytes(&self) -> usize {
        match self {
            Self::System { content } | Self::User { content } => content.len() + 16,
            Self::Assistant {
                content,
                reasoning,
                tool_calls,
            } => {
                content.len()
                    + reasoning.as_ref().map_or(0, String::len)
                    + tool_calls
                        .iter()
                        .map(|tc| tc.name.len() + tc.arguments.to_string().len() + 24)
                        .sum::<usize>()
                    + 16
            },
            Self::Tool { name, content, .. } => name.len() + content.len() + 32,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoicePolicy {
    #[default]
    Auto,
    None,
    Required,
    Function(String),
}

/// Per-step inference parameters projected by `L3StepPolicy`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerationParams {
    pub model: String,
    pub effort: ReasoningEffort,
    pub temperature: f32,
    pub max_output_tokens: u32,
    pub tool_choice: ToolChoicePolicy,
    pub send_reasoning_effort: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_key: Option<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenCounts {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    pub cached_tokens: u32,
    /// Provider-reported subset of completion tokens. Missing is distinct from zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_tokens: Option<u32>,
}

impl TokenCounts {
    pub fn accumulate(&mut self, other: TokenCounts) {
        self.reasoning_tokens = match (self.reasoning_tokens, other.reasoning_tokens) {
            (Some(a), Some(b)) => Some(a.saturating_add(b)),
            (a, None) if other.completion_tokens == 0 => a,
            (None, b) if self.completion_tokens == 0 => b,
            _ => None,
        };
        self.prompt_tokens = self.prompt_tokens.saturating_add(other.prompt_tokens);
        self.completion_tokens = self
            .completion_tokens
            .saturating_add(other.completion_tokens);
        self.total_tokens = self.total_tokens.saturating_add(other.total_tokens);
        self.cached_tokens = self.cached_tokens.saturating_add(other.cached_tokens);
    }

    pub fn cache_hit_pct(&self) -> f32 {
        cache_hit_pct(
            self.cached_tokens.min(self.prompt_tokens),
            self.prompt_tokens,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmCompletion {
    pub model: String,
    pub content: String,
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ToolCallSpec>,
    pub finish_reason: String,
    pub usage: TokenCounts,
}

impl LlmCompletion {
    pub fn is_length_truncated(&self) -> bool {
        let r = self.finish_reason.trim().to_ascii_lowercase();
        r == "length" || r == "max_tokens" || r == "spin_aborted"
    }

    pub fn is_empty_length_truncation(&self) -> bool {
        self.is_length_truncated() && self.content.trim().is_empty() && self.tool_calls.is_empty()
    }
}

/// Safe to expose to the monitor and record in cassettes. Never retain generated arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
#[serde(rename_all = "snake_case")]
pub enum ToolFailure {
    #[error("Provider rejected an undeclared tool")]
    Undeclared,
    #[error("Provider rejected malformed shell JSON")]
    ShellJson,
    #[error("Provider rejected malformed argument JSON")]
    ArgumentJson,
    #[error("Provider rejected the tool schema or call")]
    Validation,
    #[error("Local parser rejected invalid tool arguments")]
    LocalArguments,
}

#[derive(Debug, thiserror::Error)]
pub enum TransportError {
    #[error("provider rejected tool call JSON/schema (tool_use_failed): {message}")]
    ToolUseFailed { message: String },
    #[error("{0}")]
    ToolCall(#[from] ToolFailure),
    #[error("LLM HTTP error ({status}): {message}")]
    Http { status: u16, message: String },
    #[error("LLM transport failure: {0}")]
    Other(#[from] anyhow::Error),
}

impl TransportError {
    /// Safe for the chat UI and local logs. Provider bodies can contain prompts or credentials.
    pub fn public_summary(&self) -> String {
        match self {
            Self::Http {status,..} => {
                let cause = match status {
                    401 | 403 => "Check the API key and model access.",
                    404 => "Check the provider URL and model ID.",
                    429 => "Check the provider rate limit and quota.",
                    500..=599 => "Provider unavailable. Try again later.",
                    _ => "The provider rejected the request.",
                };
                format!("Provider HTTP {status}. {cause}")
            },
            Self::ToolCall(reason) => reason.to_string(),
            Self::ToolUseFailed {..} => "The provider rejected a tool call.".into(),
            Self::Other(err) => match err.downcast_ref::<reqwest::Error>() {
                Some(e) if e.is_timeout() => "Model request timed out.",
                Some(e) if e.is_connect() => "Could not connect to the provider. Check network access, TLS and the provider URL.",
                Some(_) => "Could not send the request or read the provider response.",
                None => "The model transport could not process the response.",
            }.into(),
        }
    }

    pub const fn is_tool_use_failed(&self) -> bool {
        matches!(self, Self::ToolUseFailed { .. } | Self::ToolCall(_))
    }

    /// Returns `true` when the error indicates rate-limiting, billing/quota exhaustion, or
    /// provider overload warranting automatic failover to a secondary model/transport.
    pub fn is_quota_exhausted(&self) -> bool {
        match self {
            Self::Http { status, message } => {
                if matches!(*status, 402 | 429 | 529) {
                    return true;
                }
                let lower = message.to_ascii_lowercase();
                lower.contains("quota")
                    || lower.contains("rate_limit")
                    || lower.contains("rate limit")
                    || lower.contains("insufficient_quota")
                    || lower.contains("tokens per day")
                    || lower.contains("exhausted")
            },
            Self::Other(err) => {
                let lower = err.to_string().to_ascii_lowercase();
                lower.contains("429")
                    || lower.contains("quota")
                    || lower.contains("rate_limit")
                    || lower.contains("insufficient_quota")
            },
            Self::ToolUseFailed { .. } | Self::ToolCall(_) => false,
        }
    }
}

#[async_trait]
pub trait LlmTransport: Send + Sync {
    async fn complete(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        params: &GenerationParams,
        step_index: usize,
        delegation_depth: usize,
    ) -> std::result::Result<LlmCompletion, TransportError>;

    async fn complete_streaming(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        params: &GenerationParams,
        step_index: usize,
        delegation_depth: usize,
        _on_delta: Option<&mut (dyn for<'a> FnMut(&'a StreamChunk) + Send)>,
    ) -> std::result::Result<(LlmCompletion, StreamHealthTrace), TransportError> {
        let comp = self
            .complete(messages, tools, params, step_index, delegation_depth)
            .await?;
        Ok((comp, StreamHealthTrace::default()))
    }

    fn system_name(&self) -> &str;
}

/// Split inline `<think>...</think>` reasoning blocks when a model embeds reasoning in `content`.
pub fn split_think_tags(raw: &str) -> (Option<String>, String) {
    let trimmed = raw.trim_start();
    if let Some(after_open) = trimmed.strip_prefix("<think>") {
        if let Some(end_idx) = after_open.find("</think>") {
            let think = after_open[..end_idx].trim().to_string();
            let rest = after_open[end_idx + "</think>".len()..].trim().to_string();
            return ((!think.is_empty()).then_some(think), rest);
        }
        // Truncated inside `<think>` before `</think>` closed!
        let think = after_open.trim().to_string();
        return ((!think.is_empty()).then_some(think), String::new());
    }
    (None, raw.to_string())
}
