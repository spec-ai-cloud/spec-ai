//! Deterministic programmatic & fault-injecting `ScriptedTransport`.
//!
//! Records every call's exact projected `GenerationParams`, `delegation_depth`,
//! message prefix growth, and tool schema exposure so bounded component-alignment
//! tests can drive and assert arbitrary parent + worker trajectories in `< 10 ms`.

use super::{
    ChatMessage, GenerationParams, LlmCompletion, LlmTransport, TokenCounts, ToolCallSpec,
    ToolSpec, TransportError,
};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

pub struct ScriptedCallContext<'a> {
    pub call_seq: usize,
    pub step_index: usize,
    pub delegation_depth: usize,
    pub messages: &'a [ChatMessage],
    pub tools: &'a [ToolSpec],
    pub params: &'a GenerationParams,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecordedTransportCall {
    pub call_seq: usize,
    pub step_index: usize,
    pub delegation_depth: usize,
    pub params: GenerationParams,
    pub message_count: usize,
    pub tool_names: Vec<String>,
    pub last_message_preview: String,
}

pub enum ScriptedStep {
    Reply(LlmCompletion),
    FailToolUse(String),
    Dynamic(
        Box<
            dyn Fn(ScriptedCallContext<'_>) -> std::result::Result<LlmCompletion, TransportError>
                + Send
                + Sync,
        >,
    ),
}

impl ScriptedStep {
    pub fn final_text(content: impl Into<String>, completion_tokens: u32) -> Self {
        let text = content.into();
        Self::Dynamic(Box::new(move |ctx| {
            Ok(LlmCompletion {
                model: ctx.params.model.clone(),
                content: text.clone(),
                reasoning: None,
                tool_calls: Vec::new(),
                finish_reason: "stop".to_string(),
                usage: TokenCounts {
                    prompt_tokens: 1_200,
                    completion_tokens,
                    total_tokens: 1_200 + completion_tokens,
                    cached_tokens: 900,
                    reasoning_tokens: None,
                },
            })
        }))
    }

    pub fn tool_calls(calls: Vec<(&str, Value)>, completion_tokens: u32) -> Self {
        let specs: Vec<(String, Value)> =
            calls.into_iter().map(|(n, v)| (n.to_string(), v)).collect();
        Self::Dynamic(Box::new(move |ctx| {
            let built = specs
                .iter()
                .enumerate()
                .map(|(idx, (name, args))| ToolCallSpec {
                    id: format!("call_{}_{}", ctx.call_seq, idx),
                    name: name.clone(),
                    arguments: args.clone(),
                })
                .collect();
            Ok(LlmCompletion {
                model: ctx.params.model.clone(),
                content: String::new(),
                reasoning: None,
                tool_calls: built,
                finish_reason: "tool_calls".to_string(),
                usage: TokenCounts {
                    prompt_tokens: 1_500,
                    completion_tokens,
                    total_tokens: 1_500 + completion_tokens,
                    cached_tokens: 1_100,
                    reasoning_tokens: None,
                },
            })
        }))
    }

    pub fn empty_length_truncation(reasoning_spin: impl Into<String>) -> Self {
        let spin = reasoning_spin.into();
        Self::Dynamic(Box::new(move |ctx| {
            let cap = ctx.params.max_output_tokens;
            Ok(LlmCompletion {
                model: ctx.params.model.clone(),
                content: String::new(),
                reasoning: Some(spin.clone()),
                tool_calls: Vec::new(),
                finish_reason: "length".to_string(),
                usage: TokenCounts {
                    prompt_tokens: 1_600,
                    completion_tokens: cap,
                    total_tokens: 1_600 + cap,
                    cached_tokens: 1_200,
                    reasoning_tokens: None,
                },
            })
        }))
    }
}

type FallbackHandler = Arc<
    dyn Fn(ScriptedCallContext<'_>) -> std::result::Result<LlmCompletion, TransportError>
        + Send
        + Sync,
>;

#[derive(Clone)]
pub struct ScriptedTransport {
    queue: Arc<Mutex<VecDeque<ScriptedStep>>>,
    recorded: Arc<Mutex<Vec<RecordedTransportCall>>>,
    worker_handler: Option<FallbackHandler>,
}

impl Default for ScriptedTransport {
    fn default() -> Self {
        Self::new(Vec::new())
    }
}

impl ScriptedTransport {
    pub fn new(steps: Vec<ScriptedStep>) -> Self {
        Self {
            queue: Arc::new(Mutex::new(steps.into())),
            recorded: Arc::new(Mutex::new(Vec::new())),
            worker_handler: None,
        }
    }

    /// Attach a dedicated handler for delegated worker calls (`delegation_depth > 0`)
    /// so parallel workers running concurrently never race on the parent's sequential queue.
    pub fn with_worker_handler(
        mut self,
        handler: impl Fn(ScriptedCallContext<'_>) -> std::result::Result<LlmCompletion, TransportError>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        self.worker_handler = Some(Arc::new(handler));
        self
    }

    pub fn recorded_calls(&self) -> Vec<RecordedTransportCall> {
        self.recorded.lock().unwrap().clone()
    }

    pub fn parent_calls(&self) -> Vec<RecordedTransportCall> {
        self.recorded
            .lock()
            .unwrap()
            .iter()
            .filter(|c| c.delegation_depth == 0)
            .cloned()
            .collect()
    }

    pub fn worker_calls(&self) -> Vec<RecordedTransportCall> {
        self.recorded
            .lock()
            .unwrap()
            .iter()
            .filter(|c| c.delegation_depth > 0)
            .cloned()
            .collect()
    }
}

#[async_trait]
impl LlmTransport for ScriptedTransport {
    async fn complete(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        params: &GenerationParams,
        step_index: usize,
        delegation_depth: usize,
    ) -> std::result::Result<LlmCompletion, TransportError> {
        let last_preview = messages
            .last()
            .map(|m| match m {
                ChatMessage::System { content }
                | ChatMessage::User { content }
                | ChatMessage::Tool { content, .. } => content.chars().take(180).collect(),
                ChatMessage::Assistant { content, .. } => content.chars().take(180).collect(),
            })
            .unwrap_or_default();

        let call_seq = {
            let mut rec = self.recorded.lock().unwrap();
            let seq = rec.len();
            rec.push(RecordedTransportCall {
                call_seq: seq,
                step_index,
                delegation_depth,
                params: params.clone(),
                message_count: messages.len(),
                tool_names: tools.iter().map(|t| t.name.clone()).collect(),
                last_message_preview: last_preview,
            });
            seq
        };

        let ctx = ScriptedCallContext {
            call_seq,
            step_index,
            delegation_depth,
            messages,
            tools,
            params,
        };

        if delegation_depth > 0
            && let Some(ref handler) = self.worker_handler
        {
            return handler(ctx);
        }

        let next = self.queue.lock().unwrap().pop_front();
        match next {
            Some(ScriptedStep::Reply(mut comp)) => {
                if comp.model.is_empty() {
                    comp.model = params.model.clone();
                }
                Ok(comp)
            },
            Some(ScriptedStep::FailToolUse(msg)) => {
                Err(TransportError::ToolUseFailed { message: msg })
            },
            Some(ScriptedStep::Dynamic(f)) => f(ctx),
            None => Ok(LlmCompletion {
                model: params.model.clone(),
                content: "Done.".to_string(),
                reasoning: None,
                tool_calls: Vec::new(),
                finish_reason: "stop".to_string(),
                usage: TokenCounts {
                    prompt_tokens: 500,
                    completion_tokens: 16,
                    total_tokens: 516,
                    cached_tokens: 400,
                    reasoning_tokens: None,
                },
            }),
        }
    }

    fn system_name(&self) -> &str {
        "scripted"
    }
}
