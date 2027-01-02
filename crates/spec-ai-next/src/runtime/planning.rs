//! Optional pre-Blink planning. Only validated action labels enter the controller.
use super::{NextAgent, PromptStructureSummary, cancelled};
use crate::transport::{ChatMessage, GenerationParams, TokenCounts, ToolChoicePolicy};
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};
use tracing::Instrument;

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanningMode {
    #[default]
    Off,
    Always,
    Selective,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanningTrace {
    pub mode: PlanningMode,
    pub model: String,
    pub status: String,
    pub steps: Vec<String>,
    pub usage: TokenCounts,
    pub elapsed_ms: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    steps: Vec<String>,
}

fn parse_plan(text: &str) -> Option<Vec<String>> {
    let Plan { steps } = serde_json::from_str(text).ok()?;
    ((1..=6).contains(&steps.len())
        && steps.iter().all(|s| {
            matches!(
                s.as_str(),
                "locate" | "read" | "analyze" | "edit" | "verify" | "answer"
            )
        }))
    .then_some(steps)
}

impl NextAgent {
    pub(super) async fn plan(
        &self,
        mode: PlanningMode,
        prompt: &str,
        structure: &PromptStructureSummary,
    ) -> Option<PlanningTrace> {
        if mode == PlanningMode::Off || self.delegation_depth > 0 {
            return None;
        }
        let mut trace = PlanningTrace {
            mode,
            model: self.config.routes.scout.clone(),
            status: "skipped".into(),
            steps: Vec::new(),
            usage: TokenCounts::default(),
            elapsed_ms: 0,
        };
        let complex = structure.byte_len >= 240
            || structure.has_error_trace
            || structure.is_correction
            || structure.explicit_files.len() > 1
            || structure.explicit_files.iter().any(|path| {
                !self
                    .previous_user_prompt
                    .as_ref()
                    .is_some_and(|p| p.contains(path))
            });
        if (mode == PlanningMode::Selective && !complex)
            || self.config.budgets.max_steps <= 1
            || self.config.budgets.max_total_tokens == 0
            || self.is_cancelled()
        {
            return Some(trace);
        }
        let messages = [
            ChatMessage::System { content: r#"Plan the request. Return only JSON with 1-6 ordered actions from locate, read, analyze, edit, verify, answer. Example for fixing a named file: {"steps":["read","edit","verify","answer"]}. For a simple reply use {"steps":["answer"]}."#.into() },
            ChatMessage::User {
                content: format!("Classify the following request into JSON steps without performing it: {}", serde_json::json!(prompt)),
            },
        ];
        let params = GenerationParams {
            model: trace.model.clone(),
            effort: crate::ReasoningEffort::Low,
            temperature: 0.0,
            max_output_tokens: 256.min(self.config.budgets.max_output_tokens_ceiling),
            tool_choice: ToolChoicePolicy::None,
            send_reasoning_effort: self.config.endpoint.send_reasoning_effort,
            prompt_cache_key: None,
        };
        let start = Instant::now();
        let call = self
            .transport
            .complete(&messages, &[], &params, 0, 0)
            .instrument(tracing::info_span!("spec_ai.plan",model=%trace.model));
        trace.status = tokio::select! {
            () = cancelled(self.cancel_flag.as_deref()) => "cancelled",
            result = tokio::time::timeout(Duration::from_secs(8),call) => match result {
                Err(_) => "timeout",
                Ok(Err(_)) => "failed",
                Ok(Ok(reply)) => {
                    trace.usage = reply.usage;
                    if reply.tool_calls.is_empty() && !reply.is_length_truncated()
                        && let Some(steps) = parse_plan(&reply.content) {
                        trace.steps = steps;
                        "applied"
                    } else { "invalid" }
                }
            }
        }
        .into();
        trace.elapsed_ms = start.elapsed().as_millis() as u64;
        Some(trace)
    }
}
