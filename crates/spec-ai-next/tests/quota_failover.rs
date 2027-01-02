//! Bounded tests for OpenAI-compatible HTTP 429 / quota-exhaustion failover preserving full
//! multi-step message trajectories across primary -> fallback OpenAI-compatible models.

use async_trait::async_trait;
use serde_json::json;
use spec_ai_next::{
    ChatMessage, GenerationParams, LlmCompletion, LlmTransport, ModelTierRoutes, NextAgent,
    NextConfig, QuotaFailoverTransport, ScriptedStep, ScriptedTransport, SyntheticBlinkEmbedder,
    ToolSpec, TransportError,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

const FALLBACK_OPENAI_MODEL: &str = "gpt-5";

struct QuotaFailingPrimary {
    calls: AtomicUsize,
    fail_on_call: usize,
    inner: ScriptedTransport,
}

#[async_trait]
impl LlmTransport for QuotaFailingPrimary {
    async fn complete(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        params: &GenerationParams,
        step_index: usize,
        delegation_depth: usize,
    ) -> std::result::Result<LlmCompletion, TransportError> {
        let n = self.calls.fetch_add(1, Ordering::AcqRel);
        if n >= self.fail_on_call {
            return Err(TransportError::Http {
                status: 429,
                message: "Rate limit exceeded: tokens per day quota exhausted".to_string(),
            });
        }
        self.inner
            .complete(messages, tools, params, step_index, delegation_depth)
            .await
    }

    fn system_name(&self) -> &str {
        "groq-primary"
    }
}

#[tokio::test]
async fn quota_failover_switches_mid_turn_to_openai_fallback_without_losing_trajectory() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("app.rs"), "pub fn answer() -> u32 { 41 }\n").unwrap();

    let primary = Arc::new(QuotaFailingPrimary {
        calls: AtomicUsize::new(0),
        fail_on_call: 1, // Step 0 succeeds on primary; Step 1 hits HTTP 429 quota exhaustion!
        inner: ScriptedTransport::new(vec![ScriptedStep::tool_calls(
            vec![("file_read", json!({"path": "app.rs"}))],
            35,
        )]),
    });
    let fallback = Arc::new(ScriptedTransport::new(vec![
        // Fallback replays Step 1 with the full tool_result from Step 0 intact!
        ScriptedStep::tool_calls(
            vec![(
                "file_edit",
                json!({"path": "app.rs", "old_string": "41", "new_string": "42"}),
            )],
            45,
        ),
        // Step 2 stays latched on the fallback model without hitting exhausted primary again!
        ScriptedStep::final_text("Updated answer() to 42 on OpenAI fallback.", 20),
    ]));
    let failover = Arc::new(QuotaFailoverTransport::new(
        primary.clone(),
        fallback.clone(),
        FALLBACK_OPENAI_MODEL,
    ));

    let mut cfg = NextConfig::default();
    cfg.routes = ModelTierRoutes {
        scout: "openai/gpt-oss-20b".to_string(),
        coder: "openai/gpt-oss-120b".to_string(),
        deep: "openai/gpt-oss-120b".to_string(),
    };
    let emb = Arc::new(SyntheticBlinkEmbedder::default());
    let mut agent = NextAgent::new(dir.path(), cfg, emb, failover.clone());
    let report = agent
        .run_turn("Update `app.rs` so `answer()` returns 42.")
        .await
        .unwrap();

    assert!(report.completed_cleanly);
    assert!(failover.is_latched_to_fallback());
    assert_eq!(failover.failover_count(), 1);
    assert_eq!(failover.system_name(), "scripted");
    // Primary was called exactly twice (step 0 ok, step 1 429) and never again on step 2.
    assert_eq!(primary.calls.load(Ordering::Acquire), 2);
    // Fallback saw both step 1 (edit) and step 2 (final) with model rewritten to the fallback model.
    let fb_calls = fallback.recorded_calls();
    assert_eq!(fb_calls.len(), 2);
    assert_eq!(fb_calls[0].params.model, FALLBACK_OPENAI_MODEL);
    assert_eq!(fb_calls[1].params.model, FALLBACK_OPENAI_MODEL);
    assert!(fb_calls[0].message_count >= 3, "must retain step-0 history");
    assert!(
        std::fs::read_to_string(dir.path().join("app.rs"))
            .unwrap()
            .contains("42")
    );
}
