//! Bounded fan-out enforcement tests (Cycle 4 regressions).
//!
//! 1. A still-active `FanOutDecompose` regime forces a named `jobs` tool choice one step after the
//!    directive, instead of letting the model serialize reads/edits across every target file.
//! 2. Files applied by `jobs` workers invalidate the parent's `L4` `file_read` ledger, so the parent
//!    never receives a stale `[L4_DEDUPLICATED]` reply for content that changed on disk.
//! 3. Workers are write-confined to their owned slice and stop calling tools after finishing it.

use serde_json::json;
use spec_ai_next::{
    ChatMessage, LlmCompletion, ModelTierRoutes, NextAgent, NextConfig, ScriptedStep,
    ScriptedTransport, StepRegime, SyntheticBlinkEmbedder, TokenCounts, ToolCallSpec,
    ToolChoicePolicy, ToolGateVerdict,
};
use std::sync::Arc;

fn test_config() -> NextConfig {
    let mut cfg = NextConfig::default();
    cfg.routes = ModelTierRoutes {
        scout: "scout-20b".to_string(),
        coder: "coder-120b".to_string(),
        deep: "deep-120b".to_string(),
    };
    cfg.budgets.max_output_tokens_ceiling = 12_288;
    cfg
}

fn seed_modules(root: &std::path::Path) {
    for (name, factor) in [
        ("mod_a.py", 2),
        ("mod_b.py", 3),
        ("mod_c.py", 5),
        ("mod_d.py", 7),
    ] {
        std::fs::write(
            root.join(name),
            format!("def run(x):\n    return x * {}\n", factor + 1),
        )
        .unwrap();
    }
}

fn completion(model: &str, calls: Vec<ToolCallSpec>, text: &str) -> LlmCompletion {
    let finish = if calls.is_empty() {
        "stop"
    } else {
        "tool_calls"
    };
    LlmCompletion {
        model: model.to_string(),
        content: text.to_string(),
        reasoning: None,
        tool_calls: calls,
        finish_reason: finish.to_string(),
        usage: TokenCounts {
            prompt_tokens: 500,
            completion_tokens: 60,
            total_tokens: 560,
            cached_tokens: 0,
            reasoning_tokens: None,
        },
    }
}

#[tokio::test]
async fn bounded_fanout_synthesizes_l3b_jobs_invalidates_stale_reads_and_confines_workers() {
    let dir = tempfile::tempdir().unwrap();
    seed_modules(dir.path());

    let scripted = ScriptedTransport::new(vec![
        // Step 0: directive emitted, model ignores it and reads a target sequentially.
        ScriptedStep::tool_calls(vec![("file_read", json!({"path": "mod_a.py"}))], 40),
        // Step 1 is synthesized directly from L3b without an LLM call.
        // Step 2: re-read of a worker-applied file must be fresh relative to step 0.
        ScriptedStep::tool_calls(vec![("file_read", json!({"path": "mod_a.py"}))], 30),
        ScriptedStep::final_text("Applied parallel worker slices.", 20),
    ])
    .with_worker_handler(|ctx| {
        let user_msg = ctx
            .messages
            .iter()
            .find_map(|m| match m {
                ChatMessage::User { content } => Some(content.as_str()),
                _ => None,
            })
            .unwrap_or("");
        let is_a = user_msg.contains("mod_a.py");
        let is_b = user_msg.contains("mod_b.py");
        let (target, old_s, new_s) = if is_a {
            ("mod_a.py", "return x * 3", "return x * 2")
        } else if is_b {
            ("mod_b.py", "return x * 4", "return x * 3")
        } else if user_msg.contains("mod_c.py") {
            ("mod_c.py", "return x * 6", "return x * 5")
        } else {
            ("mod_d.py", "return x * 8", "return x * 7")
        };
        let edit = |path: &str, old: &str, new: &str| ToolCallSpec {
            id: format!("w_{}_{}", ctx.call_seq, ctx.step_index),
            name: "file_edit".to_string(),
            arguments: json!({"path": path, "old_string": old, "new_string": new}),
        };
        let calls = match ctx.step_index {
            0 => vec![edit(target, old_s, new_s)],
            // mod_a worker wanders into a sibling's file after finishing its own slice.
            1 if is_a => vec![edit("mod_c.py", "return x * 6", "return x * 5")],
            _ => Vec::new(),
        };
        let text = if calls.is_empty() {
            format!("Updated {target}")
        } else {
            String::new()
        };
        Ok(completion(&ctx.params.model, calls, &text))
    });

    let emb = Arc::new(SyntheticBlinkEmbedder::default());
    let mut config = test_config();
    config.budgets.max_parallel_workers = 2;
    let mut agent = NextAgent::new(dir.path(), config, emb, Arc::new(scripted.clone()));
    let prompt =
        "Refactor 4 independent modules: `mod_a.py`, `mod_b.py`, `mod_c.py`, and `mod_d.py`.";
    let report = agent.run_turn(prompt).await.unwrap();

    // Preconditions: L3 armed fan-out at step 0 and kept it at step 1.
    assert_eq!(
        report.steps[0].directive_injected.as_deref(),
        Some("fan_out_parallel")
    );
    assert_eq!(
        report.steps[1].l3.applied_regime,
        Some(StepRegime::FanOutDecompose)
    );

    // (1) Step 1 synthesized `jobs` directly from L3b without an LLM round-trip.
    assert_eq!(
        report.steps[1].directive_injected.as_deref(),
        Some("l3b_synthesized_jobs")
    );
    assert_eq!(
        report.steps[1].response_model,
        "spec-ai-next/l3b-partitioner"
    );
    assert_eq!(report.worker_reports.len(), 4);
    for (i, worker) in report.worker_reports.iter().enumerate() {
        assert_eq!(worker.worker_id, format!("l3b_w{i}"));
        assert_eq!(worker.artifacts.len(), 1);
        assert!(worker.artifacts[0].applied_to_parent);
    }
    let output = &report.steps[1].tools_executed[0].output;
    assert!(!output.contains("regimes_used") && !output.contains("blake3_digest"));
    let parent = scripted.parent_calls();
    assert_eq!(parent.len(), 3, "step 1 should bypass the parent LLM");
    assert_eq!(parent[0].params.tool_choice, ToolChoicePolicy::Auto);
    assert_eq!(parent[1].step_index, 2);
    assert_eq!(parent[1].params.tool_choice, ToolChoicePolicy::Auto);

    // (2) The step-0 read ledger entry was invalidated by the worker write; the re-read is served
    // from the `jobs` call whose full-file artifact preview already contains the new content.
    let jobs_call_id = report.steps[1].tools_executed[0].call_id.clone();
    assert!(
        report.steps[1].tools_executed[0]
            .output
            .contains("return x * 2")
    );
    match &report.steps[2].l4_traces[0].verdict {
        ToolGateVerdict::DeduplicateCached { prior_call_id, .. } => {
            assert_eq!(
                prior_call_id, &jobs_call_id,
                "must not point at stale step-0 read"
            );
        },
        other => panic!("expected dedup against jobs preview, got {other:?}"),
    }

    // (3) The mod_a worker was blocked from writing mod_c.py and then lost tool access.
    let w_a = report
        .worker_reports
        .iter()
        .find(|w| {
            w.artifacts
                .iter()
                .any(|a| a.path == "mod_a.py" && a.applied_to_parent)
        })
        .unwrap();
    assert!(matches!(
        w_a.report.steps[1].l4_traces[0].verdict,
        ToolGateVerdict::BlockAndSteer { .. }
    ));
    assert_eq!(
        w_a.report.steps[1].directive_injected.as_deref(),
        Some("worker_done")
    );
    assert!(
        scripted
            .worker_calls()
            .iter()
            .any(|c| c.step_index == 2 && c.params.tool_choice == ToolChoicePolicy::None),
        "worker step 2 must disable tools"
    );
    assert!(w_a.succeeded);
    assert!(report.completed_cleanly);
}

#[tokio::test]
async fn bounded_forced_jobs_is_single_shot_and_falls_back_to_auto_after_tool_use_failed() {
    let dir = tempfile::tempdir().unwrap();
    seed_modules(dir.path());

    let scripted = ScriptedTransport::new(vec![
        ScriptedStep::tool_calls(vec![("file_read", json!({"path": "mod_a.py"}))], 40),
        // Forced `jobs` call is rejected by the provider schema validator.
        ScriptedStep::FailToolUse("tool call validation failed: jobs".to_string()),
        ScriptedStep::final_text("Done.", 10),
    ]);
    let emb = Arc::new(SyntheticBlinkEmbedder::default());
    let mut cfg = test_config();
    cfg.control.enable_l3b_partitioner = false;
    let mut agent = NextAgent::new(dir.path(), cfg, emb, Arc::new(scripted.clone()));
    let prompt =
        "Refactor 4 independent modules: `mod_a.py`, `mod_b.py`, `mod_c.py`, and `mod_d.py`.";
    let report = agent.run_turn(prompt).await.unwrap();

    let parent = scripted.parent_calls();
    assert_eq!(
        parent[1].params.tool_choice,
        ToolChoicePolicy::Function("jobs".to_string())
    );
    assert_eq!(parent[1].tool_names, vec!["jobs".to_string()]);
    assert!(parent[2].tool_names.len() > 1);
    assert!(
        report.steps[1]
            .assistant_content
            .starts_with("[transport_error]"),
        "transport error text must be observable: {:?}",
        report.steps[1].assistant_content
    );
    assert_eq!(parent[2].params.tool_choice, ToolChoicePolicy::Auto);
    assert!(report.completed_cleanly);
}
