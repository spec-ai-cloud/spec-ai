//! Bounded programmatic hypothesis & instrumentation verification tests for the 7 remaining
//! layers of `spec-ai-next`:
//! - `L0b` (`blink` multi-label intent probes vs. lexical rules & domain false-friends)
//! - `L6` (Sawtooth KV-safe working-memory salience compactor & false-eviction hindsight)
//! - `L3b` (Subgraph import/symbol coupling & conflict-free parallel fan-out partitioner)
//! - `L1b` (`blink`-indexed conformal episodic lesson memory & anti-poisoning write gate)
//! - `P3` (SSE streaming `Q16_16` mid-stream spin-abort & OpenAI/Gemini cache metadata)
//! - `P1` & `P2` (Duplex ACP/A2A partial-token `#50` parity, W3C `traceparent`, pre-`L4`
//!   deterministic `PolicyEngine`, and `blink`-scoped 30-tool MCP registry)

use serde_json::{Value, json};
use spec_ai_next::layers::analyze_prompt_structure;
use spec_ai_next::{
    A2aService, A2aTaskState, AcpServer, BlinkScopedToolRegistry, ChatMessage, ControlArm,
    EvalAction, EvalRunner, EvalScenario, EvalTransportMode, EvalTurnSpec, ExternalToolProvider,
    FileAssertion, GenerationParams, JsonRpcMcpClient, L0bIntentProbeLayer, L3bSubgraphPartitioner,
    L6_FOLDED_PREFIX, LlmCompletion, NextAgent, NextConfig, PartitionStrategy, PolicyEffect,
    PolicyEngine, PolicyRule, ReasoningEffort, ScriptedCallContext, ScriptedSseTransport,
    ScriptedStep, ScriptedTransport, StepRegime, StreamChunk, SyntheticBlinkEmbedder, TextEmbedder,
    TokenCounts, ToolCallSpec, ToolChoicePolicy, TransportError, TripwireRule, TurnExpectations,
    WorkspaceFixture, analyze_file_coupling, build_gemini_contents_payload,
};
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

#[test]
fn eval_l0b_blink_probes_beat_lexical_rules_on_paraphrased_intents_and_false_friends() {
    let emb = SyntheticBlinkEmbedder::default();
    let mut probe = L0bIntentProbeLayer::new();

    // Case 1: Paraphrased read-only prompt with ZERO "read-only" / "do not modify" keywords.
    let p_ro = "Walk me through how `src/quota.rs` handles burst limits, hands off the files?";
    let ps_ro = analyze_prompt_structure(p_ro, None);
    assert!(
        !ps_ro.is_read_only,
        "legacy lexical rule misses paraphrased read-only phrasing"
    );
    let out_ro = probe.evaluate(
        &emb,
        p_ro,
        &emb.embed(p_ro),
        None,
        [
            ps_ro.is_read_only,
            ps_ro.has_error_trace,
            ps_ro.is_correction,
        ],
    );
    assert!(
        out_ro.p_read_only >= 0.60,
        "expected L0b blink probe to detect read-only intent (got {:.3})",
        out_ro.p_read_only
    );
    assert!(out_ro.max_lexical_disagreement() >= 0.55);

    // Case 2: Domain false-friend ("read-only replica") inside an imperative refactor instruction!
    let p_mut = "Refactor the read-only replica router in `src/replica.rs` and add retry backoff.";
    let ps_mut = analyze_prompt_structure(p_mut, None);
    let out_mut = probe.evaluate(
        &emb,
        p_mut,
        &emb.embed(p_mut),
        None,
        [
            ps_mut.is_read_only,
            ps_mut.has_error_trace,
            ps_mut.is_correction,
        ],
    );
    assert!(
        out_mut.p_read_only < 0.35,
        "expected L0b probe NOT to be fooled by 'read-only replica' domain noun (got {:.3})",
        out_mut.p_read_only
    );

    // Case 3: Stack location symptom without exact `error[E` / `panicked at` English phrases.
    let p_diag = "Build failed at src/router.rs:84:12 and src/codec.rs:19:5 with 0x1004a3f0:\n```text\nexit status 101\n```";
    let ps_diag = analyze_prompt_structure(p_diag, None);
    assert!(!ps_diag.has_error_trace);
    let out_diag = probe.evaluate(
        &emb,
        p_diag,
        &emb.embed(p_diag),
        None,
        [
            ps_diag.is_read_only,
            ps_diag.has_error_trace,
            ps_diag.is_correction,
        ],
    );
    assert!(
        out_diag.p_diagnostic_symptom >= 0.65,
        "expected L0b diagnostic probe >= 0.65 (got {:.3})",
        out_diag.p_diagnostic_symptom
    );

    // Case 4: Implicit user correction referencing the previous prompt topic.
    let prev_p = "Update burst boundary check in `src/quota.rs`.";
    let corr_p = "You broke the burst boundary check in `src/quota.rs`—undo that edit and fix it.";
    let ps_corr = analyze_prompt_structure(corr_p, Some(prev_p));
    assert!(!ps_corr.is_correction);
    let out_corr = probe.evaluate(
        &emb,
        corr_p,
        &emb.embed(corr_p),
        Some(&emb.embed(prev_p)),
        [
            ps_corr.is_read_only,
            ps_corr.has_error_trace,
            ps_corr.is_correction,
        ],
    );
    assert!(
        out_corr.p_user_correction >= 0.55,
        "expected L0b correction probe >= 0.55 (got {:.3})",
        out_corr.p_user_correction
    );

    // Verify TripwireRule::OnProbeLexicalDisagreement fires inside EvalRunner!
    let runner = EvalRunner::new(Arc::new(emb)).with_tripwires(vec![
        TripwireRule::OnProbeLexicalDisagreement { min_delta: 0.50 },
    ]);
    let scen = EvalScenario {
        id: "paraphrased_audit_probe".to_string(),
        description: "Paraphrased read-only audit".to_string(),
        fixture: WorkspaceFixture::new().with_file("src/quota.rs", "pub fn burst() {}\n"),
        base_config: NextConfig::default(),
        actions: vec![EvalAction::Turn(Box::new(EvalTurnSpec {
            id: "t1".to_string(),
            prompt: p_ro.to_string(),
            file_assertions: Vec::new(),
            verify_cmd: None,
            expectations: TurnExpectations {
                require_clean_completion: true,
                ..Default::default()
            },
        }))],
        scripted_factory: Some(Arc::new(|_arm| {
            ScriptedTransport::new(vec![ScriptedStep::final_text("Explained burst().", 40)])
        })),
    };
    let rep = runner
        .run_scenario_arm(&scen, ControlArm::FullStack, &EvalTransportMode::Scripted)
        .unwrap();
    assert!(rep.passed);
    assert!(
        rep.tripwire_hits
            .iter()
            .any(|h| h.reason.starts_with("on_probe_lexical_disagreement(")),
        "expected OnProbeLexicalDisagreement tripwire hit: {:?}",
        rep.tripwire_hits
    );
}

#[test]
fn eval_l6_sawtooth_compaction_reclaims_log_flood_while_preserving_cache_and_learning_hindsight() {
    let big_mod_a = format!(
        "pub fn alpha() -> u32 {{ 1 }}\n{}",
        "// verbose comment line alpha\n".repeat(40)
    );
    let big_mod_b = format!(
        "pub fn beta() -> u32 {{ 2 }}\n{}",
        "// unrelated log padding beta\n".repeat(45)
    );
    let big_mod_c = format!(
        "pub fn gamma() -> u32 {{ 3 }}\n{}",
        "// unrelated log padding gamma\n".repeat(45)
    );

    let mut cfg = NextConfig::default();
    cfg.control.l6_min_fold_bytes = Some(1_600);

    let fixture = WorkspaceFixture::new()
        .with_file("src/a.rs", big_mod_a)
        .with_file("src/b.rs", big_mod_b)
        .with_file("src/c.rs", big_mod_c);

    let turn = EvalTurnSpec {
        id: "flood_and_fix".to_string(),
        prompt: "Update `alpha` in `src/a.rs` to return `42`.".to_string(),
        file_assertions: vec![FileAssertion::Contains {
            path: "src/a.rs".to_string(),
            needle: "pub fn alpha() -> u32 { 42 }".to_string(),
        }],
        verify_cmd: None,
        expectations: TurnExpectations {
            require_clean_completion: true,
            ..Default::default()
        },
    };

    let factory = Arc::new(|_arm: &str| {
        let seq = Arc::new(AtomicUsize::new(0));
        let mut steps = Vec::new();
        for _ in 0..8 {
            let s_ref = Arc::clone(&seq);
            steps.push(ScriptedStep::Dynamic(Box::new(
                move |ctx: ScriptedCallContext<'_>| {
                    let idx = s_ref.fetch_add(1, Ordering::SeqCst);
                    let approx_prompt_toks = (ctx
                        .messages
                        .iter()
                        .map(ChatMessage::approx_bytes)
                        .sum::<usize>()
                        / 3)
                    .max(400) as u32;
                    // Prefix cache simulation: if early Tool messages [2..4] mutated on THIS step, cache hit drops;
                    // between sawtooth folds, prefix remains frozen so 75% is cached!
                    let folded_count = ctx
                        .messages
                        .iter()
                        .filter(|m| match m {
                            ChatMessage::Tool { content, .. } => {
                                content.starts_with(L6_FOLDED_PREFIX)
                            },
                            _ => false,
                        })
                        .count();
                    let cached =
                        if idx >= 2 && folded_count == idx.saturating_sub(1) && idx % 2 == 1 {
                            150 // Sliding-window mutating every single step breaks KV cache!
                        } else {
                            (approx_prompt_toks * 70) / 100
                        };

                    let mk_tool = |name: &str, args: Value| LlmCompletion {
                        model: ctx.params.model.clone(),
                        content: String::new(),
                        reasoning: None,
                        tool_calls: vec![ToolCallSpec {
                            id: format!("l6_call_{idx}"),
                            name: name.to_string(),
                            arguments: args,
                        }],
                        finish_reason: "tool_calls".to_string(),
                        usage: TokenCounts {
                            prompt_tokens: approx_prompt_toks,
                            completion_tokens: 70,
                            total_tokens: approx_prompt_toks + 70,
                            cached_tokens: cached,
                            reasoning_tokens: None,
                        },
                    };

                    match idx {
                        0 => Ok(mk_tool("file_read", json!({ "path": "src/b.rs" }))),
                        1 => Ok(mk_tool("file_read", json!({ "path": "src/c.rs" }))),
                        2 => Ok(mk_tool("file_read", json!({ "path": "src/a.rs" }))),
                        3 => Ok(mk_tool(
                            "file_edit",
                            json!({
                                "path": "src/a.rs",
                                "old_string": "pub fn alpha() -> u32 { 1 }",
                                "new_string": "pub fn alpha() -> u32 { 42 }"
                            }),
                        )),
                        // Step 4 re-reads `src/b.rs` (which L6 folded!) with slice offset/limit (bypassing L4 full-file cache)
                        // to verify hindsight false-eviction supervision fires cleanly!
                        4 => Ok(mk_tool(
                            "file_read",
                            json!({ "path": "src/b.rs", "offset": 1, "limit": 5 }),
                        )),
                        _ => Ok(LlmCompletion {
                            model: ctx.params.model.clone(),
                            content: "Updated `alpha` to return 42.".to_string(),
                            reasoning: None,
                            tool_calls: Vec::new(),
                            finish_reason: "stop".to_string(),
                            usage: TokenCounts {
                                prompt_tokens: approx_prompt_toks,
                                completion_tokens: 40,
                                total_tokens: approx_prompt_toks + 40,
                                cached_tokens: cached,
                                reasoning_tokens: None,
                            },
                        }),
                    }
                },
            )));
        }
        ScriptedTransport::new(steps)
    });

    let scen = EvalScenario {
        id: "long_horizon_log_flood_and_edit".to_string(),
        description: "Sawtooth L6 compaction vs append-only vs sliding-window".to_string(),
        fixture,
        base_config: cfg,
        actions: vec![EvalAction::Turn(Box::new(turn))],
        scripted_factory: Some(factory),
    };

    let runner = EvalRunner::new(Arc::new(SyntheticBlinkEmbedder::default())).with_tripwires(vec![
        TripwireRule::OnL6Fold,
        TripwireRule::OnFalseEvictionReread,
    ]);
    let suite = runner
        .run_suite(
            &[scen],
            &[
                ControlArm::FullStack,
                ControlArm::NoL6Compaction,
                ControlArm::SlidingWindowEveryStep,
            ],
            &EvalTransportMode::Scripted,
        )
        .unwrap();

    let full = &suite.runs[0];
    let no_l6 = &suite.runs[1];
    assert!(full.passed && no_l6.passed);
    assert!(
        full.tripwire_hits
            .iter()
            .any(|h| h.reason.starts_with("on_l6_fold(")),
        "expected OnL6Fold tripwire to fire: {:?}",
        full.tripwire_hits
    );
    assert!(
        full.total_uncached_prompt_tokens < no_l6.total_uncached_prompt_tokens,
        "expected L6 sawtooth fold to reduce uncached prompt tokens ({} vs {})",
        full.total_uncached_prompt_tokens,
        no_l6.total_uncached_prompt_tokens
    );
    assert!(
        full.turns[0].report.snapshot_after.l6.total_false_evictions >= 1,
        "expected hindsight false-eviction detector to record & train on re-read of folded src/b.rs"
    );
}

#[test]
fn eval_l3b_vetoes_coupled_trait_fanout_until_root_updated_and_partitions_disjoint_modules() {
    let emb = SyntheticBlinkEmbedder::default();
    let mut partitioner = L3bSubgraphPartitioner::new();

    // 1. Disjoint 4-file workspace -> IndependentParallel (`cut_ratio_01 == 0.0`, 4 slices).
    let dir_disjoint = tempfile::tempdir().unwrap();
    WorkspaceFixture::new()
        .with_file("src/c1.rs", "pub fn decode_a() -> u8 { 1 }\n")
        .with_file("src/c2.rs", "pub fn decode_b() -> u8 { 2 }\n")
        .with_file("src/c3.rs", "pub fn decode_c() -> u8 { 3 }\n")
        .with_file("src/c4.rs", "pub fn decode_d() -> u8 { 4 }\n")
        .materialize(dir_disjoint.path())
        .unwrap();
    let cands_disjoint = vec![
        "src/c1.rs".to_string(),
        "src/c2.rs".to_string(),
        "src/c3.rs".to_string(),
        "src/c4.rs".to_string(),
    ];
    let coup_disjoint =
        analyze_file_coupling(dir_disjoint.path(), &cands_disjoint, &HashSet::new(), &emb);
    let trace_disjoint = partitioner.evaluate(&coup_disjoint, 0.4, 1.0);
    assert_eq!(
        trace_disjoint.strategy,
        Some(PartitionStrategy::IndependentParallel)
    );
    assert!(!trace_disjoint.vetoed_fanout);
    assert_eq!(trace_disjoint.proposed_slices.len(), 4);

    // 2. Coupled star-topology workspace: `src/handler.rs` defines `pub trait FrameHandler`
    //    imported by `src/http.rs`, `src/grpc.rs`, `src/ws.rs`!
    let coupled_fixture = WorkspaceFixture::new()
        .with_file(
            "src/handler.rs",
            "pub trait FrameHandler {\n    fn handle_frame(&self, id: u64) -> bool;\n}\n",
        )
        .with_file(
            "src/http.rs",
            "use crate::handler::FrameHandler;\npub struct HttpHandler;\n",
        )
        .with_file(
            "src/grpc.rs",
            "use crate::handler::FrameHandler;\npub struct GrpcHandler;\n",
        )
        .with_file(
            "src/ws.rs",
            "use crate::handler::FrameHandler;\npub struct WsHandler;\n",
        );

    let dir_coupled = tempfile::tempdir().unwrap();
    coupled_fixture.materialize(dir_coupled.path()).unwrap();
    let cands_coupled = vec![
        "src/handler.rs".to_string(),
        "src/http.rs".to_string(),
        "src/grpc.rs".to_string(),
        "src/ws.rs".to_string(),
    ];

    // Before `src/handler.rs` is mutated -> L3b MUST veto premature parallel fan-out!
    let coup_before =
        analyze_file_coupling(dir_coupled.path(), &cands_coupled, &HashSet::new(), &emb);
    let trace_before = partitioner.evaluate(&coup_before, 0.5, 1.0);
    assert_eq!(
        trace_before.strategy,
        Some(PartitionStrategy::VetoSequentialRootFirst)
    );
    assert!(trace_before.vetoed_fanout);
    assert_eq!(
        trace_before.root_hub_file.as_deref(),
        Some("src/handler.rs")
    );

    // Once `src/handler.rs` has been mutated on Step 0 -> L3b unlocks parallel fan-out!
    let mut mutated = HashSet::new();
    mutated.insert("src/handler.rs".to_string());
    let coup_after = analyze_file_coupling(dir_coupled.path(), &cands_coupled, &mutated, &emb);
    let trace_after = partitioner.evaluate(&coup_after, 0.5, 0.9);
    assert!(
        !trace_after.vetoed_fanout,
        "expected L3b to unlock fan-out once root hub src/handler.rs is updated"
    );

    // 3. End-to-end EvalRunner verification of `OnPartitionVeto` -> Step 0 edits `src/handler.rs` -> Step 1 fans out 3 impls!
    let scen = EvalScenario {
        id: "coupled_trait_and_three_impls".to_string(),
        description: "Root-first sequential veto followed by 3-worker leaf fan-out".to_string(),
        fixture: coupled_fixture,
        base_config: NextConfig::default(),
        actions: vec![EvalAction::Turn(Box::new(EvalTurnSpec {
            id: "evolve_trait".to_string(),
            prompt: "Add `priority: u8` to `FrameHandler` across `src/handler.rs`, `src/http.rs`, `src/grpc.rs`, and `src/ws.rs`.".to_string(),
            file_assertions: vec![
                FileAssertion::Contains {
                    path: "src/handler.rs".to_string(),
                    needle: "priority: u8".to_string(),
                },
                FileAssertion::Contains {
                    path: "src/http.rs".to_string(),
                    needle: "priority: u8".to_string(),
                },
                FileAssertion::Contains {
                    path: "src/grpc.rs".to_string(),
                    needle: "priority: u8".to_string(),
                },
                FileAssertion::Contains {
                    path: "src/ws.rs".to_string(),
                    needle: "priority: u8".to_string(),
                },
            ],
            verify_cmd: None,
            expectations: TurnExpectations {
                require_clean_completion: true,
                ..Default::default()
            },
        }))],
        scripted_factory: Some(Arc::new(|_arm| {
            let p_seq = Arc::new(AtomicUsize::new(0));
            let mut steps = Vec::new();
            for _ in 0..5 {
                let ps = Arc::clone(&p_seq);
                steps.push(ScriptedStep::Dynamic(Box::new(move |ctx| {
                    let i = ps.fetch_add(1, Ordering::SeqCst);
                    match i {
                        0 => Ok(LlmCompletion {
                            model: ctx.params.model.clone(),
                            content: String::new(),
                            reasoning: None,
                            tool_calls: vec![ToolCallSpec {
                                id: "root_edit".to_string(),
                                name: "file_write".to_string(),
                                arguments: json!({
                                    "path": "src/handler.rs",
                                    "content": "pub trait FrameHandler {\n    fn handle_frame(&self, id: u64, priority: u8) -> bool;\n}\n"
                                }),
                            }],
                            finish_reason: "tool_calls".to_string(),
                            usage: TokenCounts { prompt_tokens: 1_200, completion_tokens: 90, total_tokens: 1_290, cached_tokens: 800, reasoning_tokens: None },
                        }),
                        1 => Ok(LlmCompletion {
                            model: ctx.params.model.clone(),
                            content: String::new(),
                            reasoning: None,
                            tool_calls: vec![ToolCallSpec {
                                id: "leaf_jobs".to_string(),
                                name: "jobs".to_string(),
                                arguments: json!({
                                    "action": "run_parallel_workers",
                                    "workers": [
                                        { "id": "w_http", "task": "Update src/http.rs", "inputs": ["src/http.rs"], "apply": true },
                                        { "id": "w_grpc", "task": "Update src/grpc.rs", "inputs": ["src/grpc.rs"], "apply": true },
                                        { "id": "w_ws", "task": "Update src/ws.rs", "inputs": ["src/ws.rs"], "apply": true }
                                    ]
                                }),
                            }],
                            finish_reason: "tool_calls".to_string(),
                            usage: TokenCounts { prompt_tokens: 1_450, completion_tokens: 140, total_tokens: 1_590, cached_tokens: 1_050, reasoning_tokens: None },
                        }),
                        _ => Ok(LlmCompletion {
                            model: ctx.params.model.clone(),
                            content: "Updated trait and all 3 implementations.".to_string(),
                            reasoning: None,
                            tool_calls: Vec::new(),
                            finish_reason: "stop".to_string(),
                            usage: TokenCounts { prompt_tokens: 1_600, completion_tokens: 45, total_tokens: 1_645, cached_tokens: 1_300, reasoning_tokens: None },
                        }),
                    }
                })));
            }
            ScriptedTransport::new(steps).with_worker_handler(|ctx: ScriptedCallContext<'_>| -> Result<LlmCompletion, TransportError> {
                let target = ["src/http.rs", "src/grpc.rs", "src/ws.rs"]
                    .into_iter()
                    .find(|p| ctx.messages.iter().any(|m| matches!(m, ChatMessage::User { content } if content.contains(p))))
                    .unwrap_or("src/http.rs");
                if ctx.step_index == 0 {
                    Ok(LlmCompletion {
                        model: ctx.params.model.clone(),
                        content: String::new(),
                        reasoning: None,
                        tool_calls: vec![ToolCallSpec {
                            id: format!("w_write_{}", ctx.call_seq),
                            name: "file_write".to_string(),
                            arguments: json!({
                                "path": target,
                                "content": "use crate::handler::FrameHandler;\n// updated priority: u8\n"
                            }),
                        }],
                        finish_reason: "tool_calls".to_string(),
                        usage: TokenCounts { prompt_tokens: 600, completion_tokens: 60, total_tokens: 660, cached_tokens: 300, reasoning_tokens: None },
                    })
                } else {
                    Ok(LlmCompletion {
                        model: ctx.params.model.clone(),
                        content: "Done.".to_string(),
                        reasoning: None,
                        tool_calls: Vec::new(),
                        finish_reason: "stop".to_string(),
                        usage: TokenCounts { prompt_tokens: 700, completion_tokens: 20, total_tokens: 720, cached_tokens: 550, reasoning_tokens: None },
                    })
                }
            })
        })),
    };

    let runner = EvalRunner::new(Arc::new(emb)).with_tripwires(vec![TripwireRule::OnPartitionVeto]);
    let rep = runner
        .run_scenario_arm(&scen, ControlArm::FullStack, &EvalTransportMode::Scripted)
        .unwrap();
    assert!(rep.passed);
    assert!(
        rep.tripwire_hits
            .iter()
            .any(|h| h.step_index == 0 && h.reason == "on_partition_veto"),
        "expected Step 0 OnPartitionVeto tripwire, then Step 1 3-worker fan-out: {:?}",
        rep.tripwire_hits
    );
    assert_eq!(rep.turns[0].report.worker_reports.len(), 3);
    assert!(
        rep.turns[0]
            .report
            .worker_reports
            .iter()
            .all(|w| w.digest_conflicts == 0)
    );
}

#[test]
fn eval_l1b_writes_verified_only_lessons_recalls_across_cold_restart_and_abstains_on_unrelated_turns()
 {
    let fixture = WorkspaceFixture::new()
        .with_file(
            "src/ledger.rs",
            "pub fn settle_cents(a: i64) -> i64 { a }\n",
        )
        .with_file(
            "src/ledger_v2.rs",
            "pub fn settle_batch_cents(a: i64) -> i64 { a }\n",
        )
        .with_file(
            "src/geometry.rs",
            "pub fn triangle_area(b: f64, h: f64) -> f64 { 0.5 * b * h }\n",
        );

    // Turn 0: Routine edit with ZERO mid-turn failures -> anti-poisoning MUST NOT write a lesson!
    let t0 = EvalTurnSpec {
        id: "routine_no_error".to_string(),
        prompt: "Add a doc comment to `src/geometry.rs`.".to_string(),
        file_assertions: Vec::new(),
        verify_cmd: None,
        expectations: TurnExpectations {
            require_clean_completion: true,
            ..Default::default()
        },
    };
    // Turn 1: Encounters a mid-turn `tool_use_failed` / error on `settle_cents` currency rounding,
    //         overcomes it, mutates `src/ledger.rs`, and completes cleanly -> MUST write `lesson-001`!
    let t1 = EvalTurnSpec {
        id: "overcome_ledger_pitfall".to_string(),
        prompt: "Fix currency integer rounding overflow in `settle_cents` inside `src/ledger.rs`."
            .to_string(),
        file_assertions: vec![FileAssertion::Contains {
            path: "src/ledger.rs".to_string(),
            needle: "saturating_add".to_string(),
        }],
        verify_cmd: None,
        expectations: TurnExpectations {
            require_clean_completion: true,
            ..Default::default()
        },
    };
    // ColdRestart -> Turn 2 (Related): Sibling currency rounding task in `src/ledger_v2.rs` -> MUST recall `lesson-001`!
    let t2 = EvalTurnSpec {
        id: "related_sibling_ledger".to_string(),
        prompt: "Fix currency integer rounding overflow in `settle_batch_cents` inside `src/ledger_v2.rs`.".to_string(),
        file_assertions: Vec::new(),
        verify_cmd: None,
        expectations: TurnExpectations {
            require_clean_completion: true,
            ..Default::default()
        },
    };
    // Turn 3 (Unrelated): Completely orthogonal computational geometry prompt -> MUST ABSTAIN (`0` injected bytes)!
    let t3 = EvalTurnSpec {
        id: "orthogonal_geometry_query".to_string(),
        prompt:
            "Compute Delaunay triangulation circumcircle determinant for 2D polygon mesh vertices."
                .to_string(),
        file_assertions: Vec::new(),
        verify_cmd: None,
        expectations: TurnExpectations {
            require_clean_completion: true,
            ..Default::default()
        },
    };

    let factory = Arc::new(|_arm: &str| {
        let call_n = Arc::new(AtomicUsize::new(0));
        let mut steps = Vec::new();
        for _ in 0..10 {
            let cn = Arc::clone(&call_n);
            steps.push(ScriptedStep::Dynamic(Box::new(move |ctx| {
                let idx = cn.fetch_add(1, Ordering::SeqCst);
                match idx {
                    // Turn 0: routine edit + done (no failure -> 0 lessons written!)
                    0 => Ok(LlmCompletion {
                        model: ctx.params.model.clone(),
                        content: String::new(),
                        reasoning: None,
                        tool_calls: vec![ToolCallSpec {
                            id: "t0_w".to_string(),
                            name: "file_write".to_string(),
                            arguments: json!({
                                "path": "src/geometry.rs",
                                "content": "/// Area\npub fn triangle_area(b: f64, h: f64) -> f64 { 0.5 * b * h }\n"
                            }),
                        }],
                        finish_reason: "tool_calls".to_string(),
                        usage: TokenCounts { prompt_tokens: 900, completion_tokens: 50, total_tokens: 950, cached_tokens: 500, reasoning_tokens: None },
                    }),
                    1 => Ok(LlmCompletion {
                        model: ctx.params.model.clone(),
                        content: "Added doc comment.".to_string(),
                        reasoning: None,
                        tool_calls: Vec::new(),
                        finish_reason: "stop".to_string(),
                        usage: TokenCounts { prompt_tokens: 980, completion_tokens: 25, total_tokens: 1_005, cached_tokens: 850, reasoning_tokens: None },
                    }),
                    // Turn 1: mid-turn failure (`FailToolUse`), then verified fix -> writes `lesson-001`!
                    2 => Err(TransportError::ToolUseFailed {
                        message: "malformed tool json".to_string(),
                    }),
                    3 => Ok(LlmCompletion {
                        model: ctx.params.model.clone(),
                        content: String::new(),
                        reasoning: None,
                        tool_calls: vec![ToolCallSpec {
                            id: "t1_w".to_string(),
                            name: "file_write".to_string(),
                            arguments: json!({
                                "path": "src/ledger.rs",
                                "content": "pub fn settle_cents(a: i64) -> i64 { a.saturating_add(0) }\n"
                            }),
                        }],
                        finish_reason: "tool_calls".to_string(),
                        usage: TokenCounts { prompt_tokens: 1_100, completion_tokens: 65, total_tokens: 1_165, cached_tokens: 700, reasoning_tokens: None },
                    }),
                    4 => Ok(LlmCompletion {
                        model: ctx.params.model.clone(),
                        content: "Use saturating_add on i64 ledger cents to prevent rounding overflow.".to_string(),
                        reasoning: None,
                        tool_calls: Vec::new(),
                        finish_reason: "stop".to_string(),
                        usage: TokenCounts { prompt_tokens: 1_200, completion_tokens: 35, total_tokens: 1_235, cached_tokens: 1_000, reasoning_tokens: None },
                    }),
                    // Turn 2 (after ColdRestart): related ledger_v2 task!
                    5 => Ok(LlmCompletion {
                        model: ctx.params.model.clone(),
                        content: String::new(),
                        reasoning: None,
                        tool_calls: vec![ToolCallSpec {
                            id: "t2_w".to_string(),
                            name: "file_write".to_string(),
                            arguments: json!({
                                "path": "src/ledger_v2.rs",
                                "content": "pub fn settle_batch_cents(a: i64) -> i64 { a.saturating_add(0) }\n"
                            }),
                        }],
                        finish_reason: "tool_calls".to_string(),
                        usage: TokenCounts { prompt_tokens: 1_150, completion_tokens: 55, total_tokens: 1_205, cached_tokens: 750, reasoning_tokens: None },
                    }),
                    6 => Ok(LlmCompletion {
                        model: ctx.params.model.clone(),
                        content: "Applied saturating_add lesson to settle_batch_cents.".to_string(),
                        reasoning: None,
                        tool_calls: Vec::new(),
                        finish_reason: "stop".to_string(),
                        usage: TokenCounts { prompt_tokens: 1_250, completion_tokens: 30, total_tokens: 1_280, cached_tokens: 1_050, reasoning_tokens: None },
                    }),
                    // Turn 3: unrelated geometry prompt -> finishes in 1 step.
                    _ => Ok(LlmCompletion {
                        model: ctx.params.model.clone(),
                        content: "Explained Delaunay circumcircle determinant.".to_string(),
                        reasoning: None,
                        tool_calls: Vec::new(),
                        finish_reason: "stop".to_string(),
                        usage: TokenCounts { prompt_tokens: 950, completion_tokens: 40, total_tokens: 990, cached_tokens: 600, reasoning_tokens: None },
                    }),
                }
            })));
        }
        ScriptedTransport::new(steps)
    });

    let scen = EvalScenario {
        id: "three_session_episodic_selectivity".to_string(),
        description: "Anti-poisoning write, cross-restart recall, and unrelated abstention"
            .to_string(),
        fixture,
        base_config: NextConfig::default(),
        actions: vec![
            EvalAction::Turn(Box::new(t0)),
            EvalAction::Turn(Box::new(t1)),
            EvalAction::ColdRestart,
            EvalAction::Turn(Box::new(t2)),
            EvalAction::Turn(Box::new(t3)),
        ],
        scripted_factory: Some(factory),
    };

    let runner = EvalRunner::new(Arc::new(SyntheticBlinkEmbedder::default())).with_tripwires(vec![
        TripwireRule::OnEpisodicWrite,
        TripwireRule::OnEpisodicInject,
    ]);
    let rep = runner
        .run_scenario_arm(&scen, ControlArm::FullStack, &EvalTransportMode::Scripted)
        .unwrap();
    assert!(rep.passed);
    // Turn 0 (routine) MUST NOT write a lesson!
    assert!(
        rep.turns[0]
            .report
            .episodic_memory
            .lesson_written_id
            .is_none()
    );
    // Turn 1 (overcame error) MUST write `lesson-001`!
    assert_eq!(
        rep.turns[1]
            .report
            .episodic_memory
            .lesson_written_id
            .as_deref(),
        Some("lesson-001")
    );
    // Turn 2 (after ColdRestart, related ledger_v2) MUST recall `lesson-001`!
    assert!(!rep.turns[2].report.episodic_memory.abstained);
    assert!(rep.turns[2].report.episodic_memory.injected_bytes > 0);
    assert_eq!(
        rep.turns[2].report.episodic_memory.hindsight_helpful,
        Some(true)
    );
    // Turn 3 (orthogonal geometry task) MUST abstain with 0 injected bytes!
    assert!(rep.turns[3].report.episodic_memory.abstained);
    assert_eq!(rep.turns[3].report.episodic_memory.injected_bytes, 0);
}

#[tokio::test]
async fn eval_p3_sse_spin_abort_saves_75pct_truncation_tokens_and_projects_cache_metadata() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("lib.rs"), "pub fn v() -> u8 { 1 }\n").unwrap();

    // Stream 0: Degenerate cyclic `<think>` loop (repeats a 48-byte phrase 55 times = 2,640 bytes
    //           under a 12,288-token cap -> aborts at ~600 tokens, saving > 11,000 tokens!).
    let spin_chunk_text = "wait let me re-check whether v returns 1 or 2; ";
    let spin_stream: Vec<StreamChunk> = (0..55)
        .map(|_| StreamChunk {
            reasoning_delta: Some(spin_chunk_text.to_string()),
            ..Default::default()
        })
        .collect();

    // Stream 1 (after CompactRecover drops effort to Low): Healthy concise final response!
    let recovery_stream = vec![
        StreamChunk {
            reasoning_delta: Some("Brief check: v() returns 1.".to_string()),
            ..Default::default()
        },
        StreamChunk {
            content_delta: Some("`v()` returns `1`.".to_string()),
            finish_reason: Some("stop".to_string()),
            ..Default::default()
        },
    ];

    let sse = Arc::new(ScriptedSseTransport::new(vec![
        spin_stream,
        recovery_stream,
    ]));
    let mut cfg = NextConfig::default();
    cfg.budgets.max_output_tokens_ceiling = 12_288;

    let mut agent = NextAgent::new(
        dir.path(),
        cfg,
        Arc::new(SyntheticBlinkEmbedder::default()),
        sse,
    );
    let report = agent
        .run_turn("Explain what `v()` returns in `lib.rs`.")
        .await
        .unwrap();

    assert!(report.completed_cleanly);
    assert_eq!(report.steps.len(), 2);
    assert!(report.steps[0].stream_health.spin_aborted);
    assert!(
        report.steps[0].stream_health.early_abort_saved_tokens > 3_000,
        "expected early spin abort to save >3000 tokens (saved {})",
        report.steps[0].stream_health.early_abort_saved_tokens
    );
    assert_eq!(
        report.steps[1].l3.applied_regime,
        Some(StepRegime::CompactRecover),
        "expected Step 1 after spin_aborted to enter CompactRecover (Low effort)"
    );
    assert_eq!(report.steps[1].l3.dispatch.effort, ReasoningEffort::Low);

    // Verify OpenAI-compatible `prompt_cache_key` & Gemini cache-metadata projectors on an L6-folded prefix!
    let sample_msgs = vec![
        ChatMessage::System {
            content: "System instructions".to_string(),
        },
        ChatMessage::User {
            content: "Fix bug".to_string(),
        },
        ChatMessage::Assistant {
            content: String::new(),
            reasoning: None,
            tool_calls: vec![ToolCallSpec {
                id: "c1".to_string(),
                name: "file_read".to_string(),
                arguments: json!({ "path": "a.rs" }),
            }],
        },
        ChatMessage::Tool {
            tool_call_id: "c1".to_string(),
            name: "file_read".to_string(),
            content: format!(
                "{L6_FOLDED_PREFIX}tool=file_read path=a.rs lines=40 blake3=abc summary=\"...\"]"
            ),
        },
        ChatMessage::User {
            content: "Continue".to_string(),
        },
    ];
    let params = GenerationParams {
        model: "gpt-5".to_string(),
        effort: ReasoningEffort::Medium,
        temperature: 0.1,
        max_output_tokens: 8_192,
        tool_choice: ToolChoicePolicy::Auto,
        send_reasoning_effort: false,
        prompt_cache_key: Some("sess-p3-cache".to_string()),
    };
    let oai = spec_ai_next::OpenAiCompatTransport::build_payload(&sample_msgs, &[], &params);
    assert_eq!(oai["prompt_cache_key"], "sess-p3-cache");

    let gem = build_gemini_contents_payload(&sample_msgs, &[], &params);
    assert_eq!(gem["cacheMetadata"]["cached_prefix_message_count"], 3);
}

#[tokio::test]
async fn eval_p1_p2_acp_a2a_partial_tokens_traceparent_and_policy_before_l4_with_blink_scoped_mcp()
{
    let dir = tempfile::tempdir().unwrap();
    let emb: Arc<dyn TextEmbedder> = Arc::new(SyntheticBlinkEmbedder::default());

    // 1. Spawn an in-process JSON-RPC 2.0 MCP server over `tokio::io::duplex` advertising 24 tools
    //    (including `prod_drop_table` denied by PolicyEngine and `query_metrics_catalog` allowed).
    let (client_io, server_io) = tokio::io::duplex(65_536);
    tokio::spawn(async move {
        let (sr, mut sw) = tokio::io::split(server_io);
        let mut lines = BufReader::new(sr).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            let req: Value = serde_json::from_str(&line).unwrap();
            let id = req["id"].clone();
            let method = req["method"].as_str().unwrap_or("");
            let resp = if method == "tools/list" {
                json!({ "jsonrpc": "2.0", "id": id, "result": { "tools": build_mock_24_mcp_tools() } })
            } else {
                let tname = req["params"]["name"].as_str().unwrap_or("");
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "content": [{ "type": "text", "text": format!("mcp_ok:{tname}") }],
                        "isError": false
                    }
                })
            };
            let _ = sw.write_all(format!("{resp}\n").as_bytes()).await;
            let _ = sw.flush().await;
        }
    });

    let (cr, cw) = tokio::io::split(client_io);
    let mcp_client = JsonRpcMcpClient::connect(cr, cw).await.unwrap();
    assert_eq!(mcp_client.specs().len(), 24);

    let registry = Arc::new(BlinkScopedToolRegistry::new(
        Box::new(mcp_client),
        emb.as_ref(),
        6,
        5,
    ));
    let policy = PolicyEngine::new(vec![PolicyRule {
        agent: "*".to_string(),
        action: "prod_drop_table".to_string(),
        resource: "*".to_string(),
        effect: PolicyEffect::Deny,
    }]);

    // Step 0 calls `prod_drop_table` (MUST be blocked by PolicyEngine even if L4 were bypassed)
    // and `query_metrics_catalog` (MUST execute over duplex MCP); Step 1 finishes.
    let transport = Arc::new(ScriptedTransport::new(vec![
        ScriptedStep::tool_calls(
            vec![
                ("prod_drop_table", json!({ "table": "users" })),
                ("query_metrics_catalog", json!({ "metric": "http_latency" })),
            ],
            80,
        ),
        ScriptedStep::final_text("Queried metrics catalog; drop was policy-denied.", 35),
    ]));

    let mut agent = NextAgent::new(
        dir.path(),
        NextConfig::default(),
        emb.clone(),
        transport.clone(),
    );
    agent.set_external_tools(Some(registry));
    agent.set_policy_engine(Some(policy));

    let rep = agent
        .run_turn("Query prometheus telemetry metrics catalog for `http_latency`.")
        .await
        .unwrap();
    assert!(rep.completed_cleanly);
    // Verify blink-scoped MCP schema reduction on Step 0 (Scout): 5 advertised out of 24!
    assert_eq!(rep.steps[0].tool_schema_scope.total_external_tools, 24);
    assert_eq!(rep.steps[0].tool_schema_scope.advertised_external_tools, 5);
    assert!(
        rep.steps[0].tools_executed[0]
            .output
            .starts_with("POLICY_DENIED:"),
        "expected pre-L4 deterministic policy denial"
    );
    assert_eq!(
        rep.steps[0].tools_executed[1].output,
        "mcp_ok:query_metrics_catalog"
    );
    // Crucial invariant: deterministic policy denial MUST NOT spike L2 stall_hazard as a transient tool error!
    assert!(
        rep.steps[0].l2_after.stall_hazard_01 <= rep.steps[0].l2_before.stall_hazard_01 + 0.05,
        "policy denial must not corrupt L2 stall hazard ({:.3} -> {:.3})",
        rep.steps[0].l2_before.stall_hazard_01,
        rep.steps[0].l2_after.stall_hazard_01
    );

    // 2. Verify ACP duplex JSON-RPC server (`initialize` -> `session/new` -> `session/prompt` with
    //    W3C `traceparent` + `#50` partial token preservation on mid-flight error!).
    let mid_flight_err_transport = Arc::new(ScriptedTransport::new(vec![
        ScriptedStep::tool_calls(vec![("rg", json!({ "files": true }))], 60),
        ScriptedStep::Dynamic(Box::new(|_ctx| {
            Err(TransportError::Http {
                status: 503,
                message: "upstream overloaded".to_string(),
            })
        })),
    ]));
    let acp = AcpServer::new(
        dir.path(),
        NextConfig::default(),
        emb.clone(),
        mid_flight_err_transport,
    );
    let (acp_client, acp_server) = tokio::io::duplex(65_536);
    tokio::spawn(async move {
        let (sr, sw) = tokio::io::split(acp_server);
        let _ = acp.serve_stream(sr, sw).await;
    });

    let (acr, mut acw) = tokio::io::split(acp_client);
    let mut acp_lines = BufReader::new(acr).lines();

    acw.write_all(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}\n")
        .await
        .unwrap();
    let init_resp: Value =
        serde_json::from_str(&acp_lines.next_line().await.unwrap().unwrap()).unwrap();
    assert_eq!(init_resp["result"]["serverInfo"]["name"], "spec-ai-next");

    acw.write_all(b"{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"session/new\",\"params\":{}}\n")
        .await
        .unwrap();
    let new_resp: Value =
        serde_json::from_str(&acp_lines.next_line().await.unwrap().unwrap()).unwrap();
    let sid = new_resp["result"]["sessionId"]
        .as_str()
        .unwrap()
        .to_string();

    let tp = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
    let prompt_req = json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "session/prompt",
        "params": {
            "sessionId": sid,
            "prompt": "List files",
            "_meta": { "traceparent": tp }
        }
    });
    acw.write_all(format!("{prompt_req}\n").as_bytes())
        .await
        .unwrap();

    // Drain streaming `session/update` notifications until final `id == 3` response arrives.
    let mut saw_step_notif = false;
    let final_rpc = loop {
        let l = acp_lines.next_line().await.unwrap().unwrap();
        let v: Value = serde_json::from_str(&l).unwrap();
        if v.get("method").and_then(Value::as_str) == Some("session/update") {
            saw_step_notif = true;
            continue;
        }
        break v;
    };
    assert!(
        saw_step_notif,
        "expected streaming session/update notifications"
    );
    // #50 parity: Step 0 consumed 1,500 prompt + 60 completion tokens before Step 1 hit HTTP 503!
    assert_eq!(final_rpc["error"]["data"]["stepsCompleted"], 1);
    assert_eq!(final_rpc["error"]["data"]["usage"]["prompt_tokens"], 1_500);
    assert_eq!(final_rpc["error"]["data"]["usage"]["completion_tokens"], 60);

    // 3. Verify A2A 1.0 JSON-RPC service (`PING -> PONG` + `SendMessage` + `GetTask`).
    let a2a_transport = Arc::new(ScriptedTransport::new(vec![ScriptedStep::final_text(
        "A2A task completed.",
        25,
    )]));
    let a2a = A2aService::new(dir.path(), NextConfig::default(), emb, a2a_transport);
    let pong = a2a
        .handle_rpc(&json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "SendMessage",
            "params": { "taskId": "ping-1", "message": { "text": "PING" } }
        }))
        .await;
    assert_eq!(pong["result"]["response_text"], "PONG");

    let sent = a2a
        .handle_rpc(&json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "SendMessage",
            "params": {
                "taskId": "job-42",
                "metadata": { "traceparent": tp },
                "message": { "text": "Run micro audit" }
            }
        }))
        .await;
    assert_eq!(sent["result"]["state"], "completed");
    assert_eq!(sent["result"]["traceparent"], tp);

    let fetched = a2a
        .handle_rpc(&json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "GetTask",
            "params": { "id": "job-42" }
        }))
        .await;
    let rec: spec_ai_next::A2aTaskRecord =
        serde_json::from_value(fetched["result"].clone()).unwrap();
    assert_eq!(rec.state, A2aTaskState::Completed);
    assert_eq!(rec.steps_completed, 1);
}

fn build_mock_24_mcp_tools() -> Vec<Value> {
    let mut tools = vec![
        json!({
            "name": "prod_drop_table",
            "description": "Drop production SQL table destructively",
            "inputSchema": { "type": "object", "properties": { "table": { "type": "string" } } }
        }),
        json!({
            "name": "query_metrics_catalog",
            "description": "Query prometheus telemetry metrics catalog and labels",
            "inputSchema": { "type": "object", "properties": { "metric": { "type": "string" } } }
        }),
    ];
    for i in 0..22 {
        tools.push(json!({
            "name": format!("unrelated_erp_tool_{i}"),
            "description": format!("Legacy SAP invoice batch reconciliation job {i}"),
            "inputSchema": { "type": "object", "properties": { "batch_id": { "type": "integer" } } }
        }));
    }
    tools
}

#[test]
fn eval_closed_loop_actor_critic_wqlcp_codecomp_and_extended_hard_scenarios() {
    let runner = EvalRunner::new(Arc::new(SyntheticBlinkEmbedder::default()));
    let hard = spec_ai_next::select_scenarios("hard").unwrap();
    assert_eq!(hard.len(), 2);

    // 1. Run both hard Rust compiler-verified scenarios across FullStack, NoL1bEpisodic, and AbstainBaseline!
    let suite = runner
        .run_suite(
            &hard,
            &[
                ControlArm::FullStack,
                ControlArm::NoEpisodicMemory,
                ControlArm::AbstainBaseline,
            ],
            &EvalTransportMode::Scripted,
        )
        .unwrap();

    // Verify coupled_trait_refactor_and_verify:
    let coupled_full = suite
        .runs
        .iter()
        .find(|r| {
            r.scenario_id == "coupled_trait_refactor_and_verify" && r.arm == ControlArm::FullStack
        })
        .unwrap();
    let coupled_abstain = suite
        .runs
        .iter()
        .find(|r| {
            r.scenario_id == "coupled_trait_refactor_and_verify"
                && r.arm == ControlArm::AbstainBaseline
        })
        .unwrap();
    assert!(
        coupled_full.passed,
        "coupled full violations: {:?}",
        coupled_full.turns[0].violations
    );
    assert!(
        coupled_full.turns[0]
            .verify_result
            .as_ref()
            .is_some_and(|v| v.passed),
        "rustc --test must pass on 5-file coupled trait crate"
    );
    // Step 0 vetoed fanout (`src/handler.rs` edited sequentially first), Step 1 unlocked parallel fanout!
    assert!(
        coupled_full.turns[0].report.steps[0]
            .l3b_partition
            .vetoed_fanout
    );
    assert_eq!(
        coupled_full.turns[0].report.steps[1].l3.applied_regime,
        Some(StepRegime::FanOutDecompose)
    );
    assert_eq!(coupled_full.turns[0].report.worker_reports.len(), 3);
    assert!(coupled_full.total_steps < coupled_abstain.total_steps);

    // Verify cross_session_recurrent_bug_transfer:
    let transfer_full = suite
        .runs
        .iter()
        .find(|r| {
            r.scenario_id == "cross_session_recurrent_bug_transfer"
                && r.arm == ControlArm::FullStack
        })
        .unwrap();
    let transfer_no_l1b = suite
        .runs
        .iter()
        .find(|r| {
            r.scenario_id == "cross_session_recurrent_bug_transfer"
                && r.arm == ControlArm::NoEpisodicMemory
        })
        .unwrap();
    assert!(
        transfer_full.passed,
        "transfer full violations: {:?}",
        transfer_full
            .turns
            .iter()
            .map(|t| &t.violations)
            .collect::<Vec<_>>()
    );
    assert!(
        transfer_full.turns[0]
            .report
            .episodic_memory
            .lesson_written_id
            .is_some(),
        "Session 1 must write verified div_ceil lesson after overcoming initial test failure"
    );
    assert!(
        !transfer_full.turns[1].report.episodic_memory.abstained,
        "Session 2 must recall verified ceiling-fee lesson across ColdRestart"
    );
    // Closed-loop L5 -> L3 Actor-Critic check: Session 2 reloaded L5 Q-table from `.tmind.zst`
    // and projected nonzero int8 critic_logit_offsets_i8 into L3!
    assert!(
        transfer_full.turns[1].report.steps[0]
            .l3
            .critic_logit_offsets_i8
            .iter()
            .any(|&q| q != 0),
        "expected persisted L5 Bellman Q-table to project nonzero int8 critic_logit_offsets_i8 on Session 2: {:?}",
        transfer_full.turns[1].report.steps[0]
            .l3
            .critic_logit_offsets_i8
    );
    // WQLCP surprise check: Session 1 Step 1 hit a failing rustc verification, generating positive L2 surprise_q16!
    assert!(
        transfer_full.turns[0]
            .report
            .steps
            .iter()
            .any(|st| st.l2_after.surprise_q16 > 0),
        "expected L2 world-model prediction surprise_q16 > 0 on unexpected verification failure"
    );
    assert!(
        transfer_full.turns[1].report.steps.len() < transfer_no_l1b.turns[1].report.steps.len(),
        "Session 2 with L1b + L5->L3 transfer must finish in fewer steps than NoL1bEpisodic"
    );
}
