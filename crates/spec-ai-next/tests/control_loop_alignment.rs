//! Bounded, deterministic multi-layer component-alignment tests for `spec-ai-next`.
//!
//! Exercises `Blink` + `L0`..`L5` (`QKMeansAnomalyTrainer`, `PrototypeHead`, 2-layer `NeuralNetwork`
//! conjunction gate + 53-repo `DenseHead<10, 2>`, `LstmNetwork<16, 12, 8>`, `L3StepPolicy` trunk +
//! `DenseHead<16, 5>` + `QAbstentionGate` + `QTemporalUncertainty`, `TOOL_GATE_GBDT`, and `L5`
//! `QLearner` Bellman critic) in `< 200 ms` with zero network calls.

use serde_json::json;
use spec_ai_next::layers::l3_step_policy::PRIOR_HEAD_WEIGHTS;
use spec_ai_next::{
    ControlLoopHook, L1IntakeLayer, ModelTierRoutes, NeuralControlConfig, NeuralControlStack,
    NextAgent, NextConfig, OpenAiCompatTransport, ReasoningEffort, RegimeMask, ScriptedStep,
    ScriptedTransport, StepControlFrame, StepOverride, StepRegime, SyntheticBlinkEmbedder,
    TaskArchetype, TextEmbedder, ToolGateVerdict,
};
use std::sync::{Arc, Mutex};

struct RecordingHook {
    frames: Mutex<Vec<StepControlFrame>>,
    force_abstain_on_step: Option<usize>,
}

impl RecordingHook {
    fn new(force_abstain_on_step: Option<usize>) -> Self {
        Self {
            frames: Mutex::new(Vec::new()),
            force_abstain_on_step,
        }
    }
}

impl ControlLoopHook for RecordingHook {
    fn before_step(
        &self,
        step_index: usize,
        _instant_sensors: &mut [f32; 20],
        _mask: &mut RegimeMask,
    ) -> Option<StepOverride> {
        if self.force_abstain_on_step == Some(step_index) {
            return Some(StepOverride {
                force_applied_regime: Some(None),
                label: Some("forced_conformal_abstain".to_string()),
            });
        }
        None
    }

    fn after_step(&self, frame: &StepControlFrame) {
        self.frames.lock().unwrap().push(frame.clone());
    }
}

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

#[test]
fn bounded_l0_blink_mahalanobis_separates_familiar_domain_from_novel_domain_and_persists_zst() {
    let emb = SyntheticBlinkEmbedder::default();
    let cfg = NeuralControlConfig::default();
    let mut stack = NeuralControlStack::new(&cfg);

    let familiar_corpus = [
        "jwt bearer token validation auth middleware login session",
        "jwt token expiry verification auth middleware refresh",
        "bearer auth header login session token signature check",
        "auth middleware jwt claims verification login handler",
        "verify bearer jwt session token auth middleware",
        "login handler jwt auth token validation claims",
    ];
    for sample in &familiar_corpus {
        let v = emb.embed(sample);
        stack.l0.observe(&v, true);
        stack.l0.learn_archetype(&v, TaskArchetype::LocalizedFix);
    }

    let in_cluster = emb.embed("jwt bearer auth middleware token session check");
    let novel_domain =
        emb.embed("cholesky Householder matrix eigenvalue qr singular value decomposition");

    let fam_out = stack.l0.observe(&in_cluster, false);
    let nov_out = stack.l0.observe(&novel_domain, false);

    assert!(
        nov_out.anomaly_score_q8 > fam_out.anomaly_score_q8 * 2,
        "expected novel domain Q8 Mahalanobis score ({}) > 2x familiar ({})",
        nov_out.anomaly_score_q8,
        fam_out.anomaly_score_q8
    );
    assert_eq!(
        fam_out.dominant_archetype,
        Some(TaskArchetype::LocalizedFix)
    );

    // Verify `.tmind.zst` zstd snapshot round-trip preserves all 6 layers.
    let dir = tempfile::tempdir().unwrap();
    let snap_path = dir.path().join("control.tmind.zst");
    stack.save_zst(&snap_path).unwrap();

    let mut restored = NeuralControlStack::new(&cfg);
    restored.load_zst(&snap_path, &cfg).unwrap();
    let fam_restored = restored.l0.observe(&in_cluster, false);
    assert_eq!(
        fam_restored.dominant_archetype,
        Some(TaskArchetype::LocalizedFix)
    );
    assert_eq!(restored.l0.observations(), stack.l0.observations());
}

#[test]
fn bounded_l1_mlp_conjunction_gates_repo_graph_only_on_parametric_blind_spot() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join("src")).unwrap();
    std::fs::write(
        dir.path().join("src/router.rs"),
        "pub fn route_backpressure_frame() {}\npub struct BackpressureRouter;\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("src/storage.rs"),
        "pub fn compact_wal_segments() {}\n",
    )
    .unwrap();

    let emb = SyntheticBlinkEmbedder::default();
    let mut stack = NeuralControlStack::new(&NeuralControlConfig::default());

    // Case A: Explicit file named + read-only narrow audit -> Gate 0 stays DORMANT (top_k == 0)!
    let narrow = "Read-only audit: list functions in `src/router.rs`. Do not modify files.";
    let l0_a = stack.l0.observe(&emb.embed(narrow), false);
    let ps_a = spec_ai_next::layers::analyze_prompt_structure(narrow, None);
    assert_eq!(ps_a.explicit_files, vec!["src/router.rs".to_string()]);
    assert!(ps_a.is_read_only);
    let f1_a = L1IntakeLayer::build_features(&l0_a, &ps_a, 0, 2, true, false);
    let dec_a = stack.l1.evaluate(&f1_a, false);
    assert_eq!(
        dec_a.repo_graph_top_k, 0,
        "explicit narrow scout must keep Repo Graph dormant: gates={:?}",
        dec_a.gates
    );

    // Case B: Zero explicit files + non-trivial architectural bug -> Gate 0 OPENS!
    let blind_spot = "Diagnose why `route_backpressure_frame` drops frames under load across `BackpressureRouter` and fix the flow-control bug.";
    let v_b = emb.embed(blind_spot);
    let l0_b = stack.l0.observe(&v_b, false);
    let ps_b = spec_ai_next::layers::analyze_prompt_structure(blind_spot, None);
    assert!(ps_b.explicit_files.is_empty());
    let f1_b = L1IntakeLayer::build_features(&l0_b, &ps_b, 0, 2, true, false);
    let dec_b = stack.l1.evaluate(&f1_b, false);
    assert!(
        dec_b.repo_graph_top_k >= 5,
        "pathless architectural prompt must open L1 Repo Graph conjunction gate: gates={:?}",
        dec_b.gates
    );

    let hubs = spec_ai_next::context::select_top_repo_hubs(
        dir.path(),
        blind_spot,
        &v_b,
        &ps_b.explicit_files,
        &emb,
        &stack.l1,
        dec_b.repo_graph_top_k,
    );
    assert!(!hubs.is_empty());
    assert_eq!(
        hubs[0].rel_path, "src/router.rs",
        "53-repo DenseHead<10, 2> + blink must rank src/router.rs #1"
    );
}

#[tokio::test]
async fn bounded_l2_lstm_and_l3_policy_pulse_deep_diagnose_and_recover_truncation() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("calc.py"),
        "def add(a, b):\n    return a - b\n",
    )
    .unwrap();

    let scripted = ScriptedTransport::new(vec![
        // Step 0: Scout -> read calc.py
        ScriptedStep::tool_calls(vec![("file_read", json!({"path": "calc.py"}))], 90),
        // Step 1: PreciseEdit -> edit calc.py (still buggy so post-edit verify fails!)
        ScriptedStep::tool_calls(
            vec![(
                "file_edit",
                json!({"path": "calc.py", "old_string": "return a - b", "new_string": "return a * b"}),
            )],
            140,
        ),
        // Step 2: PreciseEdit -> run post-edit unittest via shell (exits 1 with FAILED!)
        ScriptedStep::tool_calls(
            vec![(
                "shell",
                json!({"command": "python3 -c 'import sys; sys.stderr.write(\"FAILED (failures=2)\\n\"); sys.exit(1)'"}),
            )],
            80,
        ),
        // Step 3: L2 stall_hazard + acute failure MUST pulse DeepDiagnose (`deep-120b`, High)!
        // Agent inspects file with `offset=1, limit=5` so L4 doesn't deduplicate if epoch matched.
        ScriptedStep::tool_calls(
            vec![(
                "file_read",
                json!({"path": "calc.py", "offset": 1, "limit": 5}),
            )],
            200,
        ),
        // Step 4: Pulse cleared after clean read! Fault-inject empty `finish_reason = "length"` spin!
        ScriptedStep::empty_length_truncation(
            "spinning in hidden reasoning without emitting tool...",
        ),
        // Step 5: L3 MUST switch to `CompactRecover` (`Effort::Low`, `max_output_tokens = 12_288` ceiling)!
        ScriptedStep::tool_calls(
            vec![(
                "file_edit",
                json!({"path": "calc.py", "old_string": "return a * b", "new_string": "return a + b"}),
            )],
            130,
        ),
        // Step 6: Passing verification check!
        ScriptedStep::tool_calls(
            vec![("shell", json!({"command": "python3 -c 'print(\"OK\")'"}))],
            60,
        ),
        // Step 7: Final answer
        ScriptedStep::final_text("Fixed `add` in `calc.py` and verified.", 40),
    ]);

    let emb = Arc::new(SyntheticBlinkEmbedder::default());
    let hook = Arc::new(RecordingHook::new(None));
    let mut agent = NextAgent::new(dir.path(), test_config(), emb, Arc::new(scripted.clone()));
    agent.set_hook(Some(hook.clone()));

    let prompt = "Fix `add` in `calc.py` and run unittest verification.";
    let report = agent.run_turn(prompt).await.unwrap();
    assert!(report.completed_cleanly);
    assert_eq!(
        std::fs::read_to_string(dir.path().join("calc.py")).unwrap(),
        "def add(a, b):\n    return a + b\n"
    );

    let frames = hook.frames.lock().unwrap();
    assert_eq!(frames.len(), 8);

    // Step 0: Scout -> scout-20b, Low, 4096
    assert_eq!(frames[0].l3.applied_regime, Some(StepRegime::Scout));
    assert_eq!(frames[0].l3.dispatch.model, "scout-20b");
    assert_eq!(frames[0].l3.dispatch.effort, ReasoningEffort::Low);
    assert_eq!(frames[0].l3.dispatch.max_output_tokens, 4_096);

    // Step 3 (immediately after post-edit failing shell check): DeepDiagnose pulse!
    assert_eq!(frames[3].l3.applied_regime, Some(StepRegime::DeepDiagnose));
    assert_eq!(frames[3].l3.dispatch.model, "deep-120b");
    assert_eq!(frames[3].l3.dispatch.effort, ReasoningEffort::High);
    assert_eq!(frames[3].l3.dispatch.max_output_tokens, 12_288);
    assert!(
        frames[3].l2_before.stall_hazard_01 > frames[0].l2_before.stall_hazard_01,
        "L2 LSTM stall_hazard must rise after post-edit verification failure"
    );

    // Step 4: DeepDiagnose pulse MUST drop back after clean read!
    assert_ne!(
        frames[4].l3.applied_regime,
        Some(StepRegime::DeepDiagnose),
        "DeepDiagnose must be a 1-step pulse, not sticky across mechanical steps"
    );

    // Step 5 (immediately after empty length truncation): CompactRecover (`Low`, `12_288` ceiling)!
    assert_eq!(
        frames[5].l3.applied_regime,
        Some(StepRegime::CompactRecover)
    );
    assert_eq!(frames[5].l3.dispatch.effort, ReasoningEffort::Low);
    assert_eq!(frames[5].l3.dispatch.max_output_tokens, 12_288);

    // Prefix-cache invariant: recorded message counts grow strictly monotonically.
    let calls = scripted.parent_calls();
    for pair in calls.windows(2) {
        assert!(
            pair[1].message_count > pair[0].message_count,
            "append-only message array must never shrink or rewrite prefix"
        );
    }

    // ATIF-v1.6 export includes step_controller telemetry on every agent step.
    let atif = agent.build_atif(prompt, &report);
    assert_eq!(atif.schema_version, "ATIF-v1.6");
    assert_eq!(atif.steps.len(), 9); // 1 user + 8 agent steps
    assert_eq!(
        atif.steps[4]["metrics"]["extra"]["step_controller"]["applied_arm"],
        "deep_diagnose"
    );
}

#[tokio::test]
async fn bounded_l4_gbdt_blocks_semantic_search_loop_and_deduplicates_unchanged_reads() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("auth.rs"),
        "pub fn handle_login() -> bool { false }\n",
    )
    .unwrap();

    let scripted = ScriptedTransport::new(vec![
        // Step 0: first rg search + first file_read -> both Allowed
        ScriptedStep::tool_calls(
            vec![
                ("rg", json!({"pattern": "handle_login", "path": "auth.rs"})),
                ("file_read", json!({"path": "auth.rs"})),
            ],
            100,
        ),
        // Step 1: tweaked rg flags (semantic duplicate!) + redundant file_read -> Blocked & Deduplicated by L4 GBDT!
        ScriptedStep::tool_calls(
            vec![
                (
                    "rg",
                    json!({"pattern": "handle_login", "path": "auth.rs", "case_insensitive": true}),
                ),
                ("file_read", json!({"path": "auth.rs"})),
            ],
            100,
        ),
        // Step 2: mutate auth.rs -> advances L4 mutation_epoch!
        ScriptedStep::tool_calls(
            vec![(
                "file_edit",
                json!({"path": "auth.rs", "old_string": "false", "new_string": "true"}),
            )],
            110,
        ),
        // Step 3: re-read auth.rs after edit -> Allowed again!
        ScriptedStep::tool_calls(vec![("file_read", json!({"path": "auth.rs"}))], 80),
        ScriptedStep::final_text("Updated auth.rs.", 25),
    ]);

    let emb = Arc::new(SyntheticBlinkEmbedder::default());
    let mut agent = NextAgent::new(dir.path(), test_config(), emb, Arc::new(scripted));
    let report = agent
        .run_turn("Audit and fix `handle_login` in `auth.rs`.")
        .await
        .unwrap();

    assert_eq!(report.steps[0].l4_traces[0].verdict, ToolGateVerdict::Allow);
    assert_eq!(report.steps[0].l4_traces[1].verdict, ToolGateVerdict::Allow);

    // Step 1: L4 GBDT catches semantic search loop AND deduplicates unchanged file_read!
    assert!(
        matches!(
            report.steps[1].l4_traces[0].verdict,
            ToolGateVerdict::BlockAndSteer { .. }
        ),
        "expected semantic rg loop block, got {:?}",
        report.steps[1].l4_traces[0]
    );
    assert!(
        matches!(
            report.steps[1].l4_traces[1].verdict,
            ToolGateVerdict::DeduplicateCached { .. }
        ),
        "expected unchanged file_read dedup, got {:?}",
        report.steps[1].l4_traces[1]
    );

    // Step 3 (post-mutation): file_read is Allowed fresh!
    assert_eq!(report.steps[3].l4_traces[0].verdict, ToolGateVerdict::Allow);
}

#[tokio::test]
async fn bounded_fanout_spawns_isolated_tinymind_workers_and_l5_credits_early_decompose() {
    let dir = tempfile::tempdir().unwrap();
    for (name, factor) in [
        ("mod_a.py", 2),
        ("mod_b.py", 3),
        ("mod_c.py", 5),
        ("mod_d.py", 7),
    ] {
        std::fs::write(
            dir.path().join(name),
            format!("def run(x):\n    return x * {}\n", factor + 1),
        )
        .unwrap();
    }

    let scripted = ScriptedTransport::new(vec![
        // Parent Step 0: L3 selects FanOutDecompose -> parent dispatches 2 concurrent workers via `jobs`!
        ScriptedStep::tool_calls(
            vec![(
                "jobs",
                json!({
                    "action": "run_parallel_workers",
                    "workers": [
                        {"id": "w_a", "task": "Fix mod_a.py factor to 2", "inputs": ["mod_a.py"], "apply": true},
                        {"id": "w_b", "task": "Fix mod_b.py factor to 3", "inputs": ["mod_b.py"], "apply": true}
                    ]
                }),
            )],
            180,
        ),
        ScriptedStep::final_text("Delegated and applied parallel worker slices.", 40),
    ])
    .with_worker_handler(|ctx| {
        // Each worker runs at delegation_depth == 1:
        // - Step 0: worker reads its staged file (`Scout` -> `scout-20b`!)
        // - Step 1: worker edits its staged file (`PreciseEdit` -> `coder-120b`!)
        // - Step 2: worker finishes cleanly.
        let user_msg = ctx
            .messages
            .iter()
            .find_map(|m| match m {
                spec_ai_next::ChatMessage::User { content } => Some(content.as_str()),
                _ => None,
            })
            .unwrap_or("");
        let (target_file, old_s, new_s) = if user_msg.contains("mod_a.py") {
            ("mod_a.py", "return x * 3", "return x * 2")
        } else {
            ("mod_b.py", "return x * 4", "return x * 3")
        };

        let calls = match ctx.step_index {
            0 => vec![spec_ai_next::ToolCallSpec {
                id: format!("wcall_{}_0", ctx.call_seq),
                name: "file_read".to_string(),
                arguments: json!({"path": target_file}),
            }],
            1 => vec![spec_ai_next::ToolCallSpec {
                id: format!("wcall_{}_1", ctx.call_seq),
                name: "file_edit".to_string(),
                arguments: json!({"path": target_file, "old_string": old_s, "new_string": new_s}),
            }],
            _ => Vec::new(),
        };
        let finish = if calls.is_empty() {
            "stop"
        } else {
            "tool_calls"
        };
        Ok(spec_ai_next::LlmCompletion {
            model: ctx.params.model.clone(),
            content: if calls.is_empty() {
                format!("Updated {target_file}")
            } else {
                String::new()
            },
            reasoning: None,
            tool_calls: calls,
            finish_reason: finish.to_string(),
            usage: spec_ai_next::TokenCounts {
                prompt_tokens: 600,
                completion_tokens: 75,
                total_tokens: 675,
                cached_tokens: 450, reasoning_tokens: None,
            },
        })
    });

    let emb = Arc::new(SyntheticBlinkEmbedder::default());
    let mut agent = NextAgent::new(dir.path(), test_config(), emb, Arc::new(scripted.clone()));
    let prompt =
        "Refactor 4 independent modules: `mod_a.py`, `mod_b.py`, `mod_c.py`, and `mod_d.py`.";
    let report = agent.run_turn(prompt).await.unwrap();

    assert!(report.completed_cleanly);
    // Parent Step 0 selected FanOutDecompose and highlighted `jobs` as tool #0!
    assert_eq!(
        report.steps[0].l3.applied_regime,
        Some(StepRegime::FanOutDecompose)
    );
    assert_eq!(
        report.steps[0].directive_injected.as_deref(),
        Some("fan_out_parallel")
    );
    assert!(
        report.steps[0].l3.dispatch.highlight_jobs_tool,
        "FanOutDecompose must set highlight_jobs_tool=true"
    );
    assert!(
        scripted.parent_calls()[0]
            .tool_names
            .contains(&"jobs".to_string()),
        "jobs tool must remain declared in canonical position"
    );

    // Both isolated worker sandboxes ran their own L0..L5 stack and applied blake3-checked artifacts!
    assert_eq!(report.worker_reports.len(), 2);
    for w in &report.worker_reports {
        assert!(w.succeeded);
        // Step 0 inside worker was `Scout` (`scout-20b`), followed by `PreciseEdit` (`coder-120b`)!
        assert_eq!(w.models_used[0], "scout-20b");
        assert!(w.models_used.contains(&"coder-120b".to_string()));
        assert!(!w.regimes_used.contains(&"fan_out_decompose".to_string()));
    }
    assert!(
        std::fs::read_to_string(dir.path().join("mod_a.py"))
            .unwrap()
            .contains("return x * 2")
    );
    assert!(
        std::fs::read_to_string(dir.path().join("mod_b.py"))
            .unwrap()
            .contains("return x * 3")
    );
    assert_eq!(
        report.files_mutated,
        vec!["mod_a.py".to_string(), "mod_b.py".to_string()]
    );

    // L5 Bellman Q-table credited Step 0's `(multi_file_state, FanOutDecompose)` entry (> 0)!
    let s0_macro = spec_ai_next::L5EpisodeCritic::encode_macro_state(false, false, true, false);
    let q_fanout = agent
        .control_stack()
        .l5
        .q_value_f32(s0_macro, StepRegime::FanOutDecompose);
    assert!(
        q_fanout > 0.0,
        "L5 Bellman backup must assign positive Q-value to early FanOutDecompose: {q_fanout}"
    );
}

#[tokio::test]
async fn bounded_hook_forces_abstention_and_fault_injects_tool_use_failed_and_checks_wire_payload()
{
    let dir = tempfile::tempdir().unwrap();
    let scripted = ScriptedTransport::new(vec![
        // Step 0: Hook forces conformal abstention -> baseline `8,192` floor; provider returns 400 tool_use_failed!
        ScriptedStep::FailToolUse("invalid tool arguments JSON".to_string()),
        // Step 1: Parse failure clamps temperature to 0.0 and updates L3 weights while preserving masked arms!
        ScriptedStep::final_text("Recovered cleanly.", 30),
    ]);

    let emb = Arc::new(SyntheticBlinkEmbedder::default());
    let hook = Arc::new(RecordingHook::new(Some(0)));
    let mut agent = NextAgent::new(dir.path(), test_config(), emb, Arc::new(scripted));
    agent.set_hook(Some(hook));

    let report = agent.run_turn("Check `main.rs`.").await.unwrap();
    assert!(report.completed_cleanly);
    assert_eq!(report.steps.len(), 2);

    // Step 0: Hook forced abstention (`applied_regime == None`, `max_output_tokens == 8_192`) + masked SGD fired!
    assert!(report.steps[0].l3.abstained);
    assert_eq!(report.steps[0].l3.applied_regime, None);
    assert_eq!(report.steps[0].l3.dispatch.max_output_tokens, 8_192);
    assert_eq!(
        report.steps[0].online_update_trigger.as_deref(),
        Some("tool_use_failed")
    );
    assert!(report.steps[0].weight_delta_l2 > 0.0);

    // Masked arms (`CompactRecover` & `FanOutDecompose`) preserved their calibrated prior weights verbatim!
    assert_eq!(
        report.snapshot_after.l3.head_weights[StepRegime::CompactRecover as usize],
        PRIOR_HEAD_WEIGHTS[StepRegime::CompactRecover as usize].to_vec()
    );
    assert_eq!(
        report.snapshot_after.l3.head_weights[StepRegime::FanOutDecompose as usize],
        PRIOR_HEAD_WEIGHTS[StepRegime::FanOutDecompose as usize].to_vec()
    );

    // Step 1: Parse failure escalates off 20b Scout onto 120b PreciseEdit and clamps temperature to 0.0!
    assert_eq!(
        report.steps[1].l3.applied_regime,
        Some(StepRegime::PreciseEdit)
    );
    assert_eq!(report.steps[1].l3.dispatch.model, "coder-120b");
    assert_eq!(report.steps[1].l3.dispatch.temperature, 0.0);

    // Verify OpenAiCompatTransport wire payload projection directly.
    let wire = OpenAiCompatTransport::build_payload(
        &[spec_ai_next::ChatMessage::User {
            content: "ping".to_string(),
        }],
        &[],
        &spec_ai_next::GenerationParams {
            model: "openai/gpt-oss-20b".to_string(),
            effort: ReasoningEffort::Low,
            temperature: 0.0,
            max_output_tokens: 4_096,
            tool_choice: spec_ai_next::ToolChoicePolicy::Auto,
            send_reasoning_effort: true,
            prompt_cache_key: Some("sess-test-123".to_string()),
        },
    );
    assert_eq!(wire["model"], "openai/gpt-oss-20b");
    assert_eq!(wire["reasoning_effort"], "low");
    assert_eq!(wire["max_completion_tokens"], 4_096);
    assert_eq!(wire["temperature"], 0.0);
    assert_eq!(wire["prompt_cache_key"], "sess-test-123");
}

#[tokio::test]
async fn blocked_search_loop_pauses_search_until_another_tool_runs() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("sample.html"), "hello").unwrap();
    let search = || ScriptedStep::tool_calls(vec![("rg", json!({"pattern":"hello"}))], 10);
    let transport = Arc::new(ScriptedTransport::new(vec![
        search(),
        search(),
        search(),
        ScriptedStep::tool_calls(vec![("file_read", json!({"path":"sample.html"}))], 10),
        ScriptedStep::final_text("Found hello", 10),
    ]));
    let mut agent = NextAgent::new(
        dir.path(),
        test_config(),
        Arc::new(SyntheticBlinkEmbedder::default()),
        transport.clone(),
    );
    let report = agent.run_turn("Find hello in sample.html.").await.unwrap();
    assert!(report.completed_cleanly);
    let calls = transport.recorded_calls();
    let has_search = |i: usize| calls[i].tool_names.iter().any(|name| name == "rg");
    assert!(has_search(2));
    assert_eq!(calls[3].tool_names, ["file_read"]);
    assert!(calls[3].last_message_preview.contains("sample.html"));
    assert!(has_search(4));
}

#[tokio::test]
async fn repeated_rejections_replace_repair_hint_and_explain_incomplete_turn() {
    let dir = tempfile::tempdir().unwrap();
    let transport = Arc::new(ScriptedTransport::new(
        (0..4)
            .map(|_| ScriptedStep::FailToolUse("private provider body".into()))
            .collect(),
    ));
    let mut agent = NextAgent::new(
        dir.path(),
        test_config(),
        Arc::new(SyntheticBlinkEmbedder::default()),
        transport.clone(),
    );
    let report = agent.run_turn("Inspect the sample.").await.unwrap();
    assert!(!report.completed_cleanly);
    assert!(!report.memory.written);
    assert_eq!(report.stop_reason, "tool_use_failed_exhausted");
    assert!(report.final_response.contains("rejected"));
    let calls = transport.recorded_calls();
    assert_eq!(calls.len(), 4);
    for retry in &calls[1..] {
        assert_eq!(retry.message_count, calls[0].message_count + 1);
        assert!(!retry.last_message_preview.contains("private provider body"));
    }
}

#[tokio::test]
async fn malformed_shell_call_switches_to_script_then_restores_shell() {
    let dir = tempfile::tempdir().unwrap();
    let transport = Arc::new(ScriptedTransport::new(vec![
        ScriptedStep::Dynamic(Box::new(|_| {
            Err(spec_ai_next::ToolFailure::ShellJson.into())
        })),
        ScriptedStep::tool_calls(
            vec![("file_write", json!({"path":"check.js","content":"void 0"}))],
            10,
        ),
        ScriptedStep::final_text("Wrote check.js", 10),
    ]));
    let mut agent = NextAgent::new(
        dir.path(),
        test_config(),
        Arc::new(SyntheticBlinkEmbedder::default()),
        transport.clone(),
    );
    assert!(
        agent
            .run_turn("Prepare a check.")
            .await
            .unwrap()
            .completed_cleanly
    );
    let calls = transport.recorded_calls();
    let shell = |i: usize| calls[i].tool_names.iter().any(|tool| tool == "shell");
    assert!(shell(0) && !shell(1) && shell(2));
    assert!(calls[1].last_message_preview.contains("file_write"));
}

#[tokio::test]
async fn identical_classified_failures_do_not_repeat_the_same_repair() {
    let dir = tempfile::tempdir().unwrap();
    let reject = || {
        ScriptedStep::Dynamic(Box::new(|_| {
            Err(spec_ai_next::ToolFailure::Undeclared.into())
        }))
    };
    let transport = Arc::new(ScriptedTransport::new(vec![
        reject(),
        reject(),
        reject(),
        ScriptedStep::final_text("Unexpected", 10),
    ]));
    let mut agent = NextAgent::new(
        dir.path(),
        test_config(),
        Arc::new(SyntheticBlinkEmbedder::default()),
        transport.clone(),
    );
    let report = agent.run_turn("Inspect sample.").await.unwrap();
    assert_eq!(report.stop_reason, "tool_use_failed_exhausted");
    assert!(!report.memory.written);
    let calls = transport.recorded_calls();
    assert_eq!(calls.len(), 3);
    assert_ne!(calls[1].last_message_preview, calls[2].last_message_preview);
    assert!(calls[2].last_message_preview.contains("file_read"));
}
