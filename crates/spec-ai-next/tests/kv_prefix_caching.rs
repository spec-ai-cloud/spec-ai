//! Bounded KV prefix-cache invariance tests.
//!
//! Ensures `tools` order, multi-turn `System` prompts, and parallel `jobs` worker `System`
//! prompts remain 100% byte-identical across regime transitions, episodic memory recall, and
//! multi-worker fan-out so OpenAI-compatible providers (OpenAI, Groq, vLLM, MLX) maximize KV prefix hits.

use async_trait::async_trait;
use serde_json::json;
use spec_ai_next::tools::ToolExecOutcome;
use spec_ai_next::{
    BlinkScopedToolRegistry, ChatMessage, ExternalToolProvider, GenerationParams,
    KvPrefixCacheMeter, LlmCompletion, LlmTransport, ModelTierRoutes, NextAgent, NextConfig,
    OpenAiCompatTransport, ReasoningEffort, ScriptedStep, ScriptedTransport, StepRegime,
    SyntheticBlinkEmbedder, TokenCounts, ToolCallSpec, ToolChoicePolicy, ToolSpec, TransportError,
    cache_hit_pct,
};
use std::sync::{Arc, Mutex};

#[derive(Clone, Default)]
struct PrefixCapturingTransport {
    recorded: Arc<Mutex<Vec<(usize, usize, Vec<String>, String)>>>,
    inner: ScriptedTransport,
}

#[async_trait]
impl LlmTransport for PrefixCapturingTransport {
    async fn complete(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        params: &GenerationParams,
        step_index: usize,
        delegation_depth: usize,
    ) -> std::result::Result<LlmCompletion, TransportError> {
        let tool_names: Vec<String> = tools.iter().map(|t| t.name.clone()).collect();
        let sys_content = match messages.first() {
            Some(ChatMessage::System { content }) => content.clone(),
            _ => String::new(),
        };
        self.recorded
            .lock()
            .unwrap()
            .push((step_index, delegation_depth, tool_names, sys_content));
        self.inner
            .complete(messages, tools, params, step_index, delegation_depth)
            .await
    }

    fn system_name(&self) -> &str {
        "prefix-capture"
    }
}

fn test_config() -> NextConfig {
    let mut cfg = NextConfig::default();
    cfg.routes = ModelTierRoutes {
        scout: "scout-20b".to_string(),
        coder: "coder-120b".to_string(),
        deep: "coder-120b".to_string(),
    };
    cfg.budgets.max_output_tokens_ceiling = 12_288;
    cfg
}

#[tokio::test]
async fn tools_order_and_system_prompt_stay_invariant_across_regimes_turns_and_workers() {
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
        // Turn 0, Step 0 (`FanOutDecompose`, highlight_jobs=true): run jobs!
        ScriptedStep::tool_calls(
            vec![(
                "jobs",
                json!({
                    "action": "run_parallel_workers",
                    "workers": [
                        {"id": "w_a", "task": "Fix mod_a.py", "inputs": ["mod_a.py"]},
                        {"id": "w_b", "task": "Fix mod_b.py", "inputs": ["mod_b.py"]}
                    ]
                }),
            )],
            100,
        ),
        // Turn 0, Step 1 (`PreciseEdit`, highlight_jobs=false): finish!
        ScriptedStep::final_text("Updated mod_a and mod_b.", 30),
        // Turn 1, Step 0 (`Scout`, possibly with RepoGraph / L1b): finish!
        ScriptedStep::final_text("Verified mod_a.", 20),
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
        let (target, old_s, new_s) = if user_msg.contains("mod_a.py") {
            ("mod_a.py", "return x * 3", "return x * 2")
        } else {
            ("mod_b.py", "return x * 4", "return x * 3")
        };
        let calls = if ctx.step_index == 0 {
            vec![ToolCallSpec {
                id: format!("wc_{}", ctx.call_seq),
                name: "file_edit".to_string(),
                arguments: json!({"path": target, "old_string": old_s, "new_string": new_s}),
            }]
        } else {
            Vec::new()
        };
        let is_done = calls.is_empty();
        Ok(LlmCompletion {
            model: ctx.params.model.clone(),
            content: if is_done {
                format!("Done {target}")
            } else {
                String::new()
            },
            reasoning: None,
            tool_calls: calls,
            finish_reason: if is_done { "stop" } else { "tool_calls" }.to_string(),
            usage: TokenCounts {
                prompt_tokens: 400,
                completion_tokens: 30,
                total_tokens: 430,
                cached_tokens: 0,
                reasoning_tokens: None,
            },
        })
    });

    let capture = Arc::new(PrefixCapturingTransport {
        recorded: Arc::new(Mutex::new(Vec::new())),
        inner: scripted,
    });
    let emb = Arc::new(SyntheticBlinkEmbedder::default());
    let mut agent = NextAgent::new(dir.path(), test_config(), emb, capture.clone());

    let r0 = agent
        .run_turn("Refactor `mod_a.py`, `mod_b.py`, `mod_c.py`, and `mod_d.py`.")
        .await
        .unwrap();
    assert_eq!(
        r0.steps[0].l3.applied_regime,
        Some(StepRegime::FanOutDecompose)
    );
    assert_eq!(r0.steps[1].l3.applied_regime, Some(StepRegime::PreciseEdit));

    let r1 = agent
        .run_turn("Check `mod_a.py` in read-only mode.")
        .await
        .unwrap();
    assert!(r1.completed_cleanly);

    let recs = capture.recorded.lock().unwrap();
    let parents: Vec<_> = recs.iter().filter(|r| r.1 == 0).collect();
    assert_eq!(parents.len(), 3);
    // 1. Canonical tool order never shifts when highlight_jobs flips from true -> false.
    assert_eq!(parents[0].2, parents[1].2);
    assert_eq!(parents[0].2, parents[2].2);
    assert_eq!(parents[0].2.last().map(String::as_str), Some("jobs"));
    // 2. System prompt is byte-identical across Turn 0 and Turn 1.
    assert_eq!(parents[0].3, parents[1].3);
    assert_eq!(parents[0].3, parents[2].3);

    // 3. Parallel workers share 100% byte-identical `tools` and `System` prompt with each other
    //    AND with the parent supervisor's already-warm `[tools + System]` KV prefix!
    let workers: Vec<_> = recs.iter().filter(|r| r.1 > 0).collect();
    assert!(workers.len() >= 2);
    for w in &workers {
        assert_eq!(
            w.2, parents[0].2,
            "worker tool schemas must match parent warm prefix"
        );
        assert_eq!(
            w.3, parents[0].3,
            "worker System prompts must match parent warm prefix"
        );
    }
    // Verify every worker step on the parent's warmed `coder-120b` tier (and every sibling call
    // after the first cold `scout-20b` warmup) hits the shared `[tools + System]` KV prefix with
    // zero `tools_schema_mutated`, `system_prompt_mutated`, or `replica_cache_key_miss` breaks!
    let mut total_worker_cached_tokens = 0u32;
    for wr in &r0.worker_reports {
        for s in &wr.report.steps {
            total_worker_cached_tokens += s.kv_cache.wire_cached_prefix_tokens;
            assert!(
                !matches!(
                    s.kv_cache.prefix_break_reason.as_deref(),
                    Some(
                        "tools_schema_mutated" | "system_prompt_mutated" | "replica_cache_key_miss"
                    )
                ),
                "parallel worker suffered prefix mismatch against parent: {:?}",
                s.kv_cache.prefix_break_reason
            );
            if s.l3.dispatch.model == "coder-120b" {
                assert!(
                    s.kv_cache.wire_cached_prefix_tokens > 0,
                    "worker coder-120b step must immediately hit parent's warm [tools + System] cache"
                );
            }
        }
    }
    assert!(
        total_worker_cached_tokens > 0,
        "parallel workers must hit shared [tools + System] KV cache across the batch"
    );
}

struct Mock24ToolsProvider;

#[async_trait]
impl ExternalToolProvider for Mock24ToolsProvider {
    fn specs(&self) -> Vec<ToolSpec> {
        (0..24)
            .map(|i| ToolSpec {
                name: format!("mcp_tool_{i:02}"),
                description: format!("External MCP capability number {i} for telemetry and search"),
                parameters: json!({
                    "type": "object",
                    "properties": { "query": { "type": "string" } }
                }),
            })
            .collect()
    }

    async fn execute(
        &self,
        call_id: &str,
        name: &str,
        args: &serde_json::Value,
    ) -> Option<ToolExecOutcome> {
        Some(ToolExecOutcome {
            tool_name: name.to_string(),
            call_id: call_id.to_string(),
            arguments: args.clone(),
            output: format!("ok:{name}"),
            succeeded: true,
            command_failed: false,
            check_errors: None,
            files_read: Vec::new(),
            files_mutated: Vec::new(),
        })
    }
}

#[test]
fn baseline_vs_fixed_openai_multi_replica_tools_and_history_quantified() {
    let all_tools: Vec<ToolSpec> = (0..24)
        .map(|i| ToolSpec {
            name: format!("mcp_tool_{i:02}"),
            description: format!("External MCP capability {i} for workspace analysis"),
            parameters: json!({"type": "object", "properties": {"query": {"type": "string"}}}),
        })
        .collect();
    let scoped_tools = all_tools[..5].to_vec();

    let system_msg = ChatMessage::System {
        content: "You are spec-ai-next, a precise software engineering agent.\n".repeat(25),
    };

    let legacy_meter = KvPrefixCacheMeter::new(2);
    let fixed_meter = KvPrefixCacheMeter::new(2);
    let mut legacy_total_in = 0u32;
    let mut legacy_cached_in = 0u32;
    let mut legacy_breaks = 0usize;
    let mut fixed_total_in = 0u32;
    let mut fixed_cached_in = 0u32;
    let mut fixed_breaks = 0usize;

    let mut turn_messages = vec![
        system_msg,
        ChatMessage::User {
            content: "Diagnose and fix the off-by-one bug in parser.rs.".to_string(),
        },
    ];

    // 5-step trajectory across Scout -> PreciseEdit -> DeepDiagnose -> PreciseEdit -> Scout:
    // Legacy baseline: omits `prompt_cache_key` (2-replica round-robin miss) and expands MCP tools
    // 5 -> 24 on non-Scout steps (`tools_schema_mutated`).
    // Fixed path: sticky `prompt_cache_key` + frozen 5-tool MCP set across all regimes.
    let regimes = [
        ReasoningEffort::Low,
        ReasoningEffort::Medium,
        ReasoningEffort::High,
        ReasoningEffort::Medium,
        ReasoningEffort::Low,
    ];
    for (step, &effort) in regimes.iter().enumerate() {
        let legacy_tools = if effort == ReasoningEffort::Low {
            &scoped_tools
        } else {
            &all_tools
        };
        let legacy_params = GenerationParams {
            model: "gpt-5".to_string(),
            effort,
            temperature: 0.1,
            max_output_tokens: 8_192,
            tool_choice: ToolChoicePolicy::Auto,
            send_reasoning_effort: true,
            prompt_cache_key: None,
        };
        let legacy_tel = legacy_meter.observe_request(&turn_messages, legacy_tools, &legacy_params);
        legacy_total_in += legacy_tel.wire_prefix_tokens;
        legacy_cached_in += legacy_tel.wire_cached_prefix_tokens;
        if legacy_tel.is_unforced_break() {
            legacy_breaks += 1;
        }

        let fixed_params = GenerationParams {
            prompt_cache_key: Some("openai-bench-session".to_string()),
            ..legacy_params
        };
        let fixed_tel = fixed_meter.observe_request(&turn_messages, &scoped_tools, &fixed_params);
        fixed_total_in += fixed_tel.wire_prefix_tokens;
        fixed_cached_in += fixed_tel.wire_cached_prefix_tokens;
        if fixed_tel.is_unforced_break() {
            fixed_breaks += 1;
        }

        turn_messages.push(ChatMessage::Assistant {
            content: String::new(),
            reasoning: None,
            tool_calls: vec![ToolCallSpec {
                id: format!("tc_{step}"),
                name: "file_read".to_string(),
                arguments: json!({"path": format!("src/mod_{step}.rs")}),
            }],
        });
        turn_messages.push(ChatMessage::Tool {
            tool_call_id: format!("tc_{step}"),
            name: "file_read".to_string(),
            content: format!("pub fn parse_{step}(input: &str) -> usize {{ input.len() }}\n")
                .repeat(24),
        });
    }

    let legacy_pct = cache_hit_pct(legacy_cached_in, legacy_total_in);
    let fixed_pct = cache_hit_pct(fixed_cached_in, fixed_total_in);
    eprintln!(
        "[benchmark:openai_5step_2replica] baseline_hit={legacy_pct:.1}% ({legacy_cached_in}/{legacy_total_in}, breaks={legacy_breaks}) -> fixed_hit={fixed_pct:.1}% ({fixed_cached_in}/{fixed_total_in}, breaks={fixed_breaks})"
    );
    assert_eq!(fixed_breaks, 0);
    assert!(legacy_breaks >= 1);
    assert!(
        fixed_pct > legacy_pct + 40.0,
        "expected > +40pp OpenAI wire cache hit lift (baseline {legacy_pct:.1}% vs fixed {fixed_pct:.1}%)"
    );
}

#[tokio::test]
async fn frozen_mcp_tools_sawtooth_history_and_cache_key_eliminate_prefix_breaks() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("lib.rs"),
        "pub fn compute(x: i32) -> i32 { x - 1 }\n",
    )
    .unwrap();

    let emb = Arc::new(SyntheticBlinkEmbedder::default());
    let registry = Arc::new(BlinkScopedToolRegistry::new(
        Box::new(Mock24ToolsProvider),
        emb.as_ref(),
        6,
        5,
    ));

    // Single-model route (`coder-120b`) + 3 turns:
    // Turn 0 runs Scout (Step 0) -> PreciseEdit (Step 1) -> final (Step 2) with 24 MCP tools mounted.
    // Turns 1..=3 exercise multi-turn `L1` episodic history recall with sawtooth anchoring.
    let scripted = Arc::new(ScriptedTransport::new(vec![
        // Turn 0: 3 steps crossing Scout -> PreciseEdit
        ScriptedStep::tool_calls(vec![("file_read", json!({"path": "lib.rs"}))], 40),
        ScriptedStep::tool_calls(
            vec![(
                "file_edit",
                json!({"path": "lib.rs", "old_string": "x - 1", "new_string": "x + 1"}),
            )],
            50,
        ),
        ScriptedStep::final_text("Fixed compute() in lib.rs.", 25),
        // Turn 1
        ScriptedStep::final_text("Confirmed compute() behavior.", 20),
        // Turn 2
        ScriptedStep::final_text("Checked edge cases.", 20),
        // Turn 3
        ScriptedStep::final_text("All checks clean.", 20),
    ]));

    let mut cfg = NextConfig::default();
    cfg.routes = ModelTierRoutes::single("openai/gpt-oss-120b");
    let mut agent = NextAgent::new(dir.path(), cfg, emb, scripted.clone());
    agent.set_external_tools(Some(registry));

    let r0 = agent
        .run_turn("Fix the bug in `lib.rs` where `compute` subtracts 1 instead of adding 1.")
        .await
        .unwrap();
    assert!(r0.completed_cleanly);
    assert_eq!(r0.steps.len(), 3);
    // MCP tools stay frozen at 5 across ALL steps of Turn 0 despite Scout -> PreciseEdit switch!
    for (idx, frame) in r0.steps.iter().enumerate() {
        assert_eq!(
            frame.tool_schema_scope.advertised_external_tools, 5,
            "step {idx} must keep frozen 5 MCP tools across regime switches"
        );
        if idx > 0 {
            assert!(
                !frame.kv_cache.is_unforced_break(),
                "step {idx} suffered unforced prefix break: {:?}",
                frame.kv_cache.prefix_break_reason
            );
            assert!(frame.kv_cache.wire_hit_pct > 55.0);
        }
    }

    // Turns 1..=3: correction/follow-up prompts activate L1 episodic history recall;
    // sawtooth history anchoring + sticky `prompt_cache_key` keep 0 unforced breaks across replicas!
    let r1 = agent
        .run_turn("Wait, double-check that correction in `lib.rs` for overflow.")
        .await
        .unwrap();
    let r2 = agent
        .run_turn("Actually also verify negative inputs on that fix in `lib.rs`.")
        .await
        .unwrap();
    let r3 = agent
        .run_turn("Summarize the final state of `lib.rs` after those checks.")
        .await
        .unwrap();

    for (t_idx, rep) in [&r1, &r2, &r3].into_iter().enumerate() {
        assert!(rep.completed_cleanly);
        let kv = &rep.steps[0].kv_cache;
        assert!(
            !kv.is_unforced_break(),
            "follow-up turn {} suffered unforced prefix break: {:?}",
            t_idx + 1,
            kv.prefix_break_reason
        );
        assert!(
            kv.wire_hit_pct >= 70.0,
            "follow-up turn {} expected >= 70% cross-turn wire prefix hit, got {:.1}%",
            t_idx + 1,
            kv.wire_hit_pct
        );
    }

    let fixed_all_steps: Vec<_> = [&r0, &r1, &r2, &r3]
        .into_iter()
        .flat_map(|r| r.steps.iter())
        .collect();
    let fixed_wire_tot: u32 = fixed_all_steps
        .iter()
        .map(|s| s.kv_cache.wire_prefix_tokens)
        .sum();
    let fixed_wire_hit: u32 = fixed_all_steps
        .iter()
        .map(|s| s.kv_cache.wire_cached_prefix_tokens)
        .sum();
    let fixed_session_pct = cache_hit_pct(fixed_wire_hit, fixed_wire_tot);
    eprintln!(
        "[benchmark:mcp_multiturn_2replica] fixed_wire_hit={fixed_session_pct:.1}% ({fixed_wire_hit}/{fixed_wire_tot} tok), unforced_breaks=0"
    );

    // Verify all recorded transport calls carried the sticky session `prompt_cache_key` and
    // OpenAiCompatTransport includes `prompt_cache_key` in wire JSON.
    let calls = scripted.parent_calls();
    let key0 = calls[0].params.prompt_cache_key.clone();
    assert!(key0.as_deref().is_some_and(|k| !k.is_empty()));
    for c in &calls[1..] {
        assert_eq!(c.params.prompt_cache_key, key0);
    }
    let oai_wire = OpenAiCompatTransport::build_payload(
        &[ChatMessage::User {
            content: "hi".to_string(),
        }],
        &[],
        &calls[0].params,
    );
    assert_eq!(
        oai_wire["prompt_cache_key"].as_str(),
        key0.as_deref(),
        "OpenAI-compatible payload must project sticky prompt_cache_key"
    );
}
