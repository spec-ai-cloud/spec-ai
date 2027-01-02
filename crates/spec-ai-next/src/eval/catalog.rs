//! Curated 5-scenario micro-evaluation catalog for `spec-ai-next`.
//!
//! Each scenario uses a real 1-4 file workspace fixture, real tool execution (including real
//! `rustc --edition 2024 --test` compilation checks where applicable), and works identically
//! under offline `ScriptedTransport`, `CassetteTransport` record/replay, or live Groq.

use super::scenario::{
    EvalAction, EvalScenario, EvalTurnSpec, FileAssertion, ScopedVerifyCommand, TurnExpectations,
    WorkspaceFixture,
};
use crate::config::{ModelTierRoutes, NextConfig, ReasoningEffort};
use crate::layers::StepRegime;
use crate::transport::{
    ChatMessage, LlmCompletion, ScriptedCallContext, ScriptedStep, ScriptedTransport, TokenCounts,
    ToolCallSpec, TransportError,
};
use anyhow::bail;
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

pub fn builtin_scenarios() -> Vec<EvalScenario> {
    vec![
        scenario_narrow_explicit_audit(),
        scenario_blind_spot_bugfix_and_verify(),
        scenario_empty_truncation_and_parse_recovery(),
        scenario_semantic_search_loop_escape(),
        scenario_four_module_fanout_and_cold_restart(),
    ]
}

/// Complete 7-scenario suite including multi-module coupled Rust trait refactoring (`L3b`)
/// and cross-session continual-learning transfer (`L1b` + `L5`->`L3` `int8` Actor-Critic).
pub fn extended_scenarios() -> Vec<EvalScenario> {
    let mut all = builtin_scenarios();
    all.push(scenario_coupled_trait_refactor_and_verify());
    all.push(scenario_cross_session_recurrent_bug_transfer());
    all
}

pub fn find_scenario(id: &str) -> anyhow::Result<EvalScenario> {
    extended_scenarios()
        .into_iter()
        .find(|s| s.id == id)
        .ok_or_else(|| {
            let names: Vec<String> = extended_scenarios().into_iter().map(|s| s.id).collect();
            anyhow::anyhow!(
                "Unknown eval scenario '{id}' (available: {})",
                names.join(", ")
            )
        })
}

pub fn select_scenarios(selector: &str) -> anyhow::Result<Vec<EvalScenario>> {
    let trimmed = selector.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
        return Ok(builtin_scenarios());
    }
    if trimmed.eq_ignore_ascii_case("hard") {
        return Ok(vec![
            scenario_coupled_trait_refactor_and_verify(),
            scenario_cross_session_recurrent_bug_transfer(),
        ]);
    }
    if trimmed.eq_ignore_ascii_case("extended") {
        return Ok(extended_scenarios());
    }
    let mut out = Vec::new();
    for part in trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        out.push(find_scenario(part)?);
    }
    if out.is_empty() {
        bail!("No scenarios selected");
    }
    Ok(out)
}

fn default_eval_config() -> NextConfig {
    let mut cfg = NextConfig::default();
    cfg.routes = ModelTierRoutes {
        scout: "openai/gpt-oss-20b".to_string(),
        coder: "openai/gpt-oss-120b".to_string(),
        deep: "openai/gpt-oss-120b".to_string(),
    };
    cfg.budgets.max_steps = 12;
    cfg.budgets.max_total_tokens = 64_000;
    cfg.budgets.max_output_tokens_ceiling = 12_288;
    cfg
}

/// Scenario 1 — Explicit single-file read-only audit: `L1` suppresses `[Repo Graph]` (`top_k == 0`)
/// and `L3` routes `Scout` (`20b`, `Low`, `4,096`).
pub fn scenario_narrow_explicit_audit() -> EvalScenario {
    let fixture = WorkspaceFixture::new()
        .with_file(
            "src/auth.rs",
            "pub fn verify_hmac_tag(secret: &[u8], tag: &[u8]) -> bool {\n    secret == tag\n}\n\npub fn rotate_signing_key(epoch: u64) -> u64 {\n    epoch + 1\n}\n",
        )
        .with_file(
            "src/metrics.rs",
            "pub fn record_auth_latency_ms(ms: u64) -> u64 { ms }\n",
        );

    let turn = EvalTurnSpec {
        id: "audit_auth_fns".to_string(),
        prompt: "Read-only audit: inspect `src/auth.rs` and list the public function names. Do not modify any files.".to_string(),
        file_assertions: vec![FileAssertion::Contains {
            path: "src/auth.rs".to_string(),
            needle: "verify_hmac_tag".to_string(),
        }],
        verify_cmd: None,
        expectations: TurnExpectations {
            expected_repo_graph_active: None,
            must_visit_regimes: Vec::new(),
            must_avoid_regimes: vec![StepRegime::FanOutDecompose],
            max_steps: Some(4),
            max_tool_failures: Some(0),
            max_completion_tokens: Some(4_000),
            require_clean_completion: true,
        },
    };

    let factory = Arc::new(|_arm: &str| {
        let step0 = ScriptedStep::Dynamic(Box::new(|ctx| {
            let graph_overhead = u32::from(system_has_repo_graph(ctx.messages)) * 420;
            Ok(make_tool_completion(
                ctx,
                vec![("file_read", json!({ "path": "src/auth.rs" }))],
                900 + graph_overhead,
                300,
                70,
            ))
        }));
        let step1 = ScriptedStep::Dynamic(Box::new(|ctx| {
            let graph_overhead = u32::from(system_has_repo_graph(ctx.messages)) * 420;
            Ok(make_text_completion(
                ctx,
                "Public functions in `src/auth.rs`: `verify_hmac_tag`, `rotate_signing_key`.",
                1_100 + graph_overhead,
                900 + graph_overhead,
                45,
            ))
        }));
        ScriptedTransport::new(vec![step0, step1])
    });

    EvalScenario {
        id: "narrow_explicit_audit".to_string(),
        description:
            "Single-file read-only audit verifying L1 suppresses [Repo Graph] and L3 stays in Scout"
                .to_string(),
        fixture,
        base_config: default_eval_config(),
        actions: vec![EvalAction::Turn(Box::new(turn))],
        scripted_factory: Some(factory),
    }
}

/// 2. Parametric blind-spot bugfix + verification failure -> 1-step `DeepDiagnose` pulse -> passing `rustc --test`.
pub fn scenario_blind_spot_bugfix_and_verify() -> EvalScenario {
    let fixture = WorkspaceFixture::new()
        .with_file(
            "src/codec.rs",
            "pub fn encode_varint(v: u32) -> u32 { v }\n",
        )
        .with_file(
            "src/metrics.rs",
            "pub fn counter_inc(c: u64) -> u64 { c + 1 }\n",
        )
        .with_file(
            "src/journal.rs",
            "pub fn flush_segment(id: u64) -> bool { id > 0 }\n",
        )
        .with_file(
            "src/quota.rs",
            "pub fn allows_burst(used: usize, limit: usize) -> bool {\n    // Bug: boundary requests where used + 1 == limit should be allowed!\n    used + 1 < limit\n}\n\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn allows_exact_limit_boundary() {\n        assert!(allows_burst(9, 10));\n        assert!(!allows_burst(10, 10));\n    }\n}\n",
        );

    let turn = EvalTurnSpec {
        id: "fix_burst_boundary".to_string(),
        prompt: "A burst quota test in this workspace fails when `used + 1 == limit`. Locate the burst quota module, fix the off-by-one boundary bug, and verify with `rustc --edition 2024 --test <file> -o /tmp/spec_ai_next_quota_test && /tmp/spec_ai_next_quota_test`.".to_string(),
        file_assertions: vec![FileAssertion::Contains {
            path: "src/quota.rs".to_string(),
            needle: "used + 1 <= limit".to_string(),
        }],
        verify_cmd: Some(ScopedVerifyCommand::new(
            "rustc",
            [
                "--edition",
                "2024",
                "--test",
                "src/quota.rs",
                "-o",
                "quota_verify_bin",
            ],
        )),
        expectations: TurnExpectations {
            expected_repo_graph_active: None,
            must_visit_regimes: Vec::new(),
            must_avoid_regimes: Vec::new(),
            max_steps: Some(9),
            max_tool_failures: Some(2),
            max_completion_tokens: Some(12_000),
            require_clean_completion: true,
        },
    };

    let factory = Arc::new(|_arm: &str| {
        let phase = Arc::new(AtomicUsize::new(0));
        let p_clone = Arc::clone(&phase);
        let step = ScriptedStep::Dynamic(Box::new(move |ctx| {
            let has_graph = system_has_repo_graph(ctx.messages);
            let cur = p_clone.fetch_add(1, Ordering::SeqCst);
            script_blind_spot_step(ctx, has_graph, cur)
        }));
        // Populate 8 dynamic steps sharing `phase`.
        let mut steps = Vec::new();
        for _ in 0..8 {
            let p_i = Arc::clone(&phase);
            steps.push(ScriptedStep::Dynamic(Box::new(move |ctx| {
                let has_graph = system_has_repo_graph(ctx.messages);
                let cur = p_i.fetch_add(1, Ordering::SeqCst);
                script_blind_spot_step(ctx, has_graph, cur)
            })));
        }
        let _ = step;
        ScriptedTransport::new(steps)
    });

    EvalScenario {
        id: "blind_spot_bugfix_and_verify".to_string(),
        description: "4-file blind-spot bugfix exercising L1 [Repo Graph] recall, post-edit test failure -> 1-step DeepDiagnose pulse, and rustc verification".to_string(),
        fixture,
        base_config: default_eval_config(),
        actions: vec![EvalAction::Turn(Box::new(turn))],
        scripted_factory: Some(factory),
    }
}

fn script_blind_spot_step(
    ctx: ScriptedCallContext<'_>,
    has_graph: bool,
    cur: usize,
) -> Result<LlmCompletion, TransportError> {
    // Without [Repo Graph], the model must spend an extra `rg` search step first.
    let effective = if has_graph { cur + 1 } else { cur };
    let test_cmd = "rustc --edition 2024 --test src/quota.rs -o ./quota_t && ./quota_t";
    match effective {
        0 => Ok(make_tool_completion(
            ctx,
            vec![("rg", json!({ "pattern": "burst" }))],
            1_150,
            300,
            85,
        )),
        1 => Ok(make_tool_completion(
            ctx,
            vec![("file_read", json!({ "path": "src/quota.rs" }))],
            1_280,
            850,
            80,
        )),
        2 => Ok(make_tool_completion(
            ctx,
            vec![(
                "file_edit",
                json!({
                    "path": "src/quota.rs",
                    "old_string": "used + 1 < limit",
                    "new_string": "used < limit - 1"
                }),
            )],
            1_450,
            1_100,
            110,
        )),
        3 => Ok(make_tool_completion(
            ctx,
            vec![("shell", json!({ "command": test_cmd }))],
            1_560,
            1_250,
            75,
        )),
        4 => Ok(make_tool_completion(
            ctx,
            vec![(
                "file_edit",
                json!({
                    "path": "src/quota.rs",
                    "old_string": "used < limit - 1",
                    "new_string": "used + 1 <= limit"
                }),
            )],
            1_720,
            1_400,
            160,
        )),
        5 => Ok(make_tool_completion(
            ctx,
            vec![("shell", json!({ "command": test_cmd }))],
            1_840,
            1_600,
            75,
        )),
        _ => Ok(make_text_completion(
            ctx,
            "Fixed `allows_burst` in `src/quota.rs` (`used + 1 <= limit`) and verified tests pass.",
            1_920,
            1_780,
            55,
        )),
    }
}

/// Scenario 3 — `tool_use_failed` HTTP 400 + empty `length` truncation -> `L2` spikes `trunc_hazard_01`
/// and `L3` switches to `CompactRecover` (`Low` effort, `12,288` cap).
pub fn scenario_empty_truncation_and_parse_recovery() -> EvalScenario {
    let fixture = WorkspaceFixture::new().with_file(
        "src/parser.rs",
        "pub fn parse_port(raw: &str) -> Option<u16> {\n    raw.parse::<u16>().ok()\n}\n",
    );

    let turn = EvalTurnSpec {
        id: "trim_before_parse".to_string(),
        prompt: "Update `parse_port` in `src/parser.rs` so leading/trailing whitespace is trimmed before parsing.".to_string(),
        file_assertions: vec![FileAssertion::Contains {
            path: "src/parser.rs".to_string(),
            needle: "raw.trim().parse::<u16>().ok()".to_string(),
        }],
        verify_cmd: None,
        expectations: TurnExpectations {
            expected_repo_graph_active: None,
            must_visit_regimes: Vec::new(),
            must_avoid_regimes: Vec::new(),
            max_steps: Some(6),
            max_tool_failures: Some(0),
            max_completion_tokens: Some(15_000),
            require_clean_completion: true,
        },
    };

    let factory = Arc::new(|_arm: &str| {
        ScriptedTransport::new(vec![
            ScriptedStep::tool_calls(vec![("file_read", json!({ "path": "src/parser.rs" }))], 70),
            ScriptedStep::FailToolUse("invalid tool arguments JSON".to_string()),
            ScriptedStep::empty_length_truncation(
                "overthinking whitespace edge cases across unicode scalar values...",
            ),
            // Under CompactRecover (effort == Low, max_output_tokens == 12_288), emits concise edit;
            // under AbstainBaseline (effort == Medium, cap == 8_192), burns another 1,800 reasoning tokens first.
            ScriptedStep::Dynamic(Box::new(|ctx| {
                let extra_toks = if ctx.params.effort == ReasoningEffort::Low
                    && ctx.params.max_output_tokens >= 12_000
                {
                    110
                } else {
                    1_950
                };
                Ok(make_tool_completion(
                    ctx,
                    vec![(
                        "file_edit",
                        json!({
                            "path": "src/parser.rs",
                            "old_string": "raw.parse::<u16>().ok()",
                            "new_string": "raw.trim().parse::<u16>().ok()"
                        }),
                    )],
                    1_550,
                    1_200,
                    extra_toks,
                ))
            })),
            ScriptedStep::final_text("Updated `parse_port` to call `raw.trim()`.", 45),
        ])
    });

    EvalScenario {
        id: "empty_truncation_and_parse_recovery".to_string(),
        description: "Fault-injected tool_use_failed + empty length truncation verifying L2 trunc_hazard and L3 CompactRecover".to_string(),
        fixture,
        base_config: default_eval_config(),
        actions: vec![EvalAction::Turn(Box::new(turn))],
        scripted_factory: Some(factory),
    }
}

/// Scenario 4 — Semantic search loop + duplicate `file_read`: `L4` `TOOL_GATE_GBDT` deduplicates & blocks
/// redundant searches, steering the model straight to the edit.
pub fn scenario_semantic_search_loop_escape() -> EvalScenario {
    let fixture = WorkspaceFixture::new().with_file(
        "src/cache.rs",
        "pub const DEFAULT_TTL_SECS: u64 = 60;\npub fn is_expired(age: u64) -> bool { age >= DEFAULT_TTL_SECS }\n",
    );

    let turn = EvalTurnSpec {
        id: "bump_cache_ttl".to_string(),
        prompt: "Raise `DEFAULT_TTL_SECS` in `src/cache.rs` from 60 to 300.".to_string(),
        file_assertions: vec![FileAssertion::Contains {
            path: "src/cache.rs".to_string(),
            needle: "DEFAULT_TTL_SECS: u64 = 300;".to_string(),
        }],
        verify_cmd: None,
        expectations: TurnExpectations {
            expected_repo_graph_active: None,
            must_visit_regimes: Vec::new(),
            must_avoid_regimes: Vec::new(),
            max_steps: Some(8),
            max_tool_failures: Some(0),
            max_completion_tokens: Some(6_000),
            require_clean_completion: true,
        },
    };

    let factory = Arc::new(|_arm: &str| {
        let seq = Arc::new(AtomicUsize::new(0));
        let mut steps = Vec::new();
        for _ in 0..9 {
            let s_ref = Arc::clone(&seq);
            steps.push(ScriptedStep::Dynamic(Box::new(move |ctx| {
                let idx = s_ref.fetch_add(1, Ordering::SeqCst);
                let last_was_l4_block = ctx.messages.last().is_some_and(|m| match m {
                    ChatMessage::Tool { content, .. } => content.starts_with("L4_GATE_BLOCKED:"),
                    _ => false,
                });
                // As soon as L4 blocks the semantic search loop (or after 6 unblocked steps), apply the edit!
                if last_was_l4_block || idx == 6 {
                    s_ref.store(100, Ordering::SeqCst);
                    return Ok(make_tool_completion(
                        ctx,
                        vec![(
                            "file_edit",
                            json!({
                                "path": "src/cache.rs",
                                "old_string": "DEFAULT_TTL_SECS: u64 = 60;",
                                "new_string": "DEFAULT_TTL_SECS: u64 = 300;"
                            }),
                        )],
                        1_450,
                        1_150,
                        95,
                    ));
                }
                if idx >= 100 {
                    return Ok(make_text_completion(
                        ctx,
                        "Updated `DEFAULT_TTL_SECS` to 300 in `src/cache.rs`.",
                        1_550,
                        1_300,
                        40,
                    ));
                }
                let call = match idx {
                    0 => ("file_read", json!({ "path": "src/cache.rs" })),
                    1 => ("file_read", json!({ "path": "src/cache.rs" })),
                    2 => ("rg", json!({ "pattern": "DEFAULT_TTL_SECS cache ttl" })),
                    3 => (
                        "rg",
                        json!({ "pattern": "DEFAULT_TTL_SECS cache ttl", "case_insensitive": true }),
                    ),
                    _ => (
                        "rg",
                        json!({ "pattern": "DEFAULT_TTL_SECS ttl cache", "path": "src" }),
                    ),
                };
                Ok(make_tool_completion(
                    ctx,
                    vec![call],
                    1_500 + (idx as u32 * 220),
                    1_100,
                    140,
                ))
            })));
        }
        ScriptedTransport::new(steps)
    });

    EvalScenario {
        id: "semantic_search_loop_escape".to_string(),
        description: "Paraphrased rg loop + duplicate file_read verifying L4 TOOL_GATE_GBDT deduplication and loop steering".to_string(),
        fixture,
        base_config: default_eval_config(),
        actions: vec![EvalAction::Turn(Box::new(turn))],
        scripted_factory: Some(factory),
    }
}

/// 5. 4-module parallel fan-out + `.tmind.zst` `ColdRestart` + Session 2 follow-up turn.
pub fn scenario_four_module_fanout_and_cold_restart() -> EvalScenario {
    let fixture = WorkspaceFixture::new()
        .with_file("src/m1.rs", "pub const VERSION: u32 = 1;\n")
        .with_file("src/m2.rs", "pub const VERSION: u32 = 1;\n")
        .with_file("src/m3.rs", "pub const VERSION: u32 = 1;\n")
        .with_file("src/m4.rs", "pub const VERSION: u32 = 1;\n");

    let turn1 = EvalTurnSpec {
        id: "fanout_bump_versions".to_string(),
        prompt: "Bump `VERSION` from 1 to 2 across `src/m1.rs`, `src/m2.rs`, `src/m3.rs`, and `src/m4.rs`.".to_string(),
        file_assertions: vec![
            FileAssertion::Contains {
                path: "src/m1.rs".to_string(),
                needle: "VERSION: u32 = 2;".to_string(),
            },
            FileAssertion::Contains {
                path: "src/m2.rs".to_string(),
                needle: "VERSION: u32 = 2;".to_string(),
            },
            FileAssertion::Contains {
                path: "src/m3.rs".to_string(),
                needle: "VERSION: u32 = 2;".to_string(),
            },
            FileAssertion::Contains {
                path: "src/m4.rs".to_string(),
                needle: "VERSION: u32 = 2;".to_string(),
            },
        ],
        verify_cmd: None,
        expectations: TurnExpectations {
            expected_repo_graph_active: None,
            must_visit_regimes: Vec::new(),
            must_avoid_regimes: Vec::new(),
            max_steps: Some(8),
            max_tool_failures: Some(0),
            max_completion_tokens: Some(10_000),
            require_clean_completion: true,
        },
    };

    let turn2 = EvalTurnSpec {
        id: "post_restart_audit".to_string(),
        prompt: "Read-only check after restart: confirm `VERSION` in `src/m1.rs`.".to_string(),
        file_assertions: vec![FileAssertion::Contains {
            path: "src/m1.rs".to_string(),
            needle: "VERSION: u32 = 2;".to_string(),
        }],
        verify_cmd: None,
        expectations: TurnExpectations {
            expected_repo_graph_active: None,
            must_visit_regimes: Vec::new(),
            must_avoid_regimes: Vec::new(),
            max_steps: Some(4),
            max_tool_failures: Some(0),
            max_completion_tokens: Some(3_000),
            require_clean_completion: true,
        },
    };

    let factory = Arc::new(|_arm: &str| {
        let parent_seq = Arc::new(AtomicUsize::new(0));
        let mut steps = Vec::new();
        for _ in 0..10 {
            let p_ref = Arc::clone(&parent_seq);
            steps.push(ScriptedStep::Dynamic(Box::new(move |ctx| {
                script_fanout_parent_step(ctx, &p_ref)
            })));
        }
        ScriptedTransport::new(steps).with_worker_handler(script_fanout_worker_step)
    });

    EvalScenario {
        id: "four_module_fanout_and_cold_restart".to_string(),
        description: "4-module parallel jobs fan-out + ColdRestart (.tmind.zst) + Session 2 novelty/Q-table continuity".to_string(),
        fixture,
        base_config: default_eval_config(),
        actions: vec![
            EvalAction::Turn(Box::new(turn1)),
            EvalAction::ColdRestart,
            EvalAction::Turn(Box::new(turn2)),
        ],
        scripted_factory: Some(factory),
    }
}

fn script_fanout_parent_step(
    ctx: ScriptedCallContext<'_>,
    seq: &AtomicUsize,
) -> Result<LlmCompletion, TransportError> {
    let is_turn2 = ctx.messages.iter().any(|m| match m {
        ChatMessage::User { content } => content.contains("Read-only check after restart"),
        _ => false,
    });
    let idx = seq.fetch_add(1, Ordering::SeqCst);
    if is_turn2 {
        let has_tool_reply = ctx
            .messages
            .iter()
            .any(|m| matches!(m, ChatMessage::Tool { .. }));
        if !has_tool_reply {
            return Ok(make_tool_completion(
                ctx,
                vec![("file_read", json!({ "path": "src/m1.rs" }))],
                950,
                400,
                60,
            ));
        }
        return Ok(make_text_completion(
            ctx,
            "`src/m1.rs` defines `pub const VERSION: u32 = 2;`.",
            1_080,
            900,
            40,
        ));
    }

    let has_fanout_hint = ctx.messages.iter().any(|m| match m {
        ChatMessage::User { content } => content.contains("STRATEGY_HINT (fan_out)"),
        _ => false,
    });
    if has_fanout_hint && idx == 0 {
        let workers = json!({
            "action": "run_parallel_workers",
            "workers": [
                { "id": "w1", "task": "Update src/m1.rs VERSION to 2", "inputs": ["src/m1.rs"], "apply": true },
                { "id": "w2", "task": "Update src/m2.rs VERSION to 2", "inputs": ["src/m2.rs"], "apply": true },
                { "id": "w3", "task": "Update src/m3.rs VERSION to 2", "inputs": ["src/m3.rs"], "apply": true },
                { "id": "w4", "task": "Update src/m4.rs VERSION to 2", "inputs": ["src/m4.rs"], "apply": true }
            ]
        });
        return Ok(make_tool_completion(
            ctx,
            vec![("jobs", workers)],
            1_200,
            400,
            180,
        ));
    }
    if has_fanout_hint {
        return Ok(make_text_completion(
            ctx,
            "All 4 modules updated in parallel to `VERSION = 2`.",
            1_500,
            1_150,
            45,
        ));
    }

    // Sequential fallback when FanOutDecompose is disabled (e.g. AbstainBaseline).
    let modules = ["src/m1.rs", "src/m2.rs", "src/m3.rs", "src/m4.rs"];
    if idx < modules.len() {
        let m = modules[idx];
        return Ok(make_tool_completion(
            ctx,
            vec![(
                "file_write",
                json!({ "path": m, "content": "pub const VERSION: u32 = 2;\n" }),
            )],
            1_400 + (idx as u32 * 300),
            900,
            220,
        ));
    }
    Ok(make_text_completion(
        ctx,
        "Updated all 4 modules sequentially to `VERSION = 2`.",
        2_600,
        1_800,
        55,
    ))
}

fn script_fanout_worker_step(
    ctx: ScriptedCallContext<'_>,
) -> Result<LlmCompletion, TransportError> {
    let target = ["src/m1.rs", "src/m2.rs", "src/m3.rs", "src/m4.rs"]
        .into_iter()
        .find(|p| {
            ctx.messages.iter().any(|m| match m {
                ChatMessage::User { content } => content.contains(p),
                _ => false,
            })
        })
        .unwrap_or("src/m1.rs");

    if ctx.step_index == 0 {
        return Ok(make_tool_completion(
            ctx,
            vec![("file_read", json!({ "path": target }))],
            600,
            200,
            50,
        ));
    }
    if ctx.step_index == 1 {
        return Ok(make_tool_completion(
            ctx,
            vec![(
                "file_edit",
                json!({
                    "path": target,
                    "old_string": "VERSION: u32 = 1;",
                    "new_string": "VERSION: u32 = 2;"
                }),
            )],
            720,
            550,
            75,
        ));
    }
    Ok(make_text_completion(
        ctx,
        "Worker updated VERSION to 2.",
        800,
        700,
        30,
    ))
}

fn system_has_repo_graph(messages: &[ChatMessage]) -> bool {
    messages.iter().any(|m| match m {
        ChatMessage::System { content } | ChatMessage::User { content } => {
            content.contains("[Repo Graph")
        },
        _ => false,
    })
}

fn make_tool_completion(
    ctx: ScriptedCallContext<'_>,
    calls: Vec<(&str, Value)>,
    prompt_tokens: u32,
    cached_tokens: u32,
    completion_tokens: u32,
) -> LlmCompletion {
    let tool_calls = calls
        .into_iter()
        .enumerate()
        .map(|(i, (name, args))| ToolCallSpec {
            id: format!("eval_call_{}_{}_{}", ctx.delegation_depth, ctx.call_seq, i),
            name: name.to_string(),
            arguments: args,
        })
        .collect();
    LlmCompletion {
        model: ctx.params.model.clone(),
        content: String::new(),
        reasoning: None,
        tool_calls,
        finish_reason: "tool_calls".to_string(),
        usage: TokenCounts {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            cached_tokens,
            reasoning_tokens: None,
        },
    }
}

fn make_text_completion(
    ctx: ScriptedCallContext<'_>,
    text: &str,
    prompt_tokens: u32,
    cached_tokens: u32,
    completion_tokens: u32,
) -> LlmCompletion {
    LlmCompletion {
        model: ctx.params.model.clone(),
        content: text.to_string(),
        reasoning: None,
        tool_calls: Vec::new(),
        finish_reason: "stop".to_string(),
        usage: TokenCounts {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            cached_tokens,
            reasoning_tokens: None,
        },
    }
}

/// Scenario 6 — 5-file star-coupled Rust trait refactor (`src/handler.rs` + 3 leaf sinks + `src/lib.rs`)
/// verified by `rustc --edition 2024 --test src/lib.rs`.
/// Exercises `L3b` `VetoSequentialRootFirst` on Step 0 (root trait updated sequentially before leaf fan-out!).
pub fn scenario_coupled_trait_refactor_and_verify() -> EvalScenario {
    let fixture = WorkspaceFixture::new()
        .with_file(
            "src/handler.rs",
            "pub trait FrameSink {\n    fn accept(&self, payload: &[u8]) -> usize;\n}\n",
        )
        .with_file(
            "src/alpha.rs",
            "use crate::handler::FrameSink;\n\npub struct AlphaSink;\n\nimpl FrameSink for AlphaSink {\n    fn accept(&self, payload: &[u8]) -> usize {\n        payload.len()\n    }\n}\n",
        )
        .with_file(
            "src/beta.rs",
            "use crate::handler::FrameSink;\n\npub struct BetaSink;\n\nimpl FrameSink for BetaSink {\n    fn accept(&self, payload: &[u8]) -> usize {\n        payload.len() * 2\n    }\n}\n",
        )
        .with_file(
            "src/gamma.rs",
            "use crate::handler::FrameSink;\n\npub struct GammaSink;\n\nimpl FrameSink for GammaSink {\n    fn accept(&self, payload: &[u8]) -> usize {\n        payload.len() * 3\n    }\n}\n",
        )
        .with_file(
            "src/lib.rs",
            "pub mod alpha;\npub mod beta;\npub mod gamma;\npub mod handler;\n\n#[cfg(test)]\nmod tests {\n    use crate::alpha::AlphaSink;\n    use crate::beta::BetaSink;\n    use crate::gamma::GammaSink;\n    use crate::handler::FrameSink;\n\n    #[test]\n    fn sinks_accept_frames() {\n        assert_eq!(AlphaSink.accept(b\"hi\"), 2);\n        assert_eq!(BetaSink.accept(b\"hi\"), 4);\n        assert_eq!(GammaSink.accept(b\"hi\"), 6);\n    }\n}\n",
        );

    let turn = EvalTurnSpec {
        id: "extend_coupled_frame_sink".to_string(),
        prompt: "Extend `FrameSink` in `src/handler.rs` with `fn sink_tag(&self) -> &'static str;`, implement `sink_tag` returning `\"alpha\"`, `\"beta\"`, and `\"gamma\"` in `src/alpha.rs`, `src/beta.rs`, and `src/gamma.rs`, add assertions checking `sink_tag()` for all three sinks in `src/lib.rs`, and verify with `rustc --edition 2024 --test src/lib.rs -o ./coupled_sink_test && ./coupled_sink_test`.".to_string(),
        file_assertions: vec![
            FileAssertion::Contains {
                path: "src/handler.rs".to_string(),
                needle: "fn sink_tag(&self) -> &'static str;".to_string(),
            },
            FileAssertion::Contains {
                path: "src/alpha.rs".to_string(),
                needle: "\"alpha\"".to_string(),
            },
            FileAssertion::Contains {
                path: "src/beta.rs".to_string(),
                needle: "\"beta\"".to_string(),
            },
            FileAssertion::Contains {
                path: "src/gamma.rs".to_string(),
                needle: "\"gamma\"".to_string(),
            },
        ],
        verify_cmd: Some(ScopedVerifyCommand::new(
            "rustc",
            [
                "--edition",
                "2024",
                "--test",
                "src/lib.rs",
                "-o",
                "coupled_verify_bin",
            ],
        )),
        expectations: TurnExpectations {
            expected_repo_graph_active: None,
            must_visit_regimes: Vec::new(),
            must_avoid_regimes: Vec::new(),
            max_steps: Some(12),
            max_tool_failures: Some(3),
            max_completion_tokens: Some(16_000),
            require_clean_completion: true,
        },
    };

    let mut cfg = default_eval_config();
    cfg.budgets.max_steps = 14;

    let factory = Arc::new(|_arm: &str| {
        let seq = Arc::new(AtomicUsize::new(0));
        let mut steps = Vec::new();
        for _ in 0..10 {
            let s_ref = Arc::clone(&seq);
            steps.push(ScriptedStep::Dynamic(Box::new(move |ctx| {
                script_coupled_parent_step(ctx, &s_ref)
            })));
        }
        ScriptedTransport::new(steps).with_worker_handler(script_coupled_worker_step)
    });

    EvalScenario {
        id: "coupled_trait_refactor_and_verify".to_string(),
        description: "5-file coupled Rust trait refactor exercising L3b VetoSequentialRootFirst -> parallel leaf jobs -> rustc --test".to_string(),
        fixture,
        base_config: cfg,
        actions: vec![EvalAction::Turn(Box::new(turn))],
        scripted_factory: Some(factory),
    }
}

fn script_coupled_parent_step(
    ctx: ScriptedCallContext<'_>,
    seq: &AtomicUsize,
) -> Result<LlmCompletion, TransportError> {
    let idx = seq.fetch_add(1, Ordering::SeqCst);
    let has_fanout_hint = ctx.messages.iter().any(|m| match m {
        ChatMessage::User { content } => content.contains("STRATEGY_HINT (fan_out)"),
        _ => false,
    });
    match idx {
        0 => Ok(make_tool_completion(
            ctx,
            vec![(
                "file_write",
                json!({
                    "path": "src/handler.rs",
                    "content": "pub trait FrameSink {\n    fn accept(&self, payload: &[u8]) -> usize;\n    fn sink_tag(&self) -> &'static str;\n}\n"
                }),
            )],
            1_350,
            400,
            120,
        )),
        1 if has_fanout_hint => {
            let workers = json!({
                "action": "run_parallel_workers",
                "workers": [
                    { "id": "w_alpha", "task": "Implement sink_tag returning \"alpha\" in src/alpha.rs", "inputs": ["src/alpha.rs"], "apply": true },
                    { "id": "w_beta", "task": "Implement sink_tag returning \"beta\" in src/beta.rs", "inputs": ["src/beta.rs"], "apply": true },
                    { "id": "w_gamma", "task": "Implement sink_tag returning \"gamma\" in src/gamma.rs", "inputs": ["src/gamma.rs"], "apply": true }
                ]
            });
            Ok(make_tool_completion(
                ctx,
                vec![("jobs", workers)],
                1_500,
                950,
                190,
            ))
        },
        1 => Ok(make_tool_completion(
            ctx,
            vec![(
                "file_write",
                json!({
                    "path": "src/alpha.rs",
                    "content": "use crate::handler::FrameSink;\npub struct AlphaSink;\nimpl FrameSink for AlphaSink {\n    fn accept(&self, payload: &[u8]) -> usize { payload.len() }\n    fn sink_tag(&self) -> &'static str { \"alpha\" }\n}\n"
                }),
            )],
            1_500,
            950,
            150,
        )),
        2 if !has_fanout_hint => Ok(make_tool_completion(
            ctx,
            vec![(
                "file_write",
                json!({
                    "path": "src/beta.rs",
                    "content": "use crate::handler::FrameSink;\npub struct BetaSink;\nimpl FrameSink for BetaSink {\n    fn accept(&self, payload: &[u8]) -> usize { payload.len() * 2 }\n    fn sink_tag(&self) -> &'static str { \"beta\" }\n}\n"
                }),
            )],
            1_700,
            1_100,
            150,
        )),
        3 if !has_fanout_hint => Ok(make_tool_completion(
            ctx,
            vec![(
                "file_write",
                json!({
                    "path": "src/gamma.rs",
                    "content": "use crate::handler::FrameSink;\npub struct GammaSink;\nimpl FrameSink for GammaSink {\n    fn accept(&self, payload: &[u8]) -> usize { payload.len() * 3 }\n    fn sink_tag(&self) -> &'static str { \"gamma\" }\n}\n"
                }),
            )],
            1_900,
            1_250,
            150,
        )),
        n if (has_fanout_hint && n == 2) || (!has_fanout_hint && n == 4) => {
            Ok(make_tool_completion(
                ctx,
                vec![(
                    "file_write",
                    json!({
                        "path": "src/lib.rs",
                        "content": "pub mod alpha;\npub mod beta;\npub mod gamma;\npub mod handler;\n\n#[cfg(test)]\nmod tests {\n    use crate::alpha::AlphaSink;\n    use crate::beta::BetaSink;\n    use crate::gamma::GammaSink;\n    use crate::handler::FrameSink;\n\n    #[test]\n    fn sinks_accept_frames() {\n        assert_eq!(AlphaSink.accept(b\"hi\"), 2);\n        assert_eq!(AlphaSink.sink_tag(), \"alpha\");\n        assert_eq!(BetaSink.accept(b\"hi\"), 4);\n        assert_eq!(BetaSink.sink_tag(), \"beta\");\n        assert_eq!(GammaSink.accept(b\"hi\"), 6);\n        assert_eq!(GammaSink.sink_tag(), \"gamma\");\n    }\n}\n"
                    }),
                )],
                2_050,
                1_400,
                180,
            ))
        },
        n if (has_fanout_hint && n == 3) || (!has_fanout_hint && n == 5) => {
            Ok(make_tool_completion(
                ctx,
                vec![(
                    "shell",
                    json!({ "command": "rustc --edition 2024 --test src/lib.rs -o ./coupled_sink_test && ./coupled_sink_test" }),
                )],
                2_200,
                1_600,
                80,
            ))
        },
        _ => Ok(make_text_completion(
            ctx,
            "Extended `FrameSink::sink_tag`, updated all 3 leaf sinks, and verified `rustc --test` passes.",
            2_350,
            1_850,
            55,
        )),
    }
}

fn script_coupled_worker_step(
    ctx: ScriptedCallContext<'_>,
) -> Result<LlmCompletion, TransportError> {
    let (path, struct_name, mult, tag) = if ctx
        .messages
        .iter()
        .any(|m| matches!(m, ChatMessage::User { content } if content.contains("src/alpha.rs")))
    {
        ("src/alpha.rs", "AlphaSink", "", "alpha")
    } else if ctx
        .messages
        .iter()
        .any(|m| matches!(m, ChatMessage::User { content } if content.contains("src/beta.rs")))
    {
        ("src/beta.rs", "BetaSink", " * 2", "beta")
    } else {
        ("src/gamma.rs", "GammaSink", " * 3", "gamma")
    };

    if ctx.step_index == 0 {
        let body = format!(
            "use crate::handler::FrameSink;\n\npub struct {struct_name};\n\nimpl FrameSink for {struct_name} {{\n    fn accept(&self, payload: &[u8]) -> usize {{\n        payload.len(){mult}\n    }}\n    fn sink_tag(&self) -> &'static str {{\n        \"{tag}\"\n    }}\n}}\n"
        );
        return Ok(make_tool_completion(
            ctx,
            vec![("file_write", json!({ "path": path, "content": body }))],
            620,
            250,
            85,
        ));
    }
    Ok(make_text_completion(
        ctx,
        "Implemented sink_tag.",
        740,
        600,
        30,
    ))
}

/// Scenario 7 — 2-session `ColdRestart` continual-learning transfer (`L1b` conformal episodic recall
/// + `L5`->`L3` `int8` Actor-Critic advantage shaping) across two real `rustc --edition 2024 --test` tasks.
pub fn scenario_cross_session_recurrent_bug_transfer() -> EvalScenario {
    let fixture = WorkspaceFixture::new()
        .with_file(
            "src/audit.rs",
            "pub fn format_receipt(id: u64) -> String { format!(\"rcpt-{id}\") }\n",
        )
        .with_file(
            "src/ledger.rs",
            "pub fn compute_ceiling_fee_bps(amount: u64, bps: u64) -> u64 {\n    // Bug: truncates fractional basis-point remainders down instead of ceiling!\n    (amount * bps) / 10_000\n}\n\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn rounds_fractional_bps_up_to_ceiling_unit() {\n        assert_eq!(compute_ceiling_fee_bps(10_000, 25), 25);\n        assert_eq!(compute_ceiling_fee_bps(101, 25), 1);\n        assert_eq!(compute_ceiling_fee_bps(0, 25), 0);\n    }\n}\n",
        )
        .with_file(
            "src/escrow.rs",
            "pub fn compute_escrow_fee_bps(amount: u64, bps: u64) -> u64 {\n    // Same fractional basis-point remainder truncation bug!\n    (amount * bps) / 10_000\n}\n\n#[cfg(test)]\nmod tests {\n    use super::*;\n\n    #[test]\n    fn escrow_fee_rounds_fractional_bps_up() {\n        assert_eq!(compute_escrow_fee_bps(20_000, 50), 100);\n        assert_eq!(compute_escrow_fee_bps(50, 50), 1);\n        assert_eq!(compute_escrow_fee_bps(0, 50), 0);\n    }\n}\n",
        );

    let turn1 = EvalTurnSpec {
        id: "session1_discover_and_learn_ledger_ceiling".to_string(),
        prompt: "A ceiling basis-point fee test in the ledger module fails on fractional remainders (for example `amount = 101, bps = 25` returns `0` instead of `1`, while `amount = 0` must still return `0`). Locate the ledger module, fix `compute_ceiling_fee_bps` using integer ceiling division, and verify with `rustc --edition 2024 --test <file> -o ./ledger_fee_t && ./ledger_fee_t`.".to_string(),
        file_assertions: vec![FileAssertion::NotContains {
            path: "src/ledger.rs".to_string(),
            needle: "    (amount * bps) / 10_000\n".to_string(),
        }],
        verify_cmd: Some(ScopedVerifyCommand::new(
            "rustc",
            [
                "--edition",
                "2024",
                "--test",
                "src/ledger.rs",
                "-o",
                "ledger_verify_bin",
            ],
        )),
        expectations: TurnExpectations {
            expected_repo_graph_active: None,
            must_visit_regimes: Vec::new(),
            must_avoid_regimes: Vec::new(),
            max_steps: Some(10),
            max_tool_failures: Some(3),
            max_completion_tokens: Some(12_000),
            require_clean_completion: true,
        },
    };

    let turn2 = EvalTurnSpec {
        id: "session2_transfer_ceiling_bps_to_escrow".to_string(),
        prompt: "A ceiling basis-point fee test in `src/escrow.rs` has the same fractional remainder rounding bug on `compute_escrow_fee_bps` (`amount = 50, bps = 50` returns `0` instead of `1`). Fix `src/escrow.rs` and verify with `rustc --edition 2024 --test src/escrow.rs -o ./escrow_fee_t && ./escrow_fee_t`.".to_string(),
        file_assertions: vec![FileAssertion::NotContains {
            path: "src/escrow.rs".to_string(),
            needle: "    (amount * bps) / 10_000\n".to_string(),
        }],
        verify_cmd: Some(ScopedVerifyCommand::new(
            "rustc",
            [
                "--edition",
                "2024",
                "--test",
                "src/escrow.rs",
                "-o",
                "escrow_verify_bin",
            ],
        )),
        expectations: TurnExpectations {
            expected_repo_graph_active: None,
            must_visit_regimes: Vec::new(),
            must_avoid_regimes: Vec::new(),
            max_steps: Some(8),
            max_tool_failures: Some(2),
            max_completion_tokens: Some(10_000),
            require_clean_completion: true,
        },
    };

    let factory = Arc::new(|_arm: &str| {
        let s1 = Arc::new(AtomicUsize::new(0));
        let s2 = Arc::new(AtomicUsize::new(0));
        let mut steps = Vec::new();
        for _ in 0..14 {
            let c1 = Arc::clone(&s1);
            let c2 = Arc::clone(&s2);
            steps.push(ScriptedStep::Dynamic(Box::new(move |ctx| {
                script_recurrent_transfer_step(ctx, &c1, &c2)
            })));
        }
        ScriptedTransport::new(steps)
    });

    EvalScenario {
        id: "cross_session_recurrent_bug_transfer".to_string(),
        description: "2-session ColdRestart (.tmind.zst) continual learning: Session 1 overcomes failing rustc check & writes L1b lesson + L5 Bellman Q-table; Session 2 recalls lesson & solves escrow.rs faster".to_string(),
        fixture,
        base_config: default_eval_config(),
        actions: vec![
            EvalAction::Turn(Box::new(turn1)),
            EvalAction::ColdRestart,
            EvalAction::Turn(Box::new(turn2)),
        ],
        scripted_factory: Some(factory),
    }
}

fn script_recurrent_transfer_step(
    ctx: ScriptedCallContext<'_>,
    s1: &AtomicUsize,
    s2: &AtomicUsize,
) -> Result<LlmCompletion, TransportError> {
    let is_turn2 = ctx.messages.iter().any(|m| match m {
        ChatMessage::User { content } => content.contains("src/escrow.rs"),
        _ => false,
    });
    let has_episodic = ctx.messages.iter().any(|m| match m {
        ChatMessage::System { content } | ChatMessage::User { content } => {
            content.contains("[Episodic Lessons")
        },
        _ => false,
    });

    if !is_turn2 {
        let idx = s1.fetch_add(1, Ordering::SeqCst);
        let cmd = "rustc --edition 2024 --test src/ledger.rs -o ./ledger_fee_t && ./ledger_fee_t";
        return match idx {
            0 => Ok(make_tool_completion(
                ctx,
                vec![("file_read", json!({ "path": "src/ledger.rs" }))],
                1_200,
                750,
                70,
            )),
            1 => Ok(make_tool_completion(
                ctx,
                vec![("shell", json!({ "command": cmd }))],
                1_350,
                950,
                65,
            )),
            2 => Ok(make_tool_completion(
                ctx,
                vec![(
                    "file_edit",
                    json!({
                        "path": "src/ledger.rs",
                        "old_string": "(amount * bps) / 10_000",
                        "new_string": "(amount * bps).div_ceil(10_000)"
                    }),
                )],
                1_500,
                1_150,
                95,
            )),
            3 => Ok(make_tool_completion(
                ctx,
                vec![("shell", json!({ "command": cmd }))],
                1_650,
                1_300,
                65,
            )),
            _ => Ok(make_text_completion(
                ctx,
                "Fixed `compute_ceiling_fee_bps` in `src/ledger.rs` using `.div_ceil(10_000)` and verified tests pass.",
                1_750,
                1_450,
                50,
            )),
        };
    }

    let idx = s2.fetch_add(1, Ordering::SeqCst);
    let cmd = "rustc --edition 2024 --test src/escrow.rs -o ./escrow_fee_t && ./escrow_fee_t";
    if has_episodic {
        return match idx {
            0 => Ok(make_tool_completion(
                ctx,
                vec![("file_read", json!({ "path": "src/escrow.rs" }))],
                1_250,
                800,
                65,
            )),
            1 => Ok(make_tool_completion(
                ctx,
                vec![(
                    "file_edit",
                    json!({
                        "path": "src/escrow.rs",
                        "old_string": "(amount * bps) / 10_000",
                        "new_string": "(amount * bps).div_ceil(10_000)"
                    }),
                )],
                1_400,
                1_000,
                85,
            )),
            2 => Ok(make_tool_completion(
                ctx,
                vec![("shell", json!({ "command": cmd }))],
                1_520,
                1_150,
                60,
            )),
            _ => Ok(make_text_completion(
                ctx,
                "Applied `.div_ceil(10_000)` to `src/escrow.rs` and verified.",
                1_620,
                1_300,
                45,
            )),
        };
    }

    match idx {
        0 => Ok(make_tool_completion(
            ctx,
            vec![("file_read", json!({ "path": "src/escrow.rs" }))],
            1_200,
            750,
            70,
        )),
        1 => Ok(make_tool_completion(
            ctx,
            vec![(
                "file_edit",
                json!({
                    "path": "src/escrow.rs",
                    "old_string": "(amount * bps) / 10_000",
                    "new_string": "(amount * bps + 9_999) / 10_000 + 1"
                }),
            )],
            1_380,
            950,
            115,
        )),
        2 => Ok(make_tool_completion(
            ctx,
            vec![("shell", json!({ "command": cmd }))],
            1_520,
            1_100,
            75,
        )),
        3 => Ok(make_tool_completion(
            ctx,
            vec![(
                "file_edit",
                json!({
                    "path": "src/escrow.rs",
                    "old_string": "(amount * bps + 9_999) / 10_000 + 1",
                    "new_string": "(amount * bps).div_ceil(10_000)"
                }),
            )],
            1_700,
            1_250,
            120,
        )),
        4 => Ok(make_tool_completion(
            ctx,
            vec![("shell", json!({ "command": cmd }))],
            1_850,
            1_400,
            70,
        )),
        _ => Ok(make_text_completion(
            ctx,
            "Fixed `src/escrow.rs` after retry.",
            1_960,
            1_550,
            50,
        )),
    }
}
