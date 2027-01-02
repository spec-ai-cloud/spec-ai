//! In-process Programmatic Evaluation & Deep Debugging Engine for `spec-ai-next`.
//!
//! Runs tightly scoped multi-turn scenarios (`EvalScenario`) across ablation arms (`ControlArm`)
//! and interchangeable transports (`Scripted`, `Cassette` record/replay, or `Live` Groq),
//! firing synchronous `lldb-mcp` tripwires (`debug_tripwire`) and exporting A/B diffs plus
//! `spec-ai-monitor` `.behavior.json` captures.

pub mod arms;
pub mod catalog;
pub mod debug;
pub mod report;
pub mod scenario;

pub use arms::{ControlArm, EvalArmHook};
pub use catalog::{builtin_scenarios, extended_scenarios, find_scenario, select_scenarios};
pub use debug::{TripwireContext, TripwireHit, TripwireRule, debug_tripwire};
pub use report::{
    EvalDiffReport, EvalSuiteReport, ScenarioArmReport, TickDivergence, TurnEvalOutcome,
};
pub use scenario::{
    EvalAction, EvalScenario, EvalTurnSpec, FileAssertion, InvariantViolation, ScopedVerifyCommand,
    TurnExpectations, VerifyCommandResult, WorkspaceFixture,
};

use crate::embed::TextEmbedder;
use crate::layers::ToolGateVerdict;
use crate::runtime::{NextAgent, TurnReport};
use crate::transport::{CassetteMode, CassetteTransport, LlmTransport};
use anyhow::{Context, bail};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

pub enum EvalTransportMode {
    /// Deterministic in-memory `ScriptedTransport` supplied by each scenario (`< 50 ms`).
    Scripted,
    /// Execute against a live transport while recording `.cassette.json` per `(scenario, arm)`.
    Record {
        live_transport: Arc<dyn LlmTransport>,
        cassette_dir: PathBuf,
    },
    /// Replay previously saved `.cassette.json` files offline with `ParameterDrift` tracking.
    Replay { cassette_dir: PathBuf, strict: bool },
    /// Execute directly against a live transport without reading/writing cassettes.
    Live { transport: Arc<dyn LlmTransport> },
}

impl EvalTransportMode {
    pub const fn label(&self) -> &'static str {
        match self {
            Self::Scripted => "scripted",
            Self::Record { .. } => "record",
            Self::Replay { strict: true, .. } => "replay-strict",
            Self::Replay { strict: false, .. } => "replay-relaxed",
            Self::Live { .. } => "live",
        }
    }
}

pub struct EvalRunner {
    embedder: Arc<dyn TextEmbedder>,
    tripwires: Vec<TripwireRule>,
}

impl EvalRunner {
    pub fn new(embedder: Arc<dyn TextEmbedder>) -> Self {
        Self {
            embedder,
            tripwires: Vec::new(),
        }
    }

    pub fn with_tripwires(mut self, tripwires: Vec<TripwireRule>) -> Self {
        self.tripwires = tripwires;
        self
    }

    pub fn run_suite(
        &self,
        scenarios: &[EvalScenario],
        arms: &[ControlArm],
        mode: &EvalTransportMode,
    ) -> anyhow::Result<EvalSuiteReport> {
        let mut runs = Vec::new();
        let mut diffs = Vec::new();

        for scenario in scenarios {
            let mut scen_runs = Vec::with_capacity(arms.len());
            for &arm in arms {
                let rep = self.run_scenario_arm(scenario, arm, mode)?;
                scen_runs.push(rep);
            }
            append_scenario_diffs(&scen_runs, &mut diffs);
            runs.extend(scen_runs);
        }

        Ok(EvalSuiteReport {
            mode: mode.label().to_string(),
            runs,
            diffs,
        })
    }

    pub fn run_scenario_arm(
        &self,
        scenario: &EvalScenario,
        arm: ControlArm,
        mode: &EvalTransportMode,
    ) -> anyhow::Result<ScenarioArmReport> {
        let started = Instant::now();
        let temp_ws = tempfile::tempdir().context("Failed creating isolated eval tempdir")?;
        scenario.fixture.materialize(temp_ws.path())?;

        let snap_path = temp_ws.path().join(".spec-ai-next-control.tmind.zst");
        let mut cfg = arm.apply_to_config(&scenario.base_config);
        cfg.control.snapshot_path = Some(snap_path.clone());

        let (transport, cassette_handle) = resolve_transport(scenario, arm, mode)?;
        let hook = Arc::new(EvalArmHook::new(&scenario.id, arm, self.tripwires.clone()));

        let mut agent = build_eval_agent(
            temp_ws.path(),
            cfg.clone(),
            self.embedder.clone(),
            transport.clone(),
            hook.clone(),
        );

        let mut turns = Vec::new();
        let mut cold_restarts = 0usize;
        let mut turn_index = 0usize;

        for action in &scenario.actions {
            match action {
                EvalAction::ColdRestart => {
                    agent.control_stack().save_zst(&snap_path)?;
                    drop(agent);
                    cold_restarts += 1;
                    agent = build_eval_agent(
                        temp_ws.path(),
                        cfg.clone(),
                        self.embedder.clone(),
                        transport.clone(),
                        hook.clone(),
                    );
                },
                EvalAction::Turn(spec) => {
                    hook.set_turn_index(turn_index);
                    let report = RuntimeBlockOn::run(agent.run_turn(&spec.prompt))?;
                    let outcome = evaluate_completed_turn(
                        temp_ws.path(),
                        &scenario.id,
                        arm,
                        turn_index,
                        spec,
                        report,
                        &self.tripwires,
                        &hook,
                    );
                    turns.push(outcome);
                    turn_index += 1;
                },
            }
        }

        let parameter_drifts = finalize_cassette(scenario, arm, mode, cassette_handle.as_ref())?;
        let all_passed = turns.iter().all(|t| t.passed);
        let agg = aggregate_turn_metrics(&turns);

        Ok(ScenarioArmReport {
            scenario_id: scenario.id.clone(),
            arm,
            passed: all_passed,
            turns,
            cold_restarts,
            tripwire_hits: hook.hits(),
            parameter_drifts,
            total_steps: agg.steps,
            total_uncached_prompt_tokens: agg.uncached_in,
            total_cached_prompt_tokens: agg.cached_in,
            provider_cache_hit_pct: agg.provider_hit_pct,
            wire_prompt_tokens: agg.wire_prompt_in,
            wire_cached_prompt_tokens: agg.wire_cached_in,
            wire_cache_hit_pct: agg.wire_hit_pct,
            unforced_prefix_breaks: agg.unforced_breaks,
            total_completion_tokens: agg.comp_out,
            total_l4_interventions: agg.l4_count,
            wall_time_ms: started.elapsed().as_millis() as u64,
        })
    }
}

/// Async version of [`EvalRunner`] methods when already inside an async Tokio context.
impl EvalRunner {
    pub async fn run_scenario_arm_async(
        &self,
        scenario: &EvalScenario,
        arm: ControlArm,
        mode: &EvalTransportMode,
    ) -> anyhow::Result<ScenarioArmReport> {
        let started = Instant::now();
        let temp_ws = tempfile::tempdir().context("Failed creating isolated eval tempdir")?;
        scenario.fixture.materialize(temp_ws.path())?;

        let snap_path = temp_ws.path().join(".spec-ai-next-control.tmind.zst");
        let mut cfg = arm.apply_to_config(&scenario.base_config);
        cfg.control.snapshot_path = Some(snap_path.clone());

        let (transport, cassette_handle) = resolve_transport(scenario, arm, mode)?;
        let hook = Arc::new(EvalArmHook::new(&scenario.id, arm, self.tripwires.clone()));

        let mut agent = build_eval_agent(
            temp_ws.path(),
            cfg.clone(),
            self.embedder.clone(),
            transport.clone(),
            hook.clone(),
        );

        let mut turns = Vec::new();
        let mut cold_restarts = 0usize;
        let mut turn_index = 0usize;

        for action in &scenario.actions {
            match action {
                EvalAction::ColdRestart => {
                    agent.control_stack().save_zst(&snap_path)?;
                    drop(agent);
                    cold_restarts += 1;
                    agent = build_eval_agent(
                        temp_ws.path(),
                        cfg.clone(),
                        self.embedder.clone(),
                        transport.clone(),
                        hook.clone(),
                    );
                },
                EvalAction::Turn(spec) => {
                    hook.set_turn_index(turn_index);
                    let report = agent.run_turn(&spec.prompt).await?;
                    let outcome = evaluate_completed_turn(
                        temp_ws.path(),
                        &scenario.id,
                        arm,
                        turn_index,
                        spec,
                        report,
                        &self.tripwires,
                        &hook,
                    );
                    turns.push(outcome);
                    turn_index += 1;
                },
            }
        }

        let parameter_drifts = finalize_cassette(scenario, arm, mode, cassette_handle.as_ref())?;
        let all_passed = turns.iter().all(|t| t.passed);
        let agg = aggregate_turn_metrics(&turns);

        Ok(ScenarioArmReport {
            scenario_id: scenario.id.clone(),
            arm,
            passed: all_passed,
            turns,
            cold_restarts,
            tripwire_hits: hook.hits(),
            parameter_drifts,
            total_steps: agg.steps,
            total_uncached_prompt_tokens: agg.uncached_in,
            total_cached_prompt_tokens: agg.cached_in,
            provider_cache_hit_pct: agg.provider_hit_pct,
            wire_prompt_tokens: agg.wire_prompt_in,
            wire_cached_prompt_tokens: agg.wire_cached_in,
            wire_cache_hit_pct: agg.wire_hit_pct,
            unforced_prefix_breaks: agg.unforced_breaks,
            total_completion_tokens: agg.comp_out,
            total_l4_interventions: agg.l4_count,
            wall_time_ms: started.elapsed().as_millis() as u64,
        })
    }

    pub async fn run_suite_async(
        &self,
        scenarios: &[EvalScenario],
        arms: &[ControlArm],
        mode: &EvalTransportMode,
    ) -> anyhow::Result<EvalSuiteReport> {
        let mut runs = Vec::new();
        let mut diffs = Vec::new();

        for scenario in scenarios {
            let mut scen_runs = Vec::with_capacity(arms.len());
            for &arm in arms {
                let rep = self.run_scenario_arm_async(scenario, arm, mode).await?;
                scen_runs.push(rep);
            }
            append_scenario_diffs(&scen_runs, &mut diffs);
            runs.extend(scen_runs);
        }

        Ok(EvalSuiteReport {
            mode: mode.label().to_string(),
            runs,
            diffs,
        })
    }
}

struct RuntimeBlockOn;

impl RuntimeBlockOn {
    fn run<F: std::future::Future>(fut: F) -> F::Output {
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            tokio::task::block_in_place(|| handle.block_on(fut))
        } else {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("tokio current_thread runtime")
                .block_on(fut)
        }
    }
}

fn build_eval_agent(
    ws: &Path,
    cfg: crate::config::NextConfig,
    embedder: Arc<dyn TextEmbedder>,
    transport: Arc<dyn LlmTransport>,
    hook: Arc<EvalArmHook>,
) -> NextAgent {
    let mut agent = NextAgent::new(ws, cfg, embedder, transport);
    agent.set_hook(Some(hook));
    agent
}

pub fn cassette_file_path(dir: &Path, scenario_id: &str, arm: ControlArm) -> PathBuf {
    dir.join(format!("{scenario_id}--{}.cassette.json", arm.as_str()))
}

fn resolve_transport(
    scenario: &EvalScenario,
    arm: ControlArm,
    mode: &EvalTransportMode,
) -> anyhow::Result<(Arc<dyn LlmTransport>, Option<CassetteTransport>)> {
    match mode {
        EvalTransportMode::Scripted => {
            let factory = scenario.scripted_factory.as_ref().ok_or_else(|| {
                anyhow::anyhow!(
                    "Scenario '{}' does not define a ScriptedTransport factory",
                    scenario.id
                )
            })?;
            let scripted = factory(arm.as_str());
            Ok((Arc::new(scripted), None))
        },
        EvalTransportMode::Record {
            live_transport,
            cassette_dir: _,
        } => {
            let cas = CassetteTransport::record(&scenario.id, live_transport.clone());
            Ok((Arc::new(cas.clone()), Some(cas)))
        },
        EvalTransportMode::Replay {
            cassette_dir,
            strict,
        } => {
            let primary = cassette_file_path(cassette_dir, &scenario.id, arm);
            let fallback = cassette_file_path(cassette_dir, &scenario.id, ControlArm::FullStack);
            let path = if primary.is_file() {
                primary
            } else if fallback.is_file() {
                fallback
            } else {
                bail!(
                    "Missing cassette file {} (and fallback {})",
                    primary.display(),
                    fallback.display()
                );
            };
            let replay_mode = if *strict {
                CassetteMode::ReplayStrict
            } else {
                CassetteMode::ReplayRelaxed
            };
            let cas = CassetteTransport::replay_from_file(&path, replay_mode)?;
            Ok((Arc::new(cas.clone()), Some(cas)))
        },
        EvalTransportMode::Live { transport } => Ok((transport.clone(), None)),
    }
}

fn finalize_cassette(
    scenario: &EvalScenario,
    arm: ControlArm,
    mode: &EvalTransportMode,
    cas: Option<&CassetteTransport>,
) -> anyhow::Result<Vec<crate::transport::ParameterDrift>> {
    let Some(cassette) = cas else {
        return Ok(Vec::new());
    };
    if let EvalTransportMode::Record { cassette_dir, .. } = mode {
        let out_path = cassette_file_path(cassette_dir, &scenario.id, arm);
        cassette.save(&out_path)?;
    }
    Ok(cassette.drifts())
}

#[allow(clippy::too_many_arguments)]
fn evaluate_completed_turn(
    ws: &Path,
    scenario_id: &str,
    arm: ControlArm,
    turn_index: usize,
    spec: &EvalTurnSpec,
    report: TurnReport,
    tripwires: &[TripwireRule],
    hook: &EvalArmHook,
) -> TurnEvalOutcome {
    let mut violations = spec.expectations.evaluate(turn_index, &report);

    for fa in &spec.file_assertions {
        if let Some(msg) = fa.evaluate(ws) {
            violations.push(InvariantViolation {
                turn_index,
                step_index: None,
                rule: "file_assertion".to_string(),
                detail: msg,
            });
        }
    }

    let verify_result = spec.verify_cmd.as_ref().map(|cmd| cmd.execute(ws));
    if let Some(ref vr) = verify_result
        && !vr.passed
    {
        violations.push(InvariantViolation {
            turn_index,
            step_index: None,
            rule: "verify_cmd".to_string(),
            detail: format!(
                "verify command failed (exit {:?}): {}",
                vr.exit_code, vr.output_preview
            ),
        });
    }

    let traps_on_violation = tripwires
        .iter()
        .any(|r| matches!(r, TripwireRule::OnInvariantViolation));
    if traps_on_violation
        && !violations.is_empty()
        && let Some(last_frame) = report.steps.last()
    {
        let reason = format!(
            "invariant_violation({}: {})",
            violations[0].rule, violations[0].detail
        );
        let ctx = TripwireContext {
            scenario_id,
            arm_name: arm.as_str(),
            turn_index,
            reason: reason.clone(),
            named_sensors: last_frame.named_instant_sensors(),
            frame: last_frame,
            control_snapshot: Some(report.snapshot_after.clone()),
        };
        debug_tripwire(&ctx);
        let applied = last_frame
            .l3
            .applied_regime
            .map_or("baseline", |r| r.as_str())
            .to_string();
        hook.record_hit(TripwireHit {
            turn_index,
            step_index: last_frame.step_index,
            reason,
            applied_regime: applied,
            stall_hazard_01: last_frame.l2_after.stall_hazard_01,
            trunc_hazard_01: last_frame.l2_after.trunc_hazard_01,
            margin_uncertainty_u16: last_frame.l3.margin_uncertainty_u16,
        });
    }

    let passed = violations.is_empty();
    TurnEvalOutcome {
        turn_id: spec.id.clone(),
        turn_index,
        prompt: spec.prompt.clone(),
        passed,
        violations,
        verify_result,
        report,
    }
}

struct AggregatedTurnMetrics {
    steps: usize,
    uncached_in: u32,
    cached_in: u32,
    provider_hit_pct: f32,
    wire_prompt_in: u32,
    wire_cached_in: u32,
    wire_hit_pct: f32,
    unforced_breaks: usize,
    comp_out: u32,
    l4_count: usize,
}

fn aggregate_turn_metrics(turns: &[TurnEvalOutcome]) -> AggregatedTurnMetrics {
    let mut steps = 0usize;
    let mut uncached_in = 0u32;
    let mut cached_in = 0u32;
    let mut wire_prompt_in = 0u32;
    let mut wire_cached_in = 0u32;
    let mut unforced_breaks = 0usize;
    let mut comp_out = 0u32;
    let mut l4_count = 0usize;

    for t in turns {
        steps += t.report.steps.len();
        let p = t.report.total_usage.prompt_tokens;
        let c = t.report.total_usage.cached_tokens.min(p);
        uncached_in = uncached_in.saturating_add(p - c);
        cached_in = cached_in.saturating_add(c);
        comp_out = comp_out.saturating_add(t.report.total_usage.completion_tokens);

        for s in &t.report.steps {
            wire_prompt_in = wire_prompt_in.saturating_add(s.kv_cache.wire_prefix_tokens);
            wire_cached_in = wire_cached_in.saturating_add(s.kv_cache.wire_cached_prefix_tokens);
            if s.kv_cache.is_unforced_break() {
                unforced_breaks += 1;
            }
        }
        for w in &t.report.worker_reports {
            for s in &w.report.steps {
                wire_prompt_in = wire_prompt_in.saturating_add(s.kv_cache.wire_prefix_tokens);
                wire_cached_in =
                    wire_cached_in.saturating_add(s.kv_cache.wire_cached_prefix_tokens);
                if s.kv_cache.is_unforced_break() {
                    unforced_breaks += 1;
                }
            }
        }

        l4_count += t
            .report
            .steps
            .iter()
            .flat_map(|s| &s.l4_traces)
            .filter(|tr| !matches!(tr.verdict, ToolGateVerdict::Allow))
            .count();
    }

    let total_provider_in = uncached_in.saturating_add(cached_in);
    AggregatedTurnMetrics {
        steps,
        uncached_in,
        cached_in,
        provider_hit_pct: crate::transport::cache_hit_pct(cached_in, total_provider_in),
        wire_prompt_in,
        wire_cached_in,
        wire_hit_pct: crate::transport::cache_hit_pct(wire_cached_in, wire_prompt_in),
        unforced_breaks,
        comp_out,
        l4_count,
    }
}

fn append_scenario_diffs(scen_runs: &[ScenarioArmReport], diffs: &mut Vec<EvalDiffReport>) {
    if scen_runs.len() < 2 {
        return;
    }
    // Prefer `AbstainBaseline` (or any non-FullStack ablation) as baseline against `FullStack` when both exist.
    let full_idx = scen_runs
        .iter()
        .position(|r| r.arm == ControlArm::FullStack);
    if let Some(fi) = full_idx {
        for (idx, other) in scen_runs.iter().enumerate() {
            if idx != fi {
                diffs.push(EvalDiffReport::compare(other, &scen_runs[fi]));
            }
        }
        return;
    }
    for other in &scen_runs[1..] {
        diffs.push(EvalDiffReport::compare(&scen_runs[0], other));
    }
}
