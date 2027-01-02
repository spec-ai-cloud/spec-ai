//! Structured evaluation reports, A/B first-divergence step diffs, and `spec-ai-monitor`
//! `.behavior.json` capture export matching `crates/spec-ai-monitor/src/behavior.rs`.

use super::arms::ControlArm;
use super::debug::TripwireHit;
use super::scenario::{InvariantViolation, VerifyCommandResult};
use crate::layers::ToolGateVerdict;
use crate::runtime::{StepControlFrame, TurnReport};
use crate::transport::ParameterDrift;
use anyhow::Context;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnEvalOutcome {
    pub turn_id: String,
    pub turn_index: usize,
    pub prompt: String,
    pub passed: bool,
    pub violations: Vec<InvariantViolation>,
    pub verify_result: Option<VerifyCommandResult>,
    pub report: TurnReport,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScenarioArmReport {
    pub scenario_id: String,
    pub arm: ControlArm,
    pub passed: bool,
    pub turns: Vec<TurnEvalOutcome>,
    pub cold_restarts: usize,
    pub tripwire_hits: Vec<TripwireHit>,
    pub parameter_drifts: Vec<ParameterDrift>,
    pub total_steps: usize,
    pub total_uncached_prompt_tokens: u32,
    pub total_cached_prompt_tokens: u32,
    #[serde(default)]
    pub provider_cache_hit_pct: f32,
    #[serde(default)]
    pub wire_prompt_tokens: u32,
    #[serde(default)]
    pub wire_cached_prompt_tokens: u32,
    #[serde(default)]
    pub wire_cache_hit_pct: f32,
    #[serde(default)]
    pub unforced_prefix_breaks: usize,
    pub total_completion_tokens: u32,
    pub total_l4_interventions: usize,
    pub wall_time_ms: u64,
}

impl ScenarioArmReport {
    /// Flatten all parent steps across turns in execution order.
    pub fn flattened_steps(&self) -> Vec<(usize, &str, &StepControlFrame)> {
        let mut out = Vec::new();
        for t in &self.turns {
            for s in &t.report.steps {
                out.push((t.turn_index, t.turn_id.as_str(), s));
            }
        }
        out
    }

    /// Export a valid `spec-ai-monitor` BehaviorCapture JSON document (`.behavior.json`).
    ///
    /// Conforms strictly to `spec_ai_monitor::behavior::validate`:
    /// - truthy `scenario` & `run_id`, object `config`, strictly increasing `tick` integers,
    /// - every tick carries `input`, `observed`, `expected`, `reward`, `confidence`, `evidence`.
    pub fn to_monitor_behavior_capture(&self) -> Value {
        let mut ticks = Vec::new();
        let mut global_tick: i64 = 0;

        for turn in &self.turns {
            let advantages = &turn.report.l5_episode.step_advantages;
            for (idx, frame) in turn.report.steps.iter().enumerate() {
                let applied = frame.l3.applied_regime.map_or("baseline", |r| r.as_str());
                let predicted = frame.l3.predicted_regime.as_str();
                let adv = advantages.get(idx).copied().unwrap_or(0.0);
                let conf = 1.0 - (f64::from(frame.l3.margin_uncertainty_u16) / 65_535.0);
                let l4_verdicts: Vec<String> = frame
                    .l4_traces
                    .iter()
                    .map(|t| format_verdict_tag(&t.verdict))
                    .collect();
                let tools: Vec<&str> = frame
                    .tools_executed
                    .iter()
                    .map(|t| t.tool_name.as_str())
                    .collect();

                ticks.push(json!({
                    "tick": global_tick,
                    "turn_index": turn.turn_index,
                    "turn_id": turn.turn_id,
                    "step_index": frame.step_index,
                    "input": {
                        "sensors": frame.named_instant_sensors(),
                        "l2_stall_hazard": frame.l2_before.stall_hazard_01,
                        "l2_trunc_hazard": frame.l2_before.trunc_hazard_01,
                        "l0_novelty": turn.report.l0_intake.novelty_01,
                        "l0b_probes": turn.report.l0b_intake.probs(),
                        "l1_repo_graph_top_k": turn.report.l1_intake.repo_graph_top_k,
                        "l1b_episodic_bytes": turn.report.episodic_memory.injected_bytes,
                    },
                    "observed": {
                        "applied_regime": applied,
                        "model": frame.l3.dispatch.model,
                        "effort": frame.l3.dispatch.effort.as_str(),
                        "temperature": frame.l3.dispatch.temperature,
                        "max_output_tokens": frame.l3.dispatch.max_output_tokens,
                        "abstained": frame.l3.abstained,
                        "tools": tools,
                        "l4_verdicts": l4_verdicts,
                        "policy_verdicts": frame.policy_verdicts,
                        "l6_fold_triggered": frame.l6_fold.triggered,
                        "l6_bytes_reclaimed": frame.l6_fold.bytes_reclaimed,
                        "l3b_vetoed_fanout": frame.l3b_partition.vetoed_fanout,
                        "stream_spin_aborted": frame.stream_health.spin_aborted,
                        "mcp_tools_advertised": frame.tool_schema_scope.advertised_external_tools,
                        "finish_reason": frame.finish_reason,
                        "prompt_tokens": frame.usage.prompt_tokens,
                        "cached_tokens": frame.usage.cached_tokens,
                        "cache_hit_pct": (f64::from(frame.usage.cache_hit_pct()) * 100.0).round() / 100.0,
                        "wire_cache_hit_pct": (f64::from(frame.kv_cache.wire_hit_pct) * 100.0).round() / 100.0,
                        "prefix_break_reason": frame.kv_cache.prefix_break_reason,
                        "completion_tokens": frame.usage.completion_tokens,
                    },
                    "expected": {
                        "predicted_regime": predicted,
                        "online_update_trigger": frame.online_update_trigger,
                    },
                    "reward": adv,
                    "confidence": (conf * 10_000.0).round() / 10_000.0,
                    "evidence": {
                        "masked_probs": frame.l3.masked_probs,
                        "margin_uncertainty_u16": frame.l3.margin_uncertainty_u16,
                        "temporal_uncertainty_u8": frame.l3.temporal_uncertainty_u8,
                        "weight_delta_l2": frame.weight_delta_l2,
                        "kv_cache": frame.kv_cache,
                    }
                }));
                global_tick += 1;
            }
        }

        // Ensure even a 0-step edge case emits a valid non-empty capture if needed; normal turns have >= 1 step.
        let initial_l0 = self
            .turns
            .first()
            .map(|t| json!(t.report.l0_intake))
            .unwrap_or(Value::Null);

        json!({
            "scenario": self.scenario_id,
            "run_id": format!("{}-{}", self.scenario_id, self.arm.as_str()),
            "config": {
                "arm": self.arm.as_str(),
                "cold_restarts": self.cold_restarts,
            },
            "initial_state": initial_l0,
            "passed": self.passed,
            "total_steps": self.total_steps,
            "total_uncached_prompt_tokens": self.total_uncached_prompt_tokens,
            "total_cached_prompt_tokens": self.total_cached_prompt_tokens,
            "cache_hit_pct": (f64::from(self.provider_cache_hit_pct) * 100.0).round() / 100.0,
            "wire_prompt_tokens": self.wire_prompt_tokens,
            "wire_cached_prompt_tokens": self.wire_cached_prompt_tokens,
            "wire_cache_hit_pct": (f64::from(self.wire_cache_hit_pct) * 100.0).round() / 100.0,
            "unforced_prefix_breaks": self.unforced_prefix_breaks,
            "total_completion_tokens": self.total_completion_tokens,
            "ticks": ticks,
        })
    }
}

fn format_verdict_tag(v: &ToolGateVerdict) -> String {
    match v {
        ToolGateVerdict::Allow => "allow".to_string(),
        ToolGateVerdict::DeduplicateCached { .. } => "deduplicate_cached".to_string(),
        ToolGateVerdict::BlockAndSteer { .. } => "block_and_steer".to_string(),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TickDivergence {
    pub global_tick: usize,
    pub turn_index: usize,
    pub step_index: usize,
    pub baseline_regime: String,
    pub candidate_regime: String,
    pub baseline_model: String,
    pub candidate_model: String,
    pub baseline_max_tokens: u32,
    pub candidate_max_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalDiffReport {
    pub scenario_id: String,
    pub baseline_arm: ControlArm,
    pub candidate_arm: ControlArm,
    pub baseline_passed: bool,
    pub candidate_passed: bool,
    pub first_divergence: Option<TickDivergence>,
    pub steps_delta: isize,
    pub uncached_input_delta: i64,
    pub completion_tokens_delta: i64,
    pub l4_interventions_delta: isize,
}

impl EvalDiffReport {
    pub fn compare(baseline: &ScenarioArmReport, candidate: &ScenarioArmReport) -> Self {
        let b_steps = baseline.flattened_steps();
        let c_steps = candidate.flattened_steps();
        let shared = b_steps.len().min(c_steps.len());
        let mut first_divergence = None;

        for tick in 0..shared {
            let (t_idx, _, bf) = b_steps[tick];
            let (_, _, cf) = c_steps[tick];
            let b_reg = bf.l3.applied_regime.map_or("baseline", |r| r.as_str());
            let c_reg = cf.l3.applied_regime.map_or("baseline", |r| r.as_str());
            let differs = b_reg != c_reg
                || bf.l3.dispatch.model != cf.l3.dispatch.model
                || bf.l3.dispatch.max_output_tokens != cf.l3.dispatch.max_output_tokens
                || bf.l3.dispatch.effort != cf.l3.dispatch.effort;
            if differs {
                first_divergence = Some(TickDivergence {
                    global_tick: tick,
                    turn_index: t_idx,
                    step_index: bf.step_index,
                    baseline_regime: b_reg.to_string(),
                    candidate_regime: c_reg.to_string(),
                    baseline_model: bf.l3.dispatch.model.clone(),
                    candidate_model: cf.l3.dispatch.model.clone(),
                    baseline_max_tokens: bf.l3.dispatch.max_output_tokens,
                    candidate_max_tokens: cf.l3.dispatch.max_output_tokens,
                });
                break;
            }
        }

        Self {
            scenario_id: candidate.scenario_id.clone(),
            baseline_arm: baseline.arm,
            candidate_arm: candidate.arm,
            baseline_passed: baseline.passed,
            candidate_passed: candidate.passed,
            first_divergence,
            steps_delta: candidate.total_steps as isize - baseline.total_steps as isize,
            uncached_input_delta: i64::from(candidate.total_uncached_prompt_tokens)
                - i64::from(baseline.total_uncached_prompt_tokens),
            completion_tokens_delta: i64::from(candidate.total_completion_tokens)
                - i64::from(baseline.total_completion_tokens),
            l4_interventions_delta: candidate.total_l4_interventions as isize
                - baseline.total_l4_interventions as isize,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalSuiteReport {
    pub mode: String,
    pub runs: Vec<ScenarioArmReport>,
    pub diffs: Vec<EvalDiffReport>,
}

impl EvalSuiteReport {
    pub fn all_passed(&self) -> bool {
        self.runs.iter().all(|r| r.passed)
    }

    pub fn render_markdown_summary(&self) -> String {
        let mut out = String::new();
        out.push_str("# `spec-ai-next` Programmatic Evaluation Summary\n\n");
        out.push_str(&format!("Mode: `{}`\n\n", self.mode));
        out.push_str(
            "| Scenario | Arm | Pass | Steps | Uncached In | Cached In | Hit % | Wire Hit % | Breaks | Output | L4 Gate | Time (ms) |\n",
        );
        out.push_str(
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
        );
        for r in &self.runs {
            let status = if r.passed { "PASS" } else { "FAIL" };
            out.push_str(&format!(
                "| `{}` | `{}` | {} | {} | {} | {} | {:.1}% | {:.1}% | {} | {} | {} | {} |\n",
                r.scenario_id,
                r.arm.as_str(),
                status,
                r.total_steps,
                r.total_uncached_prompt_tokens,
                r.total_cached_prompt_tokens,
                r.provider_cache_hit_pct,
                r.wire_cache_hit_pct,
                r.unforced_prefix_breaks,
                r.total_completion_tokens,
                r.total_l4_interventions,
                r.wall_time_ms,
            ));
        }
        if !self.diffs.is_empty() {
            out.push_str("\n## Ablation & Divergence Diffs\n\n");
            out.push_str(
                "| Scenario | Baseline -> Candidate | First Divergence | Steps Δ | Uncached In Δ | Output Δ | L4 Δ |\n",
            );
            out.push_str("| --- | --- | --- | ---: | ---: | ---: | ---: |\n");
            for d in &self.diffs {
                let div = match &d.first_divergence {
                    Some(fd) => format!(
                        "tick {} ({} -> {})",
                        fd.global_tick, fd.baseline_regime, fd.candidate_regime
                    ),
                    None => "none".to_string(),
                };
                out.push_str(&format!(
                    "| `{}` | `{}` -> `{}` | {} | {:+} | {:+} | {:+} | {:+} |\n",
                    d.scenario_id,
                    d.baseline_arm.as_str(),
                    d.candidate_arm.as_str(),
                    div,
                    d.steps_delta,
                    d.uncached_input_delta,
                    d.completion_tokens_delta,
                    d.l4_interventions_delta,
                ));
            }
        }
        out
    }

    pub fn write_artifacts(&self, out_dir: &Path) -> anyhow::Result<()> {
        std::fs::create_dir_all(out_dir)?;
        let report_path = out_dir.join("eval_report.json");
        std::fs::write(&report_path, serde_json::to_vec_pretty(self)?)
            .with_context(|| format!("Failed writing {}", report_path.display()))?;

        let md_path = out_dir.join("summary.md");
        std::fs::write(&md_path, self.render_markdown_summary())?;

        for run in &self.runs {
            let beh_name = format!("{}--{}.behavior.json", run.scenario_id, run.arm.as_str());
            let beh_path = out_dir.join(beh_name);
            let beh_val = run.to_monitor_behavior_capture();
            std::fs::write(&beh_path, serde_json::to_vec_pretty(&beh_val)?)?;
        }
        Ok(())
    }
}
