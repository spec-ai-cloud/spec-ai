//! Programmatic control-plane ablation arms (`ControlArm`) across `L0`..`L6` and `P2`.

use super::debug::{
    TripwireContext, TripwireHit, TripwireRule, check_and_fire_step_tripwires, debug_tripwire,
};
use crate::config::NextConfig;
use crate::layers::{
    L0PerceptionOut, L0bProbeOut, L1IntakeDecision, L3_INSTANT_DIM, L6FoldTrace,
    L6SalienceCompactor, PromptStructureSummary, RegimeMask, ToolGateVerdict,
};
use crate::runtime::{ControlLoopHook, StepControlFrame, StepOverride, TurnReport};
use crate::transport::{ChatMessage, ToolCallSpec};
use anyhow::bail;
use serde::{Deserialize, Serialize};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ControlArm {
    /// All `tinymind` layers (`L0`, `L0b`, `L1`, `L1b`, `L2`, `L3`, `L3b`, `L4`, `L5`, `L6`) active + online learning.
    FullStack,
    /// Forward inference active; online weight updates frozen.
    FrozenPrior,
    /// Forces `L3` conformal abstention (`coder`, `Medium`, `8,192`) and static `[Repo Graph]` off.
    AbstainBaseline,
    /// Forces `L1` `[Repo Graph]` recall on (`top_k = 6`).
    AlwaysRepoGraph,
    /// Forces `L1` `[Repo Graph]` recall off (`top_k = 0`).
    NeverRepoGraph,
    /// Bypasses `L4` `TOOL_GATE_GBDT` deduplication & semantic loop blocking.
    NoL4Gate,
    /// Disables `L0b` `blink` intent probes, reverting `L1` to legacy boolean keyword flags.
    LexicalL1Frontend,
    /// Disables `L6` sawtooth working-memory compaction (pure append-only).
    NoL6Compaction,
    /// Naive sliding-window truncation on *every* step (KV-cache-breaking control arm).
    SlidingWindowEveryStep,
    /// Disables `L3b` subgraph coupling partitioner & fan-out veto (unguided LLM sharding).
    UnguidedFanOut,
    /// Disables `L1b` episodic lesson recall & write.
    NoEpisodicMemory,
    /// Forces `L1b` to inject top-3 episodic lessons unconditionally (un-gated RAG control).
    AlwaysTop3Episodic,
    /// Disables `blink` top-`K` MCP schema scoping (advertises all external MCP tools every step).
    UnscopedMcpSchemas,
}

impl ControlArm {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FullStack => "full",
            Self::FrozenPrior => "frozen",
            Self::AbstainBaseline => "abstain",
            Self::AlwaysRepoGraph => "always-graph",
            Self::NeverRepoGraph => "never-graph",
            Self::NoL4Gate => "no-l4",
            Self::LexicalL1Frontend => "lexical-l1",
            Self::NoL6Compaction => "no-l6",
            Self::SlidingWindowEveryStep => "sliding-window",
            Self::UnguidedFanOut => "unguided-fanout",
            Self::NoEpisodicMemory => "no-episodic",
            Self::AlwaysTop3Episodic => "always-episodic",
            Self::UnscopedMcpSchemas => "unscoped-mcp",
        }
    }

    pub fn parse_one(token: &str) -> anyhow::Result<Self> {
        match token.trim().to_ascii_lowercase().as_str() {
            "full" | "full-stack" | "fullstack" => Ok(Self::FullStack),
            "frozen" | "frozen-prior" => Ok(Self::FrozenPrior),
            "abstain" | "abstain-baseline" | "baseline" => Ok(Self::AbstainBaseline),
            "always-graph" | "always-repo-graph" => Ok(Self::AlwaysRepoGraph),
            "never-graph" | "never-repo-graph" | "no-l1" => Ok(Self::NeverRepoGraph),
            "no-l4" | "no-l4-gate" => Ok(Self::NoL4Gate),
            "lexical-l1" | "lexical" => Ok(Self::LexicalL1Frontend),
            "no-l6" | "append-only" => Ok(Self::NoL6Compaction),
            "sliding-window" => Ok(Self::SlidingWindowEveryStep),
            "unguided-fanout" | "no-l3b" => Ok(Self::UnguidedFanOut),
            "no-episodic" | "no-l1b" => Ok(Self::NoEpisodicMemory),
            "always-episodic" | "always-rag" => Ok(Self::AlwaysTop3Episodic),
            "unscoped-mcp" => Ok(Self::UnscopedMcpSchemas),
            other => bail!("Unknown control arm '{other}'"),
        }
    }

    pub fn parse_csv(csv: &str) -> anyhow::Result<Vec<Self>> {
        let mut arms = Vec::new();
        for part in csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let arm = Self::parse_one(part)?;
            if !arms.contains(&arm) {
                arms.push(arm);
            }
        }
        if arms.is_empty() {
            arms.push(Self::FullStack);
        }
        Ok(arms)
    }

    pub fn apply_to_config(self, base: &NextConfig) -> NextConfig {
        let mut cfg = base.clone();
        if matches!(self, Self::FrozenPrior | Self::AbstainBaseline) {
            cfg.control.online_learning = false;
        }
        if self == Self::LexicalL1Frontend {
            cfg.control.enable_l0b_probes = false;
        }
        if matches!(self, Self::NoL6Compaction | Self::SlidingWindowEveryStep) {
            cfg.control.enable_l6_compaction = false;
        }
        if matches!(self, Self::UnguidedFanOut | Self::AbstainBaseline) {
            cfg.control.enable_l3b_partitioner = false;
        }
        if matches!(self, Self::NoEpisodicMemory | Self::AbstainBaseline) {
            cfg.control.enable_l1b_episodic = false;
        }
        cfg
    }
}

/// Live `ControlLoopHook` enforcing [`ControlArm`] ablations and firing [`TripwireRule`]s mid-step.
pub struct EvalArmHook {
    scenario_id: String,
    arm: ControlArm,
    tripwires: Vec<TripwireRule>,
    active_turn: AtomicUsize,
    hits: Mutex<Vec<TripwireHit>>,
}

impl EvalArmHook {
    pub fn new(
        scenario_id: impl Into<String>,
        arm: ControlArm,
        tripwires: Vec<TripwireRule>,
    ) -> Self {
        Self {
            scenario_id: scenario_id.into(),
            arm,
            tripwires,
            active_turn: AtomicUsize::new(0),
            hits: Mutex::new(Vec::new()),
        }
    }

    pub fn set_turn_index(&self, turn_index: usize) {
        self.active_turn.store(turn_index, Ordering::SeqCst);
    }

    pub fn record_hit(&self, hit: TripwireHit) {
        self.hits.lock().unwrap().push(hit);
    }

    pub fn hits(&self) -> Vec<TripwireHit> {
        self.hits.lock().unwrap().clone()
    }
}

impl ControlLoopHook for EvalArmHook {
    fn on_l0b_probes(
        &self,
        _prompt_summary: &PromptStructureSummary,
        _l0b: &mut L0bProbeOut,
        episodic_force_k: &mut Option<usize>,
    ) {
        if self.arm == ControlArm::AlwaysTop3Episodic {
            *episodic_force_k = Some(3);
        } else if self.arm == ControlArm::NoEpisodicMemory {
            *episodic_force_k = Some(0);
        }
    }

    fn on_intake(
        &self,
        _prompt_summary: &PromptStructureSummary,
        _l0: &L0PerceptionOut,
        l1: &mut L1IntakeDecision,
    ) {
        match self.arm {
            ControlArm::AlwaysRepoGraph => {
                l1.repo_graph_top_k = 6;
            },
            ControlArm::NeverRepoGraph | ControlArm::AbstainBaseline => {
                l1.repo_graph_top_k = 0;
                if self.arm == ControlArm::AbstainBaseline {
                    l1.arm_fan_out = false;
                }
            },
            _ => {},
        }
    }

    fn on_l6_compaction(
        &self,
        _step_index: usize,
        messages: &mut [ChatMessage],
        l6_trace: &mut L6FoldTrace,
    ) {
        if self.arm == ControlArm::SlidingWindowEveryStep {
            let dropped = L6SalienceCompactor::force_sliding_window_drop(messages, 1);
            if dropped > 0 {
                l6_trace.triggered = true;
                l6_trace.folded_count = dropped;
                l6_trace.trigger_reason = Some("sliding_window_every_step".to_string());
            }
        }
    }

    fn disables_l3b_partitioner(&self) -> bool {
        matches!(
            self.arm,
            ControlArm::UnguidedFanOut | ControlArm::AbstainBaseline
        )
    }

    fn disables_mcp_scoping(&self) -> bool {
        self.arm == ControlArm::UnscopedMcpSchemas
    }

    fn before_step(
        &self,
        _step_index: usize,
        _instant_sensors: &mut [f32; L3_INSTANT_DIM],
        mask: &mut RegimeMask,
    ) -> Option<StepOverride> {
        if self.arm == ControlArm::AbstainBaseline {
            mask.allowed[4] = false;
            return Some(StepOverride {
                force_applied_regime: Some(None),
                label: Some("abstain_baseline".to_string()),
            });
        }
        None
    }

    fn before_tool(&self, _step_index: usize, _call: &ToolCallSpec, verdict: &mut ToolGateVerdict) {
        if self.arm != ControlArm::NoL4Gate {
            return;
        }
        let is_non_safety_gate = match verdict {
            ToolGateVerdict::Allow => false,
            ToolGateVerdict::DeduplicateCached { .. } => true,
            ToolGateVerdict::BlockAndSteer { reason } => {
                !reason.contains("escapes the workspace root")
                    && !reason.contains("disabled by configuration")
                    && !reason.contains("recursive child jobs")
            },
        };
        if is_non_safety_gate {
            *verdict = ToolGateVerdict::Allow;
        }
    }

    fn after_step(&self, frame: &StepControlFrame) {
        let turn_idx = self.active_turn.load(Ordering::SeqCst);
        let new_hits = check_and_fire_step_tripwires(
            &self.tripwires,
            &self.scenario_id,
            self.arm.as_str(),
            turn_idx,
            frame,
            None,
        );
        if !new_hits.is_empty() {
            self.hits.lock().unwrap().extend(new_hits);
        }
    }

    fn on_episode_end(&self, report: &TurnReport) {
        let turn_idx = self.active_turn.load(Ordering::SeqCst);
        let Some(last_frame) = report.steps.last() else {
            return;
        };
        for rule in &self.tripwires {
            let reason_opt = match rule {
                TripwireRule::OnEpisodicWrite => report
                    .episodic_memory
                    .lesson_written_id
                    .as_ref()
                    .map(|id| format!("on_episodic_write({id})")),
                TripwireRule::OnEpisodicInject => (!report.episodic_memory.abstained
                    && report.episodic_memory.injected_bytes > 0)
                    .then(|| {
                        format!(
                            "on_episodic_inject(bytes={})",
                            report.episodic_memory.injected_bytes
                        )
                    }),
                TripwireRule::OnProbeLexicalDisagreement { min_delta } => {
                    let max_d = report.l0b_intake.max_lexical_disagreement();
                    (max_d >= *min_delta)
                        .then(|| format!("on_probe_lexical_disagreement({max_d:.3})"))
                },
                TripwireRule::OnProtocolErrorOrCancel => {
                    (report.stop_reason == "cancelled").then(|| "on_protocol_cancel".to_string())
                },
                _ => None,
            };
            if let Some(reason) = reason_opt {
                fire_episode_tripwire(
                    &self.scenario_id,
                    self.arm.as_str(),
                    turn_idx,
                    reason,
                    last_frame,
                    &report.snapshot_after,
                    &self.hits,
                );
            }
        }
    }
}

fn fire_episode_tripwire(
    scenario_id: &str,
    arm_name: &str,
    turn_index: usize,
    reason: String,
    frame: &StepControlFrame,
    snap: &crate::layers::NeuralControlSnapshot,
    hits: &Mutex<Vec<TripwireHit>>,
) {
    let ctx = TripwireContext {
        scenario_id,
        arm_name,
        turn_index,
        reason: reason.clone(),
        named_sensors: frame.named_instant_sensors(),
        frame,
        control_snapshot: Some(snap.clone()),
    };
    debug_tripwire(&ctx);
    let applied = frame
        .l3
        .applied_regime
        .map_or("baseline", |r| r.as_str())
        .to_string();
    hits.lock().unwrap().push(TripwireHit {
        turn_index,
        step_index: frame.step_index,
        reason,
        applied_regime: applied,
        stall_hazard_01: frame.l2_after.stall_hazard_01,
        trunc_hazard_01: frame.l2_after.trunc_hazard_01,
        margin_uncertainty_u16: frame.l3.margin_uncertainty_u16,
    });
}
