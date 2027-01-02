//! First-class `lldb-mcp` debug tripwires across `L0`..`L6` and `P1`..`P3`.

use crate::layers::{NeuralControlSnapshot, StepRegime, ToolGateVerdict};
use crate::policy_mcp::PolicyVerdict;
use crate::runtime::StepControlFrame;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "rule", rename_all = "snake_case")]
pub enum TripwireRule {
    OnInvariantViolation,
    OnStep {
        turn_index: usize,
        step_index: usize,
    },
    OnRegime {
        regime: StepRegime,
    },
    OnAbstention,
    OnStallHazardAbove {
        threshold: f32,
    },
    OnTruncHazardAbove {
        threshold: f32,
    },
    OnL4Intervention,
    OnL6Fold,
    OnFalseEvictionReread,
    OnPartitionVeto,
    OnWorkerDigestConflict,
    OnEpisodicWrite,
    OnEpisodicInject,
    OnProbeLexicalDisagreement {
        min_delta: f32,
    },
    OnPolicyDeny,
    OnStreamSpinAbort,
    OnProtocolErrorOrCancel,
}

impl TripwireRule {
    pub fn matches_step(&self, turn_index: usize, frame: &StepControlFrame) -> Option<String> {
        match self {
            Self::OnStep {
                turn_index: t,
                step_index: s,
            } => (*t == turn_index && *s == frame.step_index)
                .then(|| format!("on_step(turn={t}, step={s})")),
            Self::OnRegime { regime } => (frame.l3.applied_regime == Some(*regime))
                .then(|| format!("on_regime({})", regime.as_str())),
            Self::OnAbstention => frame.l3.abstained.then(|| {
                format!(
                    "on_abstention(u16={}, t_u8={})",
                    frame.l3.margin_uncertainty_u16, frame.l3.temporal_uncertainty_u8
                )
            }),
            Self::OnStallHazardAbove { threshold } => {
                let h = frame
                    .l2_before
                    .stall_hazard_01
                    .max(frame.l2_after.stall_hazard_01);
                (h >= *threshold).then(|| format!("stall_hazard({h:.3} >= {threshold:.3})"))
            },
            Self::OnTruncHazardAbove { threshold } => {
                let h = frame
                    .l2_before
                    .trunc_hazard_01
                    .max(frame.l2_after.trunc_hazard_01);
                (h >= *threshold).then(|| format!("trunc_hazard({h:.3} >= {threshold:.3})"))
            },
            Self::OnL4Intervention => frame
                .l4_traces
                .iter()
                .any(|t| !matches!(t.verdict, ToolGateVerdict::Allow))
                .then(|| "on_l4_intervention".to_string()),
            Self::OnL6Fold => frame.l6_fold.triggered.then(|| {
                format!(
                    "on_l6_fold(epoch={}, reclaimed={})",
                    frame.l6_fold.fold_epoch, frame.l6_fold.bytes_reclaimed
                )
            }),
            Self::OnFalseEvictionReread => (frame.l6_fold.false_eviction_rereads > 0).then(|| {
                format!(
                    "on_false_eviction_reread(count={})",
                    frame.l6_fold.false_eviction_rereads
                )
            }),
            Self::OnPartitionVeto => frame
                .l3b_partition
                .vetoed_fanout
                .then(|| "on_partition_veto".to_string()),
            Self::OnWorkerDigestConflict => (frame.l3b_partition.digest_conflicts > 0).then(|| {
                format!(
                    "on_worker_digest_conflict(count={})",
                    frame.l3b_partition.digest_conflicts
                )
            }),
            Self::OnPolicyDeny => frame
                .policy_verdicts
                .iter()
                .any(|p| !matches!(p, PolicyVerdict::Allow))
                .then(|| "on_policy_deny".to_string()),
            Self::OnStreamSpinAbort => frame.stream_health.spin_aborted.then(|| {
                format!(
                    "on_stream_spin_abort(saved={})",
                    frame.stream_health.early_abort_saved_tokens
                )
            }),
            Self::OnInvariantViolation
            | Self::OnEpisodicWrite
            | Self::OnEpisodicInject
            | Self::OnProbeLexicalDisagreement { .. }
            | Self::OnProtocolErrorOrCancel => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TripwireHit {
    pub turn_index: usize,
    pub step_index: usize,
    pub reason: String,
    pub applied_regime: String,
    pub stall_hazard_01: f32,
    pub trunc_hazard_01: f32,
    pub margin_uncertainty_u16: u16,
}

/// Complete single-frame inspection bundle passed into [`debug_tripwire`] for `lldb-mcp`.
#[derive(Debug)]
pub struct TripwireContext<'a> {
    pub scenario_id: &'a str,
    pub arm_name: &'a str,
    pub turn_index: usize,
    pub reason: String,
    pub named_sensors: BTreeMap<&'static str, f32>,
    pub frame: &'a StepControlFrame,
    pub control_snapshot: Option<NeuralControlSnapshot>,
}

/// Dedicated non-inlined debugger trap for `lldb-mcp`.
#[inline(never)]
pub fn debug_tripwire(ctx: &TripwireContext<'_>) {
    std::hint::black_box(ctx);
}

pub fn check_and_fire_step_tripwires(
    rules: &[TripwireRule],
    scenario_id: &str,
    arm_name: &str,
    turn_index: usize,
    frame: &StepControlFrame,
    snapshot: Option<&NeuralControlSnapshot>,
) -> Vec<TripwireHit> {
    let mut hits = Vec::new();
    for rule in rules {
        let Some(reason) = rule.matches_step(turn_index, frame) else {
            continue;
        };
        let ctx = TripwireContext {
            scenario_id,
            arm_name,
            turn_index,
            reason: reason.clone(),
            named_sensors: frame.named_instant_sensors(),
            frame,
            control_snapshot: snapshot.cloned(),
        };
        debug_tripwire(&ctx);
        let applied_regime = frame
            .l3
            .applied_regime
            .map_or("baseline", |r| r.as_str())
            .to_string();
        hits.push(TripwireHit {
            turn_index,
            step_index: frame.step_index,
            reason,
            applied_regime,
            stall_hazard_01: frame
                .l2_before
                .stall_hazard_01
                .max(frame.l2_after.stall_hazard_01),
            trunc_hazard_01: frame
                .l2_before
                .trunc_hazard_01
                .max(frame.l2_after.trunc_hazard_01),
            margin_uncertainty_u16: frame.l3.margin_uncertainty_u16,
        });
    }
    hits
}
