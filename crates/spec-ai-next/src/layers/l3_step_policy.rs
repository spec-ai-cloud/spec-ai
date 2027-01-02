//! Layer 3 (`L3`): `int8` Per-Step Regime, Model-Tier, Parameter & Fan-Out Policy.
//!
//! Two-stage `tinymind::int8` policy architecture:
//! 1. **Nonlinear `int8` Representation Trunk (`QDensePerChannel<28, 16>` fused ReLU):**
//!    Combines `20d` instantaneous step/budget `int8` sensors with `8d` `L2` `int8` recurrent
//!    `QLstmCell` state `latent_h_i8` into a `16d` `int8` hidden representation (`0..=127`).
//! 2. **Fast Counterfactual `int8` Online Head + Dual Uncertainty Gates:**
//!    - `QDensePerChannel<16, 5>` + TFLite fixed-point `QSoftmax`, adapted in-session via
//!      [`tinymind::int8::train`] (`QDensePerChannel::update_weights` with `channels: Some(&allowed)`
//!      so masked infeasible arms retain bit-identical `int8` weights!) + elastic L2 prior anchor.
//!    - `QAbstentionGate` (`margin_uncertainty::<i16>`) for single-step conformal logit margin.
//!    - `QTemporalUncertainty<5, 16, i8>` reading `probs_i8: [i8; 5]` and `hidden_i8: [i8; 16]`
//!      directly with zero float round-trip.

use super::l2_trajectory::{L2_STATE_DIM, L2TrajectoryOut};
use super::q_ops::{
    QDenseLayer, QDenseSnapshot, prob_i8_to_q15, quantize_nonneg_vec, quantize_sym_vec,
};
use crate::config::{BudgetLimits, ModelTierRoutes, NeuralControlConfig, ReasoningEffort};
use serde::{Deserialize, Serialize};
use tinymind::int8::calibration::{build_requantizer, quantize};
use tinymind::int8::uncertainty::{
    QAbstentionGate, QStreamingQuantile, QTemporalScores, QTemporalUncertainty, margin_uncertainty,
};

pub const L3_INSTANT_DIM: usize = 20;
pub const L3_IN_DIM: usize = L3_INSTANT_DIM + L2_STATE_DIM; // 28
pub const L3_HID_DIM: usize = 16;
pub const L3_ARMS: usize = 5;

const L3_INPUT_SCALE: f32 = 2.0 / 127.0;
const L3_HIDDEN_SCALE: f32 = 4.0 / 127.0;
const L3_LOGIT_SCALE: f32 = 8.0 / 127.0;
/// Exact `1 / 40` symmetric weight scale: every weight in `PRIOR_HEAD_WEIGHTS` is an exact
/// integer multiple of `0.025`, giving literally `0.0` quantization error on all `80` `i8` head weights!
pub const L3_HEAD_WEIGHT_SCALE: f32 = 0.025;

/// Instantaneous sensor indices (`0..20`); slots `20..28` carry `L2`'s `latent_h`.
pub mod s {
    pub const BIAS_UNIT: usize = 0;
    pub const L0_NOVELTY: usize = 1;
    pub const L1_DEEP_HINT: usize = 2;
    pub const L1_FANOUT_ARMED: usize = 3;
    pub const PROMPT_SCOPE_NORM: usize = 4;
    pub const STEP_INDEX_NORM: usize = 5;
    pub const IS_FIRST_STEP: usize = 6;
    pub const CONTEXT_UTILIZATION: usize = 7;
    pub const BUDGET_REMAINING: usize = 8;
    pub const FILES_READ_NORM: usize = 9;
    pub const FILES_MUTATED_NORM: usize = 10;
    pub const PREV_WAS_READ_SEARCH: usize = 11;
    pub const PREV_WAS_MUTATION: usize = 12;
    pub const PREV_WAS_VERIFY: usize = 13;
    pub const ACUTE_VERIFY_OR_TOOL_FAIL: usize = 14;
    pub const PREV_PARSE_FAILED: usize = 15;
    pub const PREV_CAP_RATIO: usize = 16;
    pub const PREV_REASONING_RATIO: usize = 17;
    pub const PREV_TRUNCATED_EMPTY: usize = 18;
    pub const FAN_OUT_VIABLE: usize = 19;
    pub const LSTM_STALL_HAZARD: usize = 20;
    pub const LSTM_TRUNC_HAZARD: usize = 21;
    pub const LSTM_SCOUT_MOMENTUM: usize = 22;
    pub const LSTM_EDIT_MOMENTUM: usize = 23;
    pub const LSTM_CONVERGENCE: usize = 24;
    pub const LSTM_FRICTION: usize = 25;
    pub const LSTM_BREADTH: usize = 26;
    pub const LSTM_RECOVERY: usize = 27;
}

/// The 5 execution regimes controlled by `L3StepPolicy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(usize)]
pub enum StepRegime {
    Scout = 0,
    PreciseEdit = 1,
    DeepDiagnose = 2,
    CompactRecover = 3,
    FanOutDecompose = 4,
}

impl StepRegime {
    pub const ALL: [Self; L3_ARMS] = [
        Self::Scout,
        Self::PreciseEdit,
        Self::DeepDiagnose,
        Self::CompactRecover,
        Self::FanOutDecompose,
    ];

    pub const fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::Scout,
            1 => Self::PreciseEdit,
            2 => Self::DeepDiagnose,
            3 => Self::CompactRecover,
            _ => Self::FanOutDecompose,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scout => "scout",
            Self::PreciseEdit => "precise_edit",
            Self::DeepDiagnose => "deep_diagnose",
            Self::CompactRecover => "compact_recover",
            Self::FanOutDecompose => "fan_out_decompose",
        }
    }
}

/// Symbolic feasibility mask computed prior to masked `QSoftmax` and conformal gating.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegimeMask {
    pub allowed: [bool; L3_ARMS],
    pub previous_regime: Option<StepRegime>,
    pub healthy_streak: bool,
}

impl Default for RegimeMask {
    fn default() -> Self {
        Self {
            allowed: [true, true, true, false, false],
            previous_regime: None,
            healthy_streak: false,
        }
    }
}

/// Concrete LLM & tool parameters projected from `L3`'s decision for the upcoming call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepDispatchPlan {
    pub model: String,
    pub effort: ReasoningEffort,
    pub temperature: f32,
    pub max_output_tokens: u32,
    pub inject_fan_out_directive: bool,
    pub inject_chunked_directive: bool,
    pub highlight_jobs_tool: bool,
}

/// Full telemetry emitted by one `L3StepPolicy::evaluate` pass.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct L3PolicyOut {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cortex: Option<spec_ai_neocortex::Prediction>,
    pub hidden_i8: [i8; L3_HID_DIM],
    pub logits_i8: [i8; L3_ARMS],
    pub probs_i8: [i8; L3_ARMS],
    #[serde(default)]
    pub critic_logit_offsets_i8: [i8; L3_ARMS],
    pub hidden_16: [f32; L3_HID_DIM],
    pub raw_logits: [f32; L3_ARMS],
    pub masked_probs: [f32; L3_ARMS],
    pub predicted_regime: StepRegime,
    pub applied_regime: Option<StepRegime>,
    pub margin_uncertainty_u16: u16,
    #[serde(default)]
    pub effective_conformal_threshold_u16: u16,
    pub temporal_uncertainty_u8: u8,
    pub temporal_scores: TemporalScoresSummary,
    pub abstained: bool,
    pub abstention_rate_q16: u32,
    pub dispatch: StepDispatchPlan,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TemporalScoresSummary {
    pub disagreement_q16: u32,
    pub drift_q16: u32,
    pub flips_q16: u32,
    pub confidence_q16: u32,
}

impl From<QTemporalScores> for TemporalScoresSummary {
    fn from(v: QTemporalScores) -> Self {
        Self {
            disagreement_q16: v.disagreement,
            drift_q16: v.drift,
            flips_q16: v.flips,
            confidence_q16: v.confidence,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct L3Snapshot {
    pub trunk_l0: QDenseSnapshot,
    pub head_weights: Vec<Vec<i8>>,
    pub head_biases: Vec<i32>,
    pub head_weight_scales: Vec<f32>,
    pub abstention_rate_q16: u32,
    #[serde(default)]
    pub streaming_quantile_u16: u32,
    pub updates: u64,
}

/// Calibrated `int8` prior weights over the 16d ReLU trunk representation (`scale = 0.025 = 1/40`,
/// `zero_point = 0`, exact lossless quantization of float priors `w = 0.025 * w_q`).
pub const PRIOR_HEAD_WEIGHTS: [[i8; L3_HID_DIM]; L3_ARMS] = [
    // Arm 0: Scout
    [
        58, 54, -28, -8, -64, -52, -34, -72, -24, -40, -56, 14, 8, -8, 0, 0,
    ],
    // Arm 1: PreciseEdit
    [
        -6, 10, 62, 46, -34, -28, -6, -60, -14, 72, -32, 8, 6, 10, 0, 0,
    ],
    // Arm 2: DeepDiagnose
    [
        -30, -18, -6, -38, 90, 66, 54, -44, 8, -36, -26, -20, 14, 4, 0, 0,
    ],
    // Arm 3: CompactRecover
    [-36, -12, -8, 0, 4, 8, -8, 118, 70, 10, -16, 12, 0, 8, 0, 0],
    // Arm 4: FanOutDecompose
    [
        -24, -8, -10, -8, -12, 18, 14, 8, 26, -8, 114, -16, 8, 6, 0, 0,
    ],
];

pub const PRIOR_HEAD_BIASES_F32: [f32; L3_ARMS] = [0.55, 0.50, -0.35, -0.75, -0.45];

pub struct L3StepPolicy {
    trunk_l0: QDenseLayer<L3_IN_DIM, L3_HID_DIM>,
    head: QDenseLayer<L3_HID_DIM, L3_ARMS>,
    prior_head_biases_i32: [i32; L3_ARMS],
    conformal_gate: QAbstentionGate,
    streaming_quantile: QStreamingQuantile,
    temporal_gate: QTemporalUncertainty<L3_ARMS, L3_HID_DIM, i8>,
    updates: u64,
}

impl Clone for L3StepPolicy {
    fn clone(&self) -> Self {
        let mut cfg = NeuralControlConfig::default();
        let mut out = Self::new(&cfg);
        let snap = self.snapshot();
        cfg.conformal_threshold_u16 = 60_500;
        out.restore(&snap, &cfg);
        out
    }
}

impl L3StepPolicy {
    pub fn new(config: &NeuralControlConfig) -> Self {
        let mut w0 = [[0.0f32; L3_HID_DIM]; L3_IN_DIM];
        let mut b0 = [0.0f32; L3_HID_DIM];

        // H0: Cold/early narrow scout unit (suppressed if 20b just failed tool-schema validation!)
        w0[s::IS_FIRST_STEP][0] = 1.15;
        w0[s::FILES_MUTATED_NORM][0] = -1.30;
        w0[s::PROMPT_SCOPE_NORM][0] = -0.80;
        w0[s::L1_DEEP_HINT][0] = -1.10;
        w0[s::FAN_OUT_VIABLE][0] = -1.50;
        w0[s::PREV_PARSE_FAILED][0] = -2.00;
        b0[0] = 0.45;

        // H1: Active read/search streak
        w0[s::PREV_WAS_READ_SEARCH][1] = 1.25;
        w0[s::LSTM_SCOUT_MOMENTUM][1] = 0.85;
        w0[s::ACUTE_VERIFY_OR_TOOL_FAIL][1] = -1.40;
        w0[s::FILES_MUTATED_NORM][1] = -0.60;
        b0[1] = 0.05;

        // H2: Active mutation / routine verify workhorse
        w0[s::PREV_WAS_MUTATION][2] = 1.25;
        w0[s::PREV_WAS_VERIFY][2] = 0.90;
        w0[s::FILES_READ_NORM][2] = 0.70;
        w0[s::FILES_MUTATED_NORM][2] = 0.85;
        w0[s::LSTM_EDIT_MOMENTUM][2] = 0.75;
        w0[s::ACUTE_VERIFY_OR_TOOL_FAIL][2] = -0.85;
        b0[2] = 0.15;

        // H3: Positive verification convergence
        w0[s::LSTM_CONVERGENCE][3] = 1.40;
        w0[s::PREV_WAS_VERIFY][3] = 0.65;
        w0[s::ACUTE_VERIFY_OR_TOOL_FAIL][3] = -1.20;

        // H4: Acute post-edit failure + LSTM stall hazard (1-step DeepDiagnose pulse!)
        w0[s::ACUTE_VERIFY_OR_TOOL_FAIL][4] = 1.75;
        w0[s::LSTM_STALL_HAZARD][4] = 1.10;
        w0[s::LSTM_CONVERGENCE][4] = -0.95;
        b0[4] = -0.25;

        // H5: Semantic loop / L4 gate friction
        w0[s::LSTM_FRICTION][5] = 1.55;
        b0[5] = -0.20;

        // H6: High novelty + L1 deep architectural hint
        w0[s::L1_DEEP_HINT][6] = 1.35;
        w0[s::L0_NOVELTY][6] = 0.85;
        w0[s::IS_FIRST_STEP][6] = 0.35;
        b0[6] = -0.55;

        // H7: Empty truncation + LSTM truncation hazard
        w0[s::PREV_TRUNCATED_EMPTY][7] = 1.95;
        w0[s::LSTM_TRUNC_HAZARD][7] = 0.95;
        b0[7] = -0.20;

        // H8: Output cap near-saturation / reasoning bloat
        w0[s::PREV_CAP_RATIO][8] = 1.25;
        w0[s::PREV_REASONING_RATIO][8] = 1.20;
        b0[8] = -1.05;

        // H9: Tool JSON parse failure repair
        w0[s::PREV_PARSE_FAILED][9] = 1.80;

        // H10: Multi-file parallel fan-out substrate
        w0[s::FAN_OUT_VIABLE][10] = 1.75;
        w0[s::L1_FANOUT_ARMED][10] = 0.70;
        w0[s::PROMPT_SCOPE_NORM][10] = 0.85;
        w0[s::LSTM_BREADTH][10] = 0.75;
        b0[10] = -0.60;

        // H11: Tight remaining budget conservation
        w0[s::BUDGET_REMAINING][11] = -1.30;
        b0[11] = 0.55;

        // H12..15: Cross-terms (context pressure x breadth, recovery x edit, etc.)
        w0[s::CONTEXT_UTILIZATION][12] = 1.10;
        w0[s::PROMPT_SCOPE_NORM][12] = 0.80;
        b0[12] = -0.60;

        w0[s::LSTM_RECOVERY][13] = 1.20;
        w0[s::FILES_READ_NORM][13] = 0.60;
        b0[13] = -0.30;

        let trunk_l0 = QDenseLayer::from_col_major_priors(
            &w0,
            &b0,
            L3_INPUT_SCALE,
            0,
            L3_HIDDEN_SCALE,
            0,
            true, // fused ReLU -> hidden_i8 in [0, 127], zero_point = 0
        );

        let head_f32: [[f32; L3_HID_DIM]; L3_ARMS] = core::array::from_fn(|k| {
            core::array::from_fn(|i| f32::from(PRIOR_HEAD_WEIGHTS[k][i]) * L3_HEAD_WEIGHT_SCALE)
        });
        let mut head = QDenseLayer::from_row_major_priors(
            &head_f32,
            &PRIOR_HEAD_BIASES_F32,
            L3_HIDDEN_SCALE,
            0,
            L3_LOGIT_SCALE,
            0,
            false,
        );
        // Pin exact uniform 0.025 channel weight scale so head.weights == PRIOR_HEAD_WEIGHTS bit-for-bit!
        let acc_scale = f64::from(L3_HIDDEN_SCALE) * f64::from(L3_HEAD_WEIGHT_SCALE);
        let prior_head_biases_i32: [i32; L3_ARMS] = core::array::from_fn(|k| {
            (f64::from(PRIOR_HEAD_BIASES_F32[k]) / acc_scale).round() as i32
        });
        let uniform_rq = build_requantizer(
            L3_HIDDEN_SCALE,
            L3_HEAD_WEIGHT_SCALE,
            L3_LOGIT_SCALE,
            0,
            -128,
            127,
        );
        let exact_snap = QDenseSnapshot {
            weights: PRIOR_HEAD_WEIGHTS.iter().map(|r| r.to_vec()).collect(),
            biases: prior_head_biases_i32.to_vec(),
            weight_scales: vec![L3_HEAD_WEIGHT_SCALE; L3_ARMS],
        };
        head.restore(&exact_snap);
        debug_assert_eq!(head.requantizers[0], uniform_rq);

        let seed_thresh = config.conformal_threshold_u16.clamp(1, 65_535);
        let mut conformal_gate = QAbstentionGate::new();
        let _ = conformal_gate.init(seed_thresh, 6, 6_554);
        let mut streaming_quantile = QStreamingQuantile::new();
        let _ = streaming_quantile.init(seed_thresh, 6_554, 16_384, 65_535);
        // Probability grid [-128, 127] with zero_point = -128; hidden features on [0, 127] with zero_point = 0.
        let temporal_gate = QTemporalUncertainty::<L3_ARMS, L3_HID_DIM, i8>::new(-128, 0);

        Self {
            trunk_l0,
            head,
            prior_head_biases_i32,
            conformal_gate,
            streaming_quantile,
            temporal_gate,
            updates: 0,
        }
    }

    pub fn reset_turn_temporal(&mut self) {
        self.temporal_gate.reset();
    }

    pub fn updates(&self) -> u64 {
        self.updates
    }

    /// Assemble the 28d `L3` input vector from 20d instantaneous sensors + 8d `L2` LSTM state.
    pub fn stitch_inputs(
        instant: &[f32; L3_INSTANT_DIM],
        l2: &L2TrajectoryOut,
    ) -> [f32; L3_IN_DIM] {
        let mut out = [0.0f32; L3_IN_DIM];
        for i in 0..L3_INSTANT_DIM {
            out[i] = if instant[i].is_finite() {
                instant[i].clamp(-2.0, 2.0)
            } else {
                0.0
            };
        }
        for j in 0..L2_STATE_DIM {
            out[L3_INSTANT_DIM + j] = if l2.latent_h[j].is_finite() {
                l2.latent_h[j].clamp(-1.0, 1.0)
            } else {
                0.0
            };
        }
        out
    }

    /// Run `L3` without external `L5` critic offsets (`critic_offsets_i8 = [0; 5]`, `l2_surprise_q16 = 0`).
    pub fn evaluate(
        &mut self,
        inputs_28: &[f32; L3_IN_DIM],
        mask: RegimeMask,
        routes: &ModelTierRoutes,
        budgets: &BudgetLimits,
        control_cfg: &NeuralControlConfig,
        has_supervisor_fanout: bool,
    ) -> L3PolicyOut {
        self.evaluate_with_critic(
            inputs_28,
            mask,
            routes,
            budgets,
            control_cfg,
            has_supervisor_fanout,
            [0; L3_ARMS],
            0,
        )
    }

    /// Closed-loop Actor-Critic + `WQLCP` surprise-modulated conformal evaluation:
    /// - Adds `L5`'s `int8` Bellman advantage prior (`critic_offsets_i8`) directly to `logits_i8`.
    /// - Updates `QStreamingQuantile` and modulates the effective conformal threshold by `l2_surprise_q16`.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_with_critic(
        &mut self,
        inputs_28: &[f32; L3_IN_DIM],
        mask: RegimeMask,
        routes: &ModelTierRoutes,
        budgets: &BudgetLimits,
        control_cfg: &NeuralControlConfig,
        has_supervisor_fanout: bool,
        critic_offsets_i8: [i8; L3_ARMS],
        l2_surprise_q16: u32,
    ) -> L3PolicyOut {
        self.evaluate_with_cortex(
            inputs_28,
            mask,
            routes,
            budgets,
            control_cfg,
            has_supervisor_fanout,
            critic_offsets_i8,
            l2_surprise_q16,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn evaluate_with_cortex(
        &mut self,
        inputs_28: &[f32; L3_IN_DIM],
        mask: RegimeMask,
        routes: &ModelTierRoutes,
        budgets: &BudgetLimits,
        control_cfg: &NeuralControlConfig,
        has_supervisor_fanout: bool,
        critic_offsets_i8: [i8; L3_ARMS],
        l2_surprise_q16: u32,
        mut cortex: Option<spec_ai_neocortex::Prediction>,
    ) -> L3PolicyOut {
        let inputs_i8 = quantize_sym_vec(inputs_28, L3_INPUT_SCALE);
        let hidden_i8 = self.trunk_l0.forward_i8(&inputs_i8);
        let mut logits_i8 = self.head.forward_i8(&hidden_i8);

        // Apply closed-loop L5 Bellman advantage offsets directly in int8!
        for k in 0..L3_ARMS {
            if mask.allowed[k] {
                logits_i8[k] = logits_i8[k].saturating_add(critic_offsets_i8[k]);
            }
        }

        if mask.healthy_streak
            && let Some(prev) = mask.previous_regime
            && mask.allowed[prev as usize]
        {
            let bonus_i8 = quantize(
                control_cfg.hysteresis_logit_bonus,
                L3_LOGIT_SCALE,
                0,
                -127,
                127,
            );
            logits_i8[prev as usize] = logits_i8[prev as usize].saturating_add(bonus_i8);
        }

        // Record the actual change after masks and quantized saturation.
        if let Some(prediction) = &mut cortex {
            let arm = StepRegime::DeepDiagnose as usize;
            let before = logits_i8[arm];
            if mask.allowed[arm] {
                logits_i8[arm] = before.saturating_add(prediction.offset);
            }
            prediction.offset = logits_i8[arm] - before;
        }

        let effective_allowed = if mask.allowed.iter().any(|&a| a) {
            mask.allowed
        } else {
            [false, true, false, false, false]
        };

        let (probs_i8, masked_probs) = self
            .head
            .masked_softmax_probs(&logits_i8, &effective_allowed);
        let hidden_16 = self.trunk_l0.dequantize_output(&hidden_i8);
        let raw_logits = self.head.dequantize_output(&logits_i8);

        // 1. Single-frame conformal margin uncertainty + WQLCP surprise-weighted streaming quantile.
        let q16_probs: [i16; L3_ARMS] = core::array::from_fn(|k| {
            if !effective_allowed[k] {
                -32_767
            } else {
                prob_i8_to_q15(probs_i8[k])
            }
        });
        let (margin_uncertainty_u16, best_idx) = margin_uncertainty::<i16>(&q16_probs);
        let predicted_regime = StepRegime::from_index(best_idx);

        // WQLCP (arXiv:2505.19587v1): blend static conformal ceiling with online QStreamingQuantile
        // and tighten when L2 world-model prediction surprise spikes (> 0.55 -> > 36044 Q16).
        let base_cfg_thresh = control_cfg.conformal_threshold_u16.clamp(1, 65_535);
        let streamed_thresh = self.streaming_quantile.threshold().clamp(1, 65_535);
        let blended = ((3 * base_cfg_thresh + streamed_thresh) / 4).min(base_cfg_thresh);
        let surprise_tighten = if l2_surprise_q16 > 36_044 {
            (l2_surprise_q16 - 36_044) >> 3
        } else {
            0
        };
        let effective_thresh = blended.saturating_sub(surprise_tighten).clamp(1, 65_535);
        let _ = self
            .conformal_gate
            .init(effective_thresh, 6, self.conformal_gate.rate_q16());
        let margin_abstain = self
            .conformal_gate
            .abstain(u32::from(margin_uncertainty_u16));
        self.streaming_quantile
            .update(u32::from(margin_uncertainty_u16));

        // 2. 4-frame TCUQ temporal uncertainty consuming native `probs_i8` & `hidden_i8` directly!
        let (t_scores, _) = self.temporal_gate.observe(
            &probs_i8,
            Some(&hidden_i8),
            Some(u32::from(margin_uncertainty_u16)),
        );
        let temporal_uncertainty_u8 = self.temporal_gate.score(&t_scores);
        let temporal_abstain = temporal_uncertainty_u8 > control_cfg.temporal_threshold_u8;

        // Critical reactive regimes (`CompactRecover` after truncation, or `DeepDiagnose` on acute post-edit fail)
        // never abstain back to baseline parameters that just failed.
        let critical_recovery = (predicted_regime == StepRegime::CompactRecover
            && inputs_28[s::PREV_TRUNCATED_EMPTY] > 0.5)
            || (predicted_regime == StepRegime::DeepDiagnose
                && inputs_28[s::ACUTE_VERIFY_OR_TOOL_FAIL] > 0.5);
        let abstained = !critical_recovery && (margin_abstain || temporal_abstain);
        let applied_regime = (!abstained).then_some(predicted_regime);

        let dispatch = project_dispatch_plan(
            applied_regime,
            inputs_28,
            routes,
            budgets,
            has_supervisor_fanout,
        );

        L3PolicyOut {
            cortex,
            hidden_i8,
            logits_i8,
            probs_i8,
            critic_logit_offsets_i8: critic_offsets_i8,
            hidden_16,
            raw_logits,
            masked_probs,
            predicted_regime,
            applied_regime,
            margin_uncertainty_u16,
            effective_conformal_threshold_u16: effective_thresh as u16,
            temporal_uncertainty_u8,
            temporal_scores: TemporalScoresSummary::from(t_scores),
            abstained,
            abstention_rate_q16: self.conformal_gate.rate_q16(),
            dispatch,
        }
    }

    /// Masked counterfactual `int8` online update on `QDensePerChannel<16, 5>` via
    /// [`tinymind::int8::train`] (`channels: Some(&allowed_u16)`) with integer elastic anchor
    /// toward [`PRIOR_HEAD_WEIGHTS`]. Disallowed arms keep bit-identical `i8` weights & `i32` biases.
    pub fn train_counterfactual_masked(
        &mut self,
        hidden_16: &[f32; L3_HID_DIM],
        targets: &[f32; L3_ARMS],
        allowed: [bool; L3_ARMS],
        lr_scale: f32,
        control_cfg: &NeuralControlConfig,
    ) -> f32 {
        let lr = (control_cfg.l3_head_learning_rate * lr_scale).clamp(0.0, 0.25);
        if !lr.is_finite() || lr <= 1e-6 {
            return 0.0;
        }
        let mut masked_targets = [0.0f32; L3_ARMS];
        let mut mass = 0.0f32;
        let mut allowed_channels = [0u16; L3_ARMS];
        let mut allowed_len = 0usize;
        for k in 0..L3_ARMS {
            if allowed[k] {
                allowed_channels[allowed_len] = k as u16;
                allowed_len += 1;
                if targets[k].is_finite() && targets[k] > 0.0 {
                    masked_targets[k] = targets[k];
                    mass += targets[k];
                }
            }
        }
        if mass <= 1e-6 || allowed_len == 0 {
            return 0.0;
        }
        for v in &mut masked_targets {
            *v /= mass;
        }

        let hidden_i8 = quantize_nonneg_vec(hidden_16, L3_HIDDEN_SCALE);
        let logits_i8 = self.head.forward_i8(&hidden_i8);
        let (_, probs) = self.head.masked_softmax_probs(&logits_i8, &allowed);
        let deltas: [f32; L3_ARMS] = core::array::from_fn(|k| {
            if allowed[k] {
                masked_targets[k] - probs[k]
            } else {
                0.0
            }
        });

        let before_w = self.head.weights;
        let before_b = self.head.biases;

        let _ = self.head.backward_and_update(
            &hidden_i8,
            &deltas,
            lr,
            Some(&allowed_channels[..allowed_len]),
        );

        // Integer elastic prior pull on allowed channels only; disallowed channels remain untouched!
        let pull = (lr * control_cfg.l3_prior_anchor_decay).clamp(0.0, 0.20);
        if pull > 0.0 {
            for (k, &is_allowed) in allowed.iter().enumerate() {
                if !is_allowed {
                    self.head.weights[k] = before_w[k];
                    self.head.biases[k] = before_b[k];
                    continue;
                }
                for i in 0..L3_HID_DIM {
                    let diff_w =
                        i32::from(PRIOR_HEAD_WEIGHTS[k][i]) - i32::from(self.head.weights[k][i]);
                    let step_w = (diff_w as f32 * pull).round() as i32;
                    self.head.weights[k][i] =
                        (i32::from(self.head.weights[k][i]) + step_w).clamp(-127, 127) as i8;
                }
                let diff_b =
                    i64::from(self.prior_head_biases_i32[k]) - i64::from(self.head.biases[k]);
                let step_b = (diff_b as f64 * f64::from(pull)).round() as i64;
                self.head.biases[k] = (i64::from(self.head.biases[k]) + step_b)
                    .clamp(i64::from(i32::MIN), i64::from(i32::MAX))
                    as i32;
            }
        }

        self.updates = self.updates.saturating_add(1);
        self.head.param_delta_l2(&before_w, &before_b)
    }

    pub fn snapshot(&self) -> L3Snapshot {
        let h_snap = self.head.snapshot();
        L3Snapshot {
            trunk_l0: self.trunk_l0.snapshot(),
            head_weights: h_snap.weights,
            head_biases: h_snap.biases,
            head_weight_scales: h_snap.weight_scales,
            abstention_rate_q16: self.conformal_gate.rate_q16(),
            streaming_quantile_u16: self.streaming_quantile.threshold(),
            updates: self.updates,
        }
    }

    pub fn restore(&mut self, snap: &L3Snapshot, cfg: &NeuralControlConfig) {
        self.trunk_l0.restore(&snap.trunk_l0);
        let h_snap = QDenseSnapshot {
            weights: snap.head_weights.clone(),
            biases: snap.head_biases.clone(),
            weight_scales: snap.head_weight_scales.clone(),
        };
        self.head.restore(&h_snap);
        let seed_t = cfg.conformal_threshold_u16.clamp(1, 65_535);
        let _ = self
            .conformal_gate
            .init(seed_t, 6, snap.abstention_rate_q16.min(65_536));
        let q_seed = if snap.streaming_quantile_u16 > 0 {
            snap.streaming_quantile_u16.clamp(1, 65_535)
        } else {
            seed_t
        };
        let _ = self.streaming_quantile.init(q_seed, 6_554, 16_384, 65_535);
        self.updates = snap.updates;
    }
}

pub fn project_dispatch_plan(
    applied: Option<StepRegime>,
    inputs: &[f32; L3_IN_DIM],
    routes: &ModelTierRoutes,
    budgets: &BudgetLimits,
    has_supervisor_fanout: bool,
) -> StepDispatchPlan {
    let ceiling = budgets.max_output_tokens_ceiling.max(512);
    let parse_failed = inputs[s::PREV_PARSE_FAILED] > 0.5;
    let friction_high = inputs[s::LSTM_FRICTION] > 0.35;
    let trunc_empty = inputs[s::PREV_TRUNCATED_EMPTY] > 0.5;

    let Some(regime) = applied else {
        // Safe conformal abstention baseline (`8,192` output floor avoids Groq's 3,072 default cliff).
        return StepDispatchPlan {
            model: routes.coder.clone(),
            effort: ReasoningEffort::Medium,
            temperature: if parse_failed { 0.0 } else { 0.1 },
            max_output_tokens: 8_192u32.min(ceiling),
            inject_fan_out_directive: false,
            inject_chunked_directive: false,
            highlight_jobs_tool: false,
        };
    };

    match regime {
        StepRegime::Scout => StepDispatchPlan {
            model: routes.scout.clone(),
            effort: ReasoningEffort::Low,
            temperature: 0.0,
            max_output_tokens: 4_096u32.min(ceiling),
            inject_fan_out_directive: false,
            inject_chunked_directive: false,
            highlight_jobs_tool: false,
        },
        StepRegime::PreciseEdit => StepDispatchPlan {
            model: routes.coder.clone(),
            effort: ReasoningEffort::Medium,
            temperature: if parse_failed { 0.0 } else { 0.1 },
            max_output_tokens: 8_192u32.min(ceiling),
            inject_fan_out_directive: false,
            inject_chunked_directive: false,
            highlight_jobs_tool: false,
        },
        StepRegime::DeepDiagnose => StepDispatchPlan {
            model: routes.deep.clone(),
            effort: ReasoningEffort::High,
            temperature: if parse_failed {
                0.0
            } else if friction_high {
                0.25
            } else {
                0.2
            },
            max_output_tokens: 16_384u32.min(ceiling),
            inject_fan_out_directive: false,
            inject_chunked_directive: false,
            highlight_jobs_tool: false,
        },
        StepRegime::CompactRecover => StepDispatchPlan {
            model: routes.coder.clone(),
            effort: if trunc_empty {
                ReasoningEffort::Low
            } else {
                ReasoningEffort::Medium
            },
            temperature: 0.05,
            max_output_tokens: 16_384u32.min(ceiling),
            inject_fan_out_directive: false,
            inject_chunked_directive: !trunc_empty,
            highlight_jobs_tool: false,
        },
        StepRegime::FanOutDecompose => StepDispatchPlan {
            model: routes.coder.clone(),
            effort: ReasoningEffort::Medium,
            temperature: 0.1,
            max_output_tokens: 8_192u32.min(ceiling),
            inject_fan_out_directive: has_supervisor_fanout,
            inject_chunked_directive: !has_supervisor_fanout,
            highlight_jobs_tool: has_supervisor_fanout,
        },
    }
}
