//! Layer 2 (`L2`): `int8` Recurrent Trajectory Memory (`tinymind::int8::QLstmCell<'_, 16, 12, i16>`).
//!
//! Replaces brittle sliding-window counters with a 12-unit, 4-gate (`i, f, g, o`) `int8` recurrent
//! [`QLstmCell`] with high-resolution `i16` cell state (`[-32767, 32767]`, `256x` finer than `i8`
//! for multi-step retention) plus a trainable `int8` [`QDenseLayer<12, 8>`] readout + 256-entry
//! `tanh_lut` emitting an 8d latent trajectory state `latent_h_i8` (`h_t ∈ [-1.0, 1.0]^8`):
//! - `h_t[0]`: predicted next-step stall / verification failure hazard
//! - `h_t[1]`: predicted next-step output-cap / reasoning-spin truncation hazard
//! - `h_t[2]`: exploration / search momentum
//! - `h_t[3]`: active mutation / implementation momentum
//! - `h_t[4]`: verification convergence momentum (`> 0` converging, `< 0` diverging)
//! - `h_t[5]`: semantic loop / tool-gate friction accumulation
//! - `h_t[6]`: multi-file breadth & fan-out readiness accumulation
//! - `h_t[7]`: post-recovery stabilization trace

use super::q_ops::{QDenseLayer, QDenseSnapshot, quantize_sym_vec};
use serde::{Deserialize, Serialize};
use tinymind::int8::calibration::{
    LstmParams, LstmScales, SIGMOID_LUT_OUTPUT_SCALE, TANH_LUT_OUTPUT_SCALE, build_lstm_params,
    build_sigmoid_lut, build_tanh_lut, dequantize, quantize, quantize_gate_biases,
};
use tinymind::int8::{LUT_SIZE, QLstmCell, Requantizer, apply_lut};

pub const L2_EVENT_DIM: usize = 16;
pub const L2_CELLS: usize = 12;
pub const L2_STATE_DIM: usize = 8;

/// TFLite / PyTorch `QLstmCell` gate ordering: `[input (i), forget (f), cell/candidate (g), output (o)]`.
const QG_INPUT: usize = 0;
const QG_FORGET: usize = 1;
const QG_CANDIDATE: usize = 2;
const QG_OUTPUT: usize = 3;

const L2_INPUT_SCALE: f32 = 2.0 / 127.0;
const L2_HIDDEN_SCALE: f32 = 1.0 / 127.0;
const L2_CELL_SCALE: f32 = 4.0 / 32_767.0;
const L2_LUT_INPUT_SCALE: f32 = 6.0 / 127.0;
const L2_READOUT_PRE_SCALE: f32 = 6.0 / 127.0;

/// Named indices into the 16d per-step transition event fed to `L2TrajectoryLstm`.
pub mod ev {
    pub const STEP_STARTED: usize = 0;
    pub const TOOL_SEARCH_OR_READ: usize = 1;
    pub const TOOL_MUTATION: usize = 2;
    pub const TOOL_VERIFY_SHELL: usize = 3;
    pub const TOOL_FANOUT_JOBS: usize = 4;
    pub const TOOL_ERROR_OCCURRED: usize = 5;
    pub const POST_EDIT_VERIFY_FAILED: usize = 6;
    pub const CHECK_CONVERGENCE_DELTA: usize = 7;
    pub const OUTPUT_CAP_SATURATION: usize = 8;
    pub const REASONING_TOKEN_RATIO: usize = 9;
    pub const TRUNCATED_EMPTY: usize = 10;
    pub const TRUNCATED_PAYLOAD: usize = 11;
    pub const TOOL_PARSE_FAILED: usize = 12;
    pub const L4_GATE_BLOCKED_OR_DEDUP: usize = 13;
    pub const BLINK_OUTPUT_SIMILARITY: usize = 14;
    pub const DISTINCT_FILES_TOUCHED_DELTA: usize = 15;
}

/// Training signals for one observed transition. Targets are softened, not task outcomes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryFeedback {
    pub stall_target: f32,
    pub trunc_target: f32,
    pub surprise: f32,
    /// None when learning is disabled. Zero means the quantized parameters did not move.
    pub parameter_delta: Option<f32>,
}

/// Output snapshot of `L2TrajectoryLstm` at step `t`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct L2TrajectoryOut {
    /// Raw `int8` 8d recurrent latent summary (`scale = 1/128, zero_point = 0`).
    pub latent_h_i8: [i8; L2_STATE_DIM],
    /// Raw `i16` 12d internal `QLstmCell` high-resolution cell states.
    pub cell_c_i16: [i16; L2_CELLS],
    /// Dequantized 8d recurrent latent summary `h_t ∈ [-1.0, 1.0]^8` passed into telemetry & `L3`.
    pub latent_h: [f32; L2_STATE_DIM],
    /// Dequantized 12d internal LSTM cell states `c_t`.
    pub cell_c: [f32; L2_CELLS],
    /// Predicted probability-like `[0, 1]` stall hazard `(latent_h[0] + 1) * 0.5`.
    pub stall_hazard_01: f32,
    /// Predicted probability-like `[0, 1]` truncation hazard `(latent_h[1] + 1) * 0.5`.
    pub trunc_hazard_01: f32,
    /// Realized world-model prediction surprise in `[0, 1]`.
    #[serde(default)]
    pub surprise_01: f32,
    /// Q16 fixed-point representation (`0..=65536`) of `surprise_01` for `WQLCP` conformal modulation.
    #[serde(default)]
    pub surprise_q16: u32,
}

impl Default for L2TrajectoryOut {
    fn default() -> Self {
        Self {
            latent_h_i8: [0; L2_STATE_DIM],
            cell_c_i16: [0; L2_CELLS],
            latent_h: [0.0; L2_STATE_DIM],
            cell_c: [0.0; L2_CELLS],
            stall_hazard_01: 0.5,
            trunc_hazard_01: 0.5,
            surprise_01: 0.0,
            surprise_q16: 0,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct L2Snapshot {
    /// `int8` gate-major input weights `[4][12][16]`.
    pub input_weights: Vec<Vec<Vec<i8>>>,
    /// `int8` gate-major recurrent weights `[4][12][12]`.
    pub recurrent_weights: Vec<Vec<Vec<i8>>>,
    /// `i32` gate-major biases `[4][12]` on the LUT input grid.
    pub gate_biases: Vec<Vec<i32>>,
    /// Trainable `int8` readout head `12 -> 8`.
    pub readout: QDenseSnapshot,
    pub updates: u64,
}

#[derive(Clone)]
pub struct L2TrajectoryLstm {
    input_weights: [[[i8; L2_EVENT_DIM]; L2_CELLS]; 4],
    recurrent_weights: [[[i8; L2_CELLS]; L2_CELLS]; 4],
    gate_biases: [[i32; L2_CELLS]; 4],
    params: LstmParams,
    sigmoid_lut: [i8; LUT_SIZE],
    tanh_lut: [i8; LUT_SIZE],
    readout: QDenseLayer<L2_CELLS, L2_STATE_DIM>,
    readout_tanh_lut: [i8; LUT_SIZE],
    hidden_i8: [i8; L2_CELLS],
    cell_i16: [i16; L2_CELLS],
    last_hidden_for_train: Option<([i8; L2_CELLS], [f32; L2_STATE_DIM])>,
    last_surprise_01: f32,
    last_surprise_q16: u32,
    learning_rate: f32,
    updates: u64,
}

impl Default for L2TrajectoryLstm {
    fn default() -> Self {
        Self::new(0.015)
    }
}

impl L2TrajectoryLstm {
    /// Calibrate `QLstmCell<'_, 16, 12, i16>` + `int8` readout head from structured gate priors.
    pub fn new(learning_rate: f32) -> Self {
        let mut w_in = [[[0.0f32; L2_EVENT_DIM]; L2_CELLS]; 4];
        let mut w_rec = [[[0.0f32; L2_CELLS]; L2_CELLS]; 4];
        let mut b_gate = [[0.0f32; L2_CELLS]; 4];

        // Default gate biases: open input/output gates (~0.73), moderate retention forget gate (~0.62).
        for u in 0..L2_CELLS {
            b_gate[QG_INPUT][u] = 0.80;
            b_gate[QG_FORGET][u] = 0.50;
            b_gate[QG_CANDIDATE][u] = 0.00;
            b_gate[QG_OUTPUT][u] = 1.00;
            w_rec[QG_CANDIDATE][u][u] = 0.35;
        }

        let mut readout_w = [[0.0f32; L2_CELLS]; L2_STATE_DIM];
        let readout_b = [-0.25, -0.30, 0.0, 0.0, 0.0, -0.20, -0.15, 0.0];

        // Cell 0: Stall / post-edit verification failure detector -> Output 0 (`stall_hazard`)
        w_in[QG_CANDIDATE][0][ev::POST_EDIT_VERIFY_FAILED] = 1.80;
        w_in[QG_CANDIDATE][0][ev::TOOL_ERROR_OCCURRED] = 1.10;
        w_in[QG_CANDIDATE][0][ev::L4_GATE_BLOCKED_OR_DEDUP] = 1.30;
        w_in[QG_CANDIDATE][0][ev::CHECK_CONVERGENCE_DELTA] = -1.50;
        // Clean read/edit clears the acute diagnosis pulse on the very next step (`forget` drops).
        w_in[QG_FORGET][0][ev::TOOL_SEARCH_OR_READ] = -2.20;
        w_in[QG_FORGET][0][ev::TOOL_MUTATION] = -1.40;
        readout_w[0][0] = 1.85;

        // Cell 1: Output-cap & reasoning-spin truncation hazard -> Output 1 (`trunc_hazard`)
        w_in[QG_CANDIDATE][1][ev::TRUNCATED_EMPTY] = 2.20;
        w_in[QG_CANDIDATE][1][ev::TRUNCATED_PAYLOAD] = 1.70;
        w_in[QG_CANDIDATE][1][ev::OUTPUT_CAP_SATURATION] = 1.35;
        w_in[QG_CANDIDATE][1][ev::REASONING_TOKEN_RATIO] = 1.15;
        readout_w[1][1] = 1.90;

        // Cell 2: Scout / search momentum -> Output 2
        w_in[QG_CANDIDATE][2][ev::TOOL_SEARCH_OR_READ] = 1.50;
        w_in[QG_CANDIDATE][2][ev::TOOL_MUTATION] = -1.20;
        w_in[QG_CANDIDATE][2][ev::POST_EDIT_VERIFY_FAILED] = -1.40;
        readout_w[2][2] = 1.50;

        // Cell 3: Active mutation / edit momentum -> Output 3
        w_in[QG_CANDIDATE][3][ev::TOOL_MUTATION] = 1.60;
        w_in[QG_CANDIDATE][3][ev::TOOL_VERIFY_SHELL] = 0.85;
        w_in[QG_CANDIDATE][3][ev::POST_EDIT_VERIFY_FAILED] = -0.80;
        readout_w[3][3] = 1.55;

        // Cell 4: Verification convergence trajectory -> Output 4
        w_in[QG_CANDIDATE][4][ev::CHECK_CONVERGENCE_DELTA] = 1.80;
        w_in[QG_CANDIDATE][4][ev::POST_EDIT_VERIFY_FAILED] = -1.20;
        b_gate[QG_FORGET][4] = 1.10;
        readout_w[4][4] = 1.60;

        // Cell 5: Semantic repetition / L4 gate friction -> Output 5
        w_in[QG_CANDIDATE][5][ev::L4_GATE_BLOCKED_OR_DEDUP] = 1.85;
        w_in[QG_CANDIDATE][5][ev::BLINK_OUTPUT_SIMILARITY] = 0.95;
        w_in[QG_CANDIDATE][5][ev::TOOL_PARSE_FAILED] = 1.25;
        w_in[QG_FORGET][5][ev::TOOL_MUTATION] = -1.60;
        readout_w[5][5] = 1.70;

        // Cell 6: Multi-file breadth accumulation -> Output 6
        w_in[QG_CANDIDATE][6][ev::DISTINCT_FILES_TOUCHED_DELTA] = 1.45;
        w_in[QG_CANDIDATE][6][ev::TRUNCATED_PAYLOAD] = 1.20;
        w_in[QG_CANDIDATE][6][ev::TOOL_FANOUT_JOBS] = -1.80;
        b_gate[QG_FORGET][6] = 1.50;
        readout_w[6][6] = 1.50;

        // Cell 7: Post-recovery / parse-repair stabilization -> Output 7
        w_in[QG_CANDIDATE][7][ev::TRUNCATED_EMPTY] = 1.50;
        w_in[QG_CANDIDATE][7][ev::TOOL_PARSE_FAILED] = 1.50;
        readout_w[7][7] = 1.45;

        // Cells 8..12: Cross-coupled recurrent reservoirs.
        for c in 8..L2_CELLS {
            let src_ev = (c * 2) % L2_EVENT_DIM;
            w_in[QG_CANDIDATE][c][src_ev] = 0.45;
            readout_w[c % L2_STATE_DIM][c] = 0.25;
        }

        let input_weight_scales: [f32; 4] = core::array::from_fn(|g| {
            let max_abs = w_in[g]
                .iter()
                .flat_map(|row| row.iter())
                .map(|v| v.abs())
                .fold(0.0f32, f32::max);
            (max_abs / 127.0).max(0.02)
        });
        let recurrent_weight_scales: [f32; 4] = core::array::from_fn(|g| {
            let max_abs = w_rec[g]
                .iter()
                .flat_map(|row| row.iter())
                .map(|v| v.abs())
                .fold(0.0f32, f32::max);
            (max_abs / 127.0).max(0.02)
        });

        let scales = LstmScales {
            input_scale: L2_INPUT_SCALE,
            hidden_scale: L2_HIDDEN_SCALE,
            cell_scale: L2_CELL_SCALE,
            lut_input_scale: L2_LUT_INPUT_SCALE,
            input_weight_scales,
            recurrent_weight_scales,
        };
        let params = build_lstm_params(&scales);
        let input_weights: [[[i8; L2_EVENT_DIM]; L2_CELLS]; 4] = core::array::from_fn(|g| {
            w_in[g].map(|row| row.map(|w| quantize(w, input_weight_scales[g], 0, -127, 127)))
        });
        let recurrent_weights: [[[i8; L2_CELLS]; L2_CELLS]; 4] = core::array::from_fn(|g| {
            w_rec[g].map(|row| row.map(|w| quantize(w, recurrent_weight_scales[g], 0, -127, 127)))
        });
        let gate_biases = quantize_gate_biases(&b_gate, L2_LUT_INPUT_SCALE);
        let sigmoid_lut = build_sigmoid_lut(L2_LUT_INPUT_SCALE, 0, SIGMOID_LUT_OUTPUT_SCALE, -128);
        let tanh_lut = build_tanh_lut(L2_LUT_INPUT_SCALE, 0, TANH_LUT_OUTPUT_SCALE, 0);

        let readout = QDenseLayer::from_row_major_priors(
            &readout_w,
            &readout_b,
            L2_HIDDEN_SCALE,
            0,
            L2_READOUT_PRE_SCALE,
            0,
            false,
        );
        let readout_tanh_lut = build_tanh_lut(L2_READOUT_PRE_SCALE, 0, TANH_LUT_OUTPUT_SCALE, 0);

        Self {
            input_weights,
            recurrent_weights,
            gate_biases,
            params,
            sigmoid_lut,
            tanh_lut,
            readout,
            readout_tanh_lut,
            hidden_i8: [0; L2_CELLS],
            cell_i16: [0; L2_CELLS],
            last_hidden_for_train: None,
            last_surprise_01: 0.0,
            last_surprise_q16: 0,
            learning_rate: learning_rate.clamp(0.0005, 0.1),
            updates: 0,
        }
    }

    /// Clear recurrent `int8` hidden `h` and `i16` cell `c` states at the start of an independent turn.
    pub fn reset_turn(&mut self) {
        self.hidden_i8 = [0; L2_CELLS];
        self.cell_i16 = [0; L2_CELLS];
        self.last_hidden_for_train = None;
        self.last_surprise_01 = 0.0;
        self.last_surprise_q16 = 0;
    }

    pub fn updates(&self) -> u64 {
        self.updates
    }

    /// Advance the `int8` [`QLstmCell`] by one step event, optionally updating the `int8` hazard
    /// readout head via Quantization-Aware Scaling against observed stall/truncation outcomes.
    pub fn advance(
        &mut self,
        event: &[f32; L2_EVENT_DIM],
        online_learning: bool,
    ) -> L2TrajectoryOut {
        self.advance_with_feedback(event, online_learning).0
    }

    pub(crate) fn advance_with_feedback(
        &mut self,
        event: &[f32; L2_EVENT_DIM],
        online_learning: bool,
    ) -> (L2TrajectoryOut, Option<TrajectoryFeedback>) {
        let mut feedback = None;
        if let Some((prev_hid_i8, prev_latent)) = self.last_hidden_for_train {
            let observed_stall: f32 = if event[ev::POST_EDIT_VERIFY_FAILED] > 0.5
                || event[ev::L4_GATE_BLOCKED_OR_DEDUP] > 0.5
                || event[ev::TOOL_ERROR_OCCURRED] > 0.5
            {
                0.85
            } else {
                -0.75
            };
            let observed_trunc: f32 =
                if event[ev::TRUNCATED_EMPTY] > 0.5 || event[ev::TRUNCATED_PAYLOAD] > 0.5 {
                    0.90
                } else if event[ev::OUTPUT_CAP_SATURATION] > 0.80 {
                    0.45
                } else {
                    -0.80
                };
            let pred_stall_01 = ((prev_latent[0] + 1.0) * 0.5).clamp(0.0, 1.0);
            let pred_trunc_01 = ((prev_latent[1] + 1.0) * 0.5).clamp(0.0, 1.0);
            let obs_stall_01 = ((observed_stall + 1.0) * 0.5).clamp(0.0, 1.0);
            let obs_trunc_01 = ((observed_trunc + 1.0) * 0.5).clamp(0.0, 1.0);
            let surprise = (0.65 * (obs_stall_01 - pred_stall_01).abs()
                + 0.35 * (obs_trunc_01 - pred_trunc_01).abs())
            .clamp(0.0, 1.0);
            self.last_surprise_01 = surprise;
            self.last_surprise_q16 = (surprise * 65_536.0).round().clamp(0.0, 65_536.0) as u32;

            let parameter_delta = if online_learning {
                let mut deltas = [0.0f32; L2_STATE_DIM];
                let dtanh0 = (1.0 - prev_latent[0] * prev_latent[0]).max(0.15);
                let dtanh1 = (1.0 - prev_latent[1] * prev_latent[1]).max(0.15);
                deltas[0] = (observed_stall - prev_latent[0]) * dtanh0;
                deltas[1] = (observed_trunc - prev_latent[1]) * dtanh1;
                let (_, delta) = self.readout.backward_and_update(
                    &prev_hid_i8,
                    &deltas,
                    self.learning_rate,
                    None,
                );
                self.updates = self.updates.saturating_add(1);
                Some(delta)
            } else {
                None
            };
            feedback = Some(TrajectoryFeedback {
                stall_target: obs_stall_01,
                trunc_target: obs_trunc_01,
                surprise,
                parameter_delta,
            });
        } else {
            self.last_surprise_01 = 0.0;
            self.last_surprise_q16 = 0;
        }

        let input_i8 = quantize_sym_vec(event, L2_INPUT_SCALE);
        let cell_op: QLstmCell<'_, L2_EVENT_DIM, L2_CELLS, i16> = QLstmCell {
            input_weights: &self.input_weights,
            recurrent_weights: &self.recurrent_weights,
            biases: &self.gate_biases,
            input_zero_point: 0,
            hidden_zero_point: 0,
            cell_zero_point: 0,
            input_to_lut_multiplier: self.params.input_to_lut_multiplier,
            input_to_lut_shift: self.params.input_to_lut_shift,
            recurrent_to_lut_multiplier: self.params.recurrent_to_lut_multiplier,
            recurrent_to_lut_shift: self.params.recurrent_to_lut_shift,
            sigmoid_lut: &self.sigmoid_lut,
            tanh_lut: &self.tanh_lut,
            f_times_c_multiplier: self.params.f_times_c_multiplier,
            f_times_c_shift: self.params.f_times_c_shift,
            i_times_g_multiplier: self.params.i_times_g_multiplier,
            i_times_g_shift: self.params.i_times_g_shift,
            cell_qmin: -32_767,
            cell_qmax: 32_767,
            cell_to_tanh_multiplier: self.params.cell_to_tanh_multiplier,
            cell_to_tanh_shift: self.params.cell_to_tanh_shift,
            tanh_cell_lut: &self.tanh_lut,
            output_requantizer: Requantizer {
                multiplier: self.params.output_multiplier,
                shift: self.params.output_shift,
                zero_point: 0,
                qmin: -127,
                qmax: 127,
            },
        };
        cell_op.forward(&input_i8, &mut self.hidden_i8, &mut self.cell_i16);

        let out = self.current_output();
        self.last_hidden_for_train = Some((self.hidden_i8, out.latent_h));
        (out, feedback)
    }

    pub fn current_output(&self) -> L2TrajectoryOut {
        let pre_i8 = self.readout.forward_i8(&self.hidden_i8);
        let latent_h_i8: [i8; L2_STATE_DIM] =
            core::array::from_fn(|o| apply_lut(pre_i8[o], &self.readout_tanh_lut));
        let latent_h: [f32; L2_STATE_DIM] = core::array::from_fn(|o| {
            dequantize(latent_h_i8[o], TANH_LUT_OUTPUT_SCALE, 0).clamp(-1.0, 1.0)
        });
        let cell_c: [f32; L2_CELLS] =
            core::array::from_fn(|c| f32::from(self.cell_i16[c]) * L2_CELL_SCALE);

        L2TrajectoryOut {
            latent_h_i8,
            cell_c_i16: self.cell_i16,
            latent_h,
            cell_c,
            stall_hazard_01: ((latent_h[0] + 1.0) * 0.5).clamp(0.0, 1.0),
            trunc_hazard_01: ((latent_h[1] + 1.0) * 0.5).clamp(0.0, 1.0),
            surprise_01: self.last_surprise_01,
            surprise_q16: self.last_surprise_q16,
        }
    }

    pub fn snapshot(&self) -> L2Snapshot {
        L2Snapshot {
            input_weights: self
                .input_weights
                .iter()
                .map(|g| g.iter().map(|r| r.to_vec()).collect())
                .collect(),
            recurrent_weights: self
                .recurrent_weights
                .iter()
                .map(|g| g.iter().map(|r| r.to_vec()).collect())
                .collect(),
            gate_biases: self.gate_biases.iter().map(|g| g.to_vec()).collect(),
            readout: self.readout.snapshot(),
            updates: self.updates,
        }
    }

    pub fn restore(&mut self, snap: &L2Snapshot) {
        if snap.input_weights.len() == 4
            && snap
                .input_weights
                .iter()
                .all(|g| g.len() == L2_CELLS && g.iter().all(|r| r.len() == L2_EVENT_DIM))
        {
            self.input_weights = core::array::from_fn(|g| {
                core::array::from_fn(|u| core::array::from_fn(|i| snap.input_weights[g][u][i]))
            });
        }
        if snap.recurrent_weights.len() == 4
            && snap
                .recurrent_weights
                .iter()
                .all(|g| g.len() == L2_CELLS && g.iter().all(|r| r.len() == L2_CELLS))
        {
            self.recurrent_weights = core::array::from_fn(|g| {
                core::array::from_fn(|u| core::array::from_fn(|j| snap.recurrent_weights[g][u][j]))
            });
        }
        if snap.gate_biases.len() == 4 && snap.gate_biases.iter().all(|g| g.len() == L2_CELLS) {
            self.gate_biases =
                core::array::from_fn(|g| core::array::from_fn(|u| snap.gate_biases[g][u]));
        }
        self.readout.restore(&snap.readout);
        self.updates = snap.updates;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feedback_scores_the_prior_prediction_and_distinguishes_frozen_parameters() {
        let mut layer = L2TrajectoryLstm::default();
        let (before, initial) = layer.advance_with_feedback(&[0.; L2_EVENT_DIM], false);
        assert!(initial.is_none());
        let mut event = [0.; L2_EVENT_DIM];
        event[ev::TOOL_ERROR_OCCURRED] = 1.;
        event[ev::TRUNCATED_PAYLOAD] = 1.;
        let (after, feedback) = layer.advance_with_feedback(&event, false);
        let feedback = feedback.unwrap();
        assert_eq!(feedback.parameter_delta, None);
        let error = 0.65 * (0.925 - before.stall_hazard_01).abs()
            + 0.35 * (0.95 - before.trunc_hazard_01).abs();
        assert!((feedback.surprise - error).abs() < 1e-6);
        assert_eq!(feedback.surprise, after.surprise_01);
        let (_, trained) = layer.advance_with_feedback(&event, true);
        assert!(trained.unwrap().parameter_delta.unwrap() >= 0.);
        assert_eq!(layer.updates(), 1);
    }
}
