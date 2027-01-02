//! Pure-integer forward-only test-time adaptation (`FORGE` / `QTtaAdapter`) over `L3`'s 4-step
//! sliding sensor window (`1 x 4 x 28` NHWC), grounded in `arXiv:2508.02180v1` (*Test-Time Model
//! Adaptation for Quantized Neural Networks*) and `tinymind::int8::tta`.
//!
//! When an agent operates across shifting domains or tool stacks, the distribution of `L3`'s
//! quantized `int8` input sensors shifts in gain/offset. `L3TtaAdapter` keeps a running integer
//! `(mean_q16, var_q8)` per trunk channel and folds `a = sqrt(target_var / running_var)` directly
//! into each channel's `Requantizer` and `bias` with zero floats and zero gradients.

use super::l3_step_policy::{L3_HID_DIM, L3_IN_DIM};
use serde::{Deserialize, Serialize};
use tinymind::int8::{
    QPointwiseConv2DPerChannel, QTtaAdapter, QTtaCalibrator, QTtaTargets, Requantizer,
};

pub const TTA_WINDOW: usize = 4;

const DEFAULT_RQ: Requantizer = Requantizer {
    multiplier: 1 << 30,
    shift: 4,
    zero_point: 0,
    qmin: -128,
    qmax: 127,
};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtaTelemetry {
    pub observations: u64,
    pub adapted_channels: u32,
    pub max_bias_shift: i32,
    pub momentum_shift: u32,
}

/// Pure-integer FORGE test-time adapter observing a 4-step sliding ring of `L3` `int8` inputs.
#[derive(Clone)]
pub struct L3TtaAdapter {
    weights: [[i8; L3_IN_DIM]; L3_HID_DIM],
    base_biases: [i32; L3_HID_DIM],
    base_requantizers: [Requantizer; L3_HID_DIM],
    targets: QTtaTargets<L3_HID_DIM>,
    adapted_requantizers: [Requantizer; L3_HID_DIM],
    adapted_biases: [i32; L3_HID_DIM],
    running_mean_q16: [i64; L3_HID_DIM],
    running_var_q8: [i64; L3_HID_DIM],
    ring: [[[i8; L3_IN_DIM]; TTA_WINDOW]; 1],
    ring_len: usize,
    ring_cursor: usize,
    momentum_shift: u32,
    observations: u64,
}

impl L3TtaAdapter {
    /// Construct and calibrate clean baseline statistics from the provided trunk weights.
    pub fn from_weights(
        weights: [[i8; L3_IN_DIM]; L3_HID_DIM],
        biases: [i32; L3_HID_DIM],
        momentum_shift: u32,
    ) -> Self {
        let base_requantizers = [DEFAULT_RQ; L3_HID_DIM];
        let layer = QPointwiseConv2DPerChannel {
            weights: &weights,
            biases: Some(&biases),
            input_zero_point: 0,
            requantizers: &base_requantizers,
        };

        // Calibrate clean reference statistics across 4 representative healthy step frames.
        let mut clean_frame = [[[0i8; L3_IN_DIM]; TTA_WINDOW]; 1];
        for (t, slot) in clean_frame[0].iter_mut().enumerate() {
            for (i, v) in slot.iter_mut().enumerate() {
                let wave = ((i as i32 * 7 + t as i32 * 11) % 31) - 15;
                *v = wave.clamp(-64, 64) as i8;
            }
        }
        let mut calibrator = QTtaCalibrator::<L3_HID_DIM, 1, TTA_WINDOW>::new();
        calibrator.observe(&layer, &clean_frame);
        let targets = calibrator.targets;

        Self {
            weights,
            base_biases: biases,
            base_requantizers,
            targets,
            adapted_requantizers: base_requantizers,
            adapted_biases: biases,
            running_mean_q16: targets.mean_q16,
            running_var_q8: targets.var_q8,
            ring: [[[0i8; L3_IN_DIM]; TTA_WINDOW]; 1],
            ring_len: 0,
            ring_cursor: 0,
            momentum_shift: momentum_shift.clamp(1, 16),
            observations: 0,
        }
    }

    /// Observe one `L3` quantized input frame; once the 4-step window is full, run pure-integer
    /// `QTtaAdapter::observe` + `update` and return updated telemetry.
    pub fn observe_and_adapt(&mut self, frame_i8: &[i8; L3_IN_DIM]) -> TtaTelemetry {
        self.ring[0][self.ring_cursor] = *frame_i8;
        self.ring_cursor = (self.ring_cursor + 1) % TTA_WINDOW;
        self.ring_len = (self.ring_len + 1).min(TTA_WINDOW);
        self.observations = self.observations.saturating_add(1);

        if self.ring_len < TTA_WINDOW {
            return self.telemetry();
        }

        let layer = QPointwiseConv2DPerChannel {
            weights: &self.weights,
            biases: Some(&self.base_biases),
            input_zero_point: 0,
            requantizers: &self.base_requantizers,
        };
        let mut adapter = QTtaAdapter::<L3_HID_DIM, 1, TTA_WINDOW>::new(
            &self.base_requantizers,
            Some(&self.base_biases),
            &self.targets,
            self.momentum_shift,
        );
        adapter.mean_q16 = self.running_mean_q16;
        adapter.var_q8 = self.running_var_q8;
        adapter.observe(&layer, &self.ring);
        adapter.update();

        self.running_mean_q16 = adapter.mean_q16;
        self.running_var_q8 = adapter.var_q8;
        self.adapted_requantizers = adapter.requantizers;
        self.adapted_biases = adapter.biases;

        self.telemetry()
    }

    /// Run a single quantized frame through the adapted `QPointwiseConv2DPerChannel` parameters.
    pub fn forward_adapted(&self, frame_i8: &[i8; L3_IN_DIM]) -> [i8; L3_HID_DIM] {
        let mut input = [[[0i8; L3_IN_DIM]; TTA_WINDOW]; 1];
        input[0][0] = *frame_i8;
        let adapted = QPointwiseConv2DPerChannel {
            weights: &self.weights,
            biases: Some(&self.adapted_biases),
            input_zero_point: 0,
            requantizers: &self.adapted_requantizers,
        };
        let mut out = [[[0i8; L3_HID_DIM]; TTA_WINDOW]; 1];
        adapted.forward(&input, &mut out);
        out[0][0]
    }

    pub fn telemetry(&self) -> TtaTelemetry {
        let mut adapted_channels = 0u32;
        let mut max_bias_shift = 0i32;
        for ch in 0..L3_HID_DIM {
            let rq_changed = self.adapted_requantizers[ch].multiplier
                != self.base_requantizers[ch].multiplier
                || self.adapted_requantizers[ch].shift != self.base_requantizers[ch].shift;
            let bias_delta = self.adapted_biases[ch]
                .saturating_sub(self.base_biases[ch])
                .abs();
            if rq_changed || bias_delta > 0 {
                adapted_channels += 1;
            }
            if bias_delta > max_bias_shift {
                max_bias_shift = bias_delta;
            }
        }
        TtaTelemetry {
            observations: self.observations,
            adapted_channels,
            max_bias_shift,
            momentum_shift: self.momentum_shift,
        }
    }

    pub fn reset(&mut self) {
        self.adapted_requantizers = self.base_requantizers;
        self.adapted_biases = self.base_biases;
        self.running_mean_q16 = self.targets.mean_q16;
        self.running_var_q8 = self.targets.var_q8;
        self.ring = [[[0i8; L3_IN_DIM]; TTA_WINDOW]; 1];
        self.ring_len = 0;
        self.ring_cursor = 0;
        self.observations = 0;
    }
}
