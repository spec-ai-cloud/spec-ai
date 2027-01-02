//! Shared `tinymind::int8` inference, calibration, and Quantization-Aware Scaling (QAS)
//! on-device training primitives for `spec-ai-next` layers (`L0b`, `L1`, `L1b`, `L2`, `L3`, `L3b`, `L6`).
//!
//! Every dense layer executes its forward pass in 100% integer arithmetic via
//! [`tinymind::int8::QDensePerChannel`], [`tinymind::int8::apply_lut`], and
//! [`tinymind::int8::QSoftmax`], and adapts online in-place on `i8` weights and `i32` biases via
//! [`tinymind::int8::train::QTrainScales`] and [`tinymind::int8::train::mask_clamped_deltas`].

use crate::embed::BLINK_DIM;
use serde::{Deserialize, Serialize};
use tinymind::Q16_16;
use tinymind::int8::calibration::{
    SIGMOID_LUT_OUTPUT_SCALE, build_requantizer, build_sigmoid_lut, build_softmax, dequantize,
    per_channel_symmetric_scales, quantize,
};
use tinymind::int8::train::{QTrainScales, mask_clamped_deltas};
use tinymind::int8::{LUT_SIZE, QDensePerChannel, QSoftmax, Requantizer, apply_lut};

/// Minimum per-channel symmetric weight scale (`~3.175 / 127`) applied to initially-zero rows
/// so online `int8` weight updates retain fine `0.025` granularity instead of collapsing to `1.0`.
pub const MIN_CHANNEL_WEIGHT_SCALE: f32 = 0.025;

/// Convert a 256d symmetric `int8` `BlinkVector::i8_vec` (`round(3 * 127 * unit_f32)`) directly
/// into `Q16_16` fixed-point coordinates on the unit sphere (`65536 / 381 ≈ 172`), with zero float ops.
#[inline]
pub fn blink_i8_to_q16(i8_vec: &[i8; BLINK_DIM]) -> [Q16_16; BLINK_DIM] {
    core::array::from_fn(|i| Q16_16::from_raw(i32::from(i8_vec[i]) * 172))
}

/// Quantize a real feature vector onto a symmetric `int8` grid (`zero_point = 0`, `[-127, 127]`).
#[inline]
pub fn quantize_sym_vec<const N: usize>(xs: &[f32; N], scale: f32) -> [i8; N] {
    core::array::from_fn(|i| {
        let v = if xs[i].is_finite() { xs[i] } else { 0.0 };
        quantize(v, scale, 0, -127, 127)
    })
}

/// Quantize a nonnegative `[0, max_val]` feature vector onto a positive `int8` grid (`zero_point = 0`, `[0, 127]`).
#[inline]
pub fn quantize_nonneg_vec<const N: usize>(xs: &[f32; N], scale: f32) -> [i8; N] {
    core::array::from_fn(|i| {
        let v = if xs[i].is_finite() {
            xs[i].max(0.0)
        } else {
            0.0
        };
        quantize(v, scale, 0, 0, 127)
    })
}

/// Dequantize a symmetric `int8` tensor (`zero_point = 0`) to `f32` for telemetry reporting.
#[inline]
pub fn dequantize_sym_vec<const N: usize>(qs: &[i8; N], scale: f32) -> [f32; N] {
    core::array::from_fn(|i| dequantize(qs[i], scale, 0))
}

/// Convert a TFLite probability-grid `i8` (`scale = 1/256, zero_point = -128`) into `[0.0, 1.0]`.
#[inline]
pub fn prob_i8_to_f32(q: i8) -> f32 {
    dequantize(q, SIGMOID_LUT_OUTPUT_SCALE, -128).clamp(0.0, 1.0)
}

/// Pure-integer widening of a TFLite probability-grid `i8` (`[-128, 127]`) onto the symmetric
/// `i16` (`[-32767, 32767]`) grid expected by `margin_uncertainty::<i16>` (`0..=65535`).
#[inline]
pub fn prob_i8_to_q15(q: i8) -> i16 {
    (i32::from(q) * 257 + 128).clamp(-32_767, 32_767) as i16
}

/// Compact serializable state of one `int8` [`QDenseLayer`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct QDenseSnapshot {
    pub weights: Vec<Vec<i8>>,
    pub biases: Vec<i32>,
    pub weight_scales: Vec<f32>,
}

/// Trainable per-channel `int8` dense layer backed by [`QDensePerChannel`].
#[derive(Clone, Debug)]
pub struct QDenseLayer<const IN: usize, const OUT: usize> {
    pub weights: [[i8; IN]; OUT],
    pub biases: [i32; OUT],
    pub weight_scales: [f32; OUT],
    inv_weight_scales: [f32; OUT],
    pub requantizers: [Requantizer; OUT],
    pub input_scale: f32,
    inv_input_scale: f32,
    pub input_zp: i8,
    pub output_scale: f32,
    pub output_zp: i8,
    pub qmin: i8,
    pub qmax: i8,
    softmax: QSoftmax,
    sigmoid_lut: [i8; LUT_SIZE],
    /// Q8 (`256 == 1 LSB`) sub-LSB residual accumulator eliminating SGD dead-zone under small LRs.
    sub_lsb_q8: [[i16; IN]; OUT],
}

impl<const IN: usize, const OUT: usize> QDenseLayer<IN, OUT> {
    /// Calibrate and quantize an `int8` per-channel dense layer from row-major `[OUT][IN]` float priors.
    /// When `fuse_relu` is true, `output_zp` is clamped to `0` and `qmin` is raised to `output_zp`
    /// so [`QDensePerChannel::forward`] fuses the ReLU clamp directly inside [`Requantizer`].
    pub fn from_row_major_priors(
        weights_out_in: &[[f32; IN]; OUT],
        biases_f32: &[f32; OUT],
        input_scale: f32,
        input_zp: i8,
        output_scale: f32,
        output_zp: i8,
        fuse_relu: bool,
    ) -> Self {
        let raw_scales = per_channel_symmetric_scales(weights_out_in, 127);
        let weight_scales: [f32; OUT] = core::array::from_fn(|o| {
            let has_nonzero = weights_out_in[o].iter().any(|&w| w.abs() > 1e-6);
            if has_nonzero {
                raw_scales[o].max(1e-4)
            } else {
                MIN_CHANNEL_WEIGHT_SCALE
            }
        });
        let inv_weight_scales: [f32; OUT] = core::array::from_fn(|o| 1.0 / weight_scales[o]);
        let inv_input_scale = 1.0 / input_scale;

        let weights: [[i8; IN]; OUT] = core::array::from_fn(|o| {
            core::array::from_fn(|i| quantize(weights_out_in[o][i], weight_scales[o], 0, -127, 127))
        });
        let biases: [i32; OUT] = core::array::from_fn(|o| {
            let acc_scale = f64::from(input_scale) * f64::from(weight_scales[o]);
            (f64::from(biases_f32[o]) / acc_scale)
                .round()
                .clamp(f64::from(i32::MIN / 2), f64::from(i32::MAX / 2)) as i32
        });

        let qmin = if fuse_relu { output_zp } else { -128 };
        let qmax = 127i8;
        let requantizers: [Requantizer; OUT] = core::array::from_fn(|o| {
            build_requantizer(
                input_scale,
                weight_scales[o],
                output_scale,
                i32::from(output_zp),
                i32::from(qmin),
                i32::from(qmax),
            )
        });

        let softmax = build_softmax(f64::from(output_scale), 1.0);
        let sigmoid_lut = build_sigmoid_lut(
            output_scale,
            i32::from(output_zp),
            SIGMOID_LUT_OUTPUT_SCALE,
            -128,
        );

        Self {
            weights,
            biases,
            weight_scales,
            inv_weight_scales,
            requantizers,
            input_scale,
            inv_input_scale,
            input_zp,
            output_scale,
            output_zp,
            qmin,
            qmax,
            softmax,
            sigmoid_lut,
            sub_lsb_q8: [[0; IN]; OUT],
        }
    }

    /// Calibrate and quantize from column-major `[IN][OUT]` float priors (matching legacy `Dense` layout).
    pub fn from_col_major_priors(
        weights_in_out: &[[f32; OUT]; IN],
        biases_f32: &[f32; OUT],
        input_scale: f32,
        input_zp: i8,
        output_scale: f32,
        output_zp: i8,
        fuse_relu: bool,
    ) -> Self {
        let row_major: [[f32; IN]; OUT] =
            core::array::from_fn(|o| core::array::from_fn(|i| weights_in_out[i][o]));
        Self::from_row_major_priors(
            &row_major,
            biases_f32,
            input_scale,
            input_zp,
            output_scale,
            output_zp,
            fuse_relu,
        )
    }

    /// Pure integer `int8` -> `i32` -> `Requantizer` -> `int8` forward pass via [`QDensePerChannel`].
    #[inline]
    pub fn forward_i8(&self, input: &[i8; IN]) -> [i8; OUT] {
        let op = QDensePerChannel {
            weights: &self.weights,
            biases: Some(&self.biases),
            input_zero_point: self.input_zp,
            requantizers: &self.requantizers,
        };
        op.forward(input)
    }

    /// Dequantize an `int8` output vector into real logit/activation units.
    #[inline]
    pub fn dequantize_output(&self, y_i8: &[i8; OUT]) -> [f32; OUT] {
        let zp = i32::from(self.output_zp);
        core::array::from_fn(|o| dequantize(y_i8[o], self.output_scale, zp))
    }

    /// Apply the 256-entry `int8` sigmoid lookup table (`scale = 1/256, zero_point = -128`).
    #[inline]
    pub fn sigmoid_probs(&self, logits_i8: &[i8; OUT]) -> ([i8; OUT], [f32; OUT]) {
        let probs_i8: [i8; OUT] =
            core::array::from_fn(|o| apply_lut(logits_i8[o], &self.sigmoid_lut));
        let probs_f32: [f32; OUT] = core::array::from_fn(|o| prob_i8_to_f32(probs_i8[o]));
        (probs_i8, probs_f32)
    }

    /// Apply TFLite bit-exact fixed-point [`QSoftmax`] (`scale = 1/256, zero_point = -128`).
    #[inline]
    pub fn softmax_probs(&self, logits_i8: &[i8; OUT]) -> ([i8; OUT], [f32; OUT]) {
        let probs_i8 = self.softmax.forward(logits_i8);
        let mut probs_f32: [f32; OUT] = core::array::from_fn(|o| prob_i8_to_f32(probs_i8[o]));
        normalize_probs_in_place(&mut probs_f32);
        (probs_i8, probs_f32)
    }

    /// Shift-invariant integer masked [`QSoftmax`]: shifts allowed `i8` logits up to `+127` peak
    /// before fixed-point softmax and enforces exact `-128` (`0.0`) on disallowed channels.
    pub fn masked_softmax_probs(
        &self,
        logits_i8: &[i8; OUT],
        allowed: &[bool; OUT],
    ) -> ([i8; OUT], [f32; OUT]) {
        let max_allowed = logits_i8
            .iter()
            .enumerate()
            .filter(|(k, _)| allowed[*k])
            .map(|(_, &q)| i32::from(q))
            .max();
        let Some(peak) = max_allowed else {
            return ([-128; OUT], [0.0; OUT]);
        };
        let shift = 127 - peak;
        let shifted: [i8; OUT] = core::array::from_fn(|k| {
            if allowed[k] {
                (i32::from(logits_i8[k]) + shift).clamp(-127, 127) as i8
            } else {
                -128
            }
        });
        let mut probs_i8 = self.softmax.forward(&shifted);
        let mut probs_f32 = [0.0f32; OUT];
        for k in 0..OUT {
            if allowed[k] {
                probs_f32[k] = prob_i8_to_f32(probs_i8[k]);
            } else {
                probs_i8[k] = -128;
                probs_f32[k] = 0.0;
            }
        }
        if !normalize_probs_in_place(&mut probs_f32) {
            // Uniform fallback across allowed channels if extreme logit gap collapsed all to 0.
            let count = allowed.iter().filter(|&&a| a).count().max(1) as f32;
            for k in 0..OUT {
                if allowed[k] {
                    probs_f32[k] = 1.0 / count;
                    probs_i8[k] = ((256.0 / count).round() as i32 - 128).clamp(-128, 127) as i8;
                }
            }
        }
        (probs_i8, probs_f32)
    }

    /// Quantization-Aware Scaling backward pass + `int8` weight & `i32` bias update via
    /// [`QDensePerChannel::input_deltas`], [`QDensePerChannel::update_biases`], and
    /// [`QDensePerChannel::update_weights`], plus Q8 sub-LSB residual carry.
    ///
    /// `real_output_deltas` follows `tinymind`'s convention `delta = -dL/dz` (`target - pred`).
    /// Returns `(input_deltas, effective_dequantized_param_l2_delta)`.
    pub fn backward_and_update(
        &mut self,
        input_i8: &[i8; IN],
        real_output_deltas: &[f32; OUT],
        lr: f32,
        allowed_channels: Option<&[u16]>,
    ) -> ([f32; IN], f32) {
        let mut masked_deltas: [f32; OUT] = core::array::from_fn(|o| {
            let is_allowed =
                allowed_channels.is_none_or(|list| list.iter().any(|&c| usize::from(c) == o));
            if is_allowed && real_output_deltas[o].is_finite() {
                real_output_deltas[o].clamp(-2.5, 2.5)
            } else {
                0.0
            }
        });
        if !lr.is_finite() || lr <= 1e-6 {
            masked_deltas.fill(0.0);
        }

        let scales = QTrainScales {
            input_scale: self.input_scale,
            inverse_input_scale: self.inv_input_scale,
            weight_scales: &self.weight_scales,
            inverse_weight_scales: &self.inv_weight_scales,
        };

        let mut in_deltas = [0.0f32; IN];
        QDensePerChannel::<IN, OUT>::input_deltas(
            &self.weights,
            &scales,
            &masked_deltas,
            &mut in_deltas,
            false,
        );

        if !lr.is_finite() || lr <= 1e-6 {
            return (in_deltas, 0.0);
        }

        let before_w = self.weights;
        let before_b = self.biases;

        QDensePerChannel::<IN, OUT>::update_biases(&mut self.biases, &scales, &masked_deltas, lr);
        QDensePerChannel::<IN, OUT>::update_weights(
            &mut self.weights,
            input_i8,
            self.input_zp,
            &scales,
            &masked_deltas,
            lr,
            allowed_channels,
        );

        // Sub-LSB Q8 error-feedback carry so repeated small-LR updates smoothly cross integer steps.
        let zp = i32::from(self.input_zp);
        for o in 0..OUT {
            let d = masked_deltas[o];
            if d == 0.0 {
                continue;
            }
            let factor = self.input_scale * self.inv_weight_scales[o];
            for i in 0..IN {
                let exact_lsb = lr * d * (i32::from(input_i8[i]) - zp) as f32 * factor;
                let applied_lsb = f32::from(self.weights[o][i]) - f32::from(before_w[o][i]);
                let rem_q8 = ((exact_lsb - applied_lsb) * 256.0)
                    .round()
                    .clamp(-512.0, 512.0) as i32;
                let acc_q8 = i32::from(self.sub_lsb_q8[o][i]) + rem_q8;
                if acc_q8 >= 128 {
                    self.weights[o][i] = (i32::from(self.weights[o][i]) + 1).clamp(-127, 127) as i8;
                    self.sub_lsb_q8[o][i] = (acc_q8 - 256).clamp(-255, 255) as i16;
                } else if acc_q8 <= -128 {
                    self.weights[o][i] = (i32::from(self.weights[o][i]) - 1).clamp(-127, 127) as i8;
                    self.sub_lsb_q8[o][i] = (acc_q8 + 256).clamp(-255, 255) as i16;
                } else {
                    self.sub_lsb_q8[o][i] = acc_q8 as i16;
                }
            }
        }

        (in_deltas, self.param_delta_l2(&before_w, &before_b))
    }

    /// Compute effective dequantized Frobenius L2 norm between previous and current `(W_q, b_q)`.
    pub fn param_delta_l2(&self, before_w: &[[i8; IN]; OUT], before_b: &[i32; OUT]) -> f32 {
        let mut sq = 0.0f32;
        for o in 0..OUT {
            let sw = self.weight_scales[o];
            for i in 0..IN {
                let dw = ((i32::from(self.weights[o][i]) - i32::from(before_w[o][i])) as f32) * sw;
                sq += dw * dw;
            }
            let sb = self.input_scale * sw;
            let db = ((i64::from(self.biases[o]) - i64::from(before_b[o])) as f32) * sb;
            sq += db * db;
        }
        sq.sqrt()
    }

    fn refresh_requantizers(&mut self) {
        self.inv_weight_scales = core::array::from_fn(|o| 1.0 / self.weight_scales[o].max(1e-5));
        self.requantizers = core::array::from_fn(|o| {
            build_requantizer(
                self.input_scale,
                self.weight_scales[o],
                self.output_scale,
                i32::from(self.output_zp),
                i32::from(self.qmin),
                i32::from(self.qmax),
            )
        });
    }

    pub fn snapshot(&self) -> QDenseSnapshot {
        QDenseSnapshot {
            weights: self.weights.iter().map(|r| r.to_vec()).collect(),
            biases: self.biases.to_vec(),
            weight_scales: self.weight_scales.to_vec(),
        }
    }

    pub fn restore(&mut self, snap: &QDenseSnapshot) {
        if snap.weights.len() == OUT
            && snap.weights.iter().all(|r| r.len() == IN)
            && snap.biases.len() == OUT
        {
            self.weights = core::array::from_fn(|o| core::array::from_fn(|i| snap.weights[o][i]));
            self.biases = core::array::from_fn(|o| snap.biases[o]);
            if snap.weight_scales.len() == OUT {
                self.weight_scales = core::array::from_fn(|o| snap.weight_scales[o].max(1e-4));
                self.refresh_requantizers();
            }
            self.sub_lsb_q8 = [[0; IN]; OUT];
        }
    }
}

/// Two-layer `int8` ReLU MLP (`IN -> HID (fused ReLU) -> OUT`) trained end-to-end on device
/// via [`QDensePerChannel`] Quantization-Aware Scaling and [`mask_clamped_deltas`].
#[derive(Clone, Debug)]
pub struct QTwoLayerMlp<const IN: usize, const HID: usize, const OUT: usize> {
    pub layer0: QDenseLayer<IN, HID>,
    pub layer1: QDenseLayer<HID, OUT>,
}

impl<const IN: usize, const HID: usize, const OUT: usize> QTwoLayerMlp<IN, HID, OUT> {
    pub fn from_col_major_priors(
        w0_in_hid: &[[f32; HID]; IN],
        b0: &[f32; HID],
        w1_hid_out: &[[f32; OUT]; HID],
        b1: &[f32; OUT],
        input_scale: f32,
        hidden_scale: f32,
        output_scale: f32,
    ) -> Self {
        let layer0 = QDenseLayer::from_col_major_priors(
            w0_in_hid,
            b0,
            input_scale,
            0,
            hidden_scale,
            0,
            true, // fused ReLU: qmin = 0, qmax = 127
        );
        let layer1 = QDenseLayer::from_col_major_priors(
            w1_hid_out,
            b1,
            hidden_scale,
            0,
            output_scale,
            0,
            false, // signed logits: qmin = -128, qmax = 127
        );
        Self { layer0, layer1 }
    }

    /// Execute `IN -> HID (int8 ReLU) -> OUT (int8 logits)` in pure integer arithmetic.
    /// Returns `(hidden_i8, logits_i8)`.
    #[inline]
    pub fn forward_i8(&self, input_i8: &[i8; IN]) -> ([i8; HID], [i8; OUT]) {
        let hid_i8 = self.layer0.forward_i8(input_i8);
        let out_i8 = self.layer1.forward_i8(&hid_i8);
        (hid_i8, out_i8)
    }

    /// Two-layer `int8` Quantization-Aware Scaling backprop using [`mask_clamped_deltas`] across
    /// the fused `qmin = 0` ReLU clamp.
    pub fn train_step(
        &mut self,
        input_i8: &[i8; IN],
        real_output_deltas: &[f32; OUT],
        lr: f32,
    ) -> f32 {
        let hid_i8 = self.layer0.forward_i8(input_i8);
        let (mut hid_deltas, d1) =
            self.layer1
                .backward_and_update(&hid_i8, real_output_deltas, lr, None);
        mask_clamped_deltas(&hid_i8, self.layer0.qmin, self.layer0.qmax, &mut hid_deltas);
        let (_, d0) = self
            .layer0
            .backward_and_update(input_i8, &hid_deltas, lr, None);
        (d0 * d0 + d1 * d1).sqrt()
    }
}

fn normalize_probs_in_place<const N: usize>(probs: &mut [f32; N]) -> bool {
    let sum: f32 = probs.iter().copied().sum();
    if sum > 1e-6 && sum.is_finite() {
        for p in probs.iter_mut() {
            *p /= sum;
        }
        true
    } else {
        false
    }
}
