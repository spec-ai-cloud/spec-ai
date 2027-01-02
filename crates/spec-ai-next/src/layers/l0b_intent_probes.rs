//! Layer `L0b`: Learned `int8` `blink` Multi-Label Intent Probes (`QDensePerChannel<72, 3>` +
//! 256-entry `sigmoid_lut` + `PrototypeHead<Q16_16, 256, 2>` fixed-point semantic contrast).
//!
//! Replaces brittle boolean substring flags (`is_read_only`, `has_error_trace`, `is_correction`)
//! feeding Layer `L1` with continuous `[0.0, 1.0]` intent probabilities in `< 1 µs` (`228 B` `int8`
//! head weights), feeding `BlinkVector::i8_pool64` directly into slots `0..64` and self-supervising
//! online via Quantization-Aware Scaling (`tinymind::int8::train`).

use super::q_ops::{QDenseLayer, QDenseSnapshot, blink_i8_to_q16};
use crate::embed::{BLINK_DIM, BLINK_POOL_DIM, BlinkVector, TextEmbedder};
use serde::{Deserialize, Serialize};
use tinymind::Q16_16;
use tinymind::head::{HeadLoss, PrototypeHead};
use tinymind::int8::calibration::quantize;

pub const L0B_IN_DIM: usize = BLINK_POOL_DIM + 8; // 64 int8 pooled blink + 8 int8 semantic/structural cues = 72
pub const L0B_PROBES: usize = 3; // [read_only, diagnostic_symptom, user_correction]
const L0B_INPUT_SCALE: f32 = 1.5 / 127.0;
const L0B_LOGIT_SCALE: f32 = 8.0 / 127.0;

pub mod p_idx {
    pub const READ_ONLY: usize = 0;
    pub const DIAGNOSTIC: usize = 1;
    pub const CORRECTION: usize = 2;
}

/// Multi-label Binary Cross-Entropy loss helper (`delta[k] = target[k] - sigmoid(logit[k])`).
pub struct BinaryCrossEntropyLoss;

impl BinaryCrossEntropyLoss {
    #[inline]
    pub fn sigmoid(z: f32) -> f32 {
        1.0 / (1.0 + (-z.clamp(-20.0, 20.0)).exp())
    }

    pub fn probabilities<const N: usize>(logits: &[f32; N]) -> [f32; N] {
        core::array::from_fn(|k| Self::sigmoid(logits[k]))
    }
}

impl HeadLoss<f32> for BinaryCrossEntropyLoss {
    fn output_deltas<const N: usize>(logits: &[f32; N], targets: &[f32; N]) -> [f32; N] {
        core::array::from_fn(|k| targets[k] - Self::sigmoid(logits[k]))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct L0bProbeOut {
    pub p_read_only: f32,
    pub p_diagnostic_symptom: f32,
    pub p_user_correction: f32,
    /// Legacy lexical flags retained strictly for telemetry comparison & disagreement tripwires.
    pub lexical_flags: [bool; L0B_PROBES],
    /// Absolute delta `|probe_prob - lexical_flag|` per intent channel.
    pub lexical_deltas: [f32; L0B_PROBES],
}

impl Default for L0bProbeOut {
    fn default() -> Self {
        Self {
            p_read_only: 0.0,
            p_diagnostic_symptom: 0.0,
            p_user_correction: 0.0,
            lexical_flags: [false; L0B_PROBES],
            lexical_deltas: [0.0; L0B_PROBES],
        }
    }
}

impl L0bProbeOut {
    pub const fn probs(&self) -> [f32; L0B_PROBES] {
        [
            self.p_read_only,
            self.p_diagnostic_symptom,
            self.p_user_correction,
        ]
    }

    pub fn max_lexical_disagreement(&self) -> f32 {
        self.lexical_deltas.into_iter().fold(0.0f32, f32::max)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct L0bSnapshot {
    pub head: QDenseSnapshot,
    pub updates: u64,
}

pub struct L0bIntentProbeLayer {
    head: QDenseLayer<L0B_IN_DIM, L0B_PROBES>,
    ro_proto: PrototypeHead<Q16_16, BLINK_DIM, 2>,
    diag_proto: PrototypeHead<Q16_16, BLINK_DIM, 2>,
    corr_proto: PrototypeHead<Q16_16, BLINK_DIM, 2>,
    seeded_model_id: Option<String>,
    last_features_i8: [i8; L0B_IN_DIM],
    last_probs: [f32; L0B_PROBES],
    updates: u64,
}

impl Default for L0bIntentProbeLayer {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for L0bIntentProbeLayer {
    fn clone(&self) -> Self {
        let mut out = Self::new();
        out.restore(&self.snapshot());
        out
    }
}

impl L0bIntentProbeLayer {
    pub fn new() -> Self {
        let mut w = [[0.0f32; L0B_IN_DIM]; L0B_PROBES];
        // Slots 64..72 (on int8 grid scale 1.5 / 127.0):
        // 64: ro_proto_margin, 65: diag_proto_margin, 66: corr_proto_margin,
        // 67: stack_frame_density, 68: code_block_density, 69: interrogative_cue,
        // 70: prev_prompt_cos, 71: action_vs_nonmut_contrast
        w[p_idx::READ_ONLY][64] = 3.20;
        w[p_idx::READ_ONLY][69] = 1.35;
        w[p_idx::READ_ONLY][71] = -2.90;

        w[p_idx::DIAGNOSTIC][65] = 1.85;
        w[p_idx::DIAGNOSTIC][67] = 3.60;
        w[p_idx::DIAGNOSTIC][68] = 1.15;

        w[p_idx::CORRECTION][66] = 3.10;
        w[p_idx::CORRECTION][70] = 2.40;

        let b = [-0.65, -1.65, -1.55];
        let head = QDenseLayer::from_row_major_priors(
            &w,
            &b,
            L0B_INPUT_SCALE,
            0,
            L0B_LOGIT_SCALE,
            0,
            false,
        );

        Self {
            head,
            ro_proto: PrototypeHead::new(),
            diag_proto: PrototypeHead::new(),
            corr_proto: PrototypeHead::new(),
            seeded_model_id: None,
            last_features_i8: [0; L0B_IN_DIM],
            last_probs: [0.5; L0B_PROBES],
            updates: 0,
        }
    }

    pub fn ensure_seeded(&mut self, embedder: &dyn TextEmbedder) {
        let mid = embedder.model_id();
        if self.seeded_model_id.as_deref() == Some(mid) {
            return;
        }
        self.ro_proto.clear();
        self.diag_proto.clear();
        self.corr_proto.clear();

        for pos_ro in [
            "read-only audit inspect module explain how functions work do not modify hands off files",
            "walk me through the control flow summarize public api without changing or editing code",
            "list the structs and explain what calls this handler leave workspace untouched",
            "answer my question about this file only no edits no writes",
        ] {
            let q16 = blink_i8_to_q16(&embedder.embed(pos_ro).i8_vec);
            self.ro_proto.learn(&q16, 1);
        }
        for neg_ro in [
            "fix the bug update implementation edit file and run verification tests",
            "refactor the read-only replica router and add retry logic to replica.rs",
            "implement the missing parser method write unit tests and bump version constant",
            "patch the off-by-one boundary condition and modify the handler",
        ] {
            let q16 = blink_i8_to_q16(&embedder.embed(neg_ro).i8_vec);
            self.ro_proto.learn(&q16, 0);
        }

        for pos_diag in [
            "thread panicked at assertion failed stack backtrace compiler error E0308 mismatched types",
            "traceback most recent call last segfault exit code 101 test suite failing",
            "build broken unresolved import borrow checker error at src/lib.rs:42:13",
        ] {
            let q16 = blink_i8_to_q16(&embedder.embed(pos_diag).i8_vec);
            self.diag_proto.learn(&q16, 1);
        }
        for neg_diag in [
            "bump the version constant across modules and format cleanly",
            "walk through the public functions in auth.rs and summarize signatures",
            "add a helper method to format timestamps in iso8601",
            "diagnose why token bucket refills overflow across modules and fix the boundary bug",
        ] {
            let q16 = blink_i8_to_q16(&embedder.embed(neg_diag).i8_vec);
            self.diag_proto.learn(&q16, 0);
        }

        for pos_corr in [
            "no that broke the boundary case revert your last edit and fix it properly",
            "still failing you missed the edge case we just talked about try again",
            "that is wrong you modified the wrong function undo that change",
        ] {
            let q16 = blink_i8_to_q16(&embedder.embed(pos_corr).i8_vec);
            self.corr_proto.learn(&q16, 1);
        }
        for neg_corr in [
            "implement token bucket rate limiting in src/quota.rs",
            "inspect src/auth.rs and list all public functions",
            "update default cache ttl from 60 to 300 seconds",
        ] {
            let q16 = blink_i8_to_q16(&embedder.embed(neg_corr).i8_vec);
            self.corr_proto.learn(&q16, 0);
        }

        self.seeded_model_id = Some(mid.to_string());
    }

    pub fn evaluate(
        &mut self,
        embedder: &dyn TextEmbedder,
        prompt_text: &str,
        prompt_vec: &BlinkVector,
        prev_prompt_vec: Option<&BlinkVector>,
        lexical_flags: [bool; L0B_PROBES],
    ) -> L0bProbeOut {
        self.ensure_seeded(embedder);
        let x_i8 = self.build_features_i8(prompt_text, prompt_vec, prev_prompt_vec);
        self.last_features_i8 = x_i8;

        let logits_i8 = self.head.forward_i8(&x_i8);
        let (_, probs) = self.head.sigmoid_probs(&logits_i8);
        self.last_probs = probs;

        let lexical_deltas = core::array::from_fn(|k| {
            let lex = f32::from(u8::from(lexical_flags[k]));
            (probs[k] - lex).abs()
        });

        L0bProbeOut {
            p_read_only: probs[p_idx::READ_ONLY],
            p_diagnostic_symptom: probs[p_idx::DIAGNOSTIC],
            p_user_correction: probs[p_idx::CORRECTION],
            lexical_flags,
            lexical_deltas,
        }
    }

    /// Online `int8` Quantization-Aware Scaling hindsight update at turn end from observed tool mutations.
    pub fn train_hindsight(
        &mut self,
        observed_read_only: bool,
        observed_diagnostic: bool,
        observed_correction: bool,
        lr: f32,
    ) {
        let rate = lr.clamp(0.0, 0.15);
        if rate <= 1e-6 {
            return;
        }
        let targets = [
            f32::from(u8::from(observed_read_only)),
            f32::from(u8::from(observed_diagnostic)),
            f32::from(u8::from(observed_correction)),
        ];
        let deltas: [f32; L0B_PROBES] = core::array::from_fn(|k| targets[k] - self.last_probs[k]);
        let _ = self
            .head
            .backward_and_update(&self.last_features_i8, &deltas, rate, None);
        self.updates = self.updates.saturating_add(1);
    }

    fn build_features_i8(
        &self,
        prompt_text: &str,
        prompt_vec: &BlinkVector,
        prev_prompt_vec: Option<&BlinkVector>,
    ) -> [i8; L0B_IN_DIM] {
        let mut x_i8 = [0i8; L0B_IN_DIM];
        // Slots 0..64: direct integer rescale of BlinkVector::i8_pool64 ([-1.0, 1.0] -> [-1.5, 1.5] grid: * 2/3 ≈ * 85 >> 7).
        for (i, &q) in prompt_vec.i8_pool64.iter().enumerate() {
            x_i8[i] = ((i32::from(q) * 85) >> 7).clamp(-127, 127) as i8;
        }

        let q16_vec = blink_i8_to_q16(&prompt_vec.i8_vec);
        let prev_cos = prev_prompt_vec.map_or(-0.25, |prev| {
            let drift = prompt_vec.cosine_drift_q16(prev);
            (1.0f32 - (drift as f32 / 32_768.0)).clamp(-1.0, 1.0)
        });
        let cues = [
            prototype_margin_q16(&self.ro_proto, &q16_vec),
            prototype_margin_q16(&self.diag_proto, &q16_vec),
            prototype_margin_q16(&self.corr_proto, &q16_vec),
            compute_stack_frame_density(prompt_text),
            compute_code_block_density(prompt_text),
            compute_interrogative_score(prompt_text),
            prev_cos,
            compute_mutation_vs_nonmut_contrast(prompt_text),
        ];
        for (offset, &val) in cues.iter().enumerate() {
            x_i8[BLINK_POOL_DIM + offset] = quantize(val, L0B_INPUT_SCALE, 0, -127, 127);
        }
        x_i8
    }

    pub fn snapshot(&self) -> L0bSnapshot {
        L0bSnapshot {
            head: self.head.snapshot(),
            updates: self.updates,
        }
    }

    pub fn restore(&mut self, snap: &L0bSnapshot) {
        self.head.restore(&snap.head);
        self.updates = snap.updates;
    }
}

fn prototype_margin_q16(
    proto: &PrototypeHead<Q16_16, BLINK_DIM, 2>,
    vec: &[Q16_16; BLINK_DIM],
) -> f32 {
    let Some(d_neg) = proto.distance(vec, 0) else {
        return 0.0;
    };
    let Some(d_pos) = proto.distance(vec, 1) else {
        return 0.0;
    };
    let diff = (d_neg.raw() - d_pos.raw()) as f32 / 65_536.0;
    (diff * 2.2).clamp(-1.5, 1.5)
}

fn compute_stack_frame_density(text: &str) -> f32 {
    let mut hits = 0usize;
    for tok in text.split_whitespace() {
        let has_file_line = tok.split_once(':').is_some_and(|(lhs, rhs)| {
            lhs.contains('.') && rhs.chars().next().is_some_and(|c| c.is_ascii_digit())
        });
        let has_hex_addr = tok.starts_with("0x") && tok.len() >= 6;
        let has_err_bracket = tok.starts_with("error[") || tok.starts_with("E0");
        if has_file_line || has_hex_addr || has_err_bracket {
            hits += 1;
        }
    }
    (hits as f32 * 0.65).clamp(0.0, 1.5)
}

fn compute_code_block_density(text: &str) -> f32 {
    let fences = text.matches("```").count();
    let multi_lines = text.lines().count();
    let score = (fences as f32 * 0.35) + if multi_lines >= 5 { 0.5 } else { 0.0 };
    score.clamp(0.0, 1.2)
}

fn compute_interrogative_score(text: &str) -> f32 {
    let trimmed = text.trim();
    let q_marks = trimmed.matches('?').count();
    if q_marks > 0 {
        (0.65 + (q_marks as f32 * 0.20)).clamp(0.0, 1.2)
    } else {
        0.0
    }
}

/// Structural action-polarity contrast resolving domain false-friends (e.g. "Refactor the read-only replica"
/// vs. "Walk me through `quota.rs`, hands off the files").
fn compute_mutation_vs_nonmut_contrast(text: &str) -> f32 {
    let low = text.to_ascii_lowercase();
    let first_clause: String = low.chars().take(96).collect();
    let mut score = 0.0f32;

    let starts_imperative_edit = [
        "refactor ",
        "implement ",
        "fix ",
        "patch ",
        "update ",
        "bump ",
        "raise ",
        "add ",
        "replace ",
        "rewrite ",
        "modify ",
    ]
    .iter()
    .any(|v| first_clause.trim_start().starts_with(v) || low.contains(&format!("and {v}")));

    if starts_imperative_edit {
        score += 1.0;
    }

    let has_hands_off_constraint = [
        "without changing",
        "without modifying",
        "without editing",
        "do not modify",
        "do not edit",
        "don't modify",
        "don't change",
        "hands off",
        "no edits",
        "no writes",
        "leave files untouched",
        "leave workspace untouched",
        "walk me through",
        "read-only audit",
        "audit only",
    ]
    .iter()
    .any(|p| low.contains(p));

    if has_hands_off_constraint {
        score -= 1.25;
    }
    score.clamp(-1.5, 1.5)
}
