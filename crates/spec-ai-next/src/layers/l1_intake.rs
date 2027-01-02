//! Layer 1 (`L1`): `int8` Nonlinear Turn-Intake Gate & 53-Repo Calibrated Graph Salience Head.
//!
//! Uses a 2-layer `tinymind::int8` MLP (`QDensePerChannel<20, 16>` fused ReLU ->
//! `QDensePerChannel<16, 4>` + 256-entry `sigmoid_lut`) to express nonlinear feature conjunctions
//! (such as *"zero explicit file paths AND high semantic complexity -> MUST activate Repo-Graph
//! recall"*, whereas *"explicit file paths named AND low novelty -> keep Repo-Graph dormant at 0 cost"*).
//!
//! When Gate 0 opens, candidate repository files are scored by `QDensePerChannel<10, 2>` + `QSoftmax`
//! initialized with the 53-repo cross-validated salience weights.

use super::l0_perception::L0PerceptionOut;
use super::q_ops::{QDenseLayer, QDenseSnapshot, QTwoLayerMlp, quantize_sym_vec};
use serde::{Deserialize, Serialize};

pub const L1_IN_DIM: usize = 20;
pub const L1_HID_DIM: usize = 16;
pub const L1_OUT_GATES: usize = 4;
pub const REPO_SALIENCE_DIM: usize = 10;

const L1_INPUT_SCALE: f32 = 1.0 / 127.0;
const L1_HIDDEN_SCALE: f32 = 4.0 / 127.0;
const L1_LOGIT_SCALE: f32 = 8.0 / 127.0;
const SALIENCE_INPUT_SCALE: f32 = 3.5 / 127.0;
const SALIENCE_LOGIT_SCALE: f32 = 10.0 / 127.0;

/// Named indices into `L1`'s 20d turn-intake feature vector.
pub mod feat {
    pub const BIAS_UNIT: usize = 0;
    pub const NOVELTY_01: usize = 1;
    pub const ARCH_READ_AUDIT: usize = 2;
    pub const ARCH_LOCAL_FIX: usize = 3;
    pub const ARCH_DEEP_DEBUG: usize = 4;
    pub const ARCH_MULTI_REFACTOR: usize = 5;
    pub const EXPLICIT_FILE_COUNT_NORM: usize = 6;
    pub const ZERO_EXPLICIT_FILES: usize = 7;
    pub const PROMPT_BYTES_LOG: usize = 8;
    pub const SYMBOL_MENTIONS_NORM: usize = 9;
    pub const IS_MULTI_FILE_PROMPT: usize = 10;
    pub const IS_READ_ONLY_PROMPT: usize = 11;
    pub const HAS_ERROR_TRACE_IN_PROMPT: usize = 12;
    pub const HISTORY_TURNS_NORM: usize = 13;
    pub const IS_USER_CORRECTION: usize = 14;
    pub const WORKTREE_FILES_LOG: usize = 15;
    pub const SUPERVISOR_AVAILABLE: usize = 16;
    pub const BUDGET_FRACTION: usize = 17;
    pub const DELEGATION_IS_WORKER: usize = 18;
    pub const RESERVED_PAD: usize = 19;
}

/// 53-repo 5-fold CV calibrated salience weights for `[Repo Graph]` file reranking:
/// `[bm25_z, blink_glob_z, blink_chunk_z, rrf_local, exact_path_hit,
///   basename_hit, touch_norm, recency_decay, path_depth, test_mismatch]`.
pub const CALIBRATED_REPO_SALIENCE_WEIGHTS: [[f32; REPO_SALIENCE_DIM]; 2] = [
    [0.0; REPO_SALIENCE_DIM],
    [
        1.0977, // 0: bm25_z
        0.1939, // 1: blink_glob_z
        0.1250, // 2: blink_decl_z
        1.5963, // 3: rrf_local
        1.2060, // 4: exact_path_hit
        1.6959, // 5: basename_hit
        1.6136, // 6: touch_norm
        0.9109, // 7: recency_decay
        0.9224, // 8: path_depth
        0.0000, // 9: test_mismatch (0.0 for coding tasks)
    ],
];

pub const CALIBRATED_REPO_SALIENCE_BIASES: [f32; 2] = [0.0, -0.85];

/// Prompt structural cues extracted deterministically in `< 1 µs`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PromptStructureSummary {
    pub explicit_files: Vec<String>,
    pub symbol_mentions: usize,
    pub is_read_only: bool,
    pub has_error_trace: bool,
    pub is_correction: bool,
    pub byte_len: usize,
}

/// Decision emitted by `L1IntakeLayer` before Step 0 prompt assembly.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct L1IntakeDecision {
    /// Dequantized `[0, 1]` `sigmoid_lut` outputs: `[repo_graph, episodic_k, arm_fanout, start_high_tier]`.
    pub gates: [f32; L1_OUT_GATES],
    /// Number of `[Repo Graph]` hubs to inject (`0` = completely dormant, `5..=8` when open).
    pub repo_graph_top_k: usize,
    /// Number of prior episodic turns to include (`0..=12`).
    pub episodic_turns_k: usize,
    /// Whether parallel worker fan-out should be armed for this turn.
    pub arm_fan_out: bool,
    /// Whether Step 0 already exhibits deep diagnostic complexity.
    pub step0_deep_hint: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct L1Snapshot {
    pub layer0: QDenseSnapshot,
    pub layer1: QDenseSnapshot,
    pub salience: QDenseSnapshot,
    pub updates: u64,
}

#[derive(Clone)]
pub struct L1IntakeLayer {
    mlp: QTwoLayerMlp<L1_IN_DIM, L1_HID_DIM, L1_OUT_GATES>,
    repo_salience: QDenseLayer<REPO_SALIENCE_DIM, 2>,
    updates: u64,
}

impl Default for L1IntakeLayer {
    fn default() -> Self {
        Self::new()
    }
}

impl L1IntakeLayer {
    /// Initialize `L1` with calibrated `int8` conjunction neurons and 53-repo `int8` salience weights.
    pub fn new() -> Self {
        let mut w0 = [[0.0f32; L1_HID_DIM]; L1_IN_DIM];
        let mut b0 = [0.0f32; L1_HID_DIM];

        // H0: Pathless non-trivial query -> needs Repo Graph entrypoints!
        w0[feat::ZERO_EXPLICIT_FILES][0] = 1.60;
        w0[feat::PROMPT_BYTES_LOG][0] = 1.20;
        w0[feat::SYMBOL_MENTIONS_NORM][0] = 0.90;
        w0[feat::ARCH_DEEP_DEBUG][0] = 0.80;
        w0[feat::IS_READ_ONLY_PROMPT][0] = -0.50;
        w0[feat::DELEGATION_IS_WORKER][0] = -2.50;
        b0[0] = -1.35;

        // H1: Multi-file unfamiliar refactor
        w0[feat::IS_MULTI_FILE_PROMPT][1] = 1.50;
        w0[feat::NOVELTY_01][1] = 0.90;
        w0[feat::ARCH_MULTI_REFACTOR][1] = 1.10;
        w0[feat::DELEGATION_IS_WORKER][1] = -2.00;
        b0[1] = -0.90;

        // H2: Active error trace / user correction / deep debug
        w0[feat::HAS_ERROR_TRACE_IN_PROMPT][2] = 1.60;
        w0[feat::IS_USER_CORRECTION][2] = 1.40;
        w0[feat::ARCH_DEEP_DEBUG][2] = 1.20;
        w0[feat::NOVELTY_01][2] = 0.50;
        b0[2] = -0.75;

        // H3: Narrow explicit-file read/fix suppressor (keeps Repo Graph dormant!)
        w0[feat::EXPLICIT_FILE_COUNT_NORM][3] = 1.40;
        w0[feat::IS_READ_ONLY_PROMPT][3] = 1.10;
        w0[feat::ARCH_READ_AUDIT][3] = 0.90;
        w0[feat::ZERO_EXPLICIT_FILES][3] = -2.00;
        w0[feat::IS_MULTI_FILE_PROMPT][3] = -1.60;
        b0[3] = -0.20;

        // H4: Episodic memory recall demand
        w0[feat::HISTORY_TURNS_NORM][4] = 2.00;
        w0[feat::IS_USER_CORRECTION][4] = 1.50;
        w0[feat::NOVELTY_01][4] = 0.40;
        b0[4] = -0.30;

        // H5: Supervisor parallel fan-out readiness
        w0[feat::IS_MULTI_FILE_PROMPT][5] = 1.80;
        w0[feat::EXPLICIT_FILE_COUNT_NORM][5] = 1.10;
        w0[feat::SUPERVISOR_AVAILABLE][5] = 1.50;
        w0[feat::ARCH_MULTI_REFACTOR][5] = 1.00;
        w0[feat::IS_READ_ONLY_PROMPT][5] = -1.40;
        w0[feat::DELEGATION_IS_WORKER][5] = -3.00;
        b0[5] = -2.10;

        let mut w1 = [[0.0f32; L1_OUT_GATES]; L1_HID_DIM];
        w1[0][0] = 2.40;
        w1[1][0] = 1.80;
        w1[2][0] = 1.50;
        w1[3][0] = -2.20;

        w1[4][1] = 2.20;
        w1[2][1] = 0.80;

        w1[5][2] = 2.60;
        w1[1][2] = 0.80;

        w1[2][3] = 2.30;
        w1[0][3] = 0.25;
        w1[3][3] = -1.80;

        let b1 = [-0.65, -0.40, -0.80, -1.15];

        let mlp = QTwoLayerMlp::from_col_major_priors(
            &w0,
            &b0,
            &w1,
            &b1,
            L1_INPUT_SCALE,
            L1_HIDDEN_SCALE,
            L1_LOGIT_SCALE,
        );
        let repo_salience = QDenseLayer::from_row_major_priors(
            &CALIBRATED_REPO_SALIENCE_WEIGHTS,
            &CALIBRATED_REPO_SALIENCE_BIASES,
            SALIENCE_INPUT_SCALE,
            0,
            SALIENCE_LOGIT_SCALE,
            0,
            false,
        );

        Self {
            mlp,
            repo_salience,
            updates: 0,
        }
    }

    pub fn build_features(
        l0: &L0PerceptionOut,
        prompt: &PromptStructureSummary,
        history_turns: usize,
        worktree_file_count: usize,
        supervisor_available: bool,
        is_worker: bool,
    ) -> [f32; L1_IN_DIM] {
        let lexical_probs = [
            f32::from(u8::from(prompt.is_read_only)),
            f32::from(u8::from(prompt.has_error_trace)),
            f32::from(u8::from(prompt.is_correction)),
        ];
        Self::build_features_with_probes(
            l0,
            prompt,
            lexical_probs,
            history_turns,
            worktree_file_count,
            supervisor_available,
            is_worker,
        )
    }

    pub fn build_features_with_probes(
        l0: &L0PerceptionOut,
        prompt: &PromptStructureSummary,
        probe_probs: [f32; 3],
        history_turns: usize,
        worktree_file_count: usize,
        supervisor_available: bool,
        is_worker: bool,
    ) -> [f32; L1_IN_DIM] {
        let mut x = [0.0f32; L1_IN_DIM];
        x[feat::BIAS_UNIT] = 1.0;
        x[feat::NOVELTY_01] = l0.novelty_01.clamp(0.0, 1.0);
        x[feat::ARCH_READ_AUDIT] = l0.archetype_probs[0];
        x[feat::ARCH_LOCAL_FIX] = l0.archetype_probs[1];
        x[feat::ARCH_DEEP_DEBUG] = l0.archetype_probs[2];
        x[feat::ARCH_MULTI_REFACTOR] = l0.archetype_probs[3];

        let file_count = prompt.explicit_files.len();
        x[feat::EXPLICIT_FILE_COUNT_NORM] = log_norm(file_count, 10.0);
        x[feat::ZERO_EXPLICIT_FILES] = if file_count == 0 { 1.0 } else { 0.0 };
        x[feat::PROMPT_BYTES_LOG] = log_norm(prompt.byte_len, 4_000.0);
        x[feat::SYMBOL_MENTIONS_NORM] = log_norm(prompt.symbol_mentions, 12.0);
        x[feat::IS_MULTI_FILE_PROMPT] = if file_count >= 4 { 1.0 } else { 0.0 };
        x[feat::IS_READ_ONLY_PROMPT] = probe_probs[0].clamp(0.0, 1.0);
        x[feat::HAS_ERROR_TRACE_IN_PROMPT] = probe_probs[1].clamp(0.0, 1.0);
        x[feat::HISTORY_TURNS_NORM] = log_norm(history_turns, 16.0);
        x[feat::IS_USER_CORRECTION] = probe_probs[2].clamp(0.0, 1.0);
        x[feat::WORKTREE_FILES_LOG] = log_norm(worktree_file_count, 500.0);
        x[feat::SUPERVISOR_AVAILABLE] = f32::from(u8::from(supervisor_available));
        x[feat::BUDGET_FRACTION] = 1.0;
        x[feat::DELEGATION_IS_WORKER] = f32::from(u8::from(is_worker));
        x
    }

    pub fn evaluate(&mut self, features: &[f32; L1_IN_DIM], is_worker: bool) -> L1IntakeDecision {
        let x_i8 = quantize_sym_vec(features, L1_INPUT_SCALE);
        let (_, logits_i8) = self.mlp.forward_i8(&x_i8);
        let (_, gates) = self.mlp.layer1.sigmoid_probs(&logits_i8);

        let repo_graph_top_k = if is_worker || gates[0] < 0.50 {
            0
        } else if gates[0] >= 0.80 {
            8
        } else {
            5
        };
        let episodic_turns_k = if is_worker || gates[1] < 0.35 {
            0
        } else {
            ((gates[1] * 12.0).round() as usize).clamp(2, 12)
        };
        let arm_fan_out = !is_worker && gates[2] >= 0.50;
        let step0_deep_hint = gates[3] >= 0.55;

        L1IntakeDecision {
            gates,
            repo_graph_top_k,
            episodic_turns_k,
            arm_fan_out,
            step0_deep_hint,
        }
    }

    /// Score a candidate repository file's 10d salience vector (`P(useful) ∈ [0, 1]`) via `int8` `QSoftmax`.
    pub fn score_repo_hub(&self, salience_features: &[f32; REPO_SALIENCE_DIM]) -> f32 {
        let x_i8 = quantize_sym_vec(salience_features, SALIENCE_INPUT_SCALE);
        let logits_i8 = self.repo_salience.forward_i8(&x_i8);
        let (_, probs) = self.repo_salience.softmax_probs(&logits_i8);
        probs[1]
    }

    /// Online end-of-turn `int8` Quantization-Aware Scaling feedback for `L1`'s conjunction MLP.
    pub fn train_intake_feedback(
        &mut self,
        intake_features: &[f32; L1_IN_DIM],
        target_gates: &[f32; L1_OUT_GATES],
    ) {
        let x_i8 = quantize_sym_vec(intake_features, L1_INPUT_SCALE);
        let (_, logits_i8) = self.mlp.forward_i8(&x_i8);
        let (_, pred_gates) = self.mlp.layer1.sigmoid_probs(&logits_i8);
        let deltas: [f32; L1_OUT_GATES] =
            core::array::from_fn(|k| target_gates[k].clamp(0.0, 1.0) - pred_gates[k]);
        let _ = self.mlp.train_step(&x_i8, &deltas, 0.015);
        self.updates = self.updates.saturating_add(1);
    }

    pub fn train_repo_salience(
        &mut self,
        salience_features: &[f32; REPO_SALIENCE_DIM],
        used: bool,
    ) {
        let x_i8 = quantize_sym_vec(salience_features, SALIENCE_INPUT_SCALE);
        let logits_i8 = self.repo_salience.forward_i8(&x_i8);
        let (_, probs) = self.repo_salience.softmax_probs(&logits_i8);
        let target = if used { [0.0, 1.0] } else { [1.0, 0.0] };
        let deltas = [target[0] - probs[0], target[1] - probs[1]];
        let _ = self
            .repo_salience
            .backward_and_update(&x_i8, &deltas, 0.05, None);
        self.updates = self.updates.saturating_add(1);
    }

    pub fn snapshot(&self) -> L1Snapshot {
        L1Snapshot {
            layer0: self.mlp.layer0.snapshot(),
            layer1: self.mlp.layer1.snapshot(),
            salience: self.repo_salience.snapshot(),
            updates: self.updates,
        }
    }

    pub fn restore(&mut self, snap: &L1Snapshot) {
        self.mlp.layer0.restore(&snap.layer0);
        self.mlp.layer1.restore(&snap.layer1);
        self.repo_salience.restore(&snap.salience);
        self.updates = snap.updates;
    }
}

/// Extract explicit paths, identifier symbols, read-only intent, and error cues in `< 1 µs`.
pub fn analyze_prompt_structure(
    input: &str,
    previous_user_input: Option<&str>,
) -> PromptStructureSummary {
    let mut explicit_files = Vec::new();
    let mut symbol_mentions = 0usize;
    let lower = input.to_ascii_lowercase();

    for line in input.lines() {
        let trimmed = line.trim();
        let line_low = trimmed.to_ascii_lowercase();
        if line_low.starts_with("workspace root:")
            || line_low.starts_with("repo root:")
            || line_low.starts_with("working directory:")
        {
            continue;
        }
        for raw in trimmed.split_whitespace() {
            if raw.contains('`') {
                symbol_mentions += 1;
            }
            let clean = raw.trim_matches(|c: char| {
                matches!(
                    c,
                    '`' | '\''
                        | '"'
                        | '('
                        | ')'
                        | '['
                        | ']'
                        | '{'
                        | '}'
                        | ','
                        | ';'
                        | ':'
                        | '.'
                        | '?'
                        | '!'
                )
            });
            if clean.len() < 3
                || clean.starts_with("http://")
                || clean.starts_with("https://")
                || clean.starts_with("/tmp/")
                || clean.starts_with("/var/folders/")
            {
                continue;
            }
            let has_code_ext = [
                ".rs", ".py", ".ts", ".tsx", ".js", ".go", ".toml", ".yaml", ".yml", ".json",
                ".sql", ".md", ".sh", ".c", ".h", ".cpp", ".kt", ".java", ".html", ".css",
            ]
            .iter()
            .any(|ext| clean.ends_with(ext));
            let looks_like_rel_path =
                clean.contains('/') && !clean.starts_with("//") && !clean.contains("://");
            if (has_code_ext || looks_like_rel_path)
                && !explicit_files
                    .iter()
                    .any(|existing: &String| existing.eq_ignore_ascii_case(clean))
            {
                explicit_files.push(clean.to_string());
            } else if clean.contains("::") || (clean.contains('_') && clean.len() >= 5) {
                symbol_mentions += 1;
            }
        }
    }

    let is_read_only = (lower.contains("read-only")
        || lower.contains("do not modify")
        || lower.contains("without modifying")
        || lower.starts_with("find every")
        || lower.starts_with("list all")
        || lower.starts_with("explain "))
        && !lower.contains("fix ")
        && !lower.contains("implement ")
        && !lower.contains("refactor ");

    let has_error_trace = lower.contains("traceback (most recent call last)")
        || lower.contains("error[e")
        || lower.contains("panicked at")
        || lower.contains("assertionerror")
        || lower.contains("failed (");

    let is_correction = previous_user_input.is_some_and(|prev| {
        prev.trim().eq_ignore_ascii_case(input.trim())
            || [
                "no,",
                "that's wrong",
                "that is wrong",
                "try again",
                "still failing",
            ]
            .iter()
            .any(|p| lower.trim_start().starts_with(p))
    });

    PromptStructureSummary {
        explicit_files,
        symbol_mentions,
        is_read_only,
        has_error_trace,
        is_correction,
        byte_len: input.len(),
    }
}

pub(crate) fn log_norm(count: usize, saturation: f32) -> f32 {
    if count == 0 || saturation <= 0.0 {
        return 0.0;
    }
    ((1.0 + count as f32).ln() / (1.0 + saturation).ln()).clamp(0.0, 1.0)
}
