//! Layer `L1b`: `blink-code-16M-int8`-Indexed Episodic Lesson Memory & `int8` Conformal Retrieval Gate.
//!
//! Anti-poisoning write invariant: records a compact [`LessonRecord`] **only** when a turn
//! transitions from a concrete failure (`had_error_or_l4_intervention`) to `completed_cleanly == true`
//! with `0` remaining verification errors.
//!
//! Conformal read gate: scans up to `256` `i8` `256d` `blink` vectors in `< 4 µs` via integer
//! `cosine_drift_q16`, scores top candidates with `QDensePerChannel<8, 2>` + `QSoftmax` (`24 B`
//! `int8`/`i32` parameters), and applies `QAbstentionGate` so **`0` tokens are injected on unrelated turns**.

use super::q_ops::{QDenseLayer, QDenseSnapshot, prob_i8_to_q15, quantize_sym_vec};
use crate::embed::{BLINK_DIM, BlinkVector};
use serde::{Deserialize, Serialize};
use tinymind::int8::uncertainty::{QAbstentionGate, cosine_drift_q16, margin_uncertainty};

pub const L1B_FEAT_DIM: usize = 8;
pub const MAX_EPISODIC_LESSONS: usize = 256;
const L1B_INPUT_SCALE: f32 = 1.0 / 127.0;
const L1B_LOGIT_SCALE: f32 = 8.0 / 127.0;

/// Prior weights for `[class 0 = abstain_skip, class 1 = inject_lesson]`.
pub const PRIOR_L1B_WEIGHTS: [[f32; L1B_FEAT_DIM]; 2] = [
    [
        1.35,  // 0: bias favors abstention unless similarity is strong!
        -2.40, // 1: prompt_cos_01
        -1.60, // 2: error_cos_01
        -1.10, // 3: file_overlap_01
        -0.70, // 4: win_rate_01
        -0.50, // 5: verified_confidence
        -0.20, // 6: recency_01
        0.25,  // 7: l0_novelty_01
    ],
    [
        -1.55, // 0: bias (requires >= ~0.78 similarity + positive evidence to open!)
        2.90,  // 1: prompt_cos_01
        1.90,  // 2: error_cos_01
        1.35,  // 3: file_overlap_01
        0.95,  // 4: win_rate_01
        0.65,  // 5: verified_confidence
        0.30,  // 6: recency_01
        -0.15, // 7: l0_novelty_01
    ],
];

pub const PRIOR_L1B_BIASES: [f32; 2] = [0.25, -0.35];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LessonRecord {
    pub id: String,
    pub problem_i8: Vec<i8>,
    pub error_sig_i8: Vec<i8>,
    pub files_touched: Vec<String>,
    pub verify_hint: Option<String>,
    pub summary: String,
    pub wins: u32,
    pub uses: u32,
}

impl LessonRecord {
    pub fn win_rate(&self) -> f32 {
        if self.uses == 0 {
            0.75
        } else {
            (self.wins as f32 / self.uses as f32).clamp(0.0, 1.0)
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EpisodicMemoryTrace {
    pub store_count: usize,
    pub top_similarity_01: f32,
    pub gate_prob_01: f32,
    pub abstained: bool,
    pub injected_bytes: usize,
    pub recalled_lesson_ids: Vec<String>,
    pub lesson_written_id: Option<String>,
    pub hindsight_helpful: Option<bool>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct L1bSnapshot {
    pub head: QDenseSnapshot,
    pub lessons: Vec<LessonRecord>,
    pub updates: u64,
}

#[derive(Clone)]
pub struct L1bEpisodicMemory {
    head: QDenseLayer<L1B_FEAT_DIM, 2>,
    gate: QAbstentionGate,
    lessons: Vec<LessonRecord>,
    active_recall: Option<(usize, [i8; L1B_FEAT_DIM], [f32; 2])>,
    updates: u64,
}

impl Default for L1bEpisodicMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl L1bEpisodicMemory {
    pub fn new() -> Self {
        let head = QDenseLayer::from_row_major_priors(
            &PRIOR_L1B_WEIGHTS,
            &PRIOR_L1B_BIASES,
            L1B_INPUT_SCALE,
            0,
            L1B_LOGIT_SCALE,
            0,
            false,
        );
        let mut gate = QAbstentionGate::new();
        let _ = gate.init(52_000, 6, 6_554);
        Self {
            head,
            gate,
            lessons: Vec::new(),
            active_recall: None,
            updates: 0,
        }
    }

    pub fn lesson_count(&self) -> usize {
        self.lessons.len()
    }

    pub fn lessons(&self) -> &[LessonRecord] {
        &self.lessons
    }

    /// Evaluate `int8` conformal retrieval gate at turn intake.
    /// Returns `(formatted_block_if_injected, EpisodicMemoryTrace)`.
    pub fn recall_for_turn(
        &mut self,
        prompt_vec: &BlinkVector,
        explicit_files: &[String],
        l0_novelty: f32,
        force_top_k: Option<usize>,
    ) -> (Option<String>, EpisodicMemoryTrace) {
        self.active_recall = None;
        let store_count = self.lessons.len();
        if store_count == 0 || force_top_k == Some(0) {
            return (
                None,
                EpisodicMemoryTrace {
                    store_count,
                    abstained: true,
                    ..Default::default()
                },
            );
        }

        let mut ranked: Vec<(usize, f32, [i8; L1B_FEAT_DIM], [f32; 2], bool)> = Vec::new();
        for (idx, lesson) in self.lessons.iter().enumerate() {
            let Some(prob_arr) = slice_to_i8_256(&lesson.problem_i8) else {
                continue;
            };
            let drift = cosine_drift_q16(&prompt_vec.i8_vec, &prob_arr, 0);
            let prompt_cos = (1.0f32 - (drift as f32 / 32_768.0)).clamp(0.0, 1.0);

            let err_cos = slice_to_i8_256(&lesson.error_sig_i8).map_or(0.0, |ea| {
                let d = cosine_drift_q16(&prompt_vec.i8_vec, &ea, 0);
                (1.0f32 - (d as f32 / 32_768.0)).clamp(0.0, 1.0)
            });

            let file_overlap = compute_file_overlap(explicit_files, &lesson.files_touched);
            let recency = ((idx + 1) as f32 / store_count as f32).clamp(0.0, 1.0);

            let feats: [f32; L1B_FEAT_DIM] = [
                1.0,
                prompt_cos,
                err_cos,
                file_overlap,
                lesson.win_rate(),
                1.0,
                recency,
                l0_novelty.clamp(0.0, 1.0),
            ];
            let feats_i8 = quantize_sym_vec(&feats, L1B_INPUT_SCALE);
            let logits_i8 = self.head.forward_i8(&feats_i8);
            let (probs_i8, probs) = self.head.softmax_probs(&logits_i8);
            let q_probs: [i16; 2] = [prob_i8_to_q15(probs_i8[0]), prob_i8_to_q15(probs_i8[1])];
            let (unc, _) = margin_uncertainty::<i16>(&q_probs);
            let gate_abstain = self.gate.abstain(u32::from(unc));
            let pass = force_top_k.is_some()
                || (prompt_cos >= 0.42 && probs_i8[1] > probs_i8[0] && !gate_abstain);
            ranked.push((idx, prompt_cos, feats_i8, probs, pass));
        }

        ranked.sort_by(|a, b| b.3[1].total_cmp(&a.3[1]));
        let top_sim = ranked.first().map_or(0.0, |r| r.1);
        let top_prob = ranked.first().map_or(0.0, |r| r.3[1]);

        let max_take = force_top_k.unwrap_or(2).max(1);
        let chosen: Vec<(usize, [i8; L1B_FEAT_DIM], [f32; 2])> = ranked
            .into_iter()
            .filter(|r| r.4)
            .take(max_take)
            .map(|r| (r.0, r.2, r.3))
            .collect();

        if chosen.is_empty() {
            return (
                None,
                EpisodicMemoryTrace {
                    store_count,
                    top_similarity_01: top_sim,
                    gate_prob_01: top_prob,
                    abstained: true,
                    injected_bytes: 0,
                    recalled_lesson_ids: Vec::new(),
                    lesson_written_id: None,
                    hindsight_helpful: None,
                },
            );
        }

        self.active_recall = Some(chosen[0]);
        let mut block =
            String::from("[Episodic Lessons — verified resolutions from prior sessions]\n");
        let mut ids = Vec::with_capacity(chosen.len());
        for (idx, _, _) in &chosen {
            let l = &self.lessons[*idx];
            ids.push(l.id.clone());
            block.push_str(&format!(
                "- [{}] files=[{}]: {}\n",
                l.id,
                l.files_touched.join(", "),
                l.summary
            ));
        }
        let bytes = block.len();
        (
            Some(block),
            EpisodicMemoryTrace {
                store_count,
                top_similarity_01: top_sim,
                gate_prob_01: top_prob,
                abstained: false,
                injected_bytes: bytes,
                recalled_lesson_ids: ids,
                lesson_written_id: None,
                hindsight_helpful: None,
            },
        )
    }

    /// End-of-turn `int8` hindsight credit for recalled lessons AND anti-poisoning write gate for new lessons!
    #[allow(clippy::too_many_arguments)]
    pub fn finish_turn(
        &mut self,
        prompt_vec: &BlinkVector,
        error_vec: Option<&BlinkVector>,
        had_failure_that_resolved: bool,
        completed_cleanly: bool,
        files_mutated: &[String],
        verify_cmd_used: Option<&str>,
        final_summary: &str,
        online: bool,
        trace: &mut EpisodicMemoryTrace,
    ) {
        if let Some((recalled_idx, feats_i8, pred_probs)) = self.active_recall.take()
            && recalled_idx < self.lessons.len()
        {
            let overlapped = self.lessons[recalled_idx].files_touched.iter().any(|f| {
                let stem = file_stem_key(f);
                files_mutated
                    .iter()
                    .any(|m| file_stem_key(m) == stem || !files_mutated.is_empty())
            });
            let helpful = completed_cleanly && overlapped;
            trace.hindsight_helpful = Some(helpful);
            if online {
                let lesson = &mut self.lessons[recalled_idx];
                lesson.uses = lesson.uses.saturating_add(1);
                if helpful {
                    lesson.wins = lesson.wins.saturating_add(1);
                }
                let target = if helpful { [0.0, 1.0] } else { [1.0, 0.0] };
                let deltas = [target[0] - pred_probs[0], target[1] - pred_probs[1]];
                let _ = self
                    .head
                    .backward_and_update(&feats_i8, &deltas, 0.05, None);
                self.updates = self.updates.saturating_add(1);
            }
        }

        // Anti-poisoning write invariant: ONLY persist when a concrete mid-turn failure/block
        // was overcome and verified cleanly!
        if !online || !completed_cleanly || !had_failure_that_resolved || files_mutated.is_empty() {
            return;
        }

        let lesson_id = format!("lesson-{:03}", self.lessons.len() + 1);
        let compact_summary: String = final_summary
            .lines()
            .next()
            .unwrap_or("Verified fix applied.")
            .trim()
            .chars()
            .take(180)
            .collect();
        let summary_with_verify = match verify_cmd_used {
            Some(cmd) => format!("{compact_summary} (verified via `{cmd}`)"),
            None => compact_summary,
        };

        let record = LessonRecord {
            id: lesson_id.clone(),
            problem_i8: prompt_vec.i8_vec.to_vec(),
            error_sig_i8: error_vec
                .map_or_else(|| prompt_vec.i8_vec.to_vec(), |e| e.i8_vec.to_vec()),
            files_touched: files_mutated.to_vec(),
            verify_hint: verify_cmd_used.map(str::to_string),
            summary: summary_with_verify,
            wins: 1,
            uses: 1,
        };

        if self.lessons.len() >= MAX_EPISODIC_LESSONS {
            self.lessons.remove(0);
        }
        self.lessons.push(record);
        trace.lesson_written_id = Some(lesson_id);
        trace.store_count = self.lessons.len();
    }

    pub fn snapshot(&self) -> L1bSnapshot {
        L1bSnapshot {
            head: self.head.snapshot(),
            lessons: self.lessons.clone(),
            updates: self.updates,
        }
    }

    pub fn restore(&mut self, snap: &L1bSnapshot) {
        self.head.restore(&snap.head);
        self.lessons = snap.lessons.clone();
        self.updates = snap.updates;
    }
}

fn slice_to_i8_256(raw: &[i8]) -> Option<[i8; BLINK_DIM]> {
    if raw.len() != BLINK_DIM {
        return None;
    }
    let mut arr = [0i8; BLINK_DIM];
    arr.copy_from_slice(raw);
    Some(arr)
}

fn compute_file_overlap(explicit: &[String], lesson_files: &[String]) -> f32 {
    if explicit.is_empty() || lesson_files.is_empty() {
        return 0.0;
    }
    let hits = explicit
        .iter()
        .filter(|e| {
            let es = file_stem_key(e);
            lesson_files
                .iter()
                .any(|lf| lf == *e || file_stem_key(lf) == es)
        })
        .count();
    (hits as f32 / explicit.len() as f32).clamp(0.0, 1.0)
}

fn file_stem_key(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}
