//! Layer `L6`: Sawtooth Prefix-Aware Working-Memory Compaction & `int8` Tool-Output Salience.
//!
//! Preserves 100% provider KV prefix-cache hits between fold epochs by keeping
//! `[System .. Checkpoint_k]` immutable until context utilization or `L2` stall hazard
//! crosses a sawtooth fold inflection point. At a fold epoch, candidate historical
//! `ChatMessage::Tool` payloads (outside the 2 most recent protected steps) are scored by
//! `tinymind::int8::QDensePerChannel<10, 2>` + `QSoftmax` (`28 B` `int8`/`i32` parameters):
//! low-salience outputs are replaced in-place by deterministic structured `[L6_FOLDED ...]`
//! digests, and hindsight false-eviction detection trains `L6` online via Quantization-Aware
//! Scaling whenever an evicted file is re-read.

use super::q_ops::{QDenseLayer, QDenseSnapshot, prob_i8_to_q15, quantize_sym_vec};
use crate::embed::{BlinkVector, TextEmbedder};
use crate::transport::ChatMessage;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use tinymind::int8::uncertainty::{QAbstentionGate, margin_uncertainty};

pub const L6_FEAT_DIM: usize = 10;
pub const L6_FOLDED_PREFIX: &str = "[L6_FOLDED ";
const L6_INPUT_SCALE: f32 = 1.0 / 127.0;
const L6_LOGIT_SCALE: f32 = 8.0 / 127.0;

pub mod f6 {
    pub const BIAS_UNIT: usize = 0;
    pub const AGE_STEPS_NORM: usize = 1;
    pub const BYTE_SHARE_OF_CTX: usize = 2;
    pub const BLINK_COS_TO_PROMPT: usize = 3;
    pub const BLINK_COS_TO_ERROR: usize = 4;
    pub const FILE_MUTATED_SINCE_READ: usize = 5;
    pub const WAS_DEDUP_OR_BLOCKED: usize = 6;
    pub const IS_VERIFY_OUTPUT: usize = 7;
    pub const REFERENCED_IN_RECENT_EDIT: usize = 8;
    pub const L2_STALL_HAZARD: usize = 9;
}

/// Prior weights for `[class 0 = fold, class 1 = retain_verbatim]`.
pub const PRIOR_L6_WEIGHTS: [[f32; L6_FEAT_DIM]; 2] = [
    [
        -0.25, // 0: bias
        1.45,  // 1: older messages favor folding
        1.65,  // 2: huge byte share favors folding
        -1.10, // 3: high cosine to active prompt resists folding
        -1.30, // 4: high cosine to latest error resists folding
        1.85,  // 5: stale read superseded by later mutation strongly folds
        2.10,  // 6: L4 deduplicated/blocked stub strongly folds
        0.35,  // 7: old bulk verify logs fold once superseded
        -1.50, // 8: actively edited target resists folding
        0.45,  // 9: high stall hazard clears old noise
    ],
    [
        0.35,  // 0: bias (retain by default when young/small)
        -1.25, // 1: age
        -1.15, // 2: byte share
        1.35,  // 3: prompt relevance
        1.55,  // 4: error relevance
        -1.75, // 5: stale pre-mutation read
        -1.95, // 6: L4 dedup/block
        -0.20, // 7: verify log
        1.65,  // 8: active edit reference
        -0.25, // 9: stall hazard
    ],
];

pub const PRIOR_L6_BIASES: [f32; 2] = [-0.15, 0.20];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct L6CandidateScore {
    pub message_index: usize,
    pub tool_call_id: String,
    pub tool_name: String,
    pub target_path: Option<String>,
    pub bytes_before: usize,
    pub retain_prob: f32,
    pub folded: bool,
    pub features: [f32; L6_FEAT_DIM],
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct L6FoldTrace {
    pub fold_epoch: u32,
    pub triggered: bool,
    pub trigger_reason: Option<String>,
    pub bytes_before: usize,
    pub bytes_after: usize,
    pub bytes_reclaimed: usize,
    pub folded_count: usize,
    pub candidate_scores: Vec<L6CandidateScore>,
    pub false_eviction_rereads: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct L6Snapshot {
    pub head: QDenseSnapshot,
    pub updates: u64,
    pub total_folds: u64,
    pub total_false_evictions: u64,
}

#[derive(Debug, Clone)]
struct FoldedRecord {
    features_i8: [i8; L6_FEAT_DIM],
    file_mut_epoch_at_fold: u64,
    penalized: bool,
}

/// Dedicated debugger context passed to [`debug_l6_tripwire`].
#[derive(Debug)]
pub struct L6DebugTripwireView<'a> {
    pub step_index: usize,
    pub reason: &'a str,
    pub trace: &'a L6FoldTrace,
}

#[inline(never)]
pub fn debug_l6_tripwire(view: &L6DebugTripwireView<'_>) {
    std::hint::black_box(view);
}

#[derive(Clone)]
pub struct L6SalienceCompactor {
    head: QDenseLayer<L6_FEAT_DIM, 2>,
    gate: QAbstentionGate,
    fold_epoch: u32,
    last_fold_step: Option<usize>,
    mutation_epoch: u64,
    /// Tracks `path -> mutation_epoch` when a file was last mutated.
    path_mutated_epoch: HashMap<String, u64>,
    /// Tracks `call_id -> (path, mutation_epoch)` when a file was read.
    call_read_epoch: HashMap<String, (String, u64)>,
    /// Tracks folded file reads in the current turn to detect hindsight false-eviction re-reads.
    folded_paths: HashMap<String, FoldedRecord>,
    turn_false_evictions: u32,
    updates: u64,
    total_folds: u64,
    total_false_evictions: u64,
}

impl Default for L6SalienceCompactor {
    fn default() -> Self {
        Self::new()
    }
}

impl L6SalienceCompactor {
    pub fn new() -> Self {
        let head = QDenseLayer::from_row_major_priors(
            &PRIOR_L6_WEIGHTS,
            &PRIOR_L6_BIASES,
            L6_INPUT_SCALE,
            0,
            L6_LOGIT_SCALE,
            0,
            false,
        );
        let mut gate = QAbstentionGate::new();
        let _ = gate.init(56_000, 6, 6_554);
        Self {
            head,
            gate,
            fold_epoch: 0,
            last_fold_step: None,
            mutation_epoch: 0,
            path_mutated_epoch: HashMap::new(),
            call_read_epoch: HashMap::new(),
            folded_paths: HashMap::new(),
            turn_false_evictions: 0,
            updates: 0,
            total_folds: 0,
            total_false_evictions: 0,
        }
    }

    pub fn reset_turn(&mut self) {
        self.fold_epoch = 0;
        self.last_fold_step = None;
        self.mutation_epoch = 0;
        self.path_mutated_epoch.clear();
        self.call_read_epoch.clear();
        self.folded_paths.clear();
        self.turn_false_evictions = 0;
    }

    /// Record tool execution metadata and detect any hindsight false-eviction re-read!
    /// Returns `Some(path)` if `path` was re-read in the same mutation epoch after being folded.
    pub fn observe_tool_outcome(
        &mut self,
        call_id: &str,
        files_read: &[String],
        files_mutated: &[String],
        online: bool,
    ) -> Option<String> {
        let mut false_evict_path = None;
        for r in files_read {
            let file_ep = self.path_mutated_epoch.get(r).copied().unwrap_or(0);
            self.call_read_epoch
                .insert(call_id.to_string(), (r.clone(), file_ep));
            if let Some(rec) = self.folded_paths.get_mut(r)
                && rec.file_mut_epoch_at_fold == file_ep
                && !rec.penalized
            {
                rec.penalized = true;
                self.turn_false_evictions = self.turn_false_evictions.saturating_add(1);
                self.total_false_evictions = self.total_false_evictions.saturating_add(1);
                if online {
                    let logits_i8 = self.head.forward_i8(&rec.features_i8);
                    let (_, probs) = self.head.softmax_probs(&logits_i8);
                    let deltas = [0.0 - probs[0], 1.0 - probs[1]];
                    let _ = self
                        .head
                        .backward_and_update(&rec.features_i8, &deltas, 0.08, None);
                    self.updates = self.updates.saturating_add(1);
                }
                false_evict_path = Some(r.clone());
            }
        }
        if !files_mutated.is_empty() {
            self.mutation_epoch = self.mutation_epoch.saturating_add(1);
            for m in files_mutated {
                self.path_mutated_epoch
                    .insert(m.clone(), self.mutation_epoch);
            }
        }
        false_evict_path
    }

    /// End-of-turn hindsight confirmation: folded records that were NEVER re-read on a clean turn
    /// reinforce `fold (class 0)` gently via `int8` Quantization-Aware Scaling.
    pub fn finish_turn_hindsight(&mut self, completed_cleanly: bool, online: bool) {
        if !completed_cleanly || !online {
            return;
        }
        let unpenalized: Vec<[i8; L6_FEAT_DIM]> = self
            .folded_paths
            .values()
            .filter(|r| !r.penalized)
            .map(|r| r.features_i8)
            .collect();
        for feats_i8 in unpenalized {
            let logits_i8 = self.head.forward_i8(&feats_i8);
            let (_, probs) = self.head.softmax_probs(&logits_i8);
            let deltas = [1.0 - probs[0], 0.0 - probs[1]];
            let _ = self
                .head
                .backward_and_update(&feats_i8, &deltas, 0.02, None);
            self.updates = self.updates.saturating_add(1);
        }
    }

    /// Sawtooth compaction check before Step `step_index`.
    #[allow(clippy::too_many_arguments)]
    pub fn maybe_compact(
        &mut self,
        step_index: usize,
        messages: &mut [ChatMessage],
        max_context_bytes: usize,
        prompt_vec: &BlinkVector,
        latest_error_vec: Option<&BlinkVector>,
        recently_mutated: &HashSet<String>,
        l2_stall_hazard: f32,
        embedder: &dyn TextEmbedder,
        min_fold_bytes_override: Option<usize>,
    ) -> L6FoldTrace {
        let total_bytes: usize = messages.iter().map(ChatMessage::approx_bytes).sum();
        let tool_bytes: usize = messages
            .iter()
            .filter_map(|m| match m {
                ChatMessage::Tool { content, .. } if !content.starts_with(L6_FOLDED_PREFIX) => {
                    Some(content.len())
                },
                _ => None,
            })
            .sum();

        let cooldown_ok = self
            .last_fold_step
            .is_none_or(|prev| step_index >= prev.saturating_add(3));
        let byte_trigger =
            min_fold_bytes_override.unwrap_or_else(|| (max_context_bytes * 55 / 100).max(12_000));
        let hazard_byte_trigger = (byte_trigger * 65) / 100;

        let trigger_reason = if !cooldown_ok || messages.len() < 6 {
            None
        } else if tool_bytes >= byte_trigger {
            Some(format!("sawtooth_tool_bytes({tool_bytes}>={byte_trigger})"))
        } else if tool_bytes >= hazard_byte_trigger && l2_stall_hazard >= 0.55 {
            Some(format!(
                "sawtooth_stall_hazard({l2_stall_hazard:.2},bytes={tool_bytes})"
            ))
        } else {
            None
        };

        let Some(reason) = trigger_reason else {
            return L6FoldTrace {
                fold_epoch: self.fold_epoch,
                triggered: false,
                trigger_reason: None,
                bytes_before: total_bytes,
                bytes_after: total_bytes,
                bytes_reclaimed: 0,
                folded_count: 0,
                candidate_scores: Vec::new(),
                false_eviction_rereads: self.turn_false_evictions,
            };
        };

        let protected_tail_start = messages.len().saturating_sub(4);
        let denom_bytes = total_bytes.max(1) as f32;
        let mut candidate_scores = Vec::new();
        let mut folded_count = 0usize;

        for (msg_idx, msg) in messages
            .iter_mut()
            .enumerate()
            .take(protected_tail_start)
            .skip(2)
        {
            let ChatMessage::Tool {
                tool_call_id,
                name,
                content,
            } = msg
            else {
                continue;
            };
            if content.starts_with(L6_FOLDED_PREFIX) || content.len() < 160 {
                continue;
            }

            let target_path = self
                .call_read_epoch
                .get(tool_call_id)
                .map(|(p, _)| p.clone());
            let read_ep = self
                .call_read_epoch
                .get(tool_call_id)
                .map_or(0, |(_, ep)| *ep);
            let mutated_since = target_path
                .as_ref()
                .and_then(|p| self.path_mutated_epoch.get(p))
                .is_some_and(|&m_ep| m_ep > read_ep);
            let active_edit_ref = target_path
                .as_ref()
                .is_some_and(|p| recently_mutated.contains(p));

            let sample_slice = &content[..content.floor_char_boundary(content.len().min(768))];
            let msg_vec = embedder.embed(sample_slice);
            let prompt_cos =
                (1.0f32 - (msg_vec.cosine_drift_q16(prompt_vec) as f32 / 32_768.0)).clamp(0.0, 1.0);
            let err_cos = latest_error_vec.map_or(0.0, |ev| {
                (1.0f32 - (msg_vec.cosine_drift_q16(ev) as f32 / 32_768.0)).clamp(0.0, 1.0)
            });

            let age_norm = ((protected_tail_start.saturating_sub(msg_idx)) as f32
                / protected_tail_start.max(1) as f32)
                .clamp(0.0, 1.0);
            let byte_share = (content.len() as f32 / denom_bytes).clamp(0.0, 1.0);
            let was_dedup =
                content.starts_with("[L4_DEDUPLICATED]") || content.starts_with("L4_GATE_BLOCKED:");
            let is_verify = name == "shell"
                && (content.contains("error[")
                    || content.contains("test result:")
                    || content.contains("exit_code"));

            let feats: [f32; L6_FEAT_DIM] = [
                1.0,
                age_norm,
                byte_share,
                prompt_cos,
                err_cos,
                f32::from(u8::from(mutated_since)),
                f32::from(u8::from(was_dedup)),
                f32::from(u8::from(is_verify)),
                f32::from(u8::from(active_edit_ref)),
                l2_stall_hazard.clamp(0.0, 1.0),
            ];
            let feats_i8 = quantize_sym_vec(&feats, L6_INPUT_SCALE);
            let logits_i8 = self.head.forward_i8(&feats_i8);
            let (probs_i8, probs) = self.head.softmax_probs(&logits_i8);
            let retain_prob = probs[1];
            let q_probs: [i16; 2] = [prob_i8_to_q15(probs_i8[0]), prob_i8_to_q15(probs_i8[1])];
            let (unc, _) = margin_uncertainty::<i16>(&q_probs);
            let abstain_keep = self.gate.abstain(u32::from(unc));

            let should_fold = probs_i8[0] > probs_i8[1] && !abstain_keep;
            let before_len = content.len();
            if should_fold {
                let stub = build_folded_stub(name, target_path.as_deref(), content);
                *content = stub;
                folded_count += 1;
                if let Some(ref p) = target_path {
                    let f_ep = self.path_mutated_epoch.get(p).copied().unwrap_or(0);
                    self.folded_paths.insert(
                        p.clone(),
                        FoldedRecord {
                            features_i8: feats_i8,
                            file_mut_epoch_at_fold: f_ep,
                            penalized: false,
                        },
                    );
                }
            }

            candidate_scores.push(L6CandidateScore {
                message_index: msg_idx,
                tool_call_id: tool_call_id.clone(),
                tool_name: name.clone(),
                target_path,
                bytes_before: before_len,
                retain_prob,
                folded: should_fold,
                features: feats,
            });
        }

        let after_bytes: usize = messages.iter().map(ChatMessage::approx_bytes).sum();
        if folded_count > 0 {
            self.fold_epoch = self.fold_epoch.saturating_add(1);
            self.last_fold_step = Some(step_index);
            self.total_folds = self.total_folds.saturating_add(1);
        }

        L6FoldTrace {
            fold_epoch: self.fold_epoch,
            triggered: folded_count > 0,
            trigger_reason: (folded_count > 0).then_some(reason),
            bytes_before: total_bytes,
            bytes_after: after_bytes,
            bytes_reclaimed: total_bytes.saturating_sub(after_bytes),
            folded_count,
            candidate_scores,
            false_eviction_rereads: self.turn_false_evictions,
        }
    }

    /// Force an aggressive sliding-window truncation on EVERY step (used strictly by
    /// `ControlArm::SlidingWindowEveryStep` to measure KV prefix-cache destruction).
    pub fn force_sliding_window_drop(
        messages: &mut [ChatMessage],
        keep_recent_tools: usize,
    ) -> usize {
        let mut tool_indices: Vec<usize> = messages
            .iter()
            .enumerate()
            .filter_map(|(idx, m)| match m {
                ChatMessage::Tool { content, .. } if !content.starts_with(L6_FOLDED_PREFIX) => {
                    Some(idx)
                },
                _ => None,
            })
            .collect();
        if tool_indices.len() <= keep_recent_tools {
            return 0;
        }
        let drop_count = tool_indices.len() - keep_recent_tools;
        tool_indices.truncate(drop_count);
        for idx in tool_indices {
            if let ChatMessage::Tool { name, content, .. } = &mut messages[idx] {
                *content = build_folded_stub(name, None, content);
            }
        }
        drop_count
    }

    pub fn snapshot(&self) -> L6Snapshot {
        L6Snapshot {
            head: self.head.snapshot(),
            updates: self.updates,
            total_folds: self.total_folds,
            total_false_evictions: self.total_false_evictions,
        }
    }

    pub fn restore(&mut self, snap: &L6Snapshot) {
        self.head.restore(&snap.head);
        self.updates = snap.updates;
        self.total_folds = snap.total_folds;
        self.total_false_evictions = snap.total_false_evictions;
    }
}

/// `CodeComp` (`arXiv:2604.10235v1`) + `StepKV` (`arXiv:2609.22158v2`) structural skeleton digest:
/// retains declaration signatures (`fn`, `struct`, `enum`, `trait`, `impl`, `const`, `type`, `def`, `class`)
/// and diagnostic spans (`error`, `-->`, `FAIL`, `panicked at`, `assert`) so call-site & type continuity
/// survives aggressive KV working-memory folding without forcing false-eviction re-reads.
fn build_folded_stub(tool_name: &str, path: Option<&str>, raw: &str) -> String {
    let hash_hex = blake3::hash(raw.as_bytes()).to_hex();
    let short_hash = &hash_hex.as_str()[..12];
    let lines_total = raw.lines().count();
    let anchors: Vec<&str> = raw
        .lines()
        .map(str::trim)
        .filter(|l| {
            l.starts_with("error")
                || l.starts_with("--> ")
                || l.starts_with("FAIL")
                || l.contains("panicked at")
                || l.starts_with("assert")
                || l.starts_with("pub fn ")
                || l.starts_with("fn ")
                || l.starts_with("pub async fn ")
                || l.starts_with("async fn ")
                || l.starts_with("pub struct ")
                || l.starts_with("struct ")
                || l.starts_with("pub enum ")
                || l.starts_with("enum ")
                || l.starts_with("pub trait ")
                || l.starts_with("trait ")
                || l.starts_with("impl ")
                || l.starts_with("impl<")
                || l.starts_with("pub const ")
                || l.starts_with("pub type ")
                || l.starts_with("def ")
                || l.starts_with("class ")
        })
        .take(5)
        .collect();
    let key_note = if anchors.is_empty() {
        raw.lines()
            .next()
            .unwrap_or("")
            .trim()
            .chars()
            .take(88)
            .collect::<String>()
    } else {
        anchors
            .join(" | ")
            .replace('"', "'")
            .chars()
            .take(240)
            .collect::<String>()
    };
    let path_attr = path.unwrap_or("-");
    format!(
        "{L6_FOLDED_PREFIX}tool={tool_name} path={path_attr} lines={lines_total} blake3={short_hash} skeleton=\"{key_note}\"]"
    )
}
