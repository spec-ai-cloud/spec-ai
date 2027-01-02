//! Layer 4 (`L4`): Compile-Time Verified `QGbdt` Semantic Tool-Loop & Risk Gate.
//!
//! Runs in `~25 ns` (pure integer threshold splits, zero float) between LLM `tool_calls`
//! and actual OS/filesystem execution. Uses `blink` `cosine_drift_q16` to catch **semantic**
//! search and shell retry loops even when the LLM tweaks flags, ordering, or whitespace
//! (which bypassed exact JSON-hash guards in legacy `spec-ai-core`).

use crate::embed::BlinkVector;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use tinymind::tree::{QGbdt, QTreeNode};

pub const L4_FEATURES: usize = 12;
pub const L4_CLASSES: usize = 3; // 0: Allow, 1: DeduplicateCached, 2: BlockAndSteer
const L4_TREES: usize = 6;
const L4_NODES: usize = 26;
const RECENT_CALL_WINDOW: usize = 16;

/// Quantized `i8` feature indices (`[-100, 100]` scale) fed into `TOOL_GATE_GBDT`.
pub mod tf {
    pub const UNCHANGED_FILE_LEDGER_HIT: usize = 0; // +100 if file_read matches unchanged ledger
    pub const EMPTY_REQUIRED_INPUT: usize = 1; // +100 if rg/search missing pattern/query
    pub const IS_SEARCH_TOOL: usize = 2; // +100 for rg/grep/search
    pub const IS_SHELL_TOOL: usize = 3; // +100 for shell
    pub const IS_MUTATION_TOOL: usize = 4; // +100 for file_edit/file_write/jobs:apply
    pub const MIN_BLINK_DRIFT_SAME_TOOL: usize = 5; // 0..100 (0 = identical, 100 = orthogonal/none)
    pub const SEMANTIC_REPEAT_COUNT: usize = 6; // 0..100 (count * 25 of near-identical calls since last edit)
    pub const IDENTICAL_FAIL_STREAK: usize = 7; // 0..100 (count * 50 of failing calls with low drift)
    pub const FILES_MUTATED_SINCE_MATCH: usize = 8; // +100 if any file mutated since matching call
    pub const PATH_ESCAPES_WORKSPACE: usize = 9; // +100 if relative path escapes workspace root
    pub const SHELL_DISALLOWED: usize = 10; // +100 if shell invoked when allow_shell == false
    pub const WORKER_SPAWN_AT_DEPTH: usize = 11; // +100 if delegation_depth > 0 calls jobs
}

const fn split(feature: usize, threshold: i8, left: i16, right: i16) -> QTreeNode<i8> {
    QTreeNode {
        feature: feature as i16,
        threshold,
        left,
        right,
        leaf_value: 0,
    }
}

const fn leaf(value: i32) -> QTreeNode<i8> {
    QTreeNode {
        feature: -1,
        threshold: 0,
        left: -1,
        right: -1,
        leaf_value: value,
    }
}

/// Compile-time verified `QGbdt` node pool scoring `[Allow, DeduplicateCached, BlockAndSteer]`.
static TOOL_GATE_NODES: [QTreeNode<i8>; L4_NODES] = [
    // Tree 0 (root 0, class 2 = BlockAndSteer): Hard safety/schema blocks
    // (path escape, disallowed shell, recursive worker spawn, or empty search pattern).
    split(tf::PATH_ESCAPES_WORKSPACE, 50, 1, 6), // 0
    split(tf::SHELL_DISALLOWED, 50, 2, 6),       // 1
    split(tf::WORKER_SPAWN_AT_DEPTH, 50, 3, 6),  // 2
    split(tf::EMPTY_REQUIRED_INPUT, 50, 5, 6),   // 3
    leaf(0),                                     // 4 (unused pad)
    leaf(0),                                     // 5 -> safe on hard invariants
    leaf(500),                                   // 6 -> hard block (+500 to class 2)
    // Tree 1 (root 7, class 1 = DeduplicateCached): Unchanged file_read ledger hit.
    split(tf::UNCHANGED_FILE_LEDGER_HIT, 50, 8, 9), // 7
    leaf(0),                                        // 8
    leaf(350),                                      // 9 -> deduplicate (+350 to class 1)
    // Tree 2 (root 10, class 2 = BlockAndSteer): Semantic search loop detector!
    // Fires when IS_SEARCH_TOOL > 50 AND FILES_MUTATED_SINCE_MATCH <= 50
    // AND MIN_BLINK_DRIFT_SAME_TOOL <= 18 (cosine_sim >= ~0.82) AND SEMANTIC_REPEAT_COUNT >= 25.
    split(tf::IS_SEARCH_TOOL, 50, 14, 11),            // 10
    split(tf::FILES_MUTATED_SINCE_MATCH, 50, 12, 14), // 11 (<=50 means NO mutation since!)
    split(tf::MIN_BLINK_DRIFT_SAME_TOOL, 18, 13, 14), // 12 (<=18 means semantically near-identical!)
    split(tf::SEMANTIC_REPEAT_COUNT, 20, 14, 15),     // 13 (>=25 means already ran once!)
    leaf(0),                                          // 14
    leaf(320),                                        // 15 -> semantic search loop block!
    // Tree 3 (root 16, class 2 = BlockAndSteer): Repeated failing edit/shell call without progress.
    // Fires when IDENTICAL_FAIL_STREAK >= 45 (1+ prior identical/near-identical failure & <=12 drift).
    split(tf::IDENTICAL_FAIL_STREAK, 45, 18, 17), // 16
    split(tf::MIN_BLINK_DRIFT_SAME_TOOL, 12, 19, 18), // 17
    leaf(0),                                      // 18
    leaf(340),                                    // 19 -> repeated failing call block!
    // Tree 4 (root 20, class 0 = Allow): Baseline allow score when no violation is active.
    split(tf::EMPTY_REQUIRED_INPUT, 50, 21, 22), // 20
    leaf(150),                                   // 21 -> baseline +150 Allow
    leaf(0),                                     // 22
    // Tree 5 (root 23, class 0 = Allow): Mutation freshness bonus (fresh search after edit).
    split(tf::FILES_MUTATED_SINCE_MATCH, 50, 24, 25), // 23
    leaf(0),                                          // 24
    leaf(120),                                        // 25 -> +120 Allow after mutation
];

static TREE_ROOTS: [i16; L4_TREES] = [0, 7, 10, 16, 20, 23];
static TREE_CLASSES: [i16; L4_TREES] = [2, 1, 2, 2, 0, 0];
static BASE_SCORES: [i32; L4_CLASSES] = [50, 0, 0];

pub const TOOL_GATE_GBDT: QGbdt<'static, i8, L4_TREES, L4_CLASSES, L4_NODES, L4_FEATURES> = QGbdt {
    nodes: &TOOL_GATE_NODES,
    tree_root: &TREE_ROOTS,
    tree_class: &TREE_CLASSES,
    base_score: Some(&BASE_SCORES),
};

// Compile-time formal pool/index/class validation via `tinymind::tree::QGbdt::is_valid`.
const _: () = assert!(TOOL_GATE_GBDT.is_valid());

/// Decision returned by `L4ToolGate` before executing a proposed tool call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum ToolGateVerdict {
    Allow,
    DeduplicateCached { prior_call_id: String, path: String },
    BlockAndSteer { reason: String },
}

/// Auditable per-tool-call `L4` evaluation trace stored in `StepControlFrame`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct L4ToolGateTrace {
    pub tool_name: String,
    pub features_i8: [i8; L4_FEATURES],
    pub class_scores: [i32; L4_CLASSES],
    pub min_blink_drift_q16: u32,
    pub verdict: ToolGateVerdict,
}

#[derive(Debug, Clone)]
struct HistoricalToolCall {
    tool_name: String,
    sig_vec: BlinkVector,
    mutation_epoch: u64,
    succeeded: bool,
    failed_target: Option<u64>,
}

// A single space in old_string can decide whether an edit applies. Blink can
// give both snippets the same vector. Keep a small, turn-local fingerprint.
fn file_target(tool: &str, args: &serde_json::Value) -> Option<u64> {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut hash = DefaultHasher::new();
    match tool {
        "file_edit" => (args.get("path"), args.get("old_string")).hash(&mut hash),
        // A failed directory read must not suppress a subsequent valid file read.
        "file_read" => file_read_cache_key(args).hash(&mut hash),
        _ => return None,
    }
    Some(hash.finish())
}

/// Per-turn stateful tool-boundary tracker feeding `TOOL_GATE_GBDT`.
#[derive(Debug, Clone, Default)]
pub struct L4ToolGate {
    mutation_epoch: u64,
    unchanged_reads: HashMap<String, (String, u64)>,
    history: VecDeque<HistoricalToolCall>,
}

impl L4ToolGate {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset_turn(&mut self) {
        self.mutation_epoch = 0;
        self.unchanged_reads.clear();
        self.history.clear();
    }

    /// Evaluate a candidate tool call against `TOOL_GATE_GBDT` in `~25 ns` (post-`blink` signature).
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_call(
        &self,
        tool_name: &str,
        args: &serde_json::Value,
        sig_vec: &BlinkVector,
        path_escapes_workspace: bool,
        allow_shell: bool,
        delegation_depth: usize,
    ) -> L4ToolGateTrace {
        let mut x = [0i8; L4_FEATURES];

        let is_search = matches!(tool_name, "rg" | "grep" | "search");
        let is_shell = matches!(tool_name, "shell" | "bash");
        let is_mutation = matches!(tool_name, "file_edit" | "file_write")
            || (tool_name == "jobs"
                && args
                    .get("action")
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|a| matches!(a, "apply_artifact" | "apply_artifacts")));

        x[tf::IS_SEARCH_TOOL] = if is_search { 100 } else { 0 };
        x[tf::IS_SHELL_TOOL] = if is_shell { 100 } else { 0 };
        x[tf::IS_MUTATION_TOOL] = if is_mutation { 100 } else { 0 };
        x[tf::PATH_ESCAPES_WORKSPACE] = if path_escapes_workspace { 100 } else { 0 };
        x[tf::SHELL_DISALLOWED] = if is_shell && !allow_shell { 100 } else { 0 };
        x[tf::WORKER_SPAWN_AT_DEPTH] = if tool_name == "jobs" && delegation_depth > 0 {
            100
        } else {
            0
        };

        let empty_required = (tool_name == "rg"
            && !args
                .get("files")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false)
            && args
                .get("pattern")
                .and_then(serde_json::Value::as_str)
                .is_none_or(|s| s.trim().is_empty()))
            || (tool_name == "search"
                && args
                    .get("query")
                    .and_then(serde_json::Value::as_str)
                    .is_none_or(|s| s.trim().is_empty()));
        x[tf::EMPTY_REQUIRED_INPUT] = if empty_required { 100 } else { 0 };

        // Check unchanged file_read ledger (only full-file or identical-range key).
        let read_key = if tool_name == "file_read" {
            file_read_cache_key(args)
        } else {
            None
        };
        let cached_hit = read_key
            .as_ref()
            .and_then(|k| self.unchanged_reads.get(k))
            .filter(|(_, epoch)| *epoch == self.mutation_epoch);
        x[tf::UNCHANGED_FILE_LEDGER_HIT] = if cached_hit.is_some() { 100 } else { 0 };

        // Compute semantic `blink` cosine drift against historical calls of the same tool.
        let mut min_drift_q16 = 32_768u32;
        let mut semantic_repeats = 0usize;
        let mut fail_streak = 0usize;
        let mut mutated_since_nearest = false;

        let target = file_target(tool_name, args);
        for past in self.history.iter().rev() {
            if past.tool_name != tool_name {
                continue;
            }
            let drift_q16 = sig_vec.cosine_drift_q16(&past.sig_vec);
            if drift_q16 < min_drift_q16 {
                min_drift_q16 = drift_q16;
                mutated_since_nearest = past.mutation_epoch < self.mutation_epoch;
            }
            // `drift_q16 <= 6000` corresponds to cosine similarity >= ~0.82.
            if drift_q16 <= 6_000 && past.mutation_epoch == self.mutation_epoch {
                semantic_repeats += 1;
                if !past.succeeded && past.failed_target == target {
                    fail_streak += 1;
                }
            }
        }

        // Map `drift_q16 ∈ [0, 32768]` onto `0..=100` (`6000 / 32768 * 100 ≈ 18`).
        let drift_scaled = ((min_drift_q16.min(32_768) * 100) / 32_768) as i8;
        x[tf::MIN_BLINK_DRIFT_SAME_TOOL] = drift_scaled;
        x[tf::SEMANTIC_REPEAT_COUNT] = (semantic_repeats.saturating_mul(25)).min(100) as i8;
        x[tf::IDENTICAL_FAIL_STREAK] = (fail_streak.saturating_mul(50)).min(100) as i8;
        x[tf::FILES_MUTATED_SINCE_MATCH] = if mutated_since_nearest { 100 } else { 0 };

        let class_scores = TOOL_GATE_GBDT.forward(&x);
        let winning_class = class_scores
            .iter()
            .enumerate()
            .max_by_key(|&(_, &sc)| sc)
            .map(|(idx, _)| idx)
            .unwrap_or(0);

        let verdict = match winning_class {
            1 => {
                let (prior_id, _) = cached_hit.cloned().unwrap_or_default();
                let path = args
                    .get("path")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .to_string();
                ToolGateVerdict::DeduplicateCached {
                    prior_call_id: prior_id,
                    path,
                }
            },
            2 => {
                let reason = if path_escapes_workspace {
                    if self.mutation_epoch > 0 {
                        format!(
                            "L4_GATE_BLOCKED: Tool '{tool_name}' path escapes the workspace root. Requested workspace edits are already applied; conclude your turn unless an in-workspace file still needs editing."
                        )
                    } else {
                        format!(
                            "L4_GATE_BLOCKED: Tool '{tool_name}' path escapes the workspace root. Use workspace-relative paths only."
                        )
                    }
                } else if is_shell && !allow_shell {
                    "L4_GATE_BLOCKED: Shell execution is disabled by configuration for this run."
                        .to_string()
                } else if tool_name == "jobs" && delegation_depth > 0 {
                    "L4_GATE_BLOCKED: Delegated workers (depth > 0) cannot spawn recursive child jobs."
                        .to_string()
                } else if empty_required {
                    format!(
                        "L4_GATE_BLOCKED: '{tool_name}' requires a non-empty 'pattern' (or set 'files: true' to list files)."
                    )
                } else if fail_streak > 0 {
                    format!(
                        "L4_GATE_BLOCKED: Near-identical '{tool_name}' call already failed (blink drift={min_drift_q16}/32768). Inspect target state with `file_read` or change strategy instead of repeating."
                    )
                } else if self.mutation_epoch > 0 {
                    format!(
                        "L4_GATE_BLOCKED: Semantic search loop detected on '{tool_name}' (blink cosine drift={min_drift_q16}/32768). Workspace edits have already been applied; do not repeat searches—finish with a concise summary if the requested change is complete."
                    )
                } else {
                    format!(
                        "L4_GATE_BLOCKED: Semantic search loop detected on '{tool_name}' (blink cosine drift={min_drift_q16}/32768 with no intervening file edits). Read a concrete file or apply your edit."
                    )
                };
                ToolGateVerdict::BlockAndSteer { reason }
            },
            _ => ToolGateVerdict::Allow,
        };

        L4ToolGateTrace {
            tool_name: tool_name.to_string(),
            features_i8: x,
            class_scores,
            min_blink_drift_q16: min_drift_q16,
            verdict,
        }
    }

    /// Record the outcome of an executed tool call so subsequent calls in the turn see updated
    /// mutation epochs, file-read cache entries, and `blink` semantic call signatures.
    pub fn record_executed_call(
        &mut self,
        call_id: &str,
        tool_name: &str,
        args: &serde_json::Value,
        sig_vec: BlinkVector,
        succeeded: bool,
    ) {
        let is_mutation = matches!(tool_name, "file_edit" | "file_write")
            || (tool_name == "jobs"
                && args
                    .get("action")
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|a| matches!(a, "apply_artifact" | "apply_artifacts")))
            || matches!(tool_name, "shell" | "bash");

        if succeeded && is_mutation && !matches!(tool_name, "shell" | "bash") {
            self.mutation_epoch = self.mutation_epoch.saturating_add(1);
            if let Some(p) = args.get("path").and_then(serde_json::Value::as_str) {
                self.unchanged_reads.retain(|k, _| !k.starts_with(p));
            } else {
                self.unchanged_reads.clear();
            }
        } else if tool_name == "file_read"
            && succeeded
            && let Some(key) = file_read_cache_key(args)
        {
            self.unchanged_reads
                .insert(key, (call_id.to_string(), self.mutation_epoch));
        }

        if self.history.len() >= RECENT_CALL_WINDOW {
            self.history.pop_front();
        }
        self.history.push_back(HistoricalToolCall {
            tool_name: tool_name.to_string(),
            sig_vec,
            mutation_epoch: self.mutation_epoch,
            succeeded,
            failed_target: if succeeded {
                None
            } else {
                file_target(tool_name, args)
            },
        });
    }

    /// Invalidate `file_read` ledger entries for files mutated indirectly (e.g. `jobs` workers
    /// applying artifacts, external MCP tools) and advance the mutation epoch so stale
    /// `[L4_DEDUPLICATED]` replies are never served for content that changed on disk.
    /// Register a file whose full current content was already returned to the model by another
    /// tool (e.g. a `jobs` artifact preview that covers the entire file), so an immediate
    /// full-file re-read is deduplicated against that call.
    pub fn record_known_content(&mut self, path: &str, call_id: &str) {
        let key = format!("{}:0:0", path.trim_start_matches("./"));
        self.unchanged_reads
            .insert(key, (call_id.to_string(), self.mutation_epoch));
    }

    /// Direct `file_edit` / `file_write` calls are already handled by [`Self::record_executed_call`].
    pub fn record_external_mutations(&mut self, tool_name: &str, paths: &[String]) {
        if paths.is_empty() || matches!(tool_name, "file_edit" | "file_write") {
            return;
        }
        self.mutation_epoch = self.mutation_epoch.saturating_add(1);
        self.unchanged_reads.retain(|k, _| {
            let key_path = k.rsplitn(3, ':').nth(2).unwrap_or(k);
            !paths.iter().any(|p| p.trim_start_matches("./") == key_path)
        });
    }
}

fn file_read_cache_key(args: &serde_json::Value) -> Option<String> {
    let path = args
        .get("path")
        .and_then(serde_json::Value::as_str)?
        .trim_start_matches("./");
    let offset = args
        .get("offset")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let limit = args
        .get("limit")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    Some(format!("{path}:{offset}:{limit}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::{SyntheticBlinkEmbedder, TextEmbedder};
    use serde_json::json;

    #[test]
    fn failed_read_does_not_block_a_different_path_with_the_same_embedding() {
        let mut gate = L4ToolGate::new();
        let sig = SyntheticBlinkEmbedder::default().embed("read");
        let dir = json!({"path":"."});
        gate.record_executed_call("1", "file_read", &dir, sig, false);
        let evaluate = |args| {
            gate.evaluate_call("file_read", args, &sig, false, true, 0)
                .verdict
        };
        assert!(matches!(
            evaluate(&dir),
            ToolGateVerdict::BlockAndSteer { .. }
        ));
        assert_eq!(
            evaluate(&json!({"path":"index.html"})),
            ToolGateVerdict::Allow
        );
    }

    #[test]
    fn same_embedding_allows_corrected_edit_but_blocks_failed_target() {
        let mut gate = L4ToolGate::new();
        let sig = SyntheticBlinkEmbedder::default().embed("edit sample");
        let failed = json!({"path":"sample","old_string":"foo ","new_string":"bar"});
        gate.record_executed_call("1", "file_edit", &failed, sig, false);
        let evaluate = |args| {
            gate.evaluate_call("file_edit", args, &sig, false, true, 0)
                .verdict
        };
        assert!(matches!(
            evaluate(&failed),
            ToolGateVerdict::BlockAndSteer { .. }
        ));
        let corrected = json!({"path":"sample","old_string":"foo","new_string":"bar"});
        assert_eq!(evaluate(&corrected), ToolGateVerdict::Allow);
    }
}
