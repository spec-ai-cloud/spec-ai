//! Layer `L3b`: `int8` Subgraph Coupling & Conflict-Free Parallel Fan-Out Partitioner.
//!
//! Uses a 2-layer `tinymind::int8` MLP (`QDensePerChannel<12, 12>` fused ReLU ->
//! `QDensePerChannel<12, 3>` + `QSoftmax`, `192 B` `int8` weights) over deterministic cross-file
//! import/symbol coupling edges to classify multi-file scopes into:
//! - `0: IndependentParallel` (disjoint slices -> emit concrete per-worker file assignments),
//! - `1: CoLocateCluster` (group coupled leaf pairs into coarser conflict-free worker clusters),
//! - `2: VetoSequentialRootFirst` (shared root trait/interface coupled across targets -> mask
//!   `FanOutDecompose` on the current step so the root interface is updated sequentially first!).

use super::q_ops::{QDenseSnapshot, QTwoLayerMlp, quantize_sym_vec};
use crate::context::CouplingAnalysis;
use serde::{Deserialize, Serialize};

pub const L3B_IN_DIM: usize = 12;
pub const L3B_HID_DIM: usize = 12;
pub const L3B_CLASSES: usize = 3;

const L3B_INPUT_SCALE: f32 = 1.0 / 127.0;
const L3B_HIDDEN_SCALE: f32 = 4.0 / 127.0;
const L3B_LOGIT_SCALE: f32 = 8.0 / 127.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PartitionStrategy {
    IndependentParallel = 0,
    CoLocateCluster = 1,
    VetoSequentialRootFirst = 2,
}

impl PartitionStrategy {
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::IndependentParallel,
            1 => Self::CoLocateCluster,
            _ => Self::VetoSequentialRootFirst,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::IndependentParallel => "independent_parallel",
            Self::CoLocateCluster => "colocate_cluster",
            Self::VetoSequentialRootFirst => "veto_sequential_root_first",
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PartitionTrace {
    pub evaluated: bool,
    pub candidate_files: Vec<String>,
    pub coupling_edges: Vec<(String, String, f32)>,
    pub cut_ratio_01: f32,
    pub max_hub_in_degree_norm: f32,
    pub root_hub_file: Option<String>,
    pub class_probs: [f32; L3B_CLASSES],
    pub strategy: Option<PartitionStrategy>,
    pub proposed_slices: Vec<Vec<String>>,
    pub vetoed_fanout: bool,
    pub digest_conflicts: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct L3bSnapshot {
    pub layer0: QDenseSnapshot,
    pub layer1: QDenseSnapshot,
    pub updates: u64,
}

#[derive(Clone)]
pub struct L3bSubgraphPartitioner {
    mlp: QTwoLayerMlp<L3B_IN_DIM, L3B_HID_DIM, L3B_CLASSES>,
    last_features_i8: [i8; L3B_IN_DIM],
    last_probs: [f32; L3B_CLASSES],
    updates: u64,
}

impl Default for L3bSubgraphPartitioner {
    fn default() -> Self {
        Self::new()
    }
}

impl L3bSubgraphPartitioner {
    pub fn new() -> Self {
        // Features 0..12:
        // 0: bias (1.0)
        // 1: file_count_norm
        // 2: edge_density_01
        // 3: cut_ratio_01 (cross-cluster coupling)
        // 4: max_hub_dependents_ratio (1 shared trait/types file imported by >=2 siblings!)
        // 5: root_hub_already_mutated (1.0 once root trait was edited on Step 0 -> unlocks fanout!)
        // 6: connected_components_ratio (components / files: 1.0 = completely disjoint!)
        // 7: shared_trait_or_struct_defs_01
        // 8: blink_dispersion_01
        // 9: size_balance_01
        // 10: l0_novelty_01
        // 11: budget_remaining_01
        let mut w0 = [[0.0f32; L3B_HID_DIM]; L3B_IN_DIM];
        let mut b0 = [0.0f32; L3B_HID_DIM];

        // H0: Cleanly disjoint modules (high component ratio, low edge density, or root already updated)
        w0[1][0] = 0.80;
        w0[6][0] = 1.95;
        w0[2][0] = -1.70;
        w0[4][0] = -1.60;
        w0[5][0] = 2.60; // root hub already updated unlocks leaf fan-out!
        b0[0] = -0.35;

        // H1: Pairwise leaf clusters (moderate components >= 2, no unedited global hub)
        w0[2][1] = 1.10;
        w0[6][1] = 0.75;
        w0[4][1] = -1.10;
        w0[5][1] = 0.50;
        b0[1] = -0.45;

        // H2: Star-topology / shared trait hub NOT yet mutated -> VetoSequentialRootFirst!
        w0[4][2] = 2.40;
        w0[3][2] = 1.65;
        w0[7][2] = 1.25;
        w0[5][2] = -4.50; // once root hub is mutated, suppress veto!
        w0[6][2] = -1.20;
        b0[2] = -0.95;

        // H3: High cross-cut density across all files -> VetoSequentialRootFirst
        w0[2][3] = 1.80;
        w0[3][3] = 1.70;
        w0[5][3] = -3.00;
        b0[3] = -1.10;

        let mut w1 = [[0.0f32; L3B_CLASSES]; L3B_HID_DIM];
        w1[0][0] = 2.60;
        w1[2][0] = -2.20;
        w1[3][0] = -1.80;

        w1[1][1] = 2.20;
        w1[2][1] = -1.20;

        w1[2][2] = 3.10;
        w1[3][2] = 2.40;
        w1[0][2] = -1.50;

        let b1 = [0.25, -0.25, -0.35];

        let mlp = QTwoLayerMlp::from_col_major_priors(
            &w0,
            &b0,
            &w1,
            &b1,
            L3B_INPUT_SCALE,
            L3B_HIDDEN_SCALE,
            L3B_LOGIT_SCALE,
        );

        Self {
            mlp,
            last_features_i8: [0; L3B_IN_DIM],
            last_probs: [1.0 / 3.0; L3B_CLASSES],
            updates: 0,
        }
    }

    pub fn evaluate(
        &mut self,
        analysis: &CouplingAnalysis,
        l0_novelty: f32,
        budget_rem: f32,
    ) -> PartitionTrace {
        if analysis.candidate_files.len() < 2 {
            return PartitionTrace::default();
        }
        let n = analysis.candidate_files.len() as f32;
        let feats: [f32; L3B_IN_DIM] = [
            1.0,
            (n / 8.0).clamp(0.0, 1.0),
            analysis.edge_density_01,
            analysis.cut_ratio_01,
            analysis.max_hub_dependents_ratio,
            f32::from(u8::from(analysis.root_hub_already_mutated)),
            analysis.component_ratio_01,
            analysis.shared_interface_score_01,
            analysis.blink_dispersion_01,
            0.85,
            l0_novelty.clamp(0.0, 1.0),
            budget_rem.clamp(0.0, 1.0),
        ];
        let x_i8 = quantize_sym_vec(&feats, L3B_INPUT_SCALE);
        self.last_features_i8 = x_i8;
        let (_, logits_i8) = self.mlp.forward_i8(&x_i8);
        let (probs_i8, probs) = self.mlp.layer1.softmax_probs(&logits_i8);
        self.last_probs = probs;

        let mut best_idx = 0usize;
        for k in 1..L3B_CLASSES {
            if probs_i8[k] > probs_i8[best_idx] {
                best_idx = k;
            }
        }
        let strategy = PartitionStrategy::from_index(best_idx);
        let vetoed = strategy == PartitionStrategy::VetoSequentialRootFirst;

        PartitionTrace {
            evaluated: true,
            candidate_files: analysis.candidate_files.clone(),
            coupling_edges: analysis.edges.clone(),
            cut_ratio_01: analysis.cut_ratio_01,
            max_hub_in_degree_norm: analysis.max_hub_dependents_ratio,
            root_hub_file: analysis.root_hub_file.clone(),
            class_probs: probs,
            strategy: Some(strategy),
            proposed_slices: analysis.connected_clusters.clone(),
            vetoed_fanout: vetoed,
            digest_conflicts: 0,
        }
    }

    pub fn format_partition_directive(trace: &PartitionTrace) -> String {
        if trace.proposed_slices.is_empty() {
            return String::new();
        }
        let slices_desc: Vec<String> = trace
            .proposed_slices
            .iter()
            .enumerate()
            .map(|(idx, files)| format!("w{}=[{}]", idx + 1, files.join(", ")))
            .collect();
        format!(
            " Recommended conflict-free worker slices (L3b coupling cut={:.2}): {}.",
            trace.cut_ratio_01,
            slices_desc.join(", ")
        )
    }

    pub fn format_root_first_directive(trace: &PartitionTrace) -> Option<String> {
        let hub = trace.root_hub_file.as_deref()?;
        let dependents: Vec<&str> = trace
            .candidate_files
            .iter()
            .map(String::as_str)
            .filter(|&f| f != hub)
            .collect();
        let dep_desc = if dependents.is_empty() {
            "sibling leaf modules".to_string()
        } else {
            dependents.join(", ")
        };
        Some(format!(
            "COUPLING_ORDER_HINT (L3b): `{hub}` defines shared types/traits imported by [{dep_desc}]. Update `{hub}` first, then continue and update ALL remaining files ([{dep_desc}]) using `jobs` parallel workers or edits, and run any requested verification before concluding."
        ))
    }

    /// Online `int8` Quantization-Aware Scaling supervision from `jobs` outcome.
    pub fn train_outcome(&mut self, had_conflict_or_cross_err: bool) {
        let target = if had_conflict_or_cross_err {
            [0.0, 0.0, 1.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let deltas: [f32; L3B_CLASSES] = core::array::from_fn(|k| target[k] - self.last_probs[k]);
        let _ = self.mlp.train_step(&self.last_features_i8, &deltas, 0.025);
        self.updates = self.updates.saturating_add(1);
    }

    pub fn snapshot(&self) -> L3bSnapshot {
        L3bSnapshot {
            layer0: self.mlp.layer0.snapshot(),
            layer1: self.mlp.layer1.snapshot(),
            updates: self.updates,
        }
    }

    pub fn restore(&mut self, snap: &L3bSnapshot) {
        self.mlp.layer0.restore(&snap.layer0);
        self.mlp.layer1.restore(&snap.layer1);
        self.updates = snap.updates;
    }
}
