//! Unified `tinymind` Neural Control Stack (`L0`, `L0b`, `L1`, `L1b`, `L2`, `L3`, `L3b`, `L4`, `L5`, `L6`)
//! & `.tmind.zst` Persistence.

pub mod l0_perception;
pub mod l0b_intent_probes;
pub mod l1_intake;
pub mod l1b_episodic;
pub mod l2_trajectory;
pub mod l3_step_policy;
pub mod l3_tta;
pub mod l3b_partitioner;
pub mod l4_tool_gbdt;
pub mod l5_episode_q;
pub mod l6_compaction;
pub mod q_ops;

use crate::config::NeuralControlConfig;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

pub use l0_perception::{L0PerceptionLayer, L0PerceptionOut, L0Snapshot, TaskArchetype};
pub use l0b_intent_probes::{
    BinaryCrossEntropyLoss, L0B_IN_DIM, L0B_PROBES, L0bIntentProbeLayer, L0bProbeOut, L0bSnapshot,
};
pub use l1_intake::{
    L1_IN_DIM, L1IntakeDecision, L1IntakeLayer, L1Snapshot, PromptStructureSummary,
    REPO_SALIENCE_DIM, analyze_prompt_structure,
};
pub use l1b_episodic::{EpisodicMemoryTrace, L1bEpisodicMemory, L1bSnapshot, LessonRecord};
pub use l2_trajectory::{
    L2_EVENT_DIM, L2_STATE_DIM, L2Snapshot, L2TrajectoryLstm, L2TrajectoryOut,
};
pub use l3_step_policy::{
    L3_ARMS, L3_HID_DIM, L3_IN_DIM, L3_INSTANT_DIM, L3PolicyOut, L3Snapshot, L3StepPolicy,
    RegimeMask, StepDispatchPlan, StepRegime,
};
pub use l3b_partitioner::{L3bSnapshot, L3bSubgraphPartitioner, PartitionStrategy, PartitionTrace};
pub use l4_tool_gbdt::{L4ToolGate, L4ToolGateTrace, TOOL_GATE_GBDT, ToolGateVerdict};
pub use l5_episode_q::{
    L5EpisodeCritic, L5EpisodeUpdate, L5Snapshot, MacroStepTransition,
    compute_bcae_step_reward_milli,
};
pub use l6_compaction::{
    L6_FOLDED_PREFIX, L6CandidateScore, L6DebugTripwireView, L6FoldTrace, L6SalienceCompactor,
    L6Snapshot, debug_l6_tripwire,
};

pub const CONTROL_SNAPSHOT_VERSION: u32 = 1;

/// Complete zstd-compressed persistent state of all learned `tinymind` control layers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralControlSnapshot {
    pub version: u32,
    pub l0: L0Snapshot,
    #[serde(default)]
    pub l0b: L0bSnapshot,
    pub l1: L1Snapshot,
    #[serde(default)]
    pub l1b: L1bSnapshot,
    pub l2: L2Snapshot,
    pub l3: L3Snapshot,
    #[serde(default)]
    pub l3b: L3bSnapshot,
    pub l5: L5Snapshot,
    #[serde(default)]
    pub l6: L6Snapshot,
}

/// Owns all `tinymind` control layers (`< 22 KB` neural weights + bounded `i8` episodic ring).
#[derive(Clone)]
pub struct NeuralControlStack {
    pub l0: L0PerceptionLayer,
    pub l0b: L0bIntentProbeLayer,
    pub l1: L1IntakeLayer,
    pub l1b: L1bEpisodicMemory,
    pub l2: L2TrajectoryLstm,
    pub l3: L3StepPolicy,
    pub l3b: L3bSubgraphPartitioner,
    pub l4: L4ToolGate,
    pub l5: L5EpisodeCritic,
    pub l6: L6SalienceCompactor,
}

impl NeuralControlStack {
    pub fn new(cfg: &NeuralControlConfig) -> Self {
        Self {
            l0: L0PerceptionLayer::default(),
            l0b: L0bIntentProbeLayer::new(),
            l1: L1IntakeLayer::new(),
            l1b: L1bEpisodicMemory::new(),
            l2: L2TrajectoryLstm::new(cfg.l2_lstm_learning_rate),
            l3: L3StepPolicy::new(cfg),
            l3b: L3bSubgraphPartitioner::new(),
            l4: L4ToolGate::new(),
            l5: L5EpisodeCritic::new(),
            l6: L6SalienceCompactor::new(),
        }
    }

    /// Reset transient per-turn recurrent/temporal/compaction buffers while preserving all learned weights.
    pub fn begin_turn(&mut self) {
        self.l2.reset_turn();
        self.l3.reset_turn_temporal();
        self.l4.reset_turn();
        self.l6.reset_turn();
    }

    pub fn snapshot(&self) -> NeuralControlSnapshot {
        NeuralControlSnapshot {
            version: CONTROL_SNAPSHOT_VERSION,
            l0: self.l0.snapshot(),
            l0b: self.l0b.snapshot(),
            l1: self.l1.snapshot(),
            l1b: self.l1b.snapshot(),
            l2: self.l2.snapshot(),
            l3: self.l3.snapshot(),
            l3b: self.l3b.snapshot(),
            l5: self.l5.snapshot(),
            l6: self.l6.snapshot(),
        }
    }

    pub fn restore(&mut self, snap: &NeuralControlSnapshot, cfg: &NeuralControlConfig) {
        if snap.version != CONTROL_SNAPSHOT_VERSION {
            return;
        }
        self.l0.restore(&snap.l0);
        self.l0b.restore(&snap.l0b);
        self.l1.restore(&snap.l1);
        self.l1b.restore(&snap.l1b);
        self.l2.restore(&snap.l2);
        self.l3.restore(&snap.l3, cfg);
        self.l3b.restore(&snap.l3b);
        self.l5.restore(&snap.l5);
        self.l6.restore(&snap.l6);
    }

    /// Atomically save `.tmind.zst` zstd-compressed JSON snapshot to disk.
    pub fn save_zst(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json_bytes = serde_json::to_vec(&self.snapshot())?;
        let compressed = zstd::encode_all(json_bytes.as_slice(), 3)?;
        let tmp = path.with_extension("tmind.zst.tmp");
        std::fs::write(&tmp, compressed)?;
        std::fs::rename(&tmp, path)
            .with_context(|| format!("Failed to persist snapshot to {}", path.display()))?;
        Ok(())
    }

    /// Restore from a `.tmind.zst` snapshot file.
    pub fn load_zst(&mut self, path: &Path, cfg: &NeuralControlConfig) -> Result<()> {
        let raw = std::fs::read(path)
            .with_context(|| format!("Failed to read snapshot {}", path.display()))?;
        let decoded = zstd::decode_all(raw.as_slice()).context("Invalid zstd control snapshot")?;
        let snap: NeuralControlSnapshot = serde_json::from_slice(&decoded)?;
        self.restore(&snap, cfg);
        Ok(())
    }
}
