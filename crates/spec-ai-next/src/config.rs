//! Compact, single-purpose configuration for `spec-ai-next`.
//!
//! Replaces the legacy 80-flag `AgentProfile` matrix with explicit model tiers,
//! safety budgets, and `tinymind` control-plane hyperparameters.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Default local pure-Rust `Model2Vec` int8 code embedder (`16 MB` `I8` safetensors).
pub const DEFAULT_BLINK_MODEL: &str = "minishlab/blink-code-16M-int8";

/// Reasoning effort tier requested from reasoning-capable LLM providers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    Low,
    Medium,
    High,
}

impl ReasoningEffort {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

/// Model tier table projected by Layer 3 (`L3StepPolicy`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelTierRoutes {
    /// Fast, low-latency model for `Scout` discovery and trivial turns (e.g. `openai/gpt-oss-20b`).
    pub scout: String,
    /// Primary coding workhorse for `PreciseEdit`, `CompactRecover`, and `FanOutDecompose`.
    pub coder: String,
    /// Highest-capability model for `DeepDiagnose` root-cause synthesis.
    pub deep: String,
}

impl Default for ModelTierRoutes {
    fn default() -> Self {
        Self {
            scout: "openai/gpt-oss-20b".to_string(),
            coder: "openai/gpt-oss-120b".to_string(),
            deep: "openai/gpt-oss-120b".to_string(),
        }
    }
}

impl ModelTierRoutes {
    /// Construct a uniform single-model routing table.
    pub fn single(model: impl Into<String>) -> Self {
        let m = model.into();
        Self {
            scout: m.clone(),
            coder: m.clone(),
            deep: m,
        }
    }
}

/// Hard execution and token budgets enforced deterministically around the loop.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct BudgetLimits {
    /// Maximum LLM inference calls in a single parent turn.
    pub max_steps: usize,
    /// Maximum total prompt + completion tokens across the turn (including workers).
    pub max_total_tokens: u64,
    /// Context window capacity of the active model (used for normalized pressure features).
    pub max_context_tokens: u32,
    /// Hard upper cap on per-call `max_output_tokens`.
    pub max_output_tokens_ceiling: u32,
    /// Maximum bytes returned from a single tool execution before middle-truncation.
    pub max_tool_output_bytes: usize,
    /// Maximum workers running concurrently. Additional jobs wait in the bounded batch.
    pub max_parallel_workers: usize,
    /// Per-worker step cap when running at `delegation_depth == 1`.
    pub worker_max_steps: usize,
}

impl Default for BudgetLimits {
    fn default() -> Self {
        Self {
            max_steps: 32,
            max_total_tokens: 512_000,
            max_context_tokens: 128_000,
            max_output_tokens_ceiling: 16_384,
            max_tool_output_bytes: 16_384,
            max_parallel_workers: 6,
            worker_max_steps: 10,
        }
    }
}

/// Hyperparameters governing the 6-layer `tinymind` neural control stack.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NeuralControlConfig {
    /// Enable online adaptation across `L0`..`L5` during live execution.
    pub online_learning: bool,
    /// Conformal `i16` logit-margin uncertainty threshold (`1..=65535`) for `L3`'s `QAbstentionGate`.
    pub conformal_threshold_u16: u32,
    /// Temporal 4-frame drift/disagreement uncertainty threshold (`0..=255`) for `QTemporalUncertainty`.
    pub temporal_threshold_u8: u8,
    /// Anti-thrash logit bonus added to the previous arm on healthy error-free streaks.
    pub hysteresis_logit_bonus: f32,
    /// Base learning rate for `L3`'s counterfactual `DenseHead<16, 5>`.
    pub l3_head_learning_rate: f32,
    /// L2 anchor pull back toward calibrated prior weights per online update.
    pub l3_prior_anchor_decay: f32,
    /// Learning rate for `L2`'s `LstmNetwork<16, 12, 8>` hazard predictor.
    pub l2_lstm_learning_rate: f32,
    /// Minimum steps between `FanOutDecompose` triggers within one turn.
    pub fan_out_cooldown_steps: usize,
    /// Maximum `FanOutDecompose` triggers permitted per turn.
    pub max_fan_out_triggers_per_turn: usize,
    /// Enable `L0b` learned `blink` intent probes replacing lexical flags in `L1`.
    pub enable_l0b_probes: bool,
    /// Enable `L1b` conformal episodic lesson memory across turns/sessions.
    pub enable_l1b_episodic: bool,
    /// Enable `L3b` subgraph coupling & conflict-free fan-out partitioner.
    pub enable_l3b_partitioner: bool,
    /// Enable `L6` sawtooth prefix-safe working-memory salience compaction.
    pub enable_l6_compaction: bool,
    /// Optional byte threshold override for `L6` sawtooth compaction triggers.
    pub l6_min_fold_bytes: Option<usize>,
    /// Optional path to persist/restore `.tmind.zst` neural control state across runs.
    pub snapshot_path: Option<PathBuf>,
}

impl Default for NeuralControlConfig {
    fn default() -> Self {
        Self {
            online_learning: true,
            conformal_threshold_u16: 60_500,
            temporal_threshold_u8: 220,
            hysteresis_logit_bonus: 0.15,
            l3_head_learning_rate: 0.03,
            l3_prior_anchor_decay: 0.08,
            l2_lstm_learning_rate: 0.015,
            fan_out_cooldown_steps: 6,
            max_fan_out_triggers_per_turn: 2,
            enable_l0b_probes: true,
            enable_l1b_episodic: true,
            enable_l3b_partitioner: true,
            enable_l6_compaction: true,
            l6_min_fold_bytes: None,
            snapshot_path: None,
        }
    }
}

/// OpenAI-compatible HTTP endpoint settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct EndpointConfig {
    pub base_url: String,
    pub api_key_env: String,
    pub send_reasoning_effort: bool,
    pub request_timeout_secs: u64,
}

impl Default for EndpointConfig {
    fn default() -> Self {
        Self {
            base_url: "https://api.groq.com/openai/v1".to_string(),
            api_key_env: "GROQ_API_KEY".to_string(),
            send_reasoning_effort: true,
            request_timeout_secs: 120,
        }
    }
}

/// Top-level `spec-ai-next` runtime configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NextConfig {
    pub system_prompt: String,
    pub blink_model: String,
    pub blink_cache_dir: Option<PathBuf>,
    pub routes: ModelTierRoutes,
    pub endpoint: EndpointConfig,
    pub budgets: BudgetLimits,
    pub control: NeuralControlConfig,
    pub allow_shell: bool,
    pub enable_fan_out: bool,
    /// Write-confinement allowlist for delegated `jobs` workers (workspace-relative paths).
    /// Empty means unrestricted (top-level agents).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub worker_owned_paths: Vec<String>,
    /// Optional sticky prompt-cache affinity key shared across turns and parallel workers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_key: Option<String>,
    /// Optional pre-rendered parent `System` prompt block inherited by delegated `jobs` workers
    /// so every parallel worker reuses 100% of the parent supervisor's already-warm KV prefix.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_system_block: Option<String>,
    /// Optional `(allow_shell, include_jobs)` schema flags inherited by delegated workers so the
    /// advertised `tools` KV prefix matches the parent supervisor byte-for-byte while `L4ToolGate`
    /// enforces runtime confinement (`allow_shell == false`, `delegation_depth > 0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_tool_flags: Option<(bool, bool)>,
}

impl Default for NextConfig {
    fn default() -> Self {
        Self {
            system_prompt: "You are spec-ai-next, a precise software engineering agent. \
                Inspect code before editing, make surgical edits, verify with tests, and \
                report only changes and checks confirmed by tool results. Answer concisely. \
                Use exact declared tool names. Read known paths directly with file_read. \
                For complex checks, write a temporary script with file_write, run it by path, \
                then remove only your temporary file."
                .to_string(),
            blink_model: DEFAULT_BLINK_MODEL.to_string(),
            blink_cache_dir: None,
            routes: ModelTierRoutes::default(),
            endpoint: EndpointConfig::default(),
            budgets: BudgetLimits::default(),
            control: NeuralControlConfig::default(),
            allow_shell: true,
            enable_fan_out: true,
            worker_owned_paths: Vec::new(),
            prompt_cache_key: None,
            parent_system_block: None,
            parent_tool_flags: None,
        }
    }
}
