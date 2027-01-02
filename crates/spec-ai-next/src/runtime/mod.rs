//! Core `NextAgent` multi-layer `tinymind` execution loop (`L0`..`L6`) & programmatic [`ControlLoopHook`].

mod circuit_state;
pub mod memory;
pub mod planning;
use planning::{PlanningMode, PlanningTrace};
pub mod telemetry;

use crate::config::NextConfig;
use crate::context::{
    RankedRepoHub, analyze_file_coupling, count_worktree_source_files, format_repo_graph_block,
    select_top_repo_hubs,
};
use crate::embed::{BlinkVector, TextEmbedder};
use crate::layers::l1_intake::log_norm;
use crate::layers::l2_trajectory::ev;
use crate::layers::l3_step_policy::s;
use crate::layers::{
    EpisodicMemoryTrace, L0PerceptionOut, L0bProbeOut, L1IntakeDecision, L1IntakeLayer,
    L2_EVENT_DIM, L2TrajectoryOut, L3_ARMS, L3_INSTANT_DIM, L3PolicyOut, L3bSubgraphPartitioner,
    L4ToolGateTrace, L5EpisodeCritic, L5EpisodeUpdate, L6DebugTripwireView, L6FoldTrace,
    MacroStepTransition, NeuralControlSnapshot, NeuralControlStack, PartitionTrace,
    PromptStructureSummary, RegimeMask, StepRegime, TaskArchetype, ToolGateVerdict,
    analyze_prompt_structure, compute_bcae_step_reward_milli, debug_l6_tripwire,
};
use crate::policy_mcp::{
    BlinkScopedToolRegistry, PolicyEngine, PolicyVerdict, ToolSchemaScopeStats,
};
use crate::tools::fanout::{
    CHUNKED_FALLBACK_DIRECTIVE, PARALLEL_FAN_OUT_DIRECTIVE, WorkerRunSummary, execute_jobs_tool,
};
use crate::tools::{
    ToolExecOutcome, args_escape_workspace, builtin_tool_specs, execute_builtin_tool,
    normalize_builtin_tool_name,
};
use crate::transport::{
    ChatMessage, GenerationParams, KvCacheTelemetry, KvPrefixCacheMeter, LlmCompletion,
    LlmTransport, StreamChunk, StreamHealthTrace, TokenCounts, ToolCallSpec, ToolChoicePolicy,
    ToolFailure, ToolSpec, TransportError,
};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use spec_ai_neocortex::{
    Circuit, CircuitSnapshot, Consolidation, Cortex, DEFAULT_GAIN, Episode, Event,
};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use telemetry::{AtifTrajectory, record_step_otel_metrics};
use tracing::Instrument;

const MAX_PARSE_RETRIES: usize = 3;
const MAX_EMPTY_TRUNCATION_RETRIES: usize = 3;

/// Optional programmatic override returned by [`ControlLoopHook::before_step`].
#[derive(Debug, Clone, Default)]
pub struct StepOverride {
    /// Force `L3` to apply a specific regime (`Some(Some(regime))`) or force abstention (`Some(None)`).
    pub force_applied_regime: Option<Option<StepRegime>>,
    pub label: Option<String>,
}

/// Programmatic introspection and deterministic path-control hook across `L0`..`L6` and `P1`..`P3`.
pub trait ControlLoopHook: Send + Sync {
    fn cortex_gain(&self) -> u8 {
        DEFAULT_GAIN
    }

    fn on_l0b_probes(
        &self,
        _prompt_summary: &PromptStructureSummary,
        _l0b: &mut L0bProbeOut,
        _episodic_force_k: &mut Option<usize>,
    ) {
    }

    fn on_intake(
        &self,
        _prompt_summary: &PromptStructureSummary,
        _l0: &L0PerceptionOut,
        _l1: &mut L1IntakeDecision,
    ) {
    }

    fn on_plan(&self, _trace: &PlanningTrace) {}

    fn on_memory_recall(&self, _trace: &memory::MemoryTrace) {}

    fn on_episodic_intake(&self, _trace: &EpisodicMemoryTrace) {}

    fn on_l6_compaction(
        &self,
        _step_index: usize,
        _messages: &mut [ChatMessage],
        _l6_trace: &mut L6FoldTrace,
    ) {
    }

    /// Observe the effective intake after gating and memory recall.
    fn observe_intake(
        &self,
        _perception: &L0PerceptionOut,
        _probes: &L0bProbeOut,
        _intake: &L1IntakeDecision,
        _memory: &EpisodicMemoryTrace,
    ) {
    }

    /// Observe the policy before waiting on inference or dispatching synthesized jobs.
    fn observe_policy(
        &self,
        _step: usize,
        _state: &L2TrajectoryOut,
        _mask: &RegimeMask,
        _policy: &L3PolicyOut,
        _partition: &PartitionTrace,
        _fold: &L6FoldTrace,
    ) {
    }

    fn before_step(
        &self,
        _step_index: usize,
        _instant_sensors: &mut [f32; L3_INSTANT_DIM],
        _mask: &mut RegimeMask,
    ) -> Option<StepOverride> {
        None
    }

    fn disables_l3b_partitioner(&self) -> bool {
        false
    }

    fn disables_mcp_scoping(&self) -> bool {
        false
    }

    /// Observe the final context after compaction and tool selection, before dispatch.
    fn inference_request(
        &self,
        step: usize,
        params: &GenerationParams,
        _messages: &[ChatMessage],
        _tools: &[ToolSpec],
        _prompt_index: usize,
        _prompt: &str,
    ) {
        self.inference_started(step, &params.model);
    }

    fn inference_started(&self, _step: usize, _model: &str) {}
    fn inference_finished(&self, _step: usize, _usage: Option<TokenCounts>) {}
    fn inference_rejected(&self, step: usize, _reason: ToolFailure) {
        self.inference_finished(step, None);
    }

    fn on_stream_delta(&self, _step_index: usize, _chunk: &StreamChunk) {}

    fn before_tool(
        &self,
        _step_index: usize,
        _call: &ToolCallSpec,
        _verdict: &mut ToolGateVerdict,
    ) {
    }

    fn on_tool_complete(&self, _step_index: usize, _outcome: &ToolExecOutcome) {}

    fn after_step(&self, _frame: &StepControlFrame) {}

    fn on_episode_end(&self, _report: &TurnReport) {}
}

/// Complete per-step snapshot of all neural layers, transport parameters, tools, and online updates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepControlFrame {
    pub step_index: usize,
    pub delegation_depth: usize,
    pub instant_sensors: [f32; L3_INSTANT_DIM],
    pub mask: RegimeMask,
    pub l2_before: L2TrajectoryOut,
    pub l2_after: L2TrajectoryOut,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l2_feedback: Option<crate::layers::l2_trajectory::TrajectoryFeedback>,
    pub l3: L3PolicyOut,
    #[serde(default)]
    pub l3b_partition: PartitionTrace,
    #[serde(default)]
    pub l6_fold: L6FoldTrace,
    pub override_applied: Option<String>,
    pub directive_injected: Option<String>,
    #[serde(default)]
    pub policy_verdicts: Vec<PolicyVerdict>,
    pub l4_traces: Vec<L4ToolGateTrace>,
    pub tools_executed: Vec<ToolExecOutcome>,
    #[serde(default)]
    pub tool_schema_scope: ToolSchemaScopeStats,
    #[serde(default)]
    pub stream_health: StreamHealthTrace,
    pub response_model: String,
    pub assistant_content: String,
    pub assistant_reasoning: Option<String>,
    pub finish_reason: String,
    pub usage: TokenCounts,
    #[serde(default)]
    pub kv_cache: KvCacheTelemetry,
    pub online_update_trigger: Option<String>,
    pub weight_delta_l2: f32,
    pub duration_ms: u64,
}

impl StepControlFrame {
    /// Human-readable map of the 20 instantaneous `L3` sensors for programmatic assertions & LLDB.
    pub fn named_instant_sensors(&self) -> BTreeMap<&'static str, f32> {
        const NAMES: [&str; L3_INSTANT_DIM] = [
            "bias_unit",
            "l0_novelty",
            "l1_deep_hint",
            "l1_fanout_armed",
            "prompt_scope_norm",
            "step_index_norm",
            "is_first_step",
            "context_utilization",
            "budget_remaining",
            "files_read_norm",
            "files_mutated_norm",
            "prev_was_read_search",
            "prev_was_mutation",
            "prev_was_verify",
            "acute_verify_or_tool_fail",
            "prev_parse_failed",
            "prev_cap_ratio",
            "prev_reasoning_ratio",
            "prev_truncated_empty",
            "fan_out_viable",
        ];
        NAMES.into_iter().zip(self.instant_sensors).collect()
    }
}

/// Complete structured report returned by [`NextAgent::run_turn`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnReport {
    pub session_id: String,
    pub delegation_depth: usize,
    pub completed_cleanly: bool,
    pub final_response: String,
    pub stop_reason: String,
    pub prompt_structure: PromptStructureSummary,
    pub l0_intake: L0PerceptionOut,
    #[serde(default)]
    pub l0b_intake: L0bProbeOut,
    pub l1_intake: L1IntakeDecision,
    #[serde(default)]
    pub episodic_memory: EpisodicMemoryTrace,
    #[serde(default)]
    pub memory: memory::MemoryTrace,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub planning: Option<PlanningTrace>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub consolidation: Option<Consolidation>,
    pub repo_hubs_recalled: Vec<RankedRepoHub>,
    pub steps: Vec<StepControlFrame>,
    pub worker_reports: Vec<WorkerRunSummary>,
    pub l5_episode: L5EpisodeUpdate,
    pub total_usage: TokenCounts,
    pub files_read: Vec<String>,
    pub files_mutated: Vec<String>,
    pub snapshot_before: NeuralControlSnapshot,
    pub snapshot_after: NeuralControlSnapshot,
}

/// Durable conversation state. Providers, caches and execution hooks are process-local.
#[derive(Serialize, Deserialize)]
pub struct AgentSessionSnapshot {
    session_id: String,
    history: Vec<ChatMessage>,
    history_epoch_start: usize,
    history_prefix_active: bool,
    previous_user_prompt: Option<String>,
    previous_prompt_vec: Option<BlinkVector>,
    control: NeuralControlSnapshot,
    #[serde(default)]
    memory: memory::IndexSnapshot,
    #[serde(default)]
    cortex: Cortex,
    #[serde(default, with = "circuit_state")]
    circuit: Option<CircuitSnapshot>,
}

async fn cancelled(flag: Option<&AtomicBool>) {
    let Some(flag) = flag else {
        return std::future::pending().await;
    };
    while !flag.load(Ordering::SeqCst) {
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }
}

/// Clean-sheet agent runtime driven end-to-end by `blink` + `tinymind` layers (`L0`..`L6`).
pub struct NextAgent {
    session_id: String,
    workspace_root: PathBuf,
    config: NextConfig,
    embedder: Arc<dyn TextEmbedder>,
    transport: Arc<dyn LlmTransport>,
    control: NeuralControlStack,
    memory: memory::SessionMemory,
    cortex: Cortex,
    circuit: Option<Circuit>,
    history: Vec<ChatMessage>,
    history_epoch_start: usize,
    history_prefix_active: bool,
    session_coder_kv_warmed: bool,
    cache_meter: Arc<KvPrefixCacheMeter>,
    previous_user_prompt: Option<String>,
    previous_prompt_vec: Option<BlinkVector>,
    delegation_depth: usize,
    hook: Option<Arc<dyn ControlLoopHook>>,
    policy_engine: Option<PolicyEngine>,
    external_tools: Option<Arc<BlinkScopedToolRegistry>>,
    cancel_flag: Option<Arc<AtomicBool>>,
    shell_private_env: Vec<String>,
    traceparent: Option<String>,
}

impl NextAgent {
    pub fn new(
        workspace_root: impl Into<PathBuf>,
        config: NextConfig,
        embedder: Arc<dyn TextEmbedder>,
        transport: Arc<dyn LlmTransport>,
    ) -> Self {
        Self::with_delegation_depth(workspace_root, config, embedder, transport, 0)
    }

    pub fn with_delegation_depth(
        workspace_root: impl Into<PathBuf>,
        config: NextConfig,
        embedder: Arc<dyn TextEmbedder>,
        transport: Arc<dyn LlmTransport>,
        delegation_depth: usize,
    ) -> Self {
        let mut control = NeuralControlStack::new(&config.control);
        if let Some(ref snap_path) = config.control.snapshot_path
            && snap_path.is_file()
        {
            let _ = control.load_zst(snap_path, &config.control);
        }
        let session_id = format!("next-{}", uuid::Uuid::new_v4());
        Self {
            cortex: Cortex::default(),
            circuit: None,
            memory: memory::SessionMemory::new(&session_id),
            session_id,
            workspace_root: workspace_root.into(),
            config,
            embedder,
            transport,
            control,
            history: Vec::new(),
            history_epoch_start: 0,
            history_prefix_active: false,
            session_coder_kv_warmed: false,
            cache_meter: Arc::new(KvPrefixCacheMeter::default()),
            previous_user_prompt: None,
            previous_prompt_vec: None,
            delegation_depth,
            hook: None,
            policy_engine: None,
            external_tools: None,
            cancel_flag: None,
            shell_private_env: Vec::new(),
            traceparent: None,
        }
    }

    pub fn session_snapshot(&self) -> AgentSessionSnapshot {
        AgentSessionSnapshot {
            session_id: self.session_id.clone(),
            history: self.history.clone(),
            history_epoch_start: self.history_epoch_start,
            history_prefix_active: self.history_prefix_active,
            previous_user_prompt: self.previous_user_prompt.clone(),
            previous_prompt_vec: self.previous_prompt_vec,
            control: self.control.snapshot(),
            memory: self.memory.snapshot(),
            cortex: self.cortex.clone(),
            circuit: self.circuit.as_ref().map(Circuit::snapshot),
        }
    }

    pub fn restore_session(&mut self, state: &AgentSessionSnapshot) {
        if state.session_id.trim().is_empty() {
            return;
        }
        self.session_id.clone_from(&state.session_id);
        self.cortex.clone_from(&state.cortex);
        self.circuit = state.circuit.as_ref().and_then(|saved| {
            Circuit::from_snapshot(saved)
                .map_err(|e| tracing::warn!(%e, "Could not restore cortical state"))
                .ok()
        });
        self.memory = memory::SessionMemory::restore(
            &self.session_id,
            &state.memory,
            &state.history,
            self.embedder.as_ref(),
        );
        self.history.clone_from(&state.history);
        self.history_epoch_start = state.history_epoch_start.min(self.history.len());
        self.history_prefix_active = state.history_prefix_active;
        self.previous_user_prompt
            .clone_from(&state.previous_user_prompt);
        self.previous_prompt_vec = state.previous_prompt_vec;
        self.control.restore(&state.control, &self.config.control);
        self.session_coder_kv_warmed = false;
        self.cache_meter = Arc::default();
    }

    pub fn set_hook(&mut self, hook: Option<Arc<dyn ControlLoopHook>>) {
        self.hook = hook;
    }

    pub fn set_policy_engine(&mut self, policy: Option<PolicyEngine>) {
        self.policy_engine = policy;
    }

    pub fn set_external_tools(&mut self, registry: Option<Arc<BlinkScopedToolRegistry>>) {
        self.external_tools = registry;
    }

    /// Keep server-side credentials out of child command environments.
    pub fn set_shell_private_env(&mut self, names: Vec<String>) {
        self.shell_private_env = names;
    }

    fn is_cancelled(&self) -> bool {
        self.cancel_flag
            .as_ref()
            .is_some_and(|f| f.load(Ordering::SeqCst))
    }

    pub fn set_cancel_flag(&mut self, flag: Option<Arc<AtomicBool>>) {
        self.cancel_flag = flag;
    }

    pub fn set_traceparent(&mut self, traceparent: Option<String>) {
        self.traceparent = traceparent;
    }

    pub fn control_stack(&self) -> &NeuralControlStack {
        &self.control
    }

    pub fn control_stack_mut(&mut self) -> &mut NeuralControlStack {
        &mut self.control
    }

    pub fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    pub fn cache_meter(&self) -> &Arc<KvPrefixCacheMeter> {
        &self.cache_meter
    }

    pub fn set_cache_meter(&mut self, meter: Arc<KvPrefixCacheMeter>) {
        self.cache_meter = meter;
    }

    /// Execute one user turn through `L0/L0b` -> `L1/L1b` -> (`L6` -> `L2` -> `L3/L3b` -> LLM -> `P2` -> `L4` -> Tools)* -> `L5`.
    pub async fn run_turn(&mut self, user_prompt: &str) -> Result<TurnReport> {
        self.run_turn_with_planning(user_prompt, PlanningMode::Off)
            .await
    }

    pub async fn run_turn_with_planning(
        &mut self,
        user_prompt: &str,
        mode: PlanningMode,
    ) -> Result<TurnReport> {
        let tp = self.traceparent.as_deref().unwrap_or("");
        let turn_span = tracing::info_span!(
            "agent.run",
            session_id = %self.session_id,
            delegation_depth = self.delegation_depth as i64,
            w3c.traceparent = tp,
        );
        self.run_turn_instrumented(user_prompt, mode)
            .instrument(turn_span)
            .await
    }

    async fn run_turn_instrumented(
        &mut self,
        user_prompt: &str,
        mode: PlanningMode,
    ) -> Result<TurnReport> {
        let snapshot_before = self.control.snapshot();
        self.control.begin_turn();
        // Keep scoped external MCP schemas sticky across follow-up turns whenever session history
        // is present so `[tools + System + History]` never invalidates at byte 0 across turns.
        if let Some(ref ext) = self.external_tools
            && self.history.is_empty()
        {
            ext.reset_turn();
        }
        let is_worker = self.delegation_depth > 0;
        let online = self.config.control.online_learning && !is_worker;

        // --- Layer 0 & L0b: Blink Sensory Novelty, Archetypes & Learned Intent Probes ---
        let prompt_structure =
            analyze_prompt_structure(user_prompt, self.previous_user_prompt.as_deref());
        let planning = self.plan(mode, user_prompt, &prompt_structure).await;
        if let (Some(hook), Some(trace)) = (&self.hook, &planning) {
            hook.on_plan(trace);
        }
        let hint = planning
            .as_ref()
            .filter(|p| !p.steps.is_empty())
            .map(|p| format!("[Suggested steps: {}]\n", p.steps.join(" -> ")))
            .unwrap_or_default();
        // Keep memory and intent probes keyed to the original request.
        let prompt_vec = self.embedder.embed(user_prompt);
        let control_vec = if hint.is_empty() {
            prompt_vec
        } else {
            self.embedder.embed(&format!("{hint}{user_prompt}"))
        };
        let l0_intake = self.control.l0.observe(&control_vec, online);
        let lexical_flags = [
            prompt_structure.is_read_only,
            prompt_structure.has_error_trace,
            prompt_structure.is_correction,
        ];
        let mut l0b_intake = self.control.l0b.evaluate(
            self.embedder.as_ref(),
            user_prompt,
            &prompt_vec,
            self.previous_prompt_vec.as_ref(),
            lexical_flags,
        );
        let mut episodic_force_k: Option<usize> = None;
        if let Some(ref hook) = self.hook {
            hook.on_l0b_probes(&prompt_structure, &mut l0b_intake, &mut episodic_force_k);
        }

        // --- Layer 1: Nonlinear Turn-Intake & Repo-Graph Conjunction Gate ---
        let worktree_count = if is_worker {
            0
        } else {
            count_worktree_source_files(&self.workspace_root)
        };
        let has_supervisor = !is_worker && self.config.enable_fan_out;
        let probe_probs = if self.config.control.enable_l0b_probes {
            l0b_intake.probs()
        } else {
            lexical_flags.map(|b| f32::from(u8::from(b)))
        };
        let l1_features = L1IntakeLayer::build_features_with_probes(
            &l0_intake,
            &prompt_structure,
            probe_probs,
            self.history.len() / 2,
            worktree_count,
            has_supervisor,
            is_worker,
        );
        let mut l1_intake = self.control.l1.evaluate(&l1_features, is_worker);
        if let Some(ref hook) = self.hook {
            hook.on_intake(&prompt_structure, &l0_intake, &mut l1_intake);
        }

        let repo_hubs_recalled = if l1_intake.repo_graph_top_k > 0 {
            select_top_repo_hubs(
                &self.workspace_root,
                user_prompt,
                &prompt_vec,
                &prompt_structure.explicit_files,
                self.embedder.as_ref(),
                &self.control.l1,
                l1_intake.repo_graph_top_k,
            )
        } else {
            Vec::new()
        };

        // --- Layer 1b: Conformal Episodic Lesson Memory ---
        let (episodic_block, mut episodic_memory) = if (!is_worker
            && self.config.control.enable_l1b_episodic)
            || episodic_force_k.is_some()
        {
            self.control.l1b.recall_for_turn(
                &prompt_vec,
                &prompt_structure.explicit_files,
                l0_intake.novelty_01,
                episodic_force_k,
            )
        } else {
            (None, EpisodicMemoryTrace::default())
        };
        if let Some(ref hook) = self.hook {
            hook.on_episodic_intake(&episodic_memory);
            hook.observe_intake(&l0_intake, &l0b_intake, &l1_intake, &episodic_memory);
        }

        // Freeze external MCP tool schemas once at session/turn intake so mid-turn regime
        // transitions AND multi-turn history epochs never expand or reorder the `tools` KV prefix.
        if let Some(ref ext) = self.external_tools
            && self.history.is_empty()
        {
            let disable_scoping = self.hook.as_ref().is_some_and(|h| h.disables_mcp_scoping());
            let _ = ext.freeze_for_turn(&prompt_vec, !disable_scoping);
        }

        // Build append-only message-native conversation buffer (100% KV prefix-cache safe).
        // Keep `System` strictly invariant across turns AND parallel workers so all requests share
        // the exact `[tools + System]` KV prefix; attach turn-specific `[Repo Graph]`, `[Episodic
        // Lessons]`, and worker-slice instructions to the `User` message instead.
        let mut messages = Vec::with_capacity(16);
        let sys_text = match self.config.parent_system_block.as_ref() {
            Some(inherited) => inherited.clone(),
            None => {
                let manifest_summary = summarize_workspace_manifests(&self.workspace_root);
                let workspace_label = if is_worker {
                    "<isolated-worker-sandbox>".to_string()
                } else {
                    self.workspace_root.display().to_string()
                };
                format!(
                    "{}\nWorkspace root: {}\nWorkspace manifests: {}",
                    self.config.system_prompt, workspace_label, manifest_summary,
                )
            },
        };
        messages.push(ChatMessage::System {
            content: sys_text.clone(),
        });

        // L1 controls continuity. The old history window sets an upper cost bound.
        let use_memory = !is_worker && self.config.control.enable_l1b_episodic;
        let history_enabled = !self.history.is_empty()
            && (l1_intake.episodic_turns_k > 0 || self.history_prefix_active);
        if history_enabled {
            self.history_prefix_active = true;
            let base_turns = l1_intake.episodic_turns_k.max(4);
            let sawtooth_cap = (base_turns * 2) + 4;
            let active_msgs = self.history.len().saturating_sub(self.history_epoch_start);
            if active_msgs > sawtooth_cap {
                let retain_msgs = (base_turns * 2).min(self.history.len()) & !1;
                self.history_epoch_start = self.history.len().saturating_sub(retain_msgs.max(2));
            }
        }
        let mut memory = if use_memory {
            let trace = telemetry::memory_recall(|| {
                if history_enabled {
                    self.memory.select(
                        &self.session_id,
                        &self.history,
                        self.history_epoch_start,
                        user_prompt,
                        &prompt_vec,
                        &mut messages,
                    )
                } else {
                    memory::MemoryTrace {
                        indexed_turns: self.memory.len(),
                        ..Default::default()
                    }
                }
            });
            if let Some(hook) = &self.hook {
                hook.on_memory_recall(&trace);
            }
            trace
        } else {
            if history_enabled {
                messages.extend_from_slice(&self.history[self.history_epoch_start..]);
            }
            memory::MemoryTrace::default()
        };
        let mut turn_user_text = String::new();
        if let Some(graph_block) = format_repo_graph_block(&repo_hubs_recalled) {
            turn_user_text.push_str(&graph_block);
            turn_user_text.push_str("\n\n");
        }
        if let Some(ep_blk) = episodic_block {
            turn_user_text.push_str(&ep_blk);
            turn_user_text.push_str("\n\n");
        }
        let prompt_index = messages.len();
        turn_user_text.push_str(user_prompt);
        messages.push(ChatMessage::User {
            content: format!("{hint}{turn_user_text}"),
        });

        // --- Per-Step Loop State ---
        let mut steps = Vec::new();
        let mut worker_reports = Vec::new();
        let mut macro_transitions = Vec::new();
        let mut files_read: HashSet<String> = HashSet::new();
        let mut files_mutated: HashSet<String> = HashSet::new();
        let mut failed_writes = HashSet::new();
        let mut blocked_search_steps = 0;
        let mut total_usage = planning.as_ref().map(|p| p.usage).unwrap_or_default();
        let mut last_prompt_tokens: Option<u32> = None;
        let mut prev_was_read_search = false;
        let mut prev_was_mutation = false;
        let mut prev_was_verify = false;
        let mut acute_verify_or_tool_fail = false;
        let mut had_any_midturn_problem = false;
        let mut last_verify_cmd: Option<String> = None;
        let mut prev_parse_failed = false;
        let mut prev_cap_ratio = 0.0f32;
        let mut prev_reasoning_ratio = 0.0f32;
        let mut prev_truncated_empty = false;
        let mut prev_truncated_payload = false;
        let mut prev_check_errors: Option<usize> = None;
        let mut last_tool_output_vec: Option<BlinkVector> = None;
        let mut latest_error_vec: Option<BlinkVector> = None;
        let mut previous_regime: Option<StepRegime> = None;
        let mut healthy_streak = false;
        let mut fan_out_cooldown = 0usize;
        let mut fan_out_triggers = 0usize;
        let mut fan_out_hint_emitted = false;
        let mut fan_out_directive_step: Option<usize> = None;
        let mut force_jobs_attempted = false;
        let mut owned_done_step: Option<usize> = None;
        let mut owned_done_hint_emitted = false;
        let mut l3b_root_hint_emitted = false;
        let has_retained_history = messages.len() > 2;
        let mut coder_kv_warmed =
            !is_worker && self.session_coder_kv_warmed && has_retained_history;
        let effective_cache_key = self
            .config
            .prompt_cache_key
            .clone()
            .unwrap_or_else(|| self.session_id.clone());
        let mut parse_retries = 0usize;
        let mut last_rejection = None;
        let mut episode = Episode::default();
        // A frozen evaluation can evolve within a turn without modifying the session.
        let mut transient = None;
        if online && self.circuit.is_none() {
            self.circuit = Some(Circuit::new()?);
        } else if !is_worker && !online {
            transient = Some(match self.circuit.as_ref() {
                Some(saved) => Circuit::from_snapshot(&saved.snapshot())?,
                None => Circuit::new()?,
            });
        }
        let mut trunc_retries = 0usize;
        let mut trace_for_l5: Vec<([f32; 16], StepRegime, [bool; L3_ARMS])> = Vec::new();

        // Prime `L2` at turn start with a neutral step-0 start event.
        let mut l2_state = {
            let mut init_ev = [0.0f32; L2_EVENT_DIM];
            init_ev[ev::STEP_STARTED] = 1.0;
            self.control.l2.advance(&init_ev, false)
        };

        let mut final_response = String::new();
        let mut stop_reason = "max_steps".to_string();
        let mut completed_cleanly = false;
        let max_steps = self.config.budgets.max_steps.max(1)
            - usize::from(planning.as_ref().is_some_and(|p| p.status != "skipped"));
        let effective_read_only = if self.config.control.enable_l0b_probes {
            l0b_intake.p_read_only >= 0.55
        } else {
            prompt_structure.is_read_only
        };

        for step_idx in 0..max_steps {
            if self.is_cancelled() {
                stop_reason = "cancelled".to_string();
                break;
            }
            if total_usage.total_tokens as u64 >= self.config.budgets.max_total_tokens {
                stop_reason = "budget_tokens_exhausted".to_string();
                break;
            }

            let step_timer = Instant::now();

            // --- Layer 6: Sawtooth KV-Safe Working-Memory Salience Compaction ---
            let mut l6_fold = if !is_worker && self.config.control.enable_l6_compaction {
                let max_ctx_bytes = (self.config.budgets.max_context_tokens as usize) * 4;
                self.control.l6.maybe_compact(
                    step_idx,
                    &mut messages,
                    max_ctx_bytes,
                    &prompt_vec,
                    latest_error_vec.as_ref(),
                    &files_mutated,
                    l2_state.stall_hazard_01,
                    self.embedder.as_ref(),
                    self.config.control.l6_min_fold_bytes,
                )
            } else {
                L6FoldTrace::default()
            };
            if let Some(ref hook) = self.hook {
                hook.on_l6_compaction(step_idx, &mut messages, &mut l6_fold);
            }
            if l6_fold.triggered {
                debug_l6_tripwire(&L6DebugTripwireView {
                    step_index: step_idx,
                    reason: l6_fold.trigger_reason.as_deref().unwrap_or("l6_fold"),
                    trace: &l6_fold,
                });
            }

            let prompt_bytes: usize = messages.iter().map(ChatMessage::approx_bytes).sum();
            let ctx_util = match last_prompt_tokens {
                Some(pt) => (pt as f32 / self.config.budgets.max_context_tokens.max(1) as f32)
                    .clamp(0.0, 1.0),
                None => (prompt_bytes as f32 / 400_000.0).clamp(0.0, 1.0),
            };
            let steps_rem = (max_steps - step_idx) as f32 / (max_steps as f32);
            let tok_rem = 1.0
                - (total_usage.total_tokens as f32
                    / self.config.budgets.max_total_tokens.max(1) as f32);
            let budget_rem = steps_rem.min(tok_rem).clamp(0.0, 1.0);

            let multi_file_scope = prompt_structure.explicit_files.len() >= 4
                || (files_mutated.len() >= 3 && files_read.len() >= 4)
                || prev_truncated_payload;
            let mut fan_out_viable = !is_worker
                && (has_supervisor || prev_truncated_payload)
                && multi_file_scope
                && !effective_read_only
                && fan_out_cooldown == 0
                && fan_out_triggers < self.config.control.max_fan_out_triggers_per_turn
                && (max_steps - step_idx) >= 3;

            // --- Layer 3b: Subgraph Coupling & Conflict-Free Fan-Out Partitioner ---
            let l3b_disabled = self
                .hook
                .as_ref()
                .is_some_and(|h| h.disables_l3b_partitioner());
            let mut l3b_partition =
                if fan_out_viable && self.config.control.enable_l3b_partitioner && !l3b_disabled {
                    let cands =
                        collect_partition_candidates(&prompt_structure, &repo_hubs_recalled);
                    let coupling = analyze_file_coupling(
                        &self.workspace_root,
                        &cands,
                        &files_mutated,
                        self.embedder.as_ref(),
                    );
                    self.control
                        .l3b
                        .evaluate(&coupling, l0_intake.novelty_01, budget_rem)
                } else {
                    PartitionTrace::default()
                };
            if l3b_partition.vetoed_fanout {
                fan_out_viable = false;
            }

            let mut instant = [0.0f32; L3_INSTANT_DIM];
            instant[s::BIAS_UNIT] = 1.0;
            instant[s::L0_NOVELTY] = if step_idx == 0 && prompt_structure.explicit_files.len() < 4 {
                l0_intake.novelty_01.min(0.5)
            } else {
                l0_intake.novelty_01
            };
            instant[s::L1_DEEP_HINT] =
                f32::from(u8::from(l1_intake.step0_deep_hint && step_idx == 0));
            instant[s::L1_FANOUT_ARMED] = f32::from(u8::from(l1_intake.arm_fan_out));
            instant[s::PROMPT_SCOPE_NORM] = log_norm(prompt_structure.explicit_files.len(), 10.0);
            instant[s::STEP_INDEX_NORM] = log_norm(step_idx, 24.0);
            instant[s::IS_FIRST_STEP] = if step_idx == 0 { 1.0 } else { 0.0 };
            instant[s::CONTEXT_UTILIZATION] = ctx_util;
            instant[s::BUDGET_REMAINING] = budget_rem;
            instant[s::FILES_READ_NORM] = log_norm(files_read.len(), 16.0);
            instant[s::FILES_MUTATED_NORM] = log_norm(files_mutated.len(), 8.0);
            instant[s::PREV_WAS_READ_SEARCH] = f32::from(u8::from(prev_was_read_search));
            instant[s::PREV_WAS_MUTATION] = f32::from(u8::from(prev_was_mutation));
            instant[s::PREV_WAS_VERIFY] = f32::from(u8::from(prev_was_verify));
            instant[s::ACUTE_VERIFY_OR_TOOL_FAIL] = f32::from(u8::from(acute_verify_or_tool_fail));
            instant[s::PREV_PARSE_FAILED] = f32::from(u8::from(prev_parse_failed));
            instant[s::PREV_CAP_RATIO] = prev_cap_ratio;
            instant[s::PREV_REASONING_RATIO] = prev_reasoning_ratio;
            instant[s::PREV_TRUNCATED_EMPTY] = f32::from(u8::from(prev_truncated_empty));
            instant[s::FAN_OUT_VIABLE] = f32::from(u8::from(fan_out_viable));

            let recover_allowed = step_idx > 0
                && (prev_truncated_empty || prev_cap_ratio >= 0.72 || prev_reasoning_ratio >= 0.85);
            let mut mask = RegimeMask {
                allowed: [true, true, true, recover_allowed, fan_out_viable],
                previous_regime,
                healthy_streak,
            };

            let step_override = self
                .hook
                .as_ref()
                .and_then(|h| h.before_step(step_idx, &mut instant, &mut mask));

            let current_macro_state = L5EpisodeCritic::encode_macro_state(
                !files_mutated.is_empty(),
                acute_verify_or_tool_fail,
                multi_file_scope,
                recover_allowed,
            );
            let critic_offsets_i8 = self
                .control
                .l5
                .advantage_logit_offsets_i8(current_macro_state, &mask.allowed);
            let cortex = if let Some(circuit) = transient
                .as_mut()
                .or(self.circuit.as_mut())
                .filter(|_| !is_worker)
            {
                let gain = self
                    .hook
                    .as_ref()
                    .map_or(DEFAULT_GAIN, |hook| hook.cortex_gain());
                let input = last_tool_output_vec.as_ref().unwrap_or(&control_vec);
                Some(circuit.predict(&self.cortex, &episode, &input.f32_vec, gain)?)
            } else {
                None
            };
            let inputs_28 = crate::layers::L3StepPolicy::stitch_inputs(&instant, &l2_state);
            let mut l3_out = self.control.l3.evaluate_with_cortex(
                &inputs_28,
                mask,
                &self.config.routes,
                &self.config.budgets,
                &self.config.control,
                has_supervisor,
                critic_offsets_i8,
                l2_state.surprise_q16,
                cortex,
            );

            let mut override_applied = None;
            if let Some(ov) = step_override {
                override_applied = ov.label.or_else(|| Some("hook_override".to_string()));
                if let Some(forced) = ov.force_applied_regime {
                    l3_out.applied_regime = forced;
                    l3_out.abstained = forced.is_none();
                    l3_out.dispatch = crate::layers::l3_step_policy::project_dispatch_plan(
                        forced,
                        &inputs_28,
                        &self.config.routes,
                        &self.config.budgets,
                        has_supervisor,
                    );
                }
            }

            // KV-Cache-Aware Monotonic Model-Tier Ratchet (Cascade Routing arXiv:2410.10347v6 + StepKV arXiv:2609.22158v2):
            // Once the coder/deep tier has warmed its prompt KV cache in this turn, keep `model` on the warm
            // coder tier during subsequent `Scout` steps while preserving `Scout`'s fast `Low` effort & `4,096` cap.
            // (Cycle 6 live A/B confirmed starting Step 0 on `scout` outperforms speculative Step-0 `coder` warmup.)
            if coder_kv_warmed
                && override_applied.is_none()
                && l3_out.applied_regime == Some(StepRegime::Scout)
                && self.config.routes.scout != self.config.routes.coder
            {
                l3_out.dispatch.model = self.config.routes.coder.clone();
            }

            if let Some(hook) = &self.hook {
                hook.observe_policy(
                    step_idx,
                    &l2_state,
                    &mask,
                    &l3_out,
                    &l3b_partition,
                    &l6_fold,
                );
            }
            fan_out_cooldown = fan_out_cooldown.saturating_sub(1);
            let mut directive_injected = inject_regime_directives(
                &l3_out,
                &l3b_partition,
                &mut messages,
                &mut fan_out_hint_emitted,
            );
            if directive_injected.as_deref() == Some("fan_out_parallel") {
                fan_out_directive_step = Some(step_idx);
            }
            if directive_injected.is_none()
                && l3b_partition.vetoed_fanout
                && !l3b_root_hint_emitted
                && let Some(root_hint) =
                    L3bSubgraphPartitioner::format_root_first_directive(&l3b_partition)
            {
                l3b_root_hint_emitted = true;
                messages.push(ChatMessage::User { content: root_hint });
                directive_injected = Some("l3b_root_first_veto".to_string());
            }

            if let Some(applied) = l3_out.applied_regime {
                previous_regime = Some(applied);
                trace_for_l5.push((l3_out.hidden_16, applied, mask.allowed));
                macro_transitions.push(MacroStepTransition {
                    state: current_macro_state,
                    regime: applied,
                    step_penalty_milli: -20,
                });
            }

            let (mut tools, tool_schema_scope) = self.assemble_step_tools(
                is_worker,
                has_supervisor,
                l3_out.dispatch.highlight_jobs_tool,
                l3_out.applied_regime,
                &prompt_vec,
                last_tool_output_vec.as_ref(),
            );
            // Break the inline script loop. Restore shell after a successful response.
            if last_rejection == Some(ToolFailure::ShellJson) {
                tools.retain(|tool| tool.name != "shell");
            }
            // After a failed edit, steer an undeclared call back to exact read/edit.
            if last_rejection == Some(ToolFailure::Undeclared) && !failed_writes.is_empty() {
                tools.retain(|tool| matches!(tool.name.as_str(), "file_read" | "file_edit"));
            }
            // Two consecutive search-only steps were rejected. Let the model
            // change strategy without paying for more identical search attempts.
            if blocked_search_steps >= 2 {
                if let [path] = prompt_structure.explicit_files.as_slice()
                    && let Ok((full, rel)) =
                        crate::tools::resolve_confined_path(&self.workspace_root, path)
                    && full.is_file()
                    && !files_read.contains(&rel)
                    && files_mutated.is_empty()
                {
                    tools.retain(|t| t.name == "file_read");
                } else {
                    tools.retain(|t| t.name != "rg");
                }
                directive_injected.get_or_insert_with(|| "search_cooldown".to_string());
            }
            // Enforce the fan-out directive: after one discovery step following the directive, a
            // still-active `FanOutDecompose` regime forces a named `jobs` call instead of letting the
            // model serialize reads/edits across every target file (Cycle 4 `four_module` regression).
            let force_jobs = !is_worker
                && has_supervisor
                && fan_out_hint_emitted
                && !prev_parse_failed
                && !force_jobs_attempted
                && l3_out.applied_regime == Some(StepRegime::FanOutDecompose)
                && fan_out_directive_step.is_some_and(|d| d < step_idx);
            // Workers whose owned files are all edited get one free refinement step, then a
            // concise-summary nudge, then tool calls are disabled so they cannot wander.
            if is_worker
                && let Some(done) = owned_done_step
                && step_idx > done
                && !owned_done_hint_emitted
            {
                owned_done_hint_emitted = true;
                messages.push(ChatMessage::User {
                    content: format!(
                        "STRATEGY_HINT (worker_done): Your assigned file(s) {:?} are edited. If the edit is correct, reply now with a one-line summary; do not read or edit other files.",
                        self.config.worker_owned_paths
                    ),
                });
                directive_injected.get_or_insert_with(|| "worker_done".to_string());
            }
            let synthesized_jobs = if force_jobs {
                synthesize_l3b_jobs_call(
                    &l3b_partition,
                    &files_mutated,
                    &self.workspace_root,
                    self.config.budgets.max_parallel_workers,
                    step_idx,
                )
            } else {
                None
            };
            let tool_choice = if force_jobs {
                force_jobs_attempted = true;
                // Groq validates named `tool_choice` post hoc rather than constraining decoding
                // (live: "attempted to call tool 'file_edit' which does not match
                // request.tool_choice: 'jobs'"), so the schema itself must expose only `jobs`.
                tools.retain(|t| t.name == "jobs");
                let tag = if synthesized_jobs.is_some() {
                    "l3b_synthesized_jobs"
                } else {
                    "force_jobs"
                };
                directive_injected.get_or_insert_with(|| tag.to_string());
                ToolChoicePolicy::Function("jobs".to_string())
            } else if is_worker && owned_done_step.is_some_and(|d| step_idx >= d + 2) {
                ToolChoicePolicy::None
            } else {
                ToolChoicePolicy::Auto
            };
            let gen_params = GenerationParams {
                model: l3_out.dispatch.model.clone(),
                effort: l3_out.dispatch.effort,
                temperature: l3_out.dispatch.temperature,
                max_output_tokens: l3_out.dispatch.max_output_tokens,
                tool_choice,
                send_reasoning_effort: self.config.endpoint.send_reasoning_effort,
                prompt_cache_key: Some(effective_cache_key.clone()),
            };

            let applied_arm_str = l3_out.applied_regime.map_or("baseline", |r| r.as_str());
            let infer_span = tracing::info_span!(
                "gen_ai.client.infer",
                "gen_ai.system" = self.transport.system_name(),
                "gen_ai.operation.name" = "chat",
                "gen_ai.request.model" = %gen_params.model,
                "gen_ai.response.model" = tracing::field::Empty,
                "gen_ai.usage.input_tokens" = tracing::field::Empty,
                "gen_ai.usage.output_tokens" = tracing::field::Empty,
                "gen_ai.usage.cached_tokens" = tracing::field::Empty,
                "gen_ai.response.finish_reasons" = tracing::field::Empty,
                "spec_ai.tool.failure" = tracing::field::Empty,
                "spec_ai.cache.hit_pct" = tracing::field::Empty,
                "spec_ai.cache.wire_hit_pct" = tracing::field::Empty,
                "spec_ai.cache.break_reason" = tracing::field::Empty,
                "spec_ai.cache.prompt_cache_key" = %effective_cache_key,
                "spec_ai.step_controller.mode" = "advise",
                "spec_ai.step_controller.predicted_arm" = l3_out.predicted_regime.as_str(),
                "spec_ai.step_controller.applied_arm" = applied_arm_str,
                "spec_ai.step_controller.uncertainty_u16" = i64::from(l3_out.margin_uncertainty_u16),
                "spec_ai.step_controller.temporal_u8" = i64::from(l3_out.temporal_uncertainty_u8),
                "spec_ai.step_controller.abstained" = l3_out.abstained,
                "spec_ai.step_controller.model" = %gen_params.model,
                "spec_ai.step_controller.effort" = gen_params.effort.as_str(),
                "spec_ai.step_controller.temperature" = f64::from(gen_params.temperature),
                "spec_ai.step_controller.max_tokens" = i64::from(gen_params.max_output_tokens),
                "spec_ai.tinymind.l0_novelty" = f64::from(l0_intake.novelty_01),
                "spec_ai.tinymind.l2_stall_hazard" = f64::from(l2_state.stall_hazard_01),
                "spec_ai.tinymind.l2_trunc_hazard" = f64::from(l2_state.trunc_hazard_01),
                "spec_ai.tinymind.l6_fold_epoch" = i64::from(l6_fold.fold_epoch),
            );

            let hook_for_delta = self.hook.clone();
            let mut delta_cb = |chunk: &StreamChunk| {
                if let Some(ref h) = hook_for_delta {
                    h.on_stream_delta(step_idx, chunk);
                }
            };
            let pre_kv_cache = if synthesized_jobs.is_some() {
                KvCacheTelemetry::default()
            } else {
                self.cache_meter.observe_request_for_stream(
                    &self.session_id,
                    &messages,
                    &tools,
                    &gen_params,
                )
            };
            let completion_res = if let Some(call) = synthesized_jobs {
                // `L3b` already holds a conflict-free partition: dispatch it directly without an
                // LLM round-trip (zero tokens, no schema-compliance risk).
                Ok((
                    LlmCompletion {
                        model: "spec-ai-next/l3b-partitioner".to_string(),
                        content: String::new(),
                        reasoning: None,
                        tool_calls: vec![call],
                        finish_reason: "tool_calls".to_string(),
                        usage: TokenCounts::default(),
                    },
                    StreamHealthTrace::default(),
                ))
            } else {
                if let Some(hook) = &self.hook {
                    hook.inference_request(
                        step_idx,
                        &gen_params,
                        &messages,
                        &tools,
                        prompt_index,
                        user_prompt,
                    );
                }
                let result = tokio::select! {
                    biased;
                    () = cancelled(self.cancel_flag.as_deref()) => {
                        stop_reason = "cancelled".into();
                        break;
                    }
                    response = self.transport.complete_streaming(
                        &messages,
                        &tools,
                        &gen_params,
                        step_idx,
                        self.delegation_depth,
                        Some(&mut delta_cb),
                    )
                    .instrument(infer_span.clone()) => response,
                };
                if let (Some(hook), Err(TransportError::ToolCall(reason))) = (&self.hook, &result) {
                    hook.inference_rejected(step_idx, *reason);
                } else if let Some(hook) = &self.hook {
                    hook.inference_finished(step_idx, result.as_ref().ok().map(|(c, _)| c.usage));
                }
                result
            };
            let duration_ms = step_timer.elapsed().as_millis() as u64;

            if let Err(TransportError::ToolCall(reason)) = &completion_res {
                infer_span.record("spec_ai.tool.failure", tracing::field::display(reason));
            }
            let (completion, stream_health) = match completion_res {
                Ok((comp, sh)) => {
                    infer_span.record("gen_ai.response.model", comp.model.as_str());
                    infer_span.record(
                        "gen_ai.usage.input_tokens",
                        i64::from(comp.usage.prompt_tokens),
                    );
                    infer_span.record(
                        "gen_ai.usage.output_tokens",
                        i64::from(comp.usage.completion_tokens),
                    );
                    infer_span.record(
                        "gen_ai.usage.cached_tokens",
                        i64::from(comp.usage.cached_tokens),
                    );
                    infer_span.record(
                        "gen_ai.response.finish_reasons",
                        comp.finish_reason.as_str(),
                    );
                    let kv_fin = pre_kv_cache.clone().with_provider_usage(comp.usage);
                    let is_scripted_sys = self.transport.system_name() == "scripted";
                    infer_span.record(
                        "spec_ai.cache.hit_pct",
                        f64::from(kv_fin.effective_hit_pct(is_scripted_sys)),
                    );
                    infer_span.record("spec_ai.cache.wire_hit_pct", f64::from(kv_fin.wire_hit_pct));
                    infer_span.record(
                        "spec_ai.cache.break_reason",
                        kv_fin.prefix_break_reason.as_deref().unwrap_or("none"),
                    );
                    (comp, sh)
                },
                Err(err) if err.is_tool_use_failed() => {
                    let rejection = match err {
                        TransportError::ToolCall(reason) => Some(reason),
                        _ => None,
                    };
                    episode.observe(match rejection {
                        Some(ToolFailure::Undeclared) => Event::UnknownTool,
                        Some(
                            ToolFailure::ArgumentJson
                            | ToolFailure::LocalArguments
                            | ToolFailure::ShellJson,
                        ) => Event::Arguments,
                        _ => Event::Schema,
                    });
                    if online
                        && let (Some(circuit), Some(prediction)) =
                            (&mut self.circuit, &mut l3_out.cortex)
                    {
                        prediction.update = Some(circuit.observe(episode.current()));
                    }
                    // A repeated category gets one different recovery strategy.
                    let repeated = rejection.is_some() && rejection == last_rejection;
                    let exhausted =
                        parse_retries >= MAX_PARSE_RETRIES || (repeated && parse_retries >= 2);
                    parse_retries += 1;
                    prev_parse_failed = true;
                    had_any_midturn_problem = true;
                    healthy_streak = false;
                    let mut ev_16 = [0.0f32; L2_EVENT_DIM];
                    ev_16[ev::TOOL_PARSE_FAILED] = 1.0;
                    let (l2_after, l2_feedback) =
                        self.control.l2.advance_with_feedback(&ev_16, online);
                    if l3_out.applied_regime.is_some()
                        && let Some(last_tr) = macro_transitions.last_mut()
                    {
                        last_tr.step_penalty_milli =
                            compute_bcae_step_reward_milli(0, 0.0, false, true, false, true);
                    }
                    let delta = if online {
                        self.control.l3.train_counterfactual_masked(
                            &l3_out.hidden_16,
                            &[0.45, 0.55, 0.0, 0.0, 0.0],
                            [true, true, true, false, false],
                            0.80,
                            &self.config.control,
                        )
                    } else {
                        0.0
                    };
                    let frame = StepControlFrame {
                        step_index: step_idx,
                        delegation_depth: self.delegation_depth,
                        instant_sensors: instant,
                        mask,
                        l2_before: l2_state,
                        l2_after,
                        l2_feedback,
                        l3: l3_out,
                        l3b_partition,
                        l6_fold,
                        override_applied,
                        directive_injected: Some(
                            if exhausted {
                                "tool_use_failed_exhausted"
                            } else {
                                "tool_use_failed_repair"
                            }
                            .into(),
                        ),
                        policy_verdicts: Vec::new(),
                        l4_traces: Vec::new(),
                        tools_executed: Vec::new(),
                        tool_schema_scope,
                        stream_health: StreamHealthTrace::default(),
                        response_model: gen_params.model,
                        assistant_content: format!("[transport_error] {}", err.public_summary()),
                        assistant_reasoning: None,
                        finish_reason: "tool_use_failed".to_string(),
                        usage: TokenCounts::default(),
                        kv_cache: pre_kv_cache,
                        online_update_trigger: online.then(|| "tool_use_failed".to_string()),
                        weight_delta_l2: delta,
                        duration_ms,
                    };
                    record_step_otel_metrics(&frame);
                    if let Some(ref hook) = self.hook {
                        hook.after_step(&frame);
                    }
                    steps.push(frame);
                    l2_state = l2_after;
                    if exhausted {
                        stop_reason = "tool_use_failed_exhausted".to_string();
                        final_response = "I couldn't finish because repeated tool calls were rejected. Any changes already written remain in the workspace.".into();
                        completed_cleanly = false;
                        break;
                    }
                    // Avoid accumulating provider payloads and duplicate schema lists.
                    let hint = match rejection {
                        Some(ToolFailure::ShellJson) => {
                            "Invalid shell JSON. Use file_write for a temporary script now, then run it by path."
                        },
                        Some(ToolFailure::Undeclared) => {
                            "Unknown tool. Use the exact declared name without a namespace."
                        },
                        Some(ToolFailure::ArgumentJson | ToolFailure::LocalArguments) => {
                            "Invalid arguments. Use one JSON object. Split long calls into smaller edits."
                        },
                        Some(ToolFailure::Validation) => {
                            "Match the declared schema. Use required fields only."
                        },
                        None => "Use a declared tool name and valid JSON arguments.",
                    };
                    last_rejection = rejection;
                    let content = if rejection == Some(ToolFailure::Undeclared)
                        && !failed_writes.is_empty()
                        && !repeated
                    {
                        "TOOL_VALIDATION_ERROR: Use file_read to inspect the current file, then file_edit with a short unique match.".to_string()
                    } else if repeated
                        && matches!(
                            rejection,
                            Some(ToolFailure::ArgumentJson | ToolFailure::LocalArguments)
                        )
                        && !effective_read_only
                        && tools.iter().any(|t| t.name == "file_edit")
                        && tools.iter().any(|t| t.name == "file_read")
                    {
                        "TOOL_VALIDATION_ERROR: Use one short JSON call. For a known edit target, file_read it directly if needed. In file_edit include unique neighboring text unchanged in both strings.".to_string()
                    } else if repeated {
                        let names = tools.iter().map(|t| t.name.as_str()).collect::<Vec<_>>();
                        format!(
                            "TOOL_VALIDATION_ERROR: Switch approach. Use one short call from [{}] with required fields only, or explain what remains incomplete.",
                            names.join(", ")
                        )
                    } else {
                        format!("TOOL_VALIDATION_ERROR: {hint}")
                    };
                    if parse_retries > 1
                        && let Some(ChatMessage::User { content: previous }) = messages.last_mut()
                        && previous.starts_with("TOOL_VALIDATION_ERROR:")
                    {
                        *previous = content;
                    } else {
                        messages.push(ChatMessage::User { content });
                    }
                    continue;
                },
                Err(err) => return Err(err.into()),
            };

            parse_retries = 0;
            last_rejection = None;
            prev_parse_failed = false;
            total_usage.accumulate(completion.usage);
            if completion.usage.prompt_tokens > 0 {
                last_prompt_tokens = Some(completion.usage.prompt_tokens);
                if gen_params.model == self.config.routes.coder
                    || gen_params.model == self.config.routes.deep
                {
                    coder_kv_warmed = true;
                    self.session_coder_kv_warmed |= !is_worker;
                }
            }
            let step_kv_cache = pre_kv_cache.with_provider_usage(completion.usage);

            let denom = gen_params.max_output_tokens.max(1) as f32;
            prev_cap_ratio = (completion.usage.completion_tokens as f32 / denom).clamp(0.0, 1.0);
            let r_bytes = completion.reasoning.as_ref().map_or(0, String::len);
            let c_bytes = completion.content.len();
            let t_bytes: usize = completion
                .tool_calls
                .iter()
                .map(|tc| tc.arguments.to_string().len())
                .sum();
            let tot_bytes = r_bytes + c_bytes + t_bytes;
            prev_reasoning_ratio = if tot_bytes > 0 {
                (r_bytes as f32 / tot_bytes as f32).clamp(0.0, 1.0)
            } else {
                0.0
            };

            // Handle empty length truncation OR mid-stream spin-abort via `CompactRecover`.
            if completion.is_empty_length_truncation()
                && trunc_retries < MAX_EMPTY_TRUNCATION_RETRIES
            {
                trunc_retries += 1;
                prev_truncated_empty = true;
                prev_truncated_payload = false;
                prev_cap_ratio = 1.0;
                prev_reasoning_ratio = 1.0;
                had_any_midturn_problem = true;
                healthy_streak = false;

                let mut ev_16 = [0.0f32; L2_EVENT_DIM];
                ev_16[ev::TRUNCATED_EMPTY] = 1.0;
                ev_16[ev::OUTPUT_CAP_SATURATION] = 1.0;
                ev_16[ev::REASONING_TOKEN_RATIO] = 1.0;
                let (l2_after, l2_feedback) = self.control.l2.advance_with_feedback(&ev_16, online);
                if l3_out.applied_regime.is_some()
                    && let Some(last_tr) = macro_transitions.last_mut()
                {
                    last_tr.step_penalty_milli = compute_bcae_step_reward_milli(
                        completion.usage.completion_tokens,
                        0.0,
                        false,
                        false,
                        false,
                        true,
                    );
                }

                let targets = empty_truncation_l3_targets(l3_out.applied_regime);
                let delta = if online {
                    self.control.l3.train_counterfactual_masked(
                        &l3_out.hidden_16,
                        &targets,
                        [true, true, true, true, false],
                        1.0,
                        &self.config.control,
                    )
                } else {
                    0.0
                };

                let trigger_tag = if stream_health.spin_aborted {
                    "stream_spin_abort"
                } else {
                    "length_empty"
                };
                let frame = StepControlFrame {
                    step_index: step_idx,
                    delegation_depth: self.delegation_depth,
                    instant_sensors: instant,
                    mask,
                    l2_before: l2_state,
                    l2_after,
                    l2_feedback,
                    l3: l3_out,
                    l3b_partition,
                    l6_fold,
                    override_applied,
                    directive_injected: Some("empty_length_recovery".to_string()),
                    policy_verdicts: Vec::new(),
                    l4_traces: Vec::new(),
                    tools_executed: Vec::new(),
                    tool_schema_scope,
                    stream_health,
                    response_model: completion.model,
                    assistant_content: String::new(),
                    assistant_reasoning: completion.reasoning,
                    finish_reason: completion.finish_reason,
                    usage: completion.usage,
                    kv_cache: step_kv_cache,
                    online_update_trigger: online.then(|| trigger_tag.to_string()),
                    weight_delta_l2: delta,
                    duration_ms,
                };
                record_step_otel_metrics(&frame);
                if let Some(ref hook) = self.hook {
                    hook.after_step(&frame);
                }
                steps.push(frame);
                l2_state = l2_after;
                messages.push(ChatMessage::User {
                    content: "OUTPUT_TRUNCATED: Your previous response hit a reasoning spin or token limit before emitting a tool call or answer. Think briefly and emit one concrete tool call or final answer.".to_string(),
                });
                continue;
            }

            trunc_retries = 0;
            prev_truncated_empty = false;
            prev_truncated_payload = completion.is_length_truncated();

            messages.push(ChatMessage::Assistant {
                content: completion.content.clone(),
                reasoning: completion.reasoning.clone(),
                tool_calls: completion.tool_calls.clone(),
            });

            if completion.tool_calls.is_empty() {
                final_response = completion.content.clone();
                stop_reason = completion.finish_reason.clone();
                completed_cleanly =
                    !completion.is_length_truncated() && prev_check_errors.unwrap_or(0) == 0;
                let frame = StepControlFrame {
                    step_index: step_idx,
                    delegation_depth: self.delegation_depth,
                    instant_sensors: instant,
                    mask,
                    l2_before: l2_state,
                    l2_after: l2_state,
                    l2_feedback: None,
                    l3: l3_out,
                    l3b_partition,
                    l6_fold,
                    override_applied,
                    directive_injected,
                    policy_verdicts: Vec::new(),
                    l4_traces: Vec::new(),
                    tools_executed: Vec::new(),
                    tool_schema_scope,
                    stream_health,
                    response_model: completion.model,
                    assistant_content: completion.content,
                    assistant_reasoning: completion.reasoning,
                    finish_reason: completion.finish_reason,
                    usage: completion.usage,
                    kv_cache: step_kv_cache,
                    online_update_trigger: None,
                    weight_delta_l2: 0.0,
                    duration_ms,
                };
                record_step_otel_metrics(&frame);
                if let Some(ref hook) = self.hook {
                    hook.after_step(&frame);
                }
                steps.push(frame);
                break;
            }

            // --- Pre-L4 Deterministic Policy Gate (`P2`) -> Layer 4 (`QGbdt`) -> Tool Execution ---
            let mut policy_verdicts = Vec::with_capacity(completion.tool_calls.len());
            let mut l4_traces = Vec::with_capacity(completion.tool_calls.len());
            let mut tools_executed = Vec::with_capacity(completion.tool_calls.len());
            let files_before_step = files_read.len() + files_mutated.len();
            let mut l4_intervened = false;
            let workers_before_step = worker_reports.len();

            for tc in &completion.tool_calls {
                if self.is_cancelled() {
                    break;
                }
                let pol = self.evaluate_pre_l4_policy(tc);
                policy_verdicts.push(pol.clone());
                if let PolicyVerdict::Deny { reason } | PolicyVerdict::ApprovalRequired { reason } =
                    pol
                {
                    let denied_out = ToolExecOutcome {
                        tool_name: tc.name.clone(),
                        call_id: tc.id.clone(),
                        arguments: tc.arguments.clone(),
                        output: reason,
                        succeeded: false,
                        command_failed: true,
                        check_errors: None,
                        files_read: Vec::new(),
                        files_mutated: Vec::new(),
                    };
                    self.notify_tool_complete(step_idx, &denied_out);
                    messages.push(ChatMessage::Tool {
                        tool_call_id: tc.id.clone(),
                        name: tc.name.clone(),
                        content: denied_out.output.clone(),
                    });
                    tools_executed.push(denied_out);
                    continue;
                }

                let canon_tool_name = normalize_builtin_tool_name(&tc.name);
                let sig_text = format!("{canon_tool_name} {}", tc.arguments);
                let sig_vec = self.embedder.embed(&sig_text);
                let escapes =
                    args_escape_workspace(&self.workspace_root, canon_tool_name, &tc.arguments);

                let mut trace = self.control.l4.evaluate_call(
                    canon_tool_name,
                    &tc.arguments,
                    &sig_vec,
                    escapes,
                    self.config.allow_shell && !is_worker,
                    self.delegation_depth,
                );
                if is_worker
                    && let Some(reason) = worker_write_violation(
                        &self.workspace_root,
                        &self.config.worker_owned_paths,
                        canon_tool_name,
                        &tc.arguments,
                    )
                {
                    trace.verdict = ToolGateVerdict::BlockAndSteer { reason };
                }
                if let Some(ref hook) = self.hook {
                    hook.before_tool(step_idx, tc, &mut trace.verdict);
                }

                if self.is_cancelled() {
                    break;
                }
                let outcome = match &trace.verdict {
                    ToolGateVerdict::Allow => {
                        let out = self
                            .execute_allowed_tool_call(
                                tc,
                                user_prompt,
                                &sys_text,
                                &effective_cache_key,
                                &mut total_usage,
                                &mut worker_reports,
                            )
                            .await;
                        track_writes(&mut failed_writes, &self.workspace_root, &out);
                        self.control.l4.record_executed_call(
                            &tc.id,
                            canon_tool_name,
                            &tc.arguments,
                            sig_vec,
                            out.succeeded && !out.command_failed,
                        );
                        self.control
                            .l4
                            .record_external_mutations(canon_tool_name, &out.files_mutated);
                        let _ = self.control.l6.observe_tool_outcome(
                            &tc.id,
                            &out.files_read,
                            &out.files_mutated,
                            online,
                        );
                        out
                    },
                    ToolGateVerdict::DeduplicateCached {
                        prior_call_id,
                        path,
                    } => {
                        l4_intervened = true;
                        ToolExecOutcome {
                            tool_name: tc.name.clone(),
                            call_id: tc.id.clone(),
                            arguments: tc.arguments.clone(),
                            output: format!(
                                "[L4_DEDUPLICATED] '{path}' is unchanged since tool call '{prior_call_id}'; reuse its content above."
                            ),
                            succeeded: true,
                            command_failed: false,
                            check_errors: None,
                            files_read: Vec::new(),
                            files_mutated: Vec::new(),
                        }
                    },
                    ToolGateVerdict::BlockAndSteer { reason } => {
                        l4_intervened = true;
                        ToolExecOutcome {
                            tool_name: tc.name.clone(),
                            call_id: tc.id.clone(),
                            arguments: tc.arguments.clone(),
                            output: reason.clone(),
                            succeeded: false,
                            command_failed: true,
                            check_errors: None,
                            files_read: Vec::new(),
                            files_mutated: Vec::new(),
                        }
                    },
                };

                self.notify_tool_complete(step_idx, &outcome);
                messages.push(ChatMessage::Tool {
                    tool_call_id: tc.id.clone(),
                    name: tc.name.clone(),
                    content: outcome.output.clone(),
                });
                l4_traces.push(trace);
                tools_executed.push(outcome);
            }

            if !tools_executed.is_empty()
                && tools_executed.iter().all(|out| {
                    normalize_builtin_tool_name(&out.tool_name) == "rg"
                        && out.output.starts_with("L4_GATE_BLOCKED:")
                })
            {
                blocked_search_steps += 1;
                if blocked_search_steps == 2 {
                    let content = match prompt_structure.explicit_files.as_slice() {
                        [path] => format!("Repeated searches blocked. If needed call file_read with arguments {}.", serde_json::json!({"path":path})),
                        _ => "Repeated searches blocked. Use file_read on a known path or report what is missing.".into(),
                    };
                    messages.push(ChatMessage::User { content });
                }
            } else {
                blocked_search_steps = 0;
            }

            // Full-file `jobs` artifact previews already put applied content in context: register
            // them with `L4` so an immediate verification re-read is deduplicated.
            if let Some(jobs_call) = tools_executed
                .iter()
                .find(|o| normalize_builtin_tool_name(&o.tool_name) == "jobs")
            {
                for art in worker_reports[workers_before_step..]
                    .iter()
                    .flat_map(|w| w.artifacts.iter())
                    .filter(|a| a.applied_to_parent)
                    .filter(|a| a.preview.as_ref().is_some_and(|p| p.len() == a.bytes))
                {
                    self.control
                        .l4
                        .record_known_content(&art.path, &jobs_call.call_id);
                }
            }

            // Record any worker digest conflicts into `l3b_partition` & supervise `L3b` online!
            let step_conflicts: usize = worker_reports[workers_before_step..]
                .iter()
                .map(|w| w.digest_conflicts)
                .sum();
            l3b_partition.digest_conflicts = step_conflicts;
            if online && worker_reports.len() > workers_before_step && l3b_partition.evaluated {
                self.control.l3b.train_outcome(step_conflicts > 0);
            }
            l6_fold.false_eviction_rereads =
                self.control.l6.snapshot().total_false_evictions as u32;

            // Aggregate step outcomes into `L2` 16d transition event and `L3` sensors.
            let mut all_read_search = !tools_executed.is_empty();
            let mut any_mutation = false;
            let mut any_verify = false;
            let mut any_jobs = false;
            let mut any_tool_err = false;
            let mut any_check_failed = false;
            let mut post_edit_verify_failed = false;
            let mut check_delta = 0.0f32;
            let mut combined_out = String::new();

            for out in &tools_executed {
                combined_out.push_str(&out.output);
                combined_out.push('\n');
                let is_policy_deny = out.output.starts_with("POLICY_DENIED:")
                    || out.output.starts_with("POLICY_APPROVAL_REQUIRED:");
                let is_rs = matches!(out.tool_name.as_str(), "rg" | "file_read");
                all_read_search &= is_rs;
                if normalize_builtin_tool_name(&out.tool_name) == "jobs" {
                    any_jobs = true;
                    fan_out_cooldown = self.config.control.fan_out_cooldown_steps;
                    fan_out_triggers = fan_out_triggers.saturating_add(1);
                    fan_out_hint_emitted = false;
                }
                for r in &out.files_read {
                    files_read.insert(r.clone());
                }
                for m in &out.files_mutated {
                    any_mutation = true;
                    files_mutated.insert(m.clone());
                }
                if let Some(curr_errs) = out.check_errors {
                    any_verify = true;
                    last_verify_cmd = out
                        .arguments
                        .get("command")
                        .and_then(|v| v.as_str())
                        .map(str::to_string)
                        .or(last_verify_cmd);
                    any_check_failed |= curr_errs > 0;
                    let (failed, delta) = update_verify_error_state(
                        files_mutated.is_empty(),
                        curr_errs,
                        &mut prev_check_errors,
                    );
                    post_edit_verify_failed |= failed;
                    check_delta = delta.unwrap_or(check_delta);
                } else if (!out.succeeded || out.command_failed) && !is_policy_deny {
                    any_tool_err = true;
                }
            }

            // Count one outcome per tool batch. A successful write is progress even
            // if another call failed. Cached reads are not tool blocks.
            episode.observe(if any_mutation {
                Event::Edit
            } else if any_check_failed {
                Event::Verification
            } else if l4_traces
                .iter()
                .any(|t| matches!(t.verdict, ToolGateVerdict::BlockAndSteer { .. }))
            {
                Event::Blocked
            } else if any_tool_err {
                Event::Execution
            } else if any_verify {
                Event::Verify
            } else if all_read_search {
                Event::Read
            } else {
                Event::Other
            });
            if online
                && let (Some(circuit), Some(prediction)) = (&mut self.circuit, &mut l3_out.cortex)
            {
                prediction.update = Some(circuit.observe(episode.current()));
            }
            let out_vec = self.embedder.embed(&combined_out);
            if post_edit_verify_failed || any_tool_err || any_check_failed {
                latest_error_vec = Some(out_vec);
                had_any_midturn_problem = true;
            }
            if l4_intervened {
                had_any_midturn_problem = true;
            }
            let out_sim = last_tool_output_vec
                .as_ref()
                .map_or(0.0, |prev| out_vec.cosine_similarity(prev).max(0.0));
            last_tool_output_vec = Some(out_vec);

            let files_after_step = files_read.len() + files_mutated.len();
            let touched_delta = log_norm(files_after_step.saturating_sub(files_before_step), 6.0);

            prev_was_read_search = all_read_search;
            if is_worker
                && owned_done_step.is_none()
                && !self.config.worker_owned_paths.is_empty()
                && self
                    .config
                    .worker_owned_paths
                    .iter()
                    .all(|p| files_mutated.contains(p))
            {
                owned_done_step = Some(step_idx);
            }
            prev_was_mutation = any_mutation;
            prev_was_verify = any_verify;
            acute_verify_or_tool_fail = post_edit_verify_failed || any_tool_err;
            healthy_streak =
                !acute_verify_or_tool_fail && !l4_intervened && !prev_truncated_payload;

            let mut ev_16 = [0.0f32; L2_EVENT_DIM];
            ev_16[ev::TOOL_SEARCH_OR_READ] = f32::from(u8::from(all_read_search));
            ev_16[ev::TOOL_MUTATION] = f32::from(u8::from(any_mutation));
            ev_16[ev::TOOL_VERIFY_SHELL] = f32::from(u8::from(any_verify));
            ev_16[ev::TOOL_FANOUT_JOBS] = f32::from(u8::from(any_jobs));
            ev_16[ev::TOOL_ERROR_OCCURRED] = f32::from(u8::from(any_tool_err));
            ev_16[ev::POST_EDIT_VERIFY_FAILED] = f32::from(u8::from(post_edit_verify_failed));
            ev_16[ev::CHECK_CONVERGENCE_DELTA] = check_delta;
            ev_16[ev::OUTPUT_CAP_SATURATION] = prev_cap_ratio;
            ev_16[ev::REASONING_TOKEN_RATIO] = prev_reasoning_ratio;
            ev_16[ev::TRUNCATED_PAYLOAD] = f32::from(u8::from(prev_truncated_payload));
            ev_16[ev::L4_GATE_BLOCKED_OR_DEDUP] = f32::from(u8::from(l4_intervened));
            ev_16[ev::BLINK_OUTPUT_SIMILARITY] = out_sim;
            ev_16[ev::DISTINCT_FILES_TOUCHED_DELTA] = touched_delta;

            let (l2_after, l2_feedback) = self.control.l2.advance_with_feedback(&ev_16, online);

            // Update realized BCAE dense process reward on the current step's L5 transition!
            if l3_out.applied_regime.is_some()
                && let Some(last_tr) = macro_transitions.last_mut()
            {
                let verify_passed = any_verify && !post_edit_verify_failed && !any_tool_err;
                last_tr.step_penalty_milli = compute_bcae_step_reward_milli(
                    completion.usage.completion_tokens,
                    check_delta,
                    verify_passed,
                    acute_verify_or_tool_fail,
                    l4_intervened,
                    prev_truncated_empty || prev_truncated_payload,
                );
            }

            // --- Layer 3: Masked Counterfactual Online Update ---
            let (online_update_trigger, weight_delta_l2) = if online {
                let update = select_l3_online_target(
                    prev_truncated_payload,
                    fan_out_viable,
                    post_edit_verify_failed,
                    check_delta,
                    l4_intervened,
                    all_read_search,
                    any_mutation || any_verify,
                    acute_verify_or_tool_fail,
                    completion.usage.completion_tokens,
                );
                if let Some((targets, lr_scale, trigger)) = update {
                    let allowed = [true, true, true, prev_truncated_payload, fan_out_viable];
                    let delta = self.control.l3.train_counterfactual_masked(
                        &l3_out.hidden_16,
                        &targets,
                        allowed,
                        lr_scale,
                        &self.config.control,
                    );
                    (Some(trigger.to_string()), delta)
                } else {
                    (None, 0.0)
                }
            } else {
                (None, 0.0)
            };

            let frame = StepControlFrame {
                step_index: step_idx,
                delegation_depth: self.delegation_depth,
                instant_sensors: instant,
                mask,
                l2_before: l2_state,
                l2_after,
                l2_feedback,
                l3: l3_out,
                l3b_partition,
                l6_fold,
                override_applied,
                directive_injected,
                policy_verdicts,
                l4_traces,
                tools_executed,
                tool_schema_scope,
                stream_health,
                response_model: completion.model,
                assistant_content: completion.content,
                assistant_reasoning: completion.reasoning,
                finish_reason: completion.finish_reason,
                usage: completion.usage,
                kv_cache: step_kv_cache,
                online_update_trigger,
                weight_delta_l2,
                duration_ms,
            };
            record_step_otel_metrics(&frame);
            if let Some(ref hook) = self.hook {
                hook.after_step(&frame);
            }
            steps.push(frame);
            l2_state = l2_after;
        }

        // --- Layer 5, L0b, L1b & L6: End-of-Turn Bellman & Hindsight Updates ---
        if self.is_cancelled() {
            stop_reason = "cancelled".into();
            completed_cleanly = false;
        }
        // A normal model stop is not evidence that a rejected edit landed.
        // Resolve failures per path so unrelated successful writes cannot hide them.
        if stop_reason == "stop" && !failed_writes.is_empty() {
            completed_cleanly = false;
            stop_reason = "edit_failed".into();
            final_response = "An edit failed and no later write to that file was recorded. I couldn't confirm the requested changes.".into();
        }
        if final_response.is_empty() {
            match stop_reason.as_str() {
                "max_steps" => final_response = "I reached the step limit before finishing.".into(),
                "budget_tokens_exhausted" => {
                    final_response = "I reached the token limit before finishing.".into()
                },
                _ => {},
            }
        }
        let terminal_reward = if completed_cleanly { 1.0 } else { -0.5 };
        let l5_episode =
            self.control
                .l5
                .finish_episode(&macro_transitions, terminal_reward, online);

        let mut sorted_read: Vec<String> = files_read.iter().cloned().collect();
        sorted_read.sort();
        let mut sorted_mutated: Vec<String> = files_mutated.iter().cloned().collect();
        sorted_mutated.sort();

        if !is_worker {
            let verified_clean_fix = had_any_midturn_problem || prev_check_errors == Some(0);
            self.control.l1b.finish_turn(
                &prompt_vec,
                latest_error_vec.as_ref(),
                verified_clean_fix,
                completed_cleanly,
                &sorted_mutated,
                last_verify_cmd.as_deref(),
                &final_response,
                online && self.config.control.enable_l1b_episodic,
                &mut episodic_memory,
            );
            self.control
                .l6
                .finish_turn_hindsight(completed_cleanly, online);
        }

        if online {
            if self.config.control.enable_l0b_probes && completed_cleanly {
                let obs_ro = sorted_mutated.is_empty() && worker_reports.is_empty();
                let obs_diag = prompt_structure.has_error_trace;
                let obs_corr =
                    prompt_structure.is_correction || l0b_intake.p_user_correction >= 0.70;
                self.control
                    .l0b
                    .train_hindsight(obs_ro, obs_diag, obs_corr, 0.03);
            }

            for ((hidden_16, arm, allowed), &adv) in
                trace_for_l5.iter().zip(&l5_episode.step_advantages)
            {
                if adv.abs() < 0.05 {
                    continue;
                }
                let targets = l5_advantage_targets(*arm, adv);
                let _ = self.control.l3.train_counterfactual_masked(
                    hidden_16,
                    &targets,
                    *allowed,
                    (adv.abs() * 0.20).min(0.15),
                    &self.config.control,
                );
            }

            let hindsight_arch = if sorted_mutated.len() >= 3 || !worker_reports.is_empty() {
                TaskArchetype::MultiModuleRefactor
            } else if sorted_mutated.is_empty() {
                TaskArchetype::ReadAudit
            } else if steps
                .iter()
                .any(|st| st.l3.applied_regime == Some(StepRegime::DeepDiagnose))
            {
                TaskArchetype::DeepDebug
            } else {
                TaskArchetype::LocalizedFix
            };
            self.control
                .l0
                .learn_archetype(&control_vec, hindsight_arch);

            for hub in &repo_hubs_recalled {
                let was_used =
                    files_read.contains(&hub.rel_path) || files_mutated.contains(&hub.rel_path);
                self.control.l1.train_repo_salience(&hub.features, was_used);
            }

            if let Some(ref snap_path) = self.config.control.snapshot_path {
                let _ = self.control.save_zst(snap_path);
            }
        }

        if stop_reason != "cancelled" {
            self.history.push(ChatMessage::User {
                content: turn_user_text,
            });
            self.history.push(ChatMessage::Assistant {
                content: final_response.clone(),
                reasoning: None,
                tool_calls: Vec::new(),
            });
            if use_memory && completed_cleanly {
                telemetry::memory_write(&mut memory, || {
                    self.memory.remember(
                        &self.session_id,
                        self.history.len() / 2,
                        user_prompt,
                        &final_response,
                        prompt_vec,
                    )
                });
            }
            self.previous_user_prompt = Some(user_prompt.to_string());
            self.previous_prompt_vec = Some(prompt_vec);
        }

        let consolidation = (online && !self.is_cancelled() && stop_reason != "cancelled")
            .then(|| self.cortex.consolidate(episode));
        let snapshot_after = self.control.snapshot();
        let report = TurnReport {
            session_id: self.session_id.clone(),
            delegation_depth: self.delegation_depth,
            completed_cleanly,
            final_response,
            stop_reason,
            prompt_structure,
            l0_intake,
            l0b_intake,
            l1_intake,
            episodic_memory,
            memory,
            planning,
            consolidation,
            repo_hubs_recalled,
            steps,
            worker_reports,
            l5_episode,
            total_usage,
            files_read: sorted_read,
            files_mutated: sorted_mutated,
            snapshot_before,
            snapshot_after,
        };

        if let Some(ref hook) = self.hook {
            hook.on_episode_end(&report);
        }
        Ok(report)
    }

    /// Build an ATIF-v1.6 trajectory document from a [`TurnReport`].
    pub fn build_atif(&self, prompt: &str, report: &TurnReport) -> AtifTrajectory {
        AtifTrajectory::from_turn_report(&self.session_id, prompt, report)
    }

    fn evaluate_pre_l4_policy(&self, tc: &ToolCallSpec) -> PolicyVerdict {
        let Some(ref engine) = self.policy_engine else {
            return PolicyVerdict::Allow;
        };
        engine.evaluate("spec-ai-next", &tc.name, &tc.arguments)
    }

    fn notify_tool_complete(&self, step_index: usize, outcome: &ToolExecOutcome) {
        if let Some(ref hook) = self.hook {
            hook.on_tool_complete(step_index, outcome);
        }
    }

    fn assemble_step_tools(
        &self,
        is_worker: bool,
        has_supervisor: bool,
        highlight_jobs: bool,
        _applied_regime: Option<StepRegime>,
        prompt_vec: &BlinkVector,
        _last_out_vec: Option<&BlinkVector>,
    ) -> (Vec<ToolSpec>, ToolSchemaScopeStats) {
        let (advertise_shell, advertise_jobs) = self
            .config
            .parent_tool_flags
            .unwrap_or((self.config.allow_shell && !is_worker, has_supervisor));
        let mut tools = builtin_tool_specs(advertise_shell, advertise_jobs, highlight_jobs);
        let Some(ref ext) = self.external_tools else {
            return (tools, ToolSchemaScopeStats::default());
        };
        let disable_scoping = self.hook.as_ref().is_some_and(|h| h.disables_mcp_scoping());
        let (ext_specs, stats) = ext.select_for_step(prompt_vec, !disable_scoping);
        tools.extend(ext_specs);
        (tools, stats)
    }

    async fn execute_allowed_tool_call(
        &self,
        tc: &ToolCallSpec,
        parent_user_prompt: &str,
        parent_system_block: &str,
        prompt_cache_key: &str,
        total_usage: &mut TokenCounts,
        worker_reports: &mut Vec<WorkerRunSummary>,
    ) -> ToolExecOutcome {
        if normalize_builtin_tool_name(&tc.name) == "jobs" {
            let (job_out, w_summaries) = execute_jobs_tool(
                &self.workspace_root,
                &tc.id,
                &tc.arguments,
                &self.config,
                parent_system_block,
                prompt_cache_key,
                self.cache_meter.clone(),
                parent_user_prompt,
                self.embedder.clone(),
                self.transport.clone(),
                self.cancel_flag.clone(),
            )
            .await;
            for ws in &w_summaries {
                total_usage.accumulate(ws.report.total_usage);
            }
            worker_reports.extend(w_summaries);
            return job_out;
        }
        if let Some(ref ext) = self.external_tools
            && let Some(ext_out) = ext.try_execute(&tc.id, &tc.name, &tc.arguments).await
        {
            return ext_out;
        }
        let execute = async {
            if normalize_builtin_tool_name(&tc.name) == "shell" {
                return crate::tools::exec_shell(
                    &self.workspace_root,
                    &tc.id,
                    &tc.arguments,
                    self.config.budgets.max_tool_output_bytes,
                    &self.shell_private_env,
                )
                .await;
            }
            execute_builtin_tool(
                &self.workspace_root,
                &tc.id,
                &tc.name,
                &tc.arguments,
                self.config.budgets.max_tool_output_bytes,
            )
            .await
        };
        tokio::select! {
            biased;
            () = cancelled(self.cancel_flag.as_deref()) => {
                crate::tools::tool_err(&tc.name, &tc.id, &tc.arguments, "cancelled")
            }
            outcome = execute => outcome,
        }
    }
}

fn collect_partition_candidates(
    prompt_structure: &PromptStructureSummary,
    repo_hubs: &[RankedRepoHub],
) -> Vec<String> {
    let mut cands = prompt_structure.explicit_files.clone();
    for h in repo_hubs {
        if !cands.contains(&h.rel_path) {
            cands.push(h.rel_path.clone());
        }
    }
    cands
}

fn inject_regime_directives(
    l3_out: &L3PolicyOut,
    l3b_partition: &PartitionTrace,
    messages: &mut Vec<ChatMessage>,
    fan_out_hint_emitted: &mut bool,
) -> Option<String> {
    if l3_out.applied_regime == Some(StepRegime::FanOutDecompose) {
        if l3_out.dispatch.inject_fan_out_directive && !*fan_out_hint_emitted {
            *fan_out_hint_emitted = true;
            let slice_hint = L3bSubgraphPartitioner::format_partition_directive(l3b_partition);
            messages.push(ChatMessage::User {
                content: format!("{PARALLEL_FAN_OUT_DIRECTIVE}{slice_hint}"),
            });
            return Some("fan_out_parallel".to_string());
        }
        if l3_out.dispatch.inject_chunked_directive {
            messages.push(ChatMessage::User {
                content: CHUNKED_FALLBACK_DIRECTIVE.to_string(),
            });
            return Some("chunked_fallback".to_string());
        }
    } else if l3_out.applied_regime == Some(StepRegime::CompactRecover)
        && l3_out.dispatch.inject_chunked_directive
    {
        messages.push(ChatMessage::User {
            content: CHUNKED_FALLBACK_DIRECTIVE.to_string(),
        });
        return Some("compact_chunked".to_string());
    }
    None
}

fn empty_truncation_l3_targets(applied: Option<StepRegime>) -> [f32; L3_ARMS] {
    if applied == Some(StepRegime::DeepDiagnose) {
        [0.30, 0.20, 0.0, 0.50, 0.0]
    } else {
        [0.0, 0.0, 0.25, 0.75, 0.0]
    }
}

fn update_verify_error_state(
    no_mutations_yet: bool,
    curr_errs: usize,
    prev_check_errors: &mut Option<usize>,
) -> (bool, Option<f32>) {
    if no_mutations_yet && curr_errs > 0 {
        *prev_check_errors = Some(curr_errs);
        return (false, None);
    }
    let failed = curr_errs > 0;
    let delta = match *prev_check_errors {
        Some(prev) if curr_errs == 0 => 1.0,
        Some(prev) if curr_errs >= prev => -0.80,
        Some(prev) => ((prev - curr_errs) as f32 / prev.max(1) as f32).clamp(-1.0, 1.0),
        None if curr_errs == 0 => 1.0,
        None => -0.75,
    };
    *prev_check_errors = Some(curr_errs);
    (failed, Some(delta))
}

#[allow(clippy::too_many_arguments)]
fn select_l3_online_target(
    prev_truncated_payload: bool,
    fan_out_viable: bool,
    post_edit_verify_failed: bool,
    check_delta: f32,
    l4_intervened: bool,
    all_read_search: bool,
    any_mutation_or_verify: bool,
    acute_verify_or_tool_fail: bool,
    completion_tokens: u32,
) -> Option<([f32; L3_ARMS], f32, &'static str)> {
    if prev_truncated_payload {
        let t = if fan_out_viable {
            [0.0, 0.0, 0.15, 0.15, 0.70]
        } else {
            [0.0, 0.0, 0.50, 0.50, 0.0]
        };
        return Some((t, 1.0, "length_payload"));
    }
    if post_edit_verify_failed && check_delta <= 0.0 {
        return Some(([0.0, 0.10, 0.90, 0.0, 0.0], 0.75, "stalled_verify"));
    }
    if l4_intervened {
        let t = if fan_out_viable {
            [0.0, 0.0, 0.65, 0.0, 0.35]
        } else {
            [0.0, 0.20, 0.80, 0.0, 0.0]
        };
        return Some((t, 0.70, "l4_gate_block"));
    }
    if all_read_search && !acute_verify_or_tool_fail && completion_tokens < 1_200 {
        return Some(([0.85, 0.15, 0.0, 0.0, 0.0], 0.15, "clean_scout"));
    }
    if any_mutation_or_verify && !acute_verify_or_tool_fail {
        return Some(([0.0, 0.85, 0.15, 0.0, 0.0], 0.15, "clean_edit"));
    }
    None
}

fn l5_advantage_targets(arm: StepRegime, adv: f32) -> [f32; L3_ARMS] {
    if adv > 0.0 {
        let mut t = [0.0f32; L3_ARMS];
        t[arm as usize] = 1.0;
        t
    } else {
        let mut t = [0.25f32; L3_ARMS];
        t[arm as usize] = 0.0;
        t
    }
}

/// Build a `jobs` call directly from `L3b`'s proposed slices, skipping files already mutated this
/// turn (e.g. the root hub edited first) and files missing on disk. Requires at least two slices.
fn synthesize_l3b_jobs_call(
    partition: &PartitionTrace,
    files_mutated: &HashSet<String>,
    workspace_root: &Path,
    max_workers: usize,
    step_idx: usize,
) -> Option<ToolCallSpec> {
    if !partition.evaluated || partition.vetoed_fanout {
        return None;
    }
    let slices: Vec<Vec<String>> = partition
        .proposed_slices
        .iter()
        .map(|slice| {
            slice
                .iter()
                .filter(|f| !files_mutated.contains(*f) && workspace_root.join(f).is_file())
                .cloned()
                .collect::<Vec<_>>()
        })
        .filter(|s| !s.is_empty())
        .collect();
    if slices.len() < 2 {
        return None;
    }
    let max_workers = crate::tools::fanout::batch_limit(max_workers);
    let mut merged: Vec<Vec<String>> = vec![Vec::new(); slices.len().min(max_workers)];
    for (i, slice) in slices.into_iter().enumerate() {
        let bucket = i % merged.len();
        merged[bucket].extend(slice);
    }
    let workers: Vec<serde_json::Value> = merged
        .iter()
        .enumerate()
        .map(|(i, files)| {
            serde_json::json!({
                "id": format!("l3b_w{i}"),
                "task": "Apply the request to your files.",
                "inputs": files,
                "apply": true,
            })
        })
        .collect();
    Some(ToolCallSpec {
        id: format!("l3b_jobs_{step_idx}"),
        name: "jobs".to_string(),
        arguments: serde_json::json!({"action": "run_parallel_workers", "workers": workers}),
    })
}

fn track_writes(failed_writes: &mut HashSet<String>, root: &Path, out: &ToolExecOutcome) {
    // Only executed writes count. A worker can correctly be
    // prevented from editing another worker's files.
    if !out.succeeded
        && matches!(
            normalize_builtin_tool_name(&out.tool_name),
            "file_edit" | "file_write"
        )
        && let Some(path) = out.arguments.get("path").and_then(|v| v.as_str())
    {
        let rel = crate::tools::resolve_confined_path(root, path)
            .map(|(_, rel)| rel)
            .unwrap_or_else(|_| path.trim_start_matches("./").to_owned());
        failed_writes.insert(rel);
    }
    for path in &out.files_mutated {
        failed_writes.remove(path);
    }
}

/// Returns a steer message when a delegated worker tries to write outside its owned slice.
fn worker_write_violation(
    workspace_root: &Path,
    owned: &[String],
    canon_tool_name: &str,
    args: &serde_json::Value,
) -> Option<String> {
    if owned.is_empty() || !matches!(canon_tool_name, "file_edit" | "file_write") {
        return None;
    }
    let raw = args.get("path").and_then(serde_json::Value::as_str)?;
    let rel = crate::tools::resolve_confined_path(workspace_root, raw)
        .map(|(_, rel)| rel)
        .unwrap_or_else(|_| raw.trim_start_matches("./").to_string());
    if owned.contains(&rel) {
        return None;
    }
    Some(format!(
        "L4_GATE_BLOCKED: '{rel}' is read-only context for this worker; sibling workers own it. Edit only {owned:?}, then reply with a one-line summary."
    ))
}

fn summarize_workspace_manifests(root: &Path) -> String {
    let candidates = [
        "Cargo.toml",
        "pyproject.toml",
        "package.json",
        "go.mod",
        "Makefile",
    ];
    let present: Vec<&str> = candidates
        .into_iter()
        .filter(|name| root.join(name).is_file())
        .collect();
    if present.is_empty() {
        "none (standalone source files — do not run `cargo test` or `pytest` unless the prompt specifies an explicit command)".to_string()
    } else {
        present.join(", ")
    }
}
