//! `spec-ai-next` — Clean-sheet, message-native agent kernel controlled by
//! multi-layer `tinymind` neural networks (`L0`..`L6`) and `blink` (`Model2Vec`) perception.

pub mod config;
pub mod context;
pub mod embed;
pub mod eval;
pub mod layers;
pub mod policy_mcp;
pub mod protocols;
pub mod runtime;
pub mod tools;
pub mod transport;

pub use config::{
    BudgetLimits, DEFAULT_BLINK_MODEL, EndpointConfig, ModelTierRoutes, NeuralControlConfig,
    NextConfig, ReasoningEffort,
};
pub use context::{CouplingAnalysis, RankedRepoHub, analyze_file_coupling};
pub use embed::{
    BLINK_DIM, BLINK_POOL_DIM, BlinkEmbedder, BlinkVector, SyntheticBlinkEmbedder, TextEmbedder,
};
pub use eval::{
    ControlArm, EvalAction, EvalArmHook, EvalDiffReport, EvalRunner, EvalScenario, EvalSuiteReport,
    EvalTransportMode, EvalTurnSpec, FileAssertion, InvariantViolation, ScenarioArmReport,
    ScopedVerifyCommand, TickDivergence, TripwireContext, TripwireHit, TripwireRule,
    TurnEvalOutcome, TurnExpectations, WorkspaceFixture, builtin_scenarios, debug_tripwire,
    extended_scenarios, find_scenario, select_scenarios,
};
pub use layers::{
    BinaryCrossEntropyLoss, EpisodicMemoryTrace, L0PerceptionLayer, L0PerceptionOut,
    L0bIntentProbeLayer, L0bProbeOut, L1IntakeDecision, L1IntakeLayer, L1bEpisodicMemory,
    L2TrajectoryLstm, L2TrajectoryOut, L3PolicyOut, L3StepPolicy, L3bSubgraphPartitioner,
    L4ToolGate, L4ToolGateTrace, L5EpisodeCritic, L5EpisodeUpdate, L6_FOLDED_PREFIX,
    L6CandidateScore, L6DebugTripwireView, L6FoldTrace, L6SalienceCompactor, LessonRecord,
    NeuralControlSnapshot, NeuralControlStack, PartitionStrategy, PartitionTrace, RegimeMask,
    StepDispatchPlan, StepRegime, TOOL_GATE_GBDT, TaskArchetype, ToolGateVerdict,
    debug_l6_tripwire,
};
pub use policy_mcp::{
    BlinkScopedToolRegistry, ExternalToolProvider, JsonRpcMcpClient, PolicyEffect, PolicyEngine,
    PolicyRule, PolicyVerdict, ToolSchemaScopeStats,
};
pub use protocols::{A2aService, A2aTaskRecord, A2aTaskState, AcpServer, parse_w3c_traceparent};
pub use runtime::memory::{MemorySelection, MemoryTrace, Route as MemoryRoute};
pub use runtime::planning::{PlanningMode, PlanningTrace};
pub use runtime::telemetry::AtifTrajectory;
pub use runtime::{
    AgentSessionSnapshot, ControlLoopHook, NextAgent, StepControlFrame, StepOverride, TurnReport,
};
pub use transport::{
    CassetteData, CassetteEntry, CassetteMode, CassetteTransport, ChatMessage, GenerationParams,
    KvCacheTelemetry, KvPrefixCacheMeter, LlmCompletion, LlmTransport, OpenAiCompatTransport,
    ParameterDrift, QuotaFailoverTransport, RecordedTransportCall, RecordedTransportError,
    ScriptedCallContext, ScriptedSseTransport, ScriptedStep, ScriptedTransport, StreamChunk,
    StreamDirective, StreamHealthMonitor, StreamHealthTrace, TokenCounts, ToolCallSpec,
    ToolChoicePolicy, ToolFailure, ToolSpec, TransportError, build_gemini_contents_payload,
    cache_hit_pct, debug_stream_spin_tripwire,
};

pub use spec_ai_neocortex as neocortex;
