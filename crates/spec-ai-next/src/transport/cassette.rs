//! Deterministic VCR-style `CassetteTransport` for recording live LLM trajectories
//! and replaying them offline in `< 10 ms` under `cargo test` or `lldb-mcp` with
//! per-step `ParameterDrift` detection across `L0`..`L5` tuning iterations.

use super::{ChatMessage, GenerationParams, LlmCompletion, LlmTransport, ToolSpec, TransportError};
use anyhow::{Context, anyhow};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

pub const CASSETTE_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CassetteMode {
    /// Forward every call to the inner live/scripted transport and capture sanitized entries.
    Record,
    /// Replay recorded entries strictly; fail if message digest, tool set, or params diverge.
    ReplayStrict,
    /// Replay recorded entries by `(stream_key, ordinal_in_stream)` while logging any
    /// `ParameterDrift` (`model`, `effort`, `temperature`, `max_output_tokens`, prompt delta).
    ReplayRelaxed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RecordedTransportError {
    ToolUseFailed { message: String },
    ToolCall { reason: super::ToolFailure },
    Http { status: u16, message: String },
    Other { message: String },
}

impl RecordedTransportError {
    pub fn from_transport_error(err: &TransportError) -> Self {
        match err {
            TransportError::ToolCall(reason) => Self::ToolCall { reason: *reason },
            TransportError::ToolUseFailed { message } => Self::ToolUseFailed {
                message: scrub_secrets(message),
            },
            TransportError::Http { status, message } => Self::Http {
                status: *status,
                message: scrub_secrets(message),
            },
            TransportError::Other(e) => Self::Other {
                message: scrub_secrets(&e.to_string()),
            },
        }
    }

    pub fn into_transport_error(self) -> TransportError {
        match self {
            Self::ToolCall { reason } => TransportError::ToolCall(reason),
            Self::ToolUseFailed { message } => TransportError::ToolUseFailed { message },
            Self::Http { status, message } => TransportError::Http { status, message },
            Self::Other { message } => TransportError::Other(anyhow!(message)),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CassetteEntry {
    /// `"root"` for `delegation_depth == 0`, or `"worker:<hash16>"` for concurrent workers.
    pub stream_key: String,
    pub ordinal_in_stream: usize,
    pub step_index: usize,
    pub delegation_depth: usize,
    pub message_count: usize,
    pub messages_digest: String,
    pub tool_names: Vec<String>,
    pub params: GenerationParams,
    pub outcome: std::result::Result<LlmCompletion, RecordedTransportError>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParameterDrift {
    pub stream_key: String,
    pub ordinal_in_stream: usize,
    pub step_index: usize,
    pub delegation_depth: usize,
    pub recorded_params: GenerationParams,
    pub candidate_params: GenerationParams,
    pub prompt_message_count_delta: isize,
    pub messages_digest_changed: bool,
}

impl ParameterDrift {
    pub fn params_differ(&self) -> bool {
        self.recorded_params.model != self.candidate_params.model
            || self.recorded_params.effort != self.candidate_params.effort
            || (self.recorded_params.temperature - self.candidate_params.temperature).abs() > 1e-4
            || self.recorded_params.max_output_tokens != self.candidate_params.max_output_tokens
            || self.recorded_params.tool_choice != self.candidate_params.tool_choice
    }

    pub fn has_any_drift(&self) -> bool {
        self.params_differ() || self.prompt_message_count_delta != 0 || self.messages_digest_changed
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CassetteData {
    pub schema_version: u32,
    pub scenario_id: String,
    pub entries: Vec<CassetteEntry>,
}

impl CassetteData {
    pub fn new(scenario_id: impl Into<String>) -> Self {
        Self {
            schema_version: CASSETTE_SCHEMA_VERSION,
            scenario_id: scenario_id.into(),
            entries: Vec::new(),
        }
    }

    pub fn save_atomic(&self, path: &Path) -> anyhow::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let bytes = serde_json::to_vec_pretty(self)?;
        let tmp = path.with_extension("cassette.tmp");
        std::fs::write(&tmp, bytes)?;
        std::fs::rename(&tmp, path)
            .with_context(|| format!("Failed writing cassette to {}", path.display()))?;
        Ok(())
    }

    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("Failed reading cassette {}", path.display()))?;
        let data: Self = serde_json::from_slice(&bytes)
            .with_context(|| format!("Invalid cassette JSON {}", path.display()))?;
        Ok(data)
    }
}

struct CassetteState {
    data: CassetteData,
    cursors: HashMap<String, usize>,
    drifts: Vec<ParameterDrift>,
}

#[derive(Clone)]
pub struct CassetteTransport {
    mode: CassetteMode,
    inner: Option<Arc<dyn LlmTransport>>,
    state: Arc<Mutex<CassetteState>>,
}

impl CassetteTransport {
    pub fn record(scenario_id: impl Into<String>, inner: Arc<dyn LlmTransport>) -> Self {
        Self {
            mode: CassetteMode::Record,
            inner: Some(inner),
            state: Arc::new(Mutex::new(CassetteState {
                data: CassetteData::new(scenario_id),
                cursors: HashMap::new(),
                drifts: Vec::new(),
            })),
        }
    }

    pub fn replay(data: CassetteData, mode: CassetteMode) -> Self {
        let replay_mode = match mode {
            CassetteMode::Record => CassetteMode::ReplayRelaxed,
            other => other,
        };
        Self {
            mode: replay_mode,
            inner: None,
            state: Arc::new(Mutex::new(CassetteState {
                data,
                cursors: HashMap::new(),
                drifts: Vec::new(),
            })),
        }
    }

    pub fn replay_from_file(path: &Path, mode: CassetteMode) -> anyhow::Result<Self> {
        let data = CassetteData::load(path)?;
        Ok(Self::replay(data, mode))
    }

    pub fn mode(&self) -> CassetteMode {
        self.mode
    }

    pub fn export_data(&self) -> CassetteData {
        self.state.lock().unwrap().data.clone()
    }

    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        self.export_data().save_atomic(path)
    }

    /// Return all replay steps where projected `GenerationParams` or prompt prefix drifted.
    pub fn drifts(&self) -> Vec<ParameterDrift> {
        self.state
            .lock()
            .unwrap()
            .drifts
            .iter()
            .filter(|d| d.has_any_drift())
            .cloned()
            .collect()
    }

    /// Return all replay comparisons (including zero-drift steps).
    pub fn all_comparisons(&self) -> Vec<ParameterDrift> {
        self.state.lock().unwrap().drifts.clone()
    }
}

#[async_trait]
impl LlmTransport for CassetteTransport {
    async fn complete(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        params: &GenerationParams,
        step_index: usize,
        delegation_depth: usize,
    ) -> std::result::Result<LlmCompletion, TransportError> {
        let stream_key = compute_stream_key(messages, delegation_depth);
        let messages_digest = compute_messages_digest(messages);
        let tool_names: Vec<String> = tools.iter().map(|t| t.name.clone()).collect();

        if self.mode == CassetteMode::Record {
            let inner = self.inner.as_ref().ok_or_else(|| {
                TransportError::Other(anyhow!("CassetteTransport::Record missing inner transport"))
            })?;
            let res = inner
                .complete(messages, tools, params, step_index, delegation_depth)
                .await;
            let recorded_outcome = match &res {
                Ok(comp) => Ok(sanitize_completion(comp)),
                Err(err) => Err(RecordedTransportError::from_transport_error(err)),
            };
            let mut guard = self.state.lock().unwrap();
            let ord = {
                let c = guard.cursors.entry(stream_key.clone()).or_insert(0);
                let cur = *c;
                *c += 1;
                cur
            };
            guard.data.entries.push(CassetteEntry {
                stream_key,
                ordinal_in_stream: ord,
                step_index,
                delegation_depth,
                message_count: messages.len(),
                messages_digest,
                tool_names,
                params: params.clone(),
                outcome: recorded_outcome,
            });
            return res;
        }

        let entry = {
            let mut guard = self.state.lock().unwrap();
            let ord = {
                let c = guard.cursors.entry(stream_key.clone()).or_insert(0);
                let cur = *c;
                *c += 1;
                cur
            };
            let found = guard
                .data
                .entries
                .iter()
                .find(|e| e.stream_key == stream_key && e.ordinal_in_stream == ord)
                .cloned()
                .ok_or_else(|| {
                    TransportError::Other(anyhow!(
                        "Cassette exhausted for stream '{stream_key}' at ordinal {ord} (step {step_index})"
                    ))
                })?;

            let drift = ParameterDrift {
                stream_key: stream_key.clone(),
                ordinal_in_stream: ord,
                step_index,
                delegation_depth,
                recorded_params: found.params.clone(),
                candidate_params: params.clone(),
                prompt_message_count_delta: messages.len() as isize - found.message_count as isize,
                messages_digest_changed: found.messages_digest != messages_digest,
            };

            if self.mode == CassetteMode::ReplayStrict
                && (drift.has_any_drift() || found.tool_names != tool_names)
            {
                return Err(TransportError::Other(anyhow!(
                    "Cassette strict replay mismatch on '{stream_key}'#{ord}: recorded={:?} candidate={:?} msg_delta={}",
                    found.params,
                    params,
                    drift.prompt_message_count_delta,
                )));
            }
            guard.drifts.push(drift);
            found
        };

        entry
            .outcome
            .map_err(RecordedTransportError::into_transport_error)
    }

    fn system_name(&self) -> &str {
        match self.mode {
            CassetteMode::Record => self
                .inner
                .as_ref()
                .map_or("cassette-record", |t| t.system_name()),
            CassetteMode::ReplayStrict => "cassette-replay-strict",
            CassetteMode::ReplayRelaxed => "cassette-replay-relaxed",
        }
    }
}

fn compute_stream_key(messages: &[ChatMessage], delegation_depth: usize) -> String {
    if delegation_depth == 0 {
        return "root".to_string();
    }
    let first_user = messages
        .iter()
        .find_map(|m| match m {
            ChatMessage::User { content } => Some(content.as_str()),
            _ => None,
        })
        .unwrap_or("");
    let hex = blake3::hash(first_user.as_bytes()).to_hex();
    format!("worker:{}", &hex.as_str()[..16])
}

fn compute_messages_digest(messages: &[ChatMessage]) -> String {
    let normalized: Vec<ChatMessage> = messages.iter().map(normalize_ephemeral_paths).collect();
    let bytes = serde_json::to_vec(&normalized).unwrap_or_default();
    blake3::hash(&bytes).to_hex().to_string()
}

fn normalize_ephemeral_paths(msg: &ChatMessage) -> ChatMessage {
    match msg {
        ChatMessage::System { content } => {
            let clean = content
                .lines()
                .map(|line| {
                    if line.starts_with("Workspace root: ") {
                        "Workspace root: <WORKSPACE>"
                    } else {
                        line
                    }
                })
                .collect::<Vec<_>>()
                .join("\n");
            ChatMessage::System { content: clean }
        },
        other => other.clone(),
    }
}

fn sanitize_completion(comp: &LlmCompletion) -> LlmCompletion {
    LlmCompletion {
        model: comp.model.clone(),
        content: scrub_secrets(&comp.content),
        reasoning: comp.reasoning.as_deref().map(scrub_secrets),
        tool_calls: comp.tool_calls.clone(),
        finish_reason: comp.finish_reason.clone(),
        usage: comp.usage,
    }
}

pub fn scrub_secrets(input: &str) -> String {
    let mut out = input.to_string();
    for prefix in ["gsk_", "sk-proj-", "sk-ant-", "sk-"] {
        while let Some(start) = out.find(prefix) {
            let end = out[start..]
                .find(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-')
                .map_or(out.len(), |rel| start + rel);
            if end - start >= prefix.len() + 8 {
                out.replace_range(start..end, "<REDACTED_API_KEY>");
            } else {
                break;
            }
        }
    }
    out
}
