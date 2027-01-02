//! `P1`: Thin, Stateless Streaming ACP & A2A 1.0 JSON-RPC Protocol Adapters over [`NextAgent`].
//!
//! - Preserves 100% partial-turn `TokenCounts` in `error.data.usage` on mid-flight cancellation
//!   or transport failures (`#50` parity).
//! - Propagates incoming W3C `traceparent` headers/metadata into `NextAgent`'s `agent.run` span.
//! - Operates over any async duplex stream (`tokio::io::duplex` for `< 5 ms` in-process tests
//!   under `lldb-mcp`, or stdio for `spec-ai-next acp`).

use crate::config::NextConfig;
use crate::embed::TextEmbedder;
use crate::runtime::{ControlLoopHook, NextAgent, StepControlFrame, TurnReport};
use crate::tools::ToolExecOutcome;
use crate::transport::{LlmTransport, StreamChunk, TokenCounts};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tracing::Instrument;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum A2aTaskState {
    Working,
    Completed,
    Canceled,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct A2aTaskRecord {
    pub id: String,
    pub state: A2aTaskState,
    pub traceparent: Option<String>,
    pub response_text: Option<String>,
    pub error_message: Option<String>,
    pub usage: TokenCounts,
    pub steps_completed: usize,
    pub report: Option<TurnReport>,
}

/// Shared hook recording partial step tokens & streaming notifications while keeping `NextAgent`
/// completely free of JSON-RPC protocol types.
struct ProtocolStepRecorder {
    accumulated_usage: Mutex<TokenCounts>,
    steps_seen: Mutex<usize>,
    notifications: Mutex<Vec<Value>>,
    session_id: String,
}

impl ProtocolStepRecorder {
    fn new(session_id: impl Into<String>) -> Self {
        Self {
            accumulated_usage: Mutex::new(TokenCounts::default()),
            steps_seen: Mutex::new(0),
            notifications: Mutex::new(Vec::new()),
            session_id: session_id.into(),
        }
    }

    fn usage(&self) -> TokenCounts {
        *self.accumulated_usage.lock().unwrap()
    }

    fn steps(&self) -> usize {
        *self.steps_seen.lock().unwrap()
    }

    fn drain_notifications(&self) -> Vec<Value> {
        std::mem::take(&mut *self.notifications.lock().unwrap())
    }
}

impl ControlLoopHook for ProtocolStepRecorder {
    fn on_stream_delta(&self, step_index: usize, chunk: &StreamChunk) {
        if let Some(ref text) = chunk.content_delta
            && !text.is_empty()
        {
            self.notifications.lock().unwrap().push(json!({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": self.session_id,
                    "kind": "agent_message_chunk",
                    "stepIndex": step_index,
                    "text": text,
                }
            }));
        }
    }

    fn on_tool_complete(&self, step_index: usize, outcome: &ToolExecOutcome) {
        self.notifications.lock().unwrap().push(json!({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": self.session_id,
                "kind": "tool_call_completed",
                "stepIndex": step_index,
                "toolName": outcome.tool_name,
                "callId": outcome.call_id,
                "succeeded": outcome.succeeded && !outcome.command_failed,
            }
        }));
    }

    fn after_step(&self, frame: &StepControlFrame) {
        self.accumulated_usage
            .lock()
            .unwrap()
            .accumulate(frame.usage);
        *self.steps_seen.lock().unwrap() += 1;
        let arm = frame.l3.applied_regime.map_or("baseline", |r| r.as_str());
        self.notifications.lock().unwrap().push(json!({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": self.session_id,
                "kind": "tinymind_step_frame",
                "stepIndex": frame.step_index,
                "regime": arm,
                "model": frame.l3.dispatch.model,
                "usage": frame.usage,
            }
        }));
    }
}

/// Validate W3C `traceparent` (`00-<32hex>-<16hex>-<2hex>`).
pub fn parse_w3c_traceparent(raw: Option<&str>) -> Option<String> {
    let s = raw?.trim();
    let parts: Vec<&str> = s.split('-').collect();
    if parts.len() != 4 {
        return None;
    }
    let valid = parts[0].len() == 2
        && parts[1].len() == 32
        && parts[1].chars().all(|c| c.is_ascii_hexdigit())
        && parts[2].len() == 16
        && parts[2].chars().all(|c| c.is_ascii_hexdigit())
        && parts[3].len() == 2;
    valid.then(|| s.to_string())
}

/// Stateless ACP JSON-RPC 2.0 session server over newline-delimited streams.
pub struct AcpServer {
    default_workspace: PathBuf,
    base_config: NextConfig,
    embedder: Arc<dyn TextEmbedder>,
    transport: Arc<dyn LlmTransport>,
    cancel_flag: Arc<AtomicBool>,
}

impl AcpServer {
    pub fn new(
        default_workspace: impl Into<PathBuf>,
        base_config: NextConfig,
        embedder: Arc<dyn TextEmbedder>,
        transport: Arc<dyn LlmTransport>,
    ) -> Self {
        Self {
            default_workspace: default_workspace.into(),
            base_config,
            embedder,
            transport,
            cancel_flag: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn cancel_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel_flag)
    }

    pub async fn serve_stream<R, W>(&self, reader: R, mut writer: W) -> anyhow::Result<()>
    where
        R: tokio::io::AsyncRead + Unpin,
        W: tokio::io::AsyncWrite + Unpin,
    {
        let mut sessions: HashMap<String, NextAgent> = HashMap::new();
        let mut lines = BufReader::new(reader).lines();

        while let Some(line) = lines.next_line().await? {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(req) = serde_json::from_str::<Value>(trimmed) else {
                continue;
            };
            let id = req.get("id").cloned().unwrap_or(Value::Null);
            let method = req.get("method").and_then(Value::as_str).unwrap_or("");
            let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

            match method {
                "initialize" => {
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "protocolVersion": 1,
                            "serverInfo": { "name": "spec-ai-next", "version": env!("CARGO_PKG_VERSION") },
                            "capabilities": { "streaming": true, "tinymindLayers": "L0..L6" }
                        }
                    });
                    write_json_line(&mut writer, &resp).await?;
                },
                "session/new" => {
                    let ws = params
                        .get("cwd")
                        .and_then(Value::as_str)
                        .map_or_else(|| self.default_workspace.clone(), PathBuf::from);
                    let agent = NextAgent::new(
                        ws,
                        self.base_config.clone(),
                        self.embedder.clone(),
                        self.transport.clone(),
                    );
                    let sid = agent.session_id().to_string();
                    sessions.insert(sid.clone(), agent);
                    let resp = json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": { "sessionId": sid }
                    });
                    write_json_line(&mut writer, &resp).await?;
                },
                "session/cancel" => {
                    self.cancel_flag.store(true, Ordering::SeqCst);
                    if !id.is_null() {
                        let resp =
                            json!({ "jsonrpc": "2.0", "id": id, "result": { "cancelled": true } });
                        write_json_line(&mut writer, &resp).await?;
                    }
                },
                "session/prompt" => {
                    let resp_msgs = self.handle_acp_prompt(&mut sessions, id, &params).await;
                    for msg in resp_msgs {
                        write_json_line(&mut writer, &msg).await?;
                    }
                },
                other => {
                    let err = json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32601, "message": format!("Method not found: {other}") }
                    });
                    write_json_line(&mut writer, &err).await?;
                },
            }
        }
        Ok(())
    }

    async fn handle_acp_prompt(
        &self,
        sessions: &mut HashMap<String, NextAgent>,
        id: Value,
        params: &Value,
    ) -> Vec<Value> {
        let sid = params
            .get("sessionId")
            .and_then(Value::as_str)
            .unwrap_or("");
        let prompt = extract_acp_prompt_text(params);
        let traceparent =
            parse_w3c_traceparent(params.pointer("/_meta/traceparent").and_then(Value::as_str));

        let Some(agent) = sessions.get_mut(sid) else {
            return vec![json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32602, "message": format!("Unknown sessionId '{sid}'") }
            })];
        };

        self.cancel_flag.store(false, Ordering::SeqCst);
        let recorder = Arc::new(ProtocolStepRecorder::new(sid));
        agent.set_hook(Some(recorder.clone()));
        agent.set_cancel_flag(Some(Arc::clone(&self.cancel_flag)));
        agent.set_traceparent(traceparent.clone());

        let span = tracing::info_span!(
            "acp.session.prompt",
            session_id = sid,
            w3c.traceparent = traceparent.as_deref().unwrap_or(""),
        );
        let res = agent.run_turn(&prompt).instrument(span).await;
        let mut out = recorder.drain_notifications();

        match res {
            Ok(report) if report.stop_reason == "cancelled" => {
                out.push(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": {
                        "code": -32800,
                        "message": "Turn cancelled",
                        "data": {
                            "stopReason": "cancelled",
                            "stepsCompleted": report.steps.len(),
                            "usage": report.total_usage,
                        }
                    }
                }));
            },
            Ok(report) => {
                out.push(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "stopReason": "end_turn",
                        "response": report.final_response,
                        "usage": report.total_usage,
                        "steps": report.steps.len(),
                        "traceparent": traceparent,
                    }
                }));
            },
            Err(err) => {
                // #50 parity: preserve exact partial turn TokenCounts on mid-flight error!
                let partial_usage = recorder.usage();
                out.push(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": {
                        "code": -32000,
                        "message": err.to_string(),
                        "data": {
                            "stepsCompleted": recorder.steps(),
                            "usage": partial_usage,
                        }
                    }
                }));
            },
        }
        out
    }
}

fn extract_acp_prompt_text(params: &Value) -> String {
    if let Some(s) = params.get("prompt").and_then(Value::as_str) {
        return s.to_string();
    }
    if let Some(arr) = params.get("prompt").and_then(Value::as_array) {
        return arr
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");
    }
    String::new()
}

async fn write_json_line<W: tokio::io::AsyncWrite + Unpin>(
    writer: &mut W,
    val: &Value,
) -> anyhow::Result<()> {
    let mut line = serde_json::to_vec(val)?;
    line.push(b'\n');
    writer.write_all(&line).await?;
    writer.flush().await?;
    Ok(())
}

/// In-process A2A 1.0 JSON-RPC service (`agent/card`, `message/send`, `tasks/get`, `tasks/cancel`).
pub struct A2aService {
    workspace: PathBuf,
    base_config: NextConfig,
    embedder: Arc<dyn TextEmbedder>,
    transport: Arc<dyn LlmTransport>,
    tasks: Arc<Mutex<HashMap<String, A2aTaskRecord>>>,
    cancels: Arc<Mutex<HashMap<String, Arc<AtomicBool>>>>,
}

impl A2aService {
    pub fn new(
        workspace: impl Into<PathBuf>,
        base_config: NextConfig,
        embedder: Arc<dyn TextEmbedder>,
        transport: Arc<dyn LlmTransport>,
    ) -> Self {
        Self {
            workspace: workspace.into(),
            base_config,
            embedder,
            transport,
            tasks: Arc::new(Mutex::new(HashMap::new())),
            cancels: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub async fn handle_rpc(&self, req: &Value) -> Value {
        let id = req.get("id").cloned().unwrap_or(Value::Null);
        let method = req.get("method").and_then(Value::as_str).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        match method {
            "agent/card" | "GetAgentCard" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "name": "spec-ai-next",
                    "version": env!("CARGO_PKG_VERSION"),
                    "protocolVersion": "1.0",
                    "capabilities": { "streaming": true, "pushNotifications": false }
                }
            }),
            "message/send" | "SendMessage" => self.handle_send_message(id, &params).await,
            "tasks/get" | "GetTask" => self.handle_get_task(id, &params),
            "tasks/cancel" | "CancelTask" => self.handle_cancel_task(id, &params),
            other => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": format!("Unknown A2A method '{other}'") }
            }),
        }
    }

    async fn handle_send_message(&self, id: Value, params: &Value) -> Value {
        let task_id = params
            .get("taskId")
            .and_then(Value::as_str)
            .map_or_else(|| format!("task-{}", uuid::Uuid::new_v4()), str::to_string);
        let prompt = extract_a2a_message_text(params);
        if prompt.trim().eq_ignore_ascii_case("PING") {
            let rec = A2aTaskRecord {
                id: task_id.clone(),
                state: A2aTaskState::Completed,
                traceparent: None,
                response_text: Some("PONG".to_string()),
                error_message: None,
                usage: TokenCounts::default(),
                steps_completed: 0,
                report: None,
            };
            self.tasks.lock().unwrap().insert(task_id, rec.clone());
            return json!({ "jsonrpc": "2.0", "id": id, "result": rec });
        }

        let traceparent = parse_w3c_traceparent(
            params
                .pointer("/metadata/traceparent")
                .and_then(Value::as_str),
        );
        let cancel = Arc::new(AtomicBool::new(false));
        self.cancels
            .lock()
            .unwrap()
            .insert(task_id.clone(), Arc::clone(&cancel));
        self.tasks.lock().unwrap().insert(
            task_id.clone(),
            A2aTaskRecord {
                id: task_id.clone(),
                state: A2aTaskState::Working,
                traceparent: traceparent.clone(),
                response_text: None,
                error_message: None,
                usage: TokenCounts::default(),
                steps_completed: 0,
                report: None,
            },
        );

        let recorder = Arc::new(ProtocolStepRecorder::new(&task_id));
        let mut agent = NextAgent::new(
            &self.workspace,
            self.base_config.clone(),
            self.embedder.clone(),
            self.transport.clone(),
        );
        agent.set_hook(Some(recorder.clone()));
        agent.set_cancel_flag(Some(cancel));
        agent.set_traceparent(traceparent.clone());

        let rec = match agent.run_turn(&prompt).await {
            Ok(rep) => {
                let state = if rep.stop_reason == "cancelled" {
                    A2aTaskState::Canceled
                } else {
                    A2aTaskState::Completed
                };
                A2aTaskRecord {
                    id: task_id.clone(),
                    state,
                    traceparent,
                    response_text: Some(rep.final_response.clone()),
                    error_message: None,
                    usage: rep.total_usage,
                    steps_completed: rep.steps.len(),
                    report: Some(rep),
                }
            },
            Err(err) => A2aTaskRecord {
                id: task_id.clone(),
                state: A2aTaskState::Failed,
                traceparent,
                response_text: None,
                error_message: Some(err.to_string()),
                usage: recorder.usage(),
                steps_completed: recorder.steps(),
                report: None,
            },
        };
        self.tasks.lock().unwrap().insert(task_id, rec.clone());
        json!({ "jsonrpc": "2.0", "id": id, "result": rec })
    }

    fn handle_get_task(&self, id: Value, params: &Value) -> Value {
        let tid = params
            .get("id")
            .or_else(|| params.get("taskId"))
            .and_then(Value::as_str)
            .unwrap_or("");
        match self.tasks.lock().unwrap().get(tid).cloned() {
            Some(rec) => json!({ "jsonrpc": "2.0", "id": id, "result": rec }),
            None => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32001, "message": format!("Task '{tid}' not found") }
            }),
        }
    }

    fn handle_cancel_task(&self, id: Value, params: &Value) -> Value {
        let tid = params
            .get("id")
            .or_else(|| params.get("taskId"))
            .and_then(Value::as_str)
            .unwrap_or("");
        if let Some(flag) = self.cancels.lock().unwrap().get(tid) {
            flag.store(true, Ordering::SeqCst);
        }
        if let Some(rec) = self.tasks.lock().unwrap().get_mut(tid) {
            rec.state = A2aTaskState::Canceled;
            return json!({ "jsonrpc": "2.0", "id": id, "result": rec.clone() });
        }
        json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": -32001, "message": format!("Task '{tid}' not found") }
        })
    }
}

fn extract_a2a_message_text(params: &Value) -> String {
    if let Some(s) = params.pointer("/message/text").and_then(Value::as_str) {
        return s.to_string();
    }
    if let Some(parts) = params.pointer("/message/parts").and_then(Value::as_array) {
        return parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");
    }
    params
        .get("prompt")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string()
}
