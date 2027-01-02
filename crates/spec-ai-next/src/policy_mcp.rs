//! `P2`: Pre-`L4` Deterministic Policy Gate (`spec-ai-policy` schema-compatible)
//! & `blink`-Scoped External / MCP Tool Registry.
//!
//! Architectural boundary:
//! 1. Deterministic [`PolicyAuthorizer`] runs **ahead** of `L4ToolGate` (`Policy -> L4 QGbdt -> Tool`).
//!    Policy denials never train `L2`/`L3`/`L5` as transient model stalls.
//! 2. External MCP tools are embedded once via `blink` on handshake; when `> max_unscoped_tools`
//!    are mounted, `Scout` / `CompactRecover` steps advertise only top-`K` `blink`-matched MCP
//!    schemas plus a sticky per-turn allowlist (preserving KV prefix stability!).

use crate::embed::{BlinkVector, TextEmbedder};
use crate::tools::ToolExecOutcome;
use crate::transport::ToolSpec;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::sync::Mutex;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicyEffect {
    Allow,
    Deny,
    RequireApproval,
}

/// Wire-compatible with `spec_ai_policy::policy::PolicyRule` (`agent`, `action`, `resource`, `effect`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyRule {
    pub agent: String,
    pub action: String,
    pub resource: String,
    pub effect: PolicyEffect,
}

impl PolicyRule {
    pub fn matches(&self, agent: &str, action: &str, resource: &str) -> bool {
        wildcard_match(&self.agent, agent)
            && wildcard_match(&self.action, action)
            && wildcard_match(&self.resource, resource)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum PolicyVerdict {
    Allow,
    Deny { reason: String },
    ApprovalRequired { reason: String },
}

impl PolicyVerdict {
    pub const fn is_allowed(&self) -> bool {
        matches!(self, Self::Allow)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PolicyEngine {
    pub rules: Vec<PolicyRule>,
}

impl PolicyEngine {
    pub fn new(rules: Vec<PolicyRule>) -> Self {
        Self { rules }
    }

    /// Evaluate `(agent, tool_name, resource_hint)` deterministically (deny-overrides-allow).
    pub fn evaluate(&self, agent: &str, tool_name: &str, args: &Value) -> PolicyVerdict {
        let resource = extract_resource_target(tool_name, args);
        let mut matched_allow = false;
        let mut matched_approval = None;

        for rule in &self.rules {
            let hit = rule.matches(agent, tool_name, &resource)
                || rule.matches(agent, "tool_call", tool_name)
                || rule.matches(agent, "tool_call", &resource);
            if !hit {
                continue;
            }
            match rule.effect {
                PolicyEffect::Deny => {
                    return PolicyVerdict::Deny {
                        reason: format!(
                            "POLICY_DENIED: Rule ({}, {}, {}) denied tool '{}' on '{}'",
                            rule.agent, rule.action, rule.resource, tool_name, resource
                        ),
                    };
                },
                PolicyEffect::RequireApproval => {
                    matched_approval = Some(format!(
                        "POLICY_APPROVAL_REQUIRED: Rule ({}, {}, {}) requires explicit approval for '{}'",
                        rule.agent, rule.action, rule.resource, tool_name
                    ));
                },
                PolicyEffect::Allow => {
                    matched_allow = true;
                },
            }
        }

        if let Some(reason) = matched_approval {
            return PolicyVerdict::ApprovalRequired { reason };
        }
        let _ = matched_allow;
        PolicyVerdict::Allow
    }
}

fn extract_resource_target(tool_name: &str, args: &Value) -> String {
    if let Some(p) = args.get("path").and_then(Value::as_str) {
        return p.to_string();
    }
    if let Some(cmd) = args.get("command").and_then(Value::as_str) {
        return cmd.to_string();
    }
    tool_name.to_string()
}

fn wildcard_match(pattern: &str, value: &str) -> bool {
    if pattern == "*" {
        return true;
    }
    if let Some(prefix) = pattern.strip_suffix('*') {
        return value.starts_with(prefix);
    }
    if let Some(suffix) = pattern.strip_prefix('*') {
        return value.ends_with(suffix);
    }
    pattern == value
}

#[async_trait]
pub trait ExternalToolProvider: Send + Sync {
    fn specs(&self) -> Vec<ToolSpec>;

    async fn execute(&self, call_id: &str, name: &str, args: &Value) -> Option<ToolExecOutcome>;
}

struct IndexedExternalTool {
    spec: ToolSpec,
    vec: BlinkVector,
}

/// `blink`-indexed MCP / external tool registry that freezes scoped tool schemas once at `L1`
/// turn intake so advertised `tools` never expand or flap across mid-turn regime transitions.
pub struct BlinkScopedToolRegistry {
    provider: Box<dyn ExternalToolProvider>,
    indexed: Vec<IndexedExternalTool>,
    sticky_turn_names: Mutex<HashSet<String>>,
    frozen_turn_names: Mutex<Option<HashSet<String>>>,
    pub max_unscoped_tools: usize,
    pub top_k_when_scoped: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ToolSchemaScopeStats {
    pub total_external_tools: usize,
    pub advertised_external_tools: usize,
    pub estimated_schema_tokens: u32,
}

impl BlinkScopedToolRegistry {
    pub fn new(
        provider: Box<dyn ExternalToolProvider>,
        embedder: &dyn TextEmbedder,
        max_unscoped_tools: usize,
        top_k_when_scoped: usize,
    ) -> Self {
        let specs = provider.specs();
        let indexed = specs
            .into_iter()
            .map(|spec| {
                let text = format!("{} {}", spec.name, spec.description);
                let vec = embedder.embed(&text);
                IndexedExternalTool { spec, vec }
            })
            .collect();
        Self {
            provider,
            indexed,
            sticky_turn_names: Mutex::new(HashSet::new()),
            frozen_turn_names: Mutex::new(None),
            max_unscoped_tools: max_unscoped_tools.max(1),
            top_k_when_scoped: top_k_when_scoped.max(1),
        }
    }

    pub fn reset_turn(&self) {
        self.sticky_turn_names.lock().unwrap().clear();
        *self.frozen_turn_names.lock().unwrap() = None;
    }

    /// Freeze the advertised external tool set once at `L1` turn intake so every step in the turn
    /// (`Scout`, `PreciseEdit`, `DeepDiagnose`, `CompactRecover`, `FanOutDecompose`) presents a
    /// 100% byte-identical `tools` KV prefix.
    pub fn freeze_for_turn(
        &self,
        prompt_vec: &BlinkVector,
        enable_scoping: bool,
    ) -> (Vec<ToolSpec>, ToolSchemaScopeStats) {
        *self.frozen_turn_names.lock().unwrap() = None;
        self.select_for_step(prompt_vec, enable_scoping)
    }

    pub fn select_for_step(
        &self,
        query_vec: &BlinkVector,
        scope_aggressively: bool,
    ) -> (Vec<ToolSpec>, ToolSchemaScopeStats) {
        let total = self.indexed.len();
        if total == 0 {
            return (Vec::new(), ToolSchemaScopeStats::default());
        }

        let selected_specs: Vec<ToolSpec> = {
            let mut frozen = self.frozen_turn_names.lock().unwrap();
            if let Some(ref names) = *frozen {
                self.indexed
                    .iter()
                    .filter(|t| names.contains(&t.spec.name))
                    .map(|t| t.spec.clone())
                    .collect()
            } else if !scope_aggressively || total <= self.max_unscoped_tools {
                let all_names: HashSet<String> =
                    self.indexed.iter().map(|t| t.spec.name.clone()).collect();
                *frozen = Some(all_names);
                self.indexed.iter().map(|t| t.spec.clone()).collect()
            } else {
                let mut scored: Vec<(usize, f32)> = self
                    .indexed
                    .iter()
                    .enumerate()
                    .map(|(i, t)| (i, query_vec.cosine_similarity(&t.vec)))
                    .collect();
                scored.sort_by(|a, b| b.1.total_cmp(&a.1));

                let mut sticky = self.sticky_turn_names.lock().unwrap();
                for &(idx, _) in scored.iter().take(self.top_k_when_scoped) {
                    sticky.insert(self.indexed[idx].spec.name.clone());
                }
                let chosen = sticky.clone();
                drop(sticky);
                *frozen = Some(chosen.clone());
                self.indexed
                    .iter()
                    .filter(|t| chosen.contains(&t.spec.name))
                    .map(|t| t.spec.clone())
                    .collect()
            }
        };

        let est_bytes: usize = selected_specs
            .iter()
            .map(|s| s.name.len() + s.description.len() + s.parameters.to_string().len() + 24)
            .sum();
        let stats = ToolSchemaScopeStats {
            total_external_tools: total,
            advertised_external_tools: selected_specs.len(),
            estimated_schema_tokens: (est_bytes / 4) as u32,
        };
        (selected_specs, stats)
    }

    pub async fn try_execute(
        &self,
        call_id: &str,
        name: &str,
        args: &Value,
    ) -> Option<ToolExecOutcome> {
        self.sticky_turn_names
            .lock()
            .unwrap()
            .insert(name.to_string());
        self.provider.execute(call_id, name, args).await
    }
}

/// Newline-delimited JSON-RPC 2.0 MCP client over any async duplex/stdio stream (`tools/list`, `tools/call`).
pub struct JsonRpcMcpClient<R, W> {
    cached_specs: Vec<ToolSpec>,
    io: tokio::sync::Mutex<(BufReader<R>, W, u64)>,
}

impl<R, W> JsonRpcMcpClient<R, W>
where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
    W: tokio::io::AsyncWrite + Unpin + Send + 'static,
{
    pub async fn connect(reader: R, mut writer: W) -> anyhow::Result<Self> {
        let init_req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list",
            "params": {}
        });
        let mut buf_reader = BufReader::new(reader);
        writer.write_all(format!("{init_req}\n").as_bytes()).await?;
        writer.flush().await?;

        let mut line = String::new();
        buf_reader.read_line(&mut line).await?;
        let resp: Value = serde_json::from_str(line.trim())?;
        let cached_specs = parse_mcp_tools_list(&resp);

        Ok(Self {
            cached_specs,
            io: tokio::sync::Mutex::new((buf_reader, writer, 2)),
        })
    }
}

fn parse_mcp_tools_list(resp: &Value) -> Vec<ToolSpec> {
    let Some(arr) = resp.pointer("/result/tools").and_then(Value::as_array) else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|item| {
            let name = item.get("name")?.as_str()?.to_string();
            let description = item
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let parameters = item
                .get("inputSchema")
                .or_else(|| item.get("parameters"))
                .cloned()
                .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
            Some(ToolSpec {
                name,
                description,
                parameters,
            })
        })
        .collect()
}

#[async_trait]
impl<R, W> ExternalToolProvider for JsonRpcMcpClient<R, W>
where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
    W: tokio::io::AsyncWrite + Unpin + Send + 'static,
{
    fn specs(&self) -> Vec<ToolSpec> {
        self.cached_specs.clone()
    }

    async fn execute(&self, call_id: &str, name: &str, args: &Value) -> Option<ToolExecOutcome> {
        if !self.cached_specs.iter().any(|s| s.name == name) {
            return None;
        }
        let mut guard = self.io.lock().await;
        let id = guard.2;
        guard.2 += 1;
        let req = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": { "name": name, "arguments": args }
        });
        if guard
            .1
            .write_all(format!("{req}\n").as_bytes())
            .await
            .is_err()
        {
            return Some(mcp_err_outcome(call_id, name, args, "MCP write error"));
        }
        let _ = guard.1.flush().await;
        let mut line = String::new();
        if guard.0.read_line(&mut line).await.is_err() || line.trim().is_empty() {
            return Some(mcp_err_outcome(
                call_id,
                name,
                args,
                "MCP EOF reading response",
            ));
        }
        let Ok(resp) = serde_json::from_str::<Value>(line.trim()) else {
            return Some(mcp_err_outcome(call_id, name, args, "MCP invalid JSON"));
        };
        let is_err = resp
            .pointer("/result/isError")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            || resp.get("error").is_some();
        let text = resp
            .pointer("/result/content/0/text")
            .and_then(Value::as_str)
            .or_else(|| resp.pointer("/error/message").and_then(Value::as_str))
            .unwrap_or("")
            .to_string();

        Some(ToolExecOutcome {
            tool_name: name.to_string(),
            call_id: call_id.to_string(),
            arguments: args.clone(),
            output: text,
            succeeded: !is_err,
            command_failed: is_err,
            check_errors: None,
            files_read: Vec::new(),
            files_mutated: Vec::new(),
        })
    }
}

fn mcp_err_outcome(call_id: &str, name: &str, args: &Value, msg: &str) -> ToolExecOutcome {
    ToolExecOutcome {
        tool_name: name.to_string(),
        call_id: call_id.to_string(),
        arguments: args.clone(),
        output: msg.to_string(),
        succeeded: false,
        command_failed: true,
        check_errors: None,
        files_read: Vec::new(),
        files_mutated: Vec::new(),
    }
}
