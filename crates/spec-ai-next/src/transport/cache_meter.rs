//! Deterministic wire-level KV prefix-cache meter for OpenAI-compatible transports.
//!
//! Tracks exact byte/token prefix reuse across steps, multi-turn history epochs, model tiers,
//! and multi-replica `prompt_cache_key` routing so unit tests, `EvalSuiteReport`, OpenTelemetry
//! metrics, and `spec-ai-monitor` have quantifiable cache-hit percentages and root-cause break
//! attribution without live API spend.

use super::{ChatMessage, GenerationParams, TokenCounts, ToolSpec};
use crate::layers::L6_FOLDED_PREFIX;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Per-step KV prefix-cache telemetry attached to [`crate::runtime::StepControlFrame`],
/// OpenTelemetry `gen_ai.client.infer` spans/metrics, ATIF trajectories, and `.behavior.json`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct KvCacheTelemetry {
    pub provider_prompt_tokens: u32,
    pub provider_cached_tokens: u32,
    pub provider_hit_pct: f32,
    pub wire_prefix_tokens: u32,
    pub wire_cached_prefix_tokens: u32,
    pub wire_hit_pct: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_break_reason: Option<String>,
}

impl KvCacheTelemetry {
    pub fn with_provider_usage(mut self, usage: TokenCounts) -> Self {
        self.provider_prompt_tokens = usage.prompt_tokens;
        self.provider_cached_tokens = usage.cached_tokens.min(usage.prompt_tokens);
        self.provider_hit_pct = pct(self.provider_cached_tokens, self.provider_prompt_tokens);
        self
    }

    /// Best available cache-hit percentage: uses wire-level prefix hit when transport is scripted,
    /// or provider-reported hit percentage on live endpoints.
    pub fn effective_hit_pct(&self, is_scripted: bool) -> f32 {
        if is_scripted || self.provider_prompt_tokens == 0 {
            self.wire_hit_pct
        } else {
            self.provider_hit_pct
        }
    }

    pub fn is_unforced_break(&self) -> bool {
        matches!(
            self.prefix_break_reason.as_deref(),
            Some(
                "replica_cache_key_miss"
                    | "tools_schema_mutated"
                    | "system_prompt_mutated"
                    | "history_offset_shifted"
            )
        )
    }
}

#[derive(Debug, Clone)]
struct StoredWireEntry {
    stream_id: String,
    replica: usize,
    model: String,
    tools_hash: [u8; 32],
    system_hash: [u8; 32],
    message_hashes: Vec<[u8; 32]>,
}

/// Thread-safe KV prefix-cache simulator shared across a `NextAgent` session and its workers.
pub struct KvPrefixCacheMeter {
    num_replicas: usize,
    rr_counter: AtomicUsize,
    entries: Mutex<Vec<StoredWireEntry>>,
}

impl Default for KvPrefixCacheMeter {
    fn default() -> Self {
        Self::new(2)
    }
}

impl KvPrefixCacheMeter {
    pub fn new(num_replicas: usize) -> Self {
        Self {
            num_replicas: num_replicas.max(1),
            rr_counter: AtomicUsize::new(0),
            entries: Mutex::new(Vec::new()),
        }
    }

    pub fn reset(&self) {
        self.entries.lock().unwrap().clear();
        self.rr_counter.store(0, Ordering::SeqCst);
    }

    /// Observe an outbound OpenAI-compatible request and compute exact wire-level prefix hits.
    pub fn observe_request(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        params: &GenerationParams,
    ) -> KvCacheTelemetry {
        self.observe_request_for_stream("default", messages, tools, params)
    }

    /// Observe an outbound request scoped to `stream_id` (distinguishing intra-stream history
    /// shifts from cross-worker shared `[tools + System]` radix-tree branch hits).
    pub fn observe_request_for_stream(
        &self,
        stream_id: &str,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        params: &GenerationParams,
    ) -> KvCacheTelemetry {
        let replica = match params.prompt_cache_key.as_deref() {
            Some(k) if !k.is_empty() => stable_replica(k, self.num_replicas),
            _ => self.rr_counter.fetch_add(1, Ordering::Relaxed) % self.num_replicas,
        };

        let tools_json = json!(
            tools
                .iter()
                .map(|t| json!({"n": t.name, "d": t.description, "p": t.parameters}))
                .collect::<Vec<_>>()
        );
        let tools_bytes = tools_json.to_string();
        let tools_hash = *blake3::hash(tools_bytes.as_bytes()).as_bytes();
        let tools_tokens = if tools.is_empty() {
            0
        } else {
            approx_str_tokens(&tools_bytes)
        };

        let mut system_concat = String::new();
        let mut msg_hashes = Vec::with_capacity(messages.len());
        let mut msg_tokens = Vec::with_capacity(messages.len());
        let mut msg_is_folded = Vec::with_capacity(messages.len());

        for m in messages {
            match m {
                ChatMessage::System { content } => {
                    if !system_concat.is_empty() {
                        system_concat.push('\n');
                    }
                    system_concat.push_str(content);
                },
                _ => {
                    let s = serde_json::to_string(m).unwrap_or_default();
                    msg_hashes.push(*blake3::hash(s.as_bytes()).as_bytes());
                    msg_tokens.push(approx_str_tokens(&s));
                    let folded = matches!(
                        m,
                        ChatMessage::Tool { content, .. } if content.starts_with(L6_FOLDED_PREFIX)
                    );
                    msg_is_folded.push(folded);
                },
            }
        }

        let system_hash = *blake3::hash(system_concat.as_bytes()).as_bytes();
        let system_tokens = if system_concat.is_empty() {
            0
        } else {
            approx_str_tokens(&system_concat)
        };

        let total_msg_tokens: u32 = msg_tokens.iter().copied().sum();
        let wire_prefix_tokens = tools_tokens
            .saturating_add(system_tokens)
            .saturating_add(total_msg_tokens)
            .max(1);

        let mut guard = self.entries.lock().unwrap();

        let mut best_same_replica_cached = 0u32;
        let mut best_other_replica_cached = 0u32;
        let mut saw_same_replica_diff_model = false;
        let mut saw_same_model_diff_tools = false;
        let mut saw_same_tools_diff_system = false;
        let mut first_msg_mismatch: Option<(usize, usize)> = None;

        for entry in guard.iter() {
            let lcp = compute_lcp_tokens(
                entry,
                tools_hash,
                tools_tokens,
                system_hash,
                system_tokens,
                &msg_hashes,
                &msg_tokens,
            );
            if entry.replica != replica {
                if entry.model == params.model {
                    best_other_replica_cached = best_other_replica_cached.max(lcp.0);
                }
                continue;
            }
            if entry.model != params.model {
                saw_same_replica_diff_model = true;
                continue;
            }
            if entry.tools_hash != tools_hash {
                saw_same_model_diff_tools = true;
                continue;
            }
            if entry.system_hash != system_hash {
                saw_same_tools_diff_system = true;
                best_same_replica_cached = best_same_replica_cached.max(tools_tokens);
                continue;
            }

            let candidate_mismatch = if entry.stream_id == stream_id {
                lcp.1
                    .filter(|&m_idx| m_idx < entry.message_hashes.len())
                    .map(|m_idx| (m_idx, entry.message_hashes.len()))
            } else {
                None
            };
            if lcp.0 > best_same_replica_cached {
                best_same_replica_cached = lcp.0;
                first_msg_mismatch = candidate_mismatch;
            } else if lcp.0 == best_same_replica_cached && candidate_mismatch.is_none() {
                first_msg_mismatch = None;
            }
        }

        let had_prior_entries = !guard.is_empty();
        let prefix_break_reason = if !had_prior_entries {
            None
        } else if let Some((mismatch_idx, _prev_len)) =
            first_msg_mismatch.filter(|_| msg_hashes.len() > 1)
        {
            if msg_is_folded.get(mismatch_idx).copied().unwrap_or(false) {
                Some("l6_sawtooth_fold".to_string())
            } else {
                Some("history_offset_shifted".to_string())
            }
        } else if best_same_replica_cached == 0 {
            if best_other_replica_cached > 0 {
                Some("replica_cache_key_miss".to_string())
            } else if saw_same_model_diff_tools {
                Some("tools_schema_mutated".to_string())
            } else if saw_same_replica_diff_model {
                Some("model_tier_switch".to_string())
            } else {
                None
            }
        } else if saw_same_tools_diff_system && best_same_replica_cached <= tools_tokens {
            Some("system_prompt_mutated".to_string())
        } else {
            None
        };

        let wire_cached = best_same_replica_cached.min(wire_prefix_tokens);

        guard.push(StoredWireEntry {
            stream_id: stream_id.to_string(),
            replica,
            model: params.model.clone(),
            tools_hash,
            system_hash,
            message_hashes: msg_hashes,
        });

        KvCacheTelemetry {
            provider_prompt_tokens: 0,
            provider_cached_tokens: 0,
            provider_hit_pct: 0.0,
            wire_prefix_tokens,
            wire_cached_prefix_tokens: wire_cached,
            wire_hit_pct: pct(wire_cached, wire_prefix_tokens),
            prefix_break_reason,
        }
    }
}

fn compute_lcp_tokens(
    entry: &StoredWireEntry,
    tools_hash: [u8; 32],
    tools_tokens: u32,
    system_hash: [u8; 32],
    system_tokens: u32,
    msg_hashes: &[[u8; 32]],
    msg_tokens: &[u32],
) -> (u32, Option<usize>) {
    if entry.tools_hash != tools_hash {
        return (0, None);
    }
    let mut cached = tools_tokens;
    if entry.system_hash != system_hash {
        return (cached, None);
    }
    cached = cached.saturating_add(system_tokens);

    let shared = entry.message_hashes.len().min(msg_hashes.len());
    for i in 0..shared {
        if entry.message_hashes[i] != msg_hashes[i] {
            return (cached, Some(i));
        }
        cached = cached.saturating_add(msg_tokens[i]);
    }
    (cached, None)
}

fn stable_replica(key: &str, num_replicas: usize) -> usize {
    let h = blake3::hash(key.as_bytes());
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&h.as_bytes()[..8]);
    (u64::from_le_bytes(bytes) as usize) % num_replicas.max(1)
}

fn approx_str_tokens(s: &str) -> u32 {
    s.len().div_ceil(4).max(1) as u32
}

pub fn pct(numer: u32, denom: u32) -> f32 {
    if denom == 0 {
        0.0
    } else {
        ((numer as f64 / denom as f64) * 100.0).clamp(0.0, 100.0) as f32
    }
}
