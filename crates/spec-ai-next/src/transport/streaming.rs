//! `P3`: Streaming SSE Transport, Fixed-Point `Q16_16` Mid-Stream Spin-Abort Monitor,
//! and Gemini KV-Cache Metadata Projector.

use super::{
    ChatMessage, GenerationParams, LlmCompletion, LlmTransport, TokenCounts, ToolCallSpec,
    ToolSpec, TransportError,
};
use crate::layers::L6_FOLDED_PREFIX;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tinymind::Q16_16;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StreamChunk {
    pub reasoning_delta: Option<String>,
    pub content_delta: Option<String>,
    pub tool_calls: Vec<ToolCallSpec>,
    pub usage: Option<TokenCounts>,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamHealthTrace {
    pub streamed: bool,
    pub ttft_ms: u64,
    pub chunks_observed: usize,
    pub repeat_ratio_q16: u32,
    pub min_entropy_q16: u32,
    pub spin_aborted: bool,
    pub early_abort_saved_tokens: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamDirective {
    Continue,
    AbortReasoningSpin,
}

#[inline(never)]
pub fn debug_stream_spin_tripwire(trace: &StreamHealthTrace, reasoning_tail: &str) {
    std::hint::black_box((trace, reasoning_tail));
}

/// Fixed-point `tinymind::Q16_16` rolling shingle-collision & character-entropy monitor.
///
/// Detects cyclic `<think>` token spinning *mid-stream* (after `>= 1,800` reasoning bytes with
/// zero tool calls or visible content) and aborts early so `L2` + `L3` transition immediately
/// into `CompactRecover` (`Low` effort) without burning the remaining `10,000+` output tokens.
pub struct StreamHealthMonitor {
    started: Instant,
    ttft_ms: Option<u64>,
    chunks: usize,
    reasoning_buf: String,
    content_bytes: usize,
    has_tool_calls: bool,
    seen_shingles: HashSet<u64>,
    shingle_cursor: usize,
    repeat_ema: Q16_16,
    min_entropy_q16: u32,
    max_output_tokens: u32,
}

impl StreamHealthMonitor {
    pub fn new(max_output_tokens: u32) -> Self {
        Self {
            started: Instant::now(),
            ttft_ms: None,
            chunks: 0,
            reasoning_buf: String::new(),
            content_bytes: 0,
            has_tool_calls: false,
            seen_shingles: HashSet::new(),
            shingle_cursor: 0,
            repeat_ema: Q16_16::ZERO,
            min_entropy_q16: 65_536,
            max_output_tokens,
        }
    }

    pub fn observe_chunk(&mut self, chunk: &StreamChunk) -> StreamDirective {
        self.chunks = self.chunks.saturating_add(1);
        if self.ttft_ms.is_none()
            && (chunk.reasoning_delta.is_some()
                || chunk.content_delta.is_some()
                || !chunk.tool_calls.is_empty())
        {
            self.ttft_ms = Some(self.started.elapsed().as_millis() as u64);
        }
        if let Some(ref c) = chunk.content_delta
            && !c.is_empty()
        {
            self.content_bytes += c.len();
        }
        if !chunk.tool_calls.is_empty() {
            self.has_tool_calls = true;
        }
        if let Some(ref r) = chunk.reasoning_delta {
            self.reasoning_buf.push_str(r);
            self.advance_shingles();
        }

        // Only abort if NO content and NO tool calls have started, reasoning exceeds ~450 tokens
        // (1,800 bytes), and fixed-point shingle repetition EMA exceeds 0.58 (`38_010 / 65_536`).
        let repeat_raw = self.repeat_ema.raw().max(0) as u32;
        if !self.has_tool_calls
            && self.content_bytes == 0
            && self.reasoning_buf.len() >= 1_800
            && repeat_raw >= 38_010
        {
            let trace = self.finish(true);
            let tail_start = self
                .reasoning_buf
                .floor_char_boundary(self.reasoning_buf.len().saturating_sub(240));
            debug_stream_spin_tripwire(&trace, &self.reasoning_buf[tail_start..]);
            return StreamDirective::AbortReasoningSpin;
        }
        StreamDirective::Continue
    }

    fn advance_shingles(&mut self) {
        const WINDOW: usize = 32;
        const STEP: usize = 16;
        let bytes = self.reasoning_buf.as_bytes();
        let alpha = Q16_16::from_raw(8_192); // 0.125
        let one_minus_alpha = Q16_16::ONE - alpha;

        while self.shingle_cursor + WINDOW <= bytes.len() {
            let slice = &bytes[self.shingle_cursor..self.shingle_cursor + WINDOW];
            let h_bytes = blake3::hash(slice);
            let mut key = [0u8; 8];
            key.copy_from_slice(&h_bytes.as_bytes()[..8]);
            let sig = u64::from_le_bytes(key);
            let is_repeat = !self.seen_shingles.insert(sig);
            let sample = if is_repeat { Q16_16::ONE } else { Q16_16::ZERO };
            self.repeat_ema = (self.repeat_ema * one_minus_alpha) + (sample * alpha);

            let ent = approx_byte_diversity_q16(slice);
            if self.reasoning_buf.len() >= 512 && ent < self.min_entropy_q16 {
                self.min_entropy_q16 = ent;
            }
            self.shingle_cursor += STEP;
        }
    }

    pub fn finish(&self, spin_aborted: bool) -> StreamHealthTrace {
        let est_used_toks = ((self.reasoning_buf.len() + self.content_bytes) / 4) as u32;
        let saved = if spin_aborted {
            self.max_output_tokens.saturating_sub(est_used_toks)
        } else {
            0
        };
        StreamHealthTrace {
            streamed: self.chunks > 0,
            ttft_ms: self.ttft_ms.unwrap_or(0),
            chunks_observed: self.chunks,
            repeat_ratio_q16: self.repeat_ema.raw().max(0) as u32,
            min_entropy_q16: if self.min_entropy_q16 == 65_536 {
                0
            } else {
                self.min_entropy_q16
            },
            spin_aborted,
            early_abort_saved_tokens: saved,
        }
    }
}

fn approx_byte_diversity_q16(window: &[u8]) -> u32 {
    let mut mask = [0u64; 4];
    for &b in window {
        mask[(b >> 6) as usize] |= 1u64 << (b & 63);
    }
    let distinct: u32 = mask.iter().map(|m| m.count_ones()).sum();
    // 32-byte window: 16+ distinct ASCII bytes -> ~65536 (high diversity); <=4 distinct -> low.
    ((distinct.min(16) * 65_536) / 16).min(65_536)
}

/// Deterministic chunked SSE transport for testing mid-stream spin-abort vs healthy deep `<think>`
/// trajectories in `< 5 ms` with zero network traffic.
#[derive(Clone)]
pub struct ScriptedSseTransport {
    streams: Arc<Mutex<Vec<Vec<StreamChunk>>>>,
}

impl ScriptedSseTransport {
    pub fn new(streams: Vec<Vec<StreamChunk>>) -> Self {
        Self {
            streams: Arc::new(Mutex::new(streams)),
        }
    }
}

#[async_trait]
impl LlmTransport for ScriptedSseTransport {
    async fn complete(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        params: &GenerationParams,
        step_index: usize,
        delegation_depth: usize,
    ) -> Result<LlmCompletion, TransportError> {
        let (comp, _) = self
            .complete_streaming(messages, tools, params, step_index, delegation_depth, None)
            .await?;
        Ok(comp)
    }

    async fn complete_streaming(
        &self,
        _messages: &[ChatMessage],
        _tools: &[ToolSpec],
        params: &GenerationParams,
        step_index: usize,
        _delegation_depth: usize,
        mut on_delta: Option<&mut (dyn for<'a> FnMut(&'a StreamChunk) + Send)>,
    ) -> Result<(LlmCompletion, StreamHealthTrace), TransportError> {
        let chunks = {
            let mut guard = self.streams.lock().unwrap();
            if guard.is_empty() {
                return Err(TransportError::Other(anyhow::anyhow!(
                    "ScriptedSseTransport exhausted at step {step_index}"
                )));
            }
            guard.remove(0)
        };

        let mut monitor = StreamHealthMonitor::new(params.max_output_tokens);
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls = Vec::new();
        let mut usage = TokenCounts {
            prompt_tokens: 1_400,
            completion_tokens: 0,
            total_tokens: 1_400,
            cached_tokens: 1_050,
            reasoning_tokens: None,
        };
        let mut finish_reason = "stop".to_string();

        for ch in &chunks {
            if let Some(ref mut cb) = on_delta {
                cb(ch);
            }
            if let Some(ref r) = ch.reasoning_delta {
                reasoning.push_str(r);
            }
            if let Some(ref c) = ch.content_delta {
                content.push_str(c);
            }
            if !ch.tool_calls.is_empty() {
                tool_calls.extend(ch.tool_calls.clone());
            }
            if let Some(u) = ch.usage {
                usage = u;
            }
            if let Some(ref fr) = ch.finish_reason {
                finish_reason = fr.clone();
            }

            if monitor.observe_chunk(ch) == StreamDirective::AbortReasoningSpin {
                let aborted_toks = ((reasoning.len() / 4) as u32).max(1);
                usage.completion_tokens = aborted_toks;
                usage.total_tokens = usage.prompt_tokens + aborted_toks;
                let trace = monitor.finish(true);
                return Ok((
                    LlmCompletion {
                        model: params.model.clone(),
                        content: String::new(),
                        reasoning: Some(reasoning),
                        tool_calls: Vec::new(),
                        finish_reason: "spin_aborted".to_string(),
                        usage,
                    },
                    trace,
                ));
            }
        }

        if usage.completion_tokens == 0 {
            let est = ((reasoning.len() + content.len()) / 4).max(32) as u32;
            usage.completion_tokens = est;
            usage.total_tokens = usage.prompt_tokens + est;
        }
        let trace = monitor.finish(false);
        Ok((
            LlmCompletion {
                model: params.model.clone(),
                content,
                reasoning: (!reasoning.is_empty()).then_some(reasoning),
                tool_calls,
                finish_reason,
                usage,
            },
            trace,
        ))
    }

    fn system_name(&self) -> &str {
        "scripted-sse"
    }
}

/// Project `NextAgent`'s append-only `ChatMessage` buffer into Gemini `generateContent` JSON,
/// annotating `cached_prefix_message_count` at the frozen system / `L6` checkpoint boundary.
pub fn build_gemini_contents_payload(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    params: &GenerationParams,
) -> Value {
    let mut sys_parts = Vec::new();
    let mut contents = Vec::new();
    let mut cached_prefix_messages = 0usize;

    for msg in messages {
        match msg {
            ChatMessage::System { content } => {
                sys_parts.push(json!({ "text": content }));
                cached_prefix_messages += 1;
            },
            ChatMessage::User { content } => {
                contents.push(json!({
                    "role": "user",
                    "parts": [{ "text": content }]
                }));
            },
            ChatMessage::Assistant {
                content,
                tool_calls,
                ..
            } => {
                let mut parts = Vec::new();
                if !content.is_empty() {
                    parts.push(json!({ "text": content }));
                }
                for tc in tool_calls {
                    parts.push(json!({
                        "functionCall": { "name": tc.name, "args": tc.arguments }
                    }));
                }
                contents.push(json!({ "role": "model", "parts": parts }));
            },
            ChatMessage::Tool { name, content, .. } => {
                if content.starts_with(L6_FOLDED_PREFIX) {
                    cached_prefix_messages = contents.len() + 1;
                }
                contents.push(json!({
                    "role": "user",
                    "parts": [{
                        "functionResponse": {
                            "name": name,
                            "response": { "result": content }
                        }
                    }]
                }));
            },
        }
    }

    let decls: Vec<Value> = tools
        .iter()
        .map(|t| {
            json!({
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            })
        })
        .collect();

    json!({
        "model": params.model,
        "systemInstruction": { "parts": sys_parts },
        "contents": contents,
        "tools": [{ "functionDeclarations": decls }],
        "generationConfig": {
            "temperature": params.temperature,
            "maxOutputTokens": params.max_output_tokens,
        },
        "cacheMetadata": {
            "cached_prefix_message_count": cached_prefix_messages,
        }
    })
}
