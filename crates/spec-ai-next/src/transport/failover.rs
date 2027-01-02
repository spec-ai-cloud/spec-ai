//! Automatic HTTP 429 / quota-exhaustion failover transport.
//!
//! Wraps a primary OpenAI-compatible transport (e.g. Groq `gpt-oss-20b/120b`) and a secondary
//! OpenAI-compatible fallback transport (e.g. OpenAI `gpt-5`). On the first quota-exhaustion error
//! (`429`, `402`, `529`, or rate limit message), atomically latches to the fallback transport and
//! replays the exact same `messages` + `tools` trajectory with `params.model` rewritten to
//! `fallback_model`.

use super::{
    ChatMessage, GenerationParams, LlmCompletion, LlmTransport, StreamChunk, StreamHealthTrace,
    ToolSpec, TransportError,
};
use async_trait::async_trait;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Transparently switches from `primary` to `fallback` upon quota/rate-limit exhaustion.
pub struct QuotaFailoverTransport {
    primary: Arc<dyn LlmTransport>,
    fallback: Arc<dyn LlmTransport>,
    fallback_model: String,
    latched_to_fallback: AtomicBool,
    failover_count: AtomicU64,
}

impl QuotaFailoverTransport {
    pub fn new(
        primary: Arc<dyn LlmTransport>,
        fallback: Arc<dyn LlmTransport>,
        fallback_model: impl Into<String>,
    ) -> Self {
        Self {
            primary,
            fallback,
            fallback_model: fallback_model.into(),
            latched_to_fallback: AtomicBool::new(false),
            failover_count: AtomicU64::new(0),
        }
    }

    pub fn is_latched_to_fallback(&self) -> bool {
        self.latched_to_fallback.load(Ordering::Acquire)
    }

    pub fn failover_count(&self) -> u64 {
        self.failover_count.load(Ordering::Acquire)
    }

    fn fallback_params(&self, params: &GenerationParams) -> GenerationParams {
        let mut p = params.clone();
        p.model = self.fallback_model.clone();
        p
    }
}

#[async_trait]
impl LlmTransport for QuotaFailoverTransport {
    async fn complete(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        params: &GenerationParams,
        step_index: usize,
        delegation_depth: usize,
    ) -> std::result::Result<LlmCompletion, TransportError> {
        if self.is_latched_to_fallback() {
            let fb_params = self.fallback_params(params);
            return self
                .fallback
                .complete(messages, tools, &fb_params, step_index, delegation_depth)
                .await;
        }

        match self
            .primary
            .complete(messages, tools, params, step_index, delegation_depth)
            .await
        {
            Err(err) if err.is_quota_exhausted() => {
                self.latched_to_fallback.store(true, Ordering::Release);
                self.failover_count.fetch_add(1, Ordering::AcqRel);
                let fb_params = self.fallback_params(params);
                self.fallback
                    .complete(messages, tools, &fb_params, step_index, delegation_depth)
                    .await
            },
            other => other,
        }
    }

    async fn complete_streaming(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        params: &GenerationParams,
        step_index: usize,
        delegation_depth: usize,
        on_delta: Option<&mut (dyn for<'a> FnMut(&'a StreamChunk) + Send)>,
    ) -> std::result::Result<(LlmCompletion, StreamHealthTrace), TransportError> {
        if self.is_latched_to_fallback() {
            let fb_params = self.fallback_params(params);
            return self
                .fallback
                .complete_streaming(
                    messages,
                    tools,
                    &fb_params,
                    step_index,
                    delegation_depth,
                    on_delta,
                )
                .await;
        }

        // Cannot move `on_delta` across two fallback attempts, so when unlatched we pass it only
        // on the primary attempt and complete via non-streaming fallback if quota is exhausted.
        match self
            .primary
            .complete_streaming(
                messages,
                tools,
                params,
                step_index,
                delegation_depth,
                on_delta,
            )
            .await
        {
            Err(err) if err.is_quota_exhausted() => {
                self.latched_to_fallback.store(true, Ordering::Release);
                self.failover_count.fetch_add(1, Ordering::AcqRel);
                let fb_params = self.fallback_params(params);
                let comp = self
                    .fallback
                    .complete(messages, tools, &fb_params, step_index, delegation_depth)
                    .await?;
                Ok((comp, StreamHealthTrace::default()))
            },
            other => other,
        }
    }

    fn system_name(&self) -> &str {
        if self.is_latched_to_fallback() {
            self.fallback.system_name()
        } else {
            self.primary.system_name()
        }
    }
}
