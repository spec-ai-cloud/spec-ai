//! ATIF-v1.6 trajectory builder & `spec-ai-otel` instrumentation for `spec-ai-next`.

use crate::runtime::{StepControlFrame, TurnReport};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::path::Path;

pub const ATIF_SCHEMA_VERSION: &str = "ATIF-v1.6";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AtifTrajectory {
    pub schema_version: String,
    pub session_id: String,
    pub agent: Value,
    pub steps: Vec<Value>,
    pub final_metrics: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extra: Option<Map<String, Value>>,
}

impl AtifTrajectory {
    /// Convert a completed [`TurnReport`] into a standards-compliant ATIF-v1.6 JSON document
    /// embedding full `L0`..`L5` `tinymind` telemetry in `metrics.extra.tinymind`.
    pub fn from_turn_report(session_id: &str, prompt: &str, report: &TurnReport) -> Self {
        let now = Utc::now().to_rfc3339();
        let mut steps = Vec::with_capacity(report.steps.len() + 1);

        steps.push(json!({
            "step_id": 1,
            "timestamp": now,
            "source": "user",
            "message": prompt,
        }));

        for (i, frame) in report.steps.iter().enumerate() {
            let tool_calls: Vec<Value> = frame
                .tools_executed
                .iter()
                .map(|t| {
                    json!({
                        "tool_call_id": t.call_id,
                        "function_name": t.tool_name,
                        "arguments": t.arguments,
                    })
                })
                .collect();

            let obs_results: Vec<Value> = frame
                .tools_executed
                .iter()
                .map(|t| {
                    json!({
                        "source_call_id": t.call_id,
                        "content": t.output,
                    })
                })
                .collect();

            let applied_str = frame.l3.applied_regime.map_or("baseline", |r| r.as_str());

            let step_ctrl = json!({
                "mode": "advise",
                "predicted_arm": frame.l3.predicted_regime.as_str(),
                "applied_arm": applied_str,
                "uncertainty_u16": frame.l3.margin_uncertainty_u16,
                "temporal_uncertainty_u8": frame.l3.temporal_uncertainty_u8,
                "abstained": frame.l3.abstained,
                "effort": frame.l3.dispatch.effort.as_str(),
                "temperature": frame.l3.dispatch.temperature,
                "max_tokens": frame.l3.dispatch.max_output_tokens,
                "model": frame.l3.dispatch.model,
                "l2_feedback": frame.l2_feedback,
                "neocortex":frame.l3.cortex,
                "l2_stall_hazard": frame.l2_before.stall_hazard_01,
                "l2_trunc_hazard": frame.l2_before.trunc_hazard_01,
                "l4_verdicts": frame.l4_traces.iter().map(|v| &v.verdict).collect::<Vec<_>>(),
                "online_update_trigger": frame.online_update_trigger,
                "weight_delta_l2": frame.weight_delta_l2,
            });

            let mut step_obj = json!({
                "step_id": i + 2,
                "timestamp": Utc::now().to_rfc3339(),
                "source": "agent",
                "model_name": frame.response_model,
                "message": frame.assistant_content,
                "metrics": {
                    "prompt_tokens": frame.usage.prompt_tokens,
                    "completion_tokens": frame.usage.completion_tokens,
                    "cached_tokens": frame.usage.cached_tokens,
                    "cache_hit_pct": frame.usage.cache_hit_pct(),
                    "extra": {
                        "duration_ms": frame.duration_ms,
                        "finish_reason": frame.finish_reason,
                        "step_controller": step_ctrl,
                        "kv_cache": frame.kv_cache,
                    }
                }
            });

            if let Some(ref r) = frame.assistant_reasoning {
                step_obj["reasoning_content"] = Value::String(r.clone());
            }
            if !tool_calls.is_empty() {
                step_obj["tool_calls"] = Value::Array(tool_calls);
                step_obj["observation"] = json!({ "results": obs_results });
            }

            steps.push(step_obj);
        }

        let mut extra = Map::new();
        extra.insert("memory".into(), json!(&report.memory));
        extra.insert(
            "l0_perception".to_string(),
            serde_json::to_value(report.l0_intake).unwrap_or(Value::Null),
        );
        extra.insert(
            "l1_intake".to_string(),
            serde_json::to_value(report.l1_intake).unwrap_or(Value::Null),
        );
        extra.insert(
            "l5_episode".to_string(),
            serde_json::to_value(&report.l5_episode).unwrap_or(Value::Null),
        );
        extra.insert(
            "workers_spawned".to_string(),
            json!(report.worker_reports.len()),
        );

        Self {
            schema_version: ATIF_SCHEMA_VERSION.to_string(),
            session_id: session_id.to_string(),
            agent: json!({
                "name": "spec-ai-next",
                "version": env!("CARGO_PKG_VERSION"),
                "model_name": report.steps.first().map(|s| s.response_model.clone()),
            }),
            steps,
            final_metrics: json!({
                "total_prompt_tokens": report.total_usage.prompt_tokens,
                "total_completion_tokens": report.total_usage.completion_tokens,
                "total_cached_tokens": report.total_usage.cached_tokens,
                "cache_hit_pct": report.total_usage.cache_hit_pct(),
                "total_steps": report.steps.len(),
            }),
            extra: Some(extra),
        }
    }

    pub fn write_atomic(&self, path: &Path) -> anyhow::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let bytes = serde_json::to_vec_pretty(self)?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, bytes)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }
}

pub fn record_step_otel_metrics(frame: &StepControlFrame) {
    use spec_ai_otel::KeyValue;
    use spec_ai_otel::instrument::{record_counter, record_histogram};

    let applied = frame.l3.applied_regime.map_or("baseline", |r| r.as_str());
    record_counter(
        "tinymind.next.step_decision",
        1,
        &[
            KeyValue::new("predicted_arm", frame.l3.predicted_regime.as_str()),
            KeyValue::new("applied_arm", applied),
            KeyValue::new("abstained", frame.l3.abstained),
            KeyValue::new("model", frame.l3.dispatch.model.clone()),
        ],
    );
    record_histogram(
        "tinymind.next.margin_uncertainty_u16",
        f64::from(frame.l3.margin_uncertainty_u16),
        &[],
    );
    record_histogram(
        "tinymind.next.temporal_uncertainty_u8",
        f64::from(frame.l3.temporal_uncertainty_u8),
        &[],
    );

    if let Some(cortex) = frame.l3.cortex {
        if let Some(activity) = cortex.activity {
            record_histogram(
                "neocortex.tick.ms",
                activity.elapsed_us as f64 / 1000.0,
                &[],
            );
            record_histogram(
                "neocortex.decoder.failure",
                activity.failure_probability.into(),
                &[],
            );
            for (label, pop) in ["L4", "L2/3", "L5"].into_iter().zip(activity.layers) {
                record_histogram(
                    "neocortex.layer.hz",
                    pop.hz.into(),
                    &[KeyValue::new("layer", label)],
                );
            }
        }
        record_histogram(
            "tinymind.next.cortex.diagnosis_offset",
            f64::from(cortex.offset),
            &[],
        );
    }
    if let Some(feedback) = frame.l2_feedback {
        record_histogram(
            "tinymind.next.l2.surprise",
            f64::from(feedback.surprise),
            &[],
        );
        if let Some(delta) = feedback.parameter_delta {
            record_histogram("tinymind.next.l2.parameter_delta", f64::from(delta), &[]);
        }
    }

    let model_attr = [KeyValue::new("model", frame.l3.dispatch.model.clone())];
    if frame.usage.prompt_tokens > 0 {
        let cached = frame.usage.cached_tokens.min(frame.usage.prompt_tokens);
        let uncached = frame.usage.prompt_tokens - cached;
        record_counter(
            "tinymind.next.prompt_tokens",
            u64::from(frame.usage.prompt_tokens),
            &model_attr,
        );
        record_counter(
            "tinymind.next.cached_tokens",
            u64::from(cached),
            &model_attr,
        );
        record_counter(
            "tinymind.next.uncached_tokens",
            u64::from(uncached),
            &model_attr,
        );
        record_histogram(
            "tinymind.next.cache_hit_pct",
            f64::from(frame.usage.cache_hit_pct()),
            &model_attr,
        );
    }
    if frame.kv_cache.wire_prefix_tokens > 0 {
        record_histogram(
            "tinymind.next.wire_cache_hit_pct",
            f64::from(frame.kv_cache.wire_hit_pct),
            &model_attr,
        );
    }
    if frame.kv_cache.is_unforced_break()
        && let Some(ref reason) = frame.kv_cache.prefix_break_reason
    {
        record_counter(
            "tinymind.next.cache_prefix_breaks",
            1,
            &[
                KeyValue::new("model", frame.l3.dispatch.model.clone()),
                KeyValue::new("reason", reason.clone()),
            ],
        );
    }
}

pub(super) fn memory_recall(
    f: impl FnOnce() -> super::memory::MemoryTrace,
) -> super::memory::MemoryTrace {
    use spec_ai_otel::instrument::record_histogram;
    use tracing::field::Empty;
    let span = tracing::info_span!(
        "spec_ai.memory.recall",
        indexed_turns = Empty,
        history_enabled = Empty,
        eligible_records = Empty,
        reply_links = Empty,
        examined = Empty,
        hits = Empty,
        selected_turns = Empty,
        baseline_bytes = Empty,
        selected_bytes = Empty,
        over_budget = Empty,
        conflicts = Empty,
        recall_us = Empty
    );
    let trace = span.in_scope(f);
    span.record("indexed_turns", trace.indexed_turns)
        .record("history_enabled", trace.history_enabled)
        .record("eligible_records", trace.eligible_records)
        .record(
            "reply_links",
            trace
                .selected
                .iter()
                .filter(|s| s.route == super::memory::Route::ReplyLink)
                .count(),
        )
        .record("examined", trace.examined)
        .record("hits", trace.hits)
        .record("selected_turns", trace.selected.len())
        .record("baseline_bytes", trace.baseline_bytes)
        .record("selected_bytes", trace.selected_bytes)
        .record("over_budget", trace.over_budget)
        .record("conflicts", trace.conflicts)
        .record("recall_us", trace.recall_us);
    if !trace.history_enabled {
        return trace;
    }
    record_histogram("spec_ai.memory.recall_us", trace.recall_us as f64, &[]);
    record_histogram("spec_ai.memory.hits", trace.hits as f64, &[]);
    record_histogram(
        "spec_ai.memory.selected_turns",
        trace.selected.len() as f64,
        &[],
    );
    record_histogram(
        "spec_ai.memory.selected_bytes",
        trace.selected_bytes as f64,
        &[],
    );
    record_histogram(
        "spec_ai.memory.baseline_bytes",
        trace.baseline_bytes as f64,
        &[],
    );
    trace
}

pub(super) fn memory_write(
    trace: &mut super::memory::MemoryTrace,
    f: impl FnOnce() -> (bool, bool),
) {
    use spec_ai_otel::instrument::record_counter;
    let span = tracing::info_span!(
        "spec_ai.memory.write",
        written = tracing::field::Empty,
        evicted = tracing::field::Empty
    );
    (trace.written, trace.evicted) = span.in_scope(f);
    span.record("written", trace.written)
        .record("evicted", trace.evicted);
    if trace.written {
        record_counter("spec_ai.memory.turns_written", 1, &[]);
    }
    if trace.evicted {
        record_counter("spec_ai.memory.turns_evicted", 1, &[]);
    }
}
