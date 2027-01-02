//! Local DuckDB exporter for OpenTelemetry traces, logs, and metrics
//! (feature `duckdb`).
//!
//! Writes spans, log records, and metric snapshots into three tables
//! (`otel_spans`, `otel_logs`, `otel_metrics`) in a local DuckDB database.
//! Batches are enqueued onto a bounded background worker thread via `try_send`
//! so event-emitting threads are never blocked. The worker opens and closes
//! connections per batch with a short retry so multiple `spec-ai` processes
//! (or ad-hoc `duckdb` queries) can share the file without deadlocking.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use duckdb::{Connection, params};
use opentelemetry::logs::AnyValue;
use opentelemetry::trace::{SpanId, Status};
use opentelemetry_sdk::Resource;
use opentelemetry_sdk::error::{OTelSdkError, OTelSdkResult};
use opentelemetry_sdk::metrics::data::{AggregatedMetrics, MetricData, ResourceMetrics};
use opentelemetry_sdk::trace::SpanData;
use serde_json::{Map, Value as JsonValue, json};

use crate::{BoxFuture, LogExporter, LogRecord, MetricExporter, TraceExporter};

const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS otel_spans (
    trace_id VARCHAR NOT NULL,
    span_id VARCHAR NOT NULL,
    parent_span_id VARCHAR,
    name VARCHAR NOT NULL,
    kind VARCHAR NOT NULL,
    status VARCHAR NOT NULL,
    status_message VARCHAR,
    start_time_unix_ns BIGINT NOT NULL,
    end_time_unix_ns BIGINT NOT NULL,
    duration_ns BIGINT NOT NULL,
    service_name VARCHAR,
    scope_name VARCHAR NOT NULL,
    attributes_json VARCHAR NOT NULL,
    resource_json VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS otel_logs (
    timestamp_unix_ns BIGINT,
    observed_timestamp_unix_ns BIGINT,
    trace_id VARCHAR,
    span_id VARCHAR,
    severity_number INTEGER,
    severity_text VARCHAR,
    body VARCHAR,
    service_name VARCHAR,
    scope_name VARCHAR NOT NULL,
    attributes_json VARCHAR NOT NULL,
    resource_json VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS otel_metrics (
    recorded_at_unix_ns BIGINT NOT NULL,
    scope_name VARCHAR NOT NULL,
    metric_name VARCHAR NOT NULL,
    description VARCHAR NOT NULL,
    unit VARCHAR NOT NULL,
    data_json VARCHAR NOT NULL,
    service_name VARCHAR,
    resource_json VARCHAR NOT NULL
);
"#;

const OPEN_RETRY_DELAYS_MS: [u64; 3] = [10, 25, 50];
const QUEUE_CAPACITY: usize = 256;
const FLUSH_TIMEOUT: Duration = Duration::from_secs(5);

struct SpanRow {
    trace_id: String,
    span_id: String,
    parent_span_id: Option<String>,
    name: String,
    kind: String,
    status: &'static str,
    status_message: Option<String>,
    start_ns: i64,
    end_ns: i64,
    duration_ns: i64,
    service_name: Option<String>,
    scope_name: String,
    attrs_json: String,
    resource_json: String,
}

struct LogRow {
    ts_ns: Option<i64>,
    observed_ns: Option<i64>,
    trace_id: Option<String>,
    span_id: Option<String>,
    severity_number: Option<i32>,
    severity_text: Option<String>,
    body: Option<String>,
    service_name: Option<String>,
    scope_name: String,
    attrs_json: String,
    resource_json: String,
}

struct MetricRow {
    recorded_at_ns: i64,
    scope_name: String,
    metric_name: String,
    description: String,
    unit: String,
    data_json: String,
    service_name: Option<String>,
    resource_json: String,
}

enum WriteJob {
    Spans(Vec<SpanRow>),
    Logs(Vec<LogRow>),
    Metrics(Vec<MetricRow>),
    Flush(SyncSender<OTelSdkResult>),
}

/// One local DuckDB exporter for all three OpenTelemetry signals.
///
/// Register clones of the same value with
/// [`ToolkitBuilder::with_trace_exporter`](crate::ToolkitBuilder::with_trace_exporter),
/// `with_log_exporter`, and `with_metric_exporter`.
#[derive(Debug, Clone)]
pub struct DuckDbExporter {
    inner: Arc<Inner>,
}

#[derive(Debug)]
struct Inner {
    path: PathBuf,
    sender: SyncSender<WriteJob>,
    resource: RwLock<Option<Resource>>,
    written: Arc<AtomicU64>,
    dropped: Arc<AtomicU64>,
}

impl DuckDbExporter {
    /// Opens (creating parent directories and schema if needed) a DuckDB file
    /// for local OpenTelemetry export.
    ///
    /// Retries on momentary file-lock contention using the same backoff
    /// schedule as batch writes.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, duckdb::Error> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = std::fs::create_dir_all(parent);
        }
        open_with_retry(&path, |conn| conn.execute_batch(SCHEMA_SQL))?;

        let written = Arc::new(AtomicU64::new(0));
        let dropped = Arc::new(AtomicU64::new(0));
        let (sender, receiver) = mpsc::sync_channel::<WriteJob>(QUEUE_CAPACITY);

        let worker_path = path.clone();
        let worker_written = Arc::clone(&written);
        let worker_dropped = Arc::clone(&dropped);
        thread::Builder::new()
            .name("spec-ai-otel-duckdb".to_string())
            .spawn(move || {
                run_worker(&worker_path, receiver, &worker_written, &worker_dropped);
            })
            .expect("spawn DuckDB telemetry writer thread");

        Ok(Self {
            inner: Arc::new(Inner {
                path,
                sender,
                resource: RwLock::new(None),
                written,
                dropped,
            }),
        })
    }

    /// Path to the backing DuckDB database file.
    pub fn path(&self) -> &Path {
        &self.inner.path
    }

    /// Number of rows written across traces, logs, and metrics.
    pub fn written(&self) -> u64 {
        self.inner.written.load(Ordering::Relaxed)
    }

    /// Number of rows dropped because the queue was full or DuckDB was locked.
    pub fn dropped(&self) -> u64 {
        self.inner.dropped.load(Ordering::Relaxed)
    }

    fn store_resource(&self, resource: &Resource) {
        let mut slot = self
            .inner
            .resource
            .write()
            .unwrap_or_else(|p| p.into_inner());
        *slot = Some(resource.clone());
    }

    fn resource_snapshot(&self) -> (Option<String>, String) {
        let slot = self
            .inner
            .resource
            .read()
            .unwrap_or_else(|p| p.into_inner());
        match slot.as_ref() {
            Some(resource) => resource_to_service_and_json(resource),
            None => (None, "{}".to_string()),
        }
    }

    fn enqueue(&self, job: WriteJob, row_count: u64) -> OTelSdkResult {
        if row_count == 0 {
            return Ok(());
        }
        match self.inner.sender.try_send(job) {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(_)) => {
                self.inner.dropped.fetch_add(row_count, Ordering::Relaxed);
                Err(OTelSdkError::InternalFailure(
                    "DuckDB telemetry queue full; batch dropped".to_string(),
                ))
            },
            Err(TrySendError::Disconnected(_)) => {
                self.inner.dropped.fetch_add(row_count, Ordering::Relaxed);
                Err(OTelSdkError::AlreadyShutdown)
            },
        }
    }

    fn flush_worker(&self) -> OTelSdkResult {
        let deadline = Instant::now() + FLUSH_TIMEOUT;
        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        let mut job = WriteJob::Flush(ack_tx);
        loop {
            match self.inner.sender.try_send(job) {
                Ok(()) => break,
                Err(TrySendError::Full(returned)) => {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        return Err(OTelSdkError::Timeout(FLUSH_TIMEOUT));
                    }
                    job = returned;
                    thread::sleep(remaining.min(Duration::from_millis(5)));
                },
                Err(TrySendError::Disconnected(_)) => {
                    return Err(OTelSdkError::AlreadyShutdown);
                },
            }
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(OTelSdkError::Timeout(FLUSH_TIMEOUT));
        }
        ack_rx
            .recv_timeout(remaining)
            .map_err(|_| OTelSdkError::Timeout(FLUSH_TIMEOUT))?
    }
}

impl TraceExporter for DuckDbExporter {
    fn export(&self, batch: Vec<SpanData>) -> BoxFuture<'_, OTelSdkResult> {
        let (service_name, resource_json) = self.resource_snapshot();
        let rows: Vec<SpanRow> = batch
            .into_iter()
            .map(|span| {
                let start_ns = system_time_to_unix_ns(span.start_time);
                let end_ns = system_time_to_unix_ns(span.end_time);
                let (status, status_message) = match &span.status {
                    Status::Unset => ("unset", None),
                    Status::Ok => ("ok", None),
                    Status::Error { description } => ("error", Some(description.to_string())),
                };
                SpanRow {
                    trace_id: span.span_context.trace_id().to_string(),
                    span_id: span.span_context.span_id().to_string(),
                    parent_span_id: (span.parent_span_id != SpanId::INVALID)
                        .then(|| span.parent_span_id.to_string()),
                    name: span.name.into_owned(),
                    kind: format!("{:?}", span.span_kind),
                    status,
                    status_message,
                    start_ns,
                    end_ns,
                    duration_ns: end_ns.saturating_sub(start_ns),
                    service_name: service_name.clone(),
                    scope_name: span.instrumentation_scope.name().to_string(),
                    attrs_json: key_values_to_json(&span.attributes),
                    resource_json: resource_json.clone(),
                }
            })
            .collect();
        let count = rows.len() as u64;
        Box::pin(std::future::ready(
            self.enqueue(WriteJob::Spans(rows), count),
        ))
    }

    fn force_flush(&self) -> OTelSdkResult {
        self.flush_worker()
    }

    fn shutdown(&self) -> OTelSdkResult {
        self.flush_worker()
    }

    fn set_resource(&self, resource: &Resource) {
        self.store_resource(resource);
    }
}

impl LogExporter for DuckDbExporter {
    fn export(&self, batch: Vec<LogRecord>) -> BoxFuture<'_, OTelSdkResult> {
        let (service_name, resource_json) = self.resource_snapshot();
        let rows: Vec<LogRow> = batch
            .iter()
            .map(|entry| {
                let record = &entry.record;
                let (trace_id, span_id) = match record.trace_context() {
                    Some(ctx) => (
                        Some(ctx.trace_id.to_string()),
                        Some(ctx.span_id.to_string()),
                    ),
                    None => (None, None),
                };
                LogRow {
                    ts_ns: record.timestamp().map(system_time_to_unix_ns),
                    observed_ns: record.observed_timestamp().map(system_time_to_unix_ns),
                    trace_id,
                    span_id,
                    severity_number: record.severity_number().map(|s| s as i32),
                    severity_text: record.severity_text().map(ToString::to_string),
                    body: record.body().map(any_value_to_string),
                    service_name: service_name.clone(),
                    scope_name: entry.scope.name().to_string(),
                    attrs_json: log_attributes_to_json(record),
                    resource_json: resource_json.clone(),
                }
            })
            .collect();
        let count = rows.len() as u64;
        Box::pin(std::future::ready(
            self.enqueue(WriteJob::Logs(rows), count),
        ))
    }

    fn force_flush(&self) -> OTelSdkResult {
        self.flush_worker()
    }

    fn shutdown(&self) -> OTelSdkResult {
        self.flush_worker()
    }

    fn set_resource(&self, resource: &Resource) {
        self.store_resource(resource);
    }
}

impl MetricExporter for DuckDbExporter {
    fn export<'a>(&'a self, metrics: &'a ResourceMetrics) -> BoxFuture<'a, OTelSdkResult> {
        let (service_name, resource_json) = resource_to_service_and_json(metrics.resource());
        let recorded_at_ns = system_time_to_unix_ns(SystemTime::now());
        let mut rows = Vec::new();
        for scope_metrics in metrics.scope_metrics() {
            let scope_name = scope_metrics.scope().name().to_string();
            for metric in scope_metrics.metrics() {
                rows.push(MetricRow {
                    recorded_at_ns,
                    scope_name: scope_name.clone(),
                    metric_name: metric.name().to_string(),
                    description: metric.description().to_string(),
                    unit: metric.unit().to_string(),
                    data_json: metric_data_to_json(metric.data()),
                    service_name: service_name.clone(),
                    resource_json: resource_json.clone(),
                });
            }
        }
        let count = rows.len() as u64;
        Box::pin(std::future::ready(
            self.enqueue(WriteJob::Metrics(rows), count),
        ))
    }

    fn force_flush(&self) -> OTelSdkResult {
        self.flush_worker()
    }

    fn shutdown(&self) -> OTelSdkResult {
        self.flush_worker()
    }
}

fn open_with_retry<F>(path: &Path, mut write_fn: F) -> Result<(), duckdb::Error>
where
    F: FnMut(&mut Connection) -> Result<(), duckdb::Error>,
{
    let mut last_err = None;
    for (attempt, delay_ms) in std::iter::once(0u64)
        .chain(OPEN_RETRY_DELAYS_MS)
        .enumerate()
    {
        if attempt > 0 {
            thread::sleep(Duration::from_millis(delay_ms));
        }
        match Connection::open(path) {
            Ok(mut conn) => match write_fn(&mut conn) {
                Ok(()) => return Ok(()),
                Err(err) => last_err = Some(err),
            },
            Err(err) => last_err = Some(err),
        }
    }
    Err(last_err.expect("at least one attempt ran"))
}

fn run_worker(
    path: &Path,
    receiver: mpsc::Receiver<WriteJob>,
    written: &AtomicU64,
    dropped: &AtomicU64,
) {
    let mut pending_err: Option<String> = None;
    while let Ok(job) = receiver.recv() {
        match job {
            WriteJob::Spans(rows) => {
                let count = rows.len() as u64;
                if let Err(err) = write_spans(path, &rows) {
                    dropped.fetch_add(count, Ordering::Relaxed);
                    pending_err = Some(err.to_string());
                } else {
                    written.fetch_add(count, Ordering::Relaxed);
                }
            },
            WriteJob::Logs(rows) => {
                let count = rows.len() as u64;
                if let Err(err) = write_logs(path, &rows) {
                    dropped.fetch_add(count, Ordering::Relaxed);
                    pending_err = Some(err.to_string());
                } else {
                    written.fetch_add(count, Ordering::Relaxed);
                }
            },
            WriteJob::Metrics(rows) => {
                let count = rows.len() as u64;
                if let Err(err) = write_metrics(path, &rows) {
                    dropped.fetch_add(count, Ordering::Relaxed);
                    pending_err = Some(err.to_string());
                } else {
                    written.fetch_add(count, Ordering::Relaxed);
                }
            },
            WriteJob::Flush(ack) => {
                let result = match pending_err.take() {
                    Some(msg) => Err(OTelSdkError::InternalFailure(msg)),
                    None => Ok(()),
                };
                let _ = ack.send(result);
            },
        }
    }
}

fn write_spans(path: &Path, rows: &[SpanRow]) -> Result<(), duckdb::Error> {
    open_with_retry(path, |conn| {
        let tx = conn.transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO otel_spans (
                    trace_id, span_id, parent_span_id, name, kind, status, status_message,
                    start_time_unix_ns, end_time_unix_ns, duration_ns,
                    service_name, scope_name, attributes_json, resource_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            )?;
            for row in rows {
                stmt.execute(params![
                    row.trace_id.as_str(),
                    row.span_id.as_str(),
                    row.parent_span_id.as_deref(),
                    row.name.as_str(),
                    row.kind.as_str(),
                    row.status,
                    row.status_message.as_deref(),
                    row.start_ns,
                    row.end_ns,
                    row.duration_ns,
                    row.service_name.as_deref(),
                    row.scope_name.as_str(),
                    row.attrs_json.as_str(),
                    row.resource_json.as_str(),
                ])?;
            }
        }
        tx.commit()
    })
}

fn write_logs(path: &Path, rows: &[LogRow]) -> Result<(), duckdb::Error> {
    open_with_retry(path, |conn| {
        let tx = conn.transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO otel_logs (
                    timestamp_unix_ns, observed_timestamp_unix_ns,
                    trace_id, span_id, severity_number, severity_text, body,
                    service_name, scope_name, attributes_json, resource_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            )?;
            for row in rows {
                stmt.execute(params![
                    row.ts_ns,
                    row.observed_ns,
                    row.trace_id.as_deref(),
                    row.span_id.as_deref(),
                    row.severity_number,
                    row.severity_text.as_deref(),
                    row.body.as_deref(),
                    row.service_name.as_deref(),
                    row.scope_name.as_str(),
                    row.attrs_json.as_str(),
                    row.resource_json.as_str(),
                ])?;
            }
        }
        tx.commit()
    })
}

fn write_metrics(path: &Path, rows: &[MetricRow]) -> Result<(), duckdb::Error> {
    open_with_retry(path, |conn| {
        let tx = conn.transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO otel_metrics (
                    recorded_at_unix_ns, scope_name, metric_name, description, unit,
                    data_json, service_name, resource_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            )?;
            for row in rows {
                stmt.execute(params![
                    row.recorded_at_ns,
                    row.scope_name.as_str(),
                    row.metric_name.as_str(),
                    row.description.as_str(),
                    row.unit.as_str(),
                    row.data_json.as_str(),
                    row.service_name.as_deref(),
                    row.resource_json.as_str(),
                ])?;
            }
        }
        tx.commit()
    })
}

fn system_time_to_unix_ns(time: SystemTime) -> i64 {
    time.duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos().min(i64::MAX as u128) as i64)
        .unwrap_or(0)
}

fn resource_to_service_and_json(resource: &Resource) -> (Option<String>, String) {
    let mut service_name = None;
    let mut map = Map::new();
    for (k, v) in resource.iter() {
        let key = k.as_str().to_string();
        let val = v.as_str().to_string();
        if key == "service.name" {
            service_name = Some(val.clone());
        }
        map.insert(key, JsonValue::String(val));
    }
    (service_name, JsonValue::Object(map).to_string())
}

fn key_values_to_map<'a, I>(attrs: I) -> Map<String, JsonValue>
where
    I: IntoIterator<Item = &'a opentelemetry::KeyValue>,
{
    let mut map = Map::new();
    for kv in attrs {
        map.insert(
            kv.key.as_str().to_string(),
            JsonValue::String(kv.value.as_str().into_owned()),
        );
    }
    map
}

fn key_values_to_json(attrs: &[opentelemetry::KeyValue]) -> String {
    JsonValue::Object(key_values_to_map(attrs)).to_string()
}

fn number_to_json_f64(value: f64) -> JsonValue {
    serde_json::Number::from_f64(value)
        .map(JsonValue::Number)
        .unwrap_or(JsonValue::Null)
}

fn metric_data_to_json(data: &AggregatedMetrics) -> String {
    let debug_repr = format!("{data:?}");
    let (kind, points): (&str, Vec<JsonValue>) = match data {
        AggregatedMetrics::U64(inner) => match inner {
            MetricData::Gauge(g) => (
                "gauge",
                g.data_points()
                    .map(|pt| {
                        json!({
                            "attributes": key_values_to_map(pt.attributes()),
                            "value": pt.value(),
                        })
                    })
                    .collect(),
            ),
            MetricData::Sum(s) => (
                "sum",
                s.data_points()
                    .map(|pt| {
                        json!({
                            "attributes": key_values_to_map(pt.attributes()),
                            "value": pt.value(),
                        })
                    })
                    .collect(),
            ),
            MetricData::Histogram(h) => (
                "histogram",
                h.data_points()
                    .map(|pt| {
                        json!({
                            "attributes": key_values_to_map(pt.attributes()),
                            "count": pt.count(),
                            "sum": pt.sum(),
                            "min": pt.min(),
                            "max": pt.max(),
                        })
                    })
                    .collect(),
            ),
            MetricData::ExponentialHistogram(eh) => (
                "exponential_histogram",
                eh.data_points()
                    .map(|pt| {
                        json!({
                            "attributes": key_values_to_map(pt.attributes()),
                            "count": pt.count(),
                            "sum": pt.sum(),
                        })
                    })
                    .collect(),
            ),
        },
        AggregatedMetrics::I64(inner) => match inner {
            MetricData::Gauge(g) => (
                "gauge",
                g.data_points()
                    .map(|pt| {
                        json!({
                            "attributes": key_values_to_map(pt.attributes()),
                            "value": pt.value(),
                        })
                    })
                    .collect(),
            ),
            MetricData::Sum(s) => (
                "sum",
                s.data_points()
                    .map(|pt| {
                        json!({
                            "attributes": key_values_to_map(pt.attributes()),
                            "value": pt.value(),
                        })
                    })
                    .collect(),
            ),
            MetricData::Histogram(h) => (
                "histogram",
                h.data_points()
                    .map(|pt| {
                        json!({
                            "attributes": key_values_to_map(pt.attributes()),
                            "count": pt.count(),
                            "sum": pt.sum(),
                            "min": pt.min(),
                            "max": pt.max(),
                        })
                    })
                    .collect(),
            ),
            MetricData::ExponentialHistogram(eh) => (
                "exponential_histogram",
                eh.data_points()
                    .map(|pt| {
                        json!({
                            "attributes": key_values_to_map(pt.attributes()),
                            "count": pt.count(),
                            "sum": pt.sum(),
                        })
                    })
                    .collect(),
            ),
        },
        AggregatedMetrics::F64(inner) => match inner {
            MetricData::Gauge(g) => (
                "gauge",
                g.data_points()
                    .map(|pt| {
                        json!({
                            "attributes": key_values_to_map(pt.attributes()),
                            "value": number_to_json_f64(pt.value()),
                        })
                    })
                    .collect(),
            ),
            MetricData::Sum(s) => (
                "sum",
                s.data_points()
                    .map(|pt| {
                        json!({
                            "attributes": key_values_to_map(pt.attributes()),
                            "value": number_to_json_f64(pt.value()),
                        })
                    })
                    .collect(),
            ),
            MetricData::Histogram(h) => (
                "histogram",
                h.data_points()
                    .map(|pt| {
                        json!({
                            "attributes": key_values_to_map(pt.attributes()),
                            "count": pt.count(),
                            "sum": number_to_json_f64(pt.sum()),
                            "min": pt.min().map(number_to_json_f64).unwrap_or(JsonValue::Null),
                            "max": pt.max().map(number_to_json_f64).unwrap_or(JsonValue::Null),
                        })
                    })
                    .collect(),
            ),
            MetricData::ExponentialHistogram(eh) => (
                "exponential_histogram",
                eh.data_points()
                    .map(|pt| {
                        json!({
                            "attributes": key_values_to_map(pt.attributes()),
                            "count": pt.count(),
                            "sum": number_to_json_f64(pt.sum()),
                        })
                    })
                    .collect(),
            ),
        },
    };
    json!({
        "kind": kind,
        "data_points": points,
        "data": debug_repr,
    })
    .to_string()
}

fn log_attributes_to_json(record: &opentelemetry_sdk::logs::SdkLogRecord) -> String {
    let mut map = Map::new();
    for (key, value) in record.attributes_iter() {
        map.insert(
            key.as_str().to_string(),
            JsonValue::String(any_value_to_string(value)),
        );
    }
    JsonValue::Object(map).to_string()
}

fn any_value_to_string(value: &AnyValue) -> String {
    match value {
        AnyValue::Int(v) => v.to_string(),
        AnyValue::Double(v) => v.to_string(),
        AnyValue::String(v) => v.as_str().to_string(),
        AnyValue::Boolean(v) => v.to_string(),
        AnyValue::Bytes(v) => format!("{v:?}"),
        AnyValue::ListAny(v) => format!("{v:?}"),
        AnyValue::Map(v) => format!("{v:?}"),
        other => format!("{other:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ToolkitBuilder, ToolkitConfig};
    use opentelemetry::trace::Tracer;
    use tracing_subscriber::layer::SubscriberExt;

    #[test]
    fn test_duckdb_exporter_writes_spans_and_metrics() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("otel.duckdb");
        let exporter = DuckDbExporter::open(&db_path).unwrap();

        let toolkit = ToolkitBuilder::new(ToolkitConfig::new("duckdb-test"))
            .with_trace_exporter(Arc::new(exporter.clone()))
            .with_log_exporter(Arc::new(exporter.clone()))
            .with_metric_exporter(Arc::new(exporter.clone()))
            .build()
            .unwrap();

        let subscriber = tracing_subscriber::Registry::default()
            .with(toolkit.tracing_layer::<tracing_subscriber::Registry>())
            .with(toolkit.log_bridge_layer::<tracing_subscriber::Registry>());
        tracing::subscriber::with_default(subscriber, || {
            toolkit.tracer("test-scope").in_span("duckdb.span", |_cx| {
                tracing::info!("hello duckdb log");
            });
        });

        let counter = toolkit.meter("test-meter").u64_counter("requests").build();
        counter.add(3, &[]);

        toolkit.force_flush().unwrap();
        toolkit.shutdown().unwrap();

        let conn = Connection::open(&db_path).unwrap();
        let span_count: i64 = conn
            .query_row(
                "SELECT count(*) FROM otel_spans WHERE name = 'duckdb.span' AND service_name = 'duckdb-test'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(span_count, 1);

        let log_count: i64 = conn
            .query_row(
                "SELECT count(*) FROM otel_logs WHERE body LIKE '%hello duckdb log%'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(log_count, 1);

        let metric_data_json: String = conn
            .query_row(
                "SELECT data_json FROM otel_metrics WHERE metric_name = 'requests' ORDER BY recorded_at_unix_ns DESC LIMIT 1",
                [],
                |row| row.get(0),
            )
            .unwrap();
        let parsed_metric: JsonValue = serde_json::from_str(&metric_data_json).unwrap();
        assert_eq!(parsed_metric["kind"], "sum");
        assert_eq!(parsed_metric["data_points"][0]["value"], 3);
        assert!(exporter.written() >= 3);
        assert_eq!(exporter.dropped(), 0);
    }
}
