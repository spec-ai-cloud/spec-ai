use std::collections::{BTreeMap, BTreeSet};

use chrono::{DateTime, Local};
use serde_json::Value;
use topcoat::{
    Result,
    context::Cx,
    view::{Unescaped, View, component, view},
};

use crate::{
    behavior::{BehaviorCapture, compare},
    dataflow::{
        GraphSummary, render_dataflow_svg, render_settling_sequence_svg,
        render_state_transition_svg, trace_to_dataflow_graph,
    },
    model::{Metric, Span, Trace, ViewerSnapshot},
    theme::Theme,
};

mod memory;
use memory::MemoryView;

const STYLES: &str = r#"
:root{color-scheme:dark;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg-primary);color:var(--fg-primary);font:14px/1.4 system-ui,sans-serif}
.app{min-height:100vh;display:grid;grid-template-rows:auto auto 1fr;gap:12px;padding:16px}
header{display:flex;align-items:center;justify-content:space-between;gap:12px}
h1{margin:0;font-size:18px}
.toolbar{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
button,input[type=number],select{background:var(--bg-secondary);color:var(--fg-primary);border:1px solid var(--border);padding:6px 10px;border-radius:8px}
button,select{cursor:pointer}
button:disabled{opacity:.45;cursor:not-allowed}
button.active{background:var(--purple);color:var(--bg-primary);border-color:var(--purple)}
.grid{display:grid;grid-template-columns:210px minmax(0,1fr);gap:12px;min-height:0}
.panel{background:var(--bg-secondary);border:1px solid var(--border);border-radius:12px;padding:12px;overflow:auto}
.trace{display:block;width:100%;text-align:left;margin:6px 0;padding:8px;border-radius:8px;border:1px solid var(--border);background:var(--bg-tertiary);color:var(--fg-primary)}
.trace.selected{border-color:var(--purple);background:var(--selection)}
.span-row{display:grid;grid-template-columns:minmax(0,40%) 1fr 68px;align-items:center;gap:8px;width:100%;margin:4px 0;padding:3px 6px;border-radius:6px;border:1px solid transparent;background:transparent;color:inherit;font:inherit;text-align:left;cursor:pointer}
.span-row.selected{border-color:var(--purple);background:var(--bg-tertiary)}
#dashboard{container-type:inline-size;grid-template-columns:minmax(0,1fr)}
.trace-cards{display:grid;grid-template-columns:minmax(0,1fr);gap:12px;align-items:start}
.trace-card{min-width:0;background:var(--bg-secondary);border:1px solid var(--border);border-radius:12px;padding:12px;overflow-wrap:anywhere}
.trace-card h2{margin:0 0 12px;font-size:14px}
.trace-content{min-width:0;container-type:inline-size}
@container (min-width:722px){
  .trace-cards{grid-template-columns:repeat(2,minmax(0,1fr))}
}
@container (722px <= width < 1100px){
  .trace-card:has(#neural){grid-row:span 3}
}
.trace-list{align-self:start;max-height:85vh}
@container (max-width:1100px){
  .grid{grid-template-columns:minmax(0,1fr)}
  .trace-list{display:flex;align-items:center;gap:8px;overflow-x:auto;padding:8px 12px}
  .trace-list .trace{flex:0 0 180px;margin:0}
  .trace-list p{margin:0}
}
.summary-badges{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0 12px}
.badge-ff{border-color:var(--green);color:var(--green)}
.badge-rec{border-color:var(--magenta);color:var(--magenta)}
.badge-bnd{border-color:var(--cyan);color:var(--cyan)}
.svg-frame{margin:8px 0;overflow-x:auto}
.span-pills{display:flex;gap:6px;flex-wrap:wrap;margin:8px 0}
.span-pill{font-family:ui-monospace,monospace;font-size:11px;padding:3px 8px;border-radius:999px;border:1px solid var(--border);background:var(--bg-tertiary);color:var(--fg-primary)}
.span-pill.active{background:var(--purple);color:var(--bg-primary);border-color:var(--purple)}
.inspector{background:var(--bg-tertiary);border:1px solid var(--border);border-radius:8px;padding:8px 10px;margin:8px 0;font-size:12px}
.bar-wrap{display:block;height:10px;background:var(--bg-tertiary);border-radius:6px;overflow:hidden}
.bar{display:block;height:100%;background:var(--purple)}
.metrics{display:grid;gap:8px}
.metric{display:grid;grid-template-columns:minmax(140px,1fr) minmax(100px,1fr) minmax(140px,auto);align-items:center;gap:8px;overflow-wrap:anywhere}
.logs{font-family:ui-monospace,monospace;font-size:12px}
.log{padding:4px 0;border-bottom:1px solid var(--border)}
.stat{display:flex;gap:16px;flex-wrap:wrap;margin-top:8px;color:var(--fg-secondary)}
.badge{padding:2px 6px;border-radius:6px;background:var(--bg-tertiary);border:1px solid var(--border);font-size:11px}
table{width:100%;border-collapse:collapse;font-size:12px;margin-top:8px}
th,td{text-align:left;padding:4px 6px;border-bottom:1px solid var(--border)}
pre{background:var(--bg-tertiary);padding:8px;border-radius:8px;overflow:auto;font-size:12px}
.muted{color:var(--fg-muted)}
.small{font-size:12px}
.ok{color:var(--green)}
.warn{color:var(--yellow)}
.err{color:var(--red)}
@media(max-width:800px){header{align-items:flex-start;flex-direction:column}.metric{grid-template-columns:1fr}.span-row{grid-template-columns:100px 1fr 60px}}

"#;

const CLIENT_SCRIPT: &str = r#"
(() => {
  const root = document.getElementById('dashboard');
  const inspector = neuralInspector();
  inspector();
  function replaceDashboard(html) {
    const active = document.activeElement;
    let restore = null;
    if (active && root.contains(active)) {
      if (active.hasAttribute('data-post')) {
        restore = {
          kind: 'post',
          waterfall: active.classList.contains('span-row'),
          url: active.getAttribute('data-post'),
          body: active.getAttribute('data-body') || '',
        };
      } else if (active.hasAttribute('data-theme-select')) {
        restore = { kind: 'theme' };
      }
    }
    const list = root.querySelector('.trace-list');
    const offset = [list?.scrollLeft, list?.scrollTop];
    root.innerHTML = html;
    const updated = root.querySelector('.trace-list');
    if (list && updated) {
      updated.scrollTo(...offset);
    }
    inspector(active?.id);
    if (restore) {
      let target = null;
      if (restore.kind === 'theme') {
        target = root.querySelector('select[data-theme-select]');
      } else {
        for (const el of root.querySelectorAll('[data-post]')) {
          if (el.classList.contains('span-row') === restore.waterfall && el.getAttribute('data-post') === restore.url && (el.getAttribute('data-body') || '') === restore.body) {
            target = el;
            break;
          }
        }
      }
      if (target && typeof target.focus === 'function') {
        target.focus({ preventScroll: true });
      }
    }
  }
  let es;
  function connect() {
    es = new EventSource('/stream');
    es.addEventListener('dashboard', (ev) => {
      const focused = document.activeElement;
      // Only dashboard controls get replaced here. Chat has its own DOM and stream.
      if (root.contains(focused) && focused.matches('input:not(#neural-range), textarea, select')) return;
      replaceDashboard(ev.data);
    });
    es.onerror = () => {
      const badge = document.getElementById('relay-badge');
      if (badge) { badge.textContent = 'bridge disconnected'; badge.className = 'badge warn'; }
    };
  }
  connect();

  document.addEventListener('click', async (ev) => {
    const btn = ev.target.closest('[data-post]');
    if (!btn) return;
    ev.preventDefault();
    const url = btn.getAttribute('data-post');
    const body = btn.getAttribute('data-body') || '';
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      body,
    });
    if (res.ok) {
      const html = await res.text();
      if (html) replaceDashboard(html);
    }
  });

  document.addEventListener('change', async (ev) => {
    const themeSelect = ev.target.closest('select[data-theme-select]');
    if (themeSelect) {
      const res = await fetch('/action/theme', {
        method: 'POST',
        headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
        body: 'theme=' + encodeURIComponent(themeSelect.value),
      });
      if (res.ok) {
        const html = await res.text();
        if (html) replaceDashboard(html);
      }
      return;
    }

    const input = ev.target.closest('input[type=file][data-upload-kind]');
    if (!input || !input.files || !input.files[0]) return;
    const fd = new FormData();
    fd.append('kind', input.getAttribute('data-upload-kind'));
    fd.append('file', input.files[0]);
    const res = await fetch('/action/behavior/upload', { method: 'POST', body: fd });
    const html = await res.text();
    if (html) replaceDashboard(html);
  });
})();
"#;

pub fn page_shell<'a>(
    cx: &'a Cx,
    snapshot: &ViewerSnapshot,
    token: Option<String>,
) -> impl View + use<'a> {
    // The server generates the UUID. All user content arrives separately as JSON.
    let chat = token.map(|key| format!(
        r#"<style>{}</style><aside id="agent" data-key="{key}"></aside><script>{}</script>"#,
        include_str!("agent.css"),
        include_str!("agent.js")
    )).unwrap_or_default();
    let snap = snapshot.clone();
    view! {
        <!DOCTYPE html>
        <html lang="en">
            <head>
                <meta charset="utf-8" />
                <meta name="viewport" content="width=device-width, initial-scale=1.0" />
                <title>"spec-ai Monitor"</title>
                <style>(Unescaped::new_unchecked(STYLES))</style>
                <style>(Unescaped::new_unchecked(include_str!("neural.css")))</style>
                <style>(Unescaped::new_unchecked(include_str!("views/memory.css")))</style>
            </head>
            <body>
                <div id="dashboard" class="app">
                    dashboard_panel(snap: snap)
                </div>
                (Unescaped::new_unchecked(chat))
                <script>(Unescaped::new_unchecked(include_str!("neural.js")))</script>
                <script>(Unescaped::new_unchecked(CLIENT_SCRIPT))</script>
            </body>
        </html>
    }
}

#[component]
async fn dashboard_panel(cx: &Cx, snap: ViewerSnapshot) -> Result<impl View> {
    Ok(dashboard_view(cx, &snap))
}

pub fn dashboard_view<'a>(cx: &'a Cx, snap: &ViewerSnapshot) -> impl View + use<'a> {
    let active_theme = Theme::by_name(&snap.theme).unwrap_or_else(Theme::tokyo_night);
    let theme_css_vars = active_theme.to_css_vars();
    let theme_options: Vec<(&'static str, bool)> = Theme::all()
        .into_iter()
        .map(|t| (t.name, t.name == active_theme.name))
        .collect();

    let traces_count = format!("{} traces", snap.traces.len());
    let logs_count = format!("{} logs", snap.logs.len());
    let metrics_count = format!("{} metric series", snap.metrics.len());

    let relay_class = if snap.status.connected {
        "badge ok"
    } else {
        "badge warn"
    };
    let relay_label = if snap.status.connected {
        "relay connected"
    } else {
        "waiting for relay"
    };

    let hb_badge = snap
        .status
        .heartbeat
        .as_ref()
        .map(|h| format!("{} forwarded · {} dropped", h.forwarded, h.dropped));

    let running_class = if snap.running { "badge ok" } else { "badge" };
    let running_label = if snap.running { "streaming" } else { "paused" };
    let pause_btn_label = if snap.running { "Pause" } else { "Resume" };

    let mut filter_buttons = vec!["all".to_string()];
    filter_buttons.extend(snap.services.iter().cloned());

    let filtered_traces: Vec<Trace> = if snap.service_filter == "all" {
        snap.traces.clone()
    } else {
        snap.traces
            .iter()
            .filter(|t| t.spans.iter().any(|s| s.service == snap.service_filter))
            .cloned()
            .collect()
    };

    let cache_kpi_badge = compute_cache_kpi_badge(&filtered_traces);

    let active_trace: Option<Trace> = snap
        .selected_trace
        .as_deref()
        .and_then(|id| filtered_traces.iter().find(|t| t.id == id).cloned())
        .or_else(|| filtered_traces.first().cloned());

    let filtered_metrics: Vec<Metric> = snap
        .metrics
        .iter()
        .filter(|m| snap.service_filter == "all" || m.service == snap.service_filter)
        .cloned()
        .collect();

    let filtered_logs: Vec<_> = snap
        .logs
        .iter()
        .filter(|l| snap.service_filter == "all" || l.service == snap.service_filter)
        .take(25)
        .cloned()
        .collect();

    let baseline = snap.baseline.clone();
    let candidate = snap.candidate.clone();
    let selected_tick = snap.selected_tick;
    let behavior_error = snap.behavior_error.clone();

    let trace_heading = match &active_trace {
        Some(t) => format!("Trace view — {}", t.service),
        None => "Trace view".to_string(),
    };
    let selected_span_id = snap.selected_span_id.clone();

    let waterfall_rows = active_trace
        .as_ref()
        .map(|t| waterfall_items(t, selected_span_id.as_deref()))
        .unwrap_or_default();

    let memory_data = active_trace.as_ref().and_then(MemoryView::from_trace);
    let neural_data = active_trace.as_ref().and_then(|trace| {
        let root = trace
            .spans
            .iter()
            .find(|s| s.name == "agent.run" && s.scope == "monitor")?;
        let events = root.attributes.get("spec_ai.neural.events")?;
        Some((trace.id.clone(), root.outcome.clone(), events.to_string()))
    });
    let (graph_view_data, [dataflow, state, sequence]) = active_trace
        .as_ref()
        .map(|t| {
            let graph = trace_to_dataflow_graph(t);
            let summary = GraphSummary::from_graph(&graph);
            let sel = selected_span_id.as_deref();
            let dataflow_svg = render_dataflow_svg(&graph, sel, &active_theme);
            let state_svg = render_state_transition_svg(&graph, sel, &active_theme);
            let sequence_svg = render_settling_sequence_svg(&graph, sel, &active_theme);
            let pills: Vec<(String, String, bool)> = graph
                .sequence
                .iter()
                .map(|step| {
                    let is_sel = sel == Some(step.span_id.as_str());
                    let label = if step.iteration > 1 {
                        format!("{} #{}", step.node, step.iteration)
                    } else {
                        step.node.clone()
                    };
                    (step.span_id.clone(), label, is_sel)
                })
                .collect();
            let selected_info = sel
                .and_then(|sid| graph.sequence.iter().find(|s| s.span_id == sid))
                .map(|step| {
                    let status = if step.settled { "settled" } else { "in-loop" };
                    format!(
                        "Selected span: {} ({}) · flow={} · iter #{} ({}) · {:.2}ms",
                        step.node,
                        step.span_id,
                        step.flow.as_str(),
                        step.iteration,
                        status,
                        step.duration_ms
                    )
                });
            (
                Some((summary, pills, selected_info)),
                [Some(dataflow_svg), Some(state_svg), Some(sequence_svg)],
            )
        })
        .unwrap_or_default();

    let active_id = active_trace.as_ref().map(|t| t.id.clone());
    let agent_trace = active_trace;
    let active_service_filter = snap.service_filter.clone();

    view! {
        <style>(Unescaped::new_unchecked(theme_css_vars))</style>
        <header>
            <div>
                <h1>"spec-ai Monitor"</h1>
                <div class="stat">
                    <span class="badge">(traces_count)</span>
                    <span class="badge">(logs_count)</span>
                    <span class="badge">(metrics_count)</span>
                    <span id="relay-badge" class=(relay_class)>(relay_label)</span>
                    if let Some(hb) = hb_badge {
                        <span class="badge">(hb)</span>
                    }
                    if let Some((c_cls, c_lbl)) = cache_kpi_badge {
                        <span id="cache-hit-badge" class=(c_cls)>(c_lbl)</span>
                    }
                    <span class=(running_class)>(running_label)</span>
                </div>
            </div>
            <div class="toolbar">
                for svc in filter_buttons {
                    let cls = if active_service_filter == svc { "active" } else { "" };
                    let body = format!("service={}", url_encode(&svc));
                    <button class=(cls) data-post="/action/filter" data-body=(body)>(svc)</button>
                }
                <select data-theme-select="" aria-label="Theme">
                    for (name, is_sel) in theme_options {
                        <option value=(name) selected=(is_sel)>(name)</option>
                    }
                </select>
                <button data-post="/action/trace/load-sample">"Load sample trace"</button>
                <button data-post="/action/pause">(pause_btn_label)</button>
                <button data-post="/action/clear">"Clear"</button>
            </div>
        </header>

        behavior_view(
            base: baseline,
            candidate: candidate,
            selected_tick: selected_tick,
            error: behavior_error,
        )

        <div class="grid">
            <div class="panel trace-list">
                <strong>"Traces"</strong>
                if filtered_traces.is_empty() {
                    <p class="muted">"Waiting for live spans."</p>
                }
                for trace in filtered_traces {
                    let is_sel = active_id.as_deref() == Some(trace.id.as_str());
                    let cls = if is_sel { "trace selected" } else { "trace" };
                    let meta = format!("{} spans · {:.2}ms", trace.spans.len(), (trace.end - trace.start).max(0.0));
                    let body = format!("trace_id={}", url_encode(&trace.id));
                    <button class=(cls) data-post="/action/select-trace" data-body=(body)>
                        <div>(trace.service)</div>
                        <div class="muted small">(meta)</div>
                    </button>
                }
            </div>

            <div class="trace-content">
                if let Some(trace) = agent_trace {
                    agent_turn_view(trace: trace)
                }
                <strong>(trace_heading)</strong>

                if let Some((summary, pills, selected_info)) = graph_view_data {
                    let ff_badge = format!("Feedforward: {} nodes · {} edges", summary.feedforward_nodes, summary.feedforward_edges);
                    let rec_badge = format!("Recurrent: {} nodes · {} edges", summary.recurrent_nodes, summary.recurrent_edges);
                    let bnd_badge = format!("Boundary: {} nodes · {} edges", summary.boundary_nodes, summary.boundary_edges);
                    let tr_badge = format!("State transitions: {}", summary.transitions);

                    <div class="summary-badges">
                        <span class="badge badge-ff">(ff_badge)</span>
                        <span class="badge badge-rec">(rec_badge)</span>
                        <span class="badge badge-bnd">(bnd_badge)</span>
                        <span class="badge">(tr_badge)</span>
                    </div>

                    <div class="span-pills" aria-label="Synchronized span selector">
                        for (sid, label, is_sel) in pills {
                            let cls = if is_sel { "span-pill active" } else { "span-pill" };
                            let body = format!("span_id={}", url_encode(&sid));
                            <button class=(cls) data-post="/action/select-span" data-body=(body)>(label)</button>
                        }
                    </div>
                    if let Some(info) = selected_info {
                        <div class="inspector">(info)</div>
                    }
                } else {
                    <p class="small">"Send a message, open a saved turn with View trace or load the sample."</p>
                }
                <div class="trace-cards">
                    <section class="trace-card">
                        <h2>"Memory"</h2>
                        if let Some(data) = memory_data {
                            memory_panel(data: data)
                        } else {
                            <p class="small">(if active_id.is_some() { "No memory data for this trace." } else { "Waiting for memory data." })</p>
                        }
                    </section>
                    <section class="trace-card">
                        <h2>"Neural Inspector"</h2>
                        if let Some((trace, outcome, events)) = neural_data {
                            <section id="neural" aria-label="Neural Inspector" data-trace=(trace) data-outcome=(outcome) data-events=(events)></section>
                        } else {
                            <p class="small">(if active_id.is_some() { "No controller events for this trace." } else { "Waiting for controller events." })</p>
                        }
                    </section>
                    <section class="trace-card">
                        <h2>"Waterfall"</h2>
                        if waterfall_rows.is_empty() {
                            <p class="small">"Waiting for span timings."</p>
                        }
                        for row in waterfall_rows {
                            let row_cls = if row.selected { "span-row selected" } else { "span-row" };
                            let body = format!("span_id={}", url_encode(&row.span_id));
                            <button type="button" class=(row_cls) data-post="/action/select-span" data-body=(body)>
                                <span class="small" title=(row.title) style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">(row.name)</span>
                                <span class="bar-wrap">
                                    <span class="bar" style=(row.bar_style)></span>
                                </span>
                                <span class="small muted" style="text-align:right">(row.duration_label)</span>
                            </button>
                        }
                    </section>
                    for (title, svg, placeholder) in [
                        ("Dataflow", dataflow, "Waiting for span relationships."),
                        ("State Machine", state, "Waiting for state transitions."),
                        ("Settling Sequence", sequence, "Waiting for the execution sequence."),
                    ] {
                        <section class="trace-card">
                            <h2>(title)</h2>
                            if let Some(svg) = svg {
                                <div class="svg-frame">(Unescaped::new_unchecked(svg))</div>
                            } else {
                                <p class="small">(placeholder)</p>
                            }
                        </section>
                    }
                </div>

                <div style="margin-top:16px">
                    <strong>"Metrics"</strong>
                    <div class="metrics">
                        for m in filtered_metrics {
                            let title = serde_json::to_string(&m.attributes).unwrap_or_default();
                            let sub = format!("{} · {}", m.service, m.kind);
                            let val_label = format_metric_value(&m);
                            <div class="metric" title=(title)>
                                <div class="small">(m.name)</div>
                                <div class="small muted">(sub)</div>
                                <div class="small" style="text-align:right">(val_label)</div>
                            </div>
                        }
                    </div>
                </div>

                <div style="margin-top:16px">
                    <strong>"Logs"</strong>
                    <div class="logs">
                        for l in filtered_logs {
                            let ts = format_time_ms(l.time);
                            let prefix = format!("{ts} {}", l.severity);
                            <div class="log">
                                <span class="muted">(prefix)</span>
                                " "
                                <span style="color:var(--purple)">(l.service)</span>
                                " "
                                (l.msg)
                            </div>
                        }
                    </div>
                </div>
            </div>
        </div>
    }
}

struct WaterfallRow {
    span_id: String,
    name: String,
    title: String,
    bar_style: String,
    duration_label: String,
    selected: bool,
}

fn waterfall_items(trace: &Trace, selected_span_id: Option<&str>) -> Vec<WaterfallRow> {
    let max_dur = (trace.end - trace.start).max(0.001);
    let first_start = trace.spans.first().map(|s| s.start).unwrap_or(trace.start);
    trace
        .spans
        .iter()
        .map(|s| {
            let left = (((s.start - first_start) / max_dur) * 100.0).clamp(0.0, 100.0);
            let width = ((s.duration / max_dur) * 100.0).max(2.0).min(100.0 - left);
            let color = match s.outcome.as_str() {
                "error" => "var(--red)",
                "cancelled" => "var(--yellow)",
                _ => "var(--purple)",
            };
            WaterfallRow {
                span_id: s.id.clone(),
                name: s.name.clone(),
                title: format!("{}: {}", s.service, s.name),
                bar_style: format!("margin-left:{left:.2}%;width:{width:.2}%;background:{color}"),
                duration_label: format!("{:.2}ms", s.duration),
                selected: selected_span_id == Some(s.id.as_str()),
            }
        })
        .collect()
}

fn find_tool_request<'a>(
    by_id: &BTreeMap<&'a str, &'a Span>,
    mut cur: Option<&'a Span>,
) -> Option<&'a Span> {
    let mut visited = BTreeSet::new();
    while let Some(s) = cur {
        if !visited.insert(s.id.as_str()) {
            break;
        }
        if s.name == "agent.tool.request" {
            return Some(s);
        }
        cur = by_id.get(s.parent_id.as_str()).copied();
    }
    None
}

fn agent_decision_items(trace: &Trace) -> Vec<String> {
    const RELEVANT: &[&str] = &[
        "gen_ai.client.infer",
        "agent.tool.request",
        "agent.tool.approval",
        "policy.check",
        "tool.execute",
        "agent.turn.outcome",
    ];
    let by_id: BTreeMap<&str, &Span> = trace.spans.iter().map(|s| (s.id.as_str(), s)).collect();

    trace
        .spans
        .iter()
        .filter(|s| RELEVANT.contains(&s.name.as_str()))
        .map(|s| {
            if s.name == "gen_ai.client.infer" {
                return format_infer_decision_item(s);
            }
            let parent = find_tool_request(&by_id, Some(s));
            let subject = attr_str(&s.attributes, "tool_name")
                .or_else(|| parent.and_then(|p| attr_str(&p.attributes, "tool_name")))
                .or_else(|| attr_str(&s.attributes, "policy_action"))
                .unwrap_or_else(|| "turn".to_string());
            let mut line = format!("{} · {}", s.name, subject);
            if let Some(p) = parent {
                let call_id = attr_str(&p.attributes, "tool_call_id").unwrap_or_default();
                line.push_str(&format!(" · call {call_id}"));
            }
            if let Some(run_id) = attr_str(&s.attributes, "run_id") {
                line.push_str(&format!(" · {run_id}"));
            }
            if let Some(result) = attr_str(&s.attributes, "result") {
                line.push_str(&format!(" · result: {result}"));
            }
            if let Some(decision) = attr_str(&s.attributes, "decision") {
                line.push_str(&format!(" · {decision}"));
            }
            if let Some(Value::Bool(approved)) = s.attributes.get("approved") {
                line.push_str(if *approved {
                    " · approved"
                } else {
                    " · denied"
                });
            }
            if let Some(fr) = attr_str(&s.attributes, "finish_reason") {
                line.push_str(&format!(" · {fr}"));
            }
            if let Some(Value::Bool(next)) = s.attributes.get("next_action_recommended") {
                line.push_str(if *next {
                    " · next action recommended"
                } else {
                    " · next action not recommended"
                });
            }
            line
        })
        .collect()
}

fn format_infer_decision_item(s: &Span) -> String {
    let model = attr_str(&s.attributes, "spec_ai.step_controller.model")
        .or_else(|| attr_str(&s.attributes, "gen_ai.request.model"))
        .or_else(|| attr_str(&s.attributes, "gen_ai.response.model"))
        .unwrap_or_else(|| "unknown".to_string());
    let mut line = format!("gen_ai.client.infer · model: {model}");
    if let Some(arm) = attr_str(&s.attributes, "spec_ai.step_controller.applied_arm") {
        let pred = attr_str(&s.attributes, "spec_ai.step_controller.predicted_arm")
            .unwrap_or_else(|| arm.clone());
        line.push_str(&format!(" · arm: {arm} (pred: {pred}"));
        if let Some(u16_val) = s.attributes.get("spec_ai.step_controller.uncertainty_u16") {
            line.push_str(&format!(", u16: {}", show_val(u16_val)));
        }
        if let Some(u8_val) = s.attributes.get("spec_ai.step_controller.temporal_u8") {
            line.push_str(&format!(", t_u8: {}", show_val(u8_val)));
        }
        line.push(')');
    }
    if let Some(eff) = attr_str(&s.attributes, "spec_ai.step_controller.effort") {
        line.push_str(&format!(" · effort: {eff}"));
    }
    if let Some(cap) = s.attributes.get("spec_ai.step_controller.max_tokens") {
        line.push_str(&format!(" · cap: {}", show_val(cap)));
    }
    if let (Some(in_tok), Some(out_tok)) = (
        s.attributes.get("gen_ai.usage.input_tokens"),
        s.attributes.get("gen_ai.usage.output_tokens"),
    ) {
        line.push_str(&format!(
            " · tok: {}→{}",
            show_val(in_tok),
            show_val(out_tok)
        ));
        if let (Some(in_num), Some(cached_num)) = (
            attr_u64(&s.attributes, "gen_ai.usage.input_tokens"),
            attr_u64(&s.attributes, "gen_ai.usage.cached_tokens"),
        ) && in_num > 0
        {
            let hit_pct = (cached_num.min(in_num) as f64 / in_num as f64) * 100.0;
            line.push_str(&format!(" · cache: {cached_num}/{in_num} ({hit_pct:.1}%)"));
        }
    }
    if let Some(wp) = attr_f64(&s.attributes, "spec_ai.cache.wire_hit_pct") {
        line.push_str(&format!(" · wire: {wp:.1}%"));
    }
    if let Some(br) = attr_str(&s.attributes, "spec_ai.cache.break_reason")
        && br != "none"
    {
        line.push_str(&format!(" · break: {br}"));
    }
    if let Some(fr) = attr_str(&s.attributes, "gen_ai.response.finish_reasons") {
        line.push_str(&format!(" · finish: {fr}"));
    }
    line
}

#[component]
async fn memory_panel(cx: &Cx, data: MemoryView) -> Result<impl View> {
    let cost = format!("{} of {} B", data.selected, data.baseline);
    let width = format!(
        "width:{:.2}%",
        100.0 * data.selected.min(data.baseline) as f64 / data.baseline.max(1) as f64
    );
    let saved = format!("{} B omitted", data.baseline.saturating_sub(data.selected));
    let exclusions = format!(
        "{} turns over budget · {} conflicts",
        data.excluded, data.conflicts
    );
    Ok(view! {
        <section id="memory" aria-label="Session memory">
            <div class="mem-row"><strong>"Session memory"</strong><span class="badge">(data.status)</span><span>(data.latency)</span></div>
            <div class="mem-stats">
                for (name, count) in data.counts {
                    <div><small>(name)</small><b>(count)</b></div>
                }
            </div>
            <div class="mem-card">
                <div class="mem-row"><strong>"History selected"</strong><span>(cost)</span></div>
                if data.baseline > 0 {
                    <div class="mem-track"><div style=(width)></div></div>
                    <div class="mem-row"><span class="ok">(saved)</span><span>(exclusions)</span></div>
                }
                <small>"Estimated message bytes before compaction, compared with the full history window."</small>
            </div>
            <div class="mem-card">
                <strong>"Selected exchanges"</strong>
                if data.routes.is_empty() {
                    <small>(data.empty)</small>
                }
                for (turn,route,detail) in data.routes {
                    <div class="mem-route"><strong>(turn)</strong><span class="badge badge-bnd">(route)</span><small>(detail)</small></div>
                }
            </div>
            <div class="mem-row"><strong>"Memory update"</strong><span>(data.write)</span></div>
        </section>
    })
}

#[component]
async fn agent_turn_view(cx: &Cx, trace: Trace) -> Result<impl View> {
    let items = agent_decision_items(&trace);
    Ok(view! {
        if !items.is_empty() {
            <section style="margin-bottom:12px">
                <strong>"Agent decisions · selected trace"</strong>
                <ol>
                    for item in items {
                        <li>(item)</li>
                    }
                </ol>
            </section>
        }
    })
}

#[component]
async fn behavior_view(
    cx: &Cx,
    base: Option<BehaviorCapture>,
    candidate: Option<BehaviorCapture>,
    selected_tick: Option<i64>,
    error: Option<String>,
) -> Result<impl View> {
    let base = base.as_ref();
    let candidate = candidate.as_ref();
    let has_candidate = candidate.is_some();
    let error_msg = error;

    let details = candidate.map(|cand| {
        let diff = compare(base, cand);
        let tick = selected_tick
            .or(diff.divergence)
            .or(diff.mismatch)
            .or(diff.confidence_change)
            .or_else(|| diff.ticks.first().copied());
        let header_line = match base {
            Some(b) => format!(
                "{} · candidate {} · baseline {}",
                show_val(&cand.scenario),
                show_val(&cand.run_id),
                show_val(&b.run_id)
            ),
            None => format!(
                "{} · candidate {}",
                show_val(&cand.scenario),
                show_val(&cand.run_id)
            ),
        };
        let summary_line = {
            let mut s = format!(
                "First expectation mismatch: {}",
                opt_tick(diff.mismatch)
            );
            if base.is_some() {
                s.push_str(&format!(
                    " · First changed or missing prediction: {} · First confidence change: {}",
                    opt_tick(diff.divergence),
                    opt_tick(diff.confidence_change)
                ));
            }
            if let Some(cand_cache) = format_capture_cache_summary(cand, base) {
                s.push_str(&format!(" · {cand_cache}"));
            }
            s
        };
        let warnings_summary = format!("Comparison conditions ({} warnings)", diff.warnings.len());
        let warnings = diff.warnings.clone();
        let config_lines: Vec<String> = diff
            .config
            .iter()
            .map(|d| {
                format!(
                    "{}: {} → {}",
                    d.path,
                    show_val(&d.baseline),
                    show_val(&d.candidate)
                )
            })
            .collect();

        let table_rows: Vec<(i64, bool, String, String, String, String, String, String, String)> =
            diff.ticks
                .iter()
                .map(|&i| {
                    let row = &diff.rows[&i];
                    let a = row.base.as_ref();
                    let b = row.candidate.as_ref();
                    let result = match b {
                        None => "missing tick",
                        Some(bt) if bt.expected.is_null() => "unlabeled",
                        Some(bt) if bt.observed.is_null() => "no prediction",
                        Some(bt) if bt.expected == bt.observed => "match",
                        Some(_) => "mismatch",
                    };
                    (
                        i,
                        tick == Some(i),
                        b.map(|t| show_val(&t.input))
                            .unwrap_or_else(|| "not recorded".to_string()),
                        b.map(|t| show_val(&t.expected))
                            .unwrap_or_else(|| "not recorded".to_string()),
                        a.map(|t| show_val(&t.observed))
                            .unwrap_or_else(|| "not recorded".to_string()),
                        b.map(|t| show_val(&t.observed))
                            .unwrap_or_else(|| "not recorded".to_string()),
                        b.map(|t| show_val(&t.confidence))
                            .unwrap_or_else(|| "not recorded".to_string()),
                        b.map(|t| show_val(&t.reward))
                            .unwrap_or_else(|| "not recorded".to_string()),
                        result.to_string(),
                    )
                })
                .collect();

        let evidence = tick.and_then(|t| {
            let row = diff.rows.get(&t)?;
            let ev = serde_json::json!({
                "baseline": row.base.as_ref().map(|r| r.evidence.clone()).unwrap_or_else(|| Value::String("not recorded".to_string())),
                "candidate": row.candidate.as_ref().map(|r| r.evidence.clone()).unwrap_or_else(|| Value::String("not recorded".to_string())),
            });
            let pretty = serde_json::to_string_pretty(&ev).unwrap_or_default();
            Some((t, pretty, row.candidate.is_some()))
        });

        (
            base.is_some(),
            header_line,
            summary_line,
            warnings_summary,
            warnings,
            config_lines,
            table_rows,
            evidence,
        )
    });

    Ok(view! {
        <section class="panel">
            <strong>"Behavior experiments"</strong>
            <div class="toolbar" style="margin-top:8px">
                <label class="small">
                    "Baseline "
                    <input type="file" accept=".json" data-upload-kind="baseline" />
                </label>
                <label class="small">
                    "Candidate "
                    <input type="file" accept=".json" data-upload-kind="candidate" />
                </label>
                <button disabled=(!has_candidate) data-post="/action/behavior/pin">"Pin current run as baseline"</button>
            </div>
            if let Some(err) = error_msg {
                <p role="alert" class="err">(err)</p>
            }
            if let Some((has_base, header_line, summary_line, warnings_summary, warnings, config_lines, table_rows, evidence)) = details {
                <p>(header_line)</p>
                <p class="small muted">(summary_line)</p>
                if has_base {
                    <details>
                        <summary>(warnings_summary)</summary>
                        for w in warnings {
                            <div class="small warn">(w)</div>
                        }
                        for c in config_lines {
                            <div class="small muted">(c)</div>
                        }
                    </details>
                }
                <div style="max-height:22rem;overflow:auto">
                    <table>
                        <thead>
                            <tr>
                                <th>"Tick"</th>
                                <th>"Input"</th>
                                <th>"Expected"</th>
                                <th>"Baseline"</th>
                                <th>"Observed"</th>
                                <th>"Confidence"</th>
                                <th>"Scheduled reward"</th>
                                <th>"Result"</th>
                            </tr>
                        </thead>
                        <tbody>
                            for (i, is_selected, input, expected, base_obs, obs, conf, reward, result) in table_rows {
                                let label = if is_selected { format!("▸ {i}") } else { i.to_string() };
                                let body = format!("tick={i}");
                                <tr>
                                    <td><button data-post="/action/behavior/select-tick" data-body=(body)>(label)</button></td>
                                    <td>(input)</td>
                                    <td>(expected)</td>
                                    <td>(base_obs)</td>
                                    <td>(obs)</td>
                                    <td>(conf)</td>
                                    <td>(reward)</td>
                                    <td>(result)</td>
                                </tr>
                            }
                        </tbody>
                    </table>
                </div>
                if let Some((tick_num, pretty, has_cand_row)) = evidence {
                    let ev_heading = format!("Evidence at tick {tick_num}");
                    let tick_str = tick_num.to_string();
                    <div style="margin-top:10px">
                        <strong>(ev_heading)</strong>
                        <pre>(pretty)</pre>
                        if has_cand_row {
                            <form method="get" action="/action/behavior/export" class="toolbar">
                                <input type="hidden" name="tick" value=(tick_str) />
                                <label class="small">
                                    "Confirmed expected class "
                                    <input type="number" name="expected" min="0" required=(true) />
                                </label>
                                <button type="submit">"Export regression prefix"</button>
                            </form>
                        }
                    </div>
                }
            } else {
                <p class="muted small">"Open an experiment capture or wait for a completed run in the configured capture directory."</p>
            }
        </section>
    })
}

fn show_val(v: &Value) -> String {
    match v {
        Value::Null => "not recorded".to_string(),
        Value::String(s) => s.clone(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        other => other.to_string(),
    }
}

fn opt_tick(v: Option<i64>) -> String {
    v.map(|n| n.to_string())
        .unwrap_or_else(|| "none".to_string())
}

fn compute_cache_kpi_badge(traces: &[Trace]) -> Option<(&'static str, String)> {
    let mut total_in: u64 = 0;
    let mut total_cached: u64 = 0;
    let mut wire_pct_sum = 0.0f64;
    let mut wire_pct_count = 0u64;
    let mut breaks = 0u64;

    for sp in traces
        .iter()
        .flat_map(|tr| tr.spans.iter())
        .filter(|sp| sp.name == "gen_ai.client.infer")
    {
        if let Some(inp) = attr_u64(&sp.attributes, "gen_ai.usage.input_tokens") {
            total_in = total_in.saturating_add(inp);
            let c = attr_u64(&sp.attributes, "gen_ai.usage.cached_tokens").unwrap_or(0);
            total_cached = total_cached.saturating_add(c.min(inp));
        }
        if let Some(wp) = attr_f64(&sp.attributes, "spec_ai.cache.wire_hit_pct") {
            wire_pct_sum += wp;
            wire_pct_count += 1;
        }
        if let Some(br) = attr_str(&sp.attributes, "spec_ai.cache.break_reason")
            && br != "none"
            && br != "l6_sawtooth_fold"
        {
            breaks += 1;
        }
    }

    if total_in == 0 {
        return None;
    }
    let pct = (total_cached as f64 / total_in as f64) * 100.0;
    let cls = if pct >= 50.0 && breaks == 0 {
        "badge ok"
    } else {
        "badge warn"
    };
    let mut label = format!("cache hit {pct:.1}% ({total_cached}/{total_in} tok)");
    if wire_pct_count > 0 {
        label.push_str(&format!(
            " · wire {:.1}%",
            wire_pct_sum / wire_pct_count as f64
        ));
    }
    if breaks > 0 {
        label.push_str(&format!(" · {breaks} breaks"));
    }
    Some((cls, label))
}

fn attr_str(attrs: &BTreeMap<String, Value>, key: &str) -> Option<String> {
    attrs.get(key).and_then(|v| match v {
        Value::Null => None,
        Value::String(s) if !s.is_empty() => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    })
}

fn attr_u64(attrs: &BTreeMap<String, Value>, key: &str) -> Option<u64> {
    attrs.get(key).and_then(|v| match v {
        Value::Number(n) => n
            .as_u64()
            .or_else(|| n.as_i64().filter(|&i| i >= 0).map(|i| i as u64)),
        Value::String(s) => s.parse::<u64>().ok(),
        _ => None,
    })
}

fn attr_f64(attrs: &BTreeMap<String, Value>, key: &str) -> Option<f64> {
    attrs.get(key).and_then(|v| match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.parse::<f64>().ok(),
        _ => None,
    })
}

fn capture_hit_pct(cap: &BehaviorCapture) -> Option<(f64, u64, u64, Option<f64>, Option<u64>)> {
    let cached = cap
        .extra
        .get("total_cached_prompt_tokens")
        .and_then(Value::as_u64)?;
    let uncached = cap
        .extra
        .get("total_uncached_prompt_tokens")
        .and_then(Value::as_u64)?;
    let total = cached.saturating_add(uncached);
    if total == 0 {
        return None;
    }
    let pct = (cached as f64 / total as f64) * 100.0;
    let wire_pct = cap.extra.get("wire_cache_hit_pct").and_then(Value::as_f64);
    let breaks = cap
        .extra
        .get("unforced_prefix_breaks")
        .and_then(Value::as_u64);
    Some((pct, cached, total, wire_pct, breaks))
}

fn format_capture_cache_summary(
    cand: &BehaviorCapture,
    base: Option<&BehaviorCapture>,
) -> Option<String> {
    let (c_pct, c_cached, c_tot, c_wire, c_breaks) = capture_hit_pct(cand)?;
    let mut out = format!("Token cache hit: {c_pct:.1}% ({c_cached}/{c_tot})");
    if let Some(wp) = c_wire {
        out.push_str(&format!(", wire {wp:.1}%"));
    }
    if let Some(b) = base
        && let Some((b_pct, _, _, b_wire, _)) = capture_hit_pct(b)
    {
        let delta = c_pct - b_pct;
        out.push_str(&format!(" (Δ {delta:+.1}pp vs baseline {b_pct:.1}%"));
        if let (Some(cw), Some(bw)) = (c_wire, b_wire) {
            out.push_str(&format!(", wire Δ {:+.1}pp", cw - bw));
        }
        out.push(')');
    }
    if let Some(br) = c_breaks {
        out.push_str(&format!(", unforced breaks: {br}"));
    }
    Some(out)
}

fn format_metric_value(m: &Metric) -> String {
    if let Some(val) = &m.value {
        let s = match val {
            Value::Number(n) => n
                .as_f64()
                .map(|f| format!("{f:.6}"))
                .unwrap_or_else(|| n.to_string()),
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        if m.unit.is_empty() {
            s
        } else {
            format!("{s} {}", m.unit)
        }
    } else {
        let mut s = format!("count {}", m.count.unwrap_or(0));
        if let Some(sum) = m.sum {
            if m.unit.is_empty() {
                s.push_str(&format!(", sum {sum:.4}"));
            } else {
                s.push_str(&format!(", sum {sum:.4} {}", m.unit));
            }
        }
        s
    }
}

fn format_time_ms(ms: f64) -> String {
    let secs = (ms / 1000.0) as i64;
    let nsecs = ((ms % 1000.0).max(0.0) * 1_000_000.0) as u32;
    DateTime::from_timestamp(secs, nsecs)
        .map(|dt| dt.with_timezone(&Local).format("%H:%M:%S").to_string())
        .unwrap_or_else(|| "00:00:00".to_string())
}

fn url_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            use std::fmt::Write as _;
            let _ = write!(&mut out, "%{b:02X}");
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::AppState;
    use topcoat::view::ViewExt;

    fn span_with_attrs(
        trace_id: &str,
        id: &str,
        parent_id: &str,
        name: &str,
        service: &str,
        attrs: &[(&str, Value)],
    ) -> Span {
        let mut attributes = BTreeMap::new();
        for (k, v) in attrs {
            attributes.insert((*k).to_string(), v.clone());
        }
        Span {
            trace_id: trace_id.to_string(),
            id: id.to_string(),
            parent_id: parent_id.to_string(),
            name: name.to_string(),
            service: service.to_string(),
            scope: String::new(),
            start: 100.0,
            duration: 12.5,
            outcome: "success".to_string(),
            attributes,
        }
    }

    #[test]
    fn agent_decisions_follow_parent_ids_and_break_cycles() {
        let trace = Trace {
            id: "t1".into(),
            service: "spec-ai".into(),
            start: 100.0,
            end: 200.0,
            spans: vec![
                span_with_attrs(
                    "t1",
                    "req-a",
                    "",
                    "agent.tool.request",
                    "spec-ai",
                    &[
                        ("tool_name", serde_json::json!("file_read")),
                        ("tool_call_id", serde_json::json!("call-1")),
                    ],
                ),
                span_with_attrs(
                    "t1",
                    "req-b",
                    "",
                    "agent.tool.request",
                    "spec-ai",
                    &[
                        ("tool_name", serde_json::json!("shell")),
                        ("tool_call_id", serde_json::json!("call-2")),
                    ],
                ),
                // Child of req-a even though it appears after req-b.
                span_with_attrs(
                    "t1",
                    "exec-a",
                    "req-a",
                    "tool.execute",
                    "spec-ai",
                    &[("result", serde_json::json!("ok"))],
                ),
                // Cyclic parent chain must terminate without looping.
                span_with_attrs(
                    "t1",
                    "cyc-1",
                    "cyc-2",
                    "policy.check",
                    "spec-ai",
                    &[("decision", serde_json::json!("allow"))],
                ),
                span_with_attrs("t1", "cyc-2", "cyc-1", "other", "spec-ai", &[]),
            ],
        };
        let items = agent_decision_items(&trace);
        assert_eq!(items.len(), 4);
        assert!(items[2].contains("tool.execute · file_read · call call-1 · result: ok"));
        assert!(items[3].contains("policy.check · turn · allow"));
    }

    #[tokio::test]
    async fn memory_view_handles_missing_data_and_relay_aggregates() {
        let cx = Cx::default();
        let state = AppState::new("offline".into());
        state.ingest_spans(vec![span_with_attrs("t", "root", "", "run", "svc", &[])]);
        let html = dashboard_view(&cx, &state.snapshot())
            .single()
            .await
            .unwrap()
            .render(&cx);
        assert!(html.contains("No memory data"));
        state.ingest_spans(vec![
            span_with_attrs(
                "t",
                "r",
                "root",
                "spec_ai.memory.recall",
                "svc",
                &[
                    ("history_enabled", true.into()),
                    ("indexed_turns", 32.into()),
                    ("selected_turns", 2.into()),
                    ("reply_links", 1.into()),
                    ("eligible_records", 62.into()),
                    ("examined", 4.into()),
                    ("hits", 2.into()),
                    ("baseline_bytes", 800.into()),
                    ("selected_bytes", "300".into()),
                    ("over_budget", 0.into()),
                    ("conflicts", 0.into()),
                    ("recall_us", 17.into()),
                ],
            ),
            span_with_attrs(
                "t",
                "w",
                "root",
                "spec_ai.memory.write",
                "svc",
                &[("written", true.into()), ("evicted", "true".into())],
            ),
        ]);
        let html = dashboard_view(&cx, &state.snapshot())
            .single()
            .await
            .unwrap()
            .render(&cx);
        for expected in [
            "17 µs recall",
            "500 B omitted",
            "Relay summary",
            "Oldest turn evicted",
        ] {
            assert!(html.contains(expected), "missing {expected}");
        }
    }

    #[tokio::test]
    async fn dashboard_escapes_html_and_filters_by_service() {
        let cx = Cx::default();
        let state = AppState::new("tcp://127.0.0.1:47111".into());
        state.ingest_spans(vec![
            span_with_attrs(
                "t1",
                "s1",
                "",
                "\"<script>alert(1)</script>",
                "svc-alpha",
                &[],
            ),
            span_with_attrs("t2", "s2", "", "beta-op", "svc-beta", &[]),
        ]);
        state.set_service_filter("svc-alpha".into());

        let html = dashboard_view(&cx, &state.snapshot())
            .single()
            .await
            .unwrap()
            .render(&cx);
        // Text node escapes `<` / `>`; attribute value escapes `"`.
        assert!(html.contains("&lt;script&gt;alert(1)&lt;/script&gt;"));
        assert!(html.contains("&quot;"));
        assert!(!html.contains("><script>alert(1)</script><"));
        assert!(html.contains("svc-alpha"));
        assert!(!html.contains("beta-op"));
    }

    #[test]
    fn bounded_monitor_renders_step_controller_infer_decisions() {
        let trace = Trace {
            id: "t-next".into(),
            service: "spec-ai-next".into(),
            start: 100.0,
            end: 250.0,
            spans: vec![span_with_attrs(
                "t-next",
                "infer-1",
                "",
                "gen_ai.client.infer",
                "spec-ai-next",
                &[
                    (
                        "spec_ai.step_controller.model",
                        serde_json::json!("openai/gpt-oss-20b"),
                    ),
                    (
                        "spec_ai.step_controller.applied_arm",
                        serde_json::json!("scout"),
                    ),
                    (
                        "spec_ai.step_controller.predicted_arm",
                        serde_json::json!("scout"),
                    ),
                    (
                        "spec_ai.step_controller.uncertainty_u16",
                        serde_json::json!(14_210),
                    ),
                    ("spec_ai.step_controller.temporal_u8", serde_json::json!(18)),
                    ("spec_ai.step_controller.effort", serde_json::json!("low")),
                    (
                        "spec_ai.step_controller.max_tokens",
                        serde_json::json!(4_096),
                    ),
                    ("gen_ai.usage.input_tokens", serde_json::json!(1_840)),
                    ("gen_ai.usage.output_tokens", serde_json::json!(112)),
                    (
                        "gen_ai.response.finish_reasons",
                        serde_json::json!("tool_calls"),
                    ),
                ],
            )],
        };
        let items = agent_decision_items(&trace);
        assert_eq!(items.len(), 1);
        assert!(
            items[0].contains("model: openai/gpt-oss-20b"),
            "{}",
            items[0]
        );
        assert!(
            items[0].contains("arm: scout (pred: scout, u16: 14210, t_u8: 18)"),
            "{}",
            items[0]
        );
        assert!(items[0].contains("effort: low"), "{}", items[0]);
        assert!(items[0].contains("cap: 4096"), "{}", items[0]);
        assert!(items[0].contains("tok: 1840→112"), "{}", items[0]);
        assert!(items[0].contains("finish: tool_calls"), "{}", items[0]);
    }

    #[tokio::test]
    async fn monitor_renders_live_cache_hit_badge_infer_breakdown_and_behavior_capture_delta() {
        let cx = Cx::default();
        let state = AppState::new("tcp://127.0.0.1:47111".into());
        state.ingest_spans(vec![span_with_attrs(
            "t-cache",
            "infer-cache-1",
            "",
            "gen_ai.client.infer",
            "spec-ai-next",
            &[
                (
                    "spec_ai.step_controller.model",
                    serde_json::json!("openai/gpt-oss-120b"),
                ),
                (
                    "spec_ai.step_controller.applied_arm",
                    serde_json::json!("precise_edit"),
                ),
                ("gen_ai.usage.input_tokens", serde_json::json!(2_000)),
                ("gen_ai.usage.cached_tokens", serde_json::json!(1_600)),
                ("gen_ai.usage.output_tokens", serde_json::json!(90)),
                ("spec_ai.cache.wire_hit_pct", serde_json::json!(82.5)),
                ("spec_ai.cache.break_reason", serde_json::json!("none")),
            ],
        )]);

        let mk_cap = |run_id: &str, cached: u64, uncached: u64, wire_pct: f64, breaks: u64| {
            let raw = serde_json::json!({
                "scenario": "cache_ab",
                "run_id": run_id,
                "config": { "arm": "full" },
                "total_cached_prompt_tokens": cached,
                "total_uncached_prompt_tokens": uncached,
                "wire_cache_hit_pct": wire_pct,
                "unforced_prefix_breaks": breaks,
                "ticks": [{
                    "tick": 0,
                    "input": { "step": 0 },
                    "observed": { "cache_hit_pct": wire_pct },
                    "expected": { "cache_hit_pct": wire_pct },
                    "reward": 1.0,
                    "confidence": 0.9,
                    "evidence": { "wire_hit_pct": wire_pct }
                }]
            });
            crate::behavior::validate(&raw).unwrap()
        };

        state.set_baseline(mk_cap("baseline-run", 300, 1_700, 15.0, 3));
        state.set_candidate(mk_cap("fixed-run", 1_600, 400, 80.0, 0));

        let html = dashboard_view(&cx, &state.snapshot())
            .single()
            .await
            .unwrap()
            .render(&cx);

        assert!(
            html.contains("cache hit 80.0% (1600/2000 tok) · wire 82.5%"),
            "missing header cache KPI badge in HTML: {html}"
        );
        assert!(
            html.contains("cache: 1600/2000 (80.0%) · wire: 82.5%"),
            "missing per-span infer cache readout in HTML: {html}"
        );
        assert!(
            html.contains("Token cache hit: 80.0% (1600/2000), wire 80.0% (Δ +65.0pp vs baseline 15.0%, wire Δ +65.0pp), unforced breaks: 0"),
            "missing behavior A/B cache hit delta in HTML: {html}"
        );
    }
}
