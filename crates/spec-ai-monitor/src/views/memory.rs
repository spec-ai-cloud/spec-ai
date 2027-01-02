use super::{Trace, attr_str, attr_u64};
use crate::agent::MEMORY_TRACE;
use serde::Deserialize;
use spec_ai_next::{MemoryRoute, MemoryTrace};

pub(super) struct MemoryView {
    pub status: &'static str,
    pub latency: String,
    pub counts: Vec<(&'static str, usize)>,
    pub routes: Vec<(String, &'static str, String)>,
    pub empty: String,
    pub baseline: usize,
    pub selected: usize,
    pub write: &'static str,
    pub excluded: usize,
    pub conflicts: usize,
}

impl MemoryView {
    pub fn from_trace(trace: &Trace) -> Option<Self> {
        let root = trace.spans.iter().find(|s| s.name == "agent.run");
        let local = root
            .filter(|s| s.scope == "monitor")
            .and_then(|s| s.attributes.get(MEMORY_TRACE));
        let running = root.is_some_and(|s| s.outcome == "running");
        // Monitor turns include per-turn selections. Relay spans carry only aggregate counts.
        let (t, selected_turns, write, empty) = if let Some(value) = local {
            let t = MemoryTrace::deserialize(value).ok()?;
            let count = t.selected.len();
            let write = Some((t.written, t.evicted));
            (t, count, write, String::new())
        } else {
            let recall = trace
                .spans
                .iter()
                .find(|s| s.name == "spec_ai.memory.recall")?;
            let attrs = &recall.attributes;
            let count = |key| usize::try_from(attr_u64(attrs, key)?).ok();
            let t = MemoryTrace {
                indexed_turns: count("indexed_turns")?,
                history_enabled: attr_str(attrs, "history_enabled")?.parse().ok()?,
                eligible_records: count("eligible_records")?,
                examined: count("examined")?,
                hits: count("hits")?,
                baseline_bytes: count("baseline_bytes")?,
                selected_bytes: count("selected_bytes")?,
                over_budget: count("over_budget")?,
                conflicts: count("conflicts")?,
                recall_us: attr_u64(attrs, "recall_us")?,
                ..Default::default()
            };
            let write = trace
                .spans
                .iter()
                .find(|s| s.name == "spec_ai.memory.write")
                .and_then(|s| {
                    Some((
                        attr_str(&s.attributes, "written")?.parse().ok()?,
                        attr_str(&s.attributes, "evicted")?.parse().ok()?,
                    ))
                });
            let summary = format!(
                "Relay summary · Prompt → reply links: {}. Individual routes unavailable.",
                count("reply_links").map_or_else(|| "unknown".into(), |n| n.to_string())
            );
            (t, count("selected_turns")?, write, summary)
        };
        let mut routes = Vec::new();
        for hit in &t.selected {
            let route = match hit.route {
                MemoryRoute::Recent => "Latest exchange",
                MemoryRoute::Direct => "Reply match",
                MemoryRoute::ReplyLink => "Prompt → reply",
            };
            let detail = if hit.route == MemoryRoute::Recent {
                "Kept for continuity".into()
            } else {
                let similarity = hit
                    .similarity
                    .map(|v| format!(" · cosine {v:.2}"))
                    .unwrap_or_default();
                format!(
                    "{} shared terms{} · rank score {:.4}",
                    hit.lexical_matches, similarity, hit.score
                )
            };
            routes.push((format!("Turn {}", hit.turn), route, detail));
        }
        let indexed = t.indexed_turns;
        let enabled = t.history_enabled;
        let status = if !enabled && indexed == 0 {
            "No indexed history"
        } else if !enabled {
            "History gate closed"
        } else {
            "History enabled"
        };
        let latency = if enabled {
            format!("{} µs recall", t.recall_us)
        } else {
            "Recall skipped".into()
        };
        let write = match write {
            Some((true, true)) => "Indexed this turn · Oldest turn evicted",
            Some((true, false)) => "Indexed this turn",
            _ if running => "Write pending",
            Some((false, _)) => "No write",
            None => "No write event recorded",
        };
        let empty = if selected_turns == 0 {
            "No past exchanges included in this request.".to_string()
        } else {
            empty
        };
        Some(Self {
            status,
            latency,
            write,
            empty,
            routes,
            counts: vec![
                ("Prior indexed turns", indexed),
                ("Eligible records", t.eligible_records),
                ("Examined", t.examined),
                ("Record hits", t.hits),
                ("Selected turns", selected_turns),
            ],
            baseline: t.baseline_bytes,
            selected: t.selected_bytes,
            excluded: t.over_budget,
            conflicts: t.conflicts,
        })
    }
}
