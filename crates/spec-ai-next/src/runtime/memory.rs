//! Session-local episodic recall. The existing chat history owns the messages.
//! Store only successful turn references in snapshots, never a second transcript.
use super::{BlinkVector, ChatMessage, TextEmbedder};
use crate::embed::BLINK_DIM;
use serde::{Deserialize, Serialize};
use spec_ai_memory::{Budget, Id, Kind, Link, Memory, Origin, Query, Record, Relation};
use std::{collections::BTreeMap, time::Instant};
use tinymind::int8::uncertainty::cosine_drift_q16;

const CAPACITY: usize = 32;
const OLDER_BYTES: usize = 4096;
const OLDER_PAIRS: usize = 2;
// Q16 drift is (1 - cosine) / 2. A maximum drift of 8192 admits cosine >= 0.75.
const MAX_DRIFT: u32 = 8192;

#[derive(Debug, Default, Clone, Serialize, Deserialize, PartialEq)]
pub struct MemoryTrace {
    pub indexed_turns: usize,
    pub history_enabled: bool,
    pub examined: usize,
    pub eligible_records: usize,
    pub hits: usize,
    pub over_budget: usize,
    pub conflicts: usize,
    /// ChatMessage::approx_bytes for the previous history window. Excludes system and current request.
    pub baseline_bytes: usize,
    /// Same estimate for selected history at intake, before any later L6 compaction.
    pub selected_bytes: usize,
    pub selected: Vec<MemorySelection>,
    pub recall_us: u64,
    pub written: bool,
    pub evicted: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemorySelection {
    /// One-based position in this session. Never contains a prompt, path or externally supplied ID.
    pub turn: usize,
    pub route: Route,
    pub lexical_matches: usize,
    pub similarity: Option<f32>,
    pub score: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Route {
    Recent,
    Direct,
    ReplyLink,
}

#[derive(Serialize, Deserialize, Default)]
pub(super) struct IndexSnapshot {
    version: u8,
    // Turn number -> original user prompt length, excluding injected context.
    prompts: BTreeMap<usize, usize>,
}

struct Entry {
    prompt_len: usize,
    vector: [i8; BLINK_DIM],
}

pub(super) struct SessionMemory {
    graph: Memory,
    entries: BTreeMap<usize, Entry>,
}

fn key(scope: &str, turn: usize, kind: &str) -> Id {
    // Prefer newer turns on tied scores.
    Id::new(scope, &format!("{:020}-{kind}", usize::MAX - turn))
}

impl SessionMemory {
    pub fn new(scope: &str) -> Self {
        Self {
            graph: Memory::new(scope).expect("nonempty agent session ID"),
            entries: BTreeMap::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn snapshot(&self) -> IndexSnapshot {
        IndexSnapshot {
            version: 1,
            prompts: self
                .entries
                .iter()
                .map(|(&turn, e)| (turn, e.prompt_len))
                .collect(),
        }
    }

    pub fn restore(
        scope: &str,
        index: &IndexSnapshot,
        history: &[ChatMessage],
        embedder: &dyn TextEmbedder,
    ) -> Self {
        let mut store = Self::new(scope);
        if index.version != 1 {
            return store;
        }
        for (&turn, &length) in index.prompts.iter().rev().take(CAPACITY) {
            if turn == 0 || turn > history.len() / 2 {
                continue;
            }
            let [
                ChatMessage::User { content },
                ChatMessage::Assistant {
                    content: answer, ..
                },
            ] = &history[turn * 2 - 2..turn * 2]
            else {
                continue;
            };
            let Some(prompt) = content.get(content.len().saturating_sub(length)..) else {
                continue;
            };
            if prompt.len() == length && length.saturating_add(answer.len()) <= OLDER_BYTES {
                store.remember(scope, turn, prompt, answer, embedder.embed(prompt));
            }
        }
        store
    }

    pub fn remember(
        &mut self,
        scope: &str,
        turn: usize,
        prompt: &str,
        answer: &str,
        vector: BlinkVector,
    ) -> (bool, bool) {
        if prompt.len() + answer.len() > OLDER_BYTES
            || prompt.trim().is_empty()
            || answer.trim().is_empty()
        {
            return (false, false);
        }
        let origin = Origin {
            source: "conversation".into(),
            version: turn.to_string(),
            observed: turn as u64,
            from: turn as u64,
            until: None,
        };
        let record = |role, text: &str| Record {
            id: key(scope, turn, role),
            origin: Origin {
                source: role.into(),
                ..origin.clone()
            },
            kind: Kind::Episode,
            text: text.into(),
        };
        let user = record("user", prompt);
        let reply = record("assistant", answer);
        let link = Link {
            id: key(scope, turn, "reply"),
            origin,
            from: user.id.clone(),
            to: reply.id.clone(),
            relation: Relation::Custom("chat:reply".into()),
        };
        if self.graph.ingest(vec![user, reply], vec![link]).is_err() {
            return (false, false);
        }
        self.entries.insert(
            turn,
            Entry {
                prompt_len: prompt.len(),
                vector: vector.i8_vec,
            },
        );
        if self.entries.len() > CAPACITY
            && let Some((first, _)) = self.entries.pop_first()
        {
            for role in ["user", "assistant"] {
                let _ = self.graph.delete(&key(scope, first, role));
            }
            return (true, true);
        }
        (true, false)
    }

    fn fill_budget(
        &self,
        history: &[ChatMessage],
        result: &spec_ai_memory::Recall<'_>,
        mut remaining: usize,
        trace: &mut MemoryTrace,
    ) {
        for selection in ranked_pairs(result) {
            let turn = selection.turn;
            // Only the original prompt and answer are recalled. Never replay
            // a prior turn's injected repo graph, lessons or worker instructions.
            let cost = self.entries[&turn].prompt_len + 16 + history[turn * 2 - 1].approx_bytes();
            if cost > remaining || trace.selected.len() >= OLDER_PAIRS {
                trace.over_budget += 1;
                continue;
            }
            remaining -= cost;
            trace.selected.push(selection);
        }
    }

    /// Keep the immediately preceding exchange intact. Older turns compete for
    /// space inside the existing history allowance. Never append an extra block.
    pub fn select(
        &self,
        scope: &str,
        history: &[ChatMessage],
        start: usize,
        prompt: &str,
        vector: &BlinkVector,
        messages: &mut Vec<ChatMessage>,
    ) -> MemoryTrace {
        let clock = Instant::now();
        let size =
            |slice: &[ChatMessage]| slice.iter().map(ChatMessage::approx_bytes).sum::<usize>();
        let baseline_bytes = size(&history[start..]);
        let mut trace = MemoryTrace {
            indexed_turns: self.entries.len(),
            history_enabled: true,
            baseline_bytes,
            ..Default::default()
        };
        let last = history.len() / 2;
        if last == 0 || start >= history.len() {
            return trace;
        }
        let recent = &history[history.len() - 2..];
        let remaining = baseline_bytes.saturating_sub(size(recent)).min(OLDER_BYTES);
        if remaining > 0 && !self.entries.is_empty() {
            let has_signal = vector.token_count > 0 && vector.i8_vec != [0; BLINK_DIM];
            trace.eligible_records = self.entries.range(..last).count() * 2;
            let similarity = |record: &Record| {
                let turn = record.origin.observed as usize;
                if record.origin.source != "user" || !has_signal {
                    return None;
                }
                let drift = cosine_drift_q16(&vector.i8_vec, &self.entries.get(&turn)?.vector, 0);
                (drift <= MAX_DRIFT).then_some(1.0 - drift as f32 / 32768.0)
            };
            let query = Query {
                scope,
                question: prompt,
                seeds: &[],
                effective_at: (last - 1) as u64,
                known_at: (last - 1) as u64,
                relations: &[Relation::Custom("chat:reply".into())],
                budget: Budget {
                    hops: 1,
                    fan_out: 1,
                    candidates: CAPACITY * 2,
                    bytes: CAPACITY * OLDER_BYTES,
                },
            };
            if let Ok(result) = self.graph.recall_scored(&query, similarity) {
                trace.examined = result.examined;
                trace.hits = result.hits.len();
                trace.conflicts = result.conflicts.len();
                self.fill_budget(history, &result, remaining, &mut trace);
            }
        }
        trace.selected.sort_by_key(|s| s.turn);
        trace.selected.push(MemorySelection {
            turn: last,
            route: Route::Recent,
            lexical_matches: 0,
            similarity: None,
            score: 0.,
        });
        let offset = messages.len();
        for selection in &trace.selected {
            let end = selection.turn * 2;
            if selection.route == Route::Recent {
                messages.extend_from_slice(recent);
            } else if let ChatMessage::User { content } = &history[end - 2] {
                let length = self.entries[&selection.turn].prompt_len;
                messages.push(ChatMessage::User {
                    content: content[content.len() - length..].to_owned(),
                });
                messages.push(history[end - 1].clone());
            }
        }
        trace.selected_bytes = size(&messages[offset..]);
        trace.recall_us = clock.elapsed().as_micros() as u64;
        trace
    }
}

// A user hit must reach its reply through the graph. A direct reply hit
// can also select its original exchange. Never emit an orphaned prompt.
fn ranked_pairs(result: &spec_ai_memory::Recall<'_>) -> Vec<MemorySelection> {
    let mut prompts = BTreeMap::new();
    let mut ranked = Vec::new();
    for hit in &result.hits {
        if hit.record.origin.source == "user" {
            prompts.insert(&hit.record.id, hit);
        }
    }
    for hit in &result.hits {
        if hit.record.origin.source != "assistant" {
            continue;
        }
        let turn = hit.record.origin.observed as usize;
        let (route, seed) = if let Some(edge) = hit.path.first() {
            let Some(seed) = prompts.get(&edge.from) else {
                continue;
            };
            (Route::ReplyLink, *seed)
        } else {
            (Route::Direct, hit)
        };
        ranked.push(MemorySelection {
            turn,
            route,
            lexical_matches: seed.lexical_matches,
            similarity: seed.similarity,
            score: seed.score,
        });
    }
    ranked.sort_by(|a, b| b.score.total_cmp(&a.score).then(b.turn.cmp(&a.turn)));
    ranked
}
