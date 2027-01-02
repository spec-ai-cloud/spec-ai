use crate::{Error, Id, Link, Memory, Record, Relation};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy)]
pub struct Budget {
    pub hops: usize,
    pub fan_out: usize,
    pub candidates: usize,
    /// Total UTF-8 record content, excluding metadata and any downstream formatting.
    pub bytes: usize,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            hops: 1,
            fan_out: 8,
            candidates: 32,
            bytes: 4096,
        }
    }
}

pub struct Query<'a> {
    pub scope: &'a str,
    pub question: &'a str,
    pub seeds: &'a [Id],
    pub effective_at: u64,
    pub known_at: u64,
    /// Outgoing edges only. Corrections and conflicts always apply.
    pub relations: &'a [Relation],
    pub budget: Budget,
}

/// Optional adapter score. Only finite positive scores participate in ranking.
/// Scorers see only eligible content and cannot supply new record IDs.
pub type Scorer<'a> = dyn Fn(&str, &str) -> f32 + 'a;

#[derive(Debug, PartialEq)]
pub struct Hit<'a> {
    pub record: &'a Record,
    pub path: Vec<&'a Link>,
    pub lexical_matches: usize,
    pub similarity: Option<f32>,
    pub score: f64,
}

#[derive(Debug, Default, PartialEq)]
pub struct Recall<'a> {
    pub hits: Vec<Hit<'a>>,
    pub bytes: usize,
    /// Relevant disputes, capped at the candidate budget. Neither endpoint is returned as a hit.
    pub conflicts: Vec<&'a Link>,
    pub over_budget: Vec<&'a Id>,
    pub examined: usize,
}

pub(super) fn words(text: &str) -> BTreeSet<String> {
    text.split(|ch: char| !ch.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase)
        .collect()
}

#[derive(Default)]
struct Rank {
    matches: usize,
    similarity: Option<f32>,
    score: f64,
}

// Fuse ordinal ranks so the adapter and lexical scores need no shared scale.
fn fuse<'a>(ranks: &mut BTreeMap<&'a Id, Rank>, mut list: Vec<(&'a Id, f64)>) {
    list.sort_by(|(a, x), (b, y)| y.total_cmp(x).then(a.cmp(b)));
    let mut previous = None;
    let mut rank = 0;
    for (i, (id, value)) in list.into_iter().enumerate() {
        if previous != Some(value) {
            rank = i + 1;
            previous = Some(value);
        }
        ranks.get_mut(id).unwrap().score += 1.0 / (60 + rank) as f64;
    }
}

impl Memory {
    /// Build a time-filtered view on demand. All eligible records are scored;
    /// candidate and fan-out limits bound expansion after initial scoring.
    pub fn recall<'a>(&'a self, q: &Query, scorer: Option<&Scorer>) -> Result<Recall<'a>, Error> {
        self.recall_scored(q, |record| {
            scorer.map(|score| score(q.question, &record.text))
        })
    }

    /// Score by stable record identity when an adapter already has cached embeddings.
    pub fn recall_scored<'a>(
        &'a self,
        q: &Query,
        score: impl Fn(&Record) -> Option<f32>,
    ) -> Result<Recall<'a>, Error> {
        if q.scope != self.scope {
            return Err(Error::Scope);
        }
        for seed in q.seeds {
            self.check_scope(seed)?;
        }
        let mut result = Recall::default();
        if q.budget.candidates == 0 {
            return Ok(result);
        }

        let mut eligible: BTreeSet<_> = self
            .records
            .values()
            .filter(|r| r.origin.visible(q))
            .map(|r| &r.id)
            .collect();
        let links = || self.links.values().filter(|e| e.origin.visible(q));
        for edge in links().filter(|e| e.relation == Relation::Supersedes) {
            eligible.remove(&edge.to);
        }
        // Resolve all contradictions against the same view, independent of edge order.
        let mut disputed = BTreeSet::new();
        let mut conflicts = Vec::new();
        for edge in links().filter(|e| e.relation == Relation::Contradicts) {
            if eligible.contains(&edge.from) && eligible.contains(&edge.to) {
                disputed.extend([&edge.from, &edge.to]);
                conflicts.push(edge);
            }
        }
        eligible.retain(|id| !disputed.contains(id));
        let mut outgoing: BTreeMap<&Id, Vec<&Link>> = BTreeMap::new();
        for edge in links() {
            if q.relations.contains(&edge.relation)
                && eligible.contains(&edge.from)
                && (eligible.contains(&edge.to) || disputed.contains(&edge.to))
                && !matches!(edge.relation, Relation::Contradicts | Relation::Supersedes)
            {
                outgoing.entry(&edge.from).or_default().push(edge);
            }
        }

        let terms = words(q.question);
        let mut relevant: BTreeSet<&Id> = disputed
            .iter()
            .copied()
            .filter(|id| q.seeds.contains(id) || !terms.is_disjoint(&self.terms[*id]))
            .collect();
        // Smoothed inverse document frequency. Compute on the eligible view only:
        // future, disputed and expired data must never change a replay's ranking.
        let mut frequencies = BTreeMap::new();
        for id in &eligible {
            for term in terms.intersection(&self.terms[*id]) {
                *frequencies.entry(term).or_insert(0usize) += 1;
            }
        }
        let idf: BTreeMap<_, _> = frequencies
            .into_iter()
            .map(|(word, count)| {
                (
                    word,
                    ((eligible.len() as f64 + 1.0) / (count as f64 + 0.5)).ln(),
                )
            })
            .collect();
        let mut ranks = BTreeMap::new();
        let mut lexical = Vec::new();
        let mut semantic = Vec::new();
        for id in eligible {
            let mut matches = 0;
            let mut weight = 0.;
            for word in terms.intersection(&self.terms[id]) {
                matches += 1;
                weight += idf[word];
            }
            let similarity = score(&self.records[id]).filter(|s| s.is_finite() && *s > 0.0);
            if matches > 0 {
                lexical.push((id, weight));
            }
            if let Some(value) = similarity {
                semantic.push((id, f64::from(value)));
            }
            ranks.insert(
                id,
                Rank {
                    matches,
                    similarity,
                    score: 0.0,
                },
            );
        }
        fuse(&mut ranks, lexical);
        fuse(&mut ranks, semantic);
        for id in q.seeds {
            if let Some(rank) = ranks.get_mut(id) {
                rank.score = 1.0;
            }
        }

        // Best-first traversal. A linked candidate inherits half its parent's
        // score. Prefer a direct hit on ties, then the stable source key.
        let mut queue: Vec<_> = ranks
            .iter()
            .filter(|(_, r)| r.score > 0.0)
            .map(|(&id, r)| (id, r.score, Vec::<&Link>::new()))
            .collect();
        let mut seen = BTreeSet::new();
        while result.examined < q.budget.candidates && !queue.is_empty() {
            let (index, _) = queue
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    a.1.total_cmp(&b.1)
                        .then(b.2.len().cmp(&a.2.len()))
                        .then(b.0.cmp(a.0))
                })
                .unwrap();
            let (id, score, path) = queue.swap_remove(index);
            if !seen.insert(id) {
                continue;
            }
            result.examined += 1;
            let record = &self.records[id];
            if record.text.len() > q.budget.bytes - result.bytes {
                result.over_budget.push(id);
                continue;
            }
            result.bytes += record.text.len();
            let limit = if path.len() < q.budget.hops {
                q.budget.fan_out
            } else {
                0
            };
            for &edge in outgoing
                .get(id)
                .into_iter()
                .flatten()
                .filter(|e| !seen.contains(&e.to))
                .take(limit)
            {
                if disputed.contains(&edge.to) {
                    relevant.insert(&edge.to);
                    continue;
                }
                let mut next = path.clone();
                next.push(edge);
                queue.push((&edge.to, score * 0.5, next));
            }
            let rank = &ranks[id];
            result.hits.push(Hit {
                record,
                path,
                lexical_matches: rank.matches,
                similarity: rank.similarity,
                score,
            });
        }
        result.conflicts = conflicts
            .into_iter()
            .filter(|e| relevant.contains(&e.from) || relevant.contains(&e.to))
            .take(q.budget.candidates)
            .collect();
        Ok(result)
    }
}
