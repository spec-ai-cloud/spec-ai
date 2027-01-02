//! Domain-independent records, evidence links and deterministic working memory.
//! Each store belongs to one scope. Callers authorize access before opening a store.
#![forbid(unsafe_code)]

mod recall;

pub use recall::{Budget, Hit, Query, Recall, Scorer};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use thiserror::Error;

pub const MAX_TEXT_BYTES: usize = 16 * 1024;

/// Caller-supplied immutable source event key, unique within a scope.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Id {
    pub scope: String,
    pub key: String,
}

impl Id {
    pub fn new(scope: &str, key: &str) -> Self {
        Self {
            scope: scope.into(),
            key: key.into(),
        }
    }
}

/// All timestamps use the caller's common clock. Validity is [from, until).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Origin {
    pub source: String,
    pub version: String,
    pub observed: u64,
    pub from: u64,
    pub until: Option<u64>,
}

impl Origin {
    fn visible(&self, query: &Query) -> bool {
        self.observed <= query.known_at
            && self.from <= query.effective_at
            && self.until.is_none_or(|end| query.effective_at < end)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Kind {
    Episode,
    Claim,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Record {
    pub id: Id,
    pub origin: Origin,
    pub kind: Kind,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Relation {
    Supports,
    Involves,
    DependsOn,
    Custom(String),
    /// New claim to older claim. Retires the target permanently from the effective time.
    Supersedes,
    /// Both active claims are withheld from working memory.
    Contradicts,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Link {
    pub id: Id,
    pub origin: Origin,
    pub from: Id,
    pub relation: Relation,
    pub to: Id,
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum Error {
    #[error("scope mismatch")]
    Scope,
    #[error("invalid ID, provenance, interval or content")]
    InvalidRecord,
    #[error("source event key already used for different data")]
    Duplicate,
    #[error("missing endpoint or invalid relationship")]
    InvalidLink,
    #[error("unsupported memory snapshot version")]
    Version,
}

/// Portable source data only. Restore validates all entries before returning a store.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Snapshot {
    pub version: u32,
    pub scope: String,
    pub records: Vec<Record>,
    pub links: Vec<Link>,
}

#[derive(Debug)]
pub struct Memory {
    scope: String,
    records: BTreeMap<Id, Record>,
    terms: BTreeMap<Id, BTreeSet<String>>,
    links: BTreeMap<Id, Link>,
}

impl Memory {
    pub fn new(scope: &str) -> Result<Self, Error> {
        if scope.trim().is_empty() {
            return Err(Error::Scope);
        }
        Ok(Self {
            scope: scope.to_owned(),
            records: BTreeMap::new(),
            terms: BTreeMap::new(),
            links: BTreeMap::new(),
        })
    }

    fn check_scope(&self, id: &Id) -> Result<(), Error> {
        if id.scope != self.scope {
            return Err(Error::Scope);
        }
        Ok(())
    }

    fn validate(&self, id: &Id, origin: &Origin) -> Result<(), Error> {
        self.check_scope(id)?;
        if id.key.trim().is_empty()
            || origin.source.trim().is_empty()
            || origin.version.trim().is_empty()
            || origin.until.is_some_and(|end| end <= origin.from)
        {
            return Err(Error::InvalidRecord);
        }
        Ok(())
    }

    /// Validate the complete batch before publishing it. Exact retries are no-ops.
    pub fn ingest(&mut self, records: Vec<Record>, links: Vec<Link>) -> Result<(), Error> {
        let mut pending = BTreeMap::new();
        let mut edges = BTreeMap::new();
        for record in records {
            self.validate(&record.id, &record.origin)?;
            if record.text.trim().is_empty() || record.text.len() > MAX_TEXT_BYTES {
                return Err(Error::InvalidRecord);
            }
            if self.links.contains_key(&record.id)
                || self
                    .records
                    .get(&record.id)
                    .or_else(|| pending.get(&record.id))
                    .is_some_and(|old| old != &record)
            {
                return Err(Error::Duplicate);
            }
            pending.insert(record.id.clone(), record);
        }
        let get = |id: &Id| self.records.get(id).or_else(|| pending.get(id));
        for link in links {
            self.validate(&link.id, &link.origin)?;
            self.check_scope(&link.from)?;
            self.check_scope(&link.to)?;
            if get(&link.id).is_some()
                || self
                    .links
                    .get(&link.id)
                    .or_else(|| edges.get(&link.id))
                    .is_some_and(|old| old != &link)
            {
                return Err(Error::Duplicate);
            }
            let from = get(&link.from).ok_or(Error::InvalidLink)?;
            let to = get(&link.to).ok_or(Error::InvalidLink)?;
            if from.id == to.id
                || link.origin.observed < from.origin.observed.max(to.origin.observed)
            {
                return Err(Error::InvalidLink);
            }
            if matches!(link.relation, Relation::Supersedes | Relation::Contradicts)
                && (from.kind != Kind::Claim || to.kind != Kind::Claim)
            {
                return Err(Error::InvalidLink);
            }
            if link.relation == Relation::Supersedes
                && (from.origin.observed <= to.origin.observed
                    || link.origin.until.is_some()
                    || link.origin.from < from.origin.from
                    || from.origin.until.is_some_and(|end| link.origin.from >= end))
            {
                return Err(Error::InvalidLink);
            }
            if let Relation::Custom(name) = &link.relation
                && !name
                    .split_once(':')
                    .is_some_and(|(ns, key)| !ns.trim().is_empty() && !key.trim().is_empty())
            {
                return Err(Error::InvalidLink);
            }
            edges.insert(link.id.clone(), link);
        }
        for (id, record) in &pending {
            self.terms
                .entry(id.clone())
                .or_insert_with(|| recall::words(&record.text));
        }
        self.records.extend(pending);
        self.links.extend(edges);
        Ok(())
    }

    /// Hard deletion removes incident links too, including any retirement they represented.
    pub fn delete(&mut self, id: &Id) -> Result<bool, Error> {
        self.check_scope(id)?;
        if self.records.remove(id).is_some() {
            self.terms.remove(id);
            self.links
                .retain(|_, edge| &edge.from != id && &edge.to != id);
            return Ok(true);
        }
        Ok(self.links.remove(id).is_some())
    }

    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            version: 1,
            scope: self.scope.clone(),
            records: self.records.values().cloned().collect(),
            links: self.links.values().cloned().collect(),
        }
    }

    pub fn restore(scope: &str, snapshot: Snapshot) -> Result<Self, Error> {
        if snapshot.version != 1 {
            return Err(Error::Version);
        }
        if snapshot.scope != scope {
            return Err(Error::Scope);
        }
        let mut store = Self::new(scope)?;
        store.ingest(snapshot.records, snapshot.links)?;
        Ok(store)
    }
}
