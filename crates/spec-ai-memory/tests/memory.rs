use spec_ai_memory::{
    Budget, Error, Id, Kind, Link, Memory, Origin, Query, Record, Relation, Snapshot,
};

fn id(key: &str) -> Id {
    Id::new("session", key)
}

fn origin(time: u64) -> Origin {
    Origin {
        source: "fixture".into(),
        version: time.to_string(),
        observed: time,
        from: time,
        until: None,
    }
}

fn record(key: &str, kind: Kind, text: &str, time: u64) -> Record {
    Record {
        id: id(key),
        origin: origin(time),
        kind,
        text: text.into(),
    }
}

fn link(key: &str, from: &str, relation: Relation, to: &str, time: u64) -> Link {
    Link {
        id: id(key),
        origin: origin(time),
        from: id(from),
        relation,
        to: id(to),
    }
}

fn query(question: &str) -> Query<'_> {
    Query {
        scope: "session",
        question,
        seeds: &[],
        effective_at: 10,
        known_at: 10,
        relations: &[Relation::Supports, Relation::Involves],
        budget: Budget::default(),
    }
}

fn keys<'a>(result: &spec_ai_memory::Recall<'a>) -> Vec<&'a str> {
    result
        .hits
        .iter()
        .map(|hit| hit.record.id.key.as_str())
        .collect()
}

struct Fixture {
    episode: &'static str,
    keyword: &'static str,
    alias: &'static str,
    original: &'static str,
    correction: &'static str,
}

const MAINTENANCE: Fixture = Fixture {
    episode: "Pump inspection",
    keyword: "pump",
    alias: "impeller",
    original: "Seal intact",
    correction: "Seal damaged",
};
const CALENDAR: Fixture = Fixture {
    episode: "Workshop reservation",
    keyword: "workshop",
    alias: "seminar",
    original: "Room 3",
    correction: "Room 8",
};

fn replay(f: Fixture) {
    let mut store = Memory::new("session").unwrap();
    let records = vec![
        record("event", Kind::Episode, f.episode, 1),
        record("old", Kind::Claim, f.original, 1),
    ];
    let edges = vec![link("source", "event", Relation::Supports, "old", 1)];
    store.ingest(records.clone(), edges.clone()).unwrap();
    store.ingest(records, edges).unwrap();
    assert_eq!(store.snapshot().records.len(), 2);
    let mut q = query(f.keyword);
    q.budget.hops = 0;
    assert_eq!(keys(&store.recall(&q, None).unwrap()), ["event"]);
    q.budget.hops = 1;
    let initial = store.recall(&q, None).unwrap();
    assert_eq!(keys(&initial), ["event", "old"]);
    assert_eq!(initial.hits[1].path[0].id, id("source"));
    assert_eq!(initial.bytes, f.episode.len() + f.original.len());
    assert_eq!(initial.hits[1].record.text, f.original);

    // Learned at time 5, effective from time 3.
    let mut new = record("new", Kind::Claim, f.correction, 5);
    new.origin.from = 3;
    let mut edges = vec![
        link("correction", "new", Relation::Supersedes, "old", 5),
        link("source2", "event", Relation::Supports, "new", 5),
    ];
    for edge in &mut edges {
        edge.origin.from = 3;
    }
    store.ingest(vec![new], edges).unwrap();
    let snapshot: Snapshot =
        serde_json::from_slice(&serde_json::to_vec(&store.snapshot()).unwrap()).unwrap();
    let restored = Memory::restore("session", snapshot).unwrap();
    for (effective, known, expected) in [
        (2, 10, "old"),
        (3, 4, "old"),
        (3, 5, "new"),
        (10, 10, "new"),
    ] {
        q.effective_at = effective;
        q.known_at = known;
        let answer = store.recall(&q, None).unwrap();
        assert_eq!(keys(&answer), ["event", expected]);
        assert_eq!(answer, restored.recall(&q, None).unwrap());
    }

    let alias = query(f.alias);
    let scorer = |question: &str, content: &str| {
        if question == f.alias && content == f.episode {
            0.9
        } else {
            0.0
        }
    };
    assert!(store.recall(&alias, None).unwrap().hits.is_empty());
    let answer = store.recall(&alias, Some(&scorer)).unwrap();
    assert_eq!(keys(&answer), ["event", "new"]);
    assert_eq!(answer.hits[1].record.text, f.correction);
    assert_eq!(answer.hits[0].similarity, Some(0.9));
    assert!(
        store
            .recall(&query("unrelated"), Some(&scorer))
            .unwrap()
            .hits
            .is_empty()
    );

    let mut contested = link("dispute", "old2", Relation::Contradicts, "new", 7);
    contested.origin.until = Some(9);
    store
        .ingest(
            vec![record("old2", Kind::Claim, f.original, 7)],
            vec![contested],
        )
        .unwrap();
    q.effective_at = 8;
    let result = store.recall(&q, None).unwrap();
    assert_eq!(keys(&result), ["event"]);
    assert_eq!(result.conflicts.len(), 1);
    let unrelated = Query {
        question: "unrelated",
        ..q
    };
    assert!(store.recall(&unrelated, None).unwrap().conflicts.is_empty());
    let disputed = Query {
        question: f.correction,
        ..q
    };
    let withheld = store.recall(&disputed, None).unwrap();
    assert!(withheld.hits.is_empty());
    assert_eq!(withheld.conflicts.len(), 1);
    q.effective_at = 9;
    assert_eq!(keys(&store.recall(&q, None).unwrap()), ["event", "new"]);
}

#[test]
fn equipment_maintenance_replays_the_evidence() {
    replay(MAINTENANCE);
}
#[test]
fn calendar_planning_replays_the_evidence() {
    replay(CALENDAR);
}

#[test]
fn rejects_cross_scope_and_invalid_batches_atomically() {
    let mut store = Memory::new("session").unwrap();
    let a = record("a", Kind::Claim, "a", 1);
    let mut bad = link("ab", "a", Relation::Supports, "b", 2);
    bad.to.scope = "other".into();
    assert_eq!(store.ingest(vec![a.clone()], vec![bad]), Err(Error::Scope));
    assert!(store.snapshot().records.is_empty());
    let bad = link("ab", "a", Relation::Supports, "b", 2);
    assert_eq!(
        store.ingest(vec![a.clone()], vec![bad]),
        Err(Error::InvalidLink)
    );
    assert!(store.snapshot().records.is_empty());
    store.ingest(vec![a], vec![]).unwrap();
    assert_eq!(
        store.ingest(vec![record("a", Kind::Claim, "changed", 2)], vec![]),
        Err(Error::Duplicate)
    );
    assert_eq!(store.snapshot().records[0].text, "a");
    let foreign = Id::new("other", "a");
    assert_eq!(store.delete(&foreign), Err(Error::Scope));
    let mut q = query("a");
    q.scope = "other";
    assert_eq!(store.recall(&q, None), Err(Error::Scope));
    q.scope = "session";
    q.seeds = std::slice::from_ref(&foreign);
    assert_eq!(store.recall(&q, None), Err(Error::Scope));
    assert_eq!(
        Memory::restore("other", store.snapshot()).unwrap_err(),
        Error::Scope
    );
    let mut invalid = store.snapshot();
    invalid.version = 99;
    assert_eq!(
        Memory::restore("session", invalid).unwrap_err(),
        Error::Version
    );
}

#[test]
fn bounded_directed_traversal_handles_cycles_deletion_and_utf8() {
    let mut store = Memory::new("session").unwrap();
    store
        .ingest(
            vec![
                record("a", Kind::Episode, "α", 1),
                record("b", Kind::Claim, "β", 1),
                record("c", Kind::Claim, "γ", 1),
                record("d", Kind::Claim, "δ", 1),
            ],
            vec![
                link("ab", "a", Relation::Involves, "b", 1),
                link("bc", "b", Relation::Supports, "c", 1),
                link("ca", "c", Relation::Involves, "a", 1),
                link("ad", "a", Relation::Involves, "d", 1),
            ],
        )
        .unwrap();
    let mut q = query("α");
    q.budget.hops = 10;
    q.budget.fan_out = 1;
    let answer = store.recall(&q, None).unwrap();
    assert_eq!(keys(&answer), ["a", "b", "c"]);
    assert_eq!(answer.hits[2].path.len(), 2);
    q.budget.bytes = 5;
    let result = store.recall(&q, None).unwrap();
    assert_eq!(result.bytes, 4);
    assert_eq!(result.over_budget, [&id("c")]);
    q.budget = Budget {
        candidates: 1,
        ..Budget::default()
    };
    assert_eq!(keys(&store.recall(&q, None).unwrap()), ["a"]);
    q.budget = Budget::default();
    q.relations = &[Relation::Supports];
    assert_eq!(keys(&store.recall(&q, None).unwrap()), ["a"]);
    assert!(store.delete(&id("b")).unwrap());
    assert_eq!(store.snapshot().links.len(), 2);
    assert!(store.recall(&query("β"), None).unwrap().hits.is_empty());
    assert_eq!(keys(&store.recall(&query("α"), None).unwrap()), ["a", "d"]);
}

#[test]
fn excludes_future_and_expired_content_before_scoring() {
    let mut store = Memory::new("session").unwrap();
    let mut expired = record("old", Kind::Claim, "expired", 1);
    expired.origin.until = Some(10);
    store
        .ingest(
            vec![expired, record("future", Kind::Claim, "private", 11)],
            vec![],
        )
        .unwrap();
    let q = query("");
    assert!(
        store
            .recall(&q, Some(&|_, _| panic!("ineligible record scored")))
            .unwrap()
            .hits
            .is_empty()
    );
}

#[test]
fn fuses_ranks_deterministically_and_prioritizes_explicit_seeds() {
    let mut store = Memory::new("session").unwrap();
    store
        .ingest(
            vec![
                record("z", Kind::Episode, "beta", 1),
                record("b", Kind::Episode, "alpha beta", 1),
                record("a", Kind::Episode, "alpha", 1),
            ],
            vec![],
        )
        .unwrap();
    let q = query("alpha beta");
    assert_eq!(keys(&store.recall(&q, None).unwrap()), ["b", "a", "z"]);
    let score = |_: &str, content: &str| match content {
        "beta" => 0.95,
        "alpha beta" => 0.5,
        _ => f32::NAN,
    };
    let ranked = store.recall(&q, Some(&score)).unwrap();
    assert_eq!(keys(&ranked), ["b", "z", "a"]);
    assert_eq!(ranked.hits[2].similarity, None);
    let seed = id("a");
    let explicit = Query {
        seeds: std::slice::from_ref(&seed),
        ..q
    };
    assert_eq!(
        keys(&store.recall(&explicit, Some(&score)).unwrap()),
        ["a", "b", "z"]
    );
}

#[test]
fn expired_replacement_cannot_revive_a_superseded_claim() {
    let mut store = Memory::new("session").unwrap();
    let mut replacement = record("b", Kind::Claim, "active", 2);
    replacement.origin.until = Some(3);
    store
        .ingest(
            vec![record("a", Kind::Claim, "active", 1), replacement],
            vec![link("ba", "b", Relation::Supersedes, "a", 2)],
        )
        .unwrap();
    assert!(
        store
            .recall(&query("active"), None)
            .unwrap()
            .hits
            .is_empty()
    );
    let mut snapshot = store.snapshot();
    snapshot.records.clear();
    assert_eq!(
        Memory::restore("session", snapshot).unwrap_err(),
        Error::InvalidLink
    );
}
