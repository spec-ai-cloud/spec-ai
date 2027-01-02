# spec-ai-memory

A standalone Rust library for scoped episodes, claims and the links between them.
A recall result is a temporary working view that borrows records from the store.
The crate does not execute actions, infer truth, write files or make model calls.

## Use

1. Open a `Memory` for a scope authorized by the caller. Use opaque event IDs that
   stay stable across retries. Assign new IDs for corrections.
2. Submit records and links together with `ingest`. The batch is atomic. Supply
   sanitized text and trusted source metadata. Mark contradictions and corrections
   explicitly. Similarity alone cannot establish either relation.
3. Call `recall` with a question, optional seeds, allowed outgoing relations, an
   effective time and a knowledge cutoff. A record is visible from its effective
   start up to its exclusive end, once it has been observed. Only active claims
   can conflict. A supersession link runs from the new claim to the old claim.
4. Inspect each hit's origin, evidence path and score. Disputed claims are withheld.
   Pass an optional scorer for semantic retrieval. It should return a positive
   finite score for relevant content and zero otherwise.
5. Serialize `snapshot()` with Serde if needed. Restore with the expected scope.
   Deleting a record also removes its incident links, including supersessions.
   Use a correction for historical changes. Hard deletion rewrites history and
   can expose a previously superseded claim. Remove obsolete external snapshots separately.

The retrieval baseline combines inverse-document-frequency weighted terms and optional similarity
by reciprocal rank fusion. Explicit seeds take priority. Traversal halves the
parent score per hop. Scope and time checks precede scoring. The prototype scans
eligible records on every query. Budgets limit traversal and returned text.
Context cost counts UTF-8 bytes, excluding metadata, formatting and model overhead.

## Offline checks

Run `cargo test -p spec-ai-memory`. The [integration tests](tests/memory.rs)
exercise both calendar planning and equipment maintenance with the same replay
procedure. In both fixtures lexical recall alone finds the episode, one hop adds
the claim, and a deterministic scorer handles a synonym. These fixtures check
correctness. Production retrieval quality and latency remain unmeasured.
