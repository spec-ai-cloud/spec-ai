//! Dedicated process so concurrent tests cannot change tracing callsite interest.
use spec_ai_next::{
    NextAgent, NextConfig, ScriptedStep, ScriptedTransport, SyntheticBlinkEmbedder,
};
use std::sync::Arc;

#[tokio::test]
async fn emits_content_free_memory_spans_and_reads_legacy_sessions() {
    use tracing_subscriber::fmt::format::FmtSpan;
    let log = tempfile::NamedTempFile::new().unwrap();
    let logs = log.reopen().unwrap();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_span_events(FmtSpan::CLOSE)
        .with_writer(logs)
        .finish();
    let dir = tempfile::tempdir().unwrap();
    let mut agent = NextAgent::new(
        dir.path(),
        NextConfig::default(),
        Arc::new(SyntheticBlinkEmbedder::default()),
        Arc::new(ScriptedTransport::new(vec![ScriptedStep::final_text(
            "confidential_answer",
            1,
        )])),
    );
    let mut snapshot = serde_json::to_value(agent.session_snapshot()).unwrap();
    snapshot.as_object_mut().unwrap().remove("memory");
    agent.restore_session(&serde_json::from_value(snapshot).unwrap());
    let _guard = tracing::subscriber::set_default(subscriber);
    agent.run_turn("confidential_question").await.unwrap();
    let output = std::fs::read_to_string(log.path()).unwrap();
    let spans = output
        .lines()
        .filter(|line| line.contains("spec_ai.memory."))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(spans.contains("spec_ai.memory.recall"), "{output}");
    assert!(spans.contains("spec_ai.memory.write"));
    assert!(spans.contains("written=true"));
    assert!(spans.contains("indexed_turns=0"));
    assert!(!spans.contains("confidential"));
}
