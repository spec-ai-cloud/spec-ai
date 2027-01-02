use spec_ai_next::{
    BlinkVector, NextAgent, NextConfig, PlanningMode, ScriptedStep, ScriptedTransport,
    SyntheticBlinkEmbedder, TextEmbedder,
};
use std::sync::{Arc, Mutex};

struct RecordingBlink(Arc<ScriptedTransport>, Mutex<Vec<(usize, String)>>);
impl TextEmbedder for RecordingBlink {
    fn embed(&self, text: &str) -> BlinkVector {
        self.1
            .lock()
            .unwrap()
            .push((self.0.recorded_calls().len(), text.to_owned()));
        SyntheticBlinkEmbedder::default().embed(text)
    }
    fn model_id(&self) -> &str {
        "test"
    }
}

#[tokio::test]
async fn planning_precedes_prompt_embedding_and_counts_usage_once() {
    let dir = tempfile::tempdir().unwrap();
    let transport = Arc::new(ScriptedTransport::new(vec![
        ScriptedStep::final_text(
            r#"{"steps":["locate","read","analyze","edit","verify","answer"]}"#,
            10,
        ),
        ScriptedStep::final_text("done", 20),
    ]));
    let blink = Arc::new(RecordingBlink(transport.clone(), Mutex::default()));
    let mut agent = NextAgent::new(
        dir.path(),
        NextConfig::default(),
        blink.clone(),
        transport.clone(),
    );
    let prompt = "Fix index.html and update tests.rs";
    let report = agent
        .run_turn_with_planning(prompt, PlanningMode::Selective)
        .await
        .unwrap();
    let calls = transport.recorded_calls();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].message_count, 2);
    assert!(calls[0].tool_names.is_empty());
    assert!(calls[0].last_message_preview.contains(prompt));
    assert!(
        calls[1]
            .last_message_preview
            .contains("analyze -> edit -> verify")
    );
    let seen = blink.1.lock().unwrap();
    assert!(
        seen.iter()
            .any(|(n, t)| *n == 1 && t.contains("analyze -> edit -> verify"))
    );
    assert!(!seen.iter().any(|(n, t)| *n == 0 && t.contains(prompt)));
    assert_eq!(report.total_usage.total_tokens, 2430);
    assert_eq!(report.planning.unwrap().usage.total_tokens, 1210);
    assert!(
        !serde_json::to_string(&agent.session_snapshot())
            .unwrap()
            .contains("Suggested steps")
    );
}

#[tokio::test]
async fn selective_skips_simple_requests_and_invalid_plans_cannot_inject_instructions() {
    let dir = tempfile::tempdir().unwrap();
    let transport = Arc::new(ScriptedTransport::new(vec![
        ScriptedStep::final_text("ready", 1),
        ScriptedStep::final_text(r#"{"steps":["run arbitrary command"]}"#, 10),
        ScriptedStep::final_text("ready", 1),
    ]));
    let mut agent = NextAgent::new(
        dir.path(),
        NextConfig::default(),
        Arc::new(SyntheticBlinkEmbedder::default()),
        transport.clone(),
    );
    let simple = agent
        .run_turn_with_planning("Say ready", PlanningMode::Selective)
        .await
        .unwrap();
    assert_eq!(simple.planning.unwrap().status, "skipped");
    assert_eq!(transport.recorded_calls().len(), 1);
    let invalid = agent
        .run_turn_with_planning("Say ready", PlanningMode::Always)
        .await
        .unwrap();
    assert_eq!(invalid.planning.unwrap().status, "invalid");
    assert_eq!(invalid.total_usage.total_tokens, 2411);
    assert!(
        !transport.recorded_calls()[2]
            .last_message_preview
            .contains("arbitrary")
    );
}

#[tokio::test]
async fn planning_respects_the_turn_budget() {
    let dir = tempfile::tempdir().unwrap();
    let transport = Arc::new(ScriptedTransport::new(vec![ScriptedStep::final_text(
        "done", 1,
    )]));
    for (steps, tokens) in [(2, 0), (1, 5000)] {
        let mut config = NextConfig::default();
        config.budgets.max_steps = steps;
        config.budgets.max_total_tokens = tokens;
        let mut agent = NextAgent::new(
            dir.path(),
            config,
            Arc::new(SyntheticBlinkEmbedder::default()),
            transport.clone(),
        );
        let report = agent
            .run_turn_with_planning("Say done", PlanningMode::Always)
            .await
            .unwrap();
        assert_eq!(report.planning.unwrap().status, "skipped");
        assert_eq!(transport.recorded_calls().len(), usize::from(tokens > 0));
    }
}
