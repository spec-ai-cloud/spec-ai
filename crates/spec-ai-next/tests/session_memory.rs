//! Compare actual outgoing message lists. Scripted token usage is not a measurement.
use spec_ai_next::{
    BlinkEmbedder, ChatMessage, ControlLoopHook, L0PerceptionOut, L1IntakeDecision, LlmCompletion,
    MemoryRoute, MemoryTrace, NextAgent, NextConfig, ScriptedStep, ScriptedTransport,
    SyntheticBlinkEmbedder, TextEmbedder, layers::PromptStructureSummary,
};
use std::sync::{Arc, Mutex, atomic::AtomicBool};

#[derive(Default)]
struct Capture(Mutex<Vec<MemoryTrace>>);
impl ControlLoopHook for Capture {
    fn on_intake(
        &self,
        _: &PromptStructureSummary,
        _: &L0PerceptionOut,
        intake: &mut L1IntakeDecision,
    ) {
        // Hold the existing history gate open in both arms.
        intake.episodic_turns_k = 4;
        intake.repo_graph_top_k = 0;
    }
    fn on_memory_recall(&self, trace: &MemoryTrace) {
        self.0.lock().unwrap().push(trace.clone());
    }
}

fn capture(out: Arc<Mutex<Vec<ChatMessage>>>) -> ScriptedStep {
    ScriptedStep::Dynamic(Box::new(move |ctx| {
        out.lock().unwrap().extend_from_slice(ctx.messages);
        Ok(LlmCompletion {
            model: ctx.params.model.clone(),
            content: "OK".into(),
            reasoning: None,
            tool_calls: vec![],
            finish_reason: "stop".into(),
            usage: Default::default(),
        })
    }))
}

async fn compare(embedder: Arc<dyn TextEmbedder>) {
    let dir = tempfile::tempdir().unwrap();
    let fixture = [
        ("Compressor serial", "XZ-903"),
        ("Calendar workshop", "Studio B"),
        ("Kettle inventory", "Stock full"),
        ("Courier pickup", "Tomorrow morning"),
    ];
    let tr = Arc::new(ScriptedTransport::new(
        fixture
            .iter()
            .map(|(_, answer)| ScriptedStep::final_text(*answer, 5))
            .collect(),
    ));
    let mut agent = NextAgent::new(
        dir.path(),
        NextConfig::default(),
        embedder.clone(),
        tr.clone(),
    );
    agent.set_hook(Some(Arc::new(Capture::default())));
    for (question, _) in fixture {
        let r = agent.run_turn(question).await.unwrap();
        assert!(r.memory.written);
    }
    assert_eq!(tr.recorded_calls().len(), fixture.len());
    let snapshot = serde_json::to_value(agent.session_snapshot()).unwrap();
    assert!(!snapshot["memory"].to_string().contains("Compressor"));
    let mut baseline = 0;
    for enabled in [false, true] {
        let mut cfg = NextConfig::default();
        cfg.control.enable_l1b_episodic = enabled;
        let out = Arc::new(Mutex::new(vec![]));
        let transport = Arc::new(ScriptedTransport::new(vec![capture(out.clone())]));
        let mut resumed = NextAgent::new(dir.path(), cfg, embedder.clone(), transport.clone());
        resumed.restore_session(&serde_json::from_value(snapshot.clone()).unwrap());
        let hook = Arc::new(Capture::default());
        resumed.set_hook(Some(hook.clone()));
        let question = "Compressor serial?";
        let report = resumed.run_turn(question).await.unwrap();
        assert_eq!(transport.recorded_calls().len(), 1);
        let messages = out.lock().unwrap();
        let size = serde_json::to_vec(&*messages).unwrap().len();
        if !enabled {
            baseline = size;
            continue;
        }
        let trace = &report.memory;
        assert!(size < baseline);
        assert_eq!(trace.indexed_turns, 4);
        assert_eq!(trace.selected.len(), 2);
        assert_eq!(trace.selected[0].route, MemoryRoute::ReplyLink);
        assert_eq!(trace.selected[1].route, MemoryRoute::Recent);
        assert_eq!(trace.selected, hook.0.lock().unwrap()[0].selected);
        assert_eq!(
            trace.selected_bytes,
            messages[1..messages.len() - 1]
                .iter()
                .map(ChatMessage::approx_bytes)
                .sum::<usize>()
        );
        let answers: Vec<_> = messages
            .iter()
            .filter_map(|m| match m {
                ChatMessage::Assistant { content, .. } => Some(content.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(answers, ["XZ-903", "Tomorrow morning"]);
        let extra = resumed.build_atif(question, &report).extra.unwrap();
        assert_eq!(extra["memory"], serde_json::to_value(trace).unwrap());
        for private in ["Compressor", "XZ-903", "Tomorrow", resumed.session_id()] {
            assert!(!extra["memory"].to_string().contains(private));
        }
        println!(
            "Serialized messages: {baseline} -> {size} bytes. History estimate: {} -> {} bytes. Recall: {} us.",
            trace.baseline_bytes, trace.selected_bytes, trace.recall_us
        );
    }
}

#[tokio::test]
async fn restored_memory_selects_evidence_without_extra_calls() {
    compare(Arc::new(SyntheticBlinkEmbedder::default())).await;
}

#[tokio::test]
#[ignore = "requires local Blink weights in SPEC_MEMORY_BLINK_DIR"]
async fn local_blink_retrieves_the_same_evidence() {
    let path = std::env::var("SPEC_MEMORY_BLINK_DIR").unwrap();
    assert!(std::path::Path::new(&path).is_dir());
    compare(Arc::new(BlinkEmbedder::load(&path, None).unwrap())).await;
}

#[tokio::test]
async fn unrelated_history_is_omitted_and_cancelled_turns_do_not_enter_memory() {
    let dir = tempfile::tempdir().unwrap();
    let tr = Arc::new(ScriptedTransport::new(
        (0..4)
            .map(|_| ScriptedStep::final_text("Acknowledged", 1))
            .collect(),
    ));
    let mut agent = NextAgent::new(
        dir.path(),
        NextConfig::default(),
        Arc::new(SyntheticBlinkEmbedder::default()),
        tr,
    );
    agent.set_hook(Some(Arc::new(Capture::default())));
    for prompt in ["oak", "birch", "maple"] {
        let report = agent.run_turn(prompt).await.unwrap();
        assert_eq!(report.memory.selected.len(), usize::from(prompt != "oak"));
    }
    let before = serde_json::to_value(agent.session_snapshot()).unwrap();
    agent.set_cancel_flag(Some(Arc::new(AtomicBool::new(true))));
    let report = agent.run_turn("cancelled").await.unwrap();
    assert!(!report.memory.written);
    let after = serde_json::to_value(agent.session_snapshot()).unwrap();
    assert_eq!(before["memory"], after["memory"]);
    assert_eq!(before["history"], after["history"]);
}

#[tokio::test]
async fn default_controller_retrieves_across_history_epochs_and_bounds_the_index() {
    let dir = tempfile::tempdir().unwrap();
    let mut steps = vec![
        ScriptedStep::final_text("Retired", 1),
        ScriptedStep::final_text("Zircon", 1),
    ];
    steps.extend((0..31).map(|_| ScriptedStep::final_text("Filler", 1)));
    let out = Arc::new(Mutex::new(Vec::new()));
    steps.push(capture(out.clone()));
    let mut agent = NextAgent::new(
        dir.path(),
        NextConfig::default(),
        Arc::new(SyntheticBlinkEmbedder::default()),
        Arc::new(ScriptedTransport::new(steps)),
    );
    agent.run_turn("Expired").await.unwrap();
    agent.run_turn("Mineral").await.unwrap();
    let mut times = vec![];
    for i in 0..31 {
        let r = agent
            .run_turn(&format!("Double-check that correction for item {i}"))
            .await
            .unwrap();
        if i == 30 {
            assert!(r.memory.evicted);
        }
        times.push(r.memory.recall_us);
    }
    times.sort_unstable();
    let r = agent
        .run_turn("Double-check that earlier Mineral choice")
        .await
        .unwrap();
    assert_eq!(r.memory.indexed_turns, 32);
    assert!(r.memory.selected_bytes <= r.memory.baseline_bytes);
    assert!(r.memory.selected.len() <= 3);
    assert!(
        r.memory.selected.iter().any(|s| s.turn == 2),
        "{:?}",
        r.memory
    );
    let wire = serde_json::to_string(&*out.lock().unwrap()).unwrap();
    assert!(wire.contains("Zircon"));
    assert!(!wire.contains("Retired"));
    println!("Growing history recall p95 {} us", times[29]);
}

#[tokio::test]
async fn failed_edits_cannot_be_reported_or_remembered_as_success() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("sample"), "before").unwrap();
    let transport = Arc::new(ScriptedTransport::new(vec![
        ScriptedStep::tool_calls(
            vec![(
                "file_edit",
                serde_json::json!({
                    "path":"sample", "old_string":"missing", "new_string":"after"
                }),
            )],
            10,
        ),
        ScriptedStep::tool_calls(
            vec![("file_read", serde_json::json!({"path":"sample"}))],
            10,
        ),
        ScriptedStep::final_text("Changed the file. All tests passed.", 10),
    ]));
    let mut agent = NextAgent::new(
        dir.path(),
        NextConfig::default(),
        Arc::new(SyntheticBlinkEmbedder::default()),
        transport,
    );
    let report = agent.run_turn("Edit sample.").await.unwrap();
    assert_eq!(report.stop_reason, "edit_failed");
    assert!(!report.completed_cleanly);
    assert!(!report.memory.written);
    assert!(!report.final_response.contains("All tests passed"));
    assert!(
        !serde_json::to_string(&agent.session_snapshot())
            .unwrap()
            .contains("All tests passed")
    );
}
