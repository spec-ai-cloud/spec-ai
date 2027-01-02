//! Interactive runtime guarantees shared by the monitor and protocol adapters.
use async_trait::async_trait;
use serde_json::json;
use spec_ai_next::{
    ChatMessage, GenerationParams, LlmCompletion, LlmTransport, NextAgent, NextConfig,
    ScriptedStep, ScriptedTransport, SyntheticBlinkEmbedder, ToolSpec, TransportError,
    tools::fanout::execute_jobs_tool,
};
use std::{
    fs,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tokio::time::{sleep, timeout};

fn embedder() -> Arc<SyntheticBlinkEmbedder> {
    Arc::new(SyntheticBlinkEmbedder::default())
}

#[tokio::test]
async fn restored_chat_retains_history_without_replaying_edits() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("answer.txt");
    fs::write(&path, "41").unwrap();
    let transport = Arc::new(ScriptedTransport::new(vec![
        ScriptedStep::tool_calls(vec![("file_read", json!({"path":"answer.txt"}))], 10),
        ScriptedStep::tool_calls(
            vec![(
                "file_edit",
                json!({"path":"answer.txt","old_string":"41","new_string":"42"}),
            )],
            10,
        ),
        ScriptedStep::tool_calls(
            vec![(
                "shell",
                json!({"command":"grep -q 42 answer.txt && touch verified"}),
            )],
            10,
        ),
        ScriptedStep::final_text("Changed answer to 42.", 9),
    ]));
    let mut agent = NextAgent::new(dir.path(), NextConfig::default(), embedder(), transport);
    agent
        .run_turn("Fix answer.txt and verify it.")
        .await
        .unwrap();
    assert_eq!(fs::read_to_string(&path).unwrap(), "42");
    assert!(dir.path().join("verified").exists());
    let bytes = serde_json::to_vec(&agent.session_snapshot()).unwrap();
    fs::write(&path, "43").unwrap();
    let transport = Arc::new(ScriptedTransport::new(vec![ScriptedStep::Dynamic(
        Box::new(|ctx| {
            assert!(ctx.messages.iter().any(|m| matches!(m,ChatMessage::Assistant{content,..} if content=="Changed answer to 42.")));
            Ok(LlmCompletion {
                model: "mock".into(),
                content: "42".into(),
                reasoning: None,
                tool_calls: vec![],
                finish_reason: "stop".into(),
                usage: Default::default(),
            })
        }),
    )]));
    let mut resumed = NextAgent::new(dir.path(), NextConfig::default(), embedder(), transport);
    resumed.restore_session(&serde_json::from_slice(&bytes).unwrap());
    assert_eq!(agent.session_id(), resumed.session_id());
    assert_eq!(
        resumed
            .run_turn("What did you change in answer.txt?")
            .await
            .unwrap()
            .final_response,
        "42"
    );
    assert_eq!(fs::read_to_string(path).unwrap(), "43");
}

struct Pending(tokio::sync::Semaphore);
#[async_trait]
impl LlmTransport for Pending {
    async fn complete(
        &self,
        _: &[ChatMessage],
        _: &[ToolSpec],
        _: &GenerationParams,
        _: usize,
        _: usize,
    ) -> Result<LlmCompletion, TransportError> {
        self.0.add_permits(1);
        std::future::pending().await
    }
    fn system_name(&self) -> &str {
        "pending"
    }
}

#[tokio::test]
async fn stop_interrupts_inference_and_discards_staged_worker_changes() {
    let dir = tempfile::tempdir().unwrap();
    let transport = Arc::new(Pending(tokio::sync::Semaphore::new(0)));
    let flag = Arc::new(AtomicBool::new(false));
    let args = json!({"action":"run_parallel_workers","workers":[
        {"id":"a","task":"Edit a.txt","inputs":["a.txt"]},
        {"id":"b","task":"Edit b.txt","inputs":["b.txt"]},
        {"id":"c","task":"Edit c.txt","inputs":["c.txt"]}
    ]});
    fs::write(dir.path().join("a.txt"), "original").unwrap();
    let mut cfg = NextConfig::default();
    cfg.budgets.max_parallel_workers = 2;
    let jobs = execute_jobs_tool(
        dir.path(),
        "cancel",
        &args,
        &cfg,
        "system",
        "cache",
        Arc::default(),
        "edit both files",
        embedder(),
        transport.clone(),
        Some(flag.clone()),
    );
    let stop = async {
        transport.0.acquire_many(2).await.unwrap().forget();
        assert!(
            !dir.path()
                .join(".spec-ai-next-jobs/batch-cancel/2_c")
                .exists()
        );
        fs::write(
            dir.path().join(".spec-ai-next-jobs/batch-cancel/0_a/a.txt"),
            "pending",
        )
        .unwrap();
        flag.store(true, Ordering::SeqCst);
    };
    let ((outcome, reports), ()) =
        timeout(Duration::from_secs(5), async { tokio::join!(jobs, stop) })
            .await
            .unwrap();
    assert!(!outcome.succeeded);
    assert_eq!(reports.len(), 2);
    assert!(reports.iter().all(|r| r.report.stop_reason == "cancelled"));
    assert!(
        reports
            .iter()
            .flat_map(|r| &r.artifacts)
            .any(|a| a.path == "a.txt" && !a.applied_to_parent)
    );
    assert_eq!(
        fs::read_to_string(dir.path().join("a.txt")).unwrap(),
        "original"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn stop_kills_shell_children_and_skips_remaining_calls() {
    let dir = tempfile::tempdir().unwrap();
    let transport = Arc::new(ScriptedTransport::new(vec![ScriptedStep::tool_calls(
        vec![
            (
                "shell",
                json!({"command":"(touch ready; sleep 1; touch leaked) & wait"}),
            ),
            ("file_write", json!({"path":"later","content":"unexpected"})),
        ],
        22,
    )]));
    let mut agent = NextAgent::new(dir.path(), NextConfig::default(), embedder(), transport);
    let flag = Arc::new(AtomicBool::new(false));
    agent.set_cancel_flag(Some(flag.clone()));
    let stop = async {
        while !dir.path().join("ready").exists() {
            sleep(Duration::from_millis(5)).await;
        }
        flag.store(true, Ordering::SeqCst);
    };
    let (report, ()) = timeout(Duration::from_secs(4), async {
        tokio::join!(agent.run_turn("Run the shell command"), stop)
    })
    .await
    .unwrap();
    let report = report.unwrap();
    assert_eq!(report.stop_reason, "cancelled");
    assert_eq!(report.total_usage.completion_tokens, 22);
    sleep(Duration::from_millis(1100)).await;
    for name in ["leaked", "later"] {
        assert!(!dir.path().join(name).exists());
    }
}

#[tokio::test]
async fn queued_jobs_reject_overlapping_or_oversized_batches_before_inference() {
    let dir = tempfile::tempdir().unwrap();
    let transport = Arc::new(ScriptedTransport::new(vec![]));
    let mut cfg = NextConfig::default();
    cfg.budgets.max_parallel_workers = 1;
    for (paths, reason) in [
        (vec!["a", "./a"], "disjoint"),
        (vec!["a", "b", "c"], "batch limit"),
    ] {
        let workers: Vec<_> = paths
            .iter()
            .map(|p| json!({"id":p,"task":"Update","inputs":[p]}))
            .collect();
        let (outcome, reports) = execute_jobs_tool(
            dir.path(),
            "reject",
            &json!({"action":"run_parallel_workers","workers":workers}),
            &cfg,
            "system",
            "cache",
            Arc::default(),
            "edit",
            embedder(),
            transport.clone(),
            None,
        )
        .await;
        assert!(!outcome.succeeded && outcome.output.contains(reason));
        assert!(reports.is_empty());
    }
    assert!(transport.recorded_calls().is_empty());
}
