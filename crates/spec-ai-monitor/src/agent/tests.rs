use super::*;
use crate::tests::http_raw;
use spec_ai_next::{ScriptedStep, ScriptedTransport, SyntheticBlinkEmbedder};
use std::time::Duration;

fn config(root: &Path) -> Config {
    Config {
        agent: Settings {
            blink_model: "test".into(),
        },
        workspaces: vec![Workspace {
            id: "dev".into(),
            name: "Project".into(),
            path: root.into(),
        }],
        models: vec![Model {
            id: "test".into(),
            name: "Example".into(),
            model: "coder".into(),
            scout_model: "scout".into(),
            base_url: "https://example.org/v1".into(),
            api_key_env: "SPEC_AI_TEST_UNSET_KEY".into(),
        }],
    }
}
fn load(root: &Path, addr: SocketAddr, config: Config) -> Arc<AgentService> {
    let service =
        AgentService::open_dir(addr, AppState::new("offline".into()), root.join("sessions"))
            .unwrap();
    service.configure(config).unwrap();
    service
}

#[tokio::test]
async fn first_prompt_uses_current_workspace_without_saving_settings() {
    let dir = tempfile::tempdir().unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let service =
        AgentService::open_dir(addr, AppState::new("offline".into()), dir.path().into()).unwrap();
    let defaults = service.config();
    let (workspace, model, _) = defaults.resolve("default", "groq").unwrap();
    assert_eq!(
        workspace.path,
        std::env::current_dir().unwrap().canonicalize().unwrap()
    );
    assert_eq!(model.api_key_env, "GROQ_API_KEY");
    assert_eq!(model.model, NextConfig::default().routes.coder);
    // Supply a deterministic credential source for CI and keep inference offline.
    drop(defaults);
    {
        let mut cfg = service.config.lock().unwrap();
        Arc::get_mut(&mut cfg).unwrap().models[0].api_key_env = "PATH".into();
    }
    let router = crate::build_router(service.dashboard.clone(), Some(service.clone()));
    let server = tokio::spawn(async move {
        let _ = topcoat::serve(listener, router).await;
    });
    let post = |path: &str, body: &str| {
        format!(
            "POST /agent/sessions{path} HTTP/1.1\r\nHost: {addr}\r\nX-Agent-Key: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            service.key,
            body.len()
        )
    };
    let (status, _, body) =
        http_raw(addr, &post("", r#"{"workspace":"default","model":"groq"}"#)).await;
    assert_eq!(status, 200);
    let id: Uuid =
        serde_json::from_value(serde_json::from_str::<Value>(&body).unwrap()["id"].clone())
            .unwrap();
    let agent = NextAgent::new(
        dir.path(),
        NextConfig::default(),
        Arc::new(SyntheticBlinkEmbedder::default()),
        Arc::new(ScriptedTransport::new(vec![ScriptedStep::final_text(
            "Ready", 1,
        )])),
    );
    service.sessions.lock().unwrap().cached = Some((id, Box::new(agent)));
    let mut rx = service.changes.subscribe();
    let (status, _, _) = http_raw(
        addr,
        &post(&format!("/{id}/prompt"), r#"{"prompt":"hello"}"#),
    )
    .await;
    assert_eq!(status, 200);
    tokio::time::timeout(Duration::from_secs(5), async {
        while service.sessions.lock().unwrap().active.is_some() {
            rx.changed().await.unwrap();
        }
    })
    .await
    .unwrap();
    assert_eq!(
        service.sessions.lock().unwrap().records[&id].turns[0].answer,
        "Ready"
    );
    {
        let sessions = service.sessions.lock().unwrap();
        let memory = &sessions.records[&id].turns[0].spans[0].attributes[MEMORY_TRACE];
        assert_eq!(memory["written"], true);
        assert_eq!(memory["indexed_turns"], 0);
        assert!(!memory.to_string().contains("Ready"));
        let attrs = &sessions.records[&id].turns[0].spans[1].attributes;
        assert_eq!(attrs["spec_ai.context.bytes"]["prompt"], 5);
        assert_eq!(attrs["gen_ai.usage.input_tokens"], 1200);
        assert_eq!(attrs["gen_ai.usage.cached_tokens"], 900);
        assert!(!attrs.contains_key("gen_ai.usage.reasoning_tokens"));
    }
    assert!(!dir.path().join("settings.json").exists());
    server.abort();
}

#[test]
fn rejects_public_listener_and_invalid_workspaces() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    assert!(
        AgentService::open_dir(
            "0.0.0.0:4000".parse().unwrap(),
            AppState::new("offline".into()),
            root.into()
        )
        .is_err()
    );
    assert!(config(&root.join("absent")).validate().is_err());
    let mut c = config(root);
    c.workspaces.push(config(root).workspaces.remove(0));
    assert!(c.validate().is_err());
}

#[tokio::test]
async fn authenticated_routes_enforce_origin_bindings_and_deletion() {
    let dir = tempfile::tempdir().unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let service = load(dir.path(), addr, config(dir.path()));
    let router = crate::build_router(service.dashboard.clone(), Some(service.clone()));
    let server = tokio::spawn(async move {
        let _ = topcoat::serve(listener, router).await;
    });
    let key = &service.key;
    for (host, extra) in [
        (addr.to_string(), String::new()),
        ("example.org".into(), format!("X-Agent-Key: {key}\r\n")),
        (
            addr.to_string(),
            format!("X-Agent-Key: {key}\r\nOrigin: https://example.org\r\n"),
        ),
    ] {
        let request = format!(
            "GET /agent/config HTTP/1.1\r\nHost: {host}\r\n{extra}Connection: close\r\n\r\n"
        );
        assert_eq!(http_raw(addr, &request).await.0, 403);
    }
    let request = |method: &str, path: &str, data: &str| {
        format!(
            "{method} /agent/{path} HTTP/1.1\r\nHost: {addr}\r\nOrigin: http://{addr}\r\nX-Agent-Key: {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{data}",
            data.len()
        )
    };
    let (_, _, body) = http_raw(addr, &request("GET", "config", "")).await;
    assert!(
        body.contains("Project") && !body.contains("api_key_env") && !body.contains("example.org")
    );
    let settings = serde_json::to_string(&config(dir.path())).unwrap();
    for method in ["GET", "POST"] {
        let body = if method == "POST" {
            settings.as_str()
        } else {
            ""
        };
        let denied = request(method, "settings", body).replace(key, "wrong-key");
        assert_eq!(http_raw(addr, &denied).await.0, 403);
    }
    let mut changed = config(dir.path());
    changed.models[0].name = "Edited model".into();
    let save = request(
        "POST",
        "settings",
        &serde_json::to_string(&changed).unwrap(),
    );
    assert_eq!(http_raw(addr, &save).await.0, 200);
    let (_, _, saved) = http_raw(addr, &request("GET", "settings", "")).await;
    assert!(saved.contains("Edited model"));
    let invalid = request(
        "POST",
        "settings",
        &settings.replace("https://example.org/v1", "file:///invalid"),
    );
    assert_eq!(http_raw(addr, &invalid).await.0, 400);
    let restarted =
        AgentService::open_dir(addr, AppState::new("offline".into()), service.dir.clone()).unwrap();
    assert_eq!(restarted.config().models[0].name, "Edited model");
    assert!(restarted.sessions.lock().unwrap().records.is_empty());
    let create = |w: &str| {
        request(
            "POST",
            "sessions",
            &json!({"workspace":w,"model":"test"}).to_string(),
        )
    };
    assert_eq!(http_raw(addr, &create("../")).await.0, 400);
    let (status, _, body) = http_raw(addr, &create("dev")).await;
    assert_eq!(status, 200);
    let id = serde_json::from_str::<Value>(&body).unwrap()["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let path = format!("sessions/{id}");
    let tune = |gain| {
        request(
            "POST",
            &format!("{path}/cortex"),
            &json!({"gain":gain}).to_string(),
        )
    };
    assert_eq!(http_raw(addr, &tune(9)).await.0, 400);
    assert_eq!(http_raw(addr, &tune(6)).await.0, 200);
    let (_, _, body) = http_raw(addr, &request("GET", &path, "")).await;
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["cortex_gain"],
        6
    );
    let (status, _, body) = http_raw(
        addr,
        &request("POST", &format!("{path}/prompt"), r#"{"prompt":"hello"}"#),
    )
    .await;
    assert_eq!(status, 400);
    assert!(body.contains("SPEC_AI_TEST_UNSET_KEY"));
    assert_eq!(http_raw(addr, &request("DELETE", &path, "")).await.0, 200);
    assert_eq!(http_raw(addr, &request("GET", &path, "")).await.0, 404);
    assert!(!service.dir.join(format!("{id}.json")).exists());
    server.abort();
}

#[tokio::test]
async fn scripted_turn_persists_and_restarts_with_read_only_history_and_saved_trace() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let addr = "127.0.0.1:4000".parse().unwrap();
    let mut c = config(root);
    // Use an existing environment variable to satisfy the presence check without changing process state.
    c.models[0].api_key_env = "PATH".into();
    let service = load(root, addr, c);
    let id = Uuid::new_v4();
    let record = Record {
        version: 1,
        id,
        workspace: "dev".into(),
        model: "test".into(),
        binding: service.config().resolve("dev", "test").unwrap().2,
        updated: now(),
        turns: vec![],
        cortex_gain: default_gain(),
        snapshot: None,
    };
    let scripted = ScriptedTransport::new(vec![
        ScriptedStep::tool_calls(vec![("file_read", json!({"path":"sample.txt"}))], 9),
        ScriptedStep::final_text("Read the sample.", 4),
    ]);
    fs::write(root.join("sample.txt"), "private tool output").unwrap();
    let agent = NextAgent::new(
        root,
        NextConfig::default(),
        Arc::new(SyntheticBlinkEmbedder::default()),
        Arc::new(scripted),
    );
    {
        let mut sessions = service.sessions.lock().unwrap();
        sessions.records.insert(id, record);
        sessions.cached = Some((id, Box::new(agent)));
    }
    let mut rx = service.changes.subscribe();
    service
        .start(id, "Read sample.txt".into(), Default::default())
        .unwrap();
    assert!(
        service
            .start(id, "busy".into(), Default::default())
            .is_err()
    );
    assert!(service.configure(config(root)).is_err());
    tokio::time::timeout(Duration::from_secs(5), async {
        while service.sessions.lock().unwrap().active.is_some() {
            rx.changed().await.unwrap();
        }
    })
    .await
    .unwrap();
    let path = service.dir.join(format!("{id}.json"));
    let data = fs::read_to_string(&path).unwrap();
    assert!(!data.contains("private tool output"));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            fs::metadata(path).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }
    let mut record: Record = serde_json::from_str(&data).unwrap();
    assert!(record.snapshot.is_some());
    let events = record.turns[0].spans[0].attributes[neural::EVENTS]
        .as_array()
        .unwrap();
    assert_eq!(
        events
            .iter()
            .map(|e| e["kind"].as_str().unwrap())
            .collect::<Vec<_>>(),
        [
            "Intake",
            "Policy",
            "Tool gate",
            "Step end",
            "Policy",
            "Step end",
            "Episode"
        ]
    );
    assert_eq!(events[1]["latent"].as_array().unwrap().len(), 8);
    assert_eq!(events[1]["hidden"].as_array().unwrap().len(), 16);
    assert_eq!(events[1]["probs"].as_array().unwrap().len(), 5);
    assert_eq!(events[2]["gate"], "Allow");
    assert!(events[1]["trunc"].is_number());
    let feedback = &events[3]["feedback"];
    assert_eq!(feedback["stall_target"], 0.125);
    assert!(feedback["surprise"].is_number());
    assert!(feedback["parameter_delta"].is_number());
    assert!(events[5]["feedback"].is_null());
    assert_eq!(events[4]["step"], 2);
    assert_eq!(events[6]["reward"], 1.0);
    assert!(!events[6]["changes"].as_array().unwrap().is_empty());
    assert!(
        !serde_json::to_string(events)
            .unwrap()
            .contains("sample.txt")
    );
    assert!(
        !service.dashboard.snapshot().logs[0]
            .attributes
            .contains_key(neural::EVENTS)
    );
    assert_eq!(record.turns[0].answer, "Read the sample.");
    assert!(
        record.turns[0]
            .spans
            .iter()
            .any(|s| s.name == "agent.tool.request" && s.attributes["tool_name"] == "file_read")
    );
    service
        .start(id, "Interrupt this follow-up".into(), Default::default())
        .unwrap();
    tokio::time::timeout(Duration::from_secs(5), service.shutdown())
        .await
        .unwrap();
    assert!(
        service
            .start(id, "Too late".into(), Default::default())
            .is_err()
    );
    record =
        serde_json::from_slice(&fs::read(service.dir.join(format!("{id}.json"))).unwrap()).unwrap();
    assert_eq!(record.turns[1].status, "interrupted");
    // Simulate an abrupt process exit after saving a prompt but before its result.
    record.turns.push(Turn::new("unfinished".into()));
    record.save(&service.dir).unwrap();
    let mut c = config(root);
    c.models[0].model = "changed".into();
    let restarted = load(root, addr, c);
    assert_ne!(service.key, restarted.key);
    let sessions = restarted.sessions.lock().unwrap();
    let saved = &sessions.records[&id];
    assert_eq!(
        saved.turns[0].spans[0].attributes[MEMORY_TRACE]["written"],
        true
    );
    assert!(
        !service.dashboard.snapshot().logs[0]
            .attributes
            .contains_key(MEMORY_TRACE)
    );
    assert!(!restarted.available(saved));
    assert_eq!(saved.turns[2].status, "interrupted");
    restarted.dashboard.toggle_running();
    restarted.dashboard.clear();
    restarted
        .dashboard
        .restore_trace(saved.turns[0].spans.clone());
    assert_eq!(restarted.dashboard.snapshot().traces.len(), 1);
}

#[test]
fn failed_turn_publishes_safe_diagnostics_without_a_relay() {
    let dashboard = AppState::new("offline".into());
    let mut turn = Turn::new("private prompt".into());
    turn.answer = spec_ai_next::TransportError::Http {
        status: 401,
        message: "private provider response".into(),
    }
    .public_summary();
    turn.finish("error");
    turn.publish_outcome(&dashboard);
    let snap = dashboard.snapshot();
    assert_eq!(snap.traces.len(), 1);
    assert_eq!(snap.logs[0].trace_id, snap.traces[0].id);
    assert!(snap.logs[0].msg.contains("401"));
    assert!(!snap.logs[0].msg.contains("private"));
    assert_eq!(snap.metrics.len(), 2);
}

#[test]
fn context_counts_only_visible_request_content_and_separates_the_current_prompt() {
    use spec_ai_next::{ReasoningEffort, ToolChoicePolicy};
    let params = GenerationParams {
        model: "test".into(),
        effort: ReasoningEffort::Low,
        temperature: 0.,
        max_output_tokens: 128,
        tool_choice: ToolChoicePolicy::Auto,
        send_reasoning_effort: false,
        prompt_cache_key: None,
    };
    let messages = [
        ChatMessage::System {
            content: "sys".into(),
        },
        ChatMessage::User {
            content: "hi".into(),
        },
        ChatMessage::Assistant {
            content: "hey".into(),
            reasoning: Some("excluded".repeat(100)),
            tool_calls: vec![],
        },
        ChatMessage::User {
            content: "graph\nhi".into(),
        },
        ChatMessage::Assistant {
            content: String::new(),
            reasoning: None,
            tool_calls: vec![ToolCallSpec {
                id: "1".into(),
                name: "read".into(),
                arguments: json!({}),
            }],
        },
        ChatMessage::Tool {
            tool_call_id: "1".into(),
            name: "read".into(),
            content: "file".into(),
        },
        ChatMessage::User {
            content: "hint".into(),
        },
    ];
    let tools = [ToolSpec {
        name: "read".into(),
        description: "Read file".into(),
        parameters: json!({}),
    }];
    let sizes = context_bytes(&params, &messages, &tools, 3, "hi");
    assert_eq!(sizes["system"], 3);
    assert_eq!(sizes["prompt"], 2);
    assert_eq!(sizes["history"], 5);
    assert_eq!(sizes["context"], 10);
    assert_eq!(sizes["results"], 4);
    assert!(sizes["assistant"] > 0);
    assert!(sizes["schemas"] > 0);
}
