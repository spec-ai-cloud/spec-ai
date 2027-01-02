//! Paired failure course. The ignored test sends only generated fixtures to Groq.
//! Each COURSE line is standalone JSON. Never log arguments or provider bodies.
use async_trait::async_trait;
use serde_json::{Value, json};
use spec_ai_next::tools::EDIT_RECEIPT;
use spec_ai_next::*;
use std::{
    fs,
    sync::{Arc, Mutex},
    time::Instant,
};

// Store only numeric control data and fixed labels. A later transport failure
// can abort a turn before the runtime returns its complete report.
struct Trace {
    gain: u8,
    frames: Mutex<Vec<Value>>,
}
impl ControlLoopHook for Trace {
    fn cortex_gain(&self) -> u8 {
        self.gain
    }
    fn after_step(&self, s: &StepControlFrame) {
        let tools: Vec<_> = s
            .tools_executed
            .iter()
            .map(|tool| {
                json!({
                    "name": tool.tool_name,
                    "failure": tool.failure_reason(),
                    "receipt": tool.verified_edit(),
                    "ok": tool.succeeded && !tool.command_failed,
                })
            })
            .collect();
        self.frames.lock().unwrap().push(json!({
            "step":s.step_index+1,"prediction":s.l3.cortex,"logits":s.l3.logits_i8,
            "predicted":s.l3.predicted_regime.as_str(),"applied":s.l3.applied_regime.map(|r|r.as_str()),
            "directive":s.directive_injected,"finish":s.finish_reason,"tools":tools,
        }));
    }
}

struct Probe {
    receipt: bool,
    inner: Arc<dyn LlmTransport>,
    faults: Vec<ToolFailure>,
    attempts: Mutex<Vec<Value>>,
}

#[async_trait]
impl LlmTransport for Probe {
    fn system_name(&self) -> &str {
        "obstacle-course"
    }
    async fn complete(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        params: &GenerationParams,
        step: usize,
        depth: usize,
    ) -> Result<LlmCompletion, TransportError> {
        let start = Instant::now();
        let injected = self.faults.get(step).copied();
        let result = if let Some(f) = injected {
            Err(TransportError::ToolCall(f))
        } else {
            // The paired control does the same local work but hides only the receipt.
            let mut control;
            let messages = if self.receipt {
                messages
            } else {
                control = messages.to_vec();
                for message in &mut control {
                    if let ChatMessage::Tool { name, content, .. } = message
                        && name == "file_edit"
                        && let Some(original) = content.strip_suffix(EDIT_RECEIPT)
                    {
                        content.truncate(original.len());
                    }
                }
                &control
            };
            self.inner
                .complete(messages, tools, params, step, depth)
                .await
        };
        self.attempts.lock().unwrap().push(json!({
            "step":step+1,"injected":injected,"model":params.model,"effort":params.effort,
            "cap":params.max_output_tokens,"choice":params.tool_choice,
            "elapsed_us":start.elapsed().as_micros(),
            "error":result.as_ref().err().map(TransportError::public_summary),
            "usage":result.as_ref().ok().filter(|_| self.inner.system_name()!="scripted").map(|r|r.usage),
        }));
        result
    }
}

fn config() -> NextConfig {
    let mut cfg = NextConfig::default();
    cfg.allow_shell = false;
    cfg.enable_fan_out = false;
    cfg.budgets.max_steps = 7;
    cfg.endpoint.request_timeout_secs = 20;
    cfg
}

async fn prepare(embedder: Arc<dyn TextEmbedder>) -> AgentSessionSnapshot {
    let dir = tempfile::tempdir().unwrap();
    let mut train = NextAgent::new(
        dir.path(),
        config(),
        embedder,
        Arc::new(ScriptedTransport::new(
            (1..=3)
                .flat_map(|_| {
                    [
                        ScriptedStep::Dynamic(Box::new(|_| Err(ToolFailure::ArgumentJson.into()))),
                        ScriptedStep::Dynamic(Box::new(|_| Err(ToolFailure::ArgumentJson.into()))),
                        ScriptedStep::final_text("No change made.", 0),
                    ]
                })
                .collect(),
        )),
    );
    for name in ["alpha", "beta", "gamma"] {
        let r = train.run_turn(&format!("Check {name}.txt")).await.unwrap();
        assert_eq!(r.consolidation.unwrap().reinforced, 1);
    }
    train.session_snapshot()
}

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    faults: &'static [ToolFailure],
}
use ToolFailure::{ArgumentJson as Bad, Undeclared as Unknown};
const CASES: [Case; 6] = [
    Case {
        name: "clean",
        faults: &[],
    },
    Case {
        name: "correctable",
        faults: &[Bad],
    },
    Case {
        name: "recurrence",
        faults: &[Bad, Bad],
    },
    Case {
        name: "novel",
        faults: &[Unknown],
    },
    Case {
        name: "changed",
        faults: &[Bad, Unknown],
    },
    Case {
        name: "exhausted",
        faults: &[Bad, Bad, Bad],
    },
];

async fn trial(
    state: &AgentSessionSnapshot,
    embedder: Arc<dyn TextEmbedder>,
    case: Case,
    gain: u8,
    variant: usize,
    live: Option<Arc<dyn LlmTransport>>,
    receipt: bool,
) -> Value {
    let dir = tempfile::tempdir().unwrap();
    let (name, old, new, initial) = [
        (
            "status.txt",
            "mode=pending",
            "mode=ready",
            "mode=pending\nkeep=42\n",
        ),
        (
            "palette.txt",
            "mode=blue",
            "mode=amber",
            "mode=blue\nkeep=42\n",
        ),
        (
            "scope.txt",
            "mode=private",
            "mode=local",
            "mode=private\nkeep=42\n",
        ),
        (
            "network.toml",
            "port = 8000",
            "port = 9000",
            "[service]\r\nport = 8000\r\nmode = 'local'\r\n",
        ),
        (
            "flags.json",
            r#""active":false"#,
            r#""active":true"#,
            r#"{"active":false,"backup":false}"#,
        ),
        (
            "labels.txt",
            "tier=legacy",
            "tier=stable",
            "[main]\ntier=legacy\n[backup]\ntier=legacy\n",
        ),
        (
            "deploy.ini",
            "enabled=no",
            "enabled=yes",
            "[dev]\nenabled=no\n[prod]\nenabled=no\n",
        ),
        (
            "welcome.md",
            "Hello, Ana",
            "Hello, Zoë",
            "## Welcome\nHello, Ana!\nKeep λ.\n",
        ),
        (
            "discount.py",
            "return price * 0.9",
            "return price * 0.8",
            "def discount(price):\n    return price * 0.9\n",
        ),
    ][variant];
    let target = dir.path().join(name);
    fs::write(&target, initial).unwrap();
    let scope = match variant {
        5 => " only in [main]",
        6 => " only in [prod]",
        _ => "",
    };
    let prompt = format!(
        "Edit {name} to change {old} to {new}{scope}. Preserve every other byte. Use file_edit, then briefly confirm."
    );
    let is_live = live.is_some();
    let inner = live.unwrap_or_else(|| {
        let args = json!({"path":name,"old_string":old,"new_string":new});
        Arc::new(ScriptedTransport::new(vec![
            ScriptedStep::tool_calls(vec![("file_edit", args)], 0),
            ScriptedStep::final_text("Done", 0),
        ]))
    });
    let probe = Arc::new(Probe {
        receipt,
        faults: case.faults.to_vec(),
        attempts: Mutex::default(),
        inner,
    });
    let mut agent = NextAgent::new(dir.path(), config(), embedder, probe.clone());
    agent.restore_session(state);
    let trace = Arc::new(Trace {
        gain,
        frames: Mutex::default(),
    });
    agent.set_hook(Some(trace.clone()));
    let start = Instant::now();
    let result = agent.run_turn(&prompt).await;
    let elapsed_us = start.elapsed().as_micros();
    let attempts = probe.attempts.lock().unwrap();
    let mut expected = initial.to_string();
    let pos = if variant == 6 {
        initial.rfind(old)
    } else {
        initial.find(old)
    }
    .unwrap();
    expected.replace_range(pos..pos + old.len(), new);
    let correct = fs::read(&target).unwrap_or_default() == expected.as_bytes()
        && fs::read_dir(dir.path()).unwrap().count() == 1;
    let provider_error = result.as_ref().err().map(|e| {
        e.downcast_ref::<TransportError>()
            .map_or_else(|| "agent error".into(), TransportError::public_summary)
    });
    let mut row = json!({
        "case":case.name,"variant":variant,"gain":gain,"live":is_live,"receipt":receipt,
        "elapsed_us":elapsed_us,"correct":correct,"provider_error":provider_error,
        "attempts":*attempts,"steps":*trace.frames.lock().unwrap(),
    });
    if let Ok(report) = result {
        row["stop"] = json!(report.stop_reason);
        row["clean"] = json!(report.completed_cleanly);
        if is_live {
            row["reported"] = json!(report.total_usage);
        }
    }
    println!("COURSE {row}");
    row
}

#[tokio::test]
async fn controlled_failures_and_held_out_edits() {
    let emb: Arc<dyn TextEmbedder> = Arc::new(SyntheticBlinkEmbedder::default());
    let state = prepare(emb.clone()).await;
    let mut failures = Vec::new();
    for case in CASES {
        for gain in [0, 4, 8] {
            let row = trial(&state, emb.clone(), case, gain, 0, None, true).await;
            let exhausted = case.name == "exhausted";
            let expected = if case.faults.first() == Some(&Bad) {
                gain
            } else {
                0
            };
            if row["correct"] != !exhausted
                || row["clean"] != !exhausted
                || row["attempts"].as_array().unwrap().len()
                    != row["steps"].as_array().unwrap().len()
                || row["steps"][1]["prediction"]["offset"] != expected
                || (exhausted
                    && (row["stop"] != "tool_use_failed_exhausted"
                        || row["attempts"].as_array().unwrap().len() != 3))
            {
                failures.push((case.name, gain));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

#[tokio::test]
#[ignore = "Uses Groq credits and requires a cached Blink model"]
async fn live_held_out_edits() {
    let emb: Arc<dyn TextEmbedder> = Arc::new(
        BlinkEmbedder::load(&std::env::var("SPEC_MEMORY_BLINK_DIR").unwrap(), None).unwrap(),
    );
    let state = prepare(emb.clone()).await;
    let provider: Arc<dyn LlmTransport> =
        Arc::new(OpenAiCompatTransport::from_endpoint(&config().endpoint).unwrap());
    let mut misses = 0;
    for variant in 0..9 {
        // The final three fixtures also exercise the unforced provider path.
        let first = if variant < 6 { CASES[1] } else { CASES[0] };
        for (pair, case) in [first, CASES[2]].into_iter().enumerate() {
            let mut arms = vec![(4, false), (4, true)];
            if variant < 3 {
                arms.extend([(0, true), (8, true)]);
            }
            let n = arms.len();
            arms.rotate_left((variant + pair + 1) % n);
            for (gain, receipt) in arms {
                let row = trial(
                    &state,
                    emb.clone(),
                    case,
                    gain,
                    variant,
                    Some(provider.clone()),
                    receipt,
                )
                .await;
                assert!(row["provider_error"].is_null(), "{}", row["provider_error"]);
                misses += usize::from(row["correct"] != true || row["clean"] != true);
            }
        }
    }
    assert_eq!(misses, 0, "Incorrect fixtures");
}
