use crate::model::{AppState, LogEntry, Metric, Span};
use anyhow::{Context, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use spec_ai_next::{
    AgentSessionSnapshot, BlinkEmbedder, ChatMessage, ControlLoopHook, GenerationParams,
    ModelTierRoutes, NextAgent, NextConfig, OpenAiCompatTransport, TokenCounts, ToolCallSpec,
    ToolGateVerdict, ToolSpec, tools::ToolExecOutcome,
};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    io::Write,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};
use tokio::sync::watch;
use uuid::Uuid;

pub(crate) const MEMORY_TRACE: &str = "spec_ai.memory";
mod neural;
mod routes;
pub use routes::page_token;
pub type Service = Option<Arc<AgentService>>;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    agent: Settings,
    workspaces: Vec<Workspace>,
    models: Vec<Model>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    blink_model: String,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Workspace {
    id: String,
    name: String,
    path: PathBuf,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Model {
    id: String,
    name: String,
    model: String,
    scout_model: String,
    base_url: String,
    api_key_env: String,
}

impl Config {
    fn for_current_workspace() -> anyhow::Result<Self> {
        let path = std::env::current_dir()?;
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("Workspace")
            .to_owned();
        let cfg = NextConfig::default();
        Ok(Self {
            agent: Settings {
                blink_model: cfg.blink_model,
            },
            workspaces: vec![Workspace {
                id: "default".into(),
                name,
                path,
            }],
            models: vec![Model {
                id: "groq".into(),
                name: "Groq".into(),
                model: cfg.routes.coder,
                scout_model: cfg.routes.scout,
                base_url: cfg.endpoint.base_url,
                api_key_env: cfg.endpoint.api_key_env,
            }],
        })
    }
    fn validate(&mut self) -> anyhow::Result<()> {
        ensure!(
            !self.agent.blink_model.trim().is_empty(),
            "Missing blink_model"
        );
        ensure!(
            !self.workspaces.is_empty() && !self.models.is_empty(),
            "Configure workspaces and models"
        );
        let mut ids = HashSet::new();
        for w in &mut self.workspaces {
            ensure!(
                ids.insert(&w.id) && !w.id.trim().is_empty() && !w.name.trim().is_empty(),
                "Invalid or duplicate workspace"
            );
            ensure!(
                w.path.is_absolute() && w.path.is_dir(),
                "Invalid workspace path for {}",
                w.id
            );
            w.path = w.path.canonicalize()?;
        }
        let mut ids = HashSet::new();
        for m in &self.models {
            let url = url::Url::parse(&m.base_url)?;
            ensure!(
                ids.insert(&m.id)
                    && [&m.id, &m.name, &m.model, &m.scout_model, &m.api_key_env]
                        .iter()
                        .all(|v| !v.trim().is_empty())
                    && m.api_key_env
                        .bytes()
                        .all(|c| c.is_ascii_alphanumeric() || c == b'_')
                    && url.username().is_empty()
                    && url.password().is_none()
                    && url.query().is_none()
                    && url.fragment().is_none()
                    && (url.scheme() == "https"
                        || (url.scheme() == "http"
                            && matches!(
                                url.host_str(),
                                Some("localhost" | "127.0.0.1" | "[::1]")
                            ))),
                "Invalid or duplicate model {}",
                m.id
            );
        }
        Ok(())
    }
    fn resolve(&self, w: &str, m: &str) -> Option<(&Workspace, &Model, String)> {
        let w = self.workspaces.iter().find(|x| x.id == w)?;
        let m = self.models.iter().find(|x| x.id == m)?;
        let binding = json!([
            w.path,
            m.base_url,
            m.model,
            m.scout_model,
            self.agent.blink_model
        ]);
        Some((
            w,
            m,
            blake3::hash(binding.to_string().as_bytes())
                .to_hex()
                .to_string(),
        ))
    }
    fn sanitized_snapshot(&self, agent: &NextAgent) -> Option<AgentSessionSnapshot> {
        // History and learned verification commands can contain echoed environment values.
        let mut data = serde_json::to_value(agent.session_snapshot()).ok()?;
        self.scrub(&mut data);
        serde_json::from_value(data).ok()
    }
    fn scrub(&self, data: &mut Value) {
        match data {
            Value::String(s) => *s = self.redact(std::mem::take(s)),
            Value::Array(a) => a.iter_mut().for_each(|v| self.scrub(v)),
            Value::Object(o) => o.values_mut().for_each(|v| self.scrub(v)),
            _ => {},
        }
    }
    fn redact(&self, mut text: String) -> String {
        for model in &self.models {
            if let Ok(key) = std::env::var(&model.api_key_env)
                && !key.is_empty()
            {
                text = text.replace(&key, "[redacted]");
            }
        }
        text
    }
}

fn default_gain() -> u8 {
    spec_ai_next::neocortex::DEFAULT_GAIN
}

#[derive(Serialize, Deserialize)]
struct Record {
    #[serde(default = "default_gain")]
    cortex_gain: u8,
    version: u32,
    id: Uuid,
    workspace: String,
    model: String,
    binding: String,
    updated: i64,
    turns: Vec<Turn>,
    snapshot: Option<AgentSessionSnapshot>,
}
#[derive(Serialize, Deserialize)]
struct Turn {
    prompt: String,
    answer: String,
    status: String,
    usage: TokenCounts,
    files: Vec<String>,
    spans: Vec<Span>,
}

fn now() -> i64 {
    chrono::Utc::now().timestamp_millis()
}
fn span(trace: &str, parent: &str, name: &str) -> Span {
    Span {
        trace_id: trace.into(),
        id: Uuid::new_v4().simple().to_string()[..16].into(),
        parent_id: parent.into(),
        name: name.into(),
        service: "spec-ai-next".into(),
        scope: "monitor".into(),
        start: now() as f64,
        duration: 0.,
        outcome: "running".into(),
        attributes: BTreeMap::new(),
    }
}
fn finish_span(s: &mut Span, status: &str) {
    s.duration = (now() as f64 - s.start).max(0.1);
    s.outcome = status.into();
}
impl Turn {
    fn new(prompt: String) -> Self {
        Self {
            prompt,
            answer: String::new(),
            status: "running".into(),
            usage: TokenCounts::default(),
            files: vec![],
            spans: vec![span(&Uuid::new_v4().simple().to_string(), "", "agent.run")],
        }
    }
    fn publish_outcome(&self, dashboard: &AppState) {
        dashboard.ingest_spans(self.spans.clone());
        let root = &self.spans[0];
        let time = root.start + root.duration;
        let failed = matches!(
            self.status.as_str(),
            "error"
                | "edit_failed"
                | "tool_use_failed_exhausted"
                | "max_steps"
                | "budget_tokens_exhausted"
        );
        dashboard.ingest_logs(vec![LogEntry {
            id: root.id.clone(),
            trace_id: root.trace_id.clone(),
            time,
            service: root.service.clone(),
            severity: if failed { "ERROR" } else { "INFO" }.into(),
            msg: if self.status == "error" {
                self.answer.clone()
            } else {
                format!("Agent turn finished ({})", self.status)
            },
            attributes: root
                .attributes
                .iter()
                .filter(|(key, _)| !matches!(key.as_str(), neural::EVENTS | MEMORY_TRACE))
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect(),
        }]);
        let gauge = |name: &str, unit: &str, value: Value| Metric {
            id: format!("{}:{name}", root.service),
            service: root.service.clone(),
            name: name.into(),
            kind: "gauge".into(),
            unit: unit.into(),
            attributes: BTreeMap::new(),
            time,
            value: Some(value),
            count: None,
            sum: None,
            min: None,
            max: None,
            temporality: None,
        };
        dashboard.ingest_metrics(vec![
            gauge("agent.turn.duration", "ms", json!(root.duration)),
            gauge(
                "agent.turn.tokens",
                "tokens",
                json!(self.usage.total_tokens),
            ),
        ]);
    }

    fn finish(&mut self, status: &str) {
        self.status = status.into();
        for s in &mut self.spans {
            if s.outcome == "running" {
                finish_span(s, status);
            }
        }
        let root = &self.spans[0];
        let mut outcome = span(&root.trace_id, &root.id, "agent.turn.outcome");
        outcome
            .attributes
            .insert("finish_reason".into(), json!(status));
        finish_span(&mut outcome, status);
        self.spans.push(outcome);
        self.spans[0]
            .attributes
            .insert("total_tokens".into(), json!(self.usage.total_tokens));
    }
}

impl Record {
    fn save(&self, dir: &Path) -> anyhow::Result<()> {
        save_private(dir, &format!("{}.json", self.id), self)
    }
}

fn save_private(dir: &Path, name: &str, value: &impl Serialize) -> anyhow::Result<()> {
    let tmp = dir.join(format!("{}.tmp", Uuid::new_v4()));
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&tmp)?;
    let result = (|| -> anyhow::Result<()> {
        file.write_all(&serde_json::to_vec(value)?)?;
        file.sync_all()?;
        fs::rename(&tmp, dir.join(name))?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

#[derive(Default)]
struct Sessions {
    shutting_down: bool,
    records: BTreeMap<Uuid, Record>,
    active: Option<(Uuid, Arc<AtomicBool>)>,
    cached: Option<(Uuid, Box<NextAgent>)>,
}
pub struct AgentService {
    config: Mutex<Arc<Config>>,
    address: SocketAddr,
    key: String,
    dir: PathBuf,
    sessions: Mutex<Sessions>,
    dashboard: AppState,
    changes: watch::Sender<()>,
    embedder: Mutex<Option<Arc<BlinkEmbedder>>>,
}

impl AgentService {
    pub fn open(address: SocketAddr, dashboard: AppState) -> anyhow::Result<Arc<Self>> {
        let dir = dirs_next::data_local_dir()
            .context("No local data directory")?
            .join("spec-ai-monitor/sessions");
        Self::open_dir(address, dashboard, dir)
    }
    fn open_dir(
        address: SocketAddr,
        dashboard: AppState,
        dir: PathBuf,
    ) -> anyhow::Result<Arc<Self>> {
        ensure!(
            address.ip().is_loopback(),
            "Agent requires a loopback listener"
        );
        let config = match fs::read(dir.join("settings.json")) {
            Ok(data) => serde_json::from_slice::<Config>(&data)
                .context("Cannot read saved agent settings")?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let mut defaults = Config::for_current_workspace()?;
                defaults.validate()?;
                defaults
            },
            Err(e) => return Err(e.into()),
        };
        fs::create_dir_all(&dir)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&dir, fs::Permissions::from_mode(0o700))?;
        }
        let mut sessions = Sessions::default();
        for entry in fs::read_dir(&dir)? {
            let path = entry?.path();
            if path == dir.join("settings.json") || path.extension().is_none_or(|v| v != "json") {
                continue;
            }
            let Ok(mut r) = serde_json::from_slice::<Record>(&fs::read(&path)?) else {
                eprintln!("Unreadable chat {}", path.display());
                continue;
            };
            if r.version != 1
                || path != dir.join(format!("{}.json", r.id))
                || r.turns.iter().any(|t| t.spans.is_empty())
            {
                continue;
            }
            if let Some(t) = r.turns.last_mut()
                && t.status == "running"
            {
                t.finish("interrupted");
                r.save(&dir)?;
            }
            sessions.records.insert(r.id, r);
        }
        Ok(Arc::new(Self {
            config: Mutex::new(Arc::new(config)),
            address,
            key: Uuid::new_v4().to_string(),
            dir,
            sessions: Mutex::new(sessions),
            dashboard,
            changes: watch::channel(()).0,
            embedder: Default::default(),
        }))
    }
    fn config(&self) -> Arc<Config> {
        self.config.lock().unwrap().clone()
    }
    fn configure(&self, mut config: Config) -> anyhow::Result<()> {
        config.validate()?;
        let mut sessions = self.sessions.lock().unwrap();
        ensure!(
            sessions.active.is_none(),
            "Wait for the running turn to finish before saving settings"
        );
        save_private(&self.dir, "settings.json", &config).context("Cannot save agent settings")?;
        sessions.cached = None;
        *self.embedder.lock().unwrap() = None;
        *self.config.lock().unwrap() = Arc::new(config);
        self.notify();
        Ok(())
    }
    fn available(&self, r: &Record) -> bool {
        self.config()
            .resolve(&r.workspace, &r.model)
            .is_some_and(|(w, _, binding)| {
                binding == r.binding && w.path.canonicalize().is_ok_and(|p| p == w.path)
            })
    }
    fn notify(&self) {
        self.changes.send_replace(());
    }
    fn build(&self, path: &Path, m: &Model) -> anyhow::Result<Box<NextAgent>> {
        let mut cfg = NextConfig {
            blink_model: self.config().agent.blink_model.clone(),
            routes: ModelTierRoutes {
                scout: m.scout_model.clone(),
                coder: m.model.clone(),
                deep: m.model.clone(),
            },
            ..Default::default()
        };
        cfg.endpoint.base_url = m.base_url.clone();
        cfg.endpoint.api_key_env = m.api_key_env.clone();
        let transport = Arc::new(OpenAiCompatTransport::from_endpoint(&cfg.endpoint)?);
        let mut embedder = self.embedder.lock().unwrap();
        if embedder.is_none() {
            *embedder = Some(Arc::new(BlinkEmbedder::load(
                &cfg.blink_model,
                cfg.blink_cache_dir.as_deref(),
            )?));
        }
        Ok(Box::new(NextAgent::new(
            path,
            cfg,
            embedder.as_ref().unwrap().clone(),
            transport,
        )))
    }
    fn resume(&self, id: Uuid) -> Result<Box<NextAgent>, &'static str> {
        let config = self.config();
        let (workspace, model, _) = {
            let sessions = self.sessions.lock().unwrap();
            let r = &sessions.records[&id];
            config
                .resolve(&r.workspace, &r.model)
                .ok_or("Configuration unavailable")?
        };
        let mut agent=self.build(&workspace.path,model)
            .map_err(|_| "Cannot load Blink or initialize provider. Check blink_model and provider configuration.")?;
        if let Some(snapshot) = &self.sessions.lock().unwrap().records[&id].snapshot {
            agent.restore_session(snapshot);
        }
        Ok(agent)
    }

    fn execute(
        self: Arc<Self>,
        id: Uuid,
        cached: Option<Box<NextAgent>>,
        flag: Arc<AtomicBool>,
        prompt: String,
        planning: spec_ai_next::PlanningMode,
    ) -> Result<(Box<NextAgent>, spec_ai_next::TurnReport), String> {
        let mut agent = match cached {
            Some(agent) => agent,
            None => self.resume(id)?,
        };
        agent.set_shell_private_env(
            self.config()
                .models
                .iter()
                .map(|m| m.api_key_env.clone())
                .collect(),
        );
        agent.set_cancel_flag(Some(flag));
        agent.set_hook(Some(Arc::new(Progress { service: self, id })));
        let report = tokio::runtime::Handle::current()
            .block_on(agent.run_turn_with_planning(&prompt, planning))
            .map_err(
                |err| match err.downcast_ref::<spec_ai_next::TransportError>() {
                    Some(error) => error.public_summary(),
                    None => "Agent execution failed.".to_owned(),
                },
            )?;
        agent.set_hook(None);
        Ok((agent, report))
    }

    /// The blocking turn runner still needs Tokio for provider and child-process I/O.
    /// Drain it before the runtime tears down its drivers.
    pub async fn shutdown(&self) {
        let mut changes = self.changes.subscribe();
        {
            let mut sessions = self.sessions.lock().unwrap();
            sessions.shutting_down = true;
            if let Some((_, flag)) = &sessions.active {
                flag.store(true, Ordering::SeqCst);
            }
        }
        while self.sessions.lock().unwrap().active.is_some() {
            if changes.changed().await.is_err() {
                break;
            }
        }
    }

    fn start(
        self: &Arc<Self>,
        id: Uuid,
        prompt: String,
        planning: spec_ai_next::PlanningMode,
    ) -> Result<(), String> {
        if prompt.trim().is_empty() || prompt.len() > 65536 {
            return Err("Enter a prompt up to 64 KiB".into());
        }
        let mut sessions = self.sessions.lock().unwrap();
        if sessions.shutting_down {
            return Err("Monitor is shutting down".into());
        }
        if sessions.active.is_some() {
            return Err("Another turn is running".into());
        }
        let r = sessions.records.get_mut(&id).ok_or("Unknown chat")?;
        if !self.available(r) {
            return Err("Workspace or model unavailable".into());
        }
        let config = self.config();
        let (_, model, _) = config.resolve(&r.workspace, &r.model).unwrap();
        if std::env::var(&model.api_key_env).map_or(true, |v| v.trim().is_empty()) {
            return Err(format!("Set {} and restart the monitor", model.api_key_env));
        }
        let prompt = self.config().redact(prompt);
        r.turns.push(Turn::new(prompt.clone()));
        r.updated = now();
        if r.save(&self.dir).is_err() {
            r.turns.pop();
            return Err("Cannot save conversation".into());
        }
        self.dashboard
            .ingest_spans(r.turns.last().unwrap().spans.clone());
        let flag = Arc::new(AtomicBool::new(false));
        sessions.active = Some((id, flag.clone()));
        let cached = sessions
            .cached
            .take()
            .filter(|(key, _)| *key == id)
            .map(|(_, a)| a);
        self.notify();
        let service = self.clone();
        tokio::spawn(async move {
            let runner = service.clone();
            let result = tokio::task::spawn_blocking(move || {
                runner.execute(id, cached, flag, prompt, planning)
            })
            .await
            .unwrap_or_else(|_| Err("Agent execution failed.".to_owned()));
            let mut sessions = service.sessions.lock().unwrap();
            let shutting_down = sessions.shutting_down;
            let cancelled = sessions.active.take().unwrap().1.load(Ordering::SeqCst);
            let r = sessions.records.get_mut(&id).unwrap();
            let turn = r.turns.last_mut().unwrap();
            let mut cache = None;
            match result {
                Ok((agent, report)) => {
                    turn.answer = service.config().redact(report.final_response);
                    turn.usage = report.total_usage;
                    turn.files = report
                        .files_mutated
                        .into_iter()
                        .map(|v| service.config().redact(v))
                        .collect();
                    if shutting_down && report.stop_reason == "cancelled" {
                        turn.finish("interrupted");
                    } else {
                        turn.finish(&service.config().redact(report.stop_reason));
                    }
                    r.snapshot = service.config().sanitized_snapshot(&agent);
                    cache = Some((id, agent));
                },
                Err(message) => {
                    turn.answer = message;
                    turn.finish(if shutting_down {
                        "interrupted"
                    } else if cancelled {
                        "cancelled"
                    } else {
                        "error"
                    });
                },
            }
            turn.publish_outcome(&service.dashboard);
            r.updated = now();
            if r.save(&service.dir).is_err() {
                r.turns
                    .last_mut()
                    .unwrap()
                    .answer
                    .push_str("\nCould not save this turn to disk.");
            }
            sessions.cached = cache;
            service.notify();
        });
        Ok(())
    }
}

struct Progress {
    service: Arc<AgentService>,
    id: Uuid,
}
impl Progress {
    fn update(&self, change: impl FnOnce(&mut Turn)) {
        let mut sessions = self.service.sessions.lock().unwrap();
        let r = sessions.records.get_mut(&self.id).unwrap();
        let turn = r.turns.last_mut().unwrap();
        let prior_tool = turn
            .spans
            .last()
            .filter(|s| s.name == "agent.tool.request" && s.outcome != "running")
            .map(|s| s.id.clone());
        change(turn);
        let root = &mut turn.spans[0];
        root.duration = now() as f64 - root.start;
        let mut updated = vec![root.clone()];
        if turn.spans.len() > 1 {
            updated.push(turn.spans.last().unwrap().clone());
        }
        self.service.dashboard.ingest_spans(updated);
        if turn.spans.last().is_some_and(|s| {
            s.name == "agent.tool.request"
                && s.outcome != "running"
                && Some(&s.id) != prior_tool.as_ref()
        }) && r.save(&self.service.dir).is_err()
        {
            eprintln!("Could not checkpoint agent activity");
        }
        self.service.notify();
    }
    fn begin(&self, step: usize, kind: &str, attrs: Value) {
        self.update(|turn| {
            let root = &turn.spans[0];
            let mut child = span(&root.trace_id, &root.id, kind);
            child.attributes.insert("step".into(), json!(step + 1));
            if let Value::Object(mut fields) = attrs {
                for value in fields.values_mut() {
                    self.service.config().scrub(value);
                }
                child.attributes.extend(fields);
            }
            turn.spans.push(child);
        });
    }
}
/// Measure content in UTF-8 bytes. Use the transport projection to exclude private
/// reasoning and include serialized calls and schemas. Never publish request text.
fn context_bytes(
    params: &GenerationParams,
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    prompt_index: usize,
    prompt: &str,
) -> BTreeMap<&'static str, usize> {
    let payload = OpenAiCompatTransport::build_payload(messages, tools, params);
    let mut sizes = BTreeMap::new();
    let mut count = |source, bytes| {
        if bytes > 0 {
            *sizes.entry(source).or_default() += bytes;
        }
    };
    if let Some(schemas) = payload.get("tools") {
        count("schemas", schemas.to_string().len());
    }
    for (i, msg) in messages.iter().enumerate() {
        let calls = payload["messages"][i]
            .get("tool_calls")
            .map_or(0, |v| v.to_string().len());
        match msg {
            ChatMessage::System { content } => count("system", content.len()),
            ChatMessage::User { content } if i == prompt_index && content.ends_with(prompt) => {
                count("context", content.len() - prompt.len());
                count("prompt", prompt.len());
            },
            ChatMessage::User { content } if i < prompt_index => count("history", content.len()),
            ChatMessage::User { content } => count("context", content.len()),
            ChatMessage::Assistant { content, .. } => {
                let source = if i < prompt_index {
                    "history"
                } else {
                    "assistant"
                };
                count(source, content.len() + calls);
            },
            ChatMessage::Tool { content, .. } => {
                count(
                    if i < prompt_index {
                        "history"
                    } else {
                        "results"
                    },
                    content.len(),
                );
            },
        }
    }
    sizes
}

impl ControlLoopHook for Progress {
    fn cortex_gain(&self) -> u8 {
        self.service.sessions.lock().unwrap().records[&self.id].cortex_gain
    }

    fn observe_intake(
        &self,
        perception: &spec_ai_next::L0PerceptionOut,
        probes: &spec_ai_next::L0bProbeOut,
        intake: &spec_ai_next::L1IntakeDecision,
        memory: &spec_ai_next::EpisodicMemoryTrace,
    ) {
        self.update(|turn| {
            turn.neural(json!({
            "kind":"Intake", "novelty":perception.novelty_01,
            "archetype":perception.dominant_archetype.map(|a|a.as_str()),
            "probes":[probes.p_read_only, probes.p_diagnostic_symptom, probes.p_user_correction],
            "gates":intake.gates, "lessons":memory.recalled_lesson_ids.len(),
            "memoryBytes":memory.injected_bytes
        }))
        });
    }

    fn observe_policy(
        &self,
        step: usize,
        state: &spec_ai_next::L2TrajectoryOut,
        mask: &spec_ai_next::RegimeMask,
        policy: &spec_ai_next::L3PolicyOut,
        partition: &spec_ai_next::PartitionTrace,
        fold: &spec_ai_next::L6FoldTrace,
    ) {
        self.update(|turn| turn.neural(json!({
            "kind":"Policy", "cortex":policy.cortex, "step":step+1, "latent":state.latent_h_i8, "cells":state.cell_c_i16,
            "stall":state.stall_hazard_01, "trunc":state.trunc_hazard_01, "hidden":policy.hidden_i8, "logits":policy.logits_i8,
            "allowed":mask.allowed, "probs":policy.masked_probs, "arms":spec_ai_next::StepRegime::ALL.map(|a|a.as_str()),
            "predicted":policy.predicted_regime.as_str(), "applied":policy.applied_regime.map(|a|a.as_str()),
            "partition":partition.strategy, "veto":partition.vetoed_fanout,
            "folded":fold.folded_count, "reclaimed":fold.bytes_reclaimed
        })));
    }

    fn on_plan(&self, trace: &spec_ai_next::PlanningTrace) {
        self.update(|turn| {
            turn.spans[0]
                .attributes
                .insert("spec_ai.planning".into(), json!(trace));
            turn.usage.accumulate(trace.usage);
        });
    }

    fn on_memory_recall(&self, trace: &spec_ai_next::MemoryTrace) {
        self.update(|turn| {
            turn.spans[0]
                .attributes
                .insert(MEMORY_TRACE.into(), json!(trace));
        });
    }

    fn on_episode_end(&self, report: &spec_ai_next::TurnReport) {
        let event = neural::episode(report);
        self.update(|turn| {
            if let Some(value) = turn.spans[0].attributes.get_mut(MEMORY_TRACE) {
                *value = json!(report.memory);
            }
            turn.neural(event);
        });
    }

    fn inference_request(
        &self,
        step: usize,
        params: &GenerationParams,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        prompt_index: usize,
        prompt: &str,
    ) {
        let sizes = context_bytes(params, messages, tools, prompt_index, prompt);
        self.begin(
            step,
            "gen_ai.client.infer",
            json!({"gen_ai.request.model":params.model,"spec_ai.context.bytes":sizes}),
        );
    }
    fn after_step(&self, frame: &spec_ai_next::StepControlFrame) {
        self.update(|turn| {
            turn.neural(json!({"kind":"Step end", "step": frame.step_index+1,
                "decoderUpdate":frame.l3.cortex.and_then(|c|c.update),
                "feedback":frame.l2_feedback, "after":frame.l2_after.latent_h_i8, "gatesChecked":frame.l4_traces.len(),
                "weightDelta":frame.weight_delta_l2}));
            if let Some(s) = turn.spans.iter_mut().rev().find(|s| {
                s.name == "gen_ai.client.infer"
                    && s.attributes.get("step") == Some(&json!(frame.step_index + 1))
            }) {
                s.attributes.insert(
                    "spec_ai.step_controller.predicted_arm".into(),
                    json!(frame.l3.predicted_regime.as_str()),
                );
                s.attributes.insert(
                    "spec_ai.step_controller.abstained".into(),
                    json!(frame.l3.abstained),
                );
                s.attributes.insert(
                    "gen_ai.response.finish_reasons".into(),
                    json!(self.service.config().redact(frame.finish_reason.clone())),
                );
            }
        });
    }
    fn inference_rejected(&self, _: usize, reason: spec_ai_next::ToolFailure) {
        self.update(|turn| {
            let span = turn.spans.last_mut().unwrap();
            span.attributes
                .insert("failure_reason".into(), json!(reason.to_string()));
            finish_span(span, "error");
        });
    }
    fn inference_finished(&self, _: usize, usage: Option<TokenCounts>) {
        self.update(|turn| {
            let s = turn.spans.last_mut().unwrap();
            finish_span(s, if usage.is_some() { "ok" } else { "error" });
            if let Some(u) = usage {
                turn.usage.accumulate(u);
                if let Some(n) = u.reasoning_tokens {
                    s.attributes
                        .insert("gen_ai.usage.reasoning_tokens".into(), json!(n));
                }
                s.attributes
                    .insert("gen_ai.usage.input_tokens".into(), json!(u.prompt_tokens));
                s.attributes.insert(
                    "gen_ai.usage.output_tokens".into(),
                    json!(u.completion_tokens),
                );
                s.attributes
                    .insert("gen_ai.usage.cached_tokens".into(), json!(u.cached_tokens));
                s.attributes
                    .insert("total_tokens".into(), json!(u.total_tokens));
            }
        });
    }
    fn before_tool(&self, step: usize, call: &ToolCallSpec, verdict: &mut ToolGateVerdict) {
        let gate = match verdict {
            ToolGateVerdict::Allow => "Allow",
            ToolGateVerdict::DeduplicateCached { .. } => "Reuse cached result",
            ToolGateVerdict::BlockAndSteer { .. } => "Block and steer",
        };
        self.update(|turn| turn.neural(json!({"kind":"Tool gate","step":step+1,"gate":gate})));
        let arg = call
            .arguments
            .get("command")
            .or_else(|| call.arguments.get("path"))
            .and_then(Value::as_str)
            .unwrap_or("");
        self.begin(
            step,
            "agent.tool.request",
            json!({
                "tool_name":call.name,"tool_call_id":call.id,"detail":arg
            }),
        );
    }
    fn on_tool_complete(&self, step: usize, out: &ToolExecOutcome) {
        self.update(|turn| {
            if turn.spans.len() == 1 || turn.spans.last().unwrap().outcome != "running" {
                let root = &turn.spans[0];
                let mut s = span(&root.trace_id, &root.id, "agent.tool.request");
                s.attributes.insert(
                    "tool_name".into(),
                    json!(self.service.config().redact(out.tool_name.clone())),
                );
                s.attributes.insert(
                    "tool_call_id".into(),
                    json!(self.service.config().redact(out.call_id.clone())),
                );
                s.attributes.insert("step".into(), json!(step + 1));
                turn.spans.push(s);
            }
            let s = turn.spans.last_mut().unwrap();
            finish_span(
                s,
                if out.succeeded && !out.command_failed {
                    "ok"
                } else {
                    "error"
                },
            );
            s.attributes.insert("result".into(), json!(s.outcome));
            if out.verified_edit() {
                s.attributes
                    .insert("spec_ai.edit.verified".into(), json!(true));
            }
            // Keep tool output out of traces. Report only fixed diagnostic labels.
            if let Some(reason) = out.failure_reason() {
                s.attributes.insert("failure_reason".into(), json!(reason));
            }
            if out.tool_name == "shell"
                && let Ok(payload) = serde_json::from_str::<Value>(&out.output)
                && let Some(exit) = payload["exit_code"].as_i64()
            {
                s.attributes.insert("exit_code".into(), json!(exit));
            }
            for file in &out.files_mutated {
                turn.files.push(self.service.config().redact(file.clone()));
            }
        });
    }
}

#[cfg(test)]
mod tests;
