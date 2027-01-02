//! Thin CLI runner for `spec-ai-next` supporting live execution (`run`),
//! tightly scoped programmatic evaluations (`eval`), and `.tmind.zst` inspection.

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use spec_ai_next::{
    AcpServer, BlinkEmbedder, ControlArm, DEFAULT_BLINK_MODEL, EndpointConfig, EvalRunner,
    EvalTransportMode, LlmTransport, ModelTierRoutes, NeuralControlConfig, NeuralControlStack,
    NextAgent, NextConfig, OpenAiCompatTransport, SyntheticBlinkEmbedder, TextEmbedder,
    select_scenarios,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Debug, Parser)]
#[command(
    name = "spec-ai-next",
    version,
    about = "Multi-layer tinymind + blink neural control agent runtime"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Execute a single turn against an OpenAI-compatible endpoint with full L0..L5 telemetry.
    Run(Box<RunArgs>),
    /// Execute tightly scoped programmatic evaluation scenarios across control arms & transports.
    Eval(Box<EvalArgs>),
    /// Serve ACP JSON-RPC 2.0 sessions over stdin/stdout backed by `NextAgent`.
    Acp(Box<AcpArgs>),
    /// Inspect a saved `.tmind.zst` neural control snapshot.
    InspectSnapshot {
        /// Path to `.tmind.zst` file.
        path: PathBuf,
    },
}

#[derive(Debug, Args)]
struct RunArgs {
    /// Task instruction prompt.
    prompt: String,
    /// Target workspace directory (defaults to current directory).
    #[arg(long)]
    workspace: Option<PathBuf>,
    /// Primary coder/deep model identifier.
    #[arg(long, default_value = "openai/gpt-oss-120b")]
    model: String,
    /// Fast scout model identifier for `Scout` steps.
    #[arg(long, default_value = "openai/gpt-oss-20b")]
    scout_model: String,
    /// OpenAI-compatible base URL.
    #[arg(long, default_value = "https://api.groq.com/openai/v1")]
    base_url: String,
    /// Environment variable containing the provider API key.
    #[arg(long, default_value = "GROQ_API_KEY")]
    api_key_env: String,
    /// Blink Model2Vec repository ID or local directory (use `synthetic` for offline hashing).
    #[arg(long, default_value = DEFAULT_BLINK_MODEL)]
    blink_model: String,
    /// Write the full multi-layer `TurnReport` JSON to this file.
    #[arg(long)]
    trace_json: Option<PathBuf>,
    /// Write an ATIF-v1.6 `trajectory.json` file to this path.
    #[arg(long)]
    atif_path: Option<PathBuf>,
    /// Persist/restore `.tmind.zst` neural control weights at this path.
    #[arg(long)]
    snapshot: Option<PathBuf>,
    /// Optional DuckDB path for OpenTelemetry spans & metrics (requires `otel-duckdb` feature).
    #[arg(long)]
    otel_duckdb: Option<PathBuf>,
}

#[derive(Debug, Args)]
struct EvalArgs {
    /// Scenario ID(s) comma-separated, or `all`.
    #[arg(long, default_value = "all")]
    scenario: String,
    /// Transport mode: `scripted`, `record`, `replay`, `replay-strict`, or `live`.
    #[arg(long, default_value = "scripted")]
    mode: String,
    /// Comma-separated control arms (`full`, `frozen`, `abstain`, `always-graph`, `never-graph`, `no-l4`).
    #[arg(long, default_value = "full,abstain")]
    arms: String,
    /// Directory for reading/writing `.cassette.json` trajectories in `record`/`replay` modes.
    #[arg(long, default_value = "crates/spec-ai-next/tests/fixtures/cassettes")]
    cassette_dir: PathBuf,
    /// Optional directory to write `eval_report.json`, `summary.md`, and `.behavior.json` captures.
    #[arg(long)]
    out_dir: Option<PathBuf>,
    /// Primary coder/deep model identifier for `record`/`live` modes.
    #[arg(long, default_value = "openai/gpt-oss-120b")]
    model: String,
    /// Fast scout model identifier for `Scout` steps in `record`/`live` modes.
    #[arg(long, default_value = "openai/gpt-oss-20b")]
    scout_model: String,
    /// OpenAI-compatible base URL.
    #[arg(long, default_value = "https://api.groq.com/openai/v1")]
    base_url: String,
    /// Environment variable containing the provider API key.
    #[arg(long, default_value = "GROQ_API_KEY")]
    api_key_env: String,
    /// Blink embedder (`auto` selects `synthetic` for `scripted` and `minishlab/blink-code-16M-int8` otherwise).
    #[arg(long, default_value = "auto")]
    blink_model: String,
    /// Optional DuckDB path for OpenTelemetry spans & metrics (requires `otel-duckdb` feature).
    #[arg(long)]
    otel_duckdb: Option<PathBuf>,
    /// Return exit code 0 even if one or more ablation arms fail expectations.
    #[arg(long)]
    allow_failures: bool,
}

#[derive(Debug, Args)]
struct AcpArgs {
    /// Default workspace directory when `session/new` omits `cwd`.
    #[arg(long)]
    workspace: Option<PathBuf>,
    #[arg(long, default_value = "openai/gpt-oss-120b")]
    model: String,
    #[arg(long, default_value = "openai/gpt-oss-20b")]
    scout_model: String,
    #[arg(long, default_value = "https://api.groq.com/openai/v1")]
    base_url: String,
    #[arg(long, default_value = "GROQ_API_KEY")]
    api_key_env: String,
    #[arg(long, default_value = DEFAULT_BLINK_MODEL)]
    blink_model: String,
    #[arg(long)]
    snapshot: Option<PathBuf>,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Run(args) => execute_run(*args).await,
        Commands::Eval(args) => execute_eval(*args).await,
        Commands::Acp(args) => execute_acp(*args).await,
        Commands::InspectSnapshot { path } => inspect_snapshot(&path),
    }
}

async fn execute_run(args: RunArgs) -> Result<()> {
    require_api_key(&args.api_key_env)?;
    let _otel = init_optional_otel(args.otel_duckdb.as_deref())?;

    let ws = match args.workspace {
        Some(dir) => dir,
        None => std::env::current_dir()?,
    };
    std::fs::create_dir_all(&ws)?;

    let mut cfg = NextConfig::default();
    cfg.routes = ModelTierRoutes {
        scout: args.scout_model,
        coder: args.model.clone(),
        deep: args.model,
    };
    cfg.endpoint.base_url = args.base_url;
    cfg.endpoint.api_key_env = args.api_key_env;
    cfg.blink_model = args.blink_model.clone();
    cfg.control.snapshot_path = args.snapshot;

    let embedder = load_embedder(&args.blink_model, cfg.blink_cache_dir.as_deref())?;
    let transport = Arc::new(OpenAiCompatTransport::from_endpoint(&cfg.endpoint)?);

    let mut agent = NextAgent::new(&ws, cfg, embedder, transport);
    let report = agent.run_turn(&args.prompt).await?;

    if let Some(ref trace_path) = args.trace_json {
        if let Some(p) = trace_path.parent() {
            std::fs::create_dir_all(p)?;
        }
        std::fs::write(trace_path, serde_json::to_vec_pretty(&report)?)?;
    }
    if let Some(ref atif) = args.atif_path {
        agent.build_atif(&args.prompt, &report).write_atomic(atif)?;
    }

    flush_optional_otel(_otel);

    println!("{}", report.final_response);
    eprintln!(
        "[spec-ai-next] steps={} workers={} clean={} tokens_in={} (cached={}) tokens_out={} files_mutated={:?}",
        report.steps.len(),
        report.worker_reports.len(),
        report.completed_cleanly,
        report.total_usage.prompt_tokens,
        report.total_usage.cached_tokens,
        report.total_usage.completion_tokens,
        report.files_mutated,
    );
    Ok(())
}

async fn execute_eval(args: EvalArgs) -> Result<()> {
    let _otel = init_optional_otel(args.otel_duckdb.as_deref())?;
    let mut scenarios = select_scenarios(&args.scenario)?;
    let arms = ControlArm::parse_csv(&args.arms)?;
    let mode_norm = args.mode.trim().to_ascii_lowercase();

    for scen in &mut scenarios {
        scen.base_config.routes = ModelTierRoutes {
            scout: args.scout_model.clone(),
            coder: args.model.clone(),
            deep: args.model.clone(),
        };
        scen.base_config.endpoint = EndpointConfig {
            base_url: args.base_url.clone(),
            api_key_env: args.api_key_env.clone(),
            send_reasoning_effort: true,
            request_timeout_secs: 120,
        };
    }

    let resolved_blink = if args.blink_model == "auto" {
        if mode_norm == "scripted" {
            "synthetic"
        } else {
            DEFAULT_BLINK_MODEL
        }
    } else {
        args.blink_model.as_str()
    };
    let embedder = load_embedder(resolved_blink, None)?;

    let eval_mode = build_eval_transport_mode(&mode_norm, &args)?;
    let runner = EvalRunner::new(embedder);
    let suite = runner
        .run_suite_async(&scenarios, &arms, &eval_mode)
        .await?;

    if let Some(ref out_dir) = args.out_dir {
        suite.write_artifacts(out_dir)?;
    }
    flush_optional_otel(_otel);

    print!("{}", suite.render_markdown_summary());
    if !suite.all_passed() && !args.allow_failures {
        bail!("One or more evaluation runs failed expectations");
    }
    Ok(())
}

fn build_eval_transport_mode(mode_norm: &str, args: &EvalArgs) -> Result<EvalTransportMode> {
    match mode_norm {
        "scripted" => Ok(EvalTransportMode::Scripted),
        "replay" | "replay-relaxed" => Ok(EvalTransportMode::Replay {
            cassette_dir: args.cassette_dir.clone(),
            strict: false,
        }),
        "replay-strict" => Ok(EvalTransportMode::Replay {
            cassette_dir: args.cassette_dir.clone(),
            strict: true,
        }),
        "record" | "live" => {
            require_api_key(&args.api_key_env)?;
            let ep = EndpointConfig {
                base_url: args.base_url.clone(),
                api_key_env: args.api_key_env.clone(),
                send_reasoning_effort: true,
                request_timeout_secs: 120,
            };
            let live: Arc<dyn LlmTransport> = Arc::new(OpenAiCompatTransport::from_endpoint(&ep)?);
            if mode_norm == "record" {
                Ok(EvalTransportMode::Record {
                    live_transport: live,
                    cassette_dir: args.cassette_dir.clone(),
                })
            } else {
                Ok(EvalTransportMode::Live { transport: live })
            }
        },
        other => bail!(
            "Unknown --mode '{other}' (expected scripted, record, replay, replay-strict, or live)"
        ),
    }
}

fn load_embedder(blink_model: &str, cache_dir: Option<&Path>) -> Result<Arc<dyn TextEmbedder>> {
    if blink_model == "synthetic" {
        Ok(Arc::new(SyntheticBlinkEmbedder::default()))
    } else {
        let loaded = BlinkEmbedder::load(blink_model, cache_dir)
            .with_context(|| format!("Failed loading blink model '{blink_model}'"))?;
        Ok(Arc::new(loaded))
    }
}

fn require_api_key(api_key_env: &str) -> Result<()> {
    if std::env::var(api_key_env)
        .map(|v| v.trim().is_empty())
        .unwrap_or(true)
    {
        bail!("Environment variable '{api_key_env}' is not set or empty");
    }
    Ok(())
}

fn inspect_snapshot(path: &Path) -> Result<()> {
    let cfg = NeuralControlConfig::default();
    let mut stack = NeuralControlStack::new(&cfg);
    stack.load_zst(path, &cfg)?;
    let snap = stack.snapshot();
    println!(
        "Snapshot v{} ({}):\n  L0 observations: {}\n  L0b probe updates: {}\n  L1 intake updates: {}\n  L1b episodic lessons: {} (updates={})\n  L2 LSTM updates: {}\n  L3 policy updates: {} (abstention_q16={})\n  L3b partitioner updates: {}\n  L5 Bellman episodes: {}\n  L6 compaction folds: {} (false_evictions={})",
        snap.version,
        path.display(),
        snap.l0.observations,
        snap.l0b.updates,
        snap.l1.updates,
        snap.l1b.lessons.len(),
        snap.l1b.updates,
        snap.l2.updates,
        snap.l3.updates,
        snap.l3.abstention_rate_q16,
        snap.l3b.updates,
        snap.l5.episodes,
        snap.l6.total_folds,
        snap.l6.total_false_evictions,
    );
    Ok(())
}

async fn execute_acp(args: AcpArgs) -> Result<()> {
    require_api_key(&args.api_key_env)?;
    let ws = match args.workspace {
        Some(dir) => dir,
        None => std::env::current_dir()?,
    };
    let mut cfg = NextConfig::default();
    cfg.routes = ModelTierRoutes {
        scout: args.scout_model,
        coder: args.model.clone(),
        deep: args.model,
    };
    cfg.endpoint.base_url = args.base_url;
    cfg.endpoint.api_key_env = args.api_key_env;
    cfg.blink_model = args.blink_model.clone();
    cfg.control.snapshot_path = args.snapshot;

    let embedder = load_embedder(&args.blink_model, cfg.blink_cache_dir.as_deref())?;
    let transport: Arc<dyn LlmTransport> =
        Arc::new(OpenAiCompatTransport::from_endpoint(&cfg.endpoint)?);
    let server = AcpServer::new(ws, cfg, embedder, transport);
    server
        .serve_stream(tokio::io::stdin(), tokio::io::stdout())
        .await
}

#[cfg(feature = "otel-duckdb")]
type OptionalOtel = Option<spec_ai_otel::Toolkit>;
#[cfg(not(feature = "otel-duckdb"))]
type OptionalOtel = Option<()>;

fn init_optional_otel(db_path: Option<&Path>) -> Result<OptionalOtel> {
    #[cfg(feature = "otel-duckdb")]
    {
        let Some(path) = db_path else {
            return Ok(None);
        };
        use spec_ai_otel::{DuckDbExporter, SamplingConfig, ToolkitBuilder, ToolkitConfig};
        use tracing_subscriber::Registry;
        use tracing_subscriber::layer::SubscriberExt;

        let exporter = Arc::new(DuckDbExporter::open(path)?);
        let tk = ToolkitBuilder::new(
            ToolkitConfig::new("spec-ai-next").with_sampling(SamplingConfig::AlwaysOn),
        )
        .with_trace_exporter(exporter.clone())
        .with_metric_exporter(exporter)
        .build()?;
        let sub = Registry::default().with(tk.tracing_layer::<Registry>());
        let _ = tracing::subscriber::set_global_default(sub);
        Ok(Some(tk))
    }
    #[cfg(not(feature = "otel-duckdb"))]
    {
        let _ = db_path;
        Ok(None)
    }
}

fn flush_optional_otel(otel: OptionalOtel) {
    #[cfg(feature = "otel-duckdb")]
    if let Some(tk) = otel {
        let _ = tk.force_flush();
        let _ = tk.shutdown();
    }
    #[cfg(not(feature = "otel-duckdb"))]
    let _ = otel;
}
