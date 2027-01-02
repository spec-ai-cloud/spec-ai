//! Declarative micro-evaluation scenarios, ephemeral workspace fixtures, deterministic
//! post-turn file/command checks, and neural step expectations.

use crate::config::NextConfig;
use crate::layers::StepRegime;
use crate::runtime::TurnReport;
use crate::transport::ScriptedTransport;
use anyhow::Context;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

/// Ephemeral file tree materialized into an isolated `TempDir` per `(scenario, arm)` run.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WorkspaceFixture {
    pub files: BTreeMap<String, String>,
}

impl WorkspaceFixture {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_file(mut self, rel_path: impl Into<String>, content: impl Into<String>) -> Self {
        self.files.insert(rel_path.into(), content.into());
        self
    }

    pub fn materialize(&self, root: &Path) -> anyhow::Result<()> {
        std::fs::create_dir_all(root)?;
        for (rel, content) in &self.files {
            let dst = root.join(rel);
            if let Some(parent) = dst.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&dst, content)
                .with_context(|| format!("Failed materializing fixture file {}", dst.display()))?;
        }
        Ok(())
    }
}

/// Deterministic post-turn workspace file check.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FileAssertion {
    Exists { path: String },
    Contains { path: String, needle: String },
    NotContains { path: String, needle: String },
    Equals { path: String, expected: String },
}

impl FileAssertion {
    pub fn evaluate(&self, root: &Path) -> Option<String> {
        match self {
            Self::Exists { path } => {
                let target = root.join(path);
                (!target.is_file()).then(|| format!("expected file '{path}' to exist"))
            },
            Self::Contains { path, needle } => check_file_text(root, path, |txt| {
                (!txt.contains(needle)).then(|| format!("expected '{path}' to contain '{needle}'"))
            }),
            Self::NotContains { path, needle } => check_file_text(root, path, |txt| {
                txt.contains(needle)
                    .then(|| format!("expected '{path}' NOT to contain '{needle}'"))
            }),
            Self::Equals { path, expected } => check_file_text(root, path, |txt| {
                (txt.trim() != expected.trim())
                    .then(|| format!("expected '{path}' to equal expected text"))
            }),
        }
    }
}

fn check_file_text(
    root: &Path,
    rel: &str,
    check: impl FnOnce(&str) -> Option<String>,
) -> Option<String> {
    let target = root.join(rel);
    match std::fs::read_to_string(&target) {
        Ok(txt) => check(&txt),
        Err(e) => Some(format!("failed reading '{rel}': {e}")),
    }
}

/// Tightly scoped external verification command (e.g. `rustc --edition 2024 --test ...`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScopedVerifyCommand {
    pub program: String,
    pub args: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyCommandResult {
    pub passed: bool,
    pub exit_code: Option<i32>,
    pub output_preview: String,
}

impl ScopedVerifyCommand {
    pub fn new<I, S>(program: impl Into<String>, args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            program: program.into(),
            args: args.into_iter().map(Into::into).collect(),
        }
    }

    pub fn execute(&self, root: &Path) -> VerifyCommandResult {
        let out = Command::new(&self.program)
            .args(&self.args)
            .current_dir(root)
            .output();
        match out {
            Ok(o) => {
                let stdout = String::from_utf8_lossy(&o.stdout);
                let stderr = String::from_utf8_lossy(&o.stderr);
                let combined = format!("{stdout}{stderr}");
                let preview: String = combined.chars().take(600).collect();
                VerifyCommandResult {
                    passed: o.status.success(),
                    exit_code: o.status.code(),
                    output_preview: preview,
                }
            },
            Err(e) => VerifyCommandResult {
                passed: false,
                exit_code: None,
                output_preview: format!("failed spawning '{}': {e}", self.program),
            },
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InvariantViolation {
    pub turn_index: usize,
    pub step_index: Option<usize>,
    pub rule: String,
    pub detail: String,
}

/// Expected neural & operational invariants on a turn's [`TurnReport`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TurnExpectations {
    pub expected_repo_graph_active: Option<bool>,
    pub must_visit_regimes: Vec<StepRegime>,
    pub must_avoid_regimes: Vec<StepRegime>,
    pub max_steps: Option<usize>,
    pub max_tool_failures: Option<usize>,
    pub max_completion_tokens: Option<u32>,
    pub require_clean_completion: bool,
}

impl TurnExpectations {
    pub fn evaluate(&self, turn_index: usize, report: &TurnReport) -> Vec<InvariantViolation> {
        let mut out = Vec::new();
        if self.require_clean_completion && !report.completed_cleanly {
            out.push(InvariantViolation {
                turn_index,
                step_index: None,
                rule: "require_clean_completion".to_string(),
                detail: format!("turn stopped with reason '{}'", report.stop_reason),
            });
        }
        if let Some(exp_graph) = self.expected_repo_graph_active {
            let actual = report.l1_intake.repo_graph_top_k > 0;
            if actual != exp_graph {
                out.push(InvariantViolation {
                    turn_index,
                    step_index: Some(0),
                    rule: "expected_repo_graph_active".to_string(),
                    detail: format!(
                        "expected repo_graph_active={exp_graph}, got top_k={}",
                        report.l1_intake.repo_graph_top_k
                    ),
                });
            }
        }
        for must in &self.must_visit_regimes {
            let visited = report
                .steps
                .iter()
                .any(|s| s.l3.applied_regime == Some(*must));
            if !visited {
                out.push(InvariantViolation {
                    turn_index,
                    step_index: None,
                    rule: "must_visit_regime".to_string(),
                    detail: format!("expected L3 to visit regime '{}'", must.as_str()),
                });
            }
        }
        for avoid in &self.must_avoid_regimes {
            if let Some(st) = report
                .steps
                .iter()
                .find(|s| s.l3.applied_regime == Some(*avoid))
            {
                out.push(InvariantViolation {
                    turn_index,
                    step_index: Some(st.step_index),
                    rule: "must_avoid_regime".to_string(),
                    detail: format!(
                        "L3 visited forbidden regime '{}' on step {}",
                        avoid.as_str(),
                        st.step_index
                    ),
                });
            }
        }
        if let Some(max_s) = self.max_steps
            && report.steps.len() > max_s
        {
            out.push(InvariantViolation {
                turn_index,
                step_index: None,
                rule: "max_steps".to_string(),
                detail: format!("steps {} exceeded max_steps {max_s}", report.steps.len()),
            });
        }
        if let Some(max_fail) = self.max_tool_failures {
            let fails = count_real_tool_failures(report);
            if fails > max_fail {
                out.push(InvariantViolation {
                    turn_index,
                    step_index: None,
                    rule: "max_tool_failures".to_string(),
                    detail: format!("tool failures {fails} exceeded max_tool_failures {max_fail}"),
                });
            }
        }
        if let Some(max_comp) = self.max_completion_tokens
            && report.total_usage.completion_tokens > max_comp
        {
            out.push(InvariantViolation {
                turn_index,
                step_index: None,
                rule: "max_completion_tokens".to_string(),
                detail: format!(
                    "completion_tokens {} exceeded {max_comp}",
                    report.total_usage.completion_tokens
                ),
            });
        }
        out
    }
}

pub fn count_real_tool_failures(report: &TurnReport) -> usize {
    report
        .steps
        .iter()
        .flat_map(|s| &s.tools_executed)
        .filter(|t| {
            (!t.succeeded || t.command_failed)
                && !t.output.starts_with("L4_GATE_BLOCKED:")
                && !t.output.starts_with("[L4_DEDUPLICATED]")
        })
        .count()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalTurnSpec {
    pub id: String,
    pub prompt: String,
    pub file_assertions: Vec<FileAssertion>,
    pub verify_cmd: Option<ScopedVerifyCommand>,
    pub expectations: TurnExpectations,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum EvalAction {
    /// Execute a turn on the active in-process `NextAgent`.
    Turn(Box<EvalTurnSpec>),
    /// Persist `.tmind.zst`, drop `NextAgent`, and start a fresh `NextAgent` loading `.tmind.zst`.
    ColdRestart,
}

pub type ScriptedTransportFactory = Arc<dyn Fn(&str) -> ScriptedTransport + Send + Sync>;

#[derive(Clone)]
pub struct EvalScenario {
    pub id: String,
    pub description: String,
    pub fixture: WorkspaceFixture,
    pub base_config: NextConfig,
    pub actions: Vec<EvalAction>,
    pub scripted_factory: Option<ScriptedTransportFactory>,
}
