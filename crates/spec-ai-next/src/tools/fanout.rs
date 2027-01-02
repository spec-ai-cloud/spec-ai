//! Parallel Isolated Worker Fan-Out (`jobs`) with Full Multi-Layer `tinymind` Introspection.
//!
//! Stages each worker's declared `inputs` into an isolated copy-on-write sandbox under
//! `<workspace>/.spec-ai-next-jobs/<batch_id>/<worker_key>/`, executes concurrent `NextAgent`
//! workers at `delegation_depth = 1` (each owning its own `< 18 KB` `NeuralControlStack` where
//! `L3` routes `Scout -> scout_model`, `PreciseEdit -> coder_model`, and masks `FanOutDecompose`),
//! verifies `blake3` base-file digests against concurrent parent edits, and applies artifacts
//! atomically back to the parent workspace while preserving every worker's `TurnReport`!

use super::{ToolExecOutcome, resolve_confined_path};
use crate::config::NextConfig;
use crate::embed::TextEmbedder;
use crate::runtime::{NextAgent, TurnReport};
use crate::transport::{LlmTransport, ToolSpec};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

pub const PARALLEL_FAN_OUT_DIRECTIVE: &str = "\
STRATEGY_HINT (fan_out): Multiple independent files remain. Dispatch `jobs` IMMEDIATELY with \
`action: \"run_parallel_workers\"` and `workers: [{\"id\": \"w1\", \"task\": \"...\", \
\"inputs\": [\"<file>\"], \"apply\": true}, ...]` (one worker per remaining target file) without \
reading every target file sequentially first—each worker automatically receives its target file \
contents and read-only workspace context, and `jobs` returns applied file previews directly.";

pub const CHUNKED_FALLBACK_DIRECTIVE: &str = "\
STRATEGY_HINT (chunked): Output budget pressure is elevated. Apply one focused `file_edit` \
per step rather than rewriting multiple files in a single response.";

#[derive(Debug, Clone, Deserialize)]
struct WorkerSpec {
    id: String,
    task: String,
    #[serde(default)]
    inputs: Vec<Value>,
    #[serde(default = "default_true")]
    apply: bool,
}

fn input_path(input: &Value) -> Option<&str> {
    input
        .as_str()
        .or_else(|| input.get("path").and_then(Value::as_str))
}

const fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerArtifactRecord {
    pub path: String,
    pub action: String,
    pub bytes: usize,
    pub blake3_digest: String,
    pub applied_to_parent: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerRunSummary {
    pub worker_id: String,
    pub succeeded: bool,
    pub response: String,
    pub steps_taken: usize,
    pub regimes_used: Vec<String>,
    pub models_used: Vec<String>,
    pub artifacts: Vec<WorkerArtifactRecord>,
    #[serde(default)]
    pub digest_conflicts: usize,
    pub report: TurnReport,
}

#[inline(never)]
pub fn debug_worker_conflict_tripwire(rel_path: &str) {
    std::hint::black_box(rel_path);
}

pub fn jobs_tool_spec() -> ToolSpec {
    ToolSpec {
        name: "jobs".to_string(),
        description: "Dispatch parallel isolated `spec-ai-next` worker agents on disjoint file slices and apply their `blake3`-verified artifacts back to the workspace.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["run_parallel_workers"],
                    "description": "Stage isolated sandboxes, run concurrent workers, and optionally apply artifacts"
                },
                "workers": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": { "type": "string" },
                            "task": { "type": "string" },
                            "inputs": {
                                "type": "array",
                                "items": { "type": "string" },
                                "description": "Workspace-relative file paths staged into this worker's sandbox"
                            },
                            "apply": {
                                "type": "boolean",
                                "description": "Apply modified/added files back to parent workspace if base digest matches (default: true)"
                            }
                        },
                        "required": ["id", "task", "inputs"]
                    }
                }
            },
            "required": ["action", "workers"]
        }),
    }
}

// One running set and one waiting set.
pub(crate) fn batch_limit(width: usize) -> usize {
    width.max(1).saturating_mul(2)
}

/// Execute a batch of concurrent `NextAgent` workers at `delegation_depth = 1`.
pub async fn execute_jobs_tool(
    parent_workspace: &Path,
    call_id: &str,
    args: &Value,
    parent_config: &NextConfig,
    parent_system_block: &str,
    prompt_cache_key: &str,
    cache_meter: Arc<crate::transport::KvPrefixCacheMeter>,
    parent_user_prompt: &str,
    embedder: Arc<dyn TextEmbedder>,
    transport: Arc<dyn LlmTransport>,
    cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
) -> (ToolExecOutcome, Vec<WorkerRunSummary>) {
    let reject = |error: String| {
        (
            ToolExecOutcome {
                tool_name: "jobs".to_string(),
                call_id: call_id.to_string(),
                arguments: args.clone(),
                output: json!({"error": error}).to_string(),
                succeeded: false,
                command_failed: true,
                check_errors: None,
                files_read: Vec::new(),
                files_mutated: Vec::new(),
            },
            Vec::new(),
        )
    };
    let action = args.get("action").and_then(Value::as_str).unwrap_or("");
    if action != "run_parallel_workers" {
        return reject(format!(
            "Unsupported jobs action '{action}'. Use 'run_parallel_workers'."
        ));
    }
    let raw_workers = match args.get("workers").and_then(Value::as_array) {
        Some(arr) if !arr.is_empty() => arr,
        _ => return reject("'workers' must be a non-empty array".into()),
    };
    let max_workers = parent_config.budgets.max_parallel_workers.max(1);
    let limit = batch_limit(max_workers);
    if raw_workers.len() > limit {
        return reject(format!(
            "Requested {} jobs, exceeding batch limit {limit}",
            raw_workers.len()
        ));
    }

    let mut parsed_specs = Vec::with_capacity(raw_workers.len());
    let mut assigned = HashSet::new();
    for item in raw_workers {
        let spec = match serde_json::from_value::<WorkerSpec>(item.clone()) {
            Ok(spec) => spec,
            Err(e) => return reject(format!("Invalid worker spec: {e}")),
        };
        // Only admit overflow when jobs have explicit, disjoint scopes.
        if raw_workers.len() > max_workers {
            if spec.inputs.is_empty() {
                return reject("Queued jobs require explicit inputs".into());
            }
            for input in &spec.inputs {
                let Some((_, path)) =
                    input_path(input).and_then(|p| resolve_confined_path(parent_workspace, p).ok())
                else {
                    return reject("Invalid queued input".into());
                };
                if path.is_empty() || !assigned.insert(path) {
                    return reject("Queued jobs need disjoint file paths".into());
                }
            }
        }
        parsed_specs.push(spec);
    }

    let batch_root = parent_workspace
        .join(".spec-ai-next-jobs")
        .join(format!("batch-{call_id}"));
    // The remaining specs are the FIFO queue. Stage only when a slot opens.
    let count = parsed_specs.len();
    let mut running = tokio::task::JoinSet::new();
    let mut finished = Vec::with_capacity(count);

    let cancelled = || {
        cancel
            .as_ref()
            .is_some_and(|f| f.load(std::sync::atomic::Ordering::SeqCst))
    };
    for (idx, spec) in parsed_specs.into_iter().enumerate() {
        if running.len() == max_workers {
            finished.push(running.join_next().await.unwrap());
        }
        if cancelled() {
            break;
        }
        let safe_id: String = spec
            .id
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let sandbox = batch_root.join(format!("{idx}_{safe_id}"));
        if let Err(e) = std::fs::create_dir_all(&sandbox) {
            return reject(format!("Failed creating worker sandbox: {e}"));
        }

        // Stage read-only workspace context (up to 64 small files <= 64 KiB so shared traits/types like
        // `src/handler.rs` are readable), plus record owned `spec.inputs` for write confinement & inline snapshot.
        let mut staged_digests: HashMap<String, String> = HashMap::new();
        let mut owned_inputs: Vec<String> = Vec::new();
        stage_readonly_workspace_context(parent_workspace, &sandbox, &mut staged_digests);

        let mut inline_snapshots = String::new();
        for inp in &spec.inputs {
            let Some(raw_p) = input_path(inp) else {
                continue;
            };
            let Ok((src_full, rel)) = resolve_confined_path(parent_workspace, raw_p) else {
                continue;
            };
            if !owned_inputs.contains(&rel) {
                owned_inputs.push(rel.clone());
            }
            if let Ok(bytes) = std::fs::read(&src_full) {
                let digest = blake3::hash(&bytes).to_hex().to_string();
                let dst = sandbox.join(&rel);
                if let Some(parent) = dst.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let _ = std::fs::write(&dst, &bytes);
                if bytes.len() <= 2_048
                    && !bytes.contains(&0)
                    && inline_snapshots.len() < 4_096
                    && let Ok(utf8) = std::str::from_utf8(&bytes)
                {
                    inline_snapshots.push_str(&format!("\n--- {rel} ---\n{utf8}\n"));
                }
                staged_digests.insert(rel, digest);
            }
        }

        let mut worker_cfg = parent_config.clone();
        // Advertise the exact same `[tools + System]` KV prefix already warmed by the parent
        // supervisor and route via the shared `prompt_cache_key`; `L4ToolGate` deterministically
        // blocks `shell` (`allow_shell == false`) and recursive `jobs` (`delegation_depth == 1`).
        worker_cfg.parent_tool_flags = Some(
            parent_config
                .parent_tool_flags
                .unwrap_or((parent_config.allow_shell, parent_config.enable_fan_out)),
        );
        worker_cfg.parent_system_block = Some(parent_system_block.to_string());
        worker_cfg.prompt_cache_key = Some(prompt_cache_key.to_string());
        worker_cfg.enable_fan_out = false;
        worker_cfg.allow_shell = false; // Workers perform focused file read/search/edit slices.
        worker_cfg.budgets.max_steps = parent_config.budgets.worker_max_steps.max(2);
        worker_cfg.control.online_learning = false;
        worker_cfg.worker_owned_paths = owned_inputs.clone();

        let reference =
            mask_sibling_paths_in_reference(parent_user_prompt, &owned_inputs, &staged_digests);
        let mut prompt = format!(
            "Isolated worker. Edit ONLY {owned_inputs:?}. Finish briefly.\nReference: {reference}\nTask: {}",
            spec.task
        );
        if !inline_snapshots.is_empty() {
            prompt.push_str("\nEdit directly without re-reading these files:");
            prompt.push_str(&inline_snapshots);
        }

        let emb = embedder.clone();
        let tr = transport.clone();
        let flag = cancel.clone();
        let meter = cache_meter.clone();

        running.spawn(async move {
            let mut worker =
                NextAgent::with_delegation_depth(sandbox.clone(), worker_cfg, emb, tr, 1);
            worker.set_cache_meter(meter);
            worker.set_cancel_flag(flag);
            let run_res = worker.run_turn(&prompt).await;
            (idx, spec, sandbox, staged_digests, owned_inputs, run_res)
        });
    }
    while let Some(result) = running.join_next().await {
        finished.push(result);
    }

    // Apply in submission order against the same parent snapshot, even when jobs finish out of order.
    let mut finished: Vec<_> = finished.into_iter().flatten().collect();
    finished.sort_unstable_by_key(|job| job.0);
    let mut summaries = Vec::with_capacity(count);
    let mut applied_paths = Vec::new();
    let mut all_ok = finished.len() == count && !cancelled();

    for (_, spec, sandbox, staged_digests, owned_inputs, result) in finished {
        let Ok(report) = result else {
            all_ok = false;
            continue;
        };
        all_ok &= report.completed_cleanly;

        // Collect modified or newly created files in `sandbox` relative to `staged_digests`.
        let mut artifacts = Vec::new();
        let mut digest_conflicts = 0usize;
        for entry in walkdir::WalkDir::new(&sandbox)
            .into_iter()
            .filter_map(Result::ok)
            .filter(|e| e.file_type().is_file())
        {
            let Ok(rel_path) = entry.path().strip_prefix(&sandbox) else {
                continue;
            };
            let rel_str = rel_path.to_string_lossy().replace('\\', "/");
            let Ok(new_bytes) = std::fs::read(entry.path()) else {
                continue;
            };
            let new_digest = blake3::hash(&new_bytes).to_hex().to_string();
            let action_kind = match staged_digests.get(&rel_str) {
                Some(old_digest) if old_digest == &new_digest => continue, // Unchanged
                Some(_) => "modified",
                None => "added",
            };

            let mut had_conflict = false;
            let allowed_write = owned_inputs.is_empty() || owned_inputs.contains(&rel_str);
            let applied = spec.apply
                && !cancelled()
                && report.stop_reason != "cancelled"
                && allowed_write
                && apply_worker_artifact_to_parent(
                    parent_workspace,
                    &rel_str,
                    &new_bytes,
                    &staged_digests,
                    &mut applied_paths,
                    &mut all_ok,
                    &mut had_conflict,
                );
            if had_conflict {
                digest_conflicts += 1;
            }

            let preview = if !new_bytes.contains(&0) {
                std::str::from_utf8(&new_bytes)
                    .ok()
                    .map(|s| s.chars().take(240).collect::<String>())
            } else {
                None
            };

            artifacts.push(WorkerArtifactRecord {
                path: rel_str,
                action: action_kind.to_string(),
                bytes: new_bytes.len(),
                blake3_digest: new_digest,
                applied_to_parent: applied,
                preview,
            });
        }

        let regimes_used: Vec<String> = report
            .steps
            .iter()
            .map(|s| {
                s.l3.applied_regime
                    .map_or("abstained", |r| r.as_str())
                    .to_string()
            })
            .collect();
        let models_used: Vec<String> = report
            .steps
            .iter()
            .map(|s| s.l3.dispatch.model.clone())
            .collect();

        summaries.push(WorkerRunSummary {
            worker_id: spec.id,
            succeeded: report.completed_cleanly,
            response: report.final_response.clone(),
            steps_taken: report.steps.len(),
            regimes_used,
            models_used,
            artifacts,
            digest_conflicts,
            report,
        });
    }

    let _ = std::fs::remove_dir_all(&batch_root);

    let wire_summary: Vec<Value> = summaries
        .iter()
        .map(|w| {
            json!({
                "worker_id": w.worker_id,
                "succeeded": w.succeeded,
                // Keep diagnostics and digests on WorkerRunSummary, outside the model context.
                "artifacts": w.artifacts.iter().map(|a| json!({
                    "path": a.path, "applied_to_parent": a.applied_to_parent,
                    "bytes": a.bytes, "preview": a.preview,
                })).collect::<Vec<_>>(),
                "summary": w.response,
            })
        })
        .collect();

    let outcome = ToolExecOutcome {
        tool_name: "jobs".to_string(),
        call_id: call_id.to_string(),
        arguments: args.clone(),
        output: json!({
            "all_succeeded": all_ok,
            "applied_files": applied_paths,
            "workers": wire_summary,
        })
        .to_string(),
        succeeded: all_ok,
        command_failed: !all_ok,
        check_errors: None,
        files_read: Vec::new(),
        files_mutated: applied_paths,
    };

    (outcome, summaries)
}

fn apply_worker_artifact_to_parent(
    parent_workspace: &Path,
    rel_str: &str,
    new_bytes: &[u8],
    staged_digests: &HashMap<String, String>,
    applied_paths: &mut Vec<String>,
    all_ok: &mut bool,
    had_conflict: &mut bool,
) -> bool {
    let Ok((parent_dst, _)) = resolve_confined_path(parent_workspace, rel_str) else {
        return false;
    };
    let digest_ok = match staged_digests.get(rel_str) {
        Some(expected_base) => std::fs::read(&parent_dst)
            .map(|cur| blake3::hash(&cur).to_hex().as_str() == expected_base)
            .unwrap_or(false),
        None => !parent_dst.exists(),
    };
    if !digest_ok {
        *all_ok = false;
        *had_conflict = true;
        debug_worker_conflict_tripwire(rel_str);
        return false;
    }
    if let Some(p) = parent_dst.parent() {
        let _ = std::fs::create_dir_all(p);
    }
    if std::fs::write(&parent_dst, new_bytes).is_err() {
        return false;
    }
    let rel_owned = rel_str.to_string();
    if !applied_paths.contains(&rel_owned) {
        applied_paths.push(rel_owned);
    }
    true
}

/// Replace non-owned sibling workspace paths in `parent_prompt` with `<sibling-file>` so workers
/// retain the parent's full domain instructions inside `User` (keeping `[tools + System]` 100%
/// identical to the parent's warm KV prefix) without inflating `L1`/`L3` explicit-file counts or
/// tempting the worker to touch sibling slices.
fn mask_sibling_paths_in_reference(
    parent_prompt: &str,
    owned_inputs: &[String],
    staged_digests: &HashMap<String, String>,
) -> String {
    let mut out = parent_prompt.to_string();
    let mut siblings: Vec<&str> = staged_digests
        .keys()
        .filter(|rel| !owned_inputs.contains(*rel))
        .map(String::as_str)
        .collect();
    // Replace longer paths before shorter basenames so `src/mod_a.py` masks cleanly before `mod_a.py`.
    siblings.sort_by_key(|b| std::cmp::Reverse(b.len()));
    for sib in siblings {
        out = out.replace(sib, "<sibling-file>");
        if let Some(base) = Path::new(sib).file_name().and_then(|n| n.to_str())
            && !owned_inputs
                .iter()
                .any(|own| Path::new(own).file_name().and_then(|n| n.to_str()) == Some(base))
        {
            out = out.replace(base, "<sibling-file>");
        }
    }
    out
}

fn stage_readonly_workspace_context(
    parent_workspace: &Path,
    sandbox: &Path,
    staged_digests: &mut HashMap<String, String>,
) {
    let mut staged_count = 0usize;
    for entry in walkdir::WalkDir::new(parent_workspace)
        .max_depth(6)
        .into_iter()
        .filter_entry(|e| {
            let name = e.file_name().to_string_lossy();
            !matches!(
                name.as_ref(),
                ".git" | "target" | "node_modules" | "__pycache__" | ".spec-ai-next-jobs"
            )
        })
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_file())
    {
        if staged_count >= 64 {
            break;
        }
        let Ok(rel_path) = entry.path().strip_prefix(parent_workspace) else {
            continue;
        };
        let Ok(bytes) = std::fs::read(entry.path()) else {
            continue;
        };
        if bytes.len() > 65_536 || bytes.contains(&0) {
            continue;
        }
        let rel_str = rel_path.to_string_lossy().replace('\\', "/");
        let dst = sandbox.join(&rel_str);
        if let Some(p) = dst.parent() {
            let _ = std::fs::create_dir_all(p);
        }
        if std::fs::write(&dst, &bytes).is_ok() {
            let digest = blake3::hash(&bytes).to_hex().to_string();
            staged_digests.insert(rel_str, digest);
            staged_count += 1;
        }
    }
}
