//! Workspace-confined coding tools (`rg`, `file_read`, `file_edit`, `file_write`, `shell`, `jobs`).
//!
//! `rg` is implemented directly in pure Rust (`walkdir` + line matcher) so searches never fail
//! when an external `rg` binary is absent from `PATH` in minimal containers or subprocesses.

pub mod fanout;

use crate::transport::ToolSpec;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;
use tokio::process::Command;
use walkdir::WalkDir;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolExecOutcome {
    pub tool_name: String,
    pub call_id: String,
    pub arguments: Value,
    pub output: String,
    pub succeeded: bool,
    /// True when `shell` exited non-zero even though the tool RPC itself executed.
    pub command_failed: bool,
    /// Parsed compiler/unittest error count when a verification command ran.
    pub check_errors: Option<usize>,
    /// Workspace-relative paths read during this call.
    pub files_read: Vec<String>,
    /// Workspace-relative paths mutated during this call.
    pub files_mutated: Vec<String>,
}

pub const EDIT_RECEIPT: &str =
    " Verified on disk: one exact replacement, all other bytes unchanged.";

impl ToolExecOutcome {
    /// Safe categories shared by monitor traces and the failure course.
    pub fn failure_reason(&self) -> Option<&'static str> {
        if self.succeeded && !self.command_failed {
            return None;
        }
        Some(if self.output.starts_with("L4_GATE_BLOCKED:") {
            "Blocked by tool gate"
        } else if self.output.starts_with("POLICY_") {
            "Blocked by policy"
        } else if self.tool_name == "file_edit" && self.output.contains("'old_string' not found") {
            "Exact text not found"
        } else if self.tool_name == "file_edit" && self.output.contains("'old_string' matched") {
            "Multiple matches"
        } else if self.command_failed && self.tool_name == "shell" {
            "Command failed"
        } else {
            "Tool failed"
        })
    }

    pub fn verified_edit(&self) -> bool {
        self.succeeded && self.tool_name == "file_edit" && self.output.ends_with(EDIT_RECEIPT)
    }
}

/// Build the canonical tool specifications advertised to the LLM.
///
/// Tool order is kept strictly invariant across steps regardless of `_highlight_jobs_first` so
/// regime transitions (`Scout` ↔ `FanOutDecompose` ↔ `PreciseEdit`) never invalidate the provider
/// KV prefix cache over `tools`.
pub fn builtin_tool_specs(
    allow_shell: bool,
    include_jobs: bool,
    _highlight_jobs_first: bool,
) -> Vec<ToolSpec> {
    let mut tools = vec![
        ToolSpec {
            name: "rg".to_string(),
            description: "Search workspace files by literal or substring pattern, or list files when `files: true`.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "pattern": { "type": "string", "description": "Pattern to search for (non-empty unless files=true)" },
                    "path": { "type": "string", "description": "Optional workspace-relative subdirectory or file" },
                    "files": { "type": "boolean", "description": "When true, list matching file paths instead of line contents" },
                    "case_insensitive": { "type": "boolean" }
                }
            }),
        },
        ToolSpec {
            name: "file_read".to_string(),
            description: "Read raw file text, preserving indentation and line endings. Offset starts at line 1.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "offset": { "type": "integer", "minimum": 1, "description": "1-indexed start line" },
                    "limit": { "type": "integer", "minimum": 1, "description": "Max lines to return" }
                },
                "required": ["path"]
            }),
        },
        ToolSpec {
            name: "file_edit".to_string(),
            description: "Replace one unique, exact snippet. Copy whitespace exactly from file_read.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "old_string": { "type": "string" },
                    "new_string": { "type": "string" }
                },
                "required": ["path", "old_string", "new_string"]
            }),
        },
        ToolSpec {
            name: "file_write".to_string(),
            description: "Create or overwrite a workspace-relative file.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "content": { "type": "string" }
                },
                "required": ["path", "content"]
            }),
        },
    ];

    if allow_shell {
        tools.push(ToolSpec {
            name: "shell".to_string(),
            description: "Run one short command in the workspace. For multiline or quote-heavy code, use file_write to create a temporary script first, then run it by path. Returns JSON `{stdout, stderr, exit_code}`.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "command": { "type": "string" },
                    "timeout_ms": { "type": "integer", "minimum": 100, "maximum": 120000 }
                },
                "required": ["command"]
            }),
        });
    }

    if include_jobs {
        tools.push(fanout::jobs_tool_spec());
    }

    tools
}

/// Normalize provider-prefixed built-in tool names (e.g. OpenAI Harmony `repo_browser.file_read`
/// or `functions.file_edit`) onto canonical built-in tool names without touching external MCP names.
pub fn normalize_builtin_tool_name(raw: &str) -> &str {
    let stripped = raw
        .strip_prefix("functions.")
        .or_else(|| raw.strip_prefix("repo_browser."))
        .unwrap_or(raw);
    match stripped {
        "rg" | "file_read" | "file_edit" | "file_write" | "shell" | "jobs" => stripped,
        "open_file" if raw.starts_with("repo_browser.") => "file_read",
        "search" if raw.starts_with("repo_browser.") => "rg",
        _ => raw,
    }
}

/// Check whether any path argument in `args` attempts to escape `workspace_root`.
pub fn args_escape_workspace(workspace_root: &Path, tool_name: &str, args: &Value) -> bool {
    let tool_name = normalize_builtin_tool_name(tool_name);
    if matches!(tool_name, "file_read" | "file_edit" | "file_write" | "rg")
        && let Some(raw_path) = args.get("path").and_then(Value::as_str)
        && !raw_path.trim().is_empty()
    {
        return resolve_confined_path(workspace_root, raw_path).is_err();
    }
    if tool_name == "jobs"
        && let Some(workers) = args.get("workers").and_then(Value::as_array)
    {
        return workers
            .iter()
            .filter_map(|w| w.get("inputs").and_then(Value::as_array))
            .flatten()
            .filter_map(|inp| {
                inp.as_str()
                    .or_else(|| inp.get("path").and_then(Value::as_str))
            })
            .any(|p| resolve_confined_path(workspace_root, p).is_err());
    }
    false
}

/// Resolve a workspace-relative (or workspace-prefixed) path strictly inside `workspace_root`.
pub fn resolve_confined_path(
    workspace_root: &Path,
    raw: &str,
) -> Result<(PathBuf, String), String> {
    let canon_root = workspace_root
        .canonicalize()
        .unwrap_or_else(|_| workspace_root.to_path_buf());
    let candidate = Path::new(raw.trim());

    let rel_path = if candidate.is_absolute() {
        let canon_cand = candidate
            .canonicalize()
            .unwrap_or_else(|_| candidate.to_path_buf());
        canon_cand
            .strip_prefix(&canon_root)
            .map_err(|_| format!("Path '{raw}' is outside workspace {}", canon_root.display()))?
            .to_path_buf()
    } else {
        let mut clean = PathBuf::new();
        for comp in candidate.components() {
            match comp {
                Component::CurDir => {},
                Component::Normal(seg) => clean.push(seg),
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err(format!("Path '{raw}' cannot traverse above workspace root"));
                },
            }
        }
        clean
    };

    let full = canon_root.join(&rel_path);
    // Verify existing symlink ancestors do not jump outside `canon_root`.
    let mut probe = full.as_path();
    while let Some(parent) = probe.parent() {
        if parent.exists() {
            if let Ok(canon_parent) = parent.canonicalize()
                && !canon_parent.starts_with(&canon_root)
            {
                return Err(format!("Symlink in '{raw}' escapes workspace root"));
            }
            break;
        }
        probe = parent;
    }

    let rel_str = rel_path.to_string_lossy().replace('\\', "/");
    Ok((full, rel_str))
}

/// Execute one non-`jobs` built-in tool inside `workspace_root`.
pub async fn execute_builtin_tool(
    workspace_root: &Path,
    call_id: &str,
    tool_name: &str,
    args: &Value,
    max_output_bytes: usize,
) -> ToolExecOutcome {
    match normalize_builtin_tool_name(tool_name) {
        "rg" => exec_rg(workspace_root, call_id, args, max_output_bytes),
        "file_read" => exec_file_read(workspace_root, call_id, args, max_output_bytes),
        "file_edit" => exec_file_edit(workspace_root, call_id, args),
        "file_write" => exec_file_write(workspace_root, call_id, args),
        "shell" => exec_shell(workspace_root, call_id, args, max_output_bytes, &[]).await,
        other => ToolExecOutcome {
            tool_name: other.to_string(),
            call_id: call_id.to_string(),
            arguments: args.clone(),
            output: format!("Unknown tool '{other}'"),
            succeeded: false,
            command_failed: true,
            check_errors: None,
            files_read: Vec::new(),
            files_mutated: Vec::new(),
        },
    }
}

fn exec_rg(
    workspace_root: &Path,
    call_id: &str,
    args: &Value,
    max_output_bytes: usize,
) -> ToolExecOutcome {
    let list_files = args.get("files").and_then(Value::as_bool).unwrap_or(false);
    let case_insensitive = args
        .get("case_insensitive")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let pattern = args.get("pattern").and_then(Value::as_str).unwrap_or("");
    let needle = if case_insensitive {
        pattern.to_ascii_lowercase()
    } else {
        pattern.to_string()
    };

    let search_root = match args.get("path").and_then(Value::as_str) {
        Some(p) if !p.trim().is_empty() => match resolve_confined_path(workspace_root, p) {
            Ok((full, _)) => full,
            Err(e) => return tool_err("rg", call_id, args, e),
        },
        _ => workspace_root.to_path_buf(),
    };

    let canon_ws = workspace_root
        .canonicalize()
        .unwrap_or_else(|_| workspace_root.to_path_buf());
    let mut lines_out = Vec::new();

    for entry in WalkDir::new(&search_root)
        .max_depth(8)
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
        let full = entry
            .path()
            .canonicalize()
            .unwrap_or_else(|_| entry.path().to_path_buf());
        let rel = full
            .strip_prefix(&canon_ws)
            .unwrap_or(entry.path())
            .to_string_lossy()
            .replace('\\', "/");

        if list_files {
            if needle.is_empty()
                || (case_insensitive && rel.to_ascii_lowercase().contains(&needle))
                || (!case_insensitive && rel.contains(&needle))
            {
                lines_out.push(rel);
                if lines_out.len() >= 300 {
                    break;
                }
            }
            continue;
        }

        let Ok(bytes) = std::fs::read(entry.path()) else {
            continue;
        };
        if bytes.contains(&0) {
            continue; // skip binary files
        }
        let text = String::from_utf8_lossy(&bytes);
        for (line_idx, line) in text.lines().enumerate() {
            let matched = if case_insensitive {
                line.to_ascii_lowercase().contains(&needle)
            } else {
                line.contains(&needle)
            };
            if matched {
                lines_out.push(format!("{rel}:{}:{}", line_idx + 1, line));
                if lines_out.len() >= 250 {
                    break;
                }
            }
        }
        if lines_out.len() >= 250 {
            break;
        }
    }

    let joined = if lines_out.is_empty() {
        "No matches found.".to_string()
    } else {
        lines_out.join("\n")
    };
    ToolExecOutcome {
        tool_name: "rg".to_string(),
        call_id: call_id.to_string(),
        arguments: args.clone(),
        output: clamp_middle(&joined, max_output_bytes),
        succeeded: true,
        command_failed: false,
        check_errors: None,
        files_read: Vec::new(),
        files_mutated: Vec::new(),
    }
}

fn exec_file_read(
    workspace_root: &Path,
    call_id: &str,
    args: &Value,
    max_output_bytes: usize,
) -> ToolExecOutcome {
    let Some(raw_path) = args.get("path").and_then(Value::as_str) else {
        return tool_err("file_read", call_id, args, "Missing 'path'");
    };
    let (full, rel) = match resolve_confined_path(workspace_root, raw_path) {
        Ok(pair) => pair,
        Err(e) => return tool_err("file_read", call_id, args, e),
    };
    let content = match std::fs::read_to_string(&full) {
        Ok(c) => c,
        Err(e) => {
            return tool_err(
                "file_read",
                call_id,
                args,
                format!("Cannot read '{rel}': {e}"),
            );
        },
    };
    let start_line = args
        .get("offset")
        .and_then(Value::as_u64)
        .unwrap_or(1)
        .max(1) as usize;
    let limit = args
        .get("limit")
        .and_then(Value::as_u64)
        .unwrap_or(400)
        .clamp(1, 2_000) as usize;

    // Slice the original text so copying it into file_edit is lossless, including CRLF.
    let mut lines = content.split_inclusive('\n');
    let start: usize = lines.by_ref().take(start_line - 1).map(str::len).sum();
    let len: usize = lines.take(limit).map(str::len).sum();
    let text = &content[start..start + len];

    ToolExecOutcome {
        tool_name: "file_read".to_string(),
        call_id: call_id.to_string(),
        arguments: args.clone(),
        output: clamp_middle(text, max_output_bytes),
        succeeded: true,
        command_failed: false,
        check_errors: None,
        files_read: vec![rel],
        files_mutated: Vec::new(),
    }
}

fn exec_file_edit(workspace_root: &Path, call_id: &str, args: &Value) -> ToolExecOutcome {
    let Some(raw_path) = args.get("path").and_then(Value::as_str) else {
        return tool_err("file_edit", call_id, args, "Missing 'path'");
    };
    let Some(old_s) = args.get("old_string").and_then(Value::as_str) else {
        return tool_err("file_edit", call_id, args, "Missing 'old_string'");
    };
    let Some(new_s) = args.get("new_string").and_then(Value::as_str) else {
        return tool_err("file_edit", call_id, args, "Missing 'new_string'");
    };
    if old_s.is_empty() {
        return tool_err("file_edit", call_id, args, "'old_string' must be non-empty");
    }
    let (full, rel) = match resolve_confined_path(workspace_root, raw_path) {
        Ok(pair) => pair,
        Err(e) => return tool_err("file_edit", call_id, args, e),
    };
    let existing = match std::fs::read_to_string(&full) {
        Ok(c) => c,
        Err(e) => {
            return tool_err(
                "file_edit",
                call_id,
                args,
                format!("Cannot read '{rel}': {e}"),
            );
        },
    };
    let count = existing.matches(old_s).count();
    if count == 0 {
        return tool_err(
            "file_edit",
            call_id,
            args,
            format!(
                "'old_string' not found in '{rel}'. Retry with exact text from file_read. Encode each line break as \\n in JSON, preserving whitespace."
            ),
        );
    }
    if count > 1 {
        return tool_err(
            "file_edit",
            call_id,
            args,
            format!(
                "'old_string' matched {count} places in '{rel}'. Include a unique adjacent line unchanged in both strings. Encode each line break as \\n in JSON."
            ),
        );
    }
    let updated = existing.replacen(old_s, new_s, 1);
    if let Err(e) = std::fs::write(&full, &updated) {
        return tool_err(
            "file_edit",
            call_id,
            args,
            format!("Write failed on '{rel}': {e}"),
        );
    }

    let mut output = format!(
        "Updated {rel} ({} -> {} bytes).",
        existing.len(),
        updated.len()
    );
    // Bound readback even if another process replaces the file between write and check.
    if updated.len() <= 64 * 1024
        && let Ok(file) = std::fs::File::open(&full)
    {
        use std::io::Read;
        let mut bytes = Vec::with_capacity(updated.len() + 1);
        if file
            .take(updated.len() as u64 + 1)
            .read_to_end(&mut bytes)
            .is_ok()
            && bytes == updated.as_bytes()
        {
            output.push_str(EDIT_RECEIPT);
        }
    }
    ToolExecOutcome {
        tool_name: "file_edit".to_string(),
        call_id: call_id.to_string(),
        arguments: args.clone(),
        output,
        succeeded: true,
        command_failed: false,
        check_errors: None,
        files_read: Vec::new(),
        files_mutated: vec![rel],
    }
}

fn exec_file_write(workspace_root: &Path, call_id: &str, args: &Value) -> ToolExecOutcome {
    let Some(raw_path) = args.get("path").and_then(Value::as_str) else {
        return tool_err("file_write", call_id, args, "Missing 'path'");
    };
    let Some(content) = args.get("content").and_then(Value::as_str) else {
        return tool_err("file_write", call_id, args, "Missing 'content'");
    };
    let (full, rel) = match resolve_confined_path(workspace_root, raw_path) {
        Ok(pair) => pair,
        Err(e) => return tool_err("file_write", call_id, args, e),
    };
    if let Some(parent) = full.parent()
        && let Err(e) = std::fs::create_dir_all(parent)
    {
        return tool_err("file_write", call_id, args, format!("mkdir failed: {e}"));
    }
    if let Err(e) = std::fs::write(&full, content) {
        return tool_err(
            "file_write",
            call_id,
            args,
            format!("Write failed on '{rel}': {e}"),
        );
    }

    ToolExecOutcome {
        tool_name: "file_write".to_string(),
        call_id: call_id.to_string(),
        arguments: args.clone(),
        output: format!("Wrote {} bytes to {rel}.", content.len()),
        succeeded: true,
        command_failed: false,
        check_errors: None,
        files_read: Vec::new(),
        files_mutated: vec![rel],
    }
}

pub(crate) async fn exec_shell(
    workspace_root: &Path,
    call_id: &str,
    args: &Value,
    max_output_bytes: usize,
    private_env: &[String],
) -> ToolExecOutcome {
    let Some(cmd) = args.get("command").and_then(Value::as_str) else {
        return tool_err("shell", call_id, args, "Missing 'command'");
    };
    let timeout_ms = args
        .get("timeout_ms")
        .and_then(Value::as_u64)
        .unwrap_or(30_000)
        .clamp(100, 120_000);

    let mut command = Command::new("/bin/sh");
    for name in private_env {
        command.env_remove(name);
    }
    command
        .arg("-c")
        .arg(cmd)
        .current_dir(workspace_root)
        .kill_on_drop(true)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    #[cfg(unix)]
    command.process_group(0);
    let child = match command.spawn() {
        Ok(child) => child,
        Err(err) => {
            return tool_err(
                "shell",
                call_id,
                args,
                format!("Failed to spawn shell: {err}"),
            );
        },
    };
    // Dropping wait_with_output only kills the shell itself. Also stop its pipeline on
    // timeout or when the enclosing turn drops this future.
    #[cfg(unix)]
    struct GroupGuard(Option<rustix::process::Pid>);
    #[cfg(unix)]
    impl Drop for GroupGuard {
        fn drop(&mut self) {
            use rustix::process::{Signal, kill_process_group};
            if let Some(pid) = self.0 {
                let _ = kill_process_group(pid, Signal::KILL);
            }
        }
    }
    #[cfg(unix)]
    let mut group = GroupGuard(
        child
            .id()
            .and_then(|id| rustix::process::Pid::from_raw(id as i32)),
    );
    let res =
        tokio::time::timeout(Duration::from_millis(timeout_ms), child.wait_with_output()).await;
    #[cfg(unix)]
    if matches!(res, Ok(Ok(_))) {
        group.0 = None;
    }
    match res {
        Ok(Ok(out)) => {
            let exit_code = out.status.code().unwrap_or(-1);
            let stdout = clamp_middle(&String::from_utf8_lossy(&out.stdout), max_output_bytes / 2);
            let stderr = clamp_middle(&String::from_utf8_lossy(&out.stderr), max_output_bytes / 2);
            let missing_env = is_missing_runner_or_manifest(exit_code, &stdout, &stderr);
            let is_verify = is_verification_command(cmd) && !missing_env;
            let check_errors = if is_verify {
                Some(parse_verification_errors(&stdout, &stderr, exit_code == 0))
            } else {
                None
            };
            let payload = if missing_env {
                json!({
                    "stdout": stdout,
                    "stderr": stderr,
                    "exit_code": exit_code,
                    "note": "No project manifest or test runner found for this probe in workspace root; do not keep searching for missing manifests outside the workspace. If requested file edits are complete, finish with your summary.",
                })
                .to_string()
            } else {
                json!({
                    "stdout": stdout,
                    "stderr": stderr,
                    "exit_code": exit_code,
                })
                .to_string()
            };

            ToolExecOutcome {
                tool_name: "shell".to_string(),
                call_id: call_id.to_string(),
                arguments: args.clone(),
                output: payload,
                succeeded: true,
                command_failed: exit_code != 0 && !missing_env,
                check_errors,
                files_read: Vec::new(),
                files_mutated: Vec::new(),
            }
        },
        Ok(Err(e)) => tool_err(
            "shell",
            call_id,
            args,
            format!("Failed to spawn shell: {e}"),
        ),
        Err(_) => tool_err(
            "shell",
            call_id,
            args,
            format!("Command timed out after {timeout_ms} ms"),
        ),
    }
}

pub fn is_verification_command(cmd: &str) -> bool {
    let low = cmd.to_ascii_lowercase();
    let has_rustc_test = low.contains("rustc ") && low.contains("--test");
    has_rustc_test
        || [
            "cargo test",
            "cargo check",
            "cargo clippy",
            "cargo nextest",
            "cargo lint",
            "pytest",
            "unittest",
            "npm test",
            "go test",
            "make test",
        ]
        .iter()
        .any(|k| low.contains(k))
}

fn is_missing_runner_or_manifest(exit_code: i32, stdout: &str, stderr: &str) -> bool {
    if exit_code == 0 {
        return false;
    }
    let low = format!("{stdout}\n{stderr}").to_ascii_lowercase();
    let missing_manifest = low.contains("could not find `cargo.toml`")
        || low.contains("could not find cargo.toml")
        || low.contains("enoent: no such file or directory, open") && low.contains("package.json")
        || low.contains("no rule to make target 'test'")
        || low.contains("no targets specified and no makefile found");
    let missing_test_cli = exit_code == 127
        && ["pytest", "cargo", "npm", "pnpm", "yarn", "go", "make"]
            .iter()
            .any(|bin| {
                low.contains(&format!("{bin}: command not found"))
                    || low.contains(&format!("{bin}: not found"))
            });
    missing_manifest || missing_test_cli
}

pub fn parse_verification_errors(stdout: &str, stderr: &str, exit_ok: bool) -> usize {
    if exit_ok {
        return 0;
    }
    let combined = format!("{stdout}\n{stderr}");
    let mut rust_errs = 0usize;
    let mut test_errs = 0usize;
    for line in combined.lines() {
        let t = line.trim();
        if (t.starts_with("error[E") || t.starts_with("error:"))
            && !t.starts_with("error: could not compile")
            && !t.starts_with("error: test failed")
        {
            rust_errs += 1;
        } else if t.starts_with("FAILED (") {
            test_errs += parse_failed_banner_count(t);
        } else if t.starts_with("FAIL:") || t.starts_with("ERROR:") || t.ends_with("... FAILED") {
            test_errs += 1;
        }
    }
    rust_errs.max(test_errs).max(1)
}

fn parse_failed_banner_count(banner: &str) -> usize {
    let mut count = 0usize;
    for key in ["failures=", "errors="] {
        let Some(rest) = banner.split(key).nth(1) else {
            continue;
        };
        let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
        if let Ok(n) = digits.parse::<usize>() {
            count += n;
        }
    }
    count
}

pub fn clamp_middle(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes || max_bytes < 128 {
        return text.to_string();
    }
    let half = (max_bytes - 64) / 2;
    let head_end = text.floor_char_boundary(half);
    let tail_start = text.ceil_char_boundary(text.len() - half);
    format!(
        "{}\n... [truncated {} bytes] ...\n{}",
        &text[..head_end],
        tail_start.saturating_sub(head_end),
        &text[tail_start..]
    )
}

pub(crate) fn tool_err(
    tool: &str,
    call_id: &str,
    args: &Value,
    msg: impl Into<String>,
) -> ToolExecOutcome {
    ToolExecOutcome {
        tool_name: tool.to_string(),
        call_id: call_id.to_string(),
        arguments: args.clone(),
        output: json!({ "error": msg.into() }).to_string(),
        succeeded: false,
        command_failed: true,
        check_errors: None,
        files_read: Vec::new(),
        files_mutated: Vec::new(),
    }
}

#[cfg(test)]
mod read_tests {
    use super::*;

    #[test]
    fn only_successful_bounded_edits_report_byte_verification() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("input");
        let edit = || {
            exec_file_edit(
                dir.path(),
                "e",
                &json!({"path":"input","old_string":"one","new_string":"two"}),
            )
        };
        std::fs::write(&file, "one and one").unwrap();
        let ambiguous = edit();
        assert_eq!(ambiguous.failure_reason(), Some("Multiple matches"));
        assert!(!ambiguous.verified_edit());
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "one and one");
        std::fs::write(&file, format!("one{}", "x".repeat(65536))).unwrap();
        let large = edit();
        assert!(large.succeeded && !large.verified_edit());
        std::fs::write(&file, "one\r\n").unwrap();
        assert!(edit().verified_edit());
        assert_eq!(edit().failure_reason(), Some("Exact text not found"));
    }

    #[test]
    fn raw_ranges_round_trip_through_exact_edit() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("sample");
        let text = "head\r\n  λ\r\n\tvalue\r\ntail";
        std::fs::write(&file, text).unwrap();
        let read = |offset, limit| {
            exec_file_read(
                dir.path(),
                "r",
                &json!({"path":"sample","offset":offset,"limit":limit}),
                2048,
            )
            .output
        };
        assert_eq!(read(1, 400), text);
        assert_eq!(read(9, 1), "");
        let range = read(2, 2);
        assert_eq!(range, "  λ\r\n\tvalue\r\n");
        assert!(
            exec_file_edit(
                dir.path(),
                "e",
                &json!({
                    "path":"sample","old_string":range,"new_string":"fixed\r\n"
                })
            )
            .succeeded
        );
        assert_eq!(
            std::fs::read_to_string(file).unwrap(),
            "head\r\nfixed\r\ntail"
        );
    }
}
