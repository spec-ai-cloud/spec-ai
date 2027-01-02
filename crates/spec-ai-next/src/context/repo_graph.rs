//! Lightweight `[Repo Graph]` worktree indexer & `L1` `DenseHead<10, 2>` salience selector.
//!
//! Activated **only** when `L1IntakeLayer` opens Gate 0 (`repo_graph_top_k > 0`).
//! Combines lexical BM25, `blink` path+declaration cosine similarity, exact/basename
//! match, and path depth into the 10-feature vector scored by `L1`'s 53-repo calibrated
//! `DenseHead<f32, 10, 2>`.

use crate::embed::{BlinkVector, TextEmbedder};
use crate::layers::{L1IntakeLayer, REPO_SALIENCE_DIM};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::Path;
use walkdir::WalkDir;

const MAX_INDEXED_FILES: usize = 400;
const MAX_READ_BYTES_PER_FILE: usize = 12_288;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RankedRepoHub {
    pub rel_path: String,
    pub salience_prob: f32,
    pub features: [f32; REPO_SALIENCE_DIM],
    pub symbols: Vec<String>,
}

/// Count candidate source files in `workspace` without reading file contents (`< 1 ms` on typical repos).
pub fn count_worktree_source_files(workspace: &Path) -> usize {
    WalkDir::new(workspace)
        .max_depth(5)
        .into_iter()
        .filter_entry(|e| !is_ignored_dir(e.file_name().to_string_lossy().as_ref()))
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_file() && is_code_file(e.path()))
        .take(MAX_INDEXED_FILES)
        .count()
}

/// Build and rank top-`k` `[Repo Graph]` hubs using `blink` embeddings + `L1`'s `DenseHead<10, 2>`.
pub fn select_top_repo_hubs(
    workspace: &Path,
    query: &str,
    query_vec: &BlinkVector,
    explicit_files: &[String],
    embedder: &dyn TextEmbedder,
    l1: &L1IntakeLayer,
    top_k: usize,
) -> Vec<RankedRepoHub> {
    if top_k == 0 {
        return Vec::new();
    }
    let query_terms: HashSet<String> = query
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|t| t.len() >= 3)
        .map(|t| t.to_ascii_lowercase())
        .collect();
    let explicit_lower: HashSet<String> = explicit_files
        .iter()
        .map(|p| p.trim_start_matches("./").to_ascii_lowercase())
        .collect();

    struct RawCand {
        rel_path: String,
        bm25_raw: f32,
        blink_path_cos: f32,
        blink_decl_cos: f32,
        exact_hit: f32,
        basename_hit: f32,
        depth_norm: f32,
        is_test: f32,
        symbols: Vec<String>,
    }

    let mut raw_cands = Vec::new();
    for entry in WalkDir::new(workspace)
        .max_depth(5)
        .into_iter()
        .filter_entry(|e| !is_ignored_dir(e.file_name().to_string_lossy().as_ref()))
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_file() && is_code_file(e.path()))
        .take(MAX_INDEXED_FILES)
    {
        let Ok(rel) = entry.path().strip_prefix(workspace) else {
            continue;
        };
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        let rel_low = rel_str.to_ascii_lowercase();
        let basename = entry
            .path()
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        let content = read_prefix_utf8(entry.path(), MAX_READ_BYTES_PER_FILE);
        let symbols = extract_declarations(&content);
        let decl_summary = if symbols.is_empty() {
            rel_str.clone()
        } else {
            format!("{rel_str}: {}", symbols.join(" "))
        };

        let path_vec = embedder.embed(&rel_str);
        let decl_vec = embedder.embed(&decl_summary);
        let blink_path_cos = query_vec.cosine_similarity(&path_vec).max(0.0);
        let blink_decl_cos = query_vec.cosine_similarity(&decl_vec).max(0.0);

        let content_low = content.to_ascii_lowercase();
        let mut lexical_hits = 0usize;
        for term in &query_terms {
            if rel_low.contains(term) {
                lexical_hits += 2;
            } else if content_low.contains(term) {
                lexical_hits += 1;
            }
        }
        let bm25_raw = if query_terms.is_empty() {
            0.0
        } else {
            (lexical_hits as f32 / (query_terms.len() as f32 * 1.5)).min(2.0)
        };

        let exact_hit = if explicit_lower.contains(&rel_low) {
            1.0
        } else {
            0.0
        };
        let basename_hit = if !basename.is_empty() && query_terms.contains(&basename) {
            1.0
        } else {
            0.0
        };
        let depth = rel_str.matches('/').count();
        let depth_norm = 1.0 / (1.0 + depth as f32 * 0.35);
        let is_test = if rel_low.contains("test") || basename.starts_with("test_") {
            1.0
        } else {
            0.0
        };

        raw_cands.push(RawCand {
            rel_path: rel_str,
            bm25_raw,
            blink_path_cos,
            blink_decl_cos,
            exact_hit,
            basename_hit,
            depth_norm,
            is_test,
            symbols,
        });
    }

    if raw_cands.is_empty() {
        return Vec::new();
    }

    // Rank by BM25 and blink_decl_cos to compute local Reciprocal Rank Fusion (`rrf_local`).
    let mut by_bm25: Vec<usize> = (0..raw_cands.len()).collect();
    by_bm25.sort_by(|&a, &b| raw_cands[b].bm25_raw.total_cmp(&raw_cands[a].bm25_raw));
    let mut bm25_rank = vec![0usize; raw_cands.len()];
    for (rank, &idx) in by_bm25.iter().enumerate() {
        bm25_rank[idx] = rank + 1;
    }

    let mut by_blink: Vec<usize> = (0..raw_cands.len()).collect();
    by_blink.sort_by(|&a, &b| {
        raw_cands[b]
            .blink_decl_cos
            .total_cmp(&raw_cands[a].blink_decl_cos)
    });
    let mut blink_rank = vec![0usize; raw_cands.len()];
    for (rank, &idx) in by_blink.iter().enumerate() {
        blink_rank[idx] = rank + 1;
    }

    let mut hubs: Vec<RankedRepoHub> = raw_cands
        .into_iter()
        .enumerate()
        .map(|(idx, c)| {
            let rrf_local = (1.0 / (10.0 + bm25_rank[idx] as f32)
                + 1.0 / (10.0 + blink_rank[idx] as f32))
                * 5.0;
            let features: [f32; REPO_SALIENCE_DIM] = [
                c.bm25_raw,
                c.blink_path_cos,
                c.blink_decl_cos,
                rrf_local.clamp(0.0, 1.0),
                c.exact_hit,
                c.basename_hit,
                0.25, // neutral git touch prior when git log is skipped
                0.50, // neutral recency prior
                c.depth_norm,
                c.is_test,
            ];
            let salience_prob = l1.score_repo_hub(&features);
            RankedRepoHub {
                rel_path: c.rel_path,
                salience_prob,
                features,
                symbols: c.symbols,
            }
        })
        .collect();

    hubs.sort_by(|a, b| b.salience_prob.total_cmp(&a.salience_prob));
    hubs.truncate(top_k);
    hubs
}

/// Render selected hubs as a compact `[Repo Graph]` system block.
pub fn format_repo_graph_block(hubs: &[RankedRepoHub]) -> Option<String> {
    if hubs.is_empty() {
        return None;
    }
    let mut out =
        String::from("[Repo Graph — top structural entrypoints ranked by blink + L1 salience]\n");
    for h in hubs {
        if h.symbols.is_empty() {
            out.push_str(&format!(
                "- {} (salience {:.2})\n",
                h.rel_path, h.salience_prob
            ));
        } else {
            out.push_str(&format!(
                "- {} (salience {:.2}): {}\n",
                h.rel_path,
                h.salience_prob,
                h.symbols.join(", ")
            ));
        }
    }
    Some(out)
}

fn is_ignored_dir(name: &str) -> bool {
    matches!(
        name,
        ".git"
            | "target"
            | "node_modules"
            | "__pycache__"
            | ".venv"
            | "venv"
            | ".spec-ai"
            | ".spec-ai-jobs"
            | "dist"
            | "build"
    )
}

fn is_code_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            matches!(
                ext,
                "rs" | "py"
                    | "ts"
                    | "tsx"
                    | "js"
                    | "go"
                    | "toml"
                    | "kt"
                    | "java"
                    | "c"
                    | "h"
                    | "cpp"
            )
        })
}

fn read_prefix_utf8(path: &Path, max_bytes: usize) -> String {
    let Ok(bytes) = std::fs::read(path) else {
        return String::new();
    };
    let slice = &bytes[..bytes.len().min(max_bytes)];
    String::from_utf8_lossy(slice).into_owned()
}

fn extract_declarations(source: &str) -> Vec<String> {
    let mut decls = Vec::new();
    for line in source.lines() {
        // Only top-level module declarations (not indented trait-impl methods) export cross-file symbols.
        if line.starts_with(char::is_whitespace) {
            continue;
        }
        let Some(ident) = match_declaration_ident(line) else {
            continue;
        };
        if ident.len() >= 2 && !decls.contains(&ident) {
            decls.push(ident);
            if decls.len() >= 8 {
                return decls;
            }
        }
    }
    decls
}

fn match_declaration_ident(trimmed: &str) -> Option<String> {
    for prefix in [
        "pub fn ",
        "pub async fn ",
        "fn ",
        "pub struct ",
        "struct ",
        "pub enum ",
        "pub trait ",
        "def ",
        "async def ",
        "class ",
        "export function ",
        "export class ",
    ] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            let ident: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            return Some(ident);
        }
    }
    None
}

/// Deterministic cross-file import & shared-symbol coupling summary fed into Layer `L3b`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CouplingAnalysis {
    pub candidate_files: Vec<String>,
    /// Directed `(importer, imported_provider, weight)` edges.
    pub edges: Vec<(String, String, f32)>,
    pub edge_density_01: f32,
    pub cut_ratio_01: f32,
    pub max_hub_dependents_ratio: f32,
    pub root_hub_file: Option<String>,
    pub root_hub_already_mutated: bool,
    pub component_ratio_01: f32,
    pub shared_interface_score_01: f32,
    pub blink_dispersion_01: f32,
    pub connected_clusters: Vec<Vec<String>>,
}

/// Extract deterministic `use` / `mod` / exported-symbol coupling edges across `candidates`
/// in `< 1 ms` without spawning an external LSP process.
pub fn analyze_file_coupling(
    workspace: &Path,
    candidates: &[String],
    already_mutated: &HashSet<String>,
    embedder: &dyn TextEmbedder,
) -> CouplingAnalysis {
    let mut files: Vec<String> = Vec::new();
    for raw in candidates {
        let norm = raw.trim_start_matches("./").replace('\\', "/");
        if !norm.is_empty() && workspace.join(&norm).is_file() && !files.contains(&norm) {
            files.push(norm);
        }
    }
    if files.len() < 2 {
        return CouplingAnalysis {
            candidate_files: files,
            ..Default::default()
        };
    }

    let n = files.len();
    let mut contents = Vec::with_capacity(n);
    let mut stems = Vec::with_capacity(n);
    let mut exported_syms: Vec<Vec<String>> = Vec::with_capacity(n);
    let mut has_trait_or_struct = vec![false; n];
    let mut vecs = Vec::with_capacity(n);

    for f in &files {
        let text = read_prefix_utf8(&workspace.join(f), MAX_READ_BYTES_PER_FILE);
        let stem = Path::new(f)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        let decls = extract_declarations(&text);
        let defines_iface = text.lines().any(|l| {
            let t = l.trim_start();
            t.starts_with("pub trait ")
                || t.starts_with("pub struct ")
                || t.starts_with("pub enum ")
        });
        vecs.push(embedder.embed(&text[..text.floor_char_boundary(text.len().min(1_024))]));
        contents.push(text);
        stems.push(stem);
        exported_syms.push(decls);
        if let Some(slot) = has_trait_or_struct.get_mut(contents.len() - 1) {
            *slot = defines_iface;
        }
    }

    let mut edges = Vec::new();
    let mut active_unmutated_edges = 0usize;
    let mut in_dependents = vec![0usize; n];
    let mut parent: Vec<usize> = (0..n).collect();

    for u in 0..n {
        let u_is_crate_entry = matches!(stems[u].as_str(), "lib" | "main" | "mod");
        for v in 0..n {
            if u == v {
                continue;
            }
            let w = compute_directed_import_weight(&contents[u], &stems[v], &exported_syms[v]);
            if w > 0.0 {
                edges.push((files[u].clone(), files[v].clone(), w));
                in_dependents[v] += 1;
                // Once a shared provider `v` has already been updated (or `u` is the top-level crate
                // wiring root `lib.rs`/`main.rs`), it no longer blocks parallel leaf worker slices!
                if !already_mutated.contains(&files[v]) && !u_is_crate_entry {
                    active_unmutated_edges += 1;
                    union_sets(&mut parent, u, v);
                }
            }
        }
    }

    let max_possible = (n * (n - 1)).max(1) as f32;
    let edge_density_01 = (active_unmutated_edges as f32 / max_possible).clamp(0.0, 1.0);

    let (best_hub_idx, &max_dep) = in_dependents
        .iter()
        .enumerate()
        .max_by_key(|&(_, &d)| d)
        .unwrap_or((0, &0));
    let max_hub_dependents_ratio = (max_dep as f32 / (n - 1).max(1) as f32).clamp(0.0, 1.0);
    let root_hub_file = (max_dep >= 2).then(|| files[best_hub_idx].clone());
    let root_hub_already_mutated = root_hub_file
        .as_ref()
        .is_some_and(|h| already_mutated.contains(h));

    let mut groups: std::collections::BTreeMap<usize, Vec<String>> =
        std::collections::BTreeMap::new();
    for (idx, file) in files.iter().enumerate() {
        let root = find_set(&mut parent, idx);
        groups.entry(root).or_default().push(file.clone());
    }
    let connected_clusters: Vec<Vec<String>> = groups.into_values().collect();
    let component_ratio_01 = (connected_clusters.len() as f32 / n as f32).clamp(0.0, 1.0);
    let cut_ratio_01 = (1.0 - component_ratio_01).clamp(0.0, 1.0);
    let shared_interface_score_01 = if max_dep >= 2 && has_trait_or_struct[best_hub_idx] {
        1.0
    } else if max_dep >= 1 {
        0.4
    } else {
        0.0
    };

    let mut pair_disp = 0.0f32;
    let mut pairs = 0usize;
    for i in 0..n {
        for j in (i + 1)..n {
            pair_disp += (1.0 - vecs[i].cosine_similarity(&vecs[j]).clamp(0.0, 1.0)).max(0.0);
            pairs += 1;
        }
    }
    let blink_dispersion_01 = if pairs > 0 {
        (pair_disp / pairs as f32).clamp(0.0, 1.0)
    } else {
        0.5
    };

    CouplingAnalysis {
        candidate_files: files,
        edges,
        edge_density_01,
        cut_ratio_01,
        max_hub_dependents_ratio,
        root_hub_file,
        root_hub_already_mutated,
        component_ratio_01,
        shared_interface_score_01,
        blink_dispersion_01,
        connected_clusters,
    }
}

fn compute_directed_import_weight(
    importer_src: &str,
    provider_stem: &str,
    provider_symbols: &[String],
) -> f32 {
    let mut weight = 0.0f32;
    if !provider_stem.is_empty() && provider_stem != "mod" && provider_stem != "lib" {
        let use_pat_a = format!("::{provider_stem}::");
        let use_pat_b = format!("use {provider_stem}::");
        let mod_pat = format!("mod {provider_stem};");
        let py_pat = format!("from {provider_stem} import");
        if importer_src.contains(&use_pat_a)
            || importer_src.contains(&use_pat_b)
            || importer_src.contains(&mod_pat)
            || importer_src.contains(&py_pat)
        {
            weight += 1.0;
        }
    }
    let shared_syms = provider_symbols
        .iter()
        .filter(|sym| sym.len() >= 4 && importer_src.contains(sym.as_str()))
        .count();
    if shared_syms > 0 {
        weight += (shared_syms as f32 * 0.45).min(1.0);
    }
    weight
}

fn find_set(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

fn union_sets(parent: &mut [usize], a: usize, b: usize) {
    let ra = find_set(parent, a);
    let rb = find_set(parent, b);
    if ra != rb {
        parent[rb] = ra;
    }
}
