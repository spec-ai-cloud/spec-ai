//! Pure-Rust `Model2Vec` (`minishlab/blink-code-16M-int8`) native `int8` embedder +
//! deterministic offline `SyntheticBlinkEmbedder` for `< 1 ms` bounded tests.
//!
//! When loading `minishlab/blink-code-16M-int8` (`Dtype::I8`, `[62500, 256]`), weights stay
//! packed as raw `Vec<i8>` (`16.0 MB` total, 4x smaller than float builds) and token pooling
//! runs in pure integer `i32` accumulation with zero float arithmetic in the token loop.

use super::{BLINK_DIM, BlinkVector, TextEmbedder};
use anyhow::{Context, Result, anyhow};
use half::{bf16, f16};
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
struct Tokenizer {
    vocab: HashMap<String, u32>,
    unk_id: u32,
    lowercase: bool,
}

#[derive(Debug, Clone)]
struct Encoding {
    ids: Vec<u32>,
}

impl Encoding {
    fn get_ids(&self) -> &[u32] {
        &self.ids
    }
}

impl Tokenizer {
    fn from_file(path: &Path) -> Result<Self> {
        let json = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read tokenizer from {}", path.display()))?;
        let raw: RawTokenizer = serde_json::from_str(&json)
            .with_context(|| format!("Failed to parse tokenizer JSON from {}", path.display()))?;

        let lowercase = raw
            .normalizer
            .as_ref()
            .is_some_and(|normalizer| normalizer.kind == "Lowercase");
        let unk_id = raw
            .model
            .unk_token
            .as_ref()
            .and_then(|unk| raw.model.vocab.get(unk))
            .copied()
            .unwrap_or(0);

        Ok(Self {
            vocab: raw.model.vocab,
            unk_id,
            lowercase,
        })
    }

    fn encode(&self, text: &str, _add_special_tokens: bool) -> Result<Encoding> {
        let ids = text
            .split_whitespace()
            .map(|token| {
                if self.lowercase {
                    self.vocab
                        .get(&token.to_ascii_lowercase())
                        .copied()
                        .unwrap_or(self.unk_id)
                } else {
                    self.vocab.get(token).copied().unwrap_or(self.unk_id)
                }
            })
            .collect();

        Ok(Encoding { ids })
    }
}

#[derive(Debug, Deserialize)]
struct RawTokenizer {
    normalizer: Option<RawTokenizerComponent>,
    model: RawTokenizerModel,
}

#[derive(Debug, Deserialize)]
struct RawTokenizerComponent {
    #[serde(rename = "type")]
    kind: String,
}

#[derive(Debug, Deserialize)]
struct RawTokenizerModel {
    vocab: HashMap<String, u32>,
    unk_token: Option<String>,
}

enum BlinkWeightTable {
    Int8(Vec<i8>),
    Float32(Vec<f32>),
}

/// Pure-Rust `Model2Vec` static token-embedding lookup engine (`minishlab/blink-code-16M-int8`).
pub struct BlinkEmbedder {
    model_id: String,
    tokenizer: Tokenizer,
    table: BlinkWeightTable,
    vocab_size: usize,
    dim: usize,
}

impl BlinkEmbedder {
    /// Load `tokenizer.json` and `model.safetensors` from a local directory or
    /// lazily fetch from Hugging Face Hub into `cache_dir`.
    pub fn load(model_or_dir: &str, cache_dir: Option<&Path>) -> Result<Self> {
        let candidate = Path::new(model_or_dir);
        let (tokenizer_path, safetensors_path) = if candidate.is_dir() {
            (
                candidate.join("tokenizer.json"),
                candidate.join("model.safetensors"),
            )
        } else {
            let resolved_cache = match cache_dir {
                Some(dir) => dir.to_path_buf(),
                None => default_hf_cache_dir(),
            };
            std::fs::create_dir_all(&resolved_cache).with_context(|| {
                format!(
                    "Failed to create blink cache dir {}",
                    resolved_cache.display()
                )
            })?;
            let api = hf_hub::api::sync::ApiBuilder::new()
                .with_cache_dir(resolved_cache)
                .build()
                .context("Failed to initialize Hugging Face Hub client for blink")?;
            let repo = api.model(model_or_dir.to_string());
            let tok = repo
                .get("tokenizer.json")
                .with_context(|| format!("Failed to fetch tokenizer.json for '{model_or_dir}'"))?;
            let safe = repo.get("model.safetensors").with_context(|| {
                format!("Failed to fetch model.safetensors for '{model_or_dir}'")
            })?;
            (tok, safe)
        };
        Self::load_from_files(model_or_dir, &tokenizer_path, &safetensors_path)
    }

    /// Load directly from explicit `tokenizer.json` and `model.safetensors` paths.
    pub fn load_from_files(
        model_id: impl Into<String>,
        tokenizer_path: &Path,
        safetensors_path: &Path,
    ) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(tokenizer_path).map_err(|err| {
            anyhow!(
                "Failed to load blink tokenizer from {}: {err}",
                tokenizer_path.display()
            )
        })?;
        let raw = std::fs::read(safetensors_path).with_context(|| {
            format!(
                "Failed to read blink safetensors from {}",
                safetensors_path.display()
            )
        })?;
        let tensors = SafeTensors::deserialize(&raw).with_context(|| {
            format!(
                "Failed to deserialize safetensors {}",
                safetensors_path.display()
            )
        })?;
        let tensor = match tensors.tensor("embeddings") {
            Ok(t) => t,
            Err(_) => tensors
                .tensors()
                .into_iter()
                .find(|(_, t)| t.shape().len() == 2)
                .map(|(_, t)| t)
                .ok_or_else(|| {
                    anyhow!("No 2D embedding matrix in {}", safetensors_path.display())
                })?,
        };
        let shape = tensor.shape();
        if shape.len() != 2 || shape[1] == 0 {
            return Err(anyhow!("Invalid blink matrix shape {shape:?}"));
        }
        let vocab_size = shape[0];
        let dim = shape[1];
        let expected_len = vocab_size * dim;
        let table = decode_safetensor_table(tensor.dtype(), tensor.data(), expected_len)?;

        Ok(Self {
            model_id: model_id.into(),
            tokenizer,
            table,
            vocab_size,
            dim,
        })
    }

    pub const fn native_dim(&self) -> usize {
        self.dim
    }

    pub const fn is_native_int8(&self) -> bool {
        matches!(self.table, BlinkWeightTable::Int8(_))
    }

    pub fn table_bytes(&self) -> usize {
        match &self.table {
            BlinkWeightTable::Int8(v) => v.len(),
            BlinkWeightTable::Float32(v) => v.len() * core::mem::size_of::<f32>(),
        }
    }
}

impl TextEmbedder for BlinkEmbedder {
    fn embed(&self, text: &str) -> BlinkVector {
        if text.trim().is_empty() {
            return BlinkVector::default();
        }
        let Ok(enc) = self.tokenizer.encode(text, false) else {
            return BlinkVector::default();
        };

        match &self.table {
            BlinkWeightTable::Int8(weights_i8) => {
                let mut accum = vec![0i32; self.dim];
                let mut valid = 0u32;
                for &id in enc.get_ids() {
                    let idx = id as usize;
                    if idx >= self.vocab_size {
                        continue;
                    }
                    let row = &weights_i8[idx * self.dim..(idx + 1) * self.dim];
                    for (acc, &q) in accum.iter_mut().zip(row) {
                        *acc = acc.saturating_add(i32::from(q));
                    }
                    valid = valid.saturating_add(1);
                }
                BlinkVector::from_i32_accum(&accum, valid)
            },
            BlinkWeightTable::Float32(weights_f32) => {
                let mut pooled = vec![0.0f32; self.dim];
                let mut valid = 0u32;
                for &id in enc.get_ids() {
                    let idx = id as usize;
                    if idx >= self.vocab_size {
                        continue;
                    }
                    let row = &weights_f32[idx * self.dim..(idx + 1) * self.dim];
                    for (acc, &w) in pooled.iter_mut().zip(row) {
                        *acc += w;
                    }
                    valid = valid.saturating_add(1);
                }
                if valid == 0 {
                    return BlinkVector::default();
                }
                let inv = 1.0 / (valid as f32);
                for v in &mut pooled {
                    *v *= inv;
                }
                BlinkVector::from_raw_slice(&pooled, valid)
            },
        }
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }
}

/// Deterministic, zero-I/O, semantically structured token-hashing embedder for fast offline tests.
#[derive(Debug, Clone)]
pub struct SyntheticBlinkEmbedder {
    seed: u64,
}

impl Default for SyntheticBlinkEmbedder {
    fn default() -> Self {
        Self::new(0x51EC_A100_2026)
    }
}

impl SyntheticBlinkEmbedder {
    pub const fn new(seed: u64) -> Self {
        Self { seed }
    }
}

impl TextEmbedder for SyntheticBlinkEmbedder {
    fn embed(&self, text: &str) -> BlinkVector {
        let mut acc = [0i32; BLINK_DIM];
        let mut tokens = 0u32;
        for raw_tok in text
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .filter(|s| !s.is_empty())
        {
            let lower = raw_tok.to_ascii_lowercase();
            accumulate_hashed_token_i32(&mut acc, self.seed, &lower, 100);
            accumulate_char_trigrams_i32(&mut acc, self.seed ^ 0x9E37, lower.as_bytes());
            tokens = tokens.saturating_add(1);
        }
        BlinkVector::from_i32_accum(&acc, tokens)
    }

    fn model_id(&self) -> &str {
        "synthetic/blink-256d-int8"
    }
}

fn accumulate_char_trigrams_i32(acc: &mut [i32; BLINK_DIM], seed: u64, bytes: &[u8]) {
    if bytes.len() < 4 {
        return;
    }
    for win in bytes.windows(3) {
        if let Ok(sub) = core::str::from_utf8(win) {
            accumulate_hashed_token_i32(acc, seed, sub, 35);
        }
    }
}

fn accumulate_hashed_token_i32(acc: &mut [i32; BLINK_DIM], seed: u64, token: &str, weight: i32) {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&seed.to_le_bytes());
    hasher.update(token.as_bytes());
    let digest = hasher.finalize();
    let bytes = digest.as_bytes();
    for k in 0..8 {
        let idx = usize::from(bytes[k * 2]) % BLINK_DIM;
        let delta = if bytes[k * 2 + 1] & 1 == 0 {
            weight
        } else {
            -weight
        };
        acc[idx] += delta;
    }
}

fn decode_safetensor_table(
    dtype: Dtype,
    data: &[u8],
    expected_len: usize,
) -> Result<BlinkWeightTable> {
    match dtype {
        Dtype::I8 => {
            if data.len() != expected_len {
                return Err(anyhow!(
                    "Blink I8 element mismatch: expected {expected_len}, got {}",
                    data.len()
                ));
            }
            let vec_i8: Vec<i8> = data.iter().map(|&b| b as i8).collect();
            Ok(BlinkWeightTable::Int8(vec_i8))
        },
        Dtype::U8 => {
            if data.len() != expected_len {
                return Err(anyhow!(
                    "Blink U8 element mismatch: expected {expected_len}, got {}",
                    data.len()
                ));
            }
            let vec_i8: Vec<i8> = data.iter().map(|&b| (i16::from(b) - 128) as i8).collect();
            Ok(BlinkWeightTable::Int8(vec_i8))
        },
        Dtype::F32 | Dtype::F16 | Dtype::BF16 => {
            let weights = decode_safetensor_f32(dtype, data)?;
            if weights.len() != expected_len {
                return Err(anyhow!(
                    "Blink float element mismatch: expected {expected_len}, got {}",
                    weights.len()
                ));
            }
            Ok(BlinkWeightTable::Float32(weights))
        },
        other => Err(anyhow!("Unsupported safetensors dtype {other:?}")),
    }
}

fn decode_safetensor_f32(dtype: Dtype, data: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        Dtype::F32 => {
            if !data.len().is_multiple_of(4) {
                return Err(anyhow!("Invalid F32 byte length {}", data.len()));
            }
            Ok(data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect())
        },
        Dtype::F16 => {
            if !data.len().is_multiple_of(2) {
                return Err(anyhow!("Invalid F16 byte length {}", data.len()));
            }
            Ok(data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f16::from_le_bytes(b).to_f32())
                .collect())
        },
        Dtype::BF16 => {
            if !data.len().is_multiple_of(2) {
                return Err(anyhow!("Invalid BF16 byte length {}", data.len()));
            }
            Ok(data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&pair| bf16::from_le_bytes(pair).to_f32())
                .collect())
        },
        other => Err(anyhow!("Unsupported float safetensors dtype {other:?}")),
    }
}

fn default_hf_cache_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"))
        .join(".spec-ai")
        .join("cache")
        .join("embeddings")
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::TensorView;
    use std::collections::HashMap;

    #[test]
    fn synthetic_blink_preserves_paraphrase_similarity_and_domain_orthogonality() {
        let emb = SyntheticBlinkEmbedder::default();
        let q1 = emb.embed("rg --files services/auth_handler.rs handle_login");
        let q2 = emb.embed("rg -n handle_login services/auth_handler.rs");
        let unrelated = emb.embed("matrix_eigenvalue_qr_decomposition lapack_solver");

        assert!(q1.cosine_similarity(&q2) > 0.78);
        assert!(q1.cosine_similarity(&unrelated).abs() < 0.25);
        assert!(q1.cosine_drift_q16(&q2) < 9_000);
        assert!(q1.cosine_drift_q16(&unrelated) > 22_000);
    }

    #[test]
    fn blink_safetensors_loader_decodes_native_i8_and_f16_tables() {
        let dir = tempfile::tempdir().unwrap();
        let tok = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [{"id": 0, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
            "normalizer": {"type": "Lowercase"},
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": null,
            "model": {"type": {"WordLevel": null}, "vocab": {"[UNK]": 0, "rust": 1, "tinymind": 2}, "unk_token": "[UNK]"}
        });
        let tok_fixed = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [{"id": 0, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
            "normalizer": {"type": "Lowercase"},
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": null,
            "model": {"type": "WordLevel", "vocab": {"[UNK]": 0, "rust": 1, "tinymind": 2}, "unk_token": "[UNK]"}
        });
        let _ = tok;
        std::fs::write(dir.path().join("tokenizer.json"), tok_fixed.to_string()).unwrap();

        // 1. Native Dtype::I8 (`minishlab/blink-code-16M-int8` format):
        let rows_i8: [[i8; 4]; 3] = [[0, 0, 0, 0], [60, 0, 0, 0], [0, 80, 0, 0]];
        let raw_i8: Vec<u8> = rows_i8.iter().flatten().map(|&q| q as u8).collect();
        let view_i8 = TensorView::new(Dtype::I8, vec![3, 4], &raw_i8).unwrap();
        let mut map_i8 = HashMap::new();
        map_i8.insert("embeddings".to_string(), view_i8);
        std::fs::write(
            dir.path().join("model.safetensors"),
            safetensors::serialize(&map_i8, None).unwrap(),
        )
        .unwrap();

        let blink_i8 = BlinkEmbedder::load(&dir.path().to_string_lossy(), None).unwrap();
        assert!(blink_i8.is_native_int8());
        assert_eq!(blink_i8.table_bytes(), 12);
        let vec_i8 = blink_i8.embed("RUST TINYMIND");
        assert_eq!(vec_i8.token_count, 2);
        assert!((vec_i8.f32_vec[0] - 0.6).abs() < 1e-2);
        assert!((vec_i8.f32_vec[1] - 0.8).abs() < 1e-2);
        assert!(vec_i8.i8_vec[0] > 50);

        // 2. Float Dtype::F16 compatibility check:
        let rows_f16 = [
            [0.0f32, 0.0, 0.0, 0.0],
            [3.0, 0.0, 0.0, 0.0],
            [0.0, 4.0, 0.0, 0.0],
        ];
        let mut raw_f16 = Vec::new();
        for r in rows_f16 {
            for v in r {
                raw_f16.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
        }
        let view_f16 = TensorView::new(Dtype::F16, vec![3, 4], &raw_f16).unwrap();
        let mut map_f16 = HashMap::new();
        map_f16.insert("embeddings".to_string(), view_f16);
        std::fs::write(
            dir.path().join("model.safetensors"),
            safetensors::serialize(&map_f16, None).unwrap(),
        )
        .unwrap();

        let blink_f16 = BlinkEmbedder::load(&dir.path().to_string_lossy(), None).unwrap();
        assert!(!blink_f16.is_native_int8());
        let vec_f16 = blink_f16.embed("RUST TINYMIND");
        assert!((vec_f16.f32_vec[0] - 0.6).abs() < 1e-2);
        assert!((vec_f16.f32_vec[1] - 0.8).abs() < 1e-2);
    }
}
