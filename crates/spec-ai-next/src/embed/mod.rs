//! Fixed-width `blink` (`Model2Vec`) perception backbone for `spec-ai-next`.
//!
//! Converts source code, prompts, tool arguments, and compiler/test output into
//! stack-allocated 256d `f32` unit vectors and `int8` quantized representations
//! consumed directly by `tinymind` neural layers (`L0`, `L1`, `L2`, `L4`).

pub mod blink;

pub use blink::{BlinkEmbedder, SyntheticBlinkEmbedder};
use serde::{Deserialize, Serialize};

/// Canonical embedding width of `minishlab/blink-code-16M-int8`.
pub const BLINK_DIM: usize = 256;

/// 4:1 pooled `int8` embedding width for `L0`'s `QKMeansAnomalyTrainer<64, 8>`.
pub const BLINK_POOL_DIM: usize = 64;

/// Fixed-size stack representation of one `blink` embedding across float and `int8` grids.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BlinkVector {
    /// Unit L2-normalized `f32` representation (`0.0` vector if input had zero tokens).
    #[serde(with = "serde_big_array_256_f32")]
    pub f32_vec: [f32; BLINK_DIM],
    /// Symmetric `int8` quantization (`round(127 * x)`) for `tinymind::int8::uncertainty::cosine_drift_q16`.
    #[serde(with = "serde_big_array_256_i8")]
    pub i8_vec: [i8; BLINK_DIM],
    /// 4:1 mean-pooled `int8` quantization (`round(127 * mean_4 * 2.0)`) for `QKMeansAnomalyTrainer<64, 8>`.
    #[serde(with = "serde_big_array_64_i8")]
    pub i8_pool64: [i8; BLINK_POOL_DIM],
    /// Number of valid tokens pooled.
    pub token_count: u32,
}

impl Default for BlinkVector {
    fn default() -> Self {
        Self {
            f32_vec: [0.0; BLINK_DIM],
            i8_vec: [0; BLINK_DIM],
            i8_pool64: [0; BLINK_POOL_DIM],
            token_count: 0,
        }
    }
}

impl BlinkVector {
    /// Construct a [`BlinkVector`] directly from integer `i32` accumulated `int8` token rows
    /// (`minishlab/blink-code-16M-int8`). Because `Model2Vec` L2-normalizes the mean vector
    /// `(sum_t row_t) / N`, normalizing the raw integer sum `sum_t row_t` cancels `1/N` and
    /// produces the exact same unit representation without float token-loop work.
    pub fn from_i32_accum(accum: &[i32], token_count: u32) -> Self {
        if token_count == 0 || accum.is_empty() {
            return Self::default();
        }
        let mut folded = [0i64; BLINK_DIM];
        for (idx, &val) in accum.iter().enumerate() {
            let slot = idx % BLINK_DIM;
            let sign = if (idx / BLINK_DIM).is_multiple_of(2) {
                1i64
            } else {
                -1i64
            };
            folded[slot] += sign * i64::from(val);
        }
        let norm_sq: i128 = folded
            .iter()
            .map(|&x| {
                let w = i128::from(x);
                w * w
            })
            .sum();
        if norm_sq == 0 {
            return Self {
                token_count,
                ..Self::default()
            };
        }
        let inv_norm = 1.0f64 / (norm_sq as f64).sqrt();
        let f32_vec: [f32; BLINK_DIM] =
            core::array::from_fn(|i| (folded[i] as f64 * inv_norm) as f32);
        let scale_256 = inv_norm * (3.0 * 127.0);
        let i8_vec: [i8; BLINK_DIM] = core::array::from_fn(|i| {
            (folded[i] as f64 * scale_256).round().clamp(-127.0, 127.0) as i8
        });
        let scale_64 = inv_norm * (0.25 * 5.0 * 127.0);
        let i8_pool64: [i8; BLINK_POOL_DIM] = core::array::from_fn(|blk| {
            let base = blk * 4;
            let sum4 = folded[base] + folded[base + 1] + folded[base + 2] + folded[base + 3];
            (sum4 as f64 * scale_64).round().clamp(-127.0, 127.0) as i8
        });
        Self {
            f32_vec,
            i8_vec,
            i8_pool64,
            token_count,
        }
    }

    /// Construct a [`BlinkVector`] from a raw slice by projecting/padding to 256d,
    /// L2-normalizing, and quantizing onto symmetric `i8` grids (`zero_point = 0`).
    pub fn from_raw_slice(raw: &[f32], token_count: u32) -> Self {
        let mut f32_vec = [0.0f32; BLINK_DIM];
        if !raw.is_empty() {
            for (idx, &val) in raw.iter().enumerate() {
                if !val.is_finite() {
                    continue;
                }
                // Fold dimensions > 256 deterministically with sign alternation (feature hashing).
                let slot = idx % BLINK_DIM;
                let sign = if (idx / BLINK_DIM).is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                };
                f32_vec[slot] += sign * val;
            }
            l2_normalize_in_place(&mut f32_vec);
        }

        let i8_vec: [i8; BLINK_DIM] = core::array::from_fn(|i| {
            // Unit vector components typically sit in [-0.35, 0.35]; scale by 3.0 before clamping
            // so int8 dynamic range [-127, 127] retains high angular resolution.
            (f32_vec[i] * 3.0 * 127.0).round().clamp(-127.0, 127.0) as i8
        });

        let i8_pool64: [i8; BLINK_POOL_DIM] = core::array::from_fn(|blk| {
            let base = blk * 4;
            let mean =
                (f32_vec[base] + f32_vec[base + 1] + f32_vec[base + 2] + f32_vec[base + 3]) * 0.25;
            (mean * 5.0 * 127.0).round().clamp(-127.0, 127.0) as i8
        });

        Self {
            f32_vec,
            i8_vec,
            i8_pool64,
            token_count,
        }
    }

    /// Dot-product cosine similarity in `[-1.0, 1.0]` between two unit-normalized vectors.
    pub fn cosine_similarity(&self, other: &Self) -> f32 {
        if self.token_count == 0 || other.token_count == 0 {
            return 0.0;
        }
        let mut dot = 0.0f32;
        for (&a, &b) in self.f32_vec.iter().zip(&other.f32_vec) {
            dot += a * b;
        }
        dot.clamp(-1.0, 1.0)
    }

    /// Integer cosine drift in Q16 (`0` = identical, `32768` = orthogonal, `65536` = opposite)
    /// computed directly via `tinymind::int8::uncertainty::cosine_drift_q16`.
    pub fn cosine_drift_q16(&self, other: &Self) -> u32 {
        tinymind::int8::uncertainty::cosine_drift_q16(&self.i8_vec, &other.i8_vec, 0)
    }
}

pub fn l2_normalize_in_place(v: &mut [f32]) {
    let norm_sq: f32 = v.iter().map(|x| x * x).sum();
    let norm = norm_sq.sqrt();
    if norm > 1e-12 && norm.is_finite() {
        for x in v.iter_mut() {
            *x /= norm;
        }
    } else {
        v.fill(0.0);
    }
}

/// Synchronous, thread-safe embedding interface used throughout `spec-ai-next`.
pub trait TextEmbedder: Send + Sync {
    fn embed(&self, text: &str) -> BlinkVector;

    fn embed_batch(&self, texts: &[&str]) -> Vec<BlinkVector> {
        texts.iter().map(|t| self.embed(t)).collect()
    }

    fn model_id(&self) -> &str;
}

mod serde_big_array_256_f32 {
    use serde::{Deserializer, Serializer, de::SeqAccess, de::Visitor, ser::SerializeTuple};

    pub fn serialize<S: Serializer>(arr: &[f32; 256], s: S) -> Result<S::Ok, S::Error> {
        let mut seq = s.serialize_tuple(256)?;
        for v in arr {
            seq.serialize_element(v)?;
        }
        seq.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[f32; 256], D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = [f32; 256];
            fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.write_str("an array of 256 f32s")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = [0.0f32; 256];
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = seq
                        .next_element()?
                        .ok_or_else(|| serde::de::Error::invalid_length(i, &self))?;
                }
                Ok(out)
            }
        }
        d.deserialize_tuple(256, V)
    }
}

mod serde_big_array_256_i8 {
    use serde::{Deserializer, Serializer, de::SeqAccess, de::Visitor, ser::SerializeTuple};

    pub fn serialize<S: Serializer>(arr: &[i8; 256], s: S) -> Result<S::Ok, S::Error> {
        let mut seq = s.serialize_tuple(256)?;
        for v in arr {
            seq.serialize_element(v)?;
        }
        seq.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[i8; 256], D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = [i8; 256];
            fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.write_str("an array of 256 i8s")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = [0i8; 256];
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = seq
                        .next_element()?
                        .ok_or_else(|| serde::de::Error::invalid_length(i, &self))?;
                }
                Ok(out)
            }
        }
        d.deserialize_tuple(256, V)
    }
}

mod serde_big_array_64_i8 {
    use serde::{Deserializer, Serializer, de::SeqAccess, de::Visitor, ser::SerializeTuple};

    pub fn serialize<S: Serializer>(arr: &[i8; 64], s: S) -> Result<S::Ok, S::Error> {
        let mut seq = s.serialize_tuple(64)?;
        for v in arr {
            seq.serialize_element(v)?;
        }
        seq.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[i8; 64], D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = [i8; 64];
            fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.write_str("an array of 64 i8s")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = [0i8; 64];
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = seq
                        .next_element()?
                        .ok_or_else(|| serde::de::Error::invalid_length(i, &self))?;
                }
                Ok(out)
            }
        }
        d.deserialize_tuple(64, V)
    }
}
