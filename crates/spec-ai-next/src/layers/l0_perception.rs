//! Layer 0 (`L0`): `blink-code-16M-int8` Sensory Novelty & Fixed-Point Task-Archetype Perception.
//!
//! Combines:
//! 1. `tinymind::int8::QKMeansAnomalyTrainer<64, 8>`: pure-integer online MacQueen k-means with
//!    per-feature inverse-variance weighting (diagonal Mahalanobis distance normalized
//!    by cluster radius `r_k^2`, in Q8 units where `256 == 1.0 * r_k`).
//! 2. `tinymind::head::PrototypeHead<Q16_16, 256, 4>`: pure fixed-point drift-tracked
//!    nearest-class-mean centroids over 256d `int8` `blink` embeddings mapped directly into
//!    `Q16_16` (`EXP_Q16_16` 96-entry lookup-table softmax, zero float ops in centroid tracking).

use super::q_ops::blink_i8_to_q16;
use crate::embed::{BLINK_DIM, BLINK_POOL_DIM, BlinkVector};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use tinymind::Q16_16;
use tinymind::head::{PrototypeHead, SoftmaxCrossEntropyLoss};
use tinymind::int8::QKMeansAnomalyTrainer;

pub const L0_CLUSTERS: usize = 8;
pub const L0_ARCHETYPES: usize = 4;
const CALIBRATION_RING_CAP: usize = 24;

/// Coarse semantic task archetypes tracked by `L0`'s `PrototypeHead<Q16_16, 256, 4>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(usize)]
pub enum TaskArchetype {
    ReadAudit = 0,
    LocalizedFix = 1,
    DeepDebug = 2,
    MultiModuleRefactor = 3,
}

impl TaskArchetype {
    pub const ALL: [Self; L0_ARCHETYPES] = [
        Self::ReadAudit,
        Self::LocalizedFix,
        Self::DeepDebug,
        Self::MultiModuleRefactor,
    ];

    pub const fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::ReadAudit,
            1 => Self::LocalizedFix,
            2 => Self::DeepDebug,
            _ => Self::MultiModuleRefactor,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ReadAudit => "read_audit",
            Self::LocalizedFix => "localized_fix",
            Self::DeepDebug => "deep_debug",
            Self::MultiModuleRefactor => "multi_module_refactor",
        }
    }
}

/// Output of one `< 300 ns` `L0` integer sensory pass over a `BlinkVector`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct L0PerceptionOut {
    /// Raw Q8 diagonal-Mahalanobis squared radius ratio (`256` ~ typical in-cluster member).
    pub anomaly_score_q8: i32,
    /// Bounded `[0.0, 1.0]` novelty score derived from `anomaly_score_q8` (`0.5` on cold start).
    pub novelty_01: f32,
    /// Number of active MacQueen k-means clusters seeded so far (`0..=8`).
    pub seeded_clusters: usize,
    /// Softmax archetype probabilities `[ReadAudit, LocalizedFix, DeepDebug, MultiModuleRefactor]`.
    pub archetype_probs: [f32; L0_ARCHETYPES],
    /// Winning semantic archetype (`None` on cold start before centroids are populated).
    pub dominant_archetype: Option<TaskArchetype>,
}

/// Serializable integer state for `L0PerceptionLayer`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct L0Snapshot {
    pub calib_samples: Vec<Vec<i8>>,
    /// Raw `Q16_16` (`i32`) centroid coordinates and observation count per archetype.
    pub prototypes: Vec<Option<(Vec<i32>, u16)>>,
    pub observations: u64,
}

/// Layer 0 integer/fixed-point sensory module over `BlinkVector`s.
#[derive(Clone)]
pub struct L0PerceptionLayer {
    /// Unfrozen online `int8` k-means learner (`maximum_count = 64`).
    online_kmeans: QKMeansAnomalyTrainer<BLINK_POOL_DIM, L0_CLUSTERS>,
    /// Frozen calibrated `int8` snapshot refreshed from `online_kmeans` + `calib_ring`.
    calibrated_kmeans: Option<QKMeansAnomalyTrainer<BLINK_POOL_DIM, L0_CLUSTERS>>,
    calib_ring: VecDeque<[i8; BLINK_POOL_DIM]>,
    prototypes: PrototypeHead<Q16_16, BLINK_DIM, L0_ARCHETYPES>,
    inv_temp_q16: Q16_16,
    observations: u64,
}

impl Default for L0PerceptionLayer {
    fn default() -> Self {
        Self::new(64, 0.35)
    }
}

impl L0PerceptionLayer {
    pub fn new(ema_cap: u16, prototype_temperature: f32) -> Self {
        let mut online_kmeans = QKMeansAnomalyTrainer::<BLINK_POOL_DIM, L0_CLUSTERS>::new();
        online_kmeans.set_maximum_count(ema_cap.max(8));
        online_kmeans.set_feature_weighting(true);

        let mut prototypes = PrototypeHead::<Q16_16, BLINK_DIM, L0_ARCHETYPES>::new();
        prototypes.set_maximum_count(ema_cap.max(8));
        let inv_temp_raw = (65_536.0 / prototype_temperature.max(0.05)).round() as i32;

        Self {
            online_kmeans,
            calibrated_kmeans: None,
            calib_ring: VecDeque::with_capacity(CALIBRATION_RING_CAP),
            prototypes,
            inv_temp_q16: Q16_16::from_raw(inv_temp_raw),
            observations: 0,
        }
    }

    pub fn observations(&self) -> u64 {
        self.observations
    }

    /// Score a `BlinkVector` against learned `int8` Mahalanobis clusters and `Q16_16` archetype
    /// centroids, then optionally absorb it into the unfrozen online k-means learner.
    pub fn observe(&mut self, vec: &BlinkVector, absorb_into_kmeans: bool) -> L0PerceptionOut {
        if vec.token_count == 0 {
            return L0PerceptionOut {
                anomaly_score_q8: 256,
                novelty_01: 0.5,
                seeded_clusters: self.online_kmeans.seeded_clusters(),
                archetype_probs: [0.25; L0_ARCHETYPES],
                dominant_archetype: None,
            };
        }

        let (anomaly_score_q8, novelty_01) = match &self.calibrated_kmeans {
            Some(cal) => {
                let raw_q8 = cal.model().score(&vec.i8_pool64).max(0);
                // Integer rational squash: raw_q8 / (raw_q8 + 768) where 768 == 3 * 256.
                let raw64 = i64::from(raw_q8);
                let squashed = (raw64 as f32 / (raw64 + 768) as f32).clamp(0.0, 1.0);
                (raw_q8, squashed)
            },
            None => (256, 0.5),
        };

        let q16_vec = blink_i8_to_q16(&vec.i8_vec);
        let (archetype_probs, dominant_archetype) = self.predict_archetypes(&q16_vec);

        if absorb_into_kmeans {
            self.absorb_normal_sample(&vec.i8_pool64);
        }

        L0PerceptionOut {
            anomaly_score_q8,
            novelty_01,
            seeded_clusters: self.online_kmeans.seeded_clusters(),
            archetype_probs,
            dominant_archetype,
        }
    }

    /// Explicitly absorb a normal sample into online `int8` MacQueen k-means and refresh
    /// the diagonal-Mahalanobis radius calibration.
    pub fn absorb_normal_sample(&mut self, pool64: &[i8; BLINK_POOL_DIM]) {
        self.online_kmeans.learn(pool64);
        if self.calib_ring.len() >= CALIBRATION_RING_CAP {
            self.calib_ring.pop_front();
        }
        self.calib_ring.push_back(*pool64);
        self.observations = self.observations.saturating_add(1);

        if self.calib_ring.len() >= 4 {
            let mut frozen = self.online_kmeans.clone();
            for sample in &self.calib_ring {
                frozen.calibrate(sample);
            }
            self.calibrated_kmeans = Some(frozen);
        }
    }

    /// Supervised or hindsight `Q16_16` archetype centroid update at turn completion.
    pub fn learn_archetype(&mut self, vec: &BlinkVector, archetype: TaskArchetype) {
        if vec.token_count == 0 {
            return;
        }
        let q16_vec = blink_i8_to_q16(&vec.i8_vec);
        self.prototypes.learn(&q16_vec, archetype as usize);
    }

    fn predict_archetypes(
        &self,
        q16_vec: &[Q16_16; BLINK_DIM],
    ) -> ([f32; L0_ARCHETYPES], Option<TaskArchetype>) {
        let mut active = 0usize;
        let floor_q16 = Q16_16::from_int(-12);
        let mut neg_dists = [floor_q16; L0_ARCHETYPES];
        for (k, slot) in neg_dists.iter_mut().enumerate().take(L0_ARCHETYPES) {
            if self.prototypes.count(k) > 0
                && let Some(d_q16) = self.prototypes.distance(q16_vec, k)
            {
                let scaled = Q16_16::ZERO - (d_q16 * self.inv_temp_q16);
                *slot = if scaled < Q16_16::from_int(-30) {
                    Q16_16::from_int(-30)
                } else {
                    scaled
                };
                active += 1;
            }
        }
        if active == 0 {
            return ([0.25; L0_ARCHETYPES], None);
        }
        let probs_q16 = SoftmaxCrossEntropyLoss::probabilities(&neg_dists);
        let mut best_idx = 0usize;
        for k in 1..L0_ARCHETYPES {
            if probs_q16[k].raw() > probs_q16[best_idx].raw() {
                best_idx = k;
            }
        }
        let mut probs: [f32; L0_ARCHETYPES] =
            core::array::from_fn(|k| (probs_q16[k].raw() as f32 / 65_536.0).max(0.0));
        let sum: f32 = probs.iter().sum();
        if sum > 1e-6 {
            for p in &mut probs {
                *p /= sum;
            }
        } else {
            probs = [0.25; L0_ARCHETYPES];
        }
        (probs, Some(TaskArchetype::from_index(best_idx)))
    }

    pub fn snapshot(&self) -> L0Snapshot {
        let calib_samples = self.calib_ring.iter().map(|s| s.to_vec()).collect();
        let prototypes = (0..L0_ARCHETYPES)
            .map(|k| {
                let c = self.prototypes.count(k);
                if c > 0 {
                    self.prototypes
                        .prototype(k)
                        .map(|p| (p.iter().map(|q| q.raw()).collect(), c))
                } else {
                    None
                }
            })
            .collect();
        L0Snapshot {
            calib_samples,
            prototypes,
            observations: self.observations,
        }
    }

    pub fn restore(&mut self, snap: &L0Snapshot) {
        self.online_kmeans.reset();
        self.calibrated_kmeans = None;
        self.calib_ring.clear();
        for raw in &snap.calib_samples {
            if raw.len() == BLINK_POOL_DIM {
                let arr: [i8; BLINK_POOL_DIM] = core::array::from_fn(|i| raw[i]);
                self.absorb_normal_sample(&arr);
            }
        }
        self.prototypes.clear();
        for (k, entry) in snap.prototypes.iter().enumerate().take(L0_ARCHETYPES) {
            if let Some((vec_raw, count)) = entry
                && vec_raw.len() == BLINK_DIM
            {
                let arr: [Q16_16; BLINK_DIM] =
                    core::array::from_fn(|i| Q16_16::from_raw(vec_raw[i]));
                self.prototypes.set_prototype(k, &arr, *count);
            }
        }
        self.observations = snap.observations;
    }
}
