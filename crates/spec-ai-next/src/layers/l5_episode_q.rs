//! Layer 5 (`L5`): Closed-Loop `Q16_16` Bellman Episode Critic & `BCAE` Dense Process-Reward Shaper.
//!
//! Grounded in:
//! - Hierarchical Actor-Critic (`arXiv:2607.23726v1`): `L5`'s 16x5 `QTable<Q16_16, 16, 5>` acts as
//!   both a **forward `int8` advantage prior** (`advantage_logit_offsets_i8`) shaping `L3`'s per-step
//!   `int8` logits across sessions and a **backward Bellman temporal-difference (`TD`) critic**
//!   updating `L3`'s `int8` head via Quantization-Aware Scaling.
//! - Budget-Conditioned Advantage Estimation (`BCAE`, `arXiv:2604.19780v1`) & Turn-Adaptive Budgets
//!   (`TAB`, `arXiv:2604.05164v4`): dense process rewards penalize excess output-token burn,
//!   truncation, and `L4` loop blocks while rewarding intermediate verification convergence.

use super::l3_step_policy::{L3_ARMS, StepRegime};
use serde::{Deserialize, Serialize};
use tinymind::Q16_16;
use tinymind::qlearn::{Environment, Experience, QLearner, QTable, QValues};

pub const L5_STATES: usize = 16;

#[derive(Clone, Copy, Debug, Default)]
pub struct LoopMacroEnv {
    rng_state: u32,
}

impl Environment<L5_ARMS_CONST> for LoopMacroEnv {
    fn valid_actions(&self, state: usize, actions: &mut [usize; L5_ARMS_CONST]) -> usize {
        // Bit 0: cap_pressured, Bit 1: multi_file_scope, Bit 2: active_error, Bit 3: has_mutated
        let cap_pressured = (state & 0b0001) != 0;
        let multi_file = (state & 0b0010) != 0;
        let mut count = 3;
        actions[0] = StepRegime::Scout as usize;
        actions[1] = StepRegime::PreciseEdit as usize;
        actions[2] = StepRegime::DeepDiagnose as usize;
        if cap_pressured {
            actions[count] = StepRegime::CompactRecover as usize;
            count += 1;
        }
        if multi_file {
            actions[count] = StepRegime::FanOutDecompose as usize;
            count += 1;
        }
        count
    }

    fn random_int(&mut self, min: usize, max: usize) -> usize {
        if max <= min {
            return min;
        }
        self.rng_state = self
            .rng_state
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        min + ((self.rng_state as usize) % (max - min + 1))
    }
}

const L5_ARMS_CONST: usize = L3_ARMS;

/// Recorded transition within one turn's trajectory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MacroStepTransition {
    pub state: usize,
    pub regime: StepRegime,
    /// Dense process reward in milli-units (`1000 == +1.0` reward; negative for token/loop cost,
    /// positive for verification error reduction).
    pub step_penalty_milli: i32,
}

/// Compute `BCAE` (`arXiv:2604.19780v1`) truncation- and budget-conditioned dense step reward (milli-units).
pub fn compute_bcae_step_reward_milli(
    completion_tokens: u32,
    check_delta: f32,
    verify_passed: bool,
    had_verify_or_tool_fail: bool,
    l4_intervened: bool,
    truncated_or_parse_failed: bool,
) -> i32 {
    let mut milli: i32 = -20; // Base step latency cost
    // Token-budget penalty: -1 milli per 32 completion tokens, capped at -45 milli.
    let tok_cost = ((completion_tokens / 32) as i32).min(45);
    milli -= tok_cost;

    if verify_passed {
        milli += 140;
    } else if check_delta > 0.05 {
        milli += (check_delta * 110.0).round() as i32;
    }

    if truncated_or_parse_failed {
        milli -= 160;
    }
    if l4_intervened {
        milli -= 120;
    } else if had_verify_or_tool_fail {
        milli -= 75;
    }
    milli.clamp(-350, 220)
}

/// Summary of `L5`'s end-of-episode Bellman update.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct L5EpisodeUpdate {
    pub terminal_reward: f32,
    /// Per-step post-update Bellman action advantage `Q(s_t, a_t) - V(s_t)` in `[-1.0, 1.0]`.
    pub step_advantages: Vec<f32>,
    /// Per-step 1-step TD surprise `r_t + gamma * V(s_{t+1}) - Q_before(s_t, a_t)` in `[-1.5, 1.5]`.
    #[serde(default)]
    pub td_errors: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct L5Snapshot {
    pub raw_q_values: Vec<Vec<i32>>,
    pub episodes: u64,
}

#[derive(Clone)]
pub struct L5EpisodeCritic {
    learner: QLearner<Q16_16, LoopMacroEnv, L5_STATES, L3_ARMS>,
    episodes: u64,
}

impl Default for L5EpisodeCritic {
    fn default() -> Self {
        Self::new()
    }
}

impl L5EpisodeCritic {
    pub fn new() -> Self {
        // alpha = 0.25, gamma = 0.875, exploration = 0% (pure critic; L3 selects actions).
        let lr = Q16_16::from_raw(16_384);
        let gamma = Q16_16::from_raw(57_344);
        let learner = QLearner::new(LoopMacroEnv { rng_state: 42 }, lr, gamma, 0);
        Self {
            learner,
            episodes: 0,
        }
    }

    pub fn episodes(&self) -> u64 {
        self.episodes
    }

    /// Encode instantaneous loop status into a 4-bit macro-state `0..16`.
    pub const fn encode_macro_state(
        has_mutated: bool,
        has_active_error: bool,
        is_multi_file: bool,
        is_cap_pressured: bool,
    ) -> usize {
        ((has_mutated as usize) << 3)
            | ((has_active_error as usize) << 2)
            | ((is_multi_file as usize) << 1)
            | (is_cap_pressured as usize)
    }

    pub fn q_value_f32(&self, state: usize, regime: StepRegime) -> f32 {
        self.learner.q_value(state, regime as usize).to_f64() as f32
    }

    /// Pure-integer Actor-Critic forward shaping: projects `Q(state, a) - V_allowed(state)` from
    /// `Q16_16` onto `L3`'s `int8` logit grid (`scale = 8.0 / 127.0`), clamped to `[-18, +18]`
    /// (`+-1.13` real logit units max) so learned multi-step Bellman value guides `L3` without
    /// overriding hard symbolic masks or acute reactive triggers. Returns `[0; 5]` on cold start.
    pub fn advantage_logit_offsets_i8(
        &self,
        state: usize,
        allowed: &[bool; L3_ARMS],
    ) -> [i8; L3_ARMS] {
        if self.episodes == 0 || state >= L5_STATES {
            return [0; L3_ARMS];
        }
        let mut sum_raw: i64 = 0;
        let mut count: i64 = 0;
        let mut raw_q = [0i32; L3_ARMS];
        for k in 0..L3_ARMS {
            raw_q[k] = self.learner.q_value(state, k).raw();
            if allowed[k] {
                sum_raw += i64::from(raw_q[k]);
                count += 1;
            }
        }
        if count == 0 {
            return [0; L3_ARMS];
        }
        let mean_raw = (sum_raw / count) as i32;
        // 1.0 Q-value unit (65536 raw) -> ~0.75 real logit bonus -> 0.75 / (8/127) ≈ 12 i8 steps (`>> 12.4`, i.e. `* 12 / 65536`).
        core::array::from_fn(|k| {
            if !allowed[k] {
                0
            } else {
                let adv_raw = i64::from(raw_q[k]) - i64::from(mean_raw);
                let offset = ((adv_raw * 12) >> 16).clamp(-18, 18);
                offset as i8
            }
        })
    }

    fn state_value_f32(&self, state: usize) -> f32 {
        let mut best = f32::NEG_INFINITY;
        for r in StepRegime::ALL {
            best = best.max(self.q_value_f32(state, r));
        }
        if best.is_finite() { best } else { 0.0 }
    }

    /// Propagate terminal turn reward + `BCAE` dense step rewards backward through recorded
    /// transitions using `QLearner` Bellman backups (`r_t + gamma * max_a' Q(s_{t+1}, a')`),
    /// returning both post-backup action advantages and 1-step TD errors.
    pub fn finish_episode(
        &mut self,
        transitions: &[MacroStepTransition],
        terminal_reward: f32,
        online_learning: bool,
    ) -> L5EpisodeUpdate {
        if transitions.is_empty() {
            return L5EpisodeUpdate {
                terminal_reward,
                step_advantages: Vec::new(),
                td_errors: Vec::new(),
            };
        }

        let gamma_f = 0.875f32;
        let mut td_errors = vec![0.0f32; transitions.len()];

        if online_learning {
            self.learner.start_new_episode();
            for (idx, tr) in transitions.iter().enumerate().rev() {
                let is_last = idx + 1 == transitions.len();
                let next_state = if is_last {
                    tr.state
                } else {
                    transitions[idx + 1].state
                };
                let step_r = (tr.step_penalty_milli as f32 / 1000.0)
                    + if is_last { terminal_reward } else { 0.0 };
                let q_before = self.q_value_f32(tr.state, tr.regime);
                let next_v = if is_last {
                    0.0
                } else {
                    self.state_value_f32(next_state)
                };
                td_errors[idx] = (step_r + gamma_f * next_v - q_before).clamp(-1.5, 1.5);

                let q_reward = Q16_16::from_raw((step_r.clamp(-2.0, 2.0) * 65_536.0) as i32);
                self.learner.update_from_experience(&Experience {
                    state: tr.state,
                    action: tr.regime as usize,
                    reward: q_reward,
                    new_state: next_state,
                });
            }
            self.episodes = self.episodes.saturating_add(1);
        }

        let mut step_advantages = Vec::with_capacity(transitions.len());
        for (idx, tr) in transitions.iter().enumerate() {
            let chosen_q = self.q_value_f32(tr.state, tr.regime);
            let mean_q: f32 = StepRegime::ALL
                .iter()
                .map(|&r| self.q_value_f32(tr.state, r))
                .sum::<f32>()
                / (L3_ARMS as f32);
            // Blend post-update state-action advantage with 1-step TD signal for low-variance credit!
            let blended = (0.65 * (chosen_q - mean_q) + 0.35 * td_errors[idx]).clamp(-1.0, 1.0);
            step_advantages.push(blended);
        }

        L5EpisodeUpdate {
            terminal_reward,
            step_advantages,
            td_errors,
        }
    }

    pub fn snapshot(&self) -> L5Snapshot {
        let table = self.learner.q_values();
        let raw_q_values = table
            .values
            .iter()
            .map(|row| row.iter().map(|q| q.raw()).collect())
            .collect();
        L5Snapshot {
            raw_q_values,
            episodes: self.episodes,
        }
    }

    pub fn restore(&mut self, snap: &L5Snapshot) {
        if snap.raw_q_values.len() == L5_STATES
            && snap.raw_q_values.iter().all(|r| r.len() == L3_ARMS)
        {
            let values: [[Q16_16; L3_ARMS]; L5_STATES] = core::array::from_fn(|s| {
                core::array::from_fn(|a| Q16_16::from_raw(snap.raw_q_values[s][a]))
            });
            *self.learner.q_values_mut() = QTable::from_values(values);
        }
        for s in 0..L5_STATES {
            let _ = self.learner.q_values().q_value(s, 0);
        }
        self.episodes = snap.episodes;
    }
}
