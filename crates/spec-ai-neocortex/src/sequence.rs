//! Specialization of spec-ai-og's discrete_memory.rs (context cells, distal
//! permanence, reinforcement and weakening). One active outcome column per
//! step and one target (repeat) let us index cells exactly, without hashing.
//! Transient activity stays in Episode. Only consolidated segments persist.
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const DEFAULT_GAIN: u8 = 4;
pub const MAX_GAIN: u8 = 8;
const CONNECTED: u8 = 3;
const MAX_PERMANENCE: u8 = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum Event {
    #[default]
    Start = 0,
    Read = 1,
    Edit = 2,
    Verify = 3,
    Other = 4,
    UnknownTool = 5,
    Arguments = 6,
    Schema = 7,
    Blocked = 8,
    Execution = 9,
    Verification = 10,
}

impl Event {
    pub(crate) fn failure(self) -> bool {
        matches!(
            self,
            Self::UnknownTool
                | Self::Arguments
                | Self::Schema
                | Self::Blocked
                | Self::Execution
                | Self::Verification
        )
    }
}

// Stable cell for the active failure column in the context of the preceding event.
fn cell(previous: Event, current: Event) -> u8 {
    ((previous as u8) << 4) | current as u8
}

#[derive(Default, Clone, Debug, Serialize, Deserialize)]
pub struct Cortex {
    permanence: BTreeMap<u8, u8>,
}

#[derive(Default)]
pub struct Episode {
    previous: Event,
    current: Event,
    votes: BTreeMap<u8, i16>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Prediction {
    #[serde(default)]
    pub activity: Option<crate::Activity>,
    #[serde(default)]
    pub update: Option<crate::DecoderUpdate>,
    pub previous: Event,
    pub current: Event,
    pub permanence: u8,
    pub connected: bool,
    pub gain: u8,
    pub offset: i8,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct Consolidation {
    pub reinforced: usize,
    pub weakened: usize,
    pub connected: usize,
}

impl Episode {
    pub fn current(&self) -> Event {
        self.current
    }
    /// Only a subsequent attempt resolves a prediction. End of turn is unlabelled.
    pub fn observe(&mut self, outcome: Event) {
        if self.current.failure() {
            let vote = self
                .votes
                .entry(cell(self.previous, self.current))
                .or_default();
            *vote = vote.saturating_add(if outcome == self.current { 1 } else { -1 });
        }
        self.previous = self.current;
        self.current = outcome;
    }
}

impl Cortex {
    pub fn predict(&self, episode: &Episode, gain: u8) -> Prediction {
        let Episode {
            previous, current, ..
        } = *episode;
        let gain = gain.min(MAX_GAIN);
        let permanence = self
            .permanence
            .get(&cell(previous, current))
            .copied()
            .unwrap_or(0)
            .min(MAX_PERMANENCE);
        let connected = current.failure() && permanence >= CONNECTED;
        Prediction {
            activity: None,
            update: None,
            previous,
            current,
            permanence,
            connected,
            gain,
            offset: if connected { gain as i8 } else { 0 },
        }
    }

    /// One permanence increment or decrement per context per turn. Repeated
    /// errors in a single retry loop cannot establish a connection.
    pub fn consolidate(&mut self, episode: Episode) -> Consolidation {
        let mut result = Consolidation::default();
        for (source, vote) in episode.votes {
            let old = self.permanence.get(&source).copied().unwrap_or(0);
            if vote > 0 && old < MAX_PERMANENCE {
                self.permanence.insert(source, old + 1);
                result.reinforced += 1;
            } else if vote < 0 && old > 0 {
                if old == 1 {
                    self.permanence.remove(&source);
                } else {
                    self.permanence.insert(source, old - 1);
                }
                result.weakened += 1;
            }
        }
        result.connected = self
            .permanence
            .values()
            .filter(|&&p| p >= CONNECTED)
            .count();
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_exposure_across_turns_connects_and_correction_weakens() {
        let mut cortex = Cortex::default();
        for _ in 0..3 {
            let mut episode = Episode::default();
            for _ in 0..20 {
                episode.observe(Event::Arguments);
            }
            assert_eq!(cortex.predict(&episode, 8).offset, 0);
            cortex.consolidate(episode);
        }
        let mut e = Episode::default();
        e.observe(Event::Arguments);
        assert_eq!(cortex.predict(&e, 255).offset, 8);
        assert_eq!(cortex.predict(&e, 0).offset, 0);
        e.observe(Event::Read);
        e.observe(Event::Arguments);
        assert_eq!(cortex.predict(&e, 4).offset, 0);
        assert_eq!(cortex.consolidate(e).weakened, 1);
        let mut next = Episode::default();
        next.observe(Event::Arguments);
        assert_eq!(cortex.predict(&next, 4).offset, 0);
    }
}
