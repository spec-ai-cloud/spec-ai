use super::{Turn, Value, json};
use spec_ai_next::{StepRegime, TurnReport};

pub const EVENTS: &str = "spec_ai.neural.events";

impl Turn {
    // Keep the ordered observations on the root so history and live traces share a format.
    pub(super) fn neural(&mut self, mut event: Value) {
        let root = &mut self.spans[0];
        event["ms"] = json!((super::now() - root.start as i64).max(0));
        let events = root
            .attributes
            .entry(EVENTS.into())
            .or_insert_with(|| json!([]));
        if let Some(list) = events.as_array_mut() {
            list.push(event);
        }
    }
}

pub(super) fn episode(report: &TurnReport) -> Value {
    let mut changes = Vec::new();
    let before = &report.snapshot_before.l5.raw_q_values;
    let after = &report.snapshot_after.l5.raw_q_values;
    for (state, (old, new)) in before.iter().zip(after).enumerate() {
        for (arm, (&a, &b)) in StepRegime::ALL.iter().zip(old.iter().zip(new)) {
            if a != b {
                changes.push(json!({"state":state,"arm":arm.as_str(),
                    "before":f64::from(a)/65536., "after":f64::from(b)/65536.}));
            }
        }
    }
    json!({"kind":"Episode","consolidation":report.consolidation, "reward":report.l5_episode.terminal_reward,
        "clean":report.completed_cleanly, "changes":changes})
}
