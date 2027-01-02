use spec_ai_next::{
    ControlLoopHook, NextAgent, NextConfig, ScriptedStep, ScriptedTransport, StepRegime,
    SyntheticBlinkEmbedder,
};
use std::sync::Arc;

struct Gain(u8);
impl ControlLoopHook for Gain {
    fn cortex_gain(&self) -> u8 {
        self.0
    }
}

#[tokio::test]
async fn repeated_rejections_in_distinct_turns_bias_only_the_subsequent_diagnosis_score() {
    let dir = tempfile::tempdir().unwrap();
    let agent = || {
        let script = (0..4)
            .flat_map(|_| {
                [
                    ScriptedStep::FailToolUse("schema".into()),
                    ScriptedStep::FailToolUse("schema".into()),
                    ScriptedStep::final_text("Done", 1),
                ]
            })
            .collect();
        NextAgent::new(
            dir.path(),
            NextConfig::default(),
            Arc::new(SyntheticBlinkEmbedder::default()),
            Arc::new(ScriptedTransport::new(script)),
        )
    };
    let mut trained = agent();
    for n in 0..3 {
        let report = trained.run_turn("Read sample.txt").await.unwrap();
        let prediction = report.steps[1].l3.cortex.unwrap();
        assert_eq!(prediction.permanence, n);
        assert_eq!(prediction.offset, 0);
        assert_eq!(report.consolidation.unwrap().reinforced, 1);
    }
    let snapshot = serde_json::to_value(trained.session_snapshot()).unwrap();
    let mut policies = vec![];
    for gain in [0, 8] {
        let mut resumed = agent();
        resumed.restore_session(&serde_json::from_value(snapshot.clone()).unwrap());
        resumed.set_hook(Some(Arc::new(Gain(gain))));
        let report = resumed.run_turn("Read sample.txt").await.unwrap();
        assert_eq!(report.steps[0].l3.cortex.unwrap().offset, 0);
        assert_eq!(report.steps[1].l3.cortex.unwrap().offset, gain as i8);
        policies.push(report.steps[1].l3.logits_i8);
    }
    let mut expected = policies[0];
    let arm = StepRegime::DeepDiagnose as usize;
    expected[arm] = expected[arm].saturating_add(8);
    assert_eq!(policies[1], expected);
    assert_ne!(policies[0], policies[1]);
}
