//! Bounded tests for pure-integer FORGE `QTtaAdapter` (`L3TtaAdapter`) and the empirically
//! verified lazy monotonic KV-cache ratchet (Step 0 stays on `scout` until `coder` KV warms).

use serde_json::json;
use spec_ai_next::layers::l3_step_policy::{L3_HID_DIM, L3_IN_DIM};
use spec_ai_next::layers::l3_tta::L3TtaAdapter;
use spec_ai_next::{
    ModelTierRoutes, NextAgent, NextConfig, ReasoningEffort, ScriptedStep, ScriptedTransport,
    StepRegime, SyntheticBlinkEmbedder,
};
use std::sync::Arc;

#[test]
fn l3_tta_adapter_adapts_requantizers_and_biases_on_gain_shifted_sensor_window() {
    let mut weights = [[0i8; L3_IN_DIM]; L3_HID_DIM];
    for (ch, row) in weights.iter_mut().enumerate() {
        for (i, w) in row.iter_mut().enumerate() {
            *w = (((ch as i32 * 5 + i as i32 * 3) % 13) - 6) as i8;
        }
    }
    let biases = [0i32; L3_HID_DIM];
    let mut tta = L3TtaAdapter::from_weights(weights, biases, 2);

    let mut last_tel = tta.telemetry();
    for t in 0..4 {
        let mut frame = [0i8; L3_IN_DIM];
        for (i, v) in frame.iter_mut().enumerate() {
            let shifted = (((i as i32 * 7 + t * 11) % 31) - 15) * 3 + 20;
            *v = shifted.clamp(-127, 127) as i8;
        }
        last_tel = tta.observe_and_adapt(&frame);
    }

    assert_eq!(last_tel.observations, 4);
    assert!(
        last_tel.adapted_channels > 0,
        "gain-shifted window must adapt at least one channel via QTtaAdapter"
    );
    let out = tta.forward_adapted(&[12i8; L3_IN_DIM]);
    assert!(out.iter().any(|&x| x != 0));
}

#[tokio::test]
async fn step0_stays_on_scout_until_coder_kv_is_warmed() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("src.rs"), "pub fn val() -> i32 { 1 }\n").unwrap();

    let mut cfg = NextConfig::default();
    cfg.routes = ModelTierRoutes {
        scout: "scout-20b".to_string(),
        coder: "coder-120b".to_string(),
        deep: "coder-120b".to_string(),
    };
    let emb = Arc::new(SyntheticBlinkEmbedder::default());

    let mut_transport = Arc::new(ScriptedTransport::new(vec![
        ScriptedStep::tool_calls(
            vec![(
                "file_edit",
                json!({"path": "src.rs", "old_string": "1", "new_string": "2"}),
            )],
            24,
        ),
        ScriptedStep::final_text("Updated val() to 2.", 12),
    ]));
    let mut mut_agent = NextAgent::new(dir.path(), cfg, emb, mut_transport.clone());
    let mut_report = mut_agent
        .run_turn("Fix the bug in `src.rs` so `val()` returns 2.")
        .await
        .unwrap();
    assert!(mut_report.completed_cleanly);
    assert_eq!(
        mut_report.steps[0].l3.applied_regime,
        Some(StepRegime::Scout)
    );
    assert_eq!(
        mut_transport.parent_calls()[0].params.model,
        "scout-20b",
        "step 0 starts on cheap scout tier before coder KV cache is warmed"
    );
    assert_eq!(
        mut_transport.parent_calls()[0].params.effort,
        ReasoningEffort::Low
    );
}
