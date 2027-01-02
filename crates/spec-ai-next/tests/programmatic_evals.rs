//! Bounded in-process programmatic evaluation, ablation-arm lift, cassette record/replay
//! parameter-drift, `.behavior.json` contract, and `debug_tripwire` tests for `spec-ai-next`.

use serde_json::Value;
use spec_ai_next::transport::cassette::scrub_secrets;
use spec_ai_next::{
    ControlArm, EvalRunner, EvalTransportMode, StepRegime, SyntheticBlinkEmbedder, TripwireRule,
    builtin_scenarios, find_scenario,
};
use std::sync::Arc;

fn validate_monitor_behavior_json(raw: &Value) {
    let obj = raw.as_object().expect("behavior capture must be object");
    assert!(
        obj.get("scenario")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty()),
        "missing truthy scenario"
    );
    assert!(
        obj.get("run_id")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty()),
        "missing truthy run_id"
    );
    assert!(
        obj.get("config").is_some_and(Value::is_object),
        "missing config object"
    );
    let ticks = obj
        .get("ticks")
        .and_then(Value::as_array)
        .expect("missing ticks array");
    assert!(!ticks.is_empty(), "expected non-empty ticks");
    let mut prev = -1i64;
    for item in ticks {
        let t_obj = item.as_object().expect("tick must be object");
        let tick = t_obj
            .get("tick")
            .and_then(Value::as_i64)
            .expect("tick integer");
        assert!(tick > prev, "ticks must strictly increase");
        for req in [
            "input",
            "observed",
            "expected",
            "reward",
            "confidence",
            "evidence",
        ] {
            assert!(t_obj.contains_key(req), "tick missing required key '{req}'");
        }
        prev = tick;
    }
}

#[test]
fn eval_catalog_runs_all_five_scenarios_and_proves_ablation_lifts() {
    let runner = EvalRunner::new(Arc::new(SyntheticBlinkEmbedder::default()));
    let scenarios = builtin_scenarios();
    assert_eq!(scenarios.len(), 5);

    // 1. Run full 5-scenario catalog across FullStack vs AbstainBaseline.
    let suite = runner
        .run_suite(
            &scenarios,
            &[ControlArm::FullStack, ControlArm::AbstainBaseline],
            &EvalTransportMode::Scripted,
        )
        .unwrap();
    assert!(
        suite
            .runs
            .iter()
            .filter(|r| r.arm == ControlArm::FullStack)
            .all(|r| r.passed),
        "every FullStack scenario must pass: {:?}",
        suite
            .runs
            .iter()
            .filter(|r| r.arm == ControlArm::FullStack && !r.passed)
            .map(|r| (&r.scenario_id, &r.turns[0].violations))
            .collect::<Vec<_>>()
    );

    // Verify artifact export & spec-ai-monitor `.behavior.json` schema compliance.
    let out_dir = tempfile::tempdir().unwrap();
    suite.write_artifacts(out_dir.path()).unwrap();
    assert!(out_dir.path().join("eval_report.json").is_file());
    assert!(out_dir.path().join("summary.md").is_file());
    for run in &suite.runs {
        let capture = run.to_monitor_behavior_capture();
        validate_monitor_behavior_json(&capture);
    }

    // 2. L1 Inverse Parametric Knowledge lift on narrow_explicit_audit:
    //    FullStack keeps [Repo Graph] dormant (top_k == 0), saving uncached prompt tokens vs AlwaysRepoGraph.
    let narrow = find_scenario("narrow_explicit_audit").unwrap();
    let narrow_suite = runner
        .run_suite(
            &[narrow],
            &[ControlArm::FullStack, ControlArm::AlwaysRepoGraph],
            &EvalTransportMode::Scripted,
        )
        .unwrap();
    let narrow_full = &narrow_suite.runs[0];
    let narrow_always = &narrow_suite.runs[1];
    assert_eq!(narrow_full.turns[0].report.l1_intake.repo_graph_top_k, 0);
    assert!(narrow_always.turns[0].report.l1_intake.repo_graph_top_k > 0);
    assert!(
        narrow_full.total_uncached_prompt_tokens < narrow_always.total_uncached_prompt_tokens,
        "expected L1 gate suppression to save uncached tokens ({} vs {})",
        narrow_full.total_uncached_prompt_tokens,
        narrow_always.total_uncached_prompt_tokens
    );

    // 3. L1 + L2 + L3 lift on blind_spot_bugfix_and_verify (including real `rustc --test` check):
    //    FullStack recalls [Repo Graph] (fewer steps than NeverRepoGraph) and pulses DeepDiagnose.
    let blind = find_scenario("blind_spot_bugfix_and_verify").unwrap();
    let blind_suite = runner
        .run_suite(
            &[blind],
            &[ControlArm::FullStack, ControlArm::NeverRepoGraph],
            &EvalTransportMode::Scripted,
        )
        .unwrap();
    let blind_full = &blind_suite.runs[0];
    let blind_no_l1 = &blind_suite.runs[1];
    assert!(blind_full.passed);
    assert!(
        blind_full.turns[0]
            .verify_result
            .as_ref()
            .is_some_and(|v| v.passed)
    );
    assert!(blind_full.total_steps < blind_no_l1.total_steps);
    assert_eq!(
        blind_full.turns[0].report.steps[0].l3.applied_regime,
        Some(StepRegime::Scout),
        "blind-spot task without an error trace should start in Scout (20b Low) after recalling [Repo Graph]"
    );
    assert!(
        blind_full.turns[0]
            .report
            .steps
            .iter()
            .skip(1)
            .any(|s| s.l3.applied_regime == Some(StepRegime::DeepDiagnose)),
        "expected post-edit rustc failure to trigger 1-step DeepDiagnose pulse"
    );

    // 4. L3 CompactRecover lift on empty_truncation_and_parse_recovery:
    let trunc_full = suite
        .runs
        .iter()
        .find(|r| {
            r.scenario_id == "empty_truncation_and_parse_recovery" && r.arm == ControlArm::FullStack
        })
        .unwrap();
    let trunc_abstain = suite
        .runs
        .iter()
        .find(|r| {
            r.scenario_id == "empty_truncation_and_parse_recovery"
                && r.arm == ControlArm::AbstainBaseline
        })
        .unwrap();
    assert!(trunc_full.total_completion_tokens < trunc_abstain.total_completion_tokens);

    // 5. L4 TOOL_GATE_GBDT lift on semantic_search_loop_escape:
    let loop_scen = find_scenario("semantic_search_loop_escape").unwrap();
    let loop_suite = runner
        .run_suite(
            &[loop_scen],
            &[ControlArm::FullStack, ControlArm::NoL4Gate],
            &EvalTransportMode::Scripted,
        )
        .unwrap();
    let loop_full = &loop_suite.runs[0];
    let loop_no_l4 = &loop_suite.runs[1];
    assert!(loop_full.total_l4_interventions >= 2);
    assert_eq!(loop_no_l4.total_l4_interventions, 0);
    assert!(loop_full.total_steps < loop_no_l4.total_steps);

    // 6. Fan-out + ColdRestart continuity on four_module_fanout_and_cold_restart:
    let fanout_full = suite
        .runs
        .iter()
        .find(|r| {
            r.scenario_id == "four_module_fanout_and_cold_restart" && r.arm == ControlArm::FullStack
        })
        .unwrap();
    let fanout_abstain = suite
        .runs
        .iter()
        .find(|r| {
            r.scenario_id == "four_module_fanout_and_cold_restart"
                && r.arm == ControlArm::AbstainBaseline
        })
        .unwrap();
    assert_eq!(fanout_full.cold_restarts, 1);
    assert_eq!(fanout_full.turns.len(), 2);
    assert_eq!(fanout_full.turns[0].report.worker_reports.len(), 4);
    assert!(fanout_full.turns[0].report.steps.len() < fanout_abstain.turns[0].report.steps.len());
    // Confirm `.tmind.zst` survived ColdRestart into Session 2!
    assert!(fanout_full.turns[1].report.snapshot_before.l5.episodes >= 1);
    assert!(fanout_full.turns[1].report.snapshot_before.l0.observations >= 1);
}

#[test]
fn eval_cassette_record_and_relaxed_replay_detects_parameter_drift_on_l3_tuning() {
    let redacted = scrub_secrets("Authorization: Bearer gsk_1234567890abcdefABCDEF ok");
    assert!(!redacted.contains("gsk_1234567890"));
    assert!(redacted.contains("<REDACTED_API_KEY>"));

    let emb = Arc::new(SyntheticBlinkEmbedder::default());
    let runner = EvalRunner::new(emb);
    let mut scen = find_scenario("empty_truncation_and_parse_recovery").unwrap();
    let inner_scripted = (scen.scripted_factory.as_ref().unwrap())("full");

    let cas_dir = tempfile::tempdir().unwrap();

    // 1. Record trajectory to `.cassette.json`.
    let recorded = runner
        .run_scenario_arm(
            &scen,
            ControlArm::FullStack,
            &EvalTransportMode::Record {
                live_transport: Arc::new(inner_scripted),
                cassette_dir: cas_dir.path().to_path_buf(),
            },
        )
        .unwrap();
    assert!(recorded.passed);

    // 2. Strict replay with identical neural config -> 0 drifts.
    let strict_replay = runner
        .run_scenario_arm(
            &scen,
            ControlArm::FullStack,
            &EvalTransportMode::Replay {
                cassette_dir: cas_dir.path().to_path_buf(),
                strict: true,
            },
        )
        .unwrap();
    assert!(strict_replay.passed);
    assert!(strict_replay.parameter_drifts.is_empty());

    // 3. Tighten L3 conformal threshold (`1_500 < 19_870`), causing step 0 to abstain from Scout (`20b`, 4096)
    //    to the safe conformal baseline (`120b`, Medium, 8192), then replay in relaxed mode -> captures exact ParameterDrift!
    scen.base_config.control.conformal_threshold_u16 = 1_500;
    let relaxed_replay = runner
        .run_scenario_arm(
            &scen,
            ControlArm::FullStack,
            &EvalTransportMode::Replay {
                cassette_dir: cas_dir.path().to_path_buf(),
                strict: false,
            },
        )
        .unwrap();
    assert!(relaxed_replay.passed);
    assert!(
        !relaxed_replay.parameter_drifts.is_empty(),
        "expected relaxed cassette replay to detect GenerationParams drift after L3 tuning"
    );
    assert_eq!(relaxed_replay.parameter_drifts[0].step_index, 0);
    assert_eq!(
        relaxed_replay.parameter_drifts[0].recorded_params.model,
        "openai/gpt-oss-20b"
    );
    assert_eq!(
        relaxed_replay.parameter_drifts[0].candidate_params.model,
        "openai/gpt-oss-120b"
    );
    assert_eq!(
        relaxed_replay.parameter_drifts[0]
            .candidate_params
            .max_output_tokens,
        8_192
    );
}

#[test]
fn eval_tripwire_fires_with_full_named_sensor_context_on_hazard_and_regime_rules() {
    let runner = EvalRunner::new(Arc::new(SyntheticBlinkEmbedder::default())).with_tripwires(vec![
        TripwireRule::OnRegime {
            regime: StepRegime::DeepDiagnose,
        },
        TripwireRule::OnTruncHazardAbove { threshold: 0.55 },
        TripwireRule::OnL4Intervention,
    ]);

    let blind = find_scenario("blind_spot_bugfix_and_verify").unwrap();
    let trunc = find_scenario("empty_truncation_and_parse_recovery").unwrap();
    let sloop = find_scenario("semantic_search_loop_escape").unwrap();

    let suite = runner
        .run_suite(
            &[blind, trunc, sloop],
            &[ControlArm::FullStack],
            &EvalTransportMode::Scripted,
        )
        .unwrap();
    assert!(suite.all_passed());

    assert!(
        suite.runs[0]
            .tripwire_hits
            .iter()
            .any(|h| h.reason == "on_regime(deep_diagnose)" && h.stall_hazard_01 > 0.60),
        "expected DeepDiagnose tripwire hit on blind_spot_bugfix_and_verify: {:?}",
        suite.runs[0].tripwire_hits
    );
    assert!(
        suite.runs[1]
            .tripwire_hits
            .iter()
            .any(|h| h.reason.starts_with("trunc_hazard(") && h.trunc_hazard_01 >= 0.55),
        "expected trunc_hazard tripwire hit on empty_truncation_and_parse_recovery: {:?}",
        suite.runs[1].tripwire_hits
    );
    assert!(
        suite.runs[2]
            .tripwire_hits
            .iter()
            .any(|h| h.reason == "on_l4_intervention"),
        "expected L4 tripwire hit on semantic_search_loop_escape: {:?}",
        suite.runs[2].tripwire_hits
    );
}
