// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use aiperf_eval::model::report::{
    plan::{AgentIdentityV1, PublicEvalRunPlanInputV1, PublicEvalRunPlanV1, PublicTaskV1},
    render::{render_csv, render_json, render_md},
    row::{
        ClassifiedTrialInputV1, ClassifiedTrialRowV1, EvidenceHealth, EvidenceKind,
        RedactedEvidenceClaimV1, ResultMode,
    },
    v1::{ConfidenceMethodV1, build_eval_run_report},
    vocabulary::{
        Authority, CauseCode, DenominatorPolicy, ExecutionState, FiniteScore, IntegrityClass,
        PassPredicate, QualityKind, ScoreMetric,
    },
};
use serde_json::json;

fn plan() -> PublicEvalRunPlanV1 {
    PublicEvalRunPlanV1::new(PublicEvalRunPlanInputV1 {
        eval_run_id: "eval-run-1".to_owned(),
        protected_plan_digest: "a".repeat(64),
        public_plan_digest: "b".repeat(64),
        suite_digest: "c".repeat(64),
        tasks: vec![PublicTaskV1 {
            task_id: "task-1".to_owned(),
            task_digest: "d".repeat(64),
            ordinal: 1,
            result_mode: ResultMode::LiveAgentEvaluation,
            authority: Authority::AiperfVerified,
        }],
        repetitions: 2,
        max_infra_retries: 1,
        agent_identity: AgentIdentityV1::Native {
            dialect: "responses".to_owned(),
            live_policy_digest: "e".repeat(64),
            aiperf_version: "0.13.0".to_owned(),
        },
        score_metric: ScoreMetric::new("reward").unwrap(),
        pass_predicate: PassPredicate::equals_one(),
        denominator_policy: DenominatorPolicy::ModelAttributableV1,
    })
    .unwrap()
}

fn row(rep: u32, trial: u32, score: Option<f64>) -> ClassifiedTrialRowV1 {
    let scored = score.is_some();
    ClassifiedTrialRowV1::new(ClassifiedTrialInputV1 {
        task_id: "task-1".to_owned(),
        task_digest: "d".repeat(64),
        repetition_index: rep,
        trial_index: trial,
        retry_of: (trial > 1).then_some(trial - 1),
        result_mode: ResultMode::LiveAgentEvaluation,
        authority: Authority::AiperfVerified,
        execution: if scored {
            ExecutionState::Completed
        } else {
            ExecutionState::Failed
        },
        integrity: if scored {
            IntegrityClass::Valid
        } else {
            IntegrityClass::InvalidEnvironment
        },
        quality_kind: if scored {
            QualityKind::VerifiedScore
        } else {
            QualityKind::NotApplicable
        },
        selected_score: score.map(|value| FiniteScore::try_from(value).unwrap()),
        cause: (!scored).then_some(CauseCode::ContainerLost),
        evidence_claims: if scored {
            vec![
                RedactedEvidenceClaimV1::new(
                    EvidenceKind::VerifierResult,
                    EvidenceHealth::Healthy,
                    true,
                    "f".repeat(64),
                    Some("1".repeat(64)),
                )
                .unwrap(),
            ]
        } else {
            vec![]
        },
    })
    .unwrap()
}

#[test]
fn two_repetitions_with_infra_retry_have_hand_calculated_intervals() {
    let trials = [row(2, 1, Some(1.0)), row(1, 2, Some(0.0)), row(1, 1, None)];
    let report = build_eval_run_report(&plan(), &trials).unwrap();
    let segment = &report.segments[0];
    assert_eq!(
        (
            segment.coverage.requested,
            segment.coverage.started,
            segment.coverage.scored,
            segment.coverage.retries,
            segment.coverage.excluded_trials,
            segment.coverage.missing
        ),
        (2, 2, 2, 1, 1, 0)
    );
    assert_eq!(segment.excluded_causes[0].cause, CauseCode::ContainerLost);
    assert_eq!(segment.excluded_causes[0].count, 1);
    let score = segment.score.as_ref().unwrap();
    assert_eq!(score.n, 2);
    assert_eq!(score.mean.get(), 0.5);
    assert!((score.sample_sd.unwrap().get() - 0.5_f64.sqrt()).abs() < 1e-14);
    assert_eq!(score.standard_error.unwrap().get(), 0.5);
    // For df=1, t(.975) = cot(pi/40), so the half-width is 6.353102368087352.
    let ci = score.confidence_interval.as_ref().unwrap();
    assert_eq!(ci.method, ConfidenceMethodV1::StudentT);
    assert!((ci.low.get() - (0.5 - 6.353_102_368_087_352)).abs() < 1e-12);
    assert!((ci.high.get() - (0.5 + 6.353_102_368_087_352)).abs() < 1e-12);
    assert_eq!(
        score.contributing_trials,
        ["task-1:rep-0001:trial-0002", "task-1:rep-0002:trial-0001"]
    );
    let pass = segment.pass.as_ref().unwrap();
    assert_eq!((pass.passes, pass.eligible, pass.rate.get()), (1, 2, 0.5));
    assert_eq!(
        pass.confidence_interval.as_ref().unwrap().method,
        ConfidenceMethodV1::WilsonScore
    );
    assert!((pass.confidence_interval.as_ref().unwrap().low.get() - 0.094531).abs() < 1e-5);
    assert_eq!(report.rows[0].selected_trial_ordinal, Some(2));
    assert!(!report.rows[0].trials[0].selected);
    assert_eq!(report.rows[0].trials.len(), 2);
}

#[test]
fn raw_renderings_are_stable_and_contain_no_protected_canaries() {
    let report = build_eval_run_report(
        &plan(),
        &[row(2, 1, Some(1.0)), row(1, 2, Some(0.0)), row(1, 1, None)],
    )
    .unwrap();
    let reordered = build_eval_run_report(
        &plan(),
        &[row(1, 1, None), row(1, 2, Some(0.0)), row(2, 1, Some(1.0))],
    )
    .unwrap();
    let json = render_json(&report).unwrap();
    let csv = render_csv(&report).unwrap();
    let markdown = render_md(&report).unwrap();
    assert_eq!(json, include_str!("golden/two-rep.json"));
    assert_eq!(csv, include_str!("golden/two-rep.csv"));
    assert_eq!(markdown, include_str!("golden/two-rep.md"));
    assert_eq!(json, render_json(&reordered).unwrap());
    assert_eq!(csv, render_csv(&reordered).unwrap());
    assert_eq!(markdown, render_md(&reordered).unwrap());
    assert_eq!(
        aiperf_eval::model::report::v1::EvalRunReportV1::decode_json(json.as_bytes()).unwrap(),
        report
    );
    let records = csv::Reader::from_reader(csv.as_bytes())
        .records()
        .map(|record| record.unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        records
            .iter()
            .filter(|record| &record[0] == "repetition")
            .map(|record| record[8].parse::<u32>().unwrap())
            .sum::<u32>(),
        3
    );
    assert_eq!(&records[2][0], "aggregate");
    assert_eq!(&records[2][8], "3");
    assert_eq!(&records[2][23], "equals(1)");
    assert_eq!(json.matches("\"task_id\": \"task-1\"").count(), 2);
    assert_eq!(csv.lines().count(), 4); // header, two repetitions and aggregate
    assert!(csv.contains("aggregate,eval-run-1"));
    assert!(markdown.contains("native/responses policy="));
    assert!(markdown.contains("pass predicate: `equals(1)`"));
    assert!(markdown.contains("1 passed / 2 eligible"));
    assert!(markdown.contains("container_lost"));
    for output in [&json, &csv, &markdown] {
        for canary in [
            "/protected/root",
            "https://secret.example",
            "sk_sensitive_canary",
            "raw_locator",
            "ProtectedEvidencePointerV1",
        ] {
            assert!(!output.contains(canary), "leaked {canary}");
        }
    }
    let decoded: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded["segments"][0]["score"]["mean"], 0.5);
    assert_eq!(decoded["segments"][0]["coverage"]["excluded_trials"], 1);
}

#[test]
fn csv_and_markdown_label_the_declared_pass_rule() {
    let mut threshold_plan = serde_json::to_value(plan()).unwrap();
    threshold_plan["pass_predicate"] = json!({"kind": "at_least", "threshold": 0.75});
    let threshold_plan: PublicEvalRunPlanV1 = serde_json::from_value(threshold_plan).unwrap();
    let report = build_eval_run_report(
        &threshold_plan,
        &[row(1, 1, Some(0.0)), row(2, 1, Some(1.0))],
    )
    .unwrap();
    assert_eq!(report.segments[0].pass.as_ref().unwrap().rate.get(), 0.5);
    assert!(
        render_csv(&report)
            .unwrap()
            .contains(",at_least(0.75),model_attributable_v1")
    );
    assert!(
        render_md(&report)
            .unwrap()
            .contains("pass predicate: `at_least(0.75)`")
    );
    let mut continuous = serde_json::to_value(plan()).unwrap();
    continuous["pass_predicate"] = json!({"kind": "none"});
    let continuous: PublicEvalRunPlanV1 = serde_json::from_value(continuous).unwrap();
    let report = build_eval_run_report(&continuous, &[]).unwrap();
    assert!(
        render_csv(&report)
            .unwrap()
            .contains(",none,model_attributable_v1")
    );
    assert!(
        render_md(&report)
            .unwrap()
            .contains("pass predicate: `none`")
    );
}

#[test]
fn public_plan_and_report_refuse_secret_paths_locators_unknown_fields() {
    let original = serde_json::to_value(plan()).unwrap();
    for (field, value) in [
        ("protected_path", "/protected/root"),
        ("locator", "https://secret.example"),
        ("secret", "sk_sensitive_canary"),
    ] {
        let mut bad = original.clone();
        bad[field] = json!(value);
        assert!(serde_json::from_value::<PublicEvalRunPlanV1>(bad).is_err());
    }
    for bad_name in [
        "/protected/root",
        "https://secret.example",
        "sk_sensitive_canary",
        "sk-proj-synthetic-canary",
        "safe-sk-proj-synthetic-canary",
        "raw_locator/path",
    ] {
        let mut bad = original.clone();
        bad["agent_identity"]["dialect"] = json!(bad_name);
        assert!(
            serde_json::from_value::<PublicEvalRunPlanV1>(bad).is_err(),
            "{bad_name}"
        );
        let mut bad = original.clone();
        bad["tasks"][0]["task_id"] = json!(bad_name);
        assert!(serde_json::from_value::<PublicEvalRunPlanV1>(bad).is_err());
    }
    let mut bad_run = original.clone();
    bad_run["eval_run_id"] = json!("sk-proj-synthetic-canary");
    assert!(serde_json::from_value::<PublicEvalRunPlanV1>(bad_run).is_err());
    let mut harbor = original.clone();
    harbor["agent_identity"] = json!({"kind":"harbor","harbor_agent_name":"agentx","pin":"pin-1"});
    harbor["tasks"][0]["authority"] = json!("harbor_reported");
    for field in ["harbor_agent_name", "pin"] {
        let mut bad = harbor.clone();
        bad["agent_identity"][field] = json!("sk-proj-synthetic-canary");
        assert!(serde_json::from_value::<PublicEvalRunPlanV1>(bad).is_err());
    }
    assert!(ScoreMetric::new("sk-proj-synthetic-canary").is_err());
    assert!(ScoreMetric::new("task-score").is_ok());
    assert_eq!(plan().tasks()[0].task_id, "task-1");
    let mut bad_row = serde_json::to_value(row(1, 1, Some(1.0))).unwrap();
    bad_row["task_id"] = json!("sk-proj-synthetic-canary");
    assert!(serde_json::from_value::<ClassifiedTrialRowV1>(bad_row).is_err());
    let report = build_eval_run_report(&plan(), &[row(1, 1, Some(1.0))]).unwrap();
    let mut bad = serde_json::to_value(&report).unwrap();
    bad["rows"][0]["trials"][0]["raw_locator"] = json!("/protected/root");
    assert!(
        serde_json::from_value::<aiperf_eval::model::report::v1::EvalRunReportV1>(bad).is_err()
    );
    let mut bad = report;
    bad.rows[0].task_id = "sk_sensitive_canary".to_owned();
    assert!(serde_json::to_string(&bad).is_err());
    assert!(render_csv(&bad).is_err());
    assert!(render_md(&bad).is_err());
}

#[test]
fn report_retains_bounded_redacted_claims_and_health_rollup() {
    let mut projection = serde_json::to_value(row(1, 1, Some(1.0))).unwrap();
    projection["evidence_claims"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "kind": "audit", "health": "missing", "required_for_quality": false,
            "producer": "f".repeat(64)
        }));
    let projection: ClassifiedTrialRowV1 = serde_json::from_value(projection).unwrap();
    let report = build_eval_run_report(&plan(), &[projection]).unwrap();
    let claims = &report.rows[0].trials[0].evidence_claims;
    assert_eq!(claims.len(), 2);
    assert_eq!(claims[0].health(), EvidenceHealth::Healthy);
    let expected_digest = "1".repeat(64);
    assert_eq!(claims[0].digest(), Some(expected_digest.as_str()));
    assert_eq!(claims[1].health(), EvidenceHealth::Missing);
    assert_eq!(report.segments[0].evidence_health.len(), 2);
    assert_eq!(
        report.segments[0].evidence_health[0].health,
        EvidenceHealth::Healthy
    );
    assert_eq!(
        report.segments[0].evidence_health[1].health,
        EvidenceHealth::Missing
    );
    let json = render_json(&report).unwrap();
    assert!(json.contains("\"digest\": \"111111111111"));
    assert!(render_csv(&report).unwrap().contains("healthy:1;missing:1"));
    assert!(
        render_md(&report)
            .unwrap()
            .contains("Evidence health (redacted claim counts):")
    );
    let original: serde_json::Value = serde_json::from_str(&json).unwrap();
    for (pointer, value) in [
        (
            "/rows/0/trials/0/evidence_claims/0/health",
            json!("missing"),
        ),
        ("/segments/0/evidence_health/0/count", json!(2)),
    ] {
        let mut bad = original.clone();
        *bad.pointer_mut(pointer).unwrap() = value;
        assert!(
            aiperf_eval::model::report::v1::EvalRunReportV1::decode_json(
                &serde_json::to_vec(&bad).unwrap()
            )
            .is_err()
        );
    }
    let mut bad = original;
    bad["rows"][0]["trials"][0]["evidence_claims"][0]["raw_locator"] = json!("/protected/root");
    assert!(
        aiperf_eval::model::report::v1::EvalRunReportV1::decode_json(
            &serde_json::to_vec(&bad).unwrap()
        )
        .is_err()
    );
}

#[test]
fn decoded_report_rejects_forged_coverage_causes_and_statistics() {
    let report = build_eval_run_report(
        &plan(),
        &[row(1, 1, None), row(1, 2, Some(0.0)), row(2, 1, Some(1.0))],
    )
    .unwrap();
    let original = serde_json::to_value(&report).unwrap();
    for (pointer, forged) in [
        ("/segments/0/coverage/missing", json!(1)),
        ("/segments/0/coverage/scored", json!(1)),
        ("/segments/0/excluded_causes/0/count", json!(99)),
        ("/segments/0/pass/passes", json!(99)),
        ("/segments/0/pass/rate", json!(0.9)),
        ("/segments/0/score/mean", json!(0.9)),
        // Truncated bounds are inconsistent summaries, not valid alternate renderings.
        (
            "/segments/0/score/confidence_interval/low",
            json!(-5.853_102_368),
        ),
        (
            "/segments/0/score/confidence_interval/high",
            json!(6.853_102_368),
        ),
        ("/rows/0/trials/1/selected_score", json!(0.9)),
    ] {
        let mut bad = original.clone();
        *bad.pointer_mut(pointer).unwrap() = forged;
        assert!(
            serde_json::from_value::<aiperf_eval::model::report::v1::EvalRunReportV1>(bad).is_err(),
            "{pointer}"
        );
    }
    let mut bad = original.clone();
    bad["segments"] = json!([]);
    assert!(
        serde_json::from_value::<aiperf_eval::model::report::v1::EvalRunReportV1>(bad).is_err()
    );
    let mut bad = report;
    bad.segments[0].pass.as_mut().unwrap().passes = 99;
    assert!(render_json(&bad).is_err());
    assert!(render_csv(&bad).is_err());
    assert!(render_md(&bad).is_err());
}

#[test]
fn decoded_report_refuses_reordered_or_gapped_requested_rows() {
    let original = include_str!("golden/two-rep.json");
    let mut report =
        aiperf_eval::model::report::v1::EvalRunReportV1::decode_json(original.as_bytes()).unwrap();
    let mut reordered: serde_json::Value = serde_json::from_str(original).unwrap();
    reordered["rows"].as_array_mut().unwrap().swap(0, 1);
    reordered["segments"][0]["score"]["contributing_trials"]
        .as_array_mut()
        .unwrap()
        .swap(0, 1);
    let bytes = serde_json::to_vec(&reordered).unwrap();
    assert!(aiperf_eval::model::report::v1::EvalRunReportV1::decode_json(&bytes).is_err());
    report.rows.swap(0, 1);
    report.segments[0]
        .score
        .as_mut()
        .unwrap()
        .contributing_trials
        .swap(0, 1);
    assert!(render_json(&report).is_err());
    assert!(render_csv(&report).is_err());
    assert!(render_md(&report).is_err());
    let mut gap: serde_json::Value = serde_json::from_str(original).unwrap();
    gap["rows"][1]["repetition_ordinal"] = json!(3);
    assert!(
        aiperf_eval::model::report::v1::EvalRunReportV1::decode_json(
            &serde_json::to_vec(&gap).unwrap()
        )
        .is_err()
    );
    let mut bad_ordinal: serde_json::Value = serde_json::from_str(original).unwrap();
    bad_ordinal["rows"][0]["task_ordinal"] = json!(2);
    assert!(
        aiperf_eval::model::report::v1::EvalRunReportV1::decode_json(
            &serde_json::to_vec(&bad_ordinal).unwrap()
        )
        .is_err()
    );
}

#[test]
fn decoded_report_rejects_impossible_selected_terminals_and_causes() {
    let original = include_str!("golden/two-rep.json");
    let mut report =
        aiperf_eval::model::report::v1::EvalRunReportV1::decode_json(original.as_bytes()).unwrap();
    let source: serde_json::Value = serde_json::from_str(original).unwrap();
    for (execution, cause) in [
        ("failed", "reporting_failed"),
        ("completed", "container_lost"),
        ("cancelled", "cancelled_by_operator"),
    ] {
        let mut bad = source.clone();
        bad["rows"][0]["trials"][1]["execution"] = json!(execution);
        bad["rows"][0]["trials"][1]["cause"] = json!(cause);
        let bytes = serde_json::to_vec(&bad).unwrap();
        assert!(
            aiperf_eval::model::report::v1::EvalRunReportV1::decode_json(&bytes).is_err(),
            "{execution}/{cause}"
        );
    }
    report.rows[0].trials[1].execution = ExecutionState::Failed;
    report.rows[0].trials[1].cause = Some(CauseCode::ReportingFailed);
    assert!(render_json(&report).is_err());
    assert!(render_csv(&report).is_err());
    assert!(render_md(&report).is_err());
}

#[test]
fn bounded_json_admission_rejects_nested_attempt_overflow() {
    let report = build_eval_run_report(&plan(), &[row(1, 1, Some(0.0))]).unwrap();
    let mut bad = serde_json::to_value(&report).unwrap();
    let trial = bad["rows"][0]["trials"][0].clone();
    bad["rows"][0]["trials"] = json!(vec![trial; 102]);
    assert!(
        serde_json::from_value::<aiperf_eval::model::report::v1::EvalRunReportV1>(bad).is_err()
    );
    let mut too_many_claims = serde_json::to_value(row(1, 1, Some(1.0))).unwrap();
    let claim = too_many_claims["evidence_claims"][0].clone();
    too_many_claims["evidence_claims"] = json!(vec![claim; 17]);
    assert!(serde_json::from_value::<ClassifiedTrialRowV1>(too_many_claims).is_err());
    assert!(
        aiperf_eval::model::report::v1::EvalRunReportV1::decode_json(&vec![
            b' ';
            64 * 1024 * 1024 + 1
        ])
        .is_err()
    );
    assert!(PublicEvalRunPlanV1::decode_json(&vec![b' '; 64 * 1024 * 1024 + 1]).is_err());
}

fn excluded_report(
    row_count: u32,
    attempts_per_row: u32,
    padded_ids: bool,
) -> aiperf_eval::model::report::v1::EvalRunReportV1 {
    let mut report = build_eval_run_report(&plan(), &[row(1, 1, None)]).unwrap();
    let original = report.rows[0].trials[0].clone();
    let trials = (1..=attempts_per_row)
        .map(|index| {
            let mut trial = original.clone();
            trial.trial_ordinal = index;
            trial.retry_of_trial_ordinal = (index > 1).then_some(index - 1);
            trial
        })
        .collect::<Vec<_>>();
    let mut template = report.rows[0].clone();
    template.trials = trials;
    report.rows = (0..row_count)
        .map(|index| {
            let mut row = template.clone();
            row.task_id = if padded_ids {
                format!("task-{index:05}-{}", "x".repeat(117))
            } else {
                format!("task-{index:05}")
            };
            row.task_ordinal = index + 1;
            row.repetition_ordinal = 1;
            row
        })
        .collect();
    let total = u64::from(row_count) * u64::from(attempts_per_row);
    let started = u64::from(row_count) * u64::from(attempts_per_row > 0);
    let coverage = &mut report.segments[0].coverage;
    coverage.requested = u64::from(row_count);
    coverage.started = started;
    coverage.terminal = started;
    coverage.excluded_trials = total;
    coverage.retries = total - started;
    coverage.missing = u64::from(row_count);
    if total == 0 {
        report.segments[0].excluded_causes.clear();
    } else {
        report.segments[0].excluded_causes[0].count = total;
    }
    report
}

#[test]
fn decoded_report_refuses_suite_wide_attempt_overflow() {
    let report = excluded_report(2_001, 100, false);
    assert!(report.validate().is_err());
    let raw = json!({
        "schema_version": report.schema_version,
        "eval_run_id": report.eval_run_id,
        "public_plan_digest": report.public_plan_digest,
        "rows": report.rows,
        "segments": report.segments,
    });
    let bytes = serde_json::to_vec(&raw).unwrap();
    assert!(bytes.len() < 64 * 1024 * 1024);
    assert!(aiperf_eval::model::report::v1::EvalRunReportV1::decode_json(&bytes).is_err());
}

#[test]
fn all_renderers_refuse_an_oversized_but_consistent_report() {
    let report = excluded_report(100_000, 2, true);
    assert!(report.validate().is_ok());
    assert!(render_json(&report).is_err());
    assert!(render_csv(&report).is_err());
    assert!(render_md(&report).is_err());
}

#[test]
fn csv_refuses_large_output_even_when_json_fits() {
    let mut report = excluded_report(100_000, 0, true);
    report.eval_run_id = "r".repeat(128);
    let AgentIdentityV1::Native {
        dialect,
        aiperf_version,
        ..
    } = &mut report.segments[0].agent_identity
    else {
        panic!("test report must have a native agent");
    };
    *dialect = "d".repeat(128);
    *aiperf_version = "v".repeat(128);
    report.segments[0].score_metric = ScoreMetric::new("m".repeat(256)).unwrap();
    assert!(report.validate().is_ok());
    assert!(render_json(&report).is_ok());
    assert!(render_csv(&report).is_err());
    assert!(render_md(&report).is_ok());
}

#[test]
fn missing_and_single_observation_never_claim_confidence() {
    let report = build_eval_run_report(&plan(), &[row(1, 1, Some(0.0))]).unwrap();
    let segment = &report.segments[0];
    assert_eq!(segment.coverage.missing, 1);
    assert_eq!(segment.score.as_ref().unwrap().n, 1);
    assert!(
        segment
            .score
            .as_ref()
            .unwrap()
            .confidence_interval
            .is_none()
    );
    assert!(segment.pass.as_ref().unwrap().confidence_interval.is_none());
    let json = render_json(&report).unwrap();
    assert!(!json.contains("confidence_interval"));
}

#[test]
fn unknown_tasks_duplicate_attempts_and_unbounded_retries_fail_closed() {
    let initial = row(1, 1, None);
    assert!(build_eval_run_report(&plan(), &[initial.clone(), initial]).is_err());
    assert!(build_eval_run_report(&plan(), &[row(1, 2, Some(0.0))]).is_err());
    assert!(build_eval_run_report(&plan(), &[row(1, 1, Some(1.0)), row(1, 2, Some(0.0))]).is_err());
    let mut bad = serde_json::to_value(row(1, 1, Some(1.0))).unwrap();
    bad["task_id"] = json!("other-task");
    let bad: ClassifiedTrialRowV1 = serde_json::from_value(bad).unwrap();
    assert!(build_eval_run_report(&plan(), &[bad]).is_err());
}

#[test]
fn builder_refuses_input_above_suite_attempt_ceiling() {
    let trials = vec![row(1, 1, None); 200_001];
    assert!(build_eval_run_report(&plan(), &trials).is_err());
}

#[test]
fn plan_refuses_retry_capacity_before_builder_grouping() {
    let mut near = serde_json::to_value(plan()).unwrap();
    near["repetitions"] = json!(1_980);
    near["max_infra_retries"] = json!(100);
    let near: PublicEvalRunPlanV1 = serde_json::from_value(near).unwrap();
    let report = build_eval_run_report(&near, &[]).unwrap();
    assert_eq!(report.rows.len(), 1_980);
    assert_eq!(
        aiperf_eval::model::report::v1::EvalRunReportV1::decode_json(
            render_json(&report).unwrap().as_bytes()
        )
        .unwrap(),
        report
    );
    let mut over = serde_json::to_value(near).unwrap();
    over["repetitions"] = json!(1_981);
    assert!(serde_json::from_value::<PublicEvalRunPlanV1>(over).is_err());
}

#[test]
fn continuous_predicate_omits_pass_rate_and_nonaccuracy_omits_all_accuracy() {
    let mut continuous = serde_json::to_value(plan()).unwrap();
    continuous["pass_predicate"] = json!({"kind": "none"});
    let continuous: PublicEvalRunPlanV1 = serde_json::from_value(continuous).unwrap();
    let report = build_eval_run_report(&continuous, &[row(1, 1, Some(0.0))]).unwrap();
    assert!(report.segments[0].score.is_some());
    assert!(report.segments[0].pass.is_none());
    let mut replay = serde_json::to_value(plan()).unwrap();
    replay["tasks"][0]["result_mode"] = json!("deterministic_replay");
    replay["tasks"][0]["authority"] = json!("unverified");
    let replay: PublicEvalRunPlanV1 = serde_json::from_value(replay).unwrap();
    let report = build_eval_run_report(&replay, &[]).unwrap();
    assert!(report.segments[0].score.is_none());
    assert!(report.segments[0].pass.is_none());
    assert_eq!(report.segments[0].coverage.missing, 2);
}

#[test]
fn live_and_replay_tasks_have_separate_authority_segments() {
    let mut mixed = serde_json::to_value(plan()).unwrap();
    mixed["tasks"].as_array_mut().unwrap().push(json!({
        "task_id": "replay-1", "task_digest": "a".repeat(64), "ordinal": 2,
        "result_mode": "deterministic_replay", "authority": "unverified",
    }));
    let mixed: PublicEvalRunPlanV1 = serde_json::from_value(mixed).unwrap();
    let report = build_eval_run_report(&mixed, &[row(1, 1, Some(1.0))]).unwrap();
    assert_eq!(report.segments.len(), 2);
    assert_eq!(report.segments[0].authority, Authority::AiperfVerified);
    assert_eq!(report.segments[0].coverage.scored, 1);
    assert_eq!(report.segments[1].authority, Authority::Unverified);
    assert_eq!(report.segments[1].coverage.missing, 2);
    assert!(report.segments[1].pass.is_none());
    assert!(report.segments[1].score.is_none());
    assert_eq!(
        aiperf_eval::model::report::v1::EvalRunReportV1::decode_json(
            render_json(&report).unwrap().as_bytes()
        )
        .unwrap(),
        report
    );
    let mut swapped = report.clone();
    swapped.segments.swap(0, 1);
    assert!(swapped.validate().is_err());
    assert!(render_json(&swapped).is_err());
    let mut encoded = serde_json::to_value(&report).unwrap();
    encoded["segments"].as_array_mut().unwrap().swap(0, 1);
    assert!(
        aiperf_eval::model::report::v1::EvalRunReportV1::decode_json(
            &serde_json::to_vec(&encoded).unwrap()
        )
        .is_err()
    );
}

#[test]
fn valid_unscored_is_nonpass_but_not_numeric_zero() {
    let unscored = ClassifiedTrialRowV1::new(ClassifiedTrialInputV1 {
        task_id: "task-1".to_owned(),
        task_digest: "d".repeat(64),
        repetition_index: 2,
        trial_index: 1,
        retry_of: None,
        result_mode: ResultMode::LiveAgentEvaluation,
        authority: Authority::AiperfVerified,
        execution: ExecutionState::Failed,
        integrity: IntegrityClass::Valid,
        quality_kind: QualityKind::ValidUnscored,
        selected_score: None,
        cause: Some(CauseCode::InvalidModelAction),
        evidence_claims: vec![],
    })
    .unwrap();
    let report = build_eval_run_report(&plan(), &[row(1, 1, Some(1.0)), unscored]).unwrap();
    let segment = &report.segments[0];
    assert_eq!(segment.coverage.valid_unscored, 1);
    assert_eq!(
        (
            segment.pass.as_ref().unwrap().passes,
            segment.pass.as_ref().unwrap().eligible
        ),
        (1, 2)
    );
    assert_eq!(segment.score.as_ref().unwrap().n, 1);
    assert_eq!(segment.score.as_ref().unwrap().mean.get(), 1.0);
    assert!(
        segment
            .score
            .as_ref()
            .unwrap()
            .confidence_interval
            .is_none()
    );
}

#[test]
fn overflowing_finite_scores_fail_instead_of_emitting_nonfinite_json() {
    assert!(
        build_eval_run_report(
            &plan(),
            &[row(1, 1, Some(f64::MAX)), row(2, 1, Some(-f64::MAX))]
        )
        .is_err()
    );
}
