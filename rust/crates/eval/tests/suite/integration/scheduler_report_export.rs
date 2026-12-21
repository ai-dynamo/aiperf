// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Plan-to-report-to-export identity: the scheduler's suite plan, the persisted
//! report and the Harbor export read back through `aiperf-eval-reporting` and
//! `aiperf-eval-export`. These suites span three eval packages, so they live in
//! the `verification` package rather than in `aiperf-eval-scheduler`.

use super::*;

#[test]
fn emulated_single_task_plan_reaches_the_report_caveat() {
    use crate::execution::task::image::{ImageEmulation, PreparedImage, TaskImage};
    let mut config = config(&["org__repo-1"], &["p"], serde_json::json!({}));
    config.run = None;
    config.validate().unwrap();
    let sandbox = config.sandbox.as_ref().unwrap();
    let networks = crate::model::wire::policy::TrialNetworks {
        agent: PhaseNetwork::NoNetwork,
        verifier: PhaseNetwork::NoNetwork,
    };
    let native = task("org__repo-1");
    let mut emulated = task("org__repo-1");
    emulated.image = TaskImage::Prepared(PreparedImage {
        image_id: format!("sha256:{}", "b".repeat(64)),
        entry_sha256: "e".repeat(64),
        uv_is_proven: true,
        emulation: Some(ImageEmulation::Amd64OnArm64),
    });
    let plan = |task| {
        crate::runs::trial::task_plan_dataset(
            &config.dataset,
            task,
            sandbox,
            networks,
            "definition",
            None,
        )
    };
    assert!(plan(&native)["sandbox"].get("emulation").is_none());
    let dataset = plan(&emulated);
    assert_eq!(dataset["sandbox"]["emulation"], "amd64_on_arm64");
    let dir = tempfile::tempdir().unwrap();
    crate::runs::run_plan::write_task_plan(
        dir.path(),
        crate::suite_integration::run_config::EVAL_SCHEMA_ID,
        serde_json::to_value(&config.endpoint_profiles).unwrap(),
        dataset,
        serde_json::to_value(&config.agent).unwrap(),
        None,
        None,
    )
    .unwrap();
    std::fs::write(dir.path().join("results.jsonl"), serde_json::to_string(&serde_json::json!({
        "schema": "aiperf.eval.result/1", "endpoint_profile_id": "p", "task_id": "org__repo-1",
        "repetition_index": 0, "status": "finished", "classification": {"kind":"scored","passed":true,"authority":"aiperf_verified"},
        "reward": 1.0
    })).unwrap() + "\n").unwrap();
    crate::runs::reporting::write_report(dir.path()).unwrap();
    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.path().join("report.json")).unwrap()).unwrap();
    let caveats = report["caveats"].as_array().unwrap();
    assert!(
        caveats.iter().any(|caveat| caveat
            .as_str()
            .unwrap()
            .contains("linux/amd64 image emulated by a linux/arm64 Docker daemon")),
        "{caveats:?}"
    );
}

#[tokio::test]
async fn a_lazy_suite_records_the_observed_image_emulation_in_the_plan_and_report() {
    let fixture = Fixture::new(config(&["a"], &["p"], serde_json::json!({})));
    let mut tasks = fixture.tasks();
    tasks.get_mut("a").unwrap().manifest.dataset_name = "swebench-verified".into();
    let plan = fixture.plan(&tasks);
    // Planning observes nothing yet: the label is bound at suite start.
    assert_eq!(plan.environment.as_ref().unwrap()["a"].emulation, None);
    let run = fixture.run_dir("lazy-emulation");
    let state = FakeContainerState::new(FakeScript::default());
    state.set_image_platform("linux", "arm64");
    let run_services = services(
        &state,
        &sessions(&[("a", GOLD)]),
        EvalRunHooks::default(),
        policy(),
    );
    let outcome = local(run_eval_run(&run, plan, tasks, run_services))
        .await
        .unwrap();
    assert!(outcome.complete, "{:?}", outcome.counts);
    // The lazy run writes no ledger row; the plan's per-task environment
    // disclosure carries the suite-start observation instead — the same field
    // the eager path's ledger row feeds — so the report caveat fires for a
    // lazy amd64-on-arm64 run exactly as for an eager one.
    let plan_json: Value =
        serde_json::from_slice(&std::fs::read(run.join("plan.json")).unwrap()).unwrap();
    assert_eq!(
        plan_json["environment"]["a"]["emulation"], "amd64_on_arm64",
        "{plan_json}"
    );
    let results = std::fs::read_to_string(run.join("results.jsonl")).unwrap();
    assert!(
        results.contains("\"emulation\":\"amd64_on_arm64\""),
        "{results}"
    );
    crate::runs::reporting::write_report(&run).unwrap();
    let report: Value =
        serde_json::from_slice(&std::fs::read(run.join("report.json")).unwrap()).unwrap();
    let caveats = report["caveats"].as_array().unwrap();
    assert!(
        caveats.iter().any(|caveat| caveat
            .as_str()
            .unwrap()
            .contains("linux/amd64 image emulated by a linux/arm64 Docker daemon")),
        "{caveats:?}"
    );
    // The trial's own document carries the provision-time observation.
    let trial: Value = serde_json::from_slice(
        &std::fs::read(run.join("trials/p/a/rep-0/trial-0/trial.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(trial["image_emulation"], "amd64_on_arm64");
    // Resume trusts the recorded label: re-binding unchanged members
    // reproduces the recorded disclosure without re-observing the daemon.
    let resume_services = services(
        &state,
        &sessions(&[("a", GOLD)]),
        EvalRunHooks::default(),
        policy(),
    );
    let resumed = local(resume_eval_run(
        &RunDirLock::acquire(&run).unwrap(),
        fixture.tasks(),
        resume_services,
    ))
    .await
    .unwrap();
    assert!(resumed.complete, "{:?}", resumed.counts);
}

#[tokio::test]
async fn a_lazy_suite_on_a_native_daemon_records_no_emulation_label() {
    let fixture = Fixture::new(config(&["a"], &["p"], serde_json::json!({})));
    let mut tasks = fixture.tasks();
    tasks.get_mut("a").unwrap().manifest.dataset_name = "swebench-verified".into();
    let plan = fixture.plan(&tasks);
    let run = fixture.run_dir("lazy-native");
    let state = FakeContainerState::new(FakeScript::default());
    let services = services(
        &state,
        &sessions(&[("a", GOLD)]),
        EvalRunHooks::default(),
        policy(),
    );
    let outcome = local(run_eval_run(&run, plan, tasks, services))
        .await
        .unwrap();
    assert!(outcome.complete, "{:?}", outcome.counts);
    // An amd64 daemon runs the pinned image natively: the disclosure carries
    // no emulation key on the lazy path either.
    let plan_json: Value =
        serde_json::from_slice(&std::fs::read(run.join("plan.json")).unwrap()).unwrap();
    assert!(
        plan_json["environment"]["a"].get("emulation").is_none(),
        "{plan_json}"
    );
    let trial: Value = serde_json::from_slice(
        &std::fs::read(run.join("trials/p/a/rep-0/trial-0/trial.json")).unwrap(),
    )
    .unwrap();
    assert!(trial.get("image_emulation").is_none(), "{trial}");
}

#[test]
fn qualified_unrecorded_verifier_reaches_raw_plan_and_report_without_changing_agent() {
    verifier_plan_report(None);
}

#[test]
fn compose_cache_observation_reaches_raw_seed_suite_and_report_separately_from_emulation() {
    use crate::execution::contracts::execution::ComposeCacheObservation;
    for observation in [
        ComposeCacheObservation::HostInvalidationObserved,
        ComposeCacheObservation::PhysicalExistenceFallbackUnproven,
    ] {
        verifier_plan_report(Some(observation));
    }
}

fn verifier_plan_report(
    cache: Option<crate::execution::contracts::execution::ComposeCacheObservation>,
) {
    use crate::execution::task::harbor::BoundVerifierEnvironment;
    use crate::execution::task::image::{ImageEmulation, PreparedVerifierImage};
    let mut config = config(&["org__repo-1"], &["p"], serde_json::json!({}));
    config.run = None;
    config.validate().unwrap();
    let mut bound = task("org__repo-1");
    let source_digest = aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(
        b"private checker context",
    );
    let image_id = format!("sha256:{}", "b".repeat(64));
    let mut verifier = BoundVerifierEnvironment::new(
        crate::model::wire::plan::ImageSource::prebuilt(
            "private/checker:PRIVATE_CHECKER_REFERENCE".into(),
        )
        .unwrap(),
        source_digest.clone(),
        None,
        Some("/checker".into()),
        None,
    );
    verifier.image = Some(PreparedVerifierImage {
        source_digest,
        entry_sha256: "e".repeat(64),
        compose_cache_observation: cache,
        uv_is_proven: false,
        image_id: image_id.clone(),
        workdir: "/checker".into(),
        image_selection: Some(
            crate::execution::contracts::execution::DockerImageSelection::new(
                image_id,
                "linux/arm64/v8".into(),
                "/image-native".into(),
                None,
                None,
            )
            .unwrap(),
        ),
        emulation: Some(ImageEmulation::Unrecorded),
    });
    bound.verifier = Some(verifier);
    let dataset = crate::runs::trial::task_plan_dataset(
        &config.dataset,
        &bound,
        config.sandbox.as_ref().unwrap(),
        crate::model::wire::policy::TrialNetworks {
            agent: PhaseNetwork::NoNetwork,
            verifier: PhaseNetwork::NoNetwork,
        },
        "definition",
        None,
    );
    assert!(
        dataset["sandbox"].get("emulation").is_none(),
        "agent/root history is untouched"
    );
    assert_eq!(dataset["sandbox"]["verifier_emulation"], "unrecorded");
    let dir = tempfile::tempdir().unwrap();
    crate::runs::run_plan::write_task_plan(
        dir.path(),
        crate::suite_integration::run_config::EVAL_SCHEMA_ID,
        serde_json::to_value(&config.endpoint_profiles).unwrap(),
        dataset,
        serde_json::to_value(&config.agent).unwrap(),
        None,
        None,
    )
    .unwrap();
    let raw_plan: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.path().join("plan.json")).unwrap()).unwrap();
    assert_eq!(
        raw_plan["dataset"]["sandbox"]["verifier_emulation"],
        "unrecorded"
    );
    std::fs::write(dir.path().join("results.jsonl"), serde_json::to_string(&serde_json::json!({
        "schema":"aiperf.eval.result/1", "endpoint_profile_id":"p", "task_id":"org__repo-1",
        "repetition_index":0, "status":"finished", "classification":{"kind":"scored","passed":true,"authority":"aiperf_verified"}, "reward":1.0,
    })).unwrap() + "\n").unwrap();
    crate::runs::reporting::write_report(dir.path()).unwrap();
    let raw_report = std::fs::read(dir.path().join("report.json")).unwrap();
    let report: serde_json::Value = serde_json::from_slice(&raw_report).unwrap();
    assert!(report["caveats"].as_array().unwrap().iter().any(|caveat| {
        caveat
            .as_str()
            .unwrap()
            .contains("verifier(s): selected image platform and emulation are UNRECORDED")
    }));
    assert!(!String::from_utf8_lossy(&raw_report).contains("PRIVATE_CHECKER_REFERENCE"));
    let disclosure =
        plan::EnvironmentDisclosure::from_task(&bound, config.sandbox.as_ref().unwrap()).unwrap();
    assert_eq!(disclosure.verifier_compose_cache_observation, cache);
    assert_eq!(disclosure.emulation, None);
    assert_eq!(
        disclosure.verifier_emulation,
        Some(ImageEmulation::Unrecorded)
    );
    let compared = crate::runs::reporting::compare_runs(&crate::runs::reporting::CompareArgs {
        dir_a: dir.path().to_owned(),
        dir_b: Some(dir.path().to_owned()),
        profile_a: None,
        profile_b: None,
        tolerance: None,
        allow_diff: Vec::new(),
    })
    .unwrap();
    for arm in ["A", "B"] {
        let expected = cache.map_or(
            "verifier Compose cache: observation not recorded",
            |cache| cache.disclosure(),
        );
        assert!(
            compared
                .caveats
                .iter()
                .any(|caveat| caveat.starts_with(&format!("arm {arm}:"))
                    && caveat.contains(expected))
        );
    }
    assert!(
        !serde_json::to_string(&compared)
            .unwrap()
            .contains("PRIVATE_CHECKER_REFERENCE")
    );
    if let Some(cache) = cache {
        assert_eq!(
            raw_plan["dataset"]["sandbox"]["verifier_compose_cache_observation"],
            serde_json::to_value(cache).unwrap()
        );
        assert!(report["caveats"].as_array().unwrap().iter().any(|value| {
            value
                .as_str()
                .is_some_and(|value| value.contains(cache.disclosure()))
        }));
    } else {
        assert!(
            raw_plan["dataset"]["sandbox"]
                .get("verifier_compose_cache_observation")
                .is_none()
        );
        assert!(report["caveats"].as_array().unwrap().iter().any(|value| {
            value
                .as_str()
                .is_some_and(|value| value.contains("cache: observation not recorded"))
        }));
    }
}

#[test]
fn harbor_visibility_single_task_plan_reaches_report_and_export() {
    use crate::suite_integration::run_config::DatasetVisibility;
    let task = task("org__repo-1");
    for visibility in [DatasetVisibility::Private, DatasetVisibility::Public] {
        let mut config = config(&["org__repo-1"], &["p"], serde_json::json!({}));
        config.run = None;
        let crate::suite_integration::run_config::DatasetConfig::Harbor {
            visibility: marking,
            ..
        } = &mut config.dataset
        else {
            unreachable!()
        };
        *marking = visibility;
        config.validate().unwrap();
        let sandbox = config.sandbox.as_ref().unwrap();
        let dataset = crate::runs::trial::task_plan_dataset(
            &config.dataset,
            &task,
            sandbox,
            crate::model::wire::policy::TrialNetworks {
                agent: PhaseNetwork::NoNetwork,
                verifier: PhaseNetwork::NoNetwork,
            },
            "definition",
            None,
        );
        assert_eq!(
            dataset.get("visibility"),
            (visibility == DatasetVisibility::Public).then_some(&serde_json::json!("public"))
        );
        let dir = tempfile::tempdir().unwrap();
        crate::runs::run_plan::write_task_plan(
            dir.path(),
            crate::suite_integration::run_config::EVAL_SCHEMA_ID,
            serde_json::to_value(&config.endpoint_profiles).unwrap(),
            dataset,
            serde_json::to_value(&config.agent).unwrap(),
            None,
            None,
        )
        .unwrap();
        std::fs::write(dir.path().join("results.jsonl"), serde_json::to_string(&serde_json::json!({
            "schema": "aiperf.eval.result/1", "endpoint_profile_id": "p", "task_id": "org__repo-1",
            "repetition_index": 0, "status": "finished", "classification": {"kind":"scored","passed":true,"authority":"aiperf_verified"},
            "reward": 1.0
        })).unwrap() + "\n").unwrap();
        crate::runs::reporting::write_report(dir.path()).unwrap();
        let report = std::fs::read_to_string(dir.path().join("report.json")).unwrap();
        assert_eq!(
            report.contains("org__repo-1"),
            visibility == DatasetVisibility::Public
        );
        let exported = crate::runs::export::harbor::export_harbor(dir.path(), None);
        if visibility == DatasetVisibility::Public {
            assert_eq!(exported.unwrap().trials, 1);
        } else {
            assert!(matches!(
                exported,
                Err(crate::runs::export::harbor::HarborExportError::PrivateIdentity(1))
            ));
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn old_environment_absence_preserves_digest_and_resumes_without_inference() {
    let fixture = Fixture::new(config(&["alpha"], &["a"], serde_json::json!({})));
    let tasks = fixture.tasks();
    let mut plan = fixture.plan(&tasks);
    let score = plan.comparability_key.clone();
    let timing = plan.timing_comparability_key.clone();
    let labelled_digest = plan.digest().unwrap();
    assert!(plan.environment.is_some());
    plan.environment = None;
    let old_digest = plan.digest().unwrap();
    assert_ne!(labelled_digest, old_digest, "disclosure is plan-bound");
    let bytes = serde_json::to_vec(&plan).unwrap();
    assert!(
        !serde_json::from_slice::<Value>(&bytes)
            .unwrap()
            .as_object()
            .unwrap()
            .contains_key("environment")
    );
    let decoded: EvalRunPlanDocument = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(decoded.digest().unwrap(), old_digest);
    assert_eq!(decoded.comparability_key, score);
    assert_eq!(decoded.timing_comparability_key, timing);
    assert_eq!(
        super::plan::comparability_key(
            &plan.config,
            &plan.lock_sha256,
            &plan.selection_sha256,
            &plan.agent_definition_digest,
            plan.image_ledger_sha256.as_deref(),
            &plan.aiperf
        )
        .unwrap(),
        score
    );
    let sessions = sessions(&[("alpha", GOLD)]);
    let run_dir = fixture.run_dir("old-run");
    let state = FakeContainerState::new(FakeScript::default());
    let first = local(run_eval_run(
        &run_dir,
        decoded,
        tasks,
        services(&state, &sessions, EvalRunHooks::default(), policy()),
    ))
    .await
    .unwrap();
    assert!(first.environment.is_none());
    let plan_before = std::fs::read(run_dir.join("plan.json")).unwrap();
    let state = FakeContainerState::new(FakeScript::default());
    let resumed = local(resume_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        services(&state, &sessions, EvalRunHooks::default(), policy()),
    ))
    .await
    .unwrap();
    assert!(resumed.environment.is_none());
    assert_eq!(resumed.results_sha256, first.results_sha256);
    let state = FakeContainerState::new(FakeScript::default());
    let regraded = local(regrade_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        services(&state, &sessions, EvalRunHooks::default(), policy()),
    ))
    .await
    .unwrap();
    assert!(regraded.environment.is_none());
    assert_eq!(regraded.results_sha256, first.results_sha256);
    assert_eq!(
        std::fs::read(run_dir.join("plan.json")).unwrap(),
        plan_before
    );
    assert!(
        results(&run_dir)
            .iter()
            .all(|row| row.get("environment").is_none())
    );
    let report = crate::runs::reporting::write_report(&run_dir).unwrap();
    assert!(
        report
            .report
            .caveats
            .iter()
            .any(|caveat| caveat.contains("unenforced requests unrecorded"))
    );
}
