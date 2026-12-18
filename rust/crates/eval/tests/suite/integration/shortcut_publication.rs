// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed shortcut publication over acquired strict locks and the real report reader.

use super::*;

#[tokio::test]
async fn shortcut_publication_retains_all_tasks_and_eligibility_denominator() {
    let fixture = PublicationFixture::new();
    let run_dir = fixture.root.path().join("published");
    let (plan, tasks, mut artifacts) = fixture.inputs(&run_dir);
    artifacts.dataset_lock_json.extend_from_slice(b"\n \t\n");
    let opaque = b"\xffopaque application source\n".to_vec();
    artifacts.request_source_json = Some(opaque.clone());
    let yaml = artifacts.config_yaml.clone();
    let lock_bytes = artifacts.dataset_lock_json.clone();
    let eligibility = artifacts.eligibility.clone().unwrap();
    let state = FakeContainerState::new(FakeScript::default());
    let observed = services(
        &state,
        &sessions(&[("a", GOLD), ("b", GOLD)]),
        EvalRunHooks::default(),
        policy(),
    );
    local(run_eval_run_with_artifacts(
        &run_dir,
        plan.clone(),
        tasks,
        observed,
        artifacts,
    ))
    .await
    .unwrap();
    assert_eq!(std::fs::read(run_dir.join("eval.yaml")).unwrap(), yaml);
    let persisted_lock = std::fs::read(run_dir.join("dataset.lock.json")).unwrap();
    assert_eq!(persisted_lock, lock_bytes);
    assert_eq!(
        std::fs::read(run_dir.join("request-source.json")).unwrap(),
        opaque
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            std::fs::metadata(run_dir.join("request-source.json"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
    }
    let reopened = HarborDatasetLockV1::from_json_bytes(&persisted_lock).unwrap();
    assert_eq!(reopened.digest_sha256(), plan.lock_sha256);
    assert_eq!(reopened.members().len(), 2);
    let persisted: EligibilityDocument =
        serde_json::from_slice(&std::fs::read(run_dir.join("eligibility.json")).unwrap()).unwrap();
    assert_eq!(persisted, eligibility);
    assert_eq!(
        read_plan(&run_dir).unwrap().digest().unwrap(),
        plan.digest().unwrap()
    );
    let data = crate::runs::reporting::reader::read_run_dir(&run_dir).unwrap();
    let rows = &data.profiles["p"].tasks;
    assert_eq!(
        rows.iter()
            .map(|row| row.raw_id.as_str())
            .collect::<Vec<_>>(),
        ["a", "b"]
    );
    assert_eq!(rows[0].eligible, Some(true));
    assert_eq!(rows[1].eligible, Some(false));
    assert_eq!(rows[1].ineligible_reason.as_deref(), Some("no_solution"));
    for row in rows {
        assert_eq!(row.repetitions.len(), 1);
        assert_eq!(row.repetitions[0].reward, Some(1.0));
        assert!(
            row.repetitions[0].recorded,
            "even the ineligible task must execute"
        );
    }
    crate::runs::reporting::write_report(&run_dir).unwrap();
    let report: Value =
        serde_json::from_slice(&std::fs::read(run_dir.join("report.json")).unwrap()).unwrap();
    assert_eq!(report["profiles"]["p"]["eligible"], 1);
    assert_eq!(report["profiles"]["p"]["passed"], 1);
    assert_eq!(
        report["profiles"]["p"]["tasks"].as_array().unwrap().len(),
        2
    );
    assert_eq!(
        report["profiles"]["p"]["eligibility_source"],
        "eligibility.json"
    );
    assert_eq!(
        report["profiles"]["p"]["ineligible_tasks"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        report["profiles"]["p"]["ineligible_tasks"][0]["reason"],
        "no_solution"
    );
}

#[tokio::test]
async fn shortcut_publication_rejects_invalid_eligibility_before_effects() {
    let fixture = PublicationFixture::new();
    for variant in ["key", "digest", "incomplete", "pending", "selection"] {
        let run_dir = fixture.root.path().join("absent-parent").join(variant);
        let (plan, tasks, mut artifacts) = fixture.inputs(&run_dir);
        let document = artifacts.eligibility.as_mut().unwrap();
        match variant {
            "key" => {
                document.key.lock_sha256 = "f".repeat(64);
                document.key_sha256 = document.key.digest().unwrap();
            }
            "digest" => document.key_sha256 = "f".repeat(64),
            "incomplete" => document.complete = false,
            "pending" => document.pending.push("b".to_owned()),
            "selection" => {
                document.tasks.pop();
            }
            _ => unreachable!(),
        }
        let state = FakeContainerState::new(FakeScript::default());
        let observed = services(
            &state,
            &sessions(&[("a", GOLD), ("b", GOLD)]),
            EvalRunHooks::default(),
            policy(),
        );
        let result = local(run_eval_run_with_artifacts(
            &run_dir, plan, tasks, observed, artifacts,
        ))
        .await;
        assert!(
            matches!(result, Err(EvalRunError::Plan(_))),
            "{variant}: {result:?}"
        );
        assert!(
            !run_dir.parent().unwrap().exists(),
            "{variant} created an ancestor"
        );
        assert!(state.log().is_empty(), "{variant} reached the provider");
    }
}

#[cfg(unix)]
#[tokio::test]
async fn shortcut_publication_refuses_symlink_ancestor_before_effects() {
    let fixture = PublicationFixture::new();
    let target = fixture.root.path().join("target");
    std::fs::create_dir(&target).unwrap();
    let alias = fixture.root.path().join("alias");
    std::os::unix::fs::symlink(&target, &alias).unwrap();
    let run_dir = alias.join("nested").join("job");
    let (plan, tasks, artifacts) = fixture.inputs(&run_dir);
    let state = FakeContainerState::new(FakeScript::default());
    let observed = services(
        &state,
        &sessions(&[("a", GOLD), ("b", GOLD)]),
        EvalRunHooks::default(),
        policy(),
    );
    let result = local(run_eval_run_with_artifacts(
        &run_dir, plan, tasks, observed, artifacts,
    ))
    .await;
    assert!(matches!(result, Err(EvalRunError::Plan(ref reason)) if reason.contains("symlinks")));
    assert_eq!(std::fs::read_dir(&target).unwrap().count(), 0);
    assert!(state.log().is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn exact_partial_duplicate_selection_is_preserved_in_shortcut_artifacts() {
    let fixture = PublicationFixture::with_labels(["shared", "shared"]);
    let run_dir = fixture.root.path().join("partial");
    let selection = fixture
        .lock
        .select_ordinals(&["shared".into()], &[1], None)
        .unwrap();
    let task = BoundHarborTask::bind(&fixture.imported[1], &fixture.lock, &selection, 1).unwrap();
    let mut authored = config(&["shared"], &["p"], serde_json::json!({}));
    let crate::suite_integration::run_config::DatasetConfig::Harbor {
        lock,
        selected_ordinals,
        ..
    } = &mut authored.dataset
    else {
        panic!("Harbor fixture")
    };
    *lock = PathBuf::from("dataset.lock.json");
    *selected_ordinals = Some(vec![1]);
    let config_yaml = serde_yaml::to_string(&authored).unwrap().into_bytes();
    let mut resolved = authored;
    let crate::suite_integration::run_config::DatasetConfig::Harbor { lock, .. } =
        &mut resolved.dataset
    else {
        panic!("Harbor fixture")
    };
    *lock = std::path::absolute(run_dir.join("dataset.lock.json")).unwrap();
    let plan = plan_document(resolved, &[&task]).unwrap();
    let artifacts = EvalRunArtifacts {
        request_source_json: None,
        config_yaml,
        dataset_lock_json: fixture.lock.to_json_bytes().unwrap(),
        preflight: None,
        eligibility: None,
    };
    let state = FakeContainerState::new(FakeScript::default());
    let sessions = sessions(&[("shared", GOLD)]);
    let outcome = local(run_eval_run_with_artifacts(
        &run_dir,
        plan,
        index_fixture_tasks(vec![task]),
        services(&state, &sessions, EvalRunHooks::default(), policy()),
        artifacts,
    ))
    .await
    .unwrap();
    assert!(outcome.complete);
    assert!(!run_dir.join("request-source.json").exists());
    assert_eq!(outcome.counts.repetitions, 1);
    let stored: EvalRunConfig =
        serde_yaml::from_slice(&std::fs::read(run_dir.join("eval.yaml")).unwrap()).unwrap();
    assert!(
        matches!(stored.dataset, crate::suite_integration::run_config::DatasetConfig::Harbor { selected_ordinals: Some(ordinals), .. } if ordinals == [1])
    );
    let plan = super::read_plan(&run_dir).unwrap();
    assert_eq!(plan.tasks.len(), 1);
    assert_eq!(plan.tasks[0].ordinal, 1);
    assert_eq!(plan.selection_sha256, selection.digest_sha256());
}

#[tokio::test]
async fn request_source_omission_and_present_empty_are_preserved_before_execution() {
    let fixture = PublicationFixture::new();
    for (name, payload) in [("absent", None), ("empty", Some(Vec::new()))] {
        let run_dir = fixture.root.path().join(name);
        let (plan, tasks, mut artifacts) = fixture.inputs(&run_dir);
        artifacts.request_source_json = payload.clone();
        let state = FakeContainerState::new(FakeScript::default());
        let observed = services(
            &state,
            &sessions(&[("a", GOLD), ("b", GOLD)]),
            EvalRunHooks {
                crash_after_record: Some(0),
                ..Default::default()
            },
            policy(),
        );
        let result = local(run_eval_run_with_artifacts(
            &run_dir, plan, tasks, observed, artifacts,
        ))
        .await;
        assert!(matches!(result, Err(EvalRunError::InjectedCrash)));
        let source = run_dir.join("request-source.json");
        match payload {
            Some(expected) => assert_eq!(std::fs::read(source).unwrap(), expected),
            None => assert!(!source.exists()),
        }
        assert!(state.log().is_empty());
    }
}
