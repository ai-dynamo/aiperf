// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original eligibility producer to Suite handoff over acquired same-name cohorts.

use super::*;

async fn produced_inputs(
    fixture: &PublicationFixture,
    run_dir: &Path,
    names: &[&str],
    ordinals: &[u32],
    output_name: &str,
) -> (
    EvalRunPlanDocument,
    BTreeMap<String, BoundHarborTask>,
    EvalRunArtifacts,
) {
    let names = names
        .iter()
        .map(|name| (*name).to_owned())
        .collect::<Vec<_>>();
    let selection = fixture
        .lock
        .select_ordinals(&names, ordinals, None)
        .unwrap();
    let ordered = ordinals
        .iter()
        .map(|ordinal| {
            BoundHarborTask::bind(
                &fixture.imported[*ordinal as usize],
                &fixture.lock,
                &selection,
                *ordinal,
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let authored_names = names.iter().map(String::as_str).collect::<Vec<_>>();
    let mut authored = config(&authored_names, &["p"], serde_json::json!({}));
    let crate::suite_integration::run_config::DatasetConfig::Harbor {
        lock,
        selected_ordinals,
        ..
    } = &mut authored.dataset
    else {
        panic!("Harbor fixture")
    };
    *lock = PathBuf::from("dataset.lock.json");
    *selected_ordinals = Some(ordinals.to_vec());
    let config_yaml = serde_yaml::to_string(&authored).unwrap().into_bytes();
    let mut resolved = authored;
    let crate::suite_integration::run_config::DatasetConfig::Harbor { lock, .. } =
        &mut resolved.dataset
    else {
        panic!("Harbor fixture")
    };
    *lock = std::path::absolute(run_dir.join("dataset.lock.json")).unwrap();
    let references = ordered.iter().collect::<Vec<_>>();
    let key = EligibilityKey::for_tasks(
        resolved.sandbox.as_ref().unwrap(),
        resolved.agent.limits.wall_time_seconds,
        None,
        &references,
    )
    .unwrap();
    let state = FakeContainerState::new(FakeScript::default());
    let provider = crate::runs::trial::LocalProvider::Fake(state.clone());
    let document = local(crate::runs::trial::eligibility::eligibility_command(
        resolved.sandbox.as_ref().unwrap(),
        key,
        &ordered,
        &fixture.root.path().join(output_name),
        &provider,
        None,
    ))
    .await
    .unwrap();
    assert!(document.complete);
    assert!(document.pending.is_empty());
    assert_eq!(document.counts.eligible, ordinals.len());
    assert!(document.tasks.iter().all(|row| {
        row.solve.is_some()
            && matches!(&row.verdict, EligibilityVerdict::Eligible { reward } if *reward == 1.0)
    }));
    assert_eq!(state.live_containers(), 0);
    let plan = plan_document(resolved, &references).unwrap();
    let artifacts = EvalRunArtifacts {
        config_yaml,
        dataset_lock_json: fixture.lock.to_json_bytes().unwrap(),
        request_source_json: None,
        preflight: None,
        eligibility: Some(document),
    };
    (plan, index_fixture_tasks(ordered), artifacts)
}

#[tokio::test(flavor = "current_thread")]
async fn actual_eligibility_producer_handoff_preserves_whole_cohort_ids_and_order() {
    for (members, names, ordinals, expected) in [
        (
            vec![("a", "shared"), ("b", "shared")],
            vec!["shared"],
            vec![0, 1],
            vec!["shared.00000000", "shared.00000001"],
        ),
        (
            vec![
                ("a", "dup"),
                ("skip", "omitted"),
                ("b", "dup"),
                ("c", "alpha"),
            ],
            vec!["dup", "alpha"],
            vec![0, 2, 3],
            vec!["dup.00000000", "dup.00000002", "alpha.00000003"],
        ),
        (
            vec![("a", "zeta"), ("b", "alpha")],
            vec!["zeta", "alpha"],
            vec![0, 1],
            vec!["zeta", "alpha"],
        ),
    ] {
        let fixture = PublicationFixture::with_members(&members, true);
        let run_dir = fixture.root.path().join("handoff");
        let (plan, tasks, artifacts) =
            produced_inputs(&fixture, &run_dir, &names, &ordinals, "oracle.json").await;
        let document = artifacts.eligibility.as_ref().unwrap().clone();
        assert_eq!(
            document
                .tasks
                .iter()
                .map(|row| row.task.as_str())
                .collect::<Vec<_>>(),
            expected
        );
        assert_eq!(
            document
                .tasks
                .iter()
                .map(|row| row.ordinal)
                .collect::<Vec<_>>(),
            ordinals
        );
        let identities = plan.tasks.clone();
        let state = FakeContainerState::new(FakeScript::default());
        let commands = names.iter().map(|name| (*name, GOLD)).collect::<Vec<_>>();
        let scripts = sessions(&commands);
        let outcome = local(run_eval_run_with_artifacts(
            &run_dir,
            plan,
            tasks,
            services(&state, &scripts, EvalRunHooks::default(), policy()),
            artifacts,
        ))
        .await
        .unwrap();
        assert!(outcome.complete);
        assert_eq!(outcome.counts.repetitions as usize, ordinals.len());
        let stored: EligibilityDocument =
            serde_json::from_slice(&std::fs::read(run_dir.join("eligibility.json")).unwrap())
                .unwrap();
        assert_eq!(stored, document);
        assert_eq!(read_plan(&run_dir).unwrap().tasks, identities);
        assert_eq!(state.live_containers(), 0);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn actual_producer_handoff_rejects_foreign_ids_ordinals_and_row_order_before_effects() {
    let fixture = PublicationFixture::with_members(
        &[
            ("a", "dup"),
            ("skip", "omitted"),
            ("b", "dup"),
            ("c", "alpha"),
        ],
        true,
    );
    for variant in ["raw_unique", "foreign", "ordinal", "order"] {
        let run_dir = fixture.root.path().join("absent-parent").join(variant);
        let (plan, tasks, mut artifacts) = produced_inputs(
            &fixture,
            &run_dir,
            &["dup", "alpha"],
            &[0, 2, 3],
            &format!("oracle-{variant}.json"),
        )
        .await;
        let document = artifacts.eligibility.as_mut().unwrap();
        match variant {
            "raw_unique" => document.tasks[2].task = "alpha".into(),
            "foreign" => document.tasks[0].task = "foreign.00000000".into(),
            "ordinal" => document.tasks[1].ordinal = 1,
            "order" => document.tasks.swap(0, 1),
            _ => unreachable!(),
        }
        let state = FakeContainerState::new(FakeScript::default());
        let scripts = sessions(&[("dup", GOLD), ("alpha", GOLD)]);
        let result = local(run_eval_run_with_artifacts(
            &run_dir,
            plan,
            tasks,
            services(&state, &scripts, EvalRunHooks::default(), policy()),
            artifacts,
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
        assert!(state.log().is_empty(), "{variant} dispatched Suite effects");
    }
}
