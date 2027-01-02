// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Source-bound authored-program artifact and producer controls.

use super::*;
use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use ledger::{PROGRAM_IMAGE_LEDGER_SCHEMA, VerifierImageLedgerEntry};

pub(super) fn bindings(verifiers: &[Option<(&str, &str)>]) -> Vec<BoundHarborTask> {
    let root = tempfile::tempdir().unwrap();
    std::fs::create_dir(root.path().join("environment")).unwrap();
    std::fs::create_dir(root.path().join("tests")).unwrap();
    std::fs::write(root.path().join("instruction.md"), "Root instruction").unwrap();
    std::fs::write(root.path().join("tests/test.sh"), "exit 0\n").unwrap();
    let mut config = "schema_version = '1.0'\nmulti_step_reward_strategy = 'mean'\n[environment]\ndocker_image = 'agent:shared'\nworkdir = '/work'\n".to_owned();
    for (ordinal, verifier) in verifiers.iter().enumerate() {
        let step = root.path().join(format!("steps/step-{ordinal}"));
        std::fs::create_dir_all(&step).unwrap();
        std::fs::write(
            step.join("instruction.md"),
            format!("Instruction {ordinal}"),
        )
        .unwrap();
        config.push_str(&format!("[[steps]]\nname = 'step-{ordinal}'\n"));
        if let Some((image, workdir)) = verifier {
            if !image.starts_with("empty:")
                && verifiers
                    .windows(2)
                    .any(|pair| pair[0].map(|value| value.0) != pair[1].map(|value| value.0))
            {
                std::fs::create_dir(step.join("tests")).unwrap();
                std::fs::write(
                    step.join("tests/source-marker"),
                    format!("private-source-{ordinal}"),
                )
                .unwrap();
            }
            config.push_str(&format!("[steps.verifier]\nenvironment_mode = 'separate'\n[steps.verifier.environment]\ndocker_image = '{image}'\n"));
            if !workdir.is_empty() {
                config.push_str(&format!("workdir = '{workdir}'\n"));
            }
        } else {
            config.push_str("[steps.verifier]\nenvironment_mode = 'shared'\n");
        }
    }
    std::fs::write(root.path().join("task.toml"), config).unwrap();
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(root.path().to_string_lossy()).unwrap())
        .unwrap();
    let identity = crate::execution::task::source_identity::TaskSourceIdentity::from_package(
        &imported, "program",
    );
    crate::execution::task::harbor::OriginalHarborTask::materialize(imported)
        .unwrap()
        .bind_step(identity, 0, None)
        .unwrap()
        .into_program_bindings()
        .unwrap()
}

fn row(task: &BoundHarborTask) -> ImageLedgerEntry {
    ImageLedgerEntry {
        schema: PROGRAM_IMAGE_LEDGER_SCHEMA.into(),
        task: task.manifest.name.clone(),
        ordinal: task.manifest.ordinal,
        lock_sha256: task.manifest.lock_sha256.clone(),
        normalized_package_digest: task.manifest.normalized_package_digest.as_str().into(),
        built_image_id: format!("sha256:{}", "a".repeat(64)),
        image_id: format!("sha256:{}", "a".repeat(64)),
        os: "linux".into(),
        architecture: "amd64".into(),
        uv: UvRecord {
            version: None,
            path: None,
            is_proven: true,
        },
        built_size_bytes: 1024,
        size_bytes: 1024,
        emulation: None,
        verifier: task
            .verifier
            .as_ref()
            .map(|binding| VerifierImageLedgerEntry {
                source_digest: binding.source_digest.clone(),
                built_image_id: format!("sha256:{}", "b".repeat(64)),
                image_id: format!("sha256:{}", "b".repeat(64)),
                image_selection: None,
                compose_cache_observation: None,
                workdir: binding
                    .workdir
                    .clone()
                    .unwrap_or_else(|| "/image-default".into()),
                os: "linux".into(),
                architecture: "amd64".into(),
                uv: UvRecord {
                    version: None,
                    path: None,
                    is_proven: true,
                },
                built_size_bytes: 512,
                size_bytes: 512,
                emulation: None,
            }),
        authored_step_ordinal: Some(task.original_step().ordinal()),
        agent_workdir: Some("/work".into()),
    }
}

fn ledger(rows: &[ImageLedgerEntry]) -> (tempfile::TempDir, ImageLedger) {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("images.jsonl");
    let mut writer = ImageLedgerWriter::open(&path).unwrap();
    for row in rows {
        writer.append(row.clone()).unwrap();
    }
    drop(writer);
    (root, ImageLedger::read(&path, false).unwrap())
}

#[test]
fn explicit_rows_roundtrip_distinct_sources_and_bind_each_own_digest() {
    let mut tasks = bindings(&[
        Some(("first:checker", "/first")),
        Some(("second:checker", "/second")),
    ]);
    let rows: Vec<_> = tasks.iter().map(row).collect();
    assert_ne!(
        rows[0].verifier.as_ref().unwrap().source_digest,
        rows[1].verifier.as_ref().unwrap().source_digest
    );
    let (_root, prepared) = ledger(&rows);
    attach_prepared_images(tasks.iter_mut(), &prepared).unwrap();
    for (task, row) in tasks.iter().zip(&rows) {
        let TaskImage::Prepared(agent) = &task.image else {
            panic!("prepared Agent")
        };
        let verifier = task.verifier.as_ref().unwrap().image.as_ref().unwrap();
        assert_eq!(agent.image_id, rows[0].image_id);
        assert_eq!(agent.entry_sha256, ledger::entry_digest(row).unwrap());
        assert_eq!(verifier.entry_sha256, agent.entry_sha256);
        assert_eq!(
            verifier.source_digest,
            row.verifier.as_ref().unwrap().source_digest
        );
        assert_eq!(verifier.workdir, row.verifier.as_ref().unwrap().workdir);
    }
    assert_ne!(
        ledger::entry_digest(&rows[0]).unwrap(),
        ledger::entry_digest(&rows[1]).unwrap()
    );
}

#[test]
fn missing_foreign_reordered_duplicate_bindings_and_inconsistent_agents_refuse_atomically() {
    let mut tasks = bindings(&[None, Some(("second:checker", "/second"))]);
    let rows: Vec<_> = tasks.iter().map(row).collect();
    assert_eq!(task_image_tag(&tasks[0]), task_image_tag(&tasks[1]));
    let mut foreign = rows.clone();
    foreign[1].authored_step_ordinal = Some(2);
    let mut changed_agent = rows.clone();
    changed_agent[1].image_id = format!("sha256:{}", "c".repeat(64));
    changed_agent[1].built_image_id = changed_agent[1].image_id.clone();
    let mut foreign_source = rows.clone();
    foreign_source[1].verifier.as_mut().unwrap().source_digest =
        ArtifactDigest::from_bytes(b"foreign");
    let mut old = rows[0].clone();
    old.schema = IMAGE_LEDGER_SCHEMA.into();
    old.authored_step_ordinal = None;
    old.agent_workdir = None;
    for invalid in [
        vec![rows[0].clone()],
        foreign,
        changed_agent,
        foreign_source,
        vec![old, rows[0].clone()],
    ] {
        let (_root, prepared) = ledger(&invalid);
        assert!(attach_prepared_images(tasks.iter_mut(), &prepared).is_err());
        assert!(
            tasks
                .iter()
                .all(|task| matches!(task.image, TaskImage::Build))
        );
    }
    let (_root, complete) = ledger(&rows);
    let mut changed_source = tasks.clone();
    changed_source[1].verifier.as_mut().unwrap().source =
        crate::model::wire::plan::ImageSource::prebuilt("foreign:selector".into())
            .unwrap()
            .with_bundled_tests();
    assert!(attach_prepared_images(changed_source.iter_mut(), &complete).is_err());
    tasks.swap(0, 1);
    assert!(attach_prepared_images(tasks.iter_mut(), &complete).is_err());
    let mut duplicate = [tasks[1].clone(), tasks[1].clone()];
    assert!(attach_prepared_images(duplicate.iter_mut(), &complete).is_err());
}

#[test]
fn package_wide_effective_rows_remain_sufficient_only_for_equivalent_steps() {
    for spec in [
        vec![None, None],
        vec![Some(("same:checker", "/same")); 2],
        vec![Some(("same:checker", "")); 2],
    ] {
        let mut tasks = bindings(&spec);
        let mut old = row(&tasks[0]);
        old.schema = IMAGE_LEDGER_SCHEMA.into();
        old.authored_step_ordinal = None;
        old.agent_workdir = None;
        let bytes = serde_json::to_vec(&old).unwrap();
        assert!(!String::from_utf8_lossy(&bytes).contains("authored_step_ordinal"));
        let old_digest = ledger::entry_digest(&old).unwrap();
        let (_root, prepared) = ledger(&[old.clone()]);
        // The omitted-workdir fixture retains a genuine image-default directory.
        attach_prepared_images(tasks.iter_mut(), &prepared).unwrap();
        assert!(tasks.iter().all(|task| matches!(&task.image, TaskImage::Prepared(image) if image.entry_sha256 == old_digest)));
        let mut explicit_zero = old.clone();
        explicit_zero.schema = PROGRAM_IMAGE_LEDGER_SCHEMA.into();
        explicit_zero.authored_step_ordinal = Some(0);
        assert_ne!(ledger::entry_digest(&explicit_zero).unwrap(), old_digest);
        let mut mismatch = old.clone();
        if let Some(verifier) = &mut mismatch.verifier {
            verifier.source_digest = ArtifactDigest::from_bytes(b"last foreign");
        } else {
            mismatch = row(&bindings(&[Some(("foreign:checker", "/foreign")), None])[0]);
            mismatch.schema = IMAGE_LEDGER_SCHEMA.into();
            mismatch.authored_step_ordinal = None;
            mismatch.lock_sha256 = old.lock_sha256.clone();
            mismatch.normalized_package_digest = old.normalized_package_digest.clone();
        }
        let (_root, last) = ledger(&[old, mismatch]);
        assert!(
            !last.matches_program(&tasks[0]),
            "only the effective last package row is authority"
        );
    }
}

#[test]
fn package_wide_empty_context_is_not_authority_for_different_image_only_selectors() {
    let mut tasks = bindings(&[
        Some(("empty:first", "/same")),
        Some(("empty:second", "/same")),
    ]);
    assert_eq!(
        tasks[0].verifier.as_ref().unwrap().source_digest,
        tasks[1].verifier.as_ref().unwrap().source_digest
    );
    let mut old = row(&tasks[0]);
    old.schema = IMAGE_LEDGER_SCHEMA.into();
    old.authored_step_ordinal = None;
    old.agent_workdir = None;
    let (_root, prepared) = ledger(&[old]);
    assert!(attach_prepared_images(tasks.iter_mut(), &prepared).is_err());
    assert!(
        tasks
            .iter()
            .all(|task| matches!(task.image, TaskImage::Build))
    );
}

#[tokio::test(flavor = "current_thread")]
async fn package_row_reuse_then_verifier_reprepare_keeps_explicit_coverage() {
    // EnvironmentReaper spawns local tasks; give the fixture body a LocalSet.
    tokio::task::LocalSet::new()
        .run_until(package_row_reuse_then_verifier_reprepare_keeps_explicit_coverage_inner())
        .await
}

async fn package_row_reuse_then_verifier_reprepare_keeps_explicit_coverage_inner() {
    use crate::runs::trial::{
        LocalProvider,
        fake::{FakeContainerState, FakeScript},
    };
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    struct RemoveAfterFirstReuse {
        state: Arc<FakeContainerState>,
        image: String,
        removed: AtomicBool,
    }
    impl pool::ImagesProgress for RemoveAfterFirstReuse {
        fn update(&self, event: &pool::ImagesProgressEvent) {
            if event.reused == 1 && !self.removed.swap(true, Ordering::SeqCst) {
                self.state.remove_image(&self.image);
            }
        }
    }

    let mut tasks = bindings(&[Some(("checker:source", "/checker")); 2]);
    let mut package_row = row(&tasks[0]);
    package_row.schema = IMAGE_LEDGER_SCHEMA.into();
    package_row.authored_step_ordinal = None;
    package_row.agent_workdir = None;
    let state = FakeContainerState::new(FakeScript::default());
    state.seed_resident_image(&package_row.image_id, 1024);
    let old_verifier = package_row.verifier.as_ref().unwrap().image_id.clone();
    state.seed_resident_image(&old_verifier, 512);
    state.seed_resident_image("checker:source", 512);
    let (root, _) = ledger(&[package_row]);
    let path = root.path().join("images.jsonl");
    let observer = Arc::new(RemoveAfterFirstReuse {
        state: state.clone(),
        image: old_verifier,
        removed: AtomicBool::new(false),
    });
    let outcomes = images_command(
        &tasks,
        ImagesOptions {
            min_free_bytes: 0,
            concurrency: 1,
            estimated_image_bytes: 1,
            wrapper_bytes: 0,
            scratch_bytes: Some(0),
            progress: Some(observer.clone()),
            ..ImagesOptions::default()
        },
        &path,
        &LocalProvider::Fake(state.clone()),
    )
    .await
    .unwrap();
    assert!(observer.removed.load(Ordering::SeqCst));
    assert!(matches!(outcomes[0], TaskImageOutcome::Reused { .. }));
    assert!(matches!(outcomes[1], TaskImageOutcome::Prepared { .. }));
    let prepared = ImageLedger::read(&path, false).unwrap();
    let rows = prepared
        .step_entries(
            &tasks[0].manifest.lock_sha256,
            &tasks[0].manifest.normalized_package_digest,
        )
        .collect::<Vec<_>>();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].authored_step_ordinal, Some(0));
    assert_eq!(rows[1].authored_step_ordinal, Some(1));
    assert!(ImageLedger::same_agent(rows[0], rows[1]));
    assert!(prepared.matches_program(&tasks[0]));
    attach_prepared_images(tasks.iter_mut(), &prepared).unwrap();
    assert!(
        tasks
            .iter()
            .all(|task| matches!(task.image, TaskImage::Prepared(_)))
    );
    assert_eq!(state.live_containers(), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn producer_manifest_attachment_roundtrip_keeps_agent_and_each_selected_verifier() {
    // EnvironmentReaper spawns local tasks; give the fixture body a LocalSet.
    tokio::task::LocalSet::new()
        .run_until(
            producer_manifest_attachment_roundtrip_keeps_agent_and_each_selected_verifier_inner(),
        )
        .await
}

async fn producer_manifest_attachment_roundtrip_keeps_agent_and_each_selected_verifier_inner() {
    use crate::runs::trial::{
        LocalProvider,
        fake::{FakeContainerState, FakeScript},
    };
    let mut tasks = bindings(&[
        Some(("first:checker", "/first")),
        Some(("second:checker", "/second")),
    ]);
    let state = FakeContainerState::new(FakeScript::default());
    for reference in ["agent:shared", "first:checker", "second:checker"] {
        state.seed_resident_image(reference, 1024);
    }
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("images.jsonl");
    let options = ImagesOptions {
        min_free_bytes: 0,
        concurrency: 2,
        estimated_image_bytes: 1,
        wrapper_bytes: 0,
        scratch_bytes: Some(0),
        ..ImagesOptions::default()
    };
    let outcomes = images_command(&tasks, options, &path, &LocalProvider::Fake(state))
        .await
        .unwrap();
    assert_eq!(outcomes.len(), 2);
    assert!(
        outcomes
            .iter()
            .all(|outcome| matches!(outcome, TaskImageOutcome::Prepared { .. })),
        "{outcomes:?}"
    );
    let prepared = ImageLedger::read(&path, false).unwrap();
    let rows: Vec<_> = prepared
        .step_entries(
            &tasks[0].manifest.lock_sha256,
            &tasks[0].manifest.normalized_package_digest,
        )
        .collect();
    assert_eq!(rows.len(), 2);
    assert!(ImageLedger::same_agent(rows[0], rows[1]));
    attach_prepared_images(tasks.iter_mut(), &prepared).unwrap();
    assert_eq!(
        tasks[0].verifier.as_ref().unwrap().workdir.as_deref(),
        Some("/first")
    );
    assert_eq!(
        tasks[1].verifier.as_ref().unwrap().workdir.as_deref(),
        Some("/second")
    );
}
