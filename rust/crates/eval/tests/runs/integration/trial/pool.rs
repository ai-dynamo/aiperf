// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Image-pool worker ownership, real ledger locking, and fake-daemon boundary proof.

use crate::model::wire::execution_error::EvalExecutionError;
use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_eval::execution::contracts::execution::DockerRuntime;
use aiperf_eval::execution::task::harbor::{BoundHarborTask, TaskManifest};
use aiperf_eval::execution::task::image::ImageEmulation;
use aiperf_eval::runs::trial::fake::{FakeContainerState, FakeFault, FakeOperation, FakeScript};
use aiperf_eval::runs::trial::images::ledger::{ImageLedger, ImageLedgerWriter};
use aiperf_eval::runs::trial::images::pool::*;
use aiperf_eval::runs::trial::images::*;
use aiperf_eval::runs::trial::{HarborWorker, LocalProvider};
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};
use std::{collections::BTreeMap, path::Path, rc::Rc, time::Duration};

/// A daemon-resident base is not a new allocation. With
/// every base already on the daemon, the strict no-sharing sum must not
/// refuse up front; only wrapper allowances and per-worker scratch
/// count against the watermark, and per-launch actual checks still apply.
#[tokio::test(flavor = "current_thread")]
async fn resident_bases_are_not_counted_as_new_allocation_upfront() {
    let tasks = tasks();
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("images.jsonl");
    let state = FakeContainerState::new(FakeScript {
        available_kib: 7,
        ..Default::default()
    });
    state.seed_resident_image("fake:base", 4000);
    let mut opts = options();
    opts.min_free_bytes = 5120;
    opts.image_size_hints.clear();
    opts.estimated_image_bytes = 4000;
    // The strict no-sharing sum counts the resident 4000 per member
    // (5120 + 3*4200 + 3*100 = 18020 > 7168) and must not refuse up front;
    // only wrapper allowances plus scratch count (6020 <= 7168).
    let proof = preflight_images(&tasks, &opts, &path, &LocalProvider::Fake(state.clone())).await;
    assert!(
        proof.is_ok(),
        "upfront preflight must not refuse: {proof:?}"
    );
    let outcomes = prepare(&tasks, &opts, &path, &state).await.unwrap();
    assert!(
        outcomes
            .iter()
            .all(|outcome| matches!(outcome, TaskImageOutcome::Prepared { .. })),
        "{outcomes:?}"
    );
}

/// An operator shutdown observed while another writer holds the ledger
/// lock is E-STOP — never a full ledger-wait followed by a misleading
/// daemon error.
#[tokio::test(flavor = "current_thread")]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
async fn shutdown_during_ledger_lock_wait_is_e_stop_not_e_docker() {
    let tasks = tasks();
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("images.jsonl");
    let _holder = ImageLedgerWriter::open(&path).unwrap();
    let state = FakeContainerState::new(FakeScript::default());
    let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
    let mut opts = options();
    opts.ledger_wait = Duration::from_secs(5);
    opts.cancellation = Some(cancellation.clone());
    let started = std::time::Instant::now();
    let delayed = cancellation.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(200));
        delayed.cancel();
    });
    let error = aiperf_eval::runs::trial::images::images_command(
        &tasks,
        opts,
        &path,
        &LocalProvider::Fake(state),
    )
    .await
    .expect_err("a shutdown during the ledger wait refuses");
    let elapsed = started.elapsed();
    let pool = error
        .downcast_ref::<ImagesPoolError>()
        .expect("pool-classified error");
    assert!(
        matches!(pool.cause(), ImagesPoolError::Shutdown),
        "expected E-STOP, got {error}"
    );
    assert!(
        elapsed < Duration::from_secs(3),
        "the shutdown must not wait out the ledger lock: {elapsed:?}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn cold_500_strict_over_shared_under_proceeds_with_warning() {
    let tasks: Vec<_> = (0..500)
        .map(|i| {
            let task = task(&format!("cold-{i}"));
            let context = task.inputs.environment_context().unwrap();
            std::fs::create_dir_all(context).unwrap();
            std::fs::write(
                context.join("fake-image.json"),
                serde_json::to_vec(
                    &serde_json::json!({"task": task.manifest.name, "files": {"app.py": "base"}}),
                )
                .unwrap(),
            )
            .unwrap();
            task
        })
        .collect();
    let mut opts = options();
    opts.concurrency = 4;
    opts.scratch_bytes = None;
    opts.sharing_aware_hint = Some(SharingAwareSizeHint {
        packages: tasks
            .iter()
            .map(|task| task.manifest.normalized_package_digest.as_str().to_owned())
            .collect(),
        logical_image_bytes_hint: 50_000,
        kind: "synthetic_calibrated_unpacked_union".into(),
    });
    let state = FakeContainerState::new(FakeScript {
        available_kib: 250,
        ..Default::default()
    });
    let root = super::trial::scratch::tempdir();
    let path = root.path().join("images.jsonl");
    let proof = preflight_images(&tasks, &opts, &path, &LocalProvider::Fake(state.clone()))
        .await
        .unwrap();
    assert!(proof.strict_required_bytes > proof.storage.as_ref().unwrap().available_bytes);
    assert!(proof.required_bytes < proof.storage.as_ref().unwrap().available_bytes);
    assert!(
        proof
            .capacity_warning
            .as_ref()
            .unwrap()
            .contains("not measured")
    );
    let outcomes = prepare(&tasks, &opts, &path, &state).await.unwrap();
    assert_eq!(outcomes.len(), 500);
    assert!(
        outcomes
            .iter()
            .all(|o| matches!(o, TaskImageOutcome::Prepared { .. }))
    );
    opts.sharing_aware_hint = None;
    opts.image_size_hints.clear();
    let state = FakeContainerState::new(FakeScript {
        available_kib: 250,
        ..Default::default()
    });
    let path = root.path().join("uncalibrated.jsonl");
    let proof = preflight_images(&tasks, &opts, &path, &LocalProvider::Fake(state.clone()))
        .await
        .unwrap();
    assert_eq!(proof.required_bytes, opts.min_free_bytes);
    assert!(proof.strict_required_bytes > proof.storage.unwrap().available_bytes);
    assert!(proof.capacity_warning.unwrap().contains("uncalibrated"));
    assert_eq!(
        prepare(&tasks, &opts, &path, &state).await.unwrap().len(),
        500
    );
}

#[tokio::test(flavor = "current_thread")]
async fn sharing_hint_cannot_credit_a_different_unprepared_selection() {
    let tasks = tasks();
    let root = tempfile::tempdir().unwrap();
    let state = FakeContainerState::new(FakeScript {
        available_kib: 1,
        ..Default::default()
    });
    let mut opts = options();
    opts.sharing_aware_hint = Some(SharingAwareSizeHint {
        packages: BTreeSet::from(["wrong".into()]),
        logical_image_bytes_hint: 1,
        kind: "wrong_selection".into(),
    });
    assert!(matches!(
        preflight_images(
            &tasks,
            &opts,
            &root.path().join("images.jsonl"),
            &LocalProvider::Fake(state.clone())
        )
        .await,
        Err(ImagesPoolError::Disk { .. })
    ));
    assert!(!state.log().iter().any(|s| s.starts_with("image_build:")));
}

#[tokio::test(flavor = "current_thread")]
async fn default_scratch_uses_maximum_selected_logical_base_hint() {
    let tasks = tasks();
    let state = FakeContainerState::new(FakeScript::default());
    let root = tempfile::tempdir().unwrap();
    let mut opts = options();
    opts.scratch_bytes = None;
    opts.image_size_hints.insert(
        "alpha".into(),
        ImageSizeHint {
            logical_base_bytes_hint: 5000,
            kind: "synthetic".into(),
        },
    );
    let proof = preflight_images(
        &tasks,
        &opts,
        &root.path().join("images.jsonl"),
        &LocalProvider::Fake(state),
    )
    .await
    .unwrap();
    // Base hints plus one wrapper per member; default scratch remains the
    // maximum base hint (5000) per admitted worker, without image overhead.
    assert_eq!(
        proof.strict_required_bytes,
        opts.min_free_bytes
            + 5000
            + 2 * opts.estimated_image_bytes
            + 3 * opts.wrapper_bytes
            + 3 * 5000
    );
}

#[tokio::test(flavor = "current_thread")]
async fn provenance_receipt_is_digest_bound_private_immutable_and_nofollow() {
    let tasks = tasks();
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("images.jsonl");
    let state = FakeContainerState::new(FakeScript::default());
    let mut opts = options();
    opts.receipt_ledger_path = Some(path.clone());
    prepare(&tasks, &opts, &path, &state).await.unwrap();
    let ledger = ImageLedger::read(&path, false).unwrap();
    let entry = ledger
        .entry_for(
            &tasks[0].manifest.lock_sha256,
            &tasks[0].manifest.normalized_package_digest,
            None,
        )
        .unwrap();
    let digest = ledger::entry_digest(entry).unwrap();
    let receipt = path.with_file_name(format!("images.jsonl.provenance-{digest}.json"));
    let bytes = std::fs::read(&receipt).unwrap();
    let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(value["entry_sha256"], digest);
    assert_eq!(value["image_id"], entry.image_id);
    assert!(
        value["observation"]
            .as_str()
            .unwrap()
            .contains("not a build-input attestation")
    );
    PoolPolicyProbe::write_receipt(&path, entry, &[]).unwrap();
    assert_eq!(bytes, std::fs::read(&receipt).unwrap());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            std::fs::metadata(&receipt).unwrap().permissions().mode() & 0o777,
            0o600
        );
        let target = root.path().join("target.json");
        std::fs::write(&target, &bytes).unwrap();
        std::fs::remove_file(&receipt).unwrap();
        std::os::unix::fs::symlink(&target, &receipt).unwrap();
        assert!(PoolPolicyProbe::write_receipt(&path, entry, &[]).is_err());
        assert_eq!(std::fs::read(target).unwrap(), bytes);
        std::fs::remove_file(&receipt).unwrap();
    }
    for invalid in [
        b"torn".to_vec(),
        b"{\"schema\":\"aiperf.eval.image-provenance/1\",\"entry_sha256\":\"wrong\"}".to_vec(),
        vec![b' '; 65537],
    ] {
        std::fs::write(&receipt, invalid).unwrap();
        assert!(PoolPolicyProbe::write_receipt(&path, entry, &[]).is_err());
    }
}

#[tokio::test(flavor = "current_thread")]
async fn generic_tasks_keep_native_daemon_arch_admission() {
    let tasks = tasks();
    let state = FakeContainerState::new(FakeScript::default());
    state.set_image_platform("linux", "arm64");
    let root = tempfile::tempdir().unwrap();
    preflight_images(
        &tasks,
        &options(),
        &root.path().join("images.jsonl"),
        &LocalProvider::Fake(state),
    )
    .await
    .unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn storage_probe_models_arch_aliases_containerd_and_unknown_layouts() {
    for (daemon, helper, driver, is_warned) in [
        ("aarch64", "arm64", "overlayfs", false),
        ("arm64", "aarch64", "native", false),
        ("x86_64", "amd64", "overlay2", false),
        ("amd64", "x86_64", "future-snapshotter", true),
        // 32-bit uname forms compare against their OCI names too.
        ("armv7l", "arm", "overlayfs", false),
        ("i686", "386", "overlay2", false),
    ] {
        let tasks = tasks();
        let state = FakeContainerState::new(FakeScript::default());
        state.set_storage_probe(daemon, helper, driver);
        let root = tempfile::tempdir().unwrap();
        let proof = preflight_images(
            &tasks,
            &options(),
            &root.path().join("images.jsonl"),
            &LocalProvider::Fake(state.clone()),
        )
        .await
        .unwrap();
        let storage = proof.storage.unwrap();
        assert_eq!(storage.driver, driver);
        assert_eq!(storage.measurement_warning.is_some(), is_warned);
        assert!(
            !state
                .log()
                .iter()
                .any(|line| line.starts_with("image_build:"))
        );
    }
    let state = FakeContainerState::new(FakeScript::default());
    state.set_storage_probe("aarch64", "amd64", "overlayfs");
    let root = tempfile::tempdir().unwrap();
    assert!(matches!(
        preflight_images(
            &tasks(),
            &options(),
            &root.path().join("images.jsonl"),
            &LocalProvider::Fake(state)
        )
        .await,
        Err(ImagesPoolError::Storage(_))
    ));
}

#[test]
fn typed_registry_hint_retains_ordinary_attempt_build_failure_cause() {
    let error = EvalExecutionError::RegistryRateLimited {
        retry_after_seconds: Some(17),
    };
    assert_eq!(
        error.classified_trial_cause(),
        Some(crate::model::report::vocabulary::CauseCode::EnvironmentBuildFailed)
    );
    assert!(matches!(
        error,
        EvalExecutionError::RegistryRateLimited {
            retry_after_seconds: Some(17)
        }
    ));
    assert!(matches!(
        PoolPolicyProbe::storage_error(error),
        ImagesPoolError::RegistryPreflightRateLimited
    ));
}

#[tokio::test(flavor = "current_thread")]
async fn image_workdirs_resolve_from_prepared_identity_without_rebuilding() {
    for (authored, expected) in [("/app", "/app"), ("", "/")] {
        let mut tasks = tasks();
        for task in &mut tasks {
            std::fs::write(
                task.inputs
                    .environment_context()
                    .unwrap()
                    .join("fake-image.json"),
                serde_json::to_vec(&serde_json::json!({
                    "task": task.manifest.name, "workdir": authored,
                    "files": {"app.py": "baseline"}
                }))
                .unwrap(),
            )
            .unwrap();
            task.image_workdir_pending = true;
            task.manifest.workdir.clear();
        }
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("images.jsonl");
        let state = FakeContainerState::new(FakeScript::default());
        prepare(&tasks, &options(), &path, &state).await.unwrap();
        let sandbox = serde_json::from_value(serde_json::json!({"image_ledger": path})).unwrap();
        aiperf_eval::runs::trial::images::attach_ledger_images(tasks.iter_mut(), &sandbox).unwrap();
        let builds = state
            .log()
            .iter()
            .filter(|line| line.starts_with("image_build:"))
            .count();
        tokio::task::LocalSet::new()
            .run_until(resolve_task_workdirs(
                &mut tasks,
                &LocalProvider::Fake(state.clone()),
                Rc::new(SimClock::new()),
            ))
            .await
            .unwrap();
        for task in &tasks {
            assert_eq!(task.manifest.workdir, expected);
            assert!(!task.image_workdir_pending);
            assert!(task.inputs.image_override().is_none());
            assert!(matches!(
                task.image,
                aiperf_eval::execution::task::image::TaskImage::Prepared(_)
            ));
        }
        assert_eq!(
            state
                .log()
                .iter()
                .filter(|line| line.starts_with("image_build:"))
                .count(),
            builds
        );
    }
}

#[test]
fn authored_image_workdir_needs_no_runtime_or_inspection() {
    let mut task = tasks().remove(0);
    task.manifest.workdir = "/custom".to_owned();
    task.image_workdir_pending = false;
    aiperf_eval::execution::task::image::workdir::resolve(&mut task, None).unwrap();
    assert_eq!(task.manifest.workdir, "/custom");
}

fn tasks() -> Vec<BoundHarborTask> {
    ["alpha", "beta", "gamma"]
        .into_iter()
        .enumerate()
        .map(|(ordinal, name)| {
            let mut task = task(name);
            task.manifest.ordinal = ordinal as u32;
            let context = task.inputs.environment_context().unwrap();
            std::fs::create_dir_all(context).unwrap();
            std::fs::write(
                context.join("fake-image.json"),
                serde_json::to_vec(&serde_json::json!({
                    "task": name, "files": {"app.py": "baseline"}
                }))
                .unwrap(),
            )
            .unwrap();
            std::fs::write(
                context.join("Dockerfile"),
                "FROM fake:base\nWORKDIR /testbed\n",
            )
            .unwrap();
            task
        })
        .collect()
}

fn options() -> ImagesOptions {
    ImagesOptions {
        min_free_bytes: 100,
        estimated_image_bytes: 1000,
        image_size_hints: ["alpha", "beta", "gamma"]
            .into_iter()
            .map(|name| {
                (
                    name.into(),
                    ImageSizeHint {
                        logical_base_bytes_hint: 1000,
                        kind: "synthetic_known_size".into(),
                    },
                )
            })
            .collect(),
        wrapper_bytes: 100,
        scratch_bytes: Some(100),
        concurrency: 3,
        ..Default::default()
    }
}

fn open_ledger(path: &Path) -> ImageLedgerWriter {
    ImageLedgerWriter::open(path).expect("the ledger opens immediately")
}

async fn prepare(
    tasks: &[BoundHarborTask],
    options: &ImagesOptions,
    path: &Path,
    state: &Arc<FakeContainerState>,
) -> Result<Vec<TaskImageOutcome>, ImagesPoolError> {
    let mut writer = open_ledger(path);
    let result = tokio::task::LocalSet::new()
        .run_until(async {
            aiperf_eval::runs::trial::images::pool::prepare_images(
                tasks,
                options,
                &mut writer,
                &LocalProvider::Fake(state.clone()),
            )
            .await
        })
        .await;
    if let Ok(outcomes) = &result {
        for outcome in outcomes {
            assert!(
                !matches!(outcome, TaskImageOutcome::Failed { .. }),
                "{outcome:?}"
            );
        }
    }
    result
}

async fn preflight_images(
    tasks: &[BoundHarborTask],
    options: &ImagesOptions,
    path: &Path,
    provider: &LocalProvider,
) -> Result<ImagesPreflight, ImagesPoolError> {
    tokio::task::LocalSet::new()
        .run_until(aiperf_eval::runs::trial::images::pool::preflight_images(
            tasks, options, path, provider,
        ))
        .await
}

struct Observer {
    path: std::path::PathBuf,
    owner: std::thread::ThreadId,
    events: Mutex<Vec<ImagesProgressEvent>>,
}

impl ImagesProgress for Observer {
    fn update(&self, event: &ImagesProgressEvent) {
        assert_eq!(
            std::thread::current().id(),
            self.owner,
            "only the ledger owner emits"
        );
        let rows = std::fs::read_to_string(&self.path).unwrap().lines().count();
        assert_eq!(
            rows, event.prepared,
            "progress follows durable ledger append"
        );
        self.events.lock().unwrap().push(event.clone());
    }
}

#[tokio::test(flavor = "current_thread")]
async fn three_overlapping_workers_have_one_writer_and_serial_identical_rows() {
    let tasks = tasks();
    let root = tempfile::tempdir().unwrap();
    let serial_path = root.path().join("serial.jsonl");
    let parallel_path = root.path().join("parallel.jsonl");
    let serial = FakeContainerState::new(FakeScript::default());
    let mut opts = options();
    tokio::task::LocalSet::new()
        .run_until(async {
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker =
                HarborWorker::open_on(&LocalProvider::Fake(serial.clone()), &clock, None).unwrap();
            let mut writer = open_ledger(&serial_path);
            let outcomes = super::trial::serial_oracle::prepare_images(
                &tasks,
                opts.clone(),
                &mut writer,
                &worker.services(&clock),
            )
            .await
            .unwrap();
            assert!(
                outcomes
                    .iter()
                    .all(|o| matches!(o, TaskImageOutcome::Prepared { .. }))
            );
            drop(writer);
            worker.close().await;
        })
        .await;
    let parallel = FakeContainerState::new(FakeScript::default());
    parallel.require_concurrent_image_builds(3);
    let observer = Arc::new(Observer {
        path: parallel_path.clone(),
        owner: std::thread::current().id(),
        events: Mutex::new(Vec::new()),
    });
    opts.progress = Some(observer.clone());
    let outcomes = prepare(&tasks, &opts, &parallel_path, &parallel)
        .await
        .unwrap();
    assert!(
        outcomes
            .iter()
            .all(|o| matches!(o, TaskImageOutcome::Prepared { .. })),
        "{outcomes:?}"
    );
    assert_eq!(
        std::fs::read(serial_path).unwrap(),
        std::fs::read(&parallel_path).unwrap()
    );
    let events = observer.events.lock().unwrap();
    assert!(
        events
            .iter()
            .any(|e| e.active == 3 && e.in_flight_bytes == 3 * (1100 + 100))
    );
    assert_eq!(events.last().unwrap().prepared, 3);
    let ledger = ImageLedger::read(&parallel_path, false).unwrap();
    for task in &tasks {
        let entry = ledger
            .entry_for(
                &task.manifest.lock_sha256,
                &task.manifest.normalized_package_digest,
                None,
            )
            .unwrap();
        assert_eq!(entry.schema, "aiperf.eval.image/2");
        assert_eq!(entry.image_id, entry.built_image_id);
        assert_eq!(entry.size_bytes, entry.built_size_bytes);
    }
    assert!(
        parallel
            .log()
            .iter()
            .all(|line| !line.starts_with("image_commit:"))
    );
    assert_eq!(parallel.live_containers(), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn shared_task_tags_are_serialized_instead_of_refusing_the_selection() {
    let mut tasks = tasks();
    tasks[1].manifest.normalized_package_digest =
        tasks[0].manifest.normalized_package_digest.clone();
    let batches = PoolPolicyProbe::ordered_batches(&tasks, &[0, 1, 2], 3);
    assert_eq!(batches, [&[0][..], &[1, 2][..]]);
    let state = FakeContainerState::new(FakeScript::default());
    let root = tempfile::tempdir().unwrap();
    let outcomes = prepare(
        &tasks,
        &options(),
        &root.path().join("images.jsonl"),
        &state,
    )
    .await
    .unwrap();
    assert_eq!(outcomes.len(), 3);
    assert_eq!(state.live_containers(), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn reuse_reverifies_missing_image_identity() {
    let tasks = tasks();
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("images.jsonl");
    let state = FakeContainerState::new(FakeScript::default());
    let opts = options();
    prepare(&tasks, &opts, &path, &state).await.unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let outcomes = prepare(&tasks, &opts, &path, &state).await.unwrap();
    assert!(
        outcomes
            .iter()
            .all(|o| matches!(o, TaskImageOutcome::Reused { .. }))
    );
    assert_eq!(bytes, std::fs::read(&path).unwrap());
    let ledger = ImageLedger::read(&path, false).unwrap();
    state.remove_image(
        &ledger
            .entry_for(
                &tasks[1].manifest.lock_sha256,
                &tasks[1].manifest.normalized_package_digest,
                None,
            )
            .unwrap()
            .image_id,
    );
    let outcomes = prepare(&tasks, &opts, &path, &state).await.unwrap();
    assert!(matches!(outcomes[0], TaskImageOutcome::Reused { .. }));
    assert!(matches!(outcomes[1], TaskImageOutcome::Prepared { .. }));
    assert!(matches!(outcomes[2], TaskImageOutcome::Reused { .. }));
}

#[tokio::test(flavor = "current_thread")]
async fn a_migrated_image_store_refuses_unrecorded_emulation_and_reprepares() {
    let mut tasks = tasks();
    for task in &mut tasks {
        task.manifest.dataset_name = "swebench-verified".into();
    }
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("migrated.jsonl");
    let state = FakeContainerState::new(FakeScript::default());
    prepare(&tasks, &options(), &path, &state).await.unwrap();
    let ledger = ImageLedger::read(&path, false).unwrap();
    let native = ledger
        .entry_for(
            &tasks[0].manifest.lock_sha256,
            &tasks[0].manifest.normalized_package_digest,
            None,
        )
        .unwrap()
        .clone();
    assert_eq!(native.emulation, None);
    // The same image store now behind an arm64 daemon keeps every image ID,
    // but would run each image emulated without the recorded label.
    state.set_image_platform("linux", "arm64");
    let error = tokio::task::LocalSet::new()
        .run_until(async {
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker =
                HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let error = native
                .prepared_image()
                .unwrap()
                .verify(
                    worker
                        .services(&clock)
                        .image_runtime
                        .as_deref()
                        .expect("fake image worker"),
                )
                .unwrap_err()
                .to_string();
            worker.close().await;
            error
        })
        .await;
    assert!(
        error.contains(
            "is recorded as native but this linux/arm64 daemon runs it as amd64_on_arm64 emulation"
        ),
        "{error}"
    );
    assert!(error.contains("re-run `aiperf eval images`"), "{error}");
    let outcomes = prepare(&tasks, &options(), &path, &state).await.unwrap();
    assert!(
        outcomes
            .iter()
            .all(|outcome| matches!(outcome, TaskImageOutcome::Prepared { .. })),
        "a stale native row is re-prepared, never reused: {outcomes:?}"
    );
    let ledger = ImageLedger::read(&path, false).unwrap();
    for task in &tasks {
        assert_eq!(
            ledger
                .entry_for(
                    &task.manifest.lock_sha256,
                    &task.manifest.normalized_package_digest,
                    None
                )
                .unwrap()
                .emulation,
            Some(ImageEmulation::Amd64OnArm64)
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn a_daemon_that_cannot_see_attempt_material_refuses_before_any_build() {
    let tasks = tasks();
    let root = tempfile::tempdir().unwrap();
    let state = FakeContainerState::new(FakeScript {
        invisible_material: true,
        ..Default::default()
    });
    let error = prepare(
        &tasks,
        &options(),
        &root.path().join("images.jsonl"),
        &state,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(&error, ImagesPoolError::Material(reason)
            if reason.contains("AIPERF_EVAL_MATERIAL_ROOT")),
        "{error}"
    );
    assert!(error.to_string().starts_with("E-MATERIAL: "), "{error}");
    let log = state.log();
    assert!(
        log.iter().any(|line| line == "material_visibility"),
        "{log:?}"
    );
    assert!(
        !log.iter().any(|line| line.starts_with("image_build:")),
        "no image builds before the refusal: {log:?}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn full_reuse_still_probes_material_visibility() {
    let tasks = tasks();
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("images.jsonl");
    let store = root.path().join("store.json");
    let built = FakeContainerState::new(FakeScript {
        image_store: Some(store.clone()),
        ..Default::default()
    });
    prepare(&tasks, &options(), &path, &built).await.unwrap();
    // A later run reuses every row from the persisted store: the storage
    // accounting skips, but the storage probe's helper-acquire step still runs
    // before the cheap nonce probe (its helper runs --pull=never), so a pruned
    // helper is re-staged and a DOCKER_HOST or TMPDIR change refuses before
    // any trial spends on the model.
    let healthy = FakeContainerState::new(FakeScript {
        image_store: Some(store.clone()),
        ..Default::default()
    });
    let outcomes = prepare(&tasks, &options(), &path, &healthy).await.unwrap();
    assert!(
        outcomes
            .iter()
            .all(|outcome| matches!(outcome, TaskImageOutcome::Reused { .. })),
        "{outcomes:?}"
    );
    let log = healthy.log();
    let storage_at = log.iter().position(|line| line == "image_storage");
    let material_at = log.iter().position(|line| line == "material_visibility");
    assert!(
        matches!((storage_at, material_at), (Some(storage), Some(material)) if storage < material),
        "the helper-acquire probe precedes the nonce probe on full reuse: {log:?}"
    );
    let invisible = FakeContainerState::new(FakeScript {
        image_store: Some(store),
        invisible_material: true,
        ..Default::default()
    });
    let error = prepare(&tasks, &options(), &path, &invisible)
        .await
        .unwrap_err();
    assert!(
        matches!(&error, ImagesPoolError::Material(reason)
            if reason.contains("AIPERF_EVAL_MATERIAL_ROOT")),
        "{error}"
    );
    let log = invisible.log();
    assert!(
        log.iter().any(|line| line == "material_visibility"),
        "{log:?}"
    );
    assert!(
        !log.iter().any(|line| line.starts_with("image_build:")),
        "no image builds before the refusal: {log:?}"
    );
}

/// A minimal runtime modeling the pinned probe helper's presence, so the
/// full-reuse branch's helper acquisition is observable: the storage probe's
/// acquire step (lookup, then a bounded pull unless offline) runs before the
/// material probe's --pull=never helper run.
struct HelperProbeRuntime {
    helper_cached: std::cell::Cell<bool>,
    log: std::cell::RefCell<Vec<&'static str>>,
}

impl HelperProbeRuntime {
    fn missing_helper() -> Self {
        Self {
            helper_cached: std::cell::Cell::new(false),
            log: std::cell::RefCell::new(Vec::new()),
        }
    }
}

impl DockerRuntime for HelperProbeRuntime {
    fn capabilities(&self) -> crate::model::wire::plan::ProviderCapabilities {
        crate::model::wire::plan::ProviderCapabilities::none()
    }

    fn build_platform(&self) -> Result<(String, String), EvalExecutionError> {
        Ok(("linux".to_owned(), "amd64".to_owned()))
    }

    fn inspect_local_image(
        &self,
        tag: &str,
        _: Duration,
    ) -> Result<
        aiperf_eval::execution::contracts::execution::DockerLocalImageIdentity,
        EvalExecutionError,
    > {
        Ok(
            aiperf_eval::execution::contracts::execution::DockerLocalImageIdentity::new(
                tag.to_owned(),
                "linux".to_owned(),
                "amd64".to_owned(),
            ),
        )
    }

    fn image_storage(
        &self,
        _: Duration,
        allow_helper_pull: bool,
    ) -> Result<aiperf_eval::execution::contracts::execution::DockerImageStorage, EvalExecutionError>
    {
        self.log.borrow_mut().push("image_storage");
        if !self.helper_cached.get() {
            if !allow_helper_pull {
                self.log.borrow_mut().push("helper_offline_refused");
                return Err(EvalExecutionError::UnsupportedEnforcement(
                    "E-OFFLINE: digest-pinned image-storage helper is not cached; warm it online first",
                ));
            }
            self.log.borrow_mut().push("helper_pulled");
            self.helper_cached.set(true);
        }
        Ok(
            aiperf_eval::execution::contracts::execution::DockerImageStorage {
                data_root: "/stub/docker".into(),
                server_version: "stub".into(),
                driver: "overlay2".into(),
                available_bytes: 1 << 40,
                probe_image: "stub:helper".into(),
                helper_pulled: true,
                measurement_warning: None,
            },
        )
    }

    fn material_visibility(&self, _: Duration) -> Result<(), EvalExecutionError> {
        self.log.borrow_mut().push("material_visibility");
        if !self.helper_cached.get() {
            // What the probe's --pull=never helper run reports against a
            // pruned helper.
            return Err(EvalExecutionError::UnsupportedEnforcement(
                "probe helper image missing",
            ));
        }
        Ok(())
    }

    fn build(
        &self,
        _: &aiperf_eval::execution::contracts::execution::DockerBuildRequest,
    ) -> Result<(), EvalExecutionError> {
        unreachable!("the reuse branch never builds")
    }

    fn create(
        &self,
        _: &aiperf_eval::execution::contracts::execution::DockerCreateRequest,
    ) -> Result<(), EvalExecutionError> {
        unreachable!("the reuse branch never creates")
    }

    fn start(
        &self,
        _: &aiperf_eval::execution::contracts::execution::DockerStartRequest,
    ) -> Result<(), EvalExecutionError> {
        unreachable!("the reuse branch never starts")
    }

    fn exec(
        &self,
        _: &aiperf_eval::execution::contracts::execution::DockerExecRequest,
    ) -> Result<(), EvalExecutionError> {
        unreachable!("the reuse branch never execs")
    }

    fn copy(
        &self,
        _: &aiperf_eval::execution::contracts::execution::DockerCopyRequest,
    ) -> Result<(), EvalExecutionError> {
        unreachable!("the reuse branch never copies")
    }

    fn remove(
        &self,
        _: &aiperf_eval::execution::contracts::execution::DockerRemoveRequest,
    ) -> Result<(), EvalExecutionError> {
        unreachable!("the reuse branch never removes")
    }
}

#[tokio::test(flavor = "current_thread")]
async fn full_reuse_stages_a_pruned_probe_helper_and_refuses_it_offline() {
    let tasks = tasks();
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("images.jsonl");
    let state = FakeContainerState::new(FakeScript::default());
    prepare(&tasks, &options(), &path, &state).await.unwrap();
    let ledger = ImageLedger::read(&path, true).unwrap();

    // Online with a pruned helper: the storage probe's acquire step re-stages
    // it, then the material probe's --pull=never run passes.
    let runtime = HelperProbeRuntime::missing_helper();
    let proof = PoolPolicyProbe::preflight_on(&tasks, &options(), &ledger, &runtime).unwrap();
    assert!(
        proof.storage.is_none(),
        "the helper-stage measurement is not an allocation input"
    );
    assert_eq!(
        runtime.log.borrow().as_slice(),
        ["image_storage", "helper_pulled", "material_visibility"],
        "{:?}",
        runtime.log.borrow()
    );

    // Offline with a pruned helper: a clear refusal, no pull attempt, and the
    // material probe never runs.
    let runtime = HelperProbeRuntime::missing_helper();
    let mut opts = options();
    opts.offline = true;
    let error = PoolPolicyProbe::preflight_on(&tasks, &opts, &ledger, &runtime).unwrap_err();
    assert!(
        matches!(&error, ImagesPoolError::Storage(reason) if reason.contains("E-OFFLINE")),
        "{error}"
    );
    assert_eq!(
        runtime.log.borrow().as_slice(),
        ["image_storage", "helper_offline_refused"],
        "{:?}",
        runtime.log.borrow()
    );

    // Offline with a cached helper: reuse proceeds without any pull.
    let runtime = HelperProbeRuntime::missing_helper();
    runtime.helper_cached.set(true);
    let proof = PoolPolicyProbe::preflight_on(&tasks, &opts, &ledger, &runtime).unwrap();
    assert!(proof.storage.is_none());
    assert_eq!(
        runtime.log.borrow().as_slice(),
        ["image_storage", "material_visibility"],
        "{:?}",
        runtime.log.borrow()
    );
}

#[tokio::test(flavor = "current_thread")]
async fn an_override_whose_platform_differs_from_the_decision_is_reused_by_its_label() {
    // An image override is resolved as is, so its real platform can differ
    // from the platform decision; a built image cannot, because its identity
    // binding refuses any other platform. On an arm64 daemon an unpinned
    // linux/amd64 override runs emulated and an amd64-pinned task's
    // linux/arm64 override runs natively. On an amd64 daemon linux/arm64
    // (binfmt) and linux/386 (native compatibility) overrides run under
    // cross-platform labels, never refused for their platform.
    let root = tempfile::tempdir().unwrap();
    for (is_pinned, image_architecture, daemon_architecture, emulation) in [
        (false, "amd64", "arm64", Some(ImageEmulation::Amd64OnArm64)),
        (true, "arm64", "arm64", None),
        (
            false,
            "arm64",
            "amd64",
            ImageEmulation::from_label("linux/arm64_on_linux/amd64"),
        ),
        (
            true,
            "386",
            "amd64",
            ImageEmulation::from_label("linux/386_on_linux/amd64"),
        ),
    ] {
        let mut tasks = tasks();
        let path = root.path().join(format!(
            "{image_architecture}-on-{daemon_architecture}.jsonl"
        ));
        let state = FakeContainerState::new(FakeScript::default());
        state.set_image_platform("linux", daemon_architecture);
        for task in &mut tasks {
            if is_pinned {
                task.manifest.dataset_name = "swebench-verified".into();
            }
            let image = format!("sha256:{:064x}", task.manifest.ordinal + 1);
            state.seed_resident_image_on(&image, 1024, "linux", image_architecture);
            task.set_image_override(Some(image));
        }
        let preflight = preflight_images(
            &tasks,
            &options(),
            &path,
            &LocalProvider::Fake(state.clone()),
        )
        .await
        .unwrap();
        assert!(
            preflight
                .platforms
                .iter()
                .all(|platform| platform.emulation == emulation),
            "the emulation warning follows the override, not the decision: {:?}",
            preflight.platforms
        );
        prepare(&tasks, &options(), &path, &state).await.unwrap();
        let ledger = ImageLedger::read(&path, false).unwrap();
        for task in &tasks {
            assert_eq!(
                ledger
                    .entry_for(
                        &task.manifest.lock_sha256,
                        &task.manifest.normalized_package_digest,
                        None
                    )
                    .unwrap()
                    .emulation,
                emulation,
                "the label follows the image the task actually runs"
            );
        }
        let bytes = std::fs::read(&path).unwrap();
        let outcomes = prepare(&tasks, &options(), &path, &state).await.unwrap();
        assert!(
            outcomes
                .iter()
                .all(|outcome| matches!(outcome, TaskImageOutcome::Reused { .. })),
            "{outcomes:?}"
        );
        assert_eq!(
            bytes,
            std::fs::read(&path).unwrap(),
            "reuse appends no rows"
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn disk_and_arch_refuse_before_first_task_build() {
    let mut tasks = tasks();
    let root = tempfile::tempdir().unwrap();
    let opts = options();
    let low = FakeContainerState::new(FakeScript {
        available_kib: 1,
        ..Default::default()
    });
    let error = prepare(&tasks, &opts, &root.path().join("disk.jsonl"), &low)
        .await
        .unwrap_err();
    let expected = opts.min_free_bytes
        + 3 * (opts.estimated_image_bytes + opts.wrapper_bytes + opts.scratch_bytes.unwrap());
    assert!(
        matches!(error, ImagesPoolError::Disk { required, .. } if required == expected),
        "{error}"
    );
    assert!(!low.log().iter().any(|s| s.starts_with("image_build:")));
    for task in &mut tasks {
        task.manifest.dataset_name = "swebench-verified".into();
    }
    // Only an arm64 daemon has a recorded emulation for amd64-pinned images;
    // every other non-amd64 daemon refuses before any storage probe or build.
    for (os, architecture) in [("linux", "s390x"), ("windows", "amd64")] {
        let other = FakeContainerState::new(FakeScript::default());
        other.set_image_platform(os, architecture);
        let error = prepare(&tasks, &opts, &root.path().join("arch.jsonl"), &other)
            .await
            .unwrap_err();
        assert!(
            matches!(&error, ImagesPoolError::Architecture { os: o, architecture: a } if o == os && a == architecture),
            "{error}"
        );
        assert!(error.to_string().contains("no silent emulation"), "{error}");
        assert!(
            !other
                .log()
                .iter()
                .any(|s| s == "image_storage" || s.starts_with("image_build:"))
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn arm64_daemon_builds_amd64_pinned_images_under_recorded_emulation() {
    let mut tasks = tasks();
    for task in &mut tasks {
        task.manifest.dataset_name = "swebench-verified".into();
    }
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("emulated.jsonl");
    let arm = FakeContainerState::new(FakeScript::default());
    arm.set_image_platform("linux", "arm64");
    let preflight = tokio::task::LocalSet::new()
        .run_until(preflight_images(
            &tasks,
            &options(),
            &path,
            &LocalProvider::Fake(arm.clone()),
        ))
        .await
        .unwrap();
    assert!(preflight.platforms.iter().all(|platform| {
        platform.daemon == ("linux".to_owned(), "arm64".to_owned())
            && platform.emulation == Some(ImageEmulation::Amd64OnArm64)
    }));
    // The fake reports every built image as linux/amd64 and identity binding
    // requires the requested platform, so success proves the explicit
    // `--platform linux/amd64` build rather than a native-labelled one.
    let outcomes = prepare(&tasks, &options(), &path, &arm).await.unwrap();
    assert!(
        outcomes
            .iter()
            .all(|outcome| matches!(outcome, TaskImageOutcome::Prepared { .. })),
        "{outcomes:?}"
    );
    let ledger = ImageLedger::read(&path, false).unwrap();
    for task in &tasks {
        let entry = ledger
            .entry_for(
                &task.manifest.lock_sha256,
                &task.manifest.normalized_package_digest,
                None,
            )
            .unwrap();
        assert_eq!(entry.architecture, "amd64");
        assert_eq!(entry.emulation, Some(ImageEmulation::Amd64OnArm64));
        assert_eq!(
            entry.prepared_image().unwrap().emulation,
            Some(ImageEmulation::Amd64OnArm64)
        );
    }
    // Reuse keeps the recorded label; generic tasks on the same daemon stay native.
    let reused = prepare(&tasks, &options(), &path, &arm).await.unwrap();
    assert!(
        reused
            .iter()
            .all(|outcome| matches!(outcome, TaskImageOutcome::Reused { .. })),
        "{reused:?}"
    );
    let generic = self::tasks();
    let preflight = tokio::task::LocalSet::new()
        .run_until(preflight_images(
            &generic,
            &options(),
            &root.path().join("generic.jsonl"),
            &LocalProvider::Fake(arm),
        ))
        .await
        .unwrap();
    assert!(
        preflight
            .platforms
            .iter()
            .all(|platform| platform.emulation.is_none())
    );
}

#[test]
fn image_emulation_labels_every_platform_the_daemon_does_not_share() {
    for daemon in [("linux", "amd64"), ("linux", "x86_64")] {
        assert_eq!(
            ImageEmulation::between(("linux", "amd64"), daemon),
            Ok(None)
        );
    }
    for daemon in [("linux", "arm64"), ("linux", "aarch64")] {
        assert_eq!(
            ImageEmulation::between(("linux", "amd64"), daemon),
            Ok(Some(ImageEmulation::Amd64OnArm64))
        );
        assert_eq!(
            ImageEmulation::between(("linux", "arm64"), daemon),
            Ok(None)
        );
    }
    // Docker runs any other pair however it can (binfmt or a native
    // compatibility mode), so it is labelled, never refused.
    for (image, daemon, label) in [
        (
            ("linux", "aarch64"),
            ("linux", "x86_64"),
            "linux/arm64_on_linux/amd64",
        ),
        (
            ("linux", "386"),
            ("linux", "amd64"),
            "linux/386_on_linux/amd64",
        ),
        (
            ("linux", "arm"),
            ("linux", "arm64"),
            "linux/arm_on_linux/arm64",
        ),
    ] {
        let emulation = ImageEmulation::between(image, daemon).unwrap().unwrap();
        assert_eq!(emulation.label(), label);
        assert_eq!(ImageEmulation::from_label(label), Some(emulation));
    }
    assert_eq!(
        ImageEmulation::from_label("amd64_on_arm64"),
        Some(ImageEmulation::Amd64OnArm64)
    );
    assert!(ImageEmulation::between(("Linux", "amd64"), ("linux", "arm64")).is_err());
    assert_eq!(
        ImageEmulation::Amd64OnArm64.image_platform(),
        Some(("linux", "amd64"))
    );
}

#[tokio::test(flavor = "current_thread")]
async fn space_is_resampled_after_failed_preparation_before_next_admission() {
    let tasks = tasks();
    let root = tempfile::tempdir().unwrap();
    let state = FakeContainerState::new(FakeScript {
        faults: vec![FakeFault {
            task: "alpha".into(),
            op: FakeOperation::ImageBuild,
            times: 1,
        }],
        ..Default::default()
    });
    state.set_storage_readings(&[10000, 10000, 1]);
    let mut opts = options();
    opts.concurrency = 1;
    let error = prepare(&tasks, &opts, &root.path().join("images.jsonl"), &state)
        .await
        .unwrap_err();
    assert!(matches!(error.cause(), ImagesPoolError::Disk { .. }));
    assert!(
        matches!(&error.partial_outcomes()[0], TaskImageOutcome::Failed { task, stage, reason, .. } if task == "alpha" && stage == "build" && !reason.is_empty())
    );
    assert_eq!(
        state
            .log()
            .iter()
            .filter(|s| s.starts_with("image_build:"))
            .cloned()
            .collect::<Vec<_>>(),
        ["image_build:alpha"]
    );
}

#[tokio::test(flavor = "current_thread")]
async fn second_worker_reserves_inflight_scratch_and_preserves_admitted_success() {
    let tasks = tasks();
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("images.jsonl");
    let state = FakeContainerState::new(FakeScript::default());
    state.set_storage_readings(&[10000, 10000, 1]);
    let mut opts = options();
    opts.scratch_bytes = Some(600);
    let error = prepare(&tasks, &opts, &path, &state).await.unwrap_err();
    assert!(matches!(
        error,
        ImagesPoolError::Disk {
            required: 1300,
            remaining: 2,
            estimate_scope: "current admission batch (including admitted workers)",
            requirement_kind: "worker-launch watermark plus in-flight scratch",
            ..
        }
    ));
    assert_eq!(
        state
            .log()
            .iter()
            .filter(|s| s.starts_with("image_build:"))
            .cloned()
            .collect::<Vec<_>>(),
        ["image_build:alpha"]
    );
    let ledger = ImageLedger::read(&path, false).unwrap();
    assert!(
        ledger
            .entry_for(
                &tasks[0].manifest.lock_sha256,
                &tasks[0].manifest.normalized_package_digest,
                None
            )
            .is_some()
    );
    assert!(
        ledger
            .entry_for(
                &tasks[1].manifest.lock_sha256,
                &tasks[1].manifest.normalized_package_digest,
                None
            )
            .is_none()
    );
    assert_eq!(state.live_containers(), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn offline_missing_images_never_build_and_warm_verified_cache_reuses() {
    let tasks = tasks();
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("images.jsonl");
    let state = FakeContainerState::new(FakeScript::default());
    let mut opts = options();
    opts.offline = true;
    assert!(matches!(
        preflight_images(&tasks, &opts, &path, &LocalProvider::Fake(state.clone())).await,
        Err(ImagesPoolError::Offline { missing: 3 })
    ));
    assert!(!path.exists());
    assert!(state.log().is_empty());
    opts.offline = false;
    prepare(&tasks, &opts, &path, &state).await.unwrap();
    opts.offline = true;
    let probes_before = state.log().iter().filter(|s| *s == "image_storage").count();
    let proof = preflight_images(&tasks, &opts, &path, &LocalProvider::Fake(state.clone()))
        .await
        .unwrap();
    assert!(
        proof.storage.is_none(),
        "full reuse keeps the measurement out of the capacity decision"
    );
    let outcomes = prepare(&tasks, &opts, &path, &state).await.unwrap();
    assert_eq!(
        state.log().iter().filter(|s| *s == "image_storage").count(),
        probes_before + 2,
        "preflight and prepare each stage the probe helper on full reuse"
    );
    assert!(
        outcomes
            .iter()
            .all(|o| matches!(o, TaskImageOutcome::Reused { .. }))
    );
}

#[tokio::test(flavor = "current_thread")]
async fn hints_and_inflight_scratch_are_in_readonly_selected_capacity_preflight() {
    let tasks = tasks();
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("missing.jsonl");
    let state = FakeContainerState::new(FakeScript::default());
    let mut opts = options();
    opts.image_size_hints.insert(
        "alpha".into(),
        ImageSizeHint {
            logical_base_bytes_hint: 5000,
            kind: "synthetic_logical_hint".into(),
        },
    );
    let proof = preflight_images(&tasks, &opts, &path, &LocalProvider::Fake(state.clone()))
        .await
        .unwrap();
    assert_eq!(
        proof.required_bytes,
        opts.min_free_bytes
            + 5000
            + 2 * opts.estimated_image_bytes
            + 3 * opts.wrapper_bytes
            + 3 * opts.scratch_bytes.unwrap()
    );
    assert_eq!(proof.estimates[0].basis, "caller_hint");
    assert_eq!(
        proof.estimates[0].hint_kind.as_deref(),
        Some("synthetic_logical_hint")
    );
    assert_eq!(proof.estimates[0].bytes, 5000 + opts.wrapper_bytes);
    assert!(!path.exists());
    assert!(!state.log().iter().any(|s| s.starts_with("image_build:")));
}

#[tokio::test(flavor = "current_thread")]
async fn registry_retries_are_shared_and_rows_preserve_serial_order() {
    let tasks = tasks();
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("images.jsonl");
    let state = FakeContainerState::new(FakeScript {
        faults: vec![FakeFault {
            task: "alpha".into(),
            op: FakeOperation::ImageRateLimit,
            times: 1,
        }],
        registry_retry_after_seconds: Some(0),
        ..Default::default()
    });
    let opts = options();
    let outcomes = prepare(&tasks, &opts, &path, &state).await.unwrap();
    assert!(
        outcomes
            .iter()
            .all(|o| matches!(o, TaskImageOutcome::Prepared { .. }))
    );
    let rows: Vec<serde_json::Value> = std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    assert_eq!(
        rows.iter()
            .map(|r| r["task"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["alpha", "beta", "gamma"]
    );
    assert_eq!(
        state
            .log()
            .iter()
            .filter(|s| *s == "image_build:alpha")
            .count(),
        2
    );
    assert_eq!(
        state
            .log()
            .iter()
            .filter(|s| *s == "image_build:beta")
            .count(),
        1
    );
}

#[tokio::test(flavor = "current_thread")]
async fn pre_cancelled_shutdown_launches_nothing_and_keeps_the_ledger_empty() {
    let tasks = tasks();
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("images.jsonl");
    let state = FakeContainerState::new(FakeScript::default());
    let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
    cancellation.cancel();
    let mut opts = options();
    opts.cancellation = Some(cancellation);
    let error = prepare(&tasks, &opts, &path, &state).await.unwrap_err();
    assert!(
        matches!(error.cause(), ImagesPoolError::Shutdown),
        "{error}"
    );
    assert!(error.partial_outcomes().is_empty());
    assert!(!state.log().iter().any(|s| s.starts_with("image_build:")));
    assert_eq!(state.live_containers(), 0);
    assert!(std::fs::read_to_string(&path).unwrap().is_empty());
}

/// Owner-thread cancellation observed at the first durable outcome: the next
/// batch launches nothing, and the settled failure and success survive as
/// partial outcomes behind the E-STOP cause.
#[tokio::test(flavor = "current_thread")]
async fn shutdown_between_batches_keeps_settled_rows_and_stops_new_launches() {
    let tasks = tasks();
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("images.jsonl");
    let state = FakeContainerState::new(FakeScript {
        faults: vec![FakeFault {
            task: "alpha".into(),
            op: FakeOperation::ImageBuild,
            times: 1,
        }],
        ..Default::default()
    });
    let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
    struct CancelOnFirstPrepared {
        cancellation: aiperf_core::clock::cancellation::RunCancellation,
    }
    impl ImagesProgress for CancelOnFirstPrepared {
        fn update(&self, event: &ImagesProgressEvent) {
            if event.prepared > 0 {
                self.cancellation.cancel();
            }
        }
    }
    let mut opts = options();
    opts.concurrency = 2;
    opts.cancellation = Some(cancellation.clone());
    opts.progress = Some(Arc::new(CancelOnFirstPrepared { cancellation }));
    let error = prepare(&tasks, &opts, &path, &state).await.unwrap_err();
    assert!(
        matches!(error.cause(), ImagesPoolError::Shutdown),
        "{error}"
    );
    let partial = error.partial_outcomes();
    assert!(
        partial.iter().any(
            |outcome| matches!(outcome, TaskImageOutcome::Failed { task, .. } if task == "alpha")
        ),
        "{partial:?}"
    );
    assert!(
        partial.iter().any(
            |outcome| matches!(outcome, TaskImageOutcome::Prepared { task, .. } if task == "beta")
        ),
        "{partial:?}"
    );
    let mut builds: Vec<_> = state
        .log()
        .iter()
        .filter(|s| s.starts_with("image_build:"))
        .cloned()
        .collect();
    builds.sort_unstable();
    assert_eq!(builds, ["image_build:alpha", "image_build:beta"]);
    let ledger = ImageLedger::read(&path, false).unwrap();
    assert!(
        ledger
            .entry_for(
                &tasks[1].manifest.lock_sha256,
                &tasks[1].manifest.normalized_package_digest,
                None
            )
            .is_some()
    );
    assert!(
        ledger
            .entry_for(
                &tasks[0].manifest.lock_sha256,
                &tasks[0].manifest.normalized_package_digest,
                None
            )
            .is_none()
    );
    assert!(
        ledger
            .entry_for(
                &tasks[2].manifest.lock_sha256,
                &tasks[2].manifest.normalized_package_digest,
                None
            )
            .is_none()
    );
    assert_eq!(state.live_containers(), 0);
}

/// L5: with no Retry-After exposed, the owner schedules the default
/// 4·2^round backoff on the injected clock — never a hidden RealClock — so a
/// virtual factory proves the exact 4 s/8 s sequence with zero wall time.
#[tokio::test(flavor = "current_thread")]
async fn default_registry_backoff_schedule_runs_on_the_injected_virtual_clock() {
    use std::cell::Cell;
    struct VirtualClock {
        now: Cell<i64>,
        advances: Arc<Mutex<Vec<i64>>>,
    }
    impl Clock for VirtualClock {
        fn now_ns(&self) -> i64 {
            self.now.get()
        }
        fn sleep(
            self: Rc<Self>,
            duration_ns: i64,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()>>> {
            self.now.set(self.now.get() + duration_ns);
            self.advances.lock().unwrap().push(duration_ns);
            Box::pin(async {})
        }
        fn is_virtual(&self) -> bool {
            true
        }

        fn drive(
            self: std::rc::Rc<Self>,
            body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
        ) -> aiperf_core::clock::RunOutcome {
            aiperf_core::clock::drive_local(body)
        }
    }

    let advances = Arc::new(Mutex::new(Vec::new()));
    let factory_log = advances.clone();
    let tasks = tasks();
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("images.jsonl");
    let state = FakeContainerState::new(FakeScript {
        faults: vec![FakeFault {
            task: "alpha".into(),
            op: FakeOperation::ImageRateLimit,
            times: 3,
        }],
        // No hint exposed: the default 4·2^round schedule applies.
        registry_retry_after_seconds: None,
        ..Default::default()
    });
    let backoffs = Arc::new(Mutex::new(Vec::new()));
    struct BackoffObserver {
        seen: Arc<Mutex<Vec<Option<u64>>>>,
    }
    impl ImagesProgress for BackoffObserver {
        fn update(&self, event: &ImagesProgressEvent) {
            self.seen
                .lock()
                .unwrap()
                .push(event.registry_backoff_seconds);
        }
    }
    let mut opts = options();
    opts.concurrency = 1;
    opts.clock_factory = Some(Arc::new(move || {
        Rc::new(VirtualClock {
            now: Cell::new(0),
            advances: factory_log.clone(),
        }) as Rc<dyn Clock>
    }));
    opts.progress = Some(Arc::new(BackoffObserver {
        seen: backoffs.clone(),
    }));
    let error = prepare(&tasks, &opts, &path, &state).await.unwrap_err();
    assert!(
        matches!(error.cause(), ImagesPoolError::RegistryRateLimited),
        "{error}"
    );
    let observed: Vec<u64> = backoffs.lock().unwrap().iter().flatten().copied().collect();
    assert_eq!(observed, [4, 8], "the default schedule is 4 s then 8 s");
    let advances = advances.lock().unwrap();
    assert!(
        advances.iter().all(|&ns| ns == 1_000_000_000),
        "shutdown-responsive backoff sleeps in 1 s slices: {advances:?}"
    );
    assert_eq!(
        advances.iter().sum::<i64>(),
        12_000_000_000,
        "the injected clock advanced exactly the 4 s + 8 s schedule"
    );
    assert!(
        error.partial_outcomes().iter().any(
            |outcome| matches!(outcome, TaskImageOutcome::Failed { task, stage, .. } if task == "alpha" && stage == "registry")
        )
    );
    assert_eq!(
        state
            .log()
            .iter()
            .filter(|s| *s == "image_build:alpha")
            .count(),
        3
    );
    assert!(!state.log().iter().any(|s| *s == "image_build:beta"));
}

#[tokio::test(flavor = "current_thread")]
async fn excessive_retry_after_refuses_without_losing_successes_for_resume() {
    let tasks = tasks();
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("images.jsonl");
    let state = FakeContainerState::new(FakeScript {
        faults: vec![FakeFault {
            task: "alpha".into(),
            op: FakeOperation::ImageRateLimit,
            times: 1,
        }],
        registry_retry_after_seconds: Some(121),
        ..Default::default()
    });
    let opts = options();
    let error = prepare(&tasks, &opts, &path, &state).await.unwrap_err();
    assert!(matches!(
        error.cause(),
        ImagesPoolError::RegistryRateLimited
    ));
    assert!(error.partial_outcomes().iter().any(|outcome| matches!(outcome, TaskImageOutcome::Failed { task, stage, .. } if task == "alpha" && stage == "registry")));
    let ledger = ImageLedger::read(&path, false).unwrap();
    assert!(
        ledger
            .entry_for(
                &tasks[0].manifest.lock_sha256,
                &tasks[0].manifest.normalized_package_digest,
                None
            )
            .is_none()
    );
    assert!(
        ledger
            .entry_for(
                &tasks[1].manifest.lock_sha256,
                &tasks[1].manifest.normalized_package_digest,
                None
            )
            .is_some()
    );
    let outcomes = prepare(&tasks, &opts, &path, &state).await.unwrap();
    assert!(matches!(outcomes[0], TaskImageOutcome::Prepared { .. }));
    assert!(matches!(outcomes[1], TaskImageOutcome::Reused { .. }));
}

fn task(name: &str) -> BoundHarborTask {
    let root = super::trial::scratch::tempdir();
    let digest = aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(name.as_bytes());
    BoundHarborTask::synthetic(
        TaskManifest {
            name: name.to_owned(),
            ordinal: 0,
            dataset_name: "d".to_owned(),
            lock_sha256: "lock".to_owned(),
            selection_sha256: "2".repeat(64),
            harbor_sha256: "3".repeat(64),
            source_digest: digest.clone(),
            normalized_package_digest: digest,
            workdir: "/testbed".to_owned(),
            user: None,
            verifier_user: None,
            environment: BTreeMap::new(),
            verifier_environment: BTreeMap::new(),
            resources: None,
            agent_timeout: None,
            verifier_timeout: None,
            agent_network: crate::model::wire::policy::PhaseNetwork::NoNetwork,
            verifier_network: crate::model::wire::policy::PhaseNetwork::NoNetwork,
        },
        "x",
        root,
    )
}
