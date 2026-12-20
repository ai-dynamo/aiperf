// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real daemon correctness proof, not a throughput benchmark: an artificial facts
//! delay makes container overlap observable. Only UUID-scoped fixture tags are removed.

use super::docker_tests::docker_provider;
use aiperf_core::clock::RealClock;
use aiperf_eval::execution::contracts::execution::DockerRuntime;
use aiperf_eval::runs::trial::images::ledger::ImageLedger;
use aiperf_eval::runs::trial::images::pool::ImagesPoolError;
use aiperf_eval::runs::trial::images::{ImagesOptions, TaskImageOutcome, images_command, ledger};
use std::process::Command;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::{collections::BTreeSet, time::Duration};

struct OwnedImages(Vec<String>);
impl Drop for OwnedImages {
    fn drop(&mut self) {
        for tag in &self.0 {
            let _ = Command::new("docker")
                .args(["image", "rm", "--no-prune", tag])
                .output();
        }
    }
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "requires a real Linux amd64 Docker daemon and public Alpine package egress"]
async fn real_docker_two_preparations_overlap_and_warm_ledger_reuses() {
    let nonce = uuid::Uuid::new_v4().simple().to_string();
    let tasks: Vec<_> = (0..2).map(|i| {
        let dockerfile = format!("{}\nRUN printf '#!/bin/sh\\nsleep 0.1\\nexec /bin/df \"$@\"\\n' > /usr/local/bin/df && chmod 755 /usr/local/bin/df\nRUN echo {nonce}-{i} > /fixture-identity\n", super::docker_tests::LEAKY_DOCKERFILE);
        super::docker_tests::task_from(&format!("hs6-{nonce}-{i}"), &dockerfile, "/testbed")
    }).collect();
    let built: Vec<_> = tasks
        .iter()
        .map(|t| {
            format!(
                "aiperf-eval-task:{}",
                &t.manifest.normalized_package_digest.bare_hex()[..16]
            )
        })
        .collect();
    let _cleanup = OwnedImages(built.clone());
    let stop = Arc::new(AtomicBool::new(false));
    let witness_stop = stop.clone();
    let witness = std::thread::spawn(move || {
        let mut maximum = 0;
        while !witness_stop.load(Ordering::Acquire) {
            let mut ids = BTreeSet::new();
            for tag in &built {
                let output = Command::new("docker")
                    .args([
                        "ps",
                        "--filter",
                        &format!("ancestor={tag}"),
                        "--format",
                        "{{.ID}}",
                    ])
                    .output()
                    .unwrap();
                assert!(output.status.success());
                ids.extend(
                    String::from_utf8(output.stdout)
                        .unwrap()
                        .lines()
                        .map(str::to_owned),
                );
            }
            maximum = maximum.max(ids.len());
            std::thread::sleep(Duration::from_millis(50));
        }
        maximum
    });
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("images.jsonl");
    let opts = ImagesOptions {
        concurrency: 2,
        ..Default::default()
    };
    let result = tokio::task::LocalSet::new()
        .run_until(images_command(
            &tasks,
            opts.clone(),
            &path,
            &docker_provider(),
        ))
        .await;
    stop.store(true, Ordering::Release);
    let maximum = witness.join().unwrap();
    let outcomes = result.unwrap();
    assert!(
        outcomes
            .iter()
            .all(|o| matches!(o, TaskImageOutcome::Prepared { .. })),
        "{outcomes:?}"
    );
    assert!(
        maximum >= 2,
        "two independently running preparation containers must overlap; observed {maximum}"
    );
    let bytes = std::fs::read(&path).unwrap();
    let outcomes = tokio::task::LocalSet::new()
        .run_until(images_command(&tasks, opts, &path, &docker_provider()))
        .await
        .unwrap();
    assert!(
        outcomes
            .iter()
            .all(|o| matches!(o, TaskImageOutcome::Reused { .. }))
    );
    assert_eq!(bytes, std::fs::read(&path).unwrap());
    let ledger = ImageLedger::read(&path, false).unwrap();
    for task in &tasks {
        let entry = ledger
            .entry_for(
                &task.manifest.lock_sha256,
                &task.manifest.normalized_package_digest,
                None,
            )
            .unwrap();
        assert_eq!(entry.image_id, entry.built_image_id);
        let digest = ledger::entry_digest(entry).unwrap();
        let receipt = path.with_file_name(format!("images.jsonl.provenance-{digest}.json"));
        let value: serde_json::Value =
            serde_json::from_slice(&std::fs::read(receipt).unwrap()).unwrap();
        assert_eq!(value["entry_sha256"], digest);
        assert_eq!(value["image_id"], entry.image_id);
    }
    eprintln!(
        "HS-6 real-Docker correctness: concurrent preparations={maximum}; two unmodified images; warm ledger byte-identical; artificial delay; co-tenancy=true, quiet=false; no performance claim"
    );
}

/// On the real runtime, a pre-fired shutdown must surface as E-STOP, not
/// the misleading E-DOCKER "daemon did not answer" the platform probe's error
/// mapping would otherwise produce.
#[tokio::test(flavor = "current_thread")]
#[ignore = "requires a real Linux amd64 Docker daemon"]
async fn pre_cancelled_shutdown_reports_e_stop_not_e_docker() {
    let nonce = uuid::Uuid::new_v4().simple().to_string();
    let dockerfile = format!(
        "{}\nRUN echo {nonce} > /fixture-identity\n",
        super::docker_tests::LEAKY_DOCKERFILE
    );
    let task =
        super::docker_tests::task_from(&format!("hs6-stop-early-{nonce}"), &dockerfile, "/testbed");
    let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
    cancellation.cancel();
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("images.jsonl");
    let opts = ImagesOptions {
        cancellation: Some(cancellation),
        ..Default::default()
    };
    let started = std::time::Instant::now();
    let error = tokio::task::LocalSet::new()
        .run_until(images_command(&[task], opts, &path, &docker_provider()))
        .await
        .expect_err("a pre-fired shutdown refuses preparation");
    let pool = error
        .downcast_ref::<ImagesPoolError>()
        .expect("pool-classified error");
    assert!(
        matches!(pool.cause(), ImagesPoolError::Shutdown),
        "expected E-STOP, never a daemon-blaming E-DOCKER: {error}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(30),
        "a pre-fired shutdown returns promptly: {:?}",
        started.elapsed()
    );
    let ledger = std::fs::read_to_string(&path).unwrap_or_default();
    assert_eq!(ledger.lines().count(), 0, "no ledger rows on shutdown");
}

/// On the real daemon, a resident base is shared, not a new allocation.
/// The watermark is computed so the strict sum that counts the resident 2 GiB
/// base per member would refuse, while only allowances plus scratch fit.
#[tokio::test(flavor = "current_thread")]
#[ignore = "requires a real Linux amd64 Docker daemon"]
async fn real_docker_resident_base_does_not_count_as_new_allocation() {
    let nonce = uuid::Uuid::new_v4().simple().to_string();
    let base_tag = format!("aiperf-hs6-resident-base:{nonce}");
    let fixture = tempfile::tempdir().unwrap();
    // A sparse 2 GiB payload: the image's logical size counts every byte.
    let payload = fixture.path().join("payload.bin");
    std::process::Command::new("truncate")
        .args(["-s", "2G"])
        .arg(&payload)
        .status()
        .unwrap()
        .success()
        .then_some(())
        .expect("truncate payload");
    std::fs::write(
        fixture.path().join("Dockerfile.base"),
        format!(
            "{}\nCOPY payload.bin /payload.bin\n",
            super::docker_tests::LEAKY_DOCKERFILE
        ),
    )
    .unwrap();
    let output = std::process::Command::new("docker")
        .args(["build", "--quiet", "-t", &base_tag, "-f"])
        .arg(fixture.path().join("Dockerfile.base"))
        .arg(fixture.path())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let runtime =
        aiperf_eval::docker::DockerCliRuntime::agent_environment_runtime(RealClock::new());
    let base_facts = runtime
        .inspect_image_facts(&base_tag, Duration::from_secs(30))
        .expect("resident base inspects");
    let base_bytes = base_facts.size_bytes();
    assert!(base_bytes > 1_500_000_000, "resident base is large");
    let tasks: Vec<_> = (0..2)
        .map(|i| {
            let dockerfile = format!("FROM {base_tag}\nRUN echo {nonce}-{i} > /fixture-identity\n");
            super::docker_tests::task_from(
                &format!("hs6-resident-{nonce}-{i}"),
                &dockerfile,
                "/testbed",
            )
        })
        .collect();
    let _cleanup = OwnedImages(
        tasks
            .iter()
            .map(|t| {
                format!(
                    "aiperf-eval-task:{}",
                    &t.manifest.normalized_package_digest.bare_hex()[..16]
                )
            })
            .chain([base_tag.clone()])
            .collect(),
    );
    let storage = runtime
        .image_storage(Duration::from_secs(120), false)
        .expect("storage probe");
    // The strict no-sharing sum counts the resident base per member and would
    // refuse:  W + 2*(base + 64 MB) + 2*base  >  free.
    // Admission counts only allowances + scratch and must pass:
    //          W + 2*(64 MB) + 2*base       <=  free.
    let watermark = storage
        .available_bytes
        .saturating_sub(5u64 * 1024 * 1024 * 1024);
    assert!(
        watermark + 2 * (base_bytes + 64_000_000) + 2 * base_bytes > storage.available_bytes,
        "the fixture must be refusal-shaped under the strict no-sharing sum"
    );
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("images.jsonl");
    let opts = ImagesOptions {
        min_free_bytes: watermark,
        concurrency: 2,
        ..Default::default()
    };
    let outcomes = tokio::task::LocalSet::new()
        .run_until(images_command(&tasks, opts, &path, &docker_provider()))
        .await
        .expect("resident bases must not refuse up front");
    assert!(
        outcomes
            .iter()
            .all(|outcome| matches!(outcome, TaskImageOutcome::Prepared { .. })),
        "{outcomes:?}"
    );
    eprintln!(
        "HS-6 real-Docker resident-base admission: base={base_bytes}B resident, watermark={watermark}B, 2 members prepared, no up-front E-DISK; co-tenancy=true, quiet=false"
    );
}

/// SIGTERM leak pin: with the
/// operator-shutdown source fired while two preparation containers are Up in
/// their slowed probe phase, the pool cancels the bounded pumps, drains and
/// sweeps both workers' run-labelled containers, writes no ledger rows, and
/// returns E-STOP promptly — never waiting out the 30-minute stage deadlines.
#[tokio::test(flavor = "current_thread")]
#[ignore = "requires a real Linux amd64 Docker daemon and public Alpine package egress"]
async fn real_docker_shutdown_cancels_pumps_and_sweeps_owned_containers() {
    let nonce = uuid::Uuid::new_v4().simple().to_string();
    let tasks: Vec<_> = (0..2).map(|i| {
        // The df shim slows the in-container facts call so the preparation
        // container stays Up long enough for the shutdown to land mid-probe.
        let dockerfile = format!("{}\nRUN printf '#!/bin/sh\\nsleep 30\\nexec /bin/df \"$@\"\\n' > /usr/local/bin/df && chmod 755 /usr/local/bin/df\nRUN echo {nonce}-{i} > /fixture-identity\n", super::docker_tests::LEAKY_DOCKERFILE);
        super::docker_tests::task_from(&format!("hs6-stop-{nonce}-{i}"), &dockerfile, "/testbed")
    }).collect();
    let _cleanup = OwnedImages(
        tasks
            .iter()
            .map(|t| {
                format!(
                    "aiperf-eval-task:{}",
                    &t.manifest.normalized_package_digest.bare_hex()[..16]
                )
            })
            .collect(),
    );
    let labelled = || {
        let output = Command::new("docker")
            .args([
                "ps",
                "-a",
                "--filter",
                "label=aiperf.agent.environment.run",
                "--format",
                "{{.ID}}",
            ])
            .output()
            .unwrap();
        assert!(output.status.success());
        String::from_utf8(output.stdout)
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect::<BTreeSet<_>>()
    };
    let baseline = labelled();
    let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
    let witness_cancel = cancellation.clone();
    let witness_baseline = baseline.clone();
    let witness = std::thread::spawn(move || {
        let mut maximum = 0;
        let mut fired_at = None;
        // 50 ms polls for at most six minutes; exits once the cancelled run's
        // containers have drained back to the pre-run set.
        for _ in 0..7_200 {
            let new = labelled().difference(&witness_baseline).count();
            maximum = maximum.max(new);
            if fired_at.is_none() && new >= 1 {
                witness_cancel.cancel();
                fired_at = Some(std::time::Instant::now());
            }
            if fired_at.is_some() && new == 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        (maximum, fired_at)
    });
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("images.jsonl");
    let opts = ImagesOptions {
        concurrency: 2,
        cancellation: Some(cancellation),
        ..Default::default()
    };
    let result = tokio::task::LocalSet::new()
        .run_until(images_command(&tasks, opts, &path, &docker_provider()))
        .await;
    let returned_at = std::time::Instant::now();
    let (maximum, fired_at) = witness.join().unwrap();
    let error = result.expect_err("a cancelled preparation must not succeed");
    let pool = error
        .downcast_ref::<ImagesPoolError>()
        .expect("pool-classified error");
    assert!(matches!(pool.cause(), ImagesPoolError::Shutdown), "{error}");
    let fired_at = fired_at.expect("the witness cancelled mid-preparation");
    let cancel_to_return = returned_at - fired_at;
    assert!(
        maximum >= 1,
        "the witness observed a live owned preparation container before cancelling"
    );
    assert!(
        cancel_to_return < Duration::from_secs(120),
        "shutdown returned {cancel_to_return:?} after the signal; the 30-minute stage deadlines must never apply"
    );
    let drained = labelled();
    assert_eq!(
        drained, baseline,
        "no admitted worker's container survives the shutdown sweep"
    );
    let ledger = std::fs::read_to_string(&path).unwrap_or_default();
    assert_eq!(
        ledger.lines().count(),
        0,
        "cancelled members append no rows"
    );
    eprintln!(
        "HS-6 real-Docker shutdown: cancel fired with {maximum} owned container(s) Up; E-STOP returned {cancel_to_return:?} later; zero owned containers remain; no ledger rows; co-tenancy=true, quiet=false"
    );
}
