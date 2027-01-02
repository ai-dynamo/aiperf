// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Collision and concurrency coverage for the staged-file names every atomic
//! publication in this crate uses.
//!
//! Staging names are `<pid>-<ordinal>` identities created exclusively, so a
//! name another writer already holds (a crashed same-pid writer, another
//! container on the shared volume) must be skipped, never overwritten, and
//! concurrent publishers of one target must each win a distinct staged file.

use std::fs;
use std::path::Path;
#[cfg(unix)]
use std::sync::{Arc, Barrier};

use aiperf_core::fsio::staging_name::{force_ordinals_from, is_staging_name, staging_name};

#[cfg(unix)]
use crate::results_layout::layout::run_dir;
use crate::results_layout::layout::write_latest;
#[cfg(unix)]
use crate::results_layout::markers::fenced_mark_ready_marker_cancelled;
use crate::results_layout::markers::{
    READY_MARKER_NAME, ReadyMarkerOptions, mark_ready_marker_cancelled, write_ready_marker,
};
use crate::results_layout::sweep::{ChildrenManifest, SweepChild, write_children_manifest};

const FOREIGN: &[u8] = b"foreign staged bytes";
/// Where the forced ordinal sequence starts; any value works because the
/// override replaces the process-wide counter for this thread only.
const START: u64 = 5_000;
/// Foreign names each staged publication must skip before it wins a free one.
const COLLISIONS: u64 = 3;

fn occupy(directory: &Path, stem: &str, from: u64) {
    fs::create_dir_all(directory).unwrap();
    for ordinal in from..from + COLLISIONS {
        fs::write(
            directory.join(staging_name(stem, std::process::id(), ordinal)),
            FOREIGN,
        )
        .unwrap();
    }
}

/// Exactly the foreign names remain: none overwritten, none leaked, and the
/// winner of the collision was renamed into place.
fn assert_only_foreign_staged_names(directory: &Path, stem: &str, from: u64) {
    let mut found = Vec::new();
    for entry in fs::read_dir(directory).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name().into_string().unwrap();
        if is_staging_name(&name, stem) {
            assert_eq!(fs::read(entry.path()).unwrap(), FOREIGN, "{name}");
            found.push(name);
        }
    }
    found.sort();
    let mut expected: Vec<_> = (from..from + COLLISIONS)
        .map(|ordinal| staging_name(stem, std::process::id(), ordinal))
        .collect();
    expected.sort();
    assert_eq!(found, expected, "{stem}");
}

/// Run `publish` with this thread's staging ordinals forced to [`START`] and
/// `COLLISIONS` foreign names occupying each stage's first candidates, where
/// `stages` lists the `(directory, stem)` of every staged file `publish`
/// creates, in order. A stage skips its occupied ordinals and claims the next,
/// so the next unclaimed ordinal proves every collision really happened.
fn with_collisions<R>(stages: &[(&Path, &str)], publish: impl FnOnce() -> R) -> R {
    let mut from = START;
    for (directory, stem) in stages {
        occupy(directory, stem, from);
        from += COLLISIONS + 1;
    }
    let forced = force_ordinals_from(START);
    let result = publish();
    assert_eq!(
        forced.next_ordinal(),
        from,
        "every occupied name must be tried before a free one is claimed"
    );
    let mut from = START;
    for (directory, stem) in stages {
        assert_only_foreign_staged_names(directory, stem, from);
        from += COLLISIONS + 1;
    }
    result
}

fn manifest(epoch: &str) -> ChildrenManifest {
    ChildrenManifest {
        sweep_run_epoch: epoch.to_owned(),
        children: vec![SweepChild {
            namespace: "bench".to_owned(),
            name: "child-0".to_owned(),
            variation_index: 0,
            variation_label: "concurrency=8".to_owned(),
            variation_values: "8".to_owned(),
            trial_index: None,
            child_run_epoch: "1714069500".to_owned(),
        }],
    }
}

#[test]
fn latest_pointer_skips_foreign_staged_names() {
    let base = tempfile::tempdir().unwrap();
    let job = base.path().join("bench").join("job");
    with_collisions(&[(&job, "latest.txt")], || {
        write_latest(base.path(), "bench", "job", "1714069323").unwrap();
    });
    assert_eq!(fs::read(job.join("latest.txt")).unwrap(), b"1714069323");
}

// Concurrent renames onto one target are only specified on Unix; Windows can
// refuse a rename over a file another handle is replacing.
#[cfg(unix)]
#[test]
fn concurrent_latest_writers_leave_one_complete_pointer_and_no_staged_files() {
    const WRITERS: usize = 8;
    let base = tempfile::tempdir().unwrap();
    let barrier = Arc::new(Barrier::new(WRITERS));
    std::thread::scope(|scope| {
        for writer in 0..WRITERS {
            let barrier = Arc::clone(&barrier);
            let base = base.path();
            scope.spawn(move || {
                barrier.wait();
                for round in 0..16 {
                    // Strictly increasing per writer so the rollback guard never
                    // turns a write into a no-op; writers still race on staging.
                    let epoch = format!("1714069323{:06}", writer * 100 + round);
                    write_latest(base, "bench", "job", &epoch).unwrap();
                }
            });
        }
    });
    let job = base.path().join("bench").join("job");
    let pointer = fs::read_to_string(job.join("latest.txt")).unwrap();
    assert!(
        crate::results_layout::epoch::is_epoch_key(&pointer),
        "{pointer}"
    );
    let leftovers: Vec<_> = fs::read_dir(&job)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| name != "latest.txt")
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
}

#[test]
fn sweep_archive_skips_foreign_staged_names() {
    let base = tempfile::tempdir().unwrap();
    let epoch = "1714069323";
    let target =
        crate::results_layout::layout::sweep_epoch_dir(base.path(), "bench", "satsweep", epoch);
    with_collisions(&[(&target, "children.json")], || {
        write_children_manifest(base.path(), "bench", "satsweep", epoch, &manifest(epoch)).unwrap();
    });
    let written: ChildrenManifest =
        serde_json::from_slice(&fs::read(target.join("children.json")).unwrap()).unwrap();
    assert_eq!(written, manifest(epoch));
}

#[test]
fn ready_processing_and_intent_markers_skip_foreign_staged_names() {
    // The path-based cancellation intent needs an epoch-named run directory.
    let job = tempfile::tempdir().unwrap();
    let run = job.path().join("1714069323");
    let intent_stem = format!(
        "{}1714069323.json",
        crate::results_layout::markers::CANCEL_INTENT_PREFIX
    );
    let processing = crate::results_layout::markers::PROCESSING_MARKER_NAME;

    with_collisions(&[(&run, processing)], || {
        crate::results_layout::markers::write_processing_marker(&run).unwrap();
    });
    assert!(run.join(processing).exists());

    with_collisions(&[(&run, READY_MARKER_NAME)], || {
        write_ready_marker(&run, &ReadyMarkerOptions::default()).unwrap();
    });
    let ready: serde_json::Value =
        serde_json::from_slice(&fs::read(run.join(READY_MARKER_NAME)).unwrap()).unwrap();
    assert_eq!(ready["ready"], true);
    assert!(!run.join(processing).exists());

    // Cancellation stages the intent first, then the rewritten ready marker.
    // The foreign ready-marker names from the previous window are still there,
    // so rewrite the occupancy at this window's ordinals.
    for entry in fs::read_dir(&run).unwrap() {
        let entry = entry.unwrap();
        if is_staging_name(entry.file_name().to_str().unwrap(), READY_MARKER_NAME) {
            fs::remove_file(entry.path()).unwrap();
        }
    }
    let updated = with_collisions(
        &[(job.path(), &intent_stem), (&run, READY_MARKER_NAME)],
        || mark_ready_marker_cancelled(&run).unwrap(),
    );
    assert!(updated);
    let cancelled: serde_json::Value =
        serde_json::from_slice(&fs::read(run.join(READY_MARKER_NAME)).unwrap()).unwrap();
    assert_eq!(cancelled["was_cancelled"], true);
    assert!(crate::results_layout::markers::has_cancel_intent(&run).unwrap());
}

#[cfg(unix)]
#[test]
fn fenced_cancellation_skips_foreign_staged_names_in_pinned_directories() {
    let base = tempfile::tempdir().unwrap();
    let epoch = "1714069323";
    let run = run_dir(base.path(), "bench", "job", epoch);
    let job = run.parent().unwrap().to_path_buf();
    let intent_stem = format!(
        "{}{epoch}.json",
        crate::results_layout::markers::CANCEL_INTENT_PREFIX
    );
    fs::create_dir_all(&run).unwrap();
    write_ready_marker(&run, &ReadyMarkerOptions::default()).unwrap();

    // Descriptor-relative staging: the intent in the pinned job directory, then
    // the rewritten ready marker in the pinned run directory.
    let updated = with_collisions(&[(&job, &intent_stem), (&run, READY_MARKER_NAME)], || {
        fenced_mark_ready_marker_cancelled(base.path(), "bench", "job", epoch).unwrap()
    });
    assert_eq!(updated, Some(true));
    let cancelled: serde_json::Value =
        serde_json::from_slice(&fs::read(run.join(READY_MARKER_NAME)).unwrap()).unwrap();
    assert_eq!(cancelled["was_cancelled"], true);
    assert_eq!(
        crate::results_layout::markers::fenced_has_cancel_intent(
            base.path(),
            "bench",
            "job",
            epoch
        )
        .unwrap(),
        Some(true)
    );
}

#[cfg(unix)]
#[test]
fn concurrent_fenced_cancellations_each_stage_privately() {
    const CANCELLERS: usize = 6;
    let base = tempfile::tempdir().unwrap();
    let epoch = "1714069323";
    let run = run_dir(base.path(), "bench", "job", epoch);
    fs::create_dir_all(&run).unwrap();
    write_ready_marker(&run, &ReadyMarkerOptions::default()).unwrap();
    let barrier = Arc::new(Barrier::new(CANCELLERS));
    std::thread::scope(|scope| {
        for _ in 0..CANCELLERS {
            let barrier = Arc::clone(&barrier);
            let base = base.path();
            scope.spawn(move || {
                barrier.wait();
                for _ in 0..8 {
                    assert_eq!(
                        fenced_mark_ready_marker_cancelled(base, "bench", "job", epoch).unwrap(),
                        Some(true)
                    );
                }
            });
        }
    });
    let cancelled: serde_json::Value =
        serde_json::from_slice(&fs::read(run.join(READY_MARKER_NAME)).unwrap()).unwrap();
    assert_eq!(cancelled["was_cancelled"], true);
    let staged: Vec<_> = fs::read_dir(&run)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| is_staging_name(name, READY_MARKER_NAME))
        .collect();
    assert!(staged.is_empty(), "{staged:?}");
}
