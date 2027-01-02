// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native per-repository lock publication and timeout proofs.

use crate::tokenizers_integration::hub_lock_fixture::{
    HeldLock, cleanup_lock_files, lock_directory, lock_name,
};
use aiperf_core::tokenizers::download_with_lock_parameterized;
use std::{path::PathBuf, time::Duration};

/// Waiter adopts result from done marker without calling download: lock held
/// on one thread, another waits, lock-holder writes the resolved directory
/// path into the marker and releases, waiter reads the path and returns it
/// directly — no network call and no download closure invocation.
#[test]
fn waiter_adopts_cached_result_after_done_marker() {
    let home = tempfile::tempdir().expect("isolated HF cache");
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::waiter_adopts_cached_result_after_done_marker"
        ),
        &[(
            "HF_HOME",
            Some(home.path().to_str().expect("UTF-8 fixture path")),
        )],
    ) {
        return;
    }
    let repo = "aiperf-test-coord-adopt";
    cleanup_lock_files(repo);

    let counter = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));

    let adopted_dir = tempfile::tempdir().unwrap();
    let adopted_path = adopted_dir.path().to_path_buf();
    let marker_value = adopted_path.clone();

    // Hold the lock on a separate thread.
    let lock_repo = repo.to_string();
    let hold_lock = std::sync::Arc::new(std::sync::Barrier::new(2));
    let marker_written = std::sync::Arc::new(std::sync::Barrier::new(2));
    let c = counter.clone();
    let h = hold_lock.clone();
    let m = marker_written.clone();
    let (waiting_tx, waiting_rx) = std::sync::mpsc::channel();
    let holder = std::thread::spawn(move || {
        let guard = HeldLock::acquire(&lock_repo);
        h.wait();
        c.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let marker_path = lock_directory().join(format!("{}.done", lock_name(&lock_repo)));
        // Publish atomically: with a plain create+write the waiter's poll
        // can land between the two syscalls, read an empty marker, and take
        // the malformed-marker download fallback this test asserts never
        // runs.
        let staging_path = PathBuf::from(format!("{}.staging", marker_path.display()));
        if let Ok(mut f) = std::fs::File::create(&staging_path) {
            use std::io::Write;
            // Versioned marker: an adopted directory without a model config
            // is published as `absent`.
            writeln!(f, "v2 absent {}", marker_value.display()).ok();
            std::fs::rename(&staging_path, &marker_path).ok();
        }
        waiting_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("the peer must observe the live holder before release");
        // Publication becomes adoptable when the refresh owner releases its
        // lock; a marker written while the lock is held is still in flight.
        drop(guard);
        m.wait();
    });

    hold_lock.wait();
    let result = download_with_lock_parameterized(
        repo,
        || {
            counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(PathBuf::from("/mock/never-called"))
        },
        2000,
        100,
        || waiting_tx.send(()).unwrap(),
    )
    .expect("waiter adopts holder result");

    marker_written.wait();
    holder.join().unwrap();

    // Counter is 1: only the holder incremented it. The waiter read the
    // path from the done marker directly, never calling the download closure.
    assert_eq!(counter.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert_eq!(result, adopted_path);
    cleanup_lock_files(repo);
}

/// A stale unversioned marker must not release peers
/// while the holder refreshes the cache: the waiter keeps polling and adopts the
/// holder's new marker instead of running its own download.
#[test]
fn waiter_waits_while_holder_refreshes_an_unversioned_marker() {
    let home = tempfile::tempdir().expect("isolated HF cache");
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::waiter_waits_while_holder_refreshes_an_unversioned_marker"
        ),
        &[(
            "HF_HOME",
            Some(home.path().to_str().expect("UTF-8 fixture path")),
        )],
    ) {
        return;
    }
    let repo = "aiperf-test-coord-unversioned-marker";
    cleanup_lock_files(repo);
    let refreshed = tempfile::tempdir().unwrap();
    let refreshed_path = refreshed.path().to_path_buf();

    let marker_path = lock_directory().join(format!("{}.done", lock_name(repo)));
    std::fs::create_dir_all(lock_directory()).unwrap();
    std::fs::write(&marker_path, format!("{}\n", refreshed_path.display())).unwrap();

    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let holder_path = refreshed_path.clone();
    let holder = std::thread::spawn(move || {
        download_with_lock_parameterized(
            repo,
            move || {
                entered_tx.send(()).unwrap();
                release_rx.recv().unwrap();
                Ok(holder_path)
            },
            2000,
            20,
            || {},
        )
    });
    entered_rx.recv().unwrap();

    let waiter_downloads = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counter = waiter_downloads.clone();
    let (waiting_tx, waiting_rx) = std::sync::mpsc::channel();
    let waiter = std::thread::spawn(move || {
        download_with_lock_parameterized(
            repo,
            move || {
                counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(PathBuf::from("/mock/never-called"))
            },
            5000,
            20,
            || waiting_tx.send(()).unwrap(),
        )
    });
    waiting_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("the waiter must reject the stale marker while its owner is live");
    release_tx.send(()).unwrap();

    assert_eq!(holder.join().unwrap().unwrap(), refreshed_path);
    assert_eq!(waiter.join().unwrap().unwrap(), refreshed_path);
    assert_eq!(
        waiter_downloads.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "the waiter must adopt the holder's marker instead of downloading"
    );
    cleanup_lock_files(repo);
}

/// Both sides run the real holder path: the waiter is polling while the
/// holder's atomic publish lands, so it must adopt the resolved path and
/// never invoke its own download closure.
#[test]
fn waiter_adopts_result_from_production_holder() {
    let home = tempfile::tempdir().expect("isolated HF cache");
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::waiter_adopts_result_from_production_holder"
        ),
        &[(
            "HF_HOME",
            Some(home.path().to_str().expect("UTF-8 fixture path")),
        )],
    ) {
        return;
    }
    let repo = "aiperf-test-coord-real-holder";
    cleanup_lock_files(repo);

    let adopted_dir = tempfile::tempdir().unwrap();
    let adopted_path = adopted_dir.path().to_path_buf();
    let counter = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));

    let lock_acquired = std::sync::Arc::new(std::sync::Barrier::new(2));
    let holder_repo = repo.to_string();
    let holder_path = adopted_path.clone();
    let l = lock_acquired.clone();
    let (waiting_tx, waiting_rx) = std::sync::mpsc::channel();
    let holder = std::thread::spawn(move || {
        download_with_lock_parameterized(
            &holder_repo,
            || {
                // Only publish after the peer has reached its real wait.
                l.wait();
                waiting_rx
                    .recv_timeout(Duration::from_secs(10))
                    .expect("the peer must wait on the held production lock");
                Ok(holder_path)
            },
            2000,
            50,
            || {},
        )
        .expect("holder download succeeds")
    });

    // Tripped once the holder's closure starts, i.e. the lock is held.
    lock_acquired.wait();
    let result = download_with_lock_parameterized(
        repo,
        || {
            counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(PathBuf::from("/mock/waiter-must-not-download"))
        },
        2000,
        50,
        || waiting_tx.send(()).unwrap(),
    )
    .expect("waiter adopts holder result");

    holder.join().unwrap();
    assert_eq!(counter.load(std::sync::atomic::Ordering::SeqCst), 0);
    assert_eq!(result, adopted_path);
    cleanup_lock_files(repo);
}

/// A guard owns one created file, not the mutable pathname. If another owner
/// replaces that entry, dropping the old guard must leave the replacement live.
#[test]
fn guard_does_not_remove_a_replacement_lock() {
    let home = tempfile::tempdir().expect("isolated HF cache");
    if aiperf_test_support::isolation::ran_in_child(
        concat!(module_path!(), "::guard_does_not_remove_a_replacement_lock"),
        &[(
            "HF_HOME",
            Some(home.path().to_str().expect("UTF-8 fixture path")),
        )],
    ) {
        return;
    }
    let repo = "aiperf-test-lock-replacement-identity";
    cleanup_lock_files(repo);
    let result = tempfile::tempdir().unwrap();
    let result_path = result.path().to_path_buf();
    let lock_path = lock_directory().join(format!("{}.lock", lock_name(repo)));
    let closure_path = result_path.clone();
    let closure_lock = lock_path.clone();
    download_with_lock_parameterized(
        repo,
        move || {
            std::fs::remove_file(&closure_lock).unwrap();
            let _replacement = std::fs::File::create_new(&closure_lock).unwrap();
            Ok(closure_path)
        },
        1000,
        10,
        || {},
    )
    .unwrap();
    assert!(
        lock_path.is_file(),
        "the old guard must not unlink the replacement owner's lock"
    );
    cleanup_lock_files(repo);
}

/// A download whose lock becomes older than the stale threshold is still live:
/// its heartbeat must refresh the retained file before a peer can steal it.
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn active_download_heartbeat_prevents_stale_takeover() {
    let home = tempfile::tempdir().expect("isolated HF cache");
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::active_download_heartbeat_prevents_stale_takeover"
        ),
        &[(
            "HF_HOME",
            Some(home.path().to_str().expect("UTF-8 fixture path")),
        )],
    ) {
        return;
    }
    let repo = "aiperf-test-active-lock-heartbeat";
    cleanup_lock_files(repo);
    let result = tempfile::tempdir().unwrap();
    let result_path = result.path().to_path_buf();
    let lock_path = lock_directory().join(format!("{}.lock", lock_name(repo)));
    let outer_lock = lock_path.clone();
    let closure_result = result_path.clone();
    download_with_lock_parameterized(
        repo,
        move || {
            let lock = std::fs::OpenOptions::new()
                .write(true)
                .open(&outer_lock)
                .unwrap();
            lock.set_modified(std::time::SystemTime::now() - Duration::from_millis(360_000))
                .unwrap();
            // Production refreshes far more often than the five-minute stale
            // threshold. Allow several heartbeat periods on a loaded CI host.
            std::thread::sleep(Duration::from_millis(2500));
            let nested_result = closure_result.clone();
            let nested =
                download_with_lock_parameterized(repo, move || Ok(nested_result), 50, 10, || {})
                    .unwrap();
            assert!(
                outer_lock.is_file(),
                "a peer stole and removed the active downloader's lock"
            );
            Ok(nested)
        },
        1000,
        10,
        || {},
    )
    .unwrap();
    cleanup_lock_files(repo);
}

/// Timeout: no lock holder finishes within the short window, waiter falls back.
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn waiter_times_out_when_done_marker_never_appears() {
    let home = tempfile::tempdir().expect("isolated HF cache");
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::waiter_times_out_when_done_marker_never_appears"
        ),
        &[(
            "HF_HOME",
            Some(home.path().to_str().expect("UTF-8 fixture path")),
        )],
    ) {
        return;
    }
    let repo = "aiperf-test-coord-timeout";
    cleanup_lock_files(repo);

    let lock_repo = repo.to_string();
    let hold_lock = std::sync::Arc::new(std::sync::Barrier::new(2));
    let h = hold_lock.clone();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let holder = std::thread::spawn(move || {
        let _guard = HeldLock::acquire(&lock_repo);
        h.wait();
        release_rx.recv().unwrap();
    });

    hold_lock.wait();
    let result = download_with_lock_parameterized(
        repo,
        || Ok(PathBuf::from("/mock/timeout-fallback")),
        200,
        50,
        || {},
    )
    .expect("fallback download succeeds");

    assert_eq!(
        result,
        PathBuf::from("/mock/timeout-fallback"),
        "waiter must fall back to its own download on timeout"
    );
    release_tx.send(()).unwrap();
    holder.join().unwrap();
    cleanup_lock_files(repo);
}
