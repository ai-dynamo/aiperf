// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration test: concurrent tokenizer downloads against the per-repo
//! advisory lock verify that exactly one thread performs the download and
//! the rest adopt the result from the done marker without calling the
//! download closure.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};

use crate::tokenizers_integration::hub_lock_fixture::cleanup_lock_files;
use aiperf_core::tokenizers::download_with_lock_parameterized;

/// Lock constants matching the production values in `hf_hub.rs`.
const LOCK_WAIT_TIMEOUT_MS: u64 = 10_000;
const LOCK_POLL_INTERVAL_MS: u64 = 50;

/// 4 concurrent threads calling `download_with_lock_parameterized`: exactly
/// one performs the download (lock holder), the other three adopt the result
/// from the done marker without calling the download closure at all.
#[test]
fn four_concurrent_threads_one_download_three_adopt() {
    let home = tempfile::tempdir().expect("isolated HF cache");
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::four_concurrent_threads_one_download_three_adopt"
        ),
        &[(
            "HF_HOME",
            Some(home.path().to_str().expect("UTF-8 fixture path")),
        )],
    ) {
        return;
    }
    let repo = "aiperf-test-concurrent-4";
    cleanup_lock_files(repo);

    let counter = Arc::new(AtomicUsize::new(0));
    let results = Arc::new(Mutex::new(Vec::new()));
    let barrier = Arc::new(Barrier::new(4));
    let (waiting_tx, waiting_rx) = std::sync::mpsc::channel();
    let waiting_rx = Arc::new(Mutex::new(waiting_rx));

    let result_dir = tempfile::tempdir().unwrap();
    let result_path = result_dir.path().to_path_buf();

    let threads: Vec<_> = (0..4)
        .map(|_| {
            let c = counter.clone();
            let r = results.clone();
            let b = barrier.clone();
            let waiting_tx = waiting_tx.clone();
            let waiting_rx = waiting_rx.clone();
            let repo = repo.to_string();
            let result_path = result_path.clone();
            std::thread::spawn(move || {
                b.wait();
                let path = download_with_lock_parameterized(
                    &repo,
                    || {
                        c.fetch_add(1, Ordering::SeqCst);
                        // Publication waits for all three real failed
                        // acquisitions, not an assumed scheduling interval.
                        for _ in 0..3 {
                            waiting_rx
                                .lock()
                                .unwrap()
                                .recv_timeout(std::time::Duration::from_secs(10))
                                .expect("every peer must enter the lock wait");
                        }
                        Ok(result_path.clone())
                    },
                    LOCK_WAIT_TIMEOUT_MS,
                    LOCK_POLL_INTERVAL_MS,
                    || waiting_tx.send(()).unwrap(),
                );
                r.lock().unwrap().push(path);
            })
        })
        .collect();

    for t in threads {
        t.join().unwrap();
    }

    // Exactly one download (the lock holder).
    let count = counter.load(Ordering::SeqCst);
    assert_eq!(
        count, 1,
        "one download, got {count}: waiters must adopt from the done marker"
    );

    // All 4 threads returned the same (or error-free) path.
    let paths = results.lock().unwrap();
    assert_eq!(paths.len(), 4);
    for p in paths.iter() {
        let p = p.as_ref().unwrap_or_else(|e| panic!("thread failed: {e}"));
        assert_eq!(
            p, &result_path,
            "all threads must adopt the lock holder's result"
        );
    }

    cleanup_lock_files(repo);
}
