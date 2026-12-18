// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native atomic-pair publication observation.

#![cfg(unix)]

use aiperf::sweep::artifacts::PinnedArtifactRoot;
use std::path::Path;

#[test]
fn pinned_pair_observer_sees_absence_or_both_members() {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    use std::time::{Duration, Instant};

    let artifacts = tempfile::tempdir().expect("artifact root");
    let root = artifacts.path().to_owned();
    let is_done = Arc::new(AtomicBool::new(false));
    let done = Arc::clone(&is_done);
    let publisher_root = root.clone();
    let publisher = std::thread::spawn(move || {
        let pinned = PinnedArtifactRoot::open(&publisher_root).expect("open pinned root");
        let payload = vec![b'x'; 16 * 1024 * 1024];
        let result = pinned.publish_atomic_pair(
            Path::new("published"),
            [
                ("first.json", payload.as_slice()),
                ("second.csv", payload.as_slice()),
            ],
        );
        done.store(true, Ordering::Release);
        result
    });

    let deadline = Instant::now() + Duration::from_secs(10);
    while !is_done.load(Ordering::Acquire) {
        match std::fs::metadata(root.join("published")) {
            Ok(metadata) => {
                assert!(metadata.is_dir(), "publication exposed a non-directory");
                assert!(root.join("published/first.json").is_file());
                assert!(root.join("published/second.csv").is_file());
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => panic!("inspect published aggregate: {error}"),
        }
        assert!(Instant::now() < deadline, "pair publisher did not finish");
        std::thread::yield_now();
    }
    publisher
        .join()
        .expect("join pair publisher")
        .expect("publish complete pair");
}
