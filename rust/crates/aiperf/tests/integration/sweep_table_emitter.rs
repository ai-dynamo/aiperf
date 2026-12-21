// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The sweep table's real console and dedicated-file emitter under a
//! subscriber scoped to the producer's library target.

use std::fs::{File, OpenOptions};

use aiperf::sweep::table::integration_support::emit_block;

#[test]
fn scoped_target_enables_the_real_console_and_dedicated_file_emitter() {
    let directory = tempfile::tempdir().unwrap();
    let console = directory.path().join("console.log");
    let sweep = directory.path().join("sweep.log");
    File::create(&console).unwrap();
    let console_writer = console.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_env_filter("off,aiperf::sweep::table=info")
        .with_ansi(false)
        .without_time()
        .with_writer(move || {
            OpenOptions::new()
                .append(true)
                .open(&console_writer)
                .unwrap()
        })
        .finish();
    let sweep_log = File::create(&sweep).unwrap();
    tracing::subscriber::with_default(subscriber, || {
        emit_block("scoped-sweep-table-block", sweep_log);
    });
    for path in [console, sweep] {
        let text = std::fs::read_to_string(path).unwrap();
        assert!(text.contains("aiperf::sweep::table"), "{text}");
        assert!(text.contains("scoped-sweep-table-block"), "{text}");
    }
}
