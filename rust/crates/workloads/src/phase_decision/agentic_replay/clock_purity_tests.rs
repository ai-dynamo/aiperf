// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reintroduction guard for the seam's hosted-clock rule.
//!
//! The agentic replay driver receives an injected `Clock` and must take every
//! instant from it. A wall-clock read on this path makes a simulated run
//! depend on host speed while every behavioural test still passes, so the
//! source itself is pinned here rather than the output of one run.

use std::path::PathBuf;

/// `CARGO_MANIFEST_DIR` is `<repo>/crates/workloads`; the repository root
/// is two ancestors up.
const REPO_ROOT_DEPTH: usize = 2;

/// Production files on the hosted agentic replay path. Every instant comes
/// from the injected `Clock`, so a wall-clock primitive anywhere among them
/// fails this guard. Diagnostic wall-clock reads that stay behind their
/// switch are guarded separately.
const GUARDED_FILES: &[&str] = &[
    "crates/workloads/src/phase_decision/agentic_replay.rs",
    "crates/engine/src/phase/agentic_replay/controller.rs",
    "crates/workloads/src/phase_decision/agentic_replay/drive.rs",
    "crates/workloads/src/phase_decision/agentic_replay/instance.rs",
    "crates/workloads/src/phase_decision/agentic_replay/ledger.rs",
    "crates/workloads/src/phase_decision/agentic_replay/phase.rs",
    "crates/engine/src/phase/phase_runtime.rs",
    "crates/workloads/src/scheduling/scheduled.rs",
    "crates/workloads/src/scheduling/request_rate.rs",
    "crates/workloads/src/timing/scheduler.rs",
];

/// Wall-clock primitives that must never appear in the guarded files.
/// `clock.sleep_until(..)` is the approved replacement and is not listed.
const FORBIDDEN: &[&str] = &[
    "Instant::now",
    "SystemTime::now",
    "thread::sleep",
    "tokio::time::sleep",
    "RealClock::new",
    "RealClock::default",
    "RealClockAnchor::now",
];

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(REPO_ROOT_DEPTH)
        .expect("aiperf-workloads lives under crates/workloads")
        .to_path_buf()
}

fn source(relative: &str) -> String {
    let path = repo_root().join(relative);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()))
}

/// Collect `relative:line: text` for every line containing `needle`.
fn matching_lines(relative: &str, needle: &str) -> Vec<String> {
    source(relative)
        .lines()
        .enumerate()
        .filter(|(_, line)| line.contains(needle))
        .map(|(index, line)| format!("{relative}:{}: {}", index + 1, line.trim()))
        .collect()
}

#[test]
fn agentic_replay_path_reads_no_wall_clock() {
    let violations: Vec<String> = GUARDED_FILES
        .iter()
        .flat_map(|relative| {
            FORBIDDEN
                .iter()
                .flat_map(move |needle| matching_lines(relative, needle))
        })
        .collect();
    assert!(
        violations.is_empty(),
        "wall-clock reads on the hosted agentic replay path:\n{}",
        violations.join("\n")
    );
}
