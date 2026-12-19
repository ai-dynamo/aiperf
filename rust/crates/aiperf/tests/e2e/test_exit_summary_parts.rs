// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Parent-side coverage for the multi-part `console_summary` wire contract:
//! the child's document parts precede `run_terminal` on the
//! shared event sequence and reassemble into the full end-of-run summary, and
//! a summary missing its tail part is skipped with a warning — presentation
//! only, never a run failure.
//!
//! The trusted debug hooks in
//! the engine's console-summary module shrink the 128 KiB part
//! budget so an ordinary-size summary spans many parts, and leave the final
//! part unsent to stand in for a part the child could not queue. The raw
//! wire-level ordering assertions live in `protocol_v2_duplex.rs`
//! (`execute_emits_multi_part_console_summary_before_terminal`); these tests
//! prove the parent's reassembly and skip behavior through the spawned
//! product binary.

// The hooks exist only in debug builds: a release e2e run would see the
// ordinary single-part path (the drop-tail test would fail loudly on a
// summary that correctly printed), so the whole module is debug-gated like
// the duplex siblings.
#![cfg(debug_assertions)]

use crate::common;
use common::*;

const PROFILE_ARGS: &str = "--endpoint-type chat --streaming \
     --request-count 4 --concurrency 2 --random-seed 42 --osl 8 --ui simple";

/// Every part arriving: the reassembled document renders in full — the
/// metrics tables, the trailer, and the announced exports that ride the
/// final part — with no skip warning. The multi-part shape of the stream
/// itself is proven at the wire level by the duplex sibling; here the
/// parent's rendering of a reassembled many-part document must be
/// indistinguishable from a one-part delivery.
#[tokio::test]
async fn multi_part_console_summary_reassembles_and_renders_in_full() {
    let h = AIPerfHarness::new().await;
    let r = h.run_env_without(
        &format!(
            "--model {DEFAULT_MODEL} --url {} {PROFILE_ARGS}",
            h.mock.url
        ),
        &[
            ("AIPERF_TEST_CONSOLE_SUMMARY_PART_BYTES", "1024"),
            ("TTY_COMPATIBLE", "0"),
        ],
        &["FORCE_COLOR"],
    );
    assert!(r.success(), "run failed: {}", r.stderr);
    // The tables and trailer come from the reassembled document; the export
    // lines prove the final part's `exports` survived the trip.
    for marker in [
        "LLM Metrics",
        "CLI Command:",
        "Benchmark Duration",
        "CSV Export:",
        "JSON Export:",
        "Log File:",
    ] {
        assert!(
            r.stdout.contains(marker),
            "missing {marker:?} from the reassembled summary:\n{}",
            r.stdout
        );
    }
    assert!(
        !r.stdout.contains("console summary is incomplete")
            && !r.stderr.contains("console summary is incomplete"),
        "a complete summary must not warn:\nstdout:\n{}\nstderr:\n{}",
        r.stdout,
        r.stderr
    );
    // The artifact's plain render and the streamed document agree (the
    // piped-stdout policy renders the same fixed-width recording).
    let console_txt = std::fs::read_to_string(h.artifact_path().join("profile_export_console.txt"))
        .expect("console artifact written");
    assert!(
        console_txt.contains("LLM Metrics"),
        "console artifact lost its tables:\n{console_txt}"
    );
    assert!(
        r.stdout.contains(&console_txt),
        "default piped summary must retain the artifact's exact bytes"
    );
}

/// Native terminal presentation compacts the real wire document while the
/// authoritative artifact keeps all statistics. TTY_COMPATIBLE injects terminal
/// facts without depending on the test runner's host TTY.
#[tokio::test]
async fn narrow_columns_compact_summary_without_changing_artifact() {
    for columns in ["80", "60"] {
        let h = AIPerfHarness::new().await;
        let r = h.run_env(
            &format!(
                "--model {DEFAULT_MODEL} --url {} {PROFILE_ARGS}",
                h.mock.url
            ),
            &[
                ("COLUMNS", columns),
                ("TTY_COMPATIBLE", "1"),
                ("NO_COLOR", "1"),
                ("TERM", "xterm"),
            ],
        );
        assert!(r.success(), "run failed: {}", r.stderr);
        let width = columns.parse::<usize>().unwrap();
        let header = r
            .stdout
            .lines()
            .find(|line| line.starts_with('┃') && line.contains("Metric") && line.contains("avg"))
            .expect("rendered metrics header");
        assert!(
            !header.contains("std") && !header.contains("p90"),
            "{header}"
        );
        if width == 60 {
            assert!(
                !header.contains("min") && !header.contains("max"),
                "{header}"
            );
        }
        let table_lines: Vec<_> = r
            .stdout
            .lines()
            .filter(|line| line.starts_with(['┏', '┃', '┡', '│', '└']))
            .collect();
        assert!(!table_lines.is_empty());
        for line in table_lines {
            assert!(
                aiperf_results::rich::cells::cell_len(line) <= width,
                "COLUMNS={width} overflow: {line}"
            );
        }
        let artifact =
            std::fs::read_to_string(h.artifact_path().join("profile_export_console.txt")).unwrap();
        let artifact_header = artifact
            .lines()
            .find(|line| line.starts_with('┃') && line.contains("Metric") && line.contains("avg"))
            .unwrap();
        assert!(
            artifact_header.contains("std") && artifact_header.contains("p90"),
            "recording lost full stats: {artifact_header}"
        );
    }
}

/// Terminals too narrow for a legible metrics table: the real wire document
/// degrades to `label: value (avg)` lines on the plain (`NO_COLOR`) path
/// instead of a grid of elided cells, while the artifact keeps every
/// statistic.
#[tokio::test]
async fn tiny_columns_degrade_summary_to_labelled_lines() {
    for columns in ["20", "10"] {
        let h = AIPerfHarness::new().await;
        let r = h.run_env(
            &format!(
                "--model {DEFAULT_MODEL} --url {} {PROFILE_ARGS}",
                h.mock.url
            ),
            &[
                ("COLUMNS", columns),
                ("TTY_COMPATIBLE", "1"),
                ("NO_COLOR", "1"),
                ("TERM", "xterm"),
            ],
        );
        assert!(r.success(), "COLUMNS={columns}: run failed: {}", r.stderr);
        let width = columns.parse::<usize>().unwrap();
        let table_header = r
            .stdout
            .lines()
            .any(|line| line.starts_with('┃') && line.contains("Metric"));
        assert!(
            !table_header,
            "COLUMNS={width}: a metrics table header survived:\n{}",
            r.stdout
        );
        assert!(
            r.stdout.contains("(avg)"),
            "COLUMNS={width}: no labelled metric lines:\n{}",
            r.stdout
        );
        for line in r
            .stdout
            .lines()
            .filter(|line| line.starts_with(['┏', '┃', '┡', '│', '└']))
        {
            assert!(
                aiperf_results::rich::cells::cell_len(line) <= width,
                "COLUMNS={width} overflow: {line}"
            );
        }
        let artifact =
            std::fs::read_to_string(h.artifact_path().join("profile_export_console.txt")).unwrap();
        let artifact_header = artifact
            .lines()
            .find(|line| line.starts_with('┃') && line.contains("Metric") && line.contains("avg"))
            .unwrap();
        assert!(
            artifact_header.contains("std") && artifact_header.contains("p90"),
            "recording lost full stats: {artifact_header}"
        );
    }
}

/// A missing tail part: the parent drops the incomplete document with a
/// warning and the run still succeeds — the summary is presentation-only, so
/// its loss must not change the terminal classification, and no partial
/// summary may print.
#[tokio::test]
async fn dropped_tail_part_skips_the_summary_with_a_warning() {
    let h = AIPerfHarness::new().await;
    let r = h.run_env(
        &format!(
            "--model {DEFAULT_MODEL} --url {} {PROFILE_ARGS}",
            h.mock.url
        ),
        &[
            ("AIPERF_TEST_CONSOLE_SUMMARY_PART_BYTES", "1024"),
            ("AIPERF_TEST_CONSOLE_SUMMARY_DROP_TAIL", "1"),
        ],
    );
    assert_eq!(
        r.exit_code, 0,
        "a dropped console_summary tail is presentation-only and must not \
         fail the run:\nstdout:\n{}\nstderr:\n{}",
        r.stdout, r.stderr
    );
    assert!(
        !r.stdout.contains("CLI Command:"),
        "an incomplete summary must not print at all:\n{}",
        r.stdout
    );
    assert!(
        !r.stdout.contains("LLM Metrics"),
        "an incomplete summary must not print at all:\n{}",
        r.stdout
    );
    assert!(
        r.stdout
            .contains("console summary is incomplete; skipping it"),
        "the drop must surface as the stdout skip warning:\n{}",
        r.stdout
    );
    // The artifacts are authoritative regardless of the lost presentation.
    assert!(
        h.artifact_path().join("aiperf-v2.json").is_file(),
        "the committed report survives a lost summary"
    );
    assert!(
        h.artifact_path()
            .join("profile_export_console.txt")
            .is_file(),
        "the console artifact holds the full render the wire lost"
    );
}
