// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hostile fixed-schedule input paths are refused by the bounded timing
//! probe.

use crate::common;
use common::*;

/// An explicit replay exercises the plan-time timing-data probe.
const FIXED_SCHEDULE: &str = "--fixed-schedule --concurrency 1";

fn refusal(exit_code: i32, stderr: &str, needle: &str) {
    assert_ne!(exit_code, 0, "stderr:\n{stderr}");
    assert!(
        stderr.contains(needle),
        "expected the refusal to name {needle:?}; stderr:\n{stderr}"
    );
}

/// A FIFO named as the trace: opening it for reading would block forever, so
/// the no-follow regular-file guard must refuse it promptly. A hang here
/// regresses to the timeout kill and never produces the refusal text.
#[cfg(unix)]
#[tokio::test]
async fn fixed_schedule_refuses_a_fifo_without_hanging() {
    use std::os::unix::ffi::OsStrExt as _;
    let h = AIPerfHarness::new().await;
    let fifo = h.artifact_path().join("trace.jsonl");
    let fifo_c = std::ffi::CString::new(fifo.as_os_str().as_bytes()).expect("fifo path");
    // SAFETY: `fifo_c` is a live NUL-terminated path; mkfifo creates it.
    assert_eq!(unsafe { libc::mkfifo(fifo_c.as_ptr(), 0o700) }, 0);
    let r = h.run_timeout(
        &format!(
            "--model gpt-4 --url {} --endpoint-type chat --streaming \
             --input-file {} --custom-dataset-type mooncake_trace {FIXED_SCHEDULE}",
            h.mock.url,
            fifo.display()
        ),
        60,
    );
    refusal(r.exit_code, &r.stderr, "must be a regular file");
}

/// The inferred-format journey must also refuse a FIFO without opening it.
#[cfg(unix)]
#[tokio::test]
async fn fixed_schedule_inferred_format_refuses_a_fifo_without_hanging() {
    use std::os::unix::ffi::OsStrExt as _;
    let h = AIPerfHarness::new().await;
    let fifo = h.artifact_path().join("trace.dag.jsonl");
    let fifo_c = std::ffi::CString::new(fifo.as_os_str().as_bytes()).expect("fifo path");
    // SAFETY: `fifo_c` is a live NUL-terminated path; mkfifo creates it.
    assert_eq!(unsafe { libc::mkfifo(fifo_c.as_ptr(), 0o700) }, 0);
    let r = h.run_timeout(
        &format!(
            "--model gpt-4 --url {} --endpoint-type chat --streaming \
             --input-file {} {FIXED_SCHEDULE}",
            h.mock.url,
            fifo.display()
        ),
        60,
    );
    refusal(r.exit_code, &r.stderr, "must be a regular file");
}

/// A symlinked trace remains refused even when its target is a valid trace.
#[cfg(unix)]
#[tokio::test]
async fn fixed_schedule_refuses_a_symlinked_input() {
    let h = AIPerfHarness::new().await;
    let target = h.artifact_path().join("real.jsonl");
    std::fs::write(&target, "{\"timestamp\": 0}\n").expect("write trace");
    let link = h.artifact_path().join("linked.jsonl");
    std::os::unix::fs::symlink(&target, &link).expect("symlink");
    let r = h.run_timeout(
        &format!(
            "--model gpt-4 --url {} --endpoint-type chat --streaming \
             --input-file {} --custom-dataset-type mooncake_trace {FIXED_SCHEDULE}",
            h.mock.url,
            link.display()
        ),
        60,
    );
    refusal(r.exit_code, &r.stderr, "must be a regular file");
}

/// An oversized first record cannot bypass the bounded timing probe.
#[tokio::test]
async fn fixed_schedule_bounds_the_timing_probe() {
    let h = AIPerfHarness::new().await;
    let trace = h.artifact_path().join("trace.jsonl");
    std::fs::write(&trace, vec![b'x'; 64 * 1024 * 1024 + 1]).expect("write overlong trace");
    let r = h.run_timeout(
        &format!(
            "--model gpt-4 --url {} --endpoint-type chat --streaming \
             --input-file {} --custom-dataset-type mooncake_trace {FIXED_SCHEDULE}",
            h.mock.url,
            trace.display()
        ),
        60,
    );
    refusal(
        r.exit_code,
        &r.stderr,
        "AIPERF_DATASET_MAX_TRACE_HEADER_BYTES rejected",
    );
}

/// Malformed trace content must fail before any inference request is admitted.
#[tokio::test]
async fn burst_gpt_all_invalid_rows_fail_before_http() {
    for invalid_rows in [1, 25] {
        let mut config = tuned_mock_config(5.0, 0.0);
        config.request_capture_capacity = 32;
        let h = AIPerfHarness::new_with(config).await;
        let input = h.artifact_path().join("author's invalid trace.csv");
        std::fs::write(
            &input,
            format!(
                "Timestamp,Request tokens,Response tokens\n{}",
                "0,0,0\n".repeat(invalid_rows)
            ),
        )
        .unwrap();
        h.mock.state.clear_request_captures();
        let result = h.run_timeout(
            &format!(
                "--model gpt-4 --url {} --endpoint-type chat --fixed-schedule \
                 --input-file \"{}\" --custom-dataset-type burst_gpt_trace \
                 --tokenizer builtin --ui none",
                h.mock.url,
                input.display()
            ),
            30,
        );
        let captures = h.mock.state.request_captures();
        result.retain_proof(
            "burst_gpt_all_invalid_rows_fail_before_http",
            &format!("invalid-{invalid_rows}"),
            serde_json::json!({"invalid_rows": invalid_rows}),
            &[("inference", captures.clone())],
        );
        refusal(
            result.exit_code,
            &format!("{}\n{}", result.stdout, result.stderr),
            "BurstGPT trace contains no valid rows",
        );
        assert!(
            captures.iter().all(|capture| capture.method != "POST"),
            "invalid input reached inference: {captures:?}"
        );
    }
}

/// Failed arrivals stay in the cap and reach the wire with one output token.
#[tokio::test]
async fn burst_gpt_failed_arrivals_count_toward_wire_cap() {
    for (cap, expected) in [(None, 4_usize), (Some(2), 2_usize)] {
        let mut config = tuned_mock_config(5.0, 0.0);
        config.request_capture_capacity = 32;
        let h = AIPerfHarness::new_with(config).await;
        let input = h.artifact_path().join("failed arrivals.csv");
        std::fs::write(
            &input,
            concat!(
                "Timestamp,Request tokens,Response tokens\n",
                "0,8,4\n0.005,8,0\n0.01,8,4\n0.02,8,4\n0.03,8,-1\n",
            ),
        )
        .unwrap();
        let limit = cap
            .map(|count| format!("--request-count {count}"))
            .unwrap_or_default();
        let result = h.run(&format!(
            "--model gpt-4 --url {} --endpoint-type chat --streaming \
             --input-file \"{}\" --custom-dataset-type burst_gpt_trace --tokenizer builtin \
             --fixed-schedule --workers-max 1 --worker-groups 1 {limit} --export-level raw --ui none",
            h.mock.url, input.display(),
        ));
        let captures = h.mock.state.request_captures();
        result.retain_proof(
            "burst_gpt_failed_arrivals_count_toward_wire_cap",
            &format!("cap-{}", cap.unwrap_or(4)),
            serde_json::json!({"cap": cap, "expected": expected}),
            &[("inference", captures.clone())],
        );
        assert!(result.success(), "{}\n{}", result.stdout, result.stderr);
        assert_eq!(result.artifacts.request_count(), expected as f64);
        let records = result.artifacts.raw_records();
        assert_eq!(records.len(), expected);
        assert!(records.iter().all(|record| record["error"].is_null()));
        let posts: Vec<_> = captures
            .iter()
            .filter(|capture| capture.method == "POST")
            .collect();
        assert_eq!(posts.len(), expected);
        let mut counts: Vec<_> = posts
            .iter()
            .map(|capture| {
                let body: serde_json::Value = serde_json::from_slice(&capture.body).unwrap();
                body["max_completion_tokens"].as_u64().unwrap()
            })
            .collect();
        counts.sort_unstable();
        let mut wanted = vec![4; expected];
        wanted[0] = 1;
        assert_eq!(counts, wanted);
    }
}
