// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Malformed BurstGPT rows warn without exposing cells or discarding valid rows.

use aiperf_test_support::tracing_capture::capture_logs;
use aiperf_workloads::dataset::loader::{
    DatasetLoader, DatasetSource, LoadConfig, TypedRowPayload,
};
use aiperf_workloads::dataset::loaders::BurstGptTraceDatasetLoader;
use sha2::{Digest as _, Sha256};

#[test]
fn burst_gpt_invalid_rows_warn_with_line_and_reason() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(burst_gpt_invalid_rows_warn_with_line_and_reason)
        ),
        &[],
    ) {
        return;
    }
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("malformed.csv");
    std::fs::write(
        &path,
        concat!(
            "Timestamp,Request tokens,Response tokens,Extra\n",
            "0,4,3,valid\n",
            "1,,3,private-extra\n",
            "2,0,0,private-extra\n",
            "3,-1,3,private-extra\n",
            "NaN,4,3,private-extra\n",
            "1e308,4,3,private-extra\n",
            "6,4\n",
            "7,8.5,3,private-extra\n",
            "8,4,-1,private-extra\n",
            "9,4,3,valid\n",
        ),
    )
    .unwrap();
    let config = LoadConfig::new(DatasetSource::Path(path));
    let (result, logs) = capture_logs(|| {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(BurstGptTraceDatasetLoader.load(&config))
    });
    assert_eq!(result.unwrap().len(), 2);
    let warnings: Vec<_> = logs
        .lines()
        .filter(|line| line.contains("Skipping BurstGPT row"))
        .collect();
    assert_eq!(warnings.len(), 8, "{logs}");
    for line in 3..=10 {
        assert!(
            warnings
                .iter()
                .any(|warning| warning.contains(&format!("line={line}"))),
            "missing line {line}: {logs}"
        );
    }
    assert_invalid_summary(&logs, 8);
    for reason in ["Request tokens", "Response tokens", "Timestamp"] {
        assert!(logs.contains(reason), "{logs}");
    }
    assert!(
        !logs.contains("private-extra"),
        "raw CSV cells must stay out of diagnostics"
    );
}

fn assert_invalid_summary(logs: &str, invalid: u64) {
    let summaries: Vec<_> = logs
        .lines()
        .filter(|line| line.contains("Skipped invalid BurstGPT rows"))
        .collect();
    if invalid == 0 {
        assert!(summaries.is_empty(), "{logs}");
        return;
    }
    assert_eq!(summaries.len(), 1, "{logs}");
    let detailed = invalid.min(10);
    for field in [
        format!("skipped_rows={invalid}"),
        format!("detailed_rows={detailed}"),
        format!("suppressed_rows={}", invalid - detailed),
    ] {
        assert!(summaries[0].contains(&field), "missing {field}: {logs}");
    }
}

#[test]
fn burst_gpt_caps_invalid_details_without_losing_rows_or_source_digest() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(burst_gpt_caps_invalid_details_without_losing_rows_or_source_digest)
        ),
        &[],
    ) {
        return;
    }
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("capped.csv");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    for invalid in [0, 10, 11, 25] {
        let mut csv = String::from("Timestamp,Request tokens,Response tokens,Extra\n0,4,3,valid\n");
        for _ in 0..invalid {
            csv.push_str("bad,4,3,private-invalid-cell\n");
        }
        csv.push_str("1.5,7,2,valid\n");
        // Filtered rows still contribute to the source digest and filtering
        // counts, independently of malformed rows and suppressed warnings.
        csv.push_str("20,4,3,private-window-cell\n1,99,3,private-cap-cell\n");
        std::fs::write(&path, &csv).unwrap();
        let mut config = LoadConfig::new(DatasetSource::Path(path.clone()));
        config.end_offset_ms = Some(2000.0);
        config.max_input_tokens = Some(8);
        let (result, logs) =
            capture_logs(|| runtime.block_on(BurstGptTraceDatasetLoader.load(&config)));
        let rows = result.unwrap();
        assert_eq!(rows.len(), 2, "{logs}");
        let expected_scope = format!("{:x}", Sha256::digest(csv.as_bytes()));
        for (row, (timestamp, input, output)) in rows.iter().zip([(0.0, 4, 3), (1.5, 7, 2)]) {
            let Some(TypedRowPayload::Burst(parsed)) = &row.typed else {
                panic!("expected a typed BurstGPT row: {row:?}");
            };
            assert_eq!(
                (parsed.timestamp, parsed.input_length, parsed.output_length),
                (timestamp, input, output)
            );
            assert_eq!(row.source_scope.as_deref(), Some(&expected_scope[..16]));
        }
        let warnings: Vec<_> = logs
            .lines()
            .filter(|line| line.contains("Skipping BurstGPT row"))
            .collect();
        assert_eq!(warnings.len(), invalid.min(10) as usize, "{logs}");
        for (offset, warning) in warnings.iter().enumerate() {
            assert!(warning.contains(&format!("line={} ", offset + 3)), "{logs}");
            assert!(warning.contains("Timestamp must be a number"), "{logs}");
        }
        assert_invalid_summary(&logs, invalid);
        assert!(
            logs.contains("Skipped 1 traces because they were before"),
            "{logs}"
        );
        assert!(
            logs.contains("Skipped 1 traces because input_length exceeded max_isl of 8"),
            "{logs}"
        );
        assert!(!logs.contains("private-"), "{logs}");
    }
}

#[test]
fn burst_gpt_all_invalid_and_empty_window_fail_but_input_cap_keeps_empty_load() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(burst_gpt_all_invalid_and_empty_window_fail_but_input_cap_keeps_empty_load)
        ),
        &[],
    ) {
        return;
    }
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("empty.csv");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    for (valid_row, window, cap) in [
        (false, None, None),
        (true, Some(0.0), None),
        (true, None, Some(1)),
    ] {
        let mut csv = String::from("Timestamp,Request tokens,Response tokens\nbad,4,3\n");
        if valid_row {
            csv.push_str("1.5,4,3\n");
        }
        std::fs::write(&path, csv).unwrap();
        let mut config = LoadConfig::new(DatasetSource::Path(path.clone()));
        config.end_offset_ms = window;
        config.max_input_tokens = cap;
        let (result, logs) =
            capture_logs(|| runtime.block_on(BurstGptTraceDatasetLoader.load(&config)));
        assert_invalid_summary(&logs, 1);
        if window.is_some() {
            assert!(result.unwrap_err().to_string().contains("offset window"));
            assert!(logs.contains("Skipped 1 traces because"), "{logs}");
        } else if valid_row {
            assert!(
                result.unwrap().is_empty(),
                "an authored filter keeps its empty-load semantics"
            );
            assert!(logs.contains("Skipped 1 traces because"), "{logs}");
        } else {
            assert_eq!(
                result.unwrap_err().to_string(),
                "invalid dataset: BurstGPT trace contains no valid rows"
            );
        }
    }
}

#[test]
fn burst_gpt_zero_output_is_floored_only_after_filters() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(burst_gpt_zero_output_is_floored_only_after_filters)
        ),
        &[],
    ) {
        return;
    }
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("failed-arrivals.csv");
    std::fs::write(
        &path,
        concat!(
            "Timestamp,Request tokens,Response tokens\n",
            "0,4,3\n0.5,4,0\n20,4,0\n1,99,0\n1.5,4,-1\n",
        ),
    )
    .unwrap();
    let mut config = LoadConfig::new(DatasetSource::Path(path));
    config.end_offset_ms = Some(2000.0);
    config.max_input_tokens = Some(8);
    let (result, logs) = capture_logs(|| {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(BurstGptTraceDatasetLoader.load(&config))
    });
    let rows = result.unwrap();
    let values: Vec<_> = rows
        .iter()
        .map(|row| {
            let Some(TypedRowPayload::Burst(parsed)) = &row.typed else {
                panic!("expected BurstGPT row");
            };
            (parsed.timestamp, parsed.output_length)
        })
        .collect();
    assert_eq!(values, [(0.0, 3), (0.5, 1)]);
    assert_invalid_summary(&logs, 1);
    let floors: Vec<_> = logs
        .lines()
        .filter(|line| line.contains("Floored BurstGPT"))
        .collect();
    assert_eq!(floors.len(), 1, "{logs}");
    assert!(floors[0].contains("floored_rows=1"), "{logs}");
    assert!(
        logs.contains("Skipped 1 traces because they were before"),
        "{logs}"
    );
    assert!(
        logs.contains("input_length exceeded max_isl of 8"),
        "{logs}"
    );
}
