// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The measurement example emits parseable JSON with honest numeric absence.

use aiperf_core::transport_sdk::socket::ReceiveBufferPolicy;

use crate::transport_http_wire_integration::bench_receive_buffer_example::measurement_json;

#[test]
fn success_and_quoted_error_rows_round_trip_as_single_json_lines() {
    for (status, error) in [
        (Some(200), None),
        (None, Some("failed: \"quoted\"\nnext line")),
    ] {
        let encoded = measurement_json(ReceiveBufferPolicy::Oracle, status, 1_000_000, 0.5, error)
            .to_string();
        assert!(
            !encoded.contains('\n'),
            "JSON string must escape embedded newlines"
        );
        let row: serde_json::Value = serde_json::from_str(&encoded).unwrap();
        assert_eq!(row["policy"], "Oracle");
        assert_eq!(row["status"], serde_json::json!(status));
        assert_eq!(row["error"], serde_json::json!(error));
        assert_eq!(row["seconds"], 0.5);
        assert_eq!(row["mb_s"], 2.0);
    }
}

#[test]
fn invalid_elapsed_and_overflowing_rates_are_null_not_nonfinite() {
    for elapsed in [
        0.0,
        -1.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN_POSITIVE,
    ] {
        let encoded = measurement_json(ReceiveBufferPolicy::Auto, None, usize::MAX, elapsed, None)
            .to_string();
        let row: serde_json::Value = serde_json::from_str(&encoded).unwrap();
        assert!(row["mb_s"].is_null(), "elapsed={elapsed}: {encoded}");
        if elapsed.is_finite() && elapsed >= 0.0 {
            assert_eq!(row["seconds"].as_f64(), Some(elapsed));
        } else {
            assert!(row["seconds"].is_null(), "{encoded}");
        }
    }
}
