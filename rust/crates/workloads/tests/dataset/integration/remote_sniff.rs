// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Oracle parity for the remote first-record timestamp sniff
//! (`src/aiperf/dataset/remote/sniff.py` at `ai-dynamo/aiperf@ea6756d1`).
//!
//! The fixture records the pinned oracle's own answer for every case: each
//! entry carries the exact prefix bytes it was given and the `True`/`False`/
//! `None` it returned, so this suite fails if the native decision ever
//! disagrees with the oracle rather than with a hand-written expectation.

use aiperf_workloads::dataset::remote::sniff::{
    MAX_FIRST_LINE_BYTES, MAX_INFLATED_BYTES, PREFIX_STEPS, remote_first_record_has_timestamp,
    sniff_first_record_timestamp,
};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde::Deserialize;

const ORACLE_FIXTURE: &str = include_str!("../fixtures/remote_sniff_oracle_ea6756d1.json");

#[derive(Deserialize)]
struct OracleMatrix {
    oracle: String,
    cases: Vec<OracleCase>,
}

#[derive(Deserialize)]
struct OracleCase {
    name: String,
    input_b64: String,
    complete: bool,
    expected: Option<bool>,
}

fn oracle_matrix() -> OracleMatrix {
    serde_json::from_str(ORACLE_FIXTURE).expect("oracle fixture parses")
}

/// Every recorded oracle answer, byte for byte.
#[test]
fn sniff_matches_the_pinned_oracle_matrix() {
    let matrix = oracle_matrix();
    assert_eq!(matrix.oracle, "ai-dynamo/aiperf@ea6756d1");
    assert_eq!(matrix.cases.len(), 62, "the fixture is the whole matrix");
    let mut checked = 0;
    for case in &matrix.cases {
        let prefix = STANDARD
            .decode(&case.input_b64)
            .unwrap_or_else(|error| panic!("case {} decodes: {error}", case.name));
        assert_eq!(
            sniff_first_record_timestamp(&prefix, case.complete),
            case.expected,
            "case {} (complete={}) disagrees with the oracle",
            case.name,
            case.complete
        );
        checked += 1;
    }
    assert_eq!(checked, matrix.cases.len());
}

/// The escalation reads 64 KiB, 1 MiB, then 8 MiB, and stops as soon as a
/// prefix decides.
#[test]
fn escalation_walks_the_prefix_steps_and_stops_on_a_decision() {
    // A first record that ends past 64 KiB, so the smallest prefix cannot
    // decide it and the second one can.
    let mut payload = b"{\"text\":\"".to_vec();
    payload.extend(std::iter::repeat_n(b'a', 70_000));
    payload.extend_from_slice(b"\",\"timestamp\":1}\n");
    let mut requested = Vec::new();
    let answer = remote_first_record_has_timestamp("traces.jsonl", |nbytes| {
        requested.push(nbytes);
        let end = usize::try_from(nbytes.min(payload.len() as u64)).expect("fits");
        Ok::<_, std::convert::Infallible>((payload[..end].to_vec(), end == payload.len()))
    })
    .expect("infallible reader");
    assert_eq!(answer, Some(true));
    assert_eq!(requested, vec![PREFIX_STEPS[0], PREFIX_STEPS[1]]);
}

/// A prefix that already holds the whole object decides without escalating.
#[test]
fn escalation_stops_at_the_first_prefix_when_the_object_ended() {
    let payload = b"{\"timestamp\":1}\n";
    let mut requested = Vec::new();
    let answer = remote_first_record_has_timestamp("traces.jsonl", |nbytes| {
        requested.push(nbytes);
        Ok::<_, std::convert::Infallible>((payload.to_vec(), true))
    })
    .expect("infallible reader");
    assert_eq!(answer, Some(true));
    assert_eq!(requested, vec![PREFIX_STEPS[0]]);
}

/// Every prefix undecided leaves the caller to read the full download, which
/// is the oracle's `_downloaded_first_record_has_timestamp` fallback. The
/// object is longer than the largest prefix and is still one unterminated
/// line, so no step can decide it.
#[test]
fn escalation_leaves_an_undecided_object_to_the_full_download() {
    let payload = vec![b'a'; usize::try_from(PREFIX_STEPS[2]).expect("fits") + 1];
    let mut requested = Vec::new();
    let answer = remote_first_record_has_timestamp("traces.jsonl", |nbytes| {
        requested.push(nbytes);
        let end = usize::try_from(nbytes).expect("fits");
        Ok::<_, std::convert::Infallible>((payload[..end].to_vec(), false))
    })
    .expect("infallible reader");
    assert_eq!(answer, None);
    assert_eq!(requested, PREFIX_STEPS.to_vec());
}

/// A read failure is the caller's error, not a decision.
#[test]
fn escalation_propagates_a_read_failure() {
    let error =
        remote_first_record_has_timestamp("traces.jsonl", |_| Err::<(Vec<u8>, bool), _>("boom"));
    assert_eq!(error, Err("boom"));
}

/// A columnar suffix reads no prefix at all: its schema is in the footer, so
/// the answer is the full download.
#[test]
fn escalation_skips_a_columnar_suffix() {
    for filename in [
        "traces.parquet",
        "traces.PARQUET",
        "bucket/dir/traces.arrow",
        "traces.feather",
        "traces.ipc",
    ] {
        let mut requested = Vec::new();
        let answer = remote_first_record_has_timestamp(filename, |nbytes| {
            requested.push(nbytes);
            Ok::<_, std::convert::Infallible>((Vec::new(), true))
        })
        .expect("infallible reader");
        assert_eq!(answer, None, "{filename}");
        assert!(requested.is_empty(), "{filename} read a prefix");
    }
    // A dot that names no suffix, or one that is not columnar, still sniffs.
    for filename in ["traces.jsonl", "traces.parquet.bak", ".parquet", "traces."] {
        let mut requested = Vec::new();
        let answer = remote_first_record_has_timestamp(filename, |nbytes| {
            requested.push(nbytes);
            Ok::<_, std::convert::Infallible>((b"{\"timestamp\":1}\n".to_vec(), true))
        })
        .expect("infallible reader");
        assert_eq!(answer, Some(true), "{filename}");
        assert_eq!(requested, vec![PREFIX_STEPS[0]], "{filename}");
    }
}

/// A first line longer than the ceiling is left undecided rather than
/// buffered further, for plain and inflated input alike. The ceiling only
/// applies to a line that has not ended inside the prefix: a line that does
/// end is decided whatever its length, which is why this input carries no
/// newline.
#[test]
fn first_line_over_the_ceiling_is_undecided() {
    let mut plain = vec![b'a'; MAX_FIRST_LINE_BYTES + 1];
    assert_eq!(sniff_first_record_timestamp(&plain, true), None);
    assert_eq!(sniff_first_record_timestamp(&plain, false), None);
    // The same line once it ends is decided, not left undecided.
    plain.push(b'\n');
    assert_eq!(sniff_first_record_timestamp(&plain, true), Some(false));

    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    std::io::Write::write_all(&mut encoder, &plain[..MAX_FIRST_LINE_BYTES + 1])
        .expect("gzip writes");
    let compressed = encoder.finish().expect("gzip finishes");
    assert_eq!(sniff_first_record_timestamp(&compressed, true), None);
}

/// The documented departure from the oracle: a record nested past serde's
/// 128-level cap reads as "no timestamp" where `orjson` accepts 1024 levels.
/// Pinned so the departure cannot drift silently.
#[test]
fn a_record_past_serde_recursion_depth_reads_as_no_timestamp() {
    let record = |depth: usize| {
        let mut line = b"{\"timestamp\":1,\"x\":".to_vec();
        line.extend(std::iter::repeat_n(b'[', depth));
        line.push(b'1');
        line.extend(std::iter::repeat_n(b']', depth));
        line.extend_from_slice(b"}\n");
        line
    };
    assert_eq!(
        sniff_first_record_timestamp(&record(100), false),
        Some(true)
    );
    assert_eq!(
        sniff_first_record_timestamp(&record(200), false),
        Some(false)
    );
}

/// A reader that ignores the requested range (or a server that ignores the
/// Range header) must not make the sniff unbounded: an oversized prefix is
/// undecided, so the caller falls back to the full download.
#[test]
fn a_prefix_larger_than_requested_is_undecided() {
    let oversized = vec![b'\n'; (PREFIX_STEPS[0] + 1) as usize];
    let result = remote_first_record_has_timestamp::<(), _>("trace.jsonl", |_| {
        Ok((oversized.clone(), false))
    });
    assert_eq!(result, Ok(None));
}

/// A prefix of newlines inflates at deflate's ratio. The total-inflated cap
/// stops the scan instead of inflating and walking gigabytes of blank lines.
#[test]
fn a_gzip_prefix_that_inflates_past_the_cap_is_undecided() {
    let plain = vec![b'\n'; MAX_INFLATED_BYTES + 1];
    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    std::io::Write::write_all(&mut encoder, &plain).expect("gzip writes");
    let compressed = encoder.finish().expect("gzip finishes");
    assert_eq!(sniff_first_record_timestamp(&compressed, true), None);
}
