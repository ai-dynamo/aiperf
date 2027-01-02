// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Actual pinned-interpreter float, time_t, Unicode and filesystem controls.

use super::*;
use serde_json::Value;

fn hex(text: &str) -> Vec<u8> {
    text.as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}

fn assert_timestamp(result: Result<Timestamp, TimestampError>, case: &Value) {
    if let Some(error) = case["error"].as_str() {
        assert!(match (error, result) {
            ("ValueError", Err(TimestampError::NotANumber))
            | ("OverflowError", Err(TimestampError::Overflow))
            | ("InvalidHeaderError", Err(TimestampError::InvalidHeader)) => true,
            other => panic!("oracle mismatch: {other:?}; case={case}"),
        });
    } else {
        assert_eq!(
            result.unwrap(),
            Timestamp {
                seconds: case["seconds"].as_i64().unwrap(),
                nanoseconds: case["nanoseconds"].as_u64().unwrap() as u32,
            },
            "{case}"
        );
    }
}

#[test]
fn data_timestamp_matches_actual_python_float_and_timespec_oracle() {
    let fixture: Value = serde_json::from_slice(include_bytes!(
        "../../../../../../tests/runs/fixtures/artifact_timestamp_conversion_python313.json"
    ))
    .unwrap();
    assert_eq!(fixture["python"], "3.13.12");
    assert_eq!(fixture["unicode"], "15.1.0");
    assert_eq!(fixture["time_t_bytes"], 8);
    assert_eq!(
        fixture["decimal_starts"],
        serde_json::to_value(DECIMAL_STARTS).unwrap()
    );
    for case in fixture["pax"].as_array().unwrap() {
        let raw = hex(case["pax_hex"].as_str().unwrap());
        let value = pax_float(raw.as_slice()).unwrap();
        assert_eq!(
            format!("{:016x}", value.to_bits()),
            case["float_bits"].as_str().unwrap(),
            "{case}"
        );
        assert_timestamp(float_timestamp(value), case);
    }
    for case in fixture["headers"].as_array().unwrap() {
        let raw: [u8; 12] = hex(case["header_hex"].as_str().unwrap())
            .try_into()
            .unwrap();
        assert_timestamp(header_timestamp(raw), case);
    }
}

#[test]
fn data_timestamp_matches_actual_tarfile_filesystem_results() {
    let fixture: Value = serde_json::from_slice(include_bytes!(
        "../../../../../../tests/runs/fixtures/artifact_mtime_python313.json"
    ))
    .unwrap();
    for case in fixture["cases"].as_array().unwrap() {
        let value = pax_float(case["pax_mtime"].as_str().unwrap().as_bytes()).unwrap();
        assert_eq!(
            format!("{:016x}", value.to_bits()),
            case["tarinfo_float_bits"].as_str().unwrap()
        );
        if case["error"].is_string() {
            assert_timestamp(float_timestamp(value), case);
        } else {
            let time = float_timestamp(value).unwrap();
            let actual = i128::from(time.seconds) * 1_000_000_000 + i128::from(time.nanoseconds);
            assert_eq!(
                actual,
                i128::from(case["mtime_ns"].as_i64().unwrap()),
                "{case}"
            );
        }
    }
}

#[test]
#[cfg(unix)]
fn timestamp_conversion_uses_original_sealed_custody_and_preserves_unknown() {
    use crate::runs::trial::artifact::tree::tests::artifact;
    use crate::runs::trial::{ArtifactOutcome, artifact::spool::ArtifactSpool};
    use std::io::{Seek, SeekFrom, Write};
    let trial = tempfile::tempdir().unwrap();
    let mut artifact = artifact(&[(b"file", b'0', 0o644, b"data")], false, false, "data");
    let ArtifactOutcome::Collected { payload } = &mut artifact.outcome else {
        panic!("unexpected test case")
    };
    let payload = std::sync::Arc::get_mut(payload).unwrap();
    let ArtifactSpool::Temporary(names) = &mut payload.archive.names else {
        panic!("unexpected test case")
    };
    let time = b"1700000000.123456789";
    let offset = names.seek(SeekFrom::End(0)).unwrap();
    names.write_all(time).unwrap();
    payload.archive.members[0].mtime = Some(ArtifactMtime::Pax {
        offset,
        length: time.len() as u64,
    });
    let seal = crate::runs::trial::persist_raw_artifacts(trial.path(), &[artifact]).unwrap();
    let mut restored = crate::runs::trial::reload_raw_artifacts(trial.path(), &seal).unwrap();
    let ArtifactOutcome::Collected { payload } = &mut restored[0].outcome else {
        panic!("unexpected test case")
    };
    assert_eq!(
        payload.data_timestamp(0).unwrap(),
        Timestamp {
            seconds: 1_700_000_000,
            nanoseconds: 123_456_716
        }
    );
    let payload = std::sync::Arc::get_mut(payload).unwrap();
    payload.archive.members[0].mtime = None;
    assert!(matches!(
        payload.data_timestamp(0),
        Err(TimestampError::Unavailable)
    ));
}

#[test]
fn conversion_streams_unbounded_leading_zeroes_and_propagates_read_failure() {
    let source = io::repeat(b'0')
        .take(4 * 1024 * 1024)
        .chain(io::Cursor::new(b"1.5"));
    assert_eq!(pax_float(source).unwrap(), 1.5);
    struct Broken;
    impl Read for Broken {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::other("custody read failure"))
        }
    }
    assert!(pax_float(Broken).is_err());
}
