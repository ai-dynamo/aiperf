// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Expected bytes were generated from immutable Harbor's actual model under
//! CPython 3.13.12/Pydantic 2.13.4; provenance records the 2.13.5 lock mismatch.

use super::*;

fn appended() -> Entry {
    Entry::new(
        "/new/α",
        "artifacts/new",
        Kind::Directory,
        Status::Ok,
        Some("main"),
        Some(&["*.雪".into(), "[[:alpha:]]".into()]),
    )
}

#[test]
fn oracle_manifest_read_append_and_python_bytes() {
    let cases: &[(&[u8], &[u8])] = &[
        (
            include_bytes!("../../../../../tests/runs/fixtures/harbor_manifest/unicode.input.json"),
            include_bytes!(
                "../../../../../tests/runs/fixtures/harbor_manifest/unicode.expected.json"
            ),
        ),
        (
            include_bytes!(
                "../../../../../tests/runs/fixtures/harbor_manifest/null_and_empty.input.json"
            ),
            include_bytes!(
                "../../../../../tests/runs/fixtures/harbor_manifest/null_and_empty.expected.json"
            ),
        ),
        (
            include_bytes!(
                "../../../../../tests/runs/fixtures/harbor_manifest/unknown_and_duplicates.input.json"
            ),
            include_bytes!(
                "../../../../../tests/runs/fixtures/harbor_manifest/unknown_and_duplicates.expected.json"
            ),
        ),
        (
            include_bytes!(
                "../../../../../tests/runs/fixtures/harbor_manifest/whole_list_invalid.input.json"
            ),
            include_bytes!(
                "../../../../../tests/runs/fixtures/harbor_manifest/whole_list_invalid.expected.json"
            ),
        ),
        (
            include_bytes!(
                "../../../../../tests/runs/fixtures/harbor_manifest/surrogates.input.json"
            ),
            include_bytes!(
                "../../../../../tests/runs/fixtures/harbor_manifest/surrogates.expected.json"
            ),
        ),
        (
            include_bytes!(
                "../../../../../tests/runs/fixtures/harbor_manifest/malformed_nonfinite_boundary.input.json"
            ),
            include_bytes!(
                "../../../../../tests/runs/fixtures/harbor_manifest/malformed_nonfinite_boundary.expected.json"
            ),
        ),
        (
            include_bytes!(
                "../../../../../tests/runs/fixtures/harbor_manifest/deep_ignored.input.json"
            ),
            include_bytes!(
                "../../../../../tests/runs/fixtures/harbor_manifest/deep_ignored.expected.json"
            ),
        ),
    ];
    for (input, expected) in cases {
        let mut entries = existing(*input);
        entries.push(appended());
        let mut bytes = Vec::new();
        write(&mut bytes, &entries).unwrap();
        assert_eq!(
            bytes,
            *expected,
            "input: {}",
            String::from_utf8_lossy(input)
        );
        assert!(bytes.is_ascii());
        assert_ne!(bytes.last(), Some(&b'\n'));
    }
}

#[test]
fn nonfinite_adapter_cannot_repair_malformed_input_or_turn_numbers_into_strings() {
    for raw in ["NaNx", "1Infinity", "+Infinity", "-NaN", "Infinityx"] {
        let input = format!(
            r#"[{{"source":"/old","destination":"artifacts/old","type":"file","status":"ok","extra":{raw}}}]"#
        );
        assert!(existing(input.as_bytes()).is_empty(), "{raw}");
    }
    for field in [
        "source",
        "destination",
        "type",
        "status",
        "service",
        "exclude",
    ] {
        let input = format!(
            r#"[{{"source":"/old","destination":"artifacts/old","type":"file","status":"ok","{field}":NaN}}]"#
        );
        assert!(existing(input.as_bytes()).is_empty(), "{field}");
    }
    let input = br#"[{"source":"NaN Infinity -Infinity","destination":"artifacts/old","type":"file","status":"empty","exclude":[]}]"#;
    let parsed = existing(input.as_slice());
    assert_eq!(parsed.len(), 1);
    assert!(parsed[0].source.is("NaN Infinity -Infinity"));
    assert_eq!(parsed[0].status, Status::Empty);
}

#[test]
fn raw_invalid_utf8_is_unreadable_but_escaped_lone_surrogates_remain_data() {
    let mut input = br#"[{"source":"/old/"#.to_vec();
    input.extend_from_slice(&[0xed, 0xa0, 0x80]);
    input.extend_from_slice(br#"","destination":"artifacts/old","type":"file","status":"ok"}]"#);
    assert!(existing(input.as_slice()).is_empty());
    let input =
        include_bytes!("../../../../../tests/runs/fixtures/harbor_manifest/surrogates.input.json");
    assert_eq!(existing(input.as_slice()).len(), 1);
}

#[test]
fn strings_and_tokens_preserve_semantics_across_single_byte_reads() {
    struct OneByte<'a>(&'a [u8]);
    impl Read for OneByte<'_> {
        fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
            if output.is_empty() || self.0.is_empty() {
                return Ok(0);
            }
            output[0] = self.0[0];
            self.0 = &self.0[1..];
            Ok(1)
        }
    }
    for input in [
        include_bytes!("../../../../../tests/runs/fixtures/harbor_manifest/unicode.input.json")
            .as_slice(),
        include_bytes!(
            "../../../../../tests/runs/fixtures/harbor_manifest/unknown_and_duplicates.input.json"
        )
        .as_slice(),
    ] {
        assert_eq!(existing(OneByte(input)), existing(input));
    }
}

#[test]
fn existing_metadata_has_no_inventory_count_ceiling() {
    let entry =
        r#"{"source":"/old","destination":"artifacts/old","type":"file","status":"skipped"}"#;
    let input = format!(
        "[{}]",
        std::iter::repeat_n(entry, 4097)
            .collect::<Vec<_>>()
            .join(",")
    );
    assert_eq!(existing(input.as_bytes()).len(), 4097);
}
