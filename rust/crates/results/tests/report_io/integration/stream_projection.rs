// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Held-file syntax/privacy controls; native provider qualification is separate.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};

use aiperf_core::model::exchange::redact::SecretValues;
use aiperf_results::report::io::redact_stream::{
    ProjectionFormat, ProjectionSyntax, project_member,
};

fn held(bytes: &[u8]) -> File {
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(bytes).unwrap();
    file.seek(SeekFrom::Start(0)).unwrap();
    file
}

fn project(bytes: &[u8], secrets: &[&str], format: ProjectionFormat) -> Vec<u8> {
    let input = held(bytes);
    let mut output = tempfile::tempfile().unwrap();
    let observation = project_member(
        &input,
        0,
        bytes.len() as u64,
        &mut output,
        &SecretValues::new(secrets.iter().map(|value| (*value).to_owned())),
        format,
        &mut tempfile::tempfile,
    )
    .unwrap();
    assert_eq!(observation.original_bytes, bytes.len() as u64);
    let mut bytes = Vec::new();
    output.read_to_end(&mut bytes).unwrap();
    assert_eq!(observation.persisted_bytes, bytes.len() as u64);
    bytes
}

#[test]
fn write_only_output_has_streamed_length_and_digest() {
    use sha2::{Digest, Sha256};
    for format in [
        ProjectionFormat::Bytes,
        ProjectionFormat::Json,
        ProjectionFormat::JsonLines,
        ProjectionFormat::Detect,
    ] {
        let source = br#"{"text":"secret","version":1}"#;
        let input = held(source);
        let private = tempfile::NamedTempFile::new().unwrap();
        let mut output = std::fs::OpenOptions::new()
            .write(true)
            .open(private.path())
            .unwrap();
        let facts = project_member(
            &input,
            0,
            source.len() as u64,
            &mut output,
            &SecretValues::new(["secret".to_owned()]),
            format,
            &mut tempfile::tempfile,
        )
        .unwrap();
        let mut bytes = Vec::new();
        File::open(private.path())
            .unwrap()
            .read_to_end(&mut bytes)
            .unwrap();
        assert_eq!(facts.persisted_bytes, bytes.len() as u64);
        assert_eq!(
            facts.persisted_sha256,
            <[u8; 32]>::from(Sha256::digest(&bytes))
        );
        assert!(facts.changed);
        assert_eq!(output.stream_position().unwrap(), 0);
    }
}

#[test]
fn secret_one_preserves_numeric_boolean_null_and_raw_precision() {
    let raw = br#"{"version":1,"large":123456789012345678901234567890,"one":1.000e+1,"yes":true,"no":null,"text":"1"}"#;
    let projected = project(raw, &["1"], ProjectionFormat::Json);
    let text = String::from_utf8(projected).unwrap();
    assert!(text.contains("\"version\":1"));
    assert!(text.contains("123456789012345678901234567890"));
    assert!(text.contains("1.000e+1"));
    assert!(text.contains("\"yes\":true,\"no\":null"));
    assert!(text.contains("\"text\":\"[REDACTED:env-sourced]\""));
}

#[test]
fn decoded_equivalent_unicode_surrogates_and_codec_spellings() {
    let raw =
        br#"{"text":"s\u0065cr\u0065t \uD83D\uDE80","escaped":"line\\nvalue","plain":"safe"}"#;
    let output = project(
        raw,
        &["secret", "🚀", "line\nvalue"],
        ProjectionFormat::Json,
    );
    let value: serde_json::Value = serde_json::from_slice(&output).unwrap();
    assert_eq!(
        value["text"],
        "[REDACTED:env-sourced] [REDACTED:env-sourced]"
    );
    assert_eq!(value["escaped"], "[REDACTED:env-sourced]");
    assert_eq!(value["plain"], "safe");
}

#[test]
fn duplicate_keys_and_projected_collisions_preserve_every_occurrence() {
    let raw = br#"{"secret":1,"[REDACTED:env-sourced]":2,"s\u0065cret":3,"secret#1":4,"plain":5}"#;
    let output = project(raw, &["secret"], ProjectionFormat::Json);
    let text = String::from_utf8(output).unwrap();
    assert_eq!(text.matches("\"[REDACTED:env-sourced]#1\"").count(), 2);
    assert!(text.contains("\"[REDACTED:env-sourced]\":2"));
    assert!(text.contains(":1,") && text.contains(":3,") && text.contains(":4,"));
    assert!(text.contains("\"plain\":5"));
    // A syntactically valid projection with changed keys is NOT a provider-loadability claim.
    let input = held(raw);
    let mut output = tempfile::tempfile().unwrap();
    let facts = project_member(
        &input,
        0,
        raw.len() as u64,
        &mut output,
        &SecretValues::new(["secret".to_owned()]),
        ProjectionFormat::Json,
        &mut tempfile::tempfile,
    )
    .unwrap();
    assert!(facts.keys_changed);
}

#[test]
fn many_colliding_keys_reserve_originals_and_allocate_suffixes_monotonically() {
    use std::fmt::Write as _;
    const COUNT: usize = 1024;
    let mut source = String::from("{");
    for index in 0..COUNT {
        let name = format!("{index:010b}").replace('0', "a").replace('1', "b");
        write!(source, "\"{name}\":{index},").unwrap();
    }
    for ordinal in 1..=COUNT {
        write!(
            source,
            "\"[REDACTED:env-sourced]#{ordinal}\":{},",
            10000 + ordinal
        )
        .unwrap();
    }
    source.push_str("\"[REDACTED:env-sourced]\":9999}");
    let output = project(source.as_bytes(), &["a", "b"], ProjectionFormat::Json);
    let repeated = project(source.as_bytes(), &["a", "b"], ProjectionFormat::Json);
    assert_eq!(output, repeated);
    let value: serde_json::Value = serde_json::from_slice(&output).unwrap();
    assert_eq!(value.as_object().unwrap().len(), 2 * COUNT + 1);
    for index in 0..COUNT {
        assert_eq!(
            value[format!("[REDACTED:env-sourced]#{}", COUNT + index + 1)],
            index
        );
    }
    for ordinal in 1..=COUNT {
        assert_eq!(
            value[format!("[REDACTED:env-sourced]#{ordinal}")],
            10000 + ordinal
        );
    }
    assert_eq!(value["[REDACTED:env-sourced]"], 9999);
}

#[test]
fn every_buffer_boundary_retains_decoded_matches() {
    // Shift the credential through every position around the private I/O buffer.
    for shift in 0..32 {
        let mut raw = b"{\"text\":\"".to_vec();
        raw.extend(std::iter::repeat_n(b'x', 8192 - 16 + shift));
        raw.extend_from_slice(br#"s\u0065cret\uD83D\uDE80tail"}"#);
        let output = project(&raw, &["secret🚀"], ProjectionFormat::Json);
        let value: serde_json::Value = serde_json::from_slice(&output).unwrap();
        assert!(
            value["text"]
                .as_str()
                .unwrap()
                .ends_with("[REDACTED:env-sourced]tail")
        );
    }
}

#[test]
fn very_large_jsonl_record_and_unbounded_nesting_use_private_spill() {
    let mut raw = b"{\"text\":\"".to_vec();
    raw.extend(std::iter::repeat_n(b'x', 2 * 1024 * 1024));
    raw.extend_from_slice(b"secret\"}\n");
    raw.extend(std::iter::repeat_n(b'[', 2048));
    raw.extend_from_slice(b"true");
    raw.extend(std::iter::repeat_n(b']', 2048));
    raw.push(b'\n');
    let input = held(&raw);
    let mut output = tempfile::tempfile().unwrap();
    let mut spills = 0;
    let facts = project_member(
        &input,
        0,
        raw.len() as u64,
        &mut output,
        &SecretValues::new(["secret".to_owned()]),
        ProjectionFormat::JsonLines,
        &mut || {
            spills += 1;
            tempfile::tempfile()
        },
    )
    .unwrap();
    assert!(facts.strings_changed);
    assert!(spills >= 4);
    assert!(facts.persisted_bytes > 2 * 1024 * 1024);
}

#[test]
fn member_range_does_not_read_neighbors_or_advance_original_cursor() {
    let input = held(b"secret{\"text\":\"safe\"}secret");
    let mut output = tempfile::tempfile().unwrap();
    let facts = project_member(
        &input,
        6,
        15,
        &mut output,
        &SecretValues::new(["secret".to_owned()]),
        ProjectionFormat::Json,
        &mut tempfile::tempfile,
    )
    .unwrap();
    assert!(!facts.changed);
    assert_eq!(input.try_clone().unwrap().stream_position().unwrap(), 0);
    let mut bytes = String::new();
    output.read_to_string(&mut bytes).unwrap();
    assert_eq!(bytes, "{\"text\":\"safe\"}");
}

#[cfg(windows)]
#[test]
fn windows_unshared_readonly_source_cursor_survives_success_and_failure() {
    use std::os::windows::fs::OpenOptionsExt;
    for (source, succeeds) in [
        (br#"{"text":"secret"}"#.as_slice(), true),
        (br#"{"text":"secret""#.as_slice(), false),
    ] {
        let mut named = tempfile::NamedTempFile::new().unwrap();
        named.write_all(source).unwrap();
        let path = named.into_temp_path();
        let mut input = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(&path)
            .unwrap();
        input.seek(SeekFrom::Start(3)).unwrap();
        let mut alias = input.try_clone().unwrap();
        let mut output = tempfile::tempfile().unwrap();
        let result = project_member(
            &input,
            0,
            source.len() as u64,
            &mut output,
            &SecretValues::new(["secret".to_owned()]),
            ProjectionFormat::Json,
            &mut tempfile::tempfile,
        );
        assert_eq!(result.is_ok(), succeeds);
        assert_eq!(alias.stream_position().unwrap(), 3);
        if succeeds {
            let mut text = String::new();
            output.read_to_string(&mut text).unwrap();
            assert_eq!(text, r#"{"text":"[REDACTED:env-sourced]"}"#);
        } else {
            assert_eq!(output.metadata().unwrap().len(), 0);
        }
    }
}

#[cfg(windows)]
#[test]
fn windows_held_reads_preserve_cursor_and_large_spill_append_integrity() {
    let text = "safe".repeat(8192);
    let source =
        format!(r#"{{"secret":1,"[REDACTED:env-sourced]":2,"text":"{text}secret","secret":3}}"#);
    let mut input = held(format!("prefix{source}neighbor-secret").as_bytes());
    input.seek(SeekFrom::Start(3)).unwrap();
    let mut alias = input.try_clone().unwrap();
    for format in [
        ProjectionFormat::Bytes,
        ProjectionFormat::Json,
        ProjectionFormat::JsonLines,
        ProjectionFormat::Detect,
    ] {
        let mut output = tempfile::tempfile().unwrap();
        let facts = project_member(
            &input,
            6,
            source.len() as u64,
            &mut output,
            &SecretValues::new(["secret".to_owned()]),
            format,
            &mut tempfile::tempfile,
        )
        .unwrap();
        assert_eq!(alias.stream_position().unwrap(), 3);
        let mut bytes = String::new();
        output.read_to_string(&mut bytes).unwrap();
        assert_eq!(facts.persisted_bytes, bytes.len() as u64);
        assert!(bytes.contains(&format!("{text}[REDACTED:env-sourced]")));
        if format != ProjectionFormat::Bytes {
            assert_eq!(bytes.matches("\"[REDACTED:env-sourced]#1\"").count(), 2);
            assert!(bytes.contains("\"[REDACTED:env-sourced]\":2"));
            let _: serde_json::Value = serde_json::from_str(&bytes).unwrap();
        }
    }
}

#[test]
fn invalid_truncated_and_spill_error_leave_no_projected_output() {
    for raw in [
        b"{\"x\":\"secret\",\"tail\": [".as_slice(),
        b"{\"x\":\"\\uD800\"}",
        b"{\"x\":1,}",
        b"[true,]",
        b"{\"x\":01}",
        b"{\"x\":\"\xff\"}",
    ] {
        let input = held(raw);
        let mut output = tempfile::tempfile().unwrap();
        assert!(
            project_member(
                &input,
                0,
                raw.len() as u64,
                &mut output,
                &SecretValues::new(["secret".to_owned()]),
                ProjectionFormat::Json,
                &mut tempfile::tempfile
            )
            .is_err()
        );
        assert_eq!(output.metadata().unwrap().len(), 0);
        assert_eq!(output.stream_position().unwrap(), 0);
    }
    let input = held(br#"{"text":"secret"}"#);
    let mut output = tempfile::tempfile().unwrap();
    let mut count = 0;
    assert!(
        project_member(
            &input,
            0,
            input.metadata().unwrap().len(),
            &mut output,
            &SecretValues::default(),
            ProjectionFormat::Json,
            &mut || {
                count += 1;
                if count == 4 {
                    Err(io::Error::other("injected private spill failure"))
                } else {
                    tempfile::tempfile()
                }
            }
        )
        .is_err()
    );
    assert_eq!(output.metadata().unwrap().len(), 0);
}

#[test]
fn strict_jsonl_does_not_label_blank_physical_lines_as_records() {
    for raw in [b"{}\n\n{}\n".as_slice(), b"\n{}", b"{}\n  ", b" \t\r"] {
        let input = held(raw);
        let mut output = tempfile::tempfile().unwrap();
        assert!(
            project_member(
                &input,
                0,
                raw.len() as u64,
                &mut output,
                &SecretValues::default(),
                ProjectionFormat::JsonLines,
                &mut tempfile::tempfile
            )
            .is_err()
        );
        assert_eq!(output.metadata().unwrap().len(), 0);
    }
    let input = held(b"{}\n\n{}\n");
    let mut output = tempfile::tempfile().unwrap();
    let facts = project_member(
        &input,
        0,
        7,
        &mut output,
        &SecretValues::default(),
        ProjectionFormat::Detect,
        &mut tempfile::tempfile,
    )
    .unwrap();
    assert_eq!(facts.syntax, ProjectionSyntax::Mixed);
    assert_eq!(facts.json_documents, 2);
    assert_eq!(facts.withheld_segments, 1);
    assert_eq!(facts.withheld_bytes, 1);
    assert_eq!(facts.withheld_lines, 1);
    let mut bytes = String::new();
    output.read_to_string(&mut bytes).unwrap();
    assert_eq!(
        bytes,
        "{}\n[WITHHELD:unprojectable-fragment bytes=1 lines=1]\n{}\n"
    );
    let input = held(b" \t\r");
    let mut output = tempfile::tempfile().unwrap();
    let facts = project_member(
        &input,
        0,
        3,
        &mut output,
        &SecretValues::default(),
        ProjectionFormat::Detect,
        &mut tempfile::tempfile,
    )
    .unwrap();
    assert_eq!(facts.syntax, ProjectionSyntax::Opaque);
    assert_eq!(facts.json_documents, 0);
    assert_eq!(facts.withheld_bytes, 3);
    let input = held(b"");
    let mut output = tempfile::tempfile().unwrap();
    let facts = project_member(
        &input,
        0,
        0,
        &mut output,
        &SecretValues::default(),
        ProjectionFormat::JsonLines,
        &mut tempfile::tempfile,
    )
    .unwrap();
    assert_eq!(facts.json_documents, 0);
}

#[test]
fn detect_qualifies_whole_json_and_jsonl_from_bytes_not_names() {
    for (raw, syntax, count) in [
        (
            b"{\n\"version\":1,\"text\":\"s\\u0065cret\"\n}".as_slice(),
            ProjectionSyntax::Json,
            1,
        ),
        (
            b"{\"version\":1}\r\n{\"text\":\"s\\u0065cret\"}\n".as_slice(),
            ProjectionSyntax::JsonLines,
            2,
        ),
    ] {
        let input = held(raw);
        let mut output = tempfile::tempfile().unwrap();
        let facts = project_member(
            &input,
            0,
            raw.len() as u64,
            &mut output,
            &SecretValues::new(["secret".to_owned()]),
            ProjectionFormat::Detect,
            &mut tempfile::tempfile,
        )
        .unwrap();
        assert_eq!(facts.syntax, syntax);
        assert_eq!(facts.json_documents, count);
        assert_eq!(facts.withheld_segments, 0);
        let mut text = String::new();
        output.read_to_string(&mut text).unwrap();
        assert!(!text.contains("s\\u0065cret"));
        assert!(text.contains("\"version\":1"));
    }
}

#[test]
fn detect_preserves_valid_mixed_records_but_withholds_ambiguous_fragments() {
    let raw = b"diagnostic secret\n{\"type\":\"result\",\"total_cost_usd\":1}\n{\"text\":\"s\\u0065cret\"}\n{\"truncated\":\"s\\u0065cret\n\xffunknown";
    let input = held(raw);
    let mut output = tempfile::tempfile().unwrap();
    let facts = project_member(
        &input,
        0,
        raw.len() as u64,
        &mut output,
        &SecretValues::new(["secret".to_owned(), "1".to_owned()]),
        ProjectionFormat::Detect,
        &mut tempfile::tempfile,
    )
    .unwrap();
    assert_eq!(facts.syntax, ProjectionSyntax::Mixed);
    assert_eq!(facts.json_documents, 2);
    assert_eq!(facts.opaque_segments, 2);
    assert_eq!(facts.withheld_segments, 2);
    assert_eq!(facts.withheld_lines, 3);
    assert!(facts.withheld_bytes > 0);
    let mut text = String::new();
    output.read_to_string(&mut text).unwrap();
    assert!(text.contains("\"type\":\"result\",\"total_cost_usd\":1"));
    assert!(text.contains("\"text\":\"[REDACTED:env-sourced]\""));
    assert!(
        !text.contains("secret") && !text.contains("s\\u0065cret") && !text.contains("unknown")
    );
    let public = serde_json::to_value(&facts).unwrap();
    assert!(public.get("original_sha256").is_none());
    assert!(public.get("persisted_sha256").is_some());
    assert_eq!(public["syntax"], "mixed");
}

#[test]
fn detect_withholds_opaque_cross_line_secrets_without_fingerprints() {
    let raw = b"head first\nsecond tail\n";
    let input = held(raw);
    let mut output = tempfile::tempfile().unwrap();
    let facts = project_member(
        &input,
        0,
        raw.len() as u64,
        &mut output,
        &SecretValues::new(["first\nsecond".to_owned()]),
        ProjectionFormat::Detect,
        &mut tempfile::tempfile,
    )
    .unwrap();
    assert_eq!(facts.syntax, ProjectionSyntax::Opaque);
    assert_eq!(facts.withheld_bytes, raw.len() as u64);
    assert_eq!(facts.withheld_lines, 2);
    let mut text = String::new();
    output.read_to_string(&mut text).unwrap();
    assert_eq!(
        text,
        format!(
            "[WITHHELD:unprojectable-fragment bytes={} lines=2]\n",
            raw.len()
        )
    );
    assert!(!format!("{facts:?}").contains("original_sha256"));
}

#[test]
fn detect_never_downgrades_spill_io_errors_to_opaque_content() {
    let raw = b"plain diagnostic\n{}\n";
    let input = held(raw);
    let mut output = tempfile::tempfile().unwrap();
    let mut calls = 0;
    let error = project_member(
        &input,
        0,
        raw.len() as u64,
        &mut output,
        &SecretValues::default(),
        ProjectionFormat::Detect,
        &mut || {
            calls += 1;
            if calls == 3 {
                Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "private spill failure",
                ))
            } else {
                tempfile::tempfile()
            }
        },
    )
    .unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    assert!(!error.to_string().contains("private spill failure"));
    assert_eq!(output.metadata().unwrap().len(), 0);
}

#[cfg(unix)]
#[test]
fn resource_errno_survives_projection_without_diagnostic_content() {
    use aiperf_core::fsio::artifact_file::is_resource_unavailable;
    for errno in [
        libc::ENOSPC,
        libc::EDQUOT,
        libc::EIO,
        libc::EMFILE,
        libc::ENFILE,
    ] {
        for nested in [false, true] {
            let input = held(b"{}");
            let mut output = tempfile::tempfile().unwrap();
            let error = project_member(
                &input,
                0,
                2,
                &mut output,
                &SecretValues::default(),
                ProjectionFormat::Json,
                &mut || {
                    let error = io::Error::from_raw_os_error(errno);
                    Err(if nested {
                        io::Error::other(error)
                    } else {
                        error
                    })
                },
            )
            .unwrap_err();
            assert_eq!(error.raw_os_error(), Some(errno));
            assert!(is_resource_unavailable(&error));
            assert_eq!(output.metadata().unwrap().len(), 0);
        }
    }
    let input = held(b"{}");
    let mut output = tempfile::tempfile().unwrap();
    let error = project_member(
        &input,
        0,
        2,
        &mut output,
        &SecretValues::default(),
        ProjectionFormat::Json,
        &mut || Err(io::Error::other("private-secret ENOSPC")),
    )
    .unwrap_err();
    assert!(!is_resource_unavailable(&error));
    assert!(!error.to_string().contains("private-secret"));
}

#[cfg(unix)]
#[test]
fn cleanup_failure_retains_first_boundary_and_never_becomes_optional_resource() {
    use aiperf_core::fsio::artifact_file::is_resource_unavailable;
    for errno in [libc::EINVAL, libc::ENOSPC] {
        let file = tempfile::NamedTempFile::new().unwrap();
        let mut output = File::open(file.path()).unwrap();
        let input = held(b"{}");
        let error = project_member(
            &input,
            0,
            2,
            &mut output,
            &SecretValues::default(),
            ProjectionFormat::Json,
            &mut || Err(io::Error::from_raw_os_error(errno)),
        )
        .unwrap_err();
        assert!(!is_resource_unavailable(&error));
        let failure = error.get_ref().unwrap();
        let original = failure
            .source()
            .unwrap()
            .downcast_ref::<io::Error>()
            .unwrap();
        assert_eq!(original.raw_os_error(), Some(errno));
    }
}

#[cfg(unix)]
#[test]
fn nested_detect_cleanup_failure_never_collapses_to_earlier_resource_errno() {
    use aiperf_core::fsio::artifact_file::is_resource_unavailable;
    let readonly = tempfile::NamedTempFile::new().unwrap();
    let input = held(b"{}");
    let mut output = tempfile::tempfile().unwrap();
    let mut calls = 0;
    let error = project_member(
        &input,
        0,
        2,
        &mut output,
        &SecretValues::default(),
        ProjectionFormat::Detect,
        &mut || {
            calls += 1;
            match calls {
                3 => File::open(readonly.path()),
                4 => Err(io::Error::from_raw_os_error(libc::ENOSPC)),
                _ => tempfile::tempfile(),
            }
        },
    )
    .unwrap_err();
    assert!(!is_resource_unavailable(&error));
    assert!(error.to_string().contains("cleanup failed"));
    let original = error
        .get_ref()
        .unwrap()
        .source()
        .unwrap()
        .downcast_ref::<io::Error>()
        .unwrap();
    assert_eq!(original.raw_os_error(), Some(libc::ENOSPC));
    assert_eq!(output.metadata().unwrap().len(), 0);
}

#[test]
fn independent_jsonl_objects_reserve_only_their_own_keys() {
    let mut raw = Vec::new();
    for _ in 0..2048 {
        raw.extend_from_slice(
            br#"{"secret":1,"nested":{"secret":2,"secret":3},"[REDACTED:env-sourced]":4}"#,
        );
        raw.push(b'\n');
    }
    let output = project(&raw, &["secret"], ProjectionFormat::JsonLines);
    let text = String::from_utf8(output).unwrap();
    assert_eq!(text.matches("\"[REDACTED:env-sourced]#1\":1").count(), 2048);
    assert_eq!(text.matches("\"[REDACTED:env-sourced]\":2").count(), 2048);
    assert_eq!(text.matches("\"[REDACTED:env-sourced]\":3").count(), 2048);
}

#[test]
fn unchanged_lexemes_and_large_keys_survive_without_a_token_cap() {
    let raw = b" { \"text\" : \"\\u0073afe\", \"number\": -0.00E+0002, \"text\": \"safe\" } ";
    assert_eq!(project(raw, &["absent"], ProjectionFormat::Json), raw);
    let mut raw = b"{\"".to_vec();
    raw.extend(std::iter::repeat_n(b'x', 128 * 1024));
    raw.extend_from_slice(b"secret\":true}");
    let output = project(&raw, &["secret"], ProjectionFormat::Json);
    assert!(output.ends_with(b"[REDACTED:env-sourced]\":true}"));
}

#[test]
fn long_overlapping_chain_uses_one_original_span_union() {
    let mut raw = b"\"".to_vec();
    raw.extend(std::iter::repeat_n(b'a', 128 * 1024));
    raw.push(b'"');
    assert_eq!(
        project(&raw, &["aa"], ProjectionFormat::Json),
        b"\"[REDACTED:env-sourced]\""
    );
}

#[test]
fn opaque_byte_projection_matches_original_overlap_adjacency_and_markers() {
    let secrets = SecretValues::new([
        "abab".to_owned(),
        "baba".to_owned(),
        "xy".to_owned(),
        "z".to_owned(),
    ]);
    for shift in 0..20 {
        let mut bytes = vec![b'!'; 8192 - 10 + shift];
        bytes.extend_from_slice(b"abababaxyz[REDACTED:env-sourced]\xff");
        let expected = secrets.redact_bytes_with_offsets(&bytes, &[]).0;
        let input = held(&bytes);
        let mut output = tempfile::tempfile().unwrap();
        project_member(
            &input,
            0,
            bytes.len() as u64,
            &mut output,
            &secrets,
            ProjectionFormat::Bytes,
            &mut tempfile::tempfile,
        )
        .unwrap();
        let mut actual = Vec::new();
        output.read_to_end(&mut actual).unwrap();
        assert_eq!(actual, expected);
    }
}
