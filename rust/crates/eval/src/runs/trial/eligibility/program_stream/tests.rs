// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! File framing controls only, not Oracle execution, semantic eligibility or grading proof.

use super::*;
use std::io::{BufReader, Cursor};

fn path(name: &str) -> RunRelativePath {
    RunRelativePath::new(name).unwrap()
}

fn stream(bytes: &[u8]) -> Vec<u8> {
    let root = tempfile::tempdir().unwrap();
    let held = aiperf_core::fsio::artifact_file::open_directory_no_follow(root.path()).unwrap();
    aiperf_core::fsio::artifact_file::write_create_new_at(&held, "original", bytes).unwrap();
    let mut writer = ProgramStreamWriter::new(Vec::new()).unwrap();
    writer
        .file(&held, "original", &path("step-0/private"))
        .unwrap();
    writer.finish().unwrap()
}

fn read(bytes: Vec<u8>) -> anyhow::Result<Vec<u8>> {
    let mut reader = ProgramStreamReader::new(Cursor::new(bytes))?;
    let (result, _) = reader.file(&path("step-0/private"), |body, _| {
        let mut data = Vec::new();
        body.read_to_end(&mut data)?;
        Ok(data)
    })?;
    reader.finish()?;
    Ok(result)
}

#[test]
fn private_bytes_and_empty_files_round_trip_without_path_extraction() {
    for data in [
        Vec::new(),
        (0..CHUNK_BYTES + 3).map(|index| index as u8).collect(),
    ] {
        assert_eq!(read(stream(&data)).unwrap(), data);
    }
    let mut reader = ProgramStreamReader::new(Cursor::new(stream(b"private bytes"))).unwrap();
    assert!(
        reader
            .file(&path("foreign/record"), |_, _| -> anyhow::Result<()> {
                panic!("foreign file must not be consumed")
            })
            .is_err()
    );
}

#[test]
fn malformed_unknown_incomplete_and_reordered_frames_refuse() {
    let original = stream(b"original private bytes");
    let rows: Vec<serde_json::Value> = original
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_slice(line).unwrap())
        .collect();
    for mutation in [
        "unknown",
        "digest",
        "length",
        "chunk",
        "extra",
        "missing",
        "reordered",
        "unterminated",
        "trailing",
    ] {
        let mut rows = rows.clone();
        match mutation {
            "unknown" => rows[2]["unknown"] = serde_json::json!(true),
            "digest" => rows[3]["sha256"] = serde_json::json!("0".repeat(64)),
            "length" => rows[1]["length"] = serde_json::json!(1),
            "chunk" => rows[2]["bytes"] = serde_json::json!([]),
            "extra" => rows.insert(4, rows[1].clone()),
            "missing" => {
                rows.pop();
            }
            "reordered" => rows.swap(1, 2),
            "unterminated" | "trailing" => {}
            _ => panic!("unexpected test case"),
        }
        let mut bytes = Vec::new();
        for row in rows {
            serde_json::to_writer(&mut bytes, &row).unwrap();
            bytes.push(b'\n');
        }
        if mutation == "unterminated" {
            bytes.pop();
        }
        if mutation == "trailing" {
            bytes.extend_from_slice(b"foreign");
        }
        assert!(read(bytes).is_err(), "{mutation}");
    }
}

#[test]
fn duplicate_file_lineage_is_not_a_second_original() {
    let root = tempfile::tempdir().unwrap();
    let held = aiperf_core::fsio::artifact_file::open_directory_no_follow(root.path()).unwrap();
    aiperf_core::fsio::artifact_file::write_create_new_at(&held, "original", b"bytes").unwrap();
    let mut writer = ProgramStreamWriter::new(Vec::new()).unwrap();
    writer
        .file(&held, "original", &path("step-0/private"))
        .unwrap();
    assert!(
        writer
            .file(&held, "original", &path("step-0/private"))
            .is_err()
    );
    let mut reader = ProgramStreamReader::new(Cursor::new(writer.finish().unwrap())).unwrap();
    reader.file(&path("step-0/private"), |_, _| Ok(())).unwrap();
    assert!(reader.file(&path("step-0/private"), |_, _| Ok(())).is_err());
}

#[test]
fn fixed_chunks_stream_past_the_document_bound_without_a_file_cap() {
    let root = tempfile::tempdir().unwrap();
    let held = aiperf_core::fsio::artifact_file::open_directory_no_follow(root.path()).unwrap();
    let original = aiperf_core::fsio::artifact_file::create_new_file_at(&held, "original").unwrap();
    let length = 64 * 1024 * 1024 + 1;
    original.set_len(length).unwrap();
    original.sync_all().unwrap();
    let output = aiperf_core::fsio::artifact_file::create_new_file_at(&held, "stream").unwrap();
    let mut writer = ProgramStreamWriter::new(output).unwrap();
    writer
        .file(&held, "original", &path("step-0/private"))
        .unwrap();
    writer.finish().unwrap().sync_all().unwrap();
    let input = aiperf_core::fsio::artifact_file::open_regular_file_at(&held, "stream").unwrap();
    let mut reader = ProgramStreamReader::new(BufReader::new(input)).unwrap();
    let (copied, identity) = reader
        .file(&path("step-0/private"), |body, framed_length| {
            assert_eq!(framed_length, length);
            Ok(io::copy(body, &mut io::sink())?)
        })
        .unwrap();
    assert_eq!(copied, length);
    assert_eq!(identity.length, length);
    reader.finish().unwrap();
}
