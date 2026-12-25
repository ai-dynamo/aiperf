// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Plain-only JSONL readers stay plain.
//!
//! `raw_payload`, `random_pool` and `sagemaker_data_capture` read their local
//! source exactly as authored: they never magic-sniff gzip and never consult
//! `AIPERF_DATASET_MAX_DECODED_BYTES` on their explicit paths (the contract
//! stated in `aiperf_workloads::dataset::loader::file`). A streaming reader that sniffed
//! gzip would accept input outside these plain-only contracts, and consulting
//! the gzip ceiling would make irrelevant environment values reject plain input.
//! Both boundaries are pinned here.
//!
//! Each assertion is paired with the gzip-capable reader on the same bytes, so
//! a reader that rejected everything (or an environment that never took
//! effect) cannot make these tests pass vacuously.

use std::path::{Path, PathBuf};

use aiperf_workloads::dataset::error::DatasetError;
use aiperf_workloads::dataset::loader::{
    DatasetLoader, DatasetSource, LoadConfig, gzip_jsonl_rows, jsonl_rows,
};
use aiperf_workloads::dataset::loaders::{
    RandomPoolDatasetLoader, RawPayloadDatasetLoader, SageMakerDataCaptureDatasetLoader,
};

const MAX_DECODED_BYTES_ENV: &str = "AIPERF_DATASET_MAX_DECODED_BYTES";

/// CRC-32 (IEEE 802.3), the checksum a gzip trailer carries.
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// One RFC 1952 gzip member holding `payload` as a single stored block.
///
/// Written by hand so the test needs no compressor dependency; a stored block
/// is still a real gzip stream, and the trailer CRC is what the reader
/// validates.
fn gzip_stored(payload: &[u8]) -> Vec<u8> {
    let length = u16::try_from(payload.len()).expect("stored block fits one gzip member");
    let mut gzip = vec![0x1f, 0x8b, 0x08, 0x00, 0, 0, 0, 0, 0x00, 0xff];
    // BFINAL = 1, BTYPE = 00 (stored), then the padded LEN/NLEN pair.
    gzip.push(0x01);
    gzip.extend_from_slice(&length.to_le_bytes());
    gzip.extend_from_slice(&(!length).to_le_bytes());
    gzip.extend_from_slice(payload);
    gzip.extend_from_slice(&crc32(payload).to_le_bytes());
    gzip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    gzip
}

fn write_file(directory: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let path = directory.join(name);
    std::fs::write(&path, bytes).expect("write fixture");
    path
}

#[cfg(unix)]
#[test]
fn plain_jsonl_follows_regular_symlinks_and_refuses_fifos_without_blocking() {
    use std::os::unix::fs::symlink;

    let directory = tempfile::tempdir().expect("tempdir");
    let regular = write_file(
        directory.path(),
        "regular.jsonl",
        br#"{"text":"hello"}
"#,
    );
    let regular_link = directory.path().join("regular-link.jsonl");
    symlink(&regular, &regular_link).expect("symlink to a regular JSONL file");
    let rows = jsonl_rows(&DatasetSource::Path(regular_link)).expect("follow a regular symlink");
    assert_eq!(rows.len(), 1);

    let fifo = directory.path().join("fifo.jsonl");
    let name = std::ffi::CString::new(fifo.as_os_str().as_encoded_bytes()).unwrap();
    // SAFETY: the CString is NUL-terminated and lives through mkfifo.
    assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
    let fifo_link = directory.path().join("fifo-link.jsonl");
    symlink(&fifo, &fifo_link).expect("symlink to a FIFO");

    for path in [fifo, fifo_link] {
        let (sender, receiver) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let _ = sender.send(jsonl_rows(&DatasetSource::Path(path)));
        });
        let result = receiver
            .recv_timeout(std::time::Duration::from_secs(1))
            .expect("a writerless FIFO must be refused without blocking");
        assert!(
            matches!(&result, Err(DatasetError::Io(error)) if error.kind() == std::io::ErrorKind::InvalidData),
            "a FIFO is not a regular dataset file: {result:?}"
        );
        worker.join().expect("loader thread must finish");
    }
}

#[tokio::test]
async fn plain_only_formats_reject_a_gzip_file() {
    let directory = tempfile::tempdir().expect("tempdir");
    let payload = br#"{"messages":[{"role":"user","content":"hi"}]}"#;
    let path = write_file(directory.path(), "rows.jsonl", &gzip_stored(payload));

    // The bytes are a valid gzip member: the gzip-capable whole-file reader
    // decodes them. Only the plain-only readers are expected to reject.
    let decoded = gzip_jsonl_rows(&DatasetSource::Path(path.clone())).expect("valid gzip member");
    assert_eq!(decoded.len(), 1);
    assert_eq!(decoded[0].wire.as_deref(), Some(&payload[..]));

    let plain = jsonl_rows(&DatasetSource::Path(path.clone()));
    assert!(
        matches!(&plain, Err(DatasetError::Validation(message)) if message.contains("invalid JSON")),
        "the whole-file plain reader must see the raw gzip bytes as malformed JSON, got: {plain:?}"
    );

    let raw_payload = RawPayloadDatasetLoader
        .load(&LoadConfig::new(DatasetSource::Path(path.clone())))
        .await;
    assert!(
        matches!(&raw_payload, Err(DatasetError::Validation(message)) if message.contains("invalid JSON")),
        "raw_payload is plain-only and must reject a gzip file, got: {raw_payload:?}"
    );

    let random_pool = RandomPoolDatasetLoader
        .load(&LoadConfig::new(DatasetSource::Path(path.clone())))
        .await;
    assert!(
        matches!(&random_pool, Err(DatasetError::Validation(message)) if message.contains("invalid JSON")),
        "random_pool is plain-only and must reject a gzip file, got: {random_pool:?}"
    );

    let sagemaker = SageMakerDataCaptureDatasetLoader
        .load(&LoadConfig::new(DatasetSource::Path(path)))
        .await;
    assert!(
        matches!(&sagemaker, Err(DatasetError::Validation(message)) if message.contains("invalid JSON")),
        "sagemaker_data_capture is plain-only and must reject a gzip file, got: {sagemaker:?}"
    );
}

#[tokio::test]
async fn plain_only_formats_ignore_the_decoded_byte_ceiling() {
    // The ceiling variable is process-global and read live, so this test runs
    // in a fresh process with a deliberately unparseable value.
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::plain_only_formats_ignore_the_decoded_byte_ceiling"
        ),
        &[(MAX_DECODED_BYTES_ENV, Some("not-a-number"))],
    ) {
        return;
    }

    let directory = tempfile::tempdir().expect("tempdir");
    let raw_payload_path = write_file(
        directory.path(),
        "raw.jsonl",
        br#"{"messages":[{"role":"user","content":"hi"}]}
"#,
    );
    let random_pool_path = write_file(directory.path(), "pool.jsonl", b"{\"texts\":[\"hello\"]}\n");
    let sagemaker_path = write_file(
        directory.path(),
        "capture.jsonl",
        br#"{"captureData":{"endpointInput":{"data":"{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}","encoding":"JSON"},"endpointOutput":{"data":"{\"usage\":{\"prompt_tokens\":4}}","encoding":"JSON"}},"eventMetadata":{"eventId":"e1","inferenceTime":"2026-04-29T00:03:18Z"}}
"#,
    );

    // The variable is genuinely consulted by gzip-capable readers, even on
    // plain input — so a passing plain read below proves it was not consulted
    // on the plain-only path, not that the environment was ignored wholesale.
    let gzip_capable = gzip_jsonl_rows(&DatasetSource::Path(raw_payload_path.clone()));
    assert!(
        matches!(
            &gzip_capable,
            Err(DatasetError::Environment(error)) if error.var() == MAX_DECODED_BYTES_ENV
        ),
        "the gzip-capable reader must reject a malformed ceiling value, got: {gzip_capable:?}"
    );

    let raw_payload = RawPayloadDatasetLoader
        .load(&LoadConfig::new(DatasetSource::Path(raw_payload_path)))
        .await
        .expect("raw_payload is plain-only and must not consult the decoded-byte ceiling");
    assert_eq!(raw_payload.len(), 1);

    let random_pool = RandomPoolDatasetLoader
        .load(&LoadConfig::new(DatasetSource::Path(random_pool_path)))
        .await
        .expect("random_pool is plain-only and must not consult the decoded-byte ceiling");
    assert_eq!(random_pool.len(), 1);

    let sagemaker = SageMakerDataCaptureDatasetLoader
        .load(&LoadConfig::new(DatasetSource::Path(sagemaker_path)))
        .await
        .expect(
            "sagemaker_data_capture is plain-only and must not consult the decoded-byte ceiling",
        );
    assert_eq!(sagemaker.len(), 1);
}
