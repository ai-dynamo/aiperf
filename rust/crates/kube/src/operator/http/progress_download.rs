// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Streaming download helpers for [`crate::operator::http::progress_client::ProgressClient`].
//!
//! The port of the Python AIPerf operator's progress-download helpers: response bodies
//! stream to disk with optional zstd passthrough/transcoding, and every write
//! is atomic — staged at a `<name>.part` sibling and `rename`d onto the final
//! name only after the body completes, so readers gated on file existence
//! (the sweep-aggregate harvest checking `aggregate.json`) never observe a
//! truncated file. On failure the `.part` file is removed and the final path
//! is left untouched.
//!
//! The writers are generic over the chunk stream so unit tests feed canned
//! bytes without standing up an HTTP server.

use std::ffi::OsString;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use bytes::Bytes;
use futures::Stream;
use futures::StreamExt as _;
use tokio::io::AsyncWriteExt as _;

/// A failure inside a download's streaming write.
///
/// The variants preserve the Python exception taxonomy, which decides what
/// [`crate::operator::http::progress_client::ProgressClient::download_result_file`] catches:
/// `Zstd`, `Io`, and `Transport` are caught (the download reports `false`),
/// while `Gzip` is not — `zlib.error` is not in the Python `except
/// (aiohttp.ClientError, OSError, zstd.ZstdError)` tuple and propagates.
#[derive(Debug, thiserror::Error)]
pub enum DownloadWriteError {
    /// A zstd decode (or transcode-side encode) failure.
    #[error("zstd stream failed: {0}")]
    Zstd(std::io::Error),
    /// A gzip stream failure — propagates like Python's `zlib.error`.
    #[error("gzip stream failed: {0}")]
    Gzip(std::io::Error),
    /// A filesystem failure.
    #[error("I/O: {0}")]
    Io(std::io::Error),
    /// A transport read failure mid-body.
    #[error("transport read failed: {0}")]
    Transport(String),
}

/// The documented `Environment.COMPRESSION.ZSTD_LEVEL` default.
const DEFAULT_ZSTD_LEVEL: i32 = 3;

/// The zstd level a download's on-disk re-compression uses.
///
/// [`aiperf_core::env::validate_compression_settings`] ran before the operator
/// accepted any work, so a served download cannot reach the fallback; a writer
/// invoked directly (a unit test) keeps the documented default rather than
/// failing a response, matching the oracle, which refuses at import and never
/// serves a request at all.
fn served_zstd_level() -> i32 {
    aiperf_core::env::compression_zstd_level().unwrap_or(DEFAULT_ZSTD_LEVEL)
}

/// A `<name>.part` staging file removed on drop.
///
/// Python's `finally: part_path.unlink(missing_ok=True)` — which also covers
/// a cancelled download (a dropped future never reaches post-await cleanup).
/// The rename already consumed the path on success, so the removal is a
/// no-op there; `missing_ok=True` semantics throughout.
struct PartCleanup(PathBuf);

impl Drop for PartCleanup {
    fn drop(&mut self) {
        // Synchronous unlink: `Drop` cannot await, and a best-effort remove
        // is exactly the Python `missing_ok` semantics.
        let _ = std::fs::remove_file(&self.0);
    }
}

/// A streaming decompressor for a response's `Content-Encoding`.
///
/// The port of the Python `StreamingDecompressor` protocol satisfied by
/// `zstd.ZstdDecompressionObj` and `zlib.decompressobj()`: feed compressed
/// chunks, collect decompressed bytes, and `flush` at end of stream.
pub enum StreamingDecompressor {
    /// `Content-Encoding: zstd`.
    Zstd(Option<zstd::stream::write::Decoder<'static, Vec<u8>>>),
    /// `Content-Encoding: gzip`, including every concatenated member.
    /// Unlike Python's first-member-only decoder, native validates all members
    /// and rejects truncated streams or trailing bytes, including zero padding.
    /// This strict trailing-byte policy is not a claim of full RFC acceptance.
    Gzip(Option<flate2::write::MultiGzDecoder<Vec<u8>>>),
}

impl StreamingDecompressor {
    /// Decompress one chunk, returning the bytes it produced.
    ///
    /// # Errors
    ///
    /// `Zstd` for a corrupt zstd stream, `Gzip` for a corrupt gzip stream.
    pub fn decompress(&mut self, chunk: &[u8]) -> Result<Vec<u8>, DownloadWriteError> {
        match self {
            Self::Zstd(decoder) => {
                let decoder = decoder
                    .as_mut()
                    .ok_or_else(|| DownloadWriteError::Zstd(already_finished()))?;
                decoder.write_all(chunk).map_err(DownloadWriteError::Zstd)?;
                // `zio::Writer` accumulates the decoder's output in its own
                // buffer and only forwards it to the inner writer on the next
                // `write` or `flush`. Without this drain the call would return
                // the *previous* chunk's bytes — and nothing at all for the
                // first chunk — leaving a single-chunk body's payload to
                // `flush` alone. Draining per chunk keeps each call's result
                // its own, so a body's bytes are written as they are produced
                // rather than deferred to the end-of-stream drain.
                decoder.flush().map_err(DownloadWriteError::Zstd)?;
                Ok(std::mem::take(decoder.get_mut()))
            }
            Self::Gzip(decoder) => {
                let decoder = decoder
                    .as_mut()
                    .ok_or_else(|| DownloadWriteError::Gzip(already_finished()))?;
                decoder.write_all(chunk).map_err(DownloadWriteError::Gzip)?;
                // Attribute decoded output to the chunk that produced it and
                // drain the decoder's buffer per chunk instead of retaining a
                // whole response. Earlier members' checksums and lengths are
                // checked at decoder member boundaries; the last is checked by
                // `StreamingDecompressor::flush` calling `finish`. This drain
                // is not what makes the saved file complete.
                decoder.flush().map_err(DownloadWriteError::Gzip)?;
                Ok(std::mem::take(decoder.get_mut()))
            }
        }
    }

    /// Drain any buffered output after the last chunk and validate the
    /// stream's trailer.
    ///
    /// # Errors
    ///
    /// As [`StreamingDecompressor::decompress`].
    pub fn flush(&mut self) -> Result<Vec<u8>, DownloadWriteError> {
        match self {
            Self::Zstd(decoder) => {
                let mut decoder = decoder
                    .take()
                    .ok_or_else(|| DownloadWriteError::Zstd(already_finished()))?;
                // `zio::Writer::flush` drives the raw decoder to drained;
                // `into_inner` returns the collected output.
                decoder.flush().map_err(DownloadWriteError::Zstd)?;
                Ok(decoder.into_inner())
            }
            Self::Gzip(decoder) => {
                let decoder = decoder
                    .take()
                    .ok_or_else(|| DownloadWriteError::Gzip(already_finished()))?;
                decoder.finish().map_err(DownloadWriteError::Gzip)
            }
        }
    }
}

fn already_finished() -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        "decompressor used after flush",
    )
}

/// Build a streaming decompressor for the given HTTP `Content-Encoding`.
///
/// Returns `None` for identity/unknown encodings so callers can skip the
/// decompress step without branching on the encoding string. Matching here is
/// exact after the native client's lowercase normalization: `x-gzip`,
/// parameterized codings, and compound codings pass through unchanged. This is
/// not blanket Python parity: native normalizes `GZIP` and decodes it, while the
/// oracle compares the raw header value and leaves `GZIP` undecoded.
///
/// # Errors
///
/// Fails if the decompressor cannot be initialized.
pub fn make_decompressor(
    content_encoding: &str,
) -> Result<Option<StreamingDecompressor>, DownloadWriteError> {
    match content_encoding {
        "zstd" => Ok(Some(StreamingDecompressor::Zstd(Some(
            zstd::stream::write::Decoder::new(Vec::new()).map_err(DownloadWriteError::Zstd)?,
        )))),
        "gzip" => Ok(Some(StreamingDecompressor::Gzip(Some(
            flate2::write::MultiGzDecoder::new(Vec::new()),
        )))),
        _ => Ok(None),
    }
}

/// `dest_path` with `suffix` appended to its file name (`<name>.zst`,
/// `<name>.part`). Byte-preserving for non-UTF-8 names.
fn sibling_with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.file_name().map(OsString::from).unwrap_or_default();
    name.push(suffix);
    match path.parent() {
        Some(parent) => parent.join(name),
        None => PathBuf::from(name),
    }
}

/// Atomically stream a zstd-encoded response body to `<name>.zst`.
pub async fn save_zstd_passthrough<S, E>(
    body: &mut S,
    dest_path: &Path,
) -> Result<(), DownloadWriteError>
where
    S: Stream<Item = Result<Bytes, E>> + Unpin,
    E: std::fmt::Display,
{
    let zst_path = sibling_with_suffix(dest_path, ".zst");
    let part_path = sibling_with_suffix(&zst_path, ".part");
    let _cleanup = PartCleanup(part_path.clone());
    async move {
        let mut file = tokio::fs::File::create(&part_path)
            .await
            .map_err(DownloadWriteError::Io)?;
        while let Some(chunk) = body.next().await {
            let chunk = chunk.map_err(|error| DownloadWriteError::Transport(error.to_string()))?;
            if !chunk.is_empty() {
                file.write_all(&chunk)
                    .await
                    .map_err(DownloadWriteError::Io)?;
            }
        }
        // `tokio::fs::File` hands writes to a blocking task, so `write_all`
        // can return before the bytes reach the file. Flush before the
        // rename, or the published file can be empty or truncated.
        file.flush().await.map_err(DownloadWriteError::Io)?;
        drop(file);
        tokio::fs::rename(&part_path, &zst_path)
            .await
            .map_err(DownloadWriteError::Io)?;
        Ok(())
    }
    .await
}

/// Atomically decompress the wire body and re-compress it as zstd, producing
/// `<name>.zst`.
pub async fn save_transcoded_zstd<S, E>(
    body: &mut S,
    dest_path: &Path,
    mut decompressor: Option<StreamingDecompressor>,
) -> Result<(), DownloadWriteError>
where
    S: Stream<Item = Result<Bytes, E>> + Unpin,
    E: std::fmt::Display,
{
    let zst_path = sibling_with_suffix(dest_path, ".zst");
    let part_path = sibling_with_suffix(&zst_path, ".part");
    let _cleanup = PartCleanup(part_path.clone());
    async move {
        let mut encoder = zstd::stream::write::Encoder::new(Vec::new(), served_zstd_level())
            .map_err(DownloadWriteError::Zstd)?;
        let mut file = tokio::fs::File::create(&part_path)
            .await
            .map_err(DownloadWriteError::Io)?;
        while let Some(chunk) = body.next().await {
            let chunk = chunk.map_err(|error| DownloadWriteError::Transport(error.to_string()))?;
            let data = match decompressor.as_mut() {
                Some(decompressor) => decompressor.decompress(&chunk)?,
                None => chunk.to_vec(),
            };
            if !data.is_empty() {
                encoder.write_all(&data).map_err(DownloadWriteError::Zstd)?;
                let compressed = std::mem::take(encoder.get_mut());
                if !compressed.is_empty() {
                    file.write_all(&compressed)
                        .await
                        .map_err(DownloadWriteError::Io)?;
                }
            }
        }
        if let Some(decompressor) = decompressor.as_mut() {
            let remaining = decompressor.flush()?;
            if !remaining.is_empty() {
                encoder
                    .write_all(&remaining)
                    .map_err(DownloadWriteError::Zstd)?;
                let compressed = std::mem::take(encoder.get_mut());
                if !compressed.is_empty() {
                    file.write_all(&compressed)
                        .await
                        .map_err(DownloadWriteError::Io)?;
                }
            }
        }
        let final_bytes = encoder.finish().map_err(DownloadWriteError::Zstd)?;
        if !final_bytes.is_empty() {
            file.write_all(&final_bytes)
                .await
                .map_err(DownloadWriteError::Io)?;
        }
        // `tokio::fs::File` hands writes to a blocking task, so `write_all`
        // can return before the bytes reach the file. Flush before the
        // rename, or the published file can be empty or truncated.
        file.flush().await.map_err(DownloadWriteError::Io)?;
        drop(file);
        tokio::fs::rename(&part_path, &zst_path)
            .await
            .map_err(DownloadWriteError::Io)?;
        Ok(())
    }
    .await
}

/// Decompress the wire encoding and save the raw bytes to `dest_path`.
pub async fn save_decompressed<S, E>(
    body: &mut S,
    dest_path: &Path,
    mut decompressor: Option<StreamingDecompressor>,
) -> Result<(), DownloadWriteError>
where
    S: Stream<Item = Result<Bytes, E>> + Unpin,
    E: std::fmt::Display,
{
    let part_path = sibling_with_suffix(dest_path, ".part");
    let _cleanup = PartCleanup(part_path.clone());
    async move {
        let mut file = tokio::fs::File::create(&part_path)
            .await
            .map_err(DownloadWriteError::Io)?;
        while let Some(chunk) = body.next().await {
            let chunk = chunk.map_err(|error| DownloadWriteError::Transport(error.to_string()))?;
            let data = match decompressor.as_mut() {
                Some(decompressor) => decompressor.decompress(&chunk)?,
                None => chunk.to_vec(),
            };
            if !data.is_empty() {
                file.write_all(&data)
                    .await
                    .map_err(DownloadWriteError::Io)?;
            }
        }
        if let Some(decompressor) = decompressor.as_mut() {
            let remaining = decompressor.flush()?;
            if !remaining.is_empty() {
                file.write_all(&remaining)
                    .await
                    .map_err(DownloadWriteError::Io)?;
            }
        }
        // `tokio::fs::File` hands writes to a blocking task, so `write_all`
        // can return before the bytes reach the file. Flush before the
        // rename, or the published file can be empty or truncated.
        file.flush().await.map_err(DownloadWriteError::Io)?;
        drop(file);
        tokio::fs::rename(&part_path, dest_path)
            .await
            .map_err(DownloadWriteError::Io)?;
        Ok(())
    }
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk_stream(
        chunks: Vec<&'static [u8]>,
    ) -> impl Stream<Item = Result<Bytes, std::io::Error>> {
        futures::stream::iter(
            chunks
                .into_iter()
                .map(|chunk| Ok(Bytes::from_static(chunk))),
        )
    }

    fn owned_chunk_stream(
        chunks: Vec<Vec<u8>>,
    ) -> impl Stream<Item = Result<Bytes, std::io::Error>> {
        futures::stream::iter(chunks.into_iter().map(|chunk| Ok(Bytes::from(chunk))))
    }

    fn gzip_member(payload: &[u8]) -> Vec<u8> {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::new(6));
        encoder.write_all(payload).expect("compress");
        encoder.finish().expect("finish")
    }

    fn temp_dir() -> tempfile::TempDir {
        tempfile::TempDir::new().expect("temp dir")
    }

    #[tokio::test]
    async fn passthrough_writes_the_raw_bytes_as_zst() {
        let dir = temp_dir();
        let dest = dir.path().join("metrics.bin");
        let mut body = chunk_stream(vec![b"raw-".as_slice(), b"bytes".as_slice()]);
        save_zstd_passthrough(&mut body, &dest)
            .await
            .expect("saved");
        let written = std::fs::read(dir.path().join("metrics.bin.zst")).expect("zst exists");
        assert_eq!(written, b"raw-bytes");
        assert!(!dir.path().join("metrics.bin.zst.part").exists());
        assert!(!dest.exists(), "the raw path is not written by passthrough");
    }

    #[tokio::test]
    async fn passthrough_removes_the_staging_file_on_failure() {
        let dir = temp_dir();
        let dest = dir.path().join("metrics.bin");
        let mut body = futures::stream::iter(vec![
            Ok(Bytes::from_static(b"partial")),
            Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "dropped",
            )),
        ]);
        let result = save_zstd_passthrough(&mut body, &dest).await;
        assert!(matches!(result, Err(DownloadWriteError::Transport(_))));
        assert!(!dir.path().join("metrics.bin.zst").exists());
        assert!(!dir.path().join("metrics.bin.zst.part").exists());
    }

    #[tokio::test]
    async fn decompressed_writes_the_plain_bytes() {
        let dir = temp_dir();
        let dest = dir.path().join("profile_export_aiperf.json");
        let compressed = zstd::stream::encode_all(&b"{\"ok\": true}"[..], 3).expect("zstd");
        let mut body =
            futures::stream::iter(vec![Ok::<Bytes, std::io::Error>(Bytes::from(compressed))]);
        let mut decompressor = make_decompressor("zstd").expect("decompressor");
        save_decompressed(&mut body, &dest, decompressor.take())
            .await
            .expect("saved");
        assert_eq!(
            std::fs::read(&dest).expect("dest exists"),
            b"{\"ok\": true}"
        );
        assert!(!dir.path().join("profile_export_aiperf.json.part").exists());
    }

    /// A chunk's bytes come back from the call that produced them.
    ///
    /// The zstd backend's `zio::Writer` holds the decoder's output in its own
    /// buffer until the next `write` or `flush`. Without an explicit drain
    /// `decompress` returns the *previous* chunk's bytes, and the first chunk
    /// returns nothing at all — which leaves a single-chunk body's payload to
    /// `flush` alone, so the streamed file is empty whenever that
    /// end-of-stream drain yields nothing.
    #[test]
    fn zstd_decompress_returns_the_bytes_the_chunk_produced() {
        let compressed = zstd::stream::encode_all(&b"{\"ok\": true}"[..], 3).expect("zstd");
        let mut decompressor = make_decompressor("zstd")
            .expect("decompressor")
            .expect("zstd is Some");
        let produced = decompressor.decompress(&compressed).expect("decompress");
        assert_eq!(
            produced, b"{\"ok\": true}",
            "the chunk's own bytes, not the previous chunk's"
        );
        assert!(
            decompressor.flush().expect("flush").is_empty(),
            "a complete frame leaves nothing for the end-of-stream drain"
        );
    }

    #[test]
    fn gzip_decompress_returns_the_bytes_the_chunk_produced() {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::new(6));
        encoder.write_all(b"gzip payload").expect("compress");
        let compressed = encoder.finish().expect("finish");
        let mut decompressor = make_decompressor("gzip")
            .expect("decompressor")
            .expect("gzip is Some");
        let produced = decompressor.decompress(&compressed).expect("decompress");
        assert_eq!(
            produced, b"gzip payload",
            "the chunk's own bytes, not the previous chunk's"
        );
        assert!(
            decompressor.flush().expect("flush").is_empty(),
            "a complete frame leaves nothing for the end-of-stream drain"
        );
    }

    #[tokio::test]
    async fn gzip_round_trips_through_the_decompressor() {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::new(6));
        encoder.write_all(b"gzip payload").expect("compress");
        let compressed = encoder.finish().expect("finish");
        let mut decompressor = make_decompressor("gzip").expect("decompressor");
        let mut out = decompressor
            .as_mut()
            .expect("gzip")
            .decompress(&compressed)
            .expect("decompress");
        out.extend(decompressor.as_mut().expect("gzip").flush().expect("flush"));
        assert_eq!(out, b"gzip payload");
    }

    #[test]
    fn gzip_decodes_concatenated_members_at_every_byte_boundary() {
        let wire = [gzip_member(b"first|"), gzip_member(b"second")].concat();
        let mut decompressor = make_decompressor("gzip")
            .expect("decompressor")
            .expect("gzip is Some");
        let mut plain = Vec::new();
        for chunk in wire.chunks(1) {
            plain.extend(
                decompressor
                    .decompress(chunk)
                    .expect("every header, deflate, trailer, and member boundary decodes"),
            );
        }
        plain.extend(decompressor.flush().expect("complete members finish"));
        assert_eq!(plain, b"first|second");
    }

    #[tokio::test]
    async fn save_decompressed_decodes_members_across_trailer_and_member_boundaries() {
        let first = gzip_member(b"first|");
        let member_boundary = first.len();
        let wire = [first, gzip_member(b"second")].concat();
        let chunks = vec![
            wire[..member_boundary - 3].to_vec(),
            wire[member_boundary - 3..member_boundary].to_vec(),
            wire[member_boundary..].to_vec(),
        ];
        let mut body = owned_chunk_stream(chunks);
        let dir = temp_dir();
        let dest = dir.path().join("metrics.bin");

        save_decompressed(
            &mut body,
            &dest,
            make_decompressor("gzip").expect("decompressor"),
        )
        .await
        .expect("all members save");

        assert_eq!(std::fs::read(&dest).expect("raw bytes"), b"first|second");
        assert!(!dir.path().join("metrics.bin.part").exists());
    }

    async fn assert_gzip_failure_preserves_existing_file(wire: Vec<u8>) {
        let dir = temp_dir();
        let dest = dir.path().join("metrics.bin");
        let part = dir.path().join("metrics.bin.part");
        std::fs::write(&dest, b"previous valid artifact").expect("seed destination");
        let mut body = owned_chunk_stream(wire.chunks(3).map(<[u8]>::to_vec).collect());

        let result = save_decompressed(
            &mut body,
            &dest,
            make_decompressor("gzip").expect("decompressor"),
        )
        .await;

        assert!(
            matches!(result, Err(DownloadWriteError::Gzip(_))),
            "invalid gzip must not publish: {result:?}"
        );
        assert_eq!(
            std::fs::read(&dest).expect("old destination remains"),
            b"previous valid artifact"
        );
        assert!(!part.exists(), "the staging file is cleaned up");
    }

    #[tokio::test]
    async fn truncated_gzip_does_not_rename_and_cleans_the_part_file() {
        let mut wire = gzip_member(b"payload that must not be published");
        wire.truncate(wire.len() - 5);
        assert_gzip_failure_preserves_existing_file(wire).await;
    }

    #[tokio::test]
    async fn corrupt_gzip_crc_does_not_rename_and_cleans_the_part_file() {
        let mut wire = gzip_member(b"payload that must not be published");
        let crc_start = wire.len() - 8;
        wire[crc_start] ^= 0x01;
        assert_gzip_failure_preserves_existing_file(wire).await;
    }

    #[tokio::test]
    async fn corrupt_first_gzip_member_cannot_be_hidden_by_a_valid_second_member() {
        let mut first = gzip_member(b"first member with a corrupt checksum");
        let crc_start = first.len() - 8;
        first[crc_start] ^= 0x01;
        let wire = [first, gzip_member(b"valid second member")].concat();
        assert_gzip_failure_preserves_existing_file(wire).await;
    }

    #[tokio::test]
    async fn truncated_second_gzip_member_does_not_publish_the_complete_first() {
        let mut second = gzip_member(b"second member cut inside its deflate payload");
        // Remove the eight-byte trailer and part of the deflate payload, not
        // merely the final member's checksum/length fields.
        second.truncate(second.len() - 10);
        let wire = [gzip_member(b"complete first member"), second].concat();
        assert_gzip_failure_preserves_existing_file(wire).await;
    }

    #[tokio::test]
    async fn trailing_gzip_bytes_including_zero_padding_do_not_publish() {
        for trailing in [b"trailing junk".as_slice(), &[0; 1], &[0; 8], &[0; 512]] {
            let mut wire = gzip_member(b"complete member");
            wire.extend_from_slice(trailing);
            assert_gzip_failure_preserves_existing_file(wire).await;
        }
    }

    #[tokio::test]
    async fn corrupt_gzip_is_a_gzip_error_not_a_zstd_one() {
        let mut decompressor = make_decompressor("gzip").expect("decompressor");
        let result = decompressor
            .as_mut()
            .expect("gzip")
            .decompress(b"not a gzip stream");
        assert!(matches!(result, Err(DownloadWriteError::Gzip(_))));
    }

    #[tokio::test]
    async fn transcode_is_byte_exact_with_python_zstandard() {
        // Golden produced by python-zstandard 0.x `ZstdCompressor(level=3)`
        // with `compressobj()` fed 65536-byte chunks of
        // `bytes(range(256)) * 300` — the same content, level, and chunking
        // the transcode writer uses for an identity wire body.
        const GOLDEN_B64: &str = "KLUv/QBYXQgABBAAAQIDBAUGBwgJCgsMDQ4PEBESExQVFhcYGRobHB0eHyAhIiMkJSYnKCkqKywtLi8wMTIzNDU2Nzg5Ojs8PT4/QEFCQ0RFRkdISUpLTE1OT1BRUlNUVVZXWFlaW1xdXl9gYWJjZGVmZ2hpamtsbW5vcHFyc3R1dnd4eXp7fH1+f4CBgoOEhYaHiImKi4yNjo+QkZKTlJWWl5iZmpucnZ6foKGio6SlpqeoqaqrrK2ur7CxsrO0tba3uLm6u7y9vr/AwcLDxMXGx8jJysvMzc7P0NHS09TV1tfY2drb3N3e3+Dh4uPk5ebn6Onq6+zt7u/w8fLz9PX29/j5+vv8/f7/AQAA/SoD+ZoC";
        fn decode_base64(text: &str) -> Vec<u8> {
            use base64::Engine as _;
            base64::engine::general_purpose::STANDARD
                .decode(text)
                .expect("golden decodes")
        }

        let data: Vec<u8> = (0..256u32)
            .flat_map(|b| [b as u8])
            .collect::<Vec<_>>()
            .repeat(300);
        let dir = temp_dir();
        let dest = dir.path().join("metrics.bin");
        let mut body = futures::stream::iter(
            data.chunks(65536)
                .map(|chunk| Ok::<_, std::io::Error>(Bytes::copy_from_slice(chunk)))
                .collect::<Vec<_>>(),
        );
        save_transcoded_zstd(&mut body, &dest, None)
            .await
            .expect("transcoded");
        let written = std::fs::read(dir.path().join("metrics.bin.zst")).expect("zst exists");
        assert_eq!(
            written,
            decode_base64(GOLDEN_B64),
            "byte-exact with python-zstandard"
        );
    }

    #[tokio::test]
    async fn identity_encoding_has_no_decompressor() {
        assert!(make_decompressor("identity").expect("ok").is_none());
        assert!(make_decompressor("br").expect("ok").is_none());
    }

    #[tokio::test]
    async fn non_exact_gzip_codings_pass_through_without_decoding() {
        let wire = gzip_member(b"still compressed");
        for (index, coding) in ["x-gzip", "gzip; level=1", "gzip, br"]
            .into_iter()
            .enumerate()
        {
            let dir = temp_dir();
            let dest = dir.path().join(format!("metrics-{index}.bin"));
            let decompressor = make_decompressor(coding).expect("known coding construction");
            assert!(decompressor.is_none(), "{coding} is not exact gzip");
            let mut body = owned_chunk_stream(vec![wire.clone()]);
            save_decompressed(&mut body, &dest, decompressor)
                .await
                .expect("identity passthrough");
            assert_eq!(
                std::fs::read(&dest).expect("pass-through bytes"),
                wire,
                "{coding} is deliberately not mislabeled as decoded gzip"
            );
        }
    }

    #[tokio::test]
    async fn transcoded_output_is_a_valid_zstd_frame_with_the_plain_content() {
        let dir = temp_dir();
        let dest = dir.path().join("metrics.bin");
        // gzip on the wire, zstd on disk.
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::new(6));
        encoder.write_all(b"transcode me").expect("compress");
        let wire = encoder.finish().expect("finish");
        let mut body = futures::stream::iter(vec![Ok::<Bytes, std::io::Error>(Bytes::from(wire))]);
        let decompressor = make_decompressor("gzip").expect("decompressor");
        save_transcoded_zstd(&mut body, &dest, decompressor)
            .await
            .expect("saved");
        let stored = std::fs::read(dir.path().join("metrics.bin.zst")).expect("zst exists");
        let plain = zstd::stream::decode_all(&stored[..]).expect("valid zstd");
        assert_eq!(plain, b"transcode me");
        assert!(!dir.path().join("metrics.bin.zst.part").exists());
    }

    #[tokio::test]
    async fn transcoded_output_contains_every_gzip_member() {
        let dir = temp_dir();
        let dest = dir.path().join("metrics.bin");
        let wire = [gzip_member(b"first|"), gzip_member(b"second")].concat();
        let split = wire.len() - 5;
        let mut body = owned_chunk_stream(vec![wire[..split].to_vec(), wire[split..].to_vec()]);

        save_transcoded_zstd(
            &mut body,
            &dest,
            make_decompressor("gzip").expect("decompressor"),
        )
        .await
        .expect("all members transcode");

        let stored = std::fs::read(dir.path().join("metrics.bin.zst")).expect("zst exists");
        assert_eq!(
            zstd::stream::decode_all(&stored[..]).expect("valid zstd"),
            b"first|second"
        );
        assert!(!dir.path().join("metrics.bin.zst.part").exists());
    }
}
