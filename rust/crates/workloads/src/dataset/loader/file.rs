// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Magic-sniffed local JSON input and its decoded-gzip ceiling.

use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use aiperf_core::env::{EnvError, read_raw};
use aiperf_core::fsio::artifact_file::{BoundedReadError, read_regular_following_bounded};
use aiperf_core::fsio::compression::FrameEncoding;
use flate2::{Crc, CrcReader, bufread::DeflateDecoder};
use sha2::{Digest, Sha256};

use crate::dataset::error::{DatasetError, Result};

/// @env type: u64
/// @env default: const
/// @env description: Maximum decoded bytes per local gzip JSON input (magic-byte detected, including concatenated members). 8 GiB by default; 0 disables the ceiling: memory is the only limit, same as plain files. Plain files remain uncapped. Unset or empty values use the default; non-Unicode, unparseable and out-of-range values hard-error naming the variable in gzip-capable JSON readers, including their plain-file inputs. Plain-only readers do not consult this variable on their explicit paths; format auto-detection's probe validates it for every probed file, whatever reader is finally selected. Accepted nonzero range is 1..=u64::MAX-1. Python AIPerf has no decoded ceiling; above-ceiling inputs are a documented native departure. Parsed rows and allocator overhead can consume additional memory.
pub(crate) const MAX_DECODED_BYTES_ENV: &str = "AIPERF_DATASET_MAX_DECODED_BYTES";
const DEFAULT_MAX_DECODED_BYTES: u64 = 8_589_934_592;

fn decoded_limit(raw: std::result::Result<Option<String>, EnvError>) -> Result<u64> {
    let Some(value) = raw?.filter(|value| !value.is_empty()) else {
        return Ok(DEFAULT_MAX_DECODED_BYTES);
    };
    value
        .parse::<u64>()
        .ok()
        .filter(|limit| *limit < u64::MAX)
        .ok_or_else(|| {
            EnvError::new(
                MAX_DECODED_BYTES_ENV,
                "expected bytes in 0..=u64::MAX-1 (0 disables the ceiling)",
            )
            .into()
        })
}

/// Read one local regular file in full, bounded by `limit`, as an `io::Error`.
///
/// Symlinks are followed (Hugging Face cache snapshots and Kubernetes `..data`
/// volumes are symlink trees). The shared admission seam accepts only a regular
/// file, so a FIFO, device or directory is refused without blocking rather than
/// opened for an unbounded read. A directory or FIFO reports `InvalidData`
/// ("not a regular file"), an oversized file `FileTooLarge`, and a file whose
/// length changes or disagrees with its content `InvalidData` (`SizeChanged`).
/// Dataset plain input and local media share this one mapping.
pub(crate) fn read_regular_file_bounded(path: &Path, limit: u64) -> std::io::Result<Vec<u8>> {
    read_regular_following_bounded(path, limit).map_err(|error| match error {
        BoundedReadError::Open(source)
            if source.kind() == std::io::ErrorKind::InvalidData && source.get_ref().is_none() =>
        {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "not a regular file")
        }
        BoundedReadError::Open(source)
        | BoundedReadError::Metadata(source)
        | BoundedReadError::Read(source) => source,
        too_large @ BoundedReadError::TooLarge { .. } => {
            std::io::Error::new(std::io::ErrorKind::FileTooLarge, too_large)
        }
        BoundedReadError::SizeChanged => std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            BoundedReadError::SizeChanged,
        ),
    })
}

/// Read one plain local dataset file in full without imposing a size ceiling.
///
/// `u64::MAX` preserves the documented uncapped plain-input contract; see
/// [`read_regular_file_bounded`] for the admission policy.
pub(crate) fn read_plain_file(path: &Path) -> std::io::Result<Vec<u8>> {
    read_regular_file_bounded(path, u64::MAX)
}

/// Open one plain local dataset file without reading it, for readers
/// that stream or keep the descriptor.
///
/// The same policy as [`read_plain_file`]: dataset paths deliberately follow
/// symlinks, and a FIFO, device, or directory is refused rather than handed to
/// a reader. On Unix the open itself uses `O_NONBLOCK`, so a writerless FIFO
/// cannot block before the descriptor check rejects it.
pub(crate) fn open_plain_file(path: &Path) -> std::io::Result<std::fs::File> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_CLOEXEC | libc::O_NONBLOCK | libc::O_NOCTTY);
    }
    let file = options.open(path)?;
    if !file.metadata()?.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "not a regular file",
        ));
    }
    Ok(file)
}

/// Read JSON bytes, transparently decoding magic-sniffed gzip input.
pub(crate) fn read_json_file(path: &Path) -> Result<Vec<u8>> {
    read_json_file_from(open_plain_file(path)?, path)
}

pub(crate) fn read_json_file_from(file: std::fs::File, path: &Path) -> Result<Vec<u8>> {
    let limit = decoded_limit(read_raw(MAX_DECODED_BYTES_ENV))?;
    let mut reader = BufReader::new(file);
    // RFC 1952 magic is a format constant, not a suffix or tuning threshold.
    if FrameEncoding::is_gzip(reader.fill_buf()?) {
        read_gzip(reader, path, limit)
    } else {
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes)?;
        Ok(bytes)
    }
}

/// Probe bytes retain one plain record or the fully validated gzip document.
pub(crate) enum JsonProbeBytes {
    PlainFirstRecord(Vec<u8>),
    ValidatedGzip(Vec<u8>),
}

/// Read only the first nonempty LF-delimited plain record for detection.
/// Gzip keeps full trailer/member/ceiling validation before detection.
pub(crate) fn read_json_probe_file(
    file: &mut std::fs::File,
    path: &Path,
) -> Result<JsonProbeBytes> {
    let limit = decoded_limit(read_raw(MAX_DECODED_BYTES_ENV))?;
    read_json_probe_from(file, path, limit)
}

fn read_json_probe_from(reader: impl Read, path: &Path, limit: u64) -> Result<JsonProbeBytes> {
    let mut reader = BufReader::new(reader);
    if FrameEncoding::is_gzip(reader.fill_buf()?) {
        return read_gzip(reader, path, limit).map(JsonProbeBytes::ValidatedGzip);
    }
    // Memory and read-ahead are bounded by this one record plus BufReader's
    // fixed buffer, not corpus size. Keep the existing uncapped plain-record
    // contract: large valid text must reach tokenizer preparation unchanged.
    let mut record = Vec::new();
    loop {
        record.clear();
        if reader.read_until(b'\n', &mut record)? == 0
            || !super::trim_jsonl_line(&record).is_empty()
        {
            return Ok(JsonProbeBytes::PlainFirstRecord(record));
        }
    }
}

/// Streaming gzip members with trailer validation and legal zero padding.
/// Optional filename/comment fields are hashed and discarded without a length
/// cap or allocation; decoded-output bounds belong to the consuming reader.
/// Like a standard I/O decoder, an error leaves this reader at EOF.
pub struct GzipMembers<R: BufRead> {
    body: CrcReader<DeflateDecoder<R>>,
    state: GzipState,
    has_member: bool,
    stop_at_member_boundaries: bool,
    member_boundary_pending: bool,
}

#[derive(Clone, Copy)]
enum GzipState {
    Header,
    Body,
    Trailer,
    Done,
}

impl<R: BufRead> GzipMembers<R> {
    /// Wrap a buffered gzip source without reading ahead of its first member.
    pub fn new(reader: R) -> Self {
        Self {
            body: CrcReader::new(DeflateDecoder::new(reader)),
            state: GzipState::Header,
            has_member: false,
            stop_at_member_boundaries: false,
            member_boundary_pending: false,
        }
    }

    /// Report the end of each member as `Ok(0)` instead of reading straight
    /// into the next one.
    ///
    /// Off by default, because a `Read` consumer treats `Ok(0)` as EOF. A
    /// caller that must attribute a decoder failure to the member it came from
    /// turns it on and uses [`Self::is_finished`] to tell a member boundary
    /// from the end of the stream.
    pub(crate) fn stop_at_member_boundaries(&mut self) {
        self.stop_at_member_boundaries = true;
    }

    /// Whether every member has been decoded and validated.
    pub(crate) fn is_finished(&self) -> bool {
        matches!(self.state, GzipState::Done)
    }
}

impl<R: BufRead> Read for GzipMembers<R> {
    fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
        if output.is_empty() {
            return Ok(0);
        }
        loop {
            if self.stop_at_member_boundaries && self.member_boundary_pending {
                self.member_boundary_pending = false;
                return Ok(0);
            }
            match self.state {
                GzipState::Header => {
                    self.state = GzipState::Done;
                    let reader = self.body.get_mut().get_mut();
                    // Padding is legal only after a complete, validated member.
                    if self.has_member {
                        loop {
                            let bytes = reader.fill_buf()?;
                            if bytes.is_empty() {
                                return Ok(0);
                            }
                            let zeros = bytes.iter().take_while(|byte| **byte == 0).count();
                            if zeros == 0 {
                                break;
                            }
                            reader.consume(zeros);
                        }
                    }
                    read_gzip_header(reader)?;
                    self.body.reset();
                    self.body.get_mut().reset_data();
                    self.has_member = true;
                    self.state = GzipState::Body;
                }
                GzipState::Body => match self.body.read(output) {
                    Ok(0) => self.state = GzipState::Trailer,
                    Ok(count) => return Ok(count),
                    Err(error) => {
                        self.state = GzipState::Done;
                        return Err(error);
                    }
                },
                GzipState::Trailer => {
                    self.state = GzipState::Done;
                    let mut trailer = [0; 8];
                    self.body.get_mut().get_mut().read_exact(&mut trailer)?;
                    let checksum =
                        u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
                    let size = u32::from_le_bytes([trailer[4], trailer[5], trailer[6], trailer[7]]);
                    if checksum != self.body.crc().sum() || size != self.body.crc().amount() {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "corrupt gzip member checksum or size",
                        ));
                    }
                    self.member_boundary_pending = true;
                    self.state = GzipState::Header;
                }
                GzipState::Done => return Ok(0),
            }
        }
    }
}

fn read_gzip_header(reader: &mut impl BufRead) -> std::io::Result<()> {
    let mut fixed = [0; 10];
    reader.read_exact(&mut fixed)?;
    // RFC 1952 flags and compression method are wire constants, not tunables.
    if fixed[..3] != [0x1f, 0x8b, 8] || fixed[3] & 0xe0 != 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid gzip header",
        ));
    }
    let mut crc = Crc::new();
    crc.update(&fixed);
    if fixed[3] & 4 != 0 {
        let mut length = [0; 2];
        reader.read_exact(&mut length)?;
        crc.update(&length);
        let mut remaining = usize::from(u16::from_le_bytes(length));
        while remaining > 0 {
            let bytes = reader.fill_buf()?;
            if bytes.is_empty() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "truncated gzip extra field",
                ));
            }
            let count = remaining.min(bytes.len());
            crc.update(&bytes[..count]);
            reader.consume(count);
            remaining -= count;
        }
    }
    for flag in [8, 16] {
        if fixed[3] & flag != 0 {
            loop {
                let bytes = reader.fill_buf()?;
                if bytes.is_empty() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "unterminated gzip header field",
                    ));
                }
                let end = bytes.iter().position(|byte| *byte == 0);
                let count = end.map_or(bytes.len(), |index| index + 1);
                crc.update(&bytes[..count]);
                reader.consume(count);
                if end.is_some() {
                    break;
                }
            }
        }
    }
    if fixed[3] & 2 != 0 {
        let mut checksum = [0; 2];
        reader.read_exact(&mut checksum)?;
        if u16::from_le_bytes(checksum) != crc.sum() as u16 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "corrupt gzip header checksum",
            ));
        }
    }
    Ok(())
}

/// Name the source path and gzip framing in a decode failure.
///
/// [`GzipMembers`] supplies a bare [`std::io::Error`]; this wrapper adds
/// file and decompression context while retaining [`DatasetError::Io`] for
/// callers such as format-detection deferral. The original error remains
/// reachable through `Error::source()` with its kind and raw OS error.
/// An underlying compressed-byte read failure also receives decode context,
/// with the original error text following in the chain.
fn gzip_decode_error(path: &Path, error: std::io::Error) -> DatasetError {
    DatasetError::Io(std::io::Error::new(
        error.kind(),
        GzipDecodeError {
            path: path.to_path_buf(),
            source: error,
        },
    ))
}

/// A gzip corpus that failed to decode, naming its path; the decoder's own
/// `io::Error` is the `source()`.
#[derive(Debug, thiserror::Error)]
#[error("gzip dataset {path:?} could not be decoded")]
struct GzipDecodeError {
    path: PathBuf,
    source: std::io::Error,
}

fn read_gzip(reader: impl BufRead, path: &Path, limit: u64) -> Result<Vec<u8>> {
    let mut decoder = GzipMembers::new(reader);
    let mut decoded = Vec::new();
    let read = if limit == 0 {
        decoder.read_to_end(&mut decoded)
    } else {
        decoder.by_ref().take(limit + 1).read_to_end(&mut decoded)
    };
    read.map_err(|error| gzip_decode_error(path, error))?;
    if limit != 0 && decoded.len() as u64 > limit {
        return Err(DatasetError::DecodedGzipLimit {
            path: path.to_path_buf(),
            limit_bytes: limit,
            observed_bytes: decoded.len() as u64,
        });
    }
    // Reading to EOF validates every member's trailer; no partial corpus is accepted.
    Ok(decoded)
}

/// Incrementally computed SHA-256 over a source file's raw bytes.
///
/// [`JsonlLines::open_digesting`] (and [`DigestingReader`]) feed every byte the
/// operating system returns to one shared hasher, so a caller that already
/// reads the file derives its whole-file digest without a second pass. The
/// digest covers exactly the bytes `File::read` yields, so it equals hashing
/// the file on its own, independent of read chunk boundaries.
#[derive(Clone)]
pub struct SourceDigest(Arc<Mutex<Sha256>>);

impl SourceDigest {
    /// An empty digest.
    pub fn new() -> Self {
        Self(Arc::new(Mutex::new(Sha256::new())))
    }

    fn update(&self, bytes: &[u8]) {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .update(bytes);
    }

    /// Finalized 32-byte digest of everything read so far.
    ///
    /// Clones the shared hasher, so the digest can be finalized more than once.
    pub fn finalize(&self) -> [u8; 32] {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
            .finalize()
            .into()
    }
}

impl Default for SourceDigest {
    fn default() -> Self {
        Self::new()
    }
}

/// [`Read`] adapter that feeds every returned byte to a [`SourceDigest`].
///
/// With `digest: None` it is a plain pass-through, so callers that do not need
/// a digest pay one branch per read.
pub struct DigestingReader<R> {
    inner: R,
    digest: Option<SourceDigest>,
}

impl<R> DigestingReader<R> {
    /// Wrap `inner`, optionally updating `digest` as bytes are read.
    pub fn new(inner: R, digest: Option<SourceDigest>) -> Self {
        Self { inner, digest }
    }
}

impl<R: Read> Read for DigestingReader<R> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        let read = self.inner.read(buffer)?;
        if let Some(digest) = &self.digest {
            digest.update(&buffer[..read]);
        }
        Ok(read)
    }
}

/// Where one framed record landed in a caller's batch buffer.
///
/// [`Self::start`]`..`[`Self::end`] is the trimmed record — exactly the bytes
/// [`JsonlLines::next_line`] would have left in a freshly cleared buffer —
/// and [`Self::raw_len`] is what the record contributed to the buffer before
/// trimming. A caller that bounds its batch buffer must use `raw_len`: a
/// whitespace-padded record occupies far more buffer than its trimmed length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FramedRecord {
    /// Start of the trimmed record within the buffer.
    pub start: usize,
    /// End of the trimmed record within the buffer.
    pub end: usize,
    /// Bytes the record contributed to the buffer, before trimming.
    pub raw_len: usize,
    /// One-based line number.
    pub line: usize,
}

/// Streaming JSONL line source over a plain or magic-sniffed gzip file.
///
/// Unlike [`read_json_file`], the corpus is never materialized: each call to
/// [`JsonlLines::next_line`] yields one trimmed, non-empty record. Gzip input
/// flows through [`GzipMembers`], so member trailers and optional header
/// checksums are still validated before the stream reaches EOF (the
/// before-dispatch contract), and the decoded-byte ceiling is
/// enforced as bytes arrive, so a compressed bomb is cut off at the same
/// `limit + one buffer` granularity as the whole-file reader's
/// `take(limit + 1)`. Plain input stays uncapped, matching `read_json_file`;
/// the ceiling variable is still validated for both, as the whole-file
/// readers do.
pub struct JsonlLines {
    reader: JsonlReader,
    limit: u64,
    decoded: u64,
    path: PathBuf,
    line_index: usize,
}

/// The sniffed line source: plain bytes or the streaming gzip member reader.
/// One `BufReader<File>` is kept end to end, so the magic-sniffing read-ahead
/// stays in the buffer instead of consuming the file handle's offset.
enum JsonlReader {
    /// Plain JSONL (uncapped, matching `read_json_file`).
    Plain(BufReader<DigestingReader<std::fs::File>>),
    /// Gzip JSONL through member/trailer-validating streaming decode.
    Gzip(BufReader<GzipMembers<BufReader<DigestingReader<std::fs::File>>>>),
}

impl JsonlReader {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        match self {
            Self::Plain(reader) => reader.fill_buf(),
            Self::Gzip(reader) => reader.fill_buf(),
        }
    }

    fn consume(&mut self, amount: usize) {
        match self {
            Self::Plain(reader) => reader.consume(amount),
            Self::Gzip(reader) => reader.consume(amount),
        }
    }

    fn is_gzip(&self) -> bool {
        matches!(self, Self::Gzip(_))
    }
}

impl JsonlLines {
    /// Open a local JSONL source, sniffing RFC 1952 magic from the first
    /// bytes. The ceiling variable is validated here for plain and gzip
    /// inputs alike, exactly as in [`read_json_file`].
    /// Open one local JSONL input under the configured decoded-byte ceiling.
    pub fn open(path: &Path) -> Result<Self> {
        let limit = decoded_limit(read_raw(MAX_DECODED_BYTES_ENV))?;
        Self::open_with_limit(path, limit)
    }

    /// Open with an explicit decoded-byte ceiling (0 disables it) — the
    /// test seam for [`JsonlLines::open`]'s environment-driven limit.
    pub(crate) fn open_with_limit(path: &Path, limit: u64) -> Result<Self> {
        Self::open_impl(path, limit, None)
    }

    /// Open while hashing the file's **raw** bytes (compressed bytes for a
    /// gzip source), so a caller that streams the file to EOF obtains its
    /// whole-file SHA-256 without reopening it.
    ///
    /// The returned [`SourceDigest`] is complete only after this reader
    /// reports EOF. Its value equals hashing the file separately, whatever
    /// the read chunk boundaries.
    pub fn open_digesting(path: &Path) -> Result<(Self, SourceDigest)> {
        let limit = decoded_limit(read_raw(MAX_DECODED_BYTES_ENV))?;
        let digest = SourceDigest::new();
        let lines = Self::open_impl(path, limit, Some(digest.clone()))?;
        Ok((lines, digest))
    }

    fn open_impl(path: &Path, limit: u64, digest: Option<SourceDigest>) -> Result<Self> {
        let mut reader = BufReader::new(DigestingReader::new(open_plain_file(path)?, digest));
        let reader = if FrameEncoding::is_gzip(reader.fill_buf()?) {
            JsonlReader::Gzip(BufReader::new(GzipMembers::new(reader)))
        } else {
            JsonlReader::Plain(reader)
        };
        Ok(Self {
            reader,
            limit,
            decoded: 0,
            path: path.to_path_buf(),
            line_index: 0,
        })
    }

    /// [`JsonlReader::fill_buf`] with the source path attached to a gzip
    /// decode failure, so a corrupt member names the file it came from.
    fn fill_buf(&mut self) -> Result<&[u8]> {
        let is_gzip = self.reader.is_gzip();
        match self.reader.fill_buf() {
            Ok(bytes) => Ok(bytes),
            Err(error) if is_gzip => Err(gzip_decode_error(&self.path, error)),
            Err(error) => Err(DatasetError::Io(error)),
        }
    }

    /// Advance to the next non-empty record, filling `buffer` with its raw
    /// bytes and returning the record's 1-based line number, or `None` at
    /// EOF. `buffer` is reused across calls, so records cost no per-line
    /// allocation beyond the line itself; callers trim and consume it with
    /// [`super::trim_jsonl_line`] before the next call. Trimming
    /// shares that helper's semantics with the whole-file readers. The gzip
    /// decoded-byte ceiling is enforced by [`Self::next_line_append`], which
    /// this delegates to.
    pub fn next_line(&mut self, buffer: &mut Vec<u8>) -> Result<Option<usize>> {
        buffer.clear();
        Ok(self.next_line_append(buffer)?.map(|record| record.line))
    }

    /// Append the next non-empty record to `buffer` and describe where it
    /// landed, or `None` at EOF.
    ///
    /// This is [`Self::next_line`] without the per-record reset, for a caller
    /// that frames a bounded batch of records into one buffer and decodes them
    /// afterwards: the records land back to back, so the batch costs one copy
    /// out of the buffered reader per record and no per-record allocation. A
    /// blank record is truncated away before the next one is framed, so the
    /// buffer never carries padding between records. The trimmed range is the
    /// bytes [`Self::next_line`] would have left after
    /// [`super::trim_jsonl_line`], so the caller decodes exactly the slice it
    /// would have decoded serially without trimming it a second time.
    ///
    /// [`FramedRecord::raw_len`] is what the record actually contributed to
    /// `buffer`, which for a padded record is more than `end - start`. A
    /// caller bounding its batch buffer must use that, not the trimmed length.
    ///
    /// The gzip ceiling is checked per buffered chunk, so the error fires
    /// after at most one `BufReader` refill beyond the limit instead of
    /// materializing an over-limit line first. `observed_bytes` is reported
    /// as `min(total, limit + 1)`, matching the whole-file reader's
    /// `take(limit + 1)` truncation.
    pub fn next_line_append(&mut self, buffer: &mut Vec<u8>) -> Result<Option<FramedRecord>> {
        loop {
            let start = buffer.len();
            // Whether *this* call framed anything. `buffer` may already hold
            // earlier records of the caller's batch, so EOF cannot be decided
            // from the buffer being non-empty.
            let mut appended = false;
            let completed = loop {
                let available = self.fill_buf()?;
                if available.is_empty() {
                    // EOF: a buffered final line without a trailing newline
                    // is still a record, exactly as `rows_from_bytes` splits.
                    break appended;
                }
                // Universal-newline framing: `\n`, `\r\n`, and a
                // lone `\r` each terminate one record, matching the pinned
                // oracle's text-mode JSONL reads. The search is the same
                // vectorized one the whole-file framer uses; a per-byte
                // predicate call over the buffered chunk is the hot loop of
                // every streamed JSONL load.
                let boundary = memchr::memchr2(b'\n', b'\r', available);
                let Some(position) = boundary else {
                    let take = available.len();
                    buffer.extend_from_slice(available);
                    appended = true;
                    self.decoded = self.decoded.saturating_add(take as u64);
                    // The decoded-byte ceiling covers gzip sources only; plain
                    // input stays uncapped, matching `read_json_file`.
                    if self.reader.is_gzip() && self.limit != 0 && self.decoded > self.limit {
                        return Err(DatasetError::DecodedGzipLimit {
                            path: self.path.clone(),
                            limit_bytes: self.limit,
                            observed_bytes: self.decoded.min(self.limit + 1),
                        });
                    }
                    self.reader.consume(take);
                    continue;
                };
                let take = position + 1;
                let carriage_return = available[position] == b'\r';
                buffer.extend_from_slice(&available[..take]);
                self.decoded = self.decoded.saturating_add(take as u64);
                self.reader.consume(take);
                if carriage_return {
                    // A `\r` at the end of the buffered chunk can hide a
                    // following `\n` in the next refill; consume it so `\r\n`
                    // stays one boundary and line numbering keeps matching
                    // the oracle's text-mode iteration.
                    if self.fill_buf()?.first() == Some(&b'\n') {
                        buffer.push(b'\n');
                        self.decoded = self.decoded.saturating_add(1);
                        self.reader.consume(1);
                    }
                }
                if self.reader.is_gzip() && self.limit != 0 && self.decoded > self.limit {
                    return Err(DatasetError::DecodedGzipLimit {
                        path: self.path.clone(),
                        limit_bytes: self.limit,
                        observed_bytes: self.decoded.min(self.limit + 1),
                    });
                }
                // A newline boundary completed the record.
                break true;
            };
            if !completed {
                buffer.truncate(start);
                return Ok(None);
            }
            self.line_index += 1;
            let end = buffer.len();
            let trimmed = super::trim_jsonl_line(&buffer[start..end]);
            if trimmed.is_empty() {
                // A blank record keeps its line number but contributes no
                // bytes to the caller's batch.
                buffer.truncate(start);
                continue;
            }
            // Report the *trimmed* range, so a caller that decodes the batch
            // later does not repeat the UTF-8 validation and padding scan this
            // call already performed, and the raw length so a caller bounding
            // its buffer counts the bytes it actually holds.
            let trimmed_start =
                start + (trimmed.as_ptr() as usize - buffer[start..].as_ptr() as usize);
            return Ok(Some(FramedRecord {
                start: trimmed_start,
                end: trimmed_start + trimmed.len(),
                raw_len: end - start,
                line: self.line_index,
            }));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use flate2::{Compression, write::GzEncoder};

    use super::*;

    fn gzip(bytes: &[u8]) -> Vec<u8> {
        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(bytes).unwrap();
        encoder.finish().unwrap()
    }

    /// Every plain-reader entry point that hands a descriptor to a reader goes
    /// through the nonblocking regular-file admission, so a writerless FIFO is
    /// refused instead of blocking. `probe_file` and `first_record_line`
    /// delegate to `open_plain_file`; these are the readers they reach.
    #[cfg(unix)]
    #[test]
    fn plain_readers_refuse_a_writerless_fifo_without_blocking() {
        let directory = tempfile::tempdir().unwrap();
        let fifo = directory.path().join("pipe.jsonl");
        let c_path = std::ffi::CString::new(fifo.as_os_str().as_encoded_bytes()).unwrap();
        // SAFETY: the CString is NUL-terminated and lives through mkfifo.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
        type Reader = fn(&Path) -> bool;
        let readers: [(&str, Reader); 4] = [
            ("open_plain_file", |path| open_plain_file(path).is_err()),
            ("read_plain_file", |path| read_plain_file(path).is_err()),
            ("read_json_file", |path| read_json_file(path).is_err()),
            ("JsonlLines::open", |path| JsonlLines::open(path).is_err()),
        ];
        for (name, refuses) in readers {
            let path = fifo.clone();
            let (sender, receiver) = std::sync::mpsc::channel();
            let worker = std::thread::spawn(move || {
                let refused = refuses(&path);
                let _ = sender.send(refused);
            });
            assert!(
                receiver
                    .recv_timeout(std::time::Duration::from_secs(1))
                    .expect("a writerless FIFO must be refused without blocking"),
                "{name} admitted a FIFO"
            );
            worker.join().expect("reader thread must finish");
        }
    }

    /// A directory named as a dataset path reports `InvalidData` with the stable
    /// "not a regular file" message rather than the platform's `IsADirectory`.
    #[test]
    fn a_directory_is_refused_as_not_a_regular_file() {
        let directory = tempfile::tempdir().unwrap();
        let error = read_regular_file_bounded(directory.path(), u64::MAX).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
        assert_eq!(error.to_string(), "not a regular file");
    }

    /// A regular file whose reported length disagrees with its content maps to
    /// `InvalidData` carrying `SizeChanged`. procfs entries report zero bytes yet
    /// yield data, which is the documented unsupported dataset source.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_file_whose_length_disagrees_with_its_content_is_refused_as_size_changed() {
        let path = Path::new("/proc/self/status");
        // The premise: a regular file reporting zero bytes that is not empty.
        if !std::fs::metadata(path).is_ok_and(|metadata| metadata.is_file() && metadata.len() == 0)
        {
            return;
        }
        let error = read_regular_file_bounded(path, u64::MAX).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
        assert!(
            error
                .get_ref()
                .and_then(|inner| inner.downcast_ref::<BoundedReadError>())
                .is_some_and(|inner| matches!(inner, BoundedReadError::SizeChanged)),
            "expected SizeChanged, got {error:?}"
        );
    }

    #[test]
    fn plain_probe_does_not_read_or_retain_the_csv_tail() {
        use std::cell::Cell;
        use std::rc::Rc;
        struct HeaderOnly {
            header: Option<&'static [u8]>,
            calls: Rc<Cell<usize>>,
        }
        impl Read for HeaderOnly {
            fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
                self.calls.set(self.calls.get() + 1);
                let header = self
                    .header
                    .take()
                    .ok_or_else(|| std::io::Error::other("probe read the corpus tail"))?;
                output[..header.len()].copy_from_slice(header);
                Ok(header.len())
            }
        }
        let header = b"Timestamp,Request tokens,Response tokens\n";
        let calls = Rc::new(Cell::new(0));
        let result = read_json_probe_from(
            HeaderOnly {
                header: Some(header),
                calls: calls.clone(),
            },
            Path::new("burst.csv"),
            0,
        )
        .unwrap();
        let JsonProbeBytes::PlainFirstRecord(record) = result else {
            panic!("plain CSV was decoded as gzip")
        };
        assert_eq!(record, header);
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn plain_probe_skips_python_whitespace_records_without_retaining_them() {
        let source = " \u{a0}\u{1c}\n{\"text\":\"hello\"}\ncorpus tail";
        let result = read_json_probe_from(source.as_bytes(), Path::new("rows.jsonl"), 0).unwrap();
        let JsonProbeBytes::PlainFirstRecord(record) = result else {
            panic!("plain text was decoded as gzip")
        };
        assert_eq!(record, b"{\"text\":\"hello\"}\n");
    }

    #[test]
    fn gzip_probe_still_validates_the_complete_document_and_ceiling() {
        let path = Path::new("rows.jsonl");
        let source = b"{\"text\":\"hello\"}\n";
        let mut bytes = gzip(source);
        let result = read_json_probe_from(&bytes[..], path, 0).unwrap();
        let JsonProbeBytes::ValidatedGzip(document) = result else {
            panic!("gzip was treated as plain text")
        };
        assert_eq!(document, source);
        assert!(matches!(
            read_json_probe_from(&bytes[..], path, 1),
            Err(DatasetError::DecodedGzipLimit { .. })
        ));
        bytes.push(b'x');
        assert!(read_json_probe_from(&bytes[..], path, 0).is_err());
    }

    #[test]
    fn legal_padding_members_and_trailing_garbage() {
        let path = Path::new("padding");
        for zeros in [1, 16, 4097] {
            let mut input = gzip(b"abc");
            input.extend(std::iter::repeat_n(0, zeros));
            assert_eq!(read_gzip(&input[..], path, 3).unwrap(), b"abc");
            input.extend(gzip(b"def"));
            input.extend_from_slice(&[0; 16]);
            assert_eq!(read_gzip(&input[..], path, 6).unwrap(), b"abcdef");
            assert!(matches!(
                read_gzip(&input[..], path, 5),
                Err(DatasetError::DecodedGzipLimit { .. })
            ));
            input.push(b'x');
            assert!(read_gzip(&input[..], path, 0).is_err());
        }
        for suffix in [vec![0x1f], vec![0x1f, 0x8b], vec![0xff]] {
            let mut input = gzip(b"abc");
            input.extend(suffix);
            assert!(read_gzip(&input[..], path, 0).is_err());
        }
    }

    #[test]
    fn long_header_fields_and_optional_checksums_are_streamed() {
        let path = Path::new("long-header");
        let encoded = gzip(b"abc");
        let mut header = encoded[..10].to_vec();
        header[3] = 2 | 4 | 8 | 16;
        header.extend_from_slice(&[3, 0, 10, 20, 30]);
        header.extend(std::iter::repeat_n(b'n', 70_000));
        header.push(0);
        header.extend(std::iter::repeat_n(b'c', 70_000));
        header.push(0);
        let mut crc = Crc::new();
        crc.update(&header);
        let checksum = header.len();
        header.extend_from_slice(&(crc.sum() as u16).to_le_bytes());
        header.extend_from_slice(&encoded[10..]);
        assert_eq!(read_gzip(&header[..], path, 3).unwrap(), b"abc");
        header[checksum] ^= 1;
        assert!(read_gzip(&header[..], path, 0).is_err());
        assert!(read_gzip(&header[..checksum - 1], path, 0).is_err());
        let mut reserved = encoded.clone();
        reserved[3] = 0x20;
        assert!(read_gzip(&reserved[..], path, 0).is_err());
        let mut size = encoded;
        let last = size.len() - 1;
        size[last] ^= 1;
        assert!(read_gzip(&size[..], path, 0).is_err());
    }

    #[test]
    fn decoded_ceiling_environment_default_override_disabled_and_invalid() {
        assert_eq!(DEFAULT_MAX_DECODED_BYTES, 8_589_934_592);
        for raw in [Ok(None), Ok(Some(String::new()))] {
            assert_eq!(decoded_limit(raw).unwrap(), DEFAULT_MAX_DECODED_BYTES);
        }
        assert!(
            decoded_limit(Err(EnvError::new(MAX_DECODED_BYTES_ENV, "non-Unicode")))
                .unwrap_err()
                .to_string()
                .contains(MAX_DECODED_BYTES_ENV)
        );
        assert_eq!(decoded_limit(Ok(Some("17".into()))).unwrap(), 17);
        assert_eq!(decoded_limit(Ok(Some("0".into()))).unwrap(), 0);
        for value in [
            "-1",
            "1.5",
            "NaN",
            " ",
            "fast",
            "18446744073709551615",
            "18446744073709551616",
        ] {
            assert!(
                decoded_limit(Ok(Some(value.into())))
                    .unwrap_err()
                    .to_string()
                    .contains(MAX_DECODED_BYTES_ENV)
            );
        }
    }

    #[test]
    fn decoded_ceiling_exact_boundary_and_disabled() {
        let path = Path::new("tiny.jsonl.gz");
        let input = gzip(b"abc");
        for limit in [3, 4, 0] {
            assert_eq!(read_gzip(&input[..], path, limit).unwrap(), b"abc");
        }
        let error = read_gzip(&input[..], path, 2).unwrap_err();
        assert!(matches!(
            error,
            DatasetError::DecodedGzipLimit {
                limit_bytes: 2,
                observed_bytes: 3,
                ..
            }
        ));
        let message = error.to_string();
        assert!(message.contains(MAX_DECODED_BYTES_ENV));
        assert!(message.contains("3 bytes"));
        assert!(message.contains("set it to 0"));
    }

    #[test]
    fn every_member_counts_toward_ceiling_and_corruption_rejects() {
        let path = Path::new("members");
        let mut input = gzip(b"abc");
        input.extend(gzip(b"def"));
        assert_eq!(read_gzip(&input[..], path, 6).unwrap(), b"abcdef");
        assert!(matches!(
            read_gzip(&input[..], path, 5),
            Err(DatasetError::DecodedGzipLimit { .. })
        ));
        input.pop();
        assert!(read_gzip(&input[..], path, 6).is_err());
        assert!(read_gzip(&input[..], path, 0).is_err());
        let mut checksum = gzip(b"abc");
        let trailer = checksum.len() - 8;
        checksum[trailer] ^= 1;
        assert!(read_gzip(&checksum[..], path, 3).is_err());
    }

    /// A corrupt or truncated gzip corpus must name the file and the decoder.
    ///
    /// `GzipMembers` reports corruption as a bare `std::io::Error`, so before
    /// this the whole-file reader and the streaming reader both surfaced
    /// `dataset I/O error: failed to fill whole buffer` — with neither the
    /// source path nor any hint that decompression failed. Both readers are
    /// covered because a format may use either one.
    ///
    /// The assertion renders the `anyhow` chain (`{:#}`), which is what the CLI
    /// prints: `DatasetError::Io`'s `Display` is the class label only and the
    /// `io::Error` is its `source()`, so `to_string()` alone would
    /// see neither the path nor the cause.
    ///
    /// Both readers run under explicit ceilings — unbounded and a generous
    /// nonzero one — rather than the ambient `AIPERF_DATASET_MAX_DECODED_BYTES`,
    /// and the assertion keys on `could not be decoded`, which the sibling
    /// `DecodedGzipLimit` message does not contain: a ceiling refusal also
    /// names the path and `gzip`, so it must not be able to satisfy this test.
    #[test]
    fn corrupt_gzip_names_the_path_and_the_decoder() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.jsonl.gz");
        // A complete deflate body with the 8-byte trailer cut short: the body
        // decodes and the trailer read fails with `UnexpectedEof`, which is the
        // shape a truncated download produces.
        let mut truncated = gzip(b"{\"text\":\"a\"}\n");
        truncated.truncate(truncated.len() - 6);
        std::fs::write(&path, &truncated).unwrap();

        fn assert_names_path_and_decoder(error: DatasetError, reader: &str) {
            assert!(
                matches!(error, DatasetError::Io(_)),
                "{reader}: a decode failure stays DatasetError::Io: {error:?}"
            );
            let rendered = format!("{:#}", anyhow::Error::new(error));
            assert!(
                rendered.contains("rows.jsonl.gz"),
                "{reader}: path missing: {rendered}"
            );
            assert!(
                rendered.contains("gzip dataset") && rendered.contains("could not be decoded"),
                "{reader}: decoder framing missing: {rendered}"
            );
            assert!(
                rendered.contains("failed to fill whole buffer"),
                "{reader}: the decoder's own cause is missing: {rendered}"
            );
        }

        for limit in [0, 1 << 20] {
            let error = read_gzip(&truncated[..], &path, limit).unwrap_err();
            assert_names_path_and_decoder(error, &format!("read_gzip limit={limit}"));

            let mut lines = JsonlLines::open_with_limit(&path, limit).unwrap();
            let mut buffer = Vec::new();
            let error = loop {
                match lines.next_line(&mut buffer) {
                    Ok(Some(_)) => continue,
                    Ok(None) => panic!("a truncated gzip must not read cleanly to EOF"),
                    Err(error) => break error,
                }
            };
            assert_names_path_and_decoder(error, &format!("JsonlLines limit={limit}"));
        }
    }

    /// `DatasetError::Io` documents that a caller walking the chain recovers
    /// the `io::Error`, its `kind()`, and its OS error code. The gzip decode
    /// wrapper must keep the decoder's original `io::Error` in that chain
    /// instead of flattening it into a string, or `raw_os_error()` is lost.
    #[test]
    fn gzip_decode_error_keeps_the_original_io_error_in_the_chain() {
        let original = std::io::Error::from_raw_os_error(5);
        let kind = original.kind();
        let error = anyhow::Error::new(gzip_decode_error(Path::new("rows.jsonl.gz"), original));
        let recovered = error
            .chain()
            .filter_map(|cause| cause.downcast_ref::<std::io::Error>())
            .find(|cause| cause.raw_os_error().is_some())
            .expect("the decoder's io::Error must stay in the chain");
        assert_eq!(recovered.raw_os_error(), Some(5));
        assert_eq!(recovered.kind(), kind);
        // The wrapper keeps the original kind, so kind-keyed callers that read
        // the first `io::Error` in the chain classify it unchanged.
        let first = error
            .chain()
            .find_map(|cause| cause.downcast_ref::<std::io::Error>())
            .expect("an io::Error in the chain");
        assert_eq!(first.kind(), kind);
    }

    #[test]
    fn magic_not_suffix_selects_decoder_and_plain_input_is_uncapped() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("plain.gz");
        std::fs::write(&path, b"plain").unwrap();
        assert_eq!(read_json_file(&path).unwrap(), b"plain");
        let path = directory.path().join("compressed.data");
        std::fs::write(&path, gzip(b"decoded")).unwrap();
        assert_eq!(read_json_file(&path).unwrap(), b"decoded");
    }

    fn collect_jsonl_lines(path: &Path, limit: u64) -> Result<Vec<(usize, Vec<u8>)>> {
        let mut lines = JsonlLines::open_with_limit(path, limit)?;
        let mut buffer = Vec::new();
        let mut collected = Vec::new();
        while let Some(line) = lines.next_line(&mut buffer)? {
            collected.push((line, super::super::trim_jsonl_line(&buffer).to_vec()));
        }
        Ok(collected)
    }

    fn collect_jsonl_lines_with_capacity(
        path: &Path,
        capacity: usize,
        gzip_encoded: bool,
    ) -> Result<Vec<(usize, Vec<u8>)>> {
        let reader = BufReader::with_capacity(
            capacity,
            DigestingReader::new(std::fs::File::open(path)?, None),
        );
        let reader = if gzip_encoded {
            JsonlReader::Gzip(BufReader::with_capacity(capacity, GzipMembers::new(reader)))
        } else {
            JsonlReader::Plain(reader)
        };
        let mut lines = JsonlLines {
            reader,
            limit: 0,
            decoded: 0,
            path: path.to_path_buf(),
            line_index: 0,
        };
        let mut buffer = Vec::new();
        let mut collected = Vec::new();
        while let Some(line) = lines.next_line(&mut buffer)? {
            collected.push((line, super::super::trim_jsonl_line(&buffer).to_vec()));
        }
        Ok(collected)
    }

    #[test]
    fn jsonl_lines_universal_framing_across_tiny_refills() {
        // Force every framing edge across small refill boundaries: `\r\n`
        // split between chunks stays ONE boundary, a chunk-terminal lone `\r`
        // is its own boundary, a `\n\r` pair yields an empty line that keeps
        // numbering aligned, and a trailing `\r` at EOF terminates the final
        // record. The empty fourth line makes the last record line 5.
        let content = b"{\"a\":1}\r\n{\"b\":2}\r{\"c\":3}\n\r{\"d\":4}\r";
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.jsonl");
        std::fs::write(&path, content).unwrap();
        let expected: Vec<(usize, Vec<u8>)> = vec![
            (1, b"{\"a\":1}".to_vec()),
            (2, b"{\"b\":2}".to_vec()),
            (3, b"{\"c\":3}".to_vec()),
            (5, b"{\"d\":4}".to_vec()),
        ];
        for capacity in [1, 2, 4, 8] {
            assert_eq!(
                collect_jsonl_lines_with_capacity(&path, capacity, false).unwrap(),
                expected,
                "capacity {capacity}"
            );
        }
        let gzipped = directory.path().join("rows.jsonl.gz");
        std::fs::write(&gzipped, gzip(content)).unwrap();
        assert_eq!(
            collect_jsonl_lines_with_capacity(&gzipped, 4, true).unwrap(),
            expected,
            "gzip"
        );
    }

    #[test]
    fn jsonl_lines_plain_matches_rows_from_bytes_framing() {
        // LF, CRLF, and lone-CR boundaries: the streaming reader
        // and the whole-file reader share universal-newline framing, so
        // records and their line numbers agree byte-for-byte.
        let content = b"{\"a\":1}\n\n  \n{\"b\":2}\r\n{\"c\":3}\n\n{\"d\":4}\r{\"e\":5}\r";
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.jsonl");
        std::fs::write(&path, content).unwrap();
        let streamed = collect_jsonl_lines(&path, 0).unwrap();
        let expected_rows = super::super::rows_from_bytes(content, Some(&path)).unwrap();
        let expected: Vec<(usize, &[u8])> = expected_rows
            .iter()
            .map(|row| match row.origin {
                super::super::RowOrigin::FileLine { line, .. } => (
                    line,
                    super::super::trim_jsonl_line(row.wire.as_deref().unwrap()),
                ),
                _ => panic!("file source"),
            })
            .collect();
        let streamed: Vec<(usize, &[u8])> = streamed
            .iter()
            .map(|(line, bytes)| (*line, bytes.as_slice()))
            .collect();
        assert_eq!(streamed, expected);
    }

    #[test]
    fn jsonl_lines_gzip_matches_plain_and_validates_trailer() {
        let content = b"{\"a\":1}\n\n{\"b\":2}\n";
        let directory = tempfile::tempdir().unwrap();
        let plain = directory.path().join("rows.jsonl");
        let zipped = directory.path().join("rows.jsonl.gz");
        std::fs::write(&plain, content).unwrap();
        std::fs::write(&zipped, gzip(content)).unwrap();
        assert_eq!(
            collect_jsonl_lines(&zipped, 0).unwrap(),
            collect_jsonl_lines(&plain, 0).unwrap()
        );
        let mut corrupt = gzip(content);
        let trailer = corrupt.len() - 8;
        corrupt[trailer] ^= 1;
        std::fs::write(&zipped, corrupt).unwrap();
        // The corruption surfaces when the stream reaches the trailer: some
        // rows may be delivered first, but the read never returns cleanly.
        assert!(collect_jsonl_lines(&zipped, 0).is_err());
    }

    #[test]
    fn jsonl_lines_gzip_multi_member_and_zero_padding() {
        let mut input = gzip(b"{\"a\":1}\n");
        input.extend_from_slice(&[0; 16]);
        input.extend_from_slice(&gzip(b"{\"b\":2}\n"));
        input.extend_from_slice(&[0; 3]);
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.jsonl.gz");
        std::fs::write(&path, input).unwrap();
        let lines = collect_jsonl_lines(&path, 0).unwrap();
        let texts: Vec<&[u8]> = lines.iter().map(|(_, bytes)| bytes.as_slice()).collect();
        assert_eq!(texts, [b"{\"a\":1}", b"{\"b\":2}"]);
    }

    #[test]
    fn jsonl_lines_gzip_ceiling_fires_incrementally() {
        // One 4 KiB record line: the ceiling must fire while reading it, not
        // after materializing the whole line, and the reported observed bytes
        // match the whole-file reader's `take(limit + 1)` truncation.
        let big_record = format!("{{\"text\":\"{}\"}}", "x".repeat(4096));
        let mut content = b"{\"ok\":true}\n".to_vec();
        content.extend_from_slice(big_record.as_bytes());
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.jsonl.gz");
        std::fs::write(&path, gzip(&content)).unwrap();
        let mut lines = JsonlLines::open_with_limit(&path, 128).unwrap();
        let mut buffer = Vec::new();
        let first = lines.next_line(&mut buffer).unwrap();
        assert_eq!(
            first.map(|line| (line, super::super::trim_jsonl_line(&buffer).to_vec())),
            Some((1, b"{\"ok\":true}".to_vec()))
        );
        let error = lines.next_line(&mut buffer).unwrap_err();
        match error {
            DatasetError::DecodedGzipLimit {
                limit_bytes,
                observed_bytes,
                ..
            } => {
                assert_eq!(limit_bytes, 128);
                assert_eq!(observed_bytes, 129);
            }
            other => panic!("expected DecodedGzipLimit, got {other}"),
        }
        // Zero disables the ceiling entirely.
        std::fs::write(&path, gzip(&content)).unwrap();
        assert_eq!(collect_jsonl_lines(&path, 0).unwrap().len(), 2);
    }

    /// `next_line_append` frames exactly the records `next_line` frames, with
    /// the same line numbers and the same trimmed bytes, when the caller keeps
    /// appending to one buffer.
    #[test]
    fn next_line_append_matches_next_line_across_framings() {
        // LF, CRLF, a lone CR, blank records (which consume a line number but
        // yield nothing), padding-only records, and a final record with no
        // terminator.
        let content = b"{\"a\":1}\r\n\r\n{\"b\":2}\r{\"c\":3}\n  \n{\"d\":4}";
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("rows.jsonl");
        std::fs::write(&path, content).unwrap();

        let mut serial = JsonlLines::open_with_limit(&path, 0).unwrap();
        let mut expected = Vec::new();
        let mut buffer = Vec::new();
        while let Some(line_number) = serial.next_line(&mut buffer).unwrap() {
            expected.push((line_number, super::super::trim_jsonl_line(&buffer).to_vec()));
        }

        let mut batched = JsonlLines::open_with_limit(&path, 0).unwrap();
        let mut framed = Vec::new();
        let mut actual = Vec::new();
        let mut raw_total = 0_usize;
        while let Some(record) = batched.next_line_append(&mut framed).unwrap() {
            raw_total += record.raw_len;
            actual.push((
                record.line,
                super::super::trim_jsonl_line(&framed[record.start..record.end]).to_vec(),
            ));
        }
        assert_eq!(raw_total, framed.len(), "raw_len must cover the buffer");

        assert_eq!(actual, expected);
        assert_eq!(
            expected,
            vec![
                (1, b"{\"a\":1}".to_vec()),
                (3, b"{\"b\":2}".to_vec()),
                (4, b"{\"c\":3}".to_vec()),
                (6, b"{\"d\":4}".to_vec()),
            ]
        );
        // The two blank records (`\r\n` and `  \n`, 5 bytes) contribute no
        // bytes to the batch; every other byte is retained.
        assert_eq!(framed.len(), content.len() - 5);
    }
}
