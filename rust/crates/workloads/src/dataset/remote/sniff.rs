// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Decide whether a remote trace's first record has timestamps from a leading
//! byte range.
//!
//! Oracle port of the Python oracle's remote sniff module: the access preflight
//! escalates prefix reads through [`PREFIX_STEPS`] and asks
//! [`sniff_first_record_timestamp`] after each one, so a timestamped trace is
//! promoted without waiting for the full download. The answer must equal what
//! the local reader would decide from the downloaded file, so this mirrors the
//! local reader's framing: gzip is decoded (multi-member, with legal zero
//! padding), anything else is read as text, and lines split on the universal
//! newline set.
//!
//! Nothing here performs I/O. The production remote resolver supplies bounded
//! prefix bytes and applies this decision before full materialization.
//!
//! One departure from the oracle is deliberate: a record nested deeper than
//! serde's 128-level cap reads as "no timestamp" where the oracle's `orjson`
//! accepts 1024 levels. The native local probe errors on the same record
//! rather than promoting it, so neither native path promotes what the oracle
//! would; matching `orjson` here would only move the disagreement.

use std::io::Read;

use crate::dataset::loader::file::GzipMembers;
use crate::dataset::loader::trim_jsonl_line;

/// Prefix sizes the access preflight escalates through, smallest first.
pub const PREFIX_STEPS: [u64; 3] = [64 * 1024, 1024 * 1024, 8 * 1024 * 1024];

/// A first line longer than this is left undecided rather than buffered
/// further, so a compressible prefix cannot inflate without bound; the full
/// download decides instead.
pub const MAX_FIRST_LINE_BYTES: usize = 2 * PREFIX_STEPS[2] as usize;

/// Total inflated bytes the gzip path will scan before giving up.
///
/// [`MAX_FIRST_LINE_BYTES`] bounds only the pending first line, and blank
/// lines are drained, so a prefix of newlines or whitespace could otherwise
/// inflate at deflate's ~1000:1 ratio and be scanned for tens of seconds. A
/// prefix is at most [`PREFIX_STEPS`]`[2]` compressed and a legitimate first
/// record is tiny, so a stream past this bound is padding or a decompression
/// bomb; the full download decides instead.
pub const MAX_INFLATED_BYTES: usize = 64 * 1024 * 1024;

/// Suffixes whose schema sits in the footer, so a leading byte range cannot
/// decide them and the full download is read instead.
pub const COLUMNAR_SUFFIXES: [&str; 4] = [".parquet", ".arrow", ".feather", ".ipc"];

/// RFC 1952 magic: a format constant, not a suffix or tuning threshold.
const GZIP_MAGIC: [u8; 2] = [0x1f, 0x8b];

/// Inflated bytes pulled per decode step, matching the oracle's
/// `_INFLATE_CHUNK`.
const INFLATE_CHUNK: usize = 64 * 1024;

/// `true`/`false` once the first record is fully inside `prefix`; `None` when
/// undecided.
///
/// `None` means more bytes are needed, or the first line (inflated) exceeds
/// [`MAX_FIRST_LINE_BYTES`]; the caller then reads the full download instead.
/// Gzip is decoded, anything else is read as text, so zstd and other binaries
/// read as "no timestamp" exactly as they do locally.
pub fn sniff_first_record_timestamp(prefix: &[u8], complete: bool) -> Option<bool> {
    let mut lines = LineScanner::default();
    if prefix.starts_with(&GZIP_MAGIC) {
        let mut decoder = GzipMembers::new(std::io::Cursor::new(prefix));
        // A decoder failure must lose only the member it came from, which is
        // what the oracle's generator does: every completed member's output is
        // yielded and scanned before the next member is touched.
        decoder.stop_at_member_boundaries();
        let mut chunk = vec![0u8; INFLATE_CHUNK];
        // The byte a full-buffer probe read past the step's bound. It belongs
        // to the next step and is scanned there, so the order is unchanged.
        let mut carry: Option<u8> = None;
        // Total inflated bytes scanned, bounded so a compressible prefix cannot
        // be inflated without limit.
        let mut inflated = 0usize;
        loop {
            // One step decodes up to [`INFLATE_CHUNK`] bytes of one member,
            // which is the output bound of the oracle's single `zlib` call.
            // Within a step a corrupt stream fails the call that would have
            // produced the output, so it preempts those bytes.
            let mut filled = 0;
            if let Some(byte) = carry.take() {
                chunk[0] = byte;
                filled = 1;
            }
            let mut ended = false;
            let mut truncated = false;
            let mut corrupt = false;
            while filled < chunk.len() {
                match decoder.read(&mut chunk[filled..]) {
                    Ok(0) => {
                        ended = true;
                        break;
                    }
                    Ok(count) => filled += count,
                    Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => {
                        truncated = true;
                        ended = true;
                        break;
                    }
                    Err(_) => {
                        corrupt = true;
                        break;
                    }
                }
            }
            if !ended && !corrupt && filled == chunk.len() {
                // A member that ends exactly at the output bound is still
                // validated inside the oracle's call, so a full buffer must
                // not defer its trailer. One byte past the bound tells the two
                // apart without losing that byte.
                let mut probe = [0u8; 1];
                match decoder.read(&mut probe) {
                    Ok(0) => ended = true,
                    Ok(_) => carry = Some(probe[0]),
                    Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => {
                        truncated = true;
                        ended = true;
                    }
                    Err(_) => corrupt = true,
                }
            }
            if corrupt {
                return Some(false);
            }
            if let Some(answer) = lines.push(&chunk[..filled]) {
                return Some(answer);
            }
            inflated = inflated.saturating_add(filled);
            if inflated > MAX_INFLATED_BYTES {
                return None;
            }
            if lines.pending_len() > MAX_FIRST_LINE_BYTES {
                return None;
            }
            if ended {
                // A member that ends mid-stream is not corruption: the bytes it
                // did decode still decide, exactly as the oracle's zlib call
                // returns its output for a truncated stream. A whole object
                // that ends mid-member is corruption in the oracle
                // (`_CorruptGzip`), so its trailing partial line never decides.
                if truncated && complete {
                    return Some(false);
                }
                if !truncated && !decoder.is_finished() {
                    // End of one member; the next one is a fresh step.
                    continue;
                }
                break;
            }
        }
    } else {
        if let Some(answer) = lines.push(prefix) {
            return Some(answer);
        }
        if lines.pending_len() > MAX_FIRST_LINE_BYTES {
            return None;
        }
    }
    if !complete {
        return None;
    }
    // A trailing partial line is the whole first record only once the object
    // has ended; an unparseable or blank one is "no timestamp".
    Some(parse_line(lines.pending()).unwrap_or(false))
}

/// Read the first record's timestamp presence from the fewest prefix bytes.
///
/// `read_prefix(nbytes)` returns the first `nbytes` bytes of the object and
/// whether the object ended inside them. `Ok(None)` means the caller reads the
/// full download and decides locally — the oracle's
/// `_downloaded_first_record_has_timestamp` fallback. That is the answer for a
/// columnar `filename`, whose schema sits in the footer, and for every prefix
/// that stayed undecided (or for an object that ended undecided).
///
/// The oracle's other three gates are probe state this module does not see: a
/// directory with no parquet shards (`probe.data_is_dir and probe.data_files is
/// None` answers `false` with no download at all), a Hugging Face parquet
/// layout (`probe.data_files`), and offline mode. The caller applies those
/// before calling.
pub fn remote_first_record_has_timestamp<E, F>(
    filename: &str,
    mut read_prefix: F,
) -> std::result::Result<Option<bool>, E>
where
    F: FnMut(u64) -> std::result::Result<(Vec<u8>, bool), E>,
{
    if is_columnar_filename(filename) {
        return Ok(None);
    }
    for nbytes in PREFIX_STEPS {
        let (data, complete) = read_prefix(nbytes)?;
        // The sniff is bounded only if the reader honors the requested range.
        // A resolver that returns the whole object (or a server that ignores
        // the Range header) would buffer and decompress all of it here, so
        // refuse to decide from an oversized prefix and let the caller fall
        // back to the full download.
        if data.len() as u64 > nbytes {
            return Ok(None);
        }
        if let Some(result) = sniff_first_record_timestamp(&data, complete) {
            return Ok(Some(result));
        }
        if complete {
            break;
        }
    }
    Ok(None)
}

/// Whether `filename`'s suffix puts its schema in the footer, so a leading byte
/// range cannot decide it.
///
/// Mirrors `PurePosixPath(filename).suffix.lower() in COLUMNAR_SUFFIXES`: the
/// last non-empty `/`-separated component (pathlib drops a trailing slash), the
/// last `.` in it, and no suffix for a name that starts or ends with that dot.
pub fn is_columnar_filename(filename: &str) -> bool {
    let name = filename
        .rsplit('/')
        .find(|part| !part.is_empty())
        .unwrap_or_default();
    let Some(index) = name.rfind('.') else {
        return false;
    };
    if index == 0 || index + 1 >= name.len() {
        return false;
    }
    COLUMNAR_SUFFIXES.contains(&name[index..].to_ascii_lowercase().as_str())
}

/// The local answer for one line, or `None` when the local reader would skip
/// it (a blank line).
fn parse_line(line: &[u8]) -> Option<bool> {
    // The oracle's text probe returns false on `UnicodeDecodeError`.
    if std::str::from_utf8(line).is_err() {
        return Some(false);
    }
    let stripped = trim_jsonl_line(line);
    if stripped.is_empty() {
        return None;
    }
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(stripped) else {
        return Some(false);
    };
    let Some(record) = value.as_object() else {
        return Some(false);
    };
    Some(record_has_timestamp(record))
}

/// Whether one parsed trace record carries timestamp data: the oracle's
/// `record_has_timestamp` — a non-null `timestamp`, or a first `timing_events`
/// entry with a non-null `timestamp`.
fn record_has_timestamp(record: &serde_json::Map<String, serde_json::Value>) -> bool {
    if record
        .get("timestamp")
        .is_some_and(|value| !value.is_null())
    {
        return true;
    }
    crate::graph::weka_trace::tracelab::first_timing_event_has_timestamp(record)
}

/// Accumulates decoded bytes and yields an answer as soon as one line decides.
#[derive(Default)]
struct LineScanner {
    pending: Vec<u8>,
    line_start: usize,
}

impl LineScanner {
    /// Append `chunk`, scanning only the newly added bytes for line ends.
    fn push(&mut self, chunk: &[u8]) -> Option<bool> {
        // Bytes already in `pending` hold no line end, so only the new chunk
        // is scanned.
        let mut scan_from = self.pending.len();
        self.pending.extend_from_slice(chunk);
        while let Some((start, end)) = next_line_end(&self.pending, scan_from) {
            if let Some(answer) = parse_line(&self.pending[self.line_start..start]) {
                return Some(answer);
            }
            self.line_start = end;
            scan_from = end;
        }
        self.pending.drain(..self.line_start);
        self.line_start = 0;
        None
    }

    fn pending_len(&self) -> usize {
        self.pending.len()
    }

    fn pending(&self) -> &[u8] {
        &self.pending
    }
}

/// The oracle's `\r\n|\r|\n` search: the leftmost line end at or after `from`,
/// as `(line_end, next_line_start)`.
///
/// A trailing `\r` may be the first half of `\r\n`; either way the line ended.
fn next_line_end(bytes: &[u8], from: usize) -> Option<(usize, usize)> {
    let mut index = from;
    while index < bytes.len() {
        match bytes[index] {
            b'\r' => {
                let end = if bytes.get(index + 1) == Some(&b'\n') {
                    index + 2
                } else {
                    index + 1
                };
                return Some((index, end));
            }
            b'\n' => return Some((index, index + 1)),
            _ => index += 1,
        }
    }
    None
}
