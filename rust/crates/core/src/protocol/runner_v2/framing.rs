// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded newline-delimited JSON frame reading shared by the control-command
//! and (in tests) event decoders, and the framed-length rule of the
//! `SweepEventV2` family.

use std::io::BufRead;

/// Maximum bytes (including the terminating newline) for one `ControlV2` frame.
pub const MAX_CONTROL_FRAME_BYTES: usize = 64 * 1024;
/// Maximum bytes (including the terminating newline) for one `RunEventV2` frame.
pub const MAX_EVENT_FRAME_BYTES: usize = 1024 * 1024;

/// On-the-wire size of a payload of `payload_len` bytes: the payload plus its
/// terminating LF. Every encoder, decoder and bounded reader of the
/// `SweepEventV2` family ([`crate::protocol::sweep_run_event`]) measures a payload with
/// this, so a payload an encoder accepts is always a frame the reader
/// delivers; the bounds above count the same LF. An identical copy serves the
/// eval frame family in `aiperf-eval-execution` (`frame_bound.rs`), kept
/// separate so the eval vocabulary never depends on this config-tier crate;
/// change both together.
#[must_use]
pub(crate) const fn framed_len(payload_len: usize) -> usize {
    payload_len.saturating_add(1)
}

/// Whether a payload of `payload_len` bytes, once framed, exceeds `max_bytes`.
#[must_use]
pub(crate) const fn exceeds_frame_bound(payload_len: usize, max_bytes: usize) -> bool {
    framed_len(payload_len) > max_bytes
}

/// A failure reading one bounded newline-delimited JSON frame.
#[derive(Debug)]
pub enum FrameError {
    /// The line was empty (a bare newline with no content).
    Empty,
    /// The frame would exceed its configured byte bound.
    OverLimit { limit: usize },
    /// The frame bytes were not valid UTF-8.
    InvalidUtf8,
    /// The underlying reader failed.
    Io(std::io::Error),
}

impl std::fmt::Display for FrameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FrameError::Empty => write!(f, "blank frame line"),
            FrameError::OverLimit { limit } => write!(f, "frame exceeds {limit} bytes"),
            FrameError::InvalidUtf8 => write!(f, "frame is not valid UTF-8"),
            FrameError::Io(error) => write!(f, "frame read failed: {error}"),
        }
    }
}

impl std::error::Error for FrameError {}

/// Read one newline-delimited frame without ever buffering past `max_bytes`.
///
/// Returns `Ok(None)` on clean end-of-stream before any byte of a new frame
/// is read. A frame's byte count includes its terminating newline; the
/// instant the accumulated count would exceed `max_bytes`, this returns
/// `Err(FrameError::OverLimit)` without allocating further. A frame with no
/// content before its newline is `Err(FrameError::Empty)`.
pub fn read_bounded_frame(
    reader: &mut impl BufRead,
    max_bytes: usize,
) -> Result<Option<Vec<u8>>, FrameError> {
    let mut buf = Vec::new();
    let mut byte = [0u8; 1];
    let mut saw_any_byte = false;
    loop {
        let read = std::io::Read::read(reader, &mut byte).map_err(FrameError::Io)?;
        if read == 0 {
            if !saw_any_byte {
                return Ok(None);
            }
            // EOF without a trailing newline: treat accumulated bytes as the
            // final frame so a well-formed final line without a trailing
            // newline still decodes, matching common process-pipe behavior.
            break;
        }
        saw_any_byte = true;
        if buf.len() + 1 > max_bytes {
            return Err(FrameError::OverLimit { limit: max_bytes });
        }
        if byte[0] == b'\n' {
            break;
        }
        buf.push(byte[0]);
    }
    if buf.is_empty() {
        return Err(FrameError::Empty);
    }
    if std::str::from_utf8(&buf).is_err() {
        return Err(FrameError::InvalidUtf8);
    }
    Ok(Some(buf))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn reads_one_frame_and_strips_newline() {
        let mut reader = Cursor::new(b"{\"a\":1}\n".to_vec());
        let frame = read_bounded_frame(&mut reader, 1024).unwrap().unwrap();
        assert_eq!(frame, b"{\"a\":1}");
    }

    #[test]
    fn reads_multiple_frames_from_one_read_call_worth_of_buffer() {
        let mut reader = Cursor::new(b"{\"a\":1}\n{\"b\":2}\n".to_vec());
        let first = read_bounded_frame(&mut reader, 1024).unwrap().unwrap();
        let second = read_bounded_frame(&mut reader, 1024).unwrap().unwrap();
        assert_eq!(first, b"{\"a\":1}");
        assert_eq!(second, b"{\"b\":2}");
        assert!(read_bounded_frame(&mut reader, 1024).unwrap().is_none());
    }

    #[test]
    fn clean_eof_before_any_byte_is_none() {
        let mut reader = Cursor::new(Vec::new());
        assert!(read_bounded_frame(&mut reader, 1024).unwrap().is_none());
    }

    #[test]
    fn blank_line_is_empty_error() {
        let mut reader = Cursor::new(b"\n".to_vec());
        assert!(matches!(
            read_bounded_frame(&mut reader, 1024),
            Err(FrameError::Empty)
        ));
    }

    #[test]
    fn over_limit_frame_fails_closed_without_full_buffering() {
        let payload = vec![b'a'; 200];
        let mut reader = Cursor::new(payload);
        let error = read_bounded_frame(&mut reader, 64).unwrap_err();
        assert!(matches!(error, FrameError::OverLimit { limit: 64 }));
    }

    #[test]
    fn invalid_utf8_fails_closed() {
        let mut reader = Cursor::new(vec![0xff, 0xfe, b'\n']);
        assert!(matches!(
            read_bounded_frame(&mut reader, 1024),
            Err(FrameError::InvalidUtf8)
        ));
    }

    #[test]
    fn final_line_without_trailing_newline_still_decodes() {
        let mut reader = Cursor::new(b"{\"a\":1}".to_vec());
        let frame = read_bounded_frame(&mut reader, 1024).unwrap().unwrap();
        assert_eq!(frame, b"{\"a\":1}");
    }
}
