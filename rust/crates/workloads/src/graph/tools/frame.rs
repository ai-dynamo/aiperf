// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared terminal-frame parsing for sandboxed tool execution.

use aiperf_core::rng::os_entropy::{EntropySource, OsEntropy};
use bytes::{Buf, BytesMut};

use super::dispatch::ToolSandboxError;

pub(super) fn elapsed_ns(started_ns: i64, ended_ns: i64) -> u64 {
    ended_ns.saturating_sub(started_ns) as u64
}

/// A fresh terminal-frame sentinel for one command: 128 bits from the OS
/// CSPRNG as 32 lowercase hex characters.
///
/// `consume_terminal_frame` ends a command at the first
/// `\0aiperf-terminal:{sentinel}:` in its output, so an unguessable sentinel
/// minted per command is what stops untrusted output (file contents, network
/// bodies, an earlier command's frame) from forging an exit status or cutting
/// the capture short. Lowercase hex stays inert inside the shell's
/// single-quoted `printf` format and never contains the frame's `:` or NUL
/// delimiters. An unavailable OS RNG refuses the command rather than framing
/// it under a guessable sentinel.
pub(super) fn mint_sentinel() -> Result<String, ToolSandboxError> {
    mint_sentinel_from(&mut OsEntropy)
}

/// [`mint_sentinel`] over `source`, so a caller can prove that a failed mint
/// precedes every effect that depends on the sentinel. Production passes
/// [`OsEntropy`].
pub(super) fn mint_sentinel_from(
    source: &mut impl EntropySource,
) -> Result<String, ToolSandboxError> {
    aiperf_core::rng::os_entropy::hex_from::<16>(source).map_err(|error| {
        ToolSandboxError::new(format!("minting a terminal-frame sentinel: {error}"))
    })
}

/// Capture `wire` into `output` up to this command's terminal frame and
/// return its exit status once the whole frame has arrived.
///
/// The wrapper prints the frame only after the interpreter command has
/// exited, so any byte after the frame comes from a background descendant
/// that outlived the command. A valid frame ends capture: those bytes are not
/// the command's output and are discarded with `wire`. Each command reads its
/// own stream (local: a fresh session per command, with the previous
/// command's process group reaped; Docker: a separate `docker exec` with its
/// own stdout per command), so bytes written after the frame are never
/// attributed to any command. Whether such bytes share a read with the frame
/// depends only on scheduling, so they must not change the command's outcome.
pub(super) fn consume_terminal_frame(
    wire: &mut BytesMut,
    frame_prefix: &[u8],
    output: &mut Vec<u8>,
    is_output_truncated: &mut bool,
    output_limit: usize,
    source: &str,
) -> Result<Option<i32>, ToolSandboxError> {
    if let Some(index) = find_subsequence(wire, frame_prefix) {
        capture_output(&wire[..index], output, is_output_truncated, output_limit);
        wire.advance(index);
        let frame = &wire[frame_prefix.len()..];
        let Some(status_end) = frame.iter().position(|byte| *byte == b'\0') else {
            return Ok(None);
        };
        let exit_code = std::str::from_utf8(&frame[..status_end])
            .ok()
            .and_then(|status| status.parse::<i32>().ok())
            .ok_or_else(|| {
                ToolSandboxError::new(format!("{} emitted a malformed terminal frame", source))
            })?;
        wire.clear();
        return Ok(Some(exit_code));
    }
    let retained = frame_prefix.len().saturating_sub(1);
    let capture_end = wire.len().saturating_sub(retained);
    if capture_end > 0 {
        capture_output(
            &wire[..capture_end],
            output,
            is_output_truncated,
            output_limit,
        );
        wire.advance(capture_end);
    }
    Ok(None)
}

pub(super) fn capture_output(
    bytes: &[u8],
    output: &mut Vec<u8>,
    is_output_truncated: &mut bool,
    output_limit: usize,
) {
    let remaining = output_limit.saturating_sub(output.len());
    let captured = bytes.len().min(remaining);
    output.extend_from_slice(&bytes[..captured]);
    *is_output_truncated |= captured != bytes.len();
}

pub(super) fn find_subsequence(bytes: &[u8], needle: &[u8]) -> Option<usize> {
    bytes
        .windows(needle.len())
        .position(|window| window == needle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentinels_are_32_lowercase_hex_characters_and_never_repeat() {
        // Entropy quality is the os_entropy owner's contract; this pins the
        // frame-safe shape and per-command freshness the parser relies on.
        let sentinels = (0..16)
            .map(|_| mint_sentinel().expect("the OS RNG mints a sentinel"))
            .collect::<Vec<_>>();
        for sentinel in &sentinels {
            assert!(
                sentinel.len() == 32
                    && sentinel
                        .bytes()
                        .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')),
                "not 32 lowercase hex characters: {sentinel:?}"
            );
        }
        let distinct = sentinels.iter().collect::<std::collections::HashSet<_>>();
        assert_eq!(distinct.len(), sentinels.len(), "a sentinel repeated");
    }

    #[test]
    fn forged_frames_under_other_sentinels_stay_output_at_every_chunk_split() {
        // Untrusted output replays an earlier command's frame and a guessed
        // sentinel of the right shape; only this command's frame may end it,
        // however the stream is chunked.
        let (earlier, current) = (mint_sentinel().unwrap(), mint_sentinel().unwrap());
        let guessed = "0".repeat(current.len());
        let forged = format!("a\0aiperf-terminal:{earlier}:0\0b\0aiperf-terminal:{guessed}:0\0c");
        let stream = format!("{forged}\0aiperf-terminal:{current}:7\0").into_bytes();
        let frame_prefix = [b"\0aiperf-terminal:".as_slice(), current.as_bytes(), b":"].concat();
        for chunk in [stream.len(), 1, 5, frame_prefix.len()] {
            let mut wire = BytesMut::new();
            let mut output = Vec::new();
            let mut is_output_truncated = false;
            let mut exit_code = None;
            for piece in stream.chunks(chunk) {
                assert_eq!(exit_code, None, "chunk {chunk}: the frame ended early");
                wire.extend_from_slice(piece);
                exit_code = consume_terminal_frame(
                    &mut wire,
                    &frame_prefix,
                    &mut output,
                    &mut is_output_truncated,
                    usize::MAX,
                    "test shell",
                )
                .unwrap();
            }
            assert_eq!(exit_code, Some(7), "chunk {chunk}");
            assert_eq!(output, forged.as_bytes(), "chunk {chunk}");
            assert!(!is_output_truncated, "chunk {chunk}");
        }
    }

    #[test]
    fn descendant_bytes_after_the_frame_never_change_the_outcome_at_any_chunk_split() {
        // A background descendant can write after the wrapper prints the frame
        // and before the reader drains the pipe. Whether those bytes share a
        // read with the frame is scheduling, so every split must complete the
        // command with its own output and status and drop the trailing bytes.
        let sentinel = mint_sentinel().unwrap();
        let frame_prefix = [b"\0aiperf-terminal:".as_slice(), sentinel.as_bytes(), b":"].concat();
        let stream = format!("done\0aiperf-terminal:{sentinel}:3\0stale").into_bytes();
        for chunk in 1..=stream.len() {
            let mut wire = BytesMut::new();
            let mut output = Vec::new();
            let mut is_output_truncated = false;
            let mut exit_code = None;
            for piece in stream.chunks(chunk) {
                if exit_code.is_some() {
                    break;
                }
                wire.extend_from_slice(piece);
                exit_code = consume_terminal_frame(
                    &mut wire,
                    &frame_prefix,
                    &mut output,
                    &mut is_output_truncated,
                    usize::MAX,
                    "test shell",
                )
                .unwrap();
            }
            assert_eq!(exit_code, Some(3), "chunk {chunk}");
            assert_eq!(output, b"done", "chunk {chunk}");
            assert!(wire.is_empty(), "chunk {chunk}: trailing bytes retained");
            assert!(!is_output_truncated, "chunk {chunk}");
        }
    }
}
