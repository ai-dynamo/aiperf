// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The command surface's output and usage-error classification, shared by
//! every command library.
//!
//! A usage error is decided from argv alone; the command host maps any error
//! chain carrying the marker to exit code 2.
//!
//! Shared stdout/stderr emission for the command surface. The clap outcome
//! handling that prints through these emitters stays with the command host.
//!
//! The Rust runtime keeps SIGPIPE ignored, so a closed reader surfaces as
//! [`io::ErrorKind::BrokenPipe`] instead of terminating the process. The
//! non-interactive command surface — help and completion paths, listing and
//! validation printers, the config/kube/eval/playback/cache result and
//! report printers, the pod-log dump, the `profile`
//! run-started status line printed from the native event-reader thread
//! (completion is a tracing log event, not an echo — the styled
//! console summary owns completion presentation), the failed-run stderr
//! status line and the no-bars progress cancel/drain notices,
//! the SLURM script emitter and the `chat --quick` statistics report —
//! treats a broken pipe as a quiet success rather than a panic (`println!`)
//! or an `aiperf: error: ... Broken pipe` report. Unbounded streams use
//! `emit_stream`, which propagates the broken pipe so the stream
//! terminates instead of running forever with nowhere to print; the caller
//! maps that outcome to the same quiet exit (the `kube list --watch`
//! dispatcher does). One bounded printer deliberately propagates too: the
//! destructive-cleanup confirmation inventory uses `emit_strict_into`,
//! because an undelivered target listing must abort the flow before the
//! prompt (the data-loss gate), never prompt on count alone; the
//! pre-authorized `--force` cleanup path has no gate reading the listing
//! and stays on the quiet sink. Three further deliberate
//! exceptions: the `graph` validate/explain/visualize reports fold every
//! output failure, closed pipes included, into their structured
//! `OutputWriteFailed` diagnostics taxonomy; the private kube-role
//! materialization/rejection payloads are a machine wire to the operator,
//! which like the protocol-v2 stdio boundary must observe EPIPE as an
//! error; and the `profile` results-summary echo propagates an output
//! failure to its caller, which downgrades it to a redacted warning — a
//! failed echo is presentation only and never replaces the child's
//! terminal classification or skips artifact ownership publication.
//! The same arm's remaining stdout notices — the
//! failed-request threshold hint and the cancelled-early notice —
//! discard EPIPE as best-effort writes, so a closed reader cannot fail
//! the outcome or strand ownership publication there either.
//! Remnant raw printers on the stdout side are `kube_client` controller
//! progress and the dashboard URL, the chat streamed reply (best-effort raw
//! writes that currently discard every write error), and the dev-only `src/bin`
//! document generators. (The progress bars are not
//! remnant printers: indicatif draws them to stderr, and only when stderr
//! IS a terminal, so they can never meet a closed pipe.) On
//! the stderr side the top-level error reports ride the quiet emitter,
//! and every command-internal report path (config, cache,
//! kube, metrics, eval, plugins, playback, chat, diagnostics, kube_roles,
//! speed_bench, kube_client) rides it too. A call site that reports
//! an outcome already determined — a usage error's argv-decided code, a run's
//! terminal code, a warning before success, a per-item failure the command
//! continues past — discards the write result with `let _ =`, so a failing
//! stderr device cannot replace that code with the runtime-failure 1.
//! Three families keep propagating, because there the write is a
//! protocol step rather than a report: the confirmation prompts and the
//! pre-publication authorization record, where an undelivered message must
//! abort the flow before it acts, and the credential-recovery notices, which
//! deliberately convert the failure into a named error. The raw stderr
//! writes that remain outside this emitter carry test-only or presentation
//! content: the test skip and probe notices, the dev-only `src/bin`
//! generators' error lines, and production printers for diagnostics and
//! terminal-restore notices.
//! Process-wide SIGPIPE handling stays untouched: the profile parent
//! must keep observing EPIPE as an error on the protocol-v2 stdio
//! pipe to the execution child.

/// Marker for usage errors: the command line itself is invalid (unknown
/// option, missing required argument, invalid option value, or a rejected
/// option combination), decided from argv alone. `main` maps any error chain
/// carrying it to the documented usage exit code 2 instead of the
/// runtime-failure code 1.
#[derive(Debug)]
pub struct UsageError(String);

impl std::fmt::Display for UsageError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for UsageError {}

/// Build the usage-error marker itself (see [`UsageError`]).
///
/// [`usage_error`] is the ordinary entry point; this one exists for a caller
/// that must carry the marker as a typed `#[source]` under its own outer error
/// instead of returning it as an `anyhow::Error`. The classification is the
/// type, not the message, so such a caller stays classifiable by
/// [`is_usage_error`] without the predicate having to know about it.
pub fn usage_error_marker(message: impl Into<String>) -> UsageError {
    UsageError(message.into())
}

/// Build a usage error (see [`UsageError`]).
pub fn usage_error(message: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(usage_error_marker(message))
}

/// Whether any error in the chain is a usage error.
pub fn is_usage_error(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| cause.is::<UsageError>())
}

use std::io::{self, Write};

/// Write `text` to stdout, treating a closed pipe as quiet success.
pub fn emit(text: &str) -> io::Result<()> {
    emit_into(&mut io::stdout().lock(), text)
}

/// Write `text` to stderr, treating a closed pipe as quiet success.
pub fn emit_err(text: &str) -> io::Result<()> {
    emit_into(&mut io::stderr().lock(), text)
}

/// The quiet core behind [`emit`]/[`emit_err`], against a caller-owned
/// sink so commands can unit-test their quiet-EPIPE behavior against a
/// closed writer.
pub fn emit_into(sink: &mut impl Write, text: &str) -> io::Result<()> {
    emit_bytes_into(sink, text.as_bytes())
}

/// Write raw `bytes` to stdout, treating a closed pipe as quiet success.
/// This is [`emit`] for content that is not guaranteed UTF-8 (fetched pod
/// logs), written byte-exactly; a broken pipe still ends quietly rather
/// than reporting `aiperf: error: ... Broken pipe` for a truncated read.
pub fn emit_bytes(bytes: &[u8]) -> io::Result<()> {
    emit_bytes_into(&mut io::stdout().lock(), bytes)
}

/// The single quiet-EPIPE core behind [`emit_into`] and [`emit_bytes`],
/// against a caller-owned sink so the byte path is unit-testable too.
pub(crate) fn emit_bytes_into(sink: &mut impl Write, bytes: &[u8]) -> io::Result<()> {
    match sink.write_all(bytes).and_then(|()| sink.flush()) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::BrokenPipe => Ok(()),
        Err(error) => Err(error),
    }
}

/// Write `text` to the given sink, propagating every failure — including a
/// closed pipe. This is the fail-closed sink for output the operator MUST
/// see before a subsequent decision: the destructive-cleanup confirmation
/// inventory is the canonical case — if the listing cannot be delivered
/// (EPIPE included) the command must fail before the prompt: the flow
/// never authorizes targets whose listing could not be delivered.
/// Non-streaming result printers use [`emit`]; unbounded streams use
/// [`emit_stream`]. Taking the sink (rather than locking stdout itself)
/// lets commands unit-test the fail-closed delivery against a closed
/// writer.
pub fn emit_strict_into(sink: &mut impl Write, text: &str) -> io::Result<()> {
    sink.write_all(text.as_bytes()).and_then(|()| sink.flush())
}

/// Write `text` to stdout, propagating every failure — including a closed
/// pipe — for unbounded streams (a `kube list --watch` event flow), where a
/// lost reader must reach the caller so it can end the stream instead of the
/// process panicking (`println!`) or running on forever with nowhere to
/// print ([`emit`]). The caller maps the broken pipe to a quiet exit. For a
/// bounded listing whose delivery is required (the cleanup confirmation
/// inventory), use [`emit_strict_into`] instead.
pub fn emit_stream(text: &str) -> io::Result<()> {
    let mut stdout = io::stdout().lock();
    stdout
        .write_all(text.as_bytes())
        .and_then(|()| stdout.flush())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usage_errors_are_detectable_through_anyhow_chains() {
        let error = usage_error("unknown option `--bogus`").context("while parsing");
        assert!(is_usage_error(&error));
        let runtime = anyhow::anyhow!("connection refused");
        assert!(!is_usage_error(&runtime));
    }

    struct BrokenPipeWriter;

    impl Write for BrokenPipeWriter {
        fn write(&mut self, _buffer: &[u8]) -> io::Result<usize> {
            Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "test broken pipe",
            ))
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    struct RealErrorWriter;

    impl Write for RealErrorWriter {
        fn write(&mut self, _buffer: &[u8]) -> io::Result<usize> {
            Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "test denial",
            ))
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn emit_into_swallows_broken_pipe_only() {
        assert!(emit_into(&mut BrokenPipeWriter, "help text").is_ok());
        let error = emit_into(&mut RealErrorWriter, "help text").expect_err("real I/O error");
        assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
    }

    #[test]
    fn emit_bytes_into_shares_the_quiet_core() {
        assert!(emit_bytes_into(&mut BrokenPipeWriter, b"raw\xFFbytes").is_ok());
        let error =
            emit_bytes_into(&mut RealErrorWriter, b"raw\xFFbytes").expect_err("real I/O error");
        assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
        let mut sink = Vec::new();
        emit_bytes_into(&mut sink, b"raw\xFFbytes").unwrap();
        assert_eq!(sink, b"raw\xFFbytes");
    }
}
