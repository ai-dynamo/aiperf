// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Test-only capture of `tracing` output.
//!
//! Installs a thread-local `fmt` subscriber whose writer appends formatted
//! lines to a shared buffer, so a test can assert on emitted log lines without
//! touching (or racing) the process-global subscriber.

use std::sync::{Arc, Mutex};

use tracing_subscriber::fmt::MakeWriter;

/// A [`MakeWriter`] that appends every formatted line to a shared buffer.
#[derive(Clone, Default)]
pub struct CaptureWriter(Arc<Mutex<Vec<u8>>>);

impl CaptureWriter {
    /// The bytes captured so far, as a lossy UTF-8 string.
    pub fn contents(&self) -> String {
        String::from_utf8_lossy(&self.0.lock().expect("capture buffer")).into_owned()
    }
}

impl std::io::Write for CaptureWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0
            .lock()
            .expect("capture buffer")
            .extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> MakeWriter<'a> for CaptureWriter {
    type Writer = CaptureWriter;

    fn make_writer(&'a self) -> Self::Writer {
        self.clone()
    }
}

/// Run `f` with a thread-local subscriber that captures formatted log lines,
/// returning its result alongside the captured text. The subscriber is
/// thread-local, so `f` must run on the calling thread (a current-thread
/// runtime or a plain blocking call).
///
/// `tracing` caches every callsite's interest process-wide, and a callsite
/// cached as `never` is skipped before the current subscriber is ever
/// consulted. Two things keep a callsite this capture needs from being cached
/// that way:
///
/// * a second, silent dispatcher is held alive for the duration, which keeps
///   `tracing-core` off its single-dispatcher fast path. That path resolves a
///   *newly registered* callsite's interest against the **registering** thread's
///   own default, so a subscriber-less thread that hits the callsite first would
///   otherwise cache `never` while this capture is running; and
/// * the interest cache is rebuilt once the capture subscriber is registered, so
///   callsites registered before the capture started are re-evaluated against
///   it. `Dispatch::new` already triggers that rebuild; the explicit call is
///   belt-and-braces so this does not depend on an implicit side effect.
///
/// Together these make the capture independent of which other tests in the
/// binary have already touched the callsite, in either order.
///
/// This is not an absolute guarantee. `tracing-core` computes a callsite's
/// interest and stores it without holding a lock across the two steps, so a
/// first registration whose read of the live-dispatcher set straddles this
/// function's setup can still commit a stale `never` afterwards. A test that
/// needs an absolute guarantee against that window must still isolate itself
/// with [`crate::isolation::ran_in_child`]; the window is a single
/// registration, not the systematic ordering failure this function fixes.
pub fn capture_logs<T>(f: impl FnOnce() -> T) -> (T, String) {
    capture_logs_at_level(tracing::Level::INFO, f)
}

/// Capture with an explicit maximum level, sharing [`capture_logs`]'s silent
/// dispatcher, cache rebuild and child-isolation requirements.
pub fn capture_logs_at_level<T>(level: tracing::Level, f: impl FnOnce() -> T) -> (T, String) {
    capture_logs_at(tracing::level_filters::LevelFilter::from_level(level), f)
}

/// [`capture_logs`] with an explicit maximum level.
///
/// [`capture_logs`] keeps the `fmt` subscriber's default `INFO` ceiling, so a
/// test that asserts on a `DEBUG` diagnostic must ask for it here. Everything
/// else about the capture — the thread-local subscriber, the interest-cache
/// handling, and the calling-thread requirement — is unchanged.
pub fn capture_logs_at<T>(
    max_level: tracing::level_filters::LevelFilter,
    f: impl FnOnce() -> T,
) -> (T, String) {
    let writer = CaptureWriter::default();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(max_level)
        .with_writer(writer.clone())
        .with_ansi(false)
        .with_target(false)
        .finish();
    let silent = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::new());
    let dispatch = tracing::Dispatch::new(subscriber);
    tracing::callsite::rebuild_interest_cache();
    let value = tracing::dispatcher::with_default(&dispatch, f);
    drop(silent);
    (value, writer.contents())
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use std::sync::mpsc;

    use super::*;
    use crate::isolation::ran_in_child;

    /// Registered by the test itself, with no subscriber installed, before the
    /// capture starts.
    fn emit_warm_probe() {
        tracing::warn!("warm-probe");
    }

    /// First registered by a *different* thread. If the capture's dispatcher
    /// were the only live one at that moment, the registration would cache
    /// `never` and the capture would miss the event.
    fn emit_concurrent_probe() {
        tracing::warn!("concurrent-probe");
    }

    // Both probes read and mutate the process-wide callsite interest cache, so
    // each runs in its own child process (see `crate::isolation::ran_in_child`). Serialising them in-process would still let a later
    // tracing-touching test in this binary flip the cache and make these
    // tests pass vacuously.

    #[test]
    fn explicit_capture_level_filters_debug_without_changing_the_default() {
        if ran_in_child(
            concat!(
                module_path!(),
                "::explicit_capture_level_filters_debug_without_changing_the_default"
            ),
            &[],
        ) {
            return;
        }
        let emit = || {
            tracing::debug!("debug-level-probe");
            tracing::info!("info-level-probe");
        };
        let (_, default_logs) = capture_logs(emit);
        assert!(default_logs.contains("info-level-probe"));
        assert!(!default_logs.contains("debug-level-probe"));
        let (_, debug_logs) = capture_logs_at_level(tracing::Level::DEBUG, emit);
        assert!(debug_logs.contains("info-level-probe"));
        assert!(debug_logs.contains("debug-level-probe"));
    }

    #[test]
    fn capture_sees_a_callsite_registered_before_the_capture() {
        if ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(capture_sees_a_callsite_registered_before_the_capture)
            ),
            &[],
        ) {
            return;
        }
        emit_warm_probe();
        let (_, logs) = capture_logs(emit_warm_probe);
        assert!(logs.contains("warm-probe"), "captured nothing: {logs:?}");
    }

    #[test]
    fn capture_sees_a_callsite_another_thread_registers_without_a_subscriber() {
        if ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(capture_sees_a_callsite_another_thread_registers_without_a_subscriber)
            ),
            &[],
        ) {
            return;
        }
        let barrier = Arc::new(Barrier::new(2));
        let (registered_tx, registered_rx) = mpsc::channel();

        let worker_barrier = Arc::clone(&barrier);
        let worker = std::thread::spawn(move || {
            worker_barrier.wait();
            emit_concurrent_probe();
            registered_tx.send(()).expect("signal registration");
        });

        let (_, logs) = capture_logs(|| {
            barrier.wait();
            registered_rx.recv().expect("wait for the other thread");
            emit_concurrent_probe();
        });
        worker.join().expect("worker thread");

        assert!(
            logs.contains("concurrent-probe"),
            "captured nothing: {logs:?}"
        );
    }
}
