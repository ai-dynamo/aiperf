// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Operator shutdown-signal ownership for Docker-backed eval runtime blocks.
//!
//! `main()` unblocks SIGINT/SIGTERM for non-execute commands without
//! installing an owner, so without this wrapper the default disposition kills
//! the eval process outright: in-flight trial futures never drop, their
//! destructors never run, and mediated resources (task containers, guards,
//! proxies, DNS helpers, networks, images) leak onto the daemon. Losing the
//! select drops the suite future. Its worker pool signals active sessions and
//! joins their capture finalization and resource retirement before the
//! cancellation error propagates. Interrupted trials publish diagnostic
//! capture but no scored lifecycle terminal. A repeated signal is held by
//! the registered handlers while cleanup runs; SIGKILL remains the force
//! path.

use std::future::Future;
#[cfg(unix)]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};

/// Scopes that currently own shutdown signals (a suite or eligibility
/// select, the image pool). The eval dashboard's own signal streams consult
/// it: an owned signal cancels through its owner, an unowned one ends the
/// command after restoring the terminal.
static OWNERS: AtomicUsize = AtomicUsize::new(0);

/// An owner received a shutdown signal and is cancelling. Set before the
/// owner's guard drops, so a watcher that observes the same signal after the
/// owner already returned still attributes it to the owner.
#[cfg(unix)]
static CANCELLED: AtomicBool = AtomicBool::new(false);

// One CLI invocation owns one shutdown disposition. Preserve the first signal
// even if a repeated signal arrives while resources are draining.
static SHUTDOWN_SIGNAL: AtomicI32 = AtomicI32::new(0);

/// The operator interrupted the command with a shutdown signal. Callers that
/// own a resumable run directory attach its recovery command before mapping
/// this to the single-task interrupted exit code; any other error propagates.
#[derive(Debug, thiserror::Error)]
#[error("cancelled by operator shutdown signal")]
pub(super) struct OperatorShutdown {
    signal: i32,
}

impl OperatorShutdown {
    /// The first operator signal, with SIGINT as the non-POSIX fallback.
    pub(super) fn received() -> Self {
        let signal = SHUTDOWN_SIGNAL.load(Ordering::Acquire);
        Self {
            signal: if signal == 0 { 2 } else { signal },
        }
    }

    /// POSIX signal number to forward to the child process group.
    pub(super) fn signal(&self) -> i32 {
        self.signal
    }

    /// Shell disposition preserving SIGINT (130), SIGTERM (143), SIGHUP (129).
    pub(super) fn exit_code(&self) -> i32 {
        128 + self.signal
    }
}

#[cfg(unix)]
fn record_shutdown(signal: i32) {
    let _ = SHUTDOWN_SIGNAL.compare_exchange(0, signal, Ordering::AcqRel, Ordering::Acquire);
    CANCELLED.store(true, Ordering::Release);
}

/// Holds shutdown-signal ownership for its lifetime.
pub(super) struct ShutdownOwner(());

impl Drop for ShutdownOwner {
    fn drop(&mut self) {
        OWNERS.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Claim shutdown-signal ownership until the guard drops.
pub(super) fn own_shutdown() -> ShutdownOwner {
    OWNERS.fetch_add(1, Ordering::AcqRel);
    ShutdownOwner(())
}

/// Whether a scope that cancels gracefully owns shutdown signals now, or one
/// already took a shutdown signal and is cancelling. (The dashboard that
/// consults it is Unix-only.)
#[cfg(unix)]
pub(super) fn is_shutdown_owned() -> bool {
    OWNERS.load(Ordering::Acquire) > 0 || CANCELLED.load(Ordering::Acquire)
}

/// Runs a Docker-backed eval future to completion unless the operator
/// interrupts it with SIGINT, SIGTERM or SIGHUP, in which case the future is dropped
/// (the suite pool finalizes interrupted capture and retires resources before
/// joining its workers) and a cancellation error is returned.
#[cfg(unix)]
pub(super) async fn cancel_on_shutdown<F, T, E>(future: F) -> anyhow::Result<T>
where
    F: Future<Output = Result<T, E>>,
    E: Into<anyhow::Error>,
{
    use anyhow::Context;
    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .context("register the eval SIGTERM handler")?;
    let mut interrupt = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())
        .context("register the eval SIGINT handler")?;
    let mut hangup = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup())
        .context("register the eval SIGHUP handler")?;
    // Own only once the streams are registered, so an owned signal always
    // reaches this select.
    let _owner = own_shutdown();
    let cancelled = |signal| {
        record_shutdown(signal);
        anyhow::Error::new(OperatorShutdown::received())
    };
    tokio::select! {
        outcome = future => outcome.map_err(Into::into),
        _ = terminate.recv() => Err(cancelled(libc::SIGTERM)),
        _ = interrupt.recv() => Err(cancelled(libc::SIGINT)),
        _ = hangup.recv() => Err(cancelled(libc::SIGHUP)),
    }
}

/// Non-unix platforms have no POSIX signal streams to own; the eval future
/// runs to completion and the process relies on the default termination
/// behavior.
#[cfg(not(unix))]
pub(super) async fn cancel_on_shutdown<F, T, E>(future: F) -> anyhow::Result<T>
where
    F: Future<Output = Result<T, E>>,
    E: Into<anyhow::Error>,
{
    future.await.map_err(Into::into)
}

/// Own direct-run shutdown without dropping its capture/guard owner. The first
/// signal requests cooperative cancellation; the same future drains settlement,
/// reaper cleanup and raw capture before returning. Repeated signals remain held.
#[cfg(unix)]
pub(super) async fn drain_on_shutdown<F, T>(
    future: F,
    cancellation: &aiperf_core::clock::cancellation::RunCancellation,
) -> anyhow::Result<T>
where
    F: Future<Output = anyhow::Result<T>>,
{
    use anyhow::Context;
    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .context("register the direct eval SIGTERM handler")?;
    let mut interrupt = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())
        .context("register the direct eval SIGINT handler")?;
    let mut hangup = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup())
        .context("register the direct eval SIGHUP handler")?;
    let _owner = own_shutdown();
    tokio::pin!(future);
    tokio::select! {
        biased;
        _ = terminate.recv() => record_shutdown(libc::SIGTERM),
        _ = interrupt.recv() => record_shutdown(libc::SIGINT),
        _ = hangup.recv() => record_shutdown(libc::SIGHUP),
        outcome = &mut future => return outcome,
    }
    cancellation.cancel();
    future.await
}

/// Without POSIX signals an embedding caller may still request cancellation.
#[cfg(not(unix))]
pub(super) async fn drain_on_shutdown<F, T>(
    future: F,
    _cancellation: &aiperf_core::clock::cancellation::RunCancellation,
) -> anyhow::Result<T>
where
    F: Future<Output = anyhow::Result<T>>,
{
    future.await
}

/// Signal ownership for the image-preparation pool. The pool owner blocks in
/// `std::thread::scope` joining worker threads, so a `cancel_on_shutdown`
/// select on the same executor could not observe a signal until preparation
/// finished. Instead a dedicated thread owns the SIGINT/SIGTERM/SIGHUP
/// streams: the first signal fires the shared `RunCancellation` the pool owner, workers
/// and bounded Docker pumps poll; a repeated signal is held by the registered
/// handlers while admitted workers drain and sweep their run-labelled
/// containers; SIGKILL remains the force path.
///
/// The returned source is `Some` when the watcher thread was spawned. Signal
/// streams register inside the watcher; if that registration fails the watcher
/// exits without firing and the command keeps the default termination
/// disposition — a missing shutdown path is never silently claimed.
#[cfg(unix)]
pub(super) fn cancel_flag_on_shutdown() -> Option<aiperf_core::clock::cancellation::RunCancellation>
{
    let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
    let worker = cancellation.clone();
    let spawned = std::thread::Builder::new()
        .name("aiperf-eval-shutdown".to_owned())
        .spawn(move || {
            let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            else {
                return;
            };
            runtime.block_on(watch_shutdown_signals(worker));
        });
    spawned.ok().map(|_| cancellation)
}

/// First SIGINT/SIGTERM/SIGHUP fires `cancellation`; the task then ends.
#[cfg(unix)]
async fn watch_shutdown_signals(cancellation: aiperf_core::clock::cancellation::RunCancellation) {
    let streams = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .and_then(|terminate| {
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt()).and_then(
                |interrupt| {
                    tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup())
                        .map(|hangup| (terminate, interrupt, hangup))
                },
            )
        });
    let Ok((mut terminate, mut interrupt, mut hangup)) = streams else {
        return;
    };
    let signal = tokio::select! {
        _ = terminate.recv() => libc::SIGTERM,
        _ = interrupt.recv() => libc::SIGINT,
        _ = hangup.recv() => libc::SIGHUP,
    };
    // While the pool still owns signals, it owns this one's cancellation,
    // also after its guard drops. A watcher left over after preparation
    // finished must not claim later signals for an owner that is gone.
    if OWNERS.load(Ordering::Acquire) > 0 {
        record_shutdown(signal);
    }
    cancellation.cancel();
}

/// Non-unix platforms have no POSIX signal streams to own; no cancellation
/// source is installed and the pool runs to completion.
#[cfg(not(unix))]
pub(super) fn cancel_flag_on_shutdown() -> Option<aiperf_core::clock::cancellation::RunCancellation>
{
    None
}

#[cfg(all(test, unix))]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    #[tokio::test(flavor = "current_thread")]
    async fn completes_the_future_without_a_signal() {
        let value = super::cancel_on_shutdown(async { Ok::<_, anyhow::Error>(41) })
            .await
            .unwrap();
        assert_eq!(value, 41);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn sighup_fires_the_pool_cancellation_source() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::sighup_fires_the_pool_cancellation_source"
            ),
            &[],
        ) {
            return;
        }
        let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
        let watching = cancellation.clone();
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let handle = tokio::task::spawn_local(super::watch_shutdown_signals(watching));
                // Let the spawned task register the signal streams before the
                // signal can arrive; registration happens on its first poll.
                tokio::task::yield_now().await;
                tokio::task::yield_now().await;
                nix::sys::signal::kill(
                    nix::unistd::Pid::from_raw(std::process::id() as i32),
                    nix::sys::signal::Signal::SIGHUP,
                )
                .expect("self SIGHUP");
                handle.await.expect("watch task");
            })
            .await;
        assert!(cancellation.is_cancelled());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn sigterm_fires_the_pool_cancellation_source() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::sigterm_fires_the_pool_cancellation_source"
            ),
            &[],
        ) {
            return;
        }
        let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
        let watching = cancellation.clone();
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let handle = tokio::task::spawn_local(super::watch_shutdown_signals(watching));
                // Let the spawned task register the signal streams before the
                // signal can arrive; registration happens on its first poll.
                tokio::task::yield_now().await;
                tokio::task::yield_now().await;
                nix::sys::signal::kill(
                    nix::unistd::Pid::from_raw(std::process::id() as i32),
                    nix::sys::signal::Signal::SIGTERM,
                )
                .expect("self SIGTERM");
                handle.await.expect("watch task");
            })
            .await;
        assert!(cancellation.is_cancelled());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn sigterm_cancels_a_pending_future_and_runs_its_drop() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::sigterm_cancels_a_pending_future_and_runs_its_drop"
            ),
            &[],
        ) {
            return;
        }
        let dropped = Arc::new(AtomicBool::new(false));
        struct Guard(Arc<AtomicBool>);
        impl Drop for Guard {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }
        let pending = {
            let dropped = Arc::clone(&dropped);
            async move {
                let _guard = Guard(dropped);
                std::future::pending::<Result<(), anyhow::Error>>().await
            }
        };
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let handle = tokio::task::spawn_local(super::cancel_on_shutdown(pending));
                // Let the spawned task register the signal streams before the
                // signal can arrive; registration happens on its first poll.
                tokio::task::yield_now().await;
                tokio::task::yield_now().await;
                nix::sys::signal::kill(
                    nix::unistd::Pid::from_raw(std::process::id() as i32),
                    nix::sys::signal::Signal::SIGTERM,
                )
                .expect("self SIGTERM");
                let error = handle.await.expect("cancellation task").unwrap_err();
                assert_eq!(error.to_string(), "cancelled by operator shutdown signal");
            })
            .await;
        assert!(dropped.load(Ordering::Relaxed));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn sighup_cancels_a_pending_future() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(module_path!(), "::sighup_cancels_a_pending_future"),
            &[],
        ) {
            return;
        }
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let handle =
                    tokio::task::spawn_local(super::cancel_on_shutdown(std::future::pending::<
                        Result<(), anyhow::Error>,
                    >()));
                // Let the spawned task register its streams first.
                tokio::task::yield_now().await;
                tokio::task::yield_now().await;
                nix::sys::signal::kill(nix::unistd::Pid::this(), nix::sys::signal::Signal::SIGHUP)
                    .expect("self SIGHUP");
                let error = handle.await.expect("cancellation task").unwrap_err();
                assert_eq!(error.to_string(), "cancelled by operator shutdown signal");
            })
            .await;
    }
}

#[cfg(all(test, unix))]
#[expect(
    clippy::unwrap_used,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod signal_identity_tests {
    async fn preserves(signal: nix::sys::signal::Signal, code: i32) {
        let mut check = Box::pin(super::cancel_on_shutdown(std::future::pending::<
            Result<(), anyhow::Error>,
        >()));
        // Polling registers the real signal streams before the process receives it.
        assert!(futures::poll!(check.as_mut()).is_pending());
        nix::sys::signal::kill(nix::unistd::Pid::this(), signal).unwrap();
        let error = check.await.unwrap_err();
        let shutdown = error.downcast_ref::<super::OperatorShutdown>().unwrap();
        assert_eq!(shutdown.signal(), signal as i32);
        assert_eq!(shutdown.exit_code(), code);
        assert_eq!(
            super::super::run::eval_run_interrupted(error, std::path::Path::new("jobs/run"))
                .unwrap(),
            code
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn sigint_preserves_130() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(module_path!(), "::sigint_preserves_130"),
            &[],
        ) {
            return;
        }
        preserves(nix::sys::signal::Signal::SIGINT, 130).await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn sigterm_preserves_143() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(module_path!(), "::sigterm_preserves_143"),
            &[],
        ) {
            return;
        }
        preserves(nix::sys::signal::Signal::SIGTERM, 143).await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn sighup_preserves_129() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(module_path!(), "::sighup_preserves_129"),
            &[],
        ) {
            return;
        }
        preserves(nix::sys::signal::Signal::SIGHUP, 129).await;
    }
}
