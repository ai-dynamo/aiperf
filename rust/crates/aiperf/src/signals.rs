// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Graceful SIGINT/SIGTERM forwarding to the active `aiperf` child.
//!
//! Public-profile children have their own process group. The parent forwards
//! SIGINT/SIGTERM once per user action: the first cancels, the second skips the
//! drain while retaining partial-report finalization. After reap, an already
//! interrupted trial absorbs one repeat while the parent commits its artifacts;
//! any later signal restores the terminal and exits 130/143. The absorbed repeat
//! also stops a sweep through its between-runs recorder. An already-recorded
//! sweep stop keeps the existing next-signal immediate exit, even before marker
//! publication. A first signal after an uninterrupted trial follows the idle
//! policy: exit immediately (possibly before ownership publication), or stop a
//! sweep so it can leave its results.

#[cfg(unix)]
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex, MutexGuard};

use aiperf_core::clock::cancellation::RunCancellation;
#[cfg(unix)]
use std::os::fd::AsRawFd;
#[cfg(unix)]
use std::os::unix::net::UnixStream;

/// Sentinel while the parent has armed forwarding but has not published a child PID.
#[cfg(unix)]
const SPAWNING_PID: i32 = -1;

/// How long [`ChildPid::reap`] waits between non-blocking observations.
///
/// The fence is released for this interval, so a forwarded signal still reaches
/// the live child instead of waiting behind the reap.
const REAP_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(10);

/// One typed wake for the native cancel writer.
///
/// Both the shutdown signal and the parent's own shutdown travel over one
/// channel so the writer can block without a poll interval: a status flag alone
/// would only be observed when a timed wait expired, which delayed every join
/// by a change-dependent 0-50 ms. A queued [`Self::Interrupt`] is delivered
/// before a later [`Self::Stop`] because the channel is FIFO, preserving the
/// rule that a signal received before shutdown is still forwarded.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CancelWriterSignal {
    /// The first shutdown interrupt must be forwarded as a graceful cancel.
    Interrupt,
    /// The parent has the terminal; stop without writing a cancel frame.
    Stop,
}

/// Shared child PID (or spawning/idle sentinel), finalization flag, and signal fencing.
#[derive(Default)]
struct ChildSlot {
    pid: AtomicI32,
    cancellation_exit: AtomicI32,
    finalizing: AtomicBool,
    generation: AtomicU64,
    operation: Mutex<()>,
    /// Fenced non-blocking observations that found the child still running.
    ///
    /// Test-only: a test uses it to prove the reap released the
    /// operation fence between observations instead of holding it across the
    /// wait.
    #[cfg(all(test, unix))]
    reap_observations: AtomicU64,
}

/// Generation-fenced current-child slot shared with the signal waiter.
#[derive(Clone, Default)]
pub struct ChildPid(Arc<ChildSlot>);

/// Keeps parent-owned report finalization inside the active trial's signal policy.
#[must_use = "hold the guard until parent artifact finalization finishes"]
pub struct ProfileFinalizationGuard(ChildPid);

impl Drop for ProfileFinalizationGuard {
    fn drop(&mut self) {
        // Profile trials do not overlap: this guard drops before the next
        // trial arms the process-lifetime slot, so it never clears a later trial's flag.
        self.0.0.finalizing.store(false, Ordering::SeqCst);
    }
}

impl ChildPid {
    /// Arm the actual generation-fenced slot for a native signal probe.
    #[cfg(all(unix, feature = "test-util"))]
    #[doc(hidden)]
    pub fn probe_arm(&self) -> u64 {
        self.arm()
    }

    /// Observe whether the actual child slot has been cleared.
    #[cfg(all(unix, feature = "test-util"))]
    #[doc(hidden)]
    pub fn probe_is_clear(&self) -> bool {
        self.get() == 0
    }

    /// Exercise selected-target handling after the fixture's first interrupt.
    #[cfg(all(unix, feature = "test-util"))]
    #[doc(hidden)]
    pub fn probe_profile_signal_target_action(
        &self,
        pid: i32,
        generation: u64,
        action: impl FnOnce(),
    ) -> bool {
        let mut state = ProfileCancellationState {
            first_interrupt: None,
            on_force: None,
            active_generation: generation,
            saw_shutdown_signal: true,
            post_reap_absorbed: false,
            between_runs: None,
        };
        act_on_profile_signal_target(&mut state, self, pid, generation, action)
    }

    /// Retain graceful signal handling after reap, until parent artifacts commit.
    ///
    /// The PID must still be cleared on reap to avoid signalling a reused PID.
    #[must_use = "dropping the guard immediately restores idle signal handling"]
    pub fn protect_finalization(&self) -> ProfileFinalizationGuard {
        self.0.finalizing.store(true, Ordering::SeqCst);
        ProfileFinalizationGuard(self.clone())
    }

    /// Create an armed child slot before spawning the delegated process.
    #[cfg(unix)]
    fn spawning() -> Self {
        let child = Self::default();
        child.arm();
        child
    }

    /// First public shutdown signal for this trial, independent of typed-control races.
    pub fn cancellation_exit_code(&self) -> Option<i32> {
        match self.0.cancellation_exit.load(Ordering::SeqCst) {
            0 => None,
            code => Some(code),
        }
    }

    /// Retain the first received shutdown signal; later signals do not replace it.
    #[cfg(unix)]
    pub(crate) fn record_cancellation_exit(&self, code: i32) {
        let _ =
            self.0
                .cancellation_exit
                .compare_exchange(0, code, Ordering::SeqCst, Ordering::SeqCst);
    }

    /// Publish the running child's PID.
    pub fn set(&self, pid: u32) {
        self.with_operation(|| self.0.pid.store(pid as i32, Ordering::SeqCst));
    }

    /// Clear the child PID and invalidate signal snapshots for this slot.
    pub fn clear(&self) {
        self.with_operation(|| self.clear_locked());
    }

    pub(crate) fn clear_locked(&self) {
        self.0.pid.store(0, Ordering::SeqCst);
        self.0.generation.fetch_add(1, Ordering::SeqCst);
    }

    /// Serialize signal selection against a successful nonblocking reap.
    ///
    /// The caller must not sleep, wait for a child, or otherwise block while
    /// holding this gate. It exists solely to make identity validation and the
    /// resulting signal indivisible from `waitpid`-equivalent slot clearing.
    pub(crate) fn with_operation<T>(&self, operation: impl FnOnce() -> T) -> T {
        let _guard = self
            .0
            .operation
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        operation()
    }

    /// Reap `child`, invalidating the signal target in the same fenced step
    /// that observes its exit.
    ///
    /// The fence is held only around each non-blocking `try_wait`, never across
    /// the wait itself, so a shutdown signal can still reach the child while
    /// this reap is in progress. A blocking `wait()` followed by a later
    /// `clear()` would instead leave the released PID `set` for an
    /// instruction-scale window: a forwarder can revalidate the slot there and
    /// signal a PID the OS may already have reused. The fence release between
    /// observations is also what keeps an escalation signal deliverable.
    pub(crate) fn reap(
        &self,
        child: &mut std::process::Child,
    ) -> std::io::Result<std::process::ExitStatus> {
        loop {
            match self.try_reap(child)? {
                Some(status) => return Ok(status),
                None => std::thread::sleep(REAP_POLL_INTERVAL),
            }
        }
    }

    /// Observe one non-blocking reap and invalidate the slot atomically.
    pub(crate) fn try_reap(
        &self,
        child: &mut std::process::Child,
    ) -> std::io::Result<Option<std::process::ExitStatus>> {
        self.with_operation(|| self.reap_locked(child))
    }

    /// The fenced step behind [`Self::try_reap`].
    ///
    /// The caller owns the operation fence: the exit observation and the slot
    /// clear must be one step, so no signal-target revalidation can run between
    /// them. Use [`Self::try_reap`] when the caller does not already hold the
    /// fence; the fence is not reentrant, so never nest `with_operation`.
    pub(crate) fn reap_locked(
        &self,
        child: &mut std::process::Child,
    ) -> std::io::Result<Option<std::process::ExitStatus>> {
        let status = child.try_wait()?;
        if let Some(status) = status {
            self.clear_locked();
            return Ok(Some(status));
        }
        #[cfg(all(test, unix))]
        self.0.reap_observations.fetch_add(1, Ordering::SeqCst);
        Ok(None)
    }

    /// Test-only view of the fenced observation count.
    #[cfg(all(test, unix))]
    fn reap_observation_count(&self) -> u64 {
        self.0.reap_observations.load(Ordering::SeqCst)
    }

    /// Arm a previously idle profile signal slot before the child is spawned.
    #[cfg(unix)]
    fn arm(&self) -> u64 {
        self.with_operation(|| {
            let generation = self.0.generation.fetch_add(1, Ordering::SeqCst) + 1;
            self.0.cancellation_exit.store(0, Ordering::SeqCst);
            self.0.pid.store(SPAWNING_PID, Ordering::SeqCst);
            generation
        })
    }

    #[cfg(unix)]
    fn get(&self) -> i32 {
        self.0.pid.load(Ordering::SeqCst)
    }

    #[cfg(unix)]
    fn snapshot(&self) -> (i32, u64) {
        loop {
            let generation = self.0.generation.load(Ordering::SeqCst);
            let pid = self.get();
            if self.0.generation.load(Ordering::SeqCst) == generation {
                return (pid, generation);
            }
        }
    }

    #[cfg(all(test, unix))]
    fn matches(&self, pid: i32, generation: u64) -> bool {
        self.with_operation(|| self.matches_locked(pid, generation))
    }

    #[cfg(unix)]
    fn matches_locked(&self, pid: i32, generation: u64) -> bool {
        self.get() == pid && self.0.generation.load(Ordering::SeqCst) == generation
    }

    #[cfg(all(test, unix))]
    pub(crate) fn is_clear(&self) -> bool {
        self.get() == 0
    }
}

/// Block shutdown signals before starting threads that must not receive them.
///
/// The profile front door calls this before registering diagnostics, whose
/// dedicated SIGUSR1 waiter would otherwise remain eligible for SIGINT.
#[cfg(unix)]
pub fn block_shutdown_signals() {
    let _ = shutdown_signals().thread_block();
}

/// Undo [`block_shutdown_signals`] once the SIGUSR1 waiter is registered.
///
/// A path that does not delegate to a Python child never calls
/// [`install`] (the only consumer that reads these signals back out via
/// `SigSet::wait`), so leaving them blocked past this point is a pure
/// regression: they simply pend in the kernel forever, invisible to both
/// this process's own `tokio::signal` handling (used by
/// `execute_mode::dispatch`'s in-process `worker-group` call
/// for graceful cancellation) and to `install`'s forwarder thread (never
/// spawned). `main.rs` calls this right after registering diagnostics, for
/// every non-execute-mode invocation; `exec_python_module_with_lifecycle`
/// (`delegate.rs`) re-blocks and installs the forwarder itself immediately
/// before it actually needs to, so unblocking here does not race it.
#[cfg(unix)]
pub fn unblock_shutdown_signals() {
    let _ = shutdown_signals().thread_unblock();
}

/// The signals a profile front door forwards to its execution child.
#[cfg(unix)]
fn shutdown_signals() -> nix::sys::signal::SigSet {
    use nix::sys::signal::{SigSet, Signal};

    let mut set = SigSet::empty();
    set.add(Signal::SIGINT);
    set.add(Signal::SIGTERM);
    set
}

/// The process exit code a shutdown signal reports: `143` for `SIGTERM` and
/// `130` for `SIGINT`, matching the documented cancellation contract
/// (`docs/rust/reference/cli-exit-codes.md`) and the oracle's signal death
/// (`rc -15` → a shell reports `143`).
///
/// Every owner that exits the process on its own behalf uses this one mapping.
/// The delegation forwarder uses it too: it forwards the received signal to its
/// child, records this identity as the first public shutdown code, and surfaces
/// that recorded code rather than translating SIGTERM to SIGINT.
#[cfg(unix)]
fn shutdown_exit_code(signal: nix::sys::signal::Signal) -> i32 {
    if signal == nix::sys::signal::Signal::SIGTERM {
        143
    } else {
        130
    }
}

/// Owns process-directed shutdown signals for a direct protocol-v2 run.
///
/// The owner exists for the entire direct run, including request ingress,
/// preparation, controller promotion, and phase driving. Its wait thread is
/// the sole consumer of blocked SIGINT/SIGTERM and wakes a synchronous stdin
/// poller when cancellation arrives.
#[cfg(unix)]
pub struct DirectCancellation {
    source: RunCancellation,
    #[cfg(feature = "distributed")]
    signal_source: RunCancellation,
    terminalization: Arc<Mutex<()>>,
    exit_code: Arc<AtomicI32>,
    wake_reader: UnixStream,
}

#[cfg(unix)]
impl DirectCancellation {
    /// Own the production cancellation callback for a native thread probe.
    #[cfg(feature = "test-util")]
    #[doc(hidden)]
    pub fn probe_cancellation_callback(&self) -> impl FnOnce() + Send + 'static + use<> {
        let source = self.source();
        let terminalization = Arc::clone(&self.terminalization);
        move || request_direct_cancellation(source, terminalization)
    }

    /// Return the runtime-only source propagated through direct execution.
    pub fn source(&self) -> RunCancellation {
        self.source.clone()
    }

    /// Signal-only shutdown for worker network transfers; typed cancellation
    /// still allows partial-result artifact shipping to finish.
    #[cfg(feature = "distributed")]
    pub fn signal_source(&self) -> RunCancellation {
        self.signal_source.clone()
    }

    /// Cancellation exit status; typed controls and frontend loss use SIGINT policy.
    pub fn exit_code(&self) -> i32 {
        self.received_signal_exit_code().unwrap_or(130)
    }

    /// The actual process-directed signal, distinct from typed/controller cancellation.
    pub fn received_signal_exit_code(&self) -> Option<i32> {
        match self.exit_code.load(Ordering::SeqCst) {
            0 => None,
            code => Some(code),
        }
    }

    /// Return the readable descriptor which becomes ready on cancellation.
    pub fn wake_fd(&self) -> std::os::fd::RawFd {
        self.wake_reader.as_raw_fd()
    }

    /// Return whether a shutdown signal has requested cancellation.
    pub fn is_cancelled(&self) -> bool {
        self.source.is_cancelled()
    }

    /// Serialize a terminal envelope against shutdown-signal cancellation.
    ///
    /// The signal owner takes this gate before changing the cancellation source.
    /// A terminal writer therefore observes either the pre-signal state and
    /// commits its envelope, or the post-signal state and emits cancellation.
    pub fn terminalization_guard(&self) -> MutexGuard<'_, ()> {
        self.terminalization
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Request cancellation after any in-progress terminal envelope commits.
///
/// This is separate from waking stdin because cancellation must not become
/// observable until terminalization has selected its envelope.
#[cfg(unix)]
fn request_direct_cancellation(source: RunCancellation, terminalization: Arc<Mutex<()>>) {
    let _terminalization = terminalization
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    source.cancel();
}

/// Record the first shutdown request or latch skip-drain escalation on a second.
#[cfg(unix)]
fn handle_direct_shutdown_signal(
    saw_shutdown_signal: &mut bool,
    source: RunCancellation,
    terminalization: Arc<Mutex<()>>,
    wake_writer: &mut UnixStream,
) -> bool {
    use std::io::Write as _;

    if *saw_shutdown_signal {
        let _guard = terminalization
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        source.force();
        return true;
    }
    *saw_shutdown_signal = true;
    request_direct_cancellation(source, terminalization);
    let _ = wake_writer.write_all(&[1]);
    false
}

/// Install the direct-run signal owner after SIGINT/SIGTERM are blocked.
#[cfg(unix)]
pub fn install_direct_cancellation() -> anyhow::Result<DirectCancellation> {
    use anyhow::Context as _;
    let source = RunCancellation::new();
    #[cfg(feature = "distributed")]
    let signal_source = RunCancellation::new();
    #[cfg(feature = "distributed")]
    let signal_source_for_thread = signal_source.clone();
    let terminalization = Arc::new(Mutex::new(()));
    let (wake_reader, mut wake_writer) = UnixStream::pair()?;
    let set = shutdown_signals();
    set.thread_block()?;
    let source_for_thread = source.clone();
    let terminalization_for_thread = Arc::clone(&terminalization);
    let exit_code = Arc::new(AtomicI32::new(0));
    let exit_code_for_thread = Arc::clone(&exit_code);
    std::thread::Builder::new()
        .name("aiperf-direct-signals".to_owned())
        .spawn(move || {
            let mut saw_shutdown_signal = false;
            while let Ok(signal) = set.wait() {
                if !saw_shutdown_signal {
                    exit_code_for_thread.store(shutdown_exit_code(signal), Ordering::SeqCst);
                    #[cfg(feature = "distributed")]
                    signal_source_for_thread.cancel();
                }
                let _ = handle_direct_shutdown_signal(
                    &mut saw_shutdown_signal,
                    source_for_thread.clone(),
                    Arc::clone(&terminalization_for_thread),
                    &mut wake_writer,
                );
            }
        })
        .context("start direct cancellation signal thread")?;
    Ok(DirectCancellation {
        source,
        #[cfg(feature = "distributed")]
        signal_source,
        terminalization,
        exit_code,
        wake_reader,
    })
}

/// Mutable state for the process-lifetime public-profile signal owner.
#[cfg(unix)]
#[derive(Default)]
struct ProfileCancellationState {
    first_interrupt: Option<Sender<CancelWriterSignal>>,
    on_force: Option<Arc<dyn Fn() + Send + Sync>>,
    active_generation: u64,
    saw_shutdown_signal: bool,
    post_reap_absorbed: bool,
    /// Armed while a sweep runs: an idle signal records its exit code here
    /// instead of exiting, unless one already did (then it exits).
    between_runs: Option<BetweenRuns>,
}

/// Owns the one public-profile signal waiter shared by every trial.
#[cfg(unix)]
struct ProfileCancellationOwner {
    child: ChildPid,
    state: Arc<Mutex<ProfileCancellationState>>,
}

/// Record a public-profile shutdown request and report whether it is an escalation.
#[cfg(unix)]
fn handle_profile_shutdown_signal(state: &mut ProfileCancellationState) -> bool {
    if state.saw_shutdown_signal {
        return true;
    }
    state.saw_shutdown_signal = true;
    if let Some(first_interrupt) = &state.first_interrupt {
        let _ = first_interrupt.send(CancelWriterSignal::Interrupt);
    }
    false
}

/// Return whether a signal snapshot still belongs to the active profile trial.
#[cfg(unix)]
fn profile_signal_targets_active_trial(
    state: &ProfileCancellationState,
    child: &ChildPid,
    pid: i32,
    generation: u64,
) -> bool {
    state.active_generation == generation && child.matches_locked(pid, generation)
}

/// Run the signal action only while its target identity remains protected from reap.
#[cfg(unix)]
fn act_on_profile_signal_target(
    state: &mut ProfileCancellationState,
    child: &ChildPid,
    pid: i32,
    generation: u64,
    action: impl FnOnce(),
) -> bool {
    child.with_operation(|| {
        if !profile_signal_targets_active_trial(state, child, pid, generation) {
            return false;
        }
        // Forward before notifying the typed-control writer. The signal's
        // identity must not be lost to a faster idempotent typed cancellation.
        action();
        if handle_profile_shutdown_signal(state)
            && let Some(on_force) = &state.on_force
        {
            on_force();
        }
        true
    })
}

/// Policy for a signal that needs a fresh look at the child slot.
#[cfg(unix)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProfileIdleSignalDecision {
    Forward,
    Absorb,
    RecordBetweenRuns,
    Exit,
}

/// Select policy without mutating signal state or touching process authority.
/// `between_runs` is absent for a single run, or says whether a sweep already
/// recorded an idle signal. A spawning sentinel is an armed, non-idle slot.
#[cfg(unix)]
fn profile_idle_signal_decision(
    pid: i32,
    finalizing: bool,
    saw_shutdown_signal: bool,
    between_runs: Option<bool>,
    post_reap_absorbed: bool,
) -> ProfileIdleSignalDecision {
    use ProfileIdleSignalDecision::{Absorb, Exit, Forward, RecordBetweenRuns};

    if pid != 0 {
        return Forward;
    }
    if post_reap_absorbed || between_runs == Some(true) {
        return Exit;
    }
    if between_runs == Some(false) {
        return RecordBetweenRuns;
    }
    if finalizing && saw_shutdown_signal {
        return Absorb;
    }
    Exit
}

/// Apply only the idle decision's bookkeeping; never signal a child or force UI.
#[cfg(unix)]
fn handle_profile_idle_signal(
    state: &mut ProfileCancellationState,
    child: &ChildPid,
    code: i32,
) -> ProfileIdleSignalDecision {
    let finalizing = child.0.finalizing.load(Ordering::SeqCst);
    let decision = profile_idle_signal_decision(
        child.get(),
        finalizing,
        state.saw_shutdown_signal,
        state
            .between_runs
            .as_ref()
            .map(|runs| runs.exit_code().is_some()),
        state.post_reap_absorbed,
    );
    match decision {
        ProfileIdleSignalDecision::Absorb => state.post_reap_absorbed = true,
        ProfileIdleSignalDecision::RecordBetweenRuns => {
            if !state
                .between_runs
                .as_ref()
                .is_some_and(|runs| runs.record(code))
            {
                return ProfileIdleSignalDecision::Exit;
            }
            if finalizing && state.saw_shutdown_signal {
                state.post_reap_absorbed = true;
            }
        }
        ProfileIdleSignalDecision::Forward | ProfileIdleSignalDecision::Exit => {}
    }
    decision
}

/// Return the permanent waiter that is the sole consumer of public-profile signals.
#[cfg(unix)]
fn profile_cancellation_owner() -> &'static ProfileCancellationOwner {
    use nix::sys::signal::kill;
    use nix::unistd::Pid;

    static OWNER: OnceLock<ProfileCancellationOwner> = OnceLock::new();
    OWNER.get_or_init(|| {
        let child = ChildPid::default();
        let state = Arc::new(Mutex::new(ProfileCancellationState::default()));
        let set = shutdown_signals();
        if set.thread_block().is_ok() {
            let child_for_thread = child.clone();
            let state_for_thread = Arc::clone(&state);
            std::thread::spawn(move || {
                loop {
                    let Ok(signal) = set.wait() else { continue };
                    let code = shutdown_exit_code(signal);
                    let mut is_forwarded = false;
                    // A second look covers a child armed or reaped between
                    // the slot read and the forward.
                    for _ in 0..2 {
                        let mut slot = child_for_thread.snapshot();
                        while slot.0 == SPAWNING_PID {
                            std::thread::yield_now();
                            slot = child_for_thread.snapshot();
                        }
                        let (pid, generation) = slot;
                        if pid <= 0 {
                            break;
                        }
                        let mut state = state_for_thread
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        is_forwarded = act_on_profile_signal_target(
                            &mut state,
                            &child_for_thread,
                            pid,
                            generation,
                            || {
                                child_for_thread.record_cancellation_exit(code);
                                let _ = kill(Pid::from_raw(pid), signal);
                            },
                        );
                        if is_forwarded {
                            break;
                        }
                    }
                    // No child to forward to — idle, or reaped between the
                    // slot read and the lock — so the signal is not lost.
                    if !is_forwarded {
                        let mut state = state_for_thread
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        loop {
                            match handle_profile_idle_signal(&mut state, &child_for_thread, code) {
                                ProfileIdleSignalDecision::Forward => {
                                    // Arming is excluded by this lock, so only a
                                    // reap can invalidate the target; retry the
                                    // policy if the fenced forward loses that race.
                                    let (armed, generation) = child_for_thread.snapshot();
                                    if armed > 0 {
                                        if act_on_profile_signal_target(
                                            &mut state,
                                            &child_for_thread,
                                            armed,
                                            generation,
                                            || {
                                                child_for_thread.record_cancellation_exit(code);
                                                let _ = kill(Pid::from_raw(armed), signal);
                                            },
                                        ) {
                                            break;
                                        }
                                    } else if armed == SPAWNING_PID {
                                        // No PID yet: queue typed cancellation.
                                        child_for_thread.record_cancellation_exit(code);
                                        if handle_profile_shutdown_signal(&mut state)
                                            && let Some(on_force) = &state.on_force
                                        {
                                            on_force();
                                        }
                                        break;
                                    }
                                }
                                ProfileIdleSignalDecision::Absorb
                                | ProfileIdleSignalDecision::RecordBetweenRuns => break,
                                ProfileIdleSignalDecision::Exit => {
                                    drop(state);
                                    // `exit` skips destructors: restore first.
                                    crate::tui::terminal::restore_if_active();
                                    std::process::exit(code);
                                }
                            }
                        }
                    }
                }
            });
        }
        ProfileCancellationOwner { child, state }
    })
}

/// A shutdown signal that arrived between a sweep's runs, recorded instead of
/// exiting so the sweep stops and still leaves its summary and aggregate.
#[derive(Clone, Debug, Default)]
pub struct BetweenRuns(Arc<AtomicI32>);

impl BetweenRuns {
    /// Record `code` unless a signal already did; whether it was recorded.
    // Called only by the unix signal owner; the non-unix stub never records.
    #[cfg_attr(not(unix), allow(dead_code))]
    fn record(&self, code: i32) -> bool {
        self.0
            .compare_exchange(0, code, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
    }

    /// The exit code (130 or 143) of a signal received between runs.
    #[must_use]
    pub fn exit_code(&self) -> Option<i32> {
        Some(self.0.load(Ordering::SeqCst)).filter(|code| *code != 0)
    }

    /// Sleep `duration` (a cooldown), returning early if a signal arrives.
    pub fn sleep(&self, duration: std::time::Duration) {
        let deadline = std::time::Instant::now() + duration;
        while self.exit_code().is_none() {
            let Some(left) = deadline.checked_duration_since(std::time::Instant::now()) else {
                return;
            };
            std::thread::sleep(left.min(std::time::Duration::from_millis(50)));
        }
    }
}

/// Holds [`BetweenRuns`] armed for a sweep; disarms on drop. An unarmed
/// guard (a single run) never records anything.
pub struct BetweenRunsGuard {
    runs: BetweenRuns,
    // Read only by the unix Drop disarm; the non-unix stub still constructs it.
    #[cfg_attr(not(unix), allow(dead_code))]
    is_armed: bool,
}

impl BetweenRunsGuard {
    /// The signals recorded while armed.
    #[must_use]
    pub fn recorded(&self) -> &BetweenRuns {
        &self.runs
    }
}

#[cfg(unix)]
impl Drop for BetweenRunsGuard {
    fn drop(&mut self) {
        if !self.is_armed {
            return;
        }
        profile_cancellation_owner()
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .between_runs = None;
    }
}

/// Arm between-runs signal recording for the duration of a sweep, when
/// `has_runs_between` (more than one run; a single run keeps the immediate
/// exit while idle).
#[cfg(unix)]
#[must_use]
pub fn arm_between_runs(has_runs_between: bool) -> BetweenRunsGuard {
    let runs = BetweenRuns::default();
    if has_runs_between {
        profile_cancellation_owner()
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .between_runs = Some(runs.clone());
    }
    BetweenRunsGuard {
        runs,
        is_armed: has_runs_between,
    }
}

/// Start the profile signal owner now (it otherwise starts with the first
/// run), so a signal during set-up that precedes any run is received and
/// exits rather than staying pending on blocked threads.
#[cfg(unix)]
pub fn start_profile_signal_owner() {
    let _ = profile_cancellation_owner();
}

/// Install the Unix signal-forwarding thread.
///
/// This blocks the shutdown set on the caller's thread and spawns the
/// `sigwait` forwarder, so threads started **after** it inherit the mask. It
/// cannot retroactively protect a thread started **before** it: a role that
/// spawns threads ahead of `install` (the controller's API listener, the live
/// web server) must call [`block_shutdown_signals`] first, or one of those
/// threads takes a shutdown signal's default action and the process dies
/// without forwarding. `install` only confirms the mask for what follows.
#[cfg(unix)]
pub fn install() -> ChildPid {
    let child = ChildPid::spawning();
    let set = shutdown_signals();
    // Spawned threads inherit this mask, leaving the forwarder as the only
    // handler for these signals.
    if set.thread_block().is_err() {
        return child;
    }
    let child_for_thread = child.clone();
    std::thread::spawn(move || forward_shutdown_signals(&child_for_thread, move || set.wait()));
    child
}

/// The forwarder loop: one `sigwait` outcome per iteration.
///
/// `wait` is the blocked [`shutdown_signals`] set's `wait` in production. It is
/// a parameter only so a unit test can feed the transient error the real kernel
/// path cannot produce and observe that the loop retries instead of forwarding a
/// signal that was never received. It never returns: an armed child is signalled
/// and the loop continues, while an unarmed one exits the process.
#[cfg(unix)]
fn forward_shutdown_signals(
    child_for_thread: &ChildPid,
    mut wait: impl FnMut() -> Result<nix::sys::signal::Signal, nix::errno::Errno>,
) {
    use nix::sys::signal::{Signal, kill};
    use nix::unistd::Pid;

    // Generation-fenced escalation memory: a cleared slot can be re-armed for a
    // different child that the OS gives the same PID, so a second signal must
    // escalate only while the recorded target still identifies this child.
    let mut signalled: Option<(i32, u64)> = None;
    loop {
        // A transient wait error must not fall through to the forwarding
        // arm below, which would deliver a signal that was never received.
        let Ok(signal) = wait() else { continue };
        let exit_code = shutdown_exit_code(signal);
        child_for_thread.record_cancellation_exit(exit_code);
        let mut target = child_for_thread.snapshot();
        // `install` deliberately arms forwarding before the fork so the
        // child inherits the blocked mask. A signal in the few instructions
        // before `Command::spawn` returns must wait for its PID rather than
        // exit and turn the child's parent-death guard into a hard kill.
        while target.0 == SPAWNING_PID {
            std::thread::yield_now();
            target = child_for_thread.snapshot();
        }
        let (pid, generation) = target;
        if pid > 0 {
            child_for_thread.with_operation(|| {
                if !child_for_thread.matches_locked(pid, generation) {
                    return; // Reaped or re-armed while this signal selected its target.
                }
                if signalled == Some((pid, generation)) {
                    // Second signal to the same child — escalate.
                    let _ = kill(Pid::from_raw(pid), Signal::SIGKILL);
                } else {
                    signalled = Some((pid, generation));
                    let _ = kill(Pid::from_raw(pid), signal);
                }
            });
        } else if child_for_thread.0.finalizing.load(Ordering::SeqCst) {
            // Parent-owned retention/cleanup must run after reap. Record
            // cancellation, but never signal the reaped (possibly reused) PID.
            continue;
        } else {
            // No child to forward to, so this process reports the signal it
            // actually received rather than the forwarded child's code.
            // `exit` skips destructors: hand the terminal back first.
            crate::tui::terminal::restore_if_active();
            std::process::exit(exit_code);
        }
    }
}

/// Arm the process-lifetime profile signal owner for one execution child.
///
/// Every trial receives a new typed-cancellation channel, while the sole signal
/// waiter and its child PID slot persist for the public parent lifetime. The
/// returned sender is the parent's own shutdown handle: the cancel writer uses
/// it to wake immediately instead of polling a status flag.
#[cfg(unix)]
pub fn install_profile_cancellation(
    on_force: Arc<dyn Fn() + Send + Sync>,
) -> (
    ChildPid,
    Receiver<CancelWriterSignal>,
    Sender<CancelWriterSignal>,
) {
    let owner = profile_cancellation_owner();
    let (first_interrupt, first_interrupt_rx) = std::sync::mpsc::channel();
    {
        let mut state = owner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let generation = owner.child.arm();
        // A signal recorded between a sweep's runs, after the loop last
        // looked, cancels this run from its start rather than letting it
        // complete.
        let recorded = state.between_runs.as_ref().and_then(BetweenRuns::exit_code);
        if let Some(code) = recorded {
            let _ = first_interrupt.send(CancelWriterSignal::Interrupt);
            owner
                .child
                .0
                .cancellation_exit
                .store(code, Ordering::SeqCst);
        }
        state.first_interrupt = Some(first_interrupt.clone());
        state.on_force = Some(on_force);
        state.active_generation = generation;
        state.saw_shutdown_signal = recorded.is_some();
        state.post_reap_absorbed = false;
    }
    (owner.child.clone(), first_interrupt_rx, first_interrupt)
}

#[cfg(not(unix))]
pub struct DirectCancellation {
    source: RunCancellation,
    terminalization: Arc<Mutex<()>>,
}

#[cfg(not(unix))]
impl DirectCancellation {
    /// Return the runtime-only source propagated through direct execution.
    pub fn source(&self) -> RunCancellation {
        self.source.clone()
    }

    /// Cancellation exit status for a cooperative control request.
    pub fn exit_code(&self) -> i32 {
        130
    }

    /// Direct signal ownership is currently implemented only on Unix.
    pub fn is_cancelled(&self) -> bool {
        self.source.is_cancelled()
    }

    /// Serialize a terminal envelope against embedding cancellation.
    pub fn terminalization_guard(&self) -> MutexGuard<'_, ()> {
        self.terminalization
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Construct the cross-platform direct cancellation source.
///
/// Unix installs a synchronous `SigSet::wait` owner. Other platforms retain a
/// cooperative source for embedding callers but do not translate native
/// shutdown signals into it.
#[cfg(not(unix))]
pub fn install_direct_cancellation() -> anyhow::Result<DirectCancellation> {
    Ok(DirectCancellation {
        source: RunCancellation::new(),
        terminalization: Arc::new(Mutex::new(())),
    })
}

#[cfg(not(unix))]
pub fn block_shutdown_signals() {}

#[cfg(not(unix))]
pub fn unblock_shutdown_signals() {}

#[cfg(not(unix))]
pub fn install() -> ChildPid {
    ChildPid::default()
}

/// Without native signal ownership nothing is recorded between runs.
#[cfg(not(unix))]
#[must_use]
pub fn arm_between_runs(_has_runs_between: bool) -> BetweenRunsGuard {
    BetweenRunsGuard {
        runs: BetweenRuns::default(),
        is_armed: false,
    }
}

/// Nothing to start without native signal ownership.
#[cfg(not(unix))]
pub fn start_profile_signal_owner() {}

/// Return an inert signal channel on platforms without native profile signal
/// ownership. The parent's own stop notice still travels over it, so the cancel
/// writer wakes and joins on every path.
#[cfg(not(unix))]
pub fn install_profile_cancellation(
    _on_force: Arc<dyn Fn() + Send + Sync>,
) -> (
    ChildPid,
    Receiver<CancelWriterSignal>,
    Sender<CancelWriterSignal>,
) {
    let (sender, receiver) = std::sync::mpsc::channel();
    (ChildPid::default(), receiver, sender)
}

#[cfg(all(test, unix))]
#[expect(
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod tests {
    #[cfg(unix)]
    #[test]
    fn typed_cancellation_is_not_a_received_shutdown_signal() {
        let (wake_reader, _writer) = UnixStream::pair().unwrap();
        let cancellation = DirectCancellation {
            source: RunCancellation::new(),
            #[cfg(feature = "distributed")]
            signal_source: RunCancellation::new(),
            terminalization: Arc::new(Mutex::new(())),
            exit_code: Arc::new(AtomicI32::new(0)),
            wake_reader,
        };
        cancellation.source().cancel();
        assert!(cancellation.is_cancelled());
        assert_eq!(cancellation.exit_code(), 130);
        assert_eq!(cancellation.received_signal_exit_code(), None);
        #[cfg(feature = "distributed")]
        assert!(!cancellation.signal_source().is_cancelled());
        cancellation.exit_code.store(143, Ordering::SeqCst);
        assert_eq!(cancellation.received_signal_exit_code(), Some(143));
    }

    use super::*;
    use nix::sys::signal::{SigSet, Signal, kill};
    use nix::unistd::getpid;
    use std::os::unix::process::CommandExt as _;
    use wait_timeout::ChildExt as _;

    /// Marker for a test that must run in its own process: `install`'s
    /// forwarder exits the process, which would take the whole harness with it.
    const SIGNAL_CHILD_ENV: &str = "AIPERF_SIGNAL_FORWARDER_CHILD";

    #[test]
    fn shutdown_exit_code_follows_the_signal() {
        // The documented cancellation contract: 130 on SIGINT, 143 on SIGTERM.
        // Every owner that exits the process on its own behalf shares this
        // mapping, including the delegation forwarder, which forwards the
        // received signal and records this identity for the run.
        assert_eq!(shutdown_exit_code(Signal::SIGINT), 130);
        assert_eq!(shutdown_exit_code(Signal::SIGTERM), 143);
    }

    /// Whether this process is the isolated child for `test`.
    fn in_signal_child(test: &str) -> bool {
        let (_, name) = test.split_once("::").expect("qualified test name");
        std::env::var(SIGNAL_CHILD_ENV).as_deref() == Ok(name)
    }

    /// Run `test` in a fresh process whose threads all block SIGINT/SIGTERM.
    ///
    /// The child blocks both signals before `exec` so its harness thread and
    /// every thread it creates start blocked: only `install`'s `sigwait` can
    /// then consume a process-directed signal. Without that the harness thread
    /// would take the default action and the child would die by signal
    /// (`ExitStatus::code` is `None`) instead of exiting through the forwarder.
    ///
    /// The child only leaves through the forwarder, so the wait is hard-bounded:
    /// a regression that never exits must fail here rather than hang the suite.
    fn run_in_signal_child(test: &str) -> std::process::Output {
        let (_, name) = test.split_once("::").expect("qualified test name");
        let mut command =
            std::process::Command::new(std::env::current_exe().expect("test executable"));
        command
            .args([
                "--exact",
                name,
                "--nocapture",
                "--include-ignored",
                "--test-threads=1",
            ])
            .env(SIGNAL_CHILD_ENV, name)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        // SAFETY: `pre_exec` runs in the forked child before `exec`;
        // `pthread_sigmask` is async-signal-safe and touches no shared state.
        unsafe {
            command.pre_exec(|| {
                shutdown_signals()
                    .thread_block()
                    .map_err(std::io::Error::from)
            });
        }
        let mut child = command.spawn().expect("spawn isolated signal test");
        let mut stdout = child.stdout.take().expect("isolated child stdout");
        let mut stderr = child.stderr.take().expect("isolated child stderr");
        let stdout_reader = std::thread::spawn(move || {
            let mut bytes = Vec::new();
            std::io::Read::read_to_end(&mut stdout, &mut bytes).expect("read child stdout");
            bytes
        });
        let stderr_reader = std::thread::spawn(move || {
            let mut bytes = Vec::new();
            std::io::Read::read_to_end(&mut stderr, &mut bytes).expect("read child stderr");
            bytes
        });
        let status = match child
            .wait_timeout(std::time::Duration::from_secs(120))
            .expect("wait for isolated signal test")
        {
            Some(status) => status,
            None => {
                let _ = child.kill();
                let _ = child.wait();
                panic!("isolated signal test did not exit within 120s");
            }
        };
        std::process::Output {
            status,
            stdout: stdout_reader.join().expect("stdout reader"),
            stderr: stderr_reader.join().expect("stderr reader"),
        }
    }

    /// Child body: install the real forwarder, clear the child slot so there is
    /// nothing to forward to, then raise `signal` at this process.
    fn install_with_no_armed_child_and_raise(signal: Signal) -> ! {
        let child = install();
        // The forwarder spins while the slot is still `SPAWNING_PID`; clearing
        // it models a run that has no delegated child to forward to.
        child.clear();
        assert!(child.is_clear(), "the child slot must be clear");
        kill(getpid(), signal).expect("raise the shutdown signal");
        // The forwarder exits the process. If it does not, park until the
        // parent's hard bound kills this child instead of letting the harness
        // report a result for a test that never exercised the exit path.
        loop {
            std::thread::park();
        }
    }

    /// With no armed child, `install`'s forwarder must exit `130` on `SIGINT`.
    ///
    /// This goes through the real [`install`] path, so a hardcoded
    /// `exit(130)` would still pass here but the `SIGTERM` companion fails.
    #[test]
    fn install_exits_130_on_sigint_with_no_armed_child() {
        const NAME: &str = concat!(
            module_path!(),
            "::",
            stringify!(install_exits_130_on_sigint_with_no_armed_child)
        );
        if in_signal_child(NAME) {
            install_with_no_armed_child_and_raise(Signal::SIGINT);
        }
        let output = run_in_signal_child(NAME);
        assert_eq!(
            output.status.code(),
            Some(130),
            "SIGINT with no armed child must exit 130 through install(), not die by signal: {}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }

    /// With no armed child, `install`'s forwarder must exit `143` on `SIGTERM`.
    ///
    /// A hardcoded `exit(130)` would report `130` here, so this is the
    /// assertion that pins the behaviour.
    #[test]
    fn install_exits_143_on_sigterm_with_no_armed_child() {
        const NAME: &str = concat!(
            module_path!(),
            "::",
            stringify!(install_exits_143_on_sigterm_with_no_armed_child)
        );
        if in_signal_child(NAME) {
            install_with_no_armed_child_and_raise(Signal::SIGTERM);
        }
        let output = run_in_signal_child(NAME);
        assert_eq!(
            output.status.code(),
            Some(143),
            "SIGTERM with no armed child must exit 143 through install(), not die by signal: {}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }

    /// A transient `sigwait` error must retry the wait, never forwarding a
    /// signal that was never received.
    ///
    /// The kernel path cannot produce a wait error, so [`forward_shutdown_signals`]
    /// takes its wait source as a parameter. This feeds one `EINTR` and then a
    /// real `SIGTERM`: a fallthrough on the error would exit on the first
    /// iteration, so the child would never print the second marker and would
    /// never reach `143`.
    #[test]
    fn a_wait_error_cannot_forward_a_signal_that_was_never_received() {
        const NAME: &str = concat!(
            module_path!(),
            "::",
            stringify!(a_wait_error_cannot_forward_a_signal_that_was_never_received)
        );
        if in_signal_child(NAME) {
            let child = ChildPid::spawning();
            child.clear();
            let mut waits = 0;
            forward_shutdown_signals(&child, move || {
                waits += 1;
                match waits {
                    1 => {
                        println!("forwarder wait #1: transient error");
                        Err(nix::errno::Errno::EINTR)
                    }
                    _ => {
                        println!("forwarder wait #2: SIGTERM");
                        Ok(Signal::SIGTERM)
                    }
                }
            });
            unreachable!("the forwarder loop never returns");
        }
        let output = run_in_signal_child(NAME);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stdout.contains("forwarder wait #2: SIGTERM"),
            "a wait error must retry the wait instead of forwarding or exiting: {stdout}{stderr}",
        );
        assert_eq!(
            output.status.code(),
            Some(143),
            "the second wait's SIGTERM must reach the exit path: {stdout}{stderr}",
        );
    }

    #[test]
    fn a_signal_recorded_between_runs_cancels_the_next_run_from_its_start() {
        let guard = arm_between_runs(true);
        assert!(guard.recorded().record(130));
        let (child, first_interrupt, _stop) = install_profile_cancellation(Arc::new(|| {}));
        assert!(first_interrupt.try_recv().is_ok(), "typed cancel queued");
        assert_eq!(child.cancellation_exit_code(), Some(130));
        child.clear();
        drop(guard);
        // Without a recorded signal the next run starts uncancelled.
        let (child, first_interrupt, _stop) = install_profile_cancellation(Arc::new(|| {}));
        assert!(first_interrupt.try_recv().is_err());
        assert_eq!(child.cancellation_exit_code(), None);
        child.clear();
    }

    #[test]
    fn idle_signal_decision_covers_the_complete_state_matrix() {
        use ProfileIdleSignalDecision::{Absorb, Exit, Forward, RecordBetweenRuns};

        let mut cases = 0;
        for pid in [0, 42, SPAWNING_PID] {
            for finalizing in [false, true] {
                for saw_shutdown_signal in [false, true] {
                    for between_runs in [None, Some(false), Some(true)] {
                        for post_reap_absorbed in [false, true] {
                            let expected = match (
                                pid != 0,
                                finalizing,
                                saw_shutdown_signal,
                                between_runs,
                                post_reap_absorbed,
                            ) {
                                (true, _, _, _, _) => Forward,
                                (false, _, _, _, true) | (false, _, _, Some(true), false) => Exit,
                                (false, _, _, Some(false), false) => RecordBetweenRuns,
                                (false, true, true, None, false) => Absorb,
                                _ => Exit,
                            };
                            assert_eq!(
                                profile_idle_signal_decision(
                                    pid,
                                    finalizing,
                                    saw_shutdown_signal,
                                    between_runs,
                                    post_reap_absorbed,
                                ),
                                expected,
                                "pid={pid}, finalizing={finalizing}, saw={saw_shutdown_signal}, between={between_runs:?}, absorbed={post_reap_absorbed}",
                            );
                            cases += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(cases, 72);
    }

    #[test]
    fn post_reap_repeat_is_absorbed_once_without_force_or_reclassification() {
        let child = ChildPid::default();
        let _guard = child.protect_finalization();
        child.0.cancellation_exit.store(130, Ordering::SeqCst);
        let (sender, receiver) = std::sync::mpsc::channel();
        let mut state = ProfileCancellationState {
            first_interrupt: Some(sender),
            on_force: Some(Arc::new(|| {
                panic!("a reaped child must not force presentation")
            })),
            saw_shutdown_signal: true,
            ..ProfileCancellationState::default()
        };
        assert_eq!(
            handle_profile_idle_signal(&mut state, &child, 143),
            ProfileIdleSignalDecision::Absorb,
        );
        assert!(state.post_reap_absorbed);
        assert_eq!(child.cancellation_exit_code(), Some(130));
        assert!(receiver.try_recv().is_err());
        assert_eq!(
            handle_profile_idle_signal(&mut state, &child, 130),
            ProfileIdleSignalDecision::Exit,
        );
    }

    #[test]
    fn finalization_guard_does_not_retain_reaped_pid_authority() {
        let child = ChildPid::spawning();
        let _guard = child.protect_finalization();
        child.set(42);
        let snapshot = child.snapshot();
        child.with_operation(|| child.clear_locked());
        assert!(!child.matches(snapshot.0, snapshot.1));
        let mut state = ProfileCancellationState {
            saw_shutdown_signal: true,
            ..ProfileCancellationState::default()
        };
        assert_eq!(
            handle_profile_idle_signal(&mut state, &child, 130),
            ProfileIdleSignalDecision::Absorb,
        );
        assert!(child.is_clear());
    }

    #[test]
    fn first_post_reap_interrupt_keeps_single_run_idle_exit() {
        let child = ChildPid::default();
        let _guard = child.protect_finalization();
        let mut state = ProfileCancellationState::default();
        assert_eq!(
            handle_profile_idle_signal(&mut state, &child, 130),
            ProfileIdleSignalDecision::Exit,
        );
        assert!(!state.post_reap_absorbed);
    }

    #[test]
    fn first_post_reap_interrupt_stops_an_uninterrupted_sweep() {
        let child = ChildPid::default();
        let _guard = child.protect_finalization();
        let runs = BetweenRuns::default();
        let mut state = ProfileCancellationState {
            between_runs: Some(runs.clone()),
            ..ProfileCancellationState::default()
        };
        assert_eq!(
            handle_profile_idle_signal(&mut state, &child, 143),
            ProfileIdleSignalDecision::RecordBetweenRuns,
        );
        assert_eq!(runs.exit_code(), Some(143));
        assert!(!state.post_reap_absorbed);
        assert_eq!(
            handle_profile_idle_signal(&mut state, &child, 130),
            ProfileIdleSignalDecision::Exit,
        );
    }

    #[test]
    fn post_reap_repeat_records_the_sweep_stop_before_next_signal_exits() {
        let child = ChildPid::default();
        let _guard = child.protect_finalization();
        let runs = BetweenRuns::default();
        let mut state = ProfileCancellationState {
            saw_shutdown_signal: true,
            between_runs: Some(runs.clone()),
            on_force: Some(Arc::new(|| {
                panic!("post-reap sweep signal must not force UI")
            })),
            ..ProfileCancellationState::default()
        };
        assert_eq!(
            handle_profile_idle_signal(&mut state, &child, 130),
            ProfileIdleSignalDecision::RecordBetweenRuns,
        );
        assert!(state.post_reap_absorbed);
        assert_eq!(runs.exit_code(), Some(130));
        assert_eq!(
            handle_profile_idle_signal(&mut state, &child, 143),
            ProfileIdleSignalDecision::Exit,
        );
        assert_eq!(runs.exit_code(), Some(130));
    }

    #[test]
    fn sweep_cancelled_from_start_keeps_recorded_stop_exit_policy() {
        let child = ChildPid::default();
        let _guard = child.protect_finalization();
        let runs = BetweenRuns::default();
        assert!(runs.record(130));
        // A signal between runs can cancel a trial while it is being armed.
        let mut state = ProfileCancellationState {
            saw_shutdown_signal: true,
            between_runs: Some(runs.clone()),
            ..ProfileCancellationState::default()
        };
        assert_eq!(
            handle_profile_idle_signal(&mut state, &child, 143),
            ProfileIdleSignalDecision::Exit,
        );
        assert!(!state.post_reap_absorbed);
        assert_eq!(runs.exit_code(), Some(130));
    }

    #[test]
    fn dropping_finalization_guard_restores_idle_exit() {
        let child = ChildPid::default();
        let guard = child.protect_finalization();
        let mut state = ProfileCancellationState {
            saw_shutdown_signal: true,
            ..ProfileCancellationState::default()
        };
        drop(guard);
        assert_eq!(
            handle_profile_idle_signal(&mut state, &child, 130),
            ProfileIdleSignalDecision::Exit,
        );
    }

    #[test]
    fn spawning_slot_is_not_mistaken_for_an_idle_child() {
        let child = ChildPid::spawning();
        assert_eq!(child.get(), SPAWNING_PID);
        child.clear();
        assert_eq!(child.get(), 0);
    }

    #[test]
    fn clearing_child_slot_invalidates_its_signal_snapshot() {
        let child = ChildPid::spawning();
        child.set(42);
        let (pid, generation) = child.snapshot();
        assert!(child.matches(pid, generation));
        child.clear();
        assert!(!child.matches(pid, generation));
    }

    #[test]
    fn stale_profile_signal_snapshot_cannot_target_a_rearmed_trial() {
        let child = ChildPid::default();
        let first_generation = child.arm();
        child.set(42);
        let first_snapshot = child.snapshot();
        let mut state = ProfileCancellationState {
            first_interrupt: None,
            on_force: None,
            active_generation: first_generation,
            saw_shutdown_signal: false,
            post_reap_absorbed: false,
            between_runs: None,
        };
        assert!(profile_signal_targets_active_trial(
            &state,
            &child,
            first_snapshot.0,
            first_snapshot.1,
        ));

        child.clear();
        let second_generation = child.arm();
        child.set(43);
        state.active_generation = second_generation;
        assert!(!profile_signal_targets_active_trial(
            &state,
            &child,
            first_snapshot.0,
            first_snapshot.1,
        ));
    }

    /// `block_shutdown_signals` is unconditional (it protects the SIGUSR1
    /// waiter), so a command that never calls [`install`] must not be left
    /// with SIGINT/SIGTERM permanently blocked: `unblock_shutdown_signals`
    /// must actually clear them back out of this thread's mask, not just
    /// claim to.
    #[test]
    fn unblock_reverses_block_in_this_threads_mask() {
        block_shutdown_signals();
        let blocked = SigSet::thread_get_mask().expect("query mask");
        assert!(blocked.contains(Signal::SIGINT));
        assert!(blocked.contains(Signal::SIGTERM));

        unblock_shutdown_signals();
        let unblocked = SigSet::thread_get_mask().expect("query mask");
        assert!(!unblocked.contains(Signal::SIGINT));
        assert!(!unblocked.contains(Signal::SIGTERM));
    }

    #[test]
    fn direct_cancellation_owner_exposes_source_and_wake_fd() {
        let owner = install_direct_cancellation().expect("install direct cancellation owner");

        assert!(!owner.source().is_cancelled());
        assert!(owner.wake_fd() >= 0);
    }

    #[test]
    fn second_direct_shutdown_signal_escalates() {
        let source = RunCancellation::new();
        let terminalization = Arc::new(Mutex::new(()));
        let (_reader, mut writer) =
            UnixStream::pair().expect("create direct cancellation wake pair");
        let mut saw_shutdown_signal = false;

        assert!(!handle_direct_shutdown_signal(
            &mut saw_shutdown_signal,
            source.clone(),
            Arc::clone(&terminalization),
            &mut writer,
        ));
        assert!(source.is_cancelled());
        assert!(handle_direct_shutdown_signal(
            &mut saw_shutdown_signal,
            source.clone(),
            terminalization,
            &mut writer,
        ));
        assert!(source.is_forced());
    }

    #[test]
    fn profile_shutdown_notifies_once_then_escalates() {
        let (sender, receiver) = std::sync::mpsc::channel();
        let mut state = ProfileCancellationState {
            first_interrupt: Some(sender),
            on_force: None,
            active_generation: 0,
            saw_shutdown_signal: false,
            post_reap_absorbed: false,
            between_runs: None,
        };

        assert!(!handle_profile_shutdown_signal(&mut state));
        receiver
            .try_recv()
            .expect("first profile interrupt notification");
        assert!(handle_profile_shutdown_signal(&mut state));
        assert!(receiver.try_recv().is_err());
    }

    #[test]
    fn next_profile_trial_replaces_the_previous_interrupt_channel() {
        let (first_sender, first_receiver) = std::sync::mpsc::channel();
        let mut state = ProfileCancellationState {
            first_interrupt: Some(first_sender),
            on_force: None,
            active_generation: 0,
            saw_shutdown_signal: false,
            post_reap_absorbed: false,
            between_runs: None,
        };
        assert!(!handle_profile_shutdown_signal(&mut state));
        first_receiver
            .try_recv()
            .expect("first trial interrupt notification");

        let (second_sender, second_receiver) = std::sync::mpsc::channel();
        state.first_interrupt = Some(second_sender);
        state.saw_shutdown_signal = false;
        assert!(!handle_profile_shutdown_signal(&mut state));
        second_receiver
            .try_recv()
            .expect("second trial interrupt notification");
        assert!(first_receiver.try_recv().is_err());
    }

    /// A blocking reap must invalidate the target at the same moment it
    /// observes the exit: a forwarder holding the pre-reap snapshot cannot
    /// signal the released PID.
    #[test]
    fn reap_invalidates_the_signal_target_before_returning() {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("--list")
            .stdout(std::process::Stdio::null())
            .spawn()
            .expect("spawn a short-lived child");
        let child_pid = ChildPid::default();
        child_pid.set(child.id());
        let (pid, generation) = child_pid.snapshot();
        assert!(child_pid.matches(pid, generation));

        let status = child_pid.reap(&mut child).expect("reap the child");
        assert!(status.success());
        assert!(
            child_pid.is_clear(),
            "the released PID must not remain signal-targetable"
        );

        // The forwarder revalidates its pre-reap snapshot under the same fence.
        let mut signalled = false;
        child_pid.with_operation(|| {
            signalled = child_pid.matches_locked(pid, generation);
        });
        assert!(
            !signalled,
            "a pre-reap snapshot must not survive the fenced clear"
        );
    }

    /// The reap must not hold the operation fence across its wait, or a
    /// shutdown signal could not be forwarded to the live child.
    #[test]
    fn reap_keeps_the_operation_fence_available_while_the_child_lives() {
        use nix::sys::signal::{Signal, kill};
        use nix::unistd::Pid;

        let mut child = std::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .expect("spawn a child that stays alive until killed");
        let pid = child.id();
        let child_pid = ChildPid::default();
        child_pid.set(pid);
        let reaper = {
            let child_pid = child_pid.clone();
            std::thread::spawn(move || child_pid.reap(&mut child))
        };

        // Deterministic handshake: once the reaper has completed a fenced
        // observation of the still-live child, a forwarder must be able to take
        // the fence. A blocking wait held under the fence would report that
        // observation and then keep the fence unavailable until the child
        // exits, so this bounded acquisition would fail instead of succeeding.
        let mut observed = false;
        for _ in 0..1_000_000 {
            if child_pid.reap_observation_count() > 0 {
                observed = true;
                break;
            }
            std::thread::yield_now();
        }
        let mut acquired = false;
        for _ in 0..100_000 {
            if let Ok(guard) = child_pid.0.operation.try_lock() {
                acquired = true;
                drop(guard);
                break;
            }
            std::thread::yield_now();
        }
        kill(Pid::from_raw(pid as i32), Signal::SIGKILL).expect("kill the fixture child");
        assert!(
            observed,
            "the reaper must reach a fenced observation of the live child"
        );
        assert!(
            acquired,
            "the reap must not hold the operation fence across its wait"
        );
        assert!(reaper.join().unwrap().is_ok(), "the killed child is reaped");
        assert!(child_pid.is_clear());
    }

    /// The observation and the slot clear are one fenced step: a forwarder
    /// blocked on the fence can only revalidate after the clear.
    #[test]
    fn fenced_reap_observation_and_clear_are_one_step() {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("--list")
            .stdout(std::process::Stdio::null())
            .spawn()
            .expect("spawn a short-lived child");
        let child_pid = ChildPid::default();
        child_pid.set(child.id());
        let (pid, generation) = child_pid.snapshot();

        // Hold the fence before starting the forwarder, so it can only
        // revalidate after the reap observation and the clear have completed.
        let fence = child_pid
            .0
            .operation
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let forwarder = {
            let child_pid = child_pid.clone();
            std::thread::spawn(move || {
                child_pid.with_operation(|| child_pid.matches_locked(pid, generation))
            })
        };
        let status = loop {
            if let Some(status) = child_pid.reap_locked(&mut child).unwrap() {
                break status;
            }
            std::thread::yield_now();
        };
        drop(fence);
        assert!(status.success());
        assert!(
            !forwarder.join().unwrap(),
            "the forwarder must observe the cleared slot, never the released PID"
        );
        assert!(child_pid.is_clear());
    }
}
