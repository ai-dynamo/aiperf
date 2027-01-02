// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The agent environment lifecycle contract.
//!
//! One environment lifecycle serves every agent driver: eval trials open a
//! sealed Docker sandbox per trial, and `aiperf profile` agent sessions open
//! the same shape through the worker's factory. The traits live in this module
//! because the semantics are agent-owned and [`crate::agent::api`] already owns
//! [`ToolDispatcher`], which [`AgentEnvironment::tool_dispatcher`]
//! returns.
//!
//! Lifecycle discipline:
//!
//! - An [`AgentEnvironmentFactory`] is worker-local (held as `Rc`, returning
//!   `!Send` environments) and validates its own prerequisites at
//!   construction; a factory that cannot honour the contract refuses with a
//!   typed [`EnvironmentError`] before any environment exists.
//! - Every opened environment is owned by an [`AgentEnvironmentGuard`].
//!   [`AgentEnvironmentGuard::close`] is the normal path and reports errors.
//!   If the guard is dropped unclosed (phase-end cancellation, a dropped
//!   session future, unwind), `Drop` hands the environment to the worker's
//!   bounded [`EnvironmentReaper`].
//! - The reaper's task is spawned untracked (`spawn_local`, never on the
//!   phase scheduler, so `cancel_all` cannot abort it) and closes on the
//!   injected clock. Its owner awaits [`EnvironmentReaper::drain`] at
//!   teardown: eval's trial teardown, or under `aiperf profile` the
//!   environment sidecar. A full queue logs, counts the environment in
//!   [`EnvironmentReaper::leaked_environments`], and falls back to the run
//!   label sweep: every environment resource carries the run [`EnvLabel`], so
//!   a later sweep still finds and removes it.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::ClockDeadline;
use aiperf_core::model::agent::accelerator::AcceleratorRequest;
use async_trait::async_trait;
use zeroize::Zeroize;

use crate::agent::api::tool::ToolDispatcher;

/// A validated environment-variable name.
pub type EnvName = String;

/// A host secret resolved immediately before a command is executed.
///
/// The value redacts itself in diagnostics ([`Debug`], [`Display`](std::fmt::Display)); the
/// command-construction seam reads it through [`exposed`](Self::exposed),
/// whose callers are the Docker argument builders that must render the value
/// into `--env` and then redact it from any retained output.
#[derive(Clone, PartialEq, Eq)]
pub struct SecretValue(String);

impl SecretValue {
    /// Creates a secret value that redacts itself in diagnostics.
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// The literal value, for the command-construction seam only. Callers
    /// must redact it from any retained or logged output. This is `pub`
    /// (not `pub(crate)`) because `SecretValue` is owned here and other
    /// workspace crates (eval, runtime) render it onto the Docker client's
    /// `--env`; the redaction discipline travels with every caller.
    pub fn exposed(&self) -> &str {
        &self.0
    }

    /// Wipes this owned copy only. A caller that renders the value into a
    /// command argument (`--env`) holds its own copy, which this cannot reach;
    /// the redaction discipline on that seam is unchanged.
    fn wipe(&mut self) {
        self.0.zeroize();
    }
}

impl fmt::Debug for SecretValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("SecretValue([REDACTED])")
    }
}

impl fmt::Display for SecretValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("[REDACTED]")
    }
}

impl Drop for SecretValue {
    fn drop(&mut self) {
        self.wipe();
    }
}

/// A run-scoped label carried by every resource of one run's environments.
///
/// The label is the orphan backstop: eval sweeps resources by label at
/// teardown and resume, and under `aiperf profile` the environment sidecar
/// sweeps it after the reaper drains. Label values also appear in container
/// names, so the accepted character set is deliberately narrow.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EnvLabel(String);

impl EnvLabel {
    /// The maximum accepted label length.
    pub const MAX_LEN: usize = 128;

    /// Creates a validated label: nonempty, at most [`Self::MAX_LEN`] bytes,
    /// and limited to Docker-safe `[A-Za-z0-9_.-]` characters.
    pub fn new(value: impl Into<String>) -> Result<Self, EnvironmentError> {
        let value = value.into();
        let is_valid = !value.is_empty()
            && value.len() <= Self::MAX_LEN
            && value
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-'));
        if is_valid {
            Ok(Self(value))
        } else {
            Err(EnvironmentError::InvalidLabel(value))
        }
    }

    /// Returns the label value.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for EnvLabel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// A fully resolved environment to open.
///
/// The fields are the least set every sandbox backend needs: what to run
/// (`image`), where commands land (`workdir`), the public environment, the
/// network lease, and optional resource bounds. `None` resource bounds leave
/// the provider default in effect.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedEnvironmentSpec {
    /// The pinned environment image identity (a frozen image ID or an
    /// exact reference; never a floating tag at the production call sites).
    pub image: String,
    /// Exact selected backend platform argument. `None` leaves the backend's
    /// existing selection unspecified; it is not evidence of native execution.
    /// Docker `Some("")` explicitly requests unqualified daemon selection and
    /// suppresses ambient CLI defaults. No platform syntax is reinterpreted here.
    pub image_platform: Option<String>,
    /// The absolute working directory commands start in.
    pub workdir: String,
    /// Public (non-secret) environment variables set on every command.
    pub environment: BTreeMap<String, String>,
    /// Secret environment variables set on every command, delivered through
    /// the backend's secret seam and redacted from retained output. Absent
    /// for ordinary environments; the external-agent provider forms carry
    /// their model credential here.
    pub secret_environment: BTreeMap<EnvName, SecretValue>,
    /// The provider-managed network lease name (`none` for a sealed sandbox).
    pub network_lease: String,
    /// The container user commands run as, when the task declares one.
    pub user: Option<String>,
    /// CPU bound without narrowing fractional or large authored quantities.
    pub cpus: Option<aiperf_core::host_probe::cpu::CpuLimit>,
    /// Memory bound in bytes, when the task declares one.
    pub memory_bytes: Option<u64>,
    /// Authored accelerator requirements; the provider owns allocation and placement.
    pub accelerators: AcceleratorRequest,
    /// An optional host workspace bind: `(host path, container target)`.
    /// The host path is bind-mounted at the target, and the environment's
    /// command authority (when one exists) stages inside it.
    pub workspace: Option<(std::path::PathBuf, String)>,
}

/// Per-open context supplied by the environment's owner.
///
/// The context is borrowed for the call; the factory clones the `Rc` handles
/// it retains. Every open carries the worker's reaper (the dropped-guard
/// backstop), the injected clock, and the run label.
pub struct EnvironmentOpenContext<'a> {
    /// The worker's bounded environment reaper.
    pub reaper: &'a Rc<EnvironmentReaper>,
    /// The injected clock all environment waits run on.
    pub clock: &'a Rc<dyn Clock>,
    /// The run label stamped on every created resource.
    pub label: &'a EnvLabel,
    /// The session's live wall budget, when the run names one. The owner
    /// starts it before opening the environment so provisioning consumes the
    /// budget; the factory's command
    /// deadlines then clamp to what remains of it. Absent when the session
    /// carries no wall limit.
    pub agent_deadline: Option<&'a ClockDeadline>,
}

/// Why an environment operation failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EnvironmentError {
    /// The sealed per-call command authority is unavailable in this build
    /// (the static helper bytes are empty), so command execution and timeout
    /// recovery would refuse every command. The factory fails closed at
    /// construction, before any trial or container exists.
    CommandAuthorityUnavailable,
    /// A run label failed validation.
    InvalidLabel(String),
    /// The environment specification is not openable as written.
    InvalidSpec(String),
    /// The environment could not be opened.
    Open(String),
    /// The environment's close reported a failure.
    Close(String),
    /// The environment's close did not finish within the reaper's bound; the
    /// labelled resource is left to the label sweep.
    CloseTimeout,
    /// The backend does not support the requested operation (for example a
    /// label sweep on a non-CLI provider).
    Unsupported(&'static str),
}

impl fmt::Display for EnvironmentError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CommandAuthorityUnavailable => formatter.write_str(
                "static command-authority helper unavailable in this build; \
                 the Docker agent environment refuses before any trial or container exists \
                 (rebuild aiperf on Linux with a static C runtime, or on macOS after \
                 `rustup target add aarch64-unknown-linux-musl` (Apple silicon) or \
                 `rustup target add x86_64-unknown-linux-musl` (Intel); non-native Linux \
                 builds and unsupported targets do not embed the helper)",
            ),
            Self::InvalidLabel(label) => write!(formatter, "invalid environment run label {label:?}"),
            Self::InvalidSpec(reason) => write!(formatter, "invalid environment spec: {reason}"),
            Self::Open(reason) => write!(formatter, "environment open failed: {reason}"),
            Self::Close(reason) => write!(formatter, "environment close failed: {reason}"),
            Self::CloseTimeout => {
                formatter.write_str("environment close exceeded its bound; the labelled resource is left to the label sweep")
            }
            Self::Unsupported(what) => write!(formatter, "environment backend does not support {what}"),
        }
    }
}

impl std::error::Error for EnvironmentError {}

/// Stable facts about an open environment's backend.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnvironmentMetadata {
    /// The backend's stable identity (for example `docker-cli`).
    pub backend_identity: String,
}

/// One open agent environment.
///
/// `close` releases the environment's resources in reverse acquisition order
/// and is clock-bounded by the owning guard; it is called only by the guard
/// (the normal path) or by the worker's reaper (the dropped-guard backstop).
/// Implementations must not perform blocking cleanup in `Drop`: an unclosed
/// drop is exactly the reaper's input.
#[async_trait(?Send)]
pub trait AgentEnvironment {
    /// The environment's tool dispatcher, when it executes tools.
    fn tool_dispatcher(&self) -> Option<Rc<dyn ToolDispatcher>>;

    /// Stable backend facts for trajectory metadata.
    fn metadata(&self) -> &EnvironmentMetadata;

    /// Closes the environment, releasing resources in reverse order.
    async fn close(self: Box<Self>) -> Result<(), EnvironmentError>;
}

/// Opens agent environments on one worker.
///
/// The factory is worker-local: it is held as `Rc` and returns `!Send`
/// environments. Construction is the preflight point: a factory that cannot
/// honour the contract (for example a degraded command-authority build)
/// refuses there, before any trial is admitted.
#[async_trait(?Send)]
pub trait AgentEnvironmentFactory {
    /// Opens one environment for `spec`.
    async fn open(
        &self,
        spec: &ResolvedEnvironmentSpec,
        cx: EnvironmentOpenContext<'_>,
    ) -> Result<AgentEnvironmentGuard, EnvironmentError>;

    /// The run-label sweep: removes every resource still carrying `label` and
    /// returns how many were removed.
    ///
    /// This is the orphan backstop behind the reaper's bounded queue and any
    /// process crash. Its owners call it after the reaper drains: eval's
    /// trial teardown and resume, and under `aiperf profile` the environment
    /// sidecar's phase finalize. A backend that cannot enumerate its resources
    /// by label refuses with [`EnvironmentError::Unsupported`] (the default),
    /// so an owner never mistakes a missing sweep for an empty one.
    async fn sweep(&self, label: &EnvLabel) -> Result<usize, EnvironmentError> {
        let _ = label;
        Err(EnvironmentError::Unsupported("the run-label sweep"))
    }

    /// The admission breaker's environment probe: whether the backend this
    /// factory opens environments on answers now (for Docker, the daemon
    /// answers `docker version`). It opens no environment and resolves within
    /// a bound on `clock`; `false` keeps a tripped breaker paused.
    ///
    /// The default is healthy: a backend with no external dependency has
    /// nothing to probe.
    async fn probe(&self, clock: &Rc<dyn Clock>) -> bool {
        let _ = clock;
        true
    }
}

/// A `Send + Sync` source of worker-local [`AgentEnvironmentFactory`] instances.
///
/// The factory contract is worker-local (held as `Rc`, returning `!Send`
/// environments), so a run composition that is itself `Send + Sync` — the
/// workload-factory bindings — cannot hold one. It holds this source instead:
/// each worker thread builds its own factory, on its own `LocalSet`, through
/// [`build`](Self::build). Construction is the factory's preflight point, so
/// `build` fails closed there (for example
/// [`EnvironmentError::CommandAuthorityUnavailable`] on a degraded
/// command-authority build), before any environment exists.
pub trait AgentEnvironmentFactorySource: Send + Sync {
    /// Build one worker's factory. `worker_id` is the worker's identity inside
    /// the run's resource namespace (resource names carry it; the backend's
    /// own constraints apply — the Docker factory refuses a `-` in it).
    /// `clock` is the worker's injected clock.
    fn build(
        &self,
        worker_id: &str,
        clock: &Rc<dyn Clock>,
    ) -> Result<Rc<dyn AgentEnvironmentFactory>, EnvironmentError>;
}

/// RAII owner of an open environment.
///
/// [`close`](Self::close) is the normal path and reports errors. If the guard
/// is dropped unclosed, `Drop` hands the environment to the worker's bounded
/// [`EnvironmentReaper`].
pub struct AgentEnvironmentGuard {
    env: Option<Box<dyn AgentEnvironment>>,
    reaper: Rc<EnvironmentReaper>,
    label: EnvLabel,
}

impl AgentEnvironmentGuard {
    /// Takes ownership of an opened environment. Called by the factory.
    pub fn new(env: Box<dyn AgentEnvironment>, cx: &EnvironmentOpenContext<'_>) -> Self {
        Self {
            env: Some(env),
            reaper: cx.reaper.clone(),
            label: cx.label.clone(),
        }
    }

    /// Borrows the open environment.
    #[expect(
        clippy::unreachable,
        reason = "invariant: `env` is `Some` from construction until `close` consumes the guard or `Drop` takes it"
    )]
    pub fn environment(&self) -> &dyn AgentEnvironment {
        let Some(env) = self.env.as_deref() else {
            unreachable!("guard environment is present until close");
        };
        env
    }

    /// The run label stamped on this environment's resources.
    pub fn label(&self) -> &EnvLabel {
        &self.label
    }

    /// Closes the environment through the worker's reaper and awaits the
    /// completion report.
    ///
    /// The environment is handed to the reaper *before* the first await, so
    /// dropping this future mid-close (phase-end cancellation, unwind) cannot
    /// bypass the reaper or the leak accounting: the untracked reaper task
    /// still runs the close, clock-bounded, and a close that fails or exceeds
    /// the bound is counted in
    /// [`EnvironmentReaper::leaked_environments`]. On a drained reaper the
    /// close runs detached through the same bounded routine — same bound,
    /// same accounting, same shielding.
    pub async fn close(mut self) -> Result<(), EnvironmentError> {
        let Some(env) = self.env.take() else {
            return Ok(());
        };
        let report = if self.reaper.is_drained() {
            self.reaper.close_detached(env, &self.label)
        } else {
            self.reaper.close_and_report(env, &self.label)
        };
        report.await.unwrap_or_else(|_| {
            Err(EnvironmentError::Close(
                "environment reaper closed without reporting".to_owned(),
            ))
        })
    }
}

impl Drop for AgentEnvironmentGuard {
    fn drop(&mut self) {
        if let Some(env) = self.env.take() {
            self.reaper.submit(env, &self.label);
        }
    }
}

/// The worker's bounded backstop for unclosed environments.
///
/// Constructed once per worker on its `tokio::task::LocalSet`
/// ([`new`](Self::new) panics outside a `LocalSet`, matching `spawn_local`).
/// The reaper task is spawned untracked — never on the phase scheduler, so
/// `cancel_all` cannot abort it — and closes handed-over environments on the
/// injected clock, each close bounded by `close_timeout_ns`.
///
/// There is one close pipeline: a guard's unclosed drop and an explicit
/// [`AgentEnvironmentGuard::close`] enter the same fixed-capacity queue,
/// close through the same clock-bounded routine, and report through the same
/// accounting point. A submission that finds the queue full is logged,
/// counted in [`leaked_environments`](Self::leaked_environments), and dropped
/// unclosed: every environment carries the run label, so the label sweep
/// remains the backstop for exactly those. An explicit close on a drained
/// reaper runs as a detached untracked task through the same bounded routine,
/// admitted under the same capacity (the in-flight detached closes, there
/// being no queue left), so a caller that abandons its close future can
/// neither strand the environment nor skip the accounting, and a flood of
/// post-drain closes cannot grow without bound.
pub struct EnvironmentReaper {
    state: Rc<ReaperState>,
}

type CloseReport = tokio::sync::oneshot::Sender<Result<(), EnvironmentError>>;

struct QueuedEnvironment {
    env: Box<dyn AgentEnvironment>,
    label: EnvLabel,
    report: Option<CloseReport>,
}

struct ReaperState {
    queue: RefCell<VecDeque<QueuedEnvironment>>,
    capacity: usize,
    clock: Rc<dyn Clock>,
    close_timeout_ns: u64,
    /// The owner started draining; no further queue submissions are accepted.
    is_drained: Cell<bool>,
    /// The last owner handle dropped without `drain`; the task exits once the
    /// queue empties.
    is_alive: Cell<bool>,
    /// Worker-owned provisioning or artifact work; `drain` waits for zero so
    /// teardown cannot overtake abandoned work's completion and cleanup.
    pending_work: Cell<usize>,
    /// Detached closes in flight after drain. The drained path has no reaper
    /// task to work a queue, so admission is enforced here: at most
    /// `capacity` detached closes run at once; overflow is refused with the
    /// same accounting as a full queue.
    detached_in_flight: Cell<usize>,
    leaked: Cell<u64>,
    notify_work: tokio::sync::Notify,
    /// `drain` progress broadcast: the pending-work zero transition and the
    /// detached-close zero transition both notify every armed waiter.
    notify_pending: tokio::sync::Notify,
    exited: tokio::sync::watch::Sender<bool>,
    /// Observe exit in unit tests without creating a watch receiver.
    #[cfg(test)]
    exit_probe: tokio::sync::Notify,
}

/// RAII registration of worker-owned work that shutdown must await.
///
/// Clone it into each supervisor responsible for completion or cleanup;
/// provisioning and artifact I/O share the same drain. Registration releases when the last
/// clone drops. Worker-local, `!Send`.
pub struct PendingWork {
    state: Rc<ReaperState>,
}

impl Clone for PendingWork {
    fn clone(&self) -> Self {
        self.state
            .pending_work
            .set(self.state.pending_work.get() + 1);
        // Raising the count cannot satisfy a drain's completion condition, so
        // no notification is owed here; the zero transition broadcasts.
        Self {
            state: self.state.clone(),
        }
    }
}

impl Drop for PendingWork {
    fn drop(&mut self) {
        let remaining = self.state.pending_work.get().saturating_sub(1);
        self.state.pending_work.set(remaining);
        if remaining == 0 {
            // Broadcast: every drain caller arms its own waiter on this
            // Notify, so notify_one would release exactly one of the callers
            // waiting on the zero transition and strand the rest.
            self.state.notify_pending.notify_waiters();
        }
    }
}

impl EnvironmentReaper {
    /// Creates the reaper and spawns its untracked task on the current
    /// `LocalSet`.
    ///
    /// # Panics
    ///
    /// Panics outside a `tokio::task::LocalSet`, as `spawn_local` does.
    pub fn new(clock: Rc<dyn Clock>, capacity: usize, close_timeout_ns: u64) -> Rc<Self> {
        let (exited, _) = tokio::sync::watch::channel(false);
        let state = Rc::new(ReaperState {
            queue: RefCell::new(VecDeque::new()),
            capacity,
            clock,
            close_timeout_ns,
            is_drained: Cell::new(false),
            is_alive: Cell::new(true),
            pending_work: Cell::new(0),
            detached_in_flight: Cell::new(0),
            leaked: Cell::new(0),
            notify_work: tokio::sync::Notify::new(),
            notify_pending: tokio::sync::Notify::new(),
            exited,
            #[cfg(test)]
            exit_probe: tokio::sync::Notify::new(),
        });
        tokio::task::spawn_local(Self::run(state.clone()));
        Rc::new(Self { state })
    }

    /// Closes that failed or exceeded the bound, plus environments dropped
    /// unclosed that the queue could not hold. A nonzero value labels the run
    /// `leaked_environments > 0`; those resources are the label sweep's.
    pub fn leaked_environments(&self) -> u64 {
        self.state.leaked.get()
    }

    /// Registers worker-owned work; [`drain`](Self::drain) completes only
    /// after every registration and its cleanup release.
    pub fn register_pending_work(&self) -> PendingWork {
        self.state
            .pending_work
            .set(self.state.pending_work.get() + 1);
        PendingWork {
            state: self.state.clone(),
        }
    }

    fn is_drained(&self) -> bool {
        self.state.is_drained.get()
    }

    fn note_leaked(&self) {
        self.state
            .leaked
            .set(self.state.leaked.get().saturating_add(1));
    }

    /// The one admission point for queued closes (dropped guards and explicit
    /// closes alike): bounded by capacity, refused when drained.
    fn enqueue(
        &self,
        env: Box<dyn AgentEnvironment>,
        label: &EnvLabel,
        report: Option<CloseReport>,
    ) -> Result<(), (Box<dyn AgentEnvironment>, Option<CloseReport>)> {
        let is_admitted = {
            let queue = self.state.queue.borrow();
            !self.state.is_drained.get() && queue.len() < self.state.capacity
        };
        if is_admitted {
            self.state.queue.borrow_mut().push_back(QueuedEnvironment {
                env,
                label: label.clone(),
                report,
            });
            self.state.notify_work.notify_one();
            return Ok(());
        }
        Err((env, report))
    }

    fn submit(&self, env: Box<dyn AgentEnvironment>, label: &EnvLabel) {
        if let Err((env, _)) = self.enqueue(env, label, None) {
            self.note_leaked();
            tracing::warn!(
                label = %label,
                "environment reaper queue full or drained; environment left to the label sweep"
            );
            // `env` drops here. The contract requires `Drop` to do no
            // blocking cleanup, so this is cheap; the labelled resource is
            // removed by the label sweep.
            drop(env);
        }
    }

    /// Queues an explicit close and returns its completion report. The same
    /// admission bound applies: on a full queue the caller gets a typed error,
    /// the environment is dropped unclosed, and the overflow is counted.
    fn close_and_report(
        &self,
        env: Box<dyn AgentEnvironment>,
        label: &EnvLabel,
    ) -> tokio::sync::oneshot::Receiver<Result<(), EnvironmentError>> {
        let (sender, receiver) = tokio::sync::oneshot::channel();
        if let Err((env, report)) = self.enqueue(env, label, Some(sender)) {
            self.note_leaked();
            tracing::warn!(
                label = %label,
                "explicit environment close found the reaper queue full; environment left to the label sweep"
            );
            drop(env);
            if let Some(sender) = report {
                let _ = sender.send(Err(EnvironmentError::Close(
                    "environment reaper queue full; resource left to the label sweep".to_owned(),
                )));
            }
        }
        receiver
    }

    /// An explicit close after drain: the same bounded close and accounting
    /// as the queued path, running as a detached untracked task so a caller
    /// that abandons the returned future cannot strand the environment or
    /// skip the accounting.
    ///
    /// The detached path enters the same admission discipline as the queue:
    /// the reaper task is gone, so the count of in-flight detached closes is
    /// bounded by the same capacity, and an overflow is refused identically —
    /// counted, reported to the caller, dropped unclosed for the label sweep.
    fn close_detached(
        &self,
        env: Box<dyn AgentEnvironment>,
        label: &EnvLabel,
    ) -> tokio::sync::oneshot::Receiver<Result<(), EnvironmentError>> {
        let (sender, receiver) = tokio::sync::oneshot::channel();
        if self.state.detached_in_flight.get() >= self.state.capacity {
            self.note_leaked();
            tracing::warn!(
                label = %label,
                "detached environment close admission full; environment left to the label sweep"
            );
            drop(env);
            let _ = sender.send(Err(EnvironmentError::Close(
                "environment reaper detached-close admission full; resource left to the label sweep"
                    .to_owned(),
            )));
            return receiver;
        }
        self.state
            .detached_in_flight
            .set(self.state.detached_in_flight.get() + 1);
        let state = self.state.clone();
        let label = label.clone();
        tokio::task::spawn_local(async move {
            Self::close_one(
                &state,
                QueuedEnvironment {
                    env,
                    label,
                    report: Some(sender),
                },
            )
            .await;
            state
                .detached_in_flight
                .set(state.detached_in_flight.get().saturating_sub(1));
            if state.detached_in_flight.get() == 0 {
                // Drains wait on the zero transition too: broadcast it.
                state.notify_pending.notify_waiters();
            }
        });
        receiver
    }

    /// Drains the queue and shuts the reaper task down.
    ///
    /// Terminal for the queue: submissions after `drain` begins are refused
    /// (explicit closes then run detached). The owner awaits this at teardown
    /// (eval's trial teardown, or the environment sidecar's `finish` under
    /// `aiperf profile`) before the label sweep runs. It completes only when
    /// the reaper task has exited AND every pending-open registration has
    /// released, so teardown cannot overtake a cancelled open's compensation;
    /// an admitted detached close is likewise awaited — its cancellation by a
    /// caller cannot let teardown finish and lose the close's accounting.
    /// Completion is broadcast: any number of drain callers observe it.
    pub async fn drain(&self) {
        self.state.is_drained.set(true);
        // Wake the task so it observes `is_drained` even with an empty queue.
        self.state.notify_work.notify_one();
        let mut exited = self.state.exited.subscribe();
        loop {
            let pending_notified = self.state.notify_pending.notified();
            tokio::pin!(pending_notified);
            // Arm before checking so a zero-transition between the check and
            // the await is not lost.
            pending_notified.as_mut().enable();
            if *exited.borrow()
                && self.state.pending_work.get() == 0
                && self.state.detached_in_flight.get() == 0
            {
                break;
            }
            tokio::select! {
                changed = exited.changed() => {
                    if changed.is_err() {
                        break;
                    }
                }
                () = pending_notified.as_mut() => {}
            }
        }
    }

    async fn run(state: Rc<ReaperState>) {
        loop {
            let notified = state.notify_work.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            let next = state.queue.borrow_mut().pop_front();
            match next {
                Some(queued) => {
                    Self::close_one(&state, queued).await;
                    state.notify_work.notify_one();
                }
                None => {
                    if state.is_drained.get() || !state.is_alive.get() {
                        // Broadcast terminal completion to every drain caller,
                        // current and future. send_replace stores the value
                        // even with zero receivers (send would drop it), so a
                        // cancelled sole drain cannot lose the completion: a
                        // later drain subscribes and still observes it.
                        state.exited.send_replace(true);
                        #[cfg(test)]
                        state.exit_probe.notify_one();
                        return;
                    }
                    notified.await;
                }
            }
        }
    }

    /// The one close routine and accounting point for every path: queued
    /// closes and detached closes alike. A failed or timed-out close counts
    /// in the leak accounting exactly like an unclosed drop.
    async fn close_one(state: &ReaperState, queued: QueuedEnvironment) {
        let QueuedEnvironment { env, label, report } = queued;
        let close = env.close();
        tokio::pin!(close);
        let timer = state
            .clock
            .clone()
            .sleep(state.close_timeout_ns.min(i64::MAX as u64) as i64);
        tokio::pin!(timer);
        let outcome = tokio::select! {
            biased;
            result = &mut close => result,
            () = &mut timer => Err(EnvironmentError::CloseTimeout),
        };
        if let Err(error) = &outcome {
            state.leaked.set(state.leaked.get().saturating_add(1));
            tracing::warn!(label = %label, %error, "reaped environment close failed or exceeded its bound");
        }
        if let Some(report) = report {
            let _ = report.send(outcome);
        }
    }
}

impl Drop for EnvironmentReaper {
    fn drop(&mut self) {
        self.state.is_alive.set(false);
        self.state.notify_work.notify_one();
    }
}

#[cfg(test)]
mod tests {
    use std::future;

    use aiperf_core::clock::SimClock;

    use super::*;

    /// `wipe` is private, so its only non-test caller is the `Drop` impl; if
    /// `Drop` were removed, `-D warnings` would reject the now-dead `wipe`.
    /// This asserts the wipe body directly, and the companion below pins the
    /// destructor itself. The destructor *call* cannot be asserted without
    /// inspecting freed memory.
    #[test]
    fn secret_value_wipe_clears_the_owned_copy() {
        let mut secret = SecretValue::new("hunter2");
        assert_eq!(secret.exposed(), "hunter2");
        secret.wipe();
        assert!(secret.exposed().is_empty());
    }

    /// A `T: Drop` bound is accepted only for a type with its own `Drop` impl,
    /// so removing the destructor fails to compile.
    #[allow(drop_bounds)]
    fn assert_has_own_drop<T: Drop>() {}

    #[test]
    fn secret_value_has_its_own_drop() {
        assert_has_own_drop::<SecretValue>();
    }

    struct FakeEnvironment {
        metadata: EnvironmentMetadata,
        closed: Rc<Cell<usize>>,
        hang_on_close: bool,
        fail_on_close: bool,
        close_entered: Option<Rc<tokio::sync::Notify>>,
    }

    #[async_trait(?Send)]
    impl AgentEnvironment for FakeEnvironment {
        fn tool_dispatcher(&self) -> Option<Rc<dyn ToolDispatcher>> {
            None
        }

        fn metadata(&self) -> &EnvironmentMetadata {
            &self.metadata
        }

        async fn close(self: Box<Self>) -> Result<(), EnvironmentError> {
            if let Some(entered) = &self.close_entered {
                entered.notify_one();
            }
            if self.hang_on_close {
                future::pending::<()>().await;
            }
            if self.fail_on_close {
                return Err(EnvironmentError::Close("fake provider failure".to_owned()));
            }
            self.closed.set(self.closed.get() + 1);
            Ok(())
        }
    }

    fn fake_env(closed: &Rc<Cell<usize>>, hang_on_close: bool) -> Box<dyn AgentEnvironment> {
        fake_env_full(closed, hang_on_close, false)
    }

    fn fake_env_full(
        closed: &Rc<Cell<usize>>,
        hang_on_close: bool,
        fail_on_close: bool,
    ) -> Box<dyn AgentEnvironment> {
        Box::new(FakeEnvironment {
            metadata: EnvironmentMetadata {
                backend_identity: "fake".to_owned(),
            },
            closed: closed.clone(),
            hang_on_close,
            fail_on_close,
            close_entered: None,
        })
    }

    fn fake_env_signalling_close(
        closed: &Rc<Cell<usize>>,
        hang_on_close: bool,
        close_entered: &Rc<tokio::sync::Notify>,
    ) -> Box<dyn AgentEnvironment> {
        Box::new(FakeEnvironment {
            metadata: EnvironmentMetadata {
                backend_identity: "fake".to_owned(),
            },
            closed: closed.clone(),
            hang_on_close,
            fail_on_close: false,
            close_entered: Some(close_entered.clone()),
        })
    }

    fn label() -> EnvLabel {
        EnvLabel::new("run-1").expect("valid label")
    }

    fn context<'a>(
        reaper: &'a Rc<EnvironmentReaper>,
        clock: &'a Rc<dyn Clock>,
        label: &'a EnvLabel,
    ) -> EnvironmentOpenContext<'a> {
        EnvironmentOpenContext {
            reaper,
            clock,
            label,
            agent_deadline: None,
        }
    }

    #[test]
    fn label_validation() {
        assert!(EnvLabel::new("run-1_2.3").is_ok());
        assert!(EnvLabel::new("").is_err());
        assert!(EnvLabel::new("x".repeat(EnvLabel::MAX_LEN)).is_ok());
        assert!(EnvLabel::new("x".repeat(EnvLabel::MAX_LEN + 1)).is_err());
        assert!(EnvLabel::new("bad label!").is_err());
        assert!(EnvLabel::new("bad\nlabel").is_err());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn guard_close_is_the_normal_path() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
                let closed = Rc::new(Cell::new(0));
                let guard = AgentEnvironmentGuard::new(
                    fake_env(&closed, false),
                    &context(&reaper, &clock, &label()),
                );
                assert_eq!(guard.environment().metadata().backend_identity, "fake");
                guard.close().await.expect("close");
                assert_eq!(closed.get(), 1);
                reaper.drain().await;
                assert_eq!(reaper.leaked_environments(), 0);
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn dropped_guard_is_reaped_through_the_reaper() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
                let closed = Rc::new(Cell::new(0));
                let guard = AgentEnvironmentGuard::new(
                    fake_env(&closed, false),
                    &context(&reaper, &clock, &label()),
                );
                drop(guard);
                reaper.drain().await;
                assert_eq!(closed.get(), 1);
                assert_eq!(reaper.leaked_environments(), 0);
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn full_queue_counts_leaked_and_drops_unclosed() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let simulated = Rc::new(SimClock::new());
                let clock: Rc<dyn Clock> = simulated.clone();
                // 20 ms close bound so the hanging close times out promptly.
                let reaper = EnvironmentReaper::new(clock.clone(), 1, 20_000_000);
                let closed = Rc::new(Cell::new(0));
                // env 1 hangs in close: it occupies the reaper task, then its
                // close exceeds the bound and counts as leaked.
                let close_entered = Rc::new(tokio::sync::Notify::new());
                drop(AgentEnvironmentGuard::new(
                    fake_env_signalling_close(&closed, true, &close_entered),
                    &context(&reaper, &clock, &label()),
                ));
                // Wait until the reaper task has popped env 1 and entered its
                // (hanging) close, so the queue deterministically has room for
                // exactly one more.
                close_entered.notified().await;
                // env 2 sits in the capacity-1 queue and is closed normally.
                drop(AgentEnvironmentGuard::new(
                    fake_env(&closed, false),
                    &context(&reaper, &clock, &label()),
                ));
                // env 3 finds the queue full: counted leaked, dropped unclosed.
                drop(AgentEnvironmentGuard::new(
                    fake_env(&closed, false),
                    &context(&reaper, &clock, &label()),
                ));
                assert_eq!(simulated.next_event_time(), Some(20_000_000));
                simulated.advance_to(20_000_000);
                reaper.drain().await;
                assert_eq!(closed.get(), 1, "only env 2 closed");
                assert_eq!(
                    reaper.leaked_environments(),
                    2,
                    "env 1 timeout + env 3 overflow"
                );
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn drain_is_terminal_for_later_drops() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
                reaper.drain().await;
                let closed = Rc::new(Cell::new(0));
                drop(AgentEnvironmentGuard::new(
                    fake_env(&closed, false),
                    &context(&reaper, &clock, &label()),
                ));
                assert_eq!(closed.get(), 0, "a drained reaper never closes");
                assert_eq!(reaper.leaked_environments(), 1);
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn guard_close_timeout_counts_leaked() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let simulated = Rc::new(SimClock::new());
                let clock: Rc<dyn Clock> = simulated.clone();
                let reaper = EnvironmentReaper::new(clock.clone(), 4, 20_000_000);
                let closed = Rc::new(Cell::new(0));
                let guard = AgentEnvironmentGuard::new(
                    fake_env(&closed, true),
                    &context(&reaper, &clock, &label()),
                );
                let closing = tokio::task::spawn_local(guard.close());
                while !simulated.has_sleepers() {
                    tokio::task::yield_now().await;
                }
                assert_eq!(simulated.next_event_time(), Some(20_000_000));
                assert!(!closing.is_finished());
                simulated.advance_to(20_000_000);
                assert_eq!(closing.await.unwrap(), Err(EnvironmentError::CloseTimeout));
                assert_eq!(closed.get(), 0, "the hanging close never completed");
                assert_eq!(reaper.leaked_environments(), 1);
                reaper.drain().await;
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn undrained_reaper_still_closes_queued_environments() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
                let closed = Rc::new(Cell::new(0));
                drop(AgentEnvironmentGuard::new(
                    fake_env(&closed, false),
                    &context(&reaper, &clock, &label()),
                ));
                // No drain: the owner handle drops. The task closes the queued
                // environment, then exits once the queue empties.
                let state = reaper.state.clone();
                drop(reaper);
                state.exit_probe.notified().await;
                assert!(*state.exited.borrow());
                assert_eq!(closed.get(), 1);
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn dropped_close_future_still_closes_through_the_reaper() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
                let closed = Rc::new(Cell::new(0));
                let guard = AgentEnvironmentGuard::new(
                    fake_env(&closed, false),
                    &context(&reaper, &clock, &label()),
                );
                let mut close = Box::pin(guard.close());
                // One poll hands the environment to the reaper and pends on
                // the report; dropping the future here must not bypass the
                // reaper or the accounting.
                assert!(futures::poll!(&mut close).is_pending());
                drop(close);
                reaper.drain().await;
                assert_eq!(closed.get(), 1, "the reaper closed it anyway");
                assert_eq!(reaper.leaked_environments(), 0);
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn failed_close_is_reported_and_counted() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
                let closed = Rc::new(Cell::new(0));
                let guard = AgentEnvironmentGuard::new(
                    fake_env_full(&closed, false, true),
                    &context(&reaper, &clock, &label()),
                );
                let result = guard.close().await;
                assert!(
                    matches!(&result, Err(EnvironmentError::Close(reason)) if reason == "fake provider failure"),
                    "{result:?}"
                );
                reaper.drain().await;
                assert_eq!(closed.get(), 0, "the failing close never completed");
                assert_eq!(reaper.leaked_environments(), 1, "a failed close counts as leaked");
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn explicit_close_on_a_drained_reaper_still_closes() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
                reaper.drain().await;
                let closed = Rc::new(Cell::new(0));
                let guard = AgentEnvironmentGuard::new(
                    fake_env(&closed, false),
                    &context(&reaper, &clock, &label()),
                );
                guard.close().await.expect("detached close after drain");
                assert_eq!(closed.get(), 1);
                assert_eq!(reaper.leaked_environments(), 0);
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn drained_reaper_failed_close_is_reported_and_counted() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
                reaper.drain().await;
                let closed = Rc::new(Cell::new(0));
                let guard = AgentEnvironmentGuard::new(
                    fake_env_full(&closed, false, true),
                    &context(&reaper, &clock, &label()),
                );
                let result = guard.close().await;
                assert!(
                    matches!(&result, Err(EnvironmentError::Close(reason)) if reason == "fake provider failure"),
                    "{result:?}"
                );
                assert_eq!(closed.get(), 0, "the failing close never completed");
                assert_eq!(
                    reaper.leaked_environments(),
                    1,
                    "a failed detached close counts as leaked"
                );
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn drained_reaper_cancelled_close_still_closes() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
                reaper.drain().await;
                let closed = Rc::new(Cell::new(0));
                let close_entered = Rc::new(tokio::sync::Notify::new());
                let guard = AgentEnvironmentGuard::new(
                    fake_env_signalling_close(&closed, false, &close_entered),
                    &context(&reaper, &clock, &label()),
                );
                let mut close = Box::pin(guard.close());
                // One poll spawns the detached close and pends on the report;
                // abandoning the future must not strand the environment.
                assert!(futures::poll!(&mut close).is_pending());
                drop(close);
                close_entered.notified().await;
                assert_eq!(closed.get(), 1);
                assert_eq!(reaper.leaked_environments(), 0);
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn explicit_closes_respect_the_queue_bound() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let reaper = EnvironmentReaper::new(clock.clone(), 1, 5_000_000_000);
                let closed = Rc::new(Cell::new(0));
                // Capacity 1: the first polled close queues; every further
                // close overflows at admission — the caller fails immediately
                // with the typed error, the environment is dropped unclosed,
                // and the overflow is counted.
                let mut first = Box::pin(
                    AgentEnvironmentGuard::new(
                        fake_env(&closed, false),
                        &context(&reaper, &clock, &label()),
                    )
                    .close(),
                );
                assert!(futures::poll!(&mut first).is_pending());
                for _ in 0..99 {
                    let mut overflow = Box::pin(
                        AgentEnvironmentGuard::new(
                            fake_env(&closed, false),
                            &context(&reaper, &clock, &label()),
                        )
                        .close(),
                    );
                    match futures::poll!(&mut overflow) {
                        std::task::Poll::Ready(Err(EnvironmentError::Close(_))) => {}
                        other => panic!(
                            "an overflow close must fail immediately with the admission error, got {other:?}"
                        ),
                    }
                }
                assert_eq!(reaper.leaked_environments(), 99, "overflows counted");
                drop(first);
                reaper.drain().await;
                assert_eq!(closed.get(), 1, "only the admitted close ran");
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn concurrent_drains_all_complete() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
                let closed = Rc::new(Cell::new(0));
                drop(AgentEnvironmentGuard::new(
                    fake_env(&closed, false),
                    &context(&reaper, &clock, &label()),
                ));
                let second = tokio::task::spawn_local({
                    let reaper = reaper.clone();
                    async move { reaper.drain().await }
                });
                reaper.drain().await;
                second.await.expect("second drain completes");
                assert_eq!(closed.get(), 1);
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn drain_waits_for_pending_open_registrations() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
                let registration = reaper.register_pending_work();
                let mut drain = Box::pin(reaper.drain());
                assert!(
                    futures::poll!(&mut drain).is_pending(),
                    "drain waits for the pending open"
                );
                drop(registration);
                drain.await;
            })
            .await;
    }

    /// The pending-open zero transition is a broadcast: two drains that have
    /// already observed the reaper's exit and are both parked on the pending
    /// registration must BOTH complete when the final registration releases.
    /// Fully poll-driven: both drain futures are pinned locally, driven past
    /// the exit broadcast, then the registration drops and both must be Ready.
    #[tokio::test(flavor = "current_thread")]
    async fn concurrent_drains_waiting_on_pending_all_complete() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
                let registration = reaper.register_pending_work();
                let mut drain_a = Box::pin(reaper.drain());
                let mut drain_b = Box::pin(reaper.drain());
                assert!(futures::poll!(&mut drain_a).is_pending());
                // Let the reaper task observe the drain and exit; the exit
                // broadcast must be stored even though only drain_a's noop
                // poll has subscribed so far.
                reaper.state.exit_probe.notified().await;
                assert!(*reaper.state.exited.borrow());
                // Both drains park on the pending registration: the exit is
                // broadcast, but one open is still registered.
                assert!(futures::poll!(&mut drain_a).is_pending());
                assert!(futures::poll!(&mut drain_b).is_pending());
                // The final registration releases: both parked drains wake.
                drop(registration);
                assert!(
                    futures::poll!(&mut drain_a).is_ready(),
                    "first parked drain completes on the zero transition"
                );
                assert!(
                    futures::poll!(&mut drain_b).is_ready(),
                    "second parked drain completes on the zero transition"
                );
            })
            .await;
    }

    /// A cancelled sole drain cannot lose the terminal completion: its drop
    /// takes the last watch receiver with it, and the reaper's exit mark must
    /// still be stored for a later drain to observe.
    #[tokio::test(flavor = "current_thread")]
    async fn cancelled_drain_loses_no_terminal_completion() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
                let mut first = Box::pin(reaper.drain());
                assert!(futures::poll!(&mut first).is_pending());
                // Cancelling the only drain drops the only watch receiver.
                drop(first);
                assert_eq!(reaper.state.exited.receiver_count(), 0);
                // The reaper observes the drain mark and exits with no
                // receivers; the exit must be retained.
                reaper.state.exit_probe.notified().await;
                assert!(*reaper.state.exited.borrow());
                assert_eq!(reaper.state.exited.receiver_count(), 0);
                let mut second = Box::pin(reaper.drain());
                assert!(
                    futures::poll!(&mut second).is_ready(),
                    "a drain after the cancelled one completes from the retained exit"
                );
            })
            .await;
    }

    /// Drained explicit closes enter the same admission discipline as the
    /// queue: with capacity 1, one detached close in flight, further closes
    /// refuse immediately with the typed error and the overflow is counted.
    #[tokio::test(flavor = "current_thread")]
    async fn drained_explicit_closes_respect_admission() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let simulated = Rc::new(SimClock::new());
                let clock: Rc<dyn Clock> = simulated.clone();
                // 20 ms close bound so the admitted hanging close times out.
                let reaper = EnvironmentReaper::new(clock.clone(), 1, 20_000_000);
                reaper.drain().await;
                let closed = Rc::new(Cell::new(0));
                // The first drained close is admitted and hangs in close.
                let mut admitted = Box::pin(
                    AgentEnvironmentGuard::new(
                        fake_env(&closed, true),
                        &context(&reaper, &clock, &label()),
                    )
                    .close(),
                );
                assert!(futures::poll!(&mut admitted).is_pending());
                // The second finds the detached admission full: refused,
                // reported, counted — never an unbounded detached spawn.
                let mut refused = Box::pin(
                    AgentEnvironmentGuard::new(
                        fake_env(&closed, false),
                        &context(&reaper, &clock, &label()),
                    )
                    .close(),
                );
                match futures::poll!(&mut refused) {
                    std::task::Poll::Ready(Err(EnvironmentError::Close(_))) => {}
                    other => panic!(
                        "an over-admission drained close must fail immediately, got {other:?}"
                    ),
                }
                assert_eq!(reaper.leaked_environments(), 1, "overflow counted");
                // The admitted close times out under the same clock bound.
                while !simulated.has_sleepers() {
                    tokio::task::yield_now().await;
                }
                assert_eq!(simulated.next_event_time(), Some(20_000_000));
                simulated.advance_to(20_000_000);
                assert_eq!(admitted.await, Err(EnvironmentError::CloseTimeout));
                assert_eq!(reaper.leaked_environments(), 2);
                assert_eq!(closed.get(), 0, "neither close ran to completion");
            })
            .await;
    }

    /// A detached close admitted after drain is part of the drain lattice:
    /// cancelling the caller future that handed it over must not let teardown
    /// finish before the close runs (and counts). A second drain waits out
    /// the hanging close's clock bound and observes the leak accounting.
    #[tokio::test(flavor = "current_thread")]
    async fn drain_waits_out_an_admitted_detached_close() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let simulated = Rc::new(SimClock::new());
                let clock: Rc<dyn Clock> = simulated.clone();
                // 20 ms close bound so the admitted hanging close times out.
                let reaper = EnvironmentReaper::new(clock.clone(), 1, 20_000_000);
                reaper.drain().await;
                let closed = Rc::new(Cell::new(0));
                // A drained explicit close is admitted detached and hangs;
                // its caller is cancelled immediately.
                let mut close = Box::pin(
                    AgentEnvironmentGuard::new(
                        fake_env(&closed, true),
                        &context(&reaper, &clock, &label()),
                    )
                    .close(),
                );
                assert!(futures::poll!(&mut close).is_pending());
                drop(close);
                // A later drain must wait out the admitted detached close,
                // not complete ahead of it.
                let mut drain = Box::pin(reaper.drain());
                assert!(
                    futures::poll!(&mut drain).is_pending(),
                    "drain waits for the admitted detached close"
                );
                while !simulated.has_sleepers() {
                    tokio::task::yield_now().await;
                }
                assert_eq!(simulated.next_event_time(), Some(20_000_000));
                simulated.advance_to(20_000_000);
                drain.await;
                assert_eq!(reaper.leaked_environments(), 1);
                assert_eq!(closed.get(), 0, "the close timed out, not completed");
            })
            .await;
    }

    /// The pending-open zero transition wakes every waiter through the real
    /// waker path: two independently scheduled drain tasks both complete when
    /// the last registration releases. A single-fire notification would leave
    /// one spawned drain parked after the other completes.
    #[tokio::test(flavor = "current_thread")]
    async fn concurrent_drains_parked_on_pending_are_both_woken() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
                let registration = reaper.register_pending_work();
                let completed = Rc::new(Cell::new(0));
                let mut drains = Vec::new();
                for _ in 0..2 {
                    let reaper = reaper.clone();
                    let completed = completed.clone();
                    drains.push(tokio::task::spawn_local(async move {
                        reaper.drain().await;
                        completed.set(completed.get() + 1);
                    }));
                }
                // One scheduler tick on a current-thread set polls every
                // runnable task once: both spawned drains run to their armed
                // waiters before registration releases.
                tokio::task::yield_now().await;
                assert_eq!(completed.get(), 0, "both drains are parked");
                drop(registration);
                for drain in drains {
                    drain.await.unwrap();
                }
                assert_eq!(completed.get(), 2, "the zero transition wakes both drains");
            })
            .await;
    }
}
