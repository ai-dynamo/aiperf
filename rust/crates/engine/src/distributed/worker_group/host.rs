// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Process-owned Velo reactor. Only Send channel handles cross into execution reactors.

use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context, Result, ensure};
use tokio::sync::{mpsc, oneshot, watch};

use crate::distributed::VeloWorkerGroupClient;
use crate::distributed::admitted_session::AdmittedSessionGuard;
use crate::distributed::rendezvous_pull::PullEngine;
use crate::distributed::transport::connect::{
    ConnectedController, RegistrationDeadline, build_velo, connect_controller_until,
};
use aiperf_core::protocol::controller::PrivateBootstrapMaterial;

/// Submission backlog: senders wait once this many operations are queued.
const HOST_QUEUE_CAPACITY: usize = 32;
/// Concurrently active host operations. The bounded queue alone caps nothing once
/// every received job is spawned, so each spawned task holds one of these permits.
/// Long-lived operations (START and report-commit waits) stay concurrent under the
/// cap; no host operation ever waits on another host operation, so the cap cannot
/// deadlock, only queue.
const HOST_ACTIVE_TASKS: usize = 64;

type LocalTask = Pin<Box<dyn Future<Output = ()>>>;
type Job<S> = Box<dyn FnOnce(Rc<S>) -> LocalTask + Send>;

/// A dedicated reactor that constructs and polls local futures on its own thread.
struct ReactorHost<S> {
    jobs: mpsc::Sender<Job<S>>,
    failure: Arc<OnceLock<String>>,
    shutdown: aiperf_core::clock::cancellation::RunCancellation,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl<S: 'static> ReactorHost<S> {
    fn start<I, F>(initialize: I) -> Result<Self>
    where
        I: FnOnce() -> F + Send + 'static,
        F: Future<Output = Result<S>> + 'static,
    {
        let (jobs, mut incoming) = mpsc::channel::<Job<S>>(HOST_QUEUE_CAPACITY);
        let shutdown = aiperf_core::clock::cancellation::RunCancellation::new();
        let stopped = shutdown.clone();
        let failure = Arc::new(OnceLock::new());
        let failed = failure.clone();
        let capacity = std::sync::Arc::new(tokio::sync::Semaphore::new(HOST_ACTIVE_TASKS));
        let thread = std::thread::Builder::new()
            .name("aiperf-worker-group-velo".to_owned())
            .spawn(move || {
                let result = (|| -> Result<()> {
                    let runtime = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .inspect_err(|error| {
                            let _ = failed.set(aiperf_core::model::exchange::redact::redact_error_detail(
                                &error.to_string(),
                            ));
                        })?;
                    let local = tokio::task::LocalSet::new();
                    let result = local.block_on(&runtime, async move {
                        // Dropped with the `LocalSet`, which cancels local tasks.
                        let _event_loop_monitor =
                            crate::kernel::event_loop_monitor::spawn("worker-group-velo");
                        let session = tokio::select! {
                            _ = stopped.cancelled() => return Ok(()),
                            result = initialize() => match result {
                                Ok(session) => Rc::new(session),
                                Err(error) => {
                                    // Publish before the queued reply senders are dropped.
                                    let _ = failed.set(aiperf_core::model::exchange::redact::redact_error_detail(
                                        &format!("{error:#}"),
                                    ));
                                    return Err(error);
                                }
                            },
                        };
                        loop {
                            tokio::select! {
                                biased;
                                _ = stopped.cancelled() => break,
                                job = incoming.recv() => match job {
                                    Some(job) => {
                                        // Spawn-per-recv without a cap regrows an
                                        // unbounded active set behind the bounded
                                        // queue; hold a permit for the task's life.
                                        let permit = tokio::select! {
                                            biased;
                                            _ = stopped.cancelled() => break,
                                            permit = capacity.clone().acquire_owned() => match permit {
                                                Ok(permit) => permit,
                                                // Never closed in production; treat as shutdown.
                                                Err(_) => break,
                                            },
                                        };
                                        let session = session.clone();
                                        tokio::task::spawn_local(async move {
                                            let _permit = permit;
                                            job(session).await;
                                        });
                                    }
                                    None => break,
                                }
                            }
                        }
                        Ok(())
                    });
                    // Local tasks are cancelled before the runtime and its socket drivers disappear.
                    drop(local);
                    runtime.shutdown_timeout(std::time::Duration::from_secs(1));
                    result
                })();
                if let Err(error) = result {
                    tracing::error!(
                        error = %aiperf_core::model::exchange::redact::redact_error_detail(&format!("{error:#}")),
                        "worker-group Velo host stopped"
                    );
                }
            })
            .context("starting worker-group Velo host")?;
        Ok(Self {
            jobs,
            failure,
            shutdown,
            thread: Mutex::new(Some(thread)),
        })
    }

    fn job<T, F>(operation: F, reply: oneshot::Sender<T>) -> Job<S>
    where
        T: Send + 'static,
        F: FnOnce(Rc<S>) -> Pin<Box<dyn Future<Output = T>>> + Send + 'static,
    {
        Box::new(move |session| {
            Box::pin(async move {
                let _ = reply.send(operation(session).await);
            })
        })
    }

    fn stopped_error(&self, context: &str) -> anyhow::Error {
        match self.failure.get() {
            Some(failure) => anyhow::anyhow!("{context}: {failure}"),
            None => anyhow::anyhow!("{context}"),
        }
    }

    async fn run<T, F>(&self, operation: F) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce(Rc<S>) -> Pin<Box<dyn Future<Output = T>>> + Send + 'static,
    {
        let (reply, result) = oneshot::channel();
        self.jobs
            .send(Self::job(operation, reply))
            .await
            .map_err(|_| self.stopped_error("worker-group Velo host is unavailable"))?;
        result
            .await
            .map_err(|_| self.stopped_error("worker-group Velo host operation stopped"))
    }

    fn blocking<T, F>(&self, operation: F) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce(Rc<S>) -> Pin<Box<dyn Future<Output = T>>> + Send + 'static,
    {
        // This API is also called from an execution runtime; Tokio blocking_send/recv panic there.
        let (reply, result) = std::sync::mpsc::sync_channel(1);
        let job: Job<S> = Box::new(move |session| {
            Box::pin(async move {
                let _ = reply.send(operation(session).await);
            })
        });
        futures::executor::block_on(self.jobs.send(job))
            .map_err(|_| self.stopped_error("worker-group Velo host is unavailable"))?;
        result
            .recv()
            .map_err(|_| self.stopped_error("worker-group Velo host operation stopped"))
    }

    fn stop(&self) {
        self.shutdown.cancel();
        if let Ok(mut thread) = self.thread.lock()
            && let Some(thread) = thread.take()
        {
            let _ = thread.join();
        }
    }
}

impl<S> Drop for ReactorHost<S> {
    fn drop(&mut self) {
        self.shutdown.cancel();
        if let Ok(thread) = self.thread.get_mut()
            && let Some(thread) = thread.take()
        {
            let _ = thread.join();
        }
    }
}

#[derive(Clone, Default)]
struct PhaseProgress {
    started: bool,
    phases: std::collections::BTreeSet<String>,
    closed: bool,
    /// The subscription terminated unhealthy (a recovery pull failed past its
    /// deadline), as opposed to `closed` from a clean producer finalization.
    broken: bool,
}

/// Extract the largest numeric warmup budget from one phaser snapshot.
fn warmup_budget_from_progress(progress: &PhaseProgress, prefix: &str) -> Option<i64> {
    progress
        .phases
        .iter()
        .filter_map(|phase| phase.strip_prefix(prefix))
        .filter_map(|budget| budget.parse::<i64>().ok())
        .max()
}

/// Counts a pending phase wait for the host's phaser pump: while any wait is
/// outstanding the pump runs its bounded recovery tick; with none there is no
/// polling at all.
struct PhaseWaiterGuard(watch::Sender<usize>);

impl PhaseWaiterGuard {
    fn track(waiters: &watch::Sender<usize>) -> Self {
        waiters.send_modify(|count| *count += 1);
        Self(waiters.clone())
    }
}

impl Drop for PhaseWaiterGuard {
    fn drop(&mut self) {
        self.0.send_modify(|count| *count -= 1);
    }
}

async fn pump_phase_progress(
    mut subscription: crate::distributed::phaser::PhaserSubscription,
    sender: watch::Sender<PhaseProgress>,
    mut waiters: watch::Receiver<usize>,
) {
    use crate::distributed::phaser::PhaseTransition;
    loop {
        let has_waiters = *waiters.borrow_and_update() > 0;
        let tick = subscription.recovery_tick();
        let recovery_wait = async {
            match tick {
                Some(tick) => tokio::time::sleep(tick).await,
                None => std::future::pending::<()>().await,
            }
        };
        let event = tokio::select! {
            _ = sender.closed() => return,
            changed = waiters.changed() => {
                if changed.is_err() {
                    return;
                }
                continue;
            }
            _ = recovery_wait, if has_waiters => {
                // A last waiter may have left while this tick became ready.
                let still_waiting = *waiters.borrow() > 0;
                if still_waiting {
                    subscription.recover_once().await;
                }
                continue;
            }
            event = subscription.next_push() => event,
        };
        let Some(event) = event else {
            let broken = subscription.is_broken();
            sender.send_modify(|state| {
                state.closed = true;
                state.broken = broken;
            });
            return;
        };
        sender.send_modify(|state| match event.transition {
            PhaseTransition::Started => state.started = true,
            PhaseTransition::PhaseAdvance(phase) => {
                state.phases.insert(phase);
            }
            _ => {}
        });
    }
}

/// The wait half of [`WorkerGroupSession::await_phaser_terminal`], factored out
/// so a test can drive it against a pump it owns. `true` only when the pump
/// published a clean (unbroken) closure; a pump that ends without publishing
/// closure counts as not clean.
async fn await_phaser_terminal_progress(
    mut progress: watch::Receiver<PhaseProgress>,
    timeout: std::time::Duration,
) -> Result<bool> {
    tokio::time::timeout(timeout, async move {
        loop {
            {
                let state = progress.borrow_and_update();
                if state.closed {
                    return !state.broken;
                }
            }
            if progress.changed().await.is_err() {
                return false;
            }
        }
    })
    .await
    .map_err(|_| anyhow::anyhow!("controller phaser terminal wait exceeded {timeout:?}"))
}

pub(crate) struct WorkerGroupSession {
    pub(crate) velo: Arc<velo::Velo>,
    pub(crate) controller: ConnectedController,
    /// This process's private bootstrap material (run identity, trust mode,
    /// endpoint credentials) handed down by the launcher.
    pub(crate) bootstrap: Arc<PrivateBootstrapMaterial>,
    /// The admitted-session guard: the roster handlers and outbound frames are
    /// admitted against. Constructed initially uncommitted; the join
    /// transaction commits the controller session.
    pub(crate) guard: Arc<AdmittedSessionGuard>,
    /// The process-lifetime bounded pull engine over this session's shared velo
    /// and admitted guard: the worker stages artifacts for the controller to
    /// pull, and pulls its dataset shard from the controller, on the opt-in
    /// rendezvous-pull path. `None` on a normal run — no reaper, no pull routes
    /// — because neither pull plane was selected. Owner-local: the clock stays
    /// injected and dropping the session tears down what it staged.
    pub(crate) pull_engine: Option<PullEngine>,
    pub(crate) registration_deadline: RegistrationDeadline,
    pub(crate) worker_group_id: u32,
    pub(crate) registration_started: std::cell::Cell<bool>,
    /// The complete verified plan and grant, retained after join on this owner.
    pub(crate) credit_flow:
        std::cell::OnceCell<Option<Box<crate::distributed::run_admission::CreditFlowBinding>>>,
    credit_bound: std::cell::Cell<bool>,
    phaser: tokio::sync::OnceCell<watch::Receiver<PhaseProgress>>,
    /// Pending phase waiters behind the fanout watch; the pump reads this to
    /// decide whether recovery ticks are needed.
    phase_waiters: watch::Sender<usize>,
    /// Retain the private socket directory until the session is dropped.
    _local_uds_dir: Option<tempfile::TempDir>,
}

impl WorkerGroupSession {
    pub(crate) fn client(&self) -> Result<VeloWorkerGroupClient> {
        VeloWorkerGroupClient::new(
            self.velo.clone(),
            self.controller.peer().clone(),
            self.guard.clone(),
        )
        .map_err(Into::into)
    }

    async fn phaser_progress(&self) -> Result<watch::Receiver<PhaseProgress>> {
        let progress = self
            .phaser
            .get_or_try_init(|| async {
                let subscription =
                    crate::distributed::transport::phaser_velo::PhaserClient::subscribe(
                        self.velo.clone(),
                        self.controller.peer(),
                        self.worker_group_id,
                        &self.guard,
                    )
                    .await?;
                let (sender, receiver) = watch::channel(PhaseProgress::default());
                tokio::task::spawn_local(pump_phase_progress(
                    subscription,
                    sender,
                    self.phase_waiters.subscribe(),
                ));
                Ok::<_, anyhow::Error>(receiver)
            })
            .await?;
        Ok(progress.clone())
    }

    pub(crate) async fn await_phase(&self, phase: Option<&str>) -> Result<()> {
        let mut progress = self.phaser_progress().await?;
        let _waiter = PhaseWaiterGuard::track(&self.phase_waiters);
        loop {
            {
                let state = progress.borrow_and_update();
                if phase.map_or(state.started, |phase| state.phases.contains(phase)) {
                    return Ok(());
                }
                if state.closed {
                    if state.broken {
                        anyhow::bail!(
                            "controller phaser recovery failed before the awaited transition"
                        );
                    }
                    anyhow::bail!("controller phaser finalized before the awaited transition");
                }
            }
            progress
                .changed()
                .await
                .context("controller phaser closed before the awaited transition")?;
        }
    }

    /// Read the all-group maximum warmup budget published with START.
    pub(crate) async fn warmup_budget(&self, phase_name: &str) -> Result<i64> {
        let prefix =
            crate::kernel::distributed_hooks::server_metrics_warmup_budget_gate_prefix(phase_name);
        let mut progress = self.phaser_progress().await?;
        let _waiter = PhaseWaiterGuard::track(&self.phase_waiters);
        loop {
            {
                let state = progress.borrow_and_update();
                if let Some(budget_ns) = warmup_budget_from_progress(&state, &prefix) {
                    return Ok(budget_ns);
                }
                if state.closed {
                    anyhow::bail!("controller phaser closed before publishing the warmup budget");
                }
            }
            progress
                .changed()
                .await
                .context("controller phaser closed before publishing the warmup budget")?;
        }
    }

    /// Wait for the controller's phaser broadcast to close — the producer's
    /// clean seal (Done through Finalized) or a proven-unhealthy subscription —
    /// bounded by `timeout` so a controller that tore down first cannot delay
    /// this process's exit. Returns `true` only for the clean seal.
    ///
    /// The controller publishes its terminal broadcast only after its
    /// finalization barrier, which this worker group's process-terminal signal
    /// helps complete. A worker group that stops its Velo host before the seal
    /// leaves the controller's terminal pushes dialling a dead listener, so the
    /// process-exit path waits here first.
    pub(crate) async fn await_phaser_terminal(&self, timeout: std::time::Duration) -> Result<bool> {
        let progress = self.phaser_progress().await?;
        let _waiter = PhaseWaiterGuard::track(&self.phase_waiters);
        await_phaser_terminal_progress(progress, timeout).await
    }

    pub(crate) fn credit_handles(
        &self,
    ) -> Result<(
        crate::distributed::credit::velo::VeloWorkerGroupCommandStream,
        HostCreditEvents,
        Option<Box<crate::distributed::run_admission::CreditFlowBinding>>,
    )> {
        use crate::distributed::credit::transport::WorkerGroupEventSink;
        let credit_flow = self
            .credit_flow
            .get()
            .context("worker-group credit resources have not completed admission")?
            .clone();
        ensure!(
            !self.credit_bound.replace(true),
            "worker-group credit handler is already installed"
        );
        let (commands, mut events) = self.client()?.bind_credit_lane()?.split();
        let (sender, mut receiver) = mpsc::channel::<CreditEventBatch>(1024);
        tokio::task::spawn_local(async move {
            while let Some((batch, reply)) = receiver.recv().await {
                let _ = reply.send(events.send_batch(&batch).await);
            }
        });
        Ok((commands, HostCreditEvents(sender), credit_flow))
    }
}

/// One caller batch crossing onto the host: the actual queued batch, forwarded
/// whole so the lane's complete-batch sequence preparation is preserved. The
/// 1024-item bounded `send().await` is the Send/!Send boundary; nothing drops.
type CreditEventBatch = (
    Vec<crate::distributed::credit::protocol::WorkerGroupCreditEvent>,
    oneshot::Sender<Result<(), crate::distributed::credit::transport::CreditTransportError>>,
);

pub(crate) struct HostCreditEvents(mpsc::Sender<CreditEventBatch>);

#[async_trait::async_trait(?Send)]
impl crate::distributed::credit::transport::WorkerGroupEventSink for HostCreditEvents {
    async fn send(
        &mut self,
        event: &crate::distributed::credit::protocol::WorkerGroupCreditEvent,
    ) -> Result<(), crate::distributed::credit::transport::CreditTransportError> {
        self.send_batch(std::slice::from_ref(event)).await
    }

    async fn send_batch(
        &mut self,
        events: &[crate::distributed::credit::protocol::WorkerGroupCreditEvent],
    ) -> Result<(), crate::distributed::credit::transport::CreditTransportError> {
        use crate::distributed::credit::transport::CreditTransportError;
        let (reply, result) = oneshot::channel();
        self.0.send((events.to_vec(), reply)).await.map_err(|_| {
            CreditTransportError::Io("worker-group Velo event lane closed".to_owned())
        })?;
        result.await.map_err(|_| {
            CreditTransportError::Io("worker-group Velo event send stopped".to_owned())
        })?
    }
}

/// One slot, including failed initialization: no reconnect path can mint a second instance.
static PROCESS_HOST: OnceLock<Result<WorkerGroupHost, String>> = OnceLock::new();

pub(crate) struct WorkerGroupHost {
    coordinate: String,
    worker_group_id: u32,
    reactor: ReactorHost<WorkerGroupSession>,
}

impl WorkerGroupHost {
    pub(crate) fn coordinate(&self) -> &str {
        &self.coordinate
    }

    pub(crate) fn process(
        coordinate: String,
        worker_group_id: u32,
        bootstrap: Arc<PrivateBootstrapMaterial>,
    ) -> Result<&'static Self> {
        let host = PROCESS_HOST
            .get_or_init(|| {
                Self::start(coordinate.clone(), worker_group_id, bootstrap)
                    .map_err(|error| error.to_string())
            })
            .as_ref()
            .map_err(|error| anyhow::anyhow!("initializing worker-group Velo host: {error}"))?;
        ensure!(
            host.coordinate == coordinate && host.worker_group_id == worker_group_id,
            "worker-group process session identity changed"
        );
        Ok(host)
    }

    pub(crate) fn start(
        coordinate: String,
        worker_group_id: u32,
        bootstrap: Arc<PrivateBootstrapMaterial>,
    ) -> Result<Self> {
        let target = coordinate.clone();
        let reactor = ReactorHost::start(move || async move {
            let (bind, local_uds_dir) =
                crate::distributed::worker_group::worker_group_bind(&target)?;
            let velo = build_velo(bind).await?;
            let controller =
                connect_controller_until(&velo, &target, RegistrationDeadline::for_connect_phase())
                    .await?;
            // Startup dialing must not consume the registration transaction's separate budget.
            let registration_deadline = RegistrationDeadline::for_registration();
            // The worker-side guard: only this worker's controller session, initially
            // uncommitted until the join transaction commits it.
            let guard = AdmittedSessionGuard::worker(bootstrap.trust(), worker_group_id)
                .map_err(|error| anyhow::anyhow!("worker-group admitted session guard: {error}"))?;
            // One bounded pull engine per shared session, but only when a
            // flagged rendezvous-pull plane selected it — a normal run
            // registers no pull routes and spawns no reaper. Its handlers admit
            // only after the join commits the guard.
            let pull_engine = if crate::distributed::worker_group::artifact_transport_velo_pull()
                || crate::distributed::controller::dataset_fanout_pull_enabled()
            {
                let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> =
                    aiperf_core::clock::RealClock::from_anchor(
                        aiperf_core::clock::RealClockAnchor::now(),
                    );
                Some(
                    PullEngine::new(
                        velo.clone(),
                        guard.clone(),
                        clock,
                        crate::distributed::rendezvous_pull::PullLimits::default(),
                    )
                    .map_err(|error| anyhow::anyhow!("worker-group pull engine: {error}"))?,
                )
            } else {
                None
            };
            Ok(WorkerGroupSession {
                velo,
                controller,
                bootstrap,
                guard,
                pull_engine,
                registration_deadline,
                worker_group_id,
                registration_started: std::cell::Cell::new(false),
                credit_flow: std::cell::OnceCell::new(),
                credit_bound: std::cell::Cell::new(false),
                phaser: tokio::sync::OnceCell::new(),
                phase_waiters: watch::channel(0).0,
                _local_uds_dir: local_uds_dir,
            })
        })?;
        Ok(Self {
            coordinate,
            worker_group_id,
            reactor,
        })
    }

    pub(crate) async fn run<T, F>(&self, operation: F) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce(Rc<WorkerGroupSession>) -> Pin<Box<dyn Future<Output = Result<T>>>>
            + Send
            + 'static,
    {
        self.reactor.run(operation).await?
    }

    pub(crate) fn blocking<T, F>(&self, operation: F) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce(Rc<WorkerGroupSession>) -> Pin<Box<dyn Future<Output = Result<T>>>>
            + Send
            + 'static,
    {
        self.reactor.blocking(operation)?
    }

    pub(crate) fn stop(&self) {
        self.reactor.stop();
    }
}

/// Timing-free access to the actual dedicated reactor for integration coverage.
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub mod probe {
    use super::*;

    /// The production submission backlog bound.
    pub const HOST_QUEUE_CAPACITY: usize = super::HOST_QUEUE_CAPACITY;
    /// The production active-operation bound.
    pub const HOST_ACTIVE_TASKS: usize = super::HOST_ACTIVE_TASKS;

    /// Owner of the real production reactor, not a simulated task host.
    pub struct ReactorHost<S>(super::ReactorHost<S>);

    impl<S: 'static> ReactorHost<S> {
        /// Start the production host with an authored initializer.
        pub fn start<I, F>(initialize: I) -> Result<Self>
        where
            I: FnOnce() -> F + Send + 'static,
            F: Future<Output = Result<S>> + 'static,
        {
            super::ReactorHost::start(initialize).map(Self)
        }

        /// Observe the actual bounded submission queue's remaining capacity.
        pub fn queued_capacity(&self) -> usize {
            self.0.jobs.capacity()
        }

        /// Submit work through the production async channel.
        pub async fn run<T, F>(&self, operation: F) -> Result<T>
        where
            T: Send + 'static,
            F: FnOnce(Rc<S>) -> Pin<Box<dyn Future<Output = T>>> + Send + 'static,
        {
            self.0.run(operation).await
        }

        /// Submit work through the production blocking channel.
        pub fn blocking<T, F>(&self, operation: F) -> Result<T>
        where
            T: Send + 'static,
            F: FnOnce(Rc<S>) -> Pin<Box<dyn Future<Output = T>>> + Send + 'static,
        {
            self.0.blocking(operation)
        }

        /// Stop and join the actual reactor owner.
        pub fn stop(&self) {
            self.0.stop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Await a future that must become ready on the paused runtime.
    ///
    /// Yielding between polls keeps the bound on the task scheduler rather than
    /// on a wall clock: a real timer here would be the wrong clock for a test
    /// whose whole point is deterministic ordering.
    async fn ready_within<F: std::future::Future>(future: F) -> F::Output {
        let mut future = std::pin::pin!(future);
        for _ in 0..10_000 {
            if let std::task::Poll::Ready(value) = futures::poll!(future.as_mut()) {
                return value;
            }
            tokio::task::yield_now().await;
        }
        panic!("future did not become ready within the yield budget");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn async_queue_and_reply_waits_leave_the_caller_runtime_pollable() {
        let (release, ready) = oneshot::channel();
        let host = ReactorHost::start(move || async move {
            ready.await.context("initializer gate")?;
            Ok(())
        })
        .unwrap();
        let (gate, _) = watch::channel(false);
        let mut operations = Vec::new();
        for _ in 0..HOST_QUEUE_CAPACITY {
            let mut released = gate.subscribe();
            let operation = host.run(move |_| {
                Box::pin(async move {
                    while !*released.borrow_and_update() {
                        released.changed().await.unwrap();
                    }
                })
            });
            let mut operation = Box::pin(operation);
            assert!(futures::poll!(operation.as_mut()).is_pending());
            operations.push(operation);
        }
        assert_eq!(host.jobs.capacity(), 0, "the real host queue is full");

        let mut released = gate.subscribe();
        let additional = host.run(move |_| {
            Box::pin(async move {
                while !*released.borrow_and_update() {
                    released.changed().await.unwrap();
                }
            })
        });
        let mut additional = Box::pin(additional);
        for _ in 0..16 {
            assert!(futures::poll!(additional.as_mut()).is_pending());
            tokio::task::yield_now().await;
        }

        release.send(()).unwrap();
        gate.send(true).unwrap();
        for operation in operations {
            ready_within(operation).await.unwrap();
        }
        ready_within(additional).await.unwrap();
        host.stop();
    }

    #[tokio::test(start_paused = true)]
    async fn warmup_budget_replays_and_parses_the_shared_maximum_with_a_tracked_waiter() {
        use crate::distributed::broadcast::{BroadcastEvent, Subscription};
        use crate::distributed::phaser::{PhaseEvent, PhaseTransition, PhaserSubscription};

        let gate = crate::kernel::distributed_hooks::server_metrics_warmup_budget_gate(
            "warmup",
            367_000_000_000,
        );
        let prefix =
            crate::kernel::distributed_hooks::server_metrics_warmup_budget_gate_prefix("warmup");
        let (_live_tx, live) = tokio::sync::mpsc::unbounded_channel();
        let subscription = PhaserSubscription::from_subscription(Subscription {
            replay: vec![BroadcastEvent::Item(PhaseEvent {
                generation: 1,
                transition: PhaseTransition::PhaseAdvance(gate),
            })],
            live,
        });
        let (waiters, pending) = watch::channel(0);
        let (progress, mut observed) = watch::channel(PhaseProgress::default());
        let pump = tokio::spawn(pump_phase_progress(subscription, progress, pending));
        let _waiter = PhaseWaiterGuard::track(&waiters);
        let budget = ready_within(async {
            loop {
                if let Some(budget_ns) =
                    warmup_budget_from_progress(&observed.borrow_and_update(), &prefix)
                {
                    return budget_ns;
                }
                observed.changed().await.unwrap();
            }
        })
        .await;
        assert_eq!(budget, 367_000_000_000);
        drop(_waiter);
        drop(observed);
        ready_within(pump).await.unwrap();
    }

    /// The process-exit hold: the terminal wait pends while the broadcast is
    /// still open (the worker group's Velo host stays up for the controller's
    /// terminal pushes) and resolves on the producer's seal — cleanly for a
    /// delivered Finalized, so the host stops only after the last push landed.
    #[tokio::test(start_paused = true)]
    async fn phaser_terminal_wait_holds_until_the_clean_seal() {
        use crate::distributed::broadcast::{BroadcastEvent, Subscription};
        use crate::distributed::phaser::{PhaseEvent, PhaseTransition, PhaserSubscription};
        use std::time::Duration;

        let (live_tx, live) = tokio::sync::mpsc::unbounded_channel();
        let subscription = PhaserSubscription::from_subscription(Subscription {
            replay: Vec::new(),
            live,
        });
        let (waiters, pending) = watch::channel(0);
        let (progress, observed) = watch::channel(PhaseProgress::default());
        let pump = tokio::spawn(pump_phase_progress(subscription, progress, pending));
        let _waiter = PhaseWaiterGuard::track(&waiters);
        let wait = await_phaser_terminal_progress(observed, Duration::from_secs(60));
        tokio::pin!(wait);

        // An open broadcast — even past Started and Done events — never
        // releases the wait early.
        assert!(futures::poll!(wait.as_mut()).is_pending());
        live_tx
            .send(BroadcastEvent::Item(PhaseEvent {
                generation: 1,
                transition: PhaseTransition::Started,
            }))
            .unwrap();
        live_tx
            .send(BroadcastEvent::Item(PhaseEvent {
                generation: 2,
                transition: PhaseTransition::Done,
            }))
            .unwrap();
        assert!(futures::poll!(wait.as_mut()).is_pending());
        tokio::task::yield_now().await;
        assert!(futures::poll!(wait.as_mut()).is_pending());

        // The delivered seal closes the subscription; the wait resolves clean.
        live_tx.send(BroadcastEvent::Finalized).unwrap();
        let sealed = ready_within(&mut wait)
            .await
            .expect("a live pump resolves the wait");
        assert!(sealed, "a delivered Finalized is the clean seal");
        // The pump ended with the closed subscription: no forwarding task
        // outlives the seal to dial a stopping listener.
        ready_within(pump)
            .await
            .expect("the pump retires with the seal");
    }

    /// A worker group that succeeded holds its exit for the controller's seal:
    /// the controller seals after its finalization barrier, and the hold keeps
    /// that last push landing on a live listener. The hold pends while the
    /// broadcast is open — healthy recovery ticks included — and the
    /// controller's seal releases it at once, not after the subscription's
    /// silence recovery would have given up.
    #[tokio::test(start_paused = true)]
    async fn succeeded_group_holds_until_the_controller_seal() {
        use crate::distributed::broadcast::{BroadcastEvent, Subscription};
        use crate::distributed::phaser::{
            PhaseEvent, PhaseTransition, Phaser, PhaserRecovery, PhaserSubscription,
        };
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::time::Duration;

        // The controller's phaser and the worker group's subscription to it,
        // with the production recovery shape: 500ms waiter ticks and six
        // consecutive failed pulls before the subscription is declared dead.
        let controller = Phaser::new();
        controller.advance(PhaseTransition::Started);
        let (live_tx, live) = tokio::sync::mpsc::unbounded_channel();
        let mut subscription = PhaserSubscription::from_subscription(Subscription {
            replay: Vec::new(),
            live,
        });
        let pulls = Arc::new(AtomicUsize::new(0));
        let observed_pulls = pulls.clone();
        let snapshot = controller.clone();
        let tick = Duration::from_millis(500);
        subscription.install_recovery(PhaserRecovery {
            pull: Box::new(move |after, _budget| {
                observed_pulls.fetch_add(1, Ordering::SeqCst);
                let events = snapshot.snapshot_events_after(after, 16);
                Box::pin(async move { Ok(events) })
            }),
            tick,
            max_consecutive_pull_failures: 6,
        });
        let (waiters, pending) = watch::channel(0);
        let (progress, observed) = watch::channel(PhaseProgress::default());
        let pump = tokio::spawn(pump_phase_progress(subscription, progress, pending));
        let _waiter = PhaseWaiterGuard::track(&waiters);

        let signalled = Arc::new(AtomicBool::new(false));
        let send_signalled = signalled.clone();
        let exit = crate::distributed::worker_group::finalize_then_hold_for_seal(
            1,
            async move {
                send_signalled.store(true, Ordering::SeqCst);
                Ok(())
            },
            0,
            await_phaser_terminal_progress(observed, Duration::from_secs(300)),
        );
        tokio::pin!(exit);

        // The process-terminal signal lands first, then the exit holds: the
        // Velo host stays up while the controller tails its report.
        assert!(futures::poll!(exit.as_mut()).is_pending());
        assert!(signalled.load(Ordering::SeqCst));
        // Let the spawned pump arm its recovery timer before each advance,
        // then run what the tick released.
        for _ in 0..4 {
            for _ in 0..16 {
                tokio::task::yield_now().await;
            }
            tokio::time::advance(tick).await;
        }
        for _ in 0..16 {
            tokio::task::yield_now().await;
        }
        assert!(futures::poll!(exit.as_mut()).is_pending());
        assert!(
            pulls.load(Ordering::SeqCst) > 0,
            "the open hold rides healthy recovery ticks"
        );

        // The controller seals: its terminal push releases the hold on the
        // seal itself. `ready_within` only yields on the paused runtime, which
        // never auto-advances a runnable task, so no further time passes.
        controller.finalize();
        live_tx
            .send(BroadcastEvent::Item(PhaseEvent {
                generation: 2,
                transition: PhaseTransition::Done,
            }))
            .unwrap();
        live_tx.send(BroadcastEvent::Finalized).unwrap();
        ready_within(&mut exit)
            .await
            .expect("the delivered finalize signal is the exit result");
        ready_within(pump)
            .await
            .expect("the pump retires with the seal");
    }

    /// A failed worker group exits right after its finalize signal, whether
    /// it failed before producing a terminal report (a preparation or
    /// admission refusal) or after it (a post-run outcome gate): the local
    /// controller observes worker failure only through process exit. A group
    /// that failed before its report would leave the controller waiting on its
    /// partition or publication Ready, so a hold would deadlock both sides
    /// until the hold bound expired; one that failed after its report would
    /// exit only after the seal, past the point where the controller watches
    /// for worker exits. The seal future it is handed never resolves, so
    /// returning proves it was never awaited.
    #[tokio::test(start_paused = true)]
    async fn failed_group_exits_without_awaiting_a_seal() {
        let exit = crate::distributed::worker_group::finalize_then_hold_for_seal(
            1,
            async { Ok(()) },
            1,
            std::future::pending::<Result<bool>>(),
        );
        ready_within(exit)
            .await
            .expect("the finalize signal landed");
    }

    /// A finalize signal that failed to land skips the seal wait even for a
    /// run that would otherwise hold, and surfaces the send failure.
    #[tokio::test(start_paused = true)]
    async fn failed_finalize_signal_skips_the_seal_wait() {
        let exit = crate::distributed::worker_group::finalize_then_hold_for_seal(
            1,
            async { Err(anyhow::anyhow!("controller unreachable")) },
            0,
            std::future::pending::<Result<bool>>(),
        );
        let error = ready_within(exit)
            .await
            .expect_err("the send failure is the result");
        assert!(format!("{error:#}").contains("controller unreachable"));
    }

    /// A pump that dies without publishing closure (its progress sender
    /// dropped) resolves the wait as not-clean rather than hanging the exit.
    #[tokio::test(start_paused = true)]
    async fn phaser_terminal_wait_ends_unsealed_when_the_pump_dies() {
        let (waiters, _pending) = watch::channel(0);
        let (progress, observed) = watch::channel(PhaseProgress::default());
        drop(progress);
        let _waiter = PhaseWaiterGuard::track(&waiters);
        let sealed = await_phaser_terminal_progress(observed, std::time::Duration::from_secs(60))
            .await
            .expect("a dead pump resolves the wait");
        assert!(!sealed, "no published closure is not a clean seal");
    }

    #[tokio::test(start_paused = true)]
    async fn late_phase_waiter_recovers_lost_push_without_idle_polling() {
        use crate::distributed::broadcast::Subscription;
        use crate::distributed::phaser::{
            PhaseTransition, Phaser, PhaserRecovery, PhaserSubscription,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::Duration;

        let server = Phaser::new();
        let (_silent, live) = tokio::sync::mpsc::unbounded_channel();
        let mut subscription = PhaserSubscription::from_subscription(Subscription {
            replay: Vec::new(),
            live,
        });
        let pulls = Arc::new(AtomicUsize::new(0));
        let observed_pulls = pulls.clone();
        let snapshot = server.clone();
        let tick = Duration::from_millis(100);
        subscription.install_recovery(PhaserRecovery {
            pull: Box::new(move |after, _budget| {
                observed_pulls.fetch_add(1, Ordering::SeqCst);
                let events = snapshot.snapshot_events_after(after, 16);
                Box::pin(async move { Ok(events) })
            }),
            tick,
            max_consecutive_pull_failures: 6,
        });
        let (waiters, pending) = watch::channel(0);
        let (progress, observed) = watch::channel(PhaseProgress::default());
        let pump = pump_phase_progress(subscription, progress, pending);
        tokio::pin!(pump);
        assert!(futures::poll!(pump.as_mut()).is_pending());
        tokio::time::advance(tick * 5).await;
        assert!(futures::poll!(pump.as_mut()).is_pending());
        assert_eq!(pulls.load(Ordering::SeqCst), 0, "idle pump must not poll");

        server.advance(PhaseTransition::Started);
        server.advance(PhaseTransition::PhaseAdvance("late".into()));
        let first = PhaseWaiterGuard::track(&waiters);
        let second = PhaseWaiterGuard::track(&waiters);
        assert!(futures::poll!(pump.as_mut()).is_pending());
        drop(first);
        assert!(futures::poll!(pump.as_mut()).is_pending());
        tokio::time::advance(tick).await;
        assert!(futures::poll!(pump.as_mut()).is_pending());
        assert!(observed.borrow().started);
        assert!(observed.borrow().phases.contains("late"));
        assert_eq!(pulls.load(Ordering::SeqCst), 1);

        drop(second);
        assert!(futures::poll!(pump.as_mut()).is_pending());
        tokio::time::advance(tick * 5).await;
        assert!(futures::poll!(pump.as_mut()).is_pending());
        assert_eq!(
            pulls.load(Ordering::SeqCst),
            1,
            "last waiter disables polling"
        );
        drop(observed);
        assert!(futures::poll!(pump.as_mut()).is_ready());
    }

    /// The credit event lane's hop: a full channel holds a sender in
    /// backpressure (its batch is not queued until a slot frees), and a closed
    /// receiving end errors the waiter instead of hanging it. The channel
    /// counts whole batches — the per-batch item bound (65 events:
    /// REPORT_BATCH_ITEMS + the latest heartbeat) is the producer's own. This
    /// test proves the count bound and the close semantics; it claims no byte
    /// cap — wire-side validation happens after this hop and cannot prove a
    /// pre-enqueue byte bound (that integration is a separate, explicit seam).
    #[tokio::test(flavor = "current_thread")]
    async fn credit_event_lane_backpressures_at_capacity_and_errors_on_close() {
        use crate::distributed::credit::protocol::{
            WorkerGroupCreditEvent, worker_group_worker_id,
        };
        use crate::distributed::credit::transport::WorkerGroupEventSink;
        use aiperf_workloads::routing::ids::Tick;
        use futures::FutureExt;

        let (sender, mut receiver) = mpsc::channel::<CreditEventBatch>(1024);
        let mut sink = HostCreditEvents(sender);
        let event = || WorkerGroupCreditEvent::Pong {
            worker: worker_group_worker_id(0),
            ping_at: Tick(0),
            at: Tick(0),
        };
        // Fill the lane: every send queues its batch and then parks on the
        // unanswered reply — the dropped waiters leave their batches queued.
        for index in 0..1024 {
            // Renew Tokio's cooperative budget so Pending means waiting for
            // the reply, not an exhausted task budget before channel admission.
            tokio::task::yield_now().await;
            let item = event();
            let mut send = Box::pin(sink.send_batch(std::slice::from_ref(&item)));
            assert!(
                send.as_mut().now_or_never().is_none(),
                "a queued batch parks on its reply"
            );
            assert_eq!(receiver.len(), index + 1, "the batch was queued");
            drop(send);
        }
        assert_eq!(receiver.len(), 1024, "the lane holds exactly its capacity");
        // At capacity, the next send cannot queue its batch at all. Its event
        // is distinct so the queue tail can be identified later.
        let parked_event = WorkerGroupCreditEvent::Pong {
            worker: worker_group_worker_id(0),
            ping_at: Tick(0),
            at: Tick(1),
        };
        let mut parked = Box::pin(sink.send_batch(std::slice::from_ref(&parked_event)));
        assert!(
            parked.as_mut().now_or_never().is_none(),
            "a full lane holds the sender; nothing is dropped"
        );
        assert_eq!(receiver.len(), 1024, "the parked batch is not queued");
        // Freeing one slot lets the parked batch queue at the tail (it then
        // parks on its reply, like every completed send).
        let (_batch, reply) = receiver.try_recv().expect("a queued batch");
        let _ = reply.send(Ok(()));
        assert!(
            parked.as_mut().now_or_never().is_none(),
            "the queued batch now parks on its reply"
        );
        assert_eq!(receiver.len(), 1024, "the parked batch took the freed slot");
        // Drain the older batches; the parked send's batch is the tail.
        for _ in 0..1023 {
            let (_batch, _reply) = receiver.try_recv().expect("an older queued batch");
        }
        let (tail, parked_reply) = receiver.try_recv().expect("the parked batch is the tail");
        assert!(receiver.is_empty());
        assert!(
            matches!(
                tail.as_slice(),
                [WorkerGroupCreditEvent::Pong { at: Tick(1), .. }]
            ),
            "the queue tail is the parked send's batch"
        );
        // Dropping that exact reply errors the waiter instead of hanging it;
        // a closed lane fails new sends at once.
        drop(parked_reply);
        assert!(
            parked.await.is_err(),
            "the parked waiter errors, never hangs"
        );
        drop(receiver);
        assert!(
            sink.send_batch(std::slice::from_ref(&event()))
                .await
                .is_err(),
            "a closed lane fails new sends"
        );
    }

    // The host is deliberately process-global, so its construction semantics are
    // exercised in a child process where the singleton starts unset.
    #[test]
    fn process_host_constructs_once_for_the_process_identity() {
        const CHILD_ENV: &str = "AIPERF_TEST_PROCESS_HOST_SINGLE_CONSTRUCTION";
        const TEST_NAME: &str = concat!(
            module_path!(),
            "::",
            "process_host_constructs_once_for_the_process_identity"
        );
        if std::env::var_os(CHILD_ENV).is_none() {
            crate::distributed::test_isolation::run_isolated_child_test(
                TEST_NAME,
                CHILD_ENV,
                |_command| {},
            );
            return;
        }

        let bootstrap = || {
            std::sync::Arc::new(
                aiperf_core::protocol::controller::PrivateBootstrapMaterial::generate(
                    aiperf_core::protocol::controller::join::TrustMode::Token,
                    aiperf_core::protocol::controller::join::projection::LocalSecretSlots::default(
                    ),
                )
                .expect("worker bootstrap material"),
            )
        };
        // A dead controller coordinate: host construction never waits on connect.
        let coordinate = || "tcp://127.0.0.1:1".to_owned();
        let first = WorkerGroupHost::process(coordinate(), 0, bootstrap())
            .expect("first process host construction");
        let second = WorkerGroupHost::process(coordinate(), 0, bootstrap())
            .expect("the process identity reuses the constructed host");
        assert!(
            std::ptr::eq(first, second),
            "the process identity must share one constructed host"
        );
        // Registration must use the retained bootstrap coordinate even when
        // the ambient variable is absent or changed after host construction.
        for ambient in [None, Some("tcp://unrelated-host:9500")] {
            // SAFETY: this test runs in its own child process and no other
            // thread in that child reads this variable.
            unsafe {
                match ambient {
                    Some(value) => {
                        std::env::set_var(super::super::DISTRIBUTED_CONTROLLER_ADDR_ENV, value)
                    }
                    None => std::env::remove_var(super::super::DISTRIBUTED_CONTROLLER_ADDR_ENV),
                }
            }
            assert_eq!(first.coordinate(), coordinate());
            assert_eq!(
                super::super::registration_channel_authority(
                    None,
                    None,
                    Some(first.coordinate()),
                    Some(9711),
                ),
                Some("127.0.0.1:9711".to_owned()),
                "the bearer authority follows the connected host, not ambient environment"
            );
        }
        let conflict = WorkerGroupHost::process(coordinate(), 1, bootstrap());
        assert!(
            conflict.is_err(),
            "a different identity must not construct a second Velo host"
        );
    }
}
