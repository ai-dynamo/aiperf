// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Owned construction inputs for a paired record processor's reactor-local capture.

use anyhow::Context;
mod backlog;

use super::*;
use aiperf_core::model::metrics::captured::CapturedRecord;
use aiperf_results::metrics::MetricsAccumulator;
use anyhow::{Result, anyhow, bail, ensure};
use tokio::sync::{mpsc, oneshot};
use {
    crate::capture::accuracy::CapturedResponse,
    crate::capture::execute::prefix_cache::PrefixCacheTotals,
};
use {
    crate::kernel::output_worker::OutputReceipt, crate::kernel::output_worker::OutputWorkerHandle,
    crate::kernel::output_worker::PendingOutputDrain,
};
use {
    crate::kernel::selected_outputs::SelectedOutputCapture,
    crate::kernel::selected_outputs::SelectedOutputsWorkerInput,
};
use {
    aiperf_core::request_execution::dispatch::RequestReportDelivery,
    aiperf_core::request_execution::dispatch::RequestReportDestination,
    aiperf_core::request_execution::dispatch::RequestReportError,
};

/// The execution worker uses this same ordered intake for Issue then Report.
/// Coordinator dispositions do not consume bounded execution-credit capacity.
// Keep owned reports inline rather than allocate an extra box per transfer.
#[allow(clippy::large_enum_variant)]
pub enum ProcessorInput {
    Issue(super::super::capture::CaptureIssue),
    Report(RequestReportDelivery),
    Disposition(super::super::capture::RecordDisposition),
    Discard(Uuid),
    Abandon(oneshot::Sender<Result<()>>),
    Retained(Vec<(Uuid, RecordIngest)>),
    ResidualOutputs(Vec<CapturedRecord>),
    Seal(oneshot::Sender<Result<WorkerRecordOutcome>>),
    Abort,
    // `PanicForTest` and `BeforeSealForTest` are reachable from a downstream
    // crate's tests through `panic_for_test`/`gate_intake_for_test`, so they
    // carry the `test-support` gate too. `FailNextWriteForTest` has no
    // downstream constructor and stays test-only.
    #[cfg(any(test, feature = "test-util"))]
    PanicForTest,
    #[cfg(test)]
    FailNextWriteForTest,
    #[cfg(any(test, feature = "test-util"))]
    BeforeSealForTest(oneshot::Receiver<()>),
}

impl ProcessorInput {
    fn retained_payload_bytes(&self) -> usize {
        match self {
            Self::Issue(issue) => issue.retained_payload_bytes(),
            Self::Report(report) => report
                .result
                .as_ref()
                .map_or(0, |ready| ready.retained_bytes()),
            Self::Disposition(disposition) => disposition.retained_payload_bytes(),
            Self::Retained(records) => records.iter().fold(0usize, |sum, (_, ingest)| {
                sum.saturating_add(
                    aiperf_core::request_execution::measure::record_ingest_retained_bytes(ingest),
                )
            }),
            Self::ResidualOutputs(records) => records.iter().fold(0usize, |sum, record| {
                sum.saturating_add(std::mem::size_of_val(record))
                    .saturating_add(record.retained_payload_bytes())
            }),
            _ => 0,
        }
    }
}

pub struct ChargedInput {
    pub input: ProcessorInput,
    _charge: backlog::PayloadCharge,
}

/// Receiver loss must explicitly fail accepted deliveries, even when unwinding.
struct ProcessorIntake(mpsc::UnboundedReceiver<ChargedInput>);

impl Drop for ProcessorIntake {
    fn drop(&mut self) {
        self.0.close();
        while let Ok(message) = self.0.try_recv() {
            if let ProcessorInput::Report(report) = message.input {
                let _ = report.accepted.send(Err(RequestReportError::TaskPanicked));
            }
        }
    }
}

/// Every producer uses the same admission charge, including coordinator-owned
/// dispositions. Queue loss releases charges without requiring a receiver drain.
#[derive(Clone)]
pub struct ProcessorSender {
    sender: mpsc::UnboundedSender<ChargedInput>,
    backlog: Arc<backlog::Backlog>,
    total: Arc<backlog::Backlog>,
    name: Arc<str>,
}

impl ProcessorSender {
    #[cfg(test)]
    pub fn test_channel() -> (Self, mpsc::UnboundedReceiver<ChargedInput>) {
        let (sender, receiver) = mpsc::unbounded_channel();
        (
            Self {
                sender,
                backlog: Arc::new(backlog::Backlog::default()),
                total: Arc::new(backlog::Backlog::default()),
                name: Arc::from("test-records"),
            },
            receiver,
        )
    }

    // Preserve failed-send custody without an allocation on every admission.
    #[allow(clippy::result_large_err)]
    fn send(&self, input: ProcessorInput) -> Result<(), mpsc::error::SendError<ProcessorInput>> {
        let bytes = input.retained_payload_bytes();
        let Some(charge) = backlog::PayloadCharge::new(
            self.backlog.clone(),
            self.total.clone(),
            &self.name,
            bytes,
        ) else {
            return Err(mpsc::error::SendError(input));
        };
        self.sender
            .send(ChargedInput {
                input,
                _charge: charge,
            })
            .map_err(|error| mpsc::error::SendError(error.0.input))
    }
}

/// Capture-owned adapter keeps runtime messages out of the execution contract.
pub struct ProcessorReportDestination(pub ProcessorSender);

impl RequestReportDestination for ProcessorReportDestination {
    #[expect(
        clippy::unreachable,
        reason = "invariant: the value was constructed (or held under the lock) just above, so the returned variant is the one sent or stored"
    )]
    fn deliver(&self, delivery: RequestReportDelivery) -> Result<(), RequestReportDelivery> {
        self.0
            .send(ProcessorInput::Report(delivery))
            .map_err(|error| {
                // This call constructed the variant; failed send returns it unchanged.
                let ProcessorInput::Report(delivery) = error.0 else {
                    unreachable!("report destination returned a different message")
                };
                delivery
            })
    }

    fn transfer_records(&self, records: Vec<(Uuid, RecordIngest)>) -> Result<()> {
        self.0
            .send(ProcessorInput::Retained(records))
            .map_err(|_| anyhow!("record processor retained intake closed"))
    }
}

/// One owned envelope survives worker loss through the shared report lease.
/// The short lock only arbitrates ownership transfer; it never spans an await
/// or capture work, and no request payload is cloned.
pub struct ProcessorIssueCustody {
    uuid: Uuid,
    state: std::sync::Mutex<IssueCustodyState>,
    senders: Arc<[ProcessorSender]>,
}

// The custody object is already allocated behind Arc; boxing Held adds another
// allocation for every issue without shrinking the shared custody handle.
#[allow(clippy::large_enum_variant)]
enum IssueCustodyState {
    Held(super::super::capture::CaptureIssue),
    Forwarded(usize),
    Residual,
}

impl ProcessorIssueCustody {
    pub fn new(
        issue: super::super::capture::CaptureIssue,
        senders: Arc<[ProcessorSender]>,
    ) -> Self {
        Self {
            uuid: issue.identity().0,
            state: std::sync::Mutex::new(IssueCustodyState::Held(issue)),
            senders,
        }
    }

    /// Placement failure takes the original envelope back exactly once.
    #[expect(
        clippy::unreachable,
        reason = "invariant: the value was constructed (or held under the lock) just above, so the returned variant is the one sent or stored"
    )]
    pub fn take_residual(&self) -> Result<Option<super::super::capture::CaptureIssue>> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| anyhow!("issue custody poisoned"))?;
        if !matches!(*state, IssueCustodyState::Held(_)) {
            return Ok(None);
        }
        let IssueCustodyState::Held(issue) =
            std::mem::replace(&mut *state, IssueCustodyState::Residual)
        else {
            unreachable!("held issue custody changed while locked")
        };
        Ok(Some(issue))
    }
}

impl aiperf_core::request_execution::credit::CreditIssue for ProcessorIssueCustody {
    #[expect(
        clippy::unreachable,
        reason = "invariant: the value was constructed (or held under the lock) just above, so the returned variant is the one sent or stored"
    )]
    fn forward(&self, worker: usize) -> Result<()> {
        let sender = self
            .senders
            .get(worker)
            .context("issue worker index out of range")?;
        let mut state = self
            .state
            .lock()
            .map_err(|_| anyhow!("issue custody poisoned"))?;
        match &*state {
            IssueCustodyState::Forwarded(actual) => {
                ensure!(
                    *actual == worker,
                    "issue already forwarded to another worker"
                );
                return Ok(());
            }
            IssueCustodyState::Residual => bail!("issue already returned to residual owner"),
            IssueCustodyState::Held(_) => {}
        }
        let IssueCustodyState::Held(issue) =
            std::mem::replace(&mut *state, IssueCustodyState::Forwarded(worker))
        else {
            unreachable!("held issue custody changed while locked")
        };
        if let Err(error) = sender.send(ProcessorInput::Issue(issue)) {
            let ProcessorInput::Issue(issue) = error.0 else {
                unreachable!("issue intake returned a different message")
            };
            *state = IssueCustodyState::Held(issue);
            bail!("record processor issue intake closed");
        }
        Ok(())
    }
}

/// Only an explicit seal produces this complete owned result.
pub struct WorkerRecordOutcome {
    pub records: crate::capture::execute::capture_service::processors::ShardRecords,
    pub summary_errors: Vec<super::error_order::ErrorSummaryRecord>,
    pub prefix_cache_totals: super::super::prefix_cache::PrefixCacheTotals,
    pub selected: Option<PendingOutputDrain>,
    pub native: Option<OutputReceipt>,
    pub accuracy_metadata: HashMap<Uuid, crate::capture::accuracy::AccuracyRequestMetadata>,
    pub payload_high_water_bytes: usize,
    pub run_payload_high_water_bytes: usize,
}

/// Thread custody stays with the executor, which joins execution workers first.
pub struct RecordProcessorThread {
    pub sender: ProcessorSender,
    pub thread: std::thread::JoinHandle<Result<()>>,
}

impl RecordProcessorThread {
    #[cfg(test)]
    pub fn spawn(name: String, recipe: WorkerCaptureRecipe) -> Result<Self> {
        Self::spawn_with_backlog(name, recipe, Arc::new(backlog::Backlog::default()))
    }

    fn spawn_with_backlog(
        name: String,
        recipe: WorkerCaptureRecipe,
        total: Arc<backlog::Backlog>,
    ) -> Result<Self> {
        let (sender, receiver) = mpsc::unbounded_channel();
        let sender = ProcessorSender {
            sender,
            backlog: Arc::new(backlog::Backlog::default()),
            total,
            name: Arc::from(name.as_str()),
        };
        let (started, startup) = std::sync::mpsc::sync_channel(1);
        let output = recipe.output.clone();
        let backlog = sender.backlog.clone();
        let total = sender.total.clone();
        #[cfg(any(test, feature = "test-util"))]
        let inventory = crate::kernel::thread_inventory::current();
        #[cfg(feature = "test-util")]
        let fails_first_write = take_record_processor_write_failure();
        let thread = std::thread::Builder::new()
            .name(name.clone())
            .spawn(move || {
                #[cfg(any(test, feature = "test-util"))]
                if let Some(inventory) = &inventory {
                    inventory.started(crate::kernel::thread_inventory::ThreadRole::RecordProcessor);
                }
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let runtime = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()?;
                    tokio::task::LocalSet::new().block_on(&runtime, async move {
                        let owner = recipe.build()?;
                        #[cfg(feature = "test-util")]
                        if fails_first_write {
                            owner.output.fail_next_write_for_test();
                        }
                        started
                            .send(())
                            .map_err(|_| anyhow!("record processor startup owner closed"))?;
                        owner.run(receiver, backlog, total).await
                    })
                }))
                .unwrap_or_else(|_| Err(anyhow!("record processor thread panicked")))
                .with_context(|| format!("record processor {name}"));
                if let Err(error) = &result {
                    output.fail_processor(format!("{error:#}"));
                }
                result
            })?;
        if startup.recv().is_err() {
            #[cfg(any(test, feature = "test-util"))]
            let id = thread.thread().id();
            let result = match thread.join() {
                Ok(Err(error)) => Err(error),
                _ => Err(anyhow!("record processor exited during startup")),
            };
            #[cfg(any(test, feature = "test-util"))]
            crate::kernel::thread_inventory::joined(id);
            return result;
        }
        Ok(Self { sender, thread })
    }
}

/// One index space owns processor startup, issue routing and report destinations.
/// After startup, the execution owner must join its workers before calling `join`
/// or dropping this set; sealed outcomes alone do not release thread custody.
/// Partial startup rolls back processors before any report destinations are installed.
pub struct ProcessorSet {
    threads: Vec<RecordProcessorThread>,
    senders: Arc<[ProcessorSender]>,
    has_sealed: Cell<bool>,
}

impl ProcessorSet {
    pub fn spawn(recipes: Vec<(String, WorkerCaptureRecipe)>) -> Result<Self> {
        ensure!(!recipes.is_empty(), "record processor set is empty");
        let mut owner = Self {
            threads: Vec::with_capacity(recipes.len()),
            senders: Arc::from([]),
            has_sealed: Cell::new(false),
        };
        let total = Arc::new(backlog::Backlog::default());
        for (name, recipe) in recipes {
            owner
                .threads
                .push(RecordProcessorThread::spawn_with_backlog(
                    name,
                    recipe,
                    total.clone(),
                )?);
        }
        owner.senders = owner
            .threads
            .iter()
            .map(|thread| thread.sender.clone())
            .collect::<Vec<_>>()
            .into();
        Ok(owner)
    }

    #[cfg(test)]
    pub fn pending_payload_bytes(&self, worker: usize) -> (usize, usize) {
        (
            self.senders[worker].backlog.bytes(),
            self.senders[worker].total.bytes(),
        )
    }

    pub fn destinations(&self) -> Vec<Arc<dyn RequestReportDestination>> {
        self.senders
            .iter()
            .map(|sender| {
                Arc::new(ProcessorReportDestination(sender.clone()))
                    as Arc<dyn RequestReportDestination>
            })
            .collect()
    }

    pub fn issue(
        &self,
        issue: super::super::capture::CaptureIssue,
    ) -> Result<Arc<ProcessorIssueCustody>> {
        ensure!(!self.has_sealed.get(), "record processor set is sealed");
        Ok(Arc::new(ProcessorIssueCustody::new(
            issue,
            self.senders.clone(),
        )))
    }

    /// Route a terminal decision only after the execution worker forwarded Issue.
    /// A never-forwarded issue remains in custody for the coordinator's residual
    /// owner; it must not acquire an orphan processor disposition.
    pub fn disposition(
        &self,
        custody: &ProcessorIssueCustody,
        disposition: super::super::capture::RecordDisposition,
    ) -> Result<Option<super::super::capture::RecordDisposition>> {
        ensure!(!self.has_sealed.get(), "record processor set is sealed");
        ensure!(
            Arc::ptr_eq(&self.senders, &custody.senders),
            "issue belongs to another processor set"
        );
        ensure!(
            custody.uuid == disposition.credit.turn_uuid,
            "disposition differs from issue custody identity"
        );
        let state = custody
            .state
            .lock()
            .map_err(|_| anyhow!("issue custody poisoned"))?;
        match *state {
            IssueCustodyState::Forwarded(worker) => {
                self.senders[worker]
                    .send(ProcessorInput::Disposition(disposition))
                    .map_err(|_| anyhow!("record processor disposition intake closed"))?;
                Ok(None)
            }
            IssueCustodyState::Held(_) => Ok(Some(disposition)),
            IssueCustodyState::Residual => bail!("issue already returned to residual owner"),
        }
    }

    pub fn discard(&self, custody: &ProcessorIssueCustody, uuid: Uuid) -> Result<bool> {
        ensure!(!self.has_sealed.get(), "record processor set is sealed");
        ensure!(
            Arc::ptr_eq(&self.senders, &custody.senders),
            "issue belongs to another processor set"
        );
        ensure!(
            custody.uuid == uuid,
            "discard differs from issue custody identity"
        );
        let state = custody
            .state
            .lock()
            .map_err(|_| anyhow!("issue custody poisoned"))?;
        match *state {
            IssueCustodyState::Forwarded(worker) => {
                self.senders[worker]
                    .send(ProcessorInput::Discard(uuid))
                    .map_err(|_| anyhow!("record processor discard intake closed"))?;
                Ok(true)
            }
            IssueCustodyState::Held(_) => Ok(false),
            IssueCustodyState::Residual => bail!("issue already returned to residual owner"),
        }
    }

    /// Residual capture keeps measurement and identity ownership. Its finalized
    /// fallback rows borrow the first processor's existing artifact owners only.
    pub fn residual_outputs(&self, records: Vec<CapturedRecord>) -> Result<()> {
        ensure!(!self.has_sealed.get(), "record processor set is sealed");
        self.senders[0]
            .send(ProcessorInput::ResidualOutputs(records))
            .map_err(|_| anyhow!("record processor residual output intake closed"))
    }

    /// Barrier behind prior dispositions, before the execution report seal.
    pub fn begin_abandon(
        &self,
    ) -> Result<impl std::future::Future<Output = Result<()>> + Send + 'static> {
        ensure!(!self.has_sealed.get(), "record processor set is sealed");
        let mut waits = Vec::new();
        let mut errors = Vec::new();
        for (worker, sender) in self.senders.iter().enumerate() {
            let (reply, wait) = oneshot::channel();
            if sender.send(ProcessorInput::Abandon(reply)).is_err() {
                errors.push(format!("worker {worker} abandonment intake closed"));
            } else {
                waits.push((worker, wait));
            }
        }
        Ok(async move {
            for (worker, wait) in waits {
                match wait.await {
                    Ok(Ok(())) => {}
                    Ok(Err(error)) => errors.push(format!("worker {worker}: {error:#}")),
                    Err(_) => errors.push(format!("worker {worker} abandonment receipt closed")),
                }
            }
            ensure!(
                errors.is_empty(),
                "record processor abandonment failed: {}",
                errors.join("; ")
            );
            Ok(())
        })
    }

    #[cfg(test)]
    pub async fn abandon(&self) -> Result<()> {
        self.begin_abandon()?.await
    }

    /// Send all barriers before awaiting any, so one failed owner cannot strand
    /// another processor's close or selected-output custody.
    pub fn begin_seal(
        &self,
    ) -> Result<impl std::future::Future<Output = Result<Vec<WorkerRecordOutcome>>> + Send + 'static>
    {
        ensure!(
            !self.has_sealed.replace(true),
            "record processor set already sealed"
        );
        let mut waits = Vec::with_capacity(self.senders.len());
        let mut errors = Vec::new();
        for (worker, sender) in self.senders.iter().enumerate() {
            let (reply, wait) = oneshot::channel();
            if sender.send(ProcessorInput::Seal(reply)).is_err() {
                errors.push(format!("worker {worker} seal intake closed"));
            } else {
                waits.push((worker, wait));
            }
        }
        let total = self.senders[0].total.clone();
        Ok(async move {
            let mut outcomes = Vec::with_capacity(waits.len());
            for (worker, wait) in waits {
                match wait.await {
                    Ok(Ok(outcome)) => outcomes.push(outcome),
                    Ok(Err(error)) => errors.push(format!("worker {worker}: {error:#}")),
                    Err(_) => errors.push(format!("worker {worker} seal receipt closed")),
                }
            }
            if !errors.is_empty() {
                // A failed run cannot publish sibling spools, but every admitted
                // selected owner must still leave the pending census through drain.
                for outcome in outcomes {
                    if let Some(pending) = outcome.selected {
                        // The original run latch already explains failure; drain may
                        // return that same cause even after successful reconciliation.
                        let _ = pending.drain().await;
                    }
                }
                bail!("record processor seal failed: {}", errors.join("; "));
            }
            // Admission stops before sealing. Defensively publish one run-wide
            // sample after every processor seals instead of exposing independently
            // sampled copies of the shared diagnostic.
            let run_high_water = total.high_water_bytes();
            for outcome in &mut outcomes {
                outcome.run_payload_high_water_bytes = run_high_water;
            }
            Ok(outcomes)
        })
    }

    /// Hold one worker's intake before its seal until the returned sender fires.
    ///
    /// A `test-support` hook, gated with the rest of this crate's fixture
    /// surface; it is `pub` rather than `pub(crate)` because the feature exists
    /// precisely so a downstream crate's tests can reach it.
    #[cfg(any(test, feature = "test-util"))]
    #[expect(
        clippy::unwrap_used,
        reason = "test-util fixture: a failure here aborts the calling test"
    )]
    pub fn gate_intake_for_test(&self, worker: usize) -> oneshot::Sender<()> {
        let (release, gate) = oneshot::channel();
        self.senders[worker]
            .send(ProcessorInput::BeforeSealForTest(gate))
            .ok()
            .unwrap();
        release
    }

    /// Panic one worker's record processor thread.
    ///
    /// A `test-support` hook, gated with the rest of this crate's fixture
    /// surface; it is `pub` rather than `pub(crate)` because the feature exists
    /// precisely so a downstream crate's tests can reach it.
    #[cfg(any(test, feature = "test-util"))]
    #[expect(
        clippy::unwrap_used,
        reason = "test-util fixture: a failure here aborts the calling test"
    )]
    pub fn panic_for_test(&self, worker: usize) {
        self.senders[worker]
            .send(ProcessorInput::PanicForTest)
            .ok()
            .unwrap();
    }

    /// Seal every worker and collect their outcomes.
    ///
    /// A `test-support` hook, gated with the rest of this crate's fixture
    /// surface; it is `pub` rather than `pub(crate)` because the feature exists
    /// precisely so a downstream crate's tests can reach it.
    #[cfg(any(test, feature = "test-util"))]
    pub async fn seal(&mut self) -> Result<Vec<WorkerRecordOutcome>> {
        self.begin_seal()?.await
    }

    /// Call only after the paired execution workers have joined. On failure,
    /// settle every remaining processor instead of returning at the first join.
    pub fn join(mut self) -> Result<()> {
        self.join_all()
    }

    fn join_all(&mut self) -> Result<()> {
        for thread in &self.threads {
            let _ = thread.sender.send(ProcessorInput::Abort);
        }
        let mut errors = Vec::new();
        for (worker, thread) in self.threads.drain(..).enumerate() {
            #[cfg(any(test, feature = "test-util"))]
            let id = thread.thread.thread().id();
            match thread.thread.join() {
                Ok(Ok(())) => {}
                Ok(Err(error)) => errors.push(format!("worker {worker}: {error:#}")),
                Err(_) => errors.push(format!("worker {worker} join panicked")),
            }
            #[cfg(any(test, feature = "test-util"))]
            crate::kernel::thread_inventory::joined(id);
        }
        ensure!(
            errors.is_empty(),
            "record processor join failed: {}",
            errors.join("; ")
        );
        Ok(())
    }
}

impl Drop for ProcessorSet {
    fn drop(&mut self) {
        // Normal shutdown awaits join() off-reactor. This emergency fallback
        // must finish before the caller can shut down the outer writer or remove
        // shard scratch. An unawaited blocking task would lose that ordering;
        // Drop cannot return a receipt for its caller to await. Partial startup
        // and unwinding therefore retain synchronous join custody here.
        // Each thread records its own failure in the shared run latch.
        let _ = self.join_all();
    }
}

/// No clock, issuance ledger, dispatcher or reactor-local capture crosses threads.
/// Paths already identify this processor's native shard; selected scratch retains
/// the run's rooted authority independently of those paths.
pub struct WorkerCaptureRecipe {
    pub anchor: RealClockAnchor,
    pub origin_ns: i64,
    pub metrics_config: MetricsConfig,
    pub policy: RunCapturePolicy,
    pub lane_paths: RecordLanePaths,
    pub output: OutputWorkerHandle,
    pub selected: Option<SelectedOutputsWorkerInput>,
    pub profile_contract: aiperf_core::model::report::profile_contract::ProfileArtifactContract,
    pub worker_label: Arc<str>,
    pub prefix_cache_lookup: Option<Arc<PrefixCacheLookup>>,
    pub live: Option<ProcessorLiveRecipe>,
    pub accuracy_associations: Option<Arc<[ProblemAssociation]>>,
    pub forwarded: Option<(
        mpsc::UnboundedSender<super::super::live_fanout::ForwardedRecord>,
        super::super::live_fanout::Demand,
    )>,
}

/// Send-owned inputs for the aggregate handle constructed on its processor thread.
pub struct ProcessorLiveRecipe {
    pub worker: usize,
    pub interval: std::time::Duration,
    pub sender: mpsc::UnboundedSender<super::super::sharded_live::ShardLiveUpdate>,
    pub capabilities: aiperf_core::model::metrics::capabilities::Capabilities,
    pub presentation_metrics: Option<MetricsConfig>,
}

/// Constructed and destroyed only on the processor's own runtime and LocalSet.
pub struct WorkerCapture {
    pub capture: Rc<RunCapture>,
    selected: Option<Rc<SelectedOutputCapture>>,
    output: OutputWorkerHandle,
    fanout: Option<Rc<super::super::live_fanout::LiveFanout>>,
    has_closed: Cell<bool>,
    accuracy: Option<Rc<AccuracyRecordProcessor>>,
}

impl WorkerCaptureRecipe {
    pub fn build(self) -> Result<WorkerCapture> {
        let output = self.output.inline_writer();
        let selected = match self
            .selected
            .map(|input| input.prepare_on(output.clone()))
            .transpose()
        {
            Ok(selected) => selected,
            Err(error) => {
                let _ = output.finish_inline_writer();
                return Err(error);
            }
        };
        let is_exact_fold = matches!(
            self.policy.capture_mode(&self.metrics_config.storage_mode),
            CaptureMode::ExactFold
        );
        let captures_outputs =
            is_exact_fold && selected.is_none() && self.lane_paths.outputs.is_some();
        let lane = self.lane_paths.open(
            is_exact_fold,
            selected.is_some(),
            &self.metrics_config,
            self.profile_contract,
            Some(&output),
        );
        let lane = match lane {
            Ok(lane) => lane,
            Err(error) => {
                if let Some(selected) = &selected {
                    selected.abort();
                    // Inline close resolves immediately; dropping its drain still
                    // settles failed selected custody under the run-wide latch.
                    if let Ok(pending) = selected.close_shard() {
                        drop(pending);
                    }
                }
                let _ = output.finish_inline_writer();
                return Err(error);
            }
        };
        let clock = RealClock::from_anchor(self.anchor);
        let mut fanout = self.forwarded.map(|(sender, demand)| {
            super::super::live_fanout::LiveFanout::forwarding(
                sender,
                demand,
                clock.clone(),
                self.origin_ns,
            )
        });
        if let Some(live) = self.live {
            let handle = super::super::sharded_live::ShardLiveHandle::new(
                live.worker,
                clock.clone(),
                live.interval,
                self.origin_ns,
                live.sender,
                live.capabilities,
                live.presentation_metrics,
            )
            .with_absolute_ordinals();
            // Idle processors still establish full live coverage before the
            // first display tick; waiting for a record would hide every shard.
            handle.flush();
            fanout = Some(
                fanout
                    .unwrap_or_else(|| {
                        super::super::live_fanout::LiveFanout::new(
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            clock.clone(),
                            self.origin_ns,
                        )
                    })
                    .with_shard_live(handle),
            );
        }
        let fanout = fanout.map(Rc::new);
        let capture = Rc::new(
            RunCapture::from_policy(
                clock,
                self.origin_ns,
                self.metrics_config,
                self.policy,
                Rc::new(aiperf_core::model::distributed::DirectIssuanceAuthority::new()),
                HashMap::new(),
            )
            .with_prefix_cache_lookup(self.prefix_cache_lookup)
            .with_record_lane(lane)
            .with_selected_outputs(selected.clone())
            .with_worker_label(Some(self.worker_label))
            .with_outputs_capture(captures_outputs),
        );
        capture.track_summary_errors();
        let accuracy = self
            .accuracy_associations
            .map(|associations| Rc::new(AccuracyRecordProcessor::new(associations)));
        if let Some(accuracy) = &accuracy {
            capture.attach_accuracy_processor(accuracy.clone());
        }
        Ok(WorkerCapture {
            capture,
            accuracy,
            selected,
            output,
            fanout,
            has_closed: Cell::new(false),
        })
    }
}

impl Drop for WorkerCapture {
    fn drop(&mut self) {
        if !self.has_closed.replace(true) {
            self.output.fail_processor(if std::thread::panicking() {
                "record processor thread panicked"
            } else {
                "capture owner exited without an explicit close"
            });
            // Unexpected exit revokes the run before closing local owners. Inline
            // cleanup requires no surviving Tokio task and never publishes.
            if let Some(selected) = &self.selected {
                selected.abort();
                if let Ok(pending) = selected.close_shard() {
                    drop(pending);
                }
            }
            if let Ok(Some(pending)) = self.capture.close_record_lane() {
                drop(pending);
            }
            let _ = self.output.finish_inline_writer();
        }
    }
}

impl WorkerCapture {
    async fn run(
        self,
        receiver: mpsc::UnboundedReceiver<ChargedInput>,
        backlog: Arc<backlog::Backlog>,
        total: Arc<backlog::Backlog>,
    ) -> Result<()> {
        let mut receiver = ProcessorIntake(receiver);
        let mut issues = HashMap::new();
        let mut ordinals = std::collections::HashSet::new();
        let mut retained = None;
        let mut residual_outputs = false;
        let mut failure = None;
        let mut pending_charges: HashMap<Uuid, Vec<backlog::PayloadCharge>> = HashMap::new();
        let mut retained_charge = None;
        while let Some(ChargedInput {
            input,
            _charge: charge,
        }) = receiver.0.recv().await
        {
            let identity = match &input {
                ProcessorInput::Issue(issue) => Some(issue.identity().0),
                ProcessorInput::Report(report) => Some(report.uuid),
                ProcessorInput::Disposition(disposition) => Some(disposition.credit.turn_uuid),
                ProcessorInput::Discard(uuid) => Some(*uuid),
                _ => None,
            };
            if let Some(uuid) = identity {
                pending_charges.entry(uuid).or_default().push(charge);
            } else if matches!(&input, ProcessorInput::Retained(_)) {
                retained_charge = Some(charge);
            }
            let result = match input {
                #[cfg(any(test, feature = "test-util"))]
                #[expect(clippy::panic, reason = "test-util fault injection")]
                ProcessorInput::PanicForTest => panic!("injected record processor panic"),
                #[cfg(test)]
                ProcessorInput::FailNextWriteForTest => {
                    self.output.fail_next_write_for_test();
                    Ok(())
                }
                #[cfg(any(test, feature = "test-util"))]
                ProcessorInput::BeforeSealForTest(gate) => {
                    let _ = gate.await;
                    Ok(())
                }
                ProcessorInput::Abort => {
                    self.abort().await;
                    bail!("record processor aborted without a seal");
                }
                ProcessorInput::Issue(issue) => {
                    let (uuid, ordinal) = issue.identity();
                    if issues.contains_key(&uuid)
                        || ordinal.is_some_and(|slot| ordinals.contains(&slot))
                    {
                        Err(anyhow!("duplicate processor issue identity"))
                    } else {
                        self.capture.admit_processor(issue).map(|()| {
                            issues.insert(uuid, false);
                            ordinals.extend(ordinal);
                        })
                    }
                }
                ProcessorInput::Report(report) => self.capture.accept_report(report),
                ProcessorInput::Disposition(disposition) => {
                    let uuid = disposition.credit.turn_uuid;
                    if issues
                        .get_mut(&uuid)
                        .is_none_or(|settled| std::mem::replace(settled, true))
                    {
                        Err(anyhow!("record disposition lacks a unique processor issue"))
                    } else {
                        self.capture
                            .accept_disposition(disposition, self.fanout.clone())
                    }
                }
                ProcessorInput::Discard(uuid) => {
                    if issues
                        .get_mut(&uuid)
                        .is_none_or(|settled| std::mem::replace(settled, true))
                    {
                        Err(anyhow!("record discard lacks a unique processor issue"))
                    } else {
                        self.capture.discard(uuid);
                        Ok(())
                    }
                }
                ProcessorInput::Abandon(reply) => {
                    let result = self.capture.abandon_unjoined_reports();
                    if let Err(error) = &result {
                        failure.get_or_insert_with(|| error.to_string());
                    }
                    let _ = reply.send(result);
                    Ok(())
                }
                ProcessorInput::Retained(records) => {
                    if retained.is_some() || self.capture.folds_records() {
                        Err(anyhow!("invalid retained observer transfer"))
                    } else {
                        let mut transferred =
                            std::collections::HashSet::with_capacity(records.len());
                        if records.iter().any(|(uuid, _)| {
                            !issues.contains_key(uuid) || !transferred.insert(*uuid)
                        }) {
                            Err(anyhow!(
                                "retained observer transfer has an unknown or duplicate issue"
                            ))
                        } else {
                            retained = Some(records);
                            Ok(())
                        }
                    }
                }
                ProcessorInput::ResidualOutputs(records) => {
                    if std::mem::replace(&mut residual_outputs, true) {
                        Err(anyhow!("residual outputs already transferred"))
                    } else {
                        let mut identities = std::collections::HashSet::new();
                        if records.iter().any(|record| {
                            issues.contains_key(&record.uuid)
                                || !identities.insert(record.uuid)
                                || record.ingest.worker_id.is_some()
                                || !record.ingest.synthesized_pre_transport
                        }) {
                            Err(anyhow!("invalid residual output identity"))
                        } else {
                            self.write_residual_outputs(records)
                        }
                    }
                }
                ProcessorInput::Seal(reply) => {
                    let result = async {
                        ensure!(
                            failure.is_none(),
                            "record processor failed: {}",
                            failure.as_deref().unwrap_or_default()
                        );
                        ensure!(
                            issues.values().all(|settled| *settled),
                            "record processor has unsettled issue identities"
                        );
                        ensure!(
                            self.capture.report_slots.borrow().is_empty(),
                            "record processor has unacknowledged reports"
                        );
                        let records = if self.capture.folds_records() {
                            let (accumulator, errored) = self.capture.take_streamed();
                            crate::capture::execute::capture_service::processors::ShardRecords::Folded {
                                accumulator: Box::new(accumulator),
                                errored,
                            }
                        } else {
                            crate::capture::execute::capture_service::processors::ShardRecords::Retained(
                                self.capture.finish(
                                    &HashMap::new(),
                                    retained.take().context(
                                        "retained processor lacks sealed observer transfer",
                                    )?,
                                )?,
                            )
                        };
                        let prefix_cache_totals = match &records {
                            crate::capture::execute::capture_service::processors::ShardRecords::Retained(
                                records,
                            ) => self.capture.prefix_cache_totals(records)?,
                            crate::capture::execute::capture_service::processors::ShardRecords::Folded {
                                ..
                            } => self.capture.prefix_cache_totals(&[])?,
                        };
                        if let Some(fanout) = &self.fanout {
                            fanout.flush_records();
                        }
                        let (native, selected) = self.close().await?;
                        Ok(WorkerRecordOutcome {
                            summary_errors: self.capture.take_summary_errors(),
                            records,
                            prefix_cache_totals,
                            selected,
                            native,
                            payload_high_water_bytes: backlog.high_water_bytes(),
                            run_payload_high_water_bytes: total.high_water_bytes(),
                            accuracy_metadata: self
                                .accuracy
                                .as_ref()
                                .map(|accuracy| accuracy.take_request_metadata())
                                .unwrap_or_default(),
                        })
                    }
                    .await;
                    let is_ok = result.is_ok();
                    if let Err(error) = &result {
                        self.output.fail_processor(error.to_string());
                        self.abort().await;
                    }
                    reply
                        .send(result)
                        .map_err(|_| anyhow!("record processor sealed outcome owner closed"))?;
                    ensure!(is_ok, "record processor seal failed");
                    return Ok(());
                }
            };
            if let Some(uuid) = identity
                && issues.get(&uuid) == Some(&true)
                && !self.capture.report_slots.borrow().contains_key(&uuid)
            {
                pending_charges.remove(&uuid);
            }
            if let Err(error) = result {
                self.output.fail_processor(error.to_string());
                failure.get_or_insert_with(|| error.to_string());
            }
        }
        drop(retained_charge);
        self.abort().await;
        bail!("record processor intake closed without an explicit seal")
    }

    /// These rows were already folded and published by the residual capture.
    /// Artifact acceptance must not feed this processor's metrics or live state.
    fn write_residual_outputs(&self, records: Vec<CapturedRecord>) -> Result<()> {
        for mut record in records {
            if let Some(selected) = &self.selected {
                selected
                    .submit(&mut record)
                    .map_err(|rejected| rejected.failure)?;
            }
            if let Some(lane) = &self.capture.record_lane {
                lane.submit(record, None)
                    .map_err(|rejected| rejected.failure)?;
            }
        }
        Ok(())
    }

    /// Expected failure paths still await local selected-owner settlement. Drop
    /// remains a last-resort panic guard, not the ordinary drain mechanism.
    async fn abort(&self) {
        self.output
            .fail_processor("record processor aborted without a successful seal");
        if self.has_closed.get() {
            return;
        }
        if let Some(selected) = &self.selected {
            selected.abort();
        }
        if let Ok((_, Some(pending))) = self.close().await {
            let _ = pending.drain().await;
        }
    }

    /// Close every local owner even when an earlier drain failed. Selected
    /// publication remains coordinator-owned; its pending capability survives
    /// local writer shutdown and must be reconciled in the run census.
    pub async fn close(&self) -> Result<(Option<OutputReceipt>, Option<PendingOutputDrain>)> {
        ensure!(
            !self.has_closed.replace(true),
            "record processor writer already closed"
        );
        let native = self.capture.finish_record_lane().await;
        let selected = self
            .selected
            .as_ref()
            .map(|owner| owner.close_shard())
            .transpose();
        let stopped = self.output.finish_inline_writer();
        let selected = selected?;
        let native = match native.and_then(|native| stopped.map(|()| native).map_err(Into::into)) {
            Ok(native) => native,
            Err(error) => {
                if let Some(pending) = selected {
                    let _ = pending.drain().await;
                }
                return Err(error);
            }
        };
        Ok((native, selected))
    }
}

#[cfg(test)]
mod tests;

/// A worker thread's finished records: kept exactly (retained for the report
/// ingest + per-record artifacts) or folded into a bounded per-shard accumulator and
/// dropped (sketch or exact-fold). Folded storage uses
/// O(shards × accumulator) memory independently of record count.
pub enum ShardRecords {
    /// Exact mode: every record retained, each stamped with its global two-level
    /// dispatch ordinal. The report tail ingests them and per-record artifacts read
    /// them.
    Retained(Vec<CapturedRecord>),
    /// Fold-and-drop mode (sketch OR exact-fold): records streamed into this
    /// shard's bounded accumulator and dropped; only errored records survive for the
    /// report's error grouping. Shards merge accumulator-to-accumulator, never by
    /// concatenating records — sketch merges a t-digest partition in pinned shard
    /// order (approximately associative across orders), exact-
    /// fold concatenates the shard's dense LOCAL-ordinal store through `append_store`.
    Folded {
        accumulator: Box<MetricsAccumulator>,
        errored: Vec<CapturedRecord>,
    },
}

impl Default for ShardRecords {
    fn default() -> Self {
        crate::capture::execute::capture_service::processors::ShardRecords::Retained(Vec::new())
    }
}

impl ShardRecords {
    /// Merge centralized processor partitions at their assigned absolute slots.
    /// The caller supplies worker-index order, including for approximate sketches.
    pub fn absorb_processors(&mut self, others: Vec<ShardRecords>) -> Result<()> {
        if others.is_empty() {
            return Ok(());
        }
        if let crate::capture::execute::capture_service::processors::ShardRecords::Retained(left) =
            self
        {
            let mut ordinals = std::collections::HashSet::new();
            // Validate the complete set before moving any row into the destination.
            for partition in
                std::iter::once(left.as_slice()).chain(others.iter().filter_map(|partition| {
                    match partition {
                crate::capture::execute::capture_service::processors::ShardRecords::Retained(
                    rows,
                ) => Some(rows.as_slice()),
                _ => None,
            }
                }))
            {
                for record in partition {
                    let ordinal = record
                        .ingest
                        .request_index
                        .context("processor record lacks assigned ordinal")?;
                    ensure!(
                        ordinals.insert(ordinal),
                        "overlapping retained processor ordinal {ordinal}"
                    );
                }
            }
            ensure!(
                others.iter().all(|partition| matches!(
                    partition,
                    crate::capture::execute::capture_service::processors::ShardRecords::Retained(_)
                )),
                "centralized processors disagree on record retention mode"
            );
            for partition in others {
                if let crate::capture::execute::capture_service::processors::ShardRecords::Retained(rows) =
                    partition
                {
                    left.extend(rows);
                }
            }
            left.sort_by_key(|record| record.ingest.request_index);
            return Ok(());
        }
        for other in others {
            self.absorb_processor_fold(other)?;
        }
        if let crate::capture::execute::capture_service::processors::ShardRecords::Folded {
            errored,
            ..
        } = self
        {
            errored.sort_by_key(|record| record.ingest.request_index);
        }
        Ok(())
    }

    fn absorb_processor_fold(&mut self, other: ShardRecords) -> Result<()> {
        match (self, other) {
            (
                crate::capture::execute::capture_service::processors::ShardRecords::Folded {
                    accumulator: left,
                    errored: left_errors,
                },
                crate::capture::execute::capture_service::processors::ShardRecords::Folded {
                    accumulator: right,
                    errored: right_errors,
                },
            ) => {
                if left.column_store().sketch().is_some() {
                    left.merge(&right)?;
                } else {
                    left.merge_ordinals(&right)?;
                }
                left_errors.extend(right_errors);
            }
            _ => bail!("centralized processors disagree on record retention mode"),
        }
        Ok(())
    }

    /// Merge another shard's records into this one: concatenate retained records, or
    /// merge folded accumulators (append-only) + concatenate their errored records.
    /// Every shard runs the same storage mode, so the variants always match.
    pub fn absorb(&mut self, other: ShardRecords) -> Result<()> {
        match (self, other) {
            (
                crate::capture::execute::capture_service::processors::ShardRecords::Retained(a),
                crate::capture::execute::capture_service::processors::ShardRecords::Retained(b),
            ) => a.extend(b),
            (
                crate::capture::execute::capture_service::processors::ShardRecords::Folded {
                    accumulator: a,
                    errored: ea,
                },
                crate::capture::execute::capture_service::processors::ShardRecords::Folded {
                    accumulator: b,
                    errored: eb,
                },
            ) => {
                a.merge(&b).map_err(|error| {
                    anyhow!("merging sharded fold-and-drop partitions: {error}")
                })?;
                ea.extend(eb);
            }
            _ => bail!(
                "sharded scheduled shards disagree on storage mode (retained vs folded) — \
                 every shard must run the same metrics storage mode"
            ),
        }
        Ok(())
    }
}

#[cfg(feature = "test-util")]
thread_local! {
    static FAIL_PROCESSOR_WRITE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(feature = "test-util")]
/// Fail the first write of the next actual record processor started in this scope.
/// Only test-support builds contain this typed, in-process fault boundary.
pub fn with_record_processor_write_failure<T>(operation: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            FAIL_PROCESSOR_WRITE.with(|armed| armed.set(self.0));
        }
    }
    let previous = FAIL_PROCESSOR_WRITE.with(|armed| armed.replace(true));
    let _restore = Restore(previous);
    operation()
}

#[cfg(feature = "test-util")]
pub fn take_record_processor_write_failure() -> bool {
    FAIL_PROCESSOR_WRITE.with(|armed| armed.replace(false))
}

/// One worker thread's finished records plus the phase facts the once-per-worker-group
/// report tail folds across threads. `Send` so it crosses the worker join.
#[derive(Default)]
pub struct ScheduledShardOutcome {
    /// This thread's records — retained (retain path) or folded-and-dropped (sketch
    /// or exact-fold).
    pub records: ShardRecords,
    /// One synchronously closed selected owner per admitted pipeline. Census
    /// precedes all coordinator drain/intake awaits; pending capabilities are O(W).
    pub selected_outputs: Vec<crate::kernel::output_worker::PendingOutputDrain>,
    /// Actual native flush/footer receipts, completed before this shard returns.
    pub native_output_receipts: Vec<crate::kernel::output_worker::OutputReceipt>,
    /// Settled source-block totals, merged once independently of record retention.
    pub prefix_cache_totals: PrefixCacheTotals,
    /// This thread's static-accuracy terminal captures (empty for a non-accuracy
    /// run). Disjoint across shards (each stamps globally-unique dispatch
    /// sequences), so the coordinator concatenates them and grades once.
    pub accuracy_captures: Vec<CapturedResponse>,
    /// Whether any of this thread's phases was externally cancelled.
    pub was_cancelled: bool,
    /// Whether this placement paused request admission at its report-tail
    /// budget. Merged into the run artifact so recorder-conditioned throughput
    /// is distinguishable after the worker exits.
    pub report_tail_throttled: bool,
    /// Whether this thread ran a warmup phase (gates the warmup metrics export).
    pub has_warmup: bool,
    /// Each phase's lifecycle window, for the phase-bounded summaries.
    pub phase_windows: Vec<crate::kernel::phase_window::PhaseWindowFact>,
    /// Per-execution-phase branch counters, summed with other shards at merge.
    pub branch_stats: crate::capture::execute::branch_stats::PhaseBranchSnapshots,
    /// Root conversations this thread ended early because a turn was truncated
    /// at the output-token cap (`--end-conversation-on-truncation`). Summed
    /// across shards at merge so the run-level report summary carries the whole
    /// run's count.
    pub sessions_ended_on_truncation: u64,
    /// Turns this thread never sent because their conversation ended early on a
    /// truncated turn. Summed across shards at merge.
    pub turns_skipped_on_truncation: u64,
}

impl ScheduledShardOutcome {
    /// Fold another thread's shard into this one: merge records (mode-aware), union
    /// accuracy captures, OR the phase flags. Record ordering is applied once after
    /// all shards are absorbed (retained records only).
    pub fn absorb(&mut self, other: ScheduledShardOutcome) -> Result<()> {
        let mut branch_stats = self.branch_stats.clone();
        branch_stats.merge(&other.branch_stats)?;
        self.prefix_cache_totals.merge(&other.prefix_cache_totals)?;
        self.records.absorb(other.records)?;
        self.selected_outputs.extend(other.selected_outputs);
        self.native_output_receipts
            .extend(other.native_output_receipts);
        self.accuracy_captures.extend(other.accuracy_captures);
        self.was_cancelled |= other.was_cancelled;
        self.report_tail_throttled |= other.report_tail_throttled;
        self.has_warmup |= other.has_warmup;
        self.sessions_ended_on_truncation = self
            .sessions_ended_on_truncation
            .saturating_add(other.sessions_ended_on_truncation);
        self.turns_skipped_on_truncation = self
            .turns_skipped_on_truncation
            .saturating_add(other.turns_skipped_on_truncation);
        crate::kernel::phase_window::merge_phase_window_facts(
            &mut self.phase_windows,
            other.phase_windows,
        );
        self.branch_stats = branch_stats;
        Ok(())
    }
}

#[cfg(any(test, feature = "test-util"))]
impl ScheduledShardOutcome {
    /// Read the actual shard's terminal cancellation state.
    pub fn was_cancelled_for_probe(&self) -> bool {
        self.was_cancelled
    }

    /// Set the caller-authored terminal cancellation state on the actual outcome.
    pub fn set_was_cancelled_for_probe(&mut self, was_cancelled: bool) {
        self.was_cancelled = was_cancelled;
    }
}
