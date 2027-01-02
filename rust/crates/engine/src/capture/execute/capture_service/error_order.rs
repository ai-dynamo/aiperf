// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Error-only coordinator observation of the original READY/terminal join.
//!
//! READY admission is not READY observation: an independent local reader keeps
//! the original report-pump linearization relative to phase terminal callbacks.
//! Success payloads, capture processing and report acknowledgements never enter
//! this path. Its UUID state is proportional to error candidates, not successes.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::{Rc, Weak};
use std::sync::Arc;

use aiperf_results::metrics::accumulator::MetricsAccumulator;
use anyhow::{Context, Result, ensure};
use tokio::sync::{mpsc, oneshot};
use uuid::Uuid;
use {
    aiperf_core::model::metrics::accumulator::ErrorSummaryEntry,
    aiperf_core::model::metrics::accumulator::ErrorSummaryKey,
};
use {
    aiperf_core::request_execution::dispatch::RequestReportDelivery,
    aiperf_core::request_execution::dispatch::RequestReportDestination,
};

use crate::capture::execute::capture::RunCapture;

#[cfg(test)]
#[path = "error_order_tests.rs"]
mod tests;

/// Processor-local classified evidence; no response, raw exchange or metric row.
pub struct ErrorSummaryRecord {
    pub uuid: Uuid,
    pub key: ErrorSummaryKey,
    pub entry: ErrorSummaryEntry,
}

#[derive(Default)]
struct Ledger {
    next: Cell<u64>,
    // None means READY was observed but its phase terminal has not arrived.
    joins: RefCell<HashMap<Uuid, Option<u64>>>,
    failure: RefCell<Option<String>>,
}

impl Ledger {
    fn ready(&self, uuid: Uuid, has_terminal: bool) -> Result<()> {
        let mut joins = self.joins.borrow_mut();
        ensure!(!joins.contains_key(&uuid), "duplicate error ordering READY");
        let sequence = has_terminal.then(|| self.sequence()).transpose()?;
        joins.insert(uuid, sequence);
        Ok(())
    }

    fn sequence(&self) -> Result<u64> {
        let sequence = self.next.get();
        self.next.set(
            sequence
                .checked_add(1)
                .context("error ordering sequence overflow")?,
        );
        Ok(sequence)
    }

    fn terminal(&self, uuid: Uuid) -> Result<()> {
        // Do not allocate terminal-first state: the existing coordinator control
        // slot is removed by its terminal callback, before yielding. The READY
        // reader can therefore recover that half without a success UUID map.
        if let Some(join) = self.joins.borrow_mut().get_mut(&uuid) {
            ensure!(join.is_none(), "duplicate error ordering terminal");
            *join = Some(self.sequence()?);
        }
        Ok(())
    }

    fn discard(&self, uuid: Uuid) {
        self.joins.borrow_mut().remove(&uuid);
    }

    fn check(&self) -> Result<()> {
        let failure = self.failure.borrow();
        ensure!(
            failure.is_none(),
            "error ordering reader failed: {}",
            failure.as_deref().unwrap_or_default()
        );
        Ok(())
    }

    fn rebuild(
        &self,
        accumulator: &mut MetricsAccumulator,
        records: Vec<ErrorSummaryRecord>,
    ) -> Result<()> {
        self.check()?;
        let joins = self.joins.borrow();
        let mut ordered = Vec::with_capacity(records.len());
        let mut seen = std::collections::HashSet::with_capacity(records.len());
        for record in records {
            ensure!(seen.insert(record.uuid), "duplicate error summary evidence");
            let sequence = joins
                .get(&record.uuid)
                .context("error summary lacks coordinator join witness")?
                .context("error summary join is incomplete")?;
            ordered.push((sequence, record));
        }
        ordered.sort_unstable_by_key(|(sequence, _)| *sequence);
        accumulator.replace_error_summary(
            ordered
                .into_iter()
                .map(|(_, record)| (record.key, record.entry)),
        )?;
        drop(joins);
        self.joins.borrow_mut().clear();
        Ok(())
    }
}

enum Notice {
    Ready(Uuid),
    Barrier(oneshot::Sender<()>),
    Stop,
}

/// Independent coordinator-local reader, retained through cancelled waiters.
pub struct ErrorOrderPump {
    ledger: Rc<Ledger>,
    capture: Weak<RunCapture>,
    sender: mpsc::UnboundedSender<Notice>,
    receiver: RefCell<Option<mpsc::UnboundedReceiver<Notice>>>,
    task: RefCell<Option<tokio::task::JoinHandle<()>>>,
    closing: Cell<bool>,
    closed: Cell<bool>,
}

impl ErrorOrderPump {
    pub fn new(capture: &Rc<RunCapture>) -> Self {
        let (sender, receiver) = mpsc::unbounded_channel();
        Self {
            ledger: Rc::new(Ledger::default()),
            capture: Rc::downgrade(capture),
            sender,
            receiver: RefCell::new(Some(receiver)),
            task: RefCell::new(None),
            closing: Cell::new(false),
            closed: Cell::new(false),
        }
    }

    pub fn destination(
        &self,
        destination: Arc<dyn RequestReportDestination>,
    ) -> Arc<dyn RequestReportDestination> {
        Arc::new(ErrorReadyDestination {
            destination,
            sender: self.sender.clone(),
        })
    }

    pub fn start(&self) {
        if let Some(mut receiver) = self.receiver.borrow_mut().take() {
            let ledger = self.ledger.clone();
            let capture = self.capture.clone();
            *self.task.borrow_mut() = Some(tokio::task::spawn_local(async move {
                while let Some(notice) = receiver.recv().await {
                    match notice {
                        Notice::Ready(uuid) => {
                            let result = (|| {
                                let capture = capture
                                    .upgrade()
                                    .context("error ordering capture owner closed")?;
                                if capture.discarded.borrow().contains(&uuid) {
                                    ledger.discard(uuid);
                                    return Ok(());
                                }
                                // send_credit installs the control slot before
                                // forwarding the issue to any execution worker.
                                // Only terminal routing/discard removes it in
                                // processor mode. Processor seal separately proves
                                // every READY belonged to an admitted issue.
                                let has_terminal =
                                    !capture.report_slots.borrow().contains_key(&uuid);
                                ledger.ready(uuid, has_terminal)
                            })();
                            if let Err(error) = result {
                                ledger
                                    .failure
                                    .borrow_mut()
                                    .get_or_insert_with(|| error.to_string());
                            }
                        }
                        Notice::Barrier(reply) => {
                            let _ = reply.send(());
                        }
                        Notice::Stop => break,
                    }
                }
            }));
        }
    }

    pub fn terminal(&self, uuid: Uuid) -> Result<()> {
        self.ledger.terminal(uuid)
    }

    pub fn residual(&self, uuid: Uuid) -> Result<()> {
        // Never-forwarded issues have no READY obligation: the terminal
        // callback marks them ready immediately.
        self.ledger.ready(uuid, true)
    }

    pub fn discard(&self, uuid: Uuid) {
        self.ledger.discard(uuid);
    }

    /// Invoke after the original backend barrier: every earlier delivery has
    /// enqueued its notice before its processor could acknowledge the report.
    pub async fn flush(&self) -> Result<()> {
        self.start();
        ensure!(!self.closing.get(), "error ordering reader is closing");
        let (reply, wait) = oneshot::channel();
        self.sender
            .send(Notice::Barrier(reply))
            .map_err(|_| anyhow::anyhow!("error ordering reader closed"))?;
        wait.await.context("error ordering barrier lost")?;
        self.ledger.check()
    }

    pub async fn close(&self) -> Result<()> {
        if self.closed.get() {
            return self.ledger.check();
        }
        self.start();
        if !self.closing.replace(true) && self.sender.send(Notice::Stop).is_err() {
            // Even a failed stop admission still owes the actual task join.
            self.ledger
                .failure
                .borrow_mut()
                .get_or_insert_with(|| "error ordering reader closed".into());
        }
        // Poll in place: cancelling this waiter must not detach the owned task.
        let result = std::future::poll_fn(|cx| {
            use std::future::Future;
            let mut task = self.task.borrow_mut();
            let Some(task) = task.as_mut() else {
                return std::task::Poll::Ready(Err(anyhow::anyhow!(
                    "error ordering reader task missing"
                )));
            };
            std::pin::Pin::new(task)
                .poll(cx)
                .map(|result| result.context("joining error ordering reader"))
        })
        .await;
        self.task.borrow_mut().take();
        self.closed.set(true);
        if let Err(error) = &result {
            self.ledger
                .failure
                .borrow_mut()
                .get_or_insert_with(|| error.to_string());
        }
        result?;
        self.ledger.check()
    }

    pub fn rebuild(
        &self,
        accumulator: &mut MetricsAccumulator,
        records: Vec<ErrorSummaryRecord>,
    ) -> Result<()> {
        ensure!(
            self.closed.get(),
            "error ordering reader must seal before rebuilding"
        );
        self.ledger.rebuild(accumulator, records)
    }
}

impl Drop for ErrorOrderPump {
    fn drop(&mut self) {
        if let Some(task) = self.task.get_mut().take() {
            task.abort();
        }
    }
}

struct ErrorReadyDestination {
    destination: Arc<dyn RequestReportDestination>,
    sender: mpsc::UnboundedSender<Notice>,
}

impl RequestReportDestination for ErrorReadyDestination {
    fn deliver(&self, delivery: RequestReportDelivery) -> Result<(), RequestReportDelivery> {
        let is_error = delivery.result.as_ref().is_ok_and(|ready| {
            ready.ingest.as_ref().is_some_and(|ingest| {
                ingest.errored || ingest.canceled || ingest.error_details.is_some()
            }) || ready
                .exchange
                .as_ref()
                .is_some_and(|exchange| exchange.record.error.is_some())
                || matches!(
                    ready.settlement.terminal,
                    aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Failed
                        | aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Rejected
                        | aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Canceled
                )
        });
        // Only scalar/optional presence on successes. No success UUID map,
        // message, shared lock or payload clone. Publish before moving custody:
        // the backend acknowledgement barrier then also bounds these notices.
        if is_error && self.sender.send(Notice::Ready(delivery.uuid)).is_err() {
            return Err(delivery);
        }
        self.destination.deliver(delivery)
    }

    fn transfer_records(
        &self,
        records: Vec<(Uuid, aiperf_core::model::metrics::RecordIngest)>,
    ) -> Result<()> {
        self.destination.transfer_records(records)
    }
}
