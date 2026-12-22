// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Preserve offered load independently of socket admission. Ungranted peers use
//! an explicitly unbounded semantic FIFO, like the Python ZMQ producer. One local
//! task per peer retains ordered submission and its errors; there is no task or
//! response slot per queued credit. This is not a total-memory-bound mechanism.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use tokio::sync::{Notify, mpsc, oneshot};
use tokio::task::JoinHandle;

use super::{CreditCommandSink, CreditEventSource, CreditSend, CreditTransportError};
use crate::distributed::credit::protocol::{
    ControllerCreditCommand, RoutedCreditCommand, WorkerGroupCreditFrame,
};

#[derive(Default)]
struct Failure {
    error: RefCell<Option<CreditTransportError>>,
    changed: Notify,
}

impl Failure {
    fn get(&self) -> Option<CreditTransportError> {
        self.error.borrow().clone()
    }

    fn set(&self, error: CreditTransportError) {
        if self.error.borrow().is_none() {
            *self.error.borrow_mut() = Some(error);
            self.changed.notify_waiters();
        }
    }
}

struct Pending {
    command: RoutedCreditCommand,
    admitted: Option<oneshot::Sender<Result<(), CreditTransportError>>>,
}

struct Pump {
    sender: mpsc::UnboundedSender<Pending>,
    task: JoinHandle<()>,
}

impl Drop for Pump {
    fn drop(&mut self) {
        self.task.abort();
    }
}

struct ExitGuard {
    failure: Rc<Failure>,
    retired: Rc<Vec<Cell<bool>>>,
    member: usize,
    finished: bool,
}

impl Drop for ExitGuard {
    fn drop(&mut self) {
        if !self.finished && !self.retired[self.member].get() {
            self.failure.set(CreditTransportError::Io(
                "credit submission task stopped before drain".into(),
            ));
        }
    }
}

/// Run-local offered-load producer; granted peers retain their negotiated path.
pub(crate) struct OfferedCommandSink<S> {
    direct: Rc<RefCell<S>>,
    pumps: Rc<RefCell<Vec<Option<Pump>>>>,
    retired: Rc<Vec<Cell<bool>>>,
    failure: Rc<Failure>,
}

/// Merge sticky submission failures with the actual worker-event source.
pub(crate) struct OfferedEventSource<E> {
    source: E,
    failure: Rc<Failure>,
}

/// Construct outside a LocalSet if needed; tasks start only when a cursor is
/// polled inside the controller's existing LocalSet.
pub(crate) fn lane<S, E>(
    sink: S,
    source: E,
    members: u32,
) -> (OfferedCommandSink<S>, OfferedEventSource<E>) {
    let failure = Rc::new(Failure::default());
    let pumps = (0..members).map(|_| None).collect();
    (
        OfferedCommandSink {
            direct: Rc::new(RefCell::new(sink)),
            pumps: Rc::new(RefCell::new(pumps)),
            retired: Rc::new((0..members).map(|_| Cell::new(false)).collect()),
            failure: failure.clone(),
        },
        OfferedEventSource { source, failure },
    )
}

#[async_trait::async_trait(?Send)]
impl<S: CreditCommandSink + Clone + 'static> CreditCommandSink for OfferedCommandSink<S> {
    fn operation_budget(
        &self,
        member: u32,
    ) -> Option<aiperf_core::model::distributed::credit_flow::OperationBudget> {
        self.direct.borrow().operation_budget(member)
    }

    fn retire_worker_group(&mut self, member: u32) -> Result<(), CreditTransportError> {
        let retired = self.retired.get(member as usize).ok_or_else(|| {
            CreditTransportError::Io("retirement has no planned credit member".into())
        })?;
        // Publish absorbing retirement BEFORE abort: the pump owns the actual
        // low-level cursor and its exit guard. Its cancellation/late result must
        // not become a new run-global failure after this peer was accounted for.
        // No flow receipt or operation settlement is invented here.
        retired.set(true);
        self.pumps.borrow_mut()[member as usize].take();
        self.direct.borrow_mut().retire_worker_group(member)
    }

    fn send_cursor(&mut self, command: RoutedCreditCommand) -> CreditSend {
        let member = command.worker_group_id;
        if self.retired.get(member as usize).is_none_or(Cell::get) {
            return Box::pin(async {
                Err(CreditTransportError::Io(
                    "credit member is retired or outside the planned topology".into(),
                ))
            });
        }
        let retired = self.retired.clone();
        let is_offer = matches!(&command.command, ControllerCreditCommand::Credit(_));
        // Flow admission is immutable for the process-lifetime session. A peer
        // cannot switch paths and overtake an already accepted FIFO backlog.
        if self.direct.borrow().operation_budget(member).is_some() {
            let send = self.direct.borrow_mut().send_cursor(command);
            let failure = self.failure.clone();
            return Box::pin(async move {
                if retired[member as usize].get() {
                    return Err(CreditTransportError::Io(
                        "credit member is permanently retired".into(),
                    ));
                }
                if is_offer && let Some(error) = failure.get() {
                    return Err(error);
                }
                send.await
            });
        }
        let direct = self.direct.clone();
        let pumps = self.pumps.clone();
        let failure = self.failure.clone();
        Box::pin(async move {
            if retired[member as usize].get() {
                return Err(CreditTransportError::Io(
                    "credit member is permanently retired".into(),
                ));
            }
            if is_offer && let Some(error) = failure.get() {
                return Err(error);
            }
            let sender = {
                let mut pumps = pumps.borrow_mut();
                let slot = pumps.get_mut(member as usize).ok_or_else(|| {
                    CreditTransportError::Io("credit submission has no planned member".into())
                })?;
                if slot.is_none() {
                    let (sender, mut receiver) = mpsc::unbounded_channel::<Pending>();
                    let pump_failure = failure.clone();
                    let exit = ExitGuard {
                        failure: pump_failure.clone(),
                        retired: retired.clone(),
                        member: member as usize,
                        finished: false,
                    };
                    let mut sink = direct.borrow().clone();
                    let task = tokio::task::spawn_local(async move {
                        let mut exit = exit;
                        while let Some(pending) = receiver.recv().await {
                            let result = sink.send_cursor(pending.command).await;
                            if let Err(error) = &result
                                && !exit.retired[exit.member].get()
                            {
                                pump_failure.set(error.clone());
                            }
                            let failed = result.is_err();
                            if let Some(reply) = pending.admitted {
                                let _ = reply.send(result);
                            }
                            if failed {
                                break;
                            }
                        }
                        exit.finished = true;
                    });
                    *slot = Some(Pump { sender, task });
                }
                // The slot was initialized above; keep the invariant local.
                slot.as_ref()
                    .ok_or_else(|| {
                        CreditTransportError::Io("credit submission task missing".into())
                    })?
                    .sender
                    .clone()
            };
            let wait_for_admission = !is_offer;
            let (reply, admission) = if wait_for_admission {
                let (sender, receiver) = oneshot::channel();
                (Some(sender), Some(receiver))
            } else {
                (None, None)
            };
            sender
                .send(Pending {
                    command,
                    admitted: reply,
                })
                .map_err(|_| {
                    failure.get().unwrap_or_else(|| {
                        CreditTransportError::Io("credit submission task closed".into())
                    })
                })?;
            // An always-ready producer must still let the transport and return
            // loop run. This is executor fairness, never remote-feedback pacing.
            tokio::task::consume_budget().await;
            if let Some(admission) = admission {
                admission.await.map_err(|_| {
                    failure.get().unwrap_or_else(|| {
                        CreditTransportError::Io("credit submission drain interrupted".into())
                    })
                })??;
            }
            if is_offer && let Some(error) = failure.get() {
                return Err(error);
            }
            Ok(())
        })
    }
}

impl<E> OfferedEventSource<E> {
    /// Preserve a fatal submission cause even if a best-effort control sweep
    /// consumed its send error without polling the event source afterward.
    pub(crate) fn submission_failure(&self) -> Option<CreditTransportError> {
        self.failure.get()
    }
}

#[cfg(test)]
mod tests;

#[async_trait::async_trait(?Send)]
impl<E: CreditEventSource> CreditEventSource for OfferedEventSource<E> {
    fn take_ready_snapshot(&mut self) -> Vec<Result<WorkerGroupCreditFrame, CreditTransportError>> {
        if let Some(error) = self.failure.get() {
            return vec![Err(error)];
        }
        let mut frames = self.source.take_ready_snapshot();
        if let Some(error) = self.failure.get() {
            frames.push(Err(error));
        }
        frames
    }

    async fn recv(&mut self) -> Result<Option<WorkerGroupCreditFrame>, CreditTransportError> {
        let changed = self.failure.changed.notified();
        if let Some(error) = self.failure.get() {
            return Err(error);
        }
        tokio::select! {
            biased;
            () = changed => Err(self.failure.get().unwrap_or_else(|| {
                CreditTransportError::Io("credit submission failure notification without cause".into())
            })),
            event = self.source.recv() => event,
        }
    }
}
