// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use crate::execution::contracts::adapter_supervision::{
    AdapterExit, AdapterProcess, AdapterSupervisionError, CancelReason,
};

use super::*;
use std::cell::RefCell;

#[derive(Default)]
struct Recording {
    terminated: RefCell<bool>,
    closed_stdin: RefCell<bool>,
    awaited: RefCell<Option<Duration>>,
    reaped: RefCell<Option<Duration>>,
}

struct RecordingLease {
    shared: bool,
    recording: Rc<Recording>,
}

#[async_trait(?Send)]
impl DockerAdapterLease for RecordingLease {
    async fn terminate(&self, _: Duration) -> Result<(), AdapterSupervisionError> {
        // Mirrors DockerCliAdapterLease: a shared container is never
        // docker-killed (terminate is a no-op), a dedicated one is.
        if !self.shared {
            *self.recording.terminated.borrow_mut() = true;
        }
        Ok(())
    }
    fn fence(&self) {}
    fn is_shared_task_container(&self) -> bool {
        self.shared
    }
}

struct RecordingProcess {
    recording: Rc<Recording>,
    natural_exit: Option<i32>,
}

#[async_trait(?Send)]
impl AdapterProcess for RecordingProcess {
    async fn write_frame(&mut self, _: &[u8], _: Duration) -> Result<(), AdapterSupervisionError> {
        Ok(())
    }
    async fn read_stdout_frame(
        &mut self,
        _: usize,
        _: Duration,
    ) -> Result<Vec<u8>, AdapterSupervisionError> {
        Ok(Vec::new())
    }
    async fn drain_stderr(&mut self, _: usize) -> Result<Vec<u8>, AdapterSupervisionError> {
        Ok(Vec::new())
    }
    async fn cancel(
        &mut self,
        _: CancelReason,
        _: Duration,
    ) -> Result<(), AdapterSupervisionError> {
        Ok(())
    }
    async fn reap(&mut self, deadline: Duration) -> Result<AdapterExit, AdapterSupervisionError> {
        *self.recording.reaped.borrow_mut() = Some(deadline);
        Ok(AdapterExit::Reaped)
    }
    async fn close_stdin(&mut self) -> Result<(), AdapterSupervisionError> {
        *self.recording.closed_stdin.borrow_mut() = true;
        Ok(())
    }
    async fn await_exit(
        &mut self,
        deadline: Duration,
    ) -> Result<Option<i32>, AdapterSupervisionError> {
        *self.recording.awaited.borrow_mut() = Some(deadline);
        Ok(self.natural_exit)
    }
    fn fence(&mut self) {}
}

fn adapter(shared: bool, natural_exit: Option<i32>) -> (DockerAdapterProcess, Rc<Recording>) {
    let recording = Rc::new(Recording::default());
    let lease = Rc::new(RecordingLease {
        shared,
        recording: recording.clone(),
    });
    let process = RecordingProcess {
        recording: recording.clone(),
        natural_exit,
    };
    (
        DockerAdapterProcess::new(Box::new(process), lease),
        recording,
    )
}

#[tokio::test]
async fn shared_reap_closes_stdin_and_bounds_the_wait() {
    let (mut adapter, recording) = adapter(true, None);
    let outcome = adapter.reap(Duration::from_secs(90)).await;
    assert!(matches!(outcome, Ok(AdapterExit::Reaped)));
    // The shared lease was never docker-killed.
    assert!(!*recording.terminated.borrow());
    // The exec client's stdin was closed, then the reap was bounded.
    assert!(*recording.closed_stdin.borrow());
    assert_eq!(
        *recording.reaped.borrow(),
        Some(SHARED_CONTAINER_REAP_BOUND)
    );
}

#[tokio::test]
async fn shared_reap_reports_the_natural_exit_status() {
    let (mut adapter, recording) = adapter(true, Some(126));
    let outcome = adapter.reap(Duration::from_secs(90)).await;
    assert!(matches!(
        outcome,
        Ok(AdapterExit::Exited { status: Some(126) })
    ));
    assert!(*recording.closed_stdin.borrow());
    // A natural exit is awaited under the bound and never reaches the
    // forced reap.
    assert_eq!(
        *recording.awaited.borrow(),
        Some(SHARED_CONTAINER_REAP_BOUND)
    );
    assert!(recording.reaped.borrow().is_none());
}

#[tokio::test]
async fn dedicated_reap_terminates_remote_and_uses_the_full_deadline() {
    let (mut adapter, recording) = adapter(false, None);
    let outcome = adapter.reap(Duration::from_secs(90)).await;
    assert!(matches!(outcome, Ok(AdapterExit::Reaped)));
    // A dedicated (non-shared) container is docker-killed by the lease and
    // never has its stdin closed.
    assert!(*recording.terminated.borrow());
    assert!(!*recording.closed_stdin.borrow());
    assert_eq!(*recording.reaped.borrow(), Some(Duration::from_secs(90)));
}
