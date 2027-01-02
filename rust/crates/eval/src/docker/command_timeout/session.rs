// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Continuing command supervision; observation cancellation never owns the child.
//!
//! Completion authenticates the original supervised command; detached descendants
//! are bounded by the container lease, not by post-exit scanning.

use std::{cell::RefCell, io, rc::Rc, sync::Arc, time::Duration};

use aiperf_core::clock::Clock;
use async_trait::async_trait;
use tokio::{
    io::AsyncReadExt,
    process::{Child, Command},
    sync::{oneshot, watch},
};

use super::super::process::{PendingCapturedDockerExec, schedule_captured_docker_cleanup};
use super::super::{
    DockerCommandObservation, DockerCommandSession, DockerExecRequest, EvalExecutionError,
    EvalExecutionPhase, RetainedVerifierOutput,
};
use super::{
    AUTHORITY_BYTES, AUTHORITY_EXECUTABLE, ProcessGroup, TERMINAL_DOCKER_CLEANUP_NS, admit,
    authenticated_completion, docker_exec_arguments, drain_frames_with, failed_admission_fence,
    read_group, require_authority, terminate_group, uncertainty,
};
use crate::execution::contracts::execution::DockerCommandCleanupFence;

type Completion = Option<Result<i32, EvalExecutionError>>;

struct CommandSession {
    clock: Rc<dyn Clock>,
    output: Rc<RefCell<RetainedVerifierOutput>>,
    completed: watch::Receiver<Completion>,
    stop: Option<oneshot::Sender<()>>,
    container: String,
    phase: EvalExecutionPhase,
}

impl CommandSession {
    fn uncertainty(&self) -> EvalExecutionError {
        EvalExecutionError::TerminalUncertainty {
            phase: self.phase,
            container: self.container.clone(),
            reason: "continuing command supervisor lost completion authority".to_owned(),
        }
    }

    fn snapshot(&self) -> Result<DockerCommandObservation, EvalExecutionError> {
        let output = self.output.borrow();
        let stdout = output.stdout.clone();
        let stderr = output.stderr.clone();
        match self.completed.borrow().as_ref() {
            Some(Ok(exit_code)) => Ok(DockerCommandObservation::Exited {
                exit_code: *exit_code,
                stdout,
                stderr,
            }),
            Some(Err(error)) => Err(error.clone()),
            None if self.completed.has_changed().is_err() => Err(self.uncertainty()),
            None => Ok(DockerCommandObservation::Running { stdout, stderr }),
        }
    }
}

#[async_trait(?Send)]
impl DockerCommandSession for CommandSession {
    async fn observe(
        &mut self,
        wait: Duration,
    ) -> Result<DockerCommandObservation, EvalExecutionError> {
        if self.completed.borrow().is_none() && !wait.is_zero() {
            let timer = self
                .clock
                .clone()
                .sleep(wait.as_nanos().min(i64::MAX as u128) as i64);
            tokio::pin!(timer);
            tokio::select! {
                biased;
                result = self.completed.changed() => {
                    result.map_err(|_| self.uncertainty())?;
                }
                () = &mut timer => {}
            }
        }
        self.snapshot()
    }

    async fn settle(&mut self) -> Result<(), EvalExecutionError> {
        if self.completed.borrow().is_none() {
            if let Some(stop) = self.stop.take() {
                let _ = stop.send(());
            }
            self.completed
                .changed()
                .await
                .map_err(|_| self.uncertainty())?;
        }
        match self.completed.borrow().as_ref() {
            Some(Ok(_)) => Ok(()),
            Some(Err(error)) => Err(error.clone()),
            None => Err(self.uncertainty()),
        }
    }
}

/// The bound on admitting one continuing command session (the provider's
/// exec handshake plus the authority launch), before any observation begins.
/// Observation budgets are never kill deadlines; only admission is bounded.
const SESSION_ADMISSION_BUDGET_NS: i64 = 3_000_000_000;

// Closing the stop channel without sending requests exact-container removal.
// The guard also owns that fallback when LocalSet shutdown drops the supervisor.
struct OwnedCommand {
    child: Option<Child>,
    container: String,
    phase: EvalExecutionPhase,
    fence: Arc<DockerCommandCleanupFence>,
}

impl Drop for OwnedCommand {
    fn drop(&mut self) {
        if let Some(child) = self.child.take() {
            schedule_captured_docker_cleanup(
                child,
                self.container.clone(),
                self.phase,
                self.fence.clone(),
            );
        }
    }
}

pub(in super::super) async fn start_session(
    clock: Rc<dyn Clock>,
    request: &DockerExecRequest,
    cleanup: &mut Option<Arc<DockerCommandCleanupFence>>,
) -> Result<Box<dyn DockerCommandSession>, EvalExecutionError> {
    if clock.is_virtual() || request.phase() != EvalExecutionPhase::Agent {
        return Err(EvalExecutionError::UnsupportedEnforcement(
            "continuing Docker process group execution",
        ));
    }
    // Repeated head/tail snapshots introduce cut boundaries that terminal-only
    // redaction has not proven. Refuse secrets before any Docker effects.
    if !request.secret_environment().is_empty() {
        return Err(EvalExecutionError::UnsupportedEnforcement(
            "continuing command snapshot secret redaction",
        ));
    }
    require_authority(AUTHORITY_BYTES, request, cleanup)?;
    let [shell, flag, command] = request.public_arguments() else {
        return Err(EvalExecutionError::InvalidRecipe(
            "continuing Docker shell command",
        ));
    };
    if shell != "/bin/sh" || flag != "-lc" {
        return Err(EvalExecutionError::InvalidRecipe(
            "continuing Docker shell command",
        ));
    }
    // The observation budget never becomes a kill deadline. Admission alone
    // is bounded.
    let deadline_ns = clock.now_ns().saturating_add(SESSION_ADMISSION_BUDGET_NS);
    admit(clock.clone(), request, deadline_ns, cleanup).await?;
    let mut arguments = docker_exec_arguments(request);
    arguments.truncate(arguments.len() - 3);
    arguments.extend([AUTHORITY_EXECUTABLE, "launch", command].map(str::to_owned));
    let child = Command::new("docker")
        .args(arguments)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|_| failed_admission_fence(request, cleanup))?;
    let mut pending = PendingCapturedDockerExec {
        child: Some(child),
        container: request.container().to_owned(),
        phase: request.phase(),
        cleanup,
    };
    let child = pending.child.as_mut().ok_or_else(|| uncertainty(request))?;
    let mut stdout = child.stdout.take().ok_or_else(|| uncertainty(request))?;
    let stderr = child.stderr.take().ok_or_else(|| uncertainty(request))?;
    let group = {
        let header = read_group(&mut stdout);
        tokio::pin!(header);
        let timer = clock
            .clone()
            .sleep(deadline_ns.saturating_sub(clock.now_ns()));
        tokio::pin!(timer);
        tokio::select! {
            biased;
            result = &mut header => result.map_err(|_| uncertainty(request))?,
            () = &mut timer => return Err(uncertainty(request)),
        }
    };
    let owned_request = DockerExecRequest::new(
        request.container(),
        request.public_arguments().to_vec(),
        request.public_environment().clone(),
        Default::default(),
    )
    .with_phase(
        request.phase(),
        request.user(),
        request.workdir(),
        request.network_lease(),
        None,
    );
    let fence = Arc::new(DockerCommandCleanupFence::new(
        request.container().to_owned(),
        request.phase(),
    ));
    let owned = OwnedCommand {
        child: pending.child.take(),
        container: request.container().to_owned(),
        phase: request.phase(),
        fence: fence.clone(),
    };
    *pending.cleanup = Some(fence);
    let output = Rc::new(RefCell::new(RetainedVerifierOutput::default()));
    let (completed, receiver) = watch::channel(None);
    let (stop, stopped) = oneshot::channel();
    let supervisor_clock = clock.clone();
    let supervisor_output = output.clone();
    tokio::task::spawn_local(async move {
        let result = supervise(
            supervisor_clock,
            owned_request,
            group,
            owned,
            stdout,
            stderr,
            supervisor_output,
            stopped,
        )
        .await;
        completed.send_replace(Some(result));
    });
    Ok(Box::new(CommandSession {
        clock,
        output,
        completed: receiver,
        stop: Some(stop),
        container: request.container().to_owned(),
        phase: request.phase(),
    }))
}

#[allow(clippy::too_many_arguments)]
async fn supervise(
    clock: Rc<dyn Clock>,
    request: DockerExecRequest,
    group: ProcessGroup,
    mut owned: OwnedCommand,
    stdout: impl tokio::io::AsyncRead + Unpin,
    stderr: impl tokio::io::AsyncRead + Unpin,
    output: Rc<RefCell<RetainedVerifierOutput>>,
    stopped: oneshot::Receiver<()>,
) -> Result<i32, EvalExecutionError> {
    let mut completion = None;
    let child = owned.child.as_mut().ok_or_else(|| uncertainty(&request))?;
    let result = {
        // This one deframer stays pinned across every observation and termination.
        let execution = async {
            tokio::try_join!(
                child.wait(),
                drain_frames_with(
                    stdout,
                    |bytes| output.borrow_mut().stdout.push(bytes),
                    &mut completion
                ),
                drain_retained(stderr, output.clone())
            )
        };
        tokio::pin!(execution);
        tokio::pin!(stopped);
        tokio::select! {
            biased;
            result = &mut execution => result,
            stop = &mut stopped => {
                stop.map_err(|_| uncertainty(&request))?;
                terminate_group(clock.clone(), &request, &group).await?;
                let timer = clock.clone().sleep(TERMINAL_DOCKER_CLEANUP_NS);
                tokio::pin!(timer);
                tokio::select! {
                    biased;
                    result = &mut execution => result,
                    () = &mut timer => return Err(uncertainty(&request)),
                }
            }
        }
    };
    let (status, (), ()) = result.map_err(|_| uncertainty(&request))?;
    let code = authenticated_completion(&request, Ok(status), Ok(()), Ok(()), completion)?;
    owned.child.take();
    owned.fence.complete(Ok(()));
    Ok(code)
}

async fn drain_retained(
    mut source: impl tokio::io::AsyncRead + Unpin,
    output: Rc<RefCell<RetainedVerifierOutput>>,
) -> io::Result<()> {
    let mut buffer = [0; 8192];
    loop {
        let count = source.read(&mut buffer).await?;
        if count == 0 {
            return Ok(());
        }
        output.borrow_mut().stderr.push(&buffer[..count]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::Cell, future::Future, pin::Pin};
    use tokio::io::AsyncWriteExt;

    #[derive(Default)]
    struct TestClock {
        duration: Cell<i64>,
        wake: tokio::sync::Notify,
    }

    impl Clock for TestClock {
        fn now_ns(&self) -> i64 {
            0
        }
        fn sleep(self: Rc<Self>, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
            self.duration.set(duration_ns);
            Box::pin(async move { self.wake.notified().await })
        }

        fn drive(
            self: std::rc::Rc<Self>,
            body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
        ) -> aiperf_core::clock::RunOutcome {
            aiperf_core::clock::drive_local(body)
        }
    }

    fn session(
        clock: Rc<dyn Clock>,
    ) -> (
        CommandSession,
        watch::Sender<Completion>,
        oneshot::Receiver<()>,
    ) {
        let (sender, completed) = watch::channel(None);
        let (stop, stopped) = oneshot::channel();
        (
            CommandSession {
                clock,
                output: Rc::default(),
                completed,
                stop: Some(stop),
                container: "exact-container".to_owned(),
                phase: EvalExecutionPhase::Agent,
            },
            sender,
            stopped,
        )
    }

    #[tokio::test(flavor = "current_thread")]
    async fn observation_timeout_uses_clock_and_never_requests_stop() {
        let clock = Rc::new(TestClock::default());
        let (mut session, _sender, mut stopped) = session(clock.clone());
        session.output.borrow_mut().stdout.push(b"partial\xff");
        {
            let observing = session.observe(Duration::from_millis(17));
            tokio::pin!(observing);
            assert!(futures::poll!(&mut observing).is_pending());
            assert_eq!(clock.duration.get(), 17_000_000);
            clock.wake.notify_one();
            let DockerCommandObservation::Running { stdout, .. } = observing.await.unwrap() else {
                panic!("observation budget must not synthesize an exit");
            };
            assert_eq!(stdout.retained(), b"partial\xff");
        }
        assert!(matches!(
            stopped.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
        {
            let observing = session.observe(Duration::from_secs(60));
            tokio::pin!(observing);
            assert!(futures::poll!(&mut observing).is_pending());
        }
        assert!(matches!(
            stopped.try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        ));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn supervisor_drains_between_polls_and_keeps_original_partial_frame() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let (mut session, completed, _stopped) = session(Rc::new(TestClock::default()));
                let output = session.output.clone();
                let (mut writer, source) = tokio::io::duplex(64);
                let drain = tokio::task::spawn_local(async move {
                    let mut code = None;
                    drain_frames_with(
                        source,
                        |bytes| output.borrow_mut().stdout.push(bytes),
                        &mut code,
                    )
                    .await
                    .unwrap();
                    completed.send_replace(Some(Ok(code.unwrap())));
                });
                // Start a payload, cancel an observation in the middle of it, then continue
                // writing well beyond pipe capacity without polling the session again.
                writer
                    .write_all(&[1, 7, 0, 0, 0, b'p', b'a', b'r'])
                    .await
                    .unwrap();
                tokio::task::yield_now().await;
                {
                    let observe = session.observe(Duration::from_secs(60));
                    tokio::pin!(observe);
                    assert!(futures::poll!(&mut observe).is_pending());
                }
                writer.write_all(b"tial").await.unwrap();
                let payload = vec![b'x'; 8192];
                for _ in 0..70 {
                    writer.write_all(&[1, 0, 32, 0, 0]).await.unwrap();
                    writer.write_all(&payload).await.unwrap();
                }
                writer.write_all(&[1, 4, 0, 0, 0]).await.unwrap();
                writer.write_all(b"tail").await.unwrap();
                writer
                    .write_all(&[2, 4, 0, 0, 0, 124, 0, 0, 0])
                    .await
                    .unwrap();
                drop(writer);
                drain.await.unwrap();
                for _ in 0..2 {
                    let DockerCommandObservation::Exited {
                        exit_code, stdout, ..
                    } = session.observe(Duration::ZERO).await.unwrap()
                    else {
                        panic!("same command must finish rather than restart");
                    };
                    assert_eq!(exit_code, 124, "ordinary authored exit is preserved");
                    assert_eq!(stdout.observed_bytes(), 7 + 70 * 8192 + 4);
                    assert_eq!(stdout.retained().len(), 512 * 1024);
                    assert!(stdout.retained().starts_with(b"partial"));
                    assert!(stdout.retained().ends_with(b"tail"));
                    assert!(stdout.omitted_bytes() > 0);
                }
                session.settle().await.unwrap();
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn cancelled_settlement_keeps_stop_owned_and_waits_for_completion() {
        let (mut session, sender, mut stopped) = session(Rc::new(TestClock::default()));
        {
            let settling = session.settle();
            tokio::pin!(settling);
            assert!(futures::poll!(&mut settling).is_pending());
            stopped.try_recv().unwrap();
        }
        assert!(session.completed.borrow().is_none());
        sender.send_replace(Some(Ok(137)));
        session.settle().await.unwrap();
        assert!(matches!(
            session.observe(Duration::ZERO).await.unwrap(),
            DockerCommandObservation::Exited { exit_code: 137, .. }
        ));
    }

    #[tokio::test]
    async fn abandoned_session_and_lost_supervisor_are_not_clean_completion() {
        let (session, _sender, stopped) = session(Rc::new(TestClock::default()));
        drop(session);
        assert!(
            stopped.await.is_err(),
            "abandonment must request exact-container fallback"
        );
        let (mut session, sender, _stopped) = self::session(Rc::new(TestClock::default()));
        drop(sender);
        assert!(matches!(
            session.observe(Duration::ZERO).await,
            Err(EvalExecutionError::TerminalUncertainty { .. })
        ));
    }

    #[tokio::test]
    async fn secret_snapshots_are_refused_before_any_provider_effect() {
        let request = DockerExecRequest::new(
            "unused",
            ["/bin/sh", "-lc", "echo forbidden"],
            Default::default(),
            std::collections::BTreeMap::from([(
                "TOKEN".to_owned(),
                super::super::super::SecretValue::new("secret"),
            )]),
        );
        let mut cleanup = None;
        assert!(matches!(
            start_session(
                crate::docker::frozen_clock::FrozenClock::new(),
                &request,
                &mut cleanup
            )
            .await,
            Err(EvalExecutionError::UnsupportedEnforcement(
                "continuing command snapshot secret redaction"
            ))
        ));
        assert!(cleanup.is_none());
    }
}
