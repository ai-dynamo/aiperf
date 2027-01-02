// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared run-owned content publication and execution-drain lifecycle.

use aiperf_core::model::distributed::WorkerGroupPartition;
use aiperf_workloads::plan::CanonicalSidecarPlan;
use anyhow::Result;

/// Report this worker group's content-server publication readiness and await
/// the controller's Ready/excused membership release before first dispatch.
/// Publisher exclusion before that release fails closed. Engaged only when the
/// run publishes (prepared content-server spec with a content dir) and this
/// process is a genuine worker group (launcher-injected partition env with
/// registered hooks); a local run serves its own publications in-process and
/// needs no barrier.
pub async fn await_content_server_publication(
    sidecars: &CanonicalSidecarPlan,
    cancellation: Option<&aiperf_core::clock::cancellation::RunCancellation>,
) -> Result<()> {
    let Some(spec) = sidecars.content_server()? else {
        return Ok(());
    };
    if spec.content_dir.is_none() {
        // Media stays inline without a serving root; nothing to publish.
        return Ok(());
    }
    report_and_await_publication(
        gate_hooks(
            aiperf_core::model::distributed::ModuloWorkerGroupPartition::from_env().as_ref(),
            crate::kernel::distributed_hooks::global_distributed_hooks(),
        )
        .as_deref(),
        cancellation,
    )
    .await
}

/// The registered distributed hooks when — and only when — this process is a
/// genuinely controller-managed worker group (the launcher's
/// `AIPERF_WORKER_GROUP_*` partition env). Real CLI startup registers the
/// hooks in every process, single-process runs included, so hook presence
/// alone is not the worker-group identity: a standalone run has no controller
/// authority to signal and must skip the gates, while a genuine worker group
/// still fails closed inside the hook send/await when its controller
/// coordinate is absent. Mirrors the server profiler's
/// partitioned-and-registered guard (server_profiler.rs).
fn gate_hooks(
    partition: Option<&aiperf_core::model::distributed::ModuloWorkerGroupPartition>,
    hooks: Option<std::sync::Arc<dyn crate::kernel::distributed_hooks::DistributedExecutionHooks>>,
) -> Option<std::sync::Arc<dyn crate::kernel::distributed_hooks::DistributedExecutionHooks>> {
    partition?;
    hooks
}

/// Send the publication `Ready` and await the controller's release. Send
/// failures propagate. An already available release result (success or error)
/// takes precedence over simultaneous cancellation; cancellation fails a pending
/// wait closed instead of parking it on a gate that will never release.
async fn report_and_await_publication(
    hooks: Option<&dyn crate::kernel::distributed_hooks::DistributedExecutionHooks>,
    cancellation: Option<&aiperf_core::clock::cancellation::RunCancellation>,
) -> Result<()> {
    let Some(hooks) = hooks else { return Ok(()) };
    hooks
        .send_controller_phase_signal(
            crate::kernel::distributed_hooks::CONTENT_SERVER_PUBLICATION_GATE,
            crate::kernel::distributed_hooks::WorkerGroupPhaseSignal::Ready,
        )
        .await?;
    let release = hooks.await_controller_phase_advance(
        crate::kernel::distributed_hooks::CONTENT_SERVER_PUBLICATION_GATE,
    );
    if let Some(cancellation) = cancellation {
        tokio::select! {
            biased;
            result = release => result?,
            () = cancellation.cancelled() => {
                anyhow::bail!("run cancelled while awaiting content-server publication readiness")
            }
        }
    } else {
        release.await?;
    }
    Ok(())
}

/// Report this group's execution drain; only the primary awaits the controller's
/// Ready/excused membership release. On a successful all-group drain, its server
/// stays up through every group's in-flight inference requests and backend fetches
/// before responding. Excusal or cooperative cancellation permits observed partial
/// finalization without establishing complete membership. Nonprimary groups serve
/// nothing and return after reporting.
pub async fn report_content_server_drain(
    sidecars: &CanonicalSidecarPlan,
    cancellation: Option<&aiperf_core::clock::cancellation::RunCancellation>,
) -> Result<()> {
    let Some(spec) = sidecars.content_server()? else {
        return Ok(());
    };
    if spec.content_dir.is_none() {
        return Ok(());
    }
    let Some(partition) = aiperf_core::model::distributed::ModuloWorkerGroupPartition::from_env()
    else {
        return Ok(());
    };
    let Some(hooks) = gate_hooks(
        Some(&partition),
        crate::kernel::distributed_hooks::global_distributed_hooks(),
    ) else {
        return Ok(());
    };
    report_and_maybe_await_drain(hooks.as_ref(), partition.worker_group_id(), cancellation).await
}

/// Send the drain `Ready`; only the primary group then awaits the release.
/// Send and release failures propagate. Cooperative cancellation stops only
/// the primary's wait, allowing its observed partial media drain and terminal
/// partition to finalize and ship; publication readiness remains fail-closed.
async fn report_and_maybe_await_drain(
    hooks: &dyn crate::kernel::distributed_hooks::DistributedExecutionHooks,
    worker_group_id: u32,
    cancellation: Option<&aiperf_core::clock::cancellation::RunCancellation>,
) -> Result<()> {
    hooks
        .send_controller_phase_signal(
            crate::kernel::distributed_hooks::CONTENT_SERVER_DRAIN_GATE,
            crate::kernel::distributed_hooks::WorkerGroupPhaseSignal::Ready,
        )
        .await?;
    tracing::debug!(worker_group_id, "content-server drain Ready accounted");
    if worker_group_id != 0 {
        return Ok(());
    }
    let release = hooks.await_controller_phase_advance(
        crate::kernel::distributed_hooks::CONTENT_SERVER_DRAIN_GATE,
    );
    if let Some(cancellation) = cancellation {
        tokio::select! {
            biased;
            result = release => result?,
            () = cancellation.cancelled() => {
                tracing::debug!(worker_group_id,
                    "content-server drain wait cancelled; finalizing observed partial results");
            }
        }
    } else {
        release.await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::protocol::sidecar_input::SidecarInputAdapterResolver;
    use std::path::{Path, PathBuf};
    #[cfg(feature = "distributed")]
    use std::rc::Rc;
    use std::sync::{Arc, Mutex};
    use tracing::instrument::WithSubscriber;

    struct LogWriter(Arc<Mutex<Vec<u8>>>);

    impl std::io::Write for LogWriter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn log_capture() -> (tracing::Dispatch, Arc<Mutex<Vec<u8>>>) {
        let bytes = Arc::new(Mutex::new(Vec::new()));
        let writer = bytes.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::DEBUG)
            .with_ansi(false)
            .without_time()
            .with_writer(move || LogWriter(writer.clone()))
            .finish();
        (tracing::Dispatch::new(subscriber), bytes)
    }

    fn publication_sidecar_plan(content_dir: Option<&str>) -> CanonicalSidecarPlan {
        let content_server = serde_json::json!({
            "host": "127.0.0.1",
            "port": 8090,
            "content_dir": content_dir,
            "max_tracked_records": 100
        });
        let raw = serde_json::value::RawValue::from_string(content_server.to_string()).unwrap();
        let authored = [aiperf_core::protocol::sidecar_input::AuthoredSidecarInput {
            id: aiperf_core::protocol::sidecar_input::CONTENT_SERVER_SIDECAR_ID,
            config: raw.as_ref(),
        }];
        let prepared =
            aiperf_core::protocol::sidecar_input::BuiltinRunnerSidecarInputAdapterResolver::new()
                .prepare(&authored)
                .unwrap();
        CanonicalSidecarPlan::Prepared(Arc::new(prepared))
    }

    #[derive(Debug, Default)]
    struct PendingGateHooks {
        release: bool,
        fail_send: bool,
        fail_wait: bool,
    }

    #[async_trait::async_trait(?Send)]
    impl crate::kernel::distributed_hooks::DistributedExecutionHooks for PendingGateHooks {
        async fn ship_artifacts_if_enabled(
            &self,
            _worker_group_dir: &Path,
            _artifacts: &aiperf_core::protocol::protocol_dto::ArtifactSpec,
            _additional_relatives: &[PathBuf],
        ) -> anyhow::Result<()> {
            Ok(())
        }

        fn records_shipper_from_env(
            &self,
        ) -> anyhow::Result<
            Option<Box<dyn crate::kernel::distributed_hooks::DistributedRecordsShipper>>,
        > {
            Ok(None)
        }

        fn worker_group_live_sink_from_env(
            &self,
            _benchmark_id: &str,
        ) -> anyhow::Result<
            Option<Arc<dyn crate::kernel::distributed_hooks::DistributedWorkerGroupLiveSink>>,
        > {
            Ok(None)
        }

        fn controller_resolved_tokenizer_repository(&self, _name: &str) -> Option<String> {
            None
        }

        async fn await_controller_phase_advance(&self, _phase: &str) -> anyhow::Result<()> {
            if self.fail_wait {
                anyhow::bail!("injected release failure");
            }
            // `release: false` models a controller that never releases: only a
            // run cancellation may unblock the awaiting group.
            if self.release {
                return Ok(());
            }
            std::future::pending().await
        }

        async fn send_controller_phase_signal(
            &self,
            _phase: &str,
            _signal: crate::kernel::distributed_hooks::WorkerGroupPhaseSignal,
        ) -> anyhow::Result<()> {
            if self.fail_send {
                anyhow::bail!("injected send failure");
            }
            Ok(())
        }

        #[cfg(feature = "distributed")]
        async fn connect_credit_work_source(
            &self,
            _worker_slots: u32,
        ) -> anyhow::Result<
            Option<Rc<dyn aiperf_workloads::scheduling::credit_work::CreditWorkSource>>,
        > {
            Ok(None)
        }
    }

    #[test]
    fn gate_hooks_require_the_worker_group_partition_not_mere_registration() {
        let hooks: Arc<dyn crate::kernel::distributed_hooks::DistributedExecutionHooks> =
            Arc::new(PendingGateHooks {
                release: true,
                ..Default::default()
            });
        // Real CLI startup registers the distributed hooks in every process,
        // so a standalone run (no launcher-injected partition env) must not
        // signal a controller that does not exist: the gates stay inert.
        assert!(gate_hooks(None, Some(hooks.clone())).is_none());
        let partition = aiperf_core::model::distributed::ModuloWorkerGroupPartition::new(0, 2)
            .expect("valid two-group partition");
        // A genuine worker group engages its registered hooks (and still fails
        // closed inside the hook when the controller coordinate is absent).
        assert!(gate_hooks(Some(&partition), Some(hooks)).is_some());
        assert!(gate_hooks(Some(&partition), None).is_none());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn publication_gate_engages_only_with_a_serving_content_dir() {
        let inline = publication_sidecar_plan(None);
        // No hooks registered: an inline run must not even consult them.
        await_content_server_publication(&inline, None)
            .await
            .expect("inline media skips the gate");

        let serving = publication_sidecar_plan(Some("/tmp/publication-gate-content"));
        // A serving spec in a standalone process (no worker-group partition
        // env, no registered hooks) also skips: there is no controller to
        // report to or await.
        await_content_server_publication(&serving, None)
            .await
            .expect("a local run needs no barrier");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn publication_gate_cancellation_fails_closed_instead_of_parking() {
        let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
        let hooks = PendingGateHooks {
            release: false,
            ..Default::default()
        };
        let mut gate = Box::pin(report_and_await_publication(
            Some(&hooks),
            Some(&cancellation),
        ));
        // The gate can only resolve after a release or a cancellation; with
        // neither, a single yield leaves it pending.
        tokio::select! {
            _ = &mut gate => panic!("the gate must not release on its own"),
            () = tokio::task::yield_now() => {}
        }
        cancellation.cancel();
        let error = gate.await.expect_err("cancellation fails the wait closed");
        assert!(
            error.to_string().contains("cancelled while awaiting"),
            "{error:#}"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn publication_gate_cancellation_does_not_hide_ready_release_errors() {
        let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
        cancellation.cancel();
        let error = report_and_await_publication(
            Some(&PendingGateHooks {
                fail_wait: true,
                ..Default::default()
            }),
            Some(&cancellation),
        )
        .await
        .expect_err("cancellation must not hide an already available release error");
        assert!(error.to_string().contains("injected release failure"));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn publication_gate_release_completes_the_wait() {
        report_and_await_publication(
            Some(&PendingGateHooks {
                release: true,
                ..Default::default()
            }),
            None,
        )
        .await
        .expect("a released gate completes the wait");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn publication_gate_send_failure_propagates_without_waiting() {
        let error = report_and_await_publication(
            Some(&PendingGateHooks {
                release: false,
                fail_send: true,
                ..Default::default()
            }),
            None,
        )
        .await
        .expect_err("a failed Ready send fails the group immediately");
        assert!(
            error.to_string().contains("injected send failure"),
            "{error:#}"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn drain_gate_nonprimary_reports_without_waiting() {
        // A nonprimary group serves nothing: it reports its drain and returns
        // even when the gate never releases.
        let (subscriber, bytes) = log_capture();
        report_and_maybe_await_drain(
            &PendingGateHooks {
                release: false,
                ..Default::default()
            },
            1,
            None,
        )
        .with_subscriber(subscriber)
        .await
        .expect("nonprimary does not wait on the drain gate");
        let output = String::from_utf8(bytes.lock().unwrap().clone()).unwrap();
        assert_eq!(
            output
                .matches("content-server drain Ready accounted")
                .count(),
            1
        );
        assert!(output.contains("worker_group_id=1"), "{output}");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn drain_gate_primary_release_completes_the_wait() {
        report_and_maybe_await_drain(
            &PendingGateHooks {
                release: true,
                ..Default::default()
            },
            0,
            None,
        )
        .await
        .expect("primary finalizes only after the controller release");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn drain_gate_send_failure_precedes_any_wait() {
        let (subscriber, bytes) = log_capture();
        let error = report_and_maybe_await_drain(
            &PendingGateHooks {
                release: false,
                fail_send: true,
                ..Default::default()
            },
            0,
            None,
        )
        .with_subscriber(subscriber)
        .await
        .expect_err("failed execution-drain report is not a successful drain");
        assert!(error.to_string().contains("injected send failure"));
        let output = String::from_utf8(bytes.lock().unwrap().clone()).unwrap();
        assert!(
            !output.contains("content-server drain Ready accounted"),
            "{output}"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn drain_gate_primary_cancellation_preserves_finalization() {
        let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
        let hooks = PendingGateHooks {
            release: false,
            ..Default::default()
        };
        let mut gate = Box::pin(report_and_maybe_await_drain(&hooks, 0, Some(&cancellation)));
        tokio::select! {
            _ = &mut gate => panic!("the drain gate must not release on its own"),
            () = tokio::task::yield_now() => {}
        }
        cancellation.cancel();
        gate.await
            .expect("cancellation stops waiting, not partial finalization");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn drain_gate_latched_cancellation_preserves_finalization() {
        let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
        cancellation.cancel();
        report_and_maybe_await_drain(
            &PendingGateHooks {
                release: false,
                ..Default::default()
            },
            0,
            Some(&cancellation),
        )
        .await
        .expect("an already cancelled primary can finalize and ship");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn drain_gate_cancellation_does_not_hide_ready_release_errors() {
        let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
        cancellation.cancel();
        let error = report_and_maybe_await_drain(
            &PendingGateHooks {
                fail_wait: true,
                ..Default::default()
            },
            0,
            Some(&cancellation),
        )
        .await
        .expect_err("cancellation must not hide an already available release error");
        assert!(error.to_string().contains("injected release failure"));
    }
}
