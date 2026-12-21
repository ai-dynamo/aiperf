// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Registers this crate's [`DistributedExecutionHooks`](crate::kernel::distributed_hooks::DistributedExecutionHooks)
//! implementation. Not a built-in of `crate::runtime`: the embedding runner
//! (`aiperf`, behind its own `distributed` feature) applies this extension
//! explicitly.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::kernel::distributed_hooks::{
    DistributedExecutionHooks, DistributedOtelDrainRelease, DistributedRecordsShipper,
    DistributedWorkerGroupLiveObservation, DistributedWorkerGroupLiveSink,
    DistributedWorkerGroupPhaseState, WorkerGroupPartitionPayload, WorkerGroupPhaseSignal,
};
use crate::runtime::extensions::{AIPerfExtension, AIPerfRegistry, ExtensionError};
use aiperf_core::model::distributed::heartbeat::MetricsHeartbeat;
use aiperf_core::protocol::protocol_dto::ArtifactSpec;
use anyhow::Result;

use crate::distributed::{
    DistributedHooksBundle,
    worker_group::{
        WorkerGroupLiveSnapshotSession, WorkerGroupRecordsShipper, live::MergeableAccumulatorV2,
    },
};

#[derive(Debug, Clone, Copy, Default)]
pub struct DistributedExtension;

impl AIPerfExtension for DistributedExtension {
    fn name(&self) -> &str {
        "aiperf.distributed"
    }

    // Deliberately does NOT call `set_global_distributed_hooks` here — the
    // `AIPerfExtension` trait's `register` is the generic
    // extension-application mechanism `BuiltinAIPerfRegistryFactory::build()`
    // and tests can invoke against a disposable per-test registry; setting a
    // process-global `OnceLock` here would leak the first test's registration
    // into every later test in the same binary. Only the standalone
    // `register_distributed` free function below, the one real CLI-startup
    // call path, sets the global.
    fn register(&self, registry: &mut AIPerfRegistry) -> Result<(), ExtensionError> {
        DistributedHooksBundle::apply(registry)
            .map_err(|error| ExtensionError::rejected(error.to_string()))
    }
}

/// The real once-per-process entry point `aiperf` calls at startup
/// and the only place that also sets the process-global slot
/// `online_execution.rs` reads, since this runs exactly once per real
/// binary invocation, never per-test.
pub fn register_distributed(registry: &mut AIPerfRegistry) -> Result<()> {
    DistributedHooksBundle::apply(registry)?;
    crate::kernel::distributed_hooks::set_global_distributed_hooks(Arc::new(
        DistributedExecutionHooksImpl,
    ));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::distributed::heartbeat::{
        HeartbeatAccumulator, HeartbeatCounters, HeartbeatSaturation,
    };
    use aiperf_core::protocol::runner_v2::{
        PhaseCompletionReasonV2, PhaseKindV2, PhaseLifecycleStateV2,
    };

    /// The production hooks publish the stored tokenizer-ready `name_or_path`
    /// decisions, the kernel handoff carries them to the workloads resolver
    /// seam, and the same-host map fills in only names the signal left
    /// undecided.
    #[test]
    fn stored_name_or_path_decisions_reach_the_tokenizer_resolver() {
        use aiperf_core::model::distributed::RESOLVED_TOKENIZER_NAME_OR_PATH_ENV;
        use aiperf_workloads::input::online_tokenizer::controller_name_or_path;
        if crate::distributed::test_isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(stored_name_or_path_decisions_reach_the_tokenizer_resolver)
            ),
            &[(RESOLVED_TOKENIZER_NAME_OR_PATH_ENV, None)],
        ) {
            return;
        }
        const LLAMA: &str = "meta-llama/Llama-3.1-8B";
        crate::distributed::worker_group::VELO_TOKENIZER_NAME_OR_PATH
            .set(std::collections::BTreeMap::from([
                ("online".to_owned(), Some(LLAMA.to_owned())),
                ("offline".to_owned(), None),
                ("hostile".to_owned(), Some("../../escape".to_owned())),
            ]))
            .unwrap();
        assert_eq!(
            DistributedExecutionHooksImpl.controller_tokenizer_name_or_path("online"),
            Some(Some(LLAMA.to_owned()))
        );
        assert_eq!(
            controller_name_or_path("online"),
            None,
            "no hooks installed"
        );

        crate::kernel::distributed_hooks::set_global_distributed_hooks(Arc::new(
            DistributedExecutionHooksImpl,
        ));
        assert_eq!(
            controller_name_or_path("online"),
            Some(Some(LLAMA.to_owned()))
        );
        assert_eq!(controller_name_or_path("offline"), Some(None));
        assert_eq!(controller_name_or_path("hostile"), None);
        assert_eq!(controller_name_or_path("absent"), None);

        // SAFETY: this test runs in its own child process (ran_in_child); the
        // process-global environment is not shared with any other test.
        unsafe {
            std::env::set_var(
                RESOLVED_TOKENIZER_NAME_OR_PATH_ENV,
                serde_json::json!({"absent": null, "online": null}).to_string(),
            );
        }
        assert_eq!(controller_name_or_path("absent"), Some(None));
        assert_eq!(
            controller_name_or_path("online"),
            Some(Some(LLAMA.to_owned())),
            "the signal's decision wins"
        );
    }

    #[test]
    fn only_startup_registration_initializes_global_hooks() {
        assert!(crate::kernel::distributed_hooks::global_distributed_hooks().is_none());

        let mut disposable = AIPerfRegistry::empty_or_base();
        DistributedHooksBundle::apply(&mut disposable).expect("bundle composition must succeed");
        assert!(disposable.distributed_hooks().is_some());
        assert!(crate::kernel::distributed_hooks::global_distributed_hooks().is_none());

        let mut startup = AIPerfRegistry::empty_or_base();
        register_distributed(&mut startup).expect("startup composition must succeed");
        assert!(startup.distributed_hooks().is_some());
        assert!(crate::kernel::distributed_hooks::global_distributed_hooks().is_some());
    }

    #[test]
    fn runtime_live_observation_maps_losslessly_to_the_distributed_wire_state() {
        let heartbeat = HeartbeatAccumulator::new().snapshot(
            17,
            HeartbeatCounters {
                issued: 9,
                completed: 7,
                errored: 1,
            },
            HeartbeatSaturation {
                in_flight: 1,
                concurrency_limit: 4,
            },
        );
        let observation = DistributedWorkerGroupLiveObservation {
            observed_at_ns: 17,
            phases: vec![
                crate::kernel::distributed_hooks::DistributedWorkerGroupPhaseState {
                    phase_index: 2,
                    phase_name: "profiling".to_string(),
                    phase_kind: PhaseKindV2::Profiling,
                    revision: 3,
                    state: PhaseLifecycleStateV2::Complete,
                    observed_at_ns: 17,
                    completion_reason: Some(PhaseCompletionReasonV2::Completed),
                    progress: None,
                },
            ],
            heartbeat: heartbeat.clone(),
            records_folded: 11,
        };

        let (observed_at_ns, phases, accumulator, records_folded) =
            map_live_observation(observation);
        assert_eq!(observed_at_ns, 17);
        assert_eq!(accumulator.schema_version, 1);
        assert_eq!(accumulator.heartbeat, heartbeat);
        assert_eq!(records_folded, 11);
        assert_eq!(phases.len(), 1);
        assert_eq!(phases[0].phase_index, 2);
        assert_eq!(phases[0].phase_name, "profiling");
        assert_eq!(phases[0].phase_kind, PhaseKindV2::Profiling);
        assert_eq!(phases[0].revision, 3);
        assert_eq!(phases[0].state, PhaseLifecycleStateV2::Complete);
        assert_eq!(
            phases[0].completion_reason,
            Some(PhaseCompletionReasonV2::Completed)
        );
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct DistributedExecutionHooksImpl;

crate::register_distributed_hooks!(
    crate::runtime::extensions::declaration::DistributedHooksRegistration {
        bundle_type_id: crate::distributed::extensions::distributed_hooks_bundle_type_id,
        origin: aiperf_workloads::scheduling::extensions::declaration::DeclarationOrigin {
            package: env!("CARGO_PKG_NAME"),
            version: aiperf_core::version::VERSION,
            module: module_path!(),
            line: line!(),
            column: column!(),
            implementation: "DistributedExecutionHooksImpl",
        },
        id: "aiperf.distributed",
        register: |registry| {
            crate::runtime::extensions::declaration::register_declared_distributed_hooks(
                registry,
                "aiperf.distributed",
                Arc::new(DistributedExecutionHooksImpl),
            )
        },
    }
);

#[async_trait::async_trait(?Send)]
impl DistributedExecutionHooks for DistributedExecutionHooksImpl {
    async fn ship_artifacts_if_enabled(
        &self,
        worker_group_dir: &Path,
        artifacts: &ArtifactSpec,
        additional_relatives: &[PathBuf],
    ) -> Result<()> {
        crate::distributed::worker_group::ship_artifacts_if_enabled(
            worker_group_dir,
            artifacts,
            additional_relatives,
        )
        .await
    }

    fn wait_for_terminal_write_test_gate(&self, worker_group_dir: &Path) -> Result<()> {
        crate::distributed::worker_group::wait_for_terminal_write_test_gate(worker_group_dir)
    }

    fn has_artifact_upload_barrier(
        &self,
        artifacts: &ArtifactSpec,
        additional_relatives: &[PathBuf],
    ) -> Result<bool> {
        crate::distributed::worker_group::has_artifact_upload_barrier(
            artifacts,
            additional_relatives,
        )
    }

    fn records_shipper_from_env(&self) -> Result<Option<Box<dyn DistributedRecordsShipper>>> {
        Ok(WorkerGroupRecordsShipper::from_env()?
            .map(|shipper| Box::new(shipper) as Box<dyn DistributedRecordsShipper>))
    }

    fn stream_server_metrics_history(&self) -> bool {
        crate::distributed::worker_group::http_artifact_shipping_enabled()
            || aiperf_core::env::read_raw(
                crate::distributed::worker_group::launcher::DISTRIBUTED_LAUNCHER_ENV,
            )
            .ok()
            .flatten()
            .map(|launcher| launcher == "local")
            .unwrap_or(true)
    }

    fn worker_group_live_sink_from_env(
        &self,
        benchmark_id: &str,
    ) -> Result<Option<std::sync::Arc<dyn DistributedWorkerGroupLiveSink>>> {
        Ok(WorkerGroupLiveSnapshotSession::from_env(
            benchmark_id.to_owned(),
            crate::capture::execute::live_publisher::WORKER_GROUP_HEARTBEAT_INTERVAL,
        )?
        .map(|session| {
            std::sync::Arc::new(session) as std::sync::Arc<dyn DistributedWorkerGroupLiveSink>
        }))
    }

    fn request_checkpoint_sink_from_env(
        &self,
        _benchmark_id: &str,
        clock: std::rc::Rc<dyn aiperf_core::clock::Clock>,
    ) -> Result<
        Option<
            std::sync::Arc<dyn aiperf_results::records::request_checkpoint::RequestCheckpointSink>,
        >,
    > {
        Ok(
            crate::distributed::request_checkpoint::WorkerGroupRequestCheckpointSession::from_env(
                clock,
            )?
            .map(|session| {
                session
                    as std::sync::Arc<
                        dyn aiperf_results::records::request_checkpoint::RequestCheckpointSink,
                    >
            }),
        )
    }

    fn controller_resolved_tokenizer_repository(&self, name: &str) -> Option<String> {
        let repository = crate::distributed::worker_group::VELO_TOKENIZER_BUNDLES
            .get()
            .and_then(|bundles| {
                crate::distributed::worker_group::controller_bundle_repository(bundles, name)
            });
        if let Some(repository) = &repository {
            tracing::debug!(
                tokenizer_name = %name,
                repository = %repository,
                "using controller-resolved tokenizer repository from the tokenizer-ready signal"
            );
        }
        repository
    }

    fn controller_tokenizer_name_or_path(&self, name: &str) -> Option<Option<String>> {
        crate::distributed::worker_group::VELO_TOKENIZER_NAME_OR_PATH
            .get()
            .and_then(|decisions| {
                crate::distributed::worker_group::controller_name_or_path_decision(decisions, name)
            })
    }

    fn controller_shipped_tokenizer_directory(&self, name: &str) -> Option<String> {
        let directory = crate::distributed::worker_group::shipped_tokenizer_directory(name);
        if let Some(directory) = &directory {
            tracing::debug!(
                tokenizer_name = %name,
                directory = %directory,
                "using the controller-shipped tokenizer bundle directory"
            );
        }
        directory
    }

    async fn await_controller_phase_advance(&self, phase: &str) -> Result<()> {
        crate::distributed::worker_group::await_controller_phase_advance(phase).await
    }

    async fn controller_warmup_budget(&self, phase_name: &str) -> Result<i64> {
        crate::distributed::worker_group::controller_warmup_budget(phase_name).await
    }

    async fn send_controller_phase_signal(
        &self,
        phase: &str,
        signal: WorkerGroupPhaseSignal,
    ) -> Result<()> {
        let signal = match signal {
            WorkerGroupPhaseSignal::Ready => {
                crate::distributed::transport::WorkerGroupPhaseSignal::Ready
            }
            WorkerGroupPhaseSignal::Complete => {
                crate::distributed::transport::WorkerGroupPhaseSignal::Complete
            }
            WorkerGroupPhaseSignal::ReadyWithBudget { budget_ns } => {
                crate::distributed::transport::WorkerGroupPhaseSignal::ReadyWithBudget { budget_ns }
            }
            WorkerGroupPhaseSignal::Abort => {
                crate::distributed::transport::WorkerGroupPhaseSignal::Abort
            }
            WorkerGroupPhaseSignal::WarmupEnd => {
                crate::distributed::transport::WorkerGroupPhaseSignal::WarmupEnd
            }
        };
        crate::distributed::worker_group::send_controller_phase_signal(phase, signal).await
    }

    #[cfg(feature = "distributed")]
    async fn resolve_marker_floors(
        &self,
        benchmark_id: &str,
        worker_slots: u32,
        cancellation: aiperf_core::clock::cancellation::RunCancellation,
    ) -> Result<aiperf_core::model::distributed::marker_frontier::ResolvedMarkerFloors> {
        crate::distributed::worker_group::resolve_marker_floors(
            benchmark_id,
            worker_slots,
            cancellation,
        )
        .await
    }

    #[cfg(feature = "distributed")]
    async fn connect_credit_work_source(
        &self,
        worker_slots: u32,
    ) -> Result<Option<std::rc::Rc<dyn aiperf_workloads::scheduling::credit_work::CreditWorkSource>>>
    {
        crate::distributed::worker_group::connect_credit_work_source(worker_slots).await
    }
}

// `WorkerGroupPartitionPayload` is defined in
// `crate::kernel::distributed_hooks`, so the trait-method bodies below
// delegate to the shipper directly
// (`shipper.ship_payload(self)` /
// `shipper.ship_payload_waiting_for_report_commit(self)`) rather than
// calling through an extension trait on the payload type.
#[async_trait::async_trait(?Send)]
impl DistributedRecordsShipper for WorkerGroupRecordsShipper {
    fn ship(&self, payload: WorkerGroupPartitionPayload) -> Result<()> {
        self.ship_payload(payload)
    }

    async fn ship_waiting_for_report_commit(
        &self,
        payload: WorkerGroupPartitionPayload,
    ) -> Result<Box<dyn DistributedOtelDrainRelease>> {
        Ok(
            Box::new(self.ship_payload_waiting_for_report_commit(payload)?)
                as Box<dyn DistributedOtelDrainRelease>,
        )
    }
}

#[async_trait::async_trait(?Send)]
impl DistributedOtelDrainRelease for crate::distributed::worker_group::WorkerGroupOtelDrainRelease {
    async fn await_report_commit(
        &mut self,
        timeout: std::time::Duration,
        has_artifact_upload_barrier: bool,
    ) -> Result<bool> {
        crate::distributed::worker_group::WorkerGroupOtelDrainRelease::await_report_commit(
            self,
            timeout,
            has_artifact_upload_barrier,
        )
        .await
    }

    async fn acknowledge_drained(self: Box<Self>) -> Result<()> {
        crate::distributed::worker_group::WorkerGroupOtelDrainRelease::acknowledge_drained(*self)
            .await
    }
}

impl DistributedWorkerGroupLiveSink for WorkerGroupLiveSnapshotSession {
    fn offer(
        &self,
        observed_at_ns: i64,
        phases: Vec<crate::kernel::distributed_hooks::DistributedWorkerGroupPhaseState>,
        records_folded: u64,
        heartbeat: &mut dyn FnMut() -> MetricsHeartbeat,
    ) {
        let phases = map_phases(phases);
        if !self.is_snapshot_due(observed_at_ns) {
            // The cadence will drop this observation, but the controller's
            // final phase-revision drain still needs every phase it carries.
            self.note_phases(&phases, false);
            return;
        }
        self.offer_snapshot(
            observed_at_ns,
            phases,
            MergeableAccumulatorV2 {
                schema_version: 1,
                heartbeat: heartbeat(),
            },
            records_folded,
            false,
        );
    }

    fn finish(&self, observation: DistributedWorkerGroupLiveObservation) {
        // Measurements end here; watchdog liveness must span the later upload
        // and terminal carriage, until the run-scoped delivery owner closes it.
        let (observed_at_ns, phases, accumulator, records_folded) =
            map_live_observation(observation);
        self.offer_snapshot(observed_at_ns, phases, accumulator, records_folded, true);
    }

    fn finish_delivery(&self) {
        self.finish_delivery_once();
    }

    fn offer_gpu_telemetry(
        &self,
        gpus: Vec<aiperf_core::protocol::runner_v2::event::GpuTelemetryGpuV2>,
    ) {
        self.offer_gpus(gpus);
    }

    fn offer_memory_inventory(
        &self,
        census: aiperf_core::protocol::runner_v2::event::MemoryInventoryV2,
    ) {
        self.offer_memory(census);
    }
}

fn map_phases(
    phases: Vec<DistributedWorkerGroupPhaseState>,
) -> Vec<crate::distributed::worker_group::live::WorkerGroupPhaseStateV2> {
    phases
        .into_iter()
        .map(
            |phase| crate::distributed::worker_group::live::WorkerGroupPhaseStateV2 {
                phase_index: phase.phase_index,
                phase_name: phase.phase_name,
                phase_kind: phase.phase_kind,
                revision: phase.revision,
                state: phase.state,
                observed_at_ns: phase.observed_at_ns,
                completion_reason: phase.completion_reason,
                progress: phase.progress,
            },
        )
        .collect()
}

fn map_live_observation(
    observation: DistributedWorkerGroupLiveObservation,
) -> (
    i64,
    Vec<crate::distributed::worker_group::live::WorkerGroupPhaseStateV2>,
    MergeableAccumulatorV2,
    u64,
) {
    (
        observation.observed_at_ns,
        map_phases(observation.phases),
        MergeableAccumulatorV2 {
            schema_version: 1,
            heartbeat: observation.heartbeat,
        },
        observation.records_folded,
    )
}
