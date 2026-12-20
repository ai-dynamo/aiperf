// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Registered `shadow_replay` workload for the native streaming plane.
//!
//! `shadow_replay` is the workload identity under which a bounded streaming
//! run is authored. Its factory owns *capability agreement*: every refusal a
//! streaming run can make on the basis of what was selected — rather than what
//! was observed — happens here, before any source is polled, any endpoint is
//! contacted, and any streaming component is prepared.
//!
//! Three refusals are frozen into this generation:
//!
//! - Exactly one profiling phase. A warmup phase, or a second profiling phase,
//!   fails during validation. Generation one has no phase-handoff story for a
//!   streaming source, and discovering that mid-run would strand a partially
//!   consumed immutable snapshot.
//! - A Dynamo source/format composition is refused while its reconstruction
//!   factories are absent. The refusal is here rather than inside the pipeline
//!   so an unsupported selection never reaches execution.
//! - A resume whose committed synthesis authority disagrees with the authored
//!   plan is refused before component preparation. The frozen execution
//!   identity binds the authored synthesis profile and never changes; the
//!   authority is the separate resumable fact, and a mismatch means the
//!   restored state describes a different content lineage.

use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
    sync::Arc,
};

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

use aiperf_core::config::model::BenchmarkRun;
use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use aiperf_core::protocol::runner_v2::event::{MemoryInventoryClassV2, MemoryInventoryPointV2};
use aiperf_core::segment_store::LayeredSegmentBuilder;

use crate::kernel::{
    prepared_run::PreparedRunOutcome,
    run_requirements::{ValidatedTransportConfig, ValidatedWorkloadConfig, WorkloadRequirements},
};
use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
use aiperf_core::model::exchange::catalog::WorkloadDescriptor;
use aiperf_core::protocol::protocol_dto::PhaseSpec;
use aiperf_workloads::streaming::{
    action::{
        DatasetActionSchema, PreparedStreamingActionBinding, StreamingActionBindingSet,
        StreamingActionHost, StreamingActionSinkPrepareContext, canonical_action_schema,
    },
    budget::{BudgetLimits, StreamingResourceBudget},
    format::{DecodeBatchBudget, StreamingFormatPrepareContext},
    identity::{ContentDigest, ImmutableObjectIdentity, LogicalReplayRunId, RunIncarnationId},
    placement::local_placement_binding,
    progress::StreamRunIdentity,
    reliability::{BudgetOwnedStreamingIssueReporter, StreamingIssueReporter},
    session::StreamingSessionPrepareContext,
    snapshot::PreparedStreamingSnapshot,
    source::{AcquisitionBudget, StreamingSourcePrepareContext, streaming_stop_channel},
    unit::DatasetActionKind,
};
use {
    crate::request::native_transport::NativeTransportExecution,
    crate::request::streaming_action_binding::ReplaySchedule,
    crate::request::streaming_action_binding::ScheduledRequestWorkerContext,
    crate::request::streaming_pipeline::PreparedStreamingComponents,
    crate::request::streaming_pipeline::StreamingPhaseContext,
    crate::request::streaming_pipeline::StreamingPipeline,
    crate::request::streaming_pipeline::StreamingPipelineLimits,
    crate::runtime::extensions::AIPerfRegistry,
    crate::runtime::extensions::declaration::WorkloadFactoryBindings,
    crate::runtime::online_execution::resolve_native_execution,
    crate::runtime::online_execution::typed_transport,
    crate::runtime::registry::PreparedRunnerOperation, crate::runtime::registry::RunContext,
    crate::runtime::registry::WorkloadFactory,
    aiperf_workloads::input::execution_input::DatasetStreamsSpecV2,
    aiperf_workloads::input::execution_input::ReplayTimeModeV2,
    aiperf_workloads::input::execution_input::dataset_streams_for_run,
};

#[cfg(feature = "test-util")]
#[doc(hidden)]
pub mod integration_support;

/// Nanoseconds between the pipeline's reliability-report drain ticks.
///
/// The drain is a bounded synchronous ring sweep, so a one-second cadence keeps
/// adapter-submitted reports bounded without adding a timer to the hot path.
const REPORT_DRAIN_INTERVAL_NS: i64 = 1_000_000_000;

/// Registry metadata for the executable streaming shadow-replay workload.
pub static SHADOW_REPLAY_WORKLOAD_DESCRIPTOR: WorkloadDescriptor = WorkloadDescriptor {
    id: "shadow_replay",
    description: "Bounded streaming shadow replay over the native session and action plane",
};

/// Source and format factory identifiers whose Dynamo composition is not yet
/// executable, because canonical content reconstruction has no registered
/// factory in this generation.
const DYNAMO_COMPOSITION_IDS: &[&str] = &["dynamo", "streaming_dynamo"];

/// Whether the run's session authority is bound to a synthesis
/// profile.
///
/// The *frozen execution identity* binds the authored synthesis profile and
/// never changes. This authority is the separate, resumable fact: resume
/// compares it before component preparation and never mutates the frozen
/// plan.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SynthesisAuthority {
    /// No synthesis factory participated; content came from the source verbatim.
    Unbound,
    /// A synthesis factory participated under the named session-program digest.
    Bound {
        /// Digest of the session program that bound the authority.
        session_program_digest: ContentDigest,
    },
}

impl SynthesisAuthority {
    /// Refuse a restored authority that disagrees with the authored plan.
    ///
    /// Called before any component is prepared, so a mismatched resume leaves
    /// every component untouched and the frozen plan byte-unchanged.
    pub fn accept_restored(&self, restored: &Self) -> Result<()> {
        if self == restored {
            return Ok(());
        }
        bail!(
            "restored synthesis authority {restored:?} does not match the authored plan's \
             {self:?}; the committed state describes a different content lineage"
        )
    }
}

/// Strict authored configuration for a shadow-replay run.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShadowReplayWorkloadConfigV2 {
    /// Number of local execution workers.
    pub worker_count: usize,
    /// Streaming source factory identifier.
    pub source: String,
    /// Streaming format factory identifier.
    pub format: String,
    /// Streaming session program identifier.
    pub session_program: String,
    /// Ordered phase objects; generation one accepts exactly one profiling phase.
    pub phases: Vec<PhaseSpec>,
    /// Final reliability policy digest recorded in execution-plan agreement.
    ///
    /// Present in the plan so a pipeline whose reporter resolves a different
    /// policy is refused before the first source poll rather than running under
    /// a policy nobody agreed to.
    pub reliability_policy_digest: ContentDigest,
    /// Authored synthesis authority for this run.
    #[serde(default = "unbound_authority")]
    pub synthesis_authority: SynthesisAuthority,
}

fn unbound_authority() -> SynthesisAuthority {
    SynthesisAuthority::Unbound
}

/// Resolve both replay scheduling and summary dating from the *same* captured
/// run anchor. Relative replay can proceed without UTC; absolute replay cannot.
fn replay_time_basis(
    mode: ReplayTimeModeV2,
    duration_ns: Option<i64>,
    start_ns: i64,
    run_utc_anchor: Result<
        aiperf_core::clock::UtcMonotonicAnchor,
        aiperf_core::clock::ClockAnchorError,
    >,
) -> Result<(ReplaySchedule, Option<i64>)> {
    let schedule = match mode {
        ReplayTimeModeV2::Relative => ReplaySchedule::Relative { duration_ns },
        ReplayTimeModeV2::Absolute => ReplaySchedule::Absolute(
            run_utc_anchor
                .as_ref()
                .copied()
                .map_err(|error| anyhow!("capturing the shadow-replay UTC anchor: {error}"))?,
        ),
    };
    let origin_utc_ns = match run_utc_anchor {
        Ok(anchor) => crate::kernel::worker_group_origin::run_origin_utc_ns(Some(anchor), start_ns),
        Err(error) => {
            tracing::warn!(%error, "summary run times omitted: no run UTC anchor");
            None
        }
    };
    Ok((schedule, origin_utc_ns))
}

// `PhaseSpec` is not `Debug`, and the authored phase objects are not what a
// diagnostic needs anyway: the selection and phase count are.
impl std::fmt::Debug for ShadowReplayWorkloadConfigV2 {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ShadowReplayWorkloadConfigV2")
            .field("worker_count", &self.worker_count)
            .field("source", &self.source)
            .field("format", &self.format)
            .field("session_program", &self.session_program)
            .field("phase_count", &self.phases.len())
            .finish_non_exhaustive()
    }
}

/// Refuse anything but exactly one profiling phase.
///
/// Generation one has no phase-handoff story for an immutable streaming
/// snapshot, so warmup plus live profile — and two profiling phases — are
/// capability failures rather than run-time surprises.
pub fn ensure_single_profiling_phase(phases: &[PhaseSpec]) -> Result<()> {
    let warmup_count = phases
        .iter()
        .filter(|phase| phase.common().is_warmup())
        .count();
    if warmup_count > 0 {
        bail!(
            "shadow_replay accepts no warmup phase, but {warmup_count} were authored; a streaming \
             source cannot be replayed across a phase handoff in this generation"
        );
    }
    match phases.len() {
        1 => Ok(()),
        0 => bail!("shadow_replay requires exactly one profiling phase, but none was authored"),
        other => {
            bail!("shadow_replay accepts exactly one profiling phase, but {other} were authored")
        }
    }
}

/// Refuse a Dynamo source/format composition while its factories are absent.
pub fn ensure_supported_composition(source: &str, format: &str) -> Result<()> {
    for (role, id) in [("source", source), ("format", format)] {
        if DYNAMO_COMPOSITION_IDS.contains(&id) {
            bail!(
                "shadow_replay cannot execute the Dynamo {role} {id:?}: canonical content \
                 reconstruction has no registered factory in this generation"
            );
        }
    }
    Ok(())
}

/// Refuse a plan whose recorded policy digest is not the resolved one.
///
/// This is the amendment's agreement check: the digest travels in the frozen
/// plan, so a reporter resolved from a different policy is caught before the
/// pipeline polls a source or issues a request.
pub fn ensure_reliability_policy_agreement(
    planned: &ContentDigest,
    resolved: &ContentDigest,
) -> Result<()> {
    if planned == resolved {
        return Ok(());
    }
    bail!(
        "resolved reliability policy digest does not match the digest recorded in the frozen \
         execution plan; no adapter or workload default may replace the agreed policy"
    )
}

/// Registered factory for the executable streaming workload.
#[derive(Debug, Default)]
struct ShadowReplayWorkloadFactoryV2;

fn shadow_replay_workload_factory(_: &WorkloadFactoryBindings) -> Result<Arc<dyn WorkloadFactory>> {
    Ok(Arc::new(ShadowReplayWorkloadFactoryV2))
}

crate::register_workload!(
    crate::runtime::extensions::declaration::WorkloadRegistration {
        bundle_type_id: crate::runtime::extensions::builtin_streaming_workloads_bundle_type_id,
        origin: aiperf_workloads::scheduling::extensions::declaration::DeclarationOrigin {
            package: env!("CARGO_PKG_NAME"),
            version: aiperf_core::version::VERSION,
            module: module_path!(),
            line: line!(),
            column: column!(),
            implementation: "ShadowReplayWorkloadFactoryV2",
        },
        id: "shadow_replay",
        register: |registry, bindings| {
            crate::runtime::extensions::declaration::register_declared_workload(
                registry,
                "shadow_replay",
                shadow_replay_workload_factory(bindings)?,
            )
        },
    }
);

impl WorkloadFactory for ShadowReplayWorkloadFactoryV2 {
    fn descriptor(&self) -> &'static WorkloadDescriptor {
        &SHADOW_REPLAY_WORKLOAD_DESCRIPTOR
    }

    fn validate(&self, authored: &RawValue) -> Result<Box<dyn ValidatedWorkloadConfig>> {
        let config: ShadowReplayWorkloadConfigV2 = serde_json::from_str(authored.get())
            .map_err(|error| anyhow::anyhow!("shadow_replay workload config: {error}"))?;
        if config.worker_count == 0 {
            bail!("shadow_replay requires at least one worker");
        }
        ensure_single_profiling_phase(&config.phases)?;
        ensure_supported_composition(&config.source, &config.format)?;
        Ok(Box::new(config))
    }

    fn requirements(&self, _config: &dyn ValidatedWorkloadConfig) -> Result<WorkloadRequirements> {
        // Streaming shadow replay reaches an ordinary inference endpoint, so it
        // asks for no transport feature the scheduled workload does not. It does
        // require the stream resource: `WorkloadRequirements::default()` carries
        // the inference matrix, which forbids it.
        Ok(WorkloadRequirements {
            resources: crate::kernel::run_requirements::ResourceRequirementsV2::shadow_replay(),
            ..crate::kernel::run_requirements::WorkloadRequirements::default()
        })
    }

    fn validate_run(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        transport: &dyn ValidatedTransportConfig,
        workload: &dyn ValidatedWorkloadConfig,
        _transport_id: &str,
    ) -> Result<()> {
        // Shadow replay reaches an inference endpoint through the same
        // request-executor seam the scheduled workload uses, so it must run the
        // resolved transport binding's own static validation here. Without this
        // the gRPC capability gate — and the older scheme, sidecar, and
        // client-policy checks — would be skipped on this path, and a gRPC
        // profile selecting an endpoint with no byte-native gRPC operation would
        // start and fail every dispatch late instead of being refused up front.
        // A transport that resolves to no binding is left to `prepare_operation`,
        // which owns the seam requirement and its diagnostic.
        if let Some(binding) = resolve_native_execution(context, transport, typed_transport(run)?)?
        {
            binding.validate_run(run, &context.endpoint_profile_set())?;
        }
        let config = shadow_replay_config(workload)?;
        let streams = authored_streams(run)?;
        ensure_single_profiling_phase(&config.phases)?;
        ensure_supported_composition(&config.source, &config.format)?;

        let registry = context.product_registry();
        let selection = ShadowReplaySelection {
            source: config.source.clone(),
            format: config.format.clone(),
            session_program: config.session_program.clone(),
        };
        selection.ensure_registered(&registered_streaming_ids(registry))?;

        // The selected stream must be the one the workload names, so the
        // authored component ids and the resource's own selection cannot drift.
        let stream = selected_stream(&streams)?;
        for (role, authored, selected) in [
            ("source", &config.source, stream.source.id.as_str()),
            ("format", &config.format, stream.format.id.as_str()),
            (
                "session program",
                &config.session_program,
                stream.session_program.id.as_str(),
            ),
        ] {
            if authored != selected {
                bail!(
                    "shadow_replay workload selected the {role} {authored:?} but its dataset \
                     stream selected {selected:?}"
                );
            }
        }

        // The resolved reliability policy must be the digest the frozen plan
        // recorded: no adapter or workload default may replace the agreed policy.
        let policy = aiperf_workloads::input::streaming_policy::prepare_streaming_policy(
            &streams.reliability,
        )
        .map_err(|error| anyhow!("run.resources.dataset_streams.reliability: {error:?}"))?;
        ensure_reliability_policy_agreement(&config.reliability_policy_digest, policy.digest())
    }

    fn materialize_prepared_input(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        workload: Box<dyn ValidatedWorkloadConfig>,
    ) -> Result<crate::runtime::registry::MaterializedWorkloadInput> {
        let config = shadow_replay_config(workload.as_ref())?;
        let streams = authored_streams(run)?;
        let stream = selected_stream(&streams)?;
        ensure_supported_composition(&config.source, &config.format)?;
        ensure_finite_archive_source(stream)?;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .context("building streaming archive materialization runtime")?;
        let local = tokio::task::LocalSet::new();
        let snapshot = local.block_on(
            &runtime,
            capture_finite_stream(run, context, &streams, stream),
        )?;
        let snapshot = crate::phase::precache::RuntimePreparedInputSnapshot::from_streaming(
            &stream.id, &snapshot,
        )?;
        Ok(crate::runtime::registry::MaterializedWorkloadInput {
            snapshot,
            tokenizer: None,
        })
    }

    fn prepare_with_restored_streaming(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        transport: Box<dyn ValidatedTransportConfig>,
        workload: Box<dyn ValidatedWorkloadConfig>,
        transport_id: &str,
        snapshot: Arc<PreparedStreamingSnapshot>,
    ) -> Result<Box<dyn PreparedRunnerOperation>> {
        snapshot.validate()?;
        let stream = selected_stream(&authored_streams(run)?)?.clone();
        ensure_finite_archive_source(&stream)?;
        let format = context
            .product_registry()
            .stream_format_factory(stream.format.id.as_str())
            .ok_or_else(|| anyhow!("streaming format {:?} is not registered", stream.format.id))?;
        ensure!(
            snapshot.format_digest == format.descriptor().semantic_digest,
            "streaming archive format identity differs from selected decoder"
        );
        self.prepare_operation(
            run,
            context,
            transport,
            workload,
            transport_id,
            Some(snapshot),
        )
    }

    fn prepare_with_context(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        transport: Box<dyn ValidatedTransportConfig>,
        workload: Box<dyn ValidatedWorkloadConfig>,
        transport_id: &str,
    ) -> Result<Box<dyn PreparedRunnerOperation>> {
        self.prepare_operation(run, context, transport, workload, transport_id, None)
    }
}

impl ShadowReplayWorkloadFactoryV2 {
    fn prepare_operation(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        transport: Box<dyn ValidatedTransportConfig>,
        workload: Box<dyn ValidatedWorkloadConfig>,
        transport_id: &str,
        restored: Option<Arc<PreparedStreamingSnapshot>>,
    ) -> Result<Box<dyn PreparedRunnerOperation>> {
        let binding = resolve_native_execution(
            context,
            transport.as_ref(),
            crate::runtime::online_execution::typed_transport(run)?,
        )?
        .ok_or_else(|| {
            anyhow!(
                "transport {transport_id:?} does not drive the request-executor seam, which \
                 shadow replay requires"
            )
        })?;
        let config = shadow_replay_config(workload.as_ref())?;
        let streams = authored_streams(run)?.clone();
        let phase = config
            .phases
            .first()
            .ok_or_else(|| anyhow!("shadow_replay requires one phase"))?
            .common();
        ensure!(
            !phase
                .sessions
                .is_some_and(aiperf_core::config::model::phase::PhaseSessions::is_all),
            "shadow replay does not support sessions: all without a resolved finite stream \
             inventory; use a numeric sessions bound, requests, or duration"
        );
        let stop = aiperf_workloads::timing::StopConfig {
            total_expected_requests: phase.requests,
            expected_num_sessions: phase
                .sessions
                .and_then(aiperf_core::config::model::phase::PhaseSessions::count),
            expected_duration_ns: phase
                .duration
                .map(aiperf_workloads::scheduling::time_units::seconds_to_ns)
                .transpose()?,
        };
        let profile = context.default_endpoint_profile()?.clone();
        let model = run
            .cfg
            .models
            .as_ref()
            .ok_or_else(|| anyhow!("shadow_replay requires run.cfg.models"))?
            .items
            .first()
            .map(|model| model.name.clone())
            .ok_or_else(|| anyhow!("shadow_replay requires at least one authored model"))?;

        Ok(Box::new(ShadowReplayPreparedOperation {
            run_identity: stream_run_identity(&run.benchmark_id),
            run_seed: run.random_seed.unwrap_or(0),
            benchmark_id: run.benchmark_id.clone(),
            artifact_dir: run.artifact_dir.clone(),
            live_publisher: context.live_publisher(),
            synthesis_authority: config.synthesis_authority.clone(),
            max_actions: stop.total_expected_requests,
            stop,
            streams,
            binding,
            product_registry: context.product_registry_handle(),
            transport_id: transport_id.to_owned(),
            endpoint_registry: context.product_registry().endpoints().clone(),
            endpoint_profiles: context.endpoint_profiles_handle(),
            endpoint_urls: profile.config.urls.clone(),
            default_profile: profile,
            model,
            // execute() always drives source I/O with RealClock, even when a
            // dry-run transport authors clock: sim. Report the executed clock.
            run_metadata: BTreeMap::from([("clock".to_owned(), "real".to_owned())]),
            restored,
        }))
    }
}

/// Downcast one validated workload config to this workload's own type.
fn shadow_replay_config(
    config: &dyn ValidatedWorkloadConfig,
) -> Result<&ShadowReplayWorkloadConfigV2> {
    crate::kernel::run_requirements::ValidatedWorkloadConfig::as_any(config)
        .downcast_ref::<ShadowReplayWorkloadConfigV2>()
        .ok_or_else(|| anyhow!("shadow_replay workload received a different config type"))
}

/// Project the typed dataset-stream resource a shadow run requires.
fn authored_streams(run: &BenchmarkRun) -> Result<DatasetStreamsSpecV2> {
    dataset_streams_for_run(run)?.ok_or_else(|| {
        anyhow!(
            "shadow_replay requires the run's `dataset_streams` resource, which was not authored"
        )
    })
}

/// Resolve the one stream `shadow_replay.stream` names.
fn selected_stream(
    streams: &DatasetStreamsSpecV2,
) -> Result<&aiperf_workloads::input::execution_input::DatasetStreamSpecV2> {
    let selected = streams.shadow_replay.stream.as_str();
    streams
        .items
        .iter()
        .find(|item| item.id == selected)
        .ok_or_else(|| anyhow!("shadow_replay.stream {selected:?} names no configured stream"))
}

/// Only source policies with a proven terminal inventory can be archived.
/// Check the authored mode before preparing (and especially opening) the source.
fn ensure_finite_archive_source(
    stream: &aiperf_workloads::input::execution_input::DatasetStreamSpecV2,
) -> Result<()> {
    let mode = stream.source.config.get();
    let config: serde_json::Value = serde_json::from_str(mode)?;
    let kind = config
        .pointer("/mode/kind")
        .and_then(serde_json::Value::as_str);
    ensure!(
        stream.source.id.as_str() == "local" && matches!(kind, Some("finite" | "reference")),
        "streaming cache requires a finite local or reference source; follow sources (even with a seal marker) cannot be archived"
    );
    Ok(())
}

async fn capture_finite_stream(
    run: &BenchmarkRun,
    context: &RunContext,
    streams: &DatasetStreamsSpecV2,
    stream: &aiperf_workloads::input::execution_input::DatasetStreamSpecV2,
) -> Result<PreparedStreamingSnapshot> {
    let run = stream_run_identity(&run.benchmark_id);
    let semantic = semantic_digest(
        b"aiperf.stream.semantic.v1",
        &[
            stream.id.as_bytes(),
            stream.source.id.as_str().as_bytes(),
            stream.format.id.as_str().as_bytes(),
            stream.session_program.id.as_str().as_bytes(),
        ],
    );
    let limits = &stream.limits;
    let disk = limits.state_disk.max(1);
    let acquisition = AcquisitionBudget::new(
        budget(limits.acquired_partitions, limits.decoded_bytes)?,
        budget(limits.acquired_partitions, disk)?,
    );
    let (fragments, decode_batch) = finite_capture_budget(limits)?;
    let policy =
        aiperf_workloads::input::streaming_policy::prepare_streaming_policy(&streams.reliability)
            .map_err(|error| anyhow!("streaming reliability: {error:?}"))?;
    let reporter = BudgetOwnedStreamingIssueReporter::new(
        run,
        policy,
        budget(limits.decoded_fragments, limits.state_memory)?,
    )
    .map_err(|error| anyhow!("streaming issue reporter: {error:?}"))?;
    let issue_reporter = reporter.handle();
    let registry = context.product_registry();
    let source_factory = registry
        .stream_source_factory(stream.source.id.as_str())
        .ok_or_else(|| anyhow!("streaming source {:?} is not registered", stream.source.id))?;
    let source_config = source_factory
        .validate(&stream.source.config)
        .map_err(|error| anyhow!("streaming source config: {error:?}"))?;
    let clock: Rc<dyn aiperf_core::clock::Clock> =
        aiperf_core::clock::RealClock::from_anchor(aiperf_core::clock::RealClockAnchor::now());
    let source = source_factory
        .prepare(
            source_config,
            &StreamingSourcePrepareContext {
                run,
                stream_semantic_digest: semantic,
                clock,
                acquisition_budget: acquisition.clone(),
                issue_reporter: issue_reporter.clone(),
            },
        )
        .map_err(|error| anyhow!("preparing streaming source: {error:?}"))?;
    let (_, stop) = streaming_stop_channel();
    let opened = source
        .open(stop)
        .await
        .map_err(|error| anyhow!("opening streaming source: {error:?}"))?;
    let format_factory = registry
        .stream_format_factory(stream.format.id.as_str())
        .ok_or_else(|| anyhow!("streaming format {:?} is not registered", stream.format.id))?;
    let format_config = format_factory
        .validate(&stream.format.config, source_factory.descriptor())
        .map_err(|error| anyhow!("streaming format config: {error:?}"))?;
    let format = format_factory
        .prepare(
            format_config,
            &StreamingFormatPrepareContext {
                run,
                stream_semantic_digest: semantic,
                issue_reporter,
                fragment_budget: fragments,
                acquisition_budget: acquisition.clone(),
            },
        )
        .map_err(|error| anyhow!("preparing streaming format: {error:?}"))?;
    PreparedStreamingSnapshot::capture(opened.source, format, &acquisition, decode_batch).await
}

/// Reserve the paired-fragment and cursor leases before pulling a finite batch.
/// Baseten can hold both halves of one row until the decoder chooses which half
/// to defer, even when the requested batch contains just one fragment. Moving
/// the deferred payload into the cursor releases its fragment lease, leaving
/// only the emitted turn and payload-bearing cursor while that cursor acquires.
fn finite_capture_budget(
    limits: &aiperf_workloads::input::execution_input::StreamLimitsSpecV2,
) -> Result<(StreamingResourceBudget, DecodeBatchBudget)> {
    let fragments = budget(
        limits.decoded_fragments.max(3),
        limits
            .decoded_bytes
            .checked_mul(2)
            .and_then(|bytes| bytes.checked_add(4096))
            .context("streaming archive decoder headroom exceeds byte capacity")?,
    )?;
    Ok((
        fragments,
        DecodeBatchBudget {
            max_fragments: 1,
            max_bytes: usize::try_from(limits.decoded_bytes)?,
        },
    ))
}

/// Collect every registered streaming source, format, and session-program id.
fn registered_streaming_ids(registry: &AIPerfRegistry) -> BTreeSet<String> {
    registry
        .stream_source_descriptors()
        .iter()
        .map(|descriptor| descriptor.id)
        .chain(
            registry
                .stream_format_descriptors()
                .iter()
                .map(|descriptor| descriptor.id),
        )
        .chain(
            registry
                .stream_session_program_descriptors()
                .iter()
                .map(|descriptor| descriptor.id),
        )
        .map(str::to_owned)
        .collect()
}

/// Derive this run's stable logical replay identity from its benchmark id.
///
/// The identity must be reproducible across a restart so a resumed incarnation
/// names the same logical run; hashing the authored benchmark id gives that
/// without inventing a second authored field.
fn stream_run_identity(benchmark_id: &str) -> StreamRunIdentity {
    let digest = blake3::hash(benchmark_id.as_bytes());
    StreamRunIdentity::new(LogicalReplayRunId::from_bytes(*digest.as_bytes()))
}

/// Derive one stable semantic digest from a domain tag and its inputs.
fn semantic_digest(domain: &[u8], parts: &[&[u8]]) -> ContentDigest {
    let mut hasher = blake3::Hasher::new();
    hasher.update(domain);
    for part in parts {
        hasher.update(&(part.len() as u64).to_le_bytes());
        hasher.update(part);
    }
    ContentDigest::from_bytes(*hasher.finalize().as_bytes())
}

/// Size session state for coordinator retention, emitted-action content and a
/// flat transport-session lease per accepted fragment. Trie lowerer/session
/// retention may outlive a decode batch; this is a whole-run item bound, not a
/// promise that arbitrary traces fit. Byte charges share `state_memory`.
fn session_state_item_capacity(decoded_fragments: u64) -> Result<u64> {
    decoded_fragments
        .checked_mul(3)
        .context("session state item capacity")
}

/// Build one bounded budget, refusing a capacity this host cannot address.
fn budget(max_items: u64, max_bytes: u64) -> Result<StreamingResourceBudget> {
    let max_items = usize::try_from(max_items).context("streaming item capacity")?;
    let max_bytes = usize::try_from(max_bytes).context("streaming byte capacity")?;
    StreamingResourceBudget::new(BudgetLimits {
        max_items,
        max_bytes,
    })
    .map_err(|error| anyhow!("streaming budget: {error:?}"))
}

/// One fully resolved shadow-replay run awaiting execution.
///
/// Everything retained here is `Send`: the worker-local pipeline — its clock,
/// issuer, prepared endpoint table, source, format, session, and action host —
/// is composed inside [`PreparedRunnerOperation::execute`], on the current-thread
/// runtime that will drive it. Composing it earlier would root `Rc` state on a
/// thread that never runs the pipeline.
struct ShadowReplayPreparedOperation {
    run_seed: u64,
    run_identity: StreamRunIdentity,
    benchmark_id: String,
    artifact_dir: std::path::PathBuf,
    live_publisher: Option<crate::capture::execute::live_publisher::LivePublisherInputs>,
    synthesis_authority: SynthesisAuthority,
    max_actions: Option<u64>,
    stop: aiperf_workloads::timing::StopConfig,
    streams: DatasetStreamsSpecV2,
    binding: Arc<dyn NativeTransportExecution>,
    product_registry: Arc<AIPerfRegistry>,
    transport_id: String,
    endpoint_registry: aiperf_core::endpoints::EndpointRegistry,
    endpoint_profiles: Arc<Vec<ValidatedEndpointProfileV2>>,
    endpoint_urls: Vec<String>,
    default_profile: ValidatedEndpointProfileV2,
    model: String,
    run_metadata: BTreeMap<String, String>,
    restored: Option<Arc<PreparedStreamingSnapshot>>,
}

impl std::fmt::Debug for ShadowReplayPreparedOperation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ShadowReplayPreparedOperation")
            .field("run", &self.run_identity)
            .field("stream", &self.streams.shadow_replay.stream)
            .field("model", &self.model)
            .finish_non_exhaustive()
    }
}

impl PreparedRunnerOperation for ShadowReplayPreparedOperation {
    fn execute(
        self: Box<Self>,
        transaction: &mut dyn crate::runtime::registry::PreparedRunTransaction,
    ) -> Result<crate::runtime::registry::PreparedRunReceipt> {
        // Shadow replay reads live source partitions (file I/O, network), so it
        // always needs a real I/O reactor.  Virtual-clock (SimClock) cannot be
        // used here: drive_sim creates a runtime without enable_all(), which
        // means I/O futures park without a waker and the DES pump declares
        // deadlock immediately.  Dry-run token-timing sleeps are real wall-clock
        // sleeps (10ms TTFT, 2ms ITL) — short enough for test purposes.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .context("building the shadow-replay execution runtime")?;
        let local = tokio::task::LocalSet::new();
        let clock =
            aiperf_core::clock::RealClock::from_anchor(aiperf_core::clock::RealClockAnchor::now());
        // Keep the run-sized future out of LocalSet's generic root wrappers:
        // their retained stack frames otherwise consume the HTTP tasks' stack.
        // This is one allocation per run, not per dispatched request.
        let outcome = local.block_on(&runtime, Box::pin(self.run_pipeline(clock)))?;
        let committed = transaction.commit_authoritative(outcome)?;
        transaction.finish(committed)
    }
}

type StreamingIssuer = (
    crate::kernel::native_measurement::NativeMeasuredRuntime,
    Rc<dyn aiperf_core::request_execution::dispatch::RequestExecutor>,
    Rc<crate::capture::execute::capture_service::reports::CaptureReportPump>,
);

impl ShadowReplayPreparedOperation {
    /// Observe only the owners still present at this cut, on one caller tracker.
    /// Missing live-writer and executor visitors stay explicitly untracked.
    fn publish_memory_inventory(
        &self,
        sink: Option<&dyn aiperf_workloads::scheduling::memory_inventory::MemoryInventorySink>,
        point: MemoryInventoryPointV2,
        graph: Option<&crate::graph::streaming_graph_dispatch::StreamingGraphRunGuard>,
        pipeline: Option<&StreamingPipeline>,
        builder: &Rc<RefCell<LayeredSegmentBuilder>>,
        programs: &Rc<RefCell<aiperf_core::segment_store::program::ProgramBuilder>>,
    ) {
        let Some(sink) = sink else {
            return;
        };
        let mut tracker = MemoryTracker::default();
        tracker.inline_value("streaming.prepared_operation", self);
        tracker.unknown("streaming.prepared_operation.children");
        if let Some(graph) = graph {
            graph.record_identity_memory(&mut tracker);
        }
        if let Some(pipeline) = pipeline {
            tracker.inline_value("streaming.pipeline", pipeline);
            pipeline.record_memory(&mut tracker);
        }
        // Count the real writer shells once without borrowing, freezing, or
        // inventing backing sizes. Neither shell establishes SharedStore coverage.
        if tracker.enter_local(builder) {
            tracker.inline_value("streaming.assembly.content_writer_cell", builder.as_ref());
        }
        if tracker.enter_local(programs) {
            tracker.inline_value("streaming.assembly.program_writer_cell", programs.as_ref());
        }
        for owner in [
            "streaming.assembly.shared_content_writer_backing",
            "streaming.assembly.shared_program_writer_backing",
            "streaming.assembly.executor_and_graph_runtime",
            "streaming.assembly.action_driver_controls",
            "streaming.assembly.budgets_tokenizer_and_local_state",
            "streaming.assembly.worker_topology_unobserved",
        ] {
            tracker.unknown(owner);
        }
        if pipeline.is_none() {
            tracker.unknown("streaming.assembly.final_outcome_and_drained_records");
        }
        let workers = Vec::new();
        let mut coverage =
            aiperf_workloads::scheduling::memory_inventory::memory_inventory_coverage(
                &workers,
                Vec::new(),
                vec![
                    MemoryInventoryClassV2::PlansArenas,
                    MemoryInventoryClassV2::SharedStore,
                    MemoryInventoryClassV2::ActiveSinks,
                    MemoryInventoryClassV2::Pins,
                ],
            );
        coverage.residency_note = Some(format!(
            "partial streaming retained census: live store backing and executor state are \
             untracked; declared census targets=0; execution-worker topology unobserved; \
             workers_expected=0 is an unknown sentinel, NOT a zero-worker claim; {}",
            if pipeline.is_some() {
                "prepared pipeline before first source pull; not an active or peak census"
            } else {
                "pipeline consumed and dropped; Final follows graph drain and record/observer \
                 settlement and covers remaining assembly roots only"
            }
        ));
        sink.publish(
            point,
            aiperf_workloads::scheduling::memory_inventory::MemoryInventoryCensus {
                root: tracker.finish(),
                workers,
                coverage,
            },
        );
    }

    /// Compose and drive one bounded streaming pipeline to its terminal cut.
    ///
    /// `clock` is supplied by the caller so virtual-clock runs can be driven by
    /// [`aiperf_core::clock::driver::drive_sim`] outside this future.
    async fn run_pipeline(
        mut self: Box<Self>,
        clock: Rc<dyn aiperf_core::clock::Clock>,
    ) -> Result<PreparedRunOutcome> {
        let run = self.run_identity;
        let stream = selected_stream(&self.streams)?.clone();
        let replay = self.streams.shadow_replay.clone();
        let limits = &stream.limits;

        // Every budget below is frozen from the authored per-stream capacities,
        // so no stage can grow past what the run agreed to retain.
        //
        // `state_disk: 0` means no local-snapshot disk budget is needed (e.g.
        // the S3 source streams data remotely and never calls `acquire_disk`).
        // `StreamingResourceBudget` requires a positive capacity, so use 1 as a
        // sentinel when the author signals "disk not needed".  Sources that do
        // require disk space (e.g. local file) will author a positive value.
        let disk_capacity = limits.state_disk.max(1);
        let acquisition = AcquisitionBudget::new(
            budget(limits.acquired_partitions, limits.decoded_bytes)?,
            budget(limits.acquired_partitions, disk_capacity)?,
        );
        let fragment_budget = budget(limits.decoded_fragments, limits.decoded_bytes)?;
        let state_budget = budget(
            session_state_item_capacity(limits.decoded_fragments)?,
            limits.state_memory,
        )?;
        let route_budget = budget(limits.decoded_fragments, limits.state_memory)?;

        let start_ns = clock.now_ns();
        // The run's single UTC anchor: absolute replay schedules against it and
        // the summary dates its run-relative start/end through it. Only absolute
        // replay needs the anchor to run; otherwise a failed capture (a virtual
        // clock has no wall clock) loses just the informational summary times.
        let run_utc_anchor = clock.capture_utc_anchor(None, 1_000_000_000);
        let inventory_anchor = run_utc_anchor.as_ref().ok().copied();
        let (replay_schedule, run_origin_utc_ns) = replay_time_basis(
            replay.time.mode,
            self.stop.expected_duration_ns,
            start_ns,
            run_utc_anchor,
        )?;
        let memory_sink: Option<
            Rc<dyn aiperf_workloads::scheduling::memory_inventory::MemoryInventorySink>,
        > = if clock.is_virtual() {
            None
        } else {
            self.live_publisher
                .as_ref()
                .zip(inventory_anchor)
                .map(|(inputs, anchor)| {
                    Rc::new(
                        crate::capture::execute::live_presentation::LiveMemoryInventoryBridge::new(
                            crate::capture::execute::live_presentation::LiveMemoryInventoryBridgeConfig {
                                events: inputs.events.clone(),
                                sequencer: inputs.sequencer.clone(),
                                benchmark_id: self.benchmark_id.clone(),
                                clock: clock.clone(),
                                run_utc_anchor: anchor,
                                artifact_dir: self.artifact_dir.clone(),
                                owned_tree: inputs.owned_tree,
                                live_sink: None,
                            },
                        ),
                    )
                        as Rc<dyn aiperf_workloads::scheduling::memory_inventory::MemoryInventorySink>
                })
        };
        let mut issuer_stop = self.stop;
        if matches!(replay_schedule, ReplaySchedule::Relative { .. }) {
            issuer_stop.expected_duration_ns = None;
        }

        let (measured_issuer, executor, reports) =
            self.build_issuer(clock.clone(), start_ns, issuer_stop)?;
        let issuer = measured_issuer.runtime.clone();
        let session_lifecycle =
            crate::request::streaming_session_lifecycle::StreamingSessionLifecycle::new(
                executor.clone(),
                state_budget.clone(),
            );
        let mut session_cleanup =
            crate::request::streaming_session_lifecycle::StreamingSessionRunGuard::new(
                session_lifecycle.clone(),
                issuer.scheduler(),
            );

        let result = async {
        let policy =
            aiperf_workloads::input::streaming_policy::prepare_streaming_policy(&self.streams.reliability)
                .map_err(|error| anyhow!("run.resources.dataset_streams.reliability: {error:?}"))?;
        let reporter = BudgetOwnedStreamingIssueReporter::new(
            run,
            policy,
            budget(limits.decoded_fragments, limits.state_memory)?,
        )
        .map_err(|error| anyhow!("preparing the streaming issue reporter: {error:?}"))?;
        let issue_reporter = reporter.handle();

        let stream_semantic_digest = semantic_digest(
            b"aiperf.stream.semantic.v1",
            &[
                stream.id.as_bytes(),
                stream.source.id.as_str().as_bytes(),
                stream.format.id.as_str().as_bytes(),
                stream.session_program.id.as_str().as_bytes(),
            ],
        );

        let (stop_control, stop_receiver) = streaming_stop_channel();
        let registry = self.registry_handle();

        // Source, format, and session are each resolved and prepared exactly
        // once, by identifier, against the frozen compiled inventory.
        let source_factory = registry
            .stream_source_factory(stream.source.id.as_str())
            .ok_or_else(|| anyhow!("streaming source {:?} is not registered", stream.source.id))?;
        let format_factory = registry
            .stream_format_factory(stream.format.id.as_str())
            .ok_or_else(|| anyhow!("streaming format {:?} is not registered", stream.format.id))?;
        let (source, format, source_snapshot) = if let Some(snapshot) = &self.restored {
            // No source or decoder construction on the archive path, even if the
            // original root has been removed since cache creation.
            (None, None, snapshot.source_digest)
        } else {
            let source_config = source_factory
                .validate(&stream.source.config)
                .map_err(|error| anyhow!("streaming source config: {error:?}"))?;
            let prepared_source = source_factory
                .prepare(
                    source_config,
                    &StreamingSourcePrepareContext {
                        run,
                        stream_semantic_digest,
                        clock: clock.clone(),
                        acquisition_budget: acquisition.clone(),
                        issue_reporter: issue_reporter.clone(),
                    },
                )
                .map_err(|error| anyhow!("preparing the streaming source: {error:?}"))?;
            let opened = prepared_source
                .open(stop_receiver.clone())
                .await
                .map_err(|error| anyhow!("opening the streaming source: {error:?}"))?;
            let source_snapshot = opened.source.snapshot().digest;
            let format_config = format_factory
                .validate(&stream.format.config, source_factory.descriptor())
                .map_err(|error| anyhow!("streaming format config: {error:?}"))?;
            let format = format_factory
                .prepare(
                    format_config,
                    &StreamingFormatPrepareContext {
                        run,
                        stream_semantic_digest,
                        issue_reporter: issue_reporter.clone(),
                        fragment_budget: fragment_budget.clone(),
                        acquisition_budget: acquisition.clone(),
                    },
                )
                .map_err(|error| anyhow!("preparing the streaming format: {error:?}"))?;
            (Some(opened.source), Some(format), source_snapshot)
        };

        let session_factory = registry
            .stream_session_program_factory(stream.session_program.id.as_str())
            .ok_or_else(|| {
                anyhow!(
                    "streaming session program {:?} is not registered",
                    stream.session_program.id
                )
            })?;
        let session_config = session_factory
            .validate(
                &stream.session_program.config,
                format_factory.descriptor(),
                &SHADOW_REPLAY_WORKLOAD_DESCRIPTOR,
            )
            .map_err(|error| anyhow!("streaming session program config: {error:?}"))?;
        let program_semantic_digest = semantic_digest(
            b"aiperf.stream.session.semantic.v1",
            &[
                stream.session_program.id.as_str().as_bytes(),
                stream.session_program.config.get().as_bytes(),
            ],
        );
        // Shared content/program writers: coordinator interning and submitter
        // publication are serialized by the pipeline LocalSet.
        let builder = Rc::new(RefCell::new(LayeredSegmentBuilder::new()));
        let programs = Rc::new(RefCell::new(
            aiperf_core::segment_store::program::ProgramBuilder::default(),
        ));
        let tokenizer = std::sync::Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin());

        // Only `streaming_trie` currently reads `graph_window_sink`, and only
        // when its own authored config opts in (`graph_dispatch: true`); every
        // other session program, and a `streaming_trie` config that omits the
        // field, keeps running the flat `DatasetActionV1::Request` dispatch
        // path through `scheduled_request` unchanged. This is additive, not a
        // replacement of that mechanism.
        let graph_dispatch_requested = stream.session_program.id.as_str() == "streaming_trie"
            && aiperf_workloads::streaming::session::ValidatedStreamingSessionProgramConfig::as_any(
                session_config.as_ref(),
            )
            .downcast_ref::<aiperf_workloads::streaming::session::trie::StreamingTrieConfig>()
            .is_some_and(|config| config.graph_dispatch);
        let mut graph_dispatch_lifecycle = None;
        let mut graph_dispatch_observer: Option<
            Rc<aiperf_results::metrics::observer::NativeMetricsObserver>,
        > = None;
        let mut graph_node_metadata = None;
        let mut graph_dispatch_reports = None;
        let graph_window_sink = if graph_dispatch_requested {
            // One prepared-endpoint factory per graph-dispatch-enabled run, over
            // the same registry/profiles/transport the flat path resolves.
            // Authored accounting is right here: each node's length is the
            // graph node's own recorded `input_tokens` metadata (see
            // `graph_dispatch.rs`'s `with_authored_input_tokens`), not a live
            // per-request composition; no content server and no
            // raw-artifact retention exist on this path yet.
            let factory = crate::graph::execution::PreparedRunnerGraphEndpointRuntimeFactory::new(
                self.endpoint_registry.clone(),
                self.endpoint_profiles.clone(),
                Some(aiperf_core::request_execution::token_accounting::RecordTokenAccounting::new(
                    Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
                    Arc::new(aiperf_core::request_execution::token_accounting::AuthoredInputTokenCounter),
                )),
                self.binding.clone(),
                None,
                // No raw-artifact retention exists on this path; the rich
                // trace export is likewise not wired here.
                crate::graph::execution::GraphCaptureSwitches::default(),
            )
            .context("preparing the streaming graph-dispatch endpoint factory")?;
            let endpoint_runtime =
                crate::graph::execution::GraphEndpointRuntimeFactory::prepare_worker(
                    &factory,
                    clock.clone(),
                    start_ns,
                    &self.model,
                )
                .context("preparing the streaming graph-dispatch endpoint runtime")?;
            let prepared = crate::graph::streaming_graph_dispatch::build_graph_window_sink(
                clock.clone(),
                builder.clone(),
                programs.clone(),
                endpoint_runtime,
                &self.model,
                run,
                self.run_seed,
                self.max_actions,
            )?;
            graph_dispatch_reports = Some(prepared.lifecycle.reports());
            graph_dispatch_lifecycle = Some(prepared.lifecycle);
            graph_dispatch_observer = Some(prepared.observer);
            graph_node_metadata = Some(prepared.nodes);
            Some(prepared.sink)
        } else {
            None
        };

        // Retain graph ownership outside every fallible downstream preparation.
        let end_clock = clock.clone();
        let graph_stop = stop_receiver.clone();
        let result = async {
        let session = session_factory
            .prepare(
                session_config,
                &StreamingSessionPrepareContext {
                    program_semantic_digest,
                    run,
                    stream_semantic_digest,
                    source_identity: ImmutableObjectIdentity::from_bytes(
                        *source_snapshot.as_bytes(),
                    ),
                    session_state_budget: state_budget.clone(),
                    issue_reporter: issue_reporter.clone(),
                    builder: builder.clone(),
                    programs: programs.clone(),
                    tokenizer: tokenizer.clone(),
                    graph_window_sink,
                    graph_node_metadata,
                },
            )
            .map_err(|error| anyhow!("preparing the streaming session program: {error:?}"))?;

        // One prepared action binding per emitted action kind. The host refuses
        // a binding the run cannot emit and an emitted kind with no binding, so
        // the two sets are proven equal before the first source poll.
        let emitted: BTreeSet<_> = session_factory
            .descriptor()
            .action_schemas
            .iter()
            .map(|schema| DatasetActionSchema::new(*schema))
            .collect();
        let terminal_schema = canonical_action_schema(DatasetActionKind::SessionTerminal);
        let mut components = replay.actions.clone();
        if emitted.contains(&terminal_schema) {
            components
                .entry(aiperf_workloads::input::execution_input::DatasetActionKindV2::SessionTerminal)
                .or_insert(
                    serde_json::from_str(r#"{"id":"session_state","config":{}}"#)
                        .context("default streaming session-terminal binding")?,
                );
        }
        let mut bindings = StreamingActionBindingSet::new();
        for (kind, component) in &components {
            let kind = action_kind_from_wire(*kind);
            let schema = canonical_action_schema(kind);
            let binding_semantic_digest = semantic_digest(
                b"aiperf.stream.action.semantic.v1",
                &[
                    stream.id.as_bytes(),
                    component.id.as_str().as_bytes(),
                    component.config.get().as_bytes(),
                ],
            );
            let prepared = self.prepare_action_binding(
                &registry,
                component,
                &schema,
                binding_semantic_digest,
                issuer.clone(),
                builder.clone(),
                programs.clone(),
                replay_schedule,
                session_lifecycle.clone(),
            )?;
            bindings
                .insert(prepared)
                .map_err(|error| anyhow!("binding action schema: {error:?}"))?;
        }
        // Live settlement returns host capacity whenever the required stage
        // borrows are available; a retained admission cycle may postpone it.
        // Host entries need not match a decode batch or physical HTTP slots:
        // the byte budget bounds retained entries, while max_active_actions
        // separately bounds endpoint concurrency.
        let action_host_budget = StreamingResourceBudget::new(BudgetLimits {
            max_items: u32::MAX as usize,
            max_bytes: usize::try_from(limits.state_memory).context("action host byte capacity")?,
        })
        .map_err(|error| anyhow!("action host budget: {error:?}"))?;
        let (action, _controls) =
            StreamingActionHost::new(run, &emitted, bindings, action_host_budget)
                .map_err(|error| anyhow!("preparing the streaming action host: {error:?}"))?;

        // Placement reservations live until settlement, which may lag physical
        // completion while admission owns a required stage borrow. Keep the
        // slab's index ceiling independent of decode windows; route_budget
        // bounds actual residency and live settlement returns its reservations
        // without waiting for source seal.
        let placement = local_placement_binding(usize::MAX, route_budget);

        let pipeline_limits = StreamingPipelineLimits {
            decode_batch: DecodeBatchBudget {
                max_fragments: usize::try_from(limits.decoded_fragments)
                    .context("decode fragment capacity")?,
                max_bytes: usize::try_from(limits.decoded_bytes).context("decode byte capacity")?,
            },
            max_actions: self.max_actions,
            max_pending_actions: usize::try_from(limits.decoded_fragments)
                .context("pending action capacity")?,
            report_drain_interval_ns: REPORT_DRAIN_INTERVAL_NS,
            freeze_interval_ns: i64::try_from(
                limits.batch_freeze_interval_ms.saturating_mul(1_000_000),
            )
            .context("batch freeze interval exceeds representable nanoseconds")?,
        };

        let (pipeline, _control) = if self.restored.is_some() {
            StreamingPipeline::prepare_restored(
                run,
                pipeline_limits,
                session,
                action,
                placement,
                acquisition,
                stop_control,
            )
        } else {
            StreamingPipeline::prepare(
                run,
                pipeline_limits,
                PreparedStreamingComponents {
                    source: source.ok_or_else(|| anyhow!("live streaming source missing"))?,
                    format: format.ok_or_else(|| anyhow!("live streaming decoder missing"))?,
                    session,
                    action,
                    placement,
                    acquisition,
                },
                stop_control,
            )
        }
        .map_err(|error| anyhow!("freezing the streaming pipeline: {error:?}"))?;
        let pipeline = pipeline
            .with_measurement_source(measured_issuer)
            .with_store_builders(builder.clone(), programs.clone());
        let pipeline = if let Some(snapshot) = self.restored.take() {
            let snapshot = Arc::try_unwrap(snapshot)
                .map_err(|_| anyhow!("restored streaming snapshot has another owner"))?;
            pipeline.with_restored_events(snapshot.events, fragment_budget)
        } else {
            pipeline
        };

        self.publish_memory_inventory(
            memory_sink.as_deref(),
            MemoryInventoryPointV2::Admission,
            graph_dispatch_lifecycle.as_ref(),
            Some(&pipeline),
            &builder,
            &programs,
        );

        {
            let run = session_cleanup.run(pipeline, StreamingPhaseContext {
                clock, reporter: Box::new(reporter), stop: stop_receiver,
            });
            let failed = async {
                match &graph_dispatch_reports {
                    Some(reports) => reports.wait_failure().await,
                    None => std::future::pending::<aiperf_core::request_execution::dispatch::RequestReportError>().await,
                }
            };
            tokio::pin!(run, failed);
            tokio::select! {
                biased;
                result = &mut run => result.map_err(|error| anyhow!("streaming pipeline: {error:?}")),
                error = &mut failed => Err(anyhow!("streaming graph report failure: {error}")),
            }
        }
        }.await;
        session_cleanup.finish(result.is_err()).await;
        let result = match graph_dispatch_lifecycle.as_mut() {
            Some(owner) => owner.finish(result, graph_stop).await,
            None => result,
        };
        let sealed = reports.seal_reports().await;
        let result = crate::kernel::shutdown::finish_with_shutdown(result, sealed, "streaming scheduled reports");

        // The ScheduledRuntime's own NativeMetricsObserver is ignored by
        // ConfiguredDispatcher::dispatch_turn (`_observer`); the real terminal
        // events live only in the executor's private observer. Drain that
        // observer and rebuild the AccumulatorSummary so the report reflects
        // the actual completed/errored terminals rather than defaulting every
        // request to Failed.
        let end_ns = end_clock.now_ns();
        let drained = executor.drain_records(end_ns);
        let graph_summary = graph_dispatch_observer.map(|observer| observer.finish_at(end_ns));
        // Extraction failures must still reach the final seal/shutdown tail
        // below, so they break out of this block with the error as its value
        // rather than returning early from the function.
        'finalize: {
        let (mut outcome, drained) = match (result, drained) {
            (Ok(outcome), Ok(drained)) => (outcome, drained),
            (Err(primary), Ok(_)) => break 'finalize Err(primary),
            (Ok(_), Err(error)) => break 'finalize Err(error),
            (Err(primary), Err(secondary)) => break 'finalize Err(primary.context(format!("streaming record extraction also failed: {secondary:#}"))),
        };
        if !drained.is_empty() {
            let mut accumulator = aiperf_results::metrics::MetricsAccumulator::new();
            for (_uuid, ingest) in &drained {
                accumulator.process_record(ingest);
            }
            if let Some(ref mut measurement) = outcome.measurement {
                measurement.metrics = accumulator.summarize();
            }
        }
        // Graph-dispatched nodes never pass through the scheduled issuer's
        // executor, so no drained record describes them:
        // `StreamingGraphEndpointSink` owns its own `NativeMetricsObserver` for
        // the whole run and is the only authority for their measurement. It is
        // applied after the drained summary so it is never silently discarded.
        //
        // A stream mixing graph-owned and flat-dispatched nodes therefore
        // reports only the graph half. `AccumulatorSummary` has no merge
        // operation and the aggregate-only observer retains no records to
        // re-accumulate, so combining the two halves needs its own change.
        if let Some(summary) = graph_summary {
            if !drained.is_empty() {
                tracing::warn!(
                    drained_records = drained.len(),
                    "streaming run mixed graph-dispatched and flat-dispatched nodes; the \
                     reported summary covers only the graph-dispatched half"
                );
            }
            if let Some(ref mut measurement) = outcome.measurement {
                measurement.metrics = summary;
            }
        }

        if let Some(ref mut measurement) = outcome.measurement {
            measurement.run_origin_utc_ns = run_origin_utc_ns;
        }

        // `run(self)` has destroyed the pipeline before graph draining. Never
        // retain its coordinator solely to make the final diagnostic resemble
        // admission: that would change the lifetimes being measured.
        self.publish_memory_inventory(
            memory_sink.as_deref(),
            MemoryInventoryPointV2::Final,
            graph_dispatch_lifecycle.as_ref(),
            None,
            &builder,
            &programs,
        );

        let mut run_metadata = self.run_metadata.clone();
        run_metadata.insert(
            "streaming_terminal_reason".into(),
            format!("{:?}", outcome.terminal_reason),
        );
        run_metadata.insert(
            "streaming_synthesis_authority".into(),
            match &self.synthesis_authority {
                SynthesisAuthority::Unbound => "unbound".into(),
                SynthesisAuthority::Bound { .. } => "bound".to_owned(),
            },
        );
        Ok(outcome.into_prepared_run_outcome(run_metadata))
        }
        }.await;
        // Preparation and pipeline failures still own a configured backend.
        // Final sealing resumes its receiver and transport cleanup before join.
        session_cleanup.finish(result.is_err()).await;
        let sealed = reports.seal_reports().await;
        let result = crate::kernel::shutdown::finish_with_shutdown(
            result,
            sealed,
            "streaming final report seal",
        );
        let shutdown = executor.shutdown().await;
        crate::kernel::shutdown::finish_with_shutdown(
            result,
            shutdown,
            "streaming execution infrastructure",
        )
    }

    /// Borrow the frozen product registry this run resolves components against.
    fn registry_handle(&self) -> Arc<AIPerfRegistry> {
        // The endpoint registry is a handle into the same frozen product
        // registry, so resolving through it needs no second inventory.
        self.product_registry.clone()
    }

    /// Build the worker-local scheduled issuer every request action is issued through.
    fn build_issuer(
        &self,
        clock: Rc<dyn aiperf_core::clock::Clock>,
        start_ns: i64,
        stop: aiperf_workloads::timing::StopConfig,
    ) -> Result<StreamingIssuer> {
        let endpoint_factory = Arc::new(
            aiperf_workloads::input::endpoint_table::NativePreparedEndpointTableFactory::new(
                self.endpoint_registry.clone(),
                self.endpoint_profiles.clone(),
            ),
        );
        let tokenizer = std::sync::Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin());
        let execution_backend = self
            .binding
            .executor_factory_for_endpoint(Some(&self.default_profile))
            .build(crate::request::turn_execution::ExecutionBackendConfig {
                workers: 1,
                coordinator_clock: clock.clone(),
                real_clock_anchor: aiperf_core::clock::RealClockAnchor::now(),
                base_urls: self.endpoint_urls.clone(),
                model: self.model.clone(),
                // The shadow-replay issuer dispatches against the prepared
                // endpoint contract: the validated profile's client carries
                // the authored timeout and connect-retry policy, and
                // `HttpSinkBuilder` copies those policy fields over the client
                // unconditionally, so they must be carried rather than
                // defaulted.
                transport: crate::request::turn_execution::ExecutionTransportPolicy::from_prepared_profile(
                    &self.default_profile,
                ),
                prepared_endpoints: Some(endpoint_factory),
                credit_materializer: None,
                virtual_worker_width: None,
                worker_labels: None,
                token_accounting: Some(
                    aiperf_core::request_execution::token_accounting::RecordTokenAccounting::new(
                        tokenizer,
                        Arc::new(
                            aiperf_core::request_execution::token_accounting::AuthoredInputTokenCounter,
                        ),
                    ),
                ),
                // Streaming replay dispatches recorded content, never
                // synthetic media published through a content server, so
                // there is nothing to tag.
                content_server_base: None,
            })?;
        execution_backend.set_run_origin(start_ns)?;

        // Keep a handle to drain the executor's own observer after the pipeline
        // completes. `ConfiguredDispatcher::dispatch_turn` ignores the
        // ScheduledRuntime's observer (`_observer`), so the real terminal events
        // live only inside the executor's private NativeMetricsObserver.
        let executor_handle = Rc::clone(&execution_backend);

        let crate::capture::execute::capture_service::PreparedCaptureService {
            dispatcher,
            reports,
            ..
        } = crate::capture::execute::capture_service::CaptureService::build(
            crate::capture::execute::capture_service::CaptureServiceRequest {
                request_checkpoint: None,
                output_worker: None,
                selected_outputs: None,
                profile_contract:
                    aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
                clock: clock.clone(),
                origin_ns: start_ns,
                metrics_config: aiperf_core::model::metrics::MetricsConfig::default(),
                policy: crate::capture::execute::capture_service::RunCapturePolicy {
                    is_raw_enabled: false,
                    needs_live_record: false,
                    needs_adaptive_record: false,
                    is_exact_fold: false,
                    drops_agentic_overflow_records: false,
                },
                issuance: crate::kernel::distributed_hooks::issuance_authority_from_env(),
                phase_ordinal_bases: std::collections::HashMap::new(),
                lane_paths: crate::kernel::output_worker::RecordLanePaths::default(),
                execution_backend,
                model: self.model.clone(),
                worker_label: None,
                prefix_cache_lookup: None,
            },
        )?;

        Ok((
            crate::kernel::native_measurement::native_measured_runtime(
                clock,
                start_ns,
                dispatcher,
                stop,
                true,
                aiperf_core::model::metrics::MetricsConfig::default(),
                aiperf_workloads::timing::cancellation::Phase::Profiling,
            ),
            executor_handle,
            reports,
        ))
    }

    /// Prepare one action binding through its registered factory.
    ///
    /// The endpoint-executing binding is the one binding whose live halves own
    /// worker-local `Rc` state, so it is built through its worker-side
    /// constructor rather than the `Send + Sync` registry `prepare`.
    #[allow(clippy::too_many_arguments)]
    fn prepare_action_binding(
        &self,
        registry: &AIPerfRegistry,
        component: &aiperf_workloads::input::execution_input::StreamComponentSpecV2,
        schema: &DatasetActionSchema,
        binding_semantic_digest: ContentDigest,
        issuer: Rc<aiperf_workloads::scheduling::scheduled::ScheduledRuntime>,
        builder: Rc<RefCell<LayeredSegmentBuilder>>,
        programs: Rc<RefCell<aiperf_core::segment_store::program::ProgramBuilder>>,
        replay_schedule: ReplaySchedule,
        session_lifecycle: Rc<
            crate::request::streaming_session_lifecycle::StreamingSessionLifecycle,
        >,
    ) -> Result<PreparedStreamingActionBinding> {
        let factory = registry
            .stream_action_sink_factory(component.id.as_str())
            .ok_or_else(|| anyhow!("streaming action sink {:?} is not registered", component.id))?;
        let transport = registry
            .transport_factory(self.transport_id.as_str())
            .ok_or_else(|| {
                anyhow!(
                    "transport {:?} disappeared from the registry",
                    self.transport_id
                )
            })?
            .descriptor();
        let endpoint = registry
            .endpoints()
            .resolve_factory(&self.default_profile.endpoint_id)?
            .descriptor();
        let config = factory
            .validate_binding(&component.config, schema, transport, endpoint)
            .map_err(|error| anyhow!("streaming action binding config: {error:?}"))?;
        let context = StreamingActionSinkPrepareContext {
            binding_semantic_digest,
        };

        let endpoint_reference =
            aiperf_workloads::input::endpoint_table::NativePreparedEndpointTableFactory::new(
                self.endpoint_registry.clone(),
                self.endpoint_profiles.clone(),
            )
            .reference(&self.default_profile.profile_id)?;
        // Request actions carry pre-built bodies (see `AuthoredTurn::request_headers`).
        let request_headers = self
            .default_profile
            .resolve_endpoint_headers(&self.endpoint_registry)
            .map_err(|error| anyhow!("resolving the streaming endpoint headers: {error}"))?;
        let worker = ScheduledRequestWorkerContext {
            runtime: issuer,
            endpoint: aiperf_core::model::exchange::credit::TurnEndpoint::Prepared(
                endpoint_reference,
            ),
            request_headers,
            model: Some(self.model.clone()),
            incarnation: RunIncarnationId::from_bytes(
                *blake3::hash(self.model.as_bytes()).as_bytes(),
            ),
            builder,
            programs,
            replay_schedule,
            session_lifecycle: Some(session_lifecycle.clone()),
        };
        let mut prepared = factory
            .prepare_on_worker(config, &context, &worker)
            .map_err(|error| anyhow!("preparing action binding {:?}: {error:?}", component.id))?;
        if schema == &canonical_action_schema(DatasetActionKind::SessionTerminal) {
            prepared.submitter = Box::new(
                crate::request::streaming_session_lifecycle::SessionTerminalSubmitter {
                    inner: prepared.submitter,
                    owner: session_lifecycle,
                },
            );
        }
        Ok(prepared)
    }
}

/// Map one wire action kind onto its runtime kind.
const fn action_kind_from_wire(
    kind: aiperf_workloads::input::execution_input::DatasetActionKindV2,
) -> DatasetActionKind {
    match kind {
        aiperf_workloads::input::execution_input::DatasetActionKindV2::Request => {
            DatasetActionKind::Request
        }
        aiperf_workloads::input::execution_input::DatasetActionKindV2::GraphNode => {
            DatasetActionKind::GraphNode
        }
        aiperf_workloads::input::execution_input::DatasetActionKindV2::SessionTerminal => {
            DatasetActionKind::SessionTerminal
        }
    }
}

/// Register the executable streaming workload.
pub fn register_streaming_workloads(registry: &mut AIPerfRegistry) -> Result<()> {
    crate::runtime::extensions::BuiltinStreamingWorkloads::apply(
        registry,
        &WorkloadFactoryBindings::default(),
    )
}

/// Identifiers a shadow-replay run selected, for capability resolution.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ShadowReplaySelection {
    /// Streaming source factory identifier.
    pub source: String,
    /// Streaming format factory identifier.
    pub format: String,
    /// Streaming session program identifier.
    pub session_program: String,
}

impl ShadowReplaySelection {
    /// Refuse any selected identifier the registry cannot resolve.
    ///
    /// Capability agreement resolves by identifier rather than by probing, so
    /// an unregistered factory fails closed against the compiled inventory.
    pub fn ensure_registered(&self, registered: &BTreeSet<String>) -> Result<()> {
        for (role, id) in [
            ("source", &self.source),
            ("format", &self.format),
            ("session program", &self.session_program),
        ] {
            if !registered.contains(id) {
                bail!("shadow_replay selected the unregistered {role} {id:?}");
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Relative and absolute shadow replay share one injected UTC anchor for
    /// scheduling and summary export; an unanchored virtual relative run never
    /// mislabels monotonic offsets as wall time.
    #[test]
    fn relative_and_absolute_shadow_replay_export_the_same_anchored_summary_times() {
        use aiperf_core::clock::ClockAnchorError;
        use aiperf_core::model::metrics::report::NativeReport;
        use aiperf_core::model::report::export_config::ExportConfig;
        use aiperf_core::model::report::export_config::GenaiPerfEnvelope;
        use aiperf_core::model::report::export_config::GenaiPerfExportConfig;
        use aiperf_results::report::model::exporter::Exporter as _;

        let anchor =
            aiperf_core::clock::UtcMonotonicAnchor::new(1_700_000_000_000_000_000, 100, 0).unwrap();
        let cfg = ExportConfig {
            genai_perf: GenaiPerfExportConfig {
                enabled: true,
                json: true,
                csv: false,
                stem: None,
                envelope: GenaiPerfEnvelope::default(),
            },
            ..Default::default()
        };
        let mut dated = Vec::new();
        for mode in [ReplayTimeModeV2::Relative, ReplayTimeModeV2::Absolute] {
            let (schedule, origin) = replay_time_basis(mode, Some(5_000), 120, Ok(anchor)).unwrap();
            match (mode, schedule) {
                (ReplayTimeModeV2::Relative, ReplaySchedule::Relative { duration_ns }) => {
                    assert_eq!(duration_ns, Some(5_000));
                }
                (ReplayTimeModeV2::Absolute, ReplaySchedule::Absolute(scheduled_anchor)) => {
                    assert_eq!(scheduled_anchor, anchor);
                }
                _ => panic!("replay mode selected the wrong schedule"),
            }
            assert_eq!(origin, Some(anchor.utc_ns_at(120).unwrap()));
            let mut report = NativeReport::new(
                &aiperf_core::model::metrics::accumulator::AccumulatorSummary::new(),
                None,
            );
            report.summary.run_origin_utc_ns = origin;
            report.summary.start_time = Some(120);
            report.summary.end_time = Some(4_000_000_120);
            let dir = tempfile::tempdir().unwrap();
            aiperf_results::export::genai_perf::GenaiPerfV1Exporter
                .export(&report, dir.path(), &cfg)
                .unwrap();
            let json: serde_json::Value = serde_json::from_slice(
                &std::fs::read(dir.path().join("profile_export_aiperf.json")).unwrap(),
            )
            .unwrap();
            assert!(json["start_time"].is_string());
            assert!(json["end_time"].is_string());
            assert_ne!(json["start_time"], json["end_time"]);
            dated.push((json["start_time"].clone(), json["end_time"].clone()));
        }
        assert_eq!(dated[0], dated[1]);
        let (relative, origin) = replay_time_basis(
            ReplayTimeModeV2::Relative,
            None,
            120,
            Err(ClockAnchorError::AuthoredEpochRequired),
        )
        .unwrap();
        assert!(matches!(relative, ReplaySchedule::Relative { .. }));
        assert_eq!(origin, None);
        assert!(
            replay_time_basis(
                ReplayTimeModeV2::Absolute,
                None,
                120,
                Err(ClockAnchorError::AuthoredEpochRequired),
            )
            .is_err()
        );
    }

    /// Build one phase through serde so the wire defaults are the ones tested.
    fn phase(name: &str, kind: Option<&str>) -> PhaseSpec {
        let mut authored = serde_json::json!({
            "type": "concurrency",
            "name": name,
            "exclude_from_results": false,
            "requests": 1,
            "concurrency": 1,
        });
        if let Some(kind) = kind {
            authored["kind"] = serde_json::Value::String(kind.to_owned());
        }
        serde_json::from_value(authored).expect("valid authored phase")
    }

    fn digest(byte: u8) -> ContentDigest {
        ContentDigest::from_bytes([byte; 32])
    }

    #[test]
    fn archive_refuses_follow_even_with_seal_marker_before_opening_source() {
        fn stream(
            mode: serde_json::Value,
        ) -> aiperf_workloads::input::execution_input::DatasetStreamSpecV2 {
            serde_json::from_value(serde_json::json!({
                "id": "mirror",
                "source": {"id": "local", "config": {
                    "root": "/source/not-opened",
                    "mode": mode,
                    "max_partition_bytes": 1024,
                    "max_scan_entries": 8
                }},
                "format": {"id": "streaming_dynamo_trace", "config": {}},
                "session_program": {"id": "conversation", "config": {}},
                "limits": {
                    "acquired_partitions": 1,
                    "decoded_fragments": 4,
                    "decoded_bytes": 1024,
                    "state_memory": 1024,
                    "state_disk": 1024,
                    "batch_freeze_interval_ms": 2000
                }
            }))
            .unwrap()
        }
        assert!(
            ensure_finite_archive_source(&stream(serde_json::json!({"kind": "finite"}))).is_ok()
        );
        assert!(
            ensure_finite_archive_source(&stream(serde_json::json!({
                "kind": "reference", "manifest": "index.jsonl", "max_manifest_bytes": 1024
            })))
            .is_ok()
        );
        for mode in [
            serde_json::json!({"kind": "follow"}),
            serde_json::json!({"kind": "follow", "seal_marker": "DONE"}),
        ] {
            assert!(ensure_finite_archive_source(&stream(mode)).is_err());
        }
    }

    #[test]
    fn finite_capture_keeps_pair_and_cursor_headroom_across_many_rows() {
        let mut limits = aiperf_workloads::input::execution_input::StreamLimitsSpecV2 {
            acquired_partitions: 1,
            decoded_fragments: 64,
            decoded_bytes: 8192,
            state_memory: 8192,
            state_disk: 8192,
            batch_freeze_interval_ms: 2000,
        };
        for authored_items in [64, 1] {
            limits.decoded_fragments = authored_items;
            let (fragments, batch) = finite_capture_budget(&limits).unwrap();
            assert_eq!(batch.max_fragments, 1);
            assert_eq!(batch.max_bytes, 8192);
            // A Baseten row creates two leases before returning even if the
            // caller asks for one fragment. Deferring the parameter fragment
            // releases its lease before the payload-bearing cursor acquires, so
            // only the turn and cursor coexist. Dropping them models the capture
            // loop consuming each emitted batch before pulling the next row.
            for _ in 0..32 {
                let turn = fragments.try_acquire(1, 8192).unwrap();
                let parameters = fragments.try_acquire(1, 8192).unwrap();
                drop(parameters);
                let cursor = fragments.try_acquire(1, 172 + 8192).unwrap();
                drop((turn, cursor));
            }
        }

        // Preserve the full range admitted by the original two-payload
        // reservation without exceeding the budget's u32 permit accounting.
        limits.decoded_bytes = (u64::from(u32::MAX) - 4096) / 2;
        let (_, batch) = finite_capture_budget(&limits).unwrap();
        assert_eq!(batch.max_bytes, limits.decoded_bytes as usize);
    }

    #[test]
    fn warmup_or_second_profiling_phase_is_refused_during_validation() {
        assert!(ensure_single_profiling_phase(&[phase("profiling", None)]).is_ok());
        assert!(
            ensure_single_profiling_phase(&[
                phase("warmup", Some("warmup")),
                phase("profiling", None),
            ])
            .is_err()
        );
        assert!(
            ensure_single_profiling_phase(&[phase("first", None), phase("second", None)]).is_err()
        );
        assert!(ensure_single_profiling_phase(&[]).is_err());
    }

    #[test]
    fn dynamo_composition_is_refused_during_capability_agreement() {
        assert!(ensure_supported_composition("local", "reference_jsonl").is_ok());
        assert!(ensure_supported_composition("local", "streaming_dynamo").is_err());
        assert!(ensure_supported_composition("dynamo", "reference_jsonl").is_err());
    }

    #[test]
    fn reliability_policy_digest_mismatch_is_refused() {
        assert!(ensure_reliability_policy_agreement(&digest(1), &digest(1)).is_ok());
        assert!(ensure_reliability_policy_agreement(&digest(1), &digest(2)).is_err());
    }

    #[test]
    fn restored_synthesis_authority_must_match_the_authored_plan() {
        let unbound = SynthesisAuthority::Unbound;
        let bound = SynthesisAuthority::Bound {
            session_program_digest: digest(7),
        };
        assert!(unbound.accept_restored(&unbound).is_ok());
        assert!(bound.accept_restored(&bound).is_ok());
        assert!(unbound.accept_restored(&bound).is_err());
        assert!(bound.accept_restored(&unbound).is_err());
    }

    #[test]
    fn session_state_items_cover_retained_state_and_emitted_actions() {
        assert_eq!(session_state_item_capacity(200).unwrap(), 600);
    }

    #[test]
    fn session_state_item_capacity_refuses_overflow() {
        assert!(session_state_item_capacity(u64::MAX).is_err());
    }
}
