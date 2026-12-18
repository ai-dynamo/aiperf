// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Frozen transport/workload composition for protocol-v2 runs.
//!
//! There is no central transport/workload compatibility matrix. Each workload
//! validates and resolves its transport-specific execution path during
//! preparation.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Debug;
#[cfg(feature = "streaming")]
use std::fmt::Display;
use std::sync::Arc;

use crate::runtime::extensions::{AIPerfExtension, AIPerfRegistry, ExtensionError};
#[cfg(feature = "streaming")]
use aiperf_core::endpoints::EndpointDescriptor;
use aiperf_core::endpoints::profile_validation::{
    ValidatedEndpointProfileV2, strict_decode, strict_decode_with_metadata,
};
use aiperf_core::model::metrics::NativeReport;
use aiperf_core::model::report::report_output::ReportEndpointProfileIdentity;
use aiperf_core::model::report::report_output::ReportExtensionIdentity;
use aiperf_core::model::report::report_output::ReportRunMetadata;
use aiperf_core::model::report::report_output::ReportSummary;
use aiperf_core::registry::registry_id::DuplicateName;
use aiperf_core::registry::registry_id::RegistryId;
use aiperf_results::report::io::distribution_identity::DistributionIdentity;
use aiperf_workloads::planning::url_scheme;
use aiperf_workloads::scheduling::transactional::commit_on_clone;
use anyhow::{Result, anyhow, bail, ensure};
use serde::Deserialize;
#[cfg(feature = "streaming")]
use serde::Serialize;
use serde_json::{Value, value::RawValue};

use crate::runtime::execution_factories::ExecutionFactories;
use aiperf_core::config::model::BenchmarkRun;
use aiperf_core::config::model::workload_kind::workload_kind;
use aiperf_core::protocol::protocol_dto::{Catalog, CatalogEntry, PhaseSpec, TokenizerSpec};
use aiperf_core::protocol::sidecar_input::PreparedSidecarInputs;
use aiperf_workloads::input::dataset_input::DatasetInputAdapterResolver;
#[cfg(feature = "streaming")]
use aiperf_workloads::input::execution_input::dataset_streams_for_run;
use aiperf_workloads::input::graph_input::GraphInputAdapterResolver;
use aiperf_workloads::input::prepared_source::PreparedSourceOverrides;
#[cfg(feature = "streaming")]
use aiperf_workloads::streaming::{
    action::{
        ActionPlacement, ActionResultRetention, StreamingActionSinkDescriptor,
        StreamingActionSinkFactory,
    },
    format::{
        FormatProjection, FormatStateRetention, StreamingDatasetFormatFactory,
        StreamingFormatDescriptor,
    },
    session::{
        SessionClosureCapability, SessionPlacement, SessionStateRetention,
        StreamingSessionProgramDescriptor, StreamingSessionProgramFactory,
    },
    source::{
        StreamingDatasetSourceFactory, StreamingSourceDescriptor, StreamingSourceMode,
        StreamingSourceRetention,
    },
};
use {
    aiperf_workloads::input::execution_input::ComponentId,
    aiperf_workloads::input::execution_input::factory_transport_input,
};

// `ClockKind`, `TransportDescriptor`, and `WorkloadDescriptor` are
// boundary-owned catalog facts — they carry no runtime-specific fields, so
// crates below `aiperf-engine` (e.g. `aiperf-workloads`) can implement the
// factory traits that take them without depending on this crate. This
// private imports keep composition local; external callers import
// [`aiperf_core::model::exchange::catalog`] directly.
use crate::kernel::prepared_run::{DeferredExecutionFailure, PreparedRunOutcome};
use crate::kernel::run_requirements::{
    ResourceRequirementsV2, ValidatedTransportConfig, ValidatedWorkloadConfig, WorkloadRequirements,
};
use crate::request::native_transport::NativeTransportExecution;
#[cfg(feature = "streaming")]
pub(crate) use aiperf_core::model::exchange::catalog::ClockKind;
pub(crate) use aiperf_core::model::exchange::catalog::TransportDescriptor;
pub(crate) use aiperf_core::model::exchange::catalog::WorkloadDescriptor;

#[cfg(feature = "grpc")]
use aiperf_core::model::exchange::catalog::ONLINE_GRPC_TRANSPORT_DESCRIPTOR;
#[cfg(feature = "websocket")]
use aiperf_core::model::exchange::catalog::WEBSOCKET_TRANSPORT_DESCRIPTOR;
use aiperf_core::model::exchange::catalog::{
    DRY_RUN_TRANSPORT_DESCRIPTOR, ONLINE_HTTP_TRANSPORT_DESCRIPTOR, SAGEMAKER_TRANSPORT_DESCRIPTOR,
};
use {
    crate::request::transport::dry_run::DryRunNativeExecution,
    crate::request::transport::dry_run::DryRunTransportConfigV2,
    crate::request::transport::dry_run::VirtualContentionScope,
};

/// Startup-only transport validation and preparation half of the registry.
pub trait TransportFactory: Debug + Send + Sync {
    /// Describe the exact compiled implementation.
    fn descriptor(&self) -> &'static TransportDescriptor;

    /// Strictly decode and validate factory-owned authored config.
    fn validate(
        &self,
        authored: &RawValue,
        requirements: &WorkloadRequirements,
    ) -> Result<Box<dyn ValidatedTransportConfig>>;

    /// Resolve this transport's native execution binding from a validated
    /// config, or `None` when the transport uses a non-`RequestExecutor`
    /// execution mode supplied by a registered alternate executor.
    ///
    /// This is the id-addressed accessor for a binding: the capability catalog
    /// and explicitly registered plugins reach a transport's execution binding
    /// through it. Built-in selection from authored config remains an exhaustive
    /// `cfg.transport` match; the `Plugin` variant resolves its exact ID through
    /// this accessor against the frozen registry. The default returns `None`;
    /// every RequestExecutor transport (`http`/`grpc`/`dry_run`, plus
    /// `websocket` under its feature) overrides it.
    fn native_execution(
        &self,
        _config: &dyn ValidatedTransportConfig,
        _context: &RunContext,
    ) -> Result<Option<Arc<dyn NativeTransportExecution>>> {
        Ok(None)
    }
}

/// Static workload facts a canonical execution provider may validate before
/// lowering performs I/O or prepares endpoint resources.
#[derive(Clone)]
pub struct CanonicalWorkloadValidation {
    /// Execution model selected by the workload factory.
    pub kind: aiperf_workloads::plan::CanonicalWorkloadKind,
    /// Authored logical worker count.
    pub workers: usize,
    /// Authored phase policy.
    pub phases: Vec<aiperf_core::protocol::protocol_dto::PhaseSpec>,
}

/// Post-lowering execution path for a transport outside the `RequestExecutor`
/// seam, resolved by transport id rather than by naming its owning module.
///
/// The runtime validates and lowers every workload to a
/// [`crate::runtime::execute::NativeWorkloadPlan`] before selecting this provider.
/// This keeps authored workload semantics independent of an execution backend:
/// an alternate provider cannot reinterpret a source or select a different
/// lowering branch.
pub trait CanonicalWorkloadExecution: Debug + Send + Sync {
    /// Transport id this execution binds to. Must match a registered transport.
    fn transport_id(&self) -> &'static str;

    /// Validate backend-specific transport settings without inspecting authored
    /// workload configuration.
    fn validate_transport(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        transport: &dyn ValidatedTransportConfig,
        validation: &CanonicalWorkloadValidation,
    ) -> Result<()>;

    /// Prepare a backend operation from the runtime-owned canonical workload plan.
    fn prepare(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        transport: Box<dyn ValidatedTransportConfig>,
        plan: crate::phase::execute::plan::NativeWorkloadPlan,
    ) -> Result<Box<dyn PreparedRunnerOperation>>;
}

/// One authored lowering shared by controller admission and HTTP publication.
pub struct DistributedPreparedCorpus {
    /// Facts derived from the same canonical input that the snapshot seals.
    pub facts: Option<crate::kernel::distributed_hooks::DistributedCorpusFacts>,
    /// Source-independent corpus, including resolved loader metadata.
    pub snapshot: crate::phase::precache::RuntimePreparedInputSnapshot,
}

impl Debug for DistributedPreparedCorpus {
    /// Presence only; the snapshot's corpus content is never formatted.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DistributedPreparedCorpus")
            .field("has_facts", &self.facts.is_some())
            .finish_non_exhaustive()
    }
}

/// One workload's source-independent snapshot and the exact tokenizer identity
/// that produced it.
#[derive(Debug)]
pub struct MaterializedWorkloadInput {
    /// Immutable prepared dataset payload.
    pub snapshot: crate::phase::precache::RuntimePreparedInputSnapshot,
    /// Effective repository-versus-path identity used by the lowering, when
    /// this workload has a tokenizer.
    pub tokenizer: Option<TokenizerSpec>,
}

/// Startup-only workload validation half of the registry.
pub trait WorkloadFactory: Debug + Send + Sync {
    /// Describe the exact compiled implementation.
    fn descriptor(&self) -> &'static WorkloadDescriptor;

    /// Strictly decode and validate factory-owned authored config.
    fn validate(&self, authored: &RawValue) -> Result<Box<dyn ValidatedWorkloadConfig>>;

    /// Derive transport requirements from the validated authored config.
    fn requirements(&self, config: &dyn ValidatedWorkloadConfig) -> Result<WorkloadRequirements>;

    /// Check run-level invariants for one authored run over the resolved
    /// transport, without external IO or artifact creation.
    ///
    /// The workload owns workload-level checks; any transport-specific endpoint
    /// check is resolved by `transport_id` (a map lookup, never a runtime string
    /// switch in the coordinator). The default performs no extra validation.
    fn validate_run(
        &self,
        _run: &BenchmarkRun,
        _context: &RunContext,
        _transport: &dyn ValidatedTransportConfig,
        _workload: &dyn ValidatedWorkloadConfig,
        _transport_id: &str,
    ) -> Result<()> {
        Ok(())
    }

    /// Load the exact scheduled corpus facts needed to admit a distributed
    /// controller before it launches worker groups.
    ///
    /// Workloads without a resident scheduled corpus return `None`; the
    /// controller then retains their workload-specific admission behavior.
    fn distributed_corpus_facts(
        &self,
        _run: &BenchmarkRun,
        _context: &RunContext,
        _transport: &dyn ValidatedTransportConfig,
        _workload: &dyn ValidatedWorkloadConfig,
        _transport_id: &str,
    ) -> Result<Option<crate::kernel::distributed_hooks::DistributedCorpusFacts>> {
        Ok(None)
    }

    /// Prepare a distributed corpus once for both admission and publication.
    /// Unsupported workloads refuse explicit delivery rather than reloading.
    fn prepare_distributed_corpus(
        &self,
        _run: &BenchmarkRun,
        _context: &RunContext,
        _selection: &dyn ValidatedWorkloadConfig,
    ) -> Result<DistributedPreparedCorpus> {
        bail!(
            "workload {:?} does not support HTTP prepared-corpus delivery",
            self.descriptor().id
        )
    }

    /// Resolve the exact tokenizer identity a workload will use for corpus
    /// preparation and response accounting, without loading its dataset.
    fn tokenizer_for_run(
        &self,
        _run: &BenchmarkRun,
        _context: &RunContext,
        _workload: &dyn ValidatedWorkloadConfig,
    ) -> Result<Option<TokenizerSpec>> {
        Ok(None)
    }

    /// Load and lower source-owned input without preparing an executable transport.
    ///
    /// Implementations must use the same lowering path as execution and return a
    /// source-independent snapshot. Descriptor-only or externally implemented
    /// workloads reject this operation unless they explicitly implement it.
    fn materialize_prepared_input(
        &self,
        _run: &BenchmarkRun,
        _context: &RunContext,
        _workload: Box<dyn ValidatedWorkloadConfig>,
    ) -> Result<MaterializedWorkloadInput> {
        bail!(
            "workload {:?} does not support prepared-input caching",
            self.descriptor().id
        )
    }

    /// Complete workload preparation over the already-validated transport.
    ///
    /// The workload lowers its own authored config once and resolves the
    /// transport's dispatcher/placement factory from the coordinator-frozen
    /// [`ExecutionFactories`] by `transport_id`; it is otherwise
    /// transport-blind. The default rejects execution so a descriptor-only
    /// workload cannot silently run.
    fn prepare_with_context(
        &self,
        _run: &BenchmarkRun,
        _context: &RunContext,
        _transport: Box<dyn ValidatedTransportConfig>,
        _workload: Box<dyn ValidatedWorkloadConfig>,
        _transport_id: &str,
    ) -> Result<Box<dyn PreparedRunnerOperation>> {
        bail!(
            "workload {:?} is not executable in this runner distribution",
            self.descriptor().id
        )
    }

    /// Complete workload preparation from a caller-restored canonical dataset
    /// plan instead of the workload's own source loader.
    ///
    /// This is the live-profile counterpart of [`Self::materialize_prepared_input`]:
    /// a later ordinary process supplies a [`crate::runtime::execute::NativeDatasetPlan`]
    /// already recovered from a portable prepared-input archive, and the
    /// workload binds it to fresh endpoint/transport state exactly as
    /// [`Self::prepare_with_context`] would bind a freshly loaded dataset. The
    /// default rejects restoration so a workload that never overrides it
    /// cannot silently claim source-independent recovery.
    #[allow(clippy::too_many_arguments)]
    fn prepare_with_restored_dataset(
        &self,
        _run: &BenchmarkRun,
        _context: &RunContext,
        _transport: Box<dyn ValidatedTransportConfig>,
        _workload: Box<dyn ValidatedWorkloadConfig>,
        _transport_id: &str,
        _tokenizer: Option<TokenizerSpec>,
        _dataset: crate::phase::execute::plan::NativeDatasetPlan,
    ) -> Result<Box<dyn PreparedRunnerOperation>> {
        bail!(
            "workload {:?} does not support prepared-input cache restoration",
            self.descriptor().id
        )
    }
    /// Restore one sealed streaming input through its ordinary session/action
    /// pipeline without invoking the original source or decoder.
    #[cfg(feature = "streaming")]
    fn prepare_with_restored_streaming(
        &self,
        _run: &BenchmarkRun,
        _context: &RunContext,
        _transport: Box<dyn ValidatedTransportConfig>,
        _workload: Box<dyn ValidatedWorkloadConfig>,
        _transport_id: &str,
        _snapshot: Arc<aiperf_workloads::streaming::snapshot::PreparedStreamingSnapshot>,
    ) -> Result<Box<dyn PreparedRunnerOperation>> {
        bail!(
            "workload {:?} does not support sealed streaming cache restoration",
            self.descriptor().id
        )
    }
}

/// Completed report retained until the post-commit exporter tail runs.
#[derive(Debug)]
pub struct PreparedRunCommit {
    pub(crate) native_report: NativeReport,
    /// Runtime-normalized session bounds by authored phase index, used by the
    /// transaction's selected-summary render rather than the plan-only export.
    pub(crate) resolved_sessions: BTreeMap<usize, u64>,
    pub(crate) run_metadata: BTreeMap<String, String>,
    pub(crate) run_outcome_failure:
        Option<aiperf_core::model::report::report_view::RequestOutcomeFailure>,
    pub(crate) deferred_execution_failure: Option<DeferredExecutionFailure>,
    pub(crate) profile_metric_coverage_failed: Option<Vec<String>>,
}

/// Terminal facts returned after one prepared operation completes.
#[derive(Debug)]
pub struct PreparedRunReceipt {
    /// Cancellation disposition frozen in the authoritative report.
    pub(crate) was_cancelled: bool,
    /// Compact canonical summary derived from the finalized native report.
    pub summary_observation: aiperf_core::model::report::aggregate_output::RunSummaryObservation,
    pub(crate) run_metadata: BTreeMap<String, String>,
    pub(crate) run_outcome_failure:
        Option<aiperf_core::model::report::report_view::RequestOutcomeFailure>,
    pub(crate) deferred_execution_failure: Option<DeferredExecutionFailure>,
    pub(crate) profile_metric_coverage_failed: Option<Vec<String>>,
    /// Whether server-metrics collection stopped on the retained-history
    /// budget. The oracle records this as a run-level exit error.
    pub(crate) server_metrics_collection_stopped: bool,
    pub(crate) failed_exporters: Vec<String>,
    /// End-of-run console output, published once ahead of the terminal.
    pub(crate) console_summary: Option<crate::capture::execute::console_summary::ConsoleSummary>,
}

/// Attach runtime-only summary facts that the serialized report omits to a
/// terminal's metadata map. The origin is needed for epoch timestamps and the
/// owning derivation supplies degradation-over-cancellation precedence.
pub(crate) fn record_summary_metadata(
    summary: &ReportSummary,
    metadata: &mut BTreeMap<String, String>,
) {
    aiperf_core::protocol::runner_v2::record_summary_metadata(
        summary.run_origin_utc_ns,
        summary.effective_incomplete_reason(),
        metadata,
    );
}

#[cfg(test)]
mod summary_metadata_tests {
    use super::*;

    #[test]
    fn summary_metadata_preserves_epoch_origin_and_degradation_precedence() {
        let summary = ReportSummary {
            run_origin_utc_ns: Some(1_700_000_000_000_000_000),
            was_cancelled: true,
            incomplete_reason: Some("worker group 1 evicted".to_owned()),
            ..ReportSummary::default()
        };
        let mut metadata = BTreeMap::new();
        record_summary_metadata(&summary, &mut metadata);
        assert_eq!(
            metadata[aiperf_core::protocol::runner_v2::RUN_ORIGIN_UTC_NS_METADATA],
            "1700000000000000000"
        );
        assert_eq!(
            metadata[aiperf_core::protocol::runner_v2::INCOMPLETE_REASON_METADATA],
            "worker group 1 evicted"
        );

        let cancelled = ReportSummary {
            was_cancelled: true,
            ..ReportSummary::default()
        };
        let mut metadata = BTreeMap::new();
        record_summary_metadata(&cancelled, &mut metadata);
        assert_eq!(
            metadata[aiperf_core::protocol::runner_v2::INCOMPLETE_REASON_METADATA],
            aiperf_core::model::report::report_output::CANCELLED_INCOMPLETE_REASON
        );
    }
}

#[cfg(any(test, feature = "test-util"))]
/// In-memory transaction for runtime execution tests.
#[derive(Default)]
pub struct TestPreparedRunTransaction {
    report: Option<NativeReport>,
}

#[cfg(any(test, feature = "test-util"))]
impl TestPreparedRunTransaction {
    /// Construct an empty in-memory report transaction.
    pub const fn new() -> Self {
        Self { report: None }
    }

    /// Take the report committed by the original prepared operation.
    #[expect(
        clippy::expect_used,
        reason = "test-util fixture: a failure here aborts the calling test"
    )]
    pub fn take_report(&mut self) -> NativeReport {
        self.report
            .take()
            .expect("test transaction completed without a native report")
    }
}

#[cfg(any(test, feature = "test-util"))]
impl PreparedRunTransaction for TestPreparedRunTransaction {
    fn commit_authoritative(&mut self, outcome: PreparedRunOutcome) -> Result<PreparedRunCommit> {
        Ok(PreparedRunCommit {
            native_report: outcome.native_report,
            resolved_sessions: outcome.resolved_sessions,
            run_metadata: outcome.run_metadata,
            deferred_execution_failure: outcome.deferred_execution_failure,
            run_outcome_failure: None,
            profile_metric_coverage_failed: None,
        })
    }

    fn finish(&mut self, committed: PreparedRunCommit) -> Result<PreparedRunReceipt> {
        let PreparedRunCommit {
            native_report,
            resolved_sessions: _,
            run_metadata,
            run_outcome_failure,
            deferred_execution_failure,
            profile_metric_coverage_failed,
        } = committed;
        let summary_observation =
            aiperf_results::export::summary_observation(&native_report, Default::default());
        let was_cancelled = native_report.summary.was_cancelled;
        let mut run_metadata = run_metadata;
        record_summary_metadata(&native_report.summary, &mut run_metadata);
        self.report = Some(native_report);
        Ok(PreparedRunReceipt {
            was_cancelled,
            summary_observation,
            run_metadata,
            run_outcome_failure,
            deferred_execution_failure,
            profile_metric_coverage_failed,
            server_metrics_collection_stopped: false,
            failed_exporters: Vec::new(),
            console_summary: None,
        })
    }
}

/// Coordinator-owned report transaction for one prepared operation.
pub trait PreparedRunTransaction {
    /// Finalize, atomically persist, and acknowledge the authoritative report.
    fn commit_authoritative(&mut self, outcome: PreparedRunOutcome) -> Result<PreparedRunCommit>;

    /// Run best-effort exporters after run-owned post-commit work drains.
    fn finish(&mut self, committed: PreparedRunCommit) -> Result<PreparedRunReceipt>;
}

/// One completely prepared operation.
///
/// This trait intentionally has no `Send` bound: current high-performance
/// implementations own `Rc`/`RefCell` state on a current-thread Tokio runtime.
pub trait PreparedRunnerOperation: Debug {
    /// Redacted dataset provenance learned during source preparation.
    fn dataset_metadata(&self) -> Option<serde_json::Map<String, serde_json::Value>> {
        None
    }

    /// Recorded scenario outcome established while lowering this operation.
    fn recorded_replay_provenance(
        &self,
    ) -> Option<&aiperf_workloads::plan::RecordedReplayProvenanceFacts> {
        None
    }

    /// Execute the prepared run through its coordinator-owned report transaction.
    fn execute(
        self: Box<Self>,
        transaction: &mut dyn PreparedRunTransaction,
    ) -> Result<PreparedRunReceipt>;
}

/// Fully validated component selection retained between validation and prepare.
///
/// There is no transport×workload worker group object: the selection retains the two
/// independently resolved factories and the descriptor predicate has already
/// admitted the pair. Run-level validation and preparation are dispatched to the
/// workload factory, which resolves the transport's dispatcher/placement factory
/// by `transport_id`.
pub struct ValidatedRunnerSelection {
    transport_id: String,
    workload_id: String,
    transport: Box<dyn ValidatedTransportConfig>,
    workload: Box<dyn ValidatedWorkloadConfig>,
    workload_factory: Arc<dyn WorkloadFactory>,
}

impl Debug for ValidatedRunnerSelection {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ValidatedRunnerSelection")
            .field("transport_id", &self.transport_id)
            .field("workload_id", &self.workload_id)
            .finish_non_exhaustive()
    }
}

impl ValidatedRunnerSelection {
    fn validate_resolved_replay_controls(&self, run: &BenchmarkRun) -> Result<()> {
        ensure!(
            run.cfg.system_idle_gap_cap_seconds.is_none()
                || self.workload_id == "graph"
                || (self.workload_id == "scheduled"
                    && aiperf_core::config::model::workload_kind::scheduled_agentic_replay_consumes_idle_cap(
                        &run.cfg
                    )),
            "--system-idle-gap-cap-seconds requires a resolved graph replay dataset or scheduled agentic_replay phase"
        );
        Ok(())
    }

    /// Selected transport ID.
    pub fn transport_id(&self) -> &str {
        &self.transport_id
    }

    /// Selected workload ID.
    pub fn workload_id(&self) -> &str {
        &self.workload_id
    }
}

/// Project frozen streaming descriptors into catalog entries.
///
/// The descriptor is serialized verbatim, so a new streaming capability
/// declares its catalog metadata at its single registration site rather than in
/// a separate match here.
#[cfg(feature = "streaming")]
fn streaming_catalog_entries<D>(descriptors: Vec<&'static D>) -> BTreeMap<String, CatalogEntry>
where
    D: Serialize + StreamingCatalogDescriptor,
{
    descriptors
        .into_iter()
        .filter_map(|descriptor| {
            // A descriptor that cannot serialize is a build-time bug in the
            // registering extension, not a runtime data error; drop it from the
            // catalog rather than panicking in a discovery path.
            let metadata = serde_json::to_value(descriptor).ok()?;
            Some((
                descriptor.catalog_id().to_owned(),
                CatalogEntry {
                    description: Some(descriptor.catalog_description()),
                    metadata,
                },
            ))
        })
        .collect()
}

/// Catalog identity shared by every streaming descriptor.
#[cfg(feature = "streaming")]
trait StreamingCatalogDescriptor {
    /// Stable registry identifier.
    fn catalog_id(&self) -> &'static str;

    /// Human-readable implementation description.
    fn catalog_description(&self) -> &'static str;
}

#[cfg(feature = "streaming")]
macro_rules! streaming_catalog_descriptor {
    ($($descriptor:ty),+ $(,)?) => {
        $(
            impl StreamingCatalogDescriptor for $descriptor {
                fn catalog_id(&self) -> &'static str {
                    self.id
                }

                fn catalog_description(&self) -> &'static str {
                    self.description
                }
            }
        )+
    };
}

#[cfg(feature = "streaming")]
streaming_catalog_descriptor!(
    aiperf_workloads::streaming::source::StreamingSourceDescriptor,
    aiperf_workloads::streaming::format::StreamingFormatDescriptor,
    aiperf_workloads::streaming::session::StreamingSessionProgramDescriptor,
    aiperf_workloads::streaming::action::StreamingActionSinkDescriptor,
);

/// Protocol-v2 transport/workload registration and selection over the one
/// unified [`AIPerfRegistry`].
///
/// Transports and workloads are independent name-keyed sub-registries. There is
/// no central compatibility matrix; each workload resolves and validates its
/// transport-specific execution path during preparation.
impl AIPerfRegistry {
    /// Register one transport factory, rejecting duplicate IDs.
    pub fn register_transport(&mut self, factory: Arc<dyn TransportFactory>) -> Result<()> {
        let descriptor = factory.descriptor();
        let id = checked_descriptor_id(descriptor.id, "transport")?;
        let projection =
            aiperf_workloads::planning::transport_option_capability_projection(descriptor)?;
        commit_on_clone(self, move |staged| {
            staged
                .transports
                .insert(id.into_string(), factory)
                .map_err(|DuplicateName(id)| anyhow!("duplicate runner transport ID {id:?}"))?;
            staged
                .register_option_capability_projection(projection)
                .map_err(anyhow::Error::new)
        })
    }

    /// Register one alternate workload execution, rejecting duplicate transport IDs.
    pub fn register_canonical_execution(
        &mut self,
        execution: Arc<dyn CanonicalWorkloadExecution>,
    ) -> Result<()> {
        let id = checked_descriptor_id(execution.transport_id(), "alternate execution")?;
        self.alternate_executions
            .insert(id.into_string(), execution)
            .map_err(|DuplicateName(id)| anyhow!("duplicate alternate execution ID {id:?}"))
    }

    /// Resolve the alternate execution bound to `transport_id`, or `None` when
    /// no crate registered one for this build.
    pub fn canonical_execution(
        &self,
        transport_id: &str,
    ) -> Option<Arc<dyn CanonicalWorkloadExecution>> {
        self.alternate_executions.get(transport_id).cloned()
    }

    /// Register the distributed-execution hooks, rejecting a second registration
    /// (only one distributed crate can ever be linked).
    pub fn register_distributed_hooks(
        &mut self,
        hooks: Arc<dyn crate::kernel::distributed_hooks::DistributedExecutionHooks>,
    ) -> Result<()> {
        // Deliberately does NOT also call `distributed_hooks::set_global_distributed_hooks`
        // here, even though the global exists for exactly this hook type. This method
        // is invoked from `DistributedExtension::register` (`crate::distributed`'s
        // `AIPerfExtension` impl), which tests can invoke against a disposable
        // per-test registry. A `OnceLock` is process-wide, not per-registry: if this method set it, the
        // first test in the binary that registers hooks would leak into every later
        // test's `global_distributed_hooks()` read, silently, for the rest of the
        // process. Only the standalone `register_distributed` free function calls
        // `set_global_distributed_hooks` directly — real CLI startup reaches it
        // exactly once.
        self.distributed_hooks
            .insert(
                crate::kernel::distributed_hooks::DISTRIBUTED_HOOKS_KEY,
                hooks,
            )
            .map_err(|DuplicateName(_)| anyhow!("distributed execution hooks already registered"))
    }

    /// Resolve the registered distributed-execution hooks, or `None` when no
    /// crate registered one for this build.
    pub fn distributed_hooks(
        &self,
    ) -> Option<Arc<dyn crate::kernel::distributed_hooks::DistributedExecutionHooks>> {
        self.distributed_hooks
            .get(crate::kernel::distributed_hooks::DISTRIBUTED_HOOKS_KEY)
            .cloned()
    }

    /// Register one workload factory, rejecting duplicate IDs.
    pub fn register_workload(&mut self, factory: Arc<dyn WorkloadFactory>) -> Result<()> {
        let id = checked_descriptor_id(factory.descriptor().id, "workload")?;
        self.workloads
            .insert(id.into_string(), factory)
            .map_err(|DuplicateName(id)| anyhow!("duplicate runner workload ID {id:?}"))
    }

    /// Resolve one registered transport factory by ID for native-execution
    /// binding, returning `None` when no transport with that ID is compiled in.
    pub fn transport_factory(&self, id: &str) -> Option<Arc<dyn TransportFactory>> {
        self.transports.get(id).cloned()
    }

    /// Return transport descriptors in deterministic ID order.
    pub fn transport_descriptors(&self) -> Vec<&'static TransportDescriptor> {
        self.transports
            .values()
            .map(|factory| factory.descriptor())
            .collect()
    }

    /// Resolve the transport whose declared `url_schemes` accepts `url`'s
    /// scheme.
    ///
    /// This is the consumer that turns the `url_schemes` catalog fact
    /// ([`TransportDescriptor::url_schemes`]) into a *selection*: each
    /// transport declares the schemes it accepts once, at its registration
    /// site, and this scan is what resolves a URL to one of them. It
    /// reproduces the oracle's `detect_transport_from_url`
    /// (`inference_client.py:29-54` at the pinned
    /// revision): the scheme is matched case-insensitively against each
    /// registered transport's declared schemes, the first match in the
    /// deterministic ID order [`Self::transport_descriptors`] returns wins,
    /// and a scheme no transport declares is an error.
    ///
    /// The oracle registers only `http`/`https`, so its scan has exactly one
    /// outcome. Native additionally ships the `grpc` and `websocket`
    /// transports, whose descriptors declare `grpc`/`grpcs` and `ws`/`wss`;
    /// this resolver is what makes those transports reachable by scheme.
    /// `sagemaker` declares no scheme, so it is never selected here.
    pub fn transport_for_url(&self, url: &str) -> Result<&'static str> {
        let scheme = url_scheme(url);
        self.transport_descriptors()
            .into_iter()
            .find(|descriptor| descriptor.url_schemes.contains(&scheme.as_str()))
            .map(|descriptor| descriptor.id)
            .ok_or_else(|| {
                // The oracle echoes the URL; an endpoint URL is a supported
                // credential carrier (userinfo and sensitive query
                // parameters), so the diagnostic keeps the oracle's shape but
                // redacts those spans.
                anyhow!(
                    "No transport found for URL scheme '{scheme}' in: {}",
                    aiperf_core::model::exchange::redact::redact_url(url)
                )
            })
    }

    /// Return workload descriptors in deterministic ID order.
    pub fn workload_descriptors(&self) -> Vec<&'static WorkloadDescriptor> {
        self.workloads
            .values()
            .map(|factory| factory.descriptor())
            .collect()
    }

    /// Resolve components and enforce workload-specific resource presence
    /// before transport preparation or any endpoint/sidecar work.
    pub fn validate_selection_for_run(
        &self,
        run: &BenchmarkRun,
    ) -> Result<ValidatedRunnerSelection> {
        let mut resolved = run.clone();
        let format_resolution =
            aiperf_workloads::dataset::loaders::format_resolution::resolve_graph_dataset_formats(
                &mut resolved,
                self.dataset_formats(),
            )?;
        aiperf_core::config::validate::validate_finite_replay_format_resolution(
            &resolved.cfg,
            matches!(
                format_resolution,
                aiperf_workloads::dataset::loaders::format_resolution::DatasetFormatResolution::Deferred
            ),
        )?;
        self.validate_selection_format_resolved(&resolved, format_resolution)
    }

    /// Selection over a run whose omitted file formats the caller already
    /// resolved. `validate_run_static` resolves once and reuses the outcome
    /// here so a source probed during validation is not re-probed (repeated
    /// whole-document reads for linear inputs) and cannot be re-detected
    /// behind the validation result — a source deferred at validation stays
    /// deferred for selection.
    pub(crate) fn validate_selection_format_resolved(
        &self,
        run: &BenchmarkRun,
        format_resolution: aiperf_workloads::dataset::loaders::format_resolution::DatasetFormatResolution,
    ) -> Result<ValidatedRunnerSelection> {
        let (workload_id, workload_config) =
            aiperf_workloads::input::execution_input::factory_workload_input_resolved(run)?;
        let is_pending_file = format_resolution
            == aiperf_workloads::dataset::loaders::format_resolution::DatasetFormatResolution::Deferred
            && workload_id.as_str() == "scheduled"
            && matches!(run.cfg.datasets.as_deref(), Some([aiperf_core::config::model::dataset::Dataset::File(file)]) if file.format.is_none());
        ensure!(
            run.cfg.system_idle_gap_cap_seconds.is_none()
                || workload_id.as_str() == "graph"
                || (workload_id.as_str() == "scheduled"
                    && aiperf_core::config::model::workload_kind::scheduled_agentic_replay_consumes_idle_cap(
                        &run.cfg
                    ))
                || is_pending_file,
            "--system-idle-gap-cap-seconds requires a resolved graph replay dataset or scheduled agentic_replay phase"
        );
        let workload_factory = self
            .workloads
            .get(workload_id.as_str())
            .ok_or_else(|| unknown_component("workload", &workload_id, self.workloads.keys()))?;
        let validated_workload = workload_factory
            .validate(&workload_config)
            .map_err(|error| anyhow!("workload {:?}: {error:#}", workload_id.as_str()))?;
        let requirements = workload_factory.requirements(validated_workload.as_ref())?;
        validate_resource_requirements(run, requirements.resources)?;

        let (transport_id, transport_config) = factory_transport_input(run)?;
        let transport_factory = self
            .transports
            .get(transport_id.as_str())
            .ok_or_else(|| unknown_component("transport", &transport_id, self.transports.keys()))?;
        let validated_transport = transport_factory
            .validate(&transport_config, &requirements)
            .map_err(|error| anyhow!("transport {:?}: {error:#}", transport_id.as_str()))?;

        // Each workload resolves and validates its transport-specific execution
        // path during preparation.
        Ok(ValidatedRunnerSelection {
            transport_id: transport_id.into_string(),
            workload_id: workload_id.into_string(),
            transport: validated_transport,
            workload: validated_workload,
            workload_factory: workload_factory.clone(),
        })
    }

    /// Apply workload-owned run-level validation after component configs and
    /// endpoint profiles have been strictly decoded.
    pub fn validate_run(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        selection: &ValidatedRunnerSelection,
    ) -> Result<()> {
        selection.workload_factory.validate_run(
            run,
            context,
            selection.transport.as_ref(),
            selection.workload.as_ref(),
            &selection.transport_id,
        )
    }

    /// Prepare through the coordinator-owned product registry and normalized
    /// endpoint-profile context.
    ///
    /// Preparation is dispatched to the workload factory, which resolves the
    /// transport's dispatcher/placement factory by `transport_id`.
    pub fn prepare_with_context(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        selection: ValidatedRunnerSelection,
    ) -> Result<Box<dyn PreparedRunnerOperation>> {
        selection.validate_resolved_replay_controls(run)?;
        selection.workload_factory.prepare_with_context(
            run,
            context,
            selection.transport,
            selection.workload,
            &selection.transport_id,
        )
    }

    /// Materialize one validated workload without opening execution transports.
    ///
    /// The selected workload reuses its ordinary source loader and canonical
    /// lowerer, then strips process-local bindings through the runtime snapshot
    /// contract. The validated transport remains intentionally unused: cache
    /// creation must not perform readiness or inference I/O.
    pub fn materialize_prepared_input_with_context(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        selection: ValidatedRunnerSelection,
    ) -> Result<MaterializedWorkloadInput> {
        selection.validate_resolved_replay_controls(run)?;
        selection
            .workload_factory
            .materialize_prepared_input(run, context, selection.workload)
    }

    /// Resolve one workload's effective tokenizer identity without opening its
    /// dataset source, for prepared-artifact compatibility validation.
    pub fn tokenizer_for_run(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        selection: &ValidatedRunnerSelection,
    ) -> Result<Option<TokenizerSpec>> {
        selection.validate_resolved_replay_controls(run)?;
        selection
            .workload_factory
            .tokenizer_for_run(run, context, selection.workload.as_ref())
    }

    /// Prepare through the coordinator-owned product registry using a
    /// caller-restored canonical dataset plan instead of the selected
    /// workload's own source loader.
    ///
    /// The validated transport is unused here for the same reason as in
    /// [`Self::materialize_prepared_input_with_context`]: the run being
    /// prepared is a genuinely live execution, so the transport is still
    /// resolved and bound normally by the workload factory. Only the
    /// dataset-loading step is replaced.
    pub fn prepare_with_restored_dataset(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        selection: ValidatedRunnerSelection,
        tokenizer: Option<TokenizerSpec>,
        dataset: crate::phase::execute::plan::NativeDatasetPlan,
    ) -> Result<Box<dyn PreparedRunnerOperation>> {
        selection.validate_resolved_replay_controls(run)?;
        selection.workload_factory.prepare_with_restored_dataset(
            run,
            context,
            selection.transport,
            selection.workload,
            &selection.transport_id,
            tokenizer,
            dataset,
        )
    }

    /// Bind an archive's sealed decoder output to fresh streaming actions.
    #[cfg(feature = "streaming")]
    pub fn prepare_with_restored_streaming(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        selection: ValidatedRunnerSelection,
        snapshot: Arc<aiperf_workloads::streaming::snapshot::PreparedStreamingSnapshot>,
    ) -> Result<Box<dyn PreparedRunnerOperation>> {
        selection.validate_resolved_replay_controls(run)?;
        selection.workload_factory.prepare_with_restored_streaming(
            run,
            context,
            selection.transport,
            selection.workload,
            &selection.transport_id,
            snapshot,
        )
    }

    /// Prepare admission facts and publication from one authored lowering.
    pub fn prepare_distributed_corpus(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        selection: &ValidatedRunnerSelection,
    ) -> Result<DistributedPreparedCorpus> {
        selection.validate_resolved_replay_controls(run)?;
        anyhow::ensure!(
            crate::runtime::online_execution::resolve_native_execution(
                context,
                selection.transport.as_ref(),
                crate::runtime::online_execution::typed_transport(run)?,
            )?
            .is_some(),
            "HTTP prepared-corpus delivery requires native transport execution"
        );
        selection.workload_factory.prepare_distributed_corpus(
            run,
            context,
            selection.workload.as_ref(),
        )
    }

    /// Resolve the exact resident-corpus facts for distributed controller
    /// admission, when the selected workload owns one.
    pub fn distributed_corpus_facts(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        selection: &ValidatedRunnerSelection,
    ) -> Result<Option<crate::kernel::distributed_hooks::DistributedCorpusFacts>> {
        selection.validate_resolved_replay_controls(run)?;
        selection.workload_factory.distributed_corpus_facts(
            run,
            context,
            selection.transport.as_ref(),
            selection.workload.as_ref(),
            &selection.transport_id,
        )
    }

    /// Register one streaming dataset source factory, rejecting duplicate IDs.
    #[cfg(feature = "streaming")]
    pub fn register_stream_source(
        &mut self,
        factory: Arc<dyn StreamingDatasetSourceFactory>,
    ) -> Result<()> {
        let id = checked_descriptor_id(factory.descriptor().id, "streaming source")?;
        self.stream_sources
            .insert(id.into_string(), factory)
            .map_err(|DuplicateName(id)| anyhow!("duplicate streaming source ID {id:?}"))
    }

    /// Register one streaming format factory, rejecting duplicate IDs.
    #[cfg(feature = "streaming")]
    pub fn register_stream_format(
        &mut self,
        factory: Arc<dyn StreamingDatasetFormatFactory>,
    ) -> Result<()> {
        let id = checked_descriptor_id(factory.descriptor().id, "streaming format")?;
        self.stream_formats
            .insert(id.into_string(), factory)
            .map_err(|DuplicateName(id)| anyhow!("duplicate streaming format ID {id:?}"))
    }

    /// Register one streaming session-program factory, rejecting duplicate IDs.
    #[cfg(feature = "streaming")]
    pub fn register_stream_session_program(
        &mut self,
        factory: Arc<dyn StreamingSessionProgramFactory>,
    ) -> Result<()> {
        let id = checked_descriptor_id(factory.descriptor().id, "streaming session program")?;
        self.stream_session_programs
            .insert(id.into_string(), factory)
            .map_err(|DuplicateName(id)| anyhow!("duplicate streaming session program ID {id:?}"))
    }

    /// Register one streaming action-sink factory, rejecting duplicate IDs.
    #[cfg(feature = "streaming")]
    pub fn register_stream_action_sink(
        &mut self,
        factory: Arc<dyn StreamingActionSinkFactory>,
    ) -> Result<()> {
        let id = checked_descriptor_id(factory.descriptor().id, "streaming action sink")?;
        self.stream_action_sinks
            .insert(id.into_string(), factory)
            .map_err(|DuplicateName(id)| anyhow!("duplicate streaming action sink ID {id:?}"))
    }

    /// Resolve one registered streaming source factory by ID.
    ///
    /// Returns `None` for every identifier that is not compiled into this
    /// distribution: there is no manifest scan, dynamic load, or fallback.
    #[cfg(feature = "streaming")]
    pub fn stream_source_factory(
        &self,
        id: &str,
    ) -> Option<Arc<dyn StreamingDatasetSourceFactory>> {
        self.stream_sources.get(id).cloned()
    }

    /// Resolve one registered streaming format factory by ID.
    #[cfg(feature = "streaming")]
    pub fn stream_format_factory(
        &self,
        id: &str,
    ) -> Option<Arc<dyn StreamingDatasetFormatFactory>> {
        self.stream_formats.get(id).cloned()
    }

    /// Resolve one registered streaming session-program factory by ID.
    #[cfg(feature = "streaming")]
    pub fn stream_session_program_factory(
        &self,
        id: &str,
    ) -> Option<Arc<dyn StreamingSessionProgramFactory>> {
        self.stream_session_programs.get(id).cloned()
    }

    /// Resolve one registered streaming action-sink factory by ID.
    #[cfg(feature = "streaming")]
    pub fn stream_action_sink_factory(
        &self,
        id: &str,
    ) -> Option<Arc<dyn StreamingActionSinkFactory>> {
        self.stream_action_sinks.get(id).cloned()
    }

    /// Return streaming source descriptors in deterministic normalized-ID order.
    #[cfg(feature = "streaming")]
    pub fn stream_source_descriptors(&self) -> Vec<&'static StreamingSourceDescriptor> {
        self.stream_sources
            .values()
            .map(|factory| factory.descriptor())
            .collect()
    }

    /// Return streaming format descriptors in deterministic normalized-ID order.
    #[cfg(feature = "streaming")]
    pub fn stream_format_descriptors(&self) -> Vec<&'static StreamingFormatDescriptor> {
        self.stream_formats
            .values()
            .map(|factory| factory.descriptor())
            .collect()
    }

    /// Return streaming session-program descriptors in deterministic order.
    #[cfg(feature = "streaming")]
    pub fn stream_session_program_descriptors(
        &self,
    ) -> Vec<&'static StreamingSessionProgramDescriptor> {
        self.stream_session_programs
            .values()
            .map(|factory| factory.descriptor())
            .collect()
    }

    /// Return streaming action-sink descriptors in deterministic order.
    #[cfg(feature = "streaming")]
    pub fn stream_action_sink_descriptors(&self) -> Vec<&'static StreamingActionSinkDescriptor> {
        self.stream_action_sinks
            .values()
            .map(|factory| factory.descriptor())
            .collect()
    }

    /// Serialize the exact endpoint and transport catalog linked into this binary.
    ///
    /// Lives here rather than on `Catalog` (`aiperf_core::protocol`) because the
    /// registry is the authority on what is linked in; `aiperf_core::protocol`
    /// owns the shape, not the inventory.
    #[expect(
        clippy::expect_used,
        reason = "invariant: static endpoint descriptors are plain serializable data"
    )]
    pub fn catalog(&self) -> Catalog {
        let endpoint = self
            .endpoints()
            .descriptors()
            .map(|descriptor| {
                (
                    descriptor.id.to_owned(),
                    CatalogEntry {
                        description: Some(descriptor.description),
                        metadata: serde_json::to_value(descriptor)
                            .expect("static endpoint descriptors are serializable"),
                    },
                )
            })
            .collect();
        let transport = self
            .transport_descriptors()
            .into_iter()
            .map(|descriptor| {
                (
                    descriptor.id.to_owned(),
                    CatalogEntry {
                        description: Some(descriptor.description),
                        metadata: serde_json::json!({
                            "transport_type": descriptor.id,
                            "clock": descriptor.clock,
                            "features": descriptor.features,
                            "url_schemes": descriptor.url_schemes,
                        }),
                    },
                )
            })
            .collect();
        let dataset_sampler = self
            .samplers()
            .names()
            .into_iter()
            .map(|name| {
                (
                    name.to_owned(),
                    CatalogEntry {
                        description: None,
                        metadata: Value::Null,
                    },
                )
            })
            .collect();
        Catalog {
            schema_version: "1.0",
            endpoint,
            transport,
            custom_dataset_loader: BTreeMap::new(),
            public_dataset_loader: BTreeMap::new(),
            dataset_sampler,
            #[cfg(feature = "streaming")]
            stream_source: streaming_catalog_entries(self.stream_source_descriptors()),
            #[cfg(not(feature = "streaming"))]
            stream_source: BTreeMap::new(),
            #[cfg(feature = "streaming")]
            stream_format: streaming_catalog_entries(self.stream_format_descriptors()),
            #[cfg(not(feature = "streaming"))]
            stream_format: BTreeMap::new(),
            #[cfg(feature = "streaming")]
            stream_session_program: streaming_catalog_entries(
                self.stream_session_program_descriptors(),
            ),
            #[cfg(not(feature = "streaming"))]
            stream_session_program: BTreeMap::new(),
            #[cfg(feature = "streaming")]
            stream_action_sink: streaming_catalog_entries(self.stream_action_sink_descriptors()),
            #[cfg(not(feature = "streaming"))]
            stream_action_sink: BTreeMap::new(),
        }
    }

    /// Enumerate every source × format × session × action-sink × transport
    /// combination this frozen registry declares as supported.
    ///
    /// The declared-supported predicate is
    /// [`StreamingCapabilityAgreement::validate`] itself; there is deliberately
    /// no second compatibility rulebook to drift from it. The endpoint axis is
    /// not enumerated here because its selection is authored per run rather
    /// than implied by the linked inventory.
    #[cfg(feature = "streaming")]
    pub fn declared_supported_cross_product(&self) -> Vec<StreamingCapabilitySelection> {
        let mut selections = Vec::new();
        for source in self.stream_source_descriptors() {
            for format in self.stream_format_descriptors() {
                for session in self.stream_session_program_descriptors() {
                    for action_sink in self.stream_action_sink_descriptors() {
                        for transport in self.transport_descriptors() {
                            let selection = StreamingCapabilitySelection {
                                source,
                                format,
                                session,
                                action_sink,
                                transport,
                                endpoint: None,
                            };
                            if StreamingCapabilityAgreement::validate(selection.descriptors())
                                .is_ok()
                            {
                                selections.push(selection);
                            }
                        }
                    }
                }
            }
        }
        selections
    }
}

/// One fully selected streaming capability combination, descriptors only.
///
/// Every field is a frozen registry descriptor. The selection holds no
/// configuration, no prepared object, no handle, and no owned bytes, so
/// constructing or validating one cannot perform work.
#[cfg(feature = "streaming")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StreamingCapabilitySelection {
    /// Selected streaming source implementation.
    pub source: &'static StreamingSourceDescriptor,
    /// Selected streaming format implementation.
    pub format: &'static StreamingFormatDescriptor,
    /// Selected streaming session program.
    pub session: &'static StreamingSessionProgramDescriptor,
    /// Selected streaming action-sink binding.
    pub action_sink: &'static StreamingActionSinkDescriptor,
    /// Selected protocol-v2 transport.
    pub transport: &'static TransportDescriptor,
    /// Optional selected endpoint dialect.
    pub endpoint: Option<&'static EndpointDescriptor>,
}

#[cfg(feature = "streaming")]
impl StreamingCapabilitySelection {
    /// Borrow this selection as the descriptor-only agreement input.
    #[must_use]
    pub const fn descriptors(&self) -> StreamingSelectedDescriptors {
        StreamingSelectedDescriptors {
            source: self.source,
            format: self.format,
            session: self.session,
            action_sink: self.action_sink,
            transport: self.transport,
            endpoint: self.endpoint,
        }
    }

    /// Return the stable IDs of every selected descriptor.
    #[must_use]
    pub const fn ids(&self) -> StreamingSelectionIds {
        self.descriptors().ids()
    }
}

/// Descriptor-only input accepted by [`StreamingCapabilityAgreement::validate`].
#[cfg(feature = "streaming")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StreamingSelectedDescriptors {
    /// Selected streaming source implementation.
    pub source: &'static StreamingSourceDescriptor,
    /// Selected streaming format implementation.
    pub format: &'static StreamingFormatDescriptor,
    /// Selected streaming session program.
    pub session: &'static StreamingSessionProgramDescriptor,
    /// Selected streaming action-sink binding.
    pub action_sink: &'static StreamingActionSinkDescriptor,
    /// Selected protocol-v2 transport.
    pub transport: &'static TransportDescriptor,
    /// Optional selected endpoint dialect.
    pub endpoint: Option<&'static EndpointDescriptor>,
}

#[cfg(feature = "streaming")]
impl StreamingSelectedDescriptors {
    /// Return the stable IDs of every selected descriptor.
    #[must_use]
    pub const fn ids(&self) -> StreamingSelectionIds {
        StreamingSelectionIds {
            source: self.source.id,
            format: self.format.id,
            session: self.session.id,
            action_sink: self.action_sink.id,
            transport: self.transport.id,
            endpoint: match self.endpoint {
                Some(endpoint) => Some(endpoint.id),
                None => None,
            },
        }
    }
}

/// Stable IDs of one selected streaming capability combination.
#[cfg(feature = "streaming")]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct StreamingSelectionIds {
    /// Selected source ID.
    pub source: &'static str,
    /// Selected format ID.
    pub format: &'static str,
    /// Selected session-program ID.
    pub session: &'static str,
    /// Selected action-sink ID.
    pub action_sink: &'static str,
    /// Selected transport ID.
    pub transport: &'static str,
    /// Selected endpoint ID, when one was supplied.
    pub endpoint: Option<&'static str>,
}

#[cfg(feature = "streaming")]
impl Display for StreamingSelectionIds {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "source={:?} format={:?} session_program={:?} action_sink={:?} transport={:?}",
            self.source, self.format, self.session, self.action_sink, self.transport
        )?;
        if let Some(endpoint) = self.endpoint {
            write!(formatter, " endpoint={endpoint:?}")?;
        }
        Ok(())
    }
}

/// Composite retained-state behavior reported by an accepted agreement.
///
/// This is a report, not a gate: a selection that reaches this point has
/// already been admitted. Later resource ownership reads it to size budgets.
#[cfg(feature = "streaming")]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct StreamingRetentionReport {
    /// Source-owned retained-state requirement.
    pub source: StreamingSourceRetention,
    /// Decoder-owned retained-state requirement.
    pub format: FormatStateRetention,
    /// Session-owned retained-state requirement.
    pub session: SessionStateRetention,
    /// Action-result retained-state requirement.
    pub action_sink: ActionResultRetention,
    /// Whether any selected stage needs validated spill authority.
    pub needs_spill_authority: bool,
    /// Whether any selected stage needs a durable resume root.
    pub needs_durable_resume: bool,
}

/// Exact capability that first refused a selected streaming combination.
#[cfg(feature = "streaming")]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamingIncompatibleCapability {
    /// The format needs a partition access shape the source cannot provide.
    SourceAccess,
    /// The format requires event time the source does not carry.
    SourceEventTime,
    /// The format requires stable record identity the source does not carry.
    SourceStableRecordIds,
    /// The source declares no resume granularity.
    SourceResume,
    /// The format must hold its complete input, which a growing source forbids.
    FormatResidentInput,
    /// The format declares no accepted media type or no canonical output schema.
    FormatProjection,
    /// The session program does not accept the format's output schema.
    SessionInputSchema,
    /// No selected closure proof can be produced by the source and format.
    SessionClosure,
    /// The session must hold its complete input, which a growing source forbids.
    SessionResidentInput,
    /// The action sink accepts none of the session's emitted action schemas.
    ActionSchema,
    /// The action sink must retain complete result history.
    ActionResidentResults,
    /// The action sink does not accept the selected transport.
    ActionTransport,
    /// The action sink does not accept the selected endpoint family.
    ActionEndpoint,
    /// A stage cannot execute on the transport's virtual clock.
    VirtualClock,
    /// The selection needs a durable resume root but no backend supplies one.
    CheckpointDurability,
    /// The selected backend does not publish one atomic generation.
    CheckpointAtomicGenerations,
    /// The backend advertises result segments without leased readers.
    CheckpointLeasedReaders,
    /// The selection routes session state across worker groups the backend cannot reach.
    CheckpointPlacement,
}

#[cfg(feature = "streaming")]
impl StreamingIncompatibleCapability {
    /// Return the stable lowercase diagnostic code.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::SourceAccess => "source_access",
            Self::SourceEventTime => "source_event_time",
            Self::SourceStableRecordIds => "source_stable_record_ids",
            Self::SourceResume => "source_resume",
            Self::FormatResidentInput => "format_resident_input",
            Self::FormatProjection => "format_projection",
            Self::SessionInputSchema => "session_input_schema",
            Self::SessionClosure => "session_closure",
            Self::SessionResidentInput => "session_resident_input",
            Self::ActionSchema => "action_schema",
            Self::ActionResidentResults => "action_resident_results",
            Self::ActionTransport => "action_transport",
            Self::ActionEndpoint => "action_endpoint",
            Self::VirtualClock => "virtual_clock",
            Self::CheckpointDurability => "checkpoint_durability",
            Self::CheckpointAtomicGenerations => "checkpoint_atomic_generations",
            Self::CheckpointLeasedReaders => "checkpoint_leased_readers",
            Self::CheckpointPlacement => "checkpoint_placement",
        }
    }
}

/// Refusal naming every selected descriptor ID and the first incompatibility.
#[cfg(feature = "streaming")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StreamingCapabilityError {
    /// Complete selected combination.
    pub selected: StreamingSelectionIds,
    /// First capability that refused the combination.
    pub capability: StreamingIncompatibleCapability,
}

#[cfg(feature = "streaming")]
impl Display for StreamingCapabilityError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "incompatible streaming capability selection [{}]: first incompatible capability {}",
            self.selected,
            self.capability.code()
        )
    }
}

#[cfg(feature = "streaming")]
impl std::error::Error for StreamingCapabilityError {}

/// Accepted descriptor-only agreement for one streaming capability selection.
#[cfg(feature = "streaming")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StreamingCapabilityPlan {
    selected: StreamingSelectionIds,
    agreed_action_schema: &'static str,
    agreed_fragment_schema: &'static str,
    retention: StreamingRetentionReport,
    session_placement: SessionPlacement,
    action_placement: ActionPlacement,
    format_projection: FormatProjection,
}

#[cfg(feature = "streaming")]
impl StreamingCapabilityPlan {
    /// Return every selected descriptor ID in this accepted plan.
    #[must_use]
    pub const fn selected_ids(&self) -> StreamingSelectionIds {
        self.selected
    }

    /// Return how many times each selected factory is prepared by this plan.
    ///
    /// The agreement admits one descriptor per category, so every selected
    /// factory is prepared exactly once downstream. A value other than `1`
    /// would mean a category was selected twice, which the agreement cannot
    /// represent.
    #[must_use]
    pub const fn preparation_count_per_factory(&self) -> usize {
        1
    }

    /// Canonical action schema agreed between session program and action sink.
    #[must_use]
    pub const fn agreed_action_schema(&self) -> &'static str {
        self.agreed_action_schema
    }

    /// Canonical fragment schema agreed between format and session program.
    #[must_use]
    pub const fn agreed_fragment_schema(&self) -> &'static str {
        self.agreed_fragment_schema
    }

    /// Composite retained-state behavior of the accepted selection.
    #[must_use]
    pub const fn retention(&self) -> StreamingRetentionReport {
        self.retention
    }

    /// Session ownership placement declared by the accepted session program.
    #[must_use]
    pub const fn session_placement(&self) -> SessionPlacement {
        self.session_placement
    }

    /// Action binding placement declared by the accepted action sink.
    #[must_use]
    pub const fn action_placement(&self) -> ActionPlacement {
        self.action_placement
    }

    /// Projection behavior declared by the accepted format.
    #[must_use]
    pub const fn format_projection(&self) -> FormatProjection {
        self.format_projection
    }
}

/// Descriptor-only cross-format streaming capability agreement.
///
/// The agreement is a pure predicate over frozen registry metadata. It accepts
/// descriptors only: it never validates authored configuration, never calls a
/// factory's `validate`/`prepare`, never touches the filesystem, the network,
/// a clock, and never allocates a lease. Generation
/// one deliberately advertises, requires, and refuses **no** encrypted or
/// sensitive-session-state capability; `protects_sensitive_state` on a backend
/// descriptor is never read here.
#[cfg(feature = "streaming")]
#[derive(Clone, Copy, Debug, Default)]
pub struct StreamingCapabilityAgreement;

#[cfg(feature = "streaming")]
impl StreamingCapabilityAgreement {
    /// Admit one descriptor-only streaming capability combination.
    ///
    /// Returns the first incompatible capability together with every selected
    /// descriptor ID. Checks run in a fixed order — source, format, session,
    /// action, transport/endpoint, clock — so the reported
    /// capability is deterministic for a given selection.
    pub fn validate(
        selected: StreamingSelectedDescriptors,
    ) -> std::result::Result<StreamingCapabilityPlan, StreamingCapabilityError> {
        let ids = selected.ids();
        let refuse = |capability| StreamingCapabilityError {
            selected: ids,
            capability,
        };
        let source = selected.source;
        let format = selected.format;
        let session = selected.session;
        let action_sink = selected.action_sink;
        let transport = selected.transport;

        let source_grows = source.modes.contains(&StreamingSourceMode::Follow);

        // Source × format.
        if !source.access.contains(&format.required_access) {
            return Err(refuse(StreamingIncompatibleCapability::SourceAccess));
        }
        if format.has_event_time && !source.has_event_time {
            return Err(refuse(StreamingIncompatibleCapability::SourceEventTime));
        }
        if format.has_stable_record_ids && !source.has_stable_record_ids {
            return Err(refuse(
                StreamingIncompatibleCapability::SourceStableRecordIds,
            ));
        }
        if source.resume.is_empty() {
            return Err(refuse(StreamingIncompatibleCapability::SourceResume));
        }
        if format.media_types.is_empty() || format.output_schema.is_empty() {
            return Err(refuse(StreamingIncompatibleCapability::FormatProjection));
        }
        if source_grows && format.retention == FormatStateRetention::ResidentInput {
            return Err(refuse(StreamingIncompatibleCapability::FormatResidentInput));
        }

        // Format × session program.
        if !session
            .fragment_input_schemas
            .contains(&format.output_schema)
        {
            return Err(refuse(StreamingIncompatibleCapability::SessionInputSchema));
        }
        if source_grows && session.retention == SessionStateRetention::ResidentInput {
            return Err(refuse(
                StreamingIncompatibleCapability::SessionResidentInput,
            ));
        }
        if !session
            .closure
            .iter()
            .any(|closure| closure_is_provable(*closure, source, format))
        {
            return Err(refuse(StreamingIncompatibleCapability::SessionClosure));
        }

        // Session × action sink.
        let Some(agreed_action_schema) = session
            .action_schemas
            .iter()
            .copied()
            .find(|schema| action_sink.accepted_schemas.contains(schema))
        else {
            return Err(refuse(StreamingIncompatibleCapability::ActionSchema));
        };
        if action_sink.retention == ActionResultRetention::ResidentTotal {
            return Err(refuse(
                StreamingIncompatibleCapability::ActionResidentResults,
            ));
        }

        // Action sink × transport and optional endpoint.
        // An empty transport_ids/endpoint_kinds means "does not require a
        // specific transport/endpoint" (e.g. session_state no-op sink) —
        // compatible with any transport and any endpoint.
        if !action_sink.transport_ids.is_empty()
            && !action_sink.transport_ids.contains(&transport.id)
        {
            return Err(refuse(StreamingIncompatibleCapability::ActionTransport));
        }
        if let Some(endpoint) = selected.endpoint
            && !action_sink.endpoint_kinds.is_empty()
            && !action_sink.endpoint_kinds.contains(&endpoint.service_kind)
        {
            return Err(refuse(StreamingIncompatibleCapability::ActionEndpoint));
        }

        // Clock family.
        if transport.clock == ClockKind::Sim
            && !(source.supports_virtual_clock
                && format.supports_virtual_clock
                && session.supports_virtual_clock
                && action_sink.supports_virtual_clock)
        {
            return Err(refuse(StreamingIncompatibleCapability::VirtualClock));
        }

        // Spilled session or format state has no durable authority to write
        // to, so a spill-retaining composition is refused outright.
        let needs_spill_authority = format.retention == FormatStateRetention::BoundedSpill
            || session.retention == SessionStateRetention::BoundedSpill;
        let needs_durable_resume = source.retention
            == StreamingSourceRetention::ResumeRootReachability
            || needs_spill_authority;
        if needs_spill_authority {
            return Err(refuse(
                StreamingIncompatibleCapability::CheckpointDurability,
            ));
        }

        Ok(StreamingCapabilityPlan {
            selected: ids,
            agreed_action_schema,
            agreed_fragment_schema: format.output_schema,
            retention: StreamingRetentionReport {
                source: source.retention,
                format: format.retention,
                session: session.retention,
                action_sink: action_sink.retention,
                needs_spill_authority,
                needs_durable_resume,
            },
            session_placement: session.placement,
            action_placement: action_sink.placement,
            format_projection: format.projection,
        })
    }
}

/// Whether one declared closure proof can actually be produced by the selected
/// source and format.
#[cfg(feature = "streaming")]
const fn closure_is_provable(
    closure: SessionClosureCapability,
    source: &'static StreamingSourceDescriptor,
    format: &'static StreamingFormatDescriptor,
) -> bool {
    let source_seals = !matches!(source.modes, [StreamingSourceMode::Follow]);
    match closure {
        // A terminal record in the decoded stream needs nothing from ordering.
        SessionClosureCapability::ExplicitClose | SessionClosureCapability::LossyInactivity => true,
        SessionClosureCapability::MonotonicSequence => format.has_stable_record_ids,
        SessionClosureCapability::HardWatermark => format.has_event_time,
        SessionClosureCapability::FiniteSeal => source_seals,
        SessionClosureCapability::CompleteSortedRun => source_seals,
    }
}

/// Descriptor-only resolution of one authored dataset-stream resource.
#[cfg(feature = "streaming")]
#[derive(Debug)]
pub struct PreparedStreamingResourcePlan {
    stream_id: String,
    plans: Vec<StreamingCapabilityPlan>,
    selection_digest: aiperf_workloads::streaming::identity::ContentDigest,
}

#[cfg(feature = "streaming")]
impl PreparedStreamingResourcePlan {
    /// Name of the stream selected by shadow replay.
    #[must_use]
    pub fn stream_id(&self) -> &str {
        &self.stream_id
    }

    /// Accepted agreements, one per bound action kind, in canonical kind order.
    #[must_use]
    pub fn plans(&self) -> &[StreamingCapabilityPlan] {
        &self.plans
    }

    /// Frozen digest of the complete admitted selection.
    #[must_use]
    pub const fn selection_digest(&self) -> aiperf_workloads::streaming::identity::ContentDigest {
        self.selection_digest
    }
}

/// Refusal produced while resolving an authored dataset-stream resource.
#[cfg(feature = "streaming")]
#[derive(Debug)]
pub enum StreamingResourceError {
    /// The authored resource was validated against a different reliability policy.
    ReliabilityPolicyDigestMismatch,
    /// A named component is not compiled into this distribution.
    UnknownComponent {
        /// Component category (`source`, `format`, …).
        kind: &'static str,
        /// Requested identifier.
        requested: String,
        /// Compiled identifiers, comma-separated.
        available: String,
    },
    /// The descriptor-only agreement refused the combination.
    Incompatible(StreamingCapabilityError),
}

#[cfg(feature = "streaming")]
impl Display for StreamingResourceError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ReliabilityPolicyDigestMismatch => write!(
                formatter,
                "dataset_streams was authored against a different reliability policy"
            ),
            Self::UnknownComponent {
                kind,
                requested,
                available,
            } => write!(
                formatter,
                "streaming {kind} {requested:?} is not compiled into this distribution; \
                 available: {available}"
            ),
            Self::Incompatible(error) => Display::fmt(error, formatter),
        }
    }
}

#[cfg(feature = "streaming")]
impl std::error::Error for StreamingResourceError {}

/// Descriptor inputs the host already owns when a stream resource is resolved.
///
/// The endpoint descriptor is resolved by the caller rather than here, which is
/// what keeps [`AIPerfRegistry::validate_dataset_streams`] a pure function of
/// frozen descriptors.
#[cfg(feature = "streaming")]
#[derive(Clone, Copy, Debug)]
pub struct StreamingResourceContext<'a> {
    /// Selected protocol-v2 transport.
    pub transport: &'static TransportDescriptor,
    /// Selected endpoint dialect, when the run authored one.
    pub endpoint: Option<&'static EndpointDescriptor>,
    /// Host-prepared reliability policy for this run.
    pub reliability_policy:
        &'a aiperf_workloads::streaming::reliability::PreparedStreamingIssuePolicy,
}

#[cfg(feature = "streaming")]
impl AIPerfRegistry {
    /// Resolve and admit one authored dataset-stream resource, descriptors only.
    ///
    /// Performs no I/O, opens no source, calls no factory `validate`/`prepare`,
    /// allocates no lease, and reads no clock. It resolves each named component
    /// exactly once, runs the descriptor-only agreement per bound action kind,
    /// and freezes one digest over the admitted selection.
    ///
    /// The reliability-policy digest is compared first, before any lookup, so a
    /// resource authored against a different policy cannot cause any effect at
    /// all.
    pub fn validate_dataset_streams(
        &self,
        spec: &aiperf_workloads::input::execution_input::DatasetStreamsSpecV2,
        context: StreamingResourceContext<'_>,
    ) -> std::result::Result<PreparedStreamingResourcePlan, StreamingResourceError> {
        if let Some(authored) = spec.reliability_policy_digest
            && authored.as_bytes() != context.reliability_policy.digest().as_bytes()
        {
            return Err(StreamingResourceError::ReliabilityPolicyDigestMismatch);
        }

        let replay = &spec.shadow_replay;
        // The typed projection validates this cross-reference; retain an
        // explicit error here so malformed direct calls cannot panic.
        let stream = spec
            .items
            .iter()
            .find(|item| item.id == replay.stream)
            .ok_or_else(|| StreamingResourceError::UnknownComponent {
                kind: "stream",
                requested: replay.stream.clone(),
                available: joined_streaming_ids(spec.items.iter().map(|item| item.id.as_str())),
            })?;

        let source = self
            .stream_source_factory(stream.source.id.as_str())
            .ok_or_else(|| self.unknown_stream("source", stream.source.id.as_str()))?
            .descriptor();
        let format = self
            .stream_format_factory(stream.format.id.as_str())
            .ok_or_else(|| self.unknown_stream("format", stream.format.id.as_str()))?
            .descriptor();
        let session = self
            .stream_session_program_factory(stream.session_program.id.as_str())
            .ok_or_else(|| {
                self.unknown_stream("session_program", stream.session_program.id.as_str())
            })?
            .descriptor();
        let mut plans = Vec::with_capacity(replay.actions.len());
        for component in replay.actions.values() {
            let action_sink = self
                .stream_action_sink_factory(component.id.as_str())
                .ok_or_else(|| self.unknown_stream("action_sink", component.id.as_str()))?
                .descriptor();
            let plan = StreamingCapabilityAgreement::validate(StreamingSelectedDescriptors {
                source,
                format,
                session,
                action_sink,
                transport: context.transport,
                endpoint: context.endpoint,
            })
            .map_err(StreamingResourceError::Incompatible)?;
            plans.push(plan);
        }

        let selection_digest = streaming_selection_digest(&stream.id, &plans);
        Ok(PreparedStreamingResourcePlan {
            stream_id: stream.id.clone(),
            plans,
            selection_digest,
        })
    }

    fn unknown_stream(&self, kind: &'static str, requested: &str) -> StreamingResourceError {
        let available = match kind {
            "source" => joined_streaming_ids(self.stream_source_descriptors().iter().map(|d| d.id)),
            "format" => joined_streaming_ids(self.stream_format_descriptors().iter().map(|d| d.id)),
            "session_program" => joined_streaming_ids(
                self.stream_session_program_descriptors()
                    .iter()
                    .map(|d| d.id),
            ),
            "action_sink" => {
                joined_streaming_ids(self.stream_action_sink_descriptors().iter().map(|d| d.id))
            }
            _ => String::new(),
        };
        StreamingResourceError::UnknownComponent {
            kind,
            requested: requested.to_owned(),
            available,
        }
    }
}

/// The coordinator-facing adapter over [`AIPerfRegistry::validate_dataset_streams`].
///
/// It assembles the descriptor context the pure check needs and prepares the
/// host reliability policy from the resource's own resolved fields. Every
/// failure it returns is a refusal before source polling, factory preparation,
/// or endpoint issue.
#[cfg(feature = "streaming")]
impl AIPerfRegistry {
    /// Validate the run's `dataset_streams` resource, or `Ok(None)` when absent.
    pub fn validate_dataset_streams_for_run(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        selection: &ValidatedRunnerSelection,
    ) -> Result<Option<PreparedStreamingResourcePlan>> {
        let Some(spec) = dataset_streams_for_run(run)? else {
            return Ok(None);
        };
        ensure!(
            crate::kernel::worker_group_launcher::worker_group_count_for_run(run) <= 1,
            "distributed multi-worker-group runs (runtime.worker_groups > 1) do not yet \
             support cfg.dataset_streams; supply cfg.datasets instead or run with a single \
             worker group"
        );

        let factory = self
            .transport_factory(selection.transport_id())
            .ok_or_else(|| {
                anyhow!(
                    "transport {:?} disappeared from the frozen registry",
                    selection.transport_id()
                )
            })?;
        let transport = factory.descriptor();

        // A stream run always authors endpoints, so the default profile is
        // present; resolving it here keeps `validate_dataset_streams` a pure
        // function of descriptors.
        let profile = context.default_endpoint_profile()?;
        let endpoint = Some(
            self.endpoints()
                .resolve_factory(&profile.endpoint_id)?
                .descriptor(),
        );

        let reliability_policy =
            aiperf_workloads::input::streaming_policy::prepare_streaming_policy(&spec.reliability)
                .map_err(|error| anyhow!("run.resources.dataset_streams.reliability: {error:?}"))?;

        self.check_endpoint_retry_safety(&spec)?;

        self.validate_dataset_streams(
            &spec,
            StreamingResourceContext {
                transport,
                endpoint,
                reliability_policy: &reliability_policy,
            },
        )
        .map(Some)
        .map_err(|error| anyhow!("{error}"))
    }

    /// Refuse an authored endpoint retry the selected action sink cannot honor.
    ///
    /// Checked here rather than inside the descriptor-only agreement because it
    /// is a policy-versus-capability question: the agreement decides whether the
    /// combination can run at all, this decides whether it can be retried.
    fn check_endpoint_retry_safety(
        &self,
        spec: &aiperf_workloads::input::execution_input::DatasetStreamsSpecV2,
    ) -> Result<()> {
        if spec.reliability.endpoint_retry_limit == 0 {
            return Ok(());
        }
        for component in spec.shadow_replay.actions.values() {
            let Some(factory) = self.stream_action_sink_factory(component.id.as_str()) else {
                // The unknown-component refusal is `validate_dataset_streams`'
                // job and produces a better message; defer to it.
                return Ok(());
            };
            ensure!(
                factory.descriptor().endpoint_retry_safety
                    != aiperf_workloads::streaming::action::EndpointRetrySafety::Unproven,
                "dataset_streams.reliability.endpoint_retry_limit must be 0: action sink {:?} \
                 proves neither pre-acceptance nor logical idempotency, so retrying would \
                 duplicate work at the target",
                component.id.as_str()
            );
        }
        Ok(())
    }
}

#[cfg(feature = "streaming")]
fn joined_streaming_ids<'a>(ids: impl Iterator<Item = &'a str>) -> String {
    let joined = ids.collect::<Vec<_>>().join(", ");
    if joined.is_empty() {
        "<none>".to_owned()
    } else {
        joined
    }
}

/// Freeze one digest over the complete admitted selection.
///
/// Field-length prefixing matches the established streaming digest idiom in
/// `streaming/identity.rs`, so no two distinct selections collide by
/// concatenation.
#[cfg(feature = "streaming")]
fn streaming_selection_digest(
    stream_id: &str,
    plans: &[StreamingCapabilityPlan],
) -> aiperf_workloads::streaming::identity::ContentDigest {
    fn update(hasher: &mut blake3::Hasher, field: &[u8]) {
        hasher.update(&(field.len() as u64).to_le_bytes());
        hasher.update(field);
    }

    let mut hasher = blake3::Hasher::new();
    update(&mut hasher, b"aiperf.streaming.selection.v1");
    update(&mut hasher, stream_id.as_bytes());
    for plan in plans {
        let ids = plan.selected_ids();
        update(&mut hasher, ids.source.as_bytes());
        update(&mut hasher, ids.format.as_bytes());
        update(&mut hasher, ids.session.as_bytes());
        update(&mut hasher, ids.action_sink.as_bytes());
        update(&mut hasher, ids.transport.as_bytes());
        update(&mut hasher, ids.endpoint.unwrap_or("").as_bytes());
        update(&mut hasher, plan.agreed_action_schema().as_bytes());
        update(&mut hasher, plan.agreed_fragment_schema().as_bytes());
    }
    aiperf_workloads::streaming::identity::ContentDigest::from_bytes(*hasher.finalize().as_bytes())
}

fn checked_descriptor_id(value: &str, kind: &str) -> Result<ComponentId> {
    value
        .parse()
        .map_err(|error: String| anyhow!("invalid runner {kind} descriptor ID: {error}"))
}

fn validate_resource_requirements(
    run: &BenchmarkRun,
    requirements: ResourceRequirementsV2,
) -> Result<()> {
    let workload_id = workload_kind(&run.cfg).workload_id();
    for (resource, requirement) in requirements.entries() {
        let present = match resource {
            crate::kernel::run_requirements::RunResourceV2::Models => run.cfg.models.is_some(),
            crate::kernel::run_requirements::RunResourceV2::Endpoints => run.cfg.endpoint.is_some(),
            crate::kernel::run_requirements::RunResourceV2::Metrics => run.cfg.metrics.is_some(),
            crate::kernel::run_requirements::RunResourceV2::Artifacts => {
                run.cfg.artifacts.is_some()
            }
            // Sidecars are runtime-prepared from the typed telemetry policies;
            // the direct wire never carries a producer-lowered sidecar bag.
            crate::kernel::run_requirements::RunResourceV2::Sidecars => {
                aiperf_workloads::input::execution_input::has_enabled_telemetry_sidecar_policy(run)
            }
            crate::kernel::run_requirements::RunResourceV2::DatasetStreams => {
                run.cfg.dataset_streams.is_some()
            }
        };
        match (requirement, present) {
            (crate::kernel::run_requirements::ResourceRequirementV2::Required, false)
                if resource == crate::kernel::run_requirements::RunResourceV2::Sidecars =>
            {
                bail!(
                    "workload {workload_id:?} requires an enabled cfg.gpu_telemetry, cfg.server_metrics, or cfg.network_latency policy"
                );
            }
            (crate::kernel::run_requirements::ResourceRequirementV2::Required, false) => {
                bail!(
                    "workload {workload_id:?} requires run.cfg.{}",
                    resource.field_name()
                );
            }
            (crate::kernel::run_requirements::ResourceRequirementV2::Forbidden, true)
                if resource == crate::kernel::run_requirements::RunResourceV2::Sidecars =>
            {
                bail!("workload {workload_id:?} forbids enabled telemetry sidecar policies");
            }
            (crate::kernel::run_requirements::ResourceRequirementV2::Forbidden, true) => {
                bail!(
                    "workload {workload_id:?} forbids run.cfg.{}",
                    resource.field_name()
                );
            }
            (crate::kernel::run_requirements::ResourceRequirementV2::Required, true)
            | (crate::kernel::run_requirements::ResourceRequirementV2::Optional, _)
            | (crate::kernel::run_requirements::ResourceRequirementV2::Forbidden, false) => {}
        }
    }
    Ok(())
}

fn unknown_component<'a>(
    kind: &str,
    requested: &ComponentId,
    available: impl Iterator<Item = &'a RegistryId>,
) -> anyhow::Error {
    let choices = available
        .map(RegistryId::as_str)
        .collect::<Vec<_>>()
        .join(", ");
    anyhow!(
        "runner {kind} {:?} is not compiled into this distribution; available: {}",
        requested.as_str(),
        if choices.is_empty() {
            "<none>"
        } else {
            &choices
        }
    )
}

fn extension_rejected(error: anyhow::Error) -> ExtensionError {
    ExtensionError::rejected(format!("{error:#}"))
}

/// The transport-neutral executable workloads (`scheduled`, `graph`), and the
/// streaming shadow-replay workload when the `streaming` feature is built.
///
/// The workloads run over any registered transport (http, grpc, dry_run) and
/// resolve transport-specific execution inside their own prepare. Despite its
/// name, this extension registers no transport: the `http` transport
/// itself is macro-declared on `OnlineHttpTransportFactoryV2` and linked through
/// the default transport bundle.
#[derive(Debug, Clone, Copy, Default)]
pub struct HttpExtension;

impl AIPerfExtension for HttpExtension {
    fn name(&self) -> &str {
        "aiperf.transport.http"
    }

    #[expect(
        clippy::expect_used,
        reason = "invariant: the workload rule identifiers are canonical literals"
    )]
    fn register(&self, registry: &mut AIPerfRegistry) -> Result<(), ExtensionError> {
        crate::runtime::online_execution::register_online_workloads(registry)
            .map_err(extension_rejected)?;
        // The streaming shadow-replay workload registers here rather than from
        // a bare module declaration, which reaches no registry.
        #[cfg(feature = "streaming")]
        crate::runtime::streaming_execution::register_streaming_workloads(registry)
            .map_err(extension_rejected)?;
        registry.register_category_local_rule(
            aiperf_core::registry::registry_option::CategoryLocalRule::new(
                aiperf_core::registry::registry_option::RegistryRuleId::new("workload.selected.v1")
                    .expect("constant is canonical"),
                aiperf_core::registry::registry_option::CanonicalOptionId::new("workload.type")
                    .expect("constant is canonical"),
                aiperf_core::registry::registry_option::RegistryCategory::Workload,
                "selected workload must resolve in the composed workload registry",
            )
            .expect("built-in category-local rule metadata is valid"),
        )?;
        Ok(())
    }
}

/// Strict validated config owned by the built-in `http` transport.
///
/// Endpoint profiles own inference transport policy. The optional client block
/// is accepted only when a workload requests the isolated endpoint-control HTTP
/// capability, so no transport field can become inert on ordinary inference or
/// source-free archive synchronization paths.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct OnlineHttpTransportConfigV2 {
    /// Transport-wide ceilings inherited by every endpoint-control source handle.
    #[serde(default)]
    pub client: OnlineHttpControlClientConfigV2,
}

/// Strict transport ceiling for isolated endpoint-control HTTP.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct OnlineHttpControlClientConfigV2 {
    /// Maximum DNS/TCP/TLS/HTTP-handshake lifetime for any source.
    #[serde(default)]
    pub connect_timeout_ns: Option<i64>,
}

/// Strict validated config owned by the built-in `grpc` transport.
///
/// Endpoint profiles own targets, deadlines, metadata, and channel-reuse
/// policy, so the transport object remains intentionally empty and strict.
#[cfg(feature = "grpc")]
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OnlineGrpcTransportConfigV2 {}

/// Strict built-in static-accuracy workload authored config.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StaticAccuracyWorkloadConfigV2 {
    /// Number of local inference workers.
    pub worker_count: usize,
    /// Evaluator dataset intent retained for canonical worker preparation.
    pub dataset: Box<RawValue>,
    /// Tokenizer-factory-owned authored object.
    pub tokenizer: Box<RawValue>,
    /// Ordered scheduled inference phase objects.
    pub phases: Vec<PhaseSpec>,
    /// Canonical evaluator-owned authored accuracy object.
    pub accuracy: Box<RawValue>,
}

impl Debug for StaticAccuracyWorkloadConfigV2 {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("StaticAccuracyWorkloadConfigV2")
            .field("worker_count", &self.worker_count)
            .field("phase_count", &self.phases.len())
            .finish_non_exhaustive()
    }
}

/// Strict built-in live-agent (`agent`) workload authored config.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentWorkloadConfigV2 {
    /// Number of local execution workers.
    pub worker_count: usize,
    /// The `type: agent_tasks` dataset (the task corpus source).
    pub dataset: Box<RawValue>,
    /// Tokenizer-factory-owned authored object.
    pub tokenizer: Box<RawValue>,
    /// Ordered concurrency/rate phase objects (session arrival).
    pub phases: Vec<PhaseSpec>,
    /// The Config v2 `agent:` block.
    pub agent: Box<RawValue>,
}

impl Debug for AgentWorkloadConfigV2 {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AgentWorkloadConfigV2")
            .field("worker_count", &self.worker_count)
            .field("phase_count", &self.phases.len())
            .finish_non_exhaustive()
    }
}

/// Coordinator-owned immutable context shared by static run-level validation and
/// complete execution preparation.
///
/// One fresh runner process builds exactly one [`AIPerfRegistry`]. Workload
/// factories clone this cheap handle into their prepared operation; they never
/// invoke a built-in registry factory or independently decode endpoint policy.
#[derive(Clone)]
pub struct RunContext {
    distribution_id: DistributionIdentity,
    product_registry: Arc<AIPerfRegistry>,
    execution_factories: ExecutionFactories,
    lowering: aiperf_workloads::lowering::LoweringContext,
    live_publisher: Option<crate::capture::execute::live_publisher::LivePublisherInputs>,
    results_root: Option<Arc<aiperf_core::fsio::results_root::PreparedResultsRoot>>,
}

impl Debug for RunContext {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RunContext")
            .field("distribution_id", &self.distribution_id.get())
            .field("execution_factories", &self.execution_factories)
            .field(
                "sidecar_inputs",
                &self.lowering.sidecar_inputs().ids().collect::<Vec<_>>(),
            )
            .field(
                "endpoint_profiles",
                &self
                    .lowering
                    .endpoint_profiles()
                    .map(|(profile_id, _)| profile_id)
                    .collect::<Vec<_>>(),
            )
            .finish_non_exhaustive()
    }
}

impl RunContext {
    /// Freeze one validated profile collection beside the process registry.
    pub fn new(
        distribution_id: impl Into<DistributionIdentity>,
        product_registry: Arc<AIPerfRegistry>,
        execution_factories: ExecutionFactories,
        graph_inputs: Arc<dyn GraphInputAdapterResolver>,
        dataset_inputs: Arc<dyn DatasetInputAdapterResolver>,
        sidecar_inputs: Arc<PreparedSidecarInputs>,
        profiles: Vec<ValidatedEndpointProfileV2>,
    ) -> Result<Self> {
        let lowering = aiperf_workloads::lowering::LoweringContext::new(
            product_registry.endpoints().clone(),
            product_registry.dataset_formats().clone(),
            graph_inputs,
            dataset_inputs,
            sidecar_inputs,
            profiles,
            None,
        )?
        .with_local_tokenizer_loader(crate::kernel::preparation::load_spec_tokenizer);
        let distribution_id = distribution_id.into();
        // An injected identity is validated here; a deferred one is validated
        // where it is stamped, so composition never has to hash the image.
        if let Some(value) = distribution_id.known_value() {
            ensure!(
                value
                    .strip_prefix("blake3:")
                    .is_some_and(|value| value.len() == 64
                        && value
                            .bytes()
                            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())),
                "runner context distribution ID must be blake3 plus 64 lowercase hexadecimal digits"
            );
        }
        Ok(Self {
            distribution_id,
            product_registry,
            execution_factories,
            lowering,
            live_publisher: None,
            results_root: None,
        })
    }

    /// Record the seed the user authored when the coordinator has already
    /// normalized `BenchmarkRun::random_seed` to the effective RNG root.
    ///
    /// Exported `input_config` copies echo only an authored seed, so lowering
    /// must not read the normalized run seed as if the user had written it.
    pub(crate) fn with_authored_random_seed(mut self, authored: Option<u64>) -> Self {
        self.lowering = self.lowering.with_authored_random_seed(authored);
        self
    }

    /// Borrow the transport-neutral preparation context.
    pub fn lowering_context(&self) -> &aiperf_workloads::lowering::LoweringContext {
        &self.lowering
    }

    /// Retain the coordinator's already-prepared results authority without
    /// resolving the authored artifact path again during execution.
    pub(crate) fn with_results_root(
        mut self,
        root: Arc<aiperf_core::fsio::results_root::PreparedResultsRoot>,
    ) -> Self {
        self.results_root = Some(root);
        self
    }

    /// Clone the retained runtime-only results authority into prepared execution.
    pub(crate) fn results_root(
        &self,
    ) -> Option<Arc<aiperf_core::fsio::results_root::PreparedResultsRoot>> {
        self.results_root.clone()
    }

    /// Enable one run-owned configuration narrative after tokenizer preflight.
    /// Cloned preparation contexts share the once-only setup marker.
    pub(crate) fn with_configuration_narrative(mut self) -> Self {
        self.lowering = self.lowering.with_configuration_narrative();
        self
    }

    /// Announce real preparation only after pre-handoff tokenizer resolution.
    /// This setup-only marker does not participate in request/token hot paths.
    pub(crate) fn announce_configuration(&self) {
        self.lowering.announce_configuration();
    }

    /// Attach a runtime-only cooperative cancellation source to this context.
    pub fn with_cancellation(
        mut self,
        cancellation: aiperf_core::clock::cancellation::RunCancellation,
    ) -> Self {
        self.lowering = self.lowering.with_cancellation(cancellation);
        self
    }

    /// Clone the optional runtime-only cooperative cancellation source.
    pub fn cancellation(&self) -> Option<aiperf_core::clock::cancellation::RunCancellation> {
        self.lowering.cancellation()
    }

    /// Attach the runtime-only duplex-session identity (`EventWriterHandle`
    /// plus the process-wide `Sequencer`) a direct `--execute-v2` session
    /// already owns, so preparation can construct a real `LivePublisherHandle`
    /// at the point `LiveFanout` is built. `None` for every path that does not
    /// run behind the duplex protocol-v2 stdout stream (worker groups,
    /// non-Execute operations, tests).
    pub fn with_live_publisher(
        mut self,
        live_publisher: crate::capture::execute::live_publisher::LivePublisherInputs,
    ) -> Self {
        self.live_publisher = Some(live_publisher);
        self
    }

    /// Clone the optional runtime-only duplex-session live-publisher identity.
    pub fn live_publisher(
        &self,
    ) -> Option<crate::capture::execute::live_publisher::LivePublisherInputs> {
        self.live_publisher.clone()
    }

    /// Attach worker-local landed sources to a context without changing the
    /// canonical run retained for reporting and exports.
    pub fn with_source_overrides(mut self, overrides: PreparedSourceOverrides) -> Self {
        self.lowering = self.lowering.with_source_overrides(overrides);
        self
    }

    /// Exact executable distribution identity validated by the coordinator.
    pub fn distribution_id(&self) -> &str {
        self.distribution_id.get()
    }

    /// Borrow the single frozen product registry composed by the coordinator.
    pub fn product_registry(&self) -> &AIPerfRegistry {
        self.product_registry.as_ref()
    }

    /// Clone the cheap shared registry handle into a prepared operation.
    pub fn product_registry_handle(&self) -> Arc<AIPerfRegistry> {
        self.product_registry.clone()
    }

    /// Borrow the execution-placement universe frozen by the coordinator.
    pub fn execution_factories(&self) -> &ExecutionFactories {
        &self.execution_factories
    }

    /// Retain the exact execution-placement universe in a prepared operation.
    pub fn execution_factories_handle(&self) -> ExecutionFactories {
        self.execution_factories.clone()
    }

    /// Borrow the frozen graph-input resolver composed by the coordinator.
    pub fn graph_inputs(&self) -> &dyn GraphInputAdapterResolver {
        self.lowering.graph_inputs()
    }

    /// Borrow the frozen dataset-input resolver composed by the coordinator.
    pub fn dataset_inputs(&self) -> &dyn DatasetInputAdapterResolver {
        self.lowering.dataset_inputs()
    }

    /// Borrow runtime-only source substitutions for preparation.
    pub fn source_overrides(&self) -> &PreparedSourceOverrides {
        self.lowering.source_overrides()
    }

    /// Borrow the exact sidecar adapter outputs prepared by the coordinator.
    pub fn sidecar_inputs(&self) -> &PreparedSidecarInputs {
        self.lowering.sidecar_inputs()
    }

    /// Retain the same prepared sidecar bundle through pair execution.
    pub fn sidecar_inputs_handle(&self) -> Arc<PreparedSidecarInputs> {
        self.lowering.sidecar_inputs_handle()
    }

    /// Build the coordinator-owned native-report identity from frozen values.
    ///
    /// This is the sole bridge from process composition into report
    /// metadata. It never reopens authored JSON or asks a pair adapter to
    /// repeat endpoint or extension discovery.
    pub fn report_run_metadata(
        &self,
        distribution_id: impl Into<DistributionIdentity>,
        transport_id: impl Into<String>,
        workload_id: impl Into<String>,
    ) -> Result<ReportRunMetadata> {
        let (extensions, endpoint_profiles) = self.report_metadata_components()?;
        let distribution_id = distribution_id.into();
        let distribution_id = distribution_id
            .resolve()
            .map_err(|error| anyhow!("failed to identify the executing aiperf image: {error}"))?;
        Ok(ReportRunMetadata::new(
            distribution_id,
            transport_id,
            workload_id,
            extensions,
            endpoint_profiles,
        )?)
    }

    /// Validate every report-metadata component except the distribution
    /// identity, without resolving that identity.
    ///
    /// Static validation uses this so a process that never stamps provenance
    /// never hashes its image.
    pub fn validate_report_metadata_components(
        &self,
        transport_id: impl Into<String>,
        workload_id: impl Into<String>,
    ) -> Result<()> {
        let (extensions, endpoint_profiles) = self.report_metadata_components()?;
        ReportRunMetadata::validate_components(
            transport_id,
            workload_id,
            extensions,
            endpoint_profiles,
        )?;
        Ok(())
    }

    fn report_metadata_components(
        &self,
    ) -> Result<(
        Vec<ReportExtensionIdentity>,
        Vec<ReportEndpointProfileIdentity>,
    )> {
        let extensions = self
            .product_registry
            .extension_names()
            .map(|name| ReportExtensionIdentity::new(name, None))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let endpoint_profiles = self
            .lowering
            .endpoint_profiles()
            .map(|(_, profile)| {
                ReportEndpointProfileIdentity::new(
                    profile.profile_id.clone(),
                    profile.endpoint_id.to_string(),
                )
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok((extensions, endpoint_profiles))
    }

    /// Resolve a run-local endpoint profile without reparsing authored JSON.
    pub fn endpoint_profile(&self, profile_id: &str) -> Result<&ValidatedEndpointProfileV2> {
        self.lowering.endpoint_profile(profile_id)
    }

    /// Resolve the endpoint profile identified by `default`.
    /// The run's validated endpoint profiles as the view native transports validate against.
    pub fn endpoint_profile_set(&self) -> crate::request::native_transport::EndpointProfileSet<'_> {
        crate::request::native_transport::EndpointProfileSet::new(
            self.lowering.endpoint_profiles_slice(),
            self.lowering.endpoint_profile_indexes(),
            self.product_registry.endpoints(),
        )
    }

    pub fn default_endpoint_profile(&self) -> Result<&ValidatedEndpointProfileV2> {
        self.endpoint_profile("default")
    }

    /// Iterate normalized profiles in authored order.
    ///
    /// Keeping this sequence intact lets prepared endpoint tables and report
    /// run metadata consume the same coordinator-owned identity ordering.
    pub fn endpoint_profiles(
        &self,
    ) -> impl ExactSizeIterator<Item = (&str, &ValidatedEndpointProfileV2)> {
        self.lowering.endpoint_profiles()
    }

    /// Retain the exact validated profile collection in a prepared adapter.
    ///
    /// This is intentionally a clone of the shared handle, not a projection
    /// into an execution-specific DTO. Transport/workload adapters therefore
    /// pass the same normalized objects from validation into worker-local
    /// endpoint and transport preparation.
    pub fn endpoint_profiles_handle(&self) -> Arc<Vec<ValidatedEndpointProfileV2>> {
        self.lowering.endpoint_profiles_handle()
    }
}

/// Built-in scheduled workload descriptor.
pub static SCHEDULED_WORKLOAD_DESCRIPTOR: WorkloadDescriptor = WorkloadDescriptor {
    id: "scheduled",
    description: "Clock-paced scheduled request and session workloads",
};

/// Built-in direct graph workload descriptor.
pub static GRAPH_WORKLOAD_DESCRIPTOR: WorkloadDescriptor = WorkloadDescriptor {
    id: "graph",
    description: "Direct authored DAG lowering and whole-trace graph execution",
};

/// Built-in live-agent profile workload descriptor (HTTP only).
pub static AGENT_WORKLOAD_DESCRIPTOR: WorkloadDescriptor = WorkloadDescriptor {
    id: "agent",
    description: "Live agent sessions as scheduled profile load over the HTTP chat request plane",
};

/// Built-in static-accuracy workload descriptor (HTTP only).
pub static STATIC_ACCURACY_WORKLOAD_DESCRIPTOR: WorkloadDescriptor = WorkloadDescriptor {
    id: "static_accuracy",
    description: "Canonical-evaluator static accuracy over the scheduled HTTP path",
};

#[derive(Debug)]
struct OnlineHttpTransportFactoryV2;

crate::register_transport!(
    crate::runtime::extensions::declaration::TransportRegistration {
        bundle_type_id: crate::runtime::extensions::builtin_transports_bundle_type_id,
        origin: crate::runtime::extensions::declaration::DeclarationOrigin {
            package: env!("CARGO_PKG_NAME"),
            version: aiperf_core::version::VERSION,
            module: module_path!(),
            line: line!(),
            column: column!(),
            implementation: "OnlineHttpTransportFactoryV2",
        },
        id: "http",
        register: |registry| {
            crate::runtime::extensions::declaration::register_declared_transport(
                registry,
                "http",
                Arc::new(OnlineHttpTransportFactoryV2),
            )
        },
    }
);

impl TransportFactory for OnlineHttpTransportFactoryV2 {
    fn descriptor(&self) -> &'static TransportDescriptor {
        &ONLINE_HTTP_TRANSPORT_DESCRIPTOR
    }

    fn validate(
        &self,
        authored: &RawValue,
        requirements: &WorkloadRequirements,
    ) -> Result<Box<dyn ValidatedTransportConfig>> {
        let config =
            strict_decode::<OnlineHttpTransportConfigV2>(authored, "http transport config")?;
        ensure!(
            config
                .client
                .connect_timeout_ns
                .is_none_or(|timeout| timeout > 0),
            "http control client connect_timeout_ns must be positive"
        );
        ensure!(
            requirements
                .transport_features
                .contains("endpoint_control_http")
                || config.client == OnlineHttpControlClientConfigV2::default(),
            "http client config is forbidden when the workload does not request endpoint_control_http"
        );
        Ok(Box::new(config))
    }

    fn native_execution(
        &self,
        _config: &dyn ValidatedTransportConfig,
        context: &RunContext,
    ) -> Result<Option<Arc<dyn NativeTransportExecution>>> {
        Ok(Some(Arc::new(
            crate::request::http_execution::HttpNativeExecution::new(
                context.execution_factories().http_handle(),
            ),
        )))
    }
}

/// The SageMaker transport is the HTTP transport with the SageMaker overlay
/// (the oracle subclasses the HTTP
/// transport the same way): identical validated config shape, identical
/// execution, with the endpoint binding supplying the URL, headers, and
/// signing intent.
#[derive(Debug)]
struct SageMakerTransportFactoryV2;

crate::register_transport!(
    crate::runtime::extensions::declaration::TransportRegistration {
        bundle_type_id: crate::runtime::extensions::builtin_transports_bundle_type_id,
        origin: crate::runtime::extensions::declaration::DeclarationOrigin {
            package: env!("CARGO_PKG_NAME"),
            version: aiperf_core::version::VERSION,
            module: module_path!(),
            line: line!(),
            column: column!(),
            implementation: "SageMakerTransportFactoryV2",
        },
        id: "sagemaker",
        register: |registry| {
            crate::runtime::extensions::declaration::register_declared_transport(
                registry,
                "sagemaker",
                Arc::new(SageMakerTransportFactoryV2),
            )
        },
    }
);

impl TransportFactory for SageMakerTransportFactoryV2 {
    fn descriptor(&self) -> &'static TransportDescriptor {
        &SAGEMAKER_TRANSPORT_DESCRIPTOR
    }

    fn validate(
        &self,
        authored: &RawValue,
        requirements: &WorkloadRequirements,
    ) -> Result<Box<dyn ValidatedTransportConfig>> {
        OnlineHttpTransportFactoryV2.validate(authored, requirements)
    }

    fn native_execution(
        &self,
        config: &dyn ValidatedTransportConfig,
        context: &RunContext,
    ) -> Result<Option<Arc<dyn NativeTransportExecution>>> {
        OnlineHttpTransportFactoryV2.native_execution(config, context)
    }
}

#[cfg(feature = "grpc")]
#[derive(Debug)]
struct OnlineGrpcTransportFactoryV2;

#[cfg(feature = "grpc")]
crate::register_transport!(
    crate::runtime::extensions::declaration::TransportRegistration {
        bundle_type_id: crate::runtime::extensions::builtin_transports_bundle_type_id,
        origin: crate::runtime::extensions::declaration::DeclarationOrigin {
            package: env!("CARGO_PKG_NAME"),
            version: aiperf_core::version::VERSION,
            module: module_path!(),
            line: line!(),
            column: column!(),
            implementation: "OnlineGrpcTransportFactoryV2",
        },
        id: "grpc",
        register: |registry| {
            crate::runtime::extensions::declaration::register_declared_transport(
                registry,
                "grpc",
                Arc::new(OnlineGrpcTransportFactoryV2),
            )
        },
    }
);

#[cfg(feature = "grpc")]
impl TransportFactory for OnlineGrpcTransportFactoryV2 {
    fn descriptor(&self) -> &'static TransportDescriptor {
        &ONLINE_GRPC_TRANSPORT_DESCRIPTOR
    }

    fn validate(
        &self,
        authored: &RawValue,
        _requirements: &WorkloadRequirements,
    ) -> Result<Box<dyn ValidatedTransportConfig>> {
        Ok(Box::new(strict_decode::<OnlineGrpcTransportConfigV2>(
            authored,
            "grpc transport config",
        )?))
    }

    fn native_execution(
        &self,
        _config: &dyn ValidatedTransportConfig,
        _context: &RunContext,
    ) -> Result<Option<Arc<dyn NativeTransportExecution>>> {
        Ok(Some(Arc::new(
            crate::request::grpc_execution::GrpcNativeExecution::new(),
        )))
    }
}

#[cfg(feature = "websocket")]
#[derive(Debug)]
struct WebSocketTransportFactoryV2;

#[cfg(feature = "websocket")]
crate::register_transport!(
    crate::runtime::extensions::declaration::TransportRegistration {
        bundle_type_id: crate::runtime::extensions::builtin_transports_bundle_type_id,
        origin: crate::runtime::extensions::declaration::DeclarationOrigin {
            package: env!("CARGO_PKG_NAME"),
            version: aiperf_core::version::VERSION,
            module: module_path!(),
            line: line!(),
            column: column!(),
            implementation: "WebSocketTransportFactoryV2",
        },
        id: "websocket",
        register: |registry| {
            crate::runtime::extensions::declaration::register_declared_transport(
                registry,
                "websocket",
                Arc::new(WebSocketTransportFactoryV2),
            )
        },
    }
);

#[cfg(feature = "websocket")]
impl TransportFactory for WebSocketTransportFactoryV2 {
    fn descriptor(&self) -> &'static TransportDescriptor {
        &WEBSOCKET_TRANSPORT_DESCRIPTOR
    }

    fn validate(
        &self,
        authored: &RawValue,
        _requirements: &WorkloadRequirements,
    ) -> Result<Box<dyn ValidatedTransportConfig>> {
        Ok(Box::new(strict_decode::<
            aiperf_core::config::model::transport::WebSocketTransportConfig,
        >(authored, "websocket transport config")?))
    }

    fn native_execution(
        &self,
        config: &dyn ValidatedTransportConfig,
        _context: &RunContext,
    ) -> Result<Option<Arc<dyn NativeTransportExecution>>> {
        let config = config
            .as_any()
            .downcast_ref::<aiperf_core::config::model::transport::WebSocketTransportConfig>()
            .ok_or_else(|| anyhow!("websocket transport received an invalid validated config"))?
            .clone();
        Ok(Some(Arc::new(
            crate::request::ws_execution::WebSocketNativeExecution::new(config),
        )))
    }
}

/// Preserve the dataset-owned raw object across the scheduled/graph component
/// decoder's existing whole-input Value and strict typed acceptance gate.
/// Other component configs retain the ordinary strict decoder below.
pub(crate) fn decode_dataset_workload_config(
    authored: &RawValue,
    label: &str,
) -> Result<aiperf_workloads::lowering::WorkloadConfigV2> {
    // Keep global number/depth checks, unknown-field rejection and the
    // PhaseSpec/DistributionSpec self-describing-Value behavior unchanged. The
    // Value view also yields the decoded dataset object's literal key set,
    // collected into a `BTreeSet` by cloning the keys. This replaces a separate
    // `BTreeMap<_, IgnoredAny>` key parse; the allocation effect is unmeasured.
    // The raw-capture key parse still remains.
    let (mut config, validated_keys): (
        aiperf_workloads::lowering::WorkloadConfigV2,
        Option<BTreeSet<String>>,
    ) = strict_decode_with_metadata(authored, label, |value| {
        value
            .get("dataset")
            .and_then(Value::as_object)
            .map(|object| object.keys().cloned().collect())
    })?;
    let shape_mismatch = || {
        anyhow!("{label}: workload dataset object shape differs between validation and raw capture")
    };
    // Raw members are captured without eagerly decoding losing duplicates;
    // BTreeMap selects the same last dataset member as the Value gate.
    let mut members: BTreeMap<String, Box<RawValue>> =
        serde_json::from_str(authored.get()).map_err(|_| shape_mismatch())?;
    let dataset = members.remove("dataset").ok_or_else(shape_mismatch)?;
    // A first reserved RawValue token can change the Value visitor's object
    // shape. Compare only literal keys of both object views, never values or
    // numeric tokens, and never index one independently decoded view by another.
    let validated_keys = validated_keys.ok_or_else(shape_mismatch)?;
    let raw_keys: BTreeSet<String> =
        serde_json::from_str::<BTreeMap<String, serde::de::IgnoredAny>>(dataset.get())
            .map_err(|_| shape_mismatch())?
            .into_keys()
            .collect();
    if validated_keys != raw_keys {
        return Err(shape_mismatch());
    }
    // This is component-source decoding before common/format validation, not
    // an exported or redacted projection. The original text alone is carried.
    config.dataset = dataset;
    Ok(config)
}

pub(crate) fn validate_common_workload(
    worker_count: usize,
    dataset: &RawValue,
    tokenizer: &RawValue,
    phases: &[PhaseSpec],
) -> Result<()> {
    ensure!(worker_count > 0, "workload worker_count must be positive");
    let dataset_type = raw_object_type(dataset, "workload dataset")?;
    ensure!(
        dataset_type
            .as_deref()
            .is_some_and(|value| !value.trim().is_empty()),
        "workload dataset.type must be a non-empty string"
    );
    raw_object_type(tokenizer, "workload tokenizer")?;
    ensure!(!phases.is_empty(), "workload phases cannot be empty");
    let mut names = BTreeSet::new();
    for (index, phase) in phases.iter().enumerate() {
        let name = phase.common().name.as_str();
        ensure!(
            !name.trim().is_empty(),
            "workload phase {index}.name must be a non-empty string"
        );
        ensure!(
            names.insert(name.to_owned()),
            "duplicate workload phase name {name:?}"
        );
    }
    Ok(())
}

/// serde_json's `Value` visitor treats an object whose first key is this
/// private token as a wrapper around an embedded JSON string. Reading the
/// object literally would disagree with that view, so the probe reports the
/// shape and the caller falls back to the `Value` path for it.
const RAW_VALUE_TOKEN: &str = "$serde_json::private::RawValue";

/// Outcome of streaming one authored object without materializing it.
enum RawObjectProbe {
    /// The top-level JSON value is not an object.
    NotObject,
    /// The top-level value is an object; `type_field` is the last `type`
    /// value if it is a string (a later non-string clears an earlier string).
    Object { type_field: Option<String> },
    /// The object is serde_json's reserved RawValue wrapper; its literal
    /// shape differs from the `Value` view.
    ReservedTokenRoot,
}

impl<'de> Deserialize<'de> for RawObjectProbe {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct ProbeVisitor;

        impl<'de> serde::de::Visitor<'de> for ProbeVisitor {
            type Value = RawObjectProbe;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a JSON object")
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<RawObjectProbe, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let Some(first_key) = map.next_key::<String>()? else {
                    return Ok(RawObjectProbe::Object { type_field: None });
                };
                if first_key == RAW_VALUE_TOKEN {
                    map.next_value::<serde::de::IgnoredAny>()?;
                    while map
                        .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                        .is_some()
                    {}
                    return Ok(RawObjectProbe::ReservedTokenRoot);
                }
                let mut type_field = if first_key == "type" {
                    Some(map.next_value::<Value>()?)
                } else {
                    map.next_value::<serde::de::IgnoredAny>()?;
                    None
                };
                while let Some(key) = map.next_key::<String>()? {
                    if key == "type" {
                        type_field = Some(map.next_value::<Value>()?);
                    } else {
                        map.next_value::<serde::de::IgnoredAny>()?;
                    }
                }
                Ok(RawObjectProbe::Object {
                    type_field: type_field.and_then(|value| value.as_str().map(str::to_owned)),
                })
            }

            fn visit_bool<E>(self, _: bool) -> std::result::Result<RawObjectProbe, E> {
                Ok(RawObjectProbe::NotObject)
            }

            fn visit_i64<E>(self, _: i64) -> std::result::Result<RawObjectProbe, E> {
                Ok(RawObjectProbe::NotObject)
            }

            fn visit_u64<E>(self, _: u64) -> std::result::Result<RawObjectProbe, E> {
                Ok(RawObjectProbe::NotObject)
            }

            fn visit_f64<E>(self, _: f64) -> std::result::Result<RawObjectProbe, E> {
                Ok(RawObjectProbe::NotObject)
            }

            fn visit_str<E>(self, _: &str) -> std::result::Result<RawObjectProbe, E> {
                Ok(RawObjectProbe::NotObject)
            }

            fn visit_string<E>(self, _: String) -> std::result::Result<RawObjectProbe, E> {
                Ok(RawObjectProbe::NotObject)
            }

            fn visit_unit<E>(self) -> std::result::Result<RawObjectProbe, E> {
                Ok(RawObjectProbe::NotObject)
            }

            fn visit_seq<A>(self, mut seq: A) -> std::result::Result<RawObjectProbe, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                Ok(RawObjectProbe::NotObject)
            }
        }

        deserializer.deserialize_any(ProbeVisitor)
    }
}

/// Read one authored object's `type` without building a `Value` tree for the
/// whole object.
///
/// Callers must first pass the same text through whole-document `Value`
/// validation (the component decoder does this). On that admitted domain,
/// object-ness and the last `type` value match the `Value` view, including a
/// reserved RawValue wrapper at the root. This is not a standalone validator:
/// skipped values do not enforce `Value`'s depth/number limits or unwrap
/// nested reserved wrappers, so their refusals are intentionally not repeated.
fn raw_object_type(raw: &RawValue, label: &str) -> Result<Option<String>> {
    match serde_json::from_str::<RawObjectProbe>(raw.get())
        .map_err(|error| anyhow!("{label}: {error}"))?
    {
        RawObjectProbe::NotObject => bail!("{label} must be a JSON object"),
        RawObjectProbe::Object { type_field } => Ok(type_field),
        RawObjectProbe::ReservedTokenRoot => {
            let value: Value =
                serde_json::from_str(raw.get()).map_err(|error| anyhow!("{label}: {error}"))?;
            let object = value
                .as_object()
                .ok_or_else(|| anyhow!("{label} must be a JSON object"))?;
            Ok(object
                .get("type")
                .and_then(Value::as_str)
                .map(str::to_owned))
        }
    }
}

/// Config-level requirements for a built-in inference workload.
///
/// Built-in inference workloads use the inference resource matrix without
/// transport feature requirements.
pub(crate) fn inference_workload_requirements() -> WorkloadRequirements {
    WorkloadRequirements {
        transport_features: BTreeSet::new(),
        resources: crate::kernel::run_requirements::ResourceRequirementsV2::inference(),
    }
}

#[cfg(test)]
pub(crate) mod fixtures;

#[cfg(test)]
mod tests;

/// Registered strict decoder for the always-built `dry_run` transport.
#[derive(Debug, Clone, Copy, Default)]
pub struct DryRunTransportFactoryV2;

crate::register_transport!(
    crate::runtime::extensions::declaration::TransportRegistration {
        bundle_type_id: crate::runtime::extensions::builtin_transports_bundle_type_id,
        origin: crate::runtime::extensions::declaration::DeclarationOrigin {
            package: env!("CARGO_PKG_NAME"),
            version: aiperf_core::version::VERSION,
            module: module_path!(),
            line: line!(),
            column: column!(),
            implementation: "DryRunTransportFactoryV2",
        },
        id: "dry_run",
        register: |registry| {
            crate::runtime::extensions::declaration::register_declared_transport(
                registry,
                "dry_run",
                Arc::new(DryRunTransportFactoryV2),
            )
        },
    }
);

impl TransportFactory for DryRunTransportFactoryV2 {
    fn descriptor(&self) -> &'static TransportDescriptor {
        &DRY_RUN_TRANSPORT_DESCRIPTOR
    }

    fn validate(
        &self,
        authored: &RawValue,
        _requirements: &WorkloadRequirements,
    ) -> Result<Box<dyn crate::kernel::run_requirements::ValidatedTransportConfig>> {
        let config =
            strict_decode::<DryRunTransportConfigV2>(authored, "dry_run transport config")?;
        // Every analytic knob must be a finite, non-negative value: a latency, a
        // per-token/contention coefficient, or a jitter CV — none can be negative
        // or NaN without producing nonsensical fabricated timing.
        for (name, value) in [
            ("ttft_ms", config.ttft_ms),
            ("itl_ms", config.itl_ms),
            ("ttft_per_isl_token_ms", config.ttft_per_isl_token_ms),
            ("ttft_concurrency_quad_ms", config.ttft_concurrency_quad_ms),
            ("itl_per_osl_token_ms", config.itl_per_osl_token_ms),
            ("itl_concurrency_lin_ms", config.itl_concurrency_lin_ms),
            ("ttft_jitter_cv", config.ttft_jitter_cv),
            ("itl_jitter_cv", config.itl_jitter_cv),
        ] {
            ensure!(
                value >= 0.0 && value.is_finite(),
                "dry_run {name} must be a finite non-negative value, got {value}"
            );
        }
        if let Some(width) = config.virtual_workers.width {
            ensure!(width > 0, "dry_run virtual_workers.width must be positive");
        }
        let mut profiled = std::collections::BTreeSet::new();
        for profile in &config.virtual_workers.profiles {
            ensure!(
                profile.ttft_multiplier.is_finite() && profile.ttft_multiplier > 0.0,
                "dry_run virtual worker {} ttft_multiplier must be finite and positive",
                profile.worker
            );
            ensure!(
                profile.itl_multiplier.is_finite() && profile.itl_multiplier > 0.0,
                "dry_run virtual worker {} itl_multiplier must be finite and positive",
                profile.worker
            );
            ensure!(
                profiled.insert(profile.worker),
                "dry_run virtual worker profile {} is duplicated",
                profile.worker
            );
            if let Some(width) = config.virtual_workers.width {
                ensure!(
                    profile.worker < width,
                    "dry_run virtual worker profile {} is outside width {width}",
                    profile.worker
                );
            }
        }
        ensure!(
            config.virtual_workers.enabled
                || config.virtual_workers.contention_scope == VirtualContentionScope::Global,
            "dry_run virtual_workers.contention_scope requires enabled: true"
        );
        Ok(Box::new(config))
    }

    fn native_execution(
        &self,
        config: &dyn ValidatedTransportConfig,
        _context: &RunContext,
    ) -> Result<Option<Arc<dyn NativeTransportExecution>>> {
        let config = crate::kernel::run_requirements::ValidatedTransportConfig::as_any(config)
            .downcast_ref::<DryRunTransportConfigV2>()
            .ok_or_else(|| anyhow::anyhow!("dry_run transport received a non-dry_run config"))?;
        Ok(Some(Arc::new(DryRunNativeExecution {
            params: config.params(),
            virtual_workers: config.virtual_workers.clone(),
        })))
    }
}
