// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Statically linked extension composition for native AIPerf.
//!
//! Rust does not discover trait implementations automatically. A distribution
//! links ordinary Cargo dependencies, constructs one [`AIPerfRegistry`], and
//! explicitly applies their [`AIPerfExtension`] implementations before starting
//! any runtime or worker. The resulting implementation universe is fixed by the
//! build; there is no manifest scanning, dynamic import, or stable-library ABI.

use std::collections::BTreeSet;
use std::error::Error;
use std::fmt::{self, Display};
use std::sync::Arc;

#[cfg(feature = "otel")]
use aiperf_core::registry::registry_id::RegistryId;

pub mod declaration;

/// The transports this crate declares with [`register_transport!`](crate::register_transport).
#[derive(Clone, Copy, Debug, Default)]
pub struct BuiltinTransports;

/// Private selector for [`BuiltinTransports`]: only this crate can declare into it.
struct BuiltinTransportsBundle;

impl BuiltinTransports {
    /// Register every transport declared into this bundle, atomically.
    pub fn apply(registry: &mut AIPerfRegistry) -> anyhow::Result<()> {
        declaration::apply_transport_bundle::<BuiltinTransportsBundle>(registry)
    }
}

/// The bundle selector a built-in transport declaration names.
pub(crate) fn builtin_transports_bundle_type_id() -> std::any::TypeId {
    std::any::TypeId::of::<BuiltinTransportsBundle>()
}

/// The online workloads (`scheduled`, `graph`) this crate declares with
/// [`register_workload!`](crate::register_workload).
#[derive(Clone, Copy, Debug, Default)]
pub struct BuiltinOnlineWorkloads;

/// Private selector for [`BuiltinOnlineWorkloads`]: only this crate can declare into it.
struct BuiltinOnlineWorkloadsBundle;

impl BuiltinOnlineWorkloads {
    /// Register every workload declared into this bundle, atomically.
    pub fn apply(
        registry: &mut AIPerfRegistry,
        bindings: &declaration::WorkloadFactoryBindings,
    ) -> anyhow::Result<()> {
        declaration::apply_workload_bundle::<BuiltinOnlineWorkloadsBundle>(registry, bindings)
    }
}

/// The bundle selector a built-in online workload declaration names.
pub(crate) fn builtin_online_workloads_bundle_type_id() -> std::any::TypeId {
    std::any::TypeId::of::<BuiltinOnlineWorkloadsBundle>()
}

/// The streaming workloads (`shadow_replay`) this crate declares with
/// [`register_workload!`](crate::register_workload).
#[cfg(feature = "streaming")]
#[derive(Clone, Copy, Debug, Default)]
pub struct BuiltinStreamingWorkloads;

/// Private selector for [`BuiltinStreamingWorkloads`]: only this crate can declare into it.
#[cfg(feature = "streaming")]
struct BuiltinStreamingWorkloadsBundle;

#[cfg(feature = "streaming")]
impl BuiltinStreamingWorkloads {
    /// Register every workload declared into this bundle, atomically.
    pub fn apply(
        registry: &mut AIPerfRegistry,
        bindings: &declaration::WorkloadFactoryBindings,
    ) -> anyhow::Result<()> {
        declaration::apply_workload_bundle::<BuiltinStreamingWorkloadsBundle>(registry, bindings)
    }
}

/// The bundle selector a built-in streaming workload declaration names.
#[cfg(feature = "streaming")]
pub(crate) fn builtin_streaming_workloads_bundle_type_id() -> std::any::TypeId {
    std::any::TypeId::of::<BuiltinStreamingWorkloadsBundle>()
}
use aiperf_workloads::scheduling::transactional::{TransactionalRegistry, commit_on_clone};

/// Time one sub-phase of registry composition when `bench-support` is enabled.
///
/// Mirrors [`crate::runtime::coordinator::bench_phase!`] for the composition root, which
/// is the other half of the pre-engine startup interval the CLI-boundary
/// benchmark attributes. With the feature off it expands to its body alone, so
/// the production path is unchanged.
#[cfg(feature = "bench-support")]
macro_rules! compose_phase {
    ($name:literal, $body:expr) => {{
        let __compose_alloc_before = $crate::runtime::coordinator::bench_phases::alloc_reading();
        let __compose_started = std::time::Instant::now();
        let __compose_out = $body;
        let __compose_elapsed = __compose_started.elapsed().as_nanos();
        let __compose_alloc_after = $crate::runtime::coordinator::bench_phases::alloc_reading();
        $crate::runtime::coordinator::bench_phases::record(
            $name,
            __compose_elapsed,
            __compose_alloc_after
                .0
                .saturating_sub(__compose_alloc_before.0),
            __compose_alloc_after
                .1
                .saturating_sub(__compose_alloc_before.1),
        );
        __compose_out
    }};
}

/// Run one sub-phase of registry composition unchanged when `bench-support` is off.
#[cfg(not(feature = "bench-support"))]
macro_rules! compose_phase {
    ($name:literal, $body:expr) => {
        $body
    };
}

use crate::runtime::registry::{TransportFactory, WorkloadFactory};
use aiperf_core::endpoints::{
    Endpoint, EndpointFactory, EndpointRegistry, EndpointRegistryBuilder, EndpointRegistryError,
};
use aiperf_core::registry::registry_id::RegistryId as EndpointId;
use aiperf_core::registry::registry_option::CategoryLocalDeferral;
use aiperf_core::registry::registry_option::CategoryLocalRule;
use aiperf_core::registry::registry_option::RegistryCapabilityProjection;
use aiperf_core::registry::registry_option::RegistryCategory;
use aiperf_core::registry::registry_option::RegistryConstraintSet;
use aiperf_core::registry::registry_option::RegistryProjectionError;
use aiperf_core::registry::registry_option::RegistryRuleId;
use aiperf_core::registry::registry_option::RegistrySubject;
use aiperf_results::export::ExporterRegistry;
#[cfg(feature = "otel")]
use aiperf_results::export::otel::{
    BuiltinOtelLiveServices, OtelLiveServiceFactory, OtelLiveServiceRegistrySink,
};
use aiperf_workloads::dataset::loaders::LoaderRegistry;
use aiperf_workloads::dataset::{
    DatasetError, EndpointResolver as DatasetEndpointResolver, SamplerRegistry,
};
use aiperf_workloads::planning::{
    builtin_endpoint_option_deferrals, category_local_rule, validate_supported_constraint,
};
use aiperf_workloads::scheduling::actuator::ActuatorRegistry;
#[cfg(feature = "streaming")]
use aiperf_workloads::streaming::{
    action::StreamingActionSinkFactory,
    declaration::{
        BuiltinStreamingActionSinks, BuiltinStreamingFormats, BuiltinStreamingSessionPrograms,
        BuiltinStreamingSources, StreamingRegistrySink,
    },
    format::StreamingDatasetFormatFactory,
    session::StreamingSessionProgramFactory,
    source::StreamingDatasetSourceFactory,
};
// The built-in streaming formats and sources contribute the
// `#[distributed_slice]` records that populate
// `aiperf_workloads::streaming::declaration::STREAMING_{FORMAT,SOURCE}_REGISTRATIONS`.
// They are modules of `aiperf-workloads`, which this crate links whenever the
// `streaming` feature selects them, so no separate link-only import is needed.

/// Error returned while constructing or extending an [`AIPerfRegistry`].
#[derive(Debug)]
pub enum ExtensionError {
    /// A dataset-format, sampler, or endpoint registry rejected an entry.
    Dataset(DatasetError),
    /// The frozen endpoint registry rejected a factory descriptor.
    Endpoint(EndpointRegistryError),
    /// Registry-owned option metadata was inconsistent with the frozen composition.
    RegistryOption(RegistryProjectionError),
    /// An extension supplied an empty stable name.
    EmptyExtensionName,
    /// An extension name was already applied to this aggregate.
    DuplicateExtension(String),
    /// An extension rejected its own configuration or prerequisites.
    Rejected(String),
    /// A named extension failed while populating a staged aggregate.
    ExtensionRegistration {
        /// Stable extension name.
        name: String,
        /// Underlying typed registry error.
        source: Box<ExtensionError>,
    },
}

impl ExtensionError {
    /// Construct an extension-defined validation failure.
    pub fn rejected(message: impl Into<String>) -> Self {
        Self::Rejected(message.into())
    }
}

impl Display for ExtensionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dataset(error) => Display::fmt(error, f),
            Self::Endpoint(error) => Display::fmt(error, f),
            Self::RegistryOption(error) => Display::fmt(error, f),
            Self::EmptyExtensionName => f.write_str("extension name cannot be empty"),
            Self::DuplicateExtension(name) => {
                write!(f, "duplicate AIPerf extension {name:?}")
            }
            Self::Rejected(message) => write!(f, "extension registration rejected: {message}"),
            Self::ExtensionRegistration { name, source } => {
                write!(f, "AIPerf extension {name:?} failed to register: {source}")
            }
        }
    }
}

impl Error for ExtensionError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Dataset(error) => Some(error),
            Self::Endpoint(error) => Some(error),
            Self::RegistryOption(error) => Some(error),
            Self::ExtensionRegistration { source, .. } => Some(source.as_ref()),
            Self::EmptyExtensionName | Self::DuplicateExtension(_) | Self::Rejected(_) => None,
        }
    }
}

impl From<DatasetError> for ExtensionError {
    fn from(error: DatasetError) -> Self {
        Self::Dataset(error)
    }
}

impl From<EndpointRegistryError> for ExtensionError {
    fn from(error: EndpointRegistryError) -> Self {
        Self::Endpoint(error)
    }
}

impl From<RegistryProjectionError> for ExtensionError {
    fn from(error: RegistryProjectionError) -> Self {
        Self::RegistryOption(error)
    }
}

/// One statically linked package that contributes named trait implementations.
///
/// Implementations should contain no run state. Registration executes once in
/// the application composition root, before clocks, transports, or workers are
/// constructed.
pub trait AIPerfExtension {
    /// Stable package-level name used for duplicate detection and diagnostics.
    fn name(&self) -> &str;

    /// Add this package's implementations through the typed category registries.
    fn register(&self, registry: &mut AIPerfRegistry) -> Result<(), ExtensionError>;
}

/// Composition-root seam that constructs one frozen registry universe.
///
/// Stock runners use [`BuiltinAIPerfRegistryFactory`]. A custom statically
/// linked runner can inject its own factory and apply an explicit ordered set
/// of [`AIPerfExtension`] values without changing benchmark execution code.
pub trait AIPerfRegistryFactory {
    /// Build the registry used by capabilities, validation, and execution.
    fn build(&self) -> Result<AIPerfRegistry, ExtensionError>;
}

/// Factory for the stock in-tree registry set.
#[derive(Debug, Clone, Copy, Default)]
pub struct BuiltinAIPerfRegistryFactory;

impl AIPerfRegistryFactory for BuiltinAIPerfRegistryFactory {
    fn build(&self) -> Result<AIPerfRegistry, ExtensionError> {
        // Feature gates remove optional components from both the registry and
        // the derived discovery catalog. Built-in names are omitted from
        // `run.extensions`, which records add-ons only.
        let mut registry = compose_phase!("compose.empty_base", AIPerfRegistry::empty_or_base());
        registry = compose_phase!(
            "compose.loaders",
            registry.with_builtin_extensions([&BuiltinLoadersExtension as &dyn AIPerfExtension])?
        );
        registry = compose_phase!(
            "compose.samplers",
            registry
                .with_builtin_extensions([&BuiltinSamplersExtension as &dyn AIPerfExtension])?
        );
        registry = compose_phase!(
            "compose.endpoints",
            registry
                .with_builtin_extensions([&BuiltinEndpointsExtension as &dyn AIPerfExtension])?
        );
        registry = compose_phase!(
            "compose.exporters",
            registry
                .with_builtin_extensions([&BuiltinExportersExtension as &dyn AIPerfExtension])?
        );
        #[cfg(feature = "otel")]
        compose_phase!(
            "compose.otel",
            BuiltinOtelLiveServices::apply(&mut registry).map_err(declaration::extension_error)?
        );
        compose_phase!(
            "compose.actuators",
            aiperf_workloads::scheduling::extensions::BuiltinActuators::apply(
                &mut registry.actuators
            )
            .map_err(declaration::extension_error)?
        );
        compose_phase!(
            "compose.transports",
            commit_on_clone(&mut registry, |staged| {
                BuiltinTransports::apply(staged).map_err(declaration::extension_error)?;
                staged.register_option_constraints(
                    aiperf_workloads::planning::transport_option_constraints()?,
                )?;
                staged.register_category_local_rule(category_local_rule(
                    "transport.selected.v1",
                    "transport.type",
                    RegistryCategory::Transport,
                    "selected transport must resolve in the composed transport registry",
                ))?;
                Ok::<(), ExtensionError>(())
            })?
        );
        registry = compose_phase!(
            "compose.http_streaming",
            registry.with_builtin_extensions([
                &crate::runtime::registry::HttpExtension as &dyn AIPerfExtension,
                #[cfg(feature = "streaming")]
                &BuiltinStreamingExtension,
            ])?
        );
        Ok(registry)
    }
}

/// Built-in dataset-format loaders (`synthetic`, `sharegpt`, recorded traces, …).
#[derive(Debug, Clone, Copy, Default)]
pub struct BuiltinLoadersExtension;
impl AIPerfExtension for BuiltinLoadersExtension {
    fn name(&self) -> &str {
        "aiperf.builtin.loaders"
    }

    fn register(&self, registry: &mut AIPerfRegistry) -> Result<(), ExtensionError> {
        // Keep every dataset-format declaration the workloads crate owns in the
        // binary, plus the engine's native ASR decoder.
        aiperf_workloads::dataset::link();
        crate::runtime::asr_audio::link();
        registry.dataset_formats.register_builtin_formats()?;
        registry.register_option_constraints(
            aiperf_workloads::dataset::loader::dataset_format_option_constraints()?,
        )?;
        let projections = registry
            .dataset_formats()
            .names()
            .map(|name| {
                registry
                    .dataset_formats()
                    .option_capability_projection(name)
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        for projection in projections {
            registry.register_option_capability_projection(projection)?;
        }
        registry.register_category_local_rule(category_local_rule(
            "dataset_format.selected.v1",
            "dataset.format",
            RegistryCategory::DatasetFormat,
            "selected dataset format must resolve in the composed loader registry",
        ))?;
        Ok(())
    }
}

/// Built-in conversation samplers (`random`, `sequential`, `shuffle`).
#[derive(Debug, Clone, Copy, Default)]
pub struct BuiltinSamplersExtension;

impl AIPerfExtension for BuiltinSamplersExtension {
    fn name(&self) -> &str {
        "aiperf.builtin.samplers"
    }

    fn register(&self, registry: &mut AIPerfRegistry) -> Result<(), ExtensionError> {
        registry.samplers.register_builtin_strategies()?;
        registry.register_option_constraints(
            aiperf_workloads::dataset::sampler::sampler_option_constraints()?,
        )?;
        let projections = registry
            .samplers()
            .names()
            .into_iter()
            .map(|name| registry.samplers().option_capability_projection(name))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        for projection in projections {
            registry.register_option_capability_projection(projection)?;
        }
        registry.register_category_local_rule(category_local_rule(
            "sampler.selected.v1",
            "dataset.sampling",
            RegistryCategory::Sampler,
            "selected sampler must resolve in the composed sampler registry",
        ))?;
        Ok(())
    }
}

/// Built-in endpoint dialects (OpenAI/Anthropic/KServe/Riva and the raw/template
/// factories).
#[derive(Debug, Clone, Copy, Default)]
pub struct BuiltinEndpointsExtension;

impl AIPerfExtension for BuiltinEndpointsExtension {
    fn name(&self) -> &str {
        "aiperf.builtin.endpoints"
    }

    fn register(&self, registry: &mut AIPerfRegistry) -> Result<(), ExtensionError> {
        registry.extend_endpoints(EndpointRegistryBuilder::register_builtins)?;
        registry.register_option_constraints(
            aiperf_core::endpoints::EndpointDescriptor::option_constraints()?,
        )?;
        for deferral in builtin_endpoint_option_deferrals() {
            registry.register_option_deferral(deferral)?;
        }
        registry.register_category_local_rule(category_local_rule(
            "endpoint.selected.v1",
            "endpoint.type",
            RegistryCategory::Endpoint,
            "selected endpoint must resolve to one canonical composed descriptor",
        ))?;
        registry.register_category_local_rule(category_local_rule(
            "endpoint.default_profile.v1",
            "endpoint.profile",
            RegistryCategory::Endpoint,
            "resolved runs must contain a default endpoint profile",
        ))?;
        Ok(())
    }
}

/// Post-report exporter sinks in canonical emit order: the genai-perf v1
/// JSON/CSV, server-metrics, timeslice, accuracy-CSV, and console band, plus
/// Parquet, MLflow, and W&B. All of them are selected by `register_builtins`.
#[derive(Debug, Clone, Copy, Default)]
pub struct BuiltinExportersExtension;

impl AIPerfExtension for BuiltinExportersExtension {
    fn name(&self) -> &str {
        "aiperf.builtin.exporters"
    }

    fn register(&self, registry: &mut AIPerfRegistry) -> Result<(), ExtensionError> {
        registry
            .exporters
            .register_builtins()
            .map_err(|error| ExtensionError::rejected(error.to_string()))?;
        registry.register_category_local_rule(category_local_rule(
            "exporter.selected.v1",
            "export.plugin_exporters",
            RegistryCategory::Exporter,
            "selected exporters must resolve in the composed exporter registry",
        ))
    }
}

/// Built-in adaptive control-variable actuator factories (`concurrency`,
/// `prefill_concurrency`, `request_rate`, `users`).
#[derive(Debug, Clone, Copy, Default)]
pub struct BuiltinActuatorsExtension;

impl AIPerfExtension for BuiltinActuatorsExtension {
    fn name(&self) -> &str {
        "aiperf.builtin.actuators"
    }

    fn register(&self, registry: &mut AIPerfRegistry) -> Result<(), ExtensionError> {
        registry
            .actuators
            .register_builtins()
            .map_err(|error| ExtensionError::rejected(error.to_string()))
    }
}

/// Streaming dataset sources and formats whose decode
/// authority is entirely compiled in.
///
/// Adapters that must bind host-resolved authority before they can exist —
/// `hf_rows` (credentialed page transport), `synthesis` (resolved tokenizer and
/// its receipt), and `streaming_dynamo` (prepared synthesis-profile digest) —
/// are deliberately absent. A startup-only registry cannot fabricate that
/// authority, so the run's composition root constructs and registers them.
#[cfg(feature = "streaming")]
#[derive(Debug, Clone, Copy, Default)]
pub struct BuiltinStreamingExtension;

#[cfg(feature = "streaming")]
impl AIPerfExtension for BuiltinStreamingExtension {
    fn name(&self) -> &str {
        "aiperf.builtin.streaming"
    }

    fn register(&self, registry: &mut AIPerfRegistry) -> Result<(), ExtensionError> {
        BuiltinStreamingSources::apply(registry)
            .map_err(|error| ExtensionError::rejected(error.to_string()))?;
        BuiltinStreamingFormats::apply(registry)
            .map_err(|error| ExtensionError::rejected(error.to_string()))?;
        BuiltinStreamingSessionPrograms::apply(registry)
            .map_err(|error| ExtensionError::rejected(error.to_string()))?;
        BuiltinStreamingActionSinks::apply(registry)
            .map_err(|error| ExtensionError::rejected(error.to_string()))
    }
}

/// Aggregate of every runtime-name registry shared by the native CLI paths.
///
/// Directly injected seams such as clocks, observers, segment stores, and
/// materializers intentionally remain constructor arguments rather than entries
/// in this name-based catalog.
#[derive(Clone)]
pub struct AIPerfRegistry {
    dataset_formats: LoaderRegistry,
    samplers: SamplerRegistry,
    endpoints: EndpointRegistry,
    /// Name-keyed, explicitly ordered post-report exporter sinks. Populated by
    /// [`BuiltinExportersExtension`]; consumed by the report-persistence call
    /// sites (`persist_prepared_report`, the distributed controller).
    exporters: ExporterRegistry,
    /// Id-keyed adaptive control-variable actuator factories. Populated by
    /// [`BuiltinActuatorsExtension`]; the online adaptive construction path reads
    /// the same built-in set through [`ActuatorRegistry::with_builtin_actuators`].
    actuators: ActuatorRegistry,
    /// Id-keyed native OTLP live-streaming service factories. Populated by
    /// [`BuiltinOtelLiveServices`]; resolved once by run composition, which
    /// fails closed when the id is absent.
    #[cfg(feature = "otel")]
    otel_live_services: TransactionalRegistry<Arc<dyn OtelLiveServiceFactory>>,
    /// Name-keyed protocol-v2 transport factories. Selection resolves a transport
    /// by id from this one catalog; there is no separate runner registry.
    pub(crate) transports: TransactionalRegistry<Arc<dyn TransportFactory>>,
    /// Name-keyed protocol-v2 workload factories. Any registered workload runs
    /// over any registered transport; the workload owns transport-specific
    /// preparation resolved by id.
    pub(crate) workloads: TransactionalRegistry<Arc<dyn WorkloadFactory>>,
    /// Transport-id-keyed execution paths that are not the `RequestExecutor`
    /// seam. Populated by an extension from a crate above `aiperf-engine`;
    /// an absent id makes the built-in workloads fail closed.
    pub(crate) alternate_executions:
        TransactionalRegistry<Arc<dyn crate::runtime::registry::CanonicalWorkloadExecution>>,
    /// The heavy distributed-execution machinery, when the `distributed`
    /// feature is enabled and has registered. Absent in a build without it, or before an
    /// embedding runner applies its extension. Keyed by the fixed constant
    /// `DISTRIBUTED_HOOKS_KEY` — there is only ever one provider, but this reuses
    /// `TransactionalRegistry`'s duplicate-rejection instead of hand-rolling it,
    /// matching `alternate_executions`/`otel_live_services`/every other
    /// registration field on this struct.
    pub(crate) distributed_hooks:
        TransactionalRegistry<Arc<dyn crate::kernel::distributed_hooks::DistributedExecutionHooks>>,
    /// Id-keyed streaming dataset source factories. Populated only by a real
    /// built-in or external extension; a feature-off or unimplemented source is
    /// absent rather than registered as a rejecting placeholder.
    #[cfg(feature = "streaming")]
    pub(crate) stream_sources: TransactionalRegistry<Arc<dyn StreamingDatasetSourceFactory>>,
    /// Id-keyed streaming format/decoder factories.
    #[cfg(feature = "streaming")]
    pub(crate) stream_formats: TransactionalRegistry<Arc<dyn StreamingDatasetFormatFactory>>,
    /// Id-keyed streaming session-program factories.
    #[cfg(feature = "streaming")]
    pub(crate) stream_session_programs:
        TransactionalRegistry<Arc<dyn StreamingSessionProgramFactory>>,
    /// Id-keyed streaming action-sink binding factories.
    #[cfg(feature = "streaming")]
    pub(crate) stream_action_sinks: TransactionalRegistry<Arc<dyn StreamingActionSinkFactory>>,
    /// Declarative option constraints contributed through the same transactional
    /// extension composition as their owning implementations.
    option_constraint_sets: Vec<RegistryConstraintSet>,
    /// Selected-component capability facts contributed by extensions.
    option_capability_projections: Vec<RegistryCapabilityProjection>,
    /// Explicit data-dependent checks retained at their category owners.
    option_deferrals: Vec<CategoryLocalDeferral>,
    /// Pure category-local rules that cannot yet use declarative constraints.
    category_local_rules: Vec<CategoryLocalRule>,
    /// Global semantic-rule namespace shared by every metadata form.
    option_rule_ids: BTreeSet<RegistryRuleId>,
    /// Exact category/component keys already represented by capability facts.
    option_capability_subjects: BTreeSet<RegistrySubject>,
    extension_names: BTreeSet<String>,
}

impl AIPerfRegistry {
    /// Contains no entries or extension names.
    pub fn empty_or_base() -> Self {
        Self {
            dataset_formats: LoaderRegistry::new(),
            samplers: SamplerRegistry::new(),
            endpoints: EndpointRegistryBuilder::new().freeze(),
            exporters: ExporterRegistry::new(),
            actuators: ActuatorRegistry::new(),
            #[cfg(feature = "otel")]
            otel_live_services: TransactionalRegistry::new(),
            transports: TransactionalRegistry::new(),
            workloads: TransactionalRegistry::new(),
            alternate_executions: TransactionalRegistry::new(),
            distributed_hooks: TransactionalRegistry::new(),
            #[cfg(feature = "streaming")]
            stream_sources: TransactionalRegistry::new(),
            #[cfg(feature = "streaming")]
            stream_formats: TransactionalRegistry::new(),
            #[cfg(feature = "streaming")]
            stream_session_programs: TransactionalRegistry::new(),
            #[cfg(feature = "streaming")]
            stream_action_sinks: TransactionalRegistry::new(),
            option_constraint_sets: Vec::new(),
            option_capability_projections: Vec::new(),
            option_deferrals: Vec::new(),
            category_local_rules: Vec::new(),
            option_rule_ids: BTreeSet::new(),
            option_capability_subjects: BTreeSet::new(),
            extension_names: BTreeSet::new(),
        }
    }

    /// Contains the stock loaders/samplers/endpoints/exporters/actuators
    /// universe with empty transport/workload sub-registries; it is the base a
    /// custom distribution
    /// layers additional [`AIPerfExtension`] values on top of. The built-in
    /// components are applied through [`Self::with_builtin_extensions`] without
    /// recording extension names.
    pub fn builtin() -> Result<Self, ExtensionError> {
        let mut registry = Self::empty_or_base().with_builtin_extensions([
            &BuiltinLoadersExtension as &dyn AIPerfExtension,
            &BuiltinSamplersExtension,
            &BuiltinEndpointsExtension,
            &BuiltinExportersExtension,
            #[cfg(feature = "streaming")]
            &BuiltinStreamingExtension,
        ])?;
        #[cfg(feature = "otel")]
        BuiltinOtelLiveServices::apply(&mut registry).map_err(declaration::extension_error)?;
        aiperf_workloads::scheduling::extensions::BuiltinActuators::apply(&mut registry.actuators)
            .map_err(declaration::extension_error)?;
        Ok(registry)
    }

    /// The startup-only maps are staged on a clone so a later duplicate cannot
    /// leave earlier entries from the same extension visible.
    pub fn register_extension(
        &mut self,
        extension: &dyn AIPerfExtension,
    ) -> Result<(), ExtensionError> {
        self.register_extension_inner(extension, true)
    }

    /// Built-in components are baked into the stock distribution rather than
    /// layered on top of it, so the native report's `run.extensions` array (fed
    /// by [`Self::extension_names`]) stays empty for the built-in build. The
    /// staging and duplicate-component rejection are otherwise identical to
    /// [`Self::register_extension`].
    fn register_builtin_extension(
        &mut self,
        extension: &dyn AIPerfExtension,
    ) -> Result<(), ExtensionError> {
        self.register_extension_inner(extension, false)
    }

    fn register_extension_inner(
        &mut self,
        extension: &dyn AIPerfExtension,
        record_name: bool,
    ) -> Result<(), ExtensionError> {
        let name = validate_extension_name(extension.name())?;
        if self.extension_names.contains(&name) {
            return Err(ExtensionError::DuplicateExtension(name));
        }

        commit_on_clone(self, |staged| {
            extension
                .register(staged)
                .map_err(|source| ExtensionError::ExtensionRegistration {
                    name: name.clone(),
                    source: Box::new(source),
                })?;
            if record_name {
                staged.extension_names.insert(name.clone());
            }
            Ok(())
        })
    }

    /// Each extension commits transactionally before the next is applied.
    pub fn with_extensions<'a>(
        mut self,
        extensions: impl IntoIterator<Item = &'a dyn AIPerfExtension>,
    ) -> Result<Self, ExtensionError> {
        for extension in extensions {
            self.register_extension(extension)?;
        }
        Ok(self)
    }

    /// Applied names are not recorded in
    /// [`Self::extension_names`]; use this for the stock in-tree component set
    /// so the native report's `run.extensions` array stays reserved for
    /// third-party add-ons.
    pub fn with_builtin_extensions<'a>(
        mut self,
        extensions: impl IntoIterator<Item = &'a dyn AIPerfExtension>,
    ) -> Result<Self, ExtensionError> {
        for extension in extensions {
            self.register_builtin_extension(extension)?;
        }
        Ok(self)
    }

    /// Registered dataset formats used for explicit lookup and auto-detection.
    pub fn dataset_formats(&self) -> &LoaderRegistry {
        &self.dataset_formats
    }

    /// Mutable dataset-format registry for extension setup.
    pub fn dataset_formats_mut(&mut self) -> &mut LoaderRegistry {
        &mut self.dataset_formats
    }

    /// Registered conversation sampler factories.
    pub fn samplers(&self) -> &SamplerRegistry {
        &self.samplers
    }

    /// Mutable sampler registry for extension setup.
    pub fn samplers_mut(&mut self) -> &mut SamplerRegistry {
        &mut self.samplers
    }

    /// Registered endpoint dialect adapters.
    pub fn endpoints(&self) -> &EndpointRegistry {
        &self.endpoints
    }

    /// Registered post-report exporter sinks in canonical emit order.
    pub fn exporters(&self) -> &ExporterRegistry {
        &self.exporters
    }

    /// Mutable exporter registry for extension setup.
    pub fn exporters_mut(&mut self) -> &mut ExporterRegistry {
        &mut self.exporters
    }

    /// Registered adaptive control-variable actuator factories.
    pub fn actuators(&self) -> &ActuatorRegistry {
        &self.actuators
    }

    /// Mutable actuator registry for explicit startup-time package composition.
    pub fn actuators_mut(&mut self) -> &mut ActuatorRegistry {
        &mut self.actuators
    }

    /// Registers the native OTLP live-streaming service factory under its own
    /// declared identifier.
    #[cfg(feature = "otel")]
    pub fn register_otel_live_service_factory(
        &mut self,
        factory: Arc<dyn OtelLiveServiceFactory>,
    ) -> Result<(), ExtensionError> {
        let id = factory.id().to_owned();
        self.otel_live_services
            .insert(&id, factory)
            .map_err(|error| ExtensionError::rejected(error.to_string()))
    }

    #[cfg(feature = "otel")]
    fn register_declared_otel_live_service(
        &mut self,
        declared_id: &str,
        factory: Arc<dyn OtelLiveServiceFactory>,
    ) -> anyhow::Result<()> {
        let declared = RegistryId::new(declared_id).map_err(|error| {
            anyhow::anyhow!("invalid OTLP live-service declaration ID {declared_id:?}: {error}")
        })?;
        let actual_id = factory.id();
        let actual = RegistryId::new(actual_id).map_err(|error| {
            anyhow::anyhow!("invalid OTLP live-service factory ID {actual_id:?}: {error}")
        })?;
        if declared != actual {
            return Err(anyhow::anyhow!(
                "declared OTLP live-service ID {declared_id:?} does not match constructed ID {actual_id:?}"
            ));
        }
        self.register_otel_live_service_factory(factory)
            .map_err(|error| anyhow::anyhow!(error.to_string()))
    }

    /// Resolves a native OTLP live-streaming service factory by its frozen id.
    #[cfg(feature = "otel")]
    pub fn otel_live_service(&self, id: &str) -> Option<&Arc<dyn OtelLiveServiceFactory>> {
        self.otel_live_services.get(id)
    }

    /// Registered native OTLP live-streaming capability ids.
    #[cfg(feature = "otel")]
    pub fn otel_live_service_ids(&self) -> impl Iterator<Item = &str> {
        self.otel_live_services.keys().map(RegistryId::as_str)
    }

    /// The catalog changes only after the descriptor and aliases pass collision
    /// validation.
    pub fn register_endpoint_factory<F>(&mut self, factory: F) -> Result<(), ExtensionError>
    where
        F: EndpointFactory + 'static,
    {
        self.extend_endpoints(|builder| builder.register_factory(factory))
    }

    /// Mutates a fresh builder cloned from the current frozen
    /// catalog and installs the atomically re-frozen result only after every
    /// descriptor and alias passes collision validation. This is the batched
    /// form of [`Self::register_endpoint_factory`], avoiding one freeze per
    /// factory when a built-in extension contributes the whole dialect set.
    pub fn extend_endpoints(
        &mut self,
        register: impl FnOnce(&mut EndpointRegistryBuilder) -> Result<(), EndpointRegistryError>,
    ) -> Result<(), ExtensionError> {
        let existing_ids = self
            .endpoints
            .descriptors()
            .map(|descriptor| descriptor.id)
            .collect::<BTreeSet<_>>();
        commit_on_clone(self, move |staged| {
            let mut builder = staged.endpoints.to_builder();
            register(&mut builder)?;
            let endpoints = builder.freeze();
            let projections = endpoints
                .descriptors()
                .filter(|descriptor| !existing_ids.contains(descriptor.id))
                .map(|descriptor| descriptor.option_capability_projection())
                .collect::<Vec<_>>();
            staged.endpoints = endpoints;
            for projection in projections {
                staged.register_option_capability_projection(projection)?;
            }
            Ok(())
        })
    }

    /// Clone the authoritative catalog behind the protocol-v1 dataset lookup
    /// trait. The adapter holds no names or implementations of its own.
    #[expect(
        clippy::expect_used,
        reason = "invariant: `chat` is a valid built-in endpoint identifier"
    )]
    pub fn endpoint_resolver(&self) -> Arc<dyn DatasetEndpointResolver> {
        Arc::new(LegacyDatasetEndpointResolver {
            endpoints: self.endpoints.clone(),
            default: EndpointId::new("chat").expect("built-in default ID is valid"),
        })
    }

    /// Names of the successfully applied extensions that record a name, sorted.
    /// Built-in extensions are applied without recording one (see
    /// [`Self::with_builtin_extensions`]), so a stock build yields nothing here.
    pub fn extension_names(&self) -> impl ExactSizeIterator<Item = &str> {
        self.extension_names.iter().map(String::as_str)
    }

    /// Register one category-owned declarative constraint set.
    ///
    /// Rule IDs share one global namespace with deferrals and category-local
    /// rules. The set is installed only after every ID is known to be unique.
    pub fn register_option_constraints(
        &mut self,
        constraints: RegistryConstraintSet,
    ) -> Result<(), ExtensionError> {
        for constraint in constraints.constraints() {
            validate_supported_constraint(constraint)?;
        }
        self.ensure_option_rule_ids_available(
            constraints
                .constraints()
                .iter()
                .map(|constraint| constraint.rule_id()),
        )?;
        self.option_rule_ids.extend(
            constraints
                .constraints()
                .iter()
                .map(|constraint| constraint.rule_id().clone()),
        );
        self.option_constraint_sets.push(constraints);
        self.option_constraint_sets.sort();
        Ok(())
    }

    /// Return declarative constraint sets in deterministic order.
    pub fn option_constraint_sets(&self) -> &[RegistryConstraintSet] {
        &self.option_constraint_sets
    }

    /// Register one selected-component capability projection.
    pub fn register_option_capability_projection(
        &mut self,
        projection: RegistryCapabilityProjection,
    ) -> Result<(), ExtensionError> {
        let subject = projection.subject().clone();
        if !self.option_capability_subjects.insert(subject.clone()) {
            return Err(RegistryProjectionError::DuplicateCapabilitySubject {
                category: subject.category(),
                component_id: subject.component_id().clone(),
            }
            .into());
        }
        self.option_capability_projections.push(projection);
        self.option_capability_projections.sort();
        Ok(())
    }

    /// Return selected-component capability projections in deterministic order.
    pub fn option_capability_projections(&self) -> &[RegistryCapabilityProjection] {
        &self.option_capability_projections
    }

    /// Register one explicit data-dependent option-validation deferral.
    pub fn register_option_deferral(
        &mut self,
        deferral: CategoryLocalDeferral,
    ) -> Result<(), ExtensionError> {
        self.ensure_option_rule_ids_available(std::iter::once(deferral.rule_id()))?;
        self.option_rule_ids.insert(deferral.rule_id().clone());
        self.option_deferrals.push(deferral);
        self.option_deferrals.sort();
        Ok(())
    }

    /// Return explicit data-dependent deferrals in deterministic order.
    pub fn option_deferrals(&self) -> &[CategoryLocalDeferral] {
        &self.option_deferrals
    }

    /// Register one pure category-local rule that is not declarative metadata.
    pub fn register_category_local_rule(
        &mut self,
        rule: CategoryLocalRule,
    ) -> Result<(), ExtensionError> {
        self.ensure_option_rule_ids_available(std::iter::once(rule.rule_id()))?;
        self.option_rule_ids.insert(rule.rule_id().clone());
        self.category_local_rules.push(rule);
        self.category_local_rules.sort();
        Ok(())
    }

    /// Return category-local pure rules in deterministic order.
    pub fn category_local_rules(&self) -> &[CategoryLocalRule] {
        &self.category_local_rules
    }

    fn ensure_option_rule_ids_available<'a>(
        &self,
        rule_ids: impl IntoIterator<Item = &'a RegistryRuleId>,
    ) -> Result<(), ExtensionError> {
        let mut staged = BTreeSet::new();
        for rule_id in rule_ids {
            if self.option_rule_ids.contains(rule_id) || !staged.insert(rule_id) {
                return Err(RegistryProjectionError::DuplicateRuleId(rule_id.clone()).into());
            }
        }
        Ok(())
    }

    /// Derive deterministic option applicability from this exact composition.
    pub fn option_inventory(
        &self,
    ) -> anyhow::Result<aiperf_workloads::planning::RegistryOptionInventory> {
        aiperf_workloads::planning::RegistryOptionInventory::from_registry(self)
    }

    /// Construct the pure validator bound to this exact frozen composition.
    pub fn option_validator(
        &self,
    ) -> anyhow::Result<aiperf_workloads::planning::RegistryOptionValidator<'_, AIPerfRegistry>>
    {
        crate::runtime::registry_validation::RegistryOptionValidator::new(self)
    }
}

impl aiperf_core::registry::registry_option::RegistryOptionValidation for AIPerfRegistry {
    /// Validate a resolved run solely from typed data and frozen registry facts.
    #[expect(
        clippy::expect_used,
        reason = "invariant: the composition diagnostic identifiers are canonical literals"
    )]
    fn validate_registry_options(
        &self,
        run: &aiperf_core::config::model::BenchmarkRun,
    ) -> std::result::Result<(), aiperf_core::registry::registry_option::RegistryDiagnostic> {
        self.option_validator()
            .map_err(|error| {
                aiperf_core::registry::registry_option::RegistryDiagnostic::new(
                    aiperf_core::registry::registry_option::CanonicalOptionId::new(
                        "registry.composition",
                    )
                    .expect("constant is canonical"),
                    aiperf_core::registry::registry_option::RegistrySubject::new(
                        aiperf_core::registry::registry_option::RegistryCategory::Endpoint,
                        aiperf_core::registry::registry_option::RegistryComponentId::new(
                            "registry",
                        )
                        .expect("constant is valid"),
                    ),
                    aiperf_core::registry::registry_option::RegistryRuleId::new(
                        "registry.composition.v1",
                    )
                    .expect("constant is canonical"),
                    error.to_string(),
                )
            })?
            .validate(run)
    }
}

#[cfg(feature = "streaming")]
impl StreamingRegistrySink for AIPerfRegistry {
    fn register_stream_source(
        &mut self,
        factory: Arc<dyn StreamingDatasetSourceFactory>,
    ) -> anyhow::Result<()> {
        AIPerfRegistry::register_stream_source(self, factory)
    }

    fn register_stream_format(
        &mut self,
        factory: Arc<dyn StreamingDatasetFormatFactory>,
    ) -> anyhow::Result<()> {
        AIPerfRegistry::register_stream_format(self, factory)
    }

    fn register_stream_session_program(
        &mut self,
        factory: Arc<dyn StreamingSessionProgramFactory>,
    ) -> anyhow::Result<()> {
        AIPerfRegistry::register_stream_session_program(self, factory)
    }

    fn register_stream_action_sink(
        &mut self,
        factory: Arc<dyn StreamingActionSinkFactory>,
    ) -> anyhow::Result<()> {
        AIPerfRegistry::register_stream_action_sink(self, factory)
    }
}

#[cfg(feature = "otel")]
impl OtelLiveServiceRegistrySink for AIPerfRegistry {
    fn register_declared_otel_live_service(
        &mut self,
        declared_id: &str,
        factory: Arc<dyn OtelLiveServiceFactory>,
    ) -> anyhow::Result<()> {
        AIPerfRegistry::register_declared_otel_live_service(self, declared_id, factory)
    }
}

#[derive(Clone, Debug)]
struct LegacyDatasetEndpointResolver {
    endpoints: EndpointRegistry,
    default: EndpointId,
}

impl DatasetEndpointResolver for LegacyDatasetEndpointResolver {
    fn resolve(&self, name: Option<&str>) -> aiperf_workloads::dataset::Result<Arc<dyn Endpoint>> {
        let id = match name {
            Some(name) => EndpointId::new(name),
            None => Ok(self.default.clone()),
        }
        .map_err(|error| DatasetError::Validation(error.to_string()))?;
        self.endpoints
            .legacy_endpoint(&id)
            .map_err(|error| DatasetError::Validation(error.to_string()))
    }

    fn resolve_type(
        &self,
        endpoint_type: aiperf_core::endpoints::EndpointType,
    ) -> aiperf_workloads::dataset::Result<Arc<dyn Endpoint>> {
        self.endpoints
            .legacy_endpoint_for_type(endpoint_type)
            .map_err(|error| DatasetError::Validation(error.to_string()))
    }
}

// Preserve the declared name verbatim for duplicate detection and diagnostics:
// case/separator normalization would false-collide distinct names (e.g.
// `foo_bar` vs `foo-bar`, `Foo` vs `foo`) and report a name the extension never
// declared. Only reject a name that is empty (or whitespace-only).
fn validate_extension_name(name: &str) -> Result<String, ExtensionError> {
    if name.trim().is_empty() {
        Err(ExtensionError::EmptyExtensionName)
    } else {
        Ok(name.to_string())
    }
}

#[cfg(test)]
mod builtin_registry_tests {
    #[cfg(feature = "otel")]
    use super::{AIPerfRegistryFactory, BuiltinAIPerfRegistryFactory};
    use aiperf_core::registry::registry_option::Capability;
    use aiperf_core::registry::registry_option::CapabilityRequirement;
    use aiperf_core::registry::registry_option::CategoryLocalDeferral;
    use aiperf_core::registry::registry_option::CategoryLocalRule;
    use aiperf_core::registry::registry_option::ConstraintPredicate;
    use aiperf_core::registry::registry_option::ConstraintRelation;
    use aiperf_core::registry::registry_option::ConstraintSubject;
    use aiperf_core::registry::registry_option::OptionConstraint;
    use aiperf_core::registry::registry_option::RegistryCapabilityProjection;
    use aiperf_core::registry::registry_option::RegistryCategory;
    use aiperf_core::registry::registry_option::RegistryComponentId;
    use aiperf_core::registry::registry_option::RegistryConstraintSet;
    use aiperf_core::registry::registry_option::RegistryRuleId;
    use aiperf_core::registry::registry_option::RegistrySubject;

    use {
        crate::runtime::extensions::AIPerfExtension, crate::runtime::extensions::AIPerfRegistry,
        crate::runtime::extensions::ExtensionError, aiperf_workloads::planning::canonical_option,
    };

    struct UnappliedDatasetFormatBundle;

    aiperf_workloads::register_dataset_format!(
        aiperf_workloads::dataset::loaders::DatasetFormatRegistrationDeclaration {
            bundle_type_id: || std::any::TypeId::of::<UnappliedDatasetFormatBundle>(),
            origin: aiperf_workloads::dataset::DeclarationOrigin {
                module: module_path!(),
                implementation: "UnappliedDatasetFormatBundle",
            },
            id: "unapplied_dataset_format",
            registration_order: 33,
            register: |registry| {
                registry.register_declared(
                    "unapplied_dataset_format",
                    aiperf_workloads::dataset::loaders::DatasetFormatRegistration {
                        name: "unapplied_dataset_format".to_owned(),
                        loader: std::sync::Arc::new(
                            aiperf_workloads::dataset::loaders::SyntheticDatasetLoader,
                        ),
                        composer: std::sync::Arc::new(
                            aiperf_workloads::dataset::loaders::SyntheticComposer,
                        ),
                    },
                )
            },
        }
    );

    #[test]
    fn stock_dataset_formats_apply_only_selected_bundles_in_global_order() {
        const SELECTED_ORDER: &[&str] = &[
            "synthetic",
            "exgentic_v2",
            "exgentic",
            "accuracy",
            "hf_asr",
            "sharegpt",
            "baseten_trace",
            "random_pool",
            "mooncake_hf",
        ];

        // The exclusion below is only meaningful if the declaration is actually
        // linked into this binary, so prove it reached the distributed slice.
        assert!(
            aiperf_workloads::dataset::loaders::DATASET_FORMAT_REGISTRATIONS
                .iter()
                .any(|declaration| declaration.id == "unapplied_dataset_format"),
            "the test declaration must be linked into the distributed slice"
        );

        let stock = AIPerfRegistry::builtin().expect("compose the stock registry");
        let names = stock.dataset_formats().names().collect::<Vec<_>>();
        let selected_order = names
            .iter()
            .copied()
            .filter(|name| SELECTED_ORDER.contains(name))
            .collect::<Vec<_>>();
        assert_eq!(selected_order, SELECTED_ORDER);
        assert!(
            !names.contains(&"unapplied_dataset_format"),
            "a linked declaration must stay unavailable until its bundle is applied"
        );
    }

    struct DuplicateRuleMetadataExtension;

    impl AIPerfExtension for DuplicateRuleMetadataExtension {
        fn name(&self) -> &str {
            "test.duplicate-rule-metadata"
        }

        fn register(&self, registry: &mut AIPerfRegistry) -> Result<(), ExtensionError> {
            let rule_id = RegistryRuleId::new("endpoint.test_duplicate.v1").unwrap();
            registry.register_category_local_rule(
                CategoryLocalRule::new(
                    rule_id.clone(),
                    canonical_option("endpoint.extra"),
                    RegistryCategory::Endpoint,
                    "test local rule",
                )
                .unwrap(),
            )?;
            registry.register_option_deferral(
                CategoryLocalDeferral::new(
                    rule_id,
                    canonical_option("endpoint.extra"),
                    RegistryCategory::Endpoint,
                    "test deferred rule",
                    "test-deferral",
                )
                .unwrap(),
            )
        }
    }

    struct DuplicateProjectionExtension;

    impl AIPerfExtension for DuplicateProjectionExtension {
        fn name(&self) -> &str {
            "test.duplicate-projection"
        }

        fn register(&self, registry: &mut AIPerfRegistry) -> Result<(), ExtensionError> {
            let projection = || {
                RegistryCapabilityProjection::new(
                    RegistrySubject::new(
                        RegistryCategory::Endpoint,
                        RegistryComponentId::new("test_endpoint").unwrap(),
                    ),
                    [Capability::Streaming],
                )
            };
            registry.register_option_capability_projection(projection())?;
            registry.register_option_capability_projection(projection())
        }
    }

    struct UnsupportedConstraintExtension;

    impl AIPerfExtension for UnsupportedConstraintExtension {
        fn name(&self) -> &str {
            "test.unsupported-constraint"
        }

        fn register(&self, registry: &mut AIPerfRegistry) -> Result<(), ExtensionError> {
            registry.register_option_constraints(RegistryConstraintSet::new(
                RegistryCategory::Endpoint,
                vec![OptionConstraint::new(
                    canonical_option("dataset.raw_token_ids"),
                    ConstraintSubject::Selected(RegistryCategory::Endpoint),
                    CapabilityRequirement::RawTokenIds,
                    RegistryRuleId::new("endpoint.raw_token_ids.unsupported_test.v1").unwrap(),
                    ConstraintPredicate::CapabilityPresent,
                    ConstraintRelation::Requires,
                )],
            )?)
        }
    }

    /// Declares an endpoint-owned streaming requirement. Unsupported
    /// streaming is an endpoint-owned warn-and-disable fallback, so an endpoint
    /// constraint that refuses `endpoint.streaming` has no evaluator and must
    /// not register; transport streaming capability stays a transport rule.
    struct EndpointStreamingConstraintExtension;

    impl AIPerfExtension for EndpointStreamingConstraintExtension {
        fn name(&self) -> &str {
            "test.retired-endpoint-streaming-constraint"
        }

        fn register(&self, registry: &mut AIPerfRegistry) -> Result<(), ExtensionError> {
            registry.register_option_constraints(RegistryConstraintSet::new(
                RegistryCategory::Endpoint,
                vec![OptionConstraint::new(
                    canonical_option("endpoint.streaming"),
                    ConstraintSubject::Selected(RegistryCategory::Endpoint),
                    CapabilityRequirement::Streaming,
                    RegistryRuleId::new("endpoint.streaming.v1").unwrap(),
                    ConstraintPredicate::OptionEnabled,
                    ConstraintRelation::Requires,
                )],
            )?)
        }
    }

    /// Every crate that declares a dataset-format bundle must be a direct
    /// dependency of this crate, and the anchor that retains its declarations
    /// must be called from the link point that owns it.
    ///
    /// `aiperf-workloads` owns every stock bundle module and declares them
    /// through [`DATASET_FORMAT_LINK_POINT`]'s `dataset_format_bundles!` catalog,
    /// which emits each module declaration, calls its anchor and publishes the
    /// declared module list; `BuiltinLoadersExtension::register` calls the
    /// catalog's `link()`. A module the catalog omits can be absent from the
    /// composed registry, and `dataset_format.selected.v1` then refuses a run
    /// that selects it.
    ///
    /// Composing `AIPerfRegistry::builtin()` here cannot detect that omission:
    /// this crate's test build enables `aiperf-workloads/test-util`, whose
    /// own link calls pull every format bundle into the test binary, so the
    /// composed registry looks complete even when the production build is not.
    /// Assert the source invariant instead: every bundle crate is a direct
    /// dependency, every stock bundle module is in the catalog, and the
    /// composition root calls the link point.
    #[test]
    fn every_dataset_format_crate_is_a_direct_runtime_dependency() {
        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let workspace_dir = manifest_dir
            .ancestors()
            .find(|dir| {
                std::fs::read_to_string(dir.join("Cargo.toml"))
                    .is_ok_and(|text| manifest_sections(&text).contains_key("workspace"))
            })
            .expect("workspace manifest above the runtime manifest");
        let runtime_manifest = std::fs::read_to_string(manifest_dir.join("Cargo.toml"))
            .expect("read the runtime manifest");
        let dependencies = dependency_crate_names(&runtime_manifest);
        let extensions_source =
            std::fs::read_to_string(manifest_dir.join("src/runtime/extensions.rs"))
                .expect("read the runtime extensions source");

        let mut format_crates = Vec::new();
        collect_dataset_format_crates(&workspace_dir.join("crates"), &mut format_crates);
        // The guard's own helper contains both discovery markers; runtime is the
        // composition root, not a dataset-format owner.
        format_crates.retain(|(crate_name, _)| crate_name != RUNTIME_PACKAGE);
        format_crates.sort();
        assert!(
            !format_crates.is_empty(),
            "no dataset format crates discovered under {}",
            workspace_dir.join("crates").display()
        );
        // The test module spells the same call, so blank comments and literals
        // before scanning: a guard that matches its own needle would pass on a
        // composition root that never calls the link point. Masking also keeps
        // the scan from depending on where the test module starts.
        let production_source = mask_comments_and_literals(&extensions_source);
        let violations = format_link_violations(
            &format_crates,
            &dependencies,
            &production_source,
            aiperf_workloads::dataset::DATASET_FORMAT_BUNDLE_MODULES,
        );
        assert!(violations.is_empty(), "{}", violations.join("\n"));
        assert!(
            register_body(&production_source).contains(DATASET_FORMAT_LINK_CALL),
            "the runtime composition root's `register` does not call \
             `{DATASET_FORMAT_LINK_CALL}`, so no dataset-format declaration \
             reaches the production binary"
        );
    }

    /// The package this test module belongs to.
    const RUNTIME_PACKAGE: &str = env!("CARGO_PKG_NAME");

    /// The crate-owned source that calls every stock dataset-format anchor.
    const DATASET_FORMAT_LINK_POINT: &str = "crates/workloads/src/dataset.rs";

    /// The package that owns [`DATASET_FORMAT_LINK_POINT`].
    const DATASET_FORMAT_OWNER: &str = "aiperf-workloads";

    /// The module path [`DATASET_FORMAT_LINK_POINT`] declares, so the anchors it
    /// retains are spelled relative to it.
    const DATASET_FORMAT_LINK_MODULE: &str = "aiperf_workloads::dataset";

    /// The composition root's call into the crate-owned link point.
    const DATASET_FORMAT_LINK_CALL: &str = "aiperf_workloads::dataset::link();";

    /// Every way a discovered `(package, anchor call)` is not linked into the
    /// production registry: a foreign package must be a direct dependency and
    /// its anchor must be called from the link point that owns it.
    ///
    /// The anchor is written `<crate>::<module…>::link();`. `aiperf-workloads`
    /// retains its bundles through [`DATASET_FORMAT_LINK_POINT`], whose
    /// `dataset_format_bundles!` catalog declares each bundle module and calls
    /// its anchor; `declared_modules` is that catalog's own list, so a module the
    /// catalog omits fails here and a deeper anchor cannot borrow a catalogued
    /// parent's entry. The runtime's own anchors are called as `crate::…`, and
    /// any other package's anchor is called by the composition root in
    /// `extensions_source` under its full path. A package never depends on
    /// itself, so a bundle declared in one of this crate's own modules is exempt
    /// from the dependency requirement only.
    fn format_link_violations(
        format_crates: &[(String, String)],
        dependencies: &[String],
        extensions_source: &str,
        declared_modules: &[&str],
    ) -> Vec<String> {
        let mut violations = Vec::new();
        for (crate_name, anchor) in format_crates {
            if crate_name != RUNTIME_PACKAGE && !dependencies.contains(crate_name) {
                violations.push(format!(
                    "dataset format crate `{crate_name}` declares dataset formats \
                     but is not a direct aiperf-runtime dependency"
                ));
            }
            if crate_name == DATASET_FORMAT_OWNER {
                let prefix = format!("{DATASET_FORMAT_LINK_MODULE}::");
                let Some(relative) = anchor.strip_prefix(&prefix) else {
                    violations.push(format!(
                        "dataset format crate `{crate_name}` declares dataset formats \
                         but `{anchor}` is not under `{DATASET_FORMAT_LINK_MODULE}`, so \
                         {DATASET_FORMAT_LINK_POINT} cannot name it"
                    ));
                    continue;
                };
                let Some(module) = relative.strip_suffix("::link();") else {
                    violations.push(format!(
                        "dataset format crate `{crate_name}` declares dataset formats \
                         but `{anchor}` is not a `link()` anchor the catalog can call"
                    ));
                    continue;
                };
                if !declared_modules.contains(&module) {
                    violations.push(format!(
                        "dataset format crate `{crate_name}` declares dataset formats \
                         but `{module}` is not declared in the link point's \
                         dataset_format_bundles! catalog, so its formats are not \
                         linked into the production runner registry"
                    ));
                }
                continue;
            }
            let call = link_call(crate_name, anchor);
            if !extensions_source.contains(&call) {
                violations.push(format!(
                    "dataset format crate `{crate_name}` declares dataset formats \
                     but `{call}` is not called from its link point, so its \
                     formats are not linked into the production runner registry"
                ));
            }
        }
        violations
    }

    /// The `link()` call a composition root makes for `anchor`: this crate's own
    /// anchors are spelled `crate::…`, and every other package keeps its full
    /// path, so a same-named module elsewhere cannot satisfy the census.
    fn link_call(crate_name: &str, anchor: &str) -> String {
        if crate_name == RUNTIME_PACKAGE {
            let own = format!("{}::", RUNTIME_PACKAGE.replace('-', "_"));
            if let Some(rest) = anchor.strip_prefix(&own) {
                return format!("crate::{rest}");
            }
        }
        anchor.to_owned()
    }

    /// The `register` body of `BuiltinLoadersExtension`, the production
    /// composition root, with comments and literals blanked so a commented-out
    /// or dead call cannot satisfy the check and a test-only item above the impl
    /// cannot move the scan. The trait's declaration and other extensions'
    /// `register` bodies are not the composition root. An absent impl yields an
    /// empty body, which fails the check.
    fn register_body(source: &str) -> String {
        let masked = mask_comments_and_literals(source);
        let Some(impl_start) = masked.find("impl AIPerfExtension for BuiltinLoadersExtension")
        else {
            return String::new();
        };
        let Some(start) = masked[impl_start..]
            .find("fn register(")
            .map(|offset| impl_start + offset)
        else {
            return String::new();
        };
        let Some(open) = masked[start..].find('{').map(|offset| start + offset) else {
            return String::new();
        };
        let mut depth = 0usize;
        for (offset, character) in masked[open..].char_indices() {
            match character {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        return masked[open..=open + offset].to_owned();
                    }
                }
                _ => {}
            }
        }
        String::new()
    }

    /// Blank out Rust comments and string literals so a source scan sees only
    /// executable text. Block comments nest; raw strings close on a quote with
    /// the same number of hashes.
    fn mask_comments_and_literals(source: &str) -> String {
        let bytes = source.as_bytes();
        let mut out = String::with_capacity(source.len());
        let mut index = 0;
        while index < bytes.len() {
            match bytes[index] {
                b'/' if bytes.get(index + 1) == Some(&b'/') => {
                    while index < bytes.len() && bytes[index] != b'\n' {
                        out.push(' ');
                        index += 1;
                    }
                }
                b'/' if bytes.get(index + 1) == Some(&b'*') => {
                    let mut depth = 0usize;
                    while index < bytes.len() {
                        if bytes[index] == b'/' && bytes.get(index + 1) == Some(&b'*') {
                            depth += 1;
                            out.push_str("  ");
                            index += 2;
                        } else if bytes[index] == b'*' && bytes.get(index + 1) == Some(&b'/') {
                            depth -= 1;
                            out.push_str("  ");
                            index += 2;
                            if depth == 0 {
                                break;
                            }
                        } else {
                            out.push(' ');
                            index += 1;
                        }
                    }
                }
                b'\'' => {
                    // A character or byte-character literal closes within a few
                    // bytes; a lifetime has no closing quote, so it is copied and
                    // the scan continues. Masking a literal keeps a quote or brace
                    // character inside it from changing the scan state.
                    let literal_end = char_literal_end(bytes, index);
                    match literal_end {
                        Some(end) => {
                            while index < end {
                                out.push(' ');
                                index += 1;
                            }
                        }
                        None => {
                            out.push('\'');
                            index += 1;
                        }
                    }
                }
                b'"' => {
                    out.push(' ');
                    index += 1;
                    while index < bytes.len() {
                        let current = bytes[index];
                        out.push(' ');
                        index += 1;
                        if current == b'\\' {
                            if index < bytes.len() {
                                out.push(' ');
                                index += 1;
                            }
                        } else if current == b'"' {
                            break;
                        }
                    }
                }
                b'r' if matches!(bytes.get(index + 1), Some(&b'"') | Some(&b'#')) => {
                    let mut hashes = 0;
                    let mut cursor = index + 1;
                    while bytes.get(cursor) == Some(&b'#') {
                        hashes += 1;
                        cursor += 1;
                    }
                    if bytes.get(cursor) != Some(&b'"') {
                        out.push('r');
                        index += 1;
                        continue;
                    }
                    let mut close = cursor + 1;
                    while close < bytes.len() {
                        if bytes[close] == b'"' {
                            let mut trailing = 0;
                            while trailing < hashes
                                && bytes.get(close + 1 + trailing) == Some(&b'#')
                            {
                                trailing += 1;
                            }
                            if trailing == hashes {
                                close += 1 + hashes;
                                break;
                            }
                        }
                        close += 1;
                    }
                    while index < close {
                        out.push(' ');
                        index += 1;
                    }
                }
                _ => {
                    let character = source[index..].chars().next().expect("in-bounds char");
                    out.push(character);
                    index += character.len_utf8();
                }
            }
        }
        out
    }

    /// The index just past a character literal that opens at `start`, or `None`
    /// when the quote starts a lifetime. An escaped literal skips its backslash
    /// and does not close on the escaped quote.
    fn char_literal_end(bytes: &[u8], start: usize) -> Option<usize> {
        let mut cursor = start + 1;
        if bytes.get(cursor) == Some(&b'\\') {
            // Consume one complete escape sequence, then require the closing
            // quote. `'\\'` closes after its escaped backslash, unlike a scan
            // that only checks the byte before a quote.
            cursor += 1;
            match bytes.get(cursor) {
                Some(&b'u') if bytes.get(cursor + 1) == Some(&b'{') => {
                    cursor += 2;
                    while cursor < bytes.len() && bytes[cursor] != b'}' {
                        cursor += 1;
                    }
                    cursor += 1;
                }
                Some(&b'x') => cursor += 3,
                Some(_) => cursor += 1,
                None => return None,
            }
            return (bytes.get(cursor) == Some(&b'\'')).then_some(cursor + 1);
        }
        if bytes.get(cursor) == Some(&b'\'') {
            return None;
        }
        let width = match bytes.get(cursor).copied()? {
            0xc0..=0xdf => 2,
            0xe0..=0xef => 3,
            0x80..=0xbf => 1,
            0xf0..=0xff => 4,
            _ => 1,
        };
        cursor += width;
        (bytes.get(cursor) == Some(&b'\'')).then_some(cursor + 1)
    }

    /// The composition-root check reads only `BuiltinLoadersExtension`'s
    /// `register` body and ignores comments, string literals, the trait
    /// declaration and calls outside that impl.
    #[test]
    fn the_composition_root_check_reads_only_the_register_body() {
        let call = DATASET_FORMAT_LINK_CALL;
        let root =
            |body: &str| format!("impl AIPerfExtension for BuiltinLoadersExtension {{ {body} }}");
        assert!(register_body(&root(&format!("fn register(&self) {{ {call} }}"))).contains(call));
        assert!(
            !register_body(&root(&format!("fn register(&self) {{ // {call}\n }}"))).contains(call)
        );
        assert!(
            !register_body(&root(&format!(
                "fn register(&self) {{ let _ = \"{call}\"; }}"
            )))
            .contains(call)
        );
        assert!(!register_body(&format!("fn other() {{ {call} }}")).contains(call));
        assert!(
            !register_body(&format!(
                "impl AIPerfExtension for Other {{ fn register(&self) {{ {call} }} }}"
            ))
            .contains(call)
        );
        assert!(register_body("impl AIPerfExtension for BuiltinLoadersExtension {").is_empty());
    }

    /// Character and byte-character literals are masked as literals, so a quote
    /// or brace inside one cannot change the scan state or the brace depth.
    #[test]
    fn literals_do_not_change_the_scan_state() {
        let call = DATASET_FORMAT_LINK_CALL;
        let quoted = format!("let quote = b'\"';\n{call}");
        assert!(
            mask_comments_and_literals(&quoted).contains(call),
            "a byte-character quote must not start a string"
        );
        let braced = format!(
            "impl AIPerfExtension for BuiltinLoadersExtension {{ fn register(&self) {{ \
             let open = '{{'; {call} }} }}"
        );
        assert!(
            register_body(&braced).contains(call),
            "a brace character inside a literal must not change brace depth"
        );
        assert_eq!(char_literal_end(b"'a'", 0), Some(3));
        assert_eq!(char_literal_end(b"'\\''", 0), Some(4));
        assert_eq!(char_literal_end(b"'\\\\'", 0), Some(4));
        assert_eq!(char_literal_end(b"'\\u{1F600}'", 0), Some(11));
        assert_eq!(char_literal_end(b"'static", 0), None);
        assert_eq!(char_literal_end(b"b'\"'", 1), Some(4));
        let adjacent = format!(
            "impl AIPerfExtension for BuiltinLoadersExtension {{ fn register(&self) {{ \
             let chars = ['\\\\', '{{'];\n{call} }} }}"
        );
        assert!(
            register_body(&adjacent).contains(call),
            "an escaped backslash followed by a brace literal must not unbalance the body"
        );
    }

    /// Proves the dependency requirement still binds every other package: a
    /// foreign format crate the runtime does not depend on fails even when its
    /// anchor is called, and a foreign anchor must be called under its own
    /// crate path rather than a same-named module.
    #[test]
    fn a_foreign_format_crate_that_is_not_a_dependency_fails() {
        let crates = [(
            "aiperf-foreign".to_owned(),
            "aiperf_foreign::formats::link();".to_owned(),
        )];
        assert_eq!(
            format_link_violations(&crates, &[], "aiperf_foreign::formats::link();", &[]),
            [
                "dataset format crate `aiperf-foreign` declares dataset formats \
              but is not a direct aiperf-runtime dependency"
            ]
        );
        assert!(
            format_link_violations(
                &crates,
                &["aiperf-foreign".to_owned()],
                "aiperf_foreign::formats::link();",
                &[]
            )
            .is_empty()
        );
        assert_eq!(
            format_link_violations(
                &crates,
                &["aiperf-foreign".to_owned()],
                "formats::link();",
                &[]
            )
            .len(),
            1,
            "a same-named module cannot satisfy another package's anchor"
        );
    }

    /// The workloads crate's catalog must declare every bundle module; a module
    /// it omits is exactly the omission this guard exists to catch, and the
    /// complete module path is part of the anchor's identity.
    #[test]
    fn a_bundle_anchor_the_link_point_omits_fails() {
        let crates = [(
            DATASET_FORMAT_OWNER.to_owned(),
            "aiperf_workloads::dataset::baseten::link();".to_owned(),
        )];
        assert_eq!(
            format_link_violations(&crates, &[DATASET_FORMAT_OWNER.to_owned()], "", &["asr"]),
            [
                "dataset format crate `aiperf-workloads` declares dataset formats \
              but `baseten` is not declared in the link point's \
              dataset_format_bundles! catalog, so its formats are not linked into \
              the production runner registry"
            ]
        );
        assert!(
            format_link_violations(
                &crates,
                &[DATASET_FORMAT_OWNER.to_owned()],
                "",
                &["asr", "baseten"]
            )
            .is_empty()
        );
        let nested = [(
            DATASET_FORMAT_OWNER.to_owned(),
            "aiperf_workloads::dataset::baseten::nested::link();".to_owned(),
        )];
        assert_eq!(
            format_link_violations(
                &nested,
                &[DATASET_FORMAT_OWNER.to_owned()],
                "",
                &["asr", "baseten"]
            )
            .len(),
            1,
            "a deeper anchor cannot borrow a catalogued parent's entry"
        );
        let nested_parent = [(
            DATASET_FORMAT_OWNER.to_owned(),
            "aiperf_workloads::dataset::nested::baseten::link();".to_owned(),
        )];
        assert_eq!(
            format_link_violations(
                &nested_parent,
                &[DATASET_FORMAT_OWNER.to_owned()],
                "",
                &["nested"]
            )
            .len(),
            1,
            "only the exact catalogued module is retained"
        );
        let outside = [(
            DATASET_FORMAT_OWNER.to_owned(),
            "aiperf_workloads::other::baseten::link();".to_owned(),
        )];
        assert_eq!(
            format_link_violations(
                &outside,
                &[DATASET_FORMAT_OWNER.to_owned()],
                "",
                &["asr", "baseten"]
            ),
            [
                "dataset format crate `aiperf-workloads` declares dataset formats \
              but `aiperf_workloads::other::baseten::link();` is not under \
              `aiperf_workloads::dataset`, so crates/workloads/src/dataset.rs \
              cannot name it"
            ],
            "the catalog can only declare anchors inside its own module"
        );
    }

    /// The runtime is never required to depend on itself, but a format module
    /// of its own still has to be linked through `crate::runtime::`.
    #[test]
    fn the_runtime_is_exempt_only_from_depending_on_itself() {
        let crates = [(
            RUNTIME_PACKAGE.to_owned(),
            format!("{}::formats::link();", RUNTIME_PACKAGE.replace('-', "_")),
        )];
        assert!(format_link_violations(&crates, &[], "crate::formats::link();", &[]).is_empty());
        assert_eq!(
            format_link_violations(&crates, &[], "", &[]).len(),
            1,
            "an unlinked own format module must still fail the anchor check"
        );
        assert_eq!(
            format_link_violations(&crates, &[], "formats::link();", &[]).len(),
            1,
            "a same-named module cannot satisfy the runtime's own anchor"
        );
    }

    /// The discovery's needles live in this file; spelling them as split
    /// literals keeps this crate from discovering itself as a format crate.
    #[test]
    fn the_format_discovery_does_not_match_its_own_needles() {
        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let parent = manifest_dir
            .parent()
            .expect("the runtime has a parent directory");
        let mut found = Vec::new();
        collect_dataset_format_crates(parent, &mut found);
        assert!(
            found.iter().all(|(package, _)| package != RUNTIME_PACKAGE),
            "the runtime discovered itself: {found:?}"
        );
    }

    /// Split a manifest into `[section]` name → body lines.
    fn manifest_sections(text: &str) -> std::collections::BTreeMap<String, Vec<String>> {
        let mut sections: std::collections::BTreeMap<String, Vec<String>> =
            std::collections::BTreeMap::new();
        let mut current: Option<String> = None;
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with('[') && trimmed.ends_with(']') {
                let name = trimmed.trim_matches(&['[', ']'][..]).to_owned();
                sections.entry(name.clone()).or_default();
                current = Some(name);
            } else if let Some(section) = &current {
                sections
                    .get_mut(section)
                    .expect("current section exists")
                    .push(line.to_owned());
            }
        }
        sections
    }

    /// The crate names declared in a manifest's `[dependencies]` table.
    fn dependency_crate_names(text: &str) -> Vec<String> {
        manifest_sections(text)
            .get("dependencies")
            .into_iter()
            .flatten()
            .filter_map(|line| {
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    return None;
                }
                let (key, _) = trimmed.split_once('=')?;
                // `aiperf-workloads.workspace = true` names the crate before
                // the first `.`; a bare `name = { ... }` names it directly.
                Some(key.trim().split('.').next()?.trim().to_owned())
            })
            .filter(|name| !name.is_empty())
            .collect()
    }

    /// The `[package] name` of a manifest.
    fn package_name(text: &str) -> Option<String> {
        manifest_sections(text)
            .get("package")?
            .iter()
            .find_map(|line| {
                let (key, value) = line.trim().split_once('=')?;
                if key.trim() != "name" {
                    return None;
                }
                value
                    .trim()
                    .strip_prefix('"')?
                    .strip_suffix('"')
                    .map(str::to_owned)
            })
    }

    /// Collect the package names of every workspace crate whose root `lib.rs`
    /// writes out a dataset-format bundle handle (`apply_dataset_format_bundle`)
    /// and exports the `link()` anchor.
    /// Every crate root or top-level module that declares a dataset-format
    /// bundle with a `link()` anchor, as `(package, anchor call)`: a package's
    /// `src/lib.rs` anchors at `<crate>::link();`, a module `src/<module>.rs`
    /// of a merged crate at `<crate>::<module>::link();`.
    /// Whether `source` declares a dataset-format bundle whose `link()` anchor
    /// must be called from this file. Split literals: this file must not contain
    /// the needles it searches for.
    fn declares_dataset_format_bundle(source: &std::path::Path) -> bool {
        std::fs::read_to_string(source).is_ok_and(|text| {
            text.contains(concat!("apply_dataset_format_bundle", "::<"))
                && text.contains(concat!("pub fn ", "link()"))
        })
    }

    /// Collect the `<crate>::<module…>::link();` anchor of every format module
    /// under `dir`, however deeply the crate nests them.
    ///
    /// A crate that owns its formats directly anchors at `<crate>::link()`; a
    /// crate that keeps them as modules — the workloads crate holds every public
    /// dataset format under `src/dataset/` — anchors at `<crate>::<module>::link()`.
    /// The walk is recursive so nesting depth is not the guard's business, and
    /// `lib.rs`/`mod.rs` are skipped because they are not format declarations.
    fn collect_bundled_modules(
        package: &str,
        crate_path: &str,
        dir: &std::path::Path,
        prefix: &mut Vec<String>,
        out: &mut Vec<(String, String)>,
    ) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                prefix.push(entry.file_name().to_string_lossy().into_owned());
                collect_bundled_modules(package, crate_path, &path, prefix, out);
                prefix.pop();
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|stem| stem.to_str()) else {
                continue;
            };
            if path.extension().is_none_or(|extension| extension != "rs")
                || stem == "lib"
                || stem == "mod"
                || !declares_dataset_format_bundle(&path)
            {
                continue;
            }
            let mut parts = vec![crate_path.to_owned()];
            parts.extend(prefix.iter().cloned());
            parts.push(stem.to_owned());
            out.push((package.to_owned(), format!("{}::link();", parts.join("::"))));
        }
    }

    fn collect_dataset_format_crates(dir: &std::path::Path, out: &mut Vec<(String, String)>) {
        let declares_bundle = declares_dataset_format_bundle;
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if !path.is_dir() || name.as_ref() == "target" || name.as_ref() == ".git" {
                continue;
            }
            let manifest = path.join("Cargo.toml");
            if let Some(package) = manifest
                .is_file()
                .then(|| std::fs::read_to_string(&manifest).ok())
                .flatten()
                .and_then(|text| package_name(&text))
            {
                let crate_path = package.replace('-', "_");
                if declares_bundle(&path.join("src/lib.rs")) {
                    out.push((package.clone(), format!("{crate_path}::link();")));
                }
                collect_bundled_modules(
                    &package,
                    &crate_path,
                    &path.join("src"),
                    &mut Vec::new(),
                    out,
                );
            }
            collect_dataset_format_crates(&path, out);
        }
    }

    /// The basic exporter band reaches the stock registry with no plugin host:
    /// without it a stock run emits no console summary and no `*_aiperf.json`.
    #[test]
    fn the_basic_exporter_band_is_statically_registered() {
        let stock = AIPerfRegistry::builtin().expect("compose the stock registry");
        let names: Vec<&str> = stock.exporters().names().collect();
        for expected in [
            "genai_perf_v1",
            "server_metrics",
            "timeslice",
            "accuracy_csv",
            "console_txt",
        ] {
            assert!(
                names.contains(&expected),
                "`{expected}` must be registered statically; got {names:?}"
            );
        }
    }

    #[test]
    fn built_in_extensions_register_constraints_capabilities_and_deferrals() {
        let stock = AIPerfRegistry::builtin().expect("compose the stock registry");
        let categories = stock
            .option_constraint_sets()
            .iter()
            .map(|set| set.category())
            .collect::<Vec<_>>();
        assert_eq!(
            categories,
            [
                RegistryCategory::DatasetFormat,
                RegistryCategory::Endpoint,
                RegistryCategory::Sampler,
            ]
        );

        let expected_projection_count = stock.dataset_formats().names().count()
            + stock.samplers().names().len()
            + stock.endpoints().descriptors().count();
        assert_eq!(
            stock.option_capability_projections().len(),
            expected_projection_count
        );
        assert_eq!(stock.option_deferrals().len(), 4);
        assert!(
            stock
                .option_deferrals()
                .iter()
                .all(|deferral| !deferral.rule_id().as_str().is_empty())
        );
    }

    #[test]
    fn duplicate_rule_ids_roll_back_all_extension_metadata() {
        let mut registry = AIPerfRegistry::empty_or_base();
        let error = registry
            .register_extension(&DuplicateRuleMetadataExtension)
            .expect_err("duplicate global rule ID must fail");

        assert!(error.to_string().contains("endpoint.test_duplicate.v1"));
        assert!(registry.category_local_rules().is_empty());
        assert!(registry.option_deferrals().is_empty());
        assert_eq!(registry.extension_names().count(), 0);
    }

    #[test]
    fn duplicate_capability_subjects_roll_back_all_extension_metadata() {
        let mut registry = AIPerfRegistry::empty_or_base();
        let error = registry
            .register_extension(&DuplicateProjectionExtension)
            .expect_err("duplicate category/component projection must fail");

        assert!(error.to_string().contains("test_endpoint"));
        assert!(registry.option_capability_projections().is_empty());
        assert_eq!(registry.extension_names().count(), 0);
    }

    #[test]
    fn retired_endpoint_streaming_constraint_is_refused_at_registration() {
        let mut registry = AIPerfRegistry::empty_or_base();
        let error = registry
            .register_extension(&EndpointStreamingConstraintExtension)
            .expect_err("an endpoint-owned streaming refusal has no evaluator");

        assert!(
            error.to_string().contains("endpoint.streaming.v1")
                && error
                    .to_string()
                    .contains("has no typed resolved-run evaluator"),
            "{error}"
        );
        assert!(registry.option_constraint_sets().is_empty());
        assert_eq!(registry.extension_names().count(), 0);
    }

    #[test]
    fn unsupported_constraint_rolls_back_all_extension_metadata() {
        let mut registry = AIPerfRegistry::empty_or_base();
        let error = registry
            .register_extension(&UnsupportedConstraintExtension)
            .expect_err("unsupported predicates must fail during registration");

        assert!(
            error
                .to_string()
                .contains("endpoint.raw_token_ids.unsupported_test.v1")
        );
        assert!(registry.option_constraint_sets().is_empty());
        assert_eq!(registry.extension_names().count(), 0);
    }

    /// Native live OTLP is discoverable as exactly one statically registered
    /// capability, and the post-report `otel` exporter is not registered
    /// alongside it. Both halves matter: a registration validation recognizes
    /// but execution cannot construct is forbidden.
    #[cfg(feature = "otel")]
    #[test]
    fn the_native_otel_live_service_is_the_only_registered_otel_capability() {
        let stock = BuiltinAIPerfRegistryFactory
            .build()
            .expect("compose the stock registry");
        let ids: Vec<&str> = stock.otel_live_service_ids().collect();
        assert_eq!(ids, ["otel_live"], "unexpected live OTLP capability set");
        assert!(
            stock
                .otel_live_service(aiperf_results::export::otel::OTEL_LIVE_SERVICE_ID)
                .is_some(),
            "`otel_live` must resolve in an `otel`-feature build"
        );
        let exporters: Vec<&str> = stock.exporters().names().collect();
        assert!(
            !exporters.contains(&"otel"),
            "the post-report OTLP exporter must stay unregistered; got {exporters:?}"
        );
    }

    /// Without the live-service bundle, OTLP live registration (when enabled) and
    /// the post-report exporter both remain absent. The exporter
    /// refusal is exercised in every feature view.
    #[test]
    fn without_the_otel_live_bundle_no_otel_capability_resolves() {
        use {
            crate::runtime::extensions::BuiltinActuatorsExtension,
            crate::runtime::extensions::BuiltinEndpointsExtension,
            crate::runtime::extensions::BuiltinExportersExtension,
            crate::runtime::extensions::BuiltinLoadersExtension,
            crate::runtime::extensions::BuiltinSamplersExtension,
        };

        let registry = AIPerfRegistry::empty_or_base()
            .with_builtin_extensions([
                &BuiltinLoadersExtension as &dyn super::AIPerfExtension,
                &BuiltinSamplersExtension,
                &BuiltinEndpointsExtension,
                &BuiltinExportersExtension,
                &BuiltinActuatorsExtension,
            ])
            .expect("compose a registry without the OTLP live-service bundle");

        #[cfg(feature = "otel")]
        {
            assert_eq!(
                registry.otel_live_service_ids().count(),
                0,
                "no live OTLP capability should resolve without BuiltinOtelLiveServices"
            );
            assert!(
                registry
                    .otel_live_service(aiperf_results::export::otel::OTEL_LIVE_SERVICE_ID)
                    .is_none(),
                "`otel_live` must not resolve without BuiltinOtelLiveServices"
            );
        }
        let exporters: Vec<&str> = registry.exporters().names().collect();
        assert!(
            !exporters.contains(&"otel"),
            "the post-report OTLP exporter must stay unregistered; got {exporters:?}"
        );
    }
}
