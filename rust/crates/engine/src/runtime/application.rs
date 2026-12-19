// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Frozen application composition for one runner process.
//!
//! This is the executable's only implementation-universe boundary. A stock or
//! custom statically linked distribution supplies explicit factories once;
//! capabilities, protocol-v2 validation, and protocol-v2 execution then borrow
//! the exact same registries.

use std::collections::BTreeSet;
use std::rc::Rc;
use std::sync::Arc;

use crate::runtime::extensions::{
    AIPerfRegistry, AIPerfRegistryFactory, BuiltinAIPerfRegistryFactory,
};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

use crate::graph::execution::GraphPlacementFactory;
use crate::runtime::coordinator::{Coordinator, ProcessResultV2};
use crate::runtime::execution_factories::{ExecutionFactories, native_execution_factories};
use crate::runtime::registry::RunContext;
use aiperf_core::config::model::BenchmarkRun;
use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
use aiperf_core::model::graph::model::GraphTraceProgram;
use aiperf_core::protocol::protocol_dto::Catalog;
use aiperf_core::protocol::runner_v2::PROTOCOL_V2;
use aiperf_core::protocol::sidecar_input::{
    BuiltinRunnerSidecarInputAdapterResolver, SidecarInputAdapterResolver,
};
use aiperf_results::report::io::distribution_identity::DistributionIdentity;
use aiperf_workloads::graph::tools::TraceProgramDriverFactory;
use aiperf_workloads::graph::tools::{
    ContainerRuntime, DockerCliRuntime, ResolvedTraceEnvironment, ToolExecutionBackend,
    preflight_docker_sandbox,
};
use aiperf_workloads::static_validation::RunRole;
use {
    aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver,
    aiperf_workloads::input::dataset_input::DatasetInputAdapterResolver,
};
use {
    aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver,
    aiperf_workloads::input::graph_input::GraphInputAdapterResolver,
};

/// Operation performed by one fresh runner process.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OperationV2 {
    /// Perform side-effect-free structural and static semantic validation.
    Validate,
    /// Repeat validation, prepare the run, execute it, and commit its report.
    Execute,
}

/// One strict runtime envelope reconstructed around the bare runner-v2 payload.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EnvelopeV2 {
    /// Wire protocol discriminator; it must equal [`PROTOCOL_V2`].
    pub protocol_version: u32,
    /// Requested process operation.
    pub operation: OperationV2,
    /// Exact canonical Config-v2 run.
    pub run: BenchmarkRun,
}

impl EnvelopeV2 {
    /// Validate invariants owned by the reconstructed outer envelope.
    pub fn validate_outer(&self) -> Result<()> {
        ensure!(
            self.protocol_version == PROTOCOL_V2,
            "runner protocol {} is unsupported; expected {PROTOCOL_V2}",
            self.protocol_version
        );
        self.run.validate_run_outer()
    }
}

/// Preflight every Docker-backed recorded-agent recipe before trace provisioning.
pub async fn preflight_recorded_agent_docker_environments<'a>(
    runtime: &dyn ContainerRuntime,
    environments: impl IntoIterator<Item = &'a ResolvedTraceEnvironment>,
) -> Result<()> {
    let mut preflighted = BTreeSet::new();
    for environment in environments {
        if environment.backend != ToolExecutionBackend::Docker {
            continue;
        }
        let recipe = match environment.kind {
            aiperf_workloads::graph::tools::EnvironmentRecipe::PinchBench => "pinchbench",
            aiperf_workloads::graph::tools::EnvironmentRecipe::SweBench => "swebench",
            aiperf_workloads::graph::tools::EnvironmentRecipe::OpenLab => "openlab",
            aiperf_workloads::graph::tools::EnvironmentRecipe::EvalRun => "eval_run",
            aiperf_workloads::graph::tools::EnvironmentRecipe::Imported => "imported",
        };
        let identity = (
            recipe,
            environment.image.clone(),
            environment.platform.clone(),
        );
        if preflighted.contains(&identity) {
            continue;
        }
        preflight_docker_sandbox(runtime, environment)
            .await
            .map_err(anyhow::Error::from)?;
        preflighted.insert(identity);
    }
    Ok(())
}

/// Resolve persisted recorded-replay environments and preflight every Docker
/// recipe before direct native execution can contact an endpoint.
///
/// The graph stores its selected recipe as transportable data, while the
/// sandbox receives a resolved recipe at trace open. Direct execution must
/// validate the same resolved data before readiness or graph admission.
pub(crate) async fn preflight_recorded_agent_graph_environments<'a>(
    runtime: &dyn ContainerRuntime,
    programs: impl IntoIterator<Item = &'a GraphTraceProgram>,
) -> Result<()> {
    let environments = programs
        .into_iter()
        .filter(|program| program.driver.kind == "recorded_replay")
        .filter_map(|program| program.environment.as_ref())
        .map(|environment| {
            ResolvedTraceEnvironment::from_spec(environment).map_err(anyhow::Error::from)
        })
        .collect::<Result<Vec<_>>>()?;
    preflight_recorded_agent_docker_environments(runtime, environments.iter()).await
}

/// Constructs the runner-local Docker process boundary used for direct replay
/// preflight. Kept explicit so the execution ordering contract is testable
/// without substituting the trace driver's sealed environment data.
pub(crate) trait DockerPreflightRuntimeFactory {
    /// Construct the Docker boundary bound to the runner's execution clock.
    fn build(&self, clock: Rc<dyn aiperf_core::clock::Clock>) -> Rc<dyn ContainerRuntime>;
}

/// Stock direct-replay Docker preflight boundary.
#[derive(Debug, Default)]
pub(crate) struct NativeDockerPreflightRuntimeFactory;

impl DockerPreflightRuntimeFactory for NativeDockerPreflightRuntimeFactory {
    fn build(&self, clock: Rc<dyn aiperf_core::clock::Clock>) -> Rc<dyn ContainerRuntime> {
        Rc::new(DockerCliRuntime::new(clock))
    }
}

/// One frozen implementation universe for a fresh runner child.
///
/// Rust has no ambient implementation discovery. Custom distributions link
/// extension crates and pass their explicit factories here; no core dispatcher,
/// scheduler, validator, or reporter changes are required.
pub struct Application {
    distribution_id: DistributionIdentity,
    coordinator: Coordinator,
    cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    /// Independently restored exact credential provenance seeded once by the
    /// process owner (private FD/env/file rederivation; never the wire). It
    /// merges into every dispatched run's runtime-only prepared overrides.
    secret_values: aiperf_core::model::exchange::redact::SecretValues,
    independently_injected_slots:
        aiperf_core::protocol::controller::join::projection::LocalSecretSlots,
}

impl Application {
    /// Compose an explicitly linked runner distribution exactly once.
    pub fn new(
        distribution_id: impl Into<DistributionIdentity>,
        product_registry_factory: &dyn AIPerfRegistryFactory,
        execution_factories: ExecutionFactories,
        graph_inputs: Arc<dyn GraphInputAdapterResolver>,
        dataset_inputs: Arc<dyn DatasetInputAdapterResolver>,
        sidecar_inputs: Arc<dyn SidecarInputAdapterResolver>,
    ) -> Result<Self> {
        aiperf_core::endpoints::capture_endpoint_policy()?;
        let distribution_id = distribution_id.into();
        let coordinator = Coordinator::new(
            distribution_id.clone(),
            product_registry_factory,
            execution_factories,
            graph_inputs,
            dataset_inputs,
            sidecar_inputs,
        )?;
        Ok(Self {
            distribution_id,
            coordinator,
            cancellation: None,
            secret_values: Default::default(),
            independently_injected_slots: Default::default(),
        })
    }

    /// Compose the stock in-tree distribution around an already computed image ID.
    pub fn stock(distribution_id: impl Into<DistributionIdentity>) -> Result<Self> {
        Self::new(
            distribution_id,
            &BuiltinAIPerfRegistryFactory,
            native_execution_factories(),
            Arc::new(BuiltinRunnerGraphInputAdapterResolver::new()),
            Arc::new(BuiltinRunnerDatasetInputAdapterResolver::new()),
            Arc::new(BuiltinRunnerSidecarInputAdapterResolver::new()),
        )
    }

    /// Attach a runtime-only cooperative cancellation source to direct execution.
    #[must_use]
    pub fn with_cancellation(
        mut self,
        cancellation: aiperf_core::clock::cancellation::RunCancellation,
    ) -> Self {
        self.cancellation = Some(cancellation);
        self
    }

    /// Attach independently restored exact credential provenance, unioned into
    /// every run this application dispatches.
    ///
    /// The values must be rederived privately by this process (authenticated
    /// slots, private FD/env/file) — they never travel the protocol-v2 wire,
    /// stdin, or a ConfigMap. Each handle path merges them into that run's
    /// runtime-only prepared overrides, so request-error and raw-export
    /// redaction covers even benign-named headers, URL components, and body
    /// extras, while the dispatched request itself keeps its credentials.
    #[must_use]
    pub fn with_secret_values(
        mut self,
        values: aiperf_core::model::exchange::redact::SecretValues,
    ) -> Self {
        self.secret_values = self.secret_values.union(&values);
        self
    }

    /// Attach exact slots successfully restored from independently provisioned
    /// launcher Secrets, never inferred from the run or redaction inventory.
    #[must_use]
    pub fn with_independently_injected_slots(
        mut self,
        slots: aiperf_core::protocol::controller::join::projection::LocalSecretSlots,
    ) -> Self {
        self.secret_values = self.secret_values.union(&slots.secret_values());
        self.independently_injected_slots = slots;
        self
    }

    /// Borrow independently provisioned launcher coverage for controller admission.
    #[must_use]
    pub fn independently_injected_slots(
        &self,
    ) -> &aiperf_core::protocol::controller::join::projection::LocalSecretSlots {
        &self.independently_injected_slots
    }

    /// Borrow the exact credential provenance seeded into this application.
    ///
    /// Controller promotion reads this to carry the CLI-restored inventory
    /// into distributed admission; the values stay runtime-only and print
    /// only through `SecretValues`' redacted `Debug`.
    #[must_use]
    pub fn secret_values(&self) -> &aiperf_core::model::exchange::redact::SecretValues {
        &self.secret_values
    }

    /// Return the identity of the complete executable image serving this process.
    pub fn distribution_id(&self) -> &str {
        self.distribution_id.get()
    }

    /// Resolve the executable identity, failing if the image cannot be read.
    ///
    /// Execution entry points call this before doing any work so a process that
    /// cannot identify itself fails closed at startup, matching the behaviour
    /// of an eager composition.
    pub fn resolve_distribution_id(&self) -> std::io::Result<&str> {
        self.distribution_id.resolve()
    }

    /// Return the plugins.yaml-shaped catalog for this exact linked runner.
    pub fn catalog(&self) -> Catalog {
        self.coordinator.catalog()
    }

    /// Validate or execute one protocol-v2 envelope through the frozen coordinator.
    ///
    /// `sequencer` must be the one per-process
    /// [`crate::kernel::event_writer::Sequencer`]
    /// shared by every terminal envelope this process can emit, so
    /// `RunTerminalV2::sequence` stays monotonic for the whole run.
    /// `live_publisher` is the optional duplex-session identity a direct
    /// `--execute-v2` session already owns (`None` for `Validate` and for
    /// every non-duplex caller); see
    /// [`crate::capture::execute::live_publisher::LivePublisherInputs`].
    pub fn handle_v2(
        &self,
        envelope: EnvelopeV2,
        sequencer: &crate::kernel::event_writer::Sequencer,
        live_publisher: Option<crate::capture::execute::live_publisher::LivePublisherInputs>,
    ) -> ProcessResultV2 {
        self.coordinator
            .handle_with_source_overrides_and_cancellation(
                envelope,
                aiperf_workloads::input::prepared_source::PreparedSourceOverrides::default()
                    .with_secret_values(self.secret_values.clone()),
                self.cancellation.clone(),
                live_publisher,
                sequencer,
            )
    }

    /// Execute a canonical run with authenticated worker-local sources that
    /// are intentionally excluded from the wire/request/report model.
    pub fn handle_v2_with_source_overrides(
        &self,
        envelope: EnvelopeV2,
        source_overrides: aiperf_workloads::input::prepared_source::PreparedSourceOverrides,
        sequencer: &crate::kernel::event_writer::Sequencer,
    ) -> ProcessResultV2 {
        let mut source_overrides = source_overrides;
        source_overrides.merge_secret_values(&self.secret_values);
        self.coordinator
            .handle_with_source_overrides_and_cancellation(
                envelope,
                source_overrides,
                self.cancellation.clone(),
                // Worker-group processes have no duplex stdout session of
                // their own to feed a live publisher from.
                None,
                sequencer,
            )
    }

    /// Execute a canonical run whose dataset is restored from a portable
    /// prepared-input archive instead of loaded from `run.cfg.datasets`.
    ///
    /// See [`crate::runtime::coordinator::Coordinator::handle_with_restored_dataset`]
    /// for the exact contract: the archive is read and validated once, the
    /// selected workload's ordinary source loader is never invoked, and
    /// execution otherwise proceeds exactly like an ordinary run.
    pub fn handle_v2_with_restored_dataset(
        &self,
        envelope: EnvelopeV2,
        archive_path: &std::path::Path,
        sequencer: &crate::kernel::event_writer::Sequencer,
        live_publisher: Option<crate::capture::execute::live_publisher::LivePublisherInputs>,
    ) -> ProcessResultV2 {
        self.coordinator.handle_with_restored_dataset(
            envelope,
            archive_path,
            aiperf_workloads::input::prepared_source::PreparedSourceOverrides::default()
                .with_secret_values(self.secret_values.clone()),
            self.cancellation.clone(),
            live_publisher,
            sequencer,
        )
    }

    /// Run every side-effect-free structural and frozen-registry check before
    /// controller promotion or runtime preparation.
    pub fn validate_run_static(
        &self,
        run: &aiperf_core::config::model::BenchmarkRun,
        role: RunRole,
    ) -> Result<()> {
        self.coordinator.validate_run_static(run, role)
    }

    /// Load the exact scheduled corpus facts for distributed admission after
    /// static validation has completed.
    pub fn distributed_corpus_facts(
        &self,
        run: &aiperf_core::config::model::BenchmarkRun,
    ) -> Result<Option<crate::kernel::distributed_hooks::DistributedCorpusFacts>> {
        self.coordinator.distributed_corpus_facts(run)
    }

    /// Prepare one corpus for controller admission and HTTP worker delivery.
    /// Static validation must have succeeded before calling this operation.
    pub fn prepare_distributed_corpus(
        &self,
        run: &aiperf_core::config::model::BenchmarkRun,
    ) -> Result<crate::runtime::registry::DistributedPreparedCorpus> {
        self.coordinator.prepare_distributed_corpus(run)
    }

    /// Materialize one validated workload's canonical prepared input as a
    /// portable, source-independent snapshot, without opening execution
    /// transports. Callers must run [`Self::validate_run_static`] first.
    pub fn materialize_prepared_input(
        &self,
        run: &aiperf_core::config::model::BenchmarkRun,
    ) -> Result<crate::runtime::coordinator::MaterializedPreparedInput> {
        self.coordinator.materialize_prepared_input(run)
    }

    /// Resolve only the effective tokenizer identity for prepared-artifact
    /// compatibility validation, without loading the dataset source.
    pub fn tokenizer_for_run(
        &self,
        run: &aiperf_core::config::model::BenchmarkRun,
    ) -> Result<Option<aiperf_core::protocol::protocol_dto::TokenizerSpec>> {
        self.coordinator.tokenizer_for_run(run)
    }

    /// Borrow the exact product registry used by capabilities and execution.
    pub fn product_registry(&self) -> &AIPerfRegistry {
        self.coordinator.product_registry()
    }

    /// Retain the graph placement factory from this application's frozen composition.
    pub fn graph_placement_handle(&self) -> Arc<dyn GraphPlacementFactory> {
        self.coordinator.execution_factories().graph_handle()
    }

    /// Retain the trace-driver registry from this application's frozen composition.
    pub fn trace_driver_handle(&self) -> Arc<dyn TraceProgramDriverFactory> {
        self.coordinator.execution_factories().trace_driver_handle()
    }

    /// Builds a model-stage context from this application's frozen composition.
    pub fn native_graph_context(
        &self,
        endpoint_profiles: Vec<ValidatedEndpointProfileV2>,
    ) -> Result<RunContext> {
        self.coordinator.native_graph_context(endpoint_profiles)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::*;

    #[test]
    fn library_validation_normalizes_streaming_before_prefill_checks() {
        let mut run = authored_run(
            serde_json::json!({"type":"file", "path":"/nonexistent/trace.jsonl",
                "sampling":"sequential", "options":{}}),
            serde_json::json!({"type":"http"}),
            rt(1, 1),
        );
        run.cfg.endpoint.as_mut().unwrap().endpoint_type =
            aiperf_core::config::model::endpoint::EndpointType("embeddings".into());
        run.cfg.phases.as_mut().unwrap()[0]
            .common
            .prefill_concurrency = Some(1);
        let app = Application::stock(format!("blake3:{}", "0".repeat(64))).unwrap();

        let result = app.handle_v2(
            EnvelopeV2 {
                protocol_version: 2,
                operation: OperationV2::Validate,
                run,
            },
            &crate::kernel::event_writer::Sequencer::new(),
            None,
        );

        assert_eq!(result.exit_code, 1, "{:?}", result.response);
        let response = serde_json::to_value(result.response).unwrap();
        assert_eq!(response["event"], "run_validation");
        assert_eq!(response["success"], false);
        assert_eq!(response["errors"][0]["code"], "invalid_run");
        assert!(
            response["errors"][0]["message"]
                .as_str()
                .is_some_and(|message| message.contains("prefill_concurrency")),
            "library entry must validate the normalized non-streaming run: {response}"
        );
    }

    #[test]
    fn graph_autodetection_worker_validation_defers_controller_local_source_until_landing() {
        use aiperf_workloads::static_validation::RunRole;
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("controller-only.jsonl");
        let run = authored_run(
            serde_json::json!({"type":"file", "path":source, "sampling": "sequential", "options": {}}),
            serde_json::json!({"type":"http"}),
            rt(1, 1),
        );
        let app =
            crate::runtime::application::Application::stock(format!("blake3:{}", "0".repeat(64)))
                .unwrap();
        app.validate_run_static(&run, RunRole::InitialPython)
            .unwrap();
        app.validate_run_static(
            &run,
            RunRole::WorkerGroup {
                worker_group_id: 0,
                worker_group_count: 1,
            },
        )
        .unwrap();
        assert!(!source.exists());
    }

    /// A hand-built `BenchmarkRun` (a protocol-v2 request or a Kubernetes CR)
    /// bypasses the CLI flags and Config v2 authoring, so static validation
    /// itself refuses a generated_agent option key on another format, on the
    /// parent and on a worker group alike; otherwise the run finalizer and the
    /// distributed controller would evaluate `plan_fidelity_gate` against a
    /// format with no plan.
    #[test]
    fn a_raw_run_with_a_generated_agent_option_on_another_format_is_refused() {
        use aiperf_workloads::static_validation::RunRole;
        let app =
            crate::runtime::application::Application::stock(format!("blake3:{}", "0".repeat(64)))
                .unwrap();
        for key in aiperf_core::config::validate::GENERATED_AGENT_OPTION_KEYS {
            let run = authored_run(
                serde_json::json!({"type":"file", "format":"mooncake_trace",
                    "path":"/nonexistent/trace.jsonl", "sampling":"sequential",
                    "options": {key: true}}),
                serde_json::json!({"type":"http"}),
                rt(1, 1),
            );
            for role in [
                RunRole::InitialPython,
                RunRole::WorkerGroup {
                    worker_group_id: 0,
                    worker_group_count: 1,
                },
            ] {
                let error = app
                    .validate_run_static(&run, role)
                    .expect_err("a generated_agent key on mooncake_trace is refused");
                let error = format!("{error:#}");
                assert!(
                    error.contains(&format!("dataset.options.{key}")),
                    "{key}: {error}"
                );
                assert!(error.contains("\"mooncake_trace\""), "{key}: {error}");
            }
        }
    }

    /// The resolved-config re-validation must not extend the Weka
    /// replay guards to other detected formats.
    #[test]
    fn untyped_non_weka_detection_stays_outside_the_weka_guards() {
        use aiperf_workloads::static_validation::RunRole;
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("dag.jsonl");
        std::fs::write(
            &source,
            serde_json::json!({"session_id":"s", "turns":[{"messages":[]}]}).to_string(),
        )
        .unwrap();
        let mut run = authored_run(
            serde_json::json!({"type":"file", "path":source, "sampling":"sequential", "options": {}}),
            serde_json::json!({"type":"http"}),
            rt(1, 1),
        );
        run.cfg.ignore_trace_delays = true;
        let app =
            crate::runtime::application::Application::stock(format!("blake3:{}", "0".repeat(64)))
                .unwrap();
        app.validate_run_static(&run, RunRole::InitialPython)
            .expect("dag_jsonl detection is not Weka scope");
    }

    /// A finite replay authored on an untyped Weka file is valid on the
    /// runner-v2 path: the raw pass defers the omitted format (the engine
    /// content-detects it) and the format-resolved clone enforces eligibility.
    #[test]
    fn untyped_weka_finite_replay_is_accepted_after_detection() {
        use aiperf_workloads::static_validation::RunRole;
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("trace.json");
        std::fs::write(
            &source,
            serde_json::json!({"id":"s", "models":[], "block_size":64, "hash_id_scope":"local", "requests":[]})
                .to_string(),
        )
        .unwrap();
        let mut run = authored_run(
            serde_json::json!({"type":"file", "path":source, "sampling":"sequential", "options": {}}),
            serde_json::json!({"type":"http"}),
            rt(1, 1),
        );
        run.cfg.finite_replay = Some(true);
        // A finite pass authors no stop bound; the corpus bounds the pass.
        run.cfg.phases.as_mut().expect("authored phases")[0]
            .common
            .requests = None;
        let app =
            crate::runtime::application::Application::stock(format!("blake3:{}", "0".repeat(64)))
                .unwrap();
        app.validate_run_static(&run, RunRole::InitialPython)
            .expect("an untyped detected weka_trace finite replay is valid");
    }

    /// A finite replay on a readable untyped file that matches no graph
    /// format must also fail closed: resolution reports Complete while the
    /// format stays None, so the pending state is terminal after resolution.
    #[test]
    fn untyped_non_graph_finite_replay_is_rejected_after_complete_resolution() {
        use aiperf_workloads::static_validation::RunRole;
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("linear.jsonl");
        std::fs::write(
            &source,
            serde_json::json!({"session_id":"s", "round_index":0}).to_string(),
        )
        .unwrap();
        let mut run = authored_run(
            serde_json::json!({"type":"file", "path":source, "sampling":"sequential", "options": {}}),
            serde_json::json!({"type":"http"}),
            rt(1, 1),
        );
        run.cfg.finite_replay = Some(true);
        run.cfg.phases.as_mut().expect("authored phases")[0]
            .common
            .requests = None;
        let app =
            crate::runtime::application::Application::stock(format!("blake3:{}", "0".repeat(64)))
                .unwrap();
        let error = app
            .validate_run_static(&run, RunRole::InitialPython)
            .expect_err("an untyped non-graph finite replay must be rejected");
        assert!(
            format!("{error:#}").contains("format could not be resolved"),
            "{error:#}"
        );
    }

    /// A finite replay on an untyped source the validator cannot probe must
    /// fail closed at the enforcing (post-resolution) pass: a deferred format
    /// would execute as Scheduled, ignore finite_replay, and run unbounded.
    #[test]
    fn untyped_deferred_finite_replay_is_rejected_at_the_enforcing_pass() {
        use aiperf_workloads::static_validation::RunRole;
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("not-yet-landed.json");
        let mut run = authored_run(
            serde_json::json!({"type":"file", "path":source, "sampling":"sequential", "options": {}}),
            serde_json::json!({"type":"http"}),
            rt(1, 1),
        );
        run.cfg.finite_replay = Some(true);
        run.cfg.phases.as_mut().expect("authored phases")[0]
            .common
            .requests = None;
        let app =
            crate::runtime::application::Application::stock(format!("blake3:{}", "0".repeat(64)))
                .unwrap();
        let error = app
            .validate_run_static(&run, RunRole::InitialPython)
            .expect_err("a deferred untyped finite replay must be rejected");
        assert!(
            format!("{error:#}").contains("format could not be resolved"),
            "{error:#}"
        );
    }

    /// A source the process cannot probe keeps `format` unset and
    /// the Weka-guard-owned refusals (synthesis.max_isl, legacy
    /// ignore_trace_delays) defer with it — static validation must not fail
    /// the run for them. The cap range is not deferred: the oracle's `ge=0.0`
    /// rule binds corpus-wide in `validate_dataset_bounds`.
    #[test]
    fn untyped_weka_guards_defer_when_the_source_is_not_local() {
        use aiperf_workloads::static_validation::RunRole;
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("not-yet-landed.json");
        let mut run = authored_run(
            serde_json::json!({"type":"file", "path":source, "sampling":"sequential",
                "options": {}, "synthesis": {"max_isl": 100}}),
            serde_json::json!({"type":"http"}),
            rt(1, 1),
        );
        run.cfg.ignore_trace_delays = true;
        let app =
            crate::runtime::application::Application::stock(format!("blake3:{}", "0".repeat(64)))
                .unwrap();
        app.validate_run_static(&run, RunRole::InitialPython)
            .expect("an unprobeable source defers format-scoped guards");
        assert!(!source.exists());
    }

    /// An externally produced run may omit the file format and rely
    /// on content detection, so static validation must apply the Weka replay
    /// guards to the DETECTED format, not only to an authored one.
    #[test]
    fn untyped_weka_run_is_validated_against_the_detected_format() {
        use aiperf_workloads::static_validation::RunRole;
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("trace.json");
        std::fs::write(
            &source,
            serde_json::json!({"id":"s", "models":[], "block_size":64, "hash_id_scope":"local", "requests":[]})
                .to_string(),
        )
        .unwrap();
        let app =
            crate::runtime::application::Application::stock(format!("blake3:{}", "0".repeat(64)))
                .unwrap();
        let untyped_weka = |dataset_extra: serde_json::Value| {
            let mut dataset = serde_json::json!({"type":"file", "path":source, "sampling":"sequential", "options": {}});
            dataset
                .as_object_mut()
                .unwrap()
                .extend(dataset_extra.as_object().unwrap().clone());
            authored_run(dataset, serde_json::json!({"type":"http"}), rt(1, 1))
        };
        let validate = |run: &BenchmarkRun| {
            app.validate_run_static(run, RunRole::InitialPython)
                .map_err(|error| format!("{error:#}"))
        };

        // Ignore-delays is supported on the default trajectory engine and the
        // explicit graph engine once detection identifies WEKA.
        for engine in [None, Some("trajectory"), Some("graph")] {
            let mut ignored = untyped_weka(serde_json::json!({}));
            ignored.cfg.ignore_trace_delays = true;
            ignored.cfg.replay_engine = engine.map(str::to_owned);
            validate(&ignored)
                .unwrap_or_else(|error| panic!("{engine:?} + ignore must be admitted: {error}"));
        }

        // synthesis.max_isl refuses with the named alternative.
        let max_isl = untyped_weka(serde_json::json!({"synthesis": {"max_isl": 100}}));
        let error = validate(&max_isl).expect_err("synthesis.max_isl must refuse");
        assert!(error.contains("--max-context-length"), "{error}");

        // Unknown option keys refuse via the detected-format revalidation
        // (Weka-guard-only message). The negative cap is pinned with the
        // corpus-wide spelling instead: the oracle's `ge=0.0` rule in
        // `validate_dataset_bounds` (validate.rs) binds every non-weka/unset
        // format on the AUTHORED pass, so the cap refusal does not prove the
        // detected-format pass — max_isl/unknown-key above do.
        let unknown_option = untyped_weka(serde_json::json!({"options": {"typo": true}}));
        let error = validate(&unknown_option).expect_err("unknown option must refuse");
        assert!(error.contains("unsupported WEKA loader option"), "{error}");
        let negative_cap =
            untyped_weka(serde_json::json!({"options": {"inter_turn_delay_cap_seconds": -1}}));
        let error = validate(&negative_cap).expect_err("negative cap must refuse");
        assert!(
            error.contains("dataset.options.inter_turn_delay_cap_seconds"),
            "{error}"
        );

        // Benign options on a detected Weka source stay admitted.
        let benign =
            untyped_weka(serde_json::json!({"options": {"inter_turn_delay_cap_seconds": 1.5}}));
        validate(&benign).expect("a finite per-turn cap is supported");
    }

    #[test]
    fn untyped_mooncake_agentx_lock_uses_the_detected_format() {
        use aiperf_workloads::static_validation::RunRole;
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("mooncake.jsonl");
        std::fs::write(
            &source,
            concat!(
                "{\"timestamp\":0,\"messages\":[{\"role\":\"user\",",
                "\"content\":\"hello\"}],\"output_length\":1}\n"
            ),
        )
        .unwrap();
        let mut run = authored_run(
            serde_json::json!({
                "type":"file", "path":source, "sampling":"sequential", "options": {},
                "cache_bust": {"target": "first_turn_prefix"}
            }),
            serde_json::json!({"type":"http"}),
            rt(1, 1),
        );
        run.cfg.scenario = Some("inferencex-agentx-mvp".to_string());
        run.cfg.system_idle_gap_cap_seconds = Some(10.0);
        let phase = &mut run.cfg.phases.as_mut().expect("authored phases")[0].common;
        phase.timing_mode = Some("agentic_replay".to_string());
        phase.duration = Some(900.0);

        let app =
            crate::runtime::application::Application::stock(format!("blake3:{}", "0".repeat(64)))
                .unwrap();
        let error = app
            .validate_run_static(&run, RunRole::InitialPython)
            .expect_err("the detected local Mooncake corpus is unpinned");
        let diagnostic = format!("{error:#}");
        assert!(
            diagnostic.contains(
                "--custom-dataset-type / --input-file: got \"mooncake_trace (local, unpinned)\""
            ),
            "missing structured violation fields: {diagnostic}"
        );
        assert!(
            diagnostic.contains("cannot verify corpus identity for a local mooncake_trace file"),
            "{diagnostic}"
        );

        run.cfg.unsafe_override = true;
        let (validation, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            app.validate_run_static(&run, RunRole::InitialPython)
        });
        validation.expect("unsafe override admits the unpinned local replay");
        assert!(
            logs.contains("cannot verify corpus identity for a local mooncake_trace file"),
            "untyped override missed the dedicated warning: {logs}"
        );

        // An explicit in-row type hint is also a detected Mooncake identity,
        // not a reason to fall back to the generic no-loader refusal.
        std::fs::write(
            &source,
            concat!(
                "{\"type\":\"mooncake_trace\",\"timestamp\":0,",
                "\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],",
                "\"output_length\":1}\n"
            ),
        )
        .unwrap();
        run.cfg.unsafe_override = false;
        let error = app
            .validate_run_static(&run, RunRole::InitialPython)
            .expect_err("an in-row Mooncake hint keeps the dedicated refusal");
        assert!(
            format!("{error:#}")
                .contains("cannot verify corpus identity for a local mooncake_trace file"),
            "{error:#}"
        );
        run.cfg.unsafe_override = true;
        let (validation, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            app.validate_run_static(&run, RunRole::InitialPython)
        });
        validation.expect("unsafe override admits an in-row Mooncake hint");
        assert!(
            logs.contains("cannot verify corpus identity for a local mooncake_trace file"),
            "in-row hint missed the dedicated override warning: {logs}"
        );
    }

    #[test]
    fn detected_and_explicit_single_turn_formats_share_user_centric_refusal() {
        use aiperf_workloads::static_validation::RunRole;

        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("single-turn.jsonl");
        std::fs::write(&source, "{\"text\":\"hello\"}\n").unwrap();
        let mut value = serde_json::to_value(authored_run(
            serde_json::json!({
                "type": "file", "path": source, "sampling": "sequential", "options": {}
            }),
            serde_json::json!({"type": "http"}),
            rt(1, 1),
        ))
        .unwrap();
        value["cfg"]["phases"] = serde_json::json!([{
            "name": "profiling", "kind": "profiling", "exclude_from_results": false,
            "seamless": false, "requests": 4, "type": "user_centric",
            "rate": 1.0, "users": 4
        }]);

        let detected: BenchmarkRun = serde_json::from_value(value.clone()).unwrap();
        value["cfg"]["datasets"][0]["format"] = serde_json::json!("single_turn");
        let explicit: BenchmarkRun = serde_json::from_value(value).unwrap();
        let app = Application::stock(format!("blake3:{}", "0".repeat(64))).unwrap();
        let validate = |run: &BenchmarkRun| {
            app.validate_run_static(run, RunRole::InitialPython)
                .map_err(|error| format!("{error:#}"))
        };
        let detected_error = validate(&detected).expect_err("detected single_turn must refuse");
        let explicit_error = validate(&explicit).expect_err("explicit single_turn must refuse");
        for error in [&detected_error, &explicit_error] {
            assert!(
                error.contains("dataset_format.user_centric_multi_turn.v1"),
                "missing registry constraint in {error}"
            );
            assert!(
                error.contains("single_turn"),
                "diagnostic must name the resolved format: {error}"
            );
        }
        assert_eq!(
            detected_error, explicit_error,
            "detected and explicit spellings must agree at static admission"
        );
    }

    fn authored_run(dataset: Value, transport: Value, runtime: Value) -> BenchmarkRun {
        serde_json::from_value(serde_json::json!({
            "benchmark_id": "run-1", "artifact_dir": "/tmp/not-created",
            "cfg": base_cfg(dataset, transport, runtime),
            "cli_command": null,
            "label": "",
            "random_seed": null,
            "planned_replay_traces": [],
            "sweep_id": null,
            "trial": 0,
            "variation": null,
            "variables": {},
        }))
        .unwrap_or_else(|error| panic!("build typed run: {error}"))
    }

    fn rt(workers: u32, worker_groups: u32) -> Value {
        serde_json::json!({"workers": workers, "workers_min": null, "worker_groups": worker_groups, "ui": "none"})
    }

    fn base_cfg(dataset: Value, transport: Value, runtime: Value) -> Value {
        serde_json::json!({
            "models": {"strategy": "round_robin", "items": [{"name": "model"}]},
            "endpoint": endpoint(),
            "tokenizer": {"name": "model", "revision": "main", "trust_remote_code": false, "apply_chat_template": false},
            "transport": transport, "runtime": runtime, "datasets": [dataset],
            "phases": [{"name": "profiling", "type": "concurrency", "concurrency": 1,
                "exclude_from_results": false, "seamless": false, "requests": 1}],
        })
    }

    fn endpoint() -> Value {
        serde_json::json!({
            "type": "chat", "urls": ["http://127.0.0.1:8000"], "url_strategy": "round_robin",
            "streaming": true, "per_chunk_usage": false, "polling_interval_seconds": 0.1,
            "proxy_from_env": false,
            "use_legacy_max_tokens": false, "use_server_token_count": false,
            "timeout_seconds": 21600.0, "connection_reuse": "pooled", "ssl_verify": true,
            "connection_limit": 2500, "keepalive_timeout": 300.0,
            "download_video_content": false, "extra": {}, "headers": {}, "http2": false,
            "wait_for_model_timeout": 0.0, "wait_for_model_interval": 5.0,
            "wait_for_model_mode": "inference"
        })
    }
}
