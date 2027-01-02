// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use aiperf_core::model::exchange::catalog::ClockKind;
use aiperf_core::model::report::report_output::ReportPairRunFacts;
use aiperf_core::protocol::runner_v2::RunDiagnosticArtifactV2;

use serde::Deserialize;

use super::fixtures::endpoint_run;
use super::*;
use crate::runtime::extensions::AIPerfRegistryFactory;
use aiperf_core::endpoints::RawEndpointConfig;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::registry::registry_id::RegistryId as EndpointId;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_workloads::lowering::GraphWorkloadConfigV2;

/// Built-in workload ids in registration order.
///
/// `shadow_replay` is present exactly when the `streaming` feature compiles
/// its workload in, so the inventory assertions track the compiled set
/// rather than a hard-coded list that silently drifts per feature build.
fn expected_builtin_workloads() -> Vec<&'static str> {
    let mut ids = vec!["graph", "scheduled"];
    if cfg!(feature = "streaming") {
        ids.push("shadow_replay");
    }
    ids.sort_unstable();
    ids
}

static TRANSPORT: TransportDescriptor = TransportDescriptor {
    id: "acme_remote",
    description: "fixture remote placement",
    clock: ClockKind::Real,
    features: &["http"],
    url_schemes: &[],
};
static WORKLOAD: WorkloadDescriptor = WorkloadDescriptor {
    id: "acme_workload",
    description: "fixture workload",
};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TransportConfig {
    node: usize,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkloadConfig {
    message: String,
}

#[derive(Debug)]
struct Transport;

impl TransportFactory for Transport {
    fn descriptor(&self) -> &'static TransportDescriptor {
        &TRANSPORT
    }

    fn validate(
        &self,
        authored: &RawValue,
        _requirements: &WorkloadRequirements,
    ) -> Result<Box<dyn ValidatedTransportConfig>> {
        Ok(Box::new(serde_json::from_str::<TransportConfig>(
            authored.get(),
        )?))
    }
}

#[derive(Debug)]
struct Workload;

impl WorkloadFactory for Workload {
    fn descriptor(&self) -> &'static WorkloadDescriptor {
        &WORKLOAD
    }

    fn validate(&self, authored: &RawValue) -> Result<Box<dyn ValidatedWorkloadConfig>> {
        Ok(Box::new(serde_json::from_str::<WorkloadConfig>(
            authored.get(),
        )?))
    }

    fn requirements(&self, config: &dyn ValidatedWorkloadConfig) -> Result<WorkloadRequirements> {
        let config = config
            .as_any()
            .downcast_ref::<WorkloadConfig>()
            .ok_or_else(|| anyhow!("wrong workload config type"))?;
        ensure!(!config.message.is_empty(), "message cannot be empty");
        Ok(WorkloadRequirements {
            transport_features: BTreeSet::from(["http".to_owned()]),
            resources: crate::kernel::run_requirements::ResourceRequirementsV2::inference(),
        })
    }

    fn validate_run(
        &self,
        _run: &BenchmarkRun,
        _context: &RunContext,
        transport: &dyn ValidatedTransportConfig,
        workload: &dyn ValidatedWorkloadConfig,
        _transport_id: &str,
    ) -> Result<()> {
        let transport = transport
            .as_any()
            .downcast_ref::<TransportConfig>()
            .ok_or_else(|| anyhow!("wrong transport config type"))?;
        let workload = workload
            .as_any()
            .downcast_ref::<WorkloadConfig>()
            .ok_or_else(|| anyhow!("wrong workload config type"))?;
        ensure!(transport.node > 0, "node must be positive");
        ensure!(!workload.message.is_empty(), "message cannot be empty");
        Ok(())
    }

    fn prepare_with_context(
        &self,
        _run: &BenchmarkRun,
        _context: &RunContext,
        transport: Box<dyn ValidatedTransportConfig>,
        workload: Box<dyn ValidatedWorkloadConfig>,
        _transport_id: &str,
    ) -> Result<Box<dyn PreparedRunnerOperation>> {
        let node =
            crate::kernel::run_requirements::ValidatedTransportConfig::as_any(transport.as_ref())
                .downcast_ref::<TransportConfig>()
                .ok_or_else(|| anyhow!("wrong transport config type"))?
                .node;
        let message =
            crate::kernel::run_requirements::ValidatedWorkloadConfig::as_any(workload.as_ref())
                .downcast_ref::<WorkloadConfig>()
                .ok_or_else(|| anyhow!("wrong workload config type"))?
                .message
                .clone();
        Ok(Box::new(Operation { node, message }))
    }
}

#[derive(Debug)]
struct Operation {
    node: usize,
    message: String,
}

impl PreparedRunnerOperation for Operation {
    fn execute(
        self: Box<Self>,
        transaction: &mut dyn PreparedRunTransaction,
    ) -> Result<PreparedRunReceipt> {
        let committed = transaction.commit_authoritative(PreparedRunOutcome {
            native_report: NativeReport::new(
                &aiperf_core::model::metrics::AccumulatorSummary::new(),
                None,
            ),
            resolved_sessions: BTreeMap::new(),
            report_facts: ReportPairRunFacts::new(),
            recorded_replay_complete: None,
            run_metadata: BTreeMap::from([(
                "fixture".into(),
                format!("{}-{}", self.node, self.message),
            )]),
            report_commit: None,
            deferred_execution_failure: None,
        })?;
        transaction.finish(committed)
    }
}

fn registry() -> AIPerfRegistry {
    let mut registry = AIPerfRegistry::builtin().unwrap();
    registry.register_transport(Arc::new(Transport)).unwrap();
    registry.register_workload(Arc::new(Workload)).unwrap();
    registry
}

#[test]
fn deterministic_capability_inventory_comes_from_frozen_factories() {
    let registry = registry();
    assert_eq!(registry.transport_descriptors(), vec![&TRANSPORT]);
    assert_eq!(registry.workload_descriptors(), vec![&WORKLOAD]);
}

#[test]
fn run_context_retains_authored_endpoint_profile_order() {
    let profile = |profile_id: &str, endpoint_id: &str| ValidatedEndpointProfileV2 {
        profile_id: profile_id.to_owned(),
        endpoint_id: EndpointId::new(endpoint_id).unwrap(),
        config: RawEndpointConfig {
            urls: vec![format!("http://{profile_id}.example")],
            ..RawEndpointConfig::default()
        },
        connection_reuse: ConnectionReuseStrategy::default(),
        client: ClientConfig::default(),
        session_header: None,
    };
    let context = RunContext::new(
        format!("blake3:{}", "a".repeat(64)),
        Arc::new(AIPerfRegistry::builtin().unwrap()),
        crate::runtime::execution_factories::native_execution_factories(),
        Arc::new(
            aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver::new(),
        ),
        Arc::new(
            aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver::new(),
        ),
        Arc::new(aiperf_core::protocol::sidecar_input::PreparedSidecarInputs::default()),
        vec![
            profile("default", "chat"),
            profile("z-last", "messages"),
            profile("a-first", "chat"),
        ],
    )
    .unwrap();

    assert_eq!(
        context
            .endpoint_profiles()
            .map(|(profile_id, _)| profile_id)
            .collect::<Vec<_>>(),
        vec!["default", "z-last", "a-first"]
    );
    assert_eq!(
        context.endpoint_profile("a-first").unwrap().profile_id,
        "a-first"
    );
    let retained = context.endpoint_profiles_handle();
    assert!(std::ptr::eq(
        context.default_endpoint_profile().unwrap(),
        &retained[0]
    ));
    let run_metadata = context
        .report_run_metadata(format!("blake3:{}", "a".repeat(64)), "http", "graph")
        .unwrap();
    assert_eq!(
        run_metadata
            .endpoint_profiles
            .iter()
            .map(|profile| profile.profile_id.as_str())
            .collect::<Vec<_>>(),
        vec!["default", "z-last", "a-first"]
    );
}

#[test]
fn weka_graph_projection_resolves_warmup_without_mutating_authored_inventory() {
    let registry = crate::runtime::extensions::BuiltinAIPerfRegistryFactory
        .build()
        .unwrap();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("trace.json");
    std::fs::write(
        &path,
        serde_json::json!({"id":"s", "models":[], "block_size":64,
        "hash_id_scope":"local", "requests":[]})
        .to_string(),
    )
    .unwrap();
    let mut run = endpoint_run(serde_json::json!({}));
    run.cfg.datasets = Some(
        serde_json::from_value(serde_json::json!([{
            "type":"file", "path":path, "format":null,
            "sampling":"sequential", "options":{}
        }]))
        .unwrap(),
    );
    run.cfg.replay_engine = Some("graph".to_owned());
    run.cfg.phases.as_mut().unwrap()[0]
        .common
        .warmup_requests_per_lane = Some(2);
    let selection = registry.validate_selection_for_run(&run).unwrap();
    let workload = selection
        .workload
        .as_ref()
        .as_any()
        .downcast_ref::<GraphWorkloadConfigV2>()
        .unwrap();
    assert_eq!(workload.phases.len(), 2);
    assert!(workload.phases[0].common().is_warmup());
    assert_eq!(
        workload.phases[0].common().warmup_requests_per_lane,
        Some(2)
    );
    assert_eq!(workload.phases[1].common().requests, Some(1));
    assert_eq!(run.cfg.phases.as_ref().unwrap().len(), 1);
}

#[test]
fn static_selection_classifies_inline_records_across_every_builtin_bundle() {
    // This row matches DAG, core `multi_turn`, and public `sharegpt` formats.
    // Static selection and its test-support projection must see every bundle,
    // exactly as controller admission does, and name all ambiguous matches.
    let registry = crate::runtime::extensions::BuiltinAIPerfRegistryFactory
        .build()
        .unwrap();
    let mut run = endpoint_run(serde_json::json!({}));
    run.cfg.datasets = Some(
        serde_json::from_value(serde_json::json!([{
            "type":"file", "format":null, "sampling":"sequential", "options":{},
            "records":[{
                "session_id":"s",
                "turns":[{"text":"hi","messages":[{"role":"user","content":"hi"}]}],
                "conversations":[{"role":"user","content":"hi"}]
            }]
        }]))
        .unwrap(),
    );
    run.cfg.replay_engine = Some("graph".to_owned());
    for (seam, error) in [
        (
            "static selection",
            registry.validate_selection_for_run(&run).unwrap_err(),
        ),
        (
            "test-support projection",
            aiperf_workloads::input::execution_input::factory_workload_input(&run).unwrap_err(),
        ),
    ] {
        let message = format!("{error:#}");
        assert!(
            message.contains("multiple dataset loaders recognize")
                && message.contains("dag_jsonl")
                && message.contains("multi_turn")
                && message.contains("sharegpt"),
            "{seam} names the cross-bundle ambiguity: {message}"
        );
    }
}

#[test]
fn idle_gap_cap_accepts_scheduled_agentic_replay_consumer() {
    let registry = crate::runtime::extensions::BuiltinAIPerfRegistryFactory
        .build()
        .unwrap();
    let mut run = endpoint_run(serde_json::json!({}));
    run.cfg.datasets = Some(
        serde_json::from_value(serde_json::json!([{
            "type":"file", "path":"/tmp/mooncake.jsonl", "format":"mooncake_trace",
            "sampling":"sequential", "options":{}
        }]))
        .unwrap(),
    );
    run.cfg.system_idle_gap_cap_seconds = Some(10.0);
    run.cfg.phases.as_mut().expect("authored phases")[0]
        .common
        .timing_mode = Some("agentic_replay".to_string());
    aiperf_core::config::validate::validate(&run.cfg).unwrap();

    let selection = registry.validate_selection_for_run(&run).unwrap();
    assert_eq!(selection.workload_id(), "scheduled");
    selection.validate_resolved_replay_controls(&run).unwrap();

    run.cfg.phases.as_mut().expect("authored phases")[0]
        .common
        .timing_mode = Some("concurrency".to_string());
    let error = registry
        .validate_selection_for_run(&run)
        .expect_err("ordinary scheduled work has no idle-cap consumer")
        .to_string();
    assert!(error.contains("scheduled agentic_replay phase"), "{error}");
}

#[test]
fn idle_gap_cap_resolves_local_graph_files_before_selecting_consumer() {
    let registry = crate::runtime::extensions::BuiltinAIPerfRegistryFactory
        .build()
        .unwrap();
    let directory = tempfile::tempdir().unwrap();
    for (name, row) in [
        (
            "trace.json",
            serde_json::json!({"id":"s", "models":[], "block_size":64,
            "hash_id_scope":"local", "requests":[]}),
        ),
        (
            "dag.jsonl",
            serde_json::json!({"session_id":"s", "turns":[{"messages":[]}]}),
        ),
    ] {
        let path = directory.path().join(name);
        std::fs::write(&path, row.to_string()).unwrap();
        let mut run = endpoint_run(serde_json::json!({}));
        run.cfg.datasets = Some(
            serde_json::from_value(serde_json::json!([{
                "type":"file", "path":path, "format":null,
                "sampling":"sequential", "options":{}
            }]))
            .unwrap(),
        );
        run.cfg.system_idle_gap_cap_seconds = Some(0.0);
        aiperf_core::config::validate::validate(&run.cfg).unwrap();
        let selection = registry.validate_selection_for_run(&run).unwrap();
        assert_eq!(selection.workload_id(), "graph");
        selection.validate_resolved_replay_controls(&run).unwrap();
        let aiperf_core::config::model::dataset::Dataset::File(file) =
            &run.cfg.datasets.as_ref().unwrap()[0]
        else {
            panic!("file dataset")
        };
        assert!(
            file.format.is_none(),
            "selection must not mutate authored input"
        );
    }
}

#[test]
fn idle_gap_cap_rejects_inspected_non_graph_and_defers_unavailable_file() {
    let registry = crate::runtime::extensions::BuiltinAIPerfRegistryFactory
        .build()
        .unwrap();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("ordinary.jsonl");
    std::fs::write(&path, "{\"text\":\"hello\"}\n").unwrap();
    let mut run = endpoint_run(serde_json::json!({}));
    run.cfg.datasets = Some(
        serde_json::from_value(serde_json::json!([{
            "type":"file", "path":path, "format":null,
            "sampling":"sequential", "options":{}
        }]))
        .unwrap(),
    );
    run.cfg.system_idle_gap_cap_seconds = Some(10.0);
    aiperf_core::config::validate::validate(&run.cfg).unwrap();
    let error = registry
        .validate_selection_for_run(&run)
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains("requires a resolved graph replay dataset"),
        "{error}"
    );

    let aiperf_core::config::model::dataset::Dataset::File(file) =
        &mut run.cfg.datasets.as_mut().unwrap()[0]
    else {
        panic!("file dataset")
    };
    file.path = Some(
        directory
            .path()
            .join("not-landed.json")
            .to_string_lossy()
            .into_owned(),
    );
    let selection = registry.validate_selection_for_run(&run).unwrap();
    assert_eq!(selection.workload_id(), "scheduled");
    assert!(
        selection.validate_resolved_replay_controls(&run).is_err(),
        "pending source admission cannot authorize execution without a cap consumer"
    );
}

#[test]
fn endpoint_control_transport_timeout_is_positive_and_never_inert() {
    let factory = OnlineHttpTransportFactoryV2;
    let control_requirements = WorkloadRequirements {
        transport_features: BTreeSet::from(["endpoint_control_http".to_owned()]),
        resources: crate::kernel::run_requirements::ResourceRequirementsV2::inference(),
    };
    let valid = RawValue::from_string(
        serde_json::json!({"client": {"connect_timeout_ns": 50_000_000_i64}}).to_string(),
    )
    .unwrap();
    assert!(factory.validate(&valid, &control_requirements).is_ok());

    let invalid =
        RawValue::from_string(serde_json::json!({"client": {"connect_timeout_ns": 0}}).to_string())
            .unwrap();
    assert!(factory.validate(&invalid, &control_requirements).is_err());

    let ordinary_requirements = WorkloadRequirements {
        resources: crate::kernel::run_requirements::ResourceRequirementsV2::inference(),
        ..Default::default()
    };
    let inert = RawValue::from_string(
        serde_json::json!({"client": {"connect_timeout_ns": 50_000_000_i64}}).to_string(),
    )
    .unwrap();
    assert!(factory.validate(&inert, &ordinary_requirements).is_err());
}

#[test]
fn builtin_inventory_does_not_claim_protocol_v1_or_library_only_execution() {
    let registry = crate::runtime::extensions::BuiltinAIPerfRegistryFactory
        .build()
        .unwrap();
    // Transports are exactly the components the composition-root extension
    // list registered; each feature gate flips its transport into or out of
    // the expected set (the registry returns them in sorted ID order).
    // `http`, the always-built `dry_run` fake leaf, and the `sagemaker`
    // overlay transport are unconditional; the rest flip with
    // their Cargo feature.
    let mut expected_transports = vec!["http", "sagemaker", "dry_run"];
    #[cfg(feature = "grpc")]
    expected_transports.push("grpc");
    #[cfg(feature = "websocket")]
    expected_transports.push("websocket");
    expected_transports.sort_unstable();
    assert_eq!(
        registry
            .transport_descriptors()
            .into_iter()
            .map(|descriptor| descriptor.id)
            .collect::<Vec<_>>(),
        expected_transports
    );
    // Workloads and transports are two independent registries; there is no
    // pair/cross-product inventory. Any registered workload runs over any
    // registered transport (grpc + graph included), with transport-specific
    // execution resolved inside the workload's prepare.
    let expected_workloads = expected_builtin_workloads();
    assert_eq!(
        registry
            .workload_descriptors()
            .into_iter()
            .map(|descriptor| descriptor.id)
            .collect::<Vec<_>>(),
        expected_workloads
    );
}

#[test]
fn builtin_transports_use_core_descriptors_in_id_order() {
    let registry = crate::runtime::extensions::BuiltinAIPerfRegistryFactory
        .build()
        .unwrap();
    let expected = [
        &DRY_RUN_TRANSPORT_DESCRIPTOR,
        #[cfg(feature = "grpc")]
        &ONLINE_GRPC_TRANSPORT_DESCRIPTOR,
        &ONLINE_HTTP_TRANSPORT_DESCRIPTOR,
        &SAGEMAKER_TRANSPORT_DESCRIPTOR,
        #[cfg(feature = "websocket")]
        &WEBSOCKET_TRANSPORT_DESCRIPTOR,
    ];
    let actual = registry.transport_descriptors();
    assert_eq!(actual, expected);
    for (actual, expected) in actual.into_iter().zip(expected) {
        assert!(
            std::ptr::eq(actual, expected),
            "transport {:?} must use the shared core descriptor",
            expected.id
        );
    }
}

/// `transport_for_url` resolves a URL's scheme against the registered
/// transports' declared `url_schemes` metadata.
///
/// This is the oracle's `detect_transport_from_url`
/// (`src/aiperf/workers/inference_client.py:29-54` @ 62510dc2b).
/// The pinned oracle registers only `http`/`https`, so its scan has one
/// outcome; native additionally ships `grpc` and `websocket`, whose
/// descriptors declare `grpc`/`grpcs` and `ws`/`wss`. The scheme extraction
/// reproduces the oracle's `urlparse` handling, and an undeclared scheme is
/// the oracle's `No transport found for URL scheme ...` error.
#[test]
fn transport_for_url_resolves_the_declared_scheme_metadata() {
    let registry = crate::runtime::extensions::BuiltinAIPerfRegistryFactory
        .build()
        .unwrap();

    for (url, expected) in [
        ("http://api.example.com:8000", "http"),
        ("https://api.example.com:8443", "http"),
        ("HTTP://api.example.com", "http"),
        // The oracle re-reads a value with no authority as http: a
        // scheme-without-authority value, a special scheme without `//`, an
        // empty authority, and no scheme at all all resolve to `http`.
        ("api.example.com:8000", "http"),
        ("localhost", "http"),
        ("", "http"),
        ("/path/to/file.sock", "http"),
        ("http://", "http"),
        ("ws:127.0.0.1:8080", "http"),
        ("unix:///path.sock", "http"),
        ("data:text/plain,x", "http"),
    ] {
        assert_eq!(registry.transport_for_url(url).unwrap(), expected, "{url}");
    }

    #[cfg(feature = "grpc")]
    for url in [
        "grpc://host:50051",
        "grpcs://host:50051",
        // A non-empty authority keeps the scheme even with an empty host.
        "grpc://:50051",
    ] {
        assert_eq!(registry.transport_for_url(url).unwrap(), "grpc", "{url}");
    }
    #[cfg(feature = "websocket")]
    for url in ["ws://host:8080", "wss://host:8443"] {
        assert_eq!(
            registry.transport_for_url(url).unwrap(),
            "websocket",
            "{url}"
        );
    }

    // `sagemaker` declares no scheme, so it is never selected here; a scheme
    // no transport declares is the oracle's error. The tab case pins the
    // oracle's pre-parse normalization (tabs, CR and LF are removed), which is
    // what makes `f\ttp://host` the `ftp` scheme rather than an invalid one.
    for url in [
        "ftp://files.example.com",
        "unknown://api.example.com",
        "f\ttp://files.example.com",
    ] {
        let error = registry
            .transport_for_url(url)
            .expect_err("an undeclared scheme must be refused");
        assert!(
            error
                .to_string()
                .contains("No transport found for URL scheme"),
            "{url}: {error}"
        );
    }
    assert!(
        registry
            .transport_for_url("https://runtime.sagemaker.us-east-1.amazonaws.com")
            .is_ok_and(|id| id == "http"),
        "the sagemaker overlay is never URL-selected"
    );
}

/// The refusal keeps the oracle's message shape but never echoes endpoint
/// credentials: an endpoint URL is a supported carrier for userinfo and for
/// sensitive query parameters.
#[test]
fn transport_for_url_redacts_endpoint_credentials() {
    let registry = crate::runtime::extensions::BuiltinAIPerfRegistryFactory
        .build()
        .unwrap();
    let error = registry
        .transport_for_url("ftp://user:sk-USERINFO@host:21/path?api_key=sk-QUERY")
        .expect_err("an undeclared scheme must be refused")
        .to_string();
    assert!(
        error.contains("No transport found for URL scheme 'ftp'"),
        "{error}"
    );
    assert!(!error.contains("sk-USERINFO"), "userinfo leaked: {error}");
    assert!(!error.contains("sk-QUERY"), "query secret leaked: {error}");
}

#[test]
fn capabilities_catalog_auto_derives_from_the_registered_component_set() {
    let registry = crate::runtime::extensions::BuiltinAIPerfRegistryFactory
        .build()
        .unwrap();
    let catalog = registry.catalog();

    // Transports are exactly the components the composition-root extension
    // list registered; gating an extension out drops its transport from the
    // catalog with no separate bookkeeping (grpc/websocket flip the set).
    // `http`, the always-built `dry_run` fake leaf, and the `sagemaker`
    // overlay transport are unconditional; the rest flip with
    // their Cargo feature.
    let mut expected_transports = vec!["http", "sagemaker", "dry_run"];
    #[cfg(feature = "grpc")]
    expected_transports.push("grpc");
    #[cfg(feature = "websocket")]
    expected_transports.push("websocket");
    expected_transports.sort_unstable();
    assert_eq!(
        catalog
            .transport
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        expected_transports
    );
    let dry_run = registry
        .transport_descriptors()
        .into_iter()
        .find(|descriptor| descriptor.id == "dry_run")
        .expect("dry-run transport is registered");
    assert_eq!(dry_run.clock, ClockKind::Sim);
    assert!(dry_run.url_schemes.is_empty());
    assert_eq!(
        catalog.transport["dry_run"].metadata["url_schemes"],
        serde_json::json!([])
    );
    assert_eq!(
        catalog.transport["http"].metadata["url_schemes"],
        serde_json::json!(["http", "https"])
    );
    #[cfg(feature = "grpc")]
    assert_eq!(
        catalog.transport["grpc"].metadata["url_schemes"],
        serde_json::json!(["grpc", "grpcs"])
    );
    #[cfg(feature = "websocket")]
    assert_eq!(
        catalog.transport["websocket"].metadata["url_schemes"],
        serde_json::json!(["ws", "wss"])
    );

    // The endpoint catalog is a pure projection of the frozen endpoint
    // registry: the catalog keys equal the registry's descriptor IDs one
    // for one, so a gated-out endpoint dialect vanishes automatically.
    let mut registry_endpoint_ids = registry
        .endpoints()
        .descriptors()
        .map(|descriptor| descriptor.id.to_owned())
        .collect::<Vec<_>>();
    registry_endpoint_ids.sort();
    assert_eq!(
        catalog.endpoint.keys().cloned().collect::<Vec<_>>(),
        registry_endpoint_ids
    );
    // Spot-check that the built-in dialect families are all present,
    // including the gRPC-served Riva endpoints and the KServe factories.
    for expected in [
        "chat",
        "messages",
        "vllm_generate",
        "riva_asr",
        "kserve_v2_infer",
    ] {
        assert!(
            catalog.endpoint.contains_key(expected),
            "missing endpoint {expected:?} in {:?}",
            catalog.endpoint.keys().collect::<Vec<_>>()
        );
    }

    // Workloads are not part of the plugins.yaml-shaped catalog document,
    // but they auto-derive from the same registry for internal inventory.
    assert_eq!(
        registry
            .workload_descriptors()
            .into_iter()
            .map(|descriptor| descriptor.id)
            .collect::<Vec<_>>(),
        expected_builtin_workloads()
    );

    // The stock build registers only built-in extensions, whose names are
    // deliberately not recorded, so the native report's third-party
    // extension metadata stays empty.
    assert_eq!(registry.extension_names().count(), 0);
}

#[test]
fn builtin_factory_inputs_fail_closed_at_typed_run_decode() {
    let mut value = serde_json::to_value(endpoint_run(serde_json::json!({})))
        .expect("serialize typed endpoint run");
    value["cfg"]["unknown"] = serde_json::json!(true);
    let error = serde_json::from_value::<BenchmarkRun>(value)
        .expect_err("unknown typed config field must fail")
        .to_string();
    assert!(error.contains("unknown field `unknown`"), "{error}");
}

#[test]
fn deferred_execution_failure_is_bounded_redacted_and_utf8_safe() {
    let error = anyhow::anyhow!(
        "refused https://user:password@example.test?api_key=secret {}",
        "🦀".repeat(4096)
    );
    let mut failure = crate::kernel::prepared_run::DeferredExecutionFailure::new(&error);
    assert!(failure.message.starts_with("refused "));
    assert!(!failure.message.contains("password"));
    assert!(!failure.message.contains("secret"));
    assert!(failure.message.len() <= 4096);
    assert!(failure.message.ends_with("..."));
    let first = failure.message.clone();
    failure.sanitize();
    assert_eq!(failure.message, first);
    let primary = crate::kernel::prepared_run::DeferredExecutionFailure::new(&anyhow::anyhow!(
        "execution refused"
    ));
    let combined = primary.with_secondary(anyhow::Error::new(
        aiperf_core::clock::cancellation::RunCancellationError("cleanup cancelled"),
    ));
    assert!(
        combined
            .downcast_ref::<DeferredExecutionFailure>()
            .is_some()
    );
    assert!(
        !combined
            .chain()
            .any(|cause| { cause.is::<aiperf_core::clock::cancellation::RunCancellationError>() })
    );
    assert!(combined.to_string().starts_with("execution refused"));
    assert!(combined.to_string().contains("cleanup cancelled"));
    let combined = failure.with_secondary(error);
    let combined = combined.downcast_ref::<DeferredExecutionFailure>().unwrap();
    assert!(combined.message.len() <= 4096);
    assert!(combined.message.ends_with("..."));
    assert!(!combined.message.contains("password"));
    assert!(!combined.message.contains("secret"));
    assert!(combined.message.is_char_boundary(combined.message.len()));
    assert!(
        combined
            .message
            .contains(crate::kernel::prepared_run::DeferredExecutionFailure::SECONDARY_MARKER)
    );

    let maximal = crate::kernel::prepared_run::DeferredExecutionFailure::new(&anyhow::anyhow!(
        "primary_unique {}",
        "p".repeat(4096)
    ));
    assert_eq!(
        maximal.message.len(),
        4096,
        "exercise an already full primary"
    );
    for secondary in [
        anyhow::anyhow!("secondary_unique raw writer blocked"),
        anyhow::Error::new(aiperf_core::clock::cancellation::RunCancellationError(
            "secondary_unique raw writer blocked",
        )),
    ] {
        let combined = maximal.with_secondary(secondary);
        let failure = combined.downcast_ref::<DeferredExecutionFailure>().unwrap();
        let (primary, secondary) = failure
            .message
            .split_once(crate::kernel::prepared_run::DeferredExecutionFailure::SECONDARY_MARKER)
            .expect("the complete trusted secondary marker survives a full primary");
        assert!(primary.starts_with("primary_unique "));
        assert!(primary.ends_with("..."));
        assert_eq!(secondary, "secondary_unique raw writer blocked");
        assert!(failure.message.len() <= 4096);
        assert!(
            !combined.chain().any(|cause| {
                cause.is::<aiperf_core::clock::cancellation::RunCancellationError>()
            })
        );
    }

    let primary = DeferredExecutionFailure {
        message: format!(
            "primary_utf8 https://user:primary-password@example.test?api_key=primary-key {}",
            "🦀".repeat(4096),
        ),
    };
    let combined = primary.with_secondary(anyhow::anyhow!(
        "secondary_utf8 https://user:secondary-password@example.test?api_key=secondary-key {}",
        "🦀".repeat(4096),
    ));
    let combined = combined.downcast_ref::<DeferredExecutionFailure>().unwrap();
    let (primary, secondary) = combined
        .message
        .split_once(crate::kernel::prepared_run::DeferredExecutionFailure::SECONDARY_MARKER)
        .unwrap();
    assert!(primary.starts_with("primary_utf8 ") && primary.ends_with("..."));
    assert!(secondary.starts_with("secondary_utf8 ") && secondary.ends_with("..."));
    assert!(secondary.len() <= 1024);
    assert!(combined.message.len() <= 4096);
    assert!(combined.message.is_char_boundary(combined.message.len()));
    for credential in [
        "primary-password",
        "primary-key",
        "secondary-password",
        "secondary-key",
    ] {
        assert!(!combined.message.contains(credential));
    }
}

#[test]
fn prepared_failure_accepts_only_safe_non_report_diagnostics() {
    let artifact = RunDiagnosticArtifactV2 {
        kind: "archive_failure_diagnostic".to_owned(),
        relative_path: "archive-failure-diagnostic.json".into(),
        content_hash: format!("blake3:{}", "a".repeat(64)),
    };
    let failure = aiperf_workloads::prepared_run::PreparedRunFailure::reporting(
        "archive_failed",
        "archive failed",
    )
    .unwrap()
    .with_diagnostic_artifacts(vec![artifact.clone()])
    .unwrap();
    assert_eq!(failure.diagnostic_artifacts, vec![artifact]);

    for invalid in [
        RunDiagnosticArtifactV2 {
            kind: "ArchiveFailure".to_owned(),
            relative_path: "diagnostic.json".into(),
            content_hash: format!("blake3:{}", "a".repeat(64)),
        },
        RunDiagnosticArtifactV2 {
            kind: "archive_failure".to_owned(),
            relative_path: "../diagnostic.json".into(),
            content_hash: format!("blake3:{}", "a".repeat(64)),
        },
        RunDiagnosticArtifactV2 {
            kind: "archive_failure".to_owned(),
            relative_path: "aiperf-v2.json".into(),
            content_hash: format!("blake3:{}", "a".repeat(64)),
        },
        // The report's name is stem-derived, so the guard cannot match the
        // default literal alone: a stemmed report would otherwise be
        // shadowable by a diagnostic artifact.
        RunDiagnosticArtifactV2 {
            kind: "archive_failure".to_owned(),
            relative_path: "sweep-e2e_aiperf-v2.json".into(),
            content_hash: format!("blake3:{}", "a".repeat(64)),
        },
        RunDiagnosticArtifactV2 {
            kind: "archive_failure".to_owned(),
            relative_path: "nested/sweep-e2e_aiperf-v2.json".into(),
            content_hash: format!("blake3:{}", "a".repeat(64)),
        },
        RunDiagnosticArtifactV2 {
            kind: "archive_failure".to_owned(),
            relative_path: "diagnostic.json".into(),
            content_hash: "sha256:wrong".to_owned(),
        },
    ] {
        assert!(
            aiperf_workloads::prepared_run::PreparedRunFailure::reporting(
                "archive_failed",
                "archive failed"
            )
            .unwrap()
            .with_diagnostic_artifacts(vec![invalid])
            .is_err()
        );
    }
}

#[test]
fn validate_rejects_negative_latency() {
    let factory = DryRunTransportFactoryV2;
    let bad =
        serde_json::value::to_raw_value(&serde_json::json!({"itl_ms": -1.0})).expect("raw value");
    assert!(
        factory
            .validate(
                &bad,
                &crate::kernel::run_requirements::WorkloadRequirements::default()
            )
            .is_err(),
        "negative itl_ms must be rejected"
    );
    let good = serde_json::value::to_raw_value(&serde_json::json!({})).expect("raw value");
    assert!(
        factory
            .validate(
                &good,
                &crate::kernel::run_requirements::WorkloadRequirements::default()
            )
            .is_ok(),
        "empty dry_run config must validate with defaults"
    );
}

/// Whole-`Value` reference for the admitted input domain; the expected
/// divergences below document why callers must validate the whole text first.
fn legacy_raw_object_type(raw: &RawValue, label: &str) -> Result<Option<String>> {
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

fn raw_value(text: &str) -> Box<RawValue> {
    RawValue::from_string(text.to_owned()).expect("test input is valid JSON")
}

#[test]
fn reserved_wrapper_premise_matches_a_real_raw_value_roundtrip() {
    let raw = raw_value(r#"{"type":"file"}"#);
    let roundtrip = serde_json::to_value(&raw).expect("RawValue to Value");
    assert_eq!(roundtrip, serde_json::json!({"type": "file"}));
    let wrapper = serde_json::json!({(RAW_VALUE_TOKEN): raw.get()}).to_string();
    let unwrapped: Value = serde_json::from_str(&wrapper).expect("reserved wrapper");
    // A private-token rename must fail this premise, not silently make both
    // probes agree on a now-ordinary literal wrapper object.
    assert_eq!(unwrapped, roundtrip);
    let authored = raw_value(&wrapper);
    assert_eq!(
        raw_object_type(&authored, "workload dataset").unwrap(),
        Some("file".to_owned())
    );
}

#[test]
fn streaming_object_probe_requires_prior_whole_value_validation() {
    let too_deep = format!(
        r#"{{"type":"file","ignored":{}0{}}}"#,
        "[".repeat(160),
        "]".repeat(160)
    );
    for text in [
        r#"{"type":"file","ignored":{"$serde_json::private::RawValue":"not json"}}"#,
        r#"{"type":"file","ignored":1e400}"#,
        too_deep.as_str(),
    ] {
        let authored = raw_value(text);
        assert!(
            legacy_raw_object_type(&authored, "workload dataset").is_err(),
            "whole-Value gate must reject {text}"
        );
        assert_eq!(
            raw_object_type(&authored, "workload dataset").unwrap(),
            Some("file".to_owned()),
            "the probe deliberately skips non-type values"
        );
    }
}

#[test]
fn streaming_object_probe_matches_the_value_view() {
    for text in [
        r#"{"type":"file"}"#,
        r#"{"type":""}"#,
        r#"{"type":"   "}"#,
        r#"{"type":1}"#,
        r#"{"type":null}"#,
        r#"{"format":"custom"}"#,
        r#"{}"#,
        r#"[]"#,
        r#"[{"type":"file"}]"#,
        r#""file""#,
        r#"null"#,
        r#"1"#,
        r#"1.5"#,
        r#"true"#,
        r#"{"a":1,"type":"file"}"#,
        r#"{"type":"a","type":"b"}"#,
        r#"{"type":"a","type":1}"#,
        r#"{"type":1,"type":"b"}"#,
        r#"{"a":{"b":[1,2,{"c":null}]},"type":"file"}"#,
        // Reserved RawValue wrapper: the Value visitor unwraps it.
        r#"{"$serde_json::private::RawValue":"{\"type\":\"file\"}"}"#,
        r#"{"$serde_json::private::RawValue":"{\"format\":\"custom\"}"}"#,
        r#"{"$serde_json::private::RawValue":"[]"}"#,
        r#"{"$serde_json::private::RawValue":1}"#,
        r#"{"$serde_json::private::RawValue":"{\"type\":\"file\"}","extra":1}"#,
        // A reserved token nested in the `type` value is unwrapped too.
        r#"{"type":{"$serde_json::private::RawValue":"\"file\""}}"#,
    ] {
        let authored = raw_value(text);
        let streamed = raw_object_type(&authored, "workload dataset");
        let reference = legacy_raw_object_type(&authored, "workload dataset");
        match (streamed, reference) {
            (Ok(streamed), Ok(reference)) => {
                assert_eq!(streamed, reference, "value mismatch for {text}");
            }
            (Err(streamed), Err(reference)) => {
                assert_eq!(
                    streamed.to_string(),
                    reference.to_string(),
                    "error mismatch for {text}"
                );
            }
            (streamed, reference) => {
                panic!("outcome mismatch for {text}: streamed={streamed:?} reference={reference:?}")
            }
        }
    }
}
