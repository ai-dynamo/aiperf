// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

/// Validate `run` against `profiles` over the built-in endpoint registry.
fn validate_profiles(run: &BenchmarkRun, profiles: &[ValidatedEndpointProfileV2]) -> Result<()> {
    let endpoints = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
    let indexes: BTreeMap<String, usize> = profiles
        .iter()
        .enumerate()
        .map(|(index, profile)| (profile.profile_id.clone(), index))
        .collect();
    validate_grpc_run(
        run,
        &EndpointProfileSet::new(profiles, &indexes, &endpoints),
    )
}
use super::*;
use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;
use std::collections::VecDeque;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;

use aiperf_core::clock::Clock;
use aiperf_core::clock::cancellation::RunCancellation;
use aiperf_core::config::model::config::BenchmarkConfig;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use bytes::Bytes;
use prost::Message;
use serde_json::Map;
use {
    aiperf_core::config::model::models::ModelItem,
    aiperf_core::config::model::models::ModelStrategy, aiperf_core::config::model::models::Models,
};
use {
    aiperf_core::endpoints::PreparedReadinessRequest, aiperf_core::endpoints::RawEndpointConfig,
    aiperf_core::endpoints::ReadinessMethod, aiperf_core::endpoints::ReadinessPolicy,
    aiperf_core::endpoints::ReadinessSuccess,
};
use {
    aiperf_core::grpc_protocols::GrpcHealthCheckRequest,
    aiperf_core::grpc_protocols::GrpcHealthCheckResponse,
    aiperf_core::grpc_protocols::GrpcHealthServingStatus,
};
use {aiperf_core::grpc_protocols::vllm::ModelInfo, aiperf_core::grpc_protocols::vllm::ServerInfo};

use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
use {
    crate::request::vllm_control::NativeVllmControlPreflightPlan,
    crate::request::vllm_control::VllmControlProbeExecutor,
    crate::request::vllm_control::VllmControlProbeRequest,
    crate::request::vllm_control::VllmControlProbeResponse,
};

struct AdvancingClock {
    now_ns: Cell<i64>,
}

impl AdvancingClock {
    fn new() -> Self {
        Self {
            now_ns: Cell::new(0),
        }
    }
}

impl Clock for AdvancingClock {
    fn now_ns(&self) -> i64 {
        self.now_ns.get()
    }

    fn sleep(self: Rc<Self>, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        self.now_ns
            .set(self.now_ns.get().saturating_add(duration_ns.max(0)));
        Box::pin(async {})
    }

    fn drive(
        self: std::rc::Rc<Self>,
        body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
    ) -> aiperf_core::clock::RunOutcome {
        aiperf_core::clock::drive_local(body)
    }
}

struct PendingSleepClock;

impl Clock for PendingSleepClock {
    fn now_ns(&self) -> i64 {
        0
    }

    fn sleep(self: Rc<Self>, _duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        Box::pin(std::future::pending())
    }

    fn drive(
        self: std::rc::Rc<Self>,
        body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
    ) -> aiperf_core::clock::RunOutcome {
        aiperf_core::clock::drive_local(body)
    }
}

#[derive(Debug)]
struct ScriptedVllmControl {
    responses: RefCell<VecDeque<VllmControlProbeResponse>>,
    requests: RefCell<Vec<VllmControlProbeRequest>>,
}

impl ScriptedVllmControl {
    fn new(responses: impl IntoIterator<Item = VllmControlProbeResponse>) -> Self {
        Self {
            responses: RefCell::new(responses.into_iter().collect()),
            requests: RefCell::new(Vec::new()),
        }
    }
}

#[async_trait::async_trait(?Send)]
impl VllmControlProbeExecutor for ScriptedVllmControl {
    async fn execute(&self, request: VllmControlProbeRequest) -> VllmControlProbeResponse {
        self.requests.borrow_mut().push(request);
        self.responses
            .borrow_mut()
            .pop_front()
            .unwrap_or_else(|| VllmControlProbeResponse::rpc_status(14))
    }
}

#[derive(Debug, Default)]
struct PendingVllmControl {
    requests: RefCell<Vec<VllmControlProbeRequest>>,
}

#[async_trait::async_trait(?Send)]
impl VllmControlProbeExecutor for PendingVllmControl {
    async fn execute(&self, request: VllmControlProbeRequest) -> VllmControlProbeResponse {
        self.requests.borrow_mut().push(request);
        std::future::pending().await
    }
}

fn vllm_profile(timeout_seconds: f64) -> ValidatedEndpointProfileV2 {
    ValidatedEndpointProfileV2 {
        profile_id: "default".into(),
        endpoint_id: EndpointId::new("vllm_grpc_generate").unwrap(),
        config: RawEndpointConfig {
            urls: vec!["grpc://vllm.example.test:50051".into()],
            streaming: true,
            wait_for_model_timeout: timeout_seconds,
            wait_for_model_interval: 1.0,
            wait_for_model_interval_set: timeout_seconds > 0.0,
            ..RawEndpointConfig::default()
        },
        connection_reuse: ConnectionReuseStrategy::Pooled,
        client: ClientConfig::default(),
        session_header: None,
    }
}

fn serving_health() -> VllmControlProbeResponse {
    VllmControlProbeResponse::success(Bytes::from(
        GrpcHealthCheckResponse {
            status: GrpcHealthServingStatus::Serving as i32,
        }
        .encode_to_vec(),
    ))
}

#[test]
fn grpc_requires_shared_uds_and_proxy_policy() {
    let default = ClientConfig {
        uds_path: Some("/tmp/aiperf-default.sock".into()),
        proxy: Some(aiperf_core::transport_sdk::proxy::ProxyConfig {
            host: "proxy.default.test".into(),
            port: 8443,
            auth_header: None,
        }),
        ..Default::default()
    };

    assert!(shares_grpc_dial_settings(&default, &default));

    let mut distinct_uds = default.clone();
    distinct_uds.uds_path = Some("/tmp/aiperf-secondary.sock".into());
    assert!(!shares_grpc_dial_settings(&default, &distinct_uds));

    let mut distinct_proxy = default.clone();
    distinct_proxy.proxy = Some(aiperf_core::transport_sdk::proxy::ProxyConfig {
        host: "proxy.secondary.test".into(),
        port: 8443,
        auth_header: None,
    });
    assert!(!shares_grpc_dial_settings(&default, &distinct_proxy));
}

#[test]
fn grpc_execution_enables_the_shared_readiness_driver() {
    assert!(GrpcNativeExecution::new().readiness_enabled());
}

#[test]
fn native_vllm_preflight_uses_only_ordered_health_and_control_rpcs() {
    let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
    let mut profile = vllm_profile(1.0);
    profile.config.urls.push(profile.config.urls[0].clone());
    let profiles = [profile];
    let models = ["fixture-model".to_owned()];
    let plan = NativeVllmControlPreflightPlan::prepare(&profiles, &registry, &models).unwrap();
    let executor = Rc::new(ScriptedVllmControl::new([
        serving_health(),
        serving_health(),
        VllmControlProbeResponse::success(Bytes::from(
            ModelInfo {
                model_id: "model-path".into(),
                served_model_name: "fixture-model".into(),
                served_model_aliases: vec!["fixture-alias".into()],
                supports_text_input: true,
                supports_token_ids_input: true,
                ..ModelInfo::default()
            }
            .encode_to_vec(),
        )),
        VllmControlProbeResponse::success(Bytes::from(ServerInfo::default().encode_to_vec())),
    ]));

    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(plan.wait(Rc::new(AdvancingClock::new()), executor.clone(), None))
        .unwrap();

    let requests = executor.requests.borrow();
    let paths = requests
        .iter()
        .map(|request| request.application().method().path())
        .collect::<Vec<_>>();
    assert_eq!(
        paths,
        [
            "/grpc.health.v1.Health/Check",
            "/grpc.health.v1.Health/Check",
            "/vllm.Control/GetModelInfo",
            "/vllm.Control/GetServerInfo",
        ]
    );

    let health_services = requests[..2]
        .iter()
        .map(|request| {
            GrpcHealthCheckRequest::decode(request.application().messages()[0].as_ref())
                .unwrap()
                .service
        })
        .collect::<Vec<_>>();
    assert_eq!(health_services, ["vllm.Inference", "vllm.Control"]);
}

#[test]
fn native_vllm_preflight_reports_model_mismatches_without_payloads() {
    let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
    let mut profile = vllm_profile(1.0);
    profile
        .config
        .headers
        .insert("authorization".into(), "Bearer metadata-secret".into());
    let profiles = [profile];
    let models = ["configured-secret-model".to_owned()];
    let plan = NativeVllmControlPreflightPlan::prepare(&profiles, &registry, &models).unwrap();
    let executor = Rc::new(ScriptedVllmControl::new([
        serving_health(),
        serving_health(),
        VllmControlProbeResponse::success(Bytes::from(
            ModelInfo {
                model_id: "hostile-secret-model".into(),
                served_model_name: "other-model".into(),
                served_model_aliases: vec!["payload-secret-alias".into()],
                supports_text_input: true,
                supports_token_ids_input: false,
                ..ModelInfo::default()
            }
            .encode_to_vec(),
        )),
    ]));

    let clock = Rc::new(AdvancingClock::new());
    let error = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(plan.wait(clock.clone(), executor.clone(), None))
        .unwrap_err();
    let diagnostic = format!("{error:#}");

    assert!(diagnostic.contains("GetModelInfo"), "{diagnostic}");
    assert!(diagnostic.contains("served-model identity"), "{diagnostic}");
    assert!(
        !diagnostic.contains("configured-secret-model"),
        "{diagnostic}"
    );
    assert!(!diagnostic.contains("hostile-secret-model"), "{diagnostic}");
    assert!(!diagnostic.contains("payload-secret-alias"), "{diagnostic}");
    assert!(!diagnostic.contains("metadata-secret"), "{diagnostic}");
    assert_eq!(clock.now_ns(), 1_000_000_000);
    assert_eq!(executor.requests.borrow().len(), 3);
    let debug = format!("{plan:?}");
    assert!(!debug.contains("configured-secret-model"), "{debug}");
    assert!(!debug.contains("metadata-secret"), "{debug}");
}

#[test]
fn native_vllm_preflight_requires_text_and_token_input_capabilities() {
    let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
    let profiles = [vllm_profile(1.0)];
    let models = ["fixture-model".to_owned()];
    let plan = NativeVllmControlPreflightPlan::prepare(&profiles, &registry, &models).unwrap();
    let executor = Rc::new(ScriptedVllmControl::new([
        serving_health(),
        serving_health(),
        VllmControlProbeResponse::success(Bytes::from(
            ModelInfo {
                served_model_name: "fixture-model".into(),
                supports_text_input: true,
                supports_token_ids_input: false,
                ..ModelInfo::default()
            }
            .encode_to_vec(),
        )),
    ]));

    let error = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(plan.wait(Rc::new(AdvancingClock::new()), executor, None))
        .unwrap_err();
    let diagnostic = format!("{error:#}");

    assert!(diagnostic.contains("GetModelInfo"), "{diagnostic}");
    assert!(
        diagnostic.contains("token-ID input capability"),
        "{diagnostic}"
    );
    assert!(!diagnostic.contains("fixture-model"), "{diagnostic}");
}

#[test]
fn positive_sglang_wait_for_model_timeout_is_valid_for_grpc() {
    let run = BenchmarkRun {
        benchmark_id: "grpc-readiness".into(),
        artifact_dir: PathBuf::from("/tmp/grpc-readiness"),
        cfg: BenchmarkConfig {
            models: Some(Models {
                strategy: ModelStrategy::RoundRobin,
                items: vec![ModelItem {
                    name: "model-a".into(),
                    weight: None,
                    ..Default::default()
                }],
            }),
            ..BenchmarkConfig::default()
        },
        cli_command: None,
        label: "grpc-readiness".into(),
        random_seed: None,
        planned_replay_traces: BTreeSet::new(),
        authored_corpus_bounds: None,
        sweep_id: None,
        trial: 0,
        variation: None,
        variables: Map::new(),
    };
    let profile = ValidatedEndpointProfileV2 {
        profile_id: "default".into(),
        endpoint_id: EndpointId::new("sglang_runtime_v1_generate").unwrap(),
        config: RawEndpointConfig {
            urls: vec!["grpc://sglang.example.test:50051".into()],
            streaming: true,
            wait_for_model_timeout: 10.0,
            wait_for_model_interval: 2.0,
            wait_for_model_interval_set: true,
            wait_for_model_mode_set: true,
            extra: serde_json::json!({"stream_output_mode": "incremental"})
                .as_object()
                .cloned(),
            ..RawEndpointConfig::default()
        },
        connection_reuse: ConnectionReuseStrategy::Pooled,
        client: ClientConfig::default(),
        session_header: None,
    };
    let profiles: Vec<_> = vec![profile];

    validate_profiles(&run, &profiles).unwrap();
}

#[test]
fn native_vllm_control_preflight_requires_configured_models() {
    let run = BenchmarkRun {
        benchmark_id: "grpc-readiness".into(),
        artifact_dir: PathBuf::from("/tmp/grpc-readiness"),
        cfg: BenchmarkConfig::default(),
        cli_command: None,
        label: "grpc-readiness".into(),
        random_seed: None,
        planned_replay_traces: BTreeSet::new(),
        authored_corpus_bounds: None,
        sweep_id: None,
        trial: 0,
        variation: None,
        variables: Map::new(),
    };
    let profiles: Vec<_> = vec![vllm_profile(1.0)];

    let error = validate_profiles(&run, &profiles)
        .expect_err("native vLLM preflight cannot validate a model-less run")
        .to_string();

    assert!(error.contains("run.cfg.models"), "{error}");
}

#[test]
fn zero_wait_for_model_timeout_disables_native_vllm_control_preflight() {
    let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
    let profiles = [vllm_profile(0.0)];
    let plan = NativeVllmControlPreflightPlan::prepare(
        &profiles,
        &registry,
        &["fixture-model".to_owned()],
    )
    .unwrap();
    let executor = Rc::new(ScriptedVllmControl::new([]));

    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(plan.wait(Rc::new(AdvancingClock::new()), executor.clone(), None))
        .unwrap();

    assert!(executor.requests.borrow().is_empty());
}

#[test]
fn native_vllm_control_preflight_rejects_unsupported_readiness_modes() {
    let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
    let mut profile = vllm_profile(1.0);
    profile.config.wait_for_model_mode = "models".into();
    profile.config.wait_for_model_mode_set = true;

    let error = NativeVllmControlPreflightPlan::prepare(
        &[profile],
        &registry,
        &["fixture-model".to_owned()],
    )
    .expect_err("native preflight must not silently ignore authored readiness mode")
    .to_string();

    assert!(error.contains("wait_for_model_mode"), "{error}");
    assert!(error.contains("models"), "{error}");
}

#[test]
fn native_vllm_control_preflight_cancels_an_in_flight_probe() {
    let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
    let profiles = [vllm_profile(1.0)];
    let plan = NativeVllmControlPreflightPlan::prepare(
        &profiles,
        &registry,
        &["fixture-model".to_owned()],
    )
    .unwrap();
    let executor = Rc::new(PendingVllmControl::default());
    let cancellation = RunCancellation::new();
    let trigger = cancellation.clone();

    let error = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let (result, ()) = futures::future::join(
                plan.wait(
                    Rc::new(AdvancingClock::new()),
                    executor.clone(),
                    Some(cancellation),
                ),
                async move { trigger.cancel() },
            )
            .await;
            result.unwrap_err()
        });

    assert!(error.to_string().contains("cancelled"), "{error:#}");
    assert_eq!(executor.requests.borrow().len(), 1);
}

#[test]
fn native_vllm_control_preflight_cancels_a_retry_sleep() {
    let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
    let profiles = [vllm_profile(1.0)];
    let plan = NativeVllmControlPreflightPlan::prepare(
        &profiles,
        &registry,
        &["fixture-model".to_owned()],
    )
    .unwrap();
    let executor = Rc::new(ScriptedVllmControl::new([
        VllmControlProbeResponse::rpc_status(14),
    ]));
    let cancellation = RunCancellation::new();
    let trigger = cancellation.clone();

    let error = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let (result, ()) = futures::future::join(
                plan.wait(
                    Rc::new(PendingSleepClock),
                    executor.clone(),
                    Some(cancellation),
                ),
                async move { trigger.cancel() },
            )
            .await;
            result.unwrap_err()
        });

    assert!(error.to_string().contains("cancelled"), "{error:#}");
    assert_eq!(executor.requests.borrow().len(), 1);
}

#[test]
fn grpc_readiness_requires_endpoint_owned_grpc_policy() {
    let endpoint_id = aiperf_core::registry::EndpointId::new("sglang_runtime_v1_generate").unwrap();
    let error = validate_grpc_readiness_policy(
        "default",
        &endpoint_id,
        ReadinessPolicy::Request(PreparedReadinessRequest {
            method: ReadinessMethod::Get,
            path: "/ready".into(),
            headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            body: None,
            success: ReadinessSuccess::SuccessfulStatus,
        }),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("gRPC readiness policy"), "{error}");
}
