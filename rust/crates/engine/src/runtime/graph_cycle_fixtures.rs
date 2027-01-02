// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Graph workload and run-context fixtures for the cyclic-graph rejection proofs.

use aiperf_core::endpoints::RawEndpointConfig;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::registry::registry_id::RegistryId;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_workloads::input::graph_input::graph_cycle_test_support::CyclicResolver;
use std::sync::Arc;

pub fn workload() -> aiperf_workloads::lowering::GraphWorkloadConfigV2 {
    serde_json::from_value(serde_json::json!({
        "worker_count": 1,
        "dataset": {"format": "custom"},
        "tokenizer": {"name": "builtin"},
        "phases": []
    }))
    .expect("minimal graph workload fixture")
}

pub fn context() -> crate::runtime::registry::RunContext {
    crate::runtime::registry::RunContext::new(
        format!("blake3:{}", "a".repeat(64)),
        Arc::new(crate::runtime::extensions::AIPerfRegistry::builtin().expect("builtin registry")),
        crate::runtime::execution_factories::native_execution_factories(),
        Arc::new(CyclicResolver),
        Arc::new(
            aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver::new(),
        ),
        Arc::new(aiperf_core::protocol::sidecar_input::PreparedSidecarInputs::default()),
        vec![
            aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
                profile_id: "default".into(),
                endpoint_id: RegistryId::new("chat").expect("chat endpoint"),
                config: RawEndpointConfig {
                    urls: vec!["http://127.0.0.1:9".into()],
                    ..RawEndpointConfig::default()
                },
                connection_reuse: ConnectionReuseStrategy::default(),
                client: ClientConfig::default(),
                session_header: None,
            },
        ],
    )
    .expect("graph cycle run context")
}
