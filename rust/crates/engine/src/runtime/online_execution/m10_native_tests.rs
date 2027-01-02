// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The native profile lowerer admits only dialects that consume token-only graphs.

use super::*;
use serde_json::json;

fn context(endpoint: &str) -> RunContext {
    RunContext::new(
        format!("blake3:{}", "a".repeat(64)),
        Arc::new(crate::runtime::extensions::AIPerfRegistry::builtin().unwrap()),
        crate::runtime::execution_factories::native_execution_factories(),
        Arc::new(
            aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver::new(),
        ),
        Arc::new(
            aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver::new(),
        ),
        Arc::new(aiperf_core::protocol::sidecar_input::PreparedSidecarInputs::default()),
        vec![
            aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
                profile_id: "default".into(),
                endpoint_id: aiperf_core::registry::registry_id::RegistryId::new(endpoint).unwrap(),
                config: aiperf_core::endpoints::RawEndpointConfig::default(),
                connection_reuse: Default::default(),
                client: Default::default(),
                session_header: None,
            },
        ],
    )
    .unwrap()
}

#[test]
fn native_m10_graphs_refuse_text_dialects_but_admit_token_native_endpoints() {
    for format in ["agentic_mooncake", "applied_compute_agentic"] {
        let records = if format == "agentic_mooncake" {
            json!([
                {"request_id":"parent","session_id":"parent","input_length":4,"output_length":1,"hash_ids":[42],"timestamp":0},
                {"request_id":"child","session_id":"child","input_length":4,"output_length":1,"hash_ids":[17],"timestamp":0,"wait_for":["parent"],"tool_wait_ms":3}
            ])
        } else {
            json!([{"num_turns":1,"input_prompt_length":4,"assistant_response_length":[1],"tool_call_output_length":[2],"tool_call_latency":[0.003],"final_assistant_response_length":1}])
        };
        let dataset = json!({"type":"file", "format":format, "records":records, "sampling":"sequential", "options":{}});
        let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
        run.random_seed = Some(7);
        run.cfg.datasets = Some(vec![serde_json::from_value(dataset.clone()).unwrap()]);
        let workload: GraphWorkloadConfigV2 = serde_json::from_value(json!({
            "worker_count":1, "tokenizer":{"name":"builtin"}, "dataset":dataset,
            "phases":[{"type":"concurrency","name":"profiling","kind":"profiling","exclude_from_results":false,"seamless":false,"concurrency":1,"requests":2}]
        })).unwrap();
        let resolver = NativeOnlineTokenizerSourceResolver::default();
        for endpoint in ["chat", "completions"] {
            let error = match lower_graph_with_published_corpus(
                &run,
                context(endpoint).lowering_context(),
                &workload,
                &resolver,
            ) {
                Ok(_) => panic!("native {endpoint} must refuse token-only {format}"),
                Err(error) => error,
            };
            assert!(
                error
                    .downcast_ref::<NativeAgenticEndpointUnsupported>()
                    .is_some(),
                "{error:#}"
            );
        }
        let mut mismatched_projection = run.clone();
        mismatched_projection.cfg.datasets = None;
        let error = match lower_graph_with_published_corpus(
            &mismatched_projection,
            context("chat").lowering_context(),
            &workload,
            &resolver,
        ) {
            Ok(_) => panic!("admission must inspect the actual workload source"),
            Err(error) => error,
        };
        assert!(
            error
                .downcast_ref::<NativeAgenticEndpointUnsupported>()
                .is_some()
        );
        let plan = lower_graph_with_published_corpus(
            &run,
            context("sglang_generate").lowering_context(),
            &workload,
            &resolver,
        )
        .unwrap();
        let NativeDatasetPlan::Graph(graph) = &plan.dataset else {
            panic!("graph plan")
        };
        assert_eq!(graph.input.metadata.node_count, 2);
    }
}
