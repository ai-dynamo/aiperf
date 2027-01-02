// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#[path = "integration/accuracy_cache_worker_roundtrip.rs"]
mod accuracy_cache_worker_roundtrip;
#[path = "integration/accuracy_worker_native_path.rs"]
mod accuracy_worker_native_path;
#[path = "integration/agentx_full_corpus_body_manifest.rs"]
mod agentx_full_corpus_body_manifest;
#[path = "integration/agentx_full_corpus_dataset_inventory.rs"]
mod agentx_full_corpus_dataset_inventory;
#[path = "integration/agentx_hf_live.rs"]
mod agentx_hf_live;
#[path = "integration/agentx_online_e2e.rs"]
mod agentx_online_e2e;
#[path = "integration/agentx_production_transport_e2e.rs"]
mod agentx_production_transport_e2e;
#[path = "integration/agentx_profile_metric_coverage.rs"]
mod agentx_profile_metric_coverage;
#[path = "integration/agentx_switch_e2e.rs"]
mod agentx_switch_e2e;
#[path = "integration/agentx_weka_reset_context_witness.rs"]
mod agentx_weka_reset_context_witness;
#[path = "integration/baseten_outcome_fidelity.rs"]
mod baseten_outcome_fidelity;
#[path = "integration/chat_capture.rs"]
mod chat_capture;
#[path = "integration/content_server_shutdown.rs"]
mod content_server_shutdown;
#[path = "integration/cross_package_reexports.rs"]
mod cross_package_reexports;
#[path = "integration/dataset_load_bench.rs"]
mod dataset_load_bench;
#[path = "integration/declaration_bundles.rs"]
mod declaration_bundles;
#[path = "integration/docker_tool_sandbox.rs"]
mod docker_tool_sandbox;
#[path = "integration/extensions_compile_time_extension.rs"]
mod extensions_compile_time_extension;
#[path = "integration/gamma_shape_validation.rs"]
mod gamma_shape_validation;
#[path = "integration/graph_agent_loop_seams.rs"]
mod graph_agent_loop_seams;

#[path = "integration/graph_error_compatibility.rs"]
mod graph_error_compatibility;

#[path = "integration/graph_request_materialization.rs"]
mod graph_request_materialization;
#[path = "integration/graph_trace_program_serde.rs"]
mod graph_trace_program_serde;
// `graph_transport_graph` reaches `aiperf_engine::graph::execution::integration_support`
// (gated on `test-support`) and `crate::graph_report_fixtures` (gated the same way
// below), so it must carry the same gate. Without it the target fails to build
// under the default feature set — `cargo check -p aiperf-engine --all-targets`
// reports E0432 on the ungated import — while CI's `--all-features` build hides it.
#[cfg(feature = "grpc")]
#[path = "integration/grpc_native_failure.rs"]
mod grpc_native_failure;
#[cfg(feature = "test-util")]
#[path = "integration/http_endpoint_native.rs"]
mod http_endpoint_native;
#[path = "integration/http_first_token_native.rs"]
mod http_first_token_native;
#[path = "integration/linear_memory_inventory.rs"]
mod linear_memory_inventory;
#[path = "integration/local_tool_sandbox.rs"]
mod local_tool_sandbox;
#[path = "integration/module_boundaries.rs"]
mod module_boundaries;
#[path = "integration/native_agent_request_reservation.rs"]
mod native_agent_request_reservation;
#[cfg(feature = "distributed")]
#[path = "integration/native_graph_controller_identity.rs"]
mod native_graph_controller_identity;
#[path = "integration/native_graph_determinism.rs"]
mod native_graph_determinism;
#[path = "support/native_graph_fixtures.rs"]
pub(crate) mod native_graph_fixtures;
#[cfg(all(feature = "distributed", feature = "test-util"))]
#[path = "integration/native_graph_handoff_identity.rs"]
mod native_graph_handoff_identity;
#[path = "integration/native_graph_workspaces.rs"]
mod native_graph_workspaces;
#[cfg(feature = "test-util")]
#[path = "integration/ordinary_scheduled_output_native.rs"]
mod ordinary_scheduled_output_native;
#[path = "integration/per_chunk_usage_config.rs"]
mod per_chunk_usage_config;
#[path = "integration/plugin_capture_plan.rs"]
mod plugin_capture_plan;
#[cfg(feature = "test-util")]
#[path = "integration/prefix_cache_propagation_native.rs"]
mod prefix_cache_propagation_native;
#[path = "integration/prepared_graph_execution_contract.rs"]
mod prepared_graph_execution_contract;
#[path = "integration/program_body_wire_equivalence.rs"]
mod program_body_wire_equivalence;
#[path = "integration/random_range.rs"]
mod random_range;

#[path = "integration/registry_validation.rs"]
mod registry_validation;
#[path = "integration/rng_reproducibility_canary.rs"]
mod rng_reproducibility_canary;
#[path = "integration/segment_error_contract.rs"]
mod segment_error_contract;
#[path = "integration/static_admission_rejections.rs"]
mod static_admission_rejections;

#[path = "integration/steady_state_window.rs"]
mod steady_state_window;
#[cfg(feature = "streaming")]
#[path = "integration/streaming_action_binding.rs"]
mod streaming_action_binding;
#[cfg(feature = "streaming")]
#[path = "integration/streaming_graph_lifecycle.rs"]
mod streaming_graph_lifecycle;
#[cfg(all(feature = "streaming", feature = "test-util"))]
#[path = "integration/streaming_issuer_deadline_native.rs"]
mod streaming_issuer_deadline_native;
#[cfg(feature = "streaming")]
#[path = "integration/streaming_memory_inventory.rs"]
mod streaming_memory_inventory;
#[path = "integration/streaming_pipeline_frontier.rs"]
mod streaming_pipeline_frontier;
#[cfg(feature = "streaming")]
#[path = "integration/streaming_production_conversation.rs"]
mod streaming_production_conversation;
#[cfg(feature = "streaming")]
#[path = "integration/streaming_protocol_v2.rs"]
mod streaming_protocol_v2;
#[cfg(feature = "streaming")]
#[path = "integration/streaming_registry.rs"]
mod streaming_registry;
#[cfg(feature = "streaming")]
#[path = "integration/streaming_shadow_operation.rs"]
mod streaming_shadow_operation;
#[path = "integration/timing_phase_orchestrator.rs"]
mod timing_phase_orchestrator;
#[path = "integration/timing_phase_runner.rs"]
mod timing_phase_runner;
#[path = "integration/tool_dispatch_fakes.rs"]
mod tool_dispatch_fakes;
#[path = "integration/warmup_budget.rs"]
mod warmup_budget;
#[path = "integration/websocket_transport_config.rs"]
mod websocket_transport_config;

#[path = "support/agentx_full_corpus.rs"]
mod agentx_full_corpus;

#[cfg(feature = "test-util")]
#[path = "support/ordinary_output_fixtures.rs"]
mod ordinary_output_fixtures;
#[cfg(feature = "streaming")]
#[path = "support/streaming_inventory.rs"]
mod streaming_inventory;

#[cfg(feature = "test-util")]
#[path = "integration/workers_native.rs"]
mod workers_native;

#[cfg(feature = "test-util")]
#[path = "integration/sharded_summary_native.rs"]
mod sharded_summary_native;
