// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

#[path = "support/mock_hub_fixture.rs"]
mod mock_hub_fixture;

#[path = "integration/mock_hub_shutdown.rs"]
mod mock_hub_shutdown;

// The shared `kube_deployment` fixtures and the Kubernetes eval suites name the
// folded module through `crate::kube::deployment`, as the library's own tests do.
#[cfg(feature = "eval-kubernetes")]
use aiperf::kube;

// Only the eval dataset suites build fixture repositories.
#[cfg(feature = "eval")]
use aiperf_test_support::git_fixture;

#[cfg(unix)]
#[path = "support/adaptive_fixture.rs"]
mod adaptive_fixture;
#[path = "integration/agent_retry_schema.rs"]
mod agent_retry_schema;
#[path = "integration/ambient_proxy_policy.rs"]
mod ambient_proxy_policy;
#[path = "integration/analyze_trace.rs"]
mod analyze_trace;
#[path = "integration/api_server_env.rs"]
mod api_server_env;
#[path = "integration/build_git.rs"]
mod build_git;
#[path = "integration/build_identity.rs"]
mod build_identity;
#[path = "integration/cache_pressure_warmup_stdio_e2e.rs"]
mod cache_pressure_warmup_stdio_e2e;
#[cfg(feature = "test-util")]
#[path = "integration/chat_native.rs"]
mod chat_native;
// The recorded grammar fixture includes the `kube` benchmark and `kube eval` surfaces.
#[cfg(feature = "eval-kubernetes")]
#[path = "integration/clap_surface_grammar.rs"]
mod clap_surface_grammar;
#[path = "integration/cli_epipe.rs"]
mod cli_epipe;
#[path = "integration/cli_help_surface.rs"]
mod cli_help_surface;
#[path = "integration/cli_surface_goldens.rs"]
mod cli_surface_goldens;
#[path = "integration/compare.rs"]
mod compare;
#[path = "integration/compare_color.rs"]
mod compare_color;
#[path = "integration/config_authoring_wave.rs"]
mod config_authoring_wave;
#[path = "integration/config_cli_policy.rs"]
mod config_cli_policy;
#[path = "integration/config_expand_seed.rs"]
mod config_expand_seed;
#[path = "integration/config_schema_codegen.rs"]
mod config_schema_codegen;
#[path = "integration/config_validate.rs"]
mod config_validate;
#[path = "integration/config_wire_declaration_coverage.rs"]
mod config_wire_declaration_coverage;
#[path = "integration/connect_retry_domain.rs"]
mod connect_retry_domain;
#[cfg(all(feature = "test-util", target_os = "linux"))]
#[path = "integration/console_sinks.rs"]
mod console_sinks;
#[cfg(feature = "test-util")]
#[path = "integration/controller_poisoned_lifecycle.rs"]
mod controller_poisoned_lifecycle;
#[path = "integration/controller_run_carrier_errors.rs"]
mod controller_run_carrier_errors;
#[path = "integration/dataset_cache_archive_e2e.rs"]
mod dataset_cache_archive_e2e;
#[path = "integration/dataset_gate4.rs"]
mod dataset_gate4;
#[path = "integration/dataset_sampling_strategy_refusal.rs"]
mod dataset_sampling_strategy_refusal;
#[path = "integration/declaration_retention.rs"]
mod declaration_retention;
#[path = "integration/declared_surface_grammar.rs"]
mod declared_surface_grammar;
#[cfg(feature = "test-util")]
#[path = "integration/delegate_preflight_native.rs"]
mod delegate_preflight_native;
#[cfg(unix)]
#[path = "integration/delegated_shutdown_signals.rs"]
mod delegated_shutdown_signals;
#[path = "integration/dry_run_e2e.rs"]
mod dry_run_e2e;
#[path = "integration/e2e_mock.rs"]
mod e2e_mock;
#[path = "integration/env_declared_validator.rs"]
mod env_declared_validator;
#[cfg(all(feature = "test-util", unix))]
#[path = "integration/eval_cache_native.rs"]
#[cfg(feature = "eval")]
mod eval_cache_native;
#[path = "integration/eval_command.rs"]
#[cfg(feature = "eval")]
mod eval_command;
#[path = "integration/eval_dataset_executable_lock.rs"]
#[cfg(feature = "eval")]
mod eval_dataset_executable_lock;
#[path = "integration/eval_dataset_lock.rs"]
#[cfg(feature = "eval")]
mod eval_dataset_lock;
#[path = "integration/eval_dataset_source.rs"]
#[cfg(feature = "eval")]
mod eval_dataset_source;
#[path = "integration/eval_evidence.rs"]
#[cfg(feature = "eval")]
mod eval_evidence;
#[path = "integration/eval_execution_child.rs"]
#[cfg(feature = "eval")]
mod eval_execution_child;
#[path = "integration/eval_web.rs"]
#[cfg(feature = "eval")]
mod eval_web;
#[path = "integration/graph_conditional_max_tokens_cli.rs"]
mod graph_conditional_max_tokens_cli;
#[path = "integration/graph_conditional_trace_references_cli.rs"]
mod graph_conditional_trace_references_cli;
#[path = "integration/graph_dataset_autodetect.rs"]
mod graph_dataset_autodetect;
#[path = "integration/graph_generated_agent_cli.rs"]
mod graph_generated_agent_cli;
#[path = "integration/graph_tools_goldens.rs"]
mod graph_tools_goldens;
#[path = "integration/grpc_v2_stdio.rs"]
mod grpc_v2_stdio;
#[path = "integration/hf_conversation_linkage.rs"]
mod hf_conversation_linkage;
#[path = "integration/hf_dataset_columns.rs"]
mod hf_dataset_columns;
#[path = "integration/hf_local_file_route.rs"]
mod hf_local_file_route;
#[path = "integration/http_policy_v2_stdio.rs"]
mod http_policy_v2_stdio;
#[path = "integration/inspect_terminal_v1.rs"]
#[cfg(feature = "eval")]
mod inspect_terminal_v1;
#[path = "integration/kube_benchmark_encoding.rs"]
#[cfg(feature = "kube")]
mod kube_benchmark_encoding;
#[path = "integration/kube_cleanup_preview.rs"]
#[cfg(feature = "kube")]
mod kube_cleanup_preview;
#[cfg(feature = "test-util")]
#[path = "integration/kube_client_proxy.rs"]
#[cfg(feature = "kube")]
mod kube_client_proxy;
#[path = "integration/kube_controller_lifecycle.rs"]
#[cfg(feature = "kube")]
mod kube_controller_lifecycle;
#[cfg(all(feature = "test-util", unix))]
#[path = "integration/kube_credential_process.rs"]
#[cfg(feature = "kube")]
mod kube_credential_process;
#[path = "integration/kube_credential_recovery.rs"]
#[cfg(feature = "kube")]
mod kube_credential_recovery;
#[cfg(all(feature = "test-util", windows))]
#[path = "integration/kube_credential_windows.rs"]
#[cfg(feature = "kube")]
mod kube_credential_windows;
#[path = "integration/kube_crypto_provider.rs"]
#[cfg(feature = "kube")]
mod kube_crypto_provider;
#[path = "integration/kube_dashboard.rs"]
#[cfg(feature = "kube")]
mod kube_dashboard;
#[path = "integration/kube_debug_readiness.rs"]
#[cfg(feature = "kube")]
mod kube_debug_readiness;
#[path = "integration/kube_delete.rs"]
#[cfg(feature = "kube")]
mod kube_delete;
#[path = "integration/kube_direct_jobset.rs"]
#[cfg(feature = "kube")]
mod kube_direct_jobset;
#[path = "integration/kube_direct_management.rs"]
#[cfg(feature = "kube")]
mod kube_direct_management;
#[path = "integration/kube_distributed_parity_controls.rs"]
#[cfg(feature = "kube")]
mod kube_distributed_parity_controls;
#[path = "integration/kube_eval.rs"]
#[cfg(feature = "eval-kubernetes")]
mod kube_eval;
#[path = "integration/kube_eval_roles.rs"]
#[cfg(feature = "eval-kubernetes")]
mod kube_eval_roles;
#[path = "integration/kube_identity_mutations.rs"]
#[cfg(feature = "kube")]
mod kube_identity_mutations;
#[path = "integration/kube_inventory_pagination.rs"]
#[cfg(feature = "kube")]
mod kube_inventory_pagination;
#[path = "integration/kube_logs_children.rs"]
#[cfg(feature = "kube")]
mod kube_logs_children;
#[path = "integration/kube_logs_outcomes.rs"]
#[cfg(feature = "kube")]
mod kube_logs_outcomes;
#[path = "integration/kube_manage_config_flags.rs"]
#[cfg(feature = "kube")]
mod kube_manage_config_flags;
#[path = "integration/kube_native_surface.rs"]
#[cfg(feature = "kube")]
mod kube_native_surface;
#[path = "integration/kube_preflight_projection.rs"]
#[cfg(feature = "kube")]
mod kube_preflight_projection;
#[path = "integration/kube_profile_fallback.rs"]
#[cfg(feature = "kube")]
mod kube_profile_fallback;
#[path = "integration/kube_resubmit.rs"]
#[cfg(feature = "kube")]
mod kube_resubmit;
#[path = "integration/kube_results_index_controls.rs"]
#[cfg(feature = "kube")]
mod kube_results_index_controls;
#[path = "integration/kube_results_live_fallback_controls.rs"]
#[cfg(feature = "kube")]
mod kube_results_live_fallback_controls;
#[cfg(unix)]
#[path = "integration/kube_results_sidecar.rs"]
#[cfg(feature = "kube")]
mod kube_results_sidecar;
#[path = "integration/kube_results_sidecar_port.rs"]
#[cfg(feature = "kube")]
mod kube_results_sidecar_port;
#[cfg(feature = "test-util")]
#[path = "integration/kube_role_endpoint.rs"]
#[cfg(feature = "kube")]
mod kube_role_endpoint;
#[path = "integration/kube_sweep_override_flags.rs"]
#[cfg(feature = "kube")]
mod kube_sweep_override_flags;
#[path = "integration/live_web.rs"]
mod live_web;
#[path = "integration/local_file_catalog_formats.rs"]
mod local_file_catalog_formats;
#[path = "integration/max_context_length_format.rs"]
mod max_context_length_format;
#[path = "integration/metrics_list.rs"]
mod metrics_list;
#[path = "integration/metrics_threshold_env.rs"]
mod metrics_threshold_env;
#[path = "integration/native_executable_lease.rs"]
mod native_executable_lease;
#[path = "integration/native_profile_dataset_options.rs"]
mod native_profile_dataset_options;
#[path = "integration/native_profile_endpoint_options.rs"]
mod native_profile_endpoint_options;
#[path = "integration/native_profile_graph_cleanup.rs"]
mod native_profile_graph_cleanup;
#[path = "integration/native_profile_loadgen_flags.rs"]
mod native_profile_loadgen_flags;
#[path = "integration/native_profile_ownership.rs"]
mod native_profile_ownership;
#[path = "integration/native_profile_phase_options.rs"]
mod native_profile_phase_options;
#[path = "integration/native_profile_search_options.rs"]
mod native_profile_search_options;
#[path = "integration/native_profile_telemetry_options.rs"]
mod native_profile_telemetry_options;
#[path = "integration/native_workload_roles.rs"]
mod native_workload_roles;
#[path = "integration/online_v2_stdio.rs"]
mod online_v2_stdio;
#[path = "integration/playback.rs"]
mod playback;
#[path = "integration/plugin_introspection.rs"]
mod plugin_introspection;
#[path = "integration/pool_review_raw.rs"]
mod pool_review_raw;
#[path = "integration/pool_truthiness_raw.rs"]
mod pool_truthiness_raw;
#[path = "integration/profile_error_order.rs"]
mod profile_error_order;
#[cfg(feature = "bench-support")]
#[path = "integration/profile_fixed_schedule.rs"]
mod profile_fixed_schedule;
#[cfg(feature = "test-util")]
#[path = "integration/profile_native_supervision.rs"]
mod profile_native_supervision;
#[path = "integration/profile_recorded_agent_flags.rs"]
mod profile_recorded_agent_flags;
#[path = "integration/profile_trials.rs"]
mod profile_trials;
#[path = "integration/prompt_stddev_overlay.rs"]
mod prompt_stddev_overlay;
#[path = "integration/protocol_v2_duplex.rs"]
mod protocol_v2_duplex;
#[path = "integration/protocol_v2_stdio.rs"]
mod protocol_v2_stdio;
#[path = "integration/public_catalog_formats.rs"]
mod public_catalog_formats;
#[path = "integration/python_cli_refusals.rs"]
mod python_cli_refusals;
#[path = "integration/rankings_overlay.rs"]
mod rankings_overlay;
#[path = "integration/recorded_graph_stdio_e2e.rs"]
mod recorded_graph_stdio_e2e;
#[path = "integration/redaction_stdio.rs"]
mod redaction_stdio;
#[path = "integration/request_rate_phase_reshape.rs"]
mod request_rate_phase_reshape;
#[path = "integration/riva_grpc_v2_stdio.rs"]
mod riva_grpc_v2_stdio;
#[cfg(unix)]
#[path = "integration/shutdown_signal_forwarder.rs"]
mod shutdown_signal_forwarder;
#[path = "integration/sigv4_api_key_warning.rs"]
mod sigv4_api_key_warning;
#[path = "integration/slurm_generate_quoting.rs"]
mod slurm_generate_quoting;
#[path = "integration/slurm_generate_run_dir.rs"]
mod slurm_generate_run_dir;
#[path = "integration/slurm_launch_guard.rs"]
mod slurm_launch_guard;
#[path = "integration/slurm_rank_guard.rs"]
mod slurm_rank_guard;
#[path = "integration/speed_bench.rs"]
mod speed_bench;
#[path = "integration/speed_bench_moved_formats.rs"]
mod speed_bench_moved_formats;
#[path = "integration/stats_interval_env.rs"]
mod stats_interval_env;
#[path = "integration/streaming_capabilities.rs"]
mod streaming_capabilities;
#[cfg(feature = "test-util")]
#[path = "integration/sweep_publisher_native.rs"]
mod sweep_publisher_native;
#[cfg(feature = "test-util")]
#[path = "integration/sweep_table_emitter.rs"]
mod sweep_table_emitter;
#[path = "integration/synthesis_yaml_overrides.rs"]
mod synthesis_yaml_overrides;
#[path = "integration/synthetic_default_osl.rs"]
mod synthetic_default_osl;
#[path = "integration/test_graph_completions_text.rs"]
mod test_graph_completions_text;
#[path = "integration/test_graph_grpc.rs"]
mod test_graph_grpc;
#[path = "integration/thread_per_core_product.rs"]
mod thread_per_core_product;
#[path = "integration/trajectory_weka_timing.rs"]
mod trajectory_weka_timing;
#[path = "integration/trajectory_window_format.rs"]
mod trajectory_window_format;
#[path = "integration/trajectory_window_idle_gap.rs"]
mod trajectory_window_idle_gap;
#[path = "integration/trajectory_window_naming.rs"]
mod trajectory_window_naming;
#[path = "integration/ui_throttle_env.rs"]
mod ui_throttle_env;
#[path = "integration/v2_execution_factory_injection.rs"]
mod v2_execution_factory_injection;
#[path = "integration/validate.rs"]
mod validate;
#[path = "integration/warmup_abort_stdio_e2e.rs"]
mod warmup_abort_stdio_e2e;
#[path = "integration/warmup_requests_per_lane.rs"]
mod warmup_requests_per_lane;
use aiperf_test_support::artifact_json;
#[path = "support/common.rs"]
mod common;
#[allow(dead_code)]
#[path = "support/crd_advertised_keys.rs"]
mod crd_advertised_keys;
#[path = "support/eval_evidence_fixture.rs"]
#[cfg(feature = "eval")]
mod eval_evidence_fixture;
use common as shared_request;
#[path = "dry_run/common.rs"]
mod dry_run_common;
#[path = "e2e/common.rs"]
mod e2e_common;
use aiperf_test_support::isolation;
use aiperf_test_support::native_executable;
#[allow(unused_imports)]
use aiperf_test_support::timing_helpers;

#[cfg(feature = "test-util")]
#[path = "integration/config_template_timing.rs"]
mod config_template_timing;

#[cfg(feature = "test-util")]
#[path = "integration/user_file_timing.rs"]
mod user_file_timing;

#[cfg(all(unix, feature = "test-util"))]
#[path = "integration/signal_terminalization.rs"]
mod signal_terminalization;

#[cfg(feature = "test-util")]
#[path = "integration/live_web_sweep.rs"]
mod live_web_sweep;

#[cfg(feature = "eval-kubernetes")]
#[path = "kube_deployment/integration.rs"]
mod kube_deployment_integration;

#[path = "tui/integration.rs"]
mod tui_integration;

#[path = "sweep/artifact_publication.rs"]
mod sweep_artifact_publication;

#[path = "hosted/integration.rs"]
mod hosted_integration;

#[path = "integration/hosted_lifecycle_timing.rs"]
mod hosted_lifecycle_timing;
