// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Full-stack product tests for the native `aiperf` command.
//!
//! This is one integration-test target so Cargo builds this package's
//! `aiperf` binary and exposes it through `CARGO_BIN_EXE_aiperf`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use aiperf_test_support::native_executable;

// Fixture repositories are built only by the Linux-scoped Docker journeys; every
// e2e module that calls `git` is itself `#![cfg(target_os = "linux")]`, so on
// other hosts the module would be entirely dead code under `-D warnings`.
#[cfg(all(target_os = "linux", feature = "eval"))]
use aiperf_test_support::git_fixture;

#[path = "e2e/common.rs"]
mod common;

#[path = "e2e/test_export_exact_records.rs"]
mod test_export_exact_records;

#[path = "e2e/support/media_metrics.rs"]
mod media_metrics;

#[cfg(unix)]
#[path = "e2e/test_eval_hub.rs"]
#[cfg(feature = "eval")]
mod test_eval_hub;

#[cfg(unix)]
#[path = "e2e/test_eval_upload.rs"]
#[cfg(feature = "eval")]
mod test_eval_upload;

#[path = "e2e/support/streaming_product.rs"]
pub(crate) mod streaming_product;

#[cfg(all(target_os = "linux", feature = "fake-container-runtime"))]
#[path = "e2e/support/eval_web_probe.rs"]
#[cfg(feature = "eval")]
pub(crate) mod eval_web_probe;

#[path = "e2e/support/pty.rs"]
pub(crate) mod pty;

pub(crate) mod support {
    pub(crate) use super::streaming_product::*;
}

mod e2e {
    mod component_inventory;
    mod endpoints;
    mod exporter_outcomes;
    mod independent_dispatch_session_num;
    mod scheduling_fixtures;
    mod smoke;
    mod telemetry_capture;
    mod test_accuracy_grader_engine;
    mod test_accuracy_gsm8k;
    mod test_accuracy_hellaswag;
    mod test_accuracy_latex_grader;
    mod test_accuracy_lcb;
    mod test_accuracy_math_grader;
    mod test_accuracy_metric_suppression;
    mod test_accuracy_mmlu;
    mod test_accuracy_mock;
    mod test_accuracy_native;
    mod test_accuracy_orphan_gate;
    mod test_adaptive_scale;
    mod test_adaptive_search_cells;
    mod test_adaptive_search_tiers;
    mod test_agentic_distributed;
    mod test_agentperf_v2_graph_loop;
    mod test_agentx_dag_identity;
    mod test_agentx_export_identity;
    mod test_agentx_output_cap_wire;
    mod test_aiperf_trajectory_replay;
    mod test_all_requests_failed;
    mod test_api_key_redaction;
    mod test_audio_transcription_endpoint;
    mod test_authored_dataset_wrap;
    mod test_bailian_trace;
    mod test_binary_payload_export;
    mod test_burst_gpt_trace;
    mod test_chat;
    mod test_chat_embeddings_endpoint;
    mod test_chat_endpoint;
    mod test_chat_reasoning_transition;
    mod test_cohere_rankings_endpoint;
    mod test_completions_endpoint;
    mod test_conditional_graph;
    mod test_config_v2_authoring_root_migration;
    mod test_config_v2_runtime_migration;
    mod test_config_validate_errors;
    mod test_config_validate_tokenizer_endpoint;
    mod test_context_mode_authoring;
    mod test_context_overflow;
    mod test_control_hook_auth;
    mod test_credential_redaction_artifacts;
    mod test_ctrl_c_cancellation;
    mod test_custom_gpu_metrics;
    mod test_custom_multimodal_template;
    mod test_dag_agentic_replay;
    mod test_dag_anthropic_replay;
    mod test_dag_child_stop_condition;
    mod test_dag_full_topology;
    mod test_dag_orchestrator_spine;
    mod test_dag_reasoning_replay;
    mod test_dag_responses_replay;
    mod test_dag_spawn;
    mod test_dashboard_ui;
    mod test_dataset_sampler_warmup_sensitivity;
    mod test_dcgm_faker;
    mod test_default_behavior;
    mod test_deterministic_behavior;
    mod test_developer_metric_visibility;
    mod test_developer_mode_banner;
    mod test_distributed;
    mod test_distributed_centralized_routing;
    mod test_distributed_dataset_shipping;
    mod test_distributed_http_shipping;
    mod test_distributed_imported_session_shipping;
    mod test_distributed_multiturn;
    mod test_distributed_velo_shipping;
    mod test_embeddings_endpoint;
    mod test_empty_outcome;
    mod test_end_conversation_on_truncation;
    mod test_error_fidelity;
    #[cfg(feature = "eval")]
    mod test_eval_cancel_resume_fake;
    #[cfg(feature = "eval")]
    mod test_eval_export_atif;
    #[cfg(feature = "eval")]
    mod test_eval_export_harbor;
    #[cfg(feature = "eval")]
    mod test_eval_help;
    #[cfg(feature = "eval")]
    mod test_eval_inspect;
    #[cfg(feature = "eval")]
    mod test_eval_observe_interference;
    #[cfg(feature = "eval")]
    mod test_eval_prepare_fake;
    #[cfg(feature = "eval")]
    mod test_eval_replay;
    #[cfg(feature = "eval")]
    mod test_eval_report_compare;
    #[cfg(feature = "eval")]
    mod test_eval_run_delegate;
    #[cfg(feature = "eval")]
    mod test_eval_run_echo;
    #[cfg(feature = "eval")]
    mod test_eval_run_external_agent;
    #[cfg(feature = "eval")]
    mod test_eval_run_harbor;
    #[cfg(feature = "eval")]
    mod test_eval_run_harbor_network;
    #[cfg(feature = "eval")]
    mod test_eval_run_local;
    #[cfg(feature = "eval")]
    mod test_eval_status;
    #[cfg(feature = "eval")]
    mod test_eval_suite_fake;
    mod test_exgentic_v2_dataset;
    mod test_exit_classification;
    mod test_exit_summary_parts;
    mod test_experimental_notice;
    mod test_export_otel_mlflow;
    mod test_exporters;
    mod test_extra_inputs_wire;
    mod test_full_response_decode_metrics;
    mod test_generated_agent_abort;
    mod test_generated_agent_arrivals;
    mod test_generated_agent_distributed;
    mod test_generated_agent_execution_nonce;
    mod test_generated_agent_hostile_profile;
    mod test_generated_agent_lazy;
    mod test_generated_agent_real_frontend;
    mod test_generated_agent_report;
    mod test_generated_agent_request_count;
    mod test_generated_agent_salt;
    mod test_generated_agent_wire;
    mod test_gpu_telemetry;
    mod test_graph_content_lifecycle;
    mod test_graph_current_media;
    mod test_graph_distributed;
    mod test_graph_downstream_nontext;
    mod test_graph_image_accounting;
    mod test_graph_osl_mismatch;
    mod test_grpc_distributed;
    mod test_grpc_raw_capture;
    mod test_gzip;
    mod test_h_cua_perf;
    #[cfg(feature = "eval")]
    mod test_harbor_benchmark_execution;
    #[cfg(feature = "eval")]
    mod test_harbor_dataset_live;
    #[cfg(feature = "eval")]
    mod test_harbor_lifecycle_e2e;
    #[cfg(feature = "eval")]
    mod test_harbor_live_authority;
    #[cfg(feature = "eval")]
    mod test_harbor_ordinary_live;
    #[cfg(feature = "eval")]
    mod test_harbor_ordinary_live_docker;
    #[cfg(feature = "eval")]
    mod test_harbor_ordinary_live_no_network_docker;
    #[cfg(feature = "eval")]
    mod test_harbor_ordinary_live_phase_canary_docker;
    #[cfg(feature = "eval")]
    mod test_harbor_p0;
    #[cfg(feature = "eval")]
    mod test_harbor_pinned_git;
    #[cfg(feature = "eval")]
    mod test_harbor_verifier_isolation;
    mod test_hf_auto_dataset;
    mod test_http_raw_capture;
    mod test_huggingface_generate_endpoint;
    mod test_ignore_trace_delays;
    mod test_image_edit_endpoint;
    mod test_image_generation_endpoint;
    mod test_image_retrieval_endpoint;
    mod test_kserve;
    mod test_kserve_grpc_endpoint;
    mod test_media_formats;
    mod test_metrics_threshold_env;
    mod test_mixed_anchor_graph;
    mod test_model_discovery;
    mod test_mooncake_trace;
    mod test_multimodal;
    mod test_multiturn_continuation_body;
    mod test_multiturn_image_accounting;
    mod test_native_logging;
    mod test_network_latency_calibration;
    mod test_new_routes;
    mod test_non_streaming_sse_response;
    #[cfg(feature = "eval")]
    mod test_openlab_chat_tool_calls;
    #[cfg(feature = "eval")]
    mod test_openlab_overlay;
    mod test_orca_load_report;
    mod test_output_tokens_per_joule_reasoning;
    mod test_parquet_dataset;
    mod test_usage_total_tokens_not_derived;

    mod test_payload_retention;

    mod test_parity_defaults;
    mod test_phase_session_num;
    mod test_plot_integration;
    mod test_power_efficiency_metrics;
    mod test_private_disposition_ledger;
    mod test_profile_agent;
    mod test_prompt_consistency;
    mod test_prompt_corpus;
    mod test_random_generator_canary;
    mod test_rankings_endpoint;
    mod test_raw_payload_replay;
    mod test_realtime_metrics_block;
    mod test_recorded_agent_distributed;
    mod test_recorded_agent_docker;
    mod test_recorded_agent_replay;
    mod test_recorded_agent_session_import;
    mod test_records_parquet;
    mod test_remote_dataset;
    mod test_replay_sched_lag;
    mod test_request_cancellation;
    mod test_reset_kv_cache;
    mod test_responses_done_timing;
    mod test_responses_fork_siblings;
    mod test_return_token_ids;
    mod test_riva;
    mod test_rust_executor_e2e;
    mod test_rust_v2_online_graph_reachability;
    mod test_sagemaker_data_capture;
    mod test_sagemaker_endpoint;
    #[cfg(target_os = "linux")]
    mod test_scenario_environment;
    mod test_scheduling_agent_admission;
    mod test_scheduling_budget;
    mod test_scheduling_oracle_cases;
    mod test_scheduling_shapes;
    mod test_selected_profile_artifacts;
    mod test_seq_dist;
    mod test_server_metrics;
    mod test_server_profiler;
    mod test_sglang_grpc_endpoint;
    mod test_sglang_runtime_v1_official;
    mod test_sharegpt;
    mod test_sigv4_signing;
    mod test_sketch_metrics;
    mod test_slurm_sim;
    mod test_solido_rag_endpoint;
    mod test_spec_decode_acceptance;
    mod test_speed_bench_matrix;
    mod test_sse_full_completion;
    mod test_stalled_graph;
    mod test_startup_failures;
    mod test_steady_state_window;
    mod test_streaming_distributed;
    mod test_streaming_shadow_replay;
    mod test_stress;
    mod test_sweep_rerun;
    mod test_sweep_table;
    mod test_synthesized_mooncake_trace;
    mod test_synthetic_prefix_reuse;
    mod test_synthetic_sonnet_prompts;
    mod test_system_idle_gap_cap;
    mod test_system_prompt;
    mod test_telemetry_fills;
    mod test_template_auto_detect;
    mod test_template_endpoint;
    mod test_timeslice_exports;
    mod test_timing_env;
    mod test_timing_helpers;
    mod test_tls;
    mod test_token_length_accounting;
    mod test_tokenizer_resolution_policy;
    mod test_tool_calls;
    mod test_trace_count_preflight;
    mod test_trace_format_compatibility;
    mod test_trace_sniff_symlink;
    mod test_trailing_usage_chunk_latency;
    mod test_tuned_raw_timing;
    mod test_uds;
    mod test_ui_options;
    mod test_url_userinfo;
    mod test_usage_fields;
    mod test_usage_integration;
    mod test_use_server_token_counts;
    mod test_user_centric_distributed;
    mod test_video;
    mod test_video_generation_endpoint;
    mod test_visible_output_token_count;
    mod test_vllm_rust_grpc_cpu;
    mod test_wait_for_model;
    mod test_warmup;
    mod test_warmup_context_overflow;
    mod test_websocket;
    mod test_websocket_agentic;
    mod test_websocket_fallback;
    mod test_websocket_sandwich;
    mod test_weka_trace;
    mod test_worker_topology;
    mod transport_grpc;
    mod transport_http;
    mod transport_websocket;
}

#[cfg(unix)]
#[path = "support/adaptive_fixture.rs"]
pub(crate) mod adaptive_fixture;
pub(crate) use aiperf_core::fsio::test_util as fixture_archive;
pub(crate) use aiperf_test_support::artifact_json;
#[allow(unused_imports)]
pub(crate) use aiperf_test_support::timing_helpers;
