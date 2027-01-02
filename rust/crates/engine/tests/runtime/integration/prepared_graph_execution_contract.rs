// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public runtime contract for executing a prepared graph bundle.

use {
    aiperf_engine::graph::execution::PreparedGraphBundleExecutionConfig,
    aiperf_engine::graph::execution::PreparedGraphBundleExecutionEvidence,
    aiperf_engine::graph::execution::PreparedGraphBundleExecutionRequest,
    aiperf_engine::graph::execution::execute_prepared_graph_bundle,
    aiperf_engine::graph::execution::prepare_graph_bundle_execution,
    aiperf_engine::runtime::application::Application,
};

#[test]
fn prepared_bundle_execution_evidence_exposes_runtime_owned_records_and_supplements() {
    let _ = std::mem::size_of::<PreparedGraphBundleExecutionEvidence>();
    let _ = std::mem::size_of::<PreparedGraphBundleExecutionConfig>();
    let _ = execute_prepared_graph_bundle;
    let _ = PreparedGraphBundleExecutionEvidence::trace_id_for_record;
}

#[test]
fn prepared_bundle_execution_request_owns_standard_runtime_composition() {
    let _ = std::mem::size_of::<PreparedGraphBundleExecutionRequest>();
    let _ = prepare_graph_bundle_execution;
}

#[test]
fn application_retains_graph_execution_factories_for_prepared_operations() {
    let _ = Application::graph_placement_handle;
    let _ = Application::trace_driver_handle;
}
