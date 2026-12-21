// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites for the owning package.

#[cfg(feature = "test-util")]
#[path = "integration/graph_native_report_boundary.rs"]
mod graph_native_report_boundary;

#[cfg(feature = "test-util")]
#[path = "integration/graph_static_responses_audio.rs"]
mod graph_static_responses_audio;

#[cfg(feature = "test-util")]
#[path = "integration/graph_native_report_census.rs"]
mod graph_native_report_census;

#[cfg(feature = "test-util")]
#[path = "integration/graph_native_root_reports.rs"]
mod graph_native_root_reports;

#[cfg(feature = "test-util")]
#[path = "integration/graph_native_wire_bytes.rs"]
mod graph_native_wire_bytes;

#[path = "integration/graph_prepared_allocation.rs"]
mod graph_prepared_allocation;

#[cfg(feature = "test-util")]
#[path = "integration/graph_transport_graph.rs"]
mod graph_transport_graph;

#[cfg(all(feature = "streaming", feature = "test-util"))]
#[path = "integration/streaming_graph_native_lifecycle.rs"]
mod streaming_graph_native_lifecycle;

#[path = "integration/streaming_trie_s3_graph_dispatch.rs"]
mod streaming_trie_s3_graph_dispatch;

#[cfg(feature = "test-util")]
#[path = "integration/graph_selected_output_native.rs"]
mod graph_selected_output_native;

#[path = "integration/graph_chained_diamond.rs"]
mod graph_chained_diamond;

#[path = "integration/graph_pinassist_2turn.rs"]
mod graph_pinassist_2turn;

#[path = "integration/memory_census.rs"]
mod memory_census;

#[cfg(feature = "test-util")]
#[path = "integration/graph_partial_drain_native.rs"]
mod graph_partial_drain_native;

#[cfg(feature = "test-util")]
#[path = "support/graph_report_fixtures.rs"]
mod graph_report_fixtures;

#[path = "support/graph_endpoint_sink.rs"]
mod graph_endpoint_sink;

#[cfg(feature = "test-util")]
#[path = "support/graph_selected_fixture.rs"]
mod graph_selected_fixture;

#[cfg(feature = "test-util")]
#[path = "support/graph_wire_fixtures.rs"]
mod graph_wire_fixtures;
