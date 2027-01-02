// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#[cfg(feature = "test-util")]
#[path = "integration/centralized_error_order.rs"]
mod centralized_error_order;
#[cfg(feature = "test-util")]
#[path = "support/centralized_error_order.rs"]
mod centralized_error_order_fixture;
#[cfg(feature = "test-util")]
#[path = "integration/connection_readiness.rs"]
mod connection_readiness;
#[cfg(feature = "test-util")]
#[path = "integration/content_server_receipts.rs"]
mod content_server_receipts;
#[cfg(feature = "test-util")]
#[path = "integration/control_transport.rs"]
mod control_transport;
#[path = "integration/controller_live_merge_and_cancel.rs"]
mod controller_live_merge_and_cancel;
#[cfg(all(feature = "test-util", feature = "mlflow"))]
#[path = "integration/controller_mlflow_lifecycle.rs"]
mod controller_mlflow_lifecycle;
#[cfg(feature = "test-util")]
#[path = "integration/controller_presentation_retry.rs"]
mod controller_presentation_retry;
#[path = "integration/controller_router_real_clock.rs"]
mod controller_router_real_clock;
#[path = "integration/gpu_telemetry_status_partition_codec.rs"]
mod gpu_telemetry_status_partition_codec;
#[path = "integration/graph_allocation_codec.rs"]
mod graph_allocation_codec;
#[cfg(feature = "test-util")]
#[path = "integration/host_reactor.rs"]
mod host_reactor;
#[cfg(feature = "test-util")]
#[path = "integration/hub_phaser.rs"]
mod hub_phaser;
#[cfg(all(feature = "test-util", unix))]
#[path = "integration/inherited_pipe_eof.rs"]
mod inherited_pipe_eof;
#[path = "integration/memory_census_carriage.rs"]
mod memory_census_carriage;
#[path = "integration/metrics_partition_wire_size.rs"]
mod metrics_partition_wire_size;
#[path = "integration/phase_ordinal_capture.rs"]
mod phase_ordinal_capture;
#[cfg(feature = "test-util")]
#[path = "integration/phaser_socket.rs"]
mod phaser_socket;
#[cfg(feature = "test-util")]
#[path = "integration/phaser_terminal.rs"]
mod phaser_terminal;
#[cfg(feature = "test-util")]
#[path = "support/phaser_wire_arrival.rs"]
mod phaser_wire_arrival;
#[path = "integration/rendezvous_pull.rs"]
mod rendezvous_pull;
#[path = "integration/shard_partition_prefix_blocks_codec.rs"]
mod shard_partition_prefix_blocks_codec;
#[path = "integration/sketch_partition_codec.rs"]
mod sketch_partition_codec;
#[path = "integration/sketch_partition_merge_topologies.rs"]
mod sketch_partition_merge_topologies;
#[cfg(feature = "streaming")]
#[path = "integration/streaming_distributed_placement.rs"]
mod streaming_distributed_placement;

#[cfg(feature = "test-util")]
#[path = "support/credit_admission.rs"]
mod credit_admission;
#[cfg(feature = "test-util")]
#[path = "integration/credit_lane.rs"]
mod credit_lane;
#[cfg(feature = "test-util")]
#[path = "integration/credit_lane_offered_pressure.rs"]
mod credit_lane_offered_pressure;

#[cfg(feature = "test-util")]
#[path = "integration/artifact_dns_retry.rs"]
mod artifact_dns_retry;
#[cfg(feature = "test-util")]
#[path = "integration/artifact_transport.rs"]
mod artifact_transport;

#[cfg(feature = "test-util")]
#[path = "support/artifact_fixture.rs"]
mod artifact_fixture;

#[cfg(feature = "test-util")]
#[path = "integration/controller_lifecycle.rs"]
mod controller_lifecycle;

#[cfg(feature = "test-util")]
#[path = "integration/worker_terminal_lifecycle.rs"]
mod worker_terminal_lifecycle;

#[cfg(feature = "test-util")]
#[path = "integration/run_admission_host.rs"]
mod run_admission_host;

#[cfg(feature = "test-util")]
#[path = "integration/hub_worker_group.rs"]
mod hub_worker_group;

#[cfg(feature = "test-util")]
#[path = "integration/hub_poisoned_slot.rs"]
mod hub_poisoned_slot;
