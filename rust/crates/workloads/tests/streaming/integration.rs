// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#[path = "integration/frontier_bench_measurement.rs"]
mod frontier_bench_measurement;
#[path = "integration/frontier_bench_options.rs"]
mod frontier_bench_options;
#[path = "integration/streaming_adapter_primitives.rs"]
mod streaming_adapter_primitives;
#[path = "integration/streaming_agent_graph_sessions.rs"]
mod streaming_agent_graph_sessions;
#[path = "integration/streaming_blocking.rs"]
mod streaming_blocking;
#[path = "integration/streaming_budget.rs"]
mod streaming_budget;
#[path = "integration/streaming_contracts.rs"]
mod streaming_contracts;
#[path = "integration/streaming_conversation_closure.rs"]
mod streaming_conversation_closure;
#[path = "integration/streaming_identity.rs"]
mod streaming_identity;
#[path = "integration/streaming_observability.rs"]
mod streaming_observability;
#[path = "integration/streaming_reliability.rs"]
mod streaming_reliability;
#[path = "integration/streaming_session_continuity.rs"]
mod streaming_session_continuity;
#[path = "integration/streaming_soak_probes.rs"]
mod streaming_soak_probes;
