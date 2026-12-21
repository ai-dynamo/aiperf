// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#[path = "integration/docker_cli.rs"]
mod docker_cli;
#[path = "integration/local_sandbox.rs"]
mod local_sandbox;
#[path = "integration/named_tool_execution.rs"]
mod named_tool_execution;
#[path = "integration/owner_boundary.rs"]
mod owner_boundary;
#[path = "integration/sandbox_factory.rs"]
mod sandbox_factory;
#[path = "integration/tool_node_execution.rs"]
mod tool_node_execution;
