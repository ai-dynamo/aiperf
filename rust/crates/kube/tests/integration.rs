// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

#[path = "integration/remote_dataset_preflight.rs"]
mod remote_dataset_preflight;

#[path = "integration/retained_results.rs"]
mod retained_results;

#[path = "operator_objects/integration.rs"]
mod operator_objects_integration;

#[path = "operator_engine/integration.rs"]
mod operator_engine_integration;

#[path = "operator_http/integration.rs"]
mod operator_http_integration;

#[path = "operator_handlers/integration.rs"]
mod operator_handlers_integration;
