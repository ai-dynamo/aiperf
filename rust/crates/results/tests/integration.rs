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

#[path = "rich/integration.rs"]
mod rich_integration;

#[path = "metrics/integration.rs"]
mod metrics_integration;

#[path = "server_metrics/integration.rs"]
mod server_metrics_integration;

#[path = "live_view/integration.rs"]
mod live_view_integration;

#[path = "report_io/integration.rs"]
mod report_io_integration;

#[path = "playback/integration.rs"]
mod playback_integration;

#[cfg(feature = "test-util")]
#[path = "accuracy/integration.rs"]
mod accuracy_integration;

#[path = "gpu_telemetry/integration.rs"]
mod gpu_telemetry_integration;

#[cfg(feature = "wandb")]
#[path = "export_wandb/integration.rs"]
mod export_wandb_integration;

#[path = "accuracy_graders/integration.rs"]
mod accuracy_graders_integration;

#[path = "export/integration.rs"]
mod export_integration;
