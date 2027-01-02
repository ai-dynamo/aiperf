// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Worker-local agent execution and durable trajectory persistence.

pub mod admission;
#[cfg(all(test, unix))]
#[expect(
    clippy::unwrap_used,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod blobs_tests;
pub mod delegation;
pub mod history;
pub mod model;
pub mod read;
pub mod runner;
pub mod trajectory;
