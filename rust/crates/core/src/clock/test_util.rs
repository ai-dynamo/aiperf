// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Test helpers that use AIPerf types, enabled only from dev-dependency tables.
//!
//! The frozen clock (a fixed origin that rejects timing dependencies), the
//! paused-runtime clock (a real Tokio runtime advanced by the test), and the
//! fixture clock (an explicitly undriven simulation timeline). Production code
//! must not depend on this module; it is enabled by the `test-util` feature,
//! which only dev-dependency tables enable.

pub mod fixture_clock;
pub mod frozen_clock;
pub mod paused_clock;
