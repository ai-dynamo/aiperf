// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Eval run configuration and the client raw-capture lane.
//!
//! [`run_config`] owns the strict `aiperf.eval/1` run config,
//! [`endpoint_profile`] its preparation, and [`execution_projection`] the pure
//! authored-to-wire/private-input projection adapter. [`raw_capture`] owns the
//! native client's Sensitive `raw.jsonl` artifact writer, its trial label and
//! the score-invisible client reconciliation.

pub mod endpoint_profile;
pub mod execution_projection;
pub mod provider_version;
pub mod raw_capture;
pub mod run_config;
pub mod shell;
