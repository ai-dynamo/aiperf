// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#[path = "integration/public_contract.rs"]
mod public_contract;
#[path = "integration/stream_projection.rs"]
mod stream_projection;
#[path = "integration/stream_token_policy.rs"]
mod stream_token_policy;
