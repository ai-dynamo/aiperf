// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#[path = "integration/drive_contract.rs"]
mod drive_contract;

#[path = "integration/real_clock.rs"]
mod real_clock;
#[path = "integration/run_cancellation.rs"]
mod run_cancellation;
