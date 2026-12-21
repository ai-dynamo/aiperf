// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#[path = "integration/core_contracts.rs"]
mod core_contracts;
#[path = "integration/memory_footprint.rs"]
mod memory_footprint;
#[path = "integration/prompt_placement.rs"]
mod prompt_placement;
