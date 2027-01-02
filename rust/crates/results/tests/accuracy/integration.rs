// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native accuracy supervisor integration suites.

#[path = "integration/grader_process.rs"]
mod grader_process;

#[path = "integration/worker_process.rs"]
mod worker_process;
