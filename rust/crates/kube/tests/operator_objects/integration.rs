// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#[path = "integration/operator_python_vectors.rs"]
mod operator_python_vectors;

#[path = "integration/distributed_parity_controls.rs"]
mod distributed_parity_controls;
