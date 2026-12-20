// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#[path = "integration/eval_execution_projection.rs"]
mod eval_execution_projection;
#[path = "integration/foreground_docs_examples.rs"]
mod foreground_docs_examples;
