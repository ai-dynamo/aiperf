// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Static-accuracy benchmarks: benchmark datasets, problem selection and
//! prompt construction ([`benchmarks`]) and Hugging Face dataset acquisition
//! ([`dataset`]). Grading, the evaluator protocol and the grader-process pool
//! are `aiperf_results::accuracy`.

pub mod benchmarks;
pub mod dataset;
pub mod error;

pub use error::AccuracyError;
