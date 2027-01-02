// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native accuracy benchmarks: dataset sources, prompt builders, and problem models.
//!
//! This module provides the [`AccuracyBenchmark`] trait, 11 native benchmark
//! implementations, the [`DatasetSource`] and [`DatasetResolver`] abstractions,
//! and the transport-neutral types that flow into the evaluator.
//!
//! Benchmarks consume a [`DatasetSource`] (split → rows) and produce
//! [`BenchmarkProblem`] objects carrying preformatted chat messages, generation
//! settings, and ground truth. The resolver that maps benchmark names to
//! concrete sources lives in [`crate::accuracy::dataset`].

mod bbh_assets;
mod benchmark;
mod declaration;
mod model;
mod resolver;
mod source;
mod suites;

pub use bbh_assets::{BBH_TASKS, bbh_cot_prompt, bbh_shot_prompt};
pub use benchmark::{AccuracyBenchmark, BenchmarkConfig};
pub use declaration::{
    BENCHMARK_REGISTRATIONS, BenchmarkMetadata, BenchmarkRegistration, benchmark_declarations,
};
pub use model::{BenchmarkProblem, DatasetSplit, GenerationConfig};
pub use resolver::{DatasetIdentity, DatasetResolver, ResolvedDataset};
pub use source::{DatasetSource, InMemoryDatasetSource, JsonDatasetSource};
pub use suites::{
    AIME_SYSTEM_PROMPT, Aime24Benchmark, Aime25Benchmark, AimeBenchmark, BIGBENCH_TASKS,
    BigBenchBenchmark, GpqaDiamondBenchmark, Gsm8kBenchmark, HELLASWAG_MAX_N_SHOTS,
    HellaSwagBenchmark, LcbCodeGenerationBenchmark, MMLU_PRO_CATEGORIES,
    MMLU_PRO_DEFAULT_MAX_TOKENS, MMLU_SUBJECTS, Math500Benchmark, MmluBenchmark, MmluProBenchmark,
    MmluProQuestion,
};

// Re-export shared types for `crate::accuracy::benchmarks::*` paths in submodules.
pub(crate) use crate::accuracy::AccuracyError;
