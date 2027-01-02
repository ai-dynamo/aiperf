// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Link-time declarations for native accuracy benchmarks.
//!
//! The [`AccuracyBenchmark`] extension seam owns its registration slice: each
//! benchmark declares its own record here, and the runtime registry reads the
//! collected set through [`benchmark_declarations`]. A linked record is inert
//! until a consumer reads the slice.

use linkme::distributed_slice;

use aiperf_core::registry::declaration_origin::DeclarationOrigin;

use crate::accuracy::benchmarks::{
    AIME_SYSTEM_PROMPT, AccuracyBenchmark, Aime24Benchmark, Aime25Benchmark, AimeBenchmark,
    BigBenchBenchmark, GpqaDiamondBenchmark, Gsm8kBenchmark, HellaSwagBenchmark,
    LcbCodeGenerationBenchmark, Math500Benchmark, MmluBenchmark, MmluProBenchmark,
};

/// Static defaults and aliases for one benchmark plugin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BenchmarkMetadata {
    /// Canonical CLI/report name.
    pub name: &'static str,
    /// Product plugin id: the id `aiperf plugins accuracy_benchmark` lists and
    /// the oracle's `plugins.yaml` key for the same benchmark.
    pub plugin_id: &'static str,
    /// Alternate accepted spellings.
    pub aliases: &'static [&'static str],
    /// Default registered grader.
    pub default_grader: &'static str,
    /// Default few-shot count.
    pub default_n_shots: usize,
    /// Default chain-of-thought policy.
    pub default_enable_cot: bool,
    /// Default system prompt, if the reference injects one.
    pub default_system_prompt: Option<&'static str>,
}

/// Link-time declaration for one native accuracy benchmark factory.
#[derive(Clone, Copy)]
pub struct BenchmarkRegistration {
    /// Stable declaration identity for deterministic ordering and diagnostics.
    pub origin: DeclarationOrigin,
    /// Benchmark defaults and aliases.
    pub metadata: &'static BenchmarkMetadata,
    /// Fresh concrete trait implementation.
    pub factory: fn() -> Box<dyn AccuracyBenchmark>,
}

/// Link-time declarations for native accuracy benchmark factories.
///
/// Public so a statically linked extension crate outside this workspace can
/// declare its own benchmark, exactly as `aiperf_results::accuracy::graders` declares
/// graders against `aiperf_results::accuracy::GRADER_REGISTRATIONS`. The declaration is inert
/// until a consumer reads the slice; [`benchmark_declarations`] is that read,
/// and `AccuracyRegistry::builtin` (the registry `NativeEvaluator` builds)
/// therefore resolves a linked third-party benchmark by name.
#[distributed_slice]
pub static BENCHMARK_REGISTRATIONS: [BenchmarkRegistration];

/// Every benchmark declaration linked into this executable, deterministically ordered.
pub fn benchmark_declarations() -> Vec<&'static BenchmarkRegistration> {
    let mut declarations = BENCHMARK_REGISTRATIONS.iter().collect::<Vec<_>>();
    declarations.sort_by_key(|registration| (registration.metadata.name, registration.origin));
    declarations
}

macro_rules! accuracy_benchmark_declaration {
    ($registration:ident, $metadata:expr, $constructor:expr) => {
        #[linkme::distributed_slice(
            $crate::accuracy::benchmarks::declaration::BENCHMARK_REGISTRATIONS
        )]
        static $registration: $crate::accuracy::benchmarks::declaration::BenchmarkRegistration =
            $crate::accuracy::benchmarks::declaration::BenchmarkRegistration {
                origin: aiperf_core::registry::declaration_origin::DeclarationOrigin {
                    module: module_path!(),
                    line: line!(),
                    column: column!(),
                    implementation: stringify!($constructor),
                },
                metadata: $metadata,
                factory: || Box::new($constructor),
            };
    };
}

static MMLU_PRO: BenchmarkMetadata = BenchmarkMetadata {
    name: "mmlu-pro",
    plugin_id: "mmlu_pro",
    aliases: &["mmlu_pro"],
    default_grader: "mmlu-pro",
    default_n_shots: 5,
    default_enable_cot: true,
    default_system_prompt: None,
};
static MMLU: BenchmarkMetadata = BenchmarkMetadata {
    name: "mmlu",
    plugin_id: "mmlu",
    aliases: &[],
    default_grader: "multiple-choice",
    default_n_shots: 5,
    default_enable_cot: false,
    default_system_prompt: None,
};
static AIME: BenchmarkMetadata = BenchmarkMetadata {
    name: "aime",
    plugin_id: "aime",
    aliases: &[],
    default_grader: "math",
    default_n_shots: 8,
    default_enable_cot: true,
    default_system_prompt: Some(AIME_SYSTEM_PROMPT),
};
static HELLASWAG: BenchmarkMetadata = BenchmarkMetadata {
    name: "hellaswag",
    plugin_id: "hellaswag",
    aliases: &[],
    default_grader: "exact-match",
    default_n_shots: 10,
    default_enable_cot: false,
    default_system_prompt: None,
};
static BIGBENCH: BenchmarkMetadata = BenchmarkMetadata {
    name: "bigbench",
    plugin_id: "bigbench",
    aliases: &["bbh", "bigbench-hard"],
    default_grader: "exact-match",
    default_n_shots: 3,
    default_enable_cot: true,
    default_system_prompt: None,
};
static AIME24: BenchmarkMetadata = BenchmarkMetadata {
    name: "aime24",
    plugin_id: "aime24",
    aliases: &["aime-2024"],
    default_grader: "expression",
    default_n_shots: 0,
    default_enable_cot: false,
    default_system_prompt: None,
};
static AIME25: BenchmarkMetadata = BenchmarkMetadata {
    name: "aime25",
    plugin_id: "aime25",
    aliases: &["aime-2025"],
    default_grader: "expression",
    default_n_shots: 0,
    default_enable_cot: false,
    default_system_prompt: None,
};
static MATH_500: BenchmarkMetadata = BenchmarkMetadata {
    name: "math-500",
    plugin_id: "math_500",
    aliases: &["math_500"],
    default_grader: "latex",
    default_n_shots: 0,
    default_enable_cot: false,
    default_system_prompt: None,
};
static GSM8K: BenchmarkMetadata = BenchmarkMetadata {
    name: "gsm8k",
    plugin_id: "gsm8k",
    aliases: &[],
    default_grader: "gsm8k",
    default_n_shots: 0,
    default_enable_cot: false,
    default_system_prompt: None,
};
static GPQA: BenchmarkMetadata = BenchmarkMetadata {
    name: "gpqa-diamond",
    plugin_id: "gpqa_diamond",
    aliases: &["gpqa_diamond"],
    default_grader: "gpqa",
    default_n_shots: 0,
    default_enable_cot: false,
    default_system_prompt: None,
};
static LCB: BenchmarkMetadata = BenchmarkMetadata {
    name: "lcb-codegeneration",
    plugin_id: "lcb_codegeneration",
    aliases: &["lcb_codegeneration", "lcb:codegeneration"],
    default_grader: "code-execution",
    default_n_shots: 0,
    default_enable_cot: false,
    default_system_prompt: None,
};

accuracy_benchmark_declaration!(MMLU_PRO_REGISTRATION, &MMLU_PRO, MmluProBenchmark);
accuracy_benchmark_declaration!(MMLU_REGISTRATION, &MMLU, MmluBenchmark);
accuracy_benchmark_declaration!(AIME_REGISTRATION, &AIME, AimeBenchmark);
accuracy_benchmark_declaration!(HELLASWAG_REGISTRATION, &HELLASWAG, HellaSwagBenchmark);
accuracy_benchmark_declaration!(BIGBENCH_REGISTRATION, &BIGBENCH, BigBenchBenchmark);
accuracy_benchmark_declaration!(AIME24_REGISTRATION, &AIME24, Aime24Benchmark);
accuracy_benchmark_declaration!(AIME25_REGISTRATION, &AIME25, Aime25Benchmark);
accuracy_benchmark_declaration!(MATH_500_REGISTRATION, &MATH_500, Math500Benchmark);
accuracy_benchmark_declaration!(GSM8K_REGISTRATION, &GSM8K, Gsm8kBenchmark);
accuracy_benchmark_declaration!(GPQA_REGISTRATION, &GPQA, GpqaDiamondBenchmark);
accuracy_benchmark_declaration!(LCB_REGISTRATION, &LCB, LcbCodeGenerationBenchmark);
