// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Static admission of the authored accuracy selection.
//!
//! The oracle types `AccuracyConfig.benchmark` and `.grader` as its
//! `ExtensibleStrEnum` plugin enums (`plugin/enums.py:104-110` at
//! pin `62510dc2b`), so an id no registered plugin provides is a *config
//! load* error there, not a run-time one. The native port keeps the authored
//! ids as strings on the wire and resolves them through
//! [`AccuracyRegistry`], so without this check `aiperf config validate`
//! accepted an id that the published Config-v2 schema's
//! `AccuracyBenchmarkType`/`AccuracyGraderType` enums forbid and that no
//! evaluator can load.
//!
//! The registry — not the frozen schema artifact — is the authority: it is
//! the native analogue of the oracle's plugin registry, so a natively
//! registered extension is admitted here exactly as a Python plugin
//! registration is admitted there. The published Config-v2 schema
//! publishes the builtin inventory, and the parity test in
//! `aiperf`'s `config_validate` integration test pins the two sets
//! equal so the published enum cannot drift from what this admits.
//!
//! The supervised Python fallback does not widen the admitted set: its worker
//! loads from a fixed registration table
//! (the Python `AccuracyWorker` shim) covering the same builtin
//! benchmarks, so an id outside the registry is unloadable on both backends.

use crate::capture::accuracy::registry::AccuracyRegistry;
use aiperf_core::config::model::BenchmarkConfig;
use anyhow::{Result, bail};

/// Reject an authored accuracy benchmark or grader id the native registry
/// does not register.
///
/// Runs at static admission (`Coordinator::validate_run_static`), which is the
/// single seam shared by `aiperf config validate`, `aiperf config expand`,
/// direct execution, and authenticated worker-group entry, so every entry
/// point fails the same way before any work starts.
pub fn validate_accuracy_selection(cfg: &BenchmarkConfig) -> Result<()> {
    let Some(accuracy) = cfg.accuracy.as_ref() else {
        return Ok(());
    };
    let registry = AccuracyRegistry::builtin();
    if !registry.has_benchmark(&accuracy.benchmark) {
        bail!(
            "accuracy.benchmark: unknown accuracy benchmark {:?}; available benchmarks: {}",
            accuracy.benchmark,
            registry.benchmark_names().collect::<Vec<_>>().join(", ")
        );
    }
    if let Some(grader) = accuracy.grader.as_deref()
        && !registry.has_grader(grader)
    {
        bail!(
            "accuracy.grader: unknown accuracy grader {grader:?}; available graders: {}",
            registry.grader_names().collect::<Vec<_>>().join(", ")
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use aiperf_core::config::model::BenchmarkConfig;
    use aiperf_core::config::model::config::Accuracy;

    use super::validate_accuracy_selection;

    fn cfg_with(benchmark: &str, grader: Option<&str>) -> BenchmarkConfig {
        BenchmarkConfig {
            accuracy: Some(Accuracy {
                benchmark: benchmark.to_owned(),
                enable_cot: None,
                grader: grader.map(str::to_owned),
                grader_engine: None,
                n_shots: None,
                system_prompt: None,
                tasks: None,
                verbose: false,
            }),
            ..BenchmarkConfig::default()
        }
    }

    #[test]
    fn registered_benchmark_and_grader_are_admitted() {
        validate_accuracy_selection(&cfg_with("gsm8k", Some("exact_match")))
            .expect("a registered benchmark and grader are admitted");
    }

    #[test]
    fn every_declared_benchmark_spelling_is_admitted() {
        let registry = crate::capture::accuracy::registry::AccuracyRegistry::builtin();
        for benchmark in registry.benchmark_spellings() {
            validate_accuracy_selection(&cfg_with(benchmark, None))
                .unwrap_or_else(|error| panic!("{benchmark} must be admitted: {error}"));
        }
        validate_accuracy_selection(&cfg_with("MMLU", None))
            .expect("case-normalized canonical spellings are admitted");
    }

    #[test]
    fn unregistered_benchmark_is_refused_with_the_available_inventory() {
        let error = validate_accuracy_selection(&cfg_with("not-a-real-benchmark", None))
            .expect_err("an unregistered benchmark is refused");
        let message = error.to_string();
        assert!(message.contains("accuracy.benchmark"), "{message}");
        assert!(message.contains("not-a-real-benchmark"), "{message}");
        assert!(message.contains("available benchmarks:"), "{message}");
        assert!(message.contains("gsm8k"), "{message}");
    }

    #[test]
    fn unregistered_grader_is_refused_with_the_available_inventory() {
        let error = validate_accuracy_selection(&cfg_with("gsm8k", Some("not-a-grader")))
            .expect_err("an unregistered grader is refused");
        let message = error.to_string();
        assert!(message.contains("accuracy.grader"), "{message}");
        assert!(message.contains("not-a-grader"), "{message}");
        assert!(message.contains("available graders:"), "{message}");
    }

    #[test]
    fn absent_accuracy_section_is_admitted() {
        validate_accuracy_selection(&BenchmarkConfig::default())
            .expect("a run without accuracy is admitted");
    }
}
