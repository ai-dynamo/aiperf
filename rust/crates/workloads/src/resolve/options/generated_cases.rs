// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The generated canonical option cases, run by the profile compiler's crate.
//!
//! Each `canonical_options!` block here declares `generated_cases;`, so its
//! descriptor tests are emitted as case functions in the declaring module —
//! they keep naming that module's private defaults, validators and
//! transforms — and their harness calls resolve through [`harness`]. This
//! crate sits below the profile compiler and cannot call it, so the command
//! host installs its compiler as the [`CanonicalOptionHarness`] and runs every
//! owner's [`owner_cases`]. This module and every owner's
//! `canonical_option_generated_cases` share one gate,
//! `any(test, feature = "test-util")` (the `canonical_options!` expansion emits
//! the same `cfg`): this crate's unit tests compile the cases, and the host
//! sees them through `test-util`, which only its dev-dependency enables.

use std::sync::OnceLock;

use anyhow::Result;
use serde_json::Value;

/// A YAML harness: compile a profile from an owner-section body plus extra
/// argv, returning the serialized resolved run request.
pub type YamlHarness = fn(&str, &[&str]) -> Result<Value>;

/// One generated case: its `owner::option::case` name and its body.
#[derive(Clone, Copy, Debug)]
pub struct GeneratedOptionCase {
    /// `owner::<option module>::<case>`, unique across every owner.
    pub name: &'static str,
    /// Runs the case; a failing case panics like the `#[test]` it replaces.
    pub run: fn(),
}

/// The profile compiler the generated cases run against.
///
/// Harnesses are named by the owner declarations (`compile_cli`,
/// `compile_endpoint_yaml`, ...); an implementation refuses a name it does not
/// provide by panicking, which fails the case that asked for it.
pub trait CanonicalOptionHarness: Sync {
    /// Compile a profile from CLI argv through the named CLI harness.
    fn compile_cli(&self, harness: &'static str, argv: &[&str]) -> Result<Value>;

    /// Compile a profile from an owner-section YAML body plus extra argv
    /// through the named YAML or document harness.
    fn compile_yaml(&self, harness: &'static str, body: &str, argv: &[&str]) -> Result<Value>;

    /// Compile through `harness` with environment variable `name` set to
    /// `value` (or unset) for the duration of the compile.
    fn compile_environment_yaml(
        &self,
        harness: YamlHarness,
        body: &str,
        argv: &[&str],
        name: &str,
        value: Option<&str>,
    ) -> Result<Value>;

    /// Compile through `harness` with one sweep coordinate at `path`.
    fn compile_sweep_yaml(
        &self,
        harness: YamlHarness,
        body: &str,
        argv: &[&str],
        path: &str,
        sample: &str,
    ) -> Result<Value>;

    /// Compile through `harness` with environment variable `name` set and
    /// one sweep coordinate at `path`.
    #[allow(clippy::too_many_arguments)]
    fn compile_environment_sweep_yaml(
        &self,
        harness: YamlHarness,
        body: &str,
        argv: &[&str],
        name: &str,
        value: Option<&str>,
        path: &str,
        sample: &str,
    ) -> Result<Value>;

    /// Assert whether the compiled run records `path` as authored.
    fn assert_generated_provenance(&self, document: &Value, path: &str, expected: bool);
}

static INSTALLED: OnceLock<&'static dyn CanonicalOptionHarness> = OnceLock::new();

/// Install the profile compiler every case runs against. The first
/// installation wins; later calls are ignored, so concurrent test threads may
/// all install the same harness.
pub fn install(harness: &'static dyn CanonicalOptionHarness) {
    let _ = INSTALLED.set(harness);
}

#[expect(
    clippy::expect_used,
    reason = "test harness contract: cases run only after `install`"
)]
fn installed() -> &'static dyn CanonicalOptionHarness {
    *INSTALLED
        .get()
        .expect("install the canonical option harness before running generated cases")
}

/// The harness functions the generated cases call, each forwarding to the
/// installed [`CanonicalOptionHarness`].
pub mod harness {
    use anyhow::Result;
    use serde_json::Value;

    use super::{YamlHarness, installed};

    macro_rules! cli_harnesses {
        ($($name:ident),* $(,)?) => {$(
            #[doc = concat!("The `", stringify!($name), "` CLI harness.")]
            pub fn $name(argv: &[&str]) -> Result<Value> {
                installed().compile_cli(stringify!($name), argv)
            }
        )*};
    }

    macro_rules! yaml_harnesses {
        ($($name:ident),* $(,)?) => {$(
            #[doc = concat!("The `", stringify!($name), "` YAML harness.")]
            pub fn $name(body: &str, argv: &[&str]) -> Result<Value> {
                installed().compile_yaml(stringify!($name), body, argv)
            }
        )*};
    }

    cli_harnesses!(
        compile_cli,
        compile_accuracy_cli,
        compile_benchmark_cli,
        compile_mlflow_cli,
        compile_multi_run_cli,
        compile_otel_cli,
        compile_wandb_cli,
    );

    yaml_harnesses!(
        compile_yaml,
        compile_accuracy_yaml,
        compile_artifacts_yaml,
        compile_benchmark_yaml,
        compile_content_server_yaml,
        compile_metrics_yaml,
        compile_mlflow_document,
        compile_mlflow_yaml,
        compile_multi_run_yaml,
        compile_otel_document,
        compile_otel_yaml,
        compile_root_yaml,
        compile_runtime_yaml,
        compile_server_metrics_yaml,
        compile_wandb_document,
        compile_wandb_yaml,
    );

    /// Compile through `harness` with one environment variable authored.
    pub fn compile_environment_yaml(
        harness: YamlHarness,
        body: &str,
        argv: &[&str],
        name: &str,
        value: Option<&str>,
    ) -> Result<Value> {
        installed().compile_environment_yaml(harness, body, argv, name, value)
    }

    /// Compile through `harness` with one sweep coordinate.
    pub fn compile_sweep_yaml(
        harness: YamlHarness,
        body: &str,
        argv: &[&str],
        path: &str,
        sample: &str,
    ) -> Result<Value> {
        installed().compile_sweep_yaml(harness, body, argv, path, sample)
    }

    /// Compile through `harness` with one environment variable and one sweep
    /// coordinate authored.
    pub fn compile_environment_sweep_yaml(
        harness: YamlHarness,
        body: &str,
        argv: &[&str],
        name: &str,
        value: Option<&str>,
        path: &str,
        sample: &str,
    ) -> Result<Value> {
        installed().compile_environment_sweep_yaml(harness, body, argv, name, value, path, sample)
    }

    /// Assert whether the compiled run records `path` as authored.
    pub fn assert_generated_provenance(document: &Value, path: &str, expected: bool) {
        installed().assert_generated_provenance(document, path, expected);
    }
}

/// Every `generated_cases;` owner block with its cases, in a stable order.
///
/// Hand-maintained: a block that declares `generated_cases;` still compiles
/// when it is left out of this list. The command host's
/// `every_generated_owner_runs` test catches that by deriving the declared
/// owners from this crate's source and comparing them against this list.
pub fn owner_cases() -> Vec<(&'static str, Vec<GeneratedOptionCase>)> {
    use crate::resolve::options::canonical_options as owners;
    vec![
        (
            "accuracy",
            owners::accuracy::canonical_option_generated_cases::cases(),
        ),
        (
            "artifacts",
            owners::artifacts::canonical_option_generated_cases::cases(),
        ),
        (
            "benchmark",
            owners::benchmark::canonical_option_generated_cases::cases(),
        ),
        (
            "content_server",
            owners::benchmark::content_server::canonical_option_generated_cases::cases(),
        ),
        (
            "endpoint",
            owners::endpoint::canonical_option_generated_cases::cases(),
        ),
        (
            "metrics",
            owners::metrics::canonical_option_generated_cases::cases(),
        ),
        (
            "mlflow",
            owners::mlflow::canonical_option_generated_cases::cases(),
        ),
        (
            "multi_run",
            owners::multi_run::canonical_option_generated_cases::cases(),
        ),
        (
            "otel",
            owners::otel::canonical_option_generated_cases::cases(),
        ),
        (
            "root",
            owners::root::canonical_option_generated_cases::cases(),
        ),
        (
            "runtime",
            owners::runtime::canonical_option_generated_cases::cases(),
        ),
        (
            "server_metrics",
            owners::server_metrics::canonical_option_generated_cases::cases(),
        ),
        (
            "wandb",
            owners::wandb::canonical_option_generated_cases::cases(),
        ),
    ]
}
