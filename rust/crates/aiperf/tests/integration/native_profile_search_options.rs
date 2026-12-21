// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Static-sweep, multi-run, adaptive-search, and recipe frontend behavior.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

#[cfg(unix)]
use crate::adaptive_fixture;

#[cfg(unix)]
use adaptive_fixture::installed_adaptive_fixture;
#[cfg(unix)]
use adaptive_fixture::installed_adaptive_fixture_with_path;

/// Spawn with a bounded retry on transient ETXTBSY: exec'ing a binary the
/// host filesystem still has open for write (a just-copied fixture binary, or
/// the target-dir binary being relinked under a parallel build) fails with
/// `ExecutableFileBusy` for a brief window on loaded machines and then
/// succeeds unchanged.
fn spawn_output(command: &mut Command) -> Output {
    let mut attempt = 0;
    loop {
        match command.output() {
            Ok(output) => return output,
            Err(error)
                if error.kind() == std::io::ErrorKind::ExecutableFileBusy && attempt < 10 =>
            {
                attempt += 1;
                std::thread::sleep(std::time::Duration::from_millis(100 * attempt));
            }
            Err(error) => panic!("spawn native profile: {error}"),
        }
    }
}

fn run_profile(artifact_dir: &Path, extra: &[&str]) -> Output {
    spawn_output(
        Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args([
            "profile",
            "--model",
            "mock-model",
            "--tokenizer",
            "builtin",
            "--dry-run",
            "--dry-run-clock",
            "sim",
            "--output-artifact-dir",
            artifact_dir.to_str().expect("UTF-8 artifact path"),
        ])
        .args(extra),
    )
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// Both streams joined: the run log is mirrored to stdout and a subset of it
/// to stderr, so a diagnostic may land on either.
fn combined(output: &Output) -> String {
    let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
    text.push_str(&stderr(output));
    text
}

#[test]
fn log_level_requires_one_enumerated_value() {
    for extra in [vec!["--log-level"], vec!["--log-level", "not-a-level"]] {
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_profile(artifacts.path(), &extra);
        let message = stderr(&output);
        assert!(!output.status.success(), "{message}");
        assert!(message.contains("--log-level"), "{message}");
        assert!(message.contains("trace"), "{message}");
        assert!(message.contains("critical"), "{message}");
    }
}

const SWEEPFLAGS_BASE: &str = "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {url: http://localhost:8000, streaming: true}\n  dataset: {prompts: {isl: 128, osl: 64}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n";

/// An unregistered `--search-recipe` is refused with the accepted catalog, the
/// way the oracle's `TypeNotFoundError` lists the category's available types.
#[test]
fn unknown_search_recipe_names_the_accepted_catalog() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(artifacts.path(), &["--search-recipe", "no-such-recipe"]);
    let message = stderr(&output);

    assert!(!output.status.success(), "{message}");
    assert!(
        message.contains("--search-recipe is not a registered native recipe"),
        "{message}"
    );
    assert!(message.contains("\"no-such-recipe\""), "{message}");
    assert!(message.contains("available recipes"), "{message}");
    for name in [
        "concurrency-ramp",
        "decode-itl-curve",
        "max-concurrency-under-sla",
        "max-goodput-under-slo",
        "max-throughput-itl-sla",
        "max-throughput-ttft-sla",
        "pareto-sweep",
        "prefill-ttft-curve",
    ] {
        assert!(message.contains(name), "{name} missing from: {message}");
    }
}

/// Environment substitution expands string values only, never mapping keys or
/// YAML syntax, mirroring the oracle's env-var substitution (pinned natively by
/// `config_v2_parity_environment_values_are_not_yaml_syntax`). The environment
/// therefore supplies the sweep's `type` value: `aiperf profile` classifies
/// the sweep AFTER substitution, exactly like `aiperf config validate`
/// (`analyze_config_v2_source`) and the oracle's loader, which substitutes
/// values on the parsed tree ahead of validation. CLI controls that cannot
/// merge into a file sweep must still be rejected against the expanded sweep
/// rather than silently accepted. These two rejections key off the sweep's
/// PRESENCE, which the environment can never produce — keys are never
/// expanded — so they pin the same diagnostics the literal-sweep
/// `config_sweepflags_define_once_messages_name_each_cli_authority` pins.
/// The environment-dependent classification itself, including the magic-list
/// merge the expanded grid/zip type admits, is pinned by
/// `config_sweepflags_environment_expanded_sweep_type_drives_classification`.
#[test]
fn config_sweepflags_environment_expanded_sweep_rejects_unmerged_cli_controls() {
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("environment-expanded.yaml");
    fs::write(
        &config,
        format!("{SWEEPFLAGS_BASE}sweep:\n  type: ${{SWEEPFLAGS_TYPE}}\n  parameters: {{concurrency: [1, 2]}}\n"),
    )
    .unwrap();
    for (flags, message) in [
        (
            vec![
                "--variant",
                "low:concurrency=3",
                "--variant",
                "high:concurrency=4",
            ],
            "--variant/--sweep-variant declares its own scenarios sweep and cannot be combined with the sweep the config file declares or that --search-* flags build. Remove one.",
        ),
        (
            vec![
                "--search-recipe",
                "concurrency-ramp",
                "--concurrency-max",
                "4",
            ],
            "--search-recipe defines its own sweep and cannot be combined with the sweep the config file declares; remove one",
        ),
    ] {
        let artifacts = tempfile::tempdir().unwrap();
        let output = spawn_output(
            Command::new(crate::native_executable::binary(env!(
                "CARGO_BIN_EXE_aiperf"
            )))
            .args([
                "profile",
                "--config",
                config.to_str().unwrap(),
                "--tokenizer",
                "builtin",
                "--dry-run",
                "--dry-run-clock",
                "sim",
                "--output-artifact-dir",
                artifacts.path().to_str().unwrap(),
            ])
            .args(flags)
            .env("SWEEPFLAGS_TYPE", "grid"),
        );
        assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
        assert!(stderr(&output).contains(message), "{}", stderr(&output));
        assert!(root_summaries(artifacts.path()).is_empty());
    }
}

/// The companion refusal, pinned for oracle parity rather than hardening:
/// the oracle substitutes values only (`{k: substitute_env_vars(v, ...)}`
/// passes keys through unchanged), so an environment
/// reference in a mapping key is never expanded and a literal `${...}` key
/// fails the strict envelope decode as an unknown field that names the
/// placeholder. Expanding keys on the parsed tree could not become an
/// injection vector — a substituted value cannot turn into YAML structure
/// there (raw-TEXT splicing, which could do so in values as
/// much as keys, is not used) — it would only diverge from the oracle.
#[test]
fn config_sweepflags_environment_reference_keys_are_refused() {
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("environment-key.yaml");
    fs::write(
        &config,
        format!("{SWEEPFLAGS_BASE}${{SWEEPFLAGS_BLOCKNAME}}:\n  type: grid\n  parameters: {{concurrency: [1, 2]}}\n"),
    )
    .unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let output = spawn_output(
        Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args([
            "profile",
            "--config",
            config.to_str().unwrap(),
            "--tokenizer",
            "builtin",
            "--dry-run",
            "--dry-run-clock",
            "sim",
            "--output-artifact-dir",
            artifacts.path().to_str().unwrap(),
        ])
        .env("SWEEPFLAGS_BLOCKNAME", "sweep"),
    );
    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
    assert!(
        stderr(&output).contains("unknown field `${SWEEPFLAGS_BLOCKNAME}`"),
        "{}",
        stderr(&output)
    );
    assert!(root_summaries(artifacts.path()).is_empty());
}

/// The discriminating half of the env-expanded sweep contract: the profile
/// path classifies the sweep from the environment-SUBSTITUTED type, so an
/// env-valued `sweep.type` behaves exactly like its literal spelling —
/// grid/zip materialize their coordinates, magic lists merge into them
/// with grid taking the Cartesian product and zip pairing
/// pointwise, a bogus value is rejected by its expanded name, and a missing
/// variable without a default fails closed. `aiperf config validate` must
/// agree on the same file in every case: both paths substitute the
/// environment before classifying the sweep. Each of these cases fails or
/// diverges when the prechecks read the raw, unexpanded text (the regression
/// this test pins against).
#[test]
fn config_sweepflags_environment_expanded_sweep_type_drives_classification() {
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("environment-type.yaml");
    // The authored axis uses the phases path spelling so the `--concurrency`
    // magic list merges alongside it instead of colliding with the singular
    // `concurrency` alias (pinned by
    // `config_sweepflags_singular_alias_collision_is_not_silently_collapsed`).
    fs::write(
        &config,
        format!("{SWEEPFLAGS_BASE}sweep:\n  type: ${{SWEEPFLAGS_TYPE}}\n  parameters:\n    phases.profiling.requests: [1, 2]\n"),
    )
    .unwrap();
    let profile = |flags: &[&str], value: Option<&str>| {
        let artifacts = tempfile::tempdir().unwrap();
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command
            .args([
                "profile",
                "--config",
                config.to_str().unwrap(),
                "--tokenizer",
                "builtin",
                "--dry-run",
                "--dry-run-clock",
                "sim",
                "--output-artifact-dir",
                artifacts.path().to_str().unwrap(),
            ])
            .args(flags)
            .env_remove("SWEEPFLAGS_TYPE");
        if let Some(value) = value {
            command.env("SWEEPFLAGS_TYPE", value);
        }
        (spawn_output(&mut command), artifacts)
    };
    let run_validate = |value: Option<&str>| {
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command
            .args(["config", "validate", config.to_str().unwrap()])
            .env_remove("SWEEPFLAGS_TYPE");
        if let Some(value) = value {
            command.env("SWEEPFLAGS_TYPE", value);
        }
        spawn_output(&mut command)
    };
    // grid/zip materialize from the expanded type, with the authored axis
    // alone and after a magic-list merge — the same shapes
    // `config_sweepflags_magic_lists_overwrite_and_extend_file_grid_and_zip`
    // pins for the literal spellings.
    for (value, flags, expected_runs) in [
        (Some("grid"), vec![], 2),
        (Some("zip"), vec![], 2),
        (Some("grid"), vec!["--concurrency", "3,4"], 4),
        (Some("zip"), vec!["--concurrency", "3,4"], 2),
    ] {
        let (output, artifacts) = profile(&flags, value);
        assert!(
            output.status.success(),
            "{value:?} {flags:?}: {}",
            stderr(&output)
        );
        assert_eq!(
            root_summaries(artifacts.path()).len(),
            expected_runs,
            "{value:?} {flags:?}"
        );
        let validate = run_validate(value);
        assert!(
            validate.status.success(),
            "validate must agree with profile for {value:?}: {}",
            stderr(&validate)
        );
    }
    // An unknown value is rejected by its EXPANDED name, and validate
    // rejects the same file with the same message.
    for (flags, message) in [
        (vec![], "unknown sweep type \"bogus\""),
        (
            vec!["--concurrency", "3,4"],
            "sweep.parameters: extra inputs are not permitted for this sweep type",
        ),
    ] {
        let (output, artifacts) = profile(&flags, Some("bogus"));
        assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
        assert!(stderr(&output).contains(message), "{}", stderr(&output));
        assert!(root_summaries(artifacts.path()).is_empty());
    }
    let validate = run_validate(Some("bogus"));
    assert_eq!(validate.status.code(), Some(1), "{}", stderr(&validate));
    assert!(
        stderr(&validate).contains("unknown sweep type \"bogus\""),
        "{}",
        stderr(&validate)
    );
    // A missing variable without a default fails closed; validate fails the
    // same file the same way.
    let (output, artifacts) = profile(&[], None);
    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
    assert!(
        stderr(&output).contains("missing Config-v2 environment variable \"SWEEPFLAGS_TYPE\""),
        "{}",
        stderr(&output)
    );
    assert!(root_summaries(artifacts.path()).is_empty());
    let validate = run_validate(None);
    assert_eq!(validate.status.code(), Some(1), "{}", stderr(&validate));
    assert!(
        stderr(&validate).contains("missing Config-v2 environment variable \"SWEEPFLAGS_TYPE\""),
        "{}",
        stderr(&validate)
    );
}

/// `${VAR:default}` takes the authored default when the variable is absent:
/// the sweep classifies and runs as the default grid, exactly as
/// `aiperf config validate` accepts the same file.
#[test]
fn config_sweepflags_environment_defaulted_sweep_type_runs() {
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("environment-defaulted.yaml");
    fs::write(
        &config,
        format!("{SWEEPFLAGS_BASE}sweep:\n  type: ${{SWEEPFLAGS_TYPE:grid}}\n  parameters:\n    phases.profiling.requests: [1, 2]\n"),
    )
    .unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let output = spawn_output(
        Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args([
            "profile",
            "--config",
            config.to_str().unwrap(),
            "--tokenizer",
            "builtin",
            "--dry-run",
            "--dry-run-clock",
            "sim",
            "--output-artifact-dir",
            artifacts.path().to_str().unwrap(),
        ])
        .env_remove("SWEEPFLAGS_TYPE"),
    );
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(root_summaries(artifacts.path()).len(), 2);
    let validate = spawn_output(
        Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(["config", "validate", config.to_str().unwrap()])
        .env_remove("SWEEPFLAGS_TYPE"),
    );
    assert!(validate.status.success(), "{}", stderr(&validate));
}

/// The envelope `noSweepTable` flag is classified from the
/// environment-substituted document, exactly like `aiperf config validate`
/// (`analyze_config_v2_source`) and the oracle's loader (which substitutes
/// values on the parsed tree ahead of validation): an environment-valued
/// `noSweepTable: ${FLAG}` is accepted when the variable supplies a boolean
/// and rejected when it does not, and a missing variable fails closed in
/// both commands. Reading the raw, unexpanded tree rejected the `${FLAG}`
/// placeholder string that both of those accept (the regression this test
/// pins against).
#[test]
fn config_no_sweep_table_environment_expanded_value_agrees_with_validate() {
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("environment-no-sweep-table.yaml");
    fs::write(
        &config,
        format!("{SWEEPFLAGS_BASE}noSweepTable: ${{NO_SWEEP_TABLE_FLAG}}\n"),
    )
    .unwrap();
    let profile = |value: Option<&str>| {
        let artifacts = tempfile::tempdir().unwrap();
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command
            .args([
                "profile",
                "--config",
                config.to_str().unwrap(),
                "--tokenizer",
                "builtin",
                "--dry-run",
                "--dry-run-clock",
                "sim",
                "--output-artifact-dir",
                artifacts.path().to_str().unwrap(),
            ])
            .env_remove("NO_SWEEP_TABLE_FLAG");
        if let Some(value) = value {
            command.env("NO_SWEEP_TABLE_FLAG", value);
        }
        (spawn_output(&mut command), artifacts)
    };
    let run_validate = |value: Option<&str>| {
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command
            .args(["config", "validate", config.to_str().unwrap()])
            .env_remove("NO_SWEEP_TABLE_FLAG");
        if let Some(value) = value {
            command.env("NO_SWEEP_TABLE_FLAG", value);
        }
        spawn_output(&mut command)
    };
    // A boolean-valued variable is accepted by both commands (the raw-tree
    // read rejected its `${...}` placeholder as "got string").
    for value in ["true", "false"] {
        let (output, artifacts) = profile(Some(value));
        assert!(output.status.success(), "{value}: {}", stderr(&output));
        assert_eq!(root_summaries(artifacts.path()).len(), 1, "{value}");
        let validate = run_validate(Some(value));
        assert!(
            validate.status.success(),
            "validate must agree with profile for {value}: {}",
            stderr(&validate)
        );
    }
    // A non-boolean value is rejected by both commands; the profile message
    // names the envelope field.
    let (output, artifacts) = profile(Some("bogus"));
    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
    assert!(
        stderr(&output).contains("noSweepTable"),
        "{}",
        stderr(&output)
    );
    assert!(root_summaries(artifacts.path()).is_empty());
    let validate = run_validate(Some("bogus"));
    assert_eq!(validate.status.code(), Some(1), "{}", stderr(&validate));
    // A missing variable without a default fails closed in both commands.
    let (output, artifacts) = profile(None);
    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
    assert!(
        stderr(&output).contains("missing Config-v2 environment variable \"NO_SWEEP_TABLE_FLAG\""),
        "{}",
        stderr(&output)
    );
    assert!(root_summaries(artifacts.path()).is_empty());
    let validate = run_validate(None);
    assert_eq!(validate.status.code(), Some(1), "{}", stderr(&validate));
    assert!(
        stderr(&validate)
            .contains("missing Config-v2 environment variable \"NO_SWEEP_TABLE_FLAG\""),
        "{}",
        stderr(&validate)
    );
}

#[test]
fn config_sweepflags_recipe_companions_are_named_and_cli_only_remains_inert() {
    for (flag, value) in [
        ("--concurrency-max", "4"),
        ("--concurrency-min", "1"),
        ("--concurrency-steps", "2"),
        ("--degradation-metric-tag", "request_latency"),
        ("--degradation-stat", "p99"),
        ("--degradation-threshold", "0.2"),
        ("--e2e-sla-ms", "100"),
        ("--error-rate-sla", "0.1"),
        ("--isl-max", "256"),
        ("--isl-min", "128"),
        ("--isl-osl-pairs", "128/64,256/128"),
        ("--isl-steps", "2"),
        ("--itl-sla-ms", "100"),
        ("--osl-max", "128"),
        ("--osl-min", "64"),
        ("--osl-steps", "2"),
        ("--search-style", "grid"),
        ("--slo-attainment-fraction", "0.9"),
        ("--tpot-sla-ms", "100"),
        ("--ttft-sla-ms", "100"),
    ] {
        let config_dir = tempfile::tempdir().unwrap();
        let config = config_dir.path().join("base.yaml");
        fs::write(&config, SWEEPFLAGS_BASE).unwrap();
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_profile(
            artifacts.path(),
            &["--config", config.to_str().unwrap(), flag, value],
        );
        assert_eq!(output.status.code(), Some(1), "{flag}: {}", stderr(&output));
        assert!(stderr(&output).contains(&format!("Sweep flags passed with --config cannot take effect: {flag} requires --search-recipe; it is an input to a search recipe and nothing else reads it")), "{flag}: {}", stderr(&output));
        assert!(root_summaries(artifacts.path()).is_empty());
        let cli_artifacts = tempfile::tempdir().unwrap();
        let output = run_profile(cli_artifacts.path(), &["--request-count", "1", flag, value]);
        assert!(output.status.success(), "{flag}: {}", stderr(&output));
        // The CLI-only run stays valid, but the flag cannot pass silently: it
        // is read only by a search recipe, so the run names it. Without this a
        // user who authored a concurrency range here gets one phase at the
        // default concurrency while the summary presents it as the result.
        assert!(
            combined(&output).contains(&format!("{flag} has no effect without --search-recipe")),
            "{flag}: {}",
            combined(&output)
        );
    }
}

/// A CLI-only invocation that names several search-recipe inputs reports them
/// together, in the aggregated-diagnostic order, and still runs.
#[test]
fn cli_only_sweep_flags_are_named_together_and_the_run_still_proceeds() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--request-count",
            "1",
            "--concurrency-min",
            "1",
            "--concurrency-max",
            "64",
            "--concurrency-steps",
            "8",
        ],
    );
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(
        combined(&output).contains(
            "--concurrency-max, --concurrency-min, --concurrency-steps have no effect without \
             --search-recipe"
        ),
        "{}",
        combined(&output)
    );
    assert!(
        combined(&output).contains("sweep with list-valued flags (e.g. --concurrency 1,2,4)"),
        "{}",
        combined(&output)
    );
}

#[test]
fn config_sweepflags_aggregate_companion_errors_in_oracle_order() {
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("base.yaml");
    fs::write(&config, SWEEPFLAGS_BASE).unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--config",
            config.to_str().unwrap(),
            "--ttft-sla-ms",
            "100",
            "--concurrency-min",
            "1",
            "--convergence-stat",
            "p99",
            "--search-sla",
            "request_latency:p99:lt:100",
            "--search-sla-tier",
            "fast:request_latency:p99:lt:100",
            "--sweep-type",
            "grid",
        ],
    );
    assert_eq!(output.status.code(), Some(1));
    assert!(stderr(&output).contains(concat!(
        "Sweep flags passed with --config cannot take effect: ",
        "--concurrency-min requires --search-recipe; it is an input to a search recipe and nothing else reads it; ",
        "--ttft-sla-ms requires --search-recipe; it is an input to a search recipe and nothing else reads it; ",
        "--convergence-stat requires --convergence-metric or a multi_run.convergence block in the config file; ",
        "--search-sla requires --search-recipe or --search-space; it filters a search's results. To filter the config file's sweep, set sweep.slaFilters there; ",
        "--search-sla-tier requires an adaptive search: --search-space, or a --search-recipe that expands to one; ",
        "--sweep-type requires list-valued flags to sweep over (e.g. --concurrency 1,2,4)"
    )), "{}", stderr(&output));
    assert!(root_summaries(artifacts.path()).is_empty());
}

/// These orphan convergence and filter flags remain valid without `--config`,
/// but a successful run names what it dropped. This does not claim exhaustive
/// coverage of every config-path refusal or every CLI-only no-op.
///
/// The CLI-only path warns for recipe inputs, search filters, and convergence
/// details under each family's own gate. A user who writes `--convergence-mode cv`
/// expects an early stop and otherwise gets a plain multi-run presented as the
/// result, which is the same silent-drop failure the recipe-input warning
/// exists to close.
#[test]
fn cli_only_sweepflags_orphan_convergence_and_filters_are_named() {
    for (flags, expected) in [
        (
            vec!["--convergence-mode", "cv"],
            concat!(
                "--convergence-mode has no effect without --convergence-metric: ",
                "it configures an early stop and nothing else reads it."
            ),
        ),
        (
            vec!["--convergence-stat", "p99"],
            concat!(
                "--convergence-stat has no effect without --convergence-metric: ",
                "it configures an early stop and nothing else reads it."
            ),
        ),
        (
            vec!["--convergence-threshold", "0.1"],
            concat!(
                "--convergence-threshold has no effect without --convergence-metric: ",
                "it configures an early stop and nothing else reads it."
            ),
        ),
        (
            vec![
                "--convergence-mode",
                "cv",
                "--convergence-stat",
                "p99",
                "--convergence-threshold",
                "0.1",
            ],
            concat!(
                "--convergence-mode, --convergence-stat, --convergence-threshold have no effect ",
                "without --convergence-metric: they configure an early stop and nothing else ",
                "reads them."
            ),
        ),
        (
            vec!["--search-sla", "request_latency:p99:lt:100"],
            // A scalar SLA filter is consumed by any search, including a static
            // grid recipe (`concurrency-ramp`), so the headline must not demand
            // an adaptive one.
            concat!(
                "--search-sla has no effect without a search: ",
                "it filters a search's results and nothing else reads it."
            ),
        ),
        (
            vec![
                "--search-sla-tier",
                "fast:request_latency:p99:lt:100",
                "--search-sla-tier",
                "slow:request_latency:p99:lt:200",
            ],
            concat!(
                "--search-sla-tier has no effect without an adaptive search: ",
                "it filters a search's results and nothing else reads it."
            ),
        ),
        (
            vec!["--convergence-mode", "cv", "--convergence-stat", "p99"],
            concat!(
                "--convergence-mode, --convergence-stat have no effect without ",
                "--convergence-metric: they configure an early stop and nothing else reads them."
            ),
        ),
        (
            vec![
                "--search-sla",
                "request_latency:p99:lt:100",
                "--search-sla-tier",
                "fast:request_latency:p99:lt:100",
                "--search-sla-tier",
                "slow:request_latency:p99:lt:200",
            ],
            concat!(
                "--search-sla, --search-sla-tier have no effect without an adaptive search: ",
                "they filter a search's results and nothing else reads them."
            ),
        ),
    ] {
        let artifacts = tempfile::tempdir().unwrap();
        let mut args = vec!["--request-count", "1"];
        args.extend(flags.iter().copied());
        let output = run_profile(artifacts.path(), &args);
        // Nothing is refused: the run is valid and still produces its result.
        assert!(output.status.success(), "{flags:?}: {}", stderr(&output));
        assert_eq!(root_summaries(artifacts.path()).len(), 1);
        assert!(
            combined(&output).contains(expected),
            "{flags:?}: {}",
            combined(&output)
        );
        let message = combined(&output);
        if flags.contains(&"--search-sla-tier") {
            assert!(message.contains("sweep.slaTiers"), "{message}");
            assert!(
                message.contains("adaptive_search config block"),
                "{message}"
            );
            assert!(
                message.contains("no effect without an adaptive search"),
                "{message}"
            );
        } else if flags.contains(&"--search-sla") {
            assert!(
                message.contains("set sweep.slaFilters in a config file"),
                "{message}"
            );
            assert!(!message.contains("sweep.slaTiers"), "{message}");
            assert!(message.contains("no effect without a search"), "{message}");
            assert!(
                !message.contains("no effect without an adaptive search"),
                "{message}"
            );
        }
    }
}

#[test]
fn invalid_orphan_filter_is_refused_before_any_no_effect_advisory() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(artifacts.path(), &["--search-sla", "garbage"]);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let message = combined(&output);
    assert!(
        message.contains("must use METRIC:STAT:OP:THRESHOLD"),
        "{message}"
    );
    assert!(!message.contains("has no effect"), "{message}");
    assert!(root_summaries(artifacts.path()).is_empty());
}

/// A static recipe consumes direct SLA filters without a live adaptive search.
#[test]
fn cli_only_static_recipe_consumes_search_sla_without_an_orphan_warning() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--auto-plot",
            "false",
            "--request-count",
            "1",
            "--search-recipe",
            "concurrency-ramp",
            "--concurrency-min",
            "1",
            "--concurrency-max",
            "2",
            "--concurrency-steps",
            "2",
            "--search-sla",
            "request_latency:p99:lt:100000",
        ],
    );
    assert!(output.status.success(), "{}", combined(&output));
    assert_eq!(root_summaries(artifacts.path()).len(), 2);
    assert!(
        !combined(&output).contains("--search-sla has no effect"),
        "{}",
        combined(&output)
    );
}

/// The warning is a diagnostic about a dropped flag, not a new refusal: a
/// convergence criterion that *is* configured stays quiet.
#[test]
fn cli_only_sweepflags_configured_convergence_stays_quiet() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--request-count",
            "1",
            "--num-profile-runs",
            "2",
            "--convergence-metric",
            "time_to_first_token",
            "--convergence-mode",
            "cv",
            "--convergence-stat",
            "p99",
            "--convergence-threshold",
            "0.1",
        ],
    );
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(
        !combined(&output).contains("no effect without --convergence-metric"),
        "{}",
        combined(&output)
    );
}

#[test]
fn cli_only_sweepflags_orphan_filters_still_validate_values() {
    for (flags, message) in [
        (vec!["--search-sla", "garbage"], "--search-sla"),
        (
            vec!["--search-sla-tier", "fast:request_latency:p99:lt:100"],
            "between 2 and 10 tiers",
        ),
    ] {
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_profile(artifacts.path(), &flags);
        assert!(!output.status.success(), "{}", stderr(&output));
        assert!(stderr(&output).contains(message), "{}", stderr(&output));
        assert!(root_summaries(artifacts.path()).is_empty());
    }
}

#[test]
fn config_sweepflags_env_substitution_survives_magic_list_merge() {
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("env.yaml");
    fs::write(&config, "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint:\n    url: http://localhost:8000\n    streaming: ${SWEEPFLAGS_STREAM}\n  dataset:\n    prompts:\n      isl: ${SWEEPFLAGS_ISL}\n      osl: 4\n  phases: {type: concurrency, concurrency: 1, requests: 1}\nsweep:\n  type: grid\n  parameters:\n    phases.profiling.requests: [1, 2]\n").unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let output = spawn_output(
        Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(["profile", "--config"])
        .arg(&config)
        .args([
            "--tokenizer",
            "builtin",
            "--dry-run",
            "--dry-run-clock",
            "sim",
            "--concurrency",
            "1,2",
            "--output-artifact-dir",
        ])
        .arg(artifacts.path())
        .env("SWEEPFLAGS_ISL", "96")
        .env("SWEEPFLAGS_STREAM", "true"),
    );
    assert!(output.status.success(), "{}", stderr(&output));
    let summaries = root_summaries(artifacts.path());
    assert_eq!(summaries.len(), 4);
    for (_, summary) in summaries {
        assert_eq!(
            summary["input_config"]["datasets"][0]["prompts"]["isl"]["value"],
            96.0
        );
        assert_eq!(summary["input_config"]["endpoint"]["streaming"], true);
    }
}

#[test]
fn config_sweepflags_variant_conflict_precedence_and_yaml_path() {
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("base.yaml");
    fs::write(
        &config,
        format!("{SWEEPFLAGS_BASE}sweep:\n  type: grid\n  parameters: {{concurrency: [1, 2]}}\n"),
    )
    .unwrap();
    for (flags, message) in [
        (
            vec!["--variant", "one:concurrency=1"],
            "--variant: single occurrence is rejected.",
        ),
        (
            vec![
                "--variant",
                "one:concurrency=1",
                "--variant",
                "two:concurrency=2",
                "--concurrency",
                "1,2",
            ],
            "--variant is mutually exclusive with magic-list flags ['concurrency']",
        ),
        (
            vec![
                "--variant",
                "one:concurrency=1",
                "--variant",
                "two:concurrency=2",
                "--num-conversations",
                "1,2",
            ],
            "--variant is mutually exclusive with magic-list flags ['conversation_num']",
        ),
    ] {
        let artifacts = tempfile::tempdir().unwrap();
        let mut args = vec!["--config", config.to_str().unwrap()];
        args.extend(flags);
        let output = run_profile(artifacts.path(), &args);
        // `reject_config_variant_conflicts` reads only argv
        // (`args.canonical_generator`/`args.canonical_phase`), so its refusals
        // are usage errors even when a `--config` document is present.
        assert_eq!(output.status.code(), Some(2));
        assert!(stderr(&output).contains(message), "{}", stderr(&output));
        assert!(root_summaries(artifacts.path()).is_empty());
    }
    fs::write(&config, SWEEPFLAGS_BASE).unwrap();
    for recipe in ["concurrency-ramp", "max-throughput-ttft-sla"] {
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_profile(
            artifacts.path(),
            &[
                "--config",
                config.to_str().unwrap(),
                "--variant",
                "one:concurrency=1",
                "--variant",
                "two:concurrency=2",
                "--search-recipe",
                recipe,
            ],
        );
        assert_eq!(output.status.code(), Some(2));
        assert!(stderr(&output).contains("--variant is mutually exclusive with --search-recipe. Drop one: recipes own the sweep parameters, --variant declares scenarios."), "{}", stderr(&output));
    }
    fs::write(&config, "benchmark: [\n").unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(artifacts.path(), &["--config", config.to_str().unwrap()]);
    assert_eq!(output.status.code(), Some(1));
    assert!(
        stderr(&output).contains(&format!("parse Config-v2 YAML {}", config.display())),
        "{}",
        stderr(&output)
    );
}

#[test]
fn show_env_and_execution_share_static_admission_refusals() {
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("accuracy.yaml");
    // Exercise both a single run and a refusal after the first valid scenario:
    // a preview cannot render success before it admits the entire schedule.
    for body in [
        format!("{SWEEPFLAGS_BASE}  accuracy: {{benchmark: not-a-real-benchmark}}\n"),
        format!(
            "{SWEEPFLAGS_BASE}sweep:\n  type: scenarios\n  runs:\n    - name: valid\n      benchmark: {{accuracy: null}}\n    - name: invalid\n      benchmark: {{accuracy: {{benchmark: not-a-real-benchmark}}}}\n"
        ),
    ] {
        fs::write(&config, body).unwrap();
        let artifacts = tempfile::tempdir().unwrap();
        let preview = run_profile(
            artifacts.path(),
            &["--config", config.to_str().unwrap(), "--show-env"],
        );
        let execution = run_profile(artifacts.path(), &["--config", config.to_str().unwrap()]);
        assert_eq!(preview.status.code(), Some(1), "{}", stderr(&preview));
        assert_eq!(execution.status.code(), Some(1), "{}", stderr(&execution));
        assert_eq!(stderr(&preview), stderr(&execution));
        assert!(stderr(&preview).contains("available benchmarks:"));
        assert!(preview.stdout.is_empty(), "{preview:?}");
        assert!(root_summaries(artifacts.path()).is_empty());
    }
    fs::write(&config, SWEEPFLAGS_BASE).unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let accepted = run_profile(
        artifacts.path(),
        &["--config", config.to_str().unwrap(), "--show-env"],
    );
    assert_eq!(accepted.status.code(), Some(0), "{}", stderr(&accepted));
    assert!(String::from_utf8_lossy(&accepted.stdout).contains("source:"));
    assert!(root_summaries(artifacts.path()).is_empty());
}

#[test]
fn show_env_accepts_scenarios_that_repair_base_preparation_and_admission() {
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("repaired.yaml");
    for (base, repair, flags) in [
        (
            format!("{SWEEPFLAGS_BASE}  accuracy: {{benchmark: not-a-real-benchmark}}\n"),
            "accuracy: null",
            vec![],
        ),
        (
            SWEEPFLAGS_BASE.replace(
                "dataset: {prompts: {isl: 128, osl: 64}}",
                "dataset: {type: file, format: single_turn, records: [{text: hello}], ignoreTraceDelays: true}",
            ),
            "dataset: {ignoreTraceDelays: false}",
            vec!["--use-think-time-only"],
        ),
    ] {
        fs::write(
            &config,
            format!(
                "{base}sweep:\n  type: scenarios\n  runs:\n    - name: alpha\n      benchmark: {{{repair}}}\n    - name: beta\n      benchmark: {{{repair}}}\nmultiRun: {{numRuns: 2, varySeedPerTrial: true}}\n"
            ),
        )
        .unwrap();
        if repair == "accuracy: null" {
            // Config validate deliberately retains base-first admission. Pin
            // that distinct policy rather than weakening it to match profile.
            let validation = spawn_output(
                Command::new(crate::native_executable::binary(env!(
                    "CARGO_BIN_EXE_aiperf"
                )))
                .args(["config", "validate"])
                .arg(&config),
            );
            assert_eq!(validation.status.code(), Some(1), "{}", stderr(&validation));
            assert!(stderr(&validation).contains("not-a-real-benchmark"));
        }
        let artifacts = tempfile::tempdir().unwrap();
        let mut args = vec!["--config", config.to_str().unwrap()];
        args.extend(flags);
        let execution = run_profile(artifacts.path(), &args);
        assert_eq!(execution.status.code(), Some(0), "{}", combined(&execution));
        assert_eq!(root_summaries(artifacts.path()).len(), 4);
        // A separate empty root checks preview emits no benchmark summaries.
        let preview_artifacts = tempfile::tempdir().unwrap();
        args.push("--show-env");
        let preview = run_profile(preview_artifacts.path(), &args);
        assert_eq!(preview.status.code(), Some(0), "{}", stderr(&preview));
        assert!(String::from_utf8_lossy(&preview.stdout).contains("random_seed = 42"));
        assert!(root_summaries(preview_artifacts.path()).is_empty());
    }

    const WARNING: &str = "--api-key is ignored when --auth-type sigv4 is set: request signing replaces API-key auth, so the key is not sent. Drop --api-key to silence this warning.";
    let warning_config = SWEEPFLAGS_BASE.replace(
        "streaming: true}",
        "streaming: true, auth_type: sigv4, aws_region: us-east-1, aws_service: sagemaker, api_key: sk-never-sent}",
    );
    fs::write(&config, &warning_config).unwrap();
    let show_env = |config: &Path, artifacts: &Path| {
        spawn_output(
            Command::new(crate::native_executable::binary(env!(
                "CARGO_BIN_EXE_aiperf"
            )))
            .args(["profile", "--show-env", "--output-artifact-dir"])
            .arg(artifacts)
            .arg("--config")
            .arg(config),
        )
    };
    let accepted = show_env(&config, tempfile::tempdir().unwrap().path());
    assert_eq!(accepted.status.code(), Some(0), "{}", stderr(&accepted));
    assert_eq!(stderr(&accepted).matches(WARNING).count(), 1);
    assert!(!stderr(&accepted).contains("sk-never-sent"));

    fs::write(
        &config,
        format!("{warning_config}  accuracy: {{benchmark: not-a-real-benchmark}}\n"),
    )
    .unwrap();
    let refused = show_env(&config, tempfile::tempdir().unwrap().path());
    assert_eq!(refused.status.code(), Some(1), "{}", stderr(&refused));
    assert!(refused.stdout.is_empty());
    assert!(!stderr(&refused).contains(WARNING), "{}", stderr(&refused));
}

#[test]
fn show_env_reports_composition_environment_errors_without_exiting_inside_helper() {
    for (value, expected) in [("false", 0), ("true", 0), ("private-invalid-boolean", 1)] {
        let artifacts = tempfile::tempdir().unwrap();
        let output = spawn_output(
            Command::new(crate::native_executable::binary(env!(
                "CARGO_BIN_EXE_aiperf"
            )))
            .args([
                "profile",
                "--model",
                "mock-model",
                "--url",
                "http://127.0.0.1:8000",
                "--tokenizer",
                "builtin",
                "--show-env",
                "--output-artifact-dir",
            ])
            .arg(artifacts.path())
            .env("AIPERF_ENDPOINT_FORCE_CONTENT_PARTS", value),
        );
        assert_eq!(output.status.code(), Some(expected), "{}", stderr(&output));
        if expected == 1 {
            assert!(
                stderr(&output).contains("compose application for --show-env static validation")
            );
            assert!(stderr(&output).contains("AIPERF_ENDPOINT_FORCE_CONTENT_PARTS"));
            assert!(!stderr(&output).contains(value));
            assert!(output.stdout.is_empty(), "{output:?}");
        } else {
            assert!(String::from_utf8_lossy(&output.stdout).contains("source:"));
        }
        assert!(root_summaries(artifacts.path()).is_empty());
    }
}

#[test]
fn variant_usage_class_and_cause_chain_survive_config_presence() {
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("base.yaml");
    fs::write(&config, SWEEPFLAGS_BASE).unwrap();
    for with_config in [false, true] {
        for flags in [
            vec!["--variant", "one:concurrency=1"],
            vec![
                "--variant",
                "one:concurrency=1",
                "--variant",
                "two:concurrency=2",
                "--concurrency",
                "1,2",
            ],
            vec![
                "--variant",
                "one:concurrency=abc",
                "--variant",
                "two:concurrency=2",
            ],
        ] {
            let artifacts = tempfile::tempdir().unwrap();
            let mut args = vec!["--url", "http://127.0.0.1:8000", "--show-env"];
            if with_config {
                args.extend(["--config", config.to_str().unwrap()]);
            }
            let chained = flags.iter().any(|value| value.contains("abc"));
            args.extend(flags);
            let output = run_profile(artifacts.path(), &args);
            assert_eq!(output.status.code(), Some(2), "{}", stderr(&output));
            if chained {
                assert!(
                    stderr(&output).contains(
                        "variant concurrency must be a positive integer\n  caused by: invalid digit found in string"
                    ),
                    "{}",
                    stderr(&output)
                );
            } else {
                assert!(stderr(&output).contains("--variant"), "{}", stderr(&output));
            }
            assert!(root_summaries(artifacts.path()).is_empty());
        }
    }
}

#[test]
fn rate_ramp_respects_configured_and_lifted_rate_sources() {
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("rate.yaml");
    for sweep in ["grid", "zip"] {
        fs::write(
            &config,
            format!("{SWEEPFLAGS_BASE}sweep:\n  type: {sweep}\n  parameters: {{phases.profiling.requests: [1, 2]}}\n"),
        )
        .unwrap();
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_profile(
            artifacts.path(),
            &[
                "--config",
                config.to_str().unwrap(),
                "--request-rate",
                "10,20",
                "--request-rate-ramp-duration",
                "1",
                "--show-env",
            ],
        );
        assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
        assert!(String::from_utf8_lossy(&output.stdout).contains("source:"));
        assert!(root_summaries(artifacts.path()).is_empty());
        let execution = run_profile(
            artifacts.path(),
            &[
                "--config",
                config.to_str().unwrap(),
                "--request-rate",
                "10,20",
                "--request-rate-ramp-duration",
                "1",
            ],
        );
        assert_eq!(execution.status.code(), Some(0), "{}", stderr(&execution));
        let summaries = root_summaries(artifacts.path());
        assert_eq!(summaries.len(), if sweep == "grid" { 4 } else { 2 });
        let mut pairs = summaries
            .iter()
            .map(|(_, summary)| {
                let phase = &summary["input_config"]["phases"][0];
                assert_eq!(phase["type"], "poisson");
                assert_eq!(phase["rate_ramp"]["duration"], 1.0);
                (
                    phase["requests"].as_u64().unwrap(),
                    phase["rate"].as_f64().unwrap(),
                )
            })
            .collect::<Vec<_>>();
        pairs.sort_by(|first, second| {
            first
                .0
                .cmp(&second.0)
                .then_with(|| first.1.total_cmp(&second.1))
        });
        let expected = if sweep == "grid" {
            vec![(1, 10.0), (1, 20.0), (2, 10.0), (2, 20.0)]
        } else {
            vec![(1, 10.0), (2, 20.0)]
        };
        assert_eq!(pairs, expected, "{sweep}");
    }

    // The discriminator is resolved by the same render as every other YAML
    // value. Only its type-dependent transition happens afterwards.
    fs::write(
        &config,
        SWEEPFLAGS_BASE
            .replacen(
                "schemaVersion: \"2.0\"\n",
                "schemaVersion: \"2.0\"\nvariables: {kind: concurrency}\n",
                1,
            )
            .replace("type: concurrency", "type: '{{ kind }}'")
            + "sweep:\n  type: grid\n  parameters: {phases.profiling.requests: [1, 2]}\n",
    )
    .unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--config",
            config.to_str().unwrap(),
            "--request-rate",
            "10,20",
            "--request-rate-ramp-duration",
            "1",
        ],
    );
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    let summaries = root_summaries(artifacts.path());
    assert_eq!(summaries.len(), 4);
    for (_, summary) in summaries {
        assert_eq!(summary["input_config"]["phases"][0]["type"], "poisson");
    }

    // A singular phase with the default (omitted) concurrency type admits the
    // same role selector; no nested `profiling` member is fabricated.
    fs::write(
        &config,
        SWEEPFLAGS_BASE.replace("type: concurrency, ", "")
            + "sweep:\n  type: grid\n  parameters: {variables.tag: [1, 2]}\n",
    )
    .unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--config",
            config.to_str().unwrap(),
            "--request-rate",
            "10,20",
            "--request-rate-ramp-duration",
            "1",
        ],
    );
    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    let summaries = root_summaries(artifacts.path());
    assert_eq!(summaries.len(), 4);
    for (_, summary) in summaries {
        let phase = &summary["input_config"]["phases"][0];
        assert_eq!(phase["type"], "poisson", "{phase}");
        assert!(phase["profiling"].is_null(), "{phase}");
        // The post-transition provenance observation retains the derived
        // discriminator while the exact rate and ramp prove lifted semantics.
        assert!(
            phase["rate"]
                .as_f64()
                .is_some_and(|rate| [10.0, 20.0].contains(&rate)),
            "{phase}"
        );
        assert_eq!(phase["rate_ramp"]["duration"], 1.0, "{phase}");
    }

    fs::write(
        &config,
        SWEEPFLAGS_BASE.replace(
            "type: concurrency, concurrency: 1, requests: 1",
            "type: constant, rate: 10, requests: 1",
        ),
    )
    .unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let configured = run_profile(
        artifacts.path(),
        &[
            "--config",
            config.to_str().unwrap(),
            "--request-rate-ramp-duration",
            "1",
            "--show-env",
        ],
    );
    assert_eq!(configured.status.code(), Some(0), "{}", stderr(&configured));
    let execution = run_profile(
        artifacts.path(),
        &[
            "--config",
            config.to_str().unwrap(),
            "--request-rate-ramp-duration",
            "1",
        ],
    );
    assert_eq!(execution.status.code(), Some(0), "{}", stderr(&execution));
    let summaries = root_summaries(artifacts.path());
    assert_eq!(summaries.len(), 1);
    let phase = &summaries[0].1["input_config"]["phases"][0];
    assert_eq!(phase["type"], "constant");
    assert_eq!(phase["rate"], 10.0);
    assert_eq!(phase["rate_ramp"]["duration"], 1.0);
    fs::write(&config, SWEEPFLAGS_BASE).unwrap();
    for with_config in [false, true] {
        let artifacts = tempfile::tempdir().unwrap();
        let mut args = vec![
            "--url",
            "http://127.0.0.1:8000",
            "--request-rate-ramp-duration",
            "1",
            "--show-env",
        ];
        if with_config {
            args.extend(["--config", config.to_str().unwrap()]);
        }
        let output = run_profile(artifacts.path(), &args);
        assert_eq!(output.status.code(), Some(if with_config { 1 } else { 2 }));
        assert!(
            stderr(&output)
                .contains("--request-rate-ramp-duration requires rate-controlled scheduling"),
            "{}",
            stderr(&output)
        );
        assert!(root_summaries(artifacts.path()).is_empty());
    }

    // Auto-detection resolves single_turn before the no-op gate, so an
    // otherwise valid inline file does not fail on the authored empty format.
    let artifacts = tempfile::tempdir().unwrap();
    let input = artifacts.path().join("single-turn.jsonl");
    fs::write(&input, "{\"text\":\"hello\"}\n").unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--input-file",
            input.to_str().unwrap(),
            "--use-think-time-only",
        ],
    );
    assert_eq!(output.status.code(), Some(0), "{}", combined(&output));
    assert_eq!(root_summaries(artifacts.path()).len(), 1);
}

#[test]
fn lifted_rate_coordinates_preserve_independent_cli_phase_overrides() {
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("rate-cli-overlays.yaml");
    for (extra, expected_type) in [
        (vec!["--concurrency", "4"], "poisson"),
        (vec!["--arrival-pattern", "gamma"], "gamma"),
    ] {
        let base = if expected_type == "gamma" {
            // Arrival-pattern overlays require an already rate-controlled base;
            // the lifted rate retains that kind unless another CLI overlay wins.
            SWEEPFLAGS_BASE.replace("type: concurrency,", "type: constant, rate: 1,")
        } else {
            SWEEPFLAGS_BASE.to_owned()
        };
        fs::write(
            &config,
            format!("{base}sweep:\n  type: grid\n  parameters: {{variables.tag: [1, 2]}}\n"),
        )
        .unwrap();
        let artifacts = tempfile::tempdir().unwrap();
        let mut args = vec![
            "--config",
            config.to_str().unwrap(),
            "--request-rate",
            "10,20",
        ];
        args.extend(extra);
        let output = run_profile(artifacts.path(), &args);
        assert_eq!(output.status.code(), Some(0), "{}", combined(&output));
        let summaries = root_summaries(artifacts.path());
        assert_eq!(summaries.len(), 4);
        for (_, summary) in summaries {
            let phase = &summary["input_config"]["phases"][0];
            assert_eq!(phase["type"], expected_type, "{phase}");
            assert!(
                phase["rate"]
                    .as_f64()
                    .is_some_and(|rate| [10.0, 20.0].contains(&rate)),
                "{phase}"
            );
            if expected_type == "poisson" {
                assert_eq!(phase["concurrency"], 4, "{phase}");
            }
        }
    }
}

#[test]
fn config_sweepflags_convergence_companion_prefers_snake_case_when_both_keys_exist() {
    for (blocks, requires_metric) in [
        (
            "multi_run: {}\nmultiRun: {numRuns: 2, convergence: {metric: request_latency}}\n",
            true,
        ),
        (
            "multi_run: {numRuns: 2, convergence: {metric: request_latency}}\nmultiRun: {}\n",
            false,
        ),
    ] {
        let config_dir = tempfile::tempdir().unwrap();
        let config = config_dir.path().join("both.yaml");
        fs::write(&config, format!("{SWEEPFLAGS_BASE}{blocks}")).unwrap();
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_profile(
            artifacts.path(),
            &[
                "--config",
                config.to_str().unwrap(),
                "--convergence-stat",
                "p99",
            ],
        );
        assert_eq!(
            output.status.code(),
            Some(1),
            "both-key schema ambiguity must not execute"
        );
        assert_eq!(stderr(&output).contains("--convergence-stat requires --convergence-metric or a multi_run.convergence block in the config file"), requires_metric, "{}", stderr(&output));
        assert!(root_summaries(artifacts.path()).is_empty());
    }
}

#[test]
fn config_sweepflags_parameter_tuning_requires_a_final_sweep() {
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("base.yaml");
    fs::write(&config, SWEEPFLAGS_BASE).unwrap();
    for flags in [
        vec!["--parameter-sweep-mode", "independent"],
        vec!["--parameter-sweep-same-seed"],
        vec!["--parameter-sweep-cooldown-seconds", "0"],
        vec![
            "--parameter-sweep-mode",
            "independent",
            "--parameter-sweep-same-seed",
            "--parameter-sweep-cooldown-seconds",
            "0",
        ],
    ] {
        let artifacts = tempfile::tempdir().unwrap();
        let mut args = vec!["--config", config.to_str().unwrap()];
        args.extend(flags.iter().copied());
        let output = run_profile(artifacts.path(), &args);
        assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
        let names = flags
            .iter()
            .copied()
            .filter(|flag| flag.starts_with("--"))
            .collect::<Vec<_>>();
        let verb = if names.len() == 1 {
            "configures"
        } else {
            "configure"
        };
        assert!(stderr(&output).contains(&format!("{} {verb} a sweep, but neither the config file nor the command line declares one. Add a sweep: block to the config file, or pass list-valued flags (e.g. --concurrency 1,2,4), --variant, or --search-recipe.", names.join(", "))), "{}", stderr(&output));
        assert!(root_summaries(artifacts.path()).is_empty());
    }
}

#[test]
fn config_sweepflags_magic_lists_overwrite_and_extend_file_grid_and_zip() {
    for (kind, authored_concurrency) in [
        ("grid", true),
        ("zip", true),
        ("grid", false),
        ("zip", false),
    ] {
        let config_dir = tempfile::tempdir().unwrap();
        let config = config_dir.path().join("base.yaml");
        let existing_axis = if authored_concurrency {
            "    phases.profiling.concurrency: [7, 8]\n"
        } else {
            ""
        };
        fs::write(&config, format!("{SWEEPFLAGS_BASE}sweep:\n  type: {kind}\n  parameters:\n{existing_axis}    phases.profiling.requests: [1, 2]\n")).unwrap();
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_profile(
            artifacts.path(),
            &[
                "--config",
                config.to_str().unwrap(),
                "--concurrency",
                "1,2",
                "--parameter-sweep-mode",
                "independent",
                "--parameter-sweep-same-seed",
                "--random-seed",
                "42",
            ],
        );
        assert!(output.status.success(), "{kind}: {}", stderr(&output));
        let summaries = root_summaries(artifacts.path());
        assert_eq!(summaries.len(), if kind == "grid" { 4 } else { 2 });
        assert!(
            summaries
                .iter()
                .all(|(_, summary)| summary["run_info"]["random_seed"] == 42)
        );
        let mut concurrencies = summaries
            .iter()
            .map(|(_, summary)| {
                summary["input_config"]["phases"][0]["concurrency"]
                    .as_u64()
                    .unwrap()
            })
            .collect::<Vec<_>>();
        concurrencies.sort();
        assert_eq!(
            concurrencies,
            if kind == "grid" {
                vec![1, 1, 2, 2]
            } else {
                vec![1, 2]
            }
        );
        let sweep: Value = serde_json::from_slice(
            &fs::read(
                artifacts
                    .path()
                    .join("sweep_aggregate/profile_export_aiperf_sweep.json"),
            )
            .unwrap(),
        )
        .unwrap();
        assert!(sweep["metadata"].get("recipe_name").is_none());
        assert_eq!(sweep["metadata"]["sweep_mode"], "independent");
    }
}

/// A static sweep authored in a Config-v2 document may carry the
/// `_SweepBase.sla_filters` block the oracle applies at aggregation time
/// (the oracle's sweep config model, and the CLI aggregator that applies
/// it). The CLI redirects
/// `--search-sla` users to exactly this surface ("To filter the config file's
/// sweep, set sweep.slaFilters there"), so the authored block must reach the
/// emitted `sweep_aggregate/profile_export_aiperf_sweep.json` policy block —
/// not be silently accepted and dropped. Both spellings the document decoder
/// accepts are exercised, on the two static shapes the parity row names that
/// differ in how their cells are authored (grid parameters vs scenario runs).
#[test]
fn config_sweepflags_document_sla_filters_reach_the_emitted_sweep_artifact() {
    let grid = "  type: grid\n  parameters:\n    phases.profiling.concurrency: [1, 2]\n";
    let scenarios = "  type: scenarios\n  runs:\n    - name: one\n      benchmark: {phases: {type: concurrency, concurrency: 1, requests: 1}}\n    - name: two\n      benchmark: {phases: {type: concurrency, concurrency: 2, requests: 1}}\n";
    for (shape, body) in [("grid", grid), ("scenarios", scenarios)] {
        for key in ["slaFilters", "sla_filters"] {
            let label = format!("{shape}/{key}");
            let config_dir = tempfile::tempdir().unwrap();
            let config = config_dir.path().join("document-sla.yaml");
            fs::write(
                &config,
                format!(
                    "{SWEEPFLAGS_BASE}sweep:\n{body}  {key}:\n    - {{metricTag: request_latency, stat: p99, op: lt, threshold: 0.0001}}\n"
                ),
            )
            .unwrap();
            let artifacts = tempfile::tempdir().unwrap();
            let output = run_profile(artifacts.path(), &["--config", config.to_str().unwrap()]);
            assert!(output.status.success(), "{label}: {}", stderr(&output));
            assert_eq!(root_summaries(artifacts.path()).len(), 2, "{label}");
            let sweep: Value = serde_json::from_slice(
                &fs::read(
                    artifacts
                        .path()
                        .join("sweep_aggregate/profile_export_aiperf_sweep.json"),
                )
                .unwrap(),
            )
            .unwrap();
            let constraints = sweep["metadata"].get("sla_constraints").unwrap_or_else(|| {
                panic!(
                    "{label}: document-authored SLA filters must reach the artifact, got {sweep}"
                )
            });
            assert_eq!(
                constraints["active_filters"],
                serde_json::json!([{
                    "metric_tag": "request_latency",
                    "stat": "p99",
                    "op": "lt",
                    "threshold": 0.0001,
                }]),
                "{label}"
            );
            // Every successful cell is scored against the authored filter, so
            // the two counts partition the two swept coordinates.
            assert_eq!(
                constraints["feasible_count"].as_u64().unwrap()
                    + constraints["infeasible_count"].as_u64().unwrap(),
                2,
                "{label}: {constraints}"
            );
            // A 0.0001 ms (0.1 µs) p99 request-latency ceiling is unreachable,
            // so the policy must demote both cells and clear the infeasible
            // Pareto frontier. Assert the premise first: if the dry-run timing
            // model ever produced a synthetic p99 below 0.0001 ms, the demotion
            // assertions below would fail for a reason that has nothing to do
            // with the SLA-filter plumbing, so name the real cause here instead.
            for cell in sweep["per_combination_metrics"].as_array().unwrap() {
                let observed = cell["metrics"]["request_latency"]["p99"]
                    .as_f64()
                    .unwrap_or_else(|| panic!("{label}: cell lacks request_latency p99: {cell}"));
                assert!(
                    observed > 0.0001,
                    "{label}: the authored 0.0001 ms ceiling assumes a sim p99 above it, got {observed}"
                );
            }
            assert_eq!(constraints["feasible_count"], 0, "{label}: {constraints}");
            assert_eq!(constraints["infeasible_count"], 2, "{label}: {constraints}");
            assert_eq!(sweep["pareto_optimal"], serde_json::json!([]), "{label}");
        }
    }
}

#[test]
fn config_sweepflags_named_phase_axes_replace_exact_names_and_retain_aliases() {
    for (phase_name, axis, expected) in [
        (
            "custom-profile",
            "phases.custom-profile.concurrency",
            vec![1, 2],
        ),
        ("{{ ph }}", "phases.{{ ph }}.concurrency", vec![1, 2]),
        (
            "custom-profile",
            "phases.profiling.concurrency",
            vec![7, 7, 8, 8],
        ),
        ("custom-profile", "concurrency", vec![7, 7, 8, 8]),
        ("zprofile", "phases.profiling.concurrency", vec![1, 1, 2, 2]),
    ] {
        let config_dir = tempfile::tempdir().unwrap();
        let config = config_dir.path().join("base.yaml");
        fs::write(&config, format!("schemaVersion: \"2.0\"\nvariables: {{ph: custom-profile}}\nbenchmark:\n  model: mock-model\n  endpoint: {{url: http://localhost:8000, streaming: true}}\n  dataset: {{prompts: {{isl: 128, osl: 64}}}}\n  phases:\n    - {{name: '{phase_name}', kind: profiling, type: concurrency, concurrency: 1, requests: 1}}\nsweep:\n  type: grid\n  parameters:\n    '{axis}': [7, 8]\n")).unwrap();
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_profile(
            artifacts.path(),
            &["--config", config.to_str().unwrap(), "--concurrency", "1,2"],
        );
        assert!(
            output.status.success(),
            "{phase_name}/{axis}: {}",
            stderr(&output)
        );
        let mut actual = root_summaries(artifacts.path())
            .iter()
            .map(|(_, summary)| {
                summary["input_config"]["phases"][0]["concurrency"]
                    .as_u64()
                    .unwrap()
            })
            .collect::<Vec<_>>();
        actual.sort_unstable();
        assert_eq!(actual, expected, "{phase_name}/{axis}");
    }

    // Selector resolution uses the immutable authored document, so a name
    // axis that sorts before a CLI requests axis cannot invalidate the lookup.
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("renamed-phase.yaml");
    fs::write(&config, "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {url: http://localhost:8000, streaming: true}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases:\n    - {name: main, kind: profiling, type: concurrency, concurrency: 1, requests: 1}\nsweep:\n  type: grid\n  parameters:\n    phases.main.name: [renamed]\n").unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--config",
            config.to_str().unwrap(),
            "--request-count",
            "5,6",
        ],
    );
    assert!(output.status.success(), "{}", stderr(&output));
    let mut requests = root_summaries(artifacts.path())
        .iter()
        .map(|(_, summary)| {
            let phase = &summary["input_config"]["phases"][0];
            assert_eq!(phase["name"], "renamed");
            phase["requests"].as_u64().unwrap()
        })
        .collect::<Vec<_>>();
    requests.sort_unstable();
    assert_eq!(requests, vec![5, 6]);
}

#[test]
fn config_sweepflags_magic_merge_selects_rendered_phase_identity() {
    for (phases, axis) in [
        (
            "    - {name: warm, kind: '{{ warm }}', type: concurrency, concurrency: 1, requests: 1}\n    - {name: measured, kind: '{{ prof }}', type: concurrency, concurrency: 1, requests: 1}\n",
            "phases.measured.concurrency",
        ),
        (
            "    - {name: '{{ warm }}', type: concurrency, concurrency: 1, requests: 1}\n    - {name: '{{ prof }}', type: concurrency, concurrency: 1, requests: 1}\n",
            "phases.{{ prof }}.concurrency",
        ),
        (
            "    - {name: '{{ variables.warm }}', type: concurrency, concurrency: 1, requests: 1}\n    - {name: '{{ variables.prof }}', type: concurrency, concurrency: 1, requests: 1}\n",
            "phases.{{ variables.prof }}.concurrency",
        ),
    ] {
        let config_dir = tempfile::tempdir().unwrap();
        let config = config_dir.path().join("base.yaml");
        fs::write(&config, format!("schemaVersion: \"2.0\"\nvariables: {{warm: warmup, prof: profiling}}\nbenchmark:\n  model: mock-model\n  endpoint: {{url: http://localhost:8000, streaming: true}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases:\n{phases}sweep:\n  type: grid\n  parameters:\n    '{axis}': [7, 8]\n")).unwrap();
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_profile(
            artifacts.path(),
            &["--config", config.to_str().unwrap(), "--concurrency", "1,2"],
        );
        assert!(output.status.success(), "{axis}: {}", stderr(&output));
        let summaries = root_summaries(artifacts.path());
        let mut pairs = summaries
            .iter()
            .map(|(_, summary)| {
                let phases = summary["input_config"]["phases"].as_array().unwrap();
                assert_eq!(phases.len(), 2);
                (
                    phases[0]["concurrency"].as_u64().unwrap(),
                    phases[1]["concurrency"].as_u64().unwrap(),
                )
            })
            .collect::<Vec<_>>();
        pairs.sort_unstable();
        assert_eq!(pairs, vec![(1, 1), (1, 2)]);
    }

    // YAML axis values render once; the CLI phase overlay must not reinsert
    // the unrendered expression after that render.
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("rendered-axis-value.yaml");
    fs::write(&config, "schemaVersion: \"2.0\"\nvariables: {n: 1}\nbenchmark:\n  model: mock-model\n  endpoint: {url: http://localhost:8000, streaming: true}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 4}\nsweep:\n  type: grid\n  parameters:\n    phases.profiling.requests: ['{{ n }}']\n").unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &["--config", config.to_str().unwrap(), "--concurrency", "1,2"],
    );
    assert!(output.status.success(), "{}", stderr(&output));
    let mut actual = root_summaries(artifacts.path())
        .iter()
        .map(|(_, summary)| {
            let phase = &summary["input_config"]["phases"][0];
            assert_eq!(phase["requests"], 1);
            phase["concurrency"].as_u64().unwrap()
        })
        .collect::<Vec<_>>();
    actual.sort_unstable();
    assert_eq!(actual, vec![1, 2]);

    // Axis admission precedes the render used to select the raw profiling
    // identity. Otherwise an unrelated missing template variable masks the
    // malformed dotted path that the author needs to repair first.
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("invalid-axis.yaml");
    fs::write(
        &config,
        format!(
            "{}sweep:\n  type: grid\n  parameters:\n    'phases..concurrency': [7, 8]\n",
            SWEEPFLAGS_BASE.replace("model: mock-model", "model: '{{ missing_variable }}'")
        ),
    )
    .unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &["--config", config.to_str().unwrap(), "--concurrency", "1,2"],
    );
    assert!(!output.status.success());
    let message = stderr(&output);
    assert!(
        message.contains("phases..concurrency") && message.contains("non-empty dotted segments"),
        "{message}"
    );
    assert!(!message.contains("missing_variable"), "{message}");
    assert!(root_summaries(artifacts.path()).is_empty());

    // An omitted parameters mapping is not malformed: the CLI lift supplies
    // it on both finite sweep kinds after the early authored-axis check.
    for kind in ["grid", "zip"] {
        let config_dir = tempfile::tempdir().unwrap();
        let config = config_dir.path().join("cli-parameters.yaml");
        fs::write(
            &config,
            format!("{SWEEPFLAGS_BASE}sweep:\n  type: {kind}\n"),
        )
        .unwrap();
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_profile(
            artifacts.path(),
            &["--config", config.to_str().unwrap(), "--concurrency", "1,2"],
        );
        assert!(output.status.success(), "{kind}: {}", stderr(&output));
        assert_eq!(root_summaries(artifacts.path()).len(), 2, "{kind}");
    }
}

#[test]
fn config_sweepflags_singular_alias_collision_is_not_silently_collapsed() {
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("base.yaml");
    fs::write(
        &config,
        format!("{SWEEPFLAGS_BASE}sweep:\n  type: grid\n  parameters:\n    concurrency: [7, 8]\n"),
    )
    .unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &["--config", config.to_str().unwrap(), "--concurrency", "1,2"],
    );
    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
    assert!(
        stderr(&output).contains("which is already a parameter"),
        "{}",
        stderr(&output)
    );
    assert!(root_summaries(artifacts.path()).is_empty());
}

#[test]
fn config_sweepflags_define_once_messages_name_each_cli_authority() {
    for (flags, message) in [
        (
            vec!["--sweep-type", "grid"],
            "--sweep-type cannot change the sweep the config file declares; set sweep.type in the file instead",
        ),
        (
            vec!["--search-space", "concurrency:1,4:int"],
            "--search-space defines its own sweep and cannot be combined with the sweep the config file declares; remove one",
        ),
        (
            vec![
                "--variant",
                "low:concurrency=1",
                "--variant",
                "high:concurrency=2",
            ],
            "--variant/--sweep-variant declares its own scenarios sweep and cannot be combined with the sweep the config file declares or that --search-* flags build. Remove one.",
        ),
    ] {
        let config_dir = tempfile::tempdir().unwrap();
        let config = config_dir.path().join("base.yaml");
        fs::write(
            &config,
            format!(
                "{SWEEPFLAGS_BASE}sweep:\n  type: grid\n  parameters:\n    concurrency: [1, 2]\n"
            ),
        )
        .unwrap();
        let artifacts = tempfile::tempdir().unwrap();
        let mut args = vec!["--config", config.to_str().unwrap()];
        args.extend(flags);
        let output = run_profile(artifacts.path(), &args);
        assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
        assert!(stderr(&output).contains(message), "{}", stderr(&output));
        assert!(root_summaries(artifacts.path()).is_empty());
    }
}

#[test]
fn config_sweepflags_reject_incompatible_recipe_filters_after_expansion() {
    for (recipe, flag, value, message) in [
        (
            "concurrency-ramp",
            "--search-sla-tier",
            "fast:request_latency:p99:lt:100",
            "--search-sla-tier requires an adaptive search, but --search-recipe concurrency-ramp expands to a grid sweep",
        ),
        (
            "pareto-sweep",
            "--search-sla-tier",
            "fast:request_latency:p99:lt:100",
            "--search-sla-tier requires an adaptive search, but --search-recipe pareto-sweep expands to a scenario sweep",
        ),
        (
            "pareto-sweep",
            "--search-sla",
            "request_latency:p99:lt:100",
            "--search-sla is not applied to a scenario recipe such as pareto-sweep",
        ),
        // The oracle resolves normalized recipe names, so the scenario policy
        // must follow the canonical recipe rather than the user's spelling.
        (
            "PARETO_SWEEP",
            "--search-sla",
            "request_latency:p99:lt:100",
            "--search-sla is not applied to a scenario recipe such as PARETO_SWEEP",
        ),
        (
            "PARETO_SWEEP",
            "--search-sla-tier",
            "fast:request_latency:p99:lt:100",
            "--search-sla-tier requires an adaptive search, but --search-recipe PARETO_SWEEP expands to a scenario sweep",
        ),
    ] {
        let config_dir = tempfile::tempdir().unwrap();
        let config = config_dir.path().join("base.yaml");
        fs::write(&config, SWEEPFLAGS_BASE).unwrap();
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_profile(
            artifacts.path(),
            &[
                "--config",
                config.to_str().unwrap(),
                "--search-recipe",
                recipe,
                "--isl-osl-pairs",
                "128/64,256/128",
                flag,
                value,
            ],
        );
        assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
        assert!(
            stderr(&output).contains(&format!(
                "Search filters passed with --config cannot take effect: {message}"
            )),
            "{}",
            stderr(&output)
        );
        assert!(root_summaries(artifacts.path()).is_empty());
    }
}

#[test]
fn config_sweepflags_adaptive_ordering_is_rejected_before_helper_startup() {
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("base.yaml");
    fs::write(&config, SWEEPFLAGS_BASE).unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--config",
            config.to_str().unwrap(),
            "--search-space",
            "concurrency:1,4:int",
            "--search-metric",
            "request_latency",
            "--search-direction",
            "minimize",
            "--search-max-iterations",
            "3",
            "--search-initial-points",
            "1",
            "--parameter-sweep-mode",
            "independent",
            "--parameter-sweep-same-seed",
        ],
    );
    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
    assert!(stderr(&output).contains("--parameter-sweep-mode, --parameter-sweep-same-seed do not apply to a sweep of type adaptive_search, which chooses its own trial order. Drop them; --parameter-sweep-cooldown-seconds still applies."), "{}", stderr(&output));
    assert!(root_summaries(artifacts.path()).is_empty());
}

#[test]
fn config_sweepflags_custom_and_jinja_dataset_recipe_selectors_do_not_append() {
    for dataset_name in ["custom-workload", "{{ ds }}"] {
        for recipe in ["pareto-sweep", "prefill-ttft-curve"] {
            let config_dir = tempfile::tempdir().unwrap();
            let config = config_dir.path().join("base.yaml");
            fs::write(&config, format!("schemaVersion: \"2.0\"\nvariables: {{ds: custom-workload}}\nbenchmark:\n  model: mock-model\n  endpoint: {{url: http://localhost:8000, streaming: true}}\n  datasets:\n    - name: '{dataset_name}'\n      prompts: {{isl: 128, osl: 64}}\n  phases:\n    - {{name: custom-profile, kind: profiling, type: concurrency, concurrency: 1, requests: 1}}\n")).unwrap();
            let artifacts = tempfile::tempdir().unwrap();
            let recipe_flags = if recipe == "pareto-sweep" {
                vec!["--isl-osl-pairs", "128/64,256/128", "--concurrency", "1,2"]
            } else {
                vec!["--isl-min", "128", "--isl-max", "256", "--isl-steps", "2"]
            };
            let mut args = vec![
                "--config",
                config.to_str().unwrap(),
                "--search-recipe",
                recipe,
            ];
            args.extend(recipe_flags);
            let output = run_profile(artifacts.path(), &args);
            assert!(
                output.status.success(),
                "{recipe}/{dataset_name}: {}",
                stderr(&output)
            );
            let summaries = root_summaries(artifacts.path());
            assert_eq!(
                summaries.len(),
                if recipe == "pareto-sweep" { 4 } else { 2 }
            );
            let mut coordinates = Vec::new();
            for (_, summary) in summaries {
                let prompts = &summary["input_config"]["datasets"][0]["prompts"];
                coordinates.push((
                    prompts["isl"]["mean"].as_f64().unwrap() as u64,
                    prompts["osl"]
                        .get("mean")
                        .or_else(|| prompts["osl"].get("value"))
                        .and_then(Value::as_f64)
                        .unwrap() as u64,
                    summary["input_config"]["phases"][0]["concurrency"]
                        .as_u64()
                        .unwrap(),
                ));
                assert_eq!(
                    summary["input_config"]["datasets"]
                        .as_array()
                        .unwrap()
                        .len(),
                    1
                );
                assert_eq!(
                    summary["input_config"]["phases"].as_array().unwrap().len(),
                    1
                );
                assert_eq!(
                    summary["input_config"]["phases"][0]["name"],
                    "custom-profile"
                );
            }
            coordinates.sort_unstable();
            assert_eq!(
                coordinates,
                if recipe == "pareto-sweep" {
                    vec![(128, 64, 1), (128, 64, 2), (256, 128, 1), (256, 128, 2)]
                } else {
                    vec![(128, 64, 1), (256, 64, 1)]
                }
            );
        }
    }
}

#[cfg(unix)]
#[test]
fn cli_sweepflags_grid_recipe_wires_pareto_table_axes_and_sla_constraints() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = spawn_output(
        Command::new("python3")
            .args([
                "-I",
                "-c",
                "import os,pty,sys; sys.exit(os.waitstatus_to_exitcode(pty.spawn(sys.argv[1:])))",
            ])
            .arg(crate::native_executable::binary(env!(
                "CARGO_BIN_EXE_aiperf"
            )))
            .args([
                "profile",
                "--model",
                "mock-model",
                "--tokenizer",
                "builtin",
                "--dry-run",
                "--dry-run-clock",
                "sim",
                "--ui",
                "none",
                "--output-artifact-dir",
            ])
            .arg(artifacts.path())
            .args([
                "--request-count",
                "1",
                "--streaming",
                "--search-recipe",
                "concurrency-ramp",
                "--concurrency-min",
                "1",
                "--concurrency-max",
                "2",
                "--concurrency-steps",
                "2",
                "--search-sla",
                "request_latency:p99:lt:100000",
            ])
            .env("COLUMNS", "900"),
    );
    assert!(output.status.success(), "{}", stderr(&output));
    let log = fs::read_to_string(artifacts.path().join("logs/aiperf.log")).unwrap();
    assert!(log.contains("pareto"), "{log}");
    assert!(
        log.lines().any(|line| {
            let cells = line.split_whitespace().collect::<Vec<_>>();
            cells.len() >= 6
                && matches!(cells.first(), Some(&"1" | &"2"))
                && cells.last() == Some(&"*")
                && cells[1..cells.len() - 1]
                    .iter()
                    .all(|cell| cell.parse::<f64>().is_ok())
        }),
        "expected a Pareto-marked sweep-table row: {log}"
    );
    let sweep: Value = serde_json::from_slice(
        &fs::read(
            artifacts
                .path()
                .join("sweep_aggregate/profile_export_aiperf_sweep.json"),
        )
        .unwrap(),
    )
    .unwrap();
    assert!(sweep["metadata"].get("recipe_name").is_none());
    assert!(sweep["metadata"].get("sla_constraints").is_some());
    // The published aggregate names the axes the active recipe declared
    // (oracle `_sweep_aggregate.py`: `metadata.pareto_axes = axes.model_dump()`).
    assert_eq!(
        sweep["metadata"]["pareto_axes"],
        serde_json::json!({
            "x_metric": "request_latency",
            "x_stat": "p95",
            "x_minimize": true,
            "y_metric": "output_token_throughput",
            "y_stat": "avg",
            "y_maximize": true,
            "series_keys": [],
        })
    );
}

#[test]
fn cli_sweepflags_pareto_search_sla_remains_inert() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--request-count",
            "1",
            "--search-recipe",
            "pareto-sweep",
            "--isl-osl-pairs",
            "8/4",
            "--concurrency",
            "1,2",
            "--search-sla",
            "request_latency:p99:lt:0.0001",
        ],
    );
    assert!(output.status.success(), "{}", stderr(&output));
    let sweep: Value = serde_json::from_slice(
        &fs::read(
            artifacts
                .path()
                .join("sweep_aggregate/profile_export_aiperf_sweep.json"),
        )
        .unwrap(),
    )
    .unwrap();
    assert!(sweep["metadata"].get("sla_constraints").is_none());
    assert!(sweep["metadata"].get("recipe_name").is_none());
    // `pareto-sweep` is the only built-in recipe declaring plot series keys.
    assert_eq!(
        sweep["metadata"]["pareto_axes"]["series_keys"],
        serde_json::json!(["isl", "osl"])
    );
    assert_eq!(sweep["metadata"]["pareto_axes"]["x_stat"], "p95");
    assert!(
        artifacts
            .path()
            .join("sweep_aggregate/pareto_sweep.json")
            .is_file()
    );
}

#[test]
fn config_sweepflags_convergence_stat_override_executes_with_file_metric() {
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("base.yaml");
    fs::write(&config, format!("{SWEEPFLAGS_BASE}multiRun:\n  numRuns: 2\n  convergence: {{metric: request_latency, stat: avg}}\n")).unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--config",
            config.to_str().unwrap(),
            "--convergence-stat",
            "p99",
        ],
    );
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(root_summaries(artifacts.path()).len(), 2);
}

#[test]
fn config_convergence_decoders_accept_normalized_oracle_spellings() {
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("base.yaml");
    fs::write(
        &config,
        format!(
            "{SWEEPFLAGS_BASE}multiRun:\n  numRuns: 2\n  convergence: {{metric: request_latency, stat: P50, mode: CI-WIDTH}}\n"
        ),
    )
    .unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(artifacts.path(), &["--config", config.to_str().unwrap()]);
    assert!(output.status.success(), "{}", stderr(&output));
    assert_eq!(root_summaries(artifacts.path()).len(), 2);
}

#[test]
fn config_sweepflags_scenarios_reject_magic_parameters_before_execution() {
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("base.yaml");
    fs::write(&config, format!("{SWEEPFLAGS_BASE}sweep:\n  type: scenarios\n  runs:\n    - name: first\n      benchmark: {{phases: {{type: concurrency, concurrency: 1, requests: 1}}}}\n    - name: second\n      benchmark: {{phases: {{type: concurrency, concurrency: 2, requests: 1}}}}\n")).unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &["--config", config.to_str().unwrap(), "--concurrency", "1,2"],
    );
    assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
    assert!(
        stderr(&output)
            .contains("sweep.parameters: extra inputs are not permitted for this sweep type"),
        "{}",
        stderr(&output)
    );
    assert!(root_summaries(artifacts.path()).is_empty());
}

#[test]
fn direct_search_requires_the_complete_objective_contract() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &["--search-space", "phases.profiling.concurrency:1,8:int"],
    );
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("--search-metric is required with --search-space"),
        "{}",
        stderr(&output)
    );
}

#[test]
fn direct_search_rejects_an_initial_budget_that_never_fits_the_planner() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--search-space",
            "phases.profiling.concurrency:1,8:int",
            "--search-metric",
            "output_token_throughput",
            "--search-direction",
            "maximize",
            "--search-max-iterations",
            "5",
            "--search-initial-points",
            "5",
        ],
    );
    assert!(!output.status.success());
    assert!(
        stderr(&output)
            .contains("--search-initial-points must be less than --search-max-iterations"),
        "{}",
        stderr(&output)
    );
}

#[test]
fn direct_search_sla_grammar_fails_before_helper_startup() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--search-space",
            "phases.profiling.concurrency:1,8:int",
            "--search-metric",
            "output_token_throughput",
            "--search-direction",
            "maximize",
            "--search-max-iterations",
            "6",
            "--search-sla",
            "time_to_first_token:nope:lt:200",
        ],
    );
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("--search-sla stat must be one of"),
        "{}",
        stderr(&output)
    );
}

#[test]
fn direct_search_pooled_requires_a_percentile_stat() {
    // Pooling only differs from the mean when the stat is a percentile, so
    // `pooled` with `avg` is refused rather than silently doing nothing.
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--search-space",
            "phases.profiling.concurrency:1,8:int",
            "--search-metric",
            "output_token_throughput",
            "--search-direction",
            "maximize",
            "--search-max-iterations",
            "6",
            "--search-stat",
            "avg",
            "--search-percentile-pooling",
            "pooled",
        ],
    );
    assert!(!output.status.success(), "{}", stderr(&output));
    assert!(
        stderr(&output).contains("pooled requires a percentile objective stat"),
        "{}",
        stderr(&output)
    );
    assert!(root_summaries(artifacts.path()).is_empty());
}

#[test]
fn tiered_search_requires_between_two_and_ten_tiers() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--search-space",
            "phases.profiling.concurrency:1,8:int",
            "--search-metric",
            "output_token_throughput",
            "--search-direction",
            "maximize",
            "--search-max-iterations",
            "6",
            "--search-sla-tier",
            "gold:time_to_first_token:p95:lt:200",
        ],
    );
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("--search-sla-tier requires between 2 and 10 tiers"),
        "{}",
        stderr(&output)
    );
}

#[test]
fn recipe_defining_search_flags_are_rejected() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--search-recipe",
            "max-throughput-ttft-sla",
            "--ttft-sla-ms",
            "200",
            "--search-metric",
            "request_latency",
        ],
    );
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("recipe-defining --search-* flags"),
        "{}",
        stderr(&output)
    );
}

#[test]
fn direct_search_rejects_rate_series_as_a_dimension() {
    // `rate_series` is a piecewise-linear schedule, not a scalar the planner
    // can sample between two bounds. The shared dimension validator refuses it
    // on every phase and input source (upstream a07eb037).
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--search-space",
            "rate_series:1,8:real",
            "--search-metric",
            "output_token_throughput",
            "--search-direction",
            "maximize",
            "--search-max-iterations",
            "6",
        ],
    );
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("rate_series is a piecewise-linear rate schedule"),
        "{}",
        stderr(&output)
    );
}

#[test]
fn direct_search_field_errors_wrap_the_authored_entry_without_parser_internals() {
    let raw = "phases.warmup.rate_ramp.duration:0,10";
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--search-space",
            raw,
            "--search-metric",
            "output_token_throughput",
            "--search-direction",
            "maximize",
            "--search-max-iterations",
            "6",
        ],
    );
    let message = stderr(&output);
    assert!(!output.status.success(), "{message}");
    assert!(
        message.contains(&format!(
            "--search-space '{raw}': search-space dim 'phases.warmup.rate_ramp.duration': lower bound must be > 0 (got 0.0)."
        )),
        "{message}"
    );
    assert!(
        !message.contains("validation error")
            && !message.contains("input_value")
            && !message.contains("errors.pydantic.dev"),
        "{message}"
    );
}

#[test]
fn direct_search_scalar_rate_with_fixed_rate_series_starts_no_trial() {
    let fixture = tempfile::tempdir().unwrap();
    let series = fixture.path().join("series.json");
    fs::write(&series, r#"[{"time_s":0,"qps":2},{"time_s":5,"qps":7}]"#).unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--request-count",
            "1",
            "--request-rate-series",
            series.to_str().unwrap(),
            "--search-space",
            "rate:1,10:real",
            "--search-metric",
            "output_token_throughput",
            "--search-direction",
            "maximize",
            "--search-max-iterations",
            "6",
        ],
    );
    let message = stderr(&output);
    assert!(!output.status.success(), "{message}");
    assert!(
        message.contains("cannot sample phases.profiling.rate")
            && message.contains("defines rate_series"),
        "{message}"
    );
    assert!(root_summaries(artifacts.path()).is_empty(), "{message}");
    assert!(
        !artifacts.path().join("adaptive_search").exists(),
        "planner startup must not create a trial journal: {message}"
    );
}

#[test]
fn direct_search_rate_ramp_dimensions_require_a_base_rate() {
    for raw in [
        "phases.profiling.rate_ramp:1,60:real",
        "phases.profiling.rate_ramp.duration:1,60:real",
    ] {
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_profile(
            artifacts.path(),
            &[
                "--request-count",
                "1",
                "--search-space",
                raw,
                "--search-metric",
                "output_token_throughput",
                "--search-direction",
                "maximize",
                "--search-max-iterations",
                "6",
            ],
        );
        let message = stderr(&output);
        assert!(!output.status.success(), "{raw}: {message}");
        assert!(
            message.contains("also requires a base rate"),
            "{raw}: {message}"
        );
        assert!(root_summaries(artifacts.path()).is_empty());
    }
}

#[cfg(unix)]
#[test]
fn direct_search_nested_rate_ramp_duration_with_request_rate_stays_poisson() {
    let (_fixture, binary) =
        installed_adaptive_fixture_with_path(&[5, 5], "phases.profiling.rate_ramp.duration");
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_installed_profile(
        &binary,
        artifacts.path(),
        &[
            "--request-count",
            "1",
            "--request-rate",
            "10",
            "--search-space",
            "phases.profiling.rate_ramp.duration:1,60:real",
            "--search-metric",
            "output_token_throughput",
            "--search-direction",
            "maximize",
            "--search-max-iterations",
            "2",
            "--search-initial-points",
            "1",
        ],
    );
    assert!(output.status.success(), "{}", stderr(&output));
    let summaries = root_summaries(artifacts.path());
    assert_eq!(summaries.len(), 2);
    for (_, summary) in summaries {
        let phase = &summary["input_config"]["phases"][0];
        assert_eq!(phase["type"], "poisson");
        assert_eq!(phase["rate"], 10.0);
        assert_eq!(phase["rate_ramp"]["duration"], 5.0);
    }
}

#[test]
fn grid_recipe_rejects_adaptive_budget_overrides() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--search-recipe",
            "concurrency-ramp",
            "--search-max-iterations",
            "20",
        ],
    );
    assert!(!output.status.success());
    assert!(
        stderr(&output).contains("only meaningful for adaptive recipes"),
        "{}",
        stderr(&output)
    );
}

fn root_summaries(artifact_dir: &Path) -> Vec<(PathBuf, Value)> {
    fn walk(path: &Path, summaries: &mut Vec<(PathBuf, Value)>) {
        let Ok(entries) = fs::read_dir(path) else {
            return;
        };
        for entry in entries.filter_map(Result::ok) {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, summaries);
            } else if path
                .file_name()
                .is_some_and(|name| name == "profile_export_aiperf.json")
                && !path
                    .components()
                    .any(|component| component.as_os_str() == "phases")
            {
                let document = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
                summaries.push((path, document));
            }
        }
    }
    let mut summaries = Vec::new();
    walk(artifact_dir, &mut summaries);
    summaries.sort_by(|left, right| left.0.cmp(&right.0));
    summaries
}

#[test]
fn multi_run_defaults_seed_workloads_and_removes_later_warmups() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--request-count",
            "1",
            "--concurrency",
            "1",
            "--warmup-request-count",
            "1",
            "--num-profile-runs",
            "2",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summaries = root_summaries(artifacts.path());
    assert_eq!(summaries.len(), 2);
    assert!(
        artifacts
            .path()
            .join("profile_runs/run_0001/profile_export_aiperf.json")
            .is_file()
    );
    assert!(
        artifacts
            .path()
            .join("profile_runs/run_0002/profile_export_aiperf.json")
            .is_file()
    );
    assert_eq!(summaries[0].1["run_info"]["random_seed"], 42);
    assert_eq!(summaries[1].1["run_info"]["random_seed"], 42);
    assert_eq!(
        summaries[0].1["input_config"]["phases"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        summaries[1].1["input_config"]["phases"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn implicit_request_count_is_flat_across_a_concurrency_sweep() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(artifacts.path(), &["--concurrency", "1,7"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut cells = root_summaries(artifacts.path())
        .into_iter()
        .map(|(_, summary)| {
            let phase = &summary["input_config"]["phases"][0];
            (
                phase["concurrency"].as_u64().unwrap(),
                phase["requests"].as_u64().unwrap(),
            )
        })
        .collect::<Vec<_>>();
    cells.sort_unstable();
    assert_eq!(cells, vec![(1, 14), (7, 14)]);
}

#[test]
fn implicit_request_count_is_resolved_for_one_concurrency_coordinate() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(artifacts.path(), &["--concurrency", "7"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summaries = root_summaries(artifacts.path());
    assert_eq!(summaries.len(), 1);
    let phase = &summaries[0].1["input_config"]["phases"][0];
    assert_eq!(phase["concurrency"], 7);
    assert_eq!(phase["requests"], 14);
}

#[test]
fn implicit_request_count_uses_the_flat_floor_for_a_rate_phase() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &["--request-rate", "5", "--concurrency", "8"],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summaries = root_summaries(artifacts.path());
    assert_eq!(summaries.len(), 1);
    let phase = &summaries[0].1["input_config"]["phases"][0];
    assert_eq!(phase["concurrency"], 8);
    assert_eq!(phase["rate"], 5.0);
    assert_eq!(phase["requests"], 10);
}

// A rate series paces requests like a scalar `--request-rate`, so it must not
// take the `2 x concurrency` fill either: without the exclusion in
// `sized_by_concurrency`, this run would resolve `max(10, 2 x 8) = 16`.
#[test]
fn implicit_request_count_uses_the_flat_floor_for_a_rate_series_phase() {
    let scratch = tempfile::tempdir().unwrap();
    let series = scratch.path().join("series.json");
    fs::write(
        &series,
        r#"[{"time_s":0.0,"qps":1000.0},{"time_s":1.0,"qps":2000.0}]"#,
    )
    .unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--request-rate-series",
            series.to_str().unwrap(),
            "--concurrency",
            "8",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summaries = root_summaries(artifacts.path());
    assert_eq!(summaries.len(), 1);
    let phase = &summaries[0].1["input_config"]["phases"][0];
    assert_eq!(phase["concurrency"], 8);
    // Not `concurrency`: that is the kind this phase must not resolve to. The
    // exact rate-controlled kind is a separate question (the oracle picks
    // poisson by default where native picks constant), so pinning `constant`
    // here would tie a sizing test to an unrelated default.
    assert_ne!(
        phase["type"], "concurrency",
        "a rate-series phase must not resolve as a concurrency phase: {phase}"
    );
    assert_eq!(
        phase["rate_series"]["points"],
        serde_json::json!([
            {"time_s": 0.0, "qps": 1000.0},
            {"time_s": 1.0, "qps": 2000.0},
        ]),
        "the authored series must survive lowering unchanged: {phase}"
    );
    assert_eq!(phase["requests"], 10);
}

#[test]
fn implicit_request_count_is_announced() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(artifacts.path(), &["--concurrency", "7"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let log = combined(&output);
    assert!(
        log.contains(
            "No stop condition given; defaulting to 14 requests (max(10, 2 x concurrency 7))."
        ),
        "{log}"
    );
    assert!(
        log.contains("Pass --request-count, --num-conversations, or --benchmark-duration"),
        "{log}"
    );
}

#[test]
fn non_concurrency_sweep_does_not_claim_concurrency_was_swept() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(artifacts.path(), &["--concurrency", "7", "--isl", "8,16"]);
    assert!(output.status.success(), "{}", stderr(&output));
    let log = combined(&output);
    assert!(
        log.contains("defaulting to 14 requests (max(10, 2 x concurrency 7))."),
        "{log}"
    );
    assert!(!log.contains("largest swept concurrency"), "{log}");
}

// A user-centric phase's sizing is governed by `--num-users`, so the implicit
// request-count fill keeps the flat floor of ten instead of scaling by the
// `--concurrency` cap, which is the phase's session-admission ceiling rather
// than the source of its request budget.
//
// The oracle keeps the flat floor there: its `keeps_flat_floor` predicate's
// USER_CENTRIC disjunct (`prof["type"] == PhaseType.USER_CENTRIC`, pinned
// `a56e9873` `_converter_profiling.py:508-510`) holds
// the flat assignment at `:516` and leaves the concurrency scaling at `:518`
// to CONCURRENCY phases only. This fill implements every disjunct of that
// predicate — scenario, user-centric rate, and a searched `users` dimension —
// not the user-centric case alone: `apply_scenario_arg_defaults` supplies a
// timed scenario's default duration before this fill, so timed scenarios never
// receive an implicit request cap, and scenarios without a declared duration
// still keep the flat floor.
// User-centric runs use ten requests. Scaling by the cap multiplied the budget
// by the cap and, past `users > 10`, admitted a user count the flat floor
// refuses (`--request-count must be >= --num-users`).
#[test]
fn implicit_request_count_stays_flat_for_a_user_centric_phase() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--user-centric-rate",
            "5",
            "--num-users",
            "2",
            "--concurrency",
            "80",
            "--session-turns-mean",
            "3",
            "--session-turns-stddev",
            "0",
        ],
    );
    assert!(output.status.success(), "{}", stderr(&output));
    let summaries = root_summaries(artifacts.path());
    assert_eq!(summaries.len(), 1);
    let phase = &summaries[0].1["input_config"]["phases"][0];
    assert_eq!(phase["type"], "user_centric");
    assert_eq!(phase["concurrency"], 80);
    assert_eq!(
        phase["requests"], 10,
        "a user-centric phase is sized by --num-users, not by the concurrency cap: {phase}"
    );
}

// The swept case uses `8,20`, not `11,20`: users=8 clears the
// `--request-count >= --num-users` guard, so the refusal below can only come
// from the users=20 coordinate. A collapsed sweep that ran only the first
// coordinate would succeed, so the exit status discriminates. Collapse to the
// last coordinate is not caught by this test: it would still refuse and name
// `--num-users (20)`, the same diagnostic the full sweep reports.
#[test]
fn implicit_user_centric_budget_refuses_users_above_ten_in_single_and_swept_runs() {
    for users in ["20", "8,20"] {
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_profile(
            artifacts.path(),
            &[
                "--user-centric-rate",
                "5",
                "--num-users",
                users,
                "--concurrency",
                "80",
                "--session-turns-mean",
                "3",
                "--session-turns-stddev",
                "0",
            ],
        );
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        let message = combined(&output);
        assert!(message.contains("--request-count (10)"), "{message}");
        assert!(message.contains("--num-users (20)"), "{message}");
        assert!(
            message.contains("Each user needs at least one request"),
            "{message}"
        );
    }
}

#[test]
fn user_centric_concurrency_example_accepts_an_explicit_request_budget() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--user-centric-rate",
            "1.0",
            "--num-users",
            "15",
            "--concurrency",
            "15",
            "--request-count",
            "30",
            "--session-turns-mean",
            "2",
            "--session-turns-stddev",
            "0",
        ],
    );
    assert!(output.status.success(), "{}", combined(&output));
    let summaries = root_summaries(artifacts.path());
    assert_eq!(summaries.len(), 1);
    assert_eq!(summaries[0].1["input_config"]["phases"][0]["requests"], 30);
}

// Write a 12-conversation `multi_turn` fixture (two text turns per session)
// and return its path string for `--input-file`.
fn write_multi_turn_fixture(dir: &Path) -> String {
    let mut rows = String::new();
    for index in 0..12 {
        rows.push_str(&format!(
            "{{\"session_id\":\"session-{index:02}\",\"turns\":[{{\"text\":\"question {index}\"}},{{\"text\":\"follow up {index}\"}}]}}\n"
        ));
    }
    let path = dir.join("multi_turn.jsonl");
    fs::write(&path, rows).expect("write multi_turn fixture");
    path.to_str().expect("UTF-8 fixture path").to_owned()
}

fn raw_records(artifact_dir: &Path) -> Vec<Value> {
    fs::read_to_string(artifact_dir.join("profile_export_raw.jsonl"))
        .expect("raw records export")
        .lines()
        .map(|line| serde_json::from_str(line).expect("raw record JSON"))
        .collect()
}

// A file dataset with no `--request-count` gets the generic implicit
// fill `max(2 * concurrency, 10)`, never the loaded conversation count. The
// dataset-size autofill covers fixed-schedule trace datasets and loaders that
// declare `full_pass_by_default`; a plain file dataset is neither, so the full
// 12-conversation corpus loads (`inputs.json`) and recycles to fill the
// 160-turn cap.
#[test]
fn implicit_request_count_applies_to_file_datasets_without_dataset_sizing() {
    let artifacts = tempfile::tempdir().unwrap();
    let dataset = write_multi_turn_fixture(artifacts.path());
    let output = run_profile(
        artifacts.path(),
        &[
            "--input-file",
            &dataset,
            "--custom-dataset-type",
            "multi_turn",
            "--concurrency",
            "80",
            "--export-level",
            "raw",
        ],
    );
    assert!(output.status.success(), "{}", stderr(&output));
    let summaries = root_summaries(artifacts.path());
    assert_eq!(summaries.len(), 1);
    let phase = &summaries[0].1["input_config"]["phases"][0];
    assert_eq!(phase["concurrency"], 80);
    assert_eq!(phase["requests"], 160);

    let inputs: Value = serde_json::from_slice(
        &fs::read(artifacts.path().join("inputs.json")).expect("inputs.json"),
    )
    .expect("inputs.json JSON");
    assert_eq!(
        inputs["data"].as_array().expect("inputs data").len(),
        12,
        "the whole file corpus loads regardless of the request cap"
    );

    let records = raw_records(artifacts.path());
    let profiling: Vec<&Value> = records
        .iter()
        .filter(|record| record["metadata"]["benchmark_phase"] == "profiling")
        .collect();
    assert_eq!(profiling.len(), 160, "dispatched turns fill the cap");
    let conversations: std::collections::BTreeSet<&str> = profiling
        .iter()
        .map(|record| {
            record["metadata"]["conversation_id"]
                .as_str()
                .expect("conversation_id")
        })
        .collect();
    assert_eq!(
        conversations.len(),
        12,
        "every loaded conversation dispatches; the cap recycles the corpus"
    );
}

// The fill's floor binds below the dataset size: at concurrency 4 the cap is
// 10 turns against a 12-conversation corpus (the sibling test proves
// corpus-wide recycling at the 160 cap).
#[test]
fn implicit_request_count_floors_at_ten_for_file_datasets() {
    let artifacts = tempfile::tempdir().unwrap();
    let dataset = write_multi_turn_fixture(artifacts.path());
    let output = run_profile(
        artifacts.path(),
        &[
            "--input-file",
            &dataset,
            "--custom-dataset-type",
            "multi_turn",
            "--concurrency",
            "4",
            "--export-level",
            "raw",
        ],
    );
    assert!(output.status.success(), "{}", stderr(&output));
    let summaries = root_summaries(artifacts.path());
    assert_eq!(summaries.len(), 1);
    let phase = &summaries[0].1["input_config"]["phases"][0];
    assert_eq!(phase["concurrency"], 4);
    assert_eq!(phase["requests"], 10);

    let records = raw_records(artifacts.path());
    let profiling = records
        .iter()
        .filter(|record| record["metadata"]["benchmark_phase"] == "profiling")
        .count();
    assert_eq!(profiling, 10, "dispatched turns stop at the floor");
}

#[test]
fn phase_magic_lists_expand_as_typed_zip_coordinates() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--streaming",
            "--concurrency",
            "4",
            "--prefill-concurrency",
            "1,2",
            "--request-rate",
            "3,5",
            "--request-count",
            "10,20",
            "--benchmark-duration",
            "7,9",
            "--sweep-type",
            "zip",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut coordinates = root_summaries(artifacts.path())
        .into_iter()
        .map(|(_, summary)| {
            let phase = &summary["input_config"]["phases"][0];
            (
                phase["prefill_concurrency"].as_u64().unwrap(),
                phase["rate"].as_f64().unwrap() as u64,
                phase["requests"].as_u64().unwrap(),
                phase["duration"].as_f64().unwrap() as u64,
            )
        })
        .collect::<Vec<_>>();
    coordinates.sort_unstable();
    assert_eq!(coordinates, vec![(1, 3, 10, 7), (2, 5, 20, 9)]);
}

#[test]
fn session_and_user_magic_lists_expand_as_typed_grid_coordinates() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--user-centric-rate",
            "10",
            "--num-users",
            "2,3",
            "--num-conversations",
            "4,5",
            "--session-turns-mean",
            "2",
            "--session-turns-stddev",
            "0",
            "--sweep-type",
            "grid",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut coordinates = root_summaries(artifacts.path())
        .into_iter()
        .map(|(_, summary)| {
            let phase = &summary["input_config"]["phases"][0];
            (
                phase["users"].as_u64().unwrap(),
                phase["sessions"].as_u64().unwrap(),
            )
        })
        .collect::<Vec<_>>();
    coordinates.sort_unstable();
    assert_eq!(coordinates, vec![(2, 4), (2, 5), (3, 4), (3, 5)]);
}

#[test]
fn zip_magic_lists_require_equal_lengths() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--concurrency",
            "1,2",
            "--request-count",
            "10,20,30",
            "--sweep-type",
            "zip",
        ],
    );
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("equal lengths"));
}

#[test]
fn vary_seed_per_trial_uses_python_compatible_sha256_vectors() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--request-count",
            "1",
            "--concurrency",
            "1",
            "--random-seed",
            "42",
            "--num-profile-runs",
            "2",
            "--vary-seed-per-trial",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let seeds = root_summaries(artifacts.path())
        .into_iter()
        .map(|(_, summary)| summary["run_info"]["random_seed"].as_u64().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        seeds,
        vec![6_858_774_025_263_032_934, 4_337_237_111_802_998_792]
    );
}

/// A one-trial vary run still derives its per-trial seed: the oracle's
/// resolve_run_seed vary arm carries no num_runs condition (pinned
/// ai-dynamo/aiperf @ 62510dc2b). The
/// pinned vector is `derive_trial_seed(42, "base", 0)` (unit-pinned beside
/// the algebra in profile.rs): the sweep-less static coordinate's label is
/// `"base"`, so the seed assertion also proves the label input at runtime.
#[test]
fn vary_seed_per_trial_derives_a_trial_seed_for_one_trial() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--request-count",
            "1",
            "--concurrency",
            "1",
            "--random-seed",
            "42",
            "--num-profile-runs",
            "1",
            "--vary-seed-per-trial",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let seeds = root_summaries(artifacts.path())
        .into_iter()
        .map(|(_, summary)| summary["run_info"]["random_seed"].as_u64().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(seeds, vec![6_858_774_025_263_032_934]);
}

#[cfg(unix)]
fn run_installed_profile(binary: &Path, artifact_dir: &Path, extra: &[&str]) -> Output {
    spawn_output(
        Command::new(binary)
            .args([
                "profile",
                "--model",
                "mock-model",
                "--tokenizer",
                "builtin",
                "--dry-run",
                "--dry-run-clock",
                "sim",
                "--output-artifact-dir",
                artifact_dir.to_str().expect("UTF-8 artifact path"),
            ])
            .args(extra),
    )
}

#[cfg(unix)]
fn adaptive_seed_args<'a>(extra: &'a [&'a str]) -> Vec<&'a str> {
    let mut args = vec![
        "--request-count",
        "1",
        "--concurrency",
        "1",
        "--random-seed",
        "42",
        "--search-space",
        "phases.profiling.concurrency:1,8:int",
        "--search-metric",
        "output_token_throughput",
        "--search-direction",
        "maximize",
        "--search-max-iterations",
        "4",
        "--search-initial-points",
        "1",
    ];
    args.extend_from_slice(extra);
    args
}

/// Non-vary adaptive runs keep the base seed on iteration 0 and derive one
/// SHA-256 seed per variation afterwards, pinned to the oracle algebra
/// (ai-dynamo/aiperf @ 62510dc2b). `search_iter_0003`'s unmasked prefix is
/// 10420547904044296590, so the last vector also proves the 63-bit mask.
#[cfg(unix)]
#[test]
fn adaptive_non_vary_iterations_derive_oracle_variation_seeds() {
    let (_fixture, binary) = installed_adaptive_fixture(&[3, 5, 2, 7]);
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_installed_profile(&binary, artifacts.path(), &adaptive_seed_args(&[]));
    assert!(output.status.success(), "{}", stderr(&output));
    let seeds = root_summaries(artifacts.path())
        .into_iter()
        .map(|(_, summary)| summary["run_info"]["random_seed"].as_u64().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        seeds,
        vec![
            42,
            7_270_971_771_351_893_726,
            703_869_133_352_063_571,
            1_197_175_867_189_520_782
        ]
    );
}

/// Every trial of a non-vary adaptive cell shares the variation's seed.
#[cfg(unix)]
#[test]
fn adaptive_non_vary_cells_share_the_variation_seed_across_trials() {
    let (_fixture, binary) = installed_adaptive_fixture(&[3, 5, 2, 7]);
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_installed_profile(
        &binary,
        artifacts.path(),
        &adaptive_seed_args(&["--num-profile-runs", "2"]),
    );
    assert!(output.status.success(), "{}", stderr(&output));
    let seeds = root_summaries(artifacts.path())
        .into_iter()
        .map(|(_, summary)| summary["run_info"]["random_seed"].as_u64().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        seeds,
        vec![
            42,
            42,
            7_270_971_771_351_893_726,
            7_270_971_771_351_893_726,
            703_869_133_352_063_571,
            703_869_133_352_063_571,
            1_197_175_867_189_520_782,
            1_197_175_867_189_520_782
        ]
    );
}

/// Vary adaptive runs derive one seed per (iteration, trial) at every
/// num_runs, including single-trial cells: the oracle's vary arm has no
/// num_runs condition (pinned ai-dynamo/aiperf @ 62510dc2b). Vectors are
/// `derive_trial_seed(42, "search_iter_XXXX", 0)` per iteration, recomputed
/// from the oracle algebra and cross-checked against the in-tree e2e pins.
#[cfg(unix)]
#[test]
fn adaptive_vary_single_trial_cells_derive_oracle_trial_seeds() {
    let (_fixture, binary) = installed_adaptive_fixture(&[3, 5, 2, 7]);
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_installed_profile(
        &binary,
        artifacts.path(),
        &adaptive_seed_args(&["--vary-seed-per-trial"]),
    );
    assert!(output.status.success(), "{}", stderr(&output));
    let seeds = root_summaries(artifacts.path())
        .into_iter()
        .map(|(_, summary)| summary["run_info"]["random_seed"].as_u64().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        seeds,
        vec![
            1_515_683_629_333_995_574,
            8_800_493_168_100_303_552,
            5_175_907_313_422_771_668,
            5_256_221_392_581_138_883
        ]
    );
}

#[test]
fn static_coordinates_are_all_validated_before_any_execution() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--streaming",
            "--concurrency",
            "2,1",
            "--prefill-concurrency",
            "1,2",
            "--request-count",
            "1",
        ],
    );
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("prefill_concurrency"));
    assert!(
        root_summaries(artifacts.path()).is_empty(),
        "no valid cell may execute before every coordinate passes validation"
    );
}

#[test]
fn explicit_negative_single_run_toggles_are_rejected() {
    for flag in [
        "--no-profile-run-disable-warmup-after-first",
        "--no-set-consistent-seed",
    ] {
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_profile(artifacts.path(), &[flag]);
        assert!(!output.status.success(), "unexpected success for {flag}");
    }
}

#[test]
fn multi_run_policy_ranges_fail_before_execution() {
    for extra in [
        vec!["--num-profile-runs", "0"],
        vec!["--num-profile-runs", "11"],
        vec!["--num-profile-runs", "2", "--confidence-level", "1"],
        vec![
            "--num-profile-runs",
            "1",
            "--profile-run-cooldown-seconds",
            "1",
        ],
    ] {
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_profile(artifacts.path(), &extra);
        assert!(!output.status.success(), "unexpected success for {extra:?}");
        assert!(root_summaries(artifacts.path()).is_empty());
    }
}

#[test]
fn named_variants_preserve_authored_order_and_receive_stable_variation_identity() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--variant",
            "small:concurrency=1,request_count=1",
            "--sweep-variant",
            "large:concurrency=2,request_count=1",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summaries = root_summaries(artifacts.path());
    assert_eq!(summaries.len(), 2);
    let identities = summaries
        .iter()
        .map(|(_, summary)| {
            (
                summary["run_info"]["variation"]["index"].as_u64().unwrap(),
                summary["run_info"]["variation"]["label"]
                    .as_str()
                    .unwrap()
                    .to_owned(),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(
        identities,
        vec![(1, "large".to_owned()), (0, "small".to_owned())]
    );
}

#[test]
fn multi_run_writes_per_variation_statistical_aggregate() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--request-count",
            "1",
            "--num-profile-runs",
            "2",
            "--confidence-level",
            "0.90",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let aggregate: Value = serde_json::from_slice(
        &fs::read(
            artifacts
                .path()
                .join("aggregate/profile_export_aiperf_aggregate.json"),
        )
        .expect("read multi-run aggregate"),
    )
    .expect("decode multi-run aggregate");
    assert_eq!(aggregate["metadata"]["confidence_level"], 0.90);
    assert_eq!(aggregate["metadata"]["num_profile_runs"], 2);
    assert_eq!(aggregate["metadata"]["num_successful_runs"], 2);
    assert!(aggregate["metrics"].is_object());
    assert!(
        artifacts
            .path()
            .join("aggregate/profile_export_aiperf_aggregate.csv")
            .is_file()
    );
    assert!(
        !artifacts
            .path()
            .join("aggregate/profile_export_aiperf_collated.json")
            .exists(),
        "the collated per-request artifact is published only for adaptive trial convergence"
    );
}

#[test]
fn static_sweep_publishes_single_trial_cell_and_sweep_aggregates() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &["--concurrency", "1,2", "--request-count", "1"],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    for directory in ["concurrency_1", "concurrency_2"] {
        assert!(
            artifacts
                .path()
                .join(directory)
                .join("profile_export_aiperf.json")
                .is_file()
        );
        assert!(
            artifacts
                .path()
                .join(directory)
                .join("aggregate/profile_export_aiperf_aggregate.json")
                .is_file(),
            "single-trial sweep cell {directory} must still publish its degraded confidence aggregate"
        );
    }
    let sweep: Value = serde_json::from_slice(
        &fs::read(
            artifacts
                .path()
                .join("sweep_aggregate/profile_export_aiperf_sweep.json"),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(sweep["aggregation_type"], "sweep");
    assert_eq!(sweep["metadata"]["num_combinations"], 2);
    assert_eq!(sweep["metadata"]["num_trials_per_value"], 1);
    assert_eq!(sweep["metadata"]["confidence_level"], 0.95);
    assert_eq!(
        sweep["metadata"]["sweep_parameters"],
        serde_json::json!([{"name": "concurrency", "values": [1, 2]}])
    );
    assert_eq!(
        sweep["per_combination_metrics"].as_array().unwrap().len(),
        2
    );
    assert_eq!(
        sweep["per_combination_metrics"][0]["parameters"]["concurrency"],
        1
    );
    assert!(sweep["best_configurations"].is_object());
    assert!(sweep["pareto_optimal"].is_array());
    assert!(
        artifacts
            .path()
            .join("sweep_aggregate/profile_export_aiperf_sweep.csv")
            .is_file()
    );
    let csv = fs::read_to_string(
        artifacts
            .path()
            .join("sweep_aggregate/profile_export_aiperf_sweep.csv"),
    )
    .unwrap();
    assert!(csv.contains("Best Configurations"));
    assert!(csv.contains("Pareto Optimal Points"));
}

#[test]
fn independent_static_sweep_uses_documented_trial_and_aggregate_layout() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--concurrency",
            "1,2",
            "--request-count",
            "1",
            "--num-profile-runs",
            "2",
            "--parameter-sweep-mode",
            "independent",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    for directory in ["concurrency_1", "concurrency_2"] {
        assert!(
            artifacts
                .path()
                .join(directory)
                .join("profile_runs/trial_0001/profile_export_aiperf.json")
                .is_file()
        );
        assert!(
            artifacts
                .path()
                .join(directory)
                .join("profile_runs/trial_0002/profile_export_aiperf.json")
                .is_file()
        );
        assert!(
            artifacts
                .path()
                .join(directory)
                .join("aggregate/profile_export_aiperf_aggregate.json")
                .is_file()
        );
    }
    assert!(
        artifacts
            .path()
            .join("sweep_aggregate/profile_export_aiperf_sweep.json")
            .is_file()
    );
}

#[test]
fn repeated_static_sweep_uses_documented_trial_and_aggregate_layout() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--concurrency",
            "1,2",
            "--request-count",
            "1",
            "--num-profile-runs",
            "2",
            "--parameter-sweep-mode",
            "repeated",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    for directory in ["concurrency_1", "concurrency_2"] {
        assert!(
            artifacts
                .path()
                .join("profile_runs/trial_0001")
                .join(directory)
                .join("profile_export_aiperf.json")
                .is_file()
        );
        assert!(
            artifacts
                .path()
                .join("profile_runs/trial_0002")
                .join(directory)
                .join("profile_export_aiperf.json")
                .is_file()
        );
        assert!(
            artifacts
                .path()
                .join("aggregate")
                .join(directory)
                .join("profile_export_aiperf_aggregate.json")
                .is_file()
        );
    }
    assert!(
        artifacts
            .path()
            .join("aggregate/sweep_aggregate/profile_export_aiperf_sweep.json")
            .is_file()
    );
}

#[test]
fn config_static_coordinates_reapply_typed_cli_overlays_without_losing_warmup() {
    let artifacts = tempfile::tempdir().unwrap();
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("phases.yaml");
    fs::write(
        &config,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: '{{ variables.model }}'\n  endpoint: {url: http://localhost:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases:\n    - {name: warm, kind: warmup, type: concurrency, concurrency: 1, requests: 1}\n    - {name: measure, kind: profiling, type: concurrency, concurrency: 1, requests: 1}\nsweep:\n  type: grid\n  parameters:\n    variables.model: [mock-one, mock-two]\n",
    )
    .unwrap();
    let output = run_profile(
        artifacts.path(),
        &["--config", config.to_str().unwrap(), "--request-count", "3"],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    for (_, summary) in root_summaries(artifacts.path()) {
        let phases = summary["input_config"]["phases"].as_array().unwrap();
        assert_eq!(phases.len(), 2);
        assert_eq!(phases[0]["kind"], "warmup");
        assert_eq!(phases[1]["kind"], "profiling");
        assert_eq!(phases[1]["requests"], 3);
    }
}

#[test]
fn config_scalar_string_coordinates_encode_safe_distinct_directory_components() {
    let artifacts = tempfile::tempdir().unwrap();
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("models.yaml");
    fs::write(
        &config,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: '{{ variables.model }}'\n  endpoint: {url: http://localhost:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\nsweep:\n  type: grid\n  parameters:\n    variables.model: [mock-one, org/model, 'org%2Fmodel']\n",
    )
    .unwrap();
    let output = run_profile(artifacts.path(), &["--config", config.to_str().unwrap()]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        artifacts
            .path()
            .join("model_mock-one/profile_export_aiperf.json")
            .is_file()
    );
    assert!(
        artifacts
            .path()
            .join("model_org%2Fmodel/profile_export_aiperf.json")
            .is_file()
    );
    assert!(
        artifacts
            .path()
            .join("model_org%252Fmodel/profile_export_aiperf.json")
            .is_file()
    );
}

#[test]
fn config_scalar_directory_identities_do_not_alias_json_types() {
    let artifacts = tempfile::tempdir().unwrap();
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("scalar-types.yaml");
    fs::write(
        &config,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {url: http://localhost:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\nsweep:\n  type: grid\n  parameters:\n    variables.tag: [true, 'true', null, 'null']\n",
    )
    .unwrap();
    let output = run_profile(artifacts.path(), &["--config", config.to_str().unwrap()]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    // Preserve Python scalar spellings except where case-insensitive directory
    // identity requires type tags. Existence alone cannot prove non-aliasing.
    let summaries = root_summaries(artifacts.path());
    assert_eq!(summaries.len(), 4);
    let directories = fs::read_dir(artifacts.path())
        .unwrap()
        .map(|entry| entry.unwrap())
        .filter(|entry| entry.file_type().unwrap().is_dir())
        .map(|entry| entry.file_name().to_str().unwrap().to_ascii_lowercase())
        .collect::<std::collections::BTreeSet<_>>();
    for directory in ["tag_bool_true", "tag_string_true", "tag_None", "tag_null"] {
        assert!(directories.contains(&directory.to_ascii_lowercase()));
        assert!(
            artifacts
                .path()
                .join(directory)
                .join("profile_export_aiperf.json")
                .is_file(),
            "missing scalar-identity coordinate {directory}"
        );
    }
    for directory in ["tag_True", "tag_true", "tag_string_null"] {
        assert!(!directories.contains(&directory.to_ascii_lowercase()));
    }
}

#[test]
fn static_directory_identities_reject_traversal_before_execution() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--variant",
            "../escape:concurrency=1,request_count=1",
            "--sweep-variant",
            "safe:concurrency=2,request_count=1",
        ],
    );
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("one safe path component"));
    assert!(root_summaries(artifacts.path()).is_empty());

    let collision_artifacts = tempfile::tempdir().unwrap();
    let collision = run_profile(
        collision_artifacts.path(),
        &[
            "--variant",
            "cell:concurrency=1,request_count=1",
            "--sweep-variant",
            "cell/.:concurrency=2,request_count=1",
        ],
    );
    assert!(!collision.status.success());
    assert!(String::from_utf8_lossy(&collision.stderr).contains("same artifact directory"));
    assert!(root_summaries(collision_artifacts.path()).is_empty());
}

#[test]
fn local_config_v2_grid_executes_each_coordinate_and_preserves_coordinate_identity() {
    let artifacts = tempfile::tempdir().unwrap();
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("grid.yaml");
    fs::write(
        &config,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {url: http://localhost:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\nsweep:\n  type: grid\n  parameters:\n    phases.profiling.concurrency: [1, 2]\n",
    )
    .unwrap();
    let output = run_profile(artifacts.path(), &["--config", config.to_str().unwrap()]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summaries = root_summaries(artifacts.path());
    assert_eq!(summaries.len(), 2);
    let coordinates = summaries
        .iter()
        .map(|(_, summary)| {
            (
                summary["run_info"]["variation"]["index"].as_u64().unwrap(),
                summary["input_config"]["phases"][0]["concurrency"]
                    .as_u64()
                    .unwrap(),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(coordinates, vec![(0, 1), (1, 2)]);
}

#[test]
fn local_config_v2_zip_executes_paired_coordinates_in_authored_value_order() {
    let artifacts = tempfile::tempdir().unwrap();
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("zip.yaml");
    fs::write(
        &config,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {url: http://localhost:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\nsweep:\n  type: zip\n  parameters:\n    phases.profiling.concurrency: [1, 2]\n    phases.profiling.requests: [3, 5]\n",
    )
    .unwrap();
    let output = run_profile(artifacts.path(), &["--config", config.to_str().unwrap()]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let coordinates = root_summaries(artifacts.path())
        .into_iter()
        .map(|(_, summary)| {
            let phase = &summary["input_config"]["phases"][0];
            (
                summary["run_info"]["variation"]["index"].as_u64().unwrap(),
                phase["concurrency"].as_u64().unwrap(),
                phase["requests"].as_u64().unwrap(),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(coordinates, vec![(0, 1, 3), (1, 2, 5)]);
}

#[test]
fn local_config_v2_scenarios_preserve_authored_names_as_variation_labels() {
    let artifacts = tempfile::tempdir().unwrap();
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("scenarios.yaml");
    fs::write(
        &config,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {url: http://localhost:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\nsweep:\n  type: scenarios\n  runs:\n    - name: low\n      values: {phases.profiling.concurrency: 1}\n      benchmark:\n        phases: {type: concurrency, concurrency: 1, requests: 1}\n    - name: high\n      values: {phases.profiling.concurrency: 2}\n      benchmark:\n        phases: {type: concurrency, concurrency: 2, requests: 1}\n",
    )
    .unwrap();
    let output = run_profile(artifacts.path(), &["--config", config.to_str().unwrap()]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut labels = root_summaries(artifacts.path())
        .into_iter()
        .map(|(_, summary)| {
            (
                summary["run_info"]["variation"]["index"].as_u64().unwrap(),
                summary["run_info"]["variation"]["label"]
                    .as_str()
                    .unwrap()
                    .to_owned(),
            )
        })
        .collect::<Vec<_>>();
    labels.sort_by_key(|(index, _)| *index);
    assert_eq!(labels, vec![(0, "low".to_owned()), (1, "high".to_owned())]);
}

// Recipes compose over a sweep-less Config-v2 document and retain their
// scenario coordinates and post-process. A file sweep and CLI recipe are
// competing sweep definitions and fail before execution.
#[test]
fn sweep_less_config_composes_pareto_recipe_coordinates_and_post_process() {
    let artifacts = tempfile::tempdir().unwrap();
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("base.yaml");
    fs::write(
        &config,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {url: http://localhost:8000, streaming: true}\n  dataset: {prompts: {isl: 128, osl: 64}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n",
    )
    .unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--config",
            config.to_str().unwrap(),
            "--search-recipe",
            "pareto-sweep",
            "--isl-osl-pairs",
            "128/128,256/256",
            "--concurrency",
            "1,2",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut cells = root_summaries(artifacts.path())
        .into_iter()
        .map(|(_, summary)| {
            let variation = &summary["run_info"]["variation"];
            let prompts = &summary["input_config"]["datasets"][0]["prompts"];
            (
                variation["index"].as_u64().unwrap(),
                variation["label"].as_str().unwrap().to_owned(),
                prompts["isl"]["mean"].as_f64().unwrap(),
                prompts["osl"]["mean"].as_f64().unwrap(),
                summary["input_config"]["phases"][0]["concurrency"]
                    .as_u64()
                    .unwrap(),
            )
        })
        .collect::<Vec<_>>();
    cells.sort_by_key(|(index, ..)| *index);
    assert_eq!(
        cells,
        vec![
            (0, "shape_128_128_c1".to_owned(), 128.0, 128.0, 1),
            (1, "shape_128_128_c2".to_owned(), 128.0, 128.0, 2),
            (2, "shape_256_256_c1".to_owned(), 256.0, 256.0, 1),
            (3, "shape_256_256_c2".to_owned(), 256.0, 256.0, 2),
        ]
    );
    // The recipe's typed axes overlay the YAML base; every other authored
    // field survives.
    for (_, summary) in root_summaries(artifacts.path()) {
        assert_eq!(
            summary["input_config"]["models"]["items"][0]["name"],
            "mock-model"
        );
        assert!(
            summary["input_config"]["endpoint"]["streaming"]
                .as_bool()
                .unwrap()
        );
    }
    // The Pareto post-process runs and publishes its artifact; the sweep
    // aggregate records all three typed axes, not a bare concurrency grid.
    let pareto: Value = serde_json::from_slice(
        &fs::read(artifacts.path().join("sweep_aggregate/pareto_sweep.json"))
            .expect("read pareto_sweep.json"),
    )
    .expect("decode pareto_sweep.json");
    assert_eq!(pareto["cells"].as_array().unwrap().len(), 4);
    let sweep: Value = serde_json::from_slice(
        &fs::read(
            artifacts
                .path()
                .join("sweep_aggregate/profile_export_aiperf_sweep.json"),
        )
        .expect("read sweep aggregate"),
    )
    .expect("decode sweep aggregate");
    assert_eq!(sweep["metadata"]["num_combinations"], 4);
    assert_eq!(
        sweep["metadata"]["sweep_parameters"],
        serde_json::json!([
            {"name": "isl", "values": [128, 256]},
            {"name": "osl", "values": [128, 256]},
            {"name": "concurrency", "values": [1, 2]},
        ])
    );
}

#[test]
fn config_finite_sweep_conflicts_loudly_with_a_static_recipe() {
    for sweep_block in [
        "sweep:\n  type: grid\n  parameters:\n    phases.profiling.concurrency: [1, 2]\n",
        "sweep:\n  type: scenarios\n  runs:\n    - {name: low, values: {phases.profiling.concurrency: 1}}\n    - {name: high, values: {phases.profiling.concurrency: 2}}\n",
    ] {
        let artifacts = tempfile::tempdir().unwrap();
        let config_dir = tempfile::tempdir().unwrap();
        let config = config_dir.path().join("base.yaml");
        fs::write(
            &config,
            format!(
                "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {{url: http://localhost:8000, streaming: true}}\n  dataset: {{prompts: {{isl: 128, osl: 64}}}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n{sweep_block}"
            ),
        )
        .unwrap();
        let output = run_profile(
            artifacts.path(),
            &[
                "--config",
                config.to_str().unwrap(),
                "--search-recipe",
                "pareto-sweep",
                "--isl-osl-pairs",
                "128/128,256/256",
                "--concurrency",
                "1,2",
            ],
        );
        assert!(!output.status.success());
        assert!(
            stderr(&output)
                .contains("--search-recipe defines its own sweep and cannot be combined with the sweep the config file declares; remove one"),
            "{}",
            stderr(&output)
        );
        assert!(
            root_summaries(artifacts.path()).is_empty(),
            "the conflict must fail before any cell executes"
        );
    }
}

#[test]
fn recipeish_config_sweep_keys_are_rejected_loudly() {
    for (sweep_block, message) in [
        (
            "sweep:\n  type: pareto-sweep\n",
            "unknown sweep type \"pareto-sweep\"",
        ),
        ("sweep:\n  recipe: pareto-sweep\n", "sweep.type"),
    ] {
        let artifacts = tempfile::tempdir().unwrap();
        let config_dir = tempfile::tempdir().unwrap();
        let config = config_dir.path().join("base.yaml");
        fs::write(
            &config,
            format!(
                "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {{url: http://localhost:8000, streaming: true}}\n  dataset: {{prompts: {{isl: 128, osl: 64}}}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n{sweep_block}"
            ),
        )
        .unwrap();
        let output = run_profile(artifacts.path(), &["--config", config.to_str().unwrap()]);
        assert!(!output.status.success());
        assert!(
            stderr(&output).contains(message),
            "expected {message:?} in {}",
            stderr(&output)
        );
    }
}

#[test]
fn pareto_recipe_default_concurrencies_expand_without_duplicating_the_base() {
    let artifacts = tempfile::tempdir().unwrap();
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("base.yaml");
    fs::write(
        &config,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {url: http://localhost:8000, streaming: true}\n  dataset: {prompts: {isl: 128, osl: 64}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n",
    )
    .unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--config",
            config.to_str().unwrap(),
            "--search-recipe",
            "pareto-sweep",
            "--isl-osl-pairs",
            "128/128,256/256",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut labels = root_summaries(artifacts.path())
        .into_iter()
        .map(|(_, summary)| {
            let variation = &summary["run_info"]["variation"];
            (
                variation["index"].as_u64().unwrap(),
                variation["label"].as_str().unwrap().to_owned(),
            )
        })
        .collect::<Vec<_>>();
    labels.sort_by_key(|(index, _)| *index);
    let expected = ["128", "256"]
        .iter()
        .flat_map(|pair| {
            ["1", "4", "16", "64", "256"]
                .iter()
                .map(move |concurrency| format!("shape_{pair}_{pair}_c{concurrency}"))
        })
        .enumerate()
        .map(|(index, label)| (index as u64, label))
        .collect::<Vec<_>>();
    assert_eq!(labels, expected);
    // The recipe's base collapse must not leave the YAML's authored dataset
    // (isl 128, osl 64) behind as an eleventh coordinate.
    for (_, summary) in root_summaries(artifacts.path()) {
        let prompts = &summary["input_config"]["datasets"][0]["prompts"];
        assert_ne!(prompts["osl"]["mean"].as_f64().unwrap(), 64.0);
    }
    let pareto: Value = serde_json::from_slice(
        &fs::read(artifacts.path().join("sweep_aggregate/pareto_sweep.json"))
            .expect("read pareto_sweep.json"),
    )
    .expect("decode pareto_sweep.json");
    assert_eq!(pareto["cells"].as_array().unwrap().len(), 10);
}

// ---------------------------------------------------------------------------
// Identity controls for static sweeps (sweep_id / benchmark_id).
// ---------------------------------------------------------------------------

fn write_grid_config(dir: &Path, name: &str, axis: &str) -> PathBuf {
    let config = dir.join(name);
    fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {{url: http://localhost:8000}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\nsweep:\n  type: grid\n  parameters:\n    variables.x: {axis}\n"
        ),
    )
    .unwrap();
    config
}

/// Python `str(uuid.uuid4())`: 36 lowercase characters, version 4, RFC 4122 variant.
fn is_uuid4(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes.len() == 36
        && bytes.iter().enumerate().all(|(index, byte)| {
            if [8, 13, 18, 23].contains(&index) {
                *byte == b'-'
            } else {
                matches!(byte, b'0'..=b'9' | b'a'..=b'f')
            }
        })
        && bytes[14] == b'4'
        && matches!(bytes[19], b'8' | b'9' | b'a' | b'b')
}

/// Python `uuid.uuid4().hex`: the full 32 lowercase hex characters.
fn is_full_benchmark_id(text: &str) -> bool {
    text.len() == 32
        && text
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// Oracle `BenchmarkPlan.sweep_id` is a fresh `uuid4()` per plan, stamped on
/// every run of that plan, and a sweep run's `benchmark_id` is the full
/// `uuid4().hex` (`LocalSubprocessExecutor.derive_id`). The native role
/// constant `native-profile-static` collides across invocations and cannot
/// join one sweep's exports to the right plan.
#[test]
fn static_sweep_stamps_a_fresh_uuid_sweep_id_and_full_benchmark_ids() {
    let config_dir = tempfile::tempdir().unwrap();
    let config = write_grid_config(config_dir.path(), "identity.yaml", "[1, 2]");
    let mut sweep_ids = Vec::new();
    for _ in 0..2 {
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_profile(artifacts.path(), &["--config", config.to_str().unwrap()]);
        assert!(output.status.success(), "{}", stderr(&output));
        let summaries = root_summaries(artifacts.path());
        assert_eq!(summaries.len(), 2);
        let ids = summaries
            .iter()
            .map(|(_, summary)| {
                summary["run_info"]["sweep_id"]
                    .as_str()
                    .unwrap_or_default()
                    .to_owned()
            })
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(ids.len(), 1, "one plan, one sweep_id: {ids:?}");
        let sweep_id = ids.into_iter().next().unwrap();
        assert!(
            is_uuid4(&sweep_id),
            "sweep_id must be a uuid4: {sweep_id:?}"
        );
        sweep_ids.push(sweep_id);

        let benchmark_ids = summaries
            .iter()
            .map(|(_, summary)| {
                summary["run_info"]["benchmark_id"]
                    .as_str()
                    .unwrap_or_default()
                    .to_owned()
            })
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(benchmark_ids.len(), 2, "every sweep run has its own id");
        for id in &benchmark_ids {
            assert!(
                is_full_benchmark_id(id),
                "a sweep run's benchmark_id is the full 32-hex uuid: {id:?}"
            );
        }
    }
    assert_ne!(
        sweep_ids[0], sweep_ids[1],
        "separate invocations must mint separate sweep ids"
    );
}
