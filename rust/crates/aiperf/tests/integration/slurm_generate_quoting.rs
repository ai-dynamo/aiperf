// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf slurm generate` must emit directives `sbatch` can read back.
//!
//! `sbatch` splits a `#SBATCH` line with its own scanner (`src/sbatch/opt.c`,
//! `get_argument`), not a shell: an unquoted space in a value becomes a second
//! option token and an unquoted `#` starts a comment. A job name containing
//! either therefore has to be quoted in the generated script, or the script is
//! unsubmittable (space) or silently carries a truncated name (`#`).

#![cfg(unix)]

use std::process::{Command, Output};

/// A Config v2 document `slurm generate`'s structural preflight accepts: one
/// model, one finite dataset, one bounded phase. Generation never materializes
/// it, so it only has to carry a valid shape; `benchmark: {}` has no phases and
/// is refused before any directive is written.
const VALID_CONFIG: &str = "\
schemaVersion: \"2.0\"
benchmark:
  model: mock-model
  endpoint:
    url: http://127.0.0.1:8000/v1/chat/completions
    type: chat
  dataset:
    type: synthetic
    entries: 8
    prompts:
      isl: 50
      osl: 20
  phases:
    type: concurrency
    requests: 4
    concurrency: 2
";

#[test]
fn invalid_script_path_syntax_is_a_usage_error_before_file_inspection() {
    for flag in ["--config", "--run-dir", "--executable"] {
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command.args(["slurm", "generate", "--worker-groups", "2"]);
        if flag != "--config" {
            command.args(["--config", "/nonexistent/part2-config.yaml"]);
        }
        let output = command
            .args([flag, "/nonexistent/a\nb"])
            .output()
            .expect("spawn generation with invalid path syntax");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(2), "{flag}: {stderr}");
        assert!(
            stderr.contains(flag),
            "the refusal must name the rejected option {flag}: {stderr}"
        );
        assert!(stderr.contains("line break"), "{flag}: {stderr}");
        assert!(output.stdout.is_empty(), "{flag}: no script on refusal");
    }
}

/// A clean argv path can still resolve to a path that cannot be emitted: a
/// symlink whose target name carries a line break. That value comes from the
/// filesystem, not argv, so the documented exit-code policy
/// (`docs/rust/reference/cli-exit-codes.md`) keeps it a runtime failure (exit 1) —
/// unlike the argv-only refusal above.
#[test]
fn a_resolved_path_with_a_line_break_is_a_runtime_failure() {
    let directory = tempfile::tempdir().expect("fixture directory");
    let target = directory.path().join("a\nb.yaml");
    // A valid config isolates the filesystem-derived path refusal from the
    // earlier structural preflight.
    std::fs::write(&target, VALID_CONFIG).expect("write config");
    let link = directory.path().join("clean.yaml");
    std::os::unix::fs::symlink(&target, &link).expect("symlink config");

    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["slurm", "generate", "--worker-groups", "2", "--config"])
    .arg(&link)
    .output()
    .expect("spawn generation with a resolved unsafe path");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(1),
        "a filesystem-derived refusal is a runtime failure:\nstderr:\n{stderr}"
    );
    assert!(stderr.contains("line break"), "{stderr}");
    assert!(output.stdout.is_empty(), "no script on refusal");
}

#[test]
fn every_invalid_directive_names_its_option() {
    for flag in ["--job-name", "--partition", "--account", "--time"] {
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args([
            "slurm",
            "generate",
            "--config",
            "/nonexistent/part2-config.yaml",
            "--worker-groups",
            "2",
            flag,
            "a\nb",
        ])
        .output()
        .expect("spawn generation with invalid directive");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(2), "{flag}: {stderr}");
        assert!(stderr.contains(flag), "missing flag {flag}: {stderr}");
        assert!(stderr.contains("line break"), "{flag}: {stderr}");
        assert!(output.stdout.is_empty());
    }
}

fn generate(config: &std::path::Path, job_name: &str) -> Output {
    let config = config.to_string_lossy().into_owned();
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "slurm",
        "generate",
        "--config",
        config.as_str(),
        "--worker-groups",
        "2",
        "--job-name",
        job_name,
    ])
    .env("AIPERF_PYTHON", "this-python-does-not-exist")
    .output()
    .expect("spawn aiperf slurm generate")
}

fn script(config: &std::path::Path, job_name: &str) -> String {
    let output = generate(config, job_name);
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(0),
        "generation failed for job name {job_name:?}:\nstderr:\n{stderr}"
    );
    stdout
}

#[test]
fn job_name_with_a_space_is_quoted_into_one_directive_token() {
    let directory = tempfile::tempdir().expect("fixture directory");
    let config = directory.path().join("benchmark.yaml");
    std::fs::write(&config, VALID_CONFIG).expect("write config");

    let text = script(&config, "my bench");
    assert!(
        text.contains("#SBATCH --job-name=\"my bench\"\n"),
        "a space must not split the directive:\n{text}"
    );
    assert!(
        !text.contains("#SBATCH --job-name=my bench\n"),
        "the unquoted form is two option tokens:\n{text}"
    );
}

#[test]
fn job_name_with_a_comment_marker_is_not_truncated() {
    let directory = tempfile::tempdir().expect("fixture directory");
    let config = directory.path().join("benchmark.yaml");
    std::fs::write(&config, VALID_CONFIG).expect("write config");

    let text = script(&config, "run #1");
    assert!(
        text.contains("#SBATCH --job-name=\"run #1\"\n"),
        "an unquoted `#` would start a comment:\n{text}"
    );
}

#[test]
fn structural_preflight_accepts_phase_aliases_and_rejects_each_literal_invalidity() {
    let directory = tempfile::tempdir().expect("fixture directory");
    let config = directory.path().join("structural.yaml");
    for phases in [
        "phases: {requests: 1}",
        "phases: [{requests: 1}]",
        "phases: [{name: load, kind: profiling, requests: 1}]",
        "profiling: {requests: 1}",
        "warmup: {requests: 1}\n  profiling: {requests: 1}",
        // The profiling requirement follows the *resolved* role, not the list
        // placement: an explicit `kind` wins over the `warmup:` section, so
        // this document carries a profiling phase and launch accepts it.
        "warmup: [{name: p1, kind: profiling, requests: 1}]",
    ] {
        std::fs::write(
            &config,
            format!("benchmark:\n  model: mock-model\n  {phases}\n"),
        )
        .expect("write config");
        assert!(script(&config, "aiperf").starts_with("#!/bin/bash"));
    }

    for (benchmark, field) in [
        ("", "config file is empty"),
        ("benchmark: {}", "benchmark.phases"),
        ("benchmark: {phases: []}", "benchmark.phases"),
        ("benchmark: {phases: null}", "benchmark.phases"),
        ("benchmark: {profiling: []}", "benchmark.profiling"),
        ("benchmark: {warmup: {requests: 1}}", "benchmark.phases"),
        (
            "benchmark: {profiling: {concurrency: 0}}",
            "benchmark.profiling[0].concurrency",
        ),
        (
            "benchmark: {warmup: {concurrency: 0}, profiling: {requests: 1}}",
            "benchmark.warmup[0].concurrency",
        ),
        (
            "benchmark: {phases: [{concurrency: 0}]}",
            "benchmark.phases[0].concurrency",
        ),
        (
            "benchmark: {phases: {prefill_concurrency: 0}}",
            "benchmark.phases[0].prefill_concurrency",
        ),
        (
            "benchmark: {phases: {users: 0}}",
            "benchmark.phases[0].users",
        ),
        (
            "benchmark: {phases: {requests: 0}}",
            "benchmark.phases[0].requests",
        ),
        (
            "benchmark: {phases: {sessions: 0}}",
            "benchmark.phases[0].sessions",
        ),
        (
            "benchmark: {phases: {requests: 1}, dataset: {entries: 0}}",
            "benchmark.dataset[0].entries",
        ),
        (
            "benchmark: {phases: {requests: 1}, datasets: [{prompts: {block_size: 0}}]}",
            "benchmark.datasets[0].prompts.block_size",
        ),
        (
            "benchmark: {phases: {requests: 0}, dataset: {records: [{id: 18446744073709551616}]}}",
            "benchmark.phases[0].requests",
        ),
        (
            "benchmark: {phases: {requests: 1}, model: \"\"}",
            "benchmark.model",
        ),
        (
            "benchmark: {phases: {requests: 1}, models: \"\"}",
            "benchmark.models",
        ),
        (
            "benchmark: {phases: {requests: 1}, models: [valid, \"\"]}",
            "benchmark.models[1]",
        ),
        (
            "benchmark: {phases: {requests: 1}, models: {items: [{name: \"\"}]}}",
            "benchmark.models.items[0].name",
        ),
        // The profiling gate follows the resolved role: a phase that resolves
        // warmup (explicit `kind`, or a non-reserved name under `phases:`) is
        // not a profiling phase, and launch refuses the run.
        (
            "benchmark: {model: mock-model, phases: [{name: warm, kind: warmup, requests: 1}]}",
            "benchmark.phases",
        ),
        (
            "benchmark: {model: mock-model, phases: [{name: load, requests: 1}]}",
            "benchmark.phases",
        ),
        // `phases:` and its two aliases are mutually exclusive.
        (
            "benchmark: {model: mock-model, phases: {requests: 1}, profiling: {requests: 1}}",
            "benchmark.phases conflicts",
        ),
        // Exactly one of `model` and `models` authors the run's models.
        (
            "benchmark: {phases: {requests: 1}}",
            "benchmark.model / benchmark.models",
        ),
        (
            "benchmark: {model: mock-model, models: [mock-model], phases: {requests: 1}}",
            "benchmark.model / benchmark.models",
        ),
        (
            "benchmark: {model: mock-model, models: [], phases: {requests: 1}}",
            "models must contain at least one model entry",
        ),
        (
            "benchmark: {model: mock-model, models: {items: []}, phases: {requests: 1}}",
            "models.items must contain at least one model",
        ),
        // The plural dataset form is one named entry.
        (
            "benchmark: {model: mock-model, phases: {requests: 1}, datasets: [{name: a}, {name: b}]}",
            "benchmark.datasets must list exactly one dataset",
        ),
        (
            "benchmark: {model: mock-model, phases: {requests: 1}, datasets: [{name: \"\"}]}",
            "benchmark.datasets[0].name",
        ),
        // Empty inline records.
        (
            "benchmark: {model: mock-model, phases: {requests: 1}, dataset: {records: []}}",
            "benchmark.dataset[0].records",
        ),
        // A dataset-level block size folds into the field launch validates:
        // the file form's `options.block_size` and the synthetic form's
        // `prompts.block_size`, under either accepted spelling.
        (
            "benchmark: {model: mock-model, phases: {requests: 1}, dataset: {type: file, path: /dev/null, format: mooncake_trace, block_size: 0}}",
            "benchmark.dataset[0].block_size",
        ),
        (
            "benchmark: {model: mock-model, phases: {requests: 1}, dataset: {type: synthetic, block_size: 0, prompts: {isl: 8}}}",
            "benchmark.dataset[0].block_size",
        ),
        (
            "benchmark: {model: mock-model, phases: {requests: 1}, dataset: {type: synthetic, blockSize: 0, prompts: {isl: 8}}}",
            "benchmark.dataset[0].block_size",
        ),
        (
            "benchmark: {model: mock-model, phases: {requests: 1}, dataset: {type: synthetic, prompts: {isl: 8, blockSize: 0}}}",
            "benchmark.dataset[0].prompts.block_size",
        ),
        // The camelCase alias of a checked phase count is the same count.
        (
            "benchmark: {model: mock-model, phases: {requests: 1, prefillConcurrency: 0}}",
            "benchmark.phases[0].prefill_concurrency",
        ),
        // Counts compare through the launch decode's lax integer coercion, so
        // the spellings it coerces to zero are refused too.
        (
            "benchmark: {model: mock-model, phases: {requests: \"0\"}}",
            "benchmark.phases[0].requests",
        ),
        (
            "benchmark: {model: mock-model, phases: {concurrency: false}}",
            "benchmark.phases[0].concurrency",
        ),
        (
            "benchmark: {model: mock-model, phases: {sessions: 0.0}}",
            "benchmark.phases[0].sessions",
        ),
        // A document that parses but carries an integer outside the 64-bit JSON
        // value domain is refused by launch; it must not disable the checks.
        (
            "benchmark: {model: mock-model, phases: {requests: 1}, seed: 18446744073709551616}",
            "exceeds the 64-bit JSON value domain",
        ),
    ] {
        std::fs::write(&config, benchmark).expect("write config");
        let output = generate(&config, "aiperf");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "accepted {benchmark:?}");
        assert!(
            output.stdout.is_empty(),
            "emitted a script for {benchmark:?}"
        );
        assert!(stderr.contains(field), "{benchmark:?}: {stderr}");
        assert!(stderr.contains("structural.yaml"), "{stderr}");
    }
}

#[test]
fn structural_preflight_tracks_the_launch_materializers_refusals() {
    let directory = tempfile::tempdir().expect("fixture directory");
    let config = directory.path().join("parity.yaml");
    let valid = "\
schemaVersion: '2.0'
benchmark:
  model: mock-model
  endpoint: {url: 'http://127.0.0.1:8000/v1/chat/completions', type: chat}
  dataset:
    type: synthetic
    entries: 8
    prompts: {isl: 50, osl: 20, block_size: 1}
  profiling: {type: concurrency, requests: 4, concurrency: 2}
";
    let validate = |body: &str| {
        std::fs::write(&config, body).expect("write config");
        Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(["config", "validate"])
        .arg(&config)
        .output()
        .expect("spawn aiperf config validate")
    };
    let control = validate(valid);
    assert!(control.status.success(), "{control:?}");
    assert!(generate(&config, "aiperf").status.success());

    // Compare the launch-side config validator (`aiperf config validate`),
    // not a second copy of its messages. The control keeps unrelated fixture
    // errors from masking drift.
    // `generation_field` is the authored path generation must name, so an
    // unrelated generation failure cannot pass for the tracked refusal.
    for (from, to, launch_reason, generation_field) in [
        (
            "  profiling: {type: concurrency, requests: 4, concurrency: 2}\n",
            "",
            "requires benchmark phases",
            "benchmark.phases",
        ),
        (
            // An empty phase mapping lowers to a `concurrency` phase named
            // after its placement with no stop condition, which the launch
            // step's `validate_phase_stops` refuses. Generation must reach the
            // owner's same refusal for the same document, not a lookalike of
            // its own text, and must write no script.
            "  profiling: {type: concurrency, requests: 4, concurrency: 2}\n",
            "  phases: {}\n",
            "at least one of 'requests', 'duration', or 'sessions' must be specified",
            "benchmark.phases[0]: Phase 'profiling': ",
        ),
        (
            "model: mock-model",
            "model: ''",
            "name must not be empty",
            "benchmark.model",
        ),
        (
            "concurrency: 2",
            "concurrency: 0",
            "phase count must be >= 1",
            "benchmark.profiling[0].concurrency",
        ),
        (
            "requests: 4",
            "requests: 0",
            "phase count must be >= 1",
            "benchmark.profiling[0].requests",
        ),
        (
            "requests: 4",
            "requests: 4, users: 0",
            "phase count must be >= 1",
            "benchmark.profiling[0].users",
        ),
        (
            "requests: 4",
            "requests: 4, sessions: 0",
            "phase count must be >= 1",
            "benchmark.profiling[0].sessions",
        ),
        (
            "concurrency: 2",
            "concurrency: 2, prefill_concurrency: 0",
            "phase count must be >= 1",
            "benchmark.profiling[0].prefill_concurrency",
        ),
        (
            // Every canonical key also decodes its camelCase alias.
            "concurrency: 2",
            "concurrency: 2, prefillConcurrency: 0",
            "phase count must be >= 1",
            "benchmark.profiling[0].prefill_concurrency",
        ),
        (
            "entries: 8",
            "entries: 0",
            "dataset.entries must be at least 1",
            "benchmark.dataset[0].entries",
        ),
        (
            "block_size: 1",
            "block_size: 0",
            "dataset.prompts.block_size must be at least 1",
            "benchmark.dataset[0].prompts.block_size",
        ),
        (
            "block_size: 1",
            "blockSize: 0",
            "dataset.prompts.block_size must be at least 1",
            "benchmark.dataset[0].prompts.block_size",
        ),
        (
            // The dataset-level field folds into `prompts.block_size`.
            "    prompts: {isl: 50, osl: 20, block_size: 1}\n",
            "    block_size: 0\n    prompts: {isl: 50, osl: 20}\n",
            "dataset.prompts.block_size must be at least 1",
            "benchmark.dataset[0].block_size",
        ),
        (
            "    prompts: {isl: 50, osl: 20, block_size: 1}\n",
            "    blockSize: 0\n    prompts: {isl: 50, osl: 20}\n",
            "dataset.prompts.block_size must be at least 1",
            "benchmark.dataset[0].block_size",
        ),
    ] {
        assert!(valid.contains(from), "mutation anchor {from:?}");
        let body = valid.replace(from, to);
        let launch = validate(&body);
        let stderr = String::from_utf8_lossy(&launch.stderr);
        assert!(!launch.status.success(), "launch accepted {body:?}");
        assert!(stderr.contains(launch_reason), "{body:?}: {stderr}");
        let generation = generate(&config, "aiperf");
        let stderr = String::from_utf8_lossy(&generation.stderr);
        assert!(!generation.status.success(), "generation accepted {body:?}");
        assert!(generation.stdout.is_empty(), "{generation:?}");
        assert!(
            stderr.contains(generation_field),
            "{body:?}: generation must name {generation_field}: {stderr}"
        );
    }

    // The profiling requirement is decided on the resolved phase ROLE, not the
    // list placement. An explicit `kind: profiling` under `warmup:` resolves a
    // profiling phase, which launch accepts, so generation must accept it too.
    let warmup_kind_profiling = valid.replace(
        "  profiling: {type: concurrency, requests: 4, concurrency: 2}\n",
        "  warmup: [{name: p1, kind: profiling, type: concurrency, requests: 4, concurrency: 2}]\n",
    );
    let launch = validate(&warmup_kind_profiling);
    let stderr = String::from_utf8_lossy(&launch.stderr);
    assert!(
        launch.status.success(),
        "launch refused a profiling-kind warmup phase: {stderr}"
    );
    let generation = generate(&config, "aiperf");
    let stderr = String::from_utf8_lossy(&generation.stderr);
    assert!(
        generation.status.success(),
        "generation false-refused a profiling-kind warmup phase: {stderr}"
    );

    // The other direction: a body that resolves no profiling role is refused
    // by both steps, including a warmup-only document and a `phases:` item
    // whose explicit kind (or unreserved name) is not profiling.
    for body in [
        valid.replace(
            "  profiling: {type: concurrency, requests: 4, concurrency: 2}\n",
            "  warmup: {type: concurrency, requests: 4, concurrency: 2}\n",
        ),
        valid.replace(
            "  profiling: {type: concurrency, requests: 4, concurrency: 2}\n",
            "  phases: [{name: warm, kind: warmup, type: concurrency, requests: 4}]\n",
        ),
        valid.replace(
            "  profiling: {type: concurrency, requests: 4, concurrency: 2}\n",
            "  phases: [{name: load, type: concurrency, requests: 4}]\n",
        ),
    ] {
        let launch = validate(&body);
        let stderr = String::from_utf8_lossy(&launch.stderr);
        assert!(!launch.status.success(), "launch accepted {body:?}");
        assert!(
            stderr.contains("profiling") || stderr.contains("phase"),
            "{body:?}: {stderr}"
        );
        let generation = generate(&config, "aiperf");
        let stderr = String::from_utf8_lossy(&generation.stderr);
        assert!(!generation.status.success(), "generation accepted {body:?}");
        assert!(generation.stdout.is_empty(), "{generation:?}");
        assert!(
            stderr.contains("at least one profiling phase is required"),
            "{body:?}: {stderr}"
        );
    }

    // `phases:` combined with an alias, and neither model source authored: both
    // are decided by the document alone and refused by both steps.
    let both_phase_placements = "\
schemaVersion: '2.0'
benchmark:
  model: mock-model
  endpoint: {url: 'http://127.0.0.1:8000/v1/chat/completions', type: chat}
  dataset:
    type: synthetic
    entries: 8
    prompts: {isl: 50, osl: 20, block_size: 1}
  phases: [{name: profiling, type: concurrency, requests: 4}]
  profiling: {type: concurrency, requests: 4}
";
    for (body, generation_field) in [
        (
            both_phase_placements.to_owned(),
            "benchmark.phases conflicts",
        ),
        (
            valid.replace("  model: mock-model\n", ""),
            "benchmark.model / benchmark.models",
        ),
    ] {
        let launch = validate(&body);
        let stderr = String::from_utf8_lossy(&launch.stderr);
        assert!(!launch.status.success(), "launch accepted {body:?}");
        assert!(!stderr.is_empty(), "{body:?}");
        let generation = generate(&config, "aiperf");
        let stderr = String::from_utf8_lossy(&generation.stderr);
        assert!(!generation.status.success(), "generation accepted {body:?}");
        assert!(generation.stdout.is_empty(), "{generation:?}");
        assert!(
            stderr.contains(generation_field),
            "{body:?}: generation must name {generation_field}: {stderr}"
        );
    }
}

#[test]
fn plain_job_name_is_emitted_unchanged() {
    let directory = tempfile::tempdir().expect("fixture directory");
    let config = directory.path().join("benchmark.yaml");
    std::fs::write(&config, VALID_CONFIG).expect("write config");

    let text = script(&config, "aiperf");
    assert!(
        text.contains("#SBATCH --job-name=aiperf\n"),
        "the common script must not gain quoting:\n{text}"
    );
}

/// A job name carrying a line break cannot be written as one `#SBATCH` line,
/// so it is refused. The refusal is decided from argv alone, so the documented
/// exit-code policy (`docs/rust/reference/cli-exit-codes.md`) maps an invalid option
/// value to the usage-error `2`, not the runtime-failure `1`.
#[test]
fn a_job_name_with_a_line_break_is_a_usage_error() {
    let directory = tempfile::tempdir().expect("fixture directory");
    let config = directory.path().join("benchmark.yaml");
    std::fs::write(&config, "benchmark: {}\n").expect("write config");

    let output = generate(&config, "a\nb");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(2),
        "a line break in --job-name is an invalid option value:\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("line break") && stderr.contains("--job-name"),
        "the refusal must name the flag and reason:\nstderr:\n{stderr}"
    );
    assert!(
        output.stdout.is_empty(),
        "a refused generation must not emit a script:\nstdout:\n{}",
        String::from_utf8_lossy(&output.stdout)
    );
}

/// Blank partition values select the cluster default by omitting the
/// directive, and say so on stderr; padded names and every token of a padded
/// partition list are emitted trimmed. Empty account and job names retain their
/// accepted spelling.
#[test]
fn blank_partition_uses_default_and_named_partition_is_trimmed() {
    let directory = tempfile::tempdir().expect("fixture directory");
    let config = directory.path().join("benchmark.yaml");
    std::fs::write(
        &config,
        "benchmark: {model: mock-model, profiling: {requests: 1}}\n",
    )
    .expect("write config");
    let config_arg = config.to_string_lossy().into_owned();

    let generate = |extra: &[&str]| {
        Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args([
            "slurm",
            "generate",
            "--config",
            config_arg.as_str(),
            "--worker-groups",
            "2",
        ])
        .args(extra)
        .env("AIPERF_PYTHON", "this-python-does-not-exist")
        .output()
        .expect("spawn aiperf slurm generate")
    };

    let default = generate(&[]);
    assert!(default.status.success());
    // An omitted `--partition` says nothing about partitions. Other
    // generation-time notes (for example the `PATH` binary note) may appear.
    assert!(
        !String::from_utf8_lossy(&default.stderr).contains("--partition"),
        "an omitted --partition is silent: {:?}",
        default.stderr
    );
    for partition in ["", " ", "\t "] {
        let output = generate(&["--partition", partition]);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(0), "{partition:?}: {stderr}");
        assert_eq!(output.stdout, default.stdout, "{partition:?}");
        assert!(!stdout.contains("#SBATCH --partition="), "{stdout}");
        // An explicitly supplied blank value changes the placement to the
        // cluster default, so it is reported instead of being swallowed.
        assert!(
            stderr.contains("aiperf slurm generate:")
                && stderr.contains("--partition")
                && stderr.contains("cluster default"),
            "{partition:?}: {stderr}"
        );
    }
    for partition in ["batch ", " batch", "\tbatch\t"] {
        let output = generate(&["--partition", partition]);
        assert!(output.status.success(), "{output:?}");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(stdout.contains("#SBATCH --partition=batch\n"), "{stdout}");
        assert!(
            !String::from_utf8_lossy(&output.stderr).contains("cluster default"),
            "{partition:?}: a named partition is not a blank-value warning: {:?}",
            output.stderr
        );
    }
    // Slurm tokenizes a partition list on commas alone, so inner padding would
    // submit a token that names no partition.
    for partition in ["batch, gpu", " batch ,gpu "] {
        let output = generate(&["--partition", partition]);
        assert!(output.status.success(), "{output:?}");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            stdout.contains("#SBATCH --partition=batch,gpu\n"),
            "{partition:?}: {stdout}"
        );
    }

    for partition in ["\n", "\r", "\r\n", "batch\n"] {
        let output = generate(&["--partition", partition]);
        assert_eq!(output.status.code(), Some(2), "{output:?}");
        assert!(output.stdout.is_empty(), "{output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("--partition cannot contain a line break or NUL"),
            "{partition:?}: {stderr}"
        );
    }

    // Control: a named partition still emits, and the empty values `sbatch`
    // accepts are not refused.
    let output = generate(&["--partition", "batch", "--account", "", "--job-name", ""]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(0),
        "a named partition must still generate:\nstderr:\n{stderr}"
    );
    assert!(stdout.contains("#SBATCH --partition=batch\n"), "{stdout}");
    assert!(stdout.contains("#SBATCH --account=\n"), "{stdout}");
    assert!(stdout.contains("#SBATCH --job-name=\n"), "{stdout}");
}

/// A regular file that is not a Config v2 source cannot launch, so generation
/// must refuse it before `sbatch` spends the allocation.
///
/// The launch step's first operation on these bytes is
/// `guard_config_v2_yaml_source` (`aiperf_workloads::resolve::config::yaml_guard`), so
/// nothing this refuses could have launched. Refusing at generation (exit 1)
/// keeps the failure from surfacing only after the allocation is granted.
#[test]
fn an_unparseable_config_is_refused_at_generation_not_at_submission() {
    let directory = tempfile::tempdir().expect("fixture directory");
    let config = directory.path().join("benchmark.yaml");
    for source in [
        "this is not: [valid yaml\n",
        "",
        "# filled in later\n",
        "null\n",
        "~\n",
        "---\n",
        "\u{feff}",
    ] {
        std::fs::write(&config, source).expect("write config");
        let output = generate(&config, "aiperf");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            output.status.code(),
            Some(1),
            "config {source:?} must be refused before submission:\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        assert!(
            !stdout.contains("exec ") && !stdout.contains("#SBATCH"),
            "no script may be emitted for config {source:?}:\n{stdout}"
        );
        assert!(
            stderr.contains("Config-v2 YAML") || stderr.contains("config file is empty"),
            "the refusal must name the config diagnostic:\n{stderr}"
        );
    }
}

#[test]
fn a_config_read_refusal_names_the_path_once_and_emits_no_script() {
    let directory = tempfile::tempdir().expect("fixture directory");
    let config = directory.path().join("invalid-utf8.yaml");
    std::fs::write(&config, [0xff]).expect("write invalid UTF-8");
    let output = generate(&config, "aiperf");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(output.stdout.is_empty(), "no script for a read refusal");
    assert!(stderr.contains("decode Config-v2 file"), "{stderr}");
    let absolute = std::fs::canonicalize(&config).expect("absolute config");
    assert_eq!(
        stderr.matches(absolute.to_str().unwrap()).count(),
        1,
        "{stderr}"
    );
}

/// The guard must not become a config *validator*: a config whose environment
/// references resolve only on the compute node still generates.
#[test]
fn a_config_with_compute_node_environment_references_still_generates() {
    let directory = tempfile::tempdir().expect("fixture directory");
    let config = directory.path().join("benchmark.yaml");
    std::fs::write(
        &config,
        "schemaVersion: '2.0'\nbenchmark:\n  model: mock-model\n  endpoint: {type: chat, url: http://localhost:8000, api_key: '${COMPUTE_NODE_ONLY_KEY}'}\n  tokenizer: {name: builtin}\n  dataset: {type: synthetic, prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n",
    )
    .expect("write config");

    let text = script(&config, "aiperf");
    assert!(
        text.contains("#SBATCH --job-name=aiperf\n"),
        "a template config must still generate:\n{text}"
    );
    // Establish that the control is a valid Config-v2 document once the
    // compute-node-only reference is supplied, not merely scan-valid YAML.
    let validated = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["config", "validate", config.to_str().unwrap()])
    .env("COMPUTE_NODE_ONLY_KEY", "test-compute-key")
    .output()
    .expect("validate the compute-node control");
    assert!(
        validated.status.success(),
        "the positive control must validate with its compute-node environment: {}",
        String::from_utf8_lossy(&validated.stderr)
    );
}
