// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A sweep or multi-run re-run into the artifact directory a previous
//! invocation used must not fail after doing the work.
//!
//! The per-cell, sweep-level and collated aggregates are published write-once,
//! so a re-run into the same directory must not fail with
//! `File exists (os error 17)` after every trial has already run. The prior
//! generation is rotated into `.aiperf-history/run-NNNN`, the same rotation the per-run
//! artifacts already use, so the earlier results are kept rather than
//! overwritten.
//!
//! Every case here is a second invocation of the same document in the same
//! directory, which is the natural thing to do after changing one parameter.
//!
//! A QMC (`sobol`) sweep re-run collides on the same write-once directories and
//! is rotated by the same call, but it cannot be exercised here: materializing a
//! QMC design needs a QMC planner helper, which the plain e2e harness does not
//! provision. The
//! exact pre-trial preparation method used by `run_static_matrix` is exercised
//! with an injected QMC draw by `static_preparation_rotates_qmc_design_and_repeated_siblings_before_publication`
//! in `profile.rs`. Full external-planner QMC execution remains a separate gate.
//! The real mock-backed repeated sweep below covers per-trial history interleave;
//! the other cases use dry-run to isolate aggregate publication.

use crate::common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::exec_binary;

/// A Config-v2 document with a `builtin` tokenizer, so neither the first nor the
/// second invocation reaches the Hub.
fn write_config(dir: &Path, name: &str, tail: &str) -> PathBuf {
    let document = format!(
        "schemaVersion: \"2.0\"\n\
         {tail}\
         benchmark:\n\
         \x20 model: gpt-4\n\
         \x20 endpoint:\n\
         \x20   url: http://localhost:8000\n\
         \x20   type: chat\n\
         \x20 dataset:\n\
         \x20   type: synthetic\n\
         \x20   prompts:\n\
         \x20     isl: 8\n\
         \x20     osl: 4\n\
         \x20 tokenizer:\n\
         \x20   name: builtin\n\
         \x20 profiling:\n\
         \x20   type: concurrency\n\
         \x20   requests: 1\n\
         \x20   concurrency: 1\n"
    );
    let path = dir.join(name);
    std::fs::write(&path, document).expect("write Config-v2 fixture");
    path
}

/// One `aiperf profile --dry-run` into `artifact_dir`. Dry-run resolves and
/// plans the whole matrix and publishes its aggregates without contacting a
/// server, which is what makes the second invocation's collision observable
/// without a benchmark.
fn profile(config: &Path, artifact_dir: &Path) -> std::process::Output {
    Command::new(exec_binary())
        .arg("profile")
        .arg("--config")
        .arg(config)
        .arg("--dry-run")
        .arg("--artifact-dir")
        .arg(artifact_dir)
        .env("HF_HUB_OFFLINE", "1")
        .env_remove("AIPERF_LOG")
        .output()
        .expect("spawn aiperf profile")
}

fn assert_succeeded(output: &std::process::Output, label: &str) {
    assert_eq!(
        output.status.code(),
        Some(0),
        "{label} must succeed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}

/// Whether `name` is a history generation (`run-NNNN`).
///
/// The history root also retains one hidden `.aiperf-staging-*` directory per
/// successful Unix reservation. Residue is not a generation: discovery accepts
/// only `run-<digits>`, so a hidden entry can never occupy a generation index.
fn is_generation_name(name: &str) -> bool {
    name.strip_prefix("run-")
        .is_some_and(|index| !index.is_empty() && index.bytes().all(|byte| byte.is_ascii_digit()))
}

/// History generations present in `artifact_dir`, oldest first.
fn history_generations(artifact_dir: &Path) -> Vec<PathBuf> {
    let history = artifact_dir.join(".aiperf-history");
    let Ok(entries) = std::fs::read_dir(&history) else {
        return Vec::new();
    };
    let mut generations: Vec<PathBuf> = entries
        .map(|entry| entry.expect("read history entry"))
        .filter(|entry| {
            entry.file_name().to_str().is_some_and(is_generation_name)
                && entry.file_type().is_ok_and(|kind| kind.is_dir())
        })
        .map(|entry| entry.path())
        .collect();
    generations.sort();
    generations
}

/// Assert that `.aiperf-history` holds exactly `expected` `run-NNNN`
/// generations and no other visible entry.
///
/// A successful Unix reservation retains one hidden `.aiperf-staging-*`
/// directory inside the history root. It is residual private staging, never a
/// generation, and nothing may read it as `generations[0]`.
fn assert_only_run_generations(artifact_dir: &Path, expected: usize) {
    let history = artifact_dir.join(".aiperf-history");
    let mut generations: Vec<String> = Vec::new();
    let mut hidden: Vec<String> = Vec::new();
    for entry in std::fs::read_dir(&history).expect("read history root") {
        let entry = entry.expect("read history entry");
        let name = entry
            .file_name()
            .to_str()
            .map(str::to_owned)
            .expect("history entry name is UTF-8");
        if name.starts_with('.') {
            hidden.push(name);
        } else {
            assert!(
                is_generation_name(&name),
                "{name:?} under .aiperf-history is not a run-NNNN generation"
            );
            generations.push(name);
        }
    }
    assert_eq!(
        generations.len(),
        expected,
        ".aiperf-history must hold exactly {expected} run generation(s): {generations:?}"
    );
    assert!(
        hidden
            .iter()
            .all(|name| name.starts_with(".aiperf-staging-")),
        "hidden history entries must be staging residue: {hidden:?}"
    );
    assert_eq!(
        history_generations(artifact_dir).len(),
        expected,
        "generation discovery must agree with the history root's visible entries"
    );
}

/// A retained staging directory beside a generation is not a generation.
///
/// A successful Unix reservation publishes `run-NNNN` and leaves one hidden
/// `.aiperf-staging-*` directory in the same root. Because `.` sorts before `r`,
/// classifying every directory made the residue `generations[0]` and sent
/// downstream reads into the empty staging directory.
#[test]
fn history_discovery_ignores_staging_residue_beside_a_generation() {
    let dir = tempfile::tempdir().expect("create fixture directory");
    let history = dir.path().join(".aiperf-history");
    std::fs::create_dir_all(history.join("run-0001")).unwrap();
    std::fs::create_dir(history.join(".aiperf-staging-4242-7")).unwrap();

    assert_eq!(
        history_generations(dir.path()),
        vec![history.join("run-0001")],
        "hidden staging residue must never classify as a generation"
    );
    assert_only_run_generations(dir.path(), 1);
}

fn confidence_aggregates(root: &Path) -> Vec<PathBuf> {
    fn walk(dir: &Path, files: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).into_iter().flatten() {
            let path = entry.expect("read aggregate candidate").path();
            if path.is_dir() {
                walk(&path, files);
            } else if path.file_name().and_then(|name| name.to_str())
                == Some("profile_export_aiperf_aggregate.json")
            {
                files.push(path);
            }
        }
    }
    let mut files = Vec::new();
    walk(root, &mut files);
    files.sort();
    files
}

fn mixed_outcome_config(dir: &Path, name: &str, live_url: &str, live_urls: usize) -> PathBuf {
    let mut urls = (0..live_urls)
        .map(|index| format!("{live_url}?variation={index}"))
        .collect::<Vec<_>>();
    urls.push("http://127.0.0.1:9/v1/chat/completions".to_owned());
    let tail = format!(
        "sweep:\n  type: grid\n  parameters:\n    endpoint.url: [{}]\n",
        urls.iter()
            .map(|url| format!("\"{url}\""))
            .collect::<Vec<_>>()
            .join(", ")
    );
    write_config(dir, name, &tail)
}

fn run_mixed_outcome(config: &Path, artifact_dir: &Path) -> std::process::Output {
    Command::new(exec_binary())
        .arg("profile")
        .arg("--config")
        .arg(config)
        .arg("--request-timeout-seconds")
        .arg("0.2")
        .arg("--wait-for-model-timeout")
        .arg("0")
        .arg("--ui")
        .arg("none")
        .arg("--artifact-dir")
        .arg(artifact_dir)
        .env("HF_HUB_OFFLINE", "1")
        .env_remove("AIPERF_LOG")
        .output()
        .expect("spawn mixed-outcome static sweep")
}

/// Run `config` twice into one directory and return the directory guard, the two
/// outputs, and the artifact directory.
///
/// The guard is returned rather than dropped: dropping it deletes the tree, and
/// every assertion the caller makes reads that tree. A `TempDir` that dies here
/// makes the artifact assertions fail on a run that actually succeeded.
fn run_twice(
    name: &str,
    tail: &str,
) -> (
    tempfile::TempDir,
    std::process::Output,
    std::process::Output,
    PathBuf,
) {
    let dir = tempfile::tempdir().expect("create fixture directory");
    let config = write_config(dir.path(), name, tail);
    let artifact_dir = dir.path().join("artifacts");

    let first = profile(&config, &artifact_dir);
    assert_succeeded(&first, "the first invocation");
    assert!(
        history_generations(&artifact_dir).is_empty(),
        "a first invocation into an empty directory has nothing to rotate: {:?}",
        history_generations(&artifact_dir),
    );

    let second = profile(&config, &artifact_dir);
    (dir, first, second, artifact_dir)
}

#[test]
fn grid_sweep_rerun_rotates_the_prior_aggregate_instead_of_failing() {
    let (_dir, _first, second, artifact_dir) = run_twice(
        "sweep-grid.yaml",
        "sweep:\n  type: grid\n  parameters:\n    profiling.concurrency: [1, 2]\n",
    );
    assert_succeeded(&second, "a grid sweep re-run");

    let generations = history_generations(&artifact_dir);
    assert_eq!(
        generations.len(),
        1,
        "the re-run must rotate exactly one prior generation: {generations:?}",
    );
    assert_only_run_generations(&artifact_dir, 1);
    let rotated = &generations[0];
    for cell in ["concurrency_1", "concurrency_2"] {
        assert!(
            rotated
                .join(cell)
                .join("aggregate/profile_export_aiperf_aggregate.json")
                .is_file(),
            "the prior per-cell aggregate for {cell} must be archived, not dropped: {rotated:?}",
        );
    }
    assert!(
        rotated
            .join("sweep_aggregate/profile_export_aiperf_sweep.json")
            .is_file(),
        "the prior sweep aggregate must be archived, not dropped: {rotated:?}",
    );
    // The re-run's own aggregate is the one now in place.
    assert!(
        artifact_dir
            .join("sweep_aggregate/profile_export_aiperf_sweep.json")
            .is_file(),
        "the re-run must publish its own sweep aggregate",
    );
}

#[test]
fn multi_run_rerun_rotates_the_prior_collated_aggregate() {
    let (_dir, _first, second, artifact_dir) = run_twice(
        "multi-run.yaml",
        "multiRun:\n  numRuns: 2\n  confidenceLevel: 0.95\n",
    );
    assert_succeeded(&second, "a multi-run re-run");

    let generations = history_generations(&artifact_dir);
    assert_eq!(
        generations.len(),
        1,
        "the re-run must rotate exactly one prior generation: {generations:?}",
    );
    assert_only_run_generations(&artifact_dir, 1);
    assert!(
        generations[0]
            .join("aggregate/profile_export_aiperf_aggregate.json")
            .is_file(),
        "the prior collated aggregate must be archived: {:?}",
        generations[0],
    );
    assert!(
        artifact_dir
            .join("aggregate/profile_export_aiperf_aggregate.json")
            .is_file(),
        "the re-run must publish its own collated aggregate",
    );
}

/// Execute real trials so root-level aggregate history and per-trial report
/// history are both present. A root generation count of one remains valid:
/// trial histories live under their trial/cell directories, not at the root.
#[test]
fn repeated_grid_rerun_preserves_root_aggregates_and_per_trial_reports() {
    let server = common::MockServer::start();
    let dir = tempfile::tempdir().expect("create fixture directory");
    let config = write_config(
        dir.path(),
        "repeated-grid.yaml",
        "multiRun:\n  numRuns: 2\nsweep:\n  type: grid\n  parameters:\n    profiling.concurrency: [1, 2]\n",
    );
    let artifact_dir = dir.path().join("artifacts");
    let invoke = || {
        Command::new(exec_binary())
            .arg("profile")
            .arg("--config")
            .arg(&config)
            .arg("--url")
            .arg(&server.url)
            .args(["--ui", "none"])
            .arg("--artifact-dir")
            .arg(&artifact_dir)
            .env("HF_HUB_OFFLINE", "1")
            .env_remove("AIPERF_LOG")
            .output()
            .expect("spawn real mock-backed profile")
    };
    assert_succeeded(&invoke(), "the first real repeated sweep");
    assert!(history_generations(&artifact_dir).is_empty());
    let mut prior = Vec::new();
    for cell in ["concurrency_1", "concurrency_2", "sweep_aggregate"] {
        // Each established format carries its successful-run count in its own
        // envelope: the per-cell confidence aggregate nests it under
        // `metadata` (`render_confidence_json`), while the sweep aggregate
        // publishes it at the top level (`sweep_json_value`). Read the field
        // each format actually writes rather than assuming one shape.
        let (filename, successful_runs) = if cell == "sweep_aggregate" {
            (
                "profile_export_aiperf_sweep.json",
                vec!["num_successful_runs"],
            )
        } else {
            (
                "profile_export_aiperf_aggregate.json",
                vec!["metadata", "num_successful_runs"],
            )
        };
        let relative = PathBuf::from("aggregate").join(cell).join(filename);
        prior.push((
            relative.clone(),
            std::fs::read(artifact_dir.join(relative)).unwrap(),
            successful_runs,
        ));
    }
    assert_succeeded(&invoke(), "the real repeated sweep rerun");
    let generations = history_generations(&artifact_dir);
    assert_eq!(generations.len(), 1, "{generations:?}");
    assert_only_run_generations(&artifact_dir, 1);
    for (relative, bytes, successful_runs) in prior {
        assert_eq!(
            std::fs::read(generations[0].join(&relative)).unwrap(),
            bytes
        );
        let current: serde_json::Value =
            serde_json::from_slice(&std::fs::read(artifact_dir.join(&relative)).unwrap()).unwrap();
        let mut count = &current;
        for key in &successful_runs {
            count = count
                .get(*key)
                .unwrap_or_else(|| panic!("{} has no `{key}`: {current}", relative.display()));
        }
        assert!(
            count.as_u64().unwrap() >= 2,
            "{}: {current}",
            relative.display()
        );
    }
    for trial in ["trial_0001", "trial_0002"] {
        for cell in ["concurrency_1", "concurrency_2"] {
            let trial_root = artifact_dir.join("profile_runs").join(trial).join(cell);
            let report = "profile_export_aiperf.json";
            assert!(trial_root.join(report).is_file());
            let archived = trial_root.join(".aiperf-history/run-0001").join(report);
            let previous: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&archived).expect("archived trial report"))
                    .unwrap();
            assert!(previous.is_object(), "{}", archived.display());
        }
    }
}

#[test]
fn static_sweep_one_success_with_failure_skips_every_aggregate() {
    let server = common::MockServer::start();
    let dir = tempfile::tempdir().unwrap();
    let config = mixed_outcome_config(dir.path(), "one-success.yaml", &server.url, 1);
    let artifacts = dir.path().join("artifacts");
    let output = run_mixed_outcome(&config, &artifacts);
    assert_eq!(
        output.status.code(),
        Some(1),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(confidence_aggregates(&artifacts).is_empty());
    assert!(
        String::from_utf8_lossy(&output.stdout).contains(
            "Only 1 variation succeeded - cannot compute sweep aggregate statistics. At least 2 successful variations are required."
        ),
        "the skipped aggregation reason must match the oracle: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(
        !artifacts
            .join("sweep_aggregate/profile_export_aiperf_sweep.json")
            .exists()
    );
}

#[test]
fn static_sweep_two_successes_with_failure_aggregate_and_exit_zero() {
    let server = common::MockServer::start();
    let dir = tempfile::tempdir().unwrap();
    let config = mixed_outcome_config(dir.path(), "two-successes.yaml", &server.url, 2);
    let artifacts = dir.path().join("artifacts");
    let output = run_mixed_outcome(&config, &artifacts);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(confidence_aggregates(&artifacts).len(), 2);
    let sweep: serde_json::Value = serde_json::from_slice(
        &std::fs::read(artifacts.join("sweep_aggregate/profile_export_aiperf_sweep.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(sweep["num_successful_runs"], 2);
    assert_eq!(sweep["failed_runs"].as_array().unwrap().len(), 1);
}

/// Exercise the TTY-only sweep-table pin after aggregate rotation, not merely
/// the piped-stdout multi-run path. An uncanonicalized table pin would abort
/// this invocation before any trial, after moving the prior aggregates.
#[cfg(unix)]
#[test]
fn interactive_sweep_rerun_through_a_symlinked_root_keeps_the_table_live() {
    let dir = tempfile::tempdir().expect("create fixture directory");
    let config = write_config(
        dir.path(),
        "interactive-grid.yaml",
        "sweep:\n  type: grid\n  parameters:\n    profiling.concurrency: [1, 2]\n",
    );
    let real = dir.path().join("real-artifacts");
    std::fs::create_dir_all(&real).expect("create real artifact directory");
    let alias = dir.path().join("alias-artifacts");
    std::os::unix::fs::symlink(&real, &alias).expect("create artifact root alias");
    assert_succeeded(&profile(&config, &alias), "seed the prior sweep generation");

    let (code, output) = crate::pty::PtyRun::spawn_with_env(
        &format!(
            "profile --config {} --dry-run --ui simple --artifact-dir {}",
            config.display(),
            alias.display(),
        ),
        &[("HF_HUB_OFFLINE", "1"), ("AIPERF_LOG", "info")],
    )
    .finish();
    assert_eq!(code, Some(0), "interactive rerun failed: {output}");
    let log = std::fs::read_to_string(real.join("logs/aiperf.log")).expect("read sweep log");
    assert!(log.contains("aiperf::sweep::table:"), "{log}");
    assert_eq!(history_generations(&real).len(), 1);
    assert_only_run_generations(&real, 1);
    assert!(
        real.join("sweep_aggregate/profile_export_aiperf_sweep.json")
            .is_file(),
        "the interactive rerun must publish its new aggregate: {output}",
    );
}

/// An operator-authored alias at the artifact root is legitimate — the per-run
/// archival already resolves it before pinning. The aggregate rotation must
/// resolve it the same way, or a symlinked root fails the no-follow open, skips
/// rotation, and then collides with the previous publication.
#[cfg(unix)]
#[test]
fn multi_run_rerun_through_a_symlinked_artifact_root_rotates_too() {
    let dir = tempfile::tempdir().expect("create fixture directory");
    let config = write_config(
        dir.path(),
        "multi-run-alias.yaml",
        "multiRun:\n  numRuns: 2\n  confidenceLevel: 0.95\n",
    );
    let real = dir.path().join("real-artifacts");
    std::fs::create_dir_all(&real).expect("create real artifact directory");
    let alias = dir.path().join("alias-artifacts");
    std::os::unix::fs::symlink(&real, &alias).expect("create artifact root alias");

    let first = profile(&config, &alias);
    assert_succeeded(
        &first,
        "the first invocation through an artifact root alias",
    );
    let second = profile(&config, &alias);
    assert_succeeded(&second, "a multi-run re-run through an artifact root alias");

    let generations = history_generations(&real);
    assert_eq!(
        generations.len(),
        1,
        "the re-run through an alias must rotate exactly one prior generation: {generations:?}",
    );
    assert_only_run_generations(&real, 1);
    assert!(
        generations[0]
            .join("aggregate/profile_export_aiperf_aggregate.json")
            .is_file(),
        "the prior collated aggregate must be archived: {:?}",
        generations[0],
    );
    assert!(
        real.join("aggregate/profile_export_aiperf_aggregate.json")
            .is_file(),
        "the re-run must publish its own collated aggregate through the alias",
    );
}
