// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use std::process::Command;
use std::{fs, path::Path};

fn compare_fixture(root: &Path, name: &str) -> std::path::PathBuf {
    let dir = root.join(name);
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("topology.json"),
        serde_json::json!({
            "schema": "aiperf.replay-topology/1",
            "hardware": "h100",
            "endpoint": {"authority": "http://127.0.0.1:8000"},
            "client": {"hostname": "host", "os": "linux", "arch": "x86_64"},
            "docker": {"daemon": "local", "platform": "linux/amd64"},
            "host": {"cpus": 64},
            "images": {"recorded": ["fixture"], "executed": ["fixture"]},
            "concurrency": 1,
            "cache_isolation": "fresh",
            "co_location": {"status": "attested"}
        })
        .to_string(),
    )
    .unwrap();
    fs::write(
        dir.join("profile_export_aiperf.json"),
        r#"{"time_to_first_token":{"avg":100.0}}"#,
    )
    .unwrap();
    dir
}

fn compare_command(a: &Path, b: &Path) -> Command {
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command.args(["eval", "replay-compare"]).arg(a).arg(b);
    command
}

#[test]
fn replay_compare_cli_help_lists_exactly_the_accepted_facts() {
    let root = tempfile::tempdir().unwrap();
    let a = compare_fixture(root.path(), "baseline");
    let b = compare_fixture(root.path(), "candidate");
    let output = compare_command(&a, &b).arg("--help").output().unwrap();
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert!(output.stderr.is_empty(), "{output:?}");
    let help = String::from_utf8(output.stdout).unwrap();
    let help = help.split_whitespace().collect::<Vec<_>>().join(" ");
    let advertised: Vec<_> = help
        .split_once("repeatable:")
        .unwrap()
        .1
        .split_once(" --family")
        .unwrap()
        .0
        .trim()
        .trim_end_matches('.')
        .split(',')
        .map(str::trim)
        .collect();
    assert_eq!(
        advertised,
        [
            "hardware",
            "endpoint",
            "docker",
            "docker_platform",
            "host",
            "images",
            "concurrency",
            "cache",
            "client",
        ]
    );
    assert!(
        help.contains("create-new: an existing path is refused, never replaced"),
        "{help}"
    );
    let mut command = compare_command(&a, &b);
    for fact in &advertised {
        command.args(["--controlled-difference", *fact]);
    }
    let output = command.output().unwrap();
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert!(output.stderr.is_empty(), "{output:?}");
    let output = compare_command(&a, &b)
        .args(["--controlled-difference", "not_a_fact"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2), "{output:?}");
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains(&format!("facts: {}", advertised.join(", "))),
        "{stderr}"
    );
}

#[test]
fn replay_compare_cli_decode_errors_name_the_correct_arm_and_cause() {
    for artifact in ["topology.json", "profile_export_aiperf.json"] {
        for corrupt_candidate in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let a = compare_fixture(root.path(), "baseline");
            let b = compare_fixture(root.path(), "candidate");
            let corrupt = if corrupt_candidate { &b } else { &a };
            let path = corrupt.join(artifact);
            fs::write(&path, b"{ not json").unwrap();
            let output = compare_command(&a, &b).output().unwrap();
            assert_eq!(output.status.code(), Some(1), "{output:?}");
            assert!(output.stdout.is_empty(), "{output:?}");
            let stderr = String::from_utf8(output.stderr).unwrap();
            assert!(
                stderr.contains(&format!("parsing {}", path.display())),
                "{stderr}"
            );
            assert!(
                stderr.contains("key must be a string at line 1 column 3"),
                "{stderr}"
            );
            let other = if corrupt_candidate { &a } else { &b };
            assert!(!stderr.contains(&other.display().to_string()), "{stderr}");
        }
    }
}

#[cfg(unix)]
#[test]
fn dataset_inspect_cli_lock_refusals_name_the_path_and_reason() {
    for (input, reason) in [
        ("not json", "invalid dataset lock JSON"),
        (
            r#"{"schema":"harbor-dataset-lock-v1"}"#,
            "executable lock JSON",
        ),
        (r#"{"schema":"harbor-dataset-lock-v2"}"#, "strict JSON"),
        (
            r#"{"schema":"harbor-dataset-metadata-lock-v1"}"#,
            "invalid metadata lock JSON",
        ),
        (
            r#"{"schema":"harbor-dataset-lock-v999"}"#,
            "unknown dataset lock schema",
        ),
    ] {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("broken-lock.json");
        fs::write(&path, input).unwrap();
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(["eval", "dataset", "inspect", "--lock"])
        .arg(&path)
        .output()
        .unwrap();
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        assert!(output.stdout.is_empty(), "{output:?}");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert_eq!(
            stderr.matches(&path.display().to_string()).count(),
            1,
            "{stderr}"
        );
        assert!(stderr.contains(reason), "{stderr}");
        if input == "not json" {
            assert!(stderr.contains("line 1"), "{stderr}");
        }
        if input.contains("v999") {
            assert!(stderr.contains("harbor-dataset-lock-v999"), "{stderr}");
        }
    }
}

#[test]
fn replay_compare_cli_output_is_create_new_in_every_format() {
    let root = tempfile::tempdir().unwrap();
    let a = compare_fixture(root.path(), "baseline");
    let b = compare_fixture(root.path(), "candidate");
    for format in ["json", "csv", "markdown"] {
        let path = root.path().join(format!("report.{format}"));
        let output = compare_command(&a, &b)
            .args(["--format", format, "--output"])
            .arg(&path)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(0), "{output:?}");
        assert!(output.stdout.is_empty(), "{output:?}");
        assert!(output.stderr.is_empty(), "{output:?}");
        let bytes = fs::read(&path).unwrap();
        let text = std::str::from_utf8(&bytes).unwrap();
        match format {
            "json" => {
                let report: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(report["schema"], "aiperf.replay_compare/1");
            }
            "csv" => assert!(text.starts_with("family,metric,"), "{text}"),
            "markdown" => assert!(text.contains("model_side"), "{text}"),
            _ => unreachable!(),
        }
        // Use a sentinel, not an identical report: an overwrite must be observable.
        fs::write(&path, b"keep this existing report\n").unwrap();
        let output = compare_command(&a, &b)
            .args(["--format", format, "--output"])
            .arg(&path)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        assert!(output.stdout.is_empty(), "{output:?}");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(
            stderr.contains(&format!("creating {}", path.display())),
            "{stderr}"
        );
        assert_eq!(fs::read(&path).unwrap(), b"keep this existing report\n");
    }
}

#[test]
fn replay_compare_cli_warns_for_corrupt_optional_artifacts_without_refusing() {
    // Only the artifacts that are genuinely optional — binding and
    // checkpoint — keep the warn-and-continue path. The measurement
    // artifacts are covered by the refusal test below.
    for artifact in ["replay-binding.json", "replay-checkpoint.json"] {
        for corrupt_candidate in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let a = compare_fixture(root.path(), "baseline");
            let b = compare_fixture(root.path(), "candidate");
            let corrupt = if corrupt_candidate { &b } else { &a };
            let path = corrupt.join(artifact);
            fs::write(&path, b"{ not json").unwrap();
            let output = compare_command(&a, &b).output().unwrap();
            assert_eq!(output.status.code(), Some(0), "{output:?}");
            let stderr = String::from_utf8(output.stderr).unwrap();
            assert!(
                stderr.contains("warning: optional replay artifact unavailable"),
                "{stderr}"
            );
            assert!(stderr.contains(&path.display().to_string()), "{stderr}");
            assert!(
                stderr.contains("key must be a string at line 1 column 3"),
                "{stderr}"
            );
            assert_eq!(stderr.lines().count(), 1, "{stderr}");
            let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
            for family in ["model_side", "tool_e2e"] {
                if artifact == "replay-checkpoint.json" {
                    assert_eq!(report["families"][family]["verdict"], "undetermined");
                    assert!(
                        report["families"][family]["annotations"]
                            .as_array()
                            .unwrap()
                            .contains(&serde_json::json!("checkpoint_unreadable"))
                    );
                } else {
                    assert_eq!(report["families"][family]["verdict"], "comparable");
                }
            }
            assert!(
                !report["families"]["model_side"]["metrics"]
                    .as_array()
                    .unwrap()
                    .is_empty()
            );
            fs::remove_file(&path).unwrap();
            let output = compare_command(&a, &b).output().unwrap();
            assert_eq!(output.status.code(), Some(0), "{output:?}");
            assert!(output.stderr.is_empty(), "{output:?}");
            let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
            assert_eq!(report["families"]["model_side"]["verdict"], "comparable");
        }
    }
}

/// Corrupt measurement artifacts are not absence: refuse with the artifact
/// path attached, on either arm, instead of issuing verdicts over a partial
/// read. Missing measurement artifacts are tolerated, while present unreadable,
/// malformed, non-regular or oversized measurement artifacts refuse with the
/// artifact path attached.
#[test]
fn replay_compare_cli_refuses_corrupt_measurement_artifacts_naming_the_file() {
    for artifact in [
        "metrics.json",
        "profile_export_graph_tool_time.json",
        "profile_export_graph_trace_summary.json",
    ] {
        for corrupt_candidate in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let a = compare_fixture(root.path(), "baseline");
            let b = compare_fixture(root.path(), "candidate");
            let corrupt = if corrupt_candidate { &b } else { &a };
            let path = corrupt.join(artifact);
            fs::write(&path, b"{ not json").unwrap();
            let output = compare_command(&a, &b).output().unwrap();
            assert_eq!(output.status.code(), Some(1), "{output:?}");
            assert!(output.stdout.is_empty(), "{output:?}");
            let stderr = String::from_utf8(output.stderr).unwrap();
            assert!(
                stderr.starts_with(&format!("aiperf: parsing {}:", path.display())),
                "{stderr}"
            );
            assert!(
                stderr.contains("key must be a string at line 1 column 3"),
                "{stderr}"
            );
            assert!(
                !stderr.contains("warning: optional replay artifact unavailable"),
                "{stderr}"
            );
            assert_eq!(stderr.lines().count(), 1, "{stderr}");

            // The same artifact absent is tolerated: the export still carries
            // model-side measurements, so the comparison is still issued.
            fs::remove_file(&path).unwrap();
            let output = compare_command(&a, &b).output().unwrap();
            assert_eq!(output.status.code(), Some(0), "{output:?}");
            assert!(output.stderr.is_empty(), "{output:?}");
            let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
            assert_eq!(report["families"]["model_side"]["verdict"], "comparable");
        }
    }
}

#[test]
fn task_environment_flags_lower_without_publishing_env_file_values() {
    let lock =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/swebench-verified-v1.lock.json");
    let directory = tempfile::tempdir().unwrap();
    let environment = directory.path().join("task.env");
    fs::write(&environment, "HOST_MODE=private-task-environment-canary\n").unwrap();
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .current_dir(directory.path())
    .args(["eval", "run", "--dataset-lock"])
    .arg(lock)
    .args([
        "-m",
        "fixture",
        "--url",
        "http://localhost:8000/v1",
        "--ae",
        "MODE=${HOST_MODE}",
        "--agent-env",
        "COUNT=123",
        "--ve",
        "VERIFY_MODE=full",
        "--env-file",
    ])
    .arg(&environment)
    .arg("--cache-dir")
    .arg(directory.path().join("cache"))
    .arg("--print-config")
    .env("PATH", "")
    .output()
    .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(!stdout.contains("private-task-environment-canary"));
    let config: serde_yaml::Value = serde_yaml::from_str(&stdout).unwrap();
    assert_eq!(
        config["agent"]["env"]["MODE"].as_str(),
        Some("${HOST_MODE}")
    );
    assert_eq!(config["agent"]["env"]["COUNT"].as_str(), Some("123"));
    assert_eq!(
        config["verifier"]["env"]["VERIFY_MODE"].as_str(),
        Some("full")
    );
    assert!(config["task_environment"].is_null());
    assert_eq!(fs::read_dir(directory.path()).unwrap().count(), 1);
}

#[test]
fn eval_help_lists_its_subcommands() {
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["eval", "--help"])
    .output()
    .expect("run aiperf eval --help");

    assert_eq!(output.status.code(), Some(0));
    let help = String::from_utf8_lossy(&output.stdout);
    for command in ["run", "dataset"] {
        assert!(
            help.lines()
                .any(|line| line.trim_start().starts_with(&format!("{command} "))),
            "missing subcommand {command}: {help}"
        );
    }
}

/// Every eval subcommand parses with clap and maps outcomes through
/// `clap_outcome`, so `--help` prints usage to stdout with exit 0 and usage
/// errors exit 2, uniformly across the whole subcommand family.
#[test]
fn eval_subcommand_help_exit_codes_are_normalized() {
    for subcommand in [
        "run",
        "resume",
        "regrade",
        "report",
        "status",
        "view",
        "compare",
        "export",
        "inspect",
        "dataset",
        "images",
        "eligibility",
    ] {
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(["eval", subcommand, "--help"])
        .output()
        .unwrap_or_else(|error| panic!("run aiperf eval {subcommand} --help: {error}"));
        assert_eq!(
            output.status.code(),
            Some(0),
            "eval {subcommand} --help exit code (stdout: {}, stderr: {})",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            String::from_utf8_lossy(&output.stdout).contains("Usage:"),
            "eval {subcommand} --help must print usage to stdout"
        );
    }
    // Usage errors are uniform across the family too (probed on two
    // subcommands with different argument shapes).
    for subcommand in ["run", "status"] {
        let usage = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(["eval", subcommand, "--bogus-flag"])
        .output()
        .unwrap_or_else(|error| panic!("run aiperf eval {subcommand} --bogus-flag: {error}"));
        assert_eq!(
            usage.status.code(),
            Some(2),
            "eval {subcommand} --bogus-flag exit code"
        );
    }
}

/// `eval view` serves one operator-named retained run: a missing or invalid
/// directory is an admission error before any port opens, and its stdout
/// stays empty (the viewer URL is a stderr surface). The refusal names the
/// artifact and the cause it found, not a disjunction — the retained reader
/// behind this command shares `eval status`'s plan-side diagnostic.
#[test]
fn eval_view_admission_errors_on_invalid_directories() {
    let directory = tempfile::tempdir().unwrap();
    let missing = directory.path().join("missing");
    let empty = directory.path().join("empty");
    fs::create_dir(&empty).unwrap();
    let a_file = directory.path().join("a-file");
    fs::write(&a_file, b"not a directory").unwrap();
    let foreign = directory.path().join("foreign-schema");
    fs::create_dir(&foreign).unwrap();
    fs::write(
        foreign.join("plan.json"),
        br#"{"schema":"aiperf.eval/99","kind":"scheduled"}"#,
    )
    .unwrap();
    for run_dir in [&missing, &empty, &a_file, &foreign] {
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(["eval", "view"])
        .arg(run_dir)
        .output()
        .expect("run aiperf eval view");
        assert_ne!(
            output.status.code(),
            Some(0),
            "eval view {} must fail",
            run_dir.display()
        );
        assert!(
            output.stdout.is_empty(),
            "eval view never prints the viewer on stdout: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !stderr.is_empty(),
            "eval view {} must explain the refusal on stderr",
            run_dir.display()
        );
        assert!(
            stderr.contains(&format!("cannot view {}", run_dir.display())),
            "eval view {} must name the run directory: {stderr}",
            run_dir.display()
        );
    }
    // The two directories that reach the plan reader name the plan and keep
    // its cause. (`missing` and `a-file` are refused earlier, at custody,
    // because neither can be opened as a directory at all.)
    for run_dir in [&empty, &foreign] {
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(["eval", "view"])
        .arg(run_dir)
        .output()
        .expect("run aiperf eval view");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("plan.json") && !stderr.contains("missing, unreadable"),
            "eval view {} must keep the plan-side cause: {stderr}",
            run_dir.display()
        );
    }
    // The retained reader echoes the routing classification it found, exactly
    // as `eval status` does.
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["eval", "view"])
    .arg(&foreign)
    .output()
    .expect("run aiperf eval view");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("aiperf.eval/99"),
        "eval view must name the schema it found: {stderr}"
    );
}

/// `--web` observes suite runs and single-trial terminal runs: a NATIVE
/// single-trial document run (no live adapter on that route) refuses the
/// flag as a usage error naming `--web`, before any execution effect. The
/// refusal does not point at `eval view` — the retained viewer covers suite
/// and terminal plans only, so there is nothing to reopen for this route.
#[test]
fn eval_run_web_is_refused_on_a_single_attempt_document() {
    let directory = tempfile::tempdir().unwrap();
    let config = directory.path().join("eval.yaml");
    fs::write(
        &config,
        "schema: aiperf.eval/1\ndataset: {kind: instruction, instruction: test}\nendpoint_profiles: {p: {urls: [http://127.0.0.1:9/v1], model: m, streaming: true}}\nagent: {kind: native, preset: echo, limits: {model_calls: 1}, sampling: {temperature: 0.7, max_output_tokens: 128}}\n",
    )
    .unwrap();
    let output_dir = directory.path().join("out");
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .arg("eval")
    .arg("run")
    .arg(&config)
    .arg("--web")
    .arg("-o")
    .arg(&output_dir)
    .output()
    .expect("run aiperf eval run --web");
    assert_eq!(
        output.status.code(),
        Some(2),
        "single-trial --web is a usage error (stdout: {}, stderr: {})",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--web")
            && stderr.contains("single-trial route with no live observation adapter"),
        "the refusal names the flag and the route's missing adapter: {stderr}"
    );
    assert!(
        !output_dir.exists(),
        "a refused run creates no output directory"
    );
}

/// The retained-terminal fast paths (`eval resume`'s early re-emission,
/// `eval regrade`'s terminal re-verification) are single-trial routes with
/// no suite observation adapter: `--web` is refused with the single-trial
/// explanation BEFORE any re-emission or verification work — never a
/// viewer-less run that silently ignores the flag.
#[test]
fn eval_resume_and_regrade_web_are_refused_on_a_retained_terminal_plan() {
    let directory = tempfile::tempdir().unwrap();
    let run_dir = directory.path().join("terminal-run");
    fs::create_dir(&run_dir).unwrap();
    // The terminal plan discriminator; the fast paths classify on it before
    // any retained-input or verification work.
    fs::write(
        run_dir.join("plan.json"),
        r#"{"schema":"aiperf.eval.direct-terminal-plan/1"}"#,
    )
    .unwrap();
    for subcommand in ["resume", "regrade"] {
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .arg("eval")
        .arg(subcommand)
        .arg(&run_dir)
        .arg("--web")
        .output()
        .unwrap_or_else(|error| panic!("run aiperf eval {subcommand} --web: {error}"));
        assert_eq!(
            output.status.code(),
            Some(2),
            "{subcommand}: retained-terminal --web is a usage error (stdout: {}, stderr: {})",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(output.stdout.is_empty(), "{subcommand}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("--web")
                && stderr.contains("single-trial")
                && stderr.contains("eval view"),
            "{subcommand}: the refusal names the flag, the route, and the retained viewer: {stderr}"
        );
    }
    assert_eq!(
        fs::read_dir(&run_dir).unwrap().count(),
        1,
        "the refusal precedes any run-directory effect (only plan.json exists)"
    );
}

/// The refusal is scoped to the retained-terminal fast paths: an ordinary
/// scheduled plan with `--web` proceeds down the run resume/regrade route
/// (which attaches the viewer) — it must never meet the single-trial
/// refusal. This fixture's sources are unresolvable, so the run route
/// fails later with its own error; the guard asserts only that the failure
/// is not the `--web` refusal.
#[test]
fn eval_resume_and_regrade_web_are_not_refused_on_a_scheduled_plan() {
    let directory = tempfile::tempdir().unwrap();
    let run_dir = directory.path().join("scheduled-run");
    fs::create_dir(&run_dir).unwrap();
    // The scheduled-plan discriminator (the terminal fast paths decline it);
    // strict plan validation happens on the run route itself.
    fs::write(
        run_dir.join("plan.json"),
        r#"{"schema":"aiperf.eval/1","kind":"scheduled"}"#,
    )
    .unwrap();
    for subcommand in ["resume", "regrade"] {
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .arg("eval")
        .arg(subcommand)
        .arg(&run_dir)
        .arg("--web")
        .output()
        .unwrap_or_else(|error| panic!("run aiperf eval {subcommand} --web: {error}"));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !stderr.contains("single-trial route"),
            "{subcommand}: an ordinary suite plan never meets the single-trial refusal: {stderr}"
        );
    }
}

/// Without `--web`, a retained command's suite route is the engine child's.
///
/// The parent selects its presenter before the child prepares — the
/// specification's ordering, so a minutes-long re-acquisition is presented
/// live — and then hands the unacquired retained intent to the child, which
/// acquires the run root, reads the recorded plan through the descriptor it
/// holds and resolves the route from it. This fixture's plan is malformed, so
/// the run fails; what is pinned here is that the failure is the child's typed
/// refusal surfaced by the parent, that the run directory is left untouched
/// (the child binds the durable log only once the recorded plan is valid), and
/// that the presenter was selected before the engine ran.
#[test]
fn eval_resume_and_regrade_route_a_suite_plan_to_the_engine_child() {
    let directory = tempfile::tempdir().unwrap();
    let run_dir = directory.path().join("suite-run");
    fs::create_dir(&run_dir).unwrap();
    fs::write(
        run_dir.join("plan.json"),
        r#"{"schema":"aiperf.eval/1","kind":"scheduled"}"#,
    )
    .unwrap();
    for subcommand in ["resume", "regrade"] {
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .arg("eval")
        .arg(subcommand)
        .arg(&run_dir)
        // An explicit dashboard on a non-TTY falls back with a warning, which
        // is emitted where the presenter is selected: before the engine runs.
        .arg("--ui")
        .arg("dashboard")
        .output()
        .unwrap_or_else(|error| panic!("run aiperf eval {subcommand}: {error}"));
        assert_eq!(output.status.code(), Some(1), "{subcommand}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("plan.json"),
            "{subcommand}: the child's refusal names the recorded plan: {stderr}"
        );
        assert!(
            stderr.contains("--ui dashboard requires an interactive terminal"),
            "{subcommand}: the parent selects its presenter before the engine runs: {stderr}"
        );
        assert!(
            !stderr.contains("single-trial route"),
            "{subcommand}: an ordinary suite plan never meets the single-trial refusal: {stderr}"
        );
        assert!(
            !run_dir.join("logs").exists(),
            "{subcommand}: a refused plan binds no durable log"
        );
    }
}

/// A corrupt or foreign `plan.json` is refused with one stderr line naming the
/// run directory and what the classifier found, so a batched
/// `for d in runs/*; do aiperf eval resume "$d"; done` can attribute it.
///
/// The whole rendered line is pinned, not a substring: on Unix `resume`
/// refuses in the parent's terminal fast path (`aiperf: {error:#}`) and
/// `regrade` in the engine child (`aiperf: {message}`), so a context or
/// rendering change on either path changes the asserted line. With `--web`,
/// `regrade` (and `resume` off Unix) refuses in the in-process web slice,
/// whose strict reader is wrapped with the same run-directory context.
#[test]
fn eval_resume_and_regrade_name_the_run_directory_and_the_plan_refusal() {
    const ACCEPTED: &str = "aiperf.eval/1 (no kind, or kind \"scheduled\"), aiperf.eval/2 (no \
                            kind, or kind \"scheduled\"), aiperf.eval.direct-terminal-plan/1 (no \
                            kind)";
    let foreign = format!(
        "plan.json carries schema \"aiperf.eval/99\" with kind \"scheduled\"; this build reads \
         {ACCEPTED}"
    );
    const NOT_JSON: &str = "plan.json does not parse as JSON (an incomplete or truncated \
                            document, a syntax error, trailing characters, a nesting depth \
                            over the parser's limit, or a number outside the representable \
                            range)";
    const NOT_A_SUITE_PLAN: &str = "plan.json is not a valid eval run plan";
    // Routed, but not a valid suite plan: the classifier accepts the routing
    // header and the strict reader refuses the document, so this covers the
    // refusal that is not the classifier's on every route.
    const ROUTED_BUT_INVALID: &str = r#"{"schema":"aiperf.eval/1","kind":"scheduled"}"#;
    for (plan, refusal) in [
        ("{not json", NOT_JSON.to_owned()),
        (r#"{"schema":"aiperf.eval/99","kind":"scheduled"}"#, foreign),
        (ROUTED_BUT_INVALID, NOT_A_SUITE_PLAN.to_owned()),
    ] {
        let directory = tempfile::tempdir().unwrap();
        let run_dir = directory.path().join("corrupt-run");
        fs::create_dir(&run_dir).unwrap();
        fs::write(run_dir.join("plan.json"), plan).unwrap();
        let expected = format!("aiperf: {}: {refusal}", run_dir.display());
        for subcommand in ["resume", "regrade"] {
            for web in [false, true] {
                let mut command = Command::new(crate::native_executable::binary(env!(
                    "CARGO_BIN_EXE_aiperf"
                )));
                command.arg("eval").arg(subcommand).arg(&run_dir);
                if web {
                    command.arg("--web");
                }
                let output = command
                    .output()
                    .unwrap_or_else(|error| panic!("run aiperf eval {subcommand}: {error}"));
                assert_eq!(
                    output.status.code(),
                    Some(1),
                    "{subcommand} web={web}: {plan}"
                );
                let stderr = String::from_utf8_lossy(&output.stderr);
                assert!(
                    stderr.lines().any(|line| line == expected),
                    "{subcommand} web={web}: expected the line {expected:?} in: {stderr}"
                );
            }
        }
    }
}

/// A run directory with no `plan.json` is an I/O refusal, and its text already
/// carries the `<run-dir>/plan.json` path it could not read, so every route
/// names the run directory exactly once: the in-process `--web` reader must not
/// prefix it again.
#[test]
fn eval_resume_and_regrade_name_a_missing_plan_once() {
    let directory = tempfile::tempdir().unwrap();
    let run_dir = directory.path().join("no-plan-run");
    fs::create_dir(&run_dir).unwrap();
    let plan_path = run_dir.join("plan.json");
    let doubled = format!("{}: {}", run_dir.display(), plan_path.display());
    for subcommand in ["resume", "regrade"] {
        for web in [false, true] {
            let mut command = Command::new(crate::native_executable::binary(env!(
                "CARGO_BIN_EXE_aiperf"
            )));
            command.arg("eval").arg(subcommand).arg(&run_dir);
            if web {
                command.arg("--web");
            }
            let output = command
                .output()
                .unwrap_or_else(|error| panic!("run aiperf eval {subcommand}: {error}"));
            assert!(
                !output.status.success(),
                "{subcommand} web={web}: a run directory with no plan is refused"
            );
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                stderr.contains(&plan_path.display().to_string()),
                "{subcommand} web={web}: the refusal names the missing plan: {stderr}"
            );
            assert!(
                !stderr.contains(&doubled),
                "{subcommand} web={web}: the run directory is named once: {stderr}"
            );
        }
    }
}

/// The named-terminal re-emission fast path (`eval run --job-name` over an
/// existing terminal job) is a single-trial route with no suite observation
/// adapter: `--web` is refused with the single-trial explanation BEFORE any
/// re-emission work — never a viewer-less re-emission that silently ignores
/// the flag.
#[test]
fn eval_run_web_is_refused_on_a_named_terminal_job() {
    let directory = tempfile::tempdir().unwrap();
    let jobs = directory.path().join("jobs");
    let job = jobs.join("terminal-job");
    fs::create_dir_all(&job).unwrap();
    // The terminal plan discriminator; the re-emission path classifies on it.
    fs::write(
        job.join("plan.json"),
        r#"{"schema":"aiperf.eval.direct-terminal-plan/1"}"#,
    )
    .unwrap();
    let lock =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/swebench-verified-v1.lock.json");
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["eval", "run", "--dataset-lock"])
    .arg(lock)
    .args([
        "-m",
        "fixture-model",
        "--url",
        "http://127.0.0.1:9/v1",
        "--job-name",
        "terminal-job",
    ])
    .arg("--jobs-dir")
    .arg(&jobs)
    .arg("--web")
    .output()
    .expect("run aiperf eval run --job-name --web");
    assert_eq!(
        output.status.code(),
        Some(2),
        "named-terminal --web is a usage error (stdout: {}, stderr: {})",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--web") && stderr.contains("single-trial") && stderr.contains("eval view"),
        "the refusal names the flag, the route, and the retained viewer: {stderr}"
    );
    assert_eq!(
        fs::read_dir(&job).unwrap().count(),
        1,
        "the refusal precedes any re-emission work (only plan.json exists)"
    );
}

/// The hand-dispatched eval subtree uses clap's stdout help / usage status,
/// independent of the profile/Config-v2 option declarations.
#[test]
fn eval_harbor_style_help_and_usage_codes() {
    for args in [
        vec!["run"],
        vec!["resume"],
        vec!["regrade"],
        vec!["images"],
        vec!["eligibility"],
        vec!["dataset"],
        vec!["dataset", "lock"],
        vec!["dataset", "acquire"],
        vec!["dataset", "inspect"],
    ] {
        let help = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .arg("eval")
        .args(&args)
        .arg("--help")
        .output()
        .unwrap();
        assert_eq!(
            help.status.code(),
            Some(0),
            "{args:?}: {}",
            String::from_utf8_lossy(&help.stderr)
        );
        assert!(!help.stdout.is_empty(), "{args:?}");
        assert!(help.stderr.is_empty(), "{args:?}");
        if args.as_slice() == ["run"] {
            let stdout = String::from_utf8_lossy(&help.stdout);
            assert!(stdout.contains("--allow-full-tree"));
            assert!(!stdout.contains("--allow-full-tree-fetch"));
        }
        let usage = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .arg("eval")
        .args(&args)
        .arg("--unknown-hs5-option")
        .output()
        .unwrap();
        assert_eq!(usage.status.code(), Some(2), "{args:?}");
        assert!(usage.stdout.is_empty(), "{args:?}");
    }
}

#[test]
fn eval_harbor_style_usage_goldens_precede_output_side_effects() {
    for (args, expected) in [
        (
            vec![],
            "eval run needs an aiperf.eval/1 document or -d/--dataset NAME[@VERSION] (see aiperf eval run --help)",
        ),
        (
            vec!["missing.yaml", "-m", "m"],
            "CONFIG cannot be combined with shortcut flags (-d/-m/--url/…); edit the document, or drop CONFIG (use --print-config to see the document the flags produce)",
        ),
        (
            vec!["missing.yaml", "--model-binding", "binding.toml"],
            "CONFIG cannot be combined with shortcut flags (-d/-m/--url/…); edit the document, or drop CONFIG (use --print-config to see the document the flags produce)",
        ),
        (
            vec!["-c", "missing.yaml", "--print-config"],
            "CONFIG cannot be combined with shortcut flags (-d/-m/--url/…); edit the document, or drop CONFIG (use --print-config to see the document the flags produce)",
        ),
        (
            vec!["-d", "x", "-m", "m"],
            "-m needs --url: the aiperf-shell-v1 agent calls the OpenAI-compatible chat endpoint you name (streamed /v1/chat/completions with tool calling); provider prefixes such as hosted_vllm/ are sent verbatim",
        ),
        (
            vec!["-d", "x", "-a", "oracle", "-m", "m"],
            "-a oracle runs each task's reference solution and calls no model; drop -m/--url",
        ),
        (
            vec!["-d", "x", "-a", "codex"],
            "-a claude-code/codex/pi needs --url: the installed CLI calls the Anthropic/OpenAI-compatible endpoint you name",
        ),
        (
            vec!["-d", "x", "-a", "terminus-2"],
            "agent \"terminus-2\" is a Harbor installed agent, which aiperf does not run yet; available: aiperf-shell-v1, aiperf-shell-editor-v1, oracle, external, claude-code, codex, pi",
        ),
        (
            vec![
                "-d",
                "x",
                "--registry-url",
                "https://example.invalid/registry",
            ],
            "custom Git registry URLs require --registry-path; omit --registry-url to use Harbor Hub",
        ),
        (
            vec!["-d", "x", "--api-key", "canary-secret"],
            "--api-key is not accepted: export the key and pass --api-key-env VAR (credential values are not accepted as CLI options)",
        ),
        (
            vec!["-d", "x", "--api-key=canary-secret"],
            "--api-key is not accepted: export the key and pass --api-key-env VAR (credential values are not accepted as CLI options)",
        ),
        (
            vec![
                "-d",
                "x",
                "-m",
                "m",
                "--url",
                "http://localhost",
                "--api-key-env",
                "KEY=canary-secret",
            ],
            "credential option expects an environment variable name, not NAME=VALUE",
        ),
        (
            vec!["-d", "x", "--env", "local"],
            "only Docker is implemented",
        ),
        (
            vec!["-d", "x", "--ak", "x=canary-secret"],
            "--ak/--agent-kwarg maps native aiperf-shell preset fields (temperature, max_output_tokens, model_calls, command_timeout_seconds, context_tokens, enable_summarize, proactive_summarization_threshold, max_parallel_tool_calls); -a oracle calls no model and claude-code/codex/pi/external agents own their requests",
        ),
        (
            vec!["-d", "x", "--timeout-multiplier", "NaN"],
            "timeout multipliers must be finite",
        ),
        (
            vec!["-d", "x", "--agent-timeout-multiplier", "NaN"],
            "timeout multipliers must be finite",
        ),
        (
            vec!["-d", "x", "--verifier-timeout-multiplier", "NaN"],
            "timeout multipliers must be finite",
        ),
        (
            vec!["-d", "x", "--agent-setup-timeout-multiplier", "NaN"],
            "timeout multipliers must be finite",
        ),
        (
            vec!["-d", "x", "--build-timeout-multiplier", "NaN"],
            "timeout multipliers must be finite",
        ),
        (
            vec!["-d", "x", "--environment-build-timeout-multiplier", "NaN"],
            "timeout multipliers must be finite",
        ),
        (
            vec!["-d", "x", "--agent-version", "2.1.0"],
            "--agent-version requires -a claude-code|codex|pi",
        ),
        (
            vec![
                "-d",
                "x",
                "-a",
                "aiperf-shell-v1",
                "--agent-version",
                "2.1.0",
            ],
            "--agent-version requires -a claude-code|codex|pi",
        ),
        (
            vec![
                "-d",
                "x",
                "-a",
                "codex",
                "--agent-version",
                "bad;canary-secret",
            ],
            "--agent-version requires a valid nonempty release or channel token (letters, digits, '.', '-', '+', '_'; at most 128 bytes)",
        ),
        (
            vec!["-p", "path"],
            "-a oracle runs locked Harbor members' reference solutions; -p names a local task directory",
        ),
        (
            vec!["-t", "task"],
            "-t/--task expects ORG/NAME[@REF] (alphanumeric segments with '.', '_' or '-'; no '..')",
        ),
        // `--prepare-only` and `--print-config` reach neither the report nor
        // the live viewer, so the projection, the Hub upload (whose pre-run
        // auth/ownership preflight must not fail a run that uploads nothing)
        // and the viewer are refused as usage errors before any resolution.
        (
            vec![
                "-d",
                "x",
                "-m",
                "m",
                "--url",
                "http://localhost",
                "--prepare-only",
                "--export",
                "harbor",
            ],
            "--prepare-only prepares sources and images only and runs no scored suite; --export cannot be honored: drop it or run without --prepare-only",
        ),
        (
            vec![
                "-d",
                "x",
                "-m",
                "m",
                "--url",
                "http://localhost",
                "--print-config",
                "--upload",
            ],
            "--print-config prints the synthesized document only and runs nothing; --upload cannot be honored: drop it or run without --print-config",
        ),
        (
            vec![
                "-d",
                "x",
                "-m",
                "m",
                "--url",
                "http://localhost",
                "--prepare-only",
                "--web",
            ],
            "--prepare-only prepares sources and images only and runs no scored suite; --web cannot be honored: drop it or run without --prepare-only",
        ),
        // Both modes together: `--print-config` returns before the stage that
        // consumes `--prepare-only`, so it is the effective mode and the
        // refusal names it — "run without --print-config" is the advice that
        // actually changes the outcome.
        (
            vec![
                "-d",
                "x",
                "-m",
                "m",
                "--url",
                "http://localhost",
                "--prepare-only",
                "--print-config",
                "--export",
                "harbor",
            ],
            "--print-config prints the synthesized document only and runs nothing; --export cannot be honored: drop it or run without --print-config",
        ),
    ] {
        let root = tempfile::tempdir().unwrap();
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(["eval", "run"])
        .args(&args)
        .arg("-o")
        .arg(root.path().join("job"))
        .output()
        .unwrap();
        assert_eq!(
            output.status.code(),
            Some(2),
            "{args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stderr),
            format!("aiperf: {expected}\n"),
            "{args:?}"
        );
        assert!(output.stdout.is_empty(), "{args:?}");
        assert!(!root.path().join("job").exists(), "{args:?}");
        assert!(!String::from_utf8_lossy(&output.stderr).contains("canary-secret"));
    }
}

#[test]
fn eval_harbor_timeout_flags_print_all_phase_multipliers_without_execution() {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/harbor_s5c/swe.lock.json");
    let root = tempfile::tempdir().unwrap();
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["eval", "run", "--dataset-lock"])
    .arg(fixture)
    .args([
        "-m",
        "provider/org/model",
        "--url",
        "http://localhost:8000/v1",
        "--timeout-multiplier",
        "2",
        "--agent-timeout-multiplier",
        "3",
        "--verifier-timeout-multiplier",
        "4",
        "--agent-setup-timeout-multiplier",
        "5",
        "--environment-build-timeout-multiplier",
        "6",
        "--print-config",
        "-o",
    ])
    .arg(root.path().join("job"))
    .output()
    .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let config: aiperf_eval::capture::run_config::EvalRunConfig =
        serde_yaml::from_slice(&output.stdout).unwrap();
    let multipliers = config.run.unwrap().timeout_multipliers.unwrap();
    assert_eq!(multipliers.general, Some(2.0));
    assert_eq!(multipliers.agent, Some(3.0));
    assert_eq!(multipliers.verifier, Some(4.0));
    assert_eq!(multipliers.agent_setup, Some(5.0));
    assert_eq!(multipliers.environment_build, Some(6.0));
    assert!(!root.path().join("job").exists());
}

#[test]
fn eval_provider_version_pin_prints_without_execution() {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/harbor_s5c/swe.lock.json");
    for provider in ["claude-code", "codex", "pi"] {
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(["eval", "run", "--dataset-lock"])
        .arg(&fixture)
        .args([
            "-a",
            provider,
            "-m",
            "model",
            "--url",
            "http://localhost:8000/v1",
            "--agent-version",
            "2.1.0",
        ])
        // Pi's custom endpoint requires an API-key environment reference
        // (validation refuses a keyless one); the name is not read here.
        .args(
            (provider == "pi")
                .then_some(["--api-key-env", "AIPERF_UNIT_PI_KEY"])
                .into_iter()
                .flatten(),
        )
        // The named credential reference must resolve even when only
        // printing the document.
        .env("AIPERF_UNIT_PI_KEY", "aiperf-unit-not-a-secret")
        .arg("--print-config")
        .output()
        .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let yaml = String::from_utf8(output.stdout).unwrap();
        assert!(yaml.contains("version: 2.1.0"), "{yaml}");
        assert!(
            yaml.contains("installed versions are trial-local provenance")
                && yaml.contains("not Harbor/leaderboard-comparable"),
            "{yaml}"
        );
        assert!(yaml.contains(&format!("provider: {provider}")), "{yaml}");
    }
}

#[test]
fn eval_provider_pi_refuses_a_keyless_endpoint_on_the_shortcut() {
    // Harbor parity: a Pi custom endpoint requires an API-key environment
    // reference, so `-a pi` without --api-key-env/--bearer-token-env fails at
    // document validation, before anything runs.
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/harbor_s5c/swe.lock.json");
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["eval", "run", "--dataset-lock"])
    .arg(&fixture)
    .args([
        "-a",
        "pi",
        "-m",
        "model",
        "--url",
        "http://localhost:8000/v1",
        "--print-config",
    ])
    .output()
    .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("agent.provider: pi"), "{stderr}");
    assert!(stderr.contains("--api-key-env"), "{stderr}");
}

#[test]
fn eval_provider_flags_refuse_silent_capture_and_path_drops() {
    for provider in ["claude-code", "codex", "pi"] {
        for option in [
            vec!["--capture-raw"],
            vec!["--no-capture-raw"],
            vec!["--endpoint-path", "/custom"],
        ] {
            let root = tempfile::tempdir().unwrap();
            let output = Command::new(crate::native_executable::binary(env!(
                "CARGO_BIN_EXE_aiperf"
            )))
            .args([
                "eval",
                "run",
                "-d",
                "x",
                "-a",
                provider,
                "-m",
                "model",
                "--url",
                "http://localhost:8000/v1",
            ])
            .args(&option)
            .arg("-o")
            .arg(root.path().join("job"))
            .output()
            .unwrap();
            assert_eq!(output.status.code(), Some(2));
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(stderr.contains("builds its own requests"), "{stderr}");
            assert!(stderr.contains(option[0]), "{stderr}");
            assert!(output.stdout.is_empty());
            assert!(!root.path().join("job").exists());
        }
    }
}

#[test]
fn eval_harbor_style_print_config_is_a_byte_golden_without_git_or_docker() {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/harbor_s5c/swe.lock.json");
    let root = tempfile::tempdir().unwrap();
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["eval", "run", "--dataset-lock"])
    .arg(fixture)
    .args([
        "-m",
        "hosted_vllm/org/model",
        "--url",
        "http://localhost:8000/v1",
        "--temperature",
        "0.7",
        "--max-output-tokens",
        "4096",
        "--cache-dir",
        "/cache/eval",
        "--no-capture-raw",
        "--allow-full-tree",
        "--print-config",
    ])
    .arg("-o")
    .arg(root.path().join("job"))
    .env("PATH", "")
    .output()
    .unwrap();
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        output.stdout,
        include_bytes!("../goldens/eval_harbor_style/native.print.yaml")
    );
    assert!(output.stderr.is_empty());
    assert_eq!(fs::read_dir(root.path()).unwrap().count(), 0);
    let config: aiperf_eval::capture::run_config::EvalRunConfig =
        serde_yaml::from_slice(&output.stdout).unwrap();
    config.validate().unwrap();
    assert!(matches!(
        &config.dataset,
        aiperf_eval::capture::run_config::DatasetConfig::Harbor {
            visibility: aiperf_eval::capture::run_config::DatasetVisibility::Private,
            ..
        }
    ));
}

/// One valid Harbor task directory under a `-p` dataset directory, plus an
/// invalid entry that must be skipped with a named warning.
fn local_task_fixture(root: &Path) -> std::path::PathBuf {
    let task = root.join("task-a");
    fs::create_dir_all(task.join("environment")).unwrap();
    fs::write(task.join("task.toml"), "[task]\nname = \"task-a\"\n").unwrap();
    fs::write(task.join("instruction.md"), "Write a result.\n").unwrap();
    task
}

#[test]
fn eval_harbor_style_local_path_expands_and_prints_without_tools() {
    let root = tempfile::tempdir().unwrap();
    let task = local_task_fixture(root.path());
    fs::create_dir_all(root.path().join("not-a-task")).unwrap();
    let run = |args: &[&str]| {
        Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(["eval", "run"])
        .args(args)
        .arg("-o")
        .arg(root.path().join("job"))
        .env("PATH", "")
        .output()
        .unwrap()
    };
    // A directory of task directories: invalid entries are skipped with a
    // named warning and the one valid task synthesizes dataset.kind: local.
    let output = run(&[
        "-p",
        root.path().to_str().unwrap(),
        "-m",
        "hosted_vllm/org/model",
        "--url",
        "http://localhost:8000/v1",
        "--print-config",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("kind: local"), "{stdout}");
    assert!(
        stdout.contains(&format!("path: {}", task.display())),
        "{stdout}"
    );
    assert!(stdout.contains("no dataset lock"), "{stdout}");
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("warning: -p skips not-a-task: no task.toml"),
        "{stderr}"
    );
    let config: aiperf_eval::capture::run_config::EvalRunConfig =
        serde_yaml::from_str(&stdout).unwrap();
    config.validate().unwrap();
    assert!(matches!(
        &config.dataset,
        aiperf_eval::capture::run_config::DatasetConfig::Local { path } if path == &task
    ));
    assert!(!root.path().join("job").exists());
    // The -p path itself as one task directory prints without skips.
    let output = run(&[
        "-p",
        task.to_str().unwrap(),
        "-m",
        "hosted_vllm/org/model",
        "--url",
        "http://localhost:8000/v1",
        "--print-config",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(!String::from_utf8(output.stderr).unwrap().contains("skips"));
    // Two valid task directories cannot silently collapse to one.
    let second = root.path().join("task-b");
    fs::create_dir_all(second.join("environment")).unwrap();
    fs::write(second.join("task.toml"), "[task]\nname = \"task-b\"\n").unwrap();
    fs::write(second.join("instruction.md"), "Write a result.\n").unwrap();
    let output = run(&[
        "-p",
        root.path().to_str().unwrap(),
        "-m",
        "hosted_vllm/org/model",
        "--url",
        "http://localhost:8000/v1",
        "--print-config",
    ]);
    assert!(output.stdout.is_empty(), "{output:?}");
    assert_eq!(output.status.code(), Some(2), "{output:?}");
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("holds 2 task directories"), "{stderr}");
    assert!(!root.path().join("job").exists());
}

#[test]
fn eval_harbor_style_agent_kwarg_folds_and_refuses() {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/harbor_s5c/swe.lock.json");
    let root = tempfile::tempdir().unwrap();
    let base = [
        "eval",
        "run",
        "--dataset-lock",
        fixture.to_str().unwrap(),
        "-m",
        "hosted_vllm/org/model",
        "--url",
        "http://localhost:8000/v1",
    ];
    let run = |extra: &[&str]| {
        Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(base)
        .args(extra)
        .arg("-o")
        .arg(root.path().join("job"))
        .env("PATH", "")
        .output()
        .unwrap()
    };
    // Known keys fold onto the typed fields of their dedicated flags.
    let output = run(&[
        "--ak",
        "temperature=0.5",
        "--ak",
        "model_calls=7",
        "--print-config",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("temperature: 0.5"), "{stdout}");
    assert!(stdout.contains("model_calls: 7"), "{stdout}");
    assert!(!root.path().join("job").exists());
    // An unknown key refuses with the supported list, never echoing the value.
    let output = run(&["--ak", "reasoning_effort=canary-secret"]);
    assert_eq!(output.status.code(), Some(2), "{output:?}");
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("unsupported --ak key \"reasoning_effort\""),
        "{stderr}"
    );
    assert!(
        stderr.contains("temperature, max_output_tokens, model_calls, command_timeout_seconds"),
        "{stderr}"
    );
    assert!(!stderr.contains("canary-secret"), "{stderr}");
    // A dedicated flag paired with its --ak key conflicts.
    let output = run(&["--ak", "temperature=0.5", "--temperature", "0.1"]);
    assert_eq!(output.status.code(), Some(2), "{output:?}");
    assert!(
        String::from_utf8(output.stderr)
            .unwrap()
            .contains("--ak temperature conflicts with --temperature")
    );
    // Providers build their own requests.
    let output = run(&["-a", "claude-code", "--ak", "temperature=0.5"]);
    assert_eq!(output.status.code(), Some(2), "{output:?}");
    assert!(
        String::from_utf8(output.stderr)
            .unwrap()
            .contains("--ak/--agent-kwarg maps native aiperf-shell preset fields")
    );
}

#[test]
fn eval_harbor_style_task_sugar_admission_and_conflicts() {
    let root = tempfile::tempdir().unwrap();
    let run = |args: &[&str]| {
        Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(["eval", "run"])
        .args(args)
        .arg("-o")
        .arg(root.path().join("job"))
        .env("PATH", "")
        .output()
        .unwrap()
    };
    // -t is sugar for -d ORG/NAME[@REF] -i ORG/NAME and conflicts with the
    // dataset selection flags it desugars into.
    let output = run(&["-t", "org/name", "-d", "x"]);
    assert_eq!(output.status.code(), Some(2), "{output:?}");
    let output = run(&[
        "-t",
        "org/name",
        "-l",
        "1",
        "-m",
        "m",
        "--url",
        "http://localhost:8000/v1",
    ]);
    assert_eq!(output.status.code(), Some(2), "{output:?}");
    assert!(
        String::from_utf8(output.stderr)
            .unwrap()
            .contains("-t runs one exact Hub task")
    );
    assert!(!root.path().join("job").exists());
}

#[test]
fn eval_harbor_style_nonpositive_timeout_factors_preserve_harbor_policy() {
    for (flag, field) in [
        ("--timeout-multiplier", "general"),
        ("--agent-timeout-multiplier", "agent"),
        ("--verifier-timeout-multiplier", "verifier"),
        ("--agent-setup-timeout-multiplier", "agent_setup"),
        ("--build-timeout-multiplier", "environment_build"),
        (
            "--environment-build-timeout-multiplier",
            "environment_build",
        ),
    ] {
        for factor in ["0", "-1"] {
            let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/harbor_s5c/swe.lock.json");
            let root = tempfile::tempdir().unwrap();
            let output = Command::new(crate::native_executable::binary(env!(
                "CARGO_BIN_EXE_aiperf"
            )))
            .args(["eval", "run", "--dataset-lock"])
            .arg(fixture)
            .args([
                "-m",
                "hosted_vllm/org/model",
                "--url",
                "http://localhost:8000/v1",
                "--temperature",
                "0.7",
                "--max-output-tokens",
                "4096",
                "--cache-dir",
                "/cache/eval",
                "--no-capture-raw",
                "--allow-full-tree",
                "--print-config",
            ])
            .args([flag, factor])
            .arg("-o")
            .arg(root.path().join("job"))
            .env("PATH", "")
            .output()
            .unwrap();
            assert_eq!(
                output.status.code(),
                Some(0),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(output.stderr.is_empty());
            assert_eq!(fs::read_dir(root.path()).unwrap().count(), 0);
            let config: aiperf_eval::capture::run_config::EvalRunConfig =
                serde_yaml::from_slice(&output.stdout).unwrap();
            config.validate().unwrap();
            assert!(matches!(
                &config.dataset,
                aiperf_eval::capture::run_config::DatasetConfig::Harbor {
                    visibility: aiperf_eval::capture::run_config::DatasetVisibility::Private,
                    ..
                }
            ));
            let multipliers =
                serde_json::to_value(config.run.as_ref().unwrap().timeout_multipliers.unwrap())
                    .unwrap();
            assert_eq!(
                multipliers[field],
                serde_json::json!(factor.parse::<f64>().unwrap())
            );
        }
    }
}

#[test]
fn eval_package_external_print_config_is_a_byte_golden_without_git_or_docker() {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/harbor_s5c/swe.lock.json");
    let root = tempfile::tempdir().unwrap();
    let binding = root.path().join("binding.toml");
    fs::write(
        &binding,
        "version = 1\n[external_driver_binding]\nbase_url = \"http://localhost:8000/v1\"\n",
    )
    .unwrap();
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["eval", "run", "--dataset-lock"])
    .arg(fixture)
    .args(["-a", "external", "--model-binding"])
    .arg(&binding)
    .args([
        "-m",
        "hosted_vllm/org/model",
        "--url",
        "http://localhost:8000/v1",
        "--cache-dir",
        "/cache/eval",
        "--allow-full-tree",
        "--print-config",
    ])
    .arg("-o")
    .arg(root.path().join("job"))
    .env("PATH", "")
    .output()
    .unwrap();
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        String::from_utf8(output.stdout.clone())
            .unwrap()
            .replace(binding.to_str().unwrap(), "/binding.toml")
            .as_bytes(),
        include_bytes!("../goldens/eval_harbor_style/external.print.yaml")
    );
    assert!(output.stderr.is_empty());
    assert_eq!(fs::read_dir(root.path()).unwrap().count(), 1);
    assert!(!root.path().join("job").exists());
    let config: aiperf_eval::capture::run_config::EvalRunConfig =
        serde_yaml::from_slice(&output.stdout).unwrap();
    config.validate().unwrap();
    assert_eq!(
        config.agent.kind,
        aiperf_eval::capture::run_config::AgentKind::External
    );
    assert_eq!(
        config.agent.model_binding.as_deref(),
        Some(binding.as_path())
    );
    assert!(config.run.is_none());
    assert!(config.capture.is_none());
    assert!(matches!(
        &config.dataset,
        aiperf_eval::capture::run_config::DatasetConfig::Harbor {
            visibility: aiperf_eval::capture::run_config::DatasetVisibility::Private,
            ..
        }
    ));
}

#[test]
fn eval_harbor_style_capture_defaults_on_and_explicit_off_is_preserved() {
    let lock =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/swebench-verified-v1.lock.json");
    let root = tempfile::tempdir().unwrap();
    for (flag, expected) in [
        (None, true),
        (Some("--capture-raw"), true),
        (Some("--no-capture-raw"), false),
    ] {
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command
            .args(["eval", "run", "--dataset-lock"])
            .arg(&lock)
            .args([
                "-m",
                "fixture-model",
                "--url",
                "http://127.0.0.1:9/v1",
                "--print-config",
            ])
            .arg("--cache-dir")
            .arg(root.path().join("cache"))
            .env("PATH", "");
        if let Some(flag) = flag {
            command.arg(flag);
        }
        let output = command.output().unwrap();
        assert_eq!(
            output.status.code(),
            Some(0),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let config: aiperf_eval::capture::run_config::EvalRunConfig =
            serde_yaml::from_slice(&output.stdout).unwrap();
        config.validate().unwrap();
        assert_eq!(config.capture_raw_enabled(), expected);
        assert_eq!(config.capture.as_ref().unwrap().raw, Some(expected));
        assert!(output.stderr.is_empty());
    }
    assert_eq!(fs::read_dir(root.path()).unwrap().count(), 0);
}

#[test]
fn eval_harbor_style_unknown_full_tree_flag_refuses_before_effects() {
    let root = tempfile::tempdir().unwrap();
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "eval",
        "run",
        "-d",
        "swebench-verified",
        "--allow-full-tree-fetch",
    ])
    .arg("--cache-dir")
    .arg(root.path().join("cache"))
    .arg("-o")
    .arg(root.path().join("job"))
    .env("PATH", "")
    .output()
    .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains("unexpected argument"));
    assert_eq!(fs::read_dir(root.path()).unwrap().count(), 0);
}

#[test]
fn eval_harbor_style_missing_key_precedes_any_directory_or_fetch() {
    let root = tempfile::tempdir().unwrap();
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "eval",
        "run",
        "-d",
        "swebench-verified",
        "-m",
        "m",
        "--url",
        "http://localhost",
        "--api-key-env",
        "HS5_TEST_MISSING_KEY",
    ])
    .env_remove("HS5_TEST_MISSING_KEY")
    .arg("-o")
    .arg(root.path().join("job"))
    .arg("--cache-dir")
    .arg(root.path().join("cache"))
    .output()
    .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert_eq!(
        String::from_utf8_lossy(&output.stderr),
        "aiperf: credential environment variable HS5_TEST_MISSING_KEY is not set or is empty; export it and retry\n"
    );
    assert_eq!(fs::read_dir(root.path()).unwrap().count(), 0);
}

/// V1 lock inputs print without tools, directory writes or implicit
/// credential discovery; only the explicit offline fetch policy and its
/// `sandbox.offline_images` image record differ. Hub selectors
/// are covered against controlled native services in e2e/test_eval_hub.rs.
#[cfg(unix)]
#[test]
fn eval_harbor_style_historical_lock_prints_without_tools() {
    let root = tempfile::tempdir().unwrap();
    let lock =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/swebench-verified-v1.lock.json");
    let mut outputs = Vec::new();
    for offline in [false, true] {
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command
            .args(["eval", "run", "--dataset-lock"])
            .arg(&lock)
            .args([
                "-m",
                "fixture-model",
                "--url",
                "http://localhost:8000/v1",
                "--print-config",
                "-l",
                "1",
            ])
            .arg("--cache-dir")
            .arg(root.path().join("cache"))
            .env("PATH", "")
            .env("OPENAI_API_KEY", "HISTORICAL_IMPLICIT_AUTH_CANARY");
        if offline {
            command.arg("--offline");
        }
        let output = command.output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(output.stderr.is_empty());
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(text.contains("a34f12a992f32b6423ec342baf26741757f152231afe9c366f9039e59097306a"));
        assert!(!text.contains("HISTORICAL_IMPLICIT_AUTH_CANARY"));
        let config: aiperf_eval::capture::run_config::EvalRunConfig =
            serde_yaml::from_str(&text).unwrap();
        config.validate().unwrap();
        let value = serde_json::to_value(&config).unwrap();
        assert_eq!(value["dataset"]["fetch"], !offline);
        // Preserve byte equality for every field except the authored network
        // policy and its explicit offline image record.
        outputs.push(
            text.replacen("\n  fetch: false\n", "\n  fetch: true\n", 1)
                .replacen("\n  offline_images: true", "", 1),
        );
    }
    assert_eq!(outputs[0], outputs[1]);
    assert_eq!(fs::read_dir(root.path()).unwrap().count(), 0);
}

/// A user-supplied copy of the embedded catalog lock is custom input, not
/// catalog authority: identical name and digest, still Private. Lock reads
/// use Unix no-follow admission; the catalog arm above stays portable.
#[cfg(unix)]
#[test]
fn eval_harbor_style_custom_lock_with_catalog_name_stays_private() {
    let root = tempfile::tempdir().unwrap();
    let job = root.path().join("job");
    let cache = root.path().join("cache");
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["eval", "run", "--dataset-lock"])
    .arg(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/swebench-verified-v1.lock.json"),
    )
    .args([
        "-m",
        "hosted_vllm/org/model",
        "--url",
        "http://localhost:8000/v1",
        "--temperature",
        "0.7",
        "--max-output-tokens",
        "4096",
        "--no-capture-raw",
        "--print-config",
        "-l",
        "1",
    ])
    .arg("--cache-dir")
    .arg(&cache)
    .arg("-o")
    .arg(&job)
    .env("PATH", "")
    .output()
    .unwrap();
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let custom = String::from_utf8(output.stdout).unwrap();
    assert!(!custom.contains("visibility:"), "{custom}");
    assert!(
        custom.contains("a34f12a992f32b6423ec342baf26741757f152231afe9c366f9039e59097306a"),
        "{custom}"
    );
    assert!(custom.contains("  - django__django-15098\n"), "{custom}");
    let config: aiperf_eval::capture::run_config::EvalRunConfig =
        serde_yaml::from_str(&custom).unwrap();
    assert!(matches!(
        &config.dataset,
        aiperf_eval::capture::run_config::DatasetConfig::Harbor {
            visibility: aiperf_eval::capture::run_config::DatasetVisibility::Private,
            ..
        }
    ));
    assert!(!job.exists());
    assert!(!cache.exists());
}

/// Every dispatched preparation command is discoverable in namespace help.
#[test]
fn eval_help_inventories_images_and_eligibility() {
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["eval", "--help"])
    .output()
    .expect("run aiperf eval --help");
    // Assert on whichever stream carries the help text: the inventory, not
    // the stream choice, is what this test pins.
    let help = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        help.lines()
            .any(|line| line.trim_start().starts_with("images ")),
        "--help must inventory the images subcommand:\n{help}"
    );
    assert!(
        help.lines()
            .any(|line| line.trim_start().starts_with("eligibility ")),
        "--help must inventory the eligibility subcommand:\n{help}"
    );
}

/// `eval images` prepares Docker images, and publication is the one form that
/// serves a Kubernetes run. The admission split is what keeps a Kubernetes
/// config from silently getting a Docker ledger it cannot consume.
#[cfg(unix)]
#[test]
fn eval_images_admits_a_kubernetes_config_only_when_publishing() {
    use serde_json::json;

    let root = tempfile::tempdir().unwrap();
    let directory = root.path();
    let config_bytes = br#"{"os":"linux","architecture":"amd64","config":{}}"#;
    let digest = {
        use sha2::{Digest as _, Sha256};
        format!("sha256:{:x}", Sha256::digest(config_bytes))
    };
    std::fs::write(directory.join("config.json"), config_bytes).unwrap();
    std::fs::write(
        directory.join("manifest.json"),
        serde_json::to_vec(&json!({
            "schemaVersion": 2,
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "config": {
                "mediaType": "application/vnd.oci.image.config.v1+json",
                "digest": digest,
                "size": config_bytes.len()
            },
            "layers": []
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        directory.join("lock.json"),
        serde_json::to_vec(&json!({
            "schema": "harbor-dataset-lock-v1",
            "members": [{
                "name": "schema-fixture",
                "source_digest": format!("blake3:{}", "a".repeat(64)),
                "normalized_package_digest": format!("blake3:{}", "b".repeat(64))
            }]
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(directory.join("repositories.json"), b"{}").unwrap();
    std::fs::write(directory.join("helper"), b"synthetic helper bytes").unwrap();

    let generator = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../docs/rust/accuracy/examples/foreground-eval/configure.py");
    let generated = Command::new("python3")
        .env_clear()
        .arg("-I")
        .arg(generator)
        .current_dir(directory)
        .args(["--lock", "lock.json", "--repositories", "repositories.json"])
        .args([
            "--task-image",
            "schema-fixture",
            "registry.example/eval/task",
            "manifest.json",
            "config.json",
            "--helper-image",
            "registry.example/eval/helper",
            "manifest.json",
            "config.json",
            "--helper-binary",
            "helper",
            "--context",
            "explicit-schema-fixture",
            "--namespace",
            "eval-schema-fixture",
            "--url",
            "http://127.0.0.1:8000/v1",
            "--model",
            "schema-fixture",
            "--max-source-bytes",
            "1048576",
            "--max-source-entries",
            "100",
            "--output",
            "examples",
        ])
        .output()
        .expect("run the example generator");
    assert!(
        generated.status.success(),
        "{}",
        String::from_utf8_lossy(&generated.stderr)
    );
    let config = directory.join("examples/kubernetes-fresh-task.json");
    let run = |extra: &[&str]| {
        Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .current_dir(directory)
        .arg("eval")
        .arg("images")
        .arg(&config)
        .args(extra)
        .output()
        .expect("run aiperf eval images")
    };

    // Without publication the Kubernetes placement is refused outright.
    let refusal = run(&[]);
    assert!(!refusal.status.success());
    let stderr = String::from_utf8_lossy(&refusal.stderr);
    assert!(
        stderr.contains("sandbox.kubernetes.prepared_images"),
        "expected the Kubernetes admission refusal, got: {stderr}"
    );

    // Publication without a credential document is a usage error, not a run.
    let usage = run(&["--publish-repository", "registry.example/team/images"]);
    assert_eq!(usage.status.code(), Some(2));
    assert!(usage.stdout.is_empty());

    // With both, the Kubernetes config is admitted: the run gets past the
    // placement gate *and* past the Docker ledger requirement, and stops on
    // the synthetic lock this fixture deliberately does not make executable.
    // Asserting the exact stopping point is what pins both — resolving the
    // ledger requirement before the publish branch would make this invocation
    // fail on `sandbox.image_ledger` instead.
    let admitted = run(&[
        "--publish-repository",
        "registry.example/team/images",
        "--registry-credentials",
        "absent-auths.json",
    ]);
    assert!(!admitted.status.success());
    let stderr = String::from_utf8_lossy(&admitted.stderr);
    assert!(
        stderr.contains("dataset lock"),
        "expected the synthetic lock to stop the run, got: {stderr}"
    );
    for refusal in ["Kubernetes runs require", "sandbox.image_ledger"] {
        assert!(
            !stderr.contains(refusal),
            "publication must admit a Kubernetes config without a ledger: {stderr}"
        );
    }
}
