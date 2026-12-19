// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Process-level contract for the native Kubernetes command namespace.

use std::fs;
use std::process::{Command, Output};
use std::time::Duration;

use serde::Deserialize;

use crate::common::scrub_ambient_aiperf_env;

fn output_without_python(args: &[&str]) -> Output {
    let empty_path = tempfile::tempdir().expect("create empty PATH directory");
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args(args)
        .env_remove("PYTHONPATH")
        .env_remove("AIPERF_PYTHON")
        .env("PATH", empty_path.path());
    scrub_ambient_aiperf_env(&mut command);
    command.output().expect("run native aiperf binary")
}

/// A Kubernetes benchmark leaf's stderr when it has nothing else to say: the
/// one experimental-release notice line.
fn assert_only_experimental_notice(stderr: &[u8]) {
    let stderr = String::from_utf8_lossy(stderr);
    let lines: Vec<&str> = stderr.lines().collect();
    assert_eq!(lines.len(), 1, "{stderr}");
    assert!(
        lines[0].contains("AIPerf (Rust) is experimental"),
        "{stderr}"
    );
}

/// Like [`output_without_python`], but also strips `KUBECONFIG` and points
/// `HOME` at a fresh empty directory so no `~/.kube/config` is reachable
/// either. Lets a test observe whether the binary attempted Kubernetes
/// client setup at all, by checking for the "load Kubernetes client
/// configuration" context string that step alone can produce. The in-cluster
/// service-account variables are stripped too: on a Kubernetes pod host
/// `Config::infer()` would otherwise fall back to the pod's own identity and
/// the client-config load would succeed, changing what this harness proves.
fn output_without_python_or_kubeconfig(args: &[&str]) -> Output {
    let empty_path = tempfile::tempdir().expect("create empty PATH directory");
    let unreachable_home = tempfile::tempdir().expect("create kubeconfig-less HOME");
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args(args)
        .env_remove("PYTHONPATH")
        .env_remove("AIPERF_PYTHON")
        .env_remove("KUBECONFIG")
        .env_remove("KUBERNETES_SERVICE_HOST")
        .env_remove("KUBERNETES_SERVICE_PORT")
        .env("PATH", empty_path.path())
        .env("HOME", unreachable_home.path());
    scrub_ambient_aiperf_env(&mut command);
    command.output().expect("run native aiperf binary")
}

/// Catches any regression that routes the public kube namespace through Python
/// or omits one of the documented command leaves from native parsing.
#[test]
fn kube_help_is_native_and_lists_every_public_leaf() {
    let output = output_without_python(&["kube", "--help"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stderr.is_empty());

    let help = String::from_utf8(output.stdout).expect("Kube help is UTF-8");
    assert!(help.starts_with("AIPerf Kubernetes commands\n"));
    for command in [
        "init",
        "validate",
        "profile",
        "sweep",
        "generate",
        "delete",
        "cleanup",
        "shutdown",
        "cancel",
        "attach",
        "list",
        "logs",
        "results",
        "show",
        "debug",
        "preflight",
        "dashboard",
        "results list-runs",
    ] {
        assert!(
            help.contains(command),
            "native kube help omitted {command:?}:\n{help}"
        );
    }
}

/// Analytical value flags cannot affect benchmark_flags_authored or trigger
/// cluster/config setup after being silently dropped by the profile fold.
#[test]
fn kube_benchmark_refuses_analytical_value_flags_before_cluster_setup() {
    for leaf in ["profile", "generate"] {
        for (flag, value) in [
            ("--dry-run-ttft-ms", "12"),
            ("--dry-run-itl-ms", "3"),
            ("--dry-run-clock", "sim"),
        ] {
            let output = output_without_python_or_kubeconfig(&["kube", leaf, flag, value]);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(!output.status.success(), "{leaf} {flag} must be refused");
            assert!(
                stderr.contains(&format!("kube {leaf} does not accept {flag}")),
                "the refusal names the flag on its own leaf: {stderr}"
            );
            assert!(
                !stderr.contains("load Kubernetes client configuration"),
                "{stderr}"
            );
        }
    }
}

/// The operator role refuses startup at the process boundary on an invalid
/// `AIPERF_COMPRESSION_ZSTD_LEVEL`, the way the oracle's eager `Environment`
/// construction does: exit 1 with a stderr diagnostic naming the variable,
/// before any Kubernetes client is built. `--kube-operator` normally runs until
/// shutdown, so the wait is bounded — a regression that drops the refusal would
/// otherwise hang the suite instead of failing it.
#[test]
fn kube_operator_refuses_an_invalid_compression_level_at_the_process_boundary() {
    let (code, stderr) = run_bounded(
        &["--kube-operator"],
        &[("AIPERF_COMPRESSION_ZSTD_LEVEL", "0")],
        Duration::from_secs(60),
    );
    assert_eq!(code, Some(1), "stderr: {stderr}");
    assert!(
        stderr.contains("AIPERF_COMPRESSION_ZSTD_LEVEL"),
        "the startup refusal must name the variable: {stderr}"
    );
}

/// Run the native binary with `env` set and no reachable cluster, bounded to
/// `timeout`, returning its exit code and stderr. Stripping `KUBECONFIG` and
/// the in-cluster service-account variables keeps the refusal provable without
/// a cluster: the config error must surface before the client is built.
fn run_bounded(args: &[&str], env: &[(&str, &str)], timeout: Duration) -> (Option<i32>, String) {
    use std::io::Read;
    use std::process::Stdio;
    use std::time::Instant;

    let empty_path = tempfile::tempdir().expect("create empty PATH directory");
    let unreachable_home = tempfile::tempdir().expect("create kubeconfig-less HOME");
    let mut child = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(args)
    .envs(env.iter().copied())
    .env_remove("PYTHONPATH")
    .env_remove("AIPERF_PYTHON")
    .env_remove("KUBECONFIG")
    .env_remove("KUBERNETES_SERVICE_HOST")
    .env_remove("KUBERNETES_SERVICE_PORT")
    .env("PATH", empty_path.path())
    .env("HOME", unreachable_home.path())
    .stdout(Stdio::null())
    .stderr(Stdio::piped())
    .spawn()
    .expect("spawn native aiperf binary");
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait().expect("poll native aiperf binary") {
            Some(status) => break status,
            None if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                panic!("native aiperf binary did not exit within {timeout:?}");
            }
            None => std::thread::sleep(Duration::from_millis(25)),
        }
    };
    let mut stderr = String::new();
    child
        .stderr
        .take()
        .expect("stderr pipe")
        .read_to_string(&mut stderr)
        .expect("read stderr");
    (status.code(), stderr)
}

#[test]
fn kube_validate_rejects_oracle_metadata_and_benchmark_structure_errors() {
    let directory = tempfile::tempdir().unwrap();
    for (name, benchmark, expected) in [
        (
            "valid-1".to_owned(),
            // A semantically complete benchmark body: `kube validate` runs the
            // operator's admission-time validation, which requires a dataset
            // and a phase plan beside model and endpoint.
            serde_json::json!({"model":"m", "endpoint":{"url":"http://localhost:8000"}, "dataset":{"prompts":{"isl":8,"osl":4}}, "phases":{"type":"concurrency","concurrency":1,"requests":1}}),
            None,
        ),
        (
            "Bad_Name".to_owned(),
            serde_json::json!({"endpoint":{}}),
            Some("metadata.name"),
        ),
        (
            "a".repeat(254),
            serde_json::json!({"endpoint":{}}),
            Some("metadata.name"),
        ),
        (
            "valid".to_owned(),
            serde_json::json!({}),
            Some("spec.benchmark"),
        ),
    ] {
        let path = directory.path().join("manifest.json");
        fs::write(
            &path,
            serde_json::json!({
                "apiVersion":"aiperf.nvidia.com/v1alpha1", "kind":"AIPerfJob",
                "metadata":{"name":name},
                "spec":{"image":"aiperf:test", "schemaVersion":"2.0", "benchmark":benchmark}
            })
            .to_string(),
        )
        .unwrap();
        let output = output_without_python(&[
            "kube",
            "validate",
            "--files",
            path.to_str().unwrap(),
            "-o",
            "json",
        ]);
        assert_eq!(
            output.status.code(),
            Some(if expected.is_some() { 1 } else { 0 }),
            "{output:?}"
        );
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(report[0]["passed"], expected.is_none());
        if let Some(expected) = expected {
            assert!(
                report[0]["errors"].to_string().contains(expected),
                "{report}"
            );
        }
    }
}

/// The public Kubernetes preflight must materialize and validate topology,
/// rather than blessing a count that would later be clamped by the launcher.
#[test]
fn kube_validate_enforces_worker_group_bounds_before_submission() {
    if crate::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::kube_validate_enforces_worker_group_bounds_before_submission"
        ),
        &[],
    ) {
        return;
    }
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("worker-groups.json");
    for key in ["worker_groups", "workerGroups"] {
        for nested in [false, true] {
            for (count, fragment) in [
                (0, Some("runtime.worker_groups must be >= 1")),
                (1, None),
                (1024, None),
                (
                    // The diagnostics DTO is closed and value-free,
                    // so the refusal names the field and bound, never the
                    // authored count.
                    1025,
                    Some("runtime.worker_groups must be <= 1024"),
                ),
                (2048, Some("runtime.worker_groups must be <= 1024")),
            ] {
                let mut job = serde_json::json!({
                    "apiVersion": "aiperf.nvidia.com/v1alpha1",
                    "kind": "AIPerfJob",
                    "metadata": {"name": "worker-groups"},
                    "spec": {
                        "image": "aiperf:test",
                        "schemaVersion": "2.0",
                        "benchmark": {
                            "model": "m",
                            "endpoint": {"url": "http://localhost:8000"},
                            "tokenizer": {"name": "builtin"},
                            "dataset": {"prompts": {"isl": 8, "osl": 4}},
                            "phases": {"type": "concurrency", "concurrency": 1, "requests": 1}
                        }
                    }
                });
                let owner = if nested {
                    &mut job["spec"]["benchmark"]
                } else {
                    &mut job["spec"]
                };
                let mut runtime = serde_json::Map::new();
                runtime.insert(key.to_owned(), serde_json::json!(count));
                owner["runtime"] = serde_json::Value::Object(runtime);
                fs::write(&path, job.to_string()).unwrap();
                let output = output_without_python_or_kubeconfig(&[
                    "kube",
                    "validate",
                    "--files",
                    path.to_str().unwrap(),
                    "--output",
                    "json",
                ]);
                assert_eq!(
                    output.status.code(),
                    Some(if fragment.is_some() { 1 } else { 0 }),
                    "{job}\n{output:?}"
                );
                let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
                assert_eq!(report[0]["passed"], fragment.is_none(), "{report}");
                if let Some(fragment) = fragment {
                    let errors = report[0]["errors"].to_string();
                    assert!(errors.contains(fragment), "{report}");
                    // The DTO is value-free: the authored count never appears,
                    // and the diagnostic names the field path, not just the
                    // message.
                    assert!(
                        !errors.contains("got ") && !errors.contains(&count.to_string()),
                        "the authored count must be withheld: {report}"
                    );
                    // Both placements (`spec.runtime` and
                    // `spec.benchmark.runtime`) reach the same rule, whose path
                    // is the static section path; assert the field is named
                    // without pinning one placement's prefix.
                    assert!(
                        errors.contains("runtime.worker_groups"),
                        "the diagnostic must name the field: {report}"
                    );
                }
                assert!(
                    !String::from_utf8_lossy(&output.stderr)
                        .contains("load Kubernetes client configuration"),
                    "{output:?}"
                );
            }
        }
    }
}

#[test]
fn kube_validate_distinguishes_cr_grammar_from_derived_workload_names() {
    // Dotted CR names satisfy the resource grammar, but not the controller
    // hostname first label the operator connects to. Keep those diagnostics
    // distinct and report a single error for an overlong resource name.
    let directory = tempfile::tempdir().unwrap();
    let benchmark = serde_json::json!({
        "model": "m",
        "endpoint": {"url": "http://localhost:8000"},
        "dataset": {"prompts": {"isl": 8, "osl": 4}},
        "phases": {"type": "concurrency", "concurrency": 1, "requests": 1},
    });
    for (name, expected) in [
        ("valid-1".to_owned(), None),
        // The controller hostname first label `aiperf-<name>-controller-0-0`
        // is the binding downstream bound: 41 + 22 = 63.
        ("a".repeat(41), None),
        ("a".repeat(42), Some("derived controller hostname")),
        ("a".repeat(56), Some("derived controller hostname")),
        ("a".repeat(57), Some("derived controller hostname")),
        ("a".repeat(63), Some("derived controller hostname")),
        ("a".repeat(64), Some("at most 63 characters each")),
        ("a".repeat(253), Some("at most 63 characters each")),
        ("a".repeat(254), Some("at most 253 characters total")),
        (
            "qwen3.32b.perf".to_owned(),
            Some("derived controller hostname"),
        ),
        (
            "aiperf.example.com".to_owned(),
            Some("derived controller hostname"),
        ),
        ("qwen3..perf".to_owned(), Some("DNS subdomain")),
        ("qwen3.-perf".to_owned(), Some("DNS subdomain")),
        ("Bad_Name".to_owned(), Some("DNS subdomain")),
    ] {
        let passes = expected.is_none();
        let path = directory.path().join("manifest.json");
        fs::write(
            &path,
            serde_json::json!({
                "apiVersion": "aiperf.nvidia.com/v1alpha1",
                "kind": "AIPerfJob",
                "metadata": {"name": name},
                "spec": {
                    "image": "aiperf:test",
                    "schemaVersion": "2.0",
                    "benchmark": benchmark,
                },
            })
            .to_string(),
        )
        .unwrap();
        let output = output_without_python(&[
            "kube",
            "validate",
            "--files",
            path.to_str().unwrap(),
            "-o",
            "json",
        ]);
        assert_eq!(
            output.status.code(),
            Some(if passes { 0 } else { 1 }),
            "name {name:?}: {output:?}"
        );
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(report[0]["passed"], passes, "name {name:?}: {report}");
        if let Some(expected) = expected {
            let errors = report[0]["errors"].as_array().unwrap();
            assert_eq!(errors.len(), 1, "name {name:?}: {report}");
            let error = errors[0].as_str().unwrap();
            assert!(error.starts_with("metadata.name:"), "{report}");
            assert!(error.contains(expected), "name {name:?}: {report}");
        }
        if name == "qwen3.32b.perf" {
            for leaf in ["profile", "generate"] {
                let mut args = vec![
                    "kube",
                    leaf,
                    "--no-operator",
                    "--config",
                    path.to_str().unwrap(),
                    "-n",
                    "bench-ns",
                ];
                if leaf == "profile" {
                    args.push("--manifest-dry-run");
                }
                let output = output_without_python_or_kubeconfig(&args);
                assert_eq!(output.status.code(), Some(1), "{leaf}: {output:?}");
                let stderr = String::from_utf8_lossy(&output.stderr);
                assert!(stderr.contains("DNS label"), "{leaf}: {stderr}");
                assert!(stderr.contains("35"), "{leaf}: {stderr}");
            }
        }
    }
}

#[test]
fn kube_validate_rejects_dotted_sweep_workload_names() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("sweep.json");
    fs::write(
        &path,
        serde_json::json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1",
            "kind": "AIPerfSweep",
            "metadata": {"name": "qwen3.32b.perf"},
            "spec": {
                // A valid benchmark shape keeps the derived-name error the
                // only one: the unconditional `models`/`endpoint` check must
                // not add a second diagnostic.
                "benchmark": {
                    "model": "m",
                    "endpoint": {"url": "http://localhost:8000"},
                },
                // A concrete grid gives the child-name derivation a bound.
                "sweep": {
                    "type": "grid",
                    "parameters": {"phases.profiling.concurrency": [1, 2]},
                },
            },
        })
        .to_string(),
    )
    .unwrap();
    let output = output_without_python(&[
        "kube",
        "validate",
        "--files",
        path.to_str().unwrap(),
        "-o",
        "json",
    ]);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let errors = report[0]["errors"].as_array().unwrap();
    assert_eq!(errors.len(), 1, "{report}");
    assert!(
        errors[0].as_str().unwrap().contains("sweep child name"),
        "{report}"
    );
}

/// The sweep child-name bound follows the materializer's own derivation:
/// `{sweep}-{index:04}` / `{sweep}-v{iteration:02}`, each optionally followed
/// by `-t{trial}`, against the 35-character job_id cap. The grid has two
/// coordinates, so the widest index is `0001`; the adaptive sweep's supported
/// 200-iteration budget makes `v199` its widest iteration. `:04`/`:02` are
/// minimum widths, so the bound is derived from the declared shape rather
/// than a universal four-digit assumption. The numeric-string cases pin the
/// owning lax coercion: `numRuns: "2"` is two trials, not one.
#[test]
fn kube_validate_bounds_sweep_child_names_by_the_actual_derivation() {
    let directory = tempfile::tempdir().unwrap();
    for (case_index, (sweep, name_len, num_runs, expected, child_suffix)) in [
        (
            serde_json::json!({
                "type": "grid",
                "parameters": {"phases.profiling.concurrency": [1, 2]},
            }),
            30,
            None,
            true,
            "-0001",
        ),
        (
            serde_json::json!({
                "type": "grid",
                "parameters": {"phases.profiling.concurrency": [1, 2]},
            }),
            31,
            None,
            false,
            "-0001",
        ),
        (
            serde_json::json!({
                "type": "grid",
                "parameters": {"phases.profiling.concurrency": [1, 2]},
            }),
            27,
            Some(serde_json::json!(2)),
            true,
            "-0001-t1",
        ),
        (
            serde_json::json!({
                "type": "grid",
                "parameters": {"phases.profiling.concurrency": [1, 2]},
            }),
            28,
            Some(serde_json::json!(2)),
            false,
            "-0001-t1",
        ),
        // A lax `"2"` is two trials, so a 30-character name is refused for
        // its 38-character child.
        (
            serde_json::json!({
                "type": "grid",
                "parameters": {"phases.profiling.concurrency": [1, 2]},
            }),
            30,
            Some(serde_json::json!("2")),
            false,
            "-0001-t1",
        ),
        (
            serde_json::json!({
                "type": "grid",
                "parameters": {"phases.profiling.concurrency": [1, 2]},
            }),
            27,
            Some(serde_json::json!("2")),
            true,
            "-0001-t1",
        ),
        (
            serde_json::json!({
                "type": "grid",
                "parameters": {"phases.profiling.concurrency": [1, 2]},
            }),
            28,
            Some(serde_json::json!("2")),
            false,
            "-0001-t1",
        ),
        (
            serde_json::json!({"type": "adaptive_search", "maxIterations": 200}),
            30,
            None,
            true,
            "-v199",
        ),
        (
            serde_json::json!({"type": "adaptive_search", "maxIterations": 200}),
            31,
            None,
            false,
            "-v199",
        ),
        (
            serde_json::json!({"type": "adaptive_search", "maxIterations": 200}),
            27,
            Some(serde_json::json!(2)),
            true,
            "-v199-t1",
        ),
        (
            serde_json::json!({"type": "adaptive_search", "maxIterations": 200}),
            28,
            Some(serde_json::json!(2)),
            false,
            "-v199-t1",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let mut spec = serde_json::json!({
            "benchmark": {
                "model": "m",
                "endpoint": {"url": "http://localhost:8000"},
            },
            "sweep": sweep,
        });
        if let Some(num_runs) = num_runs.as_ref() {
            spec["multiRun"] = serde_json::json!({"numRuns": num_runs});
        }
        // A portable, deterministic filename: `Debug` of the multi-run value
        // can contain `"` (for `Some(String("2"))`), which is invalid on
        // Windows. Keep `Debug` for the diagnostics only.
        let path = directory
            .path()
            .join(format!("sweep-case-{case_index}.json"));
        fs::write(
            &path,
            serde_json::json!({
                "apiVersion": "aiperf.nvidia.com/v1alpha1",
                "kind": "AIPerfSweep",
                "metadata": {"name": "a".repeat(name_len)},
                "spec": spec,
            })
            .to_string(),
        )
        .unwrap();
        let output = output_without_python(&[
            "kube",
            "validate",
            "--files",
            path.to_str().unwrap(),
            "-o",
            "json",
        ]);
        assert_eq!(
            output.status.code(),
            Some(if expected { 0 } else { 1 }),
            "name len {name_len} num_runs {num_runs:?} suffix {child_suffix}: {output:?}"
        );
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(
            report[0]["passed"], expected,
            "name len {name_len} num_runs {num_runs:?} suffix {child_suffix}: {report}"
        );
        if !expected {
            let errors = report[0]["errors"].as_array().unwrap();
            let derived = errors
                .iter()
                .filter_map(serde_json::Value::as_str)
                .find(|error| error.contains("sweep child name"))
                .unwrap_or_else(|| {
                    panic!(
                        "name len {name_len} num_runs {num_runs:?} suffix {child_suffix}: {report}"
                    )
                });
            // The diagnostic quotes the materializer's actual child name, so
            // this pins the derived suffix and not just a length.
            assert!(
                derived.contains(child_suffix),
                "name len {name_len} num_runs {num_runs:?}: {report}"
            );
        }
    }
}

/// An unresolved child-name bound must be labelled, never silently treated as
/// a pass. A supported numeric template is preserved by the owning authored
/// canonicalizer, so the local validator cannot know the trial count; it warns
/// instead of claiming a bound. A dotted name is still refused because the
/// generated child name always extends it.
#[test]
fn kube_validate_labels_an_unresolved_sweep_child_name_bound() {
    let directory = tempfile::tempdir().unwrap();
    for (name, expected_error) in [
        ("a".repeat(30), None),
        // An unresolved child shape does not relax the bound the sweep's own
        // controller JobSet (`aiperf-<name>-controller-0-0`) must satisfy:
        // 41 + 22 = 63 is the last admissible dotless name.
        ("a".repeat(41), None),
        ("a".repeat(42), Some("derived controller hostname")),
        ("qwen3.32b.perf".to_owned(), Some("single DNS label")),
    ] {
        let path = directory.path().join(format!("unresolved-{name}.json"));
        fs::write(
            &path,
            serde_json::json!({
                "apiVersion": "aiperf.nvidia.com/v1alpha1",
                "kind": "AIPerfSweep",
                "metadata": {"name": name},
                "spec": {
                    "benchmark": {
                        "model": "m",
                        "endpoint": {"url": "http://localhost:8000"},
                    },
                    "sweep": {
                        "type": "grid",
                        "parameters": {"phases.profiling.concurrency": [1, 2]},
                    },
                    "multiRun": {"numRuns": "{{ trials }}"},
                },
            })
            .to_string(),
        )
        .unwrap();
        let output = output_without_python(&[
            "kube",
            "validate",
            "--files",
            path.to_str().unwrap(),
            "-o",
            "json",
        ]);
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        match expected_error {
            None => {
                assert_eq!(output.status.code(), Some(0), "{output:?}");
                assert_eq!(report[0]["passed"], true, "{report}");
                let warnings = report[0]["warnings"].to_string();
                assert!(
                    warnings.contains("sweep child-name length bound not checked"),
                    "{report}"
                );
            }
            Some(expected) => {
                assert_eq!(output.status.code(), Some(1), "{output:?}");
                assert_eq!(report[0]["passed"], false, "{report}");
                let errors = report[0]["errors"].to_string();
                assert!(errors.contains(expected), "{report}");
            }
        }
    }
}

/// A degraded condition stays labelled on every return path. The `--strict`
/// unknown-field refusal is an error path, not a reason to drop the
/// `sweep child-name length bound not checked` warning: an author who sees
/// only the unknown-field error must still learn that the child-name bound
/// was never established.
#[test]
fn kube_validate_keeps_name_warnings_on_the_strict_unknown_field_path() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("unresolved-strict.json");
    fs::write(
        &path,
        serde_json::json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1",
            "kind": "AIPerfSweep",
            "metadata": {"name": "a".repeat(30)},
            "spec": {
                "benchmark": {
                    "model": "m",
                    "endpoint": {"url": "http://localhost:8000"},
                },
                "sweep": {
                    "type": "grid",
                    "parameters": {"phases.profiling.concurrency": [1, 2]},
                },
                "multiRun": {"numRuns": "{{ trials }}"},
                "unknownSweepPolicy": true,
            },
        })
        .to_string(),
    )
    .unwrap();
    let output = output_without_python(&[
        "kube",
        "validate",
        "--files",
        path.to_str().unwrap(),
        "--strict",
        "-o",
        "json",
    ]);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report[0]["passed"], false, "{report}");
    let errors = report[0]["errors"].to_string();
    assert!(errors.contains("unknownSweepPolicy"), "{report}");
    let warnings = report[0]["warnings"].to_string();
    assert!(
        warnings.contains("sweep child-name length bound not checked"),
        "{report}"
    );
}

#[test]
fn kube_cancel_explicit_target_never_uses_saved_or_default_namespace() {
    let directory = tempfile::tempdir().unwrap();
    let config = directory.path().join("kubeconfig");
    fs::write(&config, "apiVersion: v1\nkind: Config\ncurrent-context: test\ncontexts:\n- name: test\n  context: {cluster: test, user: test}\nclusters:\n- name: test\n  cluster: {server: 'http://127.0.0.1:9'}\nusers:\n- name: test\n  user: {}\n").unwrap();
    let record = directory.path().join("last.json");
    fs::write(
        &record,
        r#"{"job_id":"run","namespace":"saved","kind":"AIPerfJob"}"#,
    )
    .unwrap();
    for selectors in [vec![], vec!["-v", "7"]] {
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args([
            "kube",
            "cancel",
            "--job-id",
            "run",
            "--kubeconfig",
            config.to_str().unwrap(),
        ])
        .args(selectors)
        .env("AIPERF_LAST_KUBE_BENCHMARK_PATH", &record)
        .output()
        .unwrap();
        assert_eq!(output.status.code(), Some(1));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("pass --namespace"), "{stderr}");
        assert!(
            !stderr.contains("Connection refused"),
            "contacted cluster before resolving namespace: {stderr}"
        );
    }
}

/// A scoped list never falls back to `default`: without `--namespace` the
/// shared contract (oracle `_resolve_list_namespace` →
/// `resolve_benchmark_namespace`) reads the active context and refuses when
/// it sets none, before any cluster contact.
#[test]
fn kube_list_scoped_never_uses_default_namespace() {
    let directory = tempfile::tempdir().unwrap();
    let config = directory.path().join("kubeconfig");
    fs::write(&config, "apiVersion: v1\nkind: Config\ncurrent-context: test\ncontexts:\n- name: test\n  context: {cluster: test, user: test}\nclusters:\n- name: test\n  cluster: {server: 'http://127.0.0.1:9'}\nusers:\n- name: test\n  user: {}\n").unwrap();
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "kube",
        "list",
        "--no-all-namespaces",
        "--kubeconfig",
        config.to_str().unwrap(),
    ])
    .output()
    .unwrap();
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("pass --namespace"), "{stderr}");
    assert!(
        !stderr.contains("Connection refused"),
        "contacted cluster before resolving namespace: {stderr}"
    );
}

/// A scoped debug snapshot never falls back to `default` either (oracle
/// `_target_from_kubeconfig`: "There is deliberately no `default`
/// fallback").
#[test]
fn kube_debug_scoped_never_uses_default_namespace() {
    let directory = tempfile::tempdir().unwrap();
    let config = directory.path().join("kubeconfig");
    fs::write(&config, "apiVersion: v1\nkind: Config\ncurrent-context: test\ncontexts:\n- name: test\n  context: {cluster: test, user: test}\nclusters:\n- name: test\n  cluster: {server: 'http://127.0.0.1:9'}\nusers:\n- name: test\n  user: {}\n").unwrap();
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["kube", "debug", "--kubeconfig", config.to_str().unwrap()])
    .output()
    .unwrap();
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("pass --namespace"), "{stderr}");
    assert!(
        !stderr.contains("Connection refused"),
        "contacted cluster before resolving namespace: {stderr}"
    );
}

#[test]
fn kube_target_leaves_accept_positional_job_ids() {
    for leaf in [
        vec!["shutdown"],
        vec!["attach"],
        vec!["results"],
        vec!["results", "list-runs"],
        vec!["list"],
    ] {
        let mut args = vec!["kube"];
        args.extend(leaf);
        args.extend(["my-benchmark", "--namespace", "bench"]);
        let output = output_without_python_or_kubeconfig(&args);
        assert_eq!(
            output.status.code(),
            Some(1),
            "positional target must pass parsing: {args:?} {output:?}"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!stderr.contains("unexpected argument"), "{stderr}");
    }
}

#[test]
fn kube_attach_accepts_forwarding_and_child_selectors() {
    let output = output_without_python_or_kubeconfig(&[
        "kube", "attach", "sweep", "-p", "0", "-v", "7", "-t", "0", "-n", "bench",
    ]);
    assert_eq!(
        output.status.code(),
        Some(1),
        "valid selectors reach Kubernetes discovery: {output:?}"
    );
    let output =
        output_without_python_or_kubeconfig(&["kube", "attach", "sweep", "-t", "0", "-n", "bench"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("trial requires variation"));
}

/// The oracle's `kube debug` accepts `--variation`/`--trial` sweep-child
/// selectors, long form only because `-v` is `--verbose` there
/// (`cli_commands/kube/debug.py` at `a56e9873`). Native declared neither, so
/// the oracle's own documented `aiperf kube debug --job-id my-sweep
/// --variation 7` exited 2 with "unexpected argument" and the only way to
/// debug one failing variation was to know the child-naming scheme.
#[test]
fn kube_debug_accepts_sweep_child_selectors() {
    let output = output_without_python_or_kubeconfig(&[
        "kube",
        "debug",
        "--job-id",
        "sweep",
        "--variation",
        "7",
        "--trial",
        "0",
        "-n",
        "bench",
    ]);
    assert_eq!(
        output.status.code(),
        Some(1),
        "valid selectors must pass parsing and reach Kubernetes discovery: {output:?}"
    );
    assert!(
        !String::from_utf8_lossy(&output.stderr).contains("unexpected argument"),
        "{output:?}"
    );
    // `--trial` without `--variation` is a usage error, not an unknown flag.
    let output = output_without_python_or_kubeconfig(&[
        "kube", "debug", "--job-id", "sweep", "--trial", "0", "-n", "bench",
    ]);
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("trial requires variation"));
    // A selector with no explicit job id must not silently target the parent.
    let output =
        output_without_python_or_kubeconfig(&["kube", "debug", "--variation", "7", "-n", "bench"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("require an explicit job_id"));
    // `-v` stays `--verbose`: the selectors are long form only, as in the
    // oracle, so `-v 7` is still an unexpected positional.
    let output = output_without_python_or_kubeconfig(&[
        "kube", "debug", "--job-id", "sweep", "-v", "7", "-n", "bench",
    ]);
    assert_eq!(output.status.code(), Some(2), "{output:?}");
}

/// Native attach/results bind no local forwarding socket, so a caller-supplied
/// port cannot be honored. The oracle bound a real local port-forward on it,
/// so discarding it silently left a script waiting on a port that never opens;
/// a non-ephemeral port is refused explicitly instead.
#[test]
fn kube_attach_and_results_refuse_a_non_ephemeral_local_port() {
    for args in [
        vec!["kube", "attach", "sweep", "-p", "8080", "-n", "bench"],
        vec!["kube", "results", "sweep", "--port", "8080", "-n", "bench"],
    ] {
        let output = output_without_python_or_kubeconfig(&args);
        assert_eq!(output.status.code(), Some(2), "{args:?}: {output:?}");
        assert!(output.stdout.is_empty(), "{args:?}: {output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("--port 8080 is not supported"),
            "{args:?}: {stderr}"
        );
        assert!(
            stderr.contains("binds no local forwarding socket"),
            "{args:?}: {stderr}"
        );
    }
}

/// `kube shutdown` accepts the oracle's `--local-port` spelling (the oracle
/// declares it, default 0) but, like `attach` and `results`, refuses a
/// non-ephemeral value: the native request goes out over the Kubernetes API and
/// binds no local socket, so honoring the port silently would leave a script
/// waiting on a port that never opens. Before the flag existed at all, the
/// oracle's documented invocation failed with a bare clap "unexpected
/// argument" and no explanation.
#[test]
fn kube_shutdown_refuses_a_non_ephemeral_local_port() {
    let output = output_without_python_or_kubeconfig(&[
        "kube",
        "shutdown",
        "sweep",
        "--local-port",
        "8080",
        "-n",
        "bench",
    ]);
    assert_eq!(output.status.code(), Some(2), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--local-port 8080 is not supported"),
        "{stderr}"
    );
    assert!(
        stderr.contains("binds no local forwarding socket"),
        "{stderr}"
    );
}

/// The oracle passes `--interval` straight to `asyncio.sleep`, so a watch
/// interval longer than 30 seconds is a legitimate "poll rarely" request. The
/// native leaf refused it with a policy cap that neither the oracle nor any
/// document declares. With no kubeconfig the invocation must now get past
/// option validation and fail on the client configuration (exit 1), not be
/// rejected as a usage error (exit 2).
#[test]
fn kube_list_watch_accepts_an_interval_longer_than_thirty_seconds() {
    let output = output_without_python_or_kubeconfig(&[
        "kube",
        "list",
        "--watch",
        "--interval",
        "60",
        "-n",
        "bench",
    ]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr.contains("at most 30 seconds"),
        "the 30-second policy cap is back: {stderr}"
    );
    assert_eq!(output.status.code(), Some(1), "{output:?}");
}

#[test]
fn kube_sweep_default_name_is_derived_from_sanitized_config_stem() {
    let directory = tempfile::tempdir().unwrap();
    for (filename, expected) in [
        ("First__Sweep.yaml", "first-sweep-sweep"),
        ("second.yaml", "second-sweep"),
        ("___.yaml", "aiperf-sweep"),
    ] {
        let path = directory.path().join(filename);
        fs::write(&path, "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint: {url: 'http://localhost:8000'}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\nsweep: {type: grid, parameters: {phases.profiling.concurrency: [1, 2]}}\n").unwrap();
        let output = output_without_python(&[
            "kube",
            "sweep",
            "--config",
            path.to_str().unwrap(),
            "--manifest-dry-run",
            "-n",
            "bench",
        ]);
        assert!(output.status.success(), "{output:?}");
        let document: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(document["metadata"]["name"], expected);
    }
}

#[test]
fn kube_sweep_refuses_credentials_in_parameter_values_without_echoing_them() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("credential-axis.yaml");
    for (axis, value) in [
        (
            "datasets.0.path",
            "https://bucket.test/data.jsonl?X-Amz-Signature=sweep-signature-canary",
        ),
        ("endpoint.api_key", "sweep-api-key-canary"),
    ] {
        fs::write(
            &path,
            format!(
                "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint: {{url: 'http://localhost:8000'}}\n  datasets: [{{name: main, type: file, path: 'https://bucket.test/base.jsonl', sampling: sequential}}]\n  phases: {{type: concurrency, requests: 1, concurrency: 1}}\nsweep:\n  type: grid\n  parameters:\n    {axis}: ['{value}']\n"
            ),
        )
        .unwrap();
        let output = output_without_python(&[
            "kube",
            "sweep",
            "--config",
            path.to_str().unwrap(),
            "--manifest-dry-run",
            "-n",
            "bench",
            "--env-from-secrets",
            "AIPERF_INJECTED_DATASET_URLS=dataset-urls/urls",
        ]);
        assert!(!output.status.success(), "{output:?}");
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(text.contains("no per-coordinate Secret"), "{text}");
        assert!(!text.contains("sweep-signature-canary"), "{text}");
        assert!(!text.contains("sweep-api-key-canary"), "{text}");
        assert!(!text.contains("\"kind\": \"AIPerfSweep\""), "{text}");
    }
}

#[test]
fn kube_validate_accepts_multiple_positional_files_for_ci_gates() {
    let directory = tempfile::tempdir().unwrap();
    let first = directory.path().join("first.yaml");
    let second = directory.path().join("second.yaml");
    fs::write(&first, "not a manifest").unwrap();
    fs::write(&second, "also not a manifest").unwrap();
    let output = output_without_python(&[
        "kube",
        "validate",
        first.to_str().unwrap(),
        second.to_str().unwrap(),
        "-o",
        "json",
    ]);
    assert_eq!(output.status.code(), Some(1));
    let reports: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(reports.as_array().unwrap().len(), 2);
    assert_eq!(reports[0]["passed"], false);
    assert_eq!(reports[1]["passed"], false);
}

#[test]
fn results_list_runs_accepts_child_selectors_and_preview() {
    let output = output_without_python_or_kubeconfig(&[
        "kube",
        "results",
        "list-runs",
        "sweep",
        "-v",
        "7",
        "-t",
        "0",
        "--preview",
        "-n",
        "bench",
    ]);
    assert_eq!(
        output.status.code(),
        Some(1),
        "selectors must reach cluster discovery: {output:?}"
    );
}

#[test]
fn unknown_kube_leaf_refuses_without_attempting_python() {
    let output = output_without_python(&["kube", "obsolete-watch"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    let stderr = String::from_utf8(output.stderr).expect("Kube error is UTF-8");
    assert!(stderr.contains("unknown kube command `obsolete-watch`"));
    assert!(!stderr.contains("python"));
}

/// Every documented leaf must have native argument parsing before it trials
/// Kubernetes discovery. This keeps local help available in offline and CI
/// environments and prevents a public leaf from silently falling back through
/// an unknown-command path.
#[test]
fn remaining_public_kube_leaves_have_native_help_without_python() {
    for command in ["shutdown", "attach", "dashboard"] {
        let output = output_without_python(&["kube", command, "--help"]);
        assert_eq!(
            output.status.code(),
            Some(0),
            "{command} stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let help = String::from_utf8(output.stdout).expect("native help is UTF-8");
        assert!(help.starts_with("Usage: aiperf kube "), "{command}: {help}");
    }
}

#[test]
fn dashboard_rejects_an_invalid_local_port_before_kubernetes_access() {
    let output = output_without_python(&["kube", "dashboard", "--port", "65536"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains("--port must be between 0 and 65535"));
    let output =
        output_without_python_or_kubeconfig(&["kube", "dashboard", "--port", "0", "--no-browser"]);
    assert_eq!(
        output.status.code(),
        Some(1),
        "ephemeral port must reach client setup: {output:?}"
    );
}

/// A bundled template whose body carries a top-level `sweep:` or a multi-run
/// declaration is only runnable as an `AIPerfSweep`. `kube init` used to
/// hardcode `kind: AIPerfJob`, so the scaffold it wrote was refused by this
/// same binary's `kube validate` (and by the apiserver) for five otherwise
/// valid bundled templates. A sixth kind change has unrelated placeholder
/// defects and is pinned separately. The kind is chosen as `kube generate` chooses
/// it, and a multi-run-only body gets the one-cell scenario sweep the sweep
/// leaf synthesizes.
#[test]
fn kube_init_wraps_sweep_templates_in_the_kind_that_can_run_them() {
    let directory = tempfile::tempdir().expect("create init output directory");
    for template in [
        "scenario_workload_profiles",
        "sweep_distributions",
        "sweep_with_plot",
        "speed_bench_sweep",
        "jinja2_variables",
    ] {
        let path = directory.path().join(format!("{template}.yaml"));
        let output = output_without_python(&[
            "kube",
            "init",
            "--template",
            template,
            "--output",
            &path.to_string_lossy(),
        ]);
        assert_eq!(
            output.status.code(),
            Some(0),
            "{template}: stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(stdout.contains("aiperf kube sweep --config"), "{stdout}");
        let bytes = fs::read(&path).expect("read scaffold");
        assert!(String::from_utf8_lossy(&bytes).contains("#   aiperf kube sweep --config"));
        let document: serde_json::Value =
            serde_yaml::from_slice(&bytes).expect("scaffold is one YAML document");
        assert_eq!(
            document.get("kind").and_then(serde_json::Value::as_str),
            Some("AIPerfSweep"),
            "{template}: a sweep/multi-run body cannot be an AIPerfJob:\n{}",
            String::from_utf8_lossy(&bytes)
        );
        assert!(
            document
                .pointer("/spec/sweep")
                .is_some_and(serde_json::Value::is_object),
            "{template}: AIPerfSweep requires a non-empty spec.sweep:\n{}",
            String::from_utf8_lossy(&bytes)
        );
        if template == "jinja2_variables" {
            assert_eq!(
                document["spec"]["sweep"],
                serde_json::json!({"type": "scenarios", "runs": [{"name": "base"}]})
            );
        }
        // The offline preflight complements the exact synthesized-cell and
        // printed-command assertions; it is not full sweep admission proof.
        let validated = output_without_python(&["kube", "validate", &path.to_string_lossy()]);
        assert_eq!(
            validated.status.code(),
            Some(0),
            "{template}: the scaffold must pass `kube validate`: stdout={} stderr={}",
            String::from_utf8_lossy(&validated.stdout),
            String::from_utf8_lossy(&validated.stderr)
        );
    }
    // A single-run template keeps the job kind; the routing is not a blanket
    // switch.
    let output = output_without_python(&["kube", "init", "--template", "minimal"]);
    assert_eq!(output.status.code(), Some(0));
    let document: serde_json::Value =
        serde_yaml::from_slice(&output.stdout).expect("minimal scaffold is one YAML document");
    assert_eq!(
        document.get("kind").and_then(serde_json::Value::as_str),
        Some("AIPerfJob")
    );
}

#[test]
fn kube_init_catalog_pins_all_six_sweep_kinds_and_twenty_six_valid_scaffolds() {
    let templates = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("templates");
    let mut names: Vec<_> = fs::read_dir(templates)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension == "yaml")
        })
        .map(|path| path.file_stem().unwrap().to_str().unwrap().to_owned())
        .collect();
    names.sort();
    // Pin the two locally refused scaffolds in this isolated directory;
    // env_var_production's typed reference resolves and carries an apply-time
    // warning, so it is one of the 26 locally valid scaffolds.
    assert_eq!(names.len(), 28);
    let directory = tempfile::tempdir().unwrap();
    let mut sweep_names = Vec::new();
    let mut valid = 0;
    let mut refused_names = Vec::new();
    for name in names {
        let path = directory.path().join(format!("{name}.yaml"));
        let output = output_without_python(&[
            "kube",
            "init",
            "--template",
            &name,
            "--output",
            &path.to_string_lossy(),
        ]);
        assert_eq!(output.status.code(), Some(0), "{name}: {output:?}");
        let document: serde_json::Value =
            serde_yaml::from_slice(&fs::read(&path).unwrap()).unwrap();
        if document["kind"] == "AIPerfSweep" {
            sweep_names.push(name.clone());
        } else {
            assert_eq!(document["kind"], "AIPerfJob", "{name}: {document}");
        }
        let output = output_without_python(&["kube", "validate", &path.to_string_lossy()]);
        if output.status.success() {
            valid += 1;
        } else {
            assert_eq!(output.status.code(), Some(1), "{name}: {output:?}");
            refused_names.push(name);
        }
    }
    assert_eq!(refused_names, ["fixed_schedule", "trace_replay"]);
    assert_eq!(
        sweep_names,
        [
            "env_var_production",
            "jinja2_variables",
            "scenario_workload_profiles",
            "speed_bench_sweep",
            "sweep_distributions",
            "sweep_with_plot",
        ]
    );
    assert_eq!(
        valid, 26,
        "kind selection must preserve the claimed catalog validation coverage"
    );
}

#[test]
fn kube_init_environment_multirun_template_is_the_sixth_sweep_kind() {
    let output = output_without_python(&["kube", "init", "--template", "env_var_production"]);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let document: serde_json::Value = serde_yaml::from_slice(&output.stdout).unwrap();
    assert_eq!(document["kind"], "AIPerfSweep");
    assert_eq!(
        document["spec"]["sweep"],
        serde_json::json!({"type": "scenarios", "runs": [{"name": "base"}]})
    );
    // Init retains authoring; validate resolves defaults and warns when a typed
    // CRD leaf cannot carry the original reference at apply time.
    assert_eq!(document["spec"]["multiRun"]["numRuns"], "${NUM_RUNS:3}");
}

#[test]
fn kube_init_sweep_next_step_accepts_the_generated_cr() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("scaffold.yaml");
    let initialized = output_without_python(&[
        "kube",
        "init",
        "--template",
        "speed_bench_sweep",
        "--output",
        &path.to_string_lossy(),
    ]);
    assert!(initialized.status.success(), "{initialized:?}");
    let stdout = String::from_utf8_lossy(&initialized.stdout);
    assert!(stdout.contains("aiperf kube sweep --config"), "{stdout}");
    let scaffold = fs::read_to_string(&path).unwrap();
    assert!(scaffold.contains("#   aiperf kube sweep --config"));
    let rendered = output_without_python(&[
        "kube",
        "sweep",
        "--config",
        &path.to_string_lossy(),
        "--image",
        "aiperf:test",
        "--namespace",
        "bench-ns",
        "--manifest-dry-run",
    ]);
    assert!(rendered.status.success(), "{rendered:?}");
    let document: serde_json::Value = serde_json::from_slice(&rendered.stdout).unwrap();
    assert_eq!(document["kind"], "AIPerfSweep");
    assert_eq!(document["metadata"]["namespace"], "bench-ns");

    let mut no_sweep: serde_json::Value = serde_yaml::from_str(&scaffold).unwrap();
    no_sweep["spec"].as_object_mut().unwrap().remove("sweep");
    no_sweep["spec"].as_object_mut().unwrap().remove("multiRun");
    fs::write(&path, serde_json::to_vec(&no_sweep).unwrap()).unwrap();
    let rejected = output_without_python(&[
        "kube",
        "sweep",
        "--config",
        &path.to_string_lossy(),
        "--namespace",
        "bench-ns",
        "--manifest-dry-run",
    ]);
    assert_eq!(rejected.status.code(), Some(1), "{rejected:?}");
    let stderr = String::from_utf8_lossy(&rejected.stderr);
    assert!(stderr.contains("AIPerfSweep"), "{stderr}");
    assert!(stderr.contains("kubectl apply -f"), "{stderr}");
}

#[test]
fn pod_backed_results_are_parsed_natively_without_python() {
    let output = output_without_python(&[
        "kube",
        "results",
        "--job-id",
        "direct-results",
        "--namespace",
        "default",
        "--from-pods",
        "--run",
        "1777472025",
    ]);
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    let stderr = String::from_utf8(output.stderr).expect("native error is UTF-8");
    assert!(stderr.contains("--run is not available with direct pod-backed results"));
    assert!(!stderr.contains("python"));
}

/// `config` is a public native command as well as a Kubernetes input source.
/// Keeping this subprocess Python-free catches an accidental fallthrough in
/// the top-level dispatcher before it can hide behind the Python frontend.
#[test]
fn config_validate_materializes_a_config_v2_file_without_python() {
    let directory = tempfile::tempdir().expect("create Config-v2 fixture directory");
    let config = directory.path().join("config.yaml");
    fs::write(
        &config,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: native-model\n  endpoint: {type: chat, url: http://localhost:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n",
    )
    .expect("write Config-v2 fixture");

    let output = output_without_python(&["config", "validate", &config.to_string_lossy()]);
    assert_eq!(output.status.code(), Some(0));
    assert!(output.stderr.is_empty());
    assert!(
        String::from_utf8(output.stdout)
            .expect("native config validation output is UTF-8")
            .contains("Configuration valid:"),
    );
}

#[test]
fn env_var_production_scaffold_is_sweep_and_preserves_validation_diagnostics() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory
        .path()
        .canonicalize()
        .unwrap()
        .join("production.yaml");
    let initialized = output_without_python(&[
        "kube",
        "init",
        "--template",
        "env_var_production",
        "-o",
        path.to_str().unwrap(),
    ]);
    assert_eq!(initialized.status.code(), Some(0), "{initialized:?}");
    // The generated instructions must agree with the artifact they describe:
    // the file declares `multiRun`, so it is emitted as an AIPerfSweep and both
    // the sweep leaf and the GitOps apply route accept that kind.
    let written = String::from_utf8(fs::read(&path).unwrap()).unwrap();
    assert!(
        written.contains("#   aiperf kube sweep --config production.yaml"),
        "the header must name the leaf that accepts a multi-run template: {written}"
    );
    assert!(
        !written.contains("aiperf kube profile --config"),
        "the header must not point a multi-run template at the single-run leaf: {written}"
    );
    assert!(
        written.contains("AIPerfSweep") && written.contains("kubectl apply -f production.yaml"),
        "the header must name the emitted kind and its applicable GitOps route: {written}"
    );
    let next_steps = String::from_utf8_lossy(&initialized.stdout).to_string();
    assert!(
        next_steps.contains("aiperf kube sweep --config")
            && next_steps.contains("kubectl apply -f"),
        "next steps must name the accepting leaf and the GitOps route: {next_steps}"
    );
    let scaffold: serde_json::Value = serde_yaml::from_slice(written.as_bytes()).unwrap();
    assert_eq!(scaffold["kind"], "AIPerfSweep");
    assert_eq!(scaffold["spec"]["multiRun"]["numRuns"], "${NUM_RUNS:3}");
    let validated = output_without_python(&[
        "kube",
        "validate",
        "--files",
        path.to_str().unwrap(),
        "-o",
        "json",
    ]);
    assert_eq!(validated.status.code(), Some(0), "{validated:?}");
    let report: serde_json::Value = serde_json::from_slice(&validated.stdout).unwrap();
    assert_eq!(report[0]["passed"], true);
    assert_eq!(report[0]["errors"], serde_json::json!([]));
    let warnings = report[0]["warnings"].as_array().expect("warning array");
    assert!(
        warnings.iter().any(|warning| {
            let text = warning.as_str().expect("warning text");
            text.contains("spec.randomSeed") && text.contains("apiserver validates it before")
        }),
        "local validation must not claim the unresolved typed CR can be applied: {report}"
    );
    // The current name-bound probe runs before envelope reference resolution;
    // local validity must not imply that this separate bound was checked.
    assert!(
        warnings
            .iter()
            .any(|warning| warning.as_str().is_some_and(|text| text
                .contains("sweep child-name length bound not checked")
                && text.contains("multiRun does not canonicalize"))),
        "retain the disclosed unchecked name-bound limitation: {report}"
    );

    // The default is what makes this locally resolvable. An exported submitter
    // value must not make the same sweep valid without an authored default.
    fs::write(
        &path,
        written.replace("${BENCHMARK_SEED:42}", "${BENCHMARK_SEED}"),
    )
    .unwrap();
    let (code, stdout, stderr) = validate_json(&path, &[("BENCHMARK_SEED", "42")]);
    assert_eq!(code, Some(1), "{stdout}{stderr}");
    let report: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(report[0]["passed"], false);
    assert!(
        report[0]["errors"]
            .to_string()
            .contains("environment reference without a default"),
        "{report}"
    );
}

/// A reference the *first* resolution pass assembles — `${DOLLAR:$}` resolves
/// to `$`, leaving `literal-${INNER}` — is not expanded a second time here:
/// the typed decode reads resolved values as data. But it is not a green
/// document either. `kube profile --config` and `kube generate --operator
/// --config` emit exactly this resolved spec, and the operator re-expands it,
/// so their receiver-divergence gate refuses it; `kube validate` is their
/// documented preflight and must reach the same verdict instead of reporting
/// `passed: true` for a document every submission path rejects.
#[test]
fn native_job_validation_refuses_a_reference_assembled_by_the_first_pass() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory
        .path()
        .canonicalize()
        .unwrap()
        .join("literal-model.yaml");
    fs::write(
        &path,
        "apiVersion: aiperf.nvidia.com/v1alpha1\nkind: AIPerfJob\nmetadata: {name: literal-model}\nspec:\n  image: aiperf:test\n  schemaVersion: '2.0'\n  benchmark:\n    model: 'literal-${DOLLAR:$}{INNER}'\n    endpoint: {url: http://localhost:8000}\n    dataset: {prompts: {isl: 8, osl: 4}}\n    phases: {type: concurrency, concurrency: 1, requests: 1}\n",
    )
    .unwrap();
    // The fixed point re-expands under operator isolation, so a name present
    // in this process's environment cannot hide the divergence.
    let output = output_without_python(&[
        "kube",
        "validate",
        "--files",
        path.to_str().unwrap(),
        "-o",
        "json",
    ]);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report[0]["passed"], false);
    let errors = report[0]["errors"].to_string();
    assert!(
        errors.contains("would not reproduce this benchmark"),
        "{errors}"
    );
    assert!(
        !errors.contains("INNER"),
        "the tenant-authored variable name is not echoed: {errors}"
    );
}

#[test]
fn native_validate_rechecks_defaulted_wide_seeds_for_jobs_and_sweeps() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().canonicalize().unwrap().join("seed.yaml");
    for kind in ["AIPerfJob", "AIPerfSweep"] {
        for (seed, status) in [("${SEED:42}", 0), ("${SEED:18446744073709551615}", 1)] {
            let mut spec = serde_json::json!({
                "schemaVersion": "2.0", "image": "aiperf:test", "randomSeed": seed,
                "benchmark": {
                    "model": "m", "endpoint": {"url": "http://localhost:8000"},
                    "dataset": {"prompts": {"isl": 8, "osl": 4}},
                    "phases": {"type": "concurrency", "concurrency": 1, "requests": 1},
                },
            });
            if kind == "AIPerfSweep" {
                spec["sweep"] = serde_json::json!({"type": "grid", "parameters": {"phases.profiling.concurrency": [1]}});
            }
            fs::write(
                &path,
                serde_json::json!({
                    "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": kind,
                    "metadata": {"name": "resolved-seed"}, "spec": spec,
                })
                .to_string(),
            )
            .unwrap();
            let output = output_without_python(&[
                "kube",
                "validate",
                "--files",
                path.to_str().unwrap(),
                "-o",
                "json",
            ]);
            assert_eq!(
                output.status.code(),
                Some(status),
                "{kind} {seed}: {output:?}"
            );
            let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
            assert_eq!(report[0]["passed"], status == 0);
            if status == 1 {
                assert!(
                    report[0]["errors"].to_string().contains("signed 64-bit"),
                    "{report}"
                );
            }
        }
    }
}

/// A **literal** wide integer in a bare config: the sweep shape has no leaf
/// that accepts it (`parse_kube_sweep_envelope` applies the same guard, and a
/// sweep has no direct-mode flag at all), so validation refuses it like
/// `kube sweep --config` does. The single-run shape does have one direct-mode
/// consumer whose native engine carries the value exactly, so validation
/// reports the split instead of a clean pass the operator path contradicts.
#[test]
fn native_validate_refuses_a_bare_sweep_wide_literal_and_labels_a_bare_job_one() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory
        .path()
        .canonicalize()
        .unwrap()
        .join("bare-wide.yaml");
    let body = |kind: &str| {
        let sweep = if kind == "AIPerfSweep" {
            "sweep:\n  type: grid\n  parameters: {phases.profiling.concurrency: [1]}\n"
        } else {
            ""
        };
        format!(
            "schemaVersion: '2.0'\nrandomSeed: 18446744073709551615\nbenchmark:\n  model: m\n  endpoint: {{url: http://localhost:8000}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n{sweep}"
        )
    };
    for (kind, status) in [("AIPerfSweep", 1u8), ("AIPerfJob", 0)] {
        fs::write(&path, body(kind)).unwrap();
        let output = output_without_python(&[
            "kube",
            "validate",
            "--files",
            path.to_str().unwrap(),
            "-o",
            "json",
        ]);
        assert_eq!(
            output.status.code(),
            Some(i32::from(status)),
            "{kind}: {output:?}"
        );
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(report[0]["passed"], status == 0, "{kind}: {report}");
        if status == 1 {
            assert!(
                report[0]["errors"].to_string().contains("signed 64-bit"),
                "{kind}: {report}"
            );
        } else {
            let warnings = report[0]["warnings"].to_string();
            assert!(
                warnings.contains("valid only for direct mode"),
                "a bare job wide literal is labelled, not silently green: {report}"
            );
        }
    }
}

/// A native regression in `kube init` would otherwise be easy to hide behind
/// the Python template library.  This proves the binary emits a usable CR
/// shell from its compiled-in template data while Python is unavailable.
#[test]
fn kube_init_lists_searches_and_writes_nonminimal_templates_offline() {
    let output = output_without_python(&["kube", "init", "--list"]);
    assert!(output.status.success(), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stdout).starts_with("Getting Started\n"));
    let output = output_without_python(&[
        "kube",
        "init",
        "--list",
        "--category",
        "load testing",
        "--verbose",
    ]);
    assert!(output.status.success(), "{output:?}");
    let listing = String::from_utf8(output.stdout).unwrap();
    assert!(
        listing.contains("goodput_slo") && listing.contains("difficulty:"),
        "{listing}"
    );
    assert!(!listing.contains("  minimal  "));
    let output = output_without_python(&["kube", "init", "--search", "goodput", "-v"]);
    assert!(output.status.success(), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stdout).contains("goodput_slo"));
    // `kube init --search` and `config init --search` share one matching rule:
    // each `# tags:` / `# features:` *element* matches, so a query spanning a
    // separator matches neither surface, and a tag-only query matches both.
    let output = output_without_python(&["kube", "init", "--search", "o, s"]);
    assert!(output.status.success(), "{output:?}");
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("No templates match"),
        "{output:?}"
    );
    let output = output_without_python(&["kube", "init", "--search", "load-balancing"]);
    assert!(output.status.success(), "{output:?}");
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("multi_url_load_balancing"),
        "{output:?}"
    );
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("nested/benchmark.yaml");
    let output = output_without_python(&[
        "kube",
        "init",
        "-t",
        "goodput_slo",
        "--model",
        "overridden",
        "--url",
        "http://example.test:8000",
        "-o",
        path.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "{output:?}");
    let bytes = fs::read(&path).unwrap();
    let content = String::from_utf8_lossy(&bytes);
    assert!(
        content.contains("# AIPerf Kubernetes Benchmark")
            && content.contains("# === Deployment Options ===")
            && content.contains("# Warmup"),
        "{content}"
    );
    let document: serde_json::Value = serde_yaml::from_slice(&bytes).unwrap();
    assert_eq!(document["kind"], "AIPerfJob");
    assert_eq!(document["spec"]["benchmark"]["model"], "overridden");
    assert_eq!(
        document["spec"]["benchmark"]["endpoint"]["url"],
        "http://example.test:8000"
    );
    assert!(document["spec"]["benchmark"]["slos"].is_object());
}

#[cfg(unix)]
#[test]
fn kube_init_allows_user_selected_directory_aliases() {
    let directory = tempfile::tempdir().unwrap();
    let real = directory.path().join("real");
    fs::create_dir(&real).unwrap();
    let alias = directory.path().join("alias");
    std::os::unix::fs::symlink(&real, &alias).unwrap();
    let path = alias.join("benchmark.yaml");
    let output = output_without_python(&["kube", "init", "-o", path.to_str().unwrap()]);
    assert!(output.status.success(), "{output:?}");
    assert!(real.join("benchmark.yaml").is_file());
}

#[test]
fn init_emits_a_minimal_aiperf_job_without_python() {
    let output = output_without_python(&["kube", "init"]);
    assert_eq!(output.status.code(), Some(0));
    assert!(output.stderr.is_empty());

    let document: serde_json::Value = serde_yaml::from_slice(&output.stdout)
        .expect("native kube init stdout is one YAML document");
    assert_eq!(document["apiVersion"], "aiperf.nvidia.com/v1alpha1");
    assert_eq!(document["kind"], "AIPerfJob");
    assert_eq!(document["metadata"]["name"], "my-benchmark");
    assert_eq!(
        document["spec"]["benchmark"]["model"],
        "meta-llama/Llama-3.1-8B-Instruct"
    );
    assert_eq!(
        document["spec"]["benchmark"]["endpoint"]["url"],
        "http://localhost:8000"
    );
}

/// This catches a source-specific override path: the authored template has
/// `spec.benchmark.model` and `spec.benchmark.endpoint.url`, not a second
/// Kubernetes-specific benchmark shape.
#[test]
fn init_applies_model_and_url_to_the_embedded_config_without_python() {
    let output = output_without_python(&[
        "kube",
        "init",
        "--job-name",
        "nightly-llama",
        "--model",
        "nvidia/Llama-4",
        "--url",
        "http://llm.example.test:8000",
    ]);
    assert_eq!(output.status.code(), Some(0));
    assert!(output.stderr.is_empty());

    let document: serde_json::Value = serde_yaml::from_slice(&output.stdout)
        .expect("native kube init stdout is one YAML document");
    assert_eq!(document["metadata"]["name"], "nightly-llama");
    assert_eq!(document["spec"]["benchmark"]["model"], "nvidia/Llama-4");
    assert_eq!(
        document["spec"]["benchmark"]["endpoint"]["url"],
        "http://llm.example.test:8000"
    );
}

/// `kube init` must not emit a manifest that its own validator or the
/// documented direct-mode journey immediately refuses. The tightest downstream
/// bound is direct mode's 35-character job_id cap, which also satisfies the
/// operator validator's controller-hostname first label.
#[test]
fn kube_init_job_name_matches_the_downstream_derived_name_contract() {
    let directory = tempfile::tempdir().unwrap();
    for (name_len, expected) in [(35, true), (36, false)] {
        let name = "a".repeat(name_len);
        let output = output_without_python(&["kube", "init", "--job-name", name.as_str()]);
        assert_eq!(
            output.status.code(),
            Some(if expected { 0 } else { 2 }),
            "name len {name_len}: {output:?}"
        );
        if expected {
            let manifest = directory.path().join(format!("init-{name_len}.yaml"));
            fs::write(&manifest, &output.stdout).unwrap();
            let validated = output_without_python(&[
                "kube",
                "validate",
                "--files",
                manifest.to_str().unwrap(),
                "-o",
                "json",
            ]);
            assert_eq!(
                validated.status.code(),
                Some(0),
                "the generated manifest must cross the validation boundary: {validated:?}"
            );
        }
    }
}

/// Keep seed probes on their requested producer even on a workstation with
/// Config-v2 overlays exported. The conflicting reference value also proves
/// when isolated defaults rather than the submitter environment are used.
fn seed_manifest_output(args: &[&str]) -> Output {
    let empty_path = tempfile::tempdir().unwrap();
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    for (key, _) in std::env::vars_os() {
        if key
            .to_string_lossy()
            .to_ascii_uppercase()
            .starts_with("AIPERF_")
        {
            command.env_remove(key);
        }
    }
    command
        .args(args)
        .env_remove("PYTHONPATH")
        .env("PATH", empty_path.path())
        .env("BENCHMARK_SEED", "99")
        .output()
        .unwrap()
}

#[test]
fn operator_seed_manifest_producers_cover_absence_aliases_and_isolated_defaults() {
    let temporary = tempfile::tempdir().unwrap();
    let directory = temporary.path().canonicalize().unwrap();
    let config = directory.join("seed.yaml");
    for (seed, expected) in [
        ("", None),
        ("randomSeed: null\n", None),
        ("random_seed: null\n", None),
        ("randomSeed: ${BENCHMARK_SEED:42}\n", Some(42)),
        ("random_seed: ${BENCHMARK_SEED:42}\n", Some(42)),
    ] {
        for (leaf, extra, encoded, sweep) in [
            ("profile", vec!["--manifest-dry-run"], false, false),
            (
                "profile",
                vec!["--manifest-dry-run", "--total-workers", "2"],
                true,
                false,
            ),
            ("generate", vec!["--operator"], false, false),
            ("sweep", vec!["--manifest-dry-run"], false, true),
            ("generate", vec!["--operator"], false, true),
        ] {
            let multi_run = if sweep {
                "multiRun: {numRuns: 2}\n"
            } else {
                ""
            };
            fs::write(
                &config,
                format!(
                    "schemaVersion: '2.0'\n{seed}{multi_run}benchmark:\n  model: m\n  endpoint: {{url: http://127.0.0.1:8000}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n"
                ),
            )
            .unwrap();
            let mut args = vec![
                "kube",
                leaf,
                "--config",
                config.to_str().unwrap(),
                "--image",
                "x",
                "--namespace",
                "bench",
            ];
            args.extend(extra);
            let output = seed_manifest_output(&args);
            assert!(
                output.status.success(),
                "{args:?}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let document: serde_json::Value = serde_yaml::from_slice(&output.stdout).unwrap();
            assert_eq!(
                document["kind"],
                if sweep { "AIPerfSweep" } else { "AIPerfJob" }
            );
            assert!(document["spec"].get("random_seed").is_none(), "{document}");
            let expected = if encoded && expected.is_some() {
                Some(99)
            } else {
                expected
            };
            match expected {
                Some(seed) => assert_eq!(document["spec"]["randomSeed"], seed, "{args:?}"),
                None => assert!(
                    document["spec"].get("randomSeed").is_none(),
                    "{args:?}: {document}"
                ),
            }
            if !encoded && !sweep && expected.is_some() {
                // The seed was resolved to its isolated default (42, not the
                // submitter's 99) by the shared envelope resolver before
                // emission, so there is no unresolved reference left to warn
                // about: the emitted integer is the whole contract.
                assert!(
                    !String::from_utf8_lossy(&output.stderr)
                        .contains("authored defaults, not the submitter environment"),
                    "{args:?}: a resolved seed must not be warned about"
                );
            }
        }
    }
}

/// The AIPerfJob CRD declares `spec.randomSeed` as `type: integer`. The shared
/// resolver already turns an environment reference into an integer, so numeric
/// strings and Jinja seeds specifically prove the producer emits the
/// materialized run's seed instead of forwarding the authored scalar.
#[test]
fn profile_manifest_dry_run_canonicalizes_random_seed_types() {
    let directory = tempfile::tempdir().expect("create config directory");
    // Canonicalize so macOS's symlinked `/var` does not trip the
    // symlinked-component walk in the config/validation read seams.
    let directory = directory
        .path()
        .canonicalize()
        .expect("canonicalize tempdir");
    let config = directory.join("seed.yaml");
    for (label, seed) in [
        ("environment", "randomSeed: ${BENCHMARK_SEED:42}"),
        ("numeric string", "randomSeed: '42'"),
        ("Jinja", "variables: {seed: 42}\nrandomSeed: '{{ seed }}'"),
    ] {
        fs::write(
            &config,
            format!(
                "schemaVersion: '2.0'\n{seed}\nbenchmark:\n  model: m\n  endpoint: {{url: http://127.0.0.1:8000}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n"
            ),
        )
        .expect("write Config-v2 document");

        let output = seed_manifest_output(&[
            "kube",
            "profile",
            "--config",
            config.to_str().unwrap(),
            "--manifest-dry-run",
            "--image",
            "x",
            "--namespace",
            "bench",
        ]);
        assert_eq!(
            output.status.code(),
            Some(0),
            "{label}, stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let document: serde_json::Value =
            serde_json::from_slice(&output.stdout).expect("manifest preview is JSON");
        assert_eq!(
            document["spec"]["randomSeed"],
            serde_json::json!(42),
            "{label}: emitted spec.randomSeed must be the materialized integer: {document}"
        );

        // The tool's own preflight must accept the manifest it just emitted.
        let manifest = directory.join("emitted.json");
        fs::write(&manifest, &output.stdout).expect("write emitted manifest");
        let validated = output_without_python(&["kube", "validate", manifest.to_str().unwrap()]);
        assert_eq!(
            validated.status.code(),
            Some(0),
            "{label}: emitted manifest must pass kube validate; stdout: {} stderr: {}",
            String::from_utf8_lossy(&validated.stdout),
            String::from_utf8_lossy(&validated.stderr)
        );
    }
}

/// Author `seed` (a complete envelope line, or empty) into a sweep-shaped
/// Config-v2 document and run one sweep producer over it.
fn sweep_seed_producer(seed: &str, leaf: &str, extra: &[&str]) -> Output {
    let temporary = tempfile::tempdir().expect("create config directory");
    let directory = temporary
        .path()
        .canonicalize()
        .expect("canonicalize tempdir");
    let config = directory.join("seed.yaml");
    fs::write(
        &config,
        format!(
            "schemaVersion: '2.0'\n{seed}multiRun: {{numRuns: 2}}\nbenchmark:\n  model: m\n  endpoint: {{url: http://127.0.0.1:8000}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n"
        ),
    )
    .expect("write Config-v2 document");
    let mut args = vec![
        "kube",
        leaf,
        "--config",
        config.to_str().unwrap(),
        "--image",
        "x",
        "--namespace",
        "bench",
    ];
    args.extend(extra);
    let output = seed_manifest_output(&args);
    if output.status.success() {
        // Both sweep producers must emit a CR the tool's own admission
        // preflight accepts, not merely a document with the expected field.
        let manifest = directory.join("emitted.yaml");
        fs::write(&manifest, &output.stdout).expect("write emitted AIPerfSweep");
        let validated = output_without_python(&["kube", "validate", manifest.to_str().unwrap()]);
        assert!(
            validated.status.success(),
            "{leaf}: emitted AIPerfSweep must pass kube validate; stdout: {} stderr: {}",
            String::from_utf8_lossy(&validated.stdout),
            String::from_utf8_lossy(&validated.stderr)
        );
    }
    output
}

/// The AIPerfSweep CRD advertises only `spec.randomSeed` (`type: integer`).
/// Both sweep producers canonicalize the alias and every scalar shape admitted
/// by the shared lax integer decoder, then pass their own admission preflight.
#[test]
fn sweep_producers_canonicalize_lax_integer_seeds() {
    for (leaf, extra) in [
        ("sweep", vec!["--manifest-dry-run"]),
        ("generate", vec!["--operator"]),
    ] {
        for (seed, expected) in [
            ("random_seed: 19\n", 19),
            ("randomSeed: 19.0\n", 19),
            ("randomSeed: true\n", 1),
            ("randomSeed: '19'\n", 19),
        ] {
            let output = sweep_seed_producer(seed, leaf, &extra);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(output.status.success(), "{leaf} {seed}: {stderr}");
            let document: serde_json::Value = serde_yaml::from_slice(&output.stdout).unwrap();
            assert_eq!(document["kind"], "AIPerfSweep", "{leaf}: {document}");
            assert_eq!(
                document["spec"]["randomSeed"], expected,
                "{leaf} {seed}: {document}"
            );
            assert!(
                document["spec"].get("random_seed").is_none(),
                "{leaf}: {document}"
            );
        }
    }
}

/// The published Config-v2 schema admits a Jinja `randomSeed`
/// (`x-jinja2-supported`), and the materializer renders it per coordinate. The
/// emitted CR is an integer leaf, so the seed must be rendered in the
/// document's base variable context rather than forwarded as template text —
/// which `kube validate` and the apiserver both reject.
#[test]
fn sweep_producers_render_a_jinja_random_seed_expression() {
    let output = sweep_seed_producer(
        "variables: {seed: 7}\nrandomSeed: '{{ seed }}'\n",
        "sweep",
        &["--manifest-dry-run"],
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "stderr: {stderr}");
    let document: serde_json::Value = serde_yaml::from_slice(&output.stdout).unwrap();
    assert_eq!(document["spec"]["randomSeed"], 7, "{document}");
}

/// The seed renders in the document's base context, not a reduced fragment:
/// `benchmark.*` is flattened to top-level template names there, exactly as
/// the materializer's own renderer does for every static coordinate. A seed
/// naming a benchmark field must therefore resolve instead of refusing with
/// `'phases' is undefined` after the coordinates materialized.
#[test]
fn sweep_producers_render_a_seed_from_the_benchmark_context() {
    let output = sweep_seed_producer(
        "randomSeed: '{{ phases.requests }}'\n",
        "sweep",
        &["--manifest-dry-run"],
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "stderr: {stderr}");
    let document: serde_json::Value = serde_yaml::from_slice(&output.stdout).unwrap();
    assert_eq!(document["spec"]["randomSeed"], 1, "{document}");
}

/// The materializer substitutes `${VAR}` across the whole document before it
/// renders, so a `randomSeed` that names a variable whose value is an
/// environment reference resolves to the isolated authored default — never to
/// the unsubstituted `${SEED_VAR:7}` text the reduced fragment used to render.
#[test]
fn sweep_producers_render_a_seed_naming_an_environment_variable() {
    let output = sweep_seed_producer(
        "variables: {seed: '${SEED_VAR:7}'}\nrandomSeed: '{{ seed }}'\n",
        "sweep",
        &["--manifest-dry-run"],
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "stderr: {stderr}");
    let document: serde_json::Value = serde_yaml::from_slice(&output.stdout).unwrap();
    assert_eq!(document["spec"]["randomSeed"], 7, "{document}");
}

/// The authored-tree wide-integer guard sees `${BENCHMARK_SEED:<wide>}` as a
/// string; only the resolved integer is out of domain, and the apiserver
/// decodes integers as i64. The assembled sweep must therefore be rechecked,
/// exactly as both job producers already recheck theirs.
#[test]
fn sweep_producers_reject_a_resolved_seed_beyond_the_signed_domain() {
    let output = sweep_seed_producer(
        "randomSeed: ${BENCHMARK_SEED:9223372036854775808}\n",
        "sweep",
        &["--manifest-dry-run"],
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "wide seed: {stderr}");
    assert!(
        stderr.contains("beyond the signed 64-bit integer domain"),
        "the refusal must name the signed 64-bit boundary: {stderr}"
    );
}

/// The spec promises that an isolated `${VAR}` without a default fails closed.
/// `BENCHMARK_SEED` is exported into the producer's environment here, so a
/// producer that read the submitter environment would resolve it and emit a
/// manifest; the sweep and sweep-routed generation must refuse instead.
#[test]
fn sweep_producers_fail_closed_on_a_defaultless_seed_reference() {
    for (leaf, extra) in [
        ("sweep", vec!["--manifest-dry-run"]),
        ("generate", vec!["--operator"]),
    ] {
        let output = sweep_seed_producer("randomSeed: ${BENCHMARK_SEED}\n", leaf, &extra);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{leaf}: {stderr}");
        assert!(stderr.contains("without a default"), "{leaf}: {stderr}");
    }
}

#[test]
fn validate_json_reports_each_file_without_python() {
    let directory = tempfile::tempdir().expect("create validation fixtures");
    let valid = directory.path().join("valid.yaml");
    let invalid = directory.path().join("invalid.yaml");
    fs::write(
        &valid,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata:
  name: native-validate
spec:
  schemaVersion: '2.0'
  benchmark:
    model: native-model
    endpoint: {urls: [http://server:8000]}
    dataset: {prompts: {isl: 8, osl: 4}}
    phases: {type: concurrency, concurrency: 1, requests: 1}
"#,
    )
    .expect("write valid CR");
    fs::write(
        &invalid,
        r#"kind: AIPerfJob
metadata:
  name: missing-api-version
spec:
  benchmark:
    model: native-model
    endpoint: {urls: [http://server:8000]}
"#,
    )
    .expect("write invalid CR");

    let output = output_without_python(&[
        "kube",
        "validate",
        "--files",
        &valid.to_string_lossy(),
        &invalid.to_string_lossy(),
        "--output",
        "json",
    ]);
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stderr.is_empty());

    let report: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("native JSON validation report");
    let results = report.as_array().expect("one result per input file");
    assert_eq!(results.len(), 2);
    assert_eq!(results[0]["passed"], true);
    assert_eq!(results[1]["passed"], false);
    assert!(
        results[1]["errors"]
            .as_array()
            .expect("invalid result errors")
            .iter()
            .any(|error| error
                .as_str()
                .is_some_and(|text| text.contains("apiVersion")))
    );
}

#[test]
fn validate_strict_promotes_unknown_spec_field_without_python() {
    let directory = tempfile::tempdir().expect("create strict validation fixture");
    let fixture = directory.path().join("unknown-deployment-field.yaml");
    fs::write(
        &fixture,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata:
  name: strict-unknown
spec:
  schemaVersion: '2.0'
  benchmark:
    model: native-model
    endpoint: {urls: [http://server:8000]}
    dataset: {prompts: {isl: 8, osl: 4}}
    phases: {type: concurrency, concurrency: 1, requests: 1}
  unknownDeploymentPolicy: true
"#,
    )
    .expect("write strict validation fixture");

    let lax = output_without_python(&[
        "kube",
        "validate",
        "--files",
        &fixture.to_string_lossy(),
        "--output",
        "json",
    ]);
    assert_eq!(lax.status.code(), Some(0));
    let lax_report: serde_json::Value = serde_json::from_slice(&lax.stdout).expect("lax JSON");
    assert_eq!(lax_report[0]["passed"], true);
    assert!(
        lax_report[0]["warnings"]
            .as_array()
            .expect("lax warnings")
            .iter()
            .any(|warning| warning
                .as_str()
                .is_some_and(|text| text.contains("unknownDeploymentPolicy")))
    );

    let strict = output_without_python(&[
        "kube",
        "validate",
        "--files",
        &fixture.to_string_lossy(),
        "--strict",
        "--output",
        "json",
    ]);
    assert_eq!(strict.status.code(), Some(1));
    let strict_report: serde_json::Value =
        serde_json::from_slice(&strict.stdout).expect("strict JSON");
    assert_eq!(strict_report[0]["passed"], false);
    assert!(
        strict_report[0]["errors"]
            .as_array()
            .expect("strict errors")
            .iter()
            .any(|error| error
                .as_str()
                .is_some_and(|text| text.contains("unknownDeploymentPolicy")))
    );
}

/// `kube validate` is the documented preflight for `kube profile` and
/// `kube generate` (`docs/kubernetes/validate.md`: "Validate YAML before
/// `kubectl apply` or `aiperf kube profile`"), and it requires
/// credential-bearing endpoint fields to be Secret-backed. Those leaves
/// redact a literal credential to an unresolved marker and then refuse it;
/// validation only saw the literal as resolved and reported PASS, so the
/// preflight blessed a CR the very next command rejects.
#[test]
fn validate_refuses_a_literal_endpoint_credential_like_profile_does() {
    const SECRET: &str = "sk-live-supersecret-value";
    let directory = tempfile::tempdir().expect("create credential fixture");
    let fixture = directory.path().join("literal-api-key.yaml");
    fs::write(
        &fixture,
        format!(
            r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata:
  name: literal-credential
spec:
  schemaVersion: '2.0'
  benchmark:
    model: native-model
    endpoint:
      urls: [http://server:8000]
      apiKey: "{SECRET}"
    dataset: {{prompts: {{isl: 8, osl: 4}}}}
    phases: {{type: concurrency, concurrency: 1, requests: 1}}
"#
        ),
    )
    .expect("write credential CR");

    let output = output_without_python(&[
        "kube",
        "validate",
        "--files",
        &fixture.to_string_lossy(),
        "--output",
        "json",
    ]);
    let stdout = String::from_utf8(output.stdout).expect("validation stdout is UTF-8");
    let stderr = String::from_utf8(output.stderr).expect("validation stderr is UTF-8");
    assert!(
        !stdout.contains(SECRET) && !stderr.contains(SECRET),
        "validation must never echo the credential: {stdout}{stderr}"
    );
    assert_eq!(
        output.status.code(),
        Some(1),
        "a literal endpoint credential must fail validation: {stdout}"
    );
    let report: serde_json::Value = serde_json::from_str(&stdout).expect("validation JSON");
    assert_eq!(report[0]["passed"], false);
    assert!(
        report[0]["errors"]
            .as_array()
            .expect("validation errors")
            .iter()
            .any(|error| error
                .as_str()
                .is_some_and(|text| text.contains("AIPERF_INJECTED_API_KEY"))),
        "the refusal must name the Secret-backed transport: {stdout}"
    );
}

/// The bare-config arm — the shape `aiperf kube profile --config` and
/// `aiperf kube sweep --config` consume — shows the same split: `kube
/// validate` reported PASS for a literal credential that
/// `kube profile --manifest-dry-run --operator --config` refuses.
///
/// Deliberately not a `sweep:` document: a sweep-kind bare config stays
/// envelope-only validated. Its credential transport is decided separately, on the base
/// `spec.benchmark` alone (no sweep planner, no coordinate draw). A base that
/// depends on a sweep coordinate cannot materialize there, so that check is
/// reported as unchecked — a warning, never a clean pass — and an isolated
/// `${VAR}` reference is refused. This fixture covers the job arm only.
#[test]
fn validate_refuses_a_literal_credential_in_a_bare_config() {
    const SECRET: &str = "sk-live-supersecret-value";
    let directory = tempfile::tempdir().expect("create bare config fixture");
    let fixture = directory.path().join("bare-config.yaml");
    fs::write(
        &fixture,
        format!(
            r#"schemaVersion: "2.0"
benchmark:
  model: native-model
  endpoint: {{url: http://server:8000, apiKey: "{SECRET}"}}
  dataset: {{prompts: {{isl: 8, osl: 4}}}}
  phases: {{type: concurrency, concurrency: 1, requests: 1}}
"#
        ),
    )
    .expect("write bare config fixture");

    let output = output_without_python(&[
        "kube",
        "validate",
        "--files",
        &fixture.to_string_lossy(),
        "--output",
        "json",
    ]);
    let stdout = String::from_utf8(output.stdout).expect("validation stdout is UTF-8");
    let stderr = String::from_utf8(output.stderr).expect("validation stderr is UTF-8");
    assert!(
        !stdout.contains(SECRET) && !stderr.contains(SECRET),
        "validation must never echo the credential: {stdout}{stderr}"
    );
    assert_eq!(
        output.status.code(),
        Some(1),
        "a literal endpoint credential must fail validation: {stdout}"
    );
    let report: serde_json::Value = serde_json::from_str(&stdout).expect("validation JSON");
    assert_eq!(report[0]["passed"], false);
    assert!(
        report[0]["errors"]
            .as_array()
            .expect("validation errors")
            .iter()
            .any(|error| error
                .as_str()
                .is_some_and(|text| text.contains("AIPERF_INJECTED_API_KEY"))),
        "the refusal must name the Secret-backed transport: {stdout}"
    );
}

/// Like [`output_without_python`], with extra environment variables set on the
/// child. Used to prove `kube validate` does not resolve a Config-v2 `${VAR}`
/// reference from the submitter's environment: its consumers are cluster-bound
/// and isolate, so a reference the local shell happens to satisfy must not
/// validate clean.
fn output_without_python_env(args: &[&str], envs: &[(&str, &str)]) -> Output {
    let empty_path = tempfile::tempdir().expect("create empty PATH directory");
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args(args)
        .env_remove("PYTHONPATH")
        .env_remove("AIPERF_PYTHON")
        .env("PATH", empty_path.path());
    scrub_ambient_aiperf_env(&mut command);
    for (key, value) in envs {
        command.env(key, value);
    }
    command.output().expect("run native aiperf binary")
}

/// Run `kube validate --output json` on one fixture and return
/// `(exit code, stdout, stderr)`.
fn validate_json(
    fixture: &std::path::Path,
    envs: &[(&str, &str)],
) -> (Option<i32>, String, String) {
    let output = output_without_python_env(
        &[
            "kube",
            "validate",
            "--files",
            &fixture.to_string_lossy(),
            "--output",
            "json",
        ],
        envs,
    );
    (
        output.status.code(),
        String::from_utf8(output.stdout).expect("validation stdout is UTF-8"),
        String::from_utf8(output.stderr).expect("validation stderr is UTF-8"),
    )
}

/// Assert a validation run refused, named the Secret-backed transport, and
/// never echoed the credential.
fn assert_refused_naming_transport(
    (code, stdout, stderr): (Option<i32>, String, String),
    secret: &str,
    transport: &str,
) {
    assert!(
        !stdout.contains(secret) && !stderr.contains(secret),
        "validation must never echo the credential: {stdout}{stderr}"
    );
    assert_eq!(
        code,
        Some(1),
        "the credential must fail validation: {stdout}{stderr}"
    );
    let report: serde_json::Value = serde_json::from_str(&stdout).expect("validation JSON");
    assert_eq!(report[0]["passed"], false);
    assert!(
        report[0]["errors"]
            .as_array()
            .expect("validation errors")
            .iter()
            .any(|error| error.as_str().is_some_and(|text| text.contains(transport))),
        "the refusal must name {transport}: {stdout}"
    );
}

/// Assert a validation run passed.
fn assert_passed((code, stdout, stderr): (Option<i32>, String, String)) {
    assert_eq!(code, Some(0), "validation must pass: {stdout}{stderr}");
    let report: serde_json::Value = serde_json::from_str(&stdout).expect("validation JSON");
    assert_eq!(report[0]["passed"], true, "{stdout}");
}

/// `${VAR:literal-default}` is not a reference: the operator resolves the
/// authored default, so the resolved run carries a literal and `kube profile`
/// / `kube generate` redact it and refuse it. `kube validate` skipped it as a
/// "reference" and passed — the same preflight lie, a different spelling.
#[test]
fn validate_refuses_a_literal_default_reference_credential() {
    const SECRET: &str = "sk-live-xyz";
    let directory = tempfile::tempdir().expect("create credential fixture");
    let fixture = directory.path().join("literal-default.yaml");
    fs::write(
        &fixture,
        format!(
            r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata:
  name: literal-default-credential
spec:
  schemaVersion: '2.0'
  benchmark:
    model: native-model
    endpoint:
      urls: [http://server:8000]
      apiKey: "${{OPENAI_API_KEY:{SECRET}}}"
    dataset: {{prompts: {{isl: 8, osl: 4}}}}
    phases: {{type: concurrency, concurrency: 1, requests: 1}}
"#
        ),
    )
    .expect("write credential CR");

    assert_refused_naming_transport(
        validate_json(&fixture, &[]),
        SECRET,
        "AIPERF_INJECTED_API_KEY",
    );
}

/// A `${VAR}` reference in a bare config is resolved under isolation and
/// fails closed with `IsolatedConfigV2EnvironmentReference`, matching
/// `kube profile --config`, even with the variable exported.
#[test]
fn validate_refuses_a_client_environment_reference_in_a_bare_config() {
    const SECRET: &str = "sk-live-supersecret-value";
    let directory = tempfile::tempdir().expect("create bare config fixture");
    let fixture = directory.path().join("bare-env-reference.yaml");
    fs::write(
        &fixture,
        r#"schemaVersion: "2.0"
benchmark:
  model: native-model
  endpoint: {url: http://server:8000, apiKey: "${OPENAI_API_KEY}"}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, concurrency: 1, requests: 1}
"#,
    )
    .expect("write bare config fixture");

    let (code, stdout, stderr) = validate_json(&fixture, &[("OPENAI_API_KEY", SECRET)]);
    assert!(
        !stdout.contains(SECRET) && !stderr.contains(SECRET),
        "validation must never echo the credential: {stdout}{stderr}"
    );
    assert_eq!(
        code,
        Some(1),
        "a client-environment reference must fail validation like profile does: {stdout}{stderr}"
    );
    let report: serde_json::Value = serde_json::from_str(&stdout).expect("validation JSON");
    assert_eq!(report[0]["passed"], false);
}

/// Reach validate_file's production isolation flag without a credential refusal
/// masking it. Child-only environment setup cannot latch parent-process isolation.
/// Non-Unix platforms fail closed on the secure no-follow file read, so this
/// file-backed control is Unix-only.
#[cfg(unix)]
#[test]
fn validate_isolates_an_exported_model_reference_in_a_secret_backed_job() {
    const MODEL: &str = "client-model-override";
    let directory = tempfile::tempdir().expect("create isolation fixture");
    let fixture = directory.path().join("job-model-reference.yaml");
    let source = r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata:
  name: isolated-model-reference
spec:
  schemaVersion: '2.0'
  podTemplate:
    env:
      - name: AIPERF_Z470_MODEL
        valueFrom:
          secretKeyRef: {name: model-config, key: model}
      - name: OPENAI_API_KEY
        valueFrom:
          secretKeyRef: {name: endpoint-credentials, key: api-key}
  benchmark:
    model: "${AIPERF_Z470_MODEL}"
    endpoint:
      urls: [http://server:8000]
      apiKey: "<redacted>"
    dataset: {prompts: {isl: 8, osl: 4}}
    phases: {type: concurrency, concurrency: 1, requests: 1}
"#;
    fs::write(&fixture, source).expect("write isolated job");
    let (code, stdout, stderr) = validate_json(&fixture, &[("AIPERF_Z470_MODEL", MODEL)]);
    assert_eq!(code, Some(1), "{stdout}{stderr}");
    let report: serde_json::Value = serde_json::from_str(&stdout).expect("validation JSON");
    assert_eq!(report[0]["passed"], false, "{stdout}");
    assert!(
        report[0]["errors"]
            .as_array()
            .expect("validation errors")
            .iter()
            .any(|error| error
                .as_str()
                .is_some_and(|text| text.contains("environment reference without a default"))),
        "the production isolation refusal must win: {stdout}{stderr}"
    );
    assert!(!stdout.contains(MODEL) && !stderr.contains(MODEL));

    // The identical Secret-backed CR with a literal model must pass. Therefore
    // credential transport, envelope checks and unrelated validation cannot
    // provide the negative case's refusal when its isolation flag is removed.
    fs::write(&fixture, source.replace("${AIPERF_Z470_MODEL}", MODEL))
        .expect("write literal model control");
    assert_passed(validate_json(&fixture, &[("AIPERF_Z470_MODEL", MODEL)]));
}

/// The file-backed validation leaf checks retained variables before base
/// materialization and refuses recognizable credentials without echoing values.
#[cfg(unix)]
#[test]
fn validate_refuses_credentials_in_retained_sweep_variables() {
    const SECRET: &str = "retained-variable-validate-canary";
    let directory = tempfile::tempdir().expect("create retained-variable fixture");
    let fixture = directory.path().join("sweep-variables.json");
    let mut document = serde_json::json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfSweep",
        "metadata": {"name": "retained-variable-validation"},
        "spec": {
            "schemaVersion": "2.0",
            "benchmark": {
                "model": "native-model",
                "endpoint": {"urls": ["http://server:8000"]},
                "dataset": {"prompts": {"isl": 8, "osl": 4}},
                "phases": {"type": "concurrency", "concurrency": 1, "requests": 1}
            },
            "sweep": {"parameters": {"concurrency": [1, 2]}}
        }
    });
    for variables in [
        serde_json::json!({"corpus": format!("user:{SECRET}@host.test/data")}),
        serde_json::json!({"hf_token": SECRET}),
        serde_json::json!({"db_password": true}),
    ] {
        document["spec"]["variables"] = variables;
        fs::write(&fixture, serde_json::to_vec(&document).unwrap()).unwrap();
        let (code, stdout, stderr) = validate_json(&fixture, &[]);
        assert_eq!(code, Some(1), "{stdout}{stderr}");
        let report: serde_json::Value = serde_json::from_str(&stdout).expect("validation JSON");
        assert_eq!(report[0]["passed"], false, "{stdout}");
        assert!(
            stdout.contains("sweep variables cannot carry credentials"),
            "{stdout}{stderr}"
        );
        assert!(
            !stdout.contains(SECRET) && !stderr.contains(SECRET),
            "{stdout}{stderr}"
        );
    }
    document["spec"]["variables"] = serde_json::json!({
        "corpus": "https://host.test/public.jsonl", "region": "us-west-2"
    });
    fs::write(&fixture, serde_json::to_vec(&document).unwrap()).unwrap();
    assert_passed(validate_json(&fixture, &[]));
}

/// An `AIPerfSweep` was envelope-only validated, so a literal credential
/// passed while `kube sweep --config` refused it. Credential transport needs
/// neither the sweep planner nor the QMC draw, so it is checked here too.
#[test]
fn validate_refuses_a_literal_credential_in_a_sweep_document() {
    const SECRET: &str = "sk-live-supersecret-value";
    let directory = tempfile::tempdir().expect("create sweep credential fixture");
    let fixture = directory.path().join("sweep-literal.yaml");
    fs::write(
        &fixture,
        format!(
            r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfSweep
metadata:
  name: sweep-literal-credential
spec:
  schemaVersion: '2.0'
  benchmark:
    model: native-model
    endpoint:
      urls: [http://server:8000]
      apiKey: "{SECRET}"
    dataset: {{prompts: {{isl: 8, osl: 4}}}}
    phases: {{type: concurrency, concurrency: 1, requests: 1}}
  sweep:
    parameters:
      concurrency: [1, 2]
"#
        ),
    )
    .expect("write sweep credential CR");

    assert_refused_naming_transport(
        validate_json(&fixture, &[]),
        SECRET,
        "AIPERF_INJECTED_API_KEY",
    );
}

/// A sweep whose base `apiKey` is a `${VAR}` reference. The consuming leaves
/// (`kube sweep --config`, `kube profile`, `kube generate`) resolve references
/// under isolation and refuse this document, but the sweep credential check
/// swallowed *every* base-materialization failure into a pass — so validate
/// reported a clean pass even with the variable exported. The isolated
/// reference must be propagated as a refusal, not folded into the unchecked
/// label.
#[test]
fn validate_refuses_an_isolated_reference_credential_in_a_sweep_document() {
    const SECRET: &str = "sk-live-supersecret-value";
    let directory = tempfile::tempdir().expect("create sweep reference fixture");
    let fixture = directory.path().join("sweep-env-reference.yaml");
    fs::write(
        &fixture,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfSweep
metadata:
  name: sweep-env-reference-credential
spec:
  schemaVersion: '2.0'
  benchmark:
    model: native-model
    endpoint:
      urls: [http://server:8000]
      apiKey: "${OPENAI_API_KEY}"
    dataset: {prompts: {isl: 8, osl: 4}}
    phases: {type: concurrency, concurrency: 1, requests: 1}
  sweep:
    parameters:
      concurrency: [1, 2]
"#,
    )
    .expect("write sweep reference CR");

    let (code, stdout, stderr) = validate_json(&fixture, &[("OPENAI_API_KEY", SECRET)]);
    assert!(
        !stdout.contains(SECRET) && !stderr.contains(SECRET),
        "validation must never echo the credential: {stdout}{stderr}"
    );
    assert_eq!(
        code,
        Some(1),
        "an isolated reference must fail validation like submission does: {stdout}{stderr}"
    );
    let report: serde_json::Value = serde_json::from_str(&stdout).expect("validation JSON");
    assert_eq!(report[0]["passed"], false, "{stdout}");
}

/// An unrelated `${MODEL}` reference is an isolated reference too, and it used
/// to make the whole base fail to materialize — which the check swallowed into
/// a pass, so a literal credential alongside it was never refused. The
/// unrelated reference must not turn the check into a clean pass.
#[test]
fn validate_does_not_let_an_unrelated_reference_bypass_a_literal_credential_in_a_sweep() {
    const SECRET: &str = "sk-live-supersecret-value";
    let directory = tempfile::tempdir().expect("create sweep mixed fixture");
    let fixture = directory.path().join("sweep-unrelated-reference.yaml");
    fs::write(
        &fixture,
        format!(
            r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfSweep
metadata:
  name: sweep-unrelated-reference
spec:
  schemaVersion: '2.0'
  benchmark:
    model: "${{MODEL}}"
    endpoint:
      urls: [http://server:8000]
      apiKey: "{SECRET}"
    dataset: {{prompts: {{isl: 8, osl: 4}}}}
    phases: {{type: concurrency, concurrency: 1, requests: 1}}
  sweep:
    parameters:
      concurrency: [1, 2]
"#
        ),
    )
    .expect("write sweep mixed CR");

    let (code, stdout, stderr) = validate_json(&fixture, &[("MODEL", "unrelated-model")]);
    assert!(
        !stdout.contains(SECRET) && !stderr.contains(SECRET),
        "validation must never echo the credential: {stdout}{stderr}"
    );
    assert_eq!(
        code,
        Some(1),
        "an unrelated reference must not bypass the credential check: {stdout}{stderr}"
    );
    let report: serde_json::Value = serde_json::from_str(&stdout).expect("validation JSON");
    assert_eq!(report[0]["passed"], false, "{stdout}");
}

/// A base that genuinely needs a sweep coordinate cannot be materialized
/// without one, so the resolved-run credential decision cannot be made. That
/// is not a pass: the report must say the check did not run. Refusing instead
/// would block a working coordinate-dependent sweep, so the document still
/// validates — with the label.
#[test]
fn validate_labels_a_coordinate_dependent_sweep_credential_check_as_unchecked() {
    let directory = tempfile::tempdir().expect("create coordinate sweep fixture");
    let fixture = directory.path().join("sweep-coordinate.yaml");
    fs::write(
        &fixture,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfSweep
metadata:
  name: sweep-coordinate
spec:
  schemaVersion: '2.0'
  benchmark:
    model: native-model
    endpoint:
      urls: [http://server:8000]
    dataset: {prompts: {isl: 8, osl: 4}}
    phases: {type: concurrency, concurrency: "{{ concurrency }}", requests: 1}
  sweep:
    parameters:
      concurrency: [1, 2]
"#,
    )
    .expect("write coordinate sweep CR");

    let (code, stdout, stderr) = validate_json(&fixture, &[]);
    assert_eq!(
        code,
        Some(0),
        "a coordinate-dependent sweep must still validate: {stdout}{stderr}"
    );
    let report: serde_json::Value = serde_json::from_str(&stdout).expect("validation JSON");
    assert_eq!(report[0]["passed"], true, "{stdout}");
    assert!(
        report[0]["warnings"]
            .as_array()
            .expect("validation warnings")
            .iter()
            .any(|warning| warning
                .as_str()
                .is_some_and(|text| text.contains("sweep credential transport not checked"))),
        "a check that did not run must be labelled, not reported as a pass: {stdout}"
    );
}

/// A credential-bearing sweep axis is refused by the local `kube validate`
/// path too. The sweep helper deliberately omits `spec.sweep` so no coordinate
/// draw is reachable, and that omission also skipped the axis refusal: a
/// credential-bearing grid axis validated clean while `kube sweep` and native
/// sweep admission refused the same document.
#[test]
fn validate_refuses_a_credential_bearing_sweep_axis() {
    const SECRET: &str = "sk-live-axis-canary";
    let directory = tempfile::tempdir().expect("create axis sweep fixture");
    let fixture = directory.path().join("sweep-axis.yaml");
    fs::write(
        &fixture,
        format!(
            r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfSweep
metadata:
  name: sweep-axis
spec:
  schemaVersion: '2.0'
  benchmark:
    model: native-model
    endpoint:
      urls: [http://server:8000]
    dataset: {{prompts: {{isl: 8, osl: 4}}}}
    phases: {{type: concurrency, concurrency: 1, requests: 1}}
  sweep:
    type: grid
    parameters:
      endpoint.headers.X-API-Key: ["{SECRET}"]
"#
        ),
    )
    .expect("write axis sweep CR");

    let (code, stdout, stderr) = validate_json(&fixture, &[]);
    assert!(
        !stdout.contains(SECRET) && !stderr.contains(SECRET),
        "validation must never echo the axis: {stdout}{stderr}"
    );
    assert_eq!(
        code,
        Some(1),
        "a credential-bearing axis must fail validation: {stdout}{stderr}"
    );
    let report: serde_json::Value = serde_json::from_str(&stdout).expect("validation JSON");
    assert_eq!(report[0]["passed"], false, "{stdout}");
    assert!(
        report[0]["errors"]
            .as_array()
            .expect("validation errors")
            .iter()
            .any(|error| error
                .as_str()
                .is_some_and(|text| text.contains("no per-coordinate Secret"))),
        "the refusal must name the missing transport: {stdout}"
    );
}

/// A sensitive header value is a credential on the same transport contract as
/// `apiKey`.
#[test]
fn validate_refuses_a_literal_sensitive_header() {
    const SECRET: &str = "sk-live-supersecret-value";
    let directory = tempfile::tempdir().expect("create header fixture");
    let fixture = directory.path().join("literal-header.yaml");
    fs::write(
        &fixture,
        format!(
            r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata:
  name: literal-header-credential
spec:
  schemaVersion: '2.0'
  benchmark:
    model: native-model
    endpoint:
      urls: [http://server:8000]
      headers:
        Authorization: "Bearer {SECRET}"
    dataset: {{prompts: {{isl: 8, osl: 4}}}}
    phases: {{type: concurrency, concurrency: 1, requests: 1}}
"#
        ),
    )
    .expect("write header CR");

    assert_refused_naming_transport(
        validate_json(&fixture, &[]),
        SECRET,
        "AIPERF_INJECTED_HEADERS",
    );
}

/// The intended production pattern: a Secret referenced by name through
/// `podTemplate.env`, with the endpoint credential authored as a literal, as
/// `<redacted>` (what `kube generate` emits), or absent. All three must keep
/// validating — refusing any of them would break the documented workflow.
#[test]
fn validate_accepts_a_secret_backed_credential_in_every_authored_form() {
    const SECRET: &str = "sk-live-supersecret-value";
    let directory = tempfile::tempdir().expect("create secret-backed fixtures");
    let pod_template = r#"  podTemplate:
    env:
      - name: OPENAI_API_KEY
        valueFrom:
          secretKeyRef:
            name: endpoint-credentials
            key: api-key
"#;
    let forms = [
        ("literal", format!("      apiKey: \"{SECRET}\"\n")),
        ("redacted", "      apiKey: \"<redacted>\"\n".to_owned()),
        ("absent", String::new()),
    ];
    for (label, credential) in forms {
        let fixture = directory.path().join(format!("secret-backed-{label}.yaml"));
        fs::write(
            &fixture,
            format!(
                r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata:
  name: secret-backed-{label}
spec:
  schemaVersion: '2.0'
  benchmark:
    model: native-model
    endpoint:
      urls: [http://server:8000]
{credential}    dataset: {{prompts: {{isl: 8, osl: 4}}}}
    phases: {{type: concurrency, concurrency: 1, requests: 1}}
{pod_template}"#
            ),
        )
        .expect("write secret-backed CR");
        let (code, stdout, stderr) = validate_json(&fixture, &[]);
        assert!(
            !stdout.contains(SECRET) && !stderr.contains(SECRET),
            "validation must never echo the credential: {stdout}{stderr}"
        );
        assert_passed((code, stdout, stderr));
    }
}

/// A non-sensitive header and an empty `apiKey` are not credentials and keep
/// validating.
#[test]
fn validate_accepts_a_non_sensitive_header_and_an_empty_api_key() {
    let directory = tempfile::tempdir().expect("create benign fixture");
    let fixture = directory.path().join("benign-endpoint.yaml");
    fs::write(
        &fixture,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata:
  name: benign-endpoint
spec:
  schemaVersion: '2.0'
  benchmark:
    model: native-model
    endpoint:
      urls: [http://server:8000]
      apiKey: ""
      headers:
        X-Tenant: benchmark-team
    dataset: {prompts: {isl: 8, osl: 4}}
    phases: {type: concurrency, concurrency: 1, requests: 1}
"#,
    )
    .expect("write benign CR");

    assert_passed(validate_json(&fixture, &[]));
}

/// The oracle's text mode prints a `WARN:` line per warning even when the
/// file passes, then a blank line and the aggregate summary. With non-strict
/// validation the unknown
/// spec-field warnings are the only signal, so dropping them left native
/// silent where the oracle spoke.
#[test]
fn validate_text_renders_warnings_and_summary_without_python() {
    let directory = tempfile::tempdir().expect("create validation fixtures");
    let warn = directory.path().join("warn.yaml");
    let bad = directory.path().join("bad-name.yaml");
    fs::write(
        &warn,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata:
  name: native-warn
spec:
  schemaVersion: '2.0'
  benchmark:
    models: [native-model]
    endpoint: {urls: [http://server:8000]}
    dataset: {prompts: {isl: 8, osl: 4}}
    phases: {type: concurrency, concurrency: 1, requests: 1}
  unknownDeploymentPolicy: true
"#,
    )
    .expect("write warning fixture");
    fs::write(
        &bad,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata:
  name: Bad_Name
spec:
  benchmark:
    models: [native-model]
"#,
    )
    .expect("write failing fixture");

    let output = output_without_python(&[
        "kube",
        "validate",
        "--files",
        &warn.to_string_lossy(),
        &bad.to_string_lossy(),
    ]);
    assert_eq!(output.status.code(), Some(1));
    assert!(
        output.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("validate text is UTF-8");
    assert!(stdout.contains("PASS "), "{stdout}");
    assert!(stdout.contains("FAIL "), "{stdout}");
    assert!(
        stdout.contains("  WARN: unknown spec field `unknownDeploymentPolicy`"),
        "{stdout}"
    );
    assert!(stdout.contains("  ERROR: "), "{stdout}");
    assert!(stdout.contains("1/2 file(s) failed validation"), "{stdout}");

    // The warning is rendered even when the file passes, and the passing
    // summary replaces the failure count.
    let passing = output_without_python(&["kube", "validate", "--files", &warn.to_string_lossy()]);
    assert_eq!(passing.status.code(), Some(0));
    let stdout = String::from_utf8(passing.stdout).expect("validate text is UTF-8");
    assert!(
        stdout.contains("  WARN: unknown spec field `unknownDeploymentPolicy`"),
        "{stdout}"
    );
    assert!(
        stdout.contains("All 1 file(s) passed validation"),
        "{stdout}"
    );
    assert!(!stdout.contains("failed validation"), "{stdout}");
}

/// A declared Sweep must report its own typed decoder error. In particular, a
/// valid Sweep `failurePolicy` must not be misreported as an unknown Job field
/// when its nested policy value is the actual refusal.
#[test]
fn validate_reports_the_declared_sweep_decode_error_without_blaming_failure_policy() {
    let directory = tempfile::tempdir().expect("create invalid Sweep policy fixture");
    let fixture = directory.path().join("invalid-sweep-policy.yaml");
    fs::write(
        &fixture,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfSweep
metadata:
  name: invalid-sweep-policy
spec:
  schemaVersion: '2.0'
  benchmark:
    model: native-model
    endpoint: {urls: [http://server:8000]}
    dataset: {prompts: {isl: 8, osl: 4}}
    phases: {type: concurrency, concurrency: 1, requests: 1}
  sweep:
    parameters:
      concurrency: [1, 2]
  failurePolicy: {onChildFailure: explode}
"#,
    )
    .expect("write invalid Sweep policy CR");

    let (code, stdout, stderr) = validate_json(&fixture, &[]);
    assert_eq!(code, Some(1), "{stdout}{stderr}");
    let report: serde_json::Value = serde_json::from_str(&stdout).expect("validation JSON");
    let errors = report[0]["errors"]
        .as_array()
        .expect("validation errors")
        .iter()
        .filter_map(serde_json::Value::as_str)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(errors.contains("onChildFailure"), "{errors}");
    assert!(errors.contains("explode"), "{errors}");
    assert!(
        !errors.contains("unknown field `failurePolicy`"),
        "the valid Sweep field must not be blamed: {errors}"
    );
}

/// Both CRDs advertise `spec.runtime` beside `benchmark.runtime` and the
/// materializer accepts either placement, so `kube validate` must neither
/// strip it (permissive) nor reject it (strict).
#[test]
fn validate_accepts_the_admitted_spec_runtime_placement_without_python() {
    let directory = tempfile::tempdir().expect("create spec.runtime validation fixture");
    let fixture = directory.path().join("spec-runtime.yaml");
    fs::write(
        &fixture,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata:
  name: spec-runtime
spec:
  runtime: {workers: 1, ui: none}
  schemaVersion: '2.0'
  benchmark:
    model: native-model
    endpoint: {url: http://127.0.0.1:8080}
    dataset: {prompts: {isl: 8, osl: 4}}
    phases: {type: concurrency, concurrency: 1, requests: 1}
"#,
    )
    .expect("write spec.runtime validation fixture");

    for extra in [&[][..], &["--strict"][..]] {
        let output = output_without_python(
            &[
                &[
                    "kube",
                    "validate",
                    "--files",
                    &fixture.to_string_lossy(),
                    "--output",
                    "json",
                ][..],
                extra,
            ]
            .concat(),
        );
        assert_eq!(
            output.status.code(),
            Some(0),
            "stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let report: serde_json::Value =
            serde_json::from_slice(&output.stdout).expect("validation JSON report");
        assert_eq!(report[0]["passed"], true, "{report}");
        assert!(
            !report[0]["warnings"]
                .as_array()
                .expect("warnings")
                .iter()
                .any(|warning| warning
                    .as_str()
                    .is_some_and(|text| text.contains("runtime"))),
            "spec.runtime must not be reported as an unknown field: {report}"
        );
    }
}

#[test]
fn validate_accepts_bare_config_v2_without_python() {
    let directory = tempfile::tempdir().expect("create bare Config-v2 fixture");
    let fixture = directory.path().join("bare-config.yaml");
    fs::write(
        &fixture,
        r#"schemaVersion: "2.0"
benchmark:
  model: native-model
  endpoint:
    type: chat
    url: http://127.0.0.1:8080
  dataset:
    prompts: {isl: 8, osl: 4}
  phases: {type: concurrency, requests: 1, concurrency: 1}
"#,
    )
    .expect("write bare Config-v2 fixture");

    let output = output_without_python(&[
        "kube",
        "validate",
        "--files",
        &fixture.to_string_lossy(),
        "--output",
        "json",
    ]);
    assert_eq!(output.status.code(), Some(0));
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("bare JSON");
    assert_eq!(report[0]["passed"], true);
    assert!(
        report[0]["warnings"]
            .as_array()
            .expect("bare warnings")
            .iter()
            .any(|warning| warning
                .as_str()
                .is_some_and(|text| text.contains("bare AIPerf config")))
    );
}

/// A bare Config-v2 file follows the same source-neutral materializer as
/// local profile; merely containing a `benchmark` key must not bypass its
/// required authoring invariants.
#[test]
fn validate_rejects_an_invalid_bare_config_v2_without_python() {
    let directory = tempfile::tempdir().expect("create invalid bare config fixture");
    let fixture = directory.path().join("invalid-bare-config.yaml");
    fs::write(
        &fixture,
        r#"schemaVersion: "2.0"
benchmark:
  endpoint:
    url: http://127.0.0.1:8080
  dataset:
    prompts: {isl: 8, osl: 4}
  phases: {type: concurrency, requests: 1, concurrency: 1}
"#,
    )
    .expect("write invalid bare Config-v2 fixture");

    let output = output_without_python(&[
        "kube",
        "validate",
        "--files",
        &fixture.to_string_lossy(),
        "--output",
        "json",
    ]);
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stderr.is_empty());
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("bare JSON");
    assert_eq!(report[0]["passed"], false);
    assert!(
        report[0]["errors"]
            .as_array()
            .expect("bare Config-v2 errors")
            .iter()
            .any(|error| error.as_str().is_some_and(|text| text.contains("model")))
    );
}

/// Kubernetes YAML is an untrusted path boundary.  Following a symlink here
/// would permit a post-validation target swap or an unintended host-file read.
#[cfg(unix)]
#[test]
fn validate_refuses_a_symlinked_input_without_python() {
    use std::os::unix::fs::symlink;

    let directory = tempfile::tempdir().expect("create symlink validation fixtures");
    let target = directory.path().join("target.yaml");
    let link = directory.path().join("link.yaml");
    fs::write(
        &target,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata: {name: native-validate}
spec: {benchmark: {model: native-model}}
"#,
    )
    .expect("write symlink target");
    symlink(&target, &link).expect("create fixture symlink");

    let output = output_without_python(&[
        "kube",
        "validate",
        "--files",
        &link.to_string_lossy(),
        "--output",
        "json",
    ]);
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stderr.is_empty());
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("symlink JSON");
    assert_eq!(report[0]["passed"], false);
    assert!(
        report[0]["errors"]
            .as_array()
            .expect("symlink errors")
            .iter()
            .any(|error| error.as_str().is_some_and(|text| text.contains("symlink")))
    );
}

/// Deployment wrapper fields admitted by the Helm CRD are not unknown
/// benchmark fields. Strict validation must preserve them without warnings.
#[test]
fn validate_strict_accepts_admitted_deployment_fields_without_python() {
    let directory = tempfile::tempdir().expect("create deployment validation fixture");
    let fixture = directory.path().join("deployment-fields.yaml");
    fs::write(
        &fixture,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata: {name: native-deployment}
spec:
  image: nvcr.io/nvidia/aiperf:latest
  connectionsPerWorker: 200
  ttlSecondsAfterFinished: 900
  podTemplate:
    imagePullSecrets: [{name: pull-secret}]
    env: [{name: AIPERF_CONNECTION_LIMIT, value: "200"}]
  schemaVersion: '2.0'
  benchmark:
    model: native-model
    endpoint: {urls: [http://server:8000]}
    dataset: {prompts: {isl: 8, osl: 4}}
    phases: {type: concurrency, concurrency: 1, requests: 1}
"#,
    )
    .expect("write deployment fixture");

    let output = output_without_python(&[
        "kube",
        "validate",
        "--files",
        &fixture.to_string_lossy(),
        "--strict",
        "--output",
        "json",
    ]);
    assert_eq!(output.status.code(), Some(0));
    assert!(output.stderr.is_empty());
    let report: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("deployment JSON");
    assert_eq!(report[0]["passed"], true);
    assert_eq!(report[0]["warnings"], serde_json::json!([]));
}

/// The CRD envelope kind controls whether the source-neutral plan has a sweep
/// owner. A Job carrying `spec.sweep` must not silently become a sweep.
#[test]
fn validate_rejects_a_sweep_declaration_on_an_aiperf_job_without_python() {
    let directory = tempfile::tempdir().expect("create job/sweep fixture");
    let fixture = directory.path().join("job-with-sweep.yaml");
    fs::write(
        &fixture,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata: {name: incompatible-job}
spec:
  benchmark:
    model: native-model
    endpoint: {urls: [http://server:8000]}
    dataset: {prompts: {isl: 8, osl: 4}}
    phases: {type: concurrency, concurrency: 1, requests: 1}
  sweep: {type: grid, parameters: {phases.profiling.concurrency: [1, 2]}}
"#,
    )
    .expect("write job/sweep fixture");

    let output = output_without_python(&[
        "kube",
        "validate",
        "--files",
        &fixture.to_string_lossy(),
        "--output",
        "json",
    ]);
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stderr.is_empty());
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("job/sweep JSON");
    assert_eq!(report[0]["passed"], false);
    assert!(
        report[0]["errors"]
            .as_array()
            .expect("job/sweep errors")
            .iter()
            .any(|error| error
                .as_str()
                .is_some_and(|text| text.contains("spec.sweep")))
    );
}

/// The typed CR decode proves only the envelope: `spec.benchmark` is an
/// opaque value there. `kube validate` must run the same semantic validation
/// the operator's admission webhook runs, so a CR that is envelope-valid but semantically
/// rejected at submission fails LOCALLY, naming the offending field — the
/// oracle's `kube validate` behavior (it runs the
/// real `AIPerfJobSpec.model_validate(spec)`). Each mutation below is one the
/// admission webhook provably rejects.
#[test]
fn validate_rejects_semantically_invalid_benchmarks_without_python() {
    let directory = tempfile::tempdir().expect("create semantic validation fixtures");
    let header = r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata: {name: semantic-validate}
spec:
  image: aiperf:test
  schemaVersion: '2.0'
  benchmark:
"#;
    let cases: [(&str, &str, &str); 5] = [
        // (case, benchmark body, expected error path fragment)
        (
            "valid",
            "    model: native-model\n    endpoint: {urls: ['http://server:8000']}\n    dataset: {prompts: {isl: 8, osl: 4}}\n    phases: {type: concurrency, concurrency: 1, requests: 1}\n",
            "",
        ),
        (
            "endpoint-empty",
            "    model: native-model\n    endpoint: {}\n    dataset: {prompts: {isl: 8, osl: 4}}\n    phases: {type: concurrency, concurrency: 1, requests: 1}\n",
            // The canonical Config-v2 endpoint rule fires before the CR
            // envelope's urls shape check: "Config-v2 endpoint requires url
            // or urls".
            "endpoint requires url or urls",
        ),
        (
            "models-empty",
            "    models: {items: []}\n    endpoint: {urls: ['http://server:8000']}\n    dataset: {prompts: {isl: 8, osl: 4}}\n    phases: {type: concurrency, concurrency: 1, requests: 1}\n",
            "models.items",
        ),
        (
            "artifacts-scalar",
            "    model: native-model\n    endpoint: {urls: ['http://server:8000']}\n    dataset: {prompts: {isl: 8, osl: 4}}\n    phases: {type: concurrency, concurrency: 1, requests: 1}\n    artifacts: 5\n",
            "benchmark.artifacts",
        ),
        (
            "phase-unknown-field",
            "    model: native-model\n    endpoint: {urls: ['http://server:8000']}\n    dataset: {prompts: {isl: 8, osl: 4}}\n    phases: [{type: concurrency, concurrency: 1, requests: 1, kind: bogus}]\n",
            "benchmark.phases",
        ),
    ];
    let mut paths = Vec::new();
    for (case, benchmark, _) in &cases {
        let path = directory.path().join(format!("{case}.yaml"));
        fs::write(&path, format!("{header}{benchmark}")).expect("write case fixture");
        paths.push(path);
    }
    let mut args = vec!["kube", "validate", "--files"];
    let owned: Vec<String> = paths
        .iter()
        .map(|path| path.to_string_lossy().into_owned())
        .collect();
    args.extend(owned.iter().map(String::as_str));
    args.extend(["--output", "json"]);
    let output = output_without_python(&args);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(
        output.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("semantic validation JSON report");
    let results = report.as_array().expect("one result per input file");
    assert_eq!(results.len(), cases.len());
    for ((case, _, expected_path), result) in cases.iter().zip(results.iter()) {
        if expected_path.is_empty() {
            assert_eq!(result["passed"], true, "{case}: {result}");
            continue;
        }
        assert_eq!(result["passed"], false, "{case}: {result}");
        let errors = result["errors"].as_array().expect("case errors");
        assert!(
            errors.iter().any(|error| error
                .as_str()
                .is_some_and(|text| text.contains(expected_path))),
            "{case}: the rejection must name {expected_path}: {result}"
        );
    }
}

/// Operator dry-run is a cluster-independent machine contract: it constructs
/// the would-be CR and never requires the Python frontend or Kubernetes API.
#[test]
fn profile_manifest_dry_run_emits_an_operator_cr_without_python() {
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--operator",
        "--name",
        "native-preview",
        "--model",
        "nvidia/Llama-4",
        "--url",
        "http://llm.example.test:8000",
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("native dry-run JSON CR");
    assert_eq!(document["apiVersion"], "aiperf.nvidia.com/v1alpha1");
    assert_eq!(document["kind"], "AIPerfJob");
    assert_eq!(document["metadata"]["name"], "native-preview");
    assert_eq!(
        document["metadata"]["namespace"], "bench-ns",
        "the preview must carry the resolved namespace"
    );
    assert_eq!(document["spec"]["image"], "registry.example/aiperf:latest");
    assert_eq!(document["spec"]["benchmark"]["model"], "nvidia/Llama-4");
    assert_eq!(
        document["spec"]["benchmark"]["endpoint"]["urls"][0], "http://llm.example.test:8000",
        "the CRD-shaped endpoint is a urls list, not a prunable singular url"
    );
    assert!(
        !String::from_utf8_lossy(&output.stderr).contains("Assuming operator mode"),
        "explicit --operator must not emit an assumed-mode notice"
    );
}

/// `aiperf kube profile`, `kube generate` and `kube sweep` author benchmarks,
/// so each invocation logs the experimental notice once on stderr, whatever
/// the log level, and leaves the machine-readable stdout untouched.
#[test]
fn kube_benchmark_leaves_log_the_experimental_notice() {
    const NOTICE: &str = "AIPerf (Rust) is experimental";
    let invoke = |args: &[&str], log_env: Option<&str>| {
        let empty_path = tempfile::tempdir().expect("create empty PATH directory");
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command
            .args(args)
            .env_remove("PYTHONPATH")
            .env_remove("AIPERF_PYTHON")
            .env("PATH", empty_path.path());
        scrub_ambient_aiperf_env(&mut command);
        if let Some(directive) = log_env {
            command.env("AIPERF_LOG", directive);
        }
        command.output().expect("run native aiperf binary")
    };
    let run = |args: &[&str], log_env: Option<&str>| {
        let output = invoke(args, log_env);
        assert_eq!(output.status.code(), Some(0), "{args:?}: {output:?}");
        serde_json::from_slice::<serde_json::Value>(&output.stdout)
            .or_else(|_| serde_yaml::from_slice::<serde_json::Value>(&output.stdout))
            .unwrap_or_else(|e| panic!("{args:?}: stdout is the manifest: {e}"));
        String::from_utf8_lossy(&output.stderr)
            .matches(NOTICE)
            .count()
    };
    let job = [
        "--operator",
        "--name",
        "native-preview",
        "--model",
        "m",
        "--url",
        "http://llm.example.test:8000",
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench-ns",
    ];
    let mut profile = vec![
        "kube",
        "profile",
        "--manifest-dry-run",
        "--log-level",
        "error",
    ];
    profile.extend(job);
    assert_eq!(run(&profile, None), 1, "kube profile --log-level error");

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("notice.yaml");
    fs::write(&path, "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint: {url: 'http://localhost:8000'}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\nsweep: {type: grid, parameters: {phases.profiling.concurrency: [1, 2]}}\n").unwrap();
    let sweep = [
        "kube",
        "sweep",
        "--config",
        path.to_str().unwrap(),
        "--manifest-dry-run",
        "-n",
        "bench",
    ];
    for directive in ["off", "aiperf::mandatory_notice[message]=off"] {
        assert_eq!(
            run(&sweep, Some(directive)),
            1,
            "kube sweep with AIPERF_LOG={directive}"
        );
    }

    let mut generate = vec!["kube", "generate"];
    generate.extend(job);
    assert_eq!(run(&generate, None), 1, "kube generate");
    // The sweep arm delegates to the sweep renderer without a second notice.
    let generate_sweep = [
        "kube",
        "generate",
        "--operator",
        "--config",
        path.to_str().unwrap(),
        "--namespace",
        "bench",
    ];
    assert_eq!(run(&generate_sweep, None), 1, "kube generate sweep arm");

    // A usage error reports only itself.
    let mut conflicting = vec!["kube", "profile", "--manifest-dry-run", "--no-operator"];
    conflicting.extend(job);
    let output = invoke(&conflicting, None);
    assert_eq!(output.status.code(), Some(2), "{output:?}");
    assert!(
        !String::from_utf8_lossy(&output.stderr).contains(NOTICE),
        "{output:?}"
    );
}

/// The bare `--model`/`--url` operator preview must carry the dataset the
/// materialized run uses. Config-v2 requires exactly one dataset, so a
/// `benchmark` with only `model` and `endpoint` is refused by this same
/// binary's `kube validate` and by operator admission — the preview would not
/// be the run. The oracle emits the resolved config envelope
/// (`KubeOptions.to_crd_spec` -> `config.model_dump`), whose required
/// `datasets` is always present.
#[test]
fn profile_manifest_dry_run_bare_flags_emits_a_validatable_cr_without_python() {
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--operator",
        "--model",
        "nvidia/Llama-4",
        "--url",
        "http://llm.example.test:8000",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("native dry-run JSON CR");
    let benchmark = &document["spec"]["benchmark"];
    assert_eq!(
        benchmark["dataset"],
        serde_json::json!({"prompts": {"isl": 8, "osl": 4}}),
        "the preview must carry the authored smoke-run dataset: {document}"
    );
    assert_eq!(
        benchmark["phases"],
        serde_json::json!({"type": "concurrency", "requests": 1, "concurrency": 1}),
        "the preview must carry the authored smoke-run phase: {document}"
    );
    // The strongest proof: the emitted CR passes this binary's own offline
    // preflight, which the docs name as the preflight for `kube profile`.
    let directory = tempfile::tempdir().expect("create preview directory");
    let path = directory.path().join("preview.json");
    fs::write(&path, &output.stdout).expect("write preview");
    let validated = output_without_python(&["kube", "validate", &path.to_string_lossy()]);
    assert_eq!(
        validated.status.code(),
        Some(0),
        "the emitted CR must pass `kube validate`: stdout={} stderr={}",
        String::from_utf8_lossy(&validated.stdout),
        String::from_utf8_lossy(&validated.stderr)
    );
}

/// The kube CR payload keeps synthesis blocks
/// authored-only — a lone synthesis flag must not emit the finalized
/// trajectory-start defaults, whose in-cluster re-materialization would
/// override the run-level window defaults and fail verify_reproduces.
/// Drives the real pipeline (CLI flag -> overlay provenance capture -> CR
/// encode). The summary export's merged-block view is a separate surface
/// (execution_input).
#[test]
fn profile_manifest_dry_run_keeps_synthesis_blocks_authored_only() {
    let directory = tempfile::tempdir().unwrap();
    let trace = directory.path().join("trace.jsonl");
    fs::write(
        &trace,
        r#"{"timestamp":0,"input_length":48,"output_length":8,"hash_ids":[1,2,3]}
"#,
    )
    .unwrap();
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--operator",
        "--name",
        "synthesis-sparse",
        "--model",
        "mock-model",
        "--url",
        "http://127.0.0.1:9",
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
        "--input-file",
        trace.to_str().unwrap(),
        "--custom-dataset-type",
        "mooncake_trace",
        "--synthesis-speedup-ratio",
        "1.5",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("native dry-run JSON CR");
    let synthesis = &document["spec"]["benchmark"]["dataset"]["synthesis"];
    // The projected config keeps its serde (snake_case) spellings.
    assert_eq!(
        synthesis["speedup_ratio"],
        serde_json::json!(1.5),
        "authored field present: {synthesis}"
    );
    assert!(
        synthesis.get("trajectory_start_min_ratio").is_none(),
        "unauthored trajectory default leaked into the CR: {synthesis}"
    );
    assert!(
        synthesis.get("trajectory_start_max_ratio").is_none(),
        "unauthored trajectory default leaked into the CR: {synthesis}"
    );
}

/// The preview is the would-be payload, so it must name its
/// namespace — with neither a flag nor a kubeconfig the command fails closed
/// instead of emitting a document that a piped `kubectl apply` would land in
/// an arbitrary context namespace.
#[test]
fn profile_manifest_dry_run_requires_a_namespace_without_python() {
    let output = output_without_python_or_kubeconfig(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--operator",
        "--model",
        "nvidia/Llama-4",
        "--url",
        "http://llm.example.test:8000",
        "--image",
        "registry.example/aiperf:latest",
    ]);
    assert_eq!(
        output.status.code(),
        Some(1),
        "stdout: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    let stderr = String::from_utf8(output.stderr).expect("namespace error is UTF-8");
    assert!(
        stderr.contains("--namespace"),
        "the failure must name the missing namespace: {stderr}"
    );
}

/// Operator generation must fail closed for an unresolved namespace rather than
/// emitting a CR with a placeholder or an ambient default.
#[test]
fn generate_operator_requires_a_namespace_without_python() {
    let output = output_without_python_or_kubeconfig(&[
        "kube",
        "generate",
        "--operator",
        "--model",
        "nvidia/Llama-4",
        "--url",
        "http://llm.example.test:8000",
        "--image",
        "registry.example/aiperf:latest",
    ]);
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    let stderr = String::from_utf8(output.stderr).expect("namespace error is UTF-8");
    assert!(
        stderr.contains("--namespace"),
        "the failure must name the missing namespace: {stderr}"
    );
}

/// The kube leaves' manifest-preview flag is `--manifest-dry-run`.
/// `--dry-run` names the analytical `aiperf profile --dry-run`, so every kube
/// leaf rejects it with guidance instead of silently previewing (or being
/// pasted onto the profile leaf under the wrong mental model).
#[test]
fn kube_leaves_reject_dry_run_with_manifest_preview_guidance_without_python() {
    for leaf in ["profile", "sweep", "cleanup"] {
        let output = output_without_python(&["kube", leaf, "--dry-run"]);
        assert_eq!(
            output.status.code(),
            Some(2),
            "kube {leaf} --dry-run must fail as a usage error: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(output.stdout.is_empty());
        let stderr = String::from_utf8(output.stderr).expect("kube error is UTF-8");
        assert!(
            stderr.contains("--manifest-dry-run"),
            "kube {leaf} --dry-run error must name the replacement flag: {stderr}"
        );
        assert!(
            stderr.contains("aiperf profile --dry-run"),
            "kube {leaf} --dry-run error must name the analytical dry run: {stderr}"
        );
    }
}

/// The assumed-operator-mode notice names the manifest-preview flag.
#[test]
fn profile_manifest_dry_run_notice_names_the_manifest_preview_flag_without_python() {
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--name",
        "notice-preview",
        "--model",
        "nvidia/Llama-4",
        "--url",
        "http://llm.example.test:8000",
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8(output.stderr).expect("kube notice is UTF-8");
    assert!(
        stderr.contains("--manifest-dry-run does not probe the cluster"),
        "assumed-mode notice must name --manifest-dry-run: {stderr}"
    );
    assert!(!stderr.contains("`--dry-run`") && !stderr.contains(": --dry-run"));
}

/// `minimal_config_v2_source` (`kube.rs`) must serialize `--model`/`--url`
/// through a typed value, not raw YAML interpolation. These values broke the
/// old interpolated YAML; they must now round-trip as opaque literal strings
/// in the rendered CR. They carry no comma: `--model` and `--url`
/// are the profile surface's comma-delimited lists (oracle `CLIConfig`), so a
/// comma authors a second model or URL.
#[test]
fn profile_manifest_dry_run_preserves_yaml_significant_characters_in_bare_operator_model_without_python()
 {
    let tricky_model = "evil}: benchmark: {model: hijacked";
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--operator",
        "--name",
        "native-preview",
        "--model",
        tricky_model,
        "--url",
        "http://llm.example.test:8000",
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("native dry-run JSON CR");
    assert_eq!(document["spec"]["benchmark"]["model"], tricky_model);
}

/// A comma in `--model` splits the oracle's comma-delimited list into a
/// second model (the comma probe): both fragments must arrive as
/// opaque string values, and the YAML-significant text must not inject a key.
#[test]
fn profile_manifest_dry_run_splits_a_comma_model_into_literal_names_without_python() {
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--operator",
        "--name",
        "native-preview",
        "--model",
        "evil}, benchmark: {model: hijacked",
        "--url",
        "http://llm.example.test:8000",
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("native dry-run JSON CR");
    let benchmark = &document["spec"]["benchmark"];
    assert!(
        benchmark.get("benchmark").is_none(),
        "the comma payload must not inject a key: {benchmark}"
    );
    let names: Vec<String> = benchmark
        .to_string()
        .split('"')
        .map(str::to_owned)
        .collect();
    assert!(
        names.iter().any(|name| name.trim() == "evil}"),
        "{benchmark}"
    );
    assert!(
        names
            .iter()
            .any(|name| name.trim() == "benchmark: {model: hijacked"),
        "{benchmark}"
    );
}

/// A credential outside the Secret-injected set (API key, sensitive headers,
/// endpoint URLs) can ride in the AIPerfJob only as a redaction placeholder,
/// so the encoder refuses it by section instead of submitting a benchmark
/// that would run with `<redacted>` values (one case per redaction class).
#[test]
fn profile_manifest_dry_run_refuses_credentials_the_cr_would_redact_without_python() {
    let cases: [(&[&str], &str); 4] = [
        (&["--extra-inputs", "api_key:sk-secret"], "endpoint"),
        (
            &[
                "--server-metrics",
                "http://metrics.example.test/metrics?token=abc",
            ],
            "server_metrics",
        ),
        (
            &["--otel-url", "http://otel.example.test:4318?token=abc"],
            "export",
        ),
        (
            &[
                "--mlflow-tracking-uri",
                "http://u:secret@mlflow.example.test:5000",
            ],
            "export",
        ),
    ];
    for (flags, section) in cases {
        let mut args = vec![
            "kube",
            "profile",
            "--manifest-dry-run",
            "--operator",
            "--name",
            "native-preview",
            "--model",
            "nvidia/Llama-4",
            "--url",
            "http://llm.example.test:8000",
            "--image",
            "registry.example/aiperf:latest",
            "-n",
            "bench-ns",
        ];
        args.extend_from_slice(flags);
        let output = output_without_python(&args);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_ne!(
            output.status.code(),
            Some(0),
            "{flags:?} must refuse; stdout: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        assert!(
            stderr.contains("cannot carry the credential-bearing values in")
                && stderr.contains(section),
            "{flags:?} must refuse naming `{section}`: {stderr}"
        );
        assert!(
            !String::from_utf8_lossy(&output.stdout).contains("<redacted>"),
            "{flags:?} must not emit a CR with a redaction placeholder"
        );
    }
}

#[test]
fn config_only_manifest_slots_template_secrets_and_refuses_extra() {
    let directory = tempfile::tempdir().expect("create config-only credential fixtures");
    let config = directory.path().join("endpoint-credentials.yaml");
    let mut document = serde_json::json!({
        "schemaVersion": "2.0",
        "benchmark": {
            "model": "m",
            "endpoint": {
                "url": "http://llm.example.test:8000",
                "extra": {"client_secret": "endpoint-extra-secret"}
            },
            "dataset": {"prompts": {"isl": 8, "osl": 4}},
            "phases": {"type": "concurrency", "concurrency": 1, "requests": 1}
        }
    });
    fs::write(&config, serde_yaml::to_string(&document).unwrap()).unwrap();
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench",
    ]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success(),
        "endpoint extra must refuse: {output:?}"
    );
    assert!(
        stderr.contains("no Secret-restorable transport"),
        "{stderr}"
    );
    assert!(!stderr.contains("endpoint-extra-secret"), "{stderr}");
    assert!(!String::from_utf8_lossy(&output.stdout).contains("endpoint-extra-secret"));

    document["benchmark"]["endpoint"]
        .as_object_mut()
        .unwrap()
        .remove("extra");
    document["benchmark"]["endpoint"]["template"] = serde_json::json!({
        "body": "{\"api_key\":\"endpoint-template-secret\"}",
        "responseField": "text"
    });
    fs::write(&config, serde_yaml::to_string(&document).unwrap()).unwrap();
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench",
        "--env-from-secrets",
        "AIPERF_INJECTED_SECRET_SLOTS=endpoint-secrets/slots",
    ]);
    assert!(
        output.status.success(),
        "template slotting failed: {output:?}"
    );
    let raw = String::from_utf8(output.stdout).expect("manifest UTF-8");
    assert!(!raw.contains("endpoint-template-secret"), "{raw}");
    let manifest: serde_json::Value = serde_json::from_str(&raw).expect("manifest JSON");
    assert_eq!(
        manifest["spec"]["benchmark"]["endpoint"]["template"]["body"],
        "<redacted>"
    );
    assert_eq!(
        manifest["spec"]["benchmark"]["endpoint"]["template"]["responseField"],
        "text"
    );
    assert!(
        manifest["spec"]["podTemplate"]["env"]
            .as_array()
            .expect("Secret env")
            .iter()
            .any(|entry| entry["name"] == "AIPERF_INJECTED_SECRET_SLOTS")
    );

    document["benchmark"]["endpoint"]
        .as_object_mut()
        .unwrap()
        .remove("template");
    document["benchmark"]["endpoint"]["extra"] = serde_json::json!({
        "payload_template": "{\"api_key\":\"extra-template-secret\"}"
    });
    fs::write(&config, serde_yaml::to_string(&document).unwrap()).unwrap();
    let missing = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench",
    ]);
    assert!(!missing.status.success(), "{missing:?}");
    assert!(
        String::from_utf8_lossy(&missing.stderr).contains("AIPERF_INJECTED_SECRET_SLOTS"),
        "{missing:?}"
    );
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench",
        "--env-from-secrets",
        "AIPERF_INJECTED_SECRET_SLOTS=endpoint-secrets/slots",
    ]);
    assert!(
        output.status.success(),
        "extra payload_template failed: {output:?}"
    );
    let raw = String::from_utf8(output.stdout).expect("manifest UTF-8");
    assert!(!raw.contains("extra-template-secret"), "{raw}");
    let manifest: serde_json::Value = serde_json::from_str(&raw).expect("manifest JSON");
    assert_eq!(
        manifest["spec"]["benchmark"]["endpoint"]["extra"]["payload_template"],
        "<redacted>"
    );
}

/// The operator manifest is executable publication, not a diagnostic copy.
/// `endpoint.extra` values that the credential refusal admits — a routing
/// `session_id` and a numeric `max_output_tokens` — must reach both
/// `kube profile --manifest-dry-run` and `kube generate` stdout with their
/// exact values and types, or the applied benchmark sends redaction strings
/// in its request bodies.
#[test]
fn operator_manifests_keep_admitted_extra_values_without_python() {
    let directory = tempfile::tempdir().expect("create admitted-extra fixture");
    let config = directory.path().join("admitted-extra.yaml");
    let extra = serde_json::json!({"session_id": "affinity-123", "max_output_tokens": 64});
    let document = serde_json::json!({
        "schemaVersion": "2.0",
        "benchmark": {
            "model": "m",
            "endpoint": {"url": "http://llm.example.test:8000", "extra": extra.clone()},
            "dataset": {"prompts": {"isl": 8, "osl": 4}},
            "phases": {"type": "concurrency", "concurrency": 1, "requests": 1}
        }
    });
    fs::write(&config, serde_yaml::to_string(&document).unwrap()).unwrap();
    let config = config.to_string_lossy().into_owned();
    let common = [
        "--operator",
        "--config",
        config.as_str(),
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench",
    ];
    let mut profile_args = vec!["kube", "profile", "--manifest-dry-run"];
    profile_args.extend(common);
    let mut generate_args = vec!["kube", "generate"];
    generate_args.extend(common);
    for args in [profile_args, generate_args] {
        let output = output_without_python(&args);
        assert!(output.status.success(), "{args:?} failed: {output:?}");
        let manifest: serde_json::Value =
            serde_yaml::from_slice(&output.stdout).expect("operator manifest document");
        assert_eq!(
            manifest["spec"]["benchmark"]["endpoint"]["extra"], extra,
            "{args:?} must publish admitted extra values unchanged: {manifest}"
        );
    }
}

#[test]
fn profile_manifest_dry_run_preserves_yaml_significant_characters_in_bare_operator_url_without_python()
 {
    // The endpoint-URL validator rejects embedded whitespace, so
    // the YAML-significant payload stays inside URL-safe punctuation: single
    // quotes and colons break naive interpolated YAML and round-trip through
    // `url::Url` unencoded (no comma: `--url` is a comma-delimited list).
    let tricky_url = "http://llm.example.test:8000/v1':extra:'injected'";
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--operator",
        "--name",
        "native-preview",
        "--model",
        "nvidia/Llama-4",
        "--url",
        tricky_url,
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("native dry-run JSON CR");
    assert_eq!(
        document["spec"]["benchmark"]["endpoint"]["urls"][0],
        tricky_url
    );
}

/// The submit path (no `--manifest-dry-run`) must run validation before ever
/// constructing a Kubernetes client. Uses `--config` (a file omitting
/// `benchmark.model`) rather than bare `--model`/`--url`, because no value
/// reachable through those two required flags currently fails the
/// materializer (see the comment on the bare-flags validation call in
/// `kube.rs`) — this exercises the pre-existing `--config` validation
/// instead, which had no prior test proving it runs before any cluster call.
/// Proven by running in a kubeconfig-less environment: an invalid config
/// fails with the local Config-v2 error and never reports the "load
/// Kubernetes client configuration" step that a valid config goes on to
/// trial next (asserted by the paired control test immediately below).
#[test]
fn profile_rejects_an_invalid_config_file_before_any_kubernetes_call_without_python() {
    let directory = tempfile::tempdir().expect("create invalid native profile config");
    let config = directory.path().join("invalid-native-profile.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
"#,
    )
    .expect("write invalid native profile config");

    let output = output_without_python_or_kubeconfig(&[
        "kube",
        "profile",
        "--operator",
        "--name",
        "native-submit",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "registry.example/aiperf:latest",
    ]);
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    let stderr = String::from_utf8(output.stderr).expect("native profile error is UTF-8");
    assert!(stderr.contains("benchmark.model"), "stderr: {stderr}");
    assert!(
        !stderr.contains("Kubernetes client configuration"),
        "invalid config must fail before any Kubernetes client is constructed: {stderr}"
    );
}

/// Control for the test above: the same kubeconfig-less environment with a
/// *valid* bare-flags config must reach the Kubernetes client-config load
/// (and fail there, since none exists), proving the prior test's absence of
/// that message is meaningful and not an artifact of the test environment.
#[test]
fn profile_with_a_valid_bare_operator_config_reaches_kubernetes_client_setup_without_python() {
    let output = output_without_python_or_kubeconfig(&[
        "kube",
        "profile",
        "--operator",
        "--name",
        "native-submit",
        "--model",
        "nvidia/Llama-4",
        "--url",
        "http://llm.example.test:8000",
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).expect("native profile error is UTF-8");
    assert!(
        stderr.contains("load Kubernetes client configuration"),
        "stderr: {stderr}"
    );
}

/// A Config-v2 file and its CR wrapper use one materializer. This dry-run
/// proves that native profile accepts authored file input without a Python
/// frontend and preserves the Config-v2 envelope inside the CR spec.
#[test]
fn profile_manifest_dry_run_materializes_a_config_file_without_python() {
    let directory = tempfile::tempdir().expect("create native profile config");
    let config = directory.path().join("native-profile.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
randomSeed: 19
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
"#,
    )
    .expect("write native profile config");

    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--operator",
        "--name",
        "config-preview",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(output.status.code(), Some(0));
    assert_only_experimental_notice(&output.stderr);
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("native config dry-run JSON CR");
    assert_eq!(document["metadata"]["name"], "config-preview");
    assert_eq!(document["spec"]["randomSeed"], 19);
    assert_eq!(document["spec"]["benchmark"]["model"], "nvidia/Llama-4");
}

fn followup_sweep_document() -> serde_json::Value {
    serde_json::json!({
        "schemaVersion": "2.0", "variables": {"trials": 3, "floor": 2},
        "benchmark": {
            "model": "m", "endpoint": {"url": "http://localhost:8000"},
            "dataset": {"prompts": {"isl": 8, "osl": 4}},
            "phases": {"type": "concurrency", "requests": 1, "concurrency": 1}
        },
        "sweep": {"type": "grid", "parameters": {"phases.profiling.concurrency": [1]}},
        "multiRun": {"numRuns": 2, "convergence": {"metric": "ttft", "minRuns": 2, "threshold": 0.5}}
    })
}

fn followup_sweep_output(
    config: &std::path::Path,
    document: &serde_json::Value,
    generate: bool,
) -> Output {
    fs::write(config, serde_yaml::to_string(document).unwrap()).unwrap();
    let path = config.to_string_lossy();
    output_without_python(&[
        "kube",
        if generate { "generate" } else { "sweep" },
        if generate {
            "--operator"
        } else {
            "--manifest-dry-run"
        },
        "--config",
        &path,
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ])
}

#[test]
fn followup_sweep_policy_diagnostics_scrub_rendered_credentials_without_python() {
    let directory = tempfile::tempdir().unwrap();
    let mut document = followup_sweep_document();
    let canary = "FOLLOWUP_RENDERED_API_KEY_CANARY";
    document["benchmark"]["endpoint"]["apiKey"] = serde_json::json!(canary);
    document["multiRun"]["convergence"]["stat"] = serde_json::json!("{{ endpoint.apiKey }}");
    let output = followup_sweep_output(&directory.path().join("secret.yaml"), &document, false);
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("stat"), "{stderr}");
    assert!(
        !stderr.contains(canary),
        "credential reflected in diagnostic: {stderr}"
    );
}

#[test]
fn followup_sweep_rejects_threshold_template_before_publication_without_python() {
    let directory = tempfile::tempdir().unwrap();
    let mut document = followup_sweep_document();
    document["multiRun"]["convergence"]["threshold"] = serde_json::json!("{{ 0.5 }}");
    let output = followup_sweep_output(&directory.path().join("threshold.yaml"), &document, false);
    assert!(
        !output.status.success(),
        "published a string into a number-only CRD field"
    );
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains("threshold"));
}

#[test]
fn followup_generate_accepts_numeric_templates_without_python() {
    let directory = tempfile::tempdir().unwrap();
    for wrapped in [false, true] {
        let mut document = followup_sweep_document();
        document["multiRun"]["numRuns"] = serde_json::json!("{{ trials }}");
        document["multiRun"]["cooldownSeconds"] = serde_json::json!("{{ 30 }}");
        document["multiRun"]["confidenceLevel"] = serde_json::json!("{{ 0.9 }}");
        document["multiRun"]["convergence"]["minRuns"] = serde_json::json!("{{ floor }}");
        if wrapped {
            document = serde_json::json!({
                "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
                "metadata": {"name": "templated-generate"}, "spec": document,
            });
        }
        let output =
            followup_sweep_output(&directory.path().join("generate.yaml"), &document, true);
        assert!(
            output.status.success(),
            "wrapped={wrapped}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let published: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(published["kind"], "AIPerfSweep");
        assert_eq!(published["spec"]["multiRun"]["numRuns"], "{{ trials }}");
        assert_eq!(
            published["spec"]["multiRun"]["convergence"]["minRuns"],
            "{{ floor }}"
        );
    }
}

fn followup_snake_policy_document(expression: &str) -> serde_json::Value {
    let mut document = followup_sweep_document();
    document.as_object_mut().unwrap().remove("multiRun");
    document["multi_run"] = serde_json::json!({
        "num_runs": 2, "convergence": {"metric": "ttft", "min_runs": expression, "threshold": 0.5}
    });
    document
}

#[test]
fn followup_sweep_resolves_the_published_canonical_policy_context_without_python() {
    let directory = tempfile::tempdir().unwrap();
    let expression = "{{ multiRun.numRuns }}";
    let document = followup_snake_policy_document(expression);
    let output = followup_sweep_output(&directory.path().join("canonical.yaml"), &document, false);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let published: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(published["spec"].get("multi_run").is_none());
    assert_eq!(
        published["spec"]["multiRun"]["convergence"]["minRuns"],
        expression
    );
}

#[test]
fn followup_sweep_refuses_unpublished_authored_policy_context_without_python() {
    let directory = tempfile::tempdir().unwrap();
    let document = followup_snake_policy_document("{{ multi_run.num_runs }}");
    let output = followup_sweep_output(&directory.path().join("authored.yaml"), &document, false);
    assert!(
        !output.status.success(),
        "validated a context absent from the published manifest"
    );
    assert!(output.stdout.is_empty());
}

#[test]
fn profile_manifest_dry_run_preserves_lax_multi_run_with_benchmark_overrides_without_python() {
    let directory = tempfile::tempdir().unwrap();
    for wrapped in [false, true] {
        let spec = serde_json::json!({
            "schemaVersion": "2.0",
            "multiRun": {
                "numRuns": "1.0", "cooldownSeconds": "1_0.5",
                "confidenceLevel": "0.9", "setConsistentSeed": "yes",
                "varySeedPerTrial": "n", "disableWarmupAfterFirst": 1.0
            },
            "benchmark": {
                "model": "authored-model", "endpoint": {"url": "http://localhost:8000"},
                "dataset": {"prompts": {"isl": 8, "osl": 4}},
                "phases": {"type": "concurrency", "requests": 1, "concurrency": 1}
            }
        });
        let document = if wrapped {
            serde_json::json!({
                "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
                "metadata": {"name": "multi-run-override"}, "spec": spec
            })
        } else {
            spec
        };
        let config = directory.path().join(format!("multi-run-{wrapped}.yaml"));
        fs::write(&config, serde_yaml::to_string(&document).unwrap()).unwrap();
        for (flag, value, expected_model) in [
            ("--model", "cli-model", "cli-model"),
            ("--concurrency", "2", "authored-model"),
        ] {
            let output = output_without_python(&[
                "kube",
                "profile",
                "--manifest-dry-run",
                "--config",
                &config.to_string_lossy(),
                flag,
                value,
                "-n",
                "bench-ns",
            ]);
            assert_eq!(
                output.status.code(),
                Some(0),
                "wrapped={wrapped}, flag={flag}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let document: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
            assert_eq!(document["spec"]["benchmark"]["model"], expected_model);
        }
    }
}

#[test]
fn sweep_manifest_dry_run_renders_convergence_templates_without_python() {
    let directory = tempfile::tempdir().unwrap();
    let config = directory.path().join("templated-convergence.yaml");
    for floor_key in ["minRuns", "min_runs"] {
        for floor in [2, 3] {
            let document = serde_json::json!({
                "schemaVersion": "2.0", "variables": {"floor": floor},
                "benchmark": {
                    "model": "m", "endpoint": {"url": "http://localhost:8000"},
                    "dataset": {"prompts": {"isl": 8, "osl": 4}},
                    "phases": {"type": "concurrency", "requests": 1, "concurrency": 1}
                },
                "sweep": {"type": "grid", "parameters": {"phases.profiling.concurrency": [1]}},
                "multiRun": {"numRuns": 2, "convergence": {"metric": "ttft", floor_key: "{{ floor }}", "threshold": "0._5"}}
            });
            fs::write(&config, serde_yaml::to_string(&document).unwrap()).unwrap();
            let output = output_without_python(&[
                "kube",
                "sweep",
                "--manifest-dry-run",
                "--config",
                &config.to_string_lossy(),
                "-n",
                "bench-ns",
            ]);
            if floor == 2 {
                assert!(
                    output.status.success(),
                    "{}",
                    String::from_utf8_lossy(&output.stderr)
                );
                let document: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
                assert_eq!(
                    document["spec"]["multiRun"]["convergence"]["minRuns"],
                    "{{ floor }}"
                );
            } else {
                assert!(!output.status.success());
                assert!(output.stdout.is_empty());
                assert!(String::from_utf8_lossy(&output.stderr).contains("minRuns"));
            }
        }
    }
}

#[test]
fn sweep_manifest_dry_run_refuses_nonfinite_convergence_threshold_without_python() {
    let directory = tempfile::tempdir().unwrap();
    let config = directory.path().join("nonfinite-threshold.yaml");
    for threshold in ["NaN", "inf", "-inf", "1e999"] {
        let document = serde_json::json!({
            "schemaVersion": "2.0",
            "benchmark": {
                "model": "m", "endpoint": {"url": "http://localhost:8000"},
                "dataset": {"prompts": {"isl": 8, "osl": 4}},
                "phases": {"type": "concurrency", "requests": 1, "concurrency": 1}
            },
            "sweep": {"type": "grid", "parameters": {"phases.profiling.concurrency": [1]}},
            "multiRun": {"numRuns": 2, "convergence": {"metric": "ttft", "minRuns": 2, "threshold": threshold}}
        });
        fs::write(&config, serde_yaml::to_string(&document).unwrap()).unwrap();
        let output = output_without_python(&[
            "kube",
            "sweep",
            "--manifest-dry-run",
            "--config",
            &config.to_string_lossy(),
            "-n",
            "bench-ns",
        ]);
        assert!(!output.status.success(), "accepted {threshold}");
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8_lossy(&output.stderr).contains("threshold"));
    }
}

/// Explicit CLI values are typed overlays on the selected benchmark owners;
/// Kubernetes wrapper fields never become a second source of defaults.
#[test]
fn profile_manifest_dry_run_overlays_model_and_url_on_config_without_python() {
    let directory = tempfile::tempdir().expect("create native overlay config");
    let config = directory.path().join("native-overlay.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: authored-model
  endpoint: {url: http://authored.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
"#,
    )
    .expect("write native overlay config");

    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--operator",
        "--name",
        "overlay-preview",
        "--config",
        &config.to_string_lossy(),
        "--model",
        "cli-model",
        "--url",
        "http://cli.example.test:8000",
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(output.status.code(), Some(0));
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("native overlay dry-run JSON CR");
    assert_eq!(document["spec"]["benchmark"]["model"], "cli-model");
    assert_eq!(
        document["spec"]["benchmark"]["endpoint"]["urls"][0],
        "http://cli.example.test:8000"
    );
}

/// A CR wrapper carries deployment policy beside Config-v2 authoring.  The
/// native materializer must consume only the latter, while retaining all
/// wrapper fields on the submitted CR.
#[test]
fn profile_manifest_dry_run_materializes_a_wrapped_cr_without_python() {
    let directory = tempfile::tempdir().expect("create wrapped CR fixture");
    let config = directory.path().join("wrapped-job.yaml");
    fs::write(
        &config,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata: {name: authored-name}
spec:
  image: registry.authored.example/aiperf:old
  timeoutSeconds: 30
  scheduling: {queueName: benchmark}
  schemaVersion: "2.0"
  randomSeed: 19
  benchmark:
    model: authored-model
    endpoint: {url: http://authored.example.test:8000}
    dataset: {prompts: {isl: 8, osl: 4}}
    phases: {type: concurrency, requests: 1, concurrency: 1}
"#,
    )
    .expect("write wrapped CR fixture");

    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--operator",
        "--name",
        "wrapped-preview",
        "--config",
        &config.to_string_lossy(),
        "--model",
        "cli-model",
        "--url",
        "http://cli.example.test:8000",
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("native wrapped CR dry-run JSON");
    assert_eq!(document["metadata"]["name"], "wrapped-preview");
    assert_eq!(document["spec"]["image"], "registry.example/aiperf:latest");
    assert_eq!(
        document["spec"]["timeoutSeconds"].as_f64(),
        Some(30.0),
        "typed CR serialization preserves timeoutSeconds numerically"
    );
    assert_eq!(document["spec"]["scheduling"]["queueName"], "benchmark");
    assert_eq!(document["spec"]["benchmark"]["model"], "cli-model");
    assert_eq!(
        document["spec"]["benchmark"]["endpoint"]["urls"][0],
        "http://cli.example.test:8000"
    );
}

/// An authored CR's `metadata.name` is the fallback when `--name`
/// is not passed (pinned ai-dynamo/aiperf @ 62510dc2b:
/// `kube_options.name or cr_name or generate_benchmark_name`). Dropping it
/// silently renamed the submitted CR.
#[test]
fn profile_manifest_dry_run_falls_back_to_authored_cr_name_without_python() {
    let directory = tempfile::tempdir().expect("create named CR fixture");
    let config = directory.path().join("named-job.yaml");
    fs::write(
        &config,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata: {name: authored-name}
spec:
  image: registry.authored.example/aiperf:old
  schemaVersion: "2.0"
  benchmark:
    model: authored-model
    endpoint: {url: http://authored.example.test:8000}
    dataset: {prompts: {isl: 8, osl: 4}}
    phases: {type: concurrency, requests: 1, concurrency: 1}
"#,
    )
    .expect("write named CR fixture");

    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "registry.override.example/aiperf:new",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("native named CR dry-run JSON");
    assert_eq!(
        document["metadata"]["name"], "authored-name",
        "the authored metadata.name must be the fallback when --name is absent"
    );
    assert_eq!(document["metadata"]["namespace"], "bench-ns");
    assert_eq!(
        document["spec"]["image"], "registry.override.example/aiperf:new",
        "--image overrides the authored image (precedence unchanged)"
    );
}

#[test]
fn direct_kube_commands_default_schema_version_in_bare_config() {
    let directory = tempfile::tempdir().expect("create config fixture");
    let path = directory
        .path()
        .canonicalize()
        .expect("canonicalize config directory")
        .join("bare.yaml");
    fs::write(
        &path,
        "benchmark:\n  model: org/model\n  endpoint: {url: http://llm.example.test:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n",
    )
    .expect("write config without schemaVersion");
    for leaf in ["profile", "generate"] {
        let mut args = vec![
            "kube",
            leaf,
            "--no-operator",
            "--config",
            path.to_str().expect("UTF-8 config path"),
            "--name",
            "default-version",
            "--image",
            "registry.example/aiperf:latest",
            "-n",
            "bench-ns",
        ];
        if leaf == "profile" {
            args.push("--manifest-dry-run");
        }
        let output = output_without_python_or_kubeconfig(&args);
        assert_eq!(output.status.code(), Some(0), "{leaf}: {output:?}");
        let documents = serde_yaml::Deserializer::from_slice(&output.stdout)
            .map(|document| serde_json::Value::deserialize(document).expect("YAML document"))
            .collect::<Vec<_>>();
        assert!(
            documents
                .iter()
                .any(|document| document["kind"] == "JobSet"),
            "{leaf}: {documents:?}"
        );
        assert!(
            documents.iter().any(|document| {
                document["kind"] == "ConfigMap" && document["data"]["run_config.json"].is_string()
            }),
            "{leaf} must export the materialized run: {documents:?}"
        );
    }
}

/// Direct mode remains an offline, GitOps-safe preview. Its stdout is a YAML
/// stream of the exact resource kinds that a real direct submission owns.
#[test]
fn profile_direct_manifest_dry_run_emits_manifest_stream_without_python() {
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--no-operator",
        "--name",
        "direct-preview",
        "--model",
        "nvidia/Llama-4",
        "--url",
        "http://llm.example.test:8000",
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(output.status.code(), Some(0));
    assert_only_experimental_notice(&output.stderr);
    let documents = serde_yaml::Deserializer::from_slice(&output.stdout)
        .map(|document| serde_json::Value::deserialize(document).expect("YAML document"))
        .collect::<Vec<_>>();
    // One run Secret, narrowly projected by role key, accompanies the JobSet.
    assert_eq!(documents.len(), 5);
    assert_eq!(documents[0]["kind"], "Role");
    assert_eq!(documents[1]["kind"], "RoleBinding");
    assert_eq!(documents[2]["kind"], "ConfigMap");
    assert_eq!(documents[3]["kind"], "Secret");
    assert_eq!(documents[4]["kind"], "JobSet");
    for (index, kind) in ["Role", "RoleBinding", "ConfigMap", "Secret", "JobSet"]
        .iter()
        .enumerate()
    {
        assert_eq!(
            documents[index]["metadata"]["namespace"], "bench-ns",
            "every direct document must carry the resolved namespace ({kind})"
        );
    }
    assert!(documents[2]["data"]["run_config.json"].is_string());
    assert_eq!(documents[4]["metadata"]["name"], "aiperf-direct-preview");
    assert_eq!(
        documents[4]["metadata"]["labels"]["aiperf.nvidia.com/job-id"],
        "direct-preview"
    );
    assert_eq!(
        documents[4]["spec"]["replicatedJobs"][0]["template"]["metadata"]["labels"],
        serde_json::json!({"aiperf.nvidia.com/job-id": "direct-preview", "aiperf.nvidia.com/role": "controller"})
    );
    assert_eq!(
        documents[4]["spec"]["replicatedJobs"][1]["template"]["metadata"]["labels"],
        serde_json::json!({"aiperf.nvidia.com/job-id": "direct-preview", "aiperf.nvidia.com/role": "worker"})
    );
    // JobSet v1alpha2 nesting: the replicatedJob's template.spec is
    // the batch/v1 JobSpec; the pod spec lives at the JobSpec's own template.
    let controller =
        &documents[4]["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]["spec"];
    let worker = &documents[4]["spec"]["replicatedJobs"][1]["template"]["spec"]["template"]["spec"];
    assert_eq!(
        controller["containers"][0]["ports"][0],
        serde_json::json!({"name": "api", "containerPort": 9090, "protocol": "TCP"})
    );
    assert_eq!(
        controller["containers"][1]["args"],
        serde_json::json!(["--kube-direct-results-server", "/run/aiperf-direct"])
    );
    assert_eq!(
        controller["containers"][1]["ports"][0],
        serde_json::json!({"name": "results", "containerPort": 9091, "protocol": "TCP"})
    );
    assert_eq!(
        controller["containers"][0]["volumeMounts"][1]["mountPath"],
        "/results"
    );
    assert_eq!(
        controller["containers"][1]["volumeMounts"][0]["mountPath"],
        "/results"
    );
    let run: serde_json::Value = serde_json::from_str(
        documents[2]["data"]["run_config.json"]
            .as_str()
            .expect("direct run config"),
    )
    .expect("canonical direct run config");
    assert_eq!(run["projection"]["run"]["artifact_dir"], "/results");
    // Only the controller mounts the credential-bearing run-config
    // ConfigMap (it renders `/config/run_config.json`); the worker reads env
    // only and must carry neither the volume nor the mount.
    assert_eq!(
        controller["volumes"][0]["configMap"]["name"],
        "aiperf-direct-preview-config"
    );
    assert_eq!(
        controller["containers"][0]["volumeMounts"][0]["mountPath"],
        "/config/run_config.json"
    );
    assert_eq!(
        controller["containers"][0]["volumeMounts"][0]["subPath"],
        "run_config.json"
    );
    assert_eq!(
        controller["containers"][0]["volumeMounts"][0]["readOnly"],
        true
    );
    assert!(
        worker["volumes"]
            .as_array()
            .is_none_or(|volumes| volumes.iter().all(|volume| volume["name"] != "config")),
        "the worker pod must not reference the run-config ConfigMap"
    );
    assert!(
        worker["containers"][0]["volumeMounts"]
            .as_array()
            .is_none_or(|mounts| mounts.iter().all(|mount| mount["name"] != "config")),
        "the worker container must not mount run-config"
    );
}

/// The authored CR image is the fallback when `--image` is not passed
/// (pinned ai-dynamo/aiperf @ 62510dc2b: the flag overrides when given,
/// the CR's spec.image applies otherwise).
#[test]
fn profile_manifest_dry_run_falls_back_to_authored_cr_image_without_python() {
    let directory = tempfile::tempdir().expect("create imaged CR fixture");
    let config = directory.path().join("imaged-job.yaml");
    fs::write(
        &config,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata: {name: imaged-job}
spec:
  image: registry.authored.example/aiperf:old
  schemaVersion: "2.0"
  benchmark:
    model: authored-model
    endpoint: {url: http://authored.example.test:8000}
    dataset: {prompts: {isl: 8, osl: 4}}
    phases: {type: concurrency, requests: 1, concurrency: 1}
"#,
    )
    .expect("write imaged CR fixture");

    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("native imaged CR dry-run JSON");
    assert_eq!(
        document["spec"]["image"], "registry.authored.example/aiperf:old",
        "the authored spec.image must be retained when --image is absent"
    );
}

/// Bare single-component image references (`aiperf:latest`,
/// docker.io library shorthand) are well-formed OCI references the oracle
/// accepts; the direct-mode gate must not reject them as malformed.
#[test]
fn profile_direct_manifest_dry_run_accepts_a_bare_library_image_without_python() {
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--no-operator",
        "--name",
        "direct-bare-image",
        "--model",
        "nvidia/Llama-4",
        "--url",
        "http://llm.example.test:8000",
        "--image",
        "aiperf:latest",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let documents = serde_yaml::Deserializer::from_slice(&output.stdout)
        .map(|document| serde_json::Value::deserialize(document).expect("YAML document"))
        .collect::<Vec<_>>();
    assert_eq!(documents.len(), 5, "4 + one run Secret");
    assert_eq!(documents[4]["kind"], "JobSet");
}

#[test]
fn profile_direct_manifest_dry_run_materializes_config_before_mounting_without_python() {
    let directory = tempfile::tempdir().expect("create direct Config-v2 fixture");
    let config = directory.path().join("direct.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: authored-model
  endpoint: {url: http://authored.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
"#,
    )
    .expect("write direct Config-v2 fixture");

    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--no-operator",
        "--name",
        "direct-config",
        "--config",
        &config.to_string_lossy(),
        "--model",
        "cli-model",
        "--url",
        "http://cli.example.test:8000",
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let documents = serde_yaml::Deserializer::from_slice(&output.stdout)
        .map(|document| serde_json::Value::deserialize(document).expect("YAML document"))
        .collect::<Vec<_>>();
    let run: serde_json::Value = serde_json::from_str(
        documents[2]["data"]["run_config.json"]
            .as_str()
            .expect("resolved private run JSON"),
    )
    .expect("decode resolved private run");
    let run_json = serde_json::to_string(&run).expect("re-encode resolved private run");
    assert!(run_json.contains("cli-model"));
    assert!(run_json.contains("http://cli.example.test:8000"));
    assert!(!run_json.contains("authored-model"));
}

/// The oracle caps CLI `--name` at 40 characters
/// (`validate_dns_label(v, "name", max_length=40)`);
/// native allowed 63, accepting names the oracle rejects, and names ≥42
/// produce direct-mode pod hostnames (`aiperf-<name>-controller-0-0`) longer
/// than the 63-char DNS-label limit.
#[test]
fn profile_rejects_a_name_over_forty_characters_without_python() {
    let long_name = "a".repeat(41);
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--operator",
        "--name",
        &long_name,
        "--model",
        "nvidia/Llama-4",
        "--url",
        "http://llm.example.test:8000",
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8(output.stderr).expect("name error is UTF-8");
    assert!(
        stderr.contains("40"),
        "the rejection must name the 40-character cap: {stderr}"
    );

    let accepted_name = "a".repeat(40);
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--operator",
        "--name",
        &accepted_name,
        "--model",
        "nvidia/Llama-4",
        "--url",
        "http://llm.example.test:8000",
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "a 40-character name is the oracle's accepted maximum: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// `--model`/`--url` overrides on the `-f` CR path must apply to
/// canonically-authored CRs (`models:`, `endpoint.urls:`), not only the
/// singular shorthand keys (oracle: overrides apply through
/// `apply_cli_overrides` regardless of authored shape).
#[test]
fn profile_applies_overrides_to_canonical_cr_fields_without_python() {
    let directory = tempfile::tempdir().expect("create canonical CR fixture");
    let config = directory.path().join("canonical-job.yaml");
    fs::write(
        &config,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata: {name: canonical-job}
spec:
  image: registry.authored.example/aiperf:old
  schemaVersion: "2.0"
  benchmark:
    models: [authored-model]
    endpoint:
      urls: [http://authored.example.test:8000]
    datasets:
      - name: main
        type: synthetic
        prompts: {isl: {mean: 550}, osl: {mean: 128}}
    phases:
      - name: profiling
        type: concurrency
        requests: 5
        concurrency: 2
"#,
    )
    .expect("write canonical CR fixture");

    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "--model",
        "cli-model",
        "--url",
        "http://cli.example.test:8000",
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("native canonical CR dry-run JSON");
    let benchmark = &document["spec"]["benchmark"];
    let model_hit = serde_json::to_string(benchmark).expect("encode benchmark");
    assert!(
        model_hit.contains("cli-model"),
        "the --model override must reach the canonical models field: {model_hit}"
    );
    assert_eq!(
        benchmark["endpoint"]["urls"][0], "http://cli.example.test:8000",
        "the --url override must reach the canonical urls list"
    );
}

/// A sweep-bearing config is refused by `kube profile` with sweep
/// routing guidance (oracle `_check_no_sweep_keys`/`_check_resolved_config_for_sweep`)
/// — native previewed an AIPerfJob CR carrying `spec.sweep`
/// that its own submit path then rejects.
#[test]
fn profile_refuses_a_sweep_bearing_config_without_python() {
    let directory = tempfile::tempdir().expect("create sweep config fixture");
    let config = directory.path().join("plain-sweep.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
sweep:
  parameters:
    benchmark.phases.0.concurrency: [1, 2]
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
"#,
    )
    .expect("write sweep config fixture");

    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(1),
        "stdout: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    let stderr = String::from_utf8(output.stderr).expect("sweep refusal is UTF-8");
    assert!(
        stderr.contains("sweep"),
        "the refusal must name the sweep controller path: {stderr}"
    );
}

/// An AIPerfSweep CR fed to `kube profile` is refused with the kind
/// and remedy named, not a misleading
/// schemaVersion error.
#[test]
fn profile_names_an_aiperfsweep_cr_in_its_refusal_without_python() {
    let directory = tempfile::tempdir().expect("create sweep CR fixture");
    let config = directory.path().join("sweep-cr.yaml");
    fs::write(
        &config,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfSweep
metadata: {name: authored-sweep}
spec:
  image: registry.example/aiperf:latest
  schemaVersion: "2.0"
  benchmark:
    model: nvidia/Llama-4
    endpoint: {url: http://llm.example.test:8000}
    dataset: {prompts: {isl: 8, osl: 4}}
    phases: {type: concurrency, requests: 1, concurrency: 1}
"#,
    )
    .expect("write sweep CR fixture");

    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).expect("sweep CR refusal is UTF-8");
    assert!(
        stderr.contains("AIPerfSweep"),
        "the refusal must name the kind: {stderr}"
    );
}

/// `generate` is the GitOps spelling of the exact same native renderer used
/// by profile dry-run, not a second manifest implementation.
#[test]
fn generate_operator_matches_profile_manifest_dry_run_without_python() {
    let common = [
        "--operator",
        "--name",
        "generate-preview",
        "--model",
        "nvidia/Llama-4",
        "--url",
        "http://llm.example.test:8000",
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench-ns",
    ];
    let mut profile_args = vec!["kube", "profile", "--manifest-dry-run"];
    profile_args.extend(common);
    let mut generate_args = vec!["kube", "generate"];
    generate_args.extend(common);
    let profile = output_without_python(&profile_args);
    let generated = output_without_python(&generate_args);
    assert_eq!(profile.status.code(), Some(0));
    assert_eq!(generated.status.code(), Some(0));
    // Both log the experimental notice; its leading timestamp differs.
    let untimed = |stderr: &[u8]| {
        String::from_utf8_lossy(stderr)
            .lines()
            .map(|line| {
                line.split_once(' ')
                    .map_or(line, |(_, rest)| rest)
                    .to_owned()
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(untimed(&generated.stderr), untimed(&profile.stderr));
    assert_only_experimental_notice(&profile.stderr);
    // Compare the DOCUMENTS, not the bytes. The two leaves deliberately use
    // different encodings, each matching its own oracle arm: `kube generate
    // --operator` emits block YAML (`yaml.dump(cr, sys.stdout)`) while `kube
    // profile --manifest-dry-run` emits two-space-indented JSON
    // (`orjson.dumps(cr, option=orjson.OPT_INDENT_2)`). Asserting byte equality
    // here would pin the port to one of them being wrong.
    let profile_doc: serde_json::Value =
        serde_yaml::from_slice(&profile.stdout).expect("profile dry-run document");
    let generated_doc: serde_json::Value =
        serde_yaml::from_slice(&generated.stdout).expect("generate document");
    assert_eq!(
        generated_doc, profile_doc,
        "generate and profile must render the same CR document"
    );
}

/// `kube show` is an offline inspect path. It must safely read a Job CR and
/// retain non-benchmark deployment fields without invoking Python. The display
/// copy keeps classifier-benign fields readable while tombstoning credentials
/// in headers, the free-form endpoint bag and the echoed status, so raw stdout
/// never carries their canaries. Schema fields that merely spell `auth` or
/// `session` and operator phase counters stay readable.
#[test]
fn show_renders_an_aiperf_job_without_python() {
    let directory = tempfile::tempdir().expect("create native show fixture");
    let fixture = directory.path().join("show-job.yaml");
    fs::write(
        &fixture,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata: {name: show-native, namespace: benchmark-ns}
spec:
  image: registry.example/aiperf:latest
  connectionsPerWorker: 200
  benchmark:
    model: native-model
    endpoint:
      url: http://localhost:8000/v1
      authType: sigv4
      sessionHeader: X-Correlation-ID
      headers:
        X-Api-Key: canary-x-api-key
        X-Normal: visible
      extra:
        private-key: canary-private-key
        access-key: canary-access-key
        x-custom-auth: canary-custom-auth
        access_key: canary-underscore-access-key
        private_key: canary-underscore-private-key
        sas_key: canary-underscore-sas-key
        temperature: 0.25
    phases: {type: concurrency, concurrency: 1, sessions: 100}
status:
  secret_token: canary-status-secret-token
  phases:
    profiling: {sessionsSent: 12, sessionsInFlight: 1}
"#,
    )
    .expect("write native show fixture");
    let output = output_without_python(&["kube", "show", "--path", &fixture.to_string_lossy()]);
    assert_eq!(output.status.code(), Some(0));
    assert!(output.stderr.is_empty());
    let document: serde_json::Value =
        serde_yaml::from_slice(&output.stdout).expect("native show YAML");
    assert_eq!(document["kind"], "AIPerfJob");
    assert_eq!(document["metadata"]["namespace"], "benchmark-ns");
    assert_eq!(document["spec"]["connectionsPerWorker"], 200);
    let raw_stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        !raw_stdout.contains("canary-x-api-key"),
        "a credential header must not reach stdout: {raw_stdout}"
    );
    assert!(
        raw_stdout.contains("X-Normal: visible"),
        "a benign header must stay readable: {raw_stdout}"
    );
    for canary in [
        "canary-private-key",
        "canary-access-key",
        "canary-custom-auth",
        "canary-underscore-access-key",
        "canary-underscore-private-key",
        "canary-underscore-sas-key",
    ] {
        assert!(
            !raw_stdout.contains(canary),
            "an endpoint.extra credential must not reach stdout: {raw_stdout}"
        );
    }
    assert!(
        !raw_stdout.contains("canary-status-secret-token"),
        "a token-named status credential must not reach stdout: {raw_stdout}"
    );
    let endpoint = &document["spec"]["benchmark"]["endpoint"];
    assert_eq!(endpoint["extra"]["private-key"], "<redacted>");
    assert_eq!(endpoint["extra"]["private_key"], "<redacted>");
    assert_eq!(endpoint["extra"]["temperature"], 0.25);
    assert_eq!(endpoint["authType"], "sigv4");
    assert_eq!(endpoint["sessionHeader"], "X-Correlation-ID");
    assert_eq!(document["spec"]["benchmark"]["phases"]["sessions"], 100);
    assert_eq!(document["status"]["secret_token"], "<redacted>");
    assert_eq!(
        document["status"]["phases"]["profiling"]["sessionsSent"],
        12
    );
    assert_eq!(
        document["status"]["phases"]["profiling"]["sessionsInFlight"],
        1
    );
}

#[test]
fn show_rejects_aliases_before_decoding_the_job_yaml() {
    let directory = tempfile::tempdir().expect("create native show fixtures");
    for (name, benchmark) in [
        (
            "alias-job.yaml",
            "  benchmark: {model: &m native-model, copied: *m}\n",
        ),
        (
            "bom-flow-job.yaml",
            "  benchmark:\n    models: [\n\u{feff}&m native-model,\n\u{feff}*m\n    ]\n",
        ),
        (
            "multiline-flow-job.yaml",
            "  benchmark:\n    models: [\"hello\n      world\", &m native-model, *m]\n",
        ),
    ] {
        let path = directory.path().join(name);
        let source = format!(
            "apiVersion: aiperf.nvidia.com/v1alpha1\nkind: AIPerfJob\nmetadata: {{name: alias-show}}\nspec:\n{benchmark}"
        );
        fs::write(&path, source).expect("write native show fixture");
        let output = output_without_python(&["kube", "show", "--path", &path.to_string_lossy()]);
        assert_eq!(output.status.code(), Some(1), "{name}: {output:?}");
        assert!(output.stdout.is_empty(), "{name}: {output:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr)
                .contains("AIPerfJob YAML anchors and aliases are not supported"),
            "{name}: {output:?}"
        );
    }
}

/// The oracle requires only `kind: AIPerfJob` plus a mapping `spec.benchmark`
/// and re-emits the authored document with `sort_keys=False`. Decoding the
/// strict typed model rejected any unadvertised spec key, and a `serde_json`
/// round-trip alphabetized the subtrees; the round-trip must preserve the
/// authored document and its key order.
#[test]
fn show_round_trips_unknown_spec_fields_in_authored_order_without_python() {
    let directory = tempfile::tempdir().expect("create native show fixture");
    let fixture = directory.path().join("round-trip.yaml");
    fs::write(
        &fixture,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata:
  namespace: benchmark-ns
  name: show-native
spec:
  scheduling:
    nodeSelector:
      zone: us-east-1
  benchmark:
    model: native-model
  unadvertisedPolicy: keep-me
  image: registry.example/aiperf:latest
"#,
    )
    .expect("write native show fixture");
    let output = output_without_python(&["kube", "show", "--path", &fixture.to_string_lossy()]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stderr.is_empty());
    let stdout = String::from_utf8(output.stdout).expect("show output is UTF-8");
    // The unadvertised spec key the strict typed decode rejected round-trips.
    assert!(stdout.contains("unadvertisedPolicy: keep-me"), "{stdout}");
    // Authored key order is preserved, not alphabetized. `serde_yaml::Mapping`
    // is an `IndexMap`, so its key iteration is the authored order.
    let authored: serde_yaml::Value =
        serde_yaml::from_slice(stdout.as_bytes()).expect("native show YAML");
    let spec = authored
        .as_mapping()
        .and_then(|root| root.get(serde_yaml::Value::String("spec".to_owned())))
        .and_then(serde_yaml::Value::as_mapping)
        .expect("spec mapping");
    let spec_keys = spec
        .keys()
        .map(|key| key.as_str().unwrap_or_default())
        .collect::<Vec<_>>();
    assert_eq!(
        spec_keys,
        ["scheduling", "benchmark", "unadvertisedPolicy", "image"],
        "{stdout}"
    );
    // The document still parses and keeps its values.
    let document: serde_json::Value =
        serde_yaml::from_slice(stdout.as_bytes()).expect("native show YAML");
    assert_eq!(document["spec"]["unadvertisedPolicy"], "keep-me");
    assert_eq!(
        document["spec"]["scheduling"]["nodeSelector"]["zone"],
        "us-east-1"
    );
    assert_eq!(document["metadata"]["namespace"], "benchmark-ns");
}

/// Both CRDs declare `spec.schemaVersion` with `default: '2.0'`
/// (`crd-aiperfjob.yaml`, `crd-aiperfsweep.yaml`), so the apiserver fills the
/// value in for a CR that omits it and `kubectl apply` of such a file
/// succeeds. The offline leaves decode the authored file before any apiserver
/// defaulting runs, so they must apply the same default instead of refusing a
/// manifest the cluster accepts. The bare-config and sweep paths already did;
/// the wrapped-CR job path and `kube validate` did not.
#[test]
fn validate_and_generate_apply_the_crd_schema_version_default() {
    let directory = tempfile::tempdir().expect("create schemaVersion fixture");
    let job = directory.path().join("no-schema.yaml");
    fs::write(
        &job,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata: {name: no-schema}
spec:
  benchmark:
    model: m
    endpoint: {url: http://127.0.0.1:1}
    dataset: {prompts: {isl: 8, osl: 4}}
    phases: {type: concurrency, concurrency: 1, requests: 1}
"#,
    )
    .expect("write schemaVersion fixture");

    let output = output_without_python(&["kube", "validate", &job.to_string_lossy()]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "validate must accept a CR the CRD defaults: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator",
        "--config",
        &job.to_string_lossy(),
        "-n",
        "bench",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "generate must accept a CR the CRD defaults: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_yaml::from_slice(&output.stdout).expect("generate operator YAML");
    assert_eq!(document["spec"]["schemaVersion"], "2.0");

    // The CR-unwrapped sweep arm reads the same authored spec, so it applies
    // the same default instead of failing on the missing key.
    let sweep = directory.path().join("no-schema-sweep.yaml");
    fs::write(
        &sweep,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata: {name: no-schema-sweep}
spec:
  benchmark:
    model: m
    endpoint: {url: http://127.0.0.1:9, type: chat, streaming: true}
    dataset: {prompts: {isl: 8, osl: 4}}
    phases: {type: concurrency, concurrency: 1, requests: 1}
  sweep:
    type: grid
    parameters:
      phases.profiling.concurrency: [1, 2]
"#,
    )
    .expect("write schemaVersion sweep fixture");
    let output = output_without_python(&[
        "kube",
        "sweep",
        "--manifest-dry-run",
        "--config",
        &sweep.to_string_lossy(),
        "--name",
        "no-schema-sweep",
        "-n",
        "bench",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "sweep must accept a CR the CRD defaults: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("sweep manifest preview JSON");
    assert_eq!(document["spec"]["schemaVersion"], "2.0");
}

/// The encoded authoring path must apply the same CRD `schemaVersion` default.
///
/// `KubeLeafArgs::new` selects `encoded` whenever a benchmark CLI override or a
/// Config-v2 environment overlay is present (`kube.rs` `encoded = ...`), and
/// that path bypasses `build_operator_job_document`'s unencoded builder and
/// reaches `project_inner`, which extracts the CR's Config-v2 authoring with the
/// strict `config_v2_authoring_from_kube_spec`. Both CRDs declare
/// `spec.schemaVersion` with `default: '2.0'`, so a CR that omits it is valid on
/// the cluster and must not be refused just because an override was passed.
#[test]
fn encoded_generate_applies_the_crd_schema_version_default() {
    let directory = tempfile::tempdir().expect("create schemaVersion fixture");
    let job = directory.path().join("no-schema.yaml");
    fs::write(
        &job,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata: {name: no-schema}
spec:
  benchmark:
    model: m
    endpoint: {url: http://127.0.0.1:1}
    dataset: {prompts: {isl: 8, osl: 4}}
    phases: {type: concurrency, concurrency: 1, requests: 1}
"#,
    )
    .expect("write schemaVersion fixture");

    // `--total-workers` is a benchmark CLI override, so it forces the encoded
    // path (`encoded = ... || deploy.total_workers.is_some()`).
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator",
        "--config",
        &job.to_string_lossy(),
        "--total-workers",
        "1",
        "-n",
        "bench",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "encoded generate must accept a CR the CRD defaults: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_yaml::from_slice(&output.stdout).expect("generate operator YAML");
    assert_eq!(document["spec"]["schemaVersion"], "2.0");
}

/// A *bare* Config-v2 document (no `apiVersion`/`kind` wrapper) that omits
/// `schemaVersion` must be accepted by the encoded authoring path too.
///
/// The oracle's `AIPerfConfig.schema_version` declares `default="2.0"`, so
/// `aiperf kube validate` (the documented preflight), `kube sweep --config`,
/// and `kube generate --operator --config <bare>` without a benchmark flag all
/// accept the file. Only the encoder — selected by any benchmark CLI override
/// or `--total-workers` — compiled it through the strict Config-v2 decoder,
/// which has no default, so adding an unrelated flag to a working command made
/// the same file fail with `missing field 'schemaVersion'`.
#[test]
fn encoded_generate_accepts_a_bare_config_without_schemaversion() {
    let directory = tempfile::tempdir().expect("create bare-config fixture");
    let bare = directory.path().join("bare-no-schema.yaml");
    fs::write(
        &bare,
        r#"benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 10, concurrency: 1}
"#,
    )
    .expect("write bare-config fixture");

    // The same file passes the documented preflight, so the encoded leaves
    // below are refusing a document the product already blesses.
    let validated = output_without_python(&["kube", "validate", &bare.to_string_lossy()]);
    assert_eq!(
        validated.status.code(),
        Some(0),
        "validate must accept the bare config: {}",
        String::from_utf8_lossy(&validated.stderr)
    );

    // `--concurrency` is a benchmark CLI override, so it selects the encoded
    // path (`encoded = invocation.benchmark_flags_authored || ...`).
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator",
        "--config",
        &bare.to_string_lossy(),
        "--concurrency",
        "2",
        "-n",
        "bench",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "encoded generate must accept a bare config without schemaVersion: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_yaml::from_slice(&output.stdout).expect("generate operator YAML");
    assert_eq!(document["spec"]["schemaVersion"], "2.0");
    // The override still wins over the authored value: the default must not
    // turn the encoded document into the document-only compile. The encoder
    // writes `phases` as the canonical phase list.
    assert_eq!(
        document["spec"]["benchmark"]["phases"][0]["concurrency"],
        serde_json::json!(2)
    );
}

/// Encoded leaves retain the authored source directory, filter deployment
/// siblings, and accept both explicit schema spellings as well as the default.
#[test]
fn encoded_kube_leaves_preserve_source_paths_and_deployment_siblings() {
    let directory = tempfile::tempdir().expect("config fixture");
    let config = directory.path().join("authoring.yaml");
    fs::write(directory.path().join("plot.yaml"), "visualization: {}\n").unwrap();
    for schema in ["", "schemaVersion: '2.0'\n", "schema_version: '2.0'\n"] {
        fs::write(&config, format!(
            "{schema}benchmark:\n  model: m\n  endpoint: {{url: http://127.0.0.1:1}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\nplot: plot.yaml\npodTemplate: {{nodeSelector: {{fixture: source}}}}\nimagePullPolicy: Always\n"
        )).unwrap();
        for leaf in ["generate", "profile"] {
            let mut args = vec![
                "kube",
                leaf,
                "--operator",
                "--config",
                config.to_str().unwrap(),
                "--concurrency",
                "2",
                "--name",
                "source",
                "-n",
                "bench",
            ];
            if leaf == "profile" {
                args.push("--manifest-dry-run");
            }
            let output = output_without_python(&args);
            assert!(
                output.status.success(),
                "{leaf}, {schema}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let document: serde_json::Value = serde_yaml::from_slice(&output.stdout).unwrap();
            assert_eq!(document["spec"]["schemaVersion"], "2.0");
            assert_eq!(
                document["spec"]["podTemplate"]["nodeSelector"]["fixture"],
                "source"
            );
        }
    }
    fs::write(&config, "benchmark:\n  endpoint: {}\n").unwrap();
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator",
        "--config",
        config.to_str().unwrap(),
        "--concurrency",
        "2",
        "-n",
        "bench",
    ]);
    assert!(!output.status.success());
    let diagnostic = String::from_utf8_lossy(&output.stderr);
    assert!(
        diagnostic.contains(config.to_str().unwrap()),
        "{diagnostic}"
    );
    assert!(
        !diagnostic.contains("aiperf-kube-"),
        "the diagnostic must name the authored config path, not a temporary copy: {diagnostic}"
    );
}

#[test]
fn encoded_kube_config_tilde_keeps_relative_plot_origin() {
    let home = tempfile::tempdir().expect("isolated authored home");
    fs::write(home.path().join("plot.yaml"), "visualization: {}\n").unwrap();
    fs::write(
        home.path().join("authoring.yaml"),
        "benchmark:\n  model: m\n  endpoint: {url: http://127.0.0.1:1}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\nplot: plot.yaml\n",
    )
    .unwrap();
    let empty_path = tempfile::tempdir().unwrap();
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "kube",
        "generate",
        "--operator",
        "--config",
        "~/authoring.yaml",
        "--concurrency",
        "2",
        "-n",
        "bench",
    ])
    .env("HOME", home.path())
    .env("USERPROFILE", home.path())
    .env("PATH", empty_path.path())
    .env_remove("PYTHONPATH")
    .env_remove("AIPERF_PYTHON")
    .output()
    .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn direct_kube_leaves_accept_the_schema_version_default_without_encoder() {
    let directory = tempfile::tempdir().expect("config fixture");
    let config = directory.path().join("direct-default.yaml");
    fs::write(&config, "benchmark:\n  model: m\n  endpoint: {url: http://127.0.0.1:1}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n").unwrap();
    for leaf in ["generate", "profile"] {
        let mut args = vec![
            "kube",
            leaf,
            "--no-operator",
            "--config",
            config.to_str().unwrap(),
            "--name",
            "direct-default",
            "--image",
            "registry.example/aiperf:latest",
            "-n",
            "bench",
        ];
        if leaf == "profile" {
            args.push("--manifest-dry-run");
        }
        let output = output_without_python(&args);
        assert!(
            output.status.success(),
            "{leaf}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let documents = serde_yaml::Deserializer::from_slice(&output.stdout)
            .map(|document| serde_json::Value::deserialize(document).unwrap())
            .collect::<Vec<_>>();
        assert!(
            documents
                .iter()
                .any(|document| document["kind"] == "JobSet")
        );
    }
}

/// Sweep authoring uses the Config-v2 base benchmark plus a separate typed
/// `spec.sweep` owner; it must not bury the axis declaration in benchmark.
#[test]
fn sweep_manifest_dry_run_hoists_config_sweep_without_python() {
    let directory = tempfile::tempdir().expect("create native sweep fixture");
    let fixture = directory.path().join("native-sweep.yaml");
    fs::write(
        &fixture,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
sweep:
  type: grid
  parameters: {phases.profiling.concurrency: [1, 2]}
"#,
    )
    .expect("write native sweep fixture");
    let output = output_without_python(&[
        "kube",
        "sweep",
        "--manifest-dry-run",
        "--config",
        &fixture.to_string_lossy(),
        "--name",
        "native-sweep",
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(output.status.code(), Some(0));
    assert_only_experimental_notice(&output.stderr);
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("native sweep dry-run JSON");
    assert_eq!(document["kind"], "AIPerfSweep");
    assert_eq!(document["metadata"]["name"], "native-sweep");
    assert_eq!(document["spec"]["sweep"]["type"], "grid");
    assert_eq!(document["spec"]["benchmark"]["model"], "nvidia/Llama-4");
    assert_eq!(
        document["spec"]["benchmark"]["sweep"],
        serde_json::Value::Null
    );
}

#[test]
fn sweep_manifest_dry_run_refuses_literal_credentials_without_secret_refs() {
    const CANARY: &str = "sweep-static-credential-canary";
    for endpoint in [
        format!("{{url: http://llm.example.test:8000, api_key: {CANARY}}}"),
        format!(
            "{{url: http://llm.example.test:8000, headers: {{Authorization: 'Bearer {CANARY}'}}}}"
        ),
        format!("{{url: 'http://user:{CANARY}@llm.example.test:8000'}}"),
        format!("{{url: 'http://llm.example.test:8000?api_key={CANARY}'}}"),
    ] {
        for secret_transport in [false, true] {
            let directory = tempfile::tempdir().unwrap();
            let fixture = directory.path().join("credential-sweep.yaml");
            let transport = if secret_transport {
                "podTemplate:\n  env:\n    - name: AIPERF_INJECTED_SECRET_SLOTS\n      valueFrom:\n        secretKeyRef: {name: sweep-private, key: slots}\n"
            } else {
                ""
            };
            let spec: serde_json::Value = serde_yaml::from_str(&format!(
                "schemaVersion: \"2.0\"\nbenchmark:\n  model: nvidia/Llama-4\n  endpoint: {endpoint}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, requests: 1, concurrency: 1}}\nsweep:\n  type: grid\n  parameters: {{phases.profiling.concurrency: [1, 2]}}\n{transport}"
            ))
            .unwrap();
            fs::write(
                &fixture,
                serde_yaml::to_string(&serde_json::json!({
                    "apiVersion": "aiperf.nvidia.com/v1alpha1",
                    "kind": "AIPerfJob",
                    "metadata": {"name": "credential-sweep"},
                    "spec": spec,
                }))
                .unwrap(),
            )
            .unwrap();
            let output = output_without_python(&[
                "kube",
                "sweep",
                "--manifest-dry-run",
                "--config",
                &fixture.to_string_lossy(),
                "--name",
                "credential-sweep",
                "--image",
                "registry.example/aiperf:latest",
                "-n",
                "bench-ns",
            ]);
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                !stdout.contains(CANARY),
                "public manifest exposed a credential"
            );
            assert!(!stderr.contains(CANARY), "diagnostic exposed a credential");
            assert_eq!(output.status.success(), secret_transport, "{stderr}");
            if secret_transport {
                let document: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
                assert_eq!(
                    document["spec"]["podTemplate"]["env"][0]["valueFrom"]["secretKeyRef"],
                    serde_json::json!({"name": "sweep-private", "key": "slots"})
                );
            } else {
                assert!(stderr.contains("Secret-backed"), "{stderr}");
            }
        }
    }
}

/// The sweep path embeds the authored benchmark verbatim; its
/// keys get the same advertised-spelling normalization as the job path, or
/// the apiserver prunes `connection_reuse` at admission while the local
/// coordinate validation (which decodes both spellings) still passed.
#[test]
fn sweep_manifest_normalizes_authored_snake_case_benchmark_keys() {
    let directory = tempfile::tempdir().expect("create native sweep fixture");
    let fixture = directory.path().join("snake-sweep.yaml");
    fs::write(
        &fixture,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000, connection_reuse: never}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
sweep:
  type: grid
  parameters: {phases.profiling.concurrency: [1, 2]}
"#,
    )
    .expect("write native sweep fixture");
    let output = output_without_python(&[
        "kube",
        "sweep",
        "--manifest-dry-run",
        "--config",
        &fixture.to_string_lossy(),
        "--name",
        "snake-sweep",
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("native sweep dry-run JSON");
    let endpoint = &document["spec"]["benchmark"]["endpoint"];
    assert_eq!(
        endpoint["connectionReuse"],
        serde_json::json!("never"),
        "the authored snake key is normalized to the advertised spelling: {document}"
    );
    assert!(
        endpoint.get("connection_reuse").is_none(),
        "the unadvertised spelling must not ride the CR: {document}"
    );
}

#[test]
fn sweep_manifest_dry_run_preserves_multirun_outside_benchmark_without_python() {
    let directory = tempfile::tempdir().expect("create native multirun fixture");
    let fixture = directory.path().join("native-multirun.yaml");
    fs::write(
        &fixture,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
sweep: {type: grid, parameters: {phases.profiling.concurrency: [1]}}
multiRun: {numRuns: 3, cooldownSeconds: 2}
"#,
    )
    .expect("write native multirun fixture");
    let output = output_without_python(&[
        "kube",
        "sweep",
        "--manifest-dry-run",
        "--config",
        &fixture.to_string_lossy(),
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("native multirun JSON");
    assert_eq!(document["spec"]["multiRun"]["numRuns"], 3);
    assert_eq!(document["spec"]["multiRun"]["cooldownSeconds"], 2);
    assert_eq!(
        document["spec"]["benchmark"]["multiRun"],
        serde_json::Value::Null
    );
}

/// The sweep leaf mounts the oracle `KubeOptions` deployment flags
/// (oracle mounts the full `KubeOptions`; `_assemble_spec`
/// deep-merges `to_deployment_config()` into the sweep CR spec). Each flag
/// lands where the oracle put it, and the sweep controller projects every one
/// onto the child AIPerfJobs (kube_roles sweep child projection). The
/// integration suite submits sweeps with exactly these flags
/// (`_submit_sweep`).
#[test]
fn sweep_manifest_dry_run_renders_deployment_flags_without_python() {
    let directory = tempfile::tempdir().expect("create native sweep fixture");
    let fixture = directory.path().join("deploy-flags-sweep.yaml");
    fs::write(
        &fixture,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
sweep:
  type: grid
  parameters: {phases.profiling.concurrency: [1, 2]}
"#,
    )
    .expect("write native sweep fixture");
    let output = output_without_python(&[
        "kube",
        "sweep",
        "--manifest-dry-run",
        "--config",
        &fixture.to_string_lossy(),
        "--name",
        "deploy-flags-sweep",
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench-ns",
        "--kube-context",
        "bench-cluster",
        "--image-pull-policy",
        "Always",
        "--ttl-seconds",
        "600",
        "--node-selector",
        "gpu=true",
        "--tolerations",
        r#"[{"key": "nvidia.com/gpu", "operator": "Exists"}]"#,
        "--queue-name",
        "my-queue",
        "--priority-class",
        "high",
        "--annotations",
        "team=bench",
        "--labels",
        "owner=perf",
        "--image-pull-secrets",
        "regcred",
        "--env-vars",
        "FOO=bar",
        "--env-from-secrets",
        "API_KEY=llm-secret/key",
        "--secret-mounts",
        r#"[{"name": "creds", "mount_path": "/etc/secrets"}]"#,
        "--service-account",
        "bench-sa",
        "--detach",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("native sweep dry-run JSON");
    let spec = &document["spec"];
    assert_eq!(spec["imagePullPolicy"], "Always");
    assert_eq!(spec["ttlSecondsAfterFinished"], 600);
    assert_eq!(spec["scheduling"]["queueName"], "my-queue");
    assert_eq!(spec["scheduling"]["priorityClass"], "high");
    let pod = &spec["podTemplate"];
    assert_eq!(pod["nodeSelector"]["gpu"], "true");
    assert_eq!(
        pod["tolerations"][0],
        serde_json::json!({"key": "nvidia.com/gpu", "operator": "Exists"})
    );
    assert_eq!(pod["annotations"]["team"], "bench");
    assert_eq!(pod["labels"]["owner"], "perf");
    assert_eq!(pod["imagePullSecrets"][0]["name"], "regcred");
    assert_eq!(pod["serviceAccountName"], "bench-sa");
    let env = pod["env"].as_array().expect("podTemplate env is an array");
    assert!(
        env.iter()
            .any(|entry| entry["name"] == "FOO" && entry["value"] == "bar"),
        "env-vars entry missing: {env:?}"
    );
    assert!(
        env.iter().any(|entry| entry["name"] == "API_KEY"
            && entry["valueFrom"]["secretKeyRef"]
                == serde_json::json!({"name": "llm-secret", "key": "key"})),
        "env-from-secrets entry missing: {env:?}"
    );
    assert_eq!(pod["volumes"][0]["secret"]["secretName"], "creds");
    assert_eq!(pod["volumeMounts"][0]["mountPath"], "/etc/secrets");
}

/// A flagless sweep render carries none of the deployment keys: the overlay
/// is presence-guarded, so the no-flag manifest keeps its exact prior shape.
#[test]
fn sweep_manifest_dry_run_without_deployment_flags_renders_no_deployment_keys_without_python() {
    let directory = tempfile::tempdir().expect("create native sweep fixture");
    let fixture = directory.path().join("plain-sweep.yaml");
    fs::write(
        &fixture,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
sweep:
  type: grid
  parameters: {phases.profiling.concurrency: [1, 2]}
"#,
    )
    .expect("write native sweep fixture");
    let output = output_without_python(&[
        "kube",
        "sweep",
        "--manifest-dry-run",
        "--config",
        &fixture.to_string_lossy(),
        "--name",
        "plain-sweep",
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("native sweep dry-run JSON");
    let spec = document["spec"].as_object().expect("spec is a mapping");
    for key in [
        "imagePullPolicy",
        "ttlSecondsAfterFinished",
        "podTemplate",
        "scheduling",
    ] {
        assert!(
            !spec.contains_key(key),
            "flagless render must not carry {key}: {spec:?}"
        );
    }
}

/// Oracle parity (62510dc2b `_split_bare_yaml`): the sweep leaf
/// accepts the pre-envelope flat body shape — the remaining document becomes
/// `spec.benchmark` and envelope-only keys stay at the spec level. Native
/// fills `schemaVersion: "2.0"`, which the operator-side materializer
/// requires in the CR spec (`config_v2_authoring_from_kube_spec`). This is
/// the shape the test suite authors.
#[test]
fn sweep_manifest_dry_run_wraps_a_flat_body_without_python() {
    let directory = tempfile::tempdir().expect("create flat sweep fixture");
    let fixture = directory.path().join("flat-sweep.yaml");
    fs::write(
        &fixture,
        r#"models: {items: [{name: mock-model}]}
endpoint: {urls: ["http://llm.example.test:8000/v1"]}
datasets: [{name: main, type: synthetic, entries: 10, prompts: {isl: {mean: 550}}}]
phases: [{name: profiling, type: concurrency, concurrency: 1, requests: 5}]
tokenizer: {name: gpt2}
runtime: {ui: none}
sweep:
  type: grid
  parameters: {phases.profiling.concurrency: [1, 2]}
randomSeed: 42
"#,
    )
    .expect("write flat sweep fixture");
    let output = output_without_python(&[
        "kube",
        "sweep",
        "--manifest-dry-run",
        "--config",
        &fixture.to_string_lossy(),
        "--name",
        "flat-sweep",
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("flat sweep dry-run JSON");
    let spec = &document["spec"];
    assert_eq!(spec["schemaVersion"], "2.0");
    assert_eq!(spec["randomSeed"], 42);
    assert_eq!(
        spec["benchmark"]["models"]["items"][0]["name"],
        "mock-model"
    );
    assert_eq!(spec["benchmark"]["runtime"]["ui"], "none");
    // `tokenizer` contains the `token` fragment but is a CRD `type: object`;
    // a substring redaction replaced it with a string and the preview stopped
    // being apply-able.
    assert_eq!(
        spec["benchmark"]["tokenizer"]["name"], "gpt2",
        "the authored tokenizer object must survive redaction: {document}"
    );
    assert_eq!(spec["benchmark"]["phases"][0]["concurrency"], 1);
    assert_eq!(spec["sweep"]["type"], "grid");
    assert_eq!(
        spec["sweep"]["parameters"]["phases.profiling.concurrency"][1],
        2
    );
    assert!(
        document["spec"]["benchmark"].get("sweep").is_none(),
        "the sweep block must not nest under benchmark: {document}"
    );
}

/// Fixture body shared by the convergence routing tests: one grid axis plus a
/// `multiRun` carrying an adaptive-trial convergence clause.
const CONVERGENCE_SWEEP_FIXTURE: &str = r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
sweep:
  type: grid
  parameters: {phases.profiling.concurrency: [1, 2]}
multiRun:
  numRuns: 5
  convergence: {metric: time_to_first_token, stat: p99, minRuns: 2, threshold: 0.05, mode: ci_width}
"#;

fn run_convergence_sweep_dry_run(fixture_body: &str) -> Output {
    let directory = tempfile::tempdir().expect("create convergence sweep fixture");
    let fixture = directory.path().join("convergence-sweep.yaml");
    fs::write(&fixture, fixture_body).expect("write convergence sweep fixture");
    output_without_python(&[
        "kube",
        "sweep",
        "--manifest-dry-run",
        "--config",
        &fixture.to_string_lossy(),
        "--name",
        "convergence-sweep",
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench-ns",
    ])
}

/// Oracle parity (pinned ai-dynamo/aiperf @ 62510dc2b): a convergence sweep
/// with no explicit iteration order is rerouted to `iterationOrder: independent`
/// at submit time, because trial-outer repeated mode cannot decide that a cell
/// has converged before scheduling its next trial and the order otherwise
/// defaults to repeated. Native additionally warns on stderr; the oracle fill
/// is silent.
#[test]
fn sweep_manifest_dry_run_fills_independent_iteration_order_for_convergence_without_python() {
    let output = run_convergence_sweep_dry_run(CONVERGENCE_SWEEP_FIXTURE);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8(output.stderr).expect("warning is UTF-8");
    assert!(
        stderr.contains("iterationOrder=independent"),
        "missing reroute warning: {stderr}"
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("convergence sweep dry-run JSON");
    assert_eq!(document["spec"]["sweep"]["iterationOrder"], "independent");
    assert_eq!(document["spec"]["multiRun"]["convergence"]["stat"], "p99");
}

/// Oracle parity (pinned ai-dynamo/aiperf @ 62510dc2b): an explicit `repeated`
/// iteration order combined with convergence is rejected outright with the
/// oracle's verbatim message; `SweepMode` is case-insensitive.
#[test]
fn sweep_manifest_dry_run_rejects_explicit_repeated_iteration_order_with_convergence_without_python()
 {
    for order_declaration in [
        "  iterationOrder: repeated",
        "  iteration_order: repeated",
        "  iterationOrder: Repeated",
    ] {
        let fixture = CONVERGENCE_SWEEP_FIXTURE.replace(
            "  parameters:",
            &format!("{order_declaration}\n  parameters:"),
        );
        let output = run_convergence_sweep_dry_run(&fixture);
        assert_eq!(
            output.status.code(),
            Some(1),
            "{order_declaration}: stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(output.stdout.is_empty(), "{order_declaration}: {output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains(
                "iteration_order='repeated' is incompatible with adaptive trial convergence (multi_run.convergence). Use 'independent' instead."
            ),
            "{order_declaration}: {stderr}"
        );
    }
}

/// An explicit `independent` order combined with convergence passes through
/// unchanged: no reroute warning and no injected or rewritten sweep keys.
#[test]
fn sweep_manifest_dry_run_passes_explicit_independent_order_with_convergence_through_without_python()
 {
    let fixture = CONVERGENCE_SWEEP_FIXTURE.replace(
        "  parameters:",
        "  iterationOrder: independent\n  parameters:",
    );
    let output = run_convergence_sweep_dry_run(&fixture);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("WARNING: static Kubernetes sweep trials are submitted concurrently"),
        "{stderr}"
    );
    assert!(
        !stderr.contains("rerouting to iterationOrder=independent"),
        "{stderr}"
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("independent sweep dry-run JSON");
    assert_eq!(
        document["spec"]["sweep"],
        serde_json::json!({
            "type": "grid",
            "iterationOrder": "independent",
            "parameters": {"phases.profiling.concurrency": [1, 2]},
        })
    );
}

/// Without convergence no iteration order is injected or rewritten. Static
/// scheduling limits are disclosed, without claiming a convergence reroute.
#[test]
fn sweep_manifest_dry_run_without_convergence_injects_no_iteration_order_without_python() {
    let multirun_only = CONVERGENCE_SWEEP_FIXTURE.replace(
        "  convergence: {metric: time_to_first_token, stat: p99, minRuns: 2, threshold: 0.05, mode: ci_width}\n",
        "",
    );
    let output = run_convergence_sweep_dry_run(&multirun_only);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("WARNING: static Kubernetes sweep trials are submitted concurrently"),
        "{stderr}"
    );
    assert!(
        !stderr.contains("rerouting to iterationOrder=independent"),
        "{stderr}"
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("multirun-only sweep dry-run JSON");
    assert_eq!(
        document["spec"]["sweep"],
        serde_json::json!({
            "type": "grid",
            "parameters": {"phases.profiling.concurrency": [1, 2]},
        })
    );

    let explicit_repeated =
        multirun_only.replace("  parameters:", "  iterationOrder: repeated\n  parameters:");
    let output = run_convergence_sweep_dry_run(&explicit_repeated);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("iterationOrder do not space or order them"),
        "{stderr}"
    );
    assert!(
        !stderr.contains("rerouting to iterationOrder=independent"),
        "{stderr}"
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("repeated sweep dry-run JSON");
    assert_eq!(document["spec"]["sweep"]["iterationOrder"], "repeated");
}

#[test]
fn sweep_manifest_dry_run_warns_for_sweep_block_cooldown_without_multirun() {
    for field in ["cooldownSeconds", "cooldown_seconds"] {
        let fixture = format!(
            "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint: {{url: http://localhost:8000}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, concurrency: 1, requests: 2}}\nsweep:\n  type: grid\n  {field}: 2\n  parameters:\n    phases.profiling.concurrency: [1, 2]\n"
        );
        let output = run_convergence_sweep_dry_run(&fixture);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(0), "{field}: {stderr}");
        assert!(
            stderr.contains("WARNING: static Kubernetes sweep trials are submitted concurrently"),
            "{field}: {stderr}"
        );
        let document: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(document["spec"]["sweep"][field], 2);
    }
}

/// A credential supplied through an environment reference must not leak out of
/// the two leaves that read the same bare Config-v2.
///
/// The two leaves answer differently by design, so they are asserted
/// separately:
///
/// - `kube validate` resolves `${VAR}` under the same isolation the
///   cluster-consuming leaves use (`docs/kubernetes/validate.md`: "the
///   consuming leaves resolve references under isolation, so a value the
///   submitter's own environment happens to supply is not a credential
///   `validate` may bless"). An undefaulted reference is therefore refused
///   *before* substitution, and the diagnostic is value-free by construction.
/// - `kube generate --no-operator` executes locally, so it does substitute the
///   reference; the substituted value reaches the typed decode error and must
///   be scrubbed there.
#[test]
fn kube_config_decode_errors_scrub_environment_credentials() {
    let secret = "sk-env-secret-abc123";
    let directory = tempfile::tempdir().expect("create scrub fixture");
    let config = directory.path().join("bare.yaml");
    fs::write(
        &config,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {url: \"http://127.0.0.1:8000\", streaming: \"${MY_API_TOKEN}\"}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n",
    )
    .expect("write bare Config-v2");
    let config = config.to_string_lossy().into_owned();
    let run = |args: &[&str]| {
        let empty_path = tempfile::tempdir().expect("create empty PATH directory");
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command
            .args(args)
            .env_remove("PYTHONPATH")
            .env_remove("AIPERF_PYTHON")
            .env("PATH", empty_path.path())
            .env("MY_API_TOKEN", secret);
        scrub_ambient_aiperf_env(&mut command);
        command.output().expect("run native aiperf binary")
    };

    // `kube validate`: refused under isolation, naming no value at all.
    let args = ["kube", "validate", "--files", config.as_str()];
    let output = run(&args);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_ne!(output.status.code(), Some(0), "{args:?}: {output:?}");
    assert!(
        !stdout.contains(secret) && !stderr.contains(secret),
        "{args:?} leaked: {output:?}"
    );
    assert!(
        stdout.contains("environment reference without a default"),
        "{args:?}: the isolated reference must be refused value-free: {output:?}"
    );

    // `kube generate --no-operator`: substitutes locally, so the substituted
    // value must be scrubbed out of the typed decode error.
    let args = [
        "kube",
        "generate",
        "--no-operator",
        "--image",
        "x:y",
        "--config",
        config.as_str(),
        "-n",
        "bench-ns",
    ];
    let output = run(&args);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_ne!(output.status.code(), Some(0), "{args:?}: {output:?}");
    assert!(
        !stdout.contains(secret) && !stderr.contains(secret),
        "{args:?} leaked: {output:?}"
    );
    assert!(
        stdout.contains("<redacted>") || stderr.contains("<redacted>"),
        "{args:?}: the substituted value must be scrubbed: {output:?}"
    );
}

/// Direct-mode `kube preflight` resolves Config-v2 references against the
/// submitter's environment exactly like `kube generate --no-operator`, so a
/// substituted credential can reach its typed-decode refusal. The leaf must
/// hold a secret scope across that resolution: without one the substituted
/// value is never recorded, and the decode error renders it verbatim.
#[test]
fn kube_preflight_decode_errors_scrub_environment_credentials() {
    const CANARY: &str = "demo-not-a-real-secret";
    let directory = tempfile::tempdir().expect("create scrub fixture");
    let config = directory.path().join("workers.yaml");
    fs::write(
        &config,
        "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint: {url: http://127.0.0.1:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\nruntime:\n  workers: '${DEMO_SECRET_TOKEN}'\n",
    )
    .expect("write bare Config-v2");
    let output = output_without_python_env(
        &[
            "kube",
            "preflight",
            "--mode",
            "direct",
            "--config",
            &config.to_string_lossy(),
            "-n",
            "bench-ns",
        ],
        &[("DEMO_SECRET_TOKEN", CANARY)],
    );
    // `runtime.workers` is a `u32`, so the substituted string is a typed
    // decode refusal, and that error must not carry the value.
    assert_ne!(output.status.code(), Some(0), "{output:?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stdout.contains(CANARY) && !stderr.contains(CANARY),
        "preflight leaked the substituted credential: {output:?}"
    );
    assert!(
        stdout.contains("<redacted>") || stderr.contains("<redacted>"),
        "the refusal must show the value was scrubbed, not omitted: {output:?}"
    );
}

/// Direct mode materializes in the submitter's shell, so a Config-v2
/// `${VAR:default}` reference in the envelope must resolve against the
/// submitter's environment — not against the operator's isolation policy.
/// Resolving it under isolation would silently use the authored default:
/// `MODEL=actual` with `benchmark.model: ${MODEL:fallback}` would produce
/// `fallback`. This is the direct-mode half of the policy split; a test that
/// only covered the operator path would not catch it.
#[test]
fn kube_generate_direct_resolves_a_defaulted_reference_from_the_submitter_environment() {
    let directory = tempfile::tempdir().expect("create direct env fixture");
    let config = directory.path().join("direct-env.yaml");
    fs::write(
        &config,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: ${MODEL:fallback-model}\n  endpoint: {url: http://127.0.0.1:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n",
    )
    .expect("write direct Config-v2");
    let output = output_without_python_env(
        &[
            "kube",
            "generate",
            "--no-operator",
            "--config",
            &config.to_string_lossy(),
            "--image",
            "aiperf:test",
            "-n",
            "bench-ns",
        ],
        &[("MODEL", "submitter-model")],
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(0), "{stdout}{stderr}");
    assert!(
        stdout.contains("submitter-model"),
        "direct mode must use the submitter's MODEL, not the authored default:\n{stdout}{stderr}"
    );
    assert!(
        !stdout.contains("fallback-model"),
        "the authored default must not replace an exported variable:\n{stdout}"
    );
}

/// The same policy, without a default: `${MODEL}` supplied by the submitter
/// must resolve in direct mode. Under operator isolation it fails closed with
/// `IsolatedConfigV2EnvironmentReference`, which is correct for the operator
/// path and wrong for the submitter's own shell.
#[test]
fn kube_generate_direct_resolves_a_defaultless_reference_from_the_submitter_environment() {
    let directory = tempfile::tempdir().expect("create direct env fixture");
    let config = directory.path().join("direct-env-nodefault.yaml");
    fs::write(
        &config,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: ${MODEL}\n  endpoint: {url: http://127.0.0.1:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n",
    )
    .expect("write direct Config-v2");
    let output = output_without_python_env(
        &[
            "kube",
            "generate",
            "--no-operator",
            "--config",
            &config.to_string_lossy(),
            "--image",
            "aiperf:test",
            "-n",
            "bench-ns",
        ],
        &[("MODEL", "submitter-model")],
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(0),
        "a supplied variable must resolve in direct mode:\n{stdout}{stderr}"
    );
    assert!(stdout.contains("submitter-model"), "{stdout}{stderr}");
}

/// Spawn one private native role, write `request` to its stdin, and collect
/// its output. Shared by every private-role test in this file (the
/// AIPerfJob materializer and the AIPerfSweep validator today) so the
/// spawn/env/stdin-write/wait boilerplate exists once.
fn spawn_private_role(flag: &str, request: &serde_json::Value, data_cap: Option<&str>) -> Output {
    spawn_private_role_with_env(flag, request, data_cap, &[])
}

fn spawn_private_role_with_env(
    flag: &str,
    request: &serde_json::Value,
    data_cap: Option<&str>,
    env: &[(&str, &str)],
) -> Output {
    use std::io::Write;
    use std::process::Stdio;
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .arg(flag)
        .env_remove("AIPERF_MATERIALIZER_MAX_DATA_BYTES")
        .env_remove("AIPERF_ENDPOINT_CHECK_TIMEOUT")
        .env_remove("AIPERF_ENDPOINT_CHECK_DNS_RETRIES")
        .env_remove("AIPERF_ENDPOINT_CHECK_DNS_RETRY_DELAY")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(cap) = data_cap {
        command.env("AIPERF_MATERIALIZER_MAX_DATA_BYTES", cap);
    }
    command.envs(env.iter().copied());
    // Resource-bomb controls retain the data cap as a safety net. If a fuel
    // guard regresses, the child can abort on allocation failure; suppress the
    // multi-GiB core dump that an unlimited core rlimit would otherwise write
    // into the package source tree.
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        // SAFETY: the closure runs between fork and exec and calls only
        // `setrlimit`, which is async-signal-safe; it touches no allocator
        // or lock state inherited from the parent.
        unsafe {
            command.pre_exec(|| {
                let no_core = libc::rlimit {
                    rlim_cur: 0,
                    rlim_max: 0,
                };
                if libc::setrlimit(libc::RLIMIT_CORE, &no_core) == 0 {
                    Ok(())
                } else {
                    Err(std::io::Error::last_os_error())
                }
            });
        }
    }
    let mut child = command
        .spawn()
        .unwrap_or_else(|error| panic!("spawn {flag}: {error}"));
    child
        .stdin
        .take()
        .unwrap_or_else(|| panic!("{flag} stdin"))
        .write_all(request.to_string().as_bytes())
        .unwrap_or_else(|error| panic!("write {flag} request: {error}"));
    child
        .wait_with_output()
        .unwrap_or_else(|error| panic!("wait for {flag}: {error}"))
}

fn spawn_private_role_without_input(flag: &str, data_cap: Option<&str>) -> Output {
    use std::process::Stdio;
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .arg(flag)
        .env_remove("AIPERF_MATERIALIZER_MAX_DATA_BYTES")
        .env_remove("AIPERF_ENDPOINT_CHECK_TIMEOUT")
        .env_remove("AIPERF_ENDPOINT_CHECK_DNS_RETRIES")
        .env_remove("AIPERF_ENDPOINT_CHECK_DNS_RETRY_DELAY")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(cap) = data_cap {
        command.env("AIPERF_MATERIALIZER_MAX_DATA_BYTES", cap);
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        // SAFETY: the closure runs between fork and exec and calls only
        // `setrlimit`, which is async-signal-safe; it touches no allocator
        // or lock state inherited from the parent.
        unsafe {
            command.pre_exec(|| {
                let no_core = libc::rlimit {
                    rlim_cur: 0,
                    rlim_max: 0,
                };
                if libc::setrlimit(libc::RLIMIT_CORE, &no_core) == 0 {
                    Ok(())
                } else {
                    Err(std::io::Error::last_os_error())
                }
            });
        }
    }
    let mut child = command
        .spawn()
        .unwrap_or_else(|error| panic!("spawn {flag}: {error}"));
    use wait_timeout::ChildExt as _;
    let exited = child
        .wait_timeout(Duration::from_secs(60))
        .unwrap_or_else(|error| panic!("bounded wait for {flag}: {error}"));
    if exited.is_none() {
        let _ = child.kill();
        let _ = child.wait();
        panic!("{flag} did not reject its cap within 60s");
    }
    child
        .wait_with_output()
        .unwrap_or_else(|error| panic!("wait for {flag}: {error}"))
}

/// An authenticated proxy stays out of the CR and restores through the same
/// native projection boundary as the other Secret-routed endpoint credentials.
#[cfg(feature = "distributed")]
#[test]
fn proxy_credentials_roundtrip_from_cli_manifest_to_native_restore() {
    use aiperf_core::protocol::controller::join::projection::LocalSecretSlots;
    const RAW: &str = "http://user:proxy-roundtrip-canary@proxy.test:3128";
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("proxy-config.yaml");
    fs::write(
        &path,
        format!(
            "schemaVersion: '2.0'\nrandomSeed: 42\nbenchmark:\n  model: m\n  tokenizer: {{name: builtin}}\n  endpoint: {{url: http://127.0.0.1:9, proxy: '{RAW}'}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n"
        ),
    )
    .unwrap();
    for leaf in ["generate", "profile"] {
        let mut args = vec![
            "kube",
            leaf,
            "--config",
            path.to_str().unwrap(),
            "--name",
            "proxy-roundtrip",
            "-n",
            "bench",
            "--env-from-secrets",
            "AIPERF_INJECTED_PROXY_URL=proxy-url/url",
        ];
        if leaf == "generate" {
            args.push("--operator");
        } else {
            args.push("--manifest-dry-run");
        }
        let output = output_without_python(&args);
        assert!(output.status.success(), "{leaf}: {output:?}");
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(!text.contains("proxy-roundtrip-canary"), "{text}");
        assert!(text.contains("<redacted>"), "{text}");
        let mut job: serde_json::Value = serde_yaml::from_slice(&output.stdout).unwrap();
        job["metadata"]["uid"] = serde_json::json!("roundtrip-job-uid");
        job["metadata"]["generation"] = serde_json::json!(1);
        job["metadata"]["creationTimestamp"] = serde_json::json!("2026-11-08T00:00:00Z");
        job["spec"]["skipEndpointCheck"] = serde_json::json!(true);
        let output = spawn_private_role("--kube-materialize-job", &job, None);
        assert!(output.status.success(), "{output:?}");
        assert!(!String::from_utf8_lossy(&output.stdout).contains("proxy-roundtrip-canary"));
        let materialized: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        let public = materialized["runConfig"].as_str().unwrap();
        let projection =
            aiperf_core::protocol::controller::decode_controller_projection(public.as_bytes())
                .unwrap();
        let mut private = LocalSecretSlots::default();
        assert!(!projection.secret_slots().is_empty());
        for slot in projection.secret_slots() {
            assert!(slot.path().ends_with("/proxy"), "unexpected slot: {slot:?}");
            private.insert(slot, RAW.to_owned()).unwrap();
        }
        let restored = projection
            .restore(&private)
            .expect("restore private proxy URL");
        assert_eq!(
            restored
                .cfg
                .endpoint
                .as_ref()
                .and_then(|endpoint| endpoint.proxy.as_deref()),
            Some(RAW)
        );
    }
}

/// Host pinning runs inside the real CLI producer. A credentialed URL still
/// requires Secret transport after it resolves, and the accepted manifest carries
/// only the redacted, content-pinned reference.
#[cfg(all(feature = "remote-datasets", feature = "distributed"))]
#[test]
fn sweep_secret_transport_refusal_makes_zero_origin_requests() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("loopback listener");
    listener
        .set_nonblocking(true)
        .expect("nonblocking origin listener");
    let address = listener.local_addr().expect("loopback address");
    let directory = tempfile::tempdir().expect("sweep credential fixture");
    let config = directory.path().join("sweep.yaml");
    let dataset = format!("http://{address}/data.jsonl?X-Amz-Signature=sweep-canary");
    fs::write(
        &config,
        format!(
            "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  tokenizer: {{name: builtin}}\n  endpoint: {{url: http://127.0.0.1:9}}\n  dataset: {{type: file, path: '{dataset}', format: mooncake_trace, sampling: sequential}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\nsweep:\n  type: scenarios\n  runs: [{{name: base}}]\n"
        ),
    )
    .expect("write sweep credential config");
    let cache = tempfile::tempdir().expect("create remote cache");
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args([
            "kube",
            "sweep",
            "--manifest-dry-run",
            "--config",
            config.to_str().expect("UTF-8 config path"),
            "--namespace",
            "bench",
        ])
        .env_remove("PYTHONPATH")
        .env_remove("AIPERF_PYTHON")
        .env("AIPERF_DATASET_REMOTE_CACHE_DIR", cache.path())
        .env("NO_PROXY", "127.0.0.1,localhost")
        .env("no_proxy", "127.0.0.1,localhost");
    scrub_ambient_aiperf_env(&mut command);
    let refused = command.output().expect("run sweep credential refusal");
    let diagnostics = format!(
        "{}{}",
        String::from_utf8_lossy(&refused.stdout),
        String::from_utf8_lossy(&refused.stderr)
    );
    assert!(!refused.status.success(), "{diagnostics}");
    assert!(
        diagnostics.contains("AIPERF_INJECTED_DATASET_URLS"),
        "{diagnostics}"
    );
    assert!(!diagnostics.contains("sweep-canary"), "{diagnostics}");
    assert!(
        matches!(
            listener.accept(),
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock
        ),
        "missing Secret transport must refuse before any dataset origin request"
    );
}

#[cfg(feature = "distributed")]
#[test]
fn private_sweep_admission_refuses_retained_variable_credentials() {
    let mut document = serde_json::json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfSweep",
        "metadata": {"name": "variable-custody", "namespace": "bench", "uid": "variable-uid", "generation": 1, "creationTimestamp": "2026-11-13T00:00:00Z"},
        "spec": {
            "schemaVersion": "2.0", "image": "aiperf:test", "skipEndpointCheck": true,
            "benchmark": {
                "model": "m", "tokenizer": {"name": "builtin"},
                "endpoint": {"url": "http://127.0.0.1:9"},
                "dataset": {"prompts": {"isl": 8, "osl": 4}},
                "phases": {"type": "concurrency", "concurrency": 1, "requests": 1}
            },
            "sweep": {"type": "scenarios", "runs": [{"name": "base"}]}
        }
    });
    for sweep in [
        serde_json::json!({"type": "scenarios", "runs": [{"name": "base"}]}),
        serde_json::json!({"type": "adaptive_search", "planner": "bayesian", "search_space": [{"path": "concurrency", "lo": 1, "hi": 4, "kind": "int"}], "objectives": [{"metric": "output_token_throughput", "stat": "avg", "direction": "maximize"}], "nInitialPoints": 1, "max_iterations": 2}),
    ] {
        document["spec"]["sweep"] = sweep;
        for variables in [
            serde_json::json!({"corpus": "https://bucket.test/data?X-Amz-Signature=variable-secret-canary"}),
            serde_json::json!({"db_password": 12345}),
            serde_json::json!({"db_password": true}),
            serde_json::json!({"hf_token": "variable-secret-canary"}),
        ] {
            document["spec"]["variables"] = variables;
            let output = spawn_private_role("--kube-validate-sweep", &document, None);
            assert!(!output.status.success());
            let diagnostic = format!(
                "{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(
                diagnostic.contains("sweep variables cannot carry credentials"),
                "{diagnostic}"
            );
            assert!(!diagnostic.contains("variable-secret-canary"));
            assert!(!diagnostic.contains("12345"));
        }
        document["spec"]["variables"] = serde_json::json!({"corpus": "https://bucket.test/public.jsonl", "enabled": true, "max_output_tokens": 12345});
        let accepted = spawn_private_role("--kube-validate-sweep", &document, None);
        assert!(accepted.status.success(), "{accepted:?}");
    }
}

/// A retained header exception must not undo whole-entry name masking in a preview.
#[test]
fn retained_header_preview_keeps_token_ancestor_entries_masked() {
    let directory = tempfile::tempdir().unwrap();
    for kind in ["grid", "zip"] {
        let config = directory.path().join(format!("masked-headers-{kind}.yaml"));
        let document = serde_json::json!({
            "schemaVersion":"2.0",
            "variables":{"headers":{"X-Trace":"visible"}},
            "benchmark":{
                "model":"m", "endpoint":{"url":"http://127.0.0.1:9"},
                "dataset":{"prompts":{"isl":8,"osl":4}},
                "phases":{"type":"concurrency","concurrency":1,"requests":1}
            },
            "sweep":{"type":kind,"parameters":{
                "variables.hftoken.headers":[{"X-Trace":"preview-ancestor-canary"}],
                "variables.headers":[{"X-Trace":"visible"}]
            }}
        });
        fs::write(&config, serde_yaml::to_string(&document).unwrap()).unwrap();
        let output = output_without_python(&[
            "kube",
            "sweep",
            "--config",
            config.to_str().unwrap(),
            "--manifest-dry-run",
            "--name",
            "masked-headers",
            "--image",
            "aiperf:test",
            "--namespace",
            "bench",
        ]);
        assert!(output.status.success(), "{kind}: {output:?}");
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(!text.contains("preview-ancestor-canary"), "{kind}: {text}");
        let preview: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(
            preview["spec"]["sweep"]["parameters"]["variables.hftoken.headers"],
            "<redacted>"
        );
        assert_eq!(
            preview["spec"]["sweep"]["parameters"]["variables.headers"],
            serde_json::json!([{"X-Trace":"visible"}])
        );
    }
}

/// Benign operational retained variables (`isl_tokens`, `osl_tokens`,
/// `max_tokens`) and their `variables.*` grid/zip axes, including an
/// object-valued `variables.headers` axis, must reach the emitted AIPerfSweep
/// with their exact values. Replay the actual emitted CR through
/// `kube validate` and the operator's own `--kube-validate-sweep` admission,
/// not a helper's output.
#[cfg(feature = "distributed")]
#[test]
fn benign_retained_token_variables_survive_the_executable_sweep_manifest() {
    let directory = tempfile::tempdir().expect("create config directory");
    let directory = directory
        .path()
        .canonicalize()
        .expect("canonicalize tempdir");
    for kind in ["grid", "zip"] {
        let config = directory.join(format!("retained-{kind}.yaml"));
        let osl_axis = if kind == "zip" { "[64, 96]" } else { "[64]" };
        fs::write(
            &config,
            format!(
                "schemaVersion: '2.0'\n\
                 variables: {{isl_tokens: 128, osl_tokens: 64, max_tokens: 32}}\n\
                 benchmark:\n  model: m\n  endpoint: {{url: http://127.0.0.1:9}}\n  \
                 dataset: {{prompts: {{isl: '{{{{ isl_tokens }}}}', osl: '{{{{ osl_tokens }}}}'}}}}\n  \
                 phases: {{type: concurrency, concurrency: 1, requests: 1}}\n\
                 sweep:\n  type: {kind}\n  parameters:\n    \
                 variables.isl_tokens: [128, 256]\n    variables.osl_tokens: {osl_axis}\n    \
                 variables.headers: [{{Accept: application/json}}, {{Accept: text/plain}}]\n"
            ),
        )
        .expect("write Config-v2 sweep");
        let output = output_without_python(&[
            "kube",
            "sweep",
            "--config",
            config.to_str().unwrap(),
            "--manifest-dry-run",
            "--name",
            "retained-tokens",
            "--image",
            "aiperf:test",
            "--namespace",
            "bench",
        ]);
        assert_eq!(
            output.status.code(),
            Some(0),
            "{kind}: stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let mut document: serde_json::Value =
            serde_json::from_slice(&output.stdout).expect("sweep manifest preview is JSON");
        assert_eq!(
            document["spec"]["variables"],
            serde_json::json!({"isl_tokens": 128, "osl_tokens": 64, "max_tokens": 32}),
            "{kind}: {document}"
        );
        let axes = &document["spec"]["sweep"]["parameters"];
        assert_eq!(axes["variables.isl_tokens"], serde_json::json!([128, 256]));
        assert_eq!(
            axes["variables.osl_tokens"],
            serde_json::from_str::<serde_json::Value>(osl_axis).unwrap()
        );
        assert_eq!(
            axes["variables.headers"],
            serde_json::json!([{"Accept": "application/json"}, {"Accept": "text/plain"}])
        );
        assert!(!document.to_string().contains("<redacted>"), "{document}");

        // The binary's own preflight accepts the CR it just emitted.
        let manifest = directory.join(format!("emitted-{kind}.json"));
        fs::write(&manifest, &output.stdout).expect("write emitted manifest");
        let validated = output_without_python(&["kube", "validate", manifest.to_str().unwrap()]);
        assert_eq!(
            validated.status.code(),
            Some(0),
            "{kind}: emitted manifest must pass kube validate; stdout: {} stderr: {}",
            String::from_utf8_lossy(&validated.stdout),
            String::from_utf8_lossy(&validated.stderr)
        );

        // The apiserver stamps identity; the operator's admission then runs
        // the same Config-v2 + sweep-plan validation as every reconcile.
        let metadata = document["metadata"]
            .as_object_mut()
            .expect("emitted CR has metadata");
        metadata.insert("namespace".to_owned(), serde_json::json!("bench"));
        metadata.insert("uid".to_owned(), serde_json::json!("retained-uid"));
        metadata.insert("generation".to_owned(), serde_json::json!(1));
        metadata.insert(
            "creationTimestamp".to_owned(),
            serde_json::json!("2026-12-17T00:00:00Z"),
        );
        let admitted = spawn_private_role("--kube-validate-sweep", &document, None);
        assert!(
            admitted.status.success(),
            "{kind}: stdout: {} stderr: {}",
            String::from_utf8_lossy(&admitted.stdout),
            String::from_utf8_lossy(&admitted.stderr)
        );
    }
}

#[cfg(all(feature = "remote-datasets", feature = "distributed"))]
#[test]
fn sweep_manifest_carries_public_and_shared_pins_through_operator_admission() {
    use std::io::{Read as _, Write as _};

    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("loopback listener");
    let address = listener.local_addr().expect("loopback address");
    let server = std::thread::spawn(move || {
        for _ in 0..9 {
            let (mut stream, _) = listener.accept().expect("accept");
            let mut buffer = [0_u8; 4096];
            let count = stream.read(&mut buffer).expect("read request");
            let request = String::from_utf8_lossy(&buffer[..count]);
            let (status, body) = if request.contains(".aiperf.json") {
                (
                    "200 OK",
                    "{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\",\"block_size\":128}",
                )
            } else {
                ("200 OK", "{\"timestamp\":1,\"input\":\"hello\"}\n")
            };
            write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nContent-Type: application/json\r\nETag: \"v1\"\r\nConnection: close\r\n\r\n{body}",
                body.len(),
            )
            .expect("write response");
        }
    });
    let directory = tempfile::tempdir().expect("sweep pin fixture");
    let invoke_output = |name: &str, config: &std::path::Path, secret: bool| {
        let cache = tempfile::tempdir().expect("create remote cache");
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        let mut args = vec![
            "kube",
            "sweep",
            "--manifest-dry-run",
            "--config",
            config.to_str().expect("UTF-8 config path"),
            "--name",
            name,
            "--namespace",
            "bench",
            "--image",
            "aiperf:test",
        ];
        if secret {
            args.extend([
                "--env-from-secrets",
                "AIPERF_INJECTED_DATASET_URLS=dataset-urls/urls",
            ]);
        }
        command
            .args(args)
            .env_remove("PYTHONPATH")
            .env_remove("AIPERF_PYTHON")
            .env("AIPERF_DATASET_REMOTE_CACHE_DIR", cache.path())
            .env("NO_PROXY", "127.0.0.1,localhost")
            .env("no_proxy", "127.0.0.1,localhost");
        scrub_ambient_aiperf_env(&mut command);
        command.output().expect("run sweep pin producer")
    };
    let invoke = |name: &str, config: &std::path::Path, secret: bool| {
        let output = invoke_output(name, config, secret);
        assert!(
            output.status.success(),
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            stderr.matches("WARN Remote Datasets:").count(),
            0,
            "HTTP sources without a recognized expiry pass without warnings: {stderr}"
        );
        output.stdout
    };
    let admit = |bytes: &[u8]| {
        let mut document: serde_json::Value = serde_json::from_slice(bytes).expect("sweep JSON");
        document["metadata"]["uid"] = serde_json::json!("sweep-pin-uid");
        document["metadata"]["generation"] = serde_json::json!(1);
        document["metadata"]["creationTimestamp"] = serde_json::json!("2026-11-13T00:00:00Z");
        let admitted = spawn_private_role("--kube-validate-sweep", &document, None);
        assert!(admitted.status.success(), "{admitted:?}");
        document
    };

    let first = format!("http://{address}/first.jsonl");
    let second = format!("http://{address}/second.jsonl");
    let public_config = directory.path().join("public.yaml");
    fs::write(
        &public_config,
        format!(
            "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  tokenizer: {{name: builtin}}\n  endpoint: {{url: http://127.0.0.1:9}}\n  datasets: [{{name: main, type: file, path: '{first}', format: mooncake_trace, sampling: sequential}}]\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\nsweep:\n  type: grid\n  parameters:\n    datasets.main.path: ['{first}', '{second}']\n"
        ),
    )
    .expect("write public sweep config");
    let public = admit(&invoke("public-pins", &public_config, false));
    let pins = public["spec"]["datasetPins"]
        .as_array()
        .expect("datasetPins");
    assert_eq!(pins.len(), 2, "{pins:?}");
    assert!(pins.iter().all(|variation| {
        variation["datasets"][0]["path"]
            .as_str()
            .is_some_and(|path| path.contains("#sha256="))
    }));

    let deferred_url = "http://127.0.0.1:9/deferred.jsonl";
    let deferred_config = directory.path().join("deferred-public.yaml");
    fs::write(
        &deferred_config,
        format!(
            "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  tokenizer: {{name: builtin}}\n  endpoint: {{url: http://127.0.0.1:9}}\n  datasets: [{{name: main, type: file, path: '{deferred_url}', format: mooncake_trace, sampling: sequential}}]\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\nsweep:\n  type: scenarios\n  runs: [{{name: first}}, {{name: second}}]\n"
        ),
    )
    .expect("write identical deferred public sweep config");
    let deferred = admit(&invoke(
        "identical-deferred-public",
        &deferred_config,
        false,
    ));
    assert!(deferred["spec"].get("datasetPins").is_none(), "{deferred}");
    let run_names = deferred["spec"]["sweep"]["runs"]
        .as_array()
        .expect("named sweep scenarios")
        .iter()
        .map(|run| run["name"].as_str().expect("scenario name"))
        .collect::<Vec<_>>();
    assert_eq!(run_names, ["first", "second"]);
    let dataset = &deferred["spec"]["benchmark"]["datasets"][0];
    assert_eq!(dataset["path"].as_str(), Some(deferred_url));
    assert_eq!(dataset["format"].as_str(), Some("mooncake_trace"));
    assert!(dataset.get("block_size").is_none(), "{dataset}");
    assert!(dataset["options"].get("block_size").is_none(), "{dataset}");
    assert!(!dataset.to_string().contains("#sha256="), "{dataset}");

    let other_deferred_url = "http://127.0.0.1:9/other.jsonl";
    let different_config = directory.path().join("different-deferred-public.yaml");
    fs::write(
        &different_config,
        format!(
            "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  tokenizer: {{name: builtin}}\n  endpoint: {{url: http://127.0.0.1:9}}\n  datasets: [{{name: main, type: file, path: '{deferred_url}', format: mooncake_trace, sampling: sequential}}]\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\nsweep:\n  type: grid\n  parameters:\n    datasets.main.path: ['{deferred_url}', '{other_deferred_url}']\n"
        ),
    )
    .expect("write differing deferred public sweep config");
    let refused = invoke_output("different-deferred-public", &different_config, false);
    let diagnostics = format!(
        "{}{}",
        String::from_utf8_lossy(&refused.stdout),
        String::from_utf8_lossy(&refused.stderr)
    );
    assert!(!refused.status.success(), "{diagnostics}");
    assert!(
        diagnostics.contains("differing deferred sweep coordinates have no shared dataset carrier"),
        "{diagnostics}"
    );
    assert!(
        !diagnostics.contains("deferred-public-canary"),
        "{diagnostics}"
    );

    let private_other_deferred_url = "http://127.0.0.1:9/deferred-public-canary.jsonl";
    let mut private_different = deferred;
    private_different["metadata"]["name"] = serde_json::json!("different-deferred-public");
    private_different["spec"]["sweep"] = serde_json::json!({
        "type": "grid",
        "parameters": {
            "datasets.main.path": [deferred_url, private_other_deferred_url]
        }
    });
    let private_refused = run_sweep_validator(&private_different);
    assert_eq!(
        private_refused.status.code(),
        Some(2),
        "{private_refused:?}"
    );
    let private_stdout = String::from_utf8_lossy(&private_refused.stdout);
    let private_stderr = String::from_utf8_lossy(&private_refused.stderr);
    assert!(
        !private_stdout.contains("deferred-public-canary"),
        "{private_stdout}"
    );
    assert!(
        !private_stderr.contains("deferred-public-canary"),
        "{private_stderr}"
    );
    let rejection: serde_json::Value =
        serde_json::from_str(&private_stdout).expect("closed private sweep rejection");
    assert_eq!(
        rejection["schemaVersion"],
        "aiperf.kube-config-rejection.v1"
    );
    assert_eq!(rejection["diagnostics"].as_array().map(Vec::len), Some(1));
    assert_eq!(rejection["diagnostics"][0]["path"], "");
    assert_eq!(rejection["diagnostics"][0]["code"], "invalid");
    assert_eq!(
        rejection["diagnostics"][0]["message"],
        "the rejection cause is not a closed Config-v2 diagnostic; its detail is withheld by the value-free redaction policy"
    );

    let shared_url = format!("http://{address}/shared.jsonl?X-Amz-Signature=shared-canary");
    let shared_config = directory.path().join("shared.yaml");
    fs::write(
        &shared_config,
        format!(
            "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  tokenizer: {{name: builtin}}\n  endpoint: {{url: http://127.0.0.1:9}}\n  datasets: [{{name: main, type: file, path: '{shared_url}', format: mooncake_trace, sampling: sequential}}]\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\nsweep:\n  type: scenarios\n  runs: [{{name: base}}]\n"
        ),
    )
    .expect("write shared sweep config");
    let shared = admit(&invoke("shared-pin", &shared_config, true));
    let dataset = &shared["spec"]["benchmark"]["datasets"][0];
    assert!(
        dataset["path"]
            .as_str()
            .is_some_and(|path| path.contains("#sha256="))
    );
    assert_eq!(dataset["block_size"], 128);
    assert!(!shared.to_string().contains("shared-canary"));
    server.join().expect("origin server");
}

#[cfg(all(feature = "remote-datasets", feature = "distributed"))]
#[test]
fn dataset_host_pinning_requires_secret_transport_and_renders_a_redacted_pin() {
    use std::io::{Read as _, Write as _};
    use std::sync::atomic::{AtomicUsize, Ordering};

    let requests = std::sync::Arc::new(AtomicUsize::new(0));
    let server_requests = requests.clone();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("loopback listener");
    let address = listener.local_addr().expect("loopback address");
    let server = std::thread::spawn(move || {
        for _ in 0..6 {
            let (mut stream, _) = listener.accept().expect("accept");
            server_requests.fetch_add(1, Ordering::SeqCst);
            let mut buffer = [0_u8; 4096];
            let count = stream.read(&mut buffer).expect("read request");
            let request = String::from_utf8_lossy(&buffer[..count]);
            let (status, body) = if request.contains(".aiperf.json") {
                (
                    "200 OK",
                    "{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\",\"block_size\":128}",
                )
            } else {
                ("200 OK", "{\"timestamp\":1,\"input\":\"hello\"}\n")
            };
            write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nContent-Type: application/json\r\nETag: \"v1\"\r\nConnection: close\r\n\r\n{body}",
                body.len(),
            )
            .expect("write response");
        }
    });
    let directory = tempfile::tempdir().expect("CLI host-pinning fixture");
    let config = directory.path().join("remote.yaml");
    let url = format!("http://{address}/data.jsonl?X-Amz-Signature=cli-canary");
    fs::write(
        &config,
        format!(
            "schemaVersion: '2.0'\nrandomSeed: 42\nbenchmark:\n  model: m\n  tokenizer: {{name: builtin}}\n  endpoint: {{url: http://127.0.0.1:9}}\n  dataset: {{type: file, path: '{url}', format: mooncake_trace, sampling: sequential}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n"
        ),
    )
    .expect("write remote dataset config");
    let invoke = |secret: bool, encoded: bool| {
        let empty_path = tempfile::tempdir().expect("create empty PATH directory");
        let cache = tempfile::tempdir().expect("create remote cache");
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        let mut args = vec![
            "kube",
            "generate",
            "--operator",
            "--config",
            config.to_str().expect("UTF-8 config path"),
            "--name",
            "dataset-host-pin",
            "-n",
            "bench",
        ];
        if encoded {
            args.extend(["--concurrency", "2"]);
        }
        if secret {
            args.extend([
                "--env-from-secrets",
                "AIPERF_INJECTED_DATASET_URLS=dataset-urls/urls",
            ]);
        }
        command
            .args(args)
            .env_remove("PYTHONPATH")
            .env_remove("AIPERF_PYTHON")
            .env("PATH", empty_path.path())
            .env("AIPERF_DATASET_REMOTE_CACHE_DIR", cache.path())
            .env("NO_PROXY", "127.0.0.1,localhost")
            .env("no_proxy", "127.0.0.1,localhost");
        scrub_ambient_aiperf_env(&mut command);
        command.output().expect("run native host-pinning producer")
    };

    let refused = invoke(false, false);
    let diagnostics = format!(
        "{}{}",
        String::from_utf8_lossy(&refused.stdout),
        String::from_utf8_lossy(&refused.stderr)
    );
    assert!(!refused.status.success(), "{diagnostics}");
    assert!(
        diagnostics.contains("AIPERF_INJECTED_DATASET_URLS"),
        "{diagnostics}"
    );
    assert!(diagnostics.contains("Secret-backed"), "{diagnostics}");
    assert!(!diagnostics.contains("cli-canary"), "{diagnostics}");
    assert_eq!(
        requests.load(Ordering::SeqCst),
        0,
        "Secret transport refusal must precede every remote request"
    );

    let accepted = invoke(true, false);
    let manifest = String::from_utf8_lossy(&accepted.stdout);
    assert!(
        accepted.status.success(),
        "{manifest}{}",
        String::from_utf8_lossy(&accepted.stderr)
    );
    assert!(manifest.contains("#sha256="), "{manifest}");
    assert_eq!(
        requests.load(Ordering::SeqCst),
        3,
        "accepted host pinning must resolve exactly one remote source"
    );
    assert!(manifest.contains("<redacted>"), "{manifest}");
    assert!(manifest.contains("dataset-urls"), "{manifest}");
    assert!(manifest.contains("block_size: 128"), "{manifest}");
    assert!(!manifest.contains("cli-canary"), "{manifest}");

    // A benchmark option selects the encoded-document arm. Host pinning then
    // writes the resolved private URL back into that already-redacted document;
    // the actual emitted CR must redact it again without losing the public pin.
    let encoded = invoke(true, true);
    assert!(
        encoded.status.success(),
        "{}{}",
        String::from_utf8_lossy(&encoded.stdout),
        String::from_utf8_lossy(&encoded.stderr)
    );
    let encoded_document: serde_json::Value =
        serde_yaml::from_slice(&encoded.stdout).expect("decode encoded host-pinned manifest");
    let encoded_path = encoded_document["spec"]["benchmark"]["dataset"]["path"]
        .as_str()
        .expect("encoded pinned dataset path");
    assert!(
        encoded_path.contains("X-Amz-Signature=<redacted>#sha256="),
        "encoded pin must be public and redacted after {} origin requests: {}\n{}",
        requests.load(Ordering::SeqCst),
        encoded_document["spec"]["benchmark"]["dataset"],
        String::from_utf8_lossy(&encoded.stderr)
    );
    assert_eq!(
        encoded_document["spec"]["benchmark"]["dataset"]["block_size"],
        128
    );
    assert!(
        !encoded_document.to_string().contains("cli-canary"),
        "the presigned URL canary must not survive in the encoded CR"
    );
    assert_eq!(
        requests.load(Ordering::SeqCst),
        6,
        "unencoded and encoded host pinning must each resolve one remote source"
    );

    let mut job: serde_json::Value =
        serde_yaml::from_slice(&accepted.stdout).expect("decode the accepted host-pinned manifest");
    job["metadata"]["uid"] = serde_json::json!("host-pin-job-uid");
    job["metadata"]["generation"] = serde_json::json!(1);
    job["metadata"]["creationTimestamp"] = serde_json::json!("2026-11-11T00:00:00Z");
    job["spec"]["skipEndpointCheck"] = serde_json::json!(true);
    let materialized = spawn_private_role("--kube-materialize-job", &job, None);
    assert!(materialized.status.success(), "{materialized:?}");
    let materialized_bytes = materialized.stdout;
    let materialized: serde_json::Value =
        serde_json::from_slice(&materialized_bytes).expect("decode materialized job");
    assert_eq!(materialized["remoteDataset"], serde_json::json!(true));
    let native = aiperf_kube::operator::handlers::create::parse_native_job_materialization(
        &materialized_bytes,
    )
    .expect("native operator materialization");
    let operator_jobset =
        aiperf_kube::operator::handlers::create::native_materialized_jobset_manifest(
            &job,
            "bench",
            "host-pin-job-uid",
            &native,
            aiperf_kube::operator::objects::environment::ManifestEnvironment::default(),
        )
        .expect("real materialization to operator JobSet");
    for role in operator_jobset["spec"]["replicatedJobs"]
        .as_array()
        .expect("operator roles")
    {
        let rendered = role.to_string();
        for expected in [
            "AIPERF_DISTRIBUTED_CONNECT_TIMEOUT_SECS",
            "AIPERF_DISTRIBUTED_REGISTER_TIMEOUT_SECS",
            "AIPERF_K8S_HEALTH_DATASET_DOWNLOAD_STARTUP_BUDGET_SECONDS",
            "/run/aiperf/remote-cache",
        ] {
            assert!(
                rendered.contains(expected),
                "missing {expected}: {rendered}"
            );
        }
    }
    let projection = aiperf_core::protocol::controller::decode_controller_projection(
        materialized["runConfig"]
            .as_str()
            .expect("controller run config")
            .as_bytes(),
    )
    .expect("decode controller projection");
    let mut private =
        aiperf_core::protocol::controller::join::projection::LocalSecretSlots::default();
    assert!(!projection.secret_slots().is_empty());
    for slot in projection.secret_slots() {
        assert!(slot.path().ends_with("/path"), "unexpected slot: {slot:?}");
        private
            .insert(slot, url.clone())
            .expect("private dataset URL");
    }
    let restored = projection
        .restore(&private)
        .expect("restore private dataset URL");
    let aiperf_core::config::model::dataset::Dataset::File(file) =
        &restored.cfg.datasets.as_ref().unwrap()[0]
    else {
        panic!("file dataset")
    };
    assert_eq!(file.options["block_size"], 128);
    let path = file.path.as_deref().expect("restored dataset path");
    assert!(
        path.starts_with(&format!("{url}#sha256=")),
        "restoration must retain both the Secret and public pin: {path}"
    );
    server.join().expect("loopback server thread");
}

/// Inspect the actual config-only operator POST, not its additionally redacted
/// preview, and carry its authored content pin through Secret URL restoration.
#[cfg(all(feature = "remote-datasets", feature = "distributed"))]
#[test]
fn operator_submission_redacts_authored_presigned_content_pin_before_storage() {
    use aiperf_core::protocol::controller::join::projection::LocalSecretSlots;
    use aiperf_engine::distributed::endpoint_credentials::capture_projection_credentials;
    use aiperf_test_support::env_guard::EnvVarRestore;
    use sha2::{Digest as _, Sha256};
    use std::io::{Read as _, Write as _};
    use std::sync::atomic::{AtomicUsize, Ordering};

    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::operator_submission_redacts_authored_presigned_content_pin_before_storage"
        ),
        &[
            ("AIPERF_INJECTED_API_KEY", None),
            ("AIPERF_INJECTED_HEADERS", None),
            ("AIPERF_INJECTED_ENDPOINT_URLS", None),
            ("AIPERF_INJECTED_PROXY_URL", None),
            ("AIPERF_INJECTED_DATASET_URLS", None),
            ("AIPERF_INJECTED_SECRET_SLOTS", None),
            ("OPENAI_API_KEY", None),
        ],
    ) {
        return;
    }

    struct Origin {
        address: std::net::SocketAddr,
        requests: std::sync::Arc<AtomicUsize>,
        server: Option<std::thread::JoinHandle<()>>,
    }
    impl Drop for Origin {
        fn drop(&mut self) {
            let mut wake = std::net::TcpStream::connect(self.address).expect("wake origin");
            wake.write_all(b"WAKE").expect("stop origin");
            self.server.take().unwrap().join().expect("origin thread");
        }
    }
    const BODY: &str = "{\"timestamp\":1,\"input\":\"hello\"}\n";
    const CANARY: &str = "operator-content-pin-canary";
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("origin listener");
    let address = listener.local_addr().expect("origin address");
    let requests = std::sync::Arc::new(AtomicUsize::new(0));
    let server_requests = requests.clone();
    let server = std::thread::spawn(move || {
        loop {
            let (mut stream, _) = listener.accept().expect("accept origin request");
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .expect("origin read timeout");
            let mut buffer = [0_u8; 4096];
            let count = stream.read(&mut buffer).expect("read origin request");
            if &buffer[..count] == b"WAKE" {
                break;
            }
            server_requests.fetch_add(1, Ordering::SeqCst);
            let request = String::from_utf8_lossy(&buffer[..count]);
            let (status, body) = if request.contains(".aiperf.json") {
                ("404 Not Found", "")
            } else {
                ("200 OK", BODY)
            };
            write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nContent-Type: application/json\r\nETag: \"v1\"\r\nConnection: close\r\n\r\n",
                body.len(),
            )
            .expect("write origin headers");
            if !request.starts_with("HEAD ") {
                stream
                    .write_all(body.as_bytes())
                    .expect("write origin body");
            }
        }
    });
    let origin = Origin {
        address,
        requests,
        server: Some(server),
    };
    let digest = format!("{:x}", Sha256::digest(BODY.as_bytes()));
    let private_url = format!("http://{address}/data.jsonl?X-Amz-Signature={CANARY}");
    let authored_path = format!("{private_url}#sha256={digest}");
    let public_path = aiperf_core::model::exchange::redact::redact_url(&authored_path);
    let secret_urls = serde_json::to_string(&vec![private_url.clone()]).unwrap();
    let directory = tempfile::tempdir().expect("operator content pin fixtures");
    let config = directory.path().join("remote.yaml");
    let empty_path = tempfile::tempdir().expect("empty PATH");
    let cluster = super::kube_direct_management::Cluster::new();
    cluster.seed_object(
        "/api/v1/namespaces/bench/secrets/dataset-urls",
        serde_json::json!({
            "apiVersion": "v1", "kind": "Secret",
            "metadata": {"name": "dataset-urls", "namespace": "bench"},
            "data": {"urls": base64::Engine::encode(
                &base64::engine::general_purpose::STANDARD, &secret_urls,
            )}
        }),
    );
    let secret_env = serde_json::json!({
        "name": "AIPERF_INJECTED_DATASET_URLS",
        "valueFrom": {"secretKeyRef": {"name": "dataset-urls", "key": "urls"}}
    });
    let invoke = |name: &str, path: &str, plural: bool, env: Option<serde_json::Value>| {
        let mut document = serde_json::json!({
            "schemaVersion": "2.0", "randomSeed": 42,
            "benchmark": {
                "model": "m", "tokenizer": {"name": "builtin"},
                "endpoint": {"url": "http://127.0.0.1:9"},
                "phases": {"type": "concurrency", "concurrency": 1, "requests": 1}
            }
        });
        let mut dataset = serde_json::json!({
            "type": "file", "path": path, "format": "mooncake_trace", "sampling": "sequential"
        });
        if plural {
            // Plural authoring requires an explicit stable dataset identity;
            // singular authoring keeps its separate default-name behavior.
            dataset["name"] = serde_json::json!("main");
            document["benchmark"]["datasets"] = serde_json::json!([dataset]);
        } else {
            document["benchmark"]["dataset"] = dataset;
        }
        if let Some(env) = env {
            document["podTemplate"] = serde_json::json!({"env": [env]});
        }
        fs::write(&config, serde_yaml::to_string(&document).unwrap()).unwrap();
        let cache = tempfile::tempdir().expect("fresh remote cache");
        // No benchmark flags: this must exercise the unencoded document arm.
        cluster
            .command(&[
                "kube",
                "profile",
                "--operator",
                "--detach",
                "--config",
                config.to_str().unwrap(),
                "--name",
                name,
                "-n",
                "bench",
            ])
            .env("PATH", empty_path.path())
            .env("AIPERF_DATASET_REMOTE_CACHE_DIR", cache.path())
            .env_remove("HF_HUB_OFFLINE")
            .env_remove("PYTHONPATH")
            .env_remove("AIPERF_PYTHON")
            .output()
            .expect("submit native operator content pin")
    };
    let assert_refused = |output: Output| {
        let diagnostics = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(!output.status.success(), "{diagnostics}");
        assert!(!diagnostics.contains(CANARY), "{diagnostics}");
        diagnostics
    };
    for env in [
        None,
        Some(serde_json::json!({
            "name": "AIPERF_INJECTED_DATASET_URLS", "value": secret_urls
        })),
    ] {
        let diagnostics = assert_refused(invoke("missing-secret", &authored_path, false, env));
        assert!(
            diagnostics.contains("AIPERF_INJECTED_DATASET_URLS"),
            "{diagnostics}"
        );
        assert_eq!(origin.requests.load(Ordering::SeqCst), 0);
    }
    assert!(
        cluster
            .submitted_documents()
            .iter()
            .all(|doc| doc["kind"] != "AIPerfJob")
    );

    for (name, plural) in [("pinned-singular", false), ("pinned-plural", true)] {
        let before = origin.requests.load(Ordering::SeqCst);
        let output = invoke(name, &authored_path, plural, Some(secret_env.clone()));
        assert!(output.status.success(), "{output:?}");
        assert!(origin.requests.load(Ordering::SeqCst) > before);
        let documents = cluster.submitted_documents();
        let mut job = documents
            .iter()
            .find(|doc| doc["kind"] == "AIPerfJob" && doc["metadata"]["name"] == name)
            .expect("actual POST accepted by fake apiserver")
            .clone();
        let dataset = if plural {
            assert_eq!(job["spec"]["benchmark"]["datasets"][0]["name"], "main");
            &job["spec"]["benchmark"]["datasets"][0]
        } else {
            &job["spec"]["benchmark"]["dataset"]
        };
        assert_eq!(dataset["path"].as_str(), Some(public_path.as_str()));
        assert_eq!(job["spec"]["podTemplate"]["env"][0], secret_env);
        assert!(!job.to_string().contains(CANARY), "{job}");

        job["metadata"]["generation"] = serde_json::json!(1);
        job["metadata"]["creationTimestamp"] = serde_json::json!("2026-11-17T00:00:00Z");
        job["spec"]["skipEndpointCheck"] = serde_json::json!(true);
        let output = spawn_private_role("--kube-materialize-job", &job, None);
        assert!(output.status.success(), "{output:?}");
        assert!(!String::from_utf8_lossy(&output.stdout).contains(CANARY));
        let materialized: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        let projection = aiperf_core::protocol::controller::decode_controller_projection(
            materialized["runConfig"].as_str().unwrap().as_bytes(),
        )
        .expect("controller public projection from actual submitted CR");
        assert!(!projection.secret_slots().is_empty());
        assert!(
            projection
                .secret_slots()
                .iter()
                .all(|slot| slot.public_url() == Some(public_path.as_str()))
        );
        let local = LocalSecretSlots::default();
        assert!(
            capture_projection_credentials(&projection, &local).is_err(),
            "missing Secret must fail closed"
        );
        // Model kubelet's Secret-backed env delivery from the exact referenced
        // Secret; the submitter and operator never receive this URL in the CR.
        let secret = documents
            .iter()
            .find(|doc| doc["kind"] == "Secret")
            .unwrap();
        let decoded = base64::Engine::decode(
            &base64::engine::general_purpose::STANDARD,
            secret["data"]["urls"].as_str().unwrap(),
        )
        .unwrap();
        let secret_value = String::from_utf8(decoded).unwrap();
        let _environment = aiperf_test_support::env_guard::env_lock();
        let _injection = EnvVarRestore::set("AIPERF_INJECTED_DATASET_URLS", &secret_value);
        let captured =
            capture_projection_credentials(&projection, &local).expect("capture Secret URL");
        let restored = projection
            .restore(&captured.slots)
            .expect("restore Secret and public pin");
        let aiperf_core::config::model::dataset::Dataset::File(file) =
            &restored.cfg.datasets.as_ref().unwrap()[0]
        else {
            panic!("file dataset")
        };
        assert_eq!(file.path.as_deref(), Some(authored_path.as_str()));
        for invalid in [
            format!("{private_url}#sha256={}", "0".repeat(64)),
            format!("{private_url}&public-option=changed"),
        ] {
            let value = serde_json::to_string(&vec![invalid]).unwrap();
            let _invalid = EnvVarRestore::set("AIPERF_INJECTED_DATASET_URLS", &value);
            let error =
                capture_projection_credentials(&projection, &local).expect_err("mismatched Secret");
            assert!(!error.to_string().contains(CANARY));
        }
    }
    let wrong_pin = format!("{private_url}#sha256={}", "0".repeat(64));
    let before = origin.requests.load(Ordering::SeqCst);
    let diagnostics = assert_refused(invoke("wrong-pin", &wrong_pin, false, Some(secret_env)));
    assert!(diagnostics.contains("sha256"), "{diagnostics}");
    assert!(origin.requests.load(Ordering::SeqCst) > before);
    assert!(
        cluster
            .submitted_documents()
            .iter()
            .all(|doc| doc["metadata"]["name"] != "wrong-pin")
    );
    // A credential-free authored content pin must remain byte-exact and need
    // no dataset Secret; do not fix the leak by dropping or rewriting pins.
    let public_url = format!("http://{address}/public.jsonl#sha256={digest}");
    let output = invoke("public-pin", &public_url, false, None);
    assert!(output.status.success(), "{output:?}");
    let documents = cluster.submitted_documents();
    let public = documents
        .iter()
        .find(|doc| doc["metadata"]["name"] == "public-pin")
        .unwrap();
    assert_eq!(
        public["spec"]["benchmark"]["dataset"]["path"].as_str(),
        Some(public_url.as_str())
    );
}

/// Config-only direct submission must admit credentials before any remote
/// acquisition. Manifest previews keep the same admission and pinning behavior,
/// but must not read cluster Secrets or submit resources.
#[cfg(all(feature = "remote-datasets", feature = "distributed"))]
#[test]
fn direct_profile_credential_admission_precedes_origin_access() {
    use aiperf_core::config::model::dataset::Dataset;
    use sha2::{Digest as _, Sha256};
    use std::io::{Read as _, Write as _};
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn bounded_output(command: &mut Command) -> Output {
        use std::io::{Read as _, Seek as _};
        use wait_timeout::ChildExt as _;

        let mut stdout = tempfile::tempfile().expect("stdout capture");
        let mut stderr = tempfile::tempfile().expect("stderr capture");
        let mut child = command
            .stdout(stdout.try_clone().expect("stdout capture handle"))
            .stderr(stderr.try_clone().expect("stderr capture handle"))
            .spawn()
            .expect("spawn remote admission CLI");
        let status = child
            .wait_timeout(Duration::from_secs(60))
            .expect("wait for remote admission CLI");
        let Some(status) = status else {
            let _ = child.kill();
            let _ = child.wait();
            panic!("remote admission CLI exceeded 60 seconds");
        };
        stdout.rewind().expect("rewind stdout");
        stderr.rewind().expect("rewind stderr");
        let mut output = Output {
            status,
            stdout: Vec::new(),
            stderr: Vec::new(),
        };
        stdout.read_to_end(&mut output.stdout).expect("read stdout");
        stderr.read_to_end(&mut output.stderr).expect("read stderr");
        output
    }

    fn manifest_projection(
        manifest: &str,
    ) -> aiperf_core::protocol::controller::join::projection::SecretFreeRun {
        let documents = serde_yaml::Deserializer::from_str(manifest)
            .map(|document| {
                serde_json::Value::deserialize(document).expect("manifest YAML document")
            })
            .collect::<Vec<_>>();
        let configs = documents
            .iter()
            .filter(|document| {
                document["kind"] == "ConfigMap" && document["data"]["run_config.json"].is_string()
            })
            .collect::<Vec<_>>();
        assert_eq!(
            configs.len(),
            1,
            "one actual controller run-config ConfigMap"
        );
        let encoded = configs[0]["data"]["run_config.json"].as_str().unwrap();
        aiperf_core::protocol::controller::decode_controller_projection(encoded.as_bytes())
            .expect("strict public controller projection")
    }

    const BODY: &str = "{\"timestamp\":1,\"input\":\"hello\"}\n";
    const CONFIG_A_BODY: &str = "{\"timestamp\":2,\"input\":\"config A\"}\n";
    const OVERRIDE_B_BODY: &str = "{\"timestamp\":3,\"input\":\"effective B\"}\n";
    const FINITE_WEKA_MANIFEST: &str = r#"{"aiperf_manifest_version":1,"format":"weka_trace"}"#;
    const INELIGIBLE_FINITE_MANIFEST: &str =
        r#"{"aiperf_manifest_version":1,"format":"single_turn"}"#;

    struct Origin {
        address: std::net::SocketAddr,
        requests: std::sync::Arc<AtomicUsize>,
        paths:
            std::sync::Arc<std::sync::Mutex<std::collections::BTreeMap<(String, String), usize>>>,
        server: Option<std::thread::JoinHandle<()>>,
    }

    impl Origin {
        fn count_prefix(&self, prefix: &str) -> usize {
            self.paths
                .lock()
                .unwrap()
                .iter()
                .filter(|((_, path), _)| path.starts_with(prefix))
                .map(|(_, count)| *count)
                .sum()
        }
        fn payload_gets(&self, path: &str) -> usize {
            self.paths
                .lock()
                .unwrap()
                .get(&("GET".to_owned(), path.to_owned()))
                .copied()
                .unwrap_or(0)
        }
    }

    impl Drop for Origin {
        fn drop(&mut self) {
            let mut wake = std::net::TcpStream::connect(self.address).expect("wake origin");
            wake.write_all(b"WAKE").expect("stop origin");
            self.server.take().unwrap().join().expect("origin thread");
        }
    }

    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("loopback listener");
    let address = listener.local_addr().expect("loopback address");
    let requests = std::sync::Arc::new(AtomicUsize::new(0));
    let server_requests = requests.clone();
    let paths = std::sync::Arc::new(std::sync::Mutex::new(std::collections::BTreeMap::<
        (String, String),
        usize,
    >::new()));
    let server_paths = paths.clone();
    let server = std::thread::spawn(move || {
        loop {
            let (mut stream, _) = listener.accept().expect("accept origin request");
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .expect("origin read timeout");
            let mut buffer = [0_u8; 4096];
            let count = stream.read(&mut buffer).expect("read origin request");
            if &buffer[..count] == b"WAKE" {
                break;
            }
            server_requests.fetch_add(1, Ordering::SeqCst);
            let request = String::from_utf8_lossy(&buffer[..count]);
            let mut target = request.lines().next().unwrap().split_whitespace();
            let method = target.next().unwrap();
            // Never retain credential query strings in the recording ledger.
            let path = target.next().unwrap().split('?').next().unwrap();
            *server_paths
                .lock()
                .unwrap()
                .entry((method.to_owned(), path.to_owned()))
                .or_default() += 1;
            let (status, body) = if request.contains(".aiperf.json") {
                if path.starts_with("/config-finite-invalid-format") {
                    ("200 OK", INELIGIBLE_FINITE_MANIFEST)
                } else if path.starts_with("/config-finite-") {
                    ("200 OK", FINITE_WEKA_MANIFEST)
                } else {
                    ("404 Not Found", "")
                }
            } else if path == "/precedence-a.jsonl" {
                ("200 OK", CONFIG_A_BODY)
            } else if path == "/precedence-b.jsonl" {
                ("200 OK", OVERRIDE_B_BODY)
            } else {
                ("200 OK", BODY)
            };
            write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nContent-Type: application/json\r\nETag: \"v1\"\r\nConnection: close\r\n\r\n",
                body.len(),
            )
            .expect("write origin headers");
            if !request.starts_with("HEAD ") {
                stream
                    .write_all(body.as_bytes())
                    .expect("write origin body");
            }
        }
    });
    let origin = Origin {
        address,
        requests,
        paths,
        server: Some(server),
    };
    let directory = tempfile::tempdir().expect("direct credential fixtures");
    let config = directory.path().join("remote.yaml");
    let empty_path = tempfile::tempdir().expect("empty PATH");
    let dataset = format!("http://{address}/data.jsonl");
    let base = serde_json::json!({
        "schemaVersion": "2.0",
        "randomSeed": 42,
        "benchmark": {
            "model": "m",
            "tokenizer": {"name": "builtin"},
            "endpoint": {"url": "http://127.0.0.1:9", "api_key": "<redacted>"},
            "dataset": {"type": "file", "path": dataset, "format": "mooncake_trace", "sampling": "sequential"},
            "phases": {"type": "concurrency", "concurrency": 1, "requests": 1}
        }
    });
    let secret_env = serde_json::json!({
        "name": "AIPERF_INJECTED_API_KEY",
        "valueFrom": {"secretKeyRef": {"name": "endpoint-key", "key": "key"}}
    });
    let invoke = |document: &serde_json::Value, flags: &[&str], dry_run: bool| {
        fs::write(&config, serde_yaml::to_string(document).unwrap()).unwrap();
        let cache = tempfile::tempdir().expect("fresh remote cache");
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        scrub_ambient_aiperf_env(&mut command);
        command
            .args([
                "kube",
                "profile",
                "--no-operator",
                "--config",
                config.to_str().unwrap(),
                "--name",
                "credential-order",
                "--image",
                "aiperf:test",
                "-n",
                "bench",
            ])
            .args(flags)
            .env_remove("PYTHONPATH")
            .env_remove("AIPERF_PYTHON")
            .env_remove("KUBECONFIG")
            .env_remove("KUBERNETES_SERVICE_HOST")
            .env_remove("KUBERNETES_SERVICE_PORT")
            .env_remove("OPENAI_API_KEY")
            .env_remove("HF_HUB_OFFLINE")
            .env("PATH", empty_path.path())
            .env("HOME", directory.path())
            .env("AIPERF_DATASET_REMOTE_CACHE_DIR", cache.path())
            .env("NO_PROXY", "127.0.0.1,localhost")
            .env("no_proxy", "127.0.0.1,localhost");
        if dry_run {
            command.arg("--manifest-dry-run");
        }
        bounded_output(&mut command)
    };

    for dry_run in [false, true] {
        let mut extra = base.clone();
        extra["benchmark"]["endpoint"] = serde_json::json!({
            "url": "http://127.0.0.1:9",
            "extra": {"client_secret": "endpoint-extra-canary"}
        });
        let mut overridden = base.clone();
        overridden["podTemplate"] = serde_json::json!({"env": [secret_env.clone()]});
        for (document, flags, expected) in [
            (base.clone(), vec![], "unresolved endpoint API key"),
            (extra, vec![], "no Secret-restorable transport"),
            (
                overridden,
                vec!["--env-vars", "AIPERF_INJECTED_API_KEY=literal-canary"],
                "must use valueFrom.secretKeyRef",
            ),
        ] {
            let output = invoke(&document, &flags, dry_run);
            let diagnostics = format!(
                "{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(!output.status.success(), "dry_run={dry_run}: {diagnostics}");
            assert!(diagnostics.contains(expected), "{diagnostics}");
            assert!(
                !diagnostics.contains("endpoint-extra-canary"),
                "{diagnostics}"
            );
            assert!(!diagnostics.contains("literal-canary"), "{diagnostics}");
            assert!(
                !diagnostics.contains("load Kubernetes client configuration"),
                "{diagnostics}"
            );
            assert_eq!(
                origin.requests.load(Ordering::SeqCst),
                0,
                "dry_run={dry_run}: credential refusal must precede every origin request"
            );
        }
    }

    // Endpoint admission precedes CLI-only source inference and any cluster
    // acquisition, including automatic operator/direct fallback.
    // Exercise the real binary against a recording origin for every mode.
    let cluster = crate::kube_direct_management::Cluster::new();
    let cli_invoke = |cluster: &crate::kube_direct_management::Cluster,
                      mode: &[&str],
                      extra: &[&str],
                      preview: bool,
                      input: &str| {
        let cache = tempfile::tempdir().expect("fresh CLI remote cache");
        let mut command = cluster.command(&[
            "kube",
            "profile",
            "--model",
            "m",
            "--tokenizer",
            "builtin",
            "--url",
            "http://127.0.0.1:9",
            "--input-file",
            input,
            "--custom-dataset-type",
            "mooncake_trace",
            "--request-count",
            "1",
            "--random-seed",
            "42",
            "--name",
            "cli-admission",
            "--image",
            "aiperf:test",
            "-n",
            "bench",
        ]);
        command
            .args(mode)
            .args(extra)
            .env("PATH", empty_path.path())
            .env("HOME", directory.path())
            .env_remove("OPENAI_API_KEY")
            .env_remove("HF_HUB_OFFLINE")
            .env("AIPERF_DATASET_REMOTE_CACHE_DIR", cache.path())
            .env("AIPERF_DATASET_REMOTE_OFFLINE", "0");
        if preview {
            command.arg("--manifest-dry-run");
        }
        bounded_output(&mut command)
    };
    for (mode, flags) in [
        ("operator", vec!["--operator"]),
        ("direct", vec!["--no-operator"]),
        ("automatic", vec![]),
    ] {
        for (extra, expected) in [
            (
                vec!["--api-key", "<redacted>"],
                "unresolved endpoint API key requires Secret-backed",
            ),
            (
                vec![
                    "--env-vars",
                    "AIPERF_INJECTED_DATASET_URLS=cli-literal-canary",
                ],
                "credential transport env AIPERF_INJECTED_DATASET_URLS must use valueFrom.secretKeyRef, not a literal value",
            ),
        ] {
            let output = cli_invoke(&cluster, &flags, &extra, false, &dataset);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(!output.status.success(), "{mode}: {stderr}");
            assert!(stderr.contains(expected), "{mode}: {stderr}");
            assert!(!stderr.contains("cli-literal-canary"), "{mode}: {stderr}");
            assert!(
                !stderr.contains("WARN Remote Datasets:"),
                "transport refusal must precede probing: {stderr}"
            );
            assert_eq!(
                origin.requests.load(Ordering::SeqCst),
                0,
                "{mode}: CLI transport admission must precede origin access"
            );
            assert!(cluster.submitted_documents().is_empty(), "{mode}");
        }
    }

    // A declaration is not live independent-slot custody. Encoded direct and
    // automatic fallback must read/decode the referenced Secret before either
    // anonymous preflight or schedule inference accesses the origin.
    for mode in [vec!["--no-operator"], vec![]] {
        for (data, expected) in [
            (None, "Secret does not exist"),
            (
                Some(serde_json::json!({"other": "e30="})),
                "Secret key does not exist",
            ),
            (
                Some(serde_json::json!({"slots": base64::Engine::encode(
                    &base64::engine::general_purpose::STANDARD,
                    b"private-slot-canary-not-json",
                )})),
                "invalid referenced independent endpoint Secret slots",
            ),
        ] {
            let cluster = crate::kube_direct_management::Cluster::new();
            if let Some(data) = data {
                cluster.seed_object(
                    "/api/v1/namespaces/bench/secrets/pre-acquisition-slots",
                    serde_json::json!({"apiVersion":"v1","kind":"Secret",
                        "metadata":{"name":"pre-acquisition-slots","namespace":"bench","uid":"slot-fixture","resourceVersion":"1"},
                        "data":data}),
                );
            }
            let output = cli_invoke(
                &cluster,
                &mode,
                &[
                    "--env-from-secrets",
                    "AIPERF_INJECTED_SECRET_SLOTS=pre-acquisition-slots/slots",
                ],
                false,
                &dataset,
            );
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(!output.status.success(), "{mode:?}: {stderr}");
            assert!(stderr.contains(expected), "{stderr}");
            assert!(!stderr.contains("private-slot-canary"), "{stderr}");
            assert!(!stderr.contains("WARN Remote Datasets:"), "{stderr}");
            assert_eq!(
                origin.requests.load(Ordering::SeqCst),
                0,
                "live slot refusal must precede every origin request: {stderr}"
            );
            assert!(
                cluster
                    .submitted_documents()
                    .iter()
                    .all(|document| document["kind"] == "Secret")
            );
        }
    }

    // The inverse overlay must succeed too: CLI Secret transport replaces a
    // config literal, while unrelated config env survives. No kubeconfig or
    // live Secret is available, so this also protects preview-only semantics.
    let mut accepted = base.clone();
    accepted["podTemplate"] = serde_json::json!({"env": [
        {"name": "AIPERF_INJECTED_API_KEY", "value": "literal-canary"},
        {"name": "RETAIN_CONFIG_ENV", "value": "retained"}
    ]});
    let output = invoke(
        &accepted,
        &[
            "--env-from-secrets",
            "AIPERF_INJECTED_API_KEY=endpoint-key/key",
        ],
        true,
    );
    let manifest = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{manifest}{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        origin.requests.load(Ordering::SeqCst) > 0,
        "accepted preview must still pin its remote source"
    );
    let digest = format!("{:x}", Sha256::digest(BODY.as_bytes()));
    let projection = manifest_projection(&manifest);
    let [Dataset::File(file)] = projection.inspection_run().cfg.datasets.as_deref().unwrap() else {
        panic!("expected one raw direct file dataset");
    };
    assert_eq!(file.path.as_deref(), Some(dataset.as_str()));
    assert_eq!(file.resolved_sha256.as_deref(), Some(digest.as_str()));
    for expected in ["endpoint-key", "RETAIN_CONFIG_ENV"] {
        assert!(
            manifest.contains(expected),
            "missing {expected}: {manifest}"
        );
    }
    assert!(!manifest.contains("literal-canary"), "{manifest}");

    // A benchmark flag selects the encoded direct arm: its public URL marker
    // is restorable from the producer's private pin cache, not a missing Secret.
    let mut encoded = base;
    encoded["benchmark"]["endpoint"] = serde_json::json!({"url": "http://127.0.0.1:9"});
    encoded["benchmark"]["dataset"]["path"] = serde_json::json!(format!(
        "http://{address}/encoded.jsonl?X-Amz-Signature=encoded-direct-canary"
    ));
    let before = origin.requests.load(Ordering::SeqCst);
    let output = invoke(&encoded, &["--concurrency", "2"], true);
    let manifest = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{manifest}{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(origin.requests.load(Ordering::SeqCst) > before);
    // Encoded authoring carries the public content pin in the path; it need
    // not repeat that digest in the optional resolved_sha256 metadata field.
    let authored = encoded["benchmark"]["dataset"]["path"].as_str().unwrap();
    let pinned =
        aiperf_core::model::exchange::redact::redact_url(&format!("{authored}#sha256={digest}"));
    let projection = manifest_projection(&manifest);
    let run = projection.inspection_run();
    let [Dataset::File(file)] = run.cfg.datasets.as_deref().unwrap() else {
        panic!("expected one encoded direct file dataset");
    };
    assert_eq!(file.path.as_deref(), Some(pinned.as_str()));
    assert_eq!(
        run.cfg
            .input_config_datasets
            .get(&0)
            .and_then(|source| source.path.as_deref())
            .and_then(std::path::Path::to_str),
        Some(pinned.as_str()),
        "authored provenance must retain the same public content identity",
    );
    let dataset_slot = projection
        .secret_slots()
        .iter()
        .find(|slot| slot.path() == "/cfg/datasets/0/path")
        .expect("credential-bearing dataset must retain its private restoration slot");
    assert_eq!(dataset_slot.public_url(), Some(pinned.as_str()));
    assert!(manifest.contains("<redacted>"), "{manifest}");
    assert!(!manifest.contains("encoded-direct-canary"), "{manifest}");

    assert!(
        origin.payload_gets("/encoded.jsonl") > 0,
        "the credentialed config-without-source-override control must fetch its own payload"
    );

    // The effective CLI source owns admission, pinning and public provenance.
    // A masked config source must never be resurrected by dataset index.
    let config_a_url = format!("http://{address}/precedence-a.jsonl?Signature=config-A-canary");
    let remote_b_url = format!("http://{address}/precedence-b.jsonl?Signature=effective-B-canary");
    let local_b = directory.path().join("precedence-b.jsonl");
    fs::write(&local_b, OVERRIDE_B_BODY).expect("local override source");
    let mut config_a = encoded.clone();
    config_a["benchmark"]["dataset"]["path"] = serde_json::json!(config_a_url);
    let digest_b = format!("{:x}", Sha256::digest(OVERRIDE_B_BODY.as_bytes()));
    let remote_b_pin = aiperf_core::model::exchange::redact::redact_url(&format!(
        "{remote_b_url}#sha256={digest_b}"
    ));
    for (label, input, expected, expired_a) in [
        (
            "local",
            local_b.to_str().unwrap(),
            local_b.to_str().unwrap(),
            false,
        ),
        (
            "remote",
            remote_b_url.as_str(),
            remote_b_pin.as_str(),
            false,
        ),
        (
            "local",
            local_b.to_str().unwrap(),
            local_b.to_str().unwrap(),
            true,
        ),
        ("remote", remote_b_url.as_str(), remote_b_pin.as_str(), true),
    ] {
        let mut masked_config = config_a.clone();
        if expired_a {
            masked_config["benchmark"]["dataset"]["path"] =
                serde_json::json!(format!("{config_a_url}&Expires=0"));
        }
        let before_b = origin.payload_gets("/precedence-b.jsonl");
        let output = invoke(
            &masked_config,
            &[
                "--input-file",
                input,
                "--custom-dataset-type",
                "mooncake_trace",
            ],
            true,
        );
        assert_eq!(
            origin.count_prefix("/precedence-a.jsonl"),
            0,
            "{label} CLI override must mask every config-A origin access"
        );
        let manifest = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "{label}: {manifest}{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let projection = manifest_projection(&manifest);
        let run = projection.inspection_run();
        let [Dataset::File(file)] = run.cfg.datasets.as_deref().unwrap() else {
            panic!("expected one effective CLI file source");
        };
        assert_eq!(file.path.as_deref(), Some(expected), "{label}");
        assert_eq!(
            run.cfg
                .input_config_datasets
                .get(&0)
                .and_then(|source| source.path.as_deref())
                .and_then(std::path::Path::to_str),
            Some(expected),
            "{label}: provenance must name effective B"
        );
        assert!(!manifest.contains("config-A-canary"), "{manifest}");
        assert!(!manifest.contains("effective-B-canary"), "{manifest}");
        if label == "remote" {
            assert!(
                origin.payload_gets("/precedence-b.jsonl") > before_b,
                "remote B must actually be acquired"
            );
            let slot = projection
                .secret_slots()
                .iter()
                .find(|slot| slot.path() == "/cfg/datasets/0/path")
                .unwrap();
            assert_eq!(slot.public_url(), Some(expected));
        } else {
            assert_eq!(
                origin.payload_gets("/precedence-b.jsonl"),
                before_b,
                "local B must not cause remote acquisition"
            );
        }
    }

    let expired_b =
        format!("http://{address}/precedence-refused-b.jsonl?Expires=0&Signature=refused-B-canary");
    let valid_b = format!("http://{address}/precedence-refused-b.jsonl");
    for (input, transport, expected) in [
        (expired_b.as_str(), None, "expired"),
        (
            valid_b.as_str(),
            Some("AIPERF_INJECTED_DATASET_URLS=precedence-transport-canary"),
            "must use valueFrom.secretKeyRef",
        ),
    ] {
        let mut flags = vec![
            "--input-file",
            input,
            "--custom-dataset-type",
            "mooncake_trace",
        ];
        if let Some(transport) = transport {
            flags.extend(["--env-vars", transport]);
        }
        let before = origin.requests.load(Ordering::SeqCst);
        let output = invoke(&config_a, &flags, true);
        let diagnostics = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(!output.status.success(), "{diagnostics}");
        assert!(diagnostics.contains(expected), "{diagnostics}");
        assert_eq!(
            origin.requests.load(Ordering::SeqCst),
            before,
            "refused effective B must not contact B or masked A"
        );
        assert_eq!(origin.count_prefix("/precedence-a.jsonl"), 0);
        assert_eq!(origin.count_prefix("/precedence-refused-b.jsonl"), 0);
        for canary in [
            "config-A-canary",
            "refused-B-canary",
            "precedence-transport-canary",
        ] {
            assert!(!diagnostics.contains(canary), "{diagnostics}");
        }
    }

    let mut expired_config_a = config_a.clone();
    expired_config_a["benchmark"]["dataset"]["path"] =
        serde_json::json!(format!("{config_a_url}&Expires=0"));
    let before = origin.requests.load(Ordering::SeqCst);
    let output = invoke(&expired_config_a, &["--concurrency", "2"], true);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success(),
        "effective expired A must still refuse: {stderr}"
    );
    assert!(stderr.to_lowercase().contains("expired"), "{stderr}");
    assert!(!stderr.contains("config-A-canary"), "{stderr}");
    assert_eq!(origin.requests.load(Ordering::SeqCst), before);
    assert_eq!(origin.count_prefix("/precedence-a.jsonl"), 0);
    assert!(output.stdout.is_empty());

    // The same config A is acquired when it is actually effective. This keeps
    // the zero-A assertions above causal, rather than disabling config input.
    let before_a = origin.payload_gets("/precedence-a.jsonl");
    let output = invoke(&config_a, &["--concurrency", "2"], true);
    let manifest = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{manifest}{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(origin.payload_gets("/precedence-a.jsonl") > before_a);
    let digest_a = format!("{:x}", Sha256::digest(CONFIG_A_BODY.as_bytes()));
    let pin_a = aiperf_core::model::exchange::redact::redact_url(&format!(
        "{config_a_url}#sha256={digest_a}"
    ));
    let projection = manifest_projection(&manifest);
    let [Dataset::File(file)] = projection.inspection_run().cfg.datasets.as_deref().unwrap() else {
        panic!("expected effective config-A file source");
    };
    assert_eq!(file.path.as_deref(), Some(pin_a.as_str()));
    assert!(!manifest.contains("config-A-canary"), "{manifest}");

    // Config-only finite replay cannot take the raw strict-materialization
    // shortcut while its remote manifest still owns the omitted format.
    let finite_source = format!("http://{address}/config-finite-weka.jsonl");
    let invalid_finite_source = format!("http://{address}/config-finite-invalid-format.jsonl");
    let refused_finite_source =
        format!("http://{address}/config-finite-refused.jsonl?Signature=<redacted>");
    for wrapped in [false, true] {
        for mode in ["--operator", "--no-operator"] {
            let finite_config = directory.path().join("config-only-finite.yaml");
            let invoke_finite = |source: &str,
                                 format: Option<&str>,
                                 config_finite: bool,
                                 cache_bust: Option<&str>,
                                 flags: &[&str]| {
                let mut dataset =
                    serde_json::json!({"type":"file", "path":source, "sampling":"sequential"});
                if let Some(format) = format {
                    dataset["format"] = serde_json::json!(format);
                }
                if let Some(target) = cache_bust {
                    dataset["synthesis"] = serde_json::json!({"cache_bust_target": target});
                }
                let spec = serde_json::json!({
                    "schemaVersion":"2.0", "randomSeed":42,
                    "benchmark":{
                        "model":"m", "tokenizer":{"name":"builtin"},
                        "endpoint":{"url":"http://127.0.0.1:9"},
                        "dataset":dataset, "finite_replay":config_finite,
                        "phases":{"type":"concurrency", "concurrency":1}
                    }
                });
                let document = if wrapped {
                    serde_json::json!({"apiVersion":"aiperf.nvidia.com/v1alpha1", "kind":"AIPerfJob",
                        "metadata":{"name":"config-finite", "namespace":"bench"}, "spec":spec})
                } else {
                    spec
                };
                fs::write(&finite_config, serde_yaml::to_string(&document).unwrap()).unwrap();
                let cache = tempfile::tempdir().expect("config finite cache");
                // The empty-flags arm is genuinely config-only; the concurrency
                // arm separately exercises the existing encoded config route.
                let mut command = cluster.command(&[
                    "kube",
                    "profile",
                    "--image",
                    "aiperf:test",
                    mode,
                    "--config",
                    finite_config.to_str().unwrap(),
                    "--manifest-dry-run",
                    "--name",
                    "config-finite",
                    "-n",
                    "bench",
                ]);
                command
                    .args(flags)
                    .env("PATH", empty_path.path())
                    .env("AIPERF_DATASET_REMOTE_CACHE_DIR", cache.path())
                    .env("AIPERF_DATASET_REMOTE_OFFLINE", "0")
                    .env_remove("HF_HUB_OFFLINE");
                bounded_output(&mut command)
            };
            for (config_finite, flags) in [
                (true, &[][..]),
                (true, &["--concurrency", "2"][..]),
                (false, &["--finite-replay"][..]),
            ] {
                let before = origin.payload_gets("/config-finite-weka.jsonl");
                let output = invoke_finite(&finite_source, None, config_finite, None, flags);
                let manifest = String::from_utf8_lossy(&output.stdout);
                assert!(
                    output.status.success(),
                    "wrapped={wrapped}, {mode}: {manifest}{}",
                    String::from_utf8_lossy(&output.stderr)
                );
                assert!(
                    origin.payload_gets("/config-finite-weka.jsonl") > before,
                    "accepted config-only finite run must acquire its source"
                );
                let expected_pin = format!("{finite_source}#sha256={digest}");
                if mode == "--operator" {
                    let job: serde_json::Value =
                        serde_json::from_slice(&output.stdout).expect("operator manifest");
                    assert_eq!(job["kind"], "AIPerfJob");
                    let benchmark = &job["spec"]["benchmark"];
                    assert_eq!(
                        benchmark
                            .get("finiteReplay")
                            .or_else(|| benchmark.get("finite_replay"))
                            .and_then(serde_json::Value::as_bool),
                        Some(true)
                    );
                    let dataset = benchmark
                        .get("dataset")
                        .or_else(|| benchmark.get("datasets").and_then(|items| items.get(0)))
                        .expect("effective file dataset");
                    assert_eq!(dataset["format"], "weka_trace");
                    assert_eq!(dataset["path"].as_str(), Some(expected_pin.as_str()));
                } else {
                    let projection = manifest_projection(&manifest);
                    let run = projection.inspection_run();
                    assert_eq!(run.cfg.finite_replay, Some(true));
                    let [Dataset::File(file)] = run.cfg.datasets.as_deref().unwrap() else {
                        panic!("finite WEKA source");
                    };
                    assert_eq!(file.format.as_deref(), Some("weka_trace"));
                    assert_eq!(file.path.as_deref(), Some(expected_pin.as_str()));
                    assert_eq!(
                        run.cfg
                            .input_config_datasets
                            .get(&0)
                            .and_then(|source| source.path.as_deref())
                            .and_then(std::path::Path::to_str),
                        Some(expected_pin.as_str()),
                        "derived format must preserve source provenance"
                    );
                }
            }
            // A CLI finite flag must see the discovered config format. Its
            // trace lowering must also equal the explicit-format wire result,
            // including seeded synthesis, sampler policy and a CLI cache-bust
            // override of a different authored synthesis target.
            let mut explicit_synthesis = None;
            for format in [Some("weka_trace"), None] {
                let before = origin.payload_gets("/config-finite-weka.jsonl");
                let output = invoke_finite(
                    &finite_source,
                    format,
                    false,
                    Some("system_prefix"),
                    &[
                        "--finite-replay",
                        "--random-seed",
                        "7",
                        "--synthesis-speedup-ratio",
                        "2",
                        "--dataset-sampling-strategy",
                        "shuffle",
                        "--cache-bust",
                        "first_turn_suffix",
                    ],
                );
                let manifest = String::from_utf8_lossy(&output.stdout);
                assert!(
                    output.status.success(),
                    "mixed config/CLI format={format:?}, wrapped={wrapped}, {mode}: {manifest}{}",
                    String::from_utf8_lossy(&output.stderr)
                );
                assert!(
                    origin.payload_gets("/config-finite-weka.jsonl") > before,
                    "mixed finite replay must actually acquire and pin its config source"
                );
                let wire_file = if mode == "--operator" {
                    let job: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
                    assert_eq!(job["kind"], "AIPerfJob");
                    let spec = &job["spec"];
                    assert_eq!(
                        spec.get("randomSeed")
                            .or_else(|| spec.get("random_seed"))
                            .and_then(serde_json::Value::as_u64),
                        Some(7)
                    );
                    let benchmark = &spec["benchmark"];
                    assert_eq!(
                        benchmark
                            .get("finiteReplay")
                            .or_else(|| benchmark.get("finite_replay"))
                            .and_then(serde_json::Value::as_bool),
                        Some(true)
                    );
                    benchmark
                        .get("dataset")
                        .or_else(|| benchmark.get("datasets").and_then(|items| items.get(0)))
                        .unwrap()
                        .clone()
                } else {
                    let projection = manifest_projection(&manifest);
                    let run = projection.inspection_run();
                    assert_eq!(run.random_seed, Some(7));
                    assert_eq!(run.cfg.finite_replay, Some(true));
                    let [Dataset::File(file)] = run.cfg.datasets.as_deref().unwrap() else {
                        panic!("mixed finite file")
                    };
                    serde_json::to_value(file).unwrap()
                };
                assert_eq!(wire_file["format"], "weka_trace");
                assert_eq!(
                    wire_file["path"].as_str(),
                    Some(format!("{finite_source}#sha256={digest}").as_str())
                );
                let synthesis = &wire_file["synthesis"];
                assert_eq!(synthesis["t_star_random_seed"].as_u64(), Some(7));
                assert_eq!(synthesis["speedup_ratio"].as_f64(), Some(2.0));
                assert_eq!(synthesis["dataset_sampling_strategy"], "shuffle");
                assert_eq!(synthesis["cache_bust_target"], "first_turn_suffix");
                if let Some(explicit) = explicit_synthesis.as_ref() {
                    assert_eq!(
                        synthesis, explicit,
                        "inferred and explicit formats must lower identical trace wire values"
                    );
                } else {
                    explicit_synthesis = Some(synthesis.clone());
                }
            }
            for (flag, format) in [
                ("--custom-dataset-type", "weka_trace"),
                ("--graph-format", "dag_jsonl"),
            ] {
                let before = origin.requests.load(Ordering::SeqCst);
                let output = invoke_finite(&finite_source, None, true, None, &[flag, format]);
                let stderr = String::from_utf8_lossy(&output.stderr);
                assert!(
                    !output.status.success(),
                    "authored {flag} without input: {stderr}"
                );
                assert!(stderr.contains("require --input-file"), "{stderr}");
                assert_eq!(
                    origin.requests.load(Ordering::SeqCst),
                    before,
                    "authored format flags must still fail before origin access"
                );
                assert!(output.stdout.is_empty());
            }
            for (source, format, expected, may_acquire) in [
                (
                    finite_source.as_str(),
                    Some("single_turn"),
                    "finite_replay",
                    false,
                ),
                (
                    refused_finite_source.as_str(),
                    None,
                    "AIPERF_INJECTED_DATASET_URLS",
                    false,
                ),
                (invalid_finite_source.as_str(), None, "finite_replay", true),
            ] {
                let before = origin.requests.load(Ordering::SeqCst);
                let output = invoke_finite(source, format, true, None, &[]);
                let stderr = String::from_utf8_lossy(&output.stderr);
                assert!(
                    !output.status.success(),
                    "wrapped={wrapped}, {mode}: {stderr}"
                );
                assert!(stderr.contains(expected), "{stderr}");
                if may_acquire {
                    assert!(
                        origin.requests.load(Ordering::SeqCst) > before,
                        "resolved ineligible manifest must still face strict preparation"
                    );
                } else {
                    assert_eq!(
                        origin.requests.load(Ordering::SeqCst),
                        before,
                        "static/credential rejection must precede origin access"
                    );
                }
                assert!(
                    output.stdout.is_empty(),
                    "failed finite run must not publish a manifest"
                );
            }
        }
    }

    // Reference expansion must follow the actual receiver, not the incidental
    // raw/finite-projection route. Automatic mode discovers its receiver first.
    for finite in [false, true] {
        for (mode, operator_mode, preview) in [
            (Some("--operator"), true, true),
            (Some("--no-operator"), false, true),
            (None, true, false),
            (None, false, false),
        ] {
            for defaultless in [false, true] {
                let policy_cluster = crate::kube_direct_management::Cluster::new();
                if operator_mode && !preview {
                    policy_cluster.seed_object(
                        "/apis/apiextensions.k8s.io/v1/customresourcedefinitions/aiperfjobs.aiperf.nvidia.com",
                        serde_json::json!({"apiVersion":"apiextensions.k8s.io/v1",
                            "kind":"CustomResourceDefinition", "metadata":{"name":"aiperfjobs.aiperf.nvidia.com"}}),
                    );
                }
                let prefix = if finite {
                    "config-finite-policy"
                } else {
                    "reference-policy"
                };
                let default_path = format!("/{prefix}-default.jsonl");
                let host_path = format!("/{prefix}-host.jsonl");
                let default_source = format!("http://{address}{default_path}");
                let host_source =
                    format!("http://{address}{host_path}?Signature=reference-private-canary");
                let reference = |name: &str, default: &str| {
                    if defaultless {
                        format!("${{{name}}}")
                    } else {
                        format!("${{{name}:{default}}}")
                    }
                };
                let mut file = serde_json::json!({"type":"file", "sampling":"sequential",
                    "path":reference("REMOTE_POLICY_SOURCE", &default_source)});
                if !finite {
                    file["format"] = serde_json::json!("mooncake_trace");
                }
                let mut phase = serde_json::json!({"type":"concurrency", "concurrency":1});
                if !finite {
                    phase["requests"] = serde_json::json!(1);
                }
                let document = serde_json::json!({"schemaVersion":"2.0",
                    "randomSeed":reference("REMOTE_POLICY_SEED", "42"),
                    "benchmark":{"model":reference("REMOTE_POLICY_MODEL", "operator-model"),
                        "tokenizer":{"name":"builtin"}, "endpoint":{"url":"http://127.0.0.1:9"},
                        "dataset":file, "finite_replay":finite, "phases":phase}});
                let path = directory.path().join("reference-policy.yaml");
                fs::write(&path, serde_yaml::to_string(&document).unwrap()).unwrap();
                let cache = tempfile::tempdir().expect("reference policy cache");
                let mut command = policy_cluster.command(&[
                    "kube",
                    "profile",
                    "--image",
                    "aiperf:test",
                    "--config",
                    path.to_str().unwrap(),
                    "--name",
                    "reference-policy",
                    "-n",
                    "bench",
                ]);
                if let Some(mode) = mode {
                    command.arg(mode);
                }
                if preview {
                    command.arg("--manifest-dry-run");
                }
                command
                    .env("REMOTE_POLICY_SOURCE", &host_source)
                    .env("REMOTE_POLICY_MODEL", "host-model")
                    .env(
                        "REMOTE_POLICY_SEED",
                        if operator_mode {
                            "ignored-invalid-seed-canary"
                        } else {
                            "77"
                        },
                    )
                    .env("PATH", empty_path.path())
                    .env("AIPERF_DATASET_REMOTE_CACHE_DIR", cache.path())
                    .env("AIPERF_DATASET_REMOTE_OFFLINE", "0")
                    .env_remove("HF_HUB_OFFLINE")
                    .env_remove("OPENAI_API_KEY");
                let before = origin.requests.load(Ordering::SeqCst);
                let before_default = origin.count_prefix(&default_path);
                let before_host = origin.count_prefix(&host_path);
                let before_payload = origin.payload_gets(if operator_mode {
                    &default_path
                } else {
                    &host_path
                });
                let output = bounded_output(&mut command);
                let diagnostics = format!(
                    "{}{}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
                assert!(
                    !diagnostics.contains("reference-private-canary"),
                    "{diagnostics}"
                );
                assert!(
                    !diagnostics.contains("ignored-invalid-seed-canary"),
                    "{diagnostics}"
                );
                if operator_mode && defaultless {
                    assert!(
                        !output.status.success(),
                        "isolated bare references must fail"
                    );
                    assert!(
                        diagnostics.contains("Config-v2 environment reference without a default cannot be resolved here")
                            && diagnostics.contains("the operator does not substitute ${VAR} from its own environment"),
                        "{diagnostics}"
                    );
                    assert!(
                        !diagnostics.contains("REMOTE_POLICY_"),
                        "isolated-reference diagnostics must not disclose tenant variable names: {diagnostics}"
                    );
                    assert_eq!(
                        origin.requests.load(Ordering::SeqCst),
                        before,
                        "operator bare reference must fail before origin access"
                    );
                    assert!(output.stdout.is_empty());
                    assert!(
                        policy_cluster
                            .submitted_documents()
                            .iter()
                            .all(|object| object["kind"] == "CustomResourceDefinition")
                    );
                    continue;
                }
                assert!(
                    output.status.success(),
                    "finite={finite}, operator={operator_mode}, defaultless={defaultless}, preview={preview}: {diagnostics}"
                );
                let selected_path = if operator_mode {
                    &default_path
                } else {
                    &host_path
                };
                assert!(
                    origin.payload_gets(selected_path) > before_payload,
                    "successful reference policy must acquire the actual selected source"
                );
                if operator_mode {
                    assert_eq!(
                        origin.count_prefix(&host_path),
                        before_host,
                        "operator may not read the submitter's source"
                    );
                } else {
                    assert_eq!(
                        origin.count_prefix(&default_path),
                        before_default,
                        "direct mode must not silently substitute the default source"
                    );
                }
                let objects = if preview {
                    serde_yaml::Deserializer::from_slice(&output.stdout)
                        .map(|value| serde_json::Value::deserialize(value).unwrap())
                        .collect::<Vec<_>>()
                } else {
                    policy_cluster.submitted_documents()
                };
                let (benchmark, seed) = if operator_mode {
                    let job = objects
                        .iter()
                        .find(|object| object["kind"] == "AIPerfJob")
                        .expect("actual operator CR");
                    assert!(
                        !serde_json::to_string(job)
                            .unwrap()
                            .contains("reference-private-canary")
                    );
                    (
                        job["spec"]["benchmark"].clone(),
                        job["spec"]
                            .get("randomSeed")
                            .or_else(|| job["spec"].get("random_seed"))
                            .unwrap()
                            .clone(),
                    )
                } else {
                    let map = objects
                        .iter()
                        .find(|object| {
                            object["kind"] == "ConfigMap"
                                && object["data"]["run_config.json"].is_string()
                        })
                        .expect("actual controller config");
                    let encoded = map["data"]["run_config.json"].as_str().unwrap();
                    assert!(!encoded.contains("reference-private-canary"));
                    let projection =
                        aiperf_core::protocol::controller::decode_controller_projection(
                            encoded.as_bytes(),
                        )
                        .unwrap();
                    let run = projection.inspection_run();
                    assert_eq!(run.cfg.models.as_ref().unwrap().items[0].name, "host-model");
                    let [Dataset::File(file)] = run.cfg.datasets.as_deref().unwrap() else {
                        panic!("selected source")
                    };
                    let public_source =
                        aiperf_core::model::exchange::redact::redact_url(&host_source);
                    assert!(file.path.as_deref().unwrap().starts_with(&public_source));
                    assert!(
                        file.path.as_deref()
                            == Some(format!("{public_source}#sha256={digest}").as_str())
                            || file.resolved_sha256.as_deref() == Some(digest.as_str())
                    );
                    if finite {
                        assert_eq!(file.format.as_deref(), Some("weka_trace"));
                    }
                    (
                        serde_json::to_value(&run.cfg).unwrap(),
                        serde_json::to_value(run.random_seed).unwrap(),
                    )
                };
                if operator_mode {
                    assert_eq!(
                        benchmark
                            .get("model")
                            .and_then(serde_json::Value::as_str)
                            .or_else(|| benchmark["models"]["items"][0]["name"].as_str()),
                        Some("operator-model")
                    );
                    let dataset = benchmark
                        .get("dataset")
                        .or_else(|| benchmark.get("datasets").and_then(|items| items.get(0)))
                        .unwrap();
                    assert!(
                        dataset["path"]
                            .as_str()
                            .unwrap()
                            .starts_with(&default_source)
                    );
                    if finite {
                        assert_eq!(dataset["format"], "weka_trace");
                    }
                    assert_eq!(seed.as_u64(), Some(42));
                } else {
                    assert_eq!(seed.as_u64(), Some(77));
                }
            }
        }
    }

    // One authoritative report per invocation, including automatic fallback.
    // Each accepted case must actually acquire: zero diagnostics from an early
    // exit or a reused host cache would not establish the ordering contract.
    for (mode, flags, preview) in [
        ("operator", vec!["--operator"], true),
        ("direct", vec!["--no-operator"], true),
        ("automatic", vec![], false),
    ] {
        let before = origin.requests.load(Ordering::SeqCst);
        let output = cli_invoke(
            &cluster,
            &flags,
            &["--no-fixed-schedule"],
            preview,
            &dataset,
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{mode}: {stderr}");
        assert!(
            origin.requests.load(Ordering::SeqCst) > before,
            "{mode}: expected real host acquisition"
        );
        assert_eq!(
            stderr.matches("WARN Remote Datasets:").count(),
            0,
            "HTTP without recognized expiry must not warn, {mode}: {stderr}"
        );
    }

    // A real warning witness: recognized expiry comfortably inside the one-hour
    // warning threshold, but beyond every bounded child deadline in this test.
    let expiry = (chrono::Utc::now() + chrono::Duration::minutes(30)).timestamp();
    let expiring =
        format!("http://{address}/short.jsonl?Expires={expiry}&Signature=short-warning-canary");
    for (mode, flags, preview) in [
        ("operator", vec!["--operator"], true),
        ("direct", vec!["--no-operator"], true),
        ("automatic", vec![], false),
    ] {
        let cluster = crate::kube_direct_management::Cluster::new();
        let before = origin.requests.load(Ordering::SeqCst);
        let output = cli_invoke(
            &cluster,
            &flags,
            &[
                "--no-fixed-schedule",
                "--env-from-secrets",
                "AIPERF_INJECTED_DATASET_URLS=warning-dataset/urls",
            ],
            preview,
            &expiring,
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{mode}: {stderr}");
        assert!(
            origin.requests.load(Ordering::SeqCst) > before,
            "{mode}: expected real acquisition"
        );
        assert_eq!(
            stderr.matches("WARN Remote Datasets:").count(),
            1,
            "{mode}: {stderr}"
        );
        assert!(
            stderr.contains("queueing may delay acquisition past expiry"),
            "{mode}: {stderr}"
        );
        assert!(!stderr.contains("short-warning-canary"), "{mode}: {stderr}");
    }

    // Preview does not read even a missing live independent-slot Secret.
    let cluster = crate::kube_direct_management::Cluster::new();
    let before = origin.requests.load(Ordering::SeqCst);
    let output = cli_invoke(
        &cluster,
        &["--no-operator"],
        &[
            "--no-fixed-schedule",
            "--env-from-secrets",
            "AIPERF_INJECTED_SECRET_SLOTS=preview-missing/slots",
        ],
        true,
        &dataset,
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(origin.requests.load(Ordering::SeqCst) > before);
    assert!(cluster.submitted_documents().is_empty());
}

#[cfg(all(feature = "remote-datasets", feature = "distributed"))]
#[test]
fn direct_profile_renders_remote_cache_budgets_and_controller_only_dataset_secret() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::direct_profile_renders_remote_cache_budgets_and_controller_only_dataset_secret"
        ),
        &[],
    ) {
        return;
    }
    use std::io::{Read as _, Write as _};
    use std::sync::atomic::{AtomicUsize, Ordering};

    let requests = std::sync::Arc::new(AtomicUsize::new(0));
    let server_requests = requests.clone();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("loopback listener");
    let address = listener.local_addr().expect("loopback address");
    let server = std::thread::spawn(move || {
        for _ in 0..3 {
            let (mut stream, _) = listener.accept().expect("accept");
            server_requests.fetch_add(1, Ordering::SeqCst);
            let mut buffer = [0_u8; 4096];
            let count = stream.read(&mut buffer).expect("read request");
            let request = String::from_utf8_lossy(&buffer[..count]);
            let (status, body) = if request.contains(".aiperf.json") {
                ("404 Not Found", "")
            } else {
                ("200 OK", "{\"timestamp\":1,\"input\":\"hello\"}\n")
            };
            write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nContent-Type: application/json\r\nETag: \"v1\"\r\nConnection: close\r\n\r\n{body}",
                body.len(),
            )
            .expect("write response");
        }
    });
    let directory = tempfile::tempdir().expect("direct remote fixture");
    let config = directory.path().join("remote.yaml");
    let url = format!("http://{address}/data.jsonl?X-Amz-Signature=direct-canary");
    fs::write(
        &config,
        format!(
            "schemaVersion: '2.0'\nrandomSeed: 42\nbenchmark:\n  model: m\n  tokenizer: {{name: builtin}}\n  endpoint: {{url: http://127.0.0.1:9, api_key: <redacted>}}\n  dataset: {{type: file, path: '{url}', format: mooncake_trace, sampling: sequential}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\npodTemplate:\n  env:\n  - name: AIPERF_DATASET_REMOTE_CACHE_DIR\n    value: /run/aiperf/remote-cache\n  - name: AIPERF_INJECTED_DATASET_URLS\n    valueFrom:\n      secretKeyRef:\n        name: dataset-urls\n        key: urls\n  - name: AIPERF_INJECTED_SECRET_SLOTS\n    valueFrom:\n      secretKeyRef:\n        name: endpoint-slots\n        key: slots\n"
        ),
    )
    .expect("write direct config");
    let empty_path = tempfile::tempdir().expect("empty PATH");
    let cache = tempfile::tempdir().expect("remote cache");
    let cluster = super::kube_direct_management::Cluster::new();
    // Direct submission reads the referenced tenant slot Secret from the
    // cluster, never from the submitting process environment.
    cluster.seed_object(
        "/api/v1/namespaces/bench/secrets/endpoint-slots",
        serde_json::json!({
            "apiVersion": "v1",
            "kind": "Secret",
            "metadata": {
                "name": "endpoint-slots",
                "namespace": "bench",
                "uid": "tenant-slots",
                "resourceVersion": "1",
            },
            "data": {"slots": base64::Engine::encode(
                &base64::engine::general_purpose::STANDARD,
                "{\"/cfg/endpoint/api_key\":\"endpoint-canary\"}",
            )},
        }),
    );
    let output = cluster
        .command(&[
            "kube",
            "profile",
            "--no-operator",
            "--config",
            config.to_str().unwrap(),
            "--name",
            "direct-remote",
            "--image",
            "aiperf:test",
            "-n",
            "bench",
        ])
        .env("PATH", empty_path.path())
        .env("AIPERF_DATASET_REMOTE_CACHE_DIR", cache.path())
        .env("AIPERF_DATASET_REMOTE_OFFLINE", "0")
        .env_remove("HF_HUB_OFFLINE")
        .env_remove("AIPERF_INJECTED_SECRET_SLOTS")
        .env("NO_PROXY", "127.0.0.1,localhost")
        .env("no_proxy", "127.0.0.1,localhost")
        .env_remove("PYTHONPATH")
        .env_remove("AIPERF_PYTHON")
        .output()
        .expect("run direct remote profile");
    assert!(output.status.success(), "{output:?}");
    let response = String::from_utf8_lossy(&output.stdout);
    assert!(response.contains("<redacted>"), "{response}");
    assert!(!response.contains("direct-canary"), "{response}");

    let documents = cluster.submitted_documents();
    let manifest = documents
        .iter()
        .filter(|document| document["kind"] != "Secret")
        .map(|document| serde_yaml::to_string(document).expect("public manifest document"))
        .collect::<Vec<_>>()
        .join("---\n");
    // The direct run keeps the redacted authored path and carries the
    // resolved content identity as typed resolved_sha256.
    for expected in [
        "resolved_sha256",
        "/run/aiperf/remote-cache",
        "AIPERF_DISTRIBUTED_CONNECT_TIMEOUT_SECS",
        "AIPERF_DISTRIBUTED_REGISTER_TIMEOUT_SECS",
        "AIPERF_K8S_HEALTH_DATASET_DOWNLOAD_STARTUP_BUDGET_SECONDS",
        "value: '3900'",
    ] {
        assert!(
            manifest.contains(expected),
            "missing {expected}: {manifest}"
        );
    }
    assert!(manifest.contains("<redacted>"));
    assert!(!manifest.contains("direct-canary"));
    let jobset = documents
        .iter()
        .find(|document| document["kind"] == "JobSet")
        .expect("direct JobSet");
    let jobs = jobset["spec"]["replicatedJobs"].as_array().unwrap();
    assert_eq!(jobs.len(), 2);
    // Inspect exact storage identities: counting YAML prefixes also counts
    // remote-cache-init names and cannot establish which container consumes it.
    for job in jobs {
        let pod = &job["template"]["spec"]["template"]["spec"];
        assert_eq!(
            pod["volumes"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|volume| volume["name"] == "remote-cache")
                .count(),
            1,
        );
        let mounts = pod["containers"][0]["volumeMounts"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|mount| mount["name"] == "remote-cache")
            .collect::<Vec<_>>();
        assert_eq!(mounts.len(), 1, "{}", job["name"]);
        assert_eq!(mounts[0]["mountPath"], "/run/aiperf/remote-cache");
        assert_eq!(mounts[0]["subPath"], "private");
        let init = pod["initContainers"]
            .as_array()
            .unwrap()
            .iter()
            .find(|container| container["name"] == "remote-cache-init")
            .expect("private cache initializer");
        assert_eq!(init["volumeMounts"][0]["name"], "remote-cache");
        assert_eq!(init["volumeMounts"][0]["mountPath"], "/cache");
    }
    let controller = jobs
        .iter()
        .find(|job| job["name"] == "controller")
        .expect("controller job");
    let sidecar = controller["template"]["spec"]["template"]["spec"]["containers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|container| container["name"] == "results-server")
        .expect("results sidecar");
    assert!(!sidecar["env"].as_array().unwrap().iter().any(|entry| {
        entry["name"]
            .as_str()
            .is_some_and(aiperf_kube::operator::objects::jobset_helpers::is_cache_root_env_name)
    }));
    assert!(
        sidecar["volumeMounts"]
            .as_array()
            .unwrap()
            .iter()
            .all(|mount| { mount["name"] != "remote-cache" })
    );
    assert_eq!(
        manifest
            .matches("name: AIPERF_INJECTED_DATASET_URLS")
            .count(),
        1
    );

    let config = documents
        .iter()
        .find(|document| document["kind"] == "ConfigMap")
        .expect("direct run ConfigMap");
    let projection = aiperf_core::protocol::controller::decode_controller_projection(
        config["data"]["run_config.json"]
            .as_str()
            .unwrap()
            .as_bytes(),
    )
    .expect("direct public projection");
    let secret = documents
        .iter()
        .find(|document| {
            document["kind"] == "Secret"
                && document["metadata"]["name"]
                    .as_str()
                    .is_some_and(|name| name.ends_with("-bootstrap"))
        })
        .expect("direct bootstrap Secret");
    let slots = |role: &str| {
        let bytes = base64::Engine::decode(
            &base64::engine::general_purpose::STANDARD,
            secret["data"][role].as_str().unwrap(),
        )
        .expect("role bootstrap");
        aiperf_core::protocol::controller::PrivateBootstrapMaterial::decode_private(&bytes)
            .expect("decode role bootstrap material")
            .execution_slots()
            .clone()
    };
    // This body runs alone in its own child process: any process spawned by a
    // concurrent test would otherwise inherit these injected credentials.
    let _independent_slots = aiperf_test_support::env_guard::EnvVarRestore::set(
        "AIPERF_INJECTED_SECRET_SLOTS",
        "{\"/cfg/endpoint/api_key\":\"endpoint-canary\"}",
    );
    let _dataset_urls =
        aiperf_test_support::env_guard::EnvVarRestore::unset("AIPERF_INJECTED_DATASET_URLS");
    let descriptor = aiperf_engine::distributed::join::CompatibilityDescriptor::for_run(
        aiperf_engine::distributed::join::BuildIdentity::current().expect("test build identity"),
        0,
        &projection,
    )
    .expect("test compatibility descriptor");
    let partition_digest = projection.global_digest().expect("partition digest");
    let worker_slots =
        aiperf_engine::distributed::endpoint_credentials::capture_landed_projection_credentials(
            &projection,
            &slots("worker"),
        )
        .expect("landed worker capture");
    let worker_run = aiperf_engine::distributed::join::restore_landed_checked(
        &projection,
        &descriptor,
        &descriptor,
        partition_digest,
        &worker_slots,
    )
    .expect("landed worker restore_checked");
    let controller_slots = slots("controller");
    let controller_values: std::collections::BTreeMap<String, String> = serde_json::from_slice(
        &controller_slots
            .encode_private()
            .expect("encode controller slots"),
    )
    .expect("controller slot values");
    for path in ["/cfg/datasets/0/path", "/cfg/input_config_datasets/0/path"] {
        let private = controller_values
            .get(path)
            .expect("controller-private raw dataset URL");
        assert!(private.starts_with(&url), "raw URL must be controller-only");
        let public = projection
            .secret_slots()
            .iter()
            .find(|slot| slot.path() == path)
            .and_then(|slot| slot.public_url())
            .expect("public dataset slot");
        assert!(public.contains("<redacted>"), "{public}");
        assert!(!public.contains("direct-canary"), "{public}");
        // The typed run carries the content identity, so the private and
        // public forms name the same authored source.
        assert_eq!(
            aiperf_core::model::exchange::redact::redact_url(private),
            public,
            "private and public forms name the identical source"
        );
    }
    let controller_slots =
        aiperf_engine::distributed::endpoint_credentials::capture_projection_credentials(
            &projection,
            &controller_slots,
        )
        .expect("controller capture");
    let controller_run = aiperf_engine::distributed::join::restore_checked(
        &projection,
        &descriptor,
        &descriptor,
        partition_digest,
        &controller_slots.slots,
    )
    .expect("controller restore_checked");
    let dataset_path = |run: &aiperf_core::config::model::BenchmarkRun| {
        let aiperf_core::config::model::dataset::Dataset::File(file) =
            &run.cfg.datasets.as_ref().unwrap()[0]
        else {
            panic!("file dataset")
        };
        file.path.as_deref().unwrap().to_owned()
    };
    let worker_path = dataset_path(&worker_run);
    assert!(worker_path.contains("<redacted>"), "{worker_path}");
    assert!(!worker_path.contains("direct-canary"));
    let controller_path = dataset_path(&controller_run);
    assert!(controller_path.starts_with(&url));
    assert!(controller_path.contains("direct-canary"));
    // Both roles restore one typed content identity selected by host pinning.
    let content_digest = |run: &aiperf_core::config::model::BenchmarkRun| {
        let aiperf_core::config::model::dataset::Dataset::File(file) =
            &run.cfg.datasets.as_ref().unwrap()[0]
        else {
            panic!("file dataset")
        };
        file.resolved_sha256.clone()
    };
    let worker_digest = content_digest(&worker_run);
    assert!(
        worker_digest
            .as_deref()
            .is_some_and(|digest| digest.len() == 64),
        "{worker_digest:?}"
    );
    assert_eq!(content_digest(&controller_run), worker_digest);
    assert_eq!(
        worker_run
            .cfg
            .endpoint
            .as_ref()
            .and_then(|endpoint| endpoint.api_key.as_deref()),
        Some("endpoint-canary")
    );
    assert_eq!(
        controller_run
            .cfg
            .endpoint
            .as_ref()
            .and_then(|endpoint| endpoint.api_key.as_deref()),
        Some("endpoint-canary")
    );
    server.join().expect("loopback server");
    assert_eq!(
        requests.load(Ordering::SeqCst),
        3,
        "direct host pinning must perform exactly one metadata, sidecar, and data request sequence"
    );
}

/// Bare Config-v2 input is exercised through named kube preview commands,
/// then through native materialization and the private slot restore boundary.
/// This does not execute a dataset fetch or claim config expand redaction.
#[cfg(feature = "distributed")]
#[test]
fn dataset_credentials_roundtrip_from_cli_manifest_to_native_restore() {
    use aiperf_core::protocol::controller::join::projection::LocalSecretSlots;
    const RAW: &str = "https://bucket.test/data.jsonl?X-Amz-Signature=artifact-canary";
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("bare-config.yaml");
    fs::write(
        &path,
        format!(
            "schemaVersion: '2.0'\nrandomSeed: 42\nbenchmark:\n  model: m\n  tokenizer: {{name: builtin}}\n  endpoint: {{url: http://127.0.0.1:9}}\n  dataset: {{type: file, path: '{RAW}', sampling: sequential}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n"
        ),
    )
    .unwrap();
    for leaf in ["generate", "profile"] {
        let mut args = vec![
            "kube",
            leaf,
            "--config",
            path.to_str().unwrap(),
            "--name",
            "dataset-roundtrip",
            "-n",
            "bench",
            "--env-from-secrets",
            "AIPERF_INJECTED_DATASET_URLS=dataset-urls/urls",
        ];
        if leaf == "generate" {
            args.push("--operator");
        } else {
            args.push("--manifest-dry-run");
        }
        let output = output_without_python(&args);
        assert!(output.status.success(), "{leaf}: {output:?}");
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(!text.contains("artifact-canary"), "{text}");
        assert!(text.contains("<redacted>"), "{text}");
        let mut job: serde_json::Value = serde_yaml::from_slice(&output.stdout).unwrap();
        job["metadata"]["uid"] = serde_json::json!("roundtrip-job-uid");
        job["metadata"]["generation"] = serde_json::json!(1);
        job["metadata"]["creationTimestamp"] = serde_json::json!("2026-11-08T00:00:00Z");
        job["spec"]["skipEndpointCheck"] = serde_json::json!(true);
        let output = spawn_private_role("--kube-materialize-job", &job, None);
        assert!(output.status.success(), "{output:?}");
        assert!(!String::from_utf8_lossy(&output.stdout).contains("artifact-canary"));
        let materialized: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        let public = materialized["runConfig"].as_str().unwrap();
        let projection =
            aiperf_core::protocol::controller::decode_controller_projection(public.as_bytes())
                .unwrap();
        let mut private = LocalSecretSlots::default();
        assert!(!projection.secret_slots().is_empty());
        for slot in projection.secret_slots() {
            assert!(slot.path().ends_with("/path"), "unexpected slot: {slot:?}");
            private.insert(slot, RAW.to_owned()).unwrap();
        }
        let restored = projection
            .restore(&private)
            .expect("restore private dataset URL");
        let aiperf_core::config::model::dataset::Dataset::File(file) =
            &restored.cfg.datasets.as_ref().unwrap()[0]
        else {
            panic!("file dataset")
        };
        assert_eq!(file.path.as_deref(), Some(RAW));
    }
    let mut source = fs::read_to_string(&path).unwrap();
    source.push_str("sweep: {type: grid, parameters: {phases.profiling.concurrency: [1, 2]}}\n");
    fs::write(&path, source).unwrap();
    let output = output_without_python(&[
        "kube",
        "sweep",
        "--config",
        path.to_str().unwrap(),
        "--manifest-dry-run",
        "-n",
        "bench",
        "--env-from-secrets",
        "AIPERF_INJECTED_DATASET_URLS=dataset-urls/urls",
    ]);
    assert!(output.status.success(), "{output:?}");
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(!text.contains("artifact-canary"), "{text}");
    assert!(text.contains("<redacted>"), "{text}");
    let manifest: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(manifest["kind"], "AIPerfSweep");
}

/// Public-preview-derived simulated admission, not actual submitted-CR capture
/// or a fabricated materializer success DTO. No API server, Python producer,
/// reconciliation lifecycle, controller, worker, or endpoint executes here.
#[cfg(feature = "distributed")]
#[test]
fn inline_public_cr_handoff_to_native_materializer() {
    use super::kube_benchmark_encoding::{
        DOMAIN_RECORD_PAIRS, domain_assert_records, domain_authored_records, domain_inline_config,
        domain_local_records, domain_observe, domain_raw_at,
    };
    use sha2::{Digest as _, Sha256};

    for (index, ids) in DOMAIN_RECORD_PAIRS.into_iter().enumerate() {
        for route in ["authored", "encoded", "generate"] {
            let label = format!("handoff-{index}-{route}");
            let directory = tempfile::tempdir().expect("native handoff fixture");
            let path = directory.path().join("inline.yaml");
            // Each numeric witness also exercises one type-authoring form;
            // this is three mapped forms, not their full Cartesian product.
            let dataset_type = match index {
                0 => "file",
                1 => "'${DOMAIN_DATASET_TYPE:file}'",
                _ => "\"{{ 'file' }}\"",
            };
            fs::write(
                &path,
                domain_inline_config(ids).replacen(
                    "type: file",
                    &format!("type: {dataset_type}"),
                    1,
                ),
            )
            .expect("write original inline config");
            let config = path.to_string_lossy();
            domain_local_records(directory.path(), &format!("{label}-local"), &config, ids);
            let mut args = vec![
                "kube",
                "profile",
                "--manifest-dry-run",
                "--operator",
                "--config",
                &config,
                "--name",
                "w3-handoff",
                "--image",
                "aiperf:test",
                "--namespace",
                "bench-ns",
            ];
            if route == "encoded" {
                args.extend(["--concurrency", "1"]);
            }
            if route == "generate" {
                args[1] = "generate";
                args.retain(|arg| *arg != "--manifest-dry-run");
            }
            let generated = output_without_python(&args);
            domain_observe(directory.path(), &format!("{label}-public-cr"), &generated);
            assert_eq!(generated.status.code(), Some(0), "{generated:?}");
            let original_records = domain_authored_records(
                std::str::from_utf8(&generated.stdout).expect("public CR UTF-8"),
            );
            domain_assert_records(&original_records, ids);
            let mut job: serde_json::Value =
                serde_yaml::from_slice(&generated.stdout).expect("actual public preview CR");
            assert_eq!(job["kind"], "AIPerfJob");
            // Match identity_projected_request in the operator:
            // stable name/namespace/UID/generation/creationTimestamp, opaque spec.
            // This preview has no transient metadata to discard. Only API-assigned
            // identity and the explicit offline probe opt-out are added; never filter
            // generated spec fields or restore values changed by preview redaction.
            job["metadata"]["uid"] = "w3-simulated-api-uid".into();
            job["metadata"]["generation"] = 1.into();
            job["metadata"]["creationTimestamp"] = "2026-10-22T00:00:00Z".into();
            job["spec"]["skipEndpointCheck"] = true.into();
            let request = job.to_string();
            fs::write(directory.path().join("materializer-request.json"), &request)
                .expect("retain actual handoff input");
            let empty_path = tempfile::tempdir().expect("native-only materializer PATH");
            let output = spawn_private_role_with_env(
                "--kube-materialize-job",
                &job,
                None,
                &[("PATH", empty_path.path().to_str().expect("PATH UTF-8"))],
            );
            domain_observe(
                directory.path(),
                &format!("{label}-native-response"),
                &output,
            );
            assert_eq!(output.status.code(), Some(0), "{output:?}");
            let response: serde_json::Value =
                serde_json::from_slice(&output.stdout).expect("real materializer response");
            assert_eq!(response["jobName"], "w3-handoff");
            assert_eq!(response["jobNamespace"], "bench-ns");
            assert_eq!(response["jobUid"], "w3-simulated-api-uid");
            assert_eq!(response["jobGeneration"], 1);
            assert_eq!(response["endpointProbe"]["checked"], false);
            // The fixture does not disable server metrics, so native collection
            // remains enabled by default and must reach version preflight.
            assert_eq!(response["serverMetricsEnabled"], true);
            assert_eq!(
                response["sourceDigest"],
                format!("sha256:{:x}", Sha256::digest(request.as_bytes()))
            );
            let run_config = response["runConfig"]
                .as_str()
                .expect("opaque runConfig STRING");
            assert_eq!(
                response["runDigest"],
                format!("sha256:{:x}", Sha256::digest(run_config.as_bytes()))
            );
            assert_eq!(
                domain_raw_at(run_config, &["kind"]),
                r#""aiperf.controller-projection""#
            );
            let records = domain_raw_at(
                run_config,
                &["projection", "run", "cfg", "datasets", "0", "records"],
            );
            domain_assert_records(&records, ids);
            assert_eq!(
                records, original_records,
                "exact admitted records text in opaque projection"
            );
            let projection = aiperf_core::protocol::controller::decode_controller_projection(
                run_config.as_bytes(),
            )
            .expect("actual native projection consumer");
            assert_eq!(
                aiperf_core::protocol::controller::encode_controller_projection(&projection)
                    .expect("native exact projection re-encode"),
                run_config,
                "opaque string survives native decode/encode without a Value round trip"
            );
        }
    }
}

#[test]
fn config_v2_parity_cr_weka_graph_ignore_trace_delays_reaches_the_resolved_run() {
    // A WEKA graph AIPerfJob authors "ignore the recorded trace delays" so a
    // concurrency-bounded phase builds real concurrency instead of pacing at
    // the recorded inter-turn gaps. Both Config-v2 homes reach the run-level
    // wire field: the benchmark root (`ignoreTraceDelays`) and the single
    // dataset's spelling (hoisted by the normalizer).
    let weka_job = |placement: &str| {
        let mut job = serde_json::json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
            "metadata": {"name": "weka-ignore-delays", "namespace": "bench", "uid": "weka-uid", "generation": 1, "creationTimestamp": "2026-11-04T00:00:00Z"},
            "spec": {"image": "aiperf:test", "schemaVersion": "2.0", "skipEndpointCheck": true,
                "benchmark": {
                    "model": "mock-model",
                    "endpoint": {"url": "http://127.0.0.1:9"},
                    "replayEngine": "graph",
                    "datasets": [{"name": "weka", "type": "file", "format": "weka_trace", "path": "/does/not/exist"}],
                    "phases": {"type": "concurrency", "concurrency": 1, "requests": 1}
                }
            }
        });
        match placement {
            "root" => job["spec"]["benchmark"]["ignoreTraceDelays"] = true.into(),
            "dataset" => job["spec"]["benchmark"]["datasets"][0]["ignoreTraceDelays"] = true.into(),
            other => panic!("unknown placement {other}"),
        }
        job
    };
    for placement in ["root", "dataset"] {
        let output = spawn_private_role("--kube-materialize-job", &weka_job(placement), None);
        assert!(output.status.success(), "{placement}: {output:?}");
        let response: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        let projection: serde_json::Value =
            serde_json::from_str(response["runConfig"].as_str().unwrap()).unwrap();
        let cfg = &projection["projection"]["run"]["cfg"];
        assert_eq!(
            cfg["ignore_trace_delays"], true,
            "{placement}: {projection}"
        );
        assert_eq!(cfg["replay_engine"], "graph", "{placement}: {projection}");
    }
    // The root spelling is strictly typed: a non-boolean is refused rather
    // than coerced into the run policy. (`yes` is not a usable sample: the
    // materializer's JSON-to-YAML round trip parses it as a YAML 1.1 boolean.)
    let mut malformed = weka_job("root");
    malformed["spec"]["benchmark"]["ignoreTraceDelays"] = serde_json::json!("not-a-bool");
    let rejected = spawn_private_role("--kube-materialize-job", &malformed, None);
    assert!(!rejected.status.success(), "{rejected:?}");
}

#[test]
fn config_v2_parity_cr_otel_resource_attributes_survive_materialization() {
    let attributes = serde_json::json!({"service.name": "configured-service", "team": "load-test"});
    for spelling in [
        "customResourceAttributes",
        "resourceAttributes",
        "custom_resource_attributes",
        "resource_attributes",
    ] {
        let mut job = serde_json::json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
            "metadata": {"name": "otel-attributes", "namespace": "bench", "uid": "otel-uid", "generation": 1, "creationTimestamp": "2026-10-26T00:00:00Z"},
            "spec": {"image": "aiperf:test", "schemaVersion": "2.0", "skipEndpointCheck": true,
                "benchmark": {"model": "mock-model", "endpoint": {"url": "http://127.0.0.1:9"},
                    "dataset": {"prompts": {"isl": 8, "osl": 4}},
                    "phases": {"type": "concurrency", "concurrency": 1, "requests": 1},
                    "otel": {"metricsUrl": "http://collector.example:4318/v1/metrics"}
                }
            }
        });
        job["spec"]["benchmark"]["otel"][spelling] = attributes.clone();
        let output = spawn_private_role("--kube-materialize-job", &job, None);
        assert!(output.status.success(), "{spelling}: {output:?}");
        let response: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        let projection: serde_json::Value =
            serde_json::from_str(response["runConfig"].as_str().unwrap()).unwrap();
        assert_eq!(
            projection["projection"]["run"]["cfg"]["export"]["otel"]["resource_attributes"],
            attributes,
            "{spelling}: {projection}"
        );
        job["spec"]["benchmark"]["otel"][spelling] =
            serde_json::json!({"otel-authored-key-canary": [42]});
        let rejected = spawn_private_role("--kube-materialize-job", &job, None);
        assert!(
            !rejected.status.success(),
            "{spelling}: invalid attribute type must fail"
        );
        let report: serde_json::Value = serde_json::from_slice(&rejected.stdout).unwrap();
        assert_eq!(
            report["diagnostics"][0]["path"],
            format!("benchmark.otel.{spelling}.*"),
            "{report}"
        );
        for output in [&rejected.stdout, &rejected.stderr] {
            assert!(
                !String::from_utf8_lossy(output).contains("otel-authored-key-canary"),
                "{spelling}: authored key must be redacted"
            );
        }
    }
}

#[test]
fn config_v2_parity_cr_connect_retry_policy_survives_materialization() {
    // Both Helm CRDs must declare endpoint.maxConnectRetries and
    // endpoint.connectRetryBackoffSeconds or the apiserver prunes them before
    // the materializer ever sees them (generate_crds.py owns that
    // projection from the Config v2 schema). This pins the materializer half
    // of the chain: an admitted job that authors the policy must reach the
    // resolved endpoint profile with the authored values.
    let job = serde_json::json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
        "metadata": {"name": "connect-retry", "namespace": "bench", "uid": "connect-retry-uid", "generation": 1, "creationTimestamp": "2026-11-06T00:00:00Z"},
        "spec": {"image": "aiperf:test", "schemaVersion": "2.0", "skipEndpointCheck": true,
            "benchmark": {"model": "mock-model",
                "endpoint": {
                    "url": "http://127.0.0.1:9",
                    "maxConnectRetries": 3,
                    "connectRetryBackoffSeconds": 1.5
                },
                "dataset": {"prompts": {"isl": 8, "osl": 4}},
                "phases": {"type": "concurrency", "concurrency": 1, "requests": 1}
            }
        }
    });
    let output = spawn_private_role("--kube-materialize-job", &job, None);
    assert!(output.status.success(), "{output:?}");
    let response: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let projection: serde_json::Value =
        serde_json::from_str(response["runConfig"].as_str().unwrap()).unwrap();
    let endpoint = &projection["projection"]["run"]["cfg"]["endpoint"];
    assert_eq!(endpoint["max_connect_retries"], 3, "{projection}");
    assert_eq!(
        endpoint["connect_retry_backoff_seconds"], 1.5,
        "{projection}"
    );
}

#[test]
fn public_catalog_cr_authoring_resolves_coordinates_and_consumption_policy() {
    for selector in ["name", "dataset"] {
        for phase_type in ["concurrency", "fixed_schedule"] {
            // Both catalog entries are timing-enabled, but exgentic is the
            // agentic replay corpus the fixed-schedule example documents.
            let catalog_id = if phase_type == "concurrency" {
                "semianalysis_cc_traces_weka_062126"
            } else {
                "exgentic"
            };
            let meta = aiperf_core::config::model::public_catalog::lookup(catalog_id).unwrap();
            let mut phase = serde_json::json!({"type": phase_type, "requests": 1});
            if phase_type == "concurrency" {
                phase["concurrency"] = serde_json::json!(2);
            }
            let mut dataset = serde_json::json!({"type": "public"});
            dataset[selector] = serde_json::json!(catalog_id);
            let job = serde_json::json!({
                "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
                "metadata": {"name": "public-catalog", "namespace": "bench", "uid": "catalog-uid", "generation": 1, "creationTimestamp": "2026-11-04T00:00:00Z"},
                "spec": {"image": "aiperf:test", "schemaVersion": "2.0", "skipEndpointCheck": true,
                    "benchmark": {"model": "mock-model", "endpoint": {"url": "http://127.0.0.1:9"},
                        "dataset": dataset, "phases": phase}}
            });
            let output = spawn_private_role("--kube-materialize-job", &job, None);
            assert!(
                output.status.success(),
                "{selector}/{phase_type}: {output:?}"
            );
            let response: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
            let projection: serde_json::Value =
                serde_json::from_str(response["runConfig"].as_str().unwrap()).unwrap();
            let cfg = &projection["projection"]["run"]["cfg"];
            let resolved = &cfg["datasets"][0];
            assert_eq!(resolved["name"], catalog_id);
            assert_eq!(resolved["format"], meta.format);
            assert_eq!(resolved["source"], meta.source);
            assert_eq!(resolved["options"], serde_json::json!(meta.options));
            assert_eq!(cfg["phases"][0]["type"], phase_type, "{cfg}");
        }
    }
}

#[test]
fn public_dataset_cr_rejections_name_paths_and_accepted_values_without_values() {
    for (dataset, path, accepted) in [
        (
            serde_json::json!({"type":"public"}),
            "benchmark.dataset.dataset",
            "semianalysis_cc_traces_weka_062126",
        ),
        (
            serde_json::json!({"type":"public", "dataset":"private-canary"}),
            "benchmark.dataset.dataset",
            "semianalysis_cc_traces_weka_062126",
        ),
        (
            serde_json::json!({"type":"public", "name":"private-canary"}),
            "benchmark.dataset.name",
            "semianalysis_cc_traces_weka_062126",
        ),
        (
            serde_json::json!({"type":"public", "source":{"type":"hugging_face", "dataset":""}}),
            "benchmark.dataset.source.dataset",
            "non-empty repository",
        ),
        (
            serde_json::json!({"type":"public", "source":{"type":"hugging_face"}}),
            "benchmark.dataset.source.dataset",
            "non-empty repository",
        ),
        (
            serde_json::json!({"type":"public", "format":"private-canary", "source":{"type":"hugging_face", "dataset":"org/repo"}}),
            "benchmark.dataset.format",
            "hf_conversation",
        ),
        (
            serde_json::json!({"type":"public", "source":{"type":"hugging_face", "dataset":"org/repo", "format":"private-canary"}}),
            "benchmark.dataset.source.format",
            "hf_conversation",
        ),
        (
            serde_json::json!({"type":"public", "dataset":"sharegpt", "isl":8}),
            "benchmark.dataset.isl",
            "only for type: synthetic",
        ),
        (
            serde_json::json!({"type":"public", "dataset":"weka_hf"}),
            "benchmark.dataset.hf_weka_dataset",
            "non-empty Hugging Face repository",
        ),
        (
            serde_json::json!({"type":"private-canary"}),
            "benchmark.dataset.type",
            "synthetic, file, public, agent_tasks",
        ),
        (
            serde_json::json!({"type":"public", "source":"private-canary"}),
            "benchmark.dataset.source",
            "hugging_face",
        ),
        (
            serde_json::json!({"type":"public", "source":{"dataset":"private-canary"}}),
            "benchmark.dataset.source.type",
            "hugging_face",
        ),
        (
            serde_json::json!({"type":"public", "source":{"type":"private-canary", "dataset":"private-canary"}}),
            "benchmark.dataset.source.type",
            "hugging_face",
        ),
        (
            serde_json::json!({"type":"public", "dataset":"sharegpt", "prompts":{"isl":8}}),
            "benchmark.dataset.prompts.isl",
            "public prompts accept only corpus",
        ),
        (
            serde_json::json!({"type":"file", "dataset":"sharegpt", "path":"/tmp/input"}),
            "benchmark.dataset.dataset",
            "not accepted for this dataset form",
        ),
        (
            serde_json::json!({"type":"public", "private-canary":true}),
            "benchmark.dataset.*",
            "accepted",
        ),
    ] {
        let job = serde_json::json!({
            "apiVersion":"aiperf.nvidia.com/v1alpha1", "kind":"AIPerfJob",
            "metadata":{"name":"invalid-public", "namespace":"bench", "uid":"invalid-uid", "generation":1, "creationTimestamp":"2026-11-04T00:00:00Z"},
            "spec":{"image":"aiperf:test", "schemaVersion":"2.0", "skipEndpointCheck":true,
                "benchmark":{"model":"mock-model", "endpoint":{"url":"http://127.0.0.1:9"},
                    "dataset":dataset, "phases":{"type":"concurrency", "concurrency":1, "requests":1}}}
        });
        let output = spawn_private_role("--kube-materialize-job", &job, None);
        assert!(!output.status.success(), "invalid dataset accepted");
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(report["diagnostics"][0]["path"], path, "{report}");
        assert!(
            report["diagnostics"][0]["message"]
                .as_str()
                .unwrap()
                .contains(accepted),
            "{report}"
        );
        for bytes in [&output.stdout, &output.stderr] {
            let text = String::from_utf8_lossy(bytes);
            assert!(
                !text.contains("private-canary") && !text.contains("<unknown>"),
                "{text}"
            );
        }
    }
}

/// A public loader that declares no `has_timing_data` cannot establish the
/// recorded timeline a `fixed_schedule` phase replays, so resolution refuses
/// it with the closed static guidance that offers `type: concurrency`. The
/// diagnostic names only the authored phase *index*; the authored phase name
/// never reaches stdout or stderr.
#[test]
fn public_dataset_fixed_schedule_rejection_is_closed_and_offers_concurrency() {
    for index in [0, 1] {
        let fixed = serde_json::json!({"name":"private-canary", "kind":"profiling", "type":"fixed_schedule", "requests":1});
        let phases = if index == 0 {
            fixed
        } else {
            serde_json::json!([{"name":"first", "kind":"profiling", "type":"concurrency", "concurrency":1, "requests":1}, fixed])
        };
        let job = serde_json::json!({
            "apiVersion":"aiperf.nvidia.com/v1alpha1", "kind":"AIPerfJob",
            "metadata":{"name":"timing-less", "namespace":"bench", "uid":"timing-uid", "generation":1, "creationTimestamp":"2026-11-04T00:00:00Z"},
            "spec":{"image":"aiperf:test", "schemaVersion":"2.0", "skipEndpointCheck":true,
                "benchmark":{"model":"mock-model", "endpoint":{"url":"http://127.0.0.1:9"},
                    "dataset":{"type":"public", "name":"sharegpt"}, "phases":phases}}
        });
        let output = spawn_private_role("--kube-materialize-job", &job, None);
        assert!(!output.status.success(), "{index}: {output:?}");
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(
            report["diagnostics"][0]["path"],
            if index == 0 {
                "benchmark.phases.type".to_owned()
            } else {
                format!("benchmark.phases[{index}].type")
            },
            "{report}"
        );
        assert!(
            report["diagnostics"][0]["message"]
                .as_str()
                .unwrap()
                .contains("type: concurrency"),
            "{report}"
        );
        for bytes in [&output.stdout, &output.stderr] {
            assert!(!String::from_utf8_lossy(bytes).contains("private-canary"));
        }
    }
}

/// `weka_trace` is a timing-enabled format: the catalog
/// declares `has_timing: true` for every WEKA corpus (the oracle's
/// `PublicDatasetLoaderMetadata.has_timing_data: true`), and an *unset* engine
/// selector resolves a fixed-schedule WEKA run to the graph arm. The CR
/// therefore materializes instead of being refused, and the authored
/// `fixed_schedule` phase survives into the resolved run.
#[test]
fn public_weka_fixed_schedule_is_admitted_on_the_graph_arm() {
    for index in [0, 1] {
        let fixed = serde_json::json!({"name":"profiling", "kind":"profiling", "type":"fixed_schedule", "requests":1});
        let phases = if index == 0 {
            fixed
        } else {
            serde_json::json!([{"name":"first", "kind":"profiling", "type":"concurrency", "concurrency":1, "requests":1}, fixed])
        };
        let job = serde_json::json!({
            "apiVersion":"aiperf.nvidia.com/v1alpha1", "kind":"AIPerfJob",
            "metadata":{"name":"weka-timing", "namespace":"bench", "uid":"timing-uid", "generation":1, "creationTimestamp":"2026-11-04T00:00:00Z"},
            "spec":{"image":"aiperf:test", "schemaVersion":"2.0", "skipEndpointCheck":true,
                "benchmark":{"model":"mock-model", "endpoint":{"url":"http://127.0.0.1:9"},
                    "dataset":{"type":"public", "name":"semianalysis_cc_traces_weka_062126"}, "phases":phases}}
        });
        let output = spawn_private_role("--kube-materialize-job", &job, None);
        assert!(output.status.success(), "{index}: {output:?}");
        let response: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        let projection: serde_json::Value =
            serde_json::from_str(response["runConfig"].as_str().unwrap()).unwrap();
        let cfg = &projection["projection"]["run"]["cfg"];
        assert_eq!(
            cfg["datasets"][0]["format"], "weka_trace",
            "{index}: {projection}"
        );
        assert_eq!(
            cfg["phases"][index]["type"], "fixed_schedule",
            "{index}: {projection}"
        );
    }
}

#[test]
fn dataset_envelope_rejections_are_closed_before_item_lowering() {
    for (owners, path, accepted) in [
        (
            serde_json::json!({"datasets":"private-canary"}),
            "benchmark.datasets",
            "one-item list",
        ),
        (
            serde_json::json!({"datasets":[]}),
            "benchmark.datasets",
            "accepted length: 1",
        ),
        (
            serde_json::json!({"datasets":[{"type":"public", "dataset":"sharegpt"}]}),
            "benchmark.datasets[0].name",
            "non-empty",
        ),
        (
            serde_json::json!({"datasets":[{"name":"a"}, {"name":"b"}]}),
            "benchmark.datasets",
            "accepted length: 1",
        ),
        (
            serde_json::json!({"dataset":{"type":"public", "name":"sharegpt"}, "datasets":[]}),
            "benchmark",
            "do not combine owners",
        ),
    ] {
        let mut benchmark = serde_json::json!({"model":"mock-model", "endpoint":{"url":"http://127.0.0.1:9"}, "phases":{"type":"concurrency", "concurrency":1, "requests":1}});
        benchmark
            .as_object_mut()
            .unwrap()
            .extend(owners.as_object().unwrap().clone());
        let job = serde_json::json!({
            "apiVersion":"aiperf.nvidia.com/v1alpha1", "kind":"AIPerfJob",
            "metadata":{"name":"invalid-envelope", "namespace":"bench", "uid":"envelope-uid", "generation":1, "creationTimestamp":"2026-11-04T00:00:00Z"},
            "spec":{"image":"aiperf:test", "schemaVersion":"2.0", "skipEndpointCheck":true, "benchmark":benchmark}
        });
        let output = spawn_private_role("--kube-materialize-job", &job, None);
        assert!(!output.status.success());
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(report["diagnostics"][0]["path"], path, "{report}");
        assert!(
            report["diagnostics"][0]["message"]
                .as_str()
                .unwrap()
                .contains(accepted),
            "{report}"
        );
        for bytes in [&output.stdout, &output.stderr] {
            assert!(!String::from_utf8_lossy(bytes).contains("private-canary"));
        }
    }
}

#[test]
fn private_template_roles_apply_the_invalid_data_cap_before_input() {
    for flag in [
        "--kube-materialize-job",
        "--kube-validate-job",
        "--kube-validate-sweep",
        #[cfg(feature = "eval-kubernetes")]
        "--kube-materialize-eval",
        #[cfg(feature = "eval-kubernetes")]
        "--kube-validate-eval-receipt",
    ] {
        let output = spawn_private_role_without_input(flag, Some("invalid-cap-fixture"));
        assert!(!output.status.success(), "{flag}: {output:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("AIPERF_MATERIALIZER_MAX_DATA_BYTES"),
            "{flag}: {output:?}"
        );
    }
}

fn run_job_materializer(model: &str, data_cap: Option<&str>) -> Output {
    run_job_materializer_with_env(model, data_cap, &[])
}

fn run_job_materializer_with_env(
    model: &str,
    data_cap: Option<&str>,
    env: &[(&str, &str)],
) -> Output {
    let job = serde_json::json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfJob",
        "metadata": {
            "name": "example",
            "namespace": "bench",
            "uid": "job-uid",
            "generation": 1,
            "creationTimestamp": "2026-09-25T00:00:00Z",
        },
        "spec": {
            "image": "aiperf:test",
            "schemaVersion": "2.0",
            "benchmark": {
                "model": model,
                "endpoint": {"url": "http://127.0.0.1:9"},
                "dataset": {"prompts": {"isl": 8, "osl": 4}},
                "phases": {"type": "concurrency", "concurrency": 1, "requests": 1},
            },
        },
    });
    spawn_private_role_with_env("--kube-materialize-job", &job, data_cap, env)
}

#[test]
fn job_materializer_endpoint_env_controls_change_http_execution_and_reject_invalid_values() {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        for socket in listener.incoming() {
            let Ok(mut socket) = socket else { break };
            std::thread::spawn(move || {
                let mut buffer = [0_u8; 8192];
                let _ = socket.read(&mut buffer);
                std::thread::sleep(std::time::Duration::from_millis(100));
                let _ = socket.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                );
            });
        }
    });
    let mut job = serde_json::json!({
        "apiVersion":"aiperf.nvidia.com/v1alpha1", "kind":"AIPerfJob",
        "metadata":{"name":"timing-proof", "namespace":"bench", "uid":"job-uid", "generation":1},
        "spec":{"image":"aiperf:test", "schemaVersion":"2.0", "benchmark":{
            "model":"m", "endpoint":{"url":format!("http://{address}")},
            "dataset":{"prompts":{"isl":8,"osl":4}},
            "phases":{"type":"concurrency","concurrency":1,"requests":1}
        }}
    });
    for (timeout, reachable) in [("0.005", false), ("2", true)] {
        let output = spawn_private_role_with_env(
            "--kube-materialize-job",
            &job,
            None,
            &[
                ("AIPERF_ENDPOINT_CHECK_TIMEOUT", timeout),
                ("AIPERF_ENDPOINT_CHECK_DNS_RETRIES", "1"),
                ("AIPERF_ENDPOINT_CHECK_DNS_RETRY_DELAY", "0.5"),
            ],
        );
        assert!(output.status.success(), "{output:?}");
        let response: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(response["endpointProbe"]["checked"], true);
        assert_eq!(response["endpointProbe"]["reachable"], reachable);
        assert_eq!(response["endpointProbe"]["dnsFailed"], false);
    }
    // A remote address that cannot be reached directly must retain ambient
    // proxy support; loopback must work even with a deliberately broken proxy.
    let local_url = format!("http://{address}");
    let abbreviated_loopback = format!("http://127.1:{}", address.port());
    let dotted_localhost = format!("http://localhost.:{}", address.port());
    for (endpoint, proxy) in [
        ("http://192.0.2.1:9", local_url.as_str()),
        (local_url.as_str(), "http://127.0.0.1:9"),
        (abbreviated_loopback.as_str(), "http://127.0.0.1:9"),
        (dotted_localhost.as_str(), "http://127.0.0.1:9"),
    ] {
        job["spec"]["benchmark"]["endpoint"]["url"] = serde_json::json!(endpoint);
        let output = spawn_private_role_with_env(
            "--kube-materialize-job",
            &job,
            None,
            &[
                ("AIPERF_ENDPOINT_CHECK_TIMEOUT", "2"),
                ("AIPERF_ENDPOINT_CHECK_DNS_RETRIES", "1"),
                ("AIPERF_ENDPOINT_CHECK_DNS_RETRY_DELAY", "0.5"),
                ("HTTP_PROXY", proxy),
                ("http_proxy", proxy),
                ("HTTPS_PROXY", ""),
                ("https_proxy", ""),
                ("ALL_PROXY", ""),
                ("all_proxy", ""),
                ("NO_PROXY", ""),
                ("no_proxy", ""),
            ],
        );
        assert!(output.status.success(), "{endpoint}: {output:?}");
        let response: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(
            response["endpointProbe"]["reachable"], true,
            "{endpoint}: {response}"
        );
        assert_eq!(response["endpointProbe"]["dnsFailed"], false);
    }
    job["spec"]["skipEndpointCheck"] = serde_json::json!(true);
    for (key, value) in [
        ("AIPERF_ENDPOINT_CHECK_TIMEOUT", "secret-canary"),
        ("AIPERF_ENDPOINT_CHECK_DNS_RETRIES", "11"),
        ("AIPERF_ENDPOINT_CHECK_DNS_RETRY_DELAY", "NaN"),
    ] {
        let output =
            spawn_private_role_with_env("--kube-materialize-job", &job, None, &[(key, value)]);
        assert!(!output.status.success(), "{key}: {output:?}");
        assert!(!String::from_utf8_lossy(&output.stdout).contains("secret-canary"));
        assert!(!String::from_utf8_lossy(&output.stderr).contains("secret-canary"));
    }
}

/// The materializer's data-segment cap must not disturb an ordinary job,
/// including the endpoint probe runtime.
#[test]
fn job_materializer_succeeds_under_the_default_data_cap() {
    let output = run_job_materializer("m-{{ 1 + 1 }}", None);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let response: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("materialization JSON");
    let run: serde_json::Value = serde_json::from_str(
        response["runConfig"]
            .as_str()
            .expect("materialized run config"),
    )
    .expect("run config JSON");
    assert!(run.to_string().contains("m-2"), "{run}");
}

/// The materializer runs in the operator pod, so its environment
/// holds operator credentials. A tenant AIPerfJob authoring `${VAR}` must not
/// receive the operator's value: a defaulted reference takes its default and
/// an undefaulted one is rejected with a value-free diagnostic, never substituted.
#[cfg(feature = "distributed")]
#[test]
fn job_materializer_never_substitutes_operator_environment() {
    const VAR: &str = "AIPERF_TEST_OPERATOR_TOKEN_CANARY";
    const CANARY: &str = "operator-canary-value";
    let env = [(VAR, CANARY)];

    let defaulted = run_job_materializer_with_env(&format!("m-${{{VAR}:fallback}}"), None, &env);
    let stdout = String::from_utf8_lossy(&defaulted.stdout);
    let stderr = String::from_utf8_lossy(&defaulted.stderr);
    assert!(
        !stdout.contains(CANARY) && !stderr.contains(CANARY),
        "operator environment value leaked from the defaulted reference"
    );
    assert_eq!(defaulted.status.code(), Some(0), "stderr: {stderr}");
    let response: serde_json::Value = serde_json::from_slice(&defaulted.stdout).expect("JSON");
    let projection = aiperf_core::protocol::controller::decode_controller_projection(
        response["runConfig"]
            .as_str()
            .expect("run config")
            .as_bytes(),
    )
    .expect("public controller projection");
    let private = base64::Engine::decode(
        &base64::engine::general_purpose::STANDARD,
        response["executionSlots"].as_str().expect("private slots"),
    )
    .expect("private slot transport");
    let slots =
        aiperf_core::protocol::controller::join::projection::LocalSecretSlots::decode_private(
            &private,
        )
        .expect("private slots");
    let run = serde_json::to_value(
        projection
            .restore(&slots)
            .expect("restore local provenance"),
    )
    .unwrap();
    assert_eq!(run["cfg"]["models"]["items"][0]["name"], "m-fallback");

    let required = run_job_materializer_with_env(&format!("m-${{{VAR}}}"), None, &env);
    let stdout = String::from_utf8_lossy(&required.stdout);
    let stderr = String::from_utf8_lossy(&required.stderr);
    assert!(
        !stdout.contains(CANARY) && !stderr.contains(CANARY),
        "operator environment value leaked from the undefaulted reference"
    );
    assert_eq!(required.status.code(), Some(2), "stderr: {stderr}");
    let report: serde_json::Value = serde_json::from_slice(&required.stdout).expect("report");
    assert_eq!(report["schemaVersion"], "aiperf.kube-config-rejection.v1");
    assert_eq!(report["diagnostics"].as_array().map(Vec::len), Some(1));
    assert_eq!(report["diagnostics"][0]["path"], "benchmark");
    assert_eq!(report["diagnostics"][0]["code"], "invalid_value");
    assert_eq!(
        report["diagnostics"][0]["message"],
        "environment reference requires a default"
    );
    assert_eq!(stderr.trim(), "native AIPerfJob materialization rejected");
}

/// MiniJinja checks string repetition and concatenation estimates against fuel
/// before each operation. The doubling bomb must fail closed instead of growing
/// without bound; RLIMIT_DATA remains a safety net for unmetered allocations.
#[cfg(target_os = "linux")]
#[test]
fn job_materializer_template_fuel_stops_a_set_doubling_bomb() {
    let bomb = "{% set s = 'x' * 100000000 %}{% set s = s ~ s %}{% set s = s ~ s %}\
                {% set s = s ~ s %}{% set s = s ~ s %}m-{{ s | length }}";
    let scaled = bomb.replace("100000000", "1000");
    // The materializer's own baseline (mimalloc's arena reservation included)
    // needs about 1.1 GiB of data segment; 2 GiB admits an ordinary job.
    let cap = Some("2147483648");
    let ordinary = run_job_materializer(&scaled, cap);
    assert_eq!(ordinary.status.code(), Some(0), "{ordinary:?}");
    assert!(
        String::from_utf8_lossy(&ordinary.stdout).contains("m-16000"),
        "the same template shape must render at ordinary size: {ordinary:?}"
    );
    let started = std::time::Instant::now();
    let output = run_job_materializer(bomb, cap);
    assert_eq!(output.status.code(), Some(2), "{output:?}");
    let report: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("closed rejection report");
    assert_eq!(report["schemaVersion"], "aiperf.kube-config-rejection.v1");
    assert_eq!(report["truncated"], false);
    assert_eq!(report["diagnostics"].as_array().map(Vec::len), Some(1));
    assert_eq!(report["diagnostics"][0]["path"], "");
    assert_eq!(report["diagnostics"][0]["code"], "invalid");
    assert!(
        report["diagnostics"][0]["message"]
            .as_str()
            .is_some_and(|message| message.contains("detail is withheld")),
        "{report}"
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(stderr.trim(), "native AIPerfJob materialization rejected");
    assert!(
        !stdout.contains("100000000")
            && !stdout.contains("{% set")
            && !stderr.contains("100000000")
            && !stderr.contains("{% set"),
        "the rejection must not echo the authored bomb: {output:?}"
    );
    assert!(started.elapsed() < std::time::Duration::from_secs(60));
}

/// A credentialed AIPerfJob's redaction placeholders are
/// restored from the pod's Secret-backed environment by the native
/// controller before the run crosses the protocol-v2 boundary, and a
/// placeholder with no injected value refuses instead of authenticating as
/// `<redacted>`.
#[cfg(feature = "distributed")]
mod controller_credential_restore {
    use super::spawn_private_role_with_env;
    use std::path::Path;
    use std::process::{Child, Command, Output, Stdio};
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    const KEY: &str = "sk-controller-restore-test";
    const NAMED_PROXY_RAW: &str =
        "http://controller-proxy-user:named-controller-proxy-secret@proxy.test:3128";
    const NAMED_PROXY_REDACTED: &str = "http://<redacted>@proxy.test:3128";

    /// The controller role binds its API listener on a fixed port, so its
    /// process runs serialize within this binary.
    static CONTROLLER_LOCK: Mutex<()> = Mutex::new(());

    fn mock_server_bin() -> &'static std::path::PathBuf {
        crate::e2e_mock::mock_server_bin()
    }

    /// A mock on a kernel-assigned port, identified by its own pid-matched
    /// listening announcement rather than a released-then-rebound probe port
    /// whose bare connect could reach another test's server.
    struct MockServer {
        _process: crate::e2e_mock::MockProcess,
        port: u16,
    }

    impl MockServer {
        fn spawn() -> Self {
            let (process, port) = crate::e2e_mock::MockProcess::spawn_announced_redacting(
                Command::new(mock_server_bin()).args(["--api-key", KEY]),
                &[KEY],
            );
            Self {
                _process: process,
                port,
            }
        }
    }

    /// Materialize the public projection and independent private slots exactly
    /// as the operator does. The public run never carries the endpoint key.
    ///
    /// The literal `preparedCorpusBaseUrl: null` veto is required here, and it
    /// is part of what the operator's own authoring can say. The materializer
    /// auto-enables prepared-corpus delivery for every eligible scheduled job,
    /// stamping the cluster-DNS controller URL and the paired
    /// `0.0.0.0:9700` hub bind. Only a process that promotes to the distributed
    /// controller can serve or restore it, and promotion happens for a
    /// cross-host launcher or `worker_groups > 1`
    /// (`aiperf::execute_mode`, `is_cross_host_launcher`). These
    /// tests run the materialized run through a same-host, single-worker-group
    /// controller, which the launcher treats as a plain single-process run, so
    /// the auto URL would make execution demand a snapshot nothing here can
    /// install — and the auto URL's `*.svc.cluster.local` authority does not
    /// resolve off-cluster anyway. Delivery has its own coverage; these tests
    /// assert credential restoration.
    fn materialize_credentialed_job(port: u16, api_key: &str) -> serde_json::Value {
        let job = serde_json::json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1",
            "kind": "AIPerfJob",
            "metadata": {
                "name": "cred-restore",
                "namespace": "bench",
                "uid": "job-uid",
                "generation": 1,
                "creationTimestamp": "2026-10-17T00:00:00Z",
            },
            "spec": {
                "image": "aiperf:test",
                "schemaVersion": "2.0",
                "skipEndpointCheck": true,
                "podTemplate": {
                    "env": [{
                        "name": "AIPERF_INJECTED_API_KEY",
                        "valueFrom": {"secretKeyRef": {"name": "llm", "key": "api-key"}},
                    }],
                },
                "benchmark": {
                    "model": "m",
                    "tokenizer": {"name": "builtin"},
                    "endpoint": {
                        "url": format!("http://127.0.0.1:{port}"),
                        "type": "chat",
                        "apiKey": api_key,
                    },
                    "dataset": {"prompts": {"isl": 8, "osl": 4}},
                    "phases": {"type": "concurrency", "concurrency": 1, "requests": 4},
                    "runtime": {"preparedCorpusBaseUrl": null},
                },
            },
        });
        let output = spawn_private_role_with_env("--kube-materialize-job", &job, None, &[]);
        assert_eq!(
            output.status.code(),
            Some(0),
            "materialize: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).expect("materialization JSON")
    }

    fn public_projection(materialization: &serde_json::Value) -> serde_json::Value {
        serde_json::from_str(
            materialization["runConfig"]
                .as_str()
                .expect("materialized public projection"),
        )
        .expect("projection JSON")
    }

    fn named_proxy_protocol_run(
        port: u16,
        proxy: &str,
    ) -> aiperf_core::config::model::BenchmarkRun {
        let materialization = materialize_credentialed_job(port, KEY);
        let projection = aiperf_core::protocol::controller::decode_controller_projection(
            materialization["runConfig"].as_str().unwrap().as_bytes(),
        )
        .expect("decode base native projection");
        let private = base64::Engine::decode(
            &base64::engine::general_purpose::STANDARD,
            materialization["executionSlots"].as_str().unwrap(),
        )
        .expect("decode base private slots");
        let slots =
            aiperf_core::protocol::controller::join::projection::LocalSecretSlots::decode_private(
                &private,
            )
            .expect("decode base slot values");
        let mut run = projection
            .restore(&slots)
            .expect("restore base protocol-v2 BenchmarkRun");
        run.cfg.endpoint_profiles.insert(
            "named".to_owned(),
            serde_json::json!({
                "type": "chat",
                "urls": [format!("http://127.0.0.1:{port}/v1")],
                "streaming": true,
                "proxy": proxy,
            }),
        );
        run.cfg
            .input_config_fields
            .get_or_insert_with(Default::default)
            .insert("endpoint_profiles".to_owned());
        run
    }

    fn project_named_proxy_run(
        run: &aiperf_core::config::model::BenchmarkRun,
    ) -> (
        aiperf_core::protocol::controller::join::projection::SecretFreeRun,
        aiperf_core::protocol::controller::join::projection::LocalSecretSlots,
    ) {
        aiperf_core::protocol::controller::join::projection::SecretFreeRun::extract_platform(run)
            .expect("project protocol-v2 named proxy")
    }

    fn named_proxy_materialization(
        run: &aiperf_core::config::model::BenchmarkRun,
    ) -> serde_json::Value {
        let (projection, slots) = project_named_proxy_run(run);
        let public = aiperf_core::protocol::controller::encode_controller_projection(&projection)
            .expect("encode named proxy public projection");
        let private = base64::Engine::encode(
            &base64::engine::general_purpose::STANDARD,
            slots
                .encode_private()
                .expect("encode named proxy private slots"),
        );
        serde_json::json!({"runConfig": public, "executionSlots": private})
    }

    fn run_controller(
        run: &serde_json::Value,
        directory: &tempfile::TempDir,
        injected: Option<(&str, &str)>,
    ) -> Output {
        let (child, _guard) = spawn_controller(run, directory, injected);
        child.wait_with_output().expect("run controller")
    }

    /// Spawns the controller without waiting, holding the controller-port
    /// lock for the lifetime of the returned guard.
    fn spawn_controller(
        run: &serde_json::Value,
        directory: &tempfile::TempDir,
        injected: Option<(&str, &str)>,
    ) -> (Child, std::sync::MutexGuard<'static, ()>) {
        let guard = CONTROLLER_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut projection = public_projection(run);
        let artifacts = directory.path().join("artifacts");
        projection["projection"]["run"]["artifact_dir"] = serde_json::json!(artifacts);
        let path = directory.path().join("run_config.json");
        std::fs::write(&path, projection.to_string()).expect("write public projection");
        let private = base64::Engine::decode(
            &base64::engine::general_purpose::STANDARD,
            run["executionSlots"]
                .as_str()
                .expect("private execution slots"),
        )
        .expect("decode execution slot transport");
        let slots =
            aiperf_core::protocol::controller::join::projection::LocalSecretSlots::decode_private(
                &private,
            )
            .expect("decode private slots");
        let material = aiperf_core::protocol::controller::PrivateBootstrapMaterial::generate(
            aiperf_core::protocol::controller::join::TrustMode::Token,
            slots,
        )
        .expect("mint independent controller bootstrap");
        let bootstrap = directory.path().join("controller.bin");
        std::fs::write(
            &bootstrap,
            material.encode_private().expect("encode bootstrap"),
        )
        .expect("write private controller bootstrap");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&bootstrap, std::fs::Permissions::from_mode(0o600))
                .expect("make controller bootstrap private");
        }
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command
            .args(["controller", "--benchmark-run"])
            .arg(&path)
            .env_remove("AIPERF_PRIVATE_BOOTSTRAP")
            .env_remove("AIPERF_PRIVATE_BOOTSTRAP_FILE")
            .env_remove("AIPERF_INJECTED_SECRET_SLOTS")
            .env("AIPERF_CONTROLLER_PRIVATE_BOOTSTRAP_FILE", &bootstrap)
            .env("AIPERF_RUN_ID", material.public_run_id())
            .env(
                aiperf_core::protocol::controller::join::DISTRIBUTED_TRUST_ENV,
                "token",
            )
            .env_remove("PYTHONPATH")
            .env_remove("AIPERF_PYTHON")
            .env_remove("AIPERF_INJECTED_API_KEY")
            .env_remove("AIPERF_INJECTED_HEADERS")
            .env_remove("AIPERF_INJECTED_ENDPOINT_URLS")
            .env_remove("AIPERF_INJECTED_PROXY_URL")
            .env_remove("OPENAI_API_KEY")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some((name, value)) = injected {
            command.env(name, value);
        }
        (command.spawn().expect("spawn controller"), guard)
    }

    /// Finds `name` anywhere below `root` with a bounded walk.
    ///
    /// The controller consumes its execution child's protocol-v2 event stream
    /// for the read-only observation surface instead of inheriting it onto
    /// stdout, so run-completion evidence is the export fence's artifacts.
    fn find_artifact(root: &Path, name: &str) -> Option<std::path::PathBuf> {
        let mut stack = vec![(root.to_path_buf(), 0usize)];
        while let Some((dir, depth)) = stack.pop() {
            if depth > 8 {
                continue;
            }
            for entry in std::fs::read_dir(dir).ok()?.flatten() {
                let path = entry.path();
                if entry.file_name() == name {
                    return Some(path);
                }
                if path.is_dir() {
                    stack.push((path, depth + 1));
                }
            }
        }
        None
    }

    /// The summary export of a run that completed its export fence.
    fn completed_summary_export(directory: &tempfile::TempDir) -> serde_json::Value {
        let path = find_artifact(directory.path(), "profile_export_aiperf.json")
            .expect("a completed run exports its summary artifact");
        serde_json::from_str(&std::fs::read_to_string(path).expect("read summary export"))
            .expect("summary export json")
    }

    /// A valid protocol-v2 run with a named credentialed proxy crosses the real
    /// execution CLI; the raw summary artifact carries only the redacted form.
    #[test]
    fn execute_v2_named_proxy_credentials_are_redacted_in_raw_artifact() {
        use std::io::{Read as _, Write as _};
        let directory = tempfile::tempdir().expect("create run directory");
        let mut run = named_proxy_protocol_run(9, NAMED_PROXY_RAW);
        run.artifact_dir = directory.path().join("artifacts");
        run.cfg.transport = Some(
            serde_json::from_value(serde_json::json!({"type": "dry_run"}))
                .expect("dry-run transport"),
        );
        let request = serde_json::to_vec(&aiperf_core::protocol::runner_v2::RunRequestV2 {
            protocol_version: aiperf_core::protocol::runner_v2::PROTOCOL_V2,
            run,
        })
        .expect("protocol-v2 request");
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command
            .arg("--execute-v2")
            .env_remove("AIPERF_INJECTED_PROXY_URL")
            .env_remove("AIPERF_INJECTED_SECRET_SLOTS")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = command.spawn().expect("spawn --execute-v2");
        let mut stdin = child.stdin.take().expect("--execute-v2 stdin");
        stdin
            .write_all(&request)
            .expect("write protocol-v2 request");
        stdin.write_all(b"\n").expect("frame protocol-v2 request");
        stdin.flush().expect("flush protocol-v2 request");
        // Execute treats control-stdin EOF as caller cancellation. Keep the
        // handle open until the child has exited, but bound a broken child.
        // Drain both output pipes while waiting so a verbose child cannot block.
        let mut stdout_pipe = child.stdout.take().expect("--execute-v2 stdout");
        let stdout = std::thread::spawn(move || {
            let mut bytes = Vec::new();
            stdout_pipe.read_to_end(&mut bytes).unwrap();
            bytes
        });
        let mut stderr_pipe = child.stderr.take().expect("--execute-v2 stderr");
        let stderr = std::thread::spawn(move || {
            let mut bytes = Vec::new();
            stderr_pipe.read_to_end(&mut bytes).unwrap();
            bytes
        });
        use wait_timeout::ChildExt as _;
        let exited = child
            .wait_timeout(Duration::from_secs(30))
            .expect("bounded wait for --execute-v2");
        let timed_out = exited.is_none();
        let status = if timed_out {
            child.kill().expect("kill timed-out --execute-v2 child");
            child.wait().expect("reap timed-out --execute-v2 child")
        } else {
            exited.expect("exit status is present")
        };
        drop(stdin);
        let output = Output {
            status,
            stdout: stdout.join().expect("drain --execute-v2 stdout"),
            stderr: stderr.join().expect("drain --execute-v2 stderr"),
        };
        if timed_out {
            panic!(
                "--execute-v2 timed out: stdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
        }
        assert!(
            output.status.success(),
            "stdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        let path = find_artifact(directory.path(), "profile_export_aiperf.json")
            .expect("named proxy summary artifact");
        let raw = std::fs::read_to_string(path).expect("read raw summary artifact");
        assert!(!raw.contains("named-controller-proxy-secret"), "{raw}");
        let export: serde_json::Value = serde_json::from_str(&raw).expect("summary JSON");
        assert_eq!(
            export["input_config"]["endpoint_profiles"]["named"]["proxy"],
            NAMED_PROXY_REDACTED
        );
    }

    /// Every credential-bearing field supported by an additional endpoint
    /// profile is redacted from the real execution boundary's raw summary.
    #[test]
    fn execute_v2_named_profile_credentials_are_redacted_in_raw_artifact() {
        use std::io::{Read as _, Write as _};
        const API_KEY: &str = "PLANTED-NAMED-API-KEY-SECRET";
        const HEADER: &str = "PLANTED-NAMED-HEADER-SECRET";
        const URL: &str = "PLANTED-NAMED-URL-SECRET";
        const QUERY: &str = "PLANTED-NAMED-QUERY-SECRET";
        const EXTRA: &str = "PLANTED-NAMED-EXTRA-SECRET";
        const TEMPLATE: &str = "PLANTED-NAMED-TEMPLATE-SECRET";
        let directory = tempfile::tempdir().expect("create run directory");
        let mut run = named_proxy_protocol_run(9, NAMED_PROXY_REDACTED);
        run.artifact_dir = directory.path().join("artifacts");
        run.cfg.transport = Some(
            serde_json::from_value(serde_json::json!({"type": "dry_run"}))
                .expect("dry-run transport"),
        );
        run.cfg.endpoint_profiles["named"] = serde_json::json!({
            "type": "chat",
            "urls": ["http://127.0.0.1:9/v1"],
            "streaming": true,
            "api_key": API_KEY,
            "extra": {"client_secret": EXTRA, "keep": 1},
            "template": format!("{{\"api_key\":\"{TEMPLATE}\",\"safe\":1}}")
        });
        run.cfg.endpoint_profiles.insert(
            "urls".to_owned(),
            serde_json::json!({
                "type": "chat",
                "urls": [format!("http://named-user:{URL}@127.0.0.1:9/v1?token={QUERY}&keep=1")],
                "streaming": true
            }),
        );
        run.cfg.endpoint_profiles.insert(
            "headers".to_owned(),
            serde_json::json!({
                "type": "chat",
                "urls": ["http://127.0.0.1:9/v1"],
                "streaming": true,
                "headers": {
                    "X-Custom-Token": format!("Bearer {HEADER}"),
                    "X-Custom-Tracking": "trace-safe"
                }
            }),
        );
        let request = serde_json::to_vec(&aiperf_core::protocol::runner_v2::RunRequestV2 {
            protocol_version: aiperf_core::protocol::runner_v2::PROTOCOL_V2,
            run,
        })
        .expect("protocol-v2 request");
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command
            .arg("--execute-v2")
            .env_remove("AIPERF_INJECTED_API_KEY")
            .env_remove("AIPERF_INJECTED_HEADERS")
            .env_remove("AIPERF_INJECTED_ENDPOINT_URLS")
            .env_remove("AIPERF_INJECTED_PROXY_URL")
            .env_remove("AIPERF_INJECTED_SECRET_SLOTS")
            .env_remove("OPENAI_API_KEY")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = command.spawn().expect("spawn --execute-v2");
        let mut stdin = child.stdin.take().expect("--execute-v2 stdin");
        stdin
            .write_all(&request)
            .expect("write protocol-v2 request");
        stdin.write_all(b"\n").expect("frame protocol-v2 request");
        stdin.flush().expect("flush protocol-v2 request");
        // Drain both output pipes while waiting so a verbose child cannot block.
        let mut stdout_pipe = child.stdout.take().expect("--execute-v2 stdout");
        let stdout = std::thread::spawn(move || {
            let mut bytes = Vec::new();
            stdout_pipe.read_to_end(&mut bytes).unwrap();
            bytes
        });
        let mut stderr_pipe = child.stderr.take().expect("--execute-v2 stderr");
        let stderr = std::thread::spawn(move || {
            let mut bytes = Vec::new();
            stderr_pipe.read_to_end(&mut bytes).unwrap();
            bytes
        });
        use wait_timeout::ChildExt as _;
        let exited = child
            .wait_timeout(Duration::from_secs(30))
            .expect("bounded wait for --execute-v2");
        let timed_out = exited.is_none();
        let status = if timed_out {
            child.kill().expect("kill timed-out --execute-v2 child");
            child.wait().expect("reap timed-out --execute-v2 child")
        } else {
            exited.expect("exit status is present")
        };
        drop(stdin);
        let output = Output {
            status,
            stdout: stdout.join().expect("drain --execute-v2 stdout"),
            stderr: stderr.join().expect("drain --execute-v2 stderr"),
        };
        if timed_out {
            panic!(
                "--execute-v2 timed out: stdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
        }
        assert!(
            output.status.success(),
            "stdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        let path = find_artifact(directory.path(), "profile_export_aiperf.json")
            .expect("named-profile summary artifact");
        let raw = std::fs::read_to_string(path).expect("read raw summary artifact");
        for secret in [API_KEY, HEADER, URL, QUERY, EXTRA, TEMPLATE] {
            assert!(
                !raw.contains(secret),
                "{secret} leaked into raw profile_export_aiperf.json"
            );
        }
        let export: serde_json::Value = serde_json::from_str(&raw).expect("summary JSON");
        let named = &export["input_config"]["endpoint_profiles"]["named"];
        assert_eq!(named["api_key"], "<redacted>");
        let headers = &export["input_config"]["endpoint_profiles"]["headers"];
        assert_eq!(headers["headers"]["X-Custom-Token"], "<redacted>");
        assert_eq!(headers["headers"]["X-Custom-Tracking"], "trace-safe");
        assert_eq!(
            export["input_config"]["endpoint_profiles"]["urls"]["urls"][0],
            "http://<redacted>@127.0.0.1:9/v1?token=<redacted>&keep=1"
        );
        assert_eq!(named["extra"]["client_secret"], "<redacted>");
        assert_eq!(named["extra"]["keep"], 1);
    }

    /// Template secrets use exact per-path Secret slots without appearing in
    /// the public projection. Opaque templates fail closed; null is benign.
    #[test]
    fn named_template_secret_is_slotted_without_public_leak() {
        const SECRET: &str = "PLANTED-NAMED-TEMPLATE-SECRET";
        let template = format!("{{\"api_key\":\"{SECRET}\",\"prompt\":\"hello\"}}");
        let mut run = named_proxy_protocol_run(9, NAMED_PROXY_REDACTED);
        run.cfg.endpoint_profiles["named"]["template"] =
            serde_json::Value::String(template.clone());
        let (projection, mut private) = project_named_proxy_run(&run);
        let materialization = named_proxy_materialization(&run);
        let public = public_projection(&materialization);
        let raw = serde_json::to_string(&public).expect("public projection JSON");
        assert!(!raw.contains(SECRET), "template secret leaked: {raw}");
        let proxy_slot = projection
            .secret_slots()
            .iter()
            .find(|slot| slot.path() == "/cfg/endpoint_profiles/named/proxy")
            .expect("named proxy Secret slot");
        private
            .insert(proxy_slot, NAMED_PROXY_RAW.to_owned())
            .expect("install named proxy Secret");
        let restored = projection
            .restore(&private)
            .expect("restore template Secret");
        assert_eq!(
            restored.cfg.endpoint_profiles["named"]["template"],
            template
        );

        let opaque_template =
            "{\"api_key\":\"opaque-secret\",\"texts\": {{ texts|tojson }}}".to_owned();
        let mut opaque = named_proxy_protocol_run(9, NAMED_PROXY_REDACTED);
        opaque.cfg.endpoint_profiles["named"]["template"] =
            serde_json::Value::String(opaque_template.clone());
        let (opaque_projection, mut opaque_private) = project_named_proxy_run(&opaque);
        let opaque_public =
            aiperf_core::protocol::controller::encode_controller_projection(&opaque_projection)
                .expect("encode opaque template projection");
        assert!(!opaque_public.contains("opaque-secret"));
        opaque_private
            .insert(proxy_slot, NAMED_PROXY_RAW.to_owned())
            .expect("install opaque named proxy Secret");
        let opaque_restored = opaque_projection
            .restore(&opaque_private)
            .expect("restore opaque template Secret");
        assert_eq!(
            opaque_restored.cfg.endpoint_profiles["named"]["template"],
            opaque_template
        );

        let mut duplicate = named_proxy_protocol_run(9, NAMED_PROXY_REDACTED);
        duplicate.cfg.endpoint_profiles["named"]["template"] = serde_json::Value::String(
            "{\"api_key\":\"duplicate-secret\",\"api_key\":null}".to_owned(),
        );
        assert!(
            aiperf_core::protocol::controller::join::projection::SecretFreeRun::extract_platform(
                &duplicate
            )
            .is_err()
        );

        let mut named = named_proxy_protocol_run(9, NAMED_PROXY_REDACTED);
        named.cfg.endpoint_profiles["named"]["template"] =
            serde_json::Value::String("nv-embedqa".to_owned());
        let (named_projection, _) = project_named_proxy_run(&named);
        assert!(
            named_projection
                .secret_slots()
                .iter()
                .all(|slot| slot.path() != "/cfg/endpoint_profiles/named/template")
        );

        let mut benign = named_proxy_protocol_run(9, NAMED_PROXY_REDACTED);
        benign.cfg.endpoint_profiles["named"]["template"] =
            serde_json::Value::String("{\"api_key\":null,\"prompt\":\"hello\"}".to_owned());
        let (projection, _) = project_named_proxy_run(&benign);
        assert!(
            projection
                .secret_slots()
                .iter()
                .all(|slot| slot.path() != "/cfg/endpoint_profiles/named/template")
        );
    }

    /// The public projection declares the exact named slot and private slot
    /// restoration returns the original proxy URL without changing its shape.
    #[test]
    fn named_proxy_projection_restores_exact_slot() {
        let run = named_proxy_protocol_run(9, NAMED_PROXY_REDACTED);
        let (projection, mut private) = project_named_proxy_run(&run);
        let slot = projection
            .secret_slots()
            .iter()
            .find(|slot| slot.path() == "/cfg/endpoint_profiles/named/proxy")
            .expect("named proxy slot requirement");
        assert_eq!(slot.public_url(), Some(NAMED_PROXY_REDACTED));
        private
            .insert(slot, NAMED_PROXY_RAW.to_owned())
            .expect("install exact named proxy Secret");
        let restored = projection
            .restore(&private)
            .expect("restore exact named proxy slot");
        assert_eq!(
            restored.cfg.endpoint_profiles["named"]["proxy"],
            NAMED_PROXY_RAW
        );
    }

    /// The real controller entrypoint refuses the named projection slot when
    /// its Secret is absent, then restores it and exports only redacted bytes.
    #[test]
    fn controller_named_proxy_secret_is_required_and_restores() {
        let mock = MockServer::spawn();
        let run = named_proxy_protocol_run(mock.port, NAMED_PROXY_REDACTED);
        let materialization = named_proxy_materialization(&run);
        let projection = public_projection(&materialization);
        assert_eq!(
            projection["projection"]["run"]["cfg"]["endpoint_profiles"]["named"]["proxy"],
            "<aiperf-local-secret-v1>"
        );
        assert!(
            projection["projection"]["slots"]
                .as_array()
                .expect("slot requirements")
                .iter()
                .any(|slot| slot["path"] == "/cfg/endpoint_profiles/named/proxy")
        );

        let missing_directory = tempfile::tempdir().expect("missing-Secret run directory");
        let missing = run_controller(&materialization, &missing_directory, None);
        let stderr = String::from_utf8_lossy(&missing.stderr);
        assert_ne!(missing.status.code(), Some(0), "stdout: {missing:?}");
        assert!(
            stderr.contains("distributed execution credential slots unresolved or mismatched"),
            "named proxy missing-Secret refusal: {stderr}"
        );
        assert!(find_artifact(missing_directory.path(), "profile_export_aiperf.json").is_none());

        let restored_directory = tempfile::tempdir().expect("restored run directory");
        let restored = run_controller(
            &materialization,
            &restored_directory,
            Some(("AIPERF_INJECTED_PROXY_URL", NAMED_PROXY_RAW)),
        );
        assert!(
            restored.status.success(),
            "stdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&restored.stdout),
            String::from_utf8_lossy(&restored.stderr),
        );
        let summary = completed_summary_export(&restored_directory);
        let serialized = summary.to_string();
        assert!(!serialized.contains("named-controller-proxy-secret"));
        assert_eq!(
            summary["input_config"]["endpoint_profiles"]["named"]["proxy"],
            NAMED_PROXY_REDACTED
        );
    }

    /// The placeholder is filled from the Secret-backed env and the run
    /// authenticates: through the materializer and the controller, against a
    /// key-enforcing mock.
    #[test]
    fn controller_restores_the_injected_api_key() {
        let mock = MockServer::spawn();
        let run = materialize_credentialed_job(mock.port, "<redacted>");
        let projection = public_projection(&run);
        assert_eq!(
            projection["projection"]["run"]["cfg"]["endpoint"]["api_key"],
            "<aiperf-local-secret-v1>"
        );
        assert!(
            projection["projection"]["slots"]
                .as_array()
                .expect("slot requirements")
                .iter()
                .any(|slot| slot["path"] == "/cfg/endpoint/api_key"),
            "the public projection declares the independently supplied key slot"
        );
        let directory = tempfile::tempdir().expect("create run directory");
        let output = run_controller(&run, &directory, Some(("AIPERF_INJECTED_API_KEY", KEY)));
        assert_eq!(
            output.status.code(),
            Some(0),
            "stdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let summary = completed_summary_export(&directory);
        assert_eq!(
            summary["request_count"]["avg"].as_f64(),
            Some(4.0),
            "the filled run completes its four requests: {summary}"
        );
        assert!(
            summary["error_request_count"].is_null()
                || summary["error_request_count"]["avg"].as_f64() == Some(0.0),
            "no unauthorized request: {summary}"
        );
    }

    /// The `OPENAI_API_KEY` alias rehydrates an authored-then-redacted key.
    #[test]
    fn controller_accepts_the_openai_alias_for_a_redacted_key() {
        let mock = MockServer::spawn();
        let run = materialize_credentialed_job(mock.port, "<redacted>");
        let directory = tempfile::tempdir().expect("create run directory");
        let output = run_controller(&run, &directory, Some(("OPENAI_API_KEY", KEY)));
        assert_eq!(
            output.status.code(),
            Some(0),
            "stdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let summary = completed_summary_export(&directory);
        assert_eq!(
            summary["request_count"]["avg"].as_f64(),
            Some(4.0),
            "the alias-filled run completes its four requests: {summary}"
        );
    }

    /// A required credential slot with no private value fails closed at the
    /// controller instead of sending `Bearer <redacted>`.
    #[test]
    fn controller_refuses_an_unresolved_placeholder() {
        let mock = MockServer::spawn();
        let run = materialize_credentialed_job(mock.port, "<redacted>");
        let directory = tempfile::tempdir().expect("create run directory");
        let output = run_controller(&run, &directory, None);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_ne!(output.status.code(), Some(0), "stdout: {output:?}");
        assert!(
            stderr.contains("distributed execution credential slots unresolved or mismatched"),
            "the refusal identifies unresolved private credentials: {stderr}"
        );
        assert!(
            find_artifact(directory.path(), "profile_export_aiperf.json").is_none(),
            "no run executed: {output:?}"
        );
    }

    /// The execution-time backstop: `--execute-v2` refuses a run whose
    /// credentials are still redaction placeholders, before any request
    /// flies (a hand-replayed run config never sees the controller's fill).
    #[test]
    fn execute_v2_refuses_a_redacted_credential() {
        assert_execute_v2_refuses_marker(false);
    }

    #[test]
    fn execute_v2_refuses_a_redacted_dataset_credential() {
        assert_execute_v2_refuses_marker(true);
    }

    fn assert_execute_v2_refuses_marker(dataset: bool) {
        let materialization = materialize_credentialed_job(9, "<redacted>");
        let mut run = public_projection(&materialization)["projection"]["run"].clone();
        // Hand-replay an unresolved executable run rather than the public
        // projection: the direct execution boundary must reject it as well.
        let missing = if dataset {
            run["cfg"]["endpoint"]["api_key"] = serde_json::Value::Null;
            run["cfg"]["datasets"] = serde_json::json!([{
                "type": "file", "sampling": "sequential", "options": {},
                "path": "https://bucket.test/data.jsonl?X-Amz-Signature=<redacted>"
            }]);
            "AIPERF_INJECTED_DATASET_URLS"
        } else {
            run["cfg"]["endpoint"]["api_key"] = serde_json::json!("<redacted>");
            "AIPERF_INJECTED_API_KEY"
        };
        let run: aiperf_core::config::model::run::BenchmarkRun =
            serde_json::from_value(run).expect("materialized run decodes");
        let request = serde_json::to_vec(&aiperf_core::protocol::runner_v2::RunRequestV2 {
            protocol_version: aiperf_core::protocol::runner_v2::PROTOCOL_V2,
            run,
        })
        .expect("protocol-v2 request");
        use std::io::Write;
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command
            .arg("--execute-v2")
            .env_remove("PYTHONPATH")
            .env_remove("AIPERF_PYTHON")
            .env_remove("AIPERF_INJECTED_API_KEY")
            .env_remove("AIPERF_INJECTED_HEADERS")
            .env_remove("AIPERF_INJECTED_ENDPOINT_URLS")
            .env_remove("AIPERF_INJECTED_PROXY_URL")
            .env_remove("OPENAI_API_KEY")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = command.spawn().expect("spawn --execute-v2");
        child
            .stdin
            .take()
            .expect("--execute-v2 stdin")
            .write_all(&request)
            .expect("write protocol-v2 request");
        let output = child.wait_with_output().expect("wait for --execute-v2");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert_ne!(output.status.code(), Some(0), "stdout: {stdout}");
        assert!(
            stdout.contains(missing),
            "the refusal names the missing variable: {stdout}"
        );
        assert!(
            stdout.contains(r#""outcome":"failed""#) || stdout.contains(r#""success":false"#),
            "the refusal is a terminal envelope, not a run: {stdout}"
        );
    }

    /// A hand-authored literal key is never overwritten by the injected
    /// value (the private transport fills only unset or redacted slots).
    #[test]
    fn controller_keeps_a_literal_key_over_the_injected_value() {
        let mock = MockServer::spawn();
        let run = materialize_credentialed_job(mock.port, KEY);
        let directory = tempfile::tempdir().expect("create run directory");
        let output = run_controller(
            &run,
            &directory,
            Some(("AIPERF_INJECTED_API_KEY", "sk-other")),
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert_eq!(
            output.status.code(),
            Some(0),
            "the literal key (not the injected one) authenticates: stdout: {stdout}\nstderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let summary = completed_summary_export(&directory);
        assert_eq!(
            summary["request_count"]["avg"].as_f64(),
            Some(4.0),
            "the literal-key run completes its four requests: {summary}"
        );
    }

    /// Performs a raw WebSocket handshake against the controller API, polling
    /// until the listener is ready, and returns the response head and the
    /// connected stream.
    /// One plain HTTP GET against the controller API listener, read to EOF.
    fn controller_http_get(path: &str) -> (String, String) {
        use std::io::{Read, Write};
        let deadline = Instant::now() + Duration::from_secs(15);
        let mut stream = loop {
            match std::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, 9090)) {
                Ok(stream) => break stream,
                Err(error) if Instant::now() >= deadline => {
                    panic!("controller API listener never accepted: {error}")
                }
                Err(_) => std::thread::sleep(Duration::from_millis(25)),
            }
        };
        stream
            .set_read_timeout(Some(Duration::from_secs(15)))
            .unwrap();
        write!(
            stream,
            "GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
        )
        .unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).unwrap();
        let split = raw
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("response has a header/body split");
        (
            String::from_utf8(raw[..split].to_vec()).unwrap(),
            String::from_utf8(raw[split + 4..].to_vec()).unwrap(),
        )
    }

    fn controller_ws_connect(path: &str, extra_headers: &str) -> (String, std::net::TcpStream) {
        use std::io::{Read, Write};
        let deadline = Instant::now() + Duration::from_secs(15);
        let mut stream = loop {
            match std::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, 9090)) {
                Ok(stream) => break stream,
                Err(error) if Instant::now() >= deadline => {
                    panic!("controller API listener never accepted: {error}")
                }
                Err(_) => std::thread::sleep(Duration::from_millis(25)),
            }
        };
        stream
            .set_read_timeout(Some(Duration::from_secs(15)))
            .unwrap();
        write!(
            stream,
            "GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n{extra_headers}\r\n"
        )
        .unwrap();
        let mut head = Vec::new();
        let mut byte = [0u8; 1];
        while !head.ends_with(b"\r\n\r\n") {
            stream.read_exact(&mut byte).unwrap();
            head.push(byte[0]);
        }
        (String::from_utf8(head).unwrap(), stream)
    }

    /// Reads one unmasked server WebSocket frame; `None` on a close frame or
    /// at EOF (the controller exiting closes the connection).
    fn ws_read_text(stream: &mut std::net::TcpStream) -> Option<String> {
        use std::io::Read;
        let mut header = [0u8; 2];
        stream.read_exact(&mut header).ok()?;
        assert_eq!(header[1] & 0x80, 0, "server frames are unmasked");
        let length = match header[1] & 0x7f {
            126 => {
                let mut extended = [0u8; 2];
                stream.read_exact(&mut extended).ok()?;
                u16::from_be_bytes(extended) as usize
            }
            127 => {
                let mut extended = [0u8; 8];
                stream.read_exact(&mut extended).ok()?;
                u64::from_be_bytes(extended) as usize
            }
            length => length as usize,
        };
        let mut payload = vec![0u8; length];
        stream.read_exact(&mut payload).ok()?;
        (header[0] & 0x0f == 0x1).then(|| String::from_utf8(payload).expect("text frame is UTF-8"))
    }

    /// Sends one masked client text frame.
    fn ws_send_text(stream: &mut std::net::TcpStream, text: &str) {
        use std::io::Write;
        let payload = text.as_bytes();
        assert!(payload.len() < 126, "test frames stay in the short form");
        let mask = [0x12u8, 0x34, 0x56, 0x78];
        let mut frame = vec![0x81u8, 0x80 | payload.len() as u8];
        frame.extend_from_slice(&mask);
        frame.extend(
            payload
                .iter()
                .zip(mask.iter().cycle())
                .map(|(byte, mask)| byte ^ mask),
        );
        stream.write_all(&frame).unwrap();
    }

    /// The controller's `/ws` selects the versioned `aiperf.live.view.v1`
    /// projection stream explicitly, refuses a mismatched subprotocol rather
    /// than downgrading, and preserves the unversioned lifecycle stream for
    /// its current consumers.
    /// The controller serves the same versioned snapshot over HTTP that its
    /// WebSocket bootstrap installs, so a results server can serve a cut
    /// without opening a socket.
    #[test]
    fn controller_serves_the_live_view_snapshot_over_http() {
        let mock = MockServer::spawn();
        let run = materialize_credentialed_job(mock.port, "<redacted>");
        let directory = tempfile::tempdir().expect("create run directory");
        let (child, _guard) =
            spawn_controller(&run, &directory, Some(("AIPERF_INJECTED_API_KEY", KEY)));
        // The controller relays protocol events on stdout. Drain both pipes
        // while inspecting HTTP: waiting first can fill stdout and deadlock
        // against the controller joining its event-reader thread.
        let completion =
            std::thread::spawn(move || child.wait_with_output().expect("run controller"));

        let (head, body) = controller_http_get("/live-view");
        assert!(head.starts_with("HTTP/1.1 200"), "{head}");
        let snapshot: serde_json::Value =
            serde_json::from_str(&body).expect("the snapshot body is JSON");
        assert_eq!(snapshot["schema"], "aiperf.live.view/1", "{body}");
        assert_eq!(snapshot["identity"]["subject"], "run", "{body}");
        assert!(
            snapshot["cursor"].is_string(),
            "the cursor crosses as a decimal string: {body}"
        );
        let frames = snapshot["frames"]
            .as_array()
            .expect("frames is an array")
            .iter()
            .map(|frame| frame["frame"].as_str().unwrap_or_default().to_owned())
            .collect::<Vec<_>>();
        assert_eq!(frames.first().map(String::as_str), Some("snapshot_begin"));
        assert_eq!(frames.last().map(String::as_str), Some("snapshot_end"));
        assert!(frames.iter().any(|frame| frame == "snapshot_part"));

        // The lifecycle endpoint is unchanged and independent of the snapshot.
        let (status, _) = controller_http_get("/api/status");
        assert!(status.starts_with("HTTP/1.1 200"), "{status}");
        let (missing, _) = controller_http_get("/live-view/nope");
        assert!(missing.starts_with("HTTP/1.1 404"), "{missing}");

        // Reap the controller before releasing the port lock.
        let output = completion.join().expect("controller output collector");
        assert!(
            output.status.success(),
            "the controller run succeeds: {}\nstderr: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn controller_ws_serves_the_live_view_projection_and_the_unversioned_stream() {
        let mock = MockServer::spawn();
        let run = materialize_credentialed_job(mock.port, "<redacted>");
        let directory = tempfile::tempdir().expect("create run directory");
        let (child, _guard) =
            spawn_controller(&run, &directory, Some(("AIPERF_INJECTED_API_KEY", KEY)));
        // WebSocket closure depends on controller exit, which must not wait
        // for this test to start draining its stdout/stderr pipes.
        let completion =
            std::thread::spawn(move || child.wait_with_output().expect("run controller"));

        // A subprotocol offer without the view token is refused.
        let (head, _stream) = controller_ws_connect("/ws", "Sec-WebSocket-Protocol: nope\r\n");
        assert!(head.starts_with("HTTP/1.1 400"), "{head}");

        // The unversioned lifecycle stream keeps its current consumers.
        let (head, mut unversioned) = controller_ws_connect("/ws", "");
        assert!(head.starts_with("HTTP/1.1 101"), "{head}");
        assert!(
            !head
                .to_ascii_lowercase()
                .contains("sec-websocket-protocol:"),
            "{head}"
        );
        ws_send_text(&mut unversioned, "{\"type\":\"subscribe\"}");
        let ack = ws_read_text(&mut unversioned).expect("subscribed ack");
        assert!(ack.contains("subscribed"), "{ack}");
        let snapshot = ws_read_text(&mut unversioned).expect("lifecycle snapshot");
        assert!(
            snapshot.contains("\"message_type\":\"system_state\""),
            "{snapshot}"
        );

        // The versioned subprotocol bootstraps the projection snapshot and
        // then streams live diffs folded from the execution child's admitted
        // events until the controller exits and closes the connection.
        let (head, mut live) =
            controller_ws_connect("/ws", "Sec-WebSocket-Protocol: aiperf.live.view.v1\r\n");
        assert!(head.starts_with("HTTP/1.1 101"), "{head}");
        assert!(
            head.to_ascii_lowercase()
                .contains("sec-websocket-protocol: aiperf.live.view.v1"),
            "{head}"
        );
        let begin = ws_read_text(&mut live).expect("snapshot_begin");
        assert!(begin.contains("\"frame\":\"snapshot_begin\""), "{begin}");
        let begin_json: serde_json::Value = serde_json::from_str(&begin).unwrap();
        let parts = begin_json["parts_total"].as_u64().expect("parts_total");
        assert!(parts >= 1, "an empty view still ships one part: {begin}");
        for _ in 0..parts {
            let part = ws_read_text(&mut live).expect("snapshot_part");
            assert!(part.contains("\"frame\":\"snapshot_part\""), "{part}");
        }
        let end = ws_read_text(&mut live).expect("snapshot_end");
        assert!(end.contains("\"frame\":\"snapshot_end\""), "{end}");
        let mut saw_diff = false;
        while let Some(frame) = ws_read_text(&mut live) {
            saw_diff |= frame.contains("\"frame\":\"diff\"");
        }
        let output = completion.join().expect("controller output collector");
        assert_eq!(
            output.status.code(),
            Some(0),
            "stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            saw_diff,
            "the run's admitted events streamed as live projection diffs"
        );
    }
}

// Public file validation requires the Unix secure no-follow reader. The
// typed authoring canary controls exercise both spellings on every platform.
#[cfg(unix)]
#[test]
fn public_kube_rejection_redacts_both_mooncake_mapping_spellings() {
    for field in ["mooncake_trace_to_hf_mapping", "mooncakeTraceToHfMapping"] {
        let mut dataset = serde_json::json!({"name": "traces", "type": "file"});
        dataset[field] = serde_json::json!({"sk-CANARY-498": 42});
        // No records/inlineRecords: the closed renderer must not depend on
        // carrier provenance, nor only on credential-value secret scrubbing.
        assert!(dataset.get("records").is_none());
        let job = serde_json::json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1",
            "kind": "AIPerfJob",
            "metadata": {"name": "mapping-redaction"},
            "spec": {
                "image": "aiperf:test",
                "schemaVersion": "2.0",
                "benchmark": {
                    "model": "m",
                    "endpoint": {"url": "http://127.0.0.1:9"},
                    "datasets": [dataset],
                    "phases": {"type": "concurrency", "concurrency": 1, "requests": 1}
                }
            }
        });
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("job.json");
        fs::write(&path, serde_json::to_vec(&job).unwrap()).unwrap();
        let output = output_without_python(&["kube", "validate", &path.to_string_lossy()]);
        assert!(!output.status.success(), "wrong-typed mapping must fail");
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(!text.contains("sk-CANARY-498"), "{text}");
        assert!(text.contains(&format!("{field}.*")), "{text}");
    }
}

fn run_job_validator(job: &serde_json::Value) -> Output {
    spawn_private_role("--kube-validate-job", job, None)
}

/// The admission-time role must accept exactly what `--kube-materialize-job`
/// would accept, with no leftover stdout on success -- and, unlike the
/// materializer, it must never emit the resolved `BenchmarkRun` at all.
#[test]
fn job_validator_accepts_a_valid_job_with_no_stdout() {
    let job = serde_json::json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfJob",
        "metadata": {
            "name": "example",
            "namespace": "bench",
            "uid": "job-uid",
            "generation": 1,
            "creationTimestamp": "2026-09-25T00:00:00Z",
        },
        "spec": {
            "image": "aiperf:test",
            "schemaVersion": "2.0",
            "benchmark": {
                "model": "m-{{ 1 + 1 }}",
                "endpoint": {"url": "http://127.0.0.1:9"},
                "dataset": {"prompts": {"isl": 8, "osl": 4}},
                "phases": {"type": "concurrency", "concurrency": 1, "requests": 1},
            },
        },
    });
    let output = run_job_validator(&job);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
}

/// Admission must enforce the dataset marker transport rule, not just its
/// independently tested submitter-side twin.
#[test]
fn job_validator_requires_secret_backed_dataset_marker_transport() {
    let mut job = serde_json::json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfJob",
        "metadata": {
            "name": "dataset-credential", "namespace": "bench", "uid": "job-uid",
            "generation": 1, "creationTimestamp": "2026-09-25T00:00:00Z"
        },
        "spec": {
            "image": "aiperf:test", "schemaVersion": "2.0",
            "benchmark": {
                "model": "m", "tokenizer": {"name": "builtin"},
                "endpoint": {"url": "http://127.0.0.1:9"},
                "dataset": {
                    "type": "file", "sampling": "sequential",
                    "path": "https://bucket.test/data.jsonl?X-Amz-Signature=<redacted>"
                },
                "phases": {"type": "concurrency", "concurrency": 1, "requests": 1}
            }
        }
    });
    let refused = run_job_validator(&job);
    assert_eq!(refused.status.code(), Some(2), "{refused:?}");
    let refusal: serde_json::Value = serde_json::from_slice(&refused.stdout).unwrap();
    assert_eq!(refusal["schemaVersion"], "aiperf.kube-config-rejection.v1");
    // A literal env value is not Secret delivery.
    job["spec"]["podTemplate"] = serde_json::json!({"env": [{
        "name": "AIPERF_INJECTED_DATASET_URLS", "value": "literal-canary"
    }]});
    let literal = run_job_validator(&job);
    assert_eq!(literal.status.code(), Some(2), "{literal:?}");
    assert!(!String::from_utf8_lossy(&literal.stdout).contains("literal-canary"));
    job["spec"]["podTemplate"] = serde_json::json!({"env": [{
        "name": "AIPERF_INJECTED_DATASET_URLS",
        "valueFrom": {"secretKeyRef": {"name": "dataset-urls", "key": "urls"}}
    }]});
    let admitted = run_job_validator(&job);
    assert_eq!(admitted.status.code(), Some(0), "{admitted:?}");
    assert!(admitted.stdout.is_empty(), "{admitted:?}");
}

/// A job the materializer would reject must fail fast here too, with the
/// closed rejection contract on stdout.
#[test]
fn job_validator_rejects_a_job_missing_its_benchmark() {
    let job = serde_json::json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfJob",
        "metadata": {
            "name": "example",
            "namespace": "bench",
            "uid": "job-uid",
            "generation": 1,
            "creationTimestamp": "2026-09-25T00:00:00Z",
        },
        "spec": {"image": "aiperf:test"},
    });
    let output = run_job_validator(&job);
    assert_eq!(output.status.code(), Some(2), "{output:?}");

    let rejection: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("rejection JSON");
    assert_eq!(
        rejection["schemaVersion"],
        "aiperf.kube-config-rejection.v1"
    );
    assert_eq!(rejection["truncated"], false);
    let diagnostics = rejection["diagnostics"].as_array().expect("diagnostics");
    assert_eq!(diagnostics.len(), 1);
    assert_eq!(diagnostics[0]["path"], "spec.benchmark");
    assert_eq!(diagnostics[0]["code"], "missing_field");
}

/// However a job fails validation, an authored secret-looking value must
/// never reach stdout or stderr: only fixed, static diagnostic text may.
/// The rejection here is the environment-isolation refusal: the key is an
/// environment template with no default, which the role's isolated
/// environment refuses during Config-v2 rendering (the fixed
/// `environment reference requires a default` diagnostic) -- BEFORE any
/// credential transport or projection step runs. The literal canary rides
/// along in an unrelated field to prove the rejection path never echoes
/// authored values.
#[test]
fn job_validator_never_leaks_an_authored_secret_on_rejection() {
    let secret = "S3cr3t-Pa55w0rd-should-never-leak";
    let job = serde_json::json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfJob",
        "metadata": {
            "name": "example",
            "namespace": "bench",
            "uid": "job-uid",
            "generation": 1,
            "creationTimestamp": "2026-09-25T00:00:00Z",
        },
        "spec": {
            "image": "aiperf:test",
            "schemaVersion": "2.0",
            "podTemplate": {"env": []},
            "benchmark": {
                "model": secret,
                "endpoint": {"url": "http://localhost:8000", "apiKey": "${AIPERF_TEST_NEVER_SET_SECRET}"},
                "dataset": {"prompts": {"isl": 8, "osl": 4}},
                "phases": {"type": "concurrency", "concurrency": 1, "requests": 1},
            },
        },
    });
    let output = run_job_validator(&job);

    assert_eq!(output.status.code(), Some(2), "{output:?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!stdout.contains(secret), "stdout leaked a secret: {stdout}");
    assert!(!stderr.contains(secret), "stderr leaked a secret: {stderr}");
    // The authored variable NAME is authored content too: it must never
    // appear, unconditionally -- a closed-report shape marker present
    // alongside the name is still a leak.
    assert!(
        !stdout.contains("AIPERF_TEST_NEVER_SET_SECRET"),
        "stdout leaked the authored variable name: {stdout}"
    );
    assert!(
        !stderr.contains("AIPERF_TEST_NEVER_SET_SECRET"),
        "stderr leaked the authored variable name: {stderr}"
    );
    // The intended rejection category, exactly: the closed isolation
    // refusal, and no other diagnostic shape.
    let rejection: serde_json::Value =
        serde_json::from_str(&stdout).expect("closed rejection report");
    assert_eq!(
        rejection["schemaVersion"],
        "aiperf.kube-config-rejection.v1"
    );
    assert_eq!(rejection["truncated"], false);
    let diagnostics = rejection["diagnostics"].as_array().expect("diagnostics");
    assert_eq!(diagnostics.len(), 1, "{stdout}");
    assert_eq!(diagnostics[0]["path"], "benchmark");
    assert_eq!(diagnostics[0]["code"], "invalid_value");
    assert_eq!(
        diagnostics[0]["message"],
        "environment reference requires a default"
    );
}

/// The validator runs the materializer's controller-projection credential
/// classification, not merely Config-v2 resolution: a RESOLVED literal
/// credential passes the unresolved-credential transport check yet is still
/// refused when the projection cannot carry it. What this pins is that the
/// validator reaches the projection step at all, so `--kube-validate-job`
/// and `--kube-materialize-job` agree on this job.
///
/// The fixture does not rely on a placeholder-substring collision. The
/// authored credential value appears as
/// a public header NAME (a map key — a repeated VALUE under a benign key is
/// slot-extracted, but a key cannot be), so the refusal is the genuine
/// public-leak case through the projection's repeated-secret scan. The
/// parity property under test --
/// validator rejects exactly what the materializer rejects, past rendering
/// -- is independent of the trigger, and the remaining scan-side collision
/// (an authored value that is a substring of the generated marker) is out
/// of this fixture's scope.
#[test]
fn job_validator_reaches_the_projection_credential_refusal() {
    let job = serde_json::json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfJob",
        "metadata": {
            "name": "example",
            "namespace": "bench",
            "uid": "job-uid",
            "generation": 1,
            "creationTimestamp": "2026-09-25T00:00:00Z",
        },
        "spec": {
            "image": "aiperf:test",
            "schemaVersion": "2.0",
            "podTemplate": {"env": []},
            "benchmark": {
                "model": "m",
                "endpoint": {
                    "url": "http://localhost:8000",
                    "apiKey": "sk-live-credential-9f8e7d6c",
                    "headers": {"sk-live-credential-9f8e7d6c": "x"},
                },
                "dataset": {"prompts": {"isl": 8, "osl": 4}},
                "phases": {"type": "concurrency", "concurrency": 1, "requests": 1},
            },
        },
    });
    let output = run_job_validator(&job);

    assert_eq!(output.status.code(), Some(2), "{output:?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let rejection: serde_json::Value =
        serde_json::from_str(&stdout).expect("closed rejection report");
    assert_eq!(
        rejection["schemaVersion"],
        "aiperf.kube-config-rejection.v1"
    );
    let diagnostics = rejection["diagnostics"].as_array().expect("diagnostics");
    // Not the environment-isolation refusal: the request rendered fully and
    // failed LATER, in the projection's credential classification.
    assert!(
        diagnostics
            .iter()
            .all(|diagnostic| diagnostic["message"] != "environment reference requires a default"),
        "the refusal must come from the projection step, not rendering: {stdout}"
    );
    // The wire-side placeholder and the authored value stay out of the
    // report either way.
    assert!(
        !stdout.contains("<aiperf-local-secret-v1>"),
        "stdout leaked the credential placeholder: {stdout}"
    );
}

/// The acceptance half of projection parity: a resolved literal credential
/// is carried to the controller via the projection's private slots (never
/// serialized into the public projection), so the validator must ACCEPT it
/// exactly like the materializer does -- and emit nothing on success.
#[test]
fn job_validator_accepts_a_literal_credential_via_private_slot_carriage() {
    let api_key = "sk-literal-credential-canary-0123456789abcdef";
    let job = serde_json::json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfJob",
        "metadata": {
            "name": "example",
            "namespace": "bench",
            "uid": "job-uid",
            "generation": 1,
            "creationTimestamp": "2026-09-25T00:00:00Z",
        },
        "spec": {
            "image": "aiperf:test",
            "schemaVersion": "2.0",
            "podTemplate": {"env": []},
            "benchmark": {
                "model": "m",
                "endpoint": {"url": "http://localhost:8000", "apiKey": api_key},
                "dataset": {"prompts": {"isl": 8, "osl": 4}},
                "phases": {"type": "concurrency", "concurrency": 1, "requests": 1},
            },
        },
    });
    let output = run_job_validator(&job);

    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr.contains(api_key),
        "stderr leaked the literal credential: {stderr}"
    );
}

/// An authored key in an open map must never reach the rejection report:
/// `benchmark.mlflow.tags` decodes as `BTreeMap<String, String>` under a
/// fresh path tracker (profile.rs `ConfigMlflow`), so a non-string tag value
/// tracks the authored tag KEY as the leaf path segment. The canary matches
/// no secret pattern, so only the open-map redaction
/// (`benchmark.mlflow.tags.*`) keeps it out of the AdmissionReview-bound
/// payload -- the raw negative control for the webhook's value-free denial
/// contract.
#[test]
fn job_validator_never_leaks_an_mlflow_tag_key_on_rejection() {
    let canary = "tenantcanary-integration";
    let job = serde_json::json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfJob",
        "metadata": {
            "name": "example",
            "namespace": "bench",
            "uid": "job-uid",
            "generation": 1,
            "creationTimestamp": "2026-09-25T00:00:00Z",
        },
        "spec": {
            "image": "aiperf:test",
            "schemaVersion": "2.0",
            "benchmark": {
                "model": "m",
                "endpoint": {"url": "http://localhost:8000"},
                "dataset": {"prompts": {"isl": 8, "osl": 4}},
                "phases": {"type": "concurrency", "concurrency": 1, "requests": 1},
                "mlflow": {
                    "trackingUri": "http://localhost:5000",
                    "tags": {canary: 42},
                },
            },
        },
    });
    let output = run_job_validator(&job);

    assert_eq!(output.status.code(), Some(2), "{output:?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stdout.contains(canary),
        "stdout leaked a tag key: {stdout}"
    );
    assert!(
        !stderr.contains(canary),
        "stderr leaked a tag key: {stderr}"
    );
    let rejection: serde_json::Value =
        serde_json::from_str(&stdout).expect("closed rejection report");
    assert_eq!(
        rejection["schemaVersion"],
        "aiperf.kube-config-rejection.v1"
    );
    let diagnostics = rejection["diagnostics"].as_array().expect("diagnostics");
    assert!(
        diagnostics
            .iter()
            .any(|diagnostic| diagnostic["path"] == "benchmark.mlflow.tags.*"),
        "the redacted tag path must be reported: {stdout}"
    );
}

/// Validation must never run the endpoint probe, unlike materialization:
/// pointed at a host that cannot resolve (which the probe would retry 3x
/// with a 5s sleep between trials if it ran), the role must still return
/// quickly.
#[test]
fn job_validator_never_performs_the_endpoint_probe() {
    let job = serde_json::json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfJob",
        "metadata": {
            "name": "example",
            "namespace": "bench",
            "uid": "job-uid",
            "generation": 1,
            "creationTimestamp": "2026-09-25T00:00:00Z",
        },
        "spec": {
            "image": "aiperf:test",
            "schemaVersion": "2.0",
            "benchmark": {
                "model": "m",
                "endpoint": {"url": "http://this-host-does-not-resolve.invalid:9999"},
                "dataset": {"prompts": {"isl": 8, "osl": 4}},
                "phases": {"type": "concurrency", "concurrency": 1, "requests": 1},
            },
        },
    });
    let started = std::time::Instant::now();
    let output = run_job_validator(&job);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert!(
        started.elapsed() < std::time::Duration::from_secs(5),
        "validator took {:?}, suggests it ran the endpoint probe",
        started.elapsed()
    );
}

fn run_sweep_validator(sweep: &serde_json::Value) -> Output {
    run_sweep_validator_with_data_cap(sweep, None)
}

fn run_sweep_validator_with_data_cap(sweep: &serde_json::Value, data_cap: Option<&str>) -> Output {
    spawn_private_role("--kube-validate-sweep", sweep, data_cap)
}

fn run_sweep_validator_with_env(sweep: &serde_json::Value, env: &[(&str, &str)]) -> Output {
    spawn_private_role_with_env("--kube-validate-sweep", sweep, None, env)
}

#[test]
fn static_multirun_manifest_canonicalizes_accepted_aliases() {
    let directory = tempfile::tempdir().unwrap();
    let config = directory.path().join("sweep.yaml");
    fs::write(&config, "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint: {url: http://localhost:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\nsweep:\n  type: grid\n  parameters:\n    concurrency: [1, 2]\nmulti_run: {num_runs: '3', vary_seed_per_trial: 'true'}\n").unwrap();
    let output = output_without_python(&[
        "kube",
        "sweep",
        "--manifest-dry-run",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "--namespace",
        "bench-ns",
    ]);
    assert!(output.status.success(), "{output:?}");
    let manifest: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(manifest["spec"]["multiRun"]["numRuns"], 3);
    assert_eq!(manifest["spec"]["multiRun"]["varySeedPerTrial"], true);
    assert!(manifest["spec"]["multiRun"].get("num_runs").is_none());
    let stderr = String::from_utf8_lossy(&output.stderr);
    for disclosure in [
        "WARNING: static Kubernetes sweep trials are submitted concurrently",
        "cooldownSeconds",
        "confidenceLevel",
        "iterationOrder",
        "per-cell cross-trial confidence aggregate",
    ] {
        assert!(stderr.contains(disclosure), "{stderr}");
    }
}

#[test]
fn static_multirun_null_convergence_matches_absent_at_name_cap() {
    let mut sweep = admitted_grid_sweep(Some("aiperf:test"));
    sweep["metadata"]["name"] = serde_json::json!("a".repeat(30));
    for body in [
        serde_json::json!({"numRuns": 1}),
        serde_json::json!({"numRuns": 1, "convergence": null}),
    ] {
        sweep["spec"]["multiRun"] = body;
        let output = run_sweep_validator(&sweep);
        assert!(output.status.success(), "{output:?}");
    }
    sweep["spec"]["multiRun"] =
        serde_json::json!({"numRuns": 3, "convergence": {"metric": "output_token_throughput"}});
    let over_cap = run_sweep_validator(&sweep);
    assert!(!over_cap.status.success(), "{over_cap:?}");
    sweep["metadata"]["name"] = serde_json::json!("a".repeat(27));
    let configured = run_sweep_validator(&sweep);
    assert!(configured.status.success(), "{configured:?}");
}

#[test]
fn static_multirun_admission_checks_the_trial_suffix() {
    let mut sweep = admitted_grid_sweep(Some("aiperf:test"));
    sweep["metadata"]["name"] = serde_json::json!("a".repeat(30));
    let single = run_sweep_validator(&sweep);
    assert!(single.status.success(), "{single:?}");
    sweep["spec"]["multiRun"] = serde_json::json!({"numRuns": 3});
    let repeated = run_sweep_validator(&sweep);
    assert!(
        !repeated.status.success(),
        "multiRun was silently dropped: {repeated:?}"
    );
    let report: serde_json::Value = serde_json::from_slice(&repeated.stdout).unwrap();
    assert_eq!(report["diagnostics"][0]["path"], "sweep");
    assert_eq!(report["diagnostics"][0]["code"], "invalid_value");
    sweep["metadata"]["name"] = serde_json::json!("tuning");
    let accepted = run_sweep_validator(&sweep);
    assert!(accepted.status.success(), "{accepted:?}");
    sweep["spec"]["multiRun"] = serde_json::json!({"numRuns": 1, "num_runs": 3});
    let duplicate = run_sweep_validator(&sweep);
    assert!(!duplicate.status.success(), "{duplicate:?}");
    // The duplicate-alias body is a typed `KubeRoutingRefusal`, so the sweep
    // validator keeps its located `multiRun` diagnostic (the same one the
    // job path emits) instead of collapsing it into the generic `sweep` one.
    let report: serde_json::Value = serde_json::from_slice(&duplicate.stdout).unwrap();
    assert_eq!(report["diagnostics"][0]["path"], "multiRun");
    assert_eq!(report["diagnostics"][0]["code"], "conflict");
}

fn admitted_grid_sweep(image: Option<&str>) -> serde_json::Value {
    let mut spec = serde_json::json!({
        "schemaVersion": "2.0",
        "benchmark": {
            "model": "m",
            "endpoint": {"url": "http://127.0.0.1:9"},
            "dataset": {"prompts": {"isl": 8, "osl": 4}},
            "phases": {"type": "concurrency", "concurrency": 1, "requests": 1},
        },
        "sweep": {
            "type": "grid",
            "parameters": {"phases.profiling.concurrency": [1, 2]},
        },
    });
    if let Some(image) = image {
        spec["image"] = serde_json::Value::String(image.to_owned());
    }
    serde_json::json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": "AIPerfSweep",
        "metadata": {
            "name": "tuning",
            "namespace": "bench",
            "uid": "sweep-uid",
            "generation": 1,
            "creationTimestamp": "2026-09-25T00:00:00Z",
        },
        "spec": spec,
    })
}

/// The admission-time role accepts the bound sweep and emits only its
/// secret-free materialization identity, never an executable run.
#[test]
fn sweep_validator_accepts_a_valid_grid_sweep() {
    let output = run_sweep_validator(&admitted_grid_sweep(Some("aiperf:test")));
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert_sweep_materialization_identity(&output.stdout);
}

fn assert_sweep_materialization_identity(bytes: &[u8]) {
    let identity: serde_json::Value = serde_json::from_slice(bytes).expect("sweep identity JSON");
    assert_eq!(
        identity["schemaVersion"],
        "aiperf.kube-sweep-materialization.v1"
    );
    assert_eq!(identity["sweepName"], "tuning");
    assert_eq!(identity["sweepNamespace"], "bench");
    assert_eq!(identity["sweepUid"], "sweep-uid");
    assert_eq!(identity["sweepGeneration"], 1);
    assert!(
        identity["sourceDigest"]
            .as_str()
            .is_some_and(|value| !value.is_empty())
    );
    for field in ["run", "runConfig", "cfg", "executionSlots"] {
        assert!(
            identity.get(field).is_none(),
            "identity must not contain {field}"
        );
    }
}

/// Kubernetes sweep admission shares the native SLA validation. Tier-driven
/// planner selection accepts the precision and warmup that child materialization
/// consumes, along with the knobs multi-tier leaves planner-inert.
#[test]
fn sweep_validator_accepts_adaptive_sla_knobs() {
    let sweep_with = |knob: Option<(&str, serde_json::Value)>| {
        let mut sweep = admitted_grid_sweep(Some("aiperf:test"));
        let mut adaptive = serde_json::json!({
            "type": "adaptive_search",
            "planner": "bayesian",
            "max_iterations": 12,
            "nInitialPoints": 1,
            "searchSpace": [
                {"path": "concurrency", "lo": 1, "hi": 128, "kind": "int"},
            ],
            "objectives": [
                {"metric": "output_token_throughput", "direction": "maximize"},
            ],
            "slaTiers": [
                {"label": "preferred", "orderingRank": 0, "filters": [
                    {"metric_tag": "time_to_first_token", "stat": "p95", "op": "le", "threshold": 100.0},
                ]},
                {"label": "acceptable", "orderingRank": 1, "filters": [
                    {"metric_tag": "time_to_first_token", "stat": "p95", "op": "le", "threshold": 200.0},
                ]},
            ],
        });
        if let Some((key, value)) = knob {
            adaptive[key] = value;
        }
        sweep["spec"]["sweep"] = adaptive;
        sweep
    };

    for knob in [
        None,
        Some(("slaPrecision", serde_json::json!("tight"))),
        Some(("slaWarmupSeconds", serde_json::json!(1.5))),
        Some(("slaReplicates", serde_json::json!(2))),
        Some(("monotonicStabilityTrials", serde_json::json!(3))),
    ] {
        let label = format!("{knob:?}");
        let output = run_sweep_validator(&sweep_with(knob));
        assert_eq!(output.status.code(), Some(0), "{label}: {output:?}");
        assert_sweep_materialization_identity(&output.stdout);
    }
}

/// Admission runs in the operator pod, not the tenant controller
/// pod. Even a value-free success/failure bit must not reveal whether a
/// tenant-named operator variable exists. Defaults remain usable.
#[test]
fn sweep_validator_never_reads_operator_environment() {
    const VAR: &str = "AIPERF_TEST_OPERATOR_TOKEN_CANARY";
    const CANARY: &str = "operator-canary-value";
    let env = [(VAR, CANARY)];
    let mut sweep = admitted_grid_sweep(Some("aiperf:test"));
    sweep["spec"]["benchmark"]["model"] =
        serde_json::Value::String(format!("m-${{{VAR}:fallback}}"));
    let defaulted = run_sweep_validator_with_env(&sweep, &env);
    assert!(
        !defaulted
            .stdout
            .windows(CANARY.len())
            .any(|bytes| bytes == CANARY.as_bytes())
            && !defaulted
                .stderr
                .windows(CANARY.len())
                .any(|bytes| bytes == CANARY.as_bytes()),
        "operator value leaked from defaulted sweep"
    );
    assert_eq!(defaulted.status.code(), Some(0), "defaulted sweep rejected");
    assert_sweep_materialization_identity(&defaulted.stdout);

    sweep["spec"]["benchmark"]["model"] = serde_json::Value::String(format!("m-${{{VAR}}}"));
    let required = run_sweep_validator_with_env(&sweep, &env);
    assert!(
        !required
            .stdout
            .windows(CANARY.len())
            .any(|bytes| bytes == CANARY.as_bytes())
            && !required
                .stderr
                .windows(CANARY.len())
                .any(|bytes| bytes == CANARY.as_bytes()),
        "operator value leaked from required sweep"
    );
    assert_eq!(
        required.status.code(),
        Some(2),
        "required sweep was accepted"
    );
    let report: serde_json::Value = serde_json::from_slice(&required.stdout).expect("report");
    assert_eq!(report["schemaVersion"], "aiperf.kube-config-rejection.v1");
    assert_eq!(report["diagnostics"].as_array().map(Vec::len), Some(1));
    assert_eq!(report["diagnostics"][0]["path"], "benchmark");
    assert_eq!(report["diagnostics"][0]["code"], "invalid_value");
    assert_eq!(
        report["diagnostics"][0]["message"],
        "environment reference requires a default"
    );
    assert_eq!(
        String::from_utf8_lossy(&required.stderr).trim(),
        "native AIPerfSweep validation rejected"
    );
}

/// A sweep the controller would reject at startup must fail fast here too,
/// with the closed rejection contract on stdout.
#[test]
fn sweep_validator_rejects_a_sweep_missing_its_image() {
    let output = run_sweep_validator(&admitted_grid_sweep(None));
    assert_eq!(output.status.code(), Some(2), "{output:?}");

    let rejection: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("rejection JSON");
    assert_eq!(
        rejection["schemaVersion"],
        "aiperf.kube-config-rejection.v1"
    );
    assert_eq!(rejection["truncated"], false);
    let diagnostics = rejection["diagnostics"].as_array().expect("diagnostics");
    assert_eq!(diagnostics.len(), 1);
    assert_eq!(diagnostics[0]["code"], "invalid_value");
    assert!(diagnostics[0]["path"].as_str().unwrap().len() <= 256);
}

/// However a sweep fails validation, an authored secret-looking value must
/// never reach stdout or stderr: only fixed, static diagnostic text may.
#[test]
fn sweep_validator_never_leaks_an_authored_secret_on_rejection() {
    let secret = "S3cr3t-Pa55w0rd-should-never-leak";
    let mut sweep = admitted_grid_sweep(None);
    sweep["spec"]["benchmark"]["endpoint"]["apiKey"] = serde_json::Value::String(secret.to_owned());
    sweep["spec"]["benchmark"]["model"] = serde_json::Value::String(secret.to_owned());

    let output = run_sweep_validator(&sweep);

    assert_eq!(output.status.code(), Some(2), "{output:?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!stdout.contains(secret), "stdout leaked a secret: {stdout}");
    assert!(!stderr.contains(secret), "stderr leaked a secret: {stderr}");
}

/// The bound generation identity must survive a malformed request too: the
/// role must never guess or omit `path`/`code` and must stay within the
/// closed diagnostic shape.
#[test]
fn sweep_validator_rejects_a_request_with_the_wrong_kind() {
    let mut sweep = admitted_grid_sweep(Some("aiperf:test"));
    sweep["kind"] = serde_json::Value::String("AIPerfJob".to_owned());

    let output = run_sweep_validator(&sweep);

    assert_eq!(output.status.code(), Some(2), "{output:?}");
    let rejection: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("rejection JSON");
    assert_eq!(rejection["diagnostics"][0]["code"], "unsupported");
}

/// The admission-time validator shares the materializer's bounded template
/// environment. Its doubling bomb must produce the same closed rejection,
/// with RLIMIT_DATA retained for allocations the fuel model does not meter.
#[cfg(target_os = "linux")]
#[test]
fn sweep_validator_template_fuel_stops_a_set_doubling_bomb() {
    let bomb = "{% set s = 'x' * 100000000 %}{% set s = s ~ s %}{% set s = s ~ s %}\
                {% set s = s ~ s %}{% set s = s ~ s %}m-{{ s | length }}";
    let scaled = bomb.replace("100000000", "1000");
    // Matches the job materializer's own bomb test: the role's baseline
    // (mimalloc's arena reservation included) needs about 1.1 GiB of data
    // segment; 2 GiB admits an ordinary sweep.
    let cap = Some("2147483648");
    let mut ordinary = admitted_grid_sweep(Some("aiperf:test"));
    ordinary["spec"]["benchmark"]["model"] = serde_json::Value::String(scaled);
    let ordinary_output = run_sweep_validator_with_data_cap(&ordinary, cap);
    assert_eq!(
        ordinary_output.status.code(),
        Some(0),
        "the same template shape must validate at ordinary size: {ordinary_output:?}"
    );

    let mut sweep = admitted_grid_sweep(Some("aiperf:test"));
    sweep["spec"]["benchmark"]["model"] = serde_json::Value::String(bomb.to_owned());
    let started = std::time::Instant::now();
    let output = run_sweep_validator_with_data_cap(&sweep, cap);
    assert_eq!(output.status.code(), Some(2), "{output:?}");
    let report: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("closed rejection report");
    assert_eq!(report["schemaVersion"], "aiperf.kube-config-rejection.v1");
    assert_eq!(report["truncated"], false);
    assert_eq!(report["diagnostics"].as_array().map(Vec::len), Some(1));
    assert_eq!(report["diagnostics"][0]["path"], "sweep");
    assert_eq!(report["diagnostics"][0]["code"], "invalid_value");
    assert_eq!(
        report["diagnostics"][0]["message"],
        "admitted AIPerfSweep failed native Config-v2 or sweep-plan validation"
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(stderr.trim(), "native AIPerfSweep validation rejected");
    assert!(
        !stdout.contains("100000000")
            && !stdout.contains("{% set")
            && !stderr.contains("100000000")
            && !stderr.contains("{% set"),
        "the rejection must not echo the authored bomb: {output:?}"
    );
    assert!(started.elapsed() < std::time::Duration::from_secs(60));
}

/// An explicit `sweep: null` is a routing error: the profile surface
/// refuses `sweep:` on key PRESENCE (Python AIPerf `_check_no_sweep_keys`).
#[test]
fn profile_manifest_dry_run_refuses_an_explicit_null_sweep_without_python() {
    let directory = tempfile::tempdir().expect("create null-sweep fixture");
    let config = directory.path().join("null-sweep.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
sweep:
"#,
    )
    .expect("write null-sweep fixture");
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).expect("refusal is UTF-8");
    assert!(
        stderr.contains("aiperf kube sweep"),
        "the refusal must route to the sweep surface: {stderr}"
    );
}

/// G2-1 (oracle `_check_no_sweep_keys`): a plain config
/// whose multi_run/multiRun requests more than one trial routes to
/// `aiperf kube sweep` (executed: exit 1); native accepted it.
#[test]
fn profile_manifest_dry_run_refuses_a_multi_run_config_without_python() {
    let directory = tempfile::tempdir().expect("create multi-run fixture");
    let config = directory.path().join("multi-run.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
multiRun: {numRuns: 2}
"#,
    )
    .expect("write multi-run fixture");
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).expect("refusal is UTF-8");
    assert!(
        stderr.contains("multi-run workload") && stderr.contains("aiperf kube sweep"),
        "the refusal must name the multi-run routing: {stderr}"
    );
}

/// G2-1, CR arm: the same refusal applies to an AIPerfJob CR envelope
/// carrying spec.multiRun with numRuns > 1 (oracle behavior).
#[test]
fn profile_manifest_dry_run_refuses_a_cr_carrying_multi_run_without_python() {
    let directory = tempfile::tempdir().expect("create multi-run CR fixture");
    let config = directory.path().join("multi-run-cr.yaml");
    fs::write(
        &config,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata: {name: multi-run-job}
spec:
  image: aiperf:test
  schemaVersion: "2.0"
  benchmark:
    model: authored-model
    endpoint: {url: http://authored.example.test:8000}
    dataset: {prompts: {isl: 8, osl: 4}}
    phases: {type: concurrency, requests: 1, concurrency: 1}
  multiRun: {numRuns: 3}
"#,
    )
    .expect("write multi-run CR fixture");
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--config",
        &config.to_string_lossy(),
        "-n",
        "bench-ns",
    ]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).expect("refusal is UTF-8");
    assert!(
        stderr.contains("multi-run workload") && stderr.contains("aiperf kube sweep"),
        "the CR refusal must name the multi-run routing: {stderr}"
    );
}

/// G2-1, convergence arm: a convergence block alone (numRuns unset) also
/// requires the controller (oracle `requires_multiple_trials`) — snake_case
/// spelling included.
#[test]
fn profile_manifest_dry_run_refuses_a_converging_multi_run_without_python() {
    let directory = tempfile::tempdir().expect("create converging fixture");
    let config = directory.path().join("converging.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
multi_run: {convergence: {metric: request_throughput}}
"#,
    )
    .expect("write converging fixture");
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).expect("refusal is UTF-8");
    assert!(
        stderr.contains("multi-run workload") && stderr.contains("aiperf kube sweep"),
        "the convergence refusal must name the multi-run routing: {stderr}"
    );
}

/// G2-1 control: explicit single-run multi-run defaults remain valid for an
/// AIPerfJob (oracle docstring) — `numRuns: 1` with no
/// convergence must NOT be refused.
#[test]
fn profile_manifest_dry_run_allows_explicit_single_run_multi_run_without_python() {
    let directory = tempfile::tempdir().expect("create single-run fixture");
    let config = directory.path().join("single-run.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
multiRun: {numRuns: 1}
"#,
    )
    .expect("write single-run fixture");
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// G2-3 (executed oracle: all four shape×mode combos exit 0): an authored CR
/// without spec.image and no --image previews fine on the operator path —
/// spec.image is omitted so the CRD `default:` applies (crd-aiperfjob.yaml
/// :120-123). Native errored "kube profile requires an image".
#[test]
fn profile_manifest_dry_run_omits_spec_image_for_a_cr_without_one_without_python() {
    let directory = tempfile::tempdir().expect("create imageless CR fixture");
    let config = directory.path().join("imageless-job.yaml");
    fs::write(
        &config,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata: {name: imageless-job}
spec:
  schemaVersion: "2.0"
  benchmark:
    model: authored-model
    endpoint: {url: http://authored.example.test:8000}
    dataset: {prompts: {isl: 8, osl: 4}}
    phases: {type: concurrency, requests: 1, concurrency: 1}
"#,
    )
    .expect("write imageless CR fixture");
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--config",
        &config.to_string_lossy(),
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("operator preview JSON");
    assert!(
        document.pointer("/spec/image").is_none(),
        "spec.image must be omitted so the CRD default applies:\n{document}"
    );
}

/// G2-3, direct arm: the same imageless CR under --no-operator pins
/// nvcr.io/nvidia/aiperf:<version> on a release build; a development build
/// has no published image and asks for one.
#[test]
fn profile_direct_manifest_dry_run_pins_the_default_image_for_a_cr_without_one_without_python() {
    let directory = tempfile::tempdir().expect("create imageless CR fixture");
    let config = directory.path().join("imageless-job.yaml");
    fs::write(
        &config,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata: {name: imageless-job}
spec:
  schemaVersion: "2.0"
  benchmark:
    model: authored-model
    endpoint: {url: http://authored.example.test:8000}
    dataset: {prompts: {isl: 8, osl: 4}}
    phases: {type: concurrency, requests: 1, concurrency: 1}
"#,
    )
    .expect("write imageless CR fixture");
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--no-operator",
        "--config",
        &config.to_string_lossy(),
        "-n",
        "bench-ns",
    ]);
    crate::kube_profile_fallback::assert_default_image_outcome(&output);
}

/// Oracle asymmetry: the 40-char cap binds only the CLI --name flag
/// (KubeOptions validator); an authored CR name on
/// the operator path is bounded by the apiserver's 63-char DNS rule instead.
/// Native applied the 40-cap to authored names too.
#[test]
fn profile_manifest_dry_run_accepts_a_longer_authored_cr_name_without_python() {
    let long_name = "authored-job-0123456789abcdef0123456789abcdef"; // 45 chars
    assert_eq!(long_name.len(), 45);
    let directory = tempfile::tempdir().expect("create long-name CR fixture");
    let config = directory.path().join("long-name-job.yaml");
    fs::write(
        &config,
        format!(
            r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata: {{name: {long_name}}}
spec:
  image: aiperf:test
  schemaVersion: "2.0"
  benchmark:
    model: authored-model
    endpoint: {{url: http://authored.example.test:8000}}
    dataset: {{prompts: {{isl: 8, osl: 4}}}}
    phases: {{type: concurrency, requests: 1, concurrency: 1}}
"#
        ),
    )
    .expect("write long-name CR fixture");
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--config",
        &config.to_string_lossy(),
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("operator preview JSON");
    assert_eq!(
        document.pointer("/metadata/name").and_then(|v| v.as_str()),
        Some(long_name)
    );
}

/// The oracle's direct jobset path caps the benchmark name
/// at 35 (`validate_dns_label(v, "job_id", max_length=35)`),
/// regardless of source — a 38-char --name must fail on the direct path even
/// though it passes the CLI 40-cap.
#[test]
fn profile_direct_manifest_dry_run_rejects_a_name_over_thirty_five_without_python() {
    let long_name = "direct-job-0123456789abcdef0123456789a"; // 38 chars
    assert_eq!(long_name.len(), 38);
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--no-operator",
        "--name",
        long_name,
        "--model",
        "nvidia/Llama-4",
        "--url",
        "http://llm.example.test:8000",
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8(output.stderr).expect("refusal is UTF-8");
    assert!(
        stderr.contains("35"),
        "the direct-mode refusal must name the 35-char cap: {stderr}"
    );
}

/// The direct-mode 35-cap's error
/// class follows the name's provenance — an authored CR metadata.name is
/// file-derived, so it fails as a runtime validation error (exit 1,
/// "file-derived failures exit 1 even when a flag pointed at
/// them"; oracle r15/r16 exit 1), never as a usage error.
#[test]
fn profile_direct_manifest_dry_run_refuses_a_long_authored_cr_name_with_exit_1_without_python() {
    let long_name = "authored-cr-name-that-is-well-over-forty-chars";
    assert_eq!(
        long_name.len(),
        46,
        "fixture guard: the name must exceed 35"
    );
    let directory = tempfile::tempdir().expect("create long-name fixture");
    let config = directory.path().join("cr-job.yaml");
    fs::write(
        &config,
        format!(
            r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata: {{name: {long_name}}}
spec:
  image: aiperf:test
  schemaVersion: "2.0"
  benchmark:
    model: authored-model
    endpoint: {{url: http://authored.example.test:8000}}
    dataset: {{prompts: {{isl: 8, osl: 4}}}}
    phases: {{type: concurrency, requests: 1, concurrency: 1}}
"#,
        ),
    )
    .expect("write long-name fixture");
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--no-operator",
        "--config",
        &config.to_string_lossy(),
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(1),
        "a file-derived name violation exits 1, not the usage code: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8(output.stderr).expect("refusal is UTF-8");
    assert!(
        stderr.contains("35"),
        "the direct-mode refusal must name the 35-char cap: {stderr}"
    );
}

/// The same provenance rule holds through `kube generate --no-operator`.
#[test]
fn generate_no_operator_refuses_a_long_authored_cr_name_with_exit_1_without_python() {
    let long_name = "authored-cr-name-that-is-well-over-forty-chars";
    assert_eq!(
        long_name.len(),
        46,
        "fixture guard: the name must exceed 35"
    );
    let directory = tempfile::tempdir().expect("create long-name fixture");
    let config = directory.path().join("cr-job.yaml");
    fs::write(
        &config,
        format!(
            r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata: {{name: {long_name}}}
spec:
  image: aiperf:test
  schemaVersion: "2.0"
  benchmark:
    model: authored-model
    endpoint: {{url: http://authored.example.test:8000}}
    dataset: {{prompts: {{isl: 8, osl: 4}}}}
    phases: {{type: concurrency, requests: 1, concurrency: 1}}
"#,
        ),
    )
    .expect("write long-name fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--no-operator",
        "--config",
        &config.to_string_lossy(),
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(1),
        "a file-derived name violation exits 1, not the usage code: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8(output.stderr).expect("refusal is UTF-8");
    assert!(
        stderr.contains("35"),
        "the direct-mode refusal must name the 35-char cap: {stderr}"
    );
}

/// The shared KubeOptions validator caps the sweep --name at
/// 40; native validated 63.
#[test]
fn sweep_manifest_dry_run_rejects_a_name_over_forty_characters_without_python() {
    let long_name = "sweep-job-0123456789abcdef0123456789abcdef012"; // 45 chars
    assert_eq!(long_name.len(), 45);
    let directory = tempfile::tempdir().expect("create sweep fixture");
    let config = directory.path().join("sweep.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
sweep: {type: grid, parameters: {phases.profiling.concurrency: [1]}}
"#,
    )
    .expect("write sweep fixture");
    let output = output_without_python(&[
        "kube",
        "sweep",
        "--manifest-dry-run",
        "--config",
        &config.to_string_lossy(),
        "--name",
        long_name,
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8(output.stderr).expect("refusal is UTF-8");
    assert!(
        stderr.contains("40"),
        "the sweep refusal must name the 40-char cap: {stderr}"
    );
}

/// The sweep preview must stamp
/// the resolved namespace and emit the canonical endpoint.urls — the sweep
/// CRD prunes a singular endpoint.url exactly like the job CRD does.
#[test]
fn sweep_manifest_dry_run_emits_endpoint_urls_and_stamps_namespace_without_python() {
    let directory = tempfile::tempdir().expect("create sweep fixture");
    let config = directory.path().join("sweep.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
sweep: {type: grid, parameters: {phases.profiling.concurrency: [1]}}
"#,
    )
    .expect("write sweep fixture");
    let output = output_without_python(&[
        "kube",
        "sweep",
        "--manifest-dry-run",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("sweep preview JSON");
    assert_eq!(
        document
            .pointer("/metadata/namespace")
            .and_then(|v| v.as_str()),
        Some("bench-ns"),
        "the resolved namespace must be stamped on the sweep CR (M1):\n{document}"
    );
    assert_eq!(
        document
            .pointer("/spec/benchmark/endpoint/urls/0")
            .and_then(|v| v.as_str()),
        Some("http://llm.example.test:8000"),
        "the sweep preview must emit canonical endpoint.urls (M1):\n{document}"
    );
    assert!(
        document.pointer("/spec/benchmark/endpoint/url").is_none(),
        "the prunable singular key must not survive (M1):\n{document}"
    );
}

/// The oracle exits 1 via the sweep-routing refusal: a
/// `numRuns: 0` body fails the oracle's MultiRunConfig validation
/// (ge=1, le=10) and routes to the
/// controller refusal. Native accepted it and emitted the CR.
#[test]
fn profile_manifest_dry_run_refuses_a_zero_trial_multi_run_without_python() {
    let directory = tempfile::tempdir().expect("create zero-trial fixture");
    let config = directory.path().join("zero-trial.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
multiRun: {numRuns: 0}
"#,
    )
    .expect("write zero-trial fixture");
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).expect("refusal is UTF-8");
    assert!(
        stderr.contains("multi-run workload") && stderr.contains("aiperf kube sweep"),
        "the refusal must name the multi-run routing: {stderr}"
    );
}

/// The oracle exits 1: MultiRunConfig is extra="forbid" —
/// an unknown key like `numruns` fails validation and
/// routes to the refusal. Native accepted it; the CRD would then prune the
/// typo server-side, silently dropping the multi-trial intent.
#[test]
fn profile_manifest_dry_run_refuses_an_unknown_multi_run_key_without_python() {
    let directory = tempfile::tempdir().expect("create unknown-key fixture");
    let config = directory.path().join("unknown-key.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
multiRun: {numruns: 5}
"#,
    )
    .expect("write unknown-key fixture");
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).expect("refusal is UTF-8");
    assert!(
        stderr.contains("multi-run workload") && stderr.contains("aiperf kube sweep"),
        "the refusal must name the multi-run routing: {stderr}"
    );
}

/// The oracle exits 1: a field value outside the model's domain
/// (cooldownSeconds le=86400 ge=0) fails validation and
/// routes to the refusal. Native checked only numRuns and convergence.
#[test]
fn profile_manifest_dry_run_refuses_an_out_of_domain_cooldown_without_python() {
    let directory = tempfile::tempdir().expect("create cooldown fixture");
    let config = directory.path().join("cooldown.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
multiRun: {cooldownSeconds: -1}
"#,
    )
    .expect("write cooldown fixture");
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).expect("refusal is UTF-8");
    assert!(
        stderr.contains("multi-run workload") && stderr.contains("aiperf kube sweep"),
        "the refusal must name the multi-run routing: {stderr}"
    );
}

/// Guard pin (executed oracle): both multi_run spellings present exits 1 —
/// the oracle fails downstream with extra_forbidden after the routing check
/// passes the first (null) spelling; the stage may differ natively but the
/// config must never be accepted.
#[test]
fn profile_manifest_dry_run_refuses_duplicate_multi_run_spellings_without_python() {
    let directory = tempfile::tempdir().expect("create duplicate-spelling fixture");
    let config = directory.path().join("duplicate-spelling.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
multi_run: ~
multiRun: {numRuns: 5}
"#,
    )
    .expect("write duplicate-spelling fixture");
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(1),
        "duplicate multi_run spellings must never be accepted (oracle: exit 1):\n{}",
        String::from_utf8_lossy(&output.stdout)
    );
}

/// Guard pin (executed oracle): a falsy non-null multi_run body exits 1 —
/// the oracle's routing check treats it as the empty default, then the
/// downstream model rejects it (`model_type`). Native refuses at the routing
/// stage; the stage may differ but the config must never be accepted.
#[test]
fn profile_manifest_dry_run_refuses_a_falsy_multi_run_body_without_python() {
    let directory = tempfile::tempdir().expect("create falsy-body fixture");
    let config = directory.path().join("falsy-body.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
multi_run: false
"#,
    )
    .expect("write falsy-body fixture");
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(1),
        "a falsy multi_run body must never be accepted (oracle: exit 1):\n{}",
        String::from_utf8_lossy(&output.stdout)
    );
}

/// A full VALID single-run multiRun block — every documented
/// MultiRunConfig field (advertised by the AIPerfJob
/// CRD) — must pass routing like the oracle (exit 0). The allowlist fix
/// under-covered the contract it cited and refused these.
#[test]
fn profile_manifest_dry_run_allows_a_full_single_run_multi_run_block_without_python() {
    let directory = tempfile::tempdir().expect("create full multi-run fixture");
    let config = directory.path().join("full-multi-run.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
multiRun:
  numRuns: 1
  cooldownSeconds: 2
  confidenceLevel: 0.9
  setConsistentSeed: "yes"
  varySeedPerTrial: false
  disableWarmupAfterFirst: true
  convergence: ~
"#,
    )
    .expect("write full multi-run fixture");
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "a full valid single-run multiRun block must pass (oracle: exit 0):\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// Duplicate spellings INSIDE the multi_run body
/// (`{numRuns: 1, num_runs: 5}`) are ambiguous and refuse closed — the oracle
/// rejects them downstream (extra_forbidden, one level down from the
/// envelope case). Native took the first spelling and silently discarded
/// the second value.
#[test]
fn profile_manifest_dry_run_refuses_in_body_duplicate_spellings_without_python() {
    let directory = tempfile::tempdir().expect("create in-body duplicate fixture");
    let config = directory.path().join("in-body-duplicate.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
multiRun: {numRuns: 1, num_runs: 5}
"#,
    )
    .expect("write in-body duplicate fixture");
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).expect("refusal is UTF-8");
    assert!(
        stderr.contains("spelling"),
        "the refusal must name the duplicate spelling: {stderr}"
    );
}

/// Pydantic coerces value forms the native strict reads
/// rejected — `numRuns: "1"` and `cooldownSeconds: "30"` are valid
/// single-run on the oracle (exit 0); `numRuns: 2.0` coerces to 2 and
/// routes to the sweep refusal.
#[test]
fn profile_manifest_dry_run_coerces_multi_run_value_forms_without_python() {
    let directory = tempfile::tempdir().expect("create coercion fixtures");
    let coerced_single = directory.path().join("coerced-single.yaml");
    fs::write(
        &coerced_single,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
multiRun: {numRuns: "1", cooldownSeconds: "30"}
"#,
    )
    .expect("write coerced-single fixture");
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--config",
        &coerced_single.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "coercible single-run forms must pass (oracle: exit 0):\n{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let coerced_multi = directory.path().join("coerced-multi.yaml");
    fs::write(
        &coerced_multi,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
multiRun: {numRuns: 2.0}
"#,
    )
    .expect("write coerced-multi fixture");
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--config",
        &coerced_multi.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).expect("refusal is UTF-8");
    assert!(
        stderr.contains("multi-run workload") && stderr.contains("aiperf kube sweep"),
        "a coerced multi-trial must route like the oracle: {stderr}"
    );
}

/// `confidenceLevel` is gt=0/lt=1 on the oracle — 0.0 must refuse, not pass.
#[test]
fn profile_manifest_dry_run_refuses_a_zero_confidence_level_without_python() {
    let directory = tempfile::tempdir().expect("create zero-confidence fixture");
    let config = directory.path().join("zero-confidence.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
multiRun: {numRuns: 1, confidenceLevel: 0.0}
"#,
    )
    .expect("write zero-confidence fixture");
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).expect("refusal is UTF-8");
    assert!(
        stderr.contains("multi-run workload") && stderr.contains("aiperf kube sweep"),
        "an out-of-domain confidenceLevel must route like the oracle: {stderr}"
    );
}

/// Pydantic's boolean coercion accepts single letters and
/// integral floats ("y"/"n"/"t"/"f", 1.0/0.0 — executed valid on the
/// oracle); the native coercion must accept them too.
#[test]
fn profile_manifest_dry_run_accepts_pydantic_bool_forms_without_python() {
    let directory = tempfile::tempdir().expect("create bool-forms fixture");
    let config = directory.path().join("bool-forms.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
multiRun: {numRuns: 1, setConsistentSeed: "y", varySeedPerTrial: "n", disableWarmupAfterFirst: 1.0}
"#,
    )
    .expect("write bool-forms fixture");
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "pydantic bool forms must pass (oracle: exit 0):\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// An explicit `multiRun: null` refuses on the
/// oracle (Config-v2 validation, exit 1) — the routing check's `or {}`
/// tolerance does not save it downstream. Native allowed it and dropped the
/// key silently.
#[test]
fn profile_manifest_dry_run_refuses_a_null_multi_run_without_python() {
    let directory = tempfile::tempdir().expect("create null multi-run fixture");
    let config = directory.path().join("null-multi-run.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
multiRun: ~
"#,
    )
    .expect("write null multi-run fixture");
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(1),
        "an explicit null multiRun must refuse (oracle: exit 1):\n{}",
        String::from_utf8_lossy(&output.stdout)
    );
}

/// The oracle performs no client-side validation
/// of an authored CR name on the operator path — a 64-char name and a dotted
/// name both preview exit 0 (CR names are DNS-subdomain, checked server-side
/// on real submits); native applies no 63-char client cap.
#[test]
fn profile_manifest_dry_run_accepts_long_and_dotted_authored_names_without_python() {
    let directory = tempfile::tempdir().expect("create name fixtures");
    let long_name = "authored-job-0123456789abcdef0123456789abcdef0123456789abcdef012"; // 64 chars
    assert_eq!(long_name.len(), 64);
    let config = directory.path().join("long-name-cr.yaml");
    fs::write(
        &config,
        format!(
            r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata: {{name: {long_name}}}
spec:
  image: aiperf:test
  schemaVersion: "2.0"
  benchmark:
    model: authored-model
    endpoint: {{url: http://authored.example.test:8000}}
    dataset: {{prompts: {{isl: 8, osl: 4}}}}
    phases: {{type: concurrency, requests: 1, concurrency: 1}}
"#
        ),
    )
    .expect("write long-name CR fixture");
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--config",
        &config.to_string_lossy(),
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "a 64-char authored CR name must preview on the operator path (oracle: exit 0):\n{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let dotted = directory.path().join("dotted-name-cr.yaml");
    fs::write(
        &dotted,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata: {name: my.job}
spec:
  image: aiperf:test
  schemaVersion: "2.0"
  benchmark:
    model: authored-model
    endpoint: {url: http://authored.example.test:8000}
    dataset: {prompts: {isl: 8, osl: 4}}
    phases: {type: concurrency, requests: 1, concurrency: 1}
"#,
    )
    .expect("write dotted-name CR fixture");
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--config",
        &dotted.to_string_lossy(),
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "a dotted authored CR name must preview on the operator path (oracle: exit 0):\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// `kube generate --operator` chooses
/// the CR kind by config — a parameter sweep renders as an AIPerfSweep
/// through the preview renderer (oracle `_choose_kind`; exit 0).
#[test]
fn generate_operator_emits_an_aiperf_sweep_for_a_sweep_config_without_python() {
    let directory = tempfile::tempdir().expect("create generate sweep fixture");
    let config = directory.path().join("gen-sweep.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
sweep: {type: grid, parameters: {phases.profiling.concurrency: [1, 2]}}
"#,
    )
    .expect("write generate sweep fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_yaml::from_slice(&output.stdout).expect("generate output is a YAML CR");
    assert_eq!(
        document.get("kind").and_then(|v| v.as_str()),
        Some("AIPerfSweep"),
        "the oracle emits AIPerfSweep for a sweep config (generate.py:334-340):\n{document}"
    );
    assert_eq!(
        document
            .pointer("/metadata/namespace")
            .and_then(|v| v.as_str()),
        Some("bench-ns")
    );
}

/// A controller-requiring multiRun renders as an
/// AIPerfSweep too (gate-executed: multiRun:{numRuns:3} → AIPerfSweep
/// exit 0).
#[test]
fn generate_operator_emits_an_aiperf_sweep_for_a_multi_run_config_without_python() {
    let directory = tempfile::tempdir().expect("create generate multi-run fixture");
    let config = directory.path().join("gen-multi-run.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
sweep: {type: grid, parameters: {phases.profiling.concurrency: [1]}}
multiRun: {numRuns: 3}
"#,
    )
    .expect("write generate multi-run fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_yaml::from_slice(&output.stdout).expect("generate output is a YAML CR");
    assert_eq!(
        document.get("kind").and_then(|v| v.as_str()),
        Some("AIPerfSweep"),
        "the oracle emits AIPerfSweep for a multi-run config:\n{document}"
    );
}

/// An explicit `sweep: null` is NOT a sweep on the
/// generate surface (no key-presence refusal there — the oracle's generate
/// never runs `_check_no_sweep_keys`): it renders as an AIPerfJob
/// (gate-executed exit 0).
#[test]
fn generate_operator_emits_an_aiperf_job_for_a_null_sweep_without_python() {
    let directory = tempfile::tempdir().expect("create generate null-sweep fixture");
    let config = directory.path().join("gen-null-sweep.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
sweep: ~
"#,
    )
    .expect("write generate null-sweep fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_yaml::from_slice(&output.stdout).expect("generate output is a YAML CR");
    assert_eq!(
        document.get("kind").and_then(|v| v.as_str()),
        Some("AIPerfJob"),
        "an explicit null sweep renders as AIPerfJob on generate (oracle: exit 0):\n{document}"
    );
}

/// Control: a plain single-run config keeps rendering as AIPerfJob.
#[test]
fn generate_operator_emits_an_aiperf_job_for_a_single_run_config_without_python() {
    let directory = tempfile::tempdir().expect("create generate single-run fixture");
    let config = directory.path().join("gen-single-run.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
"#,
    )
    .expect("write generate single-run fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_yaml::from_slice(&output.stdout).expect("generate output is a YAML CR");
    assert_eq!(
        document.get("kind").and_then(|v| v.as_str()),
        Some("AIPerfJob")
    );
}

/// A multiRun-only config (no `sweep:` block) renders an
/// AIPerfSweep with the oracle's synthesized one-cell scenario sweep
/// (`{type: scenarios, runs: [{name: base}]}`),
/// on `kube generate --operator` (executed exit 0). Native's sweep leaf
/// hard-required a top-level `sweep:`.
#[test]
fn generate_operator_synthesizes_a_one_cell_sweep_for_multi_run_only_without_python() {
    let directory = tempfile::tempdir().expect("create multi-run-only fixture");
    let config = directory.path().join("multi-run-only.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
multiRun: {numRuns: 3}
"#,
    )
    .expect("write multi-run-only fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_yaml::from_slice(&output.stdout).expect("generate output is a YAML CR");
    assert_eq!(
        document.get("kind").and_then(|v| v.as_str()),
        Some("AIPerfSweep")
    );
    assert_eq!(
        document
            .pointer("/spec/sweep/type")
            .and_then(|v| v.as_str()),
        Some("scenarios"),
        "the oracle synthesizes a one-cell scenario sweep (sweep_routing.py:21-37):\n{document}"
    );
    assert_eq!(
        document
            .pointer("/spec/sweep/runs/0/name")
            .and_then(|v| v.as_str()),
        Some("base")
    );
}

/// The same synthesis happens on `kube sweep -f` itself.
#[test]
fn sweep_manifest_dry_run_synthesizes_a_one_cell_sweep_for_multi_run_only_without_python() {
    let directory = tempfile::tempdir().expect("create sweep multi-run-only fixture");
    let config = directory.path().join("sweep-multi-run-only.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
multiRun: {numRuns: 2, cooldownSeconds: 2}
"#,
    )
    .expect("write sweep multi-run-only fixture");
    let output = output_without_python(&[
        "kube",
        "sweep",
        "--manifest-dry-run",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("sweep preview JSON");
    assert_eq!(
        document
            .pointer("/spec/sweep/type")
            .and_then(|v| v.as_str()),
        Some("scenarios")
    );
    assert_eq!(
        document
            .pointer("/spec/sweep/runs/0/name")
            .and_then(|v| v.as_str()),
        Some("base")
    );
    assert_eq!(document["spec"]["multiRun"]["numRuns"], 2);
}

/// A convergence-only multiRun (no `sweep:`) also
/// synthesizes, with iterationOrder=independent (oracle behavior).
#[test]
fn sweep_manifest_dry_run_synthesizes_independent_order_for_convergence_only_without_python() {
    let directory = tempfile::tempdir().expect("create convergence-only fixture");
    let config = directory.path().join("convergence-only.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
multiRun: {numRuns: 5, convergence: {metric: ttft, stat: p99, minRuns: 2, threshold: 0.05, mode: ci_width}}
"#,
    )
    .expect("write convergence-only fixture");
    let output = output_without_python(&[
        "kube",
        "sweep",
        "--manifest-dry-run",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("sweep preview JSON");
    assert_eq!(
        document
            .pointer("/spec/sweep/type")
            .and_then(|v| v.as_str()),
        Some("scenarios")
    );
    assert_eq!(
        document
            .pointer("/spec/sweep/iterationOrder")
            .and_then(|v| v.as_str()),
        Some("independent"),
        "convergence requires variation-outer execution (oracle sweep.py:527-533):\n{document}"
    );
}

/// An AIPerfJob CR whose spec carries a controller-requiring
/// multiRun renders as AIPerfSweep on `kube generate --operator`
/// (gate-executed on the oracle, plain and CR shapes alike).
#[test]
fn generate_operator_emits_an_aiperf_sweep_for_a_cr_multi_run_without_python() {
    let directory = tempfile::tempdir().expect("create CR multi-run fixture");
    let config = directory.path().join("cr-multi-run.yaml");
    fs::write(
        &config,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata: {name: cr-multi-run}
spec:
  image: aiperf:test
  schemaVersion: "2.0"
  benchmark:
    model: authored-model
    endpoint: {url: http://authored.example.test:8000}
    dataset: {prompts: {isl: 8, osl: 4}}
    phases: {type: concurrency, requests: 1, concurrency: 1}
  multiRun: {numRuns: 3}
"#,
    )
    .expect("write CR multi-run fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_yaml::from_slice(&output.stdout).expect("generate output is a YAML CR");
    assert_eq!(
        document.get("kind").and_then(|v| v.as_str()),
        Some("AIPerfSweep"),
        "a CR-shaped multi-run config routes to AIPerfSweep like the oracle:\n{document}"
    );
    assert_eq!(
        document.pointer("/spec/image").and_then(|v| v.as_str()),
        Some("aiperf:test"),
        "a CR-carried spec.image is retained as the authored fallback (R3-1):\n{document}"
    );
}

/// A CR whose spec.image is a non-string (e.g. a helm-style
/// mapping) must fail closed naming the field on the sweep path — the
/// oracle's typed spec validation refuses it, where a silent drop would
/// fall through to the default image (fail-open).
#[test]
fn generate_operator_sweep_refuses_a_mapping_spec_image_without_python() {
    let directory = tempfile::tempdir().expect("create mapping-image sweep fixture");
    let config = directory.path().join("cr-mapping-image-sweep.yaml");
    fs::write(
        &config,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata: {name: cr-mapping-image-sweep}
spec:
  image: {repository: aiperf, tag: test}
  schemaVersion: "2.0"
  benchmark:
    model: authored-model
    endpoint: {url: http://authored.example.test:8000}
    dataset: {prompts: {isl: 8, osl: 4}}
    phases: {type: concurrency, requests: 1, concurrency: 1}
  multiRun: {numRuns: 3}
"#,
    )
    .expect("write mapping-image sweep fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "-n",
        "bench-ns",
    ]);
    assert_ne!(
        output.status.code(),
        Some(0),
        "a mapping spec.image must not render an AIPerfSweep: {output:?}"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("spec.image must be a string"),
        "the refusal names the field: {stderr}"
    );
}

/// Job arm: the typed Config-v2 contract validation already
/// refuses a non-string spec.image naming the field on the job document path
/// (no multiRun routes to AIPerfJob) — this pins that existing fail-closed
/// behavior.
#[test]
fn generate_operator_job_refuses_a_mapping_spec_image_without_python() {
    let directory = tempfile::tempdir().expect("create mapping-image job fixture");
    let config = directory.path().join("cr-mapping-image-job.yaml");
    fs::write(
        &config,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata: {name: cr-mapping-image-job}
spec:
  image: {repository: aiperf, tag: test}
  schemaVersion: "2.0"
  benchmark:
    model: authored-model
    endpoint: {url: http://authored.example.test:8000}
    dataset: {prompts: {isl: 8, osl: 4}}
    phases: {type: concurrency, requests: 1, concurrency: 1}
"#,
    )
    .expect("write mapping-image job fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "-n",
        "bench-ns",
    ]);
    assert_ne!(
        output.status.code(),
        Some(0),
        "a mapping spec.image must not render an AIPerfJob: {output:?}"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("`spec.image`"),
        "the typed contract refusal names the field: {stderr}"
    );
}

/// The generate job-arm must validate the CLI
/// --name like the profile path it replaced (oracle refuses a 45-char
/// flag, executed).
#[test]
fn generate_operator_rejects_a_name_over_forty_characters_without_python() {
    let long_name = "generate-job-0123456789abcdef0123456789abcdef"; // 45 chars
    assert_eq!(long_name.len(), 45);
    let directory = tempfile::tempdir().expect("create generate name fixture");
    let config = directory.path().join("gen-name.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
"#,
    )
    .expect("write generate name fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "--name",
        long_name,
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8(output.stderr).expect("refusal is UTF-8");
    assert!(
        stderr.contains("40"),
        "the generate job-arm must enforce the CLI name cap: {stderr}"
    );
}

/// The sweep leaf and the generate sweep-arm omit spec.image when
/// --image is absent — the sweep CRD declares the same helm default as the
/// job CRD (crd-aiperfsweep.yaml:65-69; oracle emits imageless sweep CRs,
/// executed).
#[test]
fn sweep_manifest_dry_run_omits_spec_image_without_the_flag_without_python() {
    let directory = tempfile::tempdir().expect("create imageless sweep fixture");
    let config = directory.path().join("imageless-sweep.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
sweep: {type: grid, parameters: {phases.profiling.concurrency: [1]}}
"#,
    )
    .expect("write imageless sweep fixture");
    let output = output_without_python(&[
        "kube",
        "sweep",
        "--manifest-dry-run",
        "--config",
        &config.to_string_lossy(),
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("sweep preview JSON");
    assert!(
        document.pointer("/spec/image").is_none(),
        "spec.image must be omitted so the sweep CRD default applies:\n{document}"
    );
}

/// The generate job-arm must honor the -m/-u short
/// flags like the profile path (kube_flag_value mapped only -f/-n/-i).
#[test]
fn generate_operator_applies_short_model_and_url_overrides_without_python() {
    let directory = tempfile::tempdir().expect("create generate override fixture");
    let config = directory.path().join("gen-override.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: authored-model
  endpoint: {url: http://authored.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
"#,
    )
    .expect("write generate override fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "-m",
        "override/Model-9",
        "-u",
        "http://override.example.test:9999",
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_yaml::from_slice(&output.stdout).expect("generate output is a YAML CR");
    assert_eq!(
        document
            .pointer("/spec/benchmark/model")
            .and_then(|v| v.as_str()),
        Some("override/Model-9"),
        "the -m override must land on the generate job-arm:\n{document}"
    );
    assert_eq!(
        document
            .pointer("/spec/benchmark/endpoint/urls/0")
            .and_then(|v| v.as_str()),
        Some("http://override.example.test:9999"),
        "the -u override must land on the generate job-arm:\n{document}"
    );
}

/// The oracle's sweep leaf silently DROPS a
/// bare-YAML top-level `image:` (exit 0, no image key anywhere), while a
/// CR-carried spec.image is retained. Native must match both arms.
#[test]
fn sweep_manifest_dry_run_drops_a_bare_yaml_image_but_keeps_a_cr_image_without_python() {
    let directory = tempfile::tempdir().expect("create image fixtures");
    let bare = directory.path().join("bare-image-sweep.yaml");
    fs::write(
        &bare,
        r#"schemaVersion: "2.0"
image: bare.example/ignored:1
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
sweep: {type: grid, parameters: {phases.profiling.concurrency: [1]}}
"#,
    )
    .expect("write bare-image sweep fixture");
    let output = output_without_python(&[
        "kube",
        "sweep",
        "--manifest-dry-run",
        "--config",
        &bare.to_string_lossy(),
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("sweep preview JSON");
    assert!(
        document.pointer("/spec/image").is_none(),
        "a bare-YAML top-level image must be silently dropped like the oracle (R3-1):\n{document}"
    );
}

/// The generate job arm must share profile's strict parser — unknown
/// options fail closed (the oracle exits 1).
#[test]
fn generate_operator_rejects_unknown_flags_without_python() {
    let directory = tempfile::tempdir().expect("create generate fixture");
    let config = directory.path().join("gen.yaml");
    fs::write(
        &config,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {url: http://x:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n",
    )
    .expect("write generate fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
        "--bogus-flag",
        "x",
    ]);
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8(output.stderr).expect("refusal is UTF-8");
    assert!(
        stderr.contains("--bogus-flag"),
        "the refusal must name the unknown option: {stderr}"
    );
}

/// A typo'd --namepace must NOT be silently ignored
/// (which would stamp the kubeconfig-context namespace, a GitOps
/// hazard). Oracle o9: exit 1 with a suggestion.
#[test]
fn generate_operator_rejects_a_typoed_namespace_flag_without_python() {
    let directory = tempfile::tempdir().expect("create generate fixture");
    let config = directory.path().join("gen.yaml");
    fs::write(
        &config,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {url: http://x:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n",
    )
    .expect("write generate fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
        "--namepace",
        "other-ns",
    ]);
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8(output.stderr).expect("refusal is UTF-8");
    assert!(
        stderr.contains("--namepace"),
        "the refusal must name the typo'd option: {stderr}"
    );
}

/// The oracle's cyclopts honors `--flag=value` —
/// generate must carry the inline value, never silently drop it.
#[test]
fn generate_operator_honors_equals_form_without_python() {
    let directory = tempfile::tempdir().expect("create generate fixture");
    let config = directory.path().join("gen.yaml");
    fs::write(
        &config,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {url: http://x:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n",
    )
    .expect("write generate fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "--image=aiperf:eq",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_yaml::from_slice(&output.stdout).expect("generate output is a YAML CR");
    assert_eq!(
        document.pointer("/spec/image").and_then(|v| v.as_str()),
        Some("aiperf:eq"),
        "the =-form value must land (oracle o8):\n{document}"
    );
}

/// A value-less trailing flag fails closed on the
/// oracle (`parameter --name requires an argument`); generate must refuse
/// it, not silently default the name.
#[test]
fn generate_operator_rejects_a_value_less_name_without_python() {
    let directory = tempfile::tempdir().expect("create generate fixture");
    let config = directory.path().join("gen.yaml");
    fs::write(
        &config,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {url: http://x:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n",
    )
    .expect("write generate fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
        "--name",
    ]);
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8(output.stderr).expect("refusal is UTF-8");
    assert!(
        stderr.contains("--name"),
        "the refusal must name the value-less flag: {stderr}"
    );
}

/// Bonus cell: the shared parser honors `--flag=value` on profile too
/// (the oracle's cyclopts parses both forms on every leaf; executed on the
/// oracle profile with --image=aiperf:eq → exit 0, image carried).
#[test]
fn profile_manifest_dry_run_honors_equals_form_without_python() {
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--model",
        "test/model",
        "--url",
        "http://llm.example.test:8000",
        "--image=aiperf:eq",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("operator preview JSON");
    assert_eq!(
        document.pointer("/spec/image").and_then(|v| v.as_str()),
        Some("aiperf:eq"),
        "the =-form must land on profile too:\n{document}"
    );
}

/// Generate must refuse a malformed multiRun body with a
/// field-named validation error (oracle o19/o20 exit 1 from
/// AIPerfConfig/MultiRunConfig validation) — the routing contract made
/// malformed → route-to-sweep, silently emitting the invalid CR.
#[test]
fn generate_operator_refuses_a_typoed_multi_run_key_without_python() {
    let directory = tempfile::tempdir().expect("create typo fixture");
    let config = directory.path().join("typo.yaml");
    fs::write(
        &config,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {url: http://x:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\nmultiRun: {numruns: 5}\n",
    )
    .expect("write typo fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).expect("refusal is UTF-8");
    assert!(
        stderr.contains("numruns"),
        "the refusal must name the unknown key (B2): {stderr}"
    );
}

/// Zero-trial cell on generate.
#[test]
fn generate_operator_refuses_a_zero_trial_multi_run_body_without_python() {
    let directory = tempfile::tempdir().expect("create zero fixture");
    let config = directory.path().join("zero.yaml");
    fs::write(
        &config,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {url: http://x:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\nmultiRun: {numRuns: 0}\n",
    )
    .expect("write zero fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).expect("refusal is UTF-8");
    assert!(
        stderr.contains("numRuns"),
        "the refusal must name the out-of-domain field (B2): {stderr}"
    );
}

/// Negative-cooldown cell on generate.
#[test]
fn generate_operator_refuses_a_negative_cooldown_without_python() {
    let directory = tempfile::tempdir().expect("create cooldown fixture");
    let config = directory.path().join("cooldown.yaml");
    fs::write(
        &config,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {url: http://x:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\nmultiRun: {numRuns: 3, cooldownSeconds: -1}\n",
    )
    .expect("write cooldown fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).expect("refusal is UTF-8");
    assert!(
        stderr.contains("cooldownSeconds"),
        "the refusal must name the out-of-domain field (B2): {stderr}"
    );
}

/// Sweep-leaf cells: the same three malformed bodies refuse on
/// `kube sweep` itself (a real sweep block present — validation is
/// independent of the one-cell sweep synthesis).
#[test]
fn sweep_manifest_dry_run_refuses_malformed_multi_run_bodies_without_python() {
    for (body, field) in [
        ("multiRun: {numruns: 5}", "numruns"),
        ("multiRun: {numRuns: 0}", "numRuns"),
        (
            "multiRun: {numRuns: 3, cooldownSeconds: -1}",
            "cooldownSeconds",
        ),
    ] {
        let directory = tempfile::tempdir().expect("create malformed fixture");
        let config = directory.path().join("malformed.yaml");
        fs::write(
            &config,
            format!(
                "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {{url: http://x:8000}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, requests: 1, concurrency: 1}}\nsweep: {{type: grid, parameters: {{phases.profiling.concurrency: [1]}}}}\n{body}\n"
            ),
        )
        .expect("write malformed fixture");
        let output = output_without_python(&[
            "kube",
            "sweep",
            "--manifest-dry-run",
            "--config",
            &config.to_string_lossy(),
            "--image",
            "aiperf:test",
            "-n",
            "bench-ns",
        ]);
        assert_eq!(output.status.code(), Some(1), "{body} must refuse");
        let stderr = String::from_utf8(output.stderr).expect("refusal is UTF-8");
        assert!(
            stderr.contains(field),
            "the refusal must name {field} (B2): {stderr}"
        );
    }
}

/// H2: an AIPerfJob CR carrying spec.sweep routes to the sweep arm
/// from the raw spec BEFORE the strict job decode (which rejects
/// spec.sweep); the oracle emits AIPerfSweep named after the CR (o2s).
/// The authored CR name is the sweep arm's name fallback.
#[test]
fn generate_operator_routes_a_cr_with_a_sweep_block_to_aiperf_sweep_without_python() {
    let directory = tempfile::tempdir().expect("create CR sweep fixture");
    let config = directory.path().join("cr-sweep.yaml");
    fs::write(
        &config,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata: {name: hand-grid}
spec:
  image: aiperf:test
  schemaVersion: "2.0"
  benchmark:
    model: authored-model
    endpoint: {url: http://authored.example.test:8000}
    dataset: {prompts: {isl: 8, osl: 4}}
    phases: {type: concurrency, requests: 1, concurrency: 1}
  sweep: {type: grid, parameters: {phases.profiling.concurrency: [1, 2]}}
"#,
    )
    .expect("write CR sweep fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_yaml::from_slice(&output.stdout).expect("generate output is a YAML CR");
    assert_eq!(
        document.get("kind").and_then(|v| v.as_str()),
        Some("AIPerfSweep"),
        "a CR carrying spec.sweep routes to AIPerfSweep (oracle o2s):\n{document}"
    );
    assert_eq!(
        document.pointer("/metadata/name").and_then(|v| v.as_str()),
        Some("hand-grid"),
        "the generate sweep arm carries the CR's name (M1, oracle o2s):\n{document}"
    );
}

/// The shared parser must honor inline boolean
/// values the way the oracle's cyclopts does — `--no-operator=false` leaves
/// the mode unset, so the preview renders the operator CR with the
/// "Assuming operator mode" note, never the direct manifests. Treating any
/// `--flag=…` as set inverts explicit intent (a real `--no-operator=false`
/// would deploy directly).
#[test]
fn profile_manifest_dry_run_no_operator_false_renders_the_operator_cr_without_python() {
    let directory = tempfile::tempdir().expect("create boolean fixture");
    let config = directory.path().join("gen.yaml");
    fs::write(
        &config,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {url: http://x:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n",
    )
    .expect("write boolean fixture");
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--no-operator=false",
        "--config",
        &config.to_string_lossy(),
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("Assuming operator mode"),
        "--no-operator=false must leave the mode unset (oracle r9 note): {stderr}"
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("operator preview is a JSON CR");
    assert_eq!(
        document.get("kind").and_then(|v| v.as_str()),
        Some("AIPerfJob"),
        "--no-operator=false renders the operator CR, never direct manifests (RC1):\n{document}"
    );
}

/// `kube generate --operator=false` selects no
/// mode — the oracle refuses ("Specify --operator (AIPerfJob CR) or
/// --no-operator (raw manifests)", executed r10); native must refuse too.
#[test]
fn generate_operator_false_refuses_without_python() {
    let directory = tempfile::tempdir().expect("create boolean fixture");
    let config = directory.path().join("gen.yaml");
    fs::write(
        &config,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {url: http://x:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n",
    )
    .expect("write boolean fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator=false",
        "--config",
        &config.to_string_lossy(),
        "-n",
        "bench-ns",
    ]);
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8(output.stderr).expect("refusal is UTF-8");
    assert!(
        stderr.contains("exactly one of --operator or --no-operator"),
        "the refusal must name the missing mode selection: {stderr}"
    );
}

/// The symmetric arm — `--no-operator=false` on generate also selects
/// no mode and must refuse.
#[test]
fn generate_no_operator_false_refuses_without_python() {
    let directory = tempfile::tempdir().expect("create boolean fixture");
    let config = directory.path().join("gen.yaml");
    fs::write(
        &config,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {url: http://x:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n",
    )
    .expect("write boolean fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--no-operator=false",
        "--config",
        &config.to_string_lossy(),
        "-n",
        "bench-ns",
    ]);
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8(output.stderr).expect("refusal is UTF-8");
    assert!(
        stderr.contains("exactly one of --operator or --no-operator"),
        "the refusal must name the missing mode selection: {stderr}"
    );
}

/// `--operator=false --no-operator` selects
/// direct mode on the oracle (executed r3: exit 0, direct manifests) — the
/// `=false` value must not count as "set" in the both-modes check.
#[test]
fn profile_operator_false_with_no_operator_renders_direct_manifests_without_python() {
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--operator=false",
        "--no-operator",
        "--model",
        "m",
        "--url",
        "http://x:8000",
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let documents = serde_yaml::Deserializer::from_slice(&output.stdout)
        .map(|document| serde_json::Value::deserialize(document).expect("YAML document"))
        .collect::<Vec<_>>();
    assert_eq!(
        documents.len(),
        5,
        "direct documents include one bootstrap Secret containing both role projections"
    );
    assert_eq!(documents[4]["kind"], "JobSet");
}

/// A non-boolean inline value fails closed naming the value (oracle
/// cyclopts: `unable to convert "banana" into bool`).
#[test]
fn generate_rejects_an_invalid_boolean_inline_value_without_python() {
    let directory = tempfile::tempdir().expect("create boolean fixture");
    let config = directory.path().join("gen.yaml");
    fs::write(
        &config,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {url: http://x:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n",
    )
    .expect("write boolean fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator=banana",
        "--config",
        &config.to_string_lossy(),
        "-n",
        "bench-ns",
    ]);
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8(output.stderr).expect("refusal is UTF-8");
    assert!(
        stderr.contains("banana") && stderr.contains("bool"),
        "the refusal must name the rejected value and the boolean contract: {stderr}"
    );
}

/// An authored CR name over the CLI 40-char cap
/// stays valid on the generate sweep arm — the cap binds only the CLI
/// `--name` flag (as on the oracle: no client-side
/// validation of authored CR names; the apiserver is authoritative).
#[test]
fn generate_operator_sweep_arm_keeps_a_long_authored_cr_name_without_python() {
    let long_name = "authored-cr-name-that-is-well-over-forty-chars";
    assert_eq!(
        long_name.len(),
        46,
        "fixture guard: the name must exceed 40"
    );
    let directory = tempfile::tempdir().expect("create long-name fixture");
    let config = directory.path().join("cr-sweep.yaml");
    fs::write(
        &config,
        format!(
            r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata: {{name: {long_name}}}
spec:
  image: aiperf:test
  schemaVersion: "2.0"
  benchmark:
    model: authored-model
    endpoint: {{url: http://authored.example.test:8000}}
    dataset: {{prompts: {{isl: 8, osl: 4}}}}
    phases: {{type: concurrency, requests: 1, concurrency: 1}}
  sweep: {{type: grid, parameters: {{phases.profiling.concurrency: [1, 2]}}}}
"#,
        ),
    )
    .expect("write long-name fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_yaml::from_slice(&output.stdout).expect("generate output is a YAML CR");
    assert_eq!(
        document.get("kind").and_then(|v| v.as_str()),
        Some("AIPerfSweep"),
        "a CR with spec.sweep routes to AIPerfSweep:\n{document}"
    );
    assert_eq!(
        document.pointer("/metadata/name").and_then(|v| v.as_str()),
        Some(long_name),
        "the authored CR name carries through uncapped:\n{document}"
    );
}

/// A dotted authored CR name (`my.mr-job`) is
/// accepted on the generate sweep arm (oracle r2: exit 0, AIPerfSweep
/// carrying the name — CR names are DNS-subdomain, not DNS-label).
#[test]
fn generate_operator_sweep_arm_keeps_a_dotted_authored_cr_name_without_python() {
    let directory = tempfile::tempdir().expect("create dotted-name fixture");
    let config = directory.path().join("cr-sweep.yaml");
    fs::write(
        &config,
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata: {name: my.mr-job}
spec:
  image: aiperf:test
  schemaVersion: "2.0"
  benchmark:
    model: authored-model
    endpoint: {url: http://authored.example.test:8000}
    dataset: {prompts: {isl: 8, osl: 4}}
    phases: {type: concurrency, requests: 1, concurrency: 1}
  sweep: {type: grid, parameters: {phases.profiling.concurrency: [1, 2]}}
"#,
    )
    .expect("write dotted-name fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_yaml::from_slice(&output.stdout).expect("generate output is a YAML CR");
    assert_eq!(
        document.get("kind").and_then(|v| v.as_str()),
        Some("AIPerfSweep"),
        "a CR with spec.sweep routes to AIPerfSweep:\n{document}"
    );
    assert_eq!(
        document.pointer("/metadata/name").and_then(|v| v.as_str()),
        Some("my.mr-job"),
        "the dotted authored CR name carries through:\n{document}"
    );
}

/// The generate sweep arm accepts --model/--url and applies
/// them as Python AIPerf does.
#[test]
fn generate_operator_sweep_arm_applies_model_and_url_overrides_without_python() {
    let directory = tempfile::tempdir().expect("create override fixture");
    let config = directory.path().join("override-sweep.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: authored-model
  endpoint: {url: http://authored.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
sweep: {type: grid, parameters: {phases.profiling.concurrency: [1, 2]}}
"#,
    )
    .expect("write override fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "--model",
        "override/Model-9",
        "--url",
        "http://override.example.test:9999",
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_yaml::from_slice(&output.stdout).expect("generate output is a YAML CR");
    assert_eq!(
        document
            .pointer("/spec/benchmark/model")
            .and_then(|v| v.as_str()),
        Some("override/Model-9"),
        "the sweep arm must apply --model (M2):\n{document}"
    );
    assert_eq!(
        document
            .pointer("/spec/benchmark/endpoint/urls/0")
            .and_then(|v| v.as_str()),
        Some("http://override.example.test:9999"),
        "the sweep arm must apply --url (M2):\n{document}"
    );
}

/// `kube sweep` itself accepts the same overrides.
#[test]
fn sweep_manifest_dry_run_applies_model_and_url_overrides_without_python() {
    let directory = tempfile::tempdir().expect("create leaf override fixture");
    let config = directory.path().join("leaf-override.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: authored-model
  endpoint: {url: http://authored.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
sweep: {type: grid, parameters: {phases.profiling.concurrency: [1, 2]}}
"#,
    )
    .expect("write leaf override fixture");
    let output = output_without_python(&[
        "kube",
        "sweep",
        "--manifest-dry-run",
        "--config",
        &config.to_string_lossy(),
        "--model",
        "override/Model-9",
        "--url",
        "http://override.example.test:9999",
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("sweep preview JSON");
    assert_eq!(
        document
            .pointer("/spec/benchmark/model")
            .and_then(|v| v.as_str()),
        Some("override/Model-9"),
        "the sweep leaf must apply --model (M2):\n{document}"
    );
}

/// `generate --no-operator` refuses only MATERIALLY
/// orchestrated configs — an explicit `sweep: null` is not orchestrated and
/// renders the four direct documents (oracle o21 exit 0).
#[test]
fn generate_no_operator_renders_direct_documents_for_a_null_sweep_without_python() {
    let directory = tempfile::tempdir().expect("create null-sweep fixture");
    let config = directory.path().join("direct-null-sweep.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
sweep: ~
"#,
    )
    .expect("write null-sweep fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--no-operator",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let documents = serde_yaml::Deserializer::from_slice(&output.stdout)
        .map(|document| serde_json::Value::deserialize(document).expect("YAML document"))
        .collect::<Vec<_>>();
    assert_eq!(
        documents.len(),
        5,
        "direct documents include one bootstrap Secret containing both role projections: {documents:?}"
    );
    assert_eq!(
        documents[4].get("kind").and_then(|v| v.as_str()),
        Some("JobSet")
    );
}

/// A materially orchestrated config refuses on
/// the direct arm with the oracle's message.
#[test]
fn generate_no_operator_refuses_a_materially_orchestrated_config_without_python() {
    let directory = tempfile::tempdir().expect("create orchestrated fixture");
    let config = directory.path().join("direct-orchestrated.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
sweep: {type: grid, parameters: {phases.profiling.concurrency: [1, 2]}}
"#,
    )
    .expect("write orchestrated fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--no-operator",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr).expect("refusal is UTF-8");
    assert!(
        stderr.contains("can execute only one benchmark run"),
        "the direct arm must refuse with the oracle's message (generate.py:30-45): {stderr}"
    );
}

// ---------------------------------------------------------------------------
// In-process results-server / dashboard role probes.
//
// The native in-cluster roles bind and serve without contacting Kubernetes at
// startup (live API access is per-request), so the archive-backed and
// static-asset routes are probeable end-to-end with a fixture results root
// and raw HTTP over a loopback socket — no cluster, no mutation, GET/HEAD
// only except the deliberate refusal checks. The pinned shapes are the
// server's contract. The SPA data-plane
// gap this surfaces (root /ws and /api/config|progress|server-metrics 404 in
// the operator topology) is deliberately not pinned here.
// ---------------------------------------------------------------------------

mod results_server_roles {
    use std::collections::BTreeMap;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::path::Path;
    use std::process::{Child, Command, Stdio};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    /// One raw HTTP/1.1 exchange: request line + `Connection: close`, read to
    /// EOF, split head/body. The role speaks hyper http1 and honors the close.
    struct RawResponse {
        status: u16,
        headers: String,
        body: Vec<u8>,
    }

    fn raw_http(port: u16, method: &str, path: &str, extra_headers: &[&str]) -> RawResponse {
        raw_http_body(port, method, path, extra_headers, &[])
    }

    /// `raw_http` with a request body (content-length framing).
    fn raw_http_body(
        port: u16,
        method: &str,
        path: &str,
        extra_headers: &[&str],
        body: &[u8],
    ) -> RawResponse {
        let mut stream = TcpStream::connect(("127.0.0.1", port))
            .unwrap_or_else(|error| panic!("connect 127.0.0.1:{port}: {error}"));
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .expect("set read timeout");
        let mut request = format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n");
        for header in extra_headers {
            request.push_str(header);
            request.push_str("\r\n");
        }
        if !body.is_empty() {
            request.push_str(&format!("content-length: {}\r\n", body.len()));
        }
        request.push_str("Connection: close\r\n\r\n");
        stream.write_all(request.as_bytes()).expect("write request");
        stream.write_all(body).expect("write request body");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("read response");
        let split = raw
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("response has a header/body split");
        let head = String::from_utf8(raw[..split].to_vec()).expect("head is UTF-8");
        let status = head
            .split_whitespace()
            .nth(1)
            .and_then(|code| code.parse::<u16>().ok())
            .expect("status line carries a numeric code");
        let body = &raw[split + 4..];
        let chunked = head
            .lines()
            .filter_map(|line| line.split_once(':'))
            .any(|(name, value)| {
                name.eq_ignore_ascii_case("transfer-encoding")
                    && value
                        .split(',')
                        .any(|coding| coding.trim().eq_ignore_ascii_case("chunked"))
            });
        RawResponse {
            status,
            headers: head,
            body: if chunked && method != "HEAD" {
                decode_chunked(body)
            } else {
                body.to_vec()
            },
        }
    }

    /// Compare payload bytes, not hyper's HTTP/1.1 transfer framing.
    fn decode_chunked(mut body: &[u8]) -> Vec<u8> {
        let mut decoded = Vec::new();
        loop {
            let line_end = body
                .windows(2)
                .position(|window| window == b"\r\n")
                .expect("chunk size line terminator");
            let size = usize::from_str_radix(
                std::str::from_utf8(&body[..line_end])
                    .expect("ASCII chunk size")
                    .split(';')
                    .next()
                    .unwrap()
                    .trim(),
                16,
            )
            .expect("hexadecimal chunk size");
            body = &body[line_end + 2..];
            if size == 0 {
                // Consume optional trailers through the final empty line.
                while !body.starts_with(b"\r\n") {
                    let end = body
                        .windows(2)
                        .position(|window| window == b"\r\n")
                        .expect("trailer line terminator");
                    body = &body[end + 2..];
                }
                assert_eq!(body, b"\r\n", "bytes after terminal chunk trailers");
                return decoded;
            }
            decoded.extend_from_slice(body.get(..size).expect("complete chunk payload"));
            body = &body[size..];
            assert!(body.starts_with(b"\r\n"), "chunk payload terminator");
            body = &body[2..];
        }
    }

    #[test]
    fn chunked_response_decoder_preserves_payload_bytes() {
        assert!(decode_chunked(b"0\r\n\r\n").is_empty());
        assert_eq!(
            decode_chunked(
                b"2;test=yes\r\n\x00\xff\r\nA\r\n0123456789\r\n0\r\nx-test: done\r\n\r\n"
            ),
            b"\x00\xff0123456789"
        );
    }

    fn free_port() -> u16 {
        TcpListener::bind(("127.0.0.1", 0))
            .expect("bind probe listener")
            .local_addr()
            .expect("probe listener address")
            .port()
    }

    struct RoleServer {
        child: Child,
        port: u16,
    }

    impl RoleServer {
        fn spawn(flag: &str, env: &[(&str, &str)]) -> Self {
            Self::spawn_with_args(flag, &[], env)
        }

        fn spawn_with_args(flag: &str, args: &[&str], env: &[(&str, &str)]) -> Self {
            let port = free_port();
            let mut command = Command::new(crate::native_executable::binary(env!(
                "CARGO_BIN_EXE_aiperf"
            )));
            command
                .arg(flag)
                .args(args)
                .env("AIPERF_PRIVATE_ROLE_PORT", port.to_string())
                .env_remove("AIPERF_DASHBOARD_PORT")
                .env_remove("AIPERF_DASHBOARD_PROXY_ENABLED")
                .env_remove("AIPERF_EVAL_OBSERVE_ENABLED")
                .env_remove("AIPERF_EVAL_OBSERVE_SESSION_KEY_FILE")
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            command.envs(env.iter().copied());
            let child = command
                .spawn()
                .unwrap_or_else(|error| panic!("spawn {flag}: {error}"));
            let server = Self { child, port };
            let deadline = Instant::now() + Duration::from_secs(10);
            loop {
                // Readiness binds to the role's health body, not to any
                // listener on the port: a collision with an unrelated service
                // must fail the spawn rather than feed it requests.
                if TcpStream::connect(("127.0.0.1", port)).is_ok() {
                    let health = raw_http(port, "GET", "/healthz", &[]);
                    if health.status == 200 && health.body == br#"{"status":"ok"}"#.as_slice() {
                        return server;
                    }
                }
                assert!(Instant::now() < deadline, "{flag} did not bind :{port}");
                std::thread::sleep(Duration::from_millis(50));
            }
        }

        fn get(&self, path: &str) -> RawResponse {
            raw_http(self.port, "GET", path, &[])
        }
    }

    impl Drop for RoleServer {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }

    /// Exercise HTTP -> supervised native role -> admission, without a cluster.
    /// Omitted CR defaults and semantic error placement must survive the boundary.
    #[test]
    fn validate_route_defaults_crs_and_uses_admission_errors() {
        let directory = tempfile::tempdir().unwrap();
        let server = spawn_results_server(directory.path());
        let valid = serde_json::json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
            "metadata": {"name": "validate"},
            "spec": {"benchmark": {
                "model": "m", "endpoint": {"url": "http://127.0.0.1:1"},
                "dataset": {"prompts": {"isl": 8, "osl": 4}},
                "phases": {"type": "concurrency", "concurrency": 1, "requests": 1}
            }}
        });
        let validate = |manifest: serde_json::Value, strict: bool| {
            let body = serde_json::to_vec(&serde_json::json!({
                "manifest": manifest, "strict": strict,
            }))
            .unwrap();
            let response = raw_http_body(
                server.port,
                "POST",
                "/api/v1/validate",
                &["content-type: application/json"],
                &body,
            );
            assert_eq!(response.status, 200, "{}", response.headers);
            serde_json::from_slice::<serde_json::Value>(&response.body).unwrap()
        };
        for explicit_schema in [false, true] {
            let mut manifest = valid.clone();
            if explicit_schema {
                manifest["spec"]["schemaVersion"] = serde_json::json!("2.0");
            }
            let verdict = validate(manifest, false);
            assert_eq!(verdict["passed"], true, "{verdict}");
            assert_eq!(verdict["errors"], serde_json::json!([]));
        }
        let mut zero_concurrency = valid.clone();
        zero_concurrency["spec"]["benchmark"]["phases"]["concurrency"] = serde_json::json!(0);
        let verdict = validate(zero_concurrency, false);
        assert_eq!(verdict["passed"], false, "{verdict}");
        assert!(
            !verdict["errors"]
                .as_array()
                .expect("errors is an array")
                .is_empty()
        );
        for strict in [false, true] {
            let mut missing_endpoint = valid.clone();
            missing_endpoint["spec"]["benchmark"]["endpoint"] = serde_json::json!({});
            let verdict = validate(missing_endpoint, strict);
            assert_eq!(verdict["passed"], false, "{verdict}");
            let errors = verdict["errors"].as_array().expect("errors is an array");
            assert!(!errors.is_empty(), "{verdict}");
            assert!(
                errors
                    .iter()
                    .any(|error| error.as_str().unwrap().contains("benchmark.endpoint")),
                "{verdict}"
            );
            assert_eq!(verdict["warnings"], serde_json::json!([]));

            let mut typo = valid.clone();
            typo["spec"]["benchmark"]["phases"]["concurrancy"] = serde_json::json!(1);
            let verdict = validate(typo, strict);
            assert_eq!(verdict["passed"], false, "{verdict}");
            let errors = verdict["errors"].as_array().expect("errors is an array");
            assert!(!errors.is_empty(), "{verdict}");
            // Phases decode through an untagged authoring union: serde reports
            // a section-level invalid value, not the nested unknown-field cause.
            // Admission must still refuse it at the safe owning path without
            // echoing the arbitrary authored key.
            assert_eq!(
                verdict["errors"],
                serde_json::json!([
                    "benchmark.phases: invalid: value does not satisfy this field's constraints"
                ]),
                "{verdict}"
            );
            assert!(!verdict.to_string().contains("concurrancy"));
            assert_eq!(verdict["warnings"], serde_json::json!([]));
        }
        // Admission accepts literal credentials, unlike the CLI encoder's
        // transport preflight. A redacted marker without injection fails closed.
        for kind in ["AIPerfJob", "AIPerfSweep"] {
            for (credential, injected, passed) in [
                ("literal-fixture-credential", false, true),
                ("<redacted>", false, false),
                ("<redacted>", true, true),
            ] {
                let mut manifest = valid.clone();
                manifest["kind"] = serde_json::json!(kind);
                manifest["spec"]["benchmark"]["endpoint"]["apiKey"] = serde_json::json!(credential);
                if injected {
                    manifest["spec"]["podTemplate"] = serde_json::json!({"env": [{
                        "name": "AIPERF_INJECTED_API_KEY",
                        "valueFrom": {"secretKeyRef": {"name": "credentials", "key": "api-key"}}
                    }]});
                }
                if kind == "AIPerfSweep" {
                    manifest["spec"]["sweep"] = serde_json::json!({
                        "type": "grid", "parameters": {"phases.profiling.concurrency": [1, 2]}
                    });
                }
                let verdict = validate(manifest, false);
                assert_eq!(verdict["passed"], passed, "{kind}: {verdict}");
                if kind == "AIPerfSweep" {
                    assert!(
                        verdict["warnings"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .any(|warning| warning
                                .as_str()
                                .unwrap()
                                .contains("per-child credential transport"))
                    );
                }
                assert!(!verdict.to_string().contains("literal-fixture-credential"));
            }
        }
        assert_eq!(server.get("/healthz").status, 200);

        // Failure before the child can validate is a failed verdict, not a
        // dropped connection or stderr disclosure; the serving process survives.
        let failing = RoleServer::spawn(
            "--kube-results-server",
            &[
                ("AIPERF_RESULTS_DIR", directory.path().to_str().unwrap()),
                ("AIPERF_MATERIALIZER_MAX_DATA_BYTES", "invalid-cap-fixture"),
            ],
        );
        let body = serde_json::to_vec(&serde_json::json!({"manifest": valid})).unwrap();
        let response = raw_http_body(
            failing.port,
            "POST",
            "/api/v1/validate",
            &["content-type: application/json"],
            &body,
        );
        assert_eq!(response.status, 200);
        let verdict: serde_json::Value = serde_json::from_slice(&response.body).unwrap();
        assert_eq!(verdict["passed"], false);
        assert_eq!(
            verdict["errors"],
            serde_json::json!(["native manifest validation could not complete"])
        );
        assert!(!verdict.to_string().contains("invalid-cap-fixture"));
        assert_eq!(failing.get("/healthz").status, 200);
    }

    /// POST one body to the validate route and return the status and JSON.
    fn post_validate(port: u16, body: &serde_json::Value) -> (u16, serde_json::Value) {
        let response = raw_http_body(
            port,
            "POST",
            "/api/v1/validate",
            &["content-type: application/json"],
            &serde_json::to_vec(body).unwrap(),
        );
        let json = serde_json::from_slice(&response.body).unwrap_or(serde_json::Value::Null);
        (response.status, json)
    }

    fn valid_job_manifest() -> serde_json::Value {
        serde_json::json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
            "metadata": {"name": "validate"},
            "spec": {"benchmark": {
                "model": "m", "endpoint": {"url": "http://127.0.0.1:1"},
                "dataset": {"prompts": {"isl": 8, "osl": 4}},
                "phases": {"type": "concurrency", "concurrency": 1, "requests": 1}
            }}
        })
    }

    /// The oracle recognizes a bare Config-v2 document (no `apiVersion`/`kind`
    /// wrapper, benchmark body at the top level), validates it against the job
    /// contract and passes it with one warning naming the bare shape. It is not
    /// a missing-`kind` failure.
    #[test]
    fn validate_route_accepts_a_bare_config_v2_document_with_a_warning() {
        let directory = tempfile::tempdir().unwrap();
        let server = spawn_results_server(directory.path());
        let bare = valid_job_manifest()["spec"]["benchmark"].clone();
        let assert_bare_warning = |verdict: &serde_json::Value| {
            let warnings = verdict["warnings"].as_array().expect("warnings array");
            assert!(
                warnings.iter().any(|warning| warning
                    .as_str()
                    .is_some_and(|text| text.to_ascii_lowercase().contains("bare"))),
                "a bare document is validated with a warning that names the shape: {verdict}"
            );
        };
        let (status, verdict) =
            post_validate(server.port, &serde_json::json!({"manifest": bare.clone()}));
        assert_eq!(status, 200, "{verdict}");
        assert_eq!(verdict["passed"], true, "{verdict}");
        assert_eq!(verdict["errors"], serde_json::json!([]), "{verdict}");
        assert_bare_warning(&verdict);

        let (status, strict) = post_validate(
            server.port,
            &serde_json::json!({"manifest": bare.clone(), "strict": true}),
        );
        assert_eq!(status, 200, "{strict}");
        assert_eq!(strict["passed"], true, "{strict}");
        assert_eq!(strict["errors"], serde_json::json!([]), "{strict}");
        assert_bare_warning(&strict);

        let mut invalid = bare;
        invalid["phases"]["concurrency"] = serde_json::json!(0);
        let (status, verdict) =
            post_validate(server.port, &serde_json::json!({"manifest": invalid}));
        assert_eq!(status, 200, "{verdict}");
        assert_eq!(verdict["passed"], false, "{verdict}");
        assert!(!verdict["errors"].as_array().expect("errors").is_empty());
        assert_bare_warning(&verdict);
    }

    /// Unknown spec fields are warnings, not failures, unless `strict`. A
    /// non-strict verdict that carries only warnings passes; a strict one
    /// fails. The authored key is never echoed either way.
    #[test]
    fn validate_route_unknown_spec_field_warns_when_lenient_and_fails_when_strict() {
        let directory = tempfile::tempdir().unwrap();
        let server = spawn_results_server(directory.path());
        let mut manifest = valid_job_manifest();
        manifest["spec"]["sk-live-unknown-spec-key"] = serde_json::json!(1);
        let (status, lenient) = post_validate(
            server.port,
            &serde_json::json!({"manifest": manifest, "strict": false}),
        );
        assert_eq!(status, 200, "{lenient}");
        assert_eq!(
            lenient["passed"], true,
            "warnings alone must not fail: {lenient}"
        );
        assert_eq!(lenient["errors"], serde_json::json!([]), "{lenient}");
        assert!(
            !lenient["warnings"].as_array().expect("warnings").is_empty(),
            "the unknown field is reported as a warning: {lenient}"
        );
        let (status, strict) = post_validate(
            server.port,
            &serde_json::json!({"manifest": manifest, "strict": true}),
        );
        assert_eq!(status, 200, "{strict}");
        assert_eq!(strict["passed"], false, "{strict}");
        assert!(
            !strict["errors"].as_array().expect("errors").is_empty(),
            "{strict}"
        );
        for verdict in [&lenient, &strict] {
            assert!(
                !verdict.to_string().contains("sk-live-unknown-spec-key"),
                "an authored key must not be echoed: {verdict}"
            );
        }

        let mut semantic_error = valid_job_manifest();
        semantic_error["spec"]["sk-live-unknown-spec-key"] = serde_json::json!(1);
        semantic_error["spec"]["benchmark"]["phases"]["concurrency"] = serde_json::json!(0);
        let (status, verdict) = post_validate(
            server.port,
            &serde_json::json!({"manifest": semantic_error, "strict": false}),
        );
        assert_eq!(status, 200, "{verdict}");
        assert_eq!(
            verdict["passed"], false,
            "an unknown-field warning must not hide a real validation error: {verdict}"
        );
        assert!(!verdict["errors"].as_array().expect("errors").is_empty());
        assert!(!verdict["warnings"].as_array().expect("warnings").is_empty());
        assert!(!verdict.to_string().contains("sk-live-unknown-spec-key"));
    }

    /// Accepted snake_case aliases survive non-strict pruning, while duplicate
    /// spellings remain visible to the typed decoder's conflict rejection.
    #[test]
    fn validate_route_preserves_spec_aliases_and_rejects_duplicates() {
        let directory = tempfile::tempdir().unwrap();
        let server = spawn_results_server(directory.path());

        let mut valid = valid_job_manifest();
        valid["spec"]["random_seed"] = serde_json::json!(42);
        let (status, verdict) = post_validate(
            server.port,
            &serde_json::json!({"manifest": valid, "strict": true}),
        );
        assert_eq!(status, 200, "{verdict}");
        assert_eq!(verdict["passed"], true, "{verdict}");
        assert_eq!(verdict["errors"], serde_json::json!([]), "{verdict}");
        assert_eq!(verdict["warnings"], serde_json::json!([]), "{verdict}");

        let mut invalid = valid_job_manifest();
        invalid["spec"]["random_seed"] = serde_json::json!({});
        let (status, verdict) = post_validate(
            server.port,
            &serde_json::json!({"manifest": invalid, "strict": false}),
        );
        assert_eq!(status, 200, "{verdict}");
        assert_eq!(verdict["passed"], false, "{verdict}");
        assert!(!verdict["errors"].as_array().expect("errors").is_empty());

        let mut conflicting = valid_job_manifest();
        conflicting["spec"]["randomSeed"] = serde_json::json!(42);
        conflicting["spec"]["random_seed"] = serde_json::json!(42);
        let (status, verdict) = post_validate(
            server.port,
            &serde_json::json!({"manifest": conflicting, "strict": false}),
        );
        assert_eq!(status, 200, "{verdict}");
        assert_eq!(verdict["passed"], false, "{verdict}");
        assert!(
            verdict["errors"]
                .to_string()
                .to_ascii_lowercase()
                .contains("duplicate"),
            "both aliases must reach typed decoding: {verdict}"
        );
    }

    /// The oracle's request model is `manifest: dict`, `strict: bool`: a
    /// non-object manifest or a value that is not a boolean is a request
    /// validation failure (422), never a 200 verdict. Omitted strict remains
    /// lenient, explicit booleans remain valid, and unknown top-level fields
    /// retain their request-envelope refusal.
    #[test]
    fn validate_route_refuses_non_object_manifest_and_non_boolean_strict_with_422() {
        let directory = tempfile::tempdir().unwrap();
        let server = spawn_results_server(directory.path());
        for manifest in [
            serde_json::json!([]),
            serde_json::json!("manifest"),
            serde_json::json!(7),
            serde_json::Value::Null,
        ] {
            let (status, verdict) =
                post_validate(server.port, &serde_json::json!({"manifest": manifest}));
            assert_eq!(status, 422, "manifest {manifest}: {verdict}");
        }
        for strict in [
            serde_json::json!("maybe"),
            serde_json::json!(2),
            serde_json::json!([]),
            serde_json::json!({}),
        ] {
            let (status, verdict) = post_validate(
                server.port,
                &serde_json::json!({"manifest": valid_job_manifest(), "strict": strict}),
            );
            assert_eq!(status, 422, "strict {strict}: {verdict}");
        }
        for body in [
            serde_json::json!({"manifest": valid_job_manifest()}),
            serde_json::json!({"manifest": valid_job_manifest(), "strict": false}),
            serde_json::json!({"manifest": valid_job_manifest(), "strict": true}),
        ] {
            let (status, verdict) = post_validate(server.port, &body);
            assert_eq!(status, 200, "{body}: {verdict}");
            assert_eq!(verdict["passed"], true, "{body}: {verdict}");
            assert_eq!(
                verdict["errors"],
                serde_json::json!([]),
                "{body}: {verdict}"
            );
            assert_eq!(
                verdict["warnings"],
                serde_json::json!([]),
                "{body}: {verdict}"
            );
        }

        let mut unknown_spec = valid_job_manifest();
        unknown_spec["spec"]["unknownFixtureField"] = serde_json::json!(1);
        let (status, verdict) =
            post_validate(server.port, &serde_json::json!({"manifest": unknown_spec}));
        assert_eq!(status, 200, "{verdict}");
        assert_eq!(verdict["errors"], serde_json::json!([]), "{verdict}");
        assert!(
            !verdict["warnings"]
                .as_array()
                .expect("warnings array")
                .is_empty(),
            "omitted strict retains lenient unknown-field handling: {verdict}"
        );

        let (status, verdict) = post_validate(
            server.port,
            &serde_json::json!({"manifest": valid_job_manifest(), "unknown": true}),
        );
        assert_eq!(status, 422, "unknown request field: {verdict}");
    }

    /// Spawn the results server against a mock Kubernetes API (no eval gate).
    fn spawn_results_server_with_cluster(root: &Path, cluster: &MockCluster) -> RoleServer {
        let kubeconfig = mock_kubeconfig(root, cluster.port);
        let no_home = root.join("no-home");
        std::fs::create_dir_all(&no_home).expect("create empty home");
        RoleServer::spawn(
            "--kube-results-server",
            &[
                ("AIPERF_RESULTS_DIR", root.to_str().expect("root utf8")),
                ("KUBECONFIG", kubeconfig.as_str()),
                ("HOME", no_home.to_str().expect("home utf8")),
                ("USERPROFILE", no_home.to_str().expect("home utf8")),
            ],
        )
    }

    /// Spawn the results server with no reachable cluster (an empty home).
    fn spawn_results_server_without_cluster(root: &Path) -> RoleServer {
        let no_cluster = root.join("no-cluster");
        std::fs::create_dir_all(&no_cluster).expect("create empty home");
        RoleServer::spawn(
            "--kube-results-server",
            &[
                ("AIPERF_RESULTS_DIR", root.to_str().expect("root utf8")),
                ("KUBECONFIG", no_cluster.to_str().expect("home utf8")),
                ("HOME", no_cluster.to_str().expect("home utf8")),
                ("USERPROFILE", no_cluster.to_str().expect("home utf8")),
            ],
        )
    }

    /// With the Kubernetes API unreachable, every route the oracle sends
    /// through `require_api()` is refused with 503 rather than answered from
    /// the archive: the job list, detail, events and pod logs, and the cluster
    /// page. The job epoch listing is the one oracle route that uses
    /// `_optional_api()`, so it keeps answering from the archive.
    #[test]
    fn results_server_without_a_cluster_refuses_live_job_and_cluster_routes() {
        let directory = tempfile::tempdir().expect("fixture tempdir");
        fixture_archive(directory.path());
        let server = spawn_results_server_without_cluster(directory.path());
        for path in [
            "/api/v1/jobs",
            "/api/v1/jobs/bench-ns/job-alpha",
            "/api/v1/jobs/bench-ns/job-alpha?epoch=1731000000",
            "/api/v1/jobs/bench-ns/job-alpha/events",
            "/api/v1/jobs/bench-ns/job-alpha/logs?pod=job-alpha-controller-0",
            "/api/v1/cluster",
        ] {
            let response = server.get(path);
            assert_eq!(response.status, 503, "{path}: {}", response.headers);
            let body = String::from_utf8_lossy(&response.body).into_owned();
            assert!(
                !body.contains("mock-model")
                    && !body.contains("job-alpha")
                    && !body.contains("\"nodes\""),
                "{path}: an outage answer carries neither archive facts nor zero counts: {body}"
            );
        }
        let epochs = server.get("/api/v1/jobs/bench-ns/job-alpha/epochs");
        assert_eq!(
            epochs.status, 200,
            "the epoch listing degrades to the archive: {}",
            epochs.headers
        );
        let epochs = String::from_utf8_lossy(&epochs.body).into_owned();
        assert!(
            epochs.contains("1731000000"),
            "the epoch listing carries the archived epoch: {epochs}"
        );
        // The oracle rejects a malformed request before `require_api()` runs,
        // so a bad epoch is still the 400 it is with a cluster, not a 503.
        let bad_epoch = server.get("/api/v1/jobs/bench-ns/job-alpha?epoch=not-an-epoch");
        assert_eq!(
            bad_epoch.status, 400,
            "malformed epoch: {}",
            bad_epoch.headers
        );
    }

    /// Sweep diagnostics are 501 (pinned native contract). The sweeps list and
    /// the sweep detail go through the oracle's `require_api()` and are 503,
    /// never an archive 200 or a 404 that reads as a deleted sweep. The sweep
    /// epoch listing takes no client in the oracle and stays on the archive.
    #[test]
    fn results_server_without_a_cluster_refuses_live_sweep_routes() {
        let directory = tempfile::tempdir().expect("fixture tempdir");
        fixture_archive(directory.path());
        let server = spawn_results_server_without_cluster(directory.path());
        for path in [
            "/api/v1/sweeps/bench-ns/sweep-alpha/events",
            "/api/v1/sweeps/bench-ns/sweep-alpha/logs?pod=sweep-alpha-controller-0",
        ] {
            let response = server.get(path);
            assert_eq!(response.status, 501, "{path}: {}", response.headers);
        }
        for path in ["/api/v1/sweeps", "/api/v1/sweeps/bench-ns/sweep-alpha"] {
            let response = server.get(path);
            assert_eq!(
                response.status, 503,
                "{path} must be refused, not served from the archive: {}",
                response.headers
            );
        }
        let epochs = server.get("/api/v1/sweeps/bench-ns/sweep-alpha/epochs");
        assert_ne!(
            epochs.status, 503,
            "the sweep epoch listing does not need a client: {}",
            epochs.headers
        );
    }

    /// An apiserver refusal keeps its own status (the oracle's global
    /// `ApiException` handler): a forbidden list is 403, not a blanket 503, and
    /// the response never carries the server's credential.
    #[test]
    fn results_server_preserves_forbidden_status_for_job_and_pod_lists() {
        let directory = tempfile::tempdir().expect("fixture tempdir");
        fixture_archive(directory.path());
        let forbidden = |resource: &str| {
            let status = serde_json::json!({
                "kind": "Status", "apiVersion": "v1", "status": "Failure",
                "message": format!("{resource} is forbidden for this service account"),
                "reason": "Forbidden", "code": 403,
            });
            format!("@status:403:{status}").into_bytes()
        };
        let job = serde_json::json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
            "metadata": {"name": "job-alpha", "namespace": "bench-ns", "uid": "u1"},
            "spec": {"benchmark": {"model": "m"}}, "status": {"phase": "Running"},
        });
        let documents = BTreeMap::from([
            (
                (
                    "GET".to_owned(),
                    "/apis/aiperf.nvidia.com/v1alpha1/aiperfjobs".to_owned(),
                ),
                forbidden("aiperfjobs"),
            ),
            (
                (
                    "GET".to_owned(),
                    "/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench-ns/aiperfjobs/job-alpha"
                        .to_owned(),
                ),
                job.to_string().into_bytes(),
            ),
            (
                (
                    "GET".to_owned(),
                    "/api/v1/namespaces/bench-ns/pods".to_owned(),
                ),
                forbidden("pods"),
            ),
        ]);
        let cluster = MockCluster::spawn(documents, true, true);
        let server = spawn_results_server_with_cluster(directory.path(), &cluster);
        for path in ["/api/v1/jobs", "/api/v1/jobs/bench-ns/job-alpha"] {
            let response = server.get(path);
            assert_eq!(
                response.status, 403,
                "{path} keeps the apiserver's status: {}",
                response.headers
            );
            let body = String::from_utf8_lossy(&response.body).into_owned();
            assert!(
                !body.contains("fixture-token"),
                "the cluster credential never reaches a response: {body}"
            );
        }
    }

    /// Every live pod of a job is listed; the detail route does not truncate
    /// the apiserver's answer to a fixed count.
    #[test]
    fn results_server_job_detail_lists_every_live_pod() {
        let directory = tempfile::tempdir().expect("fixture tempdir");
        fixture_archive(directory.path());
        let job = serde_json::json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
            "metadata": {"name": "job-alpha", "namespace": "bench-ns", "uid": "u1"},
            "spec": {"benchmark": {"model": "m"}}, "status": {"phase": "Running"},
        });
        let pods: Vec<serde_json::Value> = (0..40)
            .map(|index| {
                serde_json::json!({
                    "metadata": {"name": format!("job-alpha-worker-{index}"), "namespace": "bench-ns"},
                    "spec": {"containers": [{"name": "worker"}]},
                    "status": {"phase": "Running"},
                })
            })
            .collect();
        let pod_list = serde_json::json!({
            "apiVersion": "v1", "kind": "PodList", "metadata": {}, "items": pods,
        });
        let documents = BTreeMap::from([
            (
                (
                    "GET".to_owned(),
                    "/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench-ns/aiperfjobs/job-alpha"
                        .to_owned(),
                ),
                job.to_string().into_bytes(),
            ),
            (
                (
                    "GET".to_owned(),
                    "/api/v1/namespaces/bench-ns/pods".to_owned(),
                ),
                pod_list.to_string().into_bytes(),
            ),
        ]);
        let cluster = MockCluster::spawn(documents, true, true);
        let server = spawn_results_server_with_cluster(directory.path(), &cluster);
        let response = server.get("/api/v1/jobs/bench-ns/job-alpha");
        assert_eq!(response.status, 200, "{}", response.headers);
        let detail: serde_json::Value = serde_json::from_slice(&response.body).unwrap();
        assert_eq!(
            detail["pods"].as_array().expect("pods array").len(),
            40,
            "all 40 live pods are listed, not the first 32"
        );
    }

    /// The oracle's `ClusterResponse` fields, exactly.
    const ORACLE_CLUSTER_FIELDS: [&str; 11] = [
        "cluster_name",
        "gpu_nodes",
        "gpus",
        "gpus_free",
        "gpus_used",
        "kubernetes_version",
        "nodes",
        "nodes_free",
        "nodes_full",
        "nodes_partial",
        "utilization_percent",
    ];

    /// `GET /api/v1/cluster` serves the oracle's response model and nothing
    /// more. In particular it does not append a per-node `node_details` list,
    /// which would publish every node's label map (often carrying internal
    /// topology and ownership labels) to any caller of an unauthenticated read.
    #[test]
    fn results_server_cluster_page_serves_exactly_the_oracle_fields() {
        let directory = tempfile::tempdir().expect("fixture tempdir");
        let version = serde_json::json!({
            "major": "1", "minor": "29", "gitVersion": "v1.29.3", "gitCommit": "fixture",
            "gitTreeState": "clean", "buildDate": "2024-01-01T00:00:00Z",
            "goVersion": "go1.21", "compiler": "gc", "platform": "linux/amd64",
        });
        let nodes = serde_json::json!({
            "apiVersion": "v1", "kind": "NodeList", "metadata": {},
            "items": [{
                "metadata": {"name": "gpu-node-0", "labels": {"team": "sk-node-label-sentinel"}},
                "status": {
                    "allocatable": {"nvidia.com/gpu": "8"},
                    "conditions": [{"type": "Ready", "status": "True"}],
                },
            }],
        });
        let pods = serde_json::json!({
            "apiVersion": "v1", "kind": "PodList", "metadata": {}, "items": [],
        });
        let documents = BTreeMap::from([
            (
                ("GET".to_owned(), "/version".to_owned()),
                version.to_string().into_bytes(),
            ),
            (
                ("GET".to_owned(), "/api/v1/nodes".to_owned()),
                nodes.to_string().into_bytes(),
            ),
            (
                ("GET".to_owned(), "/api/v1/pods".to_owned()),
                pods.to_string().into_bytes(),
            ),
        ]);
        let cluster = MockCluster::spawn(documents, true, true);
        let server = spawn_results_server_with_cluster(directory.path(), &cluster);
        let response = server.get("/api/v1/cluster");
        assert_eq!(response.status, 200, "{}", response.headers);
        let body: serde_json::Value = serde_json::from_slice(&response.body).unwrap();
        let mut keys: Vec<&str> = body
            .as_object()
            .expect("cluster body is an object")
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        assert_eq!(keys, ORACLE_CLUSTER_FIELDS, "{body}");
        assert_eq!(body["nodes"], 1);
        assert_eq!(body["gpus"], 8);
        assert_eq!(body["gpu_nodes"], 1);
        assert_eq!(body["nodes_free"], 1);
        assert!(
            !String::from_utf8_lossy(&response.body).contains("sk-node-label-sentinel"),
            "node labels never reach the cluster page"
        );
    }

    /// One raw WebSocket handshake against the results server; returns the
    /// response head and the application close code and reason of the first
    /// close frame the server sends.
    fn ws_handshake_close(port: u16, path: &str, protocol: Option<&str>) -> (String, u16, String) {
        let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect ws");
        stream
            .set_read_timeout(Some(Duration::from_secs(15)))
            .expect("ws read timeout");
        let protocol_header = protocol
            .map(|protocol| format!("Sec-WebSocket-Protocol: {protocol}\r\n"))
            .unwrap_or_default();
        let request = format!(
            "GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n{protocol_header}\r\n"
        );
        stream.write_all(request.as_bytes()).expect("write upgrade");
        let mut buffered = Vec::new();
        let mut buffer = [0u8; 4096];
        let split = loop {
            if let Some(position) = buffered.windows(4).position(|w| w == b"\r\n\r\n") {
                break position;
            }
            let count = stream.read(&mut buffer).expect("read upgrade head");
            assert!(count > 0, "the stream closed before answering");
            buffered.extend_from_slice(&buffer[..count]);
        };
        let head = String::from_utf8_lossy(&buffered[..split]).into_owned();
        assert!(
            head.starts_with("HTTP/1.1 101"),
            "the handshake upgrades: {head}"
        );
        let mut frames = buffered[split + 4..].to_vec();
        loop {
            while frames.len() < 2 {
                let count = stream.read(&mut buffer).expect("read frame header");
                assert!(count > 0, "closed without a close frame");
                frames.extend_from_slice(&buffer[..count]);
            }
            let opcode = frames[0] & 0x0f;
            let length = (frames[1] & 0x7f) as usize;
            assert!(length < 126, "short frames only");
            while frames.len() < 2 + length {
                let count = stream.read(&mut buffer).expect("read frame payload");
                assert!(count > 0, "closed mid-frame");
                frames.extend_from_slice(&buffer[..count]);
            }
            let payload = frames[2..2 + length].to_vec();
            frames.drain(..2 + length);
            if opcode == 8 {
                assert!(payload.len() >= 2, "the close frame carries a code");
                let code = u16::from_be_bytes([payload[0], payload[1]]);
                let reason = String::from_utf8_lossy(&payload[2..]).into_owned();
                return (head, code, reason);
            }
        }
    }

    /// The job WebSocket bridge upgrades first and reports a failed controller
    /// lookup as an application close code (the oracle's 4503 for no Kubernetes
    /// client, 4404 for no such job), with a bounded, content-free reason, and
    /// echoes the versioned subprotocol the client selected.
    #[test]
    fn results_server_job_ws_closes_with_application_codes_when_the_controller_is_unreachable() {
        let directory = tempfile::tempdir().expect("fixture tempdir");
        fixture_archive(directory.path());
        let no_cluster = spawn_results_server_without_cluster(directory.path());
        let (head, code, reason) = ws_handshake_close(
            no_cluster.port,
            "/api/v1/jobs/bench-ns/job-alpha/ws",
            Some("aiperf.live.view.v1"),
        );
        assert_eq!(code, 4503, "no Kubernetes client: {reason}");
        assert!(reason.len() <= 123, "a close reason is at most 123 bytes");
        assert!(
            head.to_ascii_lowercase()
                .contains("sec-websocket-protocol: aiperf.live.view.v1"),
            "the selected subprotocol is echoed: {head}"
        );

        let cluster = MockCluster::spawn(BTreeMap::new(), true, true);
        let server = spawn_results_server_with_cluster(directory.path(), &cluster);
        let (_, code, reason) =
            ws_handshake_close(server.port, "/api/v1/jobs/bench-ns/absent/ws", None);
        assert_eq!(code, 4404, "no such job: {reason}");
        assert!(reason.len() <= 123);
        assert!(
            !reason.contains("fixture-token") && !reason.contains("127.0.0.1"),
            "the reason discloses neither credentials nor upstream addresses: {reason}"
        );
    }

    /// The value of response header `name` from a raw response head.
    fn header_value(headers: &str, name: &str) -> Option<String> {
        headers.lines().find_map(|line| {
            let (key, value) = line.split_once(':')?;
            key.trim()
                .eq_ignore_ascii_case(name)
                .then(|| value.trim().to_owned())
        })
    }

    /// Serve a job with `count` live pods through the results server and return
    /// the detail route's JSON.
    fn job_detail_with_pods(count: usize) -> serde_json::Value {
        let directory = tempfile::tempdir().expect("fixture tempdir");
        fixture_archive(directory.path());
        let job = serde_json::json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
            "metadata": {"name": "job-alpha", "namespace": "bench-ns", "uid": "u1"},
            "spec": {"benchmark": {"model": "m"}}, "status": {"phase": "Running"},
        });
        let pods: Vec<serde_json::Value> = (0..count)
            .map(|index| {
                serde_json::json!({
                    "metadata": {"name": format!("job-alpha-worker-{index}"), "namespace": "bench-ns"},
                    "spec": {"containers": [{"name": "worker"}]},
                    "status": {"phase": "Running"},
                })
            })
            .collect();
        let pod_list = serde_json::json!({
            "apiVersion": "v1", "kind": "PodList", "metadata": {}, "items": pods,
        });
        let documents = BTreeMap::from([
            (
                (
                    "GET".to_owned(),
                    "/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench-ns/aiperfjobs/job-alpha"
                        .to_owned(),
                ),
                job.to_string().into_bytes(),
            ),
            (
                (
                    "GET".to_owned(),
                    "/api/v1/namespaces/bench-ns/pods".to_owned(),
                ),
                pod_list.to_string().into_bytes(),
            ),
        ]);
        let cluster = MockCluster::spawn(documents, true, true);
        let server = spawn_results_server_with_cluster(directory.path(), &cluster);
        let response = server.get("/api/v1/jobs/bench-ns/job-alpha");
        assert_eq!(response.status, 200, "{}", response.headers);
        serde_json::from_slice(&response.body).unwrap()
    }

    /// Two hundred live pods are all listed: the roster is complete, not the
    /// first page, so a large job's totals and per-pod rows are never silently
    /// truncated.
    #[test]
    fn results_server_job_detail_lists_two_hundred_live_pods_completely() {
        let detail = job_detail_with_pods(200);
        let pods = detail["pods"].as_array().expect("pods array");
        assert_eq!(pods.len(), 200, "every live pod is listed");
        let names: std::collections::BTreeSet<&str> =
            pods.iter().filter_map(|pod| pod["name"].as_str()).collect();
        assert_eq!(names.len(), 200, "every pod appears exactly once");
        assert!(
            names.contains("job-alpha-worker-199"),
            "the last pod is present"
        );
    }

    /// A job the apiserver does not know is a plain 404 whose body names no
    /// apiserver internals: not the client library's error text, the
    /// apiserver's `Status` envelope, or its address.
    #[test]
    fn results_server_job_detail_404_names_no_apiserver_internals() {
        let directory = tempfile::tempdir().expect("fixture tempdir");
        let cluster = MockCluster::spawn(BTreeMap::new(), true, true);
        let server = spawn_results_server_with_cluster(directory.path(), &cluster);
        let response = server.get("/api/v1/jobs/bench-ns/absent");
        assert_eq!(response.status, 404, "{}", response.headers);
        let body = String::from_utf8_lossy(&response.body).into_owned();
        let detail: serde_json::Value = serde_json::from_slice(&response.body).unwrap();
        let text = detail["detail"]
            .as_str()
            .unwrap_or_default()
            .to_ascii_lowercase();
        assert!(text.contains("not found"), "{body}");
        for leaked in [
            "127.0.0.1",
            "errorresponse",
            "notfound",
            "status",
            "api error",
            "apierror",
        ] {
            assert!(
                !text.contains(leaked),
                "the 404 detail leaks `{leaked}`: {body}"
            );
        }
    }

    /// A genuine live-object 404 resolves the requested archive directly,
    /// including pinned runs that are absent from the latest-run catalog.
    #[test]
    fn results_server_job_detail_resolves_pinned_and_summaryless_archives() {
        let directory = tempfile::tempdir().expect("fixture tempdir");
        fixture_archive(directory.path());
        std::fs::remove_file(directory.path().join("bench-ns/job-alpha/latest.txt"))
            .expect("remove latest pointer from the archived run");
        for name in ["pinned-stub", "ready-stub", "incomplete"] {
            let run = directory.path().join(format!("bench-ns/{name}/1731000000"));
            std::fs::create_dir_all(&run).expect("create summary-less epoch");
            if name != "pinned-stub" {
                std::fs::write(run.parent().unwrap().join("latest.txt"), "1731000000")
                    .expect("write latest pointer");
            }
            if name == "ready-stub" {
                std::fs::write(run.join(".aiperf_results_ready.json"), "{}")
                    .expect("write ready marker");
            }
        }
        let cluster = MockCluster::spawn(BTreeMap::new(), true, true);
        let server = spawn_results_server_with_cluster(directory.path(), &cluster);
        for (name, query, phase) in [
            ("job-alpha", "?epoch=1731000000", "Archived"),
            ("pinned-stub", "?epoch=1731000000", "Unknown"),
            ("ready-stub", "", "Unknown"),
        ] {
            let response = server.get(&format!("/api/v1/jobs/bench-ns/{name}{query}"));
            assert_eq!(response.status, 200, "{name}: {:?}", response.body);
            let body: serde_json::Value = serde_json::from_slice(&response.body).unwrap();
            assert_eq!(body["job"]["name"], name);
            assert_eq!(body["job"]["phase"], phase);
            assert_eq!(body["job"]["source"], "archived");
        }
        for path in [
            "/api/v1/jobs/bench-ns/job-alpha?epoch=1731000001",
            "/api/v1/jobs/bench-ns/incomplete",
        ] {
            let response = server.get(path);
            assert_eq!(response.status, 404, "{path}: {:?}", response.body);
        }
    }

    /// An apiserver refusal on the job read is reported truthfully. It is not
    /// swallowed into an archive 200 that reads as a healthy live answer, and
    /// not reported as a false 404 for a job that exists: an archived job
    /// answers either with the apiserver's 403 or with an explicitly degraded
    /// 200, and an unarchived one answers 403.
    #[test]
    fn results_server_job_detail_apiserver_refusal_is_explicit_not_swallowed() {
        let directory = tempfile::tempdir().expect("fixture tempdir");
        fixture_archive(directory.path());
        let forbidden = {
            let status = serde_json::json!({
                "kind": "Status", "apiVersion": "v1", "status": "Failure",
                "message": "aiperfjobs is forbidden", "reason": "Forbidden", "code": 403,
            });
            format!("@status:403:{status}").into_bytes()
        };
        let documents = BTreeMap::from([
            (
                (
                    "GET".to_owned(),
                    "/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench-ns/aiperfjobs/job-alpha"
                        .to_owned(),
                ),
                forbidden.clone(),
            ),
            (
                (
                    "GET".to_owned(),
                    "/apis/aiperf.nvidia.com/v1alpha1/namespaces/bench-ns/aiperfjobs/never-archived"
                        .to_owned(),
                ),
                forbidden,
            ),
        ]);
        let cluster = MockCluster::spawn(documents, true, true);
        let server = spawn_results_server_with_cluster(directory.path(), &cluster);

        let archived = server.get("/api/v1/jobs/bench-ns/job-alpha");
        let archived_body: serde_json::Value =
            serde_json::from_slice(&archived.body).unwrap_or(serde_json::Value::Null);
        assert!(
            archived.status == 403
                || (archived.status == 200 && archived_body["degraded"] == serde_json::json!(true)),
            "an archived job under an apiserver refusal is 403 or an explicitly degraded 200, got {}: {}",
            archived.status,
            archived_body
        );

        let unarchived = server.get("/api/v1/jobs/bench-ns/never-archived");
        assert_eq!(
            unarchived.status, 403,
            "an apiserver refusal is not a false 404: {}",
            unarchived.headers
        );
        assert!(
            !String::from_utf8_lossy(&unarchived.body).contains("fixture-token"),
            "the cluster credential never reaches a response"
        );
    }

    /// Conditional-request handling is for safe reads. A mutating request that
    /// carries `If-None-Match` is answered by its handler, never turned into a
    /// bodiless 304 because its response happens to share the validator the
    /// header names: a cancel that is refused (or accepted) must say so.
    #[test]
    fn results_server_never_answers_a_post_with_a_304() {
        let directory = tempfile::tempdir().expect("fixture tempdir");
        fixture_archive(directory.path());
        let server = spawn_results_server(directory.path());
        let validate =
            serde_json::to_vec(&serde_json::json!({"manifest": valid_job_manifest()})).unwrap();
        for (path, body) in [
            ("/api/v1/validate", validate.as_slice()),
            ("/api/v1/jobs/bench-ns/job-alpha/cancel", b"".as_slice()),
        ] {
            let first = raw_http_body(
                server.port,
                "POST",
                path,
                &["content-type: application/json"],
                body,
            );
            assert_ne!(first.status, 304, "{path}");
            let etag = header_value(&first.headers, "etag")
                .unwrap_or_else(|| "\"never-matches\"".to_owned());
            let conditional = format!("if-none-match: {etag}");
            let second = raw_http_body(
                server.port,
                "POST",
                path,
                &["content-type: application/json", conditional.as_str()],
                body,
            );
            assert_eq!(
                second.status, first.status,
                "{path}: a conditional header must not change a POST's answer: {}",
                second.headers
            );
            assert_eq!(
                second.body, first.body,
                "{path}: the handler's body is kept"
            );
        }
    }

    /// Conditional-request handling is for the safe `GET` read. A `HEAD` that
    /// carries the validator of the matching `GET` is answered 200 with no body
    /// (a native extension of the oracle's GET-only route), never a 304.
    #[test]
    fn results_server_head_is_never_a_conditional_304() {
        let directory = tempfile::tempdir().expect("fixture tempdir");
        fixture_archive(directory.path());
        let server = spawn_results_server(directory.path());
        let get = server.get("/api/v1/results");
        assert_eq!(get.status, 200, "{}", get.headers);
        let etag = header_value(&get.headers, "etag").expect("the GET carries a validator");
        let conditional = format!("if-none-match: {etag}");
        let head = raw_http(
            server.port,
            "HEAD",
            "/api/v1/results",
            &[conditional.as_str()],
        );
        assert_eq!(head.status, 200, "HEAD: {}", head.headers);
        assert!(head.body.is_empty(), "HEAD carries no body");
        let again = raw_http(
            server.port,
            "GET",
            "/api/v1/results",
            &[conditional.as_str()],
        );
        assert_eq!(again.status, 304, "the matching GET stays conditional");
    }

    /// A malformed query escape is a 400 on the wire (and never reaches a
    /// default), while a `+` reads as a space for the pod parameter.
    #[test]
    fn results_server_refuses_a_malformed_query_escape() {
        let directory = tempfile::tempdir().expect("fixture tempdir");
        fixture_archive(directory.path());
        let server = spawn_results_server(directory.path());
        let malformed = server.get("/api/v1/results?limit=%zz");
        assert_eq!(malformed.status, 400, "{}", malformed.headers);
        let body: serde_json::Value = serde_json::from_slice(&malformed.body).unwrap();
        assert_eq!(body["detail"], "malformed query string");
        let fine = server.get("/api/v1/results?label=a+b");
        assert_eq!(fine.status, 200, "{}", fine.headers);
    }

    /// An enabled dashboard proxy with an unparsable `AIPERF_DASHBOARD_PORT`
    /// fails role startup by name; it does not start and answer a 502 for every
    /// dashboard request.
    #[test]
    fn results_server_fails_startup_on_an_invalid_dashboard_port() {
        let directory = tempfile::tempdir().expect("fixture tempdir");
        let port = free_port();
        let mut child = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .arg("--kube-results-server")
        .env("AIPERF_PRIVATE_ROLE_PORT", port.to_string())
        .env("AIPERF_RESULTS_DIR", directory.path())
        .env("AIPERF_DASHBOARD_PROXY_ENABLED", "true")
        .env("AIPERF_DASHBOARD_PORT", "not-a-port")
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn results server");
        let deadline = Instant::now() + Duration::from_secs(15);
        let status = loop {
            if let Some(status) = child.try_wait().expect("poll results server") {
                break Some(status);
            }
            if Instant::now() >= deadline {
                break None;
            }
            std::thread::sleep(Duration::from_millis(50));
        };
        let Some(status) = status else {
            let _ = child.kill();
            let _ = child.wait();
            panic!("an invalid dashboard port must fail startup, but the role kept running");
        };
        assert!(!status.success(), "startup exits with a failure: {status}");
        let mut stderr = String::new();
        if let Some(mut pipe) = child.stderr.take() {
            let _ = pipe.read_to_string(&mut stderr);
        }
        assert!(
            stderr.contains("AIPERF_DASHBOARD_PORT"),
            "the failure names the variable: {stderr}"
        );
    }

    /// Exercise the real HTTP/CLI-role boundary: both bundle routes stream
    /// decoded payloads beyond 64 MiB, select one stored companion, and
    /// finish a ZIP64 central directory that an ordinary ZIP reader accepts.
    #[tokio::test]
    async fn results_server_streams_large_result_and_sweep_zip_downloads() {
        use futures::StreamExt;
        let directory = tempfile::tempdir().unwrap();
        fixture_archive(directory.path());
        let run = directory.path().join("bench-ns/job-alpha/1731000000");
        let sweep = directory
            .path()
            .join("bench-ns/sweeps/zip-sweep/1731000000");
        std::fs::create_dir_all(&sweep).unwrap();
        let size = 64 * 1024 * 1024 + 1;
        for root in [&run, &sweep] {
            std::fs::write(root.join("records.bin"), b"stale raw companion").unwrap();
            let file = std::fs::File::create(root.join("records.bin.zst")).unwrap();
            let mut encoder = zstd::stream::write::Encoder::new(file, 1).unwrap();
            std::io::copy(&mut std::io::repeat(b'x').take(size), &mut encoder).unwrap();
            encoder.finish().unwrap();
        }
        let server = spawn_results_server(directory.path());
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        for route in [
            "/api/v1/results/bench-ns/job-alpha/runs/1731000000.zip",
            "/api/v1/sweeps/bench-ns/zip-sweep/epochs/1731000000/artifacts.zip",
        ] {
            let response = client
                .get(format!("http://127.0.0.1:{}{route}", server.port))
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), reqwest::StatusCode::OK, "{route}");
            assert_eq!(response.headers()["content-type"], "application/zip");
            assert_eq!(response.headers()["content-encoding"], "identity");
            assert!(response.headers().get("content-length").is_none());
            let mut chunks = response.bytes_stream();
            let mut file = tempfile::tempfile().unwrap();
            while let Some(chunk) = chunks.next().await {
                file.write_all(&chunk.unwrap()).unwrap();
            }
            let mut archive = zip::ZipArchive::new(file).unwrap();
            assert_eq!(
                archive
                    .file_names()
                    .filter(|name| *name == "records.bin")
                    .count(),
                1
            );
            assert!(!archive.file_names().any(|name| name == "records.bin.zst"));
            let mut member = archive.by_name("records.bin").unwrap();
            assert_eq!(member.size(), size);
            let mut first = [0; 1];
            member.read_exact(&mut first).unwrap();
            assert_eq!(first, [b'x'], "the selected stored zstd companion wins");
            assert_eq!(
                std::io::copy(&mut member, &mut std::io::sink()).unwrap(),
                size - 1
            );
        }
    }

    /// Build `<root>/<ns>/<job>/<epoch>/` with the job spec, exports, and the
    /// readiness marker the archive handlers gate on.
    fn fixture_archive(root: &Path) {
        let run = root.join("bench-ns/job-alpha/1731000000");
        std::fs::create_dir_all(&run).expect("create fixture run dir");
        std::fs::write(
            run.join("job_spec.json"),
            r#"{"benchmark":{"models":["mock-model"],"endpoint":{"url":"http://127.0.0.1:1","type":"chat"}}}"#,
        )
        .expect("write job_spec.json");
        std::fs::write(
            run.join("profile_export_aiperf.json"),
            r#"{"summary":{"request_count":3}}"#,
        )
        .expect("write summary export");
        std::fs::write(
            run.join("profile_export.jsonl"),
            "{\"request_id\":\"r1\",\"status\":\"ok\"}\n",
        )
        .expect("write record export");
        std::fs::write(
            run.join(".aiperf_results_ready.json"),
            r#"{"ready":true,"was_cancelled":false,"partial":false}"#,
        )
        .expect("write ready marker");
        std::fs::write(root.join("bench-ns/job-alpha/latest.txt"), "1731000000")
            .expect("write latest.txt");
    }

    fn spawn_results_server(root: &Path) -> RoleServer {
        RoleServer::spawn(
            "--kube-results-server",
            &[(
                "AIPERF_RESULTS_DIR",
                root.to_str().expect("fixture root utf8"),
            )],
        )
    }

    #[test]
    fn results_server_serves_the_archive_contract() {
        let dir = tempfile::tempdir().expect("fixture tempdir");
        fixture_archive(dir.path());
        let server = spawn_results_server(dir.path());

        let health = server.get("/healthz");
        assert_eq!(health.status, 200, "healthz: {}", health.headers);
        assert_eq!(health.body, br#"{"status":"ok"}"#.as_slice());

        let jobs = server.get("/api/v1/results");
        assert_eq!(jobs.status, 200, "jobs: {}", jobs.headers);
        let jobs_body = String::from_utf8(jobs.body).expect("jobs body utf8");
        assert!(
            jobs_body.contains("\"namespace\":\"bench-ns\"")
                && jobs_body.contains("\"job_id\":\"job-alpha\"")
                && jobs_body.contains("\"model\":\"mock-model\""),
            "jobs list must reflect the fixture archive incl. the job_spec model: {jobs_body}"
        );

        let runs = server.get("/api/v1/results/bench-ns/job-alpha/runs");
        assert_eq!(runs.status, 200, "runs: {}", runs.headers);
        let runs_body = String::from_utf8(runs.body).expect("runs body utf8");
        // The runs/files wire is the oracle's snake_case
        // `RunHistoryListResponse` / `FileListResponse` spelling
        // (`results_schemas.py`), which the vendored operator UI reads.
        assert!(
            runs_body.contains("\"latest_epoch\":\"1731000000\"")
                && runs_body.contains("\"is_latest\":true"),
            "runs must mark the latest epoch: {runs_body}"
        );

        let detail = server.get("/api/v1/results/bench-ns/job-alpha/runs/1731000000");
        assert_eq!(detail.status, 200, "detail: {}", detail.headers);
        let detail_body = String::from_utf8(detail.body).expect("detail body utf8");
        assert!(
            detail_body.contains("\"ready\":true")
                && detail_body.contains("\"summary_available\":true"),
            "the ready marker + summary gate the run detail: {detail_body}"
        );

        let download = server
            .get("/api/v1/results/bench-ns/job-alpha/runs/1731000000/profile_export_aiperf.json");
        assert_eq!(download.status, 200, "download: {}", download.headers);
        assert_eq!(
            download.body,
            br#"{"summary":{"request_count":3}}"#.as_slice(),
            "single-file download must return the exact artifact bytes"
        );

        let zip = server.get("/api/v1/results/bench-ns/job-alpha/runs/1731000000.zip");
        assert_eq!(zip.status, 200, "zip: {}", zip.headers);
        assert!(
            zip.headers.contains("application/zip"),
            "zip download is application/zip: {}",
            zip.headers
        );

        // The documented job-scoped 409 alias: epoch-implicit routes refuse
        // with a pointer instead of serving an implicit latest (the Python
        // predecessor served latest; the cutover made epochs explicit).
        let alias = server.get("/api/v1/results/bench-ns/job-alpha");
        assert_eq!(alias.status, 409, "epoch alias: {}", alias.headers);
        let alias_body = String::from_utf8(alias.body).expect("alias body utf8");
        assert!(
            alias_body.contains("Run epoch required"),
            "409 must name the epoch requirement: {alias_body}"
        );

        let retention = server.get("/api/v1/config/retention");
        assert_eq!(retention.status, 200, "retention: {}", retention.headers);
        assert_eq!(
            retention.body,
            br#"{"retain_runs":10,"retain_days":0}"#.as_slice()
        );

        let missing = server.get("/api/v1/definitely-not-a-route");
        assert_eq!(missing.status, 404, "unknown route: {}", missing.headers);
    }

    /// The served run listing must carry the oracle's snake_case keys the
    /// vendored operator UI reads: `components/artifacts-card.js` sums
    /// `f.size_bytes` and gates its quick-export action on `summary_available`,
    /// while `pages/job-detail.js` fetches the server-metrics artifact by
    /// `server_metrics_filename` and the per-record view by
    /// `per_record_filename`. The camelCase spelling made every one of those
    /// reads `undefined` in the browser, so the artifacts card reported zero
    /// bytes, the quick-export action disappeared, and the server-metrics and
    /// per-record fetches were skipped. The summary panel itself is unaffected:
    /// `job-detail.js` derives its displayed metrics from job status and live
    /// data, not from this listing.
    #[test]
    fn results_server_serves_the_oracle_snake_case_file_listing() {
        let dir = tempfile::tempdir().expect("fixture tempdir");
        fixture_archive(dir.path());
        let server = spawn_results_server(dir.path());

        let detail = server.get("/api/v1/results/bench-ns/job-alpha/runs/1731000000");
        assert_eq!(detail.status, 200, "detail: {}", detail.headers);
        let body = String::from_utf8(detail.body).expect("detail body utf8");
        for key in [
            "\"size_bytes\"",
            "\"stored_name\"",
            "\"summary_available\"",
            "\"per_record_filename\"",
            "\"mtime_epoch\"",
        ] {
            assert!(body.contains(key), "run detail must carry {key}: {body}");
        }
        for key in ["\"sizeBytes\"", "\"storedName\"", "\"summaryAvailable\""] {
            assert!(
                !body.contains(key),
                "run detail must not carry camelCase {key}: {body}"
            );
        }

        let runs = server.get("/api/v1/results/bench-ns/job-alpha/runs");
        assert_eq!(runs.status, 200, "runs: {}", runs.headers);
        let runs_body = String::from_utf8(runs.body).expect("runs body utf8");
        for key in ["\"latest_epoch\"", "\"is_latest\"", "\"file_count\""] {
            assert!(
                runs_body.contains(key),
                "runs must carry {key}: {runs_body}"
            );
        }
        for key in ["\"latestEpoch\"", "\"isLatest\"", "\"fileCount\""] {
            assert!(
                !runs_body.contains(key),
                "runs must not carry camelCase {key}: {runs_body}"
            );
        }
    }

    /// A run authored with `artifacts.prefix` names its summary and console
    /// `<prefix>.json` / `<prefix>_console.txt`. The file listing must report
    /// those names so a `--summary-only` client asks for the files this run
    /// wrote instead of the unprefixed defaults, which do not exist here.
    #[test]
    fn results_server_reports_the_prefix_aware_summary_names() {
        let dir = tempfile::tempdir().expect("fixture tempdir");
        let run = dir.path().join("bench-ns/job-prefixed/1731000001");
        std::fs::create_dir_all(&run).expect("create run dir");
        std::fs::write(
            run.join("job_spec.json"),
            r#"{"benchmark":{"artifacts":{"prefix":"custom.json"}}}"#,
        )
        .expect("write job_spec.json");
        std::fs::write(
            run.join("custom.json"),
            r#"{"summary":{"request_count":1}}"#,
        )
        .expect("write summary export");
        std::fs::write(run.join("custom_console.txt"), "console").expect("write console export");
        std::fs::write(
            run.join(".aiperf_results_ready.json"),
            r#"{"ready":true,"was_cancelled":false,"partial":false}"#,
        )
        .expect("write ready marker");
        let server = spawn_results_server(dir.path());

        let detail = server.get("/api/v1/results/bench-ns/job-prefixed/runs/1731000001");
        assert_eq!(detail.status, 200, "detail: {}", detail.headers);
        let body = String::from_utf8(detail.body).expect("detail body utf8");
        assert!(
            body.contains("\"summaryFilename\":\"custom.json\"")
                && body.contains("\"consoleFilename\":\"custom_console.txt\""),
            "the listing must report the prefix-aware names: {body}"
        );
        assert!(
            !body.contains("\"summaryFilename\":\"profile_export_aiperf.json\""),
            "the unprefixed default must not be reported for a prefixed run: {body}"
        );

        let download =
            server.get("/api/v1/results/bench-ns/job-prefixed/runs/1731000001/custom.json");
        assert_eq!(download.status, 200, "download: {}", download.headers);
        assert_eq!(
            download.body,
            br#"{"summary":{"request_count":1}}"#.as_slice(),
            "the reported summary name must be downloadable"
        );
    }

    /// A non-ASCII artifact name must be served with the oracle's RFC 5987
    /// percent-encoded download headers (`_download_headers`), and building
    /// the response must never be able to panic the connection task.
    #[test]
    fn results_server_percent_encodes_non_ascii_download_names() {
        let dir = tempfile::tempdir().expect("fixture tempdir");
        fixture_archive(dir.path());
        let run = dir.path().join("bench-ns/job-alpha/1731000000");
        std::fs::write(run.join("na\u{00EF}ve.json"), br#"{"ok":true}"#)
            .expect("write non-ASCII artifact");
        let server = spawn_results_server(dir.path());

        let download =
            server.get("/api/v1/results/bench-ns/job-alpha/runs/1731000000/na%C3%AFve.json");
        assert_eq!(download.status, 200, "download: {}", download.headers);
        assert!(
            download
                .headers
                .contains("content-disposition: attachment; filename*=UTF-8''na%C3%AFve.json"),
            "RFC 5987 disposition: {}",
            download.headers
        );
        assert!(
            download.headers.contains("x-filename: na%C3%AFve.json"),
            "percent-encoded x-filename: {}",
            download.headers
        );
        assert!(
            download.headers.contains("x-filename-encoding: percent"),
            "encoding marker: {}",
            download.headers
        );
        assert_eq!(download.body, br#"{"ok":true}"#.as_slice());

        // The request must not be able to kill the server: a follow-up
        // request is served normally.
        let health = server.get("/healthz");
        assert_eq!(health.status, 200, "server survives: {}", health.headers);
    }

    #[test]
    fn results_server_etag_head_and_read_only_refusals() {
        let dir = tempfile::tempdir().expect("fixture tempdir");
        fixture_archive(dir.path());
        let server = spawn_results_server(dir.path());

        let first = server.get("/api/v1/results");
        assert_eq!(first.status, 200);
        let etag = first
            .headers
            .lines()
            .find_map(|line| line.strip_prefix("etag: "))
            .unwrap_or_else(|| panic!("jobs response carries an etag: {}", first.headers))
            .to_owned();
        let conditional = raw_http(
            server.port,
            "GET",
            "/api/v1/results",
            &[&format!("If-None-Match: {etag}")],
        );
        assert_eq!(
            conditional.status, 304,
            "a matching If-None-Match must answer 304: {}",
            conditional.headers
        );
        assert!(
            conditional
                .headers
                .lines()
                .any(|line| line.strip_prefix("etag: ") == Some(etag.as_str())),
            "the 304 must echo the same etag: {}",
            conditional.headers
        );
        // Non-matching control: a stale etag must get the full 200, not a 304.
        let stale = raw_http(
            server.port,
            "GET",
            "/api/v1/results",
            &[
                "If-None-Match: \"0000000000000000000000000000000000000000000000000000000000000000\"",
            ],
        );
        assert_eq!(
            stale.status, 200,
            "a non-matching If-None-Match must answer 200, not 304: {}",
            stale.headers
        );

        let head = raw_http(server.port, "HEAD", "/api/v1/results", &[]);
        assert_eq!(head.status, 200, "HEAD: {}", head.headers);
        assert!(head.body.is_empty(), "HEAD carries no body");

        let put = raw_http(server.port, "PUT", "/api/v1/results", &[]);
        assert_eq!(put.status, 405, "PUT: {}", put.headers);
        assert!(
            put.headers.contains("allow: GET, HEAD"),
            "the 405 advertises the methods the route serves: {}",
            put.headers
        );
        let put_body = String::from_utf8(put.body).expect("put body utf8");
        assert_eq!(
            put_body, r#"{"detail":"Method Not Allowed"}"#,
            "the 405 carries the oracle's body, not a native posture string"
        );

        let post = raw_http(server.port, "POST", "/api/v1/jobs", &[]);
        assert_eq!(post.status, 403, "POST: {}", post.headers);
        let post_body = String::from_utf8(post.body).expect("post body utf8");
        assert!(
            post_body.contains("mutating routes are disabled"),
            "POST refuses with the disabled-mutation shape: {post_body}"
        );
    }

    #[test]
    fn results_server_ws_bridge_requires_an_upgrade() {
        let dir = tempfile::tempdir().expect("fixture tempdir");
        fixture_archive(dir.path());
        let server = spawn_results_server(dir.path());
        let ws = server.get("/api/v1/jobs/bench-ns/job-alpha/ws");
        assert_eq!(
            ws.status, 426,
            "the WS bridge demands an upgrade: {}",
            ws.headers
        );
        let body = String::from_utf8(ws.body).expect("ws body utf8");
        assert!(
            body.contains("WebSocket upgrade required"),
            "426 names the requirement: {body}"
        );
    }

    #[test]
    fn mutating_role_refusals_preserve_authority_and_redact_tokens() {
        let root = tempfile::tempdir().unwrap();
        for (enabled, token, authorization, expected, detail) in [
            (
                "false",
                "sk-configured-canary",
                Some("Authorization: Bearer sk-supplied-canary"),
                403,
                "disabled by default",
            ),
            (
                "true",
                "",
                Some("Authorization: Bearer sk-supplied-canary"),
                403,
                "no bearer token is configured",
            ),
            (
                "true",
                "sk-configured-canary",
                None,
                401,
                "Bearer token required",
            ),
            (
                "true",
                "sk-configured-canary",
                Some("Authorization: Bearer sk-supplied-canary"),
                401,
                "Invalid bearer token",
            ),
        ] {
            let server = RoleServer::spawn(
                "--kube-results-server",
                &[
                    ("AIPERF_RESULTS_DIR", root.path().to_str().unwrap()),
                    ("AIPERF_OPERATOR_MUTATING_ROUTES_ENABLED", enabled),
                    ("AIPERF_OPERATOR_MUTATING_ROUTES_TOKEN", token),
                ],
            );
            let headers = authorization.into_iter().collect::<Vec<_>>();
            let response = raw_http(server.port, "POST", "/api/v1/jobs", &headers);
            assert_eq!(response.status, expected);
            let body: serde_json::Value = serde_json::from_slice(&response.body).unwrap();
            let message = body["detail"].as_str().unwrap();
            assert!(message.contains(detail), "{message}");
            assert!(
                !message.contains("sk-configured-canary")
                    && !message.contains("sk-supplied-canary")
            );
            assert_eq!(
                response
                    .headers
                    .to_ascii_lowercase()
                    .contains("www-authenticate: bearer"),
                expected == 401,
            );
        }
    }

    #[test]
    fn direct_results_listing_refuses_a_lost_volume_and_non_file_marker() {
        let lifecycle = tempfile::tempdir().unwrap();
        let scratch = tempfile::tempdir().unwrap();
        let results = scratch.path().join("mounted-results");
        std::fs::create_dir(&results).unwrap();
        let server = RoleServer::spawn_with_args(
            "--kube-direct-results-server",
            &[lifecycle.path().to_str().unwrap()],
            &[("AIPERF_RESULTS_DIR", results.to_str().unwrap())],
        );
        let unready = server.get("/api/results/list");
        assert_eq!(unready.status, 200);
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&unready.body).unwrap()["ready"],
            false
        );
        std::fs::remove_dir(&results).unwrap();
        for non_file_marker in [false, true] {
            if non_file_marker {
                std::fs::create_dir(&results).unwrap();
                std::fs::create_dir(results.join(".aiperf_results_ready.json")).unwrap();
            }
            let response = server.get("/api/results/list");
            assert_eq!(response.status, 503);
            assert_eq!(
                serde_json::from_slice::<serde_json::Value>(&response.body).unwrap(),
                serde_json::json!({"detail": "results listing is unavailable"}),
            );
            assert_eq!(server.get("/healthz").status, 200);
        }
    }

    /// The direct results server must service other clients while a large
    /// download is in flight. Client A's request is in flight when client B
    /// probes /healthz; a server with one runtime thread and fully buffered
    /// downloads would hold that thread in the buffered read + gzip re-encode
    /// of the whole artifact — over 30 s on this class of hardware, far past
    /// the probe's 5 s timeout. The file is
    /// incompressible so the re-encode cannot shortcut, and larger than any
    /// socket buffer so the parked download stays in flight.
    #[cfg(unix)]
    #[test]
    fn direct_results_server_serves_other_clients_during_a_large_download() {
        let lifecycle = tempfile::tempdir().expect("lifecycle root");
        let results = tempfile::tempdir().expect("results root");
        std::fs::write(results.path().join(".aiperf_results_ready.json"), "{}")
            .expect("write ready marker");
        {
            let source = std::fs::File::open("/dev/urandom").expect("open urandom");
            let mut target =
                std::fs::File::create(results.path().join("big.bin")).expect("create big.bin");
            std::io::copy(&mut source.take(512 * 1024 * 1024), &mut target).expect("fill big.bin");
        }
        let server = RoleServer::spawn_with_args(
            "--kube-direct-results-server",
            &[lifecycle.path().to_str().expect("lifecycle root utf8")],
            &[(
                "AIPERF_RESULTS_DIR",
                results.path().to_str().expect("results root utf8"),
            )],
        );

        // Client A starts the download (a buffered gzip re-encode would be
        // the longest inline occupation) but does not read yet.
        let mut stalled = TcpStream::connect(("127.0.0.1", server.port)).expect("connect stalled");
        stalled
            .set_read_timeout(Some(Duration::from_secs(30)))
            .expect("stalled read timeout");
        stalled
            .write_all(
                b"GET /api/results/files/big.bin HTTP/1.1\r\nHost: 127.0.0.1\r\nAccept-Encoding: gzip\r\n\r\n",
            )
            .expect("write stalled request");
        // Let the server enter the artifact read before the probe arrives;
        // the kernel's accept queue keeps A ahead of B either way.
        std::thread::sleep(Duration::from_millis(500));

        // Client B must be served while A's download is being processed.
        let mut probe = TcpStream::connect(("127.0.0.1", server.port)).expect("connect probe");
        probe
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("probe read timeout");
        probe
            .write_all(b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
            .expect("write probe request");
        let mut probe_response = Vec::new();
        probe
            .read_to_end(&mut probe_response)
            .expect("the health probe is answered during the in-flight download");
        assert!(
            probe_response.starts_with(b"HTTP/1.1 200"),
            "health probe status: {}",
            String::from_utf8_lossy(&probe_response[..probe_response.len().min(200)])
        );
        assert!(
            probe_response.ends_with(br#"{"status":"ok"}"#),
            "health probe body: {}",
            String::from_utf8_lossy(&probe_response)
        );

        // The download was and remains in flight: its head and the first
        // body bytes are readable, and a client that stops reading cannot
        // have received a 512 MiB body.
        let mut received = Vec::new();
        let mut chunk = [0_u8; 8192];
        while !received.windows(4).any(|window| window == b"\r\n\r\n") {
            let read = stalled.read(&mut chunk).expect("read stalled head");
            assert!(read > 0, "the download response head arrives");
            received.extend_from_slice(&chunk[..read]);
        }
        let split = received
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("head terminator");
        assert!(
            received[..split].starts_with(b"HTTP/1.1 200"),
            "the download is accepted: {}",
            String::from_utf8_lossy(&received[..split])
        );
        let mut body_received = received.len() - (split + 4);
        while body_received < 128 * 1024 {
            let read = stalled.read(&mut chunk).expect("read stalled body");
            if read == 0 {
                break;
            }
            body_received += read;
        }
        assert!(
            body_received >= 1024,
            "the download is delivering body bytes: {body_received}"
        );
        assert!(
            body_received < 512 * 1024 * 1024,
            "the parked download cannot have completed"
        );
    }

    #[test]
    fn dashboard_role_serves_embedded_assets_only() {
        let dashboard = RoleServer::spawn("--kube-dashboard", &[]);

        let root = dashboard.get("/");
        assert_eq!(root.status, 308, "/ redirects: {}", root.headers);
        // Relative, not `/dashboard/`: a gateway serving the dashboard under a
        // path prefix keeps the redirect inside that prefix. Pinned by
        // `kube::roles::dashboard_role_serves_the_embedded_api_dashboard`
        // (`aiperf::kube::roles`), which asserts the same literal.
        assert!(
            root.headers.contains("location: dashboard/"),
            "the redirect targets the dashboard root: {}",
            root.headers
        );

        let index = dashboard.get("/dashboard/");
        assert_eq!(index.status, 200, "index: {}", index.headers);
        let index_body = String::from_utf8(index.body).expect("index utf8");
        assert!(
            index_body.contains("<!DOCTYPE html>"),
            "the embedded index renders: {}",
            &index_body[..index_body.len().min(120)]
        );

        let app_js = dashboard.get("/dashboard/app.js");
        assert_eq!(app_js.status, 200, "app.js: {}", app_js.headers);
        assert!(
            app_js.headers.contains("application/javascript"),
            "app.js is javascript: {}",
            app_js.headers
        );

        // Discriminating traversal target: `index.html` IS in the asset map,
        // so a server that resolved paths on a filesystem root would serve
        // `/dashboard/../dashboard/index.html` (it normalizes to a real
        // file), while the explicit map — which looks the raw remainder up
        // verbatim — must miss. A plain nonexistent filename would 404 on
        // either implementation and could not tell the difference.
        let traversal = raw_http(
            dashboard.port,
            "GET",
            "/dashboard/../dashboard/index.html",
            &[],
        );
        assert_eq!(
            traversal.status, 404,
            "the explicit asset map refuses path traversal: {}",
            traversal.headers
        );

        let post = raw_http(dashboard.port, "POST", "/dashboard/", &[]);
        assert_eq!(post.status, 405, "POST: {}", post.headers);
    }

    /// Serving half of the operator-UI parity rule: the oracle
    /// mounted the operator UI at the results-server root
    /// (`StaticFiles(directory=<operator>/ui, html=True)`
    /// at `/` after every API router), so `/` returns the SPA entry page and
    /// every bundle asset resolves by exact path. The native role serves the
    /// same bundle (the kube crate's `operator-ui` assets, embedded through
    /// `aiperf_kube::operator::ui`) with the oracle's no-SPA-fallback rule: client
    /// routes are hash-based, so an unknown *file* path 404s rather than
    /// returning `index.html`.
    #[test]
    fn results_server_serves_the_operator_ui_at_root() {
        let dir = tempfile::tempdir().expect("fixture tempdir");
        fixture_archive(dir.path());
        let server = spawn_results_server(dir.path());

        let root = server.get("/");
        assert_eq!(root.status, 200, "/ serves the SPA: {}", root.headers);
        assert!(
            root.headers.contains("content-type: text/html"),
            "/ is HTML: {}",
            root.headers
        );
        let root_body = String::from_utf8(root.body).expect("index is UTF-8");
        assert!(
            root_body.contains("<title>AIPerf Kubernetes Operator</title>"),
            "the operator UI entry page renders: {}",
            &root_body[..root_body.len().min(120)]
        );

        let index = server.get("/index.html");
        assert_eq!(index.status, 200, "/index.html: {}", index.headers);

        let app_js = server.get("/app.js");
        assert_eq!(app_js.status, 200, "/app.js: {}", app_js.headers);
        assert!(
            app_js.headers.contains("application/javascript"),
            "app.js is javascript: {}",
            app_js.headers
        );

        let nested = server.get("/components/server-metrics/index.js");
        assert_eq!(
            nested.status, 200,
            "a nested asset resolves: {}",
            nested.headers
        );

        let style = server.get("/style.css");
        assert_eq!(style.status, 200, "/style.css: {}", style.headers);
        assert!(
            style.headers.contains("text/css"),
            "style.css is CSS: {}",
            style.headers
        );

        // The API routers keep their paths: the UI mount sits behind them,
        // exactly like the oracle's routers-then-mount ordering.
        let jobs = server.get("/api/v1/results");
        assert_eq!(
            jobs.status, 200,
            "API routes still win over the UI mount: {}",
            jobs.headers
        );

        // An unknown file path 404s (no SPA fallback), and the explicit
        // asset map refuses path traversal even though `index.html` is a
        // real entry — a filesystem-rooted server would normalize
        // `/components/../index.html` and serve it.
        let missing = server.get("/nonexistent.js");
        assert_eq!(
            missing.status, 404,
            "unknown file path: {}",
            missing.headers
        );
        let traversal = raw_http(server.port, "GET", "/components/../index.html", &[]);
        assert_eq!(
            traversal.status, 404,
            "the explicit asset map refuses path traversal: {}",
            traversal.headers
        );

        let post = raw_http(server.port, "POST", "/", &[]);
        assert_eq!(
            post.status, 405,
            "POST / stays refused on the read-only results server: {}",
            post.headers
        );

        let head = raw_http(server.port, "HEAD", "/", &[]);
        assert_eq!(head.status, 200, "HEAD /: {}", head.headers);
        assert!(head.body.is_empty(), "HEAD carries no body");
    }

    #[test]
    fn results_server_proxies_dashboard_to_the_sidecar() {
        let dashboard = RoleServer::spawn("--kube-dashboard", &[]);
        let dir = tempfile::tempdir().expect("fixture tempdir");
        fixture_archive(dir.path());
        let dashboard_port = dashboard.port.to_string();
        let proxy = RoleServer::spawn(
            "--kube-results-server",
            &[
                (
                    "AIPERF_RESULTS_DIR",
                    dir.path().to_str().expect("fixture root utf8"),
                ),
                ("AIPERF_DASHBOARD_PORT", dashboard_port.as_str()),
                // The proxy is gated on the oracle's enabled toggle
                // (`AIPERF_DASHBOARD_PROXY_ENABLED` falsy → 503), not on the
                // port alone.
                ("AIPERF_DASHBOARD_PROXY_ENABLED", "true"),
            ],
        );

        let proxied = proxy.get("/dashboard/");
        assert_eq!(proxied.status, 200, "proxy: {}", proxied.headers);
        let direct = dashboard.get("/dashboard/");
        assert_eq!(direct.status, 200, "direct: {}", direct.headers);
        assert_eq!(
            proxied.body, direct.body,
            "the proxy must forward the sidecar's bytes unmodified"
        );

        let disabled = RoleServer::spawn("--kube-results-server", &[]);
        let off = disabled.get("/dashboard/");
        assert_eq!(
            off.status, 503,
            "an unset AIPERF_DASHBOARD_PROXY_ENABLED disables the proxy: {}",
            off.headers
        );
        assert!(
            off.headers.contains("content-type: text/plain"),
            "the disabled proxy answers plain text: {}",
            off.headers
        );
        assert_eq!(
            off.body,
            b"Dashboard is disabled on this cluster.".as_slice(),
            "the disabled proxy serves the oracle's friendly body: {:?}",
            String::from_utf8_lossy(&off.body)
        );
    }

    /// The eval-observation session route exists only under the feature gate
    /// and refuses unauthenticated callers before any cluster access (this
    /// probe environment has none, so anything reaching for it fails closed
    /// with a content-free 503).
    #[cfg(feature = "eval-kubernetes")]
    #[test]
    fn eval_session_route_is_gated_and_refuses_without_credentials() {
        let dir = tempfile::tempdir().expect("fixture tempdir");
        fixture_archive(dir.path());
        let body = br#"{"namespace":"bench-ns","name":"job-alpha"}"#;

        // Gate off: the route does not exist, indistinguishable from any
        // other unknown eval route.
        let gated_off = spawn_results_server(dir.path());
        let missing = raw_http_body(
            gated_off.port,
            "POST",
            "/api/v1/evals/session",
            &["content-type: application/json"],
            body,
        );
        assert_eq!(missing.status, 404, "gated-off mint: {}", missing.headers);

        // Gate on with a mounted signing key, but no reachable cluster
        // (KUBECONFIG/HOME/USERPROFILE point at the empty fixture root).
        let key_file = dir.path().join("session-key");
        std::fs::write(&key_file, b"0123456789abcdef0123456789abcdef")
            .expect("write session key fixture");
        let no_cluster = dir.path().join("no-cluster");
        std::fs::create_dir_all(&no_cluster).expect("create empty home");
        let results_dir = dir.path().to_str().expect("fixture root utf8").to_owned();
        let server = RoleServer::spawn(
            "--kube-results-server",
            &[
                ("AIPERF_RESULTS_DIR", results_dir.as_str()),
                ("AIPERF_EVAL_OBSERVE_ENABLED", "1"),
                (
                    "AIPERF_EVAL_OBSERVE_SESSION_KEY_FILE",
                    key_file.to_str().expect("key path utf8"),
                ),
                ("KUBECONFIG", no_cluster.to_str().expect("home utf8")),
                ("HOME", no_cluster.to_str().expect("home utf8")),
                ("USERPROFILE", no_cluster.to_str().expect("home utf8")),
            ],
        );

        // No credential: 401 with a Bearer challenge, before any cluster
        // access.
        let no_credential = raw_http_body(
            server.port,
            "POST",
            "/api/v1/evals/session",
            &["content-type: application/json"],
            body,
        );
        assert_eq!(
            no_credential.status, 401,
            "no credential: {}",
            no_credential.headers
        );
        assert!(
            no_credential.headers.contains("www-authenticate"),
            "401 carries the challenge: {}",
            no_credential.headers
        );
        assert!(
            !no_credential.headers.contains("set-cookie"),
            "a refused login never sets a cookie: {}",
            no_credential.headers
        );

        // A non-JSON body cannot mint (login-CSRF mitigation).
        let form_post = raw_http_body(
            server.port,
            "POST",
            "/api/v1/evals/session",
            &[
                "authorization: Bearer some-token",
                "content-type: application/x-www-form-urlencoded",
            ],
            body,
        );
        assert_eq!(form_post.status, 415, "form post: {}", form_post.headers);

        // A bogus credential reaches for the cluster and fails closed: 503,
        // never a cookie.
        let bogus = raw_http_body(
            server.port,
            "POST",
            "/api/v1/evals/session",
            &[
                "authorization: Bearer some-token",
                "content-type: application/json",
            ],
            body,
        );
        assert_eq!(bogus.status, 503, "bogus credential: {}", bogus.headers);
        assert!(
            !bogus.headers.contains("set-cookie"),
            "a failed login never sets a cookie: {}",
            bogus.headers
        );

        // The session probe refuses a cookieless request before any cluster
        // access.
        let probe = server.get("/api/v1/evals/session?namespace=bench-ns&name=job-alpha");
        assert_eq!(probe.status, 401, "cookieless probe: {}", probe.headers);
    }

    /// The detached eval-observation surface (push intake, browser reads,
    /// page assets) exists only under the feature gate; gated off, every
    /// route is the role catch-all's byte-identical 404. Gated on with a
    /// mounted signing key but no reachable cluster, the routes fail closed
    /// the same way the upload plane does: admission never happens, nothing
    /// is hosted, and every refusal is content-free.
    /// Route owners: the eval-observe module under `aiperf::kube::roles`
    /// (`handle_api`/`handle_page`), gated by
    /// its eval-results sibling (`observation_enabled`).
    #[cfg(feature = "eval-kubernetes")]
    #[test]
    fn eval_observe_routes_are_gated_and_fail_closed_without_a_cluster() {
        let dir = tempfile::tempdir().expect("fixture tempdir");
        fixture_archive(dir.path());
        let run = "kube-bench-ns~job-alpha~fixture-eval-uid";

        // Gate off: push, browser reads and the page route all 404 exactly
        // like any unknown path ({"error":"not found"}), indistinguishable
        // from the surface not existing.
        let gated_off = spawn_results_server(dir.path());
        for (method, path) in [
            (
                "POST",
                format!("/api/v1/eval-observe/runs/{run}/observations"),
            ),
            ("POST", format!("/api/v1/eval-observe/runs/{run}/evidence")),
            ("GET", format!("/api/v1/eval-observe/runs/{run}/snapshot")),
            (
                "GET",
                format!("/api/v1/eval-observe/runs/{run}/repetitions?cursor=x"),
            ),
            ("GET", format!("/api/v1/eval-observe/runs/{run}/ws")),
            ("GET", format!("/eval/{run}/")),
        ] {
            let response = raw_http(gated_off.port, method, &path, &[]);
            assert_eq!(
                response.status, 404,
                "gated-off {method} {path}: {}",
                response.headers
            );
            assert_eq!(
                response.body,
                br#"{"error":"not found"}"#.as_slice(),
                "gate-off 404 is the catch-all body: {method} {path}"
            );
        }

        // Gate on with a mounted signing key but no reachable cluster
        // (KUBECONFIG/HOME/USERPROFILE point at the empty fixture root).
        let key_file = dir.path().join("session-key");
        std::fs::write(&key_file, b"0123456789abcdef0123456789abcdef")
            .expect("write session key fixture");
        let no_cluster = dir.path().join("no-cluster");
        std::fs::create_dir_all(&no_cluster).expect("create empty home");
        let results_dir = dir.path().to_str().expect("fixture root utf8").to_owned();
        let server = RoleServer::spawn(
            "--kube-results-server",
            &[
                ("AIPERF_RESULTS_DIR", results_dir.as_str()),
                ("AIPERF_EVAL_OBSERVE_ENABLED", "1"),
                (
                    "AIPERF_EVAL_OBSERVE_SESSION_KEY_FILE",
                    key_file.to_str().expect("key path utf8"),
                ),
                ("KUBECONFIG", no_cluster.to_str().expect("home utf8")),
                ("HOME", no_cluster.to_str().expect("home utf8")),
                ("USERPROFILE", no_cluster.to_str().expect("home utf8")),
            ],
        );

        // The push routes' cluster-dependent admission fails closed before a
        // body is read: 503, and nothing about the request was consumed.
        let push = raw_http_body(
            server.port,
            "POST",
            &format!("/api/v1/eval-observe/runs/{run}/observations"),
            &["content-type: application/x-ndjson"],
            b"{\"schema\":\"aiperf.eval.observe/1\"}\n",
        );
        assert_eq!(push.status, 503, "no-cluster push: {}", push.headers);
        let evidence_push = raw_http_body(
            server.port,
            "POST",
            &format!("/api/v1/eval-observe/runs/{run}/evidence"),
            &["content-type: application/x-aiperf-eval-evidence"],
            b"{\"schema\":\"aiperf.eval.evidence/1\"}\n",
        );
        assert_eq!(
            evidence_push.status, 503,
            "no-cluster evidence push: {}",
            evidence_push.headers
        );

        // A browser read without a session reaches for the cluster and fails
        // closed: 503, never a snapshot.
        let snapshot = server.get(&format!("/api/v1/eval-observe/runs/{run}/snapshot"));
        assert_eq!(
            snapshot.status, 503,
            "no-cluster snapshot: {}",
            snapshot.headers
        );

        // The page route fails closed identically rather than serving the
        // app shell beside an unreachable authorization boundary.
        let page = server.get(&format!("/eval/{run}/"));
        assert_eq!(page.status, 503, "no-cluster page: {}", page.headers);

        // A carrier that is not the kube-{ns}~{name}~{uid} triple is an
        // unknown route before any credential or cluster consideration.
        let malformed = server.get("/api/v1/eval-observe/runs/local-run-id/snapshot");
        assert_eq!(
            malformed.status, 404,
            "non-detached carrier: {}",
            malformed.headers
        );
        assert_eq!(
            malformed.body,
            br#"{"error":"not found"}"#.as_slice(),
            "the malformed carrier is indistinguishable from an unknown route"
        );

        // The landed evidence leaf gates on the session like every read
        // (here: the same fail-closed 503), never an unauthenticated answer.
        let evidence = server.get(&format!("/api/v1/eval-observe/runs/{run}/evidence/ev1.x"));
        assert_eq!(
            evidence.status, 503,
            "no-cluster evidence: {}",
            evidence.headers
        );
    }

    /// The mock cluster's canned documents, keyed by (method, path).
    type MockDocuments = Arc<Mutex<BTreeMap<(String, String), Vec<u8>>>>;

    /// Every genuine HTTP request received by the mock, including its body.
    type MockRequests = Arc<Mutex<Vec<(String, String, Vec<u8>)>>>;

    /// A minimal in-process Kubernetes API stand-in for the observation
    /// journeys: the results server reaches it through a kubeconfig fixture
    /// pointing at 127.0.0.1, each connection answers canned documents by
    /// (method, path), and the review endpoints answer from shared flags.
    /// The document table is shared and mutable so a test can flip release
    /// state mid-run. Every response is `connection: close`; kube-rs
    /// re-dials per request, which keeps the framing trivially correct.
    /// Shared by ordinary Kubernetes and eval observation journeys.
    struct MockCluster {
        port: u16,
        documents: MockDocuments,
        requests: MockRequests,
        authenticated: Arc<Mutex<bool>>,
        writer_audience_matches: Arc<Mutex<bool>>,
        allowed: Arc<Mutex<bool>>,
    }

    impl MockCluster {
        fn spawn(
            documents: BTreeMap<(String, String), Vec<u8>>,
            authenticated: bool,
            allowed: bool,
        ) -> Self {
            let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind mock cluster");
            let port = listener.local_addr().expect("mock cluster address").port();
            let mock = Self {
                port,
                documents: Arc::new(Mutex::new(documents)),
                requests: Arc::new(Mutex::new(Vec::new())),
                authenticated: Arc::new(Mutex::new(authenticated)),
                writer_audience_matches: Arc::new(Mutex::new(true)),
                allowed: Arc::new(Mutex::new(allowed)),
            };
            let documents = mock.documents.clone();
            let requests = mock.requests.clone();
            let authenticated = mock.authenticated.clone();
            let writer_audience_matches = mock.writer_audience_matches.clone();
            let allowed = mock.allowed.clone();
            std::thread::spawn(move || {
                for stream in listener.incoming() {
                    let Ok(mut stream) = stream else { break };
                    let documents = documents.clone();
                    let requests = requests.clone();
                    let authenticated = authenticated.clone();
                    let writer_audience_matches = writer_audience_matches.clone();
                    let allowed = allowed.clone();
                    std::thread::spawn(move || {
                        stream
                            .set_read_timeout(Some(Duration::from_secs(10)))
                            .expect("set mock read timeout");
                        loop {
                            let mut head = Vec::new();
                            let mut buffer = [0u8; 8192];
                            let split = loop {
                                match stream.read(&mut buffer) {
                                    Ok(0) | Err(_) => return,
                                    Ok(count) => {
                                        head.extend_from_slice(&buffer[..count]);
                                        if let Some(position) =
                                            head.windows(4).position(|w| w == b"\r\n\r\n")
                                        {
                                            break position;
                                        }
                                        if head.len() > 64 * 1024 {
                                            return;
                                        }
                                    }
                                }
                            };
                            let head_text = String::from_utf8_lossy(&head[..split]).into_owned();
                            let mut lines = head_text.split("\r\n");
                            let request_line = lines.next().unwrap_or("");
                            let mut parts = request_line.split_whitespace();
                            let method = parts.next().unwrap_or("").to_owned();
                            let path = parts
                                .next()
                                .unwrap_or("")
                                .split('?')
                                .next()
                                .unwrap_or("")
                                .to_owned();
                            let content_length = lines
                                .filter_map(|line| line.split_once(':'))
                                .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
                                .and_then(|(_, value)| value.trim().parse::<usize>().ok())
                                .unwrap_or(0);
                            let mut body = head[split + 4..].to_vec();
                            while body.len() < content_length {
                                match stream.read(&mut buffer) {
                                    Ok(0) | Err(_) => return,
                                    Ok(count) => body.extend_from_slice(&buffer[..count]),
                                }
                            }
                            requests.lock().unwrap().push((
                                method.clone(),
                                path.clone(),
                                body[..content_length].to_vec(),
                            ));
                            let (status, payload) = answer_mock(
                                &documents.lock().unwrap(),
                                &authenticated,
                                &writer_audience_matches,
                                &allowed,
                                &method,
                                &path,
                                &body[..content_length],
                            );
                            let response = format!(
                                "HTTP/1.1 {status} OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                                payload.len()
                            );
                            if stream.write_all(response.as_bytes()).is_err()
                                || stream.write_all(&payload).is_err()
                            {
                                return;
                            }
                        }
                    });
                }
            });
            mock
        }

        #[cfg(feature = "eval-kubernetes")]
        fn set_document(&self, method: &str, path: &str, body: Vec<u8>) {
            self.documents
                .lock()
                .unwrap()
                .insert((method.to_owned(), path.to_owned()), body);
        }

        #[cfg(feature = "eval-kubernetes")]
        fn requests(&self) -> Vec<(String, String, Vec<u8>)> {
            self.requests.lock().unwrap().clone()
        }

        #[cfg(feature = "eval-kubernetes")]
        fn set_authenticated(&self, value: bool) {
            *self.authenticated.lock().unwrap() = value;
        }

        #[cfg(feature = "eval-kubernetes")]
        fn set_writer_audience_matches(&self, value: bool) {
            *self.writer_audience_matches.lock().unwrap() = value;
        }
    }

    fn answer_mock(
        documents: &BTreeMap<(String, String), Vec<u8>>,
        authenticated: &Arc<Mutex<bool>>,
        writer_audience_matches: &Arc<Mutex<bool>>,
        allowed: &Arc<Mutex<bool>>,
        method: &str,
        path: &str,
        body: &[u8],
    ) -> (u16, Vec<u8>) {
        if method == "POST" && path == "/apis/authentication.k8s.io/v1/tokenreviews" {
            let authenticated = *authenticated.lock().unwrap();
            let body_text = String::from_utf8_lossy(body);
            // Writer reviews carry candidate audiences before the canonical
            // slot-audience check; the session mint's review claims none.
            if body_text.contains("\"audiences\"") {
                let audience = if *writer_audience_matches.lock().unwrap() {
                    "fixture-results"
                } else {
                    "other-service"
                };
                return (
                    200,
                    serde_json::json!({"status": {"authenticated": authenticated, "user": {"username": "system:serviceaccount:fixture-control:fixture-controller", "extra": {"authentication.kubernetes.io/pod-uid": ["fixture-writer-pod-uid"]}}, "audiences": [audience]}})
                        .to_string()
                        .into_bytes(),
                );
            }
            return (
                200,
                serde_json::json!({"status": {"authenticated": authenticated, "user": {"username": "system:serviceaccount:fixture-users:viewer", "groups": ["fixture-viewers"]}}})
                    .to_string()
                    .into_bytes(),
            );
        }
        if method == "POST" && path == "/apis/authorization.k8s.io/v1/subjectaccessreviews" {
            let allowed = *allowed.lock().unwrap();
            return (
                200,
                serde_json::json!({"status": {"allowed": allowed}})
                    .to_string()
                    .into_bytes(),
            );
        }
        if let Some(document) = documents.get(&(method.to_owned(), path.to_owned())) {
            // `@status:<code>:<body>` scripts a non-200 apiserver answer.
            if let Some(scripted) = document.strip_prefix(b"@status:") {
                let split = scripted
                    .iter()
                    .position(|byte| *byte == b':')
                    .expect("scripted status carries `<code>:<body>`");
                let code = std::str::from_utf8(&scripted[..split])
                    .expect("scripted status code is UTF-8")
                    .parse::<u16>()
                    .expect("scripted status code is numeric");
                return (code, scripted[split + 1..].to_vec());
            }
            return (200, document.clone());
        }
        (
            404,
            br#"{"kind":"Status","reason":"NotFound"}"#.as_slice().to_vec(),
        )
    }

    /// A kubeconfig pointing the results server's `kube::Client::try_default`
    /// at the mock cluster (plain HTTP, static token).
    fn mock_kubeconfig(dir: &Path, port: u16) -> String {
        let path = dir.join("mock-kubeconfig");
        std::fs::write(
            &path,
            format!(
                "apiVersion: v1\nkind: Config\nclusters:\n- name: mock\n  cluster:\n    server: http://127.0.0.1:{port}\nusers:\n- name: mock\n  user:\n    token: fixture-token\ncontexts:\n- name: mock\n  context:\n    cluster: mock\n    user: mock\ncurrent-context: mock\n"
            ),
        )
        .expect("write mock kubeconfig");
        path.to_str().expect("kubeconfig path utf8").to_owned()
    }

    #[cfg(feature = "eval-kubernetes")]
    const WRITER_AUTHORIZATION: &str = concat!(
        "authorization: Bearer e30.",
        "eyJhdWQiOiJmaXh0dXJlLXJlc3VsdHMifQ",
        ".signature"
    );

    /// Spawns a gated results server backed by the mock cluster.
    #[cfg(feature = "eval-kubernetes")]
    fn spawn_observing_results_server(
        root: &Path,
        key_file: &Path,
        cluster: &MockCluster,
    ) -> RoleServer {
        let kubeconfig = mock_kubeconfig(root, cluster.port);
        let no_home = root.join("no-home");
        std::fs::create_dir_all(&no_home).expect("create empty home");
        RoleServer::spawn(
            "--kube-results-server",
            &[
                ("AIPERF_RESULTS_DIR", root.to_str().expect("root utf8")),
                ("AIPERF_EVAL_OBSERVE_ENABLED", "1"),
                (
                    "AIPERF_EVAL_OBSERVE_SESSION_KEY_FILE",
                    key_file.to_str().expect("key utf8"),
                ),
                ("KUBECONFIG", kubeconfig.as_str()),
                ("HOME", no_home.to_str().expect("home utf8")),
                ("USERPROFILE", no_home.to_str().expect("home utf8")),
            ],
        )
    }

    /// The minted session cookie's `name=value` pair, extracted from a mint
    /// response's head.
    #[cfg(feature = "eval-kubernetes")]
    fn session_cookie_from(response: &RawResponse) -> String {
        let line = response
            .headers
            .lines()
            .find(|line| line.to_lowercase().starts_with("set-cookie:"))
            .expect("the mint sets the session cookie");
        let value = line.split_once(':').expect("header split").1.trim();
        value.split(';').next().expect("cookie pair").to_owned()
    }

    /// A raw WebSocket upgrade against a role server: the session cookie is
    /// the only credential (the handshake never carries a bearer), the
    /// Origin must match the request's own authority, and a validated 101
    /// leaves the socket at the first frame.
    #[cfg(feature = "eval-kubernetes")]
    fn raw_ws_upgrade(port: u16, path: &str, cookie: &str) -> TcpStream {
        let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect ws");
        stream
            .set_read_timeout(Some(Duration::from_secs(15)))
            .expect("ws read timeout");
        let request = format!(
            "GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\nOrigin: http://127.0.0.1\r\ncookie: {cookie}\r\n\r\n"
        );
        stream.write_all(request.as_bytes()).expect("write upgrade");
        let mut head = Vec::new();
        let mut buffer = [0u8; 4096];
        while !head.windows(4).any(|w| w == b"\r\n\r\n") {
            let count = stream.read(&mut buffer).expect("read upgrade head");
            assert!(count > 0, "the upgrade stream closed before answering");
            head.extend_from_slice(&buffer[..count]);
        }
        let head_text = String::from_utf8_lossy(&head);
        assert!(
            head_text.starts_with("HTTP/1.1 101"),
            "the WS handshake upgrades: {head_text}"
        );
        assert!(
            head_text.contains("sec-websocket-accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo="),
            "the accept key answers the RFC 6455 example nonce: {head_text}"
        );
        stream
    }

    /// Reads one unmasked server text frame's payload. The harness uses it
    /// only where the bridge is known empty (no eager frame bytes can
    /// overshoot the handshake head read).
    #[cfg(feature = "eval-kubernetes")]
    fn read_ws_text(stream: &mut TcpStream) -> String {
        let mut header = [0u8; 2];
        stream.read_exact(&mut header).expect("read frame header");
        assert_eq!(header[0] & 0x0f, 1, "a text frame: {header:?}");
        let mut length = (header[1] & 0x7f) as usize;
        if length == 126 {
            let mut wide = [0u8; 2];
            stream.read_exact(&mut wide).expect("read extended length");
            length = u16::from_be_bytes(wide) as usize;
        }
        let mut payload = vec![0u8; length];
        stream.read_exact(&mut payload).expect("read frame payload");
        String::from_utf8(payload).expect("the frame is UTF-8")
    }

    /// The login handoff journey: with the gate on and a
    /// reachable cluster, an unauthenticated document request receives the
    /// login handoff — the only unauthenticated observation surface — a
    /// refused credential mints nothing and echoes nothing, and a good
    /// credential mints the locked-down cookie after which the shell serves.
    /// Owners: the eval-observe module under `aiperf::kube::roles` (`handle_page` /
    /// `page_unauthorized_fallback`), the mint at `eval_results.rs`
    /// (`session_mint_response`), assets `login.*` in the aiperf crate.
    #[cfg(feature = "eval-kubernetes")]
    #[test]
    fn eval_observe_login_handoff_journey() {
        let dir = tempfile::tempdir().expect("fixture tempdir");
        fixture_archive(dir.path());
        let cluster = MockCluster::spawn(BTreeMap::new(), true, true);
        let key_file = dir.path().join("session-key");
        std::fs::write(&key_file, b"0123456789abcdef0123456789abcdef").expect("write key");
        let server = spawn_observing_results_server(dir.path(), &key_file, &cluster);
        let run = "kube-bench-ns~job-alpha~fixture-eval-uid";

        // Unauthenticated document → the login handoff, never the shell.
        let page = server.get(&format!("/eval/{run}/"));
        assert_eq!(page.status, 200, "handoff: {}", page.headers);
        assert!(
            page.body.windows(8).any(|w| w == b"login.js".as_slice()),
            "the handoff references its script"
        );
        // The handoff's script is the one other unauthenticated asset.
        let script = server.get(&format!("/eval/{run}/login.js"));
        assert_eq!(script.status, 200, "login.js: {}", script.headers);
        // Every other asset stays refused without a session.
        let app = server.get(&format!("/eval/{run}/app.js"));
        assert_eq!(app.status, 401, "app.js without a session: {}", app.headers);

        // A refused credential mints nothing and echoes nothing.
        cluster.set_authenticated(false);
        let bad = raw_http_body(
            server.port,
            "POST",
            "/api/v1/evals/session",
            &[
                "content-type: application/json",
                "authorization: Bearer a-wrong-credential",
            ],
            br#"{"namespace":"bench-ns","name":"job-alpha"}"#,
        );
        assert_eq!(bad.status, 401, "refused mint: {}", bad.headers);
        assert!(!bad.headers.to_lowercase().contains("set-cookie"));
        assert!(
            !String::from_utf8_lossy(&bad.body).contains("a-wrong-credential"),
            "a refused mint never echoes the credential"
        );

        // A good credential mints the cookie; the shell then serves.
        cluster.set_authenticated(true);
        let mint = raw_http_body(
            server.port,
            "POST",
            "/api/v1/evals/session",
            &[
                "content-type: application/json",
                "authorization: Bearer viewer-token",
            ],
            br#"{"namespace":"bench-ns","name":"job-alpha"}"#,
        );
        assert_eq!(mint.status, 200, "mint: {}", mint.headers);
        let cookie = session_cookie_from(&mint);
        assert!(cookie.starts_with("__Host-aiperf-eval-observe="));
        let shell = raw_http(
            server.port,
            "GET",
            &format!("/eval/{run}/"),
            &[&format!("cookie: {cookie}")],
        );
        assert_eq!(shell.status, 200, "shell: {}", shell.headers);
        let shell_body = String::from_utf8_lossy(&shell.body);
        assert!(
            shell_body.contains("<script type=\"importmap\">"),
            "the shell is the app document — got: {:?}",
            &shell_body[..shell_body.len().min(300)]
        );
    }

    /// The sealed-report journey: mint → push one observation
    /// batch (hosts the run) → upload the sealed manifest through the writer
    /// plane → the snapshot's terminal axes read the receipt plane: the
    /// report axis resolves Available with the sealed identity (digest-
    /// verified stored manifest), seal resolves sealed, release stays held —
    /// and once the cluster records the release receipt, released. Fixture
    /// documents mirror `kube/roles/eval_results/tests.rs`'s sealed fixture,
    /// built typed.
    #[cfg(feature = "eval-kubernetes")]
    #[test]
    fn eval_observe_sealed_report_axis_resolves_from_the_stored_publication() {
        use crate::kube::deployment::contracts::allocation::{AllocationSlot, SLOT_SCHEMA};
        use crate::kube::deployment::contracts::deployment::AIPerfEval;
        use crate::kube::deployment::contracts::receipt::{
            EvalCoverage, RELEASE_RECEIPT_SCHEMA, ReceiptBinding, ReleaseReceipt,
            ResultDisposition, ResultReceipt, WriterIdentity,
        };
        use aiperf_eval::model::observe::authority::Authority;
        use aiperf_eval::model::observe::envelope::EnvelopeDraft;
        use aiperf_eval::model::observe::identity::{
            EntityId, EntityRevision, JournalPosition, ObservationEpoch, StreamSequence,
        };
        use aiperf_eval::model::observe::payload::ObservationPayload;
        use aiperf_eval::model::report::generation::{
            GENERATION_SCHEMA, JournalPrefix, POINTER_SCHEMA, PROJECTOR, ProjectionIdentity,
            PublicBlob, PublicMember, ReportGeneration, ReportPointer,
        };
        use serde_json::{Value, json};
        use sha2::{Digest as _, Sha256};

        const EVAL_FIXTURE_CR: &[u8] = include_bytes!(
            "../../../../contracts/kubernetes/fixtures/aiperfeval-controller-only.json"
        );
        const CR_PATH: &str = "/apis/aiperf.nvidia.com/v1alpha1/namespaces/fixture-submission/aiperfevals/fixture-eval";
        const SLOT_PATH: &str = "/api/v1/namespaces/fixture-control/configmaps/fixture-slot";
        const RECEIPT_PATH: &str = "/api/v1/namespaces/fixture-control/configmaps/fixture-receipt";
        const MISSING_CR_PATH: &str = "/apis/aiperf.nvidia.com/v1alpha1/namespaces/fixture-submission/aiperfevals/missing-eval";
        const MISSING_UPLOAD_PATH: &str =
            "/api/v1/evals/fixture-submission/missing-eval/missing-uid/generations/0/manifest";
        const WRONG_UID_UPLOAD_PATH: &str =
            "/api/v1/evals/fixture-submission/fixture-eval/recreated-uid/generations/0/manifest";
        const VALID_UPLOAD_PATH: &str =
            "/api/v1/evals/fixture-submission/fixture-eval/fixture-eval-uid/generations/0/manifest";
        const RELEASE_PATH: &str = "/api/v1/namespaces/fixture-control/configmaps/fixture-release";
        const POD_UID: &str = "fixture-writer-pod-uid";
        let sha256_hex = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));

        // The typed eval/slot fixture (identical shape to the unit fixture).
        let mut resource = AIPerfEval::decode(EVAL_FIXTURE_CR).expect("fixture CR decodes");
        // These result/observation fixtures use ordinary slots without DinD.
        resource.spec.runtime.dind_image = None;
        resource
            .metadata
            .extra
            .insert("uid".into(), json!("fixture-eval-uid"));
        let slot: AllocationSlot = serde_json::from_value(json!({
            "schema": SLOT_SCHEMA, "name":"fixture-slot",
            "controlNamespace":{"name":"fixture-control","uid":"fixture-control-uid"},
            "workloadNamespace":{"name":"fixture-workload","uid":"fixture-workload-uid"},
            "pvc":resource.spec.storage.pvc,
            "controllerServiceAccount":"fixture-controller",
            "leaseName":"fixture-lease", "progressName":"fixture-progress",
            "controllerImage":resource.spec.runtime.helper.image,
            "helper":resource.spec.runtime.helper,
            "taskCapacity":resource.spec.execution.task_capacity,
            "credentials":resource.spec.credentials,
            "results":{"url":"https://fixture-results.svc","audience":"fixture-results"}
        }))
        .expect("fixture slot");
        resource.spec.runtime.slot.sha256 = slot.digest().expect("slot digest");

        let writer = || WriterIdentity {
            epoch: 7,
            pod_uid: POD_UID.to_owned(),
        };
        let binding = ReceiptBinding {
            eval_uid: "fixture-eval-uid".to_owned(),
            spec_sha256: resource.spec.semantic_digest().expect("spec digest"),
            slot_sha256: slot.digest().expect("slot digest"),
            sealing_writer: writer(),
            publishing_writer: writer(),
        };
        let blob = |bytes: &[u8]| PublicBlob {
            bytes: bytes.len() as u64,
            sha256: sha256_hex(bytes),
        };
        let manifest = serde_json::to_vec(&ReportGeneration {
            schema: GENERATION_SCHEMA.to_owned(),
            generation: 0,
            projection: ProjectionIdentity {
                projector: PROJECTOR.to_owned(),
                rendering_version: "0.1.0".to_owned(),
                auxiliary_sha256: sha256_hex(b"auxiliary"),
                plan_sha256: sha256_hex(b"plan"),
                journal_prefixes: vec![JournalPrefix {
                    generation: 0,
                    content: blob(b"journal!"),
                }],
                members: [
                    (PublicMember::ReportJson, blob(b"{}")),
                    (PublicMember::ReportMarkdown, blob(b"report")),
                ]
                .into_iter()
                .collect(),
            },
        })
        .expect("manifest bytes");
        let receipt = ResultReceipt {
            schema: crate::kube::deployment::contracts::receipt::RESULT_RECEIPT_SCHEMA.to_owned(),
            binding,
            seal_sha256: sha256_hex(b"seal"),
            report: ReportPointer {
                schema: POINTER_SCHEMA.to_owned(),
                generation: 0,
                manifest_sha256: sha256_hex(&manifest),
            },
            journal_prefixes: vec![JournalPrefix {
                generation: 0,
                content: blob(b"journal!"),
            }],
            custody_sha256: sha256_hex(b"custody"),
            coverage: EvalCoverage {
                requested: 1,
                inflight: 0,
                terminal: 1,
                scored: 1,
                excluded: 0,
                no_terminal: 0,
            },
            disposition: ResultDisposition::Completed,
            cleanup_unresolved: 0,
            cleanup_manifest_sha256: sha256_hex(b"cleanup"),
        };
        let release_receipt = ReleaseReceipt {
            schema: RELEASE_RECEIPT_SCHEMA.to_owned(),
            binding: receipt.binding.clone(),
            custody_sha256: sha256_hex(b"custody"),
            release_manifest_sha256: sha256_hex(b"release-manifest"),
            released_resources: 1,
            pending_creates: 0,
            unresolved_resources: 0,
        };

        // The mock's documents: the sealed CR (the release reference is added
        // on the flip), the slot CM, the receipt CM.
        let cr_with = |release: bool| {
            let mut value = serde_json::to_value(&resource).expect("CR value");
            value["status"] = json!({
                "writerEpoch": 7,
                "writer": {"role": "controller", "epoch": 7, "podUid": POD_UID},
                "resultsSealed": true,
                "resultReceipt": {"name": "fixture-receipt", "namespace": "fixture-control", "uid": "fixture-receipt-uid"},
            });
            if release {
                value["status"]["releaseReceipt"] = json!({"name": "fixture-release", "namespace": "fixture-control", "uid": "fixture-release-uid"});
            }
            serde_json::to_vec(&value).expect("CR bytes")
        };
        let slot_cm = json!({
            "metadata": {"name":"fixture-slot","namespace":"fixture-control","uid":"fixture-slot-uid"},
            "immutable": true,
            "data": {"slot.json": serde_json::to_string(&slot).unwrap()},
        });
        let receipt_cm = json!({
            "metadata": {"name":"fixture-receipt","namespace":"fixture-control","uid":"fixture-receipt-uid"},
            "immutable": true,
            "data": {"receipt.json": serde_json::to_string(&receipt).unwrap()},
        });
        let mut documents = BTreeMap::new();
        documents.insert(("GET".to_owned(), CR_PATH.to_owned()), cr_with(false));
        documents.insert(
            ("GET".to_owned(), SLOT_PATH.to_owned()),
            serde_json::to_vec(&slot_cm).unwrap(),
        );
        documents.insert(
            ("GET".to_owned(), RECEIPT_PATH.to_owned()),
            serde_json::to_vec(&receipt_cm).unwrap(),
        );
        let cluster = MockCluster::spawn(documents, true, true);

        let dir = tempfile::tempdir().expect("fixture tempdir");
        fixture_archive(dir.path());
        let key_file = dir.path().join("session-key");
        std::fs::write(&key_file, b"0123456789abcdef0123456789abcdef").expect("write key");
        let server = spawn_observing_results_server(dir.path(), &key_file, &cluster);
        let run = "kube-fixture-submission~fixture-eval~fixture-eval-uid";

        // Unverified callers receive the same 401 for absent and mismatched
        // resources, without any CR or slot read. Once TokenReview authenticates
        // the writer, a missing CR is an unavailable dependency (503), while a
        // CR from another incarnation is an authorization refusal (403).
        cluster.set_authenticated(false);
        for path in [MISSING_UPLOAD_PATH, WRONG_UID_UPLOAD_PATH] {
            let response = raw_http(
                server.port,
                "PUT",
                path,
                &[WRITER_AUTHORIZATION, "x-aiperf-eval-writer-epoch: 7"],
            );
            assert_eq!(response.status, 401, "{path}: {}", response.headers);
        }
        assert!(
            cluster
                .requests()
                .iter()
                .all(|(method, path, _)| method == "POST"
                    && path == "/apis/authentication.k8s.io/v1/tokenreviews")
        );

        cluster.set_authenticated(true);
        let missing = raw_http(
            server.port,
            "PUT",
            MISSING_UPLOAD_PATH,
            &[WRITER_AUTHORIZATION, "x-aiperf-eval-writer-epoch: 7"],
        );
        assert_eq!(missing.status, 503, "missing CR: {}", missing.headers);
        let wrong_uid = raw_http(
            server.port,
            "PUT",
            WRONG_UID_UPLOAD_PATH,
            &[WRITER_AUTHORIZATION, "x-aiperf-eval-writer-epoch: 7"],
        );
        assert_eq!(wrong_uid.status, 403, "wrong UID: {}", wrong_uid.headers);

        // A TokenReview that authenticates the exact writer but attests the
        // wrong audience is still refused against the canonical slot audience.
        cluster.set_writer_audience_matches(false);
        let wrong_audience = raw_http(
            server.port,
            "PUT",
            VALID_UPLOAD_PATH,
            &[WRITER_AUTHORIZATION, "x-aiperf-eval-writer-epoch: 7"],
        );
        assert_eq!(
            wrong_audience.status, 403,
            "wrong audience: {}",
            wrong_audience.headers
        );
        cluster.set_writer_audience_matches(true);

        // The valid writer journey uploads the sealed generation's manifest.
        let upload = raw_http_body(
            server.port,
            "PUT",
            VALID_UPLOAD_PATH,
            &[WRITER_AUTHORIZATION, "x-aiperf-eval-writer-epoch: 7"],
            &manifest,
        );
        assert_eq!(upload.status, 200, "manifest upload: {}", upload.headers);

        // Prove the genuine HTTP sequence and exact TokenReview wire payloads;
        // the fixture must not pass merely because some audience key appeared.
        let requests = cluster.requests();
        let sequence = requests
            .iter()
            .map(|(method, path, _)| (method.as_str(), path.as_str()))
            .collect::<Vec<_>>();
        assert_eq!(
            sequence,
            vec![
                ("POST", "/apis/authentication.k8s.io/v1/tokenreviews"),
                ("POST", "/apis/authentication.k8s.io/v1/tokenreviews"),
                ("POST", "/apis/authentication.k8s.io/v1/tokenreviews"),
                ("GET", MISSING_CR_PATH),
                ("POST", "/apis/authentication.k8s.io/v1/tokenreviews"),
                ("GET", CR_PATH),
                ("POST", "/apis/authentication.k8s.io/v1/tokenreviews"),
                ("GET", CR_PATH),
                ("GET", SLOT_PATH),
                ("POST", "/apis/authentication.k8s.io/v1/tokenreviews"),
                ("GET", CR_PATH),
                ("GET", SLOT_PATH),
            ]
        );
        let token = WRITER_AUTHORIZATION
            .strip_prefix("authorization: Bearer ")
            .expect("writer authorization fixture");
        let reviews = requests
            .iter()
            .filter(|(method, path, _)| {
                method == "POST" && path == "/apis/authentication.k8s.io/v1/tokenreviews"
            })
            .map(|(_, _, body)| serde_json::from_slice::<Value>(body).expect("TokenReview JSON"))
            .collect::<Vec<_>>();
        assert_eq!(reviews.len(), 6);
        for review in reviews {
            assert_eq!(
                review,
                json!({
                    "apiVersion": "authentication.k8s.io/v1",
                    "kind": "TokenReview",
                    "spec": {"token": token, "audiences": ["fixture-results"]},
                })
            );
        }

        // Host the run's observation plane with one committed envelope.
        let envelope = EnvelopeDraft {
            run_id: run.to_owned(),
            observation_epoch: ObservationEpoch(7),
            entity_id: EntityId::Run,
            entity_revision: EntityRevision(1),
            authority: Authority::CommittedLifecycle,
            observed_at_ns: 0,
            producer: None,
            journal: Some(JournalPosition {
                generation: 0,
                seq: 1,
            }),
            payload: ObservationPayload::GenerationOpened {
                generation: 0,
                plan_digest: "plan".to_owned(),
                comparability_key: "key".to_owned(),
                aiperf: "aiperf test".to_owned(),
            },
        }
        .into_envelope(StreamSequence(1));
        let push = raw_http_body(
            server.port,
            "POST",
            &format!("/api/v1/eval-observe/runs/{run}/observations"),
            &[
                "content-type: application/x-ndjson",
                WRITER_AUTHORIZATION,
                "x-aiperf-eval-writer-epoch: 7",
            ],
            envelope.encode().expect("envelope encodes").as_bytes(),
        );
        assert_eq!(push.status, 200, "observation push: {}", push.headers);

        // The browser journey: mint, then read the snapshot.
        let mint = raw_http_body(
            server.port,
            "POST",
            "/api/v1/evals/session",
            &[
                "content-type: application/json",
                "authorization: Bearer viewer-token",
            ],
            br#"{"namespace":"fixture-submission","name":"fixture-eval"}"#,
        );
        assert_eq!(mint.status, 200, "mint: {}", mint.headers);
        let cookie = session_cookie_from(&mint);
        let snapshot = raw_http(
            server.port,
            "GET",
            &format!("/api/v1/eval-observe/runs/{run}/snapshot"),
            &[&format!("cookie: {cookie}")],
        );
        assert_eq!(snapshot.status, 200, "snapshot: {}", snapshot.headers);
        let document: Value = serde_json::from_slice(&snapshot.body).expect("snapshot json");
        assert_eq!(document["run"]["run_id"], json!(run));
        assert_eq!(
            document["final_report"],
            json!({
                "status": "available",
                "generation": 0,
                "sha256": sha256_hex(&manifest),
                "covered_journal_generation": 0,
            }),
            "the report axis resolves from the stored sealed publication"
        );
        assert_eq!(document["seal"], json!("sealed"));
        assert_eq!(document["release"], json!("held"));

        // The connected-subscriber journey: a WS handshake
        // without the session is refused before any upgrade consideration…
        let refused = raw_http(
            server.port,
            "GET",
            &format!("/api/v1/eval-observe/runs/{run}/ws?epoch=7&revision=1"),
            &["upgrade: websocket"],
        );
        assert_eq!(refused.status, 401, "cookieless WS: {}", refused.headers);
        // …and with it the upgrade opens against the current boundary. The
        // run is already at revision 1, so the bridge carries nothing; the
        // hosted run's heartbeat keeps the channel live while the terminal
        // axes resolve out-of-stream (the client's finalization poll
        // refetches the snapshot below — no reconnect, no fabricated frame).
        let mut socket = raw_ws_upgrade(
            server.port,
            &format!("/api/v1/eval-observe/runs/{run}/ws?epoch=7&revision=1"),
            &cookie,
        );
        let frame = read_ws_text(&mut socket);
        assert!(
            frame.contains("\"frame\":\"heartbeat\""),
            "the live channel heartbeats: {frame}"
        );

        // The release receipt lands: the release axis — never the seal —
        // flips.
        cluster.set_document("GET", CR_PATH, cr_with(true));
        cluster.set_document(
            "GET",
            RELEASE_PATH,
            serde_json::to_vec(&json!({
                "metadata": {"name":"fixture-release","namespace":"fixture-control","uid":"fixture-release-uid"},
                "immutable": true,
                "data": {"receipt.json": serde_json::to_string(&release_receipt).unwrap()},
            }))
            .unwrap(),
        );
        let snapshot = raw_http(
            server.port,
            "GET",
            &format!("/api/v1/eval-observe/runs/{run}/snapshot"),
            &[&format!("cookie: {cookie}")],
        );
        let document: Value = serde_json::from_slice(&snapshot.body).expect("snapshot json");
        assert_eq!(document["seal"], json!("sealed"));
        assert_eq!(document["release"], json!("released"));

        // The subscriber never reconnected: its channel still serves.
        let frame = read_ws_text(&mut socket);
        assert!(
            frame.contains("\"frame\":\"heartbeat\""),
            "the same channel stays live across the transition: {frame}"
        );
    }

    /// The detached evidence push plane's round trip on the mock cluster:
    /// a writer-admitted package push lands in the run's
    /// digest-bound store and flips the snapshot's final_trajectory
    /// capability; the session-authorized read pages the verified bytes;
    /// tampered, foreign, unknown, digest-lying, and over-cap packages and
    /// references refuse with the typed vocabulary; an unauthenticated read
    /// never reaches the leaf.
    #[cfg(feature = "eval-kubernetes")]
    #[test]
    fn eval_observe_detached_evidence_pushes_and_serves_by_digest() {
        use crate::kube::deployment::contracts::allocation::{AllocationSlot, SLOT_SCHEMA};
        use crate::kube::deployment::contracts::deployment::AIPerfEval;
        use aiperf_eval::model::observe::authority::Authority;
        use aiperf_eval::model::observe::envelope::EnvelopeDraft;
        use aiperf_eval::model::observe::identity::{
            EntityId, EntityRevision, JournalPosition, ObservationEpoch, StreamSequence,
        };
        use aiperf_eval::model::observe::payload::ObservationPayload;
        use base64::Engine as _;
        use serde_json::{Value, json};
        use sha2::{Digest as _, Sha256};

        const EVAL_FIXTURE_CR: &[u8] = include_bytes!(
            "../../../../contracts/kubernetes/fixtures/aiperfeval-controller-only.json"
        );
        const CR_PATH: &str = "/apis/aiperf.nvidia.com/v1alpha1/namespaces/fixture-submission/aiperfevals/fixture-eval";
        const SLOT_PATH: &str = "/api/v1/namespaces/fixture-control/configmaps/fixture-slot";
        let sha256_hex = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));

        let mut resource = AIPerfEval::decode(EVAL_FIXTURE_CR).expect("fixture CR decodes");
        // These result/observation fixtures use ordinary slots without DinD.
        resource.spec.runtime.dind_image = None;
        resource
            .metadata
            .extra
            .insert("uid".into(), json!("fixture-eval-uid"));
        let slot: AllocationSlot = serde_json::from_value(json!({
            "schema": SLOT_SCHEMA, "name":"fixture-slot",
            "controlNamespace":{"name":"fixture-control","uid":"fixture-control-uid"},
            "workloadNamespace":{"name":"fixture-workload","uid":"fixture-workload-uid"},
            "pvc":resource.spec.storage.pvc,
            "controllerServiceAccount":"fixture-controller",
            "leaseName":"fixture-lease", "progressName":"fixture-progress",
            "controllerImage":resource.spec.runtime.helper.image,
            "helper":resource.spec.runtime.helper,
            "taskCapacity":resource.spec.execution.task_capacity,
            "credentials":resource.spec.credentials,
            "results":{"url":"https://fixture-results.svc","audience":"fixture-results"}
        }))
        .expect("fixture slot");
        resource.spec.runtime.slot.sha256 = slot.digest().expect("slot digest");

        let mut cr_value = serde_json::to_value(&resource).expect("CR value");
        cr_value["status"] = json!({
            "writerEpoch": 7,
            "writer": {"role": "controller", "epoch": 7, "podUid": "fixture-writer-pod-uid"},
            "resultsSealed": false,
        });
        let slot_cm = json!({
            "metadata": {"name":"fixture-slot","namespace":"fixture-control","uid":"fixture-slot-uid"},
            "immutable": true,
            "data": {"slot.json": serde_json::to_string(&slot).unwrap()},
        });
        let mut documents = BTreeMap::new();
        documents.insert(
            ("GET".to_owned(), CR_PATH.to_owned()),
            serde_json::to_vec(&cr_value).unwrap(),
        );
        documents.insert(
            ("GET".to_owned(), SLOT_PATH.to_owned()),
            serde_json::to_vec(&slot_cm).unwrap(),
        );
        let cluster = MockCluster::spawn(documents, true, true);

        let dir = tempfile::tempdir().expect("fixture tempdir");
        fixture_archive(dir.path());
        let key_file = dir.path().join("session-key");
        std::fs::write(&key_file, b"0123456789abcdef0123456789abcdef").expect("write key");
        let server = spawn_observing_results_server(dir.path(), &key_file, &cluster);
        let run = "kube-fixture-submission~fixture-eval~fixture-eval-uid";

        // A fabricated-but-well-formed reference: the wire form is public;
        // the store's digest and plan checks are what admit or refuse it.
        let reference_text = |plan: &str, target: &str, digest: &str, sealed: bool| {
            let wire = json!({
                "plan": plan,
                "profile": "profile-a",
                "task": "task-one",
                "repetition": 0,
                "trial": 0,
                "target": target,
                "digest": digest,
                "sealed": sealed,
            });
            format!(
                "ev1.{}",
                base64::engine::general_purpose::URL_SAFE_NO_PAD
                    .encode(wire.to_string().as_bytes())
            )
        };
        let frame = |reference: &str, content: &[u8]| {
            let mut body = serde_json::to_vec(&json!({
                "schema": "aiperf.eval.evidence/1",
                "reference": reference,
            }))
            .expect("metadata");
            body.push(b'\n');
            body.extend_from_slice(content);
            body
        };

        // Host the run's observation plane with one committed envelope.
        let envelope = EnvelopeDraft {
            run_id: run.to_owned(),
            observation_epoch: ObservationEpoch(7),
            entity_id: EntityId::Run,
            entity_revision: EntityRevision(1),
            authority: Authority::CommittedLifecycle,
            observed_at_ns: 0,
            producer: None,
            journal: Some(JournalPosition {
                generation: 0,
                seq: 1,
            }),
            payload: ObservationPayload::GenerationOpened {
                generation: 0,
                plan_digest: "plan".to_owned(),
                comparability_key: "key".to_owned(),
                aiperf: "aiperf test".to_owned(),
            },
        }
        .into_envelope(StreamSequence(1));
        let push = raw_http_body(
            server.port,
            "POST",
            &format!("/api/v1/eval-observe/runs/{run}/observations"),
            &[
                "content-type: application/x-ndjson",
                WRITER_AUTHORIZATION,
                "x-aiperf-eval-writer-epoch: 7",
            ],
            envelope.encode().expect("envelope encodes").as_bytes(),
        );
        assert_eq!(push.status, 200, "observation push: {}", push.headers);

        // The browser session.
        let mint = raw_http_body(
            server.port,
            "POST",
            "/api/v1/evals/session",
            &[
                "content-type: application/json",
                "authorization: Bearer viewer-token",
            ],
            br#"{"namespace":"fixture-submission","name":"fixture-eval"}"#,
        );
        assert_eq!(mint.status, 200, "mint: {}", mint.headers);
        let cookie = session_cookie_from(&mint);

        // Before any evidence push, the capability stays explicitly
        // unsupported and the leaf answers a typed not_found.
        let snapshot = raw_http(
            server.port,
            "GET",
            &format!("/api/v1/eval-observe/runs/{run}/snapshot"),
            &[&format!("cookie: {cookie}")],
        );
        let document: Value = serde_json::from_slice(&snapshot.body).expect("snapshot json");
        assert_eq!(
            document["capabilities"]["final_trajectory"]["status"],
            json!("unsupported"),
            "no evidence push has landed: the capability stays unsupported"
        );

        let content = b"diff --git a/x b/x\n+the patch\n".to_vec();
        let digest = sha256_hex(&content);
        let reference = reference_text(&"a".repeat(64), "patch", &digest, false);
        let absent = raw_http(
            server.port,
            "GET",
            &format!("/api/v1/eval-observe/runs/{run}/evidence/{reference}"),
            &[&format!("cookie: {cookie}")],
        );
        assert_eq!(absent.status, 404, "unpushed evidence: {}", absent.headers);
        assert!(
            String::from_utf8_lossy(&absent.body).contains("not_found"),
            "the typed absence: {}",
            String::from_utf8_lossy(&absent.body)
        );

        // An unauthenticated read never reaches the leaf.
        let unauthenticated = raw_http(
            server.port,
            "GET",
            &format!("/api/v1/eval-observe/runs/{run}/evidence/{reference}"),
            &[],
        );
        assert_eq!(
            unauthenticated.status, 401,
            "the session gate runs first: {}",
            unauthenticated.headers
        );

        // The writer-admitted package push lands: 200 with a hold marker.
        let evidence_push = raw_http_body(
            server.port,
            "POST",
            &format!("/api/v1/eval-observe/runs/{run}/evidence"),
            &[
                "content-type: application/x-aiperf-eval-evidence",
                WRITER_AUTHORIZATION,
                "x-aiperf-eval-writer-epoch: 7",
            ],
            &frame(&reference, &content),
        );
        assert_eq!(
            evidence_push.status, 200,
            "evidence push: {}",
            evidence_push.headers
        );
        // An identical re-push is an idempotent hold.
        let repush = raw_http_body(
            server.port,
            "POST",
            &format!("/api/v1/eval-observe/runs/{run}/evidence"),
            &[
                "content-type: application/x-aiperf-eval-evidence",
                WRITER_AUTHORIZATION,
                "x-aiperf-eval-writer-epoch: 7",
            ],
            &frame(&reference, &content),
        );
        assert_eq!(repush.status, 200, "idempotent hold: {}", repush.headers);
        assert!(
            String::from_utf8_lossy(&repush.body).contains("\"held\":true"),
            "the re-push is held: {}",
            String::from_utf8_lossy(&repush.body)
        );

        // An artifact-only push is NOT the trajectory capability's proof:
        // the run has no trajectory, so the capability stays unsupported.
        let snapshot = raw_http(
            server.port,
            "GET",
            &format!("/api/v1/eval-observe/runs/{run}/snapshot"),
            &[&format!("cookie: {cookie}")],
        );
        let document: Value = serde_json::from_slice(&snapshot.body).expect("snapshot json");
        assert_eq!(
            document["capabilities"]["final_trajectory"]["status"],
            json!("unsupported"),
            "a patch-only push never presents the trajectory axis as available"
        );

        // The session-authorized read pages the verified bytes.
        let served = raw_http(
            server.port,
            "GET",
            &format!("/api/v1/eval-observe/runs/{run}/evidence/{reference}"),
            &[&format!("cookie: {cookie}")],
        );
        assert_eq!(served.status, 200, "served: {}", served.headers);
        let page: Value = serde_json::from_slice(&served.body).expect("page json");
        assert_eq!(page["bytes"], json!(content.len() as u64));
        assert_eq!(page["sha256"], json!(digest));
        assert_eq!(
            page["content"],
            json!(String::from_utf8(content.clone()).expect("utf8"))
        );

        // A byte window pages the same verified bytes.
        let window = raw_http(
            server.port,
            "GET",
            &format!("/api/v1/eval-observe/runs/{run}/evidence/{reference}?offset=4&limit=4"),
            &[&format!("cookie: {cookie}")],
        );
        let page: Value = serde_json::from_slice(&window.body).expect("window json");
        assert_eq!(page["content"], json!(" --g"), "the byte window slices");
        assert_eq!(page["next_offset"], json!(8));

        // A trajectory package (the canonical
        // aiperf.eval.evidence.trajectory/1 document) is the capability's
        // proof: admitted, the axis flips available, and the served row page
        // marks the detached edge's producer-attested posture.
        let trajectory_doc = json!({
            "schema": "aiperf.eval.evidence.trajectory/1",
            "header": {
                "identity": "profile-a/task-one/rep-0/trial-0",
                "sealed": true,
                "sensitivity": "sensitive",
                "trajectory_sha256": "b".repeat(64),
                "record_count": 1,
                "sessions": 1,
                "model_calls_completed": 1,
                "model_calls_failed": 0,
                "format_errors": 0,
                "tool_calls_completed": 0,
                "uncached_input_tokens": 10,
                "cached_input_tokens": 0,
                "output_tokens": 5,
                "stop": "submitted",
                "wall_time_ns": 1000000
            },
            "rows": [{
                "seq": 0,
                "offset_ns": 0,
                "path": "[]",
                "kind": "model_call_planned",
                "summary": "call 1 planned",
                "payloads": [{
                    "role": "appended[0]",
                    "state": "full",
                    "bytes": 9000,
                    "text": "x".repeat(9000)
                }]
            }]
        });
        let trajectory_bytes = serde_json::to_vec(&trajectory_doc).expect("trajectory package");
        let trajectory_reference = reference_text(
            &"a".repeat(64),
            "trajectory",
            &sha256_hex(&trajectory_bytes),
            true,
        );
        let trajectory_push = raw_http_body(
            server.port,
            "POST",
            &format!("/api/v1/eval-observe/runs/{run}/evidence"),
            &[
                "content-type: application/x-aiperf-eval-evidence",
                WRITER_AUTHORIZATION,
                "x-aiperf-eval-writer-epoch: 7",
            ],
            &frame(&trajectory_reference, &trajectory_bytes),
        );
        assert_eq!(
            trajectory_push.status, 200,
            "trajectory push: {}",
            trajectory_push.headers
        );
        let snapshot = raw_http(
            server.port,
            "GET",
            &format!("/api/v1/eval-observe/runs/{run}/snapshot"),
            &[&format!("cookie: {cookie}")],
        );
        let document: Value = serde_json::from_slice(&snapshot.body).expect("snapshot json");
        assert_eq!(
            document["capabilities"]["final_trajectory"]["status"],
            json!("available"),
            "the first admitted TRAJECTORY package establishes the capability"
        );
        let trajectory_page = raw_http(
            server.port,
            "GET",
            &format!("/api/v1/eval-observe/runs/{run}/evidence/{trajectory_reference}"),
            &[&format!("cookie: {cookie}")],
        );
        assert_eq!(
            trajectory_page.status, 200,
            "trajectory served: {}",
            trajectory_page.headers
        );
        let page: Value = serde_json::from_slice(&trajectory_page.body).expect("row page json");
        assert_eq!(page["attestation"], json!("producer_attested"));
        assert_eq!(page["sealed"], json!(true));
        assert_eq!(page["record_count"], json!(1));
        assert_eq!(page["trajectory_sha256"], json!("b".repeat(64)));
        assert_eq!(page["rows"][0]["kind"], json!("model_call_planned"));
        // The row's over-preview payload carries a visibly truncated preview.
        assert_eq!(page["rows"][0]["payloads"][0]["truncated"], json!(true));

        // The per-payload reference (published by the producer for
        // over-preview full payloads) resolves through the package: the
        // payload window serves the full content in pages.
        let payload_reference = {
            let wire = json!({
                "plan": "a".repeat(64),
                "profile": "profile-a",
                "task": "task-one",
                "repetition": 0,
                "trial": 0,
                "target": "trajectory_payload",
                "seq": 0,
                "role": "appended[0]",
                "digest": sha256_hex(&trajectory_bytes),
                "sealed": true,
            });
            format!(
                "ev1.{}",
                base64::engine::general_purpose::URL_SAFE_NO_PAD
                    .encode(wire.to_string().as_bytes())
            )
        };
        let payload_page = raw_http(
            server.port,
            "GET",
            &format!("/api/v1/eval-observe/runs/{run}/evidence/{payload_reference}?limit=100"),
            &[&format!("cookie: {cookie}")],
        );
        assert_eq!(
            payload_page.status, 200,
            "the payload window serves: {}",
            payload_page.headers
        );
        let payload_body: Value = serde_json::from_slice(&payload_page.body).expect("payload json");
        assert_eq!(payload_body["state"], json!("full"));
        assert_eq!(payload_body["payload_bytes"], json!(9000));
        assert_eq!(payload_body["content"], json!("x".repeat(100)));
        assert_eq!(payload_body["next_offset"], json!(100));

        // A tampered-digest reference refuses 409; a foreign plan refuses
        // 403; an unpushed target refuses 404.
        let tampered = reference_text(&"a".repeat(64), "patch", &"f".repeat(64), false);
        let mismatch = raw_http(
            server.port,
            "GET",
            &format!("/api/v1/eval-observe/runs/{run}/evidence/{tampered}"),
            &[&format!("cookie: {cookie}")],
        );
        assert_eq!(
            mismatch.status, 409,
            "digest mismatch: {}",
            mismatch.headers
        );
        let foreign = reference_text(&"c".repeat(64), "patch", &digest, false);
        let out_of_scope = raw_http(
            server.port,
            "GET",
            &format!("/api/v1/eval-observe/runs/{run}/evidence/{foreign}"),
            &[&format!("cookie: {cookie}")],
        );
        assert_eq!(
            out_of_scope.status, 403,
            "foreign plan: {}",
            out_of_scope.headers
        );
        let unknown = reference_text(&"a".repeat(64), "records", &sha256_hex(b"records"), false);
        let not_found = raw_http(
            server.port,
            "GET",
            &format!("/api/v1/eval-observe/runs/{run}/evidence/{unknown}"),
            &[&format!("cookie: {cookie}")],
        );
        assert_eq!(
            not_found.status, 404,
            "unpushed target: {}",
            not_found.headers
        );

        // A digest-lying push (content does not hash to the reference)
        // refuses permanently, 422.
        let lying = raw_http_body(
            server.port,
            "POST",
            &format!("/api/v1/eval-observe/runs/{run}/evidence"),
            &[
                "content-type: application/x-aiperf-eval-evidence",
                WRITER_AUTHORIZATION,
                "x-aiperf-eval-writer-epoch: 7",
            ],
            &frame(&reference, b"different bytes"),
        );
        assert_eq!(lying.status, 422, "digest lie: {}", lying.headers);

        // An over-cap package (over the 1 MiB cap) refuses
        // 413 and never stores.
        let big = vec![b'v'; 2 * 1024 * 1024];
        // The verification target carries its generation arm.
        let wire_text = {
            let wire = json!({
                "plan": "a".repeat(64),
                "profile": "profile-a",
                "task": "task-one",
                "repetition": 0,
                "trial": 0,
                "target": "verification",
                "generation": 0,
                "digest": sha256_hex(&big),
                "sealed": false,
            });
            format!(
                "ev1.{}",
                base64::engine::general_purpose::URL_SAFE_NO_PAD
                    .encode(wire.to_string().as_bytes())
            )
        };
        let over_cap = raw_http_body(
            server.port,
            "POST",
            &format!("/api/v1/eval-observe/runs/{run}/evidence"),
            &[
                "content-type: application/x-aiperf-eval-evidence",
                WRITER_AUTHORIZATION,
                "x-aiperf-eval-writer-epoch: 7",
            ],
            &frame(&wire_text, &big),
        );
        assert_eq!(over_cap.status, 413, "over-cap: {}", over_cap.headers);

        // A stale-epoch push refuses 409 (the run hosts epoch 7).
        let stale = raw_http_body(
            server.port,
            "POST",
            &format!("/api/v1/eval-observe/runs/{run}/evidence"),
            &[
                "content-type: application/x-aiperf-eval-evidence",
                WRITER_AUTHORIZATION,
                "x-aiperf-eval-writer-epoch: 6",
            ],
            &frame(&reference, &content),
        );
        assert_eq!(
            stale.status, 403,
            "a non-writer epoch fails admission: {}",
            stale.headers
        );

        // The producer restart arrives on the OBSERVATION channel first
        // (the canonical status now names writer epoch 8): the hosted-run
        // epoch transition swaps the projection AND retires the old epoch's
        // evidence store in one move — the epoch-7 reference refuses
        // immediately, never serving across the restart.
        let mut cr_v8 = serde_json::to_value(&resource).expect("CR value");
        cr_v8["status"] = json!({
            "writerEpoch": 8,
            "writer": {"role": "controller", "epoch": 8, "podUid": "fixture-writer-pod-uid"},
            "resultsSealed": false,
        });
        cluster.set_document("GET", CR_PATH, serde_json::to_vec(&cr_v8).unwrap());
        let restart_envelope = EnvelopeDraft {
            run_id: run.to_owned(),
            observation_epoch: ObservationEpoch(8),
            entity_id: EntityId::Run,
            entity_revision: EntityRevision(1),
            authority: Authority::CommittedLifecycle,
            observed_at_ns: 0,
            producer: None,
            journal: Some(JournalPosition {
                generation: 0,
                seq: 1,
            }),
            payload: ObservationPayload::GenerationOpened {
                generation: 0,
                plan_digest: "plan".to_owned(),
                comparability_key: "key".to_owned(),
                aiperf: "aiperf test".to_owned(),
            },
        }
        .into_envelope(StreamSequence(1));
        let restart = raw_http_body(
            server.port,
            "POST",
            &format!("/api/v1/eval-observe/runs/{run}/observations"),
            &[
                "content-type: application/x-ndjson",
                WRITER_AUTHORIZATION,
                "x-aiperf-eval-writer-epoch: 8",
            ],
            restart_envelope
                .encode()
                .expect("envelope encodes")
                .as_bytes(),
        );
        assert_eq!(
            restart.status, 200,
            "the restart batch: {}",
            restart.headers
        );
        let stale_read = raw_http(
            server.port,
            "GET",
            &format!("/api/v1/eval-observe/runs/{run}/evidence/{reference}"),
            &[&format!("cookie: {cookie}")],
        );
        assert_eq!(
            stale_read.status, 404,
            "old-epoch evidence refuses after the observation-driven restart: {}",
            stale_read.headers
        );
        let stale_trajectory = raw_http(
            server.port,
            "GET",
            &format!("/api/v1/eval-observe/runs/{run}/evidence/{trajectory_reference}"),
            &[&format!("cookie: {cookie}")],
        );
        assert_eq!(
            stale_trajectory.status, 404,
            "the old-epoch trajectory reference refuses too: {}",
            stale_trajectory.headers
        );
        assert!(
            String::from_utf8_lossy(&stale_read.body).contains("not_found"),
            "the typed refusal: {}",
            String::from_utf8_lossy(&stale_read.body)
        );
        let snapshot = raw_http(
            server.port,
            "GET",
            &format!("/api/v1/eval-observe/runs/{run}/snapshot"),
            &[&format!("cookie: {cookie}")],
        );
        let document: Value = serde_json::from_slice(&snapshot.body).expect("snapshot json");
        assert_eq!(
            document["capabilities"]["final_trajectory"]["status"],
            json!("unsupported"),
            "the restarted projection has no evidence until its own first package lands"
        );

        // The reverse ordering (evidence FIRST): an epoch-9 evidence push
        // funnels through the same hosted-run transition — the store rotates
        // and the projection swaps — so the trajectory package establishes
        // the capability on the CURRENT projection, and the later epoch-9
        // observation batch does not swap it away. The old epoch's
        // references stay refused throughout.
        let mut cr_v9 = serde_json::to_value(&resource).expect("CR value");
        cr_v9["status"] = json!({
            "writerEpoch": 9,
            "writer": {"role": "controller", "epoch": 9, "podUid": "fixture-writer-pod-uid"},
            "resultsSealed": false,
        });
        cluster.set_document("GET", CR_PATH, serde_json::to_vec(&cr_v9).unwrap());
        let evidence_first = raw_http_body(
            server.port,
            "POST",
            &format!("/api/v1/eval-observe/runs/{run}/evidence"),
            &[
                "content-type: application/x-aiperf-eval-evidence",
                WRITER_AUTHORIZATION,
                "x-aiperf-eval-writer-epoch: 9",
            ],
            &frame(&trajectory_reference, &trajectory_bytes),
        );
        assert_eq!(
            evidence_first.status, 200,
            "the evidence-first restart push: {}",
            evidence_first.headers
        );
        let snapshot = raw_http(
            server.port,
            "GET",
            &format!("/api/v1/eval-observe/runs/{run}/snapshot"),
            &[&format!("cookie: {cookie}")],
        );
        let document: Value = serde_json::from_slice(&snapshot.body).expect("snapshot json");
        assert_eq!(document["observation_epoch"], json!(9));
        assert_eq!(
            document["capabilities"]["final_trajectory"]["status"],
            json!("available"),
            "the evidence-first transition lands the capability on the current projection"
        );
        let stale_trajectory = raw_http(
            server.port,
            "GET",
            &format!("/api/v1/eval-observe/runs/{run}/evidence/{trajectory_reference}"),
            &[&format!("cookie: {cookie}")],
        );
        assert_eq!(
            stale_trajectory.status, 200,
            "the epoch-9 trajectory serves: {}",
            stale_trajectory.headers
        );
        let page: Value = serde_json::from_slice(&stale_trajectory.body).expect("row page json");
        assert_eq!(page["attestation"], json!("producer_attested"));

        // The later epoch-9 observation batch applies without swapping the
        // capability away.
        let epoch9_envelope = EnvelopeDraft {
            run_id: run.to_owned(),
            observation_epoch: ObservationEpoch(9),
            entity_id: EntityId::Run,
            entity_revision: EntityRevision(1),
            authority: Authority::CommittedLifecycle,
            observed_at_ns: 0,
            producer: None,
            journal: Some(JournalPosition {
                generation: 0,
                seq: 1,
            }),
            payload: ObservationPayload::GenerationOpened {
                generation: 0,
                plan_digest: "plan".to_owned(),
                comparability_key: "key".to_owned(),
                aiperf: "aiperf test".to_owned(),
            },
        }
        .into_envelope(StreamSequence(1));
        let restart9 = raw_http_body(
            server.port,
            "POST",
            &format!("/api/v1/eval-observe/runs/{run}/observations"),
            &[
                "content-type: application/x-ndjson",
                WRITER_AUTHORIZATION,
                "x-aiperf-eval-writer-epoch: 9",
            ],
            epoch9_envelope.encode().expect("encodes").as_bytes(),
        );
        assert_eq!(
            restart9.status, 200,
            "epoch-9 observation: {}",
            restart9.headers
        );
        let snapshot = raw_http(
            server.port,
            "GET",
            &format!("/api/v1/eval-observe/runs/{run}/snapshot"),
            &[&format!("cookie: {cookie}")],
        );
        let document: Value = serde_json::from_slice(&snapshot.body).expect("snapshot json");
        assert_eq!(
            document["capabilities"]["final_trajectory"]["status"],
            json!("available"),
            "the observation batch at the same epoch does not swap the capability away"
        );
    }

    /// The dashboard proxy must not forward client credentials, the
    /// observation session cookie, or client-supplied proxy-identity headers
    /// to the pod-local sidecar: client authorization, cookie and
    /// proxy-identity (x-forwarded-*) headers are dropped. A raw capture listener stands in for the sidecar.
    #[test]
    fn dashboard_proxy_strips_client_identity_and_credential_headers() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind capture listener");
        let capture_port = listener.local_addr().expect("capture port").port();
        let capture = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept proxied request");
            stream
                .set_read_timeout(Some(Duration::from_secs(10)))
                .expect("set capture read timeout");
            let mut raw = Vec::new();
            let mut buffer = [0u8; 4096];
            while !raw.windows(4).any(|window| window == b"\r\n\r\n") {
                let count = stream.read(&mut buffer).expect("read proxied request");
                if count == 0 {
                    break;
                }
                raw.extend_from_slice(&buffer[..count]);
            }
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\ncontent-type: text/plain\r\nconnection: close\r\n\r\nok",
                )
                .expect("write capture response");
            String::from_utf8(raw).expect("proxied request is UTF-8")
        });

        let dir = tempfile::tempdir().expect("fixture tempdir");
        fixture_archive(dir.path());
        let capture_port_string = capture_port.to_string();
        let proxy = RoleServer::spawn(
            "--kube-results-server",
            &[
                (
                    "AIPERF_RESULTS_DIR",
                    dir.path().to_str().expect("fixture root utf8"),
                ),
                ("AIPERF_DASHBOARD_PORT", capture_port_string.as_str()),
                // The proxy is gated on the oracle's enabled toggle
                // (`AIPERF_DASHBOARD_PROXY_ENABLED` falsy → 503), not on the
                // port alone.
                ("AIPERF_DASHBOARD_PROXY_ENABLED", "true"),
            ],
        );

        let response = raw_http(
            proxy.port,
            "GET",
            "/dashboard/",
            &[
                "authorization: Bearer leaked-upload-token",
                "proxy-authorization: Basic czM=",
                "x-forwarded-for: 10.0.0.1",
                "x-forwarded-user: mallory",
                "x-auth-request-user: mallory",
                "x-original-uri: /internal",
                "forwarded: for=10.0.0.1",
                "x-real-ip: 10.0.0.1",
                "cookie: __Host-aiperf-eval-observe=session-secret; theme=dark",
                "accept: text/html",
            ],
        );
        assert_eq!(response.status, 200, "proxy response: {}", response.headers);
        assert_eq!(response.body, b"ok".as_slice());

        let forwarded = capture.join().expect("capture thread").to_lowercase();
        for leaked in [
            "authorization",
            "leaked-upload-token",
            "x-forwarded",
            "x-auth-request",
            "x-original-uri",
            "forwarded:",
            "x-real-ip",
            "__host-aiperf-eval-observe",
            "session-secret",
        ] {
            assert!(
                !forwarded.contains(leaked),
                "the proxy forwarded {leaked:?} to the sidecar:\n{forwarded}"
            );
        }
        assert!(
            forwarded.contains("cookie: theme=dark"),
            "unrelated cookies still forward:\n{forwarded}"
        );
        assert!(
            forwarded.contains("accept: text/html"),
            "ordinary headers still forward:\n{forwarded}"
        );
    }
}

/// The native operator CR for the full flag surface matches the
/// pinned oracle's `kube generate --operator` document, modulo the classified
/// divergence list below.
/// The allowlist is anti-vacuous: every listed path must actually diverge, so
/// a parity improvement OR a new regression both fail this test.
#[test]
fn generate_operator_matches_the_pinned_oracle_golden_without_python() {
    let fixture: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/kube/oracle_generate_operator_full_flags_golden.json"),
        )
        .expect("read the pinned oracle golden fixture"),
    )
    .expect("parse the pinned oracle golden fixture");
    let oracle = &fixture["document"];
    let allowed: Vec<&str> = fixture["classified_divergences"]
        .as_array()
        .expect("classified_divergences array")
        .iter()
        .map(|entry| entry["path"].as_str().expect("divergence path"))
        .collect();
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator",
        "--model",
        "Qwen/Qwen3-0.6B",
        "--url",
        "localhost:8000",
        "--image",
        "aiperf:latest",
        "--namespace",
        "bench",
        "--name",
        "bench-full",
        "--image-pull-policy",
        "Always",
        "--total-workers",
        "20",
        "--ttl-seconds",
        "600",
        "--node-selector",
        "gpu=true",
        "--tolerations",
        r#"[{"key": "nvidia.com/gpu", "operator": "Exists"}]"#,
        "--queue-name",
        "my-queue",
        "--priority-class",
        "high",
        "--annotations",
        "a=b",
        "--labels",
        "team=x",
        "--image-pull-secrets",
        "regcred",
        "--env-vars",
        "FOO=bar",
        "--env-from-secrets",
        "API_KEY=llm-secret/key",
        "--secret-mounts",
        r#"[{"name": "creds", "mount_path": "/etc/secrets"}]"#,
        "--service-account",
        "bench-sa",
        "--concurrency",
        "100",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let native: serde_json::Value =
        // Parsed as YAML, not JSON: `kube generate --operator` emits block
        // YAML, matching the oracle's `yaml.dump(cr, sys.stdout)`.
        // serde_yaml also accepts JSON,
        // since JSON is a valid YAML subset, so this stays a valid test of the
        // DOCUMENT either way — the encoding is asserted separately below.
        serde_yaml::from_slice(&output.stdout).expect("native generate YAML CR");
    // The divergence allowlist is path-based, so pin the accepted value
    // explicitly: max(10, 2 * concurrency) with --concurrency 100 is 200.
    assert_eq!(
        native["spec"]["benchmark"]["phases"][0]["requests"],
        serde_json::json!(200)
    );
    // PIN THE ENCODING, NOT JUST THE DOCUMENT. The document comparison above
    // would pass for JSON too, because serde_yaml accepts JSON. The oracle emits block YAML
    // (`yaml.dump(cr, sys.stdout)`), and the sibling
    // `--no-operator` arm of this same leaf emits YAML, so one command must
    // not produce two formats.
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("kind: AIPerfJob"),
        "kube generate --operator must emit block YAML like the oracle; got: {stdout}"
    );
    assert!(
        !stdout.trim_start().starts_with('{'),
        "kube generate --operator must not emit a JSON object; got: {stdout}"
    );
    let mut diffs = Vec::new();
    diff_json_values("$", oracle, &native, &mut diffs);
    // The walker prefixes the document root as `$`; the fixture's divergence
    // paths are bare (`spec.benchmark.dataset`). Normalize before comparing.
    // (A real fn, not a closure: closure signature elision would give the
    // input and output independent lifetimes.)
    fn bare(path: &str) -> &str {
        path.strip_prefix("$.").unwrap_or(path)
    }
    let unexpected: Vec<_> = diffs
        .iter()
        .filter(|(path, _, _)| !allowed.contains(&bare(path)))
        .collect();
    let observed: Vec<&str> = diffs.iter().map(|(path, _, _)| bare(path)).collect();
    let stale: Vec<_> = allowed
        .iter()
        .filter(|path| !observed.contains(path))
        .collect();
    assert!(
        unexpected.is_empty() && stale.is_empty(),
        "unexpected divergences from the pinned oracle golden: {unexpected:?};          stale allowlist entries (parity changed — re-adjudicate): {stale:?}"
    );
}

/// Recursive document comparison for the oracle-golden pin above: collects
/// (path, oracle, native) for every differing leaf. Mapping keys walk the
/// sorted union; list order is significant (authored order is meaningful for
/// env/volumes/phases).
fn diff_json_values(
    path: &str,
    oracle: &serde_json::Value,
    native: &serde_json::Value,
    out: &mut Vec<(String, serde_json::Value, serde_json::Value)>,
) {
    match (oracle, native) {
        (serde_json::Value::Object(a), serde_json::Value::Object(b)) => {
            for key in a
                .keys()
                .chain(b.keys())
                .collect::<std::collections::BTreeSet<_>>()
            {
                let child = format!("{path}.{key}");
                match (a.get(key), b.get(key)) {
                    (Some(x), Some(y)) => diff_json_values(&child, x, y, out),
                    (x, y) => out.push((
                        child,
                        x.cloned().unwrap_or(serde_json::Value::Null),
                        y.cloned().unwrap_or(serde_json::Value::Null),
                    )),
                }
            }
        }
        (serde_json::Value::Array(a), serde_json::Value::Array(b)) => {
            if a.len() != b.len() {
                out.push((format!("{path}.length"), a.len().into(), b.len().into()));
            }
            for (index, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                diff_json_values(&format!("{path}[{index}]"), x, y, out);
            }
        }
        _ if oracle != native => {
            out.push((path.to_owned(), oracle.clone(), native.clone()));
        }
        _ => {}
    }
}

/// A bare top-level `image:` key (a kube option, not an
/// envelope key) fails closed with the oracle's error shape instead of riding
/// verbatim into the emitted AIPerfJob envelope.
#[test]
fn profile_refuses_an_unknown_envelope_key_without_python() {
    let directory = tempfile::tempdir().expect("create envelope config");
    let config = directory.path().join("unknown-envelope.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
image: registry.example/aiperf:latest
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
"#,
    )
    .expect("write envelope config");

    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "-n",
        "bench-ns",
    ]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_ne!(
        output.status.code(),
        Some(0),
        "an unknown envelope key must refuse; stdout: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(
        stderr.contains("Unknown top-level envelope key(s): 'image'"),
        "the oracle's error shape names the unknown key: {stderr}"
    );
    assert!(
        stderr.contains("Known keys: ['benchmark'"),
        "the oracle's error shape lists the sorted known keys: {stderr}"
    );
}

/// A typo'd key carries the oracle's difflib "did you mean"
/// hint (cutoff 0.6, best ratio), and the refusal still fails closed.
#[test]
fn profile_envelope_refusal_suggests_the_nearest_key_without_python() {
    let directory = tempfile::tempdir().expect("create envelope config");
    let config = directory.path().join("typo-envelope.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
sweeps: {type: grid, parameters: {}}
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
"#,
    )
    .expect("write envelope config");

    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "-n",
        "bench-ns",
    ]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_ne!(
        output.status.code(),
        Some(0),
        "a typo'd envelope key must refuse; stdout: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(
        stderr.contains("'sweeps' (did you mean 'sweep'?)"),
        "the oracle's difflib hint shape: {stderr}"
    );
}

/// The difflib hint uses CPython's asymmetric
/// candidate-first comparison — `sepwep` must suggest `sweep`
/// (ratio(candidate, key) = 8/11 ≥ 0.6; the reversed order scores
/// 6/11 < 0.6 and suggests nothing).
#[test]
fn profile_envelope_refusal_hints_sepwep_without_python() {
    let directory = tempfile::tempdir().expect("create envelope config");
    let config = directory.path().join("sepwep.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
sepwep: {type: grid, parameters: {}}
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
"#,
    )
    .expect("write envelope config");

    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "-n",
        "bench-ns",
    ]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_ne!(output.status.code(), Some(0));
    assert!(
        stderr.contains("'sepwep' (did you mean 'sweep'?)"),
        "the candidate-first difflib hint: {stderr}"
    );
}

/// Only recognized CR kinds bypass the envelope
/// guard — `kind: null` and an unknown kind are refused, never
/// retained. The AIPerfSweep kind-naming refusal is untouched.
#[test]
fn profile_refuses_malformed_and_unknown_kinds_without_python() {
    let directory = tempfile::tempdir().expect("create kind configs");
    for (name, kind_yaml, expected) in [
        ("null-kind.yaml", "kind: null", "kind must be a string"),
        (
            "unknown-kind.yaml",
            "kind: NotARealCR",
            "unrecognized Kubernetes document kind 'NotARealCR'",
        ),
    ] {
        let config = directory.path().join(name);
        fs::write(
            &config,
            format!(
                "apiVersion: aiperf.nvidia.com/v1alpha1\n{kind_yaml}\nspec:\n  image: registry.example/aiperf:latest\n  schemaVersion: \"2.0\"\n  benchmark:\n    model: nvidia/Llama-4\n    endpoint: {{url: http://llm.example.test:8000}}\n    dataset: {{prompts: {{isl: 8, osl: 4}}}}\n    phases: {{type: concurrency, requests: 1, concurrency: 1}}\n"
            ),
        )
        .expect("write kind config");
        let output = output_without_python(&[
            "kube",
            "profile",
            "--manifest-dry-run",
            "--operator",
            "--config",
            &config.to_string_lossy(),
            "-n",
            "bench-ns",
        ]);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_ne!(
            output.status.code(),
            Some(0),
            "{kind_yaml} must refuse; stdout: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        assert!(
            stderr.contains(expected),
            "{kind_yaml} refusal must name the malformed/unknown kind: {stderr}"
        );
    }
}

/// Recorded oracle divergence: with no
/// `--name` and no authored CR name, the native operator preview emits the
/// FIXED default `aiperf-benchmark`, where the oracle derives
/// `<model-last-segment>-<endpoint-type>-<first-phase-type>`
/// (`generate_benchmark_name`, executed at pin 62510dc2b:
/// `Qwen/Qwen3-0.6B` + defaults -> `qwen3-0-6b-chat-concurrency`). This pin
/// freezes the CURRENT native default so a future product decision to adopt
/// the oracle derivation makes this test fail intentionally.
#[test]
fn profile_manifest_dry_run_unnamed_uses_the_fixed_default_name_without_python() {
    let output = output_without_python(&[
        "kube",
        "profile",
        "--manifest-dry-run",
        "--operator",
        "--model",
        "Qwen/Qwen3-0.6B",
        "--url",
        "http://llm.example.test:8000",
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("native dry-run JSON CR");
    assert_eq!(
        document["metadata"]["name"], "aiperf-benchmark",
        "the unnamed operator preview keeps the fixed default name \
         (the oracle derives `qwen3-0-6b-chat-concurrency` here)"
    );
}

/// The Config-v2 envelope of a CR whose `model` resolves to reference-looking
/// text: the first `}` closes the outer reference, so the client substitutes
/// the outer default verbatim and the operator — which expands the emitted CR
/// again — would turn `${AIPERF_TEST_INNER_MODEL:fallback}` into `fallback`.
/// A defaultless outer reference is refused earlier (operator isolation), so
/// the divergence only reaches an emit gate through the defaulted spelling.
const RECEIVER_DIVERGENT_CR: &str = "apiVersion: aiperf.nvidia.com/v1alpha1\nkind: AIPerfJob\nmetadata: {name: literal-model}\nspec:\n  schemaVersion: '2.0'\n  benchmark:\n    model: ${AIPERF_TEST_OUTER_MODEL:literal-${AIPERF_TEST_INNER_MODEL:fallback}}\n    endpoint: {url: http://llm.example.test:8000}\n    dataset: {prompts: {isl: 8, osl: 4}}\n    phases: {type: concurrency, requests: 1, concurrency: 1}\n";

/// The same CR with a plain model: the control case that must still emit.
const RECEIVER_STABLE_CR: &str = "apiVersion: aiperf.nvidia.com/v1alpha1\nkind: AIPerfJob\nmetadata: {name: literal-model}\nspec:\n  schemaVersion: '2.0'\n  benchmark:\n    model: plain-model\n    endpoint: {url: http://llm.example.test:8000}\n    dataset: {prompts: {isl: 8, osl: 4}}\n    phases: {type: concurrency, requests: 1, concurrency: 1}\n";

#[test]
fn encoded_cr_projection_refuses_reference_text_that_the_receiver_would_change() {
    let directory = tempfile::tempdir().unwrap();
    let config = directory
        .path()
        .canonicalize()
        .unwrap()
        .join("resolved-cr.yaml");
    for (body, inner, expected_status) in [
        (RECEIVER_DIVERGENT_CR, None, 1),
        (RECEIVER_DIVERGENT_CR, Some("changed"), 1),
        (RECEIVER_STABLE_CR, None, 0),
    ] {
        fs::write(&config, body).unwrap();
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command
            .args([
                "kube",
                "generate",
                "--operator",
                "--config",
                config.to_str().unwrap(),
                "--request-count",
                "2",
                "--image",
                "aiperf:test",
                "-n",
                "bench-ns",
            ])
            .env_remove("AIPERF_TEST_OUTER_MODEL")
            .env_remove("AIPERF_TEST_INNER_MODEL")
            .env_remove("PYTHONPATH")
            .env_remove("AIPERF_PYTHON");
        if let Some(value) = inner {
            command.env("AIPERF_TEST_INNER_MODEL", value);
        }
        let output = command.output().unwrap();
        assert_eq!(output.status.code(), Some(expected_status), "{output:?}");
        if expected_status == 0 {
            let document: serde_json::Value = serde_yaml::from_slice(&output.stdout).unwrap();
            assert_eq!(document["kind"], "AIPerfJob");
            assert_eq!(document["spec"]["benchmark"]["model"], "plain-model");
        } else {
            assert!(
                output.stdout.is_empty(),
                "must not emit a wrong-value manifest"
            );
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                stderr.contains("would not reproduce this benchmark"),
                "{stderr}"
            );
        }
    }
}

/// The verbatim (non-encoded) emit arm — `kube generate --operator --config`
/// with no benchmark flag — writes the resolved spec straight into the CR and
/// must not skip the reproduction gate the encoded projection applies. The
/// operator expands the emitted CR's references once more, so the same
/// reference-looking resolved value would silently change the benchmark there.
#[test]
fn verbatim_cr_emission_refuses_reference_text_that_the_receiver_would_change() {
    let directory = tempfile::tempdir().unwrap();
    let config = directory
        .path()
        .canonicalize()
        .unwrap()
        .join("verbatim-cr.yaml");
    for (body, expected_status) in [(RECEIVER_DIVERGENT_CR, 1), (RECEIVER_STABLE_CR, 0)] {
        fs::write(&config, body).unwrap();
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args([
            "kube",
            "generate",
            "--operator",
            "--config",
            config.to_str().unwrap(),
            "--image",
            "aiperf:test",
            "-n",
            "bench-ns",
        ])
        .env_remove("AIPERF_TEST_OUTER_MODEL")
        .env_remove("AIPERF_TEST_INNER_MODEL")
        .env_remove("PYTHONPATH")
        .env_remove("AIPERF_PYTHON")
        .output()
        .unwrap();
        assert_eq!(output.status.code(), Some(expected_status), "{output:?}");
        if expected_status == 0 {
            let document: serde_json::Value = serde_yaml::from_slice(&output.stdout).unwrap();
            assert_eq!(document["spec"]["benchmark"]["model"], "plain-model");
        } else {
            assert!(
                output.stdout.is_empty(),
                "must not emit a wrong-value manifest"
            );
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                stderr.contains("would not reproduce this benchmark"),
                "{stderr}"
            );
        }
    }
}

/// `kube validate` is the documented preflight for `kube generate --operator`
/// and `kube profile`, so it must reach their receiver-divergence verdict on
/// the same file: the resolved envelope is emitted verbatim and the operator
/// re-expands it. Resolving and stopping there would report a clean pass for a
/// document every submission path refuses.
#[test]
fn validate_refuses_reference_text_that_the_operator_would_change() {
    let directory = tempfile::tempdir().unwrap();
    let config = directory
        .path()
        .canonicalize()
        .unwrap()
        .join("validate-cr.yaml");
    for (body, expected_status) in [(RECEIVER_DIVERGENT_CR, 1), (RECEIVER_STABLE_CR, 0)] {
        fs::write(&config, body).unwrap();
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args([
            "kube",
            "validate",
            "--files",
            config.to_str().unwrap(),
            "-o",
            "json",
        ])
        .env_remove("AIPERF_TEST_OUTER_MODEL")
        .env_remove("AIPERF_TEST_INNER_MODEL")
        .env_remove("PYTHONPATH")
        .env_remove("AIPERF_PYTHON")
        .output()
        .unwrap();
        assert_eq!(output.status.code(), Some(expected_status), "{output:?}");
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        if expected_status == 0 {
            assert_eq!(report[0]["passed"], true, "{report}");
        } else {
            assert_eq!(report[0]["passed"], false, "{report}");
            let errors = report[0]["errors"].to_string();
            assert!(
                errors.contains("would not reproduce this benchmark"),
                "the refusal must name the receiver divergence: {errors}"
            );
        }
    }
}

/// The sweep emit arm resolves the envelope and then writes it into the
/// AIPerfSweep verbatim; the operator materializes every coordinate from it
/// and expands references once more. A resolved value that still reads as a
/// reference must refuse there too, not silently change the sweep.
#[test]
fn verbatim_sweep_emission_refuses_reference_text_that_the_receiver_would_change() {
    let directory = tempfile::tempdir().unwrap();
    let config = directory
        .path()
        .canonicalize()
        .unwrap()
        .join("verbatim-sweep.yaml");
    let body = |model: &str| {
        format!(
            "schemaVersion: '2.0'\nbenchmark:\n  model: {model}\n  endpoint: {{url: http://llm.example.test:8000}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\nsweep:\n  type: grid\n  parameters: {{phases.profiling.concurrency: [1, 2]}}\n"
        )
    };
    for (model, expected_status) in [
        (
            "${AIPERF_TEST_OUTER_MODEL:literal-${AIPERF_TEST_INNER_MODEL:fallback}}",
            1,
        ),
        ("plain-model", 0),
    ] {
        fs::write(&config, body(model)).unwrap();
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args([
            "kube",
            "sweep",
            "--config",
            config.to_str().unwrap(),
            "--manifest-dry-run",
            "-n",
            "bench-ns",
        ])
        .env_remove("AIPERF_TEST_OUTER_MODEL")
        .env_remove("AIPERF_TEST_INNER_MODEL")
        .env_remove("PYTHONPATH")
        .env_remove("AIPERF_PYTHON")
        .output()
        .unwrap();
        assert_eq!(output.status.code(), Some(expected_status), "{output:?}");
        if expected_status == 0 {
            let document: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
            assert_eq!(document["kind"], "AIPerfSweep");
            assert_eq!(document["spec"]["benchmark"]["model"], "plain-model");
        } else {
            assert!(
                output.stdout.is_empty(),
                "must not emit a wrong-value manifest"
            );
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                stderr.contains("would not reproduce this benchmark"),
                "{stderr}"
            );
        }
    }
}

/// The bare sweep config `kube sweep --config` consumes is hoisted and held to
/// the same contract, so `kube validate` must refuse the reference-assembling
/// shape the sweep emit arm refuses rather than reporting it green.
#[test]
fn bare_sweep_validation_refuses_reference_text_that_the_receiver_would_change() {
    let directory = tempfile::tempdir().unwrap();
    let config = directory
        .path()
        .canonicalize()
        .unwrap()
        .join("validate-sweep.yaml");
    let body = |model: &str| {
        format!(
            "schemaVersion: '2.0'\nbenchmark:\n  model: {model}\n  endpoint: {{url: http://llm.example.test:8000}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\nsweep:\n  type: grid\n  parameters: {{phases.profiling.concurrency: [1, 2]}}\n"
        )
    };
    for (model, expected_status) in [
        (
            "${AIPERF_TEST_OUTER_MODEL:literal-${AIPERF_TEST_INNER_MODEL:fallback}}",
            1,
        ),
        ("plain-model", 0),
    ] {
        fs::write(&config, body(model)).unwrap();
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args([
            "kube",
            "validate",
            "--files",
            config.to_str().unwrap(),
            "-o",
            "json",
        ])
        .env_remove("AIPERF_TEST_OUTER_MODEL")
        .env_remove("AIPERF_TEST_INNER_MODEL")
        .env_remove("PYTHONPATH")
        .env_remove("AIPERF_PYTHON")
        .output()
        .unwrap();
        assert_eq!(output.status.code(), Some(expected_status), "{output:?}");
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        if expected_status == 0 {
            assert_eq!(report[0]["passed"], true, "{report}");
        } else {
            assert_eq!(report[0]["passed"], false, "{report}");
            assert!(
                report[0]["errors"]
                    .to_string()
                    .contains("would not reproduce this benchmark"),
                "{report}"
            );
        }
    }
}

/// Generate job arm: `kube generate --operator` on a
/// plain single-run config without `--name` emits the fixed
/// `aiperf-benchmark` (the oracle falls back to `generate_benchmark_name(config)`).
#[test]
fn generate_operator_unnamed_job_arm_uses_the_fixed_default_name_without_python() {
    let directory = tempfile::tempdir().expect("create generate unnamed-job fixture");
    let config = directory.path().join("gen-unnamed-job.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: Qwen/Qwen3-0.6B
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
"#,
    )
    .expect("write generate unnamed-job fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_yaml::from_slice(&output.stdout).expect("generate output is a YAML CR");
    assert_eq!(
        document.get("kind").and_then(|v| v.as_str()),
        Some("AIPerfJob")
    );
    assert_eq!(
        document["metadata"]["name"], "aiperf-benchmark",
        "the unnamed generate job arm keeps the fixed default name \
         (the oracle derives `qwen3-0-6b-chat-concurrency` here)"
    );
}

/// Generate sweep arm: `kube generate --operator` on a
/// sweep config without `--name` emits the fixed `aiperf-sweep`. The oracle
/// calls `generate_benchmark_name(config)` WITHOUT the
/// suffix for BOTH arms (verified at the pin: no call site passes `suffix`),
/// so the oracle's sweep-config default is the same derived
/// `qwen3-0-6b-chat-concurrency` as the job arm — only the kind differs.
#[test]
fn generate_operator_unnamed_sweep_arm_uses_the_fixed_sweep_default_without_python() {
    let directory = tempfile::tempdir().expect("create generate unnamed-sweep fixture");
    let config = directory.path().join("gen-unnamed-sweep.yaml");
    fs::write(
        &config,
        r#"schemaVersion: "2.0"
benchmark:
  model: Qwen/Qwen3-0.6B
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 1, concurrency: 1}
sweep: {type: grid, parameters: {phases.profiling.concurrency: [1, 2]}}
"#,
    )
    .expect("write generate unnamed-sweep fixture");
    let output = output_without_python(&[
        "kube",
        "generate",
        "--operator",
        "--config",
        &config.to_string_lossy(),
        "--image",
        "aiperf:test",
        "-n",
        "bench-ns",
    ]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_yaml::from_slice(&output.stdout).expect("generate output is a YAML CR");
    assert_eq!(
        document.get("kind").and_then(|v| v.as_str()),
        Some("AIPerfSweep")
    );
    assert_eq!(
        document["metadata"]["name"], "aiperf-sweep",
        "the unnamed generate sweep arm keeps the fixed default name \
         (the oracle derives `qwen3-0-6b-chat-concurrency` here — the helper's \
         `suffix` parameter is unused by `kube generate` at the pin)"
    );
}
