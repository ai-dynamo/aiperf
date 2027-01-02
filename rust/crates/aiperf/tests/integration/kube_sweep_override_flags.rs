// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf kube sweep` sweep-flag routing over hoisted `sweep:`/`multiRun:`
//! blocks.
//!
//! The accepted source (`ai-dynamo/aiperf` at `4de8f1b2`) hoists the file's
//! `sweep:`/`multiRun:` blocks out before the shared resolver runs, so flags
//! that adjust them are deferred and applied after the blocks are merged
//! back:
//!
//! - `--parameter-sweep-mode/-same-seed/-cooldown-seconds` write
//!   `iterationOrder`/`sameSeed`/`cooldownSeconds` on the hoisted sweep;
//! - `--convergence-stat/-mode/-threshold` refine the hoisted
//!   `multiRun.convergence` block (the metric path keeps its landed mapping);
//! - sweep-defining flags (`--search-recipe`, `--search-space`,
//!   `--sweep-type`, `--variant`/`--sweep-variant`) refuse a file `sweep:`.
//!
//! The fixtures are the override-matrix inputs. Every case renders the
//! manifest preview, so no cluster is contacted.

use std::fs;
use std::process::{Command, Output};

const STATIC_GRID: &str = include_str!("../fixtures/kube/sweep_override_flags/static-grid.yaml");
const ADAPTIVE: &str = include_str!("../fixtures/kube/sweep_override_flags/adaptive.yaml");
const MULTIRUN_ONLY: &str =
    include_str!("../fixtures/kube/sweep_override_flags/multirun-only.yaml");
const CONVERGENCE: &str = include_str!("../fixtures/kube/sweep_override_flags/convergence.yaml");
const CONVERGENCE_LAX: &str =
    include_str!("../fixtures/kube/sweep_override_flags/convergence-lax.yaml");
const INVALID_TRANSPORT: &str =
    include_str!("../fixtures/kube/sweep_override_flags/invalid-transport.yaml");

fn aiperf(args: &[&str]) -> Output {
    aiperf_with_env(args, &[])
}

/// [`aiperf`] with exactly `env` set: the ambient environment is cleared, so
/// an exported `AIPERF_*` overlay on the test host cannot flip the
/// overlay-sensitive renders (or their control legs) in this file.
fn aiperf_with_env(args: &[&str], env: &[(&str, &str)]) -> Output {
    let empty_path = tempfile::tempdir().expect("create empty PATH directory");
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args(args)
        .env_clear()
        .env("PATH", empty_path.path());
    for (key, value) in env {
        command.env(key, value);
    }
    command.output().expect("run native aiperf binary")
}

fn run_sweep(fixture: &str, extra: &[&str]) -> Output {
    run_sweep_with_env(fixture, extra, &[])
}

/// [`run_sweep`] with extra `AIPERF_*` variables set for the aiperf process
/// itself (the Config-v2 environment overlay cases need them).
fn run_sweep_with_env(fixture: &str, extra: &[&str], env: &[(&str, &str)]) -> Output {
    let directory = tempfile::tempdir().expect("create sweep fixture directory");
    let path = directory.path().join("sweep.yaml");
    fs::write(&path, fixture).expect("write sweep fixture");
    let mut args = vec![
        "kube".to_owned(),
        "sweep".to_owned(),
        "--manifest-dry-run".to_owned(),
        "--config".to_owned(),
        path.to_string_lossy().into_owned(),
        "--name".to_owned(),
        "override-flags".to_owned(),
        "--image".to_owned(),
        "registry.example/aiperf:latest".to_owned(),
        "-n".to_owned(),
        "bench-ns".to_owned(),
    ];
    args.extend(extra.iter().map(|flag| (*flag).to_owned()));
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    aiperf_with_env(&refs, env)
}

fn rendered(output: &Output) -> serde_json::Value {
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("sweep manifest preview JSON")
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn parameter_sweep_flags_land_on_the_hoisted_sweep_block() {
    let output = run_sweep(
        STATIC_GRID,
        &[
            "--parameter-sweep-mode",
            "independent",
            "--parameter-sweep-same-seed",
            "--parameter-sweep-cooldown-seconds",
            "4.5",
        ],
    );
    let document = rendered(&output);
    let sweep = &document["spec"]["sweep"];
    assert_eq!(sweep["iterationOrder"], "independent");
    assert_eq!(sweep["sameSeed"], true);
    assert_eq!(sweep["cooldownSeconds"], 4.5);
    assert_eq!(
        sweep["parameters"]["phases.profiling.concurrency"],
        serde_json::json!([1, 2])
    );

    // The negation authors `false`; omitting the flag authors nothing.
    let output = run_sweep(STATIC_GRID, &["--no-parameter-sweep-same-seed"]);
    let document = rendered(&output);
    assert_eq!(document["spec"]["sweep"]["sameSeed"], false);

    let output = run_sweep(STATIC_GRID, &[]);
    let document = rendered(&output);
    assert!(document["spec"]["sweep"].get("iterationOrder").is_none());
    assert!(document["spec"]["sweep"].get("sameSeed").is_none());
    assert!(document["spec"]["sweep"].get("cooldownSeconds").is_none());

    // CLI precedence over snake_case aliases authored in the file: both
    // spellings cannot survive, and the sampling reader prefers snake_case.
    let snake = STATIC_GRID.replace(
        "  type: grid\n",
        "  type: grid\n  iteration_order: repeated\n  same_seed: false\n  cooldown_seconds: 9\n",
    );
    let output = run_sweep(
        &snake,
        &[
            "--parameter-sweep-mode",
            "independent",
            "--parameter-sweep-same-seed",
            "--parameter-sweep-cooldown-seconds",
            "4.5",
        ],
    );
    let document = rendered(&output);
    let sweep = &document["spec"]["sweep"];
    assert_eq!(sweep["iterationOrder"], "independent");
    assert_eq!(sweep["sameSeed"], true);
    assert_eq!(sweep["cooldownSeconds"], 4.5);
    assert!(sweep.get("iteration_order").is_none());
    assert!(sweep.get("same_seed").is_none());
    assert!(sweep.get("cooldown_seconds").is_none());
}

#[test]
fn convergence_details_refine_the_hoisted_multirun_block() {
    let output = run_sweep(
        CONVERGENCE,
        &[
            "--convergence-stat",
            "p95",
            "--convergence-mode",
            "cv",
            "--convergence-threshold",
            "0.02",
        ],
    );
    let document = rendered(&output);
    let convergence = &document["spec"]["multiRun"]["convergence"];
    assert_eq!(convergence["metric"], "time_to_first_token");
    assert_eq!(convergence["minRuns"], 2);
    assert_eq!(convergence["stat"], "p95");
    assert_eq!(convergence["mode"], "cv");
    assert_eq!(convergence["threshold"], 0.02);

    // The file's own detail values survive when the flags are absent.
    let output = run_sweep(CONVERGENCE, &[]);
    let document = rendered(&output);
    let convergence = &document["spec"]["multiRun"]["convergence"];
    assert_eq!(convergence["stat"], "p99");
    assert_eq!(convergence["mode"], "ci_width");
    assert_eq!(convergence["threshold"], 0.05);
}

#[test]
fn lax_convergence_spellings_are_canonicalized_in_the_emitted_cr() {
    // The authored spelling is oracle-lax; the sweep CR declares literal
    // lowercase enums, so the projection has to write the canonical member or
    // admission would refuse the manifest.
    let output = run_sweep(CONVERGENCE_LAX, &[]);
    let document = rendered(&output);
    let convergence = &document["spec"]["multiRun"]["convergence"];
    assert_eq!(convergence["stat"], "p50");
    assert_eq!(convergence["mode"], "ci_width");
    assert_eq!(convergence["metric"], "time_to_first_token");
    assert_eq!(convergence["minRuns"], 2);
    assert_eq!(convergence["threshold"], 0.05);
}

#[test]
fn landed_metric_path_keeps_its_trials_cooldown_and_threshold_mapping() {
    let output = run_sweep(
        MULTIRUN_ONLY,
        &[
            "--trials",
            "4",
            "--cooldown",
            "30",
            "--min-runs",
            "2",
            "--max-runs",
            "6",
            "--convergence-metric",
            "ttft",
            "--convergence-stat",
            "p99",
            "--convergence-mode",
            "cv",
            "--convergence-threshold",
            "0.01",
        ],
    );
    let document = rendered(&output);
    let multi_run = &document["spec"]["multiRun"];
    // --max-runs is the hard cap once convergence is configured.
    assert_eq!(multi_run["numRuns"], 6);
    assert_eq!(multi_run["cooldownSeconds"], 30.0);
    let convergence = &multi_run["convergence"];
    assert_eq!(convergence["metric"], "ttft");
    assert_eq!(convergence["minRuns"], 2);
    assert_eq!(convergence["stat"], "p99");
    assert_eq!(convergence["mode"], "cv");
    assert_eq!(convergence["threshold"], 0.01);
}

#[test]
fn sweep_defining_flags_refuse_a_file_sweep_block() {
    for flags in [
        vec!["--search-recipe", "pareto-sweep"],
        vec!["--search-space", "phases.profiling.concurrency:1,8:int"],
        vec!["--sweep-type", "zip"],
        vec!["--variant", "a:concurrency=2"],
        vec!["--sweep-variant", "a:concurrency=2"],
    ] {
        let output = run_sweep(STATIC_GRID, &flags);
        assert_eq!(
            output.status.code(),
            Some(1),
            "{flags:?}: stderr: {}",
            stderr(&output)
        );
        assert!(output.stdout.is_empty(), "{flags:?}");
        let message = stderr(&output);
        assert!(
            message.contains(
                "Sweep-defining flags cannot be combined with the file's sweep: block under \
                 `aiperf kube sweep`:"
            ),
            "{flags:?}: {message}"
        );
    }
}

#[test]
fn sweep_defining_flags_without_a_file_sweep_are_refused() {
    for flags in [
        vec!["--search-recipe", "pareto-sweep"],
        vec!["--search-space", "phases.profiling.concurrency:1,8:int"],
        vec!["--sweep-type", "zip"],
        vec!["--variant", "a:concurrency=2"],
        vec!["--sweep-variant", "a:concurrency=2"],
    ] {
        let output = run_sweep(MULTIRUN_ONLY, &flags);
        assert_eq!(
            output.status.code(),
            Some(1),
            "{flags:?}: stderr: {}",
            stderr(&output)
        );
        assert!(output.stdout.is_empty(), "{flags:?}");
        let message = stderr(&output);
        assert!(
            message.contains(
                "Sweep-defining flags require a sweep: block in the config file under \
                 `aiperf kube sweep`:"
            ),
            "{flags:?}: {message}"
        );
    }

    // No defining flag: the multiRun-only file keeps its landed one-cell
    // scenario synthesis.
    let output = run_sweep(MULTIRUN_ONLY, &[]);
    let document = rendered(&output);
    assert_eq!(document["spec"]["sweep"]["type"], "scenarios");
    assert_eq!(document["spec"]["sweep"]["runs"][0]["name"], "base");
    assert_eq!(document["spec"]["multiRun"]["numRuns"], 2);
}

#[test]
fn parameter_sweep_without_a_sweep_suggests_only_a_file_sweep_block() {
    let output = run_sweep(MULTIRUN_ONLY, &["--parameter-sweep-mode", "independent"]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(output.stdout.is_empty());
    let message = stderr(&output);
    assert!(
        message.contains(
            "--parameter-sweep-mode configures a sweep, but neither the config file nor the \
             command line declares one. Add a sweep: block to the config file."
        ),
        "{message}"
    );
    for unsupported in ["list-valued flags", "--variant", "--search-recipe"] {
        assert!(
            !message.contains(unsupported),
            "unsupported remediation `{unsupported}` in: {message}"
        );
    }
}

#[test]
fn sweep_help_does_not_promise_a_magic_list_topology_path() {
    let output = aiperf(&["kube", "sweep", "--help"]);
    assert_eq!(output.status.code(), Some(0), "stderr: {}", stderr(&output));
    let help = String::from_utf8(output.stdout).expect("sweep help is UTF-8");
    let normalized = help.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        normalized.contains(
            "does not support magic-list topology selection and rejects this defining override"
        ),
        "{normalized}"
    );
    assert!(
        normalized.contains(
            "declare the sweep and its topology in the config file's `sweep:` block instead"
        ),
        "{normalized}"
    );
    assert!(
        !normalized.contains("Ignored when only one magic-list flag is set"),
        "stale topology help: {normalized}"
    );
}

#[test]
fn adaptive_sweep_refuses_parameter_sweep_cooldown_with_a_cooldown_remedy() {
    let output = run_sweep(ADAPTIVE, &["--parameter-sweep-cooldown-seconds", "5"]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(output.stdout.is_empty());
    let message = stderr(&output);
    assert!(
        message.contains(
            "--parameter-sweep-cooldown-seconds does not apply to a sweep of type \
             adaptive_search"
        ),
        "{message}"
    );
    assert!(
        message.contains("use --cooldown for the adaptive multiRun cooldown"),
        "{message}"
    );
}

#[test]
fn fixed_credential_url_variables_are_refused_before_origin_access() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let address = listener.local_addr().unwrap();
    for fixture in [ADAPTIVE, STATIC_GRID] {
        let mut authoring: serde_json::Value = serde_yaml::from_str(fixture).unwrap();
        authoring["variables"] = serde_json::json!({"corpus": format!("http://{address}/data.jsonl?X-Amz-Signature=variable-secret-canary")});
        authoring["benchmark"]["dataset"] = serde_json::json!({
            "type": "file", "path": "{{ corpus }}", "format": "single_turn", "sampling": "sequential"
        });
        let output = run_sweep(
            &serde_yaml::to_string(&authoring).unwrap(),
            &[
                "--env-from-secrets",
                "AIPERF_INJECTED_DATASET_URLS=dataset-urls/urls",
            ],
        );
        assert!(!output.status.success());
        assert!(output.stdout.is_empty(), "no unsafe CR may be emitted");
        let diagnostic = stderr(&output);
        assert!(
            diagnostic.contains("sweep variables cannot carry credentials"),
            "{diagnostic}"
        );
        assert!(!diagnostic.contains("variable-secret-canary"));
        assert!(
            matches!(listener.accept(), Err(error) if error.kind() == std::io::ErrorKind::WouldBlock)
        );
    }
}

#[test]
fn sensitive_retained_variable_names_refuse_numeric_and_boolean_values() {
    for fixture in [ADAPTIVE, STATIC_GRID] {
        for value in [serde_json::json!(12345), serde_json::json!(true)] {
            let mut authoring: serde_json::Value = serde_yaml::from_str(fixture).unwrap();
            authoring["variables"] = serde_json::json!({"db_password": value});
            let output = run_sweep(&serde_yaml::to_string(&authoring).unwrap(), &[]);
            assert!(!output.status.success());
            assert!(output.stdout.is_empty());
            let diagnostic = stderr(&output);
            assert!(
                diagnostic.contains("sweep variables cannot carry credentials"),
                "{diagnostic}"
            );
            assert!(!diagnostic.contains("12345"));
        }
    }
    let mut authoring: serde_json::Value = serde_yaml::from_str(ADAPTIVE).unwrap();
    authoring["sweep"]["search_space"] = serde_json::json!([
        {"path": "variables.db_password", "lo": 12345, "hi": 12346, "kind": "int"}
    ]);
    let output = run_sweep(&serde_yaml::to_string(&authoring).unwrap(), &[]);
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    let diagnostic = stderr(&output);
    assert!(
        diagnostic.contains("adaptive sweep dimensions cannot carry credentials"),
        "{diagnostic}"
    );
    assert!(!diagnostic.contains("12345"));
}

#[test]
fn adaptive_file_sweep_level_cooldown_warns_and_preserves_the_cluster_search() {
    let output = run_sweep(ADAPTIVE, &[]);
    let document = rendered(&output);
    assert_eq!(document["kind"], "AIPerfSweep");
    assert_eq!(document["spec"]["sweep"]["type"], "adaptive_search");
    assert!(document["spec"].get("datasetPins").is_none());
    let message = stderr(&output);
    assert!(
        message.contains(
            "WARNING: the adaptive sweep ignores sweep-level cooldownSeconds; the adaptive \
             controller reads multiRun.cooldownSeconds"
        ),
        "{message}"
    );
    assert!(!message.contains("require the native planner"), "{message}");
}

#[test]
fn adaptive_file_iteration_order_is_refused_before_any_warning() {
    let mut authoring: serde_json::Value = serde_yaml::from_str(ADAPTIVE).unwrap();
    authoring["sweep"]["iterationOrder"] = serde_json::json!("independent");
    let output = run_sweep(&serde_yaml::to_string(&authoring).unwrap(), &[]);
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    let message = stderr(&output);
    assert!(
        message.contains("adaptive_search unknown field"),
        "{message}"
    );
    assert!(message.contains("iterationOrder"), "{message}");
    assert!(
        !message.contains("WARNING: the adaptive sweep"),
        "{message}"
    );
}

#[test]
fn adaptive_distribution_convergence_does_not_inject_static_iteration_order() {
    let mut authoring: serde_json::Value = serde_yaml::from_str(ADAPTIVE).unwrap();
    authoring["multiRun"] = serde_json::json!({"numRuns":3,"cooldownSeconds":0,"convergence":{
        "mode":"distribution","metric":"output_token_count","stat":"avg","minRuns":2,"threshold":0.05,
    }});
    let output = run_sweep(&serde_yaml::to_string(&authoring).unwrap(), &[]);
    let document = rendered(&output);
    assert_eq!(document["spec"]["multiRun"], authoring["multiRun"]);
    assert!(document["spec"]["sweep"].get("iterationOrder").is_none());
    assert!(!stderr(&output).contains("rerouting to iterationOrder"));
    let replay = run_sweep(&serde_yaml::to_string(&document).unwrap(), &[]);
    assert_eq!(
        rendered(&replay)["spec"]["multiRun"],
        document["spec"]["multiRun"]
    );
}

#[test]
fn adaptive_environment_overlay_reproduces_the_base_without_materialized_coordinates() {
    let output = run_sweep_with_env(ADAPTIVE, &[], &[("AIPERF_ENDPOINT__STREAMING", "false")]);
    let document = rendered(&output);
    assert_eq!(
        document["spec"]["benchmark"]["endpoint"]["streaming"],
        false
    );
    assert_eq!(document["spec"]["sweep"]["type"], "adaptive_search");
    assert!(document["spec"].get("datasetPins").is_none());
}

#[test]
fn adaptive_base_and_overlay_share_lax_multi_run_normalization() {
    let fixture = format!("{ADAPTIVE}\nmulti_run:\n  num_runs: '2'\n");
    let output = run_sweep_with_env(&fixture, &[], &[("AIPERF_ENDPOINT__STREAMING", "false")]);
    let document = rendered(&output);
    assert_eq!(document["spec"]["multiRun"]["numRuns"], 2);
    assert_eq!(
        document["spec"]["benchmark"]["endpoint"]["streaming"],
        false
    );
    assert!(document["spec"].get("multi_run").is_none());
}

#[test]
fn malformed_sweep_errors_keep_the_config_v2_benchmark_context() {
    let mut fixture: serde_json::Value = serde_yaml::from_str(ADAPTIVE).unwrap();
    fixture["sweep"]["unknown_search_field"] = serde_json::json!(true);
    let output = run_sweep(&serde_yaml::to_string(&fixture).unwrap(), &[]);
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    assert!(
        stderr(&output).contains("invalid Config-v2 sweep benchmark:"),
        "{}",
        stderr(&output)
    );
}

#[test]
fn adaptive_environment_overlay_cannot_replace_a_search_dimension() {
    let mut authoring: serde_json::Value = serde_yaml::from_str(ADAPTIVE).unwrap();
    authoring["sweep"]["search_space"][0] = serde_json::json!({
        "path": "endpoint.wait_for_model_timeout", "lo": 1, "hi": 16, "kind": "int"
    });
    let fixture = serde_yaml::to_string(&authoring).unwrap();
    rendered(&run_sweep(&fixture, &[]));
    let refused = run_sweep_with_env(
        &fixture,
        &[],
        &[("AIPERF_ENDPOINT__WAIT_FOR_MODEL_TIMEOUT", "2")],
    );
    assert!(!refused.status.success());
    assert!(refused.stdout.is_empty());
    assert!(
        stderr(&refused).contains("endpoint.wait_for_model_timeout"),
        "{}",
        stderr(&refused)
    );
}

#[test]
fn adaptive_stream_only_preview_has_no_finite_dataset_carrier() {
    let root = tempfile::tempdir().unwrap();
    for spelling in ["dataset_streams", "datasetStreams"] {
        let mut authoring: serde_json::Value = serde_yaml::from_str(include_str!(
            "../../fixtures/dry_run/streaming/local_finite_conversation.yaml"
        ))
        .unwrap();
        let adaptive: serde_json::Value = serde_yaml::from_str(ADAPTIVE).unwrap();
        authoring["sweep"] = adaptive["sweep"].clone();
        authoring["benchmark"]["tokenizer"] = serde_json::json!({"name": "builtin"});
        authoring["benchmark"]["artifacts"]["dir"] =
            serde_json::json!(root.path().join("artifacts"));
        authoring["benchmark"]["dataset_streams"]["items"][0]["source"]["config"]["root"] =
            serde_json::json!(root.path());
        if spelling == "datasetStreams" {
            let streams = authoring["benchmark"]
                .as_object_mut()
                .unwrap()
                .remove("dataset_streams")
                .unwrap();
            authoring["benchmark"]["datasetStreams"] = streams;
        }
        let document = rendered(&run_sweep(&serde_yaml::to_string(&authoring).unwrap(), &[]));
        let benchmark = &document["spec"]["benchmark"];
        assert!(benchmark.get("datasetStreams").is_some(), "{benchmark}");
        assert!(benchmark.get("dataset").is_none() && benchmark.get("datasets").is_none());
        assert!(document["spec"].get("datasetPins").is_none());
    }
}

#[cfg(feature = "remote-datasets")]
#[test]
fn adaptive_templated_remote_dataset_pin_round_trips_and_refuses_changed_bytes() {
    use std::io::{Read as _, Write as _};
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    struct Origin {
        address: std::net::SocketAddr,
        changed: Arc<AtomicBool>,
        thread: Option<std::thread::JoinHandle<()>>,
    }
    impl Drop for Origin {
        fn drop(&mut self) {
            if let Ok(mut stream) = std::net::TcpStream::connect(self.address) {
                let _ = stream.write_all(b"GET /stop HTTP/1.1\r\nHost: localhost\r\n\r\n");
            }
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
        }
    }
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let changed = Arc::new(AtomicBool::new(false));
    let server_changed = changed.clone();
    let mut origin = Origin {
        address,
        changed,
        thread: None,
    };
    origin.thread = Some(std::thread::spawn(move || {
        for connection in listener.incoming() {
            let mut stream = connection.unwrap();
            stream
                .set_read_timeout(Some(std::time::Duration::from_secs(10)))
                .unwrap();
            let mut buffer = [0; 8192];
            let mut count = 0;
            while !buffer[..count].windows(4).any(|bytes| bytes == b"\r\n\r\n") {
                let read = stream.read(&mut buffer[count..]).unwrap();
                if read == 0 {
                    break;
                }
                count += read;
                assert!(count < buffer.len());
            }
            let request = String::from_utf8_lossy(&buffer[..count]);
            if request.starts_with("GET /stop ") {
                break;
            }
            let changed = server_changed.load(Ordering::SeqCst);
            let body = if request.contains(".aiperf.json") {
                "{\"aiperf_manifest_version\":1,\"format\":\"single_turn\",\"block_size\":128}"
            } else if changed {
                "{\"text\":\"changed bytes\"}\n"
            } else {
                "{\"text\":\"original bytes\"}\n"
            };
            let etag = if changed { "v2" } else { "v1" };
            let head = request.starts_with("HEAD ");
            let _ = write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nContent-Type: application/json\r\nETag: \"{etag}\"\r\nConnection: close\r\n\r\n{}",
                body.len(),
                if head { "" } else { body }
            );
        }
    }));
    let mut authoring: serde_json::Value = serde_yaml::from_str(ADAPTIVE).unwrap();
    authoring["variables"] = serde_json::json!({"corpus": format!("http://{address}/data.jsonl"), "loader": "single_turn", "unrelated": "retained"});
    authoring["benchmark"]["dataset"] = serde_json::json!({
        "type": "file", "path": "{{ corpus }}", "format": "{{ loader }}", "sampling": "sequential"
    });
    authoring["benchmark"]["tokenizer"] = serde_json::json!({"name": "builtin"});
    let host_cache = tempfile::tempdir().unwrap();
    let output = run_sweep_with_env(
        &serde_yaml::to_string(&authoring).unwrap(),
        &[],
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                host_cache.path().to_str().unwrap(),
            ),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    let document = rendered(&output);
    assert!(document["spec"].get("datasetPins").is_none());
    let dataset = &document["spec"]["benchmark"]["dataset"];
    let path = dataset["path"].as_str().unwrap();
    assert!(path.contains("#sha256="), "{dataset}");
    assert_eq!(dataset["format"], "single_turn");
    assert!(dataset.get("block_size").is_none() && dataset.get("blockSize").is_none());
    assert_eq!(document["spec"]["variables"]["unrelated"], "retained");
    assert_eq!(document["spec"]["sweep"]["type"], "adaptive_search");
    let child_authoring = serde_json::json!({
        "schemaVersion": document["spec"]["schemaVersion"],
        "benchmark": document["spec"]["benchmark"],
        "sweep": document["spec"]["sweep"],
        "variables": document["spec"]["variables"],
    });
    let request =
        aiperf_workloads::resolve::config::materialize::materialize_config_v2_dynamic_suggestion(
            &serde_yaml::to_string(&child_authoring).unwrap(),
            &std::collections::BTreeMap::from([(
                "phases.profiling.concurrency".to_owned(),
                serde_json::json!(2),
            )]),
            false,
            None,
            None,
        )
        .expect("emitted adaptive child materializes");
    let aiperf_core::config::model::dataset::Dataset::File(file) =
        &request.run.cfg.datasets.as_ref().unwrap()[0]
    else {
        panic!("file dataset")
    };
    assert_eq!(file.path.as_deref(), Some(path));
    origin.changed.store(true, Ordering::SeqCst);
    // A fresh consumer cache must acquire bytes and enforce the carried pin,
    // rather than accidentally accepting the submitter's old cached body.
    let consumer_cache = tempfile::tempdir().unwrap();
    let error = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(
            aiperf_workloads::dataset::remote::resolve_input_file_with_constraints(
                file.path.as_deref().unwrap(),
                file.format.as_deref(),
                aiperf_workloads::dataset::remote::ResolveConstraints {
                    cache_root: Some(consumer_cache.path()),
                    ambient_netrc: false,
                    ..Default::default()
                },
            ),
        )
        .expect_err("changed origin bytes must fail the child's carried pin");
    let diagnostic = error.to_string().to_lowercase();
    assert!(
        diagnostic.contains("sha256") || diagnostic.contains("sha-256"),
        "{diagnostic}"
    );
}

/// The in-cluster planner renders dataset templates once from the base run, so
/// a templated remote path is refused when the search varies a variable, before
/// any origin request. A literal path with the same search is accepted and
/// previewed with that path.
#[cfg(feature = "remote-datasets")]
#[test]
fn adaptive_templated_remote_path_is_refused_when_the_search_varies_a_variable() {
    let mut authoring: serde_json::Value = serde_yaml::from_str(ADAPTIVE).unwrap();
    authoring["sweep"]
        .as_object_mut()
        .unwrap()
        .remove("cooldownSeconds");
    authoring["sweep"]["search_space"] = serde_json::json!([
        {"path": "concurrency", "lo": 1, "hi": 16, "kind": "int"},
        {"path": "variables.shard", "lo": 1, "hi": 4, "kind": "int"}
    ]);
    authoring["variables"] = serde_json::json!({"shard": 1});
    authoring["benchmark"]["tokenizer"] = serde_json::json!({"name": "builtin"});
    let refusal = "a searched variable cannot change this source";
    // A private cache, so neither case can stop at the ambient cache location.
    let cache = tempfile::tempdir().unwrap();
    let cache_dir = cache.path().to_str().unwrap();
    let run = |authoring: &serde_json::Value, path: &str| {
        let mut authoring = authoring.clone();
        authoring["benchmark"]["dataset"] = serde_json::json!({
            "type": "file", "path": path, "format": "single_turn", "sampling": "sequential"
        });
        run_sweep_with_env(
            &serde_yaml::to_string(&authoring).unwrap(),
            &[],
            &[
                ("NO_PROXY", "127.0.0.1,localhost"),
                ("no_proxy", "127.0.0.1,localhost"),
                ("AIPERF_DATASET_REMOTE_CACHE_DIR", cache_dir),
            ],
        )
    };

    let templated = run(&authoring, "http://127.0.0.1:9/shard-{{ shard }}.jsonl");
    assert!(!templated.status.success());
    let message = stderr(&templated);
    assert!(message.contains(refusal), "{message}");
    assert!(message.contains("variables.shard"), "{message}");

    // The control must be accepted outright, so an earlier failure that merely
    // omits the refusal cannot satisfy it.
    let literal_path = "http://127.0.0.1:9/shard-1.jsonl";
    let preview = rendered(&run(&authoring, literal_path));
    assert!(
        preview.to_string().contains(literal_path),
        "the preview carries the literal source: {preview}"
    );
}

#[test]
fn adaptive_sweep_refuses_parameter_sweep_ordering_flags() {
    let output = run_sweep(ADAPTIVE, &["--parameter-sweep-mode", "independent"]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(output.stdout.is_empty());
    assert!(
        stderr(&output).contains(
            "--parameter-sweep-mode does not apply to a sweep of type adaptive_search, which \
             chooses its own trial order. Drop it; --cooldown still applies."
        ),
        "{}",
        stderr(&output)
    );
    assert!(
        !stderr(&output).contains("--parameter-sweep-cooldown-seconds still applies"),
        "the adaptive consumer reads multiRun.cooldownSeconds, not sweep.cooldownSeconds: {}",
        stderr(&output)
    );

    let output = run_sweep(
        ADAPTIVE,
        &[
            "--parameter-sweep-mode",
            "independent",
            "--parameter-sweep-same-seed",
        ],
    );
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(
        stderr(&output).contains(
            "--parameter-sweep-mode, --parameter-sweep-same-seed do not apply to a sweep of type \
             adaptive_search"
        ),
        "{}",
        stderr(&output)
    );
}

#[test]
fn convergence_details_without_a_block_are_refused() {
    for (flags, flag) in [
        (vec!["--convergence-stat", "p99"], "--convergence-stat"),
        (vec!["--convergence-mode", "cv"], "--convergence-mode"),
        (
            vec!["--convergence-threshold", "0.01"],
            "--convergence-threshold",
        ),
    ] {
        let output = run_sweep(STATIC_GRID, &flags);
        assert_eq!(
            output.status.code(),
            Some(1),
            "{flag}: stderr: {}",
            stderr(&output)
        );
        assert!(output.stdout.is_empty(), "{flag}");
        let message = stderr(&output);
        assert!(
            message.contains("Sweep flags passed with --config cannot take effect:"),
            "{flag}: {message}"
        );
        assert!(
            message.contains(&format!(
                "{flag} requires --convergence-metric or a multi_run.convergence block in the \
                 config file"
            )),
            "{flag}: {message}"
        );
    }

    // Positive controls: the threshold still takes effect with a file
    // convergence block and with `--convergence-metric`.
    let output = run_sweep(CONVERGENCE, &["--convergence-threshold", "0.02"]);
    let document = rendered(&output);
    assert_eq!(
        document["spec"]["multiRun"]["convergence"]["threshold"],
        0.02
    );
    let output = run_sweep(
        MULTIRUN_ONLY,
        &[
            "--convergence-metric",
            "ttft",
            "--min-runs",
            "2",
            "--convergence-threshold",
            "0.03",
        ],
    );
    let document = rendered(&output);
    assert_eq!(
        document["spec"]["multiRun"]["convergence"]["threshold"],
        0.03
    );
}

#[test]
fn invalid_deferred_values_fail_before_rendering() {
    for (flags, expected) in [
        (
            vec!["--convergence-stat", "std"],
            "--convergence-stat must be one of avg, p50, p90, p95, p99, min, max",
        ),
        (
            vec!["--convergence-stat", "p10"],
            "--convergence-stat must be one of avg, p50, p90, p95, p99, min, max",
        ),
        (
            vec!["--convergence-mode", "bogus"],
            "--convergence-mode must be ci_width, cv, or distribution",
        ),
        (
            vec!["--parameter-sweep-mode", "bogus"],
            "--parameter-sweep-mode must be repeated or independent",
        ),
        (
            vec!["--parameter-sweep-cooldown-seconds", "NaN"],
            "--parameter-sweep-cooldown-seconds must be finite and within the supported duration range [0, 9223372036.854775807] seconds (got NaN)",
        ),
        (
            vec!["--parameter-sweep-cooldown-seconds=-1"],
            "--parameter-sweep-cooldown-seconds must be finite and within the supported duration range [0, 9223372036.854775807] seconds (got -1.0)",
        ),
        (
            // The upper bound is the duration ceiling, not merely
            // non-negative: `aiperf profile` refuses this same value, and the
            // surfaces must not disagree.
            vec!["--parameter-sweep-cooldown-seconds", "1e300"],
            "--parameter-sweep-cooldown-seconds must be finite and within the supported duration range [0, 9223372036.854775807] seconds (got 1e300)",
        ),
    ] {
        let output = run_sweep(CONVERGENCE, &flags);
        assert_eq!(
            output.status.code(),
            Some(2),
            "{flags:?}: stderr: {}",
            stderr(&output)
        );
        assert!(output.stdout.is_empty(), "{flags:?}");
        assert!(
            stderr(&output).contains(expected),
            "{flags:?}: {}",
            stderr(&output)
        );
    }
}

#[test]
fn an_unknown_endpoint_transport_still_fails_closed() {
    let output = run_sweep(INVALID_TRANSPORT, &[]);
    assert!(!output.status.success(), "{}", stderr(&output));
    assert!(output.stdout.is_empty());
    assert!(
        stderr(&output).contains("endpoint.transport"),
        "{}",
        stderr(&output)
    );
}

/// Build a one-axis grid sweep over `phases.profiling.concurrency` with
/// `count` distinct values, so the declared shape alone fixes the variation
/// count the operator's admission budget is measured against.
fn grid_of(count: usize) -> String {
    let values = (1..=count)
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {{url: http://127.0.0.1:9, type: chat, streaming: true}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\nsweep:\n  type: grid\n  parameters:\n    phases.profiling.concurrency: [{values}]\n"
    )
}

/// The authoring surface must refuse the same variation budget the operator's
/// admission validator and the bound sweep controller enforce
/// (`kube::roles::MAX_SWEEP_VARIATIONS`). Before this, `aiperf kube sweep`
/// exited 0 for a 201-variation grid and emitted a CR the control plane
/// denies with `out_of_range: admitted AIPerfSweep exceeds its
/// variation-count budget`, after paying the full coordinate expansion.
#[test]
fn a_sweep_over_the_variation_budget_is_refused_while_authoring() {
    let over = run_sweep(&grid_of(201), &[]);
    assert_eq!(over.status.code(), Some(1), "stderr: {}", stderr(&over));
    assert!(over.stdout.is_empty(), "no manifest for a denied sweep");
    assert!(
        stderr(&over)
            .contains("AIPerfSweep expands to 201 variations, exceeding the 200-variation budget"),
        "{}",
        stderr(&over)
    );
}

/// The boundary itself stays accepted: exactly the budget is still a valid
/// sweep, so the guard refuses only what the control plane refuses.
#[test]
fn a_sweep_at_the_variation_budget_is_still_authored() {
    let at_budget = run_sweep(&grid_of(200), &[]);
    let manifest = rendered(&at_budget);
    assert_eq!(
        manifest["spec"]["sweep"]["parameters"]["phases.profiling.concurrency"]
            .as_array()
            .expect("the grid axis is carried verbatim")
            .len(),
        200
    );
}

/// `--min-runs` is a convergence detail like `--convergence-stat`/`-mode`/
/// `-threshold`, so it must refine a `convergence:` block the file declares.
/// Before this it was read only inside the `--convergence-metric` branch, so
/// `--min-runs` next to a file block was accepted and silently dropped while
/// every sibling detail landed.
#[test]
fn min_runs_refines_a_file_declared_convergence_block() {
    let output = run_sweep(CONVERGENCE, &["--min-runs", "3"]);
    let document = rendered(&output);
    let convergence = &document["spec"]["multiRun"]["convergence"];
    assert_eq!(convergence["minRuns"], 3);
    // The file's own values for the details this flag does not name survive.
    assert_eq!(convergence["stat"], "p99");
    assert_eq!(convergence["mode"], "ci_width");
    assert_eq!(convergence["threshold"], 0.05);
}

/// A convergence detail with no convergence target is refused, not dropped.
/// `--min-runs`/`--max-runs` were the two the companion guard did not name, so
/// they exited 0 with no `multiRun` block at all.
#[test]
fn a_lone_min_runs_or_max_runs_is_refused_instead_of_dropped() {
    for flag in ["--min-runs", "--max-runs"] {
        let output = run_sweep(STATIC_GRID, &[flag, "5"]);
        assert_eq!(
            output.status.code(),
            Some(1),
            "{flag}: stderr: {}",
            stderr(&output)
        );
        assert!(output.stdout.is_empty(), "{flag}: no manifest");
        assert!(
            stderr(&output).contains(&format!(
                "{flag} requires --convergence-metric or a multi_run.convergence block"
            )),
            "{flag}: {}",
            stderr(&output)
        );
    }
}

/// `--cooldown` and `--convergence-threshold` are argv-decided numeric option
/// values, so an out-of-range one is a usage error: exit 2, nothing on stdout.
/// The bounds are the ones the profile surface, the in-process path, and the
/// operator consumer all enforce (`multiRun.cooldownSeconds` finite and within
/// [0, 86400], `multiRun.convergence.threshold` strictly between 0 and 1), so
/// a value refused here would have been refused after publication anyway.
/// Before this they exited 1 from a merge helper, unlike their sibling
/// `--parameter-sweep-cooldown-seconds`, and a negative `--cooldown` was
/// accepted and published.
#[test]
fn out_of_range_adaptive_cooldown_and_threshold_are_usage_errors() {
    for (flags, needle) in [
        (
            vec!["--cooldown", "inf"],
            "--cooldown must be finite and between 0 and 86400",
        ),
        (
            vec!["--cooldown=-1"],
            "--cooldown must be finite and between 0 and 86400",
        ),
        (
            vec!["--cooldown", "86401"],
            "--cooldown must be finite and between 0 and 86400",
        ),
        (
            vec!["--convergence-threshold", "5"],
            "--convergence-threshold must be strictly between 0 and 1",
        ),
        (
            vec!["--convergence-threshold", "0"],
            "--convergence-threshold must be strictly between 0 and 1",
        ),
        (vec!["--trials", "0"], "--trials must be between 1 and 10"),
        (
            vec!["--max-runs", "11"],
            "--max-runs must be between 1 and 10",
        ),
        (vec!["--min-runs", "1"], "--min-runs must be at least 2"),
    ] {
        let output = run_sweep(CONVERGENCE, &flags);
        assert_eq!(
            output.status.code(),
            Some(2),
            "{flags:?}: an out-of-range option value is a usage error; stderr: {}",
            stderr(&output)
        );
        assert!(output.stdout.is_empty(), "{flags:?}: no manifest");
        assert!(
            stderr(&output).contains(needle),
            "{flags:?}: {}",
            stderr(&output)
        );
    }
}

/// The in-range values stay accepted and reach the published manifest.
#[test]
fn in_range_adaptive_cooldown_and_threshold_are_authored() {
    let output = run_sweep(
        CONVERGENCE,
        &["--cooldown", "30", "--convergence-threshold", "0.02"],
    );
    let document = rendered(&output);
    assert_eq!(document["spec"]["multiRun"]["cooldownSeconds"], 30.0);
    assert_eq!(
        document["spec"]["multiRun"]["convergence"]["threshold"],
        0.02
    );
}

/// The cluster has no submitter environment: the operator materializes the
/// sweep CR with environment references isolated and the host-local overlays
/// suppressed, so a non-host-local `AIPERF_*` overlay is never re-applied
/// in-cluster. Left unencoded, the emitted CR — which *is* the
/// `--manifest-dry-run` preview — would carry the document's literal while
/// the run uses the overlaid value. `kube profile`'s encoded path already
/// writes the overlay into the CR; the sweep leaf must agree.
#[test]
fn environment_overlay_is_encoded_into_the_sweep_benchmark() {
    let overlaid = run_sweep_with_env(STATIC_GRID, &[], &[("AIPERF_ENDPOINT__STREAMING", "false")]);
    let document = rendered(&overlaid);
    assert_eq!(
        document["spec"]["benchmark"]["endpoint"]["streaming"],
        serde_json::json!(false),
        "the env-authored streaming value must reach the sweep CR: {document}"
    );
    // Only leaves the overlay changed are written: the seed the document
    // alone resolves (the grouped-run fallback) is not one of them.
    assert!(
        document["spec"].get("randomSeed").is_none(),
        "an unrelated overlay must not stamp the fallback seed into the CR: {document}"
    );
    // Control leg: the same fixture without the overlay keeps its literal, so
    // the assertion above cannot pass on an unconditional rewrite.
    let plain = run_sweep(STATIC_GRID, &[]);
    let document = rendered(&plain);
    assert_eq!(
        document["spec"]["benchmark"]["endpoint"]["streaming"],
        serde_json::json!(true),
        "the authored literal survives when no overlay is set: {document}"
    );
}

/// The seed is an envelope leaf rather than a `benchmark` one, so it needs its
/// own write: `AIPERF_RANDOM_SEED` must reach `spec.randomSeed`, not stay at
/// the document's literal.
#[test]
fn environment_seed_overlay_is_encoded_into_the_sweep_envelope() {
    let output = run_sweep_with_env(STATIC_GRID, &[], &[("AIPERF_RANDOM_SEED", "99")]);
    let document = rendered(&output);
    assert_eq!(
        document["spec"]["randomSeed"],
        serde_json::json!(99),
        "the env-authored seed must reach the sweep CR: {document}"
    );
}

/// `AIPERF_HTTP_SSL_VERIFY` is host-local: the cluster controller never reads
/// it, so encoding it would change the run's TLS verification based on the
/// submitter's shell. It must stay out of the CR.
#[test]
fn host_local_environment_overlay_is_not_encoded_into_the_sweep() {
    let output = run_sweep_with_env(STATIC_GRID, &[], &[("AIPERF_HTTP_SSL_VERIFY", "false")]);
    let document = rendered(&output);
    assert!(
        document["spec"]["benchmark"]["endpoint"]
            .get("sslVerify")
            .is_none(),
        "a host-local overlay must not be encoded into the sweep CR: {document}"
    );
    // A host-local overlay alone never arms the encoder, so the leg above
    // cannot tell whether the encoder itself keeps host-local leaves out.
    // Arm it with a non-host-local overlay beside the host-local one.
    let output = run_sweep_with_env(
        STATIC_GRID,
        &[],
        &[
            ("AIPERF_ENDPOINT__STREAMING", "false"),
            ("AIPERF_HTTP_SSL_VERIFY", "false"),
        ],
    );
    let document = rendered(&output);
    let endpoint = &document["spec"]["benchmark"]["endpoint"];
    assert_eq!(
        endpoint["streaming"],
        serde_json::json!(false),
        "the non-host-local overlay is encoded: {document}"
    );
    assert!(
        endpoint.get("sslVerify").is_none() && endpoint.get("ssl_verify").is_none(),
        "the encoder must not write a host-local overlay into the sweep CR: {document}"
    );
}

/// `kube generate --operator` renders a sweep config through the sweep leaf.
/// A non-host-local `AIPERF_*` overlay is encodable there (the sweep leaf
/// writes it into the emitted benchmark), so it must not trip the "a sweep
/// cannot carry benchmark options" refusal — while a real benchmark flag still
/// must, because the sweep arm has no place to put it.
#[test]
fn generate_operator_renders_a_sweep_with_an_environment_overlay() {
    let directory = tempfile::tempdir().expect("create sweep fixture directory");
    let path = directory.path().join("sweep.yaml");
    fs::write(&path, STATIC_GRID).expect("write sweep fixture");
    let path = path.to_string_lossy().into_owned();
    let base = [
        "kube",
        "generate",
        "--operator",
        "--config",
        path.as_str(),
        "--name",
        "override-flags",
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench-ns",
    ];
    let overlaid = aiperf_with_env(&base, &[("AIPERF_ENDPOINT__STREAMING", "false")]);
    assert_eq!(
        overlaid.status.code(),
        Some(0),
        "an environment overlay must not make a sweep config unrenderable; stderr: {}",
        stderr(&overlaid)
    );
    let document: serde_json::Value =
        serde_yaml::from_slice(&overlaid.stdout).expect("generate sweep CR (YAML)");
    assert_eq!(document["kind"], serde_json::json!("AIPerfSweep"));
    assert_eq!(
        document["spec"]["benchmark"]["endpoint"]["streaming"],
        serde_json::json!(false),
        "the env-authored streaming value must reach the generated sweep CR: {document}"
    );
    // An env-only knob has no document key the sweep CR could carry it in,
    // so it keeps the refusal rather than being dropped silently. The
    // decision reads the environment, not argv, so it is a runtime failure
    // (exit 1) under the documented exit-code policy.
    let env_only = aiperf_with_env(&base, &[("AIPERF_DEV_MODE", "true")]);
    assert_eq!(
        env_only.status.code(),
        Some(1),
        "an env-only knob on a sweep config is refused as a runtime failure; stdout: {}",
        String::from_utf8_lossy(&env_only.stdout)
    );
    assert!(
        stderr(&env_only).contains("AIPERF_DEV_MODE"),
        "the refusal names the variable: {}",
        stderr(&env_only)
    );
    // Control: a benchmark flag the sweep arm cannot carry still refuses.
    let mut refused = base.to_vec();
    refused.extend(["--concurrency", "4"]);
    let refused = aiperf(&refused);
    assert_eq!(
        refused.status.code(),
        Some(2),
        "a benchmark flag on a sweep config stays a usage error; stderr: {}",
        stderr(&refused)
    );
}

/// The env-only knobs have no Config-v2 document key: the visibility knobs
/// record no input-config provenance and no CRD advertises the t-digest
/// compression. The cluster has no submitter environment, so the sweep must
/// refuse them by name instead of emitting a CR that runs without them. The
/// decision reads the environment, not argv, so the refusal is a runtime
/// failure (exit 1), not a usage error.
#[test]
fn env_only_overlays_are_refused_by_name() {
    for (variable, value) in [
        ("AIPERF_DEV_MODE", "true"),
        ("AIPERF_METRICS_TDIGEST_COMPRESSION", "20"),
    ] {
        let output = run_sweep_with_env(STATIC_GRID, &[], &[(variable, value)]);
        assert_eq!(
            output.status.code(),
            Some(1),
            "{variable} must be refused; stdout: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        assert!(output.stdout.is_empty(), "no CR is emitted for {variable}");
        assert!(
            stderr(&output).contains(variable)
                && stderr(&output).contains("no Config-v2 document key"),
            "the refusal names {variable}: {}",
            stderr(&output)
        );
    }
}

/// A knob set to a value the resolution discards changes nothing about the
/// resolved run, so the sweep must accept it: presence is not effect.
/// `AIPERF_DEV_MODE=false` is the field's own default, and a visibility
/// opt-in without developer mode is forced off before the run is serialized,
/// so both leave the config the cluster materializes byte-identical. An
/// authored root runtime makes that comparison non-vacuous: selecting the
/// encoded producer merely because a variable is present would relocate it.
#[test]
fn cfg_neutral_env_only_overlays_are_accepted() {
    let fixture = STATIC_GRID.replace(
        "schemaVersion: \"2.0\"\n",
        "schemaVersion: \"2.0\"\nruntime: {statsInterval: 30}\n",
    );
    let control = rendered(&run_sweep(&fixture, &[]));
    assert_eq!(
        control["spec"]["runtime"]["statsInterval"],
        serde_json::json!(30),
        "the no-env control retains the authored root runtime: {control}"
    );
    assert!(
        control["spec"]["benchmark"].get("runtime").is_none(),
        "the verbatim control does not relocate root runtime into benchmark.runtime: {control}"
    );
    for (variable, value) in [
        ("AIPERF_DEV_MODE", "false"),
        ("AIPERF_DEV_SHOW_INTERNAL_METRICS", "true"),
        ("AIPERF_DEV_SHOW_EXPERIMENTAL_METRICS", "true"),
    ] {
        let output = run_sweep_with_env(&fixture, &[], &[(variable, value)]);
        assert_eq!(
            output.status.code(),
            Some(0),
            "{variable}={value} leaves the resolved run unchanged and must be accepted; \
             stderr: {}",
            stderr(&output)
        );
        assert_eq!(
            rendered(&output),
            control,
            "{variable}={value} must leave the emitted CR identical to the no-env control"
        );
    }
}

/// The env-authored seed replaces a snake_case document seed: the CR carries
/// the CRD-advertised `randomSeed` only, never both spellings.
#[test]
fn environment_seed_overlay_replaces_a_snake_case_document_seed() {
    let fixture = STATIC_GRID.replace(
        "schemaVersion: \"2.0\"\n",
        "schemaVersion: \"2.0\"\nrandom_seed: 7\n",
    );
    let output = run_sweep_with_env(&fixture, &[], &[("AIPERF_RANDOM_SEED", "99")]);
    let document = rendered(&output);
    assert_eq!(
        document["spec"]["randomSeed"],
        serde_json::json!(99),
        "the env-authored seed reaches the CR: {document}"
    );
    assert!(
        document["spec"].get("random_seed").is_none(),
        "the snake_case document seed does not survive beside randomSeed: {document}"
    );
}

/// `spec.randomSeed` is an int64 field, so an env seed beyond the signed
/// 64-bit range is refused before a CR the apiserver would reject is emitted.
#[test]
fn environment_seed_beyond_the_signed_64_bit_range_is_refused() {
    let output = run_sweep_with_env(
        STATIC_GRID,
        &[],
        &[("AIPERF_RANDOM_SEED", "18446744073709551615")],
    );
    assert_eq!(
        output.status.code(),
        Some(1),
        "a wide seed must be refused; stdout: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(output.stdout.is_empty(), "no CR is emitted for a wide seed");
    assert!(
        stderr(&output).contains("spec.randomSeed"),
        "the refusal names the int64 field: {}",
        stderr(&output)
    );
}

/// An authored root `runtime:` folds into `benchmark.runtime` when the
/// encoder runs: Config v2 refuses both placements at once, so the root
/// section must not survive beside the encoded benchmark.
#[test]
fn encoded_sweep_folds_an_authored_root_runtime() {
    let fixture = STATIC_GRID.replace(
        "schemaVersion: \"2.0\"\n",
        "schemaVersion: \"2.0\"\nruntime: {statsInterval: 30}\n",
    );
    let output = run_sweep_with_env(&fixture, &[], &[("AIPERF_ENDPOINT__STREAMING", "false")]);
    let document = rendered(&output);
    assert_eq!(
        document["spec"]["benchmark"]["runtime"]["statsInterval"],
        serde_json::json!(30),
        "the authored root runtime folds into benchmark.runtime: {document}"
    );
    assert!(
        document["spec"].get("runtime").is_none(),
        "no root runtime survives beside the encoded benchmark: {document}"
    );
    assert_eq!(
        document["spec"]["benchmark"]["endpoint"]["streaming"],
        serde_json::json!(false),
        "the overlay is still encoded: {document}"
    );
}

/// An overlay on a field the sweep itself varies can never reach the
/// cluster: every cell's coordinate replaces the base value in-cluster,
/// while the client validated the cells with the overlay applied. Encoding
/// it would show a base value no cell runs, so the sweep refuses the
/// collision by name.
///
/// The refusal is direct rather than left to the reproduction gate, because
/// that gate proves the first coordinate only: with `endpoint.streaming`
/// swept as `[false, true]` and `AIPERF_ENDPOINT__STREAMING=false` set, the
/// first cell coincides and would pass while every later cell runs the
/// coordinate's own value.
#[test]
fn overlay_on_a_swept_field_is_refused_by_name() {
    for swept in ["[true, false]", "[false, true]"] {
        let fixture = STATIC_GRID.replace(
            "    phases.profiling.concurrency: [1, 2]\n",
            &format!("    endpoint.streaming: {swept}\n"),
        );
        // Control: the fixture renders without the overlay, so the refusal
        // below cannot come from the sweep declaration itself.
        rendered(&run_sweep(&fixture, &[]));
        let output = run_sweep_with_env(&fixture, &[], &[("AIPERF_ENDPOINT__STREAMING", "false")]);
        assert_eq!(
            output.status.code(),
            Some(1),
            "an overlay on a swept field is refused as a runtime failure for {swept}; stdout: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        assert!(
            output.stdout.is_empty(),
            "no CR is emitted for a swept-field overlay ({swept})"
        );
        assert!(
            stderr(&output).contains("AIPERF_ENDPOINT__STREAMING")
                && stderr(&output).contains("endpoint.streaming"),
            "the refusal names the variable and the swept field ({swept}): {}",
            stderr(&output)
        );
    }
}

/// A `type: scenarios` coordinate records only *its own* run's override
/// subtree, so the base run's variation values are empty and an overlay on a
/// field only a later scenario overrides is still a swept-field collision:
/// client validation applies the overlay above the scenario override while the
/// in-cluster controller merges the scenario override on top of the base, so
/// the cell would run the coordinate's value after passing on the overlay's.
#[test]
fn overlay_on_a_later_scenario_field_is_refused_by_name() {
    let fixture = r#"schemaVersion: "2.0"
benchmark:
  model: m
  endpoint: {url: http://127.0.0.1:9, type: chat, streaming: true}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, concurrency: 1, requests: 1}
sweep:
  type: scenarios
  runs:
    - name: base
    - name: buffered
      benchmark:
        endpoint: {streaming: false}
"#;
    // Control: the fixture renders without the overlay, so the refusal below
    // cannot come from the scenario declaration itself.
    let rendered_without_overlay = rendered(&run_sweep(fixture, &[]));
    assert_eq!(
        rendered_without_overlay["spec"]["sweep"]["runs"][1]["name"],
        serde_json::json!("buffered"),
        "the fixture is a scenario sweep: {rendered_without_overlay}"
    );
    let output = run_sweep_with_env(fixture, &[], &[("AIPERF_ENDPOINT__STREAMING", "false")]);
    assert_eq!(
        output.status.code(),
        Some(1),
        "an overlay on a later scenario's field is refused as a runtime failure; stdout: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(
        output.stdout.is_empty(),
        "no CR is emitted for a swept-field overlay"
    );
    assert!(
        stderr(&output).contains("AIPERF_ENDPOINT__STREAMING")
            && stderr(&output).contains("endpoint.streaming"),
        "the refusal names the variable and the scenario's swept field: {}",
        stderr(&output)
    );
}

/// With a baseline present, the section rewrite for a same-section overlay must
/// still keep the document's own literal for a leaf the sweep varies: the
/// baseline is this same coordinate without the overlay, so the wholesale
/// `datasets` projection would otherwise carry cell 0's swept value into the
/// base template — a value no cell of the emitted sweep runs.
///
/// The scenario run's `dataset.prompts.isl` override is the swept value: a
/// coordinate whose value differs from the document's literal, with the
/// overlay authoring a different leaf of the same `datasets` section (the
/// overlay and the sweep do not intersect, so the by-name refusal does not
/// apply).
#[test]
fn a_present_baseline_does_not_encode_a_swept_coordinate_value() {
    let fixture = r#"schemaVersion: "2.0"
benchmark:
  model: m
  endpoint: {url: http://127.0.0.1:9, type: chat, streaming: true}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, concurrency: 1, requests: 1}
sweep:
  type: scenarios
  runs:
    - name: long
      benchmark:
        dataset: {prompts: {isl: 16}}
    - name: base
"#;
    let output = run_sweep_with_env(fixture, &[], &[("AIPERF_DATASET__TURNS__MEAN", "2")]);
    let document = rendered(&output);
    let dataset = &document["spec"]["benchmark"]["dataset"];
    assert_eq!(
        dataset["prompts"]["isl"],
        serde_json::json!(8),
        "the base template keeps the document's literal, not the first cell's \
         coordinate value: {document}"
    );
    assert_eq!(
        dataset["turns"]["mean"],
        serde_json::json!(2.0),
        "the overlay is still encoded into the same section: {document}"
    );
}

/// A document-only baseline that does not compile on its own (here:
/// `perChunkUsage` requires `streaming`, which only the overlay supplies)
/// degrades to a restricted projection: only the leaves the overlay names are
/// written. Without that restriction every authored value looks changed, so
/// the first cell's coordinate value lands in the base template — a value no
/// cell of the emitted sweep runs.
#[test]
fn a_degraded_baseline_does_not_encode_a_swept_coordinate_value() {
    let fixture = r#"schemaVersion: "2.0"
benchmark:
  model: m
  endpoint: {url: http://127.0.0.1:9, type: chat, perChunkUsage: true, useServerTokenCount: true}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, concurrency: 1, requests: 1}
sweep:
  type: grid
  parameters:
    phases.profiling.concurrency: [2, 1]
"#;
    let output = run_sweep_with_env(fixture, &[], &[("AIPERF_ENDPOINT__STREAMING", "true")]);
    let document = rendered(&output);
    assert_eq!(
        document["spec"]["benchmark"]["endpoint"]["streaming"],
        serde_json::json!(true),
        "the overlay is still encoded when the baseline cannot compile: {document}"
    );
    assert_eq!(
        document["spec"]["benchmark"]["phases"]["concurrency"],
        serde_json::json!(1),
        "the base template keeps the document's literal, not the first cell's \
         coordinate value: {document}"
    );
}

/// An unseeded QMC sweep draws fresh entropy on every expansion. The
/// document-only baseline must be the cell the client validated, not a
/// second draw: the fake QMC helper below hands out a different design on
/// each call and counts its calls, so a second expansion would both compare
/// two different cells (writing a sampled concurrency into the base
/// template) and show up as a second helper call.
#[cfg(unix)]
#[test]
fn unseeded_qmc_sweep_encodes_against_the_validated_cell() {
    use std::os::unix::fs::PermissionsExt;

    let directory = tempfile::tempdir().expect("create QMC fixture directory");
    let binary = directory.path().join("aiperf");
    crate::common::copy_executable(
        crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf")),
        &binary,
    );
    let designs: [Vec<Vec<f64>>; 2] = [vec![vec![0.0], vec![0.5]], vec![vec![0.9], vec![0.3]]];
    let digests = designs
        .iter()
        .map(|rows| aiperf_core::planner_protocol::qmc::digest_rows(rows.as_slice()))
        .collect::<Vec<_>>();
    let counter = directory.path().join("helper-calls");
    let helper = directory.path().join("qmc_test_helper.py");
    // JSON string and array literals are valid Python literals.
    let counter_literal =
        serde_json::to_string(&counter.to_string_lossy()).expect("encode counter path");
    let designs = serde_json::to_string(&designs).expect("encode QMC designs");
    let digests = serde_json::to_string(&digests).expect("encode QMC digests");
    fs::write(
        &helper,
        format!(
            "import json, os, sys\nrequest = json.loads(sys.stdin.readline())\ncounter = {counter_literal}\ncount = int(open(counter).read()) if os.path.exists(counter) else 0\nopen(counter, \"w\").write(str(count + 1))\ndesigns = {designs}\ndigests = {digests}\nrows = designs[count % len(designs)]\ndigest = digests[count % len(designs)]\nresponses = [\n    {{\"protocol_version\": 1, \"op\": \"ready\", \"request_id\": request[\"request_id\"], \"build_identity\": \"test-helper\", \"dependencies\": {{\"numpy\": \"test\", \"scipy\": \"test\"}}}},\n    {{\"protocol_version\": 1, \"op\": \"rows\", \"request_id\": request[\"request_id\"], \"offset\": 0, \"count\": len(rows), \"dimension_offset\": 0, \"width\": len(rows[0]), \"rows\": rows}},\n    {{\"protocol_version\": 1, \"op\": \"complete\", \"request_id\": request[\"request_id\"], \"count\": len(rows), \"digest\": digest, \"mode\": \"random_base2\"}},\n]\nfor response in responses:\n    print(json.dumps(response), flush=True)\n"
        ),
    )
    .expect("write QMC protocol helper");
    let wrapper_source = directory.path().join("python.source");
    fs::write(
        &wrapper_source,
        format!("#!/bin/sh\nexec /usr/bin/python3 '{}'\n", helper.display()),
    )
    .expect("write sibling Python wrapper source");
    let python = directory.path().join("python");
    crate::common::copy_executable(&wrapper_source, &python);
    fs::set_permissions(&python, fs::Permissions::from_mode(0o755))
        .expect("make sibling Python wrapper executable");
    let config = directory.path().join("sweep.yaml");
    fs::write(
        &config,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {url: http://127.0.0.1:9, type: chat, streaming: true}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 16}\nsweep:\n  type: sobol\n  samples: 2\n  seed: null\n  scramble: true\n  dimensions:\n    - {path: concurrency, lo: 2, hi: 16, kind: int}\n",
    )
    .expect("write QMC sweep fixture");
    let config = config.to_string_lossy().into_owned();
    let empty_path = tempfile::tempdir().expect("create empty PATH directory");
    let output = Command::new(&binary)
        .args([
            "kube",
            "sweep",
            "--manifest-dry-run",
            "--config",
            config.as_str(),
            "--name",
            "override-flags",
            "--image",
            "registry.example/aiperf:latest",
            "-n",
            "bench-ns",
        ])
        .env_clear()
        .env("PATH", empty_path.path())
        .env("AIPERF_ENDPOINT__STREAMING", "false")
        .output()
        .expect("run native QMC kube sweep");
    let document = rendered(&output);
    assert_eq!(
        document["spec"]["benchmark"]["endpoint"]["streaming"],
        serde_json::json!(false),
        "the overlay is encoded: {document}"
    );
    assert_eq!(
        document["spec"]["benchmark"]["phases"]["concurrency"],
        serde_json::json!(1),
        "no sampled value from a second draw reaches the base template: {document}"
    );
    assert_eq!(
        fs::read_to_string(&counter).expect("read QMC helper call count"),
        "1",
        "the sweep is expanded (and the QMC helper spawned) exactly once"
    );
}

#[test]
fn consumed_dotted_header_variable_survives_native_preview_and_replay() {
    let resolved_model = |document: &serde_json::Value| {
        let mut source = if document.get("kind").is_some() {
            aiperf_kube::jobs::config_v2_authoring_from_kube_spec(&document["spec"]).unwrap()
        } else {
            document.clone()
        };
        // The sole sweep coordinate keeps the authored concurrency at one;
        // the canonical single-run resolver proves the consumed model value.
        source.as_object_mut().unwrap().remove("sweep");
        let request = aiperf_workloads::resolve::config::materialize::materialize_config_v2_source(
            &serde_yaml::to_string(&source).unwrap(),
        )
        .unwrap();
        request.run.cfg.models.as_ref().unwrap().items[0]
            .name
            .clone()
    };
    for kind in ["grid", "zip"] {
        let mut authoring: serde_json::Value = serde_yaml::from_str(STATIC_GRID).unwrap();
        authoring["variables"] = serde_json::json!({"payload":{
            "upstream.headers":{"X-Trace":"trace-a"}
        }});
        authoring["benchmark"]["model"] =
            serde_json::json!("{{ payload['upstream.headers']['X-Trace'] }}");
        authoring["sweep"] = serde_json::json!({"type":kind,"parameters":{
            "phases.profiling.concurrency":[1]
        }});
        assert_eq!(resolved_model(&authoring), "trace-a");
        let output = run_sweep(&serde_yaml::to_string(&authoring).unwrap(), &[]);
        let preview = rendered(&output);
        assert_eq!(
            preview["spec"]["variables"]["payload"]["upstream.headers"]["X-Trace"],
            "trace-a"
        );
        assert_eq!(resolved_model(&preview), "trace-a", "{kind}: {preview}");
        let replay = rendered(&run_sweep(&serde_yaml::to_string(&preview).unwrap(), &[]));
        assert_eq!(
            replay["spec"]["variables"]["payload"]["upstream.headers"]["X-Trace"],
            "trace-a"
        );
        assert_eq!(resolved_model(&replay), "trace-a", "{kind}: {replay}");
    }
}

#[test]
fn variable_grid_mimics_do_not_acquire_sweep_preview_exemptions() {
    for kind in ["grid", "zip"] {
        let mut authoring: serde_json::Value = serde_yaml::from_str(STATIC_GRID).unwrap();
        authoring["variables"] = serde_json::json!({
            "max_tokens":4,
            "payload":{"type":kind,"parameters":{"variables.max_tokens":["native-grid-mimic-canary"]}}
        });
        authoring["sweep"] =
            serde_json::json!({"type":kind,"parameters":{"variables.max_tokens":[4]}});
        let output = run_sweep(&serde_yaml::to_string(&authoring).unwrap(), &[]);
        let preview = rendered(&output);
        assert_eq!(
            preview["spec"]["variables"]["payload"]["parameters"]["variables.max_tokens"],
            "<redacted>"
        );
        assert_eq!(
            preview["spec"]["sweep"]["parameters"]["variables.max_tokens"],
            serde_json::json!([4])
        );
        assert!(!String::from_utf8_lossy(&output.stdout).contains("native-grid-mimic-canary"));
    }
}

#[test]
fn dotted_operational_grid_zip_axes_survive_native_manifest_replay() {
    for kind in ["grid", "zip"] {
        let mut authoring: serde_json::Value = serde_yaml::from_str(STATIC_GRID).unwrap();
        authoring["variables"] = serde_json::json!({"max_tokens":4,"tokenizer":"builtin"});
        authoring["sweep"] = serde_json::json!({"type":kind,"parameters":{
            "variables.max_tokens":[4], "variables.tokenizer":["builtin"],
        }});
        let output = run_sweep(&serde_yaml::to_string(&authoring).unwrap(), &[]);
        let document = rendered(&output);
        assert_eq!(
            document["spec"]["sweep"]["parameters"],
            authoring["sweep"]["parameters"]
        );
        // Replay the actual emitted CR through the executable path rather
        // than merely checking a redaction helper's in-memory output.
        let replay = run_sweep(&serde_yaml::to_string(&document).unwrap(), &[]);
        assert_eq!(
            rendered(&replay)["spec"]["sweep"]["parameters"],
            authoring["sweep"]["parameters"]
        );
    }
}

#[test]
fn benign_header_map_grid_zip_axes_survive_native_manifest_replay() {
    for kind in ["grid", "zip"] {
        let mut authoring: serde_json::Value = serde_yaml::from_str(STATIC_GRID).unwrap();
        authoring["sweep"] = serde_json::json!({"type":kind,"parameters":{
            "endpoint.headers":[{"X-Trace":"trace-a"},{"X-Trace":"trace-b"}],
        }});
        let output = run_sweep(&serde_yaml::to_string(&authoring).unwrap(), &[]);
        let document = rendered(&output);
        assert_eq!(
            document["spec"]["sweep"]["parameters"], authoring["sweep"]["parameters"],
            "{kind}"
        );
        // Replay the emitted CR: each benign header value must reach the
        // replayed sweep unchanged, never as a placeholder.
        let replay = run_sweep(&serde_yaml::to_string(&document).unwrap(), &[]);
        assert_eq!(
            rendered(&replay)["spec"]["sweep"]["parameters"],
            authoring["sweep"]["parameters"],
            "{kind}"
        );
    }
}
