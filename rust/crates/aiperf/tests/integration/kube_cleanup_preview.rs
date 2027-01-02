// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Oracle-parity witness for `aiperf kube cleanup --manifest-dry-run`.
//! The pinned oracle (`aiperf kube cleanup --dry-run`,
//! ai-dynamo/aiperf @ 62510dc2b)
//! selects removal targets with a per-kind terminal vocabulary: jobs use
//! `Completed|Failed|Cancelled`, sweeps use
//! `Succeeded|Failed|Cancelled|PartiallyFailed`. A stub apiserver serves both
//! clients the same canned CR inventory so target selection is compared on
//! identical input, never on cluster state.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::{Command, Output};

/// Canned `AIPerfJobList`: one terminal job, one still running.
const JOBS_LIST: &str = r#"{
  "apiVersion": "aiperf.nvidia.com/v1alpha1",
  "kind": "AIPerfJobList",
  "metadata": {"resourceVersion": "1"},
  "items": [
    {"apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
     "metadata": {"name": "done-job", "namespace": "bench", "uid": "u1", "resourceVersion": "11"},
     "status": {"phase": "Completed"}},
    {"apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
     "metadata": {"name": "live-job", "namespace": "bench", "uid": "u2", "resourceVersion": "12"},
     "status": {"phase": "Running"}},
    {"apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
     "metadata": {"name": "succeeded-job", "namespace": "bench", "uid": "u6", "resourceVersion": "16"},
     "status": {"phase": "Succeeded"}}
  ]
}"#;

/// Canned `AIPerfSweepList`: one PartiallyFailed, one Succeeded, one running.
const SWEEPS_LIST: &str = r#"{
  "apiVersion": "aiperf.nvidia.com/v1alpha1",
  "kind": "AIPerfSweepList",
  "metadata": {"resourceVersion": "1"},
  "items": [
    {"apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfSweep",
     "metadata": {"name": "partial-sweep", "namespace": "bench", "uid": "u3", "resourceVersion": "13"},
     "status": {"phase": "PartiallyFailed"}},
    {"apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfSweep",
     "metadata": {"name": "ok-sweep", "namespace": "bench", "uid": "u4", "resourceVersion": "14"},
     "status": {"phase": "Succeeded"}},
    {"apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfSweep",
     "metadata": {"name": "live-sweep", "namespace": "bench", "uid": "u5", "resourceVersion": "15"},
     "status": {"phase": "Running"}}
  ]
}"#;

/// Canned inventories for the empty-cleanup message paths: every
/// workload still running, and no workload at all.
const RUNNING_ONLY_JOBS_LIST: &str = r#"{
  "apiVersion": "aiperf.nvidia.com/v1alpha1",
  "kind": "AIPerfJobList",
  "metadata": {"resourceVersion": "1"},
  "items": [
    {"apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
     "metadata": {"name": "live-job-a", "namespace": "bench", "uid": "u7", "resourceVersion": "17"},
     "status": {"phase": "Running"}},
    {"apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
     "metadata": {"name": "live-job-b", "namespace": "bench", "uid": "u8", "resourceVersion": "18"},
     "status": {"phase": "Running"}}
  ]
}"#;

const RUNNING_ONLY_SWEEPS_LIST: &str = r#"{
  "apiVersion": "aiperf.nvidia.com/v1alpha1",
  "kind": "AIPerfSweepList",
  "metadata": {"resourceVersion": "1"},
  "items": []
}"#;

const EMPTY_JOBS_LIST: &str = r#"{
  "apiVersion": "aiperf.nvidia.com/v1alpha1",
  "kind": "AIPerfJobList",
  "metadata": {"resourceVersion": "1"},
  "items": []
}"#;

const EMPTY_SWEEPS_LIST: &str = r#"{
  "apiVersion": "aiperf.nvidia.com/v1alpha1",
  "kind": "AIPerfSweepList",
  "metadata": {"resourceVersion": "1"},
  "items": []
}"#;

/// Serve exactly the two custom-object list endpoints both clients poll, on
/// loopback, one request per connection. DELETE/PATCH calls are accepted with
/// a canned success and recorded in the returned mutation log so destructive
/// paths can be witnessed without a cluster. `sweeps_404` makes the sweeps
/// list return a real HTTP 404 (a cluster without the AIPerfSweep CRD).
fn stub_apiserver_with(
    sweeps_404: bool,
) -> (String, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
    stub_apiserver_with_lists(JOBS_LIST, SWEEPS_LIST, sweeps_404)
}

/// `stub_apiserver_with` with caller-chosen inventories, so the "nothing was
/// removed" message paths can be driven on identical plumbing.
fn stub_apiserver_with_lists(
    jobs_list: &'static str,
    sweeps_list: &'static str,
    sweeps_404: bool,
) -> (String, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
    stub_apiserver_control(jobs_list, sweeps_list, sweeps_404, "normal")
}

fn stub_apiserver_control(
    jobs_list: &'static str,
    sweeps_list: &'static str,
    sweeps_404: bool,
    control: &'static str,
) -> (String, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub apiserver");
    let addr = listener.local_addr().expect("stub apiserver address");
    let mutations = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let worker_mutations = std::sync::Arc::clone(&mutations);
    std::thread::spawn(move || {
        let mut objects = std::collections::BTreeMap::new();
        for list in [jobs_list, sweeps_list] {
            let list: serde_json::Value = serde_json::from_str(list).unwrap();
            for object in list["items"].as_array().unwrap() {
                let mut object = object.clone();
                object["spec"] = serde_json::json!({});
                objects.insert(
                    object["metadata"]["name"].as_str().unwrap().to_owned(),
                    object,
                );
            }
        }
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            let mut buf = [0_u8; 8192];
            let read = stream.read(&mut buf).unwrap_or(0);
            let request = String::from_utf8_lossy(&buf[..read]);
            let (method, rest) = request.split_once(' ').unwrap_or(("", ""));
            let path = rest
                .split(' ')
                .next()
                .unwrap_or("")
                .split('?')
                .next()
                .unwrap_or("");
            let name = path.rsplit('/').next().unwrap_or("");
            let missing = || {
                (
                    "404 Not Found",
                    r#"{"kind":"Status","apiVersion":"v1","status":"Failure","code":404}"#
                        .to_owned(),
                )
            };
            let (status, body) = match method {
                "GET" if path.ends_with("/aiperfjobs?") || path.ends_with("/aiperfjobs") => {
                    ("200 OK", jobs_list.to_owned())
                }
                "GET"
                    if (path.ends_with("/aiperfsweeps?") || path.ends_with("/aiperfsweeps"))
                        && !sweeps_404 =>
                {
                    ("200 OK", sweeps_list.to_owned())
                }
                "GET" => match objects.get(name) {
                    Some(object) => {
                        let mut object = object.clone();
                        if control == "replacement" && name == "done-job" {
                            object["metadata"]["uid"] = "replacement".into();
                        }
                        ("200 OK", object.to_string())
                    }
                    None => missing(),
                },
                "DELETE" | "PATCH" => {
                    worker_mutations
                        .lock()
                        .unwrap()
                        .push(format!("{method} {path}"));
                    if method == "DELETE" && control == "mixed" {
                        let code = match name {
                            "done-job" => 500,
                            "partial-sweep" => 404,
                            _ => 409,
                        };
                        (match code {500 => "500 Internal Server Error", 404 => "404 Not Found", _ => "409 Conflict"},
                            serde_json::json!({"kind":"Status","apiVersion":"v1","status":"Failure","code":code}).to_string())
                    } else if method == "PATCH" {
                        let object = objects.get_mut(name).unwrap();
                        object["spec"]["cancel"] = true.into();
                        object["metadata"]["resourceVersion"] = "updated".into();
                        ("200 OK", object.to_string())
                    } else {
                        (
                            "200 OK",
                            r#"{"kind":"Status","apiVersion":"v1","status":"Success"}"#.to_owned(),
                        )
                    }
                }
                _ => missing(),
            };
            let response = format!(
                "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            if stream.write_all(response.as_bytes()).is_err() {
                break;
            }
        }
    });
    (format!("http://{addr}"), mutations)
}

fn stub_apiserver() -> (String, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
    stub_apiserver_with(false)
}

fn cleanup_output(server: &str, extra_args: &[&str]) -> Output {
    let dir = tempfile::tempdir().expect("create kubeconfig directory");
    let kubeconfig = dir.path().join("kubeconfig.yaml");
    std::fs::write(
        &kubeconfig,
        format!(
            "apiVersion: v1\nkind: Config\nclusters:\n- name: stub\n  cluster:\n    server: {server}\ncontexts:\n- name: stub\n  context:\n    cluster: stub\n    user: stub\ncurrent-context: stub\nusers:\n- name: stub\n  user: {{}}\n"
        ),
    )
    .expect("write stub kubeconfig");
    let empty_path = tempfile::tempdir().expect("create empty PATH directory");
    let mut args = vec!["kube", "cleanup", "--manifest-dry-run", "-n", "bench"];
    args.extend_from_slice(extra_args);
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(&args)
    .env_remove("PYTHONPATH")
    .env_remove("AIPERF_PYTHON")
    .env("PATH", empty_path.path())
    .env("KUBECONFIG", &kubeconfig)
    // The ambient proxy environment must not leak in: the kube client is
    // built with the http-proxy feature disabled and fails fast on a set
    // HTTP(S)_PROXY (witnessed red on main CI's sandboxed runner).
    .env_remove("HTTP_PROXY")
    .env_remove("HTTPS_PROXY")
    .env_remove("ALL_PROXY")
    .env_remove("NO_PROXY")
    .env_remove("http_proxy")
    .env_remove("https_proxy")
    .env_remove("all_proxy")
    .env_remove("no_proxy")
    .output()
    .expect("run native aiperf binary")
}

/// Real (non-dry-run) cleanup against the stub; stdin is /dev/null, so the
/// process is never on a TTY.
fn real_cleanup_output(server: &str, extra_args: &[&str]) -> Output {
    let dir = tempfile::tempdir().expect("create kubeconfig directory");
    let kubeconfig = dir.path().join("kubeconfig.yaml");
    std::fs::write(
        &kubeconfig,
        format!(
            "apiVersion: v1\nkind: Config\nclusters:\n- name: stub\n  cluster:\n    server: {server}\ncontexts:\n- name: stub\n  context:\n    cluster: stub\n    user: stub\ncurrent-context: stub\nusers:\n- name: stub\n  user: {{}}\n"
        ),
    )
    .expect("write stub kubeconfig");
    let state = dir.path().join("last_kube_benchmark.json");
    let empty_path = tempfile::tempdir().expect("create empty PATH directory");
    let mut args = vec!["kube", "cleanup", "-n", "bench"];
    args.extend_from_slice(extra_args);
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(&args)
    .env_remove("PYTHONPATH")
    .env_remove("AIPERF_PYTHON")
    .env("PATH", empty_path.path())
    .env("KUBECONFIG", &kubeconfig)
    // The ambient proxy environment must not leak in: the kube client is
    // built with the http-proxy feature disabled and fails fast on a set
    // HTTP(S)_PROXY (witnessed red on main CI's sandboxed runner).
    .env_remove("HTTP_PROXY")
    .env_remove("HTTPS_PROXY")
    .env_remove("ALL_PROXY")
    .env_remove("NO_PROXY")
    .env_remove("http_proxy")
    .env_remove("https_proxy")
    .env_remove("all_proxy")
    .env_remove("no_proxy")
    .env("AIPERF_LAST_KUBE_BENCHMARK_PATH", &state)
    .stdin(std::process::Stdio::null())
    .output()
    .expect("run native aiperf binary")
}

/// Oracle target selection includes a `PartiallyFailed` sweep as terminal;
/// the native merged vocabulary must not drop it. Running workloads stay
/// untouched on both sides.
#[test]
fn cleanup_preview_includes_partially_failed_sweep_and_skips_running() {
    let (server, _mutations) = stub_apiserver();
    let output = cleanup_output(&server, &[]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("cleanup output is UTF-8");
    for terminal_target in ["done-job", "ok-sweep", "partial-sweep"] {
        assert!(
            stdout.contains(terminal_target),
            "cleanup preview omitted terminal target {terminal_target:?} \
             (oracle: PartiallyFailed sweeps are terminal — cleanup.py:15-18):\n{stdout}"
        );
    }
    for running in ["live-job", "live-sweep"] {
        assert!(
            !stdout.contains(running),
            "cleanup preview listed still-running {running:?} as a target:\n{stdout}"
        );
    }
    assert!(
        !stdout.contains("succeeded-job"),
        "cleanup preview listed a Succeeded JOB as a target; the oracle's job \
         vocabulary is Completed|Failed|Cancelled — Succeeded is sweep-only \
         (cleanup.py:15-18):\n{stdout}"
    );
}

/// `aiperf kube cleanup` refuses a destructive cleanup on a non-TTY
/// without `--force` ("Not attached to a
/// terminal; refusing to delete without --force.", zero mutating calls,
/// stub-witnessed). Deleting immediately with no
/// confirmation gate would issue DELETEs.
#[test]
fn real_cleanup_refuses_to_delete_without_confirmation_off_tty() {
    let (server, mutations) = stub_apiserver();
    let output = real_cleanup_output(&server, &[]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let observed = mutations.lock().expect("mutation log lock");
    assert!(
        observed.is_empty(),
        "real cleanup mutated the cluster with no confirmation gate off-TTY; \
         the oracle refuses: {observed:?}"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("refusing to delete"),
        "refusal should name itself on stderr:\n{stderr}"
    );
    // The oracle prints a terminal "Aborted." after the refusal
    // (cleanup.py:134-138 @ a56e9873), exactly as `kube delete` does
    // (delete.py). A scripted run must not stop with no closing
    // statement.
    assert!(
        output.stdout.ends_with(b"\nAborted.\n"),
        "off-TTY refusal must close on stdout with the oracle's exact line: {:?}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(
        !stderr.contains("Aborted."),
        "the closing statement belongs on stdout, not stderr: {stderr}"
    );
}

/// DR3: `--force` skips only the confirmation prompt; target
/// selection is unchanged (terminal workloads only, no cancels issued).
#[test]
fn real_cleanup_force_deletes_terminal_targets_off_tty() {
    let (server, mutations) = stub_apiserver();
    let output = real_cleanup_output(&server, &["--force"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let observed = mutations.lock().expect("mutation log lock").clone();
    let deletes: Vec<_> = observed
        .iter()
        .filter(|call| call.starts_with("DELETE"))
        .collect();
    assert_eq!(
        deletes.len(),
        3,
        "--force deletes exactly the terminal targets: {observed:?}"
    );
    assert!(
        observed.iter().all(|call| !call.starts_with("PATCH")),
        "--force must not cancel anything: {observed:?}"
    );
    for target in ["done-job", "partial-sweep", "ok-sweep"] {
        assert!(
            observed.iter().any(|call| call.contains(target)),
            "missing delete for {target}: {observed:?}"
        );
    }
    for non_target in ["live-job", "live-sweep", "succeeded-job"] {
        assert!(
            !observed.iter().any(|call| call.contains(non_target)),
            "non-terminal {non_target} must not be touched without --all: {observed:?}"
        );
    }
}

/// A partial cleanup must report how many benchmarks it removed and how
/// many it left running, naming `--all`. The oracle prints
/// `Removed N benchmark(s) from namespace {ns}` and
/// `Left M running benchmark(s) alone (use --all to include them).`
/// (cleanup.py); per-target `Deleted` lines alone would give a user who
/// removed 3 of 6 no signal that 3 remained.
#[test]
fn real_cleanup_reports_the_running_workloads_it_left_alone() {
    let (server, mutations) = stub_apiserver();
    let output = real_cleanup_output(&server, &["--force"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        mutations
            .lock()
            .expect("mutation log lock")
            .iter()
            .filter(|call| call.starts_with("DELETE"))
            .count(),
        3,
        "the fixture still has exactly three terminal targets"
    );
    let stdout = String::from_utf8(output.stdout).expect("cleanup output is UTF-8");
    assert!(
        stdout.contains("Removed 3 benchmark(s) from namespace bench"),
        "a completed cleanup must report the count it removed \
         (oracle cleanup.py:170-172):\n{stdout}"
    );
    assert!(
        stdout.contains("Left 3 running benchmark(s) alone (use --all to include them)."),
        "a partial cleanup must name how many it left and the flag that \
         would include them (oracle cleanup.py:172-173):\n{stdout}"
    );
}

/// With every workload still running, cleanup distinguishes "nothing here"
/// from "N benchmarks exist but none are terminal (use --all)": the former
/// reads as "this namespace is empty", the latter reports the count and the
/// `--all` hint.
#[test]
fn real_cleanup_reports_an_all_running_inventory() {
    let (server, mutations) =
        stub_apiserver_with_lists(RUNNING_ONLY_JOBS_LIST, RUNNING_ONLY_SWEEPS_LIST, false);
    let output = real_cleanup_output(&server, &["--force"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        mutations.lock().expect("mutation log lock").is_empty(),
        "nothing terminal exists; a cleanup must not mutate"
    );
    let stdout = String::from_utf8(output.stdout).expect("cleanup output is UTF-8");
    assert!(
        stdout.contains(
            "Nothing to clean up in bench: all 2 benchmark(s) are still running \
             (use --all to include them)."
        ),
        "an all-running inventory must be named as such, with the count and \
         the --all hint (oracle cleanup.py:118-121):\n{stdout}"
    );
    assert!(
        !stdout.contains("No AIPerf benchmarks found"),
        "two running benchmarks exist; the namespace is not empty:\n{stdout}"
    );
}

/// An empty inventory has its own oracle line
/// (`No AIPerf benchmarks found in namespace {ns}`, cleanup.py),
/// distinct from the all-running one.
#[test]
fn real_cleanup_reports_an_empty_inventory() {
    let (server, mutations) = stub_apiserver_with_lists(EMPTY_JOBS_LIST, EMPTY_SWEEPS_LIST, false);
    let output = real_cleanup_output(&server, &["--force"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        mutations.lock().expect("mutation log lock").is_empty(),
        "an empty inventory must not mutate"
    );
    let stdout = String::from_utf8(output.stdout).expect("cleanup output is UTF-8");
    assert!(
        stdout.contains("No AIPerf benchmarks found in namespace bench"),
        "an empty inventory must use the oracle's empty-inventory line \
         (cleanup.py:113-116):\n{stdout}"
    );
    assert!(
        !stdout.contains("still running"),
        "an empty inventory has nothing running to report:\n{stdout}"
    );
}

/// The oracle's cleanup flag spellings are accepted natively —
/// `-f` aliases `--force`; the short form drives
/// the identical terminal-only deletion.
#[test]
fn real_cleanup_accepts_the_short_force_alias() {
    let (server, mutations) = stub_apiserver();
    let output = real_cleanup_output(&server, &["-f"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let observed = mutations.lock().expect("mutation log lock").clone();
    let deletes: Vec<_> = observed
        .iter()
        .filter(|call| call.starts_with("DELETE"))
        .collect();
    assert_eq!(
        deletes.len(),
        3,
        "-f deletes exactly the terminal targets, like --force: {observed:?}"
    );
    assert!(
        observed.iter().all(|call| !call.starts_with("PATCH")),
        "-f must not cancel anything: {observed:?}"
    );
}

/// The cyclopts `--all`/`--no-all` negation grammar is accepted
/// natively — standalone `--no-all` keeps the default terminal-only targeting
/// (identical to `--force` alone), and BOTH mixed orders are REJECTED with a
/// usage error (the pinned cyclopts 4.23.2 raises RepeatArgumentError on
/// `--all --no-all` and `--no-all --all` alike — executed against the oracle;
/// there is no last-wins).
#[test]
fn real_cleanup_no_all_negation_matches_the_oracle_grammar() {
    // Standalone --no-all: accepted, terminal-only targeting under --force.
    let (server, mutations) = stub_apiserver();
    let output = real_cleanup_output(&server, &["--no-all", "--force"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let observed = mutations.lock().expect("mutation log lock").clone();
    let deletes: Vec<_> = observed
        .iter()
        .filter(|call| call.starts_with("DELETE"))
        .collect();
    assert_eq!(
        deletes.len(),
        3,
        "--no-all keeps terminal-only targeting: {observed:?}"
    );
    assert!(
        observed.iter().all(|call| !call.starts_with("PATCH")),
        "--no-all must not cancel anything: {observed:?}"
    );

    // Both mixed orders are rejected before any cluster contact.
    for args in ["--all --no-all", "--no-all --all"] {
        let (server, mutations) = stub_apiserver();
        let output = real_cleanup_output(&server, &args.split_whitespace().collect::<Vec<_>>());
        assert_ne!(
            output.status.code(),
            Some(0),
            "{args} must be rejected (the oracle raises RepeatArgumentError)"
        );
        let observed = mutations.lock().expect("mutation log lock").clone();
        assert!(
            observed.is_empty(),
            "{args} must not mutate the cluster: {observed:?}"
        );
    }
}

/// DR3: `--all` puts running workloads on the target list; each
/// non-terminal target is cancelled (PATCH) before it is deleted, matching
/// the oracle's cancel-first flow.
#[test]
fn real_cleanup_all_cancels_then_deletes_everything() {
    let (server, mutations) = stub_apiserver();
    let output = real_cleanup_output(&server, &["--all", "--force"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let observed = mutations.lock().expect("mutation log lock").clone();
    let patches: Vec<_> = observed
        .iter()
        .filter(|call| call.starts_with("PATCH"))
        .collect();
    let deletes: Vec<_> = observed
        .iter()
        .filter(|call| call.starts_with("DELETE"))
        .collect();
    assert_eq!(
        deletes.len(),
        6,
        "--all deletes every workload: {observed:?}"
    );
    assert_eq!(
        patches.len(),
        3,
        "each non-terminal target is cancelled first: {observed:?}"
    );
    for non_terminal in ["live-job", "succeeded-job", "live-sweep"] {
        let cancel_at = observed
            .iter()
            .position(|call| call.starts_with("PATCH") && call.contains(non_terminal));
        let delete_at = observed
            .iter()
            .position(|call| call.starts_with("DELETE") && call.contains(non_terminal));
        assert!(
            cancel_at.is_some() && delete_at.is_some() && cancel_at < delete_at,
            "{non_terminal} must be cancelled before deletion: {observed:?}"
        );
    }
}

/// DR3 preview shape: `--all` previews running workloads as cancel+delete
/// targets, not as preserved.
#[test]
fn cleanup_preview_all_lists_every_workload_as_a_target() {
    let (server, _mutations) = stub_apiserver();
    let output = cleanup_output(&server, &["--all"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("cleanup output is UTF-8");
    for target in [
        "done-job",
        "ok-sweep",
        "partial-sweep",
        "live-job",
        "live-sweep",
        "succeeded-job",
    ] {
        assert!(
            stdout.contains(target),
            "--all preview omitted {target:?}:\n{stdout}"
        );
    }
    let cancel_lines = stdout
        .lines()
        .filter(|line| line.starts_with("Would cancel and delete"))
        .count();
    assert_eq!(
        cancel_lines, 3,
        "the three non-terminal workloads must preview as cancel+delete:\n{stdout}"
    );
    assert!(
        !stdout.contains("Preserved active"),
        "--all preview must not preserve targets (oracle: --all cancels first):\n{stdout}"
    );
}

/// With no `-n` and a kubeconfig context that sets no namespace, the
/// oracle refuses closed before any cluster contact
/// ("There is deliberately no fallback -- not
/// `default`"); native listed/deleted in `default`.
#[test]
fn cleanup_without_flag_and_a_namespaceless_context_fails_closed() {
    let (server, mutations) = stub_apiserver();
    let dir = tempfile::tempdir().expect("create kubeconfig directory");
    let kubeconfig = dir.path().join("kubeconfig.yaml");
    std::fs::write(
        &kubeconfig,
        format!(
            "apiVersion: v1\nkind: Config\nclusters:\n- name: stub\n  cluster:\n    server: {server}\ncontexts:\n- name: stub\n  context:\n    cluster: stub\n    user: stub\ncurrent-context: stub\nusers:\n- name: stub\n  user: {{}}\n"
        ),
    )
    .expect("write namespaceless kubeconfig");
    let empty_path = tempfile::tempdir().expect("create empty PATH directory");
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["kube", "cleanup", "--manifest-dry-run"])
    .env_remove("PYTHONPATH")
    .env_remove("AIPERF_PYTHON")
    .env("PATH", empty_path.path())
    .env("KUBECONFIG", &kubeconfig)
    // The ambient proxy environment must not leak in: the kube client is
    // built with the http-proxy feature disabled and fails fast on a set
    // HTTP(S)_PROXY (witnessed red on main CI's sandboxed runner).
    .env_remove("HTTP_PROXY")
    .env_remove("HTTPS_PROXY")
    .env_remove("ALL_PROXY")
    .env_remove("NO_PROXY")
    .env_remove("http_proxy")
    .env_remove("https_proxy")
    .env_remove("all_proxy")
    .env_remove("no_proxy")
    .output()
    .expect("run native aiperf binary");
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
    assert!(
        mutations.lock().expect("mutation log lock").is_empty(),
        "a namespaceless cleanup must not touch the cluster"
    );
}

/// The oracle's cleanup tolerates a 404 on one kind's list (missing
/// AIPerfSweep CRD) and proceeds jobs-only; native hard-errored the whole
/// command on the first 404.
#[test]
fn cleanup_preview_tolerates_a_missing_sweep_crd() {
    let (server, _mutations) = stub_apiserver_with(true);
    let output = cleanup_output(&server, &[]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("cleanup output is UTF-8");
    assert!(
        stdout.contains("done-job"),
        "jobs must still preview when the sweep CRD is absent:\n{stdout}"
    );
    assert!(
        !stdout.contains("ok-sweep") && !stdout.contains("partial-sweep"),
        "no sweep rows exist behind the 404:\n{stdout}"
    );
}

/// The last-benchmark record must clear with the RESOLVED
/// namespace (kubeconfig context), not only when `-n` is passed — the
/// oracle clears unconditionally after a delete.
#[test]
fn real_cleanup_clears_last_benchmark_with_the_resolved_namespace() {
    let (server, _mutations) = stub_apiserver();
    let dir = tempfile::tempdir().expect("create kubeconfig directory");
    let kubeconfig = dir.path().join("kubeconfig.yaml");
    std::fs::write(
        &kubeconfig,
        format!(
            "apiVersion: v1\nkind: Config\nclusters:\n- name: stub\n  cluster:\n    server: {server}\ncontexts:\n- name: stub\n  context:\n    cluster: stub\n    user: stub\n    namespace: bench\ncurrent-context: stub\nusers:\n- name: stub\n  user: {{}}\n"
        ),
    )
    .expect("write namespaced kubeconfig");
    let record = dir.path().join("last_kube_benchmark.json");
    std::fs::write(
        &record,
        r#"{"job_id":"done-job","namespace":"bench","name":"done-job","kind":"AIPerfJob"}"#,
    )
    .expect("seed last benchmark record");
    let empty_path = tempfile::tempdir().expect("create empty PATH directory");
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["kube", "cleanup", "--force"])
    .env_remove("PYTHONPATH")
    .env_remove("AIPERF_PYTHON")
    .env("PATH", empty_path.path())
    .env("KUBECONFIG", &kubeconfig)
    // The ambient proxy environment must not leak in: the kube client is
    // built with the http-proxy feature disabled and fails fast on a set
    // HTTP(S)_PROXY (witnessed red on main CI's sandboxed runner).
    .env_remove("HTTP_PROXY")
    .env_remove("HTTPS_PROXY")
    .env_remove("ALL_PROXY")
    .env_remove("NO_PROXY")
    .env_remove("http_proxy")
    .env_remove("https_proxy")
    .env_remove("all_proxy")
    .env_remove("no_proxy")
    .env("AIPERF_LAST_KUBE_BENCHMARK_PATH", &record)
    .output()
    .expect("run native aiperf binary");
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        !record.exists(),
        "deleting the recorded benchmark must clear the record with the resolved namespace"
    );
}

/// The oracle's TTY prompt is informed — it lists each target
/// (kind, name, phase) before asking. The ported
/// confirmation gate prompted blind. The pin drives a real cleanup on a pty
/// via `script` and declines; zero mutations must result.
#[test]
fn real_cleanup_lists_targets_before_the_tty_prompt() {
    let (server, mutations) = stub_apiserver();
    let dir = tempfile::tempdir().expect("create kubeconfig directory");
    let kubeconfig = dir.path().join("kubeconfig.yaml");
    std::fs::write(
        &kubeconfig,
        format!(
            "apiVersion: v1\nkind: Config\nclusters:\n- name: stub\n  cluster:\n    server: {server}\ncontexts:\n- name: stub\n  context:\n    cluster: stub\n    user: stub\ncurrent-context: stub\nusers:\n- name: stub\n  user: {{}}\n"
        ),
    )
    .expect("write stub kubeconfig");
    let state = dir.path().join("last_kube_benchmark.json");
    let empty_path = tempfile::tempdir().expect("create empty PATH directory");
    let binary = crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf"));
    // `script -qec` runs the binary with a pty as its stdin/stdout; the
    // piped "n" answers the prompt. Resolve the absolute path: this
    // harness's empty PATH would otherwise hide `script` itself.
    let script = ["/usr/bin/script", "/bin/script"]
        .iter()
        .find(|path| std::path::Path::new(path).exists())
        .expect("the util-linux `script` binary");
    let mut command = Command::new(script);
    command
        .args([
            "-qec",
            &format!("'{binary}' kube cleanup -n bench"),
            "/dev/null",
        ])
        .env_remove("PYTHONPATH")
        .env_remove("AIPERF_PYTHON")
        .env("PATH", empty_path.path())
        .env("KUBECONFIG", &kubeconfig)
        // The ambient proxy environment must not leak in: the kube client is
        // built with the http-proxy feature disabled and fails fast on a set
        // HTTP(S)_PROXY (witnessed red on main CI's sandboxed runner).
        .env_remove("HTTP_PROXY")
        .env_remove("HTTPS_PROXY")
        .env_remove("ALL_PROXY")
        .env_remove("NO_PROXY")
        .env_remove("http_proxy")
        .env_remove("https_proxy")
        .env_remove("all_proxy")
        .env_remove("no_proxy")
        .env("AIPERF_LAST_KUBE_BENCHMARK_PATH", &state)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    let mut child = command.spawn().expect("spawn script pty");
    child
        .stdin
        .as_mut()
        .expect("script stdin")
        .write_all(b"n\n")
        .expect("answer the prompt");
    let output = child.wait_with_output().expect("script output");
    assert_eq!(
        output.status.code(),
        Some(0),
        "declining cleanup must retain exit 0: {output:?}"
    );
    assert!(
        output.stdout.ends_with(b"Aborted.\r\n"),
        "the TTY decline must close with the oracle's exact line: {:?}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(
        !String::from_utf8_lossy(&output.stdout).contains("cleanup aborted; nothing was deleted"),
        "the interactive-only terminal statement must not appear"
    );
    let observed = mutations.lock().expect("mutation log lock");
    assert!(
        observed.is_empty(),
        "a declined prompt must not mutate the cluster: {observed:?}"
    );
    drop(observed);
    let transcript = String::from_utf8_lossy(&output.stdout);
    for line in [
        "aiperfjob done-job (Completed)",
        "aiperfsweep partial-sweep (PartiallyFailed)",
        "aiperfsweep ok-sweep (Succeeded)",
    ] {
        assert!(
            transcript.contains(line),
            "the TTY prompt must list {line:?} before asking (oracle cleanup.py:127-138):\n{transcript}"
        );
    }
    assert!(
        transcript.contains("Remove 3 benchmark(s) from namespace bench?"),
        "the prompt itself must remain:\n{transcript}"
    );
}

/// The refuse-to-delete notice (kube.rs) rides the quiet emitter —
/// with stderr's read end closed before spawn, the refusal keeps exit 0 and
/// issues no mutations (a raw `eprintln!` would panic into 101).
/// Mirrors `real_cleanup_refuses_to_delete_without_confirmation_off_tty`,
/// which covers the refusal's message on an open stderr.
#[cfg(unix)]
#[test]
fn real_cleanup_refusal_survives_spawn_closed_stderr() {
    let (server, mutations) = stub_apiserver();
    let dir = tempfile::tempdir().expect("create kubeconfig directory");
    let kubeconfig = dir.path().join("kubeconfig.yaml");
    std::fs::write(
        &kubeconfig,
        format!(
            "apiVersion: v1\nkind: Config\nclusters:\n- name: stub\n  cluster:\n    server: {server}\ncontexts:\n- name: stub\n  context:\n    cluster: stub\n    user: stub\ncurrent-context: stub\nusers:\n- name: stub\n  user: {{}}\n"
        ),
    )
    .expect("write stub kubeconfig");
    let state = dir.path().join("last_kube_benchmark.json");
    let empty_path = tempfile::tempdir().expect("create empty PATH directory");
    let mut cmd = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    cmd.args(["kube", "cleanup", "-n", "bench"])
        .env_remove("PYTHONPATH")
        .env_remove("AIPERF_PYTHON")
        .env("PATH", empty_path.path())
        .env("KUBECONFIG", &kubeconfig)
        .env_remove("HTTP_PROXY")
        .env_remove("HTTPS_PROXY")
        .env_remove("ALL_PROXY")
        .env_remove("NO_PROXY")
        .env_remove("http_proxy")
        .env_remove("https_proxy")
        .env_remove("all_proxy")
        .env_remove("no_proxy")
        .env("AIPERF_LAST_KUBE_BENCHMARK_PATH", &state)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped());
    let (read_end, write_end) = std::io::pipe().expect("pipe");
    drop(read_end);
    cmd.stderr(std::process::Stdio::from(write_end));
    let output = cmd
        .spawn()
        .expect("spawn native aiperf binary")
        .wait_with_output()
        .expect("collect cleanup output");
    assert_eq!(
        output.status.code(),
        Some(0),
        "the refusal's exit 0 must survive a spawn-closed stderr (101 would \
         mean the refusal notice panicked on EPIPE)"
    );
    let observed = mutations.lock().expect("mutation log lock");
    assert!(
        observed.is_empty(),
        "real cleanup mutated the cluster with no confirmation gate: {observed:?}"
    );
}

#[test]
fn cleanup_skips_replacement_from_list_instead_of_deleting_by_name() {
    let (server, mutations) = stub_apiserver_control(JOBS_LIST, SWEEPS_LIST, false, "replacement");
    let output = real_cleanup_output(&server, &["--force"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("Skipped AIPerfJob done-job: Replaced"),
        "{stdout}"
    );
    assert!(stdout.contains("Removed 2 benchmark(s)"), "{stdout}");
    assert!(
        !mutations
            .lock()
            .unwrap()
            .iter()
            .any(|call| call.contains("done-job"))
    );
}

#[test]
fn cleanup_reports_actual_404_409_and_partial_failure_counts_and_continues() {
    let (server, mutations) = stub_apiserver_control(JOBS_LIST, SWEEPS_LIST, false, "mixed");
    let output = real_cleanup_output(&server, &["--force"]);
    assert_eq!(output.status.code(), Some(1));
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Removed 0 benchmark(s)"), "{stdout}");
    assert!(
        stdout.contains("Skipped 2 changed or unverifiable benchmark(s); failed 1 benchmark(s)."),
        "{stdout}"
    );
    assert_eq!(
        mutations
            .lock()
            .unwrap()
            .iter()
            .filter(|call| call.starts_with("DELETE"))
            .count(),
        3
    );
}
