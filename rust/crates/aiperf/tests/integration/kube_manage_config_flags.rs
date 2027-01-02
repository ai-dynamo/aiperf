// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Oracle-parity witness for the management leaves' kubeconfig/context
//! spellings (later extended to the remaining verbs). The
//! pinned oracle (ai-dynamo/aiperf @ 62510dc2b) gives every management verb
//! the shared `KubeManageOptions` flags `--kubeconfig` and `--kube-context`
//! (consumed by cleanup, list, logs, results,
//! results-list-runs, preflight and debug, and by cancel, attach, shutdown and
//! dashboard). Each verb accepts both spellings. Each test drives the compiled binary against a
//! recording stub apiserver and proves the flags reach the client config:
//! the stub sees the request (flag-selected server), a bogus
//! `--kube-context` fails closed before any cluster contact, and the flag
//! wins over a dead `KUBECONFIG` env var.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::{Command, Output};

/// Canned inventory both list-shaped verbs consume: one terminal job.
const JOBS_LIST: &str = r#"{
  "apiVersion": "aiperf.nvidia.com/v1alpha1",
  "kind": "AIPerfJobList",
  "metadata": {"resourceVersion": "1"},
  "items": [
    {"apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
     "metadata": {"name": "done-job", "namespace": "bench", "uid": "u1", "resourceVersion": "11"},
     "status": {"phase": "Completed"}}
  ]
}"#;

const SWEEPS_LIST: &str = r#"{
  "apiVersion": "aiperf.nvidia.com/v1alpha1",
  "kind": "AIPerfSweepList",
  "metadata": {"resourceVersion": "1"},
  "items": []
}"#;

/// A recording stub apiserver: serves the canned CR inventories, 404s
/// everything else, and logs every request line it receives.
fn stub_apiserver() -> (String, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub apiserver");
    let addr = listener.local_addr().expect("stub apiserver address");
    let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let worker_requests = requests.clone();
    std::thread::spawn(move || {
        while let Ok((mut stream, _)) = listener.accept() {
            let mut buffer = [0_u8; 4096];
            let Ok(read) = stream.read(&mut buffer) else {
                continue;
            };
            let request = String::from_utf8_lossy(&buffer[..read]).to_string();
            let path = request
                .split_whitespace()
                .nth(1)
                .unwrap_or_default()
                .to_string();
            let method = request
                .split_whitespace()
                .next()
                .unwrap_or_default()
                .to_string();
            worker_requests
                .lock()
                .expect("request log lock")
                .push(format!("{method} {path}"));
            let (status, body) = if path.contains("/apis/aiperf.nvidia.com/")
                && path.contains("aiperfjobs")
            {
                ("200 OK", JOBS_LIST)
            } else if path.contains("/apis/aiperf.nvidia.com/") && path.contains("aiperfsweeps") {
                ("200 OK", SWEEPS_LIST)
            } else {
                (
                    "404 Not Found",
                    r#"{"kind":"Status","apiVersion":"v1","status":"Failure","code":404}"#,
                )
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
    (format!("http://{addr}"), requests)
}

/// Write a stub kubeconfig and return its tempdir guard + path. When
/// `dead_current` holds, the current context points at a dead cluster and
/// the working cluster is reachable only through the named `stub` context.
fn write_kubeconfig(server: &str, dead_current: bool) -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().expect("create kubeconfig directory");
    let kubeconfig = dir.path().join("kubeconfig.yaml");
    let (clusters, contexts, current) = if dead_current {
        (
            format!(
                "- name: stub\n  cluster:\n    server: {server}\n- name: dead\n  cluster:\n    server: http://127.0.0.1:1\n"
            ),
            "- name: stub\n  context:\n    cluster: stub\n    user: stub\n    namespace: bench\n- name: dead\n  context:\n    cluster: dead\n    user: dead\n    namespace: bench\n".to_string(),
            "dead",
        )
    } else {
        (
            format!("- name: stub\n  cluster:\n    server: {server}\n"),
            "- name: stub\n  context:\n    cluster: stub\n    user: stub\n    namespace: bench\n"
                .to_string(),
            "stub",
        )
    };
    std::fs::write(
        &kubeconfig,
        format!(
            "apiVersion: v1\nkind: Config\nclusters:\n{clusters}contexts:\n{contexts}current-context: {current}\nusers:\n- name: stub\n  user: {{}}\n- name: dead\n  user: {{}}\n"
        ),
    )
    .expect("write stub kubeconfig");
    (dir, kubeconfig)
}

/// Invoke the compiled binary with a scrubbed environment: no Python, empty
/// PATH, no ambient proxies, no KUBECONFIG env unless the caller sets one.
fn run_leaf(args: &[&str], kubeconfig_env: Option<&std::path::Path>) -> Output {
    let unreachable_home = tempfile::tempdir().expect("create unreachable HOME");
    run_leaf_in_home(args, unreachable_home.path(), kubeconfig_env)
}

/// [`run_leaf`] with a caller-chosen HOME (tilde-expansion tests).
fn run_leaf_in_home(
    args: &[&str],
    home: &std::path::Path,
    kubeconfig_env: Option<&std::path::Path>,
) -> Output {
    let empty_path = tempfile::tempdir().expect("create empty PATH directory");
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args(args)
        .env_remove("PYTHONPATH")
        .env_remove("AIPERF_PYTHON")
        .env("PATH", empty_path.path())
        .env("HOME", home)
        .env_remove("KUBECONFIG")
        .env_remove("HTTP_PROXY")
        .env_remove("HTTPS_PROXY")
        .env_remove("ALL_PROXY")
        .env_remove("NO_PROXY")
        .env_remove("http_proxy")
        .env_remove("https_proxy")
        .env_remove("all_proxy")
        .env_remove("no_proxy");
    if let Some(path) = kubeconfig_env {
        command.env("KUBECONFIG", path);
    }
    command.output().expect("run native aiperf binary")
}

/// The flag reached the client config: no usage error, and the stub saw at
/// least one request. Verbs whose backend the stub cannot fully serve still
/// prove selection by contacting it.
fn assert_flag_reaches_client(verb_args: &[&str], requests: &[String], output: &Output) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_ne!(
        output.status.code(),
        Some(2),
        "{verb_args:?} must accept --kubeconfig/--kube-context: {stderr}"
    );
    assert!(
        !stderr.contains("unexpected argument"),
        "{verb_args:?} must not refuse the oracle spellings: {stderr}"
    );
    assert!(
        !requests.is_empty(),
        "{verb_args:?} must reach the flag-selected apiserver; the stub saw no request (stderr: {stderr})"
    );
}

#[test]
fn cleanup_kubeconfig_flag_reaches_the_selected_cluster() {
    let (server, requests) = stub_apiserver();
    let (_dir, kubeconfig) = write_kubeconfig(&server, false);
    let output = run_leaf(
        &[
            "kube",
            "cleanup",
            "--manifest-dry-run",
            "-n",
            "bench",
            "--kubeconfig",
            kubeconfig.to_str().expect("kubeconfig path is UTF-8"),
        ],
        None,
    );
    let requests = requests.lock().expect("request log lock");
    assert_flag_reaches_client(&["kube", "cleanup"], &requests, &output);
    assert_eq!(
        output.status.code(),
        Some(0),
        "cleanup preview succeeds against the stub: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn list_kubeconfig_flag_reaches_the_selected_cluster() {
    let (server, requests) = stub_apiserver();
    let (_dir, kubeconfig) = write_kubeconfig(&server, false);
    let output = run_leaf(
        &[
            "kube",
            "list",
            "-n",
            "bench",
            "--kubeconfig",
            kubeconfig.to_str().expect("kubeconfig path is UTF-8"),
        ],
        None,
    );
    let requests = requests.lock().expect("request log lock");
    assert_flag_reaches_client(&["kube", "list"], &requests, &output);
    assert_eq!(
        output.status.code(),
        Some(0),
        "list succeeds against the stub: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// The scoped-list spelling inherits the active context's namespace when it
/// sets one (oracle `_resolve_list_namespace` →
/// `resolve_benchmark_namespace`): no `-n`, and the stub sees the namespaced
/// path.
#[test]
fn list_scoped_inherits_the_context_namespace() {
    let (server, requests) = stub_apiserver();
    let (_dir, kubeconfig) = write_kubeconfig(&server, false);
    let output = run_leaf(
        &[
            "kube",
            "list",
            "--no-all-namespaces",
            "--kubeconfig",
            kubeconfig.to_str().expect("kubeconfig path is UTF-8"),
        ],
        None,
    );
    let requests = requests.lock().expect("request log lock");
    assert_eq!(
        output.status.code(),
        Some(0),
        "scoped list inherits the context namespace: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        requests
            .iter()
            .any(|line| line.contains("/namespaces/bench/")),
        "scoped list targets the context namespace: {requests:?}"
    );
}

#[test]
fn logs_kubeconfig_flag_reaches_the_selected_cluster() {
    let (server, requests) = stub_apiserver();
    let (_dir, kubeconfig) = write_kubeconfig(&server, false);
    let output = run_leaf(
        &[
            "kube",
            "logs",
            "done-job",
            "-n",
            "bench",
            "--kubeconfig",
            kubeconfig.to_str().expect("kubeconfig path is UTF-8"),
        ],
        None,
    );
    let requests = requests.lock().expect("request log lock");
    assert_flag_reaches_client(&["kube", "logs"], &requests, &output);
}

#[test]
fn results_kubeconfig_flag_reaches_the_selected_cluster() {
    let (server, requests) = stub_apiserver();
    let (_dir, kubeconfig) = write_kubeconfig(&server, false);
    let output = run_leaf(
        &[
            "kube",
            "results",
            "--job-id",
            "done-job",
            "-n",
            "bench",
            "--kubeconfig",
            kubeconfig.to_str().expect("kubeconfig path is UTF-8"),
        ],
        None,
    );
    let requests = requests.lock().expect("request log lock");
    assert_flag_reaches_client(&["kube", "results"], &requests, &output);
}

#[test]
fn results_list_runs_kubeconfig_flag_reaches_the_selected_cluster() {
    let (server, requests) = stub_apiserver();
    let (_dir, kubeconfig) = write_kubeconfig(&server, false);
    let output = run_leaf(
        &[
            "kube",
            "results",
            "list-runs",
            "--job-id",
            "done-job",
            "-n",
            "bench",
            "--kubeconfig",
            kubeconfig.to_str().expect("kubeconfig path is UTF-8"),
        ],
        None,
    );
    let requests = requests.lock().expect("request log lock");
    assert_flag_reaches_client(&["kube", "results", "list-runs"], &requests, &output);
}

#[test]
fn preflight_kubeconfig_flag_reaches_the_selected_cluster() {
    let (server, requests) = stub_apiserver();
    let (_dir, kubeconfig) = write_kubeconfig(&server, false);
    let output = run_leaf(
        &[
            "kube",
            "preflight",
            "-n",
            "bench",
            "--kubeconfig",
            kubeconfig.to_str().expect("kubeconfig path is UTF-8"),
        ],
        None,
    );
    let requests = requests.lock().expect("request log lock");
    assert_flag_reaches_client(&["kube", "preflight"], &requests, &output);
}

#[test]
fn debug_kubeconfig_flag_reaches_the_selected_cluster() {
    let (server, requests) = stub_apiserver();
    let (_dir, kubeconfig) = write_kubeconfig(&server, false);
    let output = run_leaf(
        &[
            "kube",
            "debug",
            "-n",
            "bench",
            "--kubeconfig",
            kubeconfig.to_str().expect("kubeconfig path is UTF-8"),
        ],
        None,
    );
    let requests = requests.lock().expect("request log lock");
    assert_flag_reaches_client(&["kube", "debug"], &requests, &output);
}

/// A bogus `--kube-context` fails closed BEFORE any cluster contact. With an
/// explicit `-n` the namespace read is bypassed, so the rejection comes from
/// the credential reload source's selection validation
/// (kube_client/credential_source.rs `ReloadSource::capture`), whose
/// diagnostic is the sanitized generic selection error — unlike the oracle,
/// which names the missing context; only the native refusal prefix is pinned
/// here.
#[test]
fn kube_context_bogus_name_fails_closed_before_cluster_contact() {
    let (server, requests) = stub_apiserver();
    let (_dir, kubeconfig) = write_kubeconfig(&server, false);
    let output = run_leaf(
        &[
            "kube",
            "cleanup",
            "--manifest-dry-run",
            "-n",
            "bench",
            "--kubeconfig",
            kubeconfig.to_str().expect("kubeconfig path is UTF-8"),
            "--kube-context",
            "bogus",
        ],
        None,
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_ne!(
        output.status.code(),
        Some(0),
        "a bogus context must not silently select another: {stderr}"
    );
    assert!(
        stderr.contains("cannot load selected Kubernetes configuration/context"),
        "the refusal names the failed selection (kube_client/credential_source.rs): {stderr}"
    );
    assert!(
        requests.lock().expect("request log lock").is_empty(),
        "no cluster contact may happen with an invalid selected context"
    );
}

/// The flag value is an oracle-shaped source list (pinned kubernetes_asyncio):
/// `:`-separated entries, missing entries
/// skipped while any sibling exists.
#[test]
fn kubeconfig_flag_accepts_a_path_list_and_skips_missing_entries() {
    let (server, requests) = stub_apiserver();
    let (_dir, kubeconfig) = write_kubeconfig(&server, false);
    let missing = _dir.path().join("missing.yaml");
    let list = format!(
        "{}:{}",
        missing.to_str().expect("path is UTF-8"),
        kubeconfig.to_str().expect("path is UTF-8")
    );
    let output = run_leaf(
        &[
            "kube",
            "cleanup",
            "--manifest-dry-run",
            "-n",
            "bench",
            "--kubeconfig",
            &list,
        ],
        None,
    );
    let requests = requests.lock().expect("request log lock");
    assert_flag_reaches_client(&["kube", "cleanup"], &requests, &output);
    assert_eq!(
        output.status.code(),
        Some(0),
        "a missing list entry is skipped while the working sibling loads: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// A leading `~` in the flag expands to the user's home (the oracle's
/// `os.path.expanduser` semantics).
#[test]
fn kubeconfig_flag_expands_tilde() {
    let (server, requests) = stub_apiserver();
    let home = tempfile::tempdir().expect("create HOME");
    let (_dir, kubeconfig) = write_kubeconfig(&server, false);
    let home_config = home.path().join("kc.yaml");
    std::fs::copy(&kubeconfig, &home_config).expect("place kubeconfig under HOME");
    let output = run_leaf_in_home(
        &[
            "kube",
            "cleanup",
            "--manifest-dry-run",
            "-n",
            "bench",
            "--kubeconfig",
            "~/kc.yaml",
        ],
        home.path(),
        None,
    );
    let requests = requests.lock().expect("request log lock");
    assert_flag_reaches_client(&["kube", "cleanup"], &requests, &output);
    assert_eq!(
        output.status.code(),
        Some(0),
        "a tilde-led kubeconfig path expands and loads: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// An explicit but EMPTY `--kubeconfig` (or separator-only list) is not the
/// absent case: it fails closed with a named refusal BEFORE any contact —
/// it must not collapse into the ambient `KUBECONFIG`/`~/.kube/config`
/// source (the oracle skips empty entries but never substitutes
/// another source).
#[test]
fn kubeconfig_empty_flag_fails_closed_without_ambient_fallback() {
    let (server, requests) = stub_apiserver();
    let (_dir, kubeconfig) = write_kubeconfig(&server, false);
    for flag in ["--kubeconfig=", "--kubeconfig=::"] {
        // The env points at the WORKING stub: if the empty flag silently
        // degraded to the ambient source, the run would succeed and contact
        // it — exactly the authority substitution being pinned against.
        let output = run_leaf(
            &["kube", "cleanup", "--manifest-dry-run", "-n", "bench", flag],
            Some(&kubeconfig),
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_ne!(
            output.status.code(),
            Some(0),
            "{flag} must not silently select the ambient source: {stderr}"
        );
        assert!(
            stderr.contains("the selected configuration source is empty"),
            "{flag} refusal names the empty selection: {stderr}"
        );
        assert!(
            requests.lock().expect("request log lock").is_empty(),
            "{flag} must fail before any cluster contact"
        );
    }
}

/// A multi-file `--kubeconfig` list follows the oracle's merge: named
/// entries keep the first file's definition, but `current-context` is
/// overwritten by each file that sets it — the LAST writer wins (pinned
/// kubernetes_asyncio), so with no explicit
/// `--kube-context` the run targets the second file's cluster.
#[test]
fn kubeconfig_list_current_context_is_last_writer_wins() {
    let (server, requests) = stub_apiserver();
    let dir = tempfile::tempdir().expect("create kubeconfig directory");
    // First file: current-context points at a DEAD cluster. Second file:
    // current-context points at the working stub (namespace bench).
    let first = dir.path().join("a.yaml");
    std::fs::write(
        &first,
        "apiVersion: v1\nkind: Config\nclusters:\n- name: dead\n  cluster:\n    server: http://127.0.0.1:1\ncontexts:\n- name: dead\n  context:\n    cluster: dead\n    user: dead\ncurrent-context: dead\nusers:\n- name: dead\n  user: {}\n",
    )
    .expect("write first kubeconfig");
    let second = dir.path().join("b.yaml");
    std::fs::write(
        &second,
        format!(
            "apiVersion: v1\nkind: Config\nclusters:\n- name: stub\n  cluster:\n    server: {server}\ncontexts:\n- name: stub\n  context:\n    cluster: stub\n    user: stub\n    namespace: bench\ncurrent-context: stub\nusers:\n- name: stub\n  user: {{}}\n"
        ),
    )
    .expect("write second kubeconfig");
    let list = format!(
        "{}:{}",
        first.to_str().expect("path is UTF-8"),
        second.to_str().expect("path is UTF-8")
    );
    // No -n and no --kube-context: the merged current-context (last writer)
    // selects both the cluster and the namespace.
    let output = run_leaf(
        &[
            "kube",
            "cleanup",
            "--manifest-dry-run",
            "--kubeconfig",
            &list,
        ],
        None,
    );
    let requests = requests.lock().expect("request log lock");
    assert_flag_reaches_client(&["kube", "cleanup"], &requests, &output);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the last file's current-context wins, reaching the working cluster: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// A second file whose YAML carries `current-context:` with a NULL value
/// still overwrites (the oracle overwrites on key PRESENCE — pinned
/// kubernetes_asyncio), so the merged
/// selection has no current context and every consumer fails closed with
/// zero cluster contact — it must NOT silently keep the first file's
/// authority. Two pins, one per merge consumer:
/// the async client load (`ReloadSource`/`Files::read`) with `-n` given, and
/// the sync namespace resolution (`selected_local`/`read_selected_merged`)
/// without it. The first file's context is fully usable (working recording
/// cluster + namespace), so a merge that wrongly retained it would reach the
/// stub and succeed — the zero-contact assertion is non-vacuous.
#[test]
fn kubeconfig_list_null_current_context_fails_closed_at_both_consumers() {
    let (server, requests) = stub_apiserver();
    let dir = tempfile::tempdir().expect("create kubeconfig directory");
    let first = dir.path().join("a.yaml");
    std::fs::write(
        &first,
        format!(
            "apiVersion: v1\nkind: Config\nclusters:\n- name: first\n  cluster:\n    server: {server}\ncontexts:\n- name: first\n  context:\n    cluster: first\n    user: first\n    namespace: bench\ncurrent-context: first\nusers:\n- name: first\n  user: {{}}\n"
        ),
    )
    .expect("write first kubeconfig");
    // The second file nulls current-context explicitly (key present).
    let second = dir.path().join("b.yaml");
    std::fs::write(
        &second,
        "apiVersion: v1\nkind: Config\nclusters: []\ncontexts: []\ncurrent-context:\nusers: []\n",
    )
    .expect("write second kubeconfig");
    let list = format!(
        "{}:{}",
        first.to_str().expect("path is UTF-8"),
        second.to_str().expect("path is UTF-8")
    );

    // Merge consumer 1: the async client load (context resolution refuses
    // the cleared current-context; -n keeps namespace out of the way).
    let output = run_leaf(
        &[
            "kube",
            "cleanup",
            "--manifest-dry-run",
            "-n",
            "bench",
            "--kubeconfig",
            &list,
        ],
        None,
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_ne!(
        output.status.code(),
        Some(0),
        "an explicit null current-context must not keep the first file's authority: {stderr}"
    );
    assert!(
        stderr.contains("selected Kubernetes context is unset"),
        "the refusal names the unset context: {stderr}"
    );
    assert!(
        requests.lock().expect("request log lock").is_empty(),
        "no cluster contact may happen with a nulled current-context"
    );

    // Merge consumer 2: the sync namespace resolution (no -n): the merged
    // config has no current context, so no namespace can be inherited.
    let output = run_leaf(
        &[
            "kube",
            "cleanup",
            "--manifest-dry-run",
            "--kubeconfig",
            &list,
        ],
        None,
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_ne!(
        output.status.code(),
        Some(0),
        "namespace resolution must refuse: {stderr}"
    );
    assert!(
        stderr.contains("does not set one"),
        "the refusal names the missing context namespace: {stderr}"
    );
    assert!(
        requests.lock().expect("request log lock").is_empty(),
        "no cluster contact may happen with a nulled current-context"
    );
}

/// The flag beats the env: a dead `KUBECONFIG` is ignored when
/// `--kubeconfig` selects the working stub, and `--kube-context` picks the
/// working context over the current one (also inheriting its namespace, so
/// no `-n` is passed).
#[test]
fn kubeconfig_flag_and_context_override_env_and_current_context() {
    let (server, requests) = stub_apiserver();
    let (_dir, kubeconfig) = write_kubeconfig(&server, true);
    let dead_dir = tempfile::tempdir().expect("create dead kubeconfig directory");
    let dead = dead_dir.path().join("dead.yaml");
    std::fs::write(
        &dead,
        "apiVersion: v1\nkind: Config\nclusters:\n- name: dead\n  cluster:\n    server: http://127.0.0.1:1\ncontexts:\n- name: dead\n  context:\n    cluster: dead\n    user: dead\ncurrent-context: dead\nusers:\n- name: dead\n  user: {}\n",
    )
    .expect("write dead kubeconfig");
    let output = run_leaf(
        &[
            "kube",
            "cleanup",
            "--manifest-dry-run",
            "--kubeconfig",
            kubeconfig.to_str().expect("kubeconfig path is UTF-8"),
            "--kube-context",
            "stub",
        ],
        Some(&dead),
    );
    let requests = requests.lock().expect("request log lock");
    assert_flag_reaches_client(&["kube", "cleanup"], &requests, &output);
    assert_eq!(
        output.status.code(),
        Some(0),
        "the flag-selected context reaches the working cluster: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// `cancel` accepts the spellings and the flag-selected cluster
/// sees the cancellation request.
#[test]
fn cancel_kubeconfig_flag_reaches_the_selected_cluster() {
    let (server, requests) = stub_apiserver();
    let (_dir, kubeconfig) = write_kubeconfig(&server, false);
    let output = run_leaf(
        &[
            "kube",
            "cancel",
            "--job-id",
            "done-job",
            "--kind",
            "job",
            "-n",
            "bench",
            "--kubeconfig",
            kubeconfig.to_str().expect("kubeconfig path is UTF-8"),
        ],
        None,
    );
    let requests = requests.lock().expect("request log lock");
    assert_flag_reaches_client(&["kube", "cancel"], &requests, &output);
}

/// `attach` accepts the spellings and the flag-selected cluster
/// sees the controller lookup.
#[test]
fn attach_kubeconfig_flag_reaches_the_selected_cluster() {
    let (server, requests) = stub_apiserver();
    let (_dir, kubeconfig) = write_kubeconfig(&server, false);
    let output = run_leaf(
        &[
            "kube",
            "attach",
            "--job-id",
            "done-job",
            "-n",
            "bench",
            "--kubeconfig",
            kubeconfig.to_str().expect("kubeconfig path is UTF-8"),
        ],
        None,
    );
    let requests = requests.lock().expect("request log lock");
    assert_flag_reaches_client(&["kube", "attach"], &requests, &output);
}

/// `shutdown` accepts the spellings and the flag-selected cluster
/// sees the controller shutdown request.
#[test]
fn shutdown_kubeconfig_flag_reaches_the_selected_cluster() {
    let (server, requests) = stub_apiserver();
    let (_dir, kubeconfig) = write_kubeconfig(&server, false);
    let output = run_leaf(
        &[
            "kube",
            "shutdown",
            "--job-id",
            "done-job",
            "-n",
            "bench",
            "--kubeconfig",
            kubeconfig.to_str().expect("kubeconfig path is UTF-8"),
        ],
        None,
    );
    let requests = requests.lock().expect("request log lock");
    assert_flag_reaches_client(&["kube", "shutdown"], &requests, &output);
}

/// `dashboard` accepts the spellings and the flag-selected cluster
/// sees the operator-service discovery.
#[test]
fn dashboard_kubeconfig_flag_reaches_the_selected_cluster() {
    let (server, requests) = stub_apiserver();
    let (_dir, kubeconfig) = write_kubeconfig(&server, false);
    let output = run_leaf(
        &[
            "kube",
            "dashboard",
            "--kubeconfig",
            kubeconfig.to_str().expect("kubeconfig path is UTF-8"),
        ],
        None,
    );
    let requests = requests.lock().expect("request log lock");
    assert_flag_reaches_client(&["kube", "dashboard"], &requests, &output);
}
