// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Regression controls for Kubernetes upgrade/protocol and remote-dataset
//! contracts, with oracle references pinned to ai-dynamo/aiperf at
//! da03753e8204471d88478e760821ea9bc168e235. Native port refusals and
//! controller-only dataset-acquisition disclosures deliberately differ from the Python frontend.
//!
//! Controls inspect native CLI output, resolved coordinate metadata, and raw
//! exports through the protocol-v2 process boundary. Output assertions anchor
//! the relevant semantic rather than treating an ignored flag or a fabricated
//! connectivity diagnosis as parity.

use std::fs;
use std::process::{Command, Output};

use crate::common::scrub_ambient_aiperf_env;

const BASE_BENCHMARK: &str = "benchmark:\n  model: m\n  tokenizer: {name: builtin}\n  endpoint: {url: 'http://127.0.0.1:1'}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n";

fn aiperf(args: &[&str], envs: &[(&str, &str)]) -> Output {
    let empty_path = tempfile::tempdir().expect("create empty PATH directory");
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args(args)
        .env_remove("PYTHONPATH")
        .env_remove("AIPERF_PYTHON")
        .env_remove("HTTP_PROXY")
        .env_remove("HTTPS_PROXY")
        .env_remove("ALL_PROXY")
        .env_remove("http_proxy")
        .env_remove("https_proxy")
        .env_remove("all_proxy")
        .env("NO_PROXY", "*")
        .env("no_proxy", "*")
        .env("PATH", empty_path.path());
    scrub_ambient_aiperf_env(&mut command);
    for (key, value) in envs {
        command.env(key, value);
    }
    command.output().expect("run native aiperf binary")
}

fn combined(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

/// The two public leaves that render a would-be CR without a cluster.
fn leaf_args<'a>(leaf: &'a str, config: &'a str, extra: &[&'a str]) -> Vec<&'a str> {
    let mut args = vec![
        "kube", leaf, "--config", config, "--name", "ctl", "-n", "bench",
    ];
    args.push("--operator");
    if leaf == "profile" {
        args.push("--manifest-dry-run");
    }
    args.extend_from_slice(extra);
    args
}

fn write_config(directory: &tempfile::TempDir, name: &str, content: &str) -> String {
    let path = directory.path().join(name);
    fs::write(&path, content).expect("write Config-v2 fixture");
    path.to_string_lossy().into_owned()
}

/// `spec.imagePullPolicy` is admitted case-insensitively, but the Python
/// operator accepts only the three canonical spellings. A lowercase value
/// persisted in a native-written CR would therefore be refused or fail at
/// JobSet creation. The encoder must write the canonical spelling so the CR is
/// portable in both directions.
#[test]
fn authored_image_pull_policy_is_rendered_in_its_canonical_spelling() {
    let directory = tempfile::tempdir().unwrap();
    for (authored, canonical) in [
        ("always", "Always"),
        ("IFNOTPRESENT", "IfNotPresent"),
        ("never", "Never"),
    ] {
        let config = write_config(
            &directory,
            "policy.yaml",
            &format!("schemaVersion: '2.0'\n{BASE_BENCHMARK}imagePullPolicy: {authored}\n"),
        );
        for leaf in ["generate", "profile"] {
            let output = aiperf(&leaf_args(leaf, &config, &[]), &[]);
            assert!(
                output.status.success(),
                "{leaf} {authored}: {}",
                combined(&output)
            );
            let document: serde_json::Value =
                serde_yaml::from_slice(&output.stdout).expect("rendered CR");
            assert_eq!(
                document["spec"]["imagePullPolicy"], canonical,
                "{leaf}: authored {authored:?} must render as {canonical:?}, the only spelling \
                 a rollback target still admits"
            );
        }
    }
}

/// The CRDs admit `runtime.apiPort`/`apiHost`, but a Kubernetes controller
/// binds the operator-resolved `AIPERF_K8S_PORT_API_SERVICE` and ignores the
/// authored run value, so the authored port is a silent no-op while the
/// operator's progress client dials a different one (the Python operator
/// forced `runtime.api_port` to the pinned port in `spec_converter.py`). The
/// authored value must be refused by name instead of ignored.
#[test]
fn authored_runtime_api_port_is_refused_by_name_for_kubernetes() {
    let directory = tempfile::tempdir().unwrap();
    let benchmark = BASE_BENCHMARK.replace("  phases:", "  runtime: {apiPort: 8080}\n  phases:");
    let config = write_config(
        &directory,
        "api-port.yaml",
        &format!("schemaVersion: '2.0'\n{benchmark}"),
    );
    for leaf in ["generate", "profile"] {
        let output = aiperf(&leaf_args(leaf, &config, &[]), &[]);
        let text = combined(&output);
        assert!(
            !output.status.success(),
            "{leaf}: an authored runtime.apiPort silently has no effect on the Kubernetes \
             controller and must be refused: {text}"
        );
        assert!(
            text.contains("apiPort") || text.contains("api_port"),
            "{leaf}: the refusal must name the field: {text}"
        );
    }
}

const SECRET_URLS: &str = "AIPERF_INJECTED_DATASET_URLS=dataset-urls/urls";

fn presigned_config(url: &str) -> String {
    format!(
        "schemaVersion: '2.0'\nrandomSeed: 42\nbenchmark:\n  model: m\n  tokenizer: {{name: builtin}}\n  endpoint: {{url: http://127.0.0.1:9}}\n  dataset: {{type: file, path: '{url}', sampling: sequential}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n"
    )
}

/// The Python CLI fails an expired presigned dataset URL before submission
/// (`kubernetes/remote_datasets.py::_require_unexpired_presigned_urls`,
/// reading `X-Amz-Date` + `X-Amz-Expires`). The redacted CR keeps both
/// parameters, so the check needs no secret: an expired URL must be refused
/// before submission without echoing the signature.
#[test]
fn an_expired_presigned_dataset_url_is_refused_before_submission() {
    const EXPIRED: &str = "https://bucket.test/data.jsonl?X-Amz-Date=20200101T000000Z&X-Amz-Expires=60&X-Amz-Signature=expired-signature-canary";
    let directory = tempfile::tempdir().unwrap();
    let config = write_config(&directory, "expired.yaml", &presigned_config(EXPIRED));
    for leaf in ["generate", "profile"] {
        let extra = ["--env-from-secrets", SECRET_URLS];
        let output = aiperf(&leaf_args(leaf, &config, &extra), &[]);
        let text = combined(&output);
        assert!(
            !output.status.success(),
            "{leaf}: a presigned URL that expired in 2020 was accepted: {text}"
        );
        assert!(
            text.to_ascii_lowercase().contains("expired"),
            "{leaf}: the refusal must say the signature expired: {text}"
        );
        assert!(
            !text.contains("expired-signature-canary"),
            "{leaf}: the refusal must not echo the signature: {text}"
        );
    }
}

/// Neighbour of the control above: a presigned URL with a live signature must
/// keep rendering, so a fix cannot pass by refusing every credentialed URL.
#[test]
fn a_live_presigned_dataset_url_still_renders() {
    const LIVE: &str = "https://bucket.test/data.jsonl?X-Amz-Date=20990101T000000Z&X-Amz-Expires=604800&X-Amz-Signature=live-signature-canary";
    let directory = tempfile::tempdir().unwrap();
    let config = write_config(&directory, "live.yaml", &presigned_config(LIVE));
    for leaf in ["generate", "profile"] {
        let extra = ["--env-from-secrets", SECRET_URLS];
        let output = aiperf(&leaf_args(leaf, &config, &extra), &[]);
        assert!(output.status.success(), "{leaf}: {}", combined(&output));
        assert!(
            !combined(&output).contains("live-signature-canary"),
            "{leaf}: the signature must stay redacted"
        );
    }
}

/// Python's preflight reports, per remote reference, whether the pods hold the
/// credentials the source needs (`check_remote_datasets`: a Secret-backed
/// `HF_TOKEN`/`HF_TOKEN_PATH` or a Secret at `$HF_HOME/token` for `hf://`).
/// With the Hub unreachable by policy the verdict is "could not tell", which
/// Python still prints as a warning naming the token. The native leaves print
/// no remote-dataset verdict at all.
#[test]
fn a_hugging_face_dataset_gets_a_pod_credential_verdict() {
    let directory = tempfile::tempdir().unwrap();
    let config = write_config(
        &directory,
        "hf.yaml",
        &presigned_config("hf://datasets/example-org/example-private-dataset"),
    );
    let output = aiperf(
        &leaf_args("generate", &config, &[]),
        &[("HF_HUB_OFFLINE", "1")],
    );
    let text = combined(&output);
    assert!(
        text.contains("HF_TOKEN") || text.to_ascii_lowercase().contains("hugging face token"),
        "no remote-dataset credential verdict for an hf:// reference (neither a pass, a \
         warning nor a failure mentions the pods' Hugging Face token): {text}"
    );
}

/// HTTP preview may attempt host-side resolution and defer an eligible failure.
/// Its warning must disclose controller-only acquisition, credential custody,
/// and version uncertainty without claiming independent worker acquisition.
#[test]
fn http_preview_warns_about_controller_only_acquisition_and_credential_custody() {
    let directory = tempfile::tempdir().unwrap();
    let config = write_config(
        &directory,
        "unreachable.yaml",
        &presigned_config("http://127.0.0.1:1/data.jsonl"),
    );
    let output = aiperf(&leaf_args("generate", &config, &[]), &[]);
    let text = combined(&output).to_ascii_lowercase();
    assert!(
        output.status.success(),
        "an unreachable but credential-free source must defer, not fail: {text}"
    );
    let warning = text
        .lines()
        .find(|line| {
            line.contains("warning") && line.contains("reference") && line.contains("unpinned")
        })
        .expect("remote-dataset deferral warning");
    for disclosure in [
        "controller",
        "worker group",
        "verified bytes",
        "unpinned",
        "instead of resolving the dataset url or forwarding its credentials",
    ] {
        assert!(
            warning.contains(disclosure),
            "deferral warning omitted the {disclosure:?} relationship: {warning}\nfull output: {text}"
        );
    }
}

/// The public CR (and every copy persisted from it) must not carry credentials
/// planted in recursive endpoint extras, scrape URLs or exporter/sink URLs.
/// `redact_document_credentials` covers the endpoint's key, headers, URLs,
/// proxy and templates but not these, while the exported `input_config` already
/// redacts all of them. A credential the CR cannot carry must either ride the
/// Secret-backed transport as a placeholder or be refused by name; echoing it,
/// or turning the CR into a replayable secret-complete config, is not allowed.
#[test]
fn the_public_cr_redacts_extras_scrape_urls_and_sink_urls_or_refuses_them() {
    const CANARIES: [&str; 7] = [
        "extra-key-canary",
        "extra-password-canary",
        "scrape-userinfo-canary",
        "scrape-query-canary",
        "otel-canary",
        "mlflow-canary",
        "wandb-canary",
    ];
    let directory = tempfile::tempdir().unwrap();
    let config = write_config(
        &directory,
        "redaction.yaml",
        "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  tokenizer: {name: builtin}\n  endpoint:\n    url: http://127.0.0.1:1\n    extra:\n      temperature: 0.2\n      metadata: {deep: {api_key: extra-key-canary}}\n      tools: [{auth: {password: extra-password-canary}}]\n  serverMetrics:\n    urls: ['https://user:scrape-userinfo-canary@metrics.example:9400/metrics?token=scrape-query-canary']\n  otel: {metricsUrl: 'https://collector.example/v1/metrics?token=otel-canary'}\n  mlflow: {trackingUri: 'https://user:mlflow-canary@mlflow.example'}\n  wandb: {syncUrl: 'https://wandb.example/?api_key=wandb-canary'}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n",
    );
    for leaf in ["generate", "profile"] {
        let output = aiperf(&leaf_args(leaf, &config, &[]), &[]);
        let text = combined(&output);
        let leaked: Vec<&str> = CANARIES
            .iter()
            .copied()
            .filter(|canary| text.contains(canary))
            .collect();
        assert!(
            leaked.is_empty(),
            "{leaf}: the public CR output leaked {leaked:?}: {text}"
        );
        if !output.status.success() {
            let lowered = text.to_ascii_lowercase();
            assert!(
                lowered.contains("credential") || lowered.contains("secret"),
                "{leaf}: a refusal must name the credential boundary, not fail for an \
                 unrelated reason: {text}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Invocation and CRD compatibility controls (current Python main,
// ai-dynamo/aiperf at da03753e8204471d88478e760821ea9bc168e235). Each keeps the
// native additions: only the oracle's accepted spelling is required to work.
// ---------------------------------------------------------------------------

/// `aiperf kube <leaf> ...` with no kubeconfig reachable, so a command that
/// parses reaches cluster discovery and fails there (exit 1), while a parse
/// refusal is a usage error (exit 2).
fn aiperf_without_cluster(args: &[&str]) -> Output {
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

/// The Python CRDs admit `runtime.ui: dashboard` (their default); the native
/// CRDs admit only `none`/`simple`, and Config v2 resolves a `dashboard` UI for
/// a local run. A Python-authored config carrying it is refused for Kubernetes
/// even though the operator pins every in-cluster controller to `simple`
/// anyway. `none` and `simple` stay admitted.
#[test]
fn a_dashboard_runtime_ui_is_accepted_for_kubernetes() {
    let directory = tempfile::tempdir().unwrap();
    let benchmark = BASE_BENCHMARK.replace("  phases:", "  runtime: {ui: dashboard}\n  phases:");
    let config = write_config(
        &directory,
        "ui.yaml",
        &format!("schemaVersion: '2.0'\n{benchmark}"),
    );
    for leaf in ["generate", "profile"] {
        let output = aiperf(&leaf_args(leaf, &config, &[]), &[]);
        assert!(
            output.status.success(),
            "{leaf}: runtime.ui: dashboard is an oracle-accepted value: {}",
            combined(&output)
        );
        let document: serde_json::Value =
            serde_yaml::from_slice(&output.stdout).expect("rendered CR");
        if let Some(ui) = document["spec"]["benchmark"]["runtime"]["ui"].as_str() {
            assert!(
                ["dashboard", "simple"].contains(&ui),
                "{leaf}: the rendered UI must be the authored dashboard or the in-cluster \
                 simple pin, not {ui:?}"
            );
        }
    }
}

/// The Python leaves take the target as a positional argument (`aiperf kube
/// cancel my-job`, `aiperf kube results my-job`). The native `cancel` and
/// `results` accept only `--job-id`, so those invocations are a clap usage
/// error instead of reaching the cluster. `--job-id` (and its `--name` alias)
/// must keep working.
#[test]
fn kube_cancel_and_results_accept_the_oracle_positional_job_id() {
    for leaf in ["cancel", "results"] {
        let output = aiperf_without_cluster(&["kube", leaf, "some-job", "-n", "bench"]);
        let text = combined(&output);
        assert_ne!(
            output.status.code(),
            Some(2),
            "`aiperf kube {leaf} some-job` is a usage error; the oracle's positional job id \
             must reach cluster discovery: {text}"
        );
        assert!(
            !text.contains("unexpected argument"),
            "`aiperf kube {leaf} some-job` rejected the positional argument: {text}"
        );
    }
}

/// Native attach/results bind no local forwarding socket. Nonzero ports must
/// be refused explicitly, not silently ignored or advertised as Python parity.
#[test]
fn nonzero_attach_and_results_ports_are_explicitly_refused() {
    for args in [
        [
            "kube", "attach", "--job-id", "some-job", "-p", "9091", "-n", "bench",
        ],
        [
            "kube", "results", "--job-id", "some-job", "--port", "9091", "-n", "bench",
        ],
    ] {
        let output = aiperf_without_cluster(&args);
        let text = combined(&output);
        assert_eq!(output.status.code(), Some(2), "{text}");
        assert!(text.contains("--port 9091 is not supported"), "{text}");
        assert!(text.contains("binds no local forwarding socket"), "{text}");
        assert!(!text.contains("unexpected argument"), "{text}");
    }
}

#[test]
fn zero_attach_and_results_ports_reach_cluster_discovery() {
    for args in [
        [
            "kube", "attach", "--job-id", "some-job", "-p", "0", "-n", "bench",
        ],
        [
            "kube", "results", "--job-id", "some-job", "--port", "0", "-n", "bench",
        ],
    ] {
        let output = aiperf_without_cluster(&args);
        let text = combined(&output);
        assert_ne!(
            output.status.code(),
            Some(2),
            "zero port must reach cluster discovery rather than a usage refusal: {text}"
        );
        assert!(!text.contains("unexpected argument"), "{text}");
    }
}

/// Consumer-boundary control: a persisted resolved request keeps the outer
/// identity through coordinate/trial attachment, protocol-v2 and raw export.
/// The operator's admitted-UID/epoch derivation is covered by its materializer
/// control; this does not stand in for a live cluster restart test.
#[test]
fn bound_sweep_identity_reaches_raw_exports_across_trials_and_request_recovery() {
    use std::io::{Read as _, Write as _};
    use std::process::Stdio;
    use std::time::Duration;
    use wait_timeout::ChildExt as _;

    let root = tempfile::tempdir().unwrap();
    let source = format!("schemaVersion: '2.0'\n{BASE_BENCHMARK}");
    let mut base =
        aiperf_workloads::resolve::config::materialize::materialize_config_v2_source(&source)
            .unwrap();
    base.run.cfg.transport =
        Some(serde_json::from_value(serde_json::json!({"type": "dry_run"})).unwrap());
    base.run.sweep_id = Some("bound-outer-execution-a".to_owned());
    let persisted = root.path().join("resolved-request.json");
    fs::write(&persisted, serde_json::to_vec(&base).unwrap()).unwrap();
    for (index, trial, outer) in [
        (0, 0, "bound-outer-execution-a"),
        (1, 1, "bound-outer-execution-a"),
        (0, 0, "bound-outer-execution-a"),
        (0, 0, "bound-outer-execution-b"),
    ] {
        // Re-read the persisted request on every pass, including the repeated
        // coordinate/trial: no per-coordinate or per-process identity mint.
        let mut request: aiperf_core::protocol::runner_v2::RunRequestV2 =
            serde_json::from_slice(&fs::read(&persisted).unwrap()).unwrap();
        if outer == "bound-outer-execution-b" {
            request.run.sweep_id = Some(outer.to_owned());
        }
        let mut request = aiperf_workloads::resolve::config::materialize::attach_static_variation(
            request,
            index,
            format!("cell-{index}"),
            std::collections::BTreeMap::new(),
        )
        .unwrap();
        aiperf_workloads::resolve::config::materialize::assign_static_sweep_trial(
            &mut request,
            trial,
            Some(42),
            true,
            false,
            false,
        )
        .unwrap();
        assert_eq!(request.run.sweep_id.as_deref(), Some(outer));
        let output_dir = tempfile::tempdir_in(root.path()).unwrap();
        request.run.artifact_dir = output_dir.path().to_path_buf();
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        scrub_ambient_aiperf_env(&mut command);
        let mut child = command
            .arg("--execute-v2")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        serde_json::to_writer(&mut stdin, &request).unwrap();
        stdin.write_all(b"\n").unwrap();
        stdin.flush().unwrap();
        let mut stdout = child.stdout.take().unwrap();
        let stdout = std::thread::spawn(move || {
            let mut bytes = Vec::new();
            stdout.read_to_end(&mut bytes).unwrap();
            bytes
        });
        let mut stderr = child.stderr.take().unwrap();
        let stderr = std::thread::spawn(move || {
            let mut bytes = Vec::new();
            stderr.read_to_end(&mut bytes).unwrap();
            bytes
        });
        let status = child.wait_timeout(Duration::from_secs(30)).unwrap();
        let timed_out = status.is_none();
        let status = status.unwrap_or_else(|| {
            child.kill().unwrap();
            child.wait().unwrap()
        });
        drop(stdin);
        let stdout = stdout.join().unwrap();
        let stderr = stderr.join().unwrap();
        assert!(
            !timed_out && status.success(),
            "status {status}: {} {}",
            String::from_utf8_lossy(&stdout),
            String::from_utf8_lossy(&stderr)
        );
        let raw = fs::read_to_string(output_dir.path().join("profile_export_aiperf.json"))
            .expect("raw exported summary");
        let summary: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(summary["run_info"]["sweep_id"], outer, "{raw}");
        assert_eq!(summary["run_info"]["trial"], trial, "{raw}");
    }
}

/// The oracle gives every plan a fresh UUID `sweep_id`, shared by every run of
/// that plan. The native static-sweep coordinate attachment stamps one constant
/// string on every coordinate of every plan, so two unrelated Kubernetes sweeps
/// are indistinguishable by sweep id in their exports.
#[test]
fn static_sweep_coordinates_do_not_carry_a_constant_sweep_id() {
    let source = "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint: {url: 'http://127.0.0.1:1'}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n";
    let request =
        aiperf_workloads::resolve::config::materialize::materialize_config_v2_source(source)
            .expect("materialize the base run");
    let attached = aiperf_workloads::resolve::config::materialize::attach_static_variation(
        request,
        0,
        "concurrency=1".to_owned(),
        std::collections::BTreeMap::new(),
    )
    .expect("attach a static coordinate");
    assert_ne!(
        attached.run.sweep_id.as_deref(),
        Some("native-kubernetes-static"),
        "every static coordinate of every plan carries the same constant sweep id"
    );
}
