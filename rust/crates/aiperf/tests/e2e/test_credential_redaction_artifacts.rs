// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Artifact-level credential-redaction acceptance tests.
//!
//! Each test plants unique sentinel credentials in CLI-authored values, runs a
//! real profile against the in-process mock, and greps every file under the
//! artifact directory (plus stdout and the captured MLflow/W&B payloads) for
//! the sentinels. A sentinel that survives anywhere it should not is a leak.
//! The keep-raw `inputs.json` payload policy these tests reference lives in
//! `aiperf_results::records::writers::write_inputs_json`.

use crate::common;
use common::*;

use std::path::Path;

/// Sentinels (request-body extra inputs).
const EXTRA_1: &str = "PLANTED-EXTRA-SECRET-1";
const EXTRA_2: &str = "PLANTED-EXTRA-SECRET-2";
const EXTRA_3: &str = "PLANTED-EXTRA-SECRET-3";
/// A credentialed URL under a benign extra key.
const EXTRA_URL: &str = "PLANTED-EXTRA-SECRET-4";
/// A credential nested inside a provider object.
const EXTRA_NESTED: &str = "PLANTED-EXTRA-SECRET-5";
/// A credential behind `": "`-shaped JSON string content (a regex bypass).
const EXTRA_BYPASS: &str = "PLANTED-EXTRA-SECRET-6";
/// An underscore-spelled credential key.
const EXTRA_UNDERSCORE: &str = "PLANTED-EXTRA-SECRET-7";

/// Sentinels (URL query and userinfo credentials).
const QUERY_1: &str = "PLANTED-QUERY-SECRET-1";
const SM_QUERY: &str = "PLANTED-SM-SECRET-1";
const SM_QUERY_SCHEMELESS: &str = "PLANTED-SM-SECRET-2";
const SM_USERINFO: &str = "PLANTED-SM-SECRET-3";
const GPU_QUERY: &str = "PLANTED-GPU-SECRET-1";
const OTEL_QUERY: &str = "PLANTED-OTEL-SECRET-1";
const MLFLOW_QUERY: &str = "PLANTED-MLFLOW-SECRET-1";
const WANDB_QUERY: &str = "PLANTED-WANDB-SECRET-1";
const SM_USERINFO_SCHEMELESS: &str = "PLANTED-SM-SECRET-4";

/// Recursively assert that no file under `dir` contains any `secret`, except
/// files named in `allowed` (matched by file name), which are skipped.
fn assert_secrets_absent(dir: &Path, secrets: &[&str], allowed: &[&str]) {
    fn walk(dir: &Path, files: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).expect("read artifact dir") {
            let path = entry.expect("artifact entry").path();
            if path.is_dir() {
                walk(&path, files);
            } else if path.is_file() {
                files.push(path);
            }
        }
    }
    let mut files = Vec::new();
    walk(dir, &mut files);
    assert!(!files.is_empty(), "artifact dir produced no files");
    for path in files {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if allowed.contains(&name) {
            continue;
        }
        let content = std::fs::read(&path).expect("read artifact file");
        let text = String::from_utf8_lossy(&content);
        for secret in secrets {
            assert!(
                !text.contains(secret),
                "credential leaked into artifact {}",
                path.display()
            );
        }
    }
}

/// Environment-derived provenance survives the ordinary profile/execute process boundary.
#[cfg(unix)]
#[tokio::test]
async fn test_benign_header_private_provenance_survives_profile_handoff() {
    const SECRET: &str = "PRIVATE-PROFILE-TENANT-CANARY-8b62";
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 8,
        ..MockServerConfig::default()
    })
    .await;
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("private-header.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: {DEFAULT_MODEL}\n  endpoint:\n    type: chat\n    url: {}\n    streaming: true\n    headers:\n      X-Tenant: '${{DB_PASSWORD}}'\n      X-Custom-Tracking: trace-safe\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, requests: 2, concurrency: 1}}\n",
            h.mock.url
        ),
    )
    .unwrap();
    let result = h.run_env(
        &format!(
            "--config '{}' --tokenizer builtin --export-level raw --ui none",
            config.display()
        ),
        &[("DB_PASSWORD", SECRET)],
    );
    assert!(result.success(), "{}", result.stderr);
    let captures = h.mock.state.request_captures();
    let inference: Vec<_> = captures
        .iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .collect();
    assert_eq!(inference.len(), 2);
    for capture in inference {
        assert_eq!(capture.header("X-Tenant"), Some(SECRET.as_bytes()));
    }
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), 2);
    for record in records {
        assert_eq!(
            record["request_headers"]["x-tenant"],
            aiperf_core::model::exchange::redact::ENV_REDACTED_VALUE
        );
        assert_eq!(record["request_headers"]["x-custom-tracking"], "trace-safe");
    }
    assert!(!result.stdout.contains(SECRET));
    assert!(!result.stderr.contains(SECRET));
    assert_secrets_absent(h.artifact_path(), &[SECRET], &[]);
}

/// The exported summary's input_config redacts a benign-named header whose
/// value came from the environment: the exact restored value is replaced by the
/// redaction marker in the exported copy, while dispatch still receives it.
#[cfg(unix)]
#[tokio::test]
async fn test_benign_header_env_secret_redacted_in_exported_input_config() {
    const SECRET: &str = "PRIVATE-EXPORT-TENANT-CANARY-7f31";
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 8,
        ..MockServerConfig::default()
    })
    .await;
    let config_dir = tempfile::tempdir().unwrap();
    let config = config_dir.path().join("private-header.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: {DEFAULT_MODEL}\n  endpoint:\n    type: chat\n    url: {}\n    streaming: true\n    headers:\n      X-Tenant: '${{DB_PASSWORD}}'\n      X-Custom-Tracking: trace-safe\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, requests: 2, concurrency: 1}}\n",
            h.mock.url
        ),
    )
    .unwrap();
    let result = h.run_env(
        &format!(
            "--config '{}' --tokenizer builtin --export-level raw --ui none",
            config.display()
        ),
        &[("DB_PASSWORD", SECRET)],
    );
    assert!(result.success(), "{}", result.stderr);
    // Dispatch received the real secret.
    let captures = h.mock.state.request_captures();
    let inference: Vec<_> = captures
        .iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .collect();
    assert_eq!(inference.len(), 2);
    for capture in inference {
        assert_eq!(capture.header("X-Tenant"), Some(SECRET.as_bytes()));
    }
    // The exported summary's input_config redacts the exact env-sourced value
    // under its benign header name, and leaves the benign header alone.
    let export = result.artifacts.json();
    let headers = &export["input_config"]["endpoint"]["headers"];
    assert_eq!(
        headers["X-Tenant"],
        aiperf_core::model::exchange::redact::ENV_REDACTED_VALUE,
        "env-sourced benign header leaked into the exported input_config"
    );
    assert_eq!(headers["X-Custom-Tracking"], "trace-safe");
    assert_secrets_absent(h.artifact_path(), &[SECRET], &[]);
}

/// Config exports and captured request headers share the pinned oracle matcher.
#[tokio::test]
async fn test_custom_auth_headers_redacted_in_every_artifact() {
    let names = [
        "authorization",
        "proxy-authorization",
        "x-api-key",
        "api-key",
        "ocp-apim-subscription-key",
        "x-goog-api-key",
        "x-functions-key",
        "aeg-sas-key",
        "x-amz-security-token",
        "cookie",
        "set-cookie",
        "x-auth-token",
        "x-access-token",
        "x-session-token",
        "x-csrf-token",
        "x-xsrf-token",
        "X-Custom-Auth",
        "X-Custom-Token",
        "X-Custom-Secret",
        "X-Custom-Password",
        "X-Custom-Passwd",
        "X-Custom-Credential",
        "X-Custom-Cookie",
        "X-Custom-Apikey",
        "X-Custom-Api-Key",
        "X-Custom-Api_Key",
        "X-Custom-Session",
        "X-Custom-Signature",
        "X-Custom-Sas-Key",
        "X-Custom-Access-Key",
        "X-Custom-Private-Key",
    ];
    let secrets: Vec<String> = (0..names.len())
        .map(|index| format!("REDACTION-CANARY-{index:02}-END"))
        .collect();
    let headers = names
        .iter()
        .zip(&secrets)
        .map(|(name, secret)| {
            if *name == "X-Custom-Auth" {
                format!(" '-vH{name}:{secret}'")
            } else {
                format!(" --header '{name}:{secret}'")
            }
        })
        .collect::<String>();
    for error_rate in [0.0, 100.0] {
        let h = AIPerfHarness::new_with(MockServerConfig {
            fast: true,
            no_tokenizer: true,
            request_capture_capacity: 8,
            error_rate,
            error_status_codes: vec![400],
            ..MockServerConfig::default()
        })
        .await;
        let r = h.run(&format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --request-count 2 --concurrency 1 --workers-max 1 --tokenizer builtin \
         --header X-Custom-Tracking:trace-safe {headers} --export-level raw --ui none",
            h.mock.url
        ));
        let captures = h.mock.state.request_captures();
        let inference: Vec<_> = captures
            .iter()
            .filter(|capture| capture.route == "/v1/chat/completions")
            .collect();
        assert_eq!(inference.len(), 2, "both requests reach the server");
        for capture in inference {
            for (name, secret) in names.iter().zip(&secrets) {
                assert!(
                    capture.header(name) == Some(secret.as_bytes()),
                    "dispatch header {name} changed"
                );
            }
        }
        for secret in &secrets {
            assert!(!r.stdout.contains(secret), "credential leaked on stdout");
            assert!(!r.stderr.contains(secret), "credential leaked on stderr");
        }
        assert_eq!(r.success(), error_rate == 0.0, "unexpected fixture outcome");
        if error_rate == 0.0 {
            let export = r.artifacts.json();
            let invocation = export["run_info"]["cli_command"]
                .as_str()
                .expect("invocation exported");
            assert!(
                invocation.contains("X-Custom-Auth:<redacted>"),
                "custom header invocation marker absent"
            );
            assert!(
                invocation.contains("X-Custom-Tracking:trace-safe"),
                "benign invocation header changed"
            );
            let exported_headers = &export["input_config"]["endpoint"]["headers"];
            for name in names {
                assert!(
                    exported_headers[name] == "<redacted>",
                    "header {name} not redacted"
                );
            }
            assert_eq!(exported_headers["X-Custom-Tracking"], "trace-safe");
        } else {
            assert!(
                !r.artifacts.dir.join("profile_export_aiperf.json").exists(),
                "the oracle's all-failed guard skips the summary export"
            );
        }
        let records = r.artifacts.raw_records();
        assert_eq!(records.len(), 2);
        for record in records {
            for name in names {
                assert!(
                    record["request_headers"][name.to_ascii_lowercase()] == "<redacted>",
                    "captured header {name} not redacted"
                );
            }
            assert_eq!(record["request_headers"]["x-custom-tracking"], "trace-safe");
        }
        let secret_refs: Vec<&str> = secrets.iter().map(String::as_str).collect();
        assert_secrets_absent(h.artifact_path(), &secret_refs, &[]);
    }
}

/// A credential passed as a request-body extra input must not appear
/// on stdout, in the exported summary JSON, in the native-v2 report, or in the
/// captured MLflow/W&B params — in pair and JSON form, windowed and inline.
#[tokio::test]
async fn test_extra_inputs_credentials_redacted_on_every_output_surface() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --request-count 5 --concurrency 2 --workers-max 1 --tokenizer builtin \
         --extra-inputs 'api_key:{EXTRA_1}' \
         --extra-inputs ignore_eos:true 'auth_token:{EXTRA_2}' \
         --extra-inputs '{{\"client_secret\": \"{EXTRA_3}\", \"keep\": 1}}' \
         --extra-inputs 'image_url:https://bucket.test/x?X-Amz-Signature={EXTRA_URL}' \
         --extra-inputs '{{\"provider\": {{\"api_key\": \"{EXTRA_NESTED}\"}}, \"keep\": 1}}' \
         --extra-inputs '{{\"stop\": [\"</s>\", \":\"], \"token\": \"{EXTRA_BYPASS}\"}}' \
         --extra-inputs 'access_key:{EXTRA_UNDERSCORE}' \
         --mlflow-tracking-uri {} --mlflow-experiment redact-e2e \
         --wandb-project redact-e2e --wandb-entity mock-team \
         --wandb-run-name redact-e2e --wandb-tag source:redact-e2e \
         --wandb-sync-url {}/api/wandb/runs --ui none",
        h.mock.url, h.mock.url, h.mock.url
    ));
    assert!(r.success(), "run failed: {}", r.stderr);

    let secrets = [
        EXTRA_1,
        EXTRA_2,
        EXTRA_3,
        EXTRA_URL,
        EXTRA_NESTED,
        EXTRA_BYPASS,
        EXTRA_UNDERSCORE,
    ];

    // Surface 1: the end-of-run `CLI Command:` line on stdout. The console
    // wraps the line at token boundaries, so assert over the whole stdout:
    // sentinels never split mid-token, and the redacted forms stay whole.
    assert!(
        r.stdout.contains("CLI Command:"),
        "stdout carries the CLI Command line"
    );
    for secret in secrets {
        assert!(
            !r.stdout.contains(secret),
            "{secret} on stdout: {}",
            r.stdout
        );
    }
    for redacted in [
        "api_key:<redacted>",
        "auth_token:<redacted>",
        // Redacted JSON forms re-serialize compactly (order preserved).
        r#""client_secret":"<redacted>""#,
        r#""api_key":"<redacted>""#,
        "access_key:<redacted>",
        "X-Amz-Signature=<redacted>", // benign-key URL value
    ] {
        assert!(
            r.stdout.contains(redacted),
            "redacted form {redacted} missing from stdout: {}",
            r.stdout
        );
    }

    // Surface 2: the exported summary JSON `input_config.endpoint.extra`.
    let export = r.artifacts.json();
    let extra = &export["input_config"]["endpoint"]["extra"];
    assert_eq!(extra["api_key"], "<redacted>");
    assert_eq!(extra["auth_token"], "<redacted>");
    assert_eq!(extra["client_secret"], "<redacted>");
    assert_eq!(extra["access_key"], "<redacted>");
    assert_eq!(extra["ignore_eos"], true);
    assert_eq!(extra["keep"], 1);
    // A nested credential key redacts at depth.
    assert_eq!(extra["provider"]["api_key"], "<redacted>");
    // The regex-bypass plant: legal JSON with `": "`-shaped string content.
    assert_eq!(extra["stop"], serde_json::json!(["</s>", ":"]));
    assert_eq!(extra["token"], "<redacted>");
    // A benign key carrying a credentialed URL redacts its credential parts
    // in the exported copy too.
    assert_eq!(
        extra["image_url"],
        "https://bucket.test/x?X-Amz-Signature=<redacted>"
    );

    // Surface 3: the captured MLflow params and W&B run payloads.
    let mlflow = h.mock.state.observability.mlflow_requests();
    assert!(
        !mlflow.is_empty(),
        "expected captured MLflow requests, stderr: {}",
        r.stderr
    );
    for request in &mlflow {
        let body = request.body.to_string();
        for secret in secrets {
            assert!(
                !body.contains(secret),
                "{secret} in MLflow {} body",
                request.route
            );
        }
    }
    let wandb = h.mock.state.observability.wandb_runs();
    assert_eq!(
        wandb.len(),
        1,
        "expected one W&B datastore upload, stderr: {}",
        r.stderr
    );
    let wandb_body = String::from_utf8_lossy(&wandb[0].body);
    for secret in secrets {
        assert!(
            !wandb_body.contains(secret),
            "{secret} in the uploaded W&B datastore"
        );
    }

    // The keep-raw policy means the default MLflow artifact
    // upload carries inputs.json — including the raw dispatched payload — to
    // the tracking server. The upload is visible and deliberate, never
    // accidental: the captured proxy upload proves the file (and its raw
    // content) is what the user chose to send (residual risk: the policy
    // question of excluding it from default uploads).
    let mlflow_artifacts = h.mock.state.observability.mlflow_artifacts();
    let uploaded_inputs = mlflow_artifacts
        .iter()
        .find(|artifact| artifact.path.ends_with("inputs.json"))
        .unwrap_or_else(|| {
            panic!(
                "the default MLflow artifact upload includes inputs.json; captured: {:?}",
                mlflow_artifacts
                    .iter()
                    .map(|artifact| artifact.path.clone())
                    .collect::<Vec<_>>()
            )
        });
    let uploaded_text = String::from_utf8_lossy(&uploaded_inputs.body).into_owned();
    assert!(
        uploaded_text.contains(EXTRA_1),
        "the uploaded inputs.json is the raw dispatched-payload record (policy); \
         path={} contains_api_key={} contains_EXTRA={} len={}",
        uploaded_inputs.path,
        uploaded_text.contains("api_key"),
        uploaded_text.contains("PLANTED-EXTRA"),
        uploaded_text.len()
    );

    // Surface 4: every other written artifact — except inputs.json, which by
    // recorded policy persists the exact dispatched request bodies raw.
    assert_secrets_absent(h.artifact_path(), &secrets, &["inputs.json"]);
    let inputs = r.artifacts.inputs().to_string();
    assert!(
        inputs.contains(EXTRA_1),
        "inputs.json must retain the raw dispatched payload (policy)"
    );
}

/// Query and userinfo credentials in endpoint, server-metrics,
/// GPU-telemetry, and export-sink URLs must not persist in any written
/// artifact, for scheme and scheme-less spellings.
#[tokio::test]
async fn test_url_credentials_redacted_in_every_artifact() {
    let h = AIPerfHarness::new().await;
    let port = h.mock.port;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url '{}/v1?api_key={QUERY_1}' \
         --endpoint-type chat --streaming \
         --request-count 5 --concurrency 2 --workers-max 1 --tokenizer builtin \
         --server-metrics '{}/metrics?token={SM_QUERY}' \
         --server-metrics '127.0.0.1:{port}/metrics?token={SM_QUERY_SCHEMELESS}' \
         --server-metrics 'http://scrape-user:{SM_USERINFO}@127.0.0.1:{port}/metrics' \
         --server-metrics 'scrape-user:{SM_USERINFO_SCHEMELESS}@127.0.0.1:{port}/metrics' \
         --gpu-telemetry '{}/dcgm1/metrics?token={GPU_QUERY}' \
         --otel-url '{}/v1/metrics?token={OTEL_QUERY}' \
         --mlflow-tracking-uri '{}/mlflow?token={MLFLOW_QUERY}' \
         --wandb-project redact-e2e --wandb-entity mock-team \
         --wandb-run-name redact-e2e \
         --wandb-sync-url '{}/api/wandb/runs?token={WANDB_QUERY}' --ui none",
        h.mock.url, h.mock.url, h.mock.url, h.mock.url, h.mock.url, h.mock.url
    ));
    assert!(r.success(), "run failed: {}", r.stderr);

    let secrets = [
        QUERY_1,
        SM_QUERY,
        SM_QUERY_SCHEMELESS,
        SM_USERINFO,
        SM_USERINFO_SCHEMELESS,
        GPU_QUERY,
        OTEL_QUERY,
        MLFLOW_QUERY,
        WANDB_QUERY,
    ];

    // No planted query or userinfo secret survives in ANY artifact file —
    // inputs.json carries request bodies, which never embed the URL secrets,
    // so there is no exclusion on this surface.
    assert_secrets_absent(h.artifact_path(), &secrets, &[]);

    // The stdout CLI line redacts the same values.
    // The console wraps the line at token boundaries, so assert over the
    // whole stdout.
    assert!(
        r.stdout.contains("CLI Command:"),
        "stdout carries the CLI Command line"
    );
    for secret in secrets {
        assert!(
            !r.stdout.contains(secret),
            "{secret} on stdout: {}",
            r.stdout
        );
    }

    // The native-v2 report keeps redacted endpoint provenance.
    let native = r.artifacts.native_json();
    let configured = native["summary"]["endpoints_configured"]
        .as_array()
        .expect("endpoints_configured");
    assert!(
        !configured.is_empty(),
        "endpoints_configured must be non-empty for the assertion to be differential"
    );
    assert!(
        configured.iter().all(|url| url
            .as_str()
            .is_some_and(|url| url.contains("api_key=<redacted>"))),
        "native-v2 endpoints_configured not redacted: {configured:?}"
    );

    // The server-metrics export keeps redacted endpoint metadata and labels.
    let server_metrics = r.artifacts.server_metrics_json();
    let sm_text = server_metrics.to_string();
    assert!(
        sm_text.contains("token=<redacted>"),
        "server-metrics export endpoints not redacted: {sm_text:.400}"
    );
    // Its embedded input_config keeps the redacted scrape URLs too.
    let sm_urls = server_metrics["input_config"]["server_metrics"]["urls"]
        .as_array()
        .expect("input_config server_metrics urls");
    assert!(
        !sm_urls.is_empty(),
        "server_metrics urls must be non-empty for the assertion to be differential"
    );
    assert!(
        sm_urls
            .iter()
            .all(|url| url.as_str().is_some_and(|url| !url.contains("PLANTED"))),
        "server-metrics input_config urls not redacted: {sm_urls:?}"
    );

    // The GPU telemetry export keeps origin-only redacted endpoints.
    let gpu_export = r
        .artifacts
        .find_file("**/gpu_telemetry_export.jsonl")
        .expect("GPU telemetry export exists");
    let gpu_text = std::fs::read_to_string(gpu_export).expect("read GPU export");
    assert!(
        !gpu_text.contains(GPU_QUERY),
        "GPU telemetry export leaked the query credential"
    );

    // The export-sink URLs persist redacted in the exported input_config.
    let export = r.artifacts.json();
    assert!(
        export["input_config"]["export"]["otel"]["endpoint"]
            .as_str()
            .is_some_and(|url| url.contains("token=<redacted>")),
        "otel endpoint not redacted: {}",
        export["input_config"]["export"]["otel"]["endpoint"]
    );
    assert!(
        export["input_config"]["export"]["mlflow"]["tracking_uri"]
            .as_str()
            .is_some_and(|url| url.contains("token=<redacted>")),
        "mlflow tracking URI not redacted: {}",
        export["input_config"]["export"]["mlflow"]["tracking_uri"]
    );
    assert!(
        export["input_config"]["export"]["wandb"]["sync_url"]
            .as_str()
            .is_some_and(|url| url.contains("token=<redacted>")),
        "wandb sync URL not redacted: {}",
        export["input_config"]["export"]["wandb"]["sync_url"]
    );
}

/// A URL userinfo credential shorter than the value-scrub layer's
/// four-character minimum must still not persist in the run log. The readiness
/// progress lines print the endpoint URL, and the scrub layer never records a
/// sub-four-character userinfo, so the readiness crate redacts at the emission
/// site instead. The credential here is `u:p` — three characters, the exact
/// shape the scrub layer excludes. `--wait-for-model-timeout` enables the
/// readiness probe, which is off by default.
#[tokio::test]
async fn test_short_url_userinfo_redacted_in_readiness_log() {
    const USERINFO: &str = "u:p";
    let h = AIPerfHarness::new().await;
    // Splice the credential into the mock's loopback URL so the readiness
    // probe reports a credentialed endpoint.
    let credentialed = h.mock.url.replacen("://", &format!("://{USERINFO}@"), 1);
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url '{credentialed}' --endpoint-type chat --streaming \
         --wait-for-model-timeout 10 --request-count 2 --concurrency 1 --workers-max 1 \
         --tokenizer builtin --ui none"
    ));
    assert!(r.success(), "run failed: {}", r.stderr);

    // The readiness probe must actually have run, or this test proves nothing.
    let log = std::fs::read_to_string(h.artifact_path().join("logs").join("aiperf.log"))
        .expect("the run log exists");
    // A readiness line is a "ready at" positional line or a "readiness: ..."
    // structured line; the "Waiting for endpoint readiness across N target(s)"
    // preamble is the one readiness line that names no URL.
    let readiness_lines: Vec<&str> = log
        .lines()
        .filter(|line| line.contains("ready at") || line.contains("readiness"))
        .collect();
    assert!(
        !readiness_lines.is_empty(),
        "the readiness probe must have run: {log}"
    );
    // The URL-bearing readiness line must carry the redaction marker, not
    // merely be present: an absence-only assertion would still pass if a
    // future change stopped emitting the URL (or the line) entirely. The
    // marker cannot come from the value-scrub layer — `u:p` is below its
    // four-character minimum — so it can only be the emission-site redaction.
    assert!(
        readiness_lines
            .iter()
            .any(|line| line.contains("<redacted>")),
        "no readiness line carries the redaction marker: {readiness_lines:?}"
    );

    // Neither the console nor the persisted run log may carry the userinfo.
    for surface in [&r.stdout, &r.stderr] {
        assert!(
            !surface.contains(USERINFO),
            "{USERINFO} on a console surface: {surface}"
        );
    }
    // The whole artifact directory, including logs/aiperf.log, is scanned.
    assert_secrets_absent(h.artifact_path(), &[USERINFO], &[]);
}
