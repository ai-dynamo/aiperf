// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Open Lab live overlays through native SWE ToolLoop and suite artifacts.
//! Whole-system replay lives in `aiperf eval replay`.

#![allow(clippy::await_holding_lock)]

#[cfg(target_os = "linux")]
use super::test_eval_run_harbor::DOCKER_E2E_LOCK;
use super::test_harbor_ordinary_live_docker::chat_bodies;
#[cfg(all(target_os = "linux", feature = "fake-container-runtime"))]
use super::test_harbor_ordinary_live_docker::run_case_env;
#[cfg(target_os = "linux")]
use super::test_harbor_ordinary_live_docker::{
    RunEvidence, assert_bash_journey, read_json, run_case, source_tree,
};
use super::test_harbor_ordinary_live_docker::{bash_mock, write_config};
use crate::common;
use aiperf_eval::execution::openlab::{OpenLabActionCapabilityV1, OpenLabOverlaySuiteV1};
use common::AIPerfHarness;
#[cfg(target_os = "linux")]
use common::MockServerConfig;
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

#[cfg(target_os = "linux")]
use std::process::Command;

const FIXTURE_ROOT: &str = "fixtures/openlab_overlay";

#[cfg(target_os = "linux")]
#[tokio::test]
#[ignore = "requires Docker, static command authority and AIPERF_OPENLAB_LIVE_IMAGE=repository@sha256:digest for a buildable live task image"]
async fn native_cli_runs_two_strict_live_sequences_with_verifier_owned_outcomes() {
    let _docker = docker_e2e_lock();
    for (content, reward) in [("accepted", 1.0), ("rejected", 0.0)] {
        let root = tempfile::tempdir().unwrap();
        let overlay = copy_live_fixture(root.path());
        let before = source_tree(&overlay);
        let command = format!("printf {content} > command-result.txt; printf openlab-command-done");
        let harness = AIPerfHarness::new_with(bash_mock(&[&command])).await;
        let config = live_config(root.path(), &overlay, &harness.mock.url, 100, 240.0, 10.0);
        let ran = run_case(&harness, &config, &root.path().join("run"), "live-agent");
        ran.assert_scored(reward, "index");
        assert_eq!(ran.row["stop"], "submitted");
        // bash + the submit double-confirm pair (Harbor terminus_2 parity;
        // aiperf_engine::kernel::agent::runner): the first submit is answered with the
        // confirmation observation and only the next turn's submit settles.
        assert_eq!(ran.attempt["agent"]["counters"]["model_calls"], 3);
        assert_eq!(ran.verification["sandbox"]["agent_network"], "no-network");
        assert_eq!(
            ran.verification["sandbox"]["verifier_network"],
            "no-network"
        );
        assert!(ran.patch().contains(&format!("+{content}")));
        assert_bash_journey(&harness, &command, "openlab-command-done");
        assert_eq!(
            source_tree(&overlay),
            before,
            "live run changed acquired overlay"
        );
        let plan = read_json(&ran.run_dir.join("plan.json"));
        assert_eq!(plan["config"]["dataset"]["kind"], "openlab");
        assert_eq!(plan["config"]["agent"]["preset"], "aiperf-shell-v1");
        assert_eq!(plan["tasks"][0]["name"], "live-agent");
    }
}

/// Real CLI/scheduler over the fake provider, not a live Docker acceptance result.
#[cfg(all(target_os = "linux", feature = "fake-container-runtime"))]
#[tokio::test]
async fn openlab_eval_run_resolves_descriptor_pin_with_fake_runtime() {
    let root = tempfile::tempdir().unwrap();
    let overlay = copy_live_fixture(root.path());
    let suite = OpenLabOverlaySuiteV1::parse_toml(
        &fs::read_to_string(overlay.join("overlay.toml")).unwrap(),
    )
    .unwrap();
    let environment = &suite
        .tasks
        .iter()
        .find(|task| task.id == "live-agent")
        .unwrap()
        .environment;
    let descriptor_pin = format!(
        "{}@{}",
        environment.image_reference, environment.image_digest
    );
    let package_pin = format!("registry.example/package@sha256:{}", "c".repeat(64));
    let package_path = overlay.join("tasks/live-agent/task.toml");
    let package = fs::read_to_string(&package_path).unwrap();
    fs::write(
        package_path,
        package.replacen(
            "[environment]\n",
            &format!("[environment]\ndocker_image = \"{package_pin}\"\n"),
            1,
        ),
    )
    .unwrap();
    fs::write(
        overlay.join("tasks/live-agent/tests/fake-expect.json"),
        json!({"command-result.txt": "accepted"}).to_string(),
    )
    .unwrap();

    let image_id = format!("sha256:{}", "b".repeat(64));
    let image_store = root.path().join("fake-image-store.json");
    fs::write(
        &image_store,
        serde_json::to_vec(&json!({
            "images": {(image_id.clone()): ["live-agent", {"command-result.txt": "rejected"}]},
            "tags": {(descriptor_pin.clone()): image_id.clone()},
            "workdirs": {(image_id.clone()): "/testbed"}
        }))
        .unwrap(),
    )
    .unwrap();
    let fake_script = root.path().join("fake-runtime.json");
    fs::write(
        &fake_script,
        serde_json::to_vec(&json!({"image_store": image_store})).unwrap(),
    )
    .unwrap();
    let harness = AIPerfHarness::new_with(bash_mock(&["write command-result.txt accepted"])).await;
    let config = live_config(root.path(), &overlay, &harness.mock.url, 100, 240.0, 10.0);
    let mut document: Value = serde_json::from_slice(&fs::read(&config).unwrap()).unwrap();
    document["sandbox"]["offline_images"] = json!(true);
    fs::write(&config, serde_json::to_vec_pretty(&document).unwrap()).unwrap();

    let ran = run_case_env(
        &harness,
        &config,
        &root.path().join("run"),
        "live-agent",
        &[(
            "AIPERF_EVAL_FAKE_CONTAINER_RUNTIME",
            fake_script.to_str().unwrap(),
        )],
    );
    // The write and its artifact capture must be proven before the verifier
    // lookup is scored, so a lookup failure can never masquerade as a failed
    // write. This task declares its result as a verifier artifact with a
    // separate verifier, so the capture seal — not a frozen git patch — is
    // the honest write evidence, and `apply` is `artifacts`.
    let seal: aiperf_eval::model::wire::artifact_capture::ArtifactCaptureSeal =
        serde_json::from_value(ran.attempt["artifacts"].clone()).unwrap();
    let captured = aiperf_eval::runs::trial::reload_raw_artifacts(&ran.trial_dir, &seal)
        .unwrap()
        .into_iter()
        .find(|entry| entry.declaration.source() == "/testbed/command-result.txt")
        .expect("the declared result artifact was captured");
    let aiperf_eval::runs::trial::ArtifactOutcome::Collected { payload } = &captured.outcome else {
        panic!("the result artifact was not collected: {captured:?}")
    };
    assert_eq!(payload.len(), 1);
    let mut captured_bytes = Vec::new();
    std::io::Read::read_to_end(&mut payload.member_reader(0).unwrap(), &mut captured_bytes)
        .unwrap();
    assert_eq!(captured_bytes.as_slice(), b"accepted");
    ran.assert_scored(1.0, "artifacts");
    assert_eq!(ran.attempt["image_id"], json!(image_id));
}

#[cfg(target_os = "linux")]
#[tokio::test]
#[ignore = "requires Docker, static command authority and AIPERF_OPENLAB_LIVE_IMAGE=repository@sha256:digest for a buildable live task image"]
async fn native_cli_accepts_one_hundred_turns_from_an_authored_live_policy() {
    let _docker = docker_e2e_lock();
    let root = tempfile::tempdir().unwrap();
    let overlay = copy_live_fixture(root.path());
    // 98 scripted commands + the submit double-confirm pair (Harbor
    // terminus_2 parity; aiperf_engine::kernel::agent::runner: the first submit is
    // answered with a confirmation observation, the next turn's submit
    // settles) = exactly the authored 100-turn policy.
    let mut commands = vec!["true"; 98];
    commands[0] = "printf accepted > command-result.txt";
    let harness = AIPerfHarness::new_with(bash_mock(&commands)).await;
    let config = live_config(root.path(), &overlay, &harness.mock.url, 100, 240.0, 10.0);
    let ran = run_case(&harness, &config, &root.path().join("run"), "live-agent");
    ran.assert_scored(1.0, "index");
    assert_eq!(ran.row["stop"], "submitted");
    assert_eq!(ran.attempt["agent"]["counters"]["model_calls"], 100);
    assert_eq!(chat_bodies(&harness).len(), 100);
}

#[cfg(target_os = "linux")]
#[tokio::test]
#[ignore = "requires Docker, static command authority and AIPERF_OPENLAB_LIVE_IMAGE=repository@sha256:digest for a buildable live task image"]
async fn native_cli_reports_invalid_verifier_without_a_score_after_nonzero_exit() {
    let _docker = docker_e2e_lock();
    invalid_verifier_case("#!/bin/sh\nexit 1\n").await;
}

#[cfg(target_os = "linux")]
#[tokio::test]
#[ignore = "requires Docker, static command authority and AIPERF_OPENLAB_LIVE_IMAGE=repository@sha256:digest for a buildable live task image"]
async fn native_cli_classifies_missing_selected_reward_from_valid_verifier_json() {
    let _docker = docker_e2e_lock();
    let root = tempfile::tempdir().unwrap();
    let overlay = copy_live_fixture(root.path());
    replace_live_verifier(
        &overlay,
        "#!/bin/sh\nmkdir -p /logs/verifier\nprintf '{\"other_metric\":1.0}' > /logs/verifier/reward.json\n",
    );
    let harness =
        AIPerfHarness::new_with(bash_mock(&["printf accepted > command-result.txt"])).await;
    let config = live_config(root.path(), &overlay, &harness.mock.url, 100, 240.0, 10.0);
    let ran = run_case(&harness, &config, &root.path().join("run"), "live-agent");
    ran.assert_scoreless();
    assert_eq!(ran.exit_code, 0);
    assert_eq!(ran.summary["complete"], true);
    assert_eq!(ran.summary["counts"]["excluded"], 1);
    assert_eq!(
        ran.row["classification"],
        serde_json::json!({"kind": "excluded", "reason": "invalid_verifier"})
    );
    assert_eq!(
        ran.verification["classification"],
        ran.row["classification"]
    );
    assert_eq!(ran.verification["verification"]["kind"], "verified");
    assert_eq!(
        ran.verification["verification"]["metrics"]["other_metric"],
        1.0
    );
    assert!(ran.verification["report"]["stored"].is_object());
    // bash + the submit double-confirm pair (Harbor terminus_2 parity;
    // aiperf_engine::kernel::agent::runner).
    assert_eq!(ran.attempt["agent"]["counters"]["model_calls"], 3);
    assert!(ran.trial_dir.join("trajectory.jsonl").is_file());
    assert!(ran.trial_dir.join("patch.diff").is_file());
    assert!(!ran.run_dir.join("details.json").exists());
}

/// An admitted ordinary task creates a reward symlink at runtime, never a score.
#[cfg(target_os = "linux")]
#[tokio::test]
#[ignore = "requires Docker, static command authority and AIPERF_OPENLAB_LIVE_IMAGE=repository@sha256:digest for a buildable live task image"]
async fn native_cli_runtime_verifier_reward_symlink_is_scoreless_invalid_verifier() {
    let _docker = docker_e2e_lock();
    invalid_verifier_case("#!/bin/sh\nset -eu\nmkdir -p /logs/verifier\nprintf '{\"reward\":1.0}' > /logs/verifier/actual-reward.json\nln -s actual-reward.json /logs/verifier/reward.json\n").await;
}

#[cfg(target_os = "linux")]
async fn invalid_verifier_case(script: &str) {
    let root = tempfile::tempdir().unwrap();
    let overlay = copy_live_fixture(root.path());
    replace_live_verifier(&overlay, script);
    let harness =
        AIPerfHarness::new_with(bash_mock(&["printf accepted > command-result.txt"])).await;
    let config = live_config(root.path(), &overlay, &harness.mock.url, 100, 240.0, 10.0);
    let ran = run_case(&harness, &config, &root.path().join("run"), "live-agent");
    ran.assert_scoreless();
    assert_ne!(ran.exit_code, 0);
    assert_eq!(ran.summary["complete"], false);
    assert_eq!(ran.verification["verification"]["kind"], "failed");
    assert_eq!(ran.row["classification"]["kind"], "infrastructure_failed");
    // bash + the submit double-confirm pair (Harbor terminus_2 parity;
    // aiperf_engine::kernel::agent::runner).
    assert_eq!(ran.attempt["agent"]["counters"]["model_calls"], 3);
    assert!(
        ran.trial_dir.join("trajectory.jsonl").is_file(),
        "failed verification retains completed agent evidence"
    );
    assert!(!ran.run_dir.join("details.json").exists());
}

#[cfg(target_os = "linux")]
#[tokio::test]
#[ignore = "requires Docker, static command authority and AIPERF_OPENLAB_LIVE_IMAGE=repository@sha256:digest for a buildable live task image"]
async fn native_cli_provider_failure_before_first_decision_retains_failed_request_diagnostics() {
    let _docker = docker_e2e_lock();
    let root = tempfile::tempdir().unwrap();
    let overlay = copy_live_fixture(root.path());
    let harness = AIPerfHarness::new_with(MockServerConfig {
        error_rate: 100.0,
        error_status_codes: vec![500],
        ..bash_mock(&["printf accepted > command-result.txt"])
    })
    .await;
    let config = live_config(root.path(), &overlay, &harness.mock.url, 100, 240.0, 10.0);
    let ran = run_case(&harness, &config, &root.path().join("run"), "live-agent");
    assert_provider_failed(&ran, 0);
}

#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires Docker, static command authority and AIPERF_OPENLAB_LIVE_IMAGE=repository@sha256:digest for a buildable live task image"]
async fn native_cli_failed_second_decision_retains_success_and_error_records() {
    use axum::{
        Router,
        http::{StatusCode, header},
        routing::post,
    };
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let _docker = docker_e2e_lock();
    let root = tempfile::tempdir().unwrap();
    let overlay = copy_live_fixture(root.path());
    let harness =
        AIPerfHarness::new_with(bash_mock(&["printf accepted > command-result.txt"])).await;
    let calls = Arc::new(AtomicUsize::new(0));
    let upstream = harness.mock.url.clone();
    let app = Router::new().route(
        "/v1/chat/completions",
        post({
            let calls = Arc::clone(&calls);
            move |axum::Json(body): axum::Json<Value>| {
                let calls = Arc::clone(&calls);
                let upstream = upstream.clone();
                async move {
                    if calls.fetch_add(1, Ordering::SeqCst) != 0 {
                        return (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            [(header::CONTENT_TYPE, "text/plain")],
                            b"injected second-call failure".to_vec(),
                        );
                    }
                    let response = reqwest::Client::builder()
                        .no_proxy()
                        .build()
                        .unwrap()
                        .post(format!("{upstream}/v1/chat/completions"))
                        .json(&body)
                        .send()
                        .await
                        .unwrap();
                    (
                        StatusCode::OK,
                        [(header::CONTENT_TYPE, "text/event-stream")],
                        response.bytes().await.unwrap().to_vec(),
                    )
                }
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let config = live_config(root.path(), &overlay, &endpoint, 100, 240.0, 10.0);
    let ran = run_case(&harness, &config, &root.path().join("run"), "live-agent");
    server.abort();
    assert_provider_failed(&ran, 1);
    assert!(calls.load(Ordering::SeqCst) >= 2);
    assert_eq!(
        chat_bodies(&harness).len(),
        1,
        "only first completed call reaches mock"
    );
}

#[cfg(target_os = "linux")]
fn assert_provider_failed(ran: &RunEvidence, completed: usize) {
    ran.assert_scoreless();
    assert_eq!(ran.row["stop"]["provider_failed"]["class"], "unavailable");
    assert_eq!(
        ran.row["classification"],
        serde_json::json!({"kind": "excluded", "reason": "invalid_measurement"})
    );
    assert_eq!(
        ran.verification["classification"],
        ran.row["classification"]
    );
    assert_eq!(ran.exit_code, 0);
    assert_eq!(ran.summary["complete"], true);
    assert_eq!(ran.summary["counts"]["excluded"], 1);
    assert_eq!(ran.verification["verification"]["kind"], "not_run");
    assert!(!ran.trial_dir.join("verify-0/stdout.txt").exists());
    let rows: Vec<Value> = fs::read_to_string(ran.trial_dir.join("records.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), completed + 1, "retain every dispatched request");
    assert!(rows[..completed].iter().all(|row| row["error"].is_null()));
    let failed = rows.last().unwrap();
    assert_eq!(
        failed["error"],
        serde_json::json!({
            "type": "NativeRequestError",
            "message": "request failed without retained failure details"
        })
    );
    assert!(failed["metadata"]["first_token_monotonic_ns"].is_null());
    let metrics = failed["metrics"].as_object().unwrap();
    assert!(!metrics.keys().any(|key| key.starts_with("usage_")));
    for key in [
        "output_sequence_length",
        "time_to_first_token",
        "time_to_first_output_token",
        "time_to_second_token",
    ] {
        assert!(!metrics.contains_key(key), "failed request invented {key}");
    }
    assert!(!ran.stdout.contains("command-result.txt"));
}

#[cfg(target_os = "linux")]
#[tokio::test]
#[ignore = "requires Docker, static command authority and AIPERF_OPENLAB_LIVE_IMAGE=repository@sha256:digest for a buildable live task image"]
async fn native_cli_authored_command_timeout_continues_and_verifies() {
    let _docker = docker_e2e_lock();
    let root = tempfile::tempdir().unwrap();
    let overlay = copy_live_fixture(root.path());
    let commands = [
        "readlink /proc/1/ns/pid > /tmp/cli-pidns; printf timeout; sleep 600",
        "test \"$(readlink /proc/1/ns/pid)\" = \"$(cat /tmp/cli-pidns)\" && ! ps -o args | grep '[s]leep 600' && printf accepted > command-result.txt && printf cli-continuation-ok",
    ];
    let harness = AIPerfHarness::new_with(bash_mock(&commands)).await;
    let config = live_config(root.path(), &overlay, &harness.mock.url, 100, 240.0, 1.0);
    let ran = run_case(&harness, &config, &root.path().join("run"), "live-agent");
    ran.assert_scored(1.0, "index");
    assert_eq!(ran.row["stop"], "submitted");
    let bodies = chat_bodies(&harness);
    // Two bash turns + the submit double-confirm pair (Harbor terminus_2
    // parity; aiperf_engine::kernel::agent::runner).
    assert_eq!(bodies.len(), 4);
    let history = bodies.last().unwrap()["messages"].to_string();
    assert!(history.contains("cli-continuation-ok"));
    assert!(history.contains("timeout"));
    assert!(history.contains("124"));
}

#[cfg(target_os = "linux")]
#[tokio::test]
#[ignore = "requires Docker and nonce-scoped CLI Docker attribution fixture"]
async fn native_cli_unproven_command_termination_is_scoreless_container_lost() {
    let _docker = docker_e2e_lock();
    let root = tempfile::tempdir().unwrap();
    let overlay = copy_live_fixture(root.path());
    let harness = AIPerfHarness::new_with(bash_mock(&["kill -9 \"$PPID\"; sleep 600"])).await;
    let config = live_config(root.path(), &overlay, &harness.mock.url, 100, 240.0, 1.0);
    let nonce = format!(
        "cli-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    // The attribution wrapper scopes each captured container to this case.
    let result = harness.run_no_server_env(
        &format!(
            "eval run '{}' -o '{}'",
            config.display(),
            root.path().join("run").display()
        ),
        &[("AIPERF_TEST_CLI_CASE_NONCE", &nonce)],
    );
    assert!(
        !result.success(),
        "uncertain termination cannot claim success"
    );
    let rows = fs::read_to_string(root.path().join("run/results.jsonl")).unwrap();
    let row: Value = serde_json::from_str(rows.trim()).unwrap();
    assert!(row["reward"].is_null());
    assert_eq!(row["stop"], "sandbox_lost");
    assert_eq!(
        chat_bodies(&harness).len(),
        1,
        "uncertainty cannot reach submit"
    );
    assert_own_command_timeout_containers_removed(&nonce);
}

#[cfg(target_os = "linux")]
#[tokio::test]
#[ignore = "requires Docker, static command authority and AIPERF_OPENLAB_LIVE_IMAGE=repository@sha256:digest for a buildable live task image"]
async fn f3_bound_cli_agent_deadline_retains_terminal_without_unvalidated_artifacts() {
    let _docker = docker_e2e_lock();
    let root = tempfile::tempdir().unwrap();
    let overlay = copy_live_fixture(root.path());
    let harness = AIPerfHarness::new_with(bash_mock(&[
        "printf accepted > command-result.txt",
        "sleep 600",
        "sleep 600",
    ]))
    .await;
    let config = live_config(root.path(), &overlay, &harness.mock.url, 100, 25.0, 600.0);
    let ran = run_case(&harness, &config, &root.path().join("run"), "live-agent");
    ran.assert_scored(1.0, "index");
    assert_eq!(ran.row["stop"], json!({"limit": {"limit": "wall_time"}}));
    assert!(ran.attempt["agent"]["submit_call"].is_null());
}

#[cfg(target_os = "linux")]
#[tokio::test]
#[ignore = "requires Docker, static command authority and AIPERF_OPENLAB_LIVE_IMAGE=repository@sha256:digest for a buildable live task image"]
async fn openlab_model_call_budget_still_verifies_without_submit() {
    let _docker = docker_e2e_lock();
    let root = tempfile::tempdir().unwrap();
    let overlay = copy_live_fixture(root.path());
    let harness =
        AIPerfHarness::new_with(bash_mock(&["printf rejected > command-result.txt"])).await;
    let config = live_config(root.path(), &overlay, &harness.mock.url, 1, 240.0, 10.0);
    let ran = run_case(&harness, &config, &root.path().join("run"), "live-agent");
    ran.assert_scored(0.0, "index");
    assert_eq!(ran.row["stop"], json!({"limit": {"limit": "model_calls"}}));
    assert_eq!(chat_bodies(&harness).len(), 1);
}

#[test]
fn live_fixture_sequences_and_verifier_require_real_command_evidence() {
    let package = fs::read_to_string(fixture_root().join("tasks/live-agent/task.toml")).unwrap();
    assert!(!package.contains("native_graph"));
    assert!(package.contains("workdir = \"/testbed\""));
    let dockerfile =
        fs::read_to_string(fixture_root().join("tasks/live-agent/environment/Dockerfile")).unwrap();
    assert!(dockerfile.contains("git init"));
    let verifier =
        fs::read_to_string(fixture_root().join("tasks/live-agent/tests/test.sh")).unwrap();
    assert!(verifier.contains("command_artifact=/testbed/command-result.txt"));
    assert!(!verifier.contains("submission"));
    let descriptor = fs::read_to_string(fixture_root().join("overlay.toml")).unwrap();
    assert!(descriptor.contains(&format!(
        "bundle_digest = \"{}\"",
        fixture_bundle_digest(&fixture_root())
    )));
    let suite = OpenLabOverlaySuiteV1::parse_toml(&descriptor).unwrap();
    let task = suite
        .tasks
        .iter()
        .find(|task| task.id == "live-agent")
        .unwrap();
    assert!(matches!(
        task.action_policy
            .as_ref()
            .and_then(|policy| policy.capabilities.first()),
        Some(OpenLabActionCapabilityV1::GeneralShellV1 {
            max_timeout_ms: 10_000,
            ..
        })
    ));
    assert!(descriptor.contains(&format!(
        "digest = \"blake3:{}\"",
        blake3::hash(verifier.as_bytes()).to_hex()
    )));
    // The tracked replay marker policy is unchanged; only live invocation copies disable it.
    assert!(descriptor.contains("cache_isolation = \"fixed_shape_first_message\""));
}

pub(super) fn copy_live_fixture(root: &Path) -> PathBuf {
    let overlay = root.join("overlay");
    copy_fixture_tree(&fixture_root(), &overlay);
    let path = overlay.join("overlay.toml");
    let mut descriptor = fs::read_to_string(&path).unwrap();
    if let Some(image) = std::env::var_os("AIPERF_OPENLAB_LIVE_IMAGE") {
        let image = image
            .into_string()
            .expect("AIPERF_OPENLAB_LIVE_IMAGE must be UTF-8 repository@digest");
        let (reference, digest) = image
            .split_once('@')
            .expect("AIPERF_OPENLAB_LIVE_IMAGE must be repository@sha256:digest");
        assert!(!reference.is_empty());
        assert!(digest.strip_prefix("sha256:").is_some_and(|hex| {
            hex.len() == 64 && hex.bytes().all(|byte| byte.is_ascii_hexdigit())
        }));
        descriptor = descriptor
            .replace("docker.io/library/alpine", reference)
            .replace(
                "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                digest,
            );
    }
    fs::write(
        path,
        descriptor
            .replace(
                "cache_isolation = \"fixed_shape_first_message\"",
                "cache_isolation = \"disabled\"",
            )
            .replace(
                "first_message_prefix_digits = 32",
                "first_message_prefix_digits = 0",
            ),
    )
    .unwrap();
    overlay
}

pub(super) fn live_config(
    root: &Path,
    overlay: &Path,
    endpoint: &str,
    model_calls: u64,
    wall: f64,
    timeout: f64,
) -> PathBuf {
    write_config(
        root,
        json!({"kind": "openlab", "overlay": overlay, "tasks": ["live-agent"]}),
        endpoint,
        "fresh",
        model_calls,
        wall,
        timeout,
    )
}

#[cfg(target_os = "linux")]
pub(super) fn replace_live_verifier(overlay: &Path, verifier: &str) {
    let path = overlay.join("tasks/live-agent/tests/test.sh");
    let old = fs::read(&path).unwrap();
    fs::write(&path, verifier).unwrap();
    let descriptor_path = overlay.join("overlay.toml");
    let descriptor = fs::read_to_string(&descriptor_path).unwrap();
    let old_digest = format!("blake3:{}", blake3::hash(&old).to_hex());
    let digest = format!("blake3:{}", blake3::hash(verifier.as_bytes()).to_hex());
    assert_eq!(descriptor.matches(&old_digest).count(), 1);
    fs::write(descriptor_path, descriptor.replace(&old_digest, &digest)).unwrap();
}

#[tokio::test]
async fn openlab_unsupported_cache_isolation_and_replay_are_refused_before_execution() {
    for (old, replacement, selected, diagnostic) in [
        (
            "cache_isolation = \"disabled\"\nfirst_message_prefix_digits = 0",
            "cache_isolation = \"fixed_shape_first_message\"\nfirst_message_prefix_digits = 32",
            "live-agent",
            "fixed_shape_first_message",
        ),
        (
            "mode = \"live_agent_evaluation\"\nharbor_package = \"tasks/replay\"",
            "mode = \"deterministic_replay\"\nharbor_package = \"tasks/replay\"",
            "recorded-replay",
            "failed strict validation",
        ),
    ] {
        let root = tempfile::tempdir().unwrap();
        let overlay = copy_live_fixture(root.path());
        let descriptor_path = overlay.join("overlay.toml");
        let descriptor = fs::read_to_string(&descriptor_path).unwrap();
        assert_eq!(descriptor.matches(old).count(), 1);
        fs::write(descriptor_path, descriptor.replace(old, replacement)).unwrap();
        let harness = AIPerfHarness::new_with(bash_mock(&["true"])).await;
        let config = write_config(
            root.path(),
            json!({"kind": "openlab", "overlay": overlay, "tasks": [selected]}),
            &harness.mock.url,
            "fresh",
            100,
            240.0,
            10.0,
        );
        let run_dir = root.path().join("run");
        let result = harness.run_no_server(&format!(
            "eval run '{}' -o '{}'",
            config.display(),
            run_dir.display()
        ));
        assert!(!result.success());
        assert!(result.stdout.is_empty());
        assert!(result.stderr.contains(diagnostic), "{}", result.stderr);
        assert!(chat_bodies(&harness).is_empty());
        assert!(
            !run_dir.exists(),
            "typed admission error must precede execution artifacts"
        );
    }
}

fn captured_command_timeout_containers<'a>(
    events: &'a [Value],
    run_id: &str,
    case_nonce: &str,
) -> Vec<&'a Value> {
    events
        .iter()
        .filter(|event| {
            event["run_id"].as_str() == Some(run_id)
                && event["case_nonce"].as_str() == Some(case_nonce)
                && event["event"] == "after_create"
                && event["identity"]["kind"] == "container"
                && event["status"] == 0
        })
        .map(|event| &event["identity"])
        .collect()
}

#[cfg(target_os = "linux")]
fn assert_own_command_timeout_containers_removed(case_nonce: &str) {
    let root = std::env::var("AIPERF_L2_RUN_ROOT").expect("explicit CLI attribution fixture root");
    let run_id = std::env::var("AIPERF_L2_RUN_ID").expect("explicit CLI attribution run");
    let docker = std::env::var("AIPERF_L2_REAL_DOCKER").expect("explicit real Docker client");
    let journal = fs::read_to_string(Path::new(&root).join("receipts/cli-events.jsonl"))
        .expect("read captured CLI identities");
    let events: Vec<Value> = journal
        .lines()
        .map(|line| serde_json::from_str(line).expect("attribution event JSON"))
        .collect();
    let identities = captured_command_timeout_containers(&events, &run_id, case_nonce);
    assert!(
        !identities.is_empty(),
        "CLI proof must capture its own containers"
    );
    for identity in identities {
        let id = identity["id"]
            .as_str()
            .expect("captured immutable container ID");
        let created = identity["created"].as_str().expect("captured CreatedAt");
        assert!(identity["owner_pid"].as_u64().is_some_and(|pid| pid > 0));
        assert!(
            !identity["owner_start"]
                .as_str()
                .expect("captured owner start")
                .is_empty()
        );
        assert!(
            !identity["nonce"]
                .as_str()
                .expect("captured run nonce")
                .is_empty()
        );
        assert!(
            events.iter().any(|event| {
                event["run_id"].as_str() == Some(run_id.as_str())
                    && event["case_nonce"].as_str() == Some(case_nonce)
                    && event["event"] == "forward"
                    && event["argv"][0] == "start"
                    && event["identity"]["id"].as_str() == Some(id)
                    && event["identity"]["created"].as_str() == Some(created)
            }),
            "ID/CreatedAt must be captured before forwarding start argv"
        );
        // Read-only inspection measures production cleanup before the runner can rescue a leak.
        let inspection = Command::new(&docker)
            .args(["container", "inspect", id])
            .output()
            .expect("inspect exact owned container ID");
        assert!(
            !inspection.status.success(),
            "CLI left its own container alive: {id}"
        );
        assert!(inspection.stdout.is_empty() || inspection.stdout == b"[]\n");
        assert_eq!(
            inspection.stderr,
            format!("Error response from daemon: No such container: {id}\n").as_bytes()
        );
        println!("L2 CLI own-container removal id={id} created={created} case={case_nonce}");
    }
}

#[test]
fn cli_timeout_identity_scope_excludes_foreign_runs_and_cases() {
    let event = |run: &str, case: &str, kind: &str, id: &str| {
        serde_json::json!({
            "event":"after_create", "status":0, "run_id":run, "case_nonce":case,
            "identity":{"kind":kind,"id":id}
        })
    };
    let events = [
        event("own", "case", "container", "own-id"),
        event("other", "case", "container", "foreign-run"),
        event("own", "other", "container", "foreign-case"),
        event("own", "case", "image", "not-a-container"),
    ];
    let own = captured_command_timeout_containers(&events, "own", "case");
    assert_eq!(own.len(), 1);
    assert_eq!(own[0]["id"], "own-id");
}

fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE_ROOT)
}

// The descriptor cannot hash itself. This fixture digest binds all other regular source bytes
// before the mock endpoint is substituted into a temporary execution copy.
fn fixture_bundle_digest(root: &Path) -> String {
    fn collect(root: &Path, path: &Path, files: &mut Vec<PathBuf>) {
        for entry in fs::read_dir(path).expect("read fixture assets") {
            let entry = entry.expect("read fixture entry");
            let path = entry.path();
            if entry.file_type().expect("fixture entry type").is_dir() {
                collect(root, &path, files);
            } else if path.strip_prefix(root).expect("fixture-relative path")
                != Path::new("overlay.toml")
            {
                assert!(entry.file_type().expect("fixture entry type").is_file());
                files.push(path);
            }
        }
    }
    let mut files = Vec::new();
    collect(root, root, &mut files);
    files.sort();
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"aiperf-openlab-fixture-bundle-v1\0");
    for path in files {
        let relative = path.strip_prefix(root).expect("fixture-relative path");
        let bytes = fs::read(&path).expect("read fixture file");
        hasher.update(relative.to_str().expect("UTF-8 fixture path").as_bytes());
        hasher.update(&[0]);
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(&bytes);
    }
    format!("blake3:{}", hasher.finalize().to_hex())
}

#[cfg(target_os = "linux")]
fn docker_e2e_lock() -> std::sync::MutexGuard<'static, ()> {
    DOCKER_E2E_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn copy_fixture_tree(source: &Path, destination: &Path) {
    fs::create_dir_all(destination).expect("create copied fixture root");
    for entry in fs::read_dir(source).expect("read fixture directory") {
        let entry = entry.expect("read fixture entry");
        let file_type = entry.file_type().expect("read fixture entry type");
        let target = destination.join(entry.file_name());
        if file_type.is_dir() {
            copy_fixture_tree(&entry.path(), &target);
        } else {
            assert!(file_type.is_file(), "fixture entry must be a regular file");
            fs::copy(entry.path(), target).expect("copy fixture file");
        }
    }
}
