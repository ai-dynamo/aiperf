// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! SWE Chat wire prefix and trajectory/verifier artifact proof.
//! Declared env bindings on the Open Lab task path are never resolved against
//! the host: a host secret can neither gate the run nor reach the container,
//! persisted artifacts, or rendered output.

#![allow(clippy::await_holding_lock)]

use std::fs;

#[cfg(target_os = "linux")]
use super::test_eval_run_harbor::DOCKER_E2E_LOCK;
use super::test_harbor_ordinary_live_docker::bash_mock;
#[cfg(target_os = "linux")]
use super::test_harbor_ordinary_live_docker::chat_bodies;
#[cfg(target_os = "linux")]
use super::test_harbor_ordinary_live_docker::{assert_bash_journey, run_case};
#[cfg(target_os = "linux")]
use super::test_openlab_overlay::replace_live_verifier;
use super::test_openlab_overlay::{copy_live_fixture, live_config};
use crate::common::AIPerfHarness;

#[cfg(target_os = "linux")]
#[tokio::test]
#[ignore = "requires Docker, static command authority and AIPERF_OPENLAB_LIVE_IMAGE=repository@sha256:digest for a buildable live task image"]
async fn chat_tool_calls_grow_exact_wire_prefix_and_score_real_file_edit() {
    let _docker = DOCKER_E2E_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let root = tempfile::tempdir().unwrap();
    let overlay = copy_live_fixture(root.path());
    let verifier = fs::read_to_string(overlay.join("tasks/live-agent/tests/test.sh")).unwrap();
    replace_live_verifier(
        &overlay,
        &format!("{verifier}printf verifier-stdout\nprintf verifier-stderr >&2\n"),
    );
    let command = "printf accepted > command-result.txt; printf chat-tool-done";
    let harness = AIPerfHarness::new_with(bash_mock(&[command])).await;
    let config = live_config(root.path(), &overlay, &harness.mock.url, 100, 240.0, 10.0);
    let ran = run_case(&harness, &config, &root.path().join("run"), "live-agent");
    ran.assert_scored(1.0, "index");
    assert_bash_journey(&harness, command, "chat-tool-done");
    let bodies = chat_bodies(&harness);
    let tools = bodies[0]["tools"].as_array().unwrap();
    assert!(tools.iter().any(|tool| tool["function"]["name"] == "bash"));
    assert!(
        tools
            .iter()
            .any(|tool| tool["function"]["name"] == "submit")
    );
    assert!(ran.patch().contains("+accepted"));
    for (stream, expected) in [
        ("stdout", b"verifier-stdout".as_slice()),
        ("stderr", b"verifier-stderr".as_slice()),
    ] {
        assert_eq!(
            fs::read(ran.trial_dir.join(format!("verify-0/{stream}.txt"))).unwrap(),
            expected
        );
    }
    assert!(ran.trial_dir.join("blobs").is_dir());
    assert!(!ran.run_dir.join("details.json").exists());
    for private in [
        "chat-tool-done",
        "verifier-stdout",
        "verifier-stderr",
        command,
    ] {
        assert!(
            !ran.stdout.contains(private),
            "raw summary leaked private execution payload"
        );
    }
}

#[tokio::test]
async fn openlab_host_secret_binding_is_never_resolved_against_the_host() {
    // The shim is a POSIX shell script; on Windows the test compiles (keeping
    // the shared helpers anchored) but the e2e suite never runs there.
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;
    for phase in ["agent", "verifier"] {
        // Set and unset host variables must behave identically: the Open Lab
        // task path never resolves declared env bindings against the host, so
        // a host secret can neither leak into the container nor gate the run.
        for host_value in [Some("s5d-host-secret-refusal-canary"), None] {
            let root = tempfile::tempdir().unwrap();
            let overlay = copy_live_fixture(root.path());
            let task_path = overlay.join("tasks/live-agent/task.toml");
            let task = fs::read_to_string(&task_path).unwrap();
            fs::write(
                &task_path,
                format!("{task}\n[{phase}.env]\nCHAT_SECRET = \"${{AIPERF_TEST_HOST_SECRET}}\"\n"),
            )
            .unwrap();
            let harness = AIPerfHarness::new_with(bash_mock(&["true"])).await;
            let config = live_config(root.path(), &overlay, &harness.mock.url, 100, 240.0, 10.0);
            let run_dir = root.path().join("run");
            // Deterministic provisioning boundary: the injected docker shim
            // fails before any daemon, image build, or apk network access, and
            // its witness proves the run was admitted past task binding.
            let shim_dir = root.path().join("shim");
            fs::create_dir(&shim_dir).unwrap();
            let invoked = root.path().join("docker-invoked");
            let shim = shim_dir.join("docker");
            fs::write(
                &shim,
                format!(
                    "#!/bin/sh\nprintf invoked > '{}'\nprintf 'injected unavailable docker\\n' >&2\nexit 97\n",
                    invoked.display()
                ),
            )
            .unwrap();
            #[cfg(unix)]
            fs::set_permissions(&shim, fs::Permissions::from_mode(0o755)).unwrap();
            let path = std::env::join_paths(std::iter::once(shim_dir.clone()).chain(
                std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()),
            ))
            .unwrap();
            let env = [("PATH", path.to_str().unwrap().to_owned())];
            let extra_env: Vec<(&str, &str)> = env
                .iter()
                .map(|(name, value)| (*name, value.as_str()))
                .collect();
            let args = format!("eval run '{}' -o '{}'", config.display(), run_dir.display());
            let result = match host_value {
                Some(value) => {
                    let mut with_secret = extra_env.clone();
                    with_secret.push(("AIPERF_TEST_HOST_SECRET", value));
                    harness.run_no_server_env(&args, &with_secret)
                }
                // The harness inherits the parent environment, so omitting the
                // variable is not an unset control: remove it explicitly.
                None => harness.run_no_server_env_without(
                    &args,
                    &extra_env,
                    &["AIPERF_TEST_HOST_SECRET"],
                ),
            };
            assert!(
                invoked.exists(),
                "run must reach provisioning regardless of the host binding: {}",
                result.stderr
            );
            assert!(
                !result.success(),
                "injected docker failure must fail ({phase}, host set: {})",
                host_value.is_some()
            );
            for output in [&result.stdout, &result.stderr] {
                if let Some(value) = host_value {
                    assert!(!output.contains(value), "host secret value leaked");
                }
                assert!(
                    !output.contains("a required task environment variable is unavailable"),
                    "the inert binding must not gate the run on host state"
                );
            }
            // The canary is never persisted into run artifacts; every artifact
            // must be enumerable and readable for this scan to mean anything.
            let mut pending = vec![run_dir.clone()];
            while let Some(dir) = pending.pop() {
                if !dir.exists() {
                    continue;
                }
                for entry in fs::read_dir(&dir).expect("run artifacts must be enumerable") {
                    let path = entry.expect("run artifact entry").path();
                    if path.is_dir() {
                        pending.push(path);
                    } else {
                        let bytes =
                            fs::read(&path).expect("run artifacts must be readable for the scan");
                        if let Some(value) = host_value {
                            assert!(
                                !bytes
                                    .windows(value.len())
                                    .any(|window| window == value.as_bytes()),
                                "host secret value persisted in {}",
                                path.display()
                            );
                        }
                    }
                }
            }
        }
    }
}
