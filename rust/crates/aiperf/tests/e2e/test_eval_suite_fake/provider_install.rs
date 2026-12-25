// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Installed-provider setup and command-not-found through the real CLI/scheduler.

use super::*;

fn provider_config(fixture: &Fixture, provider: &str) -> PathBuf {
    let config = fixture.root.path().join("provider.yaml");
    // Pi's custom endpoint requires an API-key environment reference (Harbor
    // parity); the fake run sets the variable but never reads a value through
    // the model plane.
    let credential = if provider == "pi" {
        ", api_key_env: AIPERF_FAKE_PI_KEY"
    } else {
        ""
    };
    write(
        &config,
        &format!(
            r#"schema: aiperf.eval/1
dataset:
  kind: harbor
  lock: "{lock}"
  repositories: {{ "{TASK_URL}": "{tasks}" }}
  max_source_bytes: 1048576
  max_source_entries: 100
  tasks: [alpha]
endpoint_profiles:
  a: {{ urls: ["http://unused.invalid/v1"], model: fixture-model, streaming: true{credential} }}
agent:
  kind: external
  provider: {provider}
  limits: {{ wall_time_seconds: 120 }}
sandbox: {{ verify: fresh, verifier_egress: authored }}
run:
  retry: {{ max_trials: 2 }}
  concurrency: {{ trials: 1 }}
"#,
            lock = fixture.lock.display(),
            tasks = fixture.tasks.display()
        ),
    );
    config
}

fn run_provider(fixture: &Fixture, provider: &str, fault: &str, times: u32) -> PathBuf {
    let config = provider_config(fixture, provider);
    let script = fixture.script(
        "fault.json",
        &json!({"faults": [{"task": "alpha", "op": fault, "times": times}]}),
    );
    let run = fixture.root.path().join("provider-run");
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["eval", "run"])
    .arg(config)
    .arg("-o")
    .arg(&run)
    .env(FAKE_ENV, script)
    .env("AIPERF_FAKE_PI_KEY", "aiperf-fake-not-a-secret")
    .output()
    .unwrap();
    assert!(
        run.join("results.jsonl").is_file(),
        "exit={:?}\n{}\n{}",
        output.status.code(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    run
}

#[test]
fn provider_install_failure_and_missing_cli_are_retryable_unscored_infrastructure() {
    for provider in ["claude-code", "codex", "pi"] {
        for fault in ["provider_install", "provider_missing"] {
            let fixture = Fixture::new();
            let run = run_provider(&fixture, provider, fault, 9);
            let rows = results(&run);
            assert_eq!(rows.len(), 1);
            assert_eq!(
                rows[0]["classification"]["kind"], "infrastructure_failed",
                "{provider}/{fault}: {rows:?}"
            );
            assert!(rows[0]["reward"].is_null(), "{rows:?}");
            let events = journal(&run);
            assert_eq!(of_kind(&events, "trial_retry").len(), 1, "{events:?}");
            for index in 0..2 {
                let attempt = run.join(format!("trials/a/alpha/rep-0/trial-{index}"));
                let record: Value =
                    serde_json::from_slice(&fs::read(attempt.join("trial.json")).unwrap()).unwrap();
                assert_eq!(record["provider_setup"]["provider"], provider);
                assert_eq!(record["provider_setup"]["network"], "none");
                assert!(record["patch"].is_null());
                assert!(!attempt.join("patch.diff").exists());
                let verification: Value = serde_json::from_slice(
                    &fs::read(attempt.join("verify-0/verification.json")).unwrap(),
                )
                .unwrap();
                assert!(verification["reward"].is_null());
                assert!(record["agent"].is_null());
                assert!(record["provider_setup"]["failure"].is_string());
            }
        }
    }
}

/// Harbor parity for a CLI that goes missing after setup proved it present.
///
/// The setup command is the launcher-presence check: its `version_probe` runs
/// `command -v <cli> && <cli> --version`, so a missing or non-executable CLI
/// fails setup and is retryable infrastructure — the `provider_missing` fault
/// above, and the in-crate
/// `every_settled_bootstrap_nonzero_is_setup_failure_without_cli_or_native_outcome`.
///
/// Once setup has succeeded, a nonzero exit from the CLI invocation is the
/// external agent's own exit, not a launcher failure. The invocation is
/// `sh -c ... <cli>`, which reports the same 127 whether the shell could not
/// find the CLI or the CLI chose 127, so the invocation cannot re-derive the
/// distinction; the setup probe is what establishes presence. Harbor behaves
/// the same way — its install step is the presence check, and `_run_agent`
/// records `NonZeroAgentExitCodeError` and still runs the verifier, counting
/// the trial's verifier reward into the score. The trial is therefore graded,
/// matching the in-crate
/// `bootstrap_success_then_authored_nonzero_retains_actual_outcome_and_original_context`.
#[test]
fn provider_cli_vanishing_after_setup_is_a_graded_agent_exit_not_infrastructure() {
    for provider in ["claude-code", "codex", "pi"] {
        let fixture = Fixture::new();
        let run = run_provider(&fixture, provider, "provider_command_not_found", 9);
        let rows = results(&run);
        assert_eq!(rows.len(), 1);
        assert_eq!(
            rows[0]["classification"]["kind"], "scored",
            "{provider}: {rows:?}"
        );
        // Graded, not infrastructure: the failure is attributed to the agent and
        // carries the verified authority, which is what puts it in the score
        // denominators (the Harbor oracle's `reward_stats` behaviour).
        assert_eq!(
            rows[0]["classification"]["passed"], false,
            "{provider}: {rows:?}"
        );
        assert_eq!(
            rows[0]["classification"]["authority"], "aiperf_verified",
            "{provider}: {rows:?}"
        );
        assert_eq!(rows[0]["reward"], 0.0, "{rows:?}");
        assert_eq!(rows[0]["stop"], "submitted", "{rows:?}");
        let events = journal(&run);
        assert!(of_kind(&events, "trial_retry").is_empty(), "{events:?}");
        let attempt = run.join("trials/a/alpha/rep-0/trial-0");
        let record: Value =
            serde_json::from_slice(&fs::read(attempt.join("trial.json")).unwrap()).unwrap();
        assert_eq!(record["provider_setup"]["provider"], provider);
        assert!(record["provider_setup"]["failure"].is_null());
        assert_eq!(record["external_agent"]["termination"]["code"], 127);
        let verification: Value =
            serde_json::from_slice(&fs::read(attempt.join("verify-0/verification.json")).unwrap())
                .unwrap();
        assert_eq!(verification["reward"], 0.0, "{verification:?}");
    }
}

#[test]
fn provider_setup_failure_retries_full_attempt_and_records_resolved_version() {
    for provider in ["claude-code", "codex", "pi"] {
        let fixture = Fixture::new();
        let run = run_provider(&fixture, provider, "provider_install", 1);
        let rows = results(&run);
        assert_eq!(rows[0]["classification"]["kind"], "scored", "{rows:?}");
        let first: Value = serde_json::from_slice(
            &fs::read(run.join("trials/a/alpha/rep-0/trial-0/trial.json")).unwrap(),
        )
        .unwrap();
        assert!(first["agent"].is_null());
        let second: Value = serde_json::from_slice(
            &fs::read(run.join("trials/a/alpha/rep-0/trial-1/trial.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            second["provider_setup"]["installed_version"],
            if provider == "codex" {
                "0.46.0"
            } else if provider == "pi" {
                "0.85.1"
            } else {
                "2.1.0"
            }
        );
        assert!(second["provider_setup"]["failure"].is_null());
        let dependencies = second["provider_setup"]["commands"]
            .as_array()
            .unwrap()
            .iter()
            .find(|command| command["name"] == "system_dependencies")
            .unwrap();
        assert_eq!(dependencies["user"], "root");
        assert!(second["patch"].is_object());
    }
}
