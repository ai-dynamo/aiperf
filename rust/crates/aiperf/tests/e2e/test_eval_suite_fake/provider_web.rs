// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! The composition proofs: REAL suite runs with `--web` on the
//! in-memory fake container runtime, with the served observation surface
//! inspected — the live snapshot read off the attached server WHILE the suite
//! runs, and the completed run's retained `eval view` delivering the
//! admission-minted evidence publication to a fresh client at its snapshot
//! boundary with exact on-disk byte correspondence.
//!
//! - `external_provider_suite_serves_honest_web_observation`: an
//!   `agent.kind: external` (installed provider) suite — the live capability
//!   map never claims live telemetry (settled calls are unavailable on the
//!   uncaptured pass-through route; spans are unsupported by the agent kind),
//!   and the retained view serves the trial's real evidence.

use super::*;

use crate::eval_web_probe::{assert_retained_view_serves_minted_evidence, live_snapshot};

/// An external-provider suite with `--web`: the live capability map never
/// claims live telemetry (the uncaptured pass-through route has no settled
/// evidence — unavailable with the not-configured reason; spans unsupported
/// by the agent kind; token deltas pending), the run completes scored, and
/// the retained view serves the trial's real evidence.
#[test]
fn external_provider_suite_serves_honest_web_observation() {
    let fixture = Fixture::new();
    let config = fixture.root.path().join("provider-web.yaml");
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
  a: {{ urls: ["http://unused.invalid/v1"], model: "fixture-model", streaming: true }}
agent:
  kind: external
  provider: claude-code
  limits: {{ wall_time_seconds: 120 }}
sandbox: {{ verify: fresh, verifier_egress: none }}
run:
  retry: {{ max_trials: 1 }}
  concurrency: {{ trials: 1 }}
"#,
            lock = fixture.lock.display(),
            tasks = fixture.tasks.display()
        ),
    );
    let script = fixture.script("provider-web.json", &json!({}));
    let run = fixture.root.path().join("provider-web-run");
    let mut child = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["eval", "run"])
    .arg(&config)
    .arg("-o")
    .arg(&run)
    .arg("--web")
    .env(FAKE_ENV, &script)
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .expect("spawn aiperf eval run --web");
    let (snapshot, stderr_drain) = live_snapshot(&mut child, "eval run --web");
    let capabilities = &snapshot["capabilities"];
    assert_eq!(capabilities["committed_lifecycle"]["status"], "available");
    assert_eq!(
        capabilities["settled_model_calls"]["status"], "unavailable",
        "an uncaptured external route has no settled evidence: {capabilities}"
    );
    assert_eq!(
        capabilities["settled_model_calls"]["reason"]["code"], "not_configured",
        "the settled-calls reason names the missing capture plane: {capabilities}"
    );
    assert_eq!(
        capabilities["live_model_tool_spans"]["status"], "unsupported",
        "external agents never produce live spans: {capabilities}"
    );
    assert_eq!(capabilities["token_deltas"]["status"], "pending");

    let output = child.wait_with_output().expect("join the run");
    let stderr_rest = stderr_drain.join().unwrap_or_default();
    assert!(
        output.status.success(),
        "the external suite completes: exit={:?}\nstdout={}\nstderr={}",
        output.status.code(),
        String::from_utf8_lossy(&output.stdout),
        stderr_rest
    );
    let rows = results(&run);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["classification"]["kind"], "scored", "{rows:?}");
    assert_retained_view_serves_minted_evidence(&run, &run.join("trials/a/alpha/rep-0/trial-0"));
}
