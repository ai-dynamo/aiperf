// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `--stats-interval` and `AIPERF_UI_REALTIME_METRICS_INTERVAL` precedence for
//! `runtime.stats_interval`, within the oracle's accepted bounds.
//!
//! `--stats-interval` outranks the document. The variable is a fallback
//! exception to the ordinary env-over-YAML rule: Python's `RuntimeConfig`
//! consults it only
//! when the config leaves the interval unset, so an authored YAML interval
//! outranks it (per run, including each sweep coordinate) while a malformed
//! value is still rejected at startup even when the document shadows it.

use std::process::{Command, Output};

const ENV: &str = "AIPERF_UI_REALTIME_METRICS_INTERVAL";
/// Credential-named variable used to prove `--show-env` redacts a resolved
/// secret. `TOKEN` is a credential marker ([`is_sensitive_env_name`]).
const HOST_TOKEN_ENV: &str = "AIPERF_TEST_HOST_TOKEN";
const HOST_TOKEN_CANARY: &str = "canary-secret-2f4b";
/// Non-credential variable whose `${VAR:default}` reference must still render
/// its substituted value in the overlay.
const INTERVAL_DEFAULT_ENV: &str = "AIPERF_TEST_INTERVAL_DEFAULT";
const CONFIG: &str = "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {url: http://localhost:8000, type: chat}\n  dataset: {type: synthetic, entries: 1, prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n  runtime: {stats_interval: 9, ui: dashboard}\n";

/// [`CONFIG`] with no authored interval, so the variable is the fallback.
fn config_without_interval() -> String {
    CONFIG.replace("stats_interval: 9, ", "")
}

/// [`CONFIG`] with an explicit `null` interval, which authors nothing.
fn config_with_null_interval() -> String {
    CONFIG.replace("stats_interval: 9", "stats_interval: null")
}

/// The expanded `runtime.stats_interval` of every sweep coordinate, in order.
fn expanded_intervals(config_text: &str, env: Option<&str>) -> Vec<serde_json::Value> {
    let env: Vec<(&str, &str)> = env.into_iter().map(|value| (ENV, value)).collect();
    let output = run_config(
        &["config", "expand", "--full", "--format", "json"],
        config_text,
        &env,
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let json: serde_json::Value = serde_json::from_slice(&output.stdout).expect("expanded JSON");
    json["variations"]
        .as_array()
        .expect("variations")
        .iter()
        .map(|variation| variation["benchmark"]["runtime"]["stats_interval"].clone())
        .collect()
}

fn run(args: &[&str], env: Option<&str>) -> Output {
    let env: Vec<(&str, &str)> = env.into_iter().map(|value| (ENV, value)).collect();
    run_config(args, CONFIG, &env)
}

/// Run the native binary against `config_text` with `env` set and every
/// variable this suite references removed first.
fn run_config(args: &[&str], config_text: &str, env: &[(&str, &str)]) -> Output {
    let dir = tempfile::tempdir().expect("config directory");
    let path = dir.path().join("config.yaml");
    std::fs::write(&path, config_text).expect("write config");
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command.args(args).arg(path);
    for name in [ENV, INTERVAL_DEFAULT_ENV, HOST_TOKEN_ENV] {
        command.env_remove(name);
    }
    for (name, value) in env {
        command.env(name, value);
    }
    command.output().expect("run native config command")
}

#[test]
fn stats_interval_cli_overrides_environment_and_yaml() {
    let output = run(
        &[
            "profile",
            "--show-env",
            "--stats-interval",
            "0.05",
            "--config",
        ],
        Some("1.5"),
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        !String::from_utf8_lossy(&output.stderr).contains("does not render a live dashboard"),
        "show-env must not warn about a renderer it never starts"
    );
    assert!(
        stdout.contains("runtime.stats_interval = 0.05  (source: cli)"),
        "{stdout}"
    );

    // The variable never replaces an authored YAML interval: the document
    // outranks it, and `--show-env` names the document as the winning layer.
    let output = run(&["config", "expand", "--show-env"], Some("1.5"));
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("runtime.stats_interval = 9  (source: yaml:"),
        "{stdout}"
    );
    assert!(
        stdout.contains(
            "# exception: AIPERF_UI_REALTIME_METRICS_INTERVAL only fills an unauthored runtime.stats_interval (cli > yaml > env > default)"
        ),
        "the overlay header must name the fallback exception: {stdout}"
    );

    // With no authored interval (absent or null) the variable is the fallback.
    for config in [config_without_interval(), config_with_null_interval()] {
        let output = run_config(
            &["config", "expand", "--show-env"],
            &config,
            &[(ENV, "1.5")],
        );
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            stdout.contains(
                "runtime.stats_interval = 1.5  (source: env:AIPERF_UI_REALTIME_METRICS_INTERVAL)"
            ),
            "{stdout}"
        );
    }

    // With the variable unset, the overlay never invents an environment
    // source: an unauthored dashboard interval resolves to its default.
    let output = run_config(
        &["config", "expand", "--show-env"],
        &config_without_interval(),
        &[],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("runtime.stats_interval = 5  (source: default)"),
        "{stdout}"
    );

    let output = run(&["config", "expand", "--full", "--format", "json"], None);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let json: serde_json::Value = serde_json::from_slice(&output.stdout).expect("expanded JSON");
    assert_eq!(
        json["variations"][0]["benchmark"]["runtime"]["stats_interval"],
        9.0
    );
    assert_eq!(
        json["variations"][0]["benchmark"]["runtime"]["ui"],
        "dashboard"
    );
}

#[test]
fn zero_and_invalid_stats_intervals_follow_oracle_bounds() {
    let output = run(
        &["profile", "--show-env", "--stats-interval", "0", "--config"],
        None,
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        String::from_utf8_lossy(&output.stdout)
            .contains("runtime.stats_interval = 0  (source: cli)")
    );

    // The environment bound is exercised where the variable is the fallback.
    let tiny = run_config(
        &["config", "expand", "--full", "--format", "json"],
        &config_without_interval(),
        &[(ENV, "1e-10")],
    );
    assert!(
        tiny.status.success(),
        "{}",
        String::from_utf8_lossy(&tiny.stderr)
    );
    let expanded: serde_json::Value = serde_json::from_slice(&tiny.stdout).expect("expanded JSON");
    assert_eq!(
        expanded["variations"][0]["benchmark"]["runtime"]["stats_interval"],
        1e-10
    );

    for value in ["NaN", "-1", "1001", "not-a-number"] {
        // A malformed variable is rejected at startup whether it is the
        // effective fallback or shadowed by an authored YAML interval; the
        // shadowed value never affects the selected interval, but it is not
        // silently accepted either.
        for config in [CONFIG.to_owned(), config_without_interval()] {
            let output = run_config(
                &["config", "expand", "--show-env"],
                &config,
                &[(ENV, value)],
            );
            assert!(!output.status.success(), "accepted env {value}");
            assert!(String::from_utf8_lossy(&output.stderr).contains(ENV));
            let output = run_config(
                &["profile", "--show-env", "--config"],
                &config,
                &[(ENV, value)],
            );
            assert!(!output.status.success(), "profile accepted env {value}");
            assert!(String::from_utf8_lossy(&output.stderr).contains(ENV));
        }
        let output = run(
            &[
                "profile",
                "--show-env",
                "--stats-interval",
                value,
                "--config",
            ],
            None,
        );
        assert!(!output.status.success(), "accepted CLI {value}");
        assert!(String::from_utf8_lossy(&output.stderr).contains("--stats-interval"));
    }
}

/// A sweep coordinate decides fallback against its own YAML, not the base
/// document's: an interval a coordinate adds shadows the variable, and one a
/// coordinate nulls out falls back to it.
#[test]
fn stats_interval_environment_fallback_is_decided_per_sweep_coordinate() {
    const SWEEP: &str =
        "sweep:\n  type: grid\n  parameters:\n    runtime.stats_interval: [12, null]\n";
    // Base without an interval; one coordinate authors 12, the other nulls it.
    let absent_base = format!("{}{SWEEP}", config_without_interval());
    assert_eq!(
        expanded_intervals(&absent_base, Some("7")),
        [serde_json::json!(12.0), serde_json::json!(7.0)]
    );
    // Base authors 5; the sweep replaces it with 12 in one coordinate and nulls
    // it in the other, which falls back to the variable.
    let authored_base = format!(
        "{}{SWEEP}",
        CONFIG.replace("stats_interval: 9", "stats_interval: 5")
    );
    assert_eq!(
        expanded_intervals(&authored_base, Some("7")),
        [serde_json::json!(12.0), serde_json::json!(7.0)]
    );
    // Without the variable a nulled coordinate stays unauthored and resolves
    // to the `--ui dashboard` default cadence, not to the sibling's interval.
    assert_eq!(
        expanded_intervals(&absent_base, None),
        [serde_json::json!(12.0), serde_json::json!(5.0)]
    );
}

/// Preview refusal is a process contract: exit 1, no overlay on stdout, and
/// a diagnostic naming the static-only rule. The accuracy-registry and
/// scenario-lock rules are both enforced only by
/// `Coordinator::validate_run_static`, after `prepare` and outside the
/// direct-wire check, so an accuracy-only subset of parent admission cannot
/// satisfy this regression: it would leave the scenario arm exiting 0.
#[test]
fn profile_show_env_refuses_static_rules_before_printing() {
    let accuracy = format!("{CONFIG}  accuracy: {{benchmark: not-a-real-benchmark}}\n");
    // The YAML grammar authors any scenario name verbatim
    // (`accept_any_authored_value`); only `validate_run_static`'s scenario-lock
    // pass resolves it through the registry, so `prepare` and the direct-wire
    // check both accept it.
    let scenario = format!("{CONFIG}  scenario: not-a-real-scenario\n");
    for (config, rule, message) in [
        (
            accuracy.as_str(),
            "accuracy.benchmark",
            "unknown accuracy benchmark",
        ),
        (scenario.as_str(), "unknown scenario", "not-a-real-scenario"),
    ] {
        let output = run_config(&["profile", "--show-env", "--config"], config, &[]);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "{rule}: {stderr}");
        assert!(
            output.stdout.is_empty(),
            "{rule} refusal printed an overlay: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        assert!(
            stderr.contains("static validation of the resolved run"),
            "{stderr}"
        );
        assert!(
            stderr.contains(rule) && stderr.contains(message),
            "{stderr}"
        );
    }

    let control = format!("{CONFIG}  accuracy: {{benchmark: gsm8k}}\n");
    let output = run_config(&["profile", "--show-env", "--config"], &control, &[]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("runtime.stats_interval = 9"),
        "a registered benchmark must still render its overlay"
    );
}

/// Parent static-admission errors must remain inside the profile secret scope.
#[test]
fn profile_show_env_redacts_a_static_admission_refusal() {
    let config = format!("{CONFIG}  accuracy: {{benchmark: \"${{AIPERF_TEST_HOST_TOKEN}}\"}}\n");
    let output = run_config(
        &["profile", "--show-env", "--config"],
        &config,
        &[(HOST_TOKEN_ENV, HOST_TOKEN_CANARY)],
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(output.stdout.is_empty());
    assert!(stderr.contains("unknown accuracy benchmark"), "{stderr}");
    assert!(
        !stderr.contains(HOST_TOKEN_CANARY),
        "static admission disclosed a resolved credential: {stderr}"
    );
}

/// The overlay reports the *substituted* value, not the authored placeholder.
/// This runs the real binary and inspects its stdout, so a regression where
/// `config expand` resolved the raw source while a lenient decoder accepted
/// placeholder strings would still fail here.
#[test]
fn expand_show_env_renders_the_substituted_environment_default() {
    let config = "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {url: http://localhost:8000, type: chat}\n  dataset: {type: synthetic, entries: 1, prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n  runtime: {stats_interval: \"${AIPERF_TEST_INTERVAL_DEFAULT:1.5}\", ui: dashboard}\n";
    let output = run_config(&["config", "expand", "--show-env"], config, &[]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("runtime.stats_interval = 1.5"),
        "the environment default must be substituted in the rendered overlay: {stdout}"
    );
}

/// A credential-named environment reference resolves to its secret before the
/// overlay renders, so `--show-env` must redact the resolved value. The field
/// itself must still render: the overlay is a precedence diagnostic, and
/// dropping the line would hide a real setting.
#[test]
fn expand_show_env_redacts_a_resolved_credential_reference() {
    let config = "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {url: http://localhost:8000, type: chat}\n  dataset: {type: synthetic, entries: 1, prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n  runtime: {api_port: 8080, api_host: \"${AIPERF_TEST_HOST_TOKEN}\", ui: dashboard}\n";
    let output = run_config(
        &["config", "expand", "--show-env"],
        config,
        &[(HOST_TOKEN_ENV, HOST_TOKEN_CANARY)],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        !stdout.contains(HOST_TOKEN_CANARY),
        "the overlay disclosed a resolved credential: {stdout}"
    );
    assert!(
        stdout.contains("runtime.api_host = <redacted>"),
        "the credential-backed field must still render, redacted: {stdout}"
    );
}

/// `aiperf profile --show-env` renders the same overlay from a compiled
/// profile, whose recording scope has also closed by render time, so it needs
/// the same redaction.
#[test]
fn profile_show_env_redacts_a_resolved_credential_reference() {
    let config = "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {url: http://localhost:8000, type: chat}\n  dataset: {type: synthetic, entries: 1, prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n  runtime: {api_port: 8080, api_host: \"${AIPERF_TEST_HOST_TOKEN}\", ui: dashboard}\n";
    let output = run_config(
        &["profile", "--show-env", "--config"],
        config,
        &[(HOST_TOKEN_ENV, HOST_TOKEN_CANARY)],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        !stdout.contains(HOST_TOKEN_CANARY),
        "the overlay disclosed a resolved credential: {stdout}"
    );
    assert!(
        stdout.contains("runtime.api_host = <redacted>"),
        "the credential-backed field must still render, redacted: {stdout}"
    );
}

/// `aiperf config validate --show-env` is the third consumer of the same
/// overlay renderer and the same recording composition.
#[test]
fn validate_show_env_redacts_a_resolved_credential_reference() {
    let config = "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {url: http://localhost:8000, type: chat}\n  dataset: {type: synthetic, entries: 1, prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n  runtime: {api_port: 8080, api_host: \"${AIPERF_TEST_HOST_TOKEN}\", ui: dashboard}\n";
    let output = run_config(
        &["config", "validate", "--show-env"],
        config,
        &[(HOST_TOKEN_ENV, HOST_TOKEN_CANARY)],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        !stdout.contains(HOST_TOKEN_CANARY),
        "the overlay disclosed a resolved credential: {stdout}"
    );
    assert!(
        stdout.contains("runtime.api_host = <redacted>"),
        "the credential-backed field must still render, redacted: {stdout}"
    );
}

/// `config expand --format json|yaml` promises a machine-readable document on
/// stdout. `--show-env` renders a prose overlay, and writing it to the same
/// stream made the command emit text that no JSON/YAML parser accepts
/// (`aiperf config expand --format json --show-env > out.json` produced an
/// unparseable file). The overlay is a diagnostic, so it belongs on stderr for
/// the machine-readable formats; the text format keeps it on stdout as the
/// preamble it is.
#[test]
fn expand_show_env_keeps_a_machine_readable_format_parseable() {
    let config = "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {url: http://localhost:8000, type: chat}\n  dataset: {type: synthetic, entries: 1, prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n  runtime: {stats_interval: 9, ui: dashboard}\n";

    let output = run_config(
        &["config", "expand", "--format", "json", "--show-env"],
        config,
        &[],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    serde_json::from_slice::<serde_json::Value>(&output.stdout).unwrap_or_else(|error| {
        panic!("--format json stdout must be one JSON document ({error}): {stdout}")
    });
    assert!(
        stderr.contains("runtime.stats_interval = 9"),
        "the overlay must still render, on stderr: {stderr}"
    );

    // The text format is unchanged: the overlay is still the stdout preamble.
    let output = run_config(&["config", "expand", "--show-env"], config, &[]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("runtime.stats_interval = 9"),
        "the text format keeps the overlay on stdout: {stdout}"
    );
}
