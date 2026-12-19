// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! API host/port environment fallback through the native `--show-env` path.

use std::process::{Command, Output};

const HOST_ENV: &str = "AIPERF_API_SERVER_HOST";
const PORT_ENV: &str = "AIPERF_API_SERVER_PORT";
const CONFIG: &str = "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {url: http://localhost:8000, type: chat}\n  dataset: {type: synthetic, entries: 1, prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n";

fn run_config(args: &[&str], config_text: &str, env: &[(&str, &str)]) -> Output {
    let directory = tempfile::tempdir().expect("create config directory");
    let path = directory.path().join("config.yaml");
    std::fs::write(&path, config_text).expect("write config");
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command.args(args).arg(path);
    for name in [HOST_ENV, PORT_ENV] {
        command.env_remove(name);
    }
    for (name, value) in env {
        command.env(name, value);
    }
    command.output().expect("run native config command")
}

fn expand_show_env(authored_host: &str) -> Output {
    run_config(
        &["config", "expand", "--show-env"],
        &format!("{CONFIG}runtime: {{api_host: {authored_host}, api_port: 9000}}\n"),
        &[(HOST_ENV, "127.0.0.1"), (PORT_ENV, "7000")],
    )
}

/// Python's `api_host or Environment.API_SERVER.HOST` makes an empty host
/// fallback to the environment, while the wildcard remains an authored bind.
/// Inspect the real CLI's resolved values and provenance, not only the replay
/// helper, so a report that disagrees with the listener input fails here.
#[test]
fn empty_api_host_show_env_uses_loopback_environment_and_wildcard_yaml() {
    for (authored_host, resolved_host, source) in [
        ("''", "127.0.0.1", "env:AIPERF_API_SERVER_HOST"),
        ("0.0.0.0", "0.0.0.0", "yaml:"),
    ] {
        let output = expand_show_env(authored_host);
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "authored host {authored_host}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            stdout.contains(&format!(
                "runtime.api_host = {resolved_host}  (source: {source}"
            )),
            "authored host {authored_host}: {stdout}"
        );
        assert!(
            stdout.contains("runtime.api_port = 9000  (source: yaml:"),
            "authored host {authored_host}: {stdout}"
        );
    }
}

/// An empty CLI host masks the authored YAML host but remains falsey for the
/// environment/default fallback, with provenance matching the selected value.
#[test]
fn empty_cli_api_host_show_env_uses_environment_or_default() {
    let config = format!("{CONFIG}runtime: {{api_host: yaml.example, api_port: 9000}}\n");
    let args = ["profile", "--show-env", "--api-host=", "--config"];

    let output = run_config(&args, &config, &[(HOST_ENV, "127.0.0.1")]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        stdout.contains("runtime.api_host = 127.0.0.1  (source: env:AIPERF_API_SERVER_HOST)"),
        "{stdout}"
    );

    let output = run_config(&args, &config, &[]);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        stdout.contains("runtime.api_host = null  (source: default)"),
        "{stdout}"
    );
}

/// A `${VAR:}` reference that substitutes to an empty host is a falsey
/// authored value, so resolution keeps the environment fallback. `--show-env`
/// must name that source on every command rather than judging the
/// unsubstituted document text, which is nonempty.
#[test]
fn substituted_empty_host_show_env_reports_the_environment_fallback() {
    let config = format!(
        "{CONFIG}runtime: {{api_host: \"${{AIPERF_TEST_BIND_HOST_DEFAULT:}}\", api_port: 9000}}\n"
    );
    for args in [
        &["profile", "--show-env", "--config"][..],
        &["config", "expand", "--show-env"][..],
    ] {
        // Pin the referenced variable empty so an inherited value cannot turn
        // the substituted host into an authored one.
        let output = run_config(
            args,
            &config,
            &[
                (HOST_ENV, "10.0.0.5"),
                ("AIPERF_TEST_BIND_HOST_DEFAULT", ""),
            ],
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{args:?}: {stderr}");
        // `config expand` may route the overlay to either stream.
        let rendered = format!("{stdout}{stderr}");
        assert!(
            rendered.contains("runtime.api_host = 10.0.0.5  (source: env:AIPERF_API_SERVER_HOST)"),
            "{args:?}: {rendered}"
        );
    }
}

/// Base preparation fails without a port, but the first coordinate repairs it
/// and nulls the host. The request and its source label must both come from
/// that repaired coordinate rather than pairing its env host with base YAML.
/// The base authors `benchmark.runtime`, the level each coordinate writes:
/// Config v2 rejects a runtime authored at both the envelope and benchmark.
#[test]
fn repaired_coordinate_show_env_uses_the_same_coordinate_for_value_and_source() {
    let config = format!(
        "{CONFIG}  runtime: {{api_host: yaml.example}}\nsweep:\n  type: grid\n  parameters:\n    runtime.api_host: [null]\n    runtime.api_port: [9000]\n"
    );
    let output = run_config(
        &["profile", "--show-env", "--config"],
        &config,
        &[(HOST_ENV, "127.0.0.1")],
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let host_row = stdout
        .lines()
        .find(|line| line.starts_with("runtime.api_host = "))
        .expect("the repaired host row renders");
    assert!(
        host_row.contains("runtime.api_host = 127.0.0.1  (source: env:AIPERF_API_SERVER_HOST)"),
        "{host_row}"
    );
    assert!(
        stdout.contains("runtime.api_port = 9000  (source: yaml:"),
        "{stdout}"
    );
}

/// Scenario expansion has its own document merger. A repaired scenario must
/// provide both the resolved request and the YAML source probe, not fall back
/// to the unexpanded base document. As above, the base runtime sits at the
/// benchmark level that the scenario merges into.
#[test]
fn scenario_repaired_coordinate_show_env_uses_scenario_provenance() {
    let config = format!(
        "{CONFIG}  runtime: {{api_host: yaml.example}}\nsweep:\n  type: scenarios\n  runs:\n    - name: repaired\n      benchmark:\n        runtime: {{api_host: null, api_port: 9000}}\n"
    );
    let output = run_config(
        &["profile", "--show-env", "--config"],
        &config,
        &[(HOST_ENV, "127.0.0.1")],
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let host_row = stdout
        .lines()
        .find(|line| line.starts_with("runtime.api_host = "))
        .expect("the repaired scenario host row renders");
    assert!(
        host_row.contains("runtime.api_host = 127.0.0.1  (source: env:AIPERF_API_SERVER_HOST)"),
        "{host_row}"
    );
    assert!(
        stdout.contains("runtime.api_port = 9000  (source: yaml:"),
        "{stdout}"
    );
}
