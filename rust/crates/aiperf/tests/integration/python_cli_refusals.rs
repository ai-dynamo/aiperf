// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Python AIPerf CLI surfaces the native binary does not carry.
//!
//! Python AIPerf ships the compose-style `service` and `proxy` commands and
//! the `--zmq-host`/`--zmq-ipc-path`/`--zmq-dual-bind` profile flags
//! (the `ai-dynamo/aiperf` CLI). The native binary runs no ZMQ
//! service mesh, so each is a named usage error with guidance toward the
//! native replacements rather than a bare unknown-command or clap
//! unknown-argument refusal: a user who believes a ZMQ surface is configured
//! would otherwise read a run that never used it.

use std::process::{Command, Output};

fn aiperf(args: &[&str]) -> Output {
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(args)
    // No tested invocation delegates to Python. Point the delegation seam at a
    // path that cannot exist so any delegation fails loudly.
    .env("AIPERF_PYTHON", "this-python-does-not-exist")
    .output()
    .expect("spawn aiperf")
}

fn stdout_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// The redirects every service/proxy refusal names.
const NATIVE_REPLACEMENTS: [&str; 3] = [
    "`aiperf profile`",
    "`aiperf kube profile`",
    "`aiperf slurm generate`",
];

/// Assert the shared shape of a command refusal: an argv-alone usage error
/// (exit 2) on stderr only, prefixed `aiperf: `, naming the absent command
/// and every native replacement, and never reading as a typo.
fn assert_command_refusal(args: &[&str], command: &str) {
    let output = aiperf(args);
    let rendered = args.join(" ");
    assert_eq!(
        output.status.code(),
        Some(2),
        "`aiperf {rendered}` must be a usage error:\nstdout:\n{}\nstderr:\n{}",
        stdout_of(&output),
        stderr_of(&output),
    );
    assert!(
        output.stdout.is_empty(),
        "`aiperf {rendered}` must write nothing to stdout:\n{}",
        stdout_of(&output),
    );
    let stderr = stderr_of(&output);
    assert!(
        stderr.starts_with("aiperf: "),
        "`aiperf {rendered}` must report on stderr with the `aiperf: ` prefix: {stderr}"
    );
    assert!(
        stderr.contains(&format!("aiperf has no `{command}` command")),
        "`aiperf {rendered}` must name the absent command: {stderr}"
    );
    for redirect in NATIVE_REPLACEMENTS {
        assert!(
            stderr.contains(redirect),
            "`aiperf {rendered}` must direct the user to {redirect}: {stderr}"
        );
    }
    assert!(
        !stderr.contains("unknown command"),
        "`aiperf {rendered}` must be a named refusal, not a typo signal: {stderr}"
    );
}

/// `aiperf service` in every shape Python accepts — bare, with `--help`, and
/// the full `--type`/`--benchmark-run` invocation — is a named usage error.
/// Help does not rescue it: dispatch refuses the name before help handling.
#[test]
fn service_is_refused_with_native_replacements() {
    for args in [
        &["service"][..],
        &["service", "--help"][..],
        &[
            "service",
            "--type",
            "system_controller",
            "--benchmark-run",
            "/tmp/run_config.json",
        ][..],
    ] {
        assert_command_refusal(args, "service");
    }
}

/// `aiperf proxy` is a named usage error with the same native redirects.
#[test]
fn proxy_is_refused_with_native_replacements() {
    for args in [
        &["proxy"][..],
        &[
            "proxy",
            "--benchmark-run",
            "run.json",
            "--kind",
            "event_bus",
        ][..],
    ] {
        assert_command_refusal(args, "proxy");
    }
}

/// The refusals are only honest if each named replacement is reachable.
/// `--help` proves the route exists without starting a benchmark or touching
/// a cluster.
#[test]
fn service_and_proxy_redirects_are_reachable() {
    for command in ["profile", "kube profile"] {
        let mut args: Vec<&str> = command.split(' ').collect();
        args.push("--help");
        let output = aiperf(&args);
        assert_eq!(
            output.status.code(),
            Some(0),
            "the refusals name `aiperf {command}`, which must be reachable:\n{}",
            stderr_of(&output)
        );
    }
    // `slurm generate` is a Unix, `distributed`-feature route; the refusal text
    // is a static string, so it is only checkable where the route exists.
    #[cfg(all(feature = "distributed", unix))]
    {
        let output = aiperf(&["slurm", "generate", "--help"]);
        assert_eq!(
            output.status.code(),
            Some(0),
            "the refusals name `aiperf slurm generate`, which must be reachable:\n{}",
            stderr_of(&output)
        );
    }
}

/// Neither command appears in the public command listing.
#[test]
fn service_and_proxy_are_not_listed_commands() {
    let output = aiperf(&["--help"]);
    assert_eq!(output.status.code(), Some(0));
    let stdout = stdout_of(&output);
    for command in ["service", "proxy"] {
        assert!(
            !stdout
                .lines()
                .any(|line| line.trim_start().starts_with(command)),
            "`{command}` must not be listed: {stdout}"
        );
    }
}

/// The ZMQ profile flags are refused by name in both the space-separated and
/// `--flag=value` forms, as usage errors that mention ZMQ rather than a bare
/// clap unknown-argument refusal.
#[test]
fn zmq_profile_flags_are_refused_by_name() {
    for argv in [
        vec!["profile", "--zmq-host", "tcp://127.0.0.1:5555"],
        vec!["profile", "--zmq-host=tcp://127.0.0.1:5555"],
        vec!["profile", "--zmq-ipc-path", "/tmp/aiperf-zmq"],
        vec!["profile", "--zmq-ipc-path=/tmp/aiperf-zmq"],
        vec!["profile", "--zmq-dual-bind"],
    ] {
        let flag = argv[1].split('=').next().expect("flag token");
        let output = aiperf(&argv);
        assert_eq!(output.status.code(), Some(2), "{argv:?}");
        let stderr = stderr_of(&output);
        assert!(stderr.contains(flag), "{argv:?} must name {flag}: {stderr}");
        assert!(
            stderr.contains("ZMQ"),
            "{argv:?} must say the native build has no ZMQ surface: {stderr}"
        );
        assert!(
            !stderr.contains("unexpected argument"),
            "{argv:?} must be a named refusal, not a bare clap refusal: {stderr}"
        );
    }
}
