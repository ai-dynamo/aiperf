// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Byte-exact goldens of the rendered command-line surface.
//!
//! `clap_surface_grammar.rs` pins the parse-relevant settings of every
//! declared argument, but not what a user reads: help headings, display
//! order, wrapping, hidden flags, `[possible values: …]` lines, about and
//! after-help text, or the exact text and exit code of a rejected value.
//! These goldens pin that output for every command the binary answers:
//! `-h` and `--help` for every command path reachable from the root help
//! (plus the hidden internal roles), a styled rendering of a few of them,
//! and one rejected value per value type, each with its exit code, stdout
//! and stderr. A deliberate surface change re-blesses with
//! `AIPERF_REGENERATE_CLI_SURFACE_GOLDENS=1` and reviews the diff of
//! `tests/goldens/cli_surface/`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;

use aiperf::profile::option_surface_gate_profile_command;

const REGENERATE_ENV: &str = "AIPERF_REGENERATE_CLI_SURFACE_GOLDENS";

/// Python utility delegations: their help belongs to the Python tools.
const DELEGATED: &[&str] = &["analyze", "plot"];

/// Hidden internal roles the root help does not list.
const HIDDEN_ROOTS: &[&[&str]] = &[&["controller"], &["worker-group"]];

/// Invocations whose help is also pinned with forced styling.
const STYLED_HELP: &[&[&str]] = &[
    &["profile", "--help"],
    &["kube", "profile", "--help"],
    &["kube", "logs", "--help"],
    &["synthesize", "--help"],
    &["config", "expand", "--help"],
];

/// One rejected (or diagnostic) invocation per value type and grammar rule.
const REJECTIONS: &[(&str, &[&str])] = &[
    (
        "field_override_validated",
        &["profile", "--stream", "maybe"],
    ),
    (
        "bool_optional_value",
        &["profile", "--open-loop-replay=maybe"],
    ),
    (
        "cyclopts_bool",
        &["profile", "--network-latency-automatic=maybe"],
    ),
    ("u8", &["kube", "attach", "--trial", "x"]),
    ("u8_overflow", &["kube", "attach", "--trial", "300"]),
    ("u16", &["profile", "--content-server-port", "70000"]),
    ("u16_negative", &["profile", "--api-port", "-1"]),
    ("u32", &["profile", "--audio-num-channels", "abc"]),
    ("u32_negative", &["profile", "--workers-max", "-1"]),
    ("u64", &["profile", "--random-seed", "-5"]),
    ("u64_text", &["profile", "--synthesis-max-isl", "x"]),
    ("i64", &["profile", "--fixed-schedule-start-offset", "abc"]),
    ("usize", &["profile", "--hf-output-len", "-1"]),
    ("f64", &["profile", "--slice-duration", "abc"]),
    ("vec_f64", &["profile", "--audio-sample-rates", "1,x"]),
    ("vec_u32", &["profile", "--audio-depths", "8,x"]),
    ("u32_range", &["profile", "--isl-block-size", "0"]),
    (
        "possible_values",
        &["profile", "--weka-nested-timestamp-basis", "bogus"],
    ),
    (
        "possible_values_other",
        &["profile", "--agent-harness-headers", "bogus"],
    ),
    ("log_level", &["profile", "--log-level", "bogus"]),
    ("log_level_missing", &["profile", "--log-level"]),
    (
        "from_str_duration",
        &["profile", "--warmup-duration", "bogus"],
    ),
    (
        "from_str_ramp",
        &["profile", "--warmup-concurrency-ramp-duration", "bogus"],
    ),
    ("enum_values", &["profile", "--url-strategy", "bogus"]),
    ("enum_values_ui", &["profile", "--ui", "bogus"]),
    ("enum_values_dispatch", &["profile", "--dispatch", "bogus"]),
    ("switch_with_value", &["profile", "--steady-state=true"]),
    ("unknown_flag", &["profile", "--log-levl", "info"]),
    (
        "repeated_single_value",
        &["profile", "--log-level", "info", "--log-level", "debug"],
    ),
    ("require_equals", &["kube", "profile", "--operator", "true"]),
    ("kube_tail", &["kube", "logs", "--tail", "abc"]),
    ("kube_interval", &["kube", "list", "--interval", "x"]),
    ("kube_dashboard_port", &["kube", "dashboard", "--port", "x"]),
    (
        "synthesize_num_sessions",
        &["synthesize", "--num-sessions", "x"],
    ),
    (
        "config_expand_format",
        &["config", "expand", "--format", "bogus"],
    ),
    (
        "analyze_trace_block_size",
        &["analyze-trace", "--block-size", "x"],
    ),
    ("validate_unknown", &["validate", "--bogus"]),
];

fn goldens_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/goldens/cli_surface")
}

fn regenerating() -> bool {
    std::env::var_os(REGENERATE_ENV).as_deref() == Some(std::ffi::OsStr::new("1"))
}

/// Run `aiperf <argv>` in an empty directory with an environment that cannot
/// change the rendering: no terminal width, no colour preference unless
/// `styled`, and no Python delegate.
fn invoke(argv: &[&str], styled: bool) -> String {
    let cwd = tempfile::tempdir().expect("empty cwd");
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args(argv)
        .current_dir(cwd.path())
        .env_remove("COLUMNS")
        .env_remove("NO_COLOR")
        .env_remove("CLICOLOR")
        .env_remove("CLICOLOR_FORCE")
        .env_remove(REGENERATE_ENV)
        .env("AIPERF_PYTHON", "this-python-does-not-exist");
    if styled {
        command.env("CLICOLOR_FORCE", "1");
    }
    let output = command
        .output()
        .unwrap_or_else(|error| panic!("spawn aiperf {}: {error}", argv.join(" ")));
    let stdout = normalize(&String::from_utf8_lossy(&output.stdout));
    let stderr = normalize(&String::from_utf8_lossy(&output.stderr));
    format!(
        "$ aiperf {}\nexit: {:?}\n--- stdout\n{stdout}--- stderr\n{stderr}",
        argv.join(" "),
        output.status.code()
    )
}

/// Replace the build-identity banner (`AIPerf 0.14.0 (<commit>)`), which
/// changes with every commit, by a fixed placeholder.
fn normalize(text: &str) -> String {
    let banner = format!("AIPerf {} (", env!("CARGO_PKG_VERSION"));
    text.lines()
        .map(|line| {
            if line == format!("AIPerf {}", env!("CARGO_PKG_VERSION")) || line.starts_with(&banner)
            {
                "AIPerf <version>".to_owned()
            } else {
                line.to_owned()
            }
        })
        .map(|line| line.trim_end().to_owned())
        .map(|line| line + "\n")
        .collect()
}

/// The subcommand paths a help text lists under `Commands:`.
fn listed_commands(help: &str) -> Vec<Vec<String>> {
    let mut commands = Vec::new();
    let mut inside = false;
    for line in help.lines() {
        if line.starts_with("Commands:") {
            inside = true;
            continue;
        }
        if !inside {
            continue;
        }
        if !line.starts_with("  ") {
            break;
        }
        let name = line
            .trim_start()
            .split("  ")
            .next()
            .unwrap_or_default()
            .trim();
        if !name.is_empty() && name != "help" {
            commands.push(name.split(' ').map(str::to_owned).collect());
        }
    }
    commands
}

/// Every command path reachable from the root help, plus the hidden roles.
///
/// A namespace that lists a multi-word leaf (`results list-runs`) names it
/// relative to itself; a leaf whose help repeats its parent's (a namespace
/// that answers for an unknown child) is not descended into.
fn command_paths() -> Vec<Vec<String>> {
    let mut paths: BTreeSet<Vec<String>> = BTreeSet::new();
    let mut queue: Vec<(Vec<String>, String)> = vec![(Vec::new(), String::new())];
    while let Some((path, parent_help)) = queue.pop() {
        if path
            .first()
            .is_some_and(|root| DELEGATED.contains(&root.as_str()))
        {
            continue;
        }
        if !paths.insert(path.clone()) {
            continue;
        }
        let mut argv: Vec<&str> = path.iter().map(String::as_str).collect();
        argv.push("--help");
        let help = invoke(&argv, false);
        let body = help
            .split_once("--- stdout\n")
            .map(|(_, body)| body)
            .unwrap_or_default();
        if !path.is_empty() && body == parent_help {
            paths.remove(&path);
            continue;
        }
        for child in listed_commands(body) {
            let mut next = path.clone();
            next.extend(child);
            queue.push((next, body.to_owned()));
        }
    }
    for hidden in HIDDEN_ROOTS {
        paths.insert(hidden.iter().map(|part| (*part).to_owned()).collect());
    }
    paths.into_iter().collect()
}

fn golden_name(argv: &[&str], styled: bool) -> String {
    let mut name = if argv.is_empty() {
        "root".to_owned()
    } else {
        argv.join("_").replace(['-', '='], "_")
    };
    if styled {
        name.push_str(".styled");
    }
    name + ".txt"
}

/// Compare every rendered invocation with its committed golden, or rewrite
/// the goldens when regenerating; stale goldens fail the comparison.
fn check(prefix: &str, rendered: BTreeMap<String, String>) {
    let dir = goldens_dir().join(prefix);
    if regenerating() {
        if dir.exists() {
            std::fs::remove_dir_all(&dir).expect("clear the golden directory");
        }
        std::fs::create_dir_all(&dir).expect("create the golden directory");
        for (name, text) in &rendered {
            std::fs::write(dir.join(name), text).expect("write a golden");
        }
        return;
    }
    let mut committed = BTreeSet::new();
    for entry in std::fs::read_dir(&dir).unwrap_or_else(|error| {
        panic!(
            "read {} ({error}); generate the goldens with `{REGENERATE_ENV}=1 cargo test -p \
             aiperf --test integration cli_surface_goldens::`",
            dir.display()
        )
    }) {
        committed.insert(
            entry
                .expect("golden entry")
                .file_name()
                .to_string_lossy()
                .into_owned(),
        );
    }
    let produced: BTreeSet<String> = rendered.keys().cloned().collect();
    assert_eq!(
        produced, committed,
        "the set of rendered invocations differs from the committed goldens"
    );
    let mut drifted = Vec::new();
    for (name, text) in &rendered {
        let golden = std::fs::read_to_string(dir.join(name)).expect("read a golden");
        if &golden != text {
            eprintln!("--- golden {name}\n{golden}\n+++ rendered {name}\n{text}");
            drifted.push(name.clone());
        }
    }
    assert!(
        drifted.is_empty(),
        "rendered command-line output drifted from the committed goldens: {drifted:#?}; if \
         this is a deliberate surface change, re-bless with `{REGENERATE_ENV}=1`"
    );
}

/// Every command's `-h` and `--help`, plain, plus the styled renderings.
#[test]
fn help_text_unchanged() {
    let mut rendered = BTreeMap::new();
    for path in command_paths() {
        for flag in ["-h", "--help"] {
            let mut argv: Vec<&str> = path.iter().map(String::as_str).collect();
            argv.push(flag);
            rendered.insert(golden_name(&argv, false), invoke(&argv, false));
        }
    }
    for argv in STYLED_HELP {
        rendered.insert(golden_name(argv, true), invoke(argv, true));
    }
    check("help", rendered);
}

/// One rejected value per value type and grammar rule: the exact
/// diagnostic, plain and styled, and its exit code.
#[test]
fn invalid_value_errors_unchanged() {
    let mut rendered = BTreeMap::new();
    for (name, argv) in REJECTIONS {
        rendered.insert(format!("{name}.txt"), invoke(argv, false));
    }
    rendered.insert(
        "log_level.styled.txt".to_owned(),
        invoke(&["profile", "--log-level", "bogus"], true),
    );
    check("errors", rendered);
}

/// A flag that allows hyphen values takes a negative number as its value
/// rather than as an unknown short flag.
#[test]
fn hyphen_value_flag_accepts_negative_number() {
    let matches = option_surface_gate_profile_command()
        .expect("spawn option-surface gate worker")
        .try_get_matches_from([
            "profile",
            "--fixed-schedule-start-offset",
            "-5",
            "--model",
            "m",
        ])
        .expect("a negative offset is a value");
    let raw: Vec<String> = matches
        .get_raw("fixed_schedule_start_offset")
        .expect("the offset is present")
        .map(|value| value.to_string_lossy().into_owned())
        .collect();
    assert_eq!(raw, ["-5"]);
}

/// A valueless switch refuses an attached value with clap's usage error.
#[test]
fn switch_rejects_value() {
    let error = option_surface_gate_profile_command()
        .expect("spawn option-surface gate worker")
        .try_get_matches_from(["profile", "--steady-state=true"])
        .expect_err("a switch takes no value");
    assert_eq!(error.kind(), clap::error::ErrorKind::TooManyValues);
    assert_eq!(error.exit_code(), 2);
}
