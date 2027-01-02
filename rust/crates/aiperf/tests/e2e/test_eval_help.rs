// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The eval namespace only advertises and dispatches explicit subcommands.

use std::process::Command;

use crate::common::exec_binary;

#[test]
fn bare_eval_prints_subcommand_help_without_writing_artifacts() {
    let directory = tempfile::tempdir().unwrap();
    let bare = Command::new(exec_binary())
        .arg("eval")
        .current_dir(directory.path())
        .output()
        .unwrap();
    let help = Command::new(exec_binary())
        .args(["eval", "--help"])
        .current_dir(directory.path())
        .output()
        .unwrap();

    assert!(bare.status.success(), "{bare:?}");
    assert!(help.status.success(), "{help:?}");
    assert!(bare.stderr.is_empty(), "{bare:?}");
    assert_eq!(
        String::from_utf8_lossy(&bare.stdout),
        String::from_utf8_lossy(&help.stdout)
    );
    let text = String::from_utf8(bare.stdout).unwrap();
    assert!(text.contains("Usage: aiperf eval <COMMAND>"), "{text}");
    for command in [
        "run",
        "resume",
        "regrade",
        "cleanup",
        "replay",
        "replay-compare",
        "report",
        "status",
        "compare",
        "export",
        "inspect",
        "dataset",
        "images",
        "eligibility",
    ] {
        assert!(
            text.lines()
                .any(|line| line.trim_start().starts_with(&format!("{command} "))),
            "missing subcommand {command}: {text}"
        );
    }
    assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 0);
}

/// A root-level option is a clap usage error (exit 2) reported before any
/// input is read: nothing reaches stdout and no artifact is created.
#[test]
fn eval_rejects_root_level_options_before_reading_inputs() {
    let directory = tempfile::tempdir().unwrap();
    for arguments in [
        vec!["--bogus".to_owned(), "missing-input".to_owned()],
        vec!["--bogus=missing-input".to_owned()],
    ] {
        let output = Command::new(exec_binary())
            .arg("eval")
            .args(&arguments)
            .current_dir(directory.path())
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2), "{arguments:?}: {output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("--bogus"), "{arguments:?}: {stderr}");
        assert!(output.stdout.is_empty(), "{arguments:?}: {output:?}");
    }
    assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 0);
}

#[test]
fn eval_subcommands_keep_their_own_help() {
    for command in [
        "run",
        "resume",
        "regrade",
        "cleanup",
        "replay",
        "replay-compare",
        "report",
        "status",
        "compare",
        "export",
        "inspect",
        "dataset",
        "images",
        "eligibility",
    ] {
        let output = Command::new(exec_binary())
            .args(["eval", command, "--help"])
            .output()
            .unwrap();
        assert!(output.status.success(), "{command}: {output:?}");
        assert!(output.stderr.is_empty(), "{command}: {output:?}");
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(text.contains("Usage:"), "{command}: {text}");
        assert!(text.contains(command), "{command}: {text}");
    }
}
