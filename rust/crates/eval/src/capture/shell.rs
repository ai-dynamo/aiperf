// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! POSIX shell words and external-agent argv rendering shared by validation,
//! installed-provider setup, and command execution.

/// Quotes one POSIX shell word, including embedded single quotes.
pub fn shell_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', r"'\''"))
}

/// The argv as one shell command: `exec` and each argument single-quoted.
pub fn shell_command(argv: &[String]) -> String {
    let mut command = String::from("exec");
    for argument in argv {
        command.push(' ');
        command.push_str(&shell_quote(argument));
    }
    command
}
