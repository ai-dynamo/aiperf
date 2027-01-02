// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Trial-owned bounded commands through the shared runtime's one command slot.

use crate::execution::{
    Deadline,
    task_runtime::{TaskCommandSession, TaskRuntime},
};
use crate::model::wire::task::protocol::CommandPurpose;
use crate::model::wire::task::runtime::{CommandState, TaskCommand, TaskCommandContext};
use aiperf_core::clock::Clock;
use std::{rc::Rc, time::Duration};

/// Bounded command output, obtained only after the runtime validates its terminal.
pub struct CommandOutput {
    code: i32,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}
impl CommandOutput {
    /// The authored exit code, not a transport status.
    pub fn exit_code(&self) -> i32 {
        self.code
    }
    /// Semantic Harness stdout, or persistence-safe Verifier stdout.
    /// File/tree transfer uses the separate artifact boundary.
    pub fn stdout(&self) -> &[u8] {
        &self.stdout
    }
    /// Retained diagnostic stderr.
    pub fn stderr(&self) -> &[u8] {
        &self.stderr
    }
}

/// Construct an explicit command from a context resolved before Agent mutation.
pub(crate) fn command(
    context: &TaskCommandContext,
    purpose: CommandPurpose,
    argv: Vec<String>,
) -> TaskCommand {
    TaskCommand {
        purpose,
        argv,
        cwd: context.cwd.clone(),
        environment: context.environment.clone(),
        uid: context.uid,
        gid: context.gid,
        groups: context.groups.clone(),
        stdin: Vec::new(),
        lifetime: None,
    }
}

/// Clear contents without replacing an existing directory or mount root.
pub(crate) fn empty_directory_argv(directory: &str, chmod: bool) -> Vec<String> {
    let mut script = r#"if [ -L "$1" ] || { [ -e "$1" ] && [ ! -d "$1" ]; }; then rm -rf "$1"; fi && mkdir -p "$1" && find "$1" -mindepth 1 -maxdepth 1 -exec rm -rf -- {} +"#.to_owned();
    if chmod {
        script.push_str(r#" && chmod 777 "$1""#);
    }
    vec![
        "/bin/sh".into(),
        "-c".into(),
        script,
        "aiperf-empty-directory".into(),
        directory.into(),
    ]
}

/// A proven command deadline is distinct from loss of runtime custody.
/// The Verifier deadline retains the settled command's redacted partial
/// stdout/stderr as timeout evidence; Harness stdout is semantic input to
/// Git IDs and byte-count parsing, never a persisted diagnostic substitute,
/// so non-diagnostic commands carry no output.
#[derive(Debug)]
pub(crate) enum CommandError {
    Deadline(Option<Box<(Vec<u8>, Vec<u8>)>>),
    Runtime(String),
}

impl std::fmt::Display for CommandError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Deadline(_) => {
                f.write_str("task command deadline exhausted after proven settlement")
            }
            Self::Runtime(reason) => f.write_str(reason),
        }
    }
}

impl std::error::Error for CommandError {}

impl From<CommandError> for String {
    fn from(error: CommandError) -> Self {
        error.to_string()
    }
}

/// Run one command under its original lifetime, without resetting it on observe.
pub(crate) async fn run(
    task: &TaskRuntime,
    mut command: TaskCommand,
    clock: &Rc<dyn Clock>,
    timeout: Duration,
) -> Result<CommandOutput, CommandError> {
    let deadline = Deadline::from_timeout(clock.clone(), timeout);
    command.lifetime = Some(timeout);
    let session = task
        .start(command, &deadline)
        .await
        .map_err(|e| CommandError::Runtime(e.to_string()))?;
    collect(session, &deadline, false).await
}

/// A native Verifier allowance is not an authored remote command lifetime.
/// Keep its original clock/start through admission and retained settlement.
pub(crate) async fn run_verifier(
    task: &TaskRuntime,
    command: TaskCommand,
    real: &Rc<dyn Clock>,
    allowance: &Deadline,
) -> Result<CommandOutput, CommandError> {
    let admission = Deadline::from_timeout(
        real.clone(),
        allowance
            .remaining()
            .map_err(|e| CommandError::Runtime(e.to_string()))?,
    );
    let session = task
        .start_verifier(command, allowance.clock_deadline(), &admission)
        .await
        .map_err(|e| CommandError::Runtime(e.to_string()))?;
    collect(session, allowance, true).await
}

async fn collect(
    mut session: TaskCommandSession,
    deadline: &Deadline,
    is_diagnostic_stdout: bool,
) -> Result<CommandOutput, CommandError> {
    loop {
        let observation = session
            .observe(Duration::from_secs(60))
            .await
            .map_err(|e| CommandError::Runtime(e.to_string()))?;
        let code = match observation.state {
            CommandState::Running => {
                if deadline.remaining().is_err() {
                    session
                        .settle(Duration::from_secs(60))
                        .await
                        .map_err(|e| CommandError::Runtime(e.to_string()))?;
                    return Err(CommandError::Deadline(
                        settled_diagnostic(&mut session, is_diagnostic_stdout).await,
                    ));
                }
                continue;
            }
            CommandState::Exited { exit_code } => exit_code,
            CommandState::Settled {
                cause: crate::model::wire::task::runtime::SettlementCause::Deadline,
                ..
            } => {
                return Err(CommandError::Deadline(
                    settled_diagnostic(&mut session, is_diagnostic_stdout).await,
                ));
            }
            CommandState::Settled { .. } => {
                return Err(CommandError::Runtime(
                    "task command was terminated before normal completion".into(),
                ));
            }
        };
        // Redact before any retained tail is cut. Harness stdout remains
        // semantic input to Git IDs and byte-count parsing, never a diagnostic
        // substitute; only Verifier stdout is persisted as command evidence.
        let diagnostic = session
            .observe_diagnostic(Duration::ZERO)
            .await
            .map_err(|e| CommandError::Runtime(e.to_string()))?;
        return Ok(CommandOutput {
            code,
            stdout: if is_diagnostic_stdout {
                diagnostic.stdout
            } else {
                observation.stdout
            },
            stderr: diagnostic.stderr,
        });
    }
}

/// Snapshot a settled command's redacted diagnostic tail as deadline evidence.
/// Restricted to the persistable Verifier path; capture happens only after the
/// command's bounded settlement, so the retained bytes describe work the
/// deadline interrupted rather than a live command's unfinished stream.
async fn settled_diagnostic(
    session: &mut TaskCommandSession,
    is_diagnostic_stdout: bool,
) -> Option<Box<(Vec<u8>, Vec<u8>)>> {
    if !is_diagnostic_stdout {
        return None;
    }
    session
        .observe_diagnostic(Duration::ZERO)
        .await
        .ok()
        .map(|diagnostic| Box::new((diagnostic.stdout, diagnostic.stderr)))
}

/// Run an explicit root Harness shell command using a pre-resolved context.
pub(crate) async fn harness_exec_bounded(
    task: &TaskRuntime,
    context: &TaskCommandContext,
    script: &str,
    clock: &Rc<dyn Clock>,
    timeout: Duration,
) -> Result<CommandOutput, String> {
    run(
        task,
        command(
            context,
            CommandPurpose::Harness,
            vec!["/bin/sh".into(), "-c".into(), script.into()],
        ),
        clock,
        timeout,
    )
    .await
    .map_err(String::from)
}

#[cfg(all(test, unix))]
#[expect(
    clippy::unreachable,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod reset_tests {
    use super::empty_directory_argv;
    use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};

    #[test]
    fn directory_reset_keeps_roots_and_does_not_follow_children_or_replacement_links() {
        for chmod in [false, true] {
            for kind in ["directory", "file", "symlink", "dangling", "missing"] {
                let root = tempfile::tempdir().unwrap();
                let directory = root.path().join("reset with spaces ' $ ; ü");
                let outside = root.path().join("outside");
                std::fs::create_dir(&outside).unwrap();
                std::fs::write(outside.join("sentinel"), b"untouched").unwrap();
                let original = match kind {
                    "directory" => {
                        std::fs::create_dir(&directory).unwrap();
                        std::fs::set_permissions(
                            &directory,
                            std::fs::Permissions::from_mode(0o750),
                        )
                        .unwrap();
                        std::fs::write(directory.join(".hidden"), b"private").unwrap();
                        std::fs::create_dir(directory.join("nested")).unwrap();
                        std::fs::write(directory.join("nested/file"), b"old").unwrap();
                        symlink(&outside, directory.join("link")).unwrap();
                        Some(std::fs::metadata(&directory).unwrap())
                    }
                    "file" => {
                        std::fs::write(&directory, b"not a directory").unwrap();
                        None
                    }
                    "symlink" => {
                        symlink(&outside, &directory).unwrap();
                        None
                    }
                    "dangling" => {
                        symlink(root.path().join("absent"), &directory).unwrap();
                        None
                    }
                    "missing" => None,
                    _ => unreachable!(),
                };
                for pass in 0..2 {
                    let argv = empty_directory_argv(directory.to_str().unwrap(), chmod);
                    let output = std::process::Command::new(&argv[0])
                        .args(&argv[1..])
                        .output()
                        .unwrap();
                    assert!(
                        output.status.success(),
                        "{kind}/{chmod}/{pass}: {}",
                        String::from_utf8_lossy(&output.stderr)
                    );
                    let metadata = std::fs::symlink_metadata(&directory).unwrap();
                    assert!(metadata.is_dir());
                    assert_eq!(std::fs::read_dir(&directory).unwrap().count(), 0);
                    assert_eq!(
                        std::fs::read(outside.join("sentinel")).unwrap(),
                        b"untouched"
                    );
                    if let Some(original) = &original {
                        assert_eq!(
                            (metadata.dev(), metadata.ino()),
                            (original.dev(), original.ino())
                        );
                        assert_eq!(metadata.mode() & 0o777, if chmod { 0o777 } else { 0o750 });
                    }
                }
            }
        }
    }
}
