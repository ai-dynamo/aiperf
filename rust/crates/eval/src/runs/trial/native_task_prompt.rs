// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native task prompt material matching Harbor c3cc0d2 Terminus-2 discovery.
//!
//! Callers acquire skill discovery and file contents inside the task environment.
//! This module never opens controller-host paths, resolves credentials, changes
//! authored task source, or bounds/truncates the discovery output. MCP support
//! means configuration advertised in the prompt, not proven connectivity.

use std::{rc::Rc, time::Duration};

use crate::execution::{Deadline, task_runtime::TaskRuntime};
use crate::model::wire::mcp::{McpServerSpec, McpTransport};
use crate::model::wire::task::protocol::CommandPurpose;
use crate::model::wire::task::runtime::{CommandState, SettlementCause};
use aiperf_core::clock::Clock;

#[cfg(test)]
mod tests;
mod yaml;

/// A discovered skill's model-visible metadata; its location is inside the task.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SkillMetadata {
    name: String,
    description: String,
    location: String,
}

/// Native preparation failures distinguish the retained Agent allowance from
/// metadata/transport faults; only allowance expiry is a normal wall-limit stop.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum PreparationError {
    /// The already-started Agent deadline stopped preparation.
    AllowanceExpired,
    /// Static content-free failure; no task output or credential is included.
    Metadata(&'static str),
}

impl std::fmt::Display for PreparationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AllowanceExpired => formatter.write_str("native Agent allowance expired"),
            Self::Metadata(message) => formatter.write_str(message),
        }
    }
}

/// Derive prompt material from authored metadata and the opened task environment.
///
/// `None` preserves the caller's original spec/task without re-resolution. Full
/// command stdout travels through the shared private Harness spool, never the
/// model tool-output or diagnostic retention windows.
pub(super) async fn prepare(
    task: &TaskRuntime,
    clock: Rc<dyn Clock>,
    authored: &str,
    servers: &[McpServerSpec],
    skills_dir: Option<&str>,
    allowance: Option<&Deadline>,
) -> Result<Option<String>, PreparationError> {
    let skills_dir = skills_dir.filter(|directory| !directory.is_empty());
    if servers.is_empty() && skills_dir.is_none() {
        return Ok(None);
    }
    if allowance.is_some_and(|deadline| deadline.remaining().is_err()) {
        return Err(PreparationError::AllowanceExpired);
    }
    let mut instruction =
        mcp_instruction(authored.to_owned(), servers).map_err(PreparationError::Metadata)?;
    let mut skills = Vec::new();
    if let Some(directory) = skills_dir {
        let exists = directory_exists(task, clock.clone(), allowance, directory).await?;
        if exists {
            let discovery = task_stdout(
                task,
                clock.clone(),
                allowance,
                vec![
                    "/bin/sh".to_owned(),
                    "-c".to_owned(),
                    "find \"$1\" -mindepth 2 -maxdepth 2 -name SKILL.md -type f | sort".to_owned(),
                    "native-skills".to_owned(),
                    directory.to_owned(),
                ],
            )
            .await?;
            if let Some(discovery) = discovery {
                for path in skill_paths(&discovery) {
                    if let Some(content) = task_stdout(
                        task,
                        clock.clone(),
                        allowance,
                        vec!["cat".to_owned(), "--".to_owned(), path.clone()],
                    )
                    .await?
                        && let Some(metadata) =
                            skill_metadata(&path, &content).map_err(PreparationError::Metadata)?
                    {
                        skills.push(metadata);
                    }
                }
            }
        }
    }
    instruction = instruction_with_skills(instruction, &skills);
    if allowance.is_some_and(|deadline| deadline.remaining().is_err()) {
        return Err(PreparationError::AllowanceExpired);
    }
    Ok((instruction != authored).then_some(instruction))
}

// This is an observation/admission window, not a directory-command lifetime.
// No authored Agent bound means the command genuinely retains lifetime=None.
fn directory_window(allowance: Option<&Deadline>) -> Result<Duration, PreparationError> {
    let observe = Duration::from_secs(60);
    allowance.map_or(Ok(observe), |allowance| {
        allowance
            .remaining()
            .map(|remaining| remaining.min(observe))
            .map_err(|_| PreparationError::AllowanceExpired)
    })
}

async fn directory_exists(
    task: &TaskRuntime,
    clock: Rc<dyn Clock>,
    allowance: Option<&Deadline>,
    directory: &str,
) -> Result<bool, PreparationError> {
    let command = task
        .command(
            CommandPurpose::Harness,
            vec![
                "/bin/sh".to_owned(),
                "-c".to_owned(),
                "test -d \"$1\"".to_owned(),
                "native-skills".to_owned(),
                directory.to_owned(),
            ],
        )
        .map_err(|_| PreparationError::Metadata("native skill directory context is unavailable"))?;
    // Admission remains bounded independently of the untimed remote lifetime.
    let admission = Deadline::from_timeout(clock, directory_window(allowance)?);
    let mut session = task.start(command, &admission).await.map_err(|_| {
        if allowance.is_some_and(|limit| limit.remaining().is_err()) {
            PreparationError::AllowanceExpired
        } else {
            PreparationError::Metadata("native skill directory command could not start")
        }
    })?;
    loop {
        let wait = match directory_window(allowance) {
            Ok(wait) => wait,
            Err(error) => {
                session.settle(Duration::from_secs(60)).await.map_err(|_| {
                    PreparationError::Metadata("native skill directory command could not settle")
                })?;
                return Err(error);
            }
        };
        let observation = session.observe(wait).await.map_err(|_| {
            PreparationError::Metadata("native skill directory command could not be observed")
        })?;
        if observation.state == CommandState::Running {
            continue;
        }
        let settlement = session.settle(Duration::from_secs(60)).await.map_err(|_| {
            PreparationError::Metadata("native skill directory command could not settle")
        })?;
        if settlement.identity() != &task.identity()
            || settlement.command_id() != session.command_id()
        {
            return Err(PreparationError::Metadata(
                "native skill directory command identity mismatch",
            ));
        }
        return match settlement.state() {
            CommandState::Exited { exit_code } => Ok(exit_code == 0),
            _ => Err(PreparationError::Metadata(
                "native skill directory command did not exit",
            )),
        };
    }
}

fn command_window(allowance: Option<&Deadline>) -> Result<(Duration, bool), PreparationError> {
    let maximum = Duration::from_secs(10);
    match allowance {
        Some(allowance) => {
            let remaining = allowance
                .remaining()
                .map_err(|_| PreparationError::AllowanceExpired)?;
            Ok((remaining.min(maximum), remaining <= maximum))
        }
        None => Ok((maximum, false)),
    }
}

async fn task_stdout(
    task: &TaskRuntime,
    clock: Rc<dyn Clock>,
    allowance: Option<&Deadline>,
    argv: Vec<String>,
) -> Result<Option<String>, PreparationError> {
    let (window, is_allowance_limited) = command_window(allowance)?;
    let command = task
        .command(CommandPurpose::Harness, argv)
        .map_err(|_| PreparationError::Metadata("native skill command context is unavailable"))?;
    let deadline = Deadline::from_timeout(clock, window);
    let stdout = task
        .capture_harness_stdout(command, &deadline)
        .await
        .map_err(|_| {
            if allowance.is_some_and(|limit| limit.remaining().is_err())
                || (is_allowance_limited && deadline.remaining().is_err())
            {
                PreparationError::AllowanceExpired
            } else {
                PreparationError::Metadata("native skill discovery command failed")
            }
        })?;
    let settlement = stdout.settlement();
    if settlement.identity() != &task.identity() {
        return Err(PreparationError::Metadata(
            "native skill discovery command identity mismatch",
        ));
    }
    match settlement.state() {
        CommandState::Exited { exit_code: 0 } => {}
        CommandState::Exited { .. } => return Ok(None),
        CommandState::Settled {
            cause: SettlementCause::Deadline,
            ..
        } if is_allowance_limited => return Err(PreparationError::AllowanceExpired),
        _ => {
            return Err(PreparationError::Metadata(
                "native skill discovery command did not exit",
            ));
        }
    }
    // Read the original anonymous descriptor independently of its writer/clone
    // cursor. Chunking is not a retention limit; completeness is checked below.
    let mut content = Vec::new();
    let mut buffer = [0; 64 * 1024];
    loop {
        match aiperf_core::fsio::artifact_file::read_held_at(
            stdout.file(),
            &mut buffer,
            content.len() as u64,
        ) {
            Ok(0) => break,
            Ok(count) => content.extend_from_slice(&buffer[..count]),
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => {
                return Err(PreparationError::Metadata(
                    "native skill metadata could not be read",
                ));
            }
        }
    }
    if content.len() as u64 != stdout.length() {
        return Err(PreparationError::Metadata(
            "native skill metadata stdout was incomplete",
        ));
    }
    // Harbor's Docker exec decodes with errors='replace'. A bad filename then
    // fails its own cat and is skipped; unrelated valid skills remain visible.
    Ok(Some(String::from_utf8_lossy(&content).into_owned()))
}

/// Match Terminus-2's false `mcp_http_headers` capability before task effects.
///
/// Harbor c3cc0d2 rejects headers rather than advertise an unusable server.
pub(super) fn check_mcp_prompt_support(servers: &[McpServerSpec]) -> Result<(), &'static str> {
    if effective_servers(servers)
        .iter()
        .any(|server| !server.headers.is_empty())
    {
        return Err(
            "native shell agents cannot forward HTTP MCP headers (matching pinned Terminus-2)",
        );
    }
    Ok(())
}

/// Append only the server metadata exposed by Terminus-2 `1794-1803`.
///
/// No header names, templates, or resolved values enter the model instruction.
/// Empty registrations preserve the authored instruction byte-for-byte.
pub(super) fn mcp_instruction(
    mut instruction: String,
    servers: &[McpServerSpec],
) -> Result<String, &'static str> {
    check_mcp_prompt_support(servers)?;
    if servers.is_empty() {
        return Ok(instruction);
    }
    instruction
        .push_str("\n\nMCP Servers:\nThe following MCP servers are available for this task.\n");
    for server in effective_servers(servers) {
        instruction.push_str("- ");
        instruction.push_str(&server.name);
        instruction.push_str(": ");
        match server.transport {
            McpTransport::Stdio => {
                instruction.push_str("stdio transport, command: ");
                // Contract validation requires a command for stdio registrations.
                let command = server
                    .command
                    .as_deref()
                    .ok_or("stdio MCP command is absent")?;
                instruction.push_str(command);
                instruction.push(' ');
                instruction.push_str(&server.args.join(" "));
            }
            transport => {
                instruction.push_str(transport.as_str());
                instruction.push_str(" transport, url: ");
                let url = server.url.as_deref().ok_or("HTTP MCP URL is absent")?;
                instruction.push_str(url);
            }
        }
        instruction.push('\n');
    }
    Ok(instruction)
}

// Match Harbor: last value wins without
// moving the first occurrence's insertion position.
fn effective_servers(servers: &[McpServerSpec]) -> Vec<&McpServerSpec> {
    let mut merged: Vec<&McpServerSpec> = Vec::new();
    for server in servers {
        if let Some(previous) = merged.iter_mut().find(|item| item.name == server.name) {
            *previous = server;
        } else {
            merged.push(server);
        }
    }
    merged
}

/// Parse complete task-side `find | sort` output without changing its order.
///
/// The task's own locale and pipeline status govern discovery, as Terminus-2
/// `640-664` does. Nothing is read or sorted on the controller host here.
pub(super) fn skill_paths(find_stdout: &str) -> Vec<String> {
    let output = find_stdout.trim();
    if output.is_empty() {
        return Vec::new();
    }
    output.lines().map(str::to_owned).collect()
}

/// Parse YAML frontmatter using Terminus-2's opening/closing marker rules.
///
/// Malformed YAML, non-mappings, and missing fields are ignored. Present falsey
/// fields become empty XML text. Truthy non-string fields fail the trial, as
/// pinned ElementTree serialization does, rather than silently hiding a skill.
pub(super) fn skill_metadata(
    location: &str,
    skill_md: &str,
) -> Result<Option<SkillMetadata>, &'static str> {
    let Some(body) = skill_md.strip_prefix("---\n") else {
        return Ok(None);
    };
    let Some((frontmatter, _)) = body.split_once("\n---") else {
        return Ok(None);
    };
    let Some((name, description)) = yaml::metadata(frontmatter)? else {
        return Ok(None);
    };
    Ok(Some(SkillMetadata {
        name,
        description,
        location: location.to_owned(),
    }))
}

/// Append the same indented skill XML shape as Terminus-2 `678-691`.
///
/// Input order is the task-side discovery order produced by [`skill_paths`].
/// With no valid skills this returns the original bytes unchanged.
pub(super) fn instruction_with_skills(mut instruction: String, skills: &[SkillMetadata]) -> String {
    if skills.is_empty() {
        return instruction;
    }
    instruction.push_str("\n<available_skills>");
    for skill in skills {
        instruction.push_str("\n  <skill>");
        xml_element(&mut instruction, "name", &skill.name);
        xml_element(&mut instruction, "description", &skill.description);
        xml_element(&mut instruction, "location", &skill.location);
        instruction.push_str("\n  </skill>");
    }
    instruction.push_str("\n</available_skills>");
    instruction
}

fn xml_element(output: &mut String, name: &str, text: &str) {
    output.push_str("\n    <");
    output.push_str(name);
    if text.is_empty() {
        output.push_str(" />");
        return;
    }
    output.push('>');
    for character in text.chars() {
        match character {
            '&' => output.push_str("&amp;"),
            '<' => output.push_str("&lt;"),
            '>' => output.push_str("&gt;"),
            other => output.push(other),
        }
    }
    output.push_str("</");
    output.push_str(name);
    output.push('>');
}
