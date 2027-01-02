// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! External-agent termination facts shared by execution and durable reporting.

use aiperf_core::model::agent::cancel::CancelSource;
use serde::{Deserialize, Serialize};

use crate::model::wire::task::runtime::{
    CommandState, OwnedTaskIdentity, OwnedTaskIdentityWire, SettlementCause,
};
use aiperf_core::digest::artifact_digest::ArtifactDigest;

/// How the external command ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExternalTermination {
    /// The command exited with `code`.
    Exited {
        /// The process exit code.
        code: i32,
    },
    /// The command outlived its window (the wall stop) and was terminated
    /// with proof — or too little window remained for it to start; either
    /// way the container is kept and the wall limit is verified.
    WallTime,
    /// The caller cancelled the live agent; never verified as a wall limit.
    Cancelled {
        /// The caller's observed cancellation source.
        source: CancelSource,
    },
    /// The container was lost beneath the command, or the call was refused
    /// before it ran; never verified.
    SandboxLost,
}

/// Versioned terminal reporting data; live evidence is validated separately.
/// This data grants no process, grading-input or verifier authority.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "ExternalTerminalRecordWire")]
pub struct ExternalTerminalRecord {
    schema_version: u32,
    capture_session: ArtifactDigest,
    receipt: ArtifactDigest,
    #[serde(with = "OwnedTaskIdentityWire")]
    identity: OwnedTaskIdentity,
    command_id: String,
    #[serde(with = "CommandStateWire")]
    state: CommandState,
}
impl ExternalTerminalRecord {
    /// Checks record shape, not process, receipt or verifier authority.
    pub fn new(
        capture_session: ArtifactDigest,
        receipt: ArtifactDigest,
        identity: OwnedTaskIdentity,
        command_id: String,
        state: CommandState,
    ) -> Result<Self, InvalidExternalTerminalRecord> {
        if command_id.trim().is_empty() || matches!(state, CommandState::Running) {
            return Err(InvalidExternalTerminalRecord);
        }
        Ok(Self {
            schema_version: 1,
            capture_session,
            receipt,
            identity,
            command_id,
            state,
        })
    }

    /// Original canonical capture-session digest, not an observed capture claim.
    pub fn capture_session_digest(&self) -> &ArtifactDigest {
        &self.capture_session
    }

    /// Digest of the discarded private Driver candidate.
    pub fn receipt_digest(&self) -> &ArtifactDigest {
        &self.receipt
    }

    /// Exact task generation.
    pub fn identity(&self) -> &OwnedTaskIdentity {
        &self.identity
    }
    /// Exact command generation.
    pub fn command_id(&self) -> &str {
        &self.command_id
    }
    /// Terminal disposition; normal exit does not claim detached descendants died.
    pub fn state(&self) -> CommandState {
        self.state
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExternalTerminalRecordWire {
    schema_version: u32,
    capture_session: ArtifactDigest,
    receipt: ArtifactDigest,
    #[serde(with = "OwnedTaskIdentityWire")]
    identity: OwnedTaskIdentity,
    command_id: String,
    #[serde(with = "CommandStateWire")]
    state: CommandState,
}

impl TryFrom<ExternalTerminalRecordWire> for ExternalTerminalRecord {
    type Error = InvalidExternalTerminalRecord;

    fn try_from(wire: ExternalTerminalRecordWire) -> Result<Self, Self::Error> {
        if wire.schema_version != 1 {
            return Err(InvalidExternalTerminalRecord);
        }
        Self::new(
            wire.capture_session,
            wire.receipt,
            wire.identity,
            wire.command_id,
            wire.state,
        )
    }
}

/// Unknown-version, nonterminal or missing-command external terminal data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidExternalTerminalRecord;

impl std::fmt::Display for InvalidExternalTerminalRecord {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("invalid external terminal record")
    }
}

impl std::error::Error for InvalidExternalTerminalRecord {}

#[derive(Serialize, Deserialize)]
#[serde(remote = "SettlementCause", rename_all = "snake_case")]
enum SettlementCauseWire {
    /// Explicit caller stop.
    Cancelled,
    /// Authored command lifetime or live Agent budget exhausted.
    Deadline,
    /// Agent admission permanently closed before freeze.
    Quiescence,
}

#[derive(Serialize, Deserialize)]
#[serde(
    remote = "CommandState",
    tag = "kind",
    rename_all = "snake_case",
    deny_unknown_fields
)]
enum CommandStateWire {
    /// Command still owns its slot, including attachment/start in flight.
    Running,
    /// Leader exited normally and all output was drained.
    Exited { exit_code: i32 },
    /// Live command lineage was settled for the stated cause.
    Settled {
        exit_code: i32,
        #[serde(with = "SettlementCauseWire")]
        cause: SettlementCause,
    },
}
