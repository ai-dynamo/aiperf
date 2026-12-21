// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Run, deployment, entity, and stream identities.
//!
//! Entity identities distinguish repetition, trial, profile,
//! session/delegation path, model call, tool invocation, and verification
//! execution. Repeated tool names are never identities; producer-minted
//! stable ids are. Repetition and trial keys are the canonical
//! [`crate::model::wire::trial::identity`] values, revalidated on decode.

use crate::model::wire::trial::identity::RepetitionKey;
use crate::model::wire::trial::identity::TrialKey;
use serde::{Deserialize, Serialize};

use crate::model::observe::bounds;

/// Who an observation run is, independent of where it is served from.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunIdentity {
    /// Opaque run id. A local id binds the opened run directory's identity,
    /// not its reusable path string; a cluster id is derived from the
    /// deployment identity below. Clients treat it as opaque.
    pub run_id: String,
    /// The owning deployment, when the run is detached.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deployment: Option<DeploymentIdentity>,
}

/// Validates a raw run id's bounds at an admission boundary without
/// interpreting the opaque id: non-empty, within [`bounds::MAX_ID_CHARS`], no
/// control characters. Called wherever external data names a run (envelope
/// admission, cursor decode, projector construction) so an over-bounded id
/// fails closed instead of flowing into the projection.
pub fn validate_run_id(run_id: &str) -> Result<(), crate::model::observe::error::ObserveError> {
    if run_id.is_empty()
        || run_id.chars().count() > bounds::MAX_ID_CHARS
        || run_id.chars().any(char::is_control)
    {
        return Err(
            crate::model::observe::error::ObserveError::IdentityMismatch {
                reason: "run_id is empty, oversized, or contains control characters".to_owned(),
            },
        );
    }
    Ok(())
}

/// Validates one opaque identity string's bound without interpreting it:
/// non-empty, within [`bounds::MAX_ID_CHARS`], no control characters. The
/// reason names the dimension, never the string's content.
fn validate_opaque_id(
    what: &'static str,
    value: &str,
) -> Result<(), crate::model::observe::error::ObserveError> {
    if value.is_empty()
        || value.chars().count() > bounds::MAX_ID_CHARS
        || value.chars().any(char::is_control)
    {
        return Err(
            crate::model::observe::error::ObserveError::IdentityMismatch {
                reason: format!("{what} is empty, oversized, or contains control characters"),
            },
        );
    }
    Ok(())
}

/// The repetition key's profile and task segments under the opaque-id bound.
/// Wire decode already revalidates path safety through [`RepetitionKey`]'s own
/// admission rules; the observation contract's length bound is separate and
/// applies on in-process admission too.
fn validate_repetition_segments(
    repetition: &RepetitionKey,
) -> Result<(), crate::model::observe::error::ObserveError> {
    validate_opaque_id("endpoint profile id", &repetition.endpoint_profile_id)?;
    validate_opaque_id("task id", &repetition.task_id)
}

/// Validates every opaque identity string an entity carries: the profile
/// entity's id, session and invocation ids, and the profile/task segments
/// of every repetition or trial key. Called at both admission boundaries
/// (envelope decode and projection apply) so an over-bounded identity fails
/// closed wherever it enters instead of flowing into the projection.
pub fn validate_entity_id(
    entity: &EntityId,
) -> Result<(), crate::model::observe::error::ObserveError> {
    match entity {
        EntityId::Run => Ok(()),
        EntityId::Profile {
            endpoint_profile_id,
        } => validate_opaque_id("endpoint profile id", endpoint_profile_id),
        EntityId::Repetition { repetition } => validate_repetition_segments(repetition),
        EntityId::Trial { trial } | EntityId::Verification { trial, .. } => {
            validate_repetition_segments(&trial.repetition)
        }
        EntityId::Session { trial, session } | EntityId::ModelCall { trial, session, .. } => {
            validate_repetition_segments(&trial.repetition)?;
            validate_opaque_id("session id", session)
        }
        EntityId::ToolInvocation {
            trial,
            session,
            invocation,
        } => {
            validate_repetition_segments(&trial.repetition)?;
            validate_opaque_id("session id", session)?;
            validate_opaque_id("invocation id", invocation)
        }
    }
}

impl RunIdentity {
    /// Validates bounds without interpreting the opaque id.
    pub fn validate(&self) -> Result<(), crate::model::observe::error::ObserveError> {
        validate_run_id(&self.run_id)
    }
}

/// A detached run's Kubernetes identity. The namespace/name pair is never
/// sufficient: a deleted and recreated eval reuses it, so the UID is required.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeploymentIdentity {
    /// The eval's namespace.
    pub namespace: String,
    /// The eval's name.
    pub name: String,
    /// The eval custom resource's UID.
    pub uid: String,
}

/// The producer's observation epoch. A producer restart increments it;
/// committed state is then repaired from journal replay and old ephemeral
/// events remain explicitly incomplete.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ObservationEpoch(pub u64);

/// Transport order within one observation epoch. Never a journal sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct StreamSequence(pub u64);

/// A durable journal position: `(generation, seq)`, dense within one
/// generation file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JournalPosition {
    /// The journal generation (0 for `eval run`; regrades count up).
    pub generation: u32,
    /// The dense record sequence within that generation.
    pub seq: u64,
}

/// The entity one observation describes.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum EntityId {
    /// The run itself (generation lifecycle, admission, aggregates).
    Run,
    /// One endpoint profile (admission aborts, per-profile aggregates).
    Profile {
        /// The endpoint profile id.
        endpoint_profile_id: String,
    },
    /// One intended statistical observation.
    Repetition {
        /// The repetition.
        repetition: RepetitionKey,
    },
    /// One execution of a repetition.
    Trial {
        /// The trial.
        trial: TrialKey,
    },
    /// One agent session (root or delegated child) of a trial.
    Session {
        /// The trial owning the session.
        trial: TrialKey,
        /// The producer-minted stable session id (the delegation path
        /// element), never a display name.
        session: String,
    },
    /// One model call within a session.
    ModelCall {
        /// The trial owning the call.
        trial: TrialKey,
        /// The session the call ran in.
        session: String,
        /// The call's stable ordinal within the session.
        call_index: u64,
    },
    /// One tool invocation within a session.
    ToolInvocation {
        /// The trial owning the invocation.
        trial: TrialKey,
        /// The session the tool ran in.
        session: String,
        /// The producer-minted stable invocation id; a repeated tool name is
        /// not an id.
        invocation: String,
    },
    /// One verification execution of a trial. The verification generation
    /// is its own dimension, never overloaded as a trial index.
    Verification {
        /// The trial being verified.
        trial: TrialKey,
        /// The verification generation.
        verification: u32,
    },
}

/// Producer-assigned per-entity revision. Committed lifecycle observations
/// use the dense journal sequence; provisional observations use a
/// per-entity monotone counter. The reducer dedupes idempotently per fact
/// dimension and the two orderings never cross-compare: committed lifecycle
/// facts order by their durable journal position `(generation, seq)`
/// (carried in the envelope's own `journal` field), while provisional facts
/// order per fact dimension by this revision — newer replaces older, equal
/// is a duplicate, older is stale. A terminal update replaces a running
/// entity without duplicating the row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EntityRevision(pub u64);
