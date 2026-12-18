// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Descriptive task-resource custody records, never live cleanup authority.

use crate::model::wire::task::runtime::{OwnedTaskIdentity, TaskRole, TrialExecutionContext};
use serde::{Deserialize, Deserializer, Serialize};

const SCHEMA: &str = "aiperf.eval.task-resource-custody/1";

/// Descriptive resource history for one exact execution and role.
/// Neither decoding nor a recorded release reconstructs provider cleanup authority.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TaskResourceCustodyEventV1 {
    /// Original scope, committed before the first create intent.
    Binding {
        /// Exact version of these event semantics.
        #[serde(deserialize_with = "deserialize_closed_schema")]
        schema: String,
        /// Original trial and outcome generation.
        execution: TrialExecutionContext,
        /// Role whose resources this journal records.
        role: TaskRole,
    },
    /// One prospective provider create trial, committed before any create effect.
    CreateIntent {
        /// Dense create-trial ordinal for this task within the scope.
        ordinal: u64,
        /// Whether the admitted preparation includes service activation.
        has_topology: bool,
        /// Original admitted resource selection; generation may still be empty.
        #[serde(with = "crate::model::wire::task::runtime::OwnedTaskIdentityWire")]
        identity: OwnedTaskIdentity,
    },
    /// A newly established immutable generation or container incarnation.
    Observed {
        /// Exact create call that produced this observation.
        ordinal: u64,
        /// Validated physical observation, never a recreated runtime handle.
        #[serde(with = "crate::model::wire::task::runtime::OwnedTaskIdentityWire")]
        identity: OwnedTaskIdentity,
    },
    /// The selected provider definitively rejected creation with no live resource.
    CreateRefused {
        /// Exact task whose current create call was rejected.
        task_id: String,
        /// Exact rejected create-call ordinal.
        ordinal: u64,
    },
    /// The live owner did not invoke create after publishing its intent.
    CreateNotStarted {
        /// Exact task whose prospective create call never began.
        task_id: String,
        /// Exact create-trial ordinal closed without provider effects.
        ordinal: u64,
    },
    /// Provider-validated service activation retaining the same outer resource.
    Activated {
        /// Exact create call whose outer resource was activated.
        ordinal: u64,
        /// Inner service identity observed after the admitted topology startup.
        #[serde(with = "crate::model::wire::task::runtime::OwnedTaskIdentityWire")]
        identity: OwnedTaskIdentity,
    },
    /// A followed same-generation container restart: the container ID and
    /// bind mounts were unchanged while the start generation moved, and the
    /// live owner re-bound its exec target (Harbor restart parity). A changed
    /// container ID or mount set is a new incarnation, fails closed, and is
    /// never recorded here.
    Restarted {
        /// Exact create call whose resource restarted in place.
        ordinal: u64,
        /// Unchanged exact identity; must equal the retained pin.
        #[serde(with = "crate::model::wire::task::runtime::OwnedTaskIdentityWire")]
        identity: OwnedTaskIdentity,
        /// `State.StartedAt` retained before this transition.
        previous_started_at: String,
        /// Freshly observed `State.StartedAt`.
        observed_started_at: String,
        /// `RestartCount` retained before this transition.
        previous_restart_count: u64,
        /// Freshly observed `RestartCount`.
        observed_restart_count: u64,
        /// Injected-clock observation instant, nanoseconds since Unix epoch.
        observed_at_ns: i64,
    },
    /// A followed recreate: the pinned container generation disappeared or
    /// changed and the target was re-resolved through the owning authority.
    /// Records both generations and both resolved image identities; an
    /// image-digest move across the recreate is followed (Harbor parity) but
    /// recorded here, never silent. Custody tracks the new generation.
    Recreated {
        /// Exact create call whose resource was recreated.
        ordinal: u64,
        /// The transition evidence (both identities, both resolved image
        /// identities, both start generations).
        #[serde(flatten)]
        transition: Box<RecreateTransitionRecord>,
    },
    /// Normal deletion intent, committed before the provider delete effect.
    DeleteRequested {
        /// Exact create call whose resource must be deleted.
        ordinal: u64,
        /// Latest validated identity retained by the live close owner.
        #[serde(with = "crate::model::wire::task::runtime::OwnedTaskIdentityWire")]
        identity: OwnedTaskIdentity,
    },
    /// Provider-qualified exact release, not an acknowledgement or plain absence.
    Released {
        /// Exact create call whose resource was qualified absent.
        ordinal: u64,
        /// Exact identity whose live deletion established qualified release.
        #[serde(with = "crate::model::wire::task::runtime::OwnedTaskIdentityWire")]
        identity: OwnedTaskIdentity,
    },
}

/// Wire record of a followed recreate transition. Boxed inside the event so
/// the custody enum stays small; the flattened fields keep the wire shape
/// `{"kind":"recreated","ordinal":..., ...}`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecreateTransitionRecord {
    /// Retained identity before re-resolution (previous container generation
    /// and image identity).
    #[serde(with = "crate::model::wire::task::runtime::OwnedTaskIdentityWire")]
    pub previous_identity: OwnedTaskIdentity,
    /// Re-resolved identity: the new container generation.
    #[serde(with = "crate::model::wire::task::runtime::OwnedTaskIdentityWire")]
    pub identity: OwnedTaskIdentity,
    /// Resolved daemon image identity before the recreate.
    pub previous_image_id: String,
    /// Resolved daemon image identity after the recreate.
    pub observed_image_id: String,
    /// Whether the previous generation was proven gone or stopped; only then
    /// does the transition kill its command lineages.
    pub previous_generation_retired: bool,
    /// Whether the previous generation is proven absent. Only an absent
    /// predecessor leaves custody; a stopped one is still deleted at close.
    pub previous_generation_absent: bool,
    /// `State.StartedAt` retained before this transition.
    pub previous_started_at: String,
    /// Freshly observed `State.StartedAt`.
    pub observed_started_at: String,
    /// `RestartCount` retained before this transition.
    pub previous_restart_count: u64,
    /// Freshly observed `RestartCount`.
    pub observed_restart_count: u64,
    /// Injected-clock observation instant, nanoseconds since Unix epoch.
    pub observed_at_ns: i64,
}

impl TaskResourceCustodyEventV1 {
    /// Describe the original logical scope without granting execution authority.
    pub fn binding(execution: TrialExecutionContext, role: TaskRole) -> Self {
        Self::Binding {
            schema: SCHEMA.into(),
            execution,
            role,
        }
    }
}

fn deserialize_closed_schema<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<String, D::Error> {
    let schema = String::deserialize(deserializer)?;
    if schema != SCHEMA {
        return Err(serde::de::Error::custom(
            "unknown task-resource custody schema",
        ));
    }
    Ok(schema)
}

#[derive(Clone)]
struct ResourceHistory {
    ordinal: u64,
    has_topology: bool,
    has_activated: bool,
    identity: OwnedTaskIdentity,
    /// Replaced generations still requiring absence proof. A followed
    /// recreate carries the previous generation here until its deletion is
    /// proven; lineage retirement and resource release are different proofs.
    superseded: Vec<OwnedTaskIdentity>,
    phase: ResourcePhase,
    /// The latest recorded restart transition's observed start generation;
    /// the next transition must chain from it, so replays and duplicates fail.
    restart_tail: Option<(String, u64)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ResourcePhase {
    Creating,
    Observed,
    Deleting,
    Released,
    NotCreated,
}

/// Pure replay index for descriptive records; contains no cleanup or execution handles.
#[derive(Clone)]
pub struct TaskResourceCustodyHistory {
    execution: TrialExecutionContext,
    role: TaskRole,
    entries: std::collections::BTreeMap<String, ResourceHistory>,
}

/// Borrowed descriptive frontier of one unresolved original create call.
/// These facts contain no writer, provider binding or cleanup authority.
pub struct TaskResourceCustodyPending<'history> {
    entry: &'history ResourceHistory,
}

impl TaskResourceCustodyPending<'_> {
    /// Exact original create-call ordinal, unrelated to outcome generation.
    pub fn ordinal(&self) -> u64 {
        self.entry.ordinal
    }

    /// Latest original identity whose delete intent governs all retained generations.
    pub fn current(&self) -> &OwnedTaskIdentity {
        &self.entry.identity
    }

    /// Whether the original current delete intent is already committed.
    pub fn is_delete_requested(&self) -> bool {
        self.entry.phase == ResourcePhase::Deleting
    }

    /// Exact unresolved generations in original predecessor-first release order.
    pub fn generations(&self) -> impl Iterator<Item = &OwnedTaskIdentity> {
        self.entry
            .superseded
            .iter()
            .chain(std::iter::once(&self.entry.identity))
    }
}

/// Borrowed descriptive terminal facts for one task in this history.
/// Absence or NotCreated does not prove actor finality, cleanup or retirement.
pub enum TaskResourceCustodyTerminalObservation<'history> {
    /// This history has never recorded a create intent for the requested task.
    NoCreateIntent,
    /// This exact create call was definitely refused or never invoked.
    NotCreated {
        /// Original create-call ordinal, not an outcome generation.
        ordinal: u64,
        /// Exact original creating selection retained by this terminal entry.
        identity: &'history OwnedTaskIdentity,
    },
    /// This exact current identity and all its predecessors were recorded released.
    Released {
        /// Original create-call ordinal, not an outcome generation.
        ordinal: u64,
        /// Latest exact recorded identity, including accepted transitions.
        identity: &'history OwnedTaskIdentity,
    },
}

impl TaskResourceCustodyHistory {
    /// Replay one complete bound history, refusing a missing or repeated binding.
    pub fn from_events(
        events: impl IntoIterator<Item = TaskResourceCustodyEventV1>,
    ) -> Result<Self, crate::model::wire::task::runtime::TaskRuntimeError> {
        use crate::model::wire::task::runtime::TaskRuntimeError;
        let mut events = events.into_iter();
        let Some(TaskResourceCustodyEventV1::Binding {
            schema,
            execution,
            role,
        }) = events.next()
        else {
            return Err(TaskRuntimeError::Uncertain);
        };
        if schema != SCHEMA || !execution.is_valid() {
            return Err(TaskRuntimeError::Uncertain);
        }
        let mut history = Self {
            execution,
            role,
            entries: std::collections::BTreeMap::new(),
        };
        for event in events {
            history.apply(&event)?;
        }
        Ok(history)
    }

    /// Recorded logical scope, not permission to reconstruct a trial.
    pub fn execution(&self) -> &TrialExecutionContext {
        &self.execution
    }

    /// Recorded role, independent of any newly requested operation.
    pub fn role(&self) -> TaskRole {
        self.role
    }

    /// Resources whose journal contains no matching definite refusal or
    /// release: the current generation plus every replaced generation still
    /// awaiting absence proof.
    pub fn unresolved_resources(&self) -> impl Iterator<Item = &OwnedTaskIdentity> {
        self.entries
            .values()
            .filter(|entry| {
                !matches!(
                    entry.phase,
                    ResourcePhase::Released | ResourcePhase::NotCreated
                )
            })
            .flat_map(|entry| {
                entry
                    .superseded
                    .iter()
                    .chain(std::iter::once(&entry.identity))
            })
    }

    /// Borrow original unresolved ordinals, phases and generations without authority.
    pub fn pending_resources(&self) -> impl Iterator<Item = TaskResourceCustodyPending<'_>> {
        self.entries
            .values()
            .filter(|entry| {
                !matches!(
                    entry.phase,
                    ResourcePhase::Released | ResourcePhase::NotCreated
                )
            })
            .map(|entry| TaskResourceCustodyPending { entry })
    }

    /// The current generation plus every superseded generation of one task,
    /// in the order they must be released (predecessors first).
    pub fn unresolved_generations(&self, task_id: &str) -> Vec<OwnedTaskIdentity> {
        match self.entries.get(task_id) {
            Some(entry)
                if !matches!(
                    entry.phase,
                    ResourcePhase::Released | ResourcePhase::NotCreated
                ) =>
            {
                let mut generations = entry.superseded.clone();
                generations.push(entry.identity.clone());
                generations
            }
            _ => Vec::new(),
        }
    }

    /// Next distinct create call; unresolved prior calls cannot be replaced.
    pub fn next_create_ordinal(
        &self,
        task_id: &str,
    ) -> Result<u64, crate::model::wire::task::runtime::TaskRuntimeError> {
        use crate::model::wire::task::runtime::TaskRuntimeError;
        match self.entries.get(task_id) {
            None => Ok(0),
            Some(entry)
                if matches!(
                    entry.phase,
                    ResourcePhase::Released | ResourcePhase::NotCreated
                ) =>
            {
                entry
                    .ordinal
                    .checked_add(1)
                    .ok_or(TaskRuntimeError::Uncertain)
            }
            Some(_) => Err(TaskRuntimeError::Uncertain),
        }
    }

    /// Whether this same create call already recorded this exact physical observation.
    pub fn has_observed_identity(&self, ordinal: u64, identity: &OwnedTaskIdentity) -> bool {
        self.entries.get(&identity.task_id).is_some_and(|entry| {
            entry.ordinal == ordinal
                && entry.phase == ResourcePhase::Observed
                && entry.identity == *identity
        })
    }

    /// Validate and apply one descriptive transition without performing any effect.
    /// Callers publishing events must commit bytes before adopting this new state.
    pub fn apply(
        &mut self,
        event: &TaskResourceCustodyEventV1,
    ) -> Result<(), crate::model::wire::task::runtime::TaskRuntimeError> {
        use crate::model::wire::task::runtime::{TaskRuntimeError, validate_resource_observation};
        use TaskResourceCustodyEventV1 as Event;
        if let Event::CreateIntent {
            ordinal,
            has_topology,
            identity,
        } = event
        {
            validate_identity(identity)?;
            if *ordinal != self.next_create_ordinal(&identity.task_id)? {
                return Err(TaskRuntimeError::Uncertain);
            }
            self.entries.insert(
                identity.task_id.clone(),
                ResourceHistory {
                    ordinal: *ordinal,
                    has_topology: *has_topology,
                    has_activated: false,
                    identity: identity.clone(),
                    superseded: Vec::new(),
                    phase: ResourcePhase::Creating,
                    restart_tail: None,
                },
            );
            return Ok(());
        }
        let (task_id, ordinal) = match event {
            Event::CreateRefused { task_id, ordinal }
            | Event::CreateNotStarted { task_id, ordinal } => (task_id, ordinal),
            Event::Observed { ordinal, identity }
            | Event::Activated { ordinal, identity }
            | Event::Restarted {
                ordinal, identity, ..
            }
            | Event::DeleteRequested { ordinal, identity }
            | Event::Released { ordinal, identity } => (&identity.task_id, ordinal),
            Event::Recreated {
                ordinal,
                transition,
            } => (&transition.previous_identity.task_id, ordinal),
            Event::Binding { .. } | Event::CreateIntent { .. } => {
                return Err(TaskRuntimeError::Uncertain);
            }
        };
        let mut entry = self
            .entries
            .get(task_id)
            .cloned()
            .ok_or(TaskRuntimeError::Uncertain)?;
        if entry.ordinal != *ordinal {
            return Err(TaskRuntimeError::Uncertain);
        }
        match event {
            Event::CreateRefused { .. } | Event::CreateNotStarted { .. }
                if entry.phase == ResourcePhase::Creating =>
            {
                entry.phase = ResourcePhase::NotCreated;
            }
            Event::Observed { identity, .. }
                if matches!(
                    entry.phase,
                    ResourcePhase::Creating | ResourcePhase::Observed
                ) =>
            {
                validate_identity(identity)?;
                validate_resource_observation(&entry.identity, identity)?;
                if entry.phase == ResourcePhase::Observed && entry.identity == *identity {
                    return Err(TaskRuntimeError::Uncertain);
                }
                entry.identity = identity.clone();
                entry.phase = ResourcePhase::Observed;
            }
            Event::Activated { identity, .. }
                if entry.phase == ResourcePhase::Observed
                    && entry.has_topology
                    && !entry.has_activated =>
            {
                validate_identity(identity)?;
                if identity.task_id != entry.identity.task_id
                    || identity.backend != entry.identity.backend
                    || identity.site != entry.identity.site
                    || identity.resource != entry.identity.resource
                    || identity.generation != entry.identity.generation
                    || identity.container_generation.is_none()
                {
                    return Err(TaskRuntimeError::Identity);
                }
                entry.identity = identity.clone();
                entry.has_activated = true;
            }
            Event::Restarted {
                identity,
                previous_started_at,
                observed_started_at,
                previous_restart_count,
                observed_restart_count,
                ..
            } if entry.phase == ResourcePhase::Observed => {
                // A followed restart never mutates custody: the identity must
                // equal the retained pin exactly, the recorded start
                // generation must actually move, and each transition must
                // chain from the last recorded one. The entry stays Observed,
                // so a later restart records the next transition from it.
                validate_identity(identity)?;
                if entry.identity != *identity {
                    return Err(TaskRuntimeError::Identity);
                }
                let previous = (previous_started_at.clone(), *previous_restart_count);
                if previous == (observed_started_at.clone(), *observed_restart_count)
                    || entry
                        .restart_tail
                        .as_ref()
                        .is_some_and(|tail| *tail != previous)
                {
                    return Err(TaskRuntimeError::Uncertain);
                }
                entry.restart_tail = Some((observed_started_at.clone(), *observed_restart_count));
            }
            Event::Recreated { transition, .. } if entry.phase == ResourcePhase::Observed => {
                // A followed recreate re-binds custody to the new generation:
                // it must chain from the retained pin exactly, keep the task
                // and container selection, and actually move the generation.
                // The image identity may move (tag move) and is recorded, so
                // the digest transition is never silent. The restart chain
                // restarts from the new generation's start observation.
                let transition = transition.as_ref();
                validate_identity(&transition.identity)?;
                if entry.identity != transition.previous_identity {
                    return Err(TaskRuntimeError::Identity);
                }
                // A predecessor not proven absent stays in cleanup custody
                // until its own deletion is proven.
                if !transition.previous_generation_absent {
                    entry.superseded.push(transition.previous_identity.clone());
                }
                if transition.identity.task_id != entry.identity.task_id
                    || transition.identity.backend != entry.identity.backend
                    || transition.identity.site != entry.identity.site
                    || transition.identity.resource != entry.identity.resource
                    || transition.identity.container != entry.identity.container
                    || (transition.identity.generation == entry.identity.generation
                        && transition.identity.container_generation
                            == entry.identity.container_generation)
                {
                    return Err(TaskRuntimeError::Uncertain);
                }
                entry.identity = transition.identity.clone();
                entry.restart_tail = Some((
                    transition.observed_started_at.clone(),
                    transition.observed_restart_count,
                ));
            }
            Event::DeleteRequested { identity, .. }
                if matches!(
                    entry.phase,
                    ResourcePhase::Creating | ResourcePhase::Observed
                ) && entry.identity == *identity =>
            {
                entry.phase = ResourcePhase::Deleting;
            }
            Event::Released { identity, .. } if entry.phase == ResourcePhase::Deleting => {
                if entry.identity == *identity {
                    // The current generation closes the entry only once every
                    // recorded predecessor is proven absent.
                    if !entry.superseded.is_empty() {
                        return Err(TaskRuntimeError::Uncertain);
                    }
                    entry.phase = ResourcePhase::Released;
                } else if let Some(position) = entry
                    .superseded
                    .iter()
                    .position(|superseded| superseded == identity)
                {
                    entry.superseded.remove(position);
                } else {
                    return Err(TaskRuntimeError::Uncertain);
                }
            }
            _ => return Err(TaskRuntimeError::Uncertain),
        }
        self.entries.insert(task_id.clone(), entry);
        Ok(())
    }

    /// Describe exact original terminal accounting without granting retirement.
    /// A caller must separately prove its original actor cannot create again and
    /// that private/provider cleanup completed; decoded history cannot prove that.
    pub fn terminal_observation(
        &self,
        identity: &OwnedTaskIdentity,
    ) -> Result<
        TaskResourceCustodyTerminalObservation<'_>,
        crate::model::wire::task::runtime::TaskRuntimeError,
    > {
        use crate::model::wire::task::runtime::TaskRuntimeError;
        validate_identity(identity)?;
        let Some(entry) = self.entries.get(&identity.task_id) else {
            return Ok(TaskResourceCustodyTerminalObservation::NoCreateIntent);
        };
        if entry.identity != *identity {
            return Err(TaskRuntimeError::Identity);
        }
        if !entry.superseded.is_empty() {
            return Err(TaskRuntimeError::Uncertain);
        }
        match entry.phase {
            ResourcePhase::NotCreated => Ok(TaskResourceCustodyTerminalObservation::NotCreated {
                ordinal: entry.ordinal,
                identity: &entry.identity,
            }),
            ResourcePhase::Released => Ok(TaskResourceCustodyTerminalObservation::Released {
                ordinal: entry.ordinal,
                identity: &entry.identity,
            }),
            _ => Err(TaskRuntimeError::Uncertain),
        }
    }
}

fn validate_identity(
    identity: &OwnedTaskIdentity,
) -> Result<(), crate::model::wire::task::runtime::TaskRuntimeError> {
    if [
        &identity.task_id,
        &identity.backend,
        &identity.site,
        &identity.resource,
        &identity.container,
        &identity.image,
    ]
    .into_iter()
    .any(String::is_empty)
        || identity
            .container_generation
            .as_ref()
            .is_some_and(String::is_empty)
    {
        return Err(crate::model::wire::task::runtime::TaskRuntimeError::Identity);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> (TaskResourceCustodyHistory, OwnedTaskIdentity) {
        let mut execution = TrialExecutionContext {
            profile: "model".into(),
            task: "task".into(),
            repetition_index: 0,
            trial: 0,
            generation: 0,
        };
        execution.generation = 1;
        let mut identity = crate::model::wire::task::runtime::OwnedTaskIdentity {
            task_id: "original-task".into(),
            backend: "docker-cli".into(),
            site: "original-site".into(),
            resource: "original-resource".into(),
            generation: "original-generation".into(),
            container_generation: None,
            container: "main".into(),
            image: "original-image".into(),
        };
        identity.generation.clear();
        let history =
            TaskResourceCustodyHistory::from_events([TaskResourceCustodyEventV1::binding(
                execution,
                TaskRole::Verifier,
            )])
            .unwrap();
        (history, identity)
    }

    fn intent(
        history: &mut TaskResourceCustodyHistory,
        identity: &OwnedTaskIdentity,
        ordinal: u64,
        has_topology: bool,
    ) {
        history
            .apply(&TaskResourceCustodyEventV1::CreateIntent {
                ordinal,
                has_topology,
                identity: identity.clone(),
            })
            .unwrap();
    }

    #[test]
    fn scope_requires_original_binding_and_valid_execution() {
        use TaskResourceCustodyEventV1 as Event;
        let (mut history, identity) = fixture();
        assert_eq!(history.role(), TaskRole::Verifier);
        assert_eq!(history.execution().generation, 1);
        assert!(TaskResourceCustodyHistory::from_events([]).is_err());
        let binding = Event::binding(history.execution().clone(), history.role());
        assert!(history.apply(&binding).is_err());
        let mut execution = history.execution().clone();
        execution.task = "../foreign".into();
        assert!(
            TaskResourceCustodyHistory::from_events([Event::binding(
                execution,
                TaskRole::Verifier
            )])
            .is_err()
        );
        assert!(
            history
                .apply(&Event::Released {
                    ordinal: 0,
                    identity
                })
                .is_err()
        );
        assert_eq!(history.unresolved_resources().count(), 0);
    }

    #[test]
    fn each_refused_create_call_requires_a_new_dense_ordinal() {
        use TaskResourceCustodyEventV1 as Event;
        let (mut history, identity) = fixture();
        intent(&mut history, &identity, 0, false);
        assert_eq!(history.unresolved_resources().count(), 1);
        assert!(history.next_create_ordinal(&identity.task_id).is_err());
        assert!(
            history
                .apply(&Event::CreateRefused {
                    task_id: identity.task_id.clone(),
                    ordinal: 1
                })
                .is_err()
        );
        history
            .apply(&Event::CreateRefused {
                task_id: identity.task_id.clone(),
                ordinal: 0,
            })
            .unwrap();
        assert_eq!(history.unresolved_resources().count(), 0);
        assert_eq!(history.next_create_ordinal(&identity.task_id).unwrap(), 1);
        assert!(
            history
                .apply(&Event::CreateIntent {
                    ordinal: 2,
                    has_topology: false,
                    identity: identity.clone()
                })
                .is_err()
        );
        intent(&mut history, &identity, 1, false);
        assert!(
            history
                .apply(&Event::Released {
                    ordinal: 1,
                    identity: identity.clone()
                })
                .is_err()
        );
        history
            .apply(&Event::DeleteRequested {
                ordinal: 1,
                identity: identity.clone(),
            })
            .unwrap();
        assert!(
            history
                .apply(&Event::Released {
                    ordinal: 0,
                    identity: identity.clone()
                })
                .is_err()
        );
        history
            .apply(&Event::Released {
                ordinal: 1,
                identity: identity.clone(),
            })
            .unwrap();
        assert_eq!(history.unresolved_resources().count(), 0);
        assert_eq!(history.next_create_ordinal(&identity.task_id).unwrap(), 2);
    }

    #[test]
    fn never_invoked_create_is_distinct_from_provider_refusal_and_live_release() {
        use TaskResourceCustodyEventV1 as Event;
        let (mut history, mut identity) = fixture();
        intent(&mut history, &identity, 0, false);
        history
            .apply(&Event::CreateNotStarted {
                ordinal: 0,
                task_id: identity.task_id.clone(),
            })
            .unwrap();
        assert_eq!(history.unresolved_resources().count(), 0);
        intent(&mut history, &identity, 1, false);
        identity.generation = "observed-generation".into();
        history
            .apply(&Event::Observed {
                ordinal: 1,
                identity: identity.clone(),
            })
            .unwrap();
        assert!(
            history
                .apply(&Event::CreateNotStarted {
                    ordinal: 1,
                    task_id: identity.task_id.clone()
                })
                .is_err()
        );
        assert_eq!(
            history.unresolved_resources().cloned().collect::<Vec<_>>(),
            vec![identity]
        );
    }

    #[test]
    fn physical_observations_are_monotonic_and_invalid_edges_do_not_mutate() {
        use TaskResourceCustodyEventV1 as Event;
        let (mut history, mut identity) = fixture();
        intent(&mut history, &identity, 0, false);
        assert!(
            history
                .apply(&Event::Observed {
                    ordinal: 0,
                    identity: identity.clone()
                })
                .is_err()
        );
        identity.generation = "original-generation".into();
        history
            .apply(&Event::Observed {
                ordinal: 0,
                identity: identity.clone(),
            })
            .unwrap();
        identity.container_generation = Some("original-incarnation".into());
        history
            .apply(&Event::Observed {
                ordinal: 0,
                identity: identity.clone(),
            })
            .unwrap();
        assert!(history.has_observed_identity(0, &identity));
        assert!(!history.has_observed_identity(1, &identity));
        assert!(
            history
                .apply(&Event::Observed {
                    ordinal: 0,
                    identity: identity.clone()
                })
                .is_err()
        );
        for field in 0..10 {
            let mut changed = identity.clone();
            match field {
                0 => changed.task_id = "foreign-task".into(),
                1 => changed.backend = "foreign-backend".into(),
                2 => changed.site = "foreign-site".into(),
                3 => changed.resource = "foreign-resource".into(),
                4 => changed.container = "foreign-container".into(),
                5 => changed.image = "foreign-image".into(),
                6 => changed.generation = "foreign-generation".into(),
                7 => changed.container_generation = Some("foreign-incarnation".into()),
                8 => changed.container_generation = None,
                9 => changed.container_generation = Some(String::new()),
                _ => panic!("unexpected test case"),
            }
            assert!(
                history
                    .apply(&Event::Observed {
                        ordinal: 0,
                        identity: changed
                    })
                    .is_err()
            );
            assert_eq!(
                history.unresolved_resources().cloned().collect::<Vec<_>>(),
                vec![identity.clone()]
            );
        }
        history
            .apply(&Event::DeleteRequested {
                ordinal: 0,
                identity: identity.clone(),
            })
            .unwrap();
        assert!(
            history
                .apply(&Event::Observed {
                    ordinal: 0,
                    identity: identity.clone()
                })
                .is_err()
        );
        history
            .apply(&Event::Released {
                ordinal: 0,
                identity,
            })
            .unwrap();
        assert_eq!(history.unresolved_resources().count(), 0);
    }

    #[test]
    fn topology_activation_preserves_outer_custody_without_flat_identity_equality() {
        use TaskResourceCustodyEventV1 as Event;
        for has_topology in [false, true] {
            let (mut history, mut outer) = fixture();
            intent(&mut history, &outer, 0, has_topology);
            outer.generation = "outer-generation".into();
            history
                .apply(&Event::Observed {
                    ordinal: 0,
                    identity: outer.clone(),
                })
                .unwrap();
            let mut active = outer.clone();
            active.image = "service-image".into();
            active.container = "service-container".into();
            active.container_generation = Some("service-incarnation".into());
            let activation = Event::Activated {
                ordinal: 0,
                identity: active.clone(),
            };
            if !has_topology {
                assert!(history.apply(&activation).is_err());
                continue;
            }
            let mut foreign = active.clone();
            foreign.generation = "foreign-generation".into();
            assert!(
                history
                    .apply(&Event::Activated {
                        ordinal: 0,
                        identity: foreign
                    })
                    .is_err()
            );
            history.apply(&activation).unwrap();
            assert!(history.apply(&activation).is_err());
            assert!(history.has_observed_identity(0, &active));
            history
                .apply(&Event::DeleteRequested {
                    ordinal: 0,
                    identity: active.clone(),
                })
                .unwrap();
            history
                .apply(&Event::Released {
                    ordinal: 0,
                    identity: active,
                })
                .unwrap();
            assert_eq!(history.unresolved_resources().count(), 0);
        }
    }

    #[test]
    fn followed_restarts_record_transitions_without_mutating_custody() {
        use TaskResourceCustodyEventV1 as Event;
        let (mut history, mut identity) = fixture();
        intent(&mut history, &identity, 0, false);
        identity.generation = "original-generation".into();
        history
            .apply(&Event::Observed {
                ordinal: 0,
                identity: identity.clone(),
            })
            .unwrap();
        let restart =
            |previous: &str, observed: &str, previous_count, observed_count| Event::Restarted {
                ordinal: 0,
                identity: identity.clone(),
                previous_started_at: previous.into(),
                observed_started_at: observed.into(),
                previous_restart_count: previous_count,
                observed_restart_count: observed_count,
                observed_at_ns: 42,
            };
        // No observed transition is not evidence and mutates nothing.
        assert!(history.apply(&restart("t1", "t1", 0, 0)).is_err());
        // A changed identity is a new incarnation and fails closed.
        let mut foreign = restart("t1", "t2", 0, 1);
        if let Event::Restarted { identity, .. } = &mut foreign {
            identity.container_generation = Some("foreign-incarnation".into());
        }
        assert!(history.apply(&foreign).is_err());
        // Each followed restart records from the unchanged pinned identity.
        history.apply(&restart("t1", "t2", 0, 1)).unwrap();
        history.apply(&restart("t2", "t3", 1, 2)).unwrap();
        assert_eq!(
            history.unresolved_resources().cloned().collect::<Vec<_>>(),
            vec![identity.clone()]
        );
        // Restart evidence is never admitted before observation or after release.
        let (mut unobserved, fresh) = fixture();
        intent(&mut unobserved, &fresh, 0, false);
        assert!(
            unobserved
                .apply(&Event::Restarted {
                    ordinal: 0,
                    identity: fresh.clone(),
                    previous_started_at: "t1".into(),
                    observed_started_at: "t2".into(),
                    previous_restart_count: 0,
                    observed_restart_count: 1,
                    observed_at_ns: 42,
                })
                .is_err()
        );
        history
            .apply(&Event::DeleteRequested {
                ordinal: 0,
                identity: identity.clone(),
            })
            .unwrap();
        assert!(history.apply(&restart("t3", "t4", 2, 3)).is_err());
    }

    #[test]
    fn followed_restart_after_topology_activation_keeps_the_activated_identity() {
        use TaskResourceCustodyEventV1 as Event;
        let (mut history, mut outer) = fixture();
        intent(&mut history, &outer, 0, true);
        outer.generation = "outer-generation".into();
        history
            .apply(&Event::Observed {
                ordinal: 0,
                identity: outer.clone(),
            })
            .unwrap();
        let mut active = outer.clone();
        active.container = "service-container".into();
        active.container_generation = Some("service-incarnation".into());
        history
            .apply(&Event::Activated {
                ordinal: 0,
                identity: active.clone(),
            })
            .unwrap();
        // The outer identity is no longer the custody identity after activation.
        assert!(
            history
                .apply(&Event::Restarted {
                    ordinal: 0,
                    identity: outer,
                    previous_started_at: "t1".into(),
                    observed_started_at: "t2".into(),
                    previous_restart_count: 0,
                    observed_restart_count: 1,
                    observed_at_ns: 42,
                })
                .is_err()
        );
        history
            .apply(&Event::Restarted {
                ordinal: 0,
                identity: active.clone(),
                previous_started_at: "t1".into(),
                observed_started_at: "t2".into(),
                previous_restart_count: 0,
                observed_restart_count: 1,
                observed_at_ns: 42,
            })
            .unwrap();
        assert_eq!(
            history.unresolved_resources().cloned().collect::<Vec<_>>(),
            vec![active]
        );
    }

    #[test]
    fn followed_recreate_rebinds_custody_to_the_new_generation() {
        use TaskResourceCustodyEventV1 as Event;
        let (mut history, mut identity) = fixture();
        intent(&mut history, &identity, 0, false);
        identity.generation = "original-generation".into();
        history
            .apply(&Event::Observed {
                ordinal: 0,
                identity: identity.clone(),
            })
            .unwrap();
        let mut recreated = identity.clone();
        recreated.generation = "new-generation".into();
        let recreate =
            |previous: &crate::model::wire::task::runtime::OwnedTaskIdentity,
             observed: &crate::model::wire::task::runtime::OwnedTaskIdentity| {
                Event::Recreated {
                    ordinal: 0,
                    transition: Box::new(RecreateTransitionRecord {
                        previous_identity: previous.clone(),
                        identity: observed.clone(),
                        previous_image_id: "sha256:old".into(),
                        observed_image_id: "sha256:new".into(),
                        previous_generation_absent: true,
                        previous_generation_retired: true,
                        previous_started_at: "t1".into(),
                        observed_started_at: "t2".into(),
                        previous_restart_count: 0,
                        observed_restart_count: 0,
                        observed_at_ns: 42,
                    }),
                }
            };
        // A recreate must chain from the retained pin and move the generation.
        let mut foreign = identity.clone();
        foreign.generation = "foreign-generation".into();
        assert!(history.apply(&recreate(&foreign, &recreated)).is_err());
        assert!(history.apply(&recreate(&identity, &identity)).is_err());
        history.apply(&recreate(&identity, &recreated)).unwrap();
        assert_eq!(
            history.unresolved_resources().cloned().collect::<Vec<_>>(),
            vec![recreated.clone()]
        );
        // A restart after the recreate chains from the recreate's observation.
        history
            .apply(&Event::Restarted {
                ordinal: 0,
                identity: recreated.clone(),
                previous_started_at: "t2".into(),
                observed_started_at: "t3".into(),
                previous_restart_count: 0,
                observed_restart_count: 1,
                observed_at_ns: 43,
            })
            .unwrap();
        history
            .apply(&Event::DeleteRequested {
                ordinal: 0,
                identity: recreated.clone(),
            })
            .unwrap();
        history
            .apply(&Event::Released {
                ordinal: 0,
                identity: recreated,
            })
            .unwrap();
        assert_eq!(history.unresolved_resources().count(), 0);
    }

    #[test]
    fn recreate_retains_superseded_generations_until_each_is_proven_absent() {
        use TaskResourceCustodyEventV1 as Event;
        let (mut history, mut identity) = fixture();
        intent(&mut history, &identity, 0, false);
        identity.generation = "gen-a".into();
        history
            .apply(&Event::Observed {
                ordinal: 0,
                identity: identity.clone(),
            })
            .unwrap();
        let mut recreated = identity.clone();
        recreated.generation = "gen-b".into();
        let recreate =
            |absent: bool,
             previous: &crate::model::wire::task::runtime::OwnedTaskIdentity,
             observed: &crate::model::wire::task::runtime::OwnedTaskIdentity| {
                Event::Recreated {
                    ordinal: 0,
                    transition: Box::new(RecreateTransitionRecord {
                        previous_identity: previous.clone(),
                        identity: observed.clone(),
                        previous_image_id: "sha256:old".into(),
                        observed_image_id: "sha256:new".into(),
                        previous_generation_retired: !absent,
                        previous_generation_absent: absent,
                        previous_started_at: "t1".into(),
                        observed_started_at: "t2".into(),
                        previous_restart_count: 0,
                        observed_restart_count: 0,
                        observed_at_ns: 42,
                    }),
                }
            };
        // A predecessor not proven absent stays in cleanup custody.
        history
            .apply(&recreate(false, &identity, &recreated))
            .unwrap();
        assert_eq!(history.unresolved_resources().count(), 2);
        // The current generation's release is refused while a predecessor is
        // still unresolved.
        history
            .apply(&Event::DeleteRequested {
                ordinal: 0,
                identity: recreated.clone(),
            })
            .unwrap();
        assert!(
            history
                .apply(&Event::Released {
                    ordinal: 0,
                    identity: recreated.clone()
                })
                .is_err()
        );
        // The predecessor's release is recorded by ID; then the entry closes.
        history
            .apply(&Event::Released {
                ordinal: 0,
                identity: identity.clone(),
            })
            .unwrap();
        history
            .apply(&Event::Released {
                ordinal: 0,
                identity: recreated.clone(),
            })
            .unwrap();
        assert_eq!(history.unresolved_resources().count(), 0);
    }

    #[test]
    fn followed_recreate_wire_is_strict_and_roundtrips() {
        use TaskResourceCustodyEventV1 as Event;
        let (_, mut previous_identity) = fixture();
        previous_identity.generation = "original-generation".into();
        let mut identity = previous_identity.clone();
        identity.generation = "new-generation".into();
        let event = Event::Recreated {
            ordinal: 0,
            transition: Box::new(RecreateTransitionRecord {
                previous_identity,
                identity,
                previous_image_id: "sha256:old".into(),
                observed_image_id: "sha256:new".into(),
                previous_generation_absent: true,
                previous_generation_retired: true,
                previous_started_at: "t1".into(),
                observed_started_at: "t2".into(),
                previous_restart_count: 0,
                observed_restart_count: 0,
                observed_at_ns: 42,
            }),
        };
        let bytes = serde_json::to_string(&event).unwrap();
        assert_eq!(serde_json::from_str::<Event>(&bytes).unwrap(), event);
        for changed in [
            bytes.replacen("\"kind\":\"recreated\"", "\"kind\":\"observed\"", 1),
            bytes.replacen("\"observed_at_ns\":42", "\"observed_at_ns\":null", 1),
            bytes.replacen("\"identity\":{", "\"identity\":{\"unknown\":true,", 1),
        ] {
            assert_ne!(changed, bytes);
            assert!(serde_json::from_str::<serde_json::Value>(&changed).is_ok());
            assert!(serde_json::from_str::<Event>(&changed).is_err());
        }
    }

    #[test]
    fn followed_restart_wire_is_strict_and_roundtrips() {
        use TaskResourceCustodyEventV1 as Event;
        let (_, mut identity) = fixture();
        identity.generation = "original-generation".into();
        identity.container_generation = Some("original-incarnation".into());
        let event = Event::Restarted {
            ordinal: 0,
            identity,
            previous_started_at: "t1".into(),
            observed_started_at: "t2".into(),
            previous_restart_count: 0,
            observed_restart_count: 1,
            observed_at_ns: 42,
        };
        let bytes = serde_json::to_string(&event).unwrap();
        assert_eq!(serde_json::from_str::<Event>(&bytes).unwrap(), event);
        for changed in [
            bytes.replacen("\"kind\":\"restarted\"", "\"kind\":\"observed\"", 1),
            bytes.replacen("\"observed_at_ns\":42", "\"observed_at_ns\":null", 1),
            bytes.replacen("\"identity\":{", "\"identity\":{\"unknown\":true,", 1),
            bytes.replacen(
                "\"observed_at_ns\":42",
                "\"observed_at_ns\":42,\"unknown\":true",
                1,
            ),
        ] {
            assert_ne!(changed, bytes);
            assert!(serde_json::from_str::<serde_json::Value>(&changed).is_ok());
            assert!(serde_json::from_str::<Event>(&changed).is_err());
        }
    }

    #[test]
    fn typed_event_wire_is_strict_through_nested_identity_and_version() {
        use TaskResourceCustodyEventV1 as Event;
        let (history, identity) = fixture();
        let binding = Event::binding(history.execution().clone(), history.role());
        let bytes = serde_json::to_string(&binding).unwrap();
        assert_eq!(serde_json::from_str::<Event>(&bytes).unwrap(), binding);
        let unknown = bytes.replacen(SCHEMA, "aiperf.eval.task-resource-custody/999", 1);
        assert!(serde_json::from_str::<Event>(&unknown).is_err());
        for (role, label) in [(TaskRole::Agent, "agent"), (TaskRole::Verifier, "verifier")] {
            let binding = Event::binding(history.execution().clone(), role);
            let encoded = serde_json::to_string(&binding).unwrap();
            assert_eq!(serde_json::from_str::<Event>(&encoded).unwrap(), binding);
            let alias = encoded.replacen(
                &format!("\"role\":\"{label}\""),
                &format!("\"role\":{{\"{label}\":null}}"),
                1,
            );
            assert_ne!(alias, encoded);
            assert!(serde_json::from_str::<serde_json::Value>(&alias).is_ok());
            assert!(serde_json::from_str::<Event>(&alias).is_err());
        }
        let event = Event::CreateIntent {
            ordinal: 0,
            has_topology: false,
            identity,
        };
        let bytes = serde_json::to_string(&event).unwrap();
        assert_eq!(serde_json::from_str::<Event>(&bytes).unwrap(), event);
        let (_, mut identity) = fixture();
        identity.generation = "original-generation".into();
        identity.container_generation = Some("original-incarnation".into());
        for event in [
            Event::Observed {
                ordinal: 0,
                identity: identity.clone(),
            },
            Event::CreateRefused {
                ordinal: 0,
                task_id: identity.task_id.clone(),
            },
            Event::CreateNotStarted {
                ordinal: 0,
                task_id: identity.task_id.clone(),
            },
            Event::Activated {
                ordinal: 0,
                identity: identity.clone(),
            },
            Event::DeleteRequested {
                ordinal: 0,
                identity: identity.clone(),
            },
            Event::Released {
                ordinal: 0,
                identity,
            },
        ] {
            let encoded = serde_json::to_vec(&event).unwrap();
            assert_eq!(serde_json::from_slice::<Event>(&encoded).unwrap(), event);
        }
        for changed in [
            bytes.replacen(
                "\"kind\":\"create_intent\"",
                "\"kind\":\"create_intent\",\"kind\":\"observed\"",
                1,
            ),
            bytes.replacen(
                "\"resource\":\"original-resource\"",
                "\"resource\":\"foreign\",\"resource\":\"original-resource\"",
                1,
            ),
            bytes.replacen("\"identity\":{", "\"unknown\":true,\"identity\":{", 1),
            bytes.replacen("\"identity\":{", "\"identity\":{\"unknown\":true,", 1),
            bytes.replacen("\"ordinal\":0,", "", 1),
        ] {
            assert_ne!(changed, bytes);
            assert!(serde_json::from_str::<serde_json::Value>(&changed).is_ok());
            assert!(serde_json::from_str::<Event>(&changed).is_err());
        }
    }
}
