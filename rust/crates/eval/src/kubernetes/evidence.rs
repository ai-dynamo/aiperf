// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Qualified provider custody snapshots; scheduler quarantine is never release proof.

use crate::model::wire::task::runtime::TaskCustodyPrefix;
use crate::model::wire::task::runtime::{TaskRuntimeError, TrialExecutionContext};
use serde::{Deserialize, Serialize};

use crate::kubernetes::quota::QuotaProof;

/// Complete protected Kubernetes custody snapshot schema.
pub const SNAPSHOT_SCHEMA: &str = "aiperf.eval.kubernetes-custody-snapshot/1";

/// Exact kernel-container termination retained before finalizer removal.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerminalContainer {
    /// Pod container name.
    pub name: String,
    /// Exact runtime container generation.
    pub container_id: String,
    /// Observed termination code, not an invented command outcome.
    pub exit_code: i32,
    /// Observed termination signal when supplied by Kubernetes.
    pub signal: Option<i32>,
    /// Kubernetes termination timestamp.
    pub finished_at: String,
}

/// Qualified terminal observation, separate from delete request or object absence.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum ReleaseProof {
    /// Every retained application/init container is terminated.
    Terminated {
        /// Exact terminal container generations and statuses.
        containers: Vec<TerminalContainer>,
    },
    /// Retained UID was observed deleting without ever receiving a node.
    NeverScheduled,
}

impl ReleaseProof {
    /// Validate shape; the owning custody reducer establishes observation provenance.
    pub fn is_valid(&self) -> bool {
        match self {
            Self::NeverScheduled => true,
            Self::Terminated { containers } => {
                let mut names = std::collections::BTreeSet::new();
                !containers.is_empty()
                    && containers.iter().all(|container| {
                        !container.name.is_empty()
                            && container.name.len() <= 63
                            && names.insert(&container.name)
                            && !container.container_id.is_empty()
                            && container.container_id.len() <= 1024
                            && serde_json::from_value::<
                                k8s_openapi::apimachinery::pkg::apis::meta::v1::Time,
                            >(serde_json::Value::String(
                                container.finished_at.clone(),
                            ))
                            .is_ok_and(|time| time.0.timestamp() > 0)
                    })
            }
        }
    }
}

/// Definite non-creation established by the provider's durable reducer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum NoCreateProof {
    /// Structured API refusal followed by confirmed absence.
    ApiRefusal {
        /// Exact HTTP refusal status, never response text.
        status: u16,
    },
    /// Independent ResourceQuota arithmetic proves capacity refusal.
    Capacity {
        /// Exact admitted quota identity and observed demand calculation.
        proof: QuotaProof,
    },
}

impl NoCreateProof {
    /// Validate the closed no-create proof vocabulary.
    pub fn is_valid(&self) -> bool {
        match self {
            Self::ApiRefusal { status } => matches!(
                status,
                400 | 401 | 403 | 404 | 405 | 406 | 413 | 415 | 422 | 429
            ),
            Self::Capacity { proof } => proof.is_valid(),
        }
    }
}

/// One complete registered intent and its current exact resource custody.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ResourceCustody {
    /// Original durable intent key.
    pub intent_name: String,
    /// Exact suite execution, not inferred from a Pod label.
    pub execution: TrialExecutionContext,
    /// Provider-local epoch that authored the intent; not deployment writer epoch.
    pub intent_writer_epoch: u64,
    /// Digest of the complete original typed create intent.
    pub intent_sha256: String,
    /// API-observed resource name, including resolved create ambiguity.
    pub resource_name: String,
    /// Retained exact Pod UID; None is not proof of absence.
    pub uid: Option<String>,
    /// Retained node identity when scheduling was observed.
    pub node: Option<String>,
    /// Retained main-container generation.
    pub container_id: Option<String>,
    /// Exact terminal observation when a resource was created.
    pub termination: Option<ReleaseProof>,
    /// Qualified non-creation alternative when no resource UID was observed.
    pub no_create: Option<NoCreateProof>,
    /// Durable intent to remove the provider custody finalizer.
    pub finalizer_removal_requested: bool,
    /// Finalizer removal acknowledged before final release.
    pub finalizer_removed: bool,
    /// Provider reducer's release state; qualification still requires its proof.
    pub released: bool,
}

impl ResourceCustody {
    /// Complete release requires retained proof, never a boolean or UID absence alone.
    pub fn is_qualified_released(&self) -> bool {
        if !self.released {
            return false;
        }
        match &self.uid {
            Some(uid) => {
                !uid.is_empty()
                    && self.no_create.is_none()
                    && self.finalizer_removal_requested
                    && self.finalizer_removed
                    && self.termination.as_ref().is_some_and(|proof| {
                        proof.is_valid()
                            && (!matches!(proof, ReleaseProof::NeverScheduled)
                                || self.node.is_none() && self.container_id.is_none())
                    })
            }
            None => {
                self.termination.is_none()
                    && !self.finalizer_removal_requested
                    && !self.finalizer_removed
                    && self.node.is_none()
                    && self.container_id.is_none()
                    && self.no_create.as_ref().is_some_and(NoCreateProof::is_valid)
            }
        }
    }
}

/// Complete replayed provider state and its same-lock committed journal prefix.
/// This does not establish the detached writer's death or storage fencing.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct KubernetesCustodySnapshot {
    /// Must equal [`SNAPSHOT_SCHEMA`].
    pub schema: String,
    /// Validated first Binding event's stable run identity.
    pub run_id: String,
    /// Bound explicit API endpoint identity.
    pub endpoint_fingerprint: String,
    /// Bound task namespace name.
    pub namespace: String,
    /// Bound immutable namespace UID.
    pub namespace_uid: String,
    /// Provider-local current epoch, distinct from detached deployment epoch.
    pub provider_writer_epoch: u64,
    /// Exact validated committed prefix, held under the custody journal lock.
    pub journal: TaskCustodyPrefix,
    /// Every registered intent in stable intent-name order, not only quarantine.
    pub resources: Vec<ResourceCustody>,
}

impl KubernetesCustodySnapshot {
    /// Validate the complete typed projection; live provenance remains provider-owned.
    pub fn validate(&self) -> Result<(), TaskRuntimeError> {
        let digest = crate::model::wire::image::is_sha256_hex;
        if self.schema != SNAPSHOT_SCHEMA
            || self.run_id.len() != 32
            || !self.run_id.bytes().all(|byte| byte.is_ascii_hexdigit())
            || !digest(&self.endpoint_fingerprint)
            || self.namespace.is_empty()
            || self.namespace.len() > 63
            || self.namespace_uid.is_empty()
            || self.namespace_uid.len() > 256
            || self.journal.records == 0
            || self.journal.bytes == 0
            || !digest(&self.journal.sha256)
            || self.resources.len() > 20_000
        {
            return Err(TaskRuntimeError::Uncertain);
        }
        let mut prior: Option<&str> = None;
        for entry in &self.resources {
            if prior.is_some_and(|name| name >= entry.intent_name.as_str())
                || !entry.execution.is_valid()
                || entry.intent_writer_epoch == 0
                || entry.intent_writer_epoch > self.provider_writer_epoch
                || !digest(&entry.intent_sha256)
                || entry.intent_name.is_empty()
                || entry.resource_name.is_empty()
                || entry.uid.as_deref().is_some_and(str::is_empty)
                || entry
                    .termination
                    .as_ref()
                    .is_some_and(|proof| !proof.is_valid())
                || entry
                    .no_create
                    .as_ref()
                    .is_some_and(|proof| !proof.is_valid())
                || entry.no_create.is_some() && entry.uid.is_some()
                || entry.termination.is_some() && entry.uid.is_none()
            {
                return Err(TaskRuntimeError::Uncertain);
            }
            prior = Some(&entry.intent_name);
        }
        Ok(())
    }

    /// Unqualified, uncertain and pending intents all retain custody.
    pub fn unresolved_resources(&self) -> Result<usize, TaskRuntimeError> {
        self.validate()?;
        Ok(self
            .resources
            .iter()
            .filter(|entry| !entry.is_qualified_released())
            .count())
    }

    /// No unresolved create intent or created resource may be hidden by release.
    pub fn is_fully_released(&self) -> Result<bool, TaskRuntimeError> {
        Ok(self.unresolved_resources()? == 0)
    }
}
