// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Administrator-provisioned paired namespaces, storage, identities and atomic claims.

use std::collections::BTreeSet;

use aiperf_eval::model::wire::image::HelperImageIdentity;
use aiperf_eval::model::wire::image::RegistryImageIdentity;
use serde::{Deserialize, Serialize};

use crate::kube::deployment::contracts::{
    ContractError, ObjectIdentity, contract_digest, is_dns_label, is_workload_namespace,
};

/// Immutable slot descriptor schema, stored in an administrator-owned ConfigMap.
pub const SLOT_SCHEMA: &str = "aiperf.eval.allocation-slot/1";
/// Mutable single-object allocation claim schema.
pub const CLAIM_SCHEMA: &str = "aiperf.eval.allocation-claim/1";

/// Suite-wide dynamic task envelope; controller resources are separate.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TaskCapacity {
    /// Maximum simultaneously reserved task Pods.
    pub pods: u32,
    /// CPU reservation in millicores.
    pub cpu_millis: u64,
    /// Memory reservation in bytes.
    pub memory_bytes: u64,
    /// Storage accounting in bytes; this is not disk-quota enforcement.
    pub storage_bytes: u64,
}

impl TaskCapacity {
    /// Checks finite positive bounds without lowering any task's authored request.
    pub fn validate(&self) -> Result<(), ContractError> {
        if self.pods == 0
            || self.pods > 10_000
            || self.cpu_millis == 0
            || self.memory_bytes == 0
            || self.storage_bytes == 0
            || self.cpu_millis > i64::MAX as u64
            || self.memory_bytes > i64::MAX as u64
            || self.storage_bytes > i64::MAX as u64
        {
            return Err(ContractError::Capacity);
        }
        Ok(())
    }

    /// Whether an explicitly requested run envelope fits the administrator's slot ceiling.
    pub fn contains(&self, requested: &Self) -> bool {
        requested.pods <= self.pods
            && requested.cpu_millis <= self.cpu_millis
            && requested.memory_bytes <= self.memory_bytes
            && requested.storage_bytes <= self.storage_bytes
    }
}

/// A model credential authorized only for the trusted controller Pod.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CredentialBinding {
    /// Environment variable named by the eval endpoint configuration.
    pub environment: String,
    /// Existing Secret in this slot's control namespace.
    pub secret_name: String,
    /// Explicit Secret data key; never the value.
    pub secret_key: String,
    /// Complete canonical HTTP(S) origins authorized to receive this value.
    pub origins: Vec<String>,
}

impl CredentialBinding {
    /// Whether every model destination is covered by the exact admitted origin set.
    /// HTTP is supported when explicitly admitted, independently of registry TLS.
    pub fn authorizes(&self, destinations: &[String]) -> bool {
        self.validate().is_ok()
            && !destinations.is_empty()
            && destinations.iter().all(|destination| {
                let Ok(url) = url::Url::parse(destination) else {
                    return false;
                };
                matches!(url.scheme(), "http" | "https")
                    && url.host_str().is_some()
                    && url.username().is_empty()
                    && url.password().is_none()
                    && self.origins.contains(&url.origin().ascii_serialization())
            })
    }

    /// Checks bounded binding syntax; live Secret reads remain deployment admission.
    pub fn validate(&self) -> Result<(), ContractError> {
        let env = self.environment.as_bytes();
        if env.is_empty()
            || env.len() > 128
            || !(env[0].is_ascii_alphabetic() || env[0] == b'_')
            || !env
                .iter()
                .all(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
            || !is_dns_label(&self.secret_name)
            || self.secret_key.is_empty()
            || self.secret_key.len() > 253
            || !self
                .secret_key
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
        {
            return Err(ContractError::Credentials);
        }
        if self.origins.is_empty() || self.origins.len() > 32 {
            return Err(ContractError::Credentials);
        }
        let mut seen = BTreeSet::new();
        for origin in &self.origins {
            if origin.len() > 2048 || !seen.insert(origin) {
                return Err(ContractError::Credentials);
            }
            let url = url::Url::parse(origin).map_err(|_| ContractError::Credentials)?;
            if !matches!(url.scheme(), "http" | "https")
                || url.host_str().is_none()
                || !url.username().is_empty()
                || url.password().is_some()
                || url.origin().ascii_serialization() != *origin
            {
                return Err(ContractError::Credentials);
            }
        }
        Ok(())
    }
}

/// A task-phase environment value admitted for controller-side template resolution.
///
/// Harbor resolves authored `${VAR}` task environment values from the trusted
/// host; in detached execution the controller is that host, so admitted values
/// are projected as private controller-only files and resolved by the trusted
/// engine. They never become controller process environment (an
/// `LD_PRELOAD`-class name must not alter the trusted writer) and never enter
/// task Pods as control credentials. Unlike [`CredentialBinding`], no model
/// origin authority is attached.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TaskEnvironmentBinding {
    /// OS-valid variable name authored phases reference: nonempty, never
    /// contains NUL or `=`; no further syntax policy, matching Harbor's
    /// host-environment task contract.
    pub environment: String,
    /// Existing Secret in this slot's control namespace.
    pub secret_name: String,
    /// Explicit Secret data key; never the value.
    pub secret_key: String,
}

impl TaskEnvironmentBinding {
    /// Checks bounded reference syntax; live Secret reads remain deployment
    /// admission. No count cap: the bounded slot/bootstrap document bytes are
    /// the only envelope.
    pub fn validate(&self) -> Result<(), ContractError> {
        if self.environment.is_empty()
            || self
                .environment
                .bytes()
                .any(|byte| byte == 0 || byte == b'=')
            || !is_dns_label(&self.secret_name)
            || self.secret_key.is_empty()
            || self.secret_key.len() > 253
            || !self
                .secret_key
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
        {
            return Err(ContractError::Credentials);
        }
        Ok(())
    }
}

/// Existing public-results service, never a mount of the protected run root.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ResultsService {
    /// Administrator-selected HTTP(S) origin reachable by the controller.
    pub url: String,
    /// Projected token audience restricted to that results service.
    pub audience: String,
}

/// Explicit preprovisioned allocation. It never grants namespace/PVC creation authority.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AllocationSlot {
    /// Must equal [`SLOT_SCHEMA`].
    pub schema: String,
    /// Administrator-selected stable slot name.
    pub name: String,
    /// Dedicated trusted namespace and UID.
    pub control_namespace: ObjectIdentity,
    /// Exclusive task namespace and UID, different from the trusted namespace.
    pub workload_namespace: ObjectIdentity,
    /// Existing durable PVC in the control namespace, including immutable UID.
    pub pvc: ObjectIdentity,
    /// Prebound controller ServiceAccount; no role binding is minted during a run.
    pub controller_service_account: String,
    /// Prebound namespaced Lease name.
    pub lease_name: String,
    /// Prebound bounded progress ConfigMap name.
    pub progress_name: String,
    /// Digest-pinned executable image for the native controller.
    pub controller_image: RegistryImageIdentity,
    /// Pinned command-authority init image/binary shared with task execution.
    pub helper: HelperImageIdentity,
    /// Explicit immutable DinD capability for the privileged Harbor Compose profile.
    /// Absence admits only the ordinary workload profile, never an inferred image.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dind_image: Option<RegistryImageIdentity>,
    /// Maximum admitted dynamic task reservation envelope.
    pub task_capacity: TaskCapacity,
    /// Admitted kubelet pull-secret references in the workload namespace only.
    /// These are never projected or mounted into task containers.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub task_image_pull_secrets: Vec<String>,
    /// Explicitly admitted trusted model bindings; task Pods never receive these.
    pub credentials: Vec<CredentialBinding>,
    /// Explicitly admitted task-phase environment bindings; projected as
    /// controller-only files, resolved by the trusted engine, never ambient.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub task_environment: Vec<TaskEnvironmentBinding>,
    /// Controller-only immutable-input registry authority; no ambient discovery.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub registry_access: Vec<crate::kube::deployment::contracts::registry::RegistryAccess>,
    /// Public result upload destination and token audience.
    pub results: ResultsService,
}

impl AllocationSlot {
    /// Validates immutable local shape; live admission must verify UIDs, RBAC and storage exclusion.
    pub fn validate(&self) -> Result<(), ContractError> {
        if self.schema != SLOT_SCHEMA || !is_dns_label(&self.name) {
            return Err(ContractError::Identity);
        }
        for identity in [&self.control_namespace, &self.workload_namespace, &self.pvc] {
            identity.validate()?;
        }
        if !is_workload_namespace(&self.control_namespace.name)
            || !is_workload_namespace(&self.workload_namespace.name)
            || self.control_namespace.name == self.workload_namespace.name
            || self.control_namespace.uid == self.workload_namespace.uid
        {
            return Err(ContractError::Identity);
        }
        for name in [
            &self.controller_service_account,
            &self.lease_name,
            &self.progress_name,
        ] {
            if !is_dns_label(name) {
                return Err(ContractError::Identity);
            }
        }
        self.controller_image
            .validate()
            .map_err(|_| ContractError::Input)?;
        self.helper.validate().map_err(|_| ContractError::Input)?;
        if let Some(image) = &self.dind_image {
            image.validate().map_err(|_| ContractError::Input)?;
            if image.platform != self.helper.image.platform {
                return Err(ContractError::Input);
            }
        }
        self.task_capacity.validate()?;
        if !aiperf_eval::model::wire::image::image_pull_secrets_are_valid(
            &self.task_image_pull_secrets,
        ) {
            return Err(ContractError::Credentials);
        }
        if self.credentials.len() > 64 {
            return Err(ContractError::Credentials);
        }
        let mut names = BTreeSet::new();
        for binding in &self.credentials {
            binding.validate()?;
            if !names.insert(&binding.environment) {
                return Err(ContractError::Credentials);
            }
        }
        let mut task_names = BTreeSet::new();
        for binding in &self.task_environment {
            binding.validate()?;
            if !task_names.insert(&binding.environment) {
                return Err(ContractError::Credentials);
            }
        }
        if self.registry_access.len() > 32 {
            return Err(ContractError::Credentials);
        }
        let mut registries = BTreeSet::new();
        for access in &self.registry_access {
            access.validate()?;
            if !registries.insert(&access.registry_origin) {
                return Err(ContractError::Credentials);
            }
        }
        if self.results.url.len() > 2048
            || !(self.results.url.starts_with("https://")
                || self.results.url.starts_with("http://"))
            || self.results.url.contains(['@', '?', '#', '\n', '\r'])
            || self.results.audience.is_empty()
            || self.results.audience.len() > 253
            || self.results.audience.chars().any(char::is_control)
        {
            return Err(ContractError::Input);
        }
        Ok(())
    }

    /// Stable binding consumed by CR admission and the atomic slot claim.
    pub fn digest(&self) -> Result<String, ContractError> {
        self.validate()?;
        contract_digest(self)
    }
}

/// One owner record, replaced atomically using the claim ConfigMap's resourceVersion.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AllocationClaim {
    /// Must equal [`CLAIM_SCHEMA`].
    pub schema: String,
    /// Exact immutable slot digest.
    pub slot_sha256: String,
    /// Owning AIPerfEval UID; absence means unallocated.
    pub owner_uid: Option<String>,
    /// Operator-owned native writer epoch.
    pub writer_epoch: u64,
}

impl AllocationClaim {
    /// Validates a single CAS record; a live Lease or timeout never makes an owner absent.
    pub fn validate(&self) -> Result<(), ContractError> {
        if self.schema != CLAIM_SCHEMA
            || !aiperf_eval::model::report::generation::is_sha256(&self.slot_sha256)
            || self
                .owner_uid
                .as_deref()
                .is_some_and(|uid| !crate::kube::deployment::contracts::is_uid(uid))
            || self.owner_uid.is_some() && self.writer_epoch == 0
        {
            return Err(ContractError::Identity);
        }
        Ok(())
    }
}
