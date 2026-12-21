// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AIPerfEval controller-only deployment and immutable semantic identity.

use aiperf_core::kubernetes_contracts::{API_VERSION, ObjectMeta};
use aiperf_eval::model::report::generation::is_sha256;
use aiperf_eval::model::wire::image::HelperImageIdentity;
use aiperf_eval::model::wire::image::RegistryImageIdentity;
use aiperf_eval::model::wire::input::EvalInput;
use serde::{Deserialize, Serialize};

use crate::kube::deployment::contracts::allocation::{
    AllocationSlot, CredentialBinding, TaskCapacity, TaskEnvironmentBinding,
};
use crate::kube::deployment::contracts::{
    ContractError, ObjectIdentity, contract_digest, is_dns_label, is_workload_namespace,
};

/// Kubernetes resource kind.
pub const EVAL_KIND: &str = "AIPerfEval";
/// Distinct native eval bootstrap envelope version; not benchmark RunRequestV2.
pub const BOOTSTRAP_SCHEMA: &str = "aiperf.eval.controller-bootstrap/1";

/// Exact administrator-owned slot descriptor ConfigMap, not a selector or ambient default.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SlotReference {
    /// Control namespace containing the descriptor and claim.
    pub namespace: String,
    /// Descriptor ConfigMap identity.
    pub object: ObjectIdentity,
    /// Digest of the immutable slot descriptor bytes' strict semantic encoding.
    pub sha256: String,
}

/// Immutable runtime profile independent of the laptop's kubeconfig context.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct EvalRuntime {
    /// Exact preprovisioned paired-namespace/PVC/RBAC allocation.
    pub slot: SlotReference,
    /// Prepared registry-image manifest included in the input bundle.
    pub prepared_images_sha256: String,
    /// Explicit helper identity, required to match the admitted slot.
    pub helper: HelperImageIdentity,
    /// Explicit immutable DinD identity selected from the slot's admitted capability.
    /// Raw platform manifest/config verification remains runtime preparation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dind_image: Option<RegistryImageIdentity>,
}

/// The only currently implemented detached execution placement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalTopology {
    /// One trusted controller runs the existing local trial workers inside the cluster.
    ControllerOnly,
}

/// Explicit trusted controller resource request and limit, not task requirements.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ControllerResources {
    /// CPU millicores, used as both request and limit.
    pub cpu_millis: u64,
    /// Memory bytes, used as both request and limit.
    pub memory_bytes: u64,
}

/// Immutable controller-only execution policy and dynamic task envelope.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct EvalExecution {
    /// Explicit topology; remote groups are a later increment.
    pub topology: EvalTopology,
    /// Controller Pod resources.
    pub controller_resources: ControllerResources,
    /// Suite-wide task reservation envelope; authored task requests are never clamped.
    pub task_capacity: TaskCapacity,
    /// Digest of the locked eval policy/configuration in the input manifest.
    pub policy_sha256: String,
}

/// Existing storage binding fixed by the chosen administrator slot.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct EvalStorage {
    /// Existing PVC name and immutable UID in the slot's control namespace.
    pub pvc: ObjectIdentity,
}

/// Semantic deployment fields plus the two monotonic lifecycle requests.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AIPerfEvalSpec {
    /// Digest-pinned complete eval input.
    pub input: EvalInput,
    /// Explicit runtime allocation and task/helper image identity.
    pub runtime: EvalRuntime,
    /// Fixed durable storage identity.
    pub storage: EvalStorage,
    /// Controller-only placement and immutable policy.
    pub execution: EvalExecution,
    /// Model credential references, authorized by the slot and mounted only in the controller.
    #[serde(default)]
    pub credentials: Vec<CredentialBinding>,
    /// Selected slot-admitted registry authentication/trust, mounted only in the controller.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub registry_access: Option<crate::kube::deployment::contracts::registry::RegistryAccess>,
    /// Selected task-phase environment bindings, exactly matching admitted slot
    /// entries; projected as controller-only files, never process environment.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub task_environment: Vec<TaskEnvironmentBinding>,
    /// Sticky cancellation request; it is not a terminal outcome.
    #[serde(default)]
    pub cancel: bool,
    /// Reserved at zero in the current CRD; nonzero recovery is unsupported.
    #[serde(default)]
    pub resume_epoch: u64,
}

impl AIPerfEvalSpec {
    /// Validates local strict shape before contacting an endpoint or creating resources.
    pub fn validate(&self) -> Result<(), ContractError> {
        self.input.validate().map_err(|_| ContractError::Input)?;
        self.runtime.slot.object.validate()?;
        self.storage.pvc.validate()?;
        if !is_workload_namespace(&self.runtime.slot.namespace)
            || !is_sha256(&self.runtime.slot.sha256)
            || !is_sha256(&self.runtime.prepared_images_sha256)
            || !is_sha256(&self.execution.policy_sha256)
        {
            return Err(ContractError::Input);
        }
        self.runtime
            .helper
            .validate()
            .map_err(|_| ContractError::Input)?;
        if let Some(image) = &self.runtime.dind_image {
            image.validate().map_err(|_| ContractError::Input)?;
            if image.platform != self.runtime.helper.image.platform {
                return Err(ContractError::Input);
            }
        }
        self.execution.task_capacity.validate()?;
        let resources = &self.execution.controller_resources;
        if resources.cpu_millis == 0
            || resources.memory_bytes == 0
            || resources.cpu_millis > i64::MAX as u64
            || resources.memory_bytes > i64::MAX as u64
        {
            return Err(ContractError::Capacity);
        }
        if self.credentials.len() > 64 {
            return Err(ContractError::Credentials);
        }
        let mut environments = std::collections::BTreeSet::new();
        for credential in &self.credentials {
            credential.validate()?;
            if !environments.insert(&credential.environment) {
                return Err(ContractError::Credentials);
            }
        }
        let mut task_names = std::collections::BTreeSet::new();
        for binding in &self.task_environment {
            binding.validate()?;
            if !task_names.insert(&binding.environment) {
                return Err(ContractError::Credentials);
            }
        }
        if let Some(access) = &self.registry_access {
            let (registry, _) = self
                .input
                .repository
                .split_once('/')
                .ok_or(ContractError::Input)?;
            if !access.authorizes(&format!("https://{registry}")) {
                return Err(ContractError::Credentials);
            }
        }
        Ok(())
    }

    /// Admission binds the complete semantic spec to the immutable allocation descriptor.
    pub fn validate_slot(&self, slot: &AllocationSlot) -> Result<(), ContractError> {
        self.validate()?;
        slot.validate()?;
        if self.runtime.slot.namespace != slot.control_namespace.name
            || self.runtime.slot.sha256 != slot.digest()?
            || self.storage.pvc != slot.pvc
            || self.runtime.helper != slot.helper
            || self
                .runtime
                .dind_image
                .as_ref()
                .is_some_and(|image| slot.dind_image.as_ref() != Some(image))
        {
            return Err(ContractError::Identity);
        }
        if !slot.task_capacity.contains(&self.execution.task_capacity) {
            return Err(ContractError::Capacity);
        }
        if self
            .registry_access
            .as_ref()
            .is_some_and(|access| !slot.registry_access.contains(access))
        {
            return Err(ContractError::Credentials);
        }
        if self
            .credentials
            .iter()
            .any(|value| !slot.credentials.contains(value))
        {
            return Err(ContractError::Credentials);
        }
        if self
            .task_environment
            .iter()
            .any(|value| !slot.task_environment.contains(value))
        {
            return Err(ContractError::Credentials);
        }
        Ok(())
    }

    /// Stable semantic identity excludes cancel/resume requests, but no execution inputs.
    pub fn semantic_digest(&self) -> Result<String, ContractError> {
        self.validate()?;
        let mut semantic = self.clone();
        semantic.cancel = false;
        semantic.resume_epoch = 0;
        contract_digest(&semantic)
    }

    /// Checks immutable semantics and sticky cancellation in the supported
    /// zero-resume domain. Recovery requires a separately implemented contract.
    pub fn validate_update(&self, old: &Self) -> Result<(), ContractError> {
        if self.semantic_digest()? != old.semantic_digest()?
            || old.cancel && !self.cancel
            || self.resume_epoch != 0
            || old.resume_epoch != 0
        {
            return Err(ContractError::Mutation);
        }
        Ok(())
    }
}

/// Namespaced eval deployment; no benchmark run-request or inline corpus.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AIPerfEval {
    /// Must equal aiperf.nvidia.com/v1alpha1.
    pub api_version: String,
    /// Must equal AIPerfEval.
    pub kind: String,
    /// Kubernetes-managed envelope metadata.
    pub metadata: ObjectMeta,
    /// Immutable execution request plus monotonic lifecycle requests.
    pub spec: AIPerfEvalSpec,
    /// Operator-owned status, retained on observation; never submission authority.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<serde_json::Value>,
}

impl AIPerfEval {
    /// Bounded strict JSON admission without reflecting offending values in diagnostics.
    pub fn decode(bytes: &[u8]) -> Result<Self, ContractError> {
        if bytes.len() > 1 << 20 {
            return Err(ContractError::Input);
        }
        let resource: Self = serde_json::from_slice(bytes).map_err(|_| ContractError::Input)?;
        resource.validate()?;
        Ok(resource)
    }

    /// Checks explicit kind/version/namespace and strict semantic shape.
    pub fn validate(&self) -> Result<(), ContractError> {
        if self.api_version != API_VERSION
            || self.kind != EVAL_KIND
            || !is_dns_label(&self.metadata.name)
            || !self
                .metadata
                .namespace
                .as_deref()
                .is_some_and(is_workload_namespace)
        {
            return Err(ContractError::Identity);
        }
        self.spec.validate()
    }
}

/// The implemented detached role vocabulary is closed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalRole {
    /// Trusted existing eval-engine composition.
    Controller,
}

/// Native role bootstrap, resolved and identity-bound by the operator before Pod creation.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct EvalBootstrap {
    /// Must equal [`BOOTSTRAP_SCHEMA`].
    pub schema: String,
    /// Permitted native role.
    pub role: EvalRole,
    /// Submission namespace holding the AIPerfEval CR.
    pub submission_namespace: String,
    /// Exact AIPerfEval object identity.
    pub eval: ObjectIdentity,
    /// Immutable semantic spec digest accepted by the operator.
    pub spec_sha256: String,
    /// Operator-owned initial writer epoch.
    pub writer_epoch: u64,
    /// Accepted explicit resume request counter.
    pub resume_epoch: u64,
    /// Complete strict request, cross-checked with live CR before effects.
    pub spec: AIPerfEvalSpec,
    /// Administrator-provisioned immutable allocation descriptor.
    pub slot: AllocationSlot,
}

impl EvalBootstrap {
    /// Checks complete bootstrap bindings before in-cluster authentication or input effects.
    /// Live admission additionally verifies CR/slot/PVC/namespace UIDs and the writer Lease.
    pub fn validate(&self) -> Result<(), ContractError> {
        self.eval.validate()?;
        self.spec.validate_slot(&self.slot)?;
        if self.schema != BOOTSTRAP_SCHEMA
            || !is_workload_namespace(&self.submission_namespace)
            || self.writer_epoch == 0
            || self.resume_epoch != self.spec.resume_epoch
            || self.spec_sha256 != self.spec.semantic_digest()?
        {
            return Err(ContractError::Identity);
        }
        Ok(())
    }
}
