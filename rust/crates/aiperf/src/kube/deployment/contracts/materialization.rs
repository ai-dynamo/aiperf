// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded operator-to-native role materialization protocol, without credential values.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::kube::deployment::contracts::allocation::AllocationSlot;
use crate::kube::deployment::contracts::deployment::{AIPerfEval, EvalBootstrap, EvalRole};
use crate::kube::deployment::contracts::{ContractError, ObjectIdentity};

/// Strict private role-materialization response schema.
pub const MATERIALIZATION_SCHEMA: &str = "aiperf.eval.role-materialization/1";

/// Operator-supplied live resource and administrator descriptor snapshots.
/// The operator must authorize the registry tuple and verify descriptor UID
/// before invoking this pure role; the role never infers cluster authority.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MaterializeEvalRequest {
    /// Complete live CR, retaining exact UID metadata.
    pub resource: AIPerfEval,
    /// Descriptor from the UID-verified immutable administrator ConfigMap.
    pub slot: AllocationSlot,
    /// Epoch allocated by the operator's one-object claim CAS.
    pub writer_epoch: u64,
    /// Controller execution or cleanup-only recovery.
    pub role: EvalRole,
}

impl MaterializeEvalRequest {
    /// Produces a complete strict bootstrap without touching external systems.
    pub fn bootstrap(&self) -> Result<EvalBootstrap, ContractError> {
        self.resource.validate()?;
        let uid = self
            .resource
            .metadata
            .extra
            .get("uid")
            .and_then(Value::as_str)
            .ok_or(ContractError::Identity)?;
        let bootstrap = EvalBootstrap {
            schema: crate::kube::deployment::contracts::deployment::BOOTSTRAP_SCHEMA.into(),
            role: self.role,
            submission_namespace: self
                .resource
                .metadata
                .namespace
                .clone()
                .ok_or(ContractError::Identity)?,
            eval: ObjectIdentity {
                name: self.resource.metadata.name.clone(),
                uid: uid.into(),
            },
            spec_sha256: self.resource.spec.semantic_digest()?,
            writer_epoch: self.writer_epoch,
            resume_epoch: self.resource.spec.resume_epoch,
            spec: self.resource.spec.clone(),
            slot: self.slot.clone(),
        };
        bootstrap.validate()?;
        Ok(bootstrap)
    }
}

/// Pure native manifests. No object here proves API creation, fencing or release.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MaterializedEvalRole {
    /// Must equal [`MATERIALIZATION_SCHEMA`].
    pub schema: String,
    /// Complete binding used by the native supervisor and engine.
    pub bootstrap: EvalBootstrap,
    /// Immutable trusted bootstrap ConfigMap in the control namespace.
    pub bootstrap_config_map: Value,
    /// Bare restart-never trusted role Pod with retained-custody finalizer.
    pub role_pod: Value,
    /// Initial empty-holder Lease; never replace an existing Lease with this value.
    pub lease: Value,
    /// Stable task-custody anchor in the exclusive workload namespace.
    pub workload_anchor: Value,
    /// Digest of the exact immutable bootstrap bytes mounted into the role.
    pub bootstrap_sha256: String,
    /// Digest of the role Pod create intent, persisted before the API effect.
    pub role_intent_sha256: String,
}

/// Stdio envelope binds a response to the exact bounded request bytes, without
/// asking Python to reproduce native semantic normalization or struct ordering.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct EvalMaterializationResponse {
    /// SHA-256 of the exact stdin request bytes, computed by the native adapter.
    pub source_sha256: String,
    /// Opaque native deployment semantics plus API manifests.
    pub materialized: MaterializedEvalRole,
}
