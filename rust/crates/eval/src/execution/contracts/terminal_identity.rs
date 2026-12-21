// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Strict descriptive terminal identities, separate from live execution authority.

pub mod association;
pub mod namespace;
pub mod policy;
#[cfg(any(test, feature = "test-util"))]
#[expect(
    clippy::unwrap_used,
    reason = "panic-lint ratchet: test-util module under cfg(any(test, ...)), which clippy does not treat as test code"
)]
pub mod test_support;

use crate::execution::contracts::resolved_trial::append_field;
use crate::model::wire::budget::{BudgetPolicy, BudgetSource, ResolvedBudgets};
use crate::model::wire::task::runtime::{
    TaskBackendClass, TaskMechanismBackend, TaskMechanismFacts, TaskStartupProfile,
};
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use serde::{Deserialize, Serialize};

/// Invalid versioned descriptive terminal identity; no private input is included.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("invalid terminal runtime identity")]
pub struct TerminalRuntimeError;

/// Selected mechanism and timing identity; never a capability or provider qualification receipt.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "TerminalRuntimeWire")]
pub struct TerminalRuntimeV1 {
    version: u32,
    mechanism: TaskMechanismFacts,
    budgets: ResolvedBudgets,
    implementation_package_version: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TerminalRuntimeWire {
    version: u32,
    mechanism: TaskMechanismFacts,
    budgets: ResolvedBudgets,
    implementation_package_version: String,
}

impl TryFrom<TerminalRuntimeWire> for TerminalRuntimeV1 {
    type Error = TerminalRuntimeError;
    fn try_from(wire: TerminalRuntimeWire) -> Result<Self, Self::Error> {
        let value = Self {
            version: wire.version,
            mechanism: wire.mechanism,
            budgets: wire.budgets,
            implementation_package_version: wire.implementation_package_version,
        };
        if !value.is_valid() {
            return Err(TerminalRuntimeError);
        }
        Ok(value)
    }
}

impl TerminalRuntimeV1 {
    /// Records selected facts, not observed resource identity or permission to execute.
    pub fn new(
        mechanism: TaskMechanismFacts,
        budgets: ResolvedBudgets,
        implementation_package_version: String,
    ) -> Result<Self, TerminalRuntimeError> {
        TerminalRuntimeWire {
            version: 1,
            mechanism,
            budgets,
            implementation_package_version,
        }
        .try_into()
    }

    /// Original selected mechanism facts, including an unsupported interactive predicate.
    pub fn mechanism(&self) -> &TaskMechanismFacts {
        &self.mechanism
    }
    /// Resolved charging and independent provisioning policy.
    pub fn budgets(&self) -> &ResolvedBudgets {
        &self.budgets
    }
    /// Package disclosure only; not a verified executable or Git revision.
    pub fn implementation_package_version(&self) -> &str {
        &self.implementation_package_version
    }

    fn is_valid(&self) -> bool {
        if self.version != 1
            || self.implementation_package_version.trim().is_empty()
            || !self.budgets.is_valid()
        {
            return false;
        }
        if self.mechanism.helper_protocol_version != crate::model::wire::task::protocol::VERSION {
            return false;
        }
        match self.mechanism.backend {
            TaskMechanismBackend::Scripted => self.mechanism.startup.is_none(),
            TaskMechanismBackend::Container(backend) => {
                let Some(startup) = self.mechanism.startup else {
                    return false;
                };
                let expected = match backend {
                    TaskBackendClass::Docker => TaskStartupProfile::DockerImageDefault,
                    TaskBackendClass::Kubernetes => TaskStartupProfile::KubernetesRootEntrypoint,
                };
                startup.is_valid() && startup.profile == expected
            }
        }
    }

    /// Hashes fixed ordered, length-framed fields, independent of JSON presentation.
    pub fn identity_digest(&self) -> ArtifactDigest {
        ArtifactDigest::from_bytes(&self.canonical_bytes())
    }

    fn canonical_bytes(&self) -> Vec<u8> {
        let mut material = Vec::new();
        append_field(&mut material, "domain", b"aiperf-eval-terminal-runtime-v1");
        append_field(&mut material, "version", &self.version.to_le_bytes());
        match self.mechanism.backend {
            TaskMechanismBackend::Scripted => {
                append_field(&mut material, "mechanism-backend-kind", b"scripted")
            }
            TaskMechanismBackend::Container(backend) => {
                append_field(&mut material, "mechanism-backend-kind", b"container");
                append_field(
                    &mut material,
                    "container-backend",
                    match backend {
                        TaskBackendClass::Docker => b"docker",
                        TaskBackendClass::Kubernetes => b"kubernetes",
                    },
                );
            }
        }
        append_field(
            &mut material,
            "startup-present",
            &[u8::from(self.mechanism.startup.is_some())],
        );
        if let Some(startup) = self.mechanism.startup {
            append_field(
                &mut material,
                "startup-profile",
                match startup.profile {
                    TaskStartupProfile::DockerImageDefault => b"docker_image_default",
                    TaskStartupProfile::KubernetesRootEntrypoint => b"kubernetes_root_entrypoint",
                },
            );
            append_field(
                &mut material,
                "startup-identity-present",
                &[u8::from(startup.identity.is_some())],
            );
            if let Some(identity) = startup.identity {
                append_field(&mut material, "startup-uid", &identity.uid.to_le_bytes());
                append_field(&mut material, "startup-gid", &identity.gid.to_le_bytes());
            }
        }
        append_field(
            &mut material,
            "helper-protocol-version",
            &self.mechanism.helper_protocol_version.to_le_bytes(),
        );
        append_field(
            &mut material,
            "supports-agent-protocol",
            &[u8::from(self.mechanism.supports_agent_protocol)],
        );
        append_field(
            &mut material,
            "budget-policy",
            match self.budgets.policy {
                BudgetPolicy::CurrentV1 => b"current_v1",
                BudgetPolicy::ReadyV2 => b"ready_v2",
            },
        );
        for (presence, name, value) in [
            (
                "admission-wait-present",
                "admission-wait-seconds",
                self.budgets.admission_wait_seconds,
            ),
            (
                "agent-provision-present",
                "agent-provision-seconds",
                self.budgets.agent_provision_seconds,
            ),
            (
                "verifier-provision-present",
                "verifier-provision-seconds",
                self.budgets.verifier_provision_seconds,
            ),
        ] {
            append_field(&mut material, presence, &[u8::from(value.is_some())]);
            if let Some(seconds) = value {
                append_field(&mut material, name, &seconds.to_bits().to_le_bytes());
            }
        }
        for (name, source) in [
            "admission-wait-source",
            "agent-provision-source",
            "verifier-provision-source",
        ]
        .into_iter()
        .zip(self.budgets.sources)
        {
            append_field(
                &mut material,
                name,
                match source {
                    BudgetSource::CurrentPolicy => b"current_policy",
                    BudgetSource::Operator => b"operator",
                    BudgetSource::TaskEnvironment => b"task_environment",
                    BudgetSource::HarborDefault => b"harbor_default",
                    BudgetSource::ComposeStages => b"compose_stages",
                },
            );
        }
        append_field(
            &mut material,
            "implementation-package-version",
            self.implementation_package_version.as_bytes(),
        );
        material
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::wire::task::runtime::TaskStartupDisclosure;

    fn runtime() -> TerminalRuntimeV1 {
        let current = ResolvedBudgets {
            policy: BudgetPolicy::CurrentV1,
            admission_wait_seconds: None,
            agent_provision_seconds: None,
            verifier_provision_seconds: None,
            sources: [BudgetSource::CurrentPolicy; 3],
        };
        TerminalRuntimeV1::new(
            TaskMechanismFacts {
                backend: TaskMechanismBackend::Scripted,
                helper_protocol_version: crate::model::wire::task::protocol::VERSION,
                supports_agent_protocol: false,
                startup: None,
            },
            current,
            "fixture-version".into(),
        )
        .unwrap()
    }

    #[test]
    fn terminal_runtime_is_strict_descriptive_and_roundtrips_original_bytes() {
        let original = runtime();
        let bytes = serde_json::to_vec(&original).unwrap();
        assert_eq!(
            serde_json::from_slice::<TerminalRuntimeV1>(&bytes).unwrap(),
            original
        );
        assert!(!original.mechanism().supports_agent_protocol);
        let value = serde_json::to_value(&original).unwrap();
        for (field, replacement) in [
            ("version", serde_json::json!(2)),
            ("implementation_package_version", serde_json::json!("  ")),
            ("unknown", serde_json::json!(true)),
        ] {
            let mut invalid = value.clone();
            invalid[field] = replacement;
            assert!(serde_json::from_value::<TerminalRuntimeV1>(invalid).is_err());
        }
        let duplicate = String::from_utf8(bytes)
            .unwrap()
            .replacen("{", "{\"version\":1,", 1);
        assert!(serde_json::from_str::<TerminalRuntimeV1>(&duplicate).is_err());
        let mut wire: TerminalRuntimeWire = serde_json::from_value(value).unwrap();
        wire.mechanism.helper_protocol_version += 1;
        assert!(TerminalRuntimeV1::try_from(wire).is_err());
    }

    #[test]
    fn terminal_runtime_preserves_backend_startup_and_capability_distinctions() {
        let original = runtime();
        let mut facts = original.mechanism.clone();
        facts.startup = Some(TaskStartupDisclosure::docker());
        assert!(
            TerminalRuntimeV1::new(
                facts.clone(),
                original.budgets.clone(),
                "fixture-version".into()
            )
            .is_err()
        );
        facts.backend = TaskMechanismBackend::Container(TaskBackendClass::Docker);
        let docker = TerminalRuntimeV1::new(
            facts.clone(),
            original.budgets.clone(),
            "fixture-version".into(),
        )
        .unwrap();
        assert_ne!(docker.identity_digest(), original.identity_digest());
        facts.backend = TaskMechanismBackend::Container(TaskBackendClass::Kubernetes);
        assert!(
            TerminalRuntimeV1::new(
                facts.clone(),
                original.budgets.clone(),
                "fixture-version".into()
            )
            .is_err()
        );
        facts.startup = Some(TaskStartupDisclosure::kubernetes());
        let kube = TerminalRuntimeV1::new(
            facts.clone(),
            original.budgets.clone(),
            "fixture-version".into(),
        )
        .unwrap();
        assert_ne!(kube.identity_digest(), docker.identity_digest());
        facts.supports_agent_protocol = true;
        assert_ne!(
            TerminalRuntimeV1::new(
                facts.clone(),
                original.budgets.clone(),
                "fixture-version".into()
            )
            .unwrap()
            .identity_digest(),
            kube.identity_digest()
        );
        facts.startup = None;
        assert!(
            TerminalRuntimeV1::new(facts, original.budgets.clone(), "fixture-version".into())
                .is_err()
        );
        assert_ne!(
            TerminalRuntimeV1::new(
                original.mechanism.clone(),
                original.budgets.clone(),
                "different-version".into()
            )
            .unwrap()
            .identity_digest(),
            original.identity_digest()
        );
    }
    #[test]
    fn terminal_runtime_canonical_bytes_are_versioned_and_budget_sensitive() {
        let original = runtime();
        assert_eq!(original.canonical_bytes(), b"6:domain=31:aiperf-eval-terminal-runtime-v1\x1f7:version=4:\x01\x00\x00\x00\x1f22:mechanism-backend-kind=8:scripted\x1f15:startup-present=1:\x00\x1f23:helper-protocol-version=4:\x02\x00\x00\x00\x1f23:supports-agent-protocol=1:\x00\x1f13:budget-policy=10:current_v1\x1f22:admission-wait-present=1:\x00\x1f23:agent-provision-present=1:\x00\x1f26:verifier-provision-present=1:\x00\x1f21:admission-wait-source=14:current_policy\x1f22:agent-provision-source=14:current_policy\x1f25:verifier-provision-source=14:current_policy\x1f30:implementation-package-version=15:fixture-version\x1f");
        let mut ready = ResolvedBudgets {
            policy: BudgetPolicy::ReadyV2,
            admission_wait_seconds: Some(1.0),
            agent_provision_seconds: Some(2.0),
            verifier_provision_seconds: Some(3.0),
            sources: [BudgetSource::Operator; 3],
        };
        let resolved = TerminalRuntimeV1::new(
            original.mechanism.clone(),
            ready.clone(),
            "fixture-version".into(),
        )
        .unwrap();
        assert_ne!(resolved.identity_digest(), original.identity_digest());
        for index in 0..3 {
            let mut changed = ready.clone();
            match index {
                0 => changed.admission_wait_seconds = Some(4.0),
                1 => changed.agent_provision_seconds = Some(4.0),
                _ => changed.verifier_provision_seconds = Some(4.0),
            }
            assert_ne!(
                TerminalRuntimeV1::new(
                    original.mechanism.clone(),
                    changed,
                    "fixture-version".into()
                )
                .unwrap()
                .identity_digest(),
                resolved.identity_digest()
            );
            for source in [
                BudgetSource::TaskEnvironment,
                BudgetSource::HarborDefault,
                BudgetSource::ComposeStages,
            ] {
                let mut changed = ready.clone();
                changed.sources[index] = source;
                assert_ne!(
                    TerminalRuntimeV1::new(
                        original.mechanism.clone(),
                        changed,
                        "fixture-version".into()
                    )
                    .unwrap()
                    .identity_digest(),
                    resolved.identity_digest()
                );
            }
        }
        ready.agent_provision_seconds = Some(0.0);
        assert!(
            TerminalRuntimeV1::new(original.mechanism.clone(), ready, "fixture-version".into())
                .is_err()
        );
        let mut kube = original.mechanism.clone();
        kube.backend = TaskMechanismBackend::Container(TaskBackendClass::Kubernetes);
        let mut startup = TaskStartupDisclosure::kubernetes();
        startup.identity.as_mut().unwrap().uid = 1;
        kube.startup = Some(startup);
        assert!(TerminalRuntimeV1::new(kube, original.budgets, "fixture-version".into()).is_err());
    }
}
