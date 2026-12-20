// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Direct-terminal preparation and consuming associated execution over shared task custody.

pub mod association;
#[cfg(any(test, feature = "test-util"))]
pub mod description;
#[cfg(not(any(test, feature = "test-util")))]
mod description;
mod plan;

use crate::capture::run_config::{EvalRunConfig, SandboxBackend};
use crate::execution::contracts::external_driver::PreparedExternalDriverCapability;
use crate::execution::contracts::resolved_trial::{EvalRunId, ResolvedTrial};
use crate::execution::contracts::terminal_identity::TerminalRuntimeV1;
use crate::execution::contracts::terminal_identity::policy::{
    TerminalCaptureContract, TerminalImageSelection, TerminalInputQualification,
    TerminalPolicyFields, TerminalPolicyV1, TerminalWorkdirSelection,
};
use crate::execution::task::environment::{ResolvedTaskEnvironment, prepare_task_environment};
use crate::execution::task::selection::{
    SelectedWorkdir, select_workdir, selected_agent_image_source,
};
use crate::execution::task::{binding, policy, timing};
use crate::model::core::{
    AgentVariantRef, ModelIdentity, PolicyIdentity, RuntimeIdentity, TrialDefinition, TrialLimits,
};
use crate::model::wire::package::KeylessExternalDriverEndpoint;
use crate::model::wire::task::runtime::{
    TaskBackendClass, TaskMechanismBackend, TaskMechanismFacts,
};
use crate::model::wire::trial::identity::TrialKey;
use crate::model::wire::verifier::VerifierMode;
use crate::source::import::ImportedTask;
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use anyhow::{Context, Result, bail};

/// Original imported task and its acquired member/optional prepared-image selection.
/// These inputs grant no source-materialization, image or execution authority.
pub struct TerminalTaskInputs {
    /// Original immutable import.
    pub imported: ImportedTask,
    /// Actual acquired member metadata, not execution storage coordinates.
    pub source: crate::execution::task::source_identity::TaskSourceIdentity,
    /// Original loaded ledger selection, when configuration requests it.
    pub prepared_images: Option<crate::runs::trial::images::SelectedPreparedImages>,
}

/// Move-only exact resolved product inputs; not durable association or launch permission.
pub struct PreparedTerminalRun {
    config: EvalRunConfig,
    policy: TerminalPolicyV1,
    runtime: TerminalRuntimeV1,
    trial: ResolvedTrial,
    prepared: PreparedExternalDriverCapability,
    private_environment: ResolvedTaskEnvironment,
    source: crate::execution::task::source_identity::TaskSourceIdentity,
    prepared_images: Option<crate::runs::trial::images::SelectedPreparedImages>,
}

impl PreparedTerminalRun {
    /// Original validated configuration, retaining private overrides without publication.
    pub fn config(&self) -> &EvalRunConfig {
        &self.config
    }
    /// Structurally valid policy recomputed from these exact imported/configured inputs.
    pub fn policy(&self) -> &TerminalPolicyV1 {
        &self.policy
    }
    /// Actual selected mechanism facts and resolved timing policy.
    pub fn runtime(&self) -> &TerminalRuntimeV1 {
        &self.runtime
    }
    /// Immutable direct singleton, explicitly without suite admission metadata.
    pub fn trial(&self) -> &ResolvedTrial {
        &self.trial
    }
    /// Deterministic direct-only storage coordinates; raw authored task identity stays in the trial.
    /// This key is descriptive and does not establish run ownership or launch permission.
    pub fn trial_key(&self) -> TrialKey {
        crate::execution::contracts::terminal_identity::association::direct_trial_key(
            &self.policy,
            &self.trial.trial().task,
        )
    }
    /// Actual retained dataset-member identity, separate from execution storage coordinates.
    pub fn source(&self) -> &crate::execution::task::source_identity::TaskSourceIdentity {
        &self.source
    }
    /// Original loaded prepared-image selection, never a fresh ledger read.
    pub fn prepared_images(&self) -> Option<&crate::runs::trial::images::SelectedPreparedImages> {
        self.prepared_images.as_ref()
    }
    /// Exact sealed Driver preparation, still not a running process.
    pub fn prepared(&self) -> &PreparedExternalDriverCapability {
        &self.prepared
    }
    /// Whether retained effective private inputs are run-scoped.
    #[cfg(any(test, feature = "test-util"))]
    pub fn has_opaque_inputs(&self) -> bool {
        self.private_environment.has_opaque_inputs()
            || matches!(
                self.policy.fields().effective_inputs,
                TerminalInputQualification::OpaqueRunScopedInputs { .. }
            )
    }
}

fn workdir_projection(selected: SelectedWorkdir<'_>) -> TerminalWorkdirSelection {
    match selected {
        SelectedWorkdir::Operator(_) => TerminalWorkdirSelection::OperatorOverride,
        SelectedWorkdir::Authored(_) => TerminalWorkdirSelection::PackageAuthored,
        SelectedWorkdir::ImageDefault => TerminalWorkdirSelection::ImageDefault,
    }
}

/// Resolves exact terminal identities and retains private inputs without provider or filesystem effects.
/// The caller supplies selected source facts and a fresh namespace; neither is inferred from config.
pub fn prepare_terminal_run(
    config: &EvalRunConfig,
    task: TerminalTaskInputs,
    mechanism: TaskMechanismFacts,
    endpoint: KeylessExternalDriverEndpoint,
    namespace: EvalRunId,
    lookup: impl FnMut(&str) -> Option<String>,
) -> Result<PreparedTerminalRun> {
    let describe = |has_opaque_environment| {
        description::resolve_description(description::DescriptionInputs {
            config,
            task: &task,
            mechanism: mechanism.clone(),
            namespace: namespace.clone(),
            has_opaque_environment,
            implementation_package_version: env!("CARGO_PKG_VERSION"),
        })
    };
    // Pure preflight preserves every refusal before host resolution. The temporary
    // description grants no authority and is reused when no opaque host input occurred.
    let preflight = describe(false)?;
    let private_environment = prepare_task_environment(&task.imported, 0, config, lookup)?;
    let description = if private_environment.has_opaque_inputs() {
        describe(true)?
    } else {
        preflight
    };
    let description::TerminalDescription {
        policy,
        runtime,
        trial,
    } = description;
    let native = trial
        .package()
        .native_graph()
        .context("missing terminal package profile")?;
    let factory = crate::runs::external_agent::terminal::select_external_driver(native)?;
    let prepared = factory
        .prepare(trial.package(), &trial)?
        .with_keyless_endpoint(endpoint);
    prepared.validate_for(trial.package(), &trial)?;
    Ok(PreparedTerminalRun {
        config: config.clone(),
        policy,
        runtime,
        trial,
        prepared,
        private_environment,
        source: task.source,
        prepared_images: task.prepared_images,
    })
}

#[cfg(test)]
#[path = "../../../tests/runs/support/product_fixture.rs"]
mod fixture;

#[cfg(test)]
mod tests {
    use super::fixture::*;
    use super::*;
    use crate::execution::contracts::external_driver::test_support::{
        TERMINAL_TASK, terminal_fixture,
    };
    use crate::model::wire::task::runtime::TrialKeyExecution;
    #[cfg(unix)]
    use crate::runs::run_plan::ownership::DirectRunOwner;
    #[cfg(unix)]
    use crate::runs::trial::images::ledger::ImageLedgerEntry;
    fn standalone_inputs(imported: ImportedTask) -> TerminalTaskInputs {
        let source = crate::execution::task::source_identity::TaskSourceIdentity::from_package(
            &imported,
            imported.task.id.as_str(),
        );
        TerminalTaskInputs {
            imported,
            source,
            prepared_images: None,
        }
    }
    fn namespace(value: &[u8]) -> EvalRunId {
        EvalRunId::new(ArtifactDigest::from_bytes(value))
    }
    #[test]
    fn pure_terminal_assembly_binds_exact_inputs_without_materialization_or_provider() {
        let (imported, _) = terminal_fixture(TERMINAL_TASK, b"fixture");
        let config = config();
        let resolve = |namespace| {
            prepare_terminal_run(
                &config,
                standalone_inputs(imported.clone()),
                facts(),
                endpoint(),
                namespace,
                |_| panic!("fixture has no host inputs"),
            )
            .unwrap()
        };
        let first = resolve(namespace(b"first"));
        let repeated = resolve(namespace(b"first"));
        let foreign = resolve(namespace(b"foreign"));
        assert_eq!(first.policy(), repeated.policy());
        assert_eq!(first.runtime(), repeated.runtime());
        assert_eq!(first.trial(), repeated.trial());
        assert_eq!(first.policy(), foreign.policy());
        let key = first.trial_key();
        assert!(key.execution_identity(0).is_valid());
        assert_eq!(
            serde_json::from_slice::<TrialKey>(&serde_json::to_vec(&key).unwrap()).unwrap(),
            key
        );
        assert_eq!(key, foreign.trial_key());
        assert_eq!(
            first.trial().trial().task.id.as_str(),
            "example/external-authorization"
        );

        assert_ne!(first.trial().trial_id(), foreign.trial().trial_id());
        assert_eq!(first.trial().trial().agent.as_str(), "driver-adapter");
        assert_eq!(
            first.trial().trial().policy.digest(),
            &first.policy().identity_digest()
        );
        assert_eq!(
            first.policy().fields().operator_model_label.provider,
            "model-label"
        );
        assert_eq!(
            first.policy().fields().operator_model_label.model,
            "opaque-model"
        );
        assert!(first.trial().scheduled_specification().is_err());
        first
            .prepared()
            .validate_for(first.trial().package(), first.trial())
            .unwrap();
        assert!(!first.has_opaque_inputs());
        let nonce =
            crate::execution::contracts::terminal_identity::namespace::TerminalRunNonce::from_bytes(
                [21; 32],
            );
        let matching = resolve(nonce.namespace());
        let association = crate::execution::contracts::terminal_identity::association::TerminalAssociationV1::from_resolved(
            nonce, matching.policy().clone(), matching.runtime().clone(), matching.trial(),
        ).unwrap();
        let decoded: crate::execution::contracts::terminal_identity::association::TerminalAssociationV1 =
            serde_json::from_slice(&serde_json::to_vec(&association).unwrap()).unwrap();
        assert_eq!(decoded.validate_for(&imported).unwrap(), *matching.trial());
        assert_eq!(decoded.trial_key, matching.trial_key());
        assert!(crate::execution::contracts::terminal_identity::association::TerminalAssociationV1::from_resolved(
            nonce, first.policy().clone(), first.runtime().clone(), first.trial(),
        ).is_err(), "a foreign namespace cannot become this nonce's association");
    }
    #[test]
    fn terminal_assembly_retains_loaded_ledger_before_operator_image_override() {
        let (imported, _) = terminal_fixture(TERMINAL_TASK, b"fixture");
        let mut config = config();
        config.dataset = serde_json::from_value(serde_json::json!({"kind":"harbor","lock":"never-reopened.lock","tasks":["locked-member"]})).unwrap();
        config.sandbox.as_mut().unwrap().image_ledger = Some("never-reopened.images.jsonl".into());
        config.sandbox.as_mut().unwrap().image = Some("operator:must-not-win".into());
        assert!(
            config.validate().is_err(),
            "ordinary corpus override admission is unchanged"
        );
        config.validate_terminal_product().unwrap();
        let mut without_ledger = config.clone();
        without_ledger.sandbox.as_mut().unwrap().image_ledger = None;
        assert!(without_ledger.validate_terminal_product().is_err());
        let resolve = |namespace| {
            prepare_terminal_run(
                &config,
                ledger_inputs(imported.clone()),
                facts(),
                endpoint(),
                namespace,
                |_| panic!("fixture has no host inputs"),
            )
            .unwrap()
        };
        let first = resolve(namespace(b"first"));
        let repeated = resolve(namespace(b"first"));
        let foreign = resolve(namespace(b"foreign"));
        assert_eq!(first.policy(), repeated.policy());
        assert_eq!(first.runtime(), repeated.runtime());
        assert_eq!(first.trial(), repeated.trial());
        assert_eq!(first.policy(), foreign.policy());
        let key = first.trial_key();
        assert!(key.execution_identity(0).is_valid());
        assert_eq!(
            serde_json::from_slice::<TrialKey>(&serde_json::to_vec(&key).unwrap()).unwrap(),
            key
        );
        assert_eq!(key, foreign.trial_key());
        assert_eq!(
            first.trial().trial().task.id.as_str(),
            "example/external-authorization"
        );

        assert_ne!(first.trial().trial_id(), foreign.trial().trial_id());
        assert_eq!(first.trial().trial().agent.as_str(), "driver-adapter");
        assert_eq!(
            first.trial().trial().policy.digest(),
            &first.policy().identity_digest()
        );
        assert_eq!(
            first.policy().fields().operator_model_label.provider,
            "model-label"
        );
        assert_eq!(
            first.policy().fields().operator_model_label.model,
            "opaque-model"
        );
        assert!(first.trial().scheduled_specification().is_err());
        first
            .prepared()
            .validate_for(first.trial().package(), first.trial())
            .unwrap();
        assert!(!first.has_opaque_inputs());
        assert_eq!(first.source().ordinal, 7);
        let selected = first.prepared_images().unwrap();
        assert_eq!(selected.source(), first.source());
        assert_eq!(
            first.policy().fields().agent_image,
            TerminalImageSelection::PreparedLedger {
                entry_sha256: selected.entry_sha256().to_owned()
            }
        );
        assert_eq!(
            first.policy().fields().agent_image,
            first.policy().fields().verifier_image
        );
        assert_eq!(
            first.policy().fields().verifier_workdir,
            TerminalWorkdirSelection::PreparedLedger
        );
        let public = serde_json::to_string(first.policy()).unwrap();
        assert!(!public.contains("operator:must-not-win"));
        assert!(!public.contains("never-reopened"));
        let mut with_host_input = config.clone();
        with_host_input
            .agent
            .env
            .insert("PRIVATE".into(), "${HOST}".into());
        let mut reads = 0;
        let observed = prepare_terminal_run(
            &with_host_input,
            ledger_inputs(imported.clone()),
            facts(),
            endpoint(),
            namespace(b"host-control"),
            |name| {
                assert_eq!(name, "HOST");
                reads += 1;
                Some("private-canary".into())
            },
        )
        .unwrap();
        assert_eq!(
            reads, 1,
            "positive ledger control really resolves its host binding"
        );
        assert!(observed.has_opaque_inputs());
        for mutation in 0..6 {
            let mut inputs = ledger_inputs(imported.clone());
            let mut mismatched = with_host_input.clone();
            match mutation {
                0 => inputs.source.source_digest = ArtifactDigest::from_bytes(b"foreign-source"),
                1 => {
                    inputs.source.normalized_package_digest =
                        ArtifactDigest::from_bytes(b"foreign-package")
                }
                2 => inputs.source.ordinal += 1,
                3 => inputs.source.lock_sha256 = "f".repeat(64),
                4 => inputs.source.name.push_str("-foreign"),
                _ => mismatched.sandbox.as_mut().unwrap().image_ledger = None,
            }
            assert!(
                prepare_terminal_run(
                    &mismatched,
                    inputs,
                    facts(),
                    endpoint(),
                    namespace(b"mismatch"),
                    |_| panic!("retained selection mismatch must precede input lookup"),
                )
                .is_err()
            );
        }

        #[cfg(unix)]
        {
            use crate::execution::contracts::terminal_identity::namespace::TerminalRunNonce;
            let nonce = TerminalRunNonce::from_bytes([34; 32]);
            let prepared = prepare_terminal_run(
                &config,
                ledger_inputs(imported.clone()),
                facts(),
                endpoint(),
                nonce.namespace(),
                |_| panic!("no host reads"),
            )
            .unwrap();
            let (root, owner) = association_owner_fixture(&prepared);
            let associated = prepared
                .publish_terminal_association(nonce, &owner)
                .unwrap();
            let original = owner.read_terminal_association_bytes().unwrap();
            let mut value: serde_json::Value = serde_json::from_slice(&original).unwrap();
            let row: ImageLedgerEntry =
                serde_json::from_value(value["image_ledger_entry"].clone()).unwrap();
            assert_eq!(
                crate::runs::trial::images::ledger::entry_digest(&row).unwrap(),
                associated
                    .prepared()
                    .prepared_images()
                    .unwrap()
                    .entry_sha256()
            );
            associated
                .prepared()
                .validate_terminal_association(nonce, &owner)
                .unwrap();
            value["image_ledger_entry"]["uv"]["path"] = "/changed-observation".into();
            std::fs::write(
                root.path().join("terminal-association.json"),
                serde_json::to_vec(&value).unwrap(),
            )
            .unwrap();
            assert!(
                associated
                    .prepared()
                    .validate_terminal_association(nonce, &owner)
                    .is_err(),
                "all retained typed-row facts remain bound to the original policy digest"
            );
        }
    }

    #[test]
    fn pure_terminal_assembly_qualifies_private_inputs_without_secret_hashes() {
        let (imported, _) = terminal_fixture(TERMINAL_TASK, b"fixture");
        let mut config = config();
        config.agent.env.insert("PRIVATE".into(), "${HOST}".into());
        let mut reads = 0;
        let first = prepare_terminal_run(
            &config,
            standalone_inputs(imported.clone()),
            facts(),
            endpoint(),
            namespace(b"first"),
            |name| {
                assert_eq!(name, "HOST");
                reads += 1;
                Some("private-canary".into())
            },
        )
        .unwrap();
        assert_eq!(reads, 1);
        assert!(first.has_opaque_inputs());
        assert!(matches!(
            first.policy().fields().effective_inputs,
            TerminalInputQualification::OpaqueRunScopedInputs { .. }
        ));
        assert!(
            !serde_json::to_string(first.policy())
                .unwrap()
                .contains("private-canary")
        );
        let retained = standalone_inputs(imported.clone());
        let describe = |has_opaque_environment, implementation_package_version| {
            description::resolve_description(description::DescriptionInputs {
                config: &config,
                task: &retained,
                mechanism: facts(),
                namespace: namespace(b"first"),
                has_opaque_environment,
                implementation_package_version,
            })
            .unwrap()
        };
        let described = describe(true, first.runtime().implementation_package_version());
        assert_eq!(&described.policy, first.policy());
        assert_eq!(&described.runtime, first.runtime());
        assert_eq!(&described.trial, first.trial());
        let unqualified = describe(false, first.runtime().implementation_package_version());
        assert_ne!(
            unqualified.policy.identity_digest(),
            first.policy().identity_digest()
        );
        assert_ne!(
            unqualified.trial.trial_definition_digest(),
            first.trial().trial_definition_digest()
        );
        let recorded_version = describe(true, "original-recorded-version");
        assert_eq!(
            recorded_version.runtime.implementation_package_version(),
            "original-recorded-version"
        );
        assert_ne!(&recorded_version.runtime, first.runtime());
        assert_eq!(
            reads, 1,
            "descriptive reconstruction performs no private lookup"
        );
        let second = prepare_terminal_run(
            &config,
            standalone_inputs(imported),
            facts(),
            endpoint(),
            namespace(b"first"),
            |_| Some("other-private-value".into()),
        )
        .unwrap();
        assert_eq!(first.policy(), second.policy());
        assert_eq!(first.trial_key(), second.trial_key());
        assert_eq!(
            first.trial().trial_definition_digest(),
            second.trial().trial_definition_digest()
        );
    }
    #[cfg(unix)]
    #[test]
    fn terminal_association_publishes_once_and_reconstructs_without_private_lookup() {
        use crate::execution::contracts::terminal_identity::namespace::TerminalRunNonce;
        let nonce = TerminalRunNonce::from_bytes([31; 32]);
        let (imported, _) = terminal_fixture(TERMINAL_TASK, b"fixture");
        let mut config = config();
        config.agent.env.insert("PRIVATE".into(), "${HOST}".into());
        let mut reads = 0;
        let prepared = prepare_terminal_run(
            &config,
            standalone_inputs(imported.clone()),
            facts(),
            endpoint(),
            nonce.namespace(),
            |name| {
                assert_eq!(name, "HOST");
                reads += 1;
                Some("private-canary".into())
            },
        )
        .unwrap();
        assert_eq!(reads, 1);
        assert!(prepared.has_opaque_inputs());
        assert!(matches!(
            prepared.policy().fields().effective_inputs,
            TerminalInputQualification::OpaqueRunScopedInputs { .. }
        ));
        assert!(
            !serde_json::to_string(prepared.policy())
                .unwrap()
                .contains("private-canary")
        );

        let (root, owner) = association_owner_fixture(&prepared);
        let associated = prepared
            .publish_terminal_association(nonce, &owner)
            .unwrap();
        assert_eq!(
            associated.association().trial_key,
            associated.prepared().trial_key()
        );
        assert!(std::ptr::eq(associated.owner(), &owner));
        assert_eq!(reads, 1);
        let original = std::fs::read(root.path().join("terminal-association.json")).unwrap();
        assert!(!String::from_utf8_lossy(&original).contains("private-canary"));
        assert!(!String::from_utf8_lossy(&owner.plan_bytes().unwrap()).contains("private-canary"));
        associated
            .prepared()
            .validate_terminal_association(nonce, &owner)
            .unwrap();
        let source = crate::execution::task::source_identity::TaskSourceIdentity::from_package(
            &imported,
            imported.task.id.as_str(),
        );
        let mechanism = facts();
        let independent = association::read_terminal_association(
            association::TerminalAssociationReadContext {
                config: &config,
                imported: &imported,
                source: &source,
                mechanism: &mechanism,
                has_opaque_environment: true,
                implementation_package_version: env!("CARGO_PKG_VERSION"),
                nonce,
            },
            &owner,
        )
        .unwrap();
        assert_eq!(&independent, associated.association());
        assert_eq!(
            reads, 1,
            "readback has no lookup or sealed preparation callback"
        );
        for mutation in 0..9 {
            let mut value: serde_json::Value = serde_json::from_slice(&original).unwrap();
            match mutation {
                0 => value["schema"] = "unknown".into(),
                1 => value["unknown"] = true.into(),
                2 => {
                    value.as_object_mut().unwrap().remove("image_ledger_entry");
                }
                3 => value["source"]["ordinal"] = 3.into(),
                4 => value["has_opaque_environment"] = false.into(),
                5 => value["core"]["trial"]["seed"] = 7.into(),
                6 => value["core"]["execution"]["generation"] = 1.into(),
                7 => {
                    value["plan_digest"] =
                        ArtifactDigest::from_bytes(b"foreign-plan").as_str().into()
                }
                _ => value["source"]["unknown"] = true.into(),
            }
            std::fs::write(
                root.path().join("terminal-association.json"),
                serde_json::to_vec(&value).unwrap(),
            )
            .unwrap();
            assert!(
                associated
                    .prepared()
                    .validate_terminal_association(nonce, &owner)
                    .is_err(),
                "mutation {mutation}"
            );
        }
        let duplicate = String::from_utf8(original.clone()).unwrap().replacen(
            "{",
            r#"{"schema":"duplicate","#,
            1,
        );
        std::fs::write(root.path().join("terminal-association.json"), duplicate).unwrap();
        assert!(
            associated
                .prepared()
                .validate_terminal_association(nonce, &owner)
                .is_err()
        );
        std::fs::write(root.path().join("terminal-association.json"), &original).unwrap();
        std::fs::write(
            root.path().join("plan.json"),
            b"different original plan bytes",
        )
        .unwrap();
        assert!(
            associated
                .prepared()
                .validate_terminal_association(nonce, &owner)
                .is_err()
        );
    }

    #[cfg(unix)]
    #[test]
    fn terminal_association_refuses_semantically_foreign_typed_plan_before_publication() {
        use crate::execution::contracts::terminal_identity::namespace::TerminalRunNonce;
        let (imported, _) = terminal_fixture(TERMINAL_TASK, b"fixture");
        let config = config();
        let nonce = TerminalRunNonce::from_bytes([32; 32]);
        let prepare = || {
            prepare_terminal_run(
                &config,
                standalone_inputs(imported.clone()),
                facts(),
                endpoint(),
                nonce.namespace(),
                |_| panic!("no input lookup"),
            )
            .unwrap()
        };

        for mutation in 0..3 {
            let prepared = prepare();
            let (root, owner) = association_owner_fixture(&prepared);
            prepared.validate_terminal_plan(&owner).unwrap();
            let mut value: serde_json::Value =
                serde_json::from_slice(&owner.plan_bytes().unwrap()).unwrap();
            match mutation {
                0 => value["trial"]["seed"] = (prepared.trial().trial().seed ^ 1).into(),
                1 => value["source"]["ordinal"] = 9.into(),
                2 => value["configuration_schema"] = "aiperf.eval/2".into(),
                _ => panic!("unexpected test case"),
            }
            let bytes = serde_json::to_vec(&value).unwrap();
            assert!(crate::runs::run_plan::terminal::TerminalPlanV1::from_slice(&bytes).is_ok());
            std::fs::write(root.path().join("plan.json"), bytes).unwrap();
            assert!(prepared.validate_terminal_plan(&owner).is_err());
            assert!(
                prepared
                    .publish_terminal_association(nonce, &owner)
                    .is_err()
            );
            assert!(!root.path().join("terminal-association.json").exists());
        }
    }

    #[cfg(unix)]
    #[test]
    fn terminal_association_refuses_foreign_nonce_or_existing_file_before_continuation() {
        use crate::execution::contracts::terminal_identity::namespace::TerminalRunNonce;
        let (imported, _) = terminal_fixture(TERMINAL_TASK, b"fixture");
        let config = config();
        let nonce = TerminalRunNonce::from_bytes([32; 32]);
        let prepare = || {
            prepare_terminal_run(
                &config,
                standalone_inputs(imported.clone()),
                facts(),
                endpoint(),
                nonce.namespace(),
                |_| panic!("no input lookup"),
            )
            .unwrap()
        };
        let prepared = prepare();
        let (root, owner) = association_owner_fixture(&prepared);
        assert!(
            prepared
                .publish_terminal_association(TerminalRunNonce::from_bytes([33; 32]), &owner)
                .is_err()
        );
        assert!(!root.path().join("terminal-association.json").exists());
        owner
            .persist_terminal_association_bytes(b"existing protected bytes")
            .unwrap();
        assert!(
            prepare()
                .publish_terminal_association(nonce, &owner)
                .is_err()
        );
        assert_eq!(
            owner.read_terminal_association_bytes().unwrap(),
            b"existing protected bytes"
        );
    }

    #[cfg(unix)]
    #[test]
    fn terminal_association_preserves_zero_agent_and_independent_verifier_allowances() {
        use crate::execution::contracts::terminal_identity::namespace::TerminalRunNonce;
        let (imported, _) = terminal_fixture(TERMINAL_TASK, b"fixture");
        for (nonce_byte, agent, verifier) in [(35, 0.0, 0.0), (36, 1.0, 0.0), (37, 1.0, 1.0)] {
            let mut config = config();
            config.run=Some(serde_json::from_value(serde_json::json!({"seed":19,"timeout_multipliers":{"agent":agent,"verifier":verifier,"environment_build":0.0}})).unwrap());
            let nonce = TerminalRunNonce::from_bytes([nonce_byte; 32]);
            let prepared = prepare_terminal_run(
                &config,
                standalone_inputs(imported.clone()),
                facts(),
                endpoint(),
                nonce.namespace(),
                |_| panic!("no private input lookup"),
            )
            .unwrap();
            let (_root, owner) = association_owner_fixture(&prepared);
            let associated = prepared
                .publish_terminal_association(nonce, &owner)
                .unwrap();
            let read = associated
                .prepared()
                .validate_terminal_association(nonce, &owner)
                .unwrap();
            assert_eq!(read.trial.budget.execution_seconds == 0.0, agent == 0.0);
            assert_eq!(read.trial.budget.verifier_seconds == 0.0, verifier == 0.0);
            assert_eq!(read.trial.seed, 19);
            assert_eq!(
                read.policy.fields().environment_build_override_seconds,
                Some(0.0)
            );
            assert!(read.trial.budget.execution_seconds.is_sign_positive());
            assert!(read.trial.budget.verifier_seconds.is_sign_positive());
        }
    }

    #[test]
    fn pure_terminal_assembly_refuses_credentials_and_unsupported_inputs_before_host_reads() {
        let (imported, _) = terminal_fixture(TERMINAL_TASK, b"fixture");
        let mut config = config();
        config
            .endpoint_profiles
            .get_mut("model-label")
            .unwrap()
            .api_key_env = Some("NEVER_READ".into());
        assert!(
            prepare_terminal_run(
                &config,
                standalone_inputs(imported.clone()),
                facts(),
                endpoint(),
                namespace(b"first"),
                |_| panic!("credential refusal must precede lookup")
            )
            .is_err()
        );
        config
            .endpoint_profiles
            .get_mut("model-label")
            .unwrap()
            .api_key_env = None;
        let mut unsupported = facts();
        unsupported.supports_agent_protocol = false;
        assert!(
            prepare_terminal_run(
                &config,
                standalone_inputs(imported.clone()),
                unsupported,
                endpoint(),
                namespace(b"first"),
                |_| panic!("capability refusal must precede lookup")
            )
            .is_err()
        );
        config.endpoint_profiles.clear();
        assert!(
            prepare_terminal_run(
                &config,
                standalone_inputs(imported),
                facts(),
                endpoint(),
                namespace(b"first"),
                |_| panic!("missing labels must refuse without accessor panic")
            )
            .is_err()
        );
    }
    #[test]
    fn pure_terminal_assembly_preserves_explicit_zero_timing_without_suite_admission() {
        let (imported, _) = terminal_fixture(TERMINAL_TASK, b"fixture");
        let mut config = config();
        config.run=Some(serde_json::from_value(serde_json::json!({"seed":19,"timeout_multipliers":{"agent":0.0,"verifier":-1.0,"environment_build":0.0}})).unwrap());
        assert!(
            config.validate().is_err(),
            "ordinary local configuration still refuses the scheduling section"
        );
        config.validate_terminal_product().unwrap();
        let resolved = prepare_terminal_run(
            &config,
            standalone_inputs(imported.clone()),
            facts(),
            endpoint(),
            namespace(b"zero"),
            |_| panic!("no lookup required"),
        )
        .unwrap();
        assert_eq!(resolved.policy().fields().outer_agent_seconds, 0.0);
        assert_eq!(resolved.policy().fields().driver_seconds, 0.0);
        assert_eq!(resolved.policy().fields().verifier_seconds, 0.0);
        assert_eq!(
            resolved
                .policy()
                .fields()
                .environment_build_override_seconds,
            Some(0.0)
        );
        assert_eq!(resolved.trial().trial().seed, 19);
        assert!(resolved.trial().scheduled_specification().is_err());
        config.run.as_mut().unwrap().repetitions = 2;
        assert!(config.validate_terminal_product().is_err());
        config.run.as_mut().unwrap().repetitions = 1;
        config.agent.limits.wall_time_seconds = Some(0.0);
        assert!(
            config.validate_terminal_product().is_err(),
            "explicit public nonpositive wall limit remains invalid"
        );
    }
    #[test]
    fn pure_terminal_assembly_qualifies_selection_overrides_and_refuses_missing_ledger_selection() {
        let (imported, _) = terminal_fixture(TERMINAL_TASK, b"fixture");
        for is_image in [true, false] {
            let mut config = config();
            if is_image {
                config.sandbox.as_mut().unwrap().image = Some("operator:private".into());
            } else {
                config.sandbox.as_mut().unwrap().workdir = Some("/private-workdir".into());
            }
            let prepared = prepare_terminal_run(
                &config,
                standalone_inputs(imported.clone()),
                facts(),
                endpoint(),
                namespace(b"override"),
                |_| panic!("no env lookup"),
            )
            .unwrap();
            assert!(prepared.has_opaque_inputs());
            let public = serde_json::to_string(prepared.policy()).unwrap();
            assert!(!public.contains("operator:private"));
            assert!(!public.contains("/private-workdir"));
        }
        let mut config = config();
        config.dataset = serde_json::from_value(
            serde_json::json!({"kind":"harbor","lock":"not-read.lock","tasks":["fixture"]}),
        )
        .unwrap();
        config.sandbox.as_mut().unwrap().image_ledger = Some("not-read.images.jsonl".into());
        config.validate_terminal_product().unwrap();
        assert!(
            prepare_terminal_run(
                &config,
                standalone_inputs(imported),
                facts(),
                endpoint(),
                namespace(b"ledger"),
                |_| panic!("missing retained selection must precede lookup")
            )
            .is_err()
        );
    }
    #[test]
    fn resolved_terminal_driver_preserves_harbor_override_and_multiplier_allowances() {
        let (imported, _) = terminal_fixture(TERMINAL_TASK, b"fixture");
        for (general, agent, wall, seconds) in [
            (Some(2.0), None, None, 180.0),
            (None, Some(2.0), None, 180.0),
            (None, None, Some(180.0), 180.0),
            (None, Some(2.0), Some(180.0), 360.0),
            (Some(3.0), Some(2.0), None, 180.0),
        ] {
            let mut config = config();
            config.agent.limits.wall_time_seconds = wall;
            config.run = Some(Default::default());
            config.run.as_mut().unwrap().timeout_multipliers =
                Some(crate::capture::run_config::TimeoutMultipliers {
                    general,
                    agent,
                    ..Default::default()
                });
            let prepared = prepare_terminal_run(
                &config,
                standalone_inputs(imported.clone()),
                facts(),
                endpoint(),
                namespace(b"scaled"),
                |_| panic!("no env lookup"),
            )
            .unwrap();
            assert_eq!(prepared.policy().fields().outer_agent_seconds, seconds);
            assert_eq!(prepared.policy().fields().driver_seconds, seconds);
            assert_eq!(
                crate::execution::contracts::external_driver::external_driver_timeout(
                    prepared.trial().package().execution_plan(),
                    prepared.trial()
                )
                .unwrap()
                .as_secs_f64(),
                seconds
            );
            assert_eq!(
                prepared.trial().driver_allowance(),
                crate::model::wire::external_driver::ExternalDriverAllowance::ResolvedAgent {
                    allowance: std::time::Duration::from_secs_f64(seconds)
                }
            );
        }
        let prepared = prepare_terminal_run(
            &config(),
            standalone_inputs(imported.clone()),
            facts(),
            endpoint(),
            namespace(b"same-input"),
            |_| None,
        )
        .unwrap();
        let supplied = ResolvedTrial::direct_external(
            imported.clone(),
            prepared.trial().trial().clone(),
            namespace(b"same-input"),
            crate::model::wire::external_driver::ExternalDriverAllowance::AuthoredCapped,
        )
        .unwrap();
        assert_eq!(
            prepared.trial().trial_definition_digest(),
            supplied.trial_definition_digest()
        );
        assert_ne!(
            prepared.trial().resolved_digest(),
            supplied.resolved_digest()
        );
        let mut over = prepared.trial().trial().clone();
        over.budget.execution_seconds = 180.0;
        assert!(
            ResolvedTrial::direct_external(
                imported,
                over,
                namespace(b"supplied"),
                crate::model::wire::external_driver::ExternalDriverAllowance::AuthoredCapped
            )
            .is_err()
        );
    }
    #[cfg(unix)]
    #[tokio::test(flavor = "current_thread")]
    async fn required_input_archive_refuses_before_attempt_or_provider_effects() {
        use crate::execution::contracts::terminal_identity::namespace::TerminalRunNonce;
        use crate::runs::external_agent::frozen_clock::FrozenClock;
        use crate::runs::run_plan::terminal_inputs::TerminalInputFiles;
        use crate::runs::trial::{
            LocalProvider,
            fake::{FakeContainerState, FakeScript},
        };
        use aiperf_core::clock::Clock;
        use aiperf_core::clock::cancellation::RunCancellation;
        use std::rc::Rc;
        tokio::task::LocalSet::new().run_until(async {
            for changed in [false, true] {
                let (imported, _) = terminal_fixture(TERMINAL_TASK, b"associated-product-wire");
                let inputs = ledger_inputs(imported);
                let state = FakeContainerState::new(FakeScript::default());
                state.set_agent_protocol_transcript(vec!["/tools/driver.sh".into()], Vec::new());
                let provider = LocalProvider::Fake(state.clone());
                let mut config = config();
                config.dataset = serde_json::from_value(serde_json::json!({"kind":"harbor","lock":"never-reopened.lock","tasks":["locked-member"]})).unwrap();
                config.sandbox.as_mut().unwrap().image_ledger = Some("never-reopened.images.jsonl".into());
                let nonce = TerminalRunNonce::from_bytes([84;32]);
                let prepared = prepare_terminal_run(&config, inputs, provider.ordinary_runtime_facts().unwrap(), endpoint(), nonce.namespace(), |_| panic!("no host input")).unwrap();
                let files = TerminalInputFiles::new(b"original authoring".to_vec(), Some(b"original lock".to_vec()), None);
                let root = tempfile::tempdir().unwrap();
                prepared.write_terminal_plan(root.path(), false, Some(files.identity().clone())).unwrap();
                let owner = DirectRunOwner::acquire(root.path()).unwrap();
                let associated = prepared.publish_terminal_association(nonce, &owner).unwrap();
                let trial = root.path().join(associated.association().trial_key.directory().as_str());
                if changed {
                    files.publish(&owner).unwrap();
                    std::fs::write(root.path().join("dataset.lock.json"), b"changed").unwrap();
                }
                let operations = state.log();
                let clock: Rc<dyn Clock> = FrozenClock::new();
                let error = associated.execute(&provider, clock, &RunCancellation::new(), None).await.unwrap_err();
                assert!(error.to_string().contains("terminal input archive"), "{error}");
                assert_eq!(state.log(), operations);
                assert!(!trial.exists());
                assert_eq!(state.live_containers(), 0);
                let (starts, stops, frames) = state.agent_protocol_observations();
                assert_eq!((starts, stops), (0, 0));
                assert!(frames.is_empty());
            }
        }).await;
    }
}
