// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The keyless model binding for `aiperf eval run` with `agent.kind: external`.
//!
//! A host binds a public, genuinely keyless OpenAI-compatible endpoint with a
//! versioned runtime file:
//!
//! ```toml
//! version = 1
//! [external_driver_binding]
//! base_url = "http://keyless-model.example/v1"
//! ```
//!
//! Five refusals guard it, each with its landed message: a file that is not a
//! keyless `[external_driver_binding]` (unknown or key-bearing fields, a
//! binding-level `sidecar_image` included), an unsupported version, a task
//! without a declared public environment and agent network, task-authored
//! `OPENAI_BASE_URL`/`OPENAI_API_KEY`, and a URL with userinfo, query or fragment.
//! The validated URL reaches the task's agent as `OPENAI_BASE_URL` only; no host
//! model key is resolved or forwarded.

use serde::Deserialize;

use crate::model::wire::package::KeylessExternalDriverEndpoint;
use crate::source::import::ImportedTask;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExternalDriverRuntime {
    version: u32,
    external_driver_binding: KeylessExternalDriverBinding,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct KeylessExternalDriverBinding {
    base_url: String,
}

/// Reads a binding file without a task: the keyless shape, the version and
/// the URL. `aiperf eval run` reads the file once per run and admits each
/// member with [`admit_task`]. A binding-level `sidecar_image` is an unknown
/// field and is refused at parse.
pub fn read_keyless_binding(bytes: &[u8]) -> anyhow::Result<KeylessExternalDriverEndpoint> {
    let runtime = read_runtime(bytes)?;
    parse_endpoint(runtime.external_driver_binding.base_url)
}

fn read_runtime(bytes: &[u8]) -> anyhow::Result<ExternalDriverRuntime> {
    let runtime: ExternalDriverRuntime = std::str::from_utf8(bytes)
        .ok()
        .and_then(|text| toml::from_str(text).ok())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "agent.kind: external does not accept agent.model_binding without a keyless [external_driver_binding]"
            )
        })?;
    if runtime.version != 1 {
        anyhow::bail!("unsupported keyless external Driver model runtime version");
    }
    Ok(runtime)
}

/// Proof that one task admits a keyless model binding ([`admit_task`]). It
/// names the admitted task by its raw source digest, so
/// [`crate::execution::task::harbor::BoundHarborTask::bind_keyless_endpoint`] can refuse
/// an admission granted to a different member.
#[derive(Debug)]
pub struct KeylessAdmission {
    source_digest: crate::execution::task::ArtifactDigest,
}

impl KeylessAdmission {
    /// The admitted task's raw source digest.
    pub fn source_digest(&self) -> &crate::execution::task::ArtifactDigest {
        &self.source_digest
    }
}

/// Whether a key collides with the exclusive keyless model endpoint binding.
/// Other task environment keys, including private task values, remain permitted.
pub fn is_keyless_model_environment(name: &str) -> bool {
    name.eq_ignore_ascii_case("OPENAI_BASE_URL") || name.eq_ignore_ascii_case("OPENAI_API_KEY")
}

/// Refuses only names reserved by the keyless model route, without reading their values.
/// Other task environment keys, including private task values, remain permitted.
pub fn validate_keyless_environment<'a>(
    names: impl IntoIterator<Item = &'a str>,
) -> anyhow::Result<()> {
    if names.into_iter().any(is_keyless_model_environment) {
        anyhow::bail!("keyless model binding conflicts with the effective task environment");
    }
    Ok(())
}

/// Whether a task admits a keyless model binding: its declared environment
/// and agent networks are public, and it authors neither `OPENAI_BASE_URL`
/// nor `OPENAI_API_KEY` (either would collide with the bound URL or carry a
/// credential into the container).
pub fn admit_task(imported: &ImportedTask) -> anyhow::Result<KeylessAdmission> {
    let plan = imported.package.execution_plan();
    if !plan.environment().network().is_public() || !plan.agent().network().is_public() {
        anyhow::bail!(
            "keyless external Driver model binding requires the task's declared public network"
        );
    }
    if [plan.environment().env(), plan.agent().env()]
        .into_iter()
        .flat_map(|bindings| bindings.keys())
        .any(|name| is_keyless_model_environment(name))
    {
        anyhow::bail!(
            "keyless external Driver model binding conflicts with task-authored OpenAI environment"
        );
    }
    Ok(KeylessAdmission {
        source_digest: imported.package.source_digest(),
    })
}

/// Refuses when the selected task provider does not qualify the framed terminal
/// protocol. The caller supplies its own provider-qualified or descriptive
/// support fact; this owns only the shared refusal diagnostic.
pub fn require_terminal_protocol_support(supported: bool) -> anyhow::Result<()> {
    if !supported {
        anyhow::bail!("task provider does not support the terminal protocol");
    }
    Ok(())
}

/// Admits the initial keyless, single-step Separate terminal profile before effects.
/// This pure admission is not readiness or launch authority; execution must recheck its factory.
pub fn admit_terminal_task(
    trial: &crate::execution::contracts::resolved_trial::ResolvedTrial,
    prepared: &crate::execution::contracts::external_driver::PreparedExternalDriverCapability,
    factory: &crate::execution::task_runtime::EvalTaskFactory,
) -> anyhow::Result<KeylessAdmission> {
    use crate::execution::contracts::external_driver::{
        ExternalDriverError, externally_driven_driver_selection,
    };
    let imported = trial.imported();
    let package = &imported.package;
    require_terminal_protocol_support(factory.supports_agent_protocol())?;
    prepared.validate_for(package, trial)?;
    let selection = externally_driven_driver_selection(package)?;
    if trial.package().source_digest() != package.source_digest()
        || trial.package().native_graph() != Some(selection.plan)
    {
        return Err(ExternalDriverError::PreparationRejected.into());
    }
    validate_terminal_package_shape(imported)?;
    if prepared.keyless_endpoint().is_none() {
        anyhow::bail!("terminal protocol requires a keyless endpoint");
    }
    admit_task(imported)
}

/// Checks immutable terminal package shape before binding or provider effects.
/// This establishes neither keyless admission nor provider capability or launch authority.
pub fn validate_terminal_package_shape(imported: &ImportedTask) -> anyhow::Result<()> {
    use crate::execution::contracts::external_driver::{
        ExternalDriverError, externally_driven_driver_selection,
    };
    use crate::model::wire::external_driver::TERMINAL_V1_SELECTOR;
    let package = &imported.package;
    let selection = externally_driven_driver_selection(package)?;
    if selection.factory_selector.as_str() != TERMINAL_V1_SELECTOR {
        return Err(ExternalDriverError::PreparationRejected.into());
    }
    let plan = package.execution_plan();
    if !package.is_standard_directory()
        || plan.is_multi_step()
        || plan.steps().len() != 1
        || plan.verifier().mode() != crate::model::wire::verifier::VerifierMode::Separate
        || plan.compose().is_some()
        || plan
            .verifier()
            .definition()
            .is_some_and(|definition| definition.compose().is_some())
    {
        anyhow::bail!(
            "terminal protocol requires one standard task step and a non-Compose Separate verifier"
        );
    }
    Ok(())
}

fn parse_endpoint(base_url: String) -> anyhow::Result<KeylessExternalDriverEndpoint> {
    KeylessExternalDriverEndpoint::parse(base_url).map_err(|_| {
        anyhow::anyhow!(
            "keyless external Driver model URL must be HTTP(S) without credentials or query parameters"
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::contracts::external_driver::test_support::{
        TERMINAL_TASK, terminal_fixture,
    };
    use crate::execution::contracts::resolved_trial::ResolvedTrial;
    use std::rc::Rc;

    use crate::execution::contracts::external_driver::{
        NativeGraphExternalDriverFactory, TerminalV1ExternalDriverFactory,
    };

    use crate::execution::task_runtime::{EvalTaskFactory, test_support::FakeMechanism};

    #[test]
    fn terminal_admission_requires_actual_capability_exact_trial_and_keyless_binding() {
        let mechanism = FakeMechanism::new();
        let factory = EvalTaskFactory::new(Rc::new(mechanism.clone()));
        let (imported, trial) = terminal_fixture(TERMINAL_TASK, b"admitted-run");
        let endpoint =
            KeylessExternalDriverEndpoint::parse("http://keyless.example/v1".into()).unwrap();
        let prepare = |trial: &ResolvedTrial| {
            TerminalV1ExternalDriverFactory
                .prepare(trial.package(), trial)
                .unwrap()
                .with_keyless_endpoint(endpoint.clone())
        };
        let prepared = prepare(&trial);
        assert!(admit_terminal_task(&trial, &prepared, &factory).is_err());
        assert!(
            crate::execution::task::harbor::BoundHarborTask::bind_terminal_package(
                &trial,
                &prepared,
                &factory,
                crate::execution::task::source_identity::TaskSourceIdentity::from_package(
                    trial.imported(),
                    "terminal"
                ),
                None
            )
            .is_err()
        );
        mechanism.set_agent_protocol_support(true);
        let admitted = admit_terminal_task(&trial, &prepared, &factory).unwrap();
        assert_eq!(admitted.source_digest(), &imported.package.source_digest());
        let mut bound = crate::execution::task::harbor::BoundHarborTask::bind_terminal_package(
            &trial,
            &prepared,
            &factory,
            crate::execution::task::source_identity::TaskSourceIdentity::from_package(
                trial.imported(),
                "terminal",
            ),
            None,
        )
        .unwrap();
        assert_eq!(bound.imported(), Some(trial.imported()));
        assert_eq!(bound.inputs.installed_command(), ["/tools/driver.sh"]);
        assert_eq!(
            bound.inputs.endpoint(),
            &crate::execution::task::harbor::AgentEndpoint::KeylessUrl {
                base_url: endpoint.base_url().to_owned(),
            }
        );
        assert!(
            crate::execution::task::harbor::BoundHarborTask::bind_package(
                &imported, "terminal", None
            )
            .is_err()
        );
        let sandbox = serde_json::from_value(serde_json::json!({
            "extra_docker_compose": ["overlay.yaml"]
        }))
        .unwrap();
        assert!(
            bound
                .configure_compose(
                    &sandbox,
                    vec![crate::model::wire::task::topology::ComposeOverlay {
                        source: "overlay.yaml".into(),
                        bytes: b"services:\n  main:\n    image: alpine:3.20\n".to_vec(),
                    }]
                )
                .is_err()
        );
        assert!(bound.topology().is_none());
        let (_, foreign) = terminal_fixture(TERMINAL_TASK, b"foreign-run");
        assert!(admit_terminal_task(&foreign, &prepared, &factory).is_err());
        let unbound = TerminalV1ExternalDriverFactory
            .prepare(trial.package(), &trial)
            .unwrap();
        assert!(admit_terminal_task(&trial, &unbound, &factory).is_err());
        assert_eq!(
            (
                mechanism.creates(),
                mechanism.inspections(),
                mechanism.attachments()
            ),
            (0, 0, 0)
        );
    }

    #[test]
    fn terminal_binding_retains_source_metadata_without_storage_name_restrictions() {
        let mechanism = FakeMechanism::new();
        let factory = EvalTaskFactory::new(Rc::new(mechanism.clone()));
        let (imported, trial) = terminal_fixture(TERMINAL_TASK, b"admitted-run");
        let endpoint =
            KeylessExternalDriverEndpoint::parse("http://keyless.example/v1".into()).unwrap();
        let prepare = |trial: &ResolvedTrial| {
            TerminalV1ExternalDriverFactory
                .prepare(trial.package(), trial)
                .unwrap()
                .with_keyless_endpoint(endpoint.clone())
        };
        let prepared = prepare(&trial);

        mechanism.set_agent_protocol_support(true);
        for name in [
            "group/task".to_owned(),
            "../outside/\u{03bb}".to_owned(),
            "long".repeat(100),
        ] {
            let mut source =
                crate::execution::task::source_identity::TaskSourceIdentity::from_package(
                    &imported, &name,
                );
            source.ordinal = 7;
            source.dataset_name = "original-dataset".into();
            source.lock_sha256 = "1".repeat(64);
            source.selection_sha256 = "2".repeat(64);
            source.harbor_sha256 = "3".repeat(64);
            let bound = crate::execution::task::harbor::BoundHarborTask::bind_terminal_package(
                &trial,
                &prepared,
                &factory,
                source.clone(),
                None,
            )
            .unwrap();
            assert_eq!(
                crate::execution::task::source_identity::TaskSourceIdentity::from_manifest(
                    &bound.manifest
                ),
                source
            );
            bound
                .validate_terminal_binding(&trial, &prepared, &factory)
                .unwrap();
            for component in [0, 1] {
                let mut foreign = source.clone();
                if component == 0 {
                    foreign.source_digest = imported.package.identity_digest();
                } else {
                    foreign.normalized_package_digest = imported.package.source_digest();
                }
                assert!(!foreign.matches_imported(&imported));
                assert!(
                    crate::execution::task::harbor::BoundHarborTask::bind_terminal_package(
                        &trial, &prepared, &factory, foreign, None,
                    )
                    .is_err()
                );
            }
        }
        assert_eq!(
            (
                mechanism.creates(),
                mechanism.inspections(),
                mechanism.attachments()
            ),
            (0, 0, 0)
        );
    }

    #[test]
    fn terminal_preparation_retains_original_identity_without_driver_authority() {
        let (imported, _) = terminal_fixture(TERMINAL_TASK, b"preparation-only");
        for name in [
            "group/task".to_owned(),
            "../outside/\u{03bb}".to_owned(),
            "long".repeat(100),
        ] {
            let mut source =
                crate::execution::task::source_identity::TaskSourceIdentity::from_package(
                    &imported, &name,
                );
            source.ordinal = 7;
            source.dataset_name = "original-dataset".into();
            source.lock_sha256 = "1".repeat(64);
            source.selection_sha256 = "2".repeat(64);
            source.harbor_sha256 = "3".repeat(64);
            let bound = crate::execution::task::harbor::BoundHarborTask::bind_terminal_preparation(
                &imported,
                source.clone(),
                None,
            )
            .unwrap();
            assert_eq!(
                crate::execution::task::source_identity::TaskSourceIdentity::from_manifest(
                    &bound.manifest
                ),
                source
            );
            assert_eq!(bound.imported(), Some(&imported));
            assert_eq!(
                bound.inputs.endpoint(),
                &crate::execution::task::harbor::AgentEndpoint::CommandOnly
            );
            assert_eq!(
                bound.inputs.installed_command(),
                imported.package.agent_command()
            );
            assert!(
                crate::execution::task::harbor::BoundHarborTask::bind_package(
                    &imported, "terminal", None
                )
                .is_err()
            );
            for component in [0, 1] {
                let mut foreign = source.clone();
                if component == 0 {
                    foreign.source_digest = imported.package.identity_digest();
                } else {
                    foreign.normalized_package_digest = imported.package.source_digest();
                }
                assert!(!foreign.matches_imported(&imported));
                assert!(
                    crate::execution::task::harbor::BoundHarborTask::bind_terminal_preparation(
                        &imported, foreign, None,
                    )
                    .is_err()
                );
            }
        }
    }

    #[test]
    fn terminal_binding_rechecks_effective_inputs_without_provider_effects() {
        let mechanism = FakeMechanism::new();
        let factory = EvalTaskFactory::new(Rc::new(mechanism.clone()));
        let (imported, trial) = terminal_fixture(TERMINAL_TASK, b"admitted-run");
        let endpoint =
            KeylessExternalDriverEndpoint::parse("http://keyless.example/v1".into()).unwrap();
        let prepare = |trial: &ResolvedTrial| {
            TerminalV1ExternalDriverFactory
                .prepare(trial.package(), trial)
                .unwrap()
                .with_keyless_endpoint(endpoint.clone())
        };
        let prepared = prepare(&trial);
        assert!(admit_terminal_task(&trial, &prepared, &factory).is_err());
        assert!(
            crate::execution::task::harbor::BoundHarborTask::bind_terminal_package(
                &trial,
                &prepared,
                &factory,
                crate::execution::task::source_identity::TaskSourceIdentity::from_package(
                    trial.imported(),
                    "terminal"
                ),
                None
            )
            .is_err()
        );
        mechanism.set_agent_protocol_support(true);
        let admitted = admit_terminal_task(&trial, &prepared, &factory).unwrap();
        assert_eq!(admitted.source_digest(), &imported.package.source_digest());
        let mut bound = crate::execution::task::harbor::BoundHarborTask::bind_terminal_package(
            &trial,
            &prepared,
            &factory,
            crate::execution::task::source_identity::TaskSourceIdentity::from_package(
                trial.imported(),
                "terminal",
            ),
            None,
        )
        .unwrap();
        bound
            .validate_terminal_binding(&trial, &prepared, &factory)
            .unwrap();
        let overrides =
            std::collections::BTreeMap::from([("TASK_PRIVATE".into(), "private-canary".into())]);
        bound
            .resolve_environment_overrides(&overrides, &Default::default(), |_| None)
            .unwrap();
        bound
            .validate_terminal_binding(&trial, &prepared, &factory)
            .unwrap();
        for key in ["OPENAI_API_KEY", "openai_base_url"] {
            let overrides =
                std::collections::BTreeMap::from([(key.into(), "private-canary".into())]);
            bound
                .resolve_environment_overrides(&overrides, &Default::default(), |_| None)
                .unwrap();
            let error = bound
                .validate_terminal_binding(&trial, &prepared, &factory)
                .unwrap_err();
            assert!(!error.to_string().contains("private-canary"));
        }
        bound
            .resolve_environment_overrides(&Default::default(), &Default::default(), |_| None)
            .unwrap();
        bound
            .validate_terminal_binding(&trial, &prepared, &factory)
            .unwrap();
        bound.bind_command_only();
        assert!(
            bound
                .validate_terminal_binding(&trial, &prepared, &factory)
                .is_err()
        );
        assert_eq!(
            (
                mechanism.creates(),
                mechanism.inspections(),
                mechanism.attachments()
            ),
            (0, 0, 0)
        );
    }

    #[test]
    fn terminal_admission_refuses_shared_private_network_and_authored_openai_environment() {
        let mechanism = FakeMechanism::new();
        mechanism.set_agent_protocol_support(true);
        let factory = EvalTaskFactory::new(Rc::new(mechanism.clone()));
        let endpoint =
            KeylessExternalDriverEndpoint::parse("http://keyless.example/v1".into()).unwrap();
        for (case, source) in [
            TERMINAL_TASK.replace(
                "environment_mode = \"separate\"",
                "environment_mode = \"shared\"",
            ),
            TERMINAL_TASK.replacen("network = \"public\"", "network = \"no-network\"", 1),
            format!(
                "{TERMINAL_TASK}\n[environment.env]\nOPENAI_API_KEY = \"task-private-canary\"\n"
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let (_, trial) = terminal_fixture(&source, b"refused-run");
            let prepared = TerminalV1ExternalDriverFactory
                .prepare(trial.package(), &trial)
                .unwrap()
                .with_keyless_endpoint(endpoint.clone());
            let error = admit_terminal_task(&trial, &prepared, &factory)
                .expect_err(&format!("terminal refusal case {case} was admitted"));
            assert!(!error.to_string().contains("task-private-canary"));
        }
        // Harbor ignores this task extension rather than resolving or delivering it.
        let ignored =
            format!("{TERMINAL_TASK}\n[agent.env]\nOPENAI_API_KEY = \"ignored-canary\"\n");
        let (_, trial) = terminal_fixture(&ignored, b"ignored-task-extension");
        assert!(trial.package().execution_plan().agent().env().is_empty());
        let prepared = TerminalV1ExternalDriverFactory
            .prepare(trial.package(), &trial)
            .unwrap()
            .with_keyless_endpoint(endpoint);
        assert!(admit_terminal_task(&trial, &prepared, &factory).is_ok());
        assert_eq!(
            (
                mechanism.creates(),
                mechanism.inspections(),
                mechanism.attachments()
            ),
            (0, 0, 0)
        );
    }

    #[test]
    fn keyless_binding_refuses_credentials_without_echoing_input() {
        for document in [
            "version = 1\n[external_driver_binding]\nbase_url = 'http://example.invalid/v1'\napi_key = 'binding-private-canary'\n",
            "version = 1\n[external_driver_binding]\nbase_url = 'http://user:binding-private-canary@example.invalid/v1'\n",
            "version = 1\n[external_driver_binding]\nbase_url = 'http://example.invalid/v1?key=binding-private-canary'\n",
        ] {
            let error = match read_keyless_binding(document.as_bytes()) {
                Err(error) => error,
                Ok(_) => panic!("credential-bearing model bindings must be refused"),
            };
            assert!(!error.to_string().contains("binding-private-canary"));
        }
    }

    #[test]
    fn keyless_binding_requires_version_one() {
        let document = "[external_driver_binding]\nbase_url = 'http://example.invalid/v1'\n";
        assert!(read_keyless_binding(format!("version = 1\n{document}").as_bytes()).is_ok());
        assert!(read_keyless_binding(format!("version = 2\n{document}").as_bytes()).is_err());
    }

    /// A binding-level capture selector is refused as an unknown field: the
    /// run configuration does not own one either.
    #[test]
    fn keyless_binding_refuses_a_binding_level_capture_selector() {
        let bytes: &[u8] = b"version = 1\n[external_driver_binding]\nbase_url = \"http://keyless-model.example/v1\"\nsidecar_image = \"sha256:0000000000000000000000000000000000000000000000000000000000000000\"\n";
        // The endpoint type is deliberately not Debug (content-free
        // diagnostics), so the refusal unwraps by hand.
        let error = match read_keyless_binding(bytes) {
            Err(error) => error,
            Ok(_) => panic!("eval run must refuse a second capture selector"),
        };
        let diagnostic = format!("{error:#}");
        assert!(
            !diagnostic.contains("sha256:"),
            "the refusal never echoes the selector: {diagnostic}"
        );
    }

    #[test]
    fn terminal_protocol_support_refusal_keeps_its_exact_message() {
        assert!(require_terminal_protocol_support(true).is_ok());
        let error = require_terminal_protocol_support(false).unwrap_err();
        assert_eq!(
            format!("{error:#}"),
            "task provider does not support the terminal protocol"
        );
    }

    #[test]
    fn terminal_package_shape_refuses_an_unregistered_selector_with_the_shared_error() {
        let unknown = TERMINAL_TASK.replace(
            "external_driver_factory_id = \"terminal_v1\"",
            "external_driver_factory_id = \"unregistered\"",
        );
        let (imported, _) = terminal_fixture(&unknown, b"unknown-selector-shape");
        let error = validate_terminal_package_shape(&imported).unwrap_err();
        assert_eq!(
            format!("{error:#}"),
            "external driver preparation was rejected"
        );
    }
}
