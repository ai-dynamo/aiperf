// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Live Open Lab overlay admission onto the canonical ToolLoop trial lifecycle.
//! The captured recording is provenance, never an action source; replay-mode
//! descriptors refuse with a typed dataset error. Task and verifier bytes are
//! imported from the retained overlay snapshot, never reopened from the
//! caller's tree.

use std::num::{NonZeroU32, NonZeroU64};
use std::path::Path;

use aiperf_core::model::agent::spec::AgentProgram;
use aiperf_core::model::agent::spec::AgentSpec;
use aiperf_core::model::agent::spec::ToolCatalog;
use aiperf_core::model::agent::trajectory::AgentDefinitionDigest;
use sha2::{Digest, Sha256};

use crate::execution::openlab::{
    AcquiredOpenLabSuiteV1, OpenLabActionCapabilityV1, OpenLabCacheIsolationV1,
};
use crate::execution::task::run_config::{DatasetConfig, EvalRunConfig};
use crate::model::wire::openlab::{OpenLabLiveEnvironmentV1, OpenLabLiveToolV1};
use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};

use super::harbor::BoundHarborTask;
use crate::execution::task::source_identity::TaskSourceIdentity;

/// A pre-effect refusal of an Open Lab dataset binding.
#[derive(Debug, thiserror::Error)]
pub enum OpenlabDatasetError {
    /// Action encoders do not define ToolLoop behavior.
    #[error(
        "dataset.kind: openlab refuses authored action_encoder for task {0:?}: the native ToolLoop defines the action surface"
    )]
    ActionEncoder(String),
    /// Every canonical limit stop freezes and verifies.
    #[error(
        "dataset.kind: openlab requires on_budget_exhaustion = \"verify\" for task {0:?}; every limit stop verifies"
    )]
    BudgetExhaustion(String),
    /// Cache busting is not silently claimed by the replacement loop.
    #[error(
        "dataset.kind: openlab refuses cache_isolation: fixed_shape_first_message; use disabled"
    )]
    CacheIsolation,
    /// The immutable overlay retry ceiling would be exceeded.
    #[error("run.retry.max_trials exceeds overlay measurement.maximum_attempts ({0})")]
    Attempts(u8),
    /// Another binding or retained-source contract was not established.
    #[error("Open Lab dataset admission failed: {0}")]
    Binding(String),
}

/// Effect-free Open Lab tasks and the immutable logical-trial ceiling.
pub struct BoundOpenlabDataset {
    /// Bound task inputs, in the requested order.
    pub tasks: Vec<BoundHarborTask>,
    /// Default retry limit for the canonical suite scheduler.
    pub maximum_attempts: u8,
}

/// Immutable overlay limits; these may only narrow the operator's agent limits.
#[derive(Clone, Copy, Debug)]
pub struct OpenlabControls {
    /// The overlay's model-call ceiling.
    pub model_calls: u32,
    /// The overlay's per-command deadline ceiling (ns).
    pub command_timeout_ns: u64,
    /// The overlay's history byte ceiling.
    pub history_bytes: u32,
    /// The overlay's `bash` command byte ceiling, when it declares one.
    pub command_bytes: Option<u64>,
}

impl OpenlabControls {
    /// Narrows `spec` to these ceilings (a limit is only ever tightened),
    /// drops `bash` unless the overlay grants a shell, and rebinds the
    /// definition digest over the narrowed catalog.
    pub fn apply(self, spec: &mut AgentSpec) -> anyhow::Result<()> {
        spec.limits.model_calls =
            NonZeroU32::new(spec.limits.model_calls.get().min(self.model_calls))
                .ok_or_else(|| anyhow::anyhow!("Open Lab model-call ceiling must be positive"))?;
        spec.limits.command_timeout_ns = NonZeroU64::new(
            spec.limits
                .command_timeout_ns
                .get()
                .min(self.command_timeout_ns),
        )
        .ok_or_else(|| anyhow::anyhow!("Open Lab command deadline must be positive"))?;
        // The spec's history cap is optional (absent = unbounded); the Open Lab
        // ceiling still applies, tightened by any declared cap.
        spec.limits.history_bytes = Some(
            NonZeroU32::new(
                spec.limits
                    .history_bytes
                    .map_or(self.history_bytes, |cap| cap.get().min(self.history_bytes)),
            )
            .ok_or_else(|| anyhow::anyhow!("Open Lab history ceiling must be positive"))?,
        );
        let AgentProgram::ToolLoop(program) = &mut spec.program;
        let mut tools = program.tools.entries().to_vec();
        if let Some(maximum) = self.command_bytes {
            let bash = tools
                .iter_mut()
                .find(|tool| tool.name == "bash")
                .ok_or_else(|| {
                    anyhow::anyhow!("Open Lab shell capability needs the bash catalog tool")
                })?;
            let mut parameters: serde_json::Value = serde_json::from_slice(&bash.parameters)?;
            let command = parameters
                .get_mut("properties")
                .and_then(|properties| properties.get_mut("command"))
                .and_then(serde_json::Value::as_object_mut)
                .ok_or_else(|| anyhow::anyhow!("bash catalog has no command schema"))?;
            if command.get("type").and_then(serde_json::Value::as_str) != Some("string") {
                anyhow::bail!("bash catalog command schema must declare a string");
            }
            let preset_characters = command
                .get("maxLength")
                .and_then(serde_json::Value::as_u64)
                .filter(|maximum| *maximum > 0);
            // The optional runner keyword establishes byte authority before
            // dispatch. The preset declares no default character ceiling
            // (payloads travel by staged file handoff), so the character side
            // is narrowed only where the preset still declares one; the task's
            // authored byte cap binds either way.
            command.insert("x-aiperf-max-utf8-bytes".into(), maximum.into());
            if let Some(preset_characters) = preset_characters {
                command.insert("maxLength".into(), maximum.min(preset_characters).into());
            }
            bash.parameters = serde_json::to_vec(&parameters)?.into();
        } else {
            tools.retain(|tool| tool.name != "bash");
        }
        let digest_input: Vec<_> = tools
            .iter()
            .map(|tool| {
                let concurrency = match tool.concurrency {
                    aiperf_core::model::agent::spec::ToolConcurrency::Shared => "shared",
                    aiperf_core::model::agent::spec::ToolConcurrency::Exclusive => "exclusive",
                };
                (
                    &tool.name,
                    &tool.description,
                    tool.parameters.as_ref(),
                    concurrency,
                )
            })
            .collect();
        let definition = serde_json::to_vec(&(
            "aiperf.agent.openlab-toolloop/1",
            spec.definition_digest.as_str(),
            digest_input,
        ))?;
        spec.definition_digest =
            AgentDefinitionDigest::new(format!("{:x}", Sha256::digest(definition)))?;
        program.tools = ToolCatalog::new(tools)?;
        Ok(())
    }
}

/// Acquires and binds a selected live overlay, with no Docker or model effects.
/// All source acquisition is bounded and no-follow through the existing owner.
pub fn bind(
    config: &EvalRunConfig,
    base: &Path,
) -> Result<BoundOpenlabDataset, OpenlabDatasetError> {
    let binding = |error: String| OpenlabDatasetError::Binding(error);
    config
        .validate()
        .map_err(|error| binding(error.to_string()))?;
    let DatasetConfig::Openlab { overlay, tasks } = &config.dataset else {
        return Err(binding("expected dataset.kind: openlab".to_owned()));
    };
    let source = crate::source::import::acquire_source_tree(&base.join(overlay), "overlay.toml")
        .map_err(|error| binding(error.to_string()))?;
    let descriptor: toml::Value = toml::from_str(
        AcquiredOpenLabSuiteV1::descriptor(&source).map_err(|error| binding(error.to_string()))?,
    )
    .map_err(|_| binding("retained overlay descriptor is malformed TOML".to_owned()))?;
    // Inspect retained bytes before the strict DTO parser: Fail is not an
    // enum value, and a descriptor naming it gets a dataset-specific typed error.
    for id in tasks {
        let task = descriptor
            .get("tasks")
            .and_then(toml::Value::as_array)
            .into_iter()
            .flatten()
            .find(|value| value.get("id").and_then(toml::Value::as_str) == Some(id))
            .ok_or_else(|| binding(format!("unknown task {id:?}")))?;
        if task
            .get("environment")
            .and_then(|environment| environment.get("image_reference"))
            .and_then(toml::Value::as_str)
            .is_some_and(|reference| {
                crate::model::wire::image::validate_repository(reference).is_err()
            })
        {
            return Err(binding(format!(
                "task {id:?} environment.image_reference must include an explicit registry host and repository path (for example docker.io/library/alpine), without a tag or digest"
            )));
        }
        let live = task.get("live");
        if live.and_then(|value| value.get("action_encoder")).is_some() {
            return Err(OpenlabDatasetError::ActionEncoder(id.clone()));
        }
        if live
            .and_then(|value| value.get("on_budget_exhaustion"))
            .is_some_and(|value| value.as_str() != Some("verify"))
        {
            return Err(OpenlabDatasetError::BudgetExhaustion(id.clone()));
        }
    }
    let acquired = AcquiredOpenLabSuiteV1::from_source(source).map_err(|_| {
        binding("retained overlay descriptor or references failed strict validation".to_owned())
    })?;
    let measurement = &acquired.suite().measurement;
    let preflights = tasks
        .iter()
        .map(|id| {
            acquired
                .task(id)
                .ok_or_else(|| binding(format!("unknown task {id:?}")))?;
            acquired
                .preflight_task(id)
                .map_err(|error| binding(error.to_string()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if measurement.cache_isolation == OpenLabCacheIsolationV1::FixedShapeFirstMessage {
        return Err(OpenlabDatasetError::CacheIsolation);
    }
    if config
        .run
        .as_ref()
        .is_some_and(|run| run.retry.max_trials > u32::from(measurement.maximum_attempts))
    {
        return Err(OpenlabDatasetError::Attempts(measurement.maximum_attempts));
    }
    let root = tempfile::tempdir().map_err(|error| binding(error.to_string()))?;
    acquired
        .materialize_into(root.path())
        .map_err(|error| binding(error.to_string()))?;
    let overlay_identity = format!(
        "{:x}",
        Sha256::digest(acquired.source_digest().as_str().as_bytes())
    );
    let selection_identity = format!(
        "{:x}",
        Sha256::digest(
            serde_json::to_vec(&("aiperf.openlab.selection/1", &overlay_identity, tasks))
                .map_err(|error| binding(error.to_string()))?
        )
    );
    let mut bound_tasks = Vec::with_capacity(tasks.len());
    for (id, preflight) in tasks.iter().zip(preflights) {
        let task = acquired
            .task(id)
            .ok_or_else(|| binding(format!("unknown task {id:?}")))?;
        let source = HarborSource::local(root.path().join(&task.harbor_package).to_string_lossy())
            .map_err(|error| binding(error.to_string()))?;
        let imported = HarborImporter::new(&NativeSourceAcquirer)
            .import(&source)
            .map_err(|error| binding(error.to_string()))?;
        let plan = imported.package.execution_plan();
        if plan.compose().is_some()
            || plan
                .verifier()
                .definition()
                .is_some_and(|definition| definition.compose().is_some())
        {
            return Err(binding(format!(
                "task {id:?} uses Docker Compose; Open Lab requires one non-Compose package before registry, ledger, or external effects"
            )));
        }
        let expected_verifier = format!("{}/tests/test.sh", task.harbor_package);
        let verifier = task
            .verifier
            .as_ref()
            .ok_or_else(|| binding("missing verifier binding".to_owned()))?;
        if verifier.id != expected_verifier
            || verifier.path != expected_verifier
            || verifier.digest != imported.package.verifier()
        {
            return Err(binding(format!(
                "task {id:?} verifier id/path/digest does not match retained Harbor bytes"
            )));
        }
        if [
            plan.environment().network(),
            plan.agent().network(),
            plan.verifier().environment().network(),
            plan.verifier().phase().network(),
        ]
        .into_iter()
        .any(|network| !network.is_no_network())
        {
            return Err(binding(format!(
                "task {id:?} must keep the overlay's no-network policy in every phase"
            )));
        }
        let policy = task.live.unwrap_or_default();
        if policy.environment != OpenLabLiveEnvironmentV1::GuardedDocker
            || policy.tools != [OpenLabLiveToolV1::GeneralShellV1]
        {
            return Err(binding(
                "live overlay tasks require guarded_docker with general_shell_v1".to_owned(),
            ));
        }
        let action_policy = task
            .action_policy
            .as_ref()
            .ok_or_else(|| binding("missing action policy".to_owned()))?;
        let (command_bytes, command_timeout_ns) = match action_policy.capabilities.as_slice() {
            [] => (None, policy.command_timeout_ms * 1_000_000),
            [
                OpenLabActionCapabilityV1::GeneralShellV1 {
                    max_command_bytes,
                    max_timeout_ms,
                },
            ] => (
                Some(*max_command_bytes),
                policy.command_timeout_ms.min(*max_timeout_ms) * 1_000_000,
            ),
            _ => {
                return Err(binding(
                    "exactly one general_shell_v1 capability or no commands is supported"
                        .to_owned(),
                ));
            }
        };
        let ordinal = acquired
            .suite()
            .tasks
            .iter()
            .position(|candidate| candidate.id == *id)
            .ok_or_else(|| binding("selected task missing from captured descriptor".to_owned()))?
            as u32;
        let mut bound = BoundHarborTask::bind_imported(
            &imported,
            TaskSourceIdentity {
                name: id.clone(),
                ordinal,
                dataset_name: acquired.suite().id.clone(),
                lock_sha256: overlay_identity.clone(),
                selection_sha256: selection_identity.clone(),
                harbor_sha256: imported
                    .package
                    .calculated_harbor_sha256()
                    .map_err(|error| binding(error.to_string()))?,
                source_digest: imported.package.source_digest(),
                normalized_package_digest: imported.package.identity_digest(),
            },
        )
        .map_err(|error| binding(error.to_string()))?;
        bound.openlab_controls = Some(OpenlabControls {
            model_calls: policy.max_turns as u32,
            command_timeout_ns,
            history_bytes: policy.max_transcript_bytes as u32,
            command_bytes,
        });
        // The immutable overlay, not the retained Harbor recipe, selects the
        // agent image. Its dedicated owner permits prebuilt resolution but no
        // unproven Docker-ledger substitution.
        bound.set_openlab_image_pin(preflight.image);
        bound_tasks.push(bound);
    }
    Ok(BoundOpenlabDataset {
        tasks: bound_tasks,
        maximum_attempts: measurement.maximum_attempts,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn fixture() -> tempfile::TempDir {
        fn copy(source: &Path, dest: &Path) {
            std::fs::create_dir_all(dest).unwrap();
            for entry in std::fs::read_dir(source).unwrap() {
                let entry = entry.unwrap();
                let path = dest.join(entry.file_name());
                if entry.file_type().unwrap().is_dir() {
                    copy(&entry.path(), &path);
                } else {
                    std::fs::copy(entry.path(), path).unwrap();
                }
            }
        }
        let root = tempfile::tempdir().unwrap();
        copy(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("../aiperf/fixtures/openlab_overlay"),
            root.path(),
        );
        root
    }

    pub(crate) fn config(root: &Path, task: &str) -> EvalRunConfig {
        serde_json::from_value(serde_json::json!({
            "schema":"aiperf.eval/1",
            "dataset":{"kind":"openlab","overlay":root,"tasks":[task]},
            "endpoint_profiles":{"primary":{"urls":["http://127.0.0.1:1/v1"],"model":"test","streaming":true}},
            "agent":{"kind":"native","preset":"aiperf-shell-v1","limits":{"model_calls":4},
                     "sampling":{"temperature":0.0,"max_output_tokens":128}},
            "sandbox":{}
        })).unwrap()
    }

    pub(crate) fn edit_descriptor(root: &Path, edit: impl FnOnce(&mut toml::Value)) {
        let path = root.join("overlay.toml");
        let mut value: toml::Value =
            toml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        edit(&mut value);
        std::fs::write(path, toml::to_string(&value).unwrap()).unwrap();
    }

    pub(crate) fn live_fixture() -> (tempfile::TempDir, EvalRunConfig) {
        let root = fixture();
        edit_descriptor(root.path(), |value| {
            value["measurement"]["cache_isolation"] = toml::Value::String("disabled".into());
            value["measurement"]["first_message_prefix_digits"] = toml::Value::Integer(0);
        });
        let config = config(root.path(), "live-agent");
        (root, config)
    }

    #[test]
    fn typed_refusals_precede_task_import_and_external_effects() {
        let root = fixture();
        // An unknown mode value fails acquisition as an unknown mode:
        // the strict descriptor enum carries no variant for it and no
        // successor is named.
        edit_descriptor(root.path(), |value| {
            value["tasks"][0]["mode"] = toml::Value::String("deterministic_replay".into());
        });
        assert!(matches!(
            bind(&config(root.path(), "recorded-replay"), Path::new("/")),
            Err(OpenlabDatasetError::Binding(_))
        ));
        edit_descriptor(root.path(), |value| {
            value["tasks"][0]["mode"] = toml::Value::String("live_agent_evaluation".into());
        });
        assert!(matches!(
            bind(&config(root.path(), "live-agent"), Path::new("/")),
            Err(OpenlabDatasetError::CacheIsolation)
        ));
        edit_descriptor(root.path(), |value| {
            value["measurement"]["cache_isolation"] = toml::Value::String("disabled".into());
            value["measurement"]["first_message_prefix_digits"] = toml::Value::Integer(0);
            value["tasks"][1]["live"].as_table_mut().unwrap().insert(
                "action_encoder".into(),
                toml::Value::String("chat_tool_calls_v1".into()),
            );
        });
        assert!(matches!(
            bind(&config(root.path(), "live-agent"), Path::new("/")),
            Err(OpenlabDatasetError::ActionEncoder(_))
        ));
        edit_descriptor(root.path(), |value| {
            value["tasks"][1]["live"]
                .as_table_mut()
                .unwrap()
                .remove("action_encoder");
            value["tasks"][1]["live"].as_table_mut().unwrap().insert(
                "on_budget_exhaustion".into(),
                toml::Value::String("fail".into()),
            );
        });
        assert!(matches!(
            bind(&config(root.path(), "live-agent"), Path::new("/")),
            Err(OpenlabDatasetError::BudgetExhaustion(_))
        ));
    }

    #[test]
    fn retained_plain_harbor_binding_is_exact_and_retry_ceiling_is_enforced() {
        let root = fixture();
        edit_descriptor(root.path(), |value| {
            value["measurement"]["cache_isolation"] = toml::Value::String("disabled".into());
            value["measurement"]["first_message_prefix_digits"] = toml::Value::Integer(0);
        });
        let config = config(root.path(), "live-agent");
        let bound = bind(&config, Path::new("/")).unwrap();
        assert_eq!(bound.maximum_attempts, 1);
        assert_eq!(bound.tasks[0].manifest.name, "live-agent");
        assert_eq!(bound.tasks[0].manifest.workdir, "/testbed");
        assert!(
            bound.tasks[0]
                .inputs
                .environment_context()
                .unwrap()
                .join("Dockerfile")
                .is_file()
        );
        let original = bound.tasks[0].manifest.source_digest.clone();
        // The bound task owns its materialization, even if the authored tree changes.
        std::fs::write(
            root.path().join("tasks/live-agent/instruction.md"),
            "mutated source",
        )
        .unwrap();
        assert_eq!(bound.tasks[0].manifest.source_digest, original);
        let rebound = bind(&config, Path::new("/")).unwrap();
        assert_ne!(
            rebound.tasks[0].manifest.lock_sha256,
            bound.tasks[0].manifest.lock_sha256
        );
        let mut too_many = config;
        too_many.run = Some(Default::default());
        assert!(matches!(
            bind(&too_many, Path::new("/")),
            Err(OpenlabDatasetError::Attempts(1))
        ));
    }

    #[test]
    fn descriptor_image_pin_supersedes_harbor_build_and_prebuilt_images() {
        let root = fixture();
        edit_descriptor(root.path(), |value| {
            value["measurement"]["cache_isolation"] = toml::Value::String("disabled".into());
            value["measurement"]["first_message_prefix_digits"] = toml::Value::Integer(0);
        });
        let first_pin = format!("docker.io/library/alpine@sha256:{}", "a".repeat(64));
        let bound = bind(&config(root.path(), "live-agent"), Path::new("/")).unwrap();
        assert!(bound.tasks[0].inputs.prebuilt_image().is_none());
        assert!(bound.tasks[0].inputs.image_override().is_none());
        assert_eq!(bound.tasks[0].openlab_image_pin(), Some(first_pin.as_str()));

        let second_pin = format!("docker.io/library/alpine@sha256:{}", "b".repeat(64));
        edit_descriptor(root.path(), |value| {
            value["tasks"][1]["environment"]["image_digest"] =
                toml::Value::String(format!("sha256:{}", "b".repeat(64)));
        });
        let package_pin = format!("registry.example/harbor@sha256:{}", "c".repeat(64));
        let package_path = root.path().join("tasks/live-agent/task.toml");
        let package = std::fs::read_to_string(&package_path).unwrap();
        std::fs::write(
            package_path,
            package.replacen(
                "[environment]\n",
                &format!("[environment]\ndocker_image = \"{package_pin}\"\n"),
                1,
            ),
        )
        .unwrap();
        let bound = bind(&config(root.path(), "live-agent"), Path::new("/")).unwrap();
        assert_eq!(
            bound.tasks[0].inputs.prebuilt_image(),
            Some(package_pin.as_str())
        );
        assert_eq!(
            bound.tasks[0].openlab_image_pin(),
            Some(second_pin.as_str())
        );
    }

    #[test]
    fn compose_package_refusal_precedes_image_effects() {
        let (root, mut config) = live_fixture();
        // Harbor import admits Compose only with all-public networks (or a static
        // allowlist), so the fixture package must pass import to reach the Open Lab
        // agent-environment Compose guard instead of the earlier network refusal.
        let package_path = root.path().join("tasks/live-agent/task.toml");
        let package = std::fs::read_to_string(&package_path).unwrap();
        assert_eq!(package.matches("network = \"no-network\"").count(), 2);
        std::fs::write(
            package_path,
            package.replace("network = \"no-network\"", "network = \"public\""),
        )
        .unwrap();
        std::fs::write(
            root.path()
                .join("tasks/live-agent/environment/docker-compose.yaml"),
            "services:\n  main:\n    build: .\n",
        )
        .unwrap();
        let ledger = root.path().join("image-ledger.jsonl");
        let extra_compose = root.path().join("extra-compose.yaml");
        let sandbox = config.sandbox.as_mut().unwrap();
        sandbox.image_ledger = Some(ledger.clone());
        sandbox.extra_docker_compose = vec![extra_compose.clone()];

        let error = bind(&config, Path::new("/")).err().unwrap();
        assert!(matches!(&error, OpenlabDatasetError::Binding(_)));
        let message = error.to_string();
        assert!(message.contains("uses Docker Compose"), "{message}");
        assert!(
            message.contains("Open Lab requires one non-Compose package"),
            "{message}"
        );
        assert!(
            !message.contains("Compose tasks require all-public networks"),
            "{message}"
        );
        assert!(!ledger.exists());
        assert!(!extra_compose.exists());
    }

    #[test]
    fn separate_verifier_compose_refusal_precedes_image_effects() {
        let (root, mut config) = live_fixture();
        let package_path = root.path().join("tasks/live-agent/task.toml");
        let package = std::fs::read_to_string(&package_path).unwrap();
        std::fs::write(
            package_path,
            format!("{package}\n[verifier.environment]\nnetwork_mode = \"no-network\"\n"),
        )
        .unwrap();
        std::fs::write(
            root.path()
                .join("tasks/live-agent/tests/docker-compose.yaml"),
            "services:\n  checker:\n    image: alpine:3.20\n",
        )
        .unwrap();
        let ledger = root.path().join("image-ledger.jsonl");
        let extra_compose = root.path().join("extra-compose.yaml");
        let prepared_manifest = root.path().join("prepared-images.json");
        let docker_marker = root.path().join("docker-effect");
        let sandbox = config.sandbox.as_mut().unwrap();
        sandbox.image_ledger = Some(ledger.clone());
        sandbox.extra_docker_compose = vec![extra_compose.clone()];

        let error = bind(&config, Path::new("/")).err().unwrap();
        assert!(matches!(&error, OpenlabDatasetError::Binding(_)));
        assert!(error.to_string().contains("Docker Compose"));
        for effect in [ledger, extra_compose, prepared_manifest, docker_marker] {
            assert!(!effect.exists());
        }
    }

    #[test]
    fn unqualified_descriptor_image_reference_is_refused_before_task_import() {
        let (root, config) = live_fixture();
        edit_descriptor(root.path(), |value| {
            value["tasks"][1]["environment"]["image_reference"] =
                toml::Value::String("alpine".into());
        });
        let error = bind(&config, Path::new("/")).err().unwrap();
        assert!(error.to_string().contains("explicit registry host"));
    }

    #[test]
    fn malformed_descriptor_diagnostics_do_not_echo_authored_secret_lines() {
        let root = fixture();
        let canary = "synthetic-private-descriptor-canary";
        let path = root.path().join("overlay.toml");
        let mut bytes = std::fs::read_to_string(&path).unwrap();
        bytes.push_str(&format!("\ninvalid = \"{canary}\n"));
        std::fs::write(path, bytes).unwrap();
        let error = bind(&config(root.path(), "live-agent"), Path::new("/"))
            .err()
            .unwrap();
        assert!(!error.to_string().contains(canary));
        assert!(error.to_string().contains("malformed TOML"));
    }
}
