// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The pure authored-to-wire/private-input lowering and reconstruction adapter.
//!
//! The execution projection has two owners: `aiperf-eval-execution` owns
//! [`EvalRunExecutionFieldsV2`] and its nested DTOs as a deliberate **wire
//! projection**, and this crate owns `EvalRunConfig`, its authoring defaults
//! and its validation. This module is the seam between them, and it is pure:
//! no I/O, no source acquisition, no global credential lookup.
//!
//! [`lower`] splits one authored configuration into the wire projection and the
//! private values that must not cross the protocol;
//! [`reconstruct`] rebuilds the authored configuration from both. The pair is
//! lossless by construction: every authored field is destructured by name, so
//! adding one to the authored model fails compilation here until it is
//! explicitly mapped, and the `eval_execution_projection`
//! integration suite is the mechanical equivalence gate that proves it.
//!
//! # What travels privately
//!
//! The private inventory is closed, not heuristic, and mirrors the wire's
//! [`EvalRunPrivateInputRefV2`] vocabulary exactly:
//!
//! | Authored material | Why |
//! | --- | --- |
//! | `agent.env`, `verifier.env`, `task_environment` values | Literal values, by phase and variable name |
//! | `endpoint_profiles[*].extra` | An open JSON object with no proven secret-free field contract |
//! | `endpoint_profiles[*].urls` | A URL can carry userinfo and query or fragment text |
//! | `DatasetConfig::Git.repository` | A URL or path, taken whole rather than split |
//! | `dataset.repositories` | Its keys can be credential-bearing URLs |
//! | `agent.command` | Arbitrary argv is a concrete credential channel |
//!
//! Everything else is carried by the projection verbatim, including ordering,
//! absence-versus-default distinctions and numeric values, so reconstruction
//! restores the exact authored execution values rather than a sanitized view.

use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::model::wire::eval_run::request::{
    EvalRunAgentKindV2, EvalRunAgentPresetV2, EvalRunAgentV2, EvalRunBudgetV2, EvalRunCaptureV2,
    EvalRunConcurrencyV2, EvalRunDatasetV2, EvalRunDatasetVisibilityV2, EvalRunDelegationV2,
    EvalRunEndpointIdV2, EvalRunEndpointProfileV2, EvalRunExecutionFieldsV2,
    EvalRunExternalAgentProviderV2, EvalRunLimitsV2, EvalRunPoolSizeV2, EvalRunPrivateFieldV2,
    EvalRunPrivateInputRefV2, EvalRunPrivatePhaseV2, EvalRunRetryV2, EvalRunRunOrderV2,
    EvalRunRunSectionV2, EvalRunSamplingV2, EvalRunSandboxBackendV2, EvalRunSandboxV2,
    EvalRunSchemaV2, EvalRunTimeoutMultipliersV2, EvalRunTokenV2, EvalRunVerifierV2,
};
use crate::model::wire::image::HelperImageIdentity;
use crate::model::wire::image::RegistryImageIdentity;
use crate::model::wire::policy::{VerifierEgress, VerifyMode};
use aiperf_workloads::agent::api::environment::SecretValue;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::capture::run_config::{
    AgentConfig, AgentKind, AgentPreset, BudgetConfig, CaptureConfig, ConcurrencyConfig,
    DatasetConfig, DatasetVisibility, DelegationConfig, EndpointProfileConfig, EvalRunConfig,
    ExternalAgentProvider, ImagePublicationConfig, KubernetesSandboxConfig, LimitsConfig, PoolSize,
    RetryConfig, RunConfig, RunOrder, SamplingConfig, SandboxBackend, SandboxConfig,
    TimeoutMultipliers, VerifierConfig,
};

/// One authored value that travels out-of-band.
///
/// Each variant corresponds to exactly one
/// [`EvalRunPrivateInputRefV2`] variant, and carries the authored value whole:
/// no per-key selection, no masking and no reserialization.
///
/// The `Serialize`/`Deserialize` pair exists for the invocation-scoped private
/// handoff the CLI writes for its owned `--execute-eval-v2` child. It is deliberately **not** a
/// protocol document: nothing here
/// is ever encoded onto stdout, and the envelope that carries these values —
/// its byte and value bounds, its descriptor custody and its correspondence
/// check against the request's declared references — belongs to the CLI. The
/// representation is closed and explicitly tagged so a handoff can never be
/// read as a permissive blob.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum EvalRunPrivateValue {
    /// One phase-scoped environment value.
    Environment {
        /// The phase the value belongs to.
        phase: EvalRunPrivatePhaseV2,
        /// The environment variable name.
        name: String,
        /// The run-local endpoint profile a credential is bound to.
        ///
        /// `Some` exactly for [`EvalRunPrivatePhaseV2::Credential`]: two A/B
        /// profiles may name the same credential variable. The profile is
        /// named by the same opaque token the wire uses, never by its authored
        /// id.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        endpoint_profile_id: Option<EvalRunTokenV2>,
        /// The exact authored value.
        ///
        /// `None` only for a [`EvalRunPrivatePhaseV2::Credential`] slot: the
        /// authored model holds the variable *name* and never the resolved
        /// credential, and this pure adapter performs no credential lookup, so
        /// the CLI's resolution fills that slot before the handoff is written.
        /// A `None` in any other phase is refused rather than read as an empty
        /// value.
        value: Option<String>,
    },
    /// One endpoint profile's whole `extra` object, empty object included.
    EndpointExtra {
        /// The run-local endpoint profile id.
        endpoint_profile_id: EvalRunTokenV2,
        /// The exact authored object.
        value: Map<String, Value>,
    },
    /// One endpoint profile's whole ordered URL list.
    ProfileUrls {
        /// The run-local endpoint profile id.
        endpoint_profile_id: EvalRunTokenV2,
        /// The exact authored URLs, in authored order.
        urls: Vec<String>,
    },
    /// A `kind: git` dataset's whole repository string.
    GitRepository {
        /// The exact authored repository string.
        repository: String,
    },
    /// A Harbor dataset's whole repository mapping, keys included.
    DatasetRepositories {
        /// The exact authored mapping, in its deterministic key order.
        repositories: BTreeMap<String, PathBuf>,
    },
    /// An external agent's whole argv.
    AgentCommand {
        /// The exact authored argv, in authored order.
        command: Vec<String>,
    },
    /// An inline instruction task's whole authored prose.
    DatasetInstruction {
        /// The exact authored instruction text.
        instruction: String,
    },
    /// One endpoint profile's effective wire model id.
    ProfileModel {
        /// The run-local endpoint profile id.
        endpoint_profile_id: EvalRunTokenV2,
        /// The exact authored model id.
        model: String,
    },
    /// One endpoint profile's explicit provider request path.
    ProfilePath {
        /// The run-local endpoint profile id.
        endpoint_profile_id: EvalRunTokenV2,
        /// The exact authored path.
        path: String,
    },
    /// The task sandbox's explicit Docker image override.
    SandboxImage {
        /// The exact authored image reference.
        image: String,
    },
    /// One whole authored field named exactly by its private-field variant.
    Field {
        /// The authored field this value belongs to.
        field: EvalRunPrivateFieldV2,
        /// The exact authored value.
        value: EvalRunFieldValue,
    },
}

/// The exact authored value of one privately carried field.
///
/// Adjacently tagged rather than internally tagged: several variants are
/// newtypes over a plain string, which an internally tagged representation
/// cannot carry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "shape", content = "value", rename_all = "snake_case")]
pub enum EvalRunFieldValue {
    /// One authored string.
    Text(String),
    /// One authored path.
    Path(PathBuf),
    /// One ordered authored string list.
    Texts(Vec<String>),
    /// One ordered authored path list.
    Paths(Vec<PathBuf>),
    /// One immutable helper image identity.
    Helper(HelperImageIdentity),
    /// One immutable registry image identity.
    RegistryImage(RegistryImageIdentity),
    /// One optional immutable registry image identity.
    OptionalRegistryImage(Option<RegistryImageIdentity>),
}

/// The opaque wire spelling of an invocation's one admitted run root.
///
/// An eval invocation names exactly one run root, so its reference is a fixed
/// spelling rather than a minted value. It carries no path text, basename or
/// hash of the private location; the parent's invocation-local binding table
/// maps it to the location the parent selected. A fresh document lowering and
/// an explicit retained operation use this same spelling.
pub const RUN_DIR_TOKEN: &str = "run-dir";

/// One authored configuration split into its wire projection and its private
/// values.
#[derive(Clone, Debug, PartialEq)]
pub struct EvalRunProjection {
    /// The strict wire projection of every secret-free authored field.
    pub fields: EvalRunExecutionFieldsV2,
    /// The opaque token the wire uses for the admitted run root.
    pub run_dir: EvalRunTokenV2,
    /// The opaque token the wire uses for the authored relative-path base.
    pub base: EvalRunTokenV2,
    /// The CLI env-file variable names the wire intent carries; their values
    /// are runtime-only on the authored model and travel in `private`.
    pub task_environment: Vec<String>,
    /// The references the wire intent declares, in the order they were lowered.
    pub private_inputs: Vec<EvalRunPrivateInputRefV2>,
    /// Every authored value that must not cross the protocol, in the same
    /// order as the `private_inputs` references that declare them.
    pub private: Vec<EvalRunPrivateValue>,
}

/// A lowering or reconstruction that cannot be completed losslessly.
#[derive(Debug, thiserror::Error)]
pub enum EvalRunProjectionError {
    /// A declared reference has no value in the private handoff.
    #[error("the projection declares private input {what:?} with no value")]
    MissingPrivateValue {
        /// The reference's canonical identity.
        what: String,
    },
    /// The private handoff carries a value no reference declares.
    #[error("the private handoff carries unreferenced value {what:?}")]
    UnreferencedPrivateValue {
        /// The value's canonical identity.
        what: String,
    },
    /// The private handoff carries two values for one reference.
    #[error("the private handoff carries two values for {what:?}")]
    DuplicatePrivateValue {
        /// The reference's canonical identity.
        what: String,
    },
    /// The projection's declared references and its values disagree.
    #[error("the projection's private inputs and values are not in correspondence")]
    PrivateInputMismatch,
    /// An authored path is not representable as UTF-8 text.
    #[error("authored path {field:?} is not representable as UTF-8 and cannot cross the wire")]
    UnrepresentablePath {
        /// The offending authored field.
        field: &'static str,
    },
    /// An authored endpoint id is outside the wire's closed vocabulary.
    #[error("authored endpoint profile type {id:?} is not one of the admitted wire ids")]
    UnsupportedEndpointId {
        /// The offending authored endpoint id.
        id: String,
    },
}

/// The canonical identity of one private value, matching
/// `crate::model::wire::eval_run::request`'s reference identity.
fn value_key(value: &EvalRunPrivateValue) -> String {
    match value {
        EvalRunPrivateValue::Environment {
            phase,
            name,
            endpoint_profile_id,
            ..
        } => match endpoint_profile_id {
            Some(id) => format!("environment:{}:{}:{name}", phase.as_str(), id.as_str()),
            None => format!("environment:{}:{name}", phase.as_str()),
        },
        EvalRunPrivateValue::EndpointExtra {
            endpoint_profile_id,
            ..
        } => format!("endpoint_extra:{}", endpoint_profile_id.as_str()),
        EvalRunPrivateValue::ProfileUrls {
            endpoint_profile_id,
            ..
        } => format!("profile_urls:{}", endpoint_profile_id.as_str()),
        EvalRunPrivateValue::GitRepository { .. } => "git_repository".to_owned(),
        EvalRunPrivateValue::DatasetRepositories { .. } => "dataset_repositories".to_owned(),
        EvalRunPrivateValue::AgentCommand { .. } => "agent_command".to_owned(),
        EvalRunPrivateValue::DatasetInstruction { .. } => "dataset_instruction".to_owned(),
        EvalRunPrivateValue::ProfileModel {
            endpoint_profile_id,
            ..
        } => format!("profile_model:{}", endpoint_profile_id.as_str()),
        EvalRunPrivateValue::ProfilePath {
            endpoint_profile_id,
            ..
        } => format!("profile_path:{}", endpoint_profile_id.as_str()),
        EvalRunPrivateValue::SandboxImage { .. } => "sandbox_image".to_owned(),
        EvalRunPrivateValue::Field { field, .. } => format!("field:{}", field.as_str()),
    }
}

/// The canonical identity of one declared reference.
fn reference_key(reference: &EvalRunPrivateInputRefV2) -> String {
    match reference {
        EvalRunPrivateInputRefV2::Environment {
            phase,
            name,
            endpoint_profile_id,
        } => match endpoint_profile_id {
            Some(id) => format!("environment:{}:{}:{name}", phase.as_str(), id.as_str()),
            None => format!("environment:{}:{name}", phase.as_str()),
        },
        EvalRunPrivateInputRefV2::EndpointExtra {
            endpoint_profile_id,
        } => format!("endpoint_extra:{}", endpoint_profile_id.as_str()),
        EvalRunPrivateInputRefV2::ProfileUrls {
            endpoint_profile_id,
        } => format!("profile_urls:{}", endpoint_profile_id.as_str()),
        EvalRunPrivateInputRefV2::GitRepository => "git_repository".to_owned(),
        EvalRunPrivateInputRefV2::DatasetRepositories => "dataset_repositories".to_owned(),
        EvalRunPrivateInputRefV2::AgentCommand => "agent_command".to_owned(),
        EvalRunPrivateInputRefV2::DatasetInstruction => "dataset_instruction".to_owned(),
        EvalRunPrivateInputRefV2::ProfileModel {
            endpoint_profile_id,
        } => format!("profile_model:{}", endpoint_profile_id.as_str()),
        EvalRunPrivateInputRefV2::ProfilePath {
            endpoint_profile_id,
        } => format!("profile_path:{}", endpoint_profile_id.as_str()),
        EvalRunPrivateInputRefV2::SandboxImage => "sandbox_image".to_owned(),
        EvalRunPrivateInputRefV2::Field { field } => format!("field:{}", field.as_str()),
        EvalRunPrivateInputRefV2::AuthoredDocument { sha256 } => {
            format!("authored_document:{sha256}")
        }
    }
}

/// Split one authored configuration into its wire projection and its private
/// values.
///
/// Every authored struct is destructured without `..` and every enum variant is
/// matched without a wildcard arm, so an added authored field or variant fails
/// compilation here until it is explicitly mapped.
///
/// # Errors
///
/// [`EvalRunProjectionError::UnrepresentablePath`] when an authored path is not
/// representable as UTF-8: the wire carries paths as text, so such a path is
/// refused rather than silently rewritten with replacement characters.
pub fn lower(
    config: &EvalRunConfig,
    run_dir: &std::path::Path,
    base: &std::path::Path,
) -> Result<EvalRunProjection, EvalRunProjectionError> {
    let EvalRunConfig {
        schema,
        dataset,
        endpoint_profiles,
        agent,
        verifier,
        task_environment,
        sandbox,
        run,
        capture,
    } = config;

    let mut private = Vec::new();
    let mut refs = Vec::new();

    // The run root and the authored relative-path base are free-form paths, so
    // the wire carries fresh opaque tokens and the handoff the exact strings.
    let run_dir_token = EvalRunTokenV2::new(RUN_DIR_TOKEN)
        .map_err(|_| EvalRunProjectionError::UnrepresentablePath { field: "run_dir" })?;
    let base_token = EvalRunTokenV2::new("base")
        .map_err(|_| EvalRunProjectionError::UnrepresentablePath { field: "base" })?;
    for (field, path) in [
        (EvalRunPrivateFieldV2::RunDir, run_dir),
        (EvalRunPrivateFieldV2::Base, base),
    ] {
        refs.push(EvalRunPrivateInputRefV2::Field { field });
        private.push(EvalRunPrivateValue::Field {
            field,
            value: EvalRunFieldValue::Path(PathBuf::from(try_path_string(
                match field {
                    EvalRunPrivateFieldV2::RunDir => "run_dir",
                    _ => "base",
                },
                path,
            )?)),
        });
    }

    // The CLI env-file values are runtime-only on the authored model; the
    // projection carries their names and the handoff their values.
    let mut task_names: Vec<String> = task_environment.keys().cloned().collect();
    task_names.sort();
    for name in &task_names {
        let value = task_environment
            .get(name)
            .map(SecretValue::exposed)
            .unwrap_or_default()
            .to_owned();
        refs.push(EvalRunPrivateInputRefV2::Environment {
            phase: EvalRunPrivatePhaseV2::Task,
            name: name.clone(),
            endpoint_profile_id: None,
        });
        private.push(EvalRunPrivateValue::Environment {
            phase: EvalRunPrivatePhaseV2::Task,
            name: name.clone(),
            endpoint_profile_id: None,
            value: Some(value),
        });
    }

    let agent_fields = lower_agent(agent, &mut refs, &mut private)?;
    let verifier_fields = lower_verifier(verifier, &mut refs, &mut private);
    let endpoint_fields = lower_endpoint_profiles(endpoint_profiles, &mut refs, &mut private)?;
    let dataset_fields = lower_dataset(dataset, &mut refs, &mut private)?;
    let sandbox_fields = match sandbox {
        Some(sandbox) => Some(lower_sandbox(sandbox, &mut refs, &mut private)?),
        None => None,
    };
    let capture_fields = capture.as_ref().map(lower_capture);

    let fields = EvalRunExecutionFieldsV2 {
        schema: lower_schema(schema),
        dataset: dataset_fields,
        endpoint_profiles: endpoint_fields,
        agent: agent_fields,
        verifier: verifier_fields,
        sandbox: sandbox_fields,
        run: run.as_ref().map(lower_run),
        capture: capture_fields,
    };
    Ok(EvalRunProjection {
        fields,
        run_dir: run_dir_token,
        base: base_token,
        task_environment: task_names,
        private_inputs: refs,
        private,
    })
}

/// Push one whole-field private binding.
fn push_field(
    refs: &mut Vec<EvalRunPrivateInputRefV2>,
    private: &mut Vec<EvalRunPrivateValue>,
    field: EvalRunPrivateFieldV2,
    value: EvalRunFieldValue,
) {
    refs.push(EvalRunPrivateInputRefV2::Field { field });
    private.push(EvalRunPrivateValue::Field { field, value });
}

/// The authored schema tag's closed wire spelling.
fn lower_schema(schema: &str) -> EvalRunSchemaV2 {
    // The authored validator refuses any other tag before lowering, so an
    // unknown tag cannot reach here; `V2` is the widened superset.
    if schema == crate::capture::run_config::EVAL_SCHEMA_ID {
        EvalRunSchemaV2::V1
    } else {
        EvalRunSchemaV2::V2
    }
}

/// Lower the dataset selection.
fn lower_dataset(
    dataset: &DatasetConfig,
    refs: &mut Vec<EvalRunPrivateInputRefV2>,
    private: &mut Vec<EvalRunPrivateValue>,
) -> Result<EvalRunDatasetV2, EvalRunProjectionError> {
    Ok(match dataset {
        DatasetConfig::Local { path } => {
            push_field(
                refs,
                private,
                EvalRunPrivateFieldV2::DatasetPath,
                EvalRunFieldValue::Path(path.clone()),
            );
            EvalRunDatasetV2::Local
        }
        DatasetConfig::Git {
            repository,
            revision,
            path,
        } => {
            refs.push(EvalRunPrivateInputRefV2::GitRepository);
            private.push(EvalRunPrivateValue::GitRepository {
                repository: repository.clone(),
            });
            push_field(
                refs,
                private,
                EvalRunPrivateFieldV2::DatasetGitRevision,
                EvalRunFieldValue::Text(revision.clone()),
            );
            push_field(
                refs,
                private,
                EvalRunPrivateFieldV2::DatasetGitPath,
                EvalRunFieldValue::Text(path.clone()),
            );
            EvalRunDatasetV2::Git
        }
        DatasetConfig::Instruction { instruction } => {
            refs.push(EvalRunPrivateInputRefV2::DatasetInstruction);
            private.push(EvalRunPrivateValue::DatasetInstruction {
                instruction: instruction.clone(),
            });
            EvalRunDatasetV2::Instruction
        }
        DatasetConfig::Openlab { overlay, tasks } => {
            push_field(
                refs,
                private,
                EvalRunPrivateFieldV2::DatasetOpenlabOverlay,
                EvalRunFieldValue::Path(overlay.clone()),
            );
            EvalRunDatasetV2::Openlab {
                tasks: lower_task_tokens(tasks, refs, private)?,
            }
        }
        DatasetConfig::Harbor {
            lock,
            repositories,
            fetch,
            max_source_bytes,
            max_source_entries,
            visibility,
            tasks,
            selected_ordinals,
        } => {
            push_field(
                refs,
                private,
                EvalRunPrivateFieldV2::DatasetHarborLock,
                EvalRunFieldValue::Path(lock.clone()),
            );
            // The authored mapping's keys can be credential-bearing URLs, so
            // the whole mapping travels privately; the reference's presence
            // records that one was authored.
            if !repositories.is_empty() {
                refs.push(EvalRunPrivateInputRefV2::DatasetRepositories);
                private.push(EvalRunPrivateValue::DatasetRepositories {
                    repositories: repositories.clone(),
                });
            }
            EvalRunDatasetV2::Harbor {
                fetch: *fetch,
                max_source_bytes: *max_source_bytes,
                max_source_entries: *max_source_entries,
                visibility: match visibility {
                    DatasetVisibility::Private => EvalRunDatasetVisibilityV2::Private,
                    DatasetVisibility::Public => EvalRunDatasetVisibilityV2::Public,
                },
                tasks: lower_task_tokens(tasks, refs, private)?,
                selected_ordinals: selected_ordinals.clone(),
            }
        }
    })
}

/// Mint one opaque token per authored task id, carrying the ids privately in
/// authored order.
fn lower_task_tokens(
    tasks: &[String],
    refs: &mut Vec<EvalRunPrivateInputRefV2>,
    private: &mut Vec<EvalRunPrivateValue>,
) -> Result<Vec<EvalRunTokenV2>, EvalRunProjectionError> {
    let mut tokens = Vec::with_capacity(tasks.len());
    for index in 0..tasks.len() {
        tokens.push(
            EvalRunTokenV2::new(format!("task-{index:04}")).map_err(|_| {
                EvalRunProjectionError::UnrepresentablePath {
                    field: "dataset.tasks",
                }
            })?,
        );
    }
    push_field(
        refs,
        private,
        EvalRunPrivateFieldV2::DatasetTasks,
        EvalRunFieldValue::Texts(tasks.to_vec()),
    );
    Ok(tokens)
}

/// Lower the endpoint profiles, in stable key order.
fn lower_endpoint_profiles(
    profiles: &BTreeMap<String, EndpointProfileConfig>,
    refs: &mut Vec<EvalRunPrivateInputRefV2>,
    private: &mut Vec<EvalRunPrivateValue>,
) -> Result<BTreeMap<EvalRunTokenV2, EvalRunEndpointProfileV2>, EvalRunProjectionError> {
    // The authored ids are free-form text, so the wire keys are fresh opaque
    // tokens and the ids travel privately in the same order.
    let mut authored_ids = Vec::with_capacity(profiles.len());
    let mut lowered = BTreeMap::new();
    for (index, (id, profile)) in profiles.iter().enumerate() {
        authored_ids.push(id.clone());
        let token = EvalRunTokenV2::new(format!("profile-{index:04}")).map_err(|_| {
            EvalRunProjectionError::UnrepresentablePath {
                field: "endpoint_profiles",
            }
        })?;
        let EndpointProfileConfig {
            endpoint_id,
            urls,
            model,
            streaming,
            use_legacy_max_tokens,
            api_key_env,
            auth_type,
            bearer_token_env,
            headers_env,
            path,
            extra,
            concurrency,
        } = profile;
        for name in credential_names(api_key_env, bearer_token_env, headers_env) {
            refs.push(EvalRunPrivateInputRefV2::Environment {
                phase: EvalRunPrivatePhaseV2::Credential,
                name: name.clone(),
                endpoint_profile_id: Some(token.clone()),
            });
            private.push(EvalRunPrivateValue::Environment {
                phase: EvalRunPrivatePhaseV2::Credential,
                name,
                endpoint_profile_id: Some(token.clone()),
                value: None,
            });
        }
        refs.push(EvalRunPrivateInputRefV2::ProfileUrls {
            endpoint_profile_id: token.clone(),
        });
        private.push(EvalRunPrivateValue::ProfileUrls {
            endpoint_profile_id: token.clone(),
            urls: urls.clone(),
        });
        refs.push(EvalRunPrivateInputRefV2::ProfileModel {
            endpoint_profile_id: token.clone(),
        });
        private.push(EvalRunPrivateValue::ProfileModel {
            endpoint_profile_id: token.clone(),
            model: model.clone(),
        });
        if let Some(path) = path {
            refs.push(EvalRunPrivateInputRefV2::ProfilePath {
                endpoint_profile_id: token.clone(),
            });
            private.push(EvalRunPrivateValue::ProfilePath {
                endpoint_profile_id: token.clone(),
                path: path.clone(),
            });
        }
        if let Some(extra) = extra {
            refs.push(EvalRunPrivateInputRefV2::EndpointExtra {
                endpoint_profile_id: token.clone(),
            });
            private.push(EvalRunPrivateValue::EndpointExtra {
                endpoint_profile_id: token.clone(),
                value: extra.clone(),
            });
        }
        lowered.insert(
            token,
            EvalRunEndpointProfileV2 {
                endpoint_id: EvalRunEndpointIdV2::parse(endpoint_id).ok_or_else(|| {
                    EvalRunProjectionError::UnsupportedEndpointId {
                        id: endpoint_id.clone(),
                    }
                })?,
                streaming: *streaming,
                use_legacy_max_tokens: *use_legacy_max_tokens,
                api_key_env: api_key_env.clone(),
                auth_type: *auth_type,
                bearer_token_env: bearer_token_env.clone(),
                headers_env: headers_env.clone(),
                concurrency: *concurrency,
            },
        );
    }
    push_field(
        refs,
        private,
        EvalRunPrivateFieldV2::ProfileIds,
        EvalRunFieldValue::Texts(authored_ids),
    );
    Ok(lowered)
}

/// The credential variable names one profile names, in a stable order.
fn credential_names(
    api_key_env: &Option<String>,
    bearer_token_env: &Option<String>,
    headers_env: &BTreeMap<String, String>,
) -> Vec<String> {
    let mut names = Vec::new();
    if let Some(name) = api_key_env {
        names.push(name.clone());
    }
    if let Some(name) = bearer_token_env {
        names.push(name.clone());
    }
    names.extend(headers_env.values().cloned());
    names
}

/// Lower the agent selection.
fn lower_agent(
    agent: &AgentConfig,
    refs: &mut Vec<EvalRunPrivateInputRefV2>,
    private: &mut Vec<EvalRunPrivateValue>,
) -> Result<EvalRunAgentV2, EvalRunProjectionError> {
    let AgentConfig {
        env,
        kind,
        preset,
        limits,
        sampling,
        delegation,
        command,
        model_binding,
        provider,
        version,
    } = agent;
    let mut env_names: Vec<String> = env.keys().cloned().collect();
    env_names.sort();
    for name in &env_names {
        refs.push(EvalRunPrivateInputRefV2::Environment {
            phase: EvalRunPrivatePhaseV2::Agent,
            name: name.clone(),
            endpoint_profile_id: None,
        });
        private.push(EvalRunPrivateValue::Environment {
            phase: EvalRunPrivatePhaseV2::Agent,
            name: name.clone(),
            endpoint_profile_id: None,
            value: Some(env.get(name).cloned().unwrap_or_default()),
        });
    }
    if let Some(command) = command {
        refs.push(EvalRunPrivateInputRefV2::AgentCommand);
        private.push(EvalRunPrivateValue::AgentCommand {
            command: command.clone(),
        });
    }
    if let Some(binding) = model_binding {
        push_field(
            refs,
            private,
            EvalRunPrivateFieldV2::AgentModelBinding,
            EvalRunFieldValue::Path(binding.clone()),
        );
    }
    if let Some(version) = version {
        push_field(
            refs,
            private,
            EvalRunPrivateFieldV2::AgentVersion,
            EvalRunFieldValue::Text(version.clone()),
        );
    }
    Ok(EvalRunAgentV2 {
        env: env_names,
        kind: match kind {
            AgentKind::Native => EvalRunAgentKindV2::Native,
            AgentKind::External => EvalRunAgentKindV2::External,
        },
        preset: preset.as_ref().map(|preset| match preset {
            AgentPreset::Echo => EvalRunAgentPresetV2::Echo,
            AgentPreset::AiperfShellV1 => EvalRunAgentPresetV2::AiperfShellV1,
            AgentPreset::AiperfShellEditorV1 => EvalRunAgentPresetV2::AiperfShellEditorV1,
        }),
        limits: lower_limits(limits),
        sampling: sampling.as_ref().map(lower_sampling),
        delegation: delegation.as_ref().map(lower_delegation),
        has_version: version.is_some(),
        provider: provider.map(|provider| match provider {
            ExternalAgentProvider::Codex => EvalRunExternalAgentProviderV2::Codex,
            ExternalAgentProvider::ClaudeCode => EvalRunExternalAgentProviderV2::ClaudeCode,
            ExternalAgentProvider::Pi => EvalRunExternalAgentProviderV2::Pi,
        }),
    })
}

/// Lower the limits section.
fn lower_limits(limits: &LimitsConfig) -> EvalRunLimitsV2 {
    let LimitsConfig {
        model_calls,
        wall_time_seconds,
        command_timeout_seconds,
        context_tokens,
        enable_summarize,
        proactive_summarization_threshold,
        response_allocation_bytes,
        max_parallel_tool_calls,
    } = limits;
    EvalRunLimitsV2 {
        model_calls: *model_calls,
        wall_time_seconds: *wall_time_seconds,
        command_timeout_seconds: *command_timeout_seconds,
        context_tokens: *context_tokens,
        enable_summarize: *enable_summarize,
        proactive_summarization_threshold: *proactive_summarization_threshold,
        response_allocation_bytes: *response_allocation_bytes,
        max_parallel_tool_calls: *max_parallel_tool_calls,
    }
}

/// Lower the sampling section, preserving an authored null.
fn lower_sampling(sampling: &SamplingConfig) -> EvalRunSamplingV2 {
    let SamplingConfig {
        temperature,
        max_output_tokens,
    } = sampling;
    EvalRunSamplingV2 {
        temperature: *temperature,
        max_output_tokens: *max_output_tokens,
    }
}

/// Lower the delegation section.
fn lower_delegation(delegation: &DelegationConfig) -> EvalRunDelegationV2 {
    let DelegationConfig {
        max_depth,
        max_live,
        max_total,
        child_model_calls,
    } = delegation;
    EvalRunDelegationV2 {
        max_depth: *max_depth,
        max_live: *max_live,
        max_total: *max_total,
        child_model_calls: *child_model_calls,
    }
}

/// Lower the run-level verifier settings.
fn lower_verifier(
    verifier: &VerifierConfig,
    refs: &mut Vec<EvalRunPrivateInputRefV2>,
    private: &mut Vec<EvalRunPrivateValue>,
) -> EvalRunVerifierV2 {
    let VerifierConfig { env } = verifier;
    let mut env_names: Vec<String> = env.keys().cloned().collect();
    env_names.sort();
    for name in &env_names {
        refs.push(EvalRunPrivateInputRefV2::Environment {
            phase: EvalRunPrivatePhaseV2::Verifier,
            name: name.clone(),
            endpoint_profile_id: None,
        });
        private.push(EvalRunPrivateValue::Environment {
            phase: EvalRunPrivatePhaseV2::Verifier,
            name: name.clone(),
            endpoint_profile_id: None,
            value: Some(env.get(name).cloned().unwrap_or_default()),
        });
    }
    EvalRunVerifierV2 { env: env_names }
}

/// Lower the sandbox section.
fn lower_sandbox(
    sandbox: &SandboxConfig,
    refs: &mut Vec<EvalRunPrivateInputRefV2>,
    private: &mut Vec<EvalRunPrivateValue>,
) -> Result<EvalRunSandboxV2, EvalRunProjectionError> {
    let SandboxConfig {
        extra_docker_compose,
        force_build,
        image,
        workdir,
        kubernetes,
        backend,
        verify,
        verifier_egress,
        image_ledger,
        source_cache,
        offline_images,
    } = sandbox;
    if let Some(image) = image {
        refs.push(EvalRunPrivateInputRefV2::SandboxImage);
        private.push(EvalRunPrivateValue::SandboxImage {
            image: image.clone(),
        });
    }
    if !extra_docker_compose.is_empty() {
        push_field(
            refs,
            private,
            EvalRunPrivateFieldV2::SandboxExtraDockerCompose,
            EvalRunFieldValue::Paths(extra_docker_compose.clone()),
        );
    }
    if let Some(workdir) = workdir {
        push_field(
            refs,
            private,
            EvalRunPrivateFieldV2::SandboxWorkdir,
            EvalRunFieldValue::Text(workdir.clone()),
        );
    }
    if let Some(ledger) = image_ledger {
        push_field(
            refs,
            private,
            EvalRunPrivateFieldV2::SandboxImageLedger,
            EvalRunFieldValue::Path(ledger.clone()),
        );
    }
    if let Some(cache) = source_cache {
        push_field(
            refs,
            private,
            EvalRunPrivateFieldV2::SandboxSourceCache,
            EvalRunFieldValue::Path(cache.clone()),
        );
    }
    if let Some(kubernetes) = kubernetes {
        let KubernetesSandboxConfig {
            context,
            namespace,
            helper,
            prepared_images,
            image_pull_secrets,
            dind_image,
            image_publication,
        } = kubernetes;
        push_field(
            refs,
            private,
            EvalRunPrivateFieldV2::KubernetesContext,
            EvalRunFieldValue::Text(context.clone()),
        );
        push_field(
            refs,
            private,
            EvalRunPrivateFieldV2::KubernetesNamespace,
            EvalRunFieldValue::Text(namespace.clone()),
        );
        push_field(
            refs,
            private,
            EvalRunPrivateFieldV2::KubernetesPreparedImages,
            EvalRunFieldValue::Path(prepared_images.clone()),
        );
        push_field(
            refs,
            private,
            EvalRunPrivateFieldV2::KubernetesHelper,
            EvalRunFieldValue::Helper(helper.clone()),
        );
        if !image_pull_secrets.is_empty() {
            push_field(
                refs,
                private,
                EvalRunPrivateFieldV2::KubernetesImagePullSecrets,
                EvalRunFieldValue::Texts(image_pull_secrets.clone()),
            );
        }
        if dind_image.is_some() {
            push_field(
                refs,
                private,
                EvalRunPrivateFieldV2::KubernetesDindImage,
                EvalRunFieldValue::OptionalRegistryImage(dind_image.clone()),
            );
        }
        if let Some(publication) = image_publication {
            push_field(
                refs,
                private,
                EvalRunPrivateFieldV2::KubernetesImagePublicationRepository,
                EvalRunFieldValue::Text(publication.repository.clone()),
            );
            push_field(
                refs,
                private,
                EvalRunPrivateFieldV2::KubernetesImagePublicationCredentials,
                EvalRunFieldValue::Path(publication.credentials.clone()),
            );
        }
    }
    Ok(EvalRunSandboxV2 {
        force_build: *force_build,
        kubernetes: kubernetes.is_some(),
        backend: match backend {
            SandboxBackend::Auto => EvalRunSandboxBackendV2::Auto,
            SandboxBackend::Docker => EvalRunSandboxBackendV2::Docker,
            SandboxBackend::Kubernetes => EvalRunSandboxBackendV2::Kubernetes,
        },
        verify: match verify {
            VerifyMode::Authored => VerifyMode::Authored,
            VerifyMode::Fresh => VerifyMode::Fresh,
            VerifyMode::InPlace => VerifyMode::InPlace,
        },
        verifier_egress: match verifier_egress {
            VerifierEgress::Authored => VerifierEgress::Authored,
            VerifierEgress::None => VerifierEgress::None,
            VerifierEgress::OfflinePrewarmed => VerifierEgress::OfflinePrewarmed,
        },
        offline_images: *offline_images,
    })
}

/// Lower the suite section.
fn lower_run(run: &RunConfig) -> EvalRunRunSectionV2 {
    let RunConfig {
        repetitions,
        order,
        seed,
        retry,
        concurrency,
        budgets,
        timeout_multipliers,
    } = run;
    EvalRunRunSectionV2 {
        repetitions: *repetitions,
        order: match order {
            RunOrder::Interleaved => EvalRunRunOrderV2::Interleaved,
        },
        seed: *seed,
        retry: lower_retry(retry),
        concurrency: lower_concurrency(concurrency),
        budgets: budgets.as_ref().map(lower_budget),
        timeout_multipliers: timeout_multipliers.as_ref().map(lower_timeouts),
    }
}

/// Lower the retry policy.
fn lower_retry(retry: &RetryConfig) -> EvalRunRetryV2 {
    let RetryConfig {
        max_trials,
        model_call_max_attempts,
    } = retry;
    EvalRunRetryV2 {
        max_trials: *max_trials,
        model_call_max_attempts: *model_call_max_attempts,
    }
}

/// Lower the pool sizes.
fn lower_concurrency(concurrency: &ConcurrencyConfig) -> EvalRunConcurrencyV2 {
    let ConcurrencyConfig {
        trials,
        verifiers,
        docker_ops,
    } = concurrency;
    EvalRunConcurrencyV2 {
        trials: lower_pool(*trials),
        verifiers: lower_pool(*verifiers),
        docker_ops: *docker_ops,
    }
}

/// Lower one pool size.
fn lower_pool(pool: PoolSize) -> EvalRunPoolSizeV2 {
    match pool {
        PoolSize::Auto => EvalRunPoolSizeV2::Auto,
        PoolSize::Fixed(size) => EvalRunPoolSizeV2::Fixed(size),
    }
}

/// Lower the ready-time budget overrides.
fn lower_budget(budgets: &BudgetConfig) -> EvalRunBudgetV2 {
    let BudgetConfig {
        policy,
        admission_wait_seconds,
        agent_provision_seconds,
        verifier_provision_seconds,
    } = budgets;
    EvalRunBudgetV2 {
        policy: *policy,
        admission_wait_seconds: *admission_wait_seconds,
        agent_provision_seconds: *agent_provision_seconds,
        verifier_provision_seconds: *verifier_provision_seconds,
    }
}

/// Lower the phase timeout scaling.
fn lower_timeouts(timeouts: &TimeoutMultipliers) -> EvalRunTimeoutMultipliersV2 {
    let TimeoutMultipliers {
        general,
        agent,
        verifier,
        agent_setup,
        environment_build,
    } = timeouts;
    EvalRunTimeoutMultipliersV2 {
        general: *general,
        agent: *agent,
        verifier: *verifier,
        agent_setup: *agent_setup,
        environment_build: *environment_build,
    }
}

/// Lower the capture section.
fn lower_capture(capture: &CaptureConfig) -> EvalRunCaptureV2 {
    let CaptureConfig { raw } = capture;
    EvalRunCaptureV2 { raw: *raw }
}

/// One path's exact authored spelling, or a refusal.
///
/// The wire carries paths as text, so a path that is not valid UTF-8 cannot be
/// represented without changing it. Refusing is the only lossless answer:
/// `to_string_lossy` would substitute replacement characters and name a
/// different path.
fn try_path_string(
    field: &'static str,
    path: &std::path::Path,
) -> Result<String, EvalRunProjectionError> {
    path.to_str()
        .map(str::to_owned)
        .ok_or(EvalRunProjectionError::UnrepresentablePath { field })
}

/// Rebuild one authored configuration from its projection and private values.
///
/// # Errors
///
/// [`EvalRunProjectionError`] when the projection's declared references and its
/// private values are not in exact correspondence.
pub fn reconstruct(
    projection: &EvalRunProjection,
) -> Result<EvalRunConfig, EvalRunProjectionError> {
    let EvalRunProjection {
        fields,
        run_dir,
        base,
        task_environment,
        private_inputs,
        private,
    } = projection;
    // The run location and the authored relative-path base are invocation
    // scope, not authored configuration: the parent holds them in its own
    // binding table and the child never resolves the reference back into a
    // pathname, so reconstruction neither consumes nor invents them. They are
    // still checked, so a projection that lost either token cannot silently
    // reconstruct.
    if run_dir.as_str().is_empty() || base.as_str().is_empty() {
        return Err(EvalRunProjectionError::PrivateInputMismatch);
    }
    let mut by_key: BTreeMap<String, &EvalRunPrivateValue> = BTreeMap::new();
    for value in private {
        let key = value_key(value);
        if by_key.insert(key.clone(), value).is_some() {
            return Err(EvalRunProjectionError::DuplicatePrivateValue { what: key });
        }
    }
    let mut declared = BTreeMap::new();
    for reference in private_inputs {
        let key = reference_key(reference);
        if declared.insert(key.clone(), ()).is_some() {
            return Err(EvalRunProjectionError::DuplicatePrivateValue { what: key });
        }
        if !by_key.contains_key(&key) {
            return Err(EvalRunProjectionError::MissingPrivateValue { what: key });
        }
    }
    if let Some(orphan) = by_key.keys().find(|key| !declared.contains_key(*key)) {
        return Err(EvalRunProjectionError::UnreferencedPrivateValue {
            what: orphan.clone(),
        });
    }

    let environment =
        |phase: EvalRunPrivatePhaseV2, name: &str| -> Result<String, EvalRunProjectionError> {
            let key = format!("environment:{}:{name}", phase.as_str());
            match by_key.get(&key) {
                Some(EvalRunPrivateValue::Environment {
                    value: Some(value), ..
                }) => Ok(value.clone()),
                Some(EvalRunPrivateValue::Environment { value: None, .. }) | Some(_) => {
                    Err(EvalRunProjectionError::MissingPrivateValue { what: key })
                }
                None => Err(EvalRunProjectionError::MissingPrivateValue { what: key }),
            }
        };

    let EvalRunExecutionFieldsV2 {
        schema,
        dataset,
        endpoint_profiles,
        agent,
        verifier,
        sandbox,
        run,
        capture,
    } = fields;

    Ok(EvalRunConfig {
        schema: match schema {
            EvalRunSchemaV2::V1 => crate::capture::run_config::EVAL_SCHEMA_ID.to_owned(),
            EvalRunSchemaV2::V2 => crate::capture::run_config::EVAL_SCHEMA_V2_ID.to_owned(),
        },
        dataset: reconstruct_dataset(dataset, &by_key)?,
        endpoint_profiles: reconstruct_endpoint_profiles(endpoint_profiles, &by_key)?,
        agent: reconstruct_agent(agent, &by_key)?,
        verifier: VerifierConfig {
            env: verifier
                .env
                .iter()
                .map(|name| {
                    Ok((
                        name.clone(),
                        environment(EvalRunPrivatePhaseV2::Verifier, name)?,
                    ))
                })
                .collect::<Result<BTreeMap<_, _>, EvalRunProjectionError>>()?,
        },
        task_environment: reconstruct_task_environment(task_environment, private)?,
        sandbox: match sandbox {
            Some(sandbox) => Some(reconstruct_sandbox(sandbox, &by_key)?),
            None => None,
        },
        run: run.as_ref().map(reconstruct_run),
        capture: capture.as_ref().map(reconstruct_capture),
    })
}

/// The runtime-only CLI env-file values, restored from the private handoff.
///
/// # Errors
///
/// [`EvalRunProjectionError`] when a declared name has no value.
pub fn reconstruct_task_environment(
    names: &[String],
    private: &[EvalRunPrivateValue],
) -> Result<BTreeMap<String, SecretValue>, EvalRunProjectionError> {
    let mut values = BTreeMap::new();
    for name in names {
        let key = format!(
            "environment:{}:{name}",
            EvalRunPrivatePhaseV2::Task.as_str()
        );
        let value = private
            .iter()
            .find(|value| value_key(value) == key)
            .ok_or_else(|| EvalRunProjectionError::MissingPrivateValue { what: key.clone() })?;
        let EvalRunPrivateValue::Environment {
            value: Some(value), ..
        } = value
        else {
            return Err(EvalRunProjectionError::MissingPrivateValue { what: key });
        };
        values.insert(name.clone(), SecretValue::new(value.clone()));
    }
    Ok(values)
}

/// The exact authored value of one privately carried field.
fn field_value(
    by_key: &BTreeMap<String, &EvalRunPrivateValue>,
    field: EvalRunPrivateFieldV2,
) -> Result<EvalRunFieldValue, EvalRunProjectionError> {
    let key = format!("field:{}", field.as_str());
    match by_key.get(&key) {
        Some(EvalRunPrivateValue::Field { value, .. }) => Ok(value.clone()),
        Some(_) => Err(EvalRunProjectionError::PrivateInputMismatch),
        None => Err(EvalRunProjectionError::MissingPrivateValue { what: key }),
    }
}

/// The optional exact authored value of one privately carried field.
fn optional_field_value(
    by_key: &BTreeMap<String, &EvalRunPrivateValue>,
    field: EvalRunPrivateFieldV2,
) -> Result<Option<EvalRunFieldValue>, EvalRunProjectionError> {
    let key = format!("field:{}", field.as_str());
    match by_key.get(&key) {
        Some(EvalRunPrivateValue::Field { value, .. }) => Ok(Some(value.clone())),
        Some(_) => Err(EvalRunProjectionError::PrivateInputMismatch),
        None => Ok(None),
    }
}

/// One field's authored text, or a typed mismatch.
fn field_text(
    by_key: &BTreeMap<String, &EvalRunPrivateValue>,
    field: EvalRunPrivateFieldV2,
) -> Result<String, EvalRunProjectionError> {
    match field_value(by_key, field)? {
        EvalRunFieldValue::Text(text) => Ok(text),
        _ => Err(EvalRunProjectionError::PrivateInputMismatch),
    }
}

/// One field's authored path, or a typed mismatch.
fn field_path(
    by_key: &BTreeMap<String, &EvalRunPrivateValue>,
    field: EvalRunPrivateFieldV2,
) -> Result<PathBuf, EvalRunProjectionError> {
    match field_value(by_key, field)? {
        EvalRunFieldValue::Path(path) => Ok(path),
        _ => Err(EvalRunProjectionError::PrivateInputMismatch),
    }
}

/// One field's authored text list, or a typed mismatch.
fn field_texts(
    by_key: &BTreeMap<String, &EvalRunPrivateValue>,
    field: EvalRunPrivateFieldV2,
) -> Result<Vec<String>, EvalRunProjectionError> {
    match field_value(by_key, field)? {
        EvalRunFieldValue::Texts(texts) => Ok(texts),
        _ => Err(EvalRunProjectionError::PrivateInputMismatch),
    }
}

/// Rebuild the dataset selection.
fn reconstruct_dataset(
    dataset: &EvalRunDatasetV2,
    by_key: &BTreeMap<String, &EvalRunPrivateValue>,
) -> Result<DatasetConfig, EvalRunProjectionError> {
    Ok(match dataset {
        EvalRunDatasetV2::Local => DatasetConfig::Local {
            path: field_path(by_key, EvalRunPrivateFieldV2::DatasetPath)?,
        },
        EvalRunDatasetV2::Git => DatasetConfig::Git {
            repository: match by_key.get("git_repository") {
                Some(EvalRunPrivateValue::GitRepository { repository }) => repository.clone(),
                Some(_) => return Err(EvalRunProjectionError::PrivateInputMismatch),
                None => {
                    return Err(EvalRunProjectionError::MissingPrivateValue {
                        what: "git_repository".to_owned(),
                    });
                }
            },
            revision: field_text(by_key, EvalRunPrivateFieldV2::DatasetGitRevision)?,
            path: field_text(by_key, EvalRunPrivateFieldV2::DatasetGitPath)?,
        },
        EvalRunDatasetV2::Instruction => DatasetConfig::Instruction {
            instruction: match by_key.get("dataset_instruction") {
                Some(EvalRunPrivateValue::DatasetInstruction { instruction }) => {
                    instruction.clone()
                }
                Some(_) => return Err(EvalRunProjectionError::PrivateInputMismatch),
                None => {
                    return Err(EvalRunProjectionError::MissingPrivateValue {
                        what: "dataset_instruction".to_owned(),
                    });
                }
            },
        },
        EvalRunDatasetV2::Openlab { tasks } => DatasetConfig::Openlab {
            overlay: field_path(by_key, EvalRunPrivateFieldV2::DatasetOpenlabOverlay)?,
            tasks: reconstruct_task_names(tasks, by_key)?,
        },
        EvalRunDatasetV2::Harbor {
            fetch,
            max_source_bytes,
            max_source_entries,
            visibility,
            tasks,
            selected_ordinals,
        } => DatasetConfig::Harbor {
            lock: field_path(by_key, EvalRunPrivateFieldV2::DatasetHarborLock)?,
            repositories: match by_key.get("dataset_repositories") {
                Some(EvalRunPrivateValue::DatasetRepositories { repositories }) => {
                    repositories.clone()
                }
                Some(_) => return Err(EvalRunProjectionError::PrivateInputMismatch),
                None => BTreeMap::new(),
            },
            fetch: *fetch,
            max_source_bytes: *max_source_bytes,
            max_source_entries: *max_source_entries,
            visibility: match visibility {
                EvalRunDatasetVisibilityV2::Private => DatasetVisibility::Private,
                EvalRunDatasetVisibilityV2::Public => DatasetVisibility::Public,
            },
            tasks: reconstruct_task_names(tasks, by_key)?,
            selected_ordinals: selected_ordinals.clone(),
        },
    })
}

/// Map the wire's task tokens back to the authored names, in order.
fn reconstruct_task_names(
    tokens: &[EvalRunTokenV2],
    by_key: &BTreeMap<String, &EvalRunPrivateValue>,
) -> Result<Vec<String>, EvalRunProjectionError> {
    let names = field_texts(by_key, EvalRunPrivateFieldV2::DatasetTasks)?;
    if names.len() != tokens.len() {
        return Err(EvalRunProjectionError::PrivateInputMismatch);
    }
    Ok(names)
}

/// Rebuild the endpoint profiles.
fn reconstruct_endpoint_profiles(
    profiles: &BTreeMap<EvalRunTokenV2, EvalRunEndpointProfileV2>,
    by_key: &BTreeMap<String, &EvalRunPrivateValue>,
) -> Result<BTreeMap<String, EndpointProfileConfig>, EvalRunProjectionError> {
    let authored_ids = field_texts(by_key, EvalRunPrivateFieldV2::ProfileIds)?;
    if authored_ids.len() != profiles.len() {
        return Err(EvalRunProjectionError::PrivateInputMismatch);
    }
    let mut rebuilt = BTreeMap::new();
    for ((token, profile), id) in profiles.iter().zip(authored_ids) {
        let EvalRunEndpointProfileV2 {
            endpoint_id,
            streaming,
            use_legacy_max_tokens,
            api_key_env,
            auth_type,
            bearer_token_env,
            headers_env,
            concurrency,
        } = profile;
        let key = |what: &str| format!("{what}:{}", token.as_str());
        let urls = match by_key.get(&key("profile_urls")) {
            Some(EvalRunPrivateValue::ProfileUrls { urls, .. }) => urls.clone(),
            Some(_) => return Err(EvalRunProjectionError::PrivateInputMismatch),
            None => {
                return Err(EvalRunProjectionError::MissingPrivateValue {
                    what: key("profile_urls"),
                });
            }
        };
        let model = match by_key.get(&key("profile_model")) {
            Some(EvalRunPrivateValue::ProfileModel { model, .. }) => model.clone(),
            Some(_) => return Err(EvalRunProjectionError::PrivateInputMismatch),
            None => {
                return Err(EvalRunProjectionError::MissingPrivateValue {
                    what: key("profile_model"),
                });
            }
        };
        let path = match by_key.get(&key("profile_path")) {
            Some(EvalRunPrivateValue::ProfilePath { path, .. }) => Some(path.clone()),
            Some(_) => return Err(EvalRunProjectionError::PrivateInputMismatch),
            None => None,
        };
        let extra = match by_key.get(&key("endpoint_extra")) {
            Some(EvalRunPrivateValue::EndpointExtra { value, .. }) => Some(value.clone()),
            Some(_) => return Err(EvalRunProjectionError::PrivateInputMismatch),
            None => None,
        };
        rebuilt.insert(
            id,
            EndpointProfileConfig {
                endpoint_id: endpoint_id.as_str().to_owned(),
                urls,
                model,
                streaming: *streaming,
                use_legacy_max_tokens: *use_legacy_max_tokens,
                api_key_env: api_key_env.clone(),
                auth_type: *auth_type,
                bearer_token_env: bearer_token_env.clone(),
                headers_env: headers_env.clone(),
                path,
                extra,
                concurrency: *concurrency,
            },
        );
    }
    Ok(rebuilt)
}

/// Rebuild the agent selection.
fn reconstruct_agent(
    agent: &EvalRunAgentV2,
    by_key: &BTreeMap<String, &EvalRunPrivateValue>,
) -> Result<AgentConfig, EvalRunProjectionError> {
    let EvalRunAgentV2 {
        env,
        kind,
        preset,
        limits,
        sampling,
        delegation,
        has_version,
        provider,
    } = agent;
    let environment = |name: &str| -> Result<String, EvalRunProjectionError> {
        let key = format!(
            "environment:{}:{name}",
            EvalRunPrivatePhaseV2::Agent.as_str()
        );
        match by_key.get(&key) {
            Some(EvalRunPrivateValue::Environment {
                value: Some(value), ..
            }) => Ok(value.clone()),
            Some(_) => Err(EvalRunProjectionError::MissingPrivateValue { what: key }),
            None => Err(EvalRunProjectionError::MissingPrivateValue { what: key }),
        }
    };
    let command = match by_key.get("agent_command") {
        Some(EvalRunPrivateValue::AgentCommand { command }) => Some(command.clone()),
        Some(_) => return Err(EvalRunProjectionError::PrivateInputMismatch),
        None => None,
    };
    Ok(AgentConfig {
        env: env
            .iter()
            .map(|name| Ok((name.clone(), environment(name)?)))
            .collect::<Result<BTreeMap<_, _>, EvalRunProjectionError>>()?,
        kind: match kind {
            EvalRunAgentKindV2::Native => AgentKind::Native,
            EvalRunAgentKindV2::External => AgentKind::External,
        },
        preset: preset.as_ref().map(|preset| match preset {
            EvalRunAgentPresetV2::Echo => AgentPreset::Echo,
            EvalRunAgentPresetV2::AiperfShellV1 => AgentPreset::AiperfShellV1,
            EvalRunAgentPresetV2::AiperfShellEditorV1 => AgentPreset::AiperfShellEditorV1,
        }),
        limits: reconstruct_limits(limits),
        sampling: sampling.as_ref().map(reconstruct_sampling),
        delegation: delegation.as_ref().map(reconstruct_delegation),
        command,
        model_binding: match optional_field_value(by_key, EvalRunPrivateFieldV2::AgentModelBinding)?
        {
            Some(EvalRunFieldValue::Path(path)) => Some(path),
            Some(_) => return Err(EvalRunProjectionError::PrivateInputMismatch),
            None => None,
        },
        provider: provider.map(|provider| match provider {
            EvalRunExternalAgentProviderV2::Codex => ExternalAgentProvider::Codex,
            EvalRunExternalAgentProviderV2::ClaudeCode => ExternalAgentProvider::ClaudeCode,
            EvalRunExternalAgentProviderV2::Pi => ExternalAgentProvider::Pi,
        }),
        version: if *has_version {
            Some(field_text(by_key, EvalRunPrivateFieldV2::AgentVersion)?)
        } else {
            None
        },
    })
}

/// Rebuild the limits section.
fn reconstruct_limits(limits: &EvalRunLimitsV2) -> LimitsConfig {
    let EvalRunLimitsV2 {
        model_calls,
        wall_time_seconds,
        command_timeout_seconds,
        context_tokens,
        enable_summarize,
        proactive_summarization_threshold,
        response_allocation_bytes,
        max_parallel_tool_calls,
    } = limits;
    LimitsConfig {
        model_calls: *model_calls,
        wall_time_seconds: *wall_time_seconds,
        command_timeout_seconds: *command_timeout_seconds,
        context_tokens: *context_tokens,
        enable_summarize: *enable_summarize,
        proactive_summarization_threshold: *proactive_summarization_threshold,
        response_allocation_bytes: *response_allocation_bytes,
        max_parallel_tool_calls: *max_parallel_tool_calls,
    }
}

/// Rebuild the sampling section.
fn reconstruct_sampling(sampling: &EvalRunSamplingV2) -> SamplingConfig {
    let EvalRunSamplingV2 {
        temperature,
        max_output_tokens,
    } = sampling;
    SamplingConfig {
        temperature: *temperature,
        max_output_tokens: *max_output_tokens,
    }
}

/// Rebuild the delegation section.
fn reconstruct_delegation(delegation: &EvalRunDelegationV2) -> DelegationConfig {
    let EvalRunDelegationV2 {
        max_depth,
        max_live,
        max_total,
        child_model_calls,
    } = delegation;
    DelegationConfig {
        max_depth: *max_depth,
        max_live: *max_live,
        max_total: *max_total,
        child_model_calls: *child_model_calls,
    }
}

/// Rebuild the sandbox section.
fn reconstruct_sandbox(
    sandbox: &EvalRunSandboxV2,
    by_key: &BTreeMap<String, &EvalRunPrivateValue>,
) -> Result<SandboxConfig, EvalRunProjectionError> {
    let EvalRunSandboxV2 {
        force_build,
        kubernetes,
        backend,
        verify,
        verifier_egress,
        offline_images,
    } = sandbox;
    let optional_path = |field| -> Result<Option<PathBuf>, EvalRunProjectionError> {
        match optional_field_value(by_key, field)? {
            Some(EvalRunFieldValue::Path(path)) => Ok(Some(path)),
            Some(_) => Err(EvalRunProjectionError::PrivateInputMismatch),
            None => Ok(None),
        }
    };
    let kubernetes = if *kubernetes {
        Some(KubernetesSandboxConfig {
            context: field_text(by_key, EvalRunPrivateFieldV2::KubernetesContext)?,
            namespace: field_text(by_key, EvalRunPrivateFieldV2::KubernetesNamespace)?,
            helper: match field_value(by_key, EvalRunPrivateFieldV2::KubernetesHelper)? {
                EvalRunFieldValue::Helper(helper) => helper,
                _ => return Err(EvalRunProjectionError::PrivateInputMismatch),
            },
            prepared_images: field_path(by_key, EvalRunPrivateFieldV2::KubernetesPreparedImages)?,
            image_pull_secrets: match optional_field_value(
                by_key,
                EvalRunPrivateFieldV2::KubernetesImagePullSecrets,
            )? {
                Some(EvalRunFieldValue::Texts(secrets)) => secrets,
                Some(_) => return Err(EvalRunProjectionError::PrivateInputMismatch),
                None => Vec::new(),
            },
            dind_image: match optional_field_value(
                by_key,
                EvalRunPrivateFieldV2::KubernetesDindImage,
            )? {
                Some(EvalRunFieldValue::OptionalRegistryImage(image)) => image,
                Some(_) => return Err(EvalRunProjectionError::PrivateInputMismatch),
                None => None,
            },
            image_publication: match (
                optional_field_value(
                    by_key,
                    EvalRunPrivateFieldV2::KubernetesImagePublicationRepository,
                )?,
                optional_field_value(
                    by_key,
                    EvalRunPrivateFieldV2::KubernetesImagePublicationCredentials,
                )?,
            ) {
                (None, None) => None,
                (
                    Some(EvalRunFieldValue::Text(repository)),
                    Some(EvalRunFieldValue::Path(path)),
                ) => Some(ImagePublicationConfig {
                    repository,
                    credentials: path,
                }),
                _ => return Err(EvalRunProjectionError::PrivateInputMismatch),
            },
        })
    } else {
        None
    };
    Ok(SandboxConfig {
        extra_docker_compose: match optional_field_value(
            by_key,
            EvalRunPrivateFieldV2::SandboxExtraDockerCompose,
        )? {
            Some(EvalRunFieldValue::Paths(paths)) => paths,
            Some(_) => return Err(EvalRunProjectionError::PrivateInputMismatch),
            None => Vec::new(),
        },
        force_build: *force_build,
        image: match by_key.get("sandbox_image") {
            Some(EvalRunPrivateValue::SandboxImage { image }) => Some(image.clone()),
            Some(_) => return Err(EvalRunProjectionError::PrivateInputMismatch),
            None => None,
        },
        workdir: match optional_field_value(by_key, EvalRunPrivateFieldV2::SandboxWorkdir)? {
            Some(EvalRunFieldValue::Text(workdir)) => Some(workdir),
            Some(_) => return Err(EvalRunProjectionError::PrivateInputMismatch),
            None => None,
        },
        kubernetes,
        backend: match backend {
            EvalRunSandboxBackendV2::Auto => SandboxBackend::Auto,
            EvalRunSandboxBackendV2::Docker => SandboxBackend::Docker,
            EvalRunSandboxBackendV2::Kubernetes => SandboxBackend::Kubernetes,
        },
        verify: match verify {
            VerifyMode::Authored => VerifyMode::Authored,
            VerifyMode::Fresh => VerifyMode::Fresh,
            VerifyMode::InPlace => VerifyMode::InPlace,
        },
        verifier_egress: match verifier_egress {
            VerifierEgress::Authored => VerifierEgress::Authored,
            VerifierEgress::None => VerifierEgress::None,
            VerifierEgress::OfflinePrewarmed => VerifierEgress::OfflinePrewarmed,
        },
        image_ledger: optional_path(EvalRunPrivateFieldV2::SandboxImageLedger)?,
        source_cache: optional_path(EvalRunPrivateFieldV2::SandboxSourceCache)?,
        offline_images: *offline_images,
    })
}

/// Rebuild the suite section.
fn reconstruct_run(run: &EvalRunRunSectionV2) -> RunConfig {
    let EvalRunRunSectionV2 {
        repetitions,
        order,
        seed,
        retry,
        concurrency,
        budgets,
        timeout_multipliers,
    } = run;
    RunConfig {
        repetitions: *repetitions,
        order: match order {
            EvalRunRunOrderV2::Interleaved => RunOrder::Interleaved,
        },
        seed: *seed,
        retry: reconstruct_retry(retry),
        concurrency: reconstruct_concurrency(concurrency),
        budgets: budgets.as_ref().map(reconstruct_budget),
        timeout_multipliers: timeout_multipliers.as_ref().map(reconstruct_timeouts),
    }
}

/// Rebuild the retry policy.
fn reconstruct_retry(retry: &EvalRunRetryV2) -> RetryConfig {
    let EvalRunRetryV2 {
        max_trials,
        model_call_max_attempts,
    } = retry;
    RetryConfig {
        max_trials: *max_trials,
        model_call_max_attempts: *model_call_max_attempts,
    }
}

/// Rebuild the pool sizes.
fn reconstruct_concurrency(concurrency: &EvalRunConcurrencyV2) -> ConcurrencyConfig {
    let EvalRunConcurrencyV2 {
        trials,
        verifiers,
        docker_ops,
    } = concurrency;
    ConcurrencyConfig {
        trials: reconstruct_pool(*trials),
        verifiers: reconstruct_pool(*verifiers),
        docker_ops: *docker_ops,
    }
}

/// Rebuild one pool size.
fn reconstruct_pool(pool: EvalRunPoolSizeV2) -> PoolSize {
    match pool {
        EvalRunPoolSizeV2::Auto => PoolSize::Auto,
        EvalRunPoolSizeV2::Fixed(size) => PoolSize::Fixed(size),
    }
}

/// Rebuild the ready-time budget overrides.
fn reconstruct_budget(budgets: &EvalRunBudgetV2) -> BudgetConfig {
    let EvalRunBudgetV2 {
        policy,
        admission_wait_seconds,
        agent_provision_seconds,
        verifier_provision_seconds,
    } = budgets;
    BudgetConfig {
        policy: *policy,
        admission_wait_seconds: *admission_wait_seconds,
        agent_provision_seconds: *agent_provision_seconds,
        verifier_provision_seconds: *verifier_provision_seconds,
    }
}

/// Rebuild the phase timeout scaling.
fn reconstruct_timeouts(timeouts: &EvalRunTimeoutMultipliersV2) -> TimeoutMultipliers {
    let EvalRunTimeoutMultipliersV2 {
        general,
        agent,
        verifier,
        agent_setup,
        environment_build,
    } = timeouts;
    TimeoutMultipliers {
        general: *general,
        agent: *agent,
        verifier: *verifier,
        agent_setup: *agent_setup,
        environment_build: *environment_build,
    }
}

/// Rebuild the capture section.
fn reconstruct_capture(capture: &EvalRunCaptureV2) -> CaptureConfig {
    let EvalRunCaptureV2 { raw } = capture;
    CaptureConfig { raw: *raw }
}
