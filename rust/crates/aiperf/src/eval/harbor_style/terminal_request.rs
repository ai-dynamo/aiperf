// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original private authored request sources, never resolved environment or execution authority.

use super::ShortcutFlags;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::{os::unix::ffi::OsStrExt, path::Path};

const SCHEMA: &str = "aiperf.eval.terminal-request-source/2";
const SCHEMA_V1: &str = "aiperf.eval.terminal-request-source/1";

#[derive(PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
struct AuthoredPath(Vec<u8>);
impl AuthoredPath {
    fn original(path: &Path) -> Result<Self> {
        Ok(Self(
            std::path::absolute(path)?.as_os_str().as_bytes().to_vec(),
        ))
    }
    fn is_valid(&self) -> bool {
        self.0.first() == Some(&b'/') && !self.0.contains(&0)
    }
}

#[derive(PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ShortcutSource {
    #[serde(deserialize_with = "Option::deserialize")]
    dataset: Option<String>,
    #[serde(deserialize_with = "Option::deserialize")]
    dataset_lock: Option<AuthoredPath>,
    #[serde(deserialize_with = "Option::deserialize")]
    registry_path: Option<AuthoredPath>,
    #[serde(deserialize_with = "Option::deserialize")]
    registry_revision: Option<String>,
    #[serde(deserialize_with = "Option::deserialize")]
    registry_url: Option<String>,
    eligibility: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lock_selection: Option<LockSelection>,
}

#[derive(PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LockSelection {
    include_task_name: Vec<String>,
    exclude_task_name: Vec<String>,
    #[serde(deserialize_with = "Option::deserialize")]
    n_tasks: Option<usize>,
    #[serde(deserialize_with = "Option::deserialize")]
    sample: Option<usize>,
}

#[derive(PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Origin {
    Shortcut {
        source: Box<ShortcutSource>,
        #[serde(deserialize_with = "Option::deserialize")]
        original_dataset_lock_json: Option<String>,
    },
    Document {
        configuration: AuthoredPath,
    },
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum OriginV1 {
    Shortcut { source: ShortcutSource },
    Document { configuration: AuthoredPath },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RequestSourceV1 {
    schema: String,
    origin: OriginV1,
    #[serde(deserialize_with = "Option::deserialize")]
    env_file: Option<AuthoredPath>,
    agent_env: Vec<LiteralAssignment>,
    verifier_env: Vec<LiteralAssignment>,
}

#[derive(PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LiteralAssignment {
    name: String,
    value: String,
}

#[derive(PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct TerminalRequestSource {
    schema: String,
    origin: Origin,
    #[serde(deserialize_with = "Option::deserialize")]
    env_file: Option<AuthoredPath>,
    agent_env: Vec<LiteralAssignment>,
    verifier_env: Vec<LiteralAssignment>,
}
impl TerminalRequestSource {
    fn validate(&self) -> Result<()> {
        let ordered = |entries: &[LiteralAssignment]| {
            entries.windows(2).all(|pair| pair[0].name < pair[1].name)
        };
        if !matches!(self.schema.as_str(), SCHEMA | SCHEMA_V1)
            || self.env_file.as_ref().is_some_and(|path| !path.is_valid())
            || match &self.origin {
                Origin::Document { configuration } => !configuration.is_valid(),
                Origin::Shortcut {
                    source,
                    original_dataset_lock_json,
                } => {
                    let invalid_paths =
                        [source.dataset_lock.as_ref(), source.registry_path.as_ref()]
                            .into_iter()
                            .flatten()
                            .any(|path| !path.is_valid());
                    let invalid_lock = match (self.schema.as_str(), source.dataset_lock.as_ref(), original_dataset_lock_json.as_deref()) {
                        (SCHEMA_V1, _, None) => false,
                        (SCHEMA, None, None) => false,
                        (SCHEMA, Some(_), Some(text)) => source.lock_selection.is_none()
                            || aiperf_eval::model::wire::executable_dataset::ExecutableDatasetLock::from_json_bytes(text.as_bytes()).is_err(),
                        _ => true,
                    };
                    invalid_paths || invalid_lock
                }
            }
            || !ordered(&self.agent_env)
            || !ordered(&self.verifier_env)
        {
            bail!("invalid original terminal request source");
        }
        Ok(())
    }
    /// Decodes original private authored sources without resolving their values.
    pub(super) fn from_slice(bytes: &[u8]) -> Result<Self> {
        #[derive(Deserialize)]
        struct Header {
            schema: String,
        }
        let invalid = || anyhow::anyhow!("invalid original terminal request source");
        let header: Header = serde_json::from_slice(bytes).map_err(|_| invalid())?;
        let source = match header.schema.as_str() {
            SCHEMA => serde_json::from_slice(bytes).map_err(|_| invalid())?,
            SCHEMA_V1 => {
                let old: RequestSourceV1 = serde_json::from_slice(bytes).map_err(|_| invalid())?;
                Self {
                    schema: old.schema,
                    origin: match old.origin {
                        OriginV1::Shortcut { source } => Origin::Shortcut {
                            source: Box::new(source),
                            original_dataset_lock_json: None,
                        },
                        OriginV1::Document { configuration } => Origin::Document { configuration },
                    },
                    env_file: old.env_file,
                    agent_env: old.agent_env,
                    verifier_env: old.verifier_env,
                }
            }
            _ => return Err(invalid()),
        };
        source.validate()?;
        Ok(source)
    }

    /// Restores only authored CLI overlays, never dotenv or host values.
    pub(super) fn apply_original_literals(&self, config: &mut super::EvalRunConfig) {
        config.agent.env.extend(
            self.agent_env
                .iter()
                .map(|entry| (entry.name.clone(), entry.value.clone())),
        );
        config.verifier.env.extend(
            self.verifier_env
                .iter()
                .map(|entry| (entry.name.clone(), entry.value.clone())),
        );
    }

    /// Reads fresh dotenv inputs only for an explicitly requested new verifier pass.
    /// Authored Agent overlays remain descriptive; verifier preparation resolves no Agent bindings.
    pub(super) fn load_verifier_inputs(&self, config: &mut super::EvalRunConfig) -> Result<()> {
        let path = self
            .env_file
            .as_ref()
            .map(|path| Path::new(std::ffi::OsStr::from_bytes(&path.0)));
        config.task_environment = super::super::task_environment::load(path)?;
        Ok(())
    }

    /// Input-lock selection cannot be replayed over the already narrowed output lock.
    pub(super) fn matches_lock_selection(&self, flags: &ShortcutFlags) -> Result<bool> {
        let requested = shortcut_source(flags)?;
        let Origin::Shortcut {
            source: original, ..
        } = &self.origin
        else {
            return Ok(false);
        };
        Ok(
            original.lock_selection.is_some()
                && original.lock_selection == requested.lock_selection,
        )
    }

    /// Compares authored selectors; effective private-value equality remains unknown.
    pub(super) fn matches_shortcut(&self, flags: &ShortcutFlags) -> Result<bool> {
        let requested = shortcut_source(flags)?;
        let Origin::Shortcut {
            source: original, ..
        } = &self.origin
        else {
            return Ok(false);
        };
        let env_file = flags
            .env_file
            .as_deref()
            .map(AuthoredPath::original)
            .transpose()?;
        let dataset_matches =
            if original.registry_path.is_some() || requested.registry_path.is_some() {
                original.dataset == requested.dataset
            } else {
                canonical_dataset_reference(original.dataset.as_deref())
                    == canonical_dataset_reference(requested.dataset.as_deref())
            };
        Ok(self.env_file == env_file
            && self.agent_env == literals(&flags.agent_env)?
            && self.verifier_env == literals(&flags.verifier_env)?
            && dataset_matches
            && original.dataset_lock == requested.dataset_lock
            && original.registry_path == requested.registry_path
            && original.registry_revision.as_deref().unwrap_or("HEAD")
                == requested.registry_revision.as_deref().unwrap_or("HEAD")
            && original.registry_url == requested.registry_url
            && original.eligibility == requested.eligibility)
    }
}

// Namespaced package references default to `latest`; bare unnamespaced names resolve
// their default through the service's version list, not a `latest` alias.
fn canonical_dataset_reference(reference: Option<&str>) -> Option<&str> {
    reference.map(|reference| match reference.split_once('@') {
        Some((name, "latest")) if name.contains('/') => name,
        _ => reference,
    })
}

fn literals(values: &[String]) -> Result<Vec<LiteralAssignment>> {
    Ok(super::super::task_environment::overrides(values)?
        .into_iter()
        .map(|(name, value)| LiteralAssignment { name, value })
        .collect())
}

fn encode(flags: &ShortcutFlags, origin: Origin) -> Result<Vec<u8>> {
    let source = TerminalRequestSource {
        schema: SCHEMA.into(),
        origin,
        env_file: flags
            .env_file
            .as_deref()
            .map(AuthoredPath::original)
            .transpose()?,
        agent_env: literals(&flags.agent_env)?,
        verifier_env: literals(&flags.verifier_env)?,
    };
    source.validate()?;
    serde_json::to_vec(&source).context("encoding original private terminal request source")
}

/// Retains parsed shortcut source literals without opening any referenced path.
fn shortcut_source(flags: &ShortcutFlags) -> Result<ShortcutSource> {
    Ok(ShortcutSource {
        dataset: flags.dataset.clone(),
        dataset_lock: flags
            .dataset_lock
            .as_deref()
            .map(AuthoredPath::original)
            .transpose()?,
        registry_path: flags
            .registry_path
            .as_deref()
            .map(AuthoredPath::original)
            .transpose()?,
        registry_revision: flags.registry_revision.clone(),
        registry_url: flags.registry_url.clone(),
        eligibility: flags.eligibility,
        lock_selection: flags.dataset_lock.as_ref().map(|_| LockSelection {
            include_task_name: flags.include_task_name.clone(),
            exclude_task_name: flags.exclude_task_name.clone(),
            n_tasks: flags.n_tasks,
            sample: flags.sample,
        }),
    })
}

/// Encodes captured original lock text without opening an authored path.
pub(in crate::eval) fn shortcut(flags: &ShortcutFlags, original: Option<&[u8]>) -> Result<Vec<u8>> {
    let original_dataset_lock_json = original
        .map(|bytes| {
            std::str::from_utf8(bytes)
                .map(str::to_owned)
                .map_err(|_| anyhow::anyhow!("invalid original executable lock text"))
        })
        .transpose()?;
    encode(
        flags,
        Origin::Shortcut {
            source: Box::new(shortcut_source(flags)?),
            original_dataset_lock_json,
        },
    )
}

/// Retains original document location and CLI literals, not a resolved configuration.
pub(in crate::eval) fn document(configuration: &Path, flags: &ShortcutFlags) -> Result<Vec<u8>> {
    encode(
        flags,
        Origin::Document {
            configuration: AuthoredPath::original(configuration)?,
        },
    )
}
