// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hand-owned Config-v2 decode shapes the canonical option owners name as
//! their YAML decode types: the authoring unions (`false | true | {…}`, one
//! or many, records/summary selections), the models leaf and the user-file
//! entry. The document sections that embed them are decoded by the command
//! host; the shapes live here because the owners' generated fragments name
//! them.

use aiperf_core::config::model::artifacts::Artifacts;
use aiperf_core::config::model::models::{ModelItem, ModelStrategy, Models};
use aiperf_macros::ConfigDecodeKeys;
use anyhow::{Result, bail, ensure};
use serde::Deserialize;
use serde_json::Value;

/// `false | true | {…}` authoring union used by endpoint hook policies
/// (`resetKvCache`, `serverProfiler`); `true` selects the wire defaults.
/// The generated canonical option fragments name it unqualified from their
/// declaring module (the union section field decodes
/// `ConfigBoolOr<CanonicalEndpoint…Yaml>`), so it is `pub(crate)` and the
/// endpoint declarations module imports it.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum ConfigBoolOr<T> {
    Flag(bool),
    Config(T),
}

/// The hand-owned decode type of the canonical `benchmark.models` leaf: a
/// single name, a name list, or a detailed models struct. The canonical
/// declaration names it as its YAML decode type, so it is `pub(crate)` with
/// the generated fragment's `Clone, Debug` derives; the fold into the
/// resolved `Models` stays here.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum ConfigModels {
    Single(String),
    Names(Vec<String>),
    Detailed(ConfigModelsAdvanced),
}

/// The detailed `models:` authoring shape: the strict wire [`Models`]
/// requires the resolved `strategy` (the protocol-v2 typed shape); the
/// authoring grammar defaults it (`round_robin`, the schema's declared
/// default), so the partial keeps it optional and materialization fills.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfigModelsAdvanced {
    /// Selection strategy (omission resolves to `round_robin`). Decoded
    /// case/separator-insensitively, matching the oracle's
    /// `ModelSelectionStrategy` lookup.
    #[serde(
        default,
        deserialize_with = "aiperf_core::config::model::normalized_enum::deserialize_lax_enum"
    )]
    strategy: Option<ModelStrategy>,
    /// Ordered model items.
    items: Vec<ModelItem>,
}

impl ConfigModels {
    pub fn into_models(self) -> Models {
        match self {
            Self::Single(name) => Models {
                strategy: Default::default(),
                items: vec![ModelItem {
                    name,
                    weight: None,
                    ..Default::default()
                }],
            },
            Self::Names(items) => Models {
                strategy: Default::default(),
                items: items
                    .into_iter()
                    .map(|name| ModelItem {
                        name,
                        weight: None,
                        ..Default::default()
                    })
                    .collect(),
            },
            Self::Detailed(models) => Models {
                strategy: models.strategy.unwrap_or_default(),
                items: models.items,
            },
        }
    }
}

pub enum OneOrMany<T> {
    One(T),
    Many(Vec<T>),
}

/// Hand-rolled decode replacing `#[serde(untagged)]`, whose double
/// failure collapses to "did not match any variant of untagged enum
/// OneOrMany" and swallows the offending key. The value's shape selects which
/// decode error to report — sequences report the `Vec<T>` error, anything
/// else the `T` error — each tracked so the message carries the inner path
/// (e.g. `[0]: unknown field `concurency`, expected ...`). The buffered
/// `Value` per field is the small happy-path cost that buys the named key.
///
/// The buffered value re-enters the authoring tree
/// ([`ConfigYamlValue::from_plain_value`] is lossless for the 64-bit `Value`
/// domain) so the item decode goes through the one typed deserializer with
/// its pydantic-lax scalar coercions (see the tree's module docs) instead of
/// serde_json's strict `Value` decode — `phases[0].requests: "10"` accepts
/// exactly like `dataset.entries: "10"`.
impl<'de, T> Deserialize<'de> for OneOrMany<T>
where
    // The buffered tree is a local borrow, so the item type must deserialize
    // from any lifetime (`decode_tree` takes `DeserializeOwned`); every
    // instantiation today is an owned generated fragment.
    T: serde::de::DeserializeOwned,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let content = Value::deserialize(deserializer)?;
        let tree =
            crate::resolve::options::config::yaml_value::ConfigYamlValue::from_plain_value(content);
        if tree.as_sequence().is_some() {
            crate::resolve::options::config::yaml_value::decode_tree::<Vec<T>>(&tree)
                .map(Self::Many)
                .map_err(|error| serde::de::Error::custom(error.to_string()))
        } else {
            crate::resolve::options::config::yaml_value::decode_tree::<T>(&tree)
                .map(Self::One)
                .map_err(|error| serde::de::Error::custom(error.to_string()))
        }
    }
}

impl<T> OneOrMany<T> {
    pub fn into_vec(self) -> Vec<T> {
        match self {
            Self::One(value) => vec![value],
            Self::Many(values) => values,
        }
    }
}

/// `false | true | [formats…]` authoring union for Config-v2
/// `artifacts.records`; the canonical declaration in
/// `crate::resolve::options::canonical_options::artifacts` names it as its external decode
/// type, and [`Self::apply`] owns the derived records paths.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum ConfigRecords {
    Enabled(bool),
    Formats(Vec<String>),
}

impl ConfigRecords {
    /// Apply the authored records selection to resolved artifact policy.
    /// JSONL naming follows an already-resolved export stem; the other format
    /// names retain their established literals for the later prefix overlay.
    pub fn apply(&self, artifacts: &mut Artifacts) -> Result<()> {
        let records_name = artifacts.secondary_export_name("profile_export.jsonl", ".jsonl");
        artifacts.records_path = None;
        match self {
            Self::Enabled(enabled) => {
                artifacts.records_path = enabled.then(|| records_name.clone());
            }
            Self::Formats(formats) => {
                ensure!(
                    !formats.is_empty(),
                    "Config-v2 records format list cannot be empty; use false to disable"
                );
                for format in formats {
                    match format.as_str() {
                        "jsonl" => {
                            artifacts.records_path = Some(records_name.clone());
                        }
                        "csv" => {
                            artifacts.records_csv_path =
                                Some("profile_export_records.csv".to_owned());
                        }
                        "parquet" => {
                            artifacts.records_parquet_path =
                                Some("profile_export.parquet".to_owned());
                        }
                        _ => bail!("Config-v2 records format must be jsonl, csv, or parquet"),
                    }
                }
            }
        }
        Ok(())
    }
}

/// Config-v2 `artifacts.summary`: the contract (`ArtifactsConfig.summary`)
/// accepts only `[json]` or `false`; the CSV summary is emitted regardless.
/// The canonical declaration names it as its external decode type; the
/// `true` rejection stays in [`Self::summary_json_enabled`].
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum ConfigSummary {
    Enabled(bool),
    Formats(Vec<String>),
}

impl ConfigSummary {
    pub fn summary_json_enabled(&self) -> Result<bool> {
        match self {
            Self::Enabled(false) => Ok(false),
            Self::Enabled(true) => {
                bail!("Config-v2 artifacts.summary accepts [json] or false, not true")
            }
            Self::Formats(formats) => {
                ensure!(
                    !formats.is_empty(),
                    "Config-v2 summary format list cannot be empty; use false to disable"
                );
                ensure!(
                    formats.iter().all(|format| format == "json"),
                    "Config-v2 summary format must be json"
                );
                Ok(true)
            }
        }
    }
}

/// One authored `artifacts.user_files` entry. The content keeps its Jinja
/// markers past the envelope render; the run-identity context (`epoch`,
/// `job_name`, `artifact_dir`, ...) resolves when the run is materialized.
/// The canonical declaration names `Vec<ConfigUserFile>` as its external
/// decode type; the struct itself stays hand-owned.
#[derive(Clone, ConfigDecodeKeys, Debug, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
pub struct ConfigUserFile {
    pub path: String,
    #[serde(default)]
    pub format: Option<String>,
    pub content: Value,
}

/// Serde default for a boolean leaf that defaults on.
pub fn default_true() -> bool {
    true
}
