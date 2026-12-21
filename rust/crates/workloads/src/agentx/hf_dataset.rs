// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HuggingFace-hosted WEKA trace dataset download.
//!
//! This adapter retains physical JSONL provenance until its source-specific
//! decode boundary. Other representations yield authored JSON documents. Both
//! routes produce typed [`crate::agentx::trace::WekaTrace`] values for the common
//! corpus-wide timestamp and selection pipeline in [`crate::agentx::loader`].
//!
//! Hub resolution, revision pinning and the shared clock-injected fetcher/cache
//! belong to `crate::dataset::huggingface`. Its physical-source accessor resolves
//! `cardData.data_files` and reads every resolved JSONL file before this adapter's
//! source-specific casts and strict WEKA admission. Physical batches retain
//! framing and numeric history; they are not authored-file row projections.
//!
//! Other source formats use [`crate::dataset::huggingface::load_raw_rows`], also
//! used by the graph WEKA path. That fallback prefers exact
//! [`crate::dataset::loader::RawRow::wire`] bytes to decoded
//! [`crate::dataset::loader::RawRow::value`], preserving wide integer lexemes for
//! authored-document admission. Formats without authored JSON text, such as
//! CSV and feature-gated Parquet, re-encode `value`. Both routes complete source
//! admission before corpus-wide finalization and filter-then-cap selection.

use crate::agentx::selection::SelectionStats;
use crate::agentx::trace::WekaTrace;
use crate::dataset::huggingface::{load_raw_rows, load_revision_jsonl_source};
use crate::dataset::loader::AcquisitionPolicy;
use crate::dataset::{DatasetSource, LoadConfig};
use serde_json::value::RawValue;

mod arrow;
mod fields;
mod json;
mod pandas;
mod prepare;
mod schema;

#[cfg(test)]
#[path = "../../tests/agentx/unit/hf_route.rs"]
mod route_tests;

/// A HuggingFace dataset coordinate: repo id plus the `datasets`-library
/// selectors (`name=` subset, `split=`, pinned `revision`, optional row cap).
#[derive(Debug, Clone)]
pub struct HfDatasetRef {
    /// The `org/name` (or bare `name`) dataset repository id.
    pub name: String,
    /// The dataset config/subset (`load_dataset(name=...)`); `None` = default.
    pub subset: Option<String>,
    /// The split to load; the AgentX corpora use `"train"`.
    pub split: String,
    /// A pinned commit/branch/tag; `None` resolves `main`.
    pub revision: Option<String>,
    /// Optional row cap; `None` downloads the full reported split. The AgentX
    /// filter-then-cap selection ([`load_hf_weka_traces`]) applies on top of the
    /// rows this yields, so leave it `None` for whole-corpus replay.
    pub max_rows: Option<usize>,
}

impl HfDatasetRef {
    /// A dataset reference for `name`, defaulting `split` to `"train"` (the
    /// AgentX corpus split) with no subset, pinned revision, or row cap.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            subset: None,
            split: "train".to_string(),
            revision: None,
            max_rows: None,
        }
    }
}

/// Reject repository ids that are not a bare or `namespace/name` HuggingFace id,
/// before any network call.
///
/// Fails closed on empty input, whitespace or control characters, and empty /
/// `.` / `..` path segments — a crafted id must never reach the hub client or
/// influence the on-disk cache path. (`load_raw_rows` also validates, but this
/// keeps the guard adjacent to the AgentX entry point and its error wording.)
fn validate_dataset_id(name: &str) -> Result<(), String> {
    let valid = !name.is_empty()
        && !name.chars().any(|c| c.is_whitespace() || c.is_control())
        && name
            .split('/')
            .all(|segment| !segment.is_empty() && segment != "." && segment != "..");
    if valid {
        Ok(())
    } else {
        Err(format!("invalid Hugging Face dataset id {name:?}"))
    }
}

/// Build the runtime public-dataset [`LoadConfig`] for a HuggingFace WEKA source.
///
/// The run's acquisition policy is applied to the child load so the Hub
/// authority, cache selection, cache-only refusal and ambient-credential
/// behavior are the host's, not a fresh capture of process environment.
fn hf_load_config(
    dataset: &HfDatasetRef,
    acquisition: &AcquisitionPolicy,
) -> Result<LoadConfig, String> {
    let mut config = LoadConfig::new(DatasetSource::HuggingFace {
        dataset: dataset.name.clone(),
        // `datasets` names the default config "default"; the runtime loader keys
        // its `cardData.data_files` lookup off that literal.
        config: dataset
            .subset
            .clone()
            .unwrap_or_else(|| "default".to_string()),
        split: dataset.split.clone(),
        max_rows: dataset.max_rows,
        revision: dataset.revision.clone(),
    });
    // The operator-selectable acquisition route is validated with the run's
    // config, but this path can be reached without that pass, so an invalid
    // value is surfaced here rather than silently keeping the Viewer route.
    config.hf_route = aiperf_core::config::model::dataset::hf_route_from_env()
        .map_err(|error| error.to_string())?;
    config.apply_acquisition(acquisition);
    Ok(config)
}

/// Download a HuggingFace dataset's split and return its rows as raw JSON
/// documents, preferring each row's exact authored bytes over its decoded
/// [`Value`](serde_json::Value) so a wide WEKA hash id survives intact.
///
/// Delegates to [`crate::dataset::huggingface::load_raw_rows`] (streaming, cached, revision-
/// aware, JSONL/JSON/CSV/Parquet) under the caller's `acquisition` policy.
pub async fn fetch_hf_weka_rows(
    dataset: HfDatasetRef,
    acquisition: &AcquisitionPolicy,
) -> Result<Vec<Box<RawValue>>, String> {
    match acquire_hf_rows(&dataset, acquisition).await? {
        AcquiredHfRows::Jsonl(source) => source
            .into_authored_documents()
            .map_err(|error| format!("loading Hugging Face dataset {:?}: {error}", dataset.name)),
        AcquiredHfRows::Documents(documents) => Ok(documents),
    }
}

enum AcquiredHfRows {
    Jsonl(crate::dataset::huggingface::jsonl_source::JsonlSource),
    Documents(Vec<Box<RawValue>>),
}

async fn acquire_hf_rows(
    dataset: &HfDatasetRef,
    acquisition: &AcquisitionPolicy,
) -> Result<AcquiredHfRows, String> {
    validate_dataset_id(&dataset.name)?;
    let config = hf_load_config(dataset, acquisition)?;
    acquire_hf_rows_with(dataset, &config).await
}

/// Acquire `dataset` through an already-built load, so a test can observe the
/// requests a policy-applied config makes.
async fn acquire_hf_rows_with(
    dataset: &HfDatasetRef,
    config: &LoadConfig,
) -> Result<AcquiredHfRows, String> {
    if let Some(source) = load_revision_jsonl_source(config)
        .await
        .map_err(|error| format!("loading Hugging Face dataset {:?}: {error}", dataset.name))?
    {
        return Ok(AcquiredHfRows::Jsonl(source));
    }
    let rows = load_raw_rows(config)
        .await
        .map_err(|error| format!("loading Hugging Face dataset {:?}: {error}", dataset.name))?;
    rows.into_iter()
        .map(|row| match row.wire {
            Some(wire) => serde_json::from_slice(&wire).map_err(|error| error.to_string()),
            None => serde_json::value::to_raw_value(&row.value).map_err(|error| error.to_string()),
        })
        .collect::<Result<_, _>>()
        .map(AcquiredHfRows::Documents)
}

/// Download a HuggingFace WEKA-trace dataset and reconstruct the selected traces:
/// fetch rows → validate each as a [`crate::agentx::trace::WekaTrace`] → canonicalize nested
/// timestamps under the corpus-wide basis policy → filter-then-cap selection.
///
/// The end-to-end online entry point equivalent to Python's
/// `SemiAnalysisCCTracesWekaLoader.load_dataset`. Physical JSONL retains its
/// source-specific decode boundary; other formats use authored documents. Both
/// routes share corpus-wide typed finalization and selection.
///
/// `acquisition` is the run's dataset acquisition policy (for a hosted run, the
/// host's): it selects the Hub endpoint and cache and decides whether the load
/// may reach the network or use ambient `.netrc` credentials.
pub async fn load_hf_weka_traces(
    dataset: HfDatasetRef,
    acquisition: &AcquisitionPolicy,
    num_dataset_entries: Option<usize>,
    max_context_length: Option<i64>,
    max_osl: Option<i64>,
    nested_timestamp_basis: Option<
        crate::graph::recorded_trace::weka_timestamps::WekaNestedTimestampBasis,
    >,
) -> Result<(Vec<(String, WekaTrace)>, SelectionStats), String> {
    let name = dataset.name.clone();
    match acquire_hf_rows(&dataset, acquisition).await? {
        AcquiredHfRows::Jsonl(source) => load_hf_weka_traces_from_jsonl(
            source,
            &name,
            num_dataset_entries,
            max_context_length,
            max_osl,
            nested_timestamp_basis,
        ),
        AcquiredHfRows::Documents(rows) => crate::agentx::loader::load_weka_traces_from_documents(
            rows,
            &name,
            num_dataset_entries,
            max_context_length,
            max_osl,
            nested_timestamp_basis,
        ),
    }
}

/// Reconstruct the selected traces from an already-acquired physical JSONL
/// source, without a network round trip.
///
/// This is the offline counterpart of [`load_hf_weka_traces`]'s JSONL arm: it
/// runs the same source-specific decode boundary ([`prepare::decode`]),
/// corpus-wide typed finalization and filter-then-cap selection over bytes the
/// caller already holds. It exists so the physical-source path can be measured
/// and exercised without resolving a Hugging Face revision.
pub fn load_hf_weka_traces_from_jsonl(
    source: crate::dataset::huggingface::jsonl_source::JsonlSource,
    name: &str,
    num_dataset_entries: Option<usize>,
    max_context_length: Option<i64>,
    max_osl: Option<i64>,
    nested_timestamp_basis: Option<
        crate::graph::recorded_trace::weka_timestamps::WekaNestedTimestampBasis,
    >,
) -> Result<(Vec<(String, WekaTrace)>, SelectionStats), String> {
    crate::agentx::loader::finalize_loaded_weka_traces(
        prepare::decode(source, name)?,
        name,
        num_dataset_entries,
        max_context_length,
        max_osl,
        nested_timestamp_basis,
    )
}

/// Benchmark-only access to the physical JSONL decode boundary.
///
/// The revision-pinned HuggingFace JSONL route (`prepare::decode`) is the one
/// every WEKA corpus acquired through `load_revision_jsonl_source` takes, but it
/// is not reachable from a public entry point without a network fetch. The
/// source-decode calibration bench reaches it through this module. Compiled only
/// with the `bench-support` feature, so it is absent from every production
/// build.
#[cfg(feature = "bench-support")]
pub mod bench_support {
    use super::*;

    /// Decode one physical JSONL source into typed WEKA traces, exactly as
    /// [`load_hf_weka_traces`] does before corpus-wide finalization.
    pub fn decode_jsonl_source(
        source: crate::dataset::huggingface::jsonl_source::JsonlSource,
        name: &str,
    ) -> Result<Vec<(String, WekaTrace)>, String> {
        prepare::decode(source, name)
    }
}
