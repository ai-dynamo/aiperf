// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Records-only lossless authoring bridge for Kubernetes jobs.

use aiperf_core::config::model::BenchmarkRun;
use aiperf_core::config::model::dataset::Dataset;
use aiperf_core::kubernetes_contracts::inline_records::{
    InlineRecords, InlineRecordsOwner, InlineRecordsPhase,
};
use aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue;
use anyhow::{Result, anyhow, ensure};

use crate::jobs::{
    InlineRecordsRefusal, config_v2_authoring_from_kube_spec, materialization_error_text,
    normalize_rendered_multi_run,
};

/// Synchronous, stack-bounded disclosure guard for single-job Kubernetes
/// production only. Nested producers share provenance and only the outermost
/// call formats failures. No guard escapes; callers synchronously return
/// materialized values, not futures. Drop clears state on return/unwinding,
/// and callers end the scope before API/async work. Parse/lowering callbacks
/// must stay on the entering thread: this is thread-local, not task-local, and
/// must be replaced by explicit context if those stages ever migrate/await.
pub fn with_producer_diagnostics<T>(produce: impl FnOnce() -> Result<T>) -> Result<T> {
    let (result, observed) =
        aiperf_workloads::resolve::options::producer_records::within_producer_scope(produce);
    if !observed {
        return result;
    }
    result.map_err(|error| {
        let text = materialization_error_text(&error);
        if aiperf_core::terminal::output::is_usage_error(&error) {
            aiperf_core::terminal::output::usage_error(text)
        } else {
            anyhow!(text)
        }
    })
}

/// Observe an already-detached inspection envelope without copying or parsing
/// its opaque records string. This is disclosure provenance, not admission.
pub fn observe_producer_value(value: &serde_json::Value) {
    if !aiperf_workloads::resolve::options::producer_records::is_producing() {
        return;
    }
    let present = value.get("inlineRecords").is_some();
    aiperf_workloads::resolve::options::producer_records::observe_inline_records(present);
}

/// Restore inline records into a Config-v2 authoring tree at the correct phase point.
pub fn with_restore<T>(
    carrier: Option<&InlineRecords>,
    apply: impl FnOnce(
        Option<&aiperf_workloads::resolve::config::materialize::RecordsRestore<'_>>,
    ) -> Result<T>,
) -> Result<T> {
    let Some(carrier) = carrier else {
        return apply(None);
    };
    let restore =
        |tree: &mut ConfigYamlValue| restore(tree.get_mut("benchmark").ok_or_else(error)?, carrier);
    let validate_rendered = |tree: &mut ConfigYamlValue| {
        let benchmark = tree.get_mut("benchmark").ok_or_else(error)?;
        let Some((owner, dataset)) = dataset_mut(benchmark)? else {
            return Err(error());
        };
        ensure!(
            owner == carrier.entry().owner()
                && dataset.get("type").and_then(ConfigYamlValue::as_str) == Some("file")
                && dataset
                    .get("records")
                    .is_some_and(|records| !records.is_null())
                && dataset.get("path").is_none_or(ConfigYamlValue::is_null),
            InlineRecordsRefusal::Rendered(carrier.entry().owner())
        );
        Ok(())
    };
    let point = match carrier.entry().phase() {
        InlineRecordsPhase::Authored => {
            aiperf_workloads::resolve::config::materialize::RecordsRestore::BeforeRender {
                restore: &restore,
                validate_rendered: &validate_rendered,
            }
        }
        InlineRecordsPhase::Effective => {
            aiperf_workloads::resolve::config::materialize::RecordsRestore::AfterRender(&restore)
        }
    };
    apply(Some(&point))
}

/// Materialize a Kubernetes envelope through the existing canonical pipeline
/// with its normal explicit overlays and the sidecar's pinned restore point.
pub fn materialize_spec(
    spec: &serde_json::Value,
    model: Option<&str>,
    url: Option<&str>,
    artifact_dir: Option<std::path::PathBuf>,
) -> Result<aiperf_core::protocol::runner_v2::RunRequestV2> {
    aiperf_workloads::resolve::options::producer_records::observe_inline_records(
        spec.get("inlineRecords").is_some(),
    );
    let carrier = carrier(spec)?;
    if let Some(carrier) = &carrier {
        // Validate the original association before any normalization/rendering:
        // an Effective type expression must not become literal `file` first.
        carrier.validate_benchmark(spec.get("benchmark").ok_or_else(error)?)?;
    }
    let authoring = config_v2_authoring_from_kube_spec(spec)?;
    let source = serde_yaml::to_string(&authoring)?;
    with_restore(carrier.as_ref(), |restore| {
        aiperf_workloads::resolve::config::materialize::materialize_config_v2_source_with_records_and_cli_overlays(
            &source,
            restore,
            model,
            url,
            artifact_dir,
            Some(&|document| normalize_rendered_multi_run(document, false)),
        )
    })
}

/// The encoder's ordinary config view contains no authoritative records.
/// Their typed RawValues are carried separately and rebound after replacement.
pub fn config_without_records(run: &BenchmarkRun) -> Result<serde_json::Value> {
    let mut cfg = run.cfg.clone();
    for dataset in cfg.datasets.iter_mut().flatten() {
        if let Dataset::File(file) = dataset {
            file.records = None;
        }
    }
    Ok(serde_json::to_value(cfg)?)
}

/// Select only the current zero-or-one dataset owner; never create a parent,
/// interpret an arbitrary pointer, or infer identity from a dataset name.
fn dataset_mut(
    benchmark: &mut ConfigYamlValue,
) -> Result<Option<(InlineRecordsOwner, &mut ConfigYamlValue)>> {
    ensure!(
        benchmark.as_mapping().is_some(),
        InlineRecordsRefusal::Benchmark
    );
    let singular = benchmark.get("dataset").is_some();
    let plural = benchmark.get("datasets").is_some();
    ensure!(!(singular && plural), InlineRecordsRefusal::AmbiguousOwner);
    if singular {
        return Ok(Some((
            InlineRecordsOwner::Dataset,
            benchmark.get_mut("dataset").ok_or_else(error)?,
        )));
    }
    if plural {
        let datasets = benchmark
            .get_mut("datasets")
            .and_then(ConfigYamlValue::as_sequence_mut)
            .ok_or_else(error)?;
        ensure!(datasets.len() <= 1, InlineRecordsRefusal::TooManyDatasets);
        return Ok(datasets
            .first_mut()
            .map(|dataset| (InlineRecordsOwner::Datasets, dataset)));
    }
    Ok(None)
}

/// Extract the inline records carrier from a Kubernetes spec value.
fn carrier(spec: &serde_json::Value) -> Result<Option<InlineRecords>> {
    let Some(inline) = spec.get("inlineRecords") else {
        return Ok(None);
    };
    serde_json::from_value(inline.clone()).map_err(|_| error())
}

/// Restore the exact recognized owner BEFORE the one canonical materializer.
/// The plain skeleton is an association/domain inspection view only; carried
/// source text is parsed by the existing lossless owner, never through Value.
fn restore(benchmark: &mut ConfigYamlValue, carrier: &InlineRecords) -> Result<()> {
    let skeleton = benchmark.to_plain_value().map_err(|_| error())?;
    carrier.validate_benchmark(&skeleton)?;
    let records = ConfigYamlValue::parse_json_exact(carrier.entry().json())
        .map_err(|_| anyhow!("invalid Kubernetes inline records JSON"))?;
    let Some((owner, dataset)) = dataset_mut(benchmark)? else {
        return Err(error());
    };
    ensure!(
        owner == carrier.entry().owner(),
        InlineRecordsRefusal::Owner
    );
    dataset["records"] = records;
    Ok(())
}

fn error() -> anyhow::Error {
    anyhow::anyhow!("inline records carrier refused")
}
