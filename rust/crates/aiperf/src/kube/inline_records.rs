// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Records-only lossless authoring bridge. The Kubernetes sidecar owns carriage,
//! not defaults, templates, execution, or an additional source selection policy.

use aiperf_core::config::model::{BenchmarkRun, dataset::Dataset};
use aiperf_core::kubernetes_contracts::inline_records::{
    InlineRecords, InlineRecordsOwner, InlineRecordsPhase, MAX_INLINE_RECORDS_CR_BYTES,
};
use anyhow::{Result, anyhow, ensure};

use aiperf_workloads::resolve::options::config::yaml_value::ConfigYamlValue;
use aiperf_workloads::resolve::options::producer_records::{
    is_producing, observe_inline_records, within_producer_scope,
};

/// Synchronous, stack-bounded disclosure guard for single-job Kubernetes
/// production only. Nested producers share provenance and only the outermost
/// call formats failures. No guard escapes; callers synchronously return
/// materialized values, not futures. Drop clears state on return/unwinding,
/// and callers end the scope before API/async work. Parse/lowering callbacks
/// must stay on the entering thread: this is thread-local, not task-local, and
/// must be replaced by explicit context if those stages ever migrate/await.
pub(crate) fn with_producer_diagnostics<T>(produce: impl FnOnce() -> Result<T>) -> Result<T> {
    let (result, observed) = within_producer_scope(produce);
    if !observed {
        return result;
    }
    result.map_err(|error| {
        let text = crate::kube::diagnostics::materialization_error_text(&error);
        if aiperf_core::terminal::output::is_usage_error(&error) {
            aiperf_core::terminal::output::usage_error(text)
        } else {
            anyhow!(text)
        }
    })
}

/// Observe an already-detached inspection envelope without copying or parsing
/// its opaque records string. This is disclosure provenance, not admission.
pub(crate) fn observe_producer_value(value: &serde_json::Value) {
    if !is_producing() {
        return;
    }
    let envelope = match value.get("kind").and_then(serde_json::Value::as_str) {
        Some("AIPerfJob") => value.get("spec"),
        Some(_) => None,
        None => Some(value),
    };
    let Some(envelope) = envelope else {
        return;
    };
    if envelope.get("sweep").is_some_and(|sweep| !sweep.is_null()) {
        return;
    }
    let inline = envelope.get("benchmark").is_some_and(|benchmark| {
        let has_records = |dataset: &serde_json::Value| {
            dataset
                .get("records")
                .is_some_and(|records| !records.is_null())
        };
        benchmark.get("dataset").is_some_and(has_records)
            || benchmark
                .get("datasets")
                .and_then(serde_json::Value::as_array)
                .is_some_and(|datasets| datasets.iter().any(has_records))
    });
    observe_inline_records(envelope.get("inlineRecords").is_some() || inline);
}

/// Closed source-association refusals. Their display text and owner selectors
/// contain schema vocabulary only, never authored keys, values or paths.
#[derive(Clone, Copy, Debug, thiserror::Error)]
pub(crate) enum InlineRecordsRefusal {
    /// A carried source cannot be routed into an unenrolled sweep.
    #[error("inline records carriage is not supported for sweeps")]
    SweepCarriageUnsupported,
    /// The sidecar is a Kubernetes envelope contract, not bare authoring syntax.
    #[error("inlineRecords belongs to an AIPerfJob spec, not Config-v2 authoring")]
    BareCarrierPlacement,
    #[error("invalid Kubernetes inline records association")]
    Association,
    #[error("invalid Kubernetes inline records benchmark")]
    Benchmark,
    #[error("ambiguous Kubernetes inline records owner")]
    AmbiguousOwner,
    #[error("Kubernetes inline records requires at most one dataset")]
    TooManyDatasets,
    #[error("inline records conflicts with a file path")]
    Path(InlineRecordsOwner),
    #[error("inline records requires an explicit string dataset type")]
    ExplicitType(InlineRecordsOwner),
    #[error("invalid Kubernetes inline records dataset")]
    Dataset,
    #[error(
        "rendered inline records requires the associated file dataset without a competing source"
    )]
    Rendered(InlineRecordsOwner),
    #[error("invalid Kubernetes inline records owner")]
    Owner,
    #[error("stale inline records authoring survived source replacement")]
    StaleSource,
    #[error("Kubernetes encoded benchmark does not reproduce exact inline records")]
    Reproduction,
}

impl InlineRecordsRefusal {
    /// Static rule text and the closed schema selector owned by the refusal.
    pub(crate) fn diagnostic(
        self,
    ) -> aiperf_core::model::exchange::diagnostics::RejectionDiagnostic {
        use aiperf_core::model::exchange::diagnostics::{DiagnosticCode, RejectionDiagnostic};
        let path = match self {
            Self::Path(InlineRecordsOwner::Dataset) => "benchmark.dataset.path",
            Self::Path(InlineRecordsOwner::Datasets) => "benchmark.datasets[0].path",
            Self::ExplicitType(InlineRecordsOwner::Dataset) => "benchmark.dataset.type",
            Self::ExplicitType(InlineRecordsOwner::Datasets) => "benchmark.datasets[0].type",
            Self::Rendered(InlineRecordsOwner::Dataset) => "benchmark.dataset",
            Self::Rendered(InlineRecordsOwner::Datasets) => "benchmark.datasets[0]",
            Self::Association | Self::Owner | Self::SweepCarriageUnsupported => {
                "spec.inlineRecords"
            }
            Self::BareCarrierPlacement => "inlineRecords",
            Self::TooManyDatasets => "benchmark.datasets",
            _ => "benchmark",
        };
        let code = match self {
            Self::SweepCarriageUnsupported | Self::BareCarrierPlacement => {
                DiagnosticCode::Unsupported
            }
            Self::Path(_) | Self::AmbiguousOwner | Self::StaleSource | Self::Reproduction => {
                DiagnosticCode::Conflict
            }
            Self::Benchmark | Self::Dataset | Self::ExplicitType(_) => DiagnosticCode::InvalidType,
            _ => DiagnosticCode::InvalidValue,
        };
        // Every Display arm above is a literal with no authored interpolation.
        RejectionDiagnostic {
            path: path.to_owned(),
            code,
            message: Some(self.to_string()),
        }
    }
}

fn error() -> anyhow::Error {
    InlineRecordsRefusal::Association.into()
}

/// Decode only the closed sidecar, mapping a refusal into this crate's
/// closed source-association diagnostic.
pub(crate) fn carrier(spec: &serde_json::Value) -> Result<Option<InlineRecords>> {
    aiperf_kube::client::inline_records::carrier(spec)
        .map_err(|_| InlineRecordsRefusal::Association.into())
}

/// Keep phase selection explicit at every canonical caller, including CLI
/// compilation. Effective text must never ride a temporary file as authored
/// records and accidentally cross the renderer a second time.
pub(crate) fn with_restore<T>(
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
///
/// `spec` is authored source: its Config-v2 environment references are
/// unresolved, so the canonical renderer resolves them exactly once.
pub(crate) fn materialize_spec(
    spec: &serde_json::Value,
    model: Option<&str>,
    url: Option<&str>,
    artifact_dir: Option<std::path::PathBuf>,
) -> Result<aiperf_core::protocol::runner_v2::RunRequestV2> {
    materialize_spec_with_environment(spec, model, url, artifact_dir, true)
}

/// Materialize a Kubernetes envelope whose Config-v2 environment references
/// the caller already resolved (the `kube_spec_from_authored_*` decode does,
/// so its typed checks see resolved leaves).
///
/// The canonical renderer must not resolve a second time: a resolved value
/// containing `${...}` is data, not a template. Resolving twice would refuse
/// `MODEL='literal-${UNSET}'` with `missing Config-v2 environment variable
/// "UNSET"`, or silently substitute a different model when `UNSET` is set.
pub(crate) fn materialize_resolved_spec(
    spec: &serde_json::Value,
    model: Option<&str>,
    url: Option<&str>,
    artifact_dir: Option<std::path::PathBuf>,
) -> Result<aiperf_core::protocol::runner_v2::RunRequestV2> {
    materialize_spec_with_environment(spec, model, url, artifact_dir, false)
}

fn materialize_spec_with_environment(
    spec: &serde_json::Value,
    model: Option<&str>,
    url: Option<&str>,
    artifact_dir: Option<std::path::PathBuf>,
    expand_environment: bool,
) -> Result<aiperf_core::protocol::runner_v2::RunRequestV2> {
    observe_inline_records(spec.get("inlineRecords").is_some());
    let carrier = carrier(spec)?;
    if let Some(carrier) = &carrier {
        // Validate the original association before any normalization/rendering:
        // an Effective type expression must not become literal `file` first.
        carrier.validate_benchmark(spec.get("benchmark").ok_or_else(error)?)?;
    }
    let authoring = crate::kube::config_v2_authoring_from_kube_spec(spec)?;
    let source = serde_yaml::to_string(&authoring)?;
    let after_render =
        |document: &mut ConfigYamlValue| crate::kube::normalize_rendered_multi_run(document, false);
    with_restore(carrier.as_ref(), |restore| {
        if expand_environment {
            aiperf_workloads::resolve::config::materialize::materialize_config_v2_source_with_records_and_cli_overlays(
                &source,
                restore,
                model,
                url,
                artifact_dir,
                Some(&after_render),
            )
        } else {
            aiperf_workloads::resolve::config::materialize::materialize_config_v2_resolved_source_with_records_and_cli_overlays(
                &source,
                restore,
                model,
                url,
                artifact_dir,
                Some(&after_render),
            )
        }
    })
}

/// The encoder's ordinary config view contains no authoritative records.
/// Their typed RawValues are carried separately and rebound after replacement.
pub(crate) fn config_without_records(run: &BenchmarkRun) -> Result<serde_json::Value> {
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

/// Detach only a present non-null inline source. Validate every fallible step
/// before changing the full tree, so a refusal cannot leave a partial skeleton.
/// Publishers must first establish the complete native run and privacy policy.
///
/// Authored `type` must be a present string, which may use the ordinary
/// environment/template renderer. The phase hook proves literal `file` and
/// retained records after rendering, before the canonical dataset decoder.
/// Missing/null types are never repaired or synthesized; effective carriage
/// always requires an already-literal file association.
///
/// Capture is the as-authored lossless text, so the carrier is
/// [`InlineRecordsPhase::Authored`]: the consumer restores it before template
/// and environment rendering, which the text then crosses exactly once, as if
/// the records had been authored inline at the destination.
pub(crate) fn detach(benchmark: &mut ConfigYamlValue) -> Result<Option<InlineRecords>> {
    let Some((owner, dataset)) = dataset_mut(benchmark)? else {
        return Ok(None);
    };
    let Some(records) = dataset.get("records").filter(|records| !records.is_null()) else {
        return Ok(None);
    };
    let text =
        aiperf_core::fsio::raw_json::bounded_json(records, false, MAX_INLINE_RECORDS_CR_BYTES)?;
    let carrier = InlineRecords::new(owner, InlineRecordsPhase::Authored, &text)?;
    ensure!(
        dataset.get("path").is_none_or(ConfigYamlValue::is_null),
        InlineRecordsRefusal::Path(owner)
    );
    ensure!(
        dataset
            .get("type")
            .and_then(ConfigYamlValue::as_str)
            .is_some(),
        InlineRecordsRefusal::ExplicitType(owner)
    );
    ensure!(
        dataset.as_mapping().is_some(),
        InlineRecordsRefusal::Dataset
    );
    dataset.mapping_remove("records");
    Ok(Some(carrier))
}

/// Restore the exact recognized owner BEFORE the one canonical materializer.
/// The plain skeleton is an association/domain inspection view only; carried
/// source text is parsed by the existing lossless owner, never through Value.
pub(crate) fn restore(benchmark: &mut ConfigYamlValue, carrier: &InlineRecords) -> Result<()> {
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

/// Rebind an effective typed source to the final encoder spelling. This never
/// reuses original backing after CLI/env source replacement or string edits.
///
/// Call only after the encoder's dataset-section replacement rewrote the tree
/// from this run. When the run carries no records, a still-present non-null
/// records subtree is stale original backing that survived the replacement;
/// leaving it would silently ride the CR as a different source, so it refuses
/// instead of being dropped or kept.
///
/// The records come from the resolved typed run, so the carrier is
/// [`InlineRecordsPhase::Effective`]: the consumer restores it after template
/// rendering and never re-renders it, keeping an intentional template-looking
/// literal literal.
pub(crate) fn from_effective_run(
    benchmark: &mut ConfigYamlValue,
    run: &BenchmarkRun,
) -> Result<Option<InlineRecords>> {
    let datasets = run.cfg.datasets.as_deref().unwrap_or_default();
    ensure!(datasets.len() <= 1, InlineRecordsRefusal::TooManyDatasets);
    let records = datasets.first().and_then(|dataset| match dataset {
        Dataset::File(file) => file.records.as_deref(),
        _ => None,
    });
    let Some(records) = records else {
        if let Some((_owner, dataset)) = dataset_mut(benchmark)? {
            ensure!(
                dataset.get("records").is_none_or(ConfigYamlValue::is_null),
                InlineRecordsRefusal::StaleSource
            );
        }
        return Ok(None);
    };
    let Some((owner, dataset)) = dataset_mut(benchmark)? else {
        return Err(error());
    };
    ensure!(
        dataset.as_mapping().is_some(),
        InlineRecordsRefusal::Dataset
    );
    ensure!(
        dataset.get("path").is_none_or(ConfigYamlValue::is_null),
        InlineRecordsRefusal::Path(owner)
    );
    let carrier = InlineRecords::new(owner, InlineRecordsPhase::Effective, records.get())?;
    dataset.mapping_remove("records");
    dataset["type"] = ConfigYamlValue::from_plain_value("file".into());
    Ok(Some(carrier))
}

/// Value equality is still useful for ordinary config, but cannot distinguish
/// adjacent wide integers or changed lexical/order identity in raw records.
pub(crate) fn verify_raw_reproduces(local: &BenchmarkRun, remote: &BenchmarkRun) -> Result<()> {
    fn records(run: &BenchmarkRun) -> Vec<Option<&str>> {
        run.cfg
            .datasets
            .as_deref()
            .unwrap_or_default()
            .iter()
            .map(|dataset| match dataset {
                Dataset::File(file) => file.records.as_ref().map(|records| records.get()),
                _ => None,
            })
            .collect()
    }
    ensure!(
        records(local) == records(remote),
        InlineRecordsRefusal::Reproduction
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_workloads::resolve::options::producer_records::observe_producer_records;

    #[test]
    fn producer_diagnostics_are_opt_in_and_preserve_success_and_noncarrier_errors() {
        observe_inline_records(true);
        assert!(!is_producing());
        let ordinary = with_producer_diagnostics::<()>(|| {
            aiperf_workloads::resolve::config::analysis::parse_config_v2_tree(
                "benchmark: {dataset: {type: file, records: null}}",
            )?;
            Err(anyhow!("ordinary-noncarrier-rich-canary"))
        })
        .unwrap_err();
        assert_eq!(ordinary.to_string(), "ordinary-noncarrier-rich-canary");
        let raw = r#"{ "wide": [18446744073709551616,18446744073709551617] }"#;
        let result = with_producer_diagnostics(|| {
            observe_inline_records(true);
            Ok(serde_json::value::RawValue::from_string(raw.to_owned()).unwrap())
        })
        .unwrap();
        assert_eq!(
            result.get(),
            raw,
            "successful source bytes are never transformed"
        );
        assert!(!is_producing());
    }

    #[test]
    fn producer_diagnostics_observe_bare_authoring_and_preserve_usage_exit_class() {
        let error = with_producer_diagnostics::<()>(|| {
            aiperf_workloads::resolve::config::analysis::parse_config_v2_tree(
                "benchmark: {dataset: {type: file, records: {private-map-canary: []}}}",
            )?;
            Err(aiperf_core::terminal::output::usage_error(
                "private-map-canary",
            ))
        })
        .unwrap_err();
        assert!(aiperf_core::terminal::output::is_usage_error(&error));
        assert!(!format!("{error:#?}").contains("private-map-canary"));
        assert!(!is_producing());
    }

    #[test]
    fn producer_diagnostics_observe_effective_records_without_an_incoming_carrier() {
        for source in ["null", r#"{"private-map-canary":[]}"#] {
            let records = serde_json::value::RawValue::from_string(source.to_owned()).unwrap();
            let error = with_producer_diagnostics::<()>(|| {
                observe_producer_records(Some(&records));
                Err(anyhow!("private-map-canary"))
            })
            .unwrap_err();
            assert_eq!(
                error.to_string().contains("private-map-canary"),
                source == "null"
            );
            assert_eq!(records.get(), source);
            assert!(!is_producing());
        }
    }

    #[test]
    fn producer_diagnostics_nest_once_and_reset_on_unwind() {
        #[derive(Debug, serde::Deserialize)]
        #[allow(dead_code)]
        struct Probe {
            count: u32,
        }
        let error = with_producer_diagnostics::<()>(|| {
            with_producer_diagnostics(|| {
                observe_inline_records(true);
                let fields =
                    serde_json::from_value(serde_json::json!({"count":"private-map-canary"}))
                        .unwrap();
                Err(
                        aiperf_workloads::resolve::config::diagnostics::decode_config_v2_section::<
                            Probe,
                        >("benchmark.dataset", fields)
                        .unwrap_err()
                        .into(),
                    )
            })
        })
        .unwrap_err();
        assert!(
            error.to_string().contains("benchmark.dataset.count"),
            "only the outermost scope may format typed errors"
        );
        assert!(!format!("{error:#?}").contains("private-map-canary"));
        let unwound = std::panic::catch_unwind(|| {
            let _ = with_producer_diagnostics::<()>(|| {
                observe_inline_records(true);
                panic!("synthetic producer unwind");
            });
        });
        assert!(unwound.is_err());
        assert!(!is_producing());
        let next = with_producer_diagnostics::<()>(|| Err(anyhow!("next-producer-rich-canary")))
            .unwrap_err();
        assert_eq!(next.to_string(), "next-producer-rich-canary");
    }

    fn benchmark(plural: bool, records: &str) -> ConfigYamlValue {
        let dataset = format!(r#"{{"type":"file","format":"weka_trace","records":{records}}}"#);
        ConfigYamlValue::parse_json_exact(&if plural {
            format!(r#"{{"datasets":[{dataset}]}}"#)
        } else {
            format!(r#"{{"dataset":{dataset}}}"#)
        })
        .unwrap()
    }

    #[test]
    fn detach_restore_retains_topology_wide_ids_and_owner() {
        for plural in [false, true] {
            for records in [
                r#"[{"hash_ids":[9223372036854775808,9223372036854775809]}]"#,
                r#"{"pool":[{"hash_ids":[18446744073709551616,18446744073709551617]}]}"#,
            ] {
                let mut tree = benchmark(plural, records);
                let original = tree.to_json_text();
                let carrier = detach(&mut tree).unwrap().unwrap();
                assert_eq!(carrier.entry().json(), records);
                assert_eq!(carrier.entry().phase(), InlineRecordsPhase::Authored);
                assert_eq!(
                    carrier.entry().owner(),
                    if plural {
                        InlineRecordsOwner::Datasets
                    } else {
                        InlineRecordsOwner::Dataset
                    }
                );
                assert!(
                    tree.to_plain_value().is_ok(),
                    "only the detached skeleton enters Value"
                );
                restore(&mut tree, &carrier).unwrap();
                assert_eq!(tree.to_json_text(), original);
            }
        }
    }

    #[test]
    fn absent_and_null_records_do_not_emit_a_carrier() {
        for source in [
            r#"{"dataset":{"type":"file","path":"input.json"}}"#,
            r#"{"dataset":{"type":"file","records":null}}"#,
            "{}",
        ] {
            let mut tree = ConfigYamlValue::parse_json_exact(source).unwrap();
            let before = tree.to_json_text();
            assert!(detach(&mut tree).unwrap().is_none());
            assert_eq!(tree.to_json_text(), before);
        }
    }

    #[test]
    fn raw_reproduction_refuses_adjacent_ids_that_value_equality_collapses() {
        let source = "schemaVersion: \"2.0\"\nrandomSeed: 42\nbenchmark:\n  model: m\n  replayEngine: graph\n  tokenizer: {name: builtin}\n  endpoint: {url: http://127.0.0.1:9}\n  dataset: {type: file, format: weka_trace, sampling: sequential, records: [{hash_ids: [18446744073709551616, 18446744073709551617]}]}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n";
        let local =
            aiperf_workloads::resolve::config::materialize::materialize_config_v2_source(source)
                .unwrap()
                .run;
        let mut remote = local.clone();
        let Dataset::File(file) = &mut remote.cfg.datasets.as_mut().unwrap()[0] else {
            panic!("file dataset");
        };
        file.records = Some(
            serde_json::value::RawValue::from_string(
                r#"[{"hash_ids":[18446744073709551617,18446744073709551616]}]"#.to_owned(),
            )
            .unwrap(),
        );
        assert_eq!(
            serde_json::to_value(&local.cfg).unwrap(),
            serde_json::to_value(&remote.cfg).unwrap()
        );
        assert!(verify_raw_reproduces(&local, &remote).is_err());
        verify_raw_reproduces(&local, &local).unwrap();
    }

    #[test]
    fn competing_sources_and_owner_transplant_refuse_without_partial_changes() {
        let mut tree = ConfigYamlValue::parse_json_exact(
            r#"{"dataset":{"type":"file","path":"input.json","records":[1]}}"#,
        )
        .unwrap();
        let before = tree.to_json_text();
        assert!(detach(&mut tree).is_err());
        assert_eq!(tree.to_json_text(), before);
        let carrier = InlineRecords::new(
            InlineRecordsOwner::Dataset,
            InlineRecordsPhase::Authored,
            "[1]",
        )
        .unwrap();
        let mut wrong =
            ConfigYamlValue::parse_json_exact(r#"{"datasets":[{"type":"file"}]}"#).unwrap();
        assert!(restore(&mut wrong, &carrier).is_err());
        assert_eq!(wrong.to_json_text(), r#"{"datasets":[{"type":"file"}]}"#);
        let mut ordinary = benchmark(false, "[1]");
        assert!(restore(&mut ordinary, &carrier).is_err());
    }

    fn weka_run_source(dataset_line: &str) -> String {
        format!(
            "schemaVersion: \"2.0\"\nrandomSeed: 42\nbenchmark:\n  model: m\n  replayEngine: graph\n  tokenizer: {{name: builtin}}\n  endpoint: {{url: http://127.0.0.1:9}}\n  {dataset_line}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n"
        )
    }

    /// Canonical admission refuses a records-bearing dataset whose type is
    /// absent or null-as-absent (it falls through to the synthetic branch,
    /// which rejects records), so the detach seam must refuse identically
    /// rather than repair the authoring with a synthesized type.
    #[test]
    fn detach_requires_the_explicit_type_canonical_admission_demands() {
        for source in [
            r#"{"dataset":{"format":"weka_trace","records":[{"hash_ids":[18446744073709551616]}]}}"#,
            r#"{"dataset":{"type":null,"format":"weka_trace","records":[{"hash_ids":[18446744073709551616]}]}}"#,
            r#"{"datasets":[{"format":"weka_trace","records":[{"hash_ids":[18446744073709551616]}]}]}"#,
        ] {
            let mut tree = ConfigYamlValue::parse_json_exact(source).unwrap();
            let before = tree.to_json_text();
            assert!(detach(&mut tree).is_err(), "{source}");
            assert_eq!(
                tree.to_json_text(),
                before,
                "refusal leaves no partial skeleton"
            );
        }
        // The local source-neutral path refuses the same missing-type
        // authoring, so carrier and local admission stay one policy.
        let source = weka_run_source(
            "dataset: {format: weka_trace, sampling: sequential, records: [{hash_ids: [18446744073709551616]}]}",
        );
        assert!(
            aiperf_workloads::resolve::config::materialize::materialize_config_v2_source(&source)
                .is_err()
        );
    }

    #[test]
    fn authored_dataset_type_rendering_matches_local_and_requires_rendered_file_records() {
        let _scope = aiperf_workloads::resolve::options::config::template::SecretScope::enter();
        for dataset_type in [
            "file",
            "{{ 'file' }}",
            "${W3_DATASET_TYPE:file}",
            "synthetic",
            "{{ 'synthetic' }}",
            "${W3_DATASET_TYPE:synthetic}",
        ] {
            let source = weka_run_source(&format!(
                "dataset: {{type: {}, format: weka_trace, sampling: sequential, records: [{{hash_ids: [18446744073709551616, 18446744073709551617]}}]}}",
                serde_json::to_string(dataset_type).unwrap(),
            ));
            aiperf_workloads::resolve::options::config::env::with_isolated_config_v2_environment_references(|| {
                let local = aiperf_workloads::resolve::config::materialize::materialize_config_v2_source(&source);
                let mut tree = aiperf_workloads::resolve::config::analysis::parse_config_v2_tree(&source).unwrap();
                let carrier = detach(tree.get_mut("benchmark").unwrap()).unwrap().unwrap();
                let mut spec = tree.to_plain_value().unwrap();
                spec["inlineRecords"] = serde_json::to_value(&carrier).unwrap();
                let carried = materialize_spec(&spec, None, None, None);
                if dataset_type.contains("synthetic") {
                    assert!(
                        local.is_err(),
                        "actual canonical lowering must reject non-file records"
                    );
                    assert!(
                        carried
                            .unwrap_err()
                            .to_string()
                            .contains("rendered inline records")
                    );
                } else {
                    let local = local.unwrap().run;
                    let carried = carried.unwrap().run;
                    let Dataset::File(file) = &carried.cfg.datasets.as_ref().unwrap()[0] else {
                        panic!("canonical file dataset required")
                    };
                    assert!(
                        file.records
                            .as_ref()
                            .unwrap()
                            .get()
                            .contains("18446744073709551617")
                    );
                    verify_raw_reproduces(&local, &carried).unwrap();
                }
                if dataset_type != "file" {
                    spec["inlineRecords"] = serde_json::to_value(
                        InlineRecords::new(
                            carrier.entry().owner(),
                            InlineRecordsPhase::Effective,
                            carrier.entry().json(),
                        )
                        .unwrap(),
                    )
                    .unwrap();
                    assert!(
                        materialize_spec(&spec, None, None, None).is_err(),
                        "effective carriage cannot render its type association"
                    );
                }
            });
        }
    }

    /// The carrier carries the effective typed run's records, never the
    /// tree's original backing after a CLI/env source replacement, and the
    /// association rebinds to the tree's final singular/plural spelling.
    #[test]
    fn from_effective_run_carries_effective_records_and_rebinds_owner() {
        let source = weka_run_source(
            "dataset: {type: file, format: weka_trace, sampling: sequential, records: [{hash_ids: [18446744073709551616, 18446744073709551617]}]}",
        );
        let run =
            aiperf_workloads::resolve::config::materialize::materialize_config_v2_source(&source)
                .unwrap()
                .run;
        let Dataset::File(file) = &run.cfg.datasets.as_ref().unwrap()[0] else {
            panic!("file dataset");
        };
        let effective = file.records.as_ref().unwrap().get().to_owned();
        assert!(effective.contains("18446744073709551616"));
        for plural in [false, true] {
            let mut tree = benchmark(plural, r#"[{"hash_ids":[9223372036854775808]}]"#);
            let carrier = from_effective_run(&mut tree, &run).unwrap().unwrap();
            assert_eq!(carrier.entry().json(), effective);
            assert_eq!(carrier.entry().phase(), InlineRecordsPhase::Effective);
            assert_eq!(
                carrier.entry().owner(),
                if plural {
                    InlineRecordsOwner::Datasets
                } else {
                    InlineRecordsOwner::Dataset
                }
            );
            {
                let Some((_owner, dataset)) = dataset_mut(&mut tree).unwrap() else {
                    panic!("dataset owner");
                };
                assert!(dataset.get("records").is_none());
                assert_eq!(
                    dataset.get("type").and_then(ConfigYamlValue::as_str),
                    Some("file")
                );
            }
            restore(&mut tree, &carrier).unwrap();
            let Some((_owner, dataset)) = dataset_mut(&mut tree).unwrap() else {
                panic!("dataset owner");
            };
            assert_eq!(dataset.get("records").unwrap().to_json_text(), effective);
        }
    }

    /// An effective run without records must not leave the tree's original
    /// backing behind: the encoder's section replacement already dropped it,
    /// so a still-present non-null records subtree refuses unchanged.
    #[test]
    fn from_effective_run_without_records_refuses_stale_tree_backing() {
        let source = weka_run_source(
            "dataset: {type: file, format: weka_trace, sampling: sequential, records: [{hash_ids: [7, 8]}]}",
        );
        let mut run =
            aiperf_workloads::resolve::config::materialize::materialize_config_v2_source(&source)
                .unwrap()
                .run;
        let Dataset::File(file) = &mut run.cfg.datasets.as_mut().unwrap()[0] else {
            panic!("file dataset");
        };
        file.records = None;
        for plural in [false, true] {
            let mut tree = benchmark(plural, r#"[{"hash_ids":[7,8]}]"#);
            let before = tree.to_json_text();
            assert!(from_effective_run(&mut tree, &run).is_err());
            assert_eq!(tree.to_json_text(), before);
        }
        // A section already replaced from the effective run carries no
        // records and emits no carrier; a null records member is absence.
        for source in [
            r#"{"dataset":{"type":"file","format":"weka_trace"}}"#,
            r#"{"dataset":{"type":"file","format":"weka_trace","records":null}}"#,
        ] {
            let mut tree = ConfigYamlValue::parse_json_exact(source).unwrap();
            let before = tree.to_json_text();
            assert!(from_effective_run(&mut tree, &run).unwrap().is_none());
            assert_eq!(tree.to_json_text(), before);
        }
    }
}
