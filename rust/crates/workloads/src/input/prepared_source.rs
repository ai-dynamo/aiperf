// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime-only substitutions for worker-local landed sources.
//!
//! A controller always sends the canonical, authored [`BenchmarkRun`].  A
//! cross-host worker may need to land a file source locally before opening it;
//! that location and its cleanup owner are deliberately non-serializable and
//! never alter the request retained for reports or exports.

use std::any::Any;
use std::borrow::Cow;
use std::path::PathBuf;
use std::sync::Arc;

use aiperf_core::config::model::BenchmarkRun;
use aiperf_core::config::model::dataset::Dataset;
use anyhow::{Context, Result, anyhow, ensure};
use serde_json::value::RawValue;

#[derive(Clone)]
struct PreparedSourceOverride {
    path: PathBuf,
    replay_root: Option<PathBuf>,
    /// Owns the worker-local source until execution has drained.  `Any` keeps
    /// the landing mechanism out of the canonical runtime vocabulary while
    /// preventing this value from ever becoming serializable wire state.
    _landing_guard: Arc<dyn Any + Send + Sync>,
}

impl std::fmt::Debug for PreparedSourceOverride {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PreparedSourceOverride")
            .field("path", &self.path)
            .field("replay_root", &self.replay_root)
            .finish_non_exhaustive()
    }
}

/// Worker-local landed source path for the one finite dataset a run permits.
///
/// This intentionally does not implement serde.  It can be built only after
/// authenticated worker registration and is consumed only during source
/// preparation.
#[derive(Clone, Default)]
pub struct PreparedSourceOverrides {
    landed_file: Option<PreparedSourceOverride>,
    // The phase layer owns the snapshot and depends on this crate. Keep its
    // verified value opaque here rather than introducing a dependency cycle.
    prepared_corpus_snapshot: Option<Arc<dyn Any + Send + Sync>>,
    /// Independently restored exact credential provenance (env/file/slot
    /// delivery). Runtime-only: never serialized, never derived from heuristic
    /// header names, and printed by `SecretValues`' redacted `Debug` only.
    secret_values: aiperf_core::model::exchange::redact::SecretValues,
    /// The recorded-corpus digest the controller planned against, restored
    /// from the authenticated worker admission. Runtime-only: a worker
    /// recomputes it from its own acquisition and refuses any difference.
    expected_recorded_corpus_digest: Option<crate::graph::recorded_agent::RecordedCorpusDigest>,
}

impl std::fmt::Debug for PreparedSourceOverrides {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut value = formatter.debug_struct("PreparedSourceOverrides");
        value
            .field("landed_file", &self.landed_file)
            .field("secret_values", &self.secret_values);
        if self.prepared_corpus_snapshot.is_some() {
            value.field("has_prepared_corpus_snapshot", &true);
        }
        value.finish()
    }
}

fn canonical_file_dataset(run: &BenchmarkRun) -> Result<&Dataset> {
    let datasets = run
        .cfg
        .datasets
        .as_ref()
        .ok_or_else(|| anyhow!("prepared source override requires run.cfg.datasets"))?;
    let [dataset] = datasets.as_slice() else {
        anyhow::bail!("prepared source override requires exactly one run.cfg.datasets entry");
    };
    if !matches!(dataset, Dataset::File(_) | Dataset::AgentTasks(_)) {
        anyhow::bail!("prepared source override requires the canonical dataset to be file-backed");
    }
    Ok(dataset)
}

impl PreparedSourceOverrides {
    /// Retain one verified HTTP corpus snapshot through teardown.
    ///
    /// The caller must supply the decoded value verified against the controller
    /// announcement. Execution consumes this value and never reopens the landed
    /// archive, so no landing path or guard is retained: the caller may delete
    /// its pod-local copy as soon as verification has finished.
    pub fn attach_prepared_corpus(
        &mut self,
        snapshot: impl Any + Send + Sync + 'static,
    ) -> Result<()> {
        ensure!(
            self.prepared_corpus_snapshot.is_none(),
            "prepared corpus snapshot must be installed once"
        );
        self.prepared_corpus_snapshot = Some(Arc::new(snapshot));
        Ok(())
    }

    /// Borrow the exact verified snapshot without reopening the landed archive.
    ///
    /// Missing values and owner-type mismatches are hard errors, not permission
    /// to fall back to an unverified file read or authored-source preparation.
    pub fn prepared_corpus_snapshot<T: Any + Send + Sync>(&self) -> Result<&T> {
        self.prepared_corpus_snapshot
            .as_ref()
            .context("HTTP prepared corpus snapshot was not installed before execution")?
            .downcast_ref::<T>()
            .with_context(|| {
                format!(
                    "HTTP prepared corpus snapshot type mismatch: expected {}",
                    std::any::type_name::<T>()
                )
            })
    }

    /// Build one file-source override and retain its landing guard for the
    /// lifetime of every clone used by execution preparation.
    pub fn landed_file(
        path: PathBuf,
        replay_root: Option<PathBuf>,
        landing_guard: impl Any + Send + Sync + 'static,
    ) -> Result<Self> {
        ensure!(
            !path.as_os_str().is_empty(),
            "landed file source path cannot be empty"
        );
        Ok(Self {
            landed_file: Some(PreparedSourceOverride {
                path,
                replay_root,
                _landing_guard: Arc::new(landing_guard),
            }),
            ..Self::default()
        })
    }

    /// Attach independently restored exact credential provenance, unioned with
    /// any values already attached so layered restoration never drops one
    /// delivery's secrets when another is seeded later.
    #[must_use]
    pub fn with_secret_values(
        mut self,
        values: aiperf_core::model::exchange::redact::SecretValues,
    ) -> Self {
        self.merge_secret_values(&values);
        self
    }

    /// Union independently restored exact credential provenance into this
    /// carrier in place.
    pub fn merge_secret_values(
        &mut self,
        values: &aiperf_core::model::exchange::redact::SecretValues,
    ) {
        self.secret_values = self.secret_values.union(values);
    }

    /// Attach the recorded-corpus digest the controller planned against.
    #[must_use]
    pub fn with_expected_recorded_corpus_digest(
        mut self,
        digest: Option<crate::graph::recorded_agent::RecordedCorpusDigest>,
    ) -> Self {
        self.expected_recorded_corpus_digest = digest;
        self
    }

    /// The recorded-corpus digest the controller planned against, if any.
    #[must_use]
    pub fn expected_recorded_corpus_digest(
        &self,
    ) -> Option<crate::graph::recorded_agent::RecordedCorpusDigest> {
        self.expected_recorded_corpus_digest
    }

    /// Borrow the independently restored exact credential provenance.
    #[must_use]
    pub fn secret_values(&self) -> &aiperf_core::model::exchange::redact::SecretValues {
        &self.secret_values
    }

    /// Return a preparation-only replacement for one canonical dataset source.
    ///
    /// No override yields `Ok(None)`. An override requires the run's sole file
    /// dataset; synthetic/public/missing sources fail closed rather than silently
    /// opening a different source.
    pub fn dataset_input_for(&self, run: &BenchmarkRun) -> Result<Option<Box<RawValue>>> {
        if self.landed_file.is_none() {
            return Ok(None);
        }
        let dataset = self.dataset_for_preparation(run, canonical_file_dataset(run)?)?;
        let encoded = serde_json::to_string(&dataset)
            .context("serializing worker-local prepared file source")?;
        RawValue::from_string(encoded)
            .map(Some)
            .map_err(|error| anyhow!("encoding worker-local prepared file source: {error}"))
    }

    /// Return a loader-only dataset value.  This is the typed form used by
    /// worker-local preflight, which must inspect the landed source without
    /// ever projecting it onto the canonical benchmark run.
    pub fn dataset_for_preparation(
        &self,
        run: &BenchmarkRun,
        authored: &Dataset,
    ) -> Result<Dataset> {
        let Some(override_) = &self.landed_file else {
            return Ok(authored.clone());
        };
        let canonical = canonical_file_dataset(run)?;
        let canonical_json = serde_json::to_vec(canonical)
            .context("serializing canonical dataset for prepared-source identity")?;
        let authored_json = serde_json::to_vec(authored)
            .context("serializing supplied dataset for prepared-source identity")?;
        ensure!(
            authored_json == canonical_json,
            "prepared file dataset override does not match the canonical run dataset"
        );
        if let Dataset::AgentTasks(tasks) = canonical {
            ensure!(
                override_.replay_root.is_none(),
                "agent task sources cannot carry a replay root"
            );
            let mut tasks = tasks.clone();
            tasks.source.instructions = override_.path.clone();
            return Ok(Dataset::AgentTasks(tasks));
        }
        let Dataset::File(file) = canonical else {
            anyhow::bail!(
                "prepared source override requires the canonical dataset to be file-backed"
            );
        };
        let mut file = file.clone();
        file.path = Some(override_.path.to_string_lossy().into_owned());
        if let Some(replay_root) = &override_.replay_root {
            file.graph.get_or_insert_with(Default::default).replay_root = Some(replay_root.clone());
        }
        Ok(Dataset::File(file))
    }
}

/// Produce the raw source for a loader, borrowing the authored text unless the
/// runtime holds a typed landed-source override.
pub fn dataset_input_for_preparation<'a>(
    overrides: &PreparedSourceOverrides,
    run: &BenchmarkRun,
    authored: &'a RawValue,
) -> Result<Cow<'a, RawValue>> {
    match overrides.dataset_input_for(run)? {
        Some(override_) => Ok(Cow::Owned(override_)),
        // `authored` is already a validated `RawValue`, so borrowing it avoids
        // both the copy and any re-validation of the text.
        None => Ok(Cow::Borrowed(authored)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn file_dataset(path: &str) -> Dataset {
        serde_json::from_value(json!({
            "type": "file",
            "path": path,
            "sampling": "sequential",
            "options": {},
        }))
        .expect("file dataset")
    }

    fn run_with_datasets(datasets: Vec<Dataset>) -> BenchmarkRun {
        let cfg = aiperf_core::config::model::BenchmarkConfig {
            datasets: Some(datasets),
            ..Default::default()
        };
        BenchmarkRun {
            benchmark_id: "run-1".to_owned(),
            artifact_dir: PathBuf::from("/tmp/aiperf-prepared-source-test"),
            cfg,
            cli_command: None,
            label: String::new(),
            random_seed: None,
            planned_replay_traces: Default::default(),
            authored_corpus_bounds: None,
            sweep_id: None,
            trial: 0,
            variation: None,
            variables: Default::default(),
        }
    }

    #[test]
    fn prepared_corpus_snapshot_is_shared_and_type_checked_without_debug_disclosure() {
        let mut overrides = PreparedSourceOverrides::default();
        assert!(overrides.prepared_corpus_snapshot::<String>().is_err());
        overrides
            .attach_prepared_corpus(String::from("private corpus contents"))
            .unwrap();
        let clone = overrides.clone();
        assert!(std::ptr::eq(
            overrides.prepared_corpus_snapshot::<String>().unwrap(),
            clone.prepared_corpus_snapshot::<String>().unwrap(),
        ));
        let error = clone.prepared_corpus_snapshot::<Vec<u8>>().unwrap_err();
        assert!(error.to_string().contains(std::any::type_name::<Vec<u8>>()));
        assert!(!format!("{clone:?}").contains("private corpus contents"));
    }

    #[test]
    fn agent_task_override_is_preparation_only_and_has_no_replay_root() {
        let authored: Dataset = serde_json::from_value(json!({
            "type": "agent_tasks", "source": {"instructions": "/controller/tasks.jsonl"}
        }))
        .unwrap();
        let run = run_with_datasets(vec![authored.clone()]);
        let overrides =
            PreparedSourceOverrides::landed_file(PathBuf::from("/worker/tasks.jsonl"), None, ())
                .unwrap();
        let prepared = overrides.dataset_for_preparation(&run, &authored).unwrap();
        let Dataset::AgentTasks(prepared) = prepared else {
            panic!("agent tasks");
        };
        assert_eq!(
            prepared.source.instructions,
            PathBuf::from("/worker/tasks.jsonl")
        );
        assert_eq!(
            serde_json::to_value(&run.cfg.datasets.as_ref().unwrap()[0]).unwrap(),
            serde_json::to_value(&authored).unwrap()
        );
        let invalid = PreparedSourceOverrides::landed_file(
            PathBuf::from("/worker/tasks.jsonl"),
            Some(PathBuf::from("/worker/replay")),
            (),
        )
        .unwrap();
        assert!(invalid.dataset_for_preparation(&run, &authored).is_err());
    }

    #[test]
    fn override_entries_are_runtime_only() {
        let overrides =
            PreparedSourceOverrides::landed_file(PathBuf::from("/worker/source.jsonl"), None, ())
                .expect("override");
        assert!(overrides.landed_file.is_some());
    }

    #[test]
    fn authored_dataset_input_is_borrowed_verbatim() {
        let overrides = PreparedSourceOverrides::default();
        let run = run_with_datasets(vec![file_dataset("/authored.jsonl")]);
        let authored = RawValue::from_string(
            r#"{"type":"file","path":"/authored.jsonl","sampling":"sequential","options":{},"records":[{"a":1}]}"#
                .to_owned(),
        )
        .expect("authored raw value");
        let source = dataset_input_for_preparation(&overrides, &run, &authored)
            .expect("authored source resolves");
        assert!(matches!(&source, Cow::Borrowed(_)));
        assert_eq!(source.get(), authored.get());
    }

    #[test]
    fn cloned_overrides_retain_the_landed_source_guard() {
        let overrides =
            PreparedSourceOverrides::landed_file(PathBuf::from("/worker/source.jsonl"), None, ())
                .expect("override");
        let clone = overrides.clone();
        assert_eq!(
            clone.landed_file.expect("landed file").path,
            PathBuf::from("/worker/source.jsonl")
        );
    }

    #[test]
    fn override_requires_exactly_one_canonical_file_dataset() {
        let overrides =
            PreparedSourceOverrides::landed_file(PathBuf::from("/worker/source.jsonl"), None, ())
                .expect("override");
        let run = run_with_datasets(vec![
            file_dataset("/authored-a.jsonl"),
            file_dataset("/authored-b.jsonl"),
        ]);

        let error = overrides
            .dataset_input_for(&run)
            .expect_err("multiple datasets reject");

        assert!(error.to_string().contains("exactly one"));
    }

    #[test]
    fn override_rejects_an_unrelated_file_dataset_argument() {
        let overrides =
            PreparedSourceOverrides::landed_file(PathBuf::from("/worker/source.jsonl"), None, ())
                .expect("override");
        let run = run_with_datasets(vec![file_dataset("/authored.jsonl")]);

        let error = overrides
            .dataset_for_preparation(&run, &file_dataset("/unrelated.jsonl"))
            .expect_err("unrelated dataset rejects");

        assert!(error.to_string().contains("canonical"));
    }

    #[test]
    fn override_replaces_only_the_canonical_file_dataset() {
        let overrides =
            PreparedSourceOverrides::landed_file(PathBuf::from("/worker/source.jsonl"), None, ())
                .expect("override");
        let run = run_with_datasets(vec![file_dataset("/authored.jsonl")]);
        let authored = run.cfg.datasets.as_ref().expect("datasets")[0].clone();

        let prepared = overrides
            .dataset_for_preparation(&run, &authored)
            .expect("canonical dataset accepts");

        let Dataset::File(prepared) = prepared else {
            panic!("prepared dataset remains file-backed");
        };
        assert_eq!(prepared.path.as_deref(), Some("/worker/source.jsonl"));
    }

    #[test]
    fn secret_values_default_empty_union_preserves_every_delivery() {
        let overrides = PreparedSourceOverrides::default();
        assert!(overrides.secret_values().is_empty());

        let overrides = overrides.with_secret_values(
            aiperf_core::model::exchange::redact::SecretValues::new(["tenant-canary-a".to_owned()]),
        );
        // Union, not replace: a second delivery keeps the first one's values.
        let overrides = overrides.with_secret_values(
            aiperf_core::model::exchange::redact::SecretValues::new(["tenant-canary-b".to_owned()]),
        );
        assert!(overrides.secret_values().contains_text("tenant-canary-a"));
        assert!(overrides.secret_values().contains_text("tenant-canary-b"));
        assert!(!overrides.secret_values().contains_text("unrelated"));

        let mut merged = PreparedSourceOverrides::default();
        merged.merge_secret_values(overrides.secret_values());
        assert!(merged.secret_values().contains_text("tenant-canary-a"));
        assert!(merged.secret_values().contains_text("tenant-canary-b"));
    }

    #[test]
    fn secret_values_never_leak_through_debug_or_clone() {
        let canary = "tenant-canary-debug-0123456789";
        let overrides = PreparedSourceOverrides::default().with_secret_values(
            aiperf_core::model::exchange::redact::SecretValues::new([canary.to_owned()]),
        );
        assert!(!format!("{overrides:?}").contains(canary));
        let clone = overrides.clone();
        assert!(clone.secret_values().contains_text(canary));
        assert!(!format!("{clone:?}").contains(canary));
    }
}
