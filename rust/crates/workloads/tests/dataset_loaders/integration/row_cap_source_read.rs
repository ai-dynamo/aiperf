// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A row cap bounds the source read only for a loader that returns a prefix.
//!
//! [`LoaderRegistry`] clears `max_rows` before calling a loader for which
//! [`DatasetLoader::row_cap_bounds_source_read`] is false. A filtering loader
//! (`hf_asr`, `exgentic`, the trace loaders) drops rows after the read, so a cap
//! applied to the read itself would remove rows the filter would have kept and
//! change which rows are selected. A prefix loader keeps the cap so a
//! Parquet/CSV read can stop early instead of decoding the corpus for the
//! registry to truncate afterwards.
//!
//! Both halves are pinned here with loaders that record the `max_rows` the
//! registry handed them and read their synthetic source exactly the way
//! `jsonl_or_json_rows` reads Parquet and CSV: they stop at the cap when given
//! one. The filtering loader's first rows are dropped by its filter, so a cap
//! that reached the read would leave nothing to return — the defect the gate
//! prevents.

use std::sync::{Arc, Mutex};

use aiperf_core::rng::RngRoot;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::error::Result;
use aiperf_workloads::dataset::loader::{
    DatasetLoader, DatasetProbe, DatasetSource, LoadConfig, RawRow, RowOrigin,
};
use aiperf_workloads::dataset::loaders::compose::ComposeConfig;
use aiperf_workloads::dataset::loaders::registry::{DatasetFormatRegistration, LoaderRegistry};
use aiperf_workloads::dataset::loaders::{
    BailianTraceDatasetLoader, MooncakeTraceDatasetLoader, SingleTurnComposer,
};
use serde_json::json;

/// A loader over a synthetic row source.
///
/// `load` reads the source the way the shared Parquet/CSV reader does: it stops
/// at `config.max_rows` when the registry passes one. Rows whose index is in
/// `filtered_out` are dropped after the read, which is what makes a read cap
/// unsafe for a filtering loader.
struct CapProbeLoader {
    name: &'static str,
    /// Whether this loader returns a prefix of its source without dropping rows.
    prefix: bool,
    /// Number of rows the source holds.
    source_rows: usize,
    /// Source indices the loader's filter drops after the read.
    filtered_out: &'static [usize],
    /// The `max_rows` the registry handed the loader, if it was called.
    seen_max_rows: Mutex<Option<Option<usize>>>,
    /// The `max_rows` carried by the loader's `DatasetSource`, if it was called.
    seen_source_max_rows: Mutex<Option<Option<usize>>>,
    /// Source indices the loader returned after filtering.
    returned: Mutex<Vec<usize>>,
}

#[async_trait::async_trait]
impl DatasetLoader for CapProbeLoader {
    fn name(&self) -> &str {
        self.name
    }

    fn can_load(&self, _probe: &DatasetProbe) -> bool {
        false
    }

    fn row_cap_bounds_source_read(&self) -> bool {
        self.prefix
    }

    async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
        *self.seen_max_rows.lock().unwrap() = Some(config.max_rows);
        *self.seen_source_max_rows.lock().unwrap() = Some(match &config.source {
            DatasetSource::HuggingFace { max_rows, .. } => *max_rows,
            _ => None,
        });
        // A row-oriented source reader stops at the cap when it is handed one;
        // this mirrors `jsonl_or_json_rows` for Parquet and CSV. A Hugging Face
        // source carries its own fetch cap, which `load_public_rows` reads
        // instead of `LoadConfig::max_rows`.
        let read_cap = match &config.source {
            DatasetSource::HuggingFace { max_rows, .. } => *max_rows,
            _ => config.max_rows,
        };
        let read = read_cap.map_or(self.source_rows, |cap| cap.min(self.source_rows));
        let mut returned = Vec::new();
        let mut rows = Vec::new();
        for index in 0..read {
            if self.filtered_out.contains(&index) {
                continue;
            }
            returned.push(index);
            rows.push(RawRow {
                source_scope: None,
                value: json!({ "text": format!("row {index}") }),
                wire: None,
                session_id: None,
                group_key: None,
                typed: None,
                origin: RowOrigin::Inline { index },
            });
        }
        *self.returned.lock().unwrap() = returned;
        Ok(rows)
    }
}

#[test]
fn registration_refuses_a_source_cap_when_the_composer_owns_the_bound() {
    struct InvalidCapPair;

    #[async_trait::async_trait]
    impl DatasetLoader for InvalidCapPair {
        fn name(&self) -> &str {
            "invalid-cap-pair"
        }
        fn can_load(&self, _probe: &DatasetProbe) -> bool {
            false
        }
        fn row_cap_bounds_source_read(&self) -> bool {
            true
        }
        fn row_cap_applies_before_compose(&self) -> bool {
            false
        }
        async fn load(&self, _config: &LoadConfig) -> Result<Vec<RawRow>> {
            panic!("an invalid capability pair must be refused before any read")
        }
    }
    let mut registry = LoaderRegistry::new();
    let error = registry
        .register(DatasetFormatRegistration::new(
            Arc::new(InvalidCapPair),
            Arc::new(SingleTurnComposer),
        ))
        .expect_err("the capability invariant must be enforced");
    assert!(error.to_string().contains("composer owns the bound"));
    assert_eq!(registry.names().len(), 0);
}

#[tokio::test]
async fn a_cursorless_loader_refuses_windowed_loading_instead_of_repeating_the_corpus() {
    let loader = CapProbeLoader {
        name: "cursorless",
        prefix: false,
        source_rows: 4,
        filtered_out: &[],
        seen_max_rows: Mutex::new(None),
        seen_source_max_rows: Mutex::new(None),
        returned: Mutex::new(Vec::new()),
    };
    let error = loader
        .load_window(&LoadConfig::new(DatasetSource::Inline(json!([]))), 2)
        .await
        .expect_err("the default method has no cursor to advance");
    // The default is a plugin-contract failure, not invalid dataset content:
    // the loader has no cursor to advance, so windowing it is a loader bug.
    let diagnostic = error.to_string();
    assert!(diagnostic.contains("cursorless"), "{diagnostic}");
    assert!(diagnostic.contains("plugin contract"), "{diagnostic}");
    assert!(!diagnostic.contains("invalid dataset"), "{diagnostic}");
    assert_eq!(*loader.seen_max_rows.lock().unwrap(), None);
}

/// Drive one `max_rows = max_rows` load through the real registry and return
/// what the loader saw, what it returned, and how many conversations survived.
async fn run(
    loader: Arc<CapProbeLoader>,
    max_rows: usize,
) -> (Option<Option<usize>>, Vec<usize>, usize) {
    let mut registry = LoaderRegistry::new();
    registry
        .register(DatasetFormatRegistration::new(
            loader.clone(),
            Arc::new(SingleTurnComposer),
        ))
        .unwrap();
    let mut load = LoadConfig::new(DatasetSource::Inline(json!([])));
    load.max_rows = Some(max_rows);
    let dataset = registry
        .build_dataset(
            Some(loader.name),
            &load,
            &ComposeConfig::new("model", RngRoot::new(Some(1))),
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();
    let seen = *loader.seen_max_rows.lock().unwrap();
    let returned = loader.returned.lock().unwrap().clone();
    (seen, returned, dataset.conversations().len())
}

/// Drive one `max_rows = max_rows` load over a Hugging Face source through the
/// real registry and return what the loader saw on both cap channels, what it
/// returned, and how many conversations survived.
async fn run_hf(
    loader: Arc<CapProbeLoader>,
    max_rows: usize,
) -> (
    Option<Option<usize>>,
    Option<Option<usize>>,
    Vec<usize>,
    usize,
) {
    let mut registry = LoaderRegistry::new();
    registry
        .register(DatasetFormatRegistration::new(
            loader.clone(),
            Arc::new(SingleTurnComposer),
        ))
        .unwrap();
    let mut load = LoadConfig::new(DatasetSource::HuggingFace {
        dataset: "namespace/name".to_owned(),
        config: "default".to_owned(),
        split: "train".to_owned(),
        max_rows: Some(max_rows),
        revision: None,
    });
    load.max_rows = Some(max_rows);
    let dataset = registry
        .build_dataset(
            Some(loader.name),
            &load,
            &ComposeConfig::new("model", RngRoot::new(Some(1))),
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();
    let seen = *loader.seen_max_rows.lock().unwrap();
    let seen_source = *loader.seen_source_max_rows.lock().unwrap();
    let returned = loader.returned.lock().unwrap().clone();
    (seen, seen_source, returned, dataset.conversations().len())
}

/// A filtering loader must receive `max_rows = None`, so its filter sees rows
/// past the configured cap and the registry truncates the filtered output.
#[tokio::test]
async fn a_filtering_loader_gets_no_read_cap_and_keeps_rows_past_it() {
    let loader = Arc::new(CapProbeLoader {
        name: "cap_probe_filtering",
        prefix: false,
        source_rows: 8,
        // The first four source rows are dropped by the filter, so a read cap
        // of 3 would leave the loader nothing to return.
        filtered_out: &[0, 1, 2, 3],
        seen_max_rows: Mutex::new(None),
        seen_source_max_rows: Mutex::new(None),
        returned: Mutex::new(Vec::new()),
    });

    let (seen, returned, conversations) = run(loader, 3).await;

    assert_eq!(
        seen,
        Some(None),
        "a filtering loader must receive max_rows = None"
    );
    assert!(
        returned.contains(&4),
        "the filter must see rows past the cap, got {returned:?}"
    );
    assert_eq!(
        conversations, 3,
        "the registry truncates the filtered output itself"
    );
}

/// A prefix loader keeps the cap so the source read stops early.
#[tokio::test]
async fn a_prefix_loader_gets_the_read_cap() {
    let loader = Arc::new(CapProbeLoader {
        name: "cap_probe_prefix",
        prefix: true,
        source_rows: 8,
        filtered_out: &[],
        seen_max_rows: Mutex::new(None),
        seen_source_max_rows: Mutex::new(None),
        returned: Mutex::new(Vec::new()),
    });

    let (seen, returned, conversations) = run(loader, 3).await;

    assert_eq!(
        seen,
        Some(Some(3)),
        "a prefix loader must receive the configured cap"
    );
    assert_eq!(returned, vec![0, 1, 2], "the read stops at the cap");
    assert_eq!(conversations, 3);
}

/// The trace loaders that filter rows keep the default (no read cap).
#[test]
fn filtering_trace_loaders_do_not_bound_the_source_read() {
    assert!(!MooncakeTraceDatasetLoader.row_cap_bounds_source_read());
    assert!(!BailianTraceDatasetLoader.row_cap_bounds_source_read());
}

/// A Hugging Face source carries its own fetch cap, and a filtering loader must
/// not see it either: `load_public_rows` reads that field, so clearing only
/// `LoadConfig::max_rows` would leave the fetch truncated before the filter and
/// the load would return fewer rows than the author asked for.
#[tokio::test]
async fn a_filtering_loader_gets_no_hugging_face_source_cap() {
    let loader = Arc::new(CapProbeLoader {
        name: "cap_probe_filtering_hf",
        prefix: false,
        source_rows: 8,
        filtered_out: &[0, 1, 2, 3],
        seen_max_rows: Mutex::new(None),
        seen_source_max_rows: Mutex::new(None),
        returned: Mutex::new(Vec::new()),
    });

    let (seen, seen_source, returned, conversations) = run_hf(loader, 3).await;

    assert_eq!(
        seen,
        Some(None),
        "a filtering loader must receive max_rows = None"
    );
    assert_eq!(
        seen_source,
        Some(None),
        "the Hugging Face source cap must be cleared too, or the fetch stops \
         before the filter"
    );
    assert!(
        returned.contains(&4),
        "the filter must see rows past the cap, got {returned:?}"
    );
    assert_eq!(
        conversations, 3,
        "the registry truncates the filtered output itself"
    );
}

/// A prefix loader keeps both caps on a Hugging Face source, so the fetch still
/// stops after the configured number of rows.
#[tokio::test]
async fn a_prefix_loader_keeps_the_hugging_face_source_cap() {
    let loader = Arc::new(CapProbeLoader {
        name: "cap_probe_prefix_hf",
        prefix: true,
        source_rows: 8,
        filtered_out: &[],
        seen_max_rows: Mutex::new(None),
        seen_source_max_rows: Mutex::new(None),
        returned: Mutex::new(Vec::new()),
    });

    let (seen, seen_source, returned, conversations) = run_hf(loader, 3).await;

    assert_eq!(seen, Some(Some(3)));
    assert_eq!(
        seen_source,
        Some(Some(3)),
        "a prefix loader keeps the fetch cap"
    );
    assert_eq!(returned, vec![0, 1, 2], "the read stops at the cap");
    assert_eq!(conversations, 3);
}
