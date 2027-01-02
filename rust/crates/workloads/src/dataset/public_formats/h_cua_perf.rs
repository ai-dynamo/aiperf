// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `h_cua_perf` public dataset: H CUA Perf computer-use agent traces
//! (`Hcompany/h_cua_perf`, 477 trajectories / 18,224 requests, CC BY 4.0).
//!
//! The loader ports the oracle's `h_cua_perf` (ai-dynamo/aiperf#1449, commit `a8e3dc7c`, pinned oracle `30e1005d6`) and supports screenshot windows, `uuid_cache` and
//! `disable_structured_output` shaping, and `assistant_responses: "recorded"` (ai-dynamo/aiperf#1482, commit `9747baed`).
//! It downloads the manifest and zstd-compressed Mooncake trace through the
//! shared Hugging Face cache, verifies the trace's SHA-256 against the
//! manifest, plans trajectory selection before reading records, and streams
//! the selected prefix. Each trajectory applies screenshot windows, UUID
//! references and structured-output stripping in that order. The Mooncake
//! composer groups selected records with `MessageArrayWithResponses`;
//! recorded delays honor `--inter-turn-delay-cap-seconds`.

mod processing;

use std::path::{Path, PathBuf};

use crate::dataset::error::{DatasetError, Result};
use crate::dataset::huggingface::download_dataset_file;
use crate::dataset::loader::{DatasetLoader, DatasetProbe, LoadConfig, RawRow};
use crate::dataset::loaders::MooncakeTraceDatasetLoader;
use async_trait::async_trait;
use processing::{
    HCuaPerfFilters, comma_grouped, read_manifest, read_selected_trace, select_trace_lengths,
};
use serde_json::Value;
use sha2::Digest;

use crate::dataset::loader::DatasetSource;
use bytes::Bytes;

/// Headroom over the authored bytes of the selected records. The selection is
/// carried as its authored JSONL bytes (~1.0x on disk), not as a parsed
/// `Value` tree, so the estimate is conservative by roughly that factor; it
/// leaves room for the per-trajectory tree a reshaping filter builds while it
/// re-serializes. The Python oracle's `LIVE_OBJECT_FACTOR` instrument measures
/// 1.4 to 1.7 live bytes per on-disk byte for its parsed whole-selection tree.
const SELECTION_MEMORY_FACTOR: f64 = 2.0;

/// Repository file names within the HF dataset repository (oracle class
/// attributes `hf_filename` / `hf_manifest_filename`).
const TRACE_FILENAME: &str = "h_cua.jsonl.zst";
const MANIFEST_FILENAME: &str = "h_cua.meta.json";

/// Replay `Hcompany/h_cua_perf` or a manifest-backed local build as Mooncake.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct HCuaPerfDatasetLoader;

/// Wrap a manifest/selection/read failure the way the oracle's `load_dataset`
/// wraps its `KeyError`/`ValueError`/`ZstdError` arm: `DatasetLoaderError(
/// f"HCuaPerf: {e}")`. Integrity and fetch errors already carry their own
/// context and pass through.
fn tagged(error: DatasetError) -> DatasetError {
    // Re-tag the bare message rather than nesting the `invalid dataset: `
    // Display prefix twice.
    match error {
        DatasetError::Validation(message) => {
            DatasetError::Validation(format!("HCuaPerf: {message}"))
        }
        other => DatasetError::Validation(format!("HCuaPerf: {other}")),
    }
}

impl HCuaPerfDatasetLoader {
    /// Local builds carry their own shape: the manifest is a lookup, never a
    /// filtered/entry-capped plan, and records retain the trace's file order.
    async fn load_local(config: &LoadConfig, trace: &Path) -> Result<Vec<RawRow>> {
        let trace_name = trace
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| {
                DatasetError::Validation("HCuaPerf: trace filename must be UTF-8".to_owned())
            })?;
        let base = trace_name.strip_suffix(".zst").unwrap_or(trace_name);
        let base = base.strip_suffix(".jsonl").unwrap_or(base);
        let manifest_path = trace.with_file_name(format!("{base}.meta.json"));
        if !manifest_path.is_file() {
            return Err(DatasetError::Validation(format!(
                "HCuaPerf: {} not found beside {trace_name}",
                manifest_path.display()
            )));
        }
        let manifest = read_manifest(&manifest_path).map_err(tagged)?;
        Self::warn_if_selection_exceeds_memory(
            &manifest,
            &manifest.session_turns,
            "; derive a smaller build",
        );
        let trace_name = trace_name.to_owned();
        let trace = trace.to_owned();
        let selected = tokio::task::spawn_blocking(move || {
            Self::verify_trace(manifest.sha256.as_ref(), &trace, &trace_name, "")?;
            read_selected_trace(&trace, &manifest.session_turns, &HCuaPerfFilters::default())
        })
        .await
        .map_err(|error| DatasetError::Validation(format!("dataset selection task: {error}")))?
        .map_err(tagged)?;
        let mut delegated = config.clone();
        // The selected rows are handed over as their authored bytes: the
        // Mooncake loader parses each record once, so a `Value` array here
        // would add a full decode of the corpus plus a re-serialization of it
        // before that parse.
        delegated.source = DatasetSource::Bytes(Bytes::from(selected.lines));
        MooncakeTraceDatasetLoader.load(&delegated).await
    }

    /// Fetch the manifest and the trace file into the Hub cache (oracle
    /// `_load_hf_dataset`): `hf_hub_download` caches the 2.5 GB file across
    /// runs; a `datasets`-library load would re-stream it every run
    /// (streaming) or write a 9 GB Arrow copy.
    async fn fetch(endpoint: &str, dataset: &str, revision: &str) -> Result<(PathBuf, PathBuf)> {
        let endpoint = endpoint.to_owned();
        let revision = revision.to_owned();
        let fetch_dataset = dataset.to_owned();
        tokio::task::spawn_blocking(move || {
            let manifest =
                download_dataset_file(&endpoint, &fetch_dataset, &revision, MANIFEST_FILENAME)?;
            let trace =
                download_dataset_file(&endpoint, &fetch_dataset, &revision, TRACE_FILENAME)?;
            Ok::<_, DatasetError>((manifest, trace))
        })
        .await
        .map_err(|error| DatasetError::Validation(format!("dataset download task: {error}")))?
        .map_err(|error| {
            // An offline cache miss already carries its own remedy
            // (`reject_offline_cache_miss`); the gated-repository guidance
            // would point at the wrong fix for it.
            if error
                .to_string()
                .contains("HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE is set")
            {
                return error;
            }
            // Oracle `BaseHFDatasetLoader.load_dataset` wraps fetch failures
            // with the gated-repository guidance.
            // The trailing period the oracle's format adds is dropped from the
            // inner message's own terminator to avoid a doubled one.
            let inner = error.to_string();
            DatasetError::Validation(format!(
                "Failed to load HuggingFace dataset '{dataset}': {}. \
                 If the dataset is gated, authenticate with 'uv run hf auth login' \
                 and accept the terms on the dataset's HuggingFace page.",
                inner.trim_end_matches('.')
            ))
        })
    }

    /// The manifest names the sha256 of the trace it describes; any other
    /// file is refused (oracle `_verify_trace`).
    fn verify_trace(
        digests: Option<&serde_json::Map<String, Value>>,
        trace: &Path,
        trace_name: &str,
        mismatch_hint: &str,
    ) -> Result<()> {
        let expected = digests
            .and_then(|digests| digests.get(trace_name))
            .and_then(Value::as_str);
        let Some(expected) = expected.filter(|value| !value.is_empty()) else {
            return Err(DatasetError::Validation(format!(
                "the manifest carries no sha256 for {trace_name}"
            )));
        };
        let mut hasher = sha2::Sha256::new();
        std::io::copy(
            &mut std::fs::File::open(trace).map_err(DatasetError::Io)?,
            &mut hasher,
        )
        .map_err(DatasetError::Io)?;
        let actual = format!("{:x}", hasher.finalize());
        if actual != expected {
            return Err(DatasetError::Validation(format!(
                "{trace_name} does not match the manifest \
                 (sha256 {}, manifest says {}){mismatch_hint}",
                &actual[..12.min(actual.len())],
                &expected[..12.min(expected.len())],
            )));
        }
        Ok(())
    }

    /// The selection is held in memory as its authored bytes; say so before
    /// the read when it will not fit (oracle
    /// `_warn_if_selection_exceeds_memory`).
    fn warn_if_selection_exceeds_memory(
        manifest: &processing::Manifest,
        plan: &[(String, u64)],
        hint: &str,
    ) {
        let (Some(size_mb), Some(num_turns)) = (manifest.size_mb, manifest.num_turns) else {
            return;
        };
        if size_mb == 0.0 || num_turns == 0 {
            return;
        }
        let planned: u64 = plan.iter().map(|(_, n)| *n).sum();
        let estimate = size_mb * 1e6 * planned as f64 / num_turns as f64 * SELECTION_MEMORY_FACTOR;
        let Some(available) = available_memory_bytes() else {
            return;
        };
        if estimate > available as f64 {
            tracing::warn!(
                "HCuaPerf: the {} selected requests need about {:.1} GB of RAM to hold \
                 and {:.1} GB is available{hint}",
                comma_grouped(planned),
                estimate / 1e9,
                available as f64 / 1e9,
            );
        }
    }
}

/// Available system memory in bytes from `/proc/meminfo` (`MemAvailable`,
/// kB), matching `psutil.virtual_memory().available` on Linux. Other
/// platforms return `None` and skip the advisory estimate.
fn available_memory_bytes() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kibibytes: u64 = rest.trim().strip_suffix("kB")?.trim().parse().ok()?;
            return Some(kibibytes * 1024);
        }
    }
    None
}

#[async_trait]
impl DatasetLoader for HCuaPerfDatasetLoader {
    fn name(&self) -> &str {
        "h_cua_perf"
    }

    fn can_load(&self, _probe: &DatasetProbe) -> bool {
        // Selected by name only: claiming these Mooncake rows would make
        // structural `mooncake_trace` detection ambiguous.
        false
    }

    async fn load(&self, config: &LoadConfig) -> Result<Vec<RawRow>> {
        if let DatasetSource::Path(trace) = &config.source {
            return Self::load_local(config, trace).await;
        }
        let (dataset, subset, split, revision) = match &config.source {
            DatasetSource::HuggingFace {
                dataset,
                config: subset,
                split,
                revision,
                ..
            } => (
                dataset.clone(),
                subset.clone(),
                split.clone(),
                revision.clone(),
            ),
            _ => {
                return Err(DatasetError::Validation(
                    "HCuaPerf: inline records are not supported; pass --input-file <build>.jsonl.zst".into(),
                ));
            }
        };
        // This loader has no Dataset Viewer path: it always downloads the
        // manifest and trace artifacts directly, so it bypasses
        // `LoadConfig::resolve_hf_acquisition_route`. The selector's
        // `artifact` value still fails closed for an unpinned source; `viewer`
        // and `auto` keep the pre-selector artifact read at `main`.
        config.require_pinned_hf_revision(&dataset, &subset, &split, revision.as_deref())?;
        // Its manifest and trace are not tabular shards the cache-only
        // resolver can select, so a cache-only load refuses rather than
        // downloading them through `hf-hub`.
        if config.acquisition.is_cache_only() {
            return Err(DatasetError::Validation(format!(
                "offline mode: HCuaPerf dataset {dataset:?} is acquired through hf-hub \
                 downloads that cache-only acquisition cannot verify; pass the local \
                 <build>.jsonl.zst with --input-file instead"
            )));
        }
        // The corpus is one file fetched whole; there is no subset dimension
        // ("" and the catalog's "default" sentinel both mean unset).
        if !subset.is_empty() && subset != "default" {
            return Err(DatasetError::Validation(format!(
                "HCuaPerf: {dataset} has no subsets; drop --hf-subset"
            )));
        }
        // `inter_turn_delay_cap_seconds` rides the same options bag but is a
        // composer input (the mooncake composer clamps recorded delays by it),
        // not a selection filter — the strict filter check must not see it.
        // The composer's copy must be a number; a string means the key came
        // from `--dataset-filter`, where the oracle rejects it as an unknown
        // filter key — name the right surface instead of failing in the
        // composer.
        if let Some(value) = config.options.get("inter_turn_delay_cap_seconds")
            && !value.is_number()
        {
            return Err(DatasetError::Validation(
                "HCuaPerf: inter_turn_delay_cap_seconds is a replay option, not a selection \
                 filter; set it with --inter-turn-delay-cap-seconds (Config v2: \
                 interTurnDelayCapSeconds), not --dataset-filter"
                    .into(),
            ));
        }
        let mut filter_options = config.options.clone();
        filter_options.remove("inter_turn_delay_cap_seconds");
        let filters = HCuaPerfFilters::parse(&filter_options)?;
        let (manifest_path, trace_path) = Self::fetch(
            config.acquisition.hf_endpoint(),
            &dataset,
            revision.as_deref().unwrap_or("main"),
        )
        .await?;
        let manifest = read_manifest(&manifest_path).map_err(tagged)?;
        let plan = select_trace_lengths(&filters, &manifest.session_turns, config.explicit_entries)
            .map_err(tagged)?;
        Self::warn_if_selection_exceeds_memory(
            &manifest,
            &plan,
            "; select fewer with --num-dataset-entries or --dataset-filter",
        );
        let total = manifest.session_turns.len();
        let digests = manifest.sha256.clone();
        let selected = {
            let trace_path = trace_path.clone();
            tokio::task::spawn_blocking(move || {
                Self::verify_trace(
                    digests.as_ref(),
                    &trace_path,
                    TRACE_FILENAME,
                    "; delete it from the Hub cache and download again",
                )?;
                read_selected_trace(&trace_path, &plan, &filters)
            })
            .await
            .map_err(|error| DatasetError::Validation(format!("dataset selection task: {error}")))?
            .map_err(tagged)?
        };
        let sessions = selected.sessions;
        let requests = selected.records;
        let mut delegated = config.clone();
        // Authored bytes, not a `Value` array: the Mooncake loader parses each
        // record once, so handing it a decoded tree would add a full decode of
        // the corpus and a re-serialization of it before that parse.
        delegated.source = DatasetSource::Bytes(Bytes::from(selected.lines));
        let rows = MooncakeTraceDatasetLoader.load(&delegated).await?;
        tracing::info!(
            "Selected {sessions}/{total} trajectories ({requests} requests) from {dataset}",
            requests = comma_grouped(requests as u64),
        );
        Ok(rows)
    }

    fn preferred_sampling_strategy(&self) -> &str {
        "sequential"
    }

    fn session_planned(&self) -> bool {
        // Selection is planned from the manifest in whole sessions; a
        // trailing row cap could cut one mid-trajectory.
        true
    }
}

crate::register_dataset_format!(
    crate::dataset::loaders::DatasetFormatRegistrationDeclaration {
        bundle_type_id: || std::any::TypeId::of::<
            crate::dataset::public_formats::BuiltinPublicDatasetFormatsMarker,
        >(),
        origin: crate::dataset::DeclarationOrigin {
            module: module_path!(),
            implementation: "HCuaPerfDatasetLoader",
        },
        id: "h_cua_perf",
        registration_order: 24,
        register: |registry| registry.register_declared(
            "h_cua_perf",
            crate::dataset::loaders::DatasetFormatRegistration::new(
                ::std::sync::Arc::new(HCuaPerfDatasetLoader),
                ::std::sync::Arc::new(crate::dataset::loaders::MooncakeTraceComposer),
            )
        ),
    }
);

#[cfg(test)]
mod tests {
    use super::processing::fixtures;
    use super::*;
    use crate::dataset::loaders::LoaderRegistry;
    use crate::dataset::loaders::compose::ComposeConfig;
    use aiperf_core::rng::RngRoot;
    use aiperf_core::tokenizers::TiktokenTokenizer;
    use serde_json::{Map, json};
    use sha2::Digest;
    use std::io::Write as _;

    /// Child-isolation clear-set: every HF variable removed in the isolated
    /// child, so a test that sets only `HF_HOME`/`HF_HUB_OFFLINE` starts from a
    /// known-clean slate instead of the ambient environment.
    fn hf_env_cleared() -> Vec<(&'static str, Option<&'static str>)> {
        crate::dataset::huggingface::hf_cache::HF_ENV_VARS
            .iter()
            .map(|var| (*var, None))
            .collect()
    }

    /// Point the offline gate at `home` for the exact-filtered child this test
    /// runs in. Call only after `ran_in_child` returned false.
    fn set_offline_hf_env(home: &Path) {
        // SAFETY: the test runs alone in its isolated child; no other thread
        // reads or writes the environment.
        unsafe {
            std::env::set_var("HF_HOME", home);
            std::env::set_var("HF_HUB_OFFLINE", "1");
        }
    }

    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
    const REPO: &str = "Hcompany/h_cua_perf";

    /// Write the fixture corpus as `hub/datasets--Hcompany--h_cua_perf/
    /// {refs/main,snapshots/<commit>/{h_cua.meta.json,h_cua.jsonl.zst}}` —
    /// the layout hf-hub's cache-first `get` resolves (refs resolve a named
    /// revision to its snapshot commit).
    fn write_fixture_repo(
        home: &Path,
        sessions: &[(&str, u64)],
        tamper_sha: bool,
        drop_session_turns: bool,
    ) {
        let records: Vec<Value> = sessions
            .iter()
            .flat_map(|(sid, steps)| fixtures::trajectory(sid, *steps))
            .collect();
        write_fixture_repo_records(home, sessions, records, tamper_sha, drop_session_turns);
    }

    /// The same fixture from an explicit record list, for tests whose corpus
    /// differs from `fixtures::trajectory`'s published shape (e.g. a huge
    /// authored delay for the uncapped-delay warning).
    fn write_fixture_repo_records(
        home: &Path,
        sessions: &[(&str, u64)],
        records: Vec<Value>,
        tamper_sha: bool,
        drop_session_turns: bool,
    ) {
        let repo_dir = home
            .join("hub")
            .join(format!("datasets--{}", REPO.replace('/', "--")));
        let snapshot = repo_dir.join("snapshots").join(COMMIT);
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
        std::fs::write(repo_dir.join("refs").join("main"), COMMIT).unwrap();

        let mut plain = Vec::new();
        for record in &records {
            writeln!(plain, "{}", serde_json::to_string(record).unwrap()).unwrap();
        }
        let compressed = zstd::stream::encode_all(std::io::Cursor::new(&plain), 0).unwrap();
        std::fs::write(snapshot.join(TRACE_FILENAME), &compressed).unwrap();

        let digest = if tamper_sha {
            "0".repeat(64)
        } else {
            format!("{:x}", sha2::Sha256::digest(&compressed))
        };
        let mut manifest = json!({
            "session_turns": sessions.iter().map(|(sid, n)| ((*sid).to_owned(), json!(n))).collect::<Map<String, Value>>(),
            "sha256": {TRACE_FILENAME: digest},
            "size_mb": 0.001,
            "num_turns": records.len(),
        });
        if drop_session_turns {
            manifest.as_object_mut().unwrap().remove("session_turns");
        }
        std::fs::write(
            snapshot.join(MANIFEST_FILENAME),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
    }

    fn load_config(filters: &[(&str, &str)], explicit_entries: Option<usize>) -> LoadConfig {
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: REPO.into(),
            config: "default".into(),
            split: "train".into(),
            max_rows: None,
            revision: None,
        });
        config.options = filters
            .iter()
            .map(|(k, v)| ((*k).to_owned(), Value::String((*v).to_owned())))
            .collect();
        config.explicit_entries = explicit_entries;
        config
    }

    fn registry() -> LoaderRegistry {
        let mut registry = LoaderRegistry::with_core_formats().unwrap();
        crate::dataset::public_formats::BuiltinPublicDatasetFormats::apply(&mut registry).unwrap();
        registry
    }

    /// This loader bypasses the tabular route resolution, but
    /// `AIPERF_DATASET_HF_ROUTE=artifact` still fails closed for an unpinned
    /// source instead of silently reading `main`.
    #[tokio::test]
    async fn artifact_route_refuses_an_unpinned_source() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(artifact_route_refuses_an_unpinned_source)
            ),
            &hf_env_cleared(),
        ) {
            return;
        }
        // The route check must reject the source before any I/O; the offline
        // guard keeps a regression to a real `main` download from reaching the
        // network instead of failing fast.
        let home = tempfile::tempdir().unwrap();
        set_offline_hf_env(home.path());
        let mut config = load_config(&[], None);
        config.hf_route = aiperf_core::env::hf_route::HfRoute::Artifact;

        let error = HCuaPerfDatasetLoader
            .load(&config)
            .await
            .expect_err("an unpinned artifact source must be refused");
        let text = error.to_string();
        assert!(
            text.contains("AIPERF_DATASET_HF_ROUTE=artifact"),
            "the error must name the selected route: {text}"
        );
        assert!(
            text.contains("pinned revision"),
            "the error must name the missing pin: {text}"
        );
        assert!(
            text.contains(REPO),
            "the error must name the dataset: {text}"
        );
    }

    /// `viewer` and `auto` keep the pre-selector artifact read for this
    /// loader: it has no Dataset Viewer path, so the selector is an explicit
    /// exemption rather than a silent bypass.
    #[tokio::test]
    async fn viewer_and_auto_routes_keep_the_artifact_read() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(viewer_and_auto_routes_keep_the_artifact_read)
            ),
            &hf_env_cleared(),
        ) {
            return;
        }
        // An empty offline cache makes the download fail fast without network,
        // after the route check has had its chance to reject the source.
        let home = tempfile::tempdir().unwrap();
        set_offline_hf_env(home.path());
        for route in [
            aiperf_core::env::hf_route::HfRoute::Viewer,
            aiperf_core::env::hf_route::HfRoute::Auto,
        ] {
            let mut config = load_config(&[], None);
            config.hf_route = route;
            let error = HCuaPerfDatasetLoader
                .load(&config)
                .await
                .expect_err("the offline cache is empty");
            assert!(
                !error
                    .to_string()
                    .contains("AIPERF_DATASET_HF_ROUTE=artifact"),
                "{route:?} must not take the artifact fail-closed path: {error}"
            );
        }
    }

    async fn build(config: &LoadConfig) -> Result<crate::dataset::Dataset> {
        // `build_public_dataset` shares the one options map into both the
        // load config and the compose config (execute/dataset_build.rs).
        let mut compose = ComposeConfig::new("model", RngRoot::new(Some(2)));
        compose.format_options = config.options.clone();
        registry()
            .build_dataset(
                Some("h_cua_perf"),
                config,
                &compose,
                &TiktokenTokenizer::builtin(),
            )
            .await
    }

    #[tokio::test]
    async fn end_to_end_replays_selected_trajectories_verbatim() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(end_to_end_replays_selected_trajectories_verbatim)
            ),
            &hf_env_cleared(),
        ) {
            return;
        }
        // Oracle `test_end_to_end_replays_selected_trajectories_verbatim`.
        let home = tempfile::tempdir().unwrap();
        write_fixture_repo(
            home.path(),
            &[("traj-a", 3), ("traj-b", 1), ("traj-c", 2)],
            false,
            false,
        );
        set_offline_hf_env(home.path());

        let dataset = build(&load_config(
            &[("max_trace_length", "2"), ("n_screenshots", "2")],
            Some(2),
        ))
        .await
        .expect("fixture load");

        let conversations = dataset.conversations();
        let by_id: std::collections::HashMap<_, _> = conversations
            .iter()
            .map(|c| (c.session_id.as_str(), c))
            .collect();
        assert_eq!(by_id.len(), 2, "first two eligible trajectories");
        let traj_a = by_id["traj-a"];
        assert_eq!(traj_a.turns.len(), 2, "max_trace_length truncated");
        let [first, second] = &traj_a.turns[..] else {
            panic!("two turns");
        };
        assert_eq!(first.max_tokens, Some(10));
        assert_eq!(first.delay_ms, None);
        assert_eq!(second.max_tokens, Some(11));
        assert_eq!(second.delay_ms, Some(2000.0));
        assert_eq!(
            traj_a.context_mode,
            Some(crate::dataset::model::ConversationContextMode::MessageArrayWithResponses)
        );
    }

    #[tokio::test]
    async fn backfilled_entries_do_not_cap_trajectories() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(backfilled_entries_do_not_cap_trajectories)
            ),
            &hf_env_cleared(),
        ) {
            return;
        }
        // Oracle `test_request_count_fallback_does_not_cap_trajectories`:
        // without an author-explicit entry count the full corpus loads.
        let home = tempfile::tempdir().unwrap();
        write_fixture_repo(
            home.path(),
            &[("traj-a", 3), ("traj-b", 1), ("traj-c", 2)],
            false,
            false,
        );
        set_offline_hf_env(home.path());

        let dataset = build(&load_config(&[], None)).await.expect("fixture load");
        let turn_counts: std::collections::HashMap<_, _> = dataset
            .conversations()
            .iter()
            .map(|c| (c.session_id.as_str(), c.turns.len()))
            .collect();
        assert_eq!(
            turn_counts,
            std::collections::HashMap::from([("traj-a", 3), ("traj-b", 1), ("traj-c", 2)])
        );
    }

    #[tokio::test]
    async fn inter_turn_delay_cap_passes_filters_and_clamps_composed_delays() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(inter_turn_delay_cap_passes_filters_and_clamps_composed_delays)
            ),
            &hf_env_cleared(),
        ) {
            return;
        }
        // Product-level journey for the tutorial's cap flag: the composer-owned
        // key rides the options bag past the strict selection-filter check,
        // and the mooncake composer clamps the recorded 2000 ms delays to it.
        let home = tempfile::tempdir().unwrap();
        write_fixture_repo(home.path(), &[("traj-a", 3)], false, false);
        set_offline_hf_env(home.path());

        let mut config = load_config(&[], None);
        config
            .options
            .insert("inter_turn_delay_cap_seconds".to_owned(), json!(1.5));
        let dataset = build(&config).await.expect("fixture load with delay cap");
        let turns = &dataset.conversations()[0].turns;
        let delays: Vec<Option<f64>> = turns.iter().map(|turn| turn.delay_ms).collect();
        assert_eq!(
            delays,
            vec![None, Some(1500.0), Some(1500.0)],
            "the recorded 2000 ms delays clamp to the 1.5 s cap"
        );
    }

    #[tokio::test]
    async fn manifest_without_session_turns_is_rejected() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(manifest_without_session_turns_is_rejected)
            ),
            &hf_env_cleared(),
        ) {
            return;
        }
        let home = tempfile::tempdir().unwrap();
        write_fixture_repo(home.path(), &[("traj-a", 1)], false, true);
        set_offline_hf_env(home.path());
        let error = build(&load_config(&[], None)).await.unwrap_err();
        assert!(error.to_string().contains("session_turns"), "{error}");
    }

    #[tokio::test]
    async fn trace_not_matching_the_manifest_hash_is_rejected() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(trace_not_matching_the_manifest_hash_is_rejected)
            ),
            &hf_env_cleared(),
        ) {
            return;
        }
        let home = tempfile::tempdir().unwrap();
        write_fixture_repo(home.path(), &[("traj-a", 1)], true, false);
        set_offline_hf_env(home.path());
        let error = build(&load_config(&[], None)).await.unwrap_err();
        assert!(
            error.to_string().contains("does not match the manifest"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn subset_is_rejected() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(module_path!(), "::", stringify!(subset_is_rejected)),
            &hf_env_cleared(),
        ) {
            return;
        }
        let home = tempfile::tempdir().unwrap();
        write_fixture_repo(home.path(), &[("traj-a", 1)], false, false);
        set_offline_hf_env(home.path());
        let mut config = load_config(&[], None);
        let DatasetSource::HuggingFace { config: subset, .. } = &mut config.source else {
            panic!("unexpected test case");
        };
        *subset = "other".to_owned();
        let error = build(&config).await.unwrap_err();
        assert!(error.to_string().contains("has no subsets"), "{error}");
    }

    #[tokio::test]
    async fn delay_cap_as_a_dataset_filter_names_the_right_flag() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(delay_cap_as_a_dataset_filter_names_the_right_flag)
            ),
            &hf_env_cleared(),
        ) {
            return;
        }
        // The cap is a composer option; arriving as a string filter value it
        // must fail with guidance, not the composer's numeric-type error.
        let home = tempfile::tempdir().unwrap();
        write_fixture_repo(home.path(), &[("traj-a", 1)], false, false);
        set_offline_hf_env(home.path());
        let error = build(&load_config(&[("inter_turn_delay_cap_seconds", "5")], None))
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("not a selection filter"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn invalid_filters_are_rejected() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(invalid_filters_are_rejected)
            ),
            &hf_env_cleared(),
        ) {
            return;
        }
        let home = tempfile::tempdir().unwrap();
        write_fixture_repo(home.path(), &[("traj-a", 1)], false, false);
        set_offline_hf_env(home.path());
        let error = build(&load_config(&[("screenshots", "3")], None))
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("supported keys: n_screenshots"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn request_shaping_filters_load_and_keep_turn_counts() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(request_shaping_filters_load_and_keep_turn_counts)
            ),
            &hf_env_cleared(),
        ) {
            return;
        }
        // The two request-shaping knobs ride the same options bag end to end: admitted
        // by the strict filter check as strings, applied per trajectory, and
        // the composed conversations keep every turn.
        let home = tempfile::tempdir().unwrap();
        write_fixture_repo(
            home.path(),
            &[("traj-a", 3), ("traj-b", 1), ("traj-c", 2)],
            false,
            false,
        );
        set_offline_hf_env(home.path());

        let dataset = build(&load_config(
            &[
                ("n_screenshots", "2"),
                ("uuid_cache", "true"),
                ("disable_structured_output", "yes"),
            ],
            None,
        ))
        .await
        .expect("fixture load with request-shaping filters");
        let turn_counts: std::collections::HashMap<_, _> = dataset
            .conversations()
            .iter()
            .map(|c| (c.session_id.as_str(), c.turns.len()))
            .collect();
        assert_eq!(
            turn_counts,
            std::collections::HashMap::from([("traj-a", 3), ("traj-b", 1), ("traj-c", 2)])
        );
    }

    /// WARN-channel capture, same pattern as
    /// the `aiperf_results` GPU-telemetry NVML module's `Capture`.
    #[derive(Clone, Default)]
    struct Capture(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

    impl std::io::Write for Capture {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn stamped_selection_emits_no_implicit_delta_warning() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(stamped_selection_emits_no_implicit_delta_warning)
            ),
            &hf_env_cleared(),
        ) {
            return;
        }
        // Published rows replace earlier screenshots with the placeholder
        // text, so consecutive rows of a session are never prefix-preserving
        // — windowed or not. The loader stamps every row with
        // `assistant_responses: "recorded"`, so Mooncake does not emit
        // `warn_on_implicit_message_deltas` for these recorded messages.
        // tokio::test is a current-thread runtime, so the thread-local
        // default subscriber sees the delegated load.
        //
        // Positive control: the fixture authors a 70 s inter-turn delay with
        // no cap, so the delegated load itself provably emits its
        // uncapped-delay warning through the same harness — the absent
        // implicit-delta warning cannot be a silently dead capture.
        let home = tempfile::tempdir().unwrap();
        let records: Vec<Value> = (0..3)
            .map(|step| fixtures::record("traj-a", step, None, (step > 0).then_some(70_000)))
            .collect();
        write_fixture_repo_records(home.path(), &[("traj-a", 3)], records, false, false);
        set_offline_hf_env(home.path());
        let capture = Capture::default();
        let _subscriber = tracing::subscriber::set_default(
            tracing_subscriber::fmt()
                .with_ansi(false)
                .with_max_level(tracing::Level::WARN)
                .with_writer({
                    let capture = capture.clone();
                    move || capture.clone()
                })
                .finish(),
        );
        build(&load_config(&[("n_screenshots", "2")], None))
            .await
            .expect("fixture load");
        drop(_subscriber);
        let output = String::from_utf8(capture.0.lock().unwrap().clone()).unwrap();
        assert!(
            output.contains("Authored inter-turn delay exceeds 60s"),
            "positive control: the delegated load's own warning is captured: {output}"
        );
        assert!(
            !output.contains("omit assistant_responses"),
            "stamped rows suppress the implicit-delta warning: {output}"
        );
    }

    #[tokio::test]
    async fn offline_cache_miss_fails_before_any_network() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(offline_cache_miss_fails_before_any_network)
            ),
            &hf_env_cleared(),
        ) {
            return;
        }
        // An empty HF_HOME under HF_HUB_OFFLINE must fail with the offline
        // remedy, never a network attempt (exercised through
        // the loader's fetch).
        let home = tempfile::tempdir().unwrap();
        set_offline_hf_env(home.path());
        let error = build(&load_config(&[], None)).await.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE"),
            "{error}"
        );
        assert!(
            !error.to_string().contains("If the dataset is gated"),
            "the offline miss keeps its own remedy, not the gated-repo guidance: {error}"
        );
    }

    fn write_local_build(directory: &Path, compressed: bool) -> PathBuf {
        write_local_build_separated(directory, compressed, "\n")
    }

    /// The same build with an explicit record separator, so the universal-
    /// newline framing (LF, CRLF, lone CR) can be exercised through the real
    /// local-loading path with a matching manifest digest.
    fn write_local_build_separated(directory: &Path, compressed: bool, separator: &str) -> PathBuf {
        let trace_name = if compressed {
            "derived.jsonl.zst"
        } else {
            "derived.jsonl"
        };
        let trace = directory.join(trace_name);
        let mut plain = Vec::new();
        for record in fixtures::trajectory("z-first", 3)
            .into_iter()
            .chain(fixtures::trajectory("a-second", 1))
        {
            write!(plain, "{record}{separator}").unwrap();
        }
        let bytes = if compressed {
            zstd::stream::encode_all(std::io::Cursor::new(plain), 0).unwrap()
        } else {
            plain
        };
        std::fs::write(&trace, &bytes).unwrap();
        // Deliberately unlike file order, and with a zero-length entry: local
        // plans must not inherit min-length filtering or its no-selection error.
        let manifest = json!({
            "session_turns": {"a-second": 1, "zero": 0, "z-first": 3},
            "sha256": {trace_name: format!("{:x}", sha2::Sha256::digest(&bytes))}
        });
        std::fs::write(directory.join("derived.meta.json"), manifest.to_string()).unwrap();
        trace
    }

    #[tokio::test]
    async fn local_builds_replay_every_session_in_file_order_without_entry_caps() {
        for compressed in [false, true] {
            let directory = tempfile::tempdir().unwrap();
            let trace = write_local_build(directory.path(), compressed);
            let mut config = LoadConfig::new(DatasetSource::Path(trace));
            config.max_rows = Some(1);
            config.explicit_entries = Some(1);
            // File options are not public filters, including unrecognized keys.
            config
                .options
                .insert("unknown_native_option".to_owned(), json!(true));
            let rows = HCuaPerfDatasetLoader.load(&config).await.unwrap();
            // Mooncake rows carry their validated payload in the typed
            // channel; `value` is `Null` there by design.
            let ids: Vec<_> = rows
                .iter()
                .map(|row| match &row.typed {
                    Some(crate::dataset::loader::TypedRowPayload::Mooncake(row)) => {
                        row.session_id.as_deref().unwrap()
                    }
                    other => panic!("expected typed mooncake row, got {other:?}"),
                })
                .collect();
            assert_eq!(ids, ["z-first", "z-first", "z-first", "a-second"]);
            let dataset = build(&config).await.unwrap();
            let counts: std::collections::HashMap<_, _> = dataset
                .conversations()
                .iter()
                .map(|c| (c.session_id.as_str(), c.turns.len()))
                .collect();
            assert_eq!(
                counts,
                std::collections::HashMap::from([("z-first", 3), ("a-second", 1)])
            );
        }
    }

    /// A local build frames records on every universal newline, not only LF.
    ///
    /// The oracle opens the trace in text mode (`open`/`zstandard.open(..., "rt")`),
    /// so Python's universal-newline translation splits `\r`, `\r\n` and `\n`
    /// alike. A CR-separated build with a matching manifest digest is a
    /// supported local replay, and framing on LF only would reject it.
    #[tokio::test]
    async fn local_builds_frame_records_on_every_universal_newline() {
        for compressed in [false, true] {
            for separator in ["\n", "\r\n", "\r"] {
                let directory = tempfile::tempdir().unwrap();
                let trace = write_local_build_separated(directory.path(), compressed, separator);
                let rows = HCuaPerfDatasetLoader
                    .load(&LoadConfig::new(DatasetSource::Path(trace)))
                    .await
                    .unwrap_or_else(|error| {
                        panic!("compressed={compressed} separator={separator:?}: {error}")
                    });
                let ids: Vec<_> = rows
                    .iter()
                    .map(|row| match &row.typed {
                        Some(crate::dataset::loader::TypedRowPayload::Mooncake(row)) => {
                            row.session_id.clone().unwrap()
                        }
                        other => panic!("expected typed mooncake row, got {other:?}"),
                    })
                    .collect();
                assert_eq!(
                    ids,
                    ["z-first", "z-first", "z-first", "a-second"],
                    "compressed={compressed} separator={separator:?}"
                );
            }
        }
    }

    #[tokio::test]
    async fn local_build_manifest_and_digest_refusals_are_oracle_exact() {
        let directory = tempfile::tempdir().unwrap();
        let trace = write_local_build(directory.path(), false);
        let config = LoadConfig::new(DatasetSource::Path(trace.clone()));
        let manifest_path = directory.path().join("derived.meta.json");
        std::fs::remove_file(&manifest_path).unwrap();
        let error = HCuaPerfDatasetLoader.load(&config).await.unwrap_err();
        assert!(
            matches!(error, DatasetError::Validation(ref message) if message == &format!(
                "HCuaPerf: {} not found beside derived.jsonl", manifest_path.display()
            ))
        );
        for (manifest, expected) in [
            (
                json!({"sha256": {}}),
                "HCuaPerf: 'session_turns'".to_owned(),
            ),
            (
                json!({"session_turns": {"z-first": 3}}),
                "HCuaPerf: the manifest carries no sha256 for derived.jsonl".to_owned(),
            ),
            (
                json!({"session_turns": {"z-first": 3}, "sha256": {"derived.jsonl": "0".repeat(64)}}),
                format!(
                    "HCuaPerf: derived.jsonl does not match the manifest (sha256 {}, manifest says 000000000000)",
                    &format!("{:x}", sha2::Sha256::digest(std::fs::read(&trace).unwrap()))[..12]
                ),
            ),
        ] {
            std::fs::write(&manifest_path, manifest.to_string()).unwrap();
            let error = HCuaPerfDatasetLoader.load(&config).await.unwrap_err();
            assert!(
                matches!(error, DatasetError::Validation(ref message) if message == &expected),
                "{error}"
            );
        }
    }

    #[tokio::test]
    async fn local_build_empty_offset_window_raises_oracle_shaped_diagnostic_with_session_count() {
        use std::fmt::Write as _;

        let directory = tempfile::tempdir().unwrap();
        let trace = write_local_build(directory.path(), false);
        let mut timestamped = String::new();
        for (index, line) in std::fs::read_to_string(&trace).unwrap().lines().enumerate() {
            let mut row: Value = serde_json::from_str(line).unwrap();
            row["timestamp"] = json!(1000 + index);
            writeln!(timestamped, "{row}").unwrap();
        }
        std::fs::write(&trace, &timestamped).unwrap();
        let path = directory.path().join("derived.meta.json");
        let mut manifest: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        manifest["sha256"]["derived.jsonl"] = json!(format!(
            "{:x}",
            sha2::Sha256::digest(timestamped.as_bytes())
        ));
        std::fs::write(&path, manifest.to_string()).unwrap();
        let dataset = build(&LoadConfig::new(DatasetSource::Path(trace.clone())))
            .await
            .unwrap();
        let error = dataset
            .filter_first_turn_window(Some(10000.0), None)
            .unwrap_err();
        let expected = format!(
            "No trace entries remain in {} after filtering: 2 outside the fixed-schedule \
             offset window (start 10000 ms, end None ms); check --fixed-schedule-start-offset \
             and --fixed-schedule-end-offset against the trace's timestamps.",
            trace.display()
        );
        assert!(
            matches!(error, DatasetError::Validation(ref message) if message == &expected),
            "{error}"
        );
    }

    #[tokio::test]
    async fn local_build_empty_plan_does_not_use_public_selection() {
        let directory = tempfile::tempdir().unwrap();
        let trace = write_local_build(directory.path(), false);
        let path = directory.path().join("derived.meta.json");
        let mut manifest: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        manifest["session_turns"] = json!({});
        std::fs::write(&path, manifest.to_string()).unwrap();
        let rows = HCuaPerfDatasetLoader
            .load(&LoadConfig::new(DatasetSource::Path(trace)))
            .await
            .unwrap();
        assert!(rows.is_empty());
    }

    #[tokio::test]
    async fn filename_less_sources_use_oracle_inline_refusal() {
        for source in [
            DatasetSource::Inline(json!([])),
            DatasetSource::Bytes(Vec::new().into()),
            DatasetSource::Url("https://example.invalid/build.jsonl".to_owned()),
        ] {
            let error = HCuaPerfDatasetLoader
                .load(&LoadConfig::new(source))
                .await
                .unwrap_err();
            assert!(
                matches!(error, DatasetError::Validation(ref message) if message ==
                "HCuaPerf: inline records are not supported; pass --input-file <build>.jsonl.zst")
            );
        }
    }

    #[test]
    fn local_build_rows_leave_mooncake_auto_detection_unchanged() {
        let probe = DatasetProbe {
            value: Some(fixtures::trajectory("a", 1).remove(0)),
            path: None,
        };
        assert!(!HCuaPerfDatasetLoader.can_load(&probe));
        assert!(MooncakeTraceDatasetLoader.can_load(&probe));
        let baseline = LoaderRegistry::with_core_formats().unwrap();
        let detected = |registry: &LoaderRegistry| {
            registry
                .detect(&probe, "build")
                .map(|registration| registration.loader.name().to_owned())
                .map_err(|error| error.to_string())
        };
        // Recorded-message rows also match raw_payload in the native core;
        // registering h_cua_perf must not change either a match or ambiguity.
        assert_eq!(detected(&registry()), detected(&baseline));
    }

    #[test]
    fn meminfo_reader_parses_mem_available() {
        // The host contract: /proc/meminfo exists on the Linux benches; parse
        // only proves the shape on hosts that have it.
        if let Some(bytes) = available_memory_bytes() {
            assert!(bytes > 0);
        }
    }
}
