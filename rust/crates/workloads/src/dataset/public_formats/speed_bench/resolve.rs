// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SPEED-Bench pinned resolver: cache layout, gated-access diagnostics,
//! source-host screening, manifest validation, and atomic publication.
//!
//! This is the native port of upstream's `SpeedBenchPublicLoader`.
//! SPEED-Bench publishes placeholder text in place
//! of prompts whose source datasets do not permit redistribution; resolution
//! re-fetches those prompts from the source datasets named by each row's
//! `source` field and caches the fully-resolved config as JSONL. Two
//! invariants are preserved from upstream:
//!
//! * **Row-local v1.1 resolution.** HLE and StackSelect source references are
//!   explicit in each row's `src_id`, and every other arm is row-local too.
//!   Resolving one category or throughput tier therefore reproduces exactly the
//!   bytes the whole-config resolution produces for those rows. Whole-config
//!   cache reads validate the complete manifest and row shapes, then select the
//!   requested category or throughput tier before the registry applies its row
//!   cap.
//! * **Complete data or an error.** A partially-resolved config is rejected
//!   rather than benchmarked, so a selector name always means the same rows.
//!   This port adds a second check upstream lacks: the resolved skeleton
//!   (row count plus a digest of `question_id|category|turn_count` per row)
//!   must match a manifest pinned alongside [`SPEED_BENCH_REVISION`], so a
//!   truncated or stale pre-staged cache is refused instead of trusted. A
//!   category or throughput-tier cache is validated against its own pinned
//!   manifest.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::dataset::error::{DatasetError, Result};
use crate::dataset::huggingface::load_public_rows;
use crate::dataset::loader::{AcquisitionPolicy, DatasetSource, LoadConfig, RawRow};
#[cfg(test)]
use aiperf_core::config::model::speed_bench::SPEED_BENCH_CONFIGS;
use aiperf_core::config::model::speed_bench::{
    SPEED_BENCH_DATASET, SPEED_BENCH_REVISION, THROUGHPUT_SPLITS, THROUGHPUT_TIERS,
};
use serde_json::Value;
use tracing::info;

use aiperf_core::cpython_compat::repr::python_repr_str;

#[cfg(test)]
use super::TURNS_PLACEHOLDER;
use super::has_placeholder_message;
use super::prepare::Preparer;

/// Product cache directory, CWD-relative like upstream's
/// `AIPERF_DATASET_CACHE_DIR / "speed-bench" / "v1.1"`.
const CACHE_ROOT: &str = ".cache/aiperf/datasets/speed-bench/v1.1";

/// The one gated source dataset; it contributes rows to every config.
const GATED_SOURCE: &str = "cais/hle";

/// Access page for the gated source dataset.
const HLE_ACCESS_URL: &str = super::HLE_ACCESS_URL;

/// Hosts the published dataset legitimately sources prompt text from.
///
/// Row `source` values drive what the resolver fetches, so anything outside
/// this set is refused before a request is made. Enumerated from the dataset
/// itself across all seven configs at [`SPEED_BENCH_REVISION`].
const ALLOWED_SOURCE_HOSTS: &[&str] = &[
    "github.com",
    "huggingface.co",
    "opencompass.openxlab.space",
    "raw.githubusercontent.com",
    "www.gutenberg.org",
];

/// Pinned per-config manifest: config name, row count, and the blake3 digest
/// of `{question_id}|{category}|{turn_count}\n` over every row in pinned
/// order, computed from the faithfully resolved rows at
/// [`SPEED_BENCH_REVISION`]. Most rows keep the published parquet's turn
/// count, but a reconstructed source can emit a different number of turns
/// (ChatRAG emits every user question, MT-Bench-101 emits one turn per history
/// entry), so the pin is the resolved count rather than the parquet's
/// placeholder.
const MANIFESTS: &[(&str, usize, &str)] = &[
    (
        "qualitative",
        880,
        "560eda9229c2b1f975cbc48afe6862e0e1ac5cdadcf1e7d64a96626f68d7abe2",
    ),
    (
        "throughput_1k",
        1536,
        "54c73823fce219cb7cb3c2d86e793e55a7c87332a3cb9184dbc2ef3044f54f37",
    ),
    (
        "throughput_2k",
        1536,
        "7c1ebe48cc0d2ee1f69941b3cdd355acf845167bd92990e76c92d67ab4d8f5fc",
    ),
    (
        "throughput_8k",
        1536,
        "0b0339eef7031bf90cec9f25ecf7315b03eeb261cf245a49ca7804c6e833978e",
    ),
    (
        "throughput_16k",
        1536,
        "2811a14d8655bfbe24f50c59ec2210158b868b6b11ac40bca08ddf5e0a35a627",
    ),
    (
        "throughput_32k",
        1536,
        "41e0191d9ca3fed50f1d67d3d720bd5e6d94e2f6c02f6fcdf98760a1cff77c0d",
    ),
    (
        "throughput_100k",
        384,
        "1f57abf875898bbd70fa9037518bc4d8fdb770e555d8c17f867cc665c380c15b",
    ),
];

/// Pinned per-category manifest for the `qualitative` config.
///
/// A `qualitative` category can be resolved on its own (see
/// [`scoped_category`]), so it needs its own skeleton pin: the whole-config
/// manifest cannot validate an 80-row category cache. Digests are the
/// whole-config rule (`question_id|category|turn_count`) applied to the
/// category's rows in the pinned parquet order, computed from the same
/// resolved rows and revision as [`MANIFESTS`].
const QUALITATIVE_CATEGORY_MANIFESTS: &[(&str, usize, &str)] = &[
    (
        "coding",
        80,
        "1f18cae28e4e2d6e66f9ecf8fba162419a5fe84a050891cd9178ba59a5dea0cf",
    ),
    (
        "humanities",
        80,
        "b3630f02e7760d15f053dab6ae45c3aa265c4cf5c0fe410dcdd6f65149098364",
    ),
    (
        "math",
        80,
        "5f35e5037f144cad290e601cfb7af07b528e6a6b88b1be1d5112539e62c35a74",
    ),
    (
        "multilingual",
        80,
        "4f98b38f78c4689637ff212f263966c8b91cf117766dd1e8bb76972a5fa1c671",
    ),
    (
        "qa",
        80,
        "fe6795965d474ba3f57dbd1c9f55fc080de0ee6460e2da43d4649b94181a0462",
    ),
    (
        "rag",
        80,
        "c57f3df7485fe507b563b55d2f7621a4a2bc7ec86fda679bbe38b7e4b85e5a08",
    ),
    (
        "reasoning",
        80,
        "76dcbd309b19c01c861dcd72204b66e2ff01549f001770bbaa97349b1e51bf34",
    ),
    (
        "roleplay",
        80,
        "909043808901ade710bec33ac98622ee67e7b5d380cdb5f29ac3dfca1ccc4c0b",
    ),
    (
        "stem",
        80,
        "01f4d67ae0f3b395320769ebe07e79336434ad04992db5a2ee4392143e90e203",
    ),
    (
        "summarization",
        80,
        "c29a0c15c0c0f1925bf68016464b10f5482533d2eb1c86b7829aab35d8e25181",
    ),
    (
        "writing",
        80,
        "ecc6bafc8023cb5460b99c4ca29ff317508bd75c38f6c8f13dfbb459345b1470",
    ),
];

/// Pinned per-tier manifest for the throughput configs.
///
/// A throughput tier is resolved on its own (see [`scoped_category`]), so it
/// needs its own skeleton pin: the whole-config manifest cannot validate a
/// throughput-tier cache (512 rows through 32K and 128 for 100K). Digests are
/// the whole-config rule
/// (`question_id|category|turn_count`) applied to the tier's rows in the
/// config's pinned order, computed from the same resolved rows and revision as
/// [`MANIFESTS`]. Every throughput placeholder row resolves to exactly one
/// message, so the resolved turn count equals the parquet's for these configs.
const THROUGHPUT_TIER_MANIFESTS: &[(&str, &str, usize, &str)] = &[
    (
        "throughput_1k",
        "low_entropy",
        512,
        "8d901ef9e0473120d54faffa829120c30f32be62646d4e0e0cd6db655bf97fb7",
    ),
    (
        "throughput_1k",
        "mixed",
        512,
        "af3d6b94e28e956e97484998032c69b0a9cb53b97ba347fb4ca1de764e1e3f0a",
    ),
    (
        "throughput_1k",
        "high_entropy",
        512,
        "a6b6d8acddf09cca6fe19e98040b6bee99cdf93f5c77a21641ba1d6074a0f000",
    ),
    (
        "throughput_2k",
        "low_entropy",
        512,
        "2153e0af2a372a0a88423fa8dc2428ad7a3516d4f0ed5d7f8fa4d6487258e3d3",
    ),
    (
        "throughput_2k",
        "mixed",
        512,
        "15cb1a244e1b1deeff157bd0cb9871455eea5416562b12b3f9bcba68be749a05",
    ),
    (
        "throughput_2k",
        "high_entropy",
        512,
        "e583fe9536dec58b8db39fc3a1b8ee19123a4c8562222bfe53bfc88d9ab73a08",
    ),
    (
        "throughput_8k",
        "low_entropy",
        512,
        "1513c06cfd81da9681856dbe2d07a31904cb234a06b891f22ac4fb4ef0dc7789",
    ),
    (
        "throughput_8k",
        "mixed",
        512,
        "06404403763533c7e2da8e8072bf57cf51ea2b2e0295b2019b9c7848cdc399ad",
    ),
    (
        "throughput_8k",
        "high_entropy",
        512,
        "71ba53d2661412dc42f7b0aa9110b2bb655457240972410f1cfc2a0a4899e50f",
    ),
    (
        "throughput_16k",
        "low_entropy",
        512,
        "9c4d753b44d5eae8cab3f5c5596238c6fddf5567a02465fdf58708bba5e7a9b4",
    ),
    (
        "throughput_16k",
        "mixed",
        512,
        "70a359f9868cd2b9b05590501d0e18fb3229c4728d39e93401e2baa69a95f280",
    ),
    (
        "throughput_16k",
        "high_entropy",
        512,
        "c6f00b13254cd1a555503f98aa6be197e43f0fd8d5f8921ac5883569c20e0b0a",
    ),
    (
        "throughput_32k",
        "low_entropy",
        512,
        "5c732baa29fc490f768877e8ee54306bc5b7c042b386793ec64d4a7ebcebd297",
    ),
    (
        "throughput_32k",
        "mixed",
        512,
        "d9945d72054c6369aba07d28bb59042566dc21a2c8ad2503b2d6e0b6a1a29a86",
    ),
    (
        "throughput_32k",
        "high_entropy",
        512,
        "b2199a862a07cba108ca0deccc95b885ac90fb71a645e6b84675e5513b256c63",
    ),
    (
        "throughput_100k",
        "low_entropy",
        128,
        "7cc36a512e5bb0a388d333cb680d9f527ee267306b055122b5b683c907eb9d64",
    ),
    (
        "throughput_100k",
        "mixed",
        128,
        "fe64fff34070a52154063f4a324b19c3df9c8bf1601ea54b9d30c97d94366551",
    ),
    (
        "throughput_100k",
        "high_entropy",
        128,
        "9af476dc656445f40e327bf5ea7349b035043de7f652bedd97d318bbea09d764",
    ),
];

/// Distinguishes in-process partial files from concurrent resolves.
static PARTIAL_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Resolution failure mirroring upstream's two exception arms.
///
/// Upstream wraps unexpected faults with a resolution-failed preamble but
/// re-raises its own deliberate `DatasetLoaderError` rejections unwrapped;
/// the arms produce different user-facing text, so the distinction has to
/// survive to the top of the resolve step.
#[derive(Debug)]
pub(crate) enum ResolveError {
    /// A deliberate rejection carrying its final message (config-name
    /// validation, host screening, placeholder rows, manifest mismatch).
    Final(DatasetError),
    /// An unexpected fault, wrapped with the gated-aware preamble on exit.
    Underlying(DatasetError),
}

impl From<DatasetError> for ResolveError {
    /// `?` inside the resolve step is the unexpected-fault arm; deliberate
    /// rejections construct [`ResolveError::Final`] explicitly.
    fn from(error: DatasetError) -> Self {
        Self::Underlying(error)
    }
}

impl ResolveError {
    /// Apply upstream's `except` arms: deliberate rejections pass through,
    /// everything else gets the resolution-failed preamble.
    fn into_dataset_error(self, config: &str, acquisition: &AcquisitionPolicy) -> DatasetError {
        match self {
            Self::Final(error) => error,
            Self::Underlying(error) => {
                DatasetError::Validation(resolution_failed_message(config, &error, acquisition))
            }
        }
    }
}

/// Whether this source is handled by the pinned resolver rather than the
/// generic public-row reader.
///
/// Single owner of the routing decision, shared with the production-path
/// reachability guard (`crate::dataset::public_formats::production_path_tests`). The resolver is one of
/// the two routes into the typed SPEED-Bench channel: its cache reader decodes
/// through [`crate::dataset::loader::speed_bench_rows_from_path`], so every
/// `--public-dataset speed_bench_*` key reaches the typed decode here even
/// though its source is a Hugging Face repository and never a local path.
///
/// A matching source may still be *refused* (an unpinned revision or a split
/// other than `test`); it is never silently handed to the generic reader, so
/// "routes here" is the right question for reachability.
pub(crate) fn routes_to_pinned_speed_bench(source: &DatasetSource) -> bool {
    matches!(
        source,
        DatasetSource::HuggingFace { dataset, .. } if dataset == SPEED_BENCH_DATASET
    )
}

/// Load the resolved rows for a pinned SPEED-Bench source, or `None` when the
/// source is not the pinned SPEED-Bench dataset.
///
/// The revision and split gates fail closed: resolution, the source-host
/// allowlist, and the manifests are all defined against
/// [`SPEED_BENCH_REVISION`] and the `test` split, so any other coordinate is
/// refused rather than silently re-interpreted.
pub(crate) async fn load_if_pinned_speed_bench(config: &LoadConfig) -> Result<Option<Vec<RawRow>>> {
    if !routes_to_pinned_speed_bench(&config.source) {
        return Ok(None);
    }
    let DatasetSource::HuggingFace {
        config: subset,
        split,
        revision,
        ..
    } = &config.source
    else {
        // `routes_to_pinned_speed_bench` only accepts a Hugging Face source.
        return Ok(None);
    };
    if let Some(revision) = revision
        && revision != SPEED_BENCH_REVISION
    {
        return Err(DatasetError::Validation(format!(
            "SPEED-Bench resolution is pinned to revision {SPEED_BENCH_REVISION}; refusing \
             revision {}. The placeholder rows, source URLs, and cache manifests are only \
             validated at the pin.",
            python_repr_str(revision)
        )));
    }
    if split != "test" {
        return Err(DatasetError::Validation(format!(
            "SPEED-Bench publishes only the 'test' split; refusing split {}.",
            python_repr_str(split)
        )));
    }
    Ok(Some(
        load_resolved_rows(config, subset, category_option(config)).await?,
    ))
}

/// The `category` option a catalog entry carries: a `qualitative` category or
/// a throughput entropy tier. Absent for the aggregate selectors.
fn category_option(config: &LoadConfig) -> Option<&str> {
    config.options.get("category").and_then(Value::as_str)
}

/// Whether `subset` is one of the pinned throughput configs.
fn is_throughput_config(subset: &str) -> bool {
    subset
        .strip_prefix("throughput_")
        .is_some_and(|split| THROUGHPUT_SPLITS.contains(&split))
}

/// The category a request may resolve on its own, or `None` when the whole
/// config must be resolved.
///
/// Every v1.1 arm is row-local: no row reads random or mutable generation
/// state another row advanced. The cross-row `Preparer` state is deterministic
/// source memoization (`external` and `row_index`), so resolving a category or
/// tier reproduces exactly the bytes the whole-config resolution would have
/// produced for those rows. Tier scoping narrows what is fetched and validated
/// without changing what a selector returns; a tier containing `cais/hle` rows
/// still needs the gated source and refuses without a token.
fn scoped_category<'a>(subset: &str, category: Option<&'a str>) -> Option<&'a str> {
    let category = category?;
    if subset == "qualitative" {
        return Some(category);
    }
    (is_throughput_config(subset) && THROUGHPUT_TIERS.contains(&category)).then_some(category)
}

/// Load the resolved cache for `subset`, resolving and publishing it first
/// when the cache is absent.
async fn load_resolved_rows(
    config: &LoadConfig,
    subset: &str,
    category: Option<&str>,
) -> Result<Vec<RawRow>> {
    load_resolved_rows_in(
        config,
        subset,
        scoped_category(subset, category),
        &cache_root(),
    )
    .await
}

/// Product cache root: `AIPERF_DATASET_CACHE_DIR/speed-bench/v1.1` when the
/// override is set (the oracle's derivation,
/// `SPEED_BENCH_CACHE_DIR = AIPERF_DATASET_CACHE_DIR / "speed-bench" / "v1.1"`),
/// else the CWD-relative default — Kubernetes manifests must point the
/// override at a writable mount because pods run read-only root filesystems.
fn cache_root() -> PathBuf {
    crate::dataset::fetch::dataset_cache_dir_override()
        .map(|override_root| {
            PathBuf::from(override_root)
                .join("speed-bench")
                .join("v1.1")
        })
        .unwrap_or_else(|| PathBuf::from(CACHE_ROOT))
}

/// Where the resolved rows for `config` are cached.
///
/// A plain function of the config name so pre-staging workflows can compute
/// it without constructing a loader. The config name is validated first: it
/// reaches here from the user-facing `--hf-subset` override and is
/// interpolated into a filesystem path, so an absolute path or `..` segment
/// must not escape the cache directory.
///
/// A category-scoped resolution gets its own file (`{config}__{category}.jsonl`)
/// so it can never be mistaken for the whole config: the whole-config cache has
/// a different row set and a different pinned manifest. The whole-config path
/// stays the primary one, and [`load_resolved_rows_in`] prefers it whenever it
/// exists, so the documented pre-staging workflow is unchanged.
fn cache_path_for(root: &Path, config: &str, category: Option<&str>) -> Result<PathBuf> {
    validate_config_name(config)?;
    match category {
        Some(category) => {
            validate_config_name(category)?;
            Ok(root.join(format!("{config}__{category}.jsonl")))
        }
        None => Ok(root.join(format!("{config}.jsonl"))),
    }
}

/// Reject a config name that would escape the cache directory.
fn validate_config_name(config: &str) -> Result<()> {
    let valid = !config.is_empty()
        && config
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
    if valid {
        return Ok(());
    }
    Err(DatasetError::Validation(format!(
        "Invalid SPEED-Bench config {}. Expected a bare config name such as 'qualitative' \
         or 'throughput_1k' (letters, digits, underscores and hyphens only).",
        python_repr_str(config)
    )))
}

/// Why the gated-access step exists and why no tool can do it for the user.
fn gate_explanation() -> String {
    format!(
        "'{GATED_SOURCE}' is the only gated source dataset, and it appears in every SPEED-Bench \
         config. Access is granted to individual users rather than organizations, and HuggingFace \
         provides no API for requesting it, so this cannot be automated."
    )
}

/// Guidance when no HuggingFace token is configured at all.
fn no_credentials_message() -> String {
    format!(
        "SPEED-Bench needs '{GATED_SOURCE}', which is gated on HuggingFace, and no HuggingFace \
         credentials were found.\n\n  Searched: $HF_TOKEN, then $HUGGING_FACE_HUB_TOKEN, \
         then the token file at $HF_TOKEN_PATH (default $HF_HOME/token, else \
         $XDG_CACHE_HOME/huggingface/token, else ~/.cache/huggingface/token)\n\n  1. Open {HLE_ACCESS_URL} and accept the \
         terms.\n     Approval is automatic -- no reviewer, no waiting period.\n  2. \
         Authenticate: run 'hf auth login', or set HF_TOKEN in CI.\n\n{}",
        gate_explanation()
    )
}

/// Guidance when authenticated but the terms have not been accepted.
fn not_authorized_message() -> String {
    format!(
        "SPEED-Bench needs '{GATED_SOURCE}', which is gated on HuggingFace. You are \
         authenticated, but this account has not been granted access.\n\n  Open {HLE_ACCESS_URL} \
         and accept the terms. Approval is automatic -- no reviewer, no waiting period. No \
         re-login is needed afterwards.\n\n{}",
        gate_explanation()
    )
}

/// Guidance when a token exists but HuggingFace refused it.
fn rejected_credentials_message() -> String {
    format!(
        "SPEED-Bench needs '{GATED_SOURCE}', and HuggingFace rejected the credentials found on \
         this machine. The token is most likely expired, revoked, or lacks read scope.\n\n  1. \
         Re-authenticate: run 'hf auth login', or refresh HF_TOKEN in CI.\n  2. If that succeeds \
         and this persists, accept the terms at {HLE_ACCESS_URL}.\n\n{}",
        gate_explanation()
    )
}

/// Build a message that distinguishes the gated source from other faults.
///
/// Only an origin can deny access, so a cache-only resolution never reports
/// an access verdict: its failure naming the gated source is a cache miss,
/// and calling it "not granted access" would send someone to accept terms
/// they may already hold.
fn resolution_failed_message(
    config: &str,
    error: &DatasetError,
    acquisition: &AcquisitionPolicy,
) -> String {
    let text = error.to_string();
    if acquisition.is_cache_only() {
        // The source-level error names a remedy for that source (pin a
        // revision, pass a local file) that a SPEED-Bench user cannot apply to
        // an internal source; the actionable one is the resolved cache.
        return format!(
            "Failed to resolve SPEED-Bench '{config}' from its source datasets: {error}\n\n\
             Cache-only acquisition resolves SPEED-Bench from verified caches alone. Resolve \
             '{config}' once with network access, or pre-stage its resolved cache (see the \
             SPEED-Bench tutorial's pre-staging section)."
        );
    }
    let gated = text.contains(GATED_SOURCE) || text.to_lowercase().contains("gated");
    if !gated {
        return format!(
            "Failed to resolve SPEED-Bench '{config}' from its source datasets: {error}"
        );
    }
    // Reuse the preflight wording rather than restating it: this path is
    // reached when the gate is hit despite the preflight probe passing
    // (access revoked mid-run, or the probe could not reach HuggingFace).
    format!("{}\n\nUnderlying error: {error}", not_authorized_message())
}

/// Check gated-source access before downloading anything.
///
/// The probe is driven by the rows that will actually be resolved, not by the
/// config name. `cais/hle` appears in every throughput config's `mixed` tier
/// and in the `stem`/`humanities`/`math` qualitative categories, so those
/// requests fail here in about a second instead of after a multi-GB dead end.
/// A request whose rows are all public needs no token and is not probed at
/// all: a qualitative category such as `summarization` (entirely
/// `abisee/cnn_dailymail`), or a throughput `low_entropy`/`high_entropy` tier,
/// which carries no `cais/hle` rows in any pinned config.
///
/// This probe is row-driven and never looser than a config-wide one: a
/// request that touches the gated source still refuses without a token, and
/// the aggregate selectors still include it. A cached probe response can mask
/// a later revocation; that case still fails closed at the resolve step, whose
/// resolution-failed message reuses the not-authorized wording, matching
/// upstream's documented mid-run path.
async fn preflight_access(config: &LoadConfig, rows: &[Value], cache_path: &Path) -> Result<()> {
    if cache_path.is_file() {
        return Ok(());
    }
    let needs_gated_source = rows.iter().any(|row| {
        row.get("source")
            .and_then(Value::as_str)
            .is_some_and(|source| source.contains(GATED_SOURCE))
    });
    if !needs_gated_source {
        return Ok(());
    }
    if config.bearer_token.is_none() {
        // Distinguish "no credentials" from "credentials without access":
        // they need different actions, and reporting the first as the second
        // sends someone to accept terms on an account they have not logged
        // into.
        return Err(DatasetError::Validation(no_credentials_message()));
    }
    if config.acquisition.is_cache_only() {
        // The probe is a network request. A cache-only resolution keeps the
        // credential requirement above but sends nothing: the gated source
        // must then come from the verified hub cache, and its absence fails
        // the resolve step as a cache miss.
        return Ok(());
    }
    match config
        .fetcher
        .fetch(
            "https://huggingface.co/api/datasets/cais/hle",
            "speed-bench-preflight:cais/hle",
            config.bearer_token.as_deref(),
        )
        .await
    {
        Ok(_) => Ok(()),
        Err(error) => classify_preflight_error(&error),
    }
}

/// Map a preflight probe failure to an access verdict from the origin's typed
/// HTTP status, never from error text.
fn classify_preflight_error(error: &DatasetError) -> Result<()> {
    match error {
        // Authenticated, but the account has not accepted the terms.
        DatasetError::HttpStatus { status: 403, .. } => {
            Err(DatasetError::Validation(not_authorized_message()))
        }
        // HuggingFace answers a refused token with a 401 it cannot
        // disambiguate from "no such repo"; a token exists but was rejected,
        // so this is a credential problem.
        DatasetError::HttpStatus { status: 401, .. } => {
            Err(DatasetError::Validation(rejected_credentials_message()))
        }
        // Network failure, HF outage, or an unexpected status. "I could not
        // tell" must not be reported as "you lack access" -- the resolve step
        // will surface the real error.
        _ => Ok(()),
    }
}

/// Host of a source URL with CPython `urlparse(...).netloc` semantics.
///
/// `urlparse` never fails and preserves case, so this is hand-rolled rather
/// than built on `url::Url` (which lowercases the host and rejects non-URLs).
/// Anything without a `://` or leading `//` authority has no host; bare
/// `org/dataset` identifiers resolve through the HuggingFace client rather
/// than being fetched directly, so they are allowed.
fn source_host(source: &str) -> String {
    let authority = if let Some(rest) = source.split_once("://") {
        rest.1
    } else if let Some(rest) = source.strip_prefix("//") {
        rest
    } else {
        return String::new();
    };
    let authority = authority.split(['/', '?', '#']).next().unwrap_or_default();
    let without_userinfo = authority.rsplit('@').next().unwrap_or_default();
    without_userinfo
        .split(':')
        .next()
        .unwrap_or_default()
        .to_string()
}

/// Refuse rows whose `source` points outside the known dataset hosts.
///
/// The resolver dispatches on each row's `source` and fetches it verbatim,
/// so a row is an input that selects a URL. Screening here keeps the check
/// outside the prepare step.
fn reject_untrusted_sources(rows: &[Value]) -> std::result::Result<(), ResolveError> {
    let mut offenders: Vec<String> = Vec::new();
    for source in rows
        .iter()
        .filter_map(|row| row.get("source").and_then(Value::as_str))
    {
        if source.is_empty() {
            continue;
        }
        let host = source_host(source);
        if !host.is_empty() && !ALLOWED_SOURCE_HOSTS.contains(&host.as_str()) {
            offenders.push(host);
        }
    }
    if offenders.is_empty() {
        return Ok(());
    }
    offenders.sort();
    offenders.dedup();
    let mut allowed: Vec<&str> = ALLOWED_SOURCE_HOSTS.to_vec();
    allowed.sort_unstable();
    Err(ResolveError::Final(DatasetError::Validation(format!(
        "SPEED-Bench rows reference unexpected source hosts: {}. Resolution fetches prompt text \
         from each row's source, so AIPerf refuses hosts outside the published set ({}).",
        offenders.join(", "),
        allowed.join(", ")
    ))))
}

/// Fail if any row still holds placeholder text.
///
/// Upstream's source dispatch has no terminal `else`, so an unrecognised
/// source yields placeholder text and exits successfully. Exit status is
/// therefore not evidence of success; the rows are.
fn reject_unresolved(config: &str, rows: &[Value], delete_on_failure: Option<&Path>) -> Result<()> {
    reject_unresolved_rows(config, rows.iter(), rows.len(), delete_on_failure)
}

/// Borrowed-input form of [`reject_unresolved`], so a caller holding rows in
/// another container (a `RawRow` cache) can validate them without deep-copying
/// every row first.
fn reject_unresolved_rows<'a>(
    config: &str,
    rows: impl Iterator<Item = &'a Value>,
    total: usize,
    delete_on_failure: Option<&Path>,
) -> Result<()> {
    let unresolved = rows
        .filter(|row| {
            row.get("messages")
                .and_then(Value::as_array)
                .is_some_and(|messages| has_placeholder_message(messages))
        })
        .count();
    if unresolved == 0 {
        return Ok(());
    }
    // Only remove a file this process wrote; never delete a cache the user
    // pre-staged, or a failed run destroys their input.
    if let Some(path) = delete_on_failure {
        let _ = std::fs::remove_file(path);
    }
    Err(DatasetError::Validation(format!(
        "SPEED-Bench '{config}': {unresolved} of {total} rows were left unresolved by the prepare \
         step, which reports success even when a source is unreachable. AIPerf will not \
         benchmark placeholder text. Re-run to retry; if it persists, one of the source \
         datasets is unavailable."
    )))
}

/// blake3 digest of the resolved skeleton: `{question_id}|{category}|{n}\n`
/// per row, in cache order. The slice form is the tests' entry point; the
/// production validators stream their rows through [`skeleton_digest_rows`].
#[cfg(test)]
fn skeleton_digest(rows: &[Value]) -> (usize, String) {
    skeleton_digest_rows(rows.iter(), rows.len())
}

/// Borrowed-input form of [`skeleton_digest`].
fn skeleton_digest_rows<'a>(
    rows: impl Iterator<Item = &'a Value>,
    total: usize,
) -> (usize, String) {
    use std::fmt::Write as _;

    let mut hasher = blake3::Hasher::new();
    // Reuse one scratch buffer instead of allocating a formatted string per
    // row. This digest runs over the whole config on every cache hit, so the
    // per-row allocation was pure overhead; the bytes hashed are identical.
    let mut line = String::with_capacity(64);
    for row in rows {
        let question_id = row.get("question_id").and_then(Value::as_str).unwrap_or("");
        let category = row.get("category").and_then(Value::as_str).unwrap_or("");
        let turns = row
            .get("messages")
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
        line.clear();
        // `fmt::Write` for `String` never fails.
        let _ = writeln!(line, "{question_id}|{category}|{turns}");
        hasher.update(line.as_bytes());
    }
    (total, hasher.finalize().to_hex().to_string())
}

/// The pinned manifest a request must match: the whole config, one
/// `qualitative` category, or one throughput entropy tier.
fn expected_manifest(config: &str, category: Option<&str>) -> Option<(usize, &'static str)> {
    match category {
        Some(category) if config == "qualitative" => QUALITATIVE_CATEGORY_MANIFESTS
            .iter()
            .find(|(name, ..)| *name == category)
            .map(|(_, rows, digest)| (*rows, *digest)),
        Some(category) => THROUGHPUT_TIER_MANIFESTS
            .iter()
            .find(|(name, tier, ..)| *name == config && *tier == category)
            .map(|(_, _, rows, digest)| (*rows, *digest)),
        None => MANIFESTS
            .iter()
            .find(|(name, ..)| *name == config)
            .map(|(_, rows, digest)| (*rows, *digest)),
    }
}

/// The manifest names a diagnostic can offer when a request names no pinned
/// manifest.
fn known_manifests(config: &str, category: Option<&str>) -> Vec<&'static str> {
    match category {
        Some(_) if config == "qualitative" => QUALITATIVE_CATEGORY_MANIFESTS
            .iter()
            .map(|(name, ..)| *name)
            .collect(),
        Some(_) => {
            let tiers: Vec<&'static str> = THROUGHPUT_TIER_MANIFESTS
                .iter()
                .filter(|(name, ..)| *name == config)
                .map(|(_, tier, ..)| *tier)
                .collect();
            if tiers.is_empty() {
                // An unknown config with a category: offer the pinned configs
                // rather than an empty list.
                MANIFESTS.iter().map(|(name, ..)| *name).collect()
            } else {
                tiers
            }
        }
        None => MANIFESTS.iter().map(|(name, ..)| *name).collect(),
    }
}

/// Validate rows against the pinned manifest for `config` (or one of its
/// `qualitative` categories or throughput tiers).
///
/// A pre-staged cache is untrusted input: the documented pre-staging
/// workflow copies a file in from elsewhere, so the "complete data or an
/// error" invariant has to hold on that path too. Absence of placeholder
/// text is not sufficient evidence -- a truncated resolution of the pinned
/// rows contains no placeholders -- so the full ordered skeleton must match.
fn validate_manifest(
    config: &str,
    category: Option<&str>,
    rows: &[Value],
    path: &Path,
) -> Result<()> {
    validate_manifest_rows(config, category, rows.iter(), rows.len(), path)
}

/// Borrowed-input form of [`validate_manifest`].
fn validate_manifest_rows<'a>(
    config: &str,
    category: Option<&str>,
    rows: impl Iterator<Item = &'a Value>,
    total: usize,
    path: &Path,
) -> Result<()> {
    let Some((expected_rows, expected_digest)) = expected_manifest(config, category) else {
        let known = known_manifests(config, category);
        return Err(DatasetError::Validation(format!(
            "SPEED-Bench {} is not one of the pinned configs ({}); refusing to trust a \
             pre-staged cache for an unknown config. Delete {} and re-run to resolve through the \
             pinned pipeline.",
            manifest_label(config, category),
            known.join(", "),
            path.display()
        )));
    };
    let (rows_found, digest) = skeleton_digest_rows(rows, total);
    if rows_found == expected_rows && digest == expected_digest {
        return Ok(());
    }
    Err(DatasetError::Validation(format!(
        "SPEED-Bench {} cache failed validation against the pinned manifest: expected \
         {expected_rows} rows with skeleton digest {expected_digest}, found {rows_found} rows \
         with skeleton digest {digest}. The cached resolution at {} is stale or corrupt -- \
         delete it and re-run to resolve the dataset again.",
        manifest_label(config, category),
        path.display()
    )))
}

/// `'config'` or `'config/category'` for diagnostics.
fn manifest_label(config: &str, category: Option<&str>) -> String {
    match category {
        Some(category) => python_repr_str(&format!("{config}/{category}")),
        None => python_repr_str(config),
    }
}

/// Per-config partial path: process- and sequence-unique so two AIPerf
/// invocations resolving concurrently cannot truncate each other's partial
/// write before either is published.
fn partial_path(cache_path: &Path) -> PathBuf {
    let sequence = PARTIAL_COUNTER.fetch_add(1, Ordering::Relaxed);
    PathBuf::from(format!(
        "{}.{}.{sequence}.partial",
        cache_path.display(),
        std::process::id()
    ))
}

/// Parse a cache file into rows, preserving file origins for diagnostics.
///
/// The rows carry the typed SPEED-Bench channel: the file is decoded once into
/// borrowing structs and each field is re-sliced out of the retained buffer, so
/// a cache hit builds no per-row `Value` tree and copies no prompt text. This
/// is the path a resolved `--public-dataset` run takes, so it is the one the
/// whole-load cost is dominated by.
fn read_cache_rows(path: &Path) -> Result<Vec<RawRow>> {
    crate::dataset::loader::speed_bench_rows_from_path(path)
}

/// [`reject_unresolved_rows`] over the typed channel.
///
/// The cache read decodes every conforming row into the typed channel, so this
/// reads the authored message bytes without building a `Value` tree. A row the
/// typed decoder could not represent is checked through its generic `Value`,
/// so the typed channel never turns a row it skipped into a pass.
fn reject_unresolved_typed(config: &str, rows: &[RawRow]) -> Result<()> {
    let mut unresolved = 0_usize;
    for row in rows {
        let placeholder = match row.typed.as_ref() {
            Some(crate::dataset::loader::TypedRowPayload::SpeedBench(typed)) => {
                super::has_placeholder_message_typed(&typed.messages)
            }
            _ => row
                .value
                .get("messages")
                .and_then(Value::as_array)
                .is_some_and(|messages| has_placeholder_message(messages)),
        };
        if placeholder {
            unresolved += 1;
        }
    }
    if unresolved == 0 {
        return Ok(());
    }
    Err(DatasetError::Validation(format!(
        "SPEED-Bench '{config}': {unresolved} of {} rows were left unresolved by the prepare \
         step, which reports success even when a source is unreachable. AIPerf will not \
         benchmark placeholder text. Re-run to retry; if it persists, one of the source \
         datasets is unavailable.",
        rows.len()
    )))
}

/// [`validate_manifest_rows`] over the typed channel.
///
/// The digest bytes are identical to [`skeleton_digest_rows`]: the typed reader
/// decoded every field through a `&str`, so the id and category borrow directly
/// instead of going through a per-row lossy conversion. A row on the generic
/// path is read through its `Value`, matching the typed predicates.
fn validate_manifest_typed(
    config: &str,
    category: Option<&str>,
    rows: &[RawRow],
    path: &Path,
) -> Result<()> {
    use std::fmt::Write as _;

    let Some((expected_rows, expected_digest)) = expected_manifest(config, category) else {
        let known = known_manifests(config, category);
        return Err(DatasetError::Validation(format!(
            "SPEED-Bench {} is not one of the pinned configs ({}); refusing to trust a \
             pre-staged cache for an unknown config. Delete {} and re-run to resolve through the \
             pinned pipeline.",
            manifest_label(config, category),
            known.join(", "),
            path.display()
        )));
    };
    let mut hasher = blake3::Hasher::new();
    let mut line = String::with_capacity(64);
    for row in rows {
        line.clear();
        match row.typed.as_ref() {
            Some(crate::dataset::loader::TypedRowPayload::SpeedBench(typed)) => {
                // The typed reader decoded every field as `&str`, so this
                // cannot fail; an empty fallback keeps the digest defined
                // rather than panicking.
                let question_id = std::str::from_utf8(&typed.question_id).unwrap_or("");
                let category = std::str::from_utf8(&typed.category).unwrap_or("");
                let _ = writeln!(line, "{question_id}|{category}|{}", typed.messages.len());
            }
            _ => {
                let question_id = row
                    .value
                    .get("question_id")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let category = row
                    .value
                    .get("category")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let turns = row
                    .value
                    .get("messages")
                    .and_then(Value::as_array)
                    .map_or(0, Vec::len);
                let _ = writeln!(line, "{question_id}|{category}|{turns}");
            }
        }
        hasher.update(line.as_bytes());
    }
    let digest = hasher.finalize().to_hex().to_string();
    if rows.len() == expected_rows && digest == expected_digest {
        return Ok(());
    }
    Err(DatasetError::Validation(format!(
        "SPEED-Bench {} cache failed validation against the pinned manifest: expected \
         {expected_rows} rows with skeleton digest {expected_digest}, found {} rows \
         with skeleton digest {digest}. The cached resolution at {} is stale or corrupt -- \
         delete it and re-run to resolve the dataset again.",
        manifest_label(config, category),
        rows.len(),
        path.display()
    )))
}

async fn load_resolved_rows_in(
    config: &LoadConfig,
    subset: &str,
    category: Option<&str>,
    root: &Path,
) -> Result<Vec<RawRow>> {
    // Prefer the whole-config cache: it is shared by every category and is the
    // documented pre-staging target. The whole config is validated against its
    // own manifest before it is scoped, so "complete data or an error" still
    // holds; only then is the requested category selected out of it.
    let whole_path = cache_path_for(root, subset, None)?;
    if whole_path.is_file() {
        return scope_rows_to_requested_category(
            config,
            read_validated_cache(subset, None, &whole_path)?,
        );
    }
    let cache_path = cache_path_for(root, subset, category)?;
    if cache_path.is_file() {
        return scope_rows_to_requested_category(
            config,
            read_validated_cache(subset, category, &cache_path)?,
        );
    }
    // Load the pinned placeholder rows (a small parquet) and scope them to the
    // category before any external fetch. This is what lets a public-only
    // category resolve without the gated source's credentials while a request
    // that touches it still refuses.
    let mut values = {
        let timer = crate::dataset::public_formats::speed_bench::prepare::SpeedbenchTimer::start();
        let values = load_placeholder_values(config, subset, category)
            .await
            .map_err(|error| error.into_dataset_error(subset, &config.acquisition))?;
        timer.step("placeholder_parquet", || {
            format!("{subset} {} rows", values.len())
        });
        values
    };
    reject_untrusted_sources(&values)
        .map_err(|error| error.into_dataset_error(subset, &config.acquisition))?;
    {
        let timer = crate::dataset::public_formats::speed_bench::prepare::SpeedbenchTimer::start();
        preflight_access(config, &values, &cache_path).await?;
        timer.step("preflight_access", || subset.to_string());
    }
    {
        let timer = crate::dataset::public_formats::speed_bench::prepare::SpeedbenchTimer::start();
        resolve_config(config, subset, category, &mut values, &cache_path, root).await?;
        timer.step("resolve_config", || subset.to_string());
    }
    let timer = crate::dataset::public_formats::speed_bench::prepare::SpeedbenchTimer::start();
    let rows = read_cache_rows(&cache_path)?;
    timer.step("read_cache_rows", || {
        format!("{subset} {} rows", rows.len())
    });
    scope_rows_to_requested_category(config, rows)
}

/// Scope the rows a load returns to the category the request asked for.
///
/// The whole-config cache holds every category, and the registry truncates a
/// loader's output to `max_rows` before the composer's category filter runs
/// (the dataset-loaders registry). Returning the whole config to a
/// category request therefore spends that cap on rows the composer discards: a
/// bounded `speed_bench_summarization` load fails with "matched none of the N
/// rows" whenever the cap is smaller than the number of preceding rows in other
/// categories. The oracle filters while reading and before any cap
/// (`speed_bench.py:236`), so scope here — the cap describes
/// the requested category, and the composer's filter is a no-op (pinned ai-dynamo/aiperf @ a56e9873).
///
/// Both qualitative categories and throughput tiers use the authored `category`
/// option; the cache/manifest scope may instead be whole-config. An aggregate
/// request carries no `category` option and is returned whole.
fn scope_rows_to_requested_category(
    config: &LoadConfig,
    mut rows: Vec<RawRow>,
) -> Result<Vec<RawRow>> {
    let Some(category) = category_option(config) else {
        return Ok(rows);
    };
    // Shape validation precedes filtering, as it does in the composer. Otherwise
    // a corrupt row in a sibling category disappears before it can be refused.
    for row in &rows {
        if !matches!(
            &row.typed,
            Some(crate::dataset::loader::TypedRowPayload::SpeedBench(_))
        ) && !crate::dataset::loader::is_speed_bench_row(&row.value)
        {
            return Err(DatasetError::Validation(format!(
                "{}: invalid SPEED-Bench row",
                row.origin
            )));
        }
    }
    let matches = |row: &RawRow| match &row.typed {
        Some(crate::dataset::loader::TypedRowPayload::SpeedBench(typed)) => {
            super::matches_category(Some(category), Some(&typed.category))
        }
        _ => super::matches_category(
            Some(category),
            row.value
                .get("category")
                .and_then(Value::as_str)
                .map(str::as_bytes),
        ),
    };
    // A category the config does not carry is a configuration error, and the
    // composer reports it as "matched none of the {total} rows". Returning an
    // empty set would make that total 0. Leave the rows whole to preserve the
    // existing diagnostic; its total is capped by the registry when max_rows
    // is set, not necessarily the complete config size or the oracle's count.
    if !rows.iter().any(matches) {
        return Ok(rows);
    }
    rows.retain(matches);
    Ok(rows)
}

/// Read and validate a cache file against the manifest for `category`.
fn read_validated_cache(subset: &str, category: Option<&str>, path: &Path) -> Result<Vec<RawRow>> {
    // A cache hit is still untrusted input: the documented pre-staging
    // workflow copies a file in from elsewhere, so the "complete data or an
    // error" invariant has to hold here too, not only on the path that
    // produced the file.
    let rows = read_cache_rows(path)?;
    // Validate in place over the typed channel: the rows already carry the
    // authored bytes, so validation reads them without rebuilding a second
    // `Value` tree over the whole config.
    reject_unresolved_typed(subset, &rows)?;
    validate_manifest_typed(subset, category, &rows, path)?;
    Ok(rows)
}

/// Load the pinned placeholder rows for `subset`, scoped to `category`.
///
/// The parquet is small; the multi-GB fetches happen only after the preflight
/// has cleared the gated source.
async fn load_placeholder_values(
    config: &LoadConfig,
    subset: &str,
    category: Option<&str>,
) -> std::result::Result<Vec<Value>, ResolveError> {
    // `max_rows` is forced off here; the framework truncates after loading
    // instead. Pinned row order is preserved for the manifest digest.
    let mut source = LoadConfig::new(DatasetSource::HuggingFace {
        dataset: SPEED_BENCH_DATASET.to_string(),
        config: subset.to_string(),
        split: "test".to_string(),
        max_rows: None,
        revision: Some(SPEED_BENCH_REVISION.to_string()),
    });
    source.fetcher = Arc::clone(&config.fetcher);
    source.bearer_token = config.bearer_token.clone();
    // The caller's policy, not the online default: under cache-only the pinned
    // rows come from the verified hub cache, and a miss fails closed. The
    // policy also owns the caller's Hub endpoint, so the child resolves
    // against that authority instead of recapturing ambient `HF_ENDPOINT`.
    source.acquisition = config.acquisition.clone();
    let rows = load_public_rows(&source).await?;
    let mut values: Vec<Value> = rows.into_iter().map(|row| row.value).collect();
    if let Some(category) = category {
        // Pinned order is preserved: `retain` keeps the surviving rows in the
        // parquet's order, which is the order the category or tier manifest
        // pins.
        values.retain(|row| row.get("category").and_then(Value::as_str) == Some(category));
    }
    Ok(values)
}

/// Resolve `config`'s prompt text and cache it.
async fn resolve_config(
    config: &LoadConfig,
    subset: &str,
    category: Option<&str>,
    values: &mut [Value],
    cache_path: &Path,
    root: &Path,
) -> Result<()> {
    let scope = match category {
        Some(category) => format!("{subset}/{category}"),
        None => subset.to_string(),
    };
    if config.acquisition.is_cache_only() {
        info!(
            "Resolving SPEED-Bench '{scope}' from verified caches only: cache-only acquisition \
             downloads nothing, so every source dataset must already be cached. The result is \
             cached to {} and shared by every '{scope}' request.",
            cache_path.display()
        );
    } else {
        info!(
            "Resolving SPEED-Bench '{scope}': downloading prompt text from its source datasets. \
             This is several GB and can take tens of minutes, but it happens once -- the result \
             is cached to {} and shared by every '{scope}' request. Delete that file to refetch.",
            cache_path.display()
        );
    }
    std::fs::create_dir_all(root)?;

    let tmp_path = partial_path(cache_path);
    let result = resolve_into(config, subset, category, values, cache_path, &tmp_path).await;
    if result.is_err() {
        // A single cleanup point rather than per-handler unlinks so no error
        // arm can strand a multi-GB partial in the cache dir. A no-op once
        // the rename has run.
        let _ = std::fs::remove_file(&tmp_path);
    }
    let rows = result.map_err(|error| error.into_dataset_error(subset, &config.acquisition))?;
    let size = std::fs::metadata(cache_path)
        .map(|meta| meta.len())
        .unwrap_or(0);
    info!(
        "Resolved SPEED-Bench '{scope}': {rows} prompts written to {} ({:.1} MB). The source \
         datasets themselves stay in the HuggingFace cache.",
        cache_path.display(),
        size as f64 / 1e6
    );
    Ok(())
}

/// The resolve step proper; every failure cleans up through the caller.
async fn resolve_into(
    config: &LoadConfig,
    subset: &str,
    category: Option<&str>,
    values: &mut [Value],
    cache_path: &Path,
    tmp_path: &Path,
) -> std::result::Result<usize, ResolveError> {
    let mut preparer = Preparer::new(
        subset,
        Arc::clone(&config.fetcher),
        config.bearer_token.as_deref(),
        config.acquisition.clone(),
    );
    {
        let timer = crate::dataset::public_formats::speed_bench::prepare::SpeedbenchTimer::start();
        preparer.resolve_rows(values).await?;
        timer.step("resolve_rows", || format!("{subset} {} rows", values.len()));
    }

    let resolved: Vec<Value> = {
        let timer = crate::dataset::public_formats::speed_bench::prepare::SpeedbenchTimer::start();
        let resolved = values
            .iter()
            .map(turns_to_messages)
            .collect::<Result<Vec<Value>>>()?;
        timer.step("turns_to_messages", || {
            format!("{subset} {} rows", resolved.len())
        });
        resolved
    };
    {
        let timer = crate::dataset::public_formats::speed_bench::prepare::SpeedbenchTimer::start();
        write_jsonl(tmp_path, &resolved)?;
        timer.step("write_jsonl", || {
            format!("{subset} {} rows", resolved.len())
        });
    }

    {
        let timer = crate::dataset::public_formats::speed_bench::prepare::SpeedbenchTimer::start();
        reject_unresolved(subset, &resolved, Some(tmp_path)).map_err(ResolveError::Final)?;
        timer.step("reject_unresolved", || subset.to_string());
    }
    {
        let timer = crate::dataset::public_formats::speed_bench::prepare::SpeedbenchTimer::start();
        validate_manifest(subset, category, &resolved, tmp_path).map_err(ResolveError::Final)?;
        timer.step("validate_manifest", || subset.to_string());
    }

    // Publish atomically: a half-written cache must never look complete to
    // the next run, which would silently benchmark placeholder text.
    std::fs::rename(tmp_path, cache_path).map_err(DatasetError::Io)?;
    Ok(resolved.len())
}

/// Project a resolved row onto the cache schema: every column but `turns` in
/// its original order, then `messages` appended at the end.
///
/// Mirrors upstream's `dataset.map(..., remove_columns=["turns"])`, which
/// drops `turns` in place and appends the new `messages` column last.
fn turns_to_messages(row: &Value) -> Result<Value> {
    let object = row.as_object().ok_or_else(|| {
        DatasetError::Validation("SPEED-Bench row is not a JSON object".to_string())
    })?;
    let turns = object
        .get("turns")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            DatasetError::Validation("SPEED-Bench row has no 'turns' array".to_string())
        })?;
    let messages: Vec<Value> = turns
        .iter()
        .map(|turn| serde_json::json!({"role": "user", "content": turn}))
        .collect();
    let mut projected = serde_json::Map::with_capacity(object.len());
    for (key, value) in object {
        if key != "turns" {
            projected.insert(key.clone(), value.clone());
        }
    }
    projected.insert("messages".to_string(), Value::Array(messages));
    Ok(Value::Object(projected))
}

/// Write rows as JSONL: one compact UTF-8 JSON object per line.
fn write_jsonl(path: &Path, rows: &[Value]) -> Result<()> {
    let mut buffer = Vec::new();
    for row in rows {
        serde_json::to_writer(&mut buffer, row)?;
        buffer.push(b'\n');
    }
    std::fs::write(path, buffer)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The SPEED-Bench cache root derives
    /// `AIPERF_DATASET_CACHE_DIR/speed-bench/v1.1` — the oracle's
    /// `SPEED_BENCH_CACHE_DIR = AIPERF_DATASET_CACHE_DIR / "speed-bench" / "v1.1"` —
    /// so Kubernetes manifests can point it at a writable mount instead of
    /// the CWD-relative default that fails on read-only root filesystems.
    #[test]
    fn cache_root_derives_from_the_dataset_cache_override() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::cache_root_derives_from_the_dataset_cache_override"
            ),
            &[("AIPERF_DATASET_CACHE_DIR", Some("/tmp/aiperf/datasets"))],
        ) {
            return;
        }
        let root = cache_root();
        assert_eq!(
            root,
            PathBuf::from("/tmp/aiperf/datasets")
                .join("speed-bench")
                .join("v1.1"),
            "the override must relocate the SPEED-Bench root"
        );
    }

    /// A set-but-empty override falls back to the CWD-relative
    /// default, never the CWD root itself.
    #[test]
    fn cache_root_ignores_an_empty_override() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(module_path!(), "::cache_root_ignores_an_empty_override"),
            &[("AIPERF_DATASET_CACHE_DIR", Some(""))],
        ) {
            return;
        }
        let root = cache_root();
        assert_eq!(root, PathBuf::from(CACHE_ROOT));
    }

    fn row(question_id: &str, category: &str, contents: &[&str]) -> Value {
        let messages: Vec<Value> = contents
            .iter()
            .map(|content| serde_json::json!({"role": "user", "content": content}))
            .collect();
        serde_json::json!({
            "question_id": question_id,
            "category": category,
            "messages": messages,
        })
    }

    #[test]
    fn config_name_validation_matches_upstream_regex() {
        assert!(validate_config_name("qualitative").is_ok());
        assert!(validate_config_name("throughput_1k").is_ok());
        assert!(validate_config_name("with-dash_9").is_ok());
        for bad in [
            "",
            "../escape",
            "a/b",
            "a b",
            ".hidden",
            "qualitative.jsonl",
        ] {
            assert!(validate_config_name(bad).is_err(), "{bad}");
        }
        let message = validate_config_name("../escape").unwrap_err().to_string();
        assert!(message.contains("'../escape'"), "{message}");
        assert!(
            message.contains("'qualitative' or 'throughput_1k'"),
            "{message}"
        );
    }

    #[test]
    fn preflight_classifies_typed_statuses_not_error_text() {
        let status = |status| DatasetError::HttpStatus {
            status,
            message: String::new(),
            error_code: None,
            error_type: "HttpError".to_owned(),
            public_message: None,
        };
        assert!(matches!(
            classify_preflight_error(&status(403)),
            Err(DatasetError::Validation(message)) if message == not_authorized_message()
        ));
        assert!(matches!(
            classify_preflight_error(&status(401)),
            Err(DatasetError::Validation(message)) if message == rejected_credentials_message()
        ));
        assert!(classify_preflight_error(&status(500)).is_ok());
        // Text that merely mentions a status is not a verdict.
        assert!(
            classify_preflight_error(&DatasetError::Validation(
                "proxy CONNECT to huggingface.co:443 returned HTTP 403".into()
            ))
            .is_ok()
        );
    }

    /// Fetcher that records whether the preflight probed the gated source.
    #[derive(Default)]
    struct RecordingFetcher {
        calls: std::sync::atomic::AtomicUsize,
    }

    impl RecordingFetcher {
        fn calls(&self) -> usize {
            self.calls.load(Ordering::Relaxed)
        }
    }

    #[async_trait::async_trait]
    impl crate::dataset::fetch::DatasetFetcher for RecordingFetcher {
        async fn fetch(
            &self,
            _url: &str,
            _cache_key: &str,
            _bearer_token: Option<&str>,
        ) -> Result<bytes::Bytes> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(bytes::Bytes::new())
        }

        async fn fetch_uncached(
            &self,
            _url: &str,
            _bearer_token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> Result<bytes::Bytes> {
            Ok(bytes::Bytes::new())
        }
    }

    /// A pinned qualitative config with an injected fetcher and no token, so
    /// the tests exercise the credential-free path regardless of the host.
    fn pinned_config(fetcher: Arc<dyn crate::dataset::fetch::DatasetFetcher>) -> LoadConfig {
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: SPEED_BENCH_DATASET.to_string(),
            config: "qualitative".to_string(),
            split: "test".to_string(),
            max_rows: None,
            revision: Some(SPEED_BENCH_REVISION.to_string()),
        });
        config.fetcher = fetcher;
        config.bearer_token = None;
        config
    }

    fn source_row(category: &str, source: &str) -> Value {
        serde_json::json!({"category": category, "source": source})
    }

    /// A category whose rows are all public must not be blocked by a gated
    /// sibling's credentials: the preflight probes nothing and needs no token.
    #[tokio::test]
    async fn public_only_category_skips_the_gated_probe_without_a_token() {
        let fetcher = Arc::new(RecordingFetcher::default());
        let config = pinned_config(fetcher.clone());
        let rows = vec![source_row(
            "summarization",
            "https://huggingface.co/datasets/abisee/cnn_dailymail/tree/96df5e686bee6baa90b8bee7c28b81fa3fa6223d",
        )];
        let path = Path::new("/tmp/nonexistent-speed-bench-summarization.jsonl");
        preflight_access(&config, &rows, path)
            .await
            .expect("a public-only category needs no gated-source token");
        assert_eq!(fetcher.calls(), 0, "the gated source must not be probed");
    }

    /// A category that touches the gated source still fails closed without a
    /// token: scoping the preflight narrows it, it does not loosen it.
    #[tokio::test]
    async fn gated_category_still_refuses_without_a_token() {
        let fetcher = Arc::new(RecordingFetcher::default());
        let config = pinned_config(fetcher.clone());
        let rows = vec![source_row(
            "stem",
            "https://huggingface.co/datasets/cais/hle/tree/021a3d71f516a7ac28ceb8d284969902edf1edeb",
        )];
        let path = Path::new("/tmp/nonexistent-speed-bench-stem.jsonl");
        let error = preflight_access(&config, &rows, path)
            .await
            .expect_err("a gated category must refuse without a token");
        assert!(
            error.to_string().contains("no HuggingFace credentials"),
            "{error}"
        );
        assert_eq!(fetcher.calls(), 0, "no probe is made without a token");
    }

    /// Cache-only keeps the credential requirement but never probes: the
    /// probe is a network request, and a cache-only load sends none.
    #[tokio::test]
    async fn cache_only_gated_preflight_keeps_the_credential_check_without_probing() {
        let rows = vec![source_row(
            "stem",
            "https://huggingface.co/datasets/cais/hle/tree/021a3d71f516a7ac28ceb8d284969902edf1edeb",
        )];
        let path = Path::new("/tmp/nonexistent-speed-bench-cache-only-stem.jsonl");

        let fetcher = Arc::new(RecordingFetcher::default());
        let mut config = pinned_config(fetcher.clone());
        config.acquisition = AcquisitionPolicy::CacheOnly {
            hf_endpoint: crate::dataset::loader::hugging_face_endpoint(),
            hf_hub_cache: None,
            remote_cache_dir: None,
        };
        let error = preflight_access(&config, &rows, path)
            .await
            .expect_err("a gated category still refuses without a token");
        assert!(
            error.to_string().contains("no HuggingFace credentials"),
            "{error}"
        );

        config.bearer_token = Some("hf_canary_token".to_owned());
        preflight_access(&config, &rows, path)
            .await
            .expect("cache-only defers the gated source to the verified cache");
        assert_eq!(
            fetcher.calls(),
            0,
            "cache-only must not probe the gated source"
        );

        // The network policy still probes with the same token.
        config.acquisition = AcquisitionPolicy::default();
        preflight_access(&config, &rows, path)
            .await
            .expect("a successful probe clears the preflight");
        assert_eq!(fetcher.calls(), 1, "the network policy probes once");
    }

    /// Records every requested URL and refuses it, so a test observes which
    /// authority a load selected without serving any body.
    #[derive(Default)]
    struct RefusingUrlRecorder {
        urls: std::sync::Mutex<Vec<String>>,
    }

    impl RefusingUrlRecorder {
        fn refuse(&self, url: &str) -> Result<bytes::Bytes> {
            self.urls
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(url.to_owned());
            Err(DatasetError::Validation(
                "refused by the URL recorder".into(),
            ))
        }
    }

    #[async_trait::async_trait]
    impl crate::dataset::fetch::DatasetFetcher for RefusingUrlRecorder {
        async fn fetch(
            &self,
            url: &str,
            _cache_key: &str,
            _bearer_token: Option<&str>,
        ) -> Result<bytes::Bytes> {
            self.refuse(url)
        }

        async fn fetch_uncached(
            &self,
            url: &str,
            _bearer_token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> Result<bytes::Bytes> {
            self.refuse(url)
        }
    }

    /// The placeholder child load inherits the caller's whole acquisition
    /// context, including its injected Hub authority: a mirror selected by the
    /// host is the only authority the child requests, whatever the ambient
    /// `HF_ENDPOINT` holds.
    #[tokio::test]
    async fn placeholder_child_load_uses_the_policy_hub_endpoint() {
        let fetcher = Arc::new(RefusingUrlRecorder::default());
        let mut config = pinned_config(fetcher.clone());
        config.acquisition = AcquisitionPolicy::Network {
            hf_endpoint: "http://mirror.invalid".to_owned(),
            remote_cache_dir: None,
            ambient_netrc: true,
        };
        load_placeholder_values(&config, "qualitative", None)
            .await
            .expect_err("the recorder refuses every request");
        let urls = fetcher
            .urls
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        assert!(!urls.is_empty(), "the child load issued no request");
        assert!(
            urls.iter()
                .all(|url| url.starts_with("http://mirror.invalid/")),
            "the child load left the injected authority: {urls:?}"
        );
    }

    #[test]
    fn cache_path_stays_under_root() {
        let root = Path::new("/tmp/speed-bench-test-cache");
        let path = cache_path_for(root, "qualitative", None).expect("path");
        assert_eq!(path, root.join("qualitative.jsonl"));
        assert!(cache_path_for(root, "..", None).is_err());
        // A category gets its own file so it can never be mistaken for the
        // whole config, and its name is validated the same way.
        let path = cache_path_for(root, "qualitative", Some("summarization")).expect("path");
        assert_eq!(path, root.join("qualitative__summarization.jsonl"));
        assert!(cache_path_for(root, "qualitative", Some("../escape")).is_err());
    }

    #[test]
    fn source_host_mirrors_urlparse_netloc() {
        assert_eq!(
            source_host("https://huggingface.co/datasets/x"),
            "huggingface.co"
        );
        assert_eq!(
            source_host("https://user:pw@huggingface.co:8443/datasets/x"),
            "huggingface.co"
        );
        assert_eq!(source_host("abisee/cnn_dailymail"), "");
        assert_eq!(source_host(""), "");
        assert_eq!(source_host("not a url"), "");
        // Case-sensitive like urlparse: a case-variant host is not the same host.
        assert_eq!(source_host("https://HUGGINGFACE.CO/x"), "HUGGINGFACE.CO");
        assert_eq!(source_host("//huggingface.co/schemeless"), "huggingface.co");
    }

    #[test]
    fn untrusted_sources_are_refused_before_any_fetch() {
        let rows = vec![
            serde_json::json!({"source": "https://huggingface.co/datasets/ok"}),
            serde_json::json!({"source": "abisee/cnn_dailymail"}),
            serde_json::json!({"source": "https://evil.example.com/prompts"}),
            serde_json::json!({"source": "https://evil.example.com/other"}),
        ];
        let error = reject_untrusted_sources(&rows).unwrap_err();
        let ResolveError::Final(inner) = error else {
            panic!("host screening is a deliberate rejection");
        };
        let message = inner.to_string();
        assert!(
            message.contains("unexpected source hosts: evil.example.com"),
            "{message}"
        );
        assert!(message.contains("github.com"), "{message}");
        assert!(message.contains("www.gutenberg.org"), "{message}");
    }

    #[test]
    fn untrusted_sources_pass_the_published_set() {
        let rows = vec![
            serde_json::json!({"source": "https://huggingface.co/datasets/cais/hle"}),
            serde_json::json!({"source": "https://raw.githubusercontent.com/mtbench101/x.jsonl"}),
            serde_json::json!({"source": "https://github.com/x/y"}),
            serde_json::json!({"source": "http://opencompass.openxlab.space/utils/AdaLEval/a.json"}),
            serde_json::json!({"source": "https://www.gutenberg.org/cache/epub/1/pg1.txt"}),
            serde_json::json!({"source": "RUCAIBox/BAMBOO"}),
            serde_json::json!({"source": ""}),
        ];
        assert!(reject_untrusted_sources(&rows).is_ok());
    }

    #[test]
    fn reject_unresolved_counts_placeholder_rows() {
        let rows = vec![
            row("q1", "summarization", &["ready"]),
            row("q2", "stem", &[TURNS_PLACEHOLDER]),
            row(
                "q3",
                "stem",
                &["ok", &format!("{TURNS_PLACEHOLDER}\n\nmore")],
            ),
        ];
        let error = reject_unresolved("qualitative", &rows, None).unwrap_err();
        let message = error.to_string();
        assert!(message.contains("2 of 3 rows"), "{message}");
        assert!(
            message.contains("will not benchmark placeholder text"),
            "{message}"
        );

        let ready = vec![row("q1", "summarization", &["ready"])];
        assert!(reject_unresolved("qualitative", &ready, None).is_ok());
    }

    #[test]
    fn reject_unresolved_deletes_only_when_allowed() {
        let dir = std::env::temp_dir().join(format!(
            "speed-bench-reject-{}-{}",
            std::process::id(),
            PARTIAL_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("rows.jsonl");
        std::fs::write(&path, "{\"messages\":[{\"content\":\"FULL BENCHMARK DATA SHOULD BE FETCHED FROM THE SOURCE USING SPECDEC_BENCH\"}]}\n").expect("write");

        // delete_on_failure=None: the pre-staged cache survives.
        let rows = vec![row("q", "stem", &[TURNS_PLACEHOLDER])];
        assert!(reject_unresolved("qualitative", &rows, None).is_err());
        assert!(path.is_file());

        // delete_on_failure=Some: a file this process wrote is removed.
        assert!(reject_unresolved("qualitative", &rows, Some(&path)).is_err());
        assert!(!path.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn manifest_validation_uses_pinned_skeleton() {
        let values: Vec<Value> = (0..880)
            .map(|i| row(&format!("q{i:032}"), "stem", &["resolved"]))
            .collect();
        // A skeleton the pinned digest does not describe is refused. The real
        // digest is reproducible from the committed pinned skeleton (see
        // `write_pinned_qualitative_cache`), so this case deliberately uses
        // question ids that skeleton does not carry.
        let path = Path::new("/tmp/nonexistent-speed-bench-cache.jsonl");
        let error = validate_manifest("qualitative", None, &values, path).unwrap_err();
        let message = error.to_string();
        assert!(message.contains("pinned manifest"), "{message}");
        assert!(message.contains("880 rows"), "{message}");
    }

    /// The committed pinned skeleton: one `question_id|category|turn_count` per
    /// line, in pinned parquet order, extracted from the published parquet at
    /// [`SPEED_BENCH_REVISION`]. Its digest is the pinned `MANIFESTS` constant.
    const PINNED_QUALITATIVE_SKELETON: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/benches/dataset_public_formats/fixtures/speed_bench/qualitative.skeleton"
    ));

    /// Write a manifest-valid whole-config `qualitative` cache from the
    /// committed pinned skeleton and return its row count.
    ///
    /// The pinned manifest validates the row count plus a digest of
    /// `question_id|category|turn_count`; the prompt *text* is not pinned. A
    /// cache carrying the skeleton's triples in the skeleton's order is
    /// therefore exactly the corpus the manifest describes, which is what makes
    /// this defect testable without the gated multi-GB resolution.
    fn write_pinned_qualitative_cache(root: &Path) -> usize {
        let rows = cache_rows_from_skeleton(PINNED_QUALITATIVE_SKELETON, None);
        std::fs::create_dir_all(root).expect("create cache root");
        write_cache_rows(&root.join("qualitative.jsonl"), &rows);
        rows.len()
    }

    /// The category of a row on either channel.
    fn row_category(row: &RawRow) -> &str {
        match &row.typed {
            Some(crate::dataset::loader::TypedRowPayload::SpeedBench(typed)) => {
                std::str::from_utf8(&typed.category).expect("category is UTF-8")
            }
            _ => row
                .value
                .get("category")
                .and_then(Value::as_str)
                .expect("row carries a category"),
        }
    }

    #[test]
    fn bounded_pinned_caches_cross_registry_and_composer() {
        use crate::dataset::loaders::compose::ComposeConfig;
        use crate::dataset::loaders::{DatasetFormatRegistration, LoaderRegistry};
        use aiperf_core::rng::RngRoot;
        use aiperf_core::tokenizers::TiktokenTokenizer;

        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(bounded_pinned_caches_cross_registry_and_composer)
            ),
            &[],
        ) {
            return;
        }
        let directory = tempfile::tempdir().expect("dataset cache root");
        let root = directory.path().join("speed-bench").join("v1.1");
        std::fs::create_dir_all(&root).unwrap();
        // SAFETY: only the exact-filtered child runs, before its runtime starts.
        unsafe { std::env::set_var("AIPERF_DATASET_CACHE_DIR", directory.path()) };
        let qualitative = cache_rows_from_skeleton(PINNED_QUALITATIVE_SKELETON, None);
        let throughput = cache_rows_from_skeleton(
            include_str!(
                "../../../../benches/dataset_public_formats/fixtures/speed_bench/throughput_1k.skeleton"
            ),
            None,
        );
        write_cache_rows(&root.join("qualitative.jsonl"), &qualitative);
        write_cache_rows(&root.join("throughput_1k.jsonl"), &throughput);
        let mut registry = LoaderRegistry::new();
        registry
            .register(DatasetFormatRegistration::new(
                Arc::new(
                    crate::dataset::public_formats::benchmarks::SpeedBenchDatasetLoader::PUBLIC,
                ),
                Arc::new(crate::dataset::public_formats::benchmarks::SpeedBenchComposer),
            ))
            .unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            for (subset, category, values) in [
                ("qualitative", Some("summarization"), &qualitative),
                ("throughput_1k", Some("low_entropy"), &throughput),
                ("qualitative", None, &qualitative),
                ("qualitative", Some("absent-category"), &qualitative),
            ] {
                let mut load = pinned_config(Arc::new(RecordingFetcher::default()));
                if let DatasetSource::HuggingFace { config, .. } = &mut load.source {
                    *config = subset.into();
                }
                load.max_rows = Some(10);
                let mut compose = ComposeConfig::new("model", RngRoot::new(Some(0)));
                if let Some(category) = category {
                    load.options
                        .insert("category".into(), Value::from(category));
                    compose
                        .format_options
                        .insert("category".into(), Value::from(category));
                }
                let result = registry
                    .build_dataset(
                        Some("speed_bench"),
                        &load,
                        &compose,
                        &TiktokenTokenizer::builtin(),
                    )
                    .await;
                if category == Some("absent-category") {
                    let error = result.expect_err("unknown category must be refused");
                    assert!(
                        error.to_string().contains("matched none of the 10 rows"),
                        "{error}"
                    );
                    continue;
                }
                let dataset = result.expect("bounded category or aggregate dataset");
                let expected: Vec<_> = values
                    .iter()
                    .filter(|row| category.is_none_or(|category| row["category"] == category))
                    .take(10)
                    .map(|row| row["question_id"].as_str().unwrap())
                    .collect();
                let actual: Vec<_> = dataset
                    .conversations()
                    .iter()
                    .map(|conversation| conversation.session_id.as_str())
                    .collect();
                assert_eq!(actual, expected, "{subset} {category:?}");
                assert_eq!(actual.len(), 10);
                if let Some(category) = category {
                    assert!(dataset.conversations().iter().all(|conversation| {
                        conversation
                            .turns
                            .iter()
                            .all(|turn| turn.source_kind.as_deref() == Some(category))
                    }));
                }
            }
        });
    }

    #[tokio::test]
    async fn a_malformed_sibling_category_is_not_hidden_by_scoping() {
        let directory = tempfile::tempdir().expect("cache root");
        let mut rows = cache_rows_from_skeleton(PINNED_QUALITATIVE_SKELETON, None);
        assert_ne!(rows[0]["category"], "summarization");
        rows[0]["messages"][0]["role"] = Value::Null;
        write_cache_rows(&directory.path().join("qualitative.jsonl"), &rows);
        let mut config = pinned_config(Arc::new(RecordingFetcher::default()));
        config
            .options
            .insert("category".into(), Value::from("summarization"));
        let error = load_resolved_rows_in(
            &config,
            "qualitative",
            Some("summarization"),
            directory.path(),
        )
        .await
        .expect_err("a malformed sibling row must fail before filtering");
        assert!(
            error.to_string().contains("invalid SPEED-Bench row"),
            "{error}"
        );
    }

    /// A capped category request must see only its own category before the
    /// registry applies `max_rows`.
    ///
    /// The whole-config cache holds every category, and the registry truncates
    /// the loader's output to `max_rows` (`registry.rs`) *before* the composer's
    /// category filter (`benchmarks.rs`). Returning the whole config to a
    /// category request therefore spends the cap on rows the composer discards:
    /// a ten-entry `speed_bench_summarization` load over the pinned config fails
    /// with "matched none of the 10 rows" because the first ten pinned rows are
    /// `coding`. The oracle filters while reading and before any cap
    /// (`speed_bench.py:236`).
    #[tokio::test]
    async fn a_category_request_is_scoped_before_the_row_cap() {
        let root = std::env::temp_dir().join(format!(
            "speed-bench-scoped-cap-{}-{}",
            std::process::id(),
            PARTIAL_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let written = write_pinned_qualitative_cache(&root);
        assert_eq!(written, 880, "the committed skeleton is the pinned config");

        let mut config = pinned_config(Arc::new(RecordingFetcher::default()));
        config
            .options
            .insert("category".to_string(), Value::from("summarization"));

        let rows = load_resolved_rows_in(&config, "qualitative", Some("summarization"), &root)
            .await
            .expect("a manifest-valid whole-config cache serves a category request");

        // The registry applies `rows.truncate(max_rows)` to exactly this
        // vector, so a cap of ten must be filled by the requested category.
        let capped: Vec<&RawRow> = rows.iter().take(10).collect();
        assert_eq!(
            capped.len(),
            10,
            "the cap must still be filled by the requested category"
        );
        for row in &capped {
            assert_eq!(
                row_category(row),
                "summarization",
                "the cap must not be spent on another category"
            );
        }
        assert_eq!(
            rows.len(),
            80,
            "only the requested category's rows are returned, not all 880"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn manifest_validation_refuses_unknown_configs() {
        let values = vec![row("q1", "stem", &["resolved"])];
        let path = Path::new("/tmp/nonexistent-speed-bench-cache.jsonl");
        let error = validate_manifest("narrative", None, &values, path).unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("not one of the pinned configs"),
            "{message}"
        );
        assert!(message.contains("qualitative"), "{message}");
        assert!(message.contains("throughput_32k"), "{message}");
    }

    #[test]
    fn category_manifests_pin_every_qualitative_category() {
        // Every qualitative category has its own 80-row pin, and the pins are
        // the whole-config rule applied to that category's rows.
        let categories: Vec<&str> = QUALITATIVE_CATEGORY_MANIFESTS
            .iter()
            .map(|(name, ..)| *name)
            .collect();
        let mut sorted = categories.clone();
        sorted.sort_unstable();
        let mut expected = aiperf_core::config::model::speed_bench::QUALITATIVE_CATEGORIES.to_vec();
        expected.sort_unstable();
        assert_eq!(sorted, expected);
        for (name, rows, digest) in QUALITATIVE_CATEGORY_MANIFESTS {
            assert_eq!(*rows, 80, "{name}");
            assert_eq!(digest.len(), 64, "{name}");
            assert!(digest.chars().all(|c| c.is_ascii_hexdigit()), "{name}");
            assert_eq!(
                expected_manifest("qualitative", Some(name)),
                Some((*rows, *digest)),
                "{name}"
            );
        }
        // Throughput tiers have per-config row pins (512 through 32K and 128
        // for 100K), so a tier cache can be validated without the whole config.
        assert_eq!(
            expected_manifest("throughput_1k", Some("low_entropy")),
            Some((
                512,
                "8d901ef9e0473120d54faffa829120c30f32be62646d4e0e0cd6db655bf97fb7"
            ))
        );
        assert_eq!(
            expected_manifest("qualitative", None),
            Some((
                880,
                "560eda9229c2b1f975cbc48afe6862e0e1ac5cdadcf1e7d64a96626f68d7abe2"
            ))
        );
    }

    #[test]
    fn throughput_tier_manifests_pin_every_tier() {
        // Every throughput config has a pin for each registered tier, and no
        // pin exists for a tier that is not registered.
        for config in SPEED_BENCH_CONFIGS
            .iter()
            .filter(|config| config.starts_with("throughput_"))
        {
            for tier in THROUGHPUT_TIERS {
                let pin = expected_manifest(config, Some(tier));
                assert!(pin.is_some(), "{config}/{tier}");
                let (rows, digest) = pin.expect("tier pin");
                let expected_rows = expected_manifest(config, None).expect("whole-config pin").0
                    / THROUGHPUT_TIERS.len();
                assert_eq!(rows, expected_rows, "{config}/{tier}");
                assert_eq!(digest.len(), 64, "{config}/{tier}");
                assert!(
                    digest.chars().all(|c| c.is_ascii_hexdigit()),
                    "{config}/{tier}"
                );
            }
            assert_eq!(expected_manifest(config, Some("bogus")), None, "{config}");
        }
        assert_eq!(THROUGHPUT_TIER_MANIFESTS.len(), 6 * 3);
    }

    #[test]
    fn qualitative_categories_and_throughput_tiers_resolve_on_their_own() {
        // Qualitative arms are row-local, so a category can be resolved alone.
        assert_eq!(
            scoped_category("qualitative", Some("summarization")),
            Some("summarization")
        );
        assert_eq!(scoped_category("qualitative", None), None);
        // Every v1.1 throughput arm is row-local, so a tier resolves on its
        // own into its own cache.
        for tier in THROUGHPUT_TIERS {
            assert_eq!(
                scoped_category("throughput_1k", Some(tier)),
                Some(*tier),
                "{tier}"
            );
        }
        // The aggregate selector and an unknown tier keep the whole-config path.
        assert_eq!(scoped_category("throughput_1k", None), None);
        assert_eq!(scoped_category("throughput_1k", Some("bogus")), None);
        // A non-throughput config with a tier-shaped category is not scoped.
        assert_eq!(scoped_category("narrative", Some("low_entropy")), None);
        assert_eq!(
            scoped_category("throughput_100k", Some("low_entropy")),
            Some("low_entropy")
        );
    }

    #[test]
    fn manifest_digests_are_the_computed_pin_values() {
        // Guard against an accidental edit of the embedded constants: pin the
        // metadata we can check here. The digest values themselves are tied to
        // the resolved skeleton by `manifest_pins_are_the_resolved_skeleton_digests`.
        assert_eq!(MANIFESTS.len(), SPEED_BENCH_CONFIGS.len());
        for (name, rows, digest) in MANIFESTS {
            assert!(SPEED_BENCH_CONFIGS.contains(name), "{name}");
            assert!(*rows > 0, "{name}");
            assert_eq!(digest.len(), 64, "{name}");
            assert!(digest.chars().all(|c| c.is_ascii_hexdigit()), "{name}");
        }
    }

    /// The pinned manifests must be the digests of the **resolved** skeleton,
    /// not of the published parquet's authored turn counts.
    ///
    /// `resolve_row` replaces a placeholder row's turns with the source's own
    /// turn count, and two reconstructed sources emit a different number than
    /// the parquet placeholder: ChatRAG-Bench emits every user question (7
    /// `rag` rows change) and MT-Bench-101 emits one turn per history entry
    /// (58 `reasoning` rows change). The digest hashes `len(messages)`, so a
    /// pin taken from the parquet rejects a faithful resolution. This test ties
    /// both manifest tables to the checked-in resolved skeleton and refuses the
    /// authored-count digest for the two affected categories, so the pin and
    /// the resolved skeleton cannot drift apart again.
    #[test]
    fn manifest_pins_are_the_resolved_skeleton_digests() {
        // The bench fixture is the resolved `question_id|category|turn_count`
        // skeleton for the whole `qualitative` config, in pinned order.
        const SKELETON: &str = include_str!(
            "../../../../benches/dataset_public_formats/fixtures/speed_bench/qualitative.skeleton"
        );
        // Digests of the published parquet's authored counts for the two
        // categories whose resolution changes the turn count. A pin equal to
        // either of these is the defect this test guards.
        const AUTHORED_RAG: &str =
            "ed5156904da04af5af120335dba17f31f2fa8fad5f79f655a44c126411b9d2c9";
        const AUTHORED_REASONING: &str =
            "f08f2b46431c9fe9bb79f457d55d15648436b144d236b01e77839c6a292bd3c5";

        let rows: Vec<(&str, &str, usize)> = SKELETON
            .lines()
            .filter(|line| !line.starts_with('#') && !line.is_empty())
            .map(|line| {
                let mut fields = line.split('|');
                let question_id = fields.next().expect("question id");
                let category = fields.next().expect("category");
                let turns = fields.next().expect("turn count");
                assert!(fields.next().is_none(), "extra field in {line}");
                (
                    question_id,
                    category,
                    turns.parse::<usize>().expect("turn count is a number"),
                )
            })
            .collect();
        assert_eq!(rows.len(), 880, "resolved skeleton row count");

        let digest = |category: Option<&str>| {
            let mut hasher = blake3::Hasher::new();
            for (question_id, row_category, turns) in &rows {
                if category.is_some_and(|wanted| wanted != *row_category) {
                    continue;
                }
                hasher.update(format!("{question_id}|{row_category}|{turns}\n").as_bytes());
            }
            hasher.finalize().to_hex().to_string()
        };

        let (_, pinned) = expected_manifest("qualitative", None).expect("qualitative pin");
        assert_eq!(digest(None), pinned, "whole-config pin");
        for (category, _, pinned) in QUALITATIVE_CATEGORY_MANIFESTS {
            assert_eq!(digest(Some(category)), *pinned, "{category} pin");
        }

        // The two reconstructed sources must not be pinned to the authored
        // count: that pin rejects every faithful resolution of the category.
        assert_eq!(
            digest(Some("rag")),
            expected_manifest("qualitative", Some("rag"))
                .expect("rag pin")
                .1
        );
        assert_ne!(
            expected_manifest("qualitative", Some("rag"))
                .expect("rag pin")
                .1,
            AUTHORED_RAG,
            "the rag pin must be the resolved-count digest, not the authored one"
        );
        assert_ne!(
            expected_manifest("qualitative", Some("reasoning"))
                .expect("reasoning pin")
                .1,
            AUTHORED_REASONING,
            "the reasoning pin must be the resolved-count digest, not the authored one"
        );
    }

    /// The throughput tier pins must be the digests of the **resolved**
    /// skeleton, in the config's pinned order.
    ///
    /// The checked-in skeletons are the resolved `question_id|category|turn_count`
    /// rows for each throughput config, so this ties every tier pin to the same
    /// artifact the whole-config pins are tied to. A pin taken from a different
    /// row order, row set, or turn count fails here.
    #[test]
    fn throughput_tier_pins_are_the_resolved_skeleton_digests() {
        const SKELETONS: &[(&str, &str)] = &[
            (
                "throughput_1k",
                include_str!(
                    "../../../../benches/dataset_public_formats/fixtures/speed_bench/throughput_1k.skeleton"
                ),
            ),
            (
                "throughput_2k",
                include_str!(
                    "../../../../benches/dataset_public_formats/fixtures/speed_bench/throughput_2k.skeleton"
                ),
            ),
            (
                "throughput_8k",
                include_str!(
                    "../../../../benches/dataset_public_formats/fixtures/speed_bench/throughput_8k.skeleton"
                ),
            ),
            (
                "throughput_16k",
                include_str!(
                    "../../../../benches/dataset_public_formats/fixtures/speed_bench/throughput_16k.skeleton"
                ),
            ),
            (
                "throughput_32k",
                include_str!(
                    "../../../../benches/dataset_public_formats/fixtures/speed_bench/throughput_32k.skeleton"
                ),
            ),
            (
                "throughput_100k",
                include_str!(
                    "../../../../benches/dataset_public_formats/fixtures/speed_bench/throughput_100k.skeleton"
                ),
            ),
        ];
        for (config, skeleton) in SKELETONS {
            let rows: Vec<(&str, &str, usize)> = skeleton
                .lines()
                .filter(|line| !line.starts_with('#') && !line.is_empty())
                .map(|line| {
                    let mut fields = line.split('|');
                    let question_id = fields.next().expect("question id");
                    let category = fields.next().expect("category");
                    let turns = fields.next().expect("turn count");
                    assert!(fields.next().is_none(), "extra field in {line}");
                    (
                        question_id,
                        category,
                        turns.parse::<usize>().expect("turn count is a number"),
                    )
                })
                .collect();
            let (expected_rows, _) = expected_manifest(config, None).expect("whole-config pin");
            assert_eq!(
                rows.len(),
                expected_rows,
                "{config} resolved skeleton row count"
            );

            let digest = |tier: Option<&str>| {
                let mut hasher = blake3::Hasher::new();
                for (question_id, row_category, turns) in &rows {
                    if tier.is_some_and(|wanted| wanted != *row_category) {
                        continue;
                    }
                    hasher.update(format!("{question_id}|{row_category}|{turns}\n").as_bytes());
                }
                hasher.finalize().to_hex().to_string()
            };

            let (_, whole_pin) = expected_manifest(config, None).expect("whole-config pin");
            assert_eq!(digest(None), whole_pin, "{config} whole-config pin");

            let mut tier_rows = 0;
            for tier in THROUGHPUT_TIERS {
                let (pinned_rows, tier_pin) =
                    expected_manifest(config, Some(tier)).expect("tier pin");
                assert_eq!(digest(Some(tier)), tier_pin, "{config}/{tier} pin");
                let expected_tier_rows = expected_rows / THROUGHPUT_TIERS.len();
                assert_eq!(pinned_rows, expected_tier_rows, "{config}/{tier} row count");
                tier_rows += pinned_rows;
            }
            assert_eq!(tier_rows, rows.len(), "{config} tiers partition the config");
        }
    }

    fn cache_rows_from_skeleton(skeleton: &str, only_tier: Option<&str>) -> Vec<Value> {
        skeleton
            .lines()
            .filter(|line| !line.is_empty() && !line.starts_with('#'))
            .filter_map(|line| {
                let mut fields = line.split('|');
                let question_id = fields.next()?;
                let category = fields.next()?;
                let turns: usize = fields.next()?.parse().ok()?;
                if only_tier.is_some_and(|tier| tier != category) {
                    return None;
                }
                let messages: Vec<Value> = (0..turns)
                    .map(|turn| {
                        serde_json::json!({
                            "role": "user",
                            "content": format!("{question_id} turn {turn}"),
                        })
                    })
                    .collect();
                Some(serde_json::json!({
                    "question_id": question_id,
                    "category": category,
                    "messages": messages,
                }))
            })
            .collect()
    }

    fn write_cache_rows(path: &Path, rows: &[Value]) {
        let mut buffer = Vec::new();
        for row in rows {
            serde_json::to_writer(&mut buffer, row).expect("cache row serializes");
            buffer.push(b'\n');
        }
        std::fs::write(path, buffer).expect("write cache");
    }

    fn temp_cache_root(label: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "speed-bench-tier-scope-{label}-{}-{}",
            std::process::id(),
            PARTIAL_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).expect("create cache root");
        root
    }

    /// `(question_id, category, messages)` for a cache row, through the typed
    /// channel when the reader decoded it and the generic `Value` otherwise.
    fn row_key(row: &RawRow) -> (String, String, Vec<(String, String)>) {
        if let Some(crate::dataset::loader::TypedRowPayload::SpeedBench(typed)) = &row.typed {
            return (
                String::from_utf8(typed.question_id.to_vec()).expect("question id"),
                String::from_utf8(typed.category.to_vec()).expect("category"),
                typed
                    .messages
                    .iter()
                    .map(|message| {
                        (
                            String::from_utf8(message.role.to_vec()).expect("role"),
                            String::from_utf8(message.content.to_vec()).expect("content"),
                        )
                    })
                    .collect(),
            );
        }
        let value = &row.value;
        (
            value["question_id"]
                .as_str()
                .expect("question id")
                .to_string(),
            value["category"].as_str().expect("category").to_string(),
            value["messages"]
                .as_array()
                .expect("messages")
                .iter()
                .map(|message| {
                    (
                        message["role"].as_str().expect("role").to_string(),
                        message["content"].as_str().expect("content").to_string(),
                    )
                })
                .collect(),
        )
    }

    /// The dataset-boundary check the tier pins cannot make: a whole-config
    /// cache and a tier cache must yield the same rows for the same selector.
    ///
    /// The skeleton digest hashes only `question_id|category|turn_count`, and
    /// every throughput row has one turn, so it cannot see a gated row move
    /// between tiers. This test compares the actual decoded row content on the
    /// two cache paths.
    #[tokio::test]
    async fn whole_config_cache_and_tier_cache_yield_the_same_tier_rows() {
        const SKELETON: &str = include_str!(
            "../../../../benches/dataset_public_formats/fixtures/speed_bench/throughput_1k.skeleton"
        );
        let all = cache_rows_from_skeleton(SKELETON, None);
        let tier = cache_rows_from_skeleton(SKELETON, Some("low_entropy"));
        assert_eq!(all.len(), 1536);
        assert_eq!(tier.len(), 512);

        let whole_root = temp_cache_root("whole");
        let tier_root = temp_cache_root("tier");
        write_cache_rows(&whole_root.join("throughput_1k.jsonl"), &all);
        write_cache_rows(&tier_root.join("throughput_1k__low_entropy.jsonl"), &tier);

        let config = pinned_config(Arc::new(RecordingFetcher::default()));
        let whole =
            load_resolved_rows_in(&config, "throughput_1k", Some("low_entropy"), &whole_root)
                .await
                .expect("whole-config cache");
        let scoped =
            load_resolved_rows_in(&config, "throughput_1k", Some("low_entropy"), &tier_root)
                .await
                .expect("tier cache");

        // The whole-config read returns every row; the composer filters to the
        // selector's tier. The tier read returns exactly that tier.
        let whole_tier: Vec<_> = whole
            .iter()
            .map(row_key)
            .filter(|(_, category, _)| category == "low_entropy")
            .collect();
        let scoped_rows: Vec<_> = scoped.iter().map(row_key).collect();
        assert_eq!(whole_tier.len(), 512);
        assert_eq!(whole_tier, scoped_rows);

        let _ = std::fs::remove_dir_all(&whole_root);
        let _ = std::fs::remove_dir_all(&tier_root);
    }

    #[test]
    fn gated_messages_match_upstream_wording() {
        let message = no_credentials_message();
        assert!(
            message.contains("no HuggingFace credentials were found"),
            "{message}"
        );
        assert!(message.contains("$HF_TOKEN"), "{message}");
        assert!(message.contains("hf auth login"), "{message}");
        assert!(message.contains("cannot be automated"), "{message}");

        let message = not_authorized_message();
        assert!(message.contains("You are authenticated"), "{message}");
        assert!(message.contains("has not been granted access"), "{message}");
        assert!(message.contains("No re-login is needed"), "{message}");

        let message = rejected_credentials_message();
        assert!(message.contains("rejected the credentials"), "{message}");
        assert!(
            message.contains("expired, revoked, or lacks read scope"),
            "{message}"
        );
    }

    #[test]
    fn resolution_failed_distinguishes_gated_faults() {
        let network = AcquisitionPolicy::default();
        let plain = resolution_failed_message(
            "qualitative",
            &DatasetError::Validation("connection reset".to_string()),
            &network,
        );
        // The exact DatasetError Display prefix is an implementation detail;
        // assert on the stable parts instead.
        assert!(
            plain.starts_with(
                "Failed to resolve SPEED-Bench 'qualitative' from its source datasets: "
            ),
            "{plain}"
        );
        assert!(plain.contains("connection reset"), "{plain}");
        assert!(!plain.contains("Underlying error"), "{plain}");

        let gated = resolution_failed_message(
            "qualitative",
            &DatasetError::Validation(format!("{GATED_SOURCE} is gated")),
            &network,
        );
        assert!(gated.contains("has not been granted access"), "{gated}");
        assert!(gated.contains("Underlying error:"), "{gated}");

        // Cache-only resolution never contacts an origin, so a failure naming
        // the gated source is a cache miss, not an access verdict.
        let miss = resolution_failed_message(
            "qualitative",
            &DatasetError::Validation(format!(
                "offline mode: dataset {GATED_SOURCE:?} is not present in the cache"
            )),
            &AcquisitionPolicy::CacheOnly {
                hf_endpoint: crate::dataset::loader::hugging_face_endpoint(),
                hf_hub_cache: None,
                remote_cache_dir: None,
            },
        );
        assert!(
            miss.starts_with(
                "Failed to resolve SPEED-Bench 'qualitative' from its source datasets: "
            ) && miss.contains("offline mode"),
            "{miss}"
        );
        assert!(!miss.contains("has not been granted access"), "{miss}");
        assert!(miss.contains("pre-stage its resolved cache"), "{miss}");
    }

    #[test]
    fn turns_to_messages_projects_columns_like_upstream() {
        let row = serde_json::json!({
            "question_id": "q",
            "category": "stem",
            "turns": ["a", "b"],
            "source": "s",
        });
        let projected = turns_to_messages(&row).expect("project");
        let keys: Vec<&String> = projected.as_object().expect("object").keys().collect();
        assert_eq!(keys, ["question_id", "category", "source", "messages"]);
        assert_eq!(
            projected["messages"],
            serde_json::json!([
                {"role": "user", "content": "a"},
                {"role": "user", "content": "b"},
            ])
        );
        assert!(turns_to_messages(&serde_json::json!({"question_id": "q"})).is_err());
    }

    #[test]
    fn partial_paths_are_unique_per_process_and_call() {
        let cache = Path::new("/tmp/x/qualitative.jsonl");
        let first = partial_path(cache);
        let second = partial_path(cache);
        assert_ne!(first, second);
        let text = first.display().to_string();
        assert!(text.starts_with("/tmp/x/qualitative.jsonl."), "{text}");
        assert!(text.ends_with(".partial"), "{text}");
    }

    #[test]
    fn concurrent_publication_is_atomic_and_leaves_no_partials() {
        let dir = std::env::temp_dir().join(format!(
            "speed-bench-concurrent-{}-{}",
            std::process::id(),
            PARTIAL_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let cache = dir.join("qualitative.jsonl");

        const WRITERS: usize = 8;
        const ROWS_PER_WRITER: usize = 64;
        let mut handles = Vec::new();
        for writer in 0..WRITERS {
            let cache = cache.clone();
            handles.push(std::thread::spawn(move || {
                let partial = partial_path(&cache);
                // Enough rows that a torn or interleaved publication could
                // not parse as one writer's complete JSONL output.
                let rows: Vec<Value> = (0..ROWS_PER_WRITER)
                    .map(|i| row(&format!("writer-{writer}-{i}"), "stem", &["resolved"]))
                    .collect();
                write_jsonl(&partial, &rows).expect("write partial");
                std::fs::rename(&partial, &cache).expect("publish");
                partial
            }));
        }
        let mut partials: Vec<PathBuf> = handles
            .into_iter()
            .map(|handle| handle.join().expect("writer panicked"))
            .collect();
        // Every writer was handed its own partial path...
        partials.sort();
        partials.dedup();
        assert_eq!(partials.len(), WRITERS);
        // ...and publishing consumed every one of them.
        for partial in &partials {
            assert!(!partial.exists(), "stray {}", partial.display());
        }
        // The last rename wins, so the cache holds exactly one writer's
        // complete output: parseable, full length, single writer id.
        let published = read_cache_rows(&cache).expect("read published cache");
        assert_eq!(published.len(), ROWS_PER_WRITER);
        let mut writers: Vec<String> = published
            .iter()
            .filter_map(|row| {
                let id = match row.typed.as_ref() {
                    Some(crate::dataset::loader::TypedRowPayload::SpeedBench(typed)) => {
                        std::str::from_utf8(&typed.question_id).ok()
                    }
                    _ => row.value["question_id"].as_str(),
                }?;
                id.rsplit('-').nth(1).map(str::to_string)
            })
            .collect();
        writers.sort();
        writers.dedup();
        assert_eq!(writers.len(), 1, "mixed writers: {writers:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn full_config_order_survives_projection_and_cache_round_trip() {
        // Deliberately non-sorted ids with distinct categories and turn
        // counts: upstream resolves the whole config in the pinned parquet
        // order, so the projection and the manifest digest must pin that
        // order, not just the set of rows.
        let source_rows = [
            serde_json::json!({"question_id": "q-7", "category": "stem", "turns": ["a"], "source": "s"}),
            serde_json::json!({"question_id": "q-1", "category": "summarization", "turns": ["a", "b"], "source": "s"}),
            serde_json::json!({"question_id": "q-3", "category": "stem", "turns": ["a", "b", "c"], "source": "s"}),
            serde_json::json!({"question_id": "q-2", "category": "writing", "turns": [], "source": "s"}),
        ];
        let resolved: Vec<Value> = source_rows
            .iter()
            .map(turns_to_messages)
            .collect::<Result<Vec<Value>>>()
            .expect("project");

        let ids: Vec<&str> = resolved
            .iter()
            .map(|row| row["question_id"].as_str().expect("id"))
            .collect();
        assert_eq!(ids, ["q-7", "q-1", "q-3", "q-2"]);
        let turn_counts: Vec<usize> = resolved
            .iter()
            .map(|row| row["messages"].as_array().expect("messages").len())
            .collect();
        assert_eq!(turn_counts, [1, 2, 3, 0]);
        // Turn text stays in row order.
        assert_eq!(
            resolved[1]["messages"],
            serde_json::json!([
                {"role": "user", "content": "a"},
                {"role": "user", "content": "b"},
            ])
        );

        // The skeleton digest is deterministic for the same ordered rows...
        let (count, digest) = skeleton_digest(&resolved);
        assert_eq!(count, 4);
        assert_eq!(skeleton_digest(&resolved).1, digest);
        // ...and order-sensitive: a permutation of the same rows is a
        // different manifest.
        let mut permuted = resolved.clone();
        permuted.swap(0, 3);
        assert_ne!(skeleton_digest(&permuted).1, digest);

        // The cache round trip preserves both order and content, so a
        // pre-staged cache validated against the manifest is exactly the
        // resolved config.
        let dir = std::env::temp_dir().join(format!(
            "speed-bench-order-{}-{}",
            std::process::id(),
            PARTIAL_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let cache = dir.join("qualitative.jsonl");
        write_jsonl(&cache, &resolved).expect("write");
        let reread: Vec<Value> = read_cache_rows(&cache)
            .expect("read")
            .iter()
            .map(row_to_json)
            .collect();
        assert_eq!(reread, resolved);
        assert_eq!(skeleton_digest(&reread).1, digest);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Project one cache row back to the authored JSON shape.
    ///
    /// A conforming row arrives through the typed channel; the one row in the
    /// round-trip fixture with an empty `messages` array is not a valid
    /// SPEED-Bench record, so it stays on the generic `Value` path. Both forms
    /// project to the same shape the writer produced.
    fn row_to_json(row: &RawRow) -> Value {
        let Some(crate::dataset::loader::TypedRowPayload::SpeedBench(typed)) = row.typed.as_ref()
        else {
            return row.value.clone();
        };
        serde_json::json!({
            "question_id": std::str::from_utf8(&typed.question_id).expect("id is UTF-8"),
            "category": std::str::from_utf8(&typed.category).expect("category is UTF-8"),
            "messages": typed
                .messages
                .iter()
                .map(|message| serde_json::json!({
                    "role": std::str::from_utf8(&message.role).expect("role is UTF-8"),
                    "content": std::str::from_utf8(&message.content).expect("content is UTF-8"),
                }))
                .collect::<Vec<_>>(),
        })
    }
}
