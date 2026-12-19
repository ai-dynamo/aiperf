// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Online, cache-only, and local tokenizer acquisition for workload preparation.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::dataset::{DatasetError, DatasetFetcher, HttpDatasetFetcher};
use aiperf_core::config::model::BenchmarkRun;
use aiperf_core::model::report::oracle_log::tokenizer::HfOfflineCacheWarmingSkipped;
use aiperf_core::model::report::oracle_log::tokenizer::TokenizerDetected;
use aiperf_core::model::report::oracle_log::tokenizer::TokenizersValidated;
use aiperf_core::protocol::protocol_dto::{TokenizerBindingIdentity, TokenizerSpec};
#[cfg(feature = "hub-download")]
use aiperf_core::tokenizers::download_hugging_face_tokenizer;
use aiperf_core::tokenizers::metadata::open_regular_file;
use aiperf_core::tokenizers::{
    ClassPipeline, HuggingFaceTokenizer, TiktokenEncoding, find_tiktoken_model_file,
    hugging_face_hub_cache, hugging_face_offline, is_downloadable_tokenizer_file,
    is_hugging_face_repository_id, offline_snapshot_directory, offline_snapshot_in_cache,
};
use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::Deserialize;
use serde_json::{Value, value::RawValue};
use url::Url;

use crate::tokenizer_resolution::{
    ALIAS_SEARCH_LIMIT, AliasOutcome, ambiguous_tokenizer_error, is_hf_cached, offline_candidates,
    parse_search_response, safe_sibling_path, select_alias, warn_on_declared_custom_code,
    warn_on_local_declared_custom_code,
};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuthoredTokenizerV2 {
    pub name: String,
    #[serde(default = "default_revision")]
    pub revision: String,
    #[serde(default)]
    pub trust_remote_code: bool,
    #[serde(default)]
    pub apply_chat_template: bool,
    /// Opt-in server-side tokenizer origin; offloads tokenization to the
    /// inference server's `/tokenize` and `/detokenize` endpoints.
    #[serde(default)]
    pub server_url: Option<String>,
    /// Per-wire-model authored tokenizer names, keyed by wire model name.
    ///
    /// Present only when the run derives tokenizer names from the model names;
    /// each entry is resolved through the same alias policy as `name`.
    #[serde(default)]
    pub per_model: BTreeMap<String, String>,
}

pub fn default_revision() -> String {
    "main".into()
}

/// Actionable diagnostic for a tokenizer repository AIPerf cannot load natively.
///
/// The native tokenizer accepts `tokenizer.json` (HuggingFace fast), a native
/// `tiktoken.model` / `tokenizer.model` / `*.tiktoken` BPE vocab (Kimi/Qwen/
/// DeepSeek-class), or a built-in tiktoken encoding, and never executes
/// repository Python. A repository that ships none of these — only a custom
/// Python tokenizer with no vocab file AIPerf can parse — cannot be loaded.
/// Substituting a different tokenizer would silently report wrong token counts —
/// the worst failure for a benchmark tool — so this fails closed with guidance.
pub fn remote_code_tokenizer_error(name: &str) -> String {
    format!(
        "tokenizer {name:?} cannot be loaded by AIPerf's native tokenizer: the repository \
         provides neither a `tokenizer.json` nor a native tiktoken vocab file \
         (`tiktoken.model`, `tokenizer.model`, or `*.tiktoken`) and requires executing custom \
         repository code (`trust_remote_code`), which the native tokenizer never does. Loading \
         a substitute tokenizer would report incorrect token counts, so AIPerf refuses rather \
         than guess. Point the tokenizer at a repository or local directory that contains a \
         `tokenizer.json` or a tiktoken vocab file, or run with `--use-server-token-count` so \
         the endpoint's reported `usage` supplies authoritative token counts."
    )
}

/// Reject a resolved tokenizer directory that has no native-loadable tokenizer,
/// naming the model in an actionable error. A directory is native-loadable when
/// it holds either a `tokenizer.json` (HuggingFace fast path) or a native
/// tiktoken vocab file (`tiktoken.model` / `tokenizer.model` / `*.tiktoken`).
/// Shared by every resolver so a custom-code-only repository fails identically
/// instead of surfacing a bare "No such file" at tokenizer load time.
pub fn ensure_native_tokenizer_loadable(name: &str, directory: &Path) -> Result<()> {
    ensure!(
        directory.join("tokenizer.json").is_file()
            || find_tiktoken_model_file(directory)?.is_some(),
        "{}",
        remote_code_tokenizer_error(name)
    );
    Ok(())
}

/// Whether `revision` names an immutable Hub commit: a full 40-hex id.
///
/// A branch name, a short id and a tag are all mutable or ambiguous, so only a
/// full commit id can be served from a warm cache without asking the Hub
/// whether it still points where it did.
fn is_immutable_revision(revision: &str) -> bool {
    revision.len() == 40 && revision.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// Whether a failed named-ref lookup is transient enough to disclose and use a
/// completed snapshot. Definite origin answers such as 404/403 stay
/// fatal: they can mean the ref, repository, or authorization actually changed.
fn metadata_failure_allows_cached_fallback(error: &DatasetError) -> bool {
    match error {
        DatasetError::Download(_) | DatasetError::Transient(_) => true,
        DatasetError::HttpStatus { status, .. } => *status == 429 || *status >= 500,
        _ => false,
    }
}

/// Every file the native tokenizer loader consults for tokenization semantics,
/// in the order the loader reads them.
///
/// A warm snapshot is accepted only when it carries all of them. The hub cache
/// records no listing of the files a user chose not to download, so a snapshot
/// that omits one of these is indistinguishable from a repository that never
/// had it — and each one changes the token stream when the repository does have
/// it:
///
/// * `tokenizer_config.json` carries `tokenizer_class`, the inline chat
///   template, `clean_up_tokenization_spaces`, `added_tokens_decoder` and the
///   special-token declarations.
/// * `config.json`'s `model_type` selects the tokenizer pipeline
///   (`ClassPipeline::from_repository_configs`); without it a
///   `LlamaTokenizer` repository silently tokenizes through the Llama pipeline
///   instead of the generic backend one. Its `{kind}_token_id` is also the last
///   BOS/EOS fallback.
/// * `special_tokens_map.json` supplies the `{kind}_token` strings
///   `resolve_special_token` reads after `tokenizer_config.json`, the
///   `special_tokens` map every chat-template render receives, and the
///   special-token curation that gates the `config.json` fallback.
/// * `generation_config.json` supplies the numeric `{kind}_token_id` fallback
///   for a repository whose tokenizer metadata declares no curation at all
///   (GPT-2-style repositories declare BOS/EOS only there).
/// * `chat_template.jinja` takes priority over the inline
///   `tokenizer_config.json` template in `StrictChatTemplate::load`, so a
///   repository that ships both — or only the sidecar — would otherwise render
///   a different prompt and count different tokens.
///
/// Files acquisition downloads but the loader never reads are deliberately
/// absent from this set: `vocab.json`, `merges.txt` and `chat_template.json`
/// reach only the Python slow tokenizers, so omitting one cannot change a
/// native count. `tiktoken.model`, `tokenizer.model` and `*.tiktoken` are the
/// loadable-vocab alternative to `tokenizer.json`, so the loadability check in
/// [`warm_snapshot_is_complete`] already requires one of them.
///
/// The cost of requiring the whole set is one metadata round trip per run for a
/// repository that genuinely ships none of an optional file, never a
/// re-download: acquisition reuses its own completed commit-keyed directory. A
/// full `snapshot_download` populates every one of these, so a complete hub
/// cache still hits.
const WARM_SNAPSHOT_REQUIRED_FILES: [&str; 5] = [
    "tokenizer_config.json",
    "config.json",
    "special_tokens_map.json",
    "generation_config.json",
    "chat_template.jinja",
];

/// Why a warm Hub snapshot cannot stand in for acquisition, or `Ok(())` when it
/// can.
///
/// Acquisition downloads the revision-complete artifact set
/// ([`is_downloadable_tokenizer_file`]) plus the advertised `config.json`. A
/// warm snapshot holds whatever the user's own tooling fetched, so it is
/// accepted only when it carries a natively loadable tokenizer
/// (`tokenizer.json` or a tiktoken vocab) and every file in
/// [`WARM_SNAPSHOT_REQUIRED_FILES`]. A snapshot missing any of them is a miss,
/// not an error: acquisition fetches the revision-complete set and owns the
/// diagnostic.
fn warm_snapshot_is_complete(name: &str, directory: &Path) -> Result<(), String> {
    ensure_native_tokenizer_loadable(name, directory).map_err(|error| error.to_string())?;
    for required in WARM_SNAPSHOT_REQUIRED_FILES {
        if !directory.join(required).is_file() {
            return Err(format!("no {required}"));
        }
    }
    Ok(())
}

/// Preparation-time tokenizer acquisition for protocol-v2 online workloads.
///
/// The native implementation accepts built-in encodings and local paths
/// without IO, or resolves a Hugging Face repository revision to an immutable
/// commit and caches the exact tokenizer files through AIPerf's Clock-injected
/// HTTP fetcher. A distribution with an internal artifact store can replace
/// this implementation without changing workload or coordinator code.
pub trait OnlineTokenizerSourceResolver: Send + Sync {
    /// Resolve authored tokenizer identity to a built-in name or local source,
    /// reporting the oracle's `AutoTokenizer.from_pretrained` argument for it
    /// in [`ResolvedTokenizerSource::name_or_path`].
    ///
    /// Lowering records that argument per binding so the loader selects the
    /// tokenizer class the oracle selects: online the oracle passes the
    /// alias-resolved Hub repository id, and a few repository ids load the raw
    /// `tokenizer.json` pipeline by name. A source that loads under its own
    /// path (a built-in, a local directory or an offline snapshot) reports
    /// [`ResolvedTokenizerSource::by_path`].
    fn resolve_with_identity(
        &self,
        name: &str,
        revision: &str,
        trust_remote_code: bool,
    ) -> Result<ResolvedTokenizerSource>;

    /// The source alone, for callers that need no load identity.
    fn resolve(&self, name: &str, revision: &str, trust_remote_code: bool) -> Result<String> {
        self.resolve_with_identity(name, revision, trust_remote_code)
            .map(|resolved| resolved.source)
    }
}

/// Cache-only tokenizer resolution without native validation timers or fetches.
///
/// Hosted preparation can use this resolver for built-ins, explicit local paths
/// and exact Hub repository/revision cache entries. This does not perform native
/// alias or controller-cache discovery. Local paths are validated by the tokenizer
/// loader; unusable snapshots fail there. Named revisions use the cache's ref file,
/// while commit revisions select the exact snapshot. A cache miss is an error,
/// never a network fallback. Set `cache_dir` explicitly for environment-independent
/// lookup; the default reads the standard Hub-cache environment variables.
#[derive(Debug, Default)]
pub struct CachedOnlineTokenizerSourceResolver {
    /// Explicit Hub cache root; absence selects the standard Hub cache layout.
    pub cache_dir: Option<PathBuf>,
}

impl OnlineTokenizerSourceResolver for CachedOnlineTokenizerSourceResolver {
    /// A cached Hub snapshot loads under the repository id unless the Hub is
    /// offline: the oracle passes the id for an online (cache-warm) load and
    /// the snapshot path offline. This resolver performs no alias resolution,
    /// so a cache hit is already the repository id itself.
    fn resolve_with_identity(
        &self,
        name: &str,
        revision: &str,
        _trust_remote_code: bool,
    ) -> Result<ResolvedTokenizerSource> {
        if name
            .parse::<aiperf_core::tokenizers::TiktokenEncoding>()
            .is_ok()
            || aiperf_core::tokenizers::is_local_tokenizer_path(name)
        {
            return Ok(ResolvedTokenizerSource::by_path(name.to_owned()));
        }
        ensure!(
            is_hugging_face_repository_id(name),
            "cache-only tokenizer.name is not a valid Hugging Face repository ID; use a repository ID or a local tokenizer directory; online acquisition is not time-free and is not supported here"
        );
        ensure!(
            is_hugging_face_repository_id(revision) && !revision.contains('/'),
            "cache-only tokenizer.revision is not a valid cached revision; use a cached ref or commit, or a local tokenizer directory; online acquisition is not time-free and is not supported here"
        );
        let cache = self
            .cache_dir
            .clone()
            .or_else(hugging_face_hub_cache)
            .ok_or_else(|| anyhow!("no Hugging Face cache directory is configured for cache-only tokenizer.name={name:?}, tokenizer.revision={revision:?}; set cache_dir or HF_HUB_CACHE, or use a local tokenizer directory; online acquisition is not time-free and is not supported here"))?;
        let snapshot = aiperf_core::tokenizers::offline_snapshot_in_cache(&cache, name, revision)
            .map_err(|_| anyhow!("cache-only tokenizer.name/tokenizer.revision lookup failed for repository {name:?}, revision {revision:?}, cache {cache:?}; use a local tokenizer directory or populate this cache before preparation; online acquisition is not time-free and is not supported here"))?;
        Ok(ResolvedTokenizerSource {
            repository: Some(name.to_owned()),
            source: tokenizer_directory_to_string(&snapshot)?,
            name_or_path: oracle_name_or_path(Some(name.to_owned()), hugging_face_offline()),
        })
    }
}

/// Resolves built-in, local, and Hugging Face tokenizers.
pub struct NativeOnlineTokenizerSourceResolver {
    fetcher: Arc<dyn DatasetFetcher>,
    cache_directory: PathBuf,
    hugging_face_endpoint: String,
}

impl fmt::Debug for NativeOnlineTokenizerSourceResolver {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("NativeOnlineTokenizerSourceResolver")
            .field("cache_directory", &self.cache_directory)
            .field("hugging_face_endpoint", &self.hugging_face_endpoint)
            .finish_non_exhaustive()
    }
}

/// Name of the environment variable backing the tokenizer cache directory
/// resolved by [`NativeOnlineTokenizerSourceResolver::default`].
///
/// @env type: path
/// @env default: tokenizer: .cache/aiperf; eval: XDG/HOME cache
/// @env description: Shared cache base, read as a raw OS path. The tokenizer appends `tokenizers-rust` and, when unset, keeps its `.cache/aiperf` base. The eval source cache uses `$AIPERF_CACHE_DIR/eval` when set; otherwise an absolute non-empty `$XDG_CACHE_HOME/aiperf/eval`, then an absolute `$HOME/.cache/aiperf/eval`. Empty or relative XDG cache roots are ignored. Eval cache directories are owner-private (0700); `eval dataset lock --cache-dir` and `eval dataset acquire --cache-dir` select the eval root directly.
pub const TOKENIZER_CACHE_DIR_ENV: &str = "AIPERF_CACHE_DIR";

impl Default for NativeOnlineTokenizerSourceResolver {
    fn default() -> Self {
        let cache_directory = aiperf_core::env::read_raw_os(TOKENIZER_CACHE_DIR_ENV)
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(".cache/aiperf"))
            .join("tokenizers-rust");
        Self {
            fetcher: Arc::new(HttpDatasetFetcher::new(cache_directory.join("downloads"))),
            cache_directory,
            hugging_face_endpoint: std::env::var("HF_ENDPOINT")
                .unwrap_or_else(|_| "https://huggingface.co".into()),
        }
    }
}

impl NativeOnlineTokenizerSourceResolver {
    /// The [`Default`] resolver with the ambient `.netrc` credential disabled,
    /// whatever `AIPERF_HTTP_TRUST_ENV` selects. Hosted acquisition uses it.
    pub fn without_ambient_netrc() -> Self {
        let resolver = Self::default();
        Self {
            fetcher: Arc::new(
                HttpDatasetFetcher::new(resolver.cache_directory.join("downloads"))
                    .with_trust_env(false),
            ),
            ..resolver
        }
    }

    pub fn new(fetcher: Arc<dyn DatasetFetcher>, cache_directory: PathBuf) -> Self {
        Self {
            fetcher,
            cache_directory,
            hugging_face_endpoint: "https://huggingface.co".into(),
        }
    }

    /// Return the commit-keyed tokenizer cache root.
    pub fn cache_directory(&self) -> &Path {
        &self.cache_directory
    }

    /// Fetch `name`@`revision` into its commit-keyed directory and return the
    /// directory and the commit it resolved to.
    pub async fn resolve_remote(&self, name: &str, revision: &str) -> Result<(PathBuf, String)> {
        validate_repository_id(name)?;
        let token = hugging_face_token();
        let metadata_url = hugging_face_model_url(
            &self.hugging_face_endpoint,
            name,
            Some(("revision", revision)),
        )?;
        let metadata = match if is_immutable_revision(revision) {
            self.fetcher
                .fetch(
                    &metadata_url,
                    &tokenizer_metadata_cache_key(name, revision),
                    token.as_deref(),
                )
                .await
        } else {
            // A branch or tag is only a ref, never a durable cache identity.
            // Resolve it fresh; the artifacts below are cached by the commit
            // this response names, so an unchanged ref still avoids downloads.
            self.fetcher
                .fetch_uncached(&metadata_url, token.as_deref(), None)
                .await
        } {
            Ok(metadata) => metadata,
            Err(error) => {
                if !is_immutable_revision(revision)
                    && metadata_failure_allows_cached_fallback(&error)
                    && let Some((_repository, commit, directory)) =
                        self.cached_revision_resolution(name, revision)
                {
                    tracing::warn!(
                        tokenizer = %name,
                        revision,
                        cached_commit = %commit,
                        cache_path = %directory.display(),
                        error = %error,
                        "could not revalidate the tokenizer revision; using the last complete \
                         cached snapshot, which may be stale"
                    );
                    return Ok((directory, commit));
                }
                return Err(self
                    .explain_metadata_failure(name, revision, token.as_deref(), error)
                    .await);
            }
        };
        let metadata: Value = serde_json::from_slice(&metadata)
            .context("decoding Hugging Face tokenizer repository metadata")?;
        let commit = metadata
            .get("sha")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("Hugging Face tokenizer metadata has no commit sha"))?;
        ensure!(
            commit.len() == 40 && commit.bytes().all(|byte| byte.is_ascii_hexdigit()),
            "Hugging Face returned invalid tokenizer commit {commit:?}"
        );
        if !is_immutable_revision(revision)
            && let Some((_repository, previous_commit, _directory)) =
                self.cached_revision_resolution(name, revision)
            && previous_commit != commit
        {
            tracing::info!(
                tokenizer = %name,
                revision,
                previous_commit = %previous_commit,
                resolved_commit = %commit,
                "tokenizer revision moved; fetching the new commit's artifacts"
            );
        }
        let resolved_directory = self.commit_directory(name, commit);
        let complete_marker = resolved_directory.join(TOKENIZER_COMPLETE_MARKER);
        if pinned_cache_is_complete(&resolved_directory, commit) {
            self.record_revision(name, revision, name, commit);
            return Ok((resolved_directory, commit.to_owned()));
        }

        match revision_siblings(&metadata)? {
            Some(siblings) => {
                // Revision-complete artifact set: every sibling the shared
                // tokenizer-artifact predicate selects, exactly as the `hf-hub`
                // `main` path downloads, so a pinned revision and `main` of the
                // same repository yield the same local files (chat templates,
                // special-token maps, vocab/merges, tiktoken vocabularies).
                // Every listed name is validated before anything is fetched: a
                // sibling name is network input and must never escape the cache.
                let artifacts = siblings
                    .iter()
                    .filter(|file| is_downloadable_tokenizer_file(file))
                    .map(|sibling| {
                        safe_sibling_path(sibling)
                            .map(|relative| (sibling, relative))
                            .ok_or_else(|| {
                                anyhow!(
                                    "Hugging Face listed an unsafe tokenizer file name \
                                     {sibling:?} for {name:?}@{commit}"
                                )
                            })
                    })
                    .collect::<Result<Vec<_>>>()?;
                for (sibling, relative) in artifacts {
                    let bytes = self
                        .fetch_file(name, commit, sibling, token.as_deref())
                        .await
                        .with_context(|| {
                            format!("downloading tokenizer file {sibling:?} from {name:?}@{commit}")
                        })?;
                    persist_tokenizer_file(&resolved_directory.join(relative), bytes.as_ref())?;
                }
                // config.json's model_type selects the tokenizer pipeline, so
                // an advertised config is required: even a 404 fails instead of
                // silently selecting a different token stream. Generation
                // config remains optional EOS enrichment. No completion marker
                // is written until every required artifact has landed.
                if siblings.iter().any(|file| file == "config.json") {
                    let bytes = self
                        .fetch_file(name, commit, "config.json", token.as_deref())
                        .await
                        .context("downloading advertised tokenizer model config")?;
                    persist_tokenizer_file(
                        &resolved_directory.join("config.json"),
                        bytes.as_ref(),
                    )?;
                }
                if siblings.iter().any(|file| file == "generation_config.json")
                    && let Some(bytes) = self
                        .fetch_optional_file(
                            name,
                            commit,
                            "generation_config.json",
                            token.as_deref(),
                        )
                        .await?
                {
                    persist_tokenizer_file(
                        &resolved_directory.join("generation_config.json"),
                        bytes.as_ref(),
                    )?;
                }
            }
            None => {
                // A Hub-compatible mirror that omits the sibling listing: probe
                // the known artifact names. Only a confirmed `404` means a file
                // is absent; any other failure (timeout, 5xx, refused redirect)
                // fails the resolution before the completion marker is written,
                // so a transient error never leaves a permanently partial cache.
                // `tokenizer.json` (HuggingFace fast path) first; a repository
                // without one may ship a native tiktoken vocab (Kimi/Qwen/
                // DeepSeek) or only custom code, and
                // `ensure_native_tokenizer_loadable` decides loadability.
                if let Some(bytes) = self
                    .fetch_optional_file(name, commit, "tokenizer.json", token.as_deref())
                    .await?
                {
                    persist_tokenizer_file(
                        &resolved_directory.join("tokenizer.json"),
                        bytes.as_ref(),
                    )?;
                } else {
                    for vocab_name in ["tiktoken.model", "tokenizer.model"] {
                        if let Some(bytes) = self
                            .fetch_optional_file(name, commit, vocab_name, token.as_deref())
                            .await?
                        {
                            persist_tokenizer_file(
                                &resolved_directory.join(vocab_name),
                                bytes.as_ref(),
                            )?;
                            break;
                        }
                    }
                }
                for optional in [
                    "tokenizer_config.json",
                    "special_tokens_map.json",
                    "chat_template.jinja",
                    "config.json",
                    "generation_config.json",
                ] {
                    if let Some(bytes) = self
                        .fetch_optional_file(name, commit, optional, token.as_deref())
                        .await?
                    {
                        persist_tokenizer_file(&resolved_directory.join(optional), bytes.as_ref())?;
                    }
                }
            }
        }
        let completion = pinned_completion_metadata(&resolved_directory, commit)?;
        persist_tokenizer_file(&complete_marker, completion.as_bytes())?;
        self.record_revision(name, revision, name, commit);
        Ok((resolved_directory, commit.to_owned()))
    }

    /// Attach the most specific context available to a failed tokenizer
    /// metadata fetch.
    ///
    /// A `404` on `{endpoint}/api/models/{name}/revision/{revision}` cannot by
    /// itself say whether the repository or the pinned revision is missing, and
    /// the two have different fixes. When a non-default revision `404`s, the
    /// revision-less model URL is probed once — only on this already-failing
    /// path — so the diagnostic names the right one.
    pub async fn explain_metadata_failure(
        &self,
        name: &str,
        revision: &str,
        token: Option<&str>,
        error: DatasetError,
    ) -> anyhow::Error {
        let context = format!("resolving tokenizer repository {name:?}@{revision:?}");
        let is_not_found = matches!(error, DatasetError::HttpStatus { status: 404, .. });
        if !is_not_found || revision == default_revision() {
            return anyhow::Error::from(error).context(context);
        }
        let Ok(model_url) = hugging_face_model_url(&self.hugging_face_endpoint, name, None) else {
            return anyhow::Error::from(error).context(context);
        };
        match self.fetcher.fetch_uncached(&model_url, token, None).await {
            Ok(_) => anyhow::Error::from(error)
                .context(format!("{context}: the pinned revision does not exist")),
            Err(DatasetError::HttpStatus { status: 404, .. }) => anyhow::Error::from(error)
                .context(format!("{context}: the repository does not exist")),
            Err(_) => anyhow::Error::from(error).context(format!(
                "{context}: could not confirm whether the repository or the pinned revision \
                 is missing"
            )),
        }
    }

    /// The commit-keyed cache directory for `name` at `commit`.
    pub fn commit_directory(&self, name: &str, commit: &str) -> PathBuf {
        // The artifact-set version is part of the cache identity so a directory
        // populated under an older, narrower artifact policy is never reused.
        self.cache_directory.join(
            blake3::hash(format!("{name}\0{commit}\0{TOKENIZER_ARTIFACT_SET_VERSION}").as_bytes())
                .to_hex()
                .as_str(),
        )
    }

    /// The record file for `name`@`revision` under `revisions/`, where `name`
    /// is either an authored tokenizer name or a resolved repository id.
    pub fn revision_record_path(&self, name: &str, revision: &str) -> PathBuf {
        self.cache_directory.join("revisions").join(
            blake3::hash(
                format!("{name}\0{revision}\0{TOKENIZER_ARTIFACT_SET_VERSION}").as_bytes(),
            )
            .to_hex()
            .as_str(),
        )
    }

    /// Record that `name`@`revision` resolved to `repository` at `commit`, so an
    /// offline run of the same authored name (alias or full id) finds the
    /// completed directory without Hub metadata. The record is written
    /// atomically, skipped when it already says the same thing (a read-only
    /// cache keeps working), and best-effort: a failed write costs only the
    /// offline shortcut, so it is logged at `debug!` rather than failing an
    /// otherwise successful resolution.
    pub fn record_revision(&self, name: &str, revision: &str, repository: &str, commit: &str) {
        let record = format!("{commit} {repository}");
        let path = self.revision_record_path(name, revision);
        if read_revision_record(&path).as_deref() == Some(record.as_str()) {
            return;
        }
        if let Err(error) = persist_tokenizer_file(&path, record.as_bytes()) {
            tracing::debug!(
                tokenizer = %name,
                revision,
                error = %error,
                "could not record the tokenizer revision for offline reuse"
            );
        }
    }

    /// The completed directory an earlier online run recorded for
    /// `name`@`revision`, and the repository it holds, located with no network
    /// access; `None` when there is no valid record or the directory is not
    /// complete.
    pub fn cached_revision_directory(
        &self,
        name: &str,
        revision: &str,
    ) -> Option<(String, PathBuf)> {
        self.cached_revision_resolution(name, revision)
            .map(|(repository, _commit, directory)| (repository, directory))
    }

    /// The repository, immutable commit, and complete directory recorded for a
    /// named revision. Keeping the commit in this internal result makes a
    /// revalidation fallback explicit about exactly which snapshot it serves.
    fn cached_revision_resolution(
        &self,
        name: &str,
        revision: &str,
    ) -> Option<(String, String, PathBuf)> {
        let record = read_revision_record(&self.revision_record_path(name, revision))?;
        let (commit, repository) = record.split_once(' ')?;
        if commit.len() != 40
            || !commit.bytes().all(|byte| byte.is_ascii_hexdigit())
            || !is_hugging_face_repository_id(repository)
        {
            return None;
        }
        let directory = self.commit_directory(repository, commit);
        pinned_cache_is_complete(&directory, commit)
            .then(|| (repository.to_owned(), commit.to_owned(), directory))
    }

    /// Offline resolution with no network access, in Python
    /// `_resolve_local_snapshot` candidate order (the name, then its single
    /// cached alias). For each candidate, AIPerf's own completed pinned-revision
    /// cache is tried first, then the Hugging Face hub snapshot for the
    /// revision. `controller_repository`, when shipped, is the only candidate.
    /// A miss names the user's input, as Python's single message does.
    pub fn resolve_offline(
        &self,
        name: &str,
        revision: &str,
        controller_repository: Option<&str>,
    ) -> Result<(String, PathBuf)> {
        let candidates = match controller_repository {
            Some(repository) => {
                validate_repository_id(repository)?;
                vec![repository.to_owned()]
            }
            None => {
                validate_repository_id(name)?;
                offline_candidates(hugging_face_hub_cache().as_deref(), name)
            }
        };
        for candidate in candidates {
            if let Some((repository, directory)) =
                self.cached_revision_directory(candidate.as_str(), revision)
            {
                tracing::debug!(
                    tokenizer = %name,
                    repository = %repository,
                    revision,
                    "loaded tokenizer offline from the AIPerf tokenizer cache"
                );
                return Ok((repository, directory));
            }
            if let Ok(directory) = offline_snapshot_directory(candidate.as_str(), revision) {
                tracing::debug!(
                    tokenizer = %name,
                    repository = %candidate,
                    revision,
                    "loaded tokenizer offline from the Hugging Face cache"
                );
                return Ok((candidate, directory));
            }
        }
        bail!(
            "Tokenizer {name:?} (revision {revision:?}) is not present in the AIPerf or \
             Hugging Face tokenizer cache. Run online once to populate the cache, or unset \
             HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE."
        )
    }

    /// Find a loadable warm Hub snapshot without a remote metadata round trip.
    /// The controller-shipped repository is exclusive; otherwise admit only the
    /// authored exact name. Offline alias candidates never change warm identity
    /// or make a bare name valid merely because an alias is cached.
    ///
    /// Only an immutable revision is served this way. A branch or tag name can
    /// move, and the local `refs/<revision>` file then still names the commit
    /// the Hub has already advanced past; serving it would tokenize with a
    /// stale artifact set and no warning. The oracle keeps `local_files_only`
    /// off and re-resolves the ref on every run, so a named revision takes the
    /// metadata round trip here too.
    ///
    /// A snapshot must also hold the artifact set acquisition would have
    /// produced. A partial or non-native snapshot remains a miss so acquisition
    /// owns the diagnostic.
    fn warm_hub_snapshot(
        &self,
        name: &str,
        revision: &str,
        controller_repository: Option<&str>,
    ) -> Option<(String, PathBuf)> {
        if !is_immutable_revision(revision) {
            tracing::debug!(
                tokenizer = %name,
                revision,
                "a named tokenizer revision is re-resolved against the Hub instead of \
                 served from the warm cache"
            );
            return None;
        }
        let cache = hugging_face_hub_cache()?;
        let candidates = match controller_repository {
            Some(repository) => vec![repository.to_owned()],
            None => vec![name.to_owned()],
        };
        for candidate in candidates {
            let Ok(directory) = offline_snapshot_in_cache(&cache, &candidate, revision) else {
                continue;
            };
            if let Err(reason) = warm_snapshot_is_complete(&candidate, &directory) {
                tracing::debug!(
                    tokenizer = %name,
                    repository = %candidate,
                    revision,
                    %reason,
                    "warm tokenizer snapshot is incomplete; acquiring the revision instead"
                );
                continue;
            }
            return Some((candidate, directory));
        }
        None
    }

    /// Resolve an authored remote tokenizer name to the repository to fetch,
    /// following the Python `resolve_alias` policy.
    ///
    /// Only reached online (offline runs use [`Self::resolve_offline`]). A name already in the Hugging
    /// Face cache, or one whose revision-less `/api/models/<name>` lookup
    /// succeeds, is kept (Hub redirects such as `gpt2` stay the Hub's business).
    /// Only when that lookup returns an HTTP error status is the Hub searched
    /// (Python searches on `RepositoryNotFoundError`/`HfHubHTTPError` and keeps
    /// the name on any other failure, so a timeout never triggers a search).
    /// An exact or `/<name>` suffix match is adopted, several unrelated matches
    /// fail with suggestions, and a failed or empty search keeps the name so
    /// the fetch reports the error. Neither request is cached: Python calls
    /// `model_info` and `list_models` fresh every time.
    pub async fn resolve_alias(&self, name: &str) -> Result<String> {
        // The oracle returns a local path unchanged before any Hub lookup, so a
        // missing local path is never searched as an alias.
        if aiperf_core::tokenizers::is_local_tokenizer_path(name) {
            return Ok(name.to_owned());
        }
        validate_repository_id(name)?;
        let hub_cache = hugging_face_hub_cache();
        if hub_cache.is_some_and(|cache| is_hf_cached(&cache, name)) {
            return Ok(name.to_owned());
        }
        let token = hugging_face_token();
        let model_url = hugging_face_model_url(&self.hugging_face_endpoint, name, None)?;
        match self
            .fetcher
            .fetch_uncached(&model_url, token.as_deref(), None)
            .await
        {
            Ok(_) => return Ok(name.to_owned()),
            Err(DatasetError::HttpStatus { status, .. }) => {
                tracing::debug!(tokenizer = %name, status, "tokenizer not found directly; searching the Hub");
            }
            Err(error) => {
                tracing::debug!(tokenizer = %name, error = %error, "tokenizer lookup failed; keeping the name");
                return Ok(name.to_owned());
            }
        }
        let mut search_url = Url::parse(&self.hugging_face_endpoint)?;
        search_url
            .path_segments_mut()
            .map_err(|_| anyhow!("Hugging Face endpoint cannot accept path segments"))?
            .pop_if_empty()
            .extend(["api", "models"]);
        search_url
            .query_pairs_mut()
            .append_pair("search", name)
            .append_pair("limit", &ALIAS_SEARCH_LIMIT.to_string());
        let candidates = match self
            .fetcher
            .fetch_uncached(search_url.as_str(), token.as_deref(), None)
            .await
            .map_err(anyhow::Error::from)
            .and_then(|bytes| parse_search_response(&bytes))
        {
            Ok(candidates) => candidates,
            Err(error) => {
                tracing::debug!(tokenizer = %name, error = %error, "tokenizer alias search failed; keeping the name");
                return Ok(name.to_owned());
            }
        };
        match select_alias(name, &candidates) {
            AliasOutcome::Keep => Ok(name.to_owned()),
            AliasOutcome::Resolved(resolved) => {
                if resolved != name {
                    tracing::info!(tokenizer = %name, resolved = %resolved, "resolved tokenizer alias");
                }
                Ok(resolved)
            }
            AliasOutcome::Ambiguous(suggestions) => {
                Err(ambiguous_tokenizer_error(name, &suggestions))
            }
        }
    }

    /// The repository to fetch: the controller-resolved id verbatim when one
    /// was shipped (so every host tokenizes with the same repository), else
    /// this process's own alias resolution.
    pub async fn repository_for(
        &self,
        name: &str,
        controller_repository: Option<&str>,
    ) -> Result<String> {
        match controller_repository {
            Some(repository) => {
                validate_repository_id(repository)?;
                Ok(repository.to_owned())
            }
            None => self.resolve_alias(name).await,
        }
    }

    /// Fetch one repository file at `commit`, returning `None` only when the
    /// origin answers `404`.
    pub async fn fetch_optional_file(
        &self,
        name: &str,
        commit: &str,
        filename: &str,
        token: Option<&str>,
    ) -> Result<Option<bytes::Bytes>> {
        match self.fetch_file(name, commit, filename, token).await {
            Ok(bytes) => Ok(Some(bytes)),
            Err(error)
                if matches!(
                    error.downcast_ref::<DatasetError>(),
                    Some(DatasetError::HttpStatus { status: 404, .. })
                ) =>
            {
                Ok(None)
            }
            Err(error) => Err(error.context(format!(
                "downloading tokenizer file {filename:?} from {name:?}@{commit}"
            ))),
        }
    }

    /// Resolve `name` at `revision` to a loadable source, using
    /// `controller_repository` verbatim when the controller shipped one.
    pub fn resolve_source_with(
        &self,
        name: &str,
        revision: &str,
        trust_remote_code: bool,
        controller_repository: Option<&str>,
    ) -> Result<ResolvedTokenizerSource> {
        if let Some(local) = resolve_builtin_or_local(name) {
            warn_on_local_declared_custom_code(&local, trust_remote_code);
            return Ok(ResolvedTokenizerSource::by_path(local));
        }
        // See [`Self::resolve_source`]: a local path that is not a directory is
        // rejected before any repository-id or Hub handling.
        if aiperf_core::tokenizers::is_local_tokenizer_path(name) {
            bail!(
                "{}",
                local_tokenizer_path_error(name, hugging_face_offline())
            );
        }
        let controller_repository = controller_repository
            .map(str::to_owned)
            .or_else(|| controller_fallback_repository(name));
        if hugging_face_offline() {
            let (repository, resolved) =
                self.resolve_offline(name, revision, controller_repository.as_deref())?;
            return finish_resolution(repository, &resolved, trust_remote_code, true)
                .map(|resolved| apply_controller_name_or_path(name, resolved));
        }
        if let Some((repository, resolved)) =
            self.warm_hub_snapshot(name, revision, controller_repository.as_deref())
        {
            tracing::debug!(
                tokenizer = %name,
                repository = %repository,
                revision,
                "loaded tokenizer from the warm Hugging Face cache"
            );
            return finish_resolution(repository, &resolved, trust_remote_code, false)
                .map(|resolved| apply_controller_name_or_path(name, resolved));
        }
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .context("creating tokenizer preparation runtime")?;
        let local = tokio::task::LocalSet::new();
        let (repository, resolved) = local
            .block_on(&runtime, async {
                let repository = self
                    .repository_for(name, controller_repository.as_deref())
                    .await?;
                let (resolved, commit) = self.resolve_remote(&repository, revision).await?;
                Ok::<_, anyhow::Error>((repository, resolved, commit))
            })
            .map(|(repository, resolved, commit)| {
                // Record under both the resolved id and the authored name so an
                // offline run with either finds this directory.
                self.record_revision(&repository, revision, &repository, &commit);
                if name != repository {
                    self.record_revision(name, revision, &repository, &commit);
                }
                (repository, resolved)
            })?;
        finish_resolution(repository, &resolved, trust_remote_code, false)
            .map(|resolved| apply_controller_name_or_path(name, resolved))
    }

    /// Fetch one repository file at `commit`.
    pub async fn fetch_file(
        &self,
        name: &str,
        commit: &str,
        filename: &str,
        token: Option<&str>,
    ) -> Result<bytes::Bytes> {
        let url = hugging_face_file_url(&self.hugging_face_endpoint, name, commit, filename)?;
        Ok(self
            .fetcher
            .fetch(
                &url,
                &format!("hf-tokenizer-file:{name}:{commit}:{filename}"),
                token,
            )
            .await?)
    }
}

/// Maximum accepted model-config size for pinned acquisition and reuse.
const MAX_PINNED_MODEL_CONFIG_BYTES: u64 = 16 * 1024 * 1024;

/// Read a pinned cache's optional model config with the same bound as the
/// local loader. A present unreadable or oversized config is not absence.
///
/// The shared open follows Hub symlinks, uses a nonblocking open where
/// supported, and revalidates the descriptor before this bounded read.
pub fn read_pinned_model_config(directory: &Path) -> Result<Option<Vec<u8>>> {
    let path = directory.join("config.json");
    let file = match open_regular_file(&path) {
        Ok(Some(file)) => file,
        Ok(None) if model_config_entry_is_absent(&path) => return Ok(None),
        // A dangling symlink is a damaged entry, not an absent config.
        Ok(None)
            if std::fs::symlink_metadata(&path)
                .is_ok_and(|metadata| metadata.file_type().is_symlink()) =>
        {
            return Err(anyhow!(
                "pinned tokenizer model config {} is present but unreadable",
                path.display()
            ));
        }
        Ok(None) => {
            return Err(anyhow!(
                "pinned tokenizer model config {} is present but is not a regular file",
                path.display()
            ));
        }
        Err(error) => {
            return Err(error).with_context(|| {
                format!("reading pinned tokenizer model config {}", path.display())
            });
        }
    };
    let mut limited = std::io::Read::take(file, MAX_PINNED_MODEL_CONFIG_BYTES + 1);
    let mut bytes = Vec::new();
    std::io::Read::read_to_end(&mut limited, &mut bytes)
        .with_context(|| format!("reading pinned tokenizer model config {}", path.display()))?;
    ensure!(
        bytes.len() as u64 <= MAX_PINNED_MODEL_CONFIG_BYTES,
        "pinned tokenizer model config {} exceeds the read bound",
        path.display()
    );
    Ok(Some(bytes))
}

/// Whether `path` has no directory entry at all. `Path::exists` also reports
/// `false` for a dangling symlink, which would pass a damaged config off as an
/// absent one.
fn model_config_entry_is_absent(path: &Path) -> bool {
    matches!(
        std::fs::symlink_metadata(path),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound
    )
}

/// Metadata written only after every pinned artifact has landed. Recording the
/// config digest makes later deletion or corruption visible to online and
/// offline cache reuse; a genuinely absent config is explicit.
fn pinned_completion_metadata(directory: &Path, commit: &str) -> Result<String> {
    match read_pinned_model_config(directory)? {
        Some(bytes) => Ok(format!(
            "{commit} required {}",
            blake3::hash(&bytes).to_hex()
        )),
        None => Ok(format!("{commit} absent")),
    }
}

/// Whether a pinned cache directory and its completion metadata still describe
/// the same required-or-absent model config. Commit-only markers fail
/// closed into reacquisition.
pub fn pinned_cache_is_complete(directory: &Path, commit: &str) -> bool {
    let marker = directory.join(TOKENIZER_COMPLETE_MARKER);
    if marker
        .metadata()
        .map_or(true, |metadata| metadata.len() > 512)
    {
        return false;
    }
    let Some(contents) = read_revision_record(&marker) else {
        return false;
    };
    let mut fields = contents.split_whitespace();
    if fields.next() != Some(commit) {
        return false;
    }
    match fields.next() {
        Some("absent") => {
            fields.next().is_none() && model_config_entry_is_absent(&directory.join("config.json"))
        }
        Some("required") => {
            let Some(expected) = fields.next() else {
                return false;
            };
            if fields.next().is_some() {
                return false;
            }
            match read_pinned_model_config(directory) {
                Ok(Some(bytes)) => blake3::hash(&bytes).to_hex().as_str() == expected,
                _ => false,
            }
        }
        _ => false,
    }
}

/// Version of the local tokenizer artifact set; part of the pinned-revision
/// cache identity.
const TOKENIZER_ARTIFACT_SET_VERSION: &str = "revision-siblings-v2-required-model-config";

/// Written last into a pinned-revision cache directory once every artifact is
/// persisted. Its commit and model-config state/digest are validated on reuse.
pub const TOKENIZER_COMPLETE_MARKER: &str = ".aiperf-tokenizer-complete";

/// Check a resolved directory is natively loadable, warn about declared
/// custom code, and pair it with its repository. `is_offline` is whether the
/// directory came from the offline (cache-only) branch, which decides the
/// oracle's `name_or_path` (see [`oracle_name_or_path`]).
pub fn finish_resolution(
    repository: String,
    directory: &Path,
    trust_remote_code: bool,
    is_offline: bool,
) -> Result<ResolvedTokenizerSource> {
    ensure_native_tokenizer_loadable(&repository, directory)?;
    warn_on_declared_custom_code(&repository, directory, trust_remote_code);
    Ok(ResolvedTokenizerSource {
        source: tokenizer_directory_to_string(directory)?,
        name_or_path: oracle_name_or_path(Some(repository.clone()), is_offline),
        repository: Some(repository),
    })
}

/// The oracle's `AutoTokenizer.from_pretrained` argument for a Hub tokenizer
/// resolved to `repository`, when it is not the local source path.
///
/// Online (including a cache-warm load) the oracle passes the alias-resolved
/// repository id; offline (`HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE`) it
/// passes the local snapshot directory (the oracle tokenizer module's
/// `_from_pretrained_local`), which is the source itself, so the result is
/// `None`.
pub fn oracle_name_or_path(repository: Option<String>, is_offline: bool) -> Option<String> {
    repository.filter(|_| !is_offline)
}

/// A resolved tokenizer source and the Hub repository it came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedTokenizerSource {
    /// Hub repository id the source was fetched from, after alias resolution;
    /// `None` for built-in encodings, local paths, and controller-shipped
    /// directories.
    pub repository: Option<String>,
    /// Built-in encoding name or local directory for the tokenizer loader.
    pub source: String,
    /// The oracle's `AutoTokenizer.from_pretrained` argument for `source`
    /// when it is not `source` itself: the alias-resolved Hub repository id
    /// of an online resolution, including a controller-supplied directory
    /// whose controller resolved it online (whatever this process's own
    /// offline environment). `None` for built-in encodings, local paths and
    /// offline snapshots, which the oracle loads under their own path.
    pub name_or_path: Option<String>,
}

impl ResolvedTokenizerSource {
    /// A source with no Hub repository that loads under its own path: a
    /// built-in encoding or a local directory.
    pub fn by_path(source: String) -> Self {
        Self {
            repository: None,
            source,
            name_or_path: None,
        }
    }
}

/// The identity of the binding `authored_name` resolved to.
fn binding_identity(
    authored_name: &str,
    binding: &ResolvedTokenizerSource,
) -> Result<TokenizerBindingIdentity> {
    Ok(TokenizerBindingIdentity {
        name_or_path: binding.name_or_path.clone(),
        repository: stable_binding_repository(authored_name, binding),
        class: binding_class(binding)?,
    })
}

/// Stable repository identity for archive compatibility. Unlike
/// `name_or_path`, this does not disappear when a worker resolves offline.
fn stable_binding_repository(
    authored_name: &str,
    binding: &ResolvedTokenizerSource,
) -> Option<String> {
    binding
        .repository
        .clone()
        .or_else(|| binding.name_or_path.clone())
        .or_else(|| controller_fallback_repository(authored_name))
}

/// The class pipeline the binding's spec-driven load applies, probed with
/// the loader's own precedence (`aiperf_engine`'s local tokenizer loader): a
/// built-in encoding name loads as tiktoken before any filesystem access, so a
/// same-named working-directory entry is never read; a directory with a
/// `tokenizer.json` loads through the Hugging Face class selection; a native
/// tiktoken directory has no class selection. Every other source has none
/// either, and its load reports its own error.
fn binding_class(binding: &ResolvedTokenizerSource) -> Result<Option<ClassPipeline>> {
    if binding.source.parse::<TiktokenEncoding>().is_ok() {
        return Ok(None);
    }
    let path = Path::new(&binding.source);
    if !path.is_dir()
        || (!path.join("tokenizer.json").is_file() && find_tiktoken_model_file(path)?.is_some())
    {
        return Ok(None);
    }
    HuggingFaceTokenizer::class_selection_identity(path, binding.name_or_path.as_deref())
        .map(Some)
        .with_context(|| format!("selecting the tokenizer class for {}", binding.source))
}

/// Resolve the Hugging Face bearer token with `huggingface_hub.get_token`'s
/// precedence: `HF_TOKEN`, then `HUGGING_FACE_HUB_TOKEN`, then the token file
/// written by `hf auth login` (`HF_TOKEN_PATH`, else `$HF_HOME/token`, else
/// `$XDG_CACHE_HOME/huggingface/token`, else `~/.cache/huggingface/token`).
/// Without the file fallback a user authenticated only via `hf auth login` gets
/// 401s on gated repositories for pinned revisions while the oracle loads them.
///
/// The precedence is owned by `aiperf_core::hf_credentials` so every acquisition path
/// resolves it identically.
pub fn hugging_face_token() -> Option<String> {
    aiperf_core::hf_credentials::resolve_hf_token()
}

pub fn tokenizer_metadata_cache_key(name: &str, revision: &str) -> String {
    format!("hf-tokenizer-metadata:{name}:{revision}")
}

/// The revision's sibling file names from Hub metadata, or `None` when the
/// endpoint omits the listing.
pub fn revision_siblings(metadata: &Value) -> Result<Option<Vec<String>>> {
    let Some(siblings) = metadata.get("siblings") else {
        return Ok(None);
    };
    let siblings = siblings
        .as_array()
        .ok_or_else(|| anyhow!("Hugging Face tokenizer metadata `siblings` is not an array"))?;
    Ok(Some(
        siblings
            .iter()
            .filter_map(|sibling| sibling.get("rfilename").and_then(Value::as_str))
            .map(str::to_owned)
            .collect(),
    ))
}

/// `{endpoint}/{repository}/resolve/{commit}/{filename}` with every path
/// segment percent-encoded.
pub fn hugging_face_file_url(
    endpoint: &str,
    repository: &str,
    commit: &str,
    filename: &str,
) -> Result<String> {
    let mut url = Url::parse(endpoint)?;
    url.path_segments_mut()
        .map_err(|_| anyhow!("Hugging Face file URL cannot accept path segments"))?
        .pop_if_empty()
        .extend(repository.split('/'))
        .extend(["resolve", commit])
        .extend(filename.split('/'));
    Ok(url.into())
}

impl OnlineTokenizerSourceResolver for NativeOnlineTokenizerSourceResolver {
    fn resolve_with_identity(
        &self,
        name: &str,
        revision: &str,
        trust_remote_code: bool,
    ) -> Result<ResolvedTokenizerSource> {
        let started = std::time::Instant::now();
        let resolved = self.resolve_source_with(name, revision, trust_remote_code, None)?;
        log_tokenizer_validation(name, resolved.repository.as_deref(), started.elapsed());
        Ok(resolved)
    }
}

/// The oracle's tokenizer validation summary
/// (`log_tokenizer_validation_results`, then the offline notice), for one
/// remote tokenizer resolved to `repository`.
///
/// Built-in encodings, local paths, and controller-shipped directories carry
/// no repository and log nothing, as the oracle skips validation for them.
/// The oracle's online cache-warming summary has no native counterpart: the
/// native resolver fetches the files during this same resolution.
pub fn log_tokenizer_validation(
    name: &str,
    repository: Option<&str>,
    elapsed: std::time::Duration,
) {
    let Some(repository) = repository else {
        return;
    };
    let original = (repository != name).then_some(name);
    aiperf_core::oracle_log!(TokenizerDetected {
        resolved: repository,
        original,
    });
    aiperf_core::oracle_log!(TokenizersValidated {
        total: 1,
        resolved: usize::from(original.is_some()),
        elapsed_s: Some(elapsed.as_secs_f64()),
    });
    if hugging_face_offline() {
        aiperf_core::oracle_log!(HfOfflineCacheWarmingSkipped);
    }
}

/// The tokenizer directory a same-host controller resolved for `name` and
/// passed through [`aiperf_core::model::distributed::RESOLVED_TOKENIZERS_ENV`],
/// or the directory a cross-host controller shipped to this worker group over
/// the authenticated artifact plane.
///
/// Returns `None` when the controller supplied no directory for `name`. A
/// controller-supplied path that no longer exists (for example, the cache was
/// cleaned between controller launch and worker-group startup) is an error,
/// not a silent fallback: the controller already downloaded these files and
/// the worker group must use them.
pub fn resolve_from_controller(name: &str) -> Option<Result<String>> {
    let path = resolve_from_controller_env(name).or_else(|| controller_shipped_directory(name))?;
    if path.is_dir() {
        Some(tokenizer_directory_to_string(&path))
    } else {
        Some(Err(anyhow::anyhow!(
            "controller-resolved tokenizer path for {name:?} ({}) does not exist or is not a directory",
            path.display()
        )))
    }
}

/// The same-host controller directory from `AIPERF_RESOLVED_TOKENIZERS`.
pub fn resolve_from_controller_env(name: &str) -> Option<PathBuf> {
    controller_env_entry(
        aiperf_core::model::distributed::RESOLVED_TOKENIZERS_ENV,
        name,
    )?
    .as_str()
    .map(PathBuf::from)
}

/// `name`'s entry in the JSON object a same-host controller passed in the
/// environment variable `variable`. An absent, non-Unicode or malformed
/// variable, or a missing entry, is `None`; an explicit JSON `null` entry is
/// `Some(Value::Null)`.
fn controller_env_entry(variable: &'static str, name: &str) -> Option<serde_json::Value> {
    let json = aiperf_core::env::read_raw(variable).ok().flatten()?;
    let mut map: serde_json::Value = serde_json::from_str(&json).ok()?;
    map.get_mut(name).map(serde_json::Value::take)
}

/// The oracle `name_or_path` the controller decided for `name`, whichever
/// plane carried it: the authenticated tokenizer-ready signal cross-host, or
/// `AIPERF_RESOLVED_TOKENIZER_NAME_OR_PATH` same-host.
///
/// `Some(Some(repository))` means the controller resolved the Hub online and
/// its directory loads under that repository id; `Some(None)` means it resolved
/// offline and the directory loads under its own path. Either way the worker
/// group follows the controller, never its own offline environment, so every
/// process selects the class the controller's resolution implies. `None`
/// means no decision reached this process (a controller that predates the
/// field, or an absent or malformed entry).
pub fn controller_name_or_path(name: &str) -> Option<Option<String>> {
    crate::tokenizer_resolution::controller_tokenizer_handoff()
        .and_then(|handoff| handoff.controller_tokenizer_name_or_path(name))
        .or_else(|| controller_env_name_or_path(name))
}

/// The repository a no-directory fallback resolves, preferring the
/// tokenizer-ready repository and otherwise an online controller's decision.
fn controller_fallback_repository(name: &str) -> Option<String> {
    controller_resolved_repository(name).or_else(|| controller_name_or_path(name).flatten())
}

/// Apply the controller's identity decision after a no-directory fallback has
/// resolved through the worker's own online or offline path. `None` preserves
/// the worker-derived identity; `Some(None)` deliberately overrides an
/// online worker's downloaded repository identity with a by-path load.
fn apply_controller_name_or_path(
    name: &str,
    mut resolved: ResolvedTokenizerSource,
) -> ResolvedTokenizerSource {
    if let Some(decision) = controller_name_or_path(name) {
        resolved.name_or_path = decision;
    }
    resolved
}

/// `name`'s decision in the same-host
/// [`aiperf_core::model::distributed::RESOLVED_TOKENIZER_NAME_OR_PATH_ENV`] map:
/// a string entry is a repository, an explicit `null` is a by-path load, and
/// an absent variable, malformed JSON, missing entry or non-string value is no
/// decision.
fn controller_env_name_or_path(name: &str) -> Option<Option<String>> {
    match controller_env_entry(
        aiperf_core::model::distributed::RESOLVED_TOKENIZER_NAME_OR_PATH_ENV,
        name,
    )? {
        serde_json::Value::Null => Some(None),
        serde_json::Value::String(repository) => Some(Some(repository)),
        _ => None,
    }
}

/// The `name_or_path` a controller-supplied directory for `name` loads under.
///
/// The controller's own decision wins. Without a decision (a tokenizer-ready
/// frame that carries none), a cross-host repository keeps the repository
/// rule: that repository while this process is online, the directory path
/// offline. No
/// repository at all loads the directory under its own path, the class an
/// offline load would select, never a guessed repository.
fn controller_directory_name_or_path(name: &str) -> Option<String> {
    controller_name_or_path(name).unwrap_or_else(|| {
        oracle_name_or_path(controller_resolved_repository(name), hugging_face_offline())
    })
}

/// The directory a cross-host controller shipped `name`'s resolved tokenizer
/// files into, delivered over the authenticated artifact plane and read
/// through the installed
/// [`ControllerTokenizerHandoff`](crate::tokenizer_resolution::ControllerTokenizerHandoff).
pub fn controller_shipped_directory(name: &str) -> Option<PathBuf> {
    crate::tokenizer_resolution::controller_tokenizer_handoff()
        .and_then(|handoff| handoff.controller_shipped_tokenizer_directory(name))
}

/// The Hub repository a cross-host controller resolved for `name`, delivered
/// by the authenticated tokenizer-ready signal. Worker groups fetch this id
/// verbatim instead of re-running alias resolution, so every host tokenizes
/// with the repository the controller chose.
pub fn controller_resolved_repository(name: &str) -> Option<String> {
    crate::tokenizer_resolution::controller_tokenizer_handoff()
        .and_then(|handoff| handoff.controller_resolved_tokenizer_repository(name))
        .or_else(|| controller_env_repository(name))
}

/// `name`'s canonical repository in the same-host resolved-repository map.
fn controller_env_repository(name: &str) -> Option<String> {
    match controller_env_entry(
        aiperf_core::model::distributed::RESOLVED_TOKENIZER_REPOSITORY_ENV,
        name,
    )? {
        serde_json::Value::String(repository) => Some(repository),
        _ => None,
    }
}

/// Built-in encodings and local filesystem tokenizers resolve without any Hub
/// IO.
///
/// Returns `Some(source)` when `name` is a tiktoken encoding or an existing
/// local path, and `None` when a remote Hugging Face download is required.
/// Shared by every resolver so the no-network short-circuit stays identical
/// regardless of download backend. A local directory can still declare custom
/// tokenizer code in its `tokenizer_config.json`, which the native loader never
/// executes, so callers pass the result to
/// [`warn_on_local_declared_custom_code`] to disclose the substitution.
pub fn resolve_builtin_or_local(name: &str) -> Option<String> {
    // Only a built-in encoding or an existing directory is a local tokenizer
    // source. A local path that is not a directory is rejected by
    // [`local_tokenizer_path_error`] instead of being loaded as a file, which
    // the oracle does not accept.
    (Path::new(name).is_dir() || name.parse::<TiktokenEncoding>().is_ok()).then(|| name.to_owned())
}

/// The pinned oracle's failure for a local tokenizer path that is not a
/// directory.
///
/// Offline, `_resolve_local_snapshot` raises
/// `OSError("Local tokenizer path '<name>' is not a directory.")`
/// in the oracle's tokenizer module, and `from_pretrained` wraps it as
/// `Failed to load tokenizer '<name>': OSError: ...`; that text is
/// pinned because it comes from the oracle's own source.
///
/// Online, the name reaches transformers, which treats any non-directory as a
/// repository id and lets `huggingface_hub.validate_repo_id` reject it with
/// `HFValidationError` (a `ValueError`). Transformers' hub exception handling
/// re-raises any `ValueError` as `OSError` (`transformers/utils/hub.py:495-496`
/// at the pinned version), so the class reaching the wrapper is `OSError`, not
/// `HFValidationError`. The detail text is pinned to `huggingface_hub` 1.16.1,
/// the version locked by the oracle's `uv.lock`
/// (`utils/_validators.py`); the oracle @ ea6756d171 emits exactly this text.
pub fn local_tokenizer_path_error(name: &str, offline: bool) -> String {
    if offline {
        return format!(
            "Failed to load tokenizer '{name}': OSError: Local tokenizer path '{name}' is not a \
             directory."
        );
    }
    let detail = if name.matches('/').count() > 1 {
        format!(
            "Repo id must be in the form 'repo_name' or 'namespace/repo_name': '{name}'. Use \
             `repo_type` argument if needed."
        )
    } else {
        format!(
            "Repo id must use alphanumeric chars, '-', '_' or '.'. The name cannot start or end \
             with '-' or '.' and the maximum length is 96: '{name}'."
        )
    };
    format!("Failed to load tokenizer '{name}': OSError: {detail}")
}

/// A revision record's trimmed contents, read through a bounded `take`.
///
/// The shared open uses nonblocking mode where supported and revalidates the
/// descriptor, so a cache-path replacement cannot suspend the reader.
pub fn read_revision_record(path: &Path) -> Option<String> {
    use std::io::Read;
    let file = open_regular_file(path).ok().flatten()?;
    let mut record = String::new();
    file.take(512).read_to_string(&mut record).ok()?;
    Some(record.trim().to_owned())
}

/// Render a resolved tokenizer cache directory as a UTF-8 source string.
pub fn tokenizer_directory_to_string(directory: &Path) -> Result<String> {
    directory
        .to_str()
        .map(str::to_owned)
        .ok_or_else(|| anyhow!("resolved tokenizer cache path is not valid UTF-8"))
}

/// Hugging Face tokenizer resolver backed by the `hf-hub` crate.
///
/// Delegates `main`-revision download and caching to `hf-hub` (via
/// [`download_hugging_face_tokenizer`]), which follows the xet CDN `302`
/// redirect and reuses the Hugging Face hub cache across runs. `hf-hub` always
/// asks the Hub for repository info, so offline runs (`HF_HUB_OFFLINE` or
/// `TRANSFORMERS_OFFLINE`) bypass it and load the cached snapshot for the
/// revision directly, as Python's offline path does. Built-in encodings and
/// local paths short-circuit without Hub IO; a pinned non-`main` revision falls
/// back to the exact-commit HTTP resolver.
#[derive(Default)]
pub struct HfHubOnlineTokenizerSourceResolver {
    pinned_revision_fallback: NativeOnlineTokenizerSourceResolver,
}

impl fmt::Debug for HfHubOnlineTokenizerSourceResolver {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HfHubOnlineTokenizerSourceResolver")
            .finish_non_exhaustive()
    }
}

impl HfHubOnlineTokenizerSourceResolver {
    /// Resolve authored tokenizer identity to a loadable source and the Hub
    /// repository it came from.
    ///
    /// The distributed controller calls this to learn the resolved repository
    /// it ships to cross-host worker groups.
    pub fn resolve_source(
        &self,
        name: &str,
        revision: &str,
        trust_remote_code: bool,
    ) -> Result<ResolvedTokenizerSource> {
        if let Some(local) = resolve_builtin_or_local(name) {
            warn_on_local_declared_custom_code(&local, trust_remote_code);
            return Ok(ResolvedTokenizerSource::by_path(local));
        }
        if let Some(resolved) = resolve_from_controller(name) {
            // The controller already resolved this directory from the Hub; it
            // loads under the controller's name_or_path decision.
            return resolved.map(|source| ResolvedTokenizerSource {
                repository: None,
                source,
                name_or_path: controller_directory_name_or_path(name),
            });
        }
        // An explicit local path that is not an existing directory is a local
        // tokenizer path in the oracle's sense, so it must never be searched on
        // the Hub or treated as a repository id.
        if aiperf_core::tokenizers::is_local_tokenizer_path(name) {
            bail!(
                "{}",
                local_tokenizer_path_error(name, hugging_face_offline())
            );
        }
        let controller_repository = controller_fallback_repository(name);
        if hugging_face_offline() {
            let (repository, directory) = self.pinned_revision_fallback.resolve_offline(
                name,
                revision,
                controller_repository.as_deref(),
            )?;
            return finish_resolution(repository, &directory, trust_remote_code, true)
                .map(|resolved| apply_controller_name_or_path(name, resolved));
        }
        // hf-hub resolves branch tips, so pinned revisions require the
        // exact-commit HTTP resolver (which applies the same alias policy).
        if revision != default_revision() {
            return self.pinned_revision_fallback.resolve_source_with(
                name,
                revision,
                trust_remote_code,
                controller_repository.as_deref(),
            );
        }
        validate_repository_id(name)?;
        // A build without the downloader can only reach this branch's refusal,
        // so it must refuse before `repository_for`: that call's alias search
        // reaches the Hub, and performing network I/O whose result this build
        // can never use is exactly what the feature gate exists to prevent.
        #[cfg(not(feature = "hub-download"))]
        hub_download_unavailable(name)?;
        // Controller preparation runs within Tokio, but this synchronous seam must
        // drive hf-hub's async client. A scoped thread owns the nested runtime so
        // the controller executor is never blocked from inside itself.
        let (repository, directory) = std::thread::scope(|scope| {
            scope
                .spawn(|| -> Result<(String, PathBuf)> {
                    let runtime = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .context("creating tokenizer preparation runtime")?;
                    let local = tokio::task::LocalSet::new();
                    local.block_on(&runtime, async {
                        let repository = self
                            .pinned_revision_fallback
                            .repository_for(name, controller_repository.as_deref())
                            .await?;
                        let directory = download_repository_tokenizer(&repository).await?;
                        Ok((repository, directory))
                    })
                })
                .join()
                .map_err(|_| anyhow!("tokenizer preparation thread panicked"))?
        })
        .with_context(|| format!("resolving tokenizer repository {name:?}"))?;
        // `download_hugging_face_tokenizer` accepts a repository whose only
        // tokenizer artifact is `tokenizer_config.json` (a Kimi-class custom-code
        // repo), returning a directory with no native-loadable `tokenizer.json`.
        // Fail here with actionable guidance rather than a bare "No such file"
        // from `from_directory`, and never substitute a wrong tokenizer.
        finish_resolution(repository, &directory, trust_remote_code, false)
            .map(|resolved| apply_controller_name_or_path(name, resolved))
    }
}

/// Download a tokenizer repository through the Hub client.
///
/// The downloader is `aiperf-core`'s `hub-download` feature, which a library
/// does not enable on its own: a composition root selects
/// `aiperf-workloads/hub-download`. Without it this path fails closed with a
/// named refusal rather than silently resolving a different tokenizer.
#[cfg(feature = "hub-download")]
async fn download_repository_tokenizer(repository: &str) -> Result<PathBuf> {
    download_hugging_face_tokenizer(repository)
        .await
        .context("downloading Hugging Face tokenizer")
}

#[cfg(not(feature = "hub-download"))]
async fn download_repository_tokenizer(repository: &str) -> Result<PathBuf> {
    hub_download_unavailable(repository)
}

/// The named refusal a build without the `hub-download` feature returns for a
/// Hub tokenizer repository.
///
/// [`HfHubOnlineTokenizerSourceResolver::resolve_source`] calls this before its
/// alias search, so the refusal precedes the network I/O it would otherwise
/// perform; [`download_repository_tokenizer`] keeps the same refusal as its own
/// last line of defense.
#[cfg(not(feature = "hub-download"))]
fn hub_download_unavailable(repository: &str) -> Result<PathBuf> {
    Err(anyhow!(
        "resolving Hugging Face tokenizer repository {repository:?} requires the \
         `hub-download` feature, which this build does not enable; supply a local \
         tokenizer path or build with `aiperf-workloads/hub-download`"
    ))
}

impl OnlineTokenizerSourceResolver for HfHubOnlineTokenizerSourceResolver {
    fn resolve_with_identity(
        &self,
        name: &str,
        revision: &str,
        trust_remote_code: bool,
    ) -> Result<ResolvedTokenizerSource> {
        let started = std::time::Instant::now();
        let resolved = self.resolve_source(name, revision, trust_remote_code)?;
        log_tokenizer_validation(name, resolved.repository.as_deref(), started.elapsed());
        Ok(resolved)
    }
}

/// [`is_hugging_face_repository_id`] as an error naming the value. Local
/// paths and tiktoken encodings are resolved before this point.
pub fn validate_repository_id(value: &str) -> Result<()> {
    ensure!(
        is_hugging_face_repository_id(value),
        "remote tokenizer name {value:?} must be a Hugging Face repository ID"
    );
    Ok(())
}

pub fn hugging_face_model_url(
    endpoint: &str,
    repository: &str,
    suffix: Option<(&str, &str)>,
) -> Result<String> {
    let mut url = Url::parse(endpoint)?;
    {
        let mut base = url
            .path_segments_mut()
            .map_err(|_| anyhow!("Hugging Face endpoint cannot accept path segments"))?;
        base.pop_if_empty();
        base.extend(["api", "models"]);
    }
    {
        let mut path = url
            .path_segments_mut()
            .map_err(|_| anyhow!("Hugging Face model URL cannot accept path segments"))?;
        path.pop_if_empty();
        path.extend(repository.split('/'));
        if let Some((kind, value)) = suffix {
            path.extend([kind, value]);
        }
    }
    Ok(url.into())
}

pub fn persist_tokenizer_file(path: &Path, bytes: &[u8]) -> Result<()> {
    // The context names the tokenizer so a cache-write failure (a permission
    // error, a full disk) reaches the user as a tokenizer diagnostic rather
    // than a bare `os error`.
    persist_tokenizer_file_inner(path, bytes)
        .with_context(|| format!("persisting tokenizer cache file {}", path.display()))
}

pub fn persist_tokenizer_file_inner(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| anyhow!("tokenizer cache file {} has no parent", path.display()))?;
    std::fs::create_dir_all(parent)?;
    let leaf = path
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .ok_or_else(|| anyhow!("tokenizer cache file {} has no UTF-8 name", path.display()))?;
    // Concurrent runs warming one cache each stage under their own exclusively
    // created name; a taken name advances to the next ordinal rather than
    // being overwritten, and the rename publishes whole files only.
    let (temporary, mut file) = aiperf_core::fsio::staging_name::create_staged(leaf, |name| {
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(parent.join(name))
    })?;
    let temporary = parent.join(temporary);
    let result = (|| -> std::io::Result<()> {
        std::io::Write::write_all(&mut file, bytes)?;
        drop(file);
        std::fs::rename(&temporary, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    Ok(result?)
}

impl AuthoredTokenizerV2 {
    pub fn decode(raw: &RawValue) -> Result<Self> {
        let config: Self = serde_json::from_str(raw.get())
            .context("decoding protocol-v2 tokenizer acquisition policy")?;
        ensure!(
            !config.name.trim().is_empty() && config.name.trim() == config.name,
            "tokenizer.name must be non-empty and contain no surrounding whitespace"
        );
        ensure!(
            !config.revision.trim().is_empty(),
            "tokenizer.revision must not be empty"
        );
        for (model, name) in &config.per_model {
            ensure!(
                !model.trim().is_empty() && model.trim() == model,
                "tokenizer.per_model must not carry an empty or padded model name"
            );
            ensure!(
                !name.trim().is_empty() && name.trim() == name,
                "tokenizer.per_model[{model}] must be non-empty and contain no surrounding whitespace"
            );
        }
        if config.trust_remote_code {
            // The native tokenizer cannot
            // execute repository Python, so the flag cannot be honored. It is
            // accepted with an explicit warning, never silently: refusing would
            // break command lines that pass it unconditionally (Hugging Face /
            // SGLang harnesses) and Kimi/DeepSeek-class repositories whose
            // native tiktoken vocab the loader reproduces. A repository that
            // actually declares custom tokenizer code is warned about again,
            // by name, once it resolves; one with no native artifact fails
            // closed in `ensure_native_tokenizer_loadable`.
            tracing::warn!(
                tokenizer = %config.name,
                "tokenizer.trust_remote_code=true cannot be honored: AIPerf's native tokenizer \
                 never executes repository code and loads only native tokenizer artifacts \
                 (tokenizer.json or a tiktoken vocab); a tokenizer that needs custom code \
                 fails to load or, when it also ships native artifacts, may count tokens \
                 differently from the Python implementation"
            );
        }
        Ok(config)
    }

    pub fn lower(&self, resolver: &dyn OnlineTokenizerSourceResolver) -> Result<TokenizerSpec> {
        // A server-side tokenizer needs no local source resolution: the origin
        // owns the vocabulary and `name` is only the model selector forwarded to
        // it. Skip the (possibly network / gated-model) resolve in that case.
        if let Some(server_url) = self.server_url.clone() {
            return Ok(TokenizerSpec {
                name: self.name.clone(),
                apply_chat_template: self.apply_chat_template,
                server_url: Some(server_url),
                per_model: self.per_model.clone(),
                identity: TokenizerBindingIdentity::default(),
                per_model_identity: BTreeMap::new(),
            });
        }
        // Each per-model name resolves through the same alias policy as the
        // default, so a multi-model run reaches the same repository the oracle's
        // `_resolve_aliases` chose for that model. The default's own resolution
        // seeds the cache, so a single-model run (whose only per-model entry is
        // the default name) resolves once.
        //
        // The oracle's `name_or_path` is kept per binding, never per source: a
        // repository id and the explicit local path of its snapshot resolve to
        // the same directory but select different tokenizer classes, so the
        // cache is keyed by the authored name that produced the resolution.
        let default =
            resolver.resolve_with_identity(&self.name, &self.revision, self.trust_remote_code)?;
        let mut resolved: BTreeMap<&str, ResolvedTokenizerSource> = BTreeMap::new();
        resolved.insert(self.name.as_str(), default.clone());
        let identity = binding_identity(&self.name, &default)?;
        let mut per_model = BTreeMap::new();
        let mut per_model_identity = BTreeMap::new();
        for (model, name) in &self.per_model {
            let binding = match resolved.get(name.as_str()) {
                Some(binding) => binding.clone(),
                None => {
                    let binding = resolver.resolve_with_identity(
                        name,
                        &self.revision,
                        self.trust_remote_code,
                    )?;
                    resolved.insert(name.as_str(), binding.clone());
                    binding
                }
            };
            per_model_identity.insert(model.clone(), binding_identity(name, &binding)?);
            per_model.insert(model.clone(), binding.source);
        }
        Ok(TokenizerSpec {
            name: default.source,
            apply_chat_template: self.apply_chat_template,
            server_url: None,
            per_model,
            identity,
            per_model_identity,
        })
    }

    /// Use a built-in tokenizer for endpoints with no token metrics.
    ///
    /// This avoids resolving an unused model repository. Chat templates are
    /// disabled because applying one would require tokenization.
    pub fn lower_builtin(&self) -> TokenizerSpec {
        TokenizerSpec {
            name: "builtin".into(),
            apply_chat_template: false,
            server_url: None,
            per_model: BTreeMap::new(),
            identity: TokenizerBindingIdentity::default(),
            per_model_identity: BTreeMap::new(),
        }
    }
}

/// Whether the selected endpoint descriptor requires a real tokenizer.
///
/// AIPerf only tokenizes when the endpoint tokenizes its input or produces
/// output tokens; `base_metrics_processor` filters token metrics by the same
/// two flags, so a descriptor with both false has no token metrics and needs no
/// tokenizer. Descriptor-driven gating avoids enumerating endpoint IDs.
pub fn endpoint_needs_tokenizer(descriptor: &aiperf_core::endpoints::EndpointDescriptor) -> bool {
    descriptor.tokenizes_input || descriptor.produces_tokens
}

/// Whether the run's default dataset (the first authored one) is synthetic.
///
/// The oracle reads `BenchmarkConfig.get_default_dataset` in
/// `tokenizer_validator.py`; a run with no authored dataset is treated as
/// non-synthetic, matching its `getattr(dataset, "type", None)` probe.
pub fn default_dataset_is_synthetic(run: &BenchmarkRun) -> bool {
    use aiperf_core::config::model::dataset::Dataset;
    matches!(
        run.cfg
            .datasets
            .as_deref()
            .and_then(|datasets| datasets.first()),
        Some(Dataset::Synthetic(_))
    )
}

/// Decode and validate the authored tokenizer, then resolve its source only
/// when the selected endpoint descriptor requires tokenization. Validation is
/// unconditional so a malformed policy still fails; source resolution (and its
/// network / gated-model IO) is gated on [`endpoint_needs_tokenizer`].
///
/// `server_token_count` drops the per-model table before resolution: client
/// response accounting is discarded in that mode, and the oracle skips early
/// validation/warming on non-synthetic data, so secondary tokenizers are never
/// acquired. Its dataset manager still loads the default tokenizer for input
/// preparation. The skip is scoped to a NON-synthetic default dataset, matching
/// the oracle's `use_server_token_count and not is_synthetic`
/// (`tokenizer_validator.py:252`); a synthetic dataset still resolves because its
/// prompt budgets are token-exact.
pub fn lower_tokenizer_for_endpoint(
    raw: &RawValue,
    resolver: &dyn OnlineTokenizerSourceResolver,
    descriptor: &aiperf_core::endpoints::EndpointDescriptor,
    server_token_count: bool,
    is_synthetic: bool,
) -> Result<TokenizerSpec> {
    let mut authored = AuthoredTokenizerV2::decode(raw)?;
    if !endpoint_needs_tokenizer(descriptor) {
        return Ok(authored.lower_builtin());
    }
    // `needs_tokenizer` is true here: the no-token case returned above.
    if !builds_per_model_tokenizer_table(true, server_token_count, is_synthetic) {
        authored.per_model.clear();
    }
    authored.lower(resolver)
}

/// Whether the oracle builds a per-model tokenizer table for this run.
///
/// `validate_tokenizer_early` returns `None` — no `resolved_names` table, and
/// no per-model Hub resolution — when the endpoint needs no tokenizer or when
/// server token counts meet a NON-synthetic default dataset
/// (`tokenizer_validator.py:250-258`). That early validation runs for every
/// workload (`TokenizerResolver` in `config/resolution/resolvers.py`), so every
/// workload arm here shares this one predicate.
///
/// `needs_tokenizer` is whether any endpoint the run can dispatch to has token
/// metrics ([`endpoint_needs_tokenizer`]); `server_token_count` is the default
/// profile's flag, the one execution reads to skip per-model accounting.
pub fn builds_per_model_tokenizer_table(
    needs_tokenizer: bool,
    server_token_count: bool,
    is_synthetic: bool,
) -> bool {
    needs_tokenizer && !(server_token_count && !is_synthetic)
}

/// Lower the authored tokenizer for a graph, agent, trajectory-agentic,
/// `dag_jsonl` or static-accuracy workload with the oracle's per-model gate.
///
/// Only the per-model table is gated: where the oracle builds none
/// ([`builds_per_model_tokenizer_table`]) the secondary models' names are
/// dropped before resolution, so no secondary Hub repository is resolved. The
/// run default is resolved exactly as before — these arms prepare content
/// with it, and the oracle's dataset manager still loads the default tokenizer
/// for input preparation — so this never substitutes the built-in placeholder.
/// The `scheduled` arm keeps its own [`lower_tokenizer_for_endpoint`], which
/// additionally lowers a no-token endpoint to `builtin`.
///
/// The oracle has one endpoint; a native run may carry several profiles. The
/// capability half therefore keeps the table while ANY prepared profile needs
/// a tokenizer: on the routes whose execution builds per-model accounting
/// (agent, static accuracy, `dag_jsonl`, trajectory agentic) that accounting
/// covers every dispatch, and on graph routes, which account per profile, it
/// only decides whether secondary names are resolved. The server-count half
/// reads the default profile, exactly as execution decides whether to build
/// per-model accounting (`CanonicalEndpointPlan::use_server_token_count`). A
/// single-profile run is the oracle's condition exactly.
pub fn lower_workload_tokenizer(
    run: &BenchmarkRun,
    endpoints: &aiperf_core::endpoints::EndpointRegistry,
    endpoint_profiles: &[aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2],
    raw: &RawValue,
    resolver: &dyn OnlineTokenizerSourceResolver,
) -> Result<TokenizerSpec> {
    let mut authored = AuthoredTokenizerV2::decode(raw)?;
    if !authored.per_model.is_empty() {
        let mut needs_tokenizer = false;
        for profile in endpoint_profiles {
            let factory = endpoints
                .resolve_factory(&profile.endpoint_id)
                .with_context(|| {
                    format!(
                        "resolving endpoint profile {:?} for tokenizer lowering",
                        profile.profile_id
                    )
                })?;
            needs_tokenizer |= endpoint_needs_tokenizer(factory.descriptor());
        }
        let default_profile = endpoint_profiles
            .iter()
            .find(|profile| profile.profile_id == "default")
            .ok_or_else(|| {
                anyhow!(
                    "endpoint profile \"default\" is not defined; available: {}",
                    endpoint_profiles
                        .iter()
                        .map(|profile| profile.profile_id.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })?;
        if !builds_per_model_tokenizer_table(
            needs_tokenizer,
            default_profile.config.use_server_token_count,
            default_dataset_is_synthetic(run),
        ) {
            authored.per_model.clear();
        }
    }
    authored.lower(resolver)
}

/// Validate an authored tokenizer policy without resolving its source.
pub fn validate_authored_tokenizer(raw: &RawValue) -> Result<()> {
    AuthoredTokenizerV2::decode(raw).map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_test_support::env_guard::{EnvVarRestore, env_lock};
    use std::collections::BTreeSet;
    use std::sync::Mutex;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::sync::Notify;

    /// The commit the served repository metadata pins.
    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
    /// The commit a moved `main` revision resolves to on revalidation.
    const NEXT_COMMIT: &str = "fedcba9876543210fedcba9876543210fedcba98";
    /// Git blob object id of the literal `{"version":"1.0"}` artifact.
    const ARTIFACT_GIT_BLOB_SHA1: &str = "22ec89ab90889036bc14d5b1bb6109974ef95582";
    /// Git blob object id of the old moved-revision artifact.
    #[cfg(feature = "hub-download")]
    const OLD_MOVED_ARTIFACT_GIT_BLOB_SHA1: &str = "ced666768bf3dce8735ff28cfc0fdd17881c9526";
    /// Git blob object id of the new moved-revision artifact.
    #[cfg(feature = "hub-download")]
    const NEXT_MOVED_ARTIFACT_GIT_BLOB_SHA1: &str = "4d388b1221a5c2fc25b0717fcb5733dd1c838077";
    /// The RFC 7617 Basic credential for the `user`/`pass` `.netrc` entry.
    const BASIC_AUTHORIZATION: &str = "Basic dXNlcjpwYXNz";

    /// Run `test` in a fresh process with every variable this resolver reads
    /// cleared, so an inherited value cannot select a different credential or
    /// endpoint.
    fn isolated(test: &str) -> bool {
        let empty_hub_cache = tempfile::tempdir().expect("empty Hub cache");
        aiperf_test_support::isolation::ran_in_child(
            test,
            &[
                ("NETRC", None),
                ("AIPERF_HTTP_TRUST_ENV", None),
                ("AIPERF_CACHE_DIR", None),
                ("AIPERF_DATASET_ACCEPT_ENCODING", None),
                ("HF_ENDPOINT", None),
                ("HF_TOKEN", None),
                ("HUGGING_FACE_HUB_TOKEN", None),
                ("HF_HUB_OFFLINE", None),
                ("TRANSFORMERS_OFFLINE", None),
                ("HF_HOME", None),
                ("HUGGINGFACE_HUB_CACHE", None),
                ("HF_HUB_CACHE", empty_hub_cache.path().to_str()),
                (
                    aiperf_core::model::distributed::RESOLVED_TOKENIZERS_ENV,
                    None,
                ),
                (
                    aiperf_core::model::distributed::RESOLVED_TOKENIZER_NAME_OR_PATH_ENV,
                    None,
                ),
                (
                    aiperf_core::model::distributed::RESOLVED_TOKENIZER_REPOSITORY_ENV,
                    None,
                ),
            ],
        )
    }

    /// One request the local Hub-compatible origin received.
    #[derive(Debug)]
    struct OriginRequest {
        method: String,
        path: String,
        headers: Vec<(String, String)>,
    }

    impl OriginRequest {
        fn header(&self, name: &str) -> Option<&str> {
            self.headers
                .iter()
                .find(|(header, _)| header.eq_ignore_ascii_case(name))
                .map(|(_, value)| value.as_str())
        }
    }

    struct OriginReply {
        status: u16,
        body: Vec<u8>,
        headers: Vec<(String, String)>,
    }

    impl OriginReply {
        fn ok(body: impl Into<Vec<u8>>) -> Self {
            Self {
                status: 200,
                body: body.into(),
                headers: Vec::new(),
            }
        }

        fn with_header(mut self, name: &str, value: impl Into<String>) -> Self {
            self.headers.push((name.to_owned(), value.into()));
            self
        }

        fn not_found() -> Self {
            Self {
                status: 404,
                body: Vec::new(),
                headers: Vec::new(),
            }
        }
    }

    /// A loopback origin that records every request head it serves.
    struct Origin {
        address: std::net::SocketAddr,
        requests: std::sync::Arc<Mutex<Vec<OriginRequest>>>,
        shutdown: std::sync::Arc<Notify>,
        task: tokio::task::JoinHandle<()>,
    }

    impl Origin {
        async fn start(
            respond: impl Fn(&OriginRequest) -> OriginReply + Send + Sync + 'static,
        ) -> Self {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind the loopback origin");
            let address = listener.local_addr().expect("origin address");
            let requests = std::sync::Arc::new(Mutex::new(Vec::new()));
            let shutdown = std::sync::Arc::new(Notify::new());
            let served = std::sync::Arc::clone(&requests);
            let stop = std::sync::Arc::clone(&shutdown);
            let task = tokio::spawn(async move {
                loop {
                    let accepted = tokio::select! {
                        _ = stop.notified() => break,
                        accepted = listener.accept() => accepted,
                    };
                    let Ok((mut socket, _)) = accepted else {
                        break;
                    };
                    let Ok(request) = read_request_head(&mut socket).await else {
                        continue;
                    };
                    let reply = respond(&request);
                    let status_text = match reply.status {
                        200 => "OK",
                        404 => "Not Found",
                        _ => "Error",
                    };
                    let mut response = format!(
                        "HTTP/1.1 {} {}\r\nContent-Length: {}\r\nConnection: close\r\n",
                        reply.status,
                        status_text,
                        reply.body.len()
                    );
                    for (name, value) in reply.headers {
                        response.push_str(&format!("{name}: {value}\r\n"));
                    }
                    response.push_str("\r\n");
                    let mut response = response.into_bytes();
                    if request.method != "HEAD" {
                        response.extend_from_slice(&reply.body);
                    }
                    served.lock().unwrap().push(request);
                    let _ = socket.write_all(&response).await;
                    let _ = socket.shutdown().await;
                }
            });
            Self {
                address,
                requests,
                shutdown,
                task,
            }
        }

        fn endpoint(&self) -> String {
            format!("http://{}", self.address)
        }

        async fn finish(self) -> Vec<OriginRequest> {
            self.shutdown.notify_one();
            let _ = self.task.await;
            std::sync::Arc::try_unwrap(self.requests)
                .expect("the origin task released its request log")
                .into_inner()
                .expect("the origin request log is not poisoned")
        }
    }

    /// Read one request head, bounded so a malformed peer cannot grow the buffer.
    async fn read_request_head(
        socket: &mut tokio::net::TcpStream,
    ) -> std::io::Result<OriginRequest> {
        const MAX_HEAD_BYTES: usize = 64 * 1024;
        let mut buffer = Vec::new();
        let mut chunk = [0_u8; 1024];
        loop {
            let read = socket.read(&mut chunk).await?;
            if read == 0 {
                break;
            }
            buffer.extend_from_slice(&chunk[..read]);
            if buffer.windows(4).any(|window| window == b"\r\n\r\n")
                || buffer.len() >= MAX_HEAD_BYTES
            {
                break;
            }
        }
        let text = String::from_utf8_lossy(&buffer);
        let mut lines = text.split("\r\n");
        let mut request_line = lines.next().unwrap_or_default().split_whitespace();
        let method = request_line.next().unwrap_or_default().to_owned();
        let path = request_line.next().unwrap_or_default().to_owned();
        let headers = lines
            .take_while(|line| !line.is_empty())
            .filter_map(|line| {
                line.split_once(':').map(|(name, value)| {
                    (name.trim().to_ascii_lowercase(), value.trim().to_owned())
                })
            })
            .collect();
        Ok(OriginRequest {
            method,
            path,
            headers,
        })
    }

    /// A Hub-compatible origin serving the pinned metadata and one tokenizer
    /// artifact.
    async fn hub_origin() -> Origin {
        let metadata = serde_json::to_vec(&serde_json::json!({
            "sha": COMMIT,
            "siblings": [{"rfilename": "tokenizer.json"}],
        }))
        .expect("serialize repository metadata");
        let artifact = br#"{"version":"1.0"}"#.to_vec();
        Origin::start(move |request| {
            if request.path.starts_with("/api/models/") {
                OriginReply::ok(metadata.clone())
            } else if request.path.ends_with("/tokenizer.json") {
                OriginReply::ok(artifact.clone())
                    .with_header("x-linked-etag", ARTIFACT_GIT_BLOB_SHA1)
                    .with_header("x-repo-commit", COMMIT)
                    .with_header("content-range", format!("bytes 0-0/{}", artifact.len()))
            } else {
                OriginReply::not_found()
            }
        })
        .await
    }

    /// Resolve through the concrete hf-hub backend off the origin's runtime,
    /// leaving that runtime free to serve the mock's accept loop.
    #[cfg(feature = "hub-download")]
    async fn resolve_hf_main() -> Result<ResolvedTokenizerSource> {
        tokio::task::spawn_blocking(|| {
            HfHubOnlineTokenizerSourceResolver::default().resolve_with_identity(
                "org/model",
                "main",
                false,
            )
        })
        .await
        .expect("hf-hub resolver worker joins")
    }

    /// The environment every resolver under test reads: a matching `.netrc`
    /// entry, the operator's `AIPERF_HTTP_TRUST_ENV` opt-in, and a private
    /// tokenizer cache.
    struct CredentialEnvironment {
        _directory: tempfile::TempDir,
        _netrc: EnvVarRestore,
        _trust: EnvVarRestore,
        _cache: EnvVarRestore,
    }

    fn credential_environment() -> CredentialEnvironment {
        let directory = tempfile::tempdir().expect("credential temp dir");
        let netrc = directory.path().join("netrc");
        std::fs::write(&netrc, "machine 127.0.0.1 login user password pass\n")
            .expect("write the .netrc fixture");
        let netrc_restore = EnvVarRestore::set("NETRC", &netrc);
        let trust = EnvVarRestore::set("AIPERF_HTTP_TRUST_ENV", "true");
        let cache = EnvVarRestore::set(
            TOKENIZER_CACHE_DIR_ENV,
            directory.path().join("tokenizer-cache"),
        );
        CredentialEnvironment {
            _directory: directory,
            _netrc: netrc_restore,
            _trust: trust,
            _cache: cache,
        }
    }

    fn assert_no_authorization(requests: &[OriginRequest], lane: &str) {
        assert!(
            !requests.is_empty(),
            "{lane}: the resolver must reach the origin"
        );
        for request in requests {
            assert!(
                request.header("authorization").is_none(),
                "{lane}: hosted acquisition sent an ambient credential on {} {}: {:?}",
                request.method,
                request.path,
                request.headers
            );
        }
    }

    fn assert_basic_authorization(requests: &[OriginRequest], lane: &str) {
        assert!(
            !requests.is_empty(),
            "{lane}: the resolver must reach the origin"
        );
        assert!(
            requests
                .iter()
                .any(|request| request.header("authorization") == Some(BASIC_AUTHORIZATION)),
            "{lane}: native acquisition must send the ambient credential: {:?}",
            requests
                .iter()
                .map(|request| (&request.method, &request.path, &request.headers))
                .collect::<Vec<_>>()
        );
    }

    /// The hosted resolver constructor is the production seam: it must never
    /// attach the ambient `.netrc` credential, whatever
    /// `AIPERF_HTTP_TRUST_ENV` selects.
    #[test]
    fn hosted_tokenizer_resolver_never_sends_the_ambient_netrc_credential() {
        if isolated(concat!(
            module_path!(),
            "::hosted_tokenizer_resolver_never_sends_the_ambient_netrc_credential"
        )) {
            return;
        }
        // A current-thread runtime inside a synchronous test keeps the
        // process-global env guard off an `.await` point
        // (`clippy::await_holding_lock`); the single-threaded run is the same
        // scheduler `#[tokio::test]` provided.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("current-thread runtime");
        let _lock = env_lock();
        runtime.block_on(async {
            let _environment = credential_environment();
            let origin = hub_origin().await;
            let _endpoint = EnvVarRestore::set("HF_ENDPOINT", origin.endpoint());
            let resolver = NativeOnlineTokenizerSourceResolver::without_ambient_netrc();
            let (directory, commit) = resolver
                .resolve_remote("org/model", "main")
                .await
                .expect("the hosted tokenizer resolver acquires the repository");
            assert_eq!(commit, COMMIT);
            assert!(
                directory.join("tokenizer.json").is_file(),
                "the resolved cache directory carries the fetched artifact"
            );
            let requests = origin.finish().await;
            assert_no_authorization(&requests, "hosted online tokenizer resolver");
        });
    }

    /// The native resolver keeps its ambient-credential policy; this is the
    /// positive control that proves the hosted assertion above is not vacuous.
    #[test]
    fn native_tokenizer_resolver_sends_the_ambient_netrc_credential() {
        if isolated(concat!(
            module_path!(),
            "::native_tokenizer_resolver_sends_the_ambient_netrc_credential"
        )) {
            return;
        }
        // A current-thread runtime inside a synchronous test keeps the
        // process-global env guard off an `.await` point
        // (`clippy::await_holding_lock`); the single-threaded run is the same
        // scheduler `#[tokio::test]` provided.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("current-thread runtime");
        let _lock = env_lock();
        runtime.block_on(async {
            let _environment = credential_environment();
            let origin = hub_origin().await;
            let _endpoint = EnvVarRestore::set("HF_ENDPOINT", origin.endpoint());
            let resolver = NativeOnlineTokenizerSourceResolver::default();
            let (directory, commit) = resolver
                .resolve_remote("org/model", "main")
                .await
                .expect("the native tokenizer resolver acquires the repository");
            assert_eq!(commit, COMMIT);
            assert!(
                directory.join("tokenizer.json").is_file(),
                "the resolved cache directory carries the fetched artifact"
            );
            let requests = origin.finish().await;
            assert_basic_authorization(&requests, "native online tokenizer resolver");
        });
    }

    /// The concrete hf-hub resolver applies the controller decision only after
    /// its real main-revision download/cache path, and preserves an unauthored `None`.
    #[cfg(feature = "hub-download")]
    #[test]
    fn hf_hub_main_no_directory_applies_controller_decision_after_download() {
        if isolated(concat!(
            module_path!(),
            "::hf_hub_main_no_directory_applies_controller_decision_after_download"
        )) {
            return;
        }
        let (completed, finished) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("current-thread runtime");
            let _lock = env_lock();
            runtime.block_on(async {
                let cache = tempfile::tempdir().expect("HF Hub cache");
                let cache_guard = EnvVarRestore::set("HF_HUB_CACHE", cache.path());
                let _home = EnvVarRestore::set("HF_HOME", cache.path().join("home"));
                let _aiperf_cache =
                    EnvVarRestore::set("AIPERF_CACHE_DIR", cache.path().join("aiperf-cache"));
                let _directories = EnvVarRestore::set(
                    aiperf_core::model::distributed::RESOLVED_TOKENIZERS_ENV,
                    "{}",
                );
                let origin = hub_origin().await;
                let _endpoint = EnvVarRestore::set("HF_ENDPOINT", origin.endpoint());

                let offline = EnvVarRestore::unset("HF_HUB_OFFLINE");
                let decision = EnvVarRestore::set(
                    aiperf_core::model::distributed::RESOLVED_TOKENIZER_NAME_OR_PATH_ENV,
                    serde_json::json!({"org/model": null}).to_string(),
                );
                let by_path = resolve_hf_main()
                    .await
                    .expect("the online worker downloads before the by-path override");
                assert_eq!(by_path.name_or_path, None);
                assert_eq!(by_path.repository.as_deref(), Some("org/model"));
                assert!(Path::new(&by_path.source).join("tokenizer.json").is_file());
                let downloaded_requests = origin.requests.lock().unwrap().len();
                assert!(downloaded_requests > 0);
                drop(decision);
                drop(offline);

                let offline = EnvVarRestore::set("HF_HUB_OFFLINE", "1");
                let decision = EnvVarRestore::set(
                    aiperf_core::model::distributed::RESOLVED_TOKENIZER_NAME_OR_PATH_ENV,
                    serde_json::json!({"org/model": "org/model"}).to_string(),
                );
                let repository = resolve_hf_main()
                    .await
                    .expect("the offline worker reuses the completed cache");
                assert_eq!(repository.name_or_path.as_deref(), Some("org/model"));
                assert_eq!(origin.requests.lock().unwrap().len(), downloaded_requests);
                drop(decision);
                drop(offline);

                let decision = EnvVarRestore::unset(
                    aiperf_core::model::distributed::RESOLVED_TOKENIZER_NAME_OR_PATH_ENV,
                );
                let offline = EnvVarRestore::unset("HF_HUB_OFFLINE");
                let legacy_online = resolve_hf_main()
                    .await
                    .expect("online resolution keeps the repository identity");
                assert_eq!(legacy_online.name_or_path.as_deref(), Some("org/model"));
                drop(offline);

                // The concrete hf-hub client, not just the in-memory resolver,
                // must keep every false spelling online. Fresh HF homes and caches
                // make the origin prove an actual tokenizer download happened.
                for (variable, value) in [
                    ("HF_HUB_OFFLINE", "0"),
                    ("HF_HUB_OFFLINE", "false"),
                    ("HF_HUB_OFFLINE", "off"),
                    ("HF_HUB_OFFLINE", "unrelated"),
                    ("TRANSFORMERS_OFFLINE", " false "),
                    ("TRANSFORMERS_OFFLINE", ""),
                    ("TRANSFORMERS_OFFLINE", "no"),
                    ("TRANSFORMERS_OFFLINE", " \t\n "),
                ] {
                    let before = origin.requests.lock().unwrap().len();
                    let case_home = tempfile::tempdir().expect("cold HF home per false value");
                    let case_home_guard = EnvVarRestore::set("HF_HOME", case_home.path());
                    let case_cache = tempfile::tempdir().expect("cold cache per false value");
                    let case_cache_guard = EnvVarRestore::set("HF_HUB_CACHE", case_cache.path());
                    {
                        let _offline = EnvVarRestore::set(variable, value);
                        let resolved = resolve_hf_main()
                            .await
                            .expect("false offline values keep the concrete client online");
                        assert_eq!(resolved.name_or_path.as_deref(), Some("org/model"));
                        assert!(Path::new(&resolved.source).join("tokenizer.json").is_file());
                    }
                    assert_eq!(std::env::var_os(variable), None, "{variable} was restored");
                    let requests = origin.requests.lock().unwrap();
                    assert!(
                        requests.len() > before,
                        "{variable}={value:?} reached the Hub"
                    );
                    assert!(
                        requests[before..].iter().any(|request| {
                            request.method == "GET"
                                && request.path
                                    == format!("/org/model/resolve/{COMMIT}/tokenizer.json")
                                && request.header("range") == Some("bytes=0-")
                        }),
                        "{variable}={value:?} downloaded the tokenizer: {requests:?}"
                    );
                    drop(case_cache_guard);
                    drop(case_home_guard);
                }

                // Non-Unicode input is not an offline directive either. Keep it
                // on Unix, where an environment value can carry arbitrary bytes.
                #[cfg(unix)]
                {
                    use std::os::unix::ffi::OsStringExt as _;

                    let before = origin.requests.lock().unwrap().len();
                    let case_home = tempfile::tempdir().expect("non-Unicode cold HF home");
                    let case_home_guard = EnvVarRestore::set("HF_HOME", case_home.path());
                    let case_cache = tempfile::tempdir().expect("non-Unicode cold cache");
                    let case_cache_guard = EnvVarRestore::set("HF_HUB_CACHE", case_cache.path());
                    {
                        let _offline = EnvVarRestore::set(
                            "TRANSFORMERS_OFFLINE",
                            std::ffi::OsString::from_vec(vec![0xff]),
                        );
                        let resolved = resolve_hf_main()
                            .await
                            .expect("non-Unicode keeps the concrete client online");
                        assert_eq!(resolved.name_or_path.as_deref(), Some("org/model"));
                        assert!(Path::new(&resolved.source).join("tokenizer.json").is_file());
                    }
                    assert_eq!(std::env::var_os("TRANSFORMERS_OFFLINE"), None);
                    let requests = origin.requests.lock().unwrap();
                    assert!(
                        requests[before..].iter().any(|request| {
                            request.method == "GET"
                                && request.path
                                    == format!("/org/model/resolve/{COMMIT}/tokenizer.json")
                                && request.header("range") == Some("bytes=0-")
                        }),
                        "non-Unicode downloaded the tokenizer: {requests:?}"
                    );
                    drop(case_cache_guard);
                    drop(case_home_guard);
                }

                // Padded true is a positive offline control: the original warm
                // cache is reused without another origin request.
                let before = origin.requests.lock().unwrap().len();
                {
                    let _offline = EnvVarRestore::set("TRANSFORMERS_OFFLINE", " true ");
                    let resolved = resolve_hf_main()
                        .await
                        .expect("padded true reuses the cache offline");
                    assert_eq!(resolved.name_or_path, None);
                }
                assert_eq!(std::env::var_os("TRANSFORMERS_OFFLINE"), None);
                assert_eq!(origin.requests.lock().unwrap().len(), before);

                let _offline = EnvVarRestore::set("HF_HUB_OFFLINE", "1");
                let legacy_offline = resolve_hf_main()
                    .await
                    .expect("offline resolution uses the cache by path");
                assert_eq!(legacy_offline.name_or_path, None);
                let requests_before_cold_miss = origin.requests.lock().unwrap().len();
                drop(decision);
                drop(cache_guard);

                let cold_cache = tempfile::tempdir().expect("cold HF Hub cache");
                let _cold_cache = EnvVarRestore::set("HF_HUB_CACHE", cold_cache.path());
                let online_decision = EnvVarRestore::set(
                    aiperf_core::model::distributed::RESOLVED_TOKENIZER_NAME_OR_PATH_ENV,
                    serde_json::json!({"org/model": "org/model"}).to_string(),
                );
                assert!(
                    resolve_hf_main().await.is_err(),
                    "a cold offline cache fails without switching online"
                );
                assert_eq!(
                    origin.requests.lock().unwrap().len(),
                    requests_before_cold_miss
                );
                drop(online_decision);

                let requests = origin.finish().await;
                assert!(requests.iter().any(|request| {
                    request.path == format!("/org/model/resolve/{COMMIT}/tokenizer.json")
                }));
                completed.send(()).ok();
            });
        });
        match finished.recv_timeout(std::time::Duration::from_secs(30)) {
            Ok(()) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                panic!("concrete hf-hub control exceeds the 30s child watchdog")
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                panic!("concrete hf-hub worker terminated without completing; see its panic above")
            }
        }
    }

    #[derive(Default)]
    struct HubFixture {
        requests: Mutex<Vec<String>>,
        /// Repository names whose Hub operations all return 404.
        missing: BTreeSet<String>,
    }

    impl HubFixture {
        fn respond(&self, url: &str) -> Result<bytes::Bytes, DatasetError> {
            self.requests.lock().unwrap().push(url.to_owned());
            if self.missing.iter().any(|name| url.contains(name)) {
                return Err(DatasetError::HttpStatus {
                    status: 404,
                    message: "not found".into(),
                    error_code: None,
                    error_type: "http".into(),
                    public_message: None,
                });
            }
            if url.contains("/api/models/") {
                return Ok(serde_json::to_vec(&serde_json::json!({
                    "sha": COMMIT,
                    "siblings": [{"rfilename": "tokenizer.json"}],
                }))
                .unwrap()
                .into());
            }
            if url.ends_with("/tokenizer.json") {
                return Ok(bytes::Bytes::from_static(br#"{"version":"1.0"}"#));
            }
            Err(DatasetError::HttpStatus {
                status: 404,
                message: "not found".into(),
                error_code: None,
                error_type: "http".into(),
                public_message: None,
            })
        }

        fn requested(&self, fragment: &str) -> usize {
            self.requests
                .lock()
                .unwrap()
                .iter()
                .filter(|url| url.contains(fragment))
                .count()
        }
    }

    #[async_trait::async_trait]
    impl DatasetFetcher for HubFixture {
        async fn fetch(
            &self,
            url: &str,
            _cache_key: &str,
            _bearer_token: Option<&str>,
        ) -> Result<bytes::Bytes, DatasetError> {
            self.respond(url)
        }

        async fn fetch_uncached(
            &self,
            url: &str,
            _bearer_token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> Result<bytes::Bytes, DatasetError> {
            self.respond(url)
        }
    }

    /// A permanent cached `main` metadata answer and a independently changing
    /// live answer model the stale-ref failure without a real Hub dependency.
    #[derive(Default)]
    struct MovingHubFixture {
        uncached_metadata_calls: std::sync::atomic::AtomicUsize,
        next_artifact_calls: std::sync::atomic::AtomicUsize,
        fail_uncached: std::sync::atomic::AtomicBool,
    }

    impl MovingHubFixture {
        fn metadata(commit: &str) -> bytes::Bytes {
            serde_json::to_vec(&serde_json::json!({
                "sha": commit,
                "siblings": [{"rfilename": "tokenizer.json"}],
            }))
            .unwrap()
            .into()
        }

        fn respond(&self, url: &str, metadata_commit: &str) -> bytes::Bytes {
            if url.contains("/api/models/") {
                return Self::metadata(metadata_commit);
            }
            if url.contains(NEXT_COMMIT) {
                self.next_artifact_calls
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                return bytes::Bytes::from_static(br#"{"version":"1.0","source":"new"}"#);
            }
            bytes::Bytes::from_static(br#"{"version":"1.0","source":"old"}"#)
        }
    }

    #[async_trait::async_trait]
    impl DatasetFetcher for MovingHubFixture {
        async fn fetch(
            &self,
            url: &str,
            _cache_key: &str,
            _bearer_token: Option<&str>,
        ) -> Result<bytes::Bytes, DatasetError> {
            Ok(self.respond(url, COMMIT))
        }

        async fn fetch_uncached(
            &self,
            url: &str,
            _bearer_token: Option<&str>,
            _max_response_body_bytes: Option<u64>,
        ) -> Result<bytes::Bytes, DatasetError> {
            if url.contains("/api/models/") {
                let call = self
                    .uncached_metadata_calls
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if self.fail_uncached.load(std::sync::atomic::Ordering::SeqCst) {
                    return Err(DatasetError::Transient("injected network outage".into()));
                }
                return Ok(Self::metadata(if call == 0 { COMMIT } else { NEXT_COMMIT }));
            }
            Ok(self.respond(url, NEXT_COMMIT))
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn mutable_tokenizer_revision_revalidates_and_fetches_its_new_commit() {
        let fetcher = Arc::new(MovingHubFixture::default());
        let cache = tempfile::tempdir().unwrap();
        let resolver = NativeOnlineTokenizerSourceResolver::new(
            fetcher.clone(),
            cache.path().join("tokenizers"),
        );

        let (old_directory, old_commit) =
            resolver.resolve_remote("org/model", "main").await.unwrap();
        assert_eq!(old_commit, COMMIT);
        assert!(
            std::fs::read_to_string(old_directory.join("tokenizer.json"))
                .unwrap()
                .contains("old")
        );

        let (new_directory, new_commit) =
            resolver.resolve_remote("org/model", "main").await.unwrap();
        assert_eq!(new_commit, NEXT_COMMIT);
        assert_ne!(old_directory, new_directory);
        assert!(
            std::fs::read_to_string(new_directory.join("tokenizer.json"))
                .unwrap()
                .contains("new")
        );
        assert_eq!(
            fetcher
                .uncached_metadata_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            2,
            "the second resolution must bypass the permanent mutable-ref metadata cache"
        );
        assert_eq!(
            fetcher
                .next_artifact_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            1
        );

        let (same_directory, same_commit) =
            resolver.resolve_remote("org/model", "main").await.unwrap();
        assert_eq!(same_commit, NEXT_COMMIT);
        assert_eq!(same_directory, new_directory);
        assert_eq!(
            fetcher
                .uncached_metadata_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            3,
            "every named-ref resolution revalidates"
        );
        assert_eq!(
            fetcher
                .next_artifact_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            1,
            "an unchanged resolved commit keeps its complete artifact cache"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn mutable_revision_network_failure_uses_the_last_complete_snapshot() {
        let fetcher = Arc::new(MovingHubFixture::default());
        let cache = tempfile::tempdir().unwrap();
        let resolver = NativeOnlineTokenizerSourceResolver::new(
            fetcher.clone(),
            cache.path().join("tokenizers"),
        );
        let (directory, commit) = resolver.resolve_remote("org/model", "main").await.unwrap();
        resolver.record_revision("org/model", "main", "org/model", &commit);

        fetcher
            .fail_uncached
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let (fallback, fallback_commit) = resolver
            .resolve_remote("org/model", "main")
            .await
            .expect("a transport outage degrades to the recorded complete snapshot");
        assert_eq!(fallback_commit, COMMIT);
        assert_eq!(fallback, directory);
        assert_eq!(
            fetcher
                .uncached_metadata_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            2,
            "degradation follows an attempted live revalidation, not a cache-only fast path"
        );
    }

    #[cfg(feature = "hub-download")]
    #[test]
    fn hf_hub_main_revalidates_and_uses_commit_keyed_artifacts() {
        if isolated(concat!(
            module_path!(),
            "::hf_hub_main_revalidates_and_uses_commit_keyed_artifacts"
        )) {
            return;
        }
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let _lock = env_lock();
        runtime.block_on(async {
            let cache = tempfile::tempdir().unwrap();
            let _cache = EnvVarRestore::set("HF_HUB_CACHE", cache.path().join("hub"));
            let _home = EnvVarRestore::set("HF_HOME", cache.path().join("home"));
            let _aiperf_cache =
                EnvVarRestore::set("AIPERF_CACHE_DIR", cache.path().join("aiperf-cache"));
            let _directories = EnvVarRestore::set(
                aiperf_core::model::distributed::RESOLVED_TOKENIZERS_ENV,
                "{}",
            );
            let metadata_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let next_artifact_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let served_metadata = metadata_calls.clone();
            let served_next_artifact = next_artifact_calls.clone();
            let origin = Origin::start(move |request| {
                if request.path == "/api/models/org/model/revision/main" {
                    let call = served_metadata.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    let commit = if call == 0 { COMMIT } else { NEXT_COMMIT };
                    return OriginReply::ok(
                        serde_json::to_vec(&serde_json::json!({
                            "sha": commit,
                            "siblings": [{"rfilename": "tokenizer.json"}],
                        }))
                        .unwrap(),
                    );
                }
                if request.path.ends_with("/tokenizer.json") {
                    let is_next = request.path.contains(NEXT_COMMIT);
                    if is_next {
                        served_next_artifact.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    }
                    let artifact: &[u8] = if is_next {
                        br#"{"version":"1.0","source":"new"}"#
                    } else {
                        br#"{"version":"1.0","source":"old"}"#
                    };
                    let commit = if is_next { NEXT_COMMIT } else { COMMIT };
                    let etag = if is_next {
                        NEXT_MOVED_ARTIFACT_GIT_BLOB_SHA1
                    } else {
                        OLD_MOVED_ARTIFACT_GIT_BLOB_SHA1
                    };
                    return OriginReply::ok(artifact)
                        .with_header("x-linked-etag", etag)
                        .with_header("x-repo-commit", commit)
                        .with_header("content-range", format!("bytes 0-0/{}", artifact.len()));
                }
                OriginReply::not_found()
            })
            .await;
            let _endpoint = EnvVarRestore::set("HF_ENDPOINT", origin.endpoint());

            let first = resolve_hf_main().await.unwrap();
            assert!(
                std::fs::read_to_string(Path::new(&first.source).join("tokenizer.json"))
                    .unwrap()
                    .contains("old")
            );
            let second = resolve_hf_main().await.unwrap();
            assert!(
                std::fs::read_to_string(Path::new(&second.source).join("tokenizer.json"))
                    .unwrap()
                    .contains("new"),
                "a moved main must not adopt its old .done marker"
            );
            assert_eq!(metadata_calls.load(std::sync::atomic::Ordering::SeqCst), 2);
            assert_eq!(
                next_artifact_calls.load(std::sync::atomic::Ordering::SeqCst),
                2,
                "the moved commit issues one metadata HEAD and one body GET"
            );

            let third = resolve_hf_main().await.unwrap();
            assert_eq!(third.source, second.source);
            assert_eq!(metadata_calls.load(std::sync::atomic::Ordering::SeqCst), 3);
            assert_eq!(
                next_artifact_calls.load(std::sync::atomic::Ordering::SeqCst),
                2,
                "the resolved commit's cached artifacts are reused after revalidation"
            );
            origin.finish().await;
        });
    }

    #[cfg(feature = "hub-download")]
    #[test]
    fn hf_hub_main_network_failure_uses_cached_snapshot_after_revalidation_attempt() {
        if isolated(concat!(
            module_path!(),
            "::hf_hub_main_network_failure_uses_cached_snapshot_after_revalidation_attempt"
        )) {
            return;
        }
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let _lock = env_lock();
        runtime.block_on(async {
            let cache = tempfile::tempdir().unwrap();
            let _cache = EnvVarRestore::set("HF_HUB_CACHE", cache.path().join("hub"));
            let _home = EnvVarRestore::set("HF_HOME", cache.path().join("home"));
            let _aiperf_cache =
                EnvVarRestore::set("AIPERF_CACHE_DIR", cache.path().join("aiperf-cache"));
            let _directories = EnvVarRestore::set(
                aiperf_core::model::distributed::RESOLVED_TOKENIZERS_ENV,
                "{}",
            );
            let metadata_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let served_metadata = metadata_calls.clone();
            let origin = Origin::start(move |request| {
                if request.path == "/api/models/org/model/revision/main" {
                    let call = served_metadata.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    if call > 0 {
                        return OriginReply {
                            status: 500,
                            body: b"injected outage".to_vec(),
                            headers: Vec::new(),
                        };
                    }
                    return OriginReply::ok(
                        serde_json::to_vec(&serde_json::json!({
                            "sha": COMMIT,
                            "siblings": [{"rfilename": "tokenizer.json"}],
                        }))
                        .unwrap(),
                    );
                }
                if request.path.ends_with("/tokenizer.json") {
                    let artifact = br#"{"version":"1.0","source":"old"}"#.as_slice();
                    return OriginReply::ok(artifact)
                        .with_header("x-linked-etag", OLD_MOVED_ARTIFACT_GIT_BLOB_SHA1)
                        .with_header("x-repo-commit", COMMIT)
                        .with_header("content-range", format!("bytes 0-0/{}", artifact.len()));
                }
                OriginReply::not_found()
            })
            .await;
            let _endpoint = EnvVarRestore::set("HF_ENDPOINT", origin.endpoint());

            let first = resolve_hf_main().await.unwrap();
            let second = resolve_hf_main()
                .await
                .expect("the last complete snapshot remains usable during a Hub outage");
            assert_eq!(second.source, first.source);
            assert_eq!(
                metadata_calls.load(std::sync::atomic::Ordering::SeqCst),
                2,
                "the cached fallback must follow a real revalidation attempt"
            );
            origin.finish().await;
        });
    }

    /// A `config.json` FIFO in a pinned cache must be refused without being
    /// opened: opening one for reading blocks until a writer appears. The call
    /// runs on a worker thread so a regression fails the test instead of
    /// hanging the suite.
    #[cfg(unix)]
    #[test]
    fn pinned_model_config_fifo_is_refused_without_being_opened() {
        use std::os::unix::ffi::OsStrExt;
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("config.json");
        let c_path = std::ffi::CString::new(path.as_os_str().as_bytes())
            .expect("a tempdir path contains no interior NUL");
        // SAFETY: `c_path` is a valid NUL-terminated path and the mode is a
        // literal permission mask; `mkfifo` neither reads nor writes the
        // pointed-to bytes.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);

        let root = directory.path().to_path_buf();
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ =
                sender.send(read_pinned_model_config(&root).map_err(|error| format!("{error:#}")));
        });
        let message = match receiver.recv_timeout(std::time::Duration::from_secs(10)) {
            Ok(Err(message)) => message,
            other => {
                panic!("a pinned config.json FIFO must be refused without blocking: {other:?}")
            }
        };
        assert!(message.contains("not a regular file"), "{message}");
    }

    /// A second commit, so a test can prove a different revision is acquired.
    const OTHER_COMMIT: &str = "89abcdef0123456789abcdef0123456789abcdef";

    /// Write the artifact set acquisition would have produced for `repository`
    /// at [`COMMIT`]: a loadable tokenizer plus every sidecar the native loader
    /// consults for tokenization semantics
    /// ([`WARM_SNAPSHOT_REQUIRED_FILES`]).
    fn write_warm_snapshot(cache: &Path, repository: &str, reference: Option<&str>) -> PathBuf {
        let snapshot = warm_snapshot_directory(cache, repository, reference);
        std::fs::write(snapshot.join("tokenizer.json"), r#"{"version":"1.0"}"#).unwrap();
        std::fs::write(
            snapshot.join("tokenizer_config.json"),
            r#"{"tokenizer_class":"LlamaTokenizer","model_max_length":4096}"#,
        )
        .unwrap();
        std::fs::write(snapshot.join("config.json"), r#"{"model_type":"llama"}"#).unwrap();
        std::fs::write(
            snapshot.join("special_tokens_map.json"),
            r#"{"bos_token":"<s>","eos_token":"</s>"}"#,
        )
        .unwrap();
        std::fs::write(
            snapshot.join("generation_config.json"),
            r#"{"bos_token_id":1,"eos_token_id":2}"#,
        )
        .unwrap();
        std::fs::write(
            snapshot.join("chat_template.jinja"),
            "{{ messages[0]['content'] }}",
        )
        .unwrap();
        snapshot
    }

    /// The snapshot directory for `repository` at [`COMMIT`], optionally
    /// recording a named ref that points at it.
    fn warm_snapshot_directory(cache: &Path, repository: &str, reference: Option<&str>) -> PathBuf {
        let model = cache.join(format!("models--{}", repository.replace('/', "--")));
        if let Some(reference) = reference {
            let refs = model.join("refs");
            std::fs::create_dir_all(&refs).unwrap();
            std::fs::write(refs.join(reference), COMMIT).unwrap();
        }
        let snapshot = model.join("snapshots").join(COMMIT);
        std::fs::create_dir_all(&snapshot).unwrap();
        snapshot
    }

    fn fixture_resolver(
        fetcher: Arc<HubFixture>,
        cache: &Path,
    ) -> NativeOnlineTokenizerSourceResolver {
        NativeOnlineTokenizerSourceResolver::new(fetcher, cache.join("aiperf"))
    }

    #[test]
    fn warm_pinned_snapshot_serves_a_direct_commit_without_network() {
        if isolated(concat!(
            module_path!(),
            "::warm_pinned_snapshot_serves_a_direct_commit_without_network"
        )) {
            return;
        }
        let _lock = env_lock();
        let cache = tempfile::tempdir().unwrap();
        let _hub_cache = EnvVarRestore::set("HF_HUB_CACHE", cache.path());
        let snapshot = write_warm_snapshot(cache.path(), "fixture/warm", None);
        let fetcher = Arc::new(HubFixture::default());
        let resolver = fixture_resolver(fetcher.clone(), cache.path());

        let resolved = resolver
            .resolve_source_with("fixture/warm", COMMIT, false, None)
            .expect("the warm snapshot serves the pinned commit");
        assert_eq!(resolved.repository.as_deref(), Some("fixture/warm"));
        assert_eq!(resolved.name_or_path.as_deref(), Some("fixture/warm"));
        assert_eq!(resolved.source, snapshot.to_str().unwrap());
        assert_eq!(fetcher.requested(""), 0, "warm hits must not reach the Hub");
    }

    /// Lowering a warm snapshot carries both the online repository identity
    /// and the class selected from the snapshot's own configs. This exercises
    /// the complete resolver-to-binding path rather than only resolver fields.
    #[test]
    fn warm_snapshot_lowering_records_class_selection_identity() {
        if isolated(concat!(
            module_path!(),
            "::warm_snapshot_lowering_records_class_selection_identity"
        )) {
            return;
        }
        let _lock = env_lock();
        let cache = tempfile::tempdir().unwrap();
        let _hub_cache = EnvVarRestore::set("HF_HUB_CACHE", cache.path());
        write_warm_snapshot(cache.path(), "fixture/warm", None);
        let fetcher = Arc::new(HubFixture::default());
        let resolver = fixture_resolver(fetcher.clone(), cache.path());

        let spec = AuthoredTokenizerV2 {
            name: "fixture/warm".to_owned(),
            revision: COMMIT.to_owned(),
            trust_remote_code: false,
            apply_chat_template: false,
            server_url: None,
            per_model: BTreeMap::new(),
        }
        .lower(&resolver)
        .expect("the warm snapshot lowers into a class-identified binding");
        assert_eq!(spec.identity.name_or_path.as_deref(), Some("fixture/warm"));
        assert_eq!(spec.identity.repository.as_deref(), Some("fixture/warm"));
        assert!(matches!(
            spec.identity.class,
            Some(ClassPipeline::Llama { .. })
        ));
        assert_eq!(fetcher.requested(""), 0, "class selection stays offline");
    }

    /// A branch or tag name can move, so a named revision is re-resolved
    /// against the Hub instead of being served from a possibly stale local
    /// `refs/<revision>` file. The oracle keeps `local_files_only` off and calls
    /// `AutoTokenizer.from_pretrained(name, revision=revision)`, which
    /// re-resolves the ref on every run.
    #[test]
    fn named_revision_is_re_resolved_against_the_hub_instead_of_the_warm_cache() {
        if isolated(concat!(
            module_path!(),
            "::named_revision_is_re_resolved_against_the_hub_instead_of_the_warm_cache"
        )) {
            return;
        }
        let _lock = env_lock();
        let cache = tempfile::tempdir().unwrap();
        let _hub_cache = EnvVarRestore::set("HF_HUB_CACHE", cache.path());
        let stale = write_warm_snapshot(cache.path(), "fixture/warm", Some("dev"));
        let fetcher = Arc::new(HubFixture::default());
        let resolver = fixture_resolver(fetcher.clone(), cache.path());

        let resolved = resolver
            .resolve_source_with("fixture/warm", "dev", false, None)
            .expect("a named revision is acquired");
        assert_ne!(
            resolved.source,
            stale.to_str().unwrap(),
            "a moved ref must not be served from the stale local snapshot"
        );
        assert_eq!(
            fetcher.requested("/revision/dev"),
            1,
            "the Hub must be asked where the named revision points"
        );
    }

    /// `hf_hub_download(repo, "tokenizer.json")` and
    /// `snapshot_download(allow_patterns=["tokenizer*"])` both leave a snapshot
    /// missing sidecars the native loader reads. Serving one would select a
    /// different tokenizer pipeline, drop the special-token declarations that
    /// resolve BOS/EOS, or render a different chat template — silently changing
    /// token counts — so every omission in
    /// [`WARM_SNAPSHOT_REQUIRED_FILES`], and the tokenizer itself, is a miss.
    #[test]
    fn partial_warm_snapshot_falls_through_to_remote_acquisition() {
        if isolated(concat!(
            module_path!(),
            "::partial_warm_snapshot_falls_through_to_remote_acquisition"
        )) {
            return;
        }
        let _lock = env_lock();
        for omitted in ["tokenizer.json"]
            .into_iter()
            .chain(WARM_SNAPSHOT_REQUIRED_FILES)
        {
            let cache = tempfile::tempdir().unwrap();
            let _hub_cache = EnvVarRestore::set("HF_HUB_CACHE", cache.path());
            let partial = write_warm_snapshot(cache.path(), "fixture/warm", None);
            std::fs::remove_file(partial.join(omitted)).unwrap();
            let fetcher = Arc::new(HubFixture::default());
            let resolver = fixture_resolver(fetcher.clone(), cache.path());

            let resolved = resolver
                .resolve_source_with("fixture/warm", COMMIT, false, None)
                .expect("a partial snapshot is acquired instead of served");
            assert_ne!(
                resolved.source,
                partial.to_str().unwrap(),
                "a snapshot without {omitted} must not be served"
            );
            assert_eq!(
                fetcher.requested(&format!("/revision/{COMMIT}")),
                1,
                "acquisition owns the diagnostic for a snapshot without {omitted}"
            );
        }
    }

    /// Offline mode retains the cached-alias convenience and the oracle's
    /// local-path identity; online warm reuse never reaches this candidate set.
    #[test]
    fn offline_pinned_snapshot_uses_a_unique_cached_alias_without_network() {
        if isolated(concat!(
            module_path!(),
            "::offline_pinned_snapshot_uses_a_unique_cached_alias_without_network"
        )) {
            return;
        }
        let _lock = env_lock();
        let cache = tempfile::tempdir().unwrap();
        let _hub_cache = EnvVarRestore::set("HF_HUB_CACHE", cache.path());
        let _offline = EnvVarRestore::set("HF_HUB_OFFLINE", "1");
        let snapshot = write_warm_snapshot(cache.path(), "fixture/WarmAlias", None);
        let fetcher = Arc::new(HubFixture::default());
        let resolver = fixture_resolver(fetcher.clone(), cache.path());

        let resolved = resolver
            .resolve_source_with("warmalias", COMMIT, false, None)
            .expect("the unique cached alias supplies the offline snapshot");
        assert_eq!(resolved.repository.as_deref(), Some("fixture/WarmAlias"));
        assert_eq!(resolved.name_or_path, None);
        assert_eq!(resolved.source, snapshot.to_str().unwrap());
        assert_eq!(fetcher.requested(""), 0, "alias lookup must stay local");
    }

    /// A complete cached alias must not change a bare name's online identity or
    /// prepared binding, including when offline variables hold false values.
    /// Offline alias candidates stay limited to actual offline mode.
    #[test]
    fn bare_name_warm_path_keeps_authored_identity_not_cached_alias() {
        if isolated(concat!(
            module_path!(),
            "::bare_name_warm_path_keeps_authored_identity_not_cached_alias"
        )) {
            return;
        }
        let _lock = env_lock();
        let cache = tempfile::tempdir().unwrap();
        let _hub_cache = EnvVarRestore::set("HF_HUB_CACHE", cache.path());
        let _hub_offline = EnvVarRestore::set("HF_HUB_OFFLINE", "0");
        let _transformers_offline = EnvVarRestore::set("TRANSFORMERS_OFFLINE", "false");
        let alias_snapshot = write_warm_snapshot(cache.path(), "openai-community/gpt2", None);
        let fetcher = Arc::new(HubFixture::default());
        let resolver = fixture_resolver(fetcher.clone(), cache.path());

        let (resolved, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            resolver.resolve_source_with("gpt2", COMMIT, false, None)
        });
        let resolved = resolved.expect("the authored bare name is resolved remotely");
        assert_eq!(resolved.repository.as_deref(), Some("gpt2"));
        assert_eq!(resolved.name_or_path.as_deref(), Some("gpt2"));
        assert_ne!(resolved.source, alias_snapshot.to_str().unwrap());
        assert!(
            fetcher.requested("/gpt2/revision/") > 0,
            "a cache-only alias must not suppress authored-name acquisition"
        );
        assert!(
            !logs.contains("resolved tokenizer alias")
                && !logs.contains("loaded tokenizer from the warm Hugging Face cache"),
            "no alias resolution or warm-alias log is valid here: {logs:?}"
        );

        let spec = AuthoredTokenizerV2 {
            name: "gpt2".to_owned(),
            revision: COMMIT.to_owned(),
            trust_remote_code: false,
            apply_chat_template: false,
            server_url: None,
            per_model: BTreeMap::new(),
        }
        .lower(&resolver)
        .expect("the prepared identity remains the authored bare name");
        assert_eq!(spec.identity.name_or_path.as_deref(), Some("gpt2"));
        assert_eq!(spec.identity.repository.as_deref(), Some("gpt2"));
        assert!(matches!(spec.identity.class, Some(ClassPipeline::FromFile)));
    }

    /// A bare name the Hub does not know must fail even when a complete cached
    /// alias could otherwise make it appear valid on the warm path.
    #[test]
    fn cache_only_alias_cannot_make_missing_bare_name_succeed() {
        if isolated(concat!(
            module_path!(),
            "::cache_only_alias_cannot_make_missing_bare_name_succeed"
        )) {
            return;
        }
        let _lock = env_lock();
        let cache = tempfile::tempdir().unwrap();
        let _hub_cache = EnvVarRestore::set("HF_HUB_CACHE", cache.path());
        write_warm_snapshot(cache.path(), "openai-community/nonexistent", None);
        let mut fixture = HubFixture::default();
        fixture.missing.insert("nonexistent".to_owned());
        let fetcher = Arc::new(fixture);
        let resolver = fixture_resolver(fetcher.clone(), cache.path());

        let error = resolver
            .resolve_source_with("nonexistent", COMMIT, false, None)
            .expect_err("a cache-only alias must not make the bare name valid");
        assert!(
            error.to_string().contains("nonexistent") || error.to_string().contains("not found"),
            "unexpected error: {error}"
        );
        assert!(fetcher.requested("/nonexistent/revision/") > 0);
    }

    #[test]
    fn wrong_revision_warm_snapshot_falls_through_to_remote_acquisition() {
        if isolated(concat!(
            module_path!(),
            "::wrong_revision_warm_snapshot_falls_through_to_remote_acquisition"
        )) {
            return;
        }
        let _lock = env_lock();
        let cache = tempfile::tempdir().unwrap();
        let _hub_cache = EnvVarRestore::set("HF_HUB_CACHE", cache.path());
        let snapshot = write_warm_snapshot(cache.path(), "fixture/warm", None);
        let fetcher = Arc::new(HubFixture::default());
        let resolver = fixture_resolver(fetcher.clone(), cache.path());

        let resolved = resolver
            .resolve_source_with("fixture/warm", OTHER_COMMIT, false, None)
            .expect("a different revision is acquired remotely");
        assert_ne!(resolved.source, snapshot.to_str().unwrap());
        assert_eq!(fetcher.requested(&format!("/revision/{OTHER_COMMIT}")), 1);
        assert!(resolved.source.contains("aiperf"));
    }

    #[test]
    fn warm_pinned_snapshot_honors_controller_repository_precedence() {
        if isolated(concat!(
            module_path!(),
            "::warm_pinned_snapshot_honors_controller_repository_precedence"
        )) {
            return;
        }
        let _lock = env_lock();
        let cache = tempfile::tempdir().unwrap();
        let _hub_cache = EnvVarRestore::set("HF_HUB_CACHE", cache.path());
        write_warm_snapshot(cache.path(), "fixture/authored", None);
        let controller = write_warm_snapshot(cache.path(), "fixture/controller", None);
        let fetcher = Arc::new(HubFixture::default());
        let resolver = fixture_resolver(fetcher.clone(), cache.path());

        let resolved = resolver
            .resolve_source_with(
                "fixture/authored",
                COMMIT,
                false,
                Some("fixture/controller"),
            )
            .expect("the controller snapshot wins over the authored snapshot");
        assert_eq!(resolved.repository.as_deref(), Some("fixture/controller"));
        assert_eq!(resolved.name_or_path.as_deref(), Some("fixture/controller"));
        assert_eq!(resolved.source, controller.to_str().unwrap());
        assert_eq!(fetcher.requested(""), 0);

        std::fs::remove_dir_all(&controller).unwrap();
        let resolved = resolver
            .resolve_source_with(
                "fixture/authored",
                COMMIT,
                false,
                Some("fixture/controller"),
            )
            .expect("a controller miss goes remote instead of using the authored snapshot");
        assert_eq!(
            fetcher.requested(&format!("/fixture/controller/revision/{COMMIT}")),
            1
        );
        assert!(resolved.source.contains("aiperf"));
    }

    /// A build without the `hub-download` feature cannot download a Hub
    /// tokenizer, so it must refuse before any Hub request. The alias search
    /// (`repository_for`) is network I/O whose result this build can never use;
    /// running it first would leak a request the run cannot act on.
    #[cfg(not(feature = "hub-download"))]
    #[test]
    fn no_feature_tokenizer_resolution_refuses_before_reaching_the_origin() {
        if isolated(concat!(
            module_path!(),
            "::no_feature_tokenizer_resolution_refuses_before_reaching_the_origin"
        )) {
            return;
        }
        // A current-thread runtime inside a synchronous test keeps the
        // process-global env guard off an `.await` point
        // (`clippy::await_holding_lock`); the single-threaded run is the same
        // scheduler `#[tokio::test]` provided.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("current-thread runtime");
        let _lock = env_lock();
        runtime.block_on(async {
            let origin = Origin::start(|_| OriginReply::ok(Vec::<u8>::new())).await;
            let _endpoint = EnvVarRestore::set("HF_ENDPOINT", origin.endpoint());
            let resolver = HfHubOnlineTokenizerSourceResolver::default();
            let error = resolver
                .resolve_source("org/model", "main", false)
                .expect_err("a no-feature build cannot resolve a Hub tokenizer");
            assert!(
                error.to_string().contains("hub-download"),
                "the refusal must name the missing feature: {error}"
            );
            let requests = origin.finish().await;
            assert!(
                requests.is_empty(),
                "the refusal must precede every Hub request: {:?}",
                requests
                    .iter()
                    .map(|request| (&request.method, &request.path))
                    .collect::<Vec<_>>()
            );
        });
    }

    /// Resolves every name to itself, as built-in and local sources resolve.
    struct ByPathResolver;

    impl OnlineTokenizerSourceResolver for ByPathResolver {
        fn resolve_with_identity(
            &self,
            name: &str,
            _revision: &str,
            _trust_remote_code: bool,
        ) -> Result<ResolvedTokenizerSource> {
            Ok(ResolvedTokenizerSource::by_path(name.to_owned()))
        }
    }

    /// Class identity follows the loader's precedence for the default and
    /// per-model bindings: a built-in name never reads a same-named
    /// working-directory entry (whose malformed configs would otherwise abort
    /// lowering), a native tiktoken directory has no class selection even with
    /// malformed configs, and a `tokenizer.json` directory is still probed.
    #[test]
    fn binding_class_identity_follows_the_loader_precedence() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::binding_class_identity_follows_the_loader_precedence"
            ),
            &[],
        ) {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        for shadow in ["cl100k_base", "builtin"] {
            let shadow = dir.path().join(shadow);
            std::fs::create_dir(&shadow).unwrap();
            std::fs::write(shadow.join("tokenizer.json"), b"{}").unwrap();
            std::fs::write(shadow.join("config.json"), b"{not json").unwrap();
            std::fs::write(shadow.join("tokenizer_config.json"), b"{not json").unwrap();
        }
        let tiktoken = dir.path().join("native-tiktoken");
        std::fs::create_dir(&tiktoken).unwrap();
        std::fs::write(tiktoken.join("vocab.tiktoken"), b"").unwrap();
        std::fs::write(tiktoken.join("config.json"), b"{not json").unwrap();
        std::fs::write(tiktoken.join("tokenizer_config.json"), b"{not json").unwrap();
        let qwen2 = dir.path().join("qwen2");
        std::fs::create_dir(&qwen2).unwrap();
        std::fs::write(qwen2.join("tokenizer.json"), b"{}").unwrap();
        std::fs::write(
            qwen2.join("tokenizer_config.json"),
            br#"{"tokenizer_class": "Qwen2Tokenizer"}"#,
        )
        .unwrap();
        let tiktoken = tiktoken.to_string_lossy().into_owned();
        let qwen2 = qwen2.to_string_lossy().into_owned();
        std::env::set_current_dir(dir.path()).unwrap();

        let lower = |name: &str| {
            AuthoredTokenizerV2 {
                name: name.to_owned(),
                revision: default_revision(),
                trust_remote_code: false,
                apply_chat_template: false,
                server_url: None,
                per_model: BTreeMap::from([
                    ("builtin".to_owned(), "builtin".to_owned()),
                    ("cl100k".to_owned(), "cl100k_base".to_owned()),
                    ("tiktoken".to_owned(), tiktoken.clone()),
                    ("qwen2".to_owned(), qwen2.clone()),
                ]),
            }
            .lower(&ByPathResolver)
        };
        for default in ["cl100k_base", "builtin", tiktoken.as_str()] {
            let spec = lower(default).unwrap_or_else(|error| panic!("{default}: {error:#}"));
            assert_eq!(
                spec.identity,
                TokenizerBindingIdentity::default(),
                "{default}"
            );
            for model in ["builtin", "cl100k", "tiktoken"] {
                assert_eq!(spec.per_model_identity[model].class, None, "{model}");
            }
            assert!(matches!(
                spec.per_model_identity["qwen2"].class,
                Some(ClassPipeline::Qwen2 { .. })
            ));
        }
        assert!(matches!(
            lower(&qwen2).unwrap().identity.class,
            Some(ClassPipeline::Qwen2 { .. })
        ));
    }
}
