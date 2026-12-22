// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tokenizer name-resolution policy shared by the online tokenizer resolvers.
//!
//! Mirrors the Python implementation's `resolve_alias` policy: a name the Hub
//! does not resolve directly is
//! searched, an exact (case-insensitive) or `/<name>` suffix match is adopted,
//! and anything else fails with ranked suggestions instead of guessing. Offline
//! runs resolve short names against the local Hugging Face cache instead.
//!
//! Every value that arrives from the network (search results, sibling file
//! names) is treated as hostile and validated before it can name a repository
//! or a filesystem path.

use std::io::Read;
use std::path::{Component, Path, PathBuf};

use aiperf_core::tokenizers::is_hugging_face_repository_id;
use aiperf_core::tokenizers::metadata::open_regular_file;

use anyhow::{Context, Result, anyhow};
use serde_json::Value;

/// Upper bound on a local `tokenizer_config.json` inspected for custom-code
/// declarations; larger files are not parsed for the advisory warning.
const MAX_TOKENIZER_CONFIG_BYTES: u64 = 16 * 1024 * 1024;

/// Number of Hub search results considered, matching the Python `limit=50`.
pub const ALIAS_SEARCH_LIMIT: usize = 50;

/// Number of ranked suggestions retained for an ambiguous name (Python keeps 5
/// and names the first 3 in its error message).
const ALIAS_SUGGESTION_LIMIT: usize = 5;

/// One Hub search result: repository id and download count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AliasCandidate {
    pub id: String,
    pub downloads: u64,
}

/// Outcome of matching an authored name against Hub search results.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AliasOutcome {
    /// No usable match: keep the authored name (the later load reports why it
    /// failed), exactly as the Python resolver does for an empty search.
    Keep,
    /// The name resolved to this canonical repository id.
    Resolved(String),
    /// Several unrelated repositories matched; `(id, downloads)` ranked by
    /// downloads, most first.
    Ambiguous(Vec<(String, u64)>),
}

/// Select an alias from Hub search results with the Python ranking rules:
/// an exact case-insensitive id match wins outright (first in result order);
/// otherwise the most-downloaded `*/<name>` suffix match; otherwise, when any
/// result exists, the name is ambiguous.
pub fn select_alias(name: &str, candidates: &[AliasCandidate]) -> AliasOutcome {
    if candidates.is_empty() {
        return AliasOutcome::Keep;
    }
    let name_lower = name.to_lowercase();
    let suffix = format!("/{name_lower}");
    let mut suffix_matches = Vec::new();
    for candidate in candidates {
        let id_lower = candidate.id.to_lowercase();
        if id_lower == name_lower {
            return AliasOutcome::Resolved(candidate.id.clone());
        }
        if id_lower.ends_with(&suffix) {
            suffix_matches.push(candidate);
        }
    }
    // `sort_by_key` is stable, so equal download counts keep the Hub's result
    // order, matching Python's stable `sorted(..., reverse=True)`.
    if !suffix_matches.is_empty() {
        suffix_matches.sort_by_key(|candidate| std::cmp::Reverse(candidate.downloads));
        return AliasOutcome::Resolved(suffix_matches[0].id.clone());
    }
    let mut ranked: Vec<&AliasCandidate> = candidates.iter().collect();
    ranked.sort_by_key(|candidate| std::cmp::Reverse(candidate.downloads));
    AliasOutcome::Ambiguous(
        ranked
            .into_iter()
            .take(ALIAS_SUGGESTION_LIMIT)
            .map(|candidate| (candidate.id.clone(), candidate.downloads))
            .collect(),
    )
}

/// Decode a Hub `/api/models?search=` response into candidates, dropping any
/// entry whose id is not a well-formed repository id.
pub fn parse_search_response(bytes: &[u8]) -> Result<Vec<AliasCandidate>> {
    let value: Value =
        serde_json::from_slice(bytes).context("decoding Hugging Face model search response")?;
    let entries = value
        .as_array()
        .ok_or_else(|| anyhow!("Hugging Face model search response is not a JSON array"))?;
    Ok(entries
        .iter()
        .take(ALIAS_SEARCH_LIMIT)
        .filter_map(|entry| {
            let id = entry
                .get("id")
                .or_else(|| entry.get("modelId"))
                .and_then(Value::as_str)?;
            is_hugging_face_repository_id(id).then(|| AliasCandidate {
                id: id.to_owned(),
                downloads: entry.get("downloads").and_then(Value::as_u64).unwrap_or(0),
            })
        })
        .collect())
}

/// The Python `AmbiguousTokenizerNameError` message.
pub fn ambiguous_tokenizer_error(name: &str, suggestions: &[(String, u64)]) -> anyhow::Error {
    let named = suggestions
        .iter()
        .take(3)
        .map(|(id, _)| id.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    anyhow!("'{name}' is ambiguous. Did you mean: {named}?")
}

/// Repository ids cached as `models--*--<name>` (case-insensitive suffix),
/// sorted for determinism.
pub fn find_hf_cache_aliases(cache: &Path, name: &str) -> Vec<String> {
    let entries = match std::fs::read_dir(cache) {
        Ok(entries) => entries,
        Err(error) => {
            if error.kind() != std::io::ErrorKind::NotFound {
                tracing::warn!(directory = %cache.display(), %error, "failed to list Hugging Face cache aliases");
            }
            return Vec::new();
        }
    };
    let suffix = format!("--{}", name.to_lowercase());
    let mut aliases: Vec<String> = entries
        .filter_map(|entry| match entry {
            Ok(entry) => Some(entry),
            Err(error) => {
                tracing::warn!(directory = %cache.display(), %error, "failed to read Hugging Face cache directory entry");
                None
            }
        })
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
        .filter_map(|entry| entry.file_name().into_string().ok())
        .filter(|directory| {
            directory.starts_with("models--") && directory.to_lowercase().ends_with(&suffix)
        })
        .map(|directory| directory["models--".len()..].replace("--", "/"))
        .filter(|id| is_hugging_face_repository_id(id))
        .collect();
    aliases.sort();
    aliases
}

/// Whether `name` is present in the hub cache, exactly or as one unambiguous
/// alias (Python `_is_hf_cached` with no revision).
pub fn is_hf_cached(cache: &Path, name: &str) -> bool {
    cache
        .join(format!("models--{}", name.replace('/', "--")))
        .is_dir()
        || find_hf_cache_aliases(cache, name).len() == 1
}

/// Offline repository candidates in Python `_resolve_local_snapshot` order:
/// the name itself first, then, for a bare name, its single cached
/// `models--*--<name>` alias when that differs from the name. A candidate is
/// tried and the next one used only when the earlier lacks the revision.
pub fn offline_candidates(cache: Option<&Path>, name: &str) -> Vec<String> {
    let mut candidates = vec![name.to_owned()];
    if !name.contains('/')
        && let Some(cache) = cache
    {
        let aliases = find_hf_cache_aliases(cache, name);
        if let [alias] = aliases.as_slice()
            && alias != name
        {
            candidates.push(alias.clone());
        }
    }
    candidates
}

/// Validate a Hub sibling file name and return it as a safe relative path.
///
/// Sibling names come from the network; one that is absolute, empty, contains
/// `.`/`..`, a backslash, or control characters is refused so it can never
/// escape the tokenizer cache directory.
pub fn safe_sibling_path(rfilename: &str) -> Option<PathBuf> {
    if rfilename.is_empty() || rfilename.contains('\\') || rfilename.chars().any(char::is_control) {
        return None;
    }
    let path = Path::new(rfilename);
    let mut relative = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Normal(segment) => relative.push(segment),
            _ => return None,
        }
    }
    (!relative.as_os_str().is_empty() && rfilename.split('/').all(|s| !s.is_empty()))
        .then_some(relative)
}

/// The custom tokenizer class a resolved repository declares through
/// `tokenizer_config.json` `auto_map.AutoTokenizer`, if any.
///
/// The shared open uses nonblocking mode where supported and revalidates the
/// descriptor before the bounded `take`. It intentionally follows Hub symlinks;
/// a regular-file-to-FIFO replacement therefore cannot suspend the reader.
pub fn declared_custom_tokenizer_class(directory: &Path) -> Option<String> {
    declared_custom_tokenizer_class_with_open(directory, |path| {
        open_regular_file(path).ok().flatten()
    })
}

/// Read a custom-class declaration with an injected open policy for call-site
/// controls. Production always uses [`open_regular_file`]; the shared metadata
/// tests own the separate stat-to-open replacement-race proof.
fn declared_custom_tokenizer_class_with_open(
    directory: &Path,
    open: impl FnOnce(&Path) -> Option<std::fs::File>,
) -> Option<String> {
    let path = directory.join("tokenizer_config.json");
    let file = open(&path)?;
    let mut bytes = Vec::new();
    file.take(MAX_TOKENIZER_CONFIG_BYTES + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() as u64 > MAX_TOKENIZER_CONFIG_BYTES {
        return None;
    }
    let config: Value = serde_json::from_slice(&bytes).ok()?;
    match config.get("auto_map")?.get("AutoTokenizer")? {
        Value::String(class) => Some(class.clone()),
        Value::Array(classes) => {
            let named: Vec<&str> = classes.iter().filter_map(Value::as_str).collect();
            (!named.is_empty()).then(|| named.join(", "))
        }
        _ => None,
    }
}

/// Warning text for a repository that declares custom tokenizer code, keyed by
/// whether the run requested `trust_remote_code`.
pub fn custom_code_warning(trust_remote_code: bool) -> &'static str {
    if trust_remote_code {
        "tokenizer declares custom tokenizer code; AIPerf's native tokenizer never executes \
         repository code and loads the repository's native tokenizer artifacts instead, so \
         token counts can differ from the custom class; use --use-server-token-count for \
         authoritative token counts"
    } else {
        "tokenizer declares custom tokenizer code and trust_remote_code is false: the Python \
         implementation refuses to load this tokenizer; AIPerf's native tokenizer never \
         executes repository code and loads the repository's native tokenizer artifacts \
         instead, so token counts can differ from the custom class; use \
         --use-server-token-count for authoritative token counts"
    }
}

/// Warn when a resolved tokenizer declares custom Python tokenizer code.
///
/// The Python implementation executes that class when `trust_remote_code` is
/// set and refuses to load it otherwise. The native tokenizer never executes
/// repository code: it loads the repository's native artifacts instead, which
/// can tokenize differently from the custom class. Loading continues (Kimi/
/// DeepSeek-class repositories ship a native tiktoken vocab the native loader
/// reproduces), but the substitution is stated rather than silent.
pub fn warn_on_declared_custom_code(name: &str, directory: &Path, trust_remote_code: bool) {
    let Some(class) = declared_custom_tokenizer_class(directory) else {
        return;
    };
    let message = custom_code_warning(trust_remote_code);
    tracing::warn!(tokenizer = %name, custom_class = %class, trust_remote_code, "{message}");
}

/// Warn when a locally supplied tokenizer directory declares custom Python
/// tokenizer code.
///
/// A local path resolves without any Hub IO, but the substitution is the same
/// one the Hub path warns about: the native tokenizer loads the directory's
/// native artifacts and never executes the declared class, so the counts can
/// differ from the Python implementation. Warning here keeps the "accept with
/// explicit warnings, never silently" guarantee uniform across Hub and local
/// sources. A file path or a built-in encoding is resolved without consulting
/// any `tokenizer_config.json`, so it emits nothing.
pub fn warn_on_local_declared_custom_code(name: &str, trust_remote_code: bool) {
    let path = Path::new(name);
    if path.is_dir() {
        warn_on_declared_custom_code(name, path, trust_remote_code);
    }
}

/// What a distributed controller handed this worker group about its
/// tokenizers, read by the tokenizer resolver when it has no run context.
///
/// The distributed machinery that receives the controller's tokenizer-ready
/// signal and lands its shipped bundles lives in the engine, which sits above
/// this crate. The engine installs one implementation per process with
/// [`set_controller_tokenizer_handoff`] when its distributed hooks register;
/// the resolver reads it through [`controller_tokenizer_handoff`]. A process
/// with nothing installed is not a cross-host worker group, and every lookup
/// answers `None`.
pub trait ControllerTokenizerHandoff: std::fmt::Debug + Send + Sync {
    /// The Hub repository id the controller resolved for tokenizer `name`,
    /// delivered by the cross-host tokenizer-ready signal, or `None` when no
    /// signal named it. The worker group fetches this repository verbatim
    /// instead of re-running alias resolution.
    fn controller_resolved_tokenizer_repository(&self, name: &str) -> Option<String>;

    /// The oracle `name_or_path` decision the controller made for `name`:
    /// `Some(Some(repository))` when it resolved the Hub online, `Some(None)`
    /// when it resolved offline and the directory loads under its own path,
    /// and `None` when no signal carried a decision (a controller that
    /// predates it, or no signal at all).
    fn controller_tokenizer_name_or_path(&self, _name: &str) -> Option<Option<String>> {
        None
    }

    /// The local directory the controller shipped `name`'s resolved
    /// tokenizer files into, or `None` when this worker group landed no
    /// bundle for it.
    fn controller_shipped_tokenizer_directory(&self, name: &str) -> Option<PathBuf>;
}

/// Process-global slot for the installed handoff. The tokenizer resolver
/// implements a fixed-signature trait and is built with no context, so no
/// registry reaches it; the slot is read on every call so a handoff installed
/// after the resolver was built is still seen.
static CONTROLLER_TOKENIZER_HANDOFF: std::sync::OnceLock<
    std::sync::Arc<dyn ControllerTokenizerHandoff>,
> = std::sync::OnceLock::new();

/// Install the process-wide handoff. Called only from the engine's real
/// distributed-hooks installation, never from per-test registries. A second
/// call is a silent no-op, matching the hooks slot it is installed beside.
pub fn set_controller_tokenizer_handoff(handoff: std::sync::Arc<dyn ControllerTokenizerHandoff>) {
    let _ = CONTROLLER_TOKENIZER_HANDOFF.set(handoff);
}

/// The installed handoff, or `None` when this process is not a worker group
/// a distributed controller launched.
pub fn controller_tokenizer_handoff() -> Option<std::sync::Arc<dyn ControllerTokenizerHandoff>> {
    CONTROLLER_TOKENIZER_HANDOFF.get().cloned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(id: &str, downloads: u64) -> AliasCandidate {
        AliasCandidate {
            id: id.to_owned(),
            downloads,
        }
    }

    #[test]
    fn exact_case_insensitive_match_wins_over_more_downloaded_suffix() {
        let candidates = [
            candidate("other/Model", 900),
            candidate("MODEL", 1),
            candidate("org/model", 1000),
        ];
        assert_eq!(
            select_alias("model", &candidates),
            AliasOutcome::Resolved("MODEL".into())
        );
    }

    #[test]
    fn most_downloaded_suffix_match_is_selected() {
        let candidates = [
            candidate("small/Llama-3.1-8B-Instruct", 10),
            candidate("meta-llama/Llama-3.1-8B-Instruct", 5000),
            candidate("meta-llama/Llama-3.1-8B-Instruct-FP8", 9000),
        ];
        assert_eq!(
            select_alias("llama-3.1-8b-instruct", &candidates),
            AliasOutcome::Resolved("meta-llama/Llama-3.1-8B-Instruct".into())
        );
    }

    #[test]
    fn suffix_ties_keep_hub_order() {
        let candidates = [candidate("a/model", 7), candidate("b/model", 7)];
        assert_eq!(
            select_alias("model", &candidates),
            AliasOutcome::Resolved("a/model".into())
        );
    }

    #[test]
    fn no_exact_or_suffix_match_is_ambiguous_ranked_by_downloads() {
        let candidates = (0..7)
            .map(|index| candidate(&format!("org/llama-variant-{index}"), index))
            .collect::<Vec<_>>();
        let AliasOutcome::Ambiguous(suggestions) = select_alias("llama", &candidates) else {
            panic!("expected ambiguity");
        };
        assert_eq!(suggestions.len(), 5);
        assert_eq!(suggestions[0], ("org/llama-variant-6".into(), 6));
        let message = ambiguous_tokenizer_error("llama", &suggestions).to_string();
        assert_eq!(
            message,
            "'llama' is ambiguous. Did you mean: org/llama-variant-6, org/llama-variant-5, \
             org/llama-variant-4?"
        );
    }

    #[test]
    fn empty_search_keeps_the_name() {
        assert_eq!(select_alias("x", &[]), AliasOutcome::Keep);
    }

    #[test]
    fn search_response_drops_malformed_ids_and_defaults_downloads() {
        let body = br#"[{"id":"org/good","downloads":3},{"modelId":"org/no-download-count"},
            {"id":"../escape"},{"id":"bad id"},{"id":7},{"nope":true}]"#;
        assert_eq!(
            parse_search_response(body).unwrap(),
            vec![
                candidate("org/good", 3),
                candidate("org/no-download-count", 0)
            ]
        );
        assert!(parse_search_response(br#"{"error":"x"}"#).is_err());
    }

    #[test]
    fn hf_cache_alias_lookup_is_case_insensitive_and_unique() {
        let cache = tempfile::tempdir().unwrap();
        std::fs::create_dir(cache.path().join("models--openai-community--GPT2")).unwrap();
        std::fs::create_dir(cache.path().join("datasets--x--gpt2")).unwrap();
        assert_eq!(
            find_hf_cache_aliases(cache.path(), "gpt2"),
            vec!["openai-community/GPT2".to_owned()]
        );
        assert!(is_hf_cached(cache.path(), "gpt2"));
        assert_eq!(
            offline_candidates(Some(cache.path()), "gpt2"),
            ["gpt2", "openai-community/GPT2"]
        );
        assert_eq!(
            offline_candidates(Some(cache.path()), "org/gpt2"),
            ["org/gpt2"]
        );
        std::fs::create_dir(cache.path().join("models--other--gpt2")).unwrap();
        assert!(!is_hf_cached(cache.path(), "gpt2"));
        assert_eq!(offline_candidates(Some(cache.path()), "gpt2"), ["gpt2"]);
        assert_eq!(offline_candidates(None, "gpt2"), ["gpt2"]);
    }

    #[test]
    fn sibling_paths_cannot_escape_the_cache() {
        assert_eq!(
            safe_sibling_path("additional_chat_templates/tool.jinja"),
            Some(PathBuf::from("additional_chat_templates/tool.jinja"))
        );
        for hostile in [
            "",
            "/etc/passwd",
            "../x",
            "a/../../x",
            "./x",
            "a//b",
            "a\\b",
            "a\u{0}b",
        ] {
            assert_eq!(safe_sibling_path(hostile), None, "{hostile:?}");
        }
    }

    #[test]
    fn custom_code_warning_states_python_refusal_only_without_trust_remote_code() {
        assert!(custom_code_warning(false).contains("Python implementation refuses"));
        assert!(!custom_code_warning(true).contains("refuses"));
        for trust_remote_code in [false, true] {
            assert!(
                custom_code_warning(trust_remote_code).contains("declares custom tokenizer code")
            );
            assert!(custom_code_warning(trust_remote_code).contains("--use-server-token-count"));
        }
    }

    #[test]
    fn custom_tokenizer_class_is_read_from_auto_map() {
        let directory = tempfile::tempdir().unwrap();
        assert_eq!(declared_custom_tokenizer_class(directory.path()), None);
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            br#"{"auto_map":{"AutoTokenizer":["tokenization_kimi.TikTokenTokenizer",null]}}"#,
        )
        .unwrap();
        assert_eq!(
            declared_custom_tokenizer_class(directory.path()).as_deref(),
            Some("tokenization_kimi.TikTokenTokenizer")
        );
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            br#"{"auto_map":{"AutoConfig":"x.Y"}}"#,
        )
        .unwrap();
        assert_eq!(declared_custom_tokenizer_class(directory.path()), None);
    }

    /// Create a named pipe at `path` so a test can prove the reader never opens
    /// it: opening a FIFO for reading blocks until a writer appears.
    #[cfg(unix)]
    fn make_fifo(path: &Path) {
        use std::os::unix::ffi::OsStrExt;
        let c_path = std::ffi::CString::new(path.as_os_str().as_bytes())
            .expect("a tempdir path contains no interior NUL");
        // SAFETY: `c_path` is a valid NUL-terminated path and the mode is a
        // literal permission mask; `mkfifo` neither reads nor writes the
        // pointed-to bytes.
        let created = unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) };
        assert_eq!(
            created,
            0,
            "mkfifo({}) failed: {}",
            path.display(),
            std::io::Error::last_os_error()
        );
    }

    /// A FIFO must be refused without blocking. The call runs on a worker
    /// thread so a regression fails the test instead of hanging the suite.
    #[cfg(unix)]
    #[test]
    fn fifo_tokenizer_config_is_refused_without_blocking() {
        let directory = tempfile::tempdir().unwrap();
        make_fifo(&directory.path().join("tokenizer_config.json"));
        let (sender, receiver) = std::sync::mpsc::channel();
        let path = directory.path().to_path_buf();
        std::thread::spawn(move || {
            let _ = sender.send(declared_custom_tokenizer_class(&path));
        });
        let outcome = receiver.recv_timeout(std::time::Duration::from_secs(10));
        assert!(
            matches!(outcome, Ok(None)),
            "a FIFO tokenizer_config.json must be refused without opening it; got {outcome:?}"
        );
    }

    /// Replacing a valid config with a FIFO before this custom open proves the
    /// call site uses the shared nonblocking open policy. The genuine
    /// stat-to-open replacement race is covered by metadata's own regression.
    #[cfg(unix)]
    #[test]
    fn custom_open_policy_rejects_fifo() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            br#"{"auto_map":{"AutoTokenizer":"tokenization_kimi.TikTokenTokenizer"}}"#,
        )
        .unwrap();
        let (sender, receiver) = std::sync::mpsc::channel();
        let path = directory.path().to_path_buf();
        std::thread::spawn(move || {
            let outcome = declared_custom_tokenizer_class_with_open(&path, |candidate| {
                std::fs::remove_file(candidate).unwrap();
                make_fifo(candidate);
                open_regular_file(candidate).ok().flatten()
            });
            let _ = sender.send(outcome);
        });
        let outcome = receiver.recv_timeout(std::time::Duration::from_secs(10));
        assert!(
            matches!(outcome, Ok(None)),
            "a regular-file-to-FIFO replacement must not block: {outcome:?}"
        );
    }

    /// Hugging Face hub snapshots store every file as a symlink into `blobs/`,
    /// so the stat must follow symlinks or every cache-resolved repository
    /// loses its custom-code warning.
    #[cfg(unix)]
    #[test]
    fn symlinked_tokenizer_config_is_followed() {
        let root = tempfile::tempdir().unwrap();
        let blobs = root.path().join("blobs");
        let snapshot = root.path().join("snapshots").join("0123456789abcdef");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::create_dir_all(&snapshot).unwrap();
        let blob = blobs.join("h1");
        std::fs::write(
            &blob,
            br#"{"auto_map":{"AutoTokenizer":"tokenization_kimi.TikTokenTokenizer"}}"#,
        )
        .unwrap();
        std::os::unix::fs::symlink(&blob, snapshot.join("tokenizer_config.json")).unwrap();
        assert_eq!(
            declared_custom_tokenizer_class(&snapshot).as_deref(),
            Some("tokenization_kimi.TikTokenTokenizer")
        );
    }

    #[test]
    fn local_custom_code_warning_only_applies_to_directories() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            br#"{"auto_map":{"AutoTokenizer":"tokenization_kimi.TikTokenTokenizer"}}"#,
        )
        .unwrap();
        let name = directory.path().to_str().unwrap();
        let (_, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            warn_on_local_declared_custom_code(name, true)
        });
        assert!(logs.contains("declares custom tokenizer code"), "{logs}");
        assert!(logs.contains("TikTokenTokenizer"), "{logs}");

        // A built-in encoding name and a plain file are resolved without
        // consulting any `tokenizer_config.json`, so they emit nothing.
        let file = directory.path().join("tokenizer.json");
        std::fs::write(&file, b"{}").unwrap();
        for silent in ["cl100k_base", file.to_str().unwrap()] {
            let (_, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
                warn_on_local_declared_custom_code(silent, true)
            });
            assert!(logs.is_empty(), "{silent}: {logs}");
        }
    }
}
