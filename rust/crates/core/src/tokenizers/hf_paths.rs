// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hugging Face cache-path policy, available without the download feature.
//!
//! The hosted seam resolves tokenizer identities and cache locations without
//! any network capability, so this path and environment policy is compiled
//! unconditionally. The download client stays behind `hub-download`.

use std::path::{Path, PathBuf};

use super::is_hugging_face_repository_id;
use crate::model::exchange::TokenizerError;
use crate::model::exchange::TokenizerResult;

/// The Hugging Face hub cache directory, resolved like `huggingface_hub`'s
/// `HF_HUB_CACHE` constant: `HF_HUB_CACHE`, else `HUGGINGFACE_HUB_CACHE`, else
/// `HF_HOME/hub`, else `$XDG_CACHE_HOME/huggingface/hub`, else
/// `$HOME/.cache/huggingface/hub`.
///
/// The single cache-location policy for the `hf-hub` client, cache-alias lookup,
/// and offline snapshot resolution, so all three read the same directory.
pub fn hugging_face_hub_cache() -> Option<PathBuf> {
    let non_empty =
        |name: &'static str| crate::env::read_raw_os(name).filter(|value| !value.is_empty());
    if let Some(cache) = non_empty("HF_HUB_CACHE").or_else(|| non_empty("HUGGINGFACE_HUB_CACHE")) {
        return Some(PathBuf::from(cache));
    }
    if let Some(home) = non_empty("HF_HOME") {
        return Some(PathBuf::from(home).join("hub"));
    }
    let cache_root = non_empty("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| non_empty("HOME").map(|home| PathBuf::from(home).join(".cache")))?;
    Some(cache_root.join("huggingface").join("hub"))
}

/// Native Hugging Face offline mode accepts only trimmed, case-insensitive
/// true spellings shared by the tokenizer and dataset acquisition gates.
/// False, zero, off, and unrelated non-empty values leave acquisition online.
pub fn hugging_face_offline() -> bool {
    ["HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"]
        .into_iter()
        .any(crate::env::offline_flag_enabled)
}

/// The cached snapshot directory for `repository` at `revision` in the hub
/// cache, without any network access (Python's
/// `snapshot_download(local_files_only=True)`).
///
/// `revision` is a named ref (`refs/<revision>` holds the commit) or a commit
/// hash. A ref file is read with a bounded size and its commit must be hex.
pub fn offline_snapshot_directory(repository: &str, revision: &str) -> TokenizerResult<PathBuf> {
    let cache = hugging_face_hub_cache().ok_or_else(|| {
        TokenizerError::Load("no Hugging Face cache directory is configured".into())
    })?;
    snapshot_in_cache(
        &cache,
        repository,
        revision,
        SnapshotRevisionPolicy::RefFirst,
    )
}

/// The cached snapshot directory for `repository` at `revision` in an explicit
/// hub cache, with no network access.
///
/// Full 40-hex commit revisions select `snapshots/<revision>` directly, even if
/// a same-named ref exists. Other revisions follow `refs/<revision>` as in
/// [`offline_snapshot_directory`], without reading the process environment.
pub fn offline_snapshot_in_cache(
    cache: &Path,
    repository: &str,
    revision: &str,
) -> TokenizerResult<PathBuf> {
    snapshot_in_cache(
        cache,
        repository,
        revision,
        SnapshotRevisionPolicy::ExactCommit,
    )
}

#[derive(Clone, Copy)]
pub(crate) enum SnapshotRevisionPolicy {
    RefFirst,
    ExactCommit,
}

pub(crate) fn snapshot_in_cache(
    cache: &Path,
    repository: &str,
    revision: &str,
    policy: SnapshotRevisionPolicy,
) -> TokenizerResult<PathBuf> {
    let not_cached = || {
        TokenizerError::Load(format!(
            "Tokenizer {repository:?} (revision {revision:?}) is not present in the Hugging Face \
             cache. Run online once to populate the cache, or unset \
             HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE."
        ))
    };
    validate_repository_id(repository)?;
    if !is_hugging_face_repository_id(revision) || revision.contains('/') {
        return Err(not_cached());
    }
    let model = cache.join(format!("models--{}", repository.replace('/', "--")));
    let is_exact_commit = matches!(policy, SnapshotRevisionPolicy::ExactCommit)
        && revision.len() == 40
        && revision.bytes().all(|byte| byte.is_ascii_hexdigit());
    let commit = if is_exact_commit {
        revision.to_owned()
    } else {
        let ref_path = model.join("refs").join(revision);
        // The shared reader opens without blocking where supported, then
        // revalidates the descriptor. A non-regular or replaced entry is
        // treated exactly like an unreadable one.
        let ref_file = super::metadata::open_regular_file(&ref_path).ok().flatten();
        match ref_file {
            Some(file) => {
                use std::io::Read;
                let mut commit = String::new();
                file.take(128)
                    .read_to_string(&mut commit)
                    .map_err(|_| not_cached())?;
                let commit = commit.trim().to_owned();
                if commit.is_empty() || !commit.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                    return Err(not_cached());
                }
                commit
            }
            None => revision.to_owned(),
        }
    };
    let snapshot = model.join("snapshots").join(commit);
    if snapshot.is_dir() {
        Ok(snapshot)
    } else {
        Err(not_cached())
    }
}

/// Whether `name` names a local tokenizer path rather than a Hugging Face
/// repository id.
///
/// Mirrors the pinned oracle's `_is_local_path` (`tokenizer.py`), which alias
/// resolution and offline snapshot resolution share so both treat the same
/// names as local.
/// A name is local when it has a filesystem root, when it starts with a
/// literal `./` or `../` (forward slash only), or when it is an existing
/// directory — transformers loads any existing directory before consulting
/// the Hub, so a bare `tok` or `models/tok` in the CWD resolves the same way
/// in the parent and the offline workers.
///
/// The root test is `has_root()` (Python `Path.anchor`'s root half) plus a
/// `Component::Prefix`, which exists only on Windows and covers drive and UNC
/// prefixes (Python `Path.anchor`'s drive half). Do not add a cross-platform
/// drive-letter rule: on POSIX the oracle treats `C:/models/x` as a repository
/// id, because `PurePosixPath("C:/models/x").anchor` is empty.
pub fn is_local_tokenizer_path(name: &str) -> bool {
    let path = Path::new(name);
    path.has_root()
        || path
            .components()
            .next()
            .is_some_and(|component| matches!(component, std::path::Component::Prefix(_)))
        || name.starts_with("./")
        || name.starts_with("../")
        || path.is_dir()
}

/// Repository files that are never tokenizer artifacts.
const IGNORED: [&str; 5] = [
    ".gitattributes",
    "LICENSE",
    "LICENSE.txt",
    "README.md",
    "USE_POLICY.md",
];

fn is_weight_file(filename: &str) -> bool {
    filename.ends_with(".bin")
        || filename.ends_with(".safetensors")
        || filename.ends_with(".h5")
        || filename.ends_with(".msgpack")
        || filename.ends_with(".ckpt.index")
}

fn is_image(filename: &str) -> bool {
    let lower = filename.to_lowercase();
    lower.ends_with(".png") || lower.ends_with(".jpg") || lower.ends_with(".jpeg")
}

fn is_chat_template_file(filename: &str) -> bool {
    filename.ends_with(".jinja") || filename == "chat_template.json"
}

fn is_tokenizer_file(filename: &str) -> bool {
    filename.ends_with("tokenizer.json")
        || filename.ends_with("tokenizer_config.json")
        || filename.ends_with("special_tokens_map.json")
        || filename.ends_with("vocab.json")
        || filename.ends_with("merges.txt")
        || filename.ends_with(".model")
        || filename.ends_with(".tiktoken")
        || is_chat_template_file(filename)
}

/// Select tokenizer artifacts from a repository revision's sibling listing.
///
/// The single artifact predicate shared by every acquisition backend (the
/// `hf-hub` `main` path and the runtime's pinned-revision HTTP resolver), so one
/// revision yields the same local artifact set whichever backend fetched it.
/// It is a pure name predicate and compiles without the download feature: a
/// consumer that only classifies a listing (the pinned-revision resolver in
/// `workloads`, the engine's artifact shipping) needs no network capability.
pub fn is_downloadable_tokenizer_file(filename: &str) -> bool {
    !IGNORED.contains(&filename)
        && !is_image(filename)
        && !is_weight_file(filename)
        && is_tokenizer_file(filename)
}

/// [`is_hugging_face_repository_id`] as a load error naming the id.
pub(crate) fn validate_repository_id(repository: &str) -> TokenizerResult<()> {
    if is_hugging_face_repository_id(repository) {
        Ok(())
    } else {
        Err(TokenizerError::Load(format!(
            "invalid Hugging Face repository id {repository:?}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_tokenizer_files() {
        assert!(is_tokenizer_file("tokenizer.json"));
        assert!(is_tokenizer_file("tokenizer_config.json"));
        assert!(is_tokenizer_file("special_tokens_map.json"));
        assert!(is_tokenizer_file("vocab.json"));
        assert!(is_tokenizer_file("merges.txt"));
        assert!(is_tokenizer_file("spiece.model"));
        assert!(is_tokenizer_file("chat_template.jinja"));
        assert!(!is_tokenizer_file("model.bin"));
        assert!(!is_tokenizer_file("README.md"));
    }

    #[test]
    fn recognizes_chat_template_files() {
        assert!(is_chat_template_file("chat_template.jinja"));
        assert!(is_chat_template_file("chat_template.json"));
        assert!(!is_chat_template_file("tokenizer.json"));
        assert!(!is_chat_template_file("README.md"));
    }

    #[test]
    fn recognizes_weight_files() {
        assert!(is_weight_file("model.bin"));
        assert!(is_weight_file("model.safetensors"));
        assert!(is_weight_file("pytorch_model.bin"));
        assert!(!is_weight_file("tokenizer.json"));
        assert!(!is_weight_file("config.json"));
    }

    // The download filter must never pull a weight/image/ignored file, even one
    // wearing a tokenizer-ish name (`tokenizer.safetensors`).
    #[test]
    fn downloadable_filter_excludes_weights_images_and_ignored() {
        assert!(is_downloadable_tokenizer_file("tokenizer.json"));
        assert!(is_downloadable_tokenizer_file("tokenizer_config.json"));
        assert!(is_downloadable_tokenizer_file("chat_template.jinja"));

        assert!(!is_downloadable_tokenizer_file("tokenizer.safetensors"));
        assert!(!is_downloadable_tokenizer_file("model.safetensors"));
        assert!(!is_downloadable_tokenizer_file("pytorch_model.bin"));
        assert!(!is_downloadable_tokenizer_file(".gitattributes"));
        assert!(!is_downloadable_tokenizer_file("README.md"));
        assert!(!is_downloadable_tokenizer_file("preview.png"));
        assert!(!is_downloadable_tokenizer_file(""));
        assert!(!is_downloadable_tokenizer_file("TOKENIZER.JSON"));
    }

    // The classifier matches by suffix and admits sub-paths; it is not a
    // path-traversal defense (the hub never serves such siblings, hf-hub owns
    // cache-path safety, and `validate_repository_id` guards the id itself).
    #[test]
    fn classifier_is_suffix_based_not_a_path_guard() {
        assert!(is_tokenizer_file("onnx/tokenizer.json"));
        assert!(is_tokenizer_file("../tokenizer.json"));
        assert!(is_tokenizer_file("evil_tokenizer.json"));
    }
}
