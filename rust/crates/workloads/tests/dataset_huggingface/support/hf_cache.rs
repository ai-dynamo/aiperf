// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Controlled HF environment and native cache-layout fixtures.

/// Every variable the offline gate, the hf-hub cache resolution, the token
/// resolution, or the online revalidation consults, so an isolated test starts
/// from a known-clean slate regardless of the ambient environment.
///
/// Tests build their child-isolation clear-set from this list; it is the one
/// place that enumerates the HF environment cluster.
pub(crate) const HF_ENV_VARS: [&str; 16] = [
    // Not an HF variable, but the child inherits the parent's live environment
    // (`ran_in_child` spawns `current_exe()`), and sibling fetch tests set this
    // process-globally. A child that inherits `br` fails the dataset decoder's
    // validation, so it belongs in the clear-set for the same reason the HF
    // cluster does.
    "AIPERF_DATASET_ACCEPT_ENCODING",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "HF_HOME",
    // hf-hub 0.5.0 `Cache::from_env()` — the cache both the dataset download
    // and the offline cache check resolve — reads only `HF_HOME`, falling back
    // to `dirs::home_dir()` when it is unset (`lib.rs:42-51`); it never reads
    // these two. They are cleared because aiperf's own
    // `hugging_face_hub_cache()` reads them ahead of `HF_HOME`
    // (`core` tokenizer HF paths) for tokenizer and
    // offline-snapshot lookup.
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "HF_ENDPOINT",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HF_TOKEN_PATH",
    // `token_file_path()` falls back to `$XDG_CACHE_HOME/huggingface/token`
    // and then `~/.cache/huggingface/token`
    // (`core` HF credentials), so an ambient cache root
    // or home directory can hand a test a real `hf auth login` credential even
    // when every token variable is clear. `HOME` is also the fallback hf-hub
    // uses for its cache when `HF_HOME` is unset.
    "XDG_CACHE_HOME",
    "HOME",
    // The Windows home sources `home_directory()` reads instead of `HOME`
    // (`core` HF credentials); `HOME` alone leaves the
    // same credential path open on the Windows targets.
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "HF_HUB_ETAG_TIMEOUT",
];

/// Clear every HF variable, set `vars`, run `f`, then clear again.
///
/// `std::env` is process-global and mutation is `unsafe` under edition 2024,
/// so every caller must already run in an exact-filtered child
/// (`aiperf_test_support::isolation::ran_in_child`). A per-module mutex cannot
/// make this safe: production readers take no such lock, so one module's
/// mutation window is visible to every other module's test.
pub(crate) fn with_hf_env<T>(vars: &[(&str, &str)], f: impl FnOnce() -> T) -> T {
    // SAFETY: the caller guarantees this runs in an isolated child with no
    // other test thread reading or writing the environment.
    unsafe {
        for var in HF_ENV_VARS {
            std::env::remove_var(var);
        }
        for (key, value) in vars {
            std::env::set_var(key, value);
        }
    }
    let out = f();
    // SAFETY: same isolated child as the setup above.
    unsafe {
        for var in HF_ENV_VARS {
            std::env::remove_var(var);
        }
    }
    out
}

/// Write the cache layout a completed branch-name download leaves:
/// `refs/<branch>` naming the commit and the file under
/// `snapshots/<commit>/` (hf-hub 0.5.0 `create_ref` + pointer write).
pub(crate) fn warm_branch_cache(
    home: &std::path::Path,
    dataset: &str,
    branch: &str,
    commit: &str,
    path: &str,
    body: &[u8],
) {
    warm_branch_cache_at_endpoint(
        home,
        "https://huggingface.co",
        dataset,
        branch,
        commit,
        path,
        body,
    );
}

/// Write a warm branch cache for one explicit Hub authority.
pub(crate) fn warm_branch_cache_at_endpoint(
    home: &std::path::Path,
    endpoint: &str,
    dataset: &str,
    branch: &str,
    commit: &str,
    path: &str,
    body: &[u8],
) {
    let repo_dir = aiperf_workloads::dataset::huggingface::hf_hub_cache_path_for_endpoint(
        &home.join("hub"),
        endpoint,
    )
    .join(format!("datasets--{}", dataset.replace('/', "--")));
    std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
    std::fs::write(repo_dir.join("refs").join(branch), commit).unwrap();
    let snapshot_file = repo_dir.join("snapshots").join(commit).join(path);
    std::fs::create_dir_all(snapshot_file.parent().unwrap()).unwrap();
    std::fs::write(&snapshot_file, body).unwrap();
}

pub(crate) const OLD_COMMIT: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
pub(crate) const NEW_COMMIT: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
