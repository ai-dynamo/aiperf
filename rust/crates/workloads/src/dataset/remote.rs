// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Remote published-trace references and their `aiperf.json` manifest.
//!
//! `--input-file` accepts a Hugging Face, S3, or HTTPS reference as well as a
//! local path. [`resolve_input_file`] checks access, pins the exact version,
//! downloads the data into a local cache, and returns the local path the
//! dataset loaders read, so a published trace replays exactly as the same file
//! on disk would.
//!
//! A reference that names a repo, folder, or prefix must carry an
//! [`aiperf.json`](manifest::ROOT_MANIFEST_NAME) at its root naming the data
//! file and its loader; a single file may carry a
//! [`<file>.aiperf.json`](manifest::SIDECAR_SUFFIX) sidecar supplying the same
//! defaults. S3 objects are pinned by version ID or ETag; manifest prefixes are
//! pinned by their manifest bytes and sorted key/ETag listing.
//!
//! [`sniff`] is the pure, always-compiled probe that decides from a leading
//! byte range whether the remote trace's first record carries timestamps, so
//! fixed-schedule auto-promotion does not have to wait for the whole download.
//! The resolver below (`remote-datasets` feature) owns transport and cache
//! resolution.

pub mod sniff;

pub mod inspection;
pub mod kubernetes;
pub mod startup;

pub mod error;
pub mod manifest;
pub mod refs;
#[cfg(feature = "remote-datasets")]
pub mod resolve;
#[cfg(feature = "remote-datasets")]
mod s3;

pub use error::RemoteError;
pub use error::RemoteErrorKind;
pub use error::RemoteStage;
pub use manifest::Manifest;
pub use manifest::ManifestKind;
pub use refs::RemoteRef;
pub use refs::ResolvedFile;
pub use refs::Scheme;
pub use refs::is_remote_ref;
#[cfg(feature = "remote-datasets")]
pub use resolve::ResolveConstraints;
#[cfg(feature = "remote-datasets")]
pub use resolve::ResolvedInput;
#[cfg(feature = "remote-datasets")]
pub use resolve::resolve_input_file;
#[cfg(feature = "remote-datasets")]
pub use resolve::resolve_input_file_with_constraints;
#[cfg(feature = "remote-datasets")]
pub use resolve::resolve_with_fetcher;
#[cfg(feature = "remote-datasets")]
pub use resolve::resolve_with_fetcher_and_constraints;

pub(crate) const REMOTE_OFFLINE_ENV: &str = "AIPERF_DATASET_REMOTE_OFFLINE";

/// Whether the remote-reference resolver must serve only verified local state.
///
/// The remote-reference contract intentionally consults only its own switch and
/// `HF_HUB_OFFLINE`; `TRANSFORMERS_OFFLINE` belongs to tokenizer and Hugging
/// Face dataset acquisition, not this separate resolver. Both consulted
/// switches use the shared native value semantics.
pub(crate) fn remote_offline_requested() -> bool {
    [REMOTE_OFFLINE_ENV, "HF_HUB_OFFLINE"]
        .into_iter()
        .any(aiperf_core::env::offline_flag_enabled)
}

#[cfg(test)]
mod tests {
    use aiperf_test_support::env_guard::EnvVarRestore;

    use super::{REMOTE_OFFLINE_ENV, remote_offline_requested};

    #[test]
    fn remote_offline_environment_uses_shared_value_semantics() {
        let cleared = [
            (REMOTE_OFFLINE_ENV, None),
            ("HF_HUB_OFFLINE", None),
            ("TRANSFORMERS_OFFLINE", None),
        ];
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::remote_offline_environment_uses_shared_value_semantics"
            ),
            &cleared,
        ) {
            return;
        }
        for variable in [REMOTE_OFFLINE_ENV, "HF_HUB_OFFLINE"] {
            for (value, expected) in [
                ("1", true),
                ("ON", true),
                ("yes", true),
                ("TRUE", true),
                (" true ", true),
                ("0", false),
                ("false", false),
                ("off", false),
                ("unrelated", false),
                ("", false),
                ("no", false),
                (" \t\n ", false),
            ] {
                let _offline = EnvVarRestore::set(variable, value);
                assert_eq!(remote_offline_requested(), expected, "{variable}={value:?}");
            }
        }

        // Remote-reference offline mode honors only its own switch and HF_HUB_OFFLINE.
        let transformers = EnvVarRestore::set("TRANSFORMERS_OFFLINE", "1");
        assert!(!remote_offline_requested());
        drop(transformers);

        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt as _;

            let _offline =
                EnvVarRestore::set(REMOTE_OFFLINE_ENV, std::ffi::OsString::from_vec(vec![0xff]));
            assert!(!remote_offline_requested());
        }
    }
}
