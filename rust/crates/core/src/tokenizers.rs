// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native Hugging Face / tiktoken / server-side tokenizer implementations.
//!
//! The [`TextTokenizer`](crate::model::exchange::TextTokenizer) seam, its error
//! type and the preparation-count reuse table live in `crate::model::exchange`;
//! this module provides the concrete implementations. The local tokenizers
//! (tiktoken, Hugging Face, server-side) are always compiled; hub download sits
//! behind the `hub-download` feature.

#[cfg(test)]
mod preparation_counts_tests;
mod scaffold;
pub mod tokenize_pool;

/// Turn reassembled token bytes into text, replacing ill-formed UTF-8 with
/// U+FFFD exactly as `String::from_utf8_lossy(..).into_owned()` does.
///
/// The decode paths that rebuild text from per-id bytes (byte-level BPE, the
/// native tiktoken decoder) call this on every decoded window, including each
/// iteration of the corpus exact-length repair loop. Taking the buffer by value
/// keeps the valid-UTF-8 fast path allocation-free: `from_utf8` reuses the
/// buffer the caller already grew, where the lossy form validated, then
/// allocated a second copy for `into_owned`. Both forms emit identical bytes,
/// and the error arm is the lossy conversion of the same bytes.
fn lossy_string(bytes: Vec<u8>) -> String {
    match String::from_utf8(bytes) {
        Ok(text) => text,
        Err(error) => String::from_utf8_lossy(error.as_bytes()).into_owned(),
    }
}

// Test scaffold helpers — available unconditionally so cross-crate tests
// (aiperf-workloads, aiperf-engine) can use them without gating on
// #[cfg(test)] in the consuming crate.
pub use scaffold::{NoDecodeTokenizer, RequestPathTripwireTokenizer, ScalarOnlyTokenizer};

mod encoding_cache;
mod huggingface_encoding_cache;
mod tiktoken;
mod tiktoken_fast;
pub use tiktoken::{
    NativeTiktokenTokenizer, TiktokenEncoding, TiktokenTokenizer, find_tiktoken_model_file,
};

mod alphabet_inputs;
mod chat_template;
mod class_pipeline;
pub use class_pipeline::ClassPipeline;
mod decode_cleanup;
mod huggingface;
pub mod metadata;
pub use alphabet_inputs::{
    ALPHABET_METADATA_FILES, AlphabetAddedToken, AlphabetMetadataFile, TokenAlphabetInputs,
    load_token_alphabet_inputs,
};
pub use huggingface::HuggingFaceTokenizer;

mod server;
pub use server::ServerTokenizer;

/// Cache-path, local-id and tokenizer-artifact policy, compiled without the
/// download feature: the hosted seam resolves tokenizer identities and cache
/// locations with no network capability, and a consumer that only classifies a
/// repository listing needs no downloader.
mod hf_paths;
pub use hf_paths::{
    hugging_face_hub_cache, hugging_face_offline, is_downloadable_tokenizer_file,
    is_local_tokenizer_path, offline_snapshot_directory, offline_snapshot_in_cache,
};
#[cfg(feature = "hub-download")]
mod hf_hub;
#[cfg(feature = "hub-download")]
pub use hf_hub::{download_hugging_face_tokenizer, download_with_lock_parameterized};
/// Whether an authored id names a Hugging Face repository.
///
/// A pure string predicate: it never touches the network, so consumers that
/// only validate an authored id do not need the download feature.
pub fn is_hugging_face_repository_id(repository: &str) -> bool {
    !repository.is_empty()
        && !repository
            .chars()
            .any(|c| c.is_whitespace() || c.is_control() || c == '\\')
        && repository
            .split('/')
            .all(|segment| !segment.is_empty() && segment != "." && segment != "..")
}
