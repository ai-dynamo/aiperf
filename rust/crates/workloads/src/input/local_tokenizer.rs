// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Time-free tokenizer acquisition from built-in encodings and local files.

use std::path::Path;
use std::sync::Arc;

use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::protocol::protocol_dto::TokenizerSpec;
use aiperf_core::tokenizers::{
    HuggingFaceTokenizer, NativeTiktokenTokenizer, TiktokenEncoding, TiktokenTokenizer,
    find_tiktoken_model_file,
};

/// Failure to resolve a tokenizer without network access.
#[derive(Debug, thiserror::Error)]
pub enum LocalTokenizerError {
    /// The supplied name is neither a built-in encoding nor a local tokenizer path.
    #[error("unsupported local tokenizer {spec:?}")]
    Unsupported {
        /// Authored tokenizer name that cannot be resolved locally.
        spec: String,
    },
    /// A local tokenizer path existed but could not be loaded.
    #[error("failed to load local tokenizer {spec:?}: {source}")]
    Load {
        /// Authored local tokenizer path.
        spec: String,
        /// Underlying local parse, read, or decode error.
        #[source]
        source: anyhow::Error,
    },
}

/// Load a tokenizer without network access or diagnostic clock reads.
///
/// Built-in resolution precedes filesystem handling, so a same-named local
/// directory cannot shadow an exact encoding or the `builtin` sentinel. Other
/// names resolve as directories through `tokenizer.json`, native tiktoken model
/// files, then the Hugging Face directory loader.
pub fn load_local_tokenizer_unmeasured(
    spec: Option<&str>,
) -> Result<Arc<dyn TextTokenizer>, LocalTokenizerError> {
    load_local_tokenizer_unmeasured_with_name_or_path(spec, None)
}

/// Load a lowered tokenizer's run-default binding without diagnostic timing.
///
/// The local source is [`TokenizerSpec::name`], while the Hugging Face class
/// selection uses the oracle repository identity retained in `name_or_path`.
pub fn load_spec_tokenizer_unmeasured(
    spec: &TokenizerSpec,
) -> Result<Arc<dyn TextTokenizer>, LocalTokenizerError> {
    load_local_tokenizer_unmeasured_with_name_or_path(
        Some(&spec.name),
        spec.identity.name_or_path.as_deref(),
    )
}

/// Load a local tokenizer under an explicit oracle `name_or_path` identity.
///
/// Online Hub snapshots use their repository ID rather than their local
/// directory for Hugging Face tokenizer-class selection. `None` preserves the
/// source string, which is the oracle behavior for local and offline inputs.
/// Built-in encodings and native tiktoken directories ignore the identity.
pub fn load_local_tokenizer_unmeasured_with_name_or_path(
    spec: Option<&str>,
    name_or_path: Option<&str>,
) -> Result<Arc<dyn TextTokenizer>, LocalTokenizerError> {
    let spec = spec.unwrap_or("builtin");
    let name_or_path = name_or_path.unwrap_or(spec);
    if let Ok(encoding) = spec.parse::<TiktokenEncoding>() {
        return Ok(Arc::new(TiktokenTokenizer::new(encoding)) as Arc<dyn TextTokenizer>);
    }
    let path = Path::new(spec);
    if path.is_dir() {
        if path.join("tokenizer.json").is_file() {
            return HuggingFaceTokenizer::from_directory_with_name_or_path(path, name_or_path)
                .map(|tokenizer| Arc::new(tokenizer) as Arc<dyn TextTokenizer>)
                .map_err(|source| local_load_error(spec, source));
        }
        if find_tiktoken_model_file(path)
            .map_err(|source| local_load_error(spec, source))?
            .is_some()
        {
            return NativeTiktokenTokenizer::from_directory(path)
                .map(|tokenizer| Arc::new(tokenizer) as Arc<dyn TextTokenizer>)
                .map_err(|source| local_load_error(spec, source));
        }
        return HuggingFaceTokenizer::from_directory_with_name_or_path(path, name_or_path)
            .map(|tokenizer| Arc::new(tokenizer) as Arc<dyn TextTokenizer>)
            .map_err(|source| local_load_error(spec, source));
    }
    // A local source must be a directory; a bare tokenizer file is not accepted.
    if aiperf_core::tokenizers::is_local_tokenizer_path(spec) {
        return Err(local_load_error(
            spec,
            anyhow::anyhow!("Local tokenizer path '{spec}' is not a directory."),
        ));
    }
    Err(LocalTokenizerError::Unsupported {
        spec: spec.to_owned(),
    })
}

fn local_load_error(spec: &str, source: impl Into<anyhow::Error>) -> LocalTokenizerError {
    LocalTokenizerError::Load {
        spec: spec.to_owned(),
        source: source.into(),
    }
}
