// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Error type for tokenizer construction, encoding, and decoding.

/// Tokenizer-specific error with enough context to diagnose the failure.
#[derive(Debug, thiserror::Error)]
pub enum TokenizerError {
    /// Encode failed.
    #[error("{0}")]
    Encode(String),
    /// Decode failed.
    #[error("{0}")]
    Decode(String),
    /// Load or construction failed.
    #[error("{0}")]
    Load(String),
    /// Filesystem I/O error during construction or download.
    #[error("{0}")]
    Io(#[from] std::io::Error),
    /// JSON parse or serialize failure.
    #[error("{0}")]
    Json(#[from] serde_json::Error),
}

/// Result type used throughout the tokenizer seam and its implementations.
pub type TokenizerResult<T> = std::result::Result<T, TokenizerError>;
