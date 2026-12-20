// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The exchange vocabulary: the request/response seam and the text tokenizer seam.
//!
//! Owns the transport-neutral exchange vocabulary: request dispatch, credit and
//! turn identity, endpoint handles and decoded response values, the wire
//! message vocabulary, HTTP header handling, the transport body plan, query
//! parameters, usage accounting, replay sources, cache-bust markers, the
//! capability catalog, and credential redaction.
//!
//! It also owns the [`TextTokenizer`] trait, its error type and the
//! preparation-count reuse table, so workload vocabulary can hold
//! `dyn TextTokenizer` without depending on the concrete tokenizer
//! implementations in `crate::tokenizers`.
//!
//! - [`cache_bust`] — shared marker targets and byte-exact SHA-256 construction.
//! - [`catalog`] — capability-catalog facts.
//! - [`credit`] — shared `CreditPhase`, turn identities and issued-credit values.
//! - [`dispatch`] — the transport-neutral request/observer/sink seam.
//! - [`endpoint`] — segment handles, the narrow segment reader, authored
//!   overrides, and store-free WebSocket operation values.
//! - [`endpoint_models`] — decoded endpoint response values and the dense
//!   worker-local binding key a transport decodes into.
//! - [`headers`] — the header list a transport request carries.
//! - [`measure`] — transport-neutral response, record, trace, and framing values.
//! - [`query`] — query-parameter values shared by the transport seams.
//! - [`redact`] — credential redaction for exported artifacts and diagnostics.
//! - [`replay_source`] — the replay-source seam.
//! - [`transport`] — the transport body plan, request and turn vocabulary.
//! - [`usage`] — endpoint usage payloads.
//! - [`wire`] — the wire message vocabulary.

// `missing_docs` is not enabled for these modules.

mod error;
mod preparation_counts;
mod traits;

pub use error::{TokenizerError, TokenizerResult};
pub use preparation_counts::{PreparationCountSource, PreparedContentCounts, TokenizerCountSource};
pub use traits::{
    ChatTemplateRequest, PreparedChatTemplate, TextEncoder, TextTokenizer,
    select_block_separation_token_id,
};

pub mod cache_bust;
pub mod catalog;
pub mod credit;
pub mod diagnostics;
pub mod dispatch;
pub mod endpoint;
pub mod endpoint_models;
pub mod headers;
pub mod measure;
pub mod query;
pub mod redact;
pub mod replay_source;
pub mod transport;
pub mod usage;
pub mod wire;
