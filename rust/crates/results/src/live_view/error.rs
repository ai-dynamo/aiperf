// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fail-closed errors for the live view contract.

use thiserror::Error;

use crate::live_view::cursor::ResyncReason;

/// A live view contract failure.
///
/// Every variant is a refusal: the contract never degrades an unknown schema,
/// a foreign identity, or an expired cursor into a partially interpreted view.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum LiveViewError {
    /// The frame's schema is not [`crate::live_view::schema::LIVE_VIEW_SCHEMA`].
    #[error("live view schema {found:?} is not {expected:?}")]
    SchemaMismatch {
        /// The schema this crate serves.
        expected: String,
        /// The schema the frame carried.
        found: String,
    },
    /// The frame addresses a different subject or incarnation.
    #[error("live view frame addresses a different projection subject")]
    IdentityMismatch,
    /// The client must install a fresh snapshot.
    #[error("live view resync required: {reason:?}")]
    ResyncRequired {
        /// The typed reason the client must resync.
        reason: ResyncReason,
    },
    /// A frame exceeded its byte budget.
    #[error("live view frame of {bytes} bytes exceeds the {limit}-byte budget")]
    Oversize {
        /// The observed frame size.
        bytes: usize,
        /// The configured budget.
        limit: usize,
    },
    /// A snapshot part sequence was incomplete or out of order.
    #[error("live view snapshot parts are incomplete: expected {expected}, saw {seen}")]
    IncompleteSnapshot {
        /// The declared part count.
        expected: u32,
        /// The parts actually received.
        seen: u32,
    },
    /// A bounded history or subscriber bound was exceeded.
    #[error("live view bound exceeded: {bound}")]
    BoundExceeded {
        /// The bound that was exceeded, named for diagnostics.
        bound: &'static str,
    },
    /// A value could not be encoded or decoded without loss.
    #[error("live view value is not representable: {detail}")]
    Unrepresentable {
        /// What was wrong with the value.
        detail: String,
    },
}
