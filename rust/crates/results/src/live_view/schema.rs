// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The live view contract's schema version.

/// The only projection schema this crate decodes. Any other value fails closed
/// with [`crate::live_view::error::LiveViewError::SchemaMismatch`]; an unknown version is
/// never partially interpreted into a live view.
pub const LIVE_VIEW_SCHEMA: &str = "aiperf.live.view/1";

/// The WebSocket subprotocol a browser selects to receive this projection.
///
/// Distinct from the raw protocol-v2 observation subprotocol
/// (`aiperf.live.v2`): this one carries reduced view state, not execution
/// events.
pub const LIVE_VIEW_SUBPROTOCOL: &str = "aiperf.live.view.v1";
