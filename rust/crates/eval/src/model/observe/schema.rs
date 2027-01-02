// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The observation contract's schema version.

/// The only schema this crate decodes. Any other value fails closed with
/// [`crate::model::observe::error::ObserveError::SchemaMismatch`]; unknown versions must never
/// be partially interpreted into a live view.
pub const OBSERVE_SCHEMA: &str = "aiperf.eval.observe/1";
