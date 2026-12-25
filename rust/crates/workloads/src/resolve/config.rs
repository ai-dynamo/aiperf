// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Config-v2 document layer below the native command host.
//!
//! This crate is the `cli-config` layer. It owns:
//!
//! - the bounded source read and authoring-tree parse ([`analysis`],
//!   [`yaml_guard`]);
//! - the typed document and per-section decode ([`document`], [`sections`],
//!   [`plot`]) and its field-tracked, redaction-aware decode errors
//!   ([`diagnostics`]);
//! - sweep, sampling and adaptive-search analysis ([`sweep`], [`sampling`],
//!   [`analysis`]);
//! - template rendering and coordinate application ([`render`]), the typed
//!   lowering into a partial canonical run ([`normalize`]) and its
//!   materialization into closed run requests ([`materialize`]).
//!
//! The profile command's merge of a document with its command-line arguments,
//! the run engine and the Kubernetes surfaces stay with the command host,
//! which depends on this crate and never the reverse. Materialization
//! prepares a resolved plan against the plugin registry the command host
//! composes, which this layer cannot name; the host registers that
//! preparation once in [`host::MATERIALIZATION_HOSTS`].

pub mod analysis;
pub mod diagnostics;
pub mod document;
pub mod host;
pub mod materialize;
pub mod normalize;
pub mod planner_catalog;
pub mod plot;
pub mod render;
pub mod sampling;
pub mod sections;
pub mod sweep;
pub mod yaml_guard;
