// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The canonical option surface below the native command host.
//!
//! This module is the `cli-options` layer. It owns:
//!
//! - the profile-surface canonical option owners and their descriptor
//!   inventory ([`canonical_options`]);
//! - the typed, source-neutral authoring plan those owners overlay into
//!   ([`canonical_plan`]);
//! - the Config-v2 environment overlay, Jinja template expansion and lossless
//!   authoring tree ([`config::env`], [`config::template`],
//!   [`config::yaml_value`]) and the authorship provenance retained across them
//!   ([`input_config_provenance`]);
//! - the shared value grammars and decode shapes the owners name
//!   ([`config::values`], [`config::shapes`]);
//! - the Config-v2 decode registry: the `CONFIG_DECODE_STRUCTS` slice every
//!   `ConfigDecodeKeys` type registers into and its accepted-key tree walk
//!   ([`option_surface`]).
//!
//! The Config-v2 document decode and its materialization into a run live in
//! [`config`](crate::resolve::config). The command-surface owners (`kube`, the
//! leaf commands) stay with the command host, which depends on this module and
//! never the reverse.

pub mod artifact_name;
pub mod canonical_options;
pub mod canonical_plan;
pub mod config;
// One gate for the consumer and its producers: every owner block's
// `generated_cases(…, feature = "test-util")` emits
// `canonical_option_generated_cases` under `any(test, feature = "test-util")`,
// so this crate's unit tests type-check every case and `aiperf` runs them
// through its `test-util` dev-dependency. Narrowing either side alone references the other's
// absent items (E0433).
#[cfg(any(test, feature = "test-util"))]
pub mod generated_cases;
pub mod input_config_provenance;
pub mod option_surface;
pub mod producer_records;
pub mod user_files;
