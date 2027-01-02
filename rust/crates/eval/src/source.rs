// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Eval source acquisition: Harbor task package import and normalization,
//! persistent Git cache and pinned source custody, dataset reference
//! resolution, immutable input capture, and the native Harbor Hub wire
//! protocols.
//!
//! [`import`] owns Harbor-compatible task package acquisition, normalization
//! and materialization over the model's package and registry-lock values;
//! [`package`] owns strict schema-1.1 NativeGraph package resolution.
//! [`acquisition`] owns the persistent Git cache, pinned directory custody and
//! atomic source/lock publication. [`registry`] owns Harbor dataset reference
//! resolution and source-neutral release metadata. [`inputs`] owns immutable
//! input capture and verified bundle-backed acquisition. [`hub`] owns the
//! native Harbor Hub wire protocols, including the eval-results upload write
//! plane, which travels here rather than with `eval-runs` because the two hub
//! halves share one client and its private transport machinery.

pub mod acquisition;
pub mod hub;
pub mod import;
pub mod inputs;
pub mod package;
pub mod registry;
pub use self::acquisition::*;
