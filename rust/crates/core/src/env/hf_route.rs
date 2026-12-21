// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Hugging Face dataset acquisition-route selector.
//!
//! `AIPERF_DATASET_HF_ROUTE` is an operator opt-in: the default
//! [`HfRoute::Viewer`] keeps the Dataset Viewer `/rows` behaviour every existing
//! run already has. The selector type lives here, below both `crate::config`
//! (which reads and validates the environment value) and `aiperf_workloads::dataset`
//! (which carries the resolved value on `LoadConfig`), so neither owner needs to
//! depend on the other for it.

/// Acquisition route for a Hugging Face dataset source.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HfRoute {
    /// The Dataset Viewer `/rows` API. A configured revision still reads the
    /// pinned repository artifacts.
    #[default]
    Viewer,
    /// The pinned repository artifacts (Parquet/JSONL/CSV at the resolved
    /// commit). Requires a configured revision; an unpinned dataset fails
    /// closed rather than silently falling back to the Viewer.
    Artifact,
    /// Artifact for formats with no media column, Viewer otherwise, and Viewer
    /// whenever the artifact route cannot be taken (unresolved coordinates and
    /// no configured revision).
    ///
    /// The coordinate check is the only fallback: once `auto` selects the
    /// artifacts, an acquisition failure is surfaced rather than retried on the
    /// Viewer, so an unpinned source on a repository whose default branch is
    /// not `main`, or with no supported tabular file, fails where `viewer`
    /// succeeds. Pin a revision to make the route explicit.
    ///
    /// A configured revision selects the artifacts even for a media corpus or
    /// an unresolved source: the pin selected that route, not `auto`.
    ///
    /// The artifact route inlines media as base64 `data:` URLs, so `auto`'s own
    /// selection never picks it for a corpus that carries an image, video, or
    /// audio column. This governs only the *selection* step: the Viewer path's
    /// own fallback to the artifacts on a non-throttle error still inlines
    /// media, and it is unchanged by this selector.
    Auto,
}
