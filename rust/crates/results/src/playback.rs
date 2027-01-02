// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Strict, redacted Playback Bundle v1: DTOs, capture seam, bounded
//! no-follow decoder/validator, deterministic view model, and offline renderer.
//!
//! This crate owns the bundle contract and the pure rendering of finished
//! execution evidence. It has no network client, execution authority, tokenizer,
//! or Python dependency, and it never re-lowers or executes source material.

pub mod bundle;
pub mod capture;
pub mod decode;
pub mod render;
pub mod view;
pub mod write;

pub use bundle::{
    ArtifactDescriptor, Bundle, BundleError, EventDetail, EventKind, FileDigest, Manifest,
    ModelCallDetail, PlaybackEventV1, PlaybackOutcomeAxes, RetryAccounting, SCHEMA_VERSION,
    VerifierDetail,
};
pub use capture::{CaptureBudget, CaptureEvent, PlaybackEventCapture};
pub use decode::{DecodeError, ledger_identity, read_bundle};
pub use render::{escape, render_html};
pub use view::{BundleView, SummaryStrip, ViewRow, build_view, kind_label};
pub use write::{BundleContent, WriteError, write_bundle};
