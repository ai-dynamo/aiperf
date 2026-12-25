// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rust-native HTTP serving for generated multimodal content.
//!
//! One run-owned server streams a path-confined directory,
//! exposes `/healthz`, and retains bounded full-lifecycle request records. The
//! separate [`ContentServerMediaPublisher`] implements AIPerf's synthetic-media
//! publication seam so generated images and videos become small HTTP URLs while
//! audio remains inline as required by the OpenAI `input_audio` shape.

pub mod error;
pub mod media_metrics;
pub mod model;
pub mod publisher;
pub mod server;
pub mod tracker;

pub use error::{ContentServerError, Result};
pub use media_metrics::{
    MediaFetchAggregator, MediaMetricsSummary, MediaRecord, MediaRecordWriter,
};
pub use model::{
    ContentRecordSender, ContentRequestRecord, ContentServerStatus, RequestTrackerSnapshot,
};
pub use publisher::{ContentServerMediaPublisher, ReferenceOnlyMediaPublisher};
pub use server::{
    ContentServerConfig, ContentServerFactory, ContentServerRuntime, NativeContentServerFactory,
};
pub use tracker::{ContentServerClock, RequestTracker, SystemContentServerClock};
