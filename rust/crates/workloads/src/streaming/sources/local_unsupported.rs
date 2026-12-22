// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fail-closed local streaming source on hosts without safe descriptor-relative acquisition.

use serde_json::value::RawValue;

use crate::streaming::{
    failure::{SourceFailureCode, StreamSourceError},
    source::{
        PreparedStreamingDatasetSource, StreamingDatasetSourceFactory, StreamingResumeGranularity,
        StreamingSourceDescriptor, StreamingSourceMode, StreamingSourceOrdering,
        StreamingSourcePlacement, StreamingSourcePrepareContext, StreamingSourceRetention,
        ValidatedStreamingSourceConfig,
    },
};

/// Registry identifier of the built-in local source.
pub const LOCAL_SOURCE_ID: &str = "local";

static LOCAL_SOURCE_DESCRIPTOR: StreamingSourceDescriptor = StreamingSourceDescriptor {
    id: LOCAL_SOURCE_ID,
    description: "Immutable local finite, follow, and reference-manifest partitions",
    modes: &[StreamingSourceMode::Finite, StreamingSourceMode::Follow],
    access: &[
        crate::streaming::source::PartitionAccessKind::Sequential,
        crate::streaming::source::PartitionAccessKind::SeekableLocal,
    ],
    ordering: StreamingSourceOrdering::Partition,
    resume: &[
        StreamingResumeGranularity::Partition,
        StreamingResumeGranularity::Byte,
    ],
    has_event_time: false,
    has_stable_record_ids: false,
    retention: StreamingSourceRetention::ResumeRootReachability,
    placement: StreamingSourcePlacement::ControllerOnly,
    supports_virtual_clock: true,
};

/// Host-gated factory retained in the registry so unsupported local input fails explicitly.
#[derive(Debug)]
pub struct LocalSourceFactory;

impl StreamingDatasetSourceFactory for LocalSourceFactory {
    fn descriptor(&self) -> &'static StreamingSourceDescriptor {
        &LOCAL_SOURCE_DESCRIPTOR
    }

    fn validate(
        &self,
        _authored: &RawValue,
    ) -> Result<Box<dyn ValidatedStreamingSourceConfig>, StreamSourceError> {
        Err(local_source_unavailable())
    }

    fn prepare(
        &self,
        _config: Box<dyn ValidatedStreamingSourceConfig>,
        _context: &StreamingSourcePrepareContext,
    ) -> Result<Box<dyn PreparedStreamingDatasetSource>, StreamSourceError> {
        Err(local_source_unavailable())
    }
}

const fn local_source_unavailable() -> StreamSourceError {
    StreamSourceError::source(SourceFailureCode::SourceUnavailable)
}

#[linkme::distributed_slice(crate::streaming::declaration::STREAMING_SOURCE_REGISTRATIONS)]
static LOCAL_SOURCE_DECLARATION: crate::streaming::declaration::StreamingSourceRegistration =
    crate::streaming::declaration::StreamingSourceRegistration {
        bundle_type_id: crate::streaming::declaration::builtin_streaming_sources_bundle_type_id,
        origin: crate::streaming::declaration::DeclarationOrigin {
            module: module_path!(),
            line: line!(),
            column: column!(),
            implementation: stringify!(LocalSourceFactory),
        },
        id: LOCAL_SOURCE_ID,
        factory: || {
            ::std::sync::Arc::new(LocalSourceFactory)
                as ::std::sync::Arc<dyn crate::streaming::source::StreamingDatasetSourceFactory>
        },
    };
