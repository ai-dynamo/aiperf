// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `benchmark.dataset_streams` authoring decode.
//!
//! The wire [`DatasetStreams`] is a strict protocol-v2 DTO; the Config-v2
//! `dataset_streams:` section decodes through [`ConfigDatasetStreams`], which
//! accepts the oracle's camelCase and snake_case authoring spellings (the
//! `datasetStreams` alias lives on the `ConfigBenchmark` field; defaulted
//! members mirror the wire model's serde defaults) and then materializes the
//! wire value. The section rides the YAML layer as one typed sourced
//! operation (`DocumentSection::DatasetStreams`; the metadata/gpuTelemetry
//! precedent — the section has no CLI twin and no per-field sweep axes).

use aiperf_core::config::model::dataset_stream::{
    DatasetStream, DatasetStreams, StreamLimits, StreamingComponent, StreamingReliabilityPolicy,
};
use aiperf_macros::ConfigDecodeKeys;
use serde::Deserialize;

/// The `dataset_streams:` section's authoring decode shape.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfigDatasetStreams {
    /// Authored streams in authored order.
    items: Vec<ConfigDatasetStream>,
    /// Fault-handling policy for every stream in this resource.
    #[serde(default)]
    reliability: ConfigStreamingReliabilityPolicy,
}

/// One authored dataset stream (every member required, like the wire
/// [`DatasetStream`]).
#[derive(Clone, Debug, ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
struct ConfigDatasetStream {
    /// Run-unique stream name.
    id: String,
    /// Selected source implementation.
    source: ConfigStreamingComponent,
    /// Selected format implementation.
    format: ConfigStreamingComponent,
    /// Selected session program.
    #[serde(alias = "sessionProgram")]
    session_program: ConfigStreamingComponent,
    /// Retention capacities.
    limits: ConfigStreamLimits,
}

/// One named component selection inside a stream.
#[derive(Clone, Debug, ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
struct ConfigStreamingComponent {
    /// Stable registry identifier of the selected implementation.
    id: String,
    /// Factory-owned configuration, retained verbatim (empty when omitted).
    #[serde(default)]
    config: serde_json::Map<String, serde_json::Value>,
}

/// Retention capacities for one stream; `batch_freeze_interval_ms` defaults
/// like the wire [`StreamLimits`].
#[derive(Clone, Copy, Debug, ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
struct ConfigStreamLimits {
    /// Simultaneously acquired immutable partitions.
    #[serde(alias = "acquiredPartitions")]
    acquired_partitions: u64,
    /// Simultaneously retained decoded fragments.
    #[serde(alias = "decodedFragments")]
    decoded_fragments: u64,
    /// Simultaneously retained decoded bytes.
    #[serde(alias = "decodedBytes")]
    decoded_bytes: u64,
    /// In-memory session/decoder state bytes.
    #[serde(alias = "stateMemory")]
    state_memory: u64,
    /// Validated spill bytes for session/decoder state.
    #[serde(alias = "stateDisk")]
    state_disk: u64,
    /// Segment-store freeze-scheduler cadence, in milliseconds.
    #[serde(default = "default_batch_freeze_interval_ms")]
    #[serde(alias = "batchFreezeIntervalMs")]
    batch_freeze_interval_ms: u64,
}

/// Default segment-store freeze cadence: mirrors the wire
/// `StreamLimits::default_batch_freeze_interval_ms` (2 seconds, an order of
/// magnitude coarser than the 1-second reliability-drain default).
const fn default_batch_freeze_interval_ms() -> u64 {
    2_000
}

/// The authored `dataset_streams.reliability:` block; every member defaults
/// like the wire [`StreamingReliabilityPolicy`].
#[derive(Clone, Copy, Debug, ConfigDecodeKeys, Deserialize)]
#[config_decode_keys(owner = crate::resolve::options::option_surface)]
#[serde(deny_unknown_fields)]
struct ConfigStreamingReliabilityPolicy {
    /// Retries before an immutable partition becomes a durable hole.
    #[serde(default = "default_partition_retry_limit")]
    #[serde(alias = "partitionRetryLimit")]
    partition_retry_limit: u32,
    /// Retries before one endpoint action is finalized as a failed terminal
    /// receipt.
    #[serde(default)]
    #[serde(alias = "endpointRetryLimit")]
    endpoint_retry_limit: u32,
    /// Retries before a derived export is marked incomplete.
    #[serde(default = "default_export_retry_limit")]
    #[serde(alias = "exportRetryLimit")]
    export_retry_limit: u32,
    /// Clock-driven delay between retry trials, in milliseconds.
    #[serde(default = "default_retry_backoff_ms")]
    #[serde(alias = "retryBackoffMs")]
    retry_backoff_ms: u64,
    /// Cumulative partition holes before admission is fenced.
    #[serde(default)]
    #[serde(alias = "partitionHolesBeforeAdmissionFence")]
    partition_holes_before_admission_fence: Option<std::num::NonZeroU64>,
    /// Cumulative record/session quarantines before admission is fenced.
    #[serde(default)]
    #[serde(alias = "quarantinesBeforeAdmissionFence")]
    quarantines_before_admission_fence: Option<std::num::NonZeroU64>,
    /// Cumulative committed failed-action receipts before admission is
    /// fenced.
    #[serde(default)]
    #[serde(alias = "endpointFailuresBeforeAdmissionFence")]
    endpoint_failures_before_admission_fence: Option<std::num::NonZeroU64>,
}

impl Default for ConfigStreamingReliabilityPolicy {
    /// The wire `StreamingReliabilityPolicy`'s designed defaults (a derived
    /// default would zero the retry limits).
    fn default() -> Self {
        Self {
            partition_retry_limit: default_partition_retry_limit(),
            endpoint_retry_limit: 0,
            export_retry_limit: default_export_retry_limit(),
            retry_backoff_ms: default_retry_backoff_ms(),
            partition_holes_before_admission_fence: None,
            quarantines_before_admission_fence: None,
            endpoint_failures_before_admission_fence: None,
        }
    }
}

/// Mirror the wire `StreamingReliabilityPolicy` defaults (the wire owner
/// keeps the authoritative copies).
const fn default_partition_retry_limit() -> u32 {
    3
}

/// Mirror of the wire `default_export_retry_limit`.
const fn default_export_retry_limit() -> u32 {
    3
}

/// Mirror of the wire `default_retry_backoff_ms`.
const fn default_retry_backoff_ms() -> u64 {
    100
}

impl ConfigDatasetStreams {
    /// Materialize the wire value, applying the authoring defaults the wire
    /// DTO omits.
    pub fn into_dataset_streams(self) -> DatasetStreams {
        DatasetStreams {
            items: self
                .items
                .into_iter()
                .map(|item| DatasetStream {
                    id: item.id,
                    source: into_component(item.source),
                    format: into_component(item.format),
                    session_program: into_component(item.session_program),
                    limits: StreamLimits {
                        acquired_partitions: item.limits.acquired_partitions,
                        decoded_fragments: item.limits.decoded_fragments,
                        decoded_bytes: item.limits.decoded_bytes,
                        state_memory: item.limits.state_memory,
                        state_disk: item.limits.state_disk,
                        batch_freeze_interval_ms: item.limits.batch_freeze_interval_ms,
                    },
                })
                .collect(),
            reliability: {
                let reliability = self.reliability;
                StreamingReliabilityPolicy {
                    partition_retry_limit: reliability.partition_retry_limit,
                    endpoint_retry_limit: reliability.endpoint_retry_limit,
                    export_retry_limit: reliability.export_retry_limit,
                    retry_backoff_ms: reliability.retry_backoff_ms,
                    partition_holes_before_admission_fence: reliability
                        .partition_holes_before_admission_fence,
                    quarantines_before_admission_fence: reliability
                        .quarantines_before_admission_fence,
                    endpoint_failures_before_admission_fence: reliability
                        .endpoint_failures_before_admission_fence,
                }
            },
        }
    }
}

fn into_component(component: ConfigStreamingComponent) -> StreamingComponent {
    StreamingComponent {
        id: component.id,
        config: component.config,
    }
}

#[cfg(test)]
mod tests {
    use super::ConfigDatasetStreams;
    use serde_json::json;

    #[test]
    fn camel_case_streams_preserve_authored_limits_and_reliability() {
        let authored = json!({
            "items": [{
                "id": "stream", "source": {"id": "source"}, "format": {"id": "format"},
                "sessionProgram": {"id": "program"},
                "limits": {"acquiredPartitions": 1, "decodedFragments": 2, "decodedBytes": 3,
                    "stateMemory": 4, "stateDisk": 5, "batchFreezeIntervalMs": 6}
            }],
            "reliability": {"partitionRetryLimit": 9, "endpointRetryLimit": 8,
                "exportRetryLimit": 7, "retryBackoffMs": 6,
                "partitionHolesBeforeAdmissionFence": 5, "quarantinesBeforeAdmissionFence": 4,
                "endpointFailuresBeforeAdmissionFence": 3}
        });
        let decoded: ConfigDatasetStreams = serde_json::from_value(authored).unwrap();
        let materialized = decoded.into_dataset_streams();
        assert_eq!(materialized.reliability.partition_retry_limit, 9);
        let snake_case = serde_json::to_value(&materialized).unwrap();
        let decoded: ConfigDatasetStreams = serde_json::from_value(snake_case).unwrap();
        assert_eq!(
            serde_json::to_value(decoded.into_dataset_streams()).unwrap(),
            serde_json::to_value(materialized).unwrap()
        );
    }
}
