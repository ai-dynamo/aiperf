// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Open metric identity shared by every exporter plugin category.

use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use std::fmt::{Display, Formatter, Result as FmtResult};

macro_rules! define_builtin_metric_tags {
    ($($variant:ident = $id:literal => $name:literal),+ $(,)?) => {
        /// One metric the catalog declares.
        ///
        /// A fieldless `#[repr(u32)]` enum, so a `match` over it is exhaustive:
        /// adding a tag is a compile error in every table that must adjudicate
        /// it, rather than a silent fall-through to a catch-all default.
        ///
        /// Explicit numeric identities are immutable wire/storage keys. Source
        /// declaration order is irrelevant; never reuse an existing identity.
        #[repr(u32)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub enum MetricTagId {
            $(
                #[doc = concat!("Built-in metric tag `", $name, "`.")]
                $variant = $id,
            )+
        }

        impl MetricTagId {
            /// Stable report spelling, independent of declaration order.
            pub const fn as_str(&self) -> &'static str {
                match self { $(Self::$variant => $name,)+ }
            }

            const fn serde_name(self) -> &'static str {
                match self { $(Self::$variant => stringify!($variant),)+ }
            }

            /// Resolve the stable public metric identity.
            pub fn resolve(name: &str) -> Option<Self> {
                match name { $($name => Some(Self::$variant),)+ _ => None }
            }

            fn resolve_serde_name(name: &str) -> Option<Self> {
                match name { $(stringify!($variant) => Some(Self::$variant),)+ _ => None }
            }
        }

        impl MetricTagId {
            /// Number of built-in metric tags retained by the static catalog.
            pub const COUNT: usize = [$(MetricTagId::$variant,)+].len();

            /// Every tag in declaration order (not an identity-indexed table).
            pub const ALL: [Self; Self::COUNT] = [$(Self::$variant,)+];
        }
    };
}

// STABLE ID CONTRACT: explicit numeric ids are immutable. They preserve the
// emitted dense-column and sketch keys; declaration order may change.
// Add a fresh contiguous id, never renumber/reuse an existing id. Enum duplicate
// discriminants are a compiler error; the catalog validates dense coverage at
// const evaluation. String serde spellings remain unchanged for existing shards.
define_builtin_metric_tags! {
    RequestCount = 0 => "request_count",
    ErrorRequestCount = 1 => "error_request_count",
    CompletedRequestCount = 2 => "completed_request_count",
    RequestErrorRate = 3 => "request_error_rate",
    GoodRequestCount = 4 => "good_request_count",
    Goodput = 5 => "goodput",
    GoodRequestFraction = 6 => "good_request_fraction",
    MinRequestTimestamp = 7 => "min_request_timestamp",
    MaxResponseTimestamp = 8 => "max_response_timestamp",
    BenchmarkDuration = 9 => "benchmark_duration",
    RequestLatency = 10 => "request_latency",
    TimeToFirstToken = 11 => "time_to_first_token",
    TimeToSecondToken = 12 => "time_to_second_token",
    TimeToFirstOutputToken = 13 => "time_to_first_output_token",
    InterTokenLatency = 14 => "inter_token_latency",
    InterChunkLatency = 15 => "inter_chunk_latency",
    DecodeDuration = 16 => "decode_duration",
    CreditDropLatency = 17 => "credit_drop_latency",
    OutputSequenceLength = 18 => "output_sequence_length",
    InputSequenceLength = 19 => "input_sequence_length",
    ErrorInputSequenceLength = 20 => "error_isl",
    OutputTokenCount = 21 => "output_token_count",
    ReasoningTokenCount = 22 => "reasoning_token_count",
    TotalOutputSequenceLength = 23 => "total_osl",
    TotalInputSequenceLength = 24 => "total_isl",
    TotalErrorInputSequenceLength = 25 => "total_error_isl",
    TotalOutputTokens = 26 => "total_output_tokens",
    TotalReasoningTokens = 27 => "total_reasoning_tokens",
    RequestThroughput = 28 => "request_throughput",
    InputTokenThroughput = 29 => "input_token_throughput",
    OutputTokenThroughput = 30 => "output_token_throughput",
    TotalTokenThroughput = 31 => "total_token_throughput",
    OutputTokenThroughputPerUser = 32 => "output_token_throughput_per_user",
    E2eOutputTokenThroughput = 33 => "e2e_output_token_throughput",
    PrefillThroughputPerUser = 34 => "prefill_throughput_per_user",
    Rtfx = 35 => "rtfx",
    UsagePromptTokens = 36 => "usage_prompt_tokens",
    UsageCompletionTokens = 37 => "usage_completion_tokens",
    UsageTotalTokens = 38 => "usage_total_tokens",
    UsageReasoningTokens = 39 => "usage_reasoning_tokens",
    UsagePromptAudioTokens = 40 => "usage_prompt_audio_tokens",
    UsageCompletionAudioTokens = 41 => "usage_completion_audio_tokens",
    UsageAcceptedPredictionTokens = 42 => "usage_accepted_prediction_tokens",
    UsageRejectedPredictionTokens = 43 => "usage_rejected_prediction_tokens",
    UsagePromptCacheReadTokens = 44 => "usage_prompt_cache_read_tokens",
    UsagePromptCacheWriteTokens = 45 => "usage_prompt_cache_write_tokens",
    UsagePromptCacheMissTokens = 46 => "usage_prompt_cache_miss_tokens",
    UsageToolUsePromptTokens = 47 => "usage_tool_use_prompt_tokens",
    UsagePromptAudioSeconds = 48 => "usage_prompt_audio_seconds",
    TotalUsagePromptTokens = 49 => "total_usage_prompt_tokens",
    TotalUsageCompletionTokens = 50 => "total_usage_completion_tokens",
    TotalUsageTotalTokens = 51 => "total_usage_total_tokens",
    TotalUsageReasoningTokens = 52 => "total_usage_reasoning_tokens",
    TotalUsagePromptCacheReadTokens = 53 => "total_usage_prompt_cache_read_tokens",
    TotalUsagePromptCacheWriteTokens = 54 => "total_usage_prompt_cache_write_tokens",
    TotalUsagePromptCacheMissTokens = 55 => "total_usage_prompt_cache_miss_tokens",
    TotalUsagePromptAudioTokens = 56 => "total_usage_prompt_audio_tokens",
    TotalUsageCompletionAudioTokens = 57 => "total_usage_completion_audio_tokens",
    TotalUsageAcceptedPredictionTokens = 58 => "total_usage_accepted_prediction_tokens",
    TotalUsageRejectedPredictionTokens = 59 => "total_usage_rejected_prediction_tokens",
    TotalUsageToolUsePromptTokens = 60 => "total_usage_tool_use_prompt_tokens",
    TotalUsagePromptAudioSeconds = 61 => "total_usage_prompt_audio_seconds",
    OverallUsagePromptCacheReadPct = 62 => "overall_usage_prompt_cache_read_pct",
    UsagePromptTokensDiffPct = 63 => "usage_prompt_tokens_diff_pct",
    UsageCompletionTokensDiffPct = 64 => "usage_completion_tokens_diff_pct",
    UsageReasoningTokensDiffPct = 65 => "usage_reasoning_tokens_diff_pct",
    UsageDiscrepancyCount = 66 => "usage_discrepancy_count",
    RequestedOutputSequenceLength = 67 => "requested_osl",
    OslMismatchDiffPct = 68 => "osl_mismatch_diff_pct",
    OslMismatchCount = 69 => "osl_mismatch_count",
    ThinkingEfficiency = 70 => "thinking_efficiency",
    OverallThinkingEfficiency = 71 => "overall_thinking_efficiency",
    TotalGpuPower = 72 => "total_gpu_power",
    TotalGpuEnergy = 73 => "total_gpu_energy",
    OutputTokensPerJoule = 74 => "output_tokens_per_joule",
    EnergyPerUser = 75 => "energy_per_user",
    NetworkAdjustedRequestLatency = 76 => "network_adjusted_request_latency",
    NetworkAdjustedTimeToFirstToken = 77 => "network_adjusted_time_to_first_token",
    NetworkAdjustedTimeToFirstOutputToken = 78 => "network_adjusted_time_to_first_output_token",
    NetworkRtt = 79 => "network_rtt",
    StreamSetupLatency = 80 => "stream_setup_latency",
    StreamPrefillLatency = 81 => "stream_prefill_latency",
    AccuracyCorrect = 82 => "accuracy.correct",
    AccuracyUnparsed = 83 => "accuracy.unparsed",
    AudioDuration = 84 => "audio_duration",
    NumImages = 85 => "num_images",
    ImageThroughput = 86 => "image_throughput",
    ImageLatency = 87 => "image_latency",
    TotalNumImages = 88 => "total_num_images",
    ImageSamplesPerSecond = 89 => "image_samples_per_second",
    VideoInferenceTime = 90 => "video_inference_time",
    VideoPeakMemory = 91 => "video_peak_memory",
    HttpReqBlocked = 92 => "http_req_blocked",
    HttpReqDnsLookup = 93 => "http_req_dns_lookup",
    HttpReqConnecting = 94 => "http_req_connecting",
    HttpReqSending = 95 => "http_req_sending",
    HttpReqWaiting = 96 => "http_req_waiting",
    HttpReqReceiving = 97 => "http_req_receiving",
    HttpReqDuration = 98 => "http_req_duration",
    HttpReqConnectionReused = 99 => "http_req_connection_reused",
    HttpReqDataSent = 100 => "http_req_data_sent",
    HttpReqDataReceived = 101 => "http_req_data_received",
    HttpReqChunksSent = 102 => "http_req_chunks_sent",
    HttpReqChunksReceived = 103 => "http_req_chunks_received",
    HttpReqConnectionOverhead = 104 => "http_req_connection_overhead",
    HttpReqTotal = 105 => "http_req_total",
    EffectiveLatency = 106 => "effective_latency",
    CreditToStartLatency = 107 => "credit_to_start_latency",
    EffectiveConcurrency = 108 => "effective_concurrency",
    EffectiveDecodeThroughput = 109 => "effective_decode_throughput",
    EffectivePrefillThroughput = 110 => "effective_prefill_throughput",
    EffectiveDecodeConcurrency = 111 => "effective_decode_concurrency",
    EffectivePrefillConcurrency = 112 => "effective_prefill_concurrency",
    EffectiveTotalThroughput = 113 => "effective_total_throughput",
    EffectiveDecodeThroughputPerUser = 114 => "effective_decode_throughput_per_user",
    EffectivePrefillThroughputPerUser = 115 => "effective_prefill_throughput_per_user",
    EffectiveImageSamplesPerSecond = 116 => "effective_image_samples_per_second",
    TokensInFlight = 117 => "tokens_in_flight",
    ActiveDecodeThroughput = 118 => "active_decode_throughput",
    ActivePrefillThroughput = 119 => "active_prefill_throughput",
    ActiveDecodeThroughputPerUser = 120 => "active_decode_throughput_per_user",
    ActivePrefillThroughputPerUser = 121 => "active_prefill_throughput_per_user",
    ActiveImageSamplesPerSecond = 122 => "active_image_samples_per_second",
    EffectiveImageSamplesPerSecondPerUser = 123 => "effective_image_samples_per_second_per_user",
    ActiveTotalThroughput = 124 => "active_total_throughput",
    TimeToLastRoundTrip = 125 => "time_to_last_round_trip",
    AverageRoundTripTime = 126 => "avg_round_trip_time",
    SpecDecodeAcceptanceLength = 127 => "spec_decode_acceptance_length",
    SpecDecodeTokenWeightedAcceptanceLength = 128 => "spec_decode_token_weighted_acceptance_length",
    SpecDecodeDraftAcceptanceRate = 129 => "spec_decode_draft_acceptance_rate",
    SpecDecodeOverallDraftAcceptanceRate = 130 => "spec_decode_overall_draft_acceptance_rate",
    SpecDecodeAcceptedPerVerified = 131 => "spec_decode_accepted_per_verified",
    SpecDecodeSteps = 132 => "spec_decode_steps",
    SpecDecodeAcceptedDraftTokens = 133 => "spec_decode_accepted_draft_tokens",
    SpecDecodeDraftTokens = 134 => "spec_decode_draft_tokens",
    TotalSpecDecodeSteps = 135 => "total_spec_decode_steps",
    TotalAcceptedDraftTokens = 136 => "total_accepted_draft_tokens",
    TotalDraftTokens = 137 => "total_draft_tokens",
    ToolCallCount = 138 => "tool_call_count",
    ToolPayloadTokens = 139 => "tool_payload_tokens",
    TheoreticalPrefixCacheHit = 140 => "theoretical_prefix_cache_hit",
    AverageGpuPower = 141 => "average_gpu_power",
    EnergyDelayProduct = 142 => "energy_delay_product",
    PerformancePerWatt = 143 => "performance_per_watt",
    OutputTpsPerWatt = 144 => "output_tps_per_watt",
    GoodputPerWatt = 145 => "goodput_per_watt",
    EnergyPerTotalToken = 146 => "energy_per_total_token",
    EnergyPerOutputToken = 147 => "energy_per_output_token",
    EnergyPerRequest = 148 => "energy_per_request",
    ContextOverflowCount = 149 => "context_overflow_count",
    ReplaySendScheduleOffset = 150 => "replay_send_schedule_offset",
    ReplaySchedLagP50 = 151 => "replay_sched_lag_p50",
    ReplaySchedLagP90 = 152 => "replay_sched_lag_p90",
    ReplaySchedLagP99 = 153 => "replay_sched_lag_p99",
    ReplaySchedDegraded = 154 => "replay_sched_degraded",
    NvidiaEnergyDelayProduct = 155 => "nvidia_energy_delay_product",
    NvidiaPerformancePerWatt = 156 => "nvidia_performance_per_watt",
    NvidiaOutputTpsPerWatt = 157 => "nvidia_output_tps_per_watt",
    NvidiaGoodputPerWatt = 158 => "nvidia_goodput_per_watt",
    NvidiaAverageGpuPower = 159 => "nvidia_average_gpu_power",
    NvidiaTotalGpuEnergy = 160 => "nvidia_total_gpu_energy",
    NvidiaTotalGpuPower = 161 => "nvidia_total_gpu_power",
    NvidiaEnergyPerTotalToken = 162 => "nvidia_energy_per_total_token",
    NvidiaEnergyPerOutputToken = 163 => "nvidia_energy_per_output_token",
    NvidiaEnergyPerRequest = 164 => "nvidia_energy_per_request",
    NvidiaOutputTokensPerJoule = 165 => "nvidia_output_tokens_per_joule",
    NvidiaEnergyPerUser = 166 => "nvidia_energy_per_user",
    AmdEnergyDelayProduct = 167 => "amd_energy_delay_product",
    AmdPerformancePerWatt = 168 => "amd_performance_per_watt",
    AmdOutputTpsPerWatt = 169 => "amd_output_tps_per_watt",
    AmdGoodputPerWatt = 170 => "amd_goodput_per_watt",
    AmdAverageGpuPower = 171 => "amd_average_gpu_power",
    AmdTotalGpuEnergy = 172 => "amd_total_gpu_energy",
    AmdTotalGpuPower = 173 => "amd_total_gpu_power",
    AmdEnergyPerTotalToken = 174 => "amd_energy_per_total_token",
    AmdEnergyPerOutputToken = 175 => "amd_energy_per_output_token",
    AmdEnergyPerRequest = 176 => "amd_energy_per_request",
    AmdOutputTokensPerJoule = 177 => "amd_output_tokens_per_joule",
    AmdEnergyPerUser = 178 => "amd_energy_per_user",
    FullDecodeDuration = 179 => "full_decode_duration",
    FullResponseInterTokenLatency = 180 => "full_response_inter_token_latency",
    FullResponseOutputTokenThroughputPerUser = 181 => "full_response_output_token_throughput_per_user",
    E2eNormalizedInteractivityP75 = 182 => "e2e_normalized_interactivity_p75",
    E2eNormalizedInteractivityP90 = 183 => "e2e_normalized_interactivity_p90",
    NetworkAdjustedClampedRecords = 184 => "network_adjusted_clamped_records",
    SpecDecodeZeroStepRequests = 185 => "spec_decode_zero_step_requests",
    OslMismatchFullLengthCount = 186 => "osl_mismatch_full_length_count",
}

impl MetricTagId {
    /// Return this tag's explicit stable numeric identity / dense storage key.
    #[inline(always)]
    pub const fn index(self) -> usize {
        self as u32 as usize
    }
}

/// Return the static catalog spelling for one built-in tag.
pub const fn builtin_name(id: MetricTagId) -> &'static str {
    id.as_str()
}

impl Display for MetricTagId {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FmtResult {
        formatter.write_str(self.as_str())
    }
}

/// PascalCase variant spelling.
///
/// This is a live wire form, not a convenience: `ColumnStore::numeric_present`
/// and `::ragged_present` are `Vec<MetricTagId>` on a serde-derived struct that
/// `distributed::shard` encodes with `rmp_serde` across the worker-group
/// boundary. Changing the spelling changes that wire.
impl Serialize for MetricTagId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(self.serde_name())
    }
}

impl<'de> Deserialize<'de> for MetricTagId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let name = String::deserialize(deserializer)?;
        if let Some(id) = Self::resolve(&name) {
            return Ok(id);
        }
        Self::resolve_serde_name(&name)
            .ok_or_else(|| de::Error::custom(format!("unknown metric tag {name:?}")))
    }
}
