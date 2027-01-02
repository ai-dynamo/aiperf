// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Canonical names for order-independent AIPerf random streams.
//!
//! These strings are part of the reproducibility contract: changing a value
//! reseeds that component for every deterministic run. New consumers should add
//! a distinct dotted name here and derive once during construction.
//!
//! [`AGENT_LOADGEN_V1`] and [`DAG_THINK`] are recorded exemptions: they name
//! externally fixed derivation families whose stream names the oracle builds at
//! run time, so they are not stream names and are deliberately absent from
//! [`ALL`].

/// The `agent-loadgen` oracle's RNG derivation family tag.
///
/// This constant is not a stream name and is deliberately absent from [`ALL`].
/// The oracle builds its stream names (`shared`, `tree:{index}`, `arrivals`,
/// `content`) at run time, so this family is an explicit, recorded exemption
/// from the one-constant-per-stream rule above — justified exactly like the
/// Python-compatible backend: an external contract fixes the names, and
/// renaming or re-deriving them would break parity. See
/// [`crate::rng::agent_loadgen::agent_loadgen_v1`].
pub const AGENT_LOADGEN_V1: &str = "agent-loadgen/rng/v1";
/// The AgentPerf v2 request-free orchestrator think-time derivation family.
///
/// This is not a stream name and is deliberately absent from [`ALL`]. The
/// oracle constructs `dag_think:{instance_key}:{round_index}` at run time and
/// requires the Python-compatible SHA-256/NumPy derivation backend.
pub const DAG_THINK: &str = "dag_think";
/// Conversation turn-count sampling.
pub const COMPOSER_CONVERSATION_TURN_COUNT: &str = "composer.conversation.turn_count";
/// Conversation inter-turn delay sampling.
pub const COMPOSER_CONVERSATION_TURN_DELAY: &str = "composer.conversation.turn_delay";
/// Per-turn maximum-token sampling.
pub const COMPOSER_TURN_MAX_TOKENS: &str = "composer.turn.max_tokens";
/// Per-turn model selection.
pub const COMPOSER_TURN_MODEL_SELECTION: &str = "composer.turn.model_selection";
/// Synthetic audio sample data.
pub const DATASET_AUDIO_DATA: &str = "dataset.audio.data";
/// Synthetic audio duration.
pub const DATASET_AUDIO_DURATION: &str = "dataset.audio.duration";
/// Synthetic audio format selection.
pub const DATASET_AUDIO_FORMAT: &str = "dataset.audio.format";
/// Coding-content corpus selection.
pub const DATASET_CODING_CONTENT_CORPUS: &str = "dataset.coding_content.corpus";
/// Coding-content length sampling.
pub const DATASET_CODING_CONTENT_LENGTH: &str = "dataset.coding_content.length";
/// Coding-content prefix selection.
pub const DATASET_CODING_CONTENT_PREFIX: &str = "dataset.coding_content.prefix";
/// Coding-content template selection.
pub const DATASET_CODING_CONTENT_TEMPLATE: &str = "dataset.coding_content.template";
/// Synthetic image dimension selection.
pub const DATASET_IMAGE_DIMENSIONS: &str = "dataset.image.dimensions";
/// Synthetic image format selection.
pub const DATASET_IMAGE_FORMAT: &str = "dataset.image.format";
/// Synthetic image noise.
pub const DATASET_IMAGE_NOISE: &str = "dataset.image.noise";
/// Synthetic image source selection.
pub const DATASET_IMAGE_SOURCE: &str = "dataset.image.source";
/// Dataset-loader derivation regression namespace.
pub const DATASET_LOADER: &str = "dataset.loader";
/// Baseten whole-session subsample stream (`--trace-session-sample-ratio`).
pub const DATASET_LOADER_BASETEN_TRACE_SESSION_SAMPLING: &str =
    "dataset.loader.baseten_trace.session_sampling";
/// Random-pool dataset loading.
pub const DATASET_LOADER_RANDOM_POOL: &str = "dataset.loader.random_pool";
/// Random-pool loader entry sampling.
pub const DATASET_LOADER_RANDOM_POOL_SAMPLING: &str = "dataset.loader.random_pool.sampling";
/// ShareGPT dataset loading.
pub const DATASET_LOADER_SHAREGPT: &str = "dataset.loader.sharegpt";
/// Prompt corpus selection.
pub const DATASET_PROMPT_CORPUS: &str = "dataset.prompt.corpus";
/// Prompt length sampling.
pub const DATASET_PROMPT_LENGTH: &str = "dataset.prompt.length";
/// Prompt prefix selection.
pub const DATASET_PROMPT_PREFIX: &str = "dataset.prompt.prefix";
/// Synthetic ranking passage selection.
pub const DATASET_RANKINGS_PASSAGES: &str = "dataset.rankings.passages";
/// Synthetic ranking passage-token sampling.
pub const DATASET_RANKINGS_PASSAGES_TOKENS: &str = "dataset.rankings.passages.tokens";
/// Synthetic ranking query-token sampling.
pub const DATASET_RANKINGS_QUERY_TOKENS: &str = "dataset.rankings.query.tokens";
/// Random dataset-entry selection.
pub const DATASET_SAMPLER_RANDOM: &str = "dataset.sampler.random";
/// Dataset-entry shuffle ordering.
pub const DATASET_SAMPLER_SHUFFLE: &str = "dataset.sampler.shuffle";
/// Empirical synthesis sampling.
pub const DATASET_SYNTHESIS_EMPIRICAL_SAMPLER: &str = "dataset.synthesis.empirical_sampler";
/// General dataset synthesis sampling.
pub const DATASET_SYNTHESIS_SYNTHESIZER: &str = "dataset.synthesis.synthesizer";
/// Synthetic video audio selection.
pub const DATASET_VIDEO_AUDIO: &str = "dataset.video.audio";
/// Synthetic video noise.
pub const DATASET_VIDEO_NOISE: &str = "dataset.video.noise";
/// Root-trace arrival scheduling inside one graph phase.
pub const GRAPH_ARRIVAL: &str = "graph.arrival";
/// Graph node cancellation decisions inside one graph phase.
pub const GRAPH_NODE_CANCELLATION: &str = "graph.node.cancellation";
/// Worker-local split of graph node cancellation decisions.
pub const GRAPH_NODE_CANCELLATION_WORKER: &str = "graph.node.cancellation.worker";
/// Indexed graph-phase root used before deriving phase-local streams.
pub const GRAPH_PHASE: &str = "graph.phase";
/// Per-device deterministic DCGM telemetry generated by the mock server.
pub const MOCK_DCGM: &str = "mock.dcgm";
/// Mock-server error-injection decisions.
pub const MOCK_ERRORS: &str = "mock.errors";
/// Random-range-ratio live ISL/OSL sampling.
pub const MODELS_RANGE_RATIO_DISTRIBUTION: &str = "models.range_ratio.distribution";
/// Sequence-length pair sampling.
pub const MODELS_SEQUENCE_DISTRIBUTION: &str = "models.sequence.distribution";
/// Shared warm-prefix generation for the streaming synthesis format.
pub const STREAMING_SYNTHESIS_PREFIX: &str = "streaming.synthesis.prefix";
/// Per-record stream of the streaming synthesis format.
pub const STREAMING_SYNTHESIS_RECORD: &str = "streaming.synthesis.record";
/// Per-shard root of the streaming synthesis format.
pub const STREAMING_SYNTHESIS_SHARD: &str = "streaming.synthesis.shard";
/// Poisson ramp sampling: every ramp actuator (concurrency, prefill
/// concurrency, request rate) draws this one run-root stream, like the oracle.
pub const TIMING_RAMP_POISSON: &str = "timing.ramp.poisson";
/// Request-cancellation sampling.
pub const TIMING_REQUEST_CANCELLATION: &str = "timing.request.cancellation";
/// Worker-local root for request-cancellation sampling in scheduled sharding.
pub const TIMING_REQUEST_CANCELLATION_WORKER: &str = "timing.request.cancellation.worker";
/// Bartlett–Lewis request-arrival sampling.
pub const TIMING_REQUEST_BARTLETT_LEWIS_INTERVAL: &str = "timing.request.bartlett_lewis_interval";
/// Cox request-arrival sampling.
pub const TIMING_REQUEST_COX_INTERVAL: &str = "timing.request.cox_interval";
/// Gamma request-interval sampling.
pub const TIMING_REQUEST_GAMMA_INTERVAL: &str = "timing.request.gamma_interval";
/// Neyman–Scott request-arrival sampling.
pub const TIMING_REQUEST_NEYMAN_SCOTT_INTERVAL: &str = "timing.request.neyman_scott_interval";
/// Poisson request-interval sampling.
pub const TIMING_REQUEST_POISSON_INTERVAL: &str = "timing.request.poisson_interval";
/// Request-rate scheduler sampling.
pub const TIMING_REQUEST_RATE: &str = "timing.request_rate";

/// Every canonical stream name, in lexical order.
///
/// [`AGENT_LOADGEN_V1`] and [`DAG_THINK`] are excluded: they name derivation
/// families, not streams, and their stream names are built at run time by the
/// oracle contracts.
pub const ALL: &[&str] = &[
    COMPOSER_CONVERSATION_TURN_COUNT,
    COMPOSER_CONVERSATION_TURN_DELAY,
    COMPOSER_TURN_MAX_TOKENS,
    COMPOSER_TURN_MODEL_SELECTION,
    DATASET_AUDIO_DATA,
    DATASET_AUDIO_DURATION,
    DATASET_AUDIO_FORMAT,
    DATASET_CODING_CONTENT_CORPUS,
    DATASET_CODING_CONTENT_LENGTH,
    DATASET_CODING_CONTENT_PREFIX,
    DATASET_CODING_CONTENT_TEMPLATE,
    DATASET_IMAGE_DIMENSIONS,
    DATASET_IMAGE_FORMAT,
    DATASET_IMAGE_NOISE,
    DATASET_IMAGE_SOURCE,
    DATASET_LOADER,
    DATASET_LOADER_BASETEN_TRACE_SESSION_SAMPLING,
    DATASET_LOADER_RANDOM_POOL,
    DATASET_LOADER_RANDOM_POOL_SAMPLING,
    DATASET_LOADER_SHAREGPT,
    DATASET_PROMPT_CORPUS,
    DATASET_PROMPT_LENGTH,
    DATASET_PROMPT_PREFIX,
    DATASET_RANKINGS_PASSAGES,
    DATASET_RANKINGS_PASSAGES_TOKENS,
    DATASET_RANKINGS_QUERY_TOKENS,
    DATASET_SAMPLER_RANDOM,
    DATASET_SAMPLER_SHUFFLE,
    DATASET_SYNTHESIS_EMPIRICAL_SAMPLER,
    DATASET_SYNTHESIS_SYNTHESIZER,
    DATASET_VIDEO_AUDIO,
    DATASET_VIDEO_NOISE,
    GRAPH_ARRIVAL,
    GRAPH_NODE_CANCELLATION,
    GRAPH_NODE_CANCELLATION_WORKER,
    GRAPH_PHASE,
    MOCK_DCGM,
    MOCK_ERRORS,
    MODELS_RANGE_RATIO_DISTRIBUTION,
    MODELS_SEQUENCE_DISTRIBUTION,
    STREAMING_SYNTHESIS_PREFIX,
    STREAMING_SYNTHESIS_RECORD,
    STREAMING_SYNTHESIS_SHARD,
    TIMING_RAMP_POISSON,
    TIMING_REQUEST_BARTLETT_LEWIS_INTERVAL,
    TIMING_REQUEST_CANCELLATION,
    TIMING_REQUEST_CANCELLATION_WORKER,
    TIMING_REQUEST_COX_INTERVAL,
    TIMING_REQUEST_GAMMA_INTERVAL,
    TIMING_REQUEST_NEYMAN_SCOTT_INTERVAL,
    TIMING_REQUEST_POISSON_INTERVAL,
    TIMING_REQUEST_RATE,
];

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn canonical_names_are_sorted_unique_and_dotted() {
        assert!(ALL.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(ALL.iter().copied().collect::<HashSet<_>>().len(), ALL.len());
        assert!(ALL.iter().all(|name| name.contains('.')));
    }
}
