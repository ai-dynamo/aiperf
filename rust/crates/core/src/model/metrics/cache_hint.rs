// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Detect when a server reports token usage but not prompt-cache reads.
//!
//! Port of the oracle's cache-reporting hint. A server
//! that supports prefix/KV caching but has not been told to report
//! `usage.prompt_tokens_details.cached_tokens` produces empty prompt-cache
//! metrics that look like a bug. One shared message and one per-record
//! definition feed both the mid-run warn-once (per `RunCapture`, matching the
//! oracle's per-accumulator instance) and the end-of-run console panel.

use crate::model::metrics::RecordIngest;

/// Byte-identical to the oracle's `CACHE_REPORTING_HINT`.
pub const CACHE_REPORTING_HINT: &str = "Token usage is reported but no prompt-cache read tokens were seen (usage.prompt_tokens_details.cached_tokens absent). If your server uses prefix/KV caching, enable cache reporting so AIPerf can populate the prompt-cache metrics: vLLM --enable-prompt-tokens-details, SGLang --enable-cache-report (TRT-LLM reports it by default).";

/// Whether one completed record reports prompt tokens but no cache reads.
///
/// A cache-read value of 0 (caching on, no hits) counts as reported; only an
/// absent value (cache reporting off) triggers the hint.
pub fn usage_without_cache_in_record(ingest: &RecordIngest) -> bool {
    ingest.usage.prompt_tokens.is_some() && ingest.usage.prompt_cache_read_tokens.is_none()
}

#[cfg(test)]
mod tests {
    use crate::model::report::metric_tag::MetricTagId;

    use super::*;
    use crate::model::metrics::Phase;

    #[test]
    fn hint_text_is_byte_identical_to_the_oracle() {
        // `CACHE_REPORTING_HINT` must match the reference text byte-for-byte (pinned ai-dynamo/aiperf @ 62510dc2b).
        assert_eq!(
            CACHE_REPORTING_HINT,
            "Token usage is reported but no prompt-cache read tokens were seen \
             (usage.prompt_tokens_details.cached_tokens absent). If your server uses \
             prefix/KV caching, enable cache reporting so AIPerf can populate the \
             prompt-cache metrics: vLLM --enable-prompt-tokens-details, SGLang \
             --enable-cache-report (TRT-LLM reports it by default)."
        );
    }

    #[test]
    fn record_predicate_matches_oracle_semantics() {
        let mut ingest = RecordIngest::minimal(1_000_000, 2_000_000, Phase::Profiling);

        // No usage at all: nothing reported, no hint.
        assert!(!usage_without_cache_in_record(&ingest));

        // Prompt tokens reported without cache reads: hint.
        ingest.usage.prompt_tokens = Some(12);
        assert!(usage_without_cache_in_record(&ingest));

        // A reported cache-read of 0 counts as reported: no hint.
        ingest.usage.prompt_cache_read_tokens = Some(0);
        assert!(!usage_without_cache_in_record(&ingest));

        // Cache reads reported without prompt tokens: no hint.
        ingest.usage.prompt_tokens = None;
        ingest.usage.prompt_cache_read_tokens = Some(5);
        assert!(!usage_without_cache_in_record(&ingest));
    }

    #[test]
    fn oracle_tag_spellings_resolve_in_the_native_catalog() {
        // The mid-run predicate reads typed usage fields; the end-of-run
        // predicate keys the report by these stable tag spellings, which must
        // match the oracle's metric tags.
        assert!(MetricTagId::resolve("usage_prompt_tokens").is_some());
        assert!(MetricTagId::resolve("usage_prompt_cache_read_tokens").is_some());
        assert!(MetricTagId::resolve("total_usage_prompt_tokens").is_some());
        assert!(MetricTagId::resolve("total_usage_prompt_cache_read_tokens").is_some());
    }
}
