// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Order of metric keys in shared export artifacts.
//!
//! The pinned Python reference emits metrics in the order it computes them:
//! `graphlib` topological order over string-hash-ordered sets
//! (`MetricRegistry.create_dependency_order_for`), which depends on the run's
//! applicable metric set and on the string hash seed. Native exports reproduce
//! the reference's order under `PYTHONHASHSEED=0`, read from tables captured
//! from the pinned reference (`oracle_metric_order.json`, provenance inside)
//! and keyed by the reference's metric filters for the run
//! ([`reference_metric_filters`]).
//!
//! Per-record rows use the record processor's order for a valid or an error
//! record. Summaries compose the accumulator's order: scalar columns, then
//! list columns, each in first-ingested order (a valid record's metrics, then
//! an error record's), then the derived pass; failure-inflated `adj_*`
//! results follow at their base metric's position; then the injected tail
//! ([`REFERENCE_TRAILING_METRICS`]). Native-only metrics
//! ([`NATIVE_ONLY_METRICS`]) come after every metric the reference also
//! emits, so additive native output never reorders shared keys.
//!
//! A run whose filters the tables do not cover (an endpoint capability
//! combination no reference endpoint declares) and reference metrics an order
//! does not name keep their incoming (alphabetical) order after the ordered
//! ones.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock};

use crate::model::report::report_view::ReferenceMetricFilters;
use serde::Deserialize;

use crate::model::metrics::MetricsConfig;
use crate::model::metrics::capabilities::Capabilities;

/// Metric ids the native implementation emits that the pinned Python
/// reference registry and analyzers do not define.
///
/// These are intentional native extensions, not omissions. A tag listed here
/// has no oracle counterpart, so a cross-implementation comparison must not
/// expect it to appear in a reference run or a reference export.
///
/// Ten of them appear nowhere in the pinned reference at all — not in its
/// metric registry, its analyzers, its tests, or its documentation: the image
/// sample throughputs (`image_samples_per_second`,
/// `effective_image_samples_per_second`,
/// `effective_image_samples_per_second_per_user`,
/// `active_image_samples_per_second`) and `total_num_images`; the WebSocket
/// round-trip pair (`avg_round_trip_time`, `time_to_last_round_trip`); the
/// tool-call pair (`tool_call_count`, `tool_payload_tokens`); and
/// `network_adjusted_clamped_records`. The remaining entries are the native
/// (unprefixed) counterparts of the reference's per-vendor GPU
/// power/efficiency family, which the reference emits as `nvidia_*` / `amd_*`
/// tags (the reference's `_VENDOR_METRICS` table in its energy-efficiency
/// analyzer).
///
/// Tags are a public artifact contract. Never delete or renumber one to make a
/// comparison pass; label it here instead.
///
/// The full-response family (`full_decode_duration`,
/// `full_response_inter_token_latency`,
/// `full_response_output_token_throughput_per_user`) is deliberately absent:
/// the upstream oracle tip (`a56e9873`) registers all three as reference
/// record metrics (`decode_duration_metric.py`,
/// `inter_token_latency_metric.py`, `output_token_throughput_metrics.py`) and
/// declares them as `JsonExportData` fields, so they are reference metrics,
/// not native-only ones. The captured order tables predate them, so they fall
/// into the documented unnamed-reference bucket
/// ([`ExportRank::Reference`] at `usize::MAX`) and keep their incoming order
/// after the named ones.
///
/// `theoretical_prefix_cache_hit` is also deliberately absent: the oracle tip
/// (`a56e9873`) registers the `TheoreticalPrefixCacheAccumulator` plugin
/// (`theoretical_prefix_cache.py:21`, wired in
/// `plugins.yaml`) and emits it with no `console_group`
/// override, so it is a reference metric, not a native-only one.
pub const NATIVE_ONLY_METRICS: &[&str] = &[
    "active_image_samples_per_second",
    "average_gpu_power",
    "avg_round_trip_time",
    "effective_image_samples_per_second",
    "effective_image_samples_per_second_per_user",
    "energy_delay_product",
    "energy_per_output_token",
    "energy_per_request",
    "energy_per_total_token",
    "energy_per_user",
    "goodput_per_watt",
    "image_samples_per_second",
    "network_adjusted_clamped_records",
    "output_tokens_per_joule",
    "output_tps_per_watt",
    "performance_per_watt",
    "time_to_last_round_trip",
    "tool_call_count",
    "tool_payload_tokens",
    "total_gpu_energy",
    "total_gpu_power",
    "total_num_images",
];

/// Metrics the reference injects after its registry-computed results, in its
/// injection order: sweep-line curves, derived latency, network-adjusted
/// latency, replay send lag, then E2E normalized interactivity
/// (the reference's `_summarize_for_export_context`).
pub const REFERENCE_TRAILING_METRICS: &[&str] = &[
    "effective_concurrency",
    "effective_decode_throughput",
    "effective_prefill_throughput",
    "effective_decode_concurrency",
    "effective_prefill_concurrency",
    "effective_total_throughput",
    "effective_decode_throughput_per_user",
    "effective_prefill_throughput_per_user",
    "tokens_in_flight",
    "active_decode_throughput",
    "active_prefill_throughput",
    "active_decode_throughput_per_user",
    "active_prefill_throughput_per_user",
    "active_total_throughput",
    "credit_to_start_latency",
    "effective_latency",
    "adj_effective_latency",
    "network_rtt",
    "network_adjusted_request_latency",
    "network_adjusted_time_to_first_token",
    "network_adjusted_time_to_first_output_token",
    "replay_sched_lag_p50",
    "replay_sched_lag_p90",
    "replay_sched_lag_p99",
    "replay_sched_degraded",
    "e2e_normalized_interactivity_p75",
    "e2e_normalized_interactivity_p90",
];

/// Reference order tables captured from the pinned reference.
#[derive(Deserialize)]
struct OrderTables {
    /// Disallowed-flag dimensions; bit `i` of a filter mask.
    dimensions: Vec<String>,
    /// Every tag an order names.
    tags: Vec<String>,
    /// List-valued metrics (the accumulator's ragged columns).
    list_tags: Vec<String>,
    /// Distinct orders as indices into `tags`.
    orders: Vec<Vec<usize>>,
    /// `(mask, valid-record order, error-record order, derived order)`.
    keys: Vec<(u16, usize, usize, usize)>,
}

#[expect(
    clippy::expect_used,
    reason = "invariant: the order tables are a checked-in JSON asset embedded at compile time and parsed by the unit tests"
)]
static TABLES: LazyLock<OrderTables> = LazyLock::new(|| {
    serde_json::from_str(include_str!("oracle_metric_order.json"))
        .expect("embedded reference metric order tables are valid JSON")
});

/// Positions of every captured order, built once.
static ORDER_POSITIONS: LazyLock<Vec<Arc<Positions>>> = LazyLock::new(|| {
    (0..TABLES.orders.len())
        .map(|index| Arc::new(positions(order_tags(index))))
        .collect()
});

type Positions = HashMap<&'static str, usize>;

fn order_tags(index: usize) -> impl Iterator<Item = &'static str> {
    TABLES.orders[index]
        .iter()
        .map(|tag| TABLES.tags[*tag].as_str())
}

fn positions<'a>(tags: impl Iterator<Item = &'a str>) -> HashMap<&'a str, usize> {
    let mut positions = HashMap::new();
    for tag in tags {
        let next = positions.len();
        positions.entry(tag).or_insert(next);
    }
    positions
}

/// The reference's metric filters for a run (`BaseMetricsProcessor.get_filters`
/// at the pinned revision), derived from the native metrics configuration.
pub fn reference_metric_filters(config: &MetricsConfig) -> ReferenceMetricFilters {
    reference_record_metric_filters(config, config.use_server_token_count)
}

/// Reference ordering filters using the record's resolved count authority.
/// Ordering does not admit metrics; absent diagnostics remain absent.
pub fn reference_record_metric_filters(
    config: &MetricsConfig,
    uses_server_counts: bool,
) -> ReferenceMetricFilters {
    let caps = config.run_capabilities;
    let lacks = |capability: Capabilities| !caps.contains(capability);
    let mut mask = 0u16;
    for (bit, dimension) in TABLES.dimensions.iter().enumerate() {
        let disallowed = match dimension.as_str() {
            "produces_tokens_only" => lacks(Capabilities::OUTPUT_TOKENS),
            "tokenizes_input_only" => lacks(Capabilities::TOKENIZES_INPUT),
            "supports_audio_only" => lacks(Capabilities::AUDIO_INPUT),
            "supports_image_only" => lacks(Capabilities::IMAGE_INPUT),
            "produces_video_only" => lacks(Capabilities::VIDEO_OUTPUT),
            "streaming_only" => lacks(Capabilities::STREAMING),
            "usage_diff_only" => uses_server_counts,
            "fixed_schedule_only" => lacks(Capabilities::FIXED_SCHEDULE),
            "goodput" => config.slos.is_empty(),
            "disable_on_accuracy" => config.disable_on_accuracy,
            "experimental" => {
                !(config.visibility.dev_mode || config.visibility.show_experimental_metrics)
            }
            _ => false,
        };
        mask |= u16::from(disallowed) << bit;
    }
    ReferenceMetricFilters(mask)
}

fn order_key(filters: ReferenceMetricFilters) -> Option<&'static (u16, usize, usize, usize)> {
    TABLES
        .keys
        .binary_search_by_key(&filters.0, |key| key.0)
        .ok()
        .map(|index| &TABLES.keys[index])
}

/// Position class of a metric key in a shared export map, in emission order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ExportRank {
    /// A reference metric at this position of the run's reference order
    /// (`usize::MAX` when the order does not name it).
    Reference(usize),
    /// A reference failure-inflated `adj_*` result, at its base metric's
    /// reference position.
    Adjusted(usize),
    /// A reference-injected metric at this index of [`REFERENCE_TRAILING_METRICS`].
    Injected(usize),
    /// A metric only the native implementation emits.
    NativeOnly,
}

/// The reference's metric emission order for one export surface of a run.
#[derive(Debug, Clone, Default)]
pub struct MetricExportOrder {
    positions: Option<Arc<Positions>>,
}

impl MetricExportOrder {
    /// The record processor's computation order for one per-record row.
    pub fn record(filters: ReferenceMetricFilters, error_record: bool) -> Self {
        let positions = order_key(filters).map(|&(_, valid, error, _)| {
            Arc::clone(&ORDER_POSITIONS[if error_record { error } else { valid }])
        });
        Self { positions }
    }

    /// The accumulator's summary order before adjusted and injected results.
    pub fn summary(filters: ReferenceMetricFilters) -> Self {
        let positions = order_key(filters).map(|&(_, valid, error, derived)| {
            let lists: Vec<&str> = TABLES.list_tags.iter().map(String::as_str).collect();
            let ingested: Vec<&'static str> = {
                let valid: Vec<_> = order_tags(valid).collect();
                let extra: Vec<_> = order_tags(error)
                    .filter(|tag| !valid.contains(tag))
                    .collect();
                valid.into_iter().chain(extra).collect()
            };
            let scalars = ingested.iter().copied().filter(|tag| !lists.contains(tag));
            let columns = ingested.iter().copied().filter(|tag| lists.contains(tag));
            Arc::new(positions(scalars.chain(columns).chain(order_tags(derived))))
        });
        Self { positions }
    }

    /// The order for `filters` when known, else the stable stand-in.
    pub fn summary_for(filters: Option<ReferenceMetricFilters>) -> Self {
        filters.map(Self::summary).unwrap_or_default()
    }

    /// Whether the reference tables cover this run's filters.
    pub fn is_reference(&self) -> bool {
        self.positions.is_some()
    }

    /// The [`ExportRank`] of metric key `tag`.
    pub fn rank(&self, tag: &str) -> ExportRank {
        if is_native_only_metric(tag) {
            return ExportRank::NativeOnly;
        }
        if let Some(index) = REFERENCE_TRAILING_METRICS
            .iter()
            .position(|known| *known == tag)
        {
            return ExportRank::Injected(index);
        }
        if let Some(base) = tag.strip_prefix("adj_") {
            return ExportRank::Adjusted(self.position(base));
        }
        ExportRank::Reference(self.position(tag))
    }

    fn position(&self, tag: &str) -> usize {
        self.positions
            .as_ref()
            .and_then(|positions| positions.get(tag).copied())
            .unwrap_or(usize::MAX)
    }

    /// Stably sort `(tag, value)` entries into export order; entries of equal
    /// rank keep their incoming order.
    ///
    /// Cached keys: [`Self::rank`] scans both trailing tables and a position
    /// map, so ranking once per element rather than once per comparison keeps a
    /// per-record sort at O(n) rank calls instead of O(n log n).
    pub fn sort<T>(&self, entries: &mut [(String, T)]) {
        entries.sort_by_cached_key(|(tag, _)| self.rank(tag));
    }
}

/// True when `tag` is a native-only metric (see [`NATIVE_ONLY_METRICS`]).
pub fn is_native_only_metric(tag: &str) -> bool {
    NATIVE_ONLY_METRICS.contains(&tag)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::report::export_config::MetricVisibility;

    /// The native capabilities of the `chat` endpoint, streaming.
    fn chat_config() -> MetricsConfig {
        MetricsConfig {
            run_capabilities: Capabilities::STREAMING
                | Capabilities::OUTPUT_TOKENS
                | Capabilities::REASONING
                | Capabilities::TOKENIZES_INPUT
                | Capabilities::AUDIO_INPUT
                | Capabilities::IMAGE_INPUT,
            ..MetricsConfig::default()
        }
    }

    fn sorted(order: &MetricExportOrder, tags: &[&str]) -> Vec<String> {
        let mut entries: Vec<(String, ())> =
            tags.iter().map(|tag| ((*tag).to_owned(), ())).collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        order.sort(&mut entries);
        entries.into_iter().map(|(tag, ())| tag).collect()
    }

    #[test]
    fn tables_are_well_formed_and_cover_every_dimension() {
        let tables = &*TABLES;
        assert!(tables.keys.windows(2).all(|pair| pair[0].0 < pair[1].0));
        for &(_, valid, error, derived) in &tables.keys {
            for index in [valid, error, derived] {
                assert!(
                    tables.orders[index]
                        .iter()
                        .all(|tag| *tag < tables.tags.len())
                );
            }
        }
        // Every dimension is mapped (an unmapped one would silently never filter).
        let mapped = [
            "produces_tokens_only",
            "tokenizes_input_only",
            "supports_audio_only",
            "supports_image_only",
            "produces_video_only",
            "streaming_only",
            "usage_diff_only",
            "fixed_schedule_only",
            "goodput",
            "disable_on_accuracy",
            "experimental",
        ];
        for dimension in &tables.dimensions {
            assert!(mapped.contains(&dimension.as_str()), "{dimension}");
        }
    }

    #[test]
    fn chat_runs_resolve_to_the_reference_chat_filters() {
        let filters = reference_metric_filters(&chat_config());
        assert!(order_key(filters).is_some(), "{filters:?}");
        assert!(MetricExportOrder::record(filters, false).is_reference());
        // Non-streaming, server-counted, goodput, and developer variants too.
        let mut config = chat_config();
        config.run_capabilities.remove(Capabilities::STREAMING);
        config.use_server_token_count = true;
        config.visibility = MetricVisibility {
            dev_mode: true,
            ..MetricVisibility::default()
        };
        assert!(order_key(reference_metric_filters(&config)).is_some());
    }

    #[test]
    fn record_diagnostic_order_follows_authority_not_run_default() {
        for run_default in [false, true] {
            let mut config = chat_config();
            config.use_server_token_count = run_default;
            let client =
                MetricExportOrder::record(reference_record_metric_filters(&config, false), false);
            let server =
                MetricExportOrder::record(reference_record_metric_filters(&config, true), false);
            assert!(
                matches!(client.rank("usage_prompt_tokens_diff_pct"), ExportRank::Reference(index) if index < usize::MAX)
            );
            assert_eq!(
                server.rank("usage_prompt_tokens_diff_pct"),
                ExportRank::Reference(usize::MAX)
            );
        }
    }

    #[test]
    fn accuracy_mode_sets_the_disable_on_accuracy_filter_dimension() {
        // The captured tables carry a `disable_on_accuracy` dimension (bit 9);
        // an accuracy run must select the order captured for it, which is not
        // the non-accuracy order with two keys removed.
        let mut config = chat_config();
        let plain = reference_metric_filters(&config);
        assert_eq!(plain.0 & (1 << 9), 0, "{plain:?}");
        config.disable_on_accuracy = true;
        let accuracy = reference_metric_filters(&config);
        assert_eq!(accuracy.0 & (1 << 9), 1 << 9, "{accuracy:?}");
        assert_ne!(accuracy, plain);
        // Both filter sets are covered by the captured tables.
        assert!(order_key(plain).is_some(), "{plain:?}");
        assert!(order_key(accuracy).is_some(), "{accuracy:?}");
    }

    #[test]
    fn record_order_is_the_captured_reference_order() {
        let filters = reference_metric_filters(&chat_config());
        let &(_, valid, _, _) = order_key(filters).unwrap();
        let expected: Vec<&str> = order_tags(valid).collect();
        let order = MetricExportOrder::record(filters, false);
        let mut reversed = expected.clone();
        reversed.reverse();
        assert_eq!(sorted(&order, &reversed), expected);
    }

    #[test]
    fn streaming_chat_record_order_matches_the_real_reference_processor() {
        // `_setup_metrics(RECORD, AGGREGATE, exclude_error_metrics=True)` for
        // chat, streaming, client token counts, no SLOs, no developer metrics,
        // and no fixed-schedule phase. The complete applicable metric set is
        // sorted before restricting this view to six display metrics.
        let order = MetricExportOrder::record(reference_metric_filters(&chat_config()), false);
        assert_eq!(
            sorted(
                &order,
                &[
                    "output_token_throughput_per_user",
                    "inter_token_latency",
                    "e2e_output_token_throughput",
                    "prefill_throughput_per_user",
                    "request_latency",
                    "time_to_first_token",
                ]
            ),
            [
                "time_to_first_token",
                "request_latency",
                "prefill_throughput_per_user",
                "inter_token_latency",
                "e2e_output_token_throughput",
                "output_token_throughput_per_user",
            ]
        );
    }

    #[test]
    fn summary_order_places_lists_after_scalars_then_derived_then_tails() {
        let filters = reference_metric_filters(&chat_config());
        let order = MetricExportOrder::summary(filters);
        let got = sorted(
            &order,
            &[
                "tool_call_count",
                "e2e_normalized_interactivity_p75",
                "adj_request_latency",
                "effective_latency",
                "request_throughput",
                "inter_chunk_latency",
                "request_latency",
            ],
        );
        let at = |tag: &str| got.iter().position(|t| t == tag).unwrap();
        // Derived (`request_throughput`) follows the list column, which
        // follows the scalar record metric.
        assert!(at("request_latency") < at("inter_chunk_latency"));
        assert!(at("inter_chunk_latency") < at("request_throughput"));
        // Adjusted at its base position, then the injected tail, native last.
        assert!(at("request_latency") < at("adj_request_latency"));
        assert!(at("request_throughput") < at("effective_latency"));
        assert!(at("effective_latency") < at("e2e_normalized_interactivity_p75"));
        assert_eq!(got.last().unwrap(), "tool_call_count");
    }

    #[test]
    fn uncovered_filters_keep_the_incoming_order_before_tails() {
        // `MetricsConfig::default()` claims every capability, a combination no
        // reference endpoint declares.
        let order =
            MetricExportOrder::record(reference_metric_filters(&MetricsConfig::default()), false);
        assert!(!order.is_reference());
        assert_eq!(
            sorted(
                &order,
                &[
                    "full_decode_duration",
                    "request_latency",
                    "effective_latency",
                    "adj_request_latency",
                    "inter_token_latency",
                    "tool_call_count",
                ]
            ),
            [
                "full_decode_duration",
                "inter_token_latency",
                "request_latency",
                "adj_request_latency",
                "effective_latency",
                "tool_call_count",
            ]
        );
    }

    /// The full-response family is a reference metric family at the oracle tip
    /// (`a56e9873`), so it must not be ranked native-only. The captured order
    /// tables predate it, which places it in the documented unnamed-reference
    /// bucket: after every named reference metric, before the adjusted and
    /// injected tails. The CSV's alphabetical tag sort is what actually places
    /// `Full Decode Duration` between `E2E Output Token Throughput` and
    /// `HTTP Blocked`.
    #[test]
    fn full_response_family_is_a_reference_metric_not_native_only() {
        for tag in [
            "full_decode_duration",
            "full_response_inter_token_latency",
            "full_response_output_token_throughput_per_user",
        ] {
            assert!(!is_native_only_metric(tag), "{tag}");
        }
        let order = MetricExportOrder::summary(reference_metric_filters(&chat_config()));
        for tag in [
            "full_decode_duration",
            "full_response_inter_token_latency",
            "full_response_output_token_throughput_per_user",
        ] {
            assert_eq!(order.rank(tag), ExportRank::Reference(usize::MAX), "{tag}");
        }
        // After the named reference metric, before the injected tail.
        let got = sorted(
            &order,
            &[
                "full_decode_duration",
                "request_latency",
                "effective_latency",
            ],
        );
        assert_eq!(
            got,
            [
                "request_latency",
                "full_decode_duration",
                "effective_latency"
            ]
        );
    }

    #[test]
    fn every_listed_metric_is_a_catalog_metric() {
        for tag in NATIVE_ONLY_METRICS {
            assert!(
                crate::model::report::metric_tag::MetricTagId::resolve(tag).is_some(),
                "{tag}"
            );
        }
        for tag in REFERENCE_TRAILING_METRICS
            .iter()
            .filter(|tag| !tag.starts_with("adj_"))
        {
            assert!(
                crate::model::report::metric_tag::MetricTagId::resolve(tag).is_some(),
                "{tag}"
            );
        }
    }

    #[test]
    fn theoretical_prefix_cache_hit_is_a_reference_metric() {
        // The oracle tip registers `TheoreticalPrefixCacheAccumulator` as a
        // plugin (`theoretical_prefix_cache`) and
        // emits it with the default console group, so it is reference-emitted.
        assert!(!is_native_only_metric("theoretical_prefix_cache_hit"));
        let order = MetricExportOrder::record(reference_metric_filters(&chat_config()), false);
        assert!(matches!(
            order.rank("theoretical_prefix_cache_hit"),
            ExportRank::Reference(_)
        ));
        // The reference CSV sorts rows by tag; native trails its native-only
        // rows. A reference metric must keep its alphabetical position.
        let mut rows = vec![
            "time_to_first_token",
            "theoretical_prefix_cache_hit",
            "request_latency",
        ];
        rows.sort_unstable();
        rows.sort_by_key(|tag| is_native_only_metric(tag));
        assert_eq!(
            rows,
            [
                "request_latency",
                "theoretical_prefix_cache_hit",
                "time_to_first_token",
            ]
        );
    }
}
