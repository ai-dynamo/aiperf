// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Metric definitions: identity, units, display, and SLA policy.

use crate::model::report::units::MetricValueType;
use crate::model::report::units::Unit;
use std::collections::HashMap;
use std::sync::LazyLock;

// Re-export the O(1) exhaustive per-tag lookup so the unified `definitions`
// facade exposes both the tag-keyed and the id-keyed lookup from one path.
pub use crate::model::metrics::catalog::metric_definition;

/// A static description of a metric: identity, units, display, and SLA policy.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Definition {
    /// Stable identifier for the metric.
    pub id: &'static str,
    /// Full human-readable header.
    pub header: &'static str,
    /// Optional shortened header.
    pub short_header: Option<&'static str>,
    /// Whether the short header omits the unit suffix.
    pub short_header_hide_unit: bool,
    /// Native (math/SLA) unit of the metric.
    pub unit: Unit,
    /// Optional preferred display unit.
    pub display_unit: Option<Unit>,
    /// Optional ordering hint for display.
    pub display_order: Option<u32>,
    /// Whether larger values are better for SLA comparisons.
    pub larger_is_better: bool,
    /// Shape of values emitted by the metric.
    pub value_type: MetricValueType,
}

impl Definition {
    /// Returns the display unit, falling back to the native unit when unset.
    pub fn effective_display_unit(&self) -> Unit {
        self.display_unit.unwrap_or(self.unit)
    }

    /// Returns whether `value` satisfies `threshold` given the metric's direction.
    pub fn passes_threshold(&self, value: f64, threshold: f64) -> bool {
        if self.larger_is_better {
            value >= threshold
        } else {
            value <= threshold
        }
    }

    /// Formats a raw value according to the metric's value type.
    pub fn format_value(&self, value: f64) -> String {
        match self.value_type {
            MetricValueType::Int => format!("{}", value.round() as i64),
            _ => format!("{value:.2}"),
        }
    }
}

/// Base-concept [`Definition`]s for the `--dry-run` dataset analysis outputs.
///
/// Each id is fully namespaced under `analyzer.*` and is registered verbatim in
/// the metric registry. The dataset-analysis CSV writer composes concrete row
/// names from these base concepts and reads their fields from here. The per-turn
/// concepts back the parameterized `turn<N>_<suffix>` resolution rule in
/// [`resolve`].
pub static ANALYZER_DEFINITIONS: &[Definition] = &[
    Definition {
        id: "analyzer.isl",
        header: "Input Sequence Length",
        short_header: Some("isl"),
        short_header_hide_unit: true,
        unit: Unit::Token,
        display_unit: None,
        display_order: None,
        larger_is_better: false,
        value_type: MetricValueType::Int,
    },
    Definition {
        id: "analyzer.osl",
        header: "Output Sequence Length",
        short_header: Some("osl"),
        short_header_hide_unit: true,
        unit: Unit::Token,
        display_unit: None,
        display_order: None,
        larger_is_better: false,
        value_type: MetricValueType::Int,
    },
    Definition {
        id: "analyzer.total",
        header: "Total Sequence Length",
        short_header: Some("total"),
        short_header_hide_unit: true,
        unit: Unit::Token,
        display_unit: None,
        display_order: None,
        larger_is_better: false,
        value_type: MetricValueType::Int,
    },
    Definition {
        id: "analyzer.isl_osl_ratio",
        header: "Input/Output Sequence Length Ratio",
        short_header: Some("isl_osl_ratio"),
        short_header_hide_unit: true,
        unit: Unit::Ratio,
        display_unit: None,
        display_order: None,
        larger_is_better: false,
        value_type: MetricValueType::Float,
    },
    Definition {
        id: "analyzer.turns_per_conversation",
        header: "Turns Per Conversation",
        short_header: Some("turns_per_conversation"),
        short_header_hide_unit: true,
        unit: Unit::Count,
        display_unit: None,
        display_order: None,
        larger_is_better: false,
        value_type: MetricValueType::Int,
    },
    Definition {
        id: "analyzer.per_turn_isl",
        header: "Per-Turn Input Sequence Length",
        short_header: Some("isl"),
        short_header_hide_unit: true,
        unit: Unit::Token,
        display_unit: None,
        display_order: None,
        larger_is_better: false,
        value_type: MetricValueType::Int,
    },
    Definition {
        id: "analyzer.per_turn_osl",
        header: "Per-Turn Output Sequence Length",
        short_header: Some("osl"),
        short_header_hide_unit: true,
        unit: Unit::Token,
        display_unit: None,
        display_order: None,
        larger_is_better: false,
        value_type: MetricValueType::Int,
    },
    Definition {
        id: "analyzer.per_turn_think_time_ms",
        header: "Per-Turn Authored Think Time",
        short_header: Some("think_time_ms"),
        short_header_hide_unit: true,
        unit: Unit::Millisecond,
        display_unit: None,
        display_order: None,
        larger_is_better: false,
        value_type: MetricValueType::Float,
    },
    Definition {
        id: "analyzer.queue_delay_ms",
        header: "Queue Delay",
        short_header: Some("queue_delay_ms"),
        short_header_hide_unit: true,
        unit: Unit::Millisecond,
        display_unit: None,
        display_order: None,
        larger_is_better: false,
        value_type: MetricValueType::Float,
    },
];

/// Registry of every [`Definition`] keyed by its public, namespaced id.
///
/// Built once (config/render-time only; never touched on a per-record path) from
/// the static metric `CATALOG` and analyzer definitions. Metric ids are
/// namespaced `aiperf.<tag>` at map-build time; fully namespaced analyzer ids
/// are inserted verbatim.
static REGISTRY: LazyLock<HashMap<String, &'static Definition>> = LazyLock::new(|| {
    let mut map: HashMap<String, &'static Definition> = HashMap::new();
    for spec in crate::model::metrics::catalog::CATALOG.iter() {
        // Metric ids are the bare tag key (e.g. "request_latency"); namespace them.
        map.insert(format!("aiperf.{}", spec.def.id), &spec.def);
    }

    // Analyzer ids are already fully namespaced (`analyzer.*`).
    for def in ANALYZER_DEFINITIONS {
        map.insert(def.id.to_string(), def);
    }

    map
});

/// Looks up a [`Definition`] by its exact public id (namespaced id or alias).
///
/// Config/render-time only — never called on a per-record or per-token path.
pub fn definition(id: &str) -> Option<&'static Definition> {
    REGISTRY.get(id).copied()
}

/// Resolves a concrete output name to its [`Definition`].
///
/// First tries an exact [`definition`] lookup. Otherwise `name` — with or
/// without the `analyzer.` namespace — is matched against every row-name shape
/// the dataset-analysis CSV composes from an analyzer base concept
/// (the results crate's `dataset_analysis.rs`):
///
/// - `turn<N>_<token>` (N = digits) → `analyzer.per_turn_<token>`;
/// - `conv[<id>]_<token>` → `analyzer.<token>`;
/// - bare `<token>` → `analyzer.<token>`.
///
/// `<token>` is the base definition's `short_header`, which is what the CSV
/// writer composes each row name from, so a candidate is accepted only when its
/// `short_header` equals the token. That keeps the rule an exact inverse of the
/// writer: a bare `per_turn_isl` (never emitted) does not resolve.
/// Config/render-time only.
pub fn resolve(name: &str) -> Option<&'static Definition> {
    if let Some(def) = definition(name) {
        return Some(def);
    }
    let row = name.strip_prefix("analyzer.").unwrap_or(name);
    if let Some(rest) = row.strip_prefix("turn")
        && let Some((digits, token)) = rest.split_once('_')
        && !digits.is_empty()
        && digits.bytes().all(|b| b.is_ascii_digit())
    {
        return analyzer_row_base(&format!("analyzer.per_turn_{token}"), token);
    }
    if let Some(rest) = row.strip_prefix("conv[")
        && let Some((_, token)) = rest.rsplit_once("]_")
    {
        return analyzer_row_base(&format!("analyzer.{token}"), token);
    }
    analyzer_row_base(&format!("analyzer.{row}"), row)
}

/// The analyzer base definition registered under `id`, when its CSV row-name
/// token (`short_header`) is exactly `token`.
fn analyzer_row_base(id: &str, token: &str) -> Option<&'static Definition> {
    definition(id).filter(|def| !token.is_empty() && def.short_header == Some(token))
}

/// Returns every registered [`Definition`] (unordered).
pub fn all_definitions() -> Vec<&'static Definition> {
    REGISTRY.values().copied().collect()
}

/// Returns every registered public id, sorted.
pub fn ids_sorted() -> Vec<String> {
    let mut ids: Vec<String> = REGISTRY.keys().cloned().collect();
    ids.sort();
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    fn def_fixture() -> Definition {
        Definition {
            id: "test.metric",
            header: "Test Metric",
            short_header: None,
            short_header_hide_unit: false,
            unit: Unit::Count,
            display_unit: None,
            display_order: None,
            larger_is_better: false,
            value_type: MetricValueType::Float,
        }
    }

    #[test]
    fn passes_threshold_respects_direction() {
        let smaller = Definition {
            larger_is_better: false,
            ..def_fixture()
        };
        let larger = Definition {
            larger_is_better: true,
            ..def_fixture()
        };
        assert!(smaller.passes_threshold(5.0, 10.0));
        assert!(!smaller.passes_threshold(15.0, 10.0));
        assert!(larger.passes_threshold(15.0, 10.0));
        assert!(!larger.passes_threshold(5.0, 10.0));
    }

    #[test]
    fn effective_display_unit_falls_back_to_native() {
        let d = def_fixture();
        assert_eq!(d.effective_display_unit(), d.unit);
    }

    #[test]
    fn definition_lookup_by_namespaced_id() {
        use crate::model::report::metric_tag::MetricTagId;
        let d = definition("aiperf.request_latency").expect("known id");
        assert_eq!(
            d.header,
            metric_definition(MetricTagId::RequestLatency).header
        );
        assert!(definition("does.not.exist").is_none());
    }

    #[test]
    fn facade_path_resolves() {
        // Confirms the unified facade re-export compiles and points at the same data.
        assert!(crate::model::metrics::definitions::definition("aiperf.request_latency").is_some());
    }

    #[test]
    fn resolve_maps_every_dataset_analysis_row_shape_to_its_base() {
        // Every row-name shape the dataset-analysis CSV writer composes from an
        // analyzer base `short_header`, with and without the `analyzer.`
        // namespace, resolves to that base definition.
        for (name, base) in [
            ("turn0_isl", "analyzer.per_turn_isl"),
            ("turn12_think_time_ms", "analyzer.per_turn_think_time_ms"),
            ("analyzer.turn3_osl", "analyzer.per_turn_osl"),
            ("turns_per_conversation", "analyzer.turns_per_conversation"),
            ("isl", "analyzer.isl"),
            ("osl", "analyzer.osl"),
            ("total", "analyzer.total"),
            ("isl_osl_ratio", "analyzer.isl_osl_ratio"),
            ("queue_delay_ms", "analyzer.queue_delay_ms"),
            ("conv[a]_isl", "analyzer.isl"),
            ("conv[session-7]_osl", "analyzer.osl"),
            // A conversation id may itself contain `]_`; the token is the
            // text after the last one.
            ("conv[x]_y]_isl", "analyzer.isl"),
            ("analyzer.conv[a]_osl", "analyzer.osl"),
        ] {
            assert_eq!(
                resolve(name).map(|d| d.id),
                Some(base),
                "{name:?} must resolve to {base:?}"
            );
        }
    }

    #[test]
    fn resolve_rejects_names_the_csv_writer_never_composes() {
        for name in [
            // The base id's own suffix is not the emitted token.
            "per_turn_isl",
            "conv[a]_per_turn_isl",
            "turn0_zz_no_such_suffix",
            "turn0_",
            "turnx_isl",
            "conv[a]_",
            "conv[a]isl",
            "aiperf.isl",
            "zz_no_such_metric_zz",
            "",
        ] {
            assert!(
                resolve(name).is_none(),
                "{name:?} must not resolve; got {:?}",
                resolve(name).map(|d| d.id)
            );
        }
    }

    /// Pins the full public definition-id set (metric `aiperf.*` ids plus
    /// `analyzer.*` ids) as an accepted `insta` snapshot. This is the id
    /// contract: any addition, removal, or rename of a registered id changes
    /// the snapshot and fails review.
    ///
    /// CI LOCK: drift FAILS the test rather than silently rewriting the
    /// accepted `.snap`. insta's non-rewriting update modes — the `auto`
    /// default, plus `no`, `new`, and `unseen` — all fail on a changed
    /// snapshot; only `always`/`force` rewrite it, and
    /// [`definition_ids_snapshot_lock_rejects_drift`] rejects those below, so
    /// no `INSTA_UPDATE=no` env var is set in CI or the Makefile. The
    /// committed `.snap` is the source of truth; regenerate deliberately with
    /// `cargo insta review`/`accept` only when an id change is intended.
    ///
    /// SPDX NOTE: the generated `.snap` carries NO SPDX header — insta's
    /// snapshot parser does not tolerate leading comment lines before its
    /// `---` metadata block (it treats the file as empty and the test fails).
    /// The license attribution lives here, on the generating test, instead.
    /// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION &
    /// AFFILIATES. All rights reserved. SPDX-License-Identifier: Apache-2.0
    #[test]
    fn definition_ids_snapshot() {
        insta::assert_json_snapshot!(crate::model::metrics::definition::ids_sorted());
    }

    /// Proves the [`definition_ids_snapshot`] lock actually rejects drift
    /// rather than absorbing it. Setting `INSTA_UPDATE=no` is not
    /// self-verifying: if the accepted `.snap` were stale, empty, or written
    /// in a shape the comparison never reads, the lock would pass on any id
    /// set at all. This asserts both halves — the committed snapshot really
    /// carries today's id list, and a single added id changes the compared
    /// bytes — plus that the ambient update mode is not one that rewrites the
    /// accepted snapshot in place.
    #[test]
    fn definition_ids_snapshot_lock_rejects_drift() {
        const ACCEPTED: &str = include_str!(
            "snapshots/aiperf_core__model__metrics__definition__tests__definition_ids_snapshot.snap"
        );
        // The `.snap` is a YAML metadata block, `---`, then the JSON body.
        let body = ACCEPTED
            .split("---")
            .nth(2)
            .expect("snapshot has a `---`-delimited metadata block")
            .trim();

        let ids = crate::model::metrics::definition::ids_sorted();
        let current = serde_json::to_string_pretty(&ids).expect("serialize current ids");
        assert_eq!(
            body, current,
            "committed definition-ids snapshot does not match `ids_sorted()`; \
             the lock is comparing against stale bytes"
        );

        let mut drifted = ids;
        drifted.push("aiperf.__drift_probe__".to_string());
        drifted.sort();
        let drifted = serde_json::to_string_pretty(&drifted).expect("serialize drifted ids");
        assert_ne!(
            body, drifted,
            "adding an id left the compared bytes unchanged; the snapshot \
             comparison is not reading the id set"
        );

        // `always`/`force` make insta overwrite the accepted `.snap` instead of
        // failing. `no`, `new`, `unseen`, and the `auto` default all fail.
        let mode = std::env::var("INSTA_UPDATE").unwrap_or_else(|_| "auto".to_string());
        assert!(
            matches!(mode.as_str(), "no" | "auto" | "new" | "unseen"),
            "INSTA_UPDATE={mode} rewrites accepted snapshots; the id contract is unenforced"
        );
        assert_ne!(
            std::env::var("INSTA_FORCE_UPDATE").ok().as_deref(),
            Some("1"),
            "INSTA_FORCE_UPDATE=1 rewrites accepted snapshots; the id contract is unenforced"
        );
    }
}
