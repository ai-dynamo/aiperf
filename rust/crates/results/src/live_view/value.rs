// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lossless JSON carriers for full-width integers.
//!
//! JavaScript numbers are IEEE-754 doubles: a `u64` cursor or an `i64`
//! nanosecond timestamp above `2^53` rounds silently once `JSON.parse` sees it.
//! Every identifier, cursor, revision, and nanosecond timestamp in this
//! contract therefore crosses the boundary as a decimal string. Only bounded
//! display values (metric statistics, percentages, durations in seconds) are
//! JSON numbers.

use std::collections::BTreeMap;
use std::fmt;

use aiperf_core::protocol::runner_v2::MetricSum;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// A `u64` that serializes as a decimal string.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct DecimalU64(pub u64);

impl DecimalU64 {
    /// The wrapped value.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl From<u64> for DecimalU64 {
    fn from(value: u64) -> Self {
        Self(value)
    }
}

impl fmt::Display for DecimalU64 {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

impl Serialize for DecimalU64 {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.0.to_string())
    }
}

impl<'de> Deserialize<'de> for DecimalU64 {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        text.parse::<u64>()
            .map(Self)
            .map_err(|_| serde::de::Error::custom("expected a decimal u64 string"))
    }
}

/// An `i64` that serializes as a decimal string.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct DecimalI64(pub i64);

impl DecimalI64 {
    /// The wrapped value.
    #[must_use]
    pub const fn get(self) -> i64 {
        self.0
    }
}

impl From<i64> for DecimalI64 {
    fn from(value: i64) -> Self {
        Self(value)
    }
}

impl fmt::Display for DecimalI64 {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

impl Serialize for DecimalI64 {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.0.to_string())
    }
}

impl<'de> Deserialize<'de> for DecimalI64 {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        text.parse::<i64>()
            .map(Self)
            .map_err(|_| serde::de::Error::custom("expected a decimal i64 string"))
    }
}

/// Maximum characters retained from one diagnostic key or detail.
const MAX_DIAGNOSTIC_CHARS: usize = 256;
const DIAGNOSTIC_PREFIX_CHARS: usize = 64;

/// Characters available after the leading context and ellipsis in a bounded
/// diagnostic. Nested error constructors compose their cause and path within
/// this suffix so the outer bound cannot discard them.
pub const DIAGNOSTIC_SUFFIX_CHARS: usize = MAX_DIAGNOSTIC_CHARS - DIAGNOSTIC_PREFIX_CHARS - 1;

/// Bound diagnostic text without allowing one hostile key to exceed a frame.
/// When truncation is necessary, retain the leading context and terminal cause
/// with an ellipsis between them. Truncation is by Unicode scalar value, never
/// a byte slice, so an oversized key cannot displace the statistic path or
/// explanation at the end of the diagnostic.
#[must_use]
pub fn bounded_diagnostic_text(value: &str) -> String {
    bounded_diagnostic_text_with_limit(value, MAX_DIAGNOSTIC_CHARS)
}

/// Bound diagnostic text to `max_chars`, retaining both ends when it must be
/// truncated. Nested error constructors use smaller budgets for the serializer
/// cause and path so their composition still fits the outer diagnostic budget.
///
/// # Panics
///
/// Panics when `max_chars < 4`, because the bounded representation needs a
/// prefix, suffix, and ellipsis. Callers use fixed budgets above that minimum.
#[must_use]
pub fn bounded_diagnostic_text_with_limit(value: &str, max_chars: usize) -> String {
    assert!(max_chars >= 4, "a diagnostic budget retains both ends");
    let character_count = value.chars().count();
    if character_count <= max_chars {
        return value.to_owned();
    }
    let prefix_chars = DIAGNOSTIC_PREFIX_CHARS.min((max_chars - 1) / 3);
    let prefix: String = value.chars().take(prefix_chars).collect();
    let suffix: String = value
        .chars()
        .skip(character_count - (max_chars - prefix_chars - 1))
        .collect();
    format!("{prefix}…{suffix}")
}

/// Render a diagnostic map key as bounded JSON, preserving escapes without
/// allowing an attacker-sized nested key to make its own error unencodable.
#[must_use]
pub fn bounded_json_key(value: &str) -> String {
    let bounded = bounded_diagnostic_text(value);
    serde_json::to_string(&bounded).unwrap_or_else(|_| "\"<unrepresentable>\"".to_owned())
}

/// Keep a finite observed field and represent a non-finite peer value as absent.
///
/// Reducers apply this per field so one bad number cannot make the whole view
/// unserializable. The serializers below remain the defensive boundary for a
/// view constructed without a reducer.
pub(crate) fn finite_observation(value: Option<f64>) -> Option<f64> {
    value.filter(|number| number.is_finite())
}

/// A display statistic that is either an observed finite number or absent.
///
/// Serialization refuses non-finite values rather than emitting `null` for
/// them: an unobservable statistic is absent, never a fabricated zero, and a
/// non-finite producer value is a contract violation the encoder reports.
pub fn serialize_finite<S: Serializer>(
    value: &Option<f64>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match value {
        None => serializer.serialize_none(),
        Some(number) if number.is_finite() => serializer.serialize_some(number),
        Some(_) => Err(serde::ser::Error::custom(
            "view statistics must be finite or absent",
        )),
    }
}

/// A required display statistic that must be finite.
pub fn serialize_finite_number<S: Serializer>(
    value: &f64,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    if value.is_finite() {
        serializer.serialize_f64(*value)
    } else {
        Err(serde::ser::Error::custom(
            "view statistics must be finite or absent",
        ))
    }
}

/// A map of display statistics whose values must all be finite.
pub fn serialize_finite_map<S: Serializer>(
    values: &BTreeMap<String, f64>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    if values.values().all(|value| value.is_finite()) {
        values.serialize(serializer)
    } else {
        let key = values
            .iter()
            .find_map(|(key, value)| (!value.is_finite()).then_some(key))
            .map_or_else(|| "\"<unknown>\"".to_owned(), |key| bounded_json_key(key));
        Err(serde::ser::Error::custom(format!(
            "non-finite map key {key}: view statistics must be finite or absent"
        )))
    }
}

/// An optional observation sum whose floating-point form must be finite.
pub fn serialize_finite_sum<S: Serializer>(
    value: &Option<MetricSum>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match value {
        None => serializer.serialize_none(),
        Some(MetricSum::Float(number)) if !number.is_finite() => Err(serde::ser::Error::custom(
            "view statistics must be finite or absent",
        )),
        Some(sum) => serializer.serialize_some(sum),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::live_view::envelope::{LiveFrame, SnapshotPart, SnapshotPayload};
    use crate::live_view::error::LiveViewError;
    use crate::live_view::identity::{LiveIdentity, SubjectKind};
    use crate::live_view::sweep::{
        BestTrial, CellStat, PlannerVerdict, SlaFilter, SweepRunRow, SweepRunState, SweepView,
    };
    use crate::live_view::view::{
        GpuMetricRow, MetricRow, MetricScope, PhaseStats, RunView, SeriesValues, WorkerHealth,
        WorkerRow,
    };

    fn assert_non_finite_rejected<T: Serialize>(value: &T) {
        let error = serde_json::to_vec(value).expect_err("non-finite statistic must be rejected");
        assert!(
            error
                .to_string()
                .contains("view statistics must be finite or absent")
        );
    }

    fn metric_row() -> MetricRow {
        MetricRow {
            tag: "request_latency".to_owned(),
            header: "Request Latency".to_owned(),
            unit: "ms".to_owned(),
            scope: MetricScope::Run,
            observed_at_ns: DecimalI64(0),
            avg: None,
            min: None,
            max: None,
            p1: None,
            p5: None,
            p10: None,
            p25: None,
            p50: None,
            p75: None,
            p90: None,
            p95: None,
            p99: None,
            std: None,
            count: None,
            sum: None,
            current: None,
        }
    }

    fn sweep_run() -> SweepRunRow {
        SweepRunRow {
            id: "trial-0".to_owned(),
            cell_index: 0,
            trial: 0,
            state: SweepRunState::Executing,
            outcome: None,
            started_at_ns: None,
            ended_at_ns: None,
            headline: BTreeMap::new(),
            summary_pending: false,
            progress_percent: None,
            workers_ready: None,
            workers_total: None,
            model: None,
        }
    }

    #[test]
    fn full_width_integers_round_trip_as_strings() {
        let cursor = DecimalU64(u64::MAX);
        let encoded = serde_json::to_string(&cursor).unwrap();
        assert_eq!(encoded, format!("\"{}\"", u64::MAX));
        assert_eq!(
            serde_json::from_str::<DecimalU64>(&encoded).unwrap(),
            cursor
        );

        let stamp = DecimalI64(i64::MIN);
        let encoded = serde_json::to_string(&stamp).unwrap();
        assert_eq!(encoded, format!("\"{}\"", i64::MIN));
        assert_eq!(serde_json::from_str::<DecimalI64>(&encoded).unwrap(), stamp);
    }

    #[test]
    fn numbers_are_not_accepted_as_decimal_strings() {
        assert!(serde_json::from_str::<DecimalU64>("42").is_err());
        assert!(serde_json::from_str::<DecimalI64>("-42").is_err());
    }

    #[test]
    fn non_finite_run_values_are_rejected() {
        let phase = PhaseStats {
            requests_per_second: Some(f64::NAN),
            ..PhaseStats::default()
        };
        assert_non_finite_rejected(&phase);

        let mut metric = metric_row();
        metric.avg = Some(f64::INFINITY);
        assert_non_finite_rejected(&metric);

        let mut metric = metric_row();
        metric.sum = Some(MetricSum::Float(f64::NAN));
        assert_non_finite_rejected(&metric);

        let series = SeriesValues {
            p50: Some(f64::NAN),
            ..SeriesValues::default()
        };
        assert_non_finite_rejected(&series);

        let worker = WorkerRow {
            id: "worker-0".to_owned(),
            status: WorkerHealth::Healthy,
            tasks_total: 0,
            tasks_completed: 0,
            tasks_failed: 0,
            in_flight: 0,
            cpu_percent: Some(f64::INFINITY),
            rss_bytes: None,
            read_chars: None,
            write_chars: None,
        };
        assert_non_finite_rejected(&worker);

        let gpu = GpuMetricRow {
            tag: "gpu_power_usage".to_owned(),
            name: "GPU Power Usage".to_owned(),
            unit: "W".to_owned(),
            current: Some(f64::NAN),
            avg: None,
            min: None,
            max: None,
            p99: None,
            p90: None,
            p50: None,
            std: None,
        };
        assert_non_finite_rejected(&gpu);
    }

    #[test]
    fn non_finite_metric_row_makes_the_frame_unrepresentable() {
        let mut view = RunView::new(LiveIdentity {
            subject: SubjectKind::Run,
            id: "run-1".to_owned(),
            incarnation: DecimalU64(1),
        });
        let mut metric = metric_row();
        metric.avg = Some(f64::NAN);
        view.metrics.insert(metric.tag.clone(), metric);
        let frame = LiveFrame::SnapshotPart(SnapshotPart {
            index: 0,
            payload: SnapshotPayload::Run {
                view: Box::new(view),
            },
        });

        let error = frame.encode().expect_err("NaN must be refused");
        assert!(
            matches!(&error, LiveViewError::Unrepresentable { detail }
                if detail.contains("payload.view.metrics.request_latency.avg")
                    && detail.contains("view statistics must be finite or absent")
            ),
            "the error must name the metric and statistic: {error}"
        );
    }

    #[test]
    fn non_finite_objective_error_names_the_metric_stat_and_map_key() {
        let mut view = SweepView::new(LiveIdentity {
            subject: SubjectKind::Sweep,
            id: "sweep-1".to_owned(),
            incarnation: DecimalU64(1),
        });
        view.verdict = Some(PlannerVerdict {
            best_trials: vec![BestTrial {
                iteration: 0,
                values: BTreeMap::new(),
                objectives: BTreeMap::from([("request_latency.p99".to_owned(), f64::INFINITY)]),
                feasible: None,
                feasible_count: None,
            }],
            ..PlannerVerdict::default()
        });
        let frame = LiveFrame::SnapshotPart(SnapshotPart {
            index: 0,
            payload: SnapshotPayload::Sweep {
                view: Box::new(view),
            },
        });

        let error = frame.encode().expect_err("infinity must be refused");
        assert!(
            matches!(&error, LiveViewError::Unrepresentable { detail }
                if detail.contains("payload.view.verdict")
                    && detail.contains("non-finite map key \"request_latency.p99\"")
            ),
            "the error must name the objective metric and stat: {error}"
        );
    }

    #[test]
    fn non_finite_sweep_values_are_rejected() {
        let filter = SlaFilter {
            tag: "request_latency".to_owned(),
            stat: "p99".to_owned(),
            op: "lt".to_owned(),
            threshold: f64::NAN,
        };
        assert_non_finite_rejected(&filter);

        let mut best = BestTrial {
            iteration: 0,
            values: BTreeMap::new(),
            objectives: BTreeMap::new(),
            feasible: None,
            feasible_count: None,
        };
        best.objectives
            .insert("request_latency.p99".to_owned(), f64::INFINITY);
        assert_non_finite_rejected(&best);

        let mut trial = sweep_run();
        trial.headline.insert("throughput".to_owned(), f64::NAN);
        assert_non_finite_rejected(&trial);

        let mut trial = sweep_run();
        trial.progress_percent = Some(f64::INFINITY);
        assert_non_finite_rejected(&trial);

        for statistic in [
            CellStat {
                value: f64::NAN,
                cv: None,
                std: None,
                n: None,
            },
            CellStat {
                value: 1.0,
                cv: Some(f64::INFINITY),
                std: None,
                n: None,
            },
            CellStat {
                value: 1.0,
                cv: None,
                std: Some(f64::NAN),
                n: None,
            },
        ] {
            assert_non_finite_rejected(&statistic);
        }
    }

    #[test]
    fn finite_cell_statistics_keep_their_json_representation() {
        let statistic = CellStat {
            value: 1.0,
            cv: None,
            std: Some(0.0),
            n: None,
        };
        assert_eq!(
            serde_json::to_string(&statistic).unwrap(),
            r#"{"value":1.0,"std":0.0}"#
        );
    }
}
