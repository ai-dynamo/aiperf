// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Primary-owned finalized media distributions, never pooled across workers.

use std::collections::BTreeMap;

use crate::model::report::units::Unit;
use serde::{Deserialize, Deserializer, Serialize};

use crate::model::metrics::kernel::{DistributionStats, PERCENTILES};
use crate::model::metrics::report::MediaFetchCounters;
use crate::model::metrics::sidecar::{SidecarMetric, SidecarSeries, SidecarStats};

/// The existing collector summaries. All slots are absent for a completed empty
/// collector; an unavailable collector is represented by an outer `None`. A
/// nonempty real-clock collector has all six slots. A virtual-clock collector
/// omits only `time_to_media_fetch`, whose two wall-clock inputs do not belong
/// to that run's timeline. Units are fixed by each slot, not supplied by a
/// remote worker.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct MediaFetchDistributions {
    /// Dispatch-wall tag to arrival, in nanoseconds (negative values clamped).
    /// Absent on a virtual-clock run; serving latency carries the fetch
    /// population in that case.
    pub time_to_media_fetch: Option<DistributionStats>,
    /// Arrival through terminal body, in nanoseconds.
    pub media_serving_latency: Option<DistributionStats>,
    /// Arrival through response headers, in nanoseconds.
    pub media_time_to_first_byte: Option<DistributionStats>,
    /// First through last nonempty body chunk, in nanoseconds.
    pub media_transfer_duration: Option<DistributionStats>,
    /// Bytes rolled up per RID with at least one completed matched fetch.
    pub media_bytes_served: Option<DistributionStats>,
    /// Completed matched fetches rolled up per RID.
    pub media_fetch_count: Option<DistributionStats>,
}

/// Invalid media-only statistics or inconsistent observed populations.
#[derive(Debug, thiserror::Error)]
pub enum MediaFetchDistributionError {
    /// A code-owned metric slot contains invalid or missing statistics.
    #[error("invalid media-fetch distribution {slot}: {reason}")]
    Metric {
        /// Expected slot, never a received tag or value.
        slot: &'static str,
        /// Static validation reason, without received values.
        reason: &'static str,
    },
    /// Related summaries or drain counters disagree on their population.
    #[error("invalid media-fetch distributions: {0}")]
    Population(&'static str),
}

impl<'de> Deserialize<'de> for MediaFetchDistributions {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields {
            time_to_media_fetch: Option<DistributionStats>,
            media_serving_latency: Option<DistributionStats>,
            media_time_to_first_byte: Option<DistributionStats>,
            media_transfer_duration: Option<DistributionStats>,
            media_bytes_served: Option<DistributionStats>,
            media_fetch_count: Option<DistributionStats>,
        }
        let fields = Fields::deserialize(deserializer)?;
        let value = Self {
            time_to_media_fetch: fields.time_to_media_fetch,
            media_serving_latency: fields.media_serving_latency,
            media_time_to_first_byte: fields.media_time_to_first_byte,
            media_transfer_duration: fields.media_transfer_duration,
            media_bytes_served: fields.media_bytes_served,
            media_fetch_count: fields.media_fetch_count,
        };
        value.validate().map_err(serde::de::Error::custom)?;
        Ok(value)
    }
}

impl MediaFetchDistributions {
    fn slots(&self) -> [(&'static str, Unit, Option<&DistributionStats>); 6] {
        [
            (
                "time_to_media_fetch",
                Unit::Nanosecond,
                self.time_to_media_fetch.as_ref(),
            ),
            (
                "media_serving_latency",
                Unit::Nanosecond,
                self.media_serving_latency.as_ref(),
            ),
            (
                "media_time_to_first_byte",
                Unit::Nanosecond,
                self.media_time_to_first_byte.as_ref(),
            ),
            (
                "media_transfer_duration",
                Unit::Nanosecond,
                self.media_transfer_duration.as_ref(),
            ),
            (
                "media_bytes_served",
                Unit::Byte,
                self.media_bytes_served.as_ref(),
            ),
            (
                "media_fetch_count",
                Unit::Count,
                self.media_fetch_count.as_ref(),
            ),
        ]
    }

    /// Check the narrow wire domain without changing general metric semantics.
    pub fn validate(&self) -> Result<(), MediaFetchDistributionError> {
        let slots = self.slots();
        if slots.iter().all(|(_, _, stats)| stats.is_none()) {
            return Ok(());
        }
        let mut counts = [0; 6];
        for (index, (tag, _, stats)) in slots.into_iter().enumerate() {
            if index == 0 && stats.is_none() {
                // Virtual-clock runs withhold only TTMF. Every other slot is
                // still required, and serving latency anchors the population.
                continue;
            }
            let stats = stats.ok_or(MediaFetchDistributionError::Metric {
                slot: tag,
                reason: "missing statistics from nonempty metric set",
            })?;
            validate_stats(tag, stats)?;
            counts[index] = stats.count;
        }
        let fetch_population = counts[1];
        if (counts[0] != 0 && counts[0] != fetch_population)
            || counts[2..4].iter().any(|count| *count != fetch_population)
            || counts[4] != counts[5]
            || counts[4] > fetch_population
        {
            return Err(MediaFetchDistributionError::Population(
                "inconsistent fetch/RID populations",
            ));
        }
        if let Some(fetches) = &self.media_fetch_count
            && (fetches.min.as_f64().is_none_or(|value| value < 1.0)
                || !approximately_equal(
                    fetches.sum.as_f64().unwrap_or_default(),
                    fetch_population as f64,
                ))
        {
            return Err(MediaFetchDistributionError::Population(
                "RID fetch counts disagree with fetch population",
            ));
        }
        Ok(())
    }

    /// Validate against accounting from the very same finalized collector.
    pub fn validate_counters(
        &self,
        counters: &MediaFetchCounters,
    ) -> Result<(), MediaFetchDistributionError> {
        self.validate()?;
        if self.time_to_media_fetch.is_none() && counters.negative_ttmf != 0 {
            return Err(MediaFetchDistributionError::Population(
                "negative TTMF counters require the TTMF distribution",
            ));
        }
        let count = self
            .media_serving_latency
            .as_ref()
            .map_or(0, |stats| stats.count);
        // Only completed fetches feed the distributions, so the fetch
        // population they report must equal the completed counter. Incomplete
        // fetches are accounted separately and never sampled.
        if u64::try_from(count).ok() != Some(counters.completed_fetches)
            || counters
                .completed_fetches
                .checked_add(counters.incomplete_fetches)
                != Some(counters.total_fetches)
            || counters.negative_ttmf > counters.total_fetches
        {
            return Err(MediaFetchDistributionError::Population(
                "drain counters disagree with distributions",
            ));
        }
        Ok(())
    }

    /// Project verbatim statistics into the existing native-v2 sidecar shape.
    /// No samples, percentile pooling, clock adjustment or RID filtering occurs.
    pub fn into_metrics(self) -> BTreeMap<String, SidecarMetric> {
        [
            (Unit::Nanosecond, self.time_to_media_fetch),
            (Unit::Nanosecond, self.media_serving_latency),
            (Unit::Nanosecond, self.media_time_to_first_byte),
            (Unit::Nanosecond, self.media_transfer_duration),
            (Unit::Byte, self.media_bytes_served),
            (Unit::Count, self.media_fetch_count),
        ]
        .into_iter()
        .filter_map(|(unit, stats)| {
            stats.map(|stats| {
                (
                    stats.tag.clone(),
                    SidecarMetric::new(
                        Some(unit),
                        vec![SidecarSeries {
                            labels: None,
                            endpoint_url: None,
                            stats: SidecarStats::Gauge(stats),
                            timeslices: Vec::new(),
                        }],
                    ),
                )
            })
        })
        .collect()
    }
}

fn approximately_equal(left: f64, right: f64) -> bool {
    (left - right).abs() <= 1e-10 * left.abs().max(right.abs()).max(1.0)
}

fn validate_stats(
    tag: &'static str,
    stats: &DistributionStats,
) -> Result<(), MediaFetchDistributionError> {
    let invalid = || MediaFetchDistributionError::Metric {
        slot: tag,
        reason: "invalid tag, statistic or percentile band",
    };
    if stats.tag != tag || stats.count == 0 || !stats.percentiles.keys().copied().eq(PERCENTILES) {
        return Err(invalid());
    }
    let number = |value: crate::model::metrics::MetricValue| {
        value
            .as_f64()
            .filter(|number| number.is_finite() && *number >= 0.0)
            .ok_or_else(invalid)
    };
    let min = number(stats.min)?;
    let max = number(stats.max)?;
    let avg = number(stats.avg)?;
    let sum = number(stats.sum)?;
    // RID rollups are u32/u64 values cast to f64; both kernel sum paths only
    // add those nonnegative integer-valued floats. Precision may be rounded at
    // large magnitudes, but extrema and sums cannot acquire fractional parts.
    // Means, standard deviations and interpolated percentiles may be fractional.
    if matches!(tag, "media_fetch_count" | "media_bytes_served")
        && [min, max, sum].iter().any(|value| value.fract() != 0.0)
    {
        return Err(MediaFetchDistributionError::Metric {
            slot: tag,
            reason: "fractional rollup minimum, maximum or sum",
        });
    }
    let std = stats
        .std
        .filter(|value| value.is_finite() && *value >= 0.0)
        .ok_or_else(invalid)?;
    if min > max
        || (avg < min && !approximately_equal(avg, min))
        || (avg > max && !approximately_equal(avg, max))
        || !approximately_equal(sum / stats.count as f64, avg)
        || (stats.count == 1 && (!approximately_equal(min, max) || std != 0.0))
    {
        return Err(invalid());
    }
    let mut previous = min;
    for value in stats.percentiles.values() {
        let value = number(*value)?;
        if value < previous || value > max {
            return Err(invalid());
        }
        previous = value;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::metrics::kernel::linear_distribution;

    fn measured() -> MediaFetchDistributions {
        let distribution = |tag, samples| linear_distribution(tag, samples, f64::NAN, 1);
        MediaFetchDistributions {
            time_to_media_fetch: distribution("time_to_media_fetch", vec![300.0, 500.0, 400.0]),
            media_serving_latency: distribution("media_serving_latency", vec![40.0, 60.0, 80.0]),
            media_time_to_first_byte: distribution(
                "media_time_to_first_byte",
                vec![20.0, 30.0, 40.0],
            ),
            media_transfer_duration: distribution(
                "media_transfer_duration",
                vec![10.0, 15.0, 20.0],
            ),
            media_bytes_served: distribution("media_bytes_served", vec![300.0, 500.0]),
            media_fetch_count: distribution("media_fetch_count", vec![2.0, 1.0]),
        }
    }

    fn virtual_clock_measured() -> MediaFetchDistributions {
        let mut value = measured();
        value.time_to_media_fetch = None;
        value
    }

    #[test]
    fn media_distribution_roundtrip_and_empty_are_distinct_from_unavailable() {
        for value in [
            measured(),
            virtual_clock_measured(),
            MediaFetchDistributions::default(),
        ] {
            value.validate().unwrap();
            let bytes = rmp_serde::to_vec(&value).unwrap();
            let restored: MediaFetchDistributions = rmp_serde::from_slice(&bytes).unwrap();
            assert_eq!(value, restored);
            assert_eq!(value.clone().into_metrics(), restored.into_metrics());
        }
        assert!(MediaFetchDistributions::default().into_metrics().is_empty());
        for value in [measured(), virtual_clock_measured()] {
            value
                .validate_counters(&MediaFetchCounters {
                    total_fetches: 3,
                    completed_fetches: 3,
                    incomplete_fetches: 0,
                    unmatched: 7,
                    negative_ttmf: u64::from(value.time_to_media_fetch.is_some()),
                })
                .unwrap();
            assert!(
                value
                    .validate_counters(&MediaFetchCounters::default())
                    .is_err()
            );
        }
        let error = virtual_clock_measured()
            .validate_counters(&MediaFetchCounters {
                total_fetches: 3,
                completed_fetches: 3,
                incomplete_fetches: 0,
                unmatched: 7,
                negative_ttmf: 1,
            })
            .unwrap_err();
        assert!(error.to_string().contains("negative TTMF"));
    }

    #[test]
    fn media_distribution_errors_identify_only_code_owned_slots() {
        let mut value = measured();
        value.media_bytes_served = None;
        let error = value.validate().unwrap_err().to_string();
        assert!(error.contains("media_bytes_served"));
        assert!(error.contains("missing statistics"));

        let mut value = measured();
        value.time_to_media_fetch.as_mut().unwrap().tag = "received-secret-fixture".into();
        let bytes = rmp_serde::to_vec(&value).unwrap();
        let error = rmp_serde::from_slice::<MediaFetchDistributions>(&bytes)
            .unwrap_err()
            .to_string();
        assert!(error.contains("time_to_media_fetch"));
        assert!(!error.contains("received-secret-fixture"));
    }

    #[test]
    fn media_rollups_reject_fractional_extrema_and_sums_not_interpolated_statistics() {
        let mut value = measured();
        value.media_bytes_served =
            linear_distribution("media_bytes_served", vec![1.0, 2.0], f64::NAN, 1);
        // Both real integer rollup populations [1, 2] legitimately produce a
        // fractional mean, sample stddev and interpolated percentile band.
        for stats in [&value.media_bytes_served, &value.media_fetch_count] {
            let stats = stats.as_ref().unwrap();
            assert_eq!(stats.avg.as_f64(), Some(1.5));
            assert!(stats.std.unwrap().fract() != 0.0);
            assert_eq!(stats.percentiles[&50].as_f64(), Some(1.5));
            assert!(stats.percentiles[&1].as_f64().unwrap().fract() != 0.0);
        }
        let bytes = rmp_serde::to_vec(&value).unwrap();
        assert_eq!(
            rmp_serde::from_slice::<MediaFetchDistributions>(&bytes).unwrap(),
            value
        );
        for tag in ["media_bytes_served", "media_fetch_count"] {
            for field in ["min", "max", "sum"] {
                let mut invalid = value.clone();
                let stats = if tag == "media_bytes_served" {
                    invalid.media_bytes_served.as_mut().unwrap()
                } else {
                    invalid.media_fetch_count.as_mut().unwrap()
                };
                match field {
                    "min" => stats.min = crate::model::metrics::MetricValue::Finite(1.001),
                    "max" => stats.max = crate::model::metrics::MetricValue::Finite(1.999),
                    _ => {
                        stats.sum = crate::model::metrics::MetricValue::Finite(3.25);
                        stats.avg = crate::model::metrics::MetricValue::Finite(3.25 / 2.0);
                    }
                }
                let bytes = rmp_serde::to_vec(&invalid).unwrap();
                let error = rmp_serde::from_slice::<MediaFetchDistributions>(&bytes)
                    .unwrap_err()
                    .to_string();
                assert!(error.contains(tag), "{tag}/{field}: {error}");
                assert!(
                    error.contains("fractional rollup"),
                    "{tag}/{field}: {error}"
                );
            }
        }
        // u64-to-f64 rounding at large magnitudes remains accepted, not capped
        // or replaced by integer reconstruction at the receiving boundary.
        value.media_bytes_served = linear_distribution(
            "media_bytes_served",
            vec![1.0, u64::MAX as f64],
            f64::NAN,
            1,
        );
        value.validate().unwrap();
    }

    #[test]
    fn media_distribution_decode_rejects_malformed_statistics_and_populations() {
        let mut mutations: Vec<MediaFetchDistributions> = Vec::new();
        let mut value = measured();
        value.media_bytes_served = None;
        mutations.push(value);
        for mutation in 0..13 {
            let mut value = measured();
            let stats = value.time_to_media_fetch.as_mut().unwrap();
            match mutation {
                0 => stats.tag = "foreign".into(),
                1 => stats.count = 0,
                2 => stats.avg = crate::model::metrics::MetricValue::PosInf,
                3 => stats.min = crate::model::metrics::MetricValue::from_f64(-1.0, false),
                4 => stats.std = Some(f64::NAN),
                5 => {
                    stats.percentiles.remove(&99);
                }
                6 => stats.count = 4,
                7 => stats.std = Some(f64::INFINITY),
                8 => {
                    stats
                        .percentiles
                        .insert(99, crate::model::metrics::MetricValue::Finite(999.0));
                }
                9 => stats.avg = crate::model::metrics::MetricValue::Finite(f64::NAN),
                10 => stats.avg = crate::model::metrics::MetricValue::Finite(f64::INFINITY),
                11 => stats.avg = crate::model::metrics::MetricValue::Absent,
                _ => {
                    stats
                        .percentiles
                        .insert(100, crate::model::metrics::MetricValue::Finite(500.0));
                }
            }
            mutations.push(value);
        }
        for value in mutations {
            let bytes = rmp_serde::to_vec(&value).unwrap();
            assert!(rmp_serde::from_slice::<MediaFetchDistributions>(&bytes).is_err());
        }
        let mut json = serde_json::to_value(measured()).unwrap();
        json["foreign"] = serde_json::json!(1);
        assert!(serde_json::from_value::<MediaFetchDistributions>(json).is_err());
    }
}
