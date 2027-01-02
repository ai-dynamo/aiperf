// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded extraction of one metric's profiling samples from record JSONL.

use std::collections::BTreeMap;
use std::io::{self, BufRead, Read};

use serde_json::Value;

/// Resource bounds applied while streaming one record artifact.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SampleReadLimits {
    /// Maximum bytes in one JSONL row, excluding its line terminator.
    pub max_line_bytes: usize,
    /// Maximum total bytes consumed from the artifact, including terminators.
    pub max_total_bytes: usize,
    /// Maximum selected metric samples returned.
    pub max_samples: usize,
}

impl Default for SampleReadLimits {
    fn default() -> Self {
        Self {
            max_line_bytes: 1024 * 1024,
            max_total_bytes: 64 * 1024 * 1024,
            max_samples: 1_000_000,
        }
    }
}

/// Total bytes a collated full-pool read may consume from one trial artifact.
///
/// Sized so the retained-sample bound (`max_samples`, 1M) is reached before
/// this byte bound on any realistic record width: a records row runs 2–4 KiB,
/// so 1M rows is at most ~4 GiB. The default 64 MiB bound is sized for a single
/// metric's distribution convergence and is far below a realistic trial — a
/// 40k-request trial already exceeds it.
const COLLATED_MAX_TOTAL_BYTES: usize = 8 * 1024 * 1024 * 1024;

impl SampleReadLimits {
    /// Limits for the collated full-pool read over one trial's own records
    /// artifact.
    ///
    /// The collated aggregate pools every request row of every successful
    /// trial, so the per-artifact total-byte bound must not be the limiting
    /// factor: `max_samples` already bounds retained memory, and
    /// `max_line_bytes` bounds one row. Only the total-byte bound is raised.
    pub fn collated_full_pool() -> Self {
        Self {
            max_total_bytes: COLLATED_MAX_TOTAL_BYTES,
            ..Self::default()
        }
    }
}

/// Why bounded record sample extraction failed closed.
#[derive(Debug, thiserror::Error)]
pub enum SampleReadError {
    /// At least one configured resource bound was zero.
    #[error("record sample read limits must all be greater than zero")]
    InvalidLimits,
    /// The selected metric name was empty.
    #[error("record sample metric name must not be empty")]
    EmptyMetric,
    /// Reading the supplied stream failed.
    #[error("read record samples: {0}")]
    Io(#[from] io::Error),
    /// One row exceeded its configured byte bound.
    #[error("record JSONL line {line} exceeds the {max_line_bytes}-byte limit")]
    LineTooLong {
        /// One-based row number.
        line: usize,
        /// Configured row limit.
        max_line_bytes: usize,
    },
    /// The stream exceeded its configured total byte bound.
    #[error("record JSONL exceeds the {max_total_bytes}-byte total limit")]
    TotalBytesExceeded {
        /// Configured artifact limit.
        max_total_bytes: usize,
    },
    /// The selected metric produced too many samples.
    #[error("record metric {metric:?} exceeds the {max_samples}-sample limit")]
    SampleLimitExceeded {
        /// Selected metric name.
        metric: String,
        /// Configured sample limit.
        max_samples: usize,
    },
    /// A present selected metric was neither a numeric scalar nor a numeric array.
    #[error(
        "record JSONL line {line} metric {metric:?} does not contain a numeric scalar or array"
    )]
    InvalidSelectedMetric {
        /// One-based row number.
        line: usize,
        /// Selected metric name.
        metric: String,
    },
    /// A present selected metric decoded to a non-finite number.
    #[error("record JSONL line {line} metric {metric:?} is non-finite")]
    NonFiniteSelectedMetric {
        /// One-based row number.
        line: usize,
        /// Selected metric name.
        metric: String,
    },
}

/// Stream finite values for `metric` from profiling-phase, error-free records.
///
/// Missing metrics and non-profiling/error records are skipped. Undecodable
/// and non-object rows are skipped with a warning, as in the full-pool reader.
/// Malformed selected metric entries, non-finite selected values, IO failures,
/// and bound violations still fail the entire read.
pub fn read_metric_samples<R: BufRead>(
    reader: R,
    metric: &str,
    limits: SampleReadLimits,
) -> Result<Vec<f64>, SampleReadError> {
    if limits.max_line_bytes == 0 || limits.max_total_bytes == 0 || limits.max_samples == 0 {
        return Err(SampleReadError::InvalidLimits);
    }
    if metric.is_empty() {
        return Err(SampleReadError::EmptyMetric);
    }
    let mut values = Vec::new();
    stream_profiling_metrics(reader, limits, |line, metrics| {
        let Some(selected) = metrics.get(metric) else {
            return Ok(());
        };
        let Some(raw_value) = selected.as_object().and_then(|entry| entry.get("value")) else {
            return Err(SampleReadError::InvalidSelectedMetric {
                line,
                metric: metric.to_owned(),
            });
        };
        if raw_value.is_null() {
            return Ok(());
        }
        match raw_value {
            Value::Number(_) => {
                append_sample(&mut values, raw_value, metric, line, limits.max_samples)
            }
            Value::Array(samples) => {
                for sample in samples {
                    append_sample(&mut values, sample, metric, line, limits.max_samples)?;
                }
                Ok(())
            }
            _ => Err(SampleReadError::InvalidSelectedMetric {
                line,
                metric: metric.to_owned(),
            }),
        }
    })?;
    Ok(values)
}

/// Stream every scalar metric value from profiling-phase, error-free records.
///
/// The returned map is keyed by metric name and holds each metric's values in
/// record order; metric names are ordered so the caller's artifact stays
/// deterministic. Metrics absent from a record, `null` values, and non-scalar
/// values are skipped, matching the reference `load_all_metrics` collator,
/// which coerces each entry's `value` with `float()` and drops what it cannot
/// coerce (per-record series are lists, not scalars).
///
/// A row that is not valid JSON or not a JSON object is skipped with a warning,
/// matching the reference collator's `iter_profiling_records`, which logs and
/// continues so a partially written artifact still yields its readable rows.
/// Non-finite scalars, IO failures, and bound violations still fail the entire
/// read rather than silently shrinking the pooled population.
pub fn read_all_metric_samples<R: BufRead>(
    reader: R,
    limits: SampleReadLimits,
) -> Result<BTreeMap<String, Vec<f64>>, SampleReadError> {
    let mut samples = BTreeMap::<String, Vec<f64>>::new();
    stream_profiling_metrics(reader, limits, |line, metrics| {
        for (name, entry) in metrics {
            let Some(raw_value) = entry.as_object().and_then(|entry| entry.get("value")) else {
                continue;
            };
            if !matches!(raw_value, Value::Number(_)) {
                continue;
            }
            let Some(value) = raw_value.as_f64() else {
                return Err(SampleReadError::InvalidSelectedMetric {
                    line,
                    metric: name.clone(),
                });
            };
            if !value.is_finite() {
                return Err(SampleReadError::NonFiniteSelectedMetric {
                    line,
                    metric: name.clone(),
                });
            }
            let values = samples.entry(name.clone()).or_default();
            if values.len() == limits.max_samples {
                return Err(SampleReadError::SampleLimitExceeded {
                    metric: name.clone(),
                    max_samples: limits.max_samples,
                });
            }
            values.push(value);
        }
        Ok(())
    })?;
    Ok(samples)
}

/// Stream the `metrics` object of every profiling-phase, error-free record.
///
/// Shared row loop for the sample readers: it owns the resource bounds, the
/// line decoding, and the phase/error filter, and hands each surviving row's
/// `metrics` object to `on_metrics` together with its one-based line number.
fn stream_profiling_metrics<R: BufRead>(
    mut reader: R,
    limits: SampleReadLimits,
    mut on_metrics: impl FnMut(usize, &serde_json::Map<String, Value>) -> Result<(), SampleReadError>,
) -> Result<(), SampleReadError> {
    if limits.max_line_bytes == 0 || limits.max_total_bytes == 0 || limits.max_samples == 0 {
        return Err(SampleReadError::InvalidLimits);
    }

    let mut total_bytes = 0usize;
    let mut line_number = 0usize;
    loop {
        if total_bytes == limits.max_total_bytes {
            if reader.fill_buf()?.is_empty() {
                break;
            }
            return Err(SampleReadError::TotalBytesExceeded {
                max_total_bytes: limits.max_total_bytes,
            });
        }
        let total_cap = (limits.max_total_bytes - total_bytes).saturating_add(1);
        let line_cap = limits.max_line_bytes.saturating_add(2);
        let read_cap = total_cap.min(line_cap);
        let mut line = Vec::with_capacity(read_cap.min(8 * 1024));
        let bytes_read = Read::by_ref(&mut reader)
            .take(read_cap as u64)
            .read_until(b'\n', &mut line)?;
        if bytes_read == 0 {
            break;
        }
        line_number = line_number.saturating_add(1);
        let Some(updated_total) = total_bytes.checked_add(bytes_read) else {
            return Err(SampleReadError::TotalBytesExceeded {
                max_total_bytes: limits.max_total_bytes,
            });
        };
        total_bytes = updated_total;
        if total_bytes > limits.max_total_bytes {
            return Err(SampleReadError::TotalBytesExceeded {
                max_total_bytes: limits.max_total_bytes,
            });
        }

        if line.last() == Some(&b'\n') {
            line.pop();
            if line.last() == Some(&b'\r') {
                line.pop();
            }
        }
        if line.len() > limits.max_line_bytes {
            return Err(SampleReadError::LineTooLong {
                line: line_number,
                max_line_bytes: limits.max_line_bytes,
            });
        }
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }

        let record: Value = match serde_json::from_slice(&line) {
            Ok(record) => record,
            Err(source) => {
                tracing::warn!(
                    line = line_number,
                    %source,
                    "skipping a malformed records JSONL line"
                );
                continue;
            }
        };
        let Some(record) = record.as_object() else {
            tracing::warn!(
                line = line_number,
                "skipping a non-object records JSONL line"
            );
            continue;
        };
        let is_profiling = record
            .get("metadata")
            .and_then(Value::as_object)
            .and_then(|metadata| metadata.get("benchmark_phase"))
            .and_then(Value::as_str)
            == Some("profiling");
        if !is_profiling || record.get("error").is_some_and(|error| !error.is_null()) {
            continue;
        }
        let Some(metrics) = record.get("metrics").and_then(Value::as_object) else {
            continue;
        };
        on_metrics(line_number, metrics)?;
    }
    Ok(())
}

fn append_sample(
    values: &mut Vec<f64>,
    raw_value: &Value,
    metric: &str,
    line: usize,
    max_samples: usize,
) -> Result<(), SampleReadError> {
    let value = raw_value
        .as_f64()
        .ok_or_else(|| SampleReadError::InvalidSelectedMetric {
            line,
            metric: metric.to_owned(),
        })?;
    if !value.is_finite() {
        return Err(SampleReadError::NonFiniteSelectedMetric {
            line,
            metric: metric.to_owned(),
        });
    }
    if values.len() == max_samples {
        return Err(SampleReadError::SampleLimitExceeded {
            metric: metric.to_owned(),
            max_samples,
        });
    }
    values.push(value);
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::{self, BufReader, Cursor, Read};

    use super::*;

    fn limits() -> SampleReadLimits {
        SampleReadLimits {
            max_line_bytes: 512,
            max_total_bytes: 4096,
            max_samples: 8,
        }
    }

    #[test]
    fn flattens_scalar_and_array_values_from_error_free_profiling_records_in_order() {
        let rows = concat!(
            "{\"metadata\":{\"benchmark_phase\":\"profiling\"},\"metrics\":{\"latency\":{\"value\":2.0}},\"error\":null}\n",
            "{\"metadata\":{\"benchmark_phase\":\"warmup\"},\"metrics\":{\"latency\":{\"value\":99.0}},\"error\":null}\n",
            "{\"metadata\":{\"benchmark_phase\":\"profiling\"},\"metrics\":{\"latency\":{\"value\":88.0}},\"error\":{\"type\":\"failure\"}}\n",
            "{\"metadata\":{\"benchmark_phase\":\"profiling\"},\"metrics\":{\"other\":{\"value\":1.0}},\"error\":null}\r\n",
            "{\"metadata\":{\"benchmark_phase\":\"profiling\"},\"metrics\":{\"latency\":{\"value\":[3.0,4.0]}},\"error\":null}\n",
            "\n",
            "{\"metadata\":{\"benchmark_phase\":\"profiling\"},\"metrics\":{\"latency\":{\"value\":1.0}},\"error\":null}"
        );

        assert_eq!(
            read_metric_samples(Cursor::new(rows), "latency", limits()).expect("valid samples"),
            vec![2.0, 3.0, 4.0, 1.0]
        );
    }

    #[test]
    fn malformed_selected_values_fail_closed() {
        let wrong_shape = concat!(
            "{\"metadata\":{\"benchmark_phase\":\"profiling\"},",
            "\"metrics\":{\"latency\":{\"value\":\"NaN\"}},\"error\":null}\n"
        );
        assert!(matches!(
            read_metric_samples(Cursor::new(wrong_shape), "latency", limits()),
            Err(SampleReadError::InvalidSelectedMetric { line: 1, .. })
        ));
    }

    #[test]
    fn line_total_and_sample_bounds_are_enforced() {
        let mut bounded = limits();
        bounded.max_line_bytes = 8;
        assert!(matches!(
            read_metric_samples(Cursor::new("{\"long\":true}\n"), "latency", bounded),
            Err(SampleReadError::LineTooLong { .. })
        ));

        bounded = limits();
        bounded.max_total_bytes = 4;
        assert!(matches!(
            read_metric_samples(Cursor::new("{}\n{}\n"), "latency", bounded),
            Err(SampleReadError::TotalBytesExceeded { .. })
        ));

        bounded = limits();
        bounded.max_samples = 1;
        let row = "{\"metadata\":{\"benchmark_phase\":\"profiling\"},\"metrics\":{\"latency\":{\"value\":[1.0,2.0]}},\"error\":null}\n";
        assert!(matches!(
            read_metric_samples(Cursor::new(row), "latency", bounded),
            Err(SampleReadError::SampleLimitExceeded { .. })
        ));
    }

    #[test]
    fn all_metric_samples_group_scalars_and_skip_non_scalars() {
        let rows = concat!(
            "{\"metadata\":{\"benchmark_phase\":\"profiling\"},\"metrics\":{\"latency\":{\"value\":2.0},\"throughput\":{\"value\":7}},\"error\":null}\n",
            "{\"metadata\":{\"benchmark_phase\":\"warmup\"},\"metrics\":{\"latency\":{\"value\":99.0}},\"error\":null}\n",
            "{\"metadata\":{\"benchmark_phase\":\"profiling\"},\"metrics\":{\"latency\":{\"value\":88.0}},\"error\":{\"type\":\"failure\"}}\n",
            "{\"metadata\":{\"benchmark_phase\":\"profiling\"},\"metrics\":{\"latency\":{\"value\":4.0},\"series\":{\"value\":[1.0,2.0]},\"missing\":{\"value\":null}},\"error\":null}\n",
        );

        let samples = read_all_metric_samples(Cursor::new(rows), limits()).expect("valid samples");

        assert_eq!(
            samples.keys().collect::<Vec<_>>(),
            vec!["latency", "throughput"],
            "non-scalar and null values are skipped, never pooled"
        );
        assert_eq!(samples["latency"], vec![2.0, 4.0]);
        assert_eq!(samples["throughput"], vec![7.0]);
    }

    #[test]
    fn all_metric_samples_skip_undecodable_rows_like_the_reference_collator() {
        let rows = concat!(
            "{\"metadata\":{\"benchmark_phase\":\"profiling\"},\"metrics\":{\"latency\":{\"value\":2.0}},\"error\":null}\n",
            "{\"truncated\":\"row\"\n",
            "[1,2,3]\n",
            "{\"metadata\":{\"benchmark_phase\":\"profiling\"},\"metrics\":{\"latency\":{\"value\":4.0}},\"error\":null}\n",
        );

        assert_eq!(
            read_metric_samples(Cursor::new(rows), "latency", limits()).expect("tolerant read"),
            vec![2.0, 4.0],
            "single-metric and collated reads share undecodable-row tolerance"
        );
        let samples = read_all_metric_samples(Cursor::new(rows), limits()).expect("tolerant read");

        assert_eq!(
            samples["latency"],
            vec![2.0, 4.0],
            "a malformed or non-object row is skipped, not fatal"
        );
    }

    #[test]
    fn all_metric_samples_still_fail_closed_on_bounds() {
        let mut bounded = limits();
        bounded.max_samples = 1;
        let row = "{\"metadata\":{\"benchmark_phase\":\"profiling\"},\"metrics\":{\"latency\":{\"value\":1.0}},\"error\":null}\n";
        assert!(matches!(
            read_all_metric_samples(Cursor::new(format!("{row}{row}")), bounded),
            Err(SampleReadError::SampleLimitExceeded { .. })
        ));
    }

    /// A `Read` that yields `rows` copies of one fixed row without
    /// materializing them, so a test can exceed the default total bound
    /// cheaply.
    struct RepeatingRows {
        row: Vec<u8>,
        remaining: usize,
        offset: usize,
    }

    impl Read for RepeatingRows {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let mut written = 0;
            while written < buf.len() && self.remaining > 0 {
                if self.offset == self.row.len() {
                    self.offset = 0;
                    self.remaining -= 1;
                    continue;
                }
                let take = (self.row.len() - self.offset).min(buf.len() - written);
                buf[written..written + take]
                    .copy_from_slice(&self.row[self.offset..self.offset + take]);
                self.offset += take;
                written += take;
            }
            Ok(written)
        }
    }

    /// One valid profiling row padded to exactly `width` bytes, terminator
    /// included.
    fn padded_row(width: usize) -> Vec<u8> {
        let prefix = "{\"metadata\":{\"benchmark_phase\":\"profiling\"},\"metrics\":{\"latency\":{\"value\":1.0}},\"pad\":\"";
        let suffix = "\"}\n";
        let pad = width - prefix.len() - suffix.len();
        format!("{prefix}{}{suffix}", "x".repeat(pad)).into_bytes()
    }

    #[test]
    fn collated_full_pool_reads_a_trial_past_the_default_total_bound() {
        // 70k rows of 1 KiB is ~70 MB: past the 64 MiB default, but well under
        // the retained-sample bound, which is the collated read's real limit.
        const ROWS: usize = 70_000;
        let row = padded_row(1024);
        assert_eq!(row.len(), 1024);
        let total = ROWS * row.len();
        assert!(total > SampleReadLimits::default().max_total_bytes);

        let reader = || {
            BufReader::new(RepeatingRows {
                row: row.clone(),
                remaining: ROWS,
                offset: 0,
            })
        };

        assert!(
            matches!(
                read_all_metric_samples(reader(), SampleReadLimits::default()),
                Err(SampleReadError::TotalBytesExceeded { .. })
            ),
            "the default bound is the wrong limit for a collated full-pool read"
        );
        let samples = read_all_metric_samples(reader(), SampleReadLimits::collated_full_pool())
            .expect("collated full-pool read accepts a trial past 64 MiB");
        assert_eq!(samples["latency"].len(), ROWS);
    }

    #[test]
    fn zero_limits_and_empty_metric_are_rejected() {
        assert!(matches!(
            read_metric_samples(
                Cursor::new(""),
                "latency",
                SampleReadLimits {
                    max_line_bytes: 0,
                    ..limits()
                }
            ),
            Err(SampleReadError::InvalidLimits)
        ));
        assert!(matches!(
            read_metric_samples(Cursor::new(""), "", limits()),
            Err(SampleReadError::EmptyMetric)
        ));
    }
}
