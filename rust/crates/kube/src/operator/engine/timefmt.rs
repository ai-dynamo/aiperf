// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Timestamp formats the operator writes onto Kubernetes objects.
//!
//! Two writers exist in the Python operator and both are observable on the
//! persisted objects:
//!
//! * kopf's progress records use `datetime.isoformat(timespec="microseconds")`
//!   of an aware UTC datetime: `2026-10-26T12:34:56.789012+00:00`.
//! * the namespace-claim Lease `renewTime` uses
//!   `strftime("%Y-%m-%dT%H:%M:%S.%fZ")`: `2026-10-26T12:34:56.789012Z`.
//!
//! Reads are lenient in both directions: the lease reader accepts an
//! offset-less timestamp as UTC (the apiserver always serializes UTC, and a
//! naive timestamp must not let a second operator steal a namespace), and
//! fractional seconds truncate to microseconds (Python `datetime` precision).

use chrono::{DateTime, NaiveDateTime, SecondsFormat, TimeZone, Utc};

/// Format a UTC instant (nanoseconds since the epoch) as kopf's progress
/// timestamps do: ISO 8601 with microsecond precision and a `+00:00` offset.
///
/// Sub-microsecond precision truncates toward the past, matching Python
/// `datetime`'s microsecond storage.
#[must_use]
pub fn format_iso8601_micros(utc_ns: i64) -> String {
    let utc_us = utc_ns.div_euclid(1_000);
    let seconds = utc_us.div_euclid(1_000_000);
    let micros = utc_us.rem_euclid(1_000_000);
    let dt =
        DateTime::from_timestamp(seconds, micros as u32 * 1_000).unwrap_or(DateTime::UNIX_EPOCH);
    dt.to_rfc3339_opts(SecondsFormat::Micros, false)
}

/// Format a UTC instant the way Python's `datetime.isoformat()` default
/// (`timespec="auto"`) does: microseconds when nonzero, whole seconds
/// otherwise. kopf's event timestamps use this form.
#[must_use]
pub fn format_iso8601_auto(utc_ns: i64) -> String {
    if utc_ns.rem_euclid(1_000_000_000).div_euclid(1_000) == 0 {
        let seconds = utc_ns.div_euclid(1_000_000_000);
        let dt = DateTime::from_timestamp(seconds, 0).unwrap_or(DateTime::UNIX_EPOCH);
        return dt.to_rfc3339_opts(SecondsFormat::Secs, false);
    }
    format_iso8601_micros(utc_ns)
}

/// Format a UTC instant as the namespace-claim Lease writer does:
/// `"%Y-%m-%dT%H:%M:%S.%fZ"` — microsecond precision with a `Z` suffix.
#[must_use]
pub fn format_rfc3339_micros_z(utc_ns: i64) -> String {
    let utc_us = utc_ns.div_euclid(1_000);
    let seconds = utc_us.div_euclid(1_000_000);
    let micros = utc_us.rem_euclid(1_000_000);
    let dt =
        DateTime::from_timestamp(seconds, micros as u32 * 1_000).unwrap_or(DateTime::UNIX_EPOCH);
    format!("{}Z", dt.format("%Y-%m-%dT%H:%M:%S%.6f"))
}

/// Parse a timestamp back to UTC nanoseconds, leniently.
///
/// Accepts RFC 3339 with any offset (converted to UTC) and offset-less
/// timestamps (assumed UTC, like the Python reader's naive-timestamp
/// coercion). Fractional seconds beyond microsecond precision truncate.
/// Returns `None` for an unparseable value.
#[must_use]
pub fn parse_iso8601_lenient(text: &str) -> Option<i64> {
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(text) {
        let ns = dt.timestamp().checked_mul(1_000_000_000)?;
        return Some(ns.saturating_add(i64::from(dt.timestamp_subsec_nanos())));
    }
    // Offset-less forms: the Python readers treat a naive timestamp as UTC.
    for format in [
        "%Y-%m-%dT%H:%M:%S%.f",
        "%Y-%m-%d %H:%M:%S%.f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
    ] {
        if let Ok(naive) = NaiveDateTime::parse_from_str(text, format) {
            let dt = Utc.from_utc_datetime(&naive);
            let ns = dt.timestamp().checked_mul(1_000_000_000)?;
            return Some(ns.saturating_add(i64::from(dt.timestamp_subsec_nanos())));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_format_matches_python_isoformat_microseconds() {
        // datetime(2026, 10, 26, 12, 34, 56, 789012, tzinfo=UTC).isoformat()
        let utc_ns = 1_793_018_096_789_012_000_i64;
        assert_eq!(
            format_iso8601_micros(utc_ns),
            "2026-10-26T12:34:56.789012+00:00"
        );
    }

    #[test]
    fn lease_format_matches_strftime_percent_f_z() {
        let utc_ns = 1_793_018_096_789_012_345_i64;
        assert_eq!(
            format_rfc3339_micros_z(utc_ns),
            "2026-10-26T12:34:56.789012Z"
        );
    }

    #[test]
    fn exact_second_has_six_fraction_digits() {
        // Python "%f" always renders six digits, even for a whole second.
        let utc_ns = 1_793_018_096_000_000_000_i64;
        assert_eq!(
            format_rfc3339_micros_z(utc_ns),
            "2026-10-26T12:34:56.000000Z"
        );
        assert_eq!(
            format_iso8601_micros(utc_ns),
            "2026-10-26T12:34:56.000000+00:00"
        );
    }

    #[test]
    fn auto_format_drops_zero_fractional_seconds() {
        assert_eq!(
            format_iso8601_auto(1_793_018_096_000_000_000),
            "2026-10-26T12:34:56+00:00"
        );
        assert_eq!(
            format_iso8601_auto(1_793_018_096_789_012_000),
            "2026-10-26T12:34:56.789012+00:00"
        );
    }

    #[test]
    fn parses_offset_and_naive_forms_as_utc() {
        let expected = 1_793_018_096_789_012_000_i64;
        assert_eq!(
            parse_iso8601_lenient("2026-10-26T12:34:56.789012Z"),
            Some(expected)
        );
        assert_eq!(
            parse_iso8601_lenient("2026-10-26T12:34:56.789012+00:00"),
            Some(expected)
        );
        // Naive timestamps are coerced to UTC (the apiserver always writes UTC).
        assert_eq!(
            parse_iso8601_lenient("2026-10-26T12:34:56.789012"),
            Some(expected)
        );
        // A non-UTC offset converts.
        assert_eq!(
            parse_iso8601_lenient("2026-10-26T14:34:56.789012+02:00"),
            Some(expected)
        );
        assert_eq!(parse_iso8601_lenient("not a timestamp"), None);
    }
}
