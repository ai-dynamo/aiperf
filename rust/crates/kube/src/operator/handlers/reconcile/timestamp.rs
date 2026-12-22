// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kubernetes timestamp helpers mirroring the oracle's phase helpers.
//!
//! [`format_timestamp`] reproduces Python's
//! `datetime.now(UTC).isoformat().replace("+00:00", "Z")` byte-exactly:
//! second precision, plus exactly six microsecond digits when the
//! microsecond part is nonzero. Sub-microsecond precision a `chrono` value
//! may carry is truncated, matching Python's microsecond-resolution
//! `datetime`.
//!
//! [`parse_timestamp`] reproduces
//! `datetime.fromisoformat(ts.replace("Z", "+00:00"))` for the ISO 8601
//! forms Kubernetes and the operator actually emit: calendar date, `T`
//! separator, `Z` or a `+HH:MM` offset, optional fractional seconds. Inputs
//! outside that grammar are rejected (`None`) rather than coerced, matching
//! the `ValueError`/`TypeError` the Python callers catch. The exotic forms
//! Python 3.11+ additionally accepts (space separator, `+0000` without the
//! colon, date-only) never occur in claim timestamps or Kubernetes
//! `creationTimestamp` values and are rejected here.

use chrono::{DateTime, Utc};

/// Format `now` as `status.startTime`/claim-annotation timestamps are written.
///
/// `2026-01-02T03:04:05Z` when the microsecond part is zero, otherwise
/// `2026-01-02T03:04:05.123456Z`.
#[must_use]
pub fn format_timestamp(now: DateTime<Utc>) -> String {
    let base = now.format("%Y-%m-%dT%H:%M:%S");
    let micros = now.timestamp_subsec_micros();
    if micros == 0 {
        format!("{base}Z")
    } else {
        format!("{base}.{micros:06}Z")
    }
}

/// Parse a Kubernetes timestamp, returning `None` for anything outside the
/// accepted grammar (the Python callers treat `ValueError` as "no usable
/// timestamp" and fall back).
#[must_use]
pub fn parse_timestamp(ts: &str) -> Option<DateTime<Utc>> {
    // chrono's RFC 3339 parser also accepts a space separator; the pinned
    // grammar requires `T`, matching the Kubernetes and operator emitters.
    if ts.as_bytes().get(10) != Some(&b'T') {
        return None;
    }
    DateTime::parse_from_rfc3339(ts)
        .map(|parsed| parsed.with_timezone(&Utc))
        .ok()
}

/// Seconds from `earlier` to `now`, with sub-second precision.
///
/// Matches Python's `(now - earlier).total_seconds()`: negative when
/// `earlier` is in the future. Callers that need a non-negative duration
/// clamp with `f64::max(0.0, ..)`, as `_startup_issue_state` does.
#[must_use]
pub fn elapsed_seconds(now: DateTime<Utc>, earlier: DateTime<Utc>) -> f64 {
    let delta = now.signed_duration_since(earlier);
    // `num_seconds` truncates toward negative infinity and `subsec_micros`
    // is the non-negative remainder, so the sum is exact for any delta two
    // `DateTime`s can produce; no `num_microseconds` overflow is possible.
    delta.num_seconds() as f64 + f64::from(delta.subsec_micros()) / 1_000_000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(secs: i64, micros: u32) -> DateTime<Utc> {
        DateTime::from_timestamp(secs, micros * 1_000).expect("in range")
    }

    #[test]
    fn format_timestamp_omits_zero_microseconds() {
        assert_eq!(
            format_timestamp(at(1_760_004_800, 0)),
            "2025-10-09T10:13:20Z"
        );
    }

    #[test]
    fn format_timestamp_prints_six_microsecond_digits() {
        assert_eq!(
            format_timestamp(at(1_767_323_045, 123_456)),
            "2026-01-02T03:04:05.123456Z"
        );
    }

    #[test]
    fn format_timestamp_truncates_sub_microsecond_precision() {
        let now = DateTime::from_timestamp(1_767_323_045, 123_456_789).expect("in range");
        assert_eq!(format_timestamp(now), "2026-01-02T03:04:05.123456Z");
    }

    #[test]
    fn parse_timestamp_accepts_z_and_numeric_offset() {
        let with_z = parse_timestamp("2026-01-02T03:04:05.123456Z").expect("Z parses");
        let with_offset =
            parse_timestamp("2026-01-02T05:04:05.123456+02:00").expect("offset parses");
        assert_eq!(with_z, with_offset);
        assert_eq!(
            parse_timestamp("2026-01-02T03:04:05Z").expect("whole seconds parse"),
            at(1_767_323_045, 0)
        );
    }

    #[test]
    fn parse_timestamp_rejects_non_iso_input() {
        for input in [
            "",
            "not-a-timestamp",
            "2026-01-02",
            "2026-01-02 03:04:05+00:00",
            "2026-01-02T03:04:05+0000",
        ] {
            assert_eq!(parse_timestamp(input), None, "{input} must be rejected");
        }
    }

    #[test]
    fn elapsed_seconds_carries_sub_second_precision_and_sign() {
        let earlier = at(1_767_225_845, 500_000);
        let later = at(1_767_225_847, 250_000);
        assert_eq!(elapsed_seconds(later, earlier), 1.75);
        assert_eq!(elapsed_seconds(earlier, later), -1.75);
        assert_eq!(elapsed_seconds(earlier, earlier), 0.0);
    }
}
