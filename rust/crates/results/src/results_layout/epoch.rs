// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Run-epoch key grammar: `\A\d{9,10}(\d{6})?\Z`.
//!
//! A run key is bare epoch-seconds (9–10 digits), optionally followed by ONE
//! six-digit suffix — real microseconds for a fractional `creationTimestamp`,
//! or a uid-derived disambiguator for a whole-second Kubernetes one. Nothing
//! in between is producible, and accepting an in-between length is actively
//! harmful: [`epoch_key_seconds`] strips the last six digits from any key
//! longer than 10, so an 11–14 digit value would decode to a nonsense
//! near-1970 instant instead of being rejected.
//!
//! Port of `EPOCH_RE` and the
//! producer/inverse pair in the Python AIPerf operator's results layout.

use crate::results_layout::LayoutError;

/// Modulus for the uid-derived whole-second collision suffix.
///
/// Six digits keeps the whole-second key the same 16-digit width as the
/// fractional-second key (`f"{seconds}{microsecond:06d}"`), so every emitted
/// run key stays <= JS `Number.MAX_SAFE_INTEGER` (9_007_199_254_740_991). A
/// wider suffix produced 19-digit keys (~1.7e18) that the operator UI silently
/// rounded when it round-tripped `status.runEpoch` through a JSON number,
/// building a `/runs/<epoch>` URL that never matched the on-disk directory.
const UID_SUFFIX_MODULUS: u32 = 1_000_000;

/// Whether `epoch` matches the run-key grammar `\A\d{9,10}(\d{6})?\Z`.
///
/// The accepted lengths are exactly 9, 10, 15, and 16 ASCII digits. The
/// anchored spelling matters: Python's `$` also matches before a trailing
/// newline, so `"1714069323\n"` must be rejected, not tolerated.
#[must_use]
pub fn is_epoch_key(epoch: &str) -> bool {
    matches!(epoch.len(), 9 | 10 | 15 | 16) && epoch.bytes().all(|b| b.is_ascii_digit())
}

/// Reject any epoch that is not epoch-seconds plus an optional 6-digit suffix.
///
/// Guards the latest-pointer writers against persisting an unresolvable or
/// path-escaping value: `"latest"` (the symbolic sentinel
/// [`crate::results_layout::resolve_run_dir`] treats specially), `"../escaped"` (path
/// traversal into a sibling dir), and any length [`epoch_key_from_body`]
/// cannot produce.
pub fn validate_epoch(epoch: &str) -> Result<(), LayoutError> {
    if !is_epoch_key(epoch) {
        return Err(LayoutError::InvalidEpoch {
            epoch: epoch.to_owned(),
        });
    }
    Ok(())
}

/// Extract the leading whole-seconds component shared by every key format.
///
/// [`epoch_key_from_body`] emits keys of differing total widths — a
/// fractional-second key and a whole-second key carrying a uid-derived
/// collision suffix — but both forms prefix the same epoch-seconds. The two
/// suffix spaces overlap, so comparing whole keys as plain integers sorts by
/// suffix value, not wall-clock; comparing only this leading component
/// restores wall-clock ordering across both formats.
///
/// Strips the six-digit suffix rather than taking a fixed `[:10]` prefix, so
/// the rule is character-for-character the one [`epoch_key_seconds`] applies:
/// the prefix form is wrong for a 9-digit-seconds key (a pre-2001
/// `creationTimestamp`), where it would swallow the first suffix digit.
///
/// Callers validate the key first; a non-digit input yields 0 rather than a
/// panic (the Python `int()` call would raise, but no caller reaches this
/// helper with an unvalidated key).
pub(crate) fn epoch_wall_seconds(epoch: &str) -> i64 {
    let whole = if epoch.len() > 10 {
        &epoch[..epoch.len() - 6]
    } else {
        epoch
    };
    whole.parse().unwrap_or(0)
}

/// The integer value of the whole key, used as the tiebreak in newest-first
/// orderings. Keys are validated before use; 16 digits fit a `u64`.
pub(crate) fn epoch_key_int(epoch: &str) -> u64 {
    epoch.parse().unwrap_or(0)
}

/// Parse `metadata.creationTimestamp` into a decimal run key.
///
/// Matches the dynamo `EPOCH=$(date +%s)` convention for bodies that
/// have no Kubernetes uid, preserving compatibility with already-written epoch
/// directories. Fractional timestamps append six microsecond digits.
/// Kubernetes whole-second timestamps append a deterministic uid-derived
/// suffix so same-name resubmits created inside the same API-server second do
/// not collide.
///
/// The Python owner parses with `datetime.fromisoformat` after replacing a
/// trailing `Z`; this port accepts RFC 3339 (the only shape the API server
/// emits) and therefore rejects the ISO 8601 forms without an offset that
/// `fromisoformat` would interpret in the host's local timezone.
///
/// # Example
///
/// ```
/// # use aiperf_results::results_layout::epoch_key_from_body;
/// let body = serde_json::json!({"metadata": {"creationTimestamp": "2024-04-25T18:22:03Z"}});
/// assert_eq!(epoch_key_from_body(&body).unwrap(), "1714069323");
/// ```
pub fn epoch_key_from_body(body: &serde_json::Value) -> Result<String, LayoutError> {
    let metadata = body
        .get("metadata")
        .and_then(serde_json::Value::as_object)
        .ok_or(LayoutError::MissingCreationTimestamp)?;
    let timestamp = metadata
        .get("creationTimestamp")
        .and_then(serde_json::Value::as_str)
        .ok_or(LayoutError::MissingCreationTimestamp)?;
    let parsed = chrono::DateTime::parse_from_rfc3339(timestamp).map_err(|_| {
        LayoutError::InvalidCreationTimestamp {
            value: timestamp.to_owned(),
        }
    })?;
    // Python takes int(dt.timestamp()), truncating toward zero; the two only
    // differ for pre-1970 instants, which cannot form a valid run key anyway.
    let seconds = parsed.timestamp();
    let micros = parsed.timestamp_subsec_micros();
    if micros != 0 {
        return Ok(format!("{seconds}{micros:06}"));
    }
    match metadata.get("uid").and_then(serde_json::Value::as_str) {
        // A missing or empty uid keeps the bare key.
        None | Some("") => Ok(seconds.to_string()),
        Some(uid) => {
            let suffix = crc32fast::hash(uid.as_bytes()) % UID_SUFFIX_MODULUS;
            Ok(format!("{seconds}{suffix:06}"))
        }
    }
}

/// Recover the whole-second instant from a key made by [`epoch_key_from_body`].
///
/// The key is epoch-SECONDS, optionally carrying a six-digit suffix. Reading
/// the whole string as a POSIX timestamp over-reads a suffixed key by six
/// orders of magnitude: `datetime.fromtimestamp(1785882875890543)` raises
/// "year 56594345 is out of range".
///
/// Returns `None` for anything unparseable or out of `datetime` range so a
/// malformed directory name is skipped rather than propagated as an
/// exception. (The Python owner accepts Unicode decimal digits via
/// `str.isdigit()` and then raises on `int()`; this port rejects non-ASCII
/// input with `None` instead.)
#[must_use]
pub fn epoch_key_seconds(epoch_key: &str) -> Option<i64> {
    if epoch_key.is_empty() || !epoch_key.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let whole: i64 = if epoch_key.len() > 10 {
        epoch_key[..epoch_key.len() - 6].parse().ok()?
    } else {
        epoch_key.parse().ok()?
    };
    // Guard the ends anyway: a hand-made directory could still be out of
    // range. datetime.fromtimestamp(seconds, tz=UTC) spans year 1..=9999.
    const MIN_UNIX: i64 = -62_135_596_800; // 0001-01-01T00:00:00Z
    const MAX_UNIX: i64 = 253_402_300_799; // 9999-12-31T23:59:59Z
    (MIN_UNIX..=MAX_UNIX).contains(&whole).then_some(whole)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epoch_keys_accept_exactly_the_producible_lengths() {
        for valid in [
            "123456789",        // 9-digit pre-2001 seconds
            "1714069323",       // 10-digit bare seconds
            "171406932312345",  // 15-digit: 9-digit seconds + suffix
            "1714069323123456", // 16-digit: 10-digit seconds + suffix
            "9999999999999999", // widest accepted key
        ] {
            assert!(is_epoch_key(valid), "{valid} must be accepted");
        }
        for invalid in [
            "",
            "latest",
            "../escaped",
            "12345678",          // too short
            "12345678901",       // 11: in-between length
            "12345678901234",    // 14: in-between length
            "12345678901234567", // 17: too long
            "1714069323\n",      // trailing newline (Python `$` would have matched)
            "171406932 3",
            "171406932.3",
            "１２３４５６７８９", // Unicode digits are not ASCII digits
        ] {
            assert!(!is_epoch_key(invalid), "{invalid:?} must be rejected");
        }
    }

    #[test]
    fn validate_epoch_reports_the_rejected_value() {
        let error = validate_epoch("latest").expect_err("symbolic sentinel must be refused");
        assert_eq!(
            error.to_string(),
            "epoch must be 9-10 decimal digits, optionally followed by a 6-digit suffix, got 'latest'"
        );
        assert!(validate_epoch("1714069323").is_ok());
    }

    #[test]
    fn wall_seconds_strip_exactly_one_suffix() {
        assert_eq!(epoch_wall_seconds("1785882875890543"), 1_785_882_875);
        assert_eq!(epoch_wall_seconds("999999999"), 999_999_999);
        assert_eq!(epoch_wall_seconds("999999999000000"), 999_999_999);
    }

    #[test]
    fn epoch_key_seconds_recovers_the_whole_second_instant() {
        assert_eq!(epoch_key_seconds("1714069323"), Some(1_714_069_323));
        assert_eq!(epoch_key_seconds("1714069323123456"), Some(1_714_069_323));
        assert_eq!(epoch_key_seconds("1714069323\n"), None);
        assert_eq!(epoch_key_seconds("abc"), None);
        assert_eq!(epoch_key_seconds(""), None);
        // Hand-made out-of-range directories decode to None, not an exception.
        assert_eq!(epoch_key_seconds("999999999999999999"), None);
        assert_eq!(epoch_key_seconds("9999999999999999999999"), None);
    }

    #[test]
    fn epoch_key_from_body_matches_the_documented_vector() {
        let body = serde_json::json!({"metadata": {"creationTimestamp": "2024-04-25T18:22:03Z"}});
        assert_eq!(epoch_key_from_body(&body).unwrap(), "1714069323");
    }

    #[test]
    fn epoch_key_from_body_appends_fractional_microseconds() {
        let body =
            serde_json::json!({"metadata": {"creationTimestamp": "2024-04-25T18:22:03.123456Z"}});
        assert_eq!(epoch_key_from_body(&body).unwrap(), "1714069323123456");
        // Trailing-zero fractions keep their six digits.
        let body =
            serde_json::json!({"metadata": {"creationTimestamp": "2024-04-25T18:22:03.100000Z"}});
        assert_eq!(epoch_key_from_body(&body).unwrap(), "1714069323100000");
    }

    #[test]
    fn epoch_key_from_body_appends_the_uid_suffix_for_whole_seconds() {
        // zlib.crc32(b"9f1c2e7a-1234-5678-9abc-def012345678") % 1_000_000 == 887465
        let body = serde_json::json!({
            "metadata": {
                "creationTimestamp": "2024-04-25T18:22:03Z",
                "uid": "9f1c2e7a-1234-5678-9abc-def012345678",
            }
        });
        assert_eq!(epoch_key_from_body(&body).unwrap(), "1714069323887465");
        // An empty uid keeps the bare key, matching `if not uid`.
        let body = serde_json::json!({
            "metadata": {"creationTimestamp": "2024-04-25T18:22:03Z", "uid": ""}
        });
        assert_eq!(epoch_key_from_body(&body).unwrap(), "1714069323");
    }

    #[test]
    fn epoch_key_from_body_accepts_numeric_offsets() {
        let body =
            serde_json::json!({"metadata": {"creationTimestamp": "2024-04-25T23:52:03+05:30"}});
        assert_eq!(epoch_key_from_body(&body).unwrap(), "1714069323");
    }

    #[test]
    fn epoch_key_from_body_refuses_missing_and_unparseable_timestamps() {
        let error = epoch_key_from_body(&serde_json::json!({}))
            .expect_err("missing metadata must be refused");
        assert!(matches!(error, LayoutError::MissingCreationTimestamp));
        let error = epoch_key_from_body(&serde_json::json!({"metadata": {}}))
            .expect_err("missing creationTimestamp must be refused");
        assert!(matches!(error, LayoutError::MissingCreationTimestamp));
        let error = epoch_key_from_body(
            &serde_json::json!({"metadata": {"creationTimestamp": "not a timestamp"}}),
        )
        .expect_err("unparseable timestamp must be refused");
        assert!(matches!(
            error,
            LayoutError::InvalidCreationTimestamp { .. }
        ));
    }
}
