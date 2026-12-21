// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Seam-owned value types; no engine implementation type crosses this boundary.
//!
//! Every type here is plain data with exact integer semantics: an embedder
//! builds them, AIPerf reads them, and neither side needs the other's runtime.

use std::collections::BTreeMap;

// ---------- time: integer nanoseconds only ----------

/// An instant on AISim's loop timeline, in nanoseconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SimInstant(i64);
impl std::fmt::Display for SimInstant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}ns", self.0)
    }
}

impl SimInstant {
    /// Preserve an integer nanosecond value exactly, including negative values.
    pub const fn from_nanos(ns: i64) -> Self {
        Self(ns)
    }
    /// Return the exact signed nanosecond value.
    pub const fn as_nanos(self) -> i64 {
        self.0
    }
    /// Checked; `None` on overflow, never a wrap.
    pub fn checked_add(self, d: SimDuration) -> Option<Self> {
        self.0.checked_add(d.0).map(Self)
    }
}

/// A signed interval measured in integer nanoseconds, without floating-point conversion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SimDuration(i64);
impl SimDuration {
    /// Preserve an integer nanosecond value exactly, including negative values.
    pub const fn from_nanos(ns: i64) -> Self {
        Self(ns)
    }
    /// Return the exact signed nanosecond value.
    pub const fn as_nanos(self) -> i64 {
        self.0
    }
}

// ---------- identity ----------

/// UUIDv8 of BLAKE3(versioned, length-prefixed(seed, phase, template, lane,
/// lane_generation, occurrence, session_position, attempt)). Minted only by
/// AIPerf; a duplicate fails closed at mint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RequestId(u128);
impl RequestId {
    /// Return the UUID bytes in network order without exposing a UUID dependency.
    pub fn as_uuid_bytes(self) -> [u8; 16] {
        self.0.to_be_bytes()
    }
    /// Preserve UUID bytes exactly; this conversion does not mint or validate an id.
    pub fn from_uuid_bytes(bytes: [u8; 16]) -> Self {
        Self(u128::from_be_bytes(bytes))
    }
}

// ---------- terminal outcomes ----------

/// The final engine outcome for one request; ordered as completed, rejected, canceled, failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TerminalStatus {
    /// The engine completed the request.
    Completed,
    /// The engine refused the request.
    Rejected,
    /// The engine acknowledged cancellation requested by AIPerf.
    Canceled,
    /// The engine failed while executing the request.
    Failed,
}

// ---------- disclosure ----------

/// Written verbatim into every rendering beside AIPerf's own SIMULATED stamp.
/// Label and fact strings are bounded, printable, and non-empty.
#[derive(Clone, Debug)]
pub struct HostDisclosure {
    /// Bounded, printable, non-empty host label displayed beside SIMULATED.
    pub label: String,
    /// Bounded, printable, non-empty host fact names and values included in renderings.
    pub facts: BTreeMap<String, String>,
}

impl HostDisclosure {
    /// Whether this disclosure may be written into a report line.
    ///
    /// The bound keeps each string one field; rejecting every control and
    /// terminal-format character (Cf/Zl/Zp, via
    /// [`aiperf_core::fsio::text::is_terminal_format_character`]) keeps a label
    /// one line, so a host can name its stop but cannot forge a sibling line in
    /// `report.txt`. JSON output escapes only the C0 controls (the serializer
    /// preserves Cf/Zl/Zp as written), so admission, not the serializer,
    /// rejects the rest, and the text artifact writes admitted text as is.
    /// U+2028/U+2029 are Zl/Zp line separators, so a Python
    /// `str.splitlines()` reader — the standard line-oriented idiom — splits on
    /// them and a raw one forges a sibling line.
    pub fn is_valid(&self) -> bool {
        disclosure_is_valid(self)
    }
}

/// Whether `disclosure` may be written into a report line.
pub fn disclosure_is_valid(disclosure: &HostDisclosure) -> bool {
    fn valid(value: &str) -> bool {
        is_printable_label(value, 1024)
    }
    valid(&disclosure.label)
        && disclosure.facts.len() <= 128
        && disclosure
            .facts
            .iter()
            .all(|(key, value)| valid(key) && valid(value))
}

/// A host-supplied label that AIPerf writes verbatim into a report line.
///
/// The bound keeps it one field; rejecting control characters and the terminal
/// format set keeps it one line, so a label can name the host's stop but cannot
/// forge a sibling line in `report.txt`. JSON output escapes only the C0
/// controls and preserves Cf/Zl/Zp as written, so admission rejects those; the
/// text artifact writes an admitted label as is. `char::is_control` alone is Cc
/// only, so it would let U+2028/U+2029 (Zl/Zp, which `str.splitlines()` splits
/// on) and the bidi overrides (Cf) through.
pub fn is_printable_label(value: &str, max_bytes: usize) -> bool {
    !value.trim().is_empty()
        && value.len() <= max_bytes
        && !value.chars().any(|character| {
            character.is_control()
                || aiperf_core::fsio::text::is_terminal_format_character(character)
        })
}

// ---------- reconciliation ----------

/// Built by AISim from its own per-request records, with the builder in
/// [`crate::hosted::ledger`] so both sides hash identically. Not a report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineLedgerDigest {
    /// Number of unique terminal request records.
    pub terminals: u64,
    /// Terminal counts in Completed, Rejected, Canceled, Failed order.
    pub by_status: [u64; 4], // Completed, Rejected, Canceled, Failed
    /// Total client-visible output tokens over the terminal records.
    pub output_tokens: u64,
    /// BLAKE3 over (id, status, end_ns, output_tokens) sorted by id.
    pub per_request_hash: [u8; 32],
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instants_keep_integer_nanoseconds_and_never_wrap() {
        assert_eq!(SimInstant::from_nanos(-1).as_nanos(), -1);
        assert_eq!(SimInstant::from_nanos(-1).to_string(), "-1ns");
        assert_eq!(
            SimInstant::from_nanos(i64::MAX)
                .checked_add(SimDuration::from_nanos(1))
                .map(SimInstant::as_nanos),
            None
        );
        assert_eq!(
            SimInstant::from_nanos(4)
                .checked_add(SimDuration::from_nanos(-6))
                .map(SimInstant::as_nanos),
            Some(-2)
        );
    }

    #[test]
    fn request_ids_preserve_uuid_byte_order() {
        let bytes = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        assert_eq!(RequestId::from_uuid_bytes(bytes).as_uuid_bytes(), bytes);
    }

    #[test]
    fn disclosure_rejects_blank_oversized_and_control_labels() {
        let valid = HostDisclosure {
            label: "AISim".into(),
            facts: BTreeMap::from([("kind".to_string(), "sim".to_string())]),
        };
        assert!(valid.is_valid());

        let blank = HostDisclosure {
            label: "  ".into(),
            facts: BTreeMap::new(),
        };
        assert!(!blank.is_valid());

        let oversized = HostDisclosure {
            label: "x".repeat(1025),
            facts: BTreeMap::new(),
        };
        assert!(!oversized.is_valid());

        let multiline = HostDisclosure {
            label: "AISim\nSIMULATED".into(),
            facts: BTreeMap::new(),
        };
        assert!(!multiline.is_valid());

        // U+2028/U+2029 are Zl/Zp, not Cc, so `char::is_control` alone lets
        // them through — and `str.splitlines()` splits on them, so a raw one
        // forges a sibling line in `report.txt`.
        for label in [
            "AISim\u{2028}SIMULATED",
            "AISim\u{2029}SIMULATED",
            // U+202E RIGHT-TO-LEFT OVERRIDE is Cf, not Cc: it reorders the
            // rendered line without ever being a control character.
            "AISim\u{202e}SIMULATED",
        ] {
            let forged = HostDisclosure {
                label: label.into(),
                facts: BTreeMap::new(),
            };
            assert!(!forged.is_valid(), "{label:?} must be rejected");
        }

        // The same rule reaches fact names and values.
        for fact in ["a\u{2028}b", "c\u{202e}d"] {
            let forged = HostDisclosure {
                label: "AISim".into(),
                facts: BTreeMap::from([(fact.to_string(), "v".to_string())]),
            };
            assert!(!forged.is_valid(), "{fact:?} must be rejected");
            let forged = HostDisclosure {
                label: "AISim".into(),
                facts: BTreeMap::from([("kind".to_string(), fact.to_string())]),
            };
            assert!(!forged.is_valid(), "{fact:?} must be rejected");
        }

        let control_fact = HostDisclosure {
            label: "AISim".into(),
            facts: BTreeMap::from([("kind".to_string(), "si\u{7}m".to_string())]),
        };
        assert!(!control_fact.is_valid());
    }

    #[test]
    fn disclosure_bounds_the_fact_count() {
        let too_many = HostDisclosure {
            label: "AISim".into(),
            facts: (0..=128)
                .map(|index| (format!("k{index}"), "v".to_string()))
                .collect(),
        };
        assert!(!too_many.is_valid());
    }
}
