// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole-host memory facts from `/proc/meminfo`.
//!
//! `/proc` files report a zero length, so this is deliberately not a
//! size-checked artifact read: the parse is bounded by the kernel's own short
//! `meminfo` text, and a missing, unreadable or malformed field is `None`.

/// The byte value of one kibibyte-valued `meminfo` field (`MemTotal`,
/// `MemAvailable`, ...) in `text`, or `None` when the field is absent,
/// malformed or overflows. A malformed first occurrence does not hide a
/// later well-formed one.
#[must_use]
pub fn meminfo_field_bytes(text: &str, field: &str) -> Option<u64> {
    text.lines().find_map(|line| {
        let rest = line.strip_prefix(field)?.strip_prefix(':')?;
        let kibibytes: u64 = rest.trim().strip_suffix("kB")?.trim().parse().ok()?;
        kibibytes.checked_mul(1024)
    })
}

/// [`meminfo_field_bytes`] over this host's `/proc/meminfo`; `None` where it
/// does not exist (non-Linux hosts).
#[must_use]
pub fn host_meminfo_field_bytes(field: &str) -> Option<u64> {
    meminfo_field_bytes(&std::fs::read_to_string("/proc/meminfo").ok()?, field)
}

#[cfg(test)]
mod tests {
    use super::meminfo_field_bytes;

    const SAMPLE: &str = "MemTotal:       16384 kB\nMemFree:  1 kB\nMemAvailable:    8192 kB\n";

    #[test]
    fn parses_kibibyte_fields_to_bytes() {
        assert_eq!(meminfo_field_bytes(SAMPLE, "MemTotal"), Some(16384 * 1024));
        assert_eq!(
            meminfo_field_bytes(SAMPLE, "MemAvailable"),
            Some(8192 * 1024)
        );
    }

    #[test]
    fn absent_malformed_and_overflowing_fields_are_none() {
        assert_eq!(meminfo_field_bytes(SAMPLE, "SwapTotal"), None);
        assert_eq!(meminfo_field_bytes("MemTotal: abc kB\n", "MemTotal"), None);
        assert_eq!(meminfo_field_bytes("MemTotal: 5\n", "MemTotal"), None);
        let overflow = format!("MemTotal: {} kB\n", u64::MAX);
        assert_eq!(meminfo_field_bytes(&overflow, "MemTotal"), None);
    }

    #[test]
    fn a_malformed_first_line_does_not_hide_a_later_good_one() {
        let text = "MemTotal: x kB\nMemTotal: 4 kB\n";
        assert_eq!(meminfo_field_bytes(text, "MemTotal"), Some(4096));
    }
}
