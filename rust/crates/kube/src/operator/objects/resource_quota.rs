// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared Kubernetes ResourceQuota quantity parsing and display formatting.
//!
//! There is no ResourceQuota *object* builder: the operator never creates one.
//! Restart-safe admission evaluation lives in the preflight quota-accounting
//! module; this module owns only the quantity spellings and diagnostics shared
//! with resource estimation.

/// Kubernetes memory quantity suffixes, binary before decimal.
///
/// Binary suffixes must be tried first, since `Mi` also ends with `i` but `M`
/// is a prefix of `Mi`.
const MEMORY_SUFFIXES: &[(&str, f64)] = &[
    ("Ki", 1024.0),
    ("Mi", 1_048_576.0),
    ("Gi", 1_073_741_824.0),
    ("Ti", 1_099_511_627_776.0),
    ("Pi", 1_125_899_906_842_624.0),
    ("Ei", 1_152_921_504_606_846_976.0),
    ("k", 1000.0),
    ("K", 1000.0),
    ("M", 1_000_000.0),
    ("G", 1_000_000_000.0),
    ("T", 1_000_000_000_000.0),
    ("P", 1_000_000_000_000_000.0),
    ("E", 1_000_000_000_000_000_000.0),
];

/// Parse a Kubernetes CPU string to cores.
///
/// Accepts `500m`, `0.5`, `2`, `100m`, `1n`, `1u`. An empty or unparseable
/// value is an error the caller treats as "absent".
pub fn parse_cpu(value: &str) -> Option<f64> {
    if value.is_empty() || value == "0" {
        return Some(0.0);
    }
    if let Some(number) = value.strip_suffix('n') {
        return number.parse::<f64>().ok().map(|value| value / 1e9);
    }
    if let Some(number) = value.strip_suffix('u') {
        return number.parse::<f64>().ok().map(|value| value / 1e6);
    }
    if let Some(number) = value.strip_suffix('m') {
        return number.parse::<f64>().ok().map(|value| value / 1000.0);
    }
    value.parse::<f64>().ok()
}

/// Parse a Kubernetes memory quantity to bytes.
///
/// A bare number is bytes, per the Kubernetes quantity grammar.
pub fn parse_memory_bytes(value: &str) -> Option<f64> {
    let value = value.trim();
    if value.is_empty() || value == "0" {
        return Some(0.0);
    }
    for (suffix, multiplier) in MEMORY_SUFFIXES {
        if let Some(number) = value.strip_suffix(suffix) {
            return number.parse::<f64>().ok().map(|value| value * multiplier);
        }
    }
    value.parse::<f64>().ok()
}

/// Parse a Kubernetes memory string to GiB.
pub fn parse_memory_gib(value: &str) -> Option<f64> {
    parse_memory_bytes(value).map(|bytes| bytes / 1024.0f64.powi(3))
}

/// Format CPU cores for display.
#[must_use]
pub fn format_cpu(cores: f64) -> String {
    if cores < 1.0 {
        format!("{}m", (cores * 1000.0) as i64)
    } else {
        format!("{cores:.1}")
    }
}

/// Format memory GiB for display.
#[must_use]
pub fn format_memory(gib: f64) -> String {
    if gib < 1.0 {
        format!("{}Mi", (gib * 1024.0) as i64)
    } else {
        format!("{gib:.1}Gi")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_and_memory_parsers_match_python() {
        assert_eq!(parse_cpu("500m"), Some(0.5));
        assert_eq!(parse_cpu("2"), Some(2.0));
        assert_eq!(parse_cpu("0"), Some(0.0));
        assert_eq!(parse_cpu(""), Some(0.0));
        assert_eq!(parse_cpu("1n"), Some(1e-9));
        assert_eq!(parse_cpu("1u"), Some(1e-6));
        assert_eq!(parse_cpu("bogus"), None);

        assert_eq!(parse_memory_bytes("1Ki"), Some(1024.0));
        assert_eq!(parse_memory_bytes("1Mi"), Some(1024.0 * 1024.0));
        assert_eq!(parse_memory_bytes("8G"), Some(8e9));
        assert_eq!(parse_memory_bytes("134217728"), Some(134_217_728.0));
        assert_eq!(parse_memory_gib("1Gi"), Some(1.0));
        assert_eq!(parse_memory_gib("512Mi"), Some(0.5));
    }

    #[test]
    fn formatters_match_python() {
        assert_eq!(format_cpu(0.5), "500m");
        assert_eq!(format_cpu(2.0), "2.0");
        assert_eq!(format_memory(0.5), "512Mi");
        assert_eq!(format_memory(2.0), "2.0Gi");
    }
}
