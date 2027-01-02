// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure formatting, naming, and numeric-lowering helpers shared by every
//! exporter plugin.
//!
//! Nothing here reads a clock, touches the filesystem, or names a host type.
//! These helpers cover the endpoint key telemetry summaries render, the default
//! run name tracking backends fall back to, and CSV numeric rendering (finite
//! values at the sink's precision, present non-finite values in Python's
//! `nan`/`inf`/`-inf` spellings). The two finiteness policies a typed report
//! value can be lowered under live on `crate::model::report::report_output`
//! instead, alongside the `ReportValue` type they operate on.

/// Drop the URL scheme, query, fragment, and terminal `/metrics` path component.
///
/// Shared by the telemetry summary and the server-metrics exporter so both
/// render the same endpoint keys. Netloc (host, port, any userinfo) is preserved
/// verbatim, so `http://127.0.0.1:9400/dcgm1/metrics` becomes
/// `127.0.0.1:9400/dcgm1`.
pub fn normalize_endpoint_display(url: &str) -> String {
    let after_scheme = match url.find("://") {
        Some(index) => &url[index + 3..],
        None => url,
    };
    let netloc_end = after_scheme
        .find(['/', '?', '#'])
        .unwrap_or(after_scheme.len());
    let netloc = &after_scheme[..netloc_end];
    let rest = &after_scheme[netloc_end..];
    let path_end = rest.find(['?', '#']).unwrap_or(rest.len());
    let path = &rest[..path_end];
    let path = if path.starts_with('/') { path } else { "" };
    let path = path.strip_suffix("/metrics").unwrap_or(path);
    let mut display = netloc.to_string();
    if !path.is_empty() {
        display.push_str(path);
    }
    display
}

/// Render a floating-point CSV statistic with Python's two decimals.
///
/// Numeric kind, not mathematical integrality, controls formatting: `0.0` and
/// `3.0` remain `0.00` and `3.00`. Callers with integer counts or numerators
/// render their integer directly, without a lossy conversion through `f64`.
/// A structurally absent value is blank; a present non-finite value renders as
/// Python's own spelling (`nan`, `inf`, `-inf`), which is what the oracle's
/// `f"{float(value):.2f}"` produces because its CSV path has no finiteness
/// guard.
pub fn format_csv_float(value: Option<f64>) -> String {
    value.map_or_else(String::new, |number| {
        format_csv_float_with_precision(number, 2)
    })
}

/// Render a CSV statistic at the sink's fixed fractional precision.
///
/// A present non-finite value renders with Python's spellings (`nan`, `inf`,
/// `-inf`) rather than a blank cell: the oracle's CSV formatters apply
/// `f"{float(value):.<n>f}"` unconditionally, and a blank would make a
/// present-but-invalid statistic indistinguishable from an absent one. Callers
/// whose own upstream blanks non-finite values must lower the value to `None`
/// before calling. Callers with integer counts render them without conversion
/// through `f64`. Precision is selected by the renderer, never an untrusted
/// authored value.
pub fn format_csv_float_with_precision(value: f64, decimals: usize) -> String {
    if value.is_finite() {
        return format!("{value:.decimals$}");
    }
    // Rust spells a NaN `NaN`; CPython spells it `nan`. Infinities already
    // agree (`inf` / `-inf`), but each is spelled out here so the contract is
    // explicit rather than incidental.
    if value.is_nan() {
        "nan".to_owned()
    } else if value.is_sign_positive() {
        "inf".to_owned()
    } else {
        "-inf".to_owned()
    }
}

/// Derive a default run name `aiperf-<benchmark_id[:8]>` from a benchmark id.
///
/// The id is truncated on a character boundary (never byte-sliced, which panics
/// on a multibyte id). When the id is absent or empty, `fallback` supplies the
/// name; each exporter passes its own no-id fallback because the tracking
/// backends disagree on what an unnamed run should be called.
pub fn default_run_name(benchmark_id: Option<&str>, fallback: impl FnOnce() -> String) -> String {
    match benchmark_id {
        Some(id) if !id.is_empty() => {
            let id8: String = id.chars().take(8).collect();
            format!("aiperf-{id8}")
        }
        _ => fallback(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_float_precision_preserves_finite_bytes_and_spells_nonfinite_as_python() {
        assert_eq!(format_csv_float(None), "");
        for (value, two, four) in [(0.0, "0.00", "0.0000"), (1.25, "1.25", "1.2500")] {
            assert_eq!(format_csv_float(Some(value)), two);
            assert_eq!(format_csv_float_with_precision(value, 2), two);
            assert_eq!(format_csv_float_with_precision(value, 4), four);
        }
        // CPython's `f"{value:.2f}"` / `f"{value:.4f}"` carry no finiteness
        // branch, so a present non-finite statistic keeps its literal spelling.
        for (value, spelling) in [
            (f64::NAN, "nan"),
            (f64::INFINITY, "inf"),
            (f64::NEG_INFINITY, "-inf"),
        ] {
            assert_eq!(format_csv_float(Some(value)), spelling);
            assert_eq!(format_csv_float_with_precision(value, 2), spelling);
            assert_eq!(format_csv_float_with_precision(value, 4), spelling);
        }
    }

    #[test]
    fn endpoint_display_drops_scheme_query_and_metrics_suffix() {
        assert_eq!(
            normalize_endpoint_display("http://127.0.0.1:9400/dcgm1/metrics"),
            "127.0.0.1:9400/dcgm1"
        );
        assert_eq!(
            normalize_endpoint_display("https://host:9400/metrics?job=a#f"),
            "host:9400"
        );
        assert_eq!(normalize_endpoint_display("host:8000"), "host:8000");
    }

    #[test]
    fn default_run_name_truncates_on_a_character_boundary() {
        assert_eq!(
            default_run_name(Some("0123456789"), || "unused".to_owned()),
            "aiperf-01234567"
        );
        assert_eq!(
            default_run_name(Some("ααααααααα"), || "unused".to_owned()),
            "aiperf-αααααααα"
        );
        assert_eq!(default_run_name(None, || "fallback".to_owned()), "fallback");
        assert_eq!(
            default_run_name(Some(""), || "fallback".to_owned()),
            "fallback"
        );
    }

    #[test]
    fn csv_float_preserves_numeric_kind_and_spells_nonfinite() {
        assert_eq!(format_csv_float(Some(0.0)), "0.00");
        assert_eq!(format_csv_float(Some(3.0)), "3.00");
        assert_eq!(format_csv_float(Some(-4.0)), "-4.00");
        assert_eq!(format_csv_float(Some(3.25)), "3.25");
        assert_eq!(format_csv_float(Some(f64::NAN)), "nan");
        assert_eq!(format_csv_float(Some(f64::INFINITY)), "inf");
        assert_eq!(format_csv_float(None), "");
    }
}
