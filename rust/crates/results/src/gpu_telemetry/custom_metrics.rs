// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! DCGM-style custom GPU-metrics CSV loading.
//!
//! A `--gpu-telemetry <file>.csv` supplies additional DCGM exporter fields that
//! the native [`DcgmPrometheusDecoder`](crate::gpu_telemetry::parser::DcgmPrometheusDecoder)
//! would otherwise drop (only the built-in [`crate::gpu_telemetry::fields::DCGM_METRICS`]
//! source fields are decoded). Loading a CSV yields two products:
//!
//! * [`LoadedCustomMetrics::decoder_fields`] — a `source_field -> `
//!   [`CustomDcgmField`] map injected into the decoder so the raw Prometheus
//!   samples are extracted and named, and
//! * [`LoadedCustomMetrics::specs`] — [`RuntimeGpuMetricSpec`] rows registered
//!   with the accumulator so the summarizer surfaces each custom signal with
//!   its inferred unit (the summarizer iterates registered specs; an unregistered
//!   name is silently dropped even when its value is scraped).
//!
//! A missing or unreadable CSV path is a hard error ([`CustomMetricsError`]) so
//! the runner fails closed rather than silently benchmarking with defaults.

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use crate::gpu_telemetry::fields::{DCGM_METRICS, GpuMetricKind, RuntimeGpuMetricSpec};
use aiperf_core::model::report::units::Unit;

/// One custom DCGM source field resolved from a metrics CSV.
///
/// Custom fields carry raw exporter values, so [`scale`](Self::scale) is `1.0`.
#[derive(Debug, Clone, PartialEq)]
pub struct CustomDcgmField {
    /// Normalized telemetry name (`DCGM_FI_DEV_SM_CLOCK` -> `sm_clock`).
    pub name: String,
    /// Multiplier applied to the raw exporter value; custom fields use `1.0`.
    pub scale: f64,
    /// Gauge/counter accumulation policy from the CSV `metric_type` column.
    pub kind: GpuMetricKind,
}

/// The decoder field map and accumulator specs produced from one metrics CSV.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LoadedCustomMetrics {
    /// `source_field -> CustomDcgmField`, injected into the DCGM decoder.
    pub decoder_fields: BTreeMap<String, CustomDcgmField>,
    /// Registered metric specs, added to the GPU telemetry accumulator.
    pub specs: Vec<RuntimeGpuMetricSpec>,
}

/// Failure loading a custom GPU-metrics CSV.
#[derive(Debug, thiserror::Error)]
pub enum CustomMetricsError {
    /// The CSV path could not be read (missing file, permission, etc.).
    #[error("GPU metrics file could not be read: {} ({source})", path.display())]
    Read {
        /// Requested CSV path.
        path: PathBuf,
        /// Underlying IO failure.
        #[source]
        source: std::io::Error,
    },
}

/// Reads and parses a DCGM-style custom metrics CSV at `path`.
///
/// A missing file is an error; malformed rows are skipped.
pub fn load_custom_dcgm_metrics(path: &Path) -> Result<LoadedCustomMetrics, CustomMetricsError> {
    let text = std::fs::read_to_string(path).map_err(|source| CustomMetricsError::Read {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(parse_custom_metrics(&text))
}

/// Parses already-read CSV text into decoder fields and accumulator specs.
///
/// Split out from the IO so the row-level parsing rules stay unit-testable.
pub fn parse_custom_metrics(text: &str) -> LoadedCustomMetrics {
    // A built-in field must not be re-added under its source field or normalized name.
    let builtin_source_fields: BTreeSet<&str> =
        DCGM_METRICS.iter().map(|spec| spec.source_field).collect();
    let builtin_names: BTreeSet<&str> = DCGM_METRICS.iter().map(|spec| spec.name).collect();

    let mut loaded = LoadedCustomMetrics::default();
    let mut seen_names: BTreeSet<String> = BTreeSet::new();

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        // Split on the first two commas only, preserving commas in the help message.
        let parts: Vec<&str> = line.splitn(3, ',').map(str::trim).collect();
        if parts.len() != 3 {
            continue;
        }
        let (dcgm_field, metric_type, help_msg) = (parts[0], parts[1], parts[2]);

        // Only DCGM feature-identifier fields, and only gauge/counter rows.
        if !dcgm_field.starts_with("DCGM_FI_") {
            continue;
        }
        let kind = match metric_type {
            "gauge" => GpuMetricKind::Gauge,
            "counter" => GpuMetricKind::Counter,
            _ => continue,
        };

        // A field already served by a built-in spec is not re-registered; its
        // value still decodes and reports through the default mapping.
        if builtin_source_fields.contains(dcgm_field) {
            continue;
        }

        // Python's `build_custom_metrics_from_csv` strips a
        // `DCGM_FI_DEV_` or `DCGM_FI_PROF_` prefix (falling back to the whole
        // field for any other `DCGM_FI_` field) and always prepends `nvidia_`.
        let dcgm_suffix = dcgm_field
            .strip_prefix("DCGM_FI_DEV_")
            .or_else(|| dcgm_field.strip_prefix("DCGM_FI_PROF_"))
            .unwrap_or(dcgm_field);
        // `internal_name` always carries the `nvidia_` prefix (never empty, even
        // for a degenerate `DCGM_FI_DEV_`-only field, which lowers to
        // `dcgm_suffix == ""`); Python's `build_custom_metrics_from_csv` has no
        // empty-name guard either -- it registers that case as a real
        // `nvidia_` metric -- so this only dedups against built-ins and
        // earlier rows in this same file, matching Python's `existing_field_names`.
        let internal_name = format!("nvidia_{}", dcgm_suffix.to_lowercase());
        if builtin_names.contains(internal_name.as_str())
            || !seen_names.insert(internal_name.clone())
        {
            continue;
        }

        let mut display_name = help_msg.split('(').next().unwrap_or("").trim().to_string();
        if display_name.is_empty() {
            display_name = internal_name.replace('_', " ");
        }
        let header = title_case_metric_name(&display_name);
        let unit = infer_unit_from_help(help_msg);

        loaded.decoder_fields.insert(
            dcgm_field.to_string(),
            CustomDcgmField {
                name: internal_name.clone(),
                scale: 1.0,
                kind,
            },
        );
        loaded.specs.push(RuntimeGpuMetricSpec {
            name: internal_name,
            header,
            unit,
            kind,
        });
    }

    loaded
}

/// Infers a metric unit from a `... (in UNIT)` help message.
///
/// Matches `\(in\s+([^\s)]+)\)` case-insensitively,
/// lowercases the captured token, and maps it to a native [`Unit`]. Anything
/// unrecognized falls back to [`Unit::Count`].
fn infer_unit_from_help(help_msg: &str) -> Unit {
    let lower = help_msg.to_lowercase();
    // Scan every `(in` occurrence; the regex requires whitespace then a token
    // then `)`, so a non-matching occurrence (e.g. `(input`) must not abort the
    // search for a later valid `(in UNIT)`.
    let mut search_from = 0;
    while let Some(found) = lower[search_from..].find("(in") {
        let token_start = search_from + found + "(in".len();
        search_from = token_start;
        let after = &lower[token_start..];
        let trimmed = after.trim_start();
        // `\s+` requires at least one whitespace character after `in`.
        if trimmed.len() == after.len() {
            continue;
        }
        let token: String = trimmed
            .chars()
            .take_while(|c| !c.is_whitespace() && *c != ')')
            .collect();
        if token.is_empty() {
            continue;
        }
        if !trimmed[token.len()..].starts_with(')') {
            continue;
        }
        return unit_from_token(&token);
    }
    Unit::Count
}

/// Maps a lowercased unit token to a native [`Unit`].
fn unit_from_token(token: &str) -> Unit {
    match token {
        "w" => Unit::Watt,
        "%" | "percent" => Unit::Percent,
        "gb" | "gib" => Unit::Gigabyte,
        "mb" | "mib" => Unit::Megabyte,
        "kb" | "kib" => Unit::Kilobyte,
        "mhz" => Unit::Megahertz,
        "ghz" => Unit::Gigahertz,
        "c" | "°c" | "celsius" => Unit::Celsius,
        "count" => Unit::Count,
        "us" => Unit::Microsecond,
        "ms" => Unit::Millisecond,
        "s" => Unit::Second,
        "mj" => Unit::Megajoule,
        "j" => Unit::Joule,
        _ => Unit::Count,
    }
}

/// Acronyms kept fully capitalized by [`title_case_metric_name`].
const ACRONYMS: &[&str] = &[
    "gpu", "xid", "sm", "nvlink", "pci", "pcie", "cpu", "ram", "vram", "ecc",
];

/// Return the title-cased console label for a normalized runtime-custom GPU
/// metric name, preserving known uppercase acronyms.
pub fn custom_metric_header(name: &str) -> String {
    title_case_metric_name(&name.replace('_', " "))
}

fn title_case_metric_name(name: &str) -> String {
    name.split_whitespace()
        .map(|word| {
            if ACRONYMS.contains(&word.to_lowercase().as_str()) {
                word.to_uppercase()
            } else {
                capitalize(word)
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Uppercases the first character and lowercases the remainder.
fn capitalize(word: &str) -> String {
    let mut chars = word.chars();
    match chars.next() {
        None => String::new(),
        Some(first) => first.to_uppercase().collect::<String>() + &chars.as_str().to_lowercase(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_csv_dedups_defaults_and_registers_custom_fields_with_units() {
        let csv = "# Custom GPU Metrics Test File\n\
             DCGM_FI_DEV_SM_CLOCK, gauge, SM clock frequency (in MHz)\n\
             DCGM_FI_DEV_MEM_CLOCK, gauge, Memory clock frequency (in MHz)\n\
             DCGM_FI_DEV_MEMORY_TEMP, gauge, Memory temperature (in °C)\n\
             DCGM_FI_DEV_MEM_COPY_UTIL, gauge, Memory copy utilization (in %)\n";
        let loaded = parse_custom_metrics(csv);

        // MEM_COPY_UTIL is a built-in (maps to nvidia_memory_utilization) -> deduped.
        assert_eq!(loaded.specs.len(), 3);
        assert!(
            !loaded
                .decoder_fields
                .contains_key("DCGM_FI_DEV_MEM_COPY_UTIL")
        );

        let by_name: BTreeMap<&str, &RuntimeGpuMetricSpec> =
            loaded.specs.iter().map(|s| (s.name.as_str(), s)).collect();
        assert_eq!(by_name["nvidia_sm_clock"].unit, Unit::Megahertz);
        assert_eq!(by_name["nvidia_sm_clock"].header, "SM Clock Frequency");
        assert_eq!(by_name["nvidia_mem_clock"].unit, Unit::Megahertz);
        assert_eq!(by_name["nvidia_memory_temp"].unit, Unit::Celsius);
        assert_eq!(by_name["nvidia_memory_temp"].header, "Memory Temperature");

        assert_eq!(
            loaded.decoder_fields["DCGM_FI_DEV_SM_CLOCK"],
            CustomDcgmField {
                name: "nvidia_sm_clock".to_string(),
                scale: 1.0,
                kind: GpuMetricKind::Gauge,
            }
        );
    }

    #[test]
    fn invalid_rows_are_skipped_but_valid_custom_survives() {
        let csv = "INVALID_FIELD, gauge, Invalid field name\n\
             DCGM_FI_DEV_GPU_UTIL, invalid_type, Invalid metric type\n\
             DCGM_FI_DEV_SM_CLOCK, gauge, SM clock frequency (in MHz)\n";
        let loaded = parse_custom_metrics(csv);
        assert_eq!(loaded.specs.len(), 1);
        assert_eq!(loaded.specs[0].name, "nvidia_sm_clock");
        assert!(loaded.decoder_fields.contains_key("DCGM_FI_DEV_SM_CLOCK"));
    }

    #[test]
    fn degenerate_dev_prefix_only_field_registers_as_nvidia_underscore() {
        // Python's build_custom_metrics_from_csv has no empty-name guard: a
        // field that is exactly "DCGM_FI_DEV_" (empty suffix after stripping
        // the prefix) still registers as internal_name "nvidia_". The Rust
        // parser must match that rather than silently skip the row.
        let csv = "DCGM_FI_DEV_, gauge, Degenerate field\n";
        let loaded = parse_custom_metrics(csv);
        assert_eq!(loaded.specs.len(), 1);
        assert_eq!(loaded.specs[0].name, "nvidia_");
    }

    #[test]
    fn defaults_in_csv_are_deduplicated() {
        let csv = "DCGM_FI_DEV_GPU_UTIL, gauge, GPU utilization (in %)\n\
             DCGM_FI_DEV_POWER_USAGE, gauge, Power draw (in W)\n\
             DCGM_FI_DEV_SM_CLOCK, gauge, SM clock frequency (in MHz)\n\
             DCGM_FI_DEV_MEM_CLOCK, gauge, Memory clock frequency (in MHz)\n";
        let loaded = parse_custom_metrics(csv);
        let names: BTreeSet<&str> = loaded.specs.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(
            names,
            BTreeSet::from(["nvidia_sm_clock", "nvidia_mem_clock"])
        );
    }

    #[test]
    fn dcgm_fi_prof_fields_strip_the_prof_prefix_not_the_dev_prefix() {
        // Python's `build_custom_metrics_from_csv` special-cases
        // `DCGM_FI_PROF_` the same way as `DCGM_FI_DEV_`: strip that exact prefix,
        // lowercase the remainder, and prepend `nvidia_`.
        let csv = "DCGM_FI_PROF_PCIE_TX_BYTES, counter, PCIe TX bytes (in MB)\n";
        let loaded = parse_custom_metrics(csv);
        assert_eq!(loaded.specs.len(), 1);
        assert_eq!(loaded.specs[0].name, "nvidia_pcie_tx_bytes");
        assert_eq!(
            loaded.decoder_fields["DCGM_FI_PROF_PCIE_TX_BYTES"].name,
            "nvidia_pcie_tx_bytes"
        );
    }

    #[test]
    fn unrecognized_dcgm_fi_prefix_keeps_the_full_suffix() {
        // A `DCGM_FI_` field that is neither `_DEV_` nor `_PROF_` keeps its whole
        // name (minus the `nvidia_` prefix), matching Python's `else` branch.
        let csv = "DCGM_FI_SOME_OTHER_FIELD, gauge, Some other field\n";
        let loaded = parse_custom_metrics(csv);
        assert_eq!(loaded.specs.len(), 1);
        assert_eq!(loaded.specs[0].name, "nvidia_dcgm_fi_some_other_field");
    }

    #[test]
    fn missing_file_is_an_error() {
        let error =
            load_custom_dcgm_metrics(Path::new("/nonexistent/custom_metrics.csv")).unwrap_err();
        assert!(matches!(error, CustomMetricsError::Read { .. }));
    }

    #[test]
    fn unit_inference_matches_python_tokens() {
        assert_eq!(infer_unit_from_help("Power draw (in W)"), Unit::Watt);
        assert_eq!(infer_unit_from_help("Util (in %)"), Unit::Percent);
        assert_eq!(infer_unit_from_help("Clock (in MHz)"), Unit::Megahertz);
        assert_eq!(infer_unit_from_help("Temp (in °C)"), Unit::Celsius);
        assert_eq!(infer_unit_from_help("Unlabeled help"), Unit::Count);
        assert_eq!(
            infer_unit_from_help("Clock (input pin) freq (in MHz)"),
            Unit::Megahertz
        );
        // Python's `unit_mapping` maps the binary-prefixed
        // tokens to the same units as their decimal counterparts.
        assert_eq!(infer_unit_from_help("Memory (in GiB)"), Unit::Gigabyte);
        assert_eq!(infer_unit_from_help("Memory (in MiB)"), Unit::Megabyte);
        assert_eq!(infer_unit_from_help("Memory (in KiB)"), Unit::Kilobyte);
    }

    #[test]
    fn title_case_keeps_acronyms_upper() {
        assert_eq!(title_case_metric_name("gpu power usage"), "GPU Power Usage");
        assert_eq!(title_case_metric_name("xid errors"), "XID Errors");
        assert_eq!(
            title_case_metric_name("sm clock frequency"),
            "SM Clock Frequency"
        );
    }
}
