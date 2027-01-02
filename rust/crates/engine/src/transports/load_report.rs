// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! ORCA endpoint-load-report decoding.
//!
//! ORCA (Open Request Cost Aggregation) lets a backend report its own load back
//! to the client on each response. Envoy's native-HTTP form carries it in one
//! format-tagged response header, so consuming it is a transport-level fact and
//! is kept out of the endpoint adapters.

use std::collections::BTreeMap;

use aiperf_core::model::exchange::dispatch::ObservedLoadReport;

/// Response header carrying one ORCA load report.
///
/// Hyper lowercases header names on receipt, so this is the exact key stored in
/// [`RequestRecord::response_headers`](aiperf_core::model::exchange::measure::RequestRecord).
pub const ORCA_LOAD_HEADER: &str = "endpoint-load-metrics";

/// Largest header value this parser will look at.
///
/// A router is expected to report a handful of gauges; anything past this is a
/// hostile or broken peer, and the value arrives once per response, so it is
/// refused rather than retained per record.
pub(crate) const MAX_HEADER_VALUE_BYTES: usize = 16 * 1024;

/// Largest number of entries one report may carry.
///
/// Bounds per-record memory independently of the byte cap, since a compact
/// value can still name many short keys. `TEXT` counts every `key=value` pair
/// and `JSON` counts the two open maps.
pub(crate) const MAX_MAP_ENTRIES: usize = 256;

/// Why one `endpoint-load-metrics` header value could not be decoded.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LoadReportParseError {
    /// The header was present but carried no value.
    #[error("empty endpoint-load-metrics value")]
    Empty,
    /// The value exceeded `MAX_HEADER_VALUE_BYTES`.
    #[error("endpoint-load-metrics value of {len} bytes is too large")]
    TooLarge {
        /// Length of the refused value in bytes.
        len: usize,
    },
    /// The value carried more entries than `MAX_MAP_ENTRIES`.
    #[error("endpoint-load-metrics value exceeds {limit} map entries")]
    TooManyEntries {
        /// The exceeded limit.
        limit: usize,
    },
    /// A `TEXT` entry carried no `=` or `:` key/value separator.
    #[error("TEXT entry has no '=' or ':' separator")]
    MalformedText,
    /// A `JSON` payload was not valid JSON, or was not an ORCA load report.
    #[error("malformed JSON load report: {0}")]
    MalformedJson(String),
}

/// `OrcaLoadReport` as spelled by proto3 JSON.
///
/// Unknown fields are ignored rather than rejected: the report is authored by a
/// foreign router against an evolving proto, so a field this build does not know
/// must not discard the fields it does. Both spellings a proto3-JSON loader
/// emits are accepted, because ignoring an unknown field would otherwise turn a
/// canonical lowerCamelCase report into a silent "no load" instead of a refusal.
#[derive(serde::Deserialize)]
struct JsonLoadReport {
    #[serde(alias = "cpuUtilization")]
    cpu_utilization: Option<f64>,
    #[serde(alias = "memUtilization")]
    mem_utilization: Option<f64>,
    #[serde(alias = "applicationUtilization")]
    application_utilization: Option<f64>,
    #[serde(alias = "rpsFractional")]
    rps_fractional: Option<f64>,
    eps: Option<f64>,
    #[serde(default, alias = "namedMetrics")]
    named_metrics: BTreeMap<String, f64>,
    #[serde(default)]
    utilization: BTreeMap<String, f64>,
}

/// An empty report; `raw` is filled in by the caller once decoding succeeds.
fn empty_report() -> ObservedLoadReport {
    ObservedLoadReport {
        raw: String::new(),
        cpu_utilization: None,
        mem_utilization: None,
        application_utilization: None,
        rps_fractional: None,
        eps: None,
        named_metrics: BTreeMap::new(),
        utilization: BTreeMap::new(),
    }
}

/// Whether one reported number may be retained.
///
/// Every ORCA quantity is a utilization, a rate, or an error count, so a
/// negative value is as meaningless as a non-finite one and Envoy's own parser
/// rejects both. Nothing downstream re-checks this, and a non-finite `f64`
/// cannot be written at a serialization boundary, so the value is dropped here.
fn is_reportable(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

/// Keep a reported number only if it is finite and non-negative.
fn reportable(value: Option<f64>) -> Option<f64> {
    value.filter(|v| is_reportable(*v))
}

/// Retain only the reportable entries of one open map, in place.
fn retain_reportable(map: &mut BTreeMap<String, f64>) {
    map.retain(|_, v| is_reportable(*v));
}

/// Decode one `endpoint-load-metrics` header value into an observed report.
///
/// Envoy's native-HTTP ORCA form tags the value with `TEXT`, `JSON`, or `BIN`.
/// An unrecognized leading token is read as `TEXT`, so a bare `k=v` list from a
/// non-Envoy producer is still captured; this is a deliberate divergence from
/// Envoy, which refuses an unknown prefix, and `raw` preserves the truth either
/// way. `BIN` carries a base64 `xds.data.orca.v3.OrcaLoadReport`, which is
/// retained verbatim without a protobuf decoder, leaving the typed fields unset.
///
/// The verbatim value is always retained, so an unrecognized dialect is still
/// reportable even when no typed field can be recovered from it. Every number
/// this returns is finite and non-negative: non-finite, negative, and
/// unparseable values are dropped, never stored.
pub fn parse_orca_load_report(value: &str) -> Result<ObservedLoadReport, LoadReportParseError> {
    if value.len() > MAX_HEADER_VALUE_BYTES {
        return Err(LoadReportParseError::TooLarge { len: value.len() });
    }
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(LoadReportParseError::Empty);
    }

    let (tag, payload) = trimmed
        .split_once(char::is_whitespace)
        .map_or((trimmed, ""), |(tag, rest)| (tag, rest.trim_start()));

    let mut report = if tag.eq_ignore_ascii_case("JSON") {
        parse_json_payload(payload)?
    } else if tag.eq_ignore_ascii_case("BIN") {
        // The base64 proto stays in `raw`: decoding it would pull in a protobuf
        // dependency for a dialect no producer is known to emit. `raw` retains
        // the whole verbatim header including the `BIN` tag, not the bare
        // payload, so the observation still names the dialect it came from.
        // A router emitting BIN emits it on every response, so this reports the
        // undecoded dialect once per process rather than once per request.
        static BIN_REPORTED: std::sync::Once = std::sync::Once::new();
        BIN_REPORTED.call_once(|| {
            tracing::debug!("retaining BIN endpoint-load-metrics payloads undecoded");
        });
        empty_report()
    } else {
        let text = if tag.eq_ignore_ascii_case("TEXT") {
            payload
        } else {
            trimmed
        };
        parse_text_payload(text)?
    };

    if report.named_metrics.len() + report.utilization.len() > MAX_MAP_ENTRIES {
        return Err(LoadReportParseError::TooManyEntries {
            limit: MAX_MAP_ENTRIES,
        });
    }
    report.raw = value.to_string();
    Ok(report)
}

/// Decode a `TEXT` payload of comma-separated key/value pairs.
///
/// Envoy splits each entry on the first `=` or `:`, so both separators are
/// accepted here. Unknown keys and unparseable, non-finite, or negative numbers
/// are dropped; an entry with no separator is a structural error and refuses the
/// whole value.
fn parse_text_payload(payload: &str) -> Result<ObservedLoadReport, LoadReportParseError> {
    let mut report = empty_report();
    let mut entries = 0usize;
    for entry in payload.split(',') {
        let entry = entry.trim();
        if entry.is_empty() {
            continue;
        }
        let separator = entry
            .find(['=', ':'])
            .ok_or(LoadReportParseError::MalformedText)?;
        let (key, raw_value) = (&entry[..separator], &entry[separator + 1..]);
        entries += 1;
        if entries > MAX_MAP_ENTRIES {
            return Err(LoadReportParseError::TooManyEntries {
                limit: MAX_MAP_ENTRIES,
            });
        }
        let Some(parsed) = raw_value
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|v| is_reportable(*v))
        else {
            continue;
        };
        let key = key.trim();
        match key {
            "cpu_utilization" => report.cpu_utilization = Some(parsed),
            "mem_utilization" => report.mem_utilization = Some(parsed),
            "application_utilization" => report.application_utilization = Some(parsed),
            "rps_fractional" => report.rps_fractional = Some(parsed),
            "eps" => report.eps = Some(parsed),
            _ => {
                if let Some(name) = key.strip_prefix("named_metrics.") {
                    report.named_metrics.insert(name.to_string(), parsed);
                } else if let Some(name) = key.strip_prefix("utilization.") {
                    report.utilization.insert(name.to_string(), parsed);
                }
            }
        }
    }
    Ok(report)
}

/// Decode a proto3-JSON `OrcaLoadReport` payload.
fn parse_json_payload(payload: &str) -> Result<ObservedLoadReport, LoadReportParseError> {
    let decoded: JsonLoadReport = serde_json::from_str(payload)
        .map_err(|error| LoadReportParseError::MalformedJson(error.to_string()))?;
    let mut named_metrics = decoded.named_metrics;
    let mut utilization = decoded.utilization;
    retain_reportable(&mut named_metrics);
    retain_reportable(&mut utilization);
    Ok(ObservedLoadReport {
        raw: String::new(),
        cpu_utilization: reportable(decoded.cpu_utilization),
        mem_utilization: reportable(decoded.mem_utilization),
        application_utilization: reportable(decoded.application_utilization),
        rps_fractional: reportable(decoded.rps_fractional),
        eps: reportable(decoded.eps),
        named_metrics,
        utilization,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_report_decodes_typed_fields_and_open_maps() {
        let report = parse_orca_load_report(
            "TEXT cpu_utilization=0.5, eps=1.5, named_metrics.kv_cache=0.75, \
             utilization.gpu=0.9, unrecognized=3",
        )
        .expect("a well-formed TEXT value decodes");

        assert_eq!(report.cpu_utilization, Some(0.5));
        assert_eq!(report.eps, Some(1.5));
        assert_eq!(report.named_metrics.get("kv_cache"), Some(&0.75));
        assert_eq!(report.utilization.get("gpu"), Some(&0.9));
        assert!(!report.named_metrics.contains_key("unrecognized"));
        assert!(report.raw.starts_with("TEXT cpu_utilization=0.5"));
    }

    #[test]
    fn malformed_values_are_refused() {
        assert_eq!(
            parse_orca_load_report("   "),
            Err(LoadReportParseError::Empty)
        );
        assert_eq!(
            parse_orca_load_report("TEXT cpu_utilization 0.5"),
            Err(LoadReportParseError::MalformedText)
        );
        assert!(matches!(
            parse_orca_load_report("JSON {\"cpu_utilization\":"),
            Err(LoadReportParseError::MalformedJson(_))
        ));
    }

    #[test]
    fn oversize_and_overlong_values_are_refused() {
        let oversize = format!("TEXT {}", "cpu_utilization=0.5,".repeat(2048));
        assert!(oversize.len() > MAX_HEADER_VALUE_BYTES);
        assert_eq!(
            parse_orca_load_report(&oversize),
            Err(LoadReportParseError::TooLarge {
                len: oversize.len()
            })
        );

        let entries = (0..MAX_MAP_ENTRIES + 1)
            .map(|i| format!("named_metrics.k{i}=1"))
            .collect::<Vec<_>>()
            .join(",");
        assert_eq!(
            parse_orca_load_report(&format!("TEXT {entries}")),
            Err(LoadReportParseError::TooManyEntries {
                limit: MAX_MAP_ENTRIES
            })
        );
    }

    // Finiteness and non-negativity are enforced here, so neither can
    // reach a serialization boundary; one bad entry must not discard the rest.
    #[test]
    fn non_finite_negative_and_unparseable_numbers_are_dropped() {
        let report = parse_orca_load_report(
            "TEXT cpu_utilization=1e400, eps=abc, mem_utilization=-0.5, \
             named_metrics.kv_cache=-1, utilization.gpu=0.5",
        )
        .expect("the surrounding value is still well-formed");

        assert_eq!(report.cpu_utilization, None);
        assert_eq!(report.eps, None);
        assert_eq!(report.mem_utilization, None);
        assert!(report.named_metrics.is_empty());
        assert_eq!(report.utilization.get("gpu"), Some(&0.5));
    }

    // Envoy splits a TEXT entry on the first `=` or `:`, and `:` is the
    // spelling real producers emit.
    #[test]
    fn colon_separated_text_entries_decode() {
        let report = parse_orca_load_report("TEXT cpu_utilization:0.25, named_metrics.queue:4")
            .expect("a colon-separated TEXT value decodes");

        assert_eq!(report.cpu_utilization, Some(0.25));
        assert_eq!(report.named_metrics.get("queue"), Some(&4.0));
    }

    // A proto3-JSON loader accepts both spellings; ignoring the camelCase one
    // would report "no load" rather than refusing.
    #[test]
    fn json_report_decodes_both_proto3_spellings() {
        let snake = parse_orca_load_report(
            r#"JSON {"cpu_utilization":0.5,"named_metrics":{"kv_cache":0.75}}"#,
        )
        .expect("a snake_case JSON report decodes");
        let camel = parse_orca_load_report(
            r#"JSON {"cpuUtilization":0.5,"namedMetrics":{"kv_cache":0.75}}"#,
        )
        .expect("a lowerCamelCase JSON report decodes");

        assert_eq!(snake.cpu_utilization, Some(0.5));
        assert_eq!(snake.named_metrics.get("kv_cache"), Some(&0.75));
        assert_eq!(camel.cpu_utilization, snake.cpu_utilization);
        assert_eq!(camel.named_metrics, snake.named_metrics);
    }

    // Base64 padding makes a misrouted BIN payload look like an empty TEXT
    // report rather than an error, so the tag dispatch is asserted directly.
    #[test]
    fn bin_payload_is_retained_without_typed_fields() {
        let report =
            parse_orca_load_report("BIN Y3B1PTAuNQ==").expect("a BIN value is retained undecoded");

        assert_eq!(report.raw, "BIN Y3B1PTAuNQ==");
        assert_eq!(report.cpu_utilization, None);
        assert!(report.named_metrics.is_empty());
        assert!(report.utilization.is_empty());
    }
}
