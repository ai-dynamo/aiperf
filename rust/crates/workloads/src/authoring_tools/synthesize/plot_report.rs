// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! `report.html` producer (Plotly cards grid with Plotly CDN script tag).
//!
//! Byte-equal port of the upstream Python
//! `aiperf.dataset.agentic_code_gen.reporting.plot_report.render_plot_report` (pinned ai-dynamo/aiperf @ 62510dc2b).
//!
//! Each card is the canonical `pio.to_html(fig, full_html=False,
//! include_plotlyjs=False, div_id="plot-N")` byte stream: a
//! `<div class="plotly-graph-div">` plus a `<script type="text/javascript">`
//! invoking `Plotly.newPlot(...)` with three positional arguments (data,
//! layout, config) on a fixed-indentation lattice. Array `x`/`y` fields are
//! encoded as Plotly v2 bdata (`{"dtype":"i4"|"f8","bdata":"<base64-le>"}`)
//! whenever the upstream `np.ndarray` is integer- or float-typed; the literal
//! `["v0","v1",...]` form is used only for the per-session line charts where
//! upstream passes Python lists (Context Growth, Cache Hit Rate Evolution).
//!
//! The `plotly_white` template is vendored verbatim at
//! `plotly_white_template.json` because Plotly inlines the full 6,667-byte
//! template under `layout.template` for every figure.

use std::fmt::Write as _;
use std::path::Path;

use aiperf_core::cpython_compat::repr::float_str;

use super::templates::{Template, render_template};
use super::trace::ParsedTurn;

const PLOTLY_CDN: &str = "https://cdn.plot.ly/plotly-2.35.2.min.js";

const PLOTLY_WHITE_TEMPLATE: &str = include_str!("plotly_white_template.json");

/// One `<div class="card">` whose embedded JS calls `Plotly.newPlot` for the
/// figure described by `data_json` / `layout_extra_json`.
///
/// `layout_extra_json` carries the per-figure overrides that follow the
/// constant `template` (title, xaxis, yaxis). Caller supplies them as a JSON
/// fragment like `"\"title\":{\"text\":\"ISL Distribution\"},..."` so this
/// helper can assemble the final layout without re-parsing.
fn render_card(
    idx: usize,
    span2: bool,
    data_json: &str,
    title: &str,
    xaxis_title: &str,
    yaxis_title: &str,
) -> String {
    let plot_id = format!("plot-{idx}");
    let cls = if span2 { "card span2" } else { "card" };
    let layout = format!(
        "{{\"height\":320,\"margin\":{{\"b\":40,\"l\":50,\"r\":20,\"t\":40}},\
         \"template\":{PLOTLY_WHITE_TEMPLATE},\
         \"title\":{{\"text\":{}}},\
         \"xaxis\":{{\"title\":{{\"text\":{}}}}},\
         \"yaxis\":{{\"title\":{{\"text\":{}}}}}}}",
        json_string(title),
        json_string(xaxis_title),
        json_string(yaxis_title),
    );
    // Match upstream pio.to_html whitespace exactly:
    //   `<div>` + 28 spaces + `<div id="plot-N" ...></div>` + 12 spaces +
    //   `<script type="text/javascript">` + 16 spaces +
    //   `window.PLOTLYENV=window.PLOTLYENV || {};` + 32 spaces +
    //   `if (document.getElementById("plot-N")) {` + 20 spaces +
    //   `Plotly.newPlot(` + 24 spaces + `"plot-N",` + 24 spaces +
    //   `[data],` + 24 spaces + `{layout},` + 24 spaces +
    //   `{"responsive": true}` + 20 spaces + `)` + 16 spaces +
    //   `};` + 12 spaces + `</script>` + 8 spaces + `</div>`
    format!(
        "<div class=\"{cls}\"><div>                            \
         <div id=\"{plot_id}\" class=\"plotly-graph-div\" style=\"height:320px; width:100%;\"></div>            \
         <script type=\"text/javascript\">                \
         window.PLOTLYENV=window.PLOTLYENV || {{}};                                \
         if (document.getElementById(\"{plot_id}\")) {{                    \
         Plotly.newPlot(                        \
         \"{plot_id}\",                        \
         [{data_json}],                        \
         {layout},                        \
         {{\"responsive\": true}}                    \
         )                }};            \
         </script>        </div></div>"
    )
}

/// JSON-encode a string the way `json.dumps` does for the small ASCII-only
/// axis titles we emit: wrap in `"` and escape the four characters Plotly's
/// own encoder escapes. (No title we emit contains control characters.)
fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Encode a `&[i64]` slice as a Plotly bdata `i4` payload (base64 of
/// little-endian i32 values).
fn bdata_i4(values: &[i64]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&(*v as i32).to_le_bytes());
    }
    base64_encode(&bytes)
}

/// Encode a `&[f64]` slice as a Plotly bdata `f8` payload (base64 of
/// little-endian f64 bits).
fn bdata_f8(values: &[f64]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 8);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    base64_encode(&bytes)
}

fn base64_encode(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(ALPHABET[(n >> 18) as usize & 0x3F] as char);
        out.push(ALPHABET[(n >> 12) as usize & 0x3F] as char);
        if chunk.len() > 1 {
            out.push(ALPHABET[(n >> 6) as usize & 0x3F] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(ALPHABET[n as usize & 0x3F] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Escape a base64 bdata payload the way Plotly's `to_html` does: every `/`
/// becomes the six-character escape `\u002f`. Plotly's JSON serializer escapes
/// `/` so the embedded `<script>` body never contains the literal bytes `</`
/// (which would close the script tag early under some HTML parsers).
fn escape_bdata(bdata: &str) -> String {
    bdata.replace('/', "\\u002f")
}

/// Build the data payload for a Histogram card. The trace `x` is bdata
/// encoded; `dtype` is `i4` when every value came from an integer source
/// (`total_isl`, `initial_context`) and `f8` otherwise.
fn histogram_data_json_i4(values: &[i64]) -> String {
    let bdata = escape_bdata(&bdata_i4(values));
    format!(
        "{{\"marker\":{{\"color\":\"#76B900\"}},\"showlegend\":false,\
         \"x\":{{\"dtype\":\"i4\",\"bdata\":\"{bdata}\"}},\"type\":\"histogram\"}}"
    )
}

fn histogram_data_json_f8(values: &[f64]) -> String {
    let bdata = escape_bdata(&bdata_f8(values));
    format!(
        "{{\"marker\":{{\"color\":\"#76B900\"}},\"showlegend\":false,\
         \"x\":{{\"dtype\":\"f8\",\"bdata\":\"{bdata}\"}},\"type\":\"histogram\"}}"
    )
}

/// Format a literal JSON int array the way `json.dumps` does (`[0,1,2]`).
fn int_list_json(values: &[i64]) -> String {
    let mut out = String::with_capacity(values.len() * 4 + 2);
    out.push('[');
    for (i, v) in values.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write!(&mut out, "{v}").ok();
    }
    out.push(']');
    out
}

/// Format a literal JSON float array. Python's `json.dumps` renders finite
/// doubles with `float.__repr__`, which `float_str` reproduces.
fn float_list_json(values: &[f64]) -> String {
    let mut out = String::with_capacity(values.len() * 18 + 2);
    out.push('[');
    for (i, v) in values.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_python_float(&mut out, *v);
    }
    out.push(']');
    out
}

/// Format one f64 the way Python's `json.dumps` does: `NaN`/`Infinity`
/// spellings for non-finite values, CPython `float.__repr__` otherwise.
fn push_python_float(out: &mut String, v: f64) {
    if v.is_nan() {
        out.push_str("NaN");
        return;
    }
    if v.is_infinite() {
        out.push_str(if v.is_sign_positive() {
            "Infinity"
        } else {
            "-Infinity"
        });
        return;
    }
    out.push_str(&float_str(v));
}

/// Build the Context Growth card data: one `scatter` trace per sample session
/// with literal x (turn indices) and y (cumulative context).
fn context_growth_data_json(
    sessions: &[(String, Vec<ParsedTurn>)],
    sample_ids: &[String],
) -> String {
    let mut traces = Vec::with_capacity(sample_ids.len());
    for sid in sample_ids {
        if let Some((_, turns)) = sessions.iter().find(|(s, _)| s == sid) {
            let x: Vec<i64> = (0..turns.len() as i64).collect();
            let y: Vec<i64> = super::report::reconstruct_cumulative_context(turns);
            let name8: String = sid.chars().take(8).collect();
            traces.push(format!(
                "{{\"mode\":\"lines\",\"name\":{},\"x\":{},\"y\":{},\"type\":\"scatter\"}}",
                json_string(&name8),
                int_list_json(&x),
                int_list_json(&y),
            ));
        }
    }
    traces.join(",")
}

/// Build the Cache Hit Rate Evolution card data: per-session `first_unseen /
/// len(hash_ids)` over each turn in insertion order.
fn cache_evolution_data_json(
    sessions: &[(String, Vec<ParsedTurn>)],
    sample_ids: &[String],
) -> String {
    let mut traces = Vec::with_capacity(sample_ids.len());
    for sid in sample_ids {
        if let Some((_, turns)) = sessions.iter().find(|(s, _)| s == sid) {
            let mut seen: std::collections::HashSet<i64> = std::collections::HashSet::new();
            let mut rates: Vec<f64> = Vec::with_capacity(turns.len());
            for turn in turns {
                if turn.hash_ids.is_empty() {
                    rates.push(0.0);
                } else {
                    let mut first_unseen = turn.hash_ids.len();
                    for (idx, hid) in turn.hash_ids.iter().enumerate() {
                        if !seen.contains(hid) {
                            first_unseen = idx;
                            break;
                        }
                    }
                    rates.push(first_unseen as f64 / turn.hash_ids.len() as f64);
                    seen.extend(turn.hash_ids.iter().copied());
                }
            }
            let x: Vec<i64> = (0..turns.len() as i64).collect();
            let name8: String = sid.chars().take(8).collect();
            traces.push(format!(
                "{{\"mode\":\"lines\",\"name\":{},\"x\":{},\"y\":{},\"type\":\"scatter\"}}",
                json_string(&name8),
                int_list_json(&x),
                float_list_json(&rates),
            ));
        }
    }
    traces.join(",")
}

/// Build the Cache Hit Scatter card data (single `scattergl` trace with
/// bdata-encoded x and y).
fn cache_hit_scatter_data_json(total_isl: &[i64], seq_hr: &[f64]) -> String {
    let x_bdata = escape_bdata(&bdata_i4(total_isl));
    let y_bdata = escape_bdata(&bdata_f8(seq_hr));
    format!(
        "{{\"marker\":{{\"color\":\"#76B900\",\"opacity\":0.5,\"size\":3}},\
         \"mode\":\"markers\",\"showlegend\":false,\
         \"x\":{{\"dtype\":\"i4\",\"bdata\":\"{x_bdata}\"}},\
         \"y\":{{\"dtype\":\"f8\",\"bdata\":\"{y_bdata}\"}},\"type\":\"scattergl\"}}"
    )
}

/// Python's `key.replace("_", " ").title()` — capitalize the first letter of
/// every whitespace-separated word, lower-case the rest.
fn python_title(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut at_word_start = true;
    for ch in s.chars() {
        if ch == ' ' {
            out.push(' ');
            at_word_start = true;
        } else if at_word_start {
            out.extend(ch.to_uppercase());
            at_word_start = false;
        } else {
            out.extend(ch.to_lowercase());
        }
    }
    out
}

const HISTOGRAM_KEYS: &[(&str, &str)] = &[
    ("total_isl", "ISL Distribution"),
    ("total_osl", "OSL Distribution"),
    ("initial_context", "Initial Context (Turn 0 Input Length)"),
    ("new_tokens_per_turn", "New Tokens Per Turn"),
    ("generation_length", "Generation Length"),
    ("inter_turn_delay_s", "Inter-Turn Delay (s)"),
    ("turns_per_session", "Turns Per Session"),
    ("hash_id_block_count", "Hash ID Blocks Per Turn"),
    ("request_latency_s", "Estimated Request Latency (s)"),
    ("session_duration_min", "Estimated Session Duration (min)"),
];

const CACHE_HISTOGRAM_KEYS: &[(&str, &str)] = &[
    ("prefix_length", "Prefix Length (tokens)"),
    ("unique_prompt_length", "Unique Prompt Length (tokens)"),
    ("prefix_ratio", "Prefix Ratio"),
    ("sequential_cache_hit_rate", "Sequential Cache Hit Rate"),
];

/// The full set of per-metric series this report consumes. Mirrors the
/// upstream `metrics.report_metrics` and `metrics.extract_cache_metrics`
/// return shapes, with `i4` keys held as `Vec<i64>` and `f8` keys held as
/// `Vec<f64>`.
pub struct ReportMetrics {
    pub total_isl: Vec<i64>,
    pub total_osl: Vec<f64>,
    pub initial_context: Vec<i64>,
    pub new_tokens_per_turn: Vec<f64>,
    pub generation_length: Vec<f64>,
    pub inter_turn_delay_s: Vec<f64>,
    pub turns_per_session: Vec<f64>,
    pub hash_id_block_count: Vec<f64>,
    pub request_latency_s: Vec<f64>,
    pub session_duration_min: Vec<f64>,
    pub prefix_length: Vec<f64>,
    pub unique_prompt_length: Vec<f64>,
    pub prefix_ratio: Vec<f64>,
    pub sequential_cache_hit_rate: Vec<f64>,
    /// Insertion-ordered (session_id, turns) so sample sessions reproduce
    /// upstream's `list(sessions.keys())[:10]` ordering.
    pub sessions: Vec<(String, Vec<ParsedTurn>)>,
}

impl ReportMetrics {
    fn get_i4(&self, key: &str) -> Option<&[i64]> {
        match key {
            "total_isl" => Some(&self.total_isl),
            "initial_context" => Some(&self.initial_context),
            _ => None,
        }
    }

    fn get_f8(&self, key: &str) -> Option<&[f64]> {
        match key {
            "total_osl" => Some(&self.total_osl),
            "new_tokens_per_turn" => Some(&self.new_tokens_per_turn),
            "generation_length" => Some(&self.generation_length),
            "inter_turn_delay_s" => Some(&self.inter_turn_delay_s),
            "turns_per_session" => Some(&self.turns_per_session),
            "hash_id_block_count" => Some(&self.hash_id_block_count),
            "request_latency_s" => Some(&self.request_latency_s),
            "session_duration_min" => Some(&self.session_duration_min),
            "prefix_length" => Some(&self.prefix_length),
            "unique_prompt_length" => Some(&self.unique_prompt_length),
            "prefix_ratio" => Some(&self.prefix_ratio),
            "sequential_cache_hit_rate" => Some(&self.sequential_cache_hit_rate),
            _ => None,
        }
    }
}

/// Render the dashboard by emitting one card per available metric, mirroring
/// the upstream card-list layout. The 14 histogram cards come first (10
/// non-cache + 4 cache), then up to 3 span-2 cards.
pub fn render_plot_report(metrics: &ReportMetrics) -> String {
    let mut cards_html = String::new();
    let mut idx = 0usize;

    for (key, title) in HISTOGRAM_KEYS {
        // `total_isl` and `initial_context` were appended as `int` upstream
        // (Plotly dtype `i4`); everything else is `f8`. A key with no series
        // or an empty one renders no card.
        let data = match (metrics.get_i4(key), metrics.get_f8(key)) {
            (Some(values), _) if !values.is_empty() => histogram_data_json_i4(values),
            (None, Some(values)) if !values.is_empty() => histogram_data_json_f8(values),
            _ => continue,
        };
        let xaxis = python_title(&key.replace('_', " "));
        cards_html.push_str(&render_card(idx, false, &data, title, &xaxis, "Count"));
        idx += 1;
    }
    for (key, title) in CACHE_HISTOGRAM_KEYS {
        let Some(values) = metrics.get_f8(key).filter(|values| !values.is_empty()) else {
            continue;
        };
        let xaxis = python_title(&key.replace('_', " "));
        let data = histogram_data_json_f8(values);
        cards_html.push_str(&render_card(idx, false, &data, title, &xaxis, "Count"));
        idx += 1;
    }

    let sample_ids: Vec<String> = metrics
        .sessions
        .iter()
        .take(10)
        .map(|(sid, _)| sid.clone())
        .collect();

    if !sample_ids.is_empty() {
        let data = context_growth_data_json(&metrics.sessions, &sample_ids);
        cards_html.push_str(&render_card(
            idx,
            true,
            &data,
            "Context Growth (Sample Sessions)",
            "Turn Index",
            "Input Length (tokens)",
        ));
        idx += 1;
    }

    // Upstream gate: `"per_session_cache_hit_rate" in metrics` — that metric
    // is always produced when `extract_cache_metrics` ran (i.e. cache metrics
    // exist), so we mirror it as "any cache metric was extracted".
    if !sample_ids.is_empty() && !metrics.sequential_cache_hit_rate.is_empty() {
        let data = cache_evolution_data_json(&metrics.sessions, &sample_ids);
        cards_html.push_str(&render_card(
            idx,
            true,
            &data,
            "Per-Session Cache Hit Rate Evolution",
            "Turn Index",
            "Cache Hit Rate",
        ));
        idx += 1;
    }

    if !metrics.sequential_cache_hit_rate.is_empty() && !metrics.total_isl.is_empty() {
        let data =
            cache_hit_scatter_data_json(&metrics.total_isl, &metrics.sequential_cache_hit_rate);
        cards_html.push_str(&render_card(
            idx,
            true,
            &data,
            "Cache Hit Rate vs Input Length",
            "Input Length (tokens)",
            "Sequential Cache Hit Rate",
        ));
    }

    render_template(
        Template::Report,
        &[("PLOTLY_JS_CDN", PLOTLY_CDN), ("CARDS_HTML", &cards_html)],
    )
}

/// Write `report.html` from metrics.
pub fn write_plot_report(metrics: &ReportMetrics, output_path: &Path) -> anyhow::Result<()> {
    let html = render_plot_report(metrics);
    std::fs::write(output_path, html)
        .map_err(|e| anyhow::anyhow!("failed to write {}: {e}", output_path.display()))?;
    Ok(())
}
