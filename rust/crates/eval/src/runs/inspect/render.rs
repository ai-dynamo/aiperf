// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The text and HTML renderers for one trajectory view.
//!
//! Both renderers are pure `&TrajectoryView -> bytes` functions; for an
//! identical view the output is byte-identical on every host. The HTML page
//! embeds all data and assets inline, performs no network I/O, and treats
//! every supplied string as text (never markup). The JSON format is the view
//! model's own canonical serialization, emitted by the command layer.

use std::fmt::Write as _;

use aiperf_core::fsio::text::terminal_safe;
use aiperf_results::playback::render::{escape, push_cell, push_td};

use super::view::{PayloadView, TrajectoryView};

/// Render the view as human-readable text: a labeled header, then the
/// timeline with payloads inline.
#[must_use]
pub fn render_text(view: &TrajectoryView) -> String {
    let started = std::time::Instant::now();
    let mut out = String::with_capacity(16 * 1024);
    let header = &view.header;
    out.push_str("eval inspect\n");
    let _ = writeln!(out, "sensitivity: {}", header.sensitivity);
    let _ = writeln!(out, "trial: {}", terminal_safe(&header.identity));
    let _ = writeln!(out, "trajectory_sha256: {}", header.trajectory_sha256);
    let _ = writeln!(out, "records: {}", header.record_count);
    // The seal is an unkeyed digest — say so at the point of claim.
    let _ = writeln!(
        out,
        "sealed: {}",
        if header.sealed {
            "yes (unkeyed)"
        } else {
            "unsealed"
        }
    );
    let _ = writeln!(out, "sessions: {}", header.sessions);
    let _ = writeln!(
        out,
        "model_calls: {} completed, {} failed, {} format errors",
        header.model_calls_completed, header.model_calls_failed, header.format_errors
    );
    let _ = writeln!(out, "tool_calls: {}", header.tool_calls_completed);
    let _ = writeln!(
        out,
        "tokens: {} in ({} cached) / {} out",
        header
            .uncached_input_tokens
            .saturating_add(header.cached_input_tokens),
        header.cached_input_tokens,
        header.output_tokens
    );
    match (&header.stop, header.wall_time_ns) {
        (Some(stop), Some(wall)) => {
            let _ = writeln!(out, "stop: {stop}");
            let _ = writeln!(out, "wall_time_ns: {wall}");
        }
        (Some(stop), None) => {
            let _ = writeln!(out, "stop: {stop}");
        }
        (None, _) => out.push_str("stop: not recorded (session did not stop)\n"),
    }

    out.push_str(&render_timing(view));
    out.push_str("\ntimeline:\n");
    out.push_str("seq  offset_ns       path      kind                   summary\n");
    for row in &view.rows {
        let _ = writeln!(
            out,
            "{:<4} {:<15} {:<9} {:<22} {}",
            row.seq,
            row.offset_ns,
            row.path,
            row.kind,
            terminal_safe(&row.summary)
        );
        for payload in &row.payloads {
            match &payload.payload {
                PayloadView::Full { bytes, text } => {
                    let _ = writeln!(out, "    {} ({} bytes):", payload.role, bytes);
                    for line in text.lines() {
                        let _ = writeln!(out, "        {}", terminal_safe(line));
                    }
                    if text.is_empty() {
                        out.push_str("        <empty>\n");
                    }
                }
                PayloadView::Elided { bytes } => {
                    let _ = writeln!(out, "    {}: elided ({} bytes)", payload.role, bytes);
                }
                PayloadView::NotRetained { bytes } => {
                    let _ = writeln!(out, "    {}: not retained ({} bytes)", payload.role, bytes);
                }
            }
        }
    }
    tracing::info!(
        format = "text",
        records = view.rows.len(),
        bytes = out.len(),
        elapsed_ms = started.elapsed().as_millis(),
        "eval inspect: rendered"
    );
    out
}

/// Render the view as one self-contained HTML document.
#[must_use]
pub fn render_html(view: &TrajectoryView) -> String {
    // HTML renders of large trajectories are the slow case: log per render.
    let started = std::time::Instant::now();
    let mut page = String::with_capacity(64 * 1024);
    page.push_str(concat!(
        "<!--\n",
        "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n",
        "# SPDX-License-Identifier: Apache-2.0\n",
        "-->\n",
    ));
    page.push_str("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n");
    page.push_str("<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n");
    // Defense in depth for a page rendered from untrusted data: no script,
    // no fetches, no media — only the inline style block.
    page.push_str("<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'\">\n");
    page.push_str("<title>AIPerf Trajectory Inspect</title>\n");
    page.push_str("<style>\n");
    page.push_str(CSS);
    page.push_str("</style>\n</head>\n<body>\n");
    page.push_str("<main>\n");

    let header = &view.header;
    page.push_str("<section id=\"summary\" class=\"strip\">\n");
    push_cell(&mut page, "sensitivity", header.sensitivity);
    push_cell(&mut page, "trial", &header.identity);
    push_cell(&mut page, "records", &header.record_count.to_string());
    push_cell(
        &mut page,
        "sealed",
        if header.sealed {
            "yes (unkeyed)"
        } else {
            "unsealed"
        },
    );
    push_cell(&mut page, "sessions", &header.sessions.to_string());
    push_cell(
        &mut page,
        "model calls",
        &format!(
            "{} completed, {} failed, {} format errors",
            header.model_calls_completed, header.model_calls_failed, header.format_errors
        ),
    );
    push_cell(
        &mut page,
        "tool calls",
        &header.tool_calls_completed.to_string(),
    );
    push_cell(
        &mut page,
        "tokens",
        &format!(
            "{} in ({} cached) / {} out",
            header
                .uncached_input_tokens
                .saturating_add(header.cached_input_tokens),
            header.cached_input_tokens,
            header.output_tokens
        ),
    );
    push_cell(
        &mut page,
        "wall time (ns)",
        &header
            .wall_time_ns
            .map(|ns| ns.to_string())
            .unwrap_or_else(|| "not recorded".to_owned()),
    );
    push_cell(
        &mut page,
        "stop",
        header.stop.as_deref().unwrap_or("not recorded"),
    );
    page.push_str("</section>\n");
    page.push_str(&format!(
        "<p class=\"digest\">trajectory sha256: <code>{}</code></p>\n",
        escape(&header.trajectory_sha256)
    ));

    let timing = render_timing(view);
    if !timing.is_empty() {
        page.push_str("<section id=\"model-timing\"><h2>Model timing</h2><pre>");
        page.push_str(&escape(&timing));
        page.push_str("</pre></section>\n");
    }
    page.push_str("<section id=\"timeline\">\n<h2>Timeline</h2>\n");
    page.push_str("<table id=\"events\">\n<thead><tr>");
    page.push_str("<th>seq</th><th>offset (ns)</th><th>path</th><th>kind</th><th>summary</th>");
    page.push_str("</tr></thead>\n<tbody>\n");
    for row in &view.rows {
        page.push_str("<tr>");
        push_td(&mut page, &row.seq.to_string());
        push_td(&mut page, &row.offset_ns.to_string());
        push_td(&mut page, &row.path);
        push_td(&mut page, row.kind);
        push_td(&mut page, &row.summary);
        page.push_str("</tr>\n");
        for payload in &row.payloads {
            page.push_str("<tr class=\"payload\"><td></td><td></td><td></td><td colspan=\"2\">");
            match &payload.payload {
                PayloadView::Full { bytes, text } => {
                    page.push_str(&format!(
                        "<details><summary>{} ({} bytes)</summary><pre>{}</pre></details>",
                        escape(&payload.role),
                        bytes,
                        escape(text)
                    ));
                }
                PayloadView::Elided { bytes } => {
                    page.push_str(&format!(
                        "<span class=\"elided\">{}: elided ({} bytes)</span>",
                        escape(&payload.role),
                        bytes
                    ));
                }
                PayloadView::NotRetained { bytes } => {
                    page.push_str(&format!(
                        "<span class=\"elided\">{}: not retained ({} bytes)</span>",
                        escape(&payload.role),
                        bytes
                    ));
                }
            }
            page.push_str("</td></tr>\n");
        }
    }
    page.push_str("</tbody>\n</table>\n</section>\n");

    page.push_str("<section id=\"fidelity\">\n<h2>Fidelity</h2>\n");
    page.push_str("<p>Every row is one trajectory record in sink sequence order. Elided ");
    page.push_str("payloads are the producer's redaction or this render's --redact projection; not-retained payloads are references ");
    page.push_str("a summary-mode log never stored. Neither is ever substituted with ");
    page.push_str("invented content.</p>\n</section>\n");

    page.push_str("</main>\n</body>\n</html>\n");
    tracing::info!(
        format = "html",
        records = view.rows.len(),
        bytes = page.len(),
        elapsed_ms = started.elapsed().as_millis(),
        "eval inspect: rendered"
    );
    page
}

fn render_timing(view: &TrajectoryView) -> String {
    let mut out = String::new();
    if !view.model_call_timing.is_empty() {
        out.push_str(
            "\nmodel_call_timing (trajectory_clock; event settlement, not request latency; first-token records carry the client-observed arrival):\n",
        );
        for call in &view.model_call_timing {
            let _ = write!(out, "path {} call {}", terminal_safe(&call.path), call.call);
            if let Some(settlement) = call.event_settlement_ns {
                let _ = write!(out, " event_settlement_ns={settlement}");
            }
            for id in &call.tool_call_ids {
                let _ = write!(out, " tool_call_id={}", terminal_safe(id));
            }
            out.push('\n');
        }
    }
    if let Some(capture) = &view.client_capture {
        out.push_str(
            "\nclient_capture (client-plane raw-capture label; not covered by trajectory seal):\n",
        );
        if let Ok(json) = serde_json::to_string_pretty(capture) {
            out.push_str(&terminal_safe(&json));
            out.push('\n');
        }
    }
    out
}

const CSS: &str = "\
:root { color-scheme: light dark; }
body { font-family: system-ui, sans-serif; margin: 0; padding: 1rem; line-height: 1.4; }
main { max-width: 64rem; margin: 0 auto; }
.strip { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-bottom: 1rem; }
.cell { border: 1px solid #888; border-radius: 4px; padding: 0.25rem 0.5rem; }
.cell .label { font-size: 0.75rem; opacity: 0.7; margin-right: 0.4rem; }
.cell .value { font-weight: 600; }
.digest { font-size: 0.85rem; opacity: 0.8; overflow-wrap: anywhere; }
table { border-collapse: collapse; width: 100%; margin-bottom: 1rem; }
th, td { border: 1px solid #888; padding: 0.25rem 0.5rem; text-align: left; font-size: 0.85rem; }
th { background: rgba(128,128,128,0.15); }
tr.payload td { border-top: none; background: rgba(128,128,128,0.06); }
pre { overflow-x: auto; margin: 0.25rem 0; white-space: pre-wrap; overflow-wrap: anywhere; }
.elided { opacity: 0.75; font-style: italic; }
h2 { margin-top: 1.5rem; }
";
