// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Deterministic, self-contained HTML renderer.
//!
//! `render_html` is a pure `BundleView -> Vec<u8>` function. The page embeds all
//! data and assets inline, performs no network I/O, and treats every supplied
//! string as text (never `innerHTML`). For an identical bundle and renderer
//! version the output is byte-identical on every host.

use std::fmt::Write as _;

use crate::playback::view::BundleView;

/// Render a validated bundle view to a self-contained HTML document.
#[must_use]
pub fn render_html(view: &BundleView) -> Vec<u8> {
    let mut page = String::with_capacity(64 * 1024);
    page.push_str("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n");
    page.push_str("<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n");
    page.push_str("<title>AIPerf Playback</title>\n");
    page.push_str("<style>\n");
    page.push_str(CSS);
    page.push_str("</style>\n</head>\n<body>\n");
    page.push_str("<main>\n");

    // Fixed summary strip.
    page.push_str("<section id=\"summary\" class=\"strip\">\n");
    push_cell(&mut page, "bundle", &view.summary.bundle_id);
    push_cell(&mut page, "execution", &view.summary.execution_id);
    push_cell(&mut page, "result", &view.summary.result_state);
    push_cell(
        &mut page,
        "comparability",
        &view.summary.comparability.to_string(),
    );
    push_cell(&mut page, "integrity", &view.summary.integrity_state);
    push_cell(&mut page, "source", &view.summary.source_kind);
    push_cell(&mut page, "redaction", &view.summary.redaction_policy);
    push_cell(&mut page, "events", &view.summary.event_count.to_string());
    page.push_str("</section>\n");

    // Causal timeline: one row per event in (offset_ns, sequence) order.
    page.push_str("<section id=\"timeline\">\n<h2>Timeline</h2>\n");
    page.push_str("<table id=\"events\">\n<thead><tr>");
    page.push_str("<th>seq</th><th>offset (ns)</th><th>kind</th><th>summary</th><th>parents</th>");
    page.push_str("</tr></thead>\n<tbody>\n");
    for row in &view.rows {
        page.push_str("<tr>");
        push_td(&mut page, &row.event.sequence.to_string());
        push_td(&mut page, &row.event.offset_ns.to_string());
        push_td(&mut page, row.kind_label);
        push_td(&mut page, &row.summary);
        push_td(&mut page, &row.event.parent_event_ids.join(", "));
        page.push_str("</tr>\n");
    }
    page.push_str("</tbody>\n</table>\n</section>\n");

    // Artifact descriptors (sorted, digest-only).
    page.push_str("<section id=\"artifacts\">\n<h2>Artifacts</h2>\n");
    if view.artifacts.is_empty() {
        page.push_str("<p class=\"empty\">no artifacts declared</p>\n");
    } else {
        page.push_str("<table>\n<thead><tr><th>digest</th><th>length</th><th>role</th></tr></thead>\n<tbody>\n");
        for artifact in &view.artifacts {
            page.push_str("<tr>");
            push_td(&mut page, &artifact.digest);
            push_td(&mut page, &artifact.length.to_string());
            push_td(&mut page, &artifact.role);
            page.push_str("</tr>\n");
        }
        page.push_str("</tbody>\n</table>\n");
    }
    page.push_str("</section>\n");

    // Fidelity panel: state exactly what this page displays. The canonical JSON
    // `inspect` projection carries every recorded event field; the HTML timeline is a
    // per-event summary, so a fact it does not display is omitted rather than
    // substituted with zero. A fact the producer did not record is never
    // inferred, and a digest is an identity only.
    page.push_str("<section id=\"fidelity\">\n<h2>Fidelity</h2>\n");
    page.push_str("<p>This page renders a per-event summary; the canonical JSON ");
    page.push_str("<code>inspect</code> projection carries every recorded event field. A field ");
    page.push_str("this summary does not display is omitted, never substituted with zero, ");
    page.push_str("and a fact the producer did not record is never inferred. Digests are ");
    page.push_str("identity only and never imply semantic equivalence.</p>\n</section>\n");

    page.push_str("</main>\n</body>\n</html>\n");
    page.into_bytes()
}

/// Append one escaped label/value summary cell.
pub fn push_cell(page: &mut String, label: &str, value: &str) {
    let _ = writeln!(
        page,
        "<div class=\"cell\"><span class=\"label\">{}</span><span class=\"value\">{}</span></div>",
        escape(label),
        escape(value)
    );
}

/// Append one escaped table data cell.
pub fn push_td(page: &mut String, value: &str) {
    let _ = write!(page, "<td>{}</td>", escape(value));
}

/// Escape display text as text nodes; never used for markup.
#[must_use]
pub fn escape(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for character in value.chars() {
        match character {
            '&' => escaped.push_str("&amp;"),
            '<' => escaped.push_str("&lt;"),
            '>' => escaped.push_str("&gt;"),
            '"' => escaped.push_str("&quot;"),
            '\'' => escaped.push_str("&#39;"),
            other => escaped.push(other),
        }
    }
    escaped
}

const CSS: &str = "\
:root { color-scheme: light dark; }
body { font-family: system-ui, sans-serif; margin: 0; padding: 1rem; line-height: 1.4; }
main { max-width: 60rem; margin: 0 auto; }
.strip { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-bottom: 1rem; }
.cell { border: 1px solid #888; border-radius: 4px; padding: 0.25rem 0.5rem; }
.cell .label { font-size: 0.75rem; opacity: 0.7; margin-right: 0.4rem; }
.cell .value { font-weight: 600; }
table { border-collapse: collapse; width: 100%; margin-bottom: 1rem; }
th, td { border: 1px solid #888; padding: 0.25rem 0.5rem; text-align: left; font-size: 0.85rem; }
th { background: rgba(128,128,128,0.15); }
.empty { opacity: 0.7; }
h2 { margin-top: 1.5rem; }
";

#[cfg(test)]
mod tests {
    #[test]
    fn escape_renders_markup_as_text() {
        assert_eq!(
            super::escape(r#"<script>"'&"#),
            "&lt;script&gt;&quot;&#39;&amp;"
        );
    }
}
