// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Vendored HTML template substitution.
//!
//! Mirrors the upstream Python `aiperf.dataset.agentic_code_gen.reporting.templates`
//! module: `__KEY__` literal substring replacement (`render_template`) and inline
//! `<script>` JSON escaping (`script_safe_json`).

/// A vendored HTML template.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Template {
    /// `report.html`.
    Report,
    /// `cache_explorer.html`.
    CacheExplorer,
    /// `simulation.html`.
    Simulation,
}

/// Read a vendored template.
pub fn read_template(template: Template) -> &'static str {
    match template {
        Template::Report => include_str!("templates/report.html"),
        Template::CacheExplorer => include_str!("templates/cache_explorer.html"),
        Template::Simulation => include_str!("templates/simulation.html"),
    }
}

/// Replace every `__KEY__` token in the named template with `replacements[key]`.
///
/// Mirrors the upstream Python `render_template(name, **replacements)` helper.
pub fn render_template(template: Template, replacements: &[(&str, &str)]) -> String {
    let mut rendered = read_template(template).to_string();
    for (k, v) in replacements {
        let token = format!("__{k}__");
        rendered = rendered.replace(&token, v);
    }
    rendered
}

/// Substitutes each `$NAME` / `${NAME}` placeholder using `replacements`,
/// leaving unknown placeholders untouched. Mirrors
/// `string.Template.safe_substitute` from the Python standard library.
///
/// `$$` is rendered as a literal `$` so the dashboard doesn't get to claim
/// literal dollar signs in its own JS / CSS body.
pub fn render_template_safe(template: Template, replacements: &[(&str, &str)]) -> String {
    let src = read_template(template);
    let mut out = String::with_capacity(src.len());
    let bytes = src.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b != b'$' {
            // Safe to push UTF-8 continuation bytes individually; they aren't `$`.
            let ch_end = utf8_char_end(bytes, i);
            out.push_str(&src[i..ch_end]);
            i = ch_end;
            continue;
        }
        // `$` at end of input — keep literal.
        if i + 1 >= bytes.len() {
            out.push('$');
            i += 1;
            continue;
        }
        let next = bytes[i + 1];
        if next == b'$' {
            out.push('$');
            i += 2;
            continue;
        }
        if next == b'{' {
            // ${NAME}
            if let Some(end) = src[i + 2..].find('}') {
                let name = &src[i + 2..i + 2 + end];
                if let Some((_, val)) = replacements.iter().find(|(k, _)| *k == name) {
                    out.push_str(val);
                } else {
                    out.push_str(&src[i..i + 2 + end + 1]);
                }
                i = i + 2 + end + 1;
                continue;
            } else {
                out.push_str(&src[i..]);
                i = bytes.len();
                continue;
            }
        }
        if is_ident_start(next) {
            let mut j = i + 1;
            while j < bytes.len() && is_ident_cont(bytes[j]) {
                j += 1;
            }
            let name = &src[i + 1..j];
            if let Some((_, val)) = replacements.iter().find(|(k, _)| *k == name) {
                out.push_str(val);
            } else {
                out.push_str(&src[i..j]);
            }
            i = j;
            continue;
        }
        // `$` followed by some other byte — keep literal.
        out.push('$');
        i += 1;
    }
    out
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn utf8_char_end(bytes: &[u8], start: usize) -> usize {
    let b0 = bytes[start];
    let extra = if b0 < 0x80 {
        0
    } else if b0 < 0xC0 {
        1
    } else if b0 < 0xE0 {
        2
    } else if b0 < 0xF0 {
        3
    } else {
        4
    };
    (start + 1 + extra).min(bytes.len())
}

/// Serialize `value` as compact JSON suitable for an inline `<script>` body.
///
/// Mirrors the upstream Python `script_safe_json`:
/// `orjson.dumps(...).decode("utf-8").replace("</", "<\\/")`.
pub fn script_safe_json<T: serde::Serialize>(value: &T) -> serde_json::Result<String> {
    Ok(serde_json::to_string(value)?.replace("</", "<\\/"))
}
