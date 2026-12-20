// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Clipboard (OSC 52, like Textual's `copy_to_clipboard`) and SVG screenshots.

use std::fmt::Write as _;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use ratatui::buffer::Buffer;
use ratatui::style::{Color, Modifier};

/// The OSC 52 sequence that sets the system clipboard; works over SSH.
#[must_use]
pub fn osc52(text: &str) -> String {
    format!("\x1b]52;c;{}\x07", STANDARD.encode(text))
}

fn hex(color: Color, fallback: &str) -> String {
    match color {
        Color::Rgb(r, g, b) => format!("#{r:02x}{g:02x}{b:02x}"),
        _ => fallback.to_owned(),
    }
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Render the buffer as a standalone SVG (one rect + text run per styled cell run).
#[must_use]
pub fn svg(buf: &Buffer, title: &str) -> String {
    const CELL_W: f64 = 9.0;
    const CELL_H: f64 = 18.0;
    let area = buf.area;
    let mut out = String::new();
    let _ = write!(
        out,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" font-family="Fira Code, Menlo, monospace" font-size="14"><title>{t}</title>"#,
        w = f64::from(area.width) * CELL_W,
        h = f64::from(area.height) * CELL_H,
        t = escape(title),
    );
    for y in area.top()..area.bottom() {
        let mut x = area.left();
        while x < area.right() {
            let cell = &buf[(x, y)];
            let (fg, bg, modifier) = (cell.fg, cell.bg, cell.modifier);
            let start = x;
            let mut text = String::new();
            while x < area.right() {
                let c = &buf[(x, y)];
                if c.fg != fg || c.bg != bg || c.modifier != modifier {
                    break;
                }
                text.push_str(c.symbol());
                x += 1;
            }
            let (mut fg_hex, mut bg_hex) = (hex(fg, "#e8e8e8"), hex(bg, "#1a1a1a"));
            if modifier.contains(Modifier::REVERSED) {
                std::mem::swap(&mut fg_hex, &mut bg_hex);
            }
            let px = f64::from(start) * CELL_W;
            let py = f64::from(y) * CELL_H;
            let cells = f64::from(x - start);
            let _ = write!(
                out,
                r#"<rect x="{px}" y="{py}" width="{rw}" height="{CELL_H}" fill="{bg_hex}"/>"#,
                rw = cells * CELL_W,
            );
            if !text.trim().is_empty() {
                let weight = if modifier.contains(Modifier::BOLD) {
                    "bold"
                } else {
                    "normal"
                };
                let style = if modifier.contains(Modifier::ITALIC) {
                    "italic"
                } else {
                    "normal"
                };
                let deco = if modifier.contains(Modifier::UNDERLINED) {
                    "underline"
                } else {
                    "none"
                };
                let _ = write!(
                    out,
                    r#"<text x="{px}" y="{ty}" fill="{fg_hex}" font-weight="{weight}" font-style="{style}" text-decoration="{deco}" xml:space="preserve" textLength="{tl}">{t}</text>"#,
                    ty = py + CELL_H * 0.75,
                    tl = cells * CELL_W,
                    t = escape(&text),
                );
            }
        }
    }
    out.push_str("</svg>\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn osc52_is_base64_with_bel_terminator() {
        assert_eq!(osc52("hi"), "\x1b]52;c;aGk=\x07");
    }
}
