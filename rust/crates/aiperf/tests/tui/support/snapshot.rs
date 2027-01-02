// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared reviewed-native snapshot harness for the blessed page snapshots.
//! Every cell's styles and all non-trailing-whitespace glyphs are compared;
//! trailing row whitespace is canonicalized.
//!
//! `AIPERF_TUI_BLESS=1` rewrites snapshots; `AIPERF_TUI_SVG_DIR=<dir>` also
//! writes each frame as an SVG for visual review.

use std::fmt::Write as _;
use std::path::PathBuf;

use aiperf::tui::shell::Shell;
use aiperf::tui::terminal::export::svg;
use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::Color;

const TITLE: &str = "NVIDIA AIPerf";

fn encode_color(color: Color) -> String {
    match color {
        Color::Rgb(r, g, b) => format!("{r:02x}{g:02x}{b:02x}"),
        Color::Reset => "-".to_owned(),
        other => format!("{other:?}"),
    }
}

/// Text rows, then style runs per row: `x+len fg/bg/modifiers`.
pub fn encode(buf: &Buffer) -> String {
    let area = buf.area;
    let mut out = String::new();
    for y in 0..area.height {
        let line: String = (0..area.width).map(|x| buf[(x, y)].symbol()).collect();
        let _ = writeln!(out, "|{}|", line.trim_end());
    }
    out.push_str("--- styles ---\n");
    for y in 0..area.height {
        let mut runs: Vec<(u16, u16, String)> = Vec::new();
        for x in 0..area.width {
            let cell = &buf[(x, y)];
            let style = format!(
                "{}/{}/{:?}",
                encode_color(cell.fg),
                encode_color(cell.bg),
                cell.modifier
            );
            match runs.last_mut() {
                Some((_, len, last)) if *last == style => *len += 1,
                _ => runs.push((x, 1, style)),
            }
        }
        let row: Vec<String> = runs
            .iter()
            .map(|(x, len, style)| format!("{x}+{len} {style}"))
            .collect();
        let _ = writeln!(out, "{y}: {}", row.join(" | "));
    }
    out
}

/// Render `shell` at `size` and compare (or bless) `tests/<dir>/<name>.txt`.
pub fn check(dir: &str, name: &str, shell: &mut Shell, size: (u16, u16), mono: f64) {
    let area = Rect::new(0, 0, size.0, size.1);
    let mut buf = Buffer::empty(area);
    shell.render(area, &mut buf, 0, mono);
    let actual = encode(&buf);
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/tui")
        .join(dir);
    let path = dir.join(format!("{name}.txt"));
    if let Ok(svg_dir) = std::env::var("AIPERF_TUI_SVG_DIR") {
        let svg_path = PathBuf::from(svg_dir).join(format!("{name}.svg"));
        std::fs::write(svg_path, svg(&buf, TITLE)).expect("write svg");
    }
    if std::env::var_os("AIPERF_TUI_BLESS").is_some() {
        std::fs::create_dir_all(&dir).expect("create snapshot dir");
        std::fs::write(&path, &actual).expect("bless snapshot");
        return;
    }
    let expected = std::fs::read_to_string(&path)
        .unwrap_or_else(|_| panic!("missing {}; run with AIPERF_TUI_BLESS=1", path.display()));
    if expected != actual {
        let first = expected
            .lines()
            .zip(actual.lines())
            .position(|(e, a)| e != a)
            .unwrap_or(0);
        panic!(
            "{name} differs at line {first}:\n  expected: {}\n  actual:   {}",
            expected.lines().nth(first).unwrap_or(""),
            actual.lines().nth(first).unwrap_or("")
        );
    }
}
