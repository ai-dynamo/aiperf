// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Oracle console golden loading, rendering, and comparison.
//!
//! The goldens (`rich/golden/*.json` under the `aiperf-results` test tree, schema
//! `aiperf.console-golden/1`) are written from the pinned oracle's
//! real console exporters. Each carries the captured print document and its
//! rendered bytes per (mode, width).

use std::path::{Path, PathBuf};

use aiperf_results::rich::color::ColorSystem;
use aiperf_results::rich::console::{
    AnsiEncoder, ConsoleConfig, Encoder, MemoizedAnsiEncoder, PlainTextEncoder, SgrCache,
};
use aiperf_results::rich::document::{DocRenderable, Document, PrintCall};
use serde::Deserialize;

/// One golden scenario.
#[derive(Deserialize)]
pub struct Golden {
    pub scenario: String,
    pub document: Document,
    pub renders: Vec<Render>,
    /// e2e only: `document.prints[..exporter_prints]` are the exporter prints.
    #[serde(default)]
    pub exporter_prints: Option<usize>,
    /// e2e only: the recording console width of the txt artifact.
    #[serde(default)]
    pub console_export_width: Option<usize>,
}

/// One captured render.
#[derive(Deserialize)]
pub struct Render {
    pub width: usize,
    pub mode: String,
    #[serde(default)]
    pub segments: Option<Vec<serde_json::Value>>,
    pub output: String,
}

fn golden_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/rich/golden")
}

/// Load `<scenario>.json`, or its zstd-compressed `<scenario>.json.zst` member.
///
/// A golden large enough to dominate a checkout is stored compressed; both
/// members decode to the same document.
pub fn load(scenario: &str) -> Golden {
    let path = golden_dir().join(format!("{scenario}.json"));
    let raw = aiperf_core::fsio::test_util::read_fixture(&path)
        .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    let golden: Golden =
        serde_json::from_str(&raw).unwrap_or_else(|error| panic!("parse {scenario}: {error}"));
    assert_eq!(golden.scenario, scenario);
    golden
}

/// Render `prints` the way a golden mode's console would. Every ANSI mode of
/// one scenario shares `cache`, as the dumper's single Python process shares
/// Rich's per-style SGR memo.
pub fn render(prints: &[PrintCall], mode: &str, width: usize, cache: &SgrCache) -> String {
    let mut config = ConsoleConfig::new(width);
    let ansi = |color_system| -> Box<dyn Encoder + '_> {
        Box::new(MemoizedAnsiEncoder {
            cache,
            encoder: AnsiEncoder {
                color_system: Some(color_system),
                no_color: false,
                is_terminal: true,
            },
        })
    };
    let encoder: Box<dyn Encoder + '_> = match mode {
        "ansi" => ansi(ColorSystem::Standard),
        "ansi_truecolor" => ansi(ColorSystem::TrueColor),
        "plain" => Box::new(PlainTextEncoder),
        "nontty" => {
            config.is_terminal = false;
            Box::new(MemoizedAnsiEncoder {
                cache,
                encoder: AnsiEncoder {
                    color_system: None,
                    no_color: false,
                    is_terminal: false,
                },
            })
        }
        other => panic!("unknown golden mode {other}"),
    };
    let mut document = Document::new();
    document.prints = prints.to_vec();
    document
        .render_with(config, encoder.as_ref(), 0..prints.len())
        .unwrap_or_else(|error| panic!("render {mode}@{width}: {error}"))
}

/// Pretty JSON of one print, for diffs.
fn json(print: &PrintCall) -> String {
    serde_json::to_string_pretty(print).unwrap_or_else(|error| error.to_string())
}

/// Assert `expected` occurs as a contiguous run of `actual` and return its
/// start index. The scenario drove one oracle exporter while the native
/// projection runs every exporter, so the golden prints must appear verbatim
/// inside the full document.
pub fn find_window(label: &str, expected: &[PrintCall], actual: &[PrintCall]) -> usize {
    assert!(!expected.is_empty(), "{label}: empty golden document");
    if expected.len() <= actual.len() {
        for start in 0..=actual.len() - expected.len() {
            if actual[start..start + expected.len()] == *expected {
                return start;
            }
        }
    }
    // Best partial alignment for a useful diff.
    let mut best = (0usize, 0usize);
    for start in 0..actual.len() {
        let matched = expected
            .iter()
            .zip(&actual[start..])
            .take_while(|(e, a)| e == a)
            .count();
        if matched > best.1 {
            best = (start, matched);
        }
    }
    let (start, matched) = best;
    let expected_print = &expected[matched.min(expected.len() - 1)];
    let actual_print = actual.get(start + matched);
    panic!(
        "{label}: golden prints not found in the native document ({} golden, {} native prints; \
         best alignment at native {start} matched {matched}).\n--- expected print {matched}:\n{}\n\
         --- native print {}:\n{}",
        expected.len(),
        actual.len(),
        json(expected_print),
        start + matched,
        actual_print.map_or_else(|| "<none>".to_string(), json),
    );
}

/// Assert the golden prints appear in `document` and that the native window
/// renders to the golden's exact bytes in every captured (mode, width).
pub fn assert_byte_exact(golden: &Golden, document: &Document) {
    let expected = &golden.document.prints;
    let start = find_window(&golden.scenario, expected, &document.prints);
    let window = &document.prints[start..start + expected.len()];
    let cache = aiperf_results::rich::console::SgrCache::new();
    let mut checked = 0;
    for entry in golden.renders.iter().filter(|r| r.segments.is_none()) {
        let actual = render(window, &entry.mode, entry.width, &cache);
        assert!(
            actual == entry.output,
            "{} mode={} width={}: rendered bytes differ\n--- expected:\n{}\n--- actual:\n{}",
            golden.scenario,
            entry.mode,
            entry.width,
            entry.output,
            actual
        );
        checked += 1;
    }
    assert!(checked > 0, "{}: no renders checked", golden.scenario);
}

/// Assert the golden prints, after `patches` substitute the deliberate
/// native differences, appear in `document`; then assert every captured
/// render of the patched golden equals the native window's render.
pub fn assert_patched(golden: &Golden, document: &Document, patches: &[(&str, &str)]) {
    let expected = patch_prints(&golden.document.prints, patches);
    let start = find_window(&golden.scenario, &expected, &document.prints);
    let window = &document.prints[start..start + expected.len()];
    let native_cache = SgrCache::new();
    let golden_cache = SgrCache::new();
    for entry in golden.renders.iter().filter(|r| r.segments.is_none()) {
        assert_eq!(
            render(window, &entry.mode, entry.width, &native_cache),
            render(&expected, &entry.mode, entry.width, &golden_cache),
            "{} mode={} width={}",
            golden.scenario,
            entry.mode,
            entry.width
        );
    }
}

/// Apply `(from, to)` substitutions to every markup string, text, and title
/// in `prints`, asserting each patch applied at least once.
pub fn patch_prints(prints: &[PrintCall], patches: &[(&str, &str)]) -> Vec<PrintCall> {
    let mut patched = prints.to_vec();
    for (from, to) in patches {
        let mut hits = 0usize;
        for print in &mut patched {
            for object in &mut print.objects {
                patch(object, from, to, &mut hits);
            }
        }
        assert!(hits > 0, "patch {from:?} matched nothing");
    }
    patched
}

fn replace(text: &mut String, from: &str, to: &str, hits: &mut usize) {
    let count = text.matches(from).count();
    if count > 0 {
        *hits += count;
        *text = text.replace(from, to);
    }
}

fn patch(object: &mut DocRenderable, from: &str, to: &str, hits: &mut usize) {
    match object {
        DocRenderable::Str(value) => replace(&mut value.markup, from, to, hits),
        DocRenderable::Text(text) => replace(&mut text.plain, from, to, hits),
        DocRenderable::Table(table) => {
            for title in [&mut table.title, &mut table.caption].into_iter().flatten() {
                patch(title, from, to, hits);
            }
            for column in &mut table.columns {
                patch(&mut column.header, from, to, hits);
            }
            for row in &mut table.rows {
                for cell in &mut row.cells {
                    patch(cell, from, to, hits);
                }
            }
        }
        DocRenderable::Panel(panel) => {
            if let Some(title) = panel.title.as_mut() {
                patch(title, from, to, hits);
            }
            patch(&mut panel.renderable, from, to, hits);
        }
        DocRenderable::Group(group) => {
            for child in &mut group.renderables {
                patch(child, from, to, hits);
            }
        }
        DocRenderable::Padding(padding) => patch(&mut padding.renderable, from, to, hits),
        DocRenderable::Rule(rule) => {
            if let Some(title) = rule.title.as_mut() {
                patch(title, from, to, hits);
            }
        }
    }
}
