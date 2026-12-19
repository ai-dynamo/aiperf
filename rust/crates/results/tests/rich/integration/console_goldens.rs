// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Byte-exact replay of the oracle console goldens
//! (schema `aiperf.console-golden/1`): every render of every scenario's
//! document must equal the captured rich==14.1.0 output.
//!
//! # Why one shared [`SgrCache`]
//!
//! The dumper renders a scenario's modes in a single Python process, and Rich
//! memoises each `Style`'s SGR parameter string in `Style._ansi` (see
//! [`aiperf_results::rich::console::SgrCache`]). The first mode rendered is `ansi`
//! (Standard), so a later `ansi_truecolor` render of the same style reuses the
//! Standard spelling. The one place this is observable is `dark_green` (rich's
//! 8-bit colour 22): Standard downgrades it to `42`, TrueColor emits
//! `48;5;22`. In the captured goldens the `ansi_truecolor` accuracy scenarios
//! therefore carry `42` on the `OVERALL` row's background where a from-scratch
//! TrueColor render emits `48;5;22`.
//!
//! Those goldens are correct oracle output, not stale fixtures, so they are
//! neither regenerated nor skipped. The test reproduces the dumper's process
//! order instead: one [`SgrCache`] is shared across every render of a scenario,
//! in file order, which is `ansi` before `ansi_truecolor`. That yields
//! byte-exact parity for the whole corpus without changing production
//! rendering — the memo is caller-owned and never global, so the native
//! renderer keeps emitting the correct TrueColor code where a real TrueColor
//! console is used.

use std::path::{Path, PathBuf};

use aiperf_core::fsio::test_util as fixture_archive;
use aiperf_results::rich::color::ColorSystem;
use aiperf_results::rich::console::{
    AnsiEncoder, ConsoleConfig, Encoder, MemoizedAnsiEncoder, PlainTextEncoder, SgrCache,
};
use aiperf_results::rich::document::{DocRenderable, DocStr, Document};
use serde::Deserialize;

/// The schema every file in `tests/golden/` must carry.
const GOLDEN_SCHEMA: &str = "aiperf.console-golden/1";

#[derive(Deserialize)]
struct Golden {
    scenario: String,
    document: Document,
    renders: Vec<Render>,
}

#[derive(Deserialize)]
struct Render {
    width: usize,
    mode: String,
    color_system: Option<String>,
    #[serde(default)]
    segments: Option<Vec<RenderSegment>>,
    output: String,
}

#[derive(Deserialize)]
struct RenderSegment {
    mode: String,
    width: usize,
    start: usize,
    stop: usize,
    color_system: Option<String>,
}

fn golden_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/rich/golden")
}

/// The console and encoder a golden mode stands for. The dumper renders a
/// scenario's modes in one Python process, so every ANSI encoder shares the
/// scenario's [`SgrCache`] (Rich's per-style `_ansi` memo).
fn mode_console<'a>(
    mode: &str,
    width: usize,
    color_system: Option<&str>,
    cache: &'a SgrCache,
) -> (ConsoleConfig, Box<dyn Encoder + 'a>) {
    let mut config = ConsoleConfig::new(width);
    let expected_system = match color_system {
        None => None,
        Some("standard") => Some(ColorSystem::Standard),
        Some("256") => Some(ColorSystem::EightBit),
        Some("truecolor") => Some(ColorSystem::TrueColor),
        Some(other) => panic!("unknown color system {other}"),
    };
    let encoder: Box<dyn Encoder + 'a> = match mode {
        "ansi" => {
            assert_eq!(
                expected_system,
                Some(ColorSystem::Standard),
                "ansi mode color system"
            );
            Box::new(MemoizedAnsiEncoder {
                cache,
                encoder: AnsiEncoder {
                    color_system: Some(ColorSystem::Standard),
                    no_color: false,
                    is_terminal: true,
                },
            })
        }
        "ansi_truecolor" => {
            assert_eq!(
                expected_system,
                Some(ColorSystem::TrueColor),
                "truecolor mode color system"
            );
            Box::new(MemoizedAnsiEncoder {
                cache,
                encoder: AnsiEncoder {
                    color_system: Some(ColorSystem::TrueColor),
                    no_color: false,
                    is_terminal: true,
                },
            })
        }
        // `record=True` + `export_text(styles=False)`.
        "plain" => Box::new(PlainTextEncoder),
        "nontty" => {
            config.is_terminal = false;
            assert_eq!(expected_system, None, "nontty mode color system");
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
    (config, encoder)
}

fn render(document: &Document, render: &Render, cache: &SgrCache) -> Result<String, String> {
    let parts: Vec<(String, usize, usize, usize, Option<String>)> = match &render.segments {
        Some(segments) => segments
            .iter()
            .map(|s| {
                (
                    s.mode.clone(),
                    s.width,
                    s.start,
                    s.stop,
                    s.color_system.clone(),
                )
            })
            .collect(),
        None => vec![(
            render.mode.clone(),
            render.width,
            0,
            document.prints.len(),
            render.color_system.clone(),
        )],
    };
    let mut out = String::new();
    for (mode, width, start, stop, color_system) in parts {
        let (config, encoder) = mode_console(&mode, width, color_system.as_deref(), cache);
        out.push_str(
            &document
                .render_with(config, encoder.as_ref(), start..stop)
                .map_err(|error| error.to_string())?,
        );
    }
    Ok(out)
}

/// Make escapes and whitespace visible.
fn visible(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            '\x1b' => "\\e".to_string(),
            '\n' => "\\n".to_string(),
            '\t' => "\\t".to_string(),
            c if c.is_control() => format!("\\u{{{:x}}}", c as u32),
            c => c.to_string(),
        })
        .collect()
}

/// A readable first-difference report.
fn first_difference(expected: &str, actual: &str) -> String {
    let index = expected
        .char_indices()
        .zip(actual.chars())
        .find(|((_, e), a)| e != a)
        .map(|((i, _), _)| i)
        .unwrap_or_else(|| expected.len().min(actual.len()));
    let line_no = expected[..index].matches('\n').count() + 1;
    let line_start = expected[..index].rfind('\n').map_or(0, |i| i + 1);
    let expected_line = expected[line_start..].split('\n').next().unwrap_or("");
    let actual_start = actual
        .char_indices()
        .map(|(i, _)| i)
        .find(|i| *i >= line_start)
        .unwrap_or(actual.len());
    let actual_line = actual[actual_start..].split('\n').next().unwrap_or("");
    format!(
        "first difference at byte {index} (line {line_no}); expected {} bytes, got {}\n  expected: {}\n  actual:   {}",
        expected.len(),
        actual.len(),
        visible(expected_line),
        visible(actual_line),
    )
}

/// Every golden file in `tests/golden/`, plain or zstd-compressed.
fn golden_paths() -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(golden_dir())
        .expect("golden directory")
        .map(|entry| entry.expect("golden directory entry").path())
        // A golden large enough to compress is stored as `<name>.json.zst`.
        // Matching the `.json` extension alone would silently drop it from
        // this sweep and quietly lose its coverage, so both members count.
        .filter(|path| {
            path.extension().is_some_and(|ext| ext == "json")
                || path.to_string_lossy().ends_with(".json.zst")
        })
        .collect();
    paths.sort();
    paths
}

#[test]
fn console_goldens_are_byte_exact() {
    let paths = golden_paths();
    let mut passed = 0usize;
    let mut failures: Vec<String> = Vec::new();
    let mut scenarios = 0usize;
    let mut renders = 0usize;
    for path in &paths {
        let raw = fixture_archive::decode_str(&std::fs::read(path).expect("read golden"));
        let value: serde_json::Value = serde_json::from_str(&raw).expect("golden json");
        // Every file in the directory is a console golden. Assert the schema
        // rather than skipping a mismatch: a silently skipped file is lost
        // coverage reported as green.
        assert_eq!(
            value.get("schema").and_then(|s| s.as_str()),
            Some(GOLDEN_SCHEMA),
            "{}: unexpected golden schema",
            path.display()
        );
        let golden: Golden = serde_json::from_value(value)
            .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        scenarios += 1;
        // One memo per scenario, matching the dumper's single Python process.
        let cache = SgrCache::new();
        for entry in &golden.renders {
            renders += 1;
            let label = format!(
                "{} mode={} width={}",
                golden.scenario, entry.mode, entry.width
            );
            match render(&golden.document, entry, &cache) {
                Ok(actual) if actual == entry.output => passed += 1,
                Ok(actual) => failures.push(format!(
                    "{label}: {}",
                    first_difference(&entry.output, &actual)
                )),
                Err(error) => failures.push(format!("{label}: render error: {error}")),
            }
        }
    }
    eprintln!(
        "console goldens: {scenarios} scenarios, {renders} renders, {passed} passed, {} failed",
        failures.len()
    );
    // Non-vacuity: the corpus is 34 scenarios and 414 renders at the time of
    // writing. These floors catch an empty or badly truncated sweep (a wrong
    // directory, a broken filter) and leave room for goldens to be added or
    // removed deliberately. They are aggregate guards, not a per-file
    // inventory: losing every compressed fixture still leaves 31 scenarios /
    // 378 renders and would pass. Per-entry enumeration errors are propagated
    // above rather than dropped, so a partial loss surfaces as a failure
    // instead of a smaller green count.
    assert!(
        scenarios >= 30,
        "only {scenarios} console golden scenarios found in {}",
        golden_dir().display()
    );
    assert!(
        renders >= 300,
        "only {renders} console golden renders found"
    );
    assert_eq!(
        passed + failures.len(),
        renders,
        "every render must be accounted for"
    );
    assert!(
        failures.is_empty(),
        "{} golden renders differ:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn metric_header_controls_are_escaped_in_exported_plain_text() {
    let path = golden_dir().join("metrics_completions_non_streaming.json");
    let raw = fixture_archive::decode_str(&std::fs::read(path).expect("read metric golden"));
    let mut golden: Golden = serde_json::from_str(&raw).expect("metric golden json");
    let header = golden
        .document
        .prints
        .iter_mut()
        .flat_map(|print| print.objects.iter_mut())
        .find_map(|object| match object {
            DocRenderable::Table(table) => {
                table.columns.first_mut().map(|column| &mut column.header)
            }
            _ => None,
        })
        .expect("metric table header");
    *header = DocRenderable::Str(DocStr {
        markup: "Latency\x07\x08\x0b\x0c\rA\x1b[2J\u{202e}\u{2028}".to_owned(),
    });
    let plain = Render {
        width: 120,
        mode: "plain".to_owned(),
        color_system: None,
        segments: None,
        output: String::new(),
    };

    let exported = render(&golden.document, &plain, &SgrCache::new()).expect("plain export");
    // The complete Document-to-export path retains Rich's preprocessing deletion
    // of BEL, backspace, vertical tab, form feed and carriage return. ESC and RLO
    // survive preprocessing and must become visible escapes; no raw U+2028 may
    // reach the artifact.
    assert!(
        exported.contains("LatencyA\\u{1b}[2J\\u{202e}"),
        "exported body: {exported:?}"
    );
    for stripped_escape in ["\\u{7}", "\\u{8}", "\\u{b}", "\\u{c}", "\\u{d}"] {
        assert!(
            !exported.contains(stripped_escape),
            "preprocessing deletion was misrepresented as an escape: {exported:?}"
        );
    }
    assert!(!exported.contains('\x1b'), "raw ESC reached the artifact");
    assert!(
        !exported.contains('\u{202e}'),
        "raw RLO reached the artifact"
    );
    assert!(
        !exported.contains('\u{2028}'),
        "raw line separator reached the artifact"
    );
}
