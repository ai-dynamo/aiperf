// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! The trailer the oracle's controller prints after the console exporters
//! (`_print_post_benchmark_info_and_metrics`):
//! a blank line, `CLI Command`, `Benchmark Duration`, one line per exported
//! file, `Log File`, the cancellation notice, and a closing blank line.
//!
//! The markup is the oracle's, verbatim. Run-derived text (the command,
//! paths) is escaped: the oracle interpolates it raw, so a `[tag]` inside an
//! argument or path is silently consumed or restyles the rest of the line;
//! escaped, it prints literally and is otherwise byte-identical.

use std::path::PathBuf;

use aiperf_results::rich::document::{DocRenderable, Document, PrintCall};
use aiperf_results::rich::markup::escape;

/// `BenchmarkDurationMetric.header`.
const DURATION_HEADER: &str = "Benchmark Duration";

/// The run's `benchmark_duration` average in its display unit.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct BenchmarkDuration {
    pub value: f64,
    pub unit: String,
}

/// Parent-owned facts the trailer prints.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PostInfo {
    /// The redacted `aiperf ...` command (`BenchmarkRun.cli_command`).
    pub cli_command: String,
    pub duration: Option<BenchmarkDuration>,
    pub cancelled: bool,
    /// `(export_type, resolved path)` in oracle display order.
    pub exports: Vec<(String, PathBuf)>,
    /// Resolved `<artifact_dir>/logs/aiperf.log`.
    pub log_file: PathBuf,
}

impl PostInfo {
    /// The trailer as console print calls.
    pub(crate) fn document(&self) -> Document {
        let mut document = Document::new();
        let blank = PrintCall::new(Vec::new());

        let mut lines = vec![format!(
            "[bold green]CLI Command:[/bold green] [italic]{}[/italic]",
            escape(&self.cli_command)
        )];
        if let Some(duration) = &self.duration {
            let mut line = format!(
                "[bold green]{DURATION_HEADER}[/bold green]: {:.2} {}",
                duration.value,
                escape(&duration.unit)
            );
            if self.cancelled {
                line.push_str(" [italic yellow](cancelled early)[/italic yellow]");
            }
            lines.push(line);
        }
        for (label, path) in &self.exports {
            lines.push(format!(
                "[bold green]{}[/bold green]: [cyan]{}[/cyan]",
                escape(label),
                escape(&path.display().to_string())
            ));
        }
        lines.push(format!(
            "[bold green]Log File:[/bold green] [cyan]{}[/cyan]",
            escape(&self.log_file.display().to_string())
        ));
        if self.cancelled {
            lines.push(
                "[italic yellow]The profile run was cancelled early. Results shown may be incomplete or inaccurate.[/italic yellow]"
                    .to_owned(),
            );
        }

        document.push(blank.clone());
        for line in lines {
            document.push(PrintCall::new(vec![DocRenderable::markup(line)]));
        }
        document.push(blank);
        document
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_results::rich::color::ColorSystem;
    use aiperf_results::rich::document::RenderTarget;

    const ARTIFACTS: &str =
        "/workspace/artifacts/meta-llama_Llama-3.1-8B-Instruct-openai-chat-concurrency8";
    const CLI: &str = "aiperf profile --model 'meta-llama/Llama-3.1-8B-Instruct' --url 'http://localhost:8000' --endpoint-type 'chat' --streaming --concurrency 8 --request-count 1000 --synthetic-input-tokens-mean 550 --output-tokens-mean 256 --extra-inputs 'ignore_eos:true' --extra-inputs 'min_tokens:b:256' --header 'X-Request-Source:aiperf bench' --tokenizer '/models/llama 3.1/tokenizer.json' --artifact-dir '/workspace/artifacts/meta-llama_Llama-3.1-8B-Instruct-openai-chat-concurrency8' --goodput 'time_to_first_token:250 inter_token_latency:10' --extra-inputs '{\"stop\": [\"</s>\", \"it's done\"]}' --random-seed 42 --warmup-request-count 0.5 --server-metrics 'http://localhost:8000/metrics' --api-key '<redacted>'";

    /// The committed rich golden directory, owned by `aiperf-results`.
    const GOLDEN_ROOT: &str = "crates/results/tests/rich/golden";

    fn golden_path(name: &str) -> std::path::PathBuf {
        // `CARGO_MANIFEST_DIR` is the `aiperf` package directory; `GOLDEN_ROOT` is
        // repository-relative, so climb two levels to the repository root
        // and descend into the results owner that holds the moved rich tree.
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(GOLDEN_ROOT)
            .join(format!("{name}.json"))
    }

    fn golden(name: &str) -> serde_json::Value {
        let path = golden_path(name);
        // Assert the resolve here: `read_fixture` only fails if the path is
        // used, and a wrong resolve should fail at the point it is computed
        // rather than downstream. The golden may be stored plain or
        // zstd-compressed (the golden dumper compresses any golden over its
        // threshold and drops the plain copy), so accept either member — but
        // still fail loudly when neither exists.
        let compressed = std::path::PathBuf::from(format!("{}.zst", path.display()));
        assert!(
            path.is_file() || compressed.is_file(),
            "golden not found: {} (nor {})",
            path.display(),
            compressed.display()
        );
        let raw = crate::fixture_archive::read_fixture(&path).expect("read golden");
        serde_json::from_str(&raw).expect("golden json")
    }

    #[test]
    fn golden_root_is_the_results_rich_fixture_directory() {
        // Resolve the rich test fixture directory itself and decode one
        // fixture, so a stale root fails here by name instead of deep in a
        // trailer comparison. Expected bytes are never rewritten.
        let fixture = golden_path("post_info_default");
        let root = fixture.parent().expect("golden root");
        assert!(
            root.is_dir(),
            "golden root is not a directory: {}",
            root.display()
        );
        assert!(
            root.ends_with(GOLDEN_ROOT),
            "golden root must resolve under {GOLDEN_ROOT}: {}",
            root.display()
        );
        assert!(golden("post_info_default")["document"].is_object());
    }

    fn post_info(files: &[(&str, &str)], cancelled: bool) -> PostInfo {
        PostInfo {
            cli_command: CLI.to_owned(),
            duration: Some(BenchmarkDuration {
                value: 293.0912,
                unit: "sec".to_owned(),
            }),
            cancelled,
            exports: files
                .iter()
                .map(|(label, file)| {
                    (
                        (*label).to_owned(),
                        PathBuf::from(format!("{ARTIFACTS}/{file}")),
                    )
                })
                .collect(),
            log_file: PathBuf::from(format!("{ARTIFACTS}/logs/aiperf.log")),
        }
    }

    /// The golden's mode as a render target.
    fn target(render: &serde_json::Value) -> Option<RenderTarget> {
        let width = render["width"].as_u64().expect("width") as usize;
        Some(match render["mode"].as_str().expect("mode") {
            "ansi" => RenderTarget {
                width,
                color_system: Some(ColorSystem::Standard),
                no_color: false,
                is_terminal: true,
            },
            "ansi_truecolor" => RenderTarget {
                width,
                color_system: Some(ColorSystem::TrueColor),
                no_color: false,
                is_terminal: true,
            },
            "nontty" => RenderTarget {
                width,
                color_system: None,
                no_color: false,
                is_terminal: false,
            },
            // `plain` is the recording export; the trailer never takes it.
            _ => return None,
        })
    }

    fn assert_matches_golden(info: &PostInfo, name: &str) {
        let golden = golden(name);
        let document = info.document();
        assert_eq!(
            serde_json::to_value(&document).expect("encode"),
            golden["document"],
            "{name}: document"
        );
        let mut checked = 0;
        for render in golden["renders"].as_array().expect("renders") {
            let Some(target) = target(render) else {
                continue;
            };
            let output = document.render(&target).expect("render");
            assert_eq!(
                output,
                render["output"].as_str().expect("output"),
                "{name}: {} at {}",
                render["mode"],
                render["width"]
            );
            checked += 1;
        }
        assert!(checked >= 10, "{name}: only {checked} renders checked");
    }

    #[test]
    fn default_trailer_is_oracle_exact() {
        assert_matches_golden(
            &post_info(
                &[
                    ("CSV Export", "profile_export_aiperf.csv"),
                    ("JSON Export", "profile_export_aiperf.json"),
                ],
                false,
            ),
            "post_info_default",
        );
    }

    #[test]
    fn cancelled_trailer_marks_duration_and_appends_notice() {
        let document = post_info(&[], true).document();
        let markups: Vec<_> = document
            .prints
            .iter()
            .flat_map(|print| print.objects.iter())
            .map(|object| serde_json::to_value(object).expect("encode")["markup"].clone())
            .collect();
        assert_eq!(
            markups[1],
            "[bold green]Benchmark Duration[/bold green]: 293.09 sec [italic yellow](cancelled early)[/italic yellow]"
        );
        assert_eq!(
            markups.last().expect("notice"),
            "[italic yellow]The profile run was cancelled early. Results shown may be incomplete or inaccurate.[/italic yellow]"
        );
    }

    #[test]
    fn run_derived_markup_is_escaped() {
        let mut info = post_info(&[], false);
        info.cli_command = "aiperf profile --model '[red]x'".to_owned();
        info.log_file = PathBuf::from("/tmp/[bold]/logs/aiperf.log");
        let rendered = info
            .document()
            .render(&RenderTarget {
                width: 120,
                color_system: None,
                no_color: false,
                is_terminal: false,
            })
            .expect("render");
        assert!(rendered.contains("--model '[red]x'"), "{rendered}");
        assert!(
            rendered.contains("/tmp/[bold]/logs/aiperf.log"),
            "{rendered}"
        );
    }
}
