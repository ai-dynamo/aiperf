// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The canonical option owners for the commands this crate hosts (`synthesize`
//! and `validate`). They live here rather than in the command host because a
//! command's declared surface belongs beside the parser that reads it. The
//! blocks do not opt into `decode_surface`, so the macro expands to frontend
//! surfaces only (clap arguments and config descriptors) and registers nothing
//! in `aiperf_workloads::resolve::options`.

use std::path::PathBuf;

use aiperf_core::canonical_options;

canonical_options! {
    owner = synthesize;
    about = "Synthesize an agentic session dataset";
    after_help = "Datasets:\n  agentic-code  Multi-session agentic coding workload";

    /// `--dataset`: Dataset to synthesize (agentic-code).
    #[option(
        cli(
            long = "dataset",
            order = 1,
            positional = true,
            value_name = "DATASET",
            help = "Dataset to synthesize (agentic-code)",
        ),
    )]
    dataset: String;

    /// `--num-sessions`: Number of sessions to synthesize [default: 1000].
    #[option(
        cli(
            long = "num-sessions",
            order = 2,
            value_name = "N",
            value_parser = crate::tools::synthesize::parse_num_sessions,
            help = "Number of sessions to synthesize [default: 1000]",
        ),
    )]
    num_sessions: usize;

    /// `--output`: Output directory [default: .].
    #[option(
        cli(
            long = "output",
            order = 3,
            value_name = "PATH",
            help = "Output directory [default: .]",
        ),
    )]
    output: PathBuf;

    /// `--config`: Session distribution config or manifest JSON file (default: built-in).
    #[option(
        cli(
            long = "config",
            order = 4,
            value_name = "PATH",
            help = "Session distribution config or manifest JSON file (default: built-in)",
        ),
    )]
    config: String;

    /// `--seed`: Random seed [default: 42].
    #[option(
        cli(
            long = "seed",
            order = 5,
            help = "Random seed [default: 42]",
        ),
    )]
    seed: u64;

    /// `--max-isl`: Maximum input sequence length.
    #[option(
        cli(
            long = "max-isl",
            order = 6,
            value_name = "N",
            help = "Maximum input sequence length",
        ),
    )]
    max_isl: i64;

    /// `--max-osl`: Maximum output sequence length.
    #[option(
        cli(
            long = "max-osl",
            order = 7,
            value_name = "N",
            help = "Maximum output sequence length",
        ),
    )]
    max_osl: i64;

    /// `--no-report`: Skip the quality, cache-structure, and comparison report files.
    #[option(
        cli(
            long = "no-report",
            order = 8,
            shape = switch,
            help = "Skip the quality, cache-structure, and comparison report files",
        ),
    )]
    no_report: bool;

    /// `--no-render-html`: Skip the HTML renderings (report.html, cache_explorer.html, simulation.html).
    #[option(
        cli(
            long = "no-render-html",
            order = 9,
            shape = switch,
            help = "Skip the HTML renderings (report.html, cache_explorer.html, simulation.html)",
        ),
    )]
    no_render_html: bool;
}

canonical_options! {
    owner = validate;
    about = "Validate a trace input file";
    after_help = "Targets:\n  mooncake-trace  Check that a JSONL trace is Mooncake-compatible";

    /// `--target`: Validation target (mooncake-trace).
    #[option(
        cli(
            long = "target",
            order = 1,
            positional = true,
            value_name = "TARGET",
            help = "Validation target (mooncake-trace)",
        ),
    )]
    target: String;

    /// `--path`: Trace file to validate (same as --input).
    #[option(
        cli(
            long = "path",
            order = 2,
            positional = true,
            value_name = "PATH",
            help = "Trace file to validate (same as --input)",
        ),
    )]
    path: PathBuf;

    /// `--input`: Trace file to validate.
    #[option(
        cli(
            long = "input",
            order = 3,
            value_name = "PATH",
            help = "Trace file to validate",
        ),
    )]
    input: PathBuf;
}
