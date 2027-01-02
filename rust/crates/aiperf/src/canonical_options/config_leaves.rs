// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf config` leaf canonical option declarations.
//!
//! Each `config_<leaf>` block declares one subcommand's arguments; the
//! generated `CanonicalConfig<Leaf>Args` fragment is what `crate::config`
//! parses.

use std::path::PathBuf;

use aiperf_core::canonical_options;

canonical_options! {
    owner = config_validate;
    about = "Validate a Config-v2 file";

    /// `--config-file`: Config-v2 YAML or JSON file.
    #[option(
        cli(
            long = "config-file",
            order = 1,
            positional = true,
            value_name = "CONFIG_FILE",
            help = "Config-v2 YAML or JSON file",
        ),
    )]
    config_file: PathBuf;

    /// `--show-env`: Print the resolved value and precedence source of every environment overlay field.
    #[option(
        cli(
            long = "show-env",
            order = 2,
            shape = switch,
            help = "Print the resolved value and precedence source of every environment overlay field",
        ),
    )]
    show_env: bool;
}

canonical_options! {
    owner = config_expand;
    about = "Expand a Config-v2 sweep into per-variation run previews";

    /// `--config-file`: Config-v2 YAML or JSON file.
    #[option(
        cli(
            long = "config-file",
            order = 1,
            positional = true,
            value_name = "CONFIG_FILE",
            help = "Config-v2 YAML or JSON file",
        ),
    )]
    config_file: PathBuf;

    /// `--full`: Include each variation's full resolved benchmark config.
    #[option(
        cli(
            long = "full",
            order = 2,
            shape = switch,
            short = 'F',
            help = "Include each variation's full resolved benchmark config",
        ),
    )]
    full: bool;

    /// `--index`: Preview only variation N (implies --full).
    #[option(
        cli(
            long = "index",
            order = 3,
            short = 'i',
            value_name = "N",
            allow_hyphen_values = true,
            help = "Preview only variation N (implies --full)",
        ),
    )]
    index: i64;

    /// `--format`: Output format: text, yaml, or json [default: text].
    #[option(
        cli(
            long = "format",
            order = 4,
            short = 'f',
            value_name = "FORMAT",
            value_parser = crate::config::parse_expand_format,
            help = "Output format: text, yaml, or json [default: text]",
        ),
    )]
    format: crate::config::ExpandFormat;

    /// `--show-env`: Print the resolved environment overlay values first.
    #[option(
        cli(
            long = "show-env",
            order = 5,
            shape = switch,
            help = "Print the resolved environment overlay values first",
        ),
    )]
    show_env: bool;
}

canonical_options! {
    owner = config_init;
    about = "Generate a Config-v2 file from a template";

    /// `--template`: Template to instantiate.
    #[option(
        cli(
            long = "template",
            order = 1,
            short = 't',
            value_name = "NAME",
            help = "Template to instantiate",
        ),
    )]
    template: String;

    /// `--list`: List available templates.
    #[option(
        cli(
            long = "list",
            order = 2,
            shape = switch,
            short = 'l',
            help = "List available templates",
        ),
    )]
    list: bool;

    /// `--search`: Search templates by text.
    #[option(
        cli(
            long = "search",
            order = 3,
            short = 's',
            value_name = "QUERY",
            help = "Search templates by text",
        ),
    )]
    search: String;

    /// `--category`: Restrict --list to one category.
    #[option(
        cli(
            long = "category",
            order = 4,
            short = 'c',
            value_name = "NAME",
            help = "Restrict --list to one category",
        ),
    )]
    category: String;

    /// `--verbose`: Show template metadata when listing.
    #[option(
        cli(
            long = "verbose",
            order = 5,
            shape = switch,
            short = 'v',
            help = "Show template metadata when listing",
        ),
    )]
    verbose: bool;

    /// `--model`: Model name substituted into the generated file.
    #[option(
        cli(
            long = "model",
            order = 6,
            short = 'm',
            help = "Model name substituted into the generated file",
        ),
    )]
    model: String;

    /// `--url`: Endpoint URL substituted into the generated file.
    #[option(
        cli(
            long = "url",
            order = 7,
            short = 'u',
            help = "Endpoint URL substituted into the generated file",
        ),
    )]
    url: String;

    /// `--output`: Write the generated file here (default: stdout).
    #[option(
        cli(
            long = "output",
            order = 8,
            short = 'o',
            value_name = "PATH",
            help = "Write the generated file here (default: stdout)",
        ),
    )]
    output: PathBuf;
}
