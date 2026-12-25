// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Prints `docs/rust/cli-options.md` on stdout, rendered from the live command
//! surface, or with `config-v2` the `docs/rust/config-v2-options.md` key
//! reference. `make -C rust generate-cli-docs` writes and
//! `make -C rust check-cli-docs` checks both tracked files.

fn main() {
    if std::env::args().nth(1).as_deref() == Some("config-v2") {
        print!("{}", aiperf::cli_docs::render_config_v2_options_markdown());
        return;
    }
    match aiperf::cli_docs::render_cli_options_markdown() {
        Ok(document) => print!("{document}"),
        Err(error) => {
            eprintln!("generate_cli_docs: {error:#}");
            std::process::exit(1);
        }
    }
}
