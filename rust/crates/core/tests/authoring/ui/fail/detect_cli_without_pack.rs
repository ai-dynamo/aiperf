// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `detect` auto policy on a non-authored-wrap owner's CLI surface
//! generates no token mapping, so a `pack` (or `construct`) must own the
//! `auto` token mapping by hand; declaring neither must fail closed.

use aiperf_core::canonical_options;

canonical_options! {
    owner = benchmark;

    #[option(
        cli(
            long = "tokenizer",
            help = "Tokenizer to use for token counting",
        ),
        absence = default(default_tokenizer),
        validate = accept_any_authored_value,
        auto = detect("tokenizer_name"),
        samples(
            cli_valid = ["hf-internal-testing/llama-tokenizer"],
            cli_invalid = [],
        ),
    )]
    tokenizer: String;
}

fn main() {}
