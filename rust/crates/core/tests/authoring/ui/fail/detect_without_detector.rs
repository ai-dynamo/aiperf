// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An `Auto` detection policy without a detector identity must fail to
//! compile.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    #[option(
        absence = required,
        validate = validate_url,
        auto = detect(),
    )]
    url: String;
}

fn main() {}
