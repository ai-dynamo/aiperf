// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `transform` hook shapes one scalar authored value. A vector
//! declaration's per-entry shaping is a different (undesigned) hook, so
//! declaring `transform` on a vector must fail at declaration time.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    #[option(
        yaml(canonical = "artifact_globs"),
        absence = default(default_artifact_globs),
        validate = accept_any_authored_value,
        transform = transform_trim_entries,
        auto = forbidden,
        samples(
            yaml_valid = ["[\"a.json\"]"],
            yaml_invalid = ["42"],
        ),
    )]
    artifact_globs: Vec<String>;
}

fn main() {}
