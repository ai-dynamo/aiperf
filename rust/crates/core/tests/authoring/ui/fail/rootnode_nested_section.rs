// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A bare nested YAML section on a RootNode-shape owner — a dotted canonical
//! key matching no declared `section(...)` item — must fail at declaration
//! time: the resolved field is a config/CLI replacement-root pair, not an
//! `Option` section, so the section-grouped apply (which materializes a
//! present section's resolved default) has no honest emission. A declared
//! non-union `section(...)` item lifts the rejection through the resolved
//! field's `config` slot; this fixture pins the bare-key rejection.

use aiperf_core::canonical_options;

canonical_options! {
    owner = benchmark;

    #[option(
        yaml(canonical = "nested.leaf"),
        absence = default(default_leaf),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true"],
            yaml_invalid = ["bogus"],
        ),
    )]
    nested_leaf: bool;
}

fn main() {}
