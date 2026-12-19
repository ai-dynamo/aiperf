// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Declaring `transform` together with cli `pack` must fail at declaration
//! time: the pack replaces the CLI value path the transform shapes, so the
//! two surfaces would store the value differently.

use aiperf_core::canonical_options;

canonical_options! {
    owner = mlflow;

    /// The offending leaf.
    #[option(
        cli(
            long = "mlflow-tracking-uri",
            help = "MLflow tracking URI",
            pack = pack_tracking_uri,
        ),
        yaml(canonical = "trackingUri"),
        absence = default(default_tracking_uri),
        validate = accept_any_authored_value,
        transform = transform_trim,
        auto = literal,
        samples(
            cli_valid = ["http://localhost:5001"],
            cli_invalid = [""],
            yaml_valid = ["\"http://localhost:5000\""],
            yaml_invalid = ["42"],
        ),
    )]
    tracking_uri: Option<String>;
}

fn main() {}
