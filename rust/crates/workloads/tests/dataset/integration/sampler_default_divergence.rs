// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Characterize the opt-in native (`AIPERF_RNG_BACKEND=rust`) RNG divergence
//! from Python. The default backend is Python-compatible.

use aiperf_core::rng::{RngRoot, RuntimeRngBackend, configured_runtime_rng_backend};
use aiperf_workloads::dataset::sampler::{
    RandomSampler, Sampler, SequentialSampler, ShuffleSampler,
};
use serde_json::{Value, json};

#[test]
fn rust_backend_keeps_native_sampler_draws_distinct_from_python_oracle() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::rust_backend_keeps_native_sampler_draws_distinct_from_python_oracle"
        ),
        &[("AIPERF_RNG_BACKEND", Some("rust"))],
    ) {
        return;
    }

    // The only test in this child process runs before backend initialization.
    unsafe { std::env::set_var("AIPERF_RNG_BACKEND", "rust") };
    assert_eq!(configured_runtime_rng_backend(), RuntimeRngBackend::Rust);
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../../../contracts/synthetic/v1/sampler_goldens.json"
    ))
    .unwrap();
    let native: Value = serde_json::from_str(include_str!(
        "../../../../../contracts/synthetic/v1/native_sampler_characterization.json"
    ))
    .unwrap();
    assert_eq!(native["version"], 1);
    assert_eq!(native["backend"], "rust (AIPERF_RNG_BACKEND=rust)");
    assert_eq!(native["seed"], 42);
    let root = RngRoot::new(Some(42));
    let positions = vec![11, 3, 8, 1];
    let samplers: [(&str, Box<dyn Sampler>); 3] = [
        (
            "random",
            Box::new(RandomSampler::new(positions.clone(), root).unwrap()),
        ),
        (
            "shuffle",
            Box::new(ShuffleSampler::new(positions.clone(), root).unwrap()),
        ),
        (
            "sequential",
            Box::new(SequentialSampler::new(positions.clone()).unwrap()),
        ),
    ];
    for (strategy, mut sampler) in samplers {
        let oracle = fixture["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| {
                case["strategy"] == strategy
                    && case["seed"] == 42
                    && case["positions"] == json!(positions)
            })
            .unwrap();
        let actual: Vec<_> = (0..40).map(|_| sampler.next()).collect();
        if strategy == "sequential" {
            assert_eq!(json!(actual), oracle["draws"]);
        } else {
            assert_ne!(
                json!(actual),
                oracle["draws"],
                "native default is not Python parity"
            );
            assert_eq!(
                json!(actual),
                native["draws"][strategy],
                "native characterization: {strategy}"
            );
        }
    }
}
