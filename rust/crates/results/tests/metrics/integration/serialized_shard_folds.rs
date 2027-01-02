// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native wire-versus-memory fold characterization, not Python shard-merge parity.

use aiperf_core::model::metrics::window::Phase;
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_core::model::report::sketch::DEFAULT_COMPRESSION;
use aiperf_results::metrics::store::SketchColumns;

type FoldOutputs = (Vec<Option<f64>>, Vec<Option<f64>>, Vec<Vec<u8>>);

fn folds(recipe: &str) -> FoldOutputs {
    let mut memory = SketchColumns::new(DEFAULT_COMPRESSION);
    let mut wire = SketchColumns::new(DEFAULT_COMPRESSION);
    let mut encoded_shards = Vec::new();
    for batch in 0..100 {
        let mut shard = SketchColumns::new(DEFAULT_COMPRESSION);
        for index in batch * 1000..(batch + 1) * 1000 {
            let x = ((index * 7919) % 100_000) as f64;
            let value = match recipe {
                "linear" => x,
                "square" => x * x,
                "heavy_tail" => 10.0_f64.powf(1.0 + 4.0 * x / 100_000.0),
                _ => unreachable!(),
            };
            shard.add(
                Phase::Profiling,
                None,
                MetricTagId::InterChunkLatency,
                value,
            );
        }
        let bytes = rmp_serde::to_vec(&shard).unwrap();
        assert_eq!(bytes, rmp_serde::to_vec(&shard).unwrap());
        let replay: SketchColumns = rmp_serde::from_slice(&bytes).unwrap();
        memory.merge(&shard);
        wire.merge(&replay);
        encoded_shards.push(bytes);
    }
    let memory = memory
        .tag(Phase::Profiling, MetricTagId::InterChunkLatency)
        .unwrap();
    let wire = wire
        .tag(Phase::Profiling, MetricTagId::InterChunkLatency)
        .unwrap();
    assert_eq!(memory.count(), wire.count());
    assert_eq!(memory.sum(), wire.sum());
    assert_eq!(memory.min(), wire.min());
    assert_eq!(memory.max(), wire.max());
    assert_eq!(memory.std(0), wire.std(0));
    (
        memory.quantiles(&[0.01, 0.5, 0.9, 0.99]),
        wire.quantiles(&[0.01, 0.5, 0.9, 0.99]),
        encoded_shards,
    )
}

#[test]
fn serialized_shard_fold_delta_stays_within_measured_native_envelope() {
    // Characterization limits measured on this fixture, not universal
    // approximation bounds: linear/square from the pinned 100-shard crick
    // comparisons; heavy-tail from the default-500 six-order/ten-seed native
    // association measurement.
    for (recipe, bound) in [
        ("linear", 0.00201),
        ("square", 0.0073),
        ("heavy_tail", 0.014825),
    ] {
        let (memory, wire, bytes) = folds(recipe);
        let (memory_again, wire_again, bytes_again) = folds(recipe);
        assert_eq!(
            bytes, bytes_again,
            "deterministic shard serialization {recipe}"
        );
        assert_eq!(memory, memory_again, "deterministic memory fold {recipe}");
        assert_eq!(wire, wire_again, "deterministic wire fold {recipe}");
        for ((p, memory), wire) in [1, 50, 90, 99].into_iter().zip(memory).zip(wire) {
            let memory = memory.unwrap();
            let wire = wire.unwrap();
            let delta = (memory - wire).abs() / memory.abs().max(1.0);
            println!(
                "serialized_shards recipe={recipe} compression=500 shards=100 p{p} memory={memory} wire={wire} relative_delta={delta:.12} envelope={bound}"
            );
            assert!(
                delta <= bound,
                "STOP: compaction exceeds the measured {recipe} native envelope at p{p}: {delta} > {bound}"
            );
        }
    }
}
