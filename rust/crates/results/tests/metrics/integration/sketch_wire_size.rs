// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sketch-only size probe; terminal framing is tested in the distributed owner.

use aiperf_core::model::metrics::catalog::CATALOG;
use aiperf_core::model::metrics::window::Phase;
use aiperf_core::model::report::sketch::DEFAULT_COMPRESSION;
use aiperf_results::metrics::store::SketchColumns;

#[test]
fn sixty_tag_phase_and_instance_sketch_size() {
    for compression in [100.0, DEFAULT_COMPRESSION] {
        let mut columns = SketchColumns::new(compression);
        for i in 0..5000 {
            for (j, entry) in CATALOG.iter().take(60).enumerate() {
                columns.add(
                    Phase::Profiling,
                    Some(0),
                    entry.tag,
                    ((i * 7919) % 5000) as f64 + j as f64 / 8.0,
                );
            }
        }
        let encoded = rmp_serde::to_vec(&columns).unwrap();
        // The serialize layer carries each digest's exact state — committed
        // centroids AND the pending buffer — with no flush or compaction on
        // serialize; there is no "no raw centroids" mitigation. The terminal
        // ship flushes the pending tail explicitly at the partition
        // constructor, and the terminal-partition budget is owned by
        // `distributed/tests/metrics_partition_wire_size.rs`, which measures
        // that flushed form against the real DTO and guard.
        // Measured on this fixture under the crick port: 312,253 bytes at
        // delta=100 and 1,452,613 bytes at delta=500 (120 keys each). The
        // bound holds ~1.5x headroom over the named measurement.
        let bound = match compression as u32 {
            100 => 470_000,
            500 => 2_180_000,
            other => unreachable!("unexpected compression {other}"),
        };
        assert!(
            encoded.len() <= bound,
            "sketch wire size {} exceeds the crick-port budget {bound}",
            encoded.len()
        );
        let restored: SketchColumns = rmp_serde::from_slice(&encoded).unwrap();
        let qs = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99];
        let mut max_relative_delta = 0.0_f64;
        for entry in CATALOG.iter().take(60) {
            let original = columns.tag(Phase::Profiling, entry.tag).unwrap();
            let replay = restored.tag(Phase::Profiling, entry.tag).unwrap();
            assert_eq!(original.count(), replay.count());
            assert_eq!(original.sum(), replay.sum());
            assert_eq!(original.min(), replay.min());
            assert_eq!(original.max(), replay.max());
            assert_eq!(original.std(0), replay.std(0));
            for (before, after) in original
                .quantiles(&qs)
                .into_iter()
                .zip(replay.quantiles(&qs))
            {
                let before = before.unwrap();
                let after = after.unwrap();
                max_relative_delta =
                    max_relative_delta.max((after - before).abs() / before.abs().max(1.0));
            }
        }
        println!(
            "sketch60 compression={compression} keys=120 msgpack_bytes={} serialization_quantile_max_relative_delta={max_relative_delta:.12}",
            encoded.len()
        );
        assert_eq!(
            max_relative_delta, 0.0,
            "single-digest serialization leaves this fixture's quantiles unchanged"
        );

        // The terminal ship flushes pending buffers
        // into committed centroids. The flush never grows the wire, and it is
        // value-neutral — exact scalars and quantile answers are bit-identical
        // to the unflushed form, whose queries already evaluate the flushed
        // form on a clone.
        let mut flushed_columns = columns.clone();
        flushed_columns.compress();
        let flushed_encoded = rmp_serde::to_vec(&flushed_columns).unwrap();
        assert!(
            flushed_encoded.len() <= encoded.len(),
            "the terminal-ship flush never grows the wire ({} <= {})",
            flushed_encoded.len(),
            encoded.len()
        );
        for entry in CATALOG.iter().take(60) {
            let original = columns.tag(Phase::Profiling, entry.tag).unwrap();
            let flushed = flushed_columns.tag(Phase::Profiling, entry.tag).unwrap();
            assert_eq!(original.count(), flushed.count());
            assert_eq!(original.sum(), flushed.sum());
            assert_eq!(original.min(), flushed.min());
            assert_eq!(original.max(), flushed.max());
            assert_eq!(original.std(0), flushed.std(0));
            assert_eq!(
                original.quantiles(&qs),
                flushed.quantiles(&qs),
                "the terminal-ship flush is quantile-neutral"
            );
        }
        println!(
            "sketch60 compression={compression} keys=120 flushed_msgpack_bytes={}",
            flushed_encoded.len()
        );
    }
}
