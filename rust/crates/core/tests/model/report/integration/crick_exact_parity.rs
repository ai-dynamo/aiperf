// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bit-exact parity with crick 0.0.8 at compression 500 and one post-ingest
//! query batch. Recipes and expectations were independently rechecked against
//! the pinned C implementation; this is not a native-generated golden.

use aiperf_core::model::report::sketch::TDigest;

#[derive(serde::Deserialize)]
struct GoldenCase {
    name: String,
    count: usize,
    #[serde(default)]
    empty: bool,
    min: Option<f64>,
    max: Option<f64>,
    #[serde(default)]
    quantiles: std::collections::BTreeMap<String, f64>,
}

#[derive(serde::Deserialize)]
struct Golden {
    compression: f64,
    percentiles: Vec<f64>,
    cases: Vec<GoldenCase>,
}

fn population(name: &str, count: usize) -> Vec<f64> {
    match name {
        "empty" => Vec::new(),
        "singleton" => vec![7.0],
        "constant_500" => vec![3.0; 500],
        "buffer_minus_1"
        | "buffer_exact"
        | "buffer_plus_1"
        | "permuted_linear_100k"
        | "permuted_square_100k" => {
            let square = name == "permuted_square_100k";
            let mut values: Vec<f64> = (0..count)
                .map(|index| ((index * 7919) % count) as f64)
                .collect();
            if square {
                for value in &mut values {
                    *value *= *value;
                }
            }
            values
        }
        other => panic!("unknown golden recipe {other}"),
    }
}

fn golden() -> Golden {
    serde_json::from_str(
        &std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/model/report/fixtures/crick_golden.json"
        ))
        .expect("read crick golden"),
    )
    .expect("parse crick golden")
}

#[test]
fn native_digest_matches_crick_bit_for_bit() {
    let golden = golden();
    assert_eq!(golden.compression, 500.0);
    assert_eq!(golden.cases.len(), 8, "all recovered recipes execute");

    for case in &golden.cases {
        let values = population(&case.name, case.count);
        assert_eq!(values.len(), case.count, "recipe size for {}", case.name);
        let mut digest = TDigest::with_compression(golden.compression);
        digest.extend_from(values);

        if case.empty {
            assert!(digest.is_empty(), "{}: digest must be empty", case.name);
            assert_eq!(digest.quantile(0.5), None, "{}: empty quantile", case.name);
            continue;
        }

        assert_eq!(digest.count(), case.count as u64, "{}: count", case.name);
        assert_eq!(
            digest.min().map(f64::to_bits),
            case.min.map(f64::to_bits),
            "{}: min",
            case.name
        );
        assert_eq!(
            digest.max().map(f64::to_bits),
            case.max.map(f64::to_bits),
            "{}: max",
            case.name
        );

        let observed = digest.quantiles(&golden.percentiles);
        for (quantile, observed) in golden.percentiles.iter().zip(observed) {
            let expected = case
                .quantiles
                .get(&format!("{quantile:?}"))
                .unwrap_or_else(|| panic!("{}: golden carries {quantile}", case.name));
            let observed = observed.unwrap_or_else(|| panic!("{}: quantile {quantile}", case.name));
            assert_eq!(
                observed.to_bits(),
                expected.to_bits(),
                "{}: p{quantile} differs: observed {observed}, expected {expected}",
                case.name,
            );
        }
    }
}

/// An independent pin of one oracle value, outside the golden file, so a
/// regenerated golden cannot silently absorb a changed digest.
#[test]
fn buffer_minus_1_first_percentile_matches_the_pinned_oracle_bits() {
    let mut digest = TDigest::with_compression(500.0);
    digest.extend_from(population("buffer_minus_1", 141));
    let actual = digest.quantile(0.01).expect("populated quantile");
    let expected = 0.909_999_999_999_999_9_f64;
    assert_eq!(actual.to_bits(), expected.to_bits());
}
