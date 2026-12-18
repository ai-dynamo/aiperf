// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integer space distribution, including Python's float division and banker's
//! rounding.

/// Reduce `values` by `total` in proportion to `ratios`, never more than the
/// per-slot `maximums` (`ratio_reduce`).
#[must_use]
pub fn ratio_reduce(total: i64, ratios: &[i64], maximums: &[i64], values: &[i64]) -> Vec<i64> {
    let ratios: Vec<i64> = ratios
        .iter()
        .zip(maximums)
        .map(|(ratio, maximum)| if *maximum != 0 { *ratio } else { 0 })
        .collect();
    let mut total_ratio: i64 = ratios.iter().sum();
    if total_ratio == 0 {
        return values.to_vec();
    }
    let mut total_remaining = total;
    let mut result = Vec::with_capacity(values.len());
    for ((ratio, maximum), value) in ratios.iter().zip(maximums).zip(values) {
        if *ratio != 0 && total_ratio > 0 {
            let share = (*ratio as f64 * total_remaining as f64 / total_ratio as f64)
                .round_ties_even() as i64;
            let distributed = (*maximum).min(share);
            result.push(value - distributed);
            total_remaining -= distributed;
            total_ratio -= ratio;
        } else {
            result.push(*value);
        }
    }
    result
}

/// Distribute `total` in proportion to `ratios`, at least `minimums` each
/// (`ratio_distribute`).
#[must_use]
pub fn ratio_distribute(total: i64, ratios: &[i64], minimums: Option<&[i64]>) -> Vec<i64> {
    let ratios: Vec<i64> = match minimums {
        Some(minimums) if !minimums.is_empty() => ratios
            .iter()
            .zip(minimums)
            .map(|(ratio, minimum)| if *minimum != 0 { *ratio } else { 0 })
            .collect(),
        _ => ratios.to_vec(),
    };
    let mut total_ratio: i64 = ratios.iter().sum();
    let mut total_remaining = total;
    let zeros = vec![0; ratios.len()];
    let minimums = minimums.unwrap_or(&zeros);
    let mut distributed_total = Vec::with_capacity(ratios.len());
    for (ratio, minimum) in ratios.iter().zip(minimums) {
        let distributed = if total_ratio > 0 {
            (*minimum)
                .max((*ratio as f64 * total_remaining as f64 / total_ratio as f64).ceil() as i64)
        } else {
            total_remaining
        };
        distributed_total.push(distributed);
        total_ratio -= ratio;
        total_remaining -= distributed;
    }
    distributed_total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_rich_ratio_helpers() {
        // Oracle: rich._ratio.ratio_reduce / ratio_distribute
        assert_eq!(
            ratio_reduce(3, &[1, 1, 1], &[10, 10, 10], &[10, 10, 10]),
            [9, 9, 9]
        );
        assert_eq!(
            ratio_reduce(5, &[1, 0, 1], &[2, 2, 2], &[10, 10, 10]),
            [8, 10, 8]
        );
        assert_eq!(ratio_distribute(10, &[1, 1, 1], None), [4, 3, 3]);
        assert_eq!(ratio_distribute(7, &[2, 1], Some(&[3, 3])), [5, 3]);
    }
}
