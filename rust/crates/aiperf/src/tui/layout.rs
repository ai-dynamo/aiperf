// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Textual's `fr` layout arithmetic, ported exactly.
//!
//! Textual sizes fraction (`fr`) children with exact `Fraction` math: it solves
//! the fraction unit while clamping children to their min/max
//! (`resolve_fraction_unit`), sizes each child as
//! `fr * unit` clamped again (`Widget._get_box_model`), and places children at
//! floored cumulative offsets. Rounding therefore differs from constraint
//! solvers; panel edges must match the oracle cell-for-cell.

use std::cmp::Ordering;

/// One child's size along the layout axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dim {
    /// A fixed number of cells.
    Cells(u32),
    /// A fraction with optional min/max cell clamps.
    Fr {
        /// The `fr` weight.
        weight: u32,
        /// `min-height` / `min-width`.
        min: Option<u32>,
        /// `max-height` / `max-width`.
        max: Option<u32>,
    },
}

impl Dim {
    /// An unclamped `fr` weight.
    #[must_use]
    pub const fn fr(weight: u32) -> Self {
        Self::Fr {
            weight,
            min: None,
            max: None,
        }
    }
}

/// Exact non-negative rational number.
#[derive(Clone, Copy, Debug)]
struct Ratio {
    num: i128,
    den: i128,
}

impl Ratio {
    fn new(num: i128, den: i128) -> Self {
        let g = gcd(num.abs(), den.abs()).max(1);
        let sign = if den < 0 { -1 } else { 1 };
        Self {
            num: sign * num / g,
            den: sign * den / g,
        }
    }

    fn int(v: i128) -> Self {
        Self { num: v, den: 1 }
    }

    fn add(self, o: Self) -> Self {
        Self::new(self.num * o.den + o.num * self.den, self.den * o.den)
    }

    fn sub(self, o: Self) -> Self {
        Self::new(self.num * o.den - o.num * self.den, self.den * o.den)
    }

    fn mul_int(self, v: i128) -> Self {
        Self::new(self.num * v, self.den)
    }

    fn div(self, o: Self) -> Self {
        Self::new(self.num * o.den, self.den * o.num)
    }

    fn floor(self) -> i128 {
        self.num.div_euclid(self.den)
    }

    fn is_positive(self) -> bool {
        self.num > 0
    }
}

impl PartialEq for Ratio {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}

impl Eq for Ratio {}

impl PartialOrd for Ratio {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

impl Ord for Ratio {
    fn cmp(&self, o: &Self) -> Ordering {
        (self.num * o.den).cmp(&(o.num * self.den))
    }
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// `resolve_fraction_unit`: the size of `1fr` after min/max clamping.
fn fraction_unit(items: &[(u32, Option<u32>, Option<u32>)], remaining_space: Ratio) -> Ratio {
    if !remaining_space.is_positive() || items.is_empty() {
        return Ratio::int(1);
    }
    let initial = remaining_space;
    let mut remaining_space = remaining_space;
    let mut remaining_fraction = Ratio::int(items.iter().map(|i| i128::from(i.0)).sum());
    let mut resolved = vec![false; items.len()];
    while remaining_fraction.is_positive() {
        let mut changed = false;
        let unit = remaining_space.div(remaining_fraction);
        for (index, &(weight, min, max)) in items.iter().enumerate() {
            if resolved[index] {
                continue;
            }
            let value = unit.mul_int(i128::from(weight));
            if let Some(min) = min.map(|m| Ratio::int(i128::from(m)))
                && value < min
            {
                remaining_space = remaining_space.sub(min);
                remaining_fraction = remaining_fraction.sub(Ratio::int(i128::from(weight)));
                resolved[index] = true;
                changed = true;
            } else if let Some(max) = max.map(|m| Ratio::int(i128::from(m)))
                && value > max
            {
                remaining_space = remaining_space.sub(max);
                remaining_fraction = remaining_fraction.sub(Ratio::int(i128::from(weight)));
                resolved[index] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    if remaining_fraction.is_positive() {
        remaining_space.div(remaining_fraction)
    } else {
        initial
    }
}

/// Lay out `dims` along an axis of `total` cells; returns `(offset, length)` per child.
#[must_use]
pub fn resolve(total: u16, dims: &[Dim]) -> Vec<(u16, u16)> {
    let fixed: i128 = dims
        .iter()
        .map(|d| match d {
            Dim::Cells(c) => i128::from(*c),
            Dim::Fr { .. } => 0,
        })
        .sum();
    let remaining = (i128::from(total) - fixed).max(0);
    let fr_items: Vec<(u32, Option<u32>, Option<u32>)> = dims
        .iter()
        .filter_map(|d| match d {
            Dim::Fr { weight, min, max } => Some((*weight, *min, *max)),
            Dim::Cells(_) => None,
        })
        .collect();
    let unit = fraction_unit(&fr_items, Ratio::int(remaining));
    let sizes: Vec<Ratio> = dims
        .iter()
        .map(|d| match *d {
            Dim::Cells(c) => Ratio::int(i128::from(c)),
            Dim::Fr { weight, min, max } => {
                let mut v = unit.mul_int(i128::from(weight));
                if let Some(min) = min {
                    v = v.max(Ratio::int(i128::from(min)));
                }
                if let Some(max) = max {
                    v = v.min(Ratio::int(i128::from(max)));
                }
                v
            }
        })
        .collect();
    let mut y = Ratio::int(0);
    sizes
        .into_iter()
        .map(|size| {
            let next = y.add(size);
            let start = y.floor();
            let len = next.floor() - start;
            y = next;
            // Terminal geometry fits in u16 by construction (bounded by `total` + clamps).
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            (start.max(0) as u16, len.max(0) as u16)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thirds_floor_cumulative_offsets() {
        // Captured oracle: 200 cols split 1fr/2fr at x=66; header 1fr x3 at 66 and 133.
        assert_eq!(
            resolve(200, &[Dim::fr(1), Dim::fr(2)]),
            vec![(0, 66), (66, 134)]
        );
        assert_eq!(
            resolve(200, &[Dim::fr(1), Dim::fr(1), Dim::fr(1)]),
            vec![(0, 66), (66, 67), (133, 67)]
        );
    }

    #[test]
    fn dashboard_and_logs_respect_min_and_max() {
        let dims = [
            Dim::Fr {
                weight: 3,
                min: Some(14),
                max: None,
            },
            Dim::Fr {
                weight: 2,
                min: None,
                max: Some(16),
            },
        ];
        // 200x50: body 48 rows -> dashboard 32, logs 16 (captured oracle).
        assert_eq!(resolve(48, &dims), vec![(0, 32), (32, 16)]);
        assert_eq!(resolve(98, &dims), vec![(0, 82), (82, 16)]);
        // Short terminal: dashboard min 14 wins.
        assert_eq!(resolve(20, &dims), vec![(0, 14), (14, 6)]);
    }
}
