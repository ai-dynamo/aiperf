// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared derived-metric helpers.

/// Returns `end - start` when both values are finite and ordered.
#[cfg(any(test, feature = "test-util"))]
pub fn delta_ms(start_ms: f64, end_ms: f64) -> Option<f64> {
    (start_ms.is_finite() && end_ms.is_finite() && end_ms >= start_ms).then_some(end_ms - start_ms)
}

#[cfg(test)]
mod tests {
    use super::delta_ms;

    #[test]
    fn derived_helpers_reject_invalid_values() {
        assert_eq!(delta_ms(1.0, 3.5), Some(2.5));
        assert_eq!(delta_ms(3.5, 1.0), None);
    }
}
