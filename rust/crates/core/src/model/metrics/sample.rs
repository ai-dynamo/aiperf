// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed metric presence: a value or an explicit reason for absence.
//!
//! `Sample<T>` replaces `Option<f64>` on the accumulator fold path. Every
//! absence carries a [`Why`], so no consumer silently treats "not measured" as
//! "zero". The type deliberately does **not** implement `Try` — a bare `?`
//! would discard the reason and reintroduce the nameless absence path.

/// Why a metric value is absent.
///
/// One variant per reason something actually produces. A reason with no
/// producer is a reason no consumer can act on, so it does not exist here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Why {
    /// A dependency of this derived metric is absent, so the derivation cannot
    /// complete.
    DependencyAbsent,
    /// The transport or endpoint dialect does not carry this data.
    TransportLacks,
}

/// A metric observation: either a present value or an explicit reason it is
/// absent.
///
/// Absence is one variant carrying one reason. Splitting the absence across
/// several variants would encode the same axis twice and make combinations such
/// as "not measured because not applicable" constructible and meaningless.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Sample<T> {
    /// The measured value.
    Value(T),
    /// No value, and why.
    Absent(Why),
}

impl<T> Sample<T> {
    /// Returns `true` when the sample carries a value.
    pub fn is_value(&self) -> bool {
        matches!(self, Self::Value(_))
    }

    /// The carried value, if any.
    pub fn value(self) -> Option<T> {
        match self {
            Self::Value(value) => Some(value),
            Self::Absent(_) => None,
        }
    }
}

impl Why {
    /// Produces a human-readable label for diagnostics output.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DependencyAbsent => "dependency_absent",
            Self::TransportLacks => "transport_lacks",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_value_is_present_and_carries_no_reason() {
        let sample = Sample::Value(42.0);
        assert!(sample.is_value());
        assert_eq!(sample.value(), Some(42.0));
    }

    #[test]
    fn an_absence_yields_no_value_and_keeps_its_reason() {
        for why in [Why::TransportLacks, Why::DependencyAbsent] {
            let sample = Sample::<f64>::Absent(why);
            assert!(!sample.is_value());
            assert_eq!(sample.value(), None);
        }
        assert_eq!(Why::TransportLacks.as_str(), "transport_lacks");
        assert_eq!(Why::DependencyAbsent.as_str(), "dependency_absent");
    }
}
