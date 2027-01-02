// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Paired baseline comparison contracts.

mod comparison;

pub use comparison::{
    PairedComparisonError, PairedComparisonReport, PairedComparisonSpec, PairedMeasurements,
};
