// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real Docker image preparation, cancellation, and oracle lifecycle proofs.

#[cfg(feature = "test-util")]
pub(crate) use aiperf_test_support::scratch;
#[cfg(feature = "test-util")]
#[path = "../support/serial_oracle.rs"]
pub(crate) mod serial_oracle;
