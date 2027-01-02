// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Regrade and the scored verifier result: `VerifierResult` embeds the
//! Shared-execution receipt. The reward document, declared artifact transfer
//! and verifier mode values live in `crate::model::wire::verifier`.

mod regrade;

pub use regrade::{RegradeError, RegradeRequest, VerifierResult, regrade};
