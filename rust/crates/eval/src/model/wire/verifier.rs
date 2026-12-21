// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Isolated declared-artifact and reward contracts for Harbor verifiers: the
//! reward document vocabulary, declared artifact transfers, and the verifier
//! mode/sandbox factory boundary. Regrade and the scored `VerifierResult`
//! stay in `aiperf-eval-execution` with the Shared-execution receipt cluster.
//!
//! Temporary model-tier host pending the planned `eval-model` fold.

mod artifacts;
mod execution;
mod reward;

pub use artifacts::{ArtifactTransferError, DeclaredArtifactTransfer};
pub use execution::{
    VerifierExecutionError, VerifierMode, VerifierSandboxFactory, prepare_verifier,
};
pub use reward::{
    RewardDocument, RewardError, RewardParseOutcome, invalid_reward_evidence,
    parse_reward_with_evidence,
};
