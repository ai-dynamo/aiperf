// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.
//!
//! These are the report-model suites: the oracle's
//! t-digest parity, the typed graph qualification and finalization contract,
//! the histogram vocabulary golden, and the report-model half of the
//! boundary-owned public contract. They moved here with the modules they
//! exercise, out of `aiperf-core`'s integration target, so the crate that owns
//! the vocabulary also owns its proof.

#[path = "integration/crick_exact_parity.rs"]
mod crick_exact_parity;
#[path = "integration/graph_run_facts.rs"]
mod graph_run_facts;
#[path = "integration/histogram_contract.rs"]
mod histogram_contract;
#[path = "integration/public_contract.rs"]
mod public_contract;
