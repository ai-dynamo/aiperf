// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The agentic-code session synthesizer and the artifacts it feeds.
//!
//! `dataset.jsonl` preserves seeded draw order, Mooncake field order, compact
//! separators, and one-decimal float formatting. Run-directory timestamps are
//! intentionally outside the deterministic contract. The `aiperf synthesize`
//! command in the `aiperf` binary drives these modules; the contract mirrors
//! the upstream Python `aiperf.dataset.agentic_code_gen` byte-for-byte (or
//! semantically, where Plotly interactive rendering requires the upstream
//! Plotly runtime).

pub mod cache_explorer;
pub mod cache_structure;
pub mod comparison;
pub mod config;
pub mod dist;
pub mod plot_report;
pub mod prefix;
pub mod quality;
pub mod report;
pub mod simulation;
pub mod synth;
pub mod templates;
pub mod trace;
