// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The command host's clap outcome handling and loopback web binding.
//!
//! What remains here is binary-only: the clap rendering and exit-code policy
//! (`clap_output`) and the loopback `WebBind` address rule the serving edges
//! share (`web_bind`). The clap-free emitters and usage-error classification
//! live in `aiperf_core::terminal::output`, the execution-mode request bound in
//! `aiperf_core::protocol::execute`, the child-process signal helpers in
//! `aiperf_core::host_probe::process`, and the tokenizer-substitution tracing
//! target and the `--log-level` levels in `aiperf_core::config::logging`.

pub mod clap_output;
pub mod web_bind;
