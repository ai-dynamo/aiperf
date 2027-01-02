// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Terminal-capability detection and quiet output emission shared below every
//! consumer.
//!
//! One color policy, one owner. The command host's report renderers and the
//! standalone `aiperf-mock-server` binary both decide "should this stream carry
//! ANSI SGR?" from the same environment conventions. Keeping the rule in a
//! workspace-dependency-free leaf lets both reach it without the mock server
//! depending on the application crate or duplicating — and drifting from — the
//! rule.
//!
//! [`output`] is the command surface's emission and usage-error vocabulary:
//! the quiet-EPIPE emitters and the usage-error marker the command host maps
//! to exit code 2, named by every command library.

pub mod color;
pub mod output;
