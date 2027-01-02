// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The input-authoring and inspection commands: `aiperf synthesize` and
//! `aiperf validate`.
//!
//! This is the `cli-tools` peer. It owns the commands
//! that inspect or author inputs rather than drive a benchmark, their canonical
//! option owners, and the renderers and templates they emit. It owns no
//! benchmark run, Kubernetes client, or process launch, and it does not depend
//! on another peer.

pub mod canonical_options;
pub mod synthesize;
pub mod validate;
