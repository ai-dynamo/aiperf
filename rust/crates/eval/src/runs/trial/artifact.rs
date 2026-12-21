// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Trial artifact capture, projection and spooling.
//!
//! Each child is visible to the whole `trial` subtree.

pub(super) mod capture;
pub(super) mod io;
#[cfg(any(unix, test))]
pub(super) mod manifest;
pub(super) mod payload;
pub(super) mod projection;
pub(super) mod spool;
pub(super) mod tree;
