// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The browser surfaces the command host serves: the embedded asset maps and
//! the serving contract every edge must reproduce exactly.
//!
//! This is the `cli-ui` layer. Two peers serve the
//! same browser frontend from different processes — the loopback eval viewer
//! and the detached cluster results server — so the asset map, the content
//! security policy, the origin admission guard and the versioned read framing
//! live here rather than in either one. Nothing here binds a socket, owns a
//! projector, or reads the filesystem: the assets are compile-time
//! `include_bytes!` and the serving edges supply the addresses.

pub mod clock;
pub mod web_shared;
