// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Docker Compose project handling for eval execution.
//!
//! [`policy`] validates and renders authored compose files, [`project`] runs a
//! compose project's lifecycle, and [`images`] and [`image_inventory`] acquire
//! and inventory the images a project builds or pulls.

pub mod image_inventory;
pub mod images;
pub mod policy;
pub mod project;
