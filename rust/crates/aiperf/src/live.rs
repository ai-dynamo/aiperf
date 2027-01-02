// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Live observation surfaces of the command host.
//!
//! [`observation`] carries live-run observation frames, [`view`] the terminal
//! live view, and [`web`] the embedded live web dashboard server.

pub mod observation;
pub(crate) mod view;
pub mod web;
