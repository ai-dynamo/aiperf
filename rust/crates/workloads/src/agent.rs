// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Agent decisions, replay rehydration and pure trajectory folding.

pub mod action;
pub mod admission;
pub mod allowance;
pub mod api;
pub mod blobs;
pub mod cancel;
pub mod completion;
pub mod delegation;
pub mod limits;
pub mod observation;
pub mod presets;
#[doc(hidden)]
pub mod recovery;
pub mod state;
pub mod trajectory;
#[doc(hidden)]
pub mod trajectory_fs;
pub mod validation;
