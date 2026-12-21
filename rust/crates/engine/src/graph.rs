// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Graph execution, placement, and phase ownership.
pub mod execute;
pub mod execution;
pub mod phase_runtime;
pub mod placement;
#[cfg(feature = "streaming")]
pub mod streaming_graph_dispatch;
