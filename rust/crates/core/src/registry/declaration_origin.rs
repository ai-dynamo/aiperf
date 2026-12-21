// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Source identity of one statically linked (`linkme`) declaration, used for
//! deterministic registration ordering and duplicate diagnostics.

/// Stable source location for a statically linked accuracy declaration.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct DeclarationOrigin {
    /// Module containing the declaration.
    pub module: &'static str,
    /// Source line of the declaration.
    pub line: u32,
    /// Source column of the declaration.
    pub column: u32,
    /// Concrete implementation named by the declaration.
    pub implementation: &'static str,
}
