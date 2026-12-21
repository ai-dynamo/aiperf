// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounds shared by the native execution modes' stdin protocol.

/// Maximum request size accepted from stdin, including rendered user files.
///
/// Bounds the direct `--execute-v2`/`--validate-v2` request frame: every
/// stdin-carried request payload in an execution mode is one whole-request
/// read under this single house bound, so the over-limit refusal and its text
/// stay uniform. A rendered Config-v2 document is held to the same bound,
/// because it becomes that request.
pub const MAX_EXECUTE_REQUEST_BYTES: usize = 64 * 1024 * 1024;
