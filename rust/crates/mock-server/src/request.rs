// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request capture and recording for the mock server.
//!
//! [`capture`] holds the in-memory capture store and fault/record middleware;
//! [`recorder`] owns the `--record-requests` JSONL recorder.

pub mod capture;
pub mod recorder;
