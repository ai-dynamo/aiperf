// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites for the remote dataset source crate.

#[path = "integration/hf_source.rs"]
mod hf_source;
#[path = "integration/http_source.rs"]
mod http_source;
