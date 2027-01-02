// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HTTP request lifecycle: URL and header construction, body preparation,
//! inline media, the wire transport itself, and submit/poll lifecycle policy.
//!
//! Endpoint-dialect binding is not here. It resolves a runtime `PreparedEndpoint`
//! and so lives in `aiperf_engine::runtime`.

pub mod body;
pub mod headers;
pub mod http_transport;
pub mod inline_media;
pub mod polling;
pub mod url;
