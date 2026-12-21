// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Connection establishment, pooling, and the request path.

pub mod aws_eventstream;
pub mod cancellation;
pub mod connection;
pub(crate) mod failure;
pub(crate) mod gzip;
pub mod header_case;
pub mod http_client;
pub mod pool;
pub mod socket_reads;
pub mod wire_headers;
/// Proxy selection and the `CONNECT` tunnel dial.
pub(crate) use crate::transport_sdk::proxy;
/// The caching, trace-aware DNS policy.
pub(crate) use crate::transport_sdk::resolver;
