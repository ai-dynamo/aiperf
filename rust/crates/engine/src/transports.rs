// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Transport-level HTTP endpoint binding and ORCA load-report decoding.
//!
//! [`endpoint_binding`] lowers transport-agnostic endpoint payloads into HTTP
//! URL/body/lifecycle policy and decodes HTTP/SSE response frames back into
//! canonical endpoint data. [`load_report`] decodes ORCA
//! `endpoint-load-metrics` response headers. Both sit directly above
//! `aiperf_core::transport_http_wire`; the prepared `TransportSink` and its
//! dispatch/report pipeline stay in `crate::runtime`.

pub mod endpoint_binding;
pub mod load_report;

#[cfg(feature = "grpc")]
pub mod grpc;
pub mod http;
