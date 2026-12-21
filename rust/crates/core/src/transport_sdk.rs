// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Transport-shared policy over the `crate::model::exchange` transport boundary.
//!
//! This crate holds the pieces more than one transport needs and no single
//! wire crate should own: the dispatch-time media-URL correlation tag, the
//! TLS peer-verification policy, the connect-phase retry the wire clients
//! share, the byte-stream dial seam, the proxy `CONNECT` tunnel, the caching
//! DNS policy, the low-latency socket options, the shared one-shot HTTP/1
//! client, and the oracle-exact URL-userinfo derivation. The
//! transport-neutral request/response values those contracts carry live in
//! `crate::model::exchange`, which consumers import directly.
//!
//! - [`dial`] — the shared byte-stream dial seam every transport upgrades over.
//! - [`media_tag`] — the dispatch-time media-URL correlation tag format.
//! - [`one_shot_http`] — the shared one-shot HTTP/1 client used by the
//!   MLflow and W&B exporters.
//! - [`proxy`] — proxy selection and the `CONNECT` tunnel dial, shared by the
//!   HTTP, WebSocket, and gRPC transports.
//! - [`resolver`] — the caching, trace-aware DNS policy every transport shares.
//! - [`retry`] — the shared connect-phase retry policy.
//! - [`socket`] — the low-latency socket options every dialing transport applies.
//! - [`tls`] — the TLS peer-verification policy every transport shares.
//! - [`uri_target`] — the `hyper::Uri` → dial-target conversion that keeps the
//!   bracketed authority for the `Host` header and the bare host for
//!   `getaddrinfo`/TLS SNI, shared by `chat` and the one-shot exporter client.
//! - [`url_auth`] — the oracle-exact URL-userinfo → `Authorization: Basic`
//!   derivation, consumed per selected URL by the endpoint binding, readiness,
//!   the WebSocket upgrade, and the polling content download alike.
//!
//! This crate must never depend on `aiperf_engine::runtime`.

#![deny(missing_docs)]

pub mod dial;
pub mod media_tag;
pub mod one_shot_http;
pub mod proxy;
pub mod resolver;
pub mod retry;
pub mod socket;
pub mod tls;
pub mod uri_target;
pub mod url_auth;

// Convenience re-exports of this crate's own seams: the media-URL tag
// helpers, the shared connect retry, and the TLS verifier. The transport
// boundary types themselves stay in `crate::model::exchange`, which consumers
// import directly.
pub use media_tag::{MediaTag, parse_media_tag, tag_media_urls};
pub use retry::retry_connect;
pub use tls::{NoCertificateVerification, insecure_server_cert_verifier};
