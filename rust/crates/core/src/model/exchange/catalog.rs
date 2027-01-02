// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic capability-catalog facts for linked transport and workload
//! factories.
//!
//! These are boundary-owned so any crate that registers a factory — including
//! crates below `aiperf-engine` — can describe it without depending on the
//! engine's extension/registry machinery. `aiperf_engine::runtime::registry`
//! imports these directly from [`crate::model::exchange::catalog`].

use serde::Serialize;

/// Clock family supplied by one prepared transport.
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum ClockKind {
    /// Monotonic wall-clock execution.
    Real,
    /// Deterministic discrete-event virtual time.
    Sim,
}

/// Deterministic capability facts for one linked transport factory.
///
/// These feed the discovery catalog only. Each workload validates and
/// resolves its transport-specific execution path during preparation.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct TransportDescriptor {
    /// Stable registry ID.
    pub id: &'static str,
    /// Human-readable implementation description.
    pub description: &'static str,
    /// Clock family exposed by this transport (catalog fact).
    pub clock: ClockKind,
    /// Statically compiled transport feature IDs (catalog fact).
    pub features: &'static [&'static str],
    /// URL schemes this transport accepts (catalog fact). Projected verbatim
    /// into the capabilities catalog, so a new transport declares its schemes
    /// here at its single registration site rather than in a separate match.
    pub url_schemes: &'static [&'static str],
}

/// Built-in `dry_run` transport descriptor. The catalog clock is `Sim` (the
/// default mode); `clock: real` selects the wall-clock self-benchmark path.
pub static DRY_RUN_TRANSPORT_DESCRIPTOR: TransportDescriptor = TransportDescriptor {
    id: "dry_run",
    description: "Fake execution leaf: analytic-latency synthetic responses, zero network",
    clock: ClockKind::Sim,
    // This declares accepted configuration semantics. It is intentionally
    // independent from `RequestExecutor::supports_response_streaming`, which
    // only reports whether the executor exposes live observer frames.
    features: &["dry_run", "response_streaming"],
    url_schemes: &[],
};

/// Built-in online gRPC transport descriptor.
///
/// Descriptor facts do not imply that the live transport is compiled or registered.
pub static ONLINE_GRPC_TRANSPORT_DESCRIPTOR: TransportDescriptor = TransportDescriptor {
    id: "grpc",
    description: "Clock-injected native gRPC transport over Tonic HTTP/2 channels",
    clock: ClockKind::Real,
    features: &["grpc", "h2", "response_streaming", "tls"],
    url_schemes: &["grpc", "grpcs"],
};

/// Built-in online HTTP transport descriptor.
pub static ONLINE_HTTP_TRANSPORT_DESCRIPTOR: TransportDescriptor = TransportDescriptor {
    id: "http",
    description: "Clock-injected native HTTP transport over a real clock",
    clock: ClockKind::Real,
    features: &[
        "endpoint_control_http",
        "h1",
        "h2c",
        "http",
        "response_streaming",
        "tls",
        "uds",
    ],
    url_schemes: &["http", "https"],
};

/// Built-in SageMaker Runtime transport descriptor: the HTTP
/// transport's machinery under the SageMaker URL/header/signing overlay.
///
/// `url_schemes` is empty so URL auto-detection never selects it (the
/// oracle's `SageMakerTransport.url_schemes = []`): the transport is reached
/// only by an explicit `transport: sagemaker` or a set
/// `--sagemaker-endpoint-name`. `uds` is deliberately absent: the overlay
/// builds `http(s)` invocations URLs only. `endpoint_control_http` is
/// absent too: the derivation rejects the control hooks under this
/// transport, so the descriptor must not advertise the capability.
pub static SAGEMAKER_TRANSPORT_DESCRIPTOR: TransportDescriptor = TransportDescriptor {
    id: "sagemaker",
    description: "AWS SageMaker Runtime overlay on the native HTTP transport",
    clock: ClockKind::Real,
    features: &["h1", "h2c", "http", "response_streaming", "tls"],
    url_schemes: &[],
};

/// Built-in native WebSocket transport descriptor.
///
/// Descriptor facts do not imply that the live transport is compiled or registered.
pub static WEBSOCKET_TRANSPORT_DESCRIPTOR: TransportDescriptor = TransportDescriptor {
    id: "websocket",
    description: "Clock-injected persistent native WebSocket transport",
    clock: ClockKind::Real,
    features: &[
        "persistent_connections",
        "response_streaming",
        "tls",
        "websocket",
    ],
    url_schemes: &["ws", "wss"],
};

/// Deterministic capability facts for one linked workload factory.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct WorkloadDescriptor {
    /// Stable registry ID.
    pub id: &'static str,
    /// Human-readable implementation description.
    pub description: &'static str,
}
