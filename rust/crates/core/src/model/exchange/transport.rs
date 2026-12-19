// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The boundary-owned transport category: what a transport implementation is
//! handed and what it returns.
//!
//! These types live here rather than in `aiperf-transport-sdk` because every
//! transport implementation depends on this vocabulary: anything appearing in an
//! exported transport signature belongs here by construction; a dependency from
//! this crate back to a transport implementation would close a dependency cycle.
//!
//! `aiperf-transport-sdk` re-exports every item here, so a transport author
//! still writes against `crate::transport_sdk::*`.

pub mod body_plan;
pub mod body_views;
pub mod endpoint;
pub mod request;
pub mod sink;
pub mod turn;

pub use body_plan::{
    FieldName, FieldValue, LiteralValue, TransportBodyPlan, TransportFieldProgram,
};
pub use endpoint::TransportEndpointDescriptor;
pub use request::{ResponseCapture, TransportBody, TransportRequest};
pub use sink::{DynTransportBuilder, DynWorkerSink, ModelResponseFacts, TransportDispatchResult};
pub use turn::{DispatchableTurn, TurnDimensions};
