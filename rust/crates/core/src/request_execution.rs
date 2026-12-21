// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared request execution, response reduction, and report contracts.
//!
//! HTTP, gRPC, and WebSocket sinks share these contracts without depending on
//! `aiperf-engine`. The engine owns placement, operation tasks, report delivery,
//! and final sealing. This crate retains measurement and token-accounting
//! dependencies; it is not a passive observation-only boundary.

pub mod credit;
pub mod dispatch;
pub mod measure;
pub mod project;
pub mod reduce;
pub mod token_accounting;

#[cfg(all(test, feature = "test-util"))]
use crate::clock::test_util::frozen_clock;

pub use credit::{
    CreditCancellation, CreditResponseForwarder, CreditResponses, CreditTransport, RoutedCredit,
};
pub use dispatch::{
    CountReceipt, CreditReportKind, DispatchResult, Dispatcher, IngestDemand, IngestReceipt,
    MeasuredContext, MeasuredOutcome, OperationControlFacts, OperationControlPolicy,
    OperationSettlement, PayloadAbsenceReason, PayloadReceipt, PendingRequestReport,
    PendingResponseProjection, PreparedEndpointBinding, PreparedTurn, RawRequestDispatcher,
    RawRequestExchange, ReadyRequestReport, ReportCompletionReceipt, ReportDemand, ReportPayload,
    ReportResponseCapture, Request, RequestExecutor, RequestReportDelivery, RequestReportError,
    RequestTokenCounts, ResponseCaptureObservation, WorkerCreditReport,
};
pub use project::TurnProjectionError;
