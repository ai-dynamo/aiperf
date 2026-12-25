// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The in-cluster AIPerf operator's HTTP surfaces.
//!
//! This crate is the port of the HTTP half of the Python AIPerf operator. The
//! operator-to-controller surface is byte-exact with it: endpoint paths,
//! request headers, the retryable status set, the `connection_error` message
//! formats, and the on-disk artifact layout.
//!
//! # Clock discipline
//!
//! Every sleep and request deadline routes through the injected
//! [`aiperf_core::clock::Clock`]; nothing here calls `tokio::time`,
//! `SystemTime::now`, or `Instant::now`. The operator runs handlers on a
//! single-threaded `tokio::task::LocalSet`, so nothing here requires `Send`.

pub mod admission;
pub mod client_cache;
pub mod connector;
pub mod fetch_adapter;
pub mod job_validator;
pub mod metrics;
pub mod probe;
pub mod progress_client;
pub mod progress_download;
pub mod progress_models;
pub mod retry;
pub mod sweep_validator;
