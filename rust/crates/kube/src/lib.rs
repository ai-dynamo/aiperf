// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Kubernetes operator, cluster client, jobs, runs index and operator UI.
//!
//! [`client`] is the native Kubernetes API transport for AIPerf custom
//! resources: typed `AIPerfJob`/`AIPerfSweep` access, credential resolution and
//! process supervision, watch and log streaming, preflight probes, and the
//! redaction every diagnostic copy rides. [`jobs`] is the AIPerfJob admission
//! validator set: Config-v2 materialization, credential-transport safety,
//! worker topology, controller projection, and inline records publication.

pub mod client;
pub mod jobs;
pub mod operator;
pub mod runs_index;
