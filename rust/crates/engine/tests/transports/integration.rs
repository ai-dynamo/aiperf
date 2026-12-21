// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native transport adapter integration proofs.

#[path = "support/local_runtime.rs"]
mod local_runtime;

#[path = "integration/transport_http_tls.rs"]
mod transport_http_tls;

#[path = "integration/transport_http_no_direct_time.rs"]
mod transport_http_no_direct_time;
