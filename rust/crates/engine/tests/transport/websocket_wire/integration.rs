// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Native WebSocket transport integration coverage.

#[path = "integration/driver_sockets.rs"]
mod driver_sockets;

#[cfg(feature = "test-util")]
#[path = "integration/connector_sockets.rs"]
mod connector_sockets;
