// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native W&B protocol and artifact integration proofs.

#[cfg(all(unix, feature = "test-util"))]
#[path = "integration/online_wire.rs"]
mod online_wire;
#[cfg(all(unix, feature = "test-util"))]
#[path = "support/pattern_fixture.rs"]
mod pattern_fixture;
#[cfg(all(unix, feature = "test-util"))]
#[path = "support/report_fixture.rs"]
mod report_fixture;
