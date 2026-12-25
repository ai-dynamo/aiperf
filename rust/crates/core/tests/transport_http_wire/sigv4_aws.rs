// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The installed AWS SDK credential chain (`sigv4` feature), one explicitly
//! registered test executable.

#[path = "sigv4_aws/no_loader_probe.rs"]
mod no_loader_probe;
#[path = "sigv4_aws/sigv4_chain.rs"]
mod sigv4_chain;
