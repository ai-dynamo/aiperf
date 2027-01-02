// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#[path = "vllm_protocol/descriptor_provenance.rs"]
mod descriptor_provenance;
#[path = "vllm_protocol/protocol.rs"]
mod protocol;
