// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#[path = "integration/streaming_dynamo_format.rs"]
mod streaming_dynamo_format;
#[path = "integration/streaming_format_declarations.rs"]
mod streaming_format_declarations;
#[path = "integration/streaming_snapshot_capture.rs"]
mod streaming_snapshot_capture;
