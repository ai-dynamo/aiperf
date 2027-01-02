// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#[cfg(feature = "streaming-s3")]
#[path = "integration/streaming_aws_client.rs"]
mod streaming_aws_client;
#[path = "integration/streaming_declarations.rs"]
mod streaming_declarations;
#[path = "integration/streaming_feature_inventory.rs"]
mod streaming_feature_inventory;
#[path = "integration/streaming_hf_credentials.rs"]
mod streaming_hf_credentials;
#[path = "integration/streaming_local_source.rs"]
mod streaming_local_source;
#[cfg(feature = "streaming-s3")]
#[path = "integration/streaming_s3_source.rs"]
mod streaming_s3_source;
