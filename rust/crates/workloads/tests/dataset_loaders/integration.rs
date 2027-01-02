// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#[path = "integration/hash_block_word_starts.rs"]
mod hash_block_word_starts;
#[path = "integration/parquet_local.rs"]
mod parquet_local;
#[path = "integration/plain_only_reader.rs"]
mod plain_only_reader;
#[path = "integration/random_pool_fanout.rs"]
mod random_pool_fanout;
#[path = "integration/row_cap_source_read.rs"]
mod row_cap_source_read;
#[path = "integration/sagemaker_capture_decode.rs"]
mod sagemaker_capture_decode;
#[path = "integration/streamed_rows_wire.rs"]
mod streamed_rows_wire;
#[path = "integration/synthetic_composer_streams.rs"]
mod synthetic_composer_streams;
