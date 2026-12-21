// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#[cfg(feature = "test-util")]
#[path = "integration/cache_only_asr_audio.rs"]
mod cache_only_asr_audio;
#[cfg(feature = "test-util")]
#[path = "support/cache_only_origin.rs"]
mod cache_only_origin;
#[cfg(feature = "test-util")]
#[path = "integration/cache_only_url.rs"]
mod cache_only_url;
#[cfg(feature = "test-util")]
#[path = "integration/media_sockets.rs"]
mod media_sockets;
#[cfg(feature = "test-util")]
#[path = "integration/native_http_fetch.rs"]
mod native_http_fetch;
#[cfg(feature = "test-util")]
#[path = "integration/netrc_acquisition.rs"]
mod netrc_acquisition;
#[cfg(feature = "test-util")]
#[path = "integration/runtime_build_progress.rs"]
mod runtime_build_progress;

#[path = "integration/context_roots.rs"]
mod context_roots;
#[path = "integration/context_roots_async.rs"]
mod context_roots_async;
#[path = "integration/context_roots_warmup.rs"]
mod context_roots_warmup;
#[path = "integration/memory_footprint.rs"]
mod memory_footprint;
#[path = "integration/parquet_source.rs"]
mod parquet_source;
#[path = "integration/prompt_identity.rs"]
mod prompt_identity;
#[path = "integration/proxy_fetch.rs"]
mod proxy_fetch;
#[path = "integration/remote_sniff.rs"]
mod remote_sniff;
#[path = "integration/reply_lineage.rs"]
mod reply_lineage;
#[path = "integration/row_origin_shared_path.rs"]
mod row_origin_shared_path;
#[path = "integration/sampler_default_divergence.rs"]
mod sampler_default_divergence;
