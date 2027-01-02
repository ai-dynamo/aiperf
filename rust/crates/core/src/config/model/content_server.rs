// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Typed content-server policy authored in the canonical benchmark configuration.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// The raw `cfg.content_server` policy.
///
/// The section is optional on the wire: an absent section means the run owns no
/// content server. When the section is present every field is materialized:
/// one snake_case spelling per member and explicit nulls, with authoring
/// spellings and defaults owned by the Config v2 decoder.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContentServerConfig {
    /// Whether the run-owned content server is enabled (default true).
    pub enabled: bool,
    /// Bind interface, loopback (`127.0.0.1`) by default; also the host
    /// embedded in generated media URLs, so a remote inference server needs a
    /// routable address here.
    pub host: String,
    /// Listener port (`1`–`65535`).
    pub port: u16,
    /// Existing media directory. Set: generated images/videos are published as
    /// files and requests carry HTTP URLs. Unset: media stays inline.
    #[serde(deserialize_with = "Option::deserialize")]
    pub content_dir: Option<PathBuf>,
    /// Recent completed transfers retained in memory (`100`–`1000000`).
    pub max_tracked_records: usize,
}

impl Default for ContentServerConfig {
    fn default() -> Self {
        Self {
            enabled: default_enabled(),
            host: default_host(),
            port: default_port(),
            content_dir: None,
            max_tracked_records: default_max_tracked_records(),
        }
    }
}

fn default_enabled() -> bool {
    true
}

fn default_host() -> String {
    "127.0.0.1".to_owned()
}

fn default_port() -> u16 {
    8090
}

fn default_max_tracked_records() -> usize {
    10000
}
