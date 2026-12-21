// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic Viewer/artifact fixture for downstream acquisition consumers.

use std::sync::{Arc, Mutex};

use aiperf_workloads::dataset::error::{DatasetError, Result};
use bytes::Bytes;

#[derive(Default)]
pub(crate) struct RouteFetcher {
    requested: Mutex<Vec<String>>,
}

impl RouteFetcher {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub(crate) fn requested(&self) -> Vec<String> {
        self.requested.lock().unwrap().clone()
    }
}

#[async_trait::async_trait]
impl aiperf_workloads::dataset::DatasetFetcher for RouteFetcher {
    async fn fetch(&self, url: &str, _key: &str, _token: Option<&str>) -> Result<Bytes> {
        self.requested.lock().unwrap().push(url.to_owned());
        if url.contains("/api/datasets/") {
            Ok(Bytes::from_static(
                br#"{"sha":"0123456789abcdef0123456789abcdef01234567","siblings":[{"rfilename":"data/train.jsonl"}]}"#,
            ))
        } else if url.contains("/rows") {
            Ok(Bytes::from_static(
                br#"{"num_rows_total":1,"rows":[{"row":{"text":"viewer row"}}]}"#,
            ))
        } else if url.ends_with("data/train.jsonl") {
            Ok(Bytes::from_static(b"{\"text\":\"artifact row\"}\n"))
        } else {
            Err(DatasetError::Validation(
                "unexpected route fixture URL".into(),
            ))
        }
    }

    async fn fetch_uncached(
        &self,
        url: &str,
        token: Option<&str>,
        _max_response_body_bytes: Option<u64>,
    ) -> Result<Bytes> {
        self.fetch(url, "", token).await
    }
}
