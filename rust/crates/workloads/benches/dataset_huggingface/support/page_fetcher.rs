// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Synthetic network pages and a distinct, initially empty revision cache.

use std::collections::HashMap;
use std::fmt::Write as _;

use aiperf_workloads::dataset::error::{DatasetError, Result};
use bytes::Bytes;

pub(crate) const DATASET: &str = "acme/chat-instruct";
pub(crate) const SUBSET: &str = "default";
pub(crate) const SPLIT: &str = "train";
const PAGE_ROWS: usize = 100;

/// One served `/rows` entry, as the Dataset Viewer serves it: the row itself
/// plus the viewer's own entry metadata, which the loader ignores.
fn push_entry(out: &mut String, index: usize) {
    let _ = write!(out, "{{\"row_idx\":{index},\"row\":");
    push_row(out, index);
    out.push_str(",\"truncated_cells\":[]}");
}

/// One chat row with a realistic message array.
fn push_row(out: &mut String, index: usize) {
    out.push_str(r#"{"id":"sample-"#);
    let _ = write!(out, "{index:04}");
    out.push_str(
        r#"","messages":[{"role":"system","content":"You are a careful assistant. Answer with enough detail to be useful, and never invent facts you were not given."},{"role":"user","content":"Question "#,
    );
    let _ = write!(out, "{index}");
    out.push_str(
        r#": explain how the request pipeline turns a dataset row into a scheduled request, and name the two stages that can reorder rows."},{"role":"assistant","content":"The row is decoded, validated, and composed into a request; the sampler and the arrival model can reorder rows."}],"#,
    );
    out.push_str(r#""category":"reasoning","token_count":"#);
    let _ = write!(out, "{}", 96 + index % 4);
    out.push('}');
}

/// The synthetic split's revision, so the calibration exercises the
/// revision-keyed page cache.
const BENCH_REVISION: &str = "bench-rev";

/// A bench-local fixture key. It mirrors the loader's key shape but omits the
/// endpoint digest, because the bench serves its own fixture map rather than a
/// real cache.
fn cache_key(total_rows: usize, offset: usize, length: usize) -> String {
    format!("hf-rows:{DATASET}:{BENCH_REVISION}:{SUBSET}:{SPLIT}:{total_rows}:{offset}:{length}")
}

/// The whole split, paged the way the loader requests it.
fn build_pages(total_rows: usize) -> HashMap<String, Bytes> {
    let mut pages = HashMap::new();
    let mut offset = 0;
    while offset < total_rows {
        let length = (total_rows - offset).min(PAGE_ROWS);
        let mut page = String::with_capacity(length * 720);
        let _ = write!(page, "{{\"num_rows_total\":{total_rows},\"rows\":[");
        for index in offset..offset + length {
            if index > offset {
                page.push(',');
            }
            push_entry(&mut page, index);
        }
        page.push_str("]}");
        pages.insert(cache_key(total_rows, offset, length), Bytes::from(page));
        offset += length;
    }
    pages
}

/// Serves the fixture pages by the loader's own cache key, and persists the
/// pages the loader accepts so the calibration exercises the cache-hit path.
pub(crate) struct PageFetcher {
    total_rows: usize,
    pages: HashMap<String, Bytes>,
    cache: std::sync::Mutex<HashMap<String, Bytes>>,
    network_requests: std::sync::atomic::AtomicUsize,
    cache_hits: std::sync::atomic::AtomicUsize,
    /// Simulated per-page round trip. Zero keeps the measurement on the
    /// loader's own decode, capture, and row construction.
    latency: std::time::Duration,
}

impl PageFetcher {
    pub(crate) fn new(total_rows: usize, latency: std::time::Duration) -> Self {
        Self {
            total_rows,
            pages: build_pages(total_rows),
            cache: std::sync::Mutex::new(HashMap::new()),
            network_requests: std::sync::atomic::AtomicUsize::new(0),
            cache_hits: std::sync::atomic::AtomicUsize::new(0),
            latency,
        }
    }

    pub(crate) fn counts(&self) -> (usize, usize) {
        use std::sync::atomic::Ordering;
        (
            self.network_requests.load(Ordering::SeqCst),
            self.cache_hits.load(Ordering::SeqCst),
        )
    }

    /// Model a round trip, then serve the page at `offset`/`length`.
    async fn serve(&self, offset: usize, length: usize) -> Result<Bytes> {
        self.network_requests
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if !self.latency.is_zero() {
            tokio::time::sleep(self.latency).await;
        }
        let key = cache_key(self.total_rows, offset, length);
        self.pages.get(&key).cloned().ok_or_else(|| {
            DatasetError::Validation(format!("calibration fixture has no page for {key}"))
        })
    }
}

/// The `(offset, length)` a fixture URL asks for.
fn url_page(url: &str) -> Result<(usize, usize)> {
    let parsed = url::Url::parse(url)
        .map_err(|error| DatasetError::Validation(format!("bad fixture URL: {error}")))?;
    let mut offset = None;
    let mut length = None;
    for (key, value) in parsed.query_pairs() {
        match key.as_ref() {
            "offset" => offset = value.parse::<usize>().ok(),
            "length" => length = value.parse::<usize>().ok(),
            _ => {}
        }
    }
    match (offset, length) {
        (Some(offset), Some(length)) => Ok((offset, length)),
        _ => Err(DatasetError::Validation(format!(
            "calibration request has no offset/length: {url}"
        ))),
    }
}

#[async_trait::async_trait]
impl aiperf_workloads::dataset::DatasetFetcher for PageFetcher {
    async fn fetch(
        &self,
        url: &str,
        _cache_key: &str,
        _bearer_token: Option<&str>,
    ) -> Result<Bytes> {
        let (offset, length) = url_page(url)?;
        self.serve(offset, length).await
    }

    async fn fetch_uncached(
        &self,
        url: &str,
        _bearer_token: Option<&str>,
        _max_response_body_bytes: Option<u64>,
    ) -> Result<Bytes> {
        let (offset, length) = url_page(url)?;
        self.serve(offset, length).await
    }

    async fn fetch_retrying_revisioned(
        &self,
        url: &str,
        cache_key: Option<&str>,
        _bearer_token: Option<&str>,
    ) -> Result<aiperf_workloads::dataset::fetch::FetchOutcome> {
        if let Some(key) = cache_key
            && let Some(bytes) = self
                .cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .get(key)
                .cloned()
        {
            self.cache_hits
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            return Ok(aiperf_workloads::dataset::fetch::FetchOutcome {
                bytes: Some(bytes),
                validator: None,
                version: None,
                revision: None,
                from_cache: true,
            });
        }
        let (offset, length) = url_page(url)?;
        Ok(aiperf_workloads::dataset::fetch::FetchOutcome {
            bytes: Some(self.serve(offset, length).await?),
            validator: None,
            version: None,
            revision: Some(BENCH_REVISION.to_owned()),
            from_cache: false,
        })
    }

    async fn persist_cache_entry(&self, cache_key: &str, bytes: &[u8]) -> Result<()> {
        self.cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(cache_key.to_owned(), Bytes::copy_from_slice(bytes));
        Ok(())
    }
}
