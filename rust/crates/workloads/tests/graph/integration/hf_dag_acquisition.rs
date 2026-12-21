// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HF acquisition must keep downstream DAG validation on both source routes.

use std::sync::{Arc, Mutex};

use aiperf_workloads::dataset::error::{DatasetError, Result};
use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig};
use aiperf_workloads::graph::dag_source::load_dag_jsonl_program;
use bytes::Bytes;

const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

struct DagFetcher {
    document: &'static str,
    requested: Mutex<Vec<String>>,
}

#[async_trait::async_trait]
impl aiperf_workloads::dataset::DatasetFetcher for DagFetcher {
    async fn fetch(&self, url: &str, _key: &str, _token: Option<&str>) -> Result<Bytes> {
        self.requested.lock().unwrap().push(url.to_owned());
        if url.contains("/api/datasets/") {
            Ok(Bytes::from(
                serde_json::json!({"sha": COMMIT, "siblings": [{"rfilename": "data/train.jsonl"}]})
                    .to_string(),
            ))
        } else if url.contains("/rows") {
            Ok(Bytes::from(format!(
                "{{\"num_rows_total\":1,\"rows\":[{{\"row\":{}}}]}}",
                self.document
            )))
        } else if url.ends_with("data/train.jsonl") {
            Ok(Bytes::from_static(self.document.as_bytes()))
        } else {
            Err(DatasetError::Validation("unexpected fixture URL".into()))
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

#[tokio::test]
async fn hf_viewer_and_artifact_documents_reach_strict_dag_validation() {
    for pinned in [false, true] {
        for (document, accepted) in [
            (
                r#"{"session_id":"root","turns":[{"messages":[{"role":"user","content":"q"}]}]}"#,
                true,
            ),
            (r#"{"session_id":"root","turns":[{"messages":42}]}"#, false),
        ] {
            let fetcher = Arc::new(DagFetcher {
                document,
                requested: Mutex::new(Vec::new()),
            });
            let mut config = LoadConfig::new(DatasetSource::HuggingFace {
                dataset: "org/ds".into(),
                config: "default".into(),
                split: "train".into(),
                max_rows: None,
                revision: pinned.then(|| COMMIT.into()),
            });
            config.fetcher = fetcher.clone();
            let result = load_dag_jsonl_program(&config).await;
            assert_eq!(result.is_ok(), accepted, "pinned={pinned}: {result:?}");
            if let Ok(program) = result {
                assert_eq!(program.conversations.len(), 1);
                assert_eq!(program.conversations[0].session_id, "root");
                assert_eq!(program.conversations[0].turns.len(), 1);
            }
            let requested = fetcher.requested.lock().unwrap();
            assert!(requested.iter().any(|url| url.contains(if pinned {
                "/api/datasets/"
            } else {
                "/rows"
            })));
            assert!(!pinned || requested.iter().all(|url| !url.contains("/rows")));
        }
    }
}
