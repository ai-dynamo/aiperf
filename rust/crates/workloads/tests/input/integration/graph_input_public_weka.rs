// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Public URL and inline WEKA input parity over a genuine HTTP download.

use aiperf_core::model::graph::model::{GraphRecord, LlmNode};
use aiperf_core::segment_store::{
    program::PromptItem,
    segment::{ContentMetadata, SegmentStore},
};
use aiperf_core::tokenizers::TiktokenTokenizer;
use serde_json::{Value, json, value::RawValue};
use {
    aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver,
    aiperf_workloads::input::graph_input::GraphInputAdapterResolver,
    aiperf_workloads::input::graph_input::GraphInputContext,
};

fn prompt_messages<'a>(
    graph: &GraphRecord,
    node: &LlmNode,
    store: &'a dyn SegmentStore,
) -> Vec<(&'a [u8], &'a [u32])> {
    let mut current = Some(node.program);
    let mut chain = Vec::new();
    while let Some(id) = current {
        chain.push(id);
        current = graph.programs.node(id).unwrap().prefix;
    }
    chain
        .into_iter()
        .rev()
        .flat_map(|id| {
            graph
                .programs
                .own_items(id)
                .unwrap()
                .iter()
                .map(|item| match item {
                    PromptItem::Seg(view) => {
                        let token_ids = store
                            .handles()
                            .find_map(|handle| {
                                let node = store.node(handle)?;
                                match node.metadata {
                                    ContentMetadata::Message { token_ids, .. }
                                        if node.bytes == Some(*view) =>
                                    {
                                        Some(token_ids)
                                    }
                                    _ => None,
                                }
                            })
                            .expect("fixture view must retain authoritative message metadata");
                        (store.bytes(*view).unwrap(), token_ids)
                    }
                    _ => panic!("fixture must contain only static message views"),
                })
        })
        .collect()
}

fn raw(value: Value) -> Box<RawValue> {
    serde_json::value::to_raw_value(&value).unwrap()
}

#[tokio::test]
async fn weka_file_and_public_adapters_preserve_declared_block_size() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    // The adapter constructs the default fetcher, whose cache directory and
    // BLAKE3 URL key are owned by dataset::fetch. Remove only this unique
    // fixture's entry and its checksummed sidecar, including on assertion
    // failure, not the shared cache.
    struct FixtureCacheEntry(std::path::PathBuf);
    impl Drop for FixtureCacheEntry {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
            let _ = std::fs::remove_file(self.0.with_extension("json"));
        }
    }

    for block_size in [16, 128] {
        let trace = json!({
            "id": "declared-size", "models": ["m"],
            "block_size": block_size, "hash_id_scope": "global",
            "requests": [
                {"t": 0, "type": "n", "model": "m", "in": 4 * block_size,
                 "out": block_size, "hash_ids": [1, 2, 3, 4]},
                {"t": 1, "type": "n", "model": "m", "in": 6 * block_size,
                 "out": block_size, "hash_ids": [1, 2, 3, 4, 5, 6]},
                {"t": 2, "type": "n", "model": "m", "in": 8 * block_size,
                 "out": block_size, "hash_ids": [1, 2, 3, 4, 5, 6, 7, 8]}
            ]
        });
        // Exercise the public URL source without downloading an HF corpus.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        // URL downloads are cached persistently: an ephemeral port alone
        // is not unique across test invocations. Keep the random path alive
        // for this iteration and never reuse an earlier fixture's cache key.
        let unique_path = tempfile::tempdir().unwrap();
        let url = format!(
            "http://{}/{}/trace.jsonl",
            listener.local_addr().unwrap(),
            unique_path.path().file_name().unwrap().to_str().unwrap()
        );
        let cache_entry = FixtureCacheEntry(
            aiperf_workloads::dataset::fetch::dataset_cache_dir_override()
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| std::path::PathBuf::from(".cache/aiperf/datasets-rust"))
                .join(blake3::hash(url.as_bytes()).to_hex().as_str()),
        );
        let body = format!("{trace}\n");
        let server = tokio::spawn(async move {
            tokio::time::timeout(std::time::Duration::from_secs(30), async move {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut request = Vec::new();
                while !request.ends_with(b"\r\n\r\n") {
                    let mut byte = [0_u8; 1];
                    socket.read_exact(&mut byte).await.unwrap();
                    request.push(byte[0]);
                    assert!(request.len() < 16 * 1024, "bounded fixture request headers");
                }
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                socket.write_all(response.as_bytes()).await.unwrap();
            })
            .await
            .expect("fixture server must finish within 30 seconds");
        });
        let inputs = [
            raw(json!({"type": "file", "format": "weka_trace",
                       "sampling": "sequential", "records": [trace]})),
            raw(
                json!({"type": "public", "name": "semianalysis_cc_traces_weka",
                       "format": "weka_trace", "sampling": "sequential",
                       "source": {"type": "url", "url": url}}),
            ),
        ];
        let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
        let tokenizer = TiktokenTokenizer::builtin();
        let mut messages_by_route = Vec::new();
        let mut sources_by_route = Vec::new();
        for input in inputs {
            let recorder =
                aiperf_workloads::dataset::dataset_timing::DatasetLoadTimingRecorder::real();
            let context = GraphInputContext {
                tokenizer: &tokenizer,
                run_random_seed: Some(42),
                load_timing: Some(&recorder),
            };
            let prepared = tokio::time::timeout(
                std::time::Duration::from_secs(30),
                resolver.load(&input, &context),
            )
            .await
            .expect("fixture adapter must finish within 30 seconds")
            .expect("file/public WEKA declared-size fixture");
            sources_by_route.push(
                recorder
                    .finish()
                    .source
                    .expect("a graph load names its source"),
            );
            let graph = &prepared.bundle.programs[0].profiling.graph;
            let messages: Vec<Vec<_>> = (0..3)
                .map(|turn| {
                    prompt_messages(
                        graph,
                        graph.nodes[&format!("declared-size:{turn}")]
                            .as_llm()
                            .unwrap(),
                        prepared.bundle.segments.as_ref(),
                    )
                    .into_iter()
                    .map(|(wire, token_ids)| (wire.to_vec(), token_ids.len()))
                    .collect()
                })
                .collect();
            for (prompt, blocks) in messages.iter().zip([4, 6, 8]) {
                assert_eq!(
                    prompt.iter().map(|(_, len)| len).sum::<usize>(),
                    blocks * block_size
                );
            }
            for (pair, blocks) in messages.windows(2).zip([4, 6]) {
                assert!(
                    pair[1].starts_with(&pair[0]),
                    "shared raw messages must be identical"
                );
                assert_eq!(
                    pair[0].iter().map(|(_, len)| len).sum::<usize>(),
                    blocks * block_size
                );
            }
            messages_by_route.push(messages);
        }
        assert_eq!(messages_by_route[0], messages_by_route[1]);
        // A graph load names the input it read. The file route here authored
        // inline records, so it must not be reported as a local `file`; the
        // public route names its catalog entry and claims neither a local path
        // nor bytes this instrument never saw.
        assert_eq!(sources_by_route[0].kind, "records");
        assert_eq!(sources_by_route[0].path, None);
        assert_eq!(
            sources_by_route[0].content.digest_status,
            aiperf_workloads::dataset::dataset_timing::LoadContentIdentity::RECORDS_NOT_DIGESTED
        );
        assert_eq!(sources_by_route[1].kind, "public");
        assert_eq!(
            sources_by_route[1].name.as_deref(),
            Some("semianalysis_cc_traces_weka")
        );
        assert_eq!(sources_by_route[1].path, None);
        assert_eq!(sources_by_route[1].content.bytes, None);
        assert_eq!(
            sources_by_route[1].content.digest_status,
            aiperf_workloads::dataset::dataset_timing::LoadContentIdentity::PUBLIC_NOT_OBSERVED
        );
        server.await.unwrap();
        std::fs::remove_file(&cache_entry.0).expect("remove this fixture's cached download");
    }
}
