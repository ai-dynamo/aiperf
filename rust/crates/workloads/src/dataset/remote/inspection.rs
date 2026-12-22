// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Remote file-dataset inspection of admitted benchmark runs.

use aiperf_core::config::model::run::BenchmarkRun;
use anyhow::Result;

use super::refs::{RemoteRef, is_remote_ref};

/// Read remote file-dataset references from the exact typed run.
///
/// The controller envelope is decoded through its real versioned consumer;
/// direct manifests instead carry a strict bare [`BenchmarkRun`]. No wrapper
/// field path is guessed, so a valid remote dataset cannot disappear into a
/// false `Skip` result or a missing JobSet startup contract.
pub fn remote_dataset_references_from_run_config(bytes: &[u8]) -> Result<Vec<RemoteRef>> {
    let run = match aiperf_core::protocol::controller::decode_controller_projection(bytes) {
        Ok(projection) => projection.inspection_run().clone(),
        Err(_) => serde_json::from_slice::<BenchmarkRun>(bytes)
            .map_err(|_| anyhow::anyhow!("invalid controller run or bare BenchmarkRun"))?,
    };
    remote_dataset_references_for_run(&run)
}

/// Read every remote file dataset in canonical typed-list order.
pub fn remote_dataset_references_for_run(run: &BenchmarkRun) -> Result<Vec<RemoteRef>> {
    let mut references = Vec::new();
    for dataset in run.cfg.datasets.as_deref().unwrap_or_default() {
        let aiperf_core::config::model::dataset::Dataset::File(file) = dataset else {
            continue;
        };
        let Some(path) = file.path.as_deref() else {
            continue;
        };
        if is_remote_ref(path) {
            references
                .push(RemoteRef::parse(path).map_err(|error| anyhow::anyhow!(error.to_string()))?);
        }
    }
    Ok(references)
}

#[cfg(test)]
mod tests {
    use aiperf_core::config::model::endpoint::Endpoint;

    use super::*;

    fn run() -> BenchmarkRun {
        BenchmarkRun {
            benchmark_id: "credential-boundary".into(),
            artifact_dir: "/tmp/artifacts".into(),
            cfg: aiperf_core::config::model::BenchmarkConfig {
                endpoint: Some(Endpoint::materialized(
                    "chat",
                    vec!["http://llm.test:8000".to_owned()],
                )),
                ..Default::default()
            },
            cli_command: None,
            label: String::new(),
            random_seed: Some(42),
            planned_replay_traces: Default::default(),
            authored_corpus_bounds: None,
            sweep_id: None,
            trial: 0,
            variation: None,
            variables: Default::default(),
        }
    }

    #[test]
    fn remote_dataset_references_decode_bare_and_real_controller_projection() {
        let mut authored = run();
        authored.cfg.datasets = Some(vec![
            serde_json::from_value(serde_json::json!({
                "type": "file", "format": "mooncake_trace", "sampling": "sequential",
                "path": "/tmp/local.jsonl", "options": {}
            }))
            .expect("local file dataset"),
            serde_json::from_value(serde_json::json!({
                "type": "file", "format": "mooncake_trace", "sampling": "sequential",
                "path": "https://bucket.test/data?X-Amz-Signature=projection-canary",
                "options": {}
            }))
            .expect("remote file dataset"),
        ]);
        let bare = serde_json::to_vec(&authored).expect("bare run");
        let bare_references = remote_dataset_references_from_run_config(&bare).expect("bare refs");
        assert_eq!(bare_references.len(), 1);
        assert!(!bare_references[0].display().contains("projection-canary"));

        authored.cfg.endpoint.as_mut().unwrap().api_key = Some("endpoint-canary".to_owned());
        let (projection, literal) =
            aiperf_core::protocol::controller::join::projection::SecretFreeRun::extract_platform(
                &authored,
            )
            .expect("project remote dataset");
        let worker_slots = literal.without_dataset_credentials();
        let worker_json = String::from_utf8(worker_slots.encode_private().unwrap()).unwrap();
        assert!(!worker_json.contains("projection-canary"));
        assert!(!worker_json.contains("/cfg/datasets/1/path"));
        assert!(worker_json.contains("endpoint-canary"));
        let controller_json = String::from_utf8(literal.encode_private().unwrap()).unwrap();
        assert!(controller_json.contains("projection-canary"));
        let encoded = aiperf_core::protocol::controller::encode_controller_projection(&projection)
            .expect("controller envelope");
        let projected =
            remote_dataset_references_from_run_config(encoded.as_bytes()).expect("projection refs");
        assert_eq!(projected.len(), 1);
        assert_eq!(projected[0].canonical(), bare_references[0].canonical());
        assert!(!encoded.contains("projection-canary"));

        let mut dataset_only =
            aiperf_core::protocol::controller::join::projection::LocalSecretSlots::default();
        for slot in projection.secret_slots().iter().filter(|slot| {
            slot.path().starts_with("/cfg/datasets/") && slot.path().ends_with("/path")
        }) {
            dataset_only
                .insert(
                    slot,
                    "https://bucket.test/data?X-Amz-Signature=projection-canary".to_owned(),
                )
                .expect("dataset-only slot");
        }
        projection
            .validate_dataset_restoration(&dataset_only)
            .expect("dataset-only validation does not inspect endpoint slots");
        assert!(
            projection.restore(&dataset_only).is_err(),
            "the full projection still fails for its missing endpoint slot"
        );
    }
}
