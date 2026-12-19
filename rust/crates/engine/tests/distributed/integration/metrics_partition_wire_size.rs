// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Terminal sketch partition sizing against the actual distributed DTO and serializer.

use aiperf_core::model::metrics::catalog::CATALOG;
use aiperf_core::model::metrics::ingest::RecordIngest;
use aiperf_core::model::metrics::storage::MetricsStorageMode;
use aiperf_core::model::metrics::window::Phase;
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_core::model::report::sketch::DEFAULT_COMPRESSION;
use aiperf_core::protocol::controller::join::{RunToken, TrustMode};
use aiperf_engine::distributed::admitted_session::{AdmittedSessionGuard, registration_binding};
use aiperf_engine::distributed::join::{
    BuildIdentity, CompatibilityDescriptor, JOIN_VERSION, JoinAuthority, JoinRequest, MemberId,
    RUN_PROTOCOL_VERSION,
    mac::{MAC_FRAME_HEADER_BYTES, MacFrame, MacPurpose},
};
use aiperf_engine::distributed::shard::ColumnStorePartition;
use aiperf_engine::distributed::transport::WorkerGroupStorePartitionShip;
use aiperf_results::metrics::store::ColumnStore;
use bytes::Bytes;
use velo::{InstanceId, PeerInfo, WorkerAddress};

// Guard application limit, not a claim about target-specific Velo framing.
const TOKEN_APPLICATION_CAP: usize = 16 * 1024 * 1024;

fn partition(
    compression: f64,
    tags: &[MetricTagId],
    phases: &[Phase],
    samples_per_key: usize,
) -> (WorkerGroupStorePartitionShip, usize) {
    let mut store = ColumnStore::with_storage_mode(MetricsStorageMode::Sketch { compression });
    for &phase in phases {
        // 5000 samples per key drives each digest through dozens of
        // buffer-full flushes (crick capacity 142 at the default delta=500),
        // so the digest shape is its steady state. The terminal `from_store`
        // below then flushes the pending tail into committed centroids
        // the wire carries the compact stable form. Instance +
        // aggregate keys duplicate each digest.
        for i in 0..samples_per_key {
            let row = store.push_record(&RecordIngest::minimal(0, 1, phase));
            for (j, &tag) in tags.iter().enumerate() {
                let value = ((i * 7919) % 5000) as f64 + j as f64 / 8.0;
                store.set_metric_f64(row, tag, value);
            }
            store.harvest_row_to_sketch(row, phase, Some(0));
            store.clear_rows();
        }
    }
    let keys = phases
        .iter()
        .map(|&phase| {
            CATALOG
                .iter()
                .filter(|entry| store.sketch().unwrap().tag(phase, entry.tag).is_some())
                .count()
                * 2
        })
        .sum();
    let mut flushed_reference = store.sketch().unwrap().clone();
    flushed_reference.compress();
    let message = WorkerGroupStorePartitionShip {
        worker_group_id: 7,
        partition: ColumnStorePartition::from_store(7, store),
    };
    // The terminal constructor flushes: the shipped partition's
    // sketch columns equal the manually compressed reference.
    assert_eq!(
        message.partition.store().sketch(),
        Some(&flushed_reference),
        "the terminal ship carries the flushed compact form"
    );
    (message, keys)
}

async fn actual_frame_sizes(payload: &[u8]) -> (Option<usize>, Option<usize>) {
    let controller_peer = PeerInfo::new(
        InstanceId::new_v4(),
        WorkerAddress::from_encoded(vec![1; 64]),
    );
    let worker_peer = PeerInfo::new(
        InstanceId::new_v4(),
        WorkerAddress::from_encoded(vec![2; 64]),
    );
    let mut sizes = [None; 2];
    for (index, trust) in [TrustMode::Token, TrustMode::Mac].into_iter().enumerate() {
        let controller = AdmittedSessionGuard::controller(trust, 8).unwrap();
        let worker = AdmittedSessionGuard::worker(trust, 7).unwrap();
        let descriptor = CompatibilityDescriptor {
            join_version: JOIN_VERSION,
            run_protocol_version: RUN_PROTOCOL_VERSION,
            build: BuildIdentity {
                source_tree: [1; 32],
                lockfile: [2; 32],
                features: [3; 32],
            },
            capabilities: 1,
            config_digest: [4; 32],
            credit_flow: false,
        };
        let request = JoinRequest::new(
            [1; 16],
            MemberId::WorkerGroup(7),
            trust,
            descriptor.clone(),
            registration_binding(&worker_peer, &controller_peer, None).unwrap(),
        )
        .unwrap();
        let (controller_keys, worker_keys) = match trust {
            TrustMode::Token => (None, None),
            TrustMode::Mac => {
                let token = RunToken::generate().unwrap();
                let authority =
                    JoinAuthority::new([1; 16], trust, token.clone(), descriptor).unwrap();
                let challenge = authority.mac_challenge(&request).unwrap();
                let (proof, worker_keys) = challenge.respond(&token, &request).unwrap();
                let (_, controller_keys) = authority
                    .authenticate_mac(request.clone(), &challenge, &proof)
                    .unwrap();
                (Some(controller_keys), Some(worker_keys))
            }
        };
        controller
            .prepare(
                request.member,
                request.session_id,
                worker_peer.clone(),
                controller_keys,
            )
            .unwrap()
            .commit();
        worker
            .prepare(
                request.member,
                request.session_id,
                controller_peer.clone(),
                worker_keys,
            )
            .unwrap()
            .commit();
        match worker
            .submit_worker(
                MacPurpose::StorePartition,
                Bytes::copy_from_slice(payload),
                |_, wire| async move { wire },
            )
            .await
        {
            Ok(wire) => {
                assert_eq!(wire.len(), payload.len() + worker.framing_overhead());
                if trust == TrustMode::Mac {
                    assert_eq!(MacFrame::decode(&wire).unwrap().encode(), wire.as_ref());
                }
                let opened = controller
                    .open_worker_response(
                        request.member,
                        MacPurpose::StorePartition,
                        &worker_peer,
                        wire.clone(),
                    )
                    .unwrap();
                assert_eq!(
                    opened.as_ref(),
                    payload,
                    "all partition fields must survive actual guard carriage"
                );
                let body_hash = blake3::hash(&opened);
                assert_eq!(body_hash, blake3::hash(payload));
                println!(
                    "mode={trust:?} raw_rmp_bytes={} actual_wire_bytes={} opened_body_blake3={body_hash}",
                    payload.len(),
                    wire.len()
                );
                sizes[index] = Some(wire.len());
            }
            Err(error) => {
                println!(
                    "mode={trust:?} actual_guard_rejected bytes={} purpose_limit={} error={error}",
                    payload.len(),
                    MacPurpose::StorePartition.max_payload_bytes()
                );
                assert!(matches!(
                    error,
                    aiperf_core::protocol::controller::join::JoinRejection::Limit
                ));
                assert!(
                    payload.len()
                        > if trust == TrustMode::Mac {
                            MacPurpose::StorePartition.max_payload_bytes()
                        } else {
                            TOKEN_APPLICATION_CAP
                        }
                );
            }
        }
    }
    (sizes[0], sizes[1])
}

#[tokio::test]
async fn terminal_partitions_measure_actual_token_and_mac_carriage() {
    assert_eq!(DEFAULT_COMPRESSION, 500.0);
    assert_eq!(MAC_FRAME_HEADER_BYTES, 42);
    let tags: Vec<_> = CATALOG.iter().map(|entry| entry.tag).collect();
    assert!(tags.len() >= 60);
    println!(
        "actual admitted StorePartition: token_application_cap={TOKEN_APPLICATION_CAP}; Velo framing excluded; token_raw; mac_header={MAC_FRAME_HEADER_BYTES}; guard rejection is a finding, not parity"
    );
    println!("case compression tags phases keys inner_bytes token_frame_bytes mac_frame_bytes");
    for (name, count, phases) in [
        ("sparse", 8, vec![Phase::Profiling]),
        ("dense60", 60, vec![Phase::Profiling]),
        (
            "dense60_two_phases",
            60,
            vec![Phase::Warmup, Phase::Profiling],
        ),
        (
            "catalog_stress",
            tags.len(),
            vec![Phase::Warmup, Phase::Profiling],
        ),
    ] {
        for compression in [100.0, DEFAULT_COMPRESSION] {
            let (message, keys) = partition(compression, &tags[..count], &phases, 5000);
            let inner = rmp_serde::to_vec(&message).unwrap();
            let decoded: WorkerGroupStorePartitionShip = rmp_serde::from_slice(&inner).unwrap();
            assert_eq!(rmp_serde::to_vec(&decoded).unwrap(), inner);
            let (token, mac) = actual_frame_sizes(&inner).await;
            assert_eq!(
                token,
                Some(inner.len()),
                "supported default token partition must fit"
            );
            assert!(token.unwrap() <= TOKEN_APPLICATION_CAP);
            assert_eq!(
                mac,
                Some(inner.len() + MAC_FRAME_HEADER_BYTES),
                "supported terminal partition must cross actual MAC guard"
            );
            println!(
                "{name} {compression} {count} {} {keys} {} {token:?} {mac:?}",
                phases.len(),
                inner.len()
            );
            if compression == DEFAULT_COMPRESSION && name == "dense60_two_phases" {
                let (larger, larger_keys) = partition(compression, &tags[..count], &phases, 50_000);
                assert_eq!(larger_keys, keys);
                let larger_inner = rmp_serde::to_vec(&larger).unwrap();
                let (larger_token, larger_mac) = actual_frame_sizes(&larger_inner).await;
                assert_eq!(larger_token, Some(larger_inner.len()));
                assert_eq!(
                    larger_mac,
                    Some(larger_inner.len() + MAC_FRAME_HEADER_BYTES)
                );
                println!(
                    "dense60_two_phases samples_per_key=50000 inner={} token={larger_token:?} mac={larger_mac:?} size_ratio_vs_5000={:.6}",
                    larger_inner.len(),
                    larger_inner.len() as f64 / inner.len() as f64
                );
                assert!(larger_inner.len() <= inner.len() * 2);
                assert!(inner.len() <= larger_inner.len() * 2);
            }
        }
    }
    let (max_compression, _) = partition(
        10_000.0,
        &tags[..60],
        &[Phase::Warmup, Phase::Profiling],
        5000,
    );
    let inner = rmp_serde::to_vec(&max_compression).unwrap();
    let (token, mac) = actual_frame_sizes(&inner).await;
    println!(
        "dense60_two_phases compression=10000 inner={} token={token:?} mac={mac:?}",
        inner.len()
    );
    // Measured raw or MAC sizes, not a synthetic envelope: the assertions
    // below are the only sizing facts this test claims.
    let raw = vec![0x5a; 1024 * 1024 + 1];
    let (token, mac) = actual_frame_sizes(&raw).await;
    assert_eq!(token, Some(raw.len()));
    assert_eq!(
        mac,
        Some(raw.len() + MAC_FRAME_HEADER_BYTES),
        "terminal MAC purpose must not retain the ordinary 1MiB ceiling"
    );
}
