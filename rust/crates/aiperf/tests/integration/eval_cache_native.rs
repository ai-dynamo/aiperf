// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native zero-network offline and resume binding controls.

use crate::isolation;
use aiperf::eval::run_probe::*;

#[cfg(unix)]
#[test]
fn offline_binder_recovers_recorded_cache_without_hub_requests() {
    if isolation::ran_in_child(
        concat!(
            module_path!(),
            "::offline_binder_recovers_recorded_cache_without_hub_requests"
        ),
        &[],
    ) {
        return;
    }
    use aiperf_eval::model::wire::dataset::{
        DatasetProvenance, DatasetRelease, DatasetReleaseMember, DatasetTaskSource,
    };
    use aiperf_eval::model::wire::import::HarborDatasetSourceLimits;
    use aiperf_eval::source::cache::CacheOptions;
    use aiperf_eval::source::hub::{
        HubClient, HubError,
        config::{HubConfig, Service},
        transport::{HubRequest, HubResponse, HubTransport},
    };
    use sha2::{Digest, Sha256};
    use std::{
        collections::{BTreeMap, VecDeque},
        io::Write,
        net::TcpListener,
        sync::{
            Arc, Mutex,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        },
        time::Duration,
    };

    struct NetworkGuard {
        stop: Arc<AtomicBool>,
        worker: Option<std::thread::JoinHandle<()>>,
    }
    impl Drop for NetworkGuard {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            if let Some(worker) = self.worker.take() {
                let _ = worker.join();
            }
        }
    }
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let service = format!("http://{}/", listener.local_addr().unwrap());
    let requests = Arc::new(AtomicUsize::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let worker_requests = requests.clone();
    let worker_stop = stop.clone();
    let _network = NetworkGuard {
        stop,
        worker: Some(std::thread::spawn(move || {
            while !worker_stop.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut connection, _)) => {
                        worker_requests.fetch_add(1, Ordering::SeqCst);
                        connection
                            .set_write_timeout(Some(Duration::from_secs(1)))
                            .unwrap();
                        let _ = connection.write_all(b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(error) => panic!("Hub request listener: {error}"),
                }
            }
        })),
    };
    struct Fake(Mutex<VecDeque<HubResponse>>);
    impl HubTransport for &Fake {
        fn send(&self, _: HubRequest) -> Result<HubResponse, HubError> {
            Ok(self
                .0
                .lock()
                .unwrap()
                .pop_front()
                .expect("unexpected warmup request"))
        }
    }
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures/harbor_samples/swe-style/known-good");
    let files: BTreeMap<_, _> = [
        "task.toml",
        "instruction.md",
        "environment/Dockerfile",
        "environment/buggy.txt",
        "environment/case.txt",
        "solution/gold.txt",
        "tests/test.sh",
    ]
    .into_iter()
    .map(|path| (path, std::fs::read(fixture.join(path)).unwrap()))
    .collect();
    let mut digest = Sha256::new();
    let mut archive = tar::Builder::new(flate2::write::GzEncoder::new(
        Vec::new(),
        flate2::Compression::default(),
    ));
    for (path, bytes) in files {
        digest.update(path.as_bytes());
        digest.update([0]);
        digest.update(format!("{:x}", Sha256::digest(&bytes)).as_bytes());
        digest.update(b"\n");
        let mut header = tar::Header::new_gnu();
        header.set_size(bytes.len() as u64);
        header.set_mode(0o755);
        header.set_cksum();
        archive
            .append_data(&mut header, path, bytes.as_slice())
            .unwrap();
    }
    let hash = format!("{:x}", digest.finalize());
    let archive = archive.into_inner().unwrap().finish().unwrap();
    let fake = Fake(Mutex::new(VecDeque::from([
        HubResponse {
            status: 200,
            body: serde_json::to_vec(&serde_json::json!({
                "id": "task", "archive_path": "example/task/hash/dist.tar.gz", "content_hash": hash,
            }))
            .unwrap(),
            retry_after: None,
            location: None,
            upload_offset: None,
        },
        HubResponse {
            status: 200,
            body: archive,
            retry_after: None,
            location: None,
            upload_offset: None,
        },
    ])));
    let mut hub_config = HubConfig::anonymous().unwrap();
    hub_config.packages =
        Service::new(&service, hub_config.packages.publishable_key.clone()).unwrap();
    let hub = HubClient::with_transport(hub_config, &fake);
    let release = DatasetRelease::new(
        "example/suite".into(),
        format!("sha256:{}", "e".repeat(64)),
        DatasetProvenance::Package {
            service,
            content_hash: "e".repeat(64),
            revision: Some(1),
        },
        ["unused", "first", "unused-middle", "last"]
            .into_iter()
            .enumerate()
            .map(|(ordinal, name)| DatasetReleaseMember {
                ordinal: ordinal as u32,
                name: name.into(),
                root_filter_name: None,
                source: DatasetTaskSource::Package {
                    name: "example/shared".into(),
                    content_hash: hash.clone(),
                },
            })
            .collect(),
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    let selection = release.select_ordinals(&[1, 3], None).unwrap();
    let original = tempfile::tempdir().unwrap();
    let options = CacheOptions {
        root: original.path().join("recorded-cache"),
        offline: false,
        allow_full_tree: false,
    };
    assert_ne!(options.root, CacheOptions::from_env().unwrap().root);
    let prepared = aiperf_eval::source::selected::acquire(
        &hub,
        release,
        selection,
        &options,
        HarborDatasetSourceLimits {
            bytes: 1024 * 1024,
            entries: 100,
        },
        &std::collections::HashMap::new(),
        None,
    )
    .unwrap();
    assert!(fake.0.lock().unwrap().is_empty());
    let job = tempfile::tempdir().unwrap();
    std::fs::write(
        job.path().join("dataset.lock.json"),
        prepared.lock.to_json_bytes().unwrap(),
    )
    .unwrap();
    let mut config: serde_json::Value =
        serde_yaml::from_str(include_str!("../goldens/eval_harbor_style/native.yaml")).unwrap();
    config["dataset"]["fetch"] = serde_json::json!(false);
    config["dataset"]["tasks"] = serde_json::json!(["first", "last"]);
    config["sandbox"]["image_ledger"] = serde_json::json!(
        options
            .root
            .join("images")
            .join(prepared.lock.digest_sha256())
            .join("as-published-v1.jsonl")
    );
    let config = serde_json::from_value(config).unwrap();
    let acquired = acquire_harbor_members(&config, job.path(), None).unwrap();
    match acquired.v2_parts() {
        Some((lock, members)) => {
            assert_eq!(members.len(), 2);
            for (index, ordinal) in [1, 3].into_iter().enumerate() {
                let receipt = lock.member(ordinal).unwrap();
                let expected = aiperf_eval::execution::task::source_identity::TaskSourceIdentity {
                    name: receipt.name.clone(),
                    ordinal,
                    dataset_name: lock.release().name().to_owned(),
                    lock_sha256: lock.digest_sha256().to_owned(),
                    selection_sha256: lock.selection().digest_sha256().to_owned(),
                    harbor_sha256: receipt.harbor_sha256.clone(),
                    source_digest: receipt.source_digest.clone(),
                    normalized_package_digest: receipt.normalized_package_digest.clone(),
                };
                assert_eq!(members[index].source, &expected);
                assert_eq!(members[index].imported, &prepared.tasks[index]);
                assert!(
                    members[index]
                        .source
                        .matches_imported(members[index].imported)
                );
            }
        }
        _ => panic!("original V2 source context was lost"),
    }
    assert_eq!(requests.load(Ordering::SeqCst), 0);
    let cached = std::fs::read_dir(&options.root)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.to_string_lossy().ends_with(".tar.gz"))
        .unwrap();
    std::fs::remove_file(cached).unwrap();
    std::fs::write(
        job.path().join("dataset.lock.json"),
        b"replaced after acquisition",
    )
    .unwrap();
    let bound = bind_harbor_acquired(&config, job.path(), acquired, None).unwrap();
    assert_eq!(bound.len(), 2);
    assert_eq!(
        bound
            .iter()
            .map(|task| task.manifest.name.as_str())
            .collect::<Vec<_>>(),
        ["first", "last"]
    );
    assert_eq!(
        bound
            .iter()
            .map(|task| task.manifest.ordinal)
            .collect::<Vec<_>>(),
        [1, 3]
    );
    for task in &bound {
        assert_eq!(task.manifest.lock_sha256, prepared.lock.digest_sha256());
        assert_eq!(
            task.inputs.instruction,
            std::fs::read_to_string(fixture.join("instruction.md")).unwrap()
        );
    }
    assert_eq!(requests.load(Ordering::SeqCst), 0);
    std::fs::write(
        job.path().join("dataset.lock.json"),
        prepared.lock.to_json_bytes().unwrap(),
    )
    .unwrap();
    let error = bind_harbor_members(&config, job.path(), None, None).unwrap_err();
    assert!(format!("{error:#}").contains("restore the recorded cache"));
    assert_eq!(requests.load(Ordering::SeqCst), 0);
}

#[cfg(unix)]
#[test]
fn resume_bind_restores_offline_posture_and_defers_lazy_workdirs() {
    if isolation::ran_in_child(
        concat!(
            module_path!(),
            "::resume_bind_restores_offline_posture_and_defers_lazy_workdirs"
        ),
        &[],
    ) {
        return;
    }
    use aiperf_eval::model::wire::dataset::{
        DatasetProvenance, DatasetRelease, DatasetReleaseMember, DatasetTaskSource,
    };
    use aiperf_eval::model::wire::import::HarborDatasetSourceLimits;
    use aiperf_eval::source::cache::CacheOptions;
    use aiperf_eval::source::hub::{
        HubClient, HubError,
        config::{HubConfig, Service},
        transport::{HubRequest, HubResponse, HubTransport},
    };
    use sha2::{Digest, Sha256};
    use std::{
        collections::{BTreeMap, VecDeque},
        io::Write,
        net::TcpListener,
        sync::{
            Arc, Mutex,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        },
        time::Duration,
    };

    struct NetworkGuard {
        stop: Arc<AtomicBool>,
        worker: Option<std::thread::JoinHandle<()>>,
    }
    impl Drop for NetworkGuard {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            if let Some(worker) = self.worker.take() {
                let _ = worker.join();
            }
        }
    }
    struct Fake(Mutex<VecDeque<HubResponse>>);
    impl HubTransport for &Fake {
        fn send(&self, _: HubRequest) -> Result<HubResponse, HubError> {
            Ok(self
                .0
                .lock()
                .unwrap()
                .pop_front()
                .expect("unexpected warmup request"))
        }
    }
    // A package whose task.toml authors no workdir: the bound member's
    // image-default workdir is deferrable, so a lazy resume must leave it
    // pending instead of building or pulling the image up front.
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures/harbor_samples/swe-style/known-good");
    let task_toml = std::fs::read_to_string(fixture.join("task.toml"))
        .unwrap()
        .lines()
        .filter(|line| !line.starts_with("workdir"))
        .collect::<Vec<_>>()
        .join("\n");
    let files: BTreeMap<_, _> = [
        ("task.toml", task_toml.into_bytes()),
        (
            "instruction.md",
            std::fs::read(fixture.join("instruction.md")).unwrap(),
        ),
        (
            "environment/Dockerfile",
            std::fs::read(fixture.join("environment/Dockerfile")).unwrap(),
        ),
        (
            "environment/buggy.txt",
            std::fs::read(fixture.join("environment/buggy.txt")).unwrap(),
        ),
        (
            "environment/case.txt",
            std::fs::read(fixture.join("environment/case.txt")).unwrap(),
        ),
        (
            "solution/gold.txt",
            std::fs::read(fixture.join("solution/gold.txt")).unwrap(),
        ),
        (
            "tests/test.sh",
            std::fs::read(fixture.join("tests/test.sh")).unwrap(),
        ),
    ]
    .into_iter()
    .collect();
    let mut digest = Sha256::new();
    let mut archive = tar::Builder::new(flate2::write::GzEncoder::new(
        Vec::new(),
        flate2::Compression::default(),
    ));
    for (path, bytes) in files {
        digest.update(path.as_bytes());
        digest.update([0]);
        digest.update(format!("{:x}", Sha256::digest(&bytes)).as_bytes());
        digest.update(b"\n");
        let mut header = tar::Header::new_gnu();
        header.set_size(bytes.len() as u64);
        header.set_mode(0o755);
        header.set_cksum();
        archive
            .append_data(&mut header, path, bytes.as_slice())
            .unwrap();
    }
    let hash = format!("{:x}", digest.finalize());
    let archive = archive.into_inner().unwrap().finish().unwrap();

    // The shortcut's `--offline` run records `sandbox.offline_images:
    // true` explicitly. Resume must restore the image posture from that
    // record alone: `dataset.fetch` is the source-acquisition policy and
    // defaults to false, so an ordinary document that never authored the
    // field (fetch false or true) resumes online, while the explicit
    // record keeps the resumed run offline regardless of fetch.
    for (fetch, recorded_offline, expect_offline) in [
        (false, None, false),
        (true, None, false),
        (false, Some(true), true),
        (true, Some(true), true),
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let service = format!("http://{}/", listener.local_addr().unwrap());
        let requests = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let worker_requests = requests.clone();
        let worker_stop = stop.clone();
        let _network = NetworkGuard {
            stop,
            worker: Some(std::thread::spawn(move || {
                while !worker_stop.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((mut connection, _)) => {
                            worker_requests.fetch_add(1, Ordering::SeqCst);
                            connection
                                .set_write_timeout(Some(Duration::from_secs(1)))
                                .unwrap();
                            let _ = connection.write_all(b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(5));
                        }
                        Err(error) => panic!("Hub request listener: {error}"),
                    }
                }
            })),
        };
        let fake = Fake(Mutex::new(VecDeque::from([
            HubResponse { status: 200, body: serde_json::to_vec(&serde_json::json!({
                "id": "task", "archive_path": "example/task/hash/dist.tar.gz", "content_hash": hash,
            })).unwrap(), retry_after: None, location: None, upload_offset: None },
            HubResponse { status: 200, body: archive.clone(), retry_after: None, location: None, upload_offset: None },
        ])));
        let mut hub_config = HubConfig::anonymous().unwrap();
        hub_config.packages =
            Service::new(&service, hub_config.packages.publishable_key.clone()).unwrap();
        let hub = HubClient::with_transport(hub_config, &fake);
        let release = DatasetRelease::new(
            "example/suite".into(),
            format!("sha256:{}", "e".repeat(64)),
            DatasetProvenance::Package {
                service,
                content_hash: "e".repeat(64),
                revision: Some(1),
            },
            ["unused", "first", "unused-middle", "last"]
                .into_iter()
                .enumerate()
                .map(|(ordinal, name)| DatasetReleaseMember {
                    ordinal: ordinal as u32,
                    name: name.into(),
                    root_filter_name: None,
                    source: DatasetTaskSource::Package {
                        name: "example/shared".into(),
                        content_hash: hash.clone(),
                    },
                })
                .collect(),
            Vec::new(),
            Vec::new(),
        )
        .unwrap();
        let selection = release.select_ordinals(&[1, 3], None).unwrap();
        let cache = tempfile::tempdir().unwrap();
        let prepared = aiperf_eval::source::selected::acquire(
            &hub,
            release,
            selection,
            &CacheOptions {
                root: cache.path().join("cache"),
                offline: false,
                allow_full_tree: false,
            },
            HarborDatasetSourceLimits {
                bytes: 1024 * 1024,
                entries: 100,
            },
            &std::collections::HashMap::new(),
            None,
        )
        .unwrap();
        assert!(fake.0.lock().unwrap().is_empty());
        let acquired = || {
            AcquiredMembers::from_v2(
                prepared.lock.clone(),
                prepared.lock.to_json_bytes().unwrap(),
                [1u32, 3]
                    .into_iter()
                    .zip(&prepared.tasks)
                    .map(|(ordinal, imported)| {
                        let receipt = prepared.lock.member(ordinal).unwrap();
                        (
                            imported.clone(),
                            aiperf_eval::execution::task::source_identity::TaskSourceIdentity {
                                name: receipt.name.clone(),
                                ordinal,
                                dataset_name: prepared.lock.release().name().to_owned(),
                                lock_sha256: prepared.lock.digest_sha256().to_owned(),
                                selection_sha256: prepared
                                    .lock
                                    .selection()
                                    .digest_sha256()
                                    .to_owned(),
                                harbor_sha256: receipt.harbor_sha256.clone(),
                                source_digest: receipt.source_digest.clone(),
                                normalized_package_digest: receipt
                                    .normalized_package_digest
                                    .clone(),
                            },
                        )
                    })
                    .collect(),
                prepared.files.clone(),
            )
        };
        let mut value: serde_json::Value =
            serde_yaml::from_str(include_str!("../goldens/eval_harbor_style/native.yaml")).unwrap();
        value["dataset"]["fetch"] = serde_json::json!(fetch);
        value["dataset"]["tasks"] = serde_json::json!(["first", "last"]);
        match recorded_offline {
            Some(offline) => {
                value["sandbox"]["offline_images"] = serde_json::json!(offline);
            }
            None => {
                value["sandbox"]
                    .as_object_mut()
                    .unwrap()
                    .remove("offline_images");
            }
        }
        // The golden document is a per-trial (lazy) run: it records no
        // `sandbox.image_ledger`.
        let config = serde_json::from_value(value).unwrap();
        // The fresh document bind honors the same authored record: an
        // authored `sandbox.offline_images: true` stamps every member's
        // offline guarantee on the fresh run too, never only on resume,
        // and the ledgerless document keeps its lazy deferral on the
        // fresh bind exactly as resume keeps it.
        let (fresh_ids, fresh_tasks) = bind_suite_members(&config, Some(acquired()), None).unwrap();
        assert_eq!(fresh_ids, ["first", "last"]);
        assert_eq!(fresh_tasks.len(), 2);
        for task in fresh_tasks.values() {
            assert_eq!(
                task.offline_images(),
                expect_offline,
                "a fresh bind must honor only the explicit offline image record (fetch: {fetch}, offline_images: {recorded_offline:?})"
            );
            assert!(
                task.image_workdir_pending && task.has_deferred_image_workdir(),
                "a lazy run's deferred workdir must not resolve on the fresh bind"
            );
        }
        let (ids, tasks) = bind_suite_members_for_resume(&config, Some(acquired()), None).unwrap();
        assert_eq!(ids, ["first", "last"]);
        assert_eq!(tasks.len(), 2);
        for task in tasks.values() {
            assert_eq!(
                task.offline_images(),
                expect_offline,
                "resume must restore only the explicit offline image record (fetch: {fetch}, offline_images: {recorded_offline:?})"
            );
            assert!(
                task.image_workdir_pending && task.has_deferred_image_workdir(),
                "a lazy run's deferred workdir must not re-resolve when the eval run re-binds"
            );
        }
        assert_eq!(requests.load(Ordering::SeqCst), 0);
    }
}
