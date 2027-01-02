// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use aiperf_eval::model::wire::dataset::{
    DatasetProvenance, DatasetRelease, DatasetReleaseMember, DatasetTaskSource,
};
use aiperf_eval::model::wire::import::HarborDatasetSourceLimits;
use aiperf_eval::source::hub::{
    HubClient, HubError,
    config::HubConfig,
    transport::{HubRequest, HubResponse, HubTransport},
};
use aiperf_eval::source::{
    cache::CacheOptions,
    selected::{acquire, reacquire},
};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, VecDeque},
    path::Path,
    sync::Mutex,
};

// Package prefetch shares the hub client across scoped worker threads.
struct Fake {
    responses: Mutex<VecDeque<HubResponse>>,
    calls: Mutex<usize>,
}
impl HubTransport for &Fake {
    fn send(&self, _: HubRequest) -> Result<HubResponse, HubError> {
        *self.calls.lock().unwrap() += 1;
        Ok(self
            .responses
            .lock()
            .unwrap()
            .pop_front()
            .expect("unexpected network request"))
    }
}

fn package() -> (Vec<u8>, String) {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../aiperf/fixtures/harbor_samples/swe-style/known-good");
    let mut files = BTreeMap::new();
    for path in [
        "task.toml",
        "instruction.md",
        "environment/Dockerfile",
        "environment/buggy.txt",
        "environment/case.txt",
        "solution/gold.txt",
        "tests/test.sh",
    ] {
        files.insert(path, std::fs::read(fixture.join(path)).unwrap());
    }
    // An authored .gitignore can explicitly publish this file; that .gitignore
    // is not itself in Packager.collect_files or the published archive.
    files.insert(
        "tests/explicitly-published.pyc",
        b"published bytes".to_vec(),
    );
    let mut hash = Sha256::new();
    let mut archive = tar::Builder::new(flate2::write::GzEncoder::new(
        Vec::new(),
        flate2::Compression::default(),
    ));
    for (path, bytes) in files {
        hash.update(path.as_bytes());
        hash.update([0]);
        hash.update(format!("{:x}", Sha256::digest(&bytes)).as_bytes());
        hash.update(b"\n");
        let mut header = tar::Header::new_gnu();
        header.set_size(bytes.len() as u64);
        header.set_mode(0o755);
        header.set_cksum();
        archive
            .append_data(&mut header, path, bytes.as_slice())
            .unwrap();
    }
    let bytes = archive.into_inner().unwrap().finish().unwrap();
    (bytes, format!("{:x}", hash.finalize()))
}

fn release(hash: &str) -> DatasetRelease {
    DatasetRelease::new(
        "example/suite".into(),
        format!("sha256:{}", "e".repeat(64)),
        DatasetProvenance::Package {
            service: "https://ofhuhcpkvzjlejydnvyd.supabase.co/".into(),
            content_hash: "e".repeat(64),
            revision: Some(1),
        },
        ["selected", "unselected"]
            .into_iter()
            .enumerate()
            .map(|(ordinal, name)| DatasetReleaseMember {
                ordinal: ordinal as u32,
                name: name.into(),
                root_filter_name: None,
                source: DatasetTaskSource::Package {
                    name: format!("example/{name}"),
                    content_hash: if ordinal == 0 {
                        hash.to_owned()
                    } else {
                        "f".repeat(64)
                    },
                },
            })
            .collect(),
        Vec::new(),
        Vec::new(),
    )
    .unwrap()
}

#[test]
fn selected_package_download_reopens_offline_without_unselected_rpc_or_default_reignore() {
    let (archive, hash) = package();
    let fake = Fake { responses: Mutex::new(VecDeque::from([
        HubResponse { status: 200, body: serde_json::to_vec(&serde_json::json!({"id":"task", "archive_path":"example/task/hash/dist.tar.gz", "content_hash":hash})).unwrap(), retry_after: None, location: None, upload_offset: None },
        HubResponse { status: 200, body: archive, retry_after: None, location: None, upload_offset: None },
    ])), calls: Mutex::new(0) };
    let hub = HubClient::with_transport(HubConfig::anonymous().unwrap(), &fake);
    let root = tempfile::tempdir().unwrap();
    let mut options = CacheOptions {
        root: root.path().join("cache"),
        offline: false,
        allow_full_tree: false,
    };
    let limits = HarborDatasetSourceLimits {
        bytes: 1024 * 1024,
        entries: 100,
    };
    let release = release(&hash);
    let selection = release.select_ordinals(&[0], None).unwrap();
    let prepared = acquire(
        &hub,
        release,
        selection,
        &options,
        limits,
        &std::collections::HashMap::new(),
        None,
    )
    .unwrap();
    assert_eq!(*fake.calls.lock().unwrap(), 2);
    assert_eq!(prepared.lock.release().members().len(), 2);
    assert_eq!(prepared.tasks.len(), 1);
    assert_eq!(prepared.lock.acquired()[0].harbor_sha256, hash);
    let lock_path = aiperf_eval::source::selected::publish_lock(&prepared.lock, &options).unwrap();
    assert_eq!(
        std::fs::read(&lock_path).unwrap(),
        prepared.lock.to_json_bytes().unwrap()
    );
    assert_eq!(
        aiperf_eval::source::selected::publish_lock(&prepared.lock, &options).unwrap(),
        lock_path
    );
    let output = root.path().join("export");
    aiperf_eval::source::selected::export(&prepared, &output).unwrap();
    assert_eq!(
        std::fs::read(output.join("dataset.lock.json")).unwrap(),
        prepared.lock.to_json_bytes().unwrap()
    );
    assert!(output.join("tasks/00000000/instruction.md").is_file());
    assert!(!output.join("tasks/00000001").exists());
    assert!(aiperf_eval::source::selected::export(&prepared, &output).is_err());
    let inspect = || aiperf_eval::source::selected::artifact::inspect(&prepared.lock, &output);
    assert_eq!(inspect().unwrap()["verified_members"], 1);
    let extra = output.join("extra");
    std::fs::write(&extra, b"unexpected").unwrap();
    assert!(inspect().is_err());
    std::fs::remove_file(&extra).unwrap();
    let task = output.join("tasks/00000000");
    let instruction = std::fs::read(task.join("instruction.md")).unwrap();
    std::fs::write(task.join("instruction.md"), b"corrupt").unwrap();
    assert!(inspect().is_err());
    std::fs::write(task.join("instruction.md"), &instruction).unwrap();
    std::os::unix::fs::symlink("instruction.md", task.join("unexpected-link")).unwrap();
    assert!(inspect().is_err());
    std::fs::remove_file(task.join("unexpected-link")).unwrap();
    std::fs::write(output.join("dataset.lock.json"), b"{}").unwrap();
    assert!(inspect().is_err());
    std::fs::write(
        output.join("dataset.lock.json"),
        prepared.lock.to_json_bytes().unwrap(),
    )
    .unwrap();
    assert!(inspect().is_ok());
    options.offline = true;
    let reopened = reacquire(
        &hub,
        &prepared.lock,
        &options,
        limits,
        &std::collections::HashMap::new(),
        None,
    )
    .unwrap();
    assert_eq!(reopened.lock, prepared.lock);
    assert_eq!(
        *fake.calls.lock().unwrap(),
        2,
        "offline must make zero network requests"
    );
    let cached = std::fs::read_dir(&options.root)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.to_string_lossy().ends_with(".tar.gz"))
        .unwrap();
    std::fs::write(cached, b"corrupt cache").unwrap();
    assert!(
        reacquire(
            &hub,
            &prepared.lock,
            &options,
            limits,
            &std::collections::HashMap::new(),
            None
        )
        .is_err()
    );
    assert_eq!(*fake.calls.lock().unwrap(), 2);
}

#[test]
fn file_only_dataset_downloads_verifies_exports_and_reopens_offline() {
    let content = b"authored dataset file";
    let fake = Fake {
        responses: Mutex::new(VecDeque::from([HubResponse {
            status: 200,
            body: content.to_vec(),
            retry_after: None,
            location: None,
            upload_offset: None,
        }])),
        calls: Mutex::new(0),
    };
    let hub = HubClient::with_transport(HubConfig::anonymous().unwrap(), &fake);
    let root = tempfile::tempdir().unwrap();
    let mut options = CacheOptions {
        root: root.path().join("cache"),
        offline: false,
        allow_full_tree: false,
    };
    let release = DatasetRelease::new(
        "example/files".into(),
        format!("sha256:{}", "e".repeat(64)),
        DatasetProvenance::Package {
            service: "https://ofhuhcpkvzjlejydnvyd.supabase.co/".into(),
            content_hash: "e".repeat(64),
            revision: None,
        },
        Vec::new(),
        vec![aiperf_eval::model::wire::dataset::DatasetFile {
            path: "nested/metric.py".into(),
            storage_path: "files/metric.py".into(),
            content_hash: format!("{:x}", Sha256::digest(content)),
        }],
        Vec::new(),
    )
    .unwrap();
    let selection = release.select_ordinals(&[], None).unwrap();
    let limits = HarborDatasetSourceLimits {
        bytes: 1024,
        entries: 10,
    };
    let prepared = acquire(
        &hub,
        release,
        selection,
        &options,
        limits,
        &std::collections::HashMap::new(),
        None,
    )
    .unwrap();
    assert!(prepared.tasks.is_empty());
    assert_eq!(prepared.files["nested/metric.py"], content);
    let output = root.path().join("export");
    aiperf_eval::source::selected::export(&prepared, &output).unwrap();
    assert_eq!(
        std::fs::read(output.join("files/nested/metric.py")).unwrap(),
        content
    );
    options.offline = true;
    assert!(
        reacquire(
            &hub,
            &prepared.lock,
            &options,
            limits,
            &std::collections::HashMap::new(),
            None
        )
        .is_ok()
    );
    assert_eq!(*fake.calls.lock().unwrap(), 1);
    let inspect = || aiperf_eval::source::selected::artifact::inspect(&prepared.lock, &output);
    assert_eq!(inspect().unwrap()["dataset_files"], 1);
    std::fs::write(output.join("files/nested/metric.py"), b"corrupt").unwrap();
    assert!(inspect().is_err());
    std::fs::write(output.join("files/nested/metric.py"), content).unwrap();
    std::fs::create_dir(output.join("files/extra-empty")).unwrap();
    assert!(inspect().is_err());
    std::fs::remove_dir(output.join("files/extra-empty")).unwrap();
    std::fs::remove_file(output.join("files/nested/metric.py")).unwrap();
    assert!(inspect().is_err());
    std::os::unix::fs::symlink("/etc/passwd", output.join("files/nested/metric.py")).unwrap();
    assert!(inspect().is_err());
    assert_eq!(
        *fake.calls.lock().unwrap(),
        1,
        "artifact inspection is fully offline"
    );
}

#[test]
fn selected_export_preserves_noncontiguous_original_ordinals() {
    let (archive, hash) = package();
    let fake = Fake {
        responses: Mutex::new(VecDeque::from([
            HubResponse { status: 200, body: serde_json::to_vec(&serde_json::json!({"id":"task", "archive_path":"example/task/hash/dist.tar.gz", "content_hash":hash})).unwrap(), retry_after: None, location: None, upload_offset: None },
            HubResponse { status: 200, body: archive, retry_after: None, location: None, upload_offset: None },
        ])),
        calls: Mutex::new(0),
    };
    let hub = HubClient::with_transport(HubConfig::anonymous().unwrap(), &fake);
    let original = release(&hash);
    let release = DatasetRelease::new(
        original.name().into(),
        original.version().into(),
        original.provenance().clone(),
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
    let root = tempfile::tempdir().unwrap();
    let prepared = acquire(
        &hub,
        release.clone(),
        release.select_ordinals(&[1, 3], None).unwrap(),
        &CacheOptions {
            root: root.path().join("cache"),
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
    let output = root.path().join("export");
    aiperf_eval::source::selected::export(&prepared, &output).unwrap();
    assert!(output.join("tasks/00000001/task.toml").is_file());
    assert!(output.join("tasks/00000003/task.toml").is_file());
    assert!(!output.join("tasks/00000000").exists());
    assert_eq!(
        aiperf_eval::source::selected::artifact::inspect(&prepared.lock, &output).unwrap()["verified_members"],
        2
    );
    assert_eq!(
        *fake.calls.lock().unwrap(),
        2,
        "only one immutable package is acquired"
    );
}

#[test]
fn corrupt_cached_package_self_repairs_when_online() {
    let (archive, hash) = package();
    let task = || {
        HubResponse {
        status: 200,
        body: serde_json::to_vec(&serde_json::json!({"id":"task", "archive_path":"example/task/hash/dist.tar.gz", "content_hash":hash})).unwrap(),
        retry_after: None, location: None, upload_offset: None,
    }
    };
    let fake = Fake {
        responses: Mutex::new(VecDeque::from([
            task(),
            HubResponse {
                status: 200,
                body: archive.clone(),
                retry_after: None,
                location: None,
                upload_offset: None,
            },
            // The poisoned entry is discarded and re-downloaded.
            task(),
            HubResponse {
                status: 200,
                body: archive,
                retry_after: None,
                location: None,
                upload_offset: None,
            },
        ])),
        calls: Mutex::new(0),
    };
    let hub = HubClient::with_transport(HubConfig::anonymous().unwrap(), &fake);
    let root = tempfile::tempdir().unwrap();
    let options = CacheOptions {
        root: root.path().join("cache"),
        offline: false,
        allow_full_tree: false,
    };
    let limits = HarborDatasetSourceLimits {
        bytes: 1024 * 1024,
        entries: 100,
    };
    let release = release(&hash);
    let prepared = acquire(
        &hub,
        release.clone(),
        release.select_ordinals(&[0], None).unwrap(),
        &options,
        limits,
        &std::collections::HashMap::new(),
        None,
    )
    .unwrap();
    assert_eq!(*fake.calls.lock().unwrap(), 2);
    let cached = std::fs::read_dir(&options.root)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.to_string_lossy().ends_with(".tar.gz"))
        .unwrap();
    std::fs::write(&cached, b"corrupt cache").unwrap();
    let repaired = acquire(
        &hub,
        release,
        prepared.lock.selection().clone(),
        &options,
        limits,
        &std::collections::HashMap::new(),
        None,
    )
    .unwrap();
    assert_eq!(
        *fake.calls.lock().unwrap(),
        4,
        "corrupt cache entry must be re-downloaded exactly once"
    );
    assert_eq!(repaired.lock, prepared.lock);
    assert_ne!(std::fs::read(&cached).unwrap(), b"corrupt cache");
}

#[test]
fn offline_corrupt_package_error_names_package_and_cache_path() {
    let (archive, hash) = package();
    let fake = Fake {
        responses: Mutex::new(VecDeque::from([
            HubResponse { status: 200, body: serde_json::to_vec(&serde_json::json!({"id":"task", "archive_path":"example/task/hash/dist.tar.gz", "content_hash":hash})).unwrap(), retry_after: None, location: None, upload_offset: None },
            HubResponse {
                status: 200,
                body: archive,
                retry_after: None, location: None, upload_offset: None,
            },
        ])),
        calls: Mutex::new(0),
    };
    let hub = HubClient::with_transport(HubConfig::anonymous().unwrap(), &fake);
    let root = tempfile::tempdir().unwrap();
    let mut options = CacheOptions {
        root: root.path().join("cache"),
        offline: false,
        allow_full_tree: false,
    };
    let limits = HarborDatasetSourceLimits {
        bytes: 1024 * 1024,
        entries: 100,
    };
    let release = release(&hash);
    let prepared = acquire(
        &hub,
        release.clone(),
        release.select_ordinals(&[0], None).unwrap(),
        &options,
        limits,
        &std::collections::HashMap::new(),
        None,
    )
    .unwrap();
    let cached = std::fs::read_dir(&options.root)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.to_string_lossy().ends_with(".tar.gz"))
        .unwrap();
    std::fs::write(&cached, b"corrupt cache").unwrap();
    options.offline = true;
    let error = reacquire(
        &hub,
        &prepared.lock,
        &options,
        limits,
        &std::collections::HashMap::new(),
        None,
    )
    .map(|_| ())
    .unwrap_err();
    let message = format!("{:#}", error);
    assert!(
        message.contains("example/selected"),
        "offline corrupt-cache error must name the package: {message}"
    );
    assert!(
        message.contains(cached.file_name().unwrap().to_str().unwrap()),
        "offline corrupt-cache error must name the cache file: {message}"
    );
    assert_eq!(
        *fake.calls.lock().unwrap(),
        2,
        "offline makes no network requests"
    );
}

#[test]
fn cold_offline_package_miss_does_not_contact_registry() {
    let fake = Fake {
        responses: Mutex::new(VecDeque::new()),
        calls: Mutex::new(0),
    };
    let hub = HubClient::with_transport(HubConfig::anonymous().unwrap(), &fake);
    let root = tempfile::tempdir().unwrap();
    let options = CacheOptions {
        root: root.path().join("cache"),
        offline: true,
        allow_full_tree: false,
    };
    let release = release(&"a".repeat(64));
    let selection = release.select_ordinals(&[0], None).unwrap();
    assert!(
        acquire(
            &hub,
            release,
            selection,
            &options,
            HarborDatasetSourceLimits {
                bytes: 1024 * 1024,
                entries: 100
            },
            &std::collections::HashMap::new(),
            None
        )
        .is_err()
    );
    assert_eq!(*fake.calls.lock().unwrap(), 0);
}
