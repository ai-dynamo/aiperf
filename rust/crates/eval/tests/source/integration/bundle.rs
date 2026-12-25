// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole-lock source identity survives deterministic payload production and acquisition.

use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap},
    io::{Read, Write},
    os::unix::fs::PermissionsExt,
};

use aiperf_eval::source::import::AcquiredSource;
use aiperf_eval::source::import::{acquire_dataset_lock, resolve_metadata_lock};

use aiperf_eval::model::wire::import::HarborDatasetLockV1;
use aiperf_eval::model::wire::import::HarborDatasetSourceLimits;
use aiperf_eval::model::wire::import::HarborImportError;
use aiperf_eval::model::wire::input::EvalInput;
use aiperf_eval::source::import::HarborSource;
use aiperf_eval::source::import::SourceAcquirer;
use aiperf_eval::source::import::acquire_source_tree;
use aiperf_eval::source::inputs::{
    AcquiredInputs, ArchiveReceipt, CaptureRequest, CaptureSources, InputEntry, InputFormat,
    InputManifest, MANIFEST_PATH, capture, read_archive, write_archive,
};
use flate2::{Compression, GzBuilder, read::GzDecoder};
use serde_json::json;
use sha2::{Digest, Sha256};

use aiperf_eval::model::wire::dataset::{
    AcquiredDatasetMember, DatasetFile, DatasetLockV2, DatasetMetric, DatasetProvenance,
    DatasetRelease, DatasetReleaseMember, DatasetTaskSource,
};
use aiperf_eval::model::wire::executable_dataset::ExecutableDatasetLock;
use aiperf_eval::source::import::HarborImporter;

use aiperf_test_support::isolation;

const URL: &str = "https://example.invalid/fixture/tasks.git";
const COMMIT: &str = "dddddddddddddddddddddddddddddddddddddddd";

struct Sources {
    root: tempfile::TempDir,
    acquired: RefCell<Vec<String>>,
}
impl SourceAcquirer for Sources {
    fn acquire(&self, source: &HarborSource) -> Result<Vec<u8>, HarborImportError> {
        self.acquire_artifact(source)
            .map(|artifact| artifact.primary_bytes().to_vec())
    }
    fn acquire_artifact(&self, source: &HarborSource) -> Result<AcquiredSource, HarborImportError> {
        let HarborSource::PinnedGit {
            repository,
            revision,
            package_path,
        } = source
        else {
            panic!("unexpected source kind")
        };
        assert_eq!(repository, "fixture-checkout");
        assert_eq!(revision, COMMIT);
        let root = package_path.strip_suffix("/task.toml").unwrap();
        self.acquired.borrow_mut().push(root.to_owned());
        acquire_source_tree(&self.root.path().join(root), "task.toml")
    }
}

fn limits() -> HarborDatasetSourceLimits {
    HarborDatasetSourceLimits {
        bytes: 1024 * 1024,
        entries: 1000,
    }
}

fn fixture() -> (AcquiredInputs, HarborDatasetLockV1) {
    fixture_with_overlays(b"schema: aiperf.eval/2\n", &[])
}

fn fixture_with_overlays(
    config: &[u8],
    overlays: &[aiperf_eval::model::wire::task::topology::ComposeOverlay],
) -> (AcquiredInputs, HarborDatasetLockV1) {
    let source = Sources {
        root: tempfile::tempdir().unwrap(),
        acquired: RefCell::new(Vec::new()),
    };
    for name in ["alpha", "beta"] {
        let root = source.root.path().join("benchmarks").join(name);
        for directory in ["environment", "tests", "solution", "empty/nested"] {
            std::fs::create_dir_all(root.join(directory)).unwrap();
        }
        for (path, bytes) in [
            ("task.toml", "schema_version = \"1.0\"\n"),
            ("instruction.md", "Edit the workspace.\n"),
            ("environment/Dockerfile", "FROM scratch\n"),
            ("tests/test.sh", "exit 0\n"),
            ("solution/solve.sh", "exit 0\n"),
            ("unused.md", "retained raw bytes\n"),
            (".gitignore", "unused.md\n"),
            ("line\nbreak", "newline path\n"),
        ] {
            std::fs::write(root.join(path), bytes).unwrap();
        }
        std::fs::write(root.join("x".repeat(180)), b"long filename\n").unwrap();
        std::fs::set_permissions(
            root.join("tests/test.sh"),
            std::fs::Permissions::from_mode(0o755),
        )
        .unwrap();
    }
    let tasks = ["alpha", "beta"].map(|name| json!({
        "name": name, "git_url": URL, "git_commit_id": COMMIT, "path": format!("benchmarks/{name}")
    }));
    let registry = serde_json::to_vec(&json!([{
        "name": "fixture", "version": "1.0", "description": "synthetic only", "tasks": tasks
    }]))
    .unwrap();
    let metadata = resolve_metadata_lock(
        &registry,
        "https://example.invalid/fixture/registry.git",
        "cccccccccccccccccccccccccccccccccccccccc",
        "fixture",
        "1.0",
    )
    .unwrap();
    let repositories = HashMap::from([(URL.to_owned(), "fixture-checkout".to_owned())]);
    let (lock, _) = acquire_dataset_lock(metadata, &repositories, &source, limits()).unwrap();
    source.acquired.borrow_mut().clear();
    let lock_bytes = lock.to_json_bytes().unwrap();
    let captured = capture(CaptureRequest {
        config,
        lock: &lock_bytes,
        prepared_images: b"{\"synthetic\":true}",
        compose_overlays: overlays,
        sources: CaptureSources::FullRelease {
            repositories: &repositories,
            acquirer: &source,
        },
        source_limits: limits(),
    })
    .unwrap();
    assert_eq!(
        *source.acquired.borrow(),
        ["benchmarks/alpha", "benchmarks/beta"]
    );
    (captured, lock)
}

fn v1_lock(inputs: &AcquiredInputs) -> &HarborDatasetLockV1 {
    let aiperf_eval::model::wire::executable_dataset::ExecutableDatasetLock::V1(lock) =
        inputs.lock()
    else {
        panic!("V1 fixture")
    };
    lock
}

fn reference(receipt: &ArchiveReceipt) -> EvalInput {
    EvalInput {
        repository: "registry.example/fixture/input".into(),
        manifest_digest: format!("sha256:{}", "a".repeat(64)),
        input_manifest_sha256: receipt.input_manifest_sha256.clone(),
        max_compressed_bytes: receipt.compressed_bytes,
        max_expanded_bytes: receipt.expanded_bytes,
        max_entries: receipt.entries,
    }
}

struct SelectedFixture {
    lock: DatasetLockV2,
    sources: BTreeMap<u32, AcquiredSource>,
    files: Vec<(DatasetFile, Vec<u8>)>,
}

impl SelectedFixture {
    fn new(origin: &str) -> Self {
        let author = tempfile::tempdir().unwrap();
        let mut sources = BTreeMap::new();
        for ordinal in [1, 7] {
            let root = author.path().join(ordinal.to_string());
            for directory in ["environment", "tests", "solution", "empty"] {
                std::fs::create_dir_all(root.join(directory)).unwrap();
            }
            for (path, bytes) in [
                ("task.toml", "schema_version = '1.0'\n".to_owned()),
                ("instruction.md", format!("Solve ordinal {ordinal}.\n")),
                ("environment/Dockerfile", "FROM scratch\n".into()),
                ("tests/test.sh", "exit 0\n".into()),
                ("solution/solve.sh", "exit 0\n".into()),
                (".gitignore", "ignored.txt\n".into()),
                ("ignored.txt", "published package bytes\n".into()),
            ] {
                std::fs::write(root.join(path), bytes).unwrap();
            }
            sources.insert(ordinal, acquire_source_tree(&root, "task.toml").unwrap());
        }
        let package_hash = sources[&7].published_harbor_sha256().unwrap();
        assert_ne!(sources[&7].harbor_sha256().unwrap(), package_hash);
        let members = (0..8)
            .map(|ordinal| DatasetReleaseMember {
                ordinal,
                name: if [1, 7].contains(&ordinal) {
                    "shared".into()
                } else {
                    format!("unacquired-{ordinal}")
                },
                root_filter_name: None,
                source: if ordinal == 7 {
                    DatasetTaskSource::Package {
                        name: "fixture/shared".into(),
                        content_hash: package_hash.clone(),
                    }
                } else {
                    DatasetTaskSource::Git {
                        url: format!("{origin}/tasks.git"),
                        commit: COMMIT.into(),
                        path: format!("original/task-{ordinal}"),
                    }
                },
            })
            .collect();
        let metric = b"# retained, never executed by the bundle codec\n".to_vec();
        let files = vec![(
            DatasetFile {
                path: "metrics/metric.py".into(),
                storage_path: "fixture/metrics/metric.py".into(),
                content_hash: format!("{:x}", Sha256::digest(&metric)),
            },
            metric,
        )];
        let release = DatasetRelease::new(
            "fixture".into(),
            "1".into(),
            DatasetProvenance::Package {
                service: origin.into(),
                content_hash: "a".repeat(64),
                revision: None,
            },
            members,
            files.iter().map(|(file, _)| file.clone()).collect(),
            vec![DatasetMetric {
                name: "mean".into(),
                kwargs: BTreeMap::new(),
            }],
        )
        .unwrap();
        let selection = release.select_ordinals(&[1, 7], None).unwrap();
        let receipts = sources
            .iter()
            .map(|(ordinal, source)| {
                let member = &release.members()[*ordinal as usize];

                let imported =
                    HarborImporter::import_named_acquired(source.clone(), &member.name).unwrap();
                AcquiredDatasetMember {
                    ordinal: *ordinal,
                    name: member.name.clone(),
                    harbor_sha256: if *ordinal == 7 {
                        source.published_harbor_sha256().unwrap()
                    } else {
                        source.harbor_sha256().unwrap()
                    },
                    source_digest: source.source_digest(),
                    normalized_package_digest: imported.report.normalized_digest,
                }
            })
            .collect();
        let lock = DatasetLockV2::new(release, selection, receipts).unwrap();
        drop(author);
        Self {
            lock,
            sources,
            files,
        }
    }

    fn capture(&self) -> Result<AcquiredInputs, aiperf_eval::source::inputs::InputError> {
        let sources = self
            .sources
            .iter()
            .map(|(ordinal, source)| (*ordinal, source))
            .collect();
        let files = self
            .files
            .iter()
            .map(|(file, bytes)| (file, bytes.as_slice()))
            .collect::<Vec<_>>();
        capture(CaptureRequest {
            config: b"schema: aiperf.eval/2\n",
            lock: &self.lock.to_json_bytes().unwrap(),
            prepared_images: b"{\"synthetic\":true}",
            compose_overlays: &[],
            source_limits: limits(),
            sources: CaptureSources::AcquiredSelection {
                sources: &sources,
                files: &files,
            },
        })
    }
}

#[test]
fn shared_dataset_context_roundtrips_without_sources_or_origin() {
    use aiperf_eval::model::wire::dataset_context::{read_dataset_context, write_dataset_context};
    let fixture = SelectedFixture::new("https://example.invalid");
    let retained = fixture
        .files
        .iter()
        .map(|(file, bytes)| (file.path.clone(), bytes.clone()))
        .collect();
    let lock = ExecutableDatasetLock::V2(fixture.lock.clone());
    drop(fixture);
    let mut archive = Vec::new();
    write_dataset_context(&lock, &retained, &mut archive).unwrap();
    let mut repeated = Vec::new();
    write_dataset_context(&lock, &retained, &mut repeated).unwrap();
    assert_eq!(archive, repeated);
    let exact = HarborDatasetSourceLimits {
        bytes: retained.values().map(|bytes| bytes.len() as u64).sum(),
        entries: retained.len(),
    };
    assert_eq!(
        read_dataset_context(&lock, archive.as_slice(), exact).unwrap(),
        retained
    );
    assert!(
        read_dataset_context(
            &lock,
            archive.as_slice(),
            HarborDatasetSourceLimits {
                bytes: exact.bytes - 1,
                ..exact
            }
        )
        .is_err()
    );
    assert!(
        read_dataset_context(
            &lock,
            archive.as_slice(),
            HarborDatasetSourceLimits {
                entries: 0,
                ..exact
            }
        )
        .is_err()
    );
    let foreign = ExecutableDatasetLock::V2(SelectedFixture::new("https://foreign.invalid").lock);
    assert!(read_dataset_context(&foreign, archive.as_slice(), exact).is_err());
    for length in [0, 511, archive.len() - 1] {
        assert!(read_dataset_context(&lock, &archive[..length], exact).is_err());
    }
    archive.push(1);
    assert!(read_dataset_context(&lock, archive.as_slice(), exact).is_err());
}

#[test]
fn shared_dataset_context_preserves_release_order_and_authored_keys() {
    use aiperf_eval::model::wire::dataset_context::{read_dataset_context, write_dataset_context};
    let fixture = SelectedFixture::new("https://example.invalid");
    for paths in [
        vec![
            "z-last".to_owned(),
            format!("metrics/{} λ + punctuation.py", "long".repeat(80)),
            "a-first".to_owned(),
        ],
        vec!["empty".to_owned()],
        vec![],
    ] {
        let retained: BTreeMap<_, _> = paths
            .iter()
            .enumerate()
            .map(|(index, path)| (path.clone(), vec![index as u8; index]))
            .collect();
        let release = fixture.lock.release();
        let release = DatasetRelease::new(
            release.name().to_owned(),
            release.version().to_owned(),
            release.provenance().clone(),
            release.members().to_vec(),
            paths
                .iter()
                .map(|path| DatasetFile {
                    path: path.clone(),
                    storage_path: "fixture/opaque".into(),
                    content_hash: format!("{:x}", Sha256::digest(&retained[path])),
                })
                .collect(),
            release.metrics().to_vec(),
        )
        .unwrap();
        let selection = release.select_ordinals(&[1, 7], None).unwrap();
        let lock = ExecutableDatasetLock::V2(
            DatasetLockV2::new(release, selection, fixture.lock.acquired().to_vec()).unwrap(),
        );
        let mut archive = Vec::new();
        write_dataset_context(&lock, &retained, &mut archive).unwrap();
        let exact = HarborDatasetSourceLimits {
            bytes: retained.values().map(|value| value.len() as u64).sum(),
            entries: retained.len(),
        };
        assert_eq!(
            read_dataset_context(&lock, archive.as_slice(), exact).unwrap(),
            retained
        );
    }
}

#[test]
fn shared_dataset_context_v1_has_no_shared_files() {
    use aiperf_eval::model::wire::dataset_context::{read_dataset_context, write_dataset_context};
    let (_, lock) = fixture();
    let lock = ExecutableDatasetLock::V1(lock);
    let mut archive = Vec::new();
    write_dataset_context(&lock, &BTreeMap::new(), &mut archive).unwrap();
    assert!(
        read_dataset_context(
            &lock,
            archive.as_slice(),
            HarborDatasetSourceLimits {
                bytes: 0,
                entries: 0
            }
        )
        .unwrap()
        .is_empty()
    );
    assert!(
        write_dataset_context(
            &lock,
            &BTreeMap::from([("foreign".into(), vec![])]),
            Vec::new()
        )
        .is_err()
    );
}

#[test]
fn shared_dataset_context_reader_refuses_corrupt_payload_and_members() {
    use aiperf_eval::model::wire::dataset_context::{read_dataset_context, write_dataset_context};
    let fixture = SelectedFixture::new("https://example.invalid");
    let retained = fixture
        .files
        .iter()
        .map(|(file, bytes)| (file.path.clone(), bytes.clone()))
        .collect();
    let lock = ExecutableDatasetLock::V2(fixture.lock.clone());
    let mut original = Vec::new();
    write_dataset_context(&lock, &retained, &mut original).unwrap();
    let metadata_length = tar::Header::from_byte_slice(&original[..512])
        .size()
        .unwrap() as usize;
    let header_start = 512 + metadata_length.div_ceil(512) * 512;
    let body_start = header_start + 512;
    let payload_length = tar::Header::from_byte_slice(&original[header_start..body_start])
        .size()
        .unwrap() as usize;
    let payload_end = body_start + payload_length.div_ceil(512) * 512;
    let mut corrupt = original.clone();
    corrupt[body_start] ^= 1;
    let mut missing = original[..header_start].to_vec();
    missing.extend_from_slice(&[0; 1024]);
    let mut duplicate = original[..payload_end].to_vec();
    duplicate.extend_from_slice(&original[header_start..payload_end]);
    duplicate.extend_from_slice(&[0; 1024]);
    let mut cases = vec![
        ("changed payload", corrupt),
        ("missing member", missing),
        ("duplicate member", duplicate),
    ];
    for (name, path, mode, kind) in [
        ("wrong index", "files/1", 0o644, tar::EntryType::Regular),
        ("wrong mode", "files/0", 0o755, tar::EntryType::Regular),
        ("symlink", "files/0", 0o644, tar::EntryType::Symlink),
        ("directory", "files/0", 0o644, tar::EntryType::Directory),
        (
            "GNU extension",
            "files/0",
            0o644,
            tar::EntryType::GNULongName,
        ),
        ("PAX extension", "files/0", 0o644, tar::EntryType::XHeader),
        ("sparse", "files/0", 0o644, tar::EntryType::GNUSparse),
    ] {
        let mut bytes = original.clone();
        let mut header = tar::Header::new_gnu();
        header
            .as_mut_bytes()
            .copy_from_slice(&bytes[header_start..body_start]);
        header.set_path(path).unwrap();
        header.set_mode(mode);
        header.set_entry_type(kind);
        header.set_cksum();
        bytes[header_start..body_start].copy_from_slice(header.as_bytes());
        cases.push((name, bytes));
    }
    for (name, bytes) in cases {
        assert!(
            read_dataset_context(&lock, bytes.as_slice(), limits()).is_err(),
            "{name}"
        );
    }
}

#[test]
fn shared_dataset_context_refuses_missing_extra_or_changed_files_before_writing() {
    use aiperf_eval::model::wire::dataset_context::write_dataset_context;
    let fixture = SelectedFixture::new("https://example.invalid");
    let lock = ExecutableDatasetLock::V2(fixture.lock.clone());
    let original: BTreeMap<_, _> = fixture
        .files
        .iter()
        .map(|(file, bytes)| (file.path.clone(), bytes.clone()))
        .collect();
    let mut changed = original.clone();
    changed.values_mut().next().unwrap().push(1);
    let mut extra = original;
    extra.insert("extra".into(), vec![]);
    for retained in [BTreeMap::new(), changed, extra] {
        let mut output = Vec::new();
        assert!(write_dataset_context(&lock, &retained, &mut output).is_err());
        assert!(output.is_empty());
    }
}

#[test]
fn selected_bundle_preserves_sparse_git_package_identities_files_and_metrics() {
    let fixture = SelectedFixture::new("https://example.invalid");
    let original_lock = fixture.lock.to_json_bytes().unwrap();
    let captured = fixture.capture().unwrap();
    assert_eq!(captured.format(), InputFormat::V2);
    assert_eq!(captured.lock_bytes().unwrap(), original_lock);
    let mut bytes = Vec::new();
    let receipt = write_archive(&captured, &mut bytes).unwrap();
    let metadata = aiperf_eval::source::inputs::oci::InputArtifactMetadata::from_archive(
        InputFormat::V2,
        &receipt,
    )
    .unwrap();
    let reference = EvalInput {
        manifest_digest: metadata.manifest_digest(),
        ..reference(&receipt)
    };
    drop(captured);
    drop(fixture);
    let restored = aiperf_eval::source::inputs::oci::InputArtifactManifest::verify(
        &reference,
        metadata.manifest_bytes(),
    )
    .unwrap()
    .verify_config(metadata.config_bytes())
    .unwrap()
    .acquire(bytes.as_slice())
    .unwrap();
    let ExecutableDatasetLock::V2(lock) = restored.lock() else {
        panic!("V2 lock")
    };
    assert_eq!(lock.release().members().len(), 8);
    assert_eq!(lock.release().metrics()[0].name, "mean");
    assert_eq!(restored.lock_bytes().unwrap(), original_lock);
    let tasks = restored.reacquire(limits()).unwrap();
    assert_eq!(tasks.keys().copied().collect::<Vec<_>>(), [1, 7]);
    assert_eq!(
        restored
            .manifest()
            .sources()
            .iter()
            .map(|root| root.ordinal)
            .collect::<Vec<_>>(),
        [1, 7]
    );
    for receipt in lock.acquired() {
        assert_eq!(
            tasks[&receipt.ordinal].report.normalized_digest,
            receipt.normalized_package_digest
        );
        assert_eq!(tasks[&receipt.ordinal].package.id(), "shared");
    }
    let mut file = restored.open_dataset_file("metrics/metric.py").unwrap();
    assert!(restored.open_dataset_file("../private").is_err());
    drop(restored);
    let mut metric = String::new();
    file.read_to_string(&mut metric).unwrap();
    assert_eq!(metric, "# retained, never executed by the bundle codec\n");
}

#[test]
fn selected_capture_refuses_missing_extra_sources_and_wrong_receipts_or_files() {
    for case in [
        "missing",
        "extra",
        "raw",
        "normalized",
        "harbor",
        "package-domain",
        "file",
        "missing-file",
        "extra-file",
    ] {
        let mut fixture = SelectedFixture::new("https://example.invalid");
        match case {
            "missing" => {
                fixture.sources.remove(&1);
            }
            "extra" => {
                fixture.sources.insert(0, fixture.sources[&1].clone());
            }
            "file" => {
                fixture.files[0].1[0] ^= 1;
            }
            "missing-file" => fixture.files.clear(),
            "extra-file" => fixture.files.push(fixture.files[0].clone()),
            _ => {
                let mut receipts = fixture.lock.acquired().to_vec();
                let mut members = fixture.lock.release().members().to_vec();
                match case {
                    "raw" => receipts[0].source_digest = receipts[1].source_digest.clone(),
                    "normalized" => {
                        receipts[0].normalized_package_digest =
                            receipts[1].normalized_package_digest.clone()
                    }
                    "harbor" => receipts[0].harbor_sha256 = receipts[1].harbor_sha256.clone(),
                    "package-domain" => {
                        let wrong = fixture.sources[&7].harbor_sha256().unwrap();
                        let DatasetTaskSource::Package { content_hash, .. } =
                            &mut members[7].source
                        else {
                            panic!()
                        };
                        *content_hash = wrong.clone();
                        receipts[1].harbor_sha256 = wrong;
                    }
                    _ => unreachable!(),
                }
                let release = DatasetRelease::new(
                    fixture.lock.release().name().into(),
                    fixture.lock.release().version().into(),
                    fixture.lock.release().provenance().clone(),
                    members,
                    fixture.lock.release().files().to_vec(),
                    fixture.lock.release().metrics().to_vec(),
                )
                .unwrap();
                let selection = release.select_ordinals(&[1, 7], None).unwrap();
                fixture.lock = DatasetLockV2::new(release, selection, receipts).unwrap();
            }
        }
        assert!(fixture.capture().is_err(), "{case}");
    }
}

#[test]
fn selected_restore_refuses_resealed_source_ordinals_and_dataset_file_corruption() {
    let fixture = SelectedFixture::new("https://example.invalid");
    let captured = fixture.capture().unwrap();
    let mut original = Vec::new();
    write_archive(&captured, &mut original).unwrap();
    for case in [
        "duplicate",
        "missing",
        "extra",
        "file",
        "missing-file",
        "unknown-owner",
        "source",
    ] {
        let (bytes, receipt) = rewrite(&original, |members| {
            let mut manifest: serde_json::Value =
                serde_json::from_slice(&members[0].bytes).unwrap();
            match case {
                "duplicate" => manifest["sources"][1] = manifest["sources"][0].clone(),
                "missing" => {
                    manifest["sources"].as_array_mut().unwrap().pop();
                }
                "extra" => {
                    let mut extra = manifest["sources"][0].clone();
                    extra["ordinal"] = json!(0);
                    extra["root"] = json!("sources/00000000");
                    manifest["sources"].as_array_mut().unwrap().push(extra);
                }
                "missing-file" => {
                    manifest["datasetFiles"].as_array_mut().unwrap().clear();
                }
                "unknown-owner" => {
                    manifest["datasetFiles"][0]["path"] = json!("../private");
                }
                "file" | "source" => {
                    let path = if case == "file" {
                        "dataset-files/metrics/metric.py"
                    } else {
                        "sources/00000007/ignored.txt"
                    };
                    let entry = members
                        .iter_mut()
                        .find(|member| member.path == path)
                        .unwrap();
                    entry.bytes[0] ^= 1;
                    let digest = format!("{:x}", Sha256::digest(&entry.bytes));
                    for entry in manifest["entries"].as_array_mut().unwrap() {
                        if entry["path"] == path {
                            entry["sha256"] = json!(digest);
                        }
                    }
                    if case == "file" {
                        manifest["datasetFiles"][0]["sha256"] = json!(digest);
                    }
                }
                _ => unreachable!(),
            }
            members[0].bytes = serde_json::to_vec(&manifest).unwrap();
        });
        assert!(
            read_archive(
                InputFormat::V2,
                bytes.as_slice(),
                &reference(&receipt),
                &receipt
            )
            .is_err(),
            "{case}"
        );
    }
}

#[test]
fn selected_bundle_restore_does_not_consult_source_or_credential_authority() {
    if isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(selected_bundle_restore_does_not_consult_source_or_credential_authority)
        ),
        &[],
    ) {
        return;
    }
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let fixture = SelectedFixture::new(&format!("http://{}", listener.local_addr().unwrap()));
    let captured = fixture.capture().unwrap();
    let mut bytes = Vec::new();
    let receipt = write_archive(&captured, &mut bytes).unwrap();
    drop(fixture);
    drop(captured);
    let traps = tempfile::tempdir().unwrap();
    let marker = traps.path().join("unexpected-call");
    for name in ["git", "git-lfs", "curl", "ssh", "credential-helper"] {
        let path = traps.path().join(name);
        std::fs::write(
            &path,
            format!(
                "#!/bin/sh\nprintf 'called\\n' >> '{}'\nexit 99\n",
                marker.display()
            ),
        )
        .unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700)).unwrap();
    }
    let config = traps.path().join("gitconfig");
    std::fs::write(
        &config,
        format!(
            "[credential]\n helper = {}\n[filter \"lfs\"]\n required = true\n smudge = {}\n",
            traps.path().join("credential-helper").display(),
            traps.path().join("git-lfs").display()
        ),
    )
    .unwrap();
    // SAFETY: this test runs alone in its exact-filtered child process.
    unsafe {
        std::env::set_var("PATH", traps.path());
        std::env::set_var("GIT_CONFIG_GLOBAL", &config);
        std::env::set_var("GIT_ASKPASS", traps.path().join("credential-helper"));
        std::env::set_var("AIPERF_HARBOR_TOKEN", "ambient-credential-must-not-be-read");
    }
    let restored = read_archive(
        InputFormat::V2,
        bytes.as_slice(),
        &reference(&receipt),
        &receipt,
    )
    .unwrap();
    assert_eq!(
        restored
            .reacquire(limits())
            .unwrap()
            .keys()
            .copied()
            .collect::<Vec<_>>(),
        [1, 7]
    );
    assert!(!marker.exists());
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
    assert!(
        !String::from_utf8_lossy(restored.manifest_bytes())
            .contains("ambient-credential-must-not-be-read")
    );
}

#[test]
fn complete_release_v1_manifest_archive_and_oci_wire_bytes_are_unchanged() {
    #[derive(serde::Serialize)]
    #[serde(rename_all = "camelCase")]
    struct OriginalManifest<'a> {
        schema: &'static str,
        config: &'a aiperf_eval::source::inputs::InputFile,
        lock: &'a aiperf_eval::source::inputs::InputFile,
        prepared_images: &'a aiperf_eval::source::inputs::InputFile,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        compose_overlays: Vec<aiperf_eval::source::inputs::InputFile>,
        lock_sha256: &'a str,
        sources: &'a [aiperf_eval::source::inputs::SourceRoot],
        entries: &'a [InputEntry],
    }
    let author = tempfile::tempdir().unwrap();
    let path = author.path().join("authored.yaml");
    std::fs::write(&path, b"services: {}\n").unwrap();
    let captured_overlay =
        aiperf_eval::source::inputs::capture_compose_overlays(&[path], limits()).unwrap();
    assert_eq!(captured_overlay[0].source, "compose-overlays/00000000.yaml");
    assert_eq!(captured_overlay[0].bytes, b"services: {}\n");
    drop(author);
    for overlays in [Vec::new(), captured_overlay] {
        let (captured, _) = fixture_with_overlays(b"schema: aiperf.eval/2\n", &overlays);
        let manifest = captured.manifest();
        let expected = serde_json::to_vec(&OriginalManifest {
            schema: aiperf_eval::source::inputs::INPUT_SCHEMA,
            config: manifest.config(),
            lock: manifest.lock(),
            prepared_images: manifest.prepared_images(),
            compose_overlays: manifest.compose_overlays().to_vec(),
            lock_sha256: manifest.lock_sha256(),
            sources: manifest.sources(),
            entries: manifest.entries(),
        })
        .unwrap();
        assert_eq!(captured.manifest_bytes(), expected);
        let mut bytes = Vec::new();
        let receipt = write_archive(&captured, &mut bytes).unwrap();
        let (original, original_receipt) = rewrite(&bytes, |members| members[0].bytes = expected);
        assert_eq!(bytes, original);
        assert_eq!(receipt, original_receipt);
        let metadata = aiperf_eval::source::inputs::oci::InputArtifactMetadata::from_archive(
            InputFormat::V1,
            &receipt,
        )
        .unwrap();
        assert_eq!(
            metadata.config_bytes(),
            serde_json::to_vec(&receipt).unwrap()
        );
        let original_envelope = format!(
            "{{\"schemaVersion\":2,\"mediaType\":\"application/vnd.oci.image.manifest.v1+json\",\"artifactType\":\"application/vnd.nvidia.aiperf.eval-input.v1\",\"config\":{{\"mediaType\":\"application/vnd.nvidia.aiperf.eval-input.config.v1+json\",\"digest\":\"sha256:{:x}\",\"size\":{}}},\"layers\":[{{\"mediaType\":\"application/vnd.nvidia.aiperf.eval-input.v1.tar+gzip\",\"digest\":\"sha256:{}\",\"size\":{}}}]}}",
            Sha256::digest(metadata.config_bytes()),
            metadata.config_bytes().len(),
            receipt.compressed_sha256,
            receipt.compressed_bytes
        );
        assert_eq!(metadata.manifest_bytes(), original_envelope.as_bytes());
    }
}

#[test]
fn envelope_and_archive_and_lock_versions_must_agree() {
    let (complete, complete_lock) = fixture();
    let selected = SelectedFixture::new("https://example.invalid")
        .capture()
        .unwrap();
    for captured in [complete, selected] {
        let mut bytes = Vec::new();
        let receipt = write_archive(&captured, &mut bytes).unwrap();
        for format in [InputFormat::V1, InputFormat::V2] {
            let metadata = aiperf_eval::source::inputs::oci::InputArtifactMetadata::from_archive(
                format, &receipt,
            )
            .unwrap();
            let reference = EvalInput {
                manifest_digest: metadata.manifest_digest(),
                ..reference(&receipt)
            };
            let result = aiperf_eval::source::inputs::oci::InputArtifactManifest::verify(
                &reference,
                metadata.manifest_bytes(),
            )
            .unwrap()
            .verify_config(metadata.config_bytes())
            .unwrap()
            .acquire(bytes.as_slice());
            assert_eq!(result.is_ok(), captured.format() == format);
        }
        let (confused, receipt) = rewrite(&bytes, |members| {
            let mut manifest: serde_json::Value =
                serde_json::from_slice(&members[0].bytes).unwrap();
            manifest["schema"] = json!(aiperf_eval::source::inputs::INPUT_SCHEMA);
            manifest["datasetFiles"] = json!([]);
            members[0].bytes = serde_json::to_vec(&manifest).unwrap();
        });
        assert!(
            read_archive(
                InputFormat::V1,
                confused.as_slice(),
                &reference(&receipt),
                &receipt
            )
            .is_err()
        );
    }
    let selected = SelectedFixture::new("https://example.invalid")
        .capture()
        .unwrap();
    let mut bytes = Vec::new();
    write_archive(&selected, &mut bytes).unwrap();
    let replacement = complete_lock.to_json_bytes().unwrap();
    let (confused, receipt) = rewrite(&bytes, |members| {
        members
            .iter_mut()
            .find(|member| member.path == "harbor-lock.json")
            .unwrap()
            .bytes = replacement.clone();
        let mut manifest: serde_json::Value = serde_json::from_slice(&members[0].bytes).unwrap();
        let hash = format!("{:x}", Sha256::digest(&replacement));
        manifest["lock"]["bytes"] = json!(replacement.len());
        manifest["lock"]["sha256"] = json!(hash);
        manifest["lockSha256"] = json!(complete_lock.digest_sha256());
        for entry in manifest["entries"].as_array_mut().unwrap() {
            if entry["path"] == "harbor-lock.json" {
                entry["bytes"] = json!(replacement.len());
                entry["sha256"] = json!(hash);
            }
        }
        members[0].bytes = serde_json::to_vec(&manifest).unwrap();
    });
    assert!(
        read_archive(
            InputFormat::V2,
            confused.as_slice(),
            &reference(&receipt),
            &receipt
        )
        .is_err()
    );
}

#[tokio::test(flavor = "current_thread")]
async fn https_registry_publication_roundtrips_complete_bundle_and_refuses_changed_payloads() {
    let (captured, lock) = fixture();
    registry_roundtrip(captured, ExecutableDatasetLock::V1(lock)).await;
}

#[tokio::test(flavor = "current_thread")]
async fn https_registry_publication_roundtrips_sparse_selected_bundle() {
    let fixture = SelectedFixture::new("https://example.invalid");
    let captured = fixture.capture().unwrap();
    registry_roundtrip(captured, ExecutableDatasetLock::V2(fixture.lock)).await;
}

async fn registry_roundtrip(captured: AcquiredInputs, locked: ExecutableDatasetLock) {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let format = captured.format();
    let mut payload = Vec::new();
    let receipt = write_archive(&captured, &mut payload).unwrap();
    let metadata =
        aiperf_eval::source::inputs::oci::InputArtifactMetadata::from_archive(format, &receipt)
            .unwrap();
    let manifest = metadata.manifest_bytes().to_vec();
    let config = metadata.config_bytes().to_vec();
    let payload_for_publication = payload.clone();
    let expected_blobs = HashMap::from([
        (format!("sha256:{:x}", Sha256::digest(&config)), config),
        (format!("sha256:{}", receipt.compressed_sha256), payload),
    ]);
    let payload_digest = format!("sha256:{}", receipt.compressed_sha256);
    let rcgen::CertifiedKey { cert, key_pair } =
        rcgen::generate_simple_self_signed(vec!["127.0.0.1".into()]).unwrap();
    let tls = rustls::ServerConfig::builder_with_provider(Arc::new(
        rustls::crypto::aws_lc_rs::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .unwrap()
    .with_no_client_auth()
    .with_single_cert(
        vec![cert.der().clone()],
        rustls::pki_types::PrivatePkcs8KeyDer::from(key_pair.serialize_der()).into(),
    )
    .unwrap();
    let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(tls));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let corrupt = Arc::new(AtomicBool::new(false));
    let payload_requests = Arc::new(AtomicUsize::new(0));
    let writes = Arc::new(AtomicUsize::new(0));
    let server_writes = writes.clone();
    let server_corrupt = corrupt.clone();
    let server_payload_requests = payload_requests.clone();
    struct Server(tokio::task::JoinHandle<()>);
    impl Drop for Server {
        fn drop(&mut self) {
            self.0.abort();
        }
    }
    let _server = Server(tokio::spawn(async move {
        let mut blobs = HashMap::<String, Vec<u8>>::new();
        let mut uploaded_manifest = None;
        let mut upload = Vec::new();
        loop {
            let (stream, _) = listener.accept().await.unwrap();
            let Ok(mut stream) = acceptor.accept(stream).await else {
                continue;
            };
            let mut request = Vec::new();
            while !request.windows(4).any(|window| window == b"\r\n\r\n") {
                let mut buffer = [0_u8; 4096];
                let count = stream.read(&mut buffer).await.unwrap();
                if count == 0 {
                    break;
                }
                request.extend_from_slice(&buffer[..count]);
                assert!(request.len() <= 16 * 1024);
            }
            let header_end = request
                .windows(4)
                .position(|window| window == b"\r\n\r\n")
                .unwrap()
                + 4;
            let head = std::str::from_utf8(&request[..header_end]).unwrap();
            let mut lines = head.split("\r\n");
            let mut line = lines.next().unwrap().split_whitespace();
            let method = line.next().unwrap().to_owned();
            let target = line.next().unwrap().to_owned();
            let headers = lines
                .filter_map(|line| line.split_once(':'))
                .map(|(key, value)| (key.to_ascii_lowercase(), value.trim().to_owned()))
                .collect::<HashMap<_, _>>();
            let length: usize = headers
                .get("content-length")
                .map(|value| value.parse().unwrap())
                .unwrap_or(0);
            assert!(length <= 1024 * 1024);
            while request.len() < header_end + length {
                let mut buffer = [0; 4096];
                let count = stream.read(&mut buffer).await.unwrap();
                assert!(count > 0);
                request.extend_from_slice(&buffer[..count]);
            }
            let body = &request[header_end..header_end + length];
            let mut extra_headers = String::new();
            let (status, bytes) = if method != "GET"
                && headers.get("authorization").map(String::as_str)
                    != Some("Basic dXNlcjpwYXNzd29yZA==")
            {
                extra_headers = "WWW-Authenticate: Basic realm=\"fixture\"\r\n".into();
                (401, Vec::new())
            } else if method == "POST" {
                server_writes.fetch_add(1, Ordering::SeqCst);
                upload.clear();
                extra_headers = "Location: /v2/fixture/input/blobs/uploads/session\r\n".into();
                (202, Vec::new())
            } else if method == "PATCH" {
                server_writes.fetch_add(1, Ordering::SeqCst);
                upload.extend_from_slice(body);
                extra_headers = "Location: /v2/fixture/input/blobs/uploads/session\r\n".into();
                (202, Vec::new())
            } else if method == "PUT" && target.contains("/uploads/") {
                server_writes.fetch_add(1, Ordering::SeqCst);
                let digest = format!("sha256:{:x}", Sha256::digest(&upload));
                assert!(target.ends_with(&digest.replace(':', "%3A")) || target.ends_with(&digest));
                assert_eq!(expected_blobs.get(&digest), Some(&upload));
                blobs.insert(digest.clone(), std::mem::take(&mut upload));
                extra_headers = format!("Docker-Content-Digest: {digest}\r\n");
                (201, Vec::new())
            } else if method == "PUT" {
                server_writes.fetch_add(1, Ordering::SeqCst);
                assert_eq!(body, manifest);
                uploaded_manifest = Some(body.to_vec());
                extra_headers = format!(
                    "Docker-Content-Digest: sha256:{:x}\r\n",
                    Sha256::digest(body)
                );
                (201, Vec::new())
            } else if target.starts_with("/v2/fixture/input/manifests/") {
                uploaded_manifest
                    .as_ref()
                    .map(|bytes| (200, bytes.clone()))
                    .unwrap_or((404, Vec::new()))
            } else if let Some(digest) = target.strip_prefix("/v2/fixture/input/blobs/") {
                if let Some(bytes) = blobs.get(digest) {
                    let mut bytes = bytes.clone();
                    if digest == payload_digest {
                        server_payload_requests.fetch_add(1, Ordering::SeqCst);
                        if server_corrupt.load(Ordering::SeqCst) {
                            bytes[0] ^= 1;
                        }
                    }
                    (200, bytes)
                } else {
                    (404, Vec::new())
                }
            } else {
                (404, Vec::new())
            };
            let head = format!(
                "HTTP/1.1 {status} Fixture\r\nContent-Length: {}\r\nConnection: close\r\n{extra_headers}\r\n",
                bytes.len()
            );
            stream.write_all(head.as_bytes()).await.unwrap();
            let _ = stream.write_all(&bytes).await;
            let _ = stream.shutdown().await;
        }
    }));
    let reference = EvalInput {
        repository: format!("{address}/fixture/input"),
        manifest_digest: metadata.manifest_digest(),
        ..reference(&receipt)
    };
    let pem = cert.pem();
    let timeout = std::time::Duration::from_secs(10);
    let credential_file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        credential_file.path(),
        serde_json::to_vec(
            &json!({"auths":{format!("https://{address}"):{"auth":"dXNlcjpwYXNzd29yZA=="}}}),
        )
        .unwrap(),
    )
    .unwrap();
    let credentials = || {
        crate::oci::RegistryCredentials::from_file(
            credential_file.path(),
            &format!("https://{address}"),
            &[],
        )
        .unwrap()
    };
    let mut invalid_payload = payload_for_publication.clone();
    invalid_payload[0] ^= 1;
    assert!(
        aiperf_eval::source::inputs::registry::publish(
            &reference,
            format,
            &receipt,
            std::io::Cursor::new(&invalid_payload),
            Some(credentials()),
            Some(pem.as_bytes()),
            timeout
        )
        .await
        .is_err()
    );
    assert_eq!(writes.load(Ordering::SeqCst), 0);
    for _ in 0..2 {
        let published = aiperf_eval::source::inputs::registry::publish(
            &reference,
            format,
            &receipt,
            std::io::Cursor::new(&payload_for_publication),
            Some(credentials()),
            Some(pem.as_bytes()),
            timeout,
        )
        .await
        .unwrap();
        assert_eq!(published.reference, reference);
        assert_eq!(published.harbor_lock, locked);
        assert_eq!(published.input_manifest, *captured.manifest());
        assert_eq!(published.archive, receipt);
        assert_eq!(
            published.payload.digest(),
            format!("sha256:{}", receipt.compressed_sha256)
        );
        assert_ne!(published.config.digest(), reference.manifest_digest);
        assert_ne!(published.config.digest(), published.payload.digest());
    }
    assert_eq!(
        writes.load(Ordering::SeqCst),
        7,
        "digest adoption must not upload again"
    );
    payload_requests.store(0, Ordering::SeqCst);
    let acquired = aiperf_eval::source::inputs::registry::acquire(
        &reference,
        None,
        Some(pem.as_bytes()),
        timeout,
    )
    .await
    .unwrap();
    assert_eq!(acquired.lock(), &locked);
    assert_eq!(
        acquired.config_bytes().unwrap(),
        captured.config_bytes().unwrap()
    );
    assert_eq!(payload_requests.load(Ordering::SeqCst), 1);
    let wrong_manifest = EvalInput {
        manifest_digest: format!("sha256:{}", "0".repeat(64)),
        ..reference.clone()
    };
    assert!(
        aiperf_eval::source::inputs::registry::acquire(
            &wrong_manifest,
            None,
            Some(pem.as_bytes()),
            timeout
        )
        .await
        .is_err()
    );
    let wrong_input = EvalInput {
        input_manifest_sha256: "0".repeat(64),
        ..reference.clone()
    };
    assert!(
        aiperf_eval::source::inputs::registry::acquire(
            &wrong_input,
            None,
            Some(pem.as_bytes()),
            timeout
        )
        .await
        .is_err()
    );
    assert_eq!(
        payload_requests.load(Ordering::SeqCst),
        1,
        "input identity must be checked before downloading the payload"
    );
    corrupt.store(true, Ordering::SeqCst);
    assert!(
        aiperf_eval::source::inputs::registry::acquire(
            &reference,
            None,
            Some(pem.as_bytes()),
            timeout
        )
        .await
        .is_err()
    );
    assert_eq!(payload_requests.load(Ordering::SeqCst), 2);
}

#[test]
fn complete_lock_roundtrip_preserves_origins_raw_trees_modes_and_empty_directories() {
    let (captured, lock) = fixture();
    let manifest: serde_json::Value = serde_json::from_slice(captured.manifest_bytes()).unwrap();
    assert!(manifest.get("composeOverlays").is_none());
    assert!(captured.compose_overlays().unwrap().is_empty());
    let mut first = Vec::new();
    let receipt = write_archive(&captured, &mut first).unwrap();
    let mut second = Vec::new();
    assert_eq!(write_archive(&captured, &mut second).unwrap(), receipt);
    assert_eq!(first, second);
    let metadata = aiperf_eval::source::inputs::oci::InputArtifactMetadata::from_archive(
        InputFormat::V1,
        &receipt,
    )
    .unwrap();
    let reference = EvalInput {
        manifest_digest: metadata.manifest_digest(),
        ..reference(&receipt)
    };
    let acquired = aiperf_eval::source::inputs::oci::InputArtifactManifest::verify(
        &reference,
        metadata.manifest_bytes(),
    )
    .unwrap()
    .verify_config(metadata.config_bytes())
    .unwrap()
    .acquire(first.as_slice())
    .unwrap();
    assert_eq!(
        acquired.lock(),
        &aiperf_eval::model::wire::executable_dataset::ExecutableDatasetLock::V1(lock.clone())
    );
    assert_eq!(acquired.config_bytes().unwrap(), b"schema: aiperf.eval/2\n");
    assert_eq!(acquired.manifest().sources().len(), 2);
    assert_eq!(
        lock.select(&["alpha".into()], None)
            .unwrap()
            .ordinals()
            .len(),
        1
    );
    let tasks = acquired.reacquire(limits()).unwrap();
    for ((ordinal, task), member) in tasks.iter().zip(lock.members()) {
        assert_eq!(*ordinal, member.ordinal);
        assert_eq!(task.report.source_digest, member.source_digest);
        assert_eq!(
            task.report.normalized_digest,
            member.normalized_package_digest
        );
    }
    let source = HarborSource::pinned_git(URL, COMMIT, "benchmarks/alpha/task.toml").unwrap();
    let artifact = acquired
        .source_acquirer()
        .acquire_artifact(&source)
        .unwrap();
    assert!(artifact.contains_path("empty/nested"));
    assert_eq!(artifact.read("unused.md").unwrap(), b"retained raw bytes\n");
    assert_eq!(artifact.read("line\nbreak").unwrap(), b"newline path\n");
    let materialized = tempfile::tempdir().unwrap();
    artifact.materialize_into(materialized.path()).unwrap();
    assert!(materialized.path().join("empty/nested").is_dir());
    assert_ne!(
        std::fs::metadata(materialized.path().join("tests/test.sh"))
            .unwrap()
            .permissions()
            .mode()
            & 0o111,
        0
    );
    let unknown = HarborSource::pinned_git(
        URL,
        "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
        "benchmarks/alpha/task.toml",
    )
    .unwrap();
    assert!(
        acquired
            .source_acquirer()
            .acquire_artifact(&unknown)
            .is_err()
    );
}

#[test]
fn ordered_overlay_roundtrip_preserves_exact_bytes_duplicates_and_force_build() {
    let author = tempfile::tempdir().unwrap();
    let first = author.path().join("first.yaml");
    let second = author.path().join("second.yaml");
    let first_bytes = b"# exact CRLF\r\nservices:\r\n  main: {image: first}\r\n";
    let second_bytes = b"services:\n  main: {image: second}\n# trailing whitespace  \n";
    std::fs::write(&first, first_bytes).unwrap();
    std::fs::write(&second, second_bytes).unwrap();
    let overlays = aiperf_eval::source::inputs::capture_compose_overlays(
        &[first.clone(), second, first],
        limits(),
    )
    .unwrap();
    let config = b"schema: aiperf.eval/2\nsandbox:\n  force_build: true\n  extra_docker_compose: [first.yaml, second.yaml, first.yaml]\n";
    let (captured, _) = fixture_with_overlays(config, &overlays);
    drop(author);
    let mut bytes = Vec::new();
    let receipt = write_archive(&captured, &mut bytes).unwrap();
    let acquired = read_archive(
        InputFormat::V1,
        bytes.as_slice(),
        &reference(&receipt),
        &receipt,
    )
    .unwrap();
    assert_eq!(acquired.config_bytes().unwrap(), config);
    let decoded = acquired.compose_overlays().unwrap();
    assert_eq!(decoded, overlays);
    assert_eq!(decoded[0].bytes, first_bytes);
    assert_eq!(decoded[1].bytes, second_bytes);
    assert_eq!(decoded[2].bytes, first_bytes);
    assert_eq!(decoded[2].source, "compose-overlays/00000002.yaml");
    assert_eq!(acquired.manifest().compose_overlays().len(), 3);
    assert_eq!(
        v1_lock(&acquired)
            .select(&["alpha".into()], None)
            .unwrap()
            .ordinals(),
        &[0]
    );
    for mutation in ["changed", "missing", "unordered", "unknown", "unowned"] {
        let (tampered, receipt) = rewrite(&bytes, |members| {
            let mut manifest: serde_json::Value =
                serde_json::from_slice(&members[0].bytes).unwrap();
            match mutation {
                "changed" => {
                    members
                        .iter_mut()
                        .find(|member| member.path == "compose-overlays/00000001.yaml")
                        .unwrap()
                        .bytes[0] ^= 1
                }
                "missing" => {
                    members.retain(|member| member.path != "compose-overlays/00000002.yaml")
                }
                "unordered" => manifest["composeOverlays"]
                    .as_array_mut()
                    .unwrap()
                    .swap(0, 1),
                "unknown" => {
                    manifest["composeOverlays"][0]["hostPath"] = json!("private-host-canary")
                }
                "unowned" => {
                    manifest["composeOverlays"].as_array_mut().unwrap().pop();
                }
                _ => unreachable!(),
            }
            members[0].bytes = serde_json::to_vec(&manifest).unwrap();
        });
        assert!(
            read_archive(
                InputFormat::V1,
                tampered.as_slice(),
                &reference(&receipt),
                &receipt
            )
            .is_err(),
            "{mutation}"
        );
    }
}

#[test]
fn overlay_acquisition_refuses_missing_links_and_existing_source_bounds() {
    let author = tempfile::tempdir().unwrap();
    let path = author.path().join("overlay.yaml");
    let missing = author.path().join("missing.yaml");
    std::fs::write(&path, b"services: {}\n").unwrap();
    assert!(
        aiperf_eval::source::inputs::capture_compose_overlays(&[path.clone(), missing], limits())
            .is_err()
    );
    let link = author.path().join("link.yaml");
    std::os::unix::fs::symlink(&path, &link).unwrap();
    assert!(aiperf_eval::source::inputs::capture_compose_overlays(&[link], limits()).is_err());
    assert!(
        aiperf_eval::source::inputs::capture_compose_overlays(
            std::slice::from_ref(&path),
            HarborDatasetSourceLimits {
                bytes: 1,
                entries: 100
            }
        )
        .is_err()
    );
    assert!(
        aiperf_eval::source::inputs::capture_compose_overlays(
            &[path.clone(), path.clone()],
            HarborDatasetSourceLimits {
                bytes: 1024,
                entries: 1
            }
        )
        .is_err()
    );
    assert!(
        aiperf_eval::source::inputs::capture_compose_overlays(
            &[path.clone(), path],
            HarborDatasetSourceLimits {
                bytes: 16,
                entries: 2
            }
        )
        .is_err()
    );
}

struct Member {
    path: String,
    kind: tar::EntryType,
    mode: u32,
    bytes: Vec<u8>,
}
fn rewrite(input: &[u8], mutate: impl FnOnce(&mut Vec<Member>)) -> (Vec<u8>, ArchiveReceipt) {
    let mut archive = tar::Archive::new(GzDecoder::new(input));
    let mut members = archive
        .entries()
        .unwrap()
        .map(|entry| {
            let mut entry = entry.unwrap();
            let path = String::from_utf8(entry.path_bytes().to_vec()).unwrap();
            let kind = entry.header().entry_type();
            let mode = entry.header().mode().unwrap();
            let mut bytes = Vec::new();
            entry.read_to_end(&mut bytes).unwrap();
            Member {
                path,
                kind,
                mode,
                bytes,
            }
        })
        .collect::<Vec<_>>();
    mutate(&mut members);
    let manifest = members
        .iter()
        .find(|entry| entry.path == MANIFEST_PATH)
        .unwrap()
        .bytes
        .clone();
    let mut tar = tar::Builder::new(Vec::new());
    for member in &members {
        let mut header = tar::Header::new_gnu();
        header.set_entry_type(member.kind);
        header.set_mode(member.mode);
        header.set_uid(0);
        header.set_gid(0);
        header.set_mtime(0);
        header.set_size(member.bytes.len() as u64);
        header.set_cksum();
        tar.append_data(&mut header, &member.path, member.bytes.as_slice())
            .unwrap();
    }
    tar.finish().unwrap();
    let expanded = tar.into_inner().unwrap();
    let mut gzip = GzBuilder::new()
        .mtime(0)
        .operating_system(255)
        .write(Vec::new(), Compression::default());
    gzip.write_all(&expanded).unwrap();
    let compressed = gzip.finish().unwrap();
    let receipt = ArchiveReceipt {
        compressed_sha256: format!("{:x}", Sha256::digest(&compressed)),
        compressed_bytes: compressed.len() as u64,
        expanded_bytes: expanded.len() as u64,
        entries: members.len() as u32,
        input_manifest_sha256: format!("{:x}", Sha256::digest(&manifest)),
    };
    (compressed, receipt)
}

#[test]
fn changed_unselected_raw_source_is_rejected_even_with_matching_payload_inventory() {
    let (captured, _) = fixture();
    let mut bytes = Vec::new();
    write_archive(&captured, &mut bytes).unwrap();
    let (bytes, receipt) = rewrite(&bytes, |members| {
        let target = "sources/00000001/unused.md";
        let replacement = b"unselected raw corruption\n";
        members
            .iter_mut()
            .find(|entry| entry.path == target)
            .unwrap()
            .bytes = replacement.to_vec();
        let mut manifest: InputManifest = serde_json::from_slice(&members[0].bytes).unwrap();
        let InputManifest::V1 { entries, .. } = &mut manifest else {
            panic!("V1 fixture")
        };
        for entry in entries {
            if let InputEntry::File {
                path,
                bytes,
                sha256,
                ..
            } = entry
                && path == target
            {
                *bytes = replacement.len() as u64;
                *sha256 = format!("{:x}", Sha256::digest(replacement));
            }
        }
        members[0].bytes = serde_json::to_vec(&manifest).unwrap();
    });
    let error = read_archive(
        InputFormat::V1,
        bytes.as_slice(),
        &reference(&receipt),
        &receipt,
    )
    .err()
    .unwrap()
    .to_string();
    assert!(error.contains("raw source digest"), "{error}");
}

#[test]
fn stream_error_details_are_not_retained_in_debug_or_error_sources() {
    struct FailedStream;
    impl Read for FailedStream {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("private-stream-error-canary"))
        }
    }
    let (captured, _) = fixture();
    let receipt = write_archive(&captured, std::io::sink()).unwrap();
    let error = read_archive(
        InputFormat::V1,
        FailedStream,
        &reference(&receipt),
        &receipt,
    )
    .err()
    .unwrap();
    assert!(!format!("{error:?} {error}").contains("private-stream-error-canary"));
    assert!(std::error::Error::source(&error).is_none());
}

#[test]
fn manifest_path_aliases_and_unknown_fields_are_refused_without_content_echo() {
    let (captured, _) = fixture();
    let mut original = Vec::new();
    write_archive(&captured, &mut original).unwrap();
    for case in 0..3 {
        let (bytes, receipt) = rewrite(&original, |members| {
            let mut manifest: serde_json::Value =
                serde_json::from_slice(&members[0].bytes).unwrap();
            match case {
                0 => manifest["entries"][0]["path"] = "../private-path-canary".into(),
                1 => manifest["entries"][0]["path"] = "sources//aliased".into(),
                _ => manifest["privateToken"] = "private-content-canary".into(),
            }
            members[0].bytes = serde_json::to_vec(&manifest).unwrap();
        });
        let error = read_archive(
            InputFormat::V1,
            bytes.as_slice(),
            &reference(&receipt),
            &receipt,
        )
        .err()
        .unwrap()
        .to_string();
        assert!(!error.contains("private-path-canary"));
        assert!(!error.contains("private-content-canary"));
    }
}

#[test]
fn truncation_identity_changes_and_mode_substitution_are_refused() {
    let (captured, _) = fixture();
    let mut bytes = Vec::new();
    let receipt = write_archive(&captured, &mut bytes).unwrap();
    for length in [0, bytes.len() / 2, bytes.len() - 1] {
        assert!(
            read_archive(
                InputFormat::V1,
                &bytes[..length],
                &reference(&receipt),
                &receipt
            )
            .is_err()
        );
    }
    for changed in [
        ArchiveReceipt {
            compressed_sha256: "0".repeat(64),
            ..receipt.clone()
        },
        ArchiveReceipt {
            input_manifest_sha256: "0".repeat(64),
            ..receipt.clone()
        },
        ArchiveReceipt {
            expanded_bytes: receipt.expanded_bytes + 1,
            ..receipt.clone()
        },
    ] {
        assert!(
            read_archive(
                InputFormat::V1,
                bytes.as_slice(),
                &reference(&changed),
                &changed
            )
            .is_err()
        );
    }
    let (changed, receipt) = rewrite(&bytes, |members| {
        members
            .iter_mut()
            .find(|member| member.path == "sources/00000000/unused.md")
            .unwrap()
            .mode = 0o755;
    });
    assert!(
        read_archive(
            InputFormat::V1,
            changed.as_slice(),
            &reference(&receipt),
            &receipt
        )
        .is_err()
    );
}

#[test]
fn payload_bounds_extra_members_links_and_trailing_gzip_are_refused() {
    let (captured, _) = fixture();
    let mut bytes = Vec::new();
    let receipt = write_archive(&captured, &mut bytes).unwrap();
    for reference in [
        EvalInput {
            max_compressed_bytes: receipt.compressed_bytes - 1,
            ..reference(&receipt)
        },
        EvalInput {
            max_expanded_bytes: receipt.expanded_bytes - 1,
            ..reference(&receipt)
        },
        EvalInput {
            max_entries: receipt.entries - 1,
            ..reference(&receipt)
        },
    ] {
        assert!(read_archive(InputFormat::V1, bytes.as_slice(), &reference, &receipt).is_err());
    }
    let (extra, extra_receipt) = rewrite(&bytes, |members| {
        members.push(Member {
            path: "extra".into(),
            kind: tar::EntryType::Regular,
            mode: 0o644,
            bytes: Vec::new(),
        })
    });
    assert!(
        read_archive(
            InputFormat::V1,
            extra.as_slice(),
            &reference(&extra_receipt),
            &extra_receipt
        )
        .is_err()
    );
    let (linked, linked_receipt) = rewrite(&bytes, |members| {
        let member = members
            .iter_mut()
            .find(|entry| entry.path == "sources/00000000/unused.md")
            .unwrap();
        member.kind = tar::EntryType::Symlink;
        member.bytes.clear();
    });
    assert!(
        read_archive(
            InputFormat::V1,
            linked.as_slice(),
            &reference(&linked_receipt),
            &linked_receipt
        )
        .is_err()
    );
    bytes.extend_from_slice(b"private-trailing-canary");
    let receipt = ArchiveReceipt {
        compressed_bytes: bytes.len() as u64,
        compressed_sha256: format!("{:x}", Sha256::digest(&bytes)),
        ..receipt
    };
    let error = read_archive(
        InputFormat::V1,
        bytes.as_slice(),
        &reference(&receipt),
        &receipt,
    )
    .err()
    .unwrap()
    .to_string();
    assert!(!error.contains("private-trailing-canary"));
}
