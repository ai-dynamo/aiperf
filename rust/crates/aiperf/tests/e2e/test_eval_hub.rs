// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Native CLI discovery/download with a controlled Hub and no vendored production corpus.

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    io::{Read, Write},
    net::TcpListener,
    process::Command,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
    time::Duration,
};

pub(super) struct Hub {
    url: String,
    pub(super) calls: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<()>>,
}
impl Drop for Hub {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
fn archive(instruction: Option<&str>) -> (Vec<u8>, String) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures/harbor_samples/swe-style/known-good");
    let mut files = BTreeMap::new();
    for name in [
        "task.toml",
        "instruction.md",
        "environment/Dockerfile",
        "environment/buggy.txt",
        "environment/case.txt",
        "solution/gold.txt",
        "tests/test.sh",
    ] {
        files.insert(name, std::fs::read(root.join(name)).unwrap());
    }
    let manifest = String::from_utf8(files["task.toml"].clone()).unwrap();
    files.insert(
        "task.toml",
        manifest
            .replace(
                "[environment]\n",
                "[environment]\ncpus = 0.5\nmemory = '0G'\nstorage = '-1M'\n",
            )
            .replace("workdir = \"/work\"\n", "")
            .into_bytes(),
    );
    let dockerfile = String::from_utf8(files["environment/Dockerfile"].clone()).unwrap();
    files.insert(
        "environment/Dockerfile",
        dockerfile
            .replace("WORKDIR /work", "WORKDIR /app")
            .into_bytes(),
    );
    if let Some(instruction) = instruction {
        files.insert("instruction.md", instruction.as_bytes().to_vec());
    }
    files.insert(
        "environment/fake-image.json",
        serde_json::to_vec(
            &json!({"task": "hub-fixture", "workdir": "/app", "files": {"answer.txt": "41"}}),
        )
        .unwrap(),
    );
    files.insert(
        "tests/fake-expect.json",
        serde_json::to_vec(&json!({"answer.txt": "42"})).unwrap(),
    );
    let mut hash = Sha256::new();
    let mut archive = tar::Builder::new(flate2::write::GzEncoder::new(
        Vec::new(),
        flate2::Compression::default(),
    ));
    for (name, bytes) in files {
        hash.update(name.as_bytes());
        hash.update([0]);
        hash.update(format!("{:x}", Sha256::digest(&bytes)).as_bytes());
        hash.update(b"\n");
        let mut header = tar::Header::new_gnu();
        header.set_size(bytes.len() as u64);
        header.set_mode(0o755);
        header.set_cksum();
        archive
            .append_data(&mut header, name, bytes.as_slice())
            .unwrap();
    }
    (
        archive.into_inner().unwrap().finish().unwrap(),
        format!("{:x}", hash.finalize()),
    )
}
fn hub() -> Hub {
    hub_with_second_task(false)
}
pub(super) fn hub_with_second_task(is_second_runnable: bool) -> Hub {
    hub_with_first_name(is_second_runnable, "first")
}

fn hub_with_first_name(is_second_runnable: bool, first_name: &'static str) -> Hub {
    hub_with_legacy_tasks(is_second_runnable, first_name, Vec::new())
}

fn hub_with_legacy_tasks(
    is_second_runnable: bool,
    first_name: &'static str,
    legacy_tasks: Vec<Value>,
) -> Hub {
    let (second_archive, second_hash) = if is_second_runnable {
        archive(Some("cancel-target: write the answer."))
    } else {
        (Vec::new(), "f".repeat(64))
    };
    let (archive, hash) = archive(None);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let stop = Arc::new(AtomicBool::new(false));
    let calls = Arc::new(AtomicUsize::new(0));
    let stop_worker = Arc::clone(&stop);
    let calls_worker = Arc::clone(&calls);
    let thread = thread::spawn(move || {
        while !stop_worker.load(Ordering::SeqCst) {
            let (mut socket, _) = match listener.accept() {
                Ok(pair) => pair,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5));
                    continue;
                }
                Err(error) => panic!("Hub accept: {error}"),
            };
            socket
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut bytes = Vec::new();
            let mut buffer = [0_u8; 4096];
            loop {
                let count = socket.read(&mut buffer).unwrap();
                assert!(count != 0);
                bytes.extend_from_slice(&buffer[..count]);
                if bytes.windows(4).any(|window| window == b"\r\n\r\n") {
                    break;
                }
            }
            let header_end = bytes
                .windows(4)
                .position(|window| window == b"\r\n\r\n")
                .unwrap()
                + 4;
            let length = String::from_utf8_lossy(&bytes[..header_end])
                .lines()
                .filter_map(|line| line.split_once(':'))
                .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
                .map(|(_, length)| length.trim().parse::<usize>().unwrap())
                .unwrap_or(0);
            while bytes.len() < header_end + length {
                let count = socket.read(&mut buffer).unwrap();
                assert!(count != 0);
                bytes.extend_from_slice(&buffer[..count]);
            }
            let request = String::from_utf8_lossy(&bytes);
            let path = request
                .lines()
                .next()
                .unwrap()
                .split_whitespace()
                .nth(1)
                .unwrap();
            calls_worker.fetch_add(1, Ordering::SeqCst);
            let value = if path.starts_with("/rest/v1/dataset?") {
                if path.contains("select=version") {
                    json!([])
                } else {
                    json!([{"name":"simple-fixture","version":"1","description":"controlled","dataset_task":[{"count":legacy_tasks.len()}]}])
                }
            } else if path == "/rest/v1/rpc/get_dataset" {
                json!({"name":"simple-fixture","version":"1","tasks":legacy_tasks})
            } else if path.starts_with("/rest/v1/package?") {
                json!([{"name":"suite","org":{"name":"example"}}])
            } else if path.starts_with("/rest/v1/dataset_version_tag?") {
                json!([{"dataset_version":{"id":"dataset","content_hash":"e".repeat(64),"revision":1}}])
            } else if path.starts_with("/rest/v1/dataset_version_task?") {
                json!([{"task_version_id":"one","task_version":{"content_hash":hash,"package":{"name":first_name,"org":{"name":"example"}}}},{"task_version_id":"two","task_version":{"content_hash":second_hash,"package":{"name":"second","org":{"name":"example"}}}}])
            } else if path.starts_with("/rest/v1/dataset_version_file?") {
                json!([])
            } else if path == "/rest/v1/rpc/resolve_task_version" {
                let body: Value = serde_json::from_slice(&bytes[header_end..]).unwrap();
                if body["p_name"] == "second" {
                    assert!(is_second_runnable, "unselected task must not be acquired");
                    json!({"id":"two","archive_path":"example/second/hash/dist.tar.gz","content_hash":second_hash})
                } else {
                    assert_eq!(body["p_name"], first_name);
                    json!({"id":"one","archive_path":"example/first/hash/dist.tar.gz","content_hash":hash})
                }
            } else {
                Value::Null
            };
            let body = if path.starts_with("/storage/v1/object/") {
                if path.contains("/second/") {
                    second_archive.clone()
                } else {
                    archive.clone()
                }
            } else {
                assert!(!value.is_null(), "unexpected Hub path {path}");
                serde_json::to_vec(&value).unwrap()
            };
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            )
            .unwrap();
            socket.write_all(&body).unwrap();
        }
    });
    Hub {
        url,
        calls,
        stop,
        thread: Some(thread),
    }
}
pub(super) fn native(hub: &Hub, home: &std::path::Path) -> Command {
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .env("HOME", home)
        .env("AIPERF_CACHE_DIR", home.join("cache"))
        .env("HARBOR_SUPABASE_URL", &hub.url)
        .env_remove("HARBOR_API_KEY")
        .env_remove("HARBOR_SUPABASE_PUBLISHABLE_KEY");
    command
}

fn cli(hub: &Hub, home: &std::path::Path, args: &[&str]) -> Value {
    let output = native(hub, home)
        .args(["eval", "dataset"])
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("{error}: {}", String::from_utf8_lossy(&output.stdout)))
}

#[cfg(unix)]
#[test]
fn native_dataset_inspect_names_each_schema_dispatched_body_failure() {
    let hub = hub();
    let home = tempfile::tempdir().unwrap();
    for (index, schema) in [
        "harbor-dataset-lock-v1",
        "harbor-dataset-lock-v2",
        "harbor-dataset-metadata-lock-v1",
    ]
    .into_iter()
    .enumerate()
    {
        let path = home.path().join(format!("invalid-body-{index}.json"));
        let body = serde_json::to_vec(&json!({"schema": schema})).unwrap();
        std::fs::write(&path, &body).unwrap();
        let output = native(&hub, home.path())
            .args(["eval", "dataset", "inspect", "--lock"])
            .arg(&path)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(&path.display().to_string()), "{stderr}");
        assert!(stderr.contains("reading dataset lock"), "{stderr}");
        assert!(output.stdout.is_empty());
        assert_eq!(std::fs::read(&path).unwrap(), body);
    }
    assert_eq!(hub.calls.load(Ordering::SeqCst), 0);
}

#[test]
fn an_offline_snapshot_miss_names_the_real_cache_root_without_contacting_hub() {
    let hub = hub();
    let home = tempfile::tempdir().unwrap();
    // `AIPERF_CACHE_DIR` names the parent; the eval cache root is its `eval` child.
    let root = home.path().join("cache").join("eval");
    let output = native(&hub, home.path())
        .args(["eval", "dataset", "info", "acme/nowhere", "--offline"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    assert_eq!(
        String::from_utf8(output.stderr).unwrap(),
        format!(
            "aiperf: Harbor dataset source: --offline: no validated cached snapshot for selector \
             'acme/nowhere' under {}; run once online to populate the cache\n",
            root.display()
        )
    );
    assert_eq!(hub.calls.load(Ordering::SeqCst), 0);
}

#[test]
fn offline_snapshot_misses_resolve_relative_and_literal_tilde_cache_roots() {
    let hub = hub();
    let home = tempfile::tempdir().unwrap();
    // A relative `--cache-dir` resolves against the child's working directory, which the OS
    // reports physically; the logical tempdir path differs when a component is a symlink
    // (macOS `/var` vs `/private/var`).
    let base = home.path().canonicalize().unwrap();
    for relative in ["rel/cache", "~/cache"] {
        let output = native(&hub, home.path())
            .current_dir(home.path())
            .args([
                "eval",
                "dataset",
                "info",
                "acme/nowhere",
                "--offline",
                "--cache-dir",
                relative,
            ])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1));
        assert!(output.stdout.is_empty());
        assert_eq!(
            String::from_utf8(output.stderr).unwrap(),
            format!(
                "aiperf: Harbor dataset source: --offline: no validated cached snapshot for selector \
                 'acme/nowhere' under {}; run once online to populate the cache\n",
                base.join(relative).display()
            )
        );
    }
    assert_eq!(hub.calls.load(Ordering::SeqCst), 0);
}

#[test]
fn native_hub_root_filter_names_round_trip_through_offline_native_selection() {
    use aiperf_eval::model::wire::dataset::DatasetLockV2;
    use aiperf_eval::model::wire::import::source_name::git_task_cache_name;
    use aiperf_test_support::git_fixture::git;

    const URLS: [&str; 2] = [
        "https://example.invalid/hub-root-alpha.git",
        "https://example.invalid/hub-root-beta.git",
    ];
    const NAMES: [&str; 2] = ["authored-alpha", "authored-beta"];
    let home = tempfile::tempdir().unwrap();
    let repository = home.path().join("caller-local-checkout");
    std::fs::create_dir(&repository).unwrap();
    let (bytes, _) = archive(None);
    tar::Archive::new(flate2::read::GzDecoder::new(bytes.as_slice()))
        .unpack(&repository)
        .unwrap();
    git(&repository, &["init", "--quiet", "--object-format=sha1"]);
    git(&repository, &["add", "-A"]);
    git(
        &repository,
        &[
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            "commit",
            "--quiet",
            "-m",
            "Hub root task fixture",
        ],
    );
    let commit = git(&repository, &["rev-parse", "HEAD"]);
    let authored_commit = commit.to_ascii_uppercase();
    assert_ne!(authored_commit, commit);
    // Both authored URLs use the same local object tree. Neither caller-local
    // paths nor normalized acquisition refs may replace the authored identity.
    let hub = hub_with_legacy_tasks(
        false,
        "first",
        vec![
            json!({"name":NAMES[0],"git_url":URLS[0],"git_commit_id":authored_commit,"path":"."}),
            json!({"name":NAMES[1],"git_url":URLS[1],"git_commit_id":commit,"path":"."}),
            json!({"name":"authored-path","git_url":URLS[0],"git_commit_id":commit,"path":"tasks/path-control"}),
        ],
    );
    let info = cli(&hub, home.path(), &["info", "simple-fixture@1"]);
    let filters = [
        git_task_cache_name(URLS[0], Some(&authored_commit), "."),
        git_task_cache_name(URLS[1], Some(&commit), "."),
    ];
    assert_ne!(filters[0], filters[1]);
    assert_ne!(
        filters[0],
        git_task_cache_name(URLS[0], Some(&commit), "."),
        "uppercase authored refs must not become lowercase resolved-source names"
    );
    assert_eq!(
        info["task_names"],
        json!([
            {"ordinal":0,"name":NAMES[0],"filter_name":filters[0],"filter_name_source":"authored_git_task_id"},
            {"ordinal":1,"name":NAMES[1],"filter_name":filters[1],"filter_name_source":"authored_git_task_id"},
            {"ordinal":2,"name":"authored-path","filter_name":"path-control","filter_name_source":"path_basename"},
        ])
    );
    assert_eq!(info["warnings"], json!([]));
    assert_eq!(info["offline"], false);
    for ordinal in 0..2 {
        assert_eq!(
            info["release"]["members"][ordinal]["source"]["commit"],
            commit
        );
        assert_eq!(
            info["release"]["members"][ordinal]["root_filter_name"],
            filters[ordinal]
        );
    }
    let calls_before_offline_info = hub.calls.load(Ordering::SeqCst);
    let offline = cli(
        &hub,
        home.path(),
        &["info", "simple-fixture@1", "--offline"],
    );
    assert_eq!(offline["release"], info["release"]);
    assert_eq!(offline["task_names"], info["task_names"]);
    assert_eq!(offline["warnings"], json!([]));
    assert_eq!(offline["offline"], true);
    assert_eq!(
        hub.calls.load(Ordering::SeqCst),
        calls_before_offline_info,
        "offline info must not consult Hub"
    );

    let selections = [
        (vec!["-i", filters[0].as_str()], 0_usize),
        (vec!["-i", filters[1].as_str()], 1),
        (vec!["-x", filters[0].as_str(), "-x", "path-control"], 1),
    ];
    // Metadata info does not acquire task trees. Populate the verified prepared
    // sources online through explicit local mappings before testing offline
    // reuse; cold offline acquisition must retain its fail-closed cache policy.
    for (selection, _) in &selections {
        let mut command = native(&hub, home.path());
        command.args([
            "eval",
            "run",
            "-d",
            "simple-fixture@1",
            "--print-config",
            "-m",
            "fixture",
            "--url",
            "http://127.0.0.1:1",
        ]);
        for url in URLS {
            command
                .arg("--repository")
                .arg(format!("{url}={}", repository.display()));
        }
        let prepared = command.args(selection).output().unwrap();
        assert!(
            prepared.status.success(),
            "{}",
            String::from_utf8_lossy(&prepared.stderr)
        );
    }
    let calls = hub.calls.load(Ordering::SeqCst);
    // Copy the displayed filter_name values, not safe member names, into the
    // actual native shortcut. Print-config acquires sources, but never images
    // or a model; explicit repository mappings and --offline prohibit Git fetch.
    for (selection, ordinal) in selections {
        let mut command = native(&hub, home.path());
        command.args([
            "eval",
            "run",
            "-d",
            "simple-fixture@1",
            "--offline",
            "--print-config",
            "-m",
            "fixture",
            "--url",
            "http://127.0.0.1:1",
        ]);
        for url in URLS {
            command
                .arg("--repository")
                .arg(format!("{url}={}", repository.display()));
        }
        let printed = command.args(selection).output().unwrap();
        assert!(
            printed.status.success(),
            "{}",
            String::from_utf8_lossy(&printed.stderr)
        );
        let config: Value = serde_yaml::from_slice(&printed.stdout).unwrap();
        assert_eq!(config["dataset"]["tasks"], json!([NAMES[ordinal]]));
        assert_eq!(config["dataset"]["fetch"], false);
        assert_eq!(config["dataset"]["lock"], "dataset.lock.json");
        assert!(config["dataset"]["selected_ordinals"].is_null());
        let locks = std::fs::read_dir(home.path().join("cache/eval"))
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| {
                path.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("hub-lock-")
            })
            .map(|path| DatasetLockV2::from_json_bytes(&std::fs::read(path).unwrap()).unwrap())
            .collect::<Vec<_>>();
        let lock = locks
            .iter()
            .find(|lock| lock.selection().ordinals() == [ordinal as u32])
            .expect("print-config publishes its selected executable lock");
        assert_eq!(
            serde_json::to_value(lock.release()).unwrap(),
            info["release"]
        );
        assert_eq!(lock.acquired().len(), 1);
        assert_eq!(lock.acquired()[0].name, NAMES[ordinal]);
        assert_eq!(lock.acquired()[0].ordinal, ordinal as u32);
        assert_ne!(lock.acquired()[0].name, filters[ordinal]);
    }
    assert_eq!(
        hub.calls.load(Ordering::SeqCst),
        calls,
        "offline info and selection must not consult Hub"
    );
    // Successful Git-root download is intentionally not exercised here: download
    // has no --repository override, and metadata snapshots do not seed Git objects.
}

#[test]
fn native_hub_old_root_snapshot_discloses_fallback_in_info_and_download() {
    use aiperf_eval::model::wire::dataset::DatasetRelease;
    use aiperf_eval::model::wire::import::source_name::git_task_cache_name;
    use aiperf_eval::source::cache::CacheOptions;
    use aiperf_eval::source::hub::{
        HubClient,
        config::{HubConfig, Service},
    };
    use aiperf_eval::source::hub_cache::MetadataCache;
    use aiperf_eval::source::registry::{
        GitRefResolver, RegistryError,
        snapshot::{SnapshotStore, resolve_cached},
    };

    // Use the supported resolver/store seam to publish a genuinely valid old
    // release, not an edited digest or a guessed on-disk snapshot filename.
    struct OldSnapshots(MetadataCache);
    impl SnapshotStore for OldSnapshots {
        fn read(&self, key: &str) -> Result<Option<Vec<u8>>, RegistryError> {
            Ok(self.0.read(key).unwrap())
        }
        fn write(&self, key: &str, bytes: &[u8]) -> Result<(), RegistryError> {
            let mut snapshot: Value = serde_json::from_slice(bytes).unwrap();
            let release: DatasetRelease =
                serde_json::from_value(snapshot["dataset"]["release"].clone()).unwrap();
            let mut members = release.members().to_vec();
            for member in &mut members {
                assert!(member.root_filter_name.take().is_some());
            }
            let unfiltered = DatasetRelease::new(
                release.name().to_owned(),
                release.version().to_owned(),
                release.provenance().clone(),
                members,
                release.files().to_vec(),
                release.metrics().to_vec(),
            )
            .unwrap();
            snapshot["dataset"]["release"] = serde_json::to_value(unfiltered).unwrap();
            self.0
                .write(key, &serde_json::to_vec(&snapshot).unwrap())
                .unwrap();
            Ok(())
        }
    }
    struct NoRemoteRefs;
    impl GitRefResolver for NoRemoteRefs {
        fn resolve(&mut self, _: &str, _: &str) -> Result<String, RegistryError> {
            panic!("full authored commit must not resolve remote Git refs")
        }
    }
    const URL: &str = "https://example.invalid/old-root.git";
    let commit = "AB".repeat(20);
    let hub = hub_with_legacy_tasks(
        false,
        "first",
        vec![json!({"name":"safe-old-root","git_url":URL,"git_commit_id":commit,"path":"."})],
    );
    let home = tempfile::tempdir().unwrap();
    let mut config = HubConfig::anonymous().unwrap();
    config.legacy = Service::new(&hub.url, String::new()).unwrap();
    config.packages = config.legacy.clone();
    let client = HubClient::new(config).unwrap();
    let options = CacheOptions {
        root: home.path().join("cache/eval"),
        offline: false,
        allow_full_tree: true,
    };
    let store = OldSnapshots(MetadataCache::open(&options).unwrap());
    resolve_cached(
        &client,
        "simple-fixture@1",
        &mut NoRemoteRefs,
        &store,
        false,
    )
    .unwrap();
    let calls = hub.calls.load(Ordering::SeqCst);
    let info = cli(
        &hub,
        home.path(),
        &["info", "simple-fixture@1", "--offline"],
    );
    let fallback = git_task_cache_name(URL, Some(&commit.to_ascii_lowercase()), ".");
    assert_ne!(fallback, git_task_cache_name(URL, Some(&commit), "."));
    assert_eq!(info["offline"], true);
    assert_eq!(
        info["task_names"],
        json!([{"ordinal":0,"name":"safe-old-root","filter_name":fallback,"filter_name_source":"resolved_git_source"}])
    );
    assert!(
        info["release"]["members"][0]
            .get("root_filter_name")
            .is_none()
    );
    let warnings = info["warnings"].as_array().unwrap();
    assert_eq!(warnings.len(), 1);
    let warning = warnings[0].as_str().unwrap();
    assert!(warning.contains("snapshot lacks authored naming context"));
    assert!(warning.contains(&format!("0={fallback}")), "{warning}");
    // No selection is acquired: this covers download's warning before its
    // no-match refusal, without needing its unsupported repository override.
    let output = native(&hub, home.path())
        .args([
            "eval",
            "dataset",
            "download",
            "simple-fixture@1",
            "--offline",
            "-i",
            "safe-old-root",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains(&format!("warning: {warning}")), "{stderr}");
    assert!(
        stderr.contains("no dataset tasks matched selection"),
        "{stderr}"
    );
    assert_eq!(hub.calls.load(Ordering::SeqCst), calls);
}

#[test]
fn native_hub_discovery_info_and_selected_download_reuse_offline() {
    let hub = hub();
    let home = tempfile::tempdir().unwrap();
    let list = cli(&hub, home.path(), &["list"]);
    assert_eq!(list["datasets"].as_array().unwrap().len(), 2);
    let info = cli(&hub, home.path(), &["info", "simple-fixture@1"]);
    assert_eq!(info["release"]["name"], "simple-fixture");
    assert_eq!(info["task_names"], json!([]));
    assert_eq!(info["warnings"], json!([]));
    let package_info = cli(&hub, home.path(), &["info", "example/suite@latest"]);
    assert_eq!(
        package_info["task_names"],
        json!([
            {"ordinal":0,"name":"first","filter_name":"example/first","filter_name_source":"package_name"},
            {"ordinal":1,"name":"second","filter_name":"example/second","filter_name_source":"package_name"},
        ])
    );
    assert_eq!(package_info["warnings"], json!([]));
    let calls = hub.calls.load(Ordering::SeqCst);
    let offline_info = cli(
        &hub,
        home.path(),
        &["info", "example/suite@latest", "--offline"],
    );
    assert_eq!(offline_info["offline"], true);
    assert_eq!(offline_info["release"], package_info["release"]);
    assert_eq!(offline_info["task_names"], package_info["task_names"]);
    assert_eq!(offline_info["warnings"], json!([]));
    assert_eq!(hub.calls.load(Ordering::SeqCst), calls);
    let export = home.path().join("download");
    let downloaded = cli(
        &hub,
        home.path(),
        &[
            "download",
            "example/suite@latest",
            "-l",
            "1",
            "-o",
            export.to_str().unwrap(),
        ],
    );
    assert_eq!(downloaded["tasks"], 1);
    assert!(export.join("dataset.lock.json").is_file());
    assert!(export.join("tasks/00000000/instruction.md").is_file());
    assert!(
        std::fs::read_to_string(export.join("tasks/00000000/task.toml"))
            .unwrap()
            .contains("cpus = 0.5")
    );
    assert!(!export.join("tasks/00000001").exists());
    let calls = hub.calls.load(Ordering::SeqCst);
    let offline = cli(
        &hub,
        home.path(),
        &["download", "example/suite@latest", "-l", "1", "--offline"],
    );
    assert_eq!(downloaded["lock_sha256"], offline["lock_sha256"]);
    assert_eq!(
        hub.calls.load(Ordering::SeqCst),
        calls,
        "warm offline download must issue zero Hub requests"
    );
    let lock = export.join("dataset.lock.json");
    let inspected = cli(
        &hub,
        home.path(),
        &["inspect", "--lock", lock.to_str().unwrap()],
    );
    assert_eq!(inspected["member_count"], 2);
    assert_eq!(inspected["acquired_members"], 1);
    let restored = home.path().join("restored");
    let acquired = cli(
        &hub,
        home.path(),
        &[
            "acquire",
            "--lock",
            lock.to_str().unwrap(),
            "--fetch",
            "--offline",
            "--max-source-bytes",
            "1048576",
            "--max-source-entries",
            "100",
            "--output",
            restored.to_str().unwrap(),
        ],
    );
    assert_eq!(acquired["verified_members"], 1);
    let inspected = cli(
        &hub,
        home.path(),
        &[
            "inspect",
            "--lock",
            lock.to_str().unwrap(),
            "--artifact",
            restored.to_str().unwrap(),
        ],
    );
    assert_eq!(inspected["verified_members"], 1);
    assert_eq!(
        std::fs::read(restored.join("dataset.lock.json")).unwrap(),
        std::fs::read(&lock).unwrap()
    );
    let unacquired = native(&hub, home.path())
        .args([
            "eval",
            "dataset",
            "inspect",
            "--lock",
            lock.to_str().unwrap(),
            "--task",
            "second",
        ])
        .output()
        .unwrap();
    assert!(!unacquired.status.success());
    assert_eq!(
        hub.calls.load(Ordering::SeqCst),
        calls,
        "immutable lock operations never resolve Hub membership"
    );
    let printed = native(&hub, home.path())
        .args([
            "eval",
            "run",
            "-d",
            "example/suite@latest",
            "-l",
            "1",
            "--offline",
            "--print-config",
            "-m",
            "fixture",
            "--url",
            "http://127.0.0.1:1",
        ])
        .output()
        .unwrap();
    assert!(
        printed.status.success(),
        "{}",
        String::from_utf8_lossy(&printed.stderr)
    );
    let config: serde_yaml::Value = serde_yaml::from_slice(&printed.stdout).unwrap();
    assert_eq!(config["dataset"]["tasks"][0].as_str(), Some("first"));
    assert_eq!(
        hub.calls.load(Ordering::SeqCst),
        calls,
        "direct offline -d must not resolve mutable membership"
    );
}

#[cfg(all(target_os = "linux", feature = "fake-container-runtime"))]
#[test]
fn native_hub_prepare_uses_existing_pipeline_without_a_model_or_score() {
    let hub = hub();
    let home = tempfile::tempdir().unwrap();
    cli(
        &hub,
        home.path(),
        &["download", "example/suite@latest", "-l", "1"],
    );
    std::fs::write(
        home.path().join("images.json"),
        serde_json::to_vec(&json!({"image_store": home.path().join("image-store.json")})).unwrap(),
    )
    .unwrap();
    for (offline, name) in [(false, "prepared-job"), (true, "offline-job")] {
        let calls = hub.calls.load(Ordering::SeqCst);
        let job = home.path().join(name);
        let mut command = native(&hub, home.path());
        command.args([
            "eval",
            "run",
            "-d",
            "example/suite@latest",
            "-l",
            "1",
            "--prepare-only",
            "-m",
            "fixture",
            "--url",
            "http://127.0.0.1:1",
            "-o",
            job.to_str().unwrap(),
        ]);
        if offline {
            command.arg("--offline");
        }
        let output = command
            .env(
                "AIPERF_EVAL_FAKE_CONTAINER_RUNTIME",
                home.path().join("images.json"),
            )
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let summary: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(summary["schema_version"], "aiperf.eval.prepared/1");
        assert_eq!(summary["model_executed"], false);
        assert_eq!(summary["tasks"], 1);
        let lock: Value =
            serde_json::from_slice(&std::fs::read(job.join("dataset.lock.json")).unwrap()).unwrap();
        assert_eq!(lock["schema"], "harbor-dataset-lock-v2");
        assert_eq!(lock["release"]["members"].as_array().unwrap().len(), 2);
        assert_eq!(lock["acquired"].as_array().unwrap().len(), 1);
        assert!(!job.join("journal.jsonl").exists());
        let source: Value =
            serde_json::from_slice(&std::fs::read(job.join("request-source.json")).unwrap())
                .unwrap();
        assert!(source["origin"]["original_dataset_lock_json"].is_null());
        if offline {
            assert_eq!(hub.calls.load(Ordering::SeqCst), calls);
        }
    }
}

#[cfg(all(target_os = "linux", feature = "fake-container-runtime"))]
#[test]
fn native_hub_authored_lock_reselection_retains_original_prepared_and_oracle_bytes() {
    let hub = hub_with_second_task(true);
    let home = tempfile::tempdir().unwrap();
    let exported = home.path().join("download");
    cli(
        &hub,
        home.path(),
        &[
            "download",
            "example/suite@latest",
            "-o",
            exported.to_str().unwrap(),
        ],
    );
    let input = exported.join("dataset.lock.json");
    let mut original = std::fs::read(&input).unwrap();
    original.extend_from_slice(b"\n  \t\n");
    std::fs::write(&input, &original).unwrap();
    std::fs::write(
        home.path().join("images.json"),
        serde_json::to_vec(&json!({"image_store": home.path().join("image-store.json")})).unwrap(),
    )
    .unwrap();
    for (oracle, prepare_only, name) in [
        (false, true, "authored-prepared"),
        (true, false, "authored-oracle"),
        (true, true, "authored-oracle-prepared"),
    ] {
        let calls = hub.calls.load(Ordering::SeqCst);
        let job = home.path().join(name);
        let mut command = native(&hub, home.path());
        command.args([
            "eval",
            "run",
            "--dataset-lock",
            input.to_str().unwrap(),
            "-i",
            "example/second",
            "-l",
            "1",
            "--ui",
            "none",
            "-o",
            job.to_str().unwrap(),
        ]);
        if oracle {
            command.arg("--offline");
        }
        if !oracle {
            command.args(["-m", "fixture", "--url", "http://127.0.0.1:1"]);
        }
        if prepare_only {
            command.arg("--prepare-only");
        }
        let output = command
            .env(
                "AIPERF_EVAL_FAKE_CONTAINER_RUNTIME",
                home.path().join("images.json"),
            )
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let summary: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(summary["schema_version"], "aiperf.eval.prepared/1");
        assert_eq!(summary["model_executed"], false);
        assert_eq!(summary["tasks"], 1);
        let lock: Value =
            serde_json::from_slice(&std::fs::read(job.join("dataset.lock.json")).unwrap()).unwrap();
        assert_eq!(lock["schema"], "harbor-dataset-lock-v2");
        assert_eq!(lock["release"]["members"].as_array().unwrap().len(), 2);
        assert_eq!(lock["acquired"].as_array().unwrap().len(), 1);
        assert!(!job.join("journal.jsonl").exists());
        if oracle {
            assert_eq!(hub.calls.load(Ordering::SeqCst), calls);
        }
        let effective = std::fs::read(job.join("dataset.lock.json")).unwrap();
        assert_ne!(effective, original);
        let full =
            aiperf_eval::model::wire::dataset::DatasetLockV2::from_json_bytes(&original).unwrap();
        let selected =
            aiperf_eval::model::wire::dataset::DatasetLockV2::from_json_bytes(&effective).unwrap();
        assert_eq!(full.selection().ordinals(), &[0, 1]);
        assert_eq!(selected.selection().ordinals(), &[1]);
        assert_eq!(full.member(1), selected.member(1));
        assert_ne!(full.digest_sha256(), selected.digest_sha256());
        let request = job.join("request-source.json");
        let source: Value = serde_json::from_slice(&std::fs::read(&request).unwrap()).unwrap();
        assert_eq!(
            source["origin"]["original_dataset_lock_json"]
                .as_str()
                .unwrap()
                .as_bytes(),
            original
        );
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            std::fs::metadata(request).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(job.join("eval.yaml").exists(), !oracle);
        assert!(!job.join("plan.json").exists());
    }
}

#[cfg(all(target_os = "linux", feature = "fake-container-runtime"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_hub_scored_run_resumes_banked_artifacts_with_registry_unavailable() {
    use crate::common::AIPerfHarness;
    use aiperf_eval::model::wire::dataset::{
        DatasetLockV2, DatasetRelease, DatasetReleaseMember, DatasetTaskSource,
    };
    use aiperf_mock_server::MockServerConfig;
    fn snapshot(root: &std::path::Path) -> BTreeMap<std::path::PathBuf, Vec<u8>> {
        fn visit(
            root: &std::path::Path,
            path: &std::path::Path,
            files: &mut BTreeMap<std::path::PathBuf, Vec<u8>>,
        ) {
            for entry in std::fs::read_dir(path).unwrap() {
                let entry = entry.unwrap();
                let kind = entry.file_type().unwrap();
                if kind.is_dir() {
                    visit(root, &entry.path(), files);
                } else {
                    assert!(kind.is_file());
                    files.insert(
                        entry.path().strip_prefix(root).unwrap().to_path_buf(),
                        std::fs::read(entry.path()).unwrap(),
                    );
                }
            }
        }
        let mut files = BTreeMap::new();
        visit(root, root, &mut files);
        files
    }
    const TASK_NAME: &str = "vue.$destroy-任务 +@=";
    let hub = hub_with_first_name(true, TASK_NAME);
    let home = tempfile::tempdir().unwrap();
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 2,
        no_tokenizer: true,
        chat_bash_script: true,
        chat_bash_script_commands: vec!["write answer.txt 42".to_owned()],
        ..MockServerConfig::default()
    })
    .await;
    let exported = home.path().join("full-input");
    cli(
        &hub,
        home.path(),
        &[
            "download",
            "example/suite@latest",
            "-o",
            exported.to_str().unwrap(),
        ],
    );
    let input = exported.join("dataset.lock.json");
    let downloaded = DatasetLockV2::from_json_bytes(&std::fs::read(&input).unwrap()).unwrap();
    // Warning coverage uses complete release metadata, not acquired Git-root content.
    let unacquired_root = DatasetReleaseMember {
        ordinal: 2,
        name: "unacquired-root".into(),
        root_filter_name: None,
        source: DatasetTaskSource::Git {
            url: "https://example.invalid/unacquired-root.git".into(),
            commit: "a".repeat(40),
            path: ".".into(),
        },
    };
    let expected_fallback_warning = format!(
        "warning: repository-root filter names use resolved-source identity because this snapshot lacks \
         authored naming context; these may differ from Harbor's original download-directory \
         names. Exact fallback filter names (ordinal=name): 2={}\n",
        unacquired_root.filter_name()
    );
    let mut members = downloaded.release().members().to_vec();
    members.push(unacquired_root);
    let release = DatasetRelease::new(
        downloaded.release().name().into(),
        downloaded.release().version().into(),
        downloaded.release().provenance().clone(),
        members,
        downloaded.release().files().to_vec(),
        downloaded.release().metrics().to_vec(),
    )
    .unwrap();
    let selection = release
        .select_ordinals(downloaded.selection().ordinals(), None)
        .unwrap();
    let augmented = DatasetLockV2::new(release, selection, downloaded.acquired().to_vec()).unwrap();
    let mut original = augmented.to_json_bytes().unwrap();
    original.extend_from_slice(b"\n  \t\n");
    std::fs::write(&input, &original).unwrap();
    let jobs = home.path().join("jobs");
    let endpoint = format!("{}/v1", harness.mock.url);
    let fake = home.path().join("runtime.json");
    std::fs::write(
        &fake,
        serde_json::to_vec(&json!({"image_store": home.path().join("image-store.json")})).unwrap(),
    )
    .unwrap();
    let command = || {
        let mut command = native(&hub, home.path());
        command
            .args([
                "eval",
                "run",
                "--dataset-lock",
                input.to_str().unwrap(),
                "-i",
                "*任务*",
                "-l",
                "1",
                "-m",
                "gpt-4o",
                "--url",
                endpoint.as_str(),
                "--jobs-dir",
                jobs.to_str().unwrap(),
                "--job-name",
                "hub-resume",
                "--n-concurrent",
                "1",
                "--ui",
                "none",
            ])
            .env("AIPERF_EVAL_FAKE_CONTAINER_RUNTIME", &fake);
        command
    };
    let output = command().output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let run = jobs.join("hub-resume");
    let plan: Value =
        serde_json::from_slice(&std::fs::read(run.join("plan.json")).unwrap()).unwrap();
    assert_eq!(
        plan["environment"][TASK_NAME]["unenforced_requests"]["storage_mb"],
        -1
    );
    let banked = snapshot(
        &run.join("trials/default")
            .join(TASK_NAME)
            .join("rep-0/trial-0"),
    );
    assert!(
        banked
            .keys()
            .any(|path| path.file_name().unwrap() == "trajectory.jsonl")
    );
    assert!(
        banked
            .keys()
            .any(|path| path.file_name().unwrap() == "raw.jsonl")
    );
    let records = aiperf_eval::runs::journal::read_journal(&run.join("journal.jsonl")).unwrap();
    let rewards = records
        .iter()
        .filter_map(|record| match &record.event {
            aiperf_eval::model::wire::journal::EvalJournalEvent::TrialFinished {
                reward, ..
            } => *reward,
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(rewards, [1.0]);
    let metrics: Value =
        serde_json::from_slice(&std::fs::read(run.join("dataset-metrics.json")).unwrap()).unwrap();
    assert_eq!(metrics["schema"], "aiperf.eval.dataset-metrics/1");
    assert_eq!(metrics["metrics_complete"], true);
    assert_eq!(metrics["lock_sha256"], plan["lock_sha256"]);
    assert_eq!(metrics["planned_trials_per_profile"], 1);
    assert_eq!(metrics["observed_trials_by_profile"]["default"], 1);
    assert_eq!(metrics["profiles"]["default"][0]["type"], "mean");
    assert_eq!(metrics["profiles"]["default"][0]["status"], "complete");
    assert_eq!(metrics["profiles"]["default"][0]["values"]["mean"], 1.0);
    let lock = std::fs::read(run.join("dataset.lock.json")).unwrap();
    assert_ne!(lock, original);
    let full =
        aiperf_eval::model::wire::dataset::DatasetLockV2::from_json_bytes(&original).unwrap();
    let effective =
        aiperf_eval::model::wire::dataset::DatasetLockV2::from_json_bytes(&lock).unwrap();
    assert_eq!(full.selection().ordinals(), &[0, 1]);
    assert_eq!(effective.selection().ordinals(), &[0]);
    assert_eq!(full.acquired(), downloaded.acquired());
    assert_eq!(full.release().members(), effective.release().members());
    assert_eq!(full.release().members().len(), 3);
    assert!(full.member(2).is_none());
    assert!(effective.member(2).is_none());
    assert_eq!(full.member(0), effective.member(0));
    assert_eq!(plan["lock_sha256"], effective.digest_sha256());
    assert_eq!(
        plan["selection_sha256"],
        effective.selection().digest_sha256()
    );
    let request = std::fs::read(run.join("request-source.json")).unwrap();
    let source: Value = serde_json::from_slice(&request).unwrap();
    assert_eq!(
        source["origin"]["original_dataset_lock_json"]
            .as_str()
            .unwrap()
            .as_bytes(),
        original
    );
    std::fs::remove_file(&input).unwrap();
    let mut resume = command();
    let mut plain = native(&hub, home.path());
    plain.env("AIPERF_EVAL_FAKE_CONTAINER_RUNTIME", &fake);
    let mut report_command = native(&hub, home.path());
    report_command.env("AIPERF_EVAL_FAKE_CONTAINER_RUNTIME", &fake);
    resume.arg("--offline");
    let alias = home.path().join("same-pinned-input.lock.json");
    std::fs::write(&alias, &original).unwrap();
    let mut alias_args = resume
        .get_args()
        .map(std::ffi::OsStr::to_owned)
        .collect::<Vec<_>>();
    let position = alias_args
        .iter()
        .position(|arg| arg == "--dataset-lock")
        .unwrap();
    alias_args[position + 1] = alias.into_os_string();
    let mut equivalent = native(&hub, home.path());
    equivalent
        .args(alias_args)
        .env("AIPERF_EVAL_FAKE_CONTAINER_RUNTIME", &fake);
    let mut mismatched = Vec::new();
    for (flag, value) in [
        ("-l", "2"),
        ("--dataset-lock", "/never-opened/different.lock.json"),
    ] {
        let mut args = resume
            .get_args()
            .map(std::ffi::OsStr::to_owned)
            .collect::<Vec<_>>();
        let position = args.iter().position(|arg| arg == flag).unwrap();
        args[position + 1] = value.into();
        let mut changed = native(&hub, home.path());
        changed
            .args(args)
            .env("AIPERF_EVAL_FAKE_CONTAINER_RUNTIME", &fake);
        mismatched.push((changed, flag == "-l"));
    }
    let calls = Arc::clone(&hub.calls);
    let call_count = calls.load(Ordering::SeqCst);
    drop(hub);
    let resumed = resume.output().unwrap();
    assert!(
        resumed.status.success(),
        "{}",
        String::from_utf8_lossy(&resumed.stderr)
    );
    let resumed_stderr = String::from_utf8_lossy(&resumed.stderr);
    assert!(
        resumed_stderr.contains(&expected_fallback_warning),
        "repeated named-job reuse must disclose the unacquired root fallback: {resumed_stderr}"
    );
    assert_eq!(calls.load(Ordering::SeqCst), call_count);
    assert_eq!(std::fs::read(run.join("dataset.lock.json")).unwrap(), lock);
    assert_eq!(
        std::fs::read(run.join("request-source.json")).unwrap(),
        request
    );
    let reused_alias = equivalent.output().unwrap();
    assert!(
        reused_alias.status.success(),
        "{}",
        String::from_utf8_lossy(&reused_alias.stderr)
    );
    for (mut changed, is_selection) in mismatched {
        let refused = changed.output().unwrap();
        assert!(!refused.status.success());
        if is_selection {
            assert!(
                String::from_utf8_lossy(&refused.stderr)
                    .contains("original request or task selection changed")
            );
        } else {
            assert!(String::from_utf8_lossy(&refused.stderr).contains("different.lock.json"));
        }
    }
    plain.args(["eval", "resume", run.to_str().unwrap(), "--ui", "none"]);
    let resumed = plain.output().unwrap();
    assert!(
        resumed.status.success(),
        "{}",
        String::from_utf8_lossy(&resumed.stderr)
    );
    assert_eq!(
        std::fs::read(run.join("request-source.json")).unwrap(),
        request
    );
    std::fs::write(
        run.join("request-source.json"),
        b"private-invalid-request-canary",
    )
    .unwrap();
    let refused = resume.output().unwrap();
    assert!(!refused.status.success());
    let diagnostic = String::from_utf8_lossy(&refused.stderr);
    assert!(diagnostic.contains("invalid original terminal request source"));
    assert!(!diagnostic.contains("private-invalid-request-canary"));
    std::fs::remove_file(run.join("request-source.json")).unwrap();
    let without_source = plain.output().unwrap();
    assert!(
        without_source.status.success(),
        "{}",
        String::from_utf8_lossy(&without_source.stderr)
    );
    assert!(!run.join("request-source.json").exists());
    assert_eq!(calls.load(Ordering::SeqCst), call_count);
    assert_eq!(
        snapshot(
            &run.join("trials/default")
                .join(TASK_NAME)
                .join("rep-0/trial-0")
        ),
        banked
    );

    // The real report command degrades a torn latest tail without repairing it.
    let clean_metrics: Value =
        serde_json::from_slice(&std::fs::read(run.join("dataset-metrics.json")).unwrap()).unwrap();
    assert_eq!(clean_metrics["metrics_complete"], true);
    let clean_report: Value =
        serde_json::from_slice(&std::fs::read(run.join("report.json")).unwrap()).unwrap();
    assert_eq!(
        clean_report["profiles"]["default"]["completion"],
        "complete"
    );
    let journal_path = aiperf_eval::runs::scheduler::journal_paths(&run)
        .unwrap()
        .last()
        .unwrap()
        .clone();
    let mut torn = std::fs::read(&journal_path).unwrap();
    let closed_start = torn[..torn.len() - 1]
        .iter()
        .rposition(|byte| *byte == b'\n')
        .unwrap()
        + 1;
    torn.truncate(closed_start + (torn.len() - closed_start) / 2);
    std::fs::write(&journal_path, &torn).unwrap();
    let reported = report_command
        .args(["eval", "report", run.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        reported.status.success(),
        "{}",
        String::from_utf8_lossy(&reported.stderr)
    );
    let report_document: Value =
        serde_json::from_slice(&std::fs::read(run.join("report.json")).unwrap()).unwrap();
    assert_eq!(report_document["profiles"]["default"]["complete"], false);
    assert_eq!(
        report_document["profiles"]["default"]["completion"],
        "incomplete"
    );
    let metrics: Value =
        serde_json::from_slice(&std::fs::read(run.join("dataset-metrics.json")).unwrap()).unwrap();
    assert_eq!(metrics["metrics_complete"], false);
    assert_eq!(metrics["profiles"]["default"][0]["values"]["mean"], 1.0);
    assert_eq!(metrics["observed_trials_by_profile"]["default"], 1);
    assert_ne!(metrics["journal_sha256"], clean_metrics["journal_sha256"]);
    assert_eq!(std::fs::read(&journal_path).unwrap(), torn);
}
