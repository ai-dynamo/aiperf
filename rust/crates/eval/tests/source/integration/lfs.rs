// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::HashMap,
    io::{Read, Write},
    net::TcpListener,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Duration,
};

use aiperf_eval::model::wire::dataset::{
    DatasetProvenance, DatasetRelease, DatasetReleaseMember, DatasetTaskSource,
};
use aiperf_eval::model::wire::import::HarborDatasetSourceLimits;
use aiperf_eval::source::hub::{HubClient, config::HubConfig};
use aiperf_eval::source::import::HarborSource;
use aiperf_eval::source::{cache::CacheOptions, lfs, selected};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const CONTENT: &[u8] =
    b"Hydrated instruction from a bounded, independently hashed Git LFS object.\n";
const LIMITS: HarborDatasetSourceLimits = HarborDatasetSourceLimits {
    bytes: 1_000_000,
    entries: 100,
};

struct Server {
    url: String,
    requests: Arc<Mutex<Vec<String>>>,
    stop: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<()>>,
}
impl Server {
    fn new(mode: impl Into<String>) -> Self {
        let mode = mode.into();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let base = url.clone();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let captured = requests.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let stopping = stop.clone();
        let worker = thread::spawn(move || {
            while !stopping.load(Ordering::SeqCst) {
                let (mut socket, _) = match listener.accept() {
                    Ok(socket) => socket,
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                    Err(error) => panic!("fixture accept failed: {error}"),
                };
                socket
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let mut bytes = Vec::new();
                let mut buf = [0_u8; 4096];
                let header_end = loop {
                    let n = socket.read(&mut buf).unwrap();
                    assert_ne!(n, 0);
                    bytes.extend_from_slice(&buf[..n]);
                    if let Some(end) = bytes.windows(4).position(|part| part == b"\r\n\r\n") {
                        break end + 4;
                    }
                };
                let headers = String::from_utf8(bytes[..header_end].to_vec()).unwrap();
                assert!(
                    matches!(mode.as_str(), "auth" | "auth-query" | "auth-root")
                        || !headers.to_lowercase().contains("authorization:")
                );
                let length = headers
                    .lines()
                    .filter_map(|line| line.split_once(':'))
                    .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
                    .map_or(0, |(_, size)| size.trim().parse::<usize>().unwrap());
                while bytes.len() < header_end + length {
                    let n = socket.read(&mut buf).unwrap();
                    assert_ne!(n, 0);
                    bytes.extend_from_slice(&buf[..n]);
                }
                let path = headers
                    .lines()
                    .next()
                    .unwrap()
                    .split_whitespace()
                    .nth(1)
                    .unwrap();
                captured.lock().unwrap().push(path.to_owned());
                if matches!(mode.as_str(), "auth" | "auth-query" | "auth-root") {
                    if !headers.to_lowercase().contains("authorization:") {
                        socket.write_all(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
                        continue;
                    }
                    assert!(
                        headers
                            .to_lowercase()
                            .contains("authorization: basic zw5kcg9pbnq6b25seq==")
                    );
                }
                let body = if path == "/repo.git/info/lfs/objects/batch" {
                    let request: Value =
                        serde_json::from_slice(&bytes[header_end..header_end + length]).unwrap();
                    assert_eq!(request["operation"], "download");
                    assert_eq!(request["transfers"], json!(["basic"]));
                    assert_eq!(request["objects"].as_array().unwrap().len(), 1);
                    assert_eq!(request["objects"][0]["oid"], hash(CONTENT));
                    let href = if mode == "authority" {
                        "file:///etc/passwd".to_owned()
                    } else if mode == "auth-root" {
                        format!("{base}/")
                    } else if mode == "auth-query" {
                        format!("{base}/blob?token=fixture-query")
                    } else {
                        format!("{base}/blob")
                    };
                    let transfer = if mode == "custom" {
                        "custom-command"
                    } else if mode == "defaults" {
                        ""
                    } else {
                        "basic"
                    };
                    if mode == "metadata" {
                        vec![b' '; 1024 * 1024 + 1]
                    } else {
                        let mut object = json!({"oid":hash(CONTENT),"size":CONTENT.len(),"actions":{"download":{"href":href,"header":{"X-Object-Token":"fixture-token"}}}});
                        match mode.as_str() {
                            "unrequested" => object["oid"] = json!("f".repeat(64)),
                            "batch-size" => object["size"] = json!(CONTENT.len() + 1),
                            "missing-action" => {
                                object.as_object_mut().unwrap().remove("actions");
                            }
                            "object-error" => {
                                object = json!({"oid":hash(CONTENT),"error":{"code":404,"message":"unavailable"}});
                            }
                            _ => {}
                        }
                        let objects = if mode == "duplicate" {
                            vec![object.clone(), object]
                        } else {
                            vec![object]
                        };
                        json!({"transfer":transfer, "hash_algo":"", "objects":objects})
                            .to_string()
                            .into_bytes()
                    }
                } else {
                    assert!(matches!(
                        path,
                        "/" | "/blob" | "/blob?token=fixture-query" | "/final"
                    ));
                    assert_eq!(
                        headers
                            .to_lowercase()
                            .contains("x-object-token: fixture-token"),
                        mode != "sink",
                        "action credentials must not cross redirect authorities"
                    );
                    if mode == "oversize" {
                        vec![b'x'; CONTENT.len() + 1]
                    } else if mode == "corrupt" {
                        vec![b'x'; CONTENT.len()]
                    } else {
                        CONTENT.to_vec()
                    }
                };
                let redirect = if mode == "redirect-loop" && path == "/blob" {
                    Some("/blob")
                } else {
                    mode.strip_prefix("redirect:").filter(|_| path == "/blob")
                };
                let status = if mode == "unavailable" {
                    "503 Service Unavailable"
                } else if redirect.is_some() {
                    "302 Found"
                } else {
                    "200 OK"
                };
                let location = redirect.map_or(String::new(), |url| format!("Location: {url}\r\n"));
                let response = format!(
                    "HTTP/1.1 {status}\r\n{location}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                socket.write_all(response.as_bytes()).unwrap();
                // The size-bound negative control can close as soon as its ceiling is exceeded.
                let _ = socket.write_all(&body);
            }
        });
        Self {
            url,
            requests,
            stop,
            thread: Some(worker),
        }
    }
    fn calls(&self) -> usize {
        self.requests.lock().unwrap().len()
    }
}
impl Drop for Server {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        self.thread.take().unwrap().join().unwrap();
    }
}

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn git(root: &Path, args: &[&str]) -> String {
    let output = aiperf_eval::source::registry_git(root)
        .args([
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "-c",
            "commit.gpgsign=false",
        ])
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap().trim().to_owned()
}

/// Whether this toolchain can name the operator attribute source. `git var`
/// gained `GIT_ATTR_GLOBAL`/`GIT_ATTR_SYSTEM` in Git 2.42; older builds answer
/// with a usage diagnostic, and the conversion then drops the operator
/// attribute file on purpose rather than guessing its path.
fn operator_attributes_supported() -> bool {
    std::process::Command::new("git")
        .args(["var", "GIT_ATTR_GLOBAL"])
        .output()
        .is_ok_and(|output| output.status.success())
}

/// Whether the helper-reported `%f` names the authored payload. `git-lfs` renders
/// the extension smudge filename from the pointer name from 3.8.0 on
/// (`lfs/gitfilter_smudge.go`: `f.Smudge(file, ptr.Pointer, ptr.Name, ...)`);
/// earlier releases pass the destination path handed to `git lfs checkout --to`,
/// which the root checkout resolves to a `/proc/<pid>/fd/<n>/<name>` file. Both
/// forms name the authored file, so accept either while still requiring that
/// exact file name — never an unrelated path.
fn names_authored_payload(seen: &str, source: &str) -> bool {
    seen == source
        || Path::new(seen)
            .file_name()
            .zip(Path::new(source).file_name())
            .is_some_and(|(seen, authored)| seen == authored)
}
fn private_tempdir() -> tempfile::TempDir {
    tempfile::Builder::new()
        .permissions(std::fs::Permissions::from_mode(0o700))
        .tempdir_in(std::fs::canonicalize(std::env::temp_dir()).unwrap())
        .unwrap()
}

use aiperf_test_support::isolation;

fn isolated(test: &str) -> bool {
    let root = private_tempdir();
    let config = root.path().join("operator.gitconfig");
    std::fs::write(
        &config,
        "[core]\nhooksPath = /dev/null\nautocrlf = false\n[credential]\nhelper =\n[filter \"lfs\"]\nclean = git-lfs clean -- %f\n",
    )
    .unwrap();
    isolation::ran_in_child(
        test,
        &[
            ("GIT_CONFIG_NOSYSTEM", Some("1")),
            ("GIT_CONFIG_SYSTEM", Some("/dev/null")),
            ("GIT_CONFIG_GLOBAL", Some(config.to_str().unwrap())),
            ("GIT_CONFIG_COUNT", Some("0")),
            ("GIT_CONFIG_PARAMETERS", None),
            ("GIT_ATTR_SOURCE", None),
            ("GIT_ATTR_NOSYSTEM", Some("1")),
            ("GIT_LFS_SKIP_SMUDGE", None),
            ("GIT_LFS_SKIP_DOWNLOAD_ERRORS", None),
            ("HOME", Some(root.path().to_str().unwrap())),
            ("XDG_CONFIG_HOME", Some(root.path().to_str().unwrap())),
            ("GIT_ASKPASS", Some("/bin/false")),
            ("SSH_ASKPASS", Some("/bin/false")),
            ("GIT_TERMINAL_PROMPT", Some("0")),
            ("HARBOR_TEST_TOKEN", Some("HUB_CANARY")),
        ],
    )
}

struct Fixture {
    repository: tempfile::TempDir,
    cache: tempfile::TempDir,
    revision: String,
}
impl Fixture {
    fn new(format: &str, gate: &str) -> Self {
        let repository = private_tempdir();
        git(
            repository.path(),
            &["init", &format!("--object-format={format}")],
        );
        let root = repository.path();
        let known = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../aiperf/fixtures/harbor_samples/swe-style/known-good");
        for name in [
            "task.toml",
            "environment/Dockerfile",
            "environment/buggy.txt",
            "environment/case.txt",
            "solution/gold.txt",
            "tests/test.sh",
        ] {
            let path = root.join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::copy(known.join(name), path).unwrap();
        }
        std::fs::write(
            root.join("instruction.md"),
            format!(
                "version https://git-lfs.github.com/spec/v1\noid sha256:{}\nsize {}\n",
                hash(CONTENT),
                CONTENT.len()
            ),
        )
        .unwrap();
        std::os::unix::fs::symlink("instruction.md", root.join("instruction-copy.md")).unwrap();
        if gate == "regular" {
            std::fs::write(
                repository.path().join(".gitattributes"),
                "*.bin filter=lfs\ninstruction.md filter=lfs\n",
            )
            .unwrap();
        }
        if gate == "symlink" {
            std::os::unix::fs::symlink("instruction.md", repository.path().join(".gitattributes"))
                .unwrap();
        }
        // Task-defined executable configuration is never an operator driver.
        std::fs::write(repository.path().join(".lfsconfig"), "[lfs]\nstandalonetransferagent = hostile\n[lfs \"customtransfer.hostile\"]\npath = /do-not-execute\n").unwrap();
        git(repository.path(), &["add", "."]);
        git(repository.path(), &["commit", "-m", "fixture"]);
        let revision = git(repository.path(), &["rev-parse", "HEAD"]);
        Self {
            repository,
            cache: private_tempdir(),
            revision,
        }
    }
    fn source(&self) -> HarborSource {
        HarborSource::pinned_git(
            self.repository.path().to_str().unwrap(),
            &self.revision,
            "task.toml",
        )
        .unwrap()
    }
    fn options(&self, offline: bool) -> CacheOptions {
        CacheOptions {
            root: self.cache.path().into(),
            offline,
            allow_full_tree: true,
        }
    }
    fn clear_prepared(&self) {
        for entry in std::fs::read_dir(self.cache.path()).unwrap() {
            let entry = entry.unwrap();
            if entry.file_name().to_string_lossy().starts_with("prepared-") {
                assert!(entry.file_type().unwrap().is_dir());
                std::fs::remove_dir_all(entry.path()).unwrap();
            }
        }
    }
    fn cached(&self) -> PathBuf {
        std::fs::read_dir(self.cache.path())
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .find(|path| {
                path.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("lfs-")
            })
            .unwrap()
    }
}

#[test]
fn sha1_sha256_hydrate_before_links_and_lock_receipts_then_reopen_without_network() {
    if isolated(concat!(
        module_path!(),
        "::",
        stringify!(sha1_sha256_hydrate_before_links_and_lock_receipts_then_reopen_without_network)
    )) {
        return;
    }
    for format in ["sha1", "sha256"] {
        let server = Server::new("ok");
        let fixture = Fixture::new(format, "regular");
        let url = format!("{}/repo.git", server.url);
        let release = DatasetRelease::new(
            "lfs-fixture".into(),
            "1".into(),
            DatasetProvenance::Hub {
                service: "https://example.invalid".into(),
            },
            vec![DatasetReleaseMember {
                ordinal: 0,
                name: "task".into(),
                root_filter_name: None,
                source: DatasetTaskSource::Git {
                    url: url.clone(),
                    commit: fixture.revision.clone(),
                    path: ".".into(),
                },
            }],
            vec![],
            vec![],
        )
        .unwrap();
        let selection = release.select_ordinals(&[0], None).unwrap();
        let overrides = HashMap::from([(
            url.clone(),
            fixture.repository.path().to_str().unwrap().to_owned(),
        )]);
        let hub = HubClient::new(HubConfig::anonymous().unwrap()).unwrap();
        let prepared = selected::acquire(
            &hub,
            release,
            selection,
            &fixture.options(false),
            LIMITS,
            &overrides,
            None,
        )
        .unwrap();
        assert_eq!(prepared.sources[0].read("instruction.md").unwrap(), CONTENT);
        assert_eq!(
            prepared.sources[0].read("instruction-copy.md").unwrap(),
            CONTENT
        );
        assert_eq!(server.calls(), 2);
        let reopened = selected::reacquire(
            &hub,
            &prepared.lock,
            &fixture.options(true),
            LIMITS,
            &overrides,
            None,
        )
        .unwrap();
        assert_eq!(reopened.lock, prepared.lock);
        assert_eq!(
            server.calls(),
            2,
            "offline cache reuse must make zero HTTP calls"
        );
        let cached = fixture.cached();
        std::fs::write(&cached, vec![b'x'; CONTENT.len()]).unwrap();
        assert!(lfs::acquire(&fixture.source(), &url, &fixture.options(false), LIMITS).is_err());
        std::fs::remove_file(&cached).unwrap();
        std::os::unix::fs::symlink(fixture.repository.path().join("instruction.md"), &cached)
            .unwrap();
        assert!(lfs::acquire(&fixture.source(), &url, &fixture.options(false), LIMITS).is_err());
        assert_eq!(server.calls(), 2);
    }
}

#[test]
fn concurrent_git_members_sharing_one_commit_match_serial_receipts() {
    if isolated(concat!(
        module_path!(),
        "::",
        stringify!(concurrent_git_members_sharing_one_commit_match_serial_receipts)
    )) {
        return;
    }
    let server = Server::new("ok");
    let mut fixture = Fixture::new("sha1", "regular");
    // A second task tree in the same commit shares the pinned (url, commit).
    let nested = fixture.repository.path().join("nested");
    for name in [
        "task.toml",
        "environment/Dockerfile",
        "environment/buggy.txt",
        "environment/case.txt",
        "solution/gold.txt",
        "tests/test.sh",
        "instruction.md",
    ] {
        let path = nested.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::copy(fixture.repository.path().join(name), path).unwrap();
    }
    commit_fixture(&mut fixture);
    let url = format!("{}/repo.git", server.url);
    let release = DatasetRelease::new(
        "lfs-fixture".into(),
        "1".into(),
        DatasetProvenance::Hub {
            service: "https://example.invalid".into(),
        },
        (0..6_u32)
            .map(|ordinal| DatasetReleaseMember {
                ordinal,
                name: format!("task-{ordinal}"),
                root_filter_name: None,
                source: DatasetTaskSource::Git {
                    url: url.clone(),
                    commit: fixture.revision.clone(),
                    path: if ordinal % 2 == 0 {
                        ".".into()
                    } else {
                        "nested".into()
                    },
                },
            })
            .collect(),
        vec![],
        vec![],
    )
    .unwrap();
    let selection = release.select_ordinals(&[0, 1, 2, 3, 4, 5], None).unwrap();
    let overrides = HashMap::from([(
        url.clone(),
        fixture.repository.path().to_str().unwrap().to_owned(),
    )]);
    let hub = HubClient::new(HubConfig::anonymous().unwrap()).unwrap();
    // Six members (root trees include the nested tree) need a larger budget.
    let limits = HarborDatasetSourceLimits {
        bytes: 1_000_000,
        entries: 1000,
    };
    let prepared = selected::acquire(
        &hub,
        release,
        selection,
        &fixture.options(false),
        limits,
        &overrides,
        None,
    )
    .unwrap();
    assert_eq!(prepared.lock.acquired().len(), 6);
    // Concurrent workers share the one LFS object through the race-safe cache.
    assert!(server.calls() >= 2, "LFS hydration must have happened");
    for member in prepared.lock.acquired() {
        let path = if member.ordinal % 2 == 0 {
            "."
        } else {
            "nested"
        };
        if path == "." {
            assert_eq!(
                prepared.sources[member.ordinal as usize]
                    .read("instruction.md")
                    .unwrap(),
                CONTENT,
                "root member hydration mismatch"
            );
        }
        let serial = lfs::acquire(
            &HarborSource::pinned_git(
                fixture.repository.path().to_str().unwrap(),
                &fixture.revision,
                if path == "." {
                    "task.toml".to_owned()
                } else {
                    "nested/task.toml".to_owned()
                },
            )
            .unwrap(),
            &url,
            &fixture.options(false),
            LIMITS,
        )
        .unwrap();
        assert_eq!(
            member.harbor_sha256,
            serial.harbor_sha256().unwrap(),
            "concurrent receipt for {path} differs from serial acquisition"
        );
    }
    let calls_after_acquire = server.calls();
    let reopened = selected::reacquire(
        &hub,
        &prepared.lock,
        &fixture.options(true),
        limits,
        &overrides,
        None,
    )
    .unwrap();
    assert_eq!(reopened.lock, prepared.lock);
    assert_eq!(
        server.calls(),
        calls_after_acquire,
        "offline reopen must make zero HTTP calls"
    );
}

#[test]
fn absent_or_symlink_root_attributes_leave_pointer_bytes_unhydrated_without_fetch() {
    if isolated(concat!(
        module_path!(),
        "::",
        stringify!(absent_or_symlink_root_attributes_leave_pointer_bytes_unhydrated_without_fetch)
    )) {
        return;
    }
    for gate in ["missing", "symlink"] {
        let fixture = Fixture::new("sha1", gate);
        let source = lfs::acquire(
            &fixture.source(),
            "https://example.invalid/repo.git",
            &fixture.options(false),
            LIMITS,
        )
        .unwrap();
        assert!(
            source
                .read("instruction.md")
                .unwrap()
                .starts_with(b"version https://git-lfs")
        );
    }
}

#[test]
fn production_creates_private_cache_below_public_parent_without_changing_umask() {
    if isolated(concat!(
        module_path!(),
        "::",
        stringify!(production_creates_private_cache_below_public_parent_without_changing_umask)
    )) {
        return;
    }
    let server = Server::new("ok");
    let fixture = Fixture::new("sha1", "regular");
    let parent = private_tempdir();
    std::fs::set_permissions(parent.path(), std::fs::Permissions::from_mode(0o755)).unwrap();
    let root = parent.path().join("new-cache");
    let options = CacheOptions {
        root: root.clone(),
        offline: false,
        allow_full_tree: true,
    };
    let url = format!("{}/repo.git", server.url);
    let acquired = lfs::acquire(&fixture.source(), &url, &options, LIMITS).unwrap();
    assert_eq!(acquired.read("instruction.md").unwrap(), CONTENT);
    assert_eq!(
        std::fs::metadata(&root).unwrap().permissions().mode() & 0o777,
        0o700
    );
    assert_eq!(
        std::fs::metadata(parent.path())
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o755
    );
    let entry = std::fs::read_dir(&root).unwrap().next().unwrap().unwrap();
    assert_eq!(entry.metadata().unwrap().permissions().mode() & 0o077, 0);
    let offline = CacheOptions {
        offline: true,
        ..options
    };
    assert_eq!(
        lfs::acquire(&fixture.source(), &url, &offline, LIMITS)
            .unwrap()
            .source_digest(),
        acquired.source_digest()
    );
    assert_eq!(server.calls(), 2);
}

#[test]
fn cold_offline_lfs_miss_refuses_without_network() {
    if isolated(concat!(
        module_path!(),
        "::",
        stringify!(cold_offline_lfs_miss_refuses_without_network)
    )) {
        return;
    }
    let server = Server::new("ok");
    let fixture = Fixture::new("sha1", "regular");
    assert!(
        lfs::acquire(
            &fixture.source(),
            &format!("{}/repo.git", server.url),
            &fixture.options(true),
            LIMITS
        )
        .is_err()
    );
    assert_eq!(server.calls(), 0);
}

#[test]
fn online_unavailable_retains_pointers_and_offline_reopens_only_the_recorded_raw_digest() {
    if isolated(concat!(
        module_path!(),
        "::",
        stringify!(
            online_unavailable_retains_pointers_and_offline_reopens_only_the_recorded_raw_digest
        )
    )) {
        return;
    }
    let server = Server::new("unavailable");
    let fixture = Fixture::new("sha1", "regular");
    let url = format!("{}/repo.git", server.url);
    let raw = lfs::acquire(&fixture.source(), &url, &fixture.options(false), LIMITS).unwrap();
    assert!(
        raw.read("instruction.md")
            .unwrap()
            .starts_with(b"version https://git-lfs")
    );
    assert_eq!(server.calls(), 1);
    let reopened = lfs::acquire_locked(
        &fixture.source(),
        &url,
        &fixture.options(true),
        LIMITS,
        &raw.source_digest(),
    )
    .unwrap();
    assert_eq!(reopened.source_digest(), raw.source_digest());
    assert!(
        lfs::acquire_locked(
            &fixture.source(),
            &url,
            &fixture.options(true),
            LIMITS,
            &aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(b"different source")
        )
        .is_err()
    );
    assert_eq!(
        server.calls(),
        1,
        "explicit pointer lock fallback must remain offline"
    );
}

#[test]
fn cached_hydration_cannot_upgrade_an_explicit_raw_pointer_source_identity() {
    if isolated(concat!(
        module_path!(),
        "::",
        stringify!(cached_hydration_cannot_upgrade_an_explicit_raw_pointer_source_identity)
    )) {
        return;
    }
    use aiperf_eval::source::import::SourceAcquirer as _;
    let server = Server::new("ok");
    let fixture = Fixture::new("sha1", "regular");
    let source = fixture.source();
    let raw = aiperf_eval::source::import::NativeSourceAcquirer
        .acquire_artifact(&source)
        .unwrap();
    let url = format!("{}/repo.git", server.url);
    let hydrated = lfs::acquire(&source, &url, &fixture.options(false), LIMITS).unwrap();
    assert_ne!(hydrated.source_digest(), raw.source_digest());
    for offline in [false, true] {
        let reopened_raw = lfs::acquire_locked(
            &source,
            &url,
            &fixture.options(offline),
            LIMITS,
            &raw.source_digest(),
        )
        .unwrap();
        assert_eq!(reopened_raw.source_digest(), raw.source_digest());
        assert_eq!(
            reopened_raw.read("instruction.md").unwrap(),
            raw.read("instruction.md").unwrap()
        );
        assert_eq!(
            lfs::acquire_locked(
                &source,
                &url,
                &fixture.options(offline),
                LIMITS,
                &hydrated.source_digest()
            )
            .unwrap()
            .source_digest(),
            hydrated.source_digest()
        );
    }
    assert_eq!(
        server.calls(),
        2,
        "verified cache hits must make no further requests"
    );
}

#[test]
fn raw_pointer_lock_reopens_before_transport_with_cold_or_warm_cache() {
    if isolated(concat!(
        module_path!(),
        "::",
        stringify!(raw_pointer_lock_reopens_before_transport_with_cold_or_warm_cache)
    )) {
        return;
    }
    use aiperf_eval::source::import::SourceAcquirer as _;
    let server = Server::new("ok");
    let fixture = Fixture::new("sha1", "regular");
    let source = fixture.source();
    let raw = aiperf_eval::source::import::NativeSourceAcquirer
        .acquire_artifact(&source)
        .unwrap();
    let url = format!("{}/repo.git", server.url);
    for warm in [false, true] {
        if warm {
            let hydrated = lfs::acquire(&source, &url, &fixture.options(false), LIMITS).unwrap();
            assert_ne!(hydrated.source_digest(), raw.source_digest());
        }
        let calls = server.calls();
        for offline in [false, true] {
            let reopened = lfs::acquire_locked(
                &source,
                &url,
                &fixture.options(offline),
                LIMITS,
                &raw.source_digest(),
            )
            .unwrap();
            assert_eq!(reopened, raw);
            assert_eq!(server.calls(), calls, "raw match must precede transport");
        }
    }
    let hydrated = lfs::acquire(&source, &url, &fixture.options(true), LIMITS).unwrap();
    std::fs::remove_file(fixture.cached()).unwrap();
    let retained = lfs::acquire_locked(
        &source,
        &url,
        &fixture.options(true),
        LIMITS,
        &hydrated.source_digest(),
    )
    .unwrap();
    assert_eq!(retained.source_digest(), hydrated.source_digest());
    fixture.clear_prepared();
    assert!(
        lfs::acquire_locked(
            &source,
            &url,
            &fixture.options(true),
            LIMITS,
            &hydrated.source_digest(),
        )
        .is_err(),
        "a hydrated lock must not downgrade after losing the cached object"
    );
    assert_eq!(server.calls(), 2);
    for limits in [
        HarborDatasetSourceLimits { bytes: 1, ..LIMITS },
        HarborDatasetSourceLimits {
            entries: 1,
            ..LIMITS
        },
    ] {
        assert!(
            lfs::acquire_locked(
                &source,
                &url,
                &fixture.options(false),
                limits,
                &raw.source_digest()
            )
            .is_err(),
            "raw identity does not waive explicit source budgets"
        );
    }
    assert_eq!(server.calls(), 2);
}

#[test]
fn cached_large_objects_stream_into_repeated_targets_without_network() {
    if isolated(concat!(
        module_path!(),
        "::",
        stringify!(cached_large_objects_stream_into_repeated_targets_without_network)
    )) {
        return;
    }
    let server = Server::new("ok");
    let mut fixture = Fixture::new("sha1", "regular");
    let url = format!("{}/repo.git", server.url);
    let namespace = hash(url.as_bytes());
    let object = fixture.cache.path().join("payload");
    let size = 8 * 1024 * 1024 + 17;
    std::fs::File::create(&object)
        .unwrap()
        .set_len(size)
        .unwrap();
    let file_identity = |path: &Path| {
        let mut file = std::fs::File::open(path).unwrap();
        let mut digest = Sha256::new();
        let mut count = 0_u64;
        let mut buffer = [0_u8; 65536];
        loop {
            let n = file.read(&mut buffer).unwrap();
            if n == 0 {
                break;
            }
            digest.update(&buffer[..n]);
            count += n as u64;
        }
        (format!("{:x}", digest.finalize()), count)
    };
    let identity = file_identity(&object);
    assert_eq!(identity.1, size);
    let cached = fixture
        .cache
        .path()
        .join(format!("lfs-{namespace}-{}", identity.0));
    std::fs::rename(&object, &cached).unwrap();
    std::fs::set_permissions(&cached, std::fs::Permissions::from_mode(0o600)).unwrap();
    let instruction = fixture
        .cache
        .path()
        .join(format!("lfs-{namespace}-{}", hash(CONTENT)));
    std::fs::write(&instruction, CONTENT).unwrap();
    std::fs::set_permissions(instruction, std::fs::Permissions::from_mode(0o600)).unwrap();
    for name in ["large.bin", "large-copy.bin"] {
        std::fs::write(
            fixture.repository.path().join("environment").join(name),
            format!(
                "version https://git-lfs.github.com/spec/v1\noid sha256:{}\nsize {size}\n",
                identity.0
            ),
        )
        .unwrap();
    }
    git(fixture.repository.path(), &["add", "environment"]);
    git(
        fixture.repository.path(),
        &["commit", "-m", "large repeated pointers"],
    );
    fixture.revision = git(fixture.repository.path(), &["rev-parse", "HEAD"]);
    let source = lfs::acquire(
        &fixture.source(),
        &url,
        &fixture.options(false),
        HarborDatasetSourceLimits {
            bytes: u64::MAX,
            entries: usize::MAX,
        },
    )
    .unwrap();
    let output = private_tempdir();
    source.materialize_into(output.path()).unwrap();
    for name in ["large.bin", "large-copy.bin"] {
        assert_eq!(
            file_identity(&output.path().join("environment").join(name)),
            identity
        );
    }
    assert_eq!(source.read("instruction.md").unwrap(), CONTENT);
    assert_eq!(server.calls(), 0);
}

#[test]
fn batch_object_error_retains_raw_pointers_online_without_publishing_content() {
    if isolated(concat!(
        module_path!(),
        "::",
        stringify!(batch_object_error_retains_raw_pointers_online_without_publishing_content)
    )) {
        return;
    }
    let server = Server::new("object-error");
    let fixture = Fixture::new("sha1", "regular");
    let source = lfs::acquire(
        &fixture.source(),
        &format!("{}/repo.git", server.url),
        &fixture.options(false),
        LIMITS,
    )
    .unwrap();
    assert!(
        source
            .read("instruction.md")
            .unwrap()
            .starts_with(b"version https://git-lfs")
    );
    assert_eq!(server.calls(), 1);
    assert_eq!(
        std::fs::read_dir(fixture.cache.path())
            .unwrap()
            .filter(|entry| entry
                .as_ref()
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with("lfs-"))
            .count(),
        0
    );
}

#[test]
fn basic_defaults_and_cross_authority_redirects_preserve_content_without_forwarding_headers() {
    if isolated(concat!(module_path!(), "::", stringify!(basic_defaults_and_cross_authority_redirects_preserve_content_without_forwarding_headers))) { return; }
    for mode in ["defaults", "redirect"] {
        let sink = Server::new("sink");
        let redirect = mode == "redirect";
        let mode = if redirect {
            format!("redirect:{}/final", sink.url)
        } else {
            mode.to_owned()
        };
        let server = Server::new(mode);
        let fixture = Fixture::new("sha1", "regular");
        let source = lfs::acquire(
            &fixture.source(),
            &format!("{}/repo.git", server.url),
            &fixture.options(false),
            LIMITS,
        )
        .unwrap();
        assert_eq!(source.read("instruction.md").unwrap(), CONTENT);
        assert_eq!(server.calls(), 2);
        assert_eq!(sink.calls(), usize::from(redirect));
    }
}

fn operator_config(body: &str) {
    assert!(std::env::var_os("AIPERF_ISOLATED_INTEGRATION_TEST").is_some());
    let path = PathBuf::from(std::env::var_os("GIT_CONFIG_GLOBAL").unwrap());
    assert_eq!(path.file_name().unwrap(), "operator.gitconfig");
    assert!(path.starts_with(std::env::var_os("HOME").unwrap()));
    std::fs::write(
        path,
        format!("[core]\nhooksPath = /dev/null\nautocrlf = false\n[credential]\nhelper =\n{body}"),
    )
    .unwrap();
}

fn commit_fixture(fixture: &mut Fixture) {
    git(fixture.repository.path(), &["add", "."]);
    git(
        fixture.repository.path(),
        &["commit", "-m", "producer fixture"],
    );
    fixture.revision = git(fixture.repository.path(), &["rev-parse", "HEAD"]);
}

#[test]
fn private_index_conversion_preserves_nested_attributes_encoding_ident_modes_and_links() {
    // The operator attribute file reaches the conversion only through Git's own
    // `git var GIT_ATTR_GLOBAL`, which exists from Git 2.42; on an older build
    // `ConversionConfig::capture` deliberately drops it with a warning.
    let operator_attributes = operator_attributes_supported();
    if isolated(concat!(
        module_path!(),
        "::",
        stringify!(
            private_index_conversion_preserves_nested_attributes_encoding_ident_modes_and_links
        )
    )) {
        // The isolated child's stderr is captured, so report the capability
        // skip from the parent where a plain --nocapture run can show it.
        if !operator_attributes {
            eprintln!(
                "SKIP: operator attribute conversion and its refusal require git >= 2.42 \
                 (git var GIT_ATTR_GLOBAL); environment/sample.operator and the \
                 directory-selecting symlink refusal are not asserted"
            );
        }
        return;
    }
    let attributes = private_tempdir();
    let target = attributes.path().join("operator-attributes");
    let link = attributes.path().join("attributes-link");
    std::fs::write(&target, "*.operator text eol=crlf\n").unwrap();
    std::os::unix::fs::symlink(&target, &link).unwrap();
    operator_config(&format!("[core]\nattributesFile = {}\n", link.display()));
    let mut fixture = Fixture::new("sha1", "missing");
    let task = fixture.repository.path().join("tasks/alpha");
    std::fs::create_dir_all(task.join("environment")).unwrap();
    std::fs::write(task.join("task.toml"), b"version = '1.0'\n").unwrap();
    std::fs::write(fixture.repository.path().join(".gitattributes"), "*.crlf text eol=crlf\n*.ident ident\n*.utf16 text working-tree-encoding=UTF-16LE eol=crlf\n*.txt text eol=crlf\n").unwrap();
    std::fs::write(
        fixture.repository.path().join("tasks/.gitattributes"),
        "*.txt text eol=lf\n",
    )
    .unwrap();
    std::fs::write(
        task.join("environment/.gitattributes"),
        "override.txt text eol=crlf\n",
    )
    .unwrap();
    for (name, bytes) in [
        ("sample.crlf", b"alpha\nbeta\n".as_slice()),
        ("sample.ident", b"$Id$\n".as_slice()),
        ("sample.operator", b"operator\n".as_slice()),
        ("parent.txt", b"parent\n".as_slice()),
        ("override.txt", b"child\n".as_slice()),
    ] {
        std::fs::write(task.join("environment").join(name), bytes).unwrap();
    }
    let utf16 = "alpha\nsnowman \u{2603}\n"
        .encode_utf16()
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<_>>();
    std::fs::write(task.join("environment/sample.utf16"), utf16).unwrap();
    std::fs::set_permissions(
        task.join("environment/sample.crlf"),
        std::fs::Permissions::from_mode(0o755),
    )
    .unwrap();
    std::os::unix::fs::symlink("sample.crlf", task.join("environment/alias")).unwrap();
    commit_fixture(&mut fixture);
    let source = HarborSource::pinned_git(
        fixture.repository.path().to_str().unwrap(),
        &fixture.revision,
        "tasks/alpha/task.toml",
    )
    .unwrap();
    let acquired = lfs::acquire(
        &source,
        "https://example.invalid/no-lfs.git",
        &fixture.options(false),
        LIMITS,
    )
    .unwrap();
    assert_eq!(
        acquired.read("environment/sample.crlf").unwrap(),
        b"alpha\r\nbeta\r\n"
    );
    assert_eq!(
        acquired.read("environment/alias").unwrap(),
        b"alpha\r\nbeta\r\n"
    );
    assert_eq!(
        acquired.read("environment/parent.txt").unwrap(),
        b"parent\n"
    );
    // The operator-attribute conversion is asserted only where the capability
    // exists; the parent already reported why when it does not.
    if operator_attributes {
        assert_eq!(
            acquired.read("environment/sample.operator").unwrap(),
            b"operator\r\n"
        );
    }
    assert_eq!(
        acquired.read("environment/override.txt").unwrap(),
        b"child\r\n"
    );
    let oid = git(
        fixture.repository.path(),
        &[
            "rev-parse",
            &format!("{}:tasks/alpha/environment/sample.ident", fixture.revision),
        ],
    );
    assert_eq!(
        acquired.read("environment/sample.ident").unwrap(),
        format!("$Id: {oid} $\n").as_bytes()
    );
    assert_eq!(
        acquired.read("environment/sample.utf16").unwrap(),
        "alpha\r\nsnowman \u{2603}\r\n"
            .encode_utf16()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>()
    );
    let out = private_tempdir();
    acquired.materialize_into(out.path()).unwrap();
    assert_eq!(
        std::fs::metadata(out.path().join("environment/sample.crlf"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o755
    );
    assert!(
        !std::fs::symlink_metadata(out.path().join("environment/alias"))
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert!(acquired.read(".git/config").is_err());
    std::fs::remove_file(&link).unwrap();
    std::os::unix::fs::symlink(attributes.path(), &link).unwrap();
    // Refusing a directory-selecting operator symlink presumes the operator
    // attribute file is retained at all, which needs the same capability.
    if operator_attributes {
        assert!(
            lfs::acquire(
                &source,
                "https://example.invalid/no-lfs.git",
                &fixture.options(false),
                LIMITS,
            )
            .is_err(),
            "operator symlinks may not select directory or special payloads"
        );
    }
}

#[test]
fn configured_lfs_matrix_preserves_pointer_selection_and_authored_root_support() {
    if isolated(concat!(
        module_path!(),
        "::",
        stringify!(configured_lfs_matrix_preserves_pointer_selection_and_authored_root_support)
    )) {
        return;
    }
    assert!(
        std::process::Command::new("git-lfs")
            .arg("version")
            .status()
            .unwrap()
            .success()
    );
    for layout in ["root-attrs", "nested-attrs", "root-task", "no-attrs"] {
        for (filter, clean) in [(false, false), (false, true), (true, false), (true, true)] {
            operator_config(&format!(
                "[filter \"lfs\"]\n{}{}",
                if filter {
                    "process = git-lfs filter-process\nsmudge = git-lfs smudge -- %f\nrequired = true\n"
                } else {
                    ""
                },
                if clean {
                    "clean = git-lfs clean -- %f\n"
                } else {
                    ""
                },
            ));
            let server = Server::new("ok");
            let mut fixture = Fixture::new("sha1", "missing");
            let task = if layout == "root-task" {
                fixture.repository.path().to_path_buf()
            } else {
                fixture.repository.path().join("tasks/alpha")
            };
            std::fs::create_dir_all(task.join("environment")).unwrap();
            std::fs::write(task.join("task.toml"), b"version = '1.0'\n").unwrap();
            let pointer = format!(
                "version https://git-lfs.github.com/spec/v1\noid sha256:{}\nsize {}\n",
                hash(CONTENT),
                CONTENT.len()
            );
            std::fs::write(task.join("environment/payload.bin"), &pointer).unwrap();
            std::fs::write(task.join("unattributed.txt"), &pointer).unwrap();
            if layout != "no-attrs" {
                let attributes = if layout == "nested-attrs" {
                    task.join(".gitattributes")
                } else {
                    fixture.repository.path().join(".gitattributes")
                };
                std::fs::write(attributes, "payload.bin filter=lfs -text\n").unwrap();
            }
            commit_fixture(&mut fixture);
            let package = if layout == "root-task" {
                "task.toml"
            } else {
                "tasks/alpha/task.toml"
            };
            let source = HarborSource::pinned_git(
                fixture.repository.path().to_str().unwrap(),
                &fixture.revision,
                package,
            )
            .unwrap();
            let acquired = lfs::acquire(
                &source,
                &format!("{}/repo.git", server.url),
                &fixture.options(false),
                LIMITS,
            )
            .unwrap();
            let hydrated = layout != "no-attrs" && (filter || layout == "root-task" && clean);
            assert_eq!(
                acquired.read("environment/payload.bin").unwrap(),
                if hydrated {
                    CONTENT
                } else {
                    pointer.as_bytes()
                },
                "{layout}/filter={filter}/clean={clean}"
            );
            assert_eq!(
                acquired.read("unattributed.txt").unwrap(),
                pointer.as_bytes()
            );
            assert_eq!(
                server.calls(),
                if hydrated || layout == "root-task" {
                    2
                } else {
                    0
                },
                "root pull fetches even when checkout lacks clean"
            );
            assert!(acquired.read("task.toml").is_ok());
            assert!(acquired.read(".git/config").is_err());
        }
    }
}

#[test]
fn uppercase_lfs_driver_never_enables_lowercase_checkout_or_smudge() {
    if isolated(concat!(
        module_path!(),
        "::",
        stringify!(uppercase_lfs_driver_never_enables_lowercase_checkout_or_smudge)
    )) {
        return;
    }
    for root_task in [false, true] {
        operator_config(
            "[filter \"LFS\"]\nclean = git-lfs clean -- %f\nprocess = git-lfs filter-process\nrequired = true\n",
        );
        let server = Server::new("ok");
        let mut fixture = Fixture::new("sha1", "missing");
        let task = if root_task {
            fixture.repository.path().to_owned()
        } else {
            fixture.repository.path().join("tasks/alpha")
        };
        std::fs::create_dir_all(&task).unwrap();
        std::fs::write(task.join("task.toml"), b"version = '1.0'\n").unwrap();
        std::fs::write(
            fixture.repository.path().join(".gitattributes"),
            "*.bin filter=lfs -text\n",
        )
        .unwrap();
        let pointer = format!(
            "version https://git-lfs.github.com/spec/v1\noid sha256:{}\nsize {}\n",
            hash(CONTENT),
            CONTENT.len(),
        );
        std::fs::write(task.join("payload.bin"), &pointer).unwrap();
        commit_fixture(&mut fixture);
        let source = HarborSource::pinned_git(
            fixture.repository.path().to_str().unwrap(),
            &fixture.revision,
            if root_task {
                "task.toml"
            } else {
                "tasks/alpha/task.toml"
            },
        )
        .unwrap();
        let prepared = lfs::acquire(
            &source,
            &format!("{}/repo.git", server.url),
            &fixture.options(false),
            LIMITS,
        )
        .unwrap();
        assert_eq!(prepared.read("payload.bin").unwrap(), pointer.as_bytes());
        assert_eq!(
            server.calls(),
            if root_task { 2 } else { 0 },
            "uppercase clean cannot enable checkout, but root pull can still fetch"
        );
    }
}

#[test]
fn lfs_path_selection_preserves_exclusions_for_smudge_and_root_explicit_pull() {
    if isolated(concat!(
        module_path!(),
        "::",
        stringify!(lfs_path_selection_preserves_exclusions_for_smudge_and_root_explicit_pull)
    )) {
        return;
    }
    for root_task in [false, true] {
        operator_config(if root_task {
            "[filter \"lfs\"]\nclean = git-lfs clean -- %f\n"
        } else {
            "[filter \"lfs\"]\nprocess = git-lfs filter-process\nrequired = true\n"
        });
        let server = Server::new("ok");
        let mut fixture = Fixture::new("sha1", "missing");
        let task = if root_task {
            fixture.repository.path().to_owned()
        } else {
            fixture.repository.path().join("tasks/alpha")
        };
        std::fs::create_dir_all(task.join("environment")).unwrap();
        std::fs::write(task.join("task.toml"), b"version = '1.0'\n").unwrap();
        std::fs::write(
            fixture.repository.path().join(".gitattributes"),
            "*.bin filter=lfs -text\n",
        )
        .unwrap();
        let prefix = if root_task {
            "environment"
        } else {
            "tasks/alpha/environment"
        };
        std::fs::write(
            fixture.repository.path().join(".lfsconfig"),
            format!("[lfs]\nfetchinclude = {prefix}/*\nfetchexclude = {prefix}/excluded.bin\n"),
        )
        .unwrap();
        let pointer = format!(
            "version https://git-lfs.github.com/spec/v1\noid sha256:{}\nsize {}\n",
            hash(CONTENT),
            CONTENT.len()
        );
        for name in ["selected.bin", "excluded.bin"] {
            std::fs::write(task.join("environment").join(name), &pointer).unwrap();
        }
        commit_fixture(&mut fixture);
        let source = HarborSource::pinned_git(
            fixture.repository.path().to_str().unwrap(),
            &fixture.revision,
            if root_task {
                "task.toml"
            } else {
                "tasks/alpha/task.toml"
            },
        )
        .unwrap();
        let prepared = lfs::acquire(
            &source,
            &format!("{}/repo.git", server.url),
            &fixture.options(false),
            LIMITS,
        )
        .unwrap();
        assert_eq!(prepared.read("environment/selected.bin").unwrap(), CONTENT);
        assert_eq!(
            prepared.read("environment/excluded.bin").unwrap(),
            pointer.as_bytes()
        );
        assert_eq!(server.calls(), 2);
    }
}

#[test]
fn prepared_offline_snapshot_never_executes_changed_operator_filter_or_configuration() {
    if isolated(concat!(
        module_path!(),
        "::",
        stringify!(
            prepared_offline_snapshot_never_executes_changed_operator_filter_or_configuration
        )
    )) {
        return;
    }
    let root = private_tempdir();
    let helper = root.path().join("operator-filter");
    let marker = root.path().join("calls");
    let observed = root.path().join("configuration");
    std::fs::write(&helper, format!("#!/bin/sh\nprintf 'call\\n' >> '{}'\nprintf 'hub=%s\\n' \"$HARBOR_TEST_TOKEN\" >> '{}'\ngit config --list >> '{}'\nprintf 'prepared\\n'\ncat\n", marker.display(), observed.display(), observed.display())).unwrap();
    std::fs::set_permissions(&helper, std::fs::Permissions::from_mode(0o700)).unwrap();
    operator_config(&format!(
        "[filter \"owned\"]\nsmudge = {}\nrequired = true\n[http]\nextraHeader = FETCH_AUTH_CANARY\n",
        helper.display()
    ));
    let mut fixture = Fixture::new("sha1", "missing");
    std::fs::write(
        fixture.repository.path().join(".gitattributes"),
        "data.txt filter=owned\n",
    )
    .unwrap();
    std::fs::write(fixture.repository.path().join("data.txt"), b"line\n").unwrap();
    commit_fixture(&mut fixture);
    let source = fixture.source();
    let url = "https://example.invalid/no-lfs.git";
    let prepared = lfs::acquire(&source, url, &fixture.options(false), LIMITS).unwrap();
    assert_eq!(prepared.read("data.txt").unwrap(), b"prepared\nline\n");
    let configuration = std::fs::read_to_string(&observed).unwrap();
    assert!(!configuration.contains("FETCH_AUTH_CANARY"));
    assert!(!configuration.contains("HUB_CANARY"));
    let count = std::fs::read(&marker).unwrap();
    std::fs::remove_file(&helper).unwrap();
    operator_config("this is intentionally invalid configuration\n");
    let replay = lfs::acquire_locked(
        &source,
        url,
        &fixture.options(true),
        LIMITS,
        &prepared.source_digest(),
    )
    .unwrap();
    assert_eq!(replay, prepared);
    assert_eq!(std::fs::read(&marker).unwrap(), count);
    let entry = std::fs::read_dir(fixture.cache.path())
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| {
            path.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("prepared-")
        })
        .unwrap();
    let digest_dir = std::fs::read_dir(entry)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| !path.file_name().unwrap().to_string_lossy().starts_with('.'))
        .unwrap();
    std::fs::write(digest_dir.join("tree/data.txt"), b"corrupt\n").unwrap();
    assert!(
        lfs::acquire_locked(
            &source,
            url,
            &fixture.options(true),
            LIMITS,
            &prepared.source_digest()
        )
        .is_err()
    );
}

#[test]
fn contained_lfs_includes_and_conditions_route_data_without_host_include_reads() {
    if isolated(concat!(
        module_path!(),
        "::",
        stringify!(contained_lfs_includes_and_conditions_route_data_without_host_include_reads)
    )) {
        return;
    }
    let first = Server::new("ok");
    let selected = Server::new("ok");
    let mut fixture = Fixture::new("sha1", "regular");
    std::fs::create_dir(fixture.repository.path().join("config")).unwrap();
    std::fs::write(
        fixture.repository.path().join("config/base.ini"),
        format!("[lfs]\nurl = {}/repo.git/info/lfs\n", first.url),
    )
    .unwrap();
    std::fs::write(
        fixture.repository.path().join("config/selected.ini"),
        format!("[lfs]\nurl = {}/repo.git/info/lfs\n", selected.url),
    )
    .unwrap();
    std::fs::write(fixture.repository.path().join(".lfsconfig"), format!("[include]\npath = config/base.ini\n[includeIf \"hasconfig:remote.*.url:{}/*\"]\npath = config/selected.ini\n", first.url)).unwrap();
    commit_fixture(&mut fixture);
    let source_url = format!("{}/different-source.git", first.url);
    let prepared = lfs::acquire(
        &fixture.source(),
        &source_url,
        &fixture.options(false),
        LIMITS,
    )
    .unwrap();
    assert_eq!(prepared.read("instruction.md").unwrap(), CONTENT);
    assert_eq!(first.calls(), 0);
    assert_eq!(selected.calls(), 2);
    let outside = private_tempdir();
    let host = outside.path().join("host-config");
    std::fs::write(&host, "[lfs]\nurl = https://MUST_NOT_ROUTE.invalid\n").unwrap();
    std::fs::write(
        fixture.repository.path().join(".lfsconfig"),
        format!("[include]\npath = {}\n", host.display()),
    )
    .unwrap();
    commit_fixture(&mut fixture);
    assert!(
        lfs::acquire(
            &fixture.source(),
            &source_url,
            &fixture.options(false),
            LIMITS
        )
        .is_err()
    );
    assert_eq!(first.calls(), 0);
    assert_eq!(selected.calls(), 2);
}

#[test]
fn authored_lfs_endpoint_authentication_looks_up_each_exact_target_not_git_authority() {
    if isolated(concat!(
        module_path!(),
        "::",
        stringify!(
            authored_lfs_endpoint_authentication_looks_up_each_exact_target_not_git_authority
        )
    )) {
        return;
    }
    let helper_root = private_tempdir();
    let helper = helper_root.path().join("endpoint-credentials");
    let requests = helper_root.path().join("requests");
    let configuration = helper_root.path().join("configuration");
    std::fs::write(&helper, format!("#!/bin/sh\ncat >> '{}'\nprintf 'hub=%s\\n' \"$HARBOR_TEST_TOKEN\" >> '{}'\ngit config --list >> '{}'\nprintf 'username=endpoint\\npassword=only\\n'\n", requests.display(), configuration.display(), configuration.display())).unwrap();
    std::fs::set_permissions(&helper, std::fs::Permissions::from_mode(0o700)).unwrap();
    // This replaces the isolated defaults; root checkout needs an explicit clean driver.
    operator_config(&format!(
        "[filter \"lfs\"]\nclean = git-lfs clean -- %f\n[credential]\nhelper = !{}\n[http]\nextraHeader = FETCH_AUTH_CANARY\n",
        helper.display()
    ));
    for mode in ["auth", "auth-query", "auth-root"] {
        let server = Server::new(mode);
        let mut fixture = Fixture::new("sha1", "regular");
        std::fs::write(
            fixture.repository.path().join(".lfsconfig"),
            format!("[lfs]\nurl = {}/repo.git/info/lfs\n", server.url),
        )
        .unwrap();
        commit_fixture(&mut fixture);
        let source_url = format!("{}/original-git-authority.git", server.url);
        let source = lfs::acquire(
            &fixture.source(),
            &source_url,
            &fixture.options(false),
            LIMITS,
        )
        .unwrap();
        assert_eq!(source.read("instruction.md").unwrap(), CONTENT);
        let lookups = std::fs::read_to_string(&requests).unwrap();
        assert!(lookups.contains("path=repo.git/info/lfs/objects/batch"));
        assert!(lookups.contains("path=blob"));
        if mode == "auth-query" {
            assert!(lookups.contains("path=blob?token=fixture-query\n"));
        }
        assert!(!lookups.contains("original-git-authority"));
        let config = std::fs::read_to_string(&configuration).unwrap();
        assert!(!config.contains("FETCH_AUTH_CANARY"));
        assert!(!config.contains("HUB_CANARY"));
        assert_eq!(server.calls(), 4);
    }
}

#[test]
fn trusted_operator_hasconfig_selects_source_bound_filter_and_attributes() {
    // The included file selects the filter through the operator attribute file,
    // which reaches the conversion only via `git var GIT_ATTR_GLOBAL` (Git 2.42+).
    // Without it the conversion drops operator attributes by design, so the
    // source-bound filter can never engage.
    let operator_attributes = operator_attributes_supported();
    if isolated(concat!(
        module_path!(),
        "::",
        stringify!(trusted_operator_hasconfig_selects_source_bound_filter_and_attributes)
    )) {
        // The isolated child's stderr is captured, so report the capability
        // skip from the parent where a plain --nocapture run can show it.
        if !operator_attributes {
            eprintln!(
                "SKIP: source-bound operator attributes require git >= 2.42 \
                 (git var GIT_ATTR_GLOBAL); hasconfig filter selection not asserted"
            );
        }
        return;
    }
    if !operator_attributes {
        return;
    }
    let root = private_tempdir();
    let helper = root.path().join("source-filter");
    let attributes = root.path().join("attributes");
    let included = root.path().join("source.gitconfig");
    std::fs::write(&helper, "#!/bin/sh\nprintf 'source-selected\\n'\ncat\n").unwrap();
    std::fs::set_permissions(&helper, std::fs::Permissions::from_mode(0o700)).unwrap();
    std::fs::write(&attributes, "bound.txt filter=owned\n").unwrap();
    std::fs::write(
        &included,
        format!(
            "[filter \"owned\"]\nsmudge = {}\nrequired = true\n[core]\nattributesFile = {}\n",
            helper.display(),
            attributes.display()
        ),
    )
    .unwrap();
    let source_url = "https://example.invalid/source-bound.git";
    operator_config(&format!(
        "[includeIf \"hasconfig:remote.*.url:{source_url}\"]\npath = {}\n",
        included.display()
    ));
    let mut fixture = Fixture::new("sha1", "missing");
    std::fs::write(fixture.repository.path().join("bound.txt"), b"line\n").unwrap();
    commit_fixture(&mut fixture);
    for (url, expected) in [
        (source_url, b"source-selected\nline\n".as_slice()),
        ("https://example.invalid/other.git", b"line\n".as_slice()),
    ] {
        let prepared =
            lfs::acquire(&fixture.source(), url, &fixture.options(false), LIMITS).unwrap();
        assert_eq!(prepared.read("bound.txt").unwrap(), expected);
    }
}

#[test]
fn malformed_authored_lfsconfig_is_inert_without_lfs_activity() {
    if isolated(concat!(
        module_path!(),
        "::",
        stringify!(malformed_authored_lfsconfig_is_inert_without_lfs_activity)
    )) {
        return;
    }
    let mut fixture = Fixture::new("sha1", "missing");
    let malformed = b"[this configuration is deliberately invalid\n";
    std::fs::write(fixture.repository.path().join(".lfsconfig"), malformed).unwrap();
    std::fs::create_dir_all(fixture.repository.path().join("tasks/alpha")).unwrap();
    std::fs::write(
        fixture.repository.path().join("tasks/alpha/task.toml"),
        b"version = '1.0'\n",
    )
    .unwrap();
    std::fs::write(
        fixture.repository.path().join("tasks/alpha/plain.txt"),
        b"plain\n",
    )
    .unwrap();
    commit_fixture(&mut fixture);
    for installed in [false, true] {
        operator_config(if installed {
            "[filter \"lfs\"]\nprocess = git-lfs filter-process\nrequired = true\n"
        } else {
            ""
        });
        for package in ["task.toml", "tasks/alpha/task.toml"] {
            let source = HarborSource::pinned_git(
                fixture.repository.path().to_str().unwrap(),
                &fixture.revision,
                package,
            )
            .unwrap();
            let prepared = lfs::acquire(
                &source,
                "https://example.invalid/no-lfs.git",
                &fixture.options(false),
                LIMITS,
            )
            .unwrap();
            if package == "task.toml" {
                assert_eq!(prepared.read(".lfsconfig").unwrap(), malformed);
            } else {
                assert_eq!(prepared.read("plain.txt").unwrap(), b"plain\n");
            }
        }
    }
}

#[test]
fn absent_lfs_process_uses_configured_smudge_with_authenticated_prefetch() {
    if isolated(concat!(
        module_path!(),
        "::",
        stringify!(absent_lfs_process_uses_configured_smudge_with_authenticated_prefetch)
    )) {
        return;
    }
    let helper_root = private_tempdir();
    let helper = helper_root.path().join("endpoint-credentials");
    let requests = helper_root.path().join("requests");
    std::fs::write(
        &helper,
        format!(
            "#!/bin/sh\ncat >> '{}'\nprintf 'username=endpoint\\npassword=only\\n'\n",
            requests.display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&helper, std::fs::Permissions::from_mode(0o700)).unwrap();
    operator_config(&format!(
        "[filter \"lfs\"]\nsmudge = git-lfs smudge -- %f\nrequired = true\n[credential]\nhelper = !{}\n",
        helper.display()
    ));
    let server = Server::new("auth");
    let mut fixture = Fixture::new("sha1", "missing");
    std::fs::write(
        fixture.repository.path().join(".lfsconfig"),
        format!("[lfs]\nurl = {}/repo.git/info/lfs\n", server.url),
    )
    .unwrap();
    std::fs::write(
        fixture.repository.path().join(".gitattributes"),
        "*.bin filter=lfs -text\n",
    )
    .unwrap();
    let task = fixture.repository.path().join("tasks/alpha");
    std::fs::create_dir_all(&task).unwrap();
    std::fs::write(task.join("task.toml"), b"version = '1.0'\n").unwrap();
    std::fs::write(
        task.join("payload.bin"),
        format!(
            "version https://git-lfs.github.com/spec/v1\noid sha256:{}\nsize {}\n",
            hash(CONTENT),
            CONTENT.len()
        ),
    )
    .unwrap();
    commit_fixture(&mut fixture);
    let source = HarborSource::pinned_git(
        fixture.repository.path().to_str().unwrap(),
        &fixture.revision,
        "tasks/alpha/task.toml",
    )
    .unwrap();
    let prepared = lfs::acquire(
        &source,
        &format!("{}/original-git-authority.git", server.url),
        &fixture.options(false),
        LIMITS,
    )
    .unwrap();
    assert_eq!(prepared.read("payload.bin").unwrap(), CONTENT);
    let lookups = std::fs::read_to_string(&requests).unwrap();
    assert!(lookups.contains("path=repo.git/info/lfs/objects/batch\n"));
    assert!(lookups.contains("path=blob\n"));
    assert!(!lookups.contains("original-git-authority"));
    assert_eq!(
        server.calls(),
        4,
        "native independent prefetch authenticates batch and object; the private smudge helper has no credential capability"
    );
}

#[test]
fn configured_empty_lfs_process_blocks_smudge_without_prefetch() {
    if isolated(concat!(
        module_path!(),
        "::",
        stringify!(configured_empty_lfs_process_blocks_smudge_without_prefetch)
    )) {
        return;
    }
    for required in [false, true] {
        operator_config(&format!(
            "[filter \"lfs\"]\nprocess =\nsmudge = git-lfs smudge -- %f\nrequired = {required}\n"
        ));
        let server = Server::new("auth");
        let mut fixture = Fixture::new("sha1", "missing");
        std::fs::write(
            fixture.repository.path().join(".lfsconfig"),
            b"deliberately malformed but inactive authored LFS configuration\n",
        )
        .unwrap();
        std::fs::write(
            fixture.repository.path().join(".gitattributes"),
            "*.bin filter=lfs -text\n",
        )
        .unwrap();
        let task = fixture.repository.path().join("tasks/alpha");
        std::fs::create_dir_all(&task).unwrap();
        std::fs::write(task.join("task.toml"), b"version = '1.0'\n").unwrap();
        let pointer = format!(
            "version https://git-lfs.github.com/spec/v1\noid sha256:{}\nsize {}\n",
            hash(CONTENT),
            CONTENT.len()
        );
        std::fs::write(task.join("payload.bin"), &pointer).unwrap();
        commit_fixture(&mut fixture);
        let source = HarborSource::pinned_git(
            fixture.repository.path().to_str().unwrap(),
            &fixture.revision,
            "tasks/alpha/task.toml",
        )
        .unwrap();
        let prepared = lfs::acquire(
            &source,
            &format!("{}/original-git-authority.git", server.url),
            &fixture.options(false),
            LIMITS,
        );
        if required {
            assert!(
                prepared.is_err(),
                "Git rejects a required empty process driver"
            );
        } else {
            assert_eq!(
                prepared.unwrap().read("payload.bin").unwrap(),
                pointer.as_bytes()
            );
        }
        assert_eq!(
            server.calls(),
            0,
            "empty process never falls back to smudge"
        );
    }
}

#[test]
fn captured_lfs_extensions_use_authored_order_exact_names_and_offline_bytes() {
    if isolated(concat!(
        module_path!(),
        "::",
        stringify!(captured_lfs_extensions_use_authored_order_exact_names_and_offline_bytes)
    )) {
        return;
    }
    for (root_task, smudge) in [(false, true), (true, false), (true, true)] {
        let helpers = private_tempdir();
        let helper = helpers.path().join("extension");
        let calls = helpers.path().join("calls");
        std::fs::write(
            &helper,
            b"#!/usr/bin/python3 -I\nimport sys\nb=sys.stdin.buffer.read()\nwith open(sys.argv[3], 'ab') as log:\n log.write((sys.argv[1] + '\\t' + sys.argv[2] + '\\n').encode())\nsys.stdout.buffer.write(b + b':First' if sys.argv[1] == 'first' else b[::-1] + b':Last')\n",
        )
        .unwrap();
        std::fs::set_permissions(&helper, std::fs::Permissions::from_mode(0o700)).unwrap();
        operator_config(&format!(
            "[filter \"lfs\"]\nclean = git-lfs clean -- %f\n{}[lfs \"extension.First\"]\nsmudge = {} first %f {}\nclean = /bin/false\npriority = 0\n[lfs \"extension.Last\"]\nsmudge = {} last %f {}\nclean = /bin/false\npriority = 9\n",
            if smudge {
                "process = git-lfs filter-process\nrequired = true\n"
            } else {
                ""
            },
            helper.display(),
            calls.display(),
            helper.display(),
            calls.display(),
        ));
        let server = Server::new("ok");
        let mut fixture = Fixture::new("sha1", "missing");
        let task = if root_task {
            fixture.repository.path().to_owned()
        } else {
            fixture.repository.path().join("tasks/alpha")
        };
        std::fs::create_dir_all(task.join("environment")).unwrap();
        std::fs::write(task.join("task.toml"), b"version = '1.0'\n").unwrap();
        std::fs::write(
            fixture.repository.path().join(".gitattributes"),
            "*.bin filter=lfs -text\n",
        )
        .unwrap();
        let mut first = CONTENT.to_vec();
        first.extend_from_slice(b":First");
        let mut final_bytes = first.iter().rev().copied().collect::<Vec<_>>();
        final_bytes.extend_from_slice(b":Last");
        let pointer = format!(
            "version https://git-lfs.github.com/spec/v1\next-1-Last sha256:{}\next-5-First sha256:{}\noid sha256:{}\nsize {}\n",
            hash(&final_bytes),
            hash(&first),
            hash(CONTENT),
            CONTENT.len(),
        );
        let name = "environment/payload [1]*?.bin";
        std::fs::write(task.join(name), &pointer).unwrap();
        std::fs::set_permissions(task.join(name), std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::write(task.join("environment/excluded.bin"), &pointer).unwrap();
        let excluded = if root_task {
            "environment/excluded.bin"
        } else {
            "tasks/alpha/environment/excluded.bin"
        };
        std::fs::write(
            fixture.repository.path().join(".lfsconfig"),
            format!("[lfs]\nfetchexclude = {excluded}\n[lfs \"extension.First\"]\nsmudge = /DO-NOT-EXECUTE-AUTHORED\npriority = 7\n"),
        ).unwrap();
        commit_fixture(&mut fixture);
        let source = HarborSource::pinned_git(
            fixture.repository.path().to_str().unwrap(),
            &fixture.revision,
            if root_task {
                "task.toml"
            } else {
                "tasks/alpha/task.toml"
            },
        )
        .unwrap();
        let url = format!("{}/repo.git", server.url);
        let prepared = lfs::acquire(&source, &url, &fixture.options(false), LIMITS).unwrap();
        assert_eq!(prepared.read(name).unwrap(), final_bytes);
        assert_eq!(
            prepared.read("environment/excluded.bin").unwrap(),
            pointer.as_bytes()
        );
        let output = private_tempdir();
        prepared.materialize_into(output.path()).unwrap();
        assert_eq!(
            std::fs::metadata(output.path().join(name))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o755
        );
        let log = std::fs::read_to_string(&calls).unwrap();
        assert_eq!(
            log.lines().count(),
            2,
            "already-materialized output must not run the root chain again"
        );
        let original = if root_task {
            name.to_owned()
        } else {
            format!("tasks/alpha/{name}")
        };
        // Both authored extensions run exactly once for this payload; the path
        // each one is handed is the toolchain's `%f` rendering (see
        // `names_authored_payload`), not the property under test.
        for role in ["first", "last"] {
            let seen = log
                .lines()
                .filter_map(|line| line.split_once('\t'))
                .filter(|(seen_role, _)| *seen_role == role)
                .map(|(_, seen_path)| seen_path)
                .collect::<Vec<_>>();
            assert_eq!(
                seen.len(),
                1,
                "extension {role} must run exactly once: {log:?}"
            );
            assert!(
                names_authored_payload(seen[0], &original),
                "extension {role} ran for an unrelated file: {seen:?}"
            );
        }
        assert_eq!(
            server.calls(),
            2,
            "stored object is fetched once, not extension outputs"
        );
        std::fs::remove_file(&helper).unwrap();
        operator_config("deliberately invalid changed operator configuration\n");
        let replayed = lfs::acquire(&source, &url, &fixture.options(true), LIMITS).unwrap();
        assert_eq!(replayed.source_digest(), prepared.source_digest());
        assert_eq!(replayed.read(name).unwrap(), final_bytes);
        assert_eq!(std::fs::read_to_string(&calls).unwrap(), log);
        assert_eq!(server.calls(), 2);
    }
}

#[test]
fn root_checkout_preserves_self_path_and_actual_index_clean_sibling_effects() {
    if isolated(concat!(
        module_path!(),
        "::",
        stringify!(root_checkout_preserves_self_path_and_actual_index_clean_sibling_effects)
    )) {
        return;
    }
    let helpers = private_tempdir();
    let helper = helpers.path().join("conversion");
    let calls = helpers.path().join("calls");
    let canonical = helpers.path().join("canonical-pointer");
    let pointer = format!(
        "version https://git-lfs.github.com/spec/v1\next-0-Check sha256:{}\noid sha256:{}\nsize {}\n",
        hash(CONTENT),
        hash(CONTENT),
        CONTENT.len(),
    );
    std::fs::write(&canonical, &pointer).unwrap();
    std::fs::write(&helper, format!(
        "#!/usr/bin/python3 -I\nimport hashlib,json,os,sys\nfrom pathlib import Path\nb=sys.stdin.buffer.read()\nrole,name=sys.argv[1:]\nown=Path(name).stat().st_size\nif role == 'smudge':\n assert own == 0\n result=b\nelse:\n Path('environment/sibling.txt').write_bytes(b'clean side effect\\n')\n Path('environment/sibling.txt').chmod(0o755)\n result=Path({:?}).read_bytes()\nwith open({:?}, 'a') as log:\n log.write(json.dumps(dict(role=role,cwd=os.getcwd(),name=name,own=own,input=hashlib.sha256(b).hexdigest())) + '\\n')\nsys.stdout.buffer.write(result)\n",
        canonical.to_str().unwrap(), calls.to_str().unwrap(),
    )).unwrap();
    std::fs::set_permissions(&helper, std::fs::Permissions::from_mode(0o700)).unwrap();
    operator_config(&format!(
        "[filter \"lfs\"]\nclean = {} clean %f\n[lfs \"extension.Check\"]\nsmudge = {} smudge %f\npriority = 0\n",
        helper.display(),
        helper.display(),
    ));
    let server = Server::new("ok");
    let mut fixture = Fixture::new("sha1", "missing");
    let name = "environment/payload [1]*?.bin";
    std::fs::write(fixture.repository.path().join(name), &pointer).unwrap();
    std::fs::write(
        fixture.repository.path().join("environment/sibling.txt"),
        b"authored sibling\n",
    )
    .unwrap();
    std::fs::write(
        fixture.repository.path().join(".gitattributes"),
        "*.bin filter=lfs -text\n",
    )
    .unwrap();
    commit_fixture(&mut fixture);
    let url = format!("{}/repo.git", server.url);
    let source = fixture.source();
    let prepared = lfs::acquire(&source, &url, &fixture.options(false), LIMITS).unwrap();
    assert_eq!(prepared.read(name).unwrap(), CONTENT);
    assert_eq!(
        prepared.read("environment/sibling.txt").unwrap(),
        b"clean side effect\n"
    );
    let output = private_tempdir();
    prepared.materialize_into(output.path()).unwrap();
    assert_eq!(
        std::fs::metadata(output.path().join("environment/sibling.txt"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o755
    );
    let log = std::fs::read_to_string(&calls).unwrap();
    let records = log
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        records
            .iter()
            .filter(|record| record["role"] == "smudge")
            .count(),
        1
    );
    assert!(
        records.iter().any(|record| record["role"] == "clean"),
        "actual retained-index refresh must invoke trusted clean"
    );
    for record in &records {
        let seen = record["name"].as_str().unwrap();
        assert!(
            names_authored_payload(seen, name),
            "trusted helper ran for an unrelated file: {seen}"
        );
        assert_eq!(record["input"], hash(CONTENT));
        assert_eq!(record["cwd"], records[0]["cwd"]);
        assert!(Path::new(record["cwd"].as_str().unwrap()).ends_with("worktree"));
        if record["role"] == "smudge" {
            assert_eq!(record["own"], 0);
        }
    }
    assert_eq!(server.calls(), 2);
    std::fs::remove_file(&helper).unwrap();
    operator_config("deliberately invalid changed operator configuration\n");
    let replayed = lfs::acquire(&source, &url, &fixture.options(true), LIMITS).unwrap();
    assert_eq!(replayed.source_digest(), prepared.source_digest());
    assert_eq!(
        replayed.read("environment/sibling.txt").unwrap(),
        b"clean side effect\n"
    );
    assert_eq!(std::fs::read_to_string(&calls).unwrap(), log);
    assert_eq!(server.calls(), 2);
}

#[test]
fn lfs_extension_hashes_and_operator_authority_are_not_bypassed() {
    if isolated(concat!(
        module_path!(),
        "::",
        stringify!(lfs_extension_hashes_and_operator_authority_are_not_bypassed)
    )) {
        return;
    }
    for root_task in [false, true] {
        for configured in [false, true] {
            operator_config(&format!(
                "[filter \"lfs\"]\nclean = git-lfs clean -- %f\n{}{}",
                if root_task {
                    ""
                } else {
                    "process = git-lfs filter-process\nrequired = true\n"
                },
                if configured {
                    "[lfs \"extension.Check\"]\nsmudge = /bin/cat\npriority = 5\n[lfs \"extension.Final\"]\nsmudge = /bin/cat\npriority = 1\n"
                } else {
                    ""
                },
            ));
            let server = Server::new("ok");
            let mut fixture = Fixture::new("sha1", "missing");
            let task = if root_task {
                fixture.repository.path().to_owned()
            } else {
                fixture.repository.path().join("tasks/alpha")
            };
            std::fs::create_dir_all(&task).unwrap();
            std::fs::write(task.join("task.toml"), b"version = '1.0'\n").unwrap();
            std::fs::write(
                fixture.repository.path().join(".gitattributes"),
                "*.bin filter=lfs -text\n",
            )
            .unwrap();
            std::fs::write(
                fixture.repository.path().join(".lfsconfig"),
                "[lfs \"extension.Check\"]\nsmudge = /bin/cat\npriority = 5\n[lfs \"extension.Final\"]\nsmudge = /bin/cat\npriority = 1\n",
            )
            .unwrap();
            let expected = if configured {
                hash(b"wrong extension output")
            } else {
                hash(CONTENT)
            };
            std::fs::write(task.join("payload.bin"), format!(
                "version https://git-lfs.github.com/spec/v1\next-1-Final sha256:{}\next-5-Check sha256:{expected}\noid sha256:{}\nsize {}\n", hash(CONTENT), hash(CONTENT), CONTENT.len(),
            )).unwrap();
            commit_fixture(&mut fixture);
            let source = HarborSource::pinned_git(
                fixture.repository.path().to_str().unwrap(),
                &fixture.revision,
                if root_task {
                    "task.toml"
                } else {
                    "tasks/alpha/task.toml"
                },
            )
            .unwrap();
            let acquired = lfs::acquire(
                &source,
                &format!("{}/repo.git", server.url),
                &fixture.options(false),
                LIMITS,
            );
            if root_task {
                assert_eq!(
                    acquired.unwrap().read("payload.bin").unwrap(),
                    b"",
                    "root pull retains actual empty failed-chain output, never stored main bytes"
                );
            } else {
                assert!(
                    acquired.is_err(),
                    "required checkout filter failure remains fatal"
                );
            }
            assert_eq!(server.calls(), 2);
        }
    }
}

#[test]
fn lfs_extension_budget_measures_final_output_not_stored_main_size() {
    if isolated(concat!(
        module_path!(),
        "::",
        stringify!(lfs_extension_budget_measures_final_output_not_stored_main_size)
    )) {
        return;
    }
    for expands in [false, true] {
        let helpers = private_tempdir();
        let helper = helpers.path().join("extension");
        let main = if expands {
            CONTENT.to_vec()
        } else {
            vec![b'e'; 2_000_000]
        };
        let final_bytes = if expands {
            vec![b'f'; 1_000_001]
        } else {
            b"decoded\n".to_vec()
        };
        std::fs::write(&helper, format!(
            "#!/usr/bin/python3 -I\nimport sys\nsys.stdin.buffer.read()\nsys.stdout.buffer.write({})\n",
            if expands { "b'f' * 1000001" } else { "b'decoded\\n'" },
        )).unwrap();
        std::fs::set_permissions(&helper, std::fs::Permissions::from_mode(0o700)).unwrap();
        operator_config(&format!(
            "[filter \"lfs\"]\nclean = git-lfs clean -- %f\n[lfs \"extension.Size\"]\nsmudge = {}\npriority = 0\n",
            helper.display()
        ));
        let server = Server::new("ok");
        let mut fixture = Fixture::new("sha1", "missing");
        std::fs::write(
            fixture.repository.path().join(".gitattributes"),
            "*.bin filter=lfs -text\n",
        )
        .unwrap();
        std::fs::write(fixture.repository.path().join("payload.bin"), format!(
            "version https://git-lfs.github.com/spec/v1\next-0-Size sha256:{}\noid sha256:{}\nsize {}\n", hash(&final_bytes), hash(&main), main.len(),
        )).unwrap();
        commit_fixture(&mut fixture);
        let url = format!("{}/repo.git", server.url);
        std::fs::write(
            fixture
                .cache
                .path()
                .join(format!("lfs-{}-{}", hash(url.as_bytes()), hash(&main))),
            &main,
        )
        .unwrap();
        let prepared = lfs::acquire(&fixture.source(), &url, &fixture.options(false), LIMITS);
        if expands {
            assert!(prepared.err().unwrap().to_string().contains("budget"));
        } else {
            assert_eq!(prepared.unwrap().read("payload.bin").unwrap(), final_bytes);
        }
        assert_eq!(server.calls(), 0);
    }
}

#[test]
fn native_basic_rejects_custom_transfer_unsafe_authority_size_and_hash() {
    if isolated(concat!(
        module_path!(),
        "::",
        stringify!(native_basic_rejects_custom_transfer_unsafe_authority_size_and_hash)
    )) {
        return;
    }
    for mode in [
        "custom",
        "authority",
        "metadata",
        "oversize",
        "corrupt",
        "duplicate",
        "unrequested",
        "batch-size",
        "missing-action",
        "redirect-loop",
    ] {
        let server = Server::new(mode);
        let fixture = Fixture::new("sha1", "regular");
        assert!(
            lfs::acquire(
                &fixture.source(),
                &format!("{}/repo.git", server.url),
                &fixture.options(false),
                LIMITS
            )
            .is_err(),
            "{mode}"
        );
        assert_eq!(
            server.calls(),
            match mode {
                "oversize" | "corrupt" => 2,
                "redirect-loop" => 4,
                _ => 1,
            }
        );
        assert_eq!(
            std::fs::read_dir(fixture.cache.path()).unwrap().count(),
            0,
            "unverified objects must never enter cache"
        );
    }
}
