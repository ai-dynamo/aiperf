// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public contract of the report I/O writer package.
//!
//! The only workspace crates imported here are `aiperf_results::report::io` and
//! `aiperf_core::clock`. The test crate declares no dependency on an implementation
//! crate, so a regression that pulls one back into the boundary fails this file
//! at compile time rather than at review time.
//!
//! The contract test for a package's public surface belongs with that
//! package, so the `artifact`, `report` and `services` suites live here.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RunOutcome;
use aiperf_results::report::io::artifact::{
    ArtifactAccess, ArtifactEntry, ArtifactError, DirectoryArtifacts,
};
use aiperf_results::report::io::report::{
    write_finalized_report_bytes_under, write_finalized_report_json,
};
use aiperf_results::report::io::services::{
    ArtifactService, CancellationService, ClockService, DirectTransportServices, GraphService,
    MetricsService,
};

/// A plugin-authored clock that needs no runtime crate.
struct FakeClock {
    now_ns: RefCell<i64>,
}

impl Clock for FakeClock {
    fn now_ns(&self) -> i64 {
        *self.now_ns.borrow()
    }

    fn sleep(self: Rc<Self>, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        *self.now_ns.borrow_mut() += duration_ns.max(0);
        Box::pin(std::future::ready(()))
    }

    fn is_virtual(&self) -> bool {
        true
    }

    fn drive(self: Rc<Self>, _body: Pin<Box<dyn Future<Output = ()> + '_>>) -> RunOutcome {
        RunOutcome { deadlocked: false }
    }
}

/// An in-memory capability-limited artifact store.
#[derive(Default)]
struct FakeArtifacts {
    entries: RefCell<BTreeMap<String, Vec<u8>>>,
}

impl ArtifactAccess for FakeArtifacts {
    fn list(&self) -> Result<Vec<ArtifactEntry>, ArtifactError> {
        Ok(self
            .entries
            .borrow()
            .iter()
            .map(|(relative_path, bytes)| ArtifactEntry {
                relative_path: relative_path.clone(),
                len: bytes.len() as u64,
            })
            .collect())
    }

    fn read(&self, relative_path: &str) -> Result<Vec<u8>, ArtifactError> {
        aiperf_results::report::io::artifact::check_relative(relative_path)?;
        self.entries
            .borrow()
            .get(relative_path)
            .cloned()
            .ok_or_else(|| ArtifactError::Rejected(format!("no artifact {relative_path}")))
    }

    fn create(&self, relative_path: &str, contents: &[u8]) -> Result<(), ArtifactError> {
        aiperf_results::report::io::artifact::check_relative(relative_path)?;
        self.entries
            .borrow_mut()
            .insert(relative_path.to_owned(), contents.to_vec());
        Ok(())
    }

    fn append(&self, relative_path: &str, contents: &[u8]) -> Result<(), ArtifactError> {
        aiperf_results::report::io::artifact::check_relative(relative_path)?;
        self.entries
            .borrow_mut()
            .entry(relative_path.to_owned())
            .or_default()
            .extend_from_slice(contents);
        Ok(())
    }
}

/// The sentinel this crate's only `raw_path` returns.
const NO_RAW_PATH: &str = "aiperf-report-io exposes no raw artifact path";

/// Compile-time proof that no artifact capability exposes a raw host path.
///
/// `raw_path` exists nowhere in `aiperf-report-io`, so this blanket extension is
/// the only candidate method resolution can find. Two production edits break the
/// call in `artifact_access_is_capability_limited`:
///
/// - adding `fn raw_path(&self)` to `ArtifactAccess` makes the call ambiguous
///   between two in-scope traits and this file stops compiling;
/// - adding an *inherent* `raw_path()` to `DirectoryArtifacts` silently wins
///   method resolution over this blanket impl, so the assertion either fails
///   (a different string) or stops type-checking (anything else, such as the
///   `&Path` an escape hatch would actually return).
///
/// The guard is therefore applied to the real host capability, not only to a
/// test-local fixture, because it is `DirectoryArtifacts` that holds the root.
trait NoRawPathEscapeHatch {
    fn raw_path(&self) -> &'static str {
        NO_RAW_PATH
    }
}

impl<T: ArtifactAccess> NoRawPathEscapeHatch for T {}

#[test]
fn artifact_access_is_capability_limited() {
    let artifacts = FakeArtifacts::default();
    artifacts.create("summary.json", b"{}").unwrap();
    artifacts.append("summary.json", b"\n").unwrap();
    assert_eq!(artifacts.read("summary.json").unwrap(), b"{}\n");
    assert_eq!(artifacts.list().unwrap().len(), 1);

    // The trait admits only approved relative paths.
    for rejected in ["/etc/passwd", "../escape.json", "", "a/../../b"] {
        assert!(
            artifacts.read(rejected).is_err(),
            "artifact access accepted {rejected:?}"
        );
    }

    // The real host capability, which is the type that actually owns a root:
    // no `raw_path()` exists on it, so the blanket extension wins resolution.
    let host = DirectoryArtifacts::new(std::env::temp_dir());
    assert_eq!(host.raw_path(), NO_RAW_PATH);
}

#[test]
fn a_finalized_report_projection_commits_exactly_once() {
    let directory = std::env::temp_dir().join(format!(
        "aiperf_report_io_public_contract_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&directory).unwrap();
    let path = directory.join("report.json");
    let _ = std::fs::remove_file(&path);

    write_finalized_report_json(&serde_json::json!({"schema_version": "2.0"}), &path).unwrap();
    let committed = std::fs::read_to_string(&path).unwrap();
    assert!(committed.contains("\"schema_version\": \"2.0\""));

    // The commit never replaces an existing authority.
    assert!(write_finalized_report_json(&serde_json::json!({}), &path).is_err());

    let _ = std::fs::remove_dir_all(&directory);
}

#[cfg(target_os = "linux")]
#[test]
fn rooted_artifact_bytes_preserve_json_jsonl_and_opaque_payloads_exactly() {
    let root = tempfile::tempdir().unwrap();
    let artifacts: [(&str, &[u8]); 4] = [
        (
            "plugin/summary.json",
            b"{ \"z\":1e+00, \"a\":\"\\u0061\", \"z\":2 }\r\n",
        ),
        (
            "plugin/events.jsonl",
            b"{\"event\":1}\r\n{ \"event\" : 2 }\n\n",
        ),
        ("plugin/opaque.bin", b"\x00\xff\r\n"),
        ("plugin/empty.jsonl", b""),
    ];
    for (relative, bytes) in artifacts {
        write_finalized_report_bytes_under(root.path(), relative, bytes).unwrap();
        assert_eq!(std::fs::read(root.path().join(relative)).unwrap(), bytes);
        assert!(write_finalized_report_bytes_under(root.path(), relative, b"replacement").is_err());
        assert_eq!(std::fs::read(root.path().join(relative)).unwrap(), bytes);
    }
    assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 1);
    assert_eq!(
        std::fs::read_dir(root.path().join("plugin"))
            .unwrap()
            .count(),
        4
    );
}

#[cfg(target_os = "linux")]
#[test]
fn rooted_artifact_bytes_reject_unsafe_paths_without_following_symlinks() {
    let root = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let victim = outside.path().join("victim.jsonl");
    std::fs::write(&victim, b"unchanged\n").unwrap();
    std::os::unix::fs::symlink(outside.path(), root.path().join("linked-parent")).unwrap();
    std::os::unix::fs::symlink(&victim, root.path().join("linked-leaf.jsonl")).unwrap();
    std::os::unix::fs::symlink(outside.path(), root.path().join("linked-root")).unwrap();

    for relative in [
        "",
        ".",
        "../escape.jsonl",
        "nested/../../escape.jsonl",
        "linked-parent/victim.jsonl",
        "linked-leaf.jsonl",
    ] {
        assert!(
            write_finalized_report_bytes_under(root.path(), relative, b"replacement").is_err(),
            "accepted {relative:?}"
        );
    }
    assert!(write_finalized_report_bytes_under(root.path(), &victim, b"replacement").is_err());
    assert!(
        write_finalized_report_bytes_under(
            root.path().join("linked-root"),
            "victim.jsonl",
            b"replacement",
        )
        .is_err()
    );
    assert_eq!(std::fs::read(&victim).unwrap(), b"unchanged\n");
    assert!(
        std::fs::symlink_metadata(root.path().join("linked-leaf.jsonl"))
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 3);
    assert_eq!(std::fs::read_dir(outside.path()).unwrap().count(), 1);
}

#[cfg(target_os = "linux")]
#[test]
fn rooted_artifact_bytes_concurrent_publication_has_one_complete_winner() {
    use std::sync::{Arc, Barrier};

    let root = tempfile::tempdir().unwrap();
    let barrier = Arc::new(Barrier::new(2));
    let payloads = [vec![b'a'; 128 * 1024], vec![b'b'; 256 * 1024]];
    let writers = payloads.clone().map(|bytes| {
        let root = root.path().to_path_buf();
        let barrier = Arc::clone(&barrier);
        std::thread::spawn(move || {
            barrier.wait();
            write_finalized_report_bytes_under(root, "events.jsonl", &bytes)
        })
    });
    let outcomes = writers.map(|writer| writer.join().unwrap());
    assert_eq!(outcomes.iter().filter(|outcome| outcome.is_ok()).count(), 1);
    let winner = outcomes.iter().position(|outcome| outcome.is_ok()).unwrap();
    assert_eq!(
        std::fs::read(root.path().join("events.jsonl")).unwrap(),
        payloads[winner]
    );
    assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 1);
}

#[cfg(not(target_os = "linux"))]
#[test]
fn rooted_artifact_bytes_fail_closed_without_linux_unnamed_inodes() {
    let root = tempfile::tempdir().unwrap();
    let error = write_finalized_report_bytes_under(root.path(), "events.jsonl", b"{}\n")
        .expect_err("unsupported targets must not fall back to path-based publication");
    assert!(error.to_string().contains("Linux O_TMPFILE support"));
    assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 0);
}

#[test]
fn direct_transport_services_replace_an_aggregate_run_context() {
    // A direct transport receives five narrow capabilities, each satisfiable by
    // worker-local state with no synchronization and no runtime type.
    struct Services {
        clock: Rc<FakeClock>,
        artifacts: FakeArtifacts,
        recorded: RefCell<Vec<(String, f64, String)>>,
    }

    impl ClockService for Services {
        fn clock(&self) -> Rc<dyn Clock> {
            self.clock.clone()
        }
    }

    impl MetricsService for Services {
        fn record_metric(&self, name: &str, value: f64, unit: &str) {
            self.recorded
                .borrow_mut()
                .push((name.to_owned(), value, unit.to_owned()));
        }

        fn increment_counter(&self, _name: &str, _delta: u64) {}
    }

    impl ArtifactService for Services {
        fn artifacts(&self) -> &dyn ArtifactAccess {
            &self.artifacts
        }
    }

    impl CancellationService for Services {
        fn is_cancelled(&self) -> bool {
            false
        }

        fn deadline_ns(&self) -> Option<i64> {
            None
        }
    }

    impl DirectTransportServices for Services {
        fn graph(&self) -> Option<&dyn GraphService> {
            None
        }
    }

    let services = Services {
        clock: Rc::new(FakeClock {
            now_ns: RefCell::new(7),
        }),
        artifacts: FakeArtifacts::default(),
        recorded: RefCell::new(Vec::new()),
    };
    assert_eq!(services.clock().now_ns(), 7);
    services.record_metric("request_latency", 1.5, "ms");
    assert_eq!(services.recorded.borrow().len(), 1);
    assert!(services.artifacts().list().unwrap().is_empty());
    assert!(!services.is_cancelled());
    assert!(services.graph().is_none());
}
