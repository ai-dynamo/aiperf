// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Socket-free product fixture for native streaming shadow replay.
//!
//! Owns the child `aiperf` process, the scratch source/checkpoint tree, and
//! bounded artifact readback for one row.
//!
//! Three rules this module exists to enforce:
//!
//! - **No implicit binary search.** [`product_binary`] reads Cargo's exact
//!   `CARGO_BIN_EXE_aiperf` path, so a row can never silently measure a stale
//!   `target/` artifact.
//! - **No sleep for correctness.** Every wait is a bounded poll over a durable
//!   predicate — the checkpoint manifest's committed epoch — whose deadline is
//!   a *failure* bound only. A slow machine is slow, never wrong.
//! - **No leaked child.** [`SupervisedChild`] delivers SIGINT, escalates to
//!   SIGKILL after a grace window, and joins in `Drop`, so a panicking row
//!   still reaps its process.
//!
//! The committed fixtures under `fixtures/dry_run/streaming/` are rendered with an
//! explicit three-token set — `$ARTIFACT_DIR`, `$SOURCE_ROOT`, and
//! `$CHECKPOINT_ROOT`. `common::run_config` substitutes only `$ARTIFACT_DIR`;
//! widening that shared contract would change the meaning of every other
//! suite's inline YAML, so this module renders its own.

#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use aiperf_test_support::supervised_child;
use supervised_child::{SupervisedChild, SupervisedChildOutcome};

use crate::common::artifact_json;

/// Longest a non-restarting invocation may run before the row fails.
const RUN_DEADLINE: Duration = Duration::from_secs(120);

/// Interval between durable-predicate reads inside a bounded poll.
///
/// This is a poll cadence, not a correctness delay: the loop re-reads a durable
/// file whose appearance *is* the event being waited on.
const POLL_INTERVAL: Duration = Duration::from_millis(10);

/// Path to this package's `aiperf` binary under test.
///
/// Deliberately identical in contract to `common::binary`: Cargo supplies the
/// exact product binary for this integration-test target. Searching `target/`
/// could report passes for code that was never compiled.
pub fn product_binary() -> &'static str {
    crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf"))
}

/// Directory holding the committed Config-v2 streaming fixtures.
pub fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/dry_run/streaming")
}

/// One socket-free streaming product scenario and its private scratch tree.
///
/// The scratch directory owns the source root, the checkpoint root, and the
/// artifact root, so rows never share filesystem state. Successful rows remove
/// the tree; a panicking row retains it for diagnosis and prints its path.
pub struct StreamingProductFixture {
    scratch: tempfile::TempDir,
    fixture: &'static str,
    source_root: PathBuf,
    checkpoint_root: PathBuf,
    artifact_root: PathBuf,
}

impl Drop for StreamingProductFixture {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.scratch.disable_cleanup(true);
            eprintln!(
                "Retained streaming fixture {} after panic: {}",
                self.fixture,
                self.scratch.path().display()
            );
        }
    }
}

impl StreamingProductFixture {
    /// Local follow source whose sessions span a partition boundary and whose
    /// session program is the incremental graph program, under a periodic
    /// `local` checkpoint backend.
    pub fn local_follow_cross_chunk_graph() -> Self {
        let fixture = Self::new("local_follow_cross_chunk_graph.yaml");
        fixture.write_partition("000-a.parquet", &PARTITION_A);
        fixture
    }

    /// Local finite source replayed by the `conversation` session program with
    /// no checkpoint backend.
    pub fn local_finite_conversation() -> Self {
        let fixture = Self::new("local_finite_conversation.yaml");
        fixture.write_partition("000-a.parquet", &PARTITION_A);
        fixture.write_partition("001-b.parquet", &PARTITION_B);
        fixture
    }

    /// Local finite source replayed by the `streaming_trie` session program with
    /// `streaming_dynamo_trace` format and no checkpoint backend.
    pub fn local_finite_trie() -> Self {
        let fixture = Self::new("local_finite_trie.yaml");
        fixture.write_partition("000-trie.jsonl", &TRIE_PARTITION);
        fixture
    }

    /// Same source shape as [`Self::local_finite_trie`], bounded by phase
    /// `duration` instead of `requests`. Its partition replays the records
    /// four seconds apart (the shared trie partition's two) so the duration
    /// bound's admission slack survives loaded CI machines.
    pub fn local_finite_trie_duration() -> Self {
        let fixture = Self::new("local_finite_trie_duration.yaml");
        fixture.write_partition("000-trie.jsonl", &TRIE_DURATION_PARTITION);
        fixture
    }

    /// Every streaming component identifier absent from the compiled inventory.
    pub fn unregistered_components() -> Self {
        Self::new("unregistered_components.yaml")
    }

    fn new(fixture: &'static str) -> Self {
        let scratch = tempfile::tempdir().expect("create streaming scratch directory");
        let source_root = scratch.path().join("source");
        let checkpoint_root = scratch.path().join("checkpoint");
        let artifact_root = scratch.path().join("artifacts");
        for directory in [&source_root, &checkpoint_root, &artifact_root] {
            std::fs::create_dir_all(directory).expect("create streaming scratch subdirectory");
        }
        Self {
            scratch,
            fixture,
            source_root,
            checkpoint_root,
            artifact_root,
        }
    }

    /// The acquired source root for this row.
    pub fn source_root(&self) -> &Path {
        &self.source_root
    }

    /// The durable checkpoint root for this row.
    pub fn checkpoint_root(&self) -> &Path {
        &self.checkpoint_root
    }

    /// The artifact root for this row.
    pub fn artifact_root(&self) -> &Path {
        &self.artifact_root
    }

    /// Publish one partition into the source root by atomic rename.
    ///
    /// Rename, not create-then-write: the local follow source accepts
    /// publish-by-rename only, so a partially written file must never be
    /// visible under its final name.
    pub fn write_partition(&self, name: &str, bytes: &[u8]) {
        let staging = self.scratch.path().join(format!(".staging-{name}"));
        std::fs::write(&staging, bytes).expect("stage source partition");
        std::fs::rename(&staging, self.source_root.join(name)).expect("publish source partition");
    }

    /// Render the committed fixture into this row's scratch tree.
    ///
    /// The token set is exactly `$ARTIFACT_DIR`, `$SOURCE_ROOT`, and
    /// `$CHECKPOINT_ROOT`; an unsubstituted token is a fixture defect and
    /// panics rather than reaching the product as a literal path.
    pub fn render_config(&self) -> PathBuf {
        let source = fixture_root().join(self.fixture);
        let yaml = std::fs::read_to_string(&source)
            .unwrap_or_else(|e| panic!("read fixture {}: {e}", source.display()));
        let rendered = yaml
            .replace("$ARTIFACT_DIR", &self.artifact_root.display().to_string())
            .replace("$SOURCE_ROOT", &self.source_root.display().to_string())
            .replace(
                "$CHECKPOINT_ROOT",
                &self.checkpoint_root.display().to_string(),
            );
        assert!(
            !rendered.contains('$'),
            "fixture {} has an unsubstituted token",
            self.fixture
        );
        let path = self.scratch.path().join("benchmark.yaml");
        std::fs::write(&path, rendered).expect("write rendered streaming config");
        path
    }

    /// Run `aiperf config validate` over the rendered fixture.
    ///
    /// Validation is socket-free and dataset-free by construction, so this row
    /// proves the static registry stage without any execution effect.
    pub fn validate(&self) -> ProductRun {
        let config = self.render_config();
        self.invoke(&[
            "config".to_owned(),
            "validate".to_owned(),
            config.display().to_string(),
        ])
    }

    /// Run `aiperf profile --config <rendered>` to completion.
    pub fn profile(&self) -> ProductRun {
        let config = self.render_config();
        self.invoke(&[
            "profile".to_owned(),
            "--config".to_owned(),
            config.display().to_string(),
        ])
    }

    fn invoke(&self, args: &[String]) -> ProductRun {
        let mut child = SupervisedChild::spawn(product_binary(), args);
        let started = Instant::now();
        loop {
            match child.child.try_wait().expect("poll aiperf child") {
                Some(_) => break,
                None if started.elapsed() > RUN_DEADLINE => {
                    return self.finish(child.terminate(Duration::from_secs(10)));
                }
                None => std::thread::sleep(POLL_INTERVAL),
            }
        }
        self.finish(child.join())
    }

    /// Fold a completed child's outcome into this row's artifact root.
    fn finish(&self, outcome: SupervisedChildOutcome) -> ProductRun {
        ProductRun {
            exit_code: outcome.exit_code,
            stdout: outcome.stdout,
            stderr: outcome.stderr,
            artifacts: self.artifact_root.clone(),
        }
    }
}

/// One completed child invocation and its bounded artifact readback.
pub struct ProductRun {
    /// Process exit code, or `-1` when terminated by signal.
    pub exit_code: i32,
    /// Complete child stdout.
    pub stdout: String,
    /// Complete child stderr.
    pub stderr: String,
    /// Artifact root this invocation was pointed at.
    pub artifacts: PathBuf,
}

impl ProductRun {
    /// Whether the child exited successfully.
    pub fn success(&self) -> bool {
        self.exit_code == 0
    }

    /// Both child streams, for diagnostics and leak scanning.
    pub fn combined_output(&self) -> String {
        format!("{}\n{}", self.stdout, self.stderr)
    }

    /// Assert the run refused and its refusal names every expected fragment.
    pub fn assert_refused_naming(&self, fragments: &[&str]) {
        assert!(
            !self.success(),
            "expected a refusal, but the run exited 0:\n{}",
            self.combined_output()
        );
        let output = self.combined_output();
        for fragment in fragments {
            assert!(
                output.contains(fragment),
                "refusal must name {fragment:?}:\n{output}"
            );
        }
    }

    /// Every regular file under the artifact root, sorted by relative path.
    pub fn artifact_files(&self) -> Vec<PathBuf> {
        let mut found = Vec::new();
        collect_files(&self.artifacts, &self.artifacts, &mut found);
        found.sort();
        found
    }

    /// Assert no raw source byte and no authored secret reached any artifact.
    ///
    /// Source bytes are the product's private input: normalized request bodies
    /// may appear in raw records, but the acquired partition's own bytes must
    /// never be emitted, and neither must a credential the fixture authored.
    pub fn assert_no_raw_or_secret_leak(&self, needles: &[&str]) {
        let mut haystack = self.combined_output();
        for file in self.artifact_files() {
            let path = self.artifacts.join(&file);
            if let Ok(bytes) = std::fs::read(&path) {
                haystack.push('\n');
                haystack.push_str(&String::from_utf8_lossy(&bytes));
            }
        }
        for needle in needles {
            assert!(
                !haystack.contains(needle),
                "raw source bytes or an authored secret ({needle:?}) reached an artifact or the \
                 child's output"
            );
        }
    }

    /// Load `name` from this row's artifact root as JSON. Panics naming the
    /// path if it is missing or not valid JSON.
    pub fn json(&self, name: &str) -> serde_json::Value {
        artifact_json::read_json_required(&self.artifacts.join(name))
    }

    /// Load `name` from this row's artifact root as a JSON stream. Panics
    /// naming the path if it is missing or not a valid JSON stream.
    fn jsonl(&self, name: &str) -> Vec<serde_json::Value> {
        artifact_json::read_jsonl_required(&self.artifacts.join(name))
    }
}

fn collect_files(root: &Path, directory: &Path, found: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_files(root, &path, found);
        } else if let Ok(relative) = path.strip_prefix(root) {
            found.push(relative.to_path_buf());
        }
    }
}

/// Two committed source partitions whose sessions span the boundary.
///
/// These are valid Parquet files from the fixture directory that the baseten_trace
/// decoder can parse. The test proves they are consumed without leaking raw bytes.
fn load_partition(name: &str) -> Vec<u8> {
    let fixture_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/dry_run/streaming");
    std::fs::read(fixture_dir.join(name)).expect("read test partition")
}

lazy_static::lazy_static! {
    static ref PARTITION_A: Vec<u8> = load_partition("000-a.parquet");
    static ref PARTITION_B: Vec<u8> = load_partition("001-b.parquet");
    static ref TRIE_PARTITION: Vec<u8> = load_partition("000-trie.jsonl");
    static ref TRIE_DURATION_PARTITION: Vec<u8> = load_partition("000-trie-duration.jsonl");
}

/// Byte sequences that must never appear in any artifact or child stream.
pub const LEAK_NEEDLES: &[&str] = &["SOURCESECRET"];
