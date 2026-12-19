// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Filesystem fixture and host doubles for the local streaming source tests.
//!
//! Roots are created under `TMPDIR` and removed on drop, so fixture I/O never
//! touches the system disk. Publication is always by rename: a partial name is
//! written first and moved into place, which is the only publication shape the
//! `local` source accepts.
//!
//! Loaded by an integration test with
//! `#[path = "../support/streaming_local_fixture.rs"] mod …;`.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::num::NonZeroUsize;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use aiperf_core::clock::SimClock;
use aiperf_workloads::streaming::sources::local::LocalSourceFactory;
use aiperf_workloads::streaming::{
    budget::{BudgetLimits, StreamingResourceBudget},
    identity::{ContentDigest, ImmutableObjectIdentity, LogicalReplayRunId},
    progress::StreamRunIdentity,
    reliability::{
        OrdinaryStreamingIssue, StreamingIssueReportError, StreamingIssueReportStatus,
        StreamingIssueReporter, StreamingIssueReporterEndpoint, StreamingIssueReporterHandle,
        StreamingIssueSummary, StreamingReliabilityError,
    },
    source::{
        AcquiredPartitionAccess, AcquisitionBudget, OpenedStreamingDatasetSource,
        PartitionAccessRequest, SourceEvent, SourcePartition, StreamSourceError,
        StreamingDatasetSourceFactory, StreamingSourcePrepareContext, streaming_stop_channel,
    },
    unit::SourcePosition,
};
use async_trait::async_trait;
use serde_json::value::RawValue;

static ROOT_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Temporary publish-by-rename root removed when the fixture drops.
pub struct LocalFixture {
    root: PathBuf,
    /// Logical run bound into every prepared source and checkpoint barrier.
    pub run: StreamRunIdentity,
    /// Semantic namespace every derived partition identity is bound under.
    pub stream_identity: ContentDigest,
}

impl LocalFixture {
    /// Create an empty root under `TMPDIR` with a process-unique name.
    #[must_use]
    pub fn new(tag: &str) -> Self {
        let ordinal = ROOT_COUNTER.fetch_add(1, Ordering::Relaxed);
        let base = std::env::var_os("TMPDIR").map_or_else(std::env::temp_dir, PathBuf::from);
        let root = base.join(format!(
            "aiperf-streaming-local-{tag}-{}-{ordinal}",
            std::process::id()
        ));
        fs::create_dir_all(&root).expect("fixture root is creatable");
        Self {
            root,
            run: StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0x11; 32])),
            stream_identity: ContentDigest::from_bytes([0x51; 32]),
        }
    }

    /// Borrow the absolute fixture root.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Publish one immutable object by writing a partial name and renaming it.
    pub fn publish(&self, name: &str, bytes: &[u8]) {
        let staged = self.root.join(format!("{name}.part"));
        let mut file = fs::File::create(&staged).expect("staged partition is creatable");
        file.write_all(bytes).expect("staged partition is writable");
        file.sync_all().expect("staged partition is durable");
        drop(file);
        fs::rename(&staged, self.root.join(name)).expect("publication by rename succeeds");
    }

    /// Remove one published name without touching any other member.
    pub fn unlink(&self, name: &str) {
        fs::remove_file(self.root.join(name)).expect("published partition is removable");
    }

    /// Rewrite one published name in place, retaining its inode.
    pub fn rewrite_in_place(&self, name: &str, bytes: &[u8]) {
        let path = self.root.join(name);
        let mut file = fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(&path)
            .expect("published partition is writable in place");
        file.write_all(bytes).expect("in-place rewrite succeeds");
        file.sync_all().expect("in-place rewrite is durable");
    }

    /// Rewrite one published name in place while restoring the discovery
    /// generation: same inode, same size, same timestamps.
    ///
    /// Only the content differs, so a generation proof cannot see the change
    /// and a content-digest proof is the only thing that can.
    pub fn rewrite_in_place_preserving_generation(&self, name: &str, bytes: &[u8]) {
        use std::os::unix::fs::MetadataExt;

        let path = self.root.join(name);
        let observed = fs::metadata(&path).expect("published partition is statable");
        assert_eq!(
            observed.len(),
            bytes.len() as u64,
            "a generation-preserving rewrite keeps the discovered size"
        );
        let mut file = fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(&path)
            .expect("published partition is writable in place");
        file.write_all(bytes).expect("in-place rewrite succeeds");
        file.sync_all().expect("in-place rewrite is durable");
        let times = [
            libc::timespec {
                tv_sec: observed.atime(),
                tv_nsec: observed.atime_nsec(),
            },
            libc::timespec {
                tv_sec: observed.mtime(),
                tv_nsec: observed.mtime_nsec(),
            },
        ];
        // SAFETY: `file` owns a live descriptor and `times` is a two-element
        // array in the order `futimens` expects (access, modification).
        let restored = unsafe { libc::futimens(file.as_raw_fd(), times.as_ptr()) };
        assert_eq!(restored, 0, "restoring the discovery timestamps succeeds");
    }

    /// Create one symlink inside the root that names an existing member.
    pub fn symlink(&self, link: &str, target: &str) {
        std::os::unix::fs::symlink(self.root.join(target), self.root.join(link))
            .expect("fixture symlink is creatable");
    }

    /// Author a finite-mode configuration over this root.
    #[must_use]
    pub fn finite_config(&self) -> Box<RawValue> {
        self.config(serde_json::json!({ "kind": "finite" }))
    }

    /// Author a follow-mode configuration, optionally naming a seal marker.
    #[must_use]
    pub fn follow_config(&self, seal_marker: Option<&str>) -> Box<RawValue> {
        self.config(serde_json::json!({
            "kind": "follow",
            "seal_marker": seal_marker,
            "accepts_close_write": false,
        }))
    }

    /// Author a reference-manifest configuration naming one root-relative index.
    #[must_use]
    pub fn reference_config(&self, manifest: &str) -> Box<RawValue> {
        self.config(serde_json::json!({
            "kind": "reference",
            "manifest": manifest,
            "max_manifest_bytes": 65_536,
        }))
    }

    fn config(&self, mode: serde_json::Value) -> Box<RawValue> {
        raw(serde_json::json!({
            "root": self.root,
            "mode": mode,
            "suffix": ".jsonl",
            "max_partition_bytes": 1_048_576,
            "max_scan_entries": 64,
            "max_chunk_bytes": 4_096,
            "max_open_attempts": 3,
        }))
    }

    /// Prepare and open one `local` source bound to this fixture's identity.
    pub async fn open(
        &self,
        authored: &RawValue,
        issue_reporter: StreamingIssueReporterHandle,
    ) -> OpenedStreamingDatasetSource {
        self.try_open(authored, issue_reporter)
            .await
            .unwrap_or_else(|error| panic!("local source opens: {error}"))
    }

    /// Prepare and open one `local` source, surfacing an open-time refusal.
    pub async fn try_open(
        &self,
        authored: &RawValue,
        issue_reporter: StreamingIssueReporterHandle,
    ) -> Result<OpenedStreamingDatasetSource, StreamSourceError> {
        let factory = LocalSourceFactory;
        let validated = factory.validate(authored)?;
        let context = StreamingSourcePrepareContext {
            run: self.run,
            stream_semantic_digest: self.stream_identity,
            clock: Rc::new(SimClock::new()),
            acquisition_budget: acquisition_budget(),
            issue_reporter,
        };
        let prepared = factory.prepare(validated, &context)?;
        let (_control, stop) = streaming_stop_channel();
        prepared.open(stop).await
    }
}

impl Drop for LocalFixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

/// Wrap one JSON value as strictly authored source configuration.
#[must_use]
pub fn raw(value: serde_json::Value) -> Box<RawValue> {
    RawValue::from_string(value.to_string()).expect("valid raw configuration")
}

/// Resident-memory and local-snapshot budgets installed for acquisition.
#[must_use]
pub fn acquisition_budget() -> AcquisitionBudget {
    AcquisitionBudget::new(
        StreamingResourceBudget::new(BudgetLimits {
            max_items: 32,
            max_bytes: 1 << 20,
        })
        .expect("valid memory limits"),
        StreamingResourceBudget::new(BudgetLimits {
            max_items: 8,
            max_bytes: 1 << 20,
        })
        .expect("valid disk limits"),
    )
}

/// Acquire one announced partition and return its complete immutable bytes.
///
/// Reading through the sequential authority is what proves the announced
/// identity survives an acquisition round trip.
pub async fn read_partition(partition: &SourcePartition) -> Result<Vec<u8>, StreamSourceError> {
    let budget = acquisition_budget();
    let acquired = partition
        .content()
        .acquire(
            PartitionAccessRequest::Sequential { resume_offset: 0 },
            &budget,
        )
        .await?;
    assert_eq!(
        acquired.identity(),
        partition.content().identity(),
        "acquisition preserves the announced immutable generation"
    );
    let AcquiredPartitionAccess::Sequential(mut reader) = acquired.into_access() else {
        panic!("a sequential request returns sequential access");
    };
    let mut bytes = Vec::new();
    let max = NonZeroUsize::new(1024).expect("nonzero chunk bound");
    while let Some(chunk) = reader.next_chunk(max, &budget).await? {
        bytes.extend_from_slice(chunk.as_bytes());
    }
    Ok(bytes)
}

/// Drive one source until it yields a partition, returning its bytes.
///
/// Panics on any frontier-only or sealed outcome, which the callers treat as a
/// contract violation rather than a skippable event.
pub async fn expect_partition(
    source: &mut dyn aiperf_workloads::streaming::source::StreamingDatasetSource,
) -> (SourcePosition, ImmutableObjectIdentity, Vec<u8>) {
    loop {
        match source.next_event().await {
            Ok(SourceEvent::Partition(partition)) => {
                let position = partition.position();
                let identity = *partition.content().identity();
                let bytes = read_partition(&partition)
                    .await
                    .unwrap_or_else(|error| panic!("partition acquires: {error}"));
                return (position, identity, bytes);
            }
            Ok(SourceEvent::Frontier(_)) => {}
            Ok(SourceEvent::Seal(_)) => panic!("expected a partition, observed a seal"),
            Err(error) => panic!("expected a partition: {error}"),
        }
    }
}

// ---------------------------------------------------------------------------
// Host-owned reliability reporter (test-local, ledger-free)
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct CountingState {
    accepted: Cell<u64>,
    is_closed: Cell<bool>,
}

#[derive(Debug)]
struct CountingEndpoint {
    state: Rc<CountingState>,
}

#[async_trait(?Send)]
impl StreamingIssueReporterEndpoint for CountingEndpoint {
    async fn report(
        &self,
        _issue: OrdinaryStreamingIssue,
    ) -> Result<StreamingIssueReportStatus, StreamingIssueReportError> {
        if self.state.is_closed.get() {
            return Err(StreamingIssueReportError::Closed);
        }
        self.state.accepted.set(self.state.accepted.get() + 1);
        Ok(StreamingIssueReportStatus::Accepted)
    }
}

/// Sole owner of the counting endpoint state used by these tests.
pub struct CountingReporter {
    state: Rc<CountingState>,
}

impl CountingReporter {
    /// Construct a reporter bound to one logical run.
    #[must_use]
    pub fn new(_run: StreamRunIdentity) -> Self {
        Self {
            state: Rc::new(CountingState::default()),
        }
    }

    /// Return the number of accepted ordinary issues.
    #[must_use]
    pub fn accepted(&self) -> u64 {
        self.state.accepted.get()
    }
}

impl Drop for CountingReporter {
    fn drop(&mut self) {
        self.state.is_closed.set(true);
    }
}

#[async_trait(?Send)]
impl StreamingIssueReporter for CountingReporter {
    fn handle(&self) -> StreamingIssueReporterHandle {
        StreamingIssueReporterHandle::new(CountingEndpoint {
            state: Rc::clone(&self.state),
        })
    }

    fn summary(&self) -> Result<StreamingIssueSummary, StreamingReliabilityError> {
        Ok(StreamingIssueSummary {
            total: self.state.accepted.get(),
            by_scope: BTreeMap::new(),
            by_class: BTreeMap::new(),
            by_disposition: BTreeMap::new(),
            is_admission_fenced: false,
        })
    }
}
