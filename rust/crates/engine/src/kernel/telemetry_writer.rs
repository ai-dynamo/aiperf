// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Collection-time JSONL artifact writer on an unbounded lane.

use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Mutex};

#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;

use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use aiperf_core::clock::Clock;

pub trait SyncData {
    fn sync_data(&self) -> io::Result<()>;
}

impl SyncData for File {
    fn sync_data(&self) -> io::Result<()> {
        File::sync_data(self)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FlushPolicy {
    pub max_rows: usize,
    pub max_interval_ns: i64,
}

impl FlushPolicy {
    pub fn for_collection_interval(collection_interval_ns: i64) -> Self {
        Self {
            max_rows: 256,
            max_interval_ns: collection_interval_ns.max(1),
        }
    }

    pub fn normalized(self) -> Self {
        Self {
            max_rows: self.max_rows.max(1),
            max_interval_ns: self.max_interval_ns.max(1),
        }
    }
}

/// Producer-offered stream totals and the first terminal writer failure.
/// Counts cover complete rows offered to the writer, not proof of persistence or
/// controller receipt.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct JsonlStreamReceipt {
    /// Complete rows offered to the writer.
    pub row_count: u64,
    /// JSONL bytes, including newlines, offered to the writer.
    pub byte_length: u64,
    /// First open, write, flush, channel, or task failure; `Some` is degraded.
    pub failure: Option<String>,
}

#[derive(Debug, Default)]
struct JsonlStreamStatusInner {
    row_count: u64,
    byte_length: u64,
    failure: Option<String>,
}

/// Shared producer/terminal status for one telemetry stream.
#[derive(Debug, Clone, Default)]
pub struct JsonlStreamStatus {
    inner: Arc<Mutex<JsonlStreamStatusInner>>,
}

impl JsonlStreamStatus {
    /// Snapshot offered totals and the first terminal writer failure.
    pub fn receipt(&self) -> JsonlStreamReceipt {
        let inner = self.inner.lock().unwrap_or_else(|error| error.into_inner());
        JsonlStreamReceipt {
            row_count: inner.row_count,
            byte_length: inner.byte_length,
            failure: inner.failure.clone(),
        }
    }

    fn offered(&self, rows: &[Vec<u8>]) {
        let mut inner = self.inner.lock().unwrap_or_else(|error| error.into_inner());
        for row in rows {
            inner.row_count = inner.row_count.saturating_add(1);
            inner.byte_length = inner.byte_length.saturating_add(row.len() as u64 + 1);
        }
    }

    fn fail(&self, detail: String) {
        let mut inner = self.inner.lock().unwrap_or_else(|error| error.into_inner());
        if inner.failure.is_none() {
            inner.failure = Some(detail);
        }
    }
}

#[derive(Clone)]
pub struct JsonlSender {
    pub sender: mpsc::UnboundedSender<Vec<Vec<u8>>>,
    status: JsonlStreamStatus,
}

impl JsonlSender {
    pub async fn send_rows(&self, rows: Vec<Vec<u8>>) {
        if rows.is_empty() {
            return;
        }
        self.status.offered(&rows);
        if self.sender.send(rows).is_err() {
            self.status
                .fail("telemetry JSONL stream closed before accepting a batch".to_owned());
        }
    }
}

pub struct JsonlStream {
    pub sender: Option<JsonlSender>,
    pub task: Option<JoinHandle<()>>,
    status: JsonlStreamStatus,
}

impl JsonlStream {
    pub fn spawn(path: PathBuf, clock: Rc<dyn Clock>, policy: FlushPolicy) -> Self {
        let (sender, receiver) = mpsc::unbounded_channel();
        let status = JsonlStreamStatus::default();
        let writer = match open_truncated_writer(&path) {
            Ok(writer) => Some(writer),
            Err(error) => {
                status.fail(format!("open telemetry JSONL {}: {error}", path.display()));
                tracing::error!(
                    path = %path.display(),
                    error = %error,
                    "telemetry JSONL artifact unavailable; collection continues"
                );
                None
            }
        };
        let task = tokio::task::spawn_local(run_writer(
            path,
            clock,
            policy.normalized(),
            receiver,
            status.clone(),
            writer,
        ));
        Self {
            sender: Some(JsonlSender {
                sender,
                status: status.clone(),
            }),
            task: Some(task),
            status,
        }
    }

    #[expect(
        clippy::expect_used,
        reason = "invariant: callers request a sender only before finalization takes it"
    )]
    pub fn sender(&self) -> JsonlSender {
        self.sender
            .as_ref()
            .expect("JSONL stream sender requested after finalization")
            .clone()
    }

    /// Shared status handle for observing offered totals and writer failure.
    pub fn status(&self) -> JsonlStreamStatus {
        self.status.clone()
    }

    #[cfg(test)]
    pub fn is_finished(&self) -> bool {
        self.task.as_ref().is_none_or(JoinHandle::is_finished)
    }

    pub async fn finish(&mut self) {
        self.sender.take();
        if let Some(task) = self.task.take()
            && let Err(error) = task.await
        {
            self.status
                .fail(format!("telemetry JSONL writer task failed: {error}"));
            tracing::warn!(error = %error, "telemetry JSONL writer task failed");
        }
    }
}

pub async fn run_writer(
    path: PathBuf,
    clock: Rc<dyn Clock>,
    policy: FlushPolicy,
    mut receiver: mpsc::UnboundedReceiver<Vec<Vec<u8>>>,
    status: JsonlStreamStatus,
    mut writer: Option<BufWriter<std::fs::File>>,
) {
    let mut pending_rows = 0usize;
    let mut next_flush_ns = 0i64;

    loop {
        if writer.is_none() {
            while receiver.recv().await.is_some() {}
            return;
        }
        if pending_rows == 0 {
            let Some(batch) = receiver.recv().await else {
                flush_or_disable(&path, &mut writer, &status);
                return;
            };
            write_batch(&path, &mut writer, &batch, &status);
            pending_rows = batch.len();
            if pending_rows >= policy.max_rows {
                flush_or_disable(&path, &mut writer, &status);
                pending_rows = 0;
            } else {
                next_flush_ns = clock.now_ns().saturating_add(policy.max_interval_ns);
            }
            continue;
        }

        let wait_ns = next_flush_ns.saturating_sub(clock.now_ns()).max(0);
        let sleep = clock.clone().sleep(wait_ns);
        tokio::pin!(sleep);
        tokio::select! {
            biased;
            () = &mut sleep => {
                flush_or_disable(&path, &mut writer, &status);
                pending_rows = 0;
            }
            batch = receiver.recv() => {
                let Some(batch) = batch else {
                    flush_or_disable(&path, &mut writer, &status);
                    return;
                };
                write_batch(&path, &mut writer, &batch, &status);
                pending_rows = pending_rows.saturating_add(batch.len());
                if pending_rows >= policy.max_rows {
                    flush_or_disable(&path, &mut writer, &status);
                    pending_rows = 0;
                }
            }
        }
    }
}

pub fn write_batch(
    path: &Path,
    writer: &mut Option<BufWriter<File>>,
    batch: &[Vec<u8>],
    status: &JsonlStreamStatus,
) {
    let Some(active) = writer.as_mut() else {
        return;
    };
    for row in batch {
        if let Err(error) = active.write_all(row).and_then(|()| active.write_all(b"\n")) {
            status.fail(format!("write telemetry JSONL {}: {error}", path.display()));
            tracing::error!(
                path = %path.display(),
                error = %error,
                "telemetry JSONL write failed; disabling this artifact"
            );
            *writer = None;
            return;
        }
    }
}

fn flush_and_sync<W: Write + SyncData>(writer: &mut BufWriter<W>) -> io::Result<()> {
    writer.flush()?;
    writer.get_ref().sync_data()
}

pub fn flush_and_sync_data(writer: &mut BufWriter<File>) -> io::Result<()> {
    flush_and_sync(writer)
}

pub fn flush_or_disable<W: Write + SyncData>(
    path: &Path,
    writer: &mut Option<BufWriter<W>>,
    status: &JsonlStreamStatus,
) {
    let Some(active) = writer.as_mut() else {
        return;
    };
    if let Err(error) = flush_and_sync(active) {
        status.fail(format!("flush telemetry JSONL {}: {error}", path.display()));
        tracing::error!(
            path = %path.display(),
            error = %error,
            "telemetry JSONL durability barrier failed; disabling this artifact"
        );
        *writer = None;
    }
}

pub fn open_truncated_writer(path: &Path) -> io::Result<BufWriter<File>> {
    let parent = path
        .parent()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "JSONL path has no parent"))?;
    create_directories_without_symlinks(parent)?;
    let mut options = OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    options.custom_flags(libc::O_CLOEXEC | libc::O_NOFOLLOW);
    options.open(path).map(BufWriter::new)
}

fn create_directories_without_symlinks(path: &Path) -> io::Result<()> {
    let mut current = PathBuf::new();
    for component in path.components() {
        current.push(component.as_os_str());
        match std::fs::symlink_metadata(&current) {
            Ok(metadata) if metadata.file_type().is_symlink() => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("refusing symlinked telemetry path {}", current.display()),
                ));
            }
            Ok(metadata) if metadata.is_dir() => {}
            Ok(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::NotADirectory,
                    format!(
                        "telemetry path component is not a directory: {}",
                        current.display()
                    ),
                ));
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                std::fs::create_dir(&current)?;
            }
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::rc::Rc;

    use super::*;
    use aiperf_core::clock::SimClock;

    struct SyncFailureWriter {
        bytes_written: Rc<Cell<usize>>,
        sync_calls: Rc<Cell<usize>>,
    }

    impl Write for SyncFailureWriter {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            self.bytes_written
                .set(self.bytes_written.get().saturating_add(buffer.len()));
            Ok(buffer.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl SyncData for SyncFailureWriter {
        fn sync_data(&self) -> io::Result<()> {
            self.sync_calls.set(self.sync_calls.get() + 1);
            Err(io::Error::other("injected sync failure"))
        }
    }

    #[test]
    fn sync_failure_disables_incremental_artifact_after_flushing_bytes() {
        let bytes_written = Rc::new(Cell::new(0));
        let sync_calls = Rc::new(Cell::new(0));
        let mut writer = Some(BufWriter::new(SyncFailureWriter {
            bytes_written: bytes_written.clone(),
            sync_calls: sync_calls.clone(),
        }));
        writer.as_mut().unwrap().write_all(b"row\n").unwrap();

        flush_or_disable(
            Path::new("test.jsonl"),
            &mut writer,
            &JsonlStreamStatus::default(),
        );

        assert_eq!(bytes_written.get(), 4, "buffered bytes flush first");
        assert_eq!(sync_calls.get(), 1, "durability barrier trials sync_data");
        assert!(writer.is_none(), "sync failure disables the artifact");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn live_jsonl_survives_before_finalization() {
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let temporary = tempfile::tempdir().unwrap();
                let path = temporary.path().join("live.jsonl");
                let clock = Rc::new(SimClock::new());
                let mut stream = JsonlStream::spawn(
                    path.clone(),
                    clock.clone(),
                    FlushPolicy {
                        max_rows: 32,
                        max_interval_ns: 10,
                    },
                );

                stream
                    .sender()
                    .send_rows(vec![br#"{"timestamp_ns":1}"#.to_vec()])
                    .await;
                tokio::task::yield_now().await;
                clock.advance_to(10);
                tokio::task::yield_now().await;

                assert_eq!(
                    std::fs::read_to_string(&path).unwrap(),
                    "{\"timestamp_ns\":1}\n"
                );
                assert!(
                    !stream.is_finished(),
                    "writer remains live until finalization"
                );
                stream.finish().await;
            })
            .await;
    }
}
