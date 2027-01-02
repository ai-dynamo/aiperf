// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Selected AgentX 1.0 outputs over runtime-owned scratch capabilities.
//!
//! Only fixed-width indexes are sorted. Payloads are serialized once and copied
//! through a fixed buffer; paths, scratch creation, publication and authorization
//! remain with the runtime. Native outputs never enter this owner.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};

use aiperf_core::model::metrics::{MetricsConfig, Phase};
use aiperf_core::model::report::metric_tag::MetricTagId;
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde::ser::{SerializeMap, Serializer};
use uuid::Uuid;

use crate::records::writers::{OutputsWallClock, record_metric_results};
use aiperf_core::model::metrics::captured::CapturedRecord;

/// Maximum index rows retained while forming one sorted run.
pub const SORT_CHUNK_ROWS: usize = 8192;
/// Maximum simultaneous merge cursors, independent of the number of runs.
pub const MERGE_FAN_IN: usize = 32;
/// Payload copy buffer, independent of response size.
pub const COPY_BUFFER_BYTES: usize = 64 * 1024;
const INDEX_BYTES: usize = 116;
const INDEX_BODY_BYTES: usize = 84;
const METRICS: [(&str, MetricTagId); 6] = [
    ("input_sequence_length", MetricTagId::InputSequenceLength),
    ("output_token_count", MetricTagId::OutputTokenCount),
    ("output_sequence_length", MetricTagId::OutputSequenceLength),
    ("request_latency", MetricTagId::RequestLatency),
    ("time_to_first_token", MetricTagId::TimeToFirstToken),
    ("inter_token_latency", MetricTagId::InterTokenLatency),
];

/// Fragment presence at exporter time is not equivalent to a zero row count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FragmentPresence {
    /// No processor/fragment exists, including a coordinator before shard intake.
    Absent,
    /// A processor initialized its fragment, even if no row has arrived yet.
    Present,
}

/// Three fresh, distinct, seekable regular-file capabilities created by runtime.
/// No file name or path crosses into the sorter.
pub struct SelectedOutputsScratch {
    payload: File,
    indices: [File; 2],
}

impl SelectedOutputsScratch {
    /// Accept empty files, retaining their handles rather than reopening names.
    pub fn new(payload: File, index_a: File, index_b: File) -> Result<Self> {
        for file in [&payload, &index_a, &index_b] {
            let metadata = file
                .metadata()
                .context("inspect selected outputs scratch")?;
            ensure!(
                metadata.is_file() && metadata.len() == 0,
                "selected outputs scratch must be an empty regular file"
            );
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let identity = |file: &File| -> Result<(u64, u64)> {
                let metadata = file.metadata()?;
                Ok((metadata.dev(), metadata.ino()))
            };
            let identities = [
                identity(&payload)?,
                identity(&index_a)?,
                identity(&index_b)?,
            ];
            ensure!(
                identities[0] != identities[1]
                    && identities[0] != identities[2]
                    && identities[1] != identities[2],
                "selected outputs scratch capabilities must be distinct"
            );
        }
        #[cfg(windows)]
        {
            use std::ffi::c_void;
            use std::os::windows::io::{AsRawHandle, RawHandle};
            #[repr(C)]
            #[derive(Default, PartialEq)]
            struct FileIdInfo {
                volume_serial_number: u64,
                file_id: [u8; 16],
            }
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn GetFileInformationByHandleEx(
                    file: RawHandle,
                    class: i32,
                    info: *mut c_void,
                    size: u32,
                ) -> i32;
            }
            let identity = |file: &File| -> Result<FileIdInfo> {
                let mut info = FileIdInfo::default();
                // SAFETY: class 18 uses this exact FileIdInfo ABI layout. The
                // retained file and fixed writable buffer remain live for the call.
                let result = unsafe {
                    GetFileInformationByHandleEx(
                        file.as_raw_handle(),
                        18,
                        std::ptr::from_mut(&mut info).cast(),
                        std::mem::size_of::<FileIdInfo>() as u32,
                    )
                };
                ensure!(
                    result != 0,
                    "inspect selected outputs scratch identity: {}",
                    std::io::Error::last_os_error()
                );
                Ok(info)
            };
            let identities = [
                identity(&payload)?,
                identity(&index_a)?,
                identity(&index_b)?,
            ];
            ensure!(
                identities[0] != identities[1]
                    && identities[0] != identities[2]
                    && identities[1] != identities[2],
                "selected outputs scratch capabilities must be distinct"
            );
        }
        #[cfg(any(unix, windows))]
        {
            Ok(Self {
                payload,
                indices: [index_a, index_b],
            })
        }
        #[cfg(not(any(unix, windows)))]
        {
            anyhow::bail!(
                "selected outputs scratch identity verification is unsupported on this platform"
            )
        }
    }
}

/// Sorter-local high-water observations, not a whole-run memory or disk quota.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SelectedOutputsHighWater {
    /// Rows retained in a run-formation chunk.
    pub chunk_rows: usize,
    /// Heads/cursors retained during a merge group.
    pub merge_heads: usize,
    /// Fixed payload-copy workspace used at finalization or shard intake.
    pub copy_buffer_bytes: usize,
    /// Capability-lifecycle bound: three per spool, six at two-owner intake,
    /// then five after dropping the source spare. Not an OS-measured peak;
    /// other worker spools and runtime publication handles are excluded.
    pub scratch_handles: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Key {
    session: u64,
    turn: u32,
    uuid: [u8; 16],
    // Stable arrival order only after the specified UUID tie-break. Python's
    // coordinate sort is stable too, but its fragment-arrival order is unspecified.
    sequence: u64,
}

#[derive(Clone, Copy, Debug)]
struct Entry {
    key: Key,
    offset: u64,
    length: u64,
    digest: [u8; 32],
}

impl Entry {
    fn encode(self) -> [u8; INDEX_BYTES] {
        let mut bytes = [0; INDEX_BYTES];
        bytes[0..8].copy_from_slice(&self.key.session.to_le_bytes());
        bytes[8..12].copy_from_slice(&self.key.turn.to_le_bytes());
        bytes[12..28].copy_from_slice(&self.key.uuid);
        bytes[28..36].copy_from_slice(&self.key.sequence.to_le_bytes());
        bytes[36..44].copy_from_slice(&self.offset.to_le_bytes());
        bytes[44..52].copy_from_slice(&self.length.to_le_bytes());
        bytes[52..84].copy_from_slice(&self.digest);
        let checksum = blake3::hash(&bytes[..INDEX_BODY_BYTES]);
        bytes[INDEX_BODY_BYTES..].copy_from_slice(checksum.as_bytes());
        bytes
    }

    fn decode(bytes: [u8; INDEX_BYTES]) -> Result<Self> {
        ensure!(
            blake3::hash(&bytes[..INDEX_BODY_BYTES]).as_bytes() == &bytes[INDEX_BODY_BYTES..],
            "selected outputs index checksum mismatch"
        );
        let u64_at = |start: usize| {
            let mut value = [0; 8];
            value.copy_from_slice(&bytes[start..start + 8]);
            u64::from_le_bytes(value)
        };
        let mut turn = [0; 4];
        turn.copy_from_slice(&bytes[8..12]);
        let mut uuid = [0; 16];
        uuid.copy_from_slice(&bytes[12..28]);
        let mut digest = [0; 32];
        digest.copy_from_slice(&bytes[52..84]);
        Ok(Self {
            key: Key {
                session: u64_at(0),
                turn: u32::from_le_bytes(turn),
                uuid,
                sequence: u64_at(28),
            },
            offset: u64_at(36),
            length: u64_at(44),
            digest,
        })
    }
}

struct SelectedMetrics([Option<serde_json::Number>; 6]);

impl Serialize for SelectedMetrics {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        for ((name, _), value) in METRICS.iter().zip(&self.0) {
            if let Some(value) = value {
                map.serialize_entry(name, value)?;
            }
        }
        map.end()
    }
}

#[derive(Serialize)]
struct SelectedRow<'a> {
    session_num: u64,
    conversation_id: &'a str,
    turn_index: u32,
    x_request_id: Uuid,
    request_start_ns: i64,
    request_end_ns: i64,
    metrics: SelectedMetrics,
    response_text: Option<&'a str>,
}

fn selected_metrics(captured: &CapturedRecord, config: &MetricsConfig) -> Result<SelectedMetrics> {
    let tokens = captured.ingest.tokens;
    let output_sequence_length = if tokens.output.is_some() || tokens.reasoning.is_some() {
        Some(
            tokens
                .output
                .unwrap_or(0)
                .checked_add(tokens.reasoning.unwrap_or(0))
                .context("selected outputs token count overflow")?,
        )
    } else {
        None
    };
    // Reuse the actual record kernel for eligibility and all timing/display-unit
    // formulas. Only integer serialization reads the exact typed producer facts;
    // no integer is recovered from the floating output/accumulator projection.
    let results = record_metric_results(captured, config);
    Ok(SelectedMetrics(std::array::from_fn(|index| {
        let tag = METRICS[index].1;
        let metric = results.iter().find(|metric| metric.spec.tag == tag)?;
        match tag {
            MetricTagId::InputSequenceLength => tokens.input.map(Into::into),
            MetricTagId::OutputTokenCount => tokens.output.map(Into::into),
            MetricTagId::OutputSequenceLength => output_sequence_length.map(Into::into),
            _ => serde_json::Number::from_f64(metric.value),
        }
    })))
}

struct PayloadWriter<'a> {
    file: &'a mut File,
    length: u64,
    digest: blake3::Hasher,
}

impl Write for PayloadWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let bound = u64::try_from(bytes.len()).map_err(std::io::Error::other)?;
        self.length
            .checked_add(bound)
            .ok_or_else(|| std::io::Error::other("selected outputs payload length overflow"))?;
        let written = self.file.write(bytes)?;
        self.length += u64::try_from(written).map_err(std::io::Error::other)?;
        self.digest.update(&bytes[..written]);
        Ok(written)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.file.flush()
    }
}

struct IndentWriter<'a, W> {
    writer: &'a mut W,
    line_start: bool,
}

impl<W: Write> Write for IndentWriter<'_, W> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        for part in bytes.split_inclusive(|byte| *byte == b'\n') {
            if self.line_start && !part.is_empty() {
                self.writer.write_all(b"    ")?;
            }
            self.writer.write_all(part)?;
            self.line_start = part.last() == Some(&b'\n');
        }
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.writer.flush()
    }
}

/// One selected processor or coordinator's private output spool.
///
/// A failure poisons append/finish: partially serialized payloads never become
/// a successful public document. Only runtime may publish the final stream.
pub struct SelectedOutputsSpool {
    scratch: SelectedOutputsScratch,
    rows: u64,
    payload_bytes: u64,
    fragment: FragmentPresence,
    stopped: bool,
    poisoned: bool,
    high_water: SelectedOutputsHighWater,
}

impl SelectedOutputsSpool {
    /// Construct over runtime-owned scratch. Initialization alone grants no
    /// response-retention, artifact-enablement, upload, or publication authority.
    pub fn new(scratch: SelectedOutputsScratch, fragment: FragmentPresence) -> Self {
        Self {
            scratch,
            rows: 0,
            payload_bytes: 0,
            fragment,
            stopped: false,
            poisoned: false,
            high_water: SelectedOutputsHighWater {
                scratch_handles: 3,
                ..Default::default()
            },
        }
    }

    /// Whether a fragment actually survives at the current exporter boundary.
    pub fn has_fragment(&self) -> bool {
        self.fragment == FragmentPresence::Present
    }

    /// Mirror the pinned processor stop: an empty fragment is removed. Export
    /// before stop may still produce an empty document; no-processor never does.
    pub fn stop_processor(&mut self) -> Result<()> {
        ensure!(
            !self.poisoned,
            "selected outputs processor failed before stop"
        );
        self.stopped = true;
        if self.rows == 0 {
            self.fragment = FragmentPresence::Absent;
        }
        Ok(())
    }

    /// Consume the original authorized flat text at the actual terminal join,
    /// including warmup/filter and error paths. Native text fields stay intact.
    /// Missing UTC authority, virtual time and an out-of-range projection emit
    /// the external zero sentinel without changing the actual native clock state.
    pub fn append_record(
        &mut self,
        captured: &mut CapturedRecord,
        config: &MetricsConfig,
        wall_clock: Option<&OutputsWallClock>,
    ) -> Result<()> {
        let text = captured.output.take_selected_response_text();
        ensure!(
            !self.poisoned && !self.stopped,
            "selected outputs spool is not accepting records"
        );
        if captured.ingest.phase != Phase::Profiling {
            return Ok(());
        }
        self.poisoned = true;
        ensure!(
            text.is_some()
                || (captured.output.response_text.is_none()
                    && captured.output.reasoning_text.is_none()),
            "selected outputs original per-frame text is missing"
        );
        self.validate_append_lengths()?;
        let next_rows = self
            .rows
            .checked_add(1)
            .context("selected outputs row count overflow")?;
        index_offset(next_rows)?;
        self.scratch
            .payload
            .seek(SeekFrom::Start(self.payload_bytes))
            .context("position selected outputs payload")?;
        let row = SelectedRow {
            session_num: captured.ingest.session_num,
            conversation_id: captured.ingest.conversation_id.as_deref().unwrap_or(""),
            turn_index: captured.ingest.turn_index,
            x_request_id: captured.uuid,
            request_start_ns: wall_clock
                .and_then(|clock| clock.project(captured.ingest.start_ns))
                .unwrap_or(0),
            request_end_ns: wall_clock
                .and_then(|clock| {
                    captured
                        .ingest
                        .agentx_metadata_end_ns()
                        .and_then(|end| clock.project(end))
                })
                .unwrap_or(0),
            metrics: selected_metrics(captured, config)?,
            response_text: text.as_deref(),
        };
        let mut payload = PayloadWriter {
            file: &mut self.scratch.payload,
            length: 0,
            digest: blake3::Hasher::new(),
        };
        serde_json::to_writer_pretty(
            &mut IndentWriter {
                writer: &mut payload,
                line_start: true,
            },
            &row,
        )
        .context("serialize selected outputs row")?;
        let length = payload.length;
        let digest = *payload.digest.finalize().as_bytes();
        let next_payload = self
            .payload_bytes
            .checked_add(length)
            .context("selected outputs payload offset overflow")?;
        let entry = Entry {
            key: Key {
                session: captured.ingest.session_num,
                turn: captured.ingest.turn_index,
                uuid: *captured.uuid.as_bytes(),
                sequence: self.rows,
            },
            offset: self.payload_bytes,
            length,
            digest,
        };
        self.scratch.indices[0]
            .seek(SeekFrom::Start(index_offset(self.rows)?))
            .context("position selected outputs index")?;
        self.scratch.indices[0]
            .write_all(&entry.encode())
            .context("write selected outputs index")?;
        self.rows = next_rows;
        self.payload_bytes = next_payload;
        self.fragment = FragmentPresence::Present;
        self.poisoned = false;
        Ok(())
    }

    fn validate_append_lengths(&self) -> Result<()> {
        ensure!(
            self.scratch.payload.metadata()?.len() == self.payload_bytes,
            "selected outputs payload length changed"
        );
        ensure!(
            self.scratch.indices[0].metadata()?.len() == index_offset(self.rows)?,
            "selected outputs index length changed"
        );
        Ok(())
    }

    /// Consume one local shard sequentially over retained handles. No payload
    /// parsing, full-row collection, directory scan, or run-path vector occurs.
    pub fn absorb(&mut self, source: Self) -> Result<()> {
        self.high_water.scratch_handles = self.high_water.scratch_handles.max(6);
        ensure!(
            !self.poisoned && !self.stopped,
            "selected outputs spool cannot absorb source"
        );
        self.poisoned = true;
        ensure!(
            source.stopped,
            "selected outputs shard processor is not stopped"
        );
        ensure!(!source.poisoned, "selected outputs source processor failed");
        source.validate_append_lengths()?;
        self.validate_append_lengths()?;
        let source_rows = source.rows;
        let source_bytes = source.payload_bytes;
        let source_fragment = source.fragment;
        let SelectedOutputsScratch {
            mut payload,
            indices: [mut index, spare],
        } = source.scratch;
        drop(spare);
        self.high_water.copy_buffer_bytes = COPY_BUFFER_BYTES;
        let mut buffer = [0; COPY_BUFFER_BYTES];
        self.scratch
            .payload
            .seek(SeekFrom::Start(self.payload_bytes))?;
        self.scratch.indices[0].seek(SeekFrom::Start(index_offset(self.rows)?))?;
        for row in 0..source_rows {
            let mut entry = read_entry(&mut index, row, source_rows, source_bytes)?;
            copy_row(
                &mut payload,
                entry,
                source_bytes,
                &mut self.scratch.payload,
                &mut buffer,
            )?;
            entry.offset = self.payload_bytes;
            entry.key.sequence = self.rows;
            self.payload_bytes = self
                .payload_bytes
                .checked_add(entry.length)
                .context("selected outputs payload offset overflow")?;
            self.rows = self
                .rows
                .checked_add(1)
                .context("selected outputs row count overflow")?;
            index_offset(self.rows)?;
            self.scratch.indices[0]
                .write_all(&entry.encode())
                .context("append selected outputs shard index")?;
        }
        if source_fragment == FragmentPresence::Present {
            self.fragment = FragmentPresence::Present;
        }
        self.poisoned = false;
        Ok(())
    }

    /// Write one complete selected document into an UNPUBLISHED runtime-owned
    /// destination. Runtime must only link/sync-publish after this returns Ok.
    /// A missing fragment is an explicit skip, not a valid empty document.
    pub fn finish(mut self, writer: &mut dyn Write) -> Result<SelectedOutputsHighWater> {
        ensure!(
            !self.poisoned && self.has_fragment(),
            "selected outputs fragment is absent or failed"
        );
        self.validate_append_lengths()?;
        self.scratch
            .payload
            .flush()
            .context("flush selected outputs payload")?;
        self.scratch.indices[0]
            .flush()
            .context("flush selected outputs index")?;
        let mut chunk = Vec::with_capacity(SORT_CHUNK_ROWS);
        self.scratch.indices[1].set_len(0)?;
        self.scratch.indices[1].seek(SeekFrom::Start(0))?;
        let mut start = 0;
        while start < self.rows {
            chunk.clear();
            let end = start
                .checked_add(SORT_CHUNK_ROWS as u64)
                .context("selected outputs chunk overflow")?
                .min(self.rows);
            for row in start..end {
                chunk.push(read_entry(
                    &mut self.scratch.indices[0],
                    row,
                    self.rows,
                    self.payload_bytes,
                )?);
            }
            self.high_water.chunk_rows = self.high_water.chunk_rows.max(chunk.len());
            chunk.sort_unstable_by_key(|entry| entry.key);
            for entry in &chunk {
                self.scratch.indices[1]
                    .write_all(&entry.encode())
                    .context("write selected outputs sorted run")?;
            }
            start = end;
        }
        drop(chunk);
        let mut input = 1;
        let mut run_length = SORT_CHUNK_ROWS as u64;
        while run_length < self.rows {
            let next_run = run_length
                .checked_mul(MERGE_FAN_IN as u64)
                .context("selected outputs merge length overflow")?;
            let (a, b) = self.scratch.indices.split_at_mut(1);
            let (source, destination) = if input == 0 {
                (&mut a[0], &mut b[0])
            } else {
                (&mut b[0], &mut a[0])
            };
            ensure!(
                source.metadata()?.len() == index_offset(self.rows)?,
                "selected outputs merge index length mismatch"
            );
            destination.set_len(0)?;
            destination.seek(SeekFrom::Start(0))?;
            let mut group = 0;
            while group < self.rows {
                let end = group
                    .checked_add(next_run)
                    .context("selected outputs merge group overflow")?
                    .min(self.rows);
                merge_group(
                    source,
                    destination,
                    group,
                    end,
                    run_length,
                    self.rows,
                    self.payload_bytes,
                    &mut self.high_water,
                )?;
                group = end;
            }
            input = 1 - input;
            run_length = next_run;
        }
        ensure!(
            self.scratch.indices[input].metadata()?.len() == index_offset(self.rows)?,
            "selected outputs final index length mismatch"
        );
        writer
            .write_all(b"{\n  \"schema_version\": \"1.0\",\n  \"data\": [")
            .context("write selected outputs prefix")?;
        self.high_water.copy_buffer_bytes = COPY_BUFFER_BYTES;
        let mut buffer = [0; COPY_BUFFER_BYTES];
        let mut previous = None;
        for row in 0..self.rows {
            let entry = read_entry(
                &mut self.scratch.indices[input],
                row,
                self.rows,
                self.payload_bytes,
            )?;
            ensure!(
                previous.is_none_or(|key| key <= entry.key),
                "selected outputs final index is not sorted"
            );
            previous = Some(entry.key);
            writer.write_all(if row == 0 { b"\n" } else { b",\n" })?;
            copy_row(
                &mut self.scratch.payload,
                entry,
                self.payload_bytes,
                writer,
                &mut buffer,
            )?;
        }
        writer
            .write_all(if self.rows == 0 { b"]\n}" } else { b"\n  ]\n}" })
            .context("write selected outputs suffix")?;
        Ok(self.high_water)
    }
}

fn index_offset(row: u64) -> Result<u64> {
    row.checked_mul(INDEX_BYTES as u64)
        .context("selected outputs index offset overflow")
}

fn read_entry(file: &mut File, row: u64, rows: u64, payload_bytes: u64) -> Result<Entry> {
    ensure!(
        row < rows,
        "selected outputs index row is outside retained count"
    );
    let offset = index_offset(row)?;
    let end = offset
        .checked_add(INDEX_BYTES as u64)
        .context("selected outputs index range overflow")?;
    ensure!(
        end <= file.metadata()?.len(),
        "selected outputs index is truncated"
    );
    file.seek(SeekFrom::Start(offset))
        .context("seek selected outputs index")?;
    let mut bytes = [0; INDEX_BYTES];
    file.read_exact(&mut bytes)
        .context("read selected outputs index")?;
    let entry = Entry::decode(bytes)?;
    ensure!(
        entry.key.sequence < rows,
        "selected outputs sequence is outside retained count"
    );
    ensure!(
        entry.length > 0
            && entry
                .offset
                .checked_add(entry.length)
                .is_some_and(|end| end <= payload_bytes),
        "selected outputs payload range is invalid"
    );
    Ok(entry)
}

struct Cursor {
    next: u64,
    end: u64,
    head: Option<Entry>,
}

#[allow(clippy::too_many_arguments)]
fn merge_group(
    source: &mut File,
    destination: &mut File,
    start: u64,
    end: u64,
    run_length: u64,
    rows: u64,
    payload_bytes: u64,
    high_water: &mut SelectedOutputsHighWater,
) -> Result<()> {
    let mut cursors = Vec::with_capacity(MERGE_FAN_IN);
    let mut position = start;
    while position < end {
        ensure!(
            cursors.len() < MERGE_FAN_IN,
            "selected outputs merge fan-in exceeded"
        );
        let run_end = position
            .checked_add(run_length)
            .context("selected outputs run range overflow")?
            .min(end);
        let head = read_entry(source, position, rows, payload_bytes)?;
        cursors.push(Cursor {
            next: position
                .checked_add(1)
                .context("selected outputs cursor overflow")?,
            end: run_end,
            head: Some(head),
        });
        position = run_end;
    }
    high_water.merge_heads = high_water.merge_heads.max(cursors.len());
    for _ in start..end {
        let index = cursors
            .iter()
            .enumerate()
            .filter_map(|(index, cursor)| cursor.head.map(|entry| (index, entry.key)))
            .min_by_key(|(_, key)| *key)
            .map(|(index, _)| index)
            .context("selected outputs merge exhausted early")?;
        let cursor = &mut cursors[index];
        let entry = cursor
            .head
            .take()
            .context("selected outputs merge head missing")?;
        destination
            .write_all(&entry.encode())
            .context("write selected outputs merge record")?;
        if cursor.next < cursor.end {
            let next = read_entry(source, cursor.next, rows, payload_bytes)?;
            ensure!(
                entry.key <= next.key,
                "selected outputs source run is not sorted"
            );
            cursor.head = Some(next);
            cursor.next = cursor
                .next
                .checked_add(1)
                .context("selected outputs cursor overflow")?;
        }
    }
    ensure!(
        cursors.iter().all(|cursor| cursor.head.is_none()),
        "selected outputs merge has excess records"
    );
    Ok(())
}

fn copy_row(
    source: &mut File,
    entry: Entry,
    retained_bytes: u64,
    destination: &mut dyn Write,
    buffer: &mut [u8; COPY_BUFFER_BYTES],
) -> Result<()> {
    let end = entry
        .offset
        .checked_add(entry.length)
        .context("selected outputs payload range overflow")?;
    ensure!(
        end <= retained_bytes && source.metadata()?.len() == retained_bytes,
        "selected outputs payload is truncated or changed"
    );
    source
        .seek(SeekFrom::Start(entry.offset))
        .context("seek selected outputs payload")?;
    let mut remaining = entry.length;
    let mut digest = blake3::Hasher::new();
    while remaining != 0 {
        let length = usize::try_from(remaining.min(COPY_BUFFER_BYTES as u64))
            .context("selected outputs copy length overflow")?;
        source
            .read_exact(&mut buffer[..length])
            .context("read selected outputs payload")?;
        digest.update(&buffer[..length]);
        destination
            .write_all(&buffer[..length])
            .context("copy selected outputs payload")?;
        remaining = remaining
            .checked_sub(length as u64)
            .context("selected outputs copy range underflow")?;
    }
    ensure!(
        digest.finalize().as_bytes() == &entry.digest,
        "selected outputs payload digest mismatch"
    );
    Ok(())
}

#[cfg(test)]
mod tests;
