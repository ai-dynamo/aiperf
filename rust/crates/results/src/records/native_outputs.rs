// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded sorting and atomic publication for native `outputs.json` documents.
//!
//! Serialized rows live in private payload and index spools beside the destination.
//! Only fixed-width index records enter sorted chunks and merge cursors, so sorting
//! memory is independent of the number and size of response payloads. The completed
//! document is written beside its destination and atomically persisted only after
//! every row has been copied and verified.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use aiperf_core::model::metrics::Phase;
use anyhow::{Context, Result, ensure};
use serde::de::{DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde_json::Value;

use crate::records::writers::{OUTPUTS_PREFIX, OUTPUTS_SCHEMA_VERSION};

/// Maximum fixed-width index entries retained while forming one sorted run.
pub(crate) const SORT_CHUNK_ROWS: usize = 20_000;
/// Maximum simultaneous merge cursors, independent of the number of runs.
pub(crate) const MERGE_FAN_IN: usize = 32;
/// Payload copy buffer, independent of response size.
pub(crate) const COPY_BUFFER_BYTES: usize = 64 * 1024;
const INDEX_BYTES: usize = 105;
const INDEX_BODY_BYTES: usize = 73;

/// Fields every schema-`1.1` `outputs.json` row carries.
///
/// A merged document is re-stamped as a single [`OUTPUTS_SCHEMA_VERSION`]
/// document, so a row that reaches it without one of these fields would
/// silently acquire a shape the schema claims it has. These are exactly the
/// nine fields the Python oracle's `OutputsJsonExporter` emits for every entry
/// (`outputs_json_exporter.py` `_entry` projection), so a legitimate
/// Python-produced `1.1` document merges unchanged. The native additions — the
/// run-origin-relative `request_{start,end}_monotonic_ns` pair,
/// `reasoning_text`, and `output_token_ids` — are outside that shared contract
/// and are optional here for the same reason the schema does not require them:
/// requiring them would refuse the oracle's own documents. Native producers do
/// emit the monotonic pair (see [`OUTPUTS_SCHEMA_VERSION`]'s documentation),
/// but the merger must accept the shared contract, not the native superset.
const MANDATORY_ROW_KEYS: &[&str] = &[
    "session_num",
    "conversation_id",
    "turn_index",
    "x_request_id",
    "benchmark_phase",
    "request_start_ns",
    "request_end_ns",
    "metrics",
    "response_text",
];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct NativeOutputsHighWater {
    /// Index entries retained in a run-formation chunk.
    pub(crate) chunk_rows: usize,
    /// Index heads retained during a merge group.
    pub(crate) merge_heads: usize,
    /// Fixed payload-copy workspace used at finalization.
    pub(crate) copy_buffer_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Key {
    phase: u8,
    session: u64,
    turn: u64,
    ordinal: u64,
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
        bytes[0] = self.key.phase;
        bytes[1..9].copy_from_slice(&self.key.session.to_le_bytes());
        bytes[9..17].copy_from_slice(&self.key.turn.to_le_bytes());
        bytes[17..25].copy_from_slice(&self.key.ordinal.to_le_bytes());
        bytes[25..33].copy_from_slice(&self.offset.to_le_bytes());
        bytes[33..41].copy_from_slice(&self.length.to_le_bytes());
        bytes[41..73].copy_from_slice(&self.digest);
        let checksum = blake3::hash(&bytes[..INDEX_BODY_BYTES]);
        bytes[INDEX_BODY_BYTES..].copy_from_slice(checksum.as_bytes());
        bytes
    }

    fn decode(bytes: [u8; INDEX_BYTES]) -> Result<Self> {
        ensure!(
            blake3::hash(&bytes[..INDEX_BODY_BYTES]).as_bytes() == &bytes[INDEX_BODY_BYTES..],
            "native outputs index checksum mismatch"
        );
        let u64_at = |start: usize| {
            let mut value = [0; 8];
            value.copy_from_slice(&bytes[start..start + 8]);
            u64::from_le_bytes(value)
        };
        let mut digest = [0; 32];
        digest.copy_from_slice(&bytes[41..73]);
        ensure!(bytes[0] <= 1, "native outputs index phase is invalid");
        Ok(Self {
            key: Key {
                phase: bytes[0],
                session: u64_at(1),
                turn: u64_at(9),
                ordinal: u64_at(17),
            },
            offset: u64_at(25),
            length: u64_at(33),
            digest,
        })
    }
}

/// One native output producer's private row payload and index spool.
///
/// A failed append poisons the spool. Dropping it before [`Self::finish`] has no
/// publication effect, which is the cancellation boundary for synchronous lanes.
pub(crate) struct NativeOutputsSpool {
    payload: File,
    indices: [File; 2],
    rows: u64,
    payload_bytes: u64,
    poisoned: bool,
    high_water: NativeOutputsHighWater,
}

fn destination_parent(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

impl NativeOutputsSpool {
    pub(crate) fn new(path: &Path) -> Result<Self> {
        let parent = destination_parent(path);
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating outputs export directory {}", parent.display()))?;
        Ok(Self {
            payload: tempfile::tempfile_in(parent)
                .context("create native outputs payload spool")?,
            indices: [
                tempfile::tempfile_in(parent).context("create native outputs index spool")?,
                tempfile::tempfile_in(parent).context("create native outputs merge spool")?,
            ],
            rows: 0,
            payload_bytes: 0,
            poisoned: false,
            high_water: NativeOutputsHighWater::default(),
        })
    }

    /// Append one already-indented row in producer arrival order.
    pub(crate) fn append(
        &mut self,
        phase: Phase,
        session: u64,
        turn: u64,
        entry: &str,
    ) -> Result<()> {
        ensure!(!self.poisoned, "native outputs spool is poisoned");
        self.poisoned = true;
        let result = (|| {
            ensure!(!entry.is_empty(), "native outputs row is empty");
            self.validate_append_lengths()?;
            let next_rows = self
                .rows
                .checked_add(1)
                .context("native outputs row count overflow")?;
            index_offset(next_rows)?;
            let bytes = entry.as_bytes();
            let length = u64::try_from(bytes.len()).context("native outputs row is too large")?;
            let next_payload = self
                .payload_bytes
                .checked_add(length)
                .context("native outputs payload offset overflow")?;
            self.payload
                .seek(SeekFrom::Start(self.payload_bytes))
                .context("position native outputs payload")?;
            #[cfg(test)]
            if FAIL_APPEND_WRITE.with(std::cell::Cell::get) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WriteZero,
                    "injected spool ENOSPC",
                ))
                .context("write native outputs payload");
            }
            self.payload
                .write_all(bytes)
                .context("write native outputs payload")?;
            let entry = Entry {
                key: Key {
                    phase: u8::from(phase == Phase::Warmup),
                    session,
                    turn,
                    ordinal: self.rows,
                },
                offset: self.payload_bytes,
                length,
                digest: *blake3::hash(bytes).as_bytes(),
            };
            self.indices[0]
                .seek(SeekFrom::Start(index_offset(self.rows)?))
                .context("position native outputs index")?;
            self.indices[0]
                .write_all(&entry.encode())
                .context("write native outputs index")?;
            self.rows = next_rows;
            self.payload_bytes = next_payload;
            Ok(())
        })();
        if result.is_ok() {
            self.poisoned = false;
        }
        result
    }

    /// Serialize and append one row read from a shard document.
    ///
    /// `shard` and `row_index` name the source in every rejection so a damaged
    /// shard is attributable without unwinding the caller's context chain.
    fn append_value(
        &mut self,
        phase: Phase,
        row: &Value,
        shard: &Path,
        row_index: u64,
    ) -> Result<()> {
        let object = row.as_object().ok_or_else(|| {
            anyhow::anyhow!(
                "shard outputs row {row_index} in {} is not a JSON object",
                shard.display()
            )
        })?;
        for key in MANDATORY_ROW_KEYS {
            ensure!(
                object.contains_key(*key),
                "shard outputs row {row_index} in {} is missing its required {key} field",
                shard.display()
            );
        }
        // Match the oracle's tolerant value projection: a present key whose
        // value is not a u64 sorts as zero. Native producers always emit u64/u32.
        let session = row["session_num"].as_u64().unwrap_or(0);
        let turn = row["turn_index"].as_u64().unwrap_or(0);
        let pretty = serde_json::to_vec_pretty(row).context("serialize shard outputs row")?;
        let mut indented = Vec::with_capacity(pretty.len() + 4);
        indented.extend_from_slice(b"    ");
        for byte in pretty {
            indented.push(byte);
            if byte == b'\n' {
                indented.extend_from_slice(b"    ");
            }
        }
        let entry = String::from_utf8(indented).context("shard outputs row is not UTF-8")?;
        self.append(phase, session, turn, &entry)
    }

    fn validate_append_lengths(&self) -> Result<()> {
        ensure!(
            self.payload.metadata()?.len() == self.payload_bytes,
            "native outputs payload length changed"
        );
        ensure!(
            self.indices[0].metadata()?.len() == index_offset(self.rows)?,
            "native outputs index length changed"
        );
        Ok(())
    }

    /// Sort the index and stream the complete native document into `writer`.
    fn write_document(mut self, writer: &mut dyn Write) -> Result<NativeOutputsHighWater> {
        ensure!(!self.poisoned, "native outputs spool is poisoned");
        self.validate_append_lengths()?;
        self.payload
            .flush()
            .context("flush native outputs payload")?;
        self.indices[0]
            .flush()
            .context("flush native outputs index")?;
        let input = self.sort_indices()?;
        writer
            .write_all(OUTPUTS_PREFIX.as_bytes())
            .context("write native outputs prefix")?;
        #[cfg(test)]
        ensure!(
            !FAIL_DOCUMENT_WRITE.with(std::cell::Cell::get),
            "injected native outputs document write failure"
        );
        self.high_water.copy_buffer_bytes = COPY_BUFFER_BYTES;
        let mut buffer = [0; COPY_BUFFER_BYTES];
        let mut previous: Option<Key> = None;
        for row in 0..self.rows {
            let entry = read_entry(&mut self.indices[input], row, self.rows, self.payload_bytes)?;
            ensure!(
                previous.is_none_or(|key| key <= entry.key),
                "native outputs final index is not sorted"
            );
            match previous.map(|key| key.phase) {
                None if entry.key.phase == 0 => writer.write_all(b"\n")?,
                None => writer.write_all(b"],\n  \"warmup\": [\n")?,
                Some(0) if entry.key.phase == 1 => {
                    writer.write_all(b"\n  ],\n  \"warmup\": [\n")?
                }
                _ => writer.write_all(b",\n")?,
            }
            copy_row(
                &mut self.payload,
                entry,
                self.payload_bytes,
                writer,
                &mut buffer,
            )?;
            previous = Some(entry.key);
        }
        let suffix: &[u8] = match previous.map(|key| key.phase) {
            None => b"],\n  \"warmup\": []\n}",
            Some(0) => b"\n  ],\n  \"warmup\": []\n}",
            Some(1) => b"\n  ]\n}",
            Some(phase) => {
                anyhow::bail!("native outputs index holds phase {phase}; only 0 and 1 are valid")
            }
        };
        writer
            .write_all(suffix)
            .context("write native outputs suffix")?;
        Ok(self.high_water)
    }

    /// Atomically replace `path` only after the complete sibling document exists.
    pub(crate) fn finish(self, path: &Path) -> Result<NativeOutputsHighWater> {
        self.finish_with_authorization(path, || Ok(()))
    }

    /// Publish after `authorize` accepts the commit at the last revocation fence.
    /// A later cancellation cannot rescind an already authorized filesystem commit.
    pub(crate) fn finish_with_authorization(
        self,
        path: &Path,
        authorize: impl FnOnce() -> Result<()>,
    ) -> Result<NativeOutputsHighWater> {
        let parent = destination_parent(path);
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating outputs export directory {}", parent.display()))?;
        let mut staging = tempfile::Builder::new();
        staging.prefix(".outputs-json-");
        #[cfg(unix)]
        staging.permissions(std::fs::Permissions::from_mode(0o666));
        let mut staged = staging.tempfile_in(parent).with_context(|| {
            format!(
                "creating native outputs staging file in {}",
                parent.display()
            )
        })?;
        let high_water = {
            let mut writer = BufWriter::new(staged.as_file_mut());
            let high_water = self.write_document(&mut writer)?;
            writer
                .flush()
                .with_context(|| format!("flushing outputs export {}", path.display()))?;
            high_water
        };
        staged
            .as_file()
            .sync_all()
            .with_context(|| format!("syncing outputs export {}", path.display()))?;
        // This is the commit-authorization linearization point. If revocation
        // wins here the staging file is dropped; after this returns Ok, a later
        // revocation is reported but cannot undo the rename.
        authorize().context("authorizing native outputs publication")?;
        staged
            .persist(path)
            .map_err(|error| error.error)
            .with_context(|| format!("publishing outputs export {}", path.display()))?;
        Ok(high_water)
    }

    fn sort_indices(&mut self) -> Result<usize> {
        let mut chunk = Vec::with_capacity(SORT_CHUNK_ROWS);
        self.indices[1].set_len(0)?;
        self.indices[1].seek(SeekFrom::Start(0))?;
        let mut start = 0;
        while start < self.rows {
            chunk.clear();
            let end = start
                .checked_add(SORT_CHUNK_ROWS as u64)
                .context("native outputs chunk overflow")?
                .min(self.rows);
            for row in start..end {
                chunk.push(read_entry(
                    &mut self.indices[0],
                    row,
                    self.rows,
                    self.payload_bytes,
                )?);
            }
            self.high_water.chunk_rows = self.high_water.chunk_rows.max(chunk.len());
            // The arrival ordinal makes every key unique, so unstable sorting
            // cannot disturb equal-coordinate arrival order.
            chunk.sort_unstable_by_key(|entry| entry.key);
            for entry in &chunk {
                self.indices[1]
                    .write_all(&entry.encode())
                    .context("write native outputs sorted run")?;
            }
            start = end;
        }
        drop(chunk);
        let mut input = 1;
        let mut run_length = SORT_CHUNK_ROWS as u64;
        while run_length < self.rows {
            let next_run = run_length
                .checked_mul(MERGE_FAN_IN as u64)
                .context("native outputs merge length overflow")?;
            let (a, b) = self.indices.split_at_mut(1);
            let (source, destination) = if input == 0 {
                (&mut a[0], &mut b[0])
            } else {
                (&mut b[0], &mut a[0])
            };
            ensure!(
                source.metadata()?.len() == index_offset(self.rows)?,
                "native outputs merge index length mismatch"
            );
            destination.set_len(0)?;
            destination.seek(SeekFrom::Start(0))?;
            let mut group = 0;
            while group < self.rows {
                let end = group
                    .checked_add(next_run)
                    .context("native outputs merge group overflow")?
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
            self.indices[input].metadata()?.len() == index_offset(self.rows)?,
            "native outputs final index length mismatch"
        );
        Ok(input)
    }
}

/// Merge native shard documents without materializing their row arrays.
pub fn merge_outputs_json(shard_paths: &[PathBuf], final_path: &Path) -> Result<()> {
    let mut spool = NativeOutputsSpool::new(final_path)?;
    for shard in shard_paths {
        let file = File::open(shard).with_context(|| {
            format!(
                "opening expected shard outputs.json {} (missing sources are incomplete input)",
                shard.display()
            )
        })?;
        absorb_shard(&mut spool, file, shard)
            .with_context(|| format!("processing shard outputs.json {}", shard.display()))?;
    }
    spool.finish(final_path).map(|_| ())
}

fn absorb_shard(spool: &mut NativeOutputsSpool, file: File, shard: &Path) -> Result<()> {
    absorb_shard_reader(spool, file, shard)
}

fn absorb_shard_reader<R: Read>(
    spool: &mut NativeOutputsSpool,
    reader: R,
    shard: &Path,
) -> Result<()> {
    let io_error = std::cell::Cell::new(None);
    let row_location = std::cell::Cell::new(None);
    let result = (|| {
        let reader = BufReader::with_capacity(COPY_BUFFER_BYTES, reader);
        let mut deserializer = serde_json::Deserializer::from_reader(reader);
        serde::Deserializer::deserialize_map(
            &mut deserializer,
            DocumentVisitor {
                spool,
                io_error: &io_error,
                row_location: &row_location,
                shard,
            },
        )?;
        deserializer.end()?;
        Ok(())
    })();
    result.map_err(|error: anyhow::Error| {
        let error = match row_location.get() {
            Some((phase, row_index)) => error.context(format!(
                "decoding shard outputs.json {} {phase} row {row_index}",
                shard.display()
            )),
            None => error,
        };
        if io_error.get().is_some() {
            error.context("writing native outputs spool while reading shard outputs.json")
        } else {
            error.context("parsing shard outputs.json")
        }
    })
}

struct DocumentVisitor<'a> {
    spool: &'a mut NativeOutputsSpool,
    io_error: &'a std::cell::Cell<Option<std::io::ErrorKind>>,
    row_location: &'a std::cell::Cell<Option<(&'static str, u64)>>,
    /// Source shard, named in every rejection so cross-run contamination is
    /// attributable without unwinding the caller's context chain.
    shard: &'a Path,
}

impl<'de> Visitor<'de> for DocumentVisitor<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a native outputs shard object")
    }

    fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut seen_version = false;
        let mut seen = [false; 2];
        while let Some(key) = map.next_key::<String>()? {
            if key == "schema_version" {
                if seen_version {
                    return Err(serde::de::Error::custom(format_args!(
                        "duplicate outputs shard schema_version in {}",
                        self.shard.display()
                    )));
                }
                seen_version = true;
                let version = map.next_value::<Value>()?;
                if version.as_str() != Some(OUTPUTS_SCHEMA_VERSION) {
                    return Err(serde::de::Error::custom(format_args!(
                        "outputs shard {} declares schema_version {}, but this merge accepts only {:?}",
                        self.shard.display(),
                        version,
                        OUTPUTS_SCHEMA_VERSION
                    )));
                }
                continue;
            }
            let slot = match key.as_str() {
                "data" => Some(0),
                "warmup" => Some(1),
                _ => None,
            };
            if let Some(slot) = slot {
                if seen[slot] {
                    return Err(serde::de::Error::custom(format_args!(
                        "duplicate outputs shard {key} array in {}",
                        self.shard.display()
                    )));
                }
                seen[slot] = true;
                map.next_value_seed(RowsVisitor {
                    spool: &mut *self.spool,
                    io_error: self.io_error,
                    row_location: self.row_location,
                    shard: self.shard,
                    phase: if slot == 0 {
                        Phase::Profiling
                    } else {
                        Phase::Warmup
                    },
                })?;
            } else {
                map.next_value::<IgnoredAny>()?;
            }
        }
        if !seen_version {
            return Err(serde::de::Error::custom(format_args!(
                "outputs shard {} is missing its required schema_version",
                self.shard.display()
            )));
        }
        for (slot, phase) in ["data", "warmup"].iter().enumerate() {
            if !seen[slot] {
                return Err(serde::de::Error::custom(format_args!(
                    "outputs shard {} is missing its required {phase} array",
                    self.shard.display()
                )));
            }
        }
        Ok(())
    }
}

struct RowsVisitor<'a> {
    spool: &'a mut NativeOutputsSpool,
    io_error: &'a std::cell::Cell<Option<std::io::ErrorKind>>,
    row_location: &'a std::cell::Cell<Option<(&'static str, u64)>>,
    shard: &'a Path,
    phase: Phase,
}

impl<'de> DeserializeSeed<'de> for RowsVisitor<'_> {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_seq(self)
    }
}

impl<'de> Visitor<'de> for RowsVisitor<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("an outputs shard phase array")
    }

    fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let phase = match self.phase {
            Phase::Profiling => "data",
            Phase::Warmup => "warmup",
        };
        let mut row_index = 0u64;
        while let Some(row) = {
            self.row_location.set(Some((phase, row_index)));
            seq.next_element::<Value>()?
        } {
            self.spool
                .append_value(self.phase, &row, self.shard, row_index)
                .map_err(|error| {
                    if let Some(io) = error
                        .chain()
                        .find_map(|cause| cause.downcast_ref::<std::io::Error>())
                    {
                        self.io_error.set(Some(io.kind()));
                    }
                    serde::de::Error::custom(format!("{error:#}"))
                })?;
            row_index += 1;
        }
        self.row_location.set(None);
        Ok(())
    }
}

fn index_offset(row: u64) -> Result<u64> {
    row.checked_mul(INDEX_BYTES as u64)
        .context("native outputs index offset overflow")
}

fn read_entry(file: &mut File, row: u64, rows: u64, payload_bytes: u64) -> Result<Entry> {
    ensure!(row < rows, "native outputs index row is out of range");
    let offset = index_offset(row)?;
    let end = offset
        .checked_add(INDEX_BYTES as u64)
        .context("native outputs index range overflow")?;
    ensure!(
        end <= file.metadata()?.len(),
        "native outputs index is truncated"
    );
    file.seek(SeekFrom::Start(offset))
        .context("seek native outputs index")?;
    let mut bytes = [0; INDEX_BYTES];
    file.read_exact(&mut bytes)
        .context("read native outputs index")?;
    let entry = Entry::decode(bytes)?;
    ensure!(
        entry.key.ordinal < rows,
        "native outputs ordinal is outside retained count"
    );
    ensure!(
        entry.length > 0
            && entry
                .offset
                .checked_add(entry.length)
                .is_some_and(|end| end <= payload_bytes),
        "native outputs payload range is invalid"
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
    high_water: &mut NativeOutputsHighWater,
) -> Result<()> {
    let mut cursors = Vec::with_capacity(MERGE_FAN_IN);
    let mut position = start;
    while position < end {
        ensure!(
            cursors.len() < MERGE_FAN_IN,
            "native outputs merge fan-in exceeded"
        );
        let run_end = position
            .checked_add(run_length)
            .context("native outputs run range overflow")?
            .min(end);
        let head = read_entry(source, position, rows, payload_bytes)?;
        cursors.push(Cursor {
            next: position
                .checked_add(1)
                .context("native outputs cursor overflow")?,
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
            .context("native outputs merge exhausted early")?;
        let cursor = &mut cursors[index];
        let entry = cursor
            .head
            .take()
            .context("native outputs merge head missing")?;
        destination
            .write_all(&entry.encode())
            .context("write native outputs merge record")?;
        if cursor.next < cursor.end {
            let next = read_entry(source, cursor.next, rows, payload_bytes)?;
            ensure!(
                entry.key <= next.key,
                "native outputs source run is not sorted"
            );
            cursor.head = Some(next);
            cursor.next = cursor
                .next
                .checked_add(1)
                .context("native outputs cursor overflow")?;
        }
    }
    ensure!(
        cursors.iter().all(|cursor| cursor.head.is_none()),
        "native outputs merge has excess records"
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
        .context("native outputs payload range overflow")?;
    ensure!(
        end <= retained_bytes && source.metadata()?.len() == retained_bytes,
        "native outputs payload is truncated or changed"
    );
    source
        .seek(SeekFrom::Start(entry.offset))
        .context("seek native outputs payload")?;
    let mut remaining = entry.length;
    let mut digest = blake3::Hasher::new();
    while remaining != 0 {
        let length = usize::try_from(remaining.min(COPY_BUFFER_BYTES as u64))
            .context("native outputs copy length overflow")?;
        source
            .read_exact(&mut buffer[..length])
            .context("read native outputs payload")?;
        digest.update(&buffer[..length]);
        destination
            .write_all(&buffer[..length])
            .context("copy native outputs payload")?;
        remaining = remaining
            .checked_sub(length as u64)
            .context("native outputs copy range underflow")?;
    }
    ensure!(
        digest.finalize().as_bytes() == &entry.digest,
        "native outputs payload digest mismatch"
    );
    Ok(())
}

#[cfg(test)]
thread_local! {
    static FAIL_DOCUMENT_WRITE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FAIL_APPEND_WRITE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
mod tests;
