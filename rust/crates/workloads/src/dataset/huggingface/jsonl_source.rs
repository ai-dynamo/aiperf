// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Physical JSON input framing for source-sensitive Hugging Face consumers.
//!
//! Framing preserves bytes before JSON decoding or schema inference. The pinned
//! datasets reader fills a chunk and then unconditionally finishes a line, even
//! when the chunk already ends with a newline.

use std::io::{BufRead, Read};
use std::ops::Range;

use bytes::Bytes;

/// Default chunk size of the datasets JSON builder.
pub const CHUNK_BYTES: usize = 10 << 20;

/// Revision-resolved physical JSON inputs, in acquisition order.
#[derive(Debug)]
pub struct JsonlSource {
    /// Physical files; framing state resets at each file boundary.
    pub files: Vec<JsonlFile>,
    /// Acquisition row cap, distinct from a consumer's post-validation row cap.
    pub max_rows: Option<usize>,
}

/// A physical file within a resolved source shard.
#[derive(Debug)]
pub struct JsonlFile {
    /// Authored source coordinate, not the local cache path.
    pub label: String,
    /// Index of the resolved shard containing this file.
    pub shard_index: usize,
    /// Batches retain original bytes, including blank lines and any BOM.
    pub batches: Vec<JsonlBatch>,
}

/// Representation selected before line completion or JSON decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JsonRepresentation {
    /// The reader consumed a chunk followed by the remainder of its line.
    Lines,
    /// A prefix beginning with `[` caused the reader to consume the whole file.
    Array,
}

/// One physical read batch before source-format transformations.
#[derive(Debug)]
pub struct JsonlBatch {
    /// Original physical bytes, never decoded through a floating-point tree.
    pub bytes: Bytes,
    /// Half-open physical byte offsets within the file.
    pub source_byte_range: Range<u64>,
    /// Per-file batch index.
    pub batch_index: usize,
    /// A leading BOM stripped by the JSON builder before inspecting the prefix.
    pub stripped_bom_bytes: usize,
    /// Source representation; array conversion has a distinct numeric history.
    pub representation: JsonRepresentation,
}

impl JsonlFile {
    pub(crate) fn read(
        reader: impl BufRead,
        label: String,
        shard_index: usize,
    ) -> std::io::Result<Self> {
        Self::read_with_chunk_size(reader, label, shard_index, CHUNK_BYTES)
    }

    fn read_with_chunk_size(
        mut reader: impl BufRead,
        label: String,
        shard_index: usize,
        chunk_bytes: usize,
    ) -> std::io::Result<Self> {
        if chunk_bytes == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "JSON chunk size must be positive",
            ));
        }
        let mut batches = Vec::new();
        let mut position = 0;
        loop {
            let mut bytes = Vec::new();
            reader
                .by_ref()
                .take(chunk_bytes as u64)
                .read_to_end(&mut bytes)?;
            if bytes.is_empty() {
                break;
            }
            let batch_index = batches.len();
            let stripped_bom_bytes =
                if shard_index == 0 && batch_index == 0 && bytes.starts_with(b"\xef\xbb\xbf") {
                    3
                } else {
                    0
                };
            let representation = if bytes[stripped_bom_bytes..].starts_with(b"[") {
                reader.read_to_end(&mut bytes)?;
                JsonRepresentation::Array
            } else {
                reader.read_until(b'\n', &mut bytes)?;
                JsonRepresentation::Lines
            };
            let end = position + bytes.len() as u64;
            batches.push(JsonlBatch {
                bytes: bytes.into(),
                source_byte_range: position..end,
                batch_index,
                stripped_bom_bytes,
                representation,
            });
            position = end;
        }
        Ok(Self {
            label,
            shard_index,
            batches,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufReader, Cursor};

    fn frame(bytes: &[u8], chunk: usize, shard: usize) -> JsonlFile {
        // A tiny buffer forces short underlying reads without changing the
        // required filled-prefix and finish-line behavior.
        JsonlFile::read_with_chunk_size(
            BufReader::with_capacity(1, Cursor::new(bytes)),
            "fixture".to_owned(),
            shard,
            chunk,
        )
        .unwrap()
    }

    #[test]
    fn newline_at_chunk_boundary_still_consumes_the_following_line() {
        let source = frame(b"{}\n{}\n{}\n", 3, 0);
        assert_eq!(source.batches.len(), 2);
        assert_eq!(source.batches[0].bytes.as_ref(), b"{}\n{}\n");
        assert_eq!(source.batches[0].source_byte_range, 0..6);
        assert_eq!(source.batches[1].bytes.as_ref(), b"{}\n");
        assert_eq!(source.batches[1].source_byte_range, 6..9);
        assert_eq!(source.batches[1].batch_index, 1);
    }

    #[test]
    fn preserves_crlf_blanks_long_lines_and_eof_without_newline() {
        let bytes = b"\r\n{\"long\":123456}\r\n \n{}";
        let source = frame(bytes, 5, 0);
        let joined = source
            .batches
            .iter()
            .flat_map(|batch| batch.bytes.iter().copied())
            .collect::<Vec<_>>();
        assert_eq!(joined, bytes);
        assert_eq!(
            source.batches[0].bytes.as_ref(),
            b"\r\n{\"long\":123456}\r\n"
        );
        assert_eq!(
            source.batches.last().unwrap().source_byte_range.end,
            bytes.len() as u64
        );
        assert_eq!(source.batches.last().unwrap().bytes.as_ref(), b" \n{}");
    }

    #[test]
    fn finishing_a_line_preserves_a_split_utf8_codepoint() {
        let bytes = "{\"x\":\"é\"}\n{}\n".as_bytes();
        let source = frame(bytes, 7, 0);
        assert_eq!(
            source.batches[0].bytes.as_ref(),
            "{\"x\":\"é\"}\n".as_bytes()
        );
        for batch in source.batches {
            assert!(std::str::from_utf8(&batch.bytes).is_ok());
        }
    }

    #[test]
    fn bom_and_array_detection_follow_shard_and_per_file_batch_identity() {
        let bytes = b"\xef\xbb\xbf[\n{},\n{}\n]";
        for _ in 0..2 {
            let first_shard_member = frame(bytes, 5, 0);
            assert_eq!(first_shard_member.batches.len(), 1);
            let batch = &first_shard_member.batches[0];
            assert_eq!(batch.bytes.as_ref(), bytes);
            assert_eq!(batch.stripped_bom_bytes, 3);
            assert_eq!(batch.representation, JsonRepresentation::Array);
        }
        let later_shard = frame(bytes, 5, 1);
        assert_eq!(later_shard.batches[0].stripped_bom_bytes, 0);
        assert_eq!(
            later_shard.batches[0].representation,
            JsonRepresentation::Lines
        );
    }

    #[test]
    fn physical_files_reset_offsets_and_do_not_share_chunk_budget() {
        let first = frame(b"{}", 4, 0);
        let second = frame(b"{}\n{}\n{}\n", 4, 1);
        assert_eq!(first.batches[0].source_byte_range, 0..2);
        assert_eq!(second.batches[0].source_byte_range, 0..6);
        assert_eq!(second.batches[0].batch_index, 0);
        assert!(frame(b"", 4, 0).batches.is_empty());
    }
}
