// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! GNU long-field controls from actual CPython; extensions are authored as streams.

use super::*;
use serde_json::Value;

fn hex(value: &str) -> Vec<u8> {
    value
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}

struct Repeat<'a> {
    pattern: &'a [u8],
    remaining: u64,
    position: usize,
}
impl<'a> Repeat<'a> {
    fn new(pattern: &'a [u8], repeats: u64) -> Self {
        Self {
            pattern,
            remaining: (pattern.len() as u64).checked_mul(repeats).unwrap(),
            position: 0,
        }
    }
}
impl Read for Repeat<'_> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        let count = self.remaining.min(output.len() as u64) as usize;
        for byte in &mut output[..count] {
            *byte = self.pattern[self.position];
            self.position = (self.position + 1) % self.pattern.len();
        }
        self.remaining -= count as u64;
        Ok(count)
    }
}

fn append(
    raw: &mut NamedTempFile,
    kind: u8,
    name: &str,
    body: impl Read,
    length: u64,
    padding_prefix: &[u8],
    padding_fill: u8,
) {
    let mut header = tar::Header::new_gnu();
    header.set_path(name).unwrap();
    header.set_entry_type(tar::EntryType::new(kind));
    header.set_mode(0o644);
    header.set_mtime(0);
    header.set_size(length);
    if matches!(kind, b'1' | b'2') {
        header.set_link_name_literal(b"fallback-target").unwrap();
    }
    header.set_cksum();
    raw.write_all(header.as_bytes()).unwrap();
    assert_eq!(
        io::copy(&mut body.take(length), raw.as_file_mut()).unwrap(),
        length
    );
    let padding = ((BLOCK - length % BLOCK) % BLOCK) as usize;
    let mut bytes = [padding_fill; BLOCK as usize];
    assert!(padding_prefix.len() <= padding);
    bytes[..padding_prefix.len()].copy_from_slice(padding_prefix);
    raw.write_all(&bytes[..padding]).unwrap();
}

fn identity(mut source: impl Read) -> ([u8; 32], u64) {
    let mut hash = Sha256::new();
    let mut length = 0;
    let mut buffer = [0; CHUNK];
    loop {
        let count = source.read(&mut buffer).unwrap();
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
        length += count as u64;
    }
    (hash.finalize().into(), length)
}

#[test]
fn gnu_long_names_and_links_stop_at_first_nul_like_actual_python_313() {
    let fixture: Value = serde_json::from_slice(include_bytes!(
        "../../../../tests/runs/fixtures/artifact_gnu_long_python313.json"
    ))
    .unwrap();
    assert_eq!(fixture["python"], "3.13.12");
    assert_eq!(fixture["chunk_bytes"], CHUNK);
    for case in fixture["cases"].as_array().unwrap() {
        let mut raw = NamedTempFile::new().unwrap();
        let kind = case["member_kind"].as_str().unwrap().as_bytes()[0];
        if kind == b'1' {
            append(&mut raw, b'0', "referent", b"A".as_slice(), 1, &[], 0);
        }
        let prefix = hex(case["prefix_hex"].as_str().unwrap());
        let suffix = hex(case["suffix_hex"].as_str().unwrap());
        let prefix = Repeat::new(&prefix, case["prefix_repeat"].as_u64().unwrap());
        let suffix = Repeat::new(&suffix, case["suffix_repeat"].as_u64().unwrap());
        let length = prefix.remaining + suffix.remaining;
        let extension = case["extension"].as_str().unwrap().as_bytes()[0];
        let padding_prefix = hex(case["padding_prefix_hex"].as_str().unwrap());
        let padding_fill = u8::try_from(case["padding_fill_byte"].as_u64().unwrap()).unwrap();
        append(
            &mut raw,
            extension,
            "././@LongLink",
            prefix.chain(suffix),
            length,
            &padding_prefix,
            padding_fill,
        );
        let body = if kind == b'0' {
            b"body".as_slice()
        } else {
            b""
        };
        append(&mut raw, kind, "fallback", body, body.len() as u64, &[], 0);
        append(&mut raw, b'0', "after", b"Z".as_slice(), 1, &[], 0);
        raw.write_all(&[0; 1024]).unwrap();
        raw.flush().unwrap();
        let (hash, length) = identity(raw.reopen().unwrap());
        let mut checkpoints = 0;
        let inventory = normalize(raw.as_file(), hash, length, &mut || {
            checkpoints += 1;
            Ok(())
        })
        .unwrap_or_else(|error| panic!("{}: {error}", case["name"]));
        assert_eq!(inventory.raw_sha256, hash);
        assert_eq!(inventory.raw_length, length);
        let member = &inventory.members[usize::from(kind == b'1')];
        let span = if extension == b'L' {
            member.raw_path
        } else if kind == b'1' {
            member.hardlink_target.unwrap()
        } else {
            member.link_target.unwrap()
        };
        let (actual, length) = identity(
            inventory
                .names
                .reader()
                .unwrap()
                .range(span.offset, span.length)
                .unwrap(),
        );
        assert_eq!(length, case["effective_length"].as_u64().unwrap(), "{case}");
        let expected_hash = hex(case["effective_sha256"].as_str().unwrap());
        assert_eq!(actual.as_slice(), expected_hash.as_slice(), "{case}");
        let following = inventory.members.last().unwrap();
        let mut byte = [0];
        inventory
            .payloads
            .reader()
            .unwrap()
            .range(following.payload_offset, following.length)
            .unwrap()
            .read_exact(&mut byte)
            .unwrap();
        let expected_following = hex(case["following_hex"].as_str().unwrap());
        assert_eq!(byte.as_slice(), expected_following.as_slice());
        assert!(checkpoints > 0);
    }
}

#[test]
fn ignored_gnu_suffix_is_still_bound_by_the_original_raw_capture_hash() {
    let mut raw = NamedTempFile::new().unwrap();
    append(
        &mut raw,
        b'L',
        "././@LongLink",
        b"name\0ignored".as_slice(),
        12,
        &[],
        0,
    );
    append(&mut raw, b'0', "fallback", b"A".as_slice(), 1, &[], 0);
    raw.write_all(&[0; 1024]).unwrap();
    raw.flush().unwrap();
    let (hash, length) = identity(raw.reopen().unwrap());
    normalize(raw.as_file(), hash, length, &mut || Ok(())).unwrap();
    for (offset, original) in [(BLOCK + 5, b'i'), (BLOCK + 12, 0)] {
        raw.seek(SeekFrom::Start(offset)).unwrap();
        raw.write_all(b"X").unwrap();
        raw.flush().unwrap();
        assert!(normalize(raw.as_file(), hash, length, &mut || Ok(())).is_err());
        raw.seek(SeekFrom::Start(offset)).unwrap();
        raw.write_all(&[original]).unwrap();
        raw.flush().unwrap();
    }
}
