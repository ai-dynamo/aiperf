// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Disk-backed sparse maps and logical payload emission; no segment-sized Vec.

use super::pax::Fields;
use super::{BLOCK, CHUNK, Index, Input, invalid, rounded};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, BufReader, Read, Seek, SeekFrom, Write},
};
use tempfile::NamedTempFile;

#[derive(Clone, Copy, Debug)]
pub(super) struct SeparatePairs {
    pub offsets_start: u64,
    pub lengths_start: u64,
    pub count: u64,
}
#[derive(Clone, Copy)]
pub(super) struct PairSpan {
    start: u64,
    count: u64,
    prefix: u64,
}
pub(super) struct Maps {
    pairs: NamedTempFile,
    offsets: NamedTempFile,
    lengths: NamedTempFile,
    count: u64,
    pub offset_count: u64,
    pub length_count: u64,
}
impl Maps {
    pub fn new() -> io::Result<Self> {
        Ok(Self {
            pairs: NamedTempFile::new()?,
            offsets: NamedTempFile::new()?,
            lengths: NamedTempFile::new()?,
            count: 0,
            offset_count: 0,
            length_count: 0,
        })
    }
    pub fn offset(&mut self, value: u64) -> io::Result<()> {
        self.offsets.write_all(&value.to_be_bytes())?;
        self.offset_count = self
            .offset_count
            .checked_add(1)
            .ok_or_else(|| invalid("sparse count overflow"))?;
        Ok(())
    }
    pub fn length(&mut self, value: u64) -> io::Result<()> {
        self.lengths.write_all(&value.to_be_bytes())?;
        self.length_count = self
            .length_count
            .checked_add(1)
            .ok_or_else(|| invalid("sparse count overflow"))?;
        Ok(())
    }
    fn pair(&mut self, offset: u64, length: u64) -> io::Result<()> {
        self.pairs.write_all(&offset.to_be_bytes())?;
        self.pairs.write_all(&length.to_be_bytes())?;
        self.count = self
            .count
            .checked_add(1)
            .ok_or_else(|| invalid("sparse count overflow"))?;
        Ok(())
    }
    fn span(&self, start: u64, prefix: u64) -> PairSpan {
        PairSpan {
            start,
            count: self.count - start,
            prefix,
        }
    }
    fn reader(&self, span: PairSpan) -> io::Result<File> {
        let mut file = self.pairs.reopen()?;
        file.seek(SeekFrom::Start(
            span.start
                .checked_mul(16)
                .ok_or_else(|| invalid("sparse map offset overflow"))?,
        ))?;
        Ok(file)
    }
}

fn integer(
    reader: &mut impl Read,
    delimiter: u8,
    checkpoint: &mut dyn FnMut() -> io::Result<()>,
) -> io::Result<Option<(u64, bool)>> {
    let mut byte = [0];
    let mut value = 0u64;
    let mut count = 0u64;
    let mut digits = false;
    let mut trailing = false;
    let mut sign = false;
    loop {
        checkpoint()?;
        if reader.read(&mut byte)? == 0 {
            if count == 0 {
                return Ok(None);
            }
            if !digits {
                return Err(invalid("empty sparse map integer"));
            }
            return Ok(Some((value, false)));
        }
        if byte[0] == delimiter {
            if !digits {
                return Err(invalid("empty sparse map integer"));
            }
            return Ok(Some((value, true)));
        }
        count = count
            .checked_add(1)
            .ok_or_else(|| invalid("sparse token length overflow"))?;
        if byte[0].is_ascii_whitespace() {
            if digits {
                trailing = true;
            }
        } else if byte[0] == b'+' && !digits && !sign && !trailing {
            sign = true;
        } else if byte[0].is_ascii_digit() && !trailing {
            digits = true;
            value = value
                .checked_mul(10)
                .and_then(|n| n.checked_add(u64::from(byte[0] - b'0')))
                .ok_or_else(|| invalid("sparse integer overflow"))?;
        } else {
            return Err(invalid("invalid sparse map integer"));
        }
    }
}
fn line(reader: &mut impl Read) -> io::Result<u64> {
    match integer(reader, b'\n', &mut || Ok(()))? {
        Some((value, true)) => Ok(value),
        _ => Err(invalid("truncated sparse map line")),
    }
}

pub(super) fn prepare(
    header: &tar::Header,
    physical: u64,
    fields: &Fields,
    input: &mut Input<'_>,
    index: &mut Index,
    maps: &mut Maps,
) -> io::Result<(u64, Option<PairSpan>)> {
    let start = maps.count;
    if header.entry_type().is_gnu_sparse() {
        let gnu = header
            .as_gnu()
            .ok_or_else(|| invalid("sparse header is not GNU"))?;
        let logical = fields.logical_size.map_or_else(
            || {
                gnu.real_size()
                    .map_err(|_| invalid("invalid GNU sparse logical size"))
            },
            |value| Ok(value.value),
        )?;
        for block in &gnu.sparse {
            if !block.is_empty() {
                maps.pair(
                    block
                        .offset()
                        .map_err(|_| invalid("invalid GNU sparse offset"))?,
                    block
                        .length()
                        .map_err(|_| invalid("invalid GNU sparse length"))?,
                )?;
            }
        }
        let mut extended = gnu.is_extended();
        while extended {
            let mut block = tar::GnuExtSparseHeader::new();
            input.read_exact(block.as_mut_bytes())?;
            for entry in block.sparse() {
                if !entry.is_empty() {
                    maps.pair(
                        entry
                            .offset()
                            .map_err(|_| invalid("invalid GNU sparse offset"))?,
                        entry
                            .length()
                            .map_err(|_| invalid("invalid GNU sparse length"))?,
                    )?;
                }
            }
            extended = block.is_extended();
        }
        return Ok((logical, Some(maps.span(start, 0))));
    }
    let Some(logical) = fields.logical_size.map(|value| value.value) else {
        if fields.csv_map.is_some() || fields.separate_map.is_some() || fields.major.is_some() {
            return Err(invalid("sparse map has no logical size"));
        }
        return Ok((physical, None));
    };
    if let Some(csv) = fields.csv_map {
        let mut reader = BufReader::new(index.reader(csv.value)?);
        loop {
            let Some((offset, delimiter)) = integer(&mut reader, b',', &mut || input.check())?
            else {
                return Err(invalid("empty or trailing sparse CSV map field"));
            };
            if !delimiter {
                return Err(invalid("unpaired sparse CSV offset"));
            }
            let (length, more) = integer(&mut reader, b',', &mut || input.check())?
                .ok_or_else(|| invalid("unpaired sparse CSV length"))?;
            maps.pair(offset, length)?;
            if !more {
                break;
            }
        }
        return Ok((logical, Some(maps.span(start, 0))));
    }
    if fields.major.map(|v| v.value) == Some(1) && fields.minor.map(|v| v.value) == Some(0) {
        let mut body = (&mut *input).take(physical);
        let count = line(&mut body)?;
        for _ in 0..count {
            let offset = line(&mut body)?;
            let length = line(&mut body)?;
            maps.pair(offset, length)?;
        }
        let used = physical - body.limit();
        let prefix = rounded(used)?;
        let padding = prefix - used;
        if padding > body.limit() {
            return Err(invalid("sparse map padding exceeds stored body"));
        }
        let mut buffer = [0u8; BLOCK as usize];
        body.read_exact(&mut buffer[..padding as usize])?;
        if buffer[..padding as usize].iter().any(|byte| *byte != 0) {
            return Err(invalid("nonzero sparse map padding"));
        }
        return Ok((logical, Some(maps.span(start, prefix))));
    }
    if fields.major.is_some() && fields.major.map(|value| value.value) != Some(0) {
        return Err(invalid("unrecognized GNU sparse version"));
    }
    if let Some(separate) = fields.separate_map {
        let separate = separate.value;
        let mut offsets = maps.offsets.reopen()?;
        let mut lengths = maps.lengths.reopen()?;
        offsets.seek(SeekFrom::Start(
            separate
                .offsets_start
                .checked_mul(8)
                .ok_or_else(|| invalid("sparse offset overflow"))?,
        ))?;
        lengths.seek(SeekFrom::Start(
            separate
                .lengths_start
                .checked_mul(8)
                .ok_or_else(|| invalid("sparse offset overflow"))?,
        ))?;
        let mut offsets = BufReader::new(offsets);
        let mut lengths = BufReader::new(lengths);
        for _ in 0..separate.count {
            input.check()?;
            let mut a = [0; 8];
            let mut b = [0; 8];
            offsets.read_exact(&mut a)?;
            lengths.read_exact(&mut b)?;
            maps.pair(u64::from_be_bytes(a), u64::from_be_bytes(b))?;
        }
    }
    Ok((logical, Some(maps.span(start, 0))))
}

fn write_chunk(output: &mut File, bytes: &[u8]) -> io::Result<()> {
    if bytes.iter().all(|byte| *byte == 0) {
        output.seek(SeekFrom::Current(
            i64::try_from(bytes.len()).map_err(|_| invalid("sparse seek overflow"))?,
        ))?;
    } else {
        output.write_all(bytes)?;
    }
    Ok(())
}
fn zeros(hash: &mut Sha256, mut length: u64, input: &mut Input<'_>) -> io::Result<()> {
    let zeros = [0; CHUNK];
    while length > 0 {
        input.check()?;
        let count = length.min(CHUNK as u64) as usize;
        hash.update(&zeros[..count]);
        length -= count as u64;
    }
    Ok(())
}

pub(super) fn copy(
    source: &mut impl Read,
    output: &mut File,
    offset: u64,
    length: u64,
    input: &mut Input<'_>,
) -> io::Result<[u8; 32]> {
    let end = offset
        .checked_add(length)
        .ok_or_else(|| invalid("payload offset overflow"))?;
    output.seek(SeekFrom::Start(offset))?;
    let mut remaining = length;
    let mut hash = Sha256::new();
    let mut buffer = [0; CHUNK];
    while remaining > 0 {
        input.check()?;
        let count = remaining.min(CHUNK as u64) as usize;
        source.read_exact(&mut buffer[..count])?;
        hash.update(&buffer[..count]);
        write_chunk(output, &buffer[..count])?;
        remaining -= count as u64;
    }
    output.set_len(end)?;
    Ok(hash.finalize().into())
}

pub(super) fn emit(
    input: &mut Input<'_>,
    output: &mut File,
    offset: u64,
    logical: u64,
    physical: u64,
    map: Option<PairSpan>,
    maps: &Maps,
) -> io::Result<[u8; 32]> {
    let end = offset
        .checked_add(logical)
        .ok_or_else(|| invalid("payload offset overflow"))?;
    output.seek(SeekFrom::Start(offset))?;
    let mut hash = Sha256::new();
    let mut buffer = [0; CHUNK];
    if let Some(map) = map {
        let mut reader = BufReader::new(maps.reader(map)?);
        let mut current = 0u64;
        let mut remaining = physical
            .checked_sub(map.prefix)
            .ok_or_else(|| invalid("sparse map exceeds stored body"))?;
        for _ in 0..map.count {
            input.check()?;
            let mut record = [0; 16];
            reader.read_exact(&mut record)?;
            let start = u64::from_be_bytes(
                record[..8]
                    .try_into()
                    .map_err(|_| invalid("sparse map offset"))?,
            );
            let length = u64::from_be_bytes(
                record[8..]
                    .try_into()
                    .map_err(|_| invalid("sparse map length"))?,
            );
            let stop = start
                .checked_add(length)
                .ok_or_else(|| invalid("sparse range overflow"))?;
            if start < current || stop > logical {
                return Err(invalid("overlapping or out-of-bounds sparse range"));
            }
            remaining = remaining
                .checked_sub(length)
                .ok_or_else(|| invalid("sparse data exceeds stored size"))?;
            zeros(&mut hash, start - current, input)?;
            output.seek(SeekFrom::Start(
                offset
                    .checked_add(start)
                    .ok_or_else(|| invalid("payload offset overflow"))?,
            ))?;
            let mut left = length;
            while left > 0 {
                let count = left.min(CHUNK as u64) as usize;
                input.read_exact(&mut buffer[..count])?;
                hash.update(&buffer[..count]);
                write_chunk(output, &buffer[..count])?;
                left -= count as u64;
            }
            current = stop;
        }
        if remaining != 0 {
            return Err(invalid("sparse map does not account for stored bytes"));
        }
        zeros(&mut hash, logical - current, input)?;
    } else {
        if logical != physical {
            return Err(invalid("ordinary member size mismatch"));
        }
        let mut remaining = physical;
        while remaining > 0 {
            let count = remaining.min(CHUNK as u64) as usize;
            input.read_exact(&mut buffer[..count])?;
            hash.update(&buffer[..count]);
            write_chunk(output, &buffer[..count])?;
            remaining -= count as u64;
        }
    }
    output.set_len(end)?;
    Ok(hash.finalize().into())
}
