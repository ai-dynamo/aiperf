// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Streaming PAX framing and fixed effective-field state. Unknown values are skipped.

use super::sparse::{Maps, SeparatePairs};
use super::{ByteSpan, Index, Input, invalid};
use std::io::{self, Read};

#[derive(Clone, Copy, Debug)]
pub(super) struct Marked<T> {
    pub order: u64,
    pub value: T,
}
pub(super) trait First<T> {
    fn earliest(&mut self, value: Marked<T>);
}
impl<T> First<T> for Option<Marked<T>> {
    fn earliest(&mut self, value: Marked<T>) {
        if self.as_ref().is_none_or(|old| value.order < old.order) {
            *self = Some(value);
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Fields {
    pub path: Option<Marked<ByteSpan>>,
    path_insertion: Option<u64>,
    sparse_name_insertion: Option<u64>,
    pub link: Option<Marked<ByteSpan>>,
    pub size: Option<Marked<u64>>,
    pub mtime: Option<Marked<ByteSpan>>,
    pub sparse_name: Option<Marked<ByteSpan>>,
    pub logical_size: Option<Marked<u64>>,
    pub major: Option<Marked<u64>>,
    pub minor: Option<Marked<u64>>,
    pub csv_map: Option<Marked<ByteSpan>>,
    pub separate_map: Option<Marked<SeparatePairs>>,
}
impl Fields {
    pub fn effective_path(&self) -> Option<Marked<ByteSpan>> {
        match (self.path, self.sparse_name) {
            (Some(path), Some(sparse)) => {
                // Recursive outer extensions apply last. Within one PAX dict,
                // the last FIRST-inserted key assigning name wins; duplicates
                // update values without moving that key's original position.
                if path.order < sparse.order
                    || (path.order == sparse.order
                        && self.path_insertion > self.sparse_name_insertion)
                {
                    Some(path)
                } else {
                    Some(sparse)
                }
            }
            (path, sparse) => path.or(sparse),
        }
    }

    pub fn merge_first(&mut self, other: Self) {
        // Each outer extension is applied after the following header by tarfile.
        macro_rules! merge {
            ($field:ident) => {
                if let Some(value) = other.$field {
                    self.$field.earliest(value);
                }
            };
            ($field:ident, $insertion:ident) => {
                if let Some(value) = other.$field
                    && self.$field.is_none_or(|old| value.order < old.order)
                {
                    self.$field = Some(value);
                    self.$insertion = other.$insertion;
                }
            };
        }
        merge!(path, path_insertion);
        merge!(link);
        merge!(size);
        merge!(mtime);
        merge!(sparse_name, sparse_name_insertion);
        merge!(logical_size);
        merge!(major);
        merge!(minor);
        merge!(csv_map);
        merge!(separate_map);
    }
    pub fn retag(mut self, order: u64) -> Self {
        macro_rules! retag {
            ($field:ident) => {
                if let Some(value) = &mut self.$field {
                    value.order = order;
                }
            };
        }
        retag!(path);
        retag!(link);
        retag!(size);
        retag!(mtime);
        retag!(sparse_name);
        retag!(logical_size);
        retag!(major);
        retag!(minor);
        retag!(csv_map);
        retag!(separate_map);
        self
    }
    pub fn with_fallback(mut self, other: &Self) -> Self {
        macro_rules! fallback {
            ($field:ident) => {
                if self.$field.is_none() {
                    self.$field = other.$field;
                }
            };
            ($field:ident, $insertion:ident) => {
                if self.$field.is_none() {
                    self.$field = other.$field;
                    self.$insertion = other.$insertion;
                }
            };
        }
        fallback!(path, path_insertion);
        fallback!(link);
        fallback!(size);
        fallback!(mtime);
        fallback!(sparse_name, sparse_name_insertion);
        fallback!(logical_size);
        fallback!(major);
        fallback!(minor);
        fallback!(csv_map);
        fallback!(separate_map);
        self
    }
}

pub(super) fn number(reader: &mut impl Read, length: u64) -> io::Result<u64> {
    let mut reader = reader.take(length);
    let mut buffer = [0; super::CHUNK];
    let mut value = 0u64;
    let mut digits = false;
    let mut trailing = false;
    let mut sign = false;
    loop {
        let count = reader.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        for &byte in &buffer[..count] {
            if byte.is_ascii_whitespace() {
                if digits {
                    trailing = true;
                }
            } else if byte == b'+' && !digits && !sign && !trailing {
                sign = true;
            } else if byte.is_ascii_digit() && !trailing {
                digits = true;
                value = value
                    .checked_mul(10)
                    .and_then(|n| n.checked_add(u64::from(byte - b'0')))
                    .ok_or_else(|| invalid("archive integer overflow"))?;
            } else {
                return Err(invalid("invalid archive integer"));
            }
        }
    }
    if reader.limit() != 0 || !digits {
        return Err(invalid("truncated or empty archive integer"));
    }
    Ok(value)
}

pub(super) fn scan(
    input: &mut Input<'_>,
    length: u64,
    index: &mut Index,
    maps: &mut Maps,
    fields: &mut Fields,
    order: u64,
) -> io::Result<()> {
    let offsets_start = maps.offset_count;
    let lengths_start = maps.length_count;
    // tarfile parses the complete rounded block, including physical padding.
    let mut remaining = super::rounded(length)?;
    while remaining > 0 {
        input.check()?;
        let mut byte = [0];
        input.read_exact(&mut byte)?;
        remaining -= 1;
        if byte[0] == 0 {
            // tarfile stops at the first NUL, even when later bytes are nonzero.
            // Consume/hash the entire rounded extent without admitting tail fields.
            input.skip(remaining)?;
            break;
        }
        let before = remaining
            .checked_add(1)
            .ok_or_else(|| invalid("PAX length overflow"))?;
        let mut record_length = 0u64;
        let mut prefix = 0u64;
        loop {
            prefix = prefix
                .checked_add(1)
                .ok_or_else(|| invalid("PAX prefix overflow"))?;
            if byte[0] == b' ' {
                break;
            }
            if !byte[0].is_ascii_digit() {
                return Err(invalid("invalid PAX record length"));
            }
            record_length = record_length
                .checked_mul(10)
                .and_then(|n| n.checked_add(u64::from(byte[0] - b'0')))
                .ok_or_else(|| invalid("PAX record length overflow"))?;
            if remaining == 0 {
                return Err(invalid("truncated PAX record prefix"));
            }
            input.read_exact(&mut byte)?;
            remaining -= 1;
        }
        if record_length < 5 || record_length > before {
            return Err(invalid("PAX record exceeds extension body"));
        }
        let mut body = record_length
            .checked_sub(prefix)
            .ok_or_else(|| invalid("invalid PAX record prefix"))?;
        if body < 3 {
            return Err(invalid("PAX record has no key/value"));
        }
        let mut key = [0u8; 32];
        let mut key_length = 0u64;
        loop {
            if body <= 1 {
                return Err(invalid("PAX record has no equals separator"));
            }
            input.read_exact(&mut byte)?;
            remaining -= 1;
            body -= 1;
            if byte[0] == b'=' {
                break;
            }
            if key_length < key.len() as u64 {
                key[key_length as usize] = byte[0];
            }
            key_length = key_length
                .checked_add(1)
                .ok_or_else(|| invalid("PAX key overflow"))?;
        }
        if key_length == 0 {
            return Err(invalid("empty PAX key"));
        }
        let value_length = body - 1;
        let key = if key_length <= key.len() as u64 {
            &key[..key_length as usize]
        } else {
            &[]
        };
        macro_rules! stored {
            ($field:ident) => {{
                let value = index.append(input, value_length)?;
                fields.$field = Some(Marked { order, value });
            }};
            ($field:ident, $insertion:ident) => {{
                let insertion = fields.$insertion.unwrap_or(input.length);
                stored!($field);
                fields.$insertion = Some(insertion);
            }};
        }
        macro_rules! numeric {
            ($field:ident) => {{
                let value = number(input, value_length)?;
                fields.$field = Some(Marked { order, value });
            }};
        }
        match key {
            b"path" => stored!(path, path_insertion),
            b"linkpath" => stored!(link),
            b"mtime" => stored!(mtime),
            b"size" => {
                let value = if value_length == 0 {
                    0
                } else {
                    number(input, value_length)?
                };
                fields.size = Some(Marked { order, value });
            }
            b"GNU.sparse.name" => stored!(sparse_name, sparse_name_insertion),
            b"GNU.sparse.size" | b"GNU.sparse.realsize" => numeric!(logical_size),
            b"GNU.sparse.major" => numeric!(major),
            b"GNU.sparse.minor" => numeric!(minor),
            b"GNU.sparse.map" => stored!(csv_map),
            b"GNU.sparse.offset" => {
                let value = number(input, value_length)?;
                maps.offset(value)?;
            }
            b"GNU.sparse.numbytes" => {
                let value = number(input, value_length)?;
                maps.length(value)?;
            }
            _ => input.skip(value_length)?,
        }
        remaining = remaining
            .checked_sub(value_length)
            .ok_or_else(|| invalid("PAX value exceeds extension"))?;
        input.read_exact(&mut byte)?;
        remaining -= 1;
        if byte[0] != b'\n' {
            return Err(invalid("PAX record has no final newline"));
        }
    }
    let offsets = maps.offset_count - offsets_start;
    let lengths = maps.length_count - lengths_start;
    if offsets != 0 || lengths != 0 {
        if offsets != lengths {
            return Err(invalid("unpaired PAX sparse offsets and lengths"));
        }
        fields.separate_map = Some(Marked {
            order,
            value: SeparatePairs {
                offsets_start,
                lengths_start,
                count: offsets,
            },
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests;
