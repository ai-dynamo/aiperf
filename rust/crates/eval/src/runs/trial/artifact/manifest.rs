// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! The six-field Harbor manifest, including its verifier-visible Python JSON bytes.
//! Existing manifest entries are untrusted data, never declaration or replay authority.

use serde::{
    Deserialize, Deserializer,
    de::{self, IgnoredAny, MapAccess, Visitor},
};
use serde_json::value::RawValue;
use std::{
    fmt,
    io::{self, Read, Write},
};

#[cfg(test)]
mod tests;

/// UTF-16 retains escaped lone surrogates accepted by Python's JSON decoder.
/// Such surrogate-bearing data never becomes a Rust path or a task declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Text(Vec<u16>);
impl Text {
    fn new(value: &str) -> Self {
        Self(value.encode_utf16().collect())
    }
    fn is(&self, value: &str) -> bool {
        self.0.iter().copied().eq(value.encode_utf16())
    }
    fn decoded(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut units = Vec::new();
        units
            .try_reserve(bytes.len())
            .map_err(|_| "manifest text allocation failed")?;
        let mut position = 0;
        while position < bytes.len() {
            let first = bytes[position];
            let (count, mut code) = match first {
                0..=0x7f => (1, first as u32),
                0xc2..=0xdf => (2, (first & 0x1f) as u32),
                0xe0..=0xef => (3, (first & 0x0f) as u32),
                0xf0..=0xf4 => (4, (first & 7) as u32),
                _ => return Err("invalid manifest string encoding"),
            };
            let remaining = bytes
                .get(position + 1..position + count)
                .ok_or("incomplete manifest string encoding")?;
            for byte in remaining {
                if byte & 0xc0 != 0x80 {
                    return Err("invalid manifest string encoding");
                }
                code = code * 64 + (byte & 0x3f) as u32;
            }
            if (count == 2 && code < 0x80)
                || (count == 3 && code < 0x800)
                || (count == 4 && !(0x10000..=0x10ffff).contains(&code))
            {
                return Err("invalid manifest string encoding");
            }
            if code <= 0xffff {
                units.push(code as u16);
            } else {
                let code = code - 0x10000;
                units.push(0xd800 + (code >> 10) as u16);
                units.push(0xdc00 + (code & 0x3ff) as u16);
            }
            position += count;
        }
        Ok(Self(units))
    }
    fn write(&self, output: &mut impl Write) -> io::Result<()> {
        output.write_all(b"\"")?;
        for (index, unit) in self.0.iter().enumerate() {
            if index % (64 * 1024) == 0 {
                crate::runs::trial::artifact::io::checkpoint().map_err(io::Error::other)?;
            }
            match unit {
                0x22 => output.write_all(b"\\\"")?,
                0x5c => output.write_all(b"\\\\")?,
                8 => output.write_all(b"\\b")?,
                12 => output.write_all(b"\\f")?,
                10 => output.write_all(b"\\n")?,
                13 => output.write_all(b"\\r")?,
                9 => output.write_all(b"\\t")?,
                0x20..=0x7e => output.write_all(&[*unit as u8])?,
                _ => write!(output, "\\u{unit:04x}")?,
            }
        }
        output.write_all(b"\"")
    }
}
impl<'de> Deserialize<'de> for Text {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct StringVisitor;
        impl Visitor<'_> for StringVisitor {
            type Value = Text;
            fn expecting(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
                output.write_str("a manifest string")
            }
            fn visit_bytes<E: de::Error>(self, bytes: &[u8]) -> Result<Text, E> {
                Text::decoded(bytes).map_err(E::custom)
            }
        }
        deserializer.deserialize_bytes(StringVisitor)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    File,
    Directory,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Status {
    Ok,
    Failed,
    Empty,
    Skipped,
}
impl Status {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Failed => "failed",
            Self::Empty => "empty",
            Self::Skipped => "skipped",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Entry {
    source: Text,
    destination: Text,
    pub(crate) kind: Kind,
    pub(crate) status: Status,
    service: Option<Text>,
    exclude: Option<Vec<Text>>,
}
impl Entry {
    pub(crate) fn captured(
        artifact: &crate::runs::trial::CollectedArtifact,
    ) -> Result<Self, &'static str> {
        let explicit = artifact
            .declaration
            .service_presence()
            .ok_or("artifact manifest service provenance is unavailable")?;
        let destination = artifact.destination();
        let destination = if destination.is_empty() {
            "artifacts".to_owned()
        } else {
            format!("artifacts/{destination}")
        };
        let directory = artifact
            .selected_kind()
            .ok_or("artifact manifest collection kind provenance is unavailable")?
            .is_directory();
        let status = match &artifact.outcome {
            crate::runs::trial::ArtifactOutcome::Collected { .. } => Status::Ok,
            crate::runs::trial::ArtifactOutcome::Collision => Status::Skipped,
            _ => Status::Failed,
        };
        Ok(Self::new(
            artifact.declaration.source(),
            &destination,
            if directory {
                Kind::Directory
            } else {
                Kind::File
            },
            status,
            explicit.then(|| artifact.declaration.service()),
            Some(if directory {
                artifact.declaration.exclude()
            } else {
                &[]
            }),
        ))
    }

    pub(crate) fn new(
        source: &str,
        destination: &str,
        kind: Kind,
        status: Status,
        service: Option<&str>,
        exclude: Option<&[String]>,
    ) -> Self {
        Self {
            source: Text::new(source),
            destination: Text::new(destination),
            kind,
            status,
            service: service.map(Text::new),
            exclude: exclude.map(|values| values.iter().map(|value| Text::new(value)).collect()),
        }
    }
    /// Only newly authored UTF-8 entries are projected into private control JSON.
    /// Non-UTF-8 manifest strings remain data in the manifest file itself.
    pub(crate) fn control_value(&self) -> io::Result<serde_json::Value> {
        let text = |value: &Text| {
            String::from_utf16(&value.0)
                .map_err(|_| io::Error::other("non-UTF-8 manifest text is not control metadata"))
        };
        let exclude = self
            .exclude
            .as_ref()
            .map(|values| values.iter().map(text).collect::<io::Result<Vec<_>>>())
            .transpose()?;
        Ok(serde_json::json!({
            "source": text(&self.source)?, "destination": text(&self.destination)?,
            "type": if self.kind == Kind::Directory { "directory" } else { "file" },
            "status": self.status.label(), "service": self.service.as_ref().map(text).transpose()?, "exclude": exclude,
        }))
    }
}
impl<'de> Deserialize<'de> for Entry {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct EntryVisitor;
        impl<'de> Visitor<'de> for EntryVisitor {
            type Value = Entry;
            fn expecting(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
                output.write_str("a six-field Harbor manifest entry")
            }
            fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Entry, M::Error> {
                let mut fields: [Option<Box<RawValue>>; 6] = Default::default();
                while let Some(key) = map.next_key::<Text>()? {
                    let index = [
                        "source",
                        "destination",
                        "type",
                        "status",
                        "service",
                        "exclude",
                    ]
                    .iter()
                    .position(|field| key.is(field));
                    if let Some(index) = index {
                        // JSON loads resolves duplicate keys before model validation.
                        // Keep the final value, even when an earlier value had a wrong type.
                        fields[index] = Some(map.next_value()?);
                    } else {
                        map.next_value::<IgnoredAny>()?;
                    }
                }
                let required = |index: usize| -> Result<&str, M::Error> {
                    fields[index]
                        .as_ref()
                        .map(|value| value.get())
                        .ok_or_else(|| de::Error::custom("missing required manifest field"))
                };
                let source = serde_json::from_str(required(0)?).map_err(de::Error::custom)?;
                let destination = serde_json::from_str(required(1)?).map_err(de::Error::custom)?;
                let kind: Text = serde_json::from_str(required(2)?).map_err(de::Error::custom)?;
                let kind = if kind.is("file") {
                    Kind::File
                } else if kind.is("directory") {
                    Kind::Directory
                } else {
                    return Err(de::Error::custom("invalid manifest type"));
                };
                let status: Text = serde_json::from_str(required(3)?).map_err(de::Error::custom)?;
                let status = if status.is("ok") {
                    Status::Ok
                } else if status.is("failed") {
                    Status::Failed
                } else if status.is("empty") {
                    Status::Empty
                } else if status.is("skipped") {
                    Status::Skipped
                } else {
                    return Err(de::Error::custom("invalid manifest status"));
                };
                let service = fields[4]
                    .as_ref()
                    .map(|value| serde_json::from_str(value.get()))
                    .transpose()
                    .map_err(de::Error::custom)?
                    .flatten();
                let exclude = fields[5]
                    .as_ref()
                    .map(|value| serde_json::from_str(value.get()))
                    .transpose()
                    .map_err(de::Error::custom)?
                    .flatten();
                Ok(Entry {
                    source,
                    destination,
                    kind,
                    status,
                    service,
                    exclude,
                })
            }
        }
        deserializer.deserialize_map(EntryVisitor)
    }
}

/// UTF-8 read_text plus Python's three nonfinite JSON value tokens. This is
/// only a lexical adapter; serde remains the JSON syntax parser. Nonfinite
/// values become numbers, never null/strings, so field validation cannot pass
/// a value Python's model would reject. Tokens in strings or malformed words
/// are untouched, and unknown values are skipped without building a value tree.
struct PythonJsonRead<R> {
    input: io::BufReader<R>,
    pending: std::collections::VecDeque<u8>,
    in_string: bool,
    escaped: bool,
    boundary: bool,
    utf8_remaining: u8,
    utf8_min: u8,
    utf8_max: u8,
}
impl<R: Read> PythonJsonRead<R> {
    fn new(input: R) -> Self {
        Self {
            input: io::BufReader::new(input),
            pending: Default::default(),
            in_string: false,
            escaped: false,
            boundary: true,
            utf8_remaining: 0,
            utf8_min: 0x80,
            utf8_max: 0xbf,
        }
    }
    fn raw(&mut self) -> io::Result<Option<u8>> {
        let mut byte = [0];
        if self.input.read(&mut byte)? == 0 {
            return if self.utf8_remaining == 0 {
                Ok(None)
            } else {
                Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "incomplete manifest UTF-8",
                ))
            };
        }
        let byte = byte[0];
        if self.utf8_remaining != 0 {
            if !(self.utf8_min..=self.utf8_max).contains(&byte) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid manifest UTF-8",
                ));
            }
            self.utf8_remaining -= 1;
            self.utf8_min = 0x80;
            self.utf8_max = 0xbf;
        } else {
            match byte {
                0..=0x7f => {}
                0xc2..=0xdf => self.utf8_remaining = 1,
                0xe0 => {
                    self.utf8_remaining = 2;
                    self.utf8_min = 0xa0;
                }
                0xe1..=0xec | 0xee..=0xef => self.utf8_remaining = 2,
                0xed => {
                    self.utf8_remaining = 2;
                    self.utf8_max = 0x9f;
                }
                0xf0 => {
                    self.utf8_remaining = 3;
                    self.utf8_min = 0x90;
                }
                0xf1..=0xf3 => self.utf8_remaining = 3,
                0xf4 => {
                    self.utf8_remaining = 3;
                    self.utf8_max = 0x8f;
                }
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "invalid manifest UTF-8",
                    ));
                }
            }
        }
        Ok(Some(byte))
    }
    fn next(&mut self) -> io::Result<Option<u8>> {
        let byte = if let Some(byte) = self.pending.pop_front() {
            byte
        } else {
            let Some(byte) = self.raw()? else {
                return Ok(None);
            };
            if !self.in_string && self.boundary && matches!(byte, b'N' | b'I' | b'-') {
                let token: &[u8] = match byte {
                    b'N' => b"NaN",
                    b'I' => b"Infinity",
                    _ => b"-Infinity",
                };
                let mut actual = [0; 10];
                actual[0] = byte;
                let mut count = 1;
                let mut matched = true;
                for expected in &token[1..] {
                    let Some(next) = self.raw()? else {
                        matched = false;
                        break;
                    };
                    actual[count] = next;
                    count += 1;
                    if next != *expected {
                        matched = false;
                        break;
                    }
                }
                let following = if matched { self.raw()? } else { None };
                if matched
                    && following.is_none_or(|byte| {
                        byte.is_ascii_whitespace() || matches!(byte, b',' | b']' | b'}')
                    })
                {
                    if let Some(byte) = following {
                        self.pending.push_back(byte);
                    }
                    b'0'
                } else {
                    self.pending.extend(&actual[1..count]);
                    if let Some(byte) = following {
                        self.pending.push_back(byte);
                    }
                    byte
                }
            } else {
                byte
            }
        };
        if self.in_string {
            if self.escaped {
                self.escaped = false;
            } else if byte == b'\\' {
                self.escaped = true;
            } else if byte == b'"' {
                self.in_string = false;
                self.boundary = false;
            }
        } else if byte == b'"' {
            self.in_string = true;
            self.boundary = false;
        } else {
            self.boundary = byte.is_ascii_whitespace() || matches!(byte, b'[' | b'{' | b',' | b':');
        }
        Ok(Some(byte))
    }
}
impl<R: Read> Read for PythonJsonRead<R> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        let mut count = 0;
        while count != output.len() {
            let Some(byte) = self.next()? else {
                break;
            };
            output[count] = byte;
            count += 1;
        }
        Ok(count)
    }
}

/// One invalid entry discards the entire old list, exactly as Harbor's single try.
/// This reader never assigns declaration authority to old manifest contents.
pub(crate) fn existing(input: impl Read) -> Vec<Entry> {
    serde_json::from_reader(PythonJsonRead::new(input)).unwrap_or_default()
}

/// Python json.dumps(indent=2, ensure_ascii=True), including null and field order.
pub(crate) fn write(output: &mut impl Write, entries: &[Entry]) -> io::Result<()> {
    if entries.is_empty() {
        return output.write_all(b"[]");
    }
    output.write_all(b"[\n")?;
    for (index, entry) in entries.iter().enumerate() {
        if index != 0 {
            output.write_all(b",\n")?;
        }
        output.write_all(b"  {\n    \"source\": ")?;
        entry.source.write(output)?;
        output.write_all(b",\n    \"destination\": ")?;
        entry.destination.write(output)?;
        output.write_all(b",\n    \"type\": ")?;
        Text::new(if entry.kind == Kind::Directory {
            "directory"
        } else {
            "file"
        })
        .write(output)?;
        output.write_all(b",\n    \"status\": ")?;
        Text::new(entry.status.label()).write(output)?;
        output.write_all(b",\n    \"service\": ")?;
        match &entry.service {
            Some(value) => value.write(output)?,
            None => output.write_all(b"null")?,
        }
        output.write_all(b",\n    \"exclude\": ")?;
        match &entry.exclude {
            None => output.write_all(b"null")?,
            Some(values) if values.is_empty() => output.write_all(b"[]")?,
            Some(values) => {
                output.write_all(b"[\n")?;
                for (index, value) in values.iter().enumerate() {
                    if index != 0 {
                        output.write_all(b",\n")?;
                    }
                    output.write_all(b"      ")?;
                    value.write(output)?;
                }
                output.write_all(b"\n    ]")?;
            }
        }
        output.write_all(b"\n  }")?;
    }
    output.write_all(b"\n]")
}
