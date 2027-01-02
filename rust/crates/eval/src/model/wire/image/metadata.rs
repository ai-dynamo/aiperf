// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Streaming consumed-field projection with exact complete JSON byte identities.

use std::{
    fmt,
    io::{self, Read},
};

use serde::de::{self, DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use super::ImageIdentityError;

#[derive(Clone, Copy)]
pub(super) enum Kind {
    Manifest,
    Config,
    Descriptor,
    Array,
}

struct Projection(Kind);

impl<'de> DeserializeSeed<'de> for Projection {
    type Value = Value;

    fn deserialize<D: de::Deserializer<'de>>(self, deserializer: D) -> Result<Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Projection {
    type Value = Value;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("image metadata")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
        let mut fields = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            let value = match (self.0, key.as_str()) {
                (Kind::Manifest, "config") => map.next_value_seed(Projection(Kind::Descriptor))?,
                (Kind::Manifest, "layers") => map.next_value_seed(Projection(Kind::Array))?,
                (Kind::Manifest, "manifests") => {
                    map.next_value::<IgnoredAny>()?;
                    Value::Null
                }
                (Kind::Manifest, "schemaVersion" | "mediaType")
                | (Kind::Descriptor, "digest" | "mediaType" | "size")
                | (Kind::Config, "os" | "architecture" | "variant") => map.next_value()?,
                _ => {
                    map.next_value::<IgnoredAny>()?;
                    continue;
                }
            };
            // Preserve the existing Value parser's last-member semantics while
            // never retaining unrelated ENV, labels, history or layer contents.
            fields.insert(key, value);
        }
        if matches!(self.0, Kind::Array) {
            Ok(Value::Null)
        } else {
            Ok(Value::Object(fields))
        }
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<Value, A::Error> {
        while sequence.next_element::<IgnoredAny>()?.is_some() {}
        if matches!(self.0, Kind::Array) {
            Ok(Value::Array(Vec::new()))
        } else {
            Ok(Value::Null)
        }
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Value, E> {
        Ok(Value::Null)
    }
    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Value, E> {
        Ok(Value::Null)
    }
    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Value, E> {
        Ok(Value::Null)
    }
    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Value, E> {
        Ok(Value::Null)
    }
    fn visit_str<E: de::Error>(self, _: &str) -> Result<Value, E> {
        Ok(Value::Null)
    }
    fn visit_string<E: de::Error>(self, _: String) -> Result<Value, E> {
        Ok(Value::Null)
    }
    fn visit_unit<E: de::Error>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }
}

struct HashedRead<R> {
    input: R,
    hash: Sha256,
    length: u64,
}

impl<R: Read> Read for HashedRead<R> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let count = loop {
            match self.input.read(bytes) {
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                result => break result?,
            }
        };
        let read = bytes
            .get(..count)
            .ok_or_else(|| io::Error::other("image metadata read count differs"))?;
        self.length = self
            .length
            .checked_add(count as u64)
            .ok_or_else(|| io::Error::other("image metadata length overflow"))?;
        self.hash.update(read);
        Ok(count)
    }
}

pub(super) fn read(
    input: impl Read,
    kind: Kind,
) -> Result<(Value, u64, String), ImageIdentityError> {
    let mut input = HashedRead {
        input,
        hash: Sha256::new(),
        length: 0,
    };
    let value = {
        let buffered = io::BufReader::new(&mut input);
        let mut decoder = serde_json::Deserializer::from_reader(buffered);
        let value = Projection(kind)
            .deserialize(&mut decoder)
            .map_err(|_| ImageIdentityError::Metadata)?;
        decoder.end().map_err(|_| ImageIdentityError::Metadata)?;
        value
    };
    Ok((
        value,
        input.length,
        format!("sha256:{:x}", input.hash.finalize()),
    ))
}

#[cfg(test)]
mod tests;
