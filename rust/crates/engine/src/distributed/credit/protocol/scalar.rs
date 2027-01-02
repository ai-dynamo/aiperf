// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Checked little-endian scalar and length-prefix primitives for the credit wire.

use super::CreditProtocolError;

type Result<T> = std::result::Result<T, CreditProtocolError>;

pub(super) fn invalid(message: &str) -> CreditProtocolError {
    CreditProtocolError::Decode(message.into())
}

pub(super) struct Writer {
    bytes: Option<Vec<u8>>,
    len: usize,
}

impl Writer {
    pub(super) fn counting() -> Self {
        Self {
            bytes: None,
            len: 0,
        }
    }

    pub(super) fn allocating(capacity: usize) -> Self {
        Self {
            bytes: Some(Vec::with_capacity(capacity)),
            len: 0,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn finish(self) -> Vec<u8> {
        self.bytes.unwrap_or_default()
    }

    pub(super) fn raw(&mut self, bytes: &[u8]) -> Result<()> {
        self.len = self
            .len
            .checked_add(bytes.len())
            .ok_or_else(|| CreditProtocolError::Encode("credit length overflow".into()))?;
        if let Some(output) = &mut self.bytes {
            output.extend_from_slice(bytes);
        }
        Ok(())
    }

    pub(super) fn u8(&mut self, value: u8) -> Result<()> {
        self.raw(&[value])
    }
    pub(super) fn u16(&mut self, value: u16) -> Result<()> {
        self.raw(&value.to_le_bytes())
    }
    pub(super) fn u32(&mut self, value: u32) -> Result<()> {
        self.raw(&value.to_le_bytes())
    }
    pub(super) fn u64(&mut self, value: u64) -> Result<()> {
        self.raw(&value.to_le_bytes())
    }
    pub(super) fn i64(&mut self, value: i64) -> Result<()> {
        self.raw(&value.to_le_bytes())
    }
    pub(super) fn f64(&mut self, value: f64) -> Result<()> {
        self.u64(value.to_bits())
    }
    pub(super) fn boolean(&mut self, value: bool) -> Result<()> {
        self.u8(u8::from(value))
    }

    pub(super) fn count(&mut self, value: usize) -> Result<()> {
        self.u32(
            u32::try_from(value)
                .map_err(|_| CreditProtocolError::Encode("credit length exceeds u32".into()))?,
        )
    }

    pub(super) fn string(&mut self, value: &str) -> Result<()> {
        self.count(value.len())?;
        self.raw(value.as_bytes())
    }

    pub(super) fn optional<T>(
        &mut self,
        value: Option<T>,
        write: impl FnOnce(&mut Self, T) -> Result<()>,
    ) -> Result<()> {
        self.boolean(value.is_some())?;
        if let Some(value) = value {
            write(self, value)?;
        }
        Ok(())
    }
}

pub(super) struct Reader<'a> {
    remaining: &'a [u8],
}

impl<'a> Reader<'a> {
    pub(super) fn new(bytes: &'a [u8]) -> Self {
        Self { remaining: bytes }
    }
    pub(super) fn remaining(&self) -> usize {
        self.remaining.len()
    }

    pub(super) fn finish(self) -> Result<()> {
        if self.remaining.is_empty() {
            Ok(())
        } else {
            Err(invalid("trailing credit bytes"))
        }
    }

    pub(super) fn raw(&mut self, count: usize) -> Result<&'a [u8]> {
        let (head, tail) = self
            .remaining
            .split_at_checked(count)
            .ok_or_else(|| invalid("truncated credit frame"))?;
        self.remaining = tail;
        Ok(head)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        self.raw(N)?
            .try_into()
            .map_err(|_| invalid("invalid credit scalar width"))
    }

    pub(super) fn u8(&mut self) -> Result<u8> {
        Ok(self.array::<1>()?[0])
    }
    pub(super) fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.array()?))
    }
    pub(super) fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    pub(super) fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }
    pub(super) fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.array()?))
    }
    pub(super) fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }

    pub(super) fn boolean(&mut self) -> Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(invalid("invalid credit boolean or option tag")),
        }
    }

    pub(super) fn count(&mut self, minimum_item_bytes: usize) -> Result<usize> {
        let count = usize::try_from(self.u32()?).map_err(|_| invalid("credit length overflow"))?;
        // Prove the claimed count fits the bounded input before allocating anything.
        if minimum_item_bytes == 0 || count > self.remaining() / minimum_item_bytes {
            return Err(invalid("credit length prefix exceeds remaining bytes"));
        }
        Ok(count)
    }

    pub(super) fn string(&mut self) -> Result<&'a str> {
        let len = self.count(1)?;
        std::str::from_utf8(self.raw(len)?).map_err(|_| invalid("invalid UTF-8 credit identity"))
    }

    pub(super) fn optional<T>(
        &mut self,
        read: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<Option<T>> {
        if self.boolean()? {
            Ok(Some(read(self)?))
        } else {
            Ok(None)
        }
    }
}
