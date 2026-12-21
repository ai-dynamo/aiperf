// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Route-specific timestamp conversion over original custody.

pub(crate) mod copy;

#[cfg(unix)]
use super::{ArtifactMtime, ArtifactPayload};
use std::io::{self, BufReader, Read};

/// An original timestamp converted for a 64-bit POSIX timespec.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Timestamp {
    pub seconds: i64,
    pub nanoseconds: u32,
}

/// Conversion failure, distinct from a field that was never captured.
#[derive(Debug)]
pub(crate) enum TimestampError {
    #[cfg(unix)]
    Unavailable,
    InvalidHeader,
    InvalidCopy,
    NotANumber,
    Overflow,
    Read(io::Error),
}
impl std::fmt::Display for TimestampError {
    fn fmt(&self, output: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        output.write_str(match self {
            #[cfg(unix)]
            Self::Unavailable => "original artifact timestamp unavailable",
            Self::InvalidHeader => "invalid original artifact timestamp header",
            Self::InvalidCopy => "invalid COPY artifact timestamp field",
            Self::NotANumber => "artifact timestamp is NaN",
            Self::Overflow => "artifact timestamp exceeds time_t range",
            Self::Read(_) => "artifact timestamp custody read failed",
        })
    }
}
impl std::error::Error for TimestampError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Read(error) => Some(error),
            _ => None,
        }
    }
}
impl From<io::Error> for TimestampError {
    fn from(value: io::Error) -> Self {
        Self::Read(value)
    }
}

#[cfg(unix)]
pub(crate) fn is_conversion_failure(error: &io::Error) -> bool {
    error
        .get_ref()
        .and_then(|error| error.downcast_ref::<TimestampError>())
        .is_some_and(|error| {
            matches!(
                error,
                TimestampError::NotANumber | TimestampError::Overflow | TimestampError::InvalidCopy
            )
        })
}

#[cfg(unix)]
impl ArtifactPayload {
    pub(crate) fn data_timestamp(&self, ordinal: usize) -> Result<Timestamp, TimestampError> {
        match self.member(ordinal).and_then(|member| member.mtime) {
            Some(ArtifactMtime::Header { bytes }) => header_timestamp(bytes),
            Some(ArtifactMtime::Pax { .. }) => {
                let reader = self
                    .mtime_reader(ordinal)?
                    .ok_or(TimestampError::Unavailable)?;
                float_timestamp(pax_float(reader)?)
            }
            None => Err(TimestampError::Unavailable),
        }
    }
}

fn header_timestamp(bytes: [u8; 12]) -> Result<Timestamp, TimestampError> {
    // tarfile.nti recognizes only these two GNU marker bytes, not arbitrary
    // integers with their high bit set. Its remaining eleven bytes are exact.
    let seconds = if matches!(bytes[0], 0x80 | 0xff) {
        let unsigned = bytes[1..]
            .iter()
            .fold(0i128, |value, byte| (value << 8) + i128::from(*byte));
        if bytes[0] == 0xff {
            unsigned - (1i128 << 88)
        } else {
            unsigned
        }
    } else {
        let end = bytes
            .iter()
            .position(|byte| *byte == 0)
            .unwrap_or(bytes.len());
        let text = std::str::from_utf8(&bytes[..end]).map_err(|_| TimestampError::InvalidHeader)?;
        if !text.is_ascii() {
            return Err(TimestampError::InvalidHeader);
        }
        let text = text.trim_matches(|character: char| {
            character.is_ascii_whitespace() || ('\u{1c}'..='\u{1f}').contains(&character)
        });
        if text.is_empty() {
            return Ok(Timestamp {
                seconds: 0,
                nanoseconds: 0,
            });
        }
        let (negative, text) = match text.as_bytes()[0] {
            b'-' => (true, &text[1..]),
            b'+' => (false, &text[1..]),
            _ => (false, text),
        };
        let prefix = text.starts_with("0o") || text.starts_with("0O");
        let text = if prefix { &text[2..] } else { text };
        let mut digits = 0;
        let mut value = 0i128;
        let mut previous = prefix;
        for (index, byte) in text.bytes().enumerate() {
            if byte == b'_'
                && previous
                && text
                    .as_bytes()
                    .get(index + 1)
                    .is_some_and(|next| (b'0'..=b'7').contains(next))
            {
                previous = false;
            } else if (b'0'..=b'7').contains(&byte) {
                value = value * 8 + i128::from(byte - b'0');
                digits += 1;
                previous = true;
            } else {
                return Err(TimestampError::InvalidHeader);
            }
        }
        if digits == 0 {
            return Err(TimestampError::InvalidHeader);
        }
        if negative { -value } else { value }
    };
    Ok(Timestamp {
        seconds: i64::try_from(seconds).map_err(|_| TimestampError::Overflow)?,
        nanoseconds: 0,
    })
}

fn float_timestamp(value: f64) -> Result<Timestamp, TimestampError> {
    if value.is_nan() {
        return Err(TimestampError::NotANumber);
    }
    // CPython pytime_double_to_denominator: modf, multiply, floor, normalize,
    // then guard the time_t conversion with an exclusive positive upper bound.
    let mut seconds = value.trunc();
    let mut nanos = ((value - seconds) * 1_000_000_000.0).floor();
    if nanos >= 1_000_000_000.0 {
        nanos -= 1_000_000_000.0;
        seconds += 1.0;
    } else if nanos < 0.0 {
        nanos += 1_000_000_000.0;
        seconds -= 1.0;
    }
    if !(-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0).contains(&seconds) {
        return Err(TimestampError::Overflow);
    }
    Ok(Timestamp {
        seconds: seconds as i64,
        nanoseconds: nanos as u32,
    })
}

// A binary64 rounding midpoint is an odd integer <2^54 times 2^e, e>=-1075.
// Its terminating decimal has fewer than 770 significant digits, since
// 2^54*5^1075 <10^769; the overflow midpoint has at most309. A shared1100-digit
// prefix cell therefore contains no midpoint in its interior. A discarded
// nonzero tail moves strictly above its lower boundary; appending1 (not carrying
// into the prefix) preserves that fact. This bounds retained precision, NOT
// accepted field length. All input digits still participate in syntax/exponents.
const SIGNIFICANT: usize = 1100;
const EXPONENT_BOUND: i128 = i128::MAX / 4;

fn pax_float(reader: impl Read) -> io::Result<f64> {
    let mut input = Characters::new(reader);
    input.spaces()?;
    let negative = match input.peek()? {
        Some(b'-') => {
            input.next()?;
            true
        }
        Some(b'+') => {
            input.next()?;
            false
        }
        _ => false,
    };
    if input
        .peek()?
        .is_some_and(|byte| matches!(byte.to_ascii_lowercase(), b'i' | b'n'))
    {
        let mut word = [0; 8];
        let mut count = 0;
        while let Some(byte) = input.peek()? {
            if !byte.is_ascii_alphabetic() || count == word.len() {
                break;
            }
            word[count] = byte.to_ascii_lowercase();
            count += 1;
            input.next()?;
        }
        input.spaces()?;
        if input.peek()?.is_some() {
            return Ok(0.0);
        }
        let value = match &word[..count] {
            b"inf" | b"infinity" => f64::INFINITY,
            b"nan" => f64::NAN,
            _ => return Ok(0.0),
        };
        return Ok(if negative { -value } else { value });
    }
    let mut digits = [0; SIGNIFICANT + 1];
    let mut kept = 0usize;
    let mut significant = 0i128;
    let mut fractional = 0i128;
    let mut point = false;
    let mut any = false;
    let mut previous = false;
    let mut sticky = false;
    loop {
        match input.peek()? {
            Some(byte @ b'0'..=b'9') => {
                input.next()?;
                any = true;
                previous = true;
                if point {
                    fractional += 1;
                }
                if byte != b'0' || significant != 0 {
                    significant += 1;
                    if kept < SIGNIFICANT {
                        digits[kept] = byte;
                        kept += 1;
                    } else {
                        sticky |= byte != b'0';
                    }
                }
            }
            Some(b'_') if previous => {
                input.next()?;
                if !input.peek()?.is_some_and(|byte| byte.is_ascii_digit()) {
                    return Ok(0.0);
                }
                previous = false;
            }
            Some(b'.') if !point => {
                input.next()?;
                point = true;
                previous = false;
            }
            _ => break,
        }
    }
    if !any {
        return Ok(0.0);
    }
    let mut exponent = 0i128;
    if matches!(input.peek()?, Some(b'e' | b'E')) {
        input.next()?;
        let minus = match input.peek()? {
            Some(b'-') => {
                input.next()?;
                true
            }
            Some(b'+') => {
                input.next()?;
                false
            }
            _ => false,
        };
        let mut exponent_digits = false;
        let mut previous = false;
        loop {
            match input.peek()? {
                Some(byte @ b'0'..=b'9') => {
                    input.next()?;
                    exponent_digits = true;
                    previous = true;
                    exponent = exponent
                        .saturating_mul(10)
                        .saturating_add(i128::from(byte - b'0'))
                        .min(EXPONENT_BOUND);
                }
                Some(b'_') if previous => {
                    input.next()?;
                    if !input.peek()?.is_some_and(|byte| byte.is_ascii_digit()) {
                        return Ok(0.0);
                    }
                    previous = false;
                }
                _ => break,
            }
        }
        if !exponent_digits {
            return Ok(0.0);
        }
        if minus {
            exponent = -exponent;
        }
    }
    input.spaces()?;
    if input.peek()?.is_some() {
        return Ok(0.0);
    }
    let sign = if negative { -1.0 } else { 1.0 };
    if kept == 0 {
        return Ok(0.0_f64.copysign(sign));
    }
    exponent += significant - kept as i128 - fractional;
    if sticky {
        digits[kept] = b'1';
        kept += 1;
        exponent -= 1;
    }
    if exponent > 10_000 {
        return Ok(f64::INFINITY.copysign(sign));
    }
    if exponent < -10_000 {
        return Ok(0.0_f64.copysign(sign));
    }
    let coefficient = std::str::from_utf8(&digits[..kept])
        .map_err(|_| io::Error::other("timestamp precision encoding failed"))?;
    let spelling = format!(
        "{}{coefficient}e{exponent}",
        if negative { "-" } else { "" }
    );
    spelling
        .parse()
        .map_err(|_| io::Error::other("timestamp precision conversion failed"))
}

struct Characters<R> {
    reader: BufReader<R>,
    pending: Option<Option<u8>>,
    until_checkpoint: usize,
}
impl<R: Read> Characters<R> {
    fn new(reader: R) -> Self {
        Self {
            reader: BufReader::new(reader),
            pending: None,
            until_checkpoint: 0,
        }
    }
    fn peek(&mut self) -> io::Result<Option<u8>> {
        if self.pending.is_none() {
            self.pending = Some(self.character()?);
        }
        Ok(self.pending.flatten())
    }
    fn next(&mut self) -> io::Result<Option<u8>> {
        if let Some(value) = self.pending.take() {
            Ok(value)
        } else {
            self.character()
        }
    }
    fn spaces(&mut self) -> io::Result<()> {
        while self
            .peek()?
            .is_some_and(|byte| matches!(byte, b' ' | b'\t'..=b'\r'))
        {
            self.next()?;
        }
        Ok(())
    }
    fn character(&mut self) -> io::Result<Option<u8>> {
        if self.until_checkpoint == 0 {
            crate::runs::trial::artifact::io::checkpoint().map_err(io::Error::other)?;
            self.until_checkpoint = 8192;
        }
        self.until_checkpoint -= 1;
        let mut bytes = [0; 4];
        if self.reader.read(&mut bytes[..1])? == 0 {
            return Ok(None);
        }
        if bytes[0] < 127 {
            return Ok(Some(bytes[0]));
        }
        let width = match bytes[0] {
            0xc2..=0xdf => 2,
            0xe0..=0xef => 3,
            0xf0..=0xf4 => 4,
            _ => return Ok(Some(b'?')),
        };
        match self.reader.read_exact(&mut bytes[1..width]) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(Some(b'?')),
            Err(error) => return Err(error),
        }
        let character = match std::str::from_utf8(&bytes[..width])
            .ok()
            .and_then(|text| text.chars().next())
        {
            Some(character) => character as u32,
            None => return Ok(Some(b'?')),
        };
        if matches!(
            character,
            0x85 | 0xa0 | 0x1680 | 0x2000..=0x200a | 0x2028 | 0x2029 | 0x202f | 0x205f | 0x3000
        ) {
            return Ok(Some(b' '));
        }
        let end = DECIMAL_STARTS.partition_point(|start| *start <= character);
        let digit = end
            .checked_sub(1)
            .map(|index| character - DECIMAL_STARTS[index])
            .filter(|digit| *digit < 10);
        Ok(Some(digit.map_or(b'?', |digit| b'0' + digit as u8)))
    }
}

// CPython3.13.12 unicodedata15.1 decimal-zero code points, independently enumerated
// by the pinned interpreter. Newer Unicode decimal digits must not expand syntax.
const DECIMAL_STARTS: &[u32] = &[
    0x30, 0x660, 0x6f0, 0x7c0, 0x966, 0x9e6, 0xa66, 0xae6, 0xb66, 0xbe6, 0xc66, 0xce6, 0xd66,
    0xde6, 0xe50, 0xed0, 0xf20, 0x1040, 0x1090, 0x17e0, 0x1810, 0x1946, 0x19d0, 0x1a80, 0x1a90,
    0x1b50, 0x1bb0, 0x1c40, 0x1c50, 0xa620, 0xa8d0, 0xa900, 0xa9d0, 0xa9f0, 0xaa50, 0xabf0, 0xff10,
    0x104a0, 0x10d30, 0x11066, 0x110f0, 0x11136, 0x111d0, 0x112f0, 0x11450, 0x114d0, 0x11650,
    0x116c0, 0x11730, 0x118e0, 0x11950, 0x11c50, 0x11d50, 0x11da0, 0x11f50, 0x16a60, 0x16ac0,
    0x16b50, 0x1d7ce, 0x1d7d8, 0x1d7e2, 0x1d7ec, 0x1d7f6, 0x1e140, 0x1e2f0, 0x1e4f0, 0x1e950,
    0x1fbf0,
];

#[cfg(test)]
mod tests;
