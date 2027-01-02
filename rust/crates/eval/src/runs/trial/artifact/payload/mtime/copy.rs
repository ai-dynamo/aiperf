// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Docker 29 go-archive/Go tar timestamp semantics, never Python float rounding.

use super::{Timestamp, TimestampError};
#[cfg(unix)]
use crate::runs::trial::artifact::payload::{ArtifactMtime, ArtifactPayload};
use std::io::{self, BufReader, Read};

const EPOCH: Timestamp = Timestamp {
    seconds: 0,
    nanoseconds: 0,
};

/// go-archive boundTime on a 64-bit timespec: [epoch, UnixNano(i64::MAX)].
pub(crate) fn bounded(time: Timestamp) -> Timestamp {
    if time.seconds < 0
        || time.seconds > 9_223_372_036
        || (time.seconds == 9_223_372_036 && time.nanoseconds > 854_775_807)
    {
        EPOCH
    } else {
        time
    }
}

/// FileInfoHeader truncates before the receiving archive extractor bounds time.
/// This producer step must not be imposed on a generic incoming PAX stream.
pub(crate) fn produced(time: Timestamp) -> Timestamp {
    bounded(Timestamp {
        nanoseconds: 0,
        ..time
    })
}

#[cfg(unix)]
impl ArtifactPayload {
    pub(crate) fn docker_copy_timestamp(
        &self,
        ordinal: usize,
    ) -> Result<Timestamp, TimestampError> {
        let original = match self.member(ordinal).and_then(|member| member.mtime) {
            Some(ArtifactMtime::Header { bytes }) => header(bytes),
            Some(ArtifactMtime::Pax { .. }) => pax(self
                .mtime_reader(ordinal)?
                .ok_or(TimestampError::Unavailable)?),
            None => Err(TimestampError::Unavailable),
        }?;
        Ok(produced(original))
    }
}

fn header(bytes: [u8; 12]) -> Result<Timestamp, TimestampError> {
    let seconds = if bytes[0] & 0x80 != 0 {
        let value = bytes
            .iter()
            .enumerate()
            .fold(0i128, |value, (index, byte)| {
                (value << 8) + i128::from(if index == 0 { byte & 0x7f } else { *byte })
            });
        let signed = if bytes[0] & 0x40 != 0 {
            value - (1i128 << 95)
        } else {
            value
        };
        i64::try_from(signed).map_err(|_| TimestampError::InvalidCopy)?
    } else {
        let start = bytes
            .iter()
            .position(|byte| !matches!(byte, 0 | b' '))
            .unwrap_or(bytes.len());
        let end = bytes
            .iter()
            .rposition(|byte| !matches!(byte, 0 | b' '))
            .map_or(start, |last| last + 1);
        let bytes = &bytes[start..end];
        let bytes = &bytes[..bytes
            .iter()
            .position(|byte| *byte == 0)
            .unwrap_or(bytes.len())];
        let mut value = 0i64;
        for byte in bytes {
            if !(b'0'..=b'7').contains(byte) {
                return Err(TimestampError::InvalidCopy);
            }
            value = value
                .checked_mul(8)
                .and_then(|value| value.checked_add(i64::from(byte - b'0')))
                .ok_or(TimestampError::InvalidCopy)?;
        }
        value
    };
    Ok(Timestamp {
        seconds,
        nanoseconds: 0,
    })
}

fn pax(reader: impl Read) -> Result<Timestamp, TimestampError> {
    let mut bytes = BufReader::new(reader).bytes();
    let mut first = bytes.next().transpose()?;
    let negative = first == Some(b'-');
    if matches!(first, Some(b'-' | b'+')) {
        first = bytes.next().transpose()?;
    }
    let mut seconds = 0u64;
    let mut integer_digits = false;
    let mut fraction = false;
    let mut nanos = 0u32;
    let mut fractional_digits = 0usize;
    let mut count = 0usize;
    while let Some(byte) = first {
        if count.is_multiple_of(8192) {
            crate::runs::trial::artifact::io::checkpoint().map_err(io::Error::other)?;
        }
        count = count.wrapping_add(1);
        if byte == b'.' && !fraction {
            if !integer_digits {
                return Err(TimestampError::InvalidCopy);
            }
            fraction = true;
        } else if byte.is_ascii_digit() {
            if fraction {
                if fractional_digits < 9 {
                    nanos = nanos * 10 + u32::from(byte - b'0');
                    fractional_digits += 1;
                }
            } else {
                integer_digits = true;
                seconds = seconds
                    .checked_mul(10)
                    .and_then(|value| value.checked_add(u64::from(byte - b'0')))
                    .ok_or(TimestampError::InvalidCopy)?;
                if seconds > i64::MAX as u64 + u64::from(negative) {
                    return Err(TimestampError::InvalidCopy);
                }
            }
        } else {
            return Err(TimestampError::InvalidCopy);
        }
        first = bytes.next().transpose()?;
    }
    if !integer_digits {
        return Err(TimestampError::InvalidCopy);
    }
    while fractional_digits < 9 {
        nanos *= 10;
        fractional_digits += 1;
    }
    // Every strictly negative timestamp is clamped to epoch after Go's decimal
    // sign correction. Do not round through f64, even for positive timestamps.
    if negative {
        return Ok(EPOCH);
    }
    Ok(Timestamp {
        seconds: seconds as i64,
        nanoseconds: nanos,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn docker_producer_truncates_before_extractor_bounds_without_changing_incoming_pax() {
        let parsed = pax(b"1700000000.1234567899999".as_slice()).unwrap();
        assert_eq!(bounded(parsed).nanoseconds, 123_456_789);
        assert_eq!(
            produced(parsed),
            Timestamp {
                seconds: 1_700_000_000,
                nanoseconds: 0
            }
        );
        let boundary = Timestamp {
            seconds: 9_223_372_036,
            nanoseconds: 999_999_999,
        };
        assert_eq!(bounded(boundary), EPOCH);
        assert_eq!(
            produced(boundary),
            Timestamp {
                seconds: 9_223_372_036,
                nanoseconds: 0
            }
        );
        assert_eq!(
            produced(Timestamp {
                seconds: -1,
                nanoseconds: 999_999_999
            }),
            EPOCH
        );
    }

    #[test]
    fn source_derived_go_decimal_truncation_and_archive_bounds() {
        for (text, expected) in [
            (
                "1700000000.1234567899999",
                Timestamp {
                    seconds: 1_700_000_000,
                    nanoseconds: 123_456_789,
                },
            ),
            ("-0.000000001", EPOCH),
            ("-1", EPOCH),
            (
                "1.",
                Timestamp {
                    seconds: 1,
                    nanoseconds: 0,
                },
            ),
            (
                "9223372036.854775807",
                Timestamp {
                    seconds: 9_223_372_036,
                    nanoseconds: 854_775_807,
                },
            ),
            ("9223372036.854775808", EPOCH),
            ("9223372037", EPOCH),
        ] {
            // Synthetic incoming PAX exercises the extractor, not FileInfoHeader.
            assert_eq!(bounded(pax(text.as_bytes()).unwrap()), expected, "{text}");
        }
        for text in [
            "nan",
            "inf",
            "1e3",
            " 1",
            "1_0",
            ".1",
            "1.2.3",
            "1.2x",
            "9223372036854775808",
        ] {
            assert!(
                matches!(pax(text.as_bytes()), Err(TimestampError::InvalidCopy)),
                "{text}"
            );
        }
        assert_eq!(bounded(header([0xff; 12]).unwrap()), EPOCH);
        let mut bytes = [0; 12];
        bytes[0] = 0x80;
        bytes[11] = 1;
        assert_eq!(
            header(bytes).unwrap(),
            Timestamp {
                seconds: 1,
                nanoseconds: 0
            }
        );
        bytes[0] = 0x81;
        assert!(matches!(header(bytes), Err(TimestampError::InvalidCopy)));
    }
}
