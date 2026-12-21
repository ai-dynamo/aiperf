// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AWS `application/vnd.amazon.eventstream` binary frame codec.
//!
//! Used by the AWS SageMaker Runtime `InvokeEndpointWithResponseStream` API.
//! Each message is a length-prefixed, CRC32-checked binary frame:
//!
//! ```text
//! [4B total length][4B headers length][4B prelude CRC32]
//! [headers][payload]
//! [4B message CRC32]
//! ```
//!
//! This module only encodes/decodes the frame envelope. It has no HTTP or SSE
//! dependency so both the mock server (encoder) and the client transport
//! (decoder) can share it without a `core -> http` dependency.

use bytes::{BufMut, Bytes, BytesMut};

const PRELUDE_LEN: usize = 8;
const CRC_LEN: usize = 4;
/// Minimum frame size: prelude + prelude CRC + message CRC, zero headers/payload.
const MIN_FRAME_LEN: usize = PRELUDE_LEN + CRC_LEN + CRC_LEN;
const MAX_EVENTSTREAM_PAYLOAD_LEN: usize = 24 * 1024 * 1024;
const MAX_EVENTSTREAM_HEADERS_LEN: usize = 128 * 1024;
/// AIPerf's bounded retained-frame limit, sized to accept every AWS EventStream
/// service maximum: 24 MiB payload, 128 KiB encoded headers, and the envelope.
pub const MAX_EVENTSTREAM_FRAME_LEN: usize =
    MAX_EVENTSTREAM_PAYLOAD_LEN + MAX_EVENTSTREAM_HEADERS_LEN + MIN_FRAME_LEN;

/// A single AWS eventstream message: raw header bytes plus payload.
///
/// `headers` stays the encoded block so the mock-server encoder round-trips
/// it; readers decompose it with [`EventStreamMessage::decode_headers`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EventStreamMessage {
    /// Encoded header block bytes; decode with
    /// [`EventStreamMessage::decode_headers`].
    pub headers: Bytes,
    pub payload: Bytes,
}

/// A decoded eventstream header value (botocore `_HEADER_TYPE_MAP` types).
#[derive(Debug, Clone, PartialEq)]
pub enum EventStreamHeaderValue {
    /// Boolean true/false (types 0/1, no payload bytes).
    Bool(bool),
    /// Signed byte (type 2).
    Byte(i8),
    /// Big-endian i16 (type 3).
    Short(i16),
    /// Big-endian i32 (type 4).
    Int(i32),
    /// Big-endian i64 (type 5).
    Long(i64),
    /// Raw bytes (type 6).
    Bytes(Bytes),
    /// UTF-8 string (type 7) — the only type the SageMaker reader consults.
    String(String),
    /// Milliseconds since the epoch, big-endian i64 (type 8).
    TimestampMs(i64),
    /// 16-byte UUID (type 9).
    Uuid([u8; 16]),
}

impl EventStreamHeaderValue {
    /// The string payload when the value is one.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value),
            _ => None,
        }
    }
}

impl EventStreamMessage {
    /// Decompose the header block into ordered name/value pairs, honoring
    /// botocore's `EventStreamHeaderParser` failure classes
    /// (`DuplicateHeader` for a repeated name).
    pub fn decode_headers(
        &self,
    ) -> Result<Vec<(String, EventStreamHeaderValue)>, EventStreamDecodeError> {
        decode_headers(&self.headers)
    }
}

impl EventStreamMessage {
    /// A `PayloadPart` event message with the standard SageMaker header triad.
    ///
    /// `payload` is the raw inner chat-completion-chunk JSON bytes. The AWS
    /// eventstream `PayloadPart` shape's `Bytes` member carries the
    /// `eventpayload` trait, so the frame payload IS the blob directly — no
    /// base64/JSON envelope wraps it (confirmed against `boto3`'s
    /// `sagemaker-runtime` client, which reads `event["PayloadPart"]["Bytes"]`
    /// as the raw frame payload bytes with no further JSON decoding).
    pub fn payload_part(payload: impl Into<Bytes>) -> Self {
        Self {
            headers: encode_headers(&[
                (":event-type", "PayloadPart"),
                (":content-type", "application/octet-stream"),
                (":message-type", "event"),
            ]),
            payload: payload.into(),
        }
    }

    /// An `exception` message: the SageMaker Runtime mid-stream failure
    /// frame (`:exception-type` and `:error-message` string headers, empty
    /// payload). Test tooling for the reader's error path; the mock server's
    /// fault route emits it.
    pub fn exception(exception_type: impl AsRef<str>, message: impl AsRef<str>) -> Self {
        Self {
            headers: encode_headers(&[
                (":message-type", "exception"),
                (":exception-type", exception_type.as_ref()),
                (":error-message", message.as_ref()),
            ]),
            payload: Bytes::new(),
        }
    }

    /// Encode this message into its wire framing.
    pub fn encode(&self) -> Result<Bytes, EventStreamEncodeError> {
        let headers_len = u32::try_from(self.headers.len())
            .map_err(|_| EventStreamEncodeError("headers length does not fit u32".to_string()))?;
        let total_len = frame_len(self.headers.len(), self.payload.len())?;
        let total_len_u32 = u32::try_from(total_len)
            .map_err(|_| EventStreamEncodeError("frame length does not fit u32".to_string()))?;

        let mut prelude = BytesMut::with_capacity(PRELUDE_LEN);
        prelude.put_u32(total_len_u32);
        prelude.put_u32(headers_len);
        let prelude_crc = crc32fast::hash(&prelude);

        let mut out = BytesMut::with_capacity(total_len);
        out.extend_from_slice(&prelude);
        out.put_u32(prelude_crc);
        out.extend_from_slice(&self.headers);
        out.extend_from_slice(&self.payload);
        let message_crc = crc32fast::hash(&out);
        out.put_u32(message_crc);
        Ok(out.freeze())
    }
}

/// Encode a fixed set of AWS eventstream string headers.
///
/// Each header is `[1B name len][name][1B type=7 (string)][2B value
/// len][value]`, matching the wire format AWS SDKs emit for string header
/// values.
fn encode_headers(headers: &[(&str, &str)]) -> Bytes {
    let mut out = BytesMut::new();
    for (name, value) in headers {
        out.put_u8(name.len() as u8);
        out.extend_from_slice(name.as_bytes());
        out.put_u8(7); // header value type: string
        out.put_u16(value.len() as u16);
        out.extend_from_slice(value.as_bytes());
    }
    out.freeze()
}

/// botocore's eventstream parser failure classes (botocore 1.40.61).
/// The AWS reader surfaces this as the error's `type` so
/// the error table groups framing failures the way the oracle does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventStreamErrorClass {
    /// Prelude or message CRC mismatch.
    ChecksumMismatch,
    /// Headers block longer than 128 KiB.
    InvalidHeadersLength,
    /// Payload longer than 24 MiB.
    InvalidPayloadLength,
    /// A header name appeared twice in one frame.
    DuplicateHeader,
    /// Any other framing failure (botocore `ParserError`).
    ParserError,
}

impl EventStreamErrorClass {
    /// The botocore exception class name.
    pub fn class_name(self) -> &'static str {
        match self {
            Self::ChecksumMismatch => "ChecksumMismatch",
            Self::InvalidHeadersLength => "InvalidHeadersLength",
            Self::InvalidPayloadLength => "InvalidPayloadLength",
            Self::DuplicateHeader => "DuplicateHeader",
            Self::ParserError => "ParserError",
        }
    }
}

/// Decode error for a malformed eventstream frame: the botocore failure class
/// plus its exact exception text (botocore 1.40.61).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{detail}")]
pub struct EventStreamDecodeError {
    /// The botocore exception class this failure corresponds to.
    pub class: EventStreamErrorClass,
    /// The botocore exception's message text.
    pub detail: String,
}

impl EventStreamDecodeError {
    fn class(class: EventStreamErrorClass, detail: impl Into<String>) -> Self {
        Self {
            class,
            detail: detail.into(),
        }
    }

    fn checksum_mismatch(expected: u32, calculated: u32) -> Self {
        // botocore ChecksumMismatch.__init__ text.
        Self::class(
            EventStreamErrorClass::ChecksumMismatch,
            format!("Checksum mismatch: expected 0x{expected:08x}, calculated 0x{calculated:08x}"),
        )
    }
}

/// Decode one frame's header block into ordered name/value pairs.
///
/// Each header is `[1B name len][name UTF-8][1B type][value]`. botocore's
/// parser (`EventStreamHeaderParser.parse`) reads to exhaustion; a truncated
/// or unknown-typed value is a `ParserError` here (botocore would surface its
/// own `struct.error`/`KeyError` implementation errors, which have no
/// contract meaning).
fn decode_headers(
    mut data: &[u8],
) -> Result<Vec<(String, EventStreamHeaderValue)>, EventStreamDecodeError> {
    fn parser_error(detail: impl Into<String>) -> EventStreamDecodeError {
        EventStreamDecodeError::class(EventStreamErrorClass::ParserError, detail)
    }
    /// `take` for a fixed-width field, as an array.
    fn take_array<const N: usize>(
        data: &mut &[u8],
        what: &str,
    ) -> Result<[u8; N], EventStreamDecodeError> {
        take(data, N, what)?
            .first_chunk::<N>()
            .copied()
            .ok_or_else(|| parser_error(format!("truncated eventstream header {what}")))
    }
    fn take<'a>(
        data: &mut &'a [u8],
        count: usize,
        what: &str,
    ) -> Result<&'a [u8], EventStreamDecodeError> {
        if data.len() < count {
            return Err(parser_error(format!(
                "truncated eventstream header: needed {count} byte(s) for {what}, {} remain",
                data.len()
            )));
        }
        let (head, tail) = data.split_at(count);
        *data = tail;
        Ok(head)
    }

    let mut headers = Vec::new();
    while !data.is_empty() {
        let name_len = take(&mut data, 1, "header name length")?[0] as usize;
        let name_bytes = take(&mut data, name_len, "header name")?;
        let name = std::str::from_utf8(name_bytes)
            .map_err(|_| parser_error("eventstream header name is not valid UTF-8"))?
            .to_owned();
        let value_type = take(&mut data, 1, "header value type")?[0];
        let value = match value_type {
            0 => EventStreamHeaderValue::Bool(true),
            1 => EventStreamHeaderValue::Bool(false),
            2 => EventStreamHeaderValue::Byte(take(&mut data, 1, "byte value")?[0] as i8),
            3 => EventStreamHeaderValue::Short(i16::from_be_bytes(take_array::<2>(
                &mut data,
                "short value",
            )?)),
            4 => EventStreamHeaderValue::Int(i32::from_be_bytes(take_array::<4>(
                &mut data,
                "int value",
            )?)),
            5 => EventStreamHeaderValue::Long(i64::from_be_bytes(take_array::<8>(
                &mut data,
                "long value",
            )?)),
            6 => {
                let len = u16::from_be_bytes(take_array::<2>(&mut data, "bytes length")?) as usize;
                EventStreamHeaderValue::Bytes(Bytes::copy_from_slice(take(
                    &mut data,
                    len,
                    "bytes value",
                )?))
            }
            7 => {
                let len = u16::from_be_bytes(take_array::<2>(&mut data, "string length")?) as usize;
                let text = take(&mut data, len, "string value")?;
                EventStreamHeaderValue::String(
                    std::str::from_utf8(text)
                        .map_err(|_| {
                            parser_error("eventstream header string value is not valid UTF-8")
                        })?
                        .to_owned(),
                )
            }
            8 => EventStreamHeaderValue::TimestampMs(i64::from_be_bytes(take_array::<8>(
                &mut data,
                "timestamp value",
            )?)),
            9 => EventStreamHeaderValue::Uuid(take_array::<16>(&mut data, "uuid value")?),
            other => {
                return Err(parser_error(format!(
                    "unknown eventstream header value type {other}"
                )));
            }
        };
        if headers.iter().any(|(existing, _)| existing == &name) {
            // botocore DuplicateHeader.__init__ text.
            return Err(EventStreamDecodeError::class(
                EventStreamErrorClass::DuplicateHeader,
                format!("Duplicate header present: \"{name}\""),
            ));
        }
        headers.push((name, value));
    }
    Ok(headers)
}

/// Encode error for an EventStream message that exceeds AIPerf's retained-frame limit.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("eventstream encode error: {0}")]
pub struct EventStreamEncodeError(pub String);

/// Incremental decoder: buffers arbitrary byte chunks and yields complete,
/// CRC-verified messages as they become available.
#[derive(Debug, Default)]
pub struct EventStreamDecoder {
    buf: BytesMut,
    frame_len: Option<usize>,
    ready: Vec<EventStreamMessage>,
}

impl EventStreamDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed a chunk of bytes from the wire.
    pub fn push(&mut self, mut chunk: &[u8]) -> Result<(), EventStreamDecodeError> {
        loop {
            if self.frame_len.is_none() {
                let prelude_len = PRELUDE_LEN + CRC_LEN;
                let copied = (prelude_len - self.buf.len()).min(chunk.len());
                self.buf.extend_from_slice(&chunk[..copied]);
                chunk = &chunk[copied..];
                if self.buf.len() < prelude_len {
                    return Ok(());
                }

                let mut prelude = [0; PRELUDE_LEN + CRC_LEN];
                prelude.copy_from_slice(&self.buf[..prelude_len]);
                self.frame_len = Some(validate_prelude(prelude)?.0);
            }

            let Some(frame_len) = self.frame_len else {
                continue;
            };
            let copied = (frame_len - self.buf.len()).min(chunk.len());
            self.buf.extend_from_slice(&chunk[..copied]);
            chunk = &chunk[copied..];
            if self.buf.len() < frame_len {
                return Ok(());
            }

            self.ready
                .push(decode_complete_frame(&mut self.buf, frame_len)?);
            self.frame_len = None;
            if chunk.is_empty() {
                return Ok(());
            }
        }
    }

    /// Decode as many complete messages as are currently buffered.
    pub fn drain_messages(&mut self) -> Result<Vec<EventStreamMessage>, EventStreamDecodeError> {
        Ok(std::mem::take(&mut self.ready))
    }

    /// True if unconsumed trailing bytes remain (a truncated final frame).
    pub fn has_trailing_bytes(&self) -> bool {
        !self.buf.is_empty()
    }

    /// Bytes received but not yet decoded into a complete frame — the
    /// oracle's truncation count (`bytes_received - bytes_decoded`).
    pub fn buffered_len(&self) -> usize {
        self.buf.len()
    }
}

fn frame_len(headers_len: usize, payload_len: usize) -> Result<usize, EventStreamEncodeError> {
    let total_len = MIN_FRAME_LEN
        .checked_add(headers_len)
        .and_then(|len| len.checked_add(payload_len))
        .ok_or_else(|| EventStreamEncodeError("frame length overflow".to_string()))?;
    if total_len > MAX_EVENTSTREAM_FRAME_LEN {
        return Err(EventStreamEncodeError(format!(
            "frame total length {total_len} exceeds AIPerf's retained-frame limit"
        )));
    }
    Ok(total_len)
}

fn validate_prelude(
    prelude: [u8; PRELUDE_LEN + CRC_LEN],
) -> Result<(usize, usize), EventStreamDecodeError> {
    let total_len = u32::from_be_bytes([prelude[0], prelude[1], prelude[2], prelude[3]]) as usize;
    let headers_len = u32::from_be_bytes([prelude[4], prelude[5], prelude[6], prelude[7]]) as usize;
    let prelude_crc = u32::from_be_bytes([prelude[8], prelude[9], prelude[10], prelude[11]]);
    if total_len < MIN_FRAME_LEN {
        // Below the envelope minimum the frame cannot carry both CRCs; a
        // native-only guard (botocore has no equivalent case), classed as a
        // parse failure.
        return Err(EventStreamDecodeError::class(
            EventStreamErrorClass::ParserError,
            format!("frame total length {total_len} is smaller than the minimum frame size"),
        ));
    }
    // botocore checks the prelude CRC before the length bounds
    // (`EventStreamBuffer._parse_prelude`), so a corrupted prelude reports
    // ChecksumMismatch even when its length fields are also out of range.
    if prelude_crc != crc32fast::hash(&prelude[..PRELUDE_LEN]) {
        return Err(EventStreamDecodeError::checksum_mismatch(
            prelude_crc,
            crc32fast::hash(&prelude[..PRELUDE_LEN]),
        ));
    }
    if headers_len > MAX_EVENTSTREAM_HEADERS_LEN {
        return Err(EventStreamDecodeError::class(
            EventStreamErrorClass::InvalidHeadersLength,
            // botocore InvalidHeadersLength.__init__ text.
            format!(
                "Header length of {headers_len} exceeded the maximum of {MAX_EVENTSTREAM_HEADERS_LEN}"
            ),
        ));
    }
    let payload_end = total_len - CRC_LEN;
    let headers_end = (PRELUDE_LEN + CRC_LEN)
        .checked_add(headers_len)
        .ok_or_else(|| {
            EventStreamDecodeError::class(
                EventStreamErrorClass::ParserError,
                "headers length exceeds frame bounds",
            )
        })?;
    if headers_end > payload_end {
        return Err(EventStreamDecodeError::class(
            EventStreamErrorClass::ParserError,
            "headers length exceeds frame bounds",
        ));
    }
    // botocore MessagePrelude.payload_length = total - headers - 16.
    let payload_len = payload_end - headers_end;
    if payload_len > MAX_EVENTSTREAM_PAYLOAD_LEN {
        return Err(EventStreamDecodeError::class(
            EventStreamErrorClass::InvalidPayloadLength,
            // botocore InvalidPayloadLength.__init__ text.
            format!(
                "Payload length of {payload_len} exceeded the maximum of {MAX_EVENTSTREAM_PAYLOAD_LEN}"
            ),
        ));
    }
    Ok((total_len, headers_len))
}

fn decode_complete_frame(
    buf: &mut BytesMut,
    total_len: usize,
) -> Result<EventStreamMessage, EventStreamDecodeError> {
    let payload_end = total_len - CRC_LEN;
    let message_crc = u32::from_be_bytes([
        buf[payload_end],
        buf[payload_end + 1],
        buf[payload_end + 2],
        buf[payload_end + 3],
    ]);
    // CRC32 seeds chain, so hashing prelude ++ crc ++ headers ++ payload here
    // equals botocore's crc32(data[8..payload_end], seed=prelude_crc).
    let computed = crc32fast::hash(&buf[..payload_end]);
    if message_crc != computed {
        return Err(EventStreamDecodeError::checksum_mismatch(
            message_crc,
            computed,
        ));
    }
    let headers_len = u32::from_be_bytes([buf[4], buf[5], buf[6], buf[7]]) as usize;
    let headers_start = PRELUDE_LEN + CRC_LEN;
    let payload_start = headers_start + headers_len;
    let mut frame = buf.split_to(total_len);
    let headers = frame
        .split_to(payload_start)
        .split_off(headers_start)
        .freeze();
    frame.truncate(payload_end - payload_start);
    Ok(EventStreamMessage {
        headers,
        payload: frame.freeze(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prelude(total_len: u32, headers_len: u32) -> BytesMut {
        let mut bytes = BytesMut::with_capacity(PRELUDE_LEN + CRC_LEN);
        bytes.put_u32(total_len);
        bytes.put_u32(headers_len);
        bytes.put_u32(crc32fast::hash(&bytes));
        bytes
    }

    /// `crc32fast::hash` must agree with an independent bit-at-a-time
    /// reference, including the empty input and the standard check vector.
    #[test]
    fn crc32_matches_the_bit_at_a_time_reference() {
        fn reference(bytes: &[u8]) -> u32 {
            const POLY: u32 = 0xEDB88320;
            let mut crc = 0xFFFF_FFFFu32;
            for &byte in bytes {
                crc ^= byte as u32;
                for _ in 0..8 {
                    crc = if crc & 1 != 0 {
                        (crc >> 1) ^ POLY
                    } else {
                        crc >> 1
                    };
                }
            }
            !crc
        }

        // The standard CRC-32/ISO-HDLC check value.
        assert_eq!(crc32fast::hash(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32fast::hash(b""), 0);
        for len in [0usize, 1, 2, 3, 7, 8, 31, 64, 255, 256, 257, 4096] {
            let corpus: Vec<u8> = (0..len).map(|index| (index * 31 + 7) as u8).collect();
            assert_eq!(crc32fast::hash(&corpus), reference(&corpus), "len {len}");
        }
        let all_bytes: Vec<u8> = (0..=255u8).collect();
        assert_eq!(crc32fast::hash(&all_bytes), reference(&all_bytes));
        assert_eq!(crc32fast::hash(&[0xFF; 1024]), reference(&[0xFF; 1024]));
    }

    fn assert_rejects_prelude_without_retaining_payload(prelude: BytesMut) {
        let mut chunk = prelude;
        chunk.extend_from_slice(&[0xA5; 4_096]);
        let mut decoder = EventStreamDecoder::new();
        assert!(decoder.push(&chunk).is_err());
        assert!(decoder.buffered_len() <= PRELUDE_LEN + CRC_LEN);
    }

    #[test]
    fn rejects_total_length_smaller_than_minimum_before_retaining_payload() {
        assert_rejects_prelude_without_retaining_payload(prelude((MIN_FRAME_LEN - 1) as u32, 0));
    }

    #[test]
    fn rejects_headers_outside_frame_before_retaining_payload() {
        assert_rejects_prelude_without_retaining_payload(prelude(MIN_FRAME_LEN as u32, 1));
    }

    #[test]
    fn rejects_bad_prelude_crc_before_retaining_payload() {
        let mut invalid = prelude(MIN_FRAME_LEN as u32, 0);
        invalid[PRELUDE_LEN + CRC_LEN - 1] ^= 0xFF;
        assert_rejects_prelude_without_retaining_payload(invalid);
    }

    #[test]
    fn rejects_oversized_frame_before_retaining_payload() {
        assert_rejects_prelude_without_retaining_payload(prelude(
            MAX_EVENTSTREAM_FRAME_LEN as u32 + 1,
            0,
        ));
    }

    #[test]
    fn round_trips_minimum_legal_frame() {
        let message = EventStreamMessage {
            headers: Bytes::new(),
            payload: Bytes::new(),
        };
        let mut decoder = EventStreamDecoder::new();
        decoder
            .push(&message.encode().expect("minimum frame encodes"))
            .expect("minimum frame is accepted");
        assert_eq!(decoder.drain_messages().expect("decodes"), vec![message]);
    }

    #[test]
    fn round_trips_maximum_protocol_payload_and_headers() {
        let message = EventStreamMessage {
            headers: Bytes::from(vec![b'h'; MAX_EVENTSTREAM_HEADERS_LEN]),
            payload: Bytes::from(vec![b'p'; MAX_EVENTSTREAM_PAYLOAD_LEN]),
        };
        let encoded = message.encode().expect("protocol maximum is accepted");
        assert_eq!(encoded.len(), MAX_EVENTSTREAM_FRAME_LEN);

        let mut decoder = EventStreamDecoder::new();
        decoder.push(&encoded).expect("frame is accepted");
        assert_eq!(decoder.drain_messages().expect("decodes"), vec![message]);
    }

    #[test]
    fn rejects_encoding_larger_than_retention_limit() {
        let message = EventStreamMessage {
            headers: Bytes::from(vec![b'h'; MAX_EVENTSTREAM_HEADERS_LEN + 1]),
            payload: Bytes::from(vec![b'p'; MAX_EVENTSTREAM_PAYLOAD_LEN]),
        };

        assert!(message.encode().is_err());
    }

    #[test]
    fn round_trips_single_message() {
        let message = EventStreamMessage::payload_part(Bytes::from_static(b"hello world"));
        let encoded = message.encode().expect("frame encodes");

        let mut decoder = EventStreamDecoder::new();
        decoder.push(&encoded).expect("frame is accepted");
        let decoded = decoder.drain_messages().expect("decode succeeds");

        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0].payload, Bytes::from_static(b"hello world"));
        assert_eq!(decoded[0].headers, message.headers);
        assert!(!decoder.has_trailing_bytes());
    }

    #[test]
    fn decodes_multiple_messages_split_across_chunks() {
        let m1 = EventStreamMessage::payload_part(Bytes::from_static(b"chunk-1"));
        let m2 = EventStreamMessage::payload_part(Bytes::from_static(b"chunk-2"));
        let mut wire = BytesMut::new();
        wire.extend_from_slice(&m1.encode().expect("first frame encodes"));
        wire.extend_from_slice(&m2.encode().expect("second frame encodes"));
        let wire = wire.freeze();

        // Feed byte-by-byte to exercise partial-frame buffering.
        let mut decoder = EventStreamDecoder::new();
        let mut all = Vec::new();
        for byte in wire.iter() {
            decoder.push(&[*byte]).expect("chunk is accepted");
            all.extend(decoder.drain_messages().unwrap());
        }

        assert_eq!(all.len(), 2);
        assert_eq!(all[0].payload, Bytes::from_static(b"chunk-1"));
        assert_eq!(all[1].payload, Bytes::from_static(b"chunk-2"));
        assert!(!decoder.has_trailing_bytes());
    }

    #[test]
    fn rejects_corrupted_prelude_crc() {
        let message = EventStreamMessage::payload_part(Bytes::from_static(b"x"));
        let encoded = message.encode().expect("frame encodes");
        let mut encoded = BytesMut::from(&encoded[..]);
        encoded[11] ^= 0xFF; // flip a byte inside the prelude CRC field

        let mut decoder = EventStreamDecoder::new();
        let err = decoder.push(&encoded).unwrap_err();
        assert_eq!(err.class, EventStreamErrorClass::ChecksumMismatch);
        assert!(
            err.detail.starts_with("Checksum mismatch: expected 0x"),
            "botocore's text: {err}"
        );
    }

    #[test]
    fn rejects_corrupted_message_crc() {
        let message = EventStreamMessage::payload_part(Bytes::from_static(b"x"));
        let encoded = message.encode().expect("frame encodes");
        let mut encoded = BytesMut::from(&encoded[..]);
        let last = encoded.len() - 1;
        encoded[last] ^= 0xFF;

        let mut decoder = EventStreamDecoder::new();
        let err = decoder.push(&encoded).unwrap_err();
        assert_eq!(err.class, EventStreamErrorClass::ChecksumMismatch);
        assert!(
            err.detail.starts_with("Checksum mismatch: expected 0x"),
            "botocore's text: {err}"
        );
    }

    #[test]
    fn header_decode_round_trips_the_standard_triad() {
        let message = EventStreamMessage::payload_part(Bytes::from_static(b"{}"));
        let headers = message.decode_headers().expect("triad decodes");
        let names: Vec<&str> = headers.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(names, [":event-type", ":content-type", ":message-type"]);
        assert_eq!(
            headers[0].1.as_str(),
            Some("PayloadPart"),
            "event-type is the PayloadPart string"
        );
    }

    #[test]
    fn header_decode_rejects_duplicate_names_with_botocores_text() {
        let mut message = EventStreamMessage::payload_part(Bytes::from_static(b"{}"));
        let mut headers = BytesMut::from(&message.headers[..]);
        headers.extend_from_slice(&message.headers[..]);
        message.headers = headers.freeze();
        let err = message.decode_headers().unwrap_err();
        assert_eq!(err.class, EventStreamErrorClass::DuplicateHeader);
        assert_eq!(err.detail, "Duplicate header present: \":event-type\"");
    }

    #[test]
    fn header_decode_rejects_unknown_value_types() {
        let mut headers = BytesMut::new();
        headers.put_u8(4);
        headers.extend_from_slice(b":bad");
        headers.put_u8(42); // not a botocore header value type
        let err = decode_headers(&headers).unwrap_err();
        assert_eq!(err.class, EventStreamErrorClass::ParserError);
        assert!(err.detail.contains("42"), "names the type byte: {err}");
    }

    #[test]
    fn oversized_payload_reports_botocores_invalid_payload_length() {
        let total = (MAX_EVENTSTREAM_PAYLOAD_LEN + MIN_FRAME_LEN + 1) as u32;
        let mut decoder = EventStreamDecoder::new();
        let err = decoder.push(&prelude(total, 0)).unwrap_err();
        assert_eq!(err.class, EventStreamErrorClass::InvalidPayloadLength);
        assert_eq!(
            err.detail,
            format!(
                "Payload length of {} exceeded the maximum of {MAX_EVENTSTREAM_PAYLOAD_LEN}",
                MAX_EVENTSTREAM_PAYLOAD_LEN + 1
            )
        );
    }
}
