// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Closed one-shot protocol for the private SciPy QMC numerical kernel.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};

/// Version of the one-shot QMC protocol.
pub const QMC_PROTOCOL_VERSION: u32 = 1;
/// Maximum JSONL frame accepted from the QMC helper.
pub const QMC_MAX_FRAME_BYTES: usize = 1024 * 1024;
/// Maximum number of generated samples accepted by the protocol.
pub const QMC_MAX_SAMPLES: usize = 1_048_576;
/// Maximum dimension accepted by SciPy's Sobol implementation.
pub const QMC_MAX_SOBOL_DIMENSIONS: usize = 21_201;
/// Maximum number of f64 coordinates materialized by one request.
pub const QMC_MAX_COORDINATES: usize = 16_777_216;
/// Maximum dimension accepted by the bounded LHS path.
pub const QMC_MAX_DIMENSIONS: usize = QMC_MAX_COORDINATES;
/// Maximum decimal seed digits allowed by the one-megabyte request frame.
pub const QMC_MAX_SEED_DIGITS: usize = QMC_MAX_FRAME_BYTES - 4096;

/// The sampling kernel delegated to SciPy.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum QmcSampler {
    Sobol,
    LatinHypercube,
}

/// Optional SciPy Latin-hypercube optimization.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum QmcOptimization {
    RandomCd,
    Lloyd,
}

/// Rust-owned request metadata and the complete bounded numerical input.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct QmcRequest {
    pub protocol_version: u32,
    pub op: QmcRequestOp,
    pub request_id: String,
    pub sampler: QmcSampler,
    pub samples: usize,
    pub dimensions: usize,
    /// Canonical nonnegative decimal seed, preserving Python's arbitrary-size integer.
    pub seed: Option<String>,
    pub scramble: bool,
    pub optimization: Option<QmcOptimization>,
}

/// One legal QMC operation.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum QmcRequestOp {
    #[serde(rename = "sample")]
    Sample,
}

/// Helper identity emitted before any coordinate rows.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct QmcReady {
    pub protocol_version: u32,
    pub request_id: String,
    pub build_identity: String,
    pub dependencies: BTreeMap<String, String>,
}

/// One ordered, bounded coordinate chunk.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct QmcRows {
    pub protocol_version: u32,
    pub request_id: String,
    pub offset: usize,
    pub count: usize,
    /// First coordinate in each row.
    pub dimension_offset: usize,
    /// Number of coordinates in each row.
    pub width: usize,
    pub rows: Vec<Vec<f64>>,
}

/// Terminal response carrying the complete row count and digest.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct QmcComplete {
    pub protocol_version: u32,
    pub request_id: String,
    pub count: usize,
    pub digest: String,
    pub mode: QmcGenerationMode,
}

/// How SciPy generated the Sobol sequence.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum QmcGenerationMode {
    RandomBase2,
    Random,
}

/// Bounded helper failure.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct QmcErrorResponse {
    pub protocol_version: u32,
    pub request_id: String,
    pub code: String,
    pub message: String,
}

/// A decoded helper response.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum QmcResponse {
    Ready(QmcReady),
    Rows(QmcRows),
    Complete(QmcComplete),
    Error(QmcErrorResponse),
}

/// Decode and validate one request frame.
#[cfg(any(test, feature = "test-util"))]
pub fn decode_request(line: &[u8]) -> Result<QmcRequest, QmcProtocolError> {
    check_frame(line)?;
    reject_duplicate_json_keys(line)?;
    let request = serde_json::from_slice::<QmcRequest>(line)?;
    validate_request(&request)?;
    Ok(request)
}

/// Validate a request's closed shape and fixed resource bounds.
pub fn validate_request(request: &QmcRequest) -> Result<(), QmcProtocolError> {
    if request.protocol_version != QMC_PROTOCOL_VERSION {
        return Err(QmcProtocolError::UnsupportedVersion(
            request.protocol_version,
        ));
    }
    if request.op != QmcRequestOp::Sample {
        return Err(QmcProtocolError::InvalidRequest(
            "unsupported QMC operation",
        ));
    }
    if request.request_id.is_empty() || request.request_id.len() > 4096 {
        return Err(QmcProtocolError::InvalidRequest(
            "request_id must be a bounded non-empty string",
        ));
    }
    if !(1..=QMC_MAX_SAMPLES).contains(&request.samples) {
        return Err(QmcProtocolError::InvalidRequest(
            "samples is outside the supported bound",
        ));
    }
    let max_dimensions = match request.sampler {
        QmcSampler::Sobol => QMC_MAX_SOBOL_DIMENSIONS,
        QmcSampler::LatinHypercube => QMC_MAX_DIMENSIONS,
    };
    if !(1..=max_dimensions).contains(&request.dimensions) {
        return Err(QmcProtocolError::InvalidRequest(
            "dimensions is outside the supported bound",
        ));
    }
    let coordinates =
        request
            .samples
            .checked_mul(request.dimensions)
            .ok_or(QmcProtocolError::InvalidRequest(
                "QMC coordinate volume overflows",
            ))?;
    if coordinates > QMC_MAX_COORDINATES {
        return Err(QmcProtocolError::InvalidRequest(
            "QMC coordinate volume is outside the supported bound",
        ));
    }
    if let Some(seed) = &request.seed
        && (seed.is_empty()
            || seed.len() > QMC_MAX_SEED_DIGITS
            || !seed.bytes().all(|byte| byte.is_ascii_digit())
            || (seed.len() > 1 && seed.starts_with('0')))
    {
        return Err(QmcProtocolError::InvalidRequest(
            "seed must be canonical nonnegative decimal",
        ));
    }
    match (&request.sampler, &request.optimization) {
        (QmcSampler::Sobol, Some(_)) => Err(QmcProtocolError::InvalidRequest(
            "Sobol does not accept Latin-hypercube optimization",
        )),
        (QmcSampler::LatinHypercube, _) => Ok(()),
        (QmcSampler::Sobol, None) => Ok(()),
    }
}

/// Decode and validate one helper response frame.
pub fn decode_response(line: &[u8]) -> Result<QmcResponse, QmcProtocolError> {
    check_frame(line)?;
    reject_duplicate_json_keys(line)?;
    let response = serde_json::from_slice::<QmcResponse>(line)?;
    validate_response(&response)?;
    Ok(response)
}

/// Validate response-local bounds before state-machine validation.
pub fn validate_response(response: &QmcResponse) -> Result<(), QmcProtocolError> {
    let (version, request_id) = match response {
        QmcResponse::Ready(value) => (value.protocol_version, &value.request_id),
        QmcResponse::Rows(value) => (value.protocol_version, &value.request_id),
        QmcResponse::Complete(value) => (value.protocol_version, &value.request_id),
        QmcResponse::Error(value) => (value.protocol_version, &value.request_id),
    };
    if version != QMC_PROTOCOL_VERSION {
        return Err(QmcProtocolError::UnsupportedVersion(version));
    }
    if request_id.is_empty() || request_id.len() > 4096 {
        return Err(QmcProtocolError::InvalidResponse(
            "response request_id must be a bounded non-empty string",
        ));
    }
    match response {
        QmcResponse::Ready(value) => {
            if value.build_identity.is_empty() || value.build_identity.len() > 4096 {
                return Err(QmcProtocolError::InvalidResponse(
                    "build_identity must be a bounded non-empty string",
                ));
            }
            if value.dependencies.len() > 32
                || value.dependencies.iter().any(|(key, value)| {
                    key.is_empty() || key.len() > 256 || value.is_empty() || value.len() > 1024
                })
            {
                return Err(QmcProtocolError::InvalidResponse(
                    "dependency identity is outside the supported bound",
                ));
            }
        }
        QmcResponse::Rows(value) => {
            if value.count == 0
                || value.count > QMC_MAX_SAMPLES
                || value.offset > QMC_MAX_SAMPLES
                || value
                    .offset
                    .checked_add(value.count)
                    .is_none_or(|end| end > QMC_MAX_SAMPLES)
                || value.count != value.rows.len()
            {
                return Err(QmcProtocolError::InvalidResponse(
                    "row chunk count or offset is outside the supported bound",
                ));
            }
            if value.width == 0
                || value.width > QMC_MAX_DIMENSIONS
                || value.dimension_offset > QMC_MAX_DIMENSIONS
                || value
                    .dimension_offset
                    .checked_add(value.width)
                    .is_some_and(|end| end > QMC_MAX_DIMENSIONS)
            {
                return Err(QmcProtocolError::InvalidResponse(
                    "row coordinate subchunk is outside the supported bound",
                ));
            }
            if value.width != 0 && value.rows.iter().any(|row| row.len() != value.width) {
                return Err(QmcProtocolError::InvalidResponse(
                    "row coordinate width does not match the declared subchunk",
                ));
            }
            if value.rows.iter().any(|row| {
                row.is_empty()
                    || row.iter().any(|coordinate| {
                        !coordinate.is_finite() || *coordinate < 0.0 || *coordinate >= 1.0
                    })
            }) {
                return Err(QmcProtocolError::InvalidResponse(
                    "coordinates must be finite and in [0, 1)",
                ));
            }
        }
        QmcResponse::Complete(value) => {
            if value.count > QMC_MAX_SAMPLES
                || !value.digest.starts_with("blake3:")
                || value.digest.len() != "blake3:".len() + 64
                || !value.digest["blake3:".len()..]
                    .bytes()
                    .all(|byte| byte.is_ascii_hexdigit())
            {
                return Err(QmcProtocolError::InvalidResponse(
                    "terminal count or digest is invalid",
                ));
            }
        }
        QmcResponse::Error(value) => {
            if value.code.is_empty()
                || value.code.len() > 256
                || value.message.is_empty()
                || value.message.len() > 8192
            {
                return Err(QmcProtocolError::InvalidResponse(
                    "error response is outside the supported bound",
                ));
            }
        }
    }
    Ok(())
}

/// Serialize one request as one bounded JSON frame.
pub fn encode_request(request: &QmcRequest) -> Result<Vec<u8>, QmcProtocolError> {
    validate_request(request)?;
    encode_frame(request)
}

/// Compute the digest shared by Python and Rust over little-endian IEEE-754
/// coordinates in row-major order.
pub fn digest_rows(rows: &[Vec<f64>]) -> String {
    let mut hasher = blake3::Hasher::new();
    for row in rows {
        for coordinate in row {
            hasher.update(&coordinate.to_le_bytes());
        }
    }
    format!("blake3:{}", hasher.finalize().to_hex())
}

fn check_frame(line: &[u8]) -> Result<(), QmcProtocolError> {
    if line.len() > QMC_MAX_FRAME_BYTES {
        return Err(QmcProtocolError::FrameTooLarge(line.len()));
    }
    Ok(())
}

fn encode_frame<T: Serialize>(value: &T) -> Result<Vec<u8>, QmcProtocolError> {
    let frame = serde_json::to_vec(value).map_err(QmcProtocolError::Encode)?;
    check_frame(&frame)?;
    Ok(frame)
}

fn reject_duplicate_json_keys(line: &[u8]) -> Result<(), QmcProtocolError> {
    let mut deserializer = serde_json::Deserializer::from_slice(line);
    serde::de::DeserializeSeed::deserialize(NoDuplicateJson, &mut deserializer)?;
    deserializer.end()?;
    Ok(())
}

struct NoDuplicateJson;

impl<'de> serde::de::DeserializeSeed<'de> for NoDuplicateJson {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(NoDuplicateJsonVisitor)
    }
}

struct NoDuplicateJsonVisitor;

impl<'de> serde::de::Visitor<'de> for NoDuplicateJsonVisitor {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON value without duplicate object keys")
    }
    fn visit_bool<E>(self, _: bool) -> Result<(), E>
    where
        E: serde::de::Error,
    {
        Ok(())
    }
    fn visit_i64<E>(self, _: i64) -> Result<(), E>
    where
        E: serde::de::Error,
    {
        Ok(())
    }
    fn visit_u64<E>(self, _: u64) -> Result<(), E>
    where
        E: serde::de::Error,
    {
        Ok(())
    }
    fn visit_f64<E>(self, _: f64) -> Result<(), E>
    where
        E: serde::de::Error,
    {
        Ok(())
    }
    fn visit_str<E>(self, _: &str) -> Result<(), E>
    where
        E: serde::de::Error,
    {
        Ok(())
    }
    fn visit_none<E>(self) -> Result<(), E>
    where
        E: serde::de::Error,
    {
        Ok(())
    }
    fn visit_unit<E>(self) -> Result<(), E>
    where
        E: serde::de::Error,
    {
        Ok(())
    }
    fn visit_seq<A>(self, mut sequence: A) -> Result<(), A::Error>
    where
        A: serde::de::SeqAccess<'de>,
    {
        while sequence.next_element_seed(NoDuplicateJson)?.is_some() {}
        Ok(())
    }
    fn visit_map<A>(self, mut map: A) -> Result<(), A::Error>
    where
        A: serde::de::MapAccess<'de>,
    {
        let mut keys = BTreeSet::new();
        while let Some(key) = map.next_key::<String>()? {
            if !keys.insert(key.clone()) {
                return Err(serde::de::Error::custom(format!(
                    "duplicate JSON object key {key:?}"
                )));
            }
            map.next_value_seed(NoDuplicateJson)?;
        }
        Ok(())
    }
}

/// QMC protocol decoding or validation failure.
#[derive(Debug, thiserror::Error)]
pub enum QmcProtocolError {
    #[error("QMC protocol frame has {0} bytes, exceeding the 1048576-byte limit")]
    FrameTooLarge(usize),
    #[error("unsupported QMC protocol version {0}")]
    UnsupportedVersion(u32),
    #[error("invalid QMC request: {0}")]
    InvalidRequest(&'static str),
    #[error("invalid QMC response: {0}")]
    InvalidResponse(&'static str),
    #[error("invalid QMC JSON: {0}")]
    Decode(#[from] serde_json::Error),
    #[error("could not encode QMC JSON: {0}")]
    Encode(serde_json::Error),
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> QmcRequest {
        QmcRequest {
            protocol_version: QMC_PROTOCOL_VERSION,
            op: QmcRequestOp::Sample,
            request_id: "qmc-1".into(),
            sampler: QmcSampler::Sobol,
            samples: 4,
            dimensions: 2,
            seed: Some("7".into()),
            scramble: false,
            optimization: None,
        }
    }

    #[test]
    fn request_is_closed_and_round_trips() {
        let encoded = encode_request(&request()).expect("request encodes");
        assert!(
            String::from_utf8(encoded.clone())
                .expect("request is UTF-8")
                .contains(r#""op":"sample""#)
        );
        assert_eq!(
            decode_request(&encoded).expect("request decodes"),
            request()
        );
    }

    #[test]
    fn duplicate_and_unknown_request_keys_fail_closed() {
        assert!(decode_request(
            br#"{"protocol_version":1,"op":"sample","request_id":"qmc-1","sampler":"sobol","samples":2,"dimensions":1,"seed":null,"scramble":false,"optimization":null,"request_id":"qmc-2"}"#
        )
        .is_err());
        assert!(decode_request(
            br#"{"protocol_version":1,"op":"sample","request_id":"qmc-1","sampler":"sobol","samples":2,"dimensions":1,"seed":null,"scramble":false,"optimization":null,"extra":true}"#
        )
        .is_err());
    }

    #[test]
    fn request_coordinate_volume_is_bounded() {
        let mut request = request();
        request.samples = QMC_MAX_COORDINATES;
        request.dimensions = 2;
        assert!(validate_request(&request).is_err());
    }

    #[test]
    fn request_preserves_large_decimal_seed_and_scipy_dimension_domain() {
        let mut request = request();
        request.seed = Some("170141183460469231731687303715884105728".into());
        request.dimensions = 21_201;
        assert!(validate_request(&request).is_ok());
        request.seed = Some("01".into());
        assert!(validate_request(&request).is_err());
    }

    #[test]
    fn qmc_rows_require_finite_unit_interval_coordinates() {
        let response = QmcResponse::Rows(QmcRows {
            protocol_version: QMC_PROTOCOL_VERSION,
            request_id: "qmc-1".into(),
            offset: 0,
            count: 1,
            dimension_offset: 0,
            width: 2,
            rows: vec![vec![0.0, 0.999]],
        });
        assert!(validate_response(&response).is_ok());
        let invalid = QmcResponse::Rows(QmcRows {
            rows: vec![vec![f64::NAN]],
            ..match response {
                QmcResponse::Rows(value) => value,
                _ => panic!("unexpected test case"),
            }
        });
        assert!(validate_response(&invalid).is_err());
        let oversized = QmcResponse::Rows(QmcRows {
            protocol_version: QMC_PROTOCOL_VERSION,
            request_id: "qmc-1".into(),
            offset: QMC_MAX_SAMPLES,
            count: 1,
            dimension_offset: 0,
            width: 1,
            rows: vec![vec![0.1]],
        });
        assert!(validate_response(&oversized).is_err());
        let missing_width = decode_response(
            br#"{"protocol_version":1,"op":"rows","request_id":"qmc-1","offset":0,"count":1,"rows":[[0.1]]}"#,
        );
        assert!(missing_width.is_err());
    }

    #[test]
    fn helper_response_wire_uses_operation_tag_and_closed_fields() {
        let response = decode_response(
            br#"{"protocol_version":1,"op":"ready","request_id":"qmc-1","build_identity":"sha256:abc","dependencies":{"scipy":"1.18.1"}}"#,
        )
        .expect("ready response decodes");
        assert!(matches!(response, QmcResponse::Ready(_)));
        assert!(decode_response(
            br#"{"protocol_version":1,"op":"rows","request_id":"qmc-1","offset":0,"count":1,"rows":[[0.1]],"extra":true}"#
        )
        .is_err());
        assert!(decode_response(
            br#"{"protocol_version":1,"op":"complete","request_id":"qmc-1","count":1,"digest":"blake3:zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz","mode":"random"}"#
        )
        .is_err());
    }

    #[test]
    fn digest_is_stable_for_little_endian_coordinates() {
        let rows = vec![vec![0.0, 0.5], vec![0.25, 0.75]];
        assert_eq!(
            digest_rows(&rows),
            "blake3:".to_owned()
                + blake3::hash(
                    &[
                        0.0f64.to_le_bytes(),
                        0.5f64.to_le_bytes(),
                        0.25f64.to_le_bytes(),
                        0.75f64.to_le_bytes()
                    ]
                    .concat()
                )
                .to_hex()
                .as_ref()
        );
    }
}
