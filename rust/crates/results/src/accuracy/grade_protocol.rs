// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Closed, bounded `grade/v1` protocol vocabulary for the oracle grader pool.
//!
//! The native parent supervises a pool of private `aiperf.grader_shim`
//! processes.
//! Every message is one UTF-8 JSON object terminated by `\n`; unknown fields,
//! duplicate keys, non-finite numbers, non-UTF-8 bytes, and malformed JSON are
//! protocol faults on both sides. Every request carries a Rust-generated
//! `request_id`; its single response echoes it.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

/// The only grade/v1 protocol version accepted by the native supervisor.
pub const GRADE_PROTOCOL_VERSION: u32 = 1;
/// Maximum UTF-8 JSON payload for one newline-delimited grade/v1 frame.
pub const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;
/// Maximum items in one `grade` request (the wire contract).
pub const MAX_ITEMS_PER_REQUEST: usize = 64;
/// Maximum error-message bytes the shim may send; longer messages are a fault.
pub const MAX_ERROR_MESSAGE_BYTES: usize = 1024;
/// The shim build identity every pool member must report.
pub const GRADER_SHIM_BUILD_IDENTITY: &str = "aiperf-grader-shim/1";

/// The oracle revision the vendored grader tree was synced from. Bumped only
/// together with `aiperf.grader_shim` and a re-sync of the vendored tree.
pub const ORACLE_REVISION: &str = "62510dc2b2d86a2d7a07be1a4eacdefb03369f89";

/// Exact oracle grading-dependency pins, mirrored from the `pyproject.toml`
/// `accuracy` extra and `aiperf.grader_shim.EXPECTED_PACKAGES`. This copy is
/// the supervisor's own enforcement: a pool member reporting any other
/// version at `hello` is refused. Bump all three together.
pub const EXPECTED_PACKAGES: [(&str, &str); 4] = [
    ("antlr4-python3-runtime", "4.13.2"),
    ("latex2sympy2-extended", "1.0.6"),
    ("lighteval", "0.13.0"),
    ("sympy", "1.14.0"),
];

/// Interpreter minors inside the product's `requires-python` range
/// (`>=3.11,<3.14`). Recorded-not-pinned: any of these may grade; only the
/// reference environment carries `reference_environment: true`.
pub const SUPPORTED_PYTHON_MINORS: [&str; 3] = ["3.11", "3.12", "3.13"];

/// The reference environment the parity corpora were generated in.
pub const REFERENCE_PYTHON_MINOR: &str = "3.13";
/// The reference interpreter's Unicode table version.
pub const REFERENCE_UNICODE_VERSION: &str = "15.1.0";

/// The closed set of grader ids the pool serves: every text grader.
/// `code_execution` is absent; LiveCodeBench keeps the native-isolated route.
pub const GRADER_IDS: [&str; 8] = [
    "exact_match",
    "lighteval_expr",
    "lighteval_gpqa",
    "lighteval_gsm8k",
    "lighteval_latex",
    "math",
    "mmlu_pro",
    "multiple_choice",
];

/// Per-item elapsed wall time at or above which a verdict is counted as
/// `timeout_exposed` (the smallest Lighteval timeout; a disclosure, never a
/// score change).
pub const TIMEOUT_EXPOSED_THRESHOLD_MS: f64 = 2_000.0;

/// Compute the recorded `reference_environment` flag from reported facts.
pub fn is_reference_environment(
    implementation: &str,
    python_version: &str,
    unicode_version: &str,
    packages: &BTreeMap<String, String>,
) -> bool {
    implementation == "cpython"
        && python_version
            .strip_prefix(REFERENCE_PYTHON_MINOR)
            .is_some_and(|rest| rest.starts_with('.'))
        && unicode_version == REFERENCE_UNICODE_VERSION
        && packages_match_pins(packages)
}

/// True when every oracle pin is reported at its exact version. A member that
/// installed only the packages its grader needs still reports the rest as
/// absent, so this is the reference-environment test, not the run's
/// requirement test (see [`ExpectedEnvironment::for_grader`]).
pub fn packages_match_pins(packages: &BTreeMap<String, String>) -> bool {
    EXPECTED_PACKAGES
        .iter()
        .all(|(name, pin)| packages.get(*name).is_some_and(|actual| actual == pin))
}

/// A grade/v1 request encoded as one newline-delimited JSON object.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum GradeRequest {
    /// Establishes member identity before any grading (the only legal first
    /// request).
    Hello(HelloRequest),
    /// Grades one closed batch of items with one grader.
    Grade(GradeBatchRequest),
    /// Requests orderly member teardown.
    Shutdown(ShutdownRequest),
}

/// The `hello` request: Rust's expectations for the member environment.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct HelloRequest {
    /// Protocol version selected by Rust.
    pub protocol_version: u32,
    /// Rust-generated request identity.
    pub request_id: String,
    /// The environment Rust requires the member to report.
    pub expected: ExpectedEnvironment,
}

/// Rust's environment expectations verified by the shim at `hello`.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ExpectedEnvironment {
    /// Exact distribution versions the member must have installed.
    pub packages: BTreeMap<String, String>,
    /// Interpreter `major.minor` strings inside the product's supported range.
    pub python_minor: Vec<String>,
    /// Required interpreter implementation (`cpython`).
    pub implementation: String,
}

impl ExpectedEnvironment {
    /// The pins and interpreter requirements `grader_id` actually uses.
    ///
    /// The accuracy extra is only required for the graders that need it: the
    /// Lighteval extractive graders use Lighteval and the SymPy/LaTeX stack,
    /// `math` uses only the SymPy/LaTeX stack, and the pure-regex graders
    /// (`exact_match`, `multiple_choice`, `mmlu_pro`, and `lighteval_gsm8k`,
    /// whose oracle `gsm8k_grader.py` imports no Lighteval despite its plugin
    /// id) use none of it. Requiring every pin for every grader refused a
    /// plain-wheel run before dispatch for benchmarks that never touch those
    /// packages.
    pub fn for_grader(grader_id: &str) -> Self {
        let packages: BTreeMap<String, String> = match grader_id {
            "lighteval_expr" | "lighteval_latex" | "lighteval_gpqa" => EXPECTED_PACKAGES
                .iter()
                .map(|(name, pin)| ((*name).to_string(), (*pin).to_string()))
                .collect(),
            "math" => EXPECTED_PACKAGES
                .iter()
                .filter(|(name, _)| *name != "lighteval")
                .map(|(name, pin)| ((*name).to_string(), (*pin).to_string()))
                .collect(),
            // The pure-regex graders use none of the accuracy pins.
            "exact_match" | "multiple_choice" | "mmlu_pro" | "lighteval_gsm8k" => BTreeMap::new(),
            // A grader this table does not classify fails closed: it demands
            // every pin rather than silently starting an unverified
            // environment. The pool serves only `GRADER_IDS`, so the caller
            // refuses an unserved grader before it reaches this point.
            _ => EXPECTED_PACKAGES
                .iter()
                .map(|(name, pin)| ((*name).to_string(), (*pin).to_string()))
                .collect(),
        };
        Self {
            packages,
            python_minor: SUPPORTED_PYTHON_MINORS
                .iter()
                .map(|minor| (*minor).to_string())
                .collect(),
            implementation: "cpython".to_string(),
        }
    }
}

/// One `(response, ground truth)` pair submitted for oracle grading.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GradeItem {
    /// Batch-unique item index, reassembled by Rust after completion.
    pub index: u32,
    /// Captured model response text.
    pub response: String,
    /// The benchmark's grading truth for this item.
    pub ground_truth: String,
}

/// The `grade` request: one grader id over 1..=64 items.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GradeBatchRequest {
    /// Protocol version selected by Rust.
    pub protocol_version: u32,
    /// Rust-generated request identity.
    pub request_id: String,
    /// One closed grader id per request.
    pub grader: String,
    /// Items to grade; index values are unique within the request.
    pub items: Vec<GradeItem>,
}

/// The `shutdown` request.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ShutdownRequest {
    /// Protocol version selected by Rust.
    pub protocol_version: u32,
    /// Rust-generated request identity.
    pub request_id: String,
}

/// A grade/v1 response decoded from one newline-delimited JSON object.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum GradeResponse {
    /// Member identity, sent only in answer to `hello`. Boxed: the identity
    /// is the large payload, exchanged once per member at handshake, and must
    /// not size the per-request response enum.
    Ready(Box<ReadyResponse>),
    /// One entry per request item, in request order.
    Grades(GradesResponse),
    /// Orderly teardown acknowledged.
    Acknowledged(AcknowledgedResponse),
    /// A closed, bounded protocol fault description.
    Error(ErrorResponse),
}

/// The `ready` response carrying the member's validated identity.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ReadyResponse {
    /// Protocol version reported by the shim.
    pub protocol_version: u32,
    /// Echoed request identity.
    pub request_id: String,
    /// The member's complete grading identity.
    pub identity: GraderIdentity,
}

/// The complete, closed identity a grader process reports at `ready`.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GraderIdentity {
    /// Fixed shim build identity (`aiperf-grader-shim/1`).
    pub build_identity: String,
    /// Oracle revision the vendored grader tree was synced from.
    pub oracle_revision: String,
    /// Bounded no-follow digest over the vendored grader modules and the shim.
    pub grader_source_sha256: String,
    /// Interpreter identity.
    pub python: PythonIdentity,
    /// Installed grading-dependency distribution versions; absent packages are
    /// omitted rather than reported at an unknown version.
    pub packages: BTreeMap<String, String>,
    /// `full` when the requested grader's optional dependencies imported.
    pub optional_dependency_mode: String,
    /// The closed grader-id list the member serves.
    pub graders: Vec<String>,
    /// The `PYTHONHASHSEED` the member was started with, when set.
    pub hash_seed: Option<String>,
    /// Digest of the repository `uv.lock`, when running from a checkout.
    pub lock_sha256: Option<String>,
    /// True only in the reference environment; computed by the shim
    /// and re-derived by Rust from the reported fields.
    pub reference_environment: bool,
}

/// Interpreter facts recorded in the grading identity.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PythonIdentity {
    /// Interpreter implementation name (`sys.implementation.name`).
    pub implementation: String,
    /// Full interpreter version (`platform.python_version()`).
    pub version: String,
    /// Unicode data table version (`unicodedata.unidata_version`).
    pub unicode_version: String,
}

/// The `grades` response: exactly one entry per request item, in order.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GradesResponse {
    /// Protocol version reported by the shim.
    pub protocol_version: u32,
    /// Echoed request identity.
    pub request_id: String,
    /// Per-item outcomes in request order.
    pub items: Vec<GradeResultItem>,
}

/// One item outcome: the oracle's complete `GradingResult`, or the class name
/// of the exception the oracle grader raised (mirroring the oracle's record
/// processor, which drops the record from the accuracy population).
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "outcome", rename_all = "snake_case", deny_unknown_fields)]
pub enum GradeResultItem {
    /// The oracle graded the item.
    Graded(GradedItem),
    /// The oracle grader raised; only the exception class name crosses the
    /// wire (messages and tracebacks may echo model output and stay on the
    /// member's drained stderr).
    Raised(RaisedItem),
}

/// The oracle's complete `GradingResult` for one item, plus measured wall time.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GradedItem {
    /// The request item index this result belongs to.
    pub index: u32,
    /// Oracle correctness decision.
    pub correct: bool,
    /// Oracle fallback/extraction flag.
    pub unparsed: bool,
    /// Oracle confidence, finite and in `[0, 1]` (validated on decode).
    pub confidence: f64,
    /// Oracle explanation of the grading decision.
    pub reasoning: String,
    /// Oracle-extracted answer text.
    pub extracted_answer: String,
    /// The oracle's (possibly grader-normalized) gold.
    pub ground_truth: String,
    /// Measured per-item wall time on the member, in milliseconds.
    pub elapsed_ms: f64,
}

/// An oracle grader exception, reduced to its class name.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RaisedItem {
    /// The request item index this outcome belongs to.
    pub index: u32,
    /// The exception's class name only.
    pub exception_type: String,
}

/// The `acknowledged` response to `shutdown`.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AcknowledgedResponse {
    /// Protocol version reported by the shim.
    pub protocol_version: u32,
    /// Echoed request identity.
    pub request_id: String,
}

/// The closed `error` response code set.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GradeErrorCode {
    /// Protocol version, interpreter implementation, or interpreter minor is
    /// outside the supported set.
    UnsupportedVersion,
    /// The request shape violated the closed protocol.
    InvalidRequest,
    /// The grader id is not served by this shim.
    UnknownGrader,
    /// An optional grader dependency import failed; the oracle would silently
    /// grade with weaker semantics, so the member refuses.
    DegradedMode,
    /// A pinned package is missing or at another version.
    PinMismatch,
    /// A frame exceeded the 64 MiB bound.
    FrameTooLarge,
    /// A grading result could not be encoded as bounded UTF-8 JSON.
    UnencodableResult,
    /// Any other member fault, reduced to its exception class name.
    Internal,
}

impl GradeErrorCode {
    /// The wire spelling of the closed code set.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::UnsupportedVersion => "unsupported_version",
            Self::InvalidRequest => "invalid_request",
            Self::UnknownGrader => "unknown_grader",
            Self::DegradedMode => "degraded_mode",
            Self::PinMismatch => "pin_mismatch",
            Self::FrameTooLarge => "frame_too_large",
            Self::UnencodableResult => "unencodable_result",
            Self::Internal => "internal",
        }
    }
}

impl fmt::Display for GradeErrorCode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The `error` response, bounded and free of item content.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ErrorResponse {
    /// Protocol version reported by the shim.
    pub protocol_version: u32,
    /// Echoed request identity (empty when the request never decoded).
    pub request_id: String,
    /// The closed fault code.
    pub code: GradeErrorCode,
    /// Bounded diagnostic (never item content).
    pub message: String,
}

/// A grade/v1 protocol violation detected by the native supervisor.
#[derive(Debug, thiserror::Error)]
pub enum GradeProtocolError {
    /// A peer exceeded the protocol's fixed frame bound.
    #[error("grade frame has {actual} bytes, exceeding the {maximum}-byte limit")]
    FrameTooLarge {
        /// Observed byte count.
        actual: usize,
        /// Maximum accepted byte count.
        maximum: usize,
    },
    /// JSON did not form a closed grade/v1 message.
    #[error("invalid grade/v1 message: {0}")]
    Decode(#[from] serde_json::Error),
    /// A native value could not be represented as protocol JSON.
    #[error("could not encode grade/v1 frame: {0}")]
    Encode(serde_json::Error),
    /// The peer selected a protocol version Rust does not implement.
    #[error("unsupported grade protocol version {0}")]
    UnsupportedVersion(u32),
    /// A `graded` entry violated the validated field contract.
    #[error("invalid graded entry: {0}")]
    InvalidGradedItem(&'static str),
    /// A member identity violated the closed identity contract.
    #[error("invalid grader identity: {0}")]
    InvalidIdentity(&'static str),
    /// A member-reported error message exceeded its bound.
    #[error("grader error message exceeds the {MAX_ERROR_MESSAGE_BYTES}-byte bound")]
    ErrorMessageTooLarge,
}

/// Encode one bounded grade/v1 request.
pub fn encode_request(request: &GradeRequest) -> Result<Vec<u8>, GradeProtocolError> {
    let frame = serde_json::to_vec(request).map_err(GradeProtocolError::Encode)?;
    if frame.len() > MAX_FRAME_BYTES {
        return Err(GradeProtocolError::FrameTooLarge {
            actual: frame.len(),
            maximum: MAX_FRAME_BYTES,
        });
    }
    Ok(frame)
}

/// Decode one bounded grade/v1 response, rejecting duplicate keys, unknown
/// fields, non-finite numbers, and out-of-contract values.
pub fn decode_response(line: &[u8]) -> Result<GradeResponse, GradeProtocolError> {
    if line.len() > MAX_FRAME_BYTES {
        return Err(GradeProtocolError::FrameTooLarge {
            actual: line.len(),
            maximum: MAX_FRAME_BYTES,
        });
    }
    reject_duplicate_json_keys(line)?;
    let response = serde_json::from_slice::<GradeResponse>(line)?;
    let version = match &response {
        GradeResponse::Ready(ready) => ready.protocol_version,
        GradeResponse::Grades(grades) => grades.protocol_version,
        GradeResponse::Acknowledged(ack) => ack.protocol_version,
        GradeResponse::Error(error) => error.protocol_version,
    };
    if version != GRADE_PROTOCOL_VERSION {
        return Err(GradeProtocolError::UnsupportedVersion(version));
    }
    match &response {
        GradeResponse::Grades(grades) => {
            for item in &grades.items {
                if let GradeResultItem::Graded(graded) = item {
                    validate_graded_item(graded)?;
                }
            }
        }
        GradeResponse::Ready(ready) => validate_identity_shape(&ready.identity)?,
        GradeResponse::Error(error) => {
            if error.message.len() > MAX_ERROR_MESSAGE_BYTES {
                return Err(GradeProtocolError::ErrorMessageTooLarge);
            }
        }
        GradeResponse::Acknowledged(_) => {}
    }
    Ok(response)
}

/// Validate the fields Rust re-checks on every graded entry.
fn validate_graded_item(item: &GradedItem) -> Result<(), GradeProtocolError> {
    if !item.confidence.is_finite() || !(0.0..=1.0).contains(&item.confidence) {
        return Err(GradeProtocolError::InvalidGradedItem(
            "confidence must be finite and in [0, 1]",
        ));
    }
    if !item.elapsed_ms.is_finite() || item.elapsed_ms < 0.0 {
        return Err(GradeProtocolError::InvalidGradedItem(
            "elapsed_ms must be finite and non-negative",
        ));
    }
    Ok(())
}

/// Validate the closed identity shape before content checks.
fn validate_identity_shape(identity: &GraderIdentity) -> Result<(), GradeProtocolError> {
    if identity.build_identity.is_empty()
        || identity.oracle_revision.is_empty()
        || identity.grader_source_sha256.len() != 64
        || !identity
            .grader_source_sha256
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit())
    {
        return Err(GradeProtocolError::InvalidIdentity(
            "build identity, Python AIPerf revision, or source digest is malformed",
        ));
    }
    Ok(())
}

/// The specific identity contract a member violated (the fail-closed
/// startup table). The supervisor maps these onto the user-facing
/// `grader_*` diagnostics.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IdentityFault {
    /// Identity shape malformed (empty identity, bad digest).
    Shape,
    /// `build_identity` was not `aiperf-grader-shim/1`.
    BuildIdentity,
    /// The shim's oracle revision does not match the vendored tree's pin.
    OracleRevision,
    /// The interpreter is not CPython.
    Implementation,
    /// The interpreter minor is outside the product's `requires-python` range.
    PythonMinor,
    /// A reported package version differs from Rust's compiled pin table.
    Packages,
    /// `optional_dependency_mode` was not `full` for the requested grader.
    DependencyMode,
    /// The reported grader list differs from the closed grade/v1 set.
    Graders,
    /// `reference_environment` disagrees with the reported facts.
    ReferenceFlag,
}

impl fmt::Display for IdentityFault {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::Shape => "build identity, Python AIPerf revision, or source digest is malformed",
            Self::BuildIdentity => "unexpected build identity",
            Self::OracleRevision => {
                "Python AIPerf revision does not match the vendored grader tree"
            }
            Self::Implementation => "interpreter implementation is not CPython",
            Self::PythonMinor => "interpreter version is outside the product's supported range",
            Self::Packages => {
                "reported package versions do not match the Python AIPerf pins the grader requires"
            }
            Self::DependencyMode => "optional dependency mode is not full",
            Self::Graders => "reported grader list does not match the closed grade/v1 set",
            Self::ReferenceFlag => "reference_environment disagrees with the reported facts",
        };
        formatter.write_str(message)
    }
}

/// Re-verify a member identity against the compiled contract. The
/// reported versions are checked against Rust's own pin table, never trusted,
/// and only the packages the run's grader requires are enforced.
pub fn validate_identity(
    identity: &GraderIdentity,
    expected: &ExpectedEnvironment,
) -> Result<(), IdentityFault> {
    if identity.build_identity != GRADER_SHIM_BUILD_IDENTITY {
        return Err(IdentityFault::BuildIdentity);
    }
    if identity.oracle_revision != ORACLE_REVISION {
        return Err(IdentityFault::OracleRevision);
    }
    if identity.python.implementation != "cpython" {
        return Err(IdentityFault::Implementation);
    }
    let minor = identity
        .python
        .version
        .split('.')
        .take(2)
        .collect::<Vec<_>>()
        .join(".");
    if !SUPPORTED_PYTHON_MINORS.contains(&minor.as_str()) {
        return Err(IdentityFault::PythonMinor);
    }
    if expected
        .packages
        .iter()
        .any(|(name, pin)| identity.packages.get(name) != Some(pin))
    {
        return Err(IdentityFault::Packages);
    }
    if identity.optional_dependency_mode != "full" {
        return Err(IdentityFault::DependencyMode);
    }
    if identity.graders != GRADER_IDS.map(str::to_string) {
        return Err(IdentityFault::Graders);
    }
    let expected_reference = is_reference_environment(
        &identity.python.implementation,
        &identity.python.version,
        &identity.python.unicode_version,
        &identity.packages,
    );
    if identity.reference_environment != expected_reference {
        return Err(IdentityFault::ReferenceFlag);
    }
    Ok(())
}

fn reject_duplicate_json_keys(line: &[u8]) -> Result<(), GradeProtocolError> {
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

    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(())
    }

    fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(())
    }

    fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(())
    }

    fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(())
    }

    fn visit_str<E>(self, _: &str) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(())
    }

    fn visit_string<E>(self, _: String) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(())
    }

    fn visit_none<E>(self) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(())
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(())
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(NoDuplicateJsonVisitor)
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: serde::de::SeqAccess<'de>,
    {
        while seq.next_element_seed(NoDuplicateJson)?.is_some() {}
        Ok(())
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: serde::de::MapAccess<'de>,
    {
        let mut keys = std::collections::HashSet::new();
        while let Some(key) = map.next_key::<String>()? {
            if !keys.insert(key) {
                return Err(serde::de::Error::custom("duplicate JSON object key"));
            }
            map.next_value_seed(NoDuplicateJson)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ready_frame() -> Vec<u8> {
        let identity = GraderIdentity {
            build_identity: GRADER_SHIM_BUILD_IDENTITY.to_string(),
            oracle_revision: ORACLE_REVISION.to_string(),
            grader_source_sha256: "a".repeat(64),
            python: PythonIdentity {
                implementation: "cpython".to_string(),
                version: "3.13.12".to_string(),
                unicode_version: REFERENCE_UNICODE_VERSION.to_string(),
            },
            packages: EXPECTED_PACKAGES
                .iter()
                .map(|(name, pin)| ((*name).to_string(), (*pin).to_string()))
                .collect(),
            optional_dependency_mode: "full".to_string(),
            graders: GRADER_IDS.map(str::to_string).to_vec(),
            hash_seed: Some("0".to_string()),
            lock_sha256: None,
            reference_environment: true,
        };
        serde_json::to_vec(&GradeResponse::Ready(Box::new(ReadyResponse {
            protocol_version: GRADE_PROTOCOL_VERSION,
            request_id: "r1".to_string(),
            identity,
        })))
        .expect("encode ready")
    }

    #[test]
    fn ready_round_trips_and_validates() {
        let response = decode_response(&ready_frame()).expect("decode ready");
        let GradeResponse::Ready(ready) = response else {
            panic!("expected ready");
        };
        validate_identity(
            &ready.identity,
            &ExpectedEnvironment::for_grader("lighteval_latex"),
        )
        .expect("identity validates");
        assert!(ready.identity.reference_environment);
    }

    #[test]
    fn duplicate_keys_are_rejected() {
        let frame =
            br#"{"protocol_version":1,"protocol_version":1,"op":"acknowledged","request_id":"r"}"#;
        assert!(decode_response(frame).is_err());
    }

    #[test]
    fn unknown_fields_are_rejected() {
        let frame = br#"{"protocol_version":1,"op":"acknowledged","request_id":"r","extra":1}"#;
        assert!(decode_response(frame).is_err());
    }

    #[test]
    fn unknown_op_is_rejected() {
        let frame = br#"{"protocol_version":1,"op":"explode","request_id":"r"}"#;
        assert!(decode_response(frame).is_err());
    }

    #[test]
    fn non_finite_confidence_cannot_decode_from_wire() {
        // serde_json rejects NaN/Infinity literals outright.
        let frame = br#"{"protocol_version":1,"op":"grades","request_id":"r","items":[{"index":0,"outcome":"graded","correct":true,"unparsed":false,"confidence":NaN,"reasoning":"","extracted_answer":"","ground_truth":"","elapsed_ms":1.0}]}"#;
        assert!(decode_response(frame).is_err());
    }

    #[test]
    fn out_of_range_confidence_is_rejected() {
        let frame = br#"{"protocol_version":1,"op":"grades","request_id":"r","items":[{"index":0,"outcome":"graded","correct":true,"unparsed":false,"confidence":1.5,"reasoning":"","extracted_answer":"","ground_truth":"","elapsed_ms":1.0}]}"#;
        let error = decode_response(frame).expect_err("confidence > 1 must fail");
        assert!(matches!(error, GradeProtocolError::InvalidGradedItem(_)));
    }

    #[test]
    fn raised_item_decodes() {
        let frame = br#"{"protocol_version":1,"op":"grades","request_id":"r","items":[{"index":3,"outcome":"raised","exception_type":"ValueError"}]}"#;
        let response = decode_response(frame).expect("decode raised");
        let GradeResponse::Grades(grades) = response else {
            panic!("expected grades");
        };
        assert_eq!(
            grades.items,
            vec![GradeResultItem::Raised(RaisedItem {
                index: 3,
                exception_type: "ValueError".to_string(),
            })]
        );
    }

    #[test]
    fn error_codes_are_closed() {
        let frame = br#"{"protocol_version":1,"op":"error","request_id":"r","code":"pin_mismatch","message":"sympy missing"}"#;
        let response = decode_response(frame).expect("decode error");
        assert!(matches!(
            response,
            GradeResponse::Error(ErrorResponse {
                code: GradeErrorCode::PinMismatch,
                ..
            })
        ));
        let unknown = br#"{"protocol_version":1,"op":"error","request_id":"r","code":"surprise","message":"x"}"#;
        assert!(decode_response(unknown).is_err());
    }

    #[test]
    fn protocol_version_is_enforced() {
        let frame = br#"{"protocol_version":2,"op":"acknowledged","request_id":"r"}"#;
        let error = decode_response(frame).expect_err("version 2 must fail");
        assert!(matches!(error, GradeProtocolError::UnsupportedVersion(2)));
    }

    #[test]
    fn identity_validation_rejects_pin_drift() {
        let GradeResponse::Ready(ready) = decode_response(&ready_frame()).expect("decode") else {
            panic!("expected ready");
        };
        let mut identity = ready.identity.clone();
        identity
            .packages
            .insert("sympy".to_string(), "1.14.1".to_string());
        let error = validate_identity(&identity, &ExpectedEnvironment::for_grader("math"))
            .expect_err("pin drift must fail");
        assert!(matches!(error, IdentityFault::Packages));
    }

    /// A grader only requires the packages it uses: a pure-regex grader starts
    /// on a plain wheel install, while a Lighteval or SymPy grader still fails
    /// closed without its pins.
    #[test]
    fn required_packages_are_scoped_per_grader() {
        let GradeResponse::Ready(ready) = decode_response(&ready_frame()).expect("decode") else {
            panic!("expected ready");
        };
        let mut bare = ready.identity.clone();
        bare.packages.clear();
        bare.reference_environment = false;
        for grader in [
            "exact_match",
            "multiple_choice",
            "mmlu_pro",
            "lighteval_gsm8k",
        ] {
            let expected = ExpectedEnvironment::for_grader(grader);
            assert!(expected.packages.is_empty(), "{grader}");
            validate_identity(&bare, &expected)
                .unwrap_or_else(|error| panic!("{grader} must not require the extra: {error:?}"));
        }
        for grader in ["lighteval_expr", "lighteval_latex", "lighteval_gpqa"] {
            let expected = ExpectedEnvironment::for_grader(grader);
            assert_eq!(expected.packages.len(), EXPECTED_PACKAGES.len(), "{grader}");
            assert!(
                validate_identity(&bare, &expected).is_err(),
                "{grader} must refuse a bare install"
            );
        }
        // An unclassified grader fails closed: every pin, never none.
        assert_eq!(
            ExpectedEnvironment::for_grader("unclassified")
                .packages
                .len(),
            EXPECTED_PACKAGES.len()
        );
        let math = ExpectedEnvironment::for_grader("math");
        assert!(
            !math.packages.contains_key("lighteval"),
            "math needs no Lighteval"
        );
        assert!(math.packages.contains_key("sympy"));
        assert!(
            validate_identity(&bare, &math).is_err(),
            "math must refuse a bare install"
        );
    }

    #[test]
    fn reference_environment_requires_313_and_unicode_1510() {
        let GradeResponse::Ready(ready) = decode_response(&ready_frame()).expect("decode") else {
            panic!("expected ready");
        };
        // Each half-wrong pair must be refused on its own, so that replacing the
        // conjunction in `is_reference_environment` with a disjunction cannot
        // pass this test.
        for (version, unicode_version) in [
            ("3.12.10", "15.0.0"),
            ("3.13.12", "15.0.0"),
            ("3.12.10", "15.1.0"),
        ] {
            let mut identity = ready.identity.clone();
            identity.python.version = version.to_string();
            identity.python.unicode_version = unicode_version.to_string();
            identity.reference_environment = false;
            validate_identity(
                &identity,
                &ExpectedEnvironment::for_grader("lighteval_latex"),
            )
            .unwrap_or_else(|e| panic!("non-reference {version}/{unicode_version}: {e:?}"));
            assert!(
                !identity.reference_environment,
                "{version}/{unicode_version} must not report as the reference"
            );
        }
    }

    #[test]
    fn request_encoding_is_bounded() {
        let request = GradeRequest::Shutdown(ShutdownRequest {
            protocol_version: GRADE_PROTOCOL_VERSION,
            request_id: "r1".to_string(),
        });
        let frame = encode_request(&request).expect("encode");
        assert!(frame.len() < MAX_FRAME_BYTES);
        assert!(
            decode_response(&frame).is_err(),
            "a request is not a response"
        );
    }
}
