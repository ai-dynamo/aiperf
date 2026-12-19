// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Canonical normalization of per-request speculative-decoding statistics.

use std::collections::BTreeMap;
use std::fmt::{Display, Formatter, Result as FmtResult};

use serde::Deserialize;
use serde::de::{self, Deserializer};
use serde_json::Value;

use crate::model::exchange::dispatch::ObservedSpecDecodeAcceptance;

/// Lax float coercion matching the oracle's Pydantic `FiniteFloat` field.
///
/// Pydantic's lax mode accepts a JSON number, a numeric string, or a boolean
/// for a `float` field. The finite check stays a separate post-coercion step so
/// `"nan"`/`"inf"` strings reach it and are rejected there, exactly as the
/// oracle's `AfterValidator` does.
fn lax_f64(value: &Value) -> Result<f64, String> {
    match value {
        Value::Number(number) => number
            .as_f64()
            .ok_or_else(|| format!("expected a number, got {number}")),
        Value::Bool(flag) => Ok(if *flag { 1.0 } else { 0.0 }),
        Value::String(text) => text
            .trim()
            .parse::<f64>()
            .map_err(|_| format!("expected a float, got {text:?}")),
        other => Err(format!("expected a float, got {other}")),
    }
}

fn de_lax_f64<'de, D>(deserializer: D) -> Result<f64, D::Error>
where
    D: Deserializer<'de>,
{
    let value = Value::deserialize(deserializer)?;
    lax_f64(&value).map_err(de::Error::custom)
}

/// Parse a Python `int()` string form: optional surrounding whitespace and
/// sign, then ASCII digits only. `"3.0"` and `"3e0"` are rejected, matching
/// CPython's `int(str)`.
fn parse_python_int(text: &str) -> Result<i128, String> {
    let trimmed = text.trim();
    let (negative, digits) = match trimmed.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, trimmed.strip_prefix('+').unwrap_or(trimmed)),
    };
    if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(format!("expected an integer, got {text:?}"));
    }
    let magnitude: i128 = digits
        .parse()
        .map_err(|_| format!("integer out of range: {text:?}"))?;
    Ok(if negative { -magnitude } else { magnitude })
}

/// Lax non-negative integer coercion matching the oracle's Pydantic `int`
/// fields: JSON integers, integral floats, booleans, and (when
/// `allow_string`) Python-integer strings. Fractional floats and negatives
/// stay rejected.
///
/// `allow_string` is false for fields the oracle's raw adapter performs
/// arithmetic on *before* Pydantic sees them (`num_spec_tokens + 1`, the
/// TensorRT-LLM `<= 0` and division guards), where a string raises `TypeError`
/// and the whole payload is dropped.
fn lax_u64(value: &Value, allow_string: bool) -> Result<u64, String> {
    match value {
        Value::Bool(flag) => Ok(u64::from(*flag)),
        Value::Number(number) => {
            if let Some(integer) = number.as_u64() {
                return Ok(integer);
            }
            if let Some(float) = number.as_f64()
                && float.is_finite()
                && float.fract() == 0.0
                && (0.0..=(u64::MAX as f64)).contains(&float)
            {
                return Ok(float as u64);
            }
            Err(format!("expected a non-negative integer, got {number}"))
        }
        Value::String(text) if allow_string => parse_python_int(text).and_then(|integer| {
            u64::try_from(integer)
                .map_err(|_| format!("expected a non-negative integer, got {text:?}"))
        }),
        Value::String(text) => Err(format!("expected an integer, got the string {text:?}")),
        other => Err(format!("expected a non-negative integer, got {other}")),
    }
}

fn de_lax_u64<'de, D>(deserializer: D) -> Result<u64, D::Error>
where
    D: Deserializer<'de>,
{
    let value = Value::deserialize(deserializer)?;
    lax_u64(&value, true).map_err(de::Error::custom)
}

fn de_lax_u64_no_string<'de, D>(deserializer: D) -> Result<u64, D::Error>
where
    D: Deserializer<'de>,
{
    let value = Value::deserialize(deserializer)?;
    lax_u64(&value, false).map_err(de::Error::custom)
}

fn de_opt_lax_u64_no_string<'de, D>(deserializer: D) -> Result<Option<u64>, D::Error>
where
    D: Deserializer<'de>,
{
    match Value::deserialize(deserializer)? {
        Value::Null => Ok(None),
        value => lax_u64(&value, false).map(Some).map_err(de::Error::custom),
    }
}

fn de_opt_lax_u64_vec<'de, D>(deserializer: D) -> Result<Option<Vec<u64>>, D::Error>
where
    D: Deserializer<'de>,
{
    match Value::deserialize(deserializer)? {
        Value::Null => Ok(None),
        Value::Array(values) => values
            .iter()
            .map(|value| lax_u64(value, true))
            .collect::<Result<Vec<_>, _>>()
            .map(Some)
            .map_err(de::Error::custom),
        other => Err(de::Error::custom(format!(
            "expected an array of integers, got {other}"
        ))),
    }
}

#[derive(Debug, Deserialize)]
struct CanonicalSpecDecodeStats {
    #[serde(deserialize_with = "de_lax_f64")]
    mean_acceptance_length: f64,
    #[serde(deserialize_with = "de_lax_f64")]
    draft_acceptance_rate: f64,
    // Strict: the oracle's adapter rejects any non-`int` histogram element
    // (including bool and float) before it reaches Pydantic.
    acceptance_histogram: Vec<u64>,
    #[serde(deserialize_with = "de_lax_u64")]
    num_accepted_draft_tokens: u64,
    #[serde(deserialize_with = "de_lax_u64")]
    num_draft_tokens: u64,
    #[serde(deserialize_with = "de_lax_u64")]
    num_spec_steps: u64,
    // The oracle computes `num_spec_tokens + 1` on the raw value, so a string
    // is rejected before Pydantic; integral floats and booleans survive.
    #[serde(default, deserialize_with = "de_opt_lax_u64_no_string")]
    num_spec_tokens: Option<u64>,
    #[serde(default, deserialize_with = "de_opt_lax_u64_vec")]
    per_step_accepted: Option<Vec<u64>>,
    #[serde(default, deserialize_with = "de_opt_lax_u64_vec")]
    per_step_drafted: Option<Vec<u64>>,
}

/// An unnormalizable speculative-decoding payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpecDecodePayloadError {
    /// Required fields do not deserialize to the documented wire types.
    InvalidShape(String),
    /// A floating metric is non-finite.
    NonFiniteValue(&'static str),
    /// More than one adapter claims the same payload.
    Ambiguous,
    /// Aggregate or per-step counts contradict each other.
    InconsistentCounts(&'static str),
    /// Count arithmetic overflowed while validating the payload.
    CountOverflow,
}

impl Display for SpecDecodePayloadError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::InvalidShape(error) => write!(formatter, "invalid payload shape: {error}"),
            Self::NonFiniteValue(field) => write!(formatter, "{field} must be finite"),
            Self::Ambiguous => {
                formatter.write_str("multiple speculative-decoding adapters claim payload")
            }
            Self::InconsistentCounts(message) => formatter.write_str(message),
            Self::CountOverflow => formatter.write_str("speculative-decoding count overflow"),
        }
    }
}

impl std::error::Error for SpecDecodePayloadError {}

/// Extract root metrics first, then SGLang's response extension, otherwise
/// statistics on exactly one choice. An empty root object still wins over every
/// fallback. Multi-choice responses suppress only the SGLang and per-choice
/// placements because their request-level usage cannot be attributed to one
/// sequence.
pub fn extract_spec_decode_stats(response: &Value) -> Option<&Value> {
    if let Some(stats) = response
        .get("metrics")
        .and_then(|metrics| metrics.get("speculative_decoding"))
        && stats.is_object()
    {
        return Some(stats);
    }
    let choices = response.get("choices").and_then(Value::as_array);
    if choices.is_some_and(|choices| choices.len() > 1) {
        return None;
    }
    if let Some(stats) = response
        .get("sglext")
        .and_then(|extension| extension.get("spec_tokens_details"))
        && stats.is_object()
    {
        return Some(stats);
    }
    let stats = choices?.first()?.as_object()?.get("speculative_decoding")?;
    stats.is_object().then_some(stats)
}

/// Engine claiming a speculative-decoding payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecDecodeEngine {
    /// vLLM aggregate and optional per-step statistics.
    Vllm,
    /// TensorRT-LLM aggregate statistics.
    TensorRtLlm,
    /// SGLang aggregate statistics.
    Sglang,
}

/// Collect all built-in signatures; ambiguity is distinct from no claimant.
/// Signatures only inspect keys, so detection cannot raise a parsing error.
pub fn detect_spec_decode_engine(
    payload: &Value,
) -> Result<Option<SpecDecodeEngine>, SpecDecodePayloadError> {
    let vllm = [
        "acceptance_histogram",
        "num_spec_steps",
        "mean_acceptance_length",
    ]
    .iter()
    .all(|key| payload.get(key).is_some());
    let trtllm = ["total_accepted_draft_tokens", "total_draft_tokens"]
        .iter()
        .all(|key| payload.get(key).is_some());
    let sglang = [
        "spec_num_correct_drafts",
        "spec_num_proposed_drafts",
        "spec_verify_ct",
    ]
    .iter()
    .all(|key| payload.get(key).is_some());
    match (vllm, trtllm, sglang) {
        (true, false, false) => Ok(Some(SpecDecodeEngine::Vllm)),
        (false, true, false) => Ok(Some(SpecDecodeEngine::TensorRtLlm)),
        (false, false, true) => Ok(Some(SpecDecodeEngine::Sglang)),
        (false, false, false) => Ok(None),
        _ => Err(SpecDecodePayloadError::Ambiguous),
    }
}

#[derive(Deserialize)]
struct SglangSpecDecodeStats {
    // The oracle rejects coercible floats, booleans and numeric strings before
    // its neutral record can apply Pydantic's ordinary lax integer coercion.
    spec_num_correct_drafts: u64,
    spec_num_proposed_drafts: u64,
    spec_verify_ct: u64,
    spec_correct_drafts_histogram: Vec<u64>,
}

/// Normalize SGLang `sglext.spec_tokens_details` into the neutral record.
pub fn parse_sglang_spec_decode_stats(
    payload: Value,
    completion_tokens: Option<u64>,
) -> Result<ObservedSpecDecodeAcceptance, SpecDecodePayloadError> {
    let wire: SglangSpecDecodeStats = serde_json::from_value(payload)
        .map_err(|error| SpecDecodePayloadError::InvalidShape(error.to_string()))?;
    normalize_stats(
        CanonicalSpecDecodeStats {
            mean_acceptance_length: if wire.spec_verify_ct == 0 {
                1.0
            } else {
                1.0 + wire.spec_num_correct_drafts as f64 / wire.spec_verify_ct as f64
            },
            draft_acceptance_rate: if wire.spec_num_proposed_drafts == 0 {
                0.0
            } else {
                wire.spec_num_correct_drafts as f64 / wire.spec_num_proposed_drafts as f64
            },
            acceptance_histogram: wire.spec_correct_drafts_histogram,
            num_accepted_draft_tokens: wire.spec_num_correct_drafts,
            num_draft_tokens: wire.spec_num_proposed_drafts,
            num_spec_steps: wire.spec_verify_ct,
            num_spec_tokens: None,
            per_step_accepted: None,
            per_step_drafted: None,
        },
        completion_tokens,
        "sglang",
    )
}

#[derive(Deserialize)]
struct TrtllmSpecDecodeStats {
    #[serde(deserialize_with = "de_lax_f64")]
    acceptance_rate: f64,
    // The oracle derives the mean acceptance length with a raw division
    // (`1 + num_accepted / num_spec_steps`), so a string here raises
    // `TypeError` before Pydantic; integral floats and booleans survive.
    #[serde(deserialize_with = "de_lax_u64_no_string")]
    total_accepted_draft_tokens: u64,
    #[serde(deserialize_with = "de_lax_u64")]
    total_draft_tokens: u64,
    // Guarded by a raw `num_spec_steps <= 0` comparison, so strings are
    // rejected before Pydantic here too.
    #[serde(deserialize_with = "de_lax_u64_no_string")]
    num_spec_steps: u64,
    // Strict, exactly like the vLLM histogram.
    acceptance_histogram: Vec<u64>,
    #[serde(default, deserialize_with = "de_opt_lax_u64_no_string")]
    num_spec_tokens: Option<u64>,
}

/// Normalize TensorRT-LLM statistics using the same dense-histogram validation.
pub fn parse_trtllm_spec_decode_stats(
    payload: Value,
    completion_tokens: Option<u64>,
) -> Result<ObservedSpecDecodeAcceptance, SpecDecodePayloadError> {
    let wire: TrtllmSpecDecodeStats = serde_json::from_value(payload)
        .map_err(|error| SpecDecodePayloadError::InvalidShape(error.to_string()))?;
    if wire.num_spec_steps == 0 {
        return Err(SpecDecodePayloadError::InconsistentCounts(
            "TensorRT-LLM num_spec_steps must be positive",
        ));
    }
    normalize_stats(
        CanonicalSpecDecodeStats {
            mean_acceptance_length: 1.0
                + wire.total_accepted_draft_tokens as f64 / wire.num_spec_steps as f64,
            draft_acceptance_rate: wire.acceptance_rate,
            acceptance_histogram: wire.acceptance_histogram,
            num_accepted_draft_tokens: wire.total_accepted_draft_tokens,
            num_draft_tokens: wire.total_draft_tokens,
            num_spec_steps: wire.num_spec_steps,
            num_spec_tokens: wire.num_spec_tokens,
            per_step_accepted: None,
            per_step_drafted: None,
        },
        completion_tokens,
        "tensorrt_llm",
    )
}

/// Normalize one vLLM stats object into the engine-neutral observer record.
///
/// `completion_tokens` is caller-supplied (from endpoint usage), not read from the
/// payload; it is used to compute the overall acceptance rate when per-step counts
/// are absent.
pub fn parse_vllm_spec_decode_stats(
    payload: Value,
    completion_tokens: Option<u64>,
) -> Result<ObservedSpecDecodeAcceptance, SpecDecodePayloadError> {
    let wire: CanonicalSpecDecodeStats = serde_json::from_value(payload)
        .map_err(|error| SpecDecodePayloadError::InvalidShape(error.to_string()))?;
    normalize_stats(wire, completion_tokens, "vllm")
}

fn normalize_stats(
    wire: CanonicalSpecDecodeStats,
    completion_tokens: Option<u64>,
    engine: &str,
) -> Result<ObservedSpecDecodeAcceptance, SpecDecodePayloadError> {
    if !wire.mean_acceptance_length.is_finite() {
        return Err(SpecDecodePayloadError::NonFiniteValue(
            "mean_acceptance_length",
        ));
    }
    if !wire.draft_acceptance_rate.is_finite() {
        return Err(SpecDecodePayloadError::NonFiniteValue(
            "draft_acceptance_rate",
        ));
    }
    validate_per_step(&wire)?;

    if let Some(num_spec_tokens) = wire.num_spec_tokens {
        let expected_len = num_spec_tokens
            .checked_add(1)
            .ok_or(SpecDecodePayloadError::CountOverflow)?;
        let actual_len = u64::try_from(wire.acceptance_histogram.len())
            .map_err(|_| SpecDecodePayloadError::CountOverflow)?;
        if actual_len != expected_len {
            return Err(SpecDecodePayloadError::InconsistentCounts(
                "acceptance histogram length does not equal num_spec_tokens + 1",
            ));
        }
    }
    let histogram = wire
        .acceptance_histogram
        .into_iter()
        .enumerate()
        .filter(|(_, count)| *count != 0)
        .map(|(bucket, count)| {
            u64::try_from(bucket)
                .map(|bucket| (bucket, count))
                .map_err(|_| SpecDecodePayloadError::CountOverflow)
        })
        .collect::<Result<BTreeMap<_, _>, _>>()?;
    let steps = histogram
        .values()
        .try_fold(0_u64, |sum, count| sum.checked_add(*count))
        .ok_or(SpecDecodePayloadError::CountOverflow)?;
    if steps != wire.num_spec_steps {
        return Err(SpecDecodePayloadError::InconsistentCounts(
            "acceptance histogram counts do not equal num_spec_steps",
        ));
    }
    let accepted = histogram
        .iter()
        .try_fold(0_u64, |sum, (bucket, count)| {
            bucket
                .checked_mul(*count)
                .and_then(|value| sum.checked_add(value))
        })
        .ok_or(SpecDecodePayloadError::CountOverflow)?;
    if accepted != wire.num_accepted_draft_tokens {
        return Err(SpecDecodePayloadError::InconsistentCounts(
            "acceptance histogram weighted sum does not equal num_accepted_draft_tokens",
        ));
    }
    if wire.num_accepted_draft_tokens > wire.num_draft_tokens {
        return Err(SpecDecodePayloadError::InconsistentCounts(
            "accepted draft tokens exceed proposed draft tokens",
        ));
    }
    if wire.num_spec_steps == 0 && wire.num_draft_tokens > 0 {
        return Err(SpecDecodePayloadError::InconsistentCounts(
            "draft tokens without verification steps",
        ));
    }
    Ok(ObservedSpecDecodeAcceptance {
        engine: engine.to_string(),
        mean_acceptance_length: wire.mean_acceptance_length,
        draft_acceptance_rate: wire.draft_acceptance_rate,
        acceptance_histogram: histogram,
        num_accepted_draft_tokens: wire.num_accepted_draft_tokens,
        num_draft_tokens: wire.num_draft_tokens,
        num_spec_steps: wire.num_spec_steps,
        num_spec_tokens: wire.num_spec_tokens,
        completion_tokens,
        per_step_accepted: wire.per_step_accepted,
        per_step_drafted: wire.per_step_drafted,
    })
}

fn validate_per_step(wire: &CanonicalSpecDecodeStats) -> Result<(), SpecDecodePayloadError> {
    let expected_len =
        usize::try_from(wire.num_spec_steps).map_err(|_| SpecDecodePayloadError::CountOverflow)?;
    if let Some(accepted) = &wire.per_step_accepted {
        if accepted.len() != expected_len {
            return Err(SpecDecodePayloadError::InconsistentCounts(
                "per_step_accepted length does not equal num_spec_steps",
            ));
        }
        let sum = accepted
            .iter()
            .try_fold(0_u64, |total, value| total.checked_add(*value))
            .ok_or(SpecDecodePayloadError::CountOverflow)?;
        if sum != wire.num_accepted_draft_tokens {
            return Err(SpecDecodePayloadError::InconsistentCounts(
                "per_step_accepted sum does not equal num_accepted_draft_tokens",
            ));
        }
    }
    if let Some(drafted) = &wire.per_step_drafted {
        if drafted.len() != expected_len {
            return Err(SpecDecodePayloadError::InconsistentCounts(
                "per_step_drafted length does not equal num_spec_steps",
            ));
        }
        let sum = drafted
            .iter()
            .try_fold(0_u64, |total, value| total.checked_add(*value))
            .ok_or(SpecDecodePayloadError::CountOverflow)?;
        if sum != wire.num_draft_tokens {
            return Err(SpecDecodePayloadError::InconsistentCounts(
                "per_step_drafted sum does not equal num_draft_tokens",
            ));
        }
    }
    if let (Some(accepted), Some(drafted)) = (&wire.per_step_accepted, &wire.per_step_drafted)
        && accepted
            .iter()
            .zip(drafted)
            .any(|(accepted, drafted)| accepted > drafted)
    {
        return Err(SpecDecodePayloadError::InconsistentCounts(
            "a verification step accepted more drafts than it proposed",
        ));
    }
    Ok(())
}
