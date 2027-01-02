// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic reward parsing with `reward.json` precedence.
//!
//! Harbor parity: `reward.json` is an object of metric names to
//! numbers or booleans — Python's `bool` is an `int`, so Harbor scores
//! `true` as 1 — and an empty object is a valid document that aggregates as
//! 0 in Harbor's dataset means. `reward.txt` goes through Python `float()`,
//! which accepts single underscores between digits ("1_000"); the text parse
//! here normalizes exactly that form before the stricter Rust float parse.

use std::{
    collections::BTreeMap,
    fmt::{self, Display, Formatter},
};

use serde::{Deserialize, Serialize};

use crate::model::core::TrialId;
use crate::model::wire::evidence::{EvidenceEvent, EvidenceKind};
use aiperf_core::digest::artifact_digest::ArtifactDigest;

/// Finite named reward metrics from a verifier artifact.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct RewardDocument {
    /// Named finite reward metrics, revalidated at serialization after mutation.
    #[serde(serialize_with = "serialize_metrics")]
    pub metrics: BTreeMap<String, f64>,
}

fn serialize_metrics<S: serde::Serializer>(
    metrics: &BTreeMap<String, f64>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    validate_metrics(metrics).map_err(serde::ser::Error::custom)?;
    metrics.serialize(serializer)
}

fn validate_metrics(metrics: &BTreeMap<String, f64>) -> Result<(), RewardError> {
    if metrics
        .iter()
        .any(|(name, value)| name.trim().is_empty() || !value.is_finite())
    {
        return Err(RewardError::NonFiniteOrBlankName);
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRewardDocument {
    metrics: BTreeMap<String, f64>,
}

impl<'de> Deserialize<'de> for RewardDocument {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = RawRewardDocument::deserialize(deserializer)?;
        Self::new(raw.metrics).map_err(serde::de::Error::custom)
    }
}

impl RewardDocument {
    /// Parses finite metrics from `reward.json`, falling back to `reward.txt` only when absent.
    pub fn parse(
        reward_json: Option<&[u8]>,
        reward_txt: Option<&[u8]>,
    ) -> Result<Self, RewardError> {
        let metrics = match reward_json {
            Some(bytes) => parse_json_metrics(bytes)?,
            None => parse_text_reward(reward_txt.ok_or(RewardError::Absent)?)?,
        };
        Self::new(metrics)
    }

    /// Creates a verified finite reward document. An empty document is
    /// Harbor's `{}`: a valid verdict that aggregates as 0 in dataset means.
    pub fn new(metrics: BTreeMap<String, f64>) -> Result<Self, RewardError> {
        validate_metrics(&metrics)?;
        Ok(Self { metrics })
    }
}

/// Result of parsing a reward artifact and any mandatory evaluator evidence.
#[derive(Clone, Debug, PartialEq)]
pub struct RewardParseOutcome {
    /// Parsed finite reward metrics, or the exact parse failure.
    pub reward: Result<RewardDocument, RewardError>,
    /// Typed evaluator evidence for a parse failure.
    pub evidence: Option<EvidenceEvent>,
}

/// Parses a verifier reward and records malformed input as evaluator evidence.
pub fn parse_reward_with_evidence(
    trial_id: TrialId,
    sequence: u64,
    reward_json: Option<&[u8]>,
    reward_txt: Option<&[u8]>,
) -> RewardParseOutcome {
    match RewardDocument::parse(reward_json, reward_txt) {
        Ok(reward) => RewardParseOutcome {
            reward: Ok(reward),
            evidence: None,
        },
        Err(error) => RewardParseOutcome {
            evidence: Some(invalid_reward_evidence(trial_id, sequence, &error)),
            reward: Err(error),
        },
    }
}

/// Creates typed evaluator evidence for a malformed or absent verifier reward.
pub fn invalid_reward_evidence(
    trial_id: TrialId,
    sequence: u64,
    error: &RewardError,
) -> EvidenceEvent {
    EvidenceEvent::new(
        trial_id,
        sequence,
        EvidenceKind::Evaluator,
        ArtifactDigest::from_bytes(error.to_string().as_bytes()),
        None,
    )
}

/// Parses the `reward.json` object: numeric or boolean metric values, the
/// shapes Harbor's verifier accepts (`json.loads`, then numeric aggregation —
/// a Python `bool` is an `int`). Booleans score as 1.0/0.0; any other value
/// shape (string, null, array, object) and non-object documents refuse.
fn parse_json_metrics(bytes: &[u8]) -> Result<BTreeMap<String, f64>, RewardError> {
    let value: serde_json::Value = serde_json::from_slice(bytes)
        .map_err(|error| RewardError::InvalidJson(error.to_string()))?;
    let serde_json::Value::Object(map) = value else {
        return Err(RewardError::InvalidJson(
            "reward.json must be an object of metric names to numbers or booleans".to_owned(),
        ));
    };
    let mut metrics = BTreeMap::new();
    for (name, value) in map {
        let value = match value {
            serde_json::Value::Bool(flag) => {
                if flag {
                    1.0
                } else {
                    0.0
                }
            }
            serde_json::Value::Number(number) => number.as_f64().ok_or_else(|| {
                RewardError::InvalidJson(format!(
                    "metric {name:?} is not representable as a finite number"
                ))
            })?,
            _ => {
                return Err(RewardError::InvalidJson(format!(
                    "metric {name:?} must be a number or a boolean"
                )));
            }
        };
        metrics.insert(name, value);
    }
    Ok(metrics)
}

fn parse_text_reward(bytes: &[u8]) -> Result<BTreeMap<String, f64>, RewardError> {
    let text =
        std::str::from_utf8(bytes).map_err(|error| RewardError::InvalidText(error.to_string()))?;
    let trimmed = text.trim();
    let value = if trimmed.contains('_') {
        normalize_python_float_underscores(trimmed)?.parse::<f64>()
    } else {
        trimmed.parse::<f64>()
    }
    .map_err(|error| RewardError::InvalidText(error.to_string()))?;
    Ok(BTreeMap::from([("reward".to_owned(), value)]))
}

/// Strips Python-`float()`-style underscores — single, and only between two
/// digits — so Harbor's `"1_000"` parses as 1000.0. Any other placement
/// refuses, matching `float()`.
fn normalize_python_float_underscores(text: &str) -> Result<String, RewardError> {
    let chars: Vec<char> = text.chars().collect();
    let mut normalized = String::with_capacity(text.len());
    for (index, character) in chars.iter().enumerate() {
        if *character == '_' {
            let between_digits = index > 0
                && chars[index - 1].is_ascii_digit()
                && chars.get(index + 1).is_some_and(char::is_ascii_digit);
            if !between_digits {
                return Err(RewardError::InvalidText(
                    "invalid underscore placement".to_owned(),
                ));
            }
            continue;
        }
        normalized.push(*character);
    }
    Ok(normalized)
}

/// Malformed, missing, or non-finite verifier reward artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RewardError {
    /// Neither reward artifact existed.
    Absent,
    /// The preferred JSON document was malformed.
    InvalidJson(String),
    /// The fallback text reward was malformed.
    InvalidText(String),
    /// A reward document contained a blank metric name or a non-finite metric.
    NonFiniteOrBlankName,
}

impl Display for RewardError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Absent => formatter.write_str("verifier reward is absent"),
            Self::InvalidJson(error) => write!(formatter, "invalid reward.json: {error}"),
            Self::InvalidText(error) => write!(formatter, "invalid reward.txt: {error}"),
            Self::NonFiniteOrBlankName => {
                formatter.write_str("reward metric names must be nonblank and values finite")
            }
        }
    }
}

impl std::error::Error for RewardError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn metrics(entries: &[(&str, f64)]) -> BTreeMap<String, f64> {
        entries
            .iter()
            .map(|(name, value)| ((*name).to_owned(), *value))
            .collect()
    }

    /// `reward.json` is authoritative when present — a valid JSON
    /// document wins over a valid `reward.txt`, and a malformed JSON
    /// document never falls back to the text artifact.
    #[test]
    fn json_takes_precedence_and_malformed_json_never_falls_back() {
        let document =
            RewardDocument::parse(Some(br#"{"accuracy": 0.25}"#), Some(b"0.75")).unwrap();
        assert_eq!(document.metrics, metrics(&[("accuracy", 0.25)]));

        let error = RewardDocument::parse(Some(b"{not json"), Some(b"0.75")).unwrap_err();
        assert!(
            matches!(error, RewardError::InvalidJson(_)),
            "malformed JSON must not fall back to text: {error}"
        );
    }

    /// The text fallback serves only on confirmed JSON absence;
    /// zero is a real written reward; surrounding whitespace is
    /// ignored; malformed text and non-UTF-8 are typed errors; a missing
    /// pair is Absent.
    #[test]
    fn text_fallback_requires_absent_json_and_zero_is_a_real_reward() {
        let document = RewardDocument::parse(None, Some(b" 0 \n")).unwrap();
        assert_eq!(document.metrics, metrics(&[("reward", 0.0)]));

        let document = RewardDocument::parse(None, Some(b"0.75")).unwrap();
        assert_eq!(document.metrics, metrics(&[("reward", 0.75)]));

        assert!(matches!(
            RewardDocument::parse(None, Some(b"not-a-number")).unwrap_err(),
            RewardError::InvalidText(_)
        ));
        assert!(matches!(
            RewardDocument::parse(None, Some(&[0xff, 0xfe])).unwrap_err(),
            RewardError::InvalidText(_)
        ));
        assert_eq!(
            RewardDocument::parse(None, None).unwrap_err(),
            RewardError::Absent
        );
    }

    /// The constructor refuses empty or whitespace metric names and
    /// non-finite values (NaN, ±inf) — including a NaN that arrives through
    /// the text parse ("nan" parses as f64, then the constructor refuses it).
    /// An empty document is Harbor's `{}` and is accepted.
    #[test]
    fn new_refuses_blank_names_and_non_finite_values() {
        for (name, value) in [
            ("", 1.0),
            ("   ", 1.0),
            ("reward", f64::NAN),
            ("reward", f64::INFINITY),
            ("reward", f64::NEG_INFINITY),
        ] {
            assert_eq!(
                RewardDocument::new(metrics(&[(name, value)])).unwrap_err(),
                RewardError::NonFiniteOrBlankName,
                "({name:?}, {value}) must refuse"
            );
        }
        assert!(matches!(
            RewardDocument::parse(None, Some(b"nan")).unwrap_err(),
            RewardError::NonFiniteOrBlankName
        ));
        assert!(matches!(
            RewardDocument::parse(Some(b"{\"reward\": NaN}"), None).unwrap_err(),
            RewardError::InvalidJson(_)
        ));
    }

    /// Harbor parity: a multi-key
    /// `reward.json` without a scalar `reward` key is a valid document whose
    /// keys the dataset reducers aggregate individually, and an empty `{}`
    /// is a valid document that counts as 0 in the means.
    #[test]
    fn multi_key_and_empty_documents_are_accepted() {
        let document =
            RewardDocument::parse(Some(br#"{"accuracy": 0.5, "fluency": 1}"#), None).unwrap();
        assert_eq!(
            document.metrics,
            metrics(&[("accuracy", 0.5), ("fluency", 1.0)])
        );

        let empty = RewardDocument::parse(Some(b"{}"), None).unwrap();
        assert!(empty.metrics.is_empty());
    }

    /// Harbor parity: a Python `bool` is an `int`, so `true`/`false` in
    /// `reward.json` score as 1.0/0.0; strings, nulls, arrays, nested
    /// objects and non-object documents still refuse.
    #[test]
    fn boolean_metrics_score_as_zero_or_one() {
        let document =
            RewardDocument::parse(Some(br#"{"reward": true, "auxiliary": false}"#), None).unwrap();
        assert_eq!(
            document.metrics,
            metrics(&[("reward", 1.0), ("auxiliary", 0.0)])
        );

        for bad in [
            br#"{"reward": "1"}"#.as_slice(),
            br#"{"reward": null}"#,
            br#"{"reward": [1]}"#,
            br#"{"reward": {"nested": 1}}"#,
            b"[1, 2]",
            b"5",
        ] {
            assert!(
                matches!(
                    RewardDocument::parse(Some(bad), None).unwrap_err(),
                    RewardError::InvalidJson(_)
                ),
                "{bad:?} must refuse"
            );
        }
    }

    /// Harbor parity: `reward.txt` goes through Python `float()`, which
    /// accepts single underscores between digits; the normalized text parses
    /// identically here, and misplaced underscores refuse like `float()`.
    #[test]
    fn text_reward_accepts_python_float_underscores() {
        let document = RewardDocument::parse(None, Some(b"1_000")).unwrap();
        assert_eq!(document.metrics, metrics(&[("reward", 1000.0)]));
        let document = RewardDocument::parse(None, Some(b"1_0.5_5")).unwrap();
        assert_eq!(document.metrics, metrics(&[("reward", 10.55)]));
        let document = RewardDocument::parse(None, Some(b"1_0e1_0")).unwrap();
        assert_eq!(document.metrics, metrics(&[("reward", 100_000_000_000.0)]));

        for bad in [b"_1".as_slice(), b"1_", b"1__0", b"1_.5", b"1._5"] {
            assert!(
                matches!(
                    RewardDocument::parse(None, Some(bad)).unwrap_err(),
                    RewardError::InvalidText(_)
                ),
                "{bad:?} must refuse"
            );
        }
    }

    /// Typed evaluator evidence is minted exactly on parse
    /// failure (evaluator kind, the trial's sequence) and is absent on
    /// success.
    #[test]
    fn evidence_is_minted_only_for_failures() {
        let trial_id = TrialId::new("trial-1").unwrap();
        let outcome = parse_reward_with_evidence(trial_id.clone(), 7, Some(b"{bad"), None);
        assert!(outcome.reward.is_err());
        let evidence = outcome.evidence.expect("a failure mints evidence");
        assert_eq!(evidence.kind, EvidenceKind::Evaluator);
        assert_eq!(evidence.sequence, 7);

        let outcome = parse_reward_with_evidence(trial_id, 8, None, Some(b"1"));
        assert!(outcome.reward.is_ok());
        assert!(outcome.evidence.is_none());
    }

    #[test]
    fn serialization_revalidates_mutated_metrics_in_final_aggregate_fields() {
        use crate::model::wire::plan::MultiStepRewardStrategy;
        use crate::model::wire::step::result::ProgramAggregate;
        use crate::model::wire::trial::identity::{RepetitionKey, TrialKey};
        let original = RewardDocument::new(metrics(&[("reward", 1.0)])).unwrap();
        assert_eq!(
            serde_json::to_string(&original).unwrap(),
            r#"{"metrics":{"reward":1.0}}"#
        );
        assert_eq!(
            serde_json::to_string(&RewardDocument::new(BTreeMap::new()).unwrap()).unwrap(),
            r#"{"metrics":{}}"#
        );
        for (name, value) in [
            ("reward", f64::NAN),
            ("reward", f64::INFINITY),
            ("reward", f64::NEG_INFINITY),
            (" ", 1.0),
        ] {
            let mut mutated = original.clone();
            mutated.metrics.insert(name.to_owned(), value);
            assert!(serde_json::to_vec(&mutated).is_err());
            let selected = MultiStepRewardStrategy::Final
                .select(&[Some(&mutated)])
                .unwrap();
            assert!(serde_json::to_vec(&selected).is_err());
            let mut aggregate = ProgramAggregate {
                schema: "aiperf.eval.program-aggregate/1".into(),
                trial: TrialKey {
                    repetition: RepetitionKey {
                        endpoint_profile_id: "profile".into(),
                        task_id: "task".into(),
                        repetition_index: 0,
                    },
                    trial_index: 0,
                },
                plan_digest: "plan".into(),
                strategy: "final".into(),
                required_steps: 1,
                settled: true,
                steps: Vec::new(),
                reward: selected,
                diagnostic_reward: None,
            };
            assert!(serde_json::to_vec(&aggregate).is_err());
            aggregate.diagnostic_reward = aggregate.reward.take();
            aggregate.strategy = "mean".into();
            aggregate.settled = false;
            assert!(serde_json::to_vec(&aggregate).is_err());
        }
    }

    /// The serde contract is strict — unknown fields are refused,
    /// and a well-formed document deserializes.
    #[test]
    fn deserialization_refuses_unknown_fields() {
        let error = serde_json::from_str::<RewardDocument>(
            r#"{"metrics": {"reward": 1.0}, "unexpected": true}"#,
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("unknown field"),
            "unexpected error: {error}"
        );
        let document: RewardDocument =
            serde_json::from_str(r#"{"metrics": {"reward": 1.0}}"#).unwrap();
        assert_eq!(document.metrics, metrics(&[("reward", 1.0)]));
    }
}
