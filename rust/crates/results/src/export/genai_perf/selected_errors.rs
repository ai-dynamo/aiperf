// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Selected-only reference vocabulary from typed error conditions.

use std::collections::HashMap;

use aiperf_core::model::exchange::measure::error::ResponseErrorObservation;
use aiperf_core::model::report::report_output::ErrorProjectionCondition;
use aiperf_core::model::report::report_output::ReportError;
use anyhow::{Result, ensure};
use serde_json::{Map, Value, json};

const ORACLE: &str = "e4bb2f835ffedbbe6b76252ea5c93caec68c5faf";
const AGENTX_NO_CONTENT_MESSAGE: &str = "InvalidInferenceResultError('Invalid inference result: No responses with actual content \
     were received from the server (only usage/metadata, null/empty data, or [DONE] markers)')";

struct Contribution {
    native_index: usize,
    first_seen: usize,
    condition: Option<ErrorProjectionCondition>,
    count: usize,
    code: Option<u16>,
    native: Value,
}

pub(super) fn apply(root: &mut Map<String, Value>, errors: &[ReportError]) -> Result<()> {
    if !errors
        .iter()
        .flat_map(|error| &error.projection_parts)
        .any(|part| part.condition.is_some())
    {
        return Ok(());
    }
    let native_summary = root
        .get("error_summary")
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("selected error summary missing native facts"))?;
    let native_items = native_summary
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("selected native error summary must be an array"))?;
    ensure!(
        native_items.len() == errors.len(),
        "selected error group identity mismatch"
    );
    let mut contributions = Vec::new();
    for (native_index, error) in errors.iter().enumerate() {
        let details = &native_items[native_index]["error_details"];
        if error.projection_parts.is_empty() {
            contributions.push(Contribution {
                native_index,
                first_seen: usize::MAX,
                condition: None,
                count: error.count,
                code: error.code,
                native: details.clone(),
            });
            continue;
        }
        let total = error
            .projection_parts
            .iter()
            .try_fold(0usize, |sum, part| sum.checked_add(part.count));
        ensure!(
            total == Some(error.count),
            "selected error ledger count mismatch"
        );
        ensure!(
            error.projection_parts.len() <= 3,
            "selected error ledger exceeds condition scope"
        );
        for (index, part) in error.projection_parts.iter().enumerate() {
            ensure!(
                part.count > 0,
                "selected error ledger contains empty population"
            );
            ensure!(
                !error.projection_parts[..index]
                    .iter()
                    .any(|other| other.condition == part.condition),
                "selected error ledger contains duplicate population"
            );
            let mut native = details.clone();
            let object = native
                .as_object_mut()
                .ok_or_else(|| anyhow::anyhow!("selected error details must be an object"))?;
            object.shift_remove("cause");
            object.shift_remove("cause_chain");
            if let Some(cause) = &part.cause {
                object.insert("cause".to_owned(), cause.clone().into());
            }
            if let Some(chain) = &part.cause_chain {
                object.insert("cause_chain".to_owned(), serde_json::to_value(chain)?);
            }
            contributions.push(Contribution {
                native_index,
                first_seen: part.first_seen,
                condition: part.condition,
                count: part.count,
                code: error.code,
                native,
            });
        }
    }
    // A split group's unmapped representative can follow a different native
    // group. Do not leave both split buckets in their parent's native slot.
    contributions.sort_by_key(|part| (part.first_seen, part.native_index));
    let mut groups: HashMap<(Option<u16>, String, String), usize> = HashMap::new();
    let mut selected: Vec<Value> = Vec::new();
    let mut lineage = Vec::new();
    for part in contributions {
        let (code, projected, basis) = match part.condition {
            Some(ErrorProjectionCondition::Parser(
                ResponseErrorObservation::ChatFirstChoiceInteger,
            )) => {
                ensure!(
                    part.code.is_none(),
                    "selected parser observation carries a foreign status"
                );
                (
                    None,
                    json!({
                        "type": "AttributeError",
                        "message": "AttributeError(\"'int' object has no attribute 'get'\")",
                        "cause_chain": ["AttributeError"]
                    }),
                    json!({
                        "kind": "pinned_reference_vocabulary_from_observed_condition",
                        "condition": "chat_first_choice_integer",
                        "oracle_revision": ORACLE,
                        "source": [
                            "src/aiperf/endpoints/openai_chat.py:269-286",
                            "src/aiperf/common/models/error_models.py:41-43,84-99"
                        ],
                        "record_capture": "error-components/profiling-parser-exception",
                        "aggregate_oracle_population_verified": false
                    }),
                )
            }
            Some(ErrorProjectionCondition::NoParsedContentResponses)
            | Some(ErrorProjectionCondition::Parser(
                ResponseErrorObservation::NoParsedContentResponses,
            )) => {
                let mut projected = part.native.clone();
                projected["message"] = AGENTX_NO_CONTENT_MESSAGE.into();
                (
                    part.code,
                    projected,
                    json!({
                        "kind": "pinned_reference_vocabulary_from_observed_condition",
                        "condition": "no_parsed_content_responses",
                        "oracle_revision": ORACLE,
                        "source": [
                            "src/aiperf/common/models/record_models.py:create_error_from_invalid"
                        ],
                        "record_capture": "parser-inclusive/usage-only-zero",
                        "aggregate_oracle_population_verified": false
                    }),
                )
            }
            None => (
                part.code,
                part.native.clone(),
                json!({"kind": "unmapped_native_fact"}),
            ),
        };
        let key = (
            code,
            projected["type"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("selected error type missing"))?
                .to_owned(),
            projected["message"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("selected error message missing"))?
                .to_owned(),
        );
        let target = if let Some(&target) = groups.get(&key) {
            let count = selected[target]["count"]
                .as_u64()
                .and_then(|count| count.checked_add(part.count as u64))
                .ok_or_else(|| anyhow::anyhow!("selected error count overflow"))?;
            selected[target]["count"] = count.into();
            target
        } else {
            let target = selected.len();
            groups.insert(key, target);
            selected.push(json!({"error_details": projected.clone(), "count": part.count}));
            target
        };
        lineage.push(json!({
            "pointer": format!("/error_summary/{target}"),
            "native_pointer": format!("/metadata/aiperf_native/error_summary_native/{}", part.native_index),
            "count": part.count,
            "native": part.native,
            "projected": projected,
            "basis": basis
        }));
    }
    let native = root
        .get_mut("metadata")
        .and_then(|metadata| metadata.get_mut("aiperf_native"))
        .and_then(Value::as_object_mut)
        .ok_or_else(|| {
            anyhow::anyhow!("selected error projection lacks owned metadata namespace")
        })?;
    ensure!(
        !native.contains_key("error_summary_native")
            && !native.contains_key("error_summary_derivations"),
        "selected error provenance collision"
    );
    native.insert("error_summary_native".to_owned(), native_summary);
    native.insert(
        "error_summary_derivations".to_owned(),
        Value::Array(lineage),
    );
    root.insert("error_summary".to_owned(), Value::Array(selected));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::report::report_output::ErrorProjectionPart;

    fn groups() -> Vec<ReportError> {
        vec![
            ReportError {
                code: None,
                error_type: "InvalidInferenceResultError".to_owned(),
                message: "native content diagnostic".to_owned(),
                cause: None,
                cause_chain: Some(vec!["InvalidInferenceResultError".to_owned()]),
                count: 2,
                projection_parts: vec![
                    ErrorProjectionPart {
                        condition: Some(ErrorProjectionCondition::Parser(
                            ResponseErrorObservation::ChatFirstChoiceInteger,
                        )),
                        count: 1,
                        first_seen: 0,
                        cause: None,
                        cause_chain: Some(vec!["InvalidInferenceResultError".to_owned()]),
                    },
                    ErrorProjectionPart {
                        condition: None,
                        count: 1,
                        first_seen: 2,
                        cause: Some("redacted native cause".to_owned()),
                        cause_chain: None,
                    },
                ],
            },
            ReportError {
                code: Some(500),
                error_type: "HttpError".to_owned(),
                message: "http".to_owned(),
                cause: None,
                cause_chain: None,
                count: 1,
                projection_parts: vec![ErrorProjectionPart {
                    condition: None,
                    count: 1,
                    first_seen: 1,
                    cause: None,
                    cause_chain: None,
                }],
            },
        ]
    }

    fn root(errors: &[ReportError]) -> Map<String, Value> {
        let rows = errors
            .iter()
            .map(|error| {
                let mut details = Map::new();
                if let Some(code) = error.code {
                    details.insert("code".into(), code.into());
                }
                details.insert("type".into(), error.error_type.clone().into());
                details.insert("message".into(), error.message.clone().into());
                if let Some(cause) = &error.cause {
                    details.insert("cause".into(), cause.clone().into());
                }
                if let Some(chain) = &error.cause_chain {
                    details.insert("cause_chain".into(), serde_json::to_value(chain).unwrap());
                }
                json!({"error_details": details, "count": error.count})
            })
            .collect::<Vec<_>>();
        json!({"error_summary": rows, "metadata": {"aiperf_native": {}}})
            .as_object()
            .unwrap()
            .clone()
    }

    #[test]
    fn selected_error_ledger_splits_in_completion_order_and_retains_unmapped_causes() {
        let errors = groups();
        let mut root = root(&errors);
        let native = root["error_summary"].clone();
        apply(&mut root, &errors).unwrap();
        let rows = root["error_summary"].as_array().unwrap();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0]["error_details"]["type"], "AttributeError");
        assert_eq!(rows[1]["error_details"]["type"], "HttpError");
        assert_eq!(
            rows[2]["error_details"]["type"],
            "InvalidInferenceResultError"
        );
        assert_eq!(rows[2]["error_details"]["cause"], "redacted native cause");
        assert!(rows[2]["error_details"].get("cause_chain").is_none());
        assert_eq!(
            root["metadata"]["aiperf_native"]["error_summary_native"],
            native
        );
        assert_eq!(
            rows.iter()
                .map(|row| row["count"].as_u64().unwrap())
                .sum::<u64>(),
            3
        );
    }

    #[test]
    fn selected_error_projection_rejects_corrupt_counts_or_provenance_collision() {
        let mut errors = groups();
        let mut root = root(&errors);
        let original = root.clone();
        errors[0].projection_parts[0].count = 9;
        assert!(apply(&mut root, &errors).is_err());
        assert_eq!(root, original);
        let errors = groups();
        root.get_mut("metadata").unwrap()["aiperf_native"]["error_summary_native"] = Value::Null;
        assert!(apply(&mut root, &errors).is_err());
    }

    #[test]
    fn native_looking_message_without_typed_observation_never_maps() {
        let mut errors = groups();
        for error in &mut errors {
            error.projection_parts.clear();
        }
        let mut root = root(&errors);
        let original = root.clone();
        apply(&mut root, &errors).unwrap();
        assert_eq!(root, original);
    }

    #[test]
    fn typed_no_content_observation_preserves_agentx_note_and_native_provenance() {
        let native =
            aiperf_core::model::exchange::measure::ErrorDetails::invalid_inference_result(1);
        let native_message = native.message.clone();
        assert!(native_message.contains("No parsed content responses"));
        let errors = vec![ReportError {
            code: native.code,
            error_type: native.report_type().to_owned(),
            message: native_message.clone(),
            cause: None,
            cause_chain: native.cause_chain.clone(),
            count: 1,
            projection_parts: vec![ErrorProjectionPart {
                condition: Some(ErrorProjectionCondition::NoParsedContentResponses),
                count: 1,
                first_seen: 0,
                cause: None,
                cause_chain: native.cause_chain.clone(),
            }],
        }];
        let mut selected = root(&errors);
        apply(&mut selected, &errors).unwrap();
        assert_eq!(
            selected["error_summary"][0]["error_details"]["message"],
            AGENTX_NO_CONTENT_MESSAGE
        );
        assert_eq!(
            selected["metadata"]["aiperf_native"]["error_summary_native"][0]["error_details"]["message"],
            native_message
        );
        assert_eq!(
            selected["metadata"]["aiperf_native"]["error_summary_derivations"][0]["basis"]["condition"],
            "no_parsed_content_responses"
        );

        // Zero raw responses keep the separate short note and have no typed
        // no-content observation, so selected rendering leaves them untouched.
        let short =
            aiperf_core::model::exchange::measure::ErrorDetails::invalid_inference_result(0);
        assert!(short.response_observation.is_none());
        assert!(short.message.contains("No responses were received"));
        let errors = vec![ReportError {
            code: short.code,
            error_type: short.report_type().to_owned(),
            message: short.message.clone(),
            cause: None,
            cause_chain: short.cause_chain.clone(),
            count: 1,
            projection_parts: vec![ErrorProjectionPart {
                condition: None,
                count: 1,
                first_seen: 0,
                cause: None,
                cause_chain: short.cause_chain.clone(),
            }],
        }];
        let mut untouched = root(&errors);
        let original = untouched.clone();
        apply(&mut untouched, &errors).unwrap();
        assert_eq!(untouched, original);
    }

    #[test]
    fn cancellation_facts_survive_alongside_parser_projection() {
        let timer = aiperf_core::model::exchange::measure::ErrorDetails::cancelled(
            "Request cancelled 0.010s after being sent",
        );
        let mut errors = groups();
        for (index, code, error_type, message, cause_chain) in [
            (
                3,
                timer.code,
                timer.report_type(),
                timer.message.as_str(),
                None,
            ),
            (
                4,
                None,
                "CancelledError",
                "CancelledError()",
                Some(vec!["CancelledError".to_owned()]),
            ),
        ] {
            errors.push(ReportError {
                code,
                error_type: error_type.to_owned(),
                message: message.to_owned(),
                cause: None,
                cause_chain: cause_chain.clone(),
                count: 1,
                projection_parts: vec![ErrorProjectionPart {
                    condition: None,
                    count: 1,
                    first_seen: index,
                    cause: None,
                    cause_chain,
                }],
            });
        }
        let mut root = root(&errors);
        let native = root["error_summary"].clone();
        apply(&mut root, &errors).unwrap();
        let rows = root["error_summary"].as_array().unwrap();
        assert_eq!(rows.len(), 5);
        assert_eq!(rows[0]["error_details"]["type"], "AttributeError");
        assert_eq!(rows[3]["error_details"], native[2]["error_details"]);
        assert_eq!(rows[3]["error_details"]["type"], "RequestCancellationError");
        assert_eq!(rows[3]["error_details"]["code"], 499);
        assert_eq!(rows[4]["error_details"], native[3]["error_details"]);
        assert_eq!(rows[4]["error_details"]["type"], "CancelledError");
        assert!(rows[4]["error_details"].get("code").is_none());
        let lineage = root["metadata"]["aiperf_native"]["error_summary_derivations"]
            .as_array()
            .unwrap();
        for entry in &lineage[3..] {
            assert_eq!(entry["basis"], json!({"kind": "unmapped_native_fact"}));
        }
        assert_eq!(
            root["metadata"]["aiperf_native"]["error_summary_native"],
            native
        );
    }
}
