// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Contract tests for the `aiperf.trajectory/1` schema: the schema
//! validates every serialized record the Rust types produce, and it rejects
//! unknown fields and `flatten`-shaped input — as do the serde types.

use serde_json::Value;

use aiperf_core::model::agent::trajectory::BudgetRefusedEvent;
use aiperf_core::model::agent::trajectory::TrajectoryEvent;
use aiperf_core::model::agent::trajectory::TrajectoryRecord;

use crate::kernel_integration::fixtures::{MapResolver, all_variant_records};

fn validator() -> jsonschema::Validator {
    let schema: Value = serde_json::from_str(include_str!(
        "../../../../../../contracts/trajectory/v1/record.schema.json"
    ))
    .expect("the schema is valid JSON");
    jsonschema::validator_for(&schema).expect("the schema compiles")
}

fn serialized_records() -> Vec<(TrajectoryRecord, Value)> {
    let mut resolver = MapResolver::default();
    all_variant_records(&mut resolver)
        .into_iter()
        .map(|record| {
            let json = serde_json::to_value(&record).expect("record serializes");
            (record, json)
        })
        .collect()
}

#[test]
fn every_event_variant_validates_against_the_schema() {
    let validator = validator();
    let records = serialized_records();
    let distinct: std::collections::BTreeSet<&'static str> = records
        .iter()
        .map(|(record, _)| record.event.kind_name())
        .collect();
    assert_eq!(
        distinct.len(),
        14,
        "fixture coverage shrank: {distinct:?} is not all 14 variants"
    );
    for (record, json) in &records {
        if let Err(error) = validator.validate(json) {
            panic!(
                "{} record failed validation: {error}",
                record.event.kind_name()
            );
        }
    }
}

#[test]
fn serde_output_is_byte_stable_through_a_round_trip() {
    for (record, _json) in serialized_records() {
        let bytes = serde_json::to_vec(&record).expect("record serializes");
        let reparsed: TrajectoryRecord = serde_json::from_slice(&bytes).expect("record re-parses");
        let again = serde_json::to_vec(&reparsed).expect("record re-serializes");
        assert_eq!(
            bytes,
            again,
            "round trip changed {}",
            record.event.kind_name()
        );
    }
}

#[test]
fn the_schema_rejects_unknown_fields_at_every_level() {
    let validator = validator();
    for (_record, json) in serialized_records() {
        // Unknown top-level field.
        let mut bad = json.clone();
        bad.as_object_mut()
            .expect("record object")
            .insert("bogus".to_string(), Value::from(0));
        assert!(
            !validator.is_valid(&bad),
            "schema accepted an unknown top-level field"
        );

        // Unknown field inside the event payload object.
        let mut bad = json.clone();
        let event = bad
            .get_mut("event")
            .expect("event field")
            .as_object_mut()
            .expect("event object");
        let payload = event.values_mut().next().expect("one variant payload");
        if let Some(payload) = payload.as_object_mut() {
            payload.insert("bogus".to_string(), Value::from(0));
            assert!(
                !validator.is_valid(&bad),
                "schema accepted an unknown event-payload field"
            );
        }
    }
}

#[test]
fn the_schema_rejects_flatten_shaped_input() {
    let validator = validator();
    for (_record, json) in serialized_records() {
        // A `#[serde(flatten)]`-shaped document: the event's single-key object
        // is merged into the record and the explicit `event` field is dropped.
        let mut flattened = json.as_object().expect("record object").clone();
        let event = flattened.remove("event").expect("event field");
        let (variant, payload) = event
            .as_object()
            .expect("event object")
            .into_iter()
            .next()
            .expect("one variant");
        flattened.insert(variant.clone(), payload.clone());
        let flattened = Value::Object(flattened);
        assert!(
            !validator.is_valid(&flattened),
            "schema accepted a flatten-shaped record: {flattened}"
        );
        assert!(
            serde_json::from_value::<TrajectoryRecord>(flattened.clone()).is_err(),
            "serde accepted a flatten-shaped record"
        );
    }
}

#[test]
fn the_schema_rejects_an_unknown_event_variant() {
    let validator = validator();
    let (_record, json) = serialized_records().into_iter().next().expect("one record");
    let mut bad = json.clone();
    let object = bad.as_object_mut().expect("record object");
    object.insert(
        "event".to_string(),
        serde_json::json!({ "bogus_variant": {} }),
    );
    assert!(!validator.is_valid(&bad), "schema accepted a bogus variant");
    assert!(serde_json::from_value::<TrajectoryRecord>(bad).is_err());
}

#[test]
fn the_schema_rejects_missing_required_fields() {
    let validator = validator();
    for field in ["seq", "path", "at_ns", "event"] {
        let (_record, json) = serialized_records().into_iter().next().expect("one record");
        let mut bad = json.clone();
        bad.as_object_mut().expect("record object").remove(field);
        assert!(
            !validator.is_valid(&bad),
            "schema accepted a record missing {field}"
        );
    }
}

#[test]
fn the_schema_rejects_a_blob_with_unknown_or_crossed_keys() {
    let validator = validator();
    let records = serialized_records();
    // The planned record carries several blobs; corrupt each shape.
    let (_record, json) = records
        .iter()
        .find(|(record, _)| record.event.kind_name() == "model_call_planned")
        .expect("a planned record")
        .clone();

    // Unknown key inside the stored payload object.
    let mut bad = json.clone();
    bad["event"]["model_call_planned"]["sampling"]["stored"]
        .as_object_mut()
        .expect("stored object")
        .insert("bogus".to_string(), Value::from(0));
    assert!(
        !validator.is_valid(&bad),
        "schema accepted a bogus blob key"
    );

    // Both blob arms at once.
    let mut bad = json.clone();
    let event = bad["event"]["model_call_planned"]
        .as_object_mut()
        .expect("event");
    event.insert(
        "sampling".to_string(),
        serde_json::json!({"stored": {"blob_seq": 0, "len": 1}, "elided": {"len": 1}}),
    );
    assert!(
        !validator.is_valid(&bad),
        "schema accepted a blob with both arms"
    );

    // A third, unknown arm.
    let mut bad = json.clone();
    let event = bad["event"]["model_call_planned"]
        .as_object_mut()
        .expect("event");
    event.insert(
        "sampling".to_string(),
        serde_json::json!({"inline": {"len": 1}}),
    );
    assert!(
        !validator.is_valid(&bad),
        "schema accepted an unknown blob arm"
    );
}

#[test]
fn planned_output_cap_is_required_nullable_on_schema_and_serde_routes() {
    let validator = validator();
    let mut record = serialized_records()
        .into_iter()
        .find(|(record, _)| record.event.kind_name() == "model_call_planned")
        .expect("a planned record")
        .1;
    record["event"]["model_call_planned"]["max_output_tokens"] = Value::Null;
    assert!(
        validator.is_valid(&record),
        "schema must accept the authored server-default cap"
    );
    let parsed: TrajectoryRecord = serde_json::from_value(record.clone()).unwrap();
    assert!(matches!(
        &parsed.event,
        TrajectoryEvent::ModelCallPlanned(event) if event.max_output_tokens.is_none()
    ));
    assert_eq!(serde_json::to_value(parsed).unwrap(), record);

    record["event"]["model_call_planned"]
        .as_object_mut()
        .unwrap()
        .remove("max_output_tokens");
    assert!(
        !validator.is_valid(&record),
        "schema must refuse an unauthored output-cap key"
    );
    assert!(serde_json::from_value::<TrajectoryRecord>(record).is_err());
}

#[test]
fn the_schema_rejects_a_zero_nonzero_limit() {
    let validator = validator();
    let records = serialized_records();
    let (_record, json) = records[0].clone();
    let mut bad = json.clone();
    bad["event"]["started"]["limits"]
        .as_object_mut()
        .expect("limits object")
        .insert("model_calls".to_string(), Value::from(0));
    assert!(!validator.is_valid(&bad), "schema accepted model_calls: 0");
    assert!(serde_json::from_value::<TrajectoryRecord>(bad).is_err());
}

#[test]
fn optional_history_and_tool_burst_limits_are_absent_not_null_or_zero() {
    let validator = validator();
    for field in ["history_bytes", "max_tool_calls_per_turn"] {
        let mut good = serialized_records()[0].1.clone();
        good["event"]["started"]["limits"]
            .as_object_mut()
            .unwrap()
            .remove(field);
        assert!(validator.is_valid(&good));
        let parsed: TrajectoryRecord = serde_json::from_value(good.clone()).unwrap();
        assert_eq!(serde_json::to_value(parsed).unwrap(), good);
        for invalid in [Value::Null, Value::from(0)] {
            let mut bad = good.clone();
            bad["event"]["started"]["limits"][field] = invalid;
            assert!(!validator.is_valid(&bad));
            assert!(serde_json::from_value::<TrajectoryRecord>(bad).is_err());
        }
    }
    let mut wider = serialized_records()[0].1.clone();
    wider["event"]["started"]["limits"]["max_tool_calls_per_turn"] = Value::from(300);
    assert!(validator.is_valid(&wider));
    assert!(serde_json::from_value::<TrajectoryRecord>(wider).is_ok());
}

#[test]
fn absent_format_feedback_cap_is_canonical_and_explicit_null_or_zero_is_not() {
    let validator = validator();
    let mut good = serialized_records()[0].1.clone();
    good["event"]["started"]["limits"]
        .as_object_mut()
        .unwrap()
        .remove("consecutive_format_errors");
    assert!(validator.is_valid(&good));
    let parsed: TrajectoryRecord = serde_json::from_value(good.clone()).unwrap();
    assert_eq!(serde_json::to_value(parsed).unwrap(), good);
    for invalid in [Value::Null, Value::from(0), Value::from(256)] {
        let mut bad = good.clone();
        bad["event"]["started"]["limits"]["consecutive_format_errors"] = invalid;
        assert!(!validator.is_valid(&bad));
        assert!(serde_json::from_value::<TrajectoryRecord>(bad).is_err());
    }
}

#[test]
fn the_schema_and_serde_reject_an_unknown_limit_field() {
    let validator = validator();
    let records = serialized_records();
    let (_record, json) = records[0].clone();
    let mut bad = json.clone();
    bad["event"]["started"]["limits"]
        .as_object_mut()
        .expect("limits object")
        .insert("mystery_limit".to_string(), Value::from(1));
    assert!(!validator.is_valid(&bad));
    assert!(serde_json::from_value::<TrajectoryRecord>(bad).is_err());
}

#[test]
fn the_schema_and_serde_reject_unknown_fields_in_nested_stop_reasons() {
    let validator = validator();
    let records = serialized_records();
    // The fixture's stopped record carries stop = harness_fault; inject into
    // the variant object.
    let (_record, stopped) = records
        .iter()
        .find(|(record, _)| record.event.kind_name() == "stopped")
        .expect("a stopped record")
        .clone();
    let mut bad = stopped.clone();
    bad["event"]["stopped"]["stop"]["harness_fault"]
        .as_object_mut()
        .expect("variant object")
        .insert("bogus".to_string(), Value::from(1));
    assert!(
        !validator.is_valid(&bad),
        "schema accepted an unknown stop field"
    );
    assert!(
        serde_json::from_value::<TrajectoryRecord>(bad).is_err(),
        "serde accepted an unknown stop field"
    );

    // A child's stop reason is the same strict enum (here the limit variant).
    let (_record, child_stopped) = records
        .iter()
        .find(|(record, _)| record.event.kind_name() == "child_stopped")
        .expect("a child_stopped record")
        .clone();
    let mut bad = child_stopped.clone();
    bad["event"]["child_stopped"]["stop"]["limit"]
        .as_object_mut()
        .expect("variant object")
        .insert("bogus".to_string(), Value::from(1));
    assert!(
        !validator.is_valid(&bad),
        "schema accepted an unknown child stop field"
    );
    assert!(
        serde_json::from_value::<TrajectoryRecord>(bad).is_err(),
        "serde accepted an unknown child stop field"
    );
}

#[test]
fn running_observations_round_trip_strictly_without_an_exit_assertion() {
    let validator = validator();
    let mut record = serialized_records()
        .into_iter()
        .find(|(record, _)| record.event.kind_name() == "tool_call_completed")
        .unwrap()
        .1;
    record["event"]["tool_call_completed"]["termination"] = serde_json::json!({
        "running": { "after_ns": 60_000_000_000u64 }
    });
    assert!(validator.is_valid(&record));
    let decoded: TrajectoryRecord = serde_json::from_value(record.clone()).unwrap();
    assert_eq!(serde_json::to_value(decoded).unwrap(), record);
    for malformed in [
        serde_json::json!({ "running": null }),
        serde_json::json!({ "running": { "after_ns": 1, "code": 124 } }),
        serde_json::json!({ "running": { "after_ns": -1 } }),
        serde_json::json!({ "running": {} }),
        serde_json::json!({ "running": { "after_ns": 1 }, "exited": { "code": 0 } }),
    ] {
        record["event"]["tool_call_completed"]["termination"] = malformed;
        assert!(!validator.is_valid(&record));
        assert!(serde_json::from_value::<TrajectoryRecord>(record.clone()).is_err());
    }
}

#[test]
fn confirmation_answered_round_trips_as_a_unit_string_only() {
    // The shell presets' unconfirmed double-confirm submit: the record claims
    // no exit, so replay/import can distinguish it from a settling
    // `Exited{0}` submit.
    let validator = validator();
    let mut record = serialized_records()
        .into_iter()
        .find(|(record, _)| record.event.kind_name() == "tool_call_completed")
        .unwrap()
        .1;
    record["event"]["tool_call_completed"]["termination"] =
        Value::String("confirmation_answered".to_string());
    assert!(validator.is_valid(&record));
    let decoded: TrajectoryRecord = serde_json::from_value(record.clone()).unwrap();
    assert_eq!(serde_json::to_value(decoded).unwrap(), record);
    // The derived unit route would also accept the object form; the contract
    // admits only the canonical string.
    record["event"]["tool_call_completed"]["termination"] =
        serde_json::json!({ "confirmation_answered": null });
    assert!(!validator.is_valid(&record));
    assert!(serde_json::from_value::<TrajectoryRecord>(record.clone()).is_err());
}

#[test]
fn the_schema_and_serde_reject_unknown_fields_in_a_tool_termination() {
    let validator = validator();
    let records = serialized_records();
    let (_record, json) = records
        .iter()
        .find(|(record, _)| record.event.kind_name() == "tool_call_completed")
        .expect("a tool_call_completed record")
        .clone();
    let mut bad = json.clone();
    bad["event"]["tool_call_completed"]["termination"]["exited"]
        .as_object_mut()
        .expect("variant object")
        .insert("bogus".to_string(), Value::from(1));
    assert!(
        !validator.is_valid(&bad),
        "schema accepted an unknown termination field"
    );
    assert!(
        serde_json::from_value::<TrajectoryRecord>(bad).is_err(),
        "serde accepted an unknown termination field"
    );
}

#[test]
fn the_schema_and_serde_reject_object_null_unit_variants() {
    let validator = validator();
    let records = serialized_records();
    let find = |kind: &str| {
        records
            .iter()
            .find(|(record, _)| record.event.kind_name() == kind)
            .unwrap_or_else(|| panic!("a {kind} record"))
            .1
            .clone()
    };
    // serde's derived externally tagged unit route also accepts the
    // `{"variant": null}` object shape; the contract admits only the
    // canonical string. Every trajectory-reachable unit-variant position:
    let stopped = find("stopped");
    let tool_completed = find("tool_call_completed");
    let model_completed = find("model_call_completed");
    let waited = find("waited");
    let failed = find("model_call_failed");
    let format_error = find("format_error");
    let child_stopped = find("child_stopped");

    let mut bad_cases = Vec::new();

    let mut bad = stopped.clone();
    bad["event"]["stopped"]["stop"] = serde_json::json!({"submitted": null});
    bad_cases.push(("stop unit variant", bad));

    let mut bad = tool_completed.clone();
    bad["event"]["tool_call_completed"]["termination"] = serde_json::json!({"interrupted": null});
    bad_cases.push(("termination unit variant", bad));

    let mut bad = stopped.clone();
    bad["event"]["stopped"]["stop"] =
        serde_json::json!({"cancelled": {"source": {"operator": null}}});
    bad_cases.push(("nested cancel source unit variant", bad));

    let mut bad = model_completed.clone();
    bad["event"]["model_call_completed"]["finish"] = serde_json::json!({"stop": null});
    bad_cases.push(("finish reason unit variant", bad));

    let mut bad = waited.clone();
    bad["event"]["waited"]["kind"] = serde_json::json!({"queue": null});
    bad_cases.push(("wait kind unit variant", bad));

    let mut bad = failed.clone();
    bad["event"]["model_call_failed"]["class"] = serde_json::json!({"unavailable": null});
    bad_cases.push(("provider failure class unit variant", bad));

    let mut bad = format_error.clone();
    bad["event"]["format_error"]["kind"] = serde_json::json!({"no_tool_call": null});
    bad_cases.push(("format error kind unit variant", bad));

    let mut bad = child_stopped.clone();
    bad["event"]["child_stopped"]["stop"] =
        serde_json::json!({"limit": {"limit": {"model_calls": null}}});
    bad_cases.push(("limit kind unit variant", bad));

    for (label, bad) in bad_cases {
        assert!(
            !validator.is_valid(&bad),
            "schema accepted {label} as an object"
        );
        assert!(
            serde_json::from_value::<TrajectoryRecord>(bad).is_err(),
            "serde accepted {label} as an object"
        );
    }

    // The canonical string forms still decode and validate.
    let mut good = stopped.clone();
    good["event"]["stopped"]["stop"] = Value::String("submitted".to_string());
    assert!(validator.is_valid(&good), "schema rejected string stop");
    serde_json::from_value::<TrajectoryRecord>(good).expect("serde reads string stop");
    let mut good = tool_completed.clone();
    good["event"]["tool_call_completed"]["termination"] = Value::String("interrupted".to_string());
    assert!(
        validator.is_valid(&good),
        "schema rejected string termination"
    );
    serde_json::from_value::<TrajectoryRecord>(good).expect("serde reads string termination");
}

#[test]
fn the_record_decoder_rejects_duplicate_object_members() {
    // Raw text: a parsed Value has already erased the repeats being tested.
    let base = r#"{"seq":1,"path":[],"at_ns":2000000,"event":{"waited":{"kind":"queue","ns":5}}}"#;
    serde_json::from_str::<TrajectoryRecord>(base).expect("canonical record decodes");
    let cases = [
        // A conflicting duplicate scalar member.
        r#"{"seq":1,"path":[],"at_ns":2000000,"event":{"waited":{"kind":"queue","ns":5,"ns":6}}}"#,
        // A duplicate top-level member.
        r#"{"seq":1,"seq":2,"path":[],"at_ns":2000000,"event":{"waited":{"kind":"queue","ns":5}}}"#,
        // A repeated event key shadowing an earlier payload with an unknown
        // field (a last-wins parse would hide it).
        r#"{"seq":1,"path":[],"at_ns":2000000,"event":{"waited":{"bogus":1},"waited":{"kind":"queue","ns":5}}}"#,
    ];
    for dup in cases {
        assert!(
            serde_json::from_str::<TrajectoryRecord>(dup).is_err(),
            "decoder accepted duplicate members: {dup}"
        );
    }
    // Boundary note: the schema route validates post-parse documents, where
    // any compliant parser has already applied its duplicate policy (RFC 8259
    // names are SHOULD-unique; serde_json is last-wins) — duplicate rejection
    // lives in the record decoder, the contract's enforcement point.
    let validator = validator();
    let parsed: Value = serde_json::from_str(cases[0]).expect("JSON parses");
    assert!(
        validator.is_valid(&parsed),
        "the schema validates the post-parse document (duplicate policy is the parser's)"
    );
}

#[test]
fn the_schema_and_serde_reject_a_noncanonical_uuid_and_an_empty_tool_calls() {
    let validator = validator();
    let records = serialized_records();
    let (_record, completed) = records
        .iter()
        .find(|(record, _)| record.event.kind_name() == "model_call_completed")
        .expect("a completed record")
        .clone();

    // UUIDs are canonical lowercase hyphenated on both routes.
    let mut bad = completed.clone();
    bad["event"]["model_call_completed"]["record_uuid"] =
        Value::String("3F6B8A9E-1B2C-4D5E-8F9A-0B1C2D3E4F5A".to_string());
    assert!(
        !validator.is_valid(&bad),
        "schema accepted an uppercase uuid"
    );
    assert!(
        serde_json::from_value::<TrajectoryRecord>(bad).is_err(),
        "serde accepted an uppercase uuid"
    );

    // tool_calls is absent-or-nonempty: serialization omits an empty list,
    // so an explicit empty array is non-canonical; the schema's minItems
    // matches. The same contract binds the format_error event's tool_calls.
    let mut bad = completed.clone();
    bad["event"]["model_call_completed"]
        .as_object_mut()
        .expect("event object")
        .insert("tool_calls".to_string(), Value::Array(Vec::new()));
    assert!(
        !validator.is_valid(&bad),
        "schema accepted an explicit empty tool_calls"
    );
    assert!(
        serde_json::from_value::<TrajectoryRecord>(bad).is_err(),
        "serde accepted an explicit empty tool_calls"
    );

    let (_record, format_error) = records
        .iter()
        .find(|(record, _)| record.event.kind_name() == "format_error")
        .expect("a format_error record")
        .clone();
    let mut bad = format_error.clone();
    bad["event"]["format_error"]
        .as_object_mut()
        .expect("event object")
        .insert("tool_calls".to_string(), Value::Array(Vec::new()));
    assert!(
        !validator.is_valid(&bad),
        "schema accepted an explicit empty format_error.tool_calls"
    );
    assert!(
        serde_json::from_value::<TrajectoryRecord>(bad).is_err(),
        "serde accepted an explicit empty format_error.tool_calls"
    );

    // The retained declared calls ride the retained assembly: tool_calls
    // without message is not a producer-reachable shape, and the schema's
    // dependentRequired refuses it.
    let mut bad = format_error.clone();
    bad["event"]["format_error"]
        .as_object_mut()
        .expect("event object")
        .remove("message");
    assert!(
        bad["event"]["format_error"]
            .as_object()
            .expect("event object")
            .contains_key("tool_calls"),
        "the fixture's format_error carries tool_calls to detach from message"
    );
    assert!(
        !validator.is_valid(&bad),
        "schema accepted format_error.tool_calls without message"
    );
}

#[test]
fn hand_written_canonical_records_validate_and_decode() {
    let validator = validator();
    // Not serializer-generated: these literals are the contract reviewed by
    // hand.
    let cases = [
        r#"{"seq":1,"path":[],"at_ns":2000000,"event":{"waited":{"kind":"queue","ns":5}}}"#,
        r#"{"seq":2,"path":[1],"at_ns":2001000,"event":{"model_call_completed":{"call":0,"message":{"stored":{"blob_seq":0,"len":7}},"finish":"stop","usage":{"prompt_tokens":100,"cached_prompt_tokens":40,"completion_tokens":20},"record_uuid":"3f6b8a9e-1b2c-4d5e-8f9a-0b1c2d3e4f5a"}}}"#,
        r#"{"seq":3,"path":[],"at_ns":2002000,"event":{"stopped":{"stop":"submitted","ledger":{"wall_time_ns":1002000,"queue_ns":5,"provision_ns":0,"backoff_ns":0,"sink_ns":0},"counters":{"model_calls":1,"tool_calls":0,"uncached_input_tokens":60,"cached_input_tokens":40,"output_tokens":20,"format_errors":0}}}}"#,
    ];
    for text in cases {
        let value: Value = serde_json::from_str(text).expect("hand-written record parses");
        assert!(
            validator.is_valid(&value),
            "schema rejected a hand-written canonical record: {text}"
        );
        serde_json::from_str::<TrajectoryRecord>(text)
            .expect("serde rejected a hand-written canonical record");
    }
}

#[test]
fn the_schema_and_serde_reject_positional_array_forms() {
    let validator = validator();
    let records = serialized_records();
    let find = |kind: &str| {
        records
            .iter()
            .find(|(record, _)| record.event.kind_name() == kind)
            .unwrap_or_else(|| panic!("a {kind} record"))
            .1
            .clone()
    };
    // serde's derived struct route also accepts positional arrays, which the
    // schema forbids; the record's canonical-form check rejects them.
    let mut bad_cases = Vec::new();

    let mut bad = find("waited");
    bad["event"]["waited"] = serde_json::json!(["queue", 5]);
    bad_cases.push(("event payload array", bad));

    let mut bad = find("stopped");
    bad["event"]["stopped"]["stop"] = serde_json::json!({"limit": ["model_calls"]});
    bad_cases.push(("stop variant payload array", bad));

    let mut bad = find("tool_call_completed");
    bad["event"]["tool_call_completed"]["termination"] = serde_json::json!({"exited": [0]});
    bad_cases.push(("termination variant payload array", bad));

    let mut bad = find("model_call_completed");
    bad["event"]["model_call_completed"]["usage"] = serde_json::json!([100, 40, 20]);
    bad_cases.push(("usage array", bad));

    bad_cases.push((
        "record array",
        serde_json::json!([4, [], 2_000_000, {"waited": {"kind": "queue", "ns": 5}}]),
    ));

    for (label, bad) in bad_cases {
        assert!(!validator.is_valid(&bad), "schema accepted {label}");
        assert!(
            serde_json::from_value::<TrajectoryRecord>(bad).is_err(),
            "serde accepted {label}"
        );
    }
}

#[test]
fn the_schema_and_serde_reject_an_explicit_null_for_optional_fields() {
    let validator = validator();
    let records = serialized_records();
    // The started record: limits.tool_calls and parent_call are optional.
    let (_record, started) = records[0].clone();
    let mut bad = started.clone();
    bad["event"]["started"]["limits"]
        .as_object_mut()
        .expect("limits object")
        .insert("tool_calls".to_string(), Value::Null);
    assert!(
        !validator.is_valid(&bad),
        "schema accepted tool_calls: null"
    );
    assert!(
        serde_json::from_value::<TrajectoryRecord>(bad).is_err(),
        "serde accepted tool_calls: null"
    );

    let mut bad = started.clone();
    bad["event"]["started"]
        .as_object_mut()
        .expect("started object")
        .insert("parent_call".to_string(), Value::Null);
    assert!(
        !validator.is_valid(&bad),
        "schema accepted parent_call: null"
    );
    assert!(
        serde_json::from_value::<TrajectoryRecord>(bad).is_err(),
        "serde accepted parent_call: null"
    );

    // The planned record: tools is optional.
    let (_record, planned) = records[1].clone();
    let mut bad = planned.clone();
    bad["event"]["model_call_planned"]
        .as_object_mut()
        .expect("planned object")
        .insert("tools".to_string(), Value::Null);
    assert!(!validator.is_valid(&bad), "schema accepted tools: null");
    assert!(
        serde_json::from_value::<TrajectoryRecord>(bad).is_err(),
        "serde accepted tools: null"
    );

    // The format_error record: message, finish and record_uuid are optional.
    let (_record, format_error) = records
        .iter()
        .find(|(record, _)| record.event.kind_name() == "format_error")
        .expect("a format_error record")
        .clone();
    for field in ["message", "finish", "record_uuid"] {
        let mut bad = format_error.clone();
        bad["event"]["format_error"]
            .as_object_mut()
            .expect("format_error object")
            .insert(field.to_string(), Value::Null);
        assert!(
            !validator.is_valid(&bad),
            "schema accepted format_error.{field}: null"
        );
        assert!(
            serde_json::from_value::<TrajectoryRecord>(bad).is_err(),
            "serde accepted format_error.{field}: null"
        );
    }
}

/// The format_error presence matrix on the schema route: `message` and
/// `finish` pair (each requires the other) and `tool_calls` rides the retained
/// assembly, while both earlier shapes — the bare record and the
/// plan-level rejection's `record_uuid`-only form — stay valid, and a
/// retained assembly without the join key stays valid for records without
/// the key. Serde accepts every presence shape: the
/// cross-field rules bind on the schema route only.
#[test]
fn format_error_presence_matrix_binds_on_the_schema_route() {
    let validator = validator();
    let record = |extra: &str| {
        format!(
            r#"{{"seq":2,"path":[],"at_ns":0,"event":{{"format_error":{{"call":0,"kind":"no_tool_call","usage":{{"prompt_tokens":0,"cached_prompt_tokens":0,"completion_tokens":0}}{extra}}}}}}}"#
        )
    };
    let message = r#","message":{"stored":{"blob_seq":4,"len":3}}"#;
    let tool_calls =
        r#","tool_calls":[{"call_id":"t","name":"echo","args":{"stored":{"blob_seq":5,"len":2}}}]"#;
    let finish = r#","finish":"stop""#;
    let uuid = r#","record_uuid":"00000000-0000-0000-0000-000000000000""#;
    let cases = [
        ("bare shape", record(""), true),
        ("plan-level rejection, record_uuid only", record(uuid), true),
        (
            "full retained assembly",
            record(&format!("{message}{tool_calls}{finish}{uuid}")),
            true,
        ),
        (
            "retained assembly without record_uuid",
            record(&format!("{message}{finish}")),
            true,
        ),
        (
            "message without finish",
            record(&format!("{message}{uuid}")),
            false,
        ),
        (
            "finish without message",
            record(&format!("{finish}{uuid}")),
            false,
        ),
        (
            "tool_calls without message",
            record(&format!("{tool_calls}{finish}{uuid}")),
            false,
        ),
    ];
    for (name, text, expect_valid) in cases {
        let value: Value = serde_json::from_str(&text).expect("the fixture parses");
        assert_eq!(
            validator.is_valid(&value),
            expect_valid,
            "schema route: {name}"
        );
        assert!(
            serde_json::from_str::<TrajectoryRecord>(&text).is_ok(),
            "serde route accepts every presence shape: {name}"
        );
    }
}

#[test]
fn budget_refused_round_trips_all_fields_and_accepts_null_optionals() {
    let event = TrajectoryEvent::BudgetRefused(BudgetRefusedEvent {
        cause: "reservation_exceeds_limit".to_string(),
        unit: "output_tokens".to_string(),
        requested: 4_096,
        committed: 12_000,
        limit: Some(16_384),
        remaining: Some(4_384),
    });
    assert_eq!(event.kind_name(), "budget_refused");

    let expected = serde_json::json!({
        "budget_refused": {
            "cause": "reservation_exceeds_limit",
            "unit": "output_tokens",
            "requested": 4_096,
            "committed": 12_000,
            "limit": 16_384,
            "remaining": 4_384,
        }
    });
    let encoded = serde_json::to_value(&event).expect("budget refusal serializes");
    assert_eq!(encoded, expected, "all six payload fields are present");
    let decoded: TrajectoryEvent =
        serde_json::from_value(encoded).expect("budget refusal deserializes");
    assert_eq!(decoded, event);

    let mut nullable = expected;
    nullable["budget_refused"]["limit"] = Value::Null;
    nullable["budget_refused"]["remaining"] = Value::Null;
    let decoded: TrajectoryEvent =
        serde_json::from_value(nullable).expect("null headroom fields deserialize");
    let TrajectoryEvent::BudgetRefused(decoded) = decoded else {
        panic!("budget_refused variant");
    };
    assert_eq!(decoded.limit, None);
    assert_eq!(decoded.remaining, None);
    let encoded = serde_json::to_value(TrajectoryEvent::BudgetRefused(decoded))
        .expect("absent headroom serializes");
    assert_eq!(encoded["budget_refused"]["limit"], Value::Null);
    assert_eq!(encoded["budget_refused"]["remaining"], Value::Null);
    let object = encoded["budget_refused"]
        .as_object()
        .expect("budget refusal payload object");
    assert!(!object.contains_key("limit"));
    assert!(!object.contains_key("remaining"));
}

#[test]
fn a_first_plan_with_host_policy_records_validates_against_the_schema() {
    use aiperf_core::model::agent::trajectory::AgentPath;
    use aiperf_core::model::agent::trajectory::ModelCallIndex;
    use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;

    let mut resolver = MapResolver::default();
    let record = TrajectoryRecord {
        persistence: None,
        seq: 1,
        path: AgentPath::root(),
        at_ns: 0,
        event: TrajectoryEvent::ModelCallPlanned(ModelCallPlannedEvent {
            call: ModelCallIndex::new(0),
            appended: Vec::new(),
            policy_records: vec![resolver.store(bytes::Bytes::from_static(
                b"{\"schema\":\"drax.conversation-elision/1\"}",
            ))],
            tools: None,
            sampling: resolver.store(bytes::Bytes::from_static(b"{}")),
            max_output_tokens: Some(16),
        }),
    };
    let json = serde_json::to_value(&record).expect("record serializes");
    assert!(
        json["event"]["model_call_planned"]["policy_records"]
            .as_array()
            .is_some_and(|records| !records.is_empty()),
        "the fixture must emit the first-plan sidecar: {json}"
    );
    validator().validate(&json).unwrap_or_else(|error| {
        panic!("a first-plan policy_records seed failed validation: {error}")
    });
}

#[test]
fn a_compaction_with_host_policy_records_validates_against_the_schema() {
    // `policy_records` is omitted when empty, so the all-variants fixture never
    // exercises the field and could not catch a schema that rejects it. A
    // host-supplied compaction policy populates it, and that record must still
    // satisfy the published `aiperf.trajectory/1` contract.
    use aiperf_core::model::agent::trajectory::AgentPath;
    use aiperf_core::model::agent::trajectory::CompactionTier;
    use aiperf_core::model::agent::trajectory::CompactionTrigger;
    use aiperf_core::model::agent::trajectory::ContextCompactionEvent;
    use aiperf_core::model::agent::trajectory::Usage;

    let mut resolver = MapResolver::default();
    let record = TrajectoryRecord {
        persistence: None,
        seq: 0,
        path: AgentPath::root(),
        at_ns: 0,
        event: TrajectoryEvent::ContextCompaction(ContextCompactionEvent {
            call: None,
            trigger: CompactionTrigger::ProactiveThreshold,
            tier: CompactionTier::Summarized,
            retained: 2,
            dropped: 1,
            history: vec![
                resolver.store(bytes::Bytes::from_static(b"{\"role\":\"system\"}")),
                resolver.store(bytes::Bytes::from_static(b"{\"role\":\"user\"}")),
            ],
            policy_records: vec![resolver.store(bytes::Bytes::from_static(
                b"{\"schema\":\"drax.conversation-elision/1\"}",
            ))],
            usage: Usage {
                prompt_tokens: 0,
                cached_prompt_tokens: 0,
                completion_tokens: 0,
            },
        }),
    };
    let json = serde_json::to_value(&record).expect("record serializes");
    assert!(
        json["event"]["context_compaction"]["policy_records"]
            .as_array()
            .is_some_and(|records| !records.is_empty()),
        "the fixture must actually emit a nonempty policy_records array: {json}"
    );
    validator()
        .validate(&json)
        .unwrap_or_else(|error| panic!("a record with policy_records failed validation: {error}"));
}
