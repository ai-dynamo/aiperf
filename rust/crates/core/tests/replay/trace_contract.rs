// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The replay trace contract under the replay v1 contract: its fixture decodes
//! through [`ReplayTrace`] and re-encodes byte-identically, and its schema
//! agrees with the serde representation in both directions: every value the
//! vocabulary can write validates, and the inputs the reader refuses are
//! invalid.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;
use std::path::PathBuf;

use aiperf_core::clock::LogicalInstant;
use aiperf_core::config::model::DispatchMode;
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use aiperf_core::model::exchange::measure::ErrorKind;
use aiperf_core::replay::{
    ErrorClass, IdentityPolicy, Observation, ObservationClass, REPLAY_TRACE_VERSION, ReplayContext,
    ReplayTrace, RequestId, RngPolicy, TerminalStatus, Topology,
};
use aiperf_core::rng::RuntimeRngBackend;
use serde_json::{Value, json};

fn contract_path(relative: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../contracts/replay/v1")
        .join(relative)
}

fn fixture_text() -> String {
    std::fs::read_to_string(contract_path("fixtures/minimal-trace.json"))
        .expect("read the minimal replay trace fixture")
}

fn contract_schema() -> Value {
    serde_json::from_str(
        &std::fs::read_to_string(contract_path("replay-trace.schema.json"))
            .expect("read the replay trace schema"),
    )
    .expect("the replay trace schema is JSON")
}

fn validator() -> jsonschema::Validator {
    jsonschema::validator_for(&contract_schema()).expect("the replay trace schema compiles")
}

fn schema_string_set(schema: &Value, pointer: &str) -> BTreeSet<String> {
    let values = schema
        .pointer(pointer)
        .unwrap_or_else(|| panic!("the schema has no list at {pointer}"))
        .as_array()
        .unwrap_or_else(|| panic!("the schema value at {pointer} is not a list"));
    let strings: BTreeSet<String> = values
        .iter()
        .map(|value| {
            value
                .as_str()
                .unwrap_or_else(|| panic!("the schema list at {pointer} contains a non-string"))
                .to_owned()
        })
        .collect();
    assert_eq!(
        strings.len(),
        values.len(),
        "the schema list at {pointer} contains duplicates"
    );
    strings
}

fn serialized_string_set<T: serde::Serialize>(
    values: impl IntoIterator<Item = T>,
) -> BTreeSet<String> {
    values
        .into_iter()
        .map(|value| {
            serde_json::to_value(value)
                .unwrap()
                .as_str()
                .expect("the vocabulary value serializes as a string")
                .to_owned()
        })
        .collect()
}

fn assert_schema_required(schema: &Value, pointer: &str, expected: &[&str]) {
    let actual = schema_string_set(schema, &format!("{pointer}/required"));
    let expected: BTreeSet<String> = expected.iter().map(|field| (*field).to_owned()).collect();
    assert_eq!(
        actual, expected,
        "the schema's required fields at {pointer} differ from the Rust type"
    );
}

fn assert_valid(validator: &jsonschema::Validator, instance: &Value) {
    let errors: Vec<String> = validator
        .iter_errors(instance)
        .map(|error| format!("{} at {}", error, error.instance_path()))
        .collect();
    assert!(errors.is_empty(), "{errors:#?}\n{instance:#}");
}

fn collect_schema_objects<'a>(
    schema: &'a Value,
    pointer: &str,
    objects: &mut BTreeMap<String, &'a Value>,
) {
    match schema {
        Value::Object(members) => {
            if members.get("type").and_then(Value::as_str) == Some("object") {
                objects.insert(pointer.to_owned(), schema);
            }
            for (name, child) in members {
                let escaped = name.replace('~', "~0").replace('/', "~1");
                collect_schema_objects(child, &format!("{pointer}/{escaped}"), objects);
            }
        }
        Value::Array(items) => {
            for (index, child) in items.iter().enumerate() {
                collect_schema_objects(child, &format!("{pointer}/{index}"), objects);
            }
        }
        _ => {}
    }
}

fn object_keys(value: &Value) -> BTreeSet<String> {
    value
        .as_object()
        .expect("the schema or Rust wire value is an object")
        .keys()
        .cloned()
        .collect()
}

#[test]
fn minimal_fixture_decodes_and_reencodes_byte_identically() {
    let text = fixture_text();
    let trace: ReplayTrace = serde_json::from_str(&text).expect("the fixture decodes");
    trace.validate().expect("the fixture is a valid trace");

    assert_eq!(trace.context.trace_version, REPLAY_TRACE_VERSION);
    assert_eq!(trace.context.workload, ArtifactDigest::from_bytes(b""));
    assert_eq!(trace.context.identity, IdentityPolicy::CoordinateV1);
    assert_eq!(trace.observations.len(), 6);
    assert!(
        trace
            .observations
            .windows(2)
            .all(|pair| pair[0].at <= pair[1].at),
        "the fixture is in trace order"
    );

    let encoded = format!("{}\n", serde_json::to_string_pretty(&trace).unwrap());
    assert_eq!(encoded, text, "the fixture is the canonical encoding");
}

#[test]
fn schema_accepts_the_fixture() {
    let fixture: Value = serde_json::from_str(&fixture_text()).unwrap();
    assert_valid(&validator(), &fixture);
}

/// Every value of every vocabulary enum. The `match`es without a wildcard make
/// a new variant a compile error here, so the schema cannot silently miss one.
fn every_error_kind() -> Vec<ErrorKind> {
    let all = vec![
        ErrorKind::Http,
        ErrorKind::Sse,
        ErrorKind::Cancelled,
        ErrorKind::Connect,
        ErrorKind::Protocol,
        ErrorKind::Timeout,
        ErrorKind::SendTimeout,
        ErrorKind::Decode,
        ErrorKind::Other,
        ErrorKind::SseDepthLimit,
        ErrorKind::AwsEventStream,
        ErrorKind::InvalidInferenceResult,
    ];
    for kind in &all {
        match kind {
            ErrorKind::Http
            | ErrorKind::Sse
            | ErrorKind::Cancelled
            | ErrorKind::Connect
            | ErrorKind::Protocol
            | ErrorKind::Timeout
            | ErrorKind::SendTimeout
            | ErrorKind::Decode
            | ErrorKind::Other
            | ErrorKind::SseDepthLimit
            | ErrorKind::AwsEventStream
            | ErrorKind::InvalidInferenceResult => {}
        }
    }
    all
}

fn every_error_class() -> Vec<ErrorClass> {
    let mut all = vec![ErrorClass::ContextOverflow, ErrorClass::KvCapacity];
    all.extend(every_error_kind().into_iter().map(ErrorClass::Transport));
    for class in &all {
        match class {
            ErrorClass::ContextOverflow | ErrorClass::KvCapacity | ErrorClass::Transport(_) => {}
        }
    }
    all
}

fn every_terminal_status() -> [TerminalStatus; 4] {
    let all = [
        TerminalStatus::Completed,
        TerminalStatus::Rejected,
        TerminalStatus::Canceled,
        TerminalStatus::Failed,
    ];
    for status in all {
        match status {
            TerminalStatus::Completed
            | TerminalStatus::Rejected
            | TerminalStatus::Canceled
            | TerminalStatus::Failed => {}
        }
    }
    all
}

fn every_rng_backend() -> [RuntimeRngBackend; 2] {
    let all = [RuntimeRngBackend::Rust, RuntimeRngBackend::Python];
    for backend in all {
        match backend {
            RuntimeRngBackend::Rust | RuntimeRngBackend::Python => {}
        }
    }
    all
}

fn every_identity_policy() -> [IdentityPolicy; 2] {
    let all = [IdentityPolicy::CoordinateV1, IdentityPolicy::Random];
    for identity in all {
        match identity {
            IdentityPolicy::CoordinateV1 | IdentityPolicy::Random => {}
        }
    }
    all
}

fn every_dispatch_mode() -> [DispatchMode; 2] {
    let all = [DispatchMode::Independent, DispatchMode::Centralized];
    for dispatch in all {
        match dispatch {
            DispatchMode::Independent | DispatchMode::Centralized => {}
        }
    }
    all
}

fn every_context() -> Vec<ReplayContext> {
    let mut contexts = Vec::new();
    for backend in every_rng_backend() {
        for identity in every_identity_policy() {
            for dispatch in every_dispatch_mode() {
                contexts.push(ReplayContext {
                    trace_version: REPLAY_TRACE_VERSION,
                    workload: ArtifactDigest::from_bytes(b"prepared input"),
                    seed: u64::MAX,
                    rng: RngPolicy::new(backend),
                    identity,
                    topology: Topology {
                        worker_groups: NonZeroU32::MAX,
                        workers_per_group: NonZeroU32::MIN,
                    },
                    dispatch,
                    origin: LogicalInstant::from_nanos(i64::MIN),
                });
            }
        }
    }
    contexts
}

fn every_observation() -> Vec<Observation> {
    let at = LogicalInstant::from_nanos(i64::MAX);
    let mut classes = vec![
        ObservationClass::Admitted { reused_tokens: 0 },
        ObservationClass::Admitted {
            reused_tokens: u32::MAX,
        },
        ObservationClass::Tokens {
            count: NonZeroU32::MAX,
        },
    ];
    for status in every_terminal_status() {
        classes.push(ObservationClass::Terminal {
            status,
            cached_tokens: None,
            error: None,
        });
        classes.push(ObservationClass::Terminal {
            status,
            cached_tokens: Some(u32::MAX),
            error: None,
        });
        if matches!(status, TerminalStatus::Rejected | TerminalStatus::Failed) {
            for error in every_error_class() {
                classes.push(ObservationClass::Terminal {
                    status,
                    cached_tokens: Some(0),
                    error: Some(error),
                });
            }
        }
    }
    for class in &classes {
        match class {
            ObservationClass::Admitted { .. }
            | ObservationClass::Tokens { .. }
            | ObservationClass::Terminal { .. } => {}
        }
    }
    classes
        .into_iter()
        .enumerate()
        .map(|(index, class)| Observation {
            at,
            request: RequestId::from_uuid(uuid::Uuid::from_u128(u128::MAX - index as u128)),
            class,
        })
        .collect()
}

fn observation_class_required_fields(class: &ObservationClass) -> &'static [&'static str] {
    match class {
        ObservationClass::Admitted { .. } => &["kind", "reused_tokens"],
        ObservationClass::Tokens { .. } => &["kind", "count"],
        ObservationClass::Terminal { .. } => &["kind", "status"],
    }
}

#[test]
fn schema_accepts_every_value_the_vocabulary_writes() {
    let validator = validator();
    for context in every_context() {
        let trace = ReplayTrace {
            context,
            observations: every_observation(),
        };
        let wire = serde_json::to_value(&trace).unwrap();
        assert_valid(&validator, &wire);
        assert_eq!(serde_json::from_value::<ReplayTrace>(wire).unwrap(), trace);
    }
}

#[test]
fn schema_vocabulary_and_required_fields_match_rust_bidirectionally() {
    let schema = contract_schema();
    let unit_error_classes: BTreeSet<String> = every_error_class()
        .into_iter()
        .filter_map(|class| match serde_json::to_value(class).unwrap() {
            Value::String(name) => Some(name),
            Value::Object(_) => None,
            other => panic!("unexpected error class encoding: {other}"),
        })
        .collect();
    let enums = [
        (
            "/$defs/ReplayContext/properties/dispatch/enum",
            serialized_string_set(every_dispatch_mode()),
        ),
        (
            "/$defs/RngPolicy/properties/backend/enum",
            serialized_string_set(every_rng_backend()),
        ),
        (
            "/$defs/IdentityPolicy/enum",
            serialized_string_set(every_identity_policy()),
        ),
        (
            "/$defs/TerminalStatus/enum",
            serialized_string_set(every_terminal_status()),
        ),
        ("/$defs/ErrorClass/oneOf/0/enum", unit_error_classes),
        (
            "/$defs/ErrorClass/oneOf/1/properties/transport/enum",
            serialized_string_set(every_error_kind()),
        ),
    ];
    for (pointer, expected) in enums {
        assert_eq!(
            schema_string_set(&schema, pointer),
            expected,
            "the schema enum at {pointer} differs from the Rust variants"
        );
    }

    let schema_classes = schema
        .pointer("/$defs/ObservationClass/oneOf")
        .and_then(Value::as_array)
        .expect("observation classes are a schema oneOf list");
    let actual_observation_kinds: BTreeSet<String> = schema_classes
        .iter()
        .map(|class| {
            class
                .pointer("/properties/kind/const")
                .and_then(Value::as_str)
                .expect("each observation class has a kind const")
                .to_owned()
        })
        .collect();
    let expected_observation_kinds: BTreeSet<String> = every_observation()
        .into_iter()
        .map(|observation| {
            serde_json::to_value(observation.class).unwrap()["kind"]
                .as_str()
                .unwrap()
                .to_owned()
        })
        .collect();
    assert_eq!(
        actual_observation_kinds, expected_observation_kinds,
        "the schema observation kinds differ from the Rust variants"
    );

    for (pointer, expected) in [
        ("", &["context", "observations"][..]),
        (
            "/$defs/ReplayContext",
            &[
                "trace_version",
                "workload",
                "seed",
                "rng",
                "identity",
                "topology",
                "dispatch",
                "origin",
            ][..],
        ),
        ("/$defs/RngPolicy", &["backend", "algorithm_version"][..]),
        (
            "/$defs/Topology",
            &["worker_groups", "workers_per_group"][..],
        ),
        ("/$defs/Observation", &["at", "request", "class"][..]),
        ("/$defs/ErrorClass/oneOf/1", &["transport"][..]),
    ] {
        assert_schema_required(&schema, pointer, expected);
    }

    for class in [
        ObservationClass::Admitted { reused_tokens: 0 },
        ObservationClass::Tokens {
            count: NonZeroU32::MIN,
        },
        ObservationClass::Terminal {
            status: TerminalStatus::Completed,
            cached_tokens: None,
            error: None,
        },
    ] {
        let wire = serde_json::to_value(class).unwrap();
        let kind = wire["kind"].as_str().unwrap();
        let index = schema_classes
            .iter()
            .position(|candidate| {
                candidate
                    .pointer("/properties/kind/const")
                    .and_then(Value::as_str)
                    == Some(kind)
            })
            .expect("the schema has the Rust observation class");
        assert_schema_required(
            &schema,
            &format!("/$defs/ObservationClass/oneOf/{index}"),
            observation_class_required_fields(&class),
        );
    }
}

#[test]
fn every_schema_object_is_closed_and_matches_serialized_rust_keys() {
    let schema = contract_schema();
    let trace = ReplayTrace {
        context: every_context().remove(0),
        observations: every_observation(),
    };
    let wire = serde_json::to_value(trace).unwrap();
    let observations = wire["observations"].as_array().unwrap();
    let schema_classes = schema
        .pointer("/$defs/ObservationClass/oneOf")
        .and_then(Value::as_array)
        .unwrap();

    let mut expected = BTreeMap::from([
        (String::new(), wire.clone()),
        ("/$defs/ReplayContext".to_owned(), wire["context"].clone()),
        (
            "/$defs/RngPolicy".to_owned(),
            wire["context"]["rng"].clone(),
        ),
        (
            "/$defs/Topology".to_owned(),
            wire["context"]["topology"].clone(),
        ),
        ("/$defs/Observation".to_owned(), observations[0].clone()),
        (
            "/$defs/ErrorClass/oneOf/1".to_owned(),
            serde_json::to_value(ErrorClass::Transport(ErrorKind::Timeout)).unwrap(),
        ),
    ]);
    for kind in ["admitted", "tokens", "terminal"] {
        let class = observations
            .iter()
            .find(|observation| observation["class"]["kind"].as_str() == Some(kind))
            .unwrap_or_else(|| panic!("the Rust examples include {kind}"))["class"]
            .clone();
        let index = schema_classes
            .iter()
            .position(|class| class["properties"]["kind"]["const"].as_str() == Some(kind))
            .unwrap_or_else(|| panic!("the schema includes {kind}"));
        expected.insert(format!("/$defs/ObservationClass/oneOf/{index}"), class);
    }

    let mut actual = BTreeMap::new();
    collect_schema_objects(&schema, "", &mut actual);
    assert_eq!(
        actual.keys().collect::<BTreeSet<_>>(),
        expected.keys().collect::<BTreeSet<_>>(),
        "the schema object set differs from the objects serialized by Rust"
    );
    for (pointer, rust) in expected {
        let schema_object = actual[&pointer];
        assert_eq!(
            schema_object["additionalProperties"],
            Value::Bool(false),
            "the schema object at {pointer} permits unknown fields"
        );
        assert_eq!(
            object_keys(&schema_object["properties"]),
            object_keys(&rust),
            "the schema properties at {pointer} differ from the serialized Rust keys"
        );
    }
}

#[test]
fn absent_optional_terminal_fields_read_as_null_under_both() {
    let mut fixture: Value = serde_json::from_str(&fixture_text()).unwrap();
    let class = fixture["observations"][4]["class"].as_object_mut().unwrap();
    class.remove("cached_tokens");
    class.remove("error");
    assert_valid(&validator(), &fixture);
    let trace: ReplayTrace = serde_json::from_value(fixture).unwrap();
    assert_eq!(
        trace.observations[4].class,
        ObservationClass::Terminal {
            status: TerminalStatus::Rejected,
            cached_tokens: None,
            error: None,
        }
    );
}

type MalformedTraceCase = (&'static str, fn(&mut Value));

#[test]
fn schema_and_reader_refuse_the_same_malformed_traces() {
    let validator = validator();
    let fixture: Value = serde_json::from_str(&fixture_text()).unwrap();
    let cases: [MalformedTraceCase; 18] = [
        ("another trace version", |trace| {
            trace["context"]["trace_version"] = json!(REPLAY_TRACE_VERSION + 1);
        }),
        ("a missing RNG algorithm version", |trace| {
            trace["context"]["rng"]
                .as_object_mut()
                .unwrap()
                .remove("algorithm_version");
        }),
        ("a zero RNG algorithm version", |trace| {
            trace["context"]["rng"]["algorithm_version"] = json!(0);
        }),
        ("a negative seed", |trace| {
            trace["context"]["seed"] = json!(-1);
        }),
        ("an instant past i64::MAX", |trace| {
            trace["observations"][0]["at"] = json!(i64::MAX as u64 + 1);
        }),
        ("an unknown context field", |trace| {
            trace["context"]["clock"] = json!("wall");
        }),
        ("an unknown top-level field", |trace| {
            trace["diagnostics"] = json!([]);
        }),
        ("a missing context field", |trace| {
            trace["context"].as_object_mut().unwrap().remove("origin");
        }),
        ("an uppercase workload digest", |trace| {
            let digest = trace["context"]["workload"].as_str().unwrap();
            trace["context"]["workload"] = json!(digest.to_uppercase());
        }),
        ("a zero-worker topology", |trace| {
            trace["context"]["topology"]["workers_per_group"] = json!(0);
        }),
        ("an empty token delivery", |trace| {
            trace["observations"][1]["class"]["count"] = json!(0);
        }),
        ("reused tokens past u32::MAX", |trace| {
            trace["observations"][0]["class"]["reused_tokens"] = json!(u32::MAX as u64 + 1);
        }),
        ("an unknown class field", |trace| {
            trace["observations"][1]["class"]["token_ids"] = json!([7]);
        }),
        ("an unknown class kind", |trace| {
            trace["observations"][0]["class"]["kind"] = json!("first_token");
        }),
        ("a completed terminal with an error", |trace| {
            trace["observations"][3]["class"]["error"] = json!("context_overflow");
        }),
        ("a canceled terminal with an error", |trace| {
            trace["observations"][3]["class"]["status"] = json!("canceled");
            trace["observations"][3]["class"]["error"] = json!("context_overflow");
        }),
        ("an unknown transport error kind", |trace| {
            trace["observations"][5]["class"]["error"] = json!({"transport": "timeout"});
        }),
        ("a request that is not a UUID", |trace| {
            trace["observations"][0]["request"] = json!("request-1");
        }),
    ];
    for (case, mutate) in cases {
        let mut trace = fixture.clone();
        mutate(&mut trace);
        assert!(
            !validator.is_valid(&trace),
            "the schema accepts {case}: {trace:#}"
        );
        assert!(
            serde_json::from_value::<ReplayTrace>(trace).is_err(),
            "the reader accepts {case}"
        );
    }
}

#[test]
fn schema_and_reader_refuse_a_seed_past_u64_max() {
    let oversized = fixture_text().replacen("\"seed\": 42", "\"seed\": 18446744073709551616", 1);
    assert!(oversized.contains("\"seed\": 18446744073709551616"));
    let wire: Value = serde_json::from_str(&oversized).expect("the oversized seed remains JSON");
    assert!(
        !validator().is_valid(&wire),
        "the schema accepts a seed of 2^64: {wire:#}"
    );
    assert!(
        serde_json::from_str::<ReplayTrace>(&oversized).is_err(),
        "the reader accepts a seed of 2^64"
    );
}
