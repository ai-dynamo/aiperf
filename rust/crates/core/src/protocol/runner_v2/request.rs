// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Strict authored runner-v2 request and canonical benchmark-run codecs.
//!
//! The native profile layer performs structural Config-v2 expansion and
//! serializes one authored run. The selected runner still owns component
//! discovery, preparation, execution, and reporting.

use std::sync::OnceLock;

use anyhow::{Result, anyhow, bail, ensure};
use serde::ser::{SerializeMap, SerializeStruct};
use serde::{Deserialize, Serialize, Serializer};
use serde_json::{Map, Value};

use crate::config::decode_diagnostics::is_benchmark_run_open_map_field;
use crate::config::model::BenchmarkRun;
use crate::model::exchange::diagnostics::diagnostic_from_path_error_with;

/// Authored runner protocol version.
pub const PROTOCOL_V2: u32 = 2;

/// The closed, versioned stdin request for one direct benchmark run.
///
/// The child selects its operation from argv; this wrapper deliberately carries
/// no operation field.
///
/// `Clone` is derived for the producer's in-process edits — the native parent
/// mints a run-scoped `execution_nonce` into the dataset options of a
/// `generated_agent` run before it serializes this request. Deriving it does
/// not touch the wire contract; the manual [`Serialize`] impl below is
/// unaffected.
///
/// **Residual:** the derived `Deserialize` impl is still reachable directly.
/// Redaction is applied by [`decode_run_request_v2`] and
/// [`decode_direct_benchmark_run`], which route through
/// `decode_typed_wire_value`; a future caller that deserializes this type
/// straight from `serde_json` would get `serde`'s raw message, which embeds
/// the offending value. Keep every wire decode on the helper.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunRequestV2 {
    /// Wire protocol discriminator; it must equal [`PROTOCOL_V2`].
    pub protocol_version: u32,
    /// Canonical benchmark run supplied by the producer.
    pub run: BenchmarkRun,
}

impl Serialize for RunRequestV2 {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.validate_protocol_version()
            .map_err(serde::ser::Error::custom)?;
        // Canonicalize/validate once (this is what rejects missing required
        // fields), then emit the surgery'd copy with raw records text intact.
        let surgery = direct_benchmark_run_value(&self.run).map_err(serde::ser::Error::custom)?;
        let mut state = serializer.serialize_struct("RunRequestV2", 2)?;
        state.serialize_field("protocol_version", &self.protocol_version)?;
        state.serialize_field(
            "run",
            &CanonicalDirectRun {
                surgery: &surgery,
                run: &self.run,
            },
        )?;
        state.end()
    }
}

/// Canonical direct-wire form of one run: the surgery'd canonicalization copy
/// (`direct_benchmark_run_value`, whose required-key/null/empty insertions and
/// validation have already run) with one exception — `cfg.datasets` is written
/// from the typed run so each file dataset's retained raw `records` text is
/// emitted verbatim (a `Value` cannot hold identifiers wider than 64 bits).
struct CanonicalDirectRun<'a> {
    /// The canonicalized run projection (owns the surgery result).
    surgery: &'a Value,
    run: &'a BenchmarkRun,
}

impl Serialize for CanonicalDirectRun<'_> {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let object = self
            .surgery
            .as_object()
            .ok_or_else(|| serde::ser::Error::custom("canonical direct run must be an object"))?;
        let mut map = serializer.serialize_map(None)?;
        for (key, value) in object {
            if key == "cfg" {
                map.serialize_entry(
                    key,
                    &CanonicalDirectCfg {
                        surgery: value,
                        datasets: self.run.cfg.datasets.as_deref(),
                    },
                )?;
            } else {
                map.serialize_entry(key, value)?;
            }
        }
        map.end()
    }
}

struct CanonicalDirectCfg<'a> {
    surgery: &'a Value,
    datasets: Option<&'a [crate::config::model::dataset::Dataset]>,
}

impl Serialize for CanonicalDirectCfg<'_> {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let object = self
            .surgery
            .as_object()
            .ok_or_else(|| serde::ser::Error::custom("canonical direct cfg must be an object"))?;
        let mut map = serializer.serialize_map(None)?;
        for (key, value) in object {
            if key == "datasets" {
                map.serialize_entry(key, &self.datasets.unwrap_or_default())?;
            } else {
                map.serialize_entry(key, value)?;
            }
        }
        map.end()
    }
}

const REQUIRED_DIRECT_CONFIG_FIELDS: &[&str] = &[
    "models",
    "endpoint",
    "tokenizer",
    "transport",
    "runtime",
    "metrics",
    "artifacts",
    "datasets",
    "phases",
    "export",
    "gpu_telemetry",
    "server_metrics",
    "network_latency",
    "accuracy",
    "agent",
    "endpoint_profiles",
    "scenario",
    "replay_engine",
    "burst_phase_starts",
    "system_idle_gap_cap_seconds",
    "ignore_trace_delays",
    "trajectory_start_min_ratio",
    "trajectory_start_max_ratio",
    "unsafe_override",
];

/// Required direct-config fields that may still carry an explicit `null`.
///
/// Kept in step with `benchmark-run.schema.json`, where
/// exactly these properties carry an `anyOf` null branch;
/// `direct_config_required_field_inventory_matches_the_generated_schema`
/// asserts the two agree. `datasets` is deliberately absent: the authoring
/// model is `list[DatasetConfig]` with `default_factory=list`, so an absent
/// dataset section is the empty list, never `null`.
const NULLABLE_REQUIRED_DIRECT_CONFIG_FIELDS: &[&str] = &[
    "tokenizer",
    "accuracy",
    "agent",
    "scenario",
    "replay_engine",
    "burst_phase_starts",
    "system_idle_gap_cap_seconds",
];

impl RunRequestV2 {
    /// Verify the direct-request version after strict decoding.
    pub fn validate_protocol_version(&self) -> Result<()> {
        ensure!(
            self.protocol_version == PROTOCOL_V2,
            "runner protocol {} is unsupported; expected {PROTOCOL_V2}",
            self.protocol_version
        );
        Ok(())
    }
}

/// Refuse ambiguous control members, but not authored raw record members.
///
/// Run after the whole-input JSON gate, which owns syntax, numeric and depth
/// validation even inside records. This streaming scan retains only the keys
/// of objects on the current path; it never builds a second value tree.
fn reject_duplicate_json_members(input: &[u8], root: ProbeRoot) -> Result<()> {
    use serde::de::DeserializeSeed;

    let scope = match root {
        ProbeRoot::Request => DuplicateScope::Request,
        ProbeRoot::Run => DuplicateScope::Run,
    };
    let mut deserializer = serde_json::Deserializer::from_slice(input);
    ensure!(
        scope.deserialize(&mut deserializer).is_ok() && deserializer.end().is_ok(),
        "direct JSON input contains a duplicate object member"
    );
    Ok(())
}

/// Only the exact envelope path may reach a raw records payload. A matching
/// key under an open map, or through the wrong container shape, grants nothing.
#[derive(Clone, Copy)]
enum DuplicateScope {
    Request,
    Run,
    Cfg,
    Datasets,
    Dataset,
    Other,
}

impl<'de> serde::de::DeserializeSeed<'de> for DuplicateScope {
    type Value = ();

    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> serde::de::Visitor<'de> for DuplicateScope {
    type Value = ();

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("unambiguous direct JSON control members")
    }

    fn visit_bool<E>(self, _: bool) -> Result<(), E> {
        Ok(())
    }

    fn visit_i64<E>(self, _: i64) -> Result<(), E> {
        Ok(())
    }

    fn visit_u64<E>(self, _: u64) -> Result<(), E> {
        Ok(())
    }

    fn visit_f64<E>(self, _: f64) -> Result<(), E> {
        Ok(())
    }

    fn visit_str<E>(self, _: &str) -> Result<(), E> {
        Ok(())
    }

    fn visit_unit<E>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut items: A) -> Result<(), A::Error> {
        let child = match self {
            Self::Datasets => Self::Dataset,
            _ => Self::Other,
        };
        while items.next_element_seed(child)?.is_some() {}
        Ok(())
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(self, mut members: A) -> Result<(), A::Error> {
        let mut names = std::collections::HashSet::new();
        while let Some(name) = members.next_key::<String>()? {
            if !names.insert(name.clone()) {
                return Err(serde::de::Error::custom("duplicate object member"));
            }
            // Check the selector itself before skipping its value. In
            // particular, repeated records/datasets/cfg/run are still refused.
            if matches!(self, Self::Dataset) && name == "records" {
                members.next_value::<serde::de::IgnoredAny>()?;
            } else {
                let child = match (self, name.as_str()) {
                    (Self::Request, "run") => Self::Run,
                    (Self::Run, "cfg") => Self::Cfg,
                    (Self::Cfg, "datasets") => Self::Datasets,
                    _ => Self::Other,
                };
                members.next_value_seed(child)?;
            }
        }
        Ok(())
    }
}

/// Strict-decode one direct benchmark request without probing or reserializing it.
pub fn decode_run_request_v2(input: &[u8]) -> Result<RunRequestV2> {
    let mut value: Value = serde_json::from_slice(input)
        .map_err(|error| anyhow!("direct run request failed the JSON wire contract: {error}"))?;
    reject_duplicate_json_members(input, ProbeRoot::Request)?;
    normalize_direct_wire_value(&mut value, DirectWireSchemaRoot::Request)?;
    let mut request: RunRequestV2 =
        decode_typed_wire_value(&value, "direct run request failed the typed wire contract")?;
    validate_direct_benchmark_run_value(
        value
            .get("run")
            .ok_or_else(|| anyhow!("direct run request is missing field `run`"))?,
    )?;
    // The parsed tree is dead from here on; release it before the records
    // probe re-reads `input`, so the probe's copy of every dataset's
    // `records` text never coexists with the tree at the decode's peak.
    drop(value);
    request.validate_protocol_version()?;
    reattach_raw_records(
        input,
        request.run.cfg.datasets.as_deref_mut(),
        ProbeRoot::Request,
    )?;
    Ok(request)
}

/// Strict-decode one controller-authored bare worker-group run.
///
/// No production path calls this today: with [`encode_direct_benchmark_run`]
/// it is a codec pair exercised by the distributed controller's tests and by
/// this crate's own round-trip and refusal tests. The production
/// direct-request entry point is [`decode_run_request_v2`], reached by
/// `--execute-v2` and `--validate-v2` and by Config-v2 analysis in
/// `aiperf`; the public controller role decodes its `--benchmark-run`
/// file with its own bare-run decoder there. A peak-memory figure measured
/// through the binary therefore measures [`decode_run_request_v2`], not this
/// function.
pub fn decode_direct_benchmark_run(input: &[u8]) -> Result<BenchmarkRun> {
    let mut value: Value = serde_json::from_slice(input)
        .map_err(|error| anyhow!("direct benchmark run failed the JSON wire contract: {error}"))?;
    reject_duplicate_json_members(input, ProbeRoot::Run)?;
    normalize_direct_wire_value(&mut value, DirectWireSchemaRoot::BenchmarkRun)?;
    let mut run: BenchmarkRun = decode_typed_wire_value(
        &value,
        "direct benchmark run failed the typed wire contract",
    )?;
    validate_direct_benchmark_run_value(&value)?;
    // Release the parsed tree before the records probe re-reads `input`, as
    // `decode_run_request_v2` does.
    drop(value);
    reattach_raw_records(input, run.cfg.datasets.as_deref_mut(), ProbeRoot::Run)?;
    Ok(run)
}

/// Strict typed decode of one normalized wire value into `T`, reporting a
/// closed, value-free refusal.
///
/// The request carries endpoint credentials and other authored literals, and
/// `serde_json`'s own typed message embeds the offending value
/// (`invalid type: string "sk-...", expected ...`) and, for
/// `deny_unknown_fields`, the authored key. The refusal therefore reports
/// only the diagnostic the controller's bare-run decode already uses: the
/// field path (open-map keys redacted to `*`), the closed error kind, and a
/// static elaboration — never the authored text.
fn decode_typed_wire_value<T>(value: &Value, context: &str) -> Result<T>
where
    T: serde::de::DeserializeOwned,
{
    // Decode from a borrowed `&Value`: `serde_json` implements `Deserializer`
    // for it with the same value semantics and the same error text as the
    // owned form, so this is behaviour-identical to decoding `value.clone()`
    // and does not duplicate the parsed tree. The clone is a full second copy
    // of every node, and the tree is far larger than the frame that produced
    // it (a node-dense frame at the 64 MiB stdin bound materialises gigabytes),
    // so the duplicate is a real peak-memory cost at this boundary.
    let decoded: std::result::Result<T, _> = serde_path_to_error::deserialize(value);
    match decoded {
        Ok(decoded) => Ok(decoded),
        Err(error) => {
            // A hand-written decoder (the `Phase` discriminator) buffers its
            // input, so the tracker cannot name the failing member; recover
            // the field and expected type from its structured, value-free
            // message.
            let custom = crate::config::decode_diagnostics::custom_field_diagnostic(
                &error.inner().to_string(),
            );
            let diagnostic =
                diagnostic_from_path_error_with(&error, is_benchmark_run_open_map_field, custom);
            let code = serde_json::to_value(diagnostic.code)
                .ok()
                .and_then(|code| code.as_str().map(str::to_owned))
                .unwrap_or_else(|| "invalid".to_owned());
            let path = if diagnostic.path.is_empty() {
                "<root>"
            } else {
                diagnostic.path.as_str()
            };
            let detail = diagnostic
                .message
                .as_deref()
                .map_or_else(String::new, |message| format!(" ({message})"));
            bail!("{context}: {code} at `{path}`{detail}");
        }
    }
}

/// The wire shape the records probe descends into. The control-member scan
/// has already refused ambiguous envelope selectors; only the contents of a
/// dataset's raw records payload may contain duplicate members.
#[derive(Default)]
struct RecordsProbe {
    cfg: CfgProbe,
}

impl<'de> Deserialize<'de> for RecordsProbe {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct ProbeVisitor;
        impl<'de> serde::de::Visitor<'de> for ProbeVisitor {
            type Value = RecordsProbe;
            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a benchmark run object")
            }
            fn visit_map<A>(self, mut map: A) -> std::result::Result<RecordsProbe, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut cfg = None;
                while let Some(key) = map.next_key::<String>()? {
                    if key == "cfg" {
                        cfg = Some(map.next_value::<Box<serde_json::value::RawValue>>()?);
                    } else {
                        map.next_value::<serde::de::IgnoredAny>()?;
                    }
                }
                let cfg = cfg
                    .map(|raw| serde_json::from_str::<CfgProbe>(raw.get()))
                    .transpose()
                    .map_err(serde::de::Error::custom)?
                    .unwrap_or_default();
                Ok(RecordsProbe { cfg })
            }
        }
        deserializer.deserialize_map(ProbeVisitor)
    }
}

#[derive(Default)]
struct RequestProbe {
    run: RecordsProbe,
}

impl<'de> Deserialize<'de> for RequestProbe {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct ProbeVisitor;
        impl<'de> serde::de::Visitor<'de> for ProbeVisitor {
            type Value = RequestProbe;
            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a direct run request object")
            }
            fn visit_map<A>(self, mut map: A) -> std::result::Result<RequestProbe, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut run = None;
                while let Some(key) = map.next_key::<String>()? {
                    if key == "run" {
                        run = Some(map.next_value::<Box<serde_json::value::RawValue>>()?);
                    } else {
                        map.next_value::<serde::de::IgnoredAny>()?;
                    }
                }
                let run = run
                    .map(|raw| serde_json::from_str::<RecordsProbe>(raw.get()))
                    .transpose()
                    .map_err(serde::de::Error::custom)?
                    .unwrap_or_default();
                Ok(RequestProbe { run })
            }
        }
        deserializer.deserialize_map(ProbeVisitor)
    }
}

#[derive(Default)]
struct CfgProbe {
    datasets: Vec<DatasetProbe>,
}

impl<'de> Deserialize<'de> for CfgProbe {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct ProbeVisitor;
        impl<'de> serde::de::Visitor<'de> for ProbeVisitor {
            type Value = CfgProbe;
            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a benchmark config object")
            }
            fn visit_map<A>(self, mut map: A) -> std::result::Result<CfgProbe, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut datasets = None;
                while let Some(key) = map.next_key::<String>()? {
                    if key == "datasets" {
                        datasets = Some(map.next_value::<Box<serde_json::value::RawValue>>()?);
                    } else {
                        map.next_value::<serde::de::IgnoredAny>()?;
                    }
                }
                let datasets = datasets
                    .map(|raw| serde_json::from_str::<Option<Vec<DatasetProbe>>>(raw.get()))
                    .transpose()
                    .map_err(serde::de::Error::custom)?
                    .flatten()
                    .unwrap_or_default();
                Ok(CfgProbe { datasets })
            }
        }
        deserializer.deserialize_map(ProbeVisitor)
    }
}

/// One dataset's unambiguous `records` member, captured as exact wire text.
/// Every other member is skipped: the whole-input JSON and control-member
/// gates run before this probe, so ignored members were already validated.
#[derive(Default)]
struct DatasetProbe {
    records: Option<Box<serde_json::value::RawValue>>,
}

impl<'de> Deserialize<'de> for DatasetProbe {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct ProbeVisitor;
        impl<'de> serde::de::Visitor<'de> for ProbeVisitor {
            type Value = DatasetProbe;
            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a dataset object")
            }
            fn visit_map<A>(self, mut map: A) -> std::result::Result<DatasetProbe, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut records = None;
                while let Some(key) = map.next_key::<String>()? {
                    if key == "records" {
                        records = map.next_value::<Option<Box<serde_json::value::RawValue>>>()?;
                    } else {
                        map.next_value::<serde::de::IgnoredAny>()?;
                    }
                }
                Ok(DatasetProbe { records })
            }
        }
        deserializer.deserialize_map(ProbeVisitor)
    }
}

enum ProbeRoot {
    Request,
    Run,
}

/// Re-attach each dataset's exact authored `records` text from the original
/// wire bytes. The typed decode reads the normalized `Value`, whose number
/// domain is 64-bit + f64 — recorded identifiers wider than that would round
/// — while the original bytes carry the exact lexemes. Normalization only
/// renames map keys and never reorders the datasets array, so index-addressed
/// re-attach is exact.
fn reattach_raw_records(
    input: &[u8],
    datasets: Option<&mut [crate::config::model::dataset::Dataset]>,
    root: ProbeRoot,
) -> Result<()> {
    // A run without a classic dataset section has nothing to re-attach, so it
    // never pays for a second whole-frame parse. Skipping the probe also skips
    // its error arm, but cannot hide a distinct valid-input refusal: the same
    // bytes already passed JSON parsing, and no dataset records remain to probe.
    let Some(datasets) = datasets else {
        return Ok(());
    };
    let probes = match root {
        ProbeRoot::Request => serde_json::from_slice::<RequestProbe>(input)
            .map(|probe| probe.run.cfg.datasets)
            .map_err(|error| anyhow!("direct wire records probe failed: {error}"))?,
        ProbeRoot::Run => serde_json::from_slice::<RecordsProbe>(input)
            .map(|probe| probe.cfg.datasets)
            .map_err(|error| anyhow!("direct wire records probe failed: {error}"))?,
    };
    for (dataset, probe) in datasets.iter_mut().zip(probes) {
        if let Some(records) = probe.records
            && let crate::config::model::dataset::Dataset::File(file) = dataset
        {
            file.records = Some(records);
        }
    }
    Ok(())
}

enum DirectWireSchemaRoot {
    Request,
    BenchmarkRun,
}

static DIRECT_WIRE_SCHEMA: OnceLock<std::result::Result<Value, String>> = OnceLock::new();

/// Normalize declared closed DTO keys while preserving every open payload map.
///
/// The generated direct schema is the inventory of fields that may be rewritten.
/// It intentionally does not recurse into maps without declared properties, such
/// as endpoint extras, template variables, and factory-owned JSON values.
fn normalize_direct_wire_value(value: &mut Value, root: DirectWireSchemaRoot) -> Result<()> {
    let schema = DIRECT_WIRE_SCHEMA
        .get_or_init(|| {
            serde_json::from_str(include_str!(
                "../../../../../contracts/runner/v2/benchmark-run.schema.json"
            ))
            .map_err(|error| error.to_string())
        })
        .as_ref()
        .map_err(|error| anyhow!("embedded direct wire schema is invalid: {error}"))?;
    let root_schema = match root {
        DirectWireSchemaRoot::Request => schema,
        DirectWireSchemaRoot::BenchmarkRun => schema
            .get("$defs")
            .and_then(|definitions| definitions.get("BenchmarkRun"))
            .ok_or_else(|| anyhow!("embedded direct wire schema is missing BenchmarkRun"))?,
    };
    normalize_direct_wire_value_with_schemas(value, &[root_schema], schema)
}

fn normalize_direct_wire_value_with_schemas(
    value: &mut Value,
    schemas: &[&Value],
    root_schema: &Value,
) -> Result<()> {
    let mut expanded = Vec::new();
    for schema in schemas {
        expand_direct_wire_schema(schema, root_schema, &mut expanded)?;
    }

    if let Value::Array(values) = value {
        let item_schemas = expanded
            .iter()
            .filter_map(|schema| schema.get("items"))
            .collect::<Vec<_>>();
        if !item_schemas.is_empty() {
            for item in values {
                normalize_direct_wire_value_with_schemas(item, &item_schemas, root_schema)?;
            }
        }
        return Ok(());
    }

    let Value::Object(object) = value else {
        return Ok(());
    };

    let mut renames = Vec::new();
    for schema in &expanded {
        let Some(properties) = schema.get("properties").and_then(Value::as_object) else {
            continue;
        };
        let Some(constraints) = schema.get("allOf").and_then(Value::as_array) else {
            continue;
        };
        for constraint in constraints {
            let Some(fields) = constraint
                .get("not")
                .and_then(|not| not.get("required"))
                .and_then(Value::as_array)
            else {
                continue;
            };
            let [snake, camel] = fields.as_slice() else {
                continue;
            };
            let (Some(snake), Some(camel)) = (snake.as_str(), camel.as_str()) else {
                continue;
            };
            if properties.contains_key(snake)
                && properties.contains_key(camel)
                && object.contains_key(camel)
            {
                ensure!(
                    !object.contains_key(snake),
                    "direct wire field has duplicate spellings `{snake}` and `{camel}`"
                );
                renames.push((camel.to_owned(), snake.to_owned()));
            }
        }
    }
    for (camel, snake) in renames {
        if let Some(value) = object.remove(&camel) {
            object.insert(snake, value);
        }
    }

    let keys = object.keys().cloned().collect::<Vec<_>>();
    for key in keys {
        let mut child_schemas = Vec::new();
        for schema in &expanded {
            let properties = schema.get("properties").and_then(Value::as_object);
            if let Some(child) = properties.and_then(|properties| properties.get(&key)) {
                child_schemas.push(child);
            } else if let Some(child) = schema
                .get("additionalProperties")
                .filter(|additional| additional.is_object())
            {
                child_schemas.push(child);
            }
        }
        if !child_schemas.is_empty() {
            let child = object.get_mut(&key).ok_or_else(|| {
                anyhow!("direct wire field disappeared during normalization: {key}")
            })?;
            normalize_direct_wire_value_with_schemas(child, &child_schemas, root_schema)?;
        }
    }
    Ok(())
}

fn expand_direct_wire_schema<'a>(
    schema: &'a Value,
    root_schema: &'a Value,
    expanded: &mut Vec<&'a Value>,
) -> Result<()> {
    if let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
        let name = reference
            .strip_prefix("#/$defs/")
            .ok_or_else(|| anyhow!("unsupported direct wire schema reference: {reference}"))?;
        let referenced = root_schema
            .get("$defs")
            .and_then(|definitions| definitions.get(name))
            .ok_or_else(|| anyhow!("direct wire schema reference is missing: {reference}"))?;
        return expand_direct_wire_schema(referenced, root_schema, expanded);
    }

    expanded.push(schema);
    for keyword in ["allOf", "anyOf", "oneOf"] {
        if let Some(branches) = schema.get(keyword).and_then(Value::as_array) {
            for branch in branches {
                expand_direct_wire_schema(branch, root_schema, expanded)?;
            }
        }
    }
    Ok(())
}

/// Serialize one controller-authored bare worker-group run in canonical direct form.
///
/// Test-only in practice, like its [`decode_direct_benchmark_run`] pair: no
/// production path calls it today.
pub fn encode_direct_benchmark_run(run: &BenchmarkRun) -> Result<Vec<u8>> {
    let surgery = direct_benchmark_run_value(run)?;
    serde_json::to_vec(&CanonicalDirectRun {
        surgery: &surgery,
        run,
    })
    .map_err(|error| anyhow!("serializing canonical direct benchmark run: {error}"))
}

/// Validate one authored run against the direct protocol-v2 framing contract
/// without emitting a frame.
///
/// [`RunRequestV2`]'s serializer runs exactly this function, and both strict
/// decoders share its `validate_direct_benchmark_run_value` core — they call
/// that directly on the raw decoded value, so a check added to the
/// encode-side surgery here is **not** automatically enforced on decode.
/// This is the single definition of "may this run be framed?". The
/// authoring surfaces call it too: a preview (`config validate`,
/// `config expand`, `profile --show-env`) must never accept a run that
/// execution refuses, and `profile` must refuse before it spawns its
/// `--execute-v2` child rather than at the first frame write. A surface that
/// restated the rule instead of calling this would drift from the wire.
pub fn validate_run_request_v2(request: &RunRequestV2) -> Result<()> {
    request.validate_protocol_version()?;
    direct_benchmark_run_value(&request.run).map(|_| ())
}

fn validate_direct_benchmark_run_value(run: &Value) -> Result<()> {
    let cfg = run
        .as_object()
        .and_then(|run| run.get("cfg"))
        .and_then(Value::as_object)
        .ok_or_else(|| anyhow!("direct benchmark run field `cfg` must be an object"))?;
    for field in REQUIRED_DIRECT_CONFIG_FIELDS {
        let value = cfg
            .get(*field)
            .ok_or_else(|| anyhow!("direct benchmark run is missing field `cfg.{field}`"))?;
        ensure!(
            !value.is_null() || NULLABLE_REQUIRED_DIRECT_CONFIG_FIELDS.contains(field),
            "direct benchmark run field `cfg.{field}` cannot be null"
        );
    }
    validate_direct_config_fields_and_domains(cfg)?;
    if let Some(phases) = cfg.get("phases").and_then(Value::as_array) {
        for (index, phase) in phases.iter().enumerate() {
            for field in DIRECT_PHASE_UNIT_INTERVAL_FIELDS {
                let Some(threshold) = phase.get(field).and_then(Value::as_f64) else {
                    continue;
                };
                ensure!(
                    threshold.is_finite() && (0.0..=1.0).contains(&threshold),
                    "direct benchmark run field `cfg.phases[{index}].{field}` must be finite and in [0.0, 1.0]"
                );
            }
        }
    }
    let min_field = DIRECT_CONFIG_UNIT_INTERVAL_FIELDS[0];
    let max_field = DIRECT_CONFIG_UNIT_INTERVAL_FIELDS[1];
    let ratio = |field| cfg.get(field).and_then(Value::as_f64);
    // Check each bound separately so the direct-wire translation can name the
    // failing field without forwarding the authoring validator's values.
    for field in DIRECT_CONFIG_UNIT_INTERVAL_FIELDS.iter().copied() {
        let (min, max) = if field == min_field {
            (ratio(field), None)
        } else {
            (None, ratio(field))
        };
        crate::protocol::validate_trajectory_start_window((field, min), (field, max)).map_err(
            |_| anyhow!("direct benchmark run field `cfg.{field}` must be in [0.0, 1.0]"),
        )?;
    }
    crate::protocol::validate_trajectory_start_window(
        (min_field, ratio(min_field)),
        (max_field, ratio(max_field)),
    )
    .map_err(|_| {
        anyhow!("direct benchmark run field `cfg.{min_field}` must be less than or equal to `cfg.{max_field}`")
    })?;
    Ok(())
}

/// Reject fields that have no direct protocol-v2 semantics.
///
/// The shared typed config models preserve both public snake_case and camelCase
/// spellings. Direct protocol-v2 accepts that same vocabulary, but it must not
/// accept dormant fields such as `runtime.workers_max` that Python does not
/// author and native execution never consumes.
const UNSUPPORTED_DIRECT_RUNTIME_FIELDS: &[&str] = &["workers_max"];

/// Direct-config ratios constrained to the inclusive unit interval. The schema
/// generator reads this inventory so the published contract and strict codecs
/// enforce the same domain as the trajectory-start consumers.
const DIRECT_CONFIG_UNIT_INTERVAL_FIELDS: &[&str] =
    &["trajectory_start_min_ratio", "trajectory_start_max_ratio"];

/// Per-phase ratios constrained by both the strict codec and published schema.
const DIRECT_PHASE_UNIT_INTERVAL_FIELDS: &[&str] = &["failed_request_threshold"];
/// Runtime counts that must be positive rather than silently floored to one.
const DIRECT_POSITIVE_RUNTIME_FIELDS: &[&str] = &["workers", "workers_min"];
/// Model-item ratios constrained by both the strict codec and published schema.
const DIRECT_MODEL_ITEM_UNIT_INTERVAL_FIELDS: &[&str] = &["weight"];

/// Refuse unsupported direct-config fields and out-of-domain runtime, phase
/// and model-item values before typed decoding.
fn validate_direct_config_fields_and_domains(cfg: &Map<String, Value>) -> Result<()> {
    if let Some(runtime) = cfg.get("runtime").and_then(Value::as_object) {
        reject_direct_fields(runtime, "cfg.runtime", UNSUPPORTED_DIRECT_RUNTIME_FIELDS)?;
        for field in DIRECT_POSITIVE_RUNTIME_FIELDS {
            if let Some(count) = runtime.get(*field).and_then(Value::as_u64) {
                ensure!(count >= 1, "cfg.runtime.{field} must be at least 1");
            }
        }
    }
    if let Some(items) = cfg
        .get("models")
        .and_then(|models| models.get("items"))
        .and_then(Value::as_array)
    {
        for (index, item) in items.iter().enumerate() {
            for field in DIRECT_MODEL_ITEM_UNIT_INTERVAL_FIELDS {
                if let Some(weight) = item.get(*field).and_then(Value::as_f64) {
                    ensure!(
                        weight.is_finite() && (0.0..=1.0).contains(&weight),
                        "cfg.models.items[{index}].{field} must be finite and in [0.0, 1.0]"
                    );
                }
            }
        }
    }
    Ok(())
}

fn reject_direct_fields(object: &Map<String, Value>, path: &str, fields: &[&str]) -> Result<()> {
    if let Some(field) = fields.iter().find(|field| object.contains_key(**field)) {
        bail!("direct benchmark run field `{path}.{field}` is not supported");
    }
    Ok(())
}

fn direct_benchmark_run_value(run: &BenchmarkRun) -> Result<Value> {
    if let Some(runtime) = &run.cfg.runtime {
        for (field, count) in [
            ("workers", runtime.workers),
            ("workers_min", runtime.workers_min),
        ] {
            if let Some(count) = count {
                ensure!(count >= 1, "cfg.runtime.{field} must be at least 1");
            }
        }
    }
    if let Some(models) = &run.cfg.models {
        for (index, item) in models.items.iter().enumerate() {
            if let Some(weight) = item.weight {
                ensure!(
                    weight.is_finite() && (0.0..=1.0).contains(&weight),
                    "cfg.models.items[{index}].weight must be finite and in [0.0, 1.0]"
                );
            }
        }
    }
    for (index, phase) in run
        .cfg
        .phases
        .as_deref()
        .unwrap_or_default()
        .iter()
        .enumerate()
    {
        if let Some(threshold) = phase.common.failed_request_threshold {
            ensure!(
                threshold.is_finite() && (0.0..=1.0).contains(&threshold),
                "direct benchmark run field `cfg.phases[{index}].failed_request_threshold` must be finite and in [0.0, 1.0]"
            );
        }
    }
    let mut value = serde_json::to_value(run)
        .map_err(|error| anyhow!("serializing typed direct benchmark run: {error}"))?;
    let cfg = value
        .as_object_mut()
        .and_then(|run| run.get_mut("cfg"))
        .and_then(Value::as_object_mut)
        .ok_or_else(|| anyhow!("typed direct benchmark run field `cfg` must be an object"))?;

    for field in NULLABLE_REQUIRED_DIRECT_CONFIG_FIELDS {
        cfg.entry((*field).to_owned()).or_insert(Value::Null);
    }

    // `datasets` authors as `list[DatasetConfig]` with `default_factory=list`
    // (see `NULLABLE_REQUIRED_DIRECT_CONFIG_FIELDS`'s doc comment): an absent
    // dataset section is the empty list, never `null`, and never entirely
    // missing. A `dataset_streams`-only run (shadow replay, fixed-schedule,
    // agentic replay) leaves `BenchmarkConfig::datasets` at `None` by design
    // (`materialize_config` in `canonical_plan.rs`) because it never
    // materializes a classic dataset section, so the wire form must still
    // carry the key.
    cfg.entry("datasets".to_owned())
        .or_insert_with(|| Value::Array(Vec::new()));

    if let Some(phases) = cfg.get_mut("phases").and_then(Value::as_array_mut) {
        for phase in phases {
            let phase = phase
                .as_object_mut()
                .ok_or_else(|| anyhow!("typed direct benchmark run phase must be an object"))?;
            phase.entry("kind").or_insert(Value::Null);
        }
    }

    if let Some(export) = cfg.get_mut("export").and_then(Value::as_object_mut) {
        export
            .entry("plugin_exporters")
            .or_insert_with(|| Value::Array(Vec::new()));
        for (sink, nullable_fields) in [
            ("otel", &["provider"][..]),
            (
                "mlflow",
                &["tracking_uri", "experiment", "run_name", "parent_run_id"][..],
            ),
            ("wandb", &["project", "entity", "run_name", "sync_url"][..]),
        ] {
            if let Some(sink) = export.get_mut(sink).and_then(Value::as_object_mut) {
                for field in nullable_fields {
                    sink.entry(*field).or_insert(Value::Null);
                }
            }
        }
    }

    validate_direct_benchmark_run_value(&value)?;
    Ok(value)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::path::PathBuf;

    use serde_json::Value;

    use super::{
        NULLABLE_REQUIRED_DIRECT_CONFIG_FIELDS, REQUIRED_DIRECT_CONFIG_FIELDS,
        decode_run_request_v2,
    };

    /// The committed schema's required/nullable inventory must match the
    /// executable inventories the canonicalizer uses.
    ///
    /// The schema generator derives both from these constants, but the
    /// committed contract is what peers and the CRDs read. A hand edit to
    /// either side has to fail here; the CI invocation selects this test by
    /// its anchored name, so a rename or a removed test cannot pass as an
    /// empty selection.
    #[test]
    fn direct_config_required_field_inventory_matches_the_generated_schema() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let path = root.join("contracts/runner/v2/benchmark-run.schema.json");
        let schema: Value = serde_json::from_str(
            &std::fs::read_to_string(&path).expect("read committed BenchmarkRun schema"),
        )
        .expect("parse committed BenchmarkRun schema");
        let cfg = schema
            .get("$defs")
            .and_then(|definitions| definitions.get("CanonicalBenchmarkConfig"))
            .expect("schema $defs.CanonicalBenchmarkConfig");

        let mut required: BTreeSet<String> = cfg
            .get("required")
            .and_then(Value::as_array)
            .expect("CanonicalBenchmarkConfig.required")
            .iter()
            .map(|value| value.as_str().expect("required field name").to_owned())
            .collect();
        // Aliased required fields are asserted through `allOf.anyOf.required`
        // alternatives instead of the top-level `required` array. Take the
        // canonical (snake_case) branch of each alternative.
        for rule in cfg
            .get("allOf")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            for alternative in rule
                .get("anyOf")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                let Some(names) = alternative.get("required").and_then(Value::as_array) else {
                    continue;
                };
                let Some(name) = names.first().and_then(Value::as_str) else {
                    continue;
                };
                if !name.bytes().any(|byte| byte.is_ascii_uppercase()) {
                    required.insert(name.to_owned());
                }
            }
        }

        let expected: BTreeSet<String> = REQUIRED_DIRECT_CONFIG_FIELDS
            .iter()
            .map(|field| (*field).to_owned())
            .collect();
        assert_eq!(
            required, expected,
            "required direct-config inventory drifted from the committed schema"
        );

        let properties = cfg
            .get("properties")
            .and_then(Value::as_object)
            .expect("CanonicalBenchmarkConfig.properties");
        let nullable: BTreeSet<String> = required
            .iter()
            .filter(|field| {
                properties
                    .get(field.as_str())
                    .and_then(|property| property.get("anyOf"))
                    .and_then(Value::as_array)
                    .is_some_and(|branches| {
                        branches.iter().any(|branch| {
                            branch.get("type").and_then(Value::as_str) == Some("null")
                        })
                    })
            })
            .cloned()
            .collect();
        let expected_nullable: BTreeSet<String> = NULLABLE_REQUIRED_DIRECT_CONFIG_FIELDS
            .iter()
            .map(|field| (*field).to_owned())
            .collect();
        assert_eq!(
            nullable, expected_nullable,
            "nullable direct-config inventory drifted from the committed schema"
        );
    }

    #[test]
    fn duplicate_json_members_are_refused_before_typed_decoding() {
        let error =
            decode_run_request_v2(br#"{"protocol_version":2,"protocol_version":3,"run":{}}"#)
                .expect_err("a repeated protocol_version must not overwrite its first value");
        assert!(
            error.to_string().contains("duplicate object member"),
            "{error}"
        );
        let error = super::decode_direct_benchmark_run(br#"{"model":"a","model":"b"}"#)
            .expect_err("a repeated model key must not silently take the last value");
        assert!(
            error.to_string().contains("duplicate object member"),
            "{error}"
        );
    }

    #[test]
    fn malformed_json_keeps_its_wire_diagnostic_rather_than_a_duplicate_one() {
        let error = decode_run_request_v2(br#"{"protocol_version":2,"run":{"#)
            .expect_err("truncated JSON must be refused");
        let message = error.to_string();
        assert!(
            message.contains("failed the JSON wire contract"),
            "{message}"
        );
        assert!(!message.contains("duplicate"), "{message}");
        let error = super::decode_direct_benchmark_run(b"{malformed")
            .expect_err("malformed JSON must be refused");
        let message = error.to_string();
        assert!(
            message.contains("failed the JSON wire contract"),
            "{message}"
        );
        assert!(!message.contains("duplicate"), "{message}");
    }

    /// Typed decoding precedes direct-run validation, so a request that both
    /// omits `run` and violates the typed wire contract reports the typed error
    /// rather than the missing-field error, which would hide the real defect.
    #[test]
    fn typed_wire_contract_error_wins_over_a_missing_run_field() {
        // Missing `run` and a string-valued `protocol_version`: the typed
        // decode rejects the version, and that error must be the one reported.
        let error = decode_run_request_v2(br#"{"protocol_version":"bad"}"#)
            .expect_err("a request with no `run` and a string version must be refused");
        let message = error.to_string();
        assert!(
            message.contains("failed the typed wire contract"),
            "the typed wire-contract error must win, got: {message}"
        );
        assert!(
            !message.contains("missing field `run`"),
            "the missing-field validation error must not surface, got: {message}"
        );
    }

    /// The typed wire-contract error keeps precedence over the missing-`run`
    /// and direct-config validation errors, with the exact message pinned for
    /// the two malformed envelope shapes.
    ///
    /// `run` is a required field of `RunRequestV2`, so the typed decode rejects
    /// both shapes before direct-run validation can inspect them. Both shapes
    /// are rejected either way, so only an exact-message assertion catches a
    /// precedence regression.
    #[test]
    fn direct_run_request_typed_contract_error_message_is_pinned() {
        let missing_run = decode_run_request_v2(br#"{"protocol_version":2}"#)
            .expect_err("a request without `run` must be rejected");
        assert_eq!(
            missing_run.to_string(),
            "direct run request failed the typed wire contract: missing_field at `run`"
        );

        let null_run = decode_run_request_v2(br#"{"protocol_version":2,"run":null}"#)
            .expect_err("a null `run` must be rejected");
        assert_eq!(
            null_run.to_string(),
            "direct run request failed the typed wire contract: invalid_type at `run`"
        );
    }

    /// A refused direct request names the failing field and the kind of
    /// failure, so a hand-edited request stays diagnosable, but never echoes
    /// an authored value or an authored key, either of which may be a
    /// credential.
    ///
    /// `--execute-v2` and `--validate-v2` both decode through
    /// `decode_run_request_v2`; the controller's bare-run decode already has
    /// this guarantee, and the request envelope must not bypass it.
    ///
    /// Each negative control asserts CANARY ABSENCE FIRST, then the message
    /// shape: a mutation that reverts to a canary-echoing decoder must fail on the
    /// canary-presence assertion, not on a changed message shape.
    fn refusal(bytes: &[u8]) -> String {
        match super::decode_run_request_v2(bytes) {
            Ok(_) => panic!("{} must be refused", String::from_utf8_lossy(bytes)),
            Err(error) => format!("{error:#}"),
        }
    }

    /// Wrong-typed authored VALUE: the refusal must not echo `sk-CANARY-498`.
    #[test]
    fn a_wrong_typed_request_value_is_never_echoed() {
        let wrong_type = refusal(br#"{"protocol_version":"sk-CANARY-498","run":{}}"#);
        assert!(
            !wrong_type.contains("sk-CANARY-498"),
            "wrong-typed refusal leaked the authored value: {wrong_type}"
        );
        assert!(
            wrong_type.contains("invalid_type at `protocol_version`"),
            "{wrong_type}"
        );
    }

    /// Unknown authored KEY at the request root: the refusal must not echo
    /// `sk-CANARY-498`.
    #[test]
    fn an_unknown_request_key_is_never_echoed() {
        let unknown = refusal(br#"{"sk-CANARY-498":1,"protocol_version":2,"run":{}}"#);
        assert!(
            !unknown.contains("sk-CANARY-498"),
            "unknown-key refusal leaked the authored key: {unknown}"
        );
        assert!(unknown.contains("unknown_field at `*`"), "{unknown}");
    }

    /// Authored KEY inside an open map (`tokenizer.per_model`): the refusal
    /// must not echo `sk-CANARY-498`. This is the map the inventory once
    /// omitted, so the key survived path rendering.
    #[test]
    fn an_open_map_key_is_never_echoed() {
        let open_map = refusal(
            br#"{"protocol_version":2,"run":{"cfg":{"tokenizer":{"per_model":{"sk-CANARY-498":42}}}}}"#,
        );
        assert!(
            !open_map.contains("sk-CANARY-498"),
            "open-map refusal leaked the authored key: {open_map}"
        );
        assert!(
            open_map.contains("run.cfg.tokenizer.per_model.*"),
            "{open_map}"
        );
    }

    /// Not over-redacted: a legitimate refusal still names the field and the
    /// kind, so the request can be corrected.
    #[test]
    fn a_refused_direct_request_stays_actionable() {
        let actionable = refusal(br#"{"protocol_version":2,"run":{}}"#);
        assert!(
            actionable.contains("missing_field at `run."),
            "{actionable}"
        );
        assert!(!actionable.contains("at `*`"), "{actionable}");
    }

    #[test]
    fn closed_metrics_fields_stay_visible_but_export_metric_keys_do_not() {
        let metrics = refusal(
            br#"{"protocol_version":2,"run":{"cfg":{"metrics":{"slice_duration_seconds":"sk-CANARY-498"}}}}"#,
        );
        assert!(!metrics.contains("sk-CANARY-498"), "{metrics}");
        assert!(
            metrics.contains("run.cfg.metrics.slice_duration_seconds"),
            "{metrics}"
        );
        let export = refusal(
            br#"{"protocol_version":2,"run":{"cfg":{"export":{"console_txt":{"enabled":true,"width":80,"title":"t","model_names":[],"usage_diff_threshold_pct":10.0,"osl_mismatch_threshold_pct":5.0,"osl_mismatch_max_tokens":50.0,"metrics":{"sk-CANARY-498":42}}}}}}"#,
        );
        assert!(!export.contains("sk-CANARY-498"), "{export}");
        assert!(
            export.contains("run.cfg.export.console_txt.metrics.*"),
            "{export}"
        );
    }

    #[test]
    fn real_tagged_transport_refusal_is_closed_and_value_free() {
        // The actual tagged Transport buffers its variant. Pin its safe outer
        // location, not a synthetic wrapper's finer member path.
        let error = refusal(
            br#"{"protocol_version":2,"run":{"cfg":{"transport":{"type":"dry_run","ttft_ms":"sk-CANARY-498"}}}}"#,
        );
        assert!(!error.contains("sk-CANARY-498"), "{error}");
        assert!(
            error.contains("invalid_type at `run.cfg.transport"),
            "{error}"
        );
        assert!(!error.contains("invalid type: string"), "{error}");
    }

    #[test]
    fn buffered_inner_refusals_remain_closed_and_value_free() {
        for (bytes, location) in [
            (
                br#"{"protocol_version":2,"run":{"cfg":{"datasets":[{"type":"file","sampling":"sequential","options":{},"prefetch_media_urls":"sk-CANARY-498"}]}}}"#.as_slice(),
                "run.cfg.datasets[0]",
            ),
            (
                br#"{"protocol_version":2,"run":{"cfg":{"phases":[{"type":"concurrency","name":"profiling","exclude_from_results":false,"seamless":false,"concurrency":"sk-CANARY-498"}]}}}"#.as_slice(),
                "run.cfg.phases[0]",
            ),
        ] {
            let message = refusal(bytes);
            assert!(!message.contains("sk-CANARY-498"), "{message}");
            assert!(message.contains("invalid_type at `"), "{message}");
            assert!(message.contains(location), "{message}");
            assert!(!message.contains("invalid type: string"), "{message}");
        }
    }

    /// A hand-written nested decoder (`Phase`) buffers its input, so the
    /// tracker cannot name `.type`; the refusal must still name the field and
    /// the expected type, and must not echo the authored value.
    #[test]
    fn a_wrong_typed_phase_names_its_field_and_expected_type() {
        let phase = refusal(br#"{"protocol_version":2,"run":{"cfg":{"phases":[{"type":42}]}}}"#);
        assert!(
            !phase.contains("42"),
            "phase refusal leaked the authored value: {phase}"
        );
        assert!(
            phase.contains("invalid_type at `run.cfg.phases[0].type`"),
            "{phase}"
        );
        assert!(phase.contains("expected a string"), "{phase}");
    }

    /// A complete canonical direct request: the concise fixture the CLI's
    /// protocol-v2 suite executes (`minimal_valid_run_request` completed by
    /// `direct_request`), inlined so this crate drives both strict decoders
    /// over an accepted frame, not only refused ones.
    const VALID_DIRECT_REQUEST: &str = r#"{
  "protocol_version": 2,
  "run": {
    "benchmark_id": "protocol-round-trip",
    "artifact_dir": "artifacts",
    "cfg": {
      "models": {"strategy": "round_robin", "items": [{"name": "mock-model"}]},
      "endpoint": {
        "type": "chat",
        "urls": ["http://127.0.0.1:1"],
        "streaming": true,
        "url_strategy": "round_robin",
        "allow_empty_content": false,
        "use_legacy_max_tokens": false,
        "use_server_token_count": false,
        "per_chunk_usage": false,
        "timeout_seconds": 21600.0,
        "connection_reuse": "pooled",
        "ssl_verify": true,
        "connection_limit": 2500,
        "keepalive_timeout": 300.0,
        "download_video_content": false,
        "polling_interval_seconds": 0.1,
        "extra": {},
        "headers": {},
        "http2": false,
        "wait_for_model_timeout": 0.0,
        "wait_for_model_interval": 5.0,
        "wait_for_model_mode": "inference",
        "proxy_from_env": false
      },
      "tokenizer": {
        "name": "builtin",
        "revision": "main",
        "trust_remote_code": false,
        "apply_chat_template": false
      },
      "datasets": [{
        "prompts": {
          "batch_size": 1,
          "isl": {"mean": 550.0, "stddev": 0.0},
          "random_corpus_style": "vllm"
        },
        "sampling": "sequential",
        "turn_delay_ratio": 1.0,
        "type": "synthetic",
        "entries": 1
      }],
      "phases": [{
        "name": "profiling",
        "type": "concurrency",
        "exclude_from_results": false,
        "seamless": false,
        "concurrency": 1,
        "requests": 1,
        "cancellation": {"rate": 0.0, "delay": 0.001}
      }],
      "transport": {"type": "http"},
      "runtime": {"workers": 1, "workers_min": null, "worker_groups": 1, "ui": "none"},
      "metrics": {"slos": {}, "steady_state": {"enabled": false}},
      "artifacts": {"trace": false, "inputs_path": "inputs.json"},
      "export": {
        "visibility": {
          "dev_mode": false,
          "show_internal_metrics": false,
          "show_experimental_metrics": false
        },
        "genai_perf": {"enabled": false, "json": false, "csv": false},
        "console_txt": {
          "enabled": false,
          "width": 140,
          "title": "AIPerf",
          "metrics": {},
          "model_names": [],
          "usage_diff_threshold_pct": 10.0,
          "osl_mismatch_threshold_pct": 5.0,
          "osl_mismatch_max_tokens": 50.0
        },
        "server_metrics": {"json": false, "csv": false},
        "plugin_exporters": []
      },
      "gpu_telemetry": {
        "enabled": false,
        "collector": "dcgm",
        "mode": "summary",
        "metrics_file": null,
        "urls": []
      },
      "server_metrics": {
        "enabled": false,
        "formats": ["json", "csv"],
        "urls": [],
        "discovery": {"mode": "auto", "namespace": null, "label_selector": null}
      },
      "network_latency": {"enabled": false, "mean_ms": null, "ping_interval": 1.0},
      "accuracy": null,
      "agent": null,
      "endpoint_profiles": {},
      "scenario": null,
      "replay_engine": null,
      "burst_phase_starts": null,
      "system_idle_gap_cap_seconds": null,
      "ignore_trace_delays": false,
      "trajectory_start_min_ratio": 0.25,
      "trajectory_start_max_ratio": 0.75,
      "unsafe_override": false
    },
    "cli_command": null,
    "label": "",
    "random_seed": null,
    "planned_replay_traces": [],
    "sweep_id": null,
    "trial": 0,
    "variation": null,
    "variables": {}
  }
}"#;

    fn valid_direct_request_value() -> Value {
        serde_json::from_str(VALID_DIRECT_REQUEST).expect("valid direct request JSON")
    }

    #[test]
    fn media_uuids_is_normalized_to_the_strict_wire_field() {
        let mut value = valid_direct_request_value();
        value["run"]["cfg"]["datasets"][0]["prompts"]["cache_bust"] =
            serde_json::json!({"target":"system_suffix","mediaUuids":true});
        let request = decode_run_request_v2(&serde_json::to_vec(&value).unwrap())
            .expect("camelCase media UUID policy must decode through protocol normalization");
        let datasets = request.run.cfg.datasets.as_ref().unwrap();
        let crate::config::model::dataset::Dataset::Synthetic(dataset) = &datasets[0] else {
            panic!("expected the synthetic dataset fixture");
        };
        assert!(dataset.prompts.cache_bust.unwrap().media_uuids);

        value["run"]["cfg"]["datasets"][0]["prompts"]["cache_bust"]["media_uuids"] =
            serde_json::Value::Bool(true);
        let error = decode_run_request_v2(&serde_json::to_vec(&value).unwrap())
            .expect_err("duplicate media spellings must be refused")
            .to_string();
        assert!(error.contains("duplicate spellings"), "{error}");
    }

    fn assert_value_free_refusal(message: &str, authored_values: &[&str], expected: &str) {
        for value in authored_values {
            assert!(
                !message.contains(value),
                "direct-wire refusal echoed authored value {value}: {message}"
            );
        }
        assert!(message.contains(expected), "{message}");
    }

    #[test]
    fn direct_trajectory_ratios_outside_the_unit_interval_are_refused() {
        for (field, value, authored) in [
            ("trajectory_start_min_ratio", -12345.75, "-12345.75"),
            ("trajectory_start_max_ratio", 23456.75, "23456.75"),
        ] {
            let expected = format!("cfg.{field}` must be in [0.0, 1.0]");
            let mut request = valid_direct_request_value();
            request["run"]["cfg"][field] = Value::from(value);
            let message =
                refusal(&serde_json::to_vec(&request).expect("serialize invalid direct request"));
            assert_value_free_refusal(&message, &[authored], &expected);

            let error = super::decode_direct_benchmark_run(
                &serde_json::to_vec(&request["run"]).expect("serialize invalid bare run"),
            )
            .expect_err("the bare-run decoder must enforce the same ratio domain");
            let message = format!("{error:#}");
            assert_value_free_refusal(&message, &[authored], &expected);
        }

        let mut request = super::decode_run_request_v2(VALID_DIRECT_REQUEST.as_bytes())
            .expect("valid direct request");
        request.run.cfg.trajectory_start_max_ratio = Some(23456.75);
        let message = super::validate_run_request_v2(&request)
            .expect_err("typed request validation must reject an out-of-range ratio")
            .to_string();
        assert_value_free_refusal(
            &message,
            &["23456.75"],
            "cfg.trajectory_start_max_ratio` must be in [0.0, 1.0]",
        );
        let error = serde_json::to_vec(&request)
            .expect_err("request serialization must not emit the invalid typed ratio");
        assert_value_free_refusal(
            &format!("{error:#}"),
            &["23456.75"],
            "cfg.trajectory_start_max_ratio` must be in [0.0, 1.0]",
        );
    }

    #[test]
    fn direct_trajectory_reversed_bounds_are_value_free_refusals() {
        let mut request = valid_direct_request_value();
        request["run"]["cfg"]["trajectory_start_min_ratio"] = Value::from(0.912345);
        request["run"]["cfg"]["trajectory_start_max_ratio"] = Value::from(0.712345);
        let expected = "cfg.trajectory_start_min_ratio` must be less than or equal to `cfg.trajectory_start_max_ratio";

        let message = refusal(&serde_json::to_vec(&request).expect("serialize reversed request"));
        assert_value_free_refusal(&message, &["0.912345", "0.712345"], expected);

        let error = super::decode_direct_benchmark_run(
            &serde_json::to_vec(&request["run"]).expect("serialize reversed bare run"),
        )
        .expect_err("the bare-run decoder must reject reversed bounds");
        let message = format!("{error:#}");
        assert_value_free_refusal(&message, &["0.912345", "0.712345"], expected);
    }

    #[test]
    fn direct_trajectory_ratio_unit_interval_boundaries_are_accepted() {
        for (min, max) in [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
            let mut request = valid_direct_request_value();
            request["run"]["cfg"]["trajectory_start_min_ratio"] = Value::from(min);
            request["run"]["cfg"]["trajectory_start_max_ratio"] = Value::from(max);
            let decoded = super::decode_run_request_v2(
                &serde_json::to_vec(&request).expect("serialize boundary request"),
            )
            .expect("the request decoder accepts inclusive boundaries");
            super::validate_run_request_v2(&decoded)
                .expect("typed validation accepts inclusive boundaries");

            let bare =
                super::encode_direct_benchmark_run(&decoded.run).expect("encode boundary bare run");
            super::decode_direct_benchmark_run(&bare)
                .expect("the bare-run decoder accepts inclusive boundaries");
        }
    }

    #[test]
    fn direct_failed_request_threshold_requires_a_finite_unit_interval() {
        for threshold in [-0.01, 1.01] {
            let mut request = valid_direct_request_value();
            request["run"]["cfg"]["phases"][0]["failed_request_threshold"] = Value::from(threshold);
            let message = refusal(&serde_json::to_vec(&request).expect("serialize request"));
            assert!(
                message.contains("failed_request_threshold") && message.contains("[0.0, 1.0]"),
                "{message}"
            );
        }

        let mut request = super::decode_run_request_v2(VALID_DIRECT_REQUEST.as_bytes())
            .expect("valid direct request");
        request.run.cfg.phases.as_mut().expect("phases")[0]
            .common
            .failed_request_threshold = Some(f64::NAN);
        let message = super::validate_run_request_v2(&request)
            .expect_err("typed nonfinite threshold must be refused")
            .to_string();
        assert!(message.contains("failed_request_threshold"), "{message}");
        serde_json::to_vec(&request).expect_err("nonfinite threshold must not serialize");
    }

    /// The published contract and the decoder must agree on the phase
    /// threshold domain in both spellings: whole-request schema validation,
    /// not a lookup on one definition, so an unreferenced bounded definition
    /// cannot hide an unbounded live phase branch.
    #[test]
    fn published_schema_and_decoder_agree_on_the_phase_threshold_domain() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let schema: Value = serde_json::from_str(
            &std::fs::read_to_string(root.join("contracts/runner/v2/benchmark-run.schema.json"))
                .expect("read committed BenchmarkRun schema"),
        )
        .expect("parse committed BenchmarkRun schema");
        let validator =
            jsonschema::validator_for(&schema).expect("the committed runner schema compiles");
        assert!(
            validator.is_valid(&valid_direct_request_value()),
            "the control request must satisfy the published schema"
        );

        let cases = [
            (Value::Null, true),
            (Value::from(0.0), true),
            (Value::from(0.5), true),
            (Value::from(1.0), true),
            (Value::from(-0.01), false),
            (Value::from(1.01), false),
            (Value::from(7.0), false),
        ];
        for spelling in ["failed_request_threshold", "failedRequestThreshold"] {
            for (threshold, accepted) in &cases {
                let mut request = valid_direct_request_value();
                request["run"]["cfg"]["phases"][0][spelling] = threshold.clone();
                assert_eq!(
                    validator.is_valid(&request),
                    *accepted,
                    "schema: {spelling}={threshold}"
                );
                let decoded = super::decode_run_request_v2(
                    &serde_json::to_vec(&request).expect("serialize threshold request"),
                );
                assert_eq!(
                    decoded.is_ok(),
                    *accepted,
                    "decoder: {spelling}={threshold}: {:?}",
                    decoded.err()
                );
            }
        }
    }

    fn inline_records_run(records: &str) -> String {
        let mut request = valid_direct_request_value();
        request["run"]["cfg"]["datasets"] = serde_json::json!([{
            "type": "file", "format": "raw_payload", "sampling": "sequential",
            "options": {}, "records": []
        }]);
        serde_json::to_string(&request["run"])
            .unwrap()
            .replace("\"records\":[]", &format!("\"records\":{records}"))
    }

    fn assert_raw_records(run: &crate::config::model::BenchmarkRun, expected: &str) {
        let crate::config::model::dataset::Dataset::File(file) =
            &run.cfg.datasets.as_ref().unwrap()[0]
        else {
            panic!("expected an inline file dataset");
        };
        assert_eq!(file.records.as_ref().unwrap().get(), expected);
    }

    #[test]
    fn direct_raw_record_duplicates_preserve_exact_bytes_in_both_protocol_arms() {
        let records = r#"[
  { "id": 18446744073709551616, "id": 2, "nested": [{"k":"a", "k":"b"}],
    "records": {"x":1,"x":2}, "text":"a" }
]"#;
        let bare = inline_records_run(records);
        let wrapped = format!(r#"{{"protocol_version":2,"run":{bare}}}"#);
        let request =
            decode_run_request_v2(wrapped.as_bytes()).expect("raw records are not control");
        let run = super::decode_direct_benchmark_run(bare.as_bytes()).expect("bare raw records");
        assert_raw_records(&request.run, records);
        assert_raw_records(&run, records);

        let encoded = serde_json::to_vec(&request).expect("typed request preserves raw records");
        assert!(
            encoded
                .windows(records.len())
                .any(|bytes| bytes == records.as_bytes())
        );
        assert_raw_records(&decode_run_request_v2(&encoded).unwrap().run, records);
        let encoded = super::encode_direct_benchmark_run(&run).expect("typed bare run encode");
        assert!(
            encoded
                .windows(records.len())
                .any(|bytes| bytes == records.as_bytes())
        );
        assert_raw_records(
            &super::decode_direct_benchmark_run(&encoded).unwrap(),
            records,
        );
    }

    #[test]
    fn direct_raw_records_exception_does_not_weaken_control_duplicate_rejection() {
        let bare = inline_records_run(r#"[{"x":1,"x":2}]"#);
        for (needle, replacement) in [
            ("\"records\":", "\"records\":[],\"records\":"),
            ("\"records\":", "\"rec\\u006frds\":[],\"records\":"),
            ("\"datasets\":", "\"datasets\":[],\"datasets\":"),
            ("\"cfg\":", "\"cfg\":{},\"cfg\":"),
            ("\"type\":\"file\"", "\"type\":\"file\",\"type\":\"file\""),
            (
                "\"options\":{}",
                "\"options\":{\"records\":{\"x\":1,\"x\":2}}",
            ),
            (
                "\"extra\":{}",
                "\"extra\":{\"cfg\":{\"datasets\":[{\"records\":{\"x\":1,\"x\":2}}]}}",
            ),
            (
                "\"variables\":{}",
                "\"variables\":{\"records\":{\"x\":1,\"x\":2}}",
            ),
        ] {
            assert!(bare.contains(needle), "missing fixture member {needle}");
            let invalid = bare.replacen(needle, replacement, 1);
            let wrapped = format!(r#"{{"protocol_version":2,"run":{invalid}}}"#);
            let error = refusal(wrapped.as_bytes());
            assert!(error.contains("duplicate object member"), "{error}");
            let error = super::decode_direct_benchmark_run(invalid.as_bytes())
                .unwrap_err()
                .to_string();
            assert!(error.contains("duplicate object member"), "{error}");
        }
        for wrapped in [
            format!(r#"{{"protocol_version":2,"run":{{}},"run":{bare}}}"#),
            format!(r#"{{"protocol_version":2,"protocol_version":2,"run":{bare}}}"#),
        ] {
            let error = refusal(wrapped.as_bytes());
            assert!(error.contains("duplicate object member"), "{error}");
        }
    }

    #[test]
    fn direct_raw_records_keep_whole_input_numeric_and_depth_gates() {
        for records in [
            "[{\"x\":1e400,\"x\":2}]".to_owned(),
            format!("{}0{}", "[".repeat(140), "]".repeat(140)),
        ] {
            let bare = inline_records_run(&records);
            let wrapped = format!(r#"{{"protocol_version":2,"run":{bare}}}"#);
            assert!(refusal(wrapped.as_bytes()).contains("JSON wire contract"));
            assert!(
                super::decode_direct_benchmark_run(bare.as_bytes())
                    .unwrap_err()
                    .to_string()
                    .contains("JSON wire contract")
            );
        }
    }

    #[test]
    fn direct_duplicate_members_and_producer_version_are_refused() {
        for (needle, duplicate) in [
            ("\"protocol_version\": 2", "\"protocol_version\": 2"),
            (
                "\"strategy\": \"round_robin\"",
                "\"strategy\": \"round_robin\"",
            ),
        ] {
            let input = VALID_DIRECT_REQUEST.replacen(needle, &format!("{needle}, {duplicate}"), 1);
            let message = refusal(input.as_bytes());
            assert!(message.contains("duplicate"), "{message}");
        }

        // Malformed input keeps its wire-contract diagnostic; only input that
        // decodes is scanned for duplicate members.
        // Balanced framing (what a frame reader hands over) and truncation.
        let balanced = VALID_DIRECT_REQUEST.replacen(
            "\"protocol_version\": 2",
            "\"protocol_version\": 2,,",
            1,
        );
        assert_ne!(balanced, VALID_DIRECT_REQUEST);
        let truncated = &VALID_DIRECT_REQUEST[..VALID_DIRECT_REQUEST.len() / 2];
        for message in [
            refusal(balanced.as_bytes()),
            refusal(truncated.as_bytes()),
            super::decode_direct_benchmark_run(truncated.as_bytes())
                .expect_err("a truncated run must be refused")
                .to_string(),
        ] {
            assert!(
                message.contains("JSON wire contract") && !message.contains("duplicate"),
                "{message}"
            );
        }

        let mut request = super::decode_run_request_v2(VALID_DIRECT_REQUEST.as_bytes())
            .expect("valid direct request");
        request.protocol_version = 1;
        let message = super::validate_run_request_v2(&request)
            .expect_err("typed producer validation must reject a wrong version")
            .to_string();
        assert!(message.contains("expected 2"), "{message}");
        serde_json::to_vec(&request).expect_err("wrong-version request must not serialize");
    }

    #[test]
    fn direct_worker_and_model_weight_domains_are_enforced() {
        for field in ["workers", "workers_min"] {
            let mut request = valid_direct_request_value();
            request["run"]["cfg"]["runtime"][field] = Value::from(0);
            let message = refusal(&serde_json::to_vec(&request).expect("serialize request"));
            assert!(
                message.contains(field) && message.contains("at least 1"),
                "{message}"
            );
        }

        let mut request = valid_direct_request_value();
        request["run"]["cfg"]["models"]["items"][0]["weight"] = Value::from(1.25);
        let message = refusal(&serde_json::to_vec(&request).expect("serialize request"));
        assert!(
            message.contains("weight") && message.contains("[0.0, 1.0]"),
            "{message}"
        );

        let mut request = super::decode_run_request_v2(VALID_DIRECT_REQUEST.as_bytes())
            .expect("valid direct request");
        request.run.cfg.models.as_mut().expect("models").items[0].weight = Some(f64::NAN);
        let message = super::validate_run_request_v2(&request)
            .expect_err("typed nonfinite model weight must be refused")
            .to_string();
        assert!(message.contains("weight"), "{message}");
        serde_json::to_vec(&request).expect_err("nonfinite model weight must not serialize");
    }

    /// Both strict decoders accept a canonical frame, and the run each one
    /// decodes re-encodes to a frame that decodes to the same run.
    #[test]
    fn a_valid_direct_request_round_trips_through_both_decoders() {
        let first = super::decode_run_request_v2(VALID_DIRECT_REQUEST.as_bytes())
            .expect("the canonical fixture passes the strict request decoder");
        assert_eq!(first.protocol_version, super::PROTOCOL_V2);
        let expected = serde_json::to_value(&first.run).expect("typed run");

        let wire = serde_json::to_vec(&first).expect("request encode");
        let second = super::decode_run_request_v2(&wire)
            .expect("the re-encoded request passes the strict request decoder");
        let second = serde_json::to_value(&second.run).expect("typed run");
        assert_eq!(second, expected);

        let bare = super::encode_direct_benchmark_run(&first.run)
            .expect("the canonical run encodes as a bare run");
        let decoded = super::decode_direct_benchmark_run(&bare)
            .expect("the re-encoded bare run passes the strict run decoder");
        let decoded = serde_json::to_value(&decoded).expect("typed run");
        assert_eq!(decoded, expected);
    }

    /// Each strict decoder names its own wire contract ahead of a typed
    /// refusal, so the protocol failure says which boundary refused.
    #[test]
    fn typed_refusals_name_their_wire_contract() {
        let request = refusal(br#"{"protocol_version":2,"run":{}}"#);
        let context = "direct run request failed the typed wire contract: ";
        assert!(request.starts_with(context), "{request}");

        let run = match super::decode_direct_benchmark_run(b"{}") {
            Ok(_) => panic!("an empty bare run must be refused"),
            Err(error) => format!("{error:#}"),
        };
        let context = "direct benchmark run failed the typed wire contract: ";
        assert!(run.starts_with(context), "{run}");
        assert!(run.contains("missing_field at `"), "{run}");
    }

    /// The borrowed typed decode stays pinned to the owned decode it
    /// replaced: the same run for an accepted frame, and the same path and
    /// error text for each refused one. `serde_json` implements the two
    /// deserializers separately (`visit_string` against
    /// `visit_borrowed_str`), so a dependency bump that let them drift fails
    /// here instead of silently changing a refusal.
    #[test]
    fn the_borrowed_typed_decode_matches_the_owned_decode() {
        use serde::de::IntoDeserializer;

        let frames: [&[u8]; 5] = [
            VALID_DIRECT_REQUEST.as_bytes(),
            br#"{"protocol_version":"sk-CANARY-498","run":{}}"#,
            br#"{"sk-CANARY-498":1,"protocol_version":2,"run":{}}"#,
            br#"{"protocol_version":2,"run":{}}"#,
            br#"{"protocol_version":2,"run":{"cfg":{"phases":[{"type":42}]}}}"#,
        ];
        for frame in frames {
            let value: Value = serde_json::from_slice(frame).expect("well-formed JSON");
            let borrowed: std::result::Result<super::RunRequestV2, _> =
                serde_path_to_error::deserialize(&value);
            let owned: std::result::Result<super::RunRequestV2, _> =
                serde_path_to_error::deserialize(value.clone().into_deserializer());
            match (borrowed, owned) {
                (Ok(borrowed), Ok(owned)) => {
                    let borrowed = serde_json::to_value(&borrowed.run).expect("typed run");
                    let owned = serde_json::to_value(&owned.run).expect("typed run");
                    assert_eq!(borrowed, owned);
                }
                (Err(borrowed), Err(owned)) => {
                    assert_eq!(borrowed.path().to_string(), owned.path().to_string());
                    assert_eq!(borrowed.inner().to_string(), owned.inner().to_string());
                }
                _ => panic!("borrowed and owned decodes disagree on acceptance"),
            }
        }
    }
}
