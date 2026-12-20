// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Source-derived runner schema. The wire Rust AST, not the authoring schema,
//! owns fields, variants, nullability, and numeric widths. Unsupported shapes
//! fail generation rather than quietly becoming unconstrained JSON.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};
use syn::{Fields, GenericArgument, Item, Lit, Meta, PathArguments, Type};

#[derive(Default)]
struct Serde {
    values: BTreeMap<String, Vec<String>>,
}

impl Serde {
    fn read(attrs: &[syn::Attribute]) -> Self {
        let mut result = Self::default();
        for attr in attrs.iter().filter(|attr| attr.path().is_ident("serde")) {
            let items = attr
                .parse_args_with(
                    syn::punctuated::Punctuated::<Meta, syn::Token![,]>::parse_terminated,
                )
                .expect("parse serde attributes");
            for item in items {
                let key = item
                    .path()
                    .get_ident()
                    .expect("serde attribute key")
                    .to_string();
                let value = match item {
                    Meta::Path(_) => String::new(),
                    Meta::NameValue(value) => match value.value {
                        syn::Expr::Lit(syn::ExprLit {
                            lit: Lit::Str(value),
                            ..
                        }) => value.value(),
                        _ => panic!("unsupported serde attribute value"),
                    },
                    Meta::List(_) => panic!("unsupported nested serde attribute {key}"),
                };
                result.values.entry(key).or_default().push(value);
            }
        }
        result
    }

    fn has(&self, key: &str) -> bool {
        self.values.contains_key(key)
    }

    fn get(&self, key: &str) -> Option<&str> {
        self.values.get(key)?.first().map(String::as_str)
    }
}

struct Generator {
    items: BTreeMap<String, Item>,
    definitions: Map<String, Value>,
    protocol: syn::File,
}

fn source(path: &Path) -> syn::File {
    syn::parse_file(&std::fs::read_to_string(path).expect("read wire source"))
        .unwrap_or_else(|error| panic!("parse {}: {error}", path.display()))
}

impl Generator {
    fn new(root: &Path) -> Self {
        let mut paths = std::fs::read_dir(root.join("crates/core/src/config/model"))
            .expect("wire model directory")
            .map(|entry| entry.expect("wire source entry").path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "rs"))
            .collect::<Vec<_>>();
        let config_file_count = paths.len();
        paths.extend(
            [
                "crates/core/src/config/logging.rs",
                "crates/core/src/model/exchange/endpoint.rs",
                "crates/core/src/model/exchange/measure/reuse.rs",
                "crates/core/src/model/report/export_config.rs",
                "crates/core/src/model/report/profile_contract.rs",
                "crates/core/src/model/agent/spec.rs",
                "crates/core/src/model/metrics/grader_engine.rs",
            ]
            .map(|path| root.join(path)),
        );
        let protocol = source(&root.join("crates/core/src/protocol/runner_v2/request.rs"));
        let mut items = BTreeMap::new();
        for (index, file) in paths
            .iter()
            .map(|path| source(path))
            .chain([protocol.clone()])
            .enumerate()
        {
            for item in file.items {
                let name = match &item {
                    Item::Struct(item) => item.ident.to_string(),
                    Item::Enum(item) => item.ident.to_string(),
                    _ => continue,
                };
                if index >= config_file_count
                    && index < paths.len()
                    && ![
                        "WebSocketCorrelation",
                        "EndpointAuthType",
                        "SageMakerRouting",
                        "HttpEnvironmentDefaults",
                        "ConnectionReuseStrategy",
                        "MetricVisibility",
                        "AgentPresetId",
                        "TrajectoryMode",
                        "GraderEngine",
                        "ProfileArtifactContract",
                        "LogLevel",
                        "Logging",
                    ]
                    .contains(&name.as_str())
                {
                    continue;
                }
                assert!(
                    items.insert(name.clone(), item).is_none(),
                    "duplicate wire type {name}"
                );
            }
        }
        Self {
            items,
            definitions: Map::new(),
            protocol,
        }
    }

    fn reference(&mut self, name: &str) -> Value {
        if !self.definitions.contains_key(name) {
            self.definitions.insert(name.into(), Value::Null);
            let schema = self.definition(name);
            self.definitions.insert(name.into(), schema);
        }
        json!({"$ref": format!("#/$defs/{name}")})
    }

    fn ty(&mut self, ty: &Type) -> Value {
        if let Type::Tuple(tuple) = ty {
            let items = tuple.elems.iter().map(|ty| self.ty(ty)).collect::<Vec<_>>();
            return json!({"type": "array", "prefixItems": items, "minItems": items.len(), "maxItems": items.len()});
        }
        let Type::Path(path) = ty else {
            panic!("unsupported wire type shape")
        };
        let segment = path.path.segments.last().expect("type name");
        let name = segment.ident.to_string();
        let args = match &segment.arguments {
            PathArguments::None => Vec::new(),
            PathArguments::AngleBracketed(args) => args
                .args
                .iter()
                .filter_map(|arg| match arg {
                    GenericArgument::Type(ty) => Some(ty),
                    _ => None,
                })
                .collect(),
            _ => panic!("unsupported type arguments for {name}"),
        };
        match name.as_str() {
            "String" | "PathBuf" => json!({"type": "string"}),
            "bool" => json!({"type": "boolean"}),
            "f32" | "f64" | "Number" => json!({"type": "number"}),
            "u16" => json!({"type": "integer", "minimum": 0, "maximum": u16::MAX}),
            "u32" => json!({"type": "integer", "minimum": 0, "maximum": u32::MAX}),
            "u64" | "usize" => json!({"type": "integer", "minimum": 0, "maximum": u64::MAX}),
            "i64" => json!({"type": "integer", "minimum": i64::MIN, "maximum": i64::MAX}),
            "NonZeroU32" => json!({"type": "integer", "minimum": 1, "maximum": u32::MAX}),
            "NonZeroU64" => json!({"type": "integer", "minimum": 1, "maximum": u64::MAX}),
            "Value" => json!({}),
            // RawValue is wire-transparent retained JSON text; the schema
            // stays unconstrained exactly like a plain Value.
            "RawValue" => json!({}),
            "Box" => self.ty(args[0]),
            "Option" | "RequiredOption" => json!({"anyOf": [self.ty(args[0]), {"type": "null"}]}),
            "Vec" | "BTreeSet" => {
                let mut value = json!({"type": "array", "items": self.ty(args[0])});
                if name == "BTreeSet" {
                    value["uniqueItems"] = json!(true);
                }
                value
            }
            "BTreeMap" | "HashMap" | "Map" => {
                json!({"type": "object", "additionalProperties": self.ty(args[1])})
            }
            "HeaderList" => json!({"type": "object", "additionalProperties": {"type": "string"}}),
            _ => self.reference(&name),
        }
    }

    fn definition(&mut self, name: &str) -> Value {
        if name == "PhaseSessions" {
            // The hand serde implementations accept a numeric count or the
            // literal full-pass spelling rather than externally tagged variants.
            return json!({"anyOf": [
                {"type": "integer", "minimum": 0, "maximum": u64::MAX},
                {"type": "string", "enum": ["all"]},
            ]});
        }
        // These hand Deserialize implementations decode through their field DTOs.
        let decoded = match name {
            "WandbExport" => "WandbExportFields",
            "WebSocketTransportConfig" => "WebSocketTransportConfigRaw",
            _ => name,
        };
        let item = self
            .items
            .get(decoded)
            .unwrap_or_else(|| panic!("unregistered wire type {decoded}"))
            .clone();
        match item {
            Item::Struct(item) => match &item.fields {
                Fields::Unnamed(fields) if fields.unnamed.len() == 1 => {
                    self.ty(&fields.unnamed[0].ty)
                }
                Fields::Named(_) => {
                    let mut value = self.fields(&item.fields);
                    if name == "ServerProfilerConfig" {
                        // The wire validator requires a present profiler URL
                        // list to be nonempty; preserve that constraint in the
                        // published schema just as the Config-v2 fragment does.
                        for branch in value["properties"]["urls"]["anyOf"]
                            .as_array_mut()
                            .expect("optional profiler URL list")
                        {
                            if branch["type"] == "array" {
                                branch["minItems"] = json!(1);
                            }
                        }
                    }
                    value
                }
                _ => panic!("unsupported struct {name}"),
            },
            Item::Enum(item) => {
                let serde = Serde::read(&item.attrs);
                // The inbound schema must omit runtime-only and write-only
                // variants, just as fields omit skip/skip_deserializing members.
                let variants = item.variants.iter().filter(|variant| {
                    let attrs = Serde::read(&variant.attrs);
                    !attrs.has("skip") && !attrs.has("skip_deserializing")
                });
                if name == "DispatchMode" {
                    // Its normalized-wire macro emits these Rust variant names in lowercase.
                    return json!({"type": "string", "enum": variants.map(|v| v.ident.to_string().to_lowercase()).collect::<Vec<_>>()});
                }
                let mut branches = Vec::new();
                let mut units = Vec::new();
                for variant in variants {
                    let attrs = Serde::read(&variant.attrs);
                    let spelling = attrs.get("rename").map(str::to_owned).unwrap_or_else(|| {
                        let name = variant.ident.to_string();
                        match serde.get("rename_all") {
                            Some("snake_case") => snake_case(&name),
                            Some("kebab-case") => snake_case(&name).replace('_', "-"),
                            Some("lowercase") => name.to_lowercase(),
                            Some("UPPERCASE") => name.to_uppercase(),
                            None => name,
                            other => panic!("unsupported enum casing {other:?}"),
                        }
                    });
                    let mut spellings = vec![spelling.clone()];
                    spellings.extend(attrs.values.get("alias").into_iter().flatten().cloned());
                    let mut value = match &variant.fields {
                        Fields::Unit => {
                            units.extend(spellings);
                            continue;
                        }
                        Fields::Named(_) => self.fields(&variant.fields),
                        Fields::Unnamed(fields) if fields.unnamed.len() == 1 => {
                            let value = self.ty(&fields.unnamed[0].ty);
                            self.expand(value)
                        }
                        _ => panic!("unsupported variant {name}::{spelling}"),
                    };
                    if let Some(tag) = serde.get("tag") {
                        value["properties"][tag] = json!({"type": "string", "enum": spellings});
                        value["required"]
                            .as_array_mut()
                            .expect("variant fields")
                            .push(json!(tag));
                    } else {
                        assert!(serde.has("untagged"), "unsupported external enum {name}");
                    }
                    branches.push(value);
                }
                if !units.is_empty() {
                    if let Some(tag) = serde.get("tag") {
                        branches.push(json!({"type": "object", "additionalProperties": false,
                            "properties": {tag: {"type": "string", "enum": units}}, "required": [tag]}));
                    } else {
                        branches.push(json!({"type": "string", "enum": units}));
                    }
                }
                if branches.len() == 1 {
                    branches.remove(0)
                } else {
                    json!({"anyOf": branches})
                }
            }
            _ => unreachable!(),
        }
    }

    fn expand(&mut self, value: Value) -> Value {
        match value.get("$ref").and_then(Value::as_str) {
            Some(reference) => self.definitions[reference.trim_start_matches("#/$defs/")].clone(),
            None => value,
        }
    }

    fn fields(&mut self, fields: &Fields) -> Value {
        let mut value = json!({"type": "object", "properties": {}, "required": [], "additionalProperties": false});
        let mut flattened = Vec::new();
        for field in fields {
            let serde = Serde::read(&field.attrs);
            if serde.has("skip") || serde.has("skip_deserializing") {
                continue;
            }
            if serde.has("flatten") {
                let schema = self.ty(&field.ty);
                flattened.push(self.expand(schema));
                continue;
            }
            let name = serde
                .get("rename")
                .map(str::to_owned)
                .unwrap_or_else(|| field.ident.as_ref().expect("named field").to_string());
            // An optional field with a custom deserializer (`default` +
            // `deserialize_with` on `Option<T>`) is optional-but-NON-null:
            // the custom deserializer owns present-value decoding and rejects
            // an explicit `null` (the profile artifact contract), so the
            // schema must not advertise the null branch. Plain optional
            // fields keep the nullable `anyOf`.
            let non_null_optional = type_name(&field.ty) == "Option"
                && serde.has("default")
                && serde.has("deserialize_with");
            let mut schema = if non_null_optional {
                self.ty(option_inner(&field.ty).expect("Option inner type"))
            } else {
                self.ty(&field.ty)
            };
            if name == "media_uuids" && type_name(&field.ty) == "bool" && serde.has("default") {
                schema["default"] = json!(false);
            }
            let required_option = type_name(&field.ty) == "RequiredOption";
            let optional = !required_option
                && (serde.has("default")
                    || (type_name(&field.ty) == "Option" && !serde.has("deserialize_with")));
            value["properties"][&name] = schema.clone();
            let mut aliases = serde.values.get("alias").cloned().unwrap_or_default();
            // The executable decoder accepts a camelCase twin for every key.
            if self.protocol.items.iter().any(|item| matches!(item, Item::Fn(item) if item.sig.ident == "normalize_direct_wire_value")) {
                let camel = camel_case(&name);
                if camel != name && !aliases.contains(&camel) { aliases.push(camel); }
            }
            for alias in &aliases {
                value["properties"][alias] = schema.clone();
                value
                    .as_object_mut()
                    .unwrap()
                    .entry("allOf")
                    .or_insert(json!([]))
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"not": {"required": [name, alias]}}));
            }
            if !optional {
                if aliases.is_empty() {
                    value["required"].as_array_mut().unwrap().push(json!(name));
                } else {
                    let alternatives = std::iter::once(&name)
                        .chain(aliases.iter())
                        .map(|key| json!({"required": [key]}))
                        .collect::<Vec<_>>();
                    value
                        .as_object_mut()
                        .unwrap()
                        .entry("allOf")
                        .or_insert(json!([]))
                        .as_array_mut()
                        .unwrap()
                        .push(json!({"anyOf": alternatives}));
                }
            }
        }
        for schema in flattened {
            let branches = schema
                .get("anyOf")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_else(|| vec![schema]);
            let bases = value
                .get("anyOf")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_else(|| vec![value.clone()]);
            let merged = bases
                .iter()
                .flat_map(|base| branches.iter().map(|branch| merge_fields(base, branch)))
                .collect::<Vec<_>>();
            value = if merged.len() == 1 {
                merged[0].clone()
            } else {
                json!({"anyOf": merged})
            };
        }
        value
    }

    fn inventory(&self, name: &str) -> Vec<String> {
        let item = self
            .protocol
            .items
            .iter()
            .find_map(|item| match item {
                Item::Const(item) if item.ident == name => Some(item),
                _ => None,
            })
            .expect("protocol field inventory");
        let syn::Expr::Reference(reference) = &*item.expr else {
            panic!("inventory must be a slice")
        };
        let syn::Expr::Array(array) = &*reference.expr else {
            panic!("inventory must be an array")
        };
        array
            .elems
            .iter()
            .map(|expr| match expr {
                syn::Expr::Lit(syn::ExprLit {
                    lit: Lit::Str(value),
                    ..
                }) => value.value(),
                _ => panic!("inventory member must be a string"),
            })
            .collect()
    }

    fn generate(mut self) -> Value {
        self.reference("BenchmarkRun");
        for field in self.inventory("UNSUPPORTED_DIRECT_RUNTIME_FIELDS") {
            let runtime = self.definitions.get_mut("Runtime").expect("runtime DTO");
            let camel = camel_case(&field);
            for spelling in [&field, &camel] {
                runtime["properties"]
                    .as_object_mut()
                    .unwrap()
                    .remove(spelling);
            }
            if let Some(rules) = runtime.get_mut("allOf").and_then(Value::as_array_mut) {
                rules.retain(|rule| !rule.to_string().contains(&format!("\"{field}\"")));
            }
        }
        // The protocol codec currently makes these optional DTO members required
        // on the effective wire. Keep that policy sourced from its executable inventory.
        let required = self.inventory("REQUIRED_DIRECT_CONFIG_FIELDS");
        let nullable = self.inventory("NULLABLE_REQUIRED_DIRECT_CONFIG_FIELDS");
        let unit_interval_fields = self.inventory("DIRECT_CONFIG_UNIT_INTERVAL_FIELDS");
        let cfg = self
            .definitions
            .get_mut("BenchmarkConfig")
            .expect("run cfg");
        cfg["required"] = json!([]);
        for field in &required {
            let camel = camel_case(field);
            let spellings = if camel != *field && cfg["properties"].get(&camel).is_some() {
                vec![field.clone(), camel]
            } else {
                vec![field.clone()]
            };
            for spelling in &spellings {
                if !nullable.contains(field)
                    && let Some(branches) = cfg["properties"][spelling]
                        .get("anyOf")
                        .and_then(Value::as_array)
                {
                    cfg["properties"][spelling] = branches
                        .iter()
                        .find(|branch| branch["type"] != "null")
                        .unwrap()
                        .clone();
                }
            }
            if spellings.len() == 1 {
                cfg["required"].as_array_mut().unwrap().push(json!(field));
            } else {
                let alternatives = spellings
                    .iter()
                    .map(|key| json!({"required": [key]}))
                    .collect::<Vec<_>>();
                cfg.as_object_mut()
                    .unwrap()
                    .entry("allOf")
                    .or_insert(json!([]))
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"anyOf": alternatives}));
            }
        }
        for field in unit_interval_fields {
            let camel = camel_case(&field);
            for spelling in [field, camel] {
                cfg["properties"][&spelling]["minimum"] = json!(0.0);
                cfg["properties"][&spelling]["maximum"] = json!(1.0);
            }
        }
        // Phase variants flatten their common fields into every `Phase.anyOf`
        // branch, so the bounds must land on each live branch, not only on a
        // standalone definition that no reference reaches.
        let phase_unit_interval_fields = self.inventory("DIRECT_PHASE_UNIT_INTERVAL_FIELDS");
        for definition in self.definitions.values_mut() {
            bound_unit_interval_properties(definition, &phase_unit_interval_fields);
        }
        for field in self.inventory("DIRECT_POSITIVE_RUNTIME_FIELDS") {
            let camel = camel_case(&field);
            for spelling in [field, camel] {
                self.definitions["Runtime"]["properties"][&spelling]["minimum"] = json!(1.0);
            }
        }
        for field in self.inventory("DIRECT_MODEL_ITEM_UNIT_INTERVAL_FIELDS") {
            self.definitions["ModelItem"]["properties"][&field]["minimum"] = json!(0.0);
            self.definitions["ModelItem"]["properties"][&field]["maximum"] = json!(1.0);
        }
        // Existing protocol consumers name the effective config definition this way.
        let cfg = self.definitions.remove("BenchmarkConfig").unwrap();
        self.definitions
            .insert("CanonicalBenchmarkConfig".into(), cfg);
        self.definitions["BenchmarkRun"]["properties"]["cfg"] =
            json!({"$ref": "#/$defs/CanonicalBenchmarkConfig"});
        let mut root = self.definition("RunRequestV2");
        for spelling in ["protocol_version", "protocolVersion"] {
            if root["properties"].get(spelling).is_some() {
                root["properties"][spelling]["const"] =
                    json!(aiperf_core::protocol::runner_v2::PROTOCOL_V2);
            }
        }
        root["$schema"] = json!("https://json-schema.org/draft/2020-12/schema");
        root["$id"] =
            json!("https://aiperf.nvidia.com/contracts/runner/v2/benchmark-run.schema.json");
        root["$comment"] = json!(
            "Generated from native wire types by crates/core/tests/protocol/benchmark_run_schema.rs. Do not edit."
        );
        root["title"] = json!("RunRequestV2");
        root["$defs"] = json!(self.definitions);
        root
    }
}

/// Bound every named field, in both spellings, to `[0.0, 1.0]` on an object
/// schema and on each of its composition branches (`anyOf`/`oneOf`/`allOf`).
///
/// Property schemas themselves are not descended into, so only object-level
/// fields carrying one of these names are bounded.
fn bound_unit_interval_properties(schema: &mut Value, fields: &[String]) {
    if let Some(properties) = schema.get_mut("properties").and_then(Value::as_object_mut) {
        for field in fields {
            let camel = camel_case(field);
            for spelling in [field, &camel] {
                if let Some(property) = properties.get_mut(spelling) {
                    property["minimum"] = json!(0.0);
                    property["maximum"] = json!(1.0);
                }
            }
        }
    }
    for keyword in ["anyOf", "oneOf", "allOf"] {
        if let Some(branches) = schema.get_mut(keyword).and_then(Value::as_array_mut) {
            for branch in branches {
                bound_unit_interval_properties(branch, fields);
            }
        }
    }
}

fn merge_fields(base: &Value, branch: &Value) -> Value {
    let mut value = base.clone();
    value["properties"]
        .as_object_mut()
        .expect("flattened object")
        .extend(
            branch["properties"]
                .as_object()
                .expect("flattened branch")
                .clone(),
        );
    value["required"]
        .as_array_mut()
        .unwrap()
        .extend(branch["required"].as_array().unwrap().iter().cloned());
    if let Some(rules) = branch.get("allOf") {
        value
            .as_object_mut()
            .unwrap()
            .entry("allOf")
            .or_insert(json!([]))
            .as_array_mut()
            .unwrap()
            .extend(rules.as_array().unwrap().iter().cloned());
    }
    value
}

fn camel_case(name: &str) -> String {
    let mut out = String::new();
    let mut upper = false;
    for ch in name.chars() {
        if ch == '_' {
            upper = true;
        } else if upper {
            out.extend(ch.to_uppercase());
            upper = false;
        } else {
            out.push(ch);
        }
    }
    out
}

fn type_name(ty: &Type) -> String {
    let Type::Path(path) = ty else {
        panic!("expected named type")
    };
    path.path.segments.last().unwrap().ident.to_string()
}

/// The inner type of an `Option<T>` path type.
fn option_inner(ty: &Type) -> Option<&Type> {
    let Type::Path(path) = ty else {
        return None;
    };
    let segment = path.path.segments.last()?;
    if segment.ident != "Option" {
        return None;
    }
    let PathArguments::AngleBracketed(args) = &segment.arguments else {
        return None;
    };
    args.args.iter().find_map(|arg| match arg {
        GenericArgument::Type(ty) => Some(ty),
        _ => None,
    })
}

fn snake_case(name: &str) -> String {
    let mut out = String::new();
    for (i, ch) in name.chars().enumerate() {
        if ch.is_uppercase() && i > 0 {
            out.push('_');
        }
        out.extend(ch.to_lowercase());
    }
    out
}

#[test]
fn benchmark_run_schema_is_generated_from_wire_types() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let generated = Generator::new(&root).generate();
    let bytes = format!("{}\n", serde_json::to_string_pretty(&generated).unwrap());
    let path = root.join("contracts/runner/v2/benchmark-run.schema.json");
    if std::env::var_os("AIPERF_REGENERATE_BENCHMARK_RUN_SCHEMA").is_some() {
        std::fs::write(&path, &bytes).expect("write generated runner schema");
    }
    assert_eq!(
        std::fs::read_to_string(path).unwrap(),
        bytes,
        "runner schema drift; run make generate-benchmark-run-schema"
    );
}

#[test]
fn profiler_control_schema_keeps_urls_bodies_and_aliases() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let generated = Generator::new(&root).generate();
    let properties = &generated["$defs"]["ServerProfilerConfig"]["properties"];
    for key in ["urls", "start_body", "startBody"] {
        assert!(properties.get(key).is_some(), "missing {key}");
    }
    assert_eq!(properties["urls"]["anyOf"][0]["minItems"], 1);
    assert_eq!(properties["urls"]["anyOf"][0]["type"], "array");
    assert_eq!(properties["start_body"]["anyOf"][0]["type"], "object");
}

#[test]
fn source_generation_tracks_required_nullable_and_alias_changes() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut generator = Generator::new(&root);
    let item = syn::parse_quote! {
        struct Probe {
            #[serde(deserialize_with = "Option::deserialize")]
            nullable: Option<String>,
            #[serde(default, alias = "otherSpelling")]
            other_spelling: bool,
        }
    };
    generator.items.insert("Probe".into(), item);
    let schema = generator.definition("Probe");
    assert_eq!(schema["required"], json!(["nullable"]));
    assert_eq!(schema["properties"]["nullable"]["anyOf"][1]["type"], "null");
    assert_eq!(
        schema["properties"]["otherSpelling"],
        schema["properties"]["other_spelling"]
    );
}

#[test]
fn source_generation_omits_non_deserializable_enum_variants() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut generator = Generator::new(&root);
    let item = syn::parse_quote! {
        #[serde(rename_all = "snake_case")]
        enum Probe {
            Visible,
            #[serde(skip)]
            RuntimeOnly { payload: UnknownRuntimeType },
            #[serde(skip_deserializing)]
            WriteOnly(String),
            #[serde(skip_serializing)]
            ReadOnly,
        }
    };
    generator.items.insert("Probe".into(), item);
    assert_eq!(
        generator.definition("Probe"),
        json!({"type": "string", "enum": ["visible", "read_only"]})
    );
    let preset = generator.definition("AgentPresetId");
    assert!(
        !preset["enum"]
            .as_array()
            .unwrap()
            .contains(&json!("host-defined"))
    );
}

#[test]
fn source_generation_tracks_direct_config_unit_interval_fields() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let generated = Generator::new(&root).generate();
    let properties = &generated["$defs"]["CanonicalBenchmarkConfig"]["properties"];
    for field in [
        "trajectory_start_min_ratio",
        "trajectoryStartMinRatio",
        "trajectory_start_max_ratio",
        "trajectoryStartMaxRatio",
    ] {
        assert_eq!(properties[field]["minimum"], json!(0.0), "{field}");
        assert_eq!(properties[field]["maximum"], json!(1.0), "{field}");
    }
}

#[test]
fn source_generation_tracks_direct_phase_unit_interval_fields() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let generated = Generator::new(&root).generate();
    // Every live phase variant carries the flattened common fields; a bound
    // that reached only the standalone `PhaseCommon` definition would leave
    // the wire unconstrained.
    let branches = generated["$defs"]["Phase"]["anyOf"]
        .as_array()
        .expect("Phase is a union of variant branches");
    assert!(!branches.is_empty());
    for (index, branch) in branches.iter().enumerate() {
        let properties = &branch["properties"];
        for field in ["failed_request_threshold", "failedRequestThreshold"] {
            assert_eq!(properties[field]["minimum"], json!(0.0), "{index} {field}");
            assert_eq!(properties[field]["maximum"], json!(1.0), "{index} {field}");
        }
    }
}

#[test]
fn source_generation_tracks_direct_worker_and_model_weight_domains() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let generated = Generator::new(&root).generate();
    let runtime = &generated["$defs"]["Runtime"]["properties"];
    for field in ["workers", "workers_min", "workersMin"] {
        assert_eq!(runtime[field]["minimum"], json!(1.0), "{field}");
    }
    let model = &generated["$defs"]["ModelItem"]["properties"];
    assert_eq!(model["weight"]["minimum"], json!(0.0));
    assert_eq!(model["weight"]["maximum"], json!(1.0));
}
