// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Golden-fixture contract pinning the template endpoint's Jinja-compatible
//! surface to the pinned Python oracle (ai-dynamo/aiperf @
//! 30e1005d693c45a35c1987f4c06639f3876c97bd).
//!
//! `fixtures/template_contract.json` is authored by hand and its `expect`
//! blocks are captured from the oracle's render semantics by
//! a generator (run with the oracle-locked
//! toolchain; `--check` verifies no drift). Each case drives the real prepared
//! path — `EndpointRegistry::prepare` then `PreparedEndpoint::format_payload`
//! — and compares at the parsed-payload level: the rendered string is
//! transient, so parse-neutral byte differences (tojson ensure_ascii, map key
//! order) are out of contract.
//!
//! Cases whose native outcome intentionally differs from the oracle carry a
//! `native` block and must appear in [`DOCUMENTED_DIVERGENCES`], .

use aiperf_core::endpoints::models::{Media, Turn};
use aiperf_core::endpoints::{EndpointRegistry, PreparedRequest, RawEndpointConfig};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::registry::EndpointId;
use serde::Deserialize;
use serde_json::{Map, Value};

const FIXTURE: &str = include_str!("../fixtures/template_contract.json");

/// Fixture cases whose native behavior is a documented divergence from the
/// oracle.
const DOCUMENTED_DIVERGENCES: &[&str] = &[
    "nonobject-payload-rejected",
    "byname-items-method-unsupported",
];

#[derive(Debug, Deserialize)]
struct Fixture {
    provenance: Provenance,
    cases: Vec<Case>,
}

#[derive(Debug, Deserialize)]
struct Provenance {
    oracle_pin: String,
}

#[derive(Debug, Deserialize)]
struct Case {
    name: String,
    template: String,
    #[serde(default)]
    variables: Variables,
    expect: Expect,
    #[serde(default)]
    native: Option<NativeExpect>,
}

/// A documented native divergence from the oracle outcome for this case.
#[derive(Debug, Deserialize)]
struct NativeExpect {
    status: String,
    note: String,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
enum Expect {
    Ok { payload: Value, rendered: String },
    InvalidJson { rendered: String },
    RenderError,
    CompileError,
}

impl Expect {
    const fn status(&self) -> &'static str {
        match self {
            Self::Ok { .. } => "ok",
            Self::InvalidJson { .. } => "invalid_json",
            Self::RenderError => "render_error",
            Self::CompileError => "compile_error",
        }
    }

    fn rendered(&self) -> &str {
        match self {
            Self::Ok { rendered, .. } | Self::InvalidJson { rendered } => rendered,
            Self::RenderError | Self::CompileError => "<none>",
        }
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct Variables {
    #[serde(flatten)]
    turn: TurnSpec,
    prior_turns: Vec<TurnSpec>,
    primary_model: Option<String>,
    stream: bool,
    extra: Map<String, Value>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct TurnSpec {
    texts: Vec<MediaSpec>,
    images: Vec<MediaSpec>,
    audios: Vec<MediaSpec>,
    videos: Vec<MediaSpec>,
    model: Option<String>,
    role: Option<String>,
    max_tokens: Option<u32>,
    turn_extra: Option<Map<String, Value>>,
}

#[derive(Debug, Deserialize)]
struct MediaSpec {
    #[serde(default)]
    name: Option<String>,
    contents: Vec<String>,
}

fn build_turn(spec: &TurnSpec) -> Turn {
    let media = |items: &[MediaSpec]| {
        items
            .iter()
            .map(|item| Media {
                name: item.name.clone().unwrap_or_default(),
                contents: item.contents.clone(),
                uuids: Vec::new(),
            })
            .collect()
    };
    Turn {
        model: spec.model.clone(),
        role: spec.role.clone(),
        max_tokens: spec.max_tokens,
        texts: media(&spec.texts),
        images: media(&spec.images),
        audios: media(&spec.audios),
        videos: media(&spec.videos),
        extra_body: spec.turn_extra.clone(),
        ..Default::default()
    }
}

fn run_case(registry: &EndpointRegistry, case: &Case) {
    let expected_status = case
        .native
        .as_ref()
        .map_or_else(|| case.expect.status(), |native| native.status.as_str());
    let context = || {
        format!(
            "case `{}` (oracle rendered {})",
            case.name,
            case.expect.rendered()
        )
    };

    let config = RawEndpointConfig {
        urls: vec!["http://localhost:8000".to_owned()],
        template: Some(case.template.clone()),
        streaming: case.variables.stream,
        extra: (!case.variables.extra.is_empty()).then(|| case.variables.extra.clone()),
        ..RawEndpointConfig::default()
    };
    let prepared = match registry.prepare(&EndpointId::new("template").unwrap(), config) {
        Ok(prepared) => prepared,
        Err(error) => {
            assert_eq!(
                expected_status,
                "compile_error",
                "{}: prepare failed: {error}",
                context()
            );
            assert!(
                error.to_string().contains("compile payload template"),
                "{}: compile error must keep the `compile payload template` prefix: {error}",
                context()
            );
            return;
        }
    };

    let mut turns: Vec<Turn> = case.variables.prior_turns.iter().map(build_turn).collect();
    turns.push(build_turn(&case.variables.turn));
    let primary_model = case
        .variables
        .primary_model
        .clone()
        .unwrap_or_else(|| "primary-model".to_owned());
    let request = PreparedRequest::new(
        &primary_model,
        &turns,
        None,
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );

    let outcome = prepared.format_payload(&request);
    match expected_status {
        "ok" => {
            let Expect::Ok { payload, .. } = &case.expect else {
                panic!(
                    "{}: a native override cannot expect `ok` without its own payload",
                    context()
                );
            };
            let plan = outcome.unwrap_or_else(|error| panic!("{}: {error}", context()));
            let body: Value = serde_json::from_slice(
                &plan
                    .materialize_standalone()
                    .unwrap_or_else(|error| panic!("{}: {error}", context())),
            )
            .unwrap_or_else(|error| panic!("{}: {error}", context()));
            assert_eq!(&body, payload, "{}: payload mismatch", context());
        }
        "invalid_json" | "render_error" => {
            let message = outcome.expect_err("expected a payload error").to_string();
            let prefix = if expected_status == "invalid_json" {
                "template did not render valid JSON"
            } else {
                "render payload template"
            };
            assert!(
                message.contains(prefix),
                "{}: expected `{prefix}` in: {message}",
                context()
            );
        }
        "invalid_request" => {
            let error = outcome.expect_err("expected a payload error");
            assert!(
                case.native.is_some(),
                "{}: `invalid_request` expectations require a `native` block: {error}",
                context()
            );
        }
        "compile_error" => panic!(
            "{}: expected a compile error but prepare succeeded",
            context()
        ),
        other => panic!("{}: unknown expected status `{other}`", context()),
    }
}

#[test]
fn template_contract_matches_oracle_fixtures() {
    let fixture: Fixture = serde_json::from_str(FIXTURE).expect("fixture parses");
    assert_eq!(
        fixture.provenance.oracle_pin, "30e1005d693c45a35c1987f4c06639f3876c97bd",
        "fixture provenance must name the pinned oracle revision; \
         regenerate deliberately when the pin advances"
    );

    let registry = EndpointRegistry::builtin().expect("builtin endpoint registry");
    let mut divergences = Vec::new();
    for case in &fixture.cases {
        if let Some(native) = &case.native {
            assert!(
                DOCUMENTED_DIVERGENCES.contains(&case.name.as_str()),
                "case `{}` carries a native override but is not listed in \
                 DOCUMENTED_DIVERGENCES (and the endpoint spec): {}",
                case.name,
                native.note
            );
            divergences.push(case.name.as_str());
        }
        run_case(&registry, case);
    }
    assert_eq!(
        divergences, DOCUMENTED_DIVERGENCES,
        "DOCUMENTED_DIVERGENCES must list exactly the cases carrying a `native` block"
    );
}
