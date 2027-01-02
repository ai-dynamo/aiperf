// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Open Lab authored controls applied to a resolved agent spec.
//!
//! The spec is resolved here because `resolve_agent_spec` is this module's
//! contract; the controls themselves are `crate::execution::task::openlab`'s. These
//! proofs live with the resolver so `aiperf-eval-task` keeps no dev edge back
//! into this package.

use std::num::NonZeroU32;
use std::path::Path;

use crate::capture::run_config::EvalRunConfig;
use crate::execution::task::openlab::OpenlabControls;
use aiperf_core::model::agent::spec::{AgentProgram, ToolCatalog};

use super::resolve_agent_spec;

fn fixture() -> tempfile::TempDir {
    fn copy(source: &Path, dest: &Path) {
        std::fs::create_dir_all(dest).unwrap();
        for entry in std::fs::read_dir(source).unwrap() {
            let entry = entry.unwrap();
            let path = dest.join(entry.file_name());
            if entry.file_type().unwrap().is_dir() {
                copy(&entry.path(), &path);
            } else {
                std::fs::copy(entry.path(), path).unwrap();
            }
        }
    }
    let root = tempfile::tempdir().unwrap();
    copy(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../aiperf/fixtures/openlab_overlay"),
        root.path(),
    );
    root
}

fn config(root: &Path, task: &str) -> EvalRunConfig {
    serde_json::from_value(serde_json::json!({
        "schema":"aiperf.eval/1",
        "dataset":{"kind":"openlab","overlay":root,"tasks":[task]},
        "endpoint_profiles":{"primary":{"urls":["http://127.0.0.1:1/v1"],"model":"test","streaming":true}},
        "agent":{"kind":"native","preset":"aiperf-shell-v1","limits":{"model_calls":4},
                 "sampling":{"temperature":0.0,"max_output_tokens":128}},
        "sandbox":{}
    }))
    .unwrap()
}

#[test]
fn malformed_bash_catalog_refuses_without_inventing_schema_fields() {
    let root = fixture();
    let config = config(root.path(), "live-agent");
    let mut spec = resolve_agent_spec(&config, "fix it", None).unwrap();
    let AgentProgram::ToolLoop(program) = &mut std::sync::Arc::make_mut(&mut spec).program;
    let mut tools = program.tools.entries().to_vec();
    tools
        .iter_mut()
        .find(|tool| tool.name == "bash")
        .unwrap()
        .parameters =
        bytes::Bytes::from_static(br#"{"type":"object","properties":{"command":42}}"#);
    program.tools = ToolCatalog::new(tools).unwrap();
    let error = OpenlabControls {
        model_calls: 2,
        command_timeout_ns: 1_000_000,
        history_bytes: 1024,
        command_bytes: Some(7),
    }
    .apply(std::sync::Arc::make_mut(&mut spec))
    .unwrap_err();
    assert!(error.to_string().contains("no command schema"));
}

#[test]
fn tool_concurrency_is_bound_even_when_the_base_digest_is_unchanged() {
    let root = fixture();
    let config = config(root.path(), "live-agent");
    // The shell presets resolve `bash` as Shared; the overlay must bind the
    // opposite direction too, so flip it to Exclusive here.
    let mut shared = resolve_agent_spec(&config, "fix it", None).unwrap();
    let mut exclusive = shared.clone();
    let AgentProgram::ToolLoop(program) = &mut std::sync::Arc::make_mut(&mut exclusive).program;
    let mut tools = program.tools.entries().to_vec();
    tools
        .iter_mut()
        .find(|tool| tool.name == "bash")
        .unwrap()
        .concurrency = aiperf_core::model::agent::spec::ToolConcurrency::Exclusive;
    program.tools = ToolCatalog::new(tools).unwrap();
    assert_eq!(shared.definition_digest, exclusive.definition_digest);
    let controls = OpenlabControls {
        model_calls: 2,
        command_timeout_ns: 1_000_000,
        history_bytes: 1024,
        command_bytes: Some(7),
    };
    controls
        .apply(std::sync::Arc::make_mut(&mut shared))
        .unwrap();
    controls
        .apply(std::sync::Arc::make_mut(&mut exclusive))
        .unwrap();
    assert_ne!(shared.definition_digest, exclusive.definition_digest);
}

#[test]
fn immutable_caps_narrow_limits_and_catalog_identity_without_granting_tools() {
    let root = fixture();
    let config = config(root.path(), "live-agent");
    let mut spec = resolve_agent_spec(&config, "fix it", None).unwrap();
    let original_digest = spec.definition_digest.clone();
    OpenlabControls {
        model_calls: 2,
        command_timeout_ns: 1_000_000,
        history_bytes: 1024,
        command_bytes: Some(7),
    }
    .apply(std::sync::Arc::make_mut(&mut spec))
    .unwrap();
    assert_eq!(spec.limits.model_calls.get(), 2);
    assert_eq!(spec.limits.command_timeout_ns.get(), 1_000_000);
    assert_eq!(
        spec.limits.history_bytes.map(NonZeroU32::get),
        Some(1024),
        "the Open Lab ceiling applies when the spec declares no history cap"
    );
    assert_ne!(spec.definition_digest, original_digest);
    let AgentProgram::ToolLoop(program) = &spec.program;
    let schema: serde_json::Value =
        serde_json::from_slice(&program.tools.get("bash").unwrap().parameters).unwrap();
    assert_eq!(
        schema["properties"]["command"]["x-aiperf-max-utf8-bytes"],
        7
    );
    assert!(
        schema["properties"]["command"].get("maxLength").is_none(),
        "The preset has no default character ceiling; the \
         authored byte cap must not reintroduce one"
    );
    OpenlabControls {
        model_calls: 2,
        command_timeout_ns: 1_000_000,
        history_bytes: 1024,
        command_bytes: None,
    }
    .apply(std::sync::Arc::make_mut(&mut spec))
    .unwrap();
    let AgentProgram::ToolLoop(program) = &spec.program;
    assert!(program.tools.get("bash").is_none());
    assert!(program.tools.get("submit").is_some());
}

/// Where a preset still declares a character ceiling, the authored byte
/// cap narrows it (the min of the two).
#[test]
fn an_authored_byte_cap_still_narrows_a_declared_character_ceiling() {
    let root = fixture();
    let config = config(root.path(), "live-agent");
    let mut spec = resolve_agent_spec(&config, "fix it", None).unwrap();
    {
        let spec_mut = std::sync::Arc::make_mut(&mut spec);
        let AgentProgram::ToolLoop(program) = &mut spec_mut.program;
        let mut tools = program.tools.entries().to_vec();
        let bash = tools.iter_mut().find(|tool| tool.name == "bash").unwrap();
        let mut parameters: serde_json::Value = serde_json::from_slice(&bash.parameters).unwrap();
        parameters["properties"]["command"]
            .as_object_mut()
            .unwrap()
            .insert("maxLength".into(), 65_536.into());
        bash.parameters = serde_json::to_vec(&parameters).unwrap().into();
        program.tools = ToolCatalog::new(tools).unwrap();
    }
    OpenlabControls {
        model_calls: 2,
        command_timeout_ns: 1_000_000,
        history_bytes: 1024,
        command_bytes: Some(7),
    }
    .apply(std::sync::Arc::make_mut(&mut spec))
    .unwrap();
    let AgentProgram::ToolLoop(program) = &spec.program;
    let schema: serde_json::Value =
        serde_json::from_slice(&program.tools.get("bash").unwrap().parameters).unwrap();
    assert_eq!(
        schema["properties"]["command"]["x-aiperf-max-utf8-bytes"],
        7
    );
    assert_eq!(schema["properties"]["command"]["maxLength"], 7);
}
