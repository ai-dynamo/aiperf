// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Versioned plan readers retain resolved runtime policy without reinterpreting /1.

use super::*;
use crate::capture::run_config::{EVAL_SCHEMA_ID, EVAL_SCHEMA_V2_ID};

fn runtime() -> Value {
    serde_json::json!({
        "backend":"kubernetes",
        "helper_protocol_version":2,
        "startup":{"profile":"kubernetes_root_entrypoint", "identity":{"uid":0,"gid":0}},
        "budgets":{
            "policy":"ready_v2","admission_wait_seconds":600.0,
            "agent_provision_seconds":1200.0,"verifier_provision_seconds":1800.0,
            "sources":["harbor_default","operator","task_environment"]
        }
    })
}

#[test]
fn seed_schema_versions_preserve_v1_and_bind_effective_runtime() {
    let dir = tempfile::tempdir().unwrap();
    write_minimal_plan(dir.path());
    let path = dir.path().join("plan.json");
    let mut value: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let v1 = read_plan(dir.path()).unwrap();
    assert!(!v1.comparability.contains_key("schema"));
    assert!(!v1.comparability.contains_key("runtime"));
    value["schema"] = EVAL_SCHEMA_V2_ID.into();
    value["runtime"] = runtime();
    std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let new = read_plan(dir.path()).unwrap();
    assert_eq!(new.comparability["schema"], EVAL_SCHEMA_V2_ID);
    assert_ne!(v1.comparability, new.comparability);
    for (field, changed) in [
        ("backend", serde_json::json!("docker")),
        (
            "budgets",
            serde_json::json!({"policy":"ready_v2","admission_wait_seconds":601.0,
            "agent_provision_seconds":1200.0,"verifier_provision_seconds":1800.0,
            "sources":["operator","operator","task_environment"]}),
        ),
    ] {
        let mut changed_value = value.clone();
        changed_value["runtime"][field] = changed;
        if field == "backend" {
            changed_value["runtime"]["startup"] =
                serde_json::json!({"profile":"docker_image_default"});
        }
        std::fs::write(&path, serde_json::to_vec(&changed_value).unwrap()).unwrap();
        let changed = read_plan(dir.path()).unwrap();
        assert_ne!(
            changed.comparability["runtime"],
            new.comparability["runtime"]
        );
    }
    for bad in ["aiperf.eval/0", "aiperf.eval/3"] {
        let mut bad_value = value.clone();
        bad_value["schema"] = bad.into();
        std::fs::write(&path, serde_json::to_vec(&bad_value).unwrap()).unwrap();
        assert!(read_plan(dir.path()).is_err());
    }
    value["schema"] = EVAL_SCHEMA_ID.into();
    std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    assert!(
        read_plan(dir.path()).is_err(),
        "old schema cannot gain inferred runtime identity"
    );
}

#[test]
fn startup_is_recorded_not_inferred_and_changes_direct_and_suite_comparability() {
    let dir = tempfile::tempdir().unwrap();
    write_minimal_plan(dir.path());
    let path = dir.path().join("plan.json");
    let mut value: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    value["schema"] = EVAL_SCHEMA_V2_ID.into();
    value["runtime"] = runtime();
    std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let known = read_plan(dir.path()).unwrap();
    assert!(known.seed_runtime.as_ref().unwrap().startup.is_some());
    value["runtime"].as_object_mut().unwrap().remove("startup");
    std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let unknown = read_plan(dir.path()).unwrap();
    assert!(unknown.seed_runtime.as_ref().unwrap().startup.is_none());
    assert_ne!(
        known.comparability["runtime"],
        unknown.comparability["runtime"]
    );
    let mut value = suite();
    let known = read_suite_fixture(&path, value.clone()).unwrap();
    value["environment"]["gold"]["runtime"]
        .as_object_mut()
        .unwrap()
        .remove("startup");
    let unknown = read_suite_fixture(&path, value).unwrap();
    assert!(
        unknown.environment.as_ref().unwrap()["gold"]
            .runtime
            .as_ref()
            .unwrap()
            .startup
            .is_none()
    );
    assert_ne!(
        known.comparability["runtime"],
        unknown.comparability["runtime"]
    );
    for startup in [
        serde_json::json!({"profile":"kubernetes_root_entrypoint", "identity":{"uid":1000,"gid":0}}),
        serde_json::json!({"profile":"kubernetes_root_entrypoint"}),
        serde_json::json!({"profile":"docker_image_default"}),
        serde_json::json!({"profile":"unknown"}),
    ] {
        let mut invalid = runtime();
        invalid["startup"] = startup;
        let parsed =
            serde_json::from_value::<crate::model::wire::task::runtime::RuntimeDisclosure>(invalid);
        assert!(parsed.is_err() || !parsed.unwrap().is_valid());
    }
}

#[test]
fn seed_new_schema_refuses_missing_or_invalid_runtime() {
    let dir = tempfile::tempdir().unwrap();
    write_minimal_plan(dir.path());
    let path = dir.path().join("plan.json");
    let mut value: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    value["schema"] = EVAL_SCHEMA_V2_ID.into();
    for bad in [
        Value::Null,
        serde_json::json!({}),
        {
            let mut bad = runtime();
            bad["helper_protocol_version"] = 0.into();
            bad
        },
        {
            let mut bad = runtime();
            bad["budgets"]["agent_provision_seconds"] = (-1).into();
            bad
        },
        {
            let mut bad = runtime();
            bad["budgets"]["hidden_limit"] = 60.into();
            bad
        },
    ] {
        value["runtime"] = bad;
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        assert!(read_plan(dir.path()).is_err());
    }
}

fn suite() -> Value {
    let mut value = eligibility_suite_plan_json();
    value["schema"] = EVAL_SCHEMA_V2_ID.into();
    value["config"]["schema"] = EVAL_SCHEMA_V2_ID.into();
    value["tasks"] = serde_json::json!([{"name":"gold","ordinal":0,"harbor_sha256":"11".repeat(32),
        "source_digest":"22".repeat(32),"normalized_package_digest":"33".repeat(32)}]);
    value["environment"] = serde_json::json!({"gold":{"network":"public","unenforced_requests":{},"runtime":runtime()}});
    value
}

#[test]
fn suite_schema_versions_bind_per_task_runtime_without_rewriting_legacy_fields() {
    let path = Path::new("plan.json");
    let old = read_suite_fixture(path, eligibility_suite_plan_json()).unwrap();
    assert!(!old.comparability.contains_key("schema"));
    assert!(!old.comparability.contains_key("runtime"));
    let value = suite();
    let new = read_suite_fixture(path, value.clone()).unwrap();
    assert_eq!(new.task_ids, ["gold"]);
    assert_eq!(new.comparability["schema"], EVAL_SCHEMA_V2_ID);
    let mut changed = value.clone();
    changed["environment"]["gold"]["runtime"]["budgets"]["agent_provision_seconds"] = 2400.into();
    let changed = read_suite_fixture(path, changed).unwrap();
    assert_ne!(
        changed.comparability["runtime"],
        new.comparability["runtime"]
    );
    assert_eq!(
        changed.comparability_key, new.comparability_key,
        "runtime fields remain an independent comparison check even for hand-edited keys"
    );
    for schema in [EVAL_SCHEMA_ID, "aiperf.eval/3"] {
        let mut bad = value.clone();
        bad["schema"] = schema.into();
        assert!(read_suite_fixture(path, bad).is_err());
    }
}

#[test]
fn suite_new_schema_requires_matching_schema_and_complete_valid_runtime() {
    let path = Path::new("plan.json");
    for bad in [
        {
            let mut bad = suite();
            bad["config"]["schema"] = EVAL_SCHEMA_ID.into();
            bad
        },
        {
            let mut bad = suite();
            bad.as_object_mut().unwrap().remove("environment");
            bad
        },
        {
            let mut bad = suite();
            bad["environment"]["gold"]
                .as_object_mut()
                .unwrap()
                .remove("runtime");
            bad
        },
        {
            let mut bad = suite();
            bad["environment"]["gold"]["runtime"]["budgets"]["policy"] = "current_v1".into();
            bad
        },
        {
            let mut bad = suite();
            bad["environment"]["gold"]["runtime"]["helper_protocol_version"] = 0.into();
            bad
        },
    ] {
        assert!(read_suite_fixture(path, bad).is_err());
    }
}
