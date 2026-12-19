// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Strict registry authority, slot selection and semantic mutation checks.

use super::*;
use serde_json::json;

fn access() -> RegistryAccess {
    serde_json::from_value(json!({
        "registryOrigin":"https://registry.example",
        "credentials":{"secretName":"registry-auth","secretKey":".dockerconfigjson"},
        "tokenOrigins":["https://auth.example"],
        "ca":{"secretName":"registry-roots","secretKey":"ca.pem"}
    }))
    .unwrap()
}

fn slot() -> crate::kube::deployment::contracts::allocation::AllocationSlot {
    let image = json!({
        "schema":"aiperf.eval.registry-image/1", "repository":"registry.example/eval/controller",
        "manifest_digest":format!("sha256:{}", "a".repeat(64)),
        "config_digest":format!("sha256:{}", "b".repeat(64)),
        "platform":{"os":"linux","architecture":"amd64"}
    });
    serde_json::from_value(json!({
        "schema":crate::kube::deployment::contracts::allocation::SLOT_SCHEMA,"name":"eval-slot",
        "controlNamespace":{"name":"eval-control","uid":"control-uid"},
        "workloadNamespace":{"name":"eval-workload","uid":"workload-uid"},
        "pvc":{"name":"eval-state","uid":"pvc-uid"},
        "controllerServiceAccount":"eval-controller",
        "leaseName":"eval-writer","progressName":"eval-progress",
        "controllerImage":image,"helper":{"image":image,"binary_sha256":"c".repeat(64)},
        "taskCapacity":{"pods":4,"cpuMillis":16000,"memoryBytes":1_u64<<35,"storageBytes":1_u64<<40},
        "credentials":[], "results":{"url":"https://results.example","audience":"eval-results"}
    })).unwrap()
}

fn spec(
    slot: &crate::kube::deployment::contracts::allocation::AllocationSlot,
) -> crate::kube::deployment::contracts::deployment::AIPerfEvalSpec {
    serde_json::from_value(json!({
        "input":{"repository":"registry.example/eval/input","manifestDigest":format!("sha256:{}", "d".repeat(64)),
            "inputManifestSha256":"e".repeat(64),"maxCompressedBytes":1024,"maxExpandedBytes":2048,"maxEntries":10},
        "runtime":{"slot":{"namespace":slot.control_namespace.name,"object":{"name":slot.name,"uid":"slot-uid"},"sha256":slot.digest().unwrap()},
            "preparedImagesSha256":"f".repeat(64),"helper":slot.helper},
        "storage":{"pvc":slot.pvc},
        "execution":{"topology":"controller_only","controllerResources":{"cpuMillis":2000,"memoryBytes":4096},
            "taskCapacity":slot.task_capacity,"policySha256":"a".repeat(64)}
    })).unwrap()
}

#[test]
fn registry_origins_are_exact_https_authority_and_secret_references_are_closed() {
    let base = access();
    base.validate().unwrap();
    assert!(base.authorizes("https://registry.example"));
    assert!(!base.authorizes("https://registry.example/"));
    assert!(!base.authorizes("https://elsewhere.example"));
    for origin in [
        "http://registry.example",
        "https://registry.example/",
        "https://REGISTRY.example",
        "https://registry.example:443",
        "https://user@registry.example",
        "https://registry.example/path",
        "https://registry.example?scope=all",
        "https://registry.example#fragment",
        "https://registry.example\n",
    ] {
        let mut changed = base.clone();
        changed.registry_origin = origin.into();
        assert!(changed.validate().is_err(), "accepted {origin:?}");
        changed = base.clone();
        changed.token_origins = vec![origin.into()];
        assert!(changed.validate().is_err(), "accepted token {origin:?}");
    }
    let mut changed = base.clone();
    changed.token_origins = vec!["https://auth.example".into(); 2];
    assert!(changed.validate().is_err());
    changed.token_origins = (0..33)
        .map(|index| format!("https://auth{index}.example"))
        .collect();
    assert!(changed.validate().is_err());
    for key in ["", "../outside", "key/part", "private-key\n"] {
        changed = base.clone();
        changed.credentials.as_mut().unwrap().secret_key = key.into();
        assert!(changed.validate().is_err());
    }
    let mut value = serde_json::to_value(&base).unwrap();
    value["credentials"]["value"] = json!("private-value-canary");
    assert!(serde_json::from_value::<RegistryAccess>(value).is_err());
    changed = base;
    changed.credentials = None;
    assert!(
        changed.validate().is_err(),
        "no credential-bearing token authority without credentials"
    );
    changed.token_origins.clear();
    changed.validate().unwrap(); // Explicit anonymous registry with admitted private CA.
    changed.ca = None;
    assert!(
        changed.validate().is_err(),
        "use absent descriptor for ordinary anonymous access"
    );
}

#[test]
fn registry_selection_is_exact_slot_admitted_and_semantically_immutable() {
    let mut slot = slot();
    let no_access_slot = serde_json::to_value(&slot).unwrap();
    assert!(no_access_slot.get("registryAccess").is_none());
    let mut selected = spec(&slot);
    assert!(
        serde_json::to_value(&selected)
            .unwrap()
            .get("registryAccess")
            .is_none()
    );
    let old = selected.clone();
    slot.registry_access = vec![access()];
    selected.runtime.slot.sha256 = slot.digest().unwrap();
    selected.registry_access = Some(access());
    selected.validate_slot(&slot).unwrap();
    assert_ne!(
        selected.semantic_digest().unwrap(),
        old.semantic_digest().unwrap()
    );
    let mut altered = selected.clone();
    altered
        .registry_access
        .as_mut()
        .unwrap()
        .credentials
        .as_mut()
        .unwrap()
        .secret_name = "unadmitted-auth".into();
    assert!(altered.validate_slot(&slot).is_err());
    assert!(altered.validate_update(&selected).is_err());
    altered = selected.clone();
    altered.registry_access.as_mut().unwrap().token_origins =
        vec!["https://unadmitted.example".into()];
    assert!(altered.validate_slot(&slot).is_err());
    altered = selected.clone();
    altered
        .registry_access
        .as_mut()
        .unwrap()
        .ca
        .as_mut()
        .unwrap()
        .secret_key = "other.pem".into();
    assert!(altered.validate_slot(&slot).is_err());
    altered = selected;
    altered.registry_access.as_mut().unwrap().registry_origin = "https://foreign.example".into();
    assert!(altered.validate().is_err());
    slot.registry_access.push(access());
    assert!(
        slot.validate().is_err(),
        "one descriptor per registry origin"
    );
    slot.registry_access = (0..33)
        .map(|index| {
            let mut item = access();
            item.registry_origin = format!("https://registry{index}.example");
            item
        })
        .collect();
    assert!(slot.validate().is_err());
}
