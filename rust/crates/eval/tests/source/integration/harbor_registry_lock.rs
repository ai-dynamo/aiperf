// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Metadata-only registry release lock contract; no task trees are acquired.
//!
//! Acceptance semantics are derived from the pinned Harbor oracle: dataset
//! metrics are carried, unknown row fields are ignored, task paths normalize
//! lexically, commit ids are 40/64-hex of either case, and every network Git
//! URL form Harbor clones is accepted with HTTP userinfo redacted and SSH
//! usernames preserved in identity.

use aiperf_eval::model::wire::import::HarborMetricType;
use aiperf_eval::model::wire::import::{
    HarborDatasetMetadataLockV1, HarborRegistryLockError, source_transport::HarborGitTransport,
};
use aiperf_eval::source::import::{
    HarborRegistryResolution, HarborSource, NativeSourceAcquirer, SourceAcquirer,
};
use aiperf_eval::source::import::{resolve_metadata_lock, resolve_metadata_lock_reference};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const REGISTRY_URL: &str = "https://example.org/harbor/registry.git";
const TASK_URL: &str = "https://example.org/harbor/tasks.git";
const REGISTRY_COMMIT: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const TASK_COMMIT: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

fn task(index: usize) -> Value {
    json!({
        "name": format!("task-{index:03}"),
        "git_url": TASK_URL,
        "git_commit_id": TASK_COMMIT,
        "path": format!("datasets/swebench-verified/task-{index:03}"),
    })
}

fn registry(count: usize) -> Vec<u8> {
    serde_json::to_vec(&json!([
        { "name": "other", "version": "1.0", "description": "other", "tasks": [] },
        { "name": "swebench-verified", "version": "1.0", "description": "Synthetic release", "tasks": (0..count).map(task).collect::<Vec<_>>() }
    ]))
    .expect("synthetic registry")
}

fn resolve(bytes: &[u8]) -> Result<HarborDatasetMetadataLockV1, HarborRegistryLockError> {
    resolve_metadata_lock(
        bytes,
        REGISTRY_URL,
        REGISTRY_COMMIT,
        "swebench-verified",
        "1.0",
    )
}

fn with_tasks(mut f: impl FnMut(&mut Vec<Value>)) -> Vec<u8> {
    let mut value: Value = serde_json::from_slice(&registry(2)).expect("registry JSON");
    f(value[1]["tasks"].as_array_mut().expect("tasks"));
    serde_json::to_vec(&value).expect("registry JSON")
}

#[test]
fn sha256_registry_and_member_commits_round_trip_without_truncation() {
    let revision = "b".repeat(64);
    let bytes = with_tasks(|tasks| tasks[0]["git_commit_id"] = json!(revision));
    let lock = resolve_metadata_lock(
        &bytes,
        REGISTRY_URL,
        &"a".repeat(64),
        "swebench-verified",
        "1.0",
    )
    .unwrap();
    assert_eq!(lock.members()[0].git_commit_id(), revision);
    assert_eq!(lock.registry_git_commit(), "a".repeat(64));
    let encoded = lock.to_json_bytes().unwrap();
    assert_eq!(
        HarborDatasetMetadataLockV1::from_json_bytes(&encoded).unwrap(),
        lock
    );
}

#[test]
fn bare_reference_preserves_first_equivalent_pep440_release_and_head_precedence() {
    for (versions, expected) in [
        (vec!["1.0", "1.0.0"], "1.0"),
        (vec!["1.0.0", "1.0"], "1.0.0"),
        (vec!["v1.0", "1.0"], "v1.0"),
        (vec!["invalid", "1.0rc1", "1.0"], "1.0"),
        (vec!["9.0", "head", "10.0"], "head"),
        (vec!["zeta", "alpha"], "zeta"),
    ] {
        let releases = versions
            .iter()
            .map(|version| {
                json!({
                    "name": "synthetic", "version": version, "description": "fixture",
                    "tasks": [task(0)]
                })
            })
            .collect::<Vec<_>>();
        let bytes = serde_json::to_vec(&releases).unwrap();
        let lock =
            resolve_metadata_lock_reference(&bytes, REGISTRY_URL, REGISTRY_COMMIT, "synthetic")
                .unwrap();
        assert_eq!(lock.version(), expected, "{versions:?}");
        // An explicit VERSION never becomes a task commit or bare-name default.
        let explicit = resolve_metadata_lock_reference(
            &bytes,
            REGISTRY_URL,
            REGISTRY_COMMIT,
            &format!("synthetic@{}", versions[versions.len() - 1]),
        )
        .unwrap();
        assert_eq!(explicit.version(), versions[versions.len() - 1]);
    }
}

#[test]
fn ordered_500_member_metadata_lock_roundtrips_offline() {
    let bytes = registry(500);
    let lock = resolve(&bytes).expect("ordered release");
    assert_eq!(lock.members().len(), 500);
    assert_eq!(lock.members()[0].ordinal(), 0);
    assert_eq!(lock.members()[499].ordinal(), 499);
    assert_eq!(lock.members()[499].name(), "task-499");
    assert_eq!(
        lock.members()[0].path(),
        "datasets/swebench-verified/task-000"
    );
    assert_eq!(lock.members()[0].git_url(), TASK_URL);
    assert_eq!(lock.members()[0].git_commit_id(), TASK_COMMIT);
    assert_eq!(lock.registry_git_url(), REGISTRY_URL);
    assert_eq!(lock.registry_git_commit(), REGISTRY_COMMIT);
    assert_eq!(lock.name(), "swebench-verified");
    assert_eq!(lock.version(), "1.0");
    assert!(lock.metrics().is_empty());
    assert_eq!(
        lock.registry_sha256(),
        format!("{:x}", Sha256::digest(&bytes))
    );
    let serialized = lock.to_json_bytes().expect("serialize lock");
    let reopened =
        HarborDatasetMetadataLockV1::from_json_bytes(&serialized).expect("offline reopen");
    assert_eq!(reopened, lock);
    assert_eq!(reopened.to_json_bytes().expect("stable JSON"), serialized);
    let json: Value = serde_json::from_slice(&serialized).expect("lock JSON");
    assert_eq!(json["schema"], "harbor-dataset-metadata-lock-v1");
    // Metrics-less releases keep the originally published lock shape: no key at all.
    assert!(json.get("metrics").is_none());
    for key in [
        "harbor_publisher_sha256",
        "source_digest",
        "normalized_package_digest",
    ] {
        assert_eq!(json["members"][0][key], "not_acquired");
    }
    assert_eq!(lock.digest_sha256().len(), 64);

    let reverse = with_tasks(|tasks| tasks.reverse());
    assert_eq!(
        resolve(&reverse).expect("reversed release").members()[0].name(),
        "task-001"
    );
    assert_ne!(
        resolve(&registry(2)).expect("release").digest_sha256(),
        resolve(&reverse).expect("reversed release").digest_sha256()
    );
}

#[test]
fn dataset_metrics_parse_with_oracle_defaults_and_bind_the_digest() {
    let with_metrics = |metrics: Value| {
        let mut value: Value = serde_json::from_slice(&registry(1)).expect("registry JSON");
        value[1]["metrics"] = metrics;
        serde_json::to_vec(&value).expect("registry JSON")
    };
    let bytes = with_metrics(json!([
        { "type": "sum" },
        { "type": "uv-script", "kwargs": { "script": "metric.py", "retries": 2 } },
        // The oracle defaults an absent type to `mean`.
        { "kwargs": { "weighted": true } },
        // Unknown fields are ignored by the oracle's pydantic model.
        { "type": "max", "unknown_future_field": [1, 2] }
    ]));
    let lock = resolve(&bytes).expect("metrics-carrying release");
    assert_eq!(lock.metrics().len(), 4);
    assert_eq!(lock.metrics()[0].metric_type, HarborMetricType::Sum);
    assert!(lock.metrics()[0].kwargs.is_empty());
    assert_eq!(lock.metrics()[1].metric_type, HarborMetricType::UvScript);
    assert_eq!(lock.metrics()[1].kwargs["script"].get(), r#""metric.py""#);
    assert_eq!(lock.metrics()[1].kwargs["retries"].get(), "2");
    assert_eq!(lock.metrics()[2].metric_type, HarborMetricType::Mean);
    assert_eq!(lock.metrics()[2].kwargs["weighted"].get(), "true");
    assert_eq!(lock.metrics()[3].metric_type, HarborMetricType::Max);

    let serialized = lock.to_json_bytes().expect("serialize");
    let json: Value = serde_json::from_slice(&serialized).expect("lock JSON");
    assert_eq!(json["metrics"].as_array().expect("metrics").len(), 4);
    // Canonical storage: empty kwargs are omitted, unknown fields are gone.
    assert_eq!(json["metrics"][0], json!({ "type": "sum" }));
    assert_eq!(json["metrics"][3], json!({ "type": "max" }));
    let reopened = HarborDatasetMetadataLockV1::from_json_bytes(&serialized).expect("reopen");
    assert_eq!(reopened, lock);

    // Metrics are digest-bound provenance: changing them changes the lock identity.
    let mean = resolve(&with_metrics(json!([{ "type": "mean" }]))).expect("mean");
    let min = resolve(&with_metrics(json!([{ "type": "min" }]))).expect("min");
    assert_ne!(mean.digest_sha256(), min.digest_sha256());
    assert_ne!(
        mean.digest_sha256(),
        resolve(&registry(1)).expect("no metrics").digest_sha256()
    );
    // Harbor resolves absent and empty metrics alike, but the lock attests the
    // exact registry blob. Different authored bytes remain different provenance.
    let explicit_empty = resolve(&with_metrics(json!([]))).expect("empty metrics");
    let absent = resolve(&registry(1)).expect("absent metrics");
    assert_eq!(explicit_empty.metrics(), absent.metrics());
    assert_ne!(explicit_empty.registry_sha256(), absent.registry_sha256());
    assert_ne!(explicit_empty.digest_sha256(), absent.digest_sha256());
    assert_ne!(
        explicit_empty.to_json_bytes().expect("serialize"),
        absent.to_json_bytes().expect("serialize")
    );
    // Empty metrics in an existing lock add no frame or serialized field. This
    // compares one registry identity, not differently authored registry blobs.
    let absent_bytes = absent.to_json_bytes().expect("serialize");
    let mut empty_lock: Value = serde_json::from_slice(&absent_bytes).expect("lock JSON");
    empty_lock["metrics"] = json!([]);
    let reopened = HarborDatasetMetadataLockV1::from_json_bytes(
        &serde_json::to_vec(&empty_lock).expect("empty metrics lock JSON"),
    )
    .expect("same metrics-less lock identity");
    assert_eq!(reopened, absent);
    assert_eq!(
        reopened.to_json_bytes().expect("canonical lock"),
        absent_bytes
    );

    // Unknown metric kinds fail Harbor's enum validation, so they fail here.
    let invalid = with_metrics(json!([{ "type": "median" }]));
    assert_eq!(
        resolve(&invalid).unwrap_err(),
        HarborRegistryLockError::InvalidRegistryJson
    );
    // Metrics belong to their own release row only.
    let mut foreign: Value = serde_json::from_slice(&registry(1)).expect("registry JSON");
    foreign[0]["metrics"] = json!([{ "type": "sum" }]);
    let foreign = serde_json::to_vec(&foreign).expect("registry JSON");
    assert!(resolve(&foreign).expect("release").metrics().is_empty());
}

// Inject raw JSON rather than json! values: integer precision and duplicate keys
// must reach the importer unchanged, just as they reach the oracle's json.loads.
fn registry_with_raw_metrics(metrics: &str) -> Vec<u8> {
    let mut value: Value = serde_json::from_slice(&registry(1)).expect("registry JSON");
    value[1]["metrics"] = Value::Null;
    serde_json::to_string(&value)
        .expect("registry JSON")
        .replacen("\"metrics\":null", &format!("\"metrics\":{metrics}"), 1)
        .into_bytes()
}

#[test]
fn metric_kwargs_canonicalize_objects_recursively_without_changing_registry_provenance() {
    let kwargs = r#"{"z":[{"z":2,"a":{"z":3,"a":4}}],"a":{"z":5,"a":6}}"#;
    let bytes = registry_with_raw_metrics(&format!(r#"[{{"kwargs":{kwargs}}}]"#));
    let lock = resolve(&bytes).expect("nested metric kwargs");
    assert_eq!(lock.metrics()[0].kwargs["a"].get(), r#"{"a":6,"z":5}"#);
    assert_eq!(
        lock.metrics()[0].kwargs["z"].get(),
        r#"[{"a":{"a":4,"z":3},"z":2}]"#
    );
    assert_eq!(
        lock.registry_sha256(),
        format!("{:x}", Sha256::digest(&bytes))
    );

    // Only reorder the persisted kwargs, keeping the original registry hash and
    // recorded digest. Canonical lock identity must not depend on map insertion order.
    let canonical = lock.to_json_bytes().expect("canonical lock");
    let mut changed: Value = serde_json::from_slice(&canonical).expect("lock JSON");
    changed["metrics"][0]["kwargs"] = serde_json::from_str(kwargs).expect("kwargs JSON");
    let reopened = HarborDatasetMetadataLockV1::from_json_bytes(
        &serde_json::to_vec(&changed).expect("reordered lock JSON"),
    )
    .expect("equivalent recursive object order");
    assert_eq!(reopened, lock);
    assert_eq!(reopened.to_json_bytes().expect("canonical lock"), canonical);

    changed["metrics"][0]["kwargs"]["a"]["z"] = json!(55);
    assert_eq!(
        HarborDatasetMetadataLockV1::from_json_bytes(
            &serde_json::to_vec(&changed).expect("changed lock JSON")
        )
        .unwrap_err(),
        HarborRegistryLockError::DigestMismatch
    );
}

#[test]
fn metric_kwargs_retain_arbitrary_integers_through_lock_roundtrips() {
    // Oracle: json.loads yields Python integers and MetricConfig.kwargs is
    // dict[str, Any], so neither u64 overflow nor float conversion is permitted.
    let metrics = r#"[{"kwargs":{"positive":18446744073709551617,"negative":-9223372036854775809,"nested":[{"huge":123456789012345678901234567890123456789012345678901234567890}]}}]"#;
    let bytes = registry_with_raw_metrics(metrics);
    let lock = resolve(&bytes).expect("arbitrary integer kwargs");
    assert_eq!(
        lock.metrics()[0].kwargs["positive"].get(),
        "18446744073709551617"
    );
    assert_eq!(
        lock.metrics()[0].kwargs["negative"].get(),
        "-9223372036854775809"
    );
    assert_eq!(
        lock.metrics()[0].kwargs["nested"].get(),
        r#"[{"huge":123456789012345678901234567890123456789012345678901234567890}]"#
    );
    let encoded = lock.to_json_bytes().expect("exact integer serialization");
    let reopened =
        HarborDatasetMetadataLockV1::from_json_bytes(&encoded).expect("exact integer reopen");
    assert_eq!(reopened, lock);
    assert_eq!(
        reopened.to_json_bytes().expect("stable integer JSON"),
        encoded
    );

    let tampered = String::from_utf8(encoded)
        .expect("UTF-8 lock JSON")
        .replace("18446744073709551617", "18446744073709551618");
    assert_eq!(
        HarborDatasetMetadataLockV1::from_json_bytes(tampered.as_bytes()).unwrap_err(),
        HarborRegistryLockError::DigestMismatch
    );

    let changed =
        registry_with_raw_metrics(&metrics.replace("18446744073709551617", "18446744073709551618"));
    let changed = resolve(&changed).expect("adjacent large integer");
    assert_ne!(lock.metrics(), changed.metrics());
    assert_ne!(lock.digest_sha256(), changed.digest_sha256());
}

#[test]
fn authored_duplicate_object_keys_follow_json_last_assignment_before_validation() {
    // Oracle Registry.from_path first calls json.loads, then DatasetSpec validates
    // each resulting dict. Superseded fields, even invalid typed values, disappear.
    let bytes = r#"[{
        "name": null, "name": "swebench-verified",
        "version": null, "version": "1.0", "description": "fixture",
        "tasks": null, "tasks": [{
            "name": null, "name": "task-000",
            "git_url": null, "git_url": "__TASK_URL__",
            "git_commit_id": null, "git_commit_id": "__TASK_COMMIT__",
            "path": null, "path": "task"
        }],
        "metrics": [{
            "type": "unknown", "type": "max", "ignored": true,
            "kwargs": {
                "value": null, "value": 18446744073709551617,
                "nested": [{"value": 1, "value": 2}]
            }
        }]
    }]"#
    .replace("__TASK_URL__", TASK_URL)
    .replace("__TASK_COMMIT__", TASK_COMMIT);
    let lock = resolve(bytes.as_bytes()).expect("last assignment on every authored object");
    assert_eq!(lock.members()[0].name(), "task-000");
    assert_eq!(lock.metrics()[0].metric_type, HarborMetricType::Max);
    assert_eq!(
        lock.metrics()[0].kwargs["value"].get(),
        "18446744073709551617"
    );
    assert_eq!(lock.metrics()[0].kwargs["nested"].get(), r#"[{"value":2}]"#);
    let bare = resolve_metadata_lock_reference(
        bytes.as_bytes(),
        REGISTRY_URL,
        REGISTRY_COMMIT,
        "swebench-verified",
    )
    .expect("bare lookup uses the same authored JSON semantics");
    assert_eq!(bare, lock);

    let invalid_last = registry_with_raw_metrics(r#"[{"type":"max","type":"unknown"}]"#);
    assert_eq!(
        resolve(&invalid_last).unwrap_err(),
        HarborRegistryLockError::InvalidRegistryJson
    );
}

#[test]
fn deep_metric_kwargs_canonicalize_and_reject_duplicate_locks_without_recursion() {
    // RawValue validates deep containers iteratively. Canonicalization, emission,
    // and cleanup must do the same, rather than imposing a new parity depth cap.
    std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(|| {
            let depth = 16_384;
            let leaf = r#"{"z":"[{}],: \\ \"","a":"a","value":0,"value":18446744073709551617}"#;
            let canonical_leaf = r#"{"a":"a","value":18446744073709551617,"z":"[{}],: \\ \""}"#;
            let authored = [
                r#"{"z":0,"a":["#.repeat(depth),
                leaf.to_owned(),
                "]}".repeat(depth),
            ]
            .concat();
            let expected = [
                r#"{"a":["#.repeat(depth),
                canonical_leaf.to_owned(),
                r#"],"z":0}"#.repeat(depth),
            ]
            .concat();
            let metrics = [r#"[{"kwargs":{"deep":"#, authored.as_str(), "}}]"].concat();
            let lock = resolve(&registry_with_raw_metrics(&metrics)).expect("deep authored kwargs");
            assert_eq!(lock.metrics()[0].kwargs["deep"].get(), expected);
            let encoded = lock.to_json_bytes().expect("deep lock serialization");
            let reopened = HarborDatasetMetadataLockV1::from_json_bytes(&encoded)
                .expect("deep persisted kwargs");
            assert_eq!(reopened, lock);
            assert_eq!(reopened.to_json_bytes().expect("stable deep lock"), encoded);

            // Exercise error cleanup at the deepest object as well as successful
            // cleanup. Authored duplicates above were last-wins; lock duplicates
            // at the same depth must still fail closed.
            let encoded = String::from_utf8(encoded).expect("UTF-8 lock JSON");
            let duplicated = encoded.replacen(
                r#""value":18446744073709551617"#,
                r#""value":0,"value":18446744073709551617"#,
                1,
            );
            assert_ne!(duplicated, encoded, "deep duplicate fixture must change");
            assert_eq!(
                HarborDatasetMetadataLockV1::from_json_bytes(duplicated.as_bytes()).unwrap_err(),
                HarborRegistryLockError::InvalidLockJson
            );
        })
        .expect("small-stack JSON regression thread")
        .join()
        .expect("deep JSON remains stack-safe");
}

#[test]
fn persisted_metric_configs_reject_duplicate_keys_and_unknown_fields() {
    let lock = resolve(&registry_with_raw_metrics(
        r#"[{"type":"max","kwargs":{"value":2,"nested":[{"value":2}]}}]"#,
    ))
    .expect("metric lock");
    let encoded = String::from_utf8(lock.to_json_bytes().expect("lock JSON")).expect("UTF-8 JSON");
    for (needle, replacement) in [
        (r#""type": "max""#, r#""type": "min", "type": "max""#),
        (r#""value": 2"#, r#""value": 1, "value": 2"#),
        (r#"[{"value":2}]"#, r#"[{"value":1,"value":2}]"#),
        (r#""type": "max""#, r#""type": "max", "unknown": true"#),
    ] {
        let changed = encoded.replacen(needle, replacement, 1);
        assert_ne!(changed, encoded, "fixture mutation must reach {needle}");
        assert_eq!(
            HarborDatasetMetadataLockV1::from_json_bytes(changed.as_bytes()).unwrap_err(),
            HarborRegistryLockError::InvalidLockJson
        );
    }
}

#[test]
fn harbor_authored_member_forms_are_accepted_normalized_and_redacted() {
    // Harbor's stable task identity is (git_url, git_commit_id, path) and imposes
    // no path uniqueness: the same path from another repository or another pin is
    // distinct authored membership, kept in order.
    let repeated_path = with_tasks(|tasks| {
        tasks[1]["path"] = tasks[0]["path"].clone();
        tasks[1]["git_url"] = json!("https://elsewhere.invalid/fork/tasks.git");
    });
    let lock = resolve(&repeated_path).expect("cross-repository path repeat");
    assert_eq!(lock.members().len(), 2);
    assert_eq!(lock.members()[0].path(), lock.members()[1].path());
    assert_ne!(lock.members()[0].git_url(), lock.members()[1].git_url());
    let repeated_pin = with_tasks(|tasks| {
        tasks[1]["path"] = tasks[0]["path"].clone();
        tasks[1]["git_commit_id"] = json!("c".repeat(64));
    });
    assert_eq!(
        resolve(&repeated_pin)
            .expect("same path at another pin")
            .members()
            .len(),
        2
    );

    // Task paths normalize like the oracle's normalize_git_task_path and otherwise
    // preserve every literal authored character a Git tree can hold; a path that
    // resolves to the repository root names the root, like the oracle's Path.
    for (authored, normalized) in [
        ("foo/../bar", "bar"),
        ("foo/./bar", "foo/bar"),
        ("foo//bar", "foo/bar"),
        ("a/b/..", "a"),
        (".", "."),
        ("foo/..", "."),
        ("datasets/my task/x", "datasets/my task/x"),
        ("ünïcode/τ", "ünïcode/τ"),
        ("C:/windows", "C:/windows"),
        ("literal/%2e%2e/path", "literal/%2e%2e/path"),
    ] {
        let bytes = with_tasks(|tasks| tasks[0]["path"] = json!(authored));
        assert_eq!(
            resolve(&bytes).expect("authored path").members()[0].path(),
            normalized,
            "{authored:?}"
        );
    }

    // Every network Git URL form the oracle clones is accepted (https/http/ssh/git,
    // scp-like, private or single-label hosts, IPs, ports). HTTP userinfo is
    // private; SSH usernames remain meaningful public identity.
    for (authored, stored) in [
        ("http://example.org/tasks", "http://example.org/tasks"),
        ("git://example.org/tasks", "git://example.org/tasks"),
        (
            "https://example.org:8443/tasks",
            "https://example.org:8443/tasks",
        ),
        ("https://localhost/tasks", "https://localhost/tasks"),
        ("https://127.0.0.1/tasks", "https://127.0.0.1/tasks"),
        (
            "https://gitlab.example.com/group/tasks.git",
            "https://gitlab.example.com/group/tasks.git",
        ),
        (
            "https://example.org/harbor/tasks.git/",
            "https://example.org/harbor/tasks.git/",
        ),
        (
            "https://example.org/%2e%2e/tasks",
            "https://example.org/%2e%2e/tasks",
        ),
        (
            concat!(
                "https://",
                "fixture-user:",
                "fixture-pass@",
                "example.org/tasks"
            ),
            "https://example.org/tasks",
        ),
        (
            "ssh://git@example.org:2222/harbor/tasks.git",
            "ssh://git@example.org:2222/harbor/tasks.git",
        ),
        (
            "git@example.org:harbor/tasks.git",
            "git@example.org:harbor/tasks.git",
        ),
        (
            "example.org:harbor/tasks.git",
            "example.org:harbor/tasks.git",
        ),
    ] {
        let bytes = with_tasks(|tasks| tasks[0]["git_url"] = json!(authored));
        assert_eq!(
            resolve(&bytes).expect("authored URL").members()[0].git_url(),
            stored,
            "{authored:?}"
        );
    }

    // The registry repository URL identity is redacted the same way.
    let locked = resolve_metadata_lock(
        &registry(1),
        concat!(
            "https://",
            "fixture-user:",
            "fixture-pass@",
            "example.org/harbor/registry.git"
        ),
        REGISTRY_COMMIT,
        "swebench-verified",
        "1.0",
    )
    .expect("credentialed registry URL");
    assert_eq!(
        locked.registry_git_url(),
        "https://example.org/harbor/registry.git"
    );

    // Full Git object ids are 40- or 64-digit hex of either case.
    for commit in [
        "A".repeat(40),
        "b".repeat(64),
        "0123456789aBcDeF0123456789aBcDeF01234567".to_owned(),
    ] {
        let bytes = with_tasks(|tasks| tasks[0]["git_commit_id"] = json!(commit));
        assert_eq!(
            resolve(&bytes).expect("authored commit").members()[0].git_commit_id(),
            commit
        );
    }
}

#[test]
fn private_http_authority_and_original_root_name_survive_public_redaction() {
    let authored = "https://fixture-user:fixture-p%61ss@example.org/tasks";
    let bytes = with_tasks(|tasks| {
        tasks[0]["git_url"] = json!(authored);
        tasks[0]["path"] = json!("nested/..");
    });
    let resolved = HarborRegistryResolution::resolve_reference(
        &bytes,
        REGISTRY_URL,
        REGISTRY_COMMIT,
        "swebench-verified@1.0",
    )
    .unwrap();
    let public = "https://example.org/tasks";
    assert_eq!(resolved.metadata.members()[0].git_url(), public);
    let mut request = Vec::new();
    resolved
        .credentials
        .transport(public)
        .unwrap()
        .write_credential_request(&mut request)
        .unwrap();
    assert_eq!(
        request,
        b"url=https://example.org/tasks\nusername=fixture-user\npassword=fixture-pass\n\n"
    );
    let json = resolved.metadata.to_json_bytes().unwrap();
    let text = String::from_utf8(json.clone()).unwrap();
    for secret in ["fixture-user", "fixture-pass", "fixture-p%61ss", authored] {
        assert!(!text.contains(secret));
        assert!(!format!("{resolved:?}").contains(secret));
    }
    let value: Value = serde_json::from_slice(&json).unwrap();
    assert!(
        value["members"][0]["root_default_task_name"]
            .as_str()
            .is_some()
    );
    assert!(value["members"][1].get("root_default_task_name").is_none());
    let reopened = HarborDatasetMetadataLockV1::from_json_bytes(&json).unwrap();
    assert_eq!(reopened, resolved.metadata);
    assert_eq!(
        reopened.members()[0].default_task_name(),
        resolved.metadata.members()[0].default_task_name()
    );
    assert_eq!(
        resolve(&bytes).unwrap(),
        reopened,
        "metadata-only resolution shares the exact parser"
    );
    let redacted_bytes = with_tasks(|tasks| {
        tasks[0]["git_url"] = json!(public);
        tasks[0]["path"] = json!(".");
    });
    assert_ne!(
        resolve(&redacted_bytes).unwrap().members()[0].default_task_name(),
        reopened.members()[0].default_task_name()
    );
}

#[test]
fn transport_rewrites_bind_private_credentials_to_the_resolved_network_target() {
    let transport = HarborGitTransport::parse(
        "https://fixture-user:fixture-pass@alias.invalid/group/tasks.git",
    )
    .unwrap();
    let resolved = transport
        .rewrite(&[(
            "https://actual.invalid/private/".to_owned(),
            "https://fixture-user:fixture-pass@alias.invalid/group/".to_owned(),
        )])
        .unwrap();
    assert_eq!(
        resolved.public_url(),
        "https://actual.invalid/private/tasks.git"
    );
    let mut request = Vec::new();
    resolved.write_credential_request(&mut request).unwrap();
    assert_eq!(request, b"url=https://actual.invalid/private/tasks.git\nusername=fixture-user\npassword=fixture-pass\n\n");
    for target in ["ext::untrusted ", "file:///private/", "ssh://git@host/"] {
        assert!(
            transport
                .rewrite(&[(
                    target.to_owned(),
                    "https://fixture-user:fixture-pass@alias.invalid/group/".to_owned()
                )])
                .is_err()
        );
    }
    assert!(
        transport
            .rewrite(&[("https://mirror.invalid/".to_owned(), "https://".to_owned())])
            .is_err(),
        "a rewrite must not relocate userinfo into a public path"
    );
    for input in [
        "https://user%0ainject:password@host/repo",
        "https://user:pass%00word@host/repo",
    ] {
        assert!(HarborGitTransport::parse(input).is_err());
    }
}

#[test]
fn refuses_local_authority_and_malformed_identities() {
    // Only paths that escape the repository fail; this is exactly the oracle's
    // normalize_git_task_path refusal set.
    for path in [
        "/absolute",
        "../escape",
        "foo/../../escape",
        "..",
        "foo/bar/../../..",
    ] {
        let bytes = with_tasks(|tasks| tasks[0]["path"] = json!(path));
        assert_eq!(
            resolve(&bytes).unwrap_err(),
            HarborRegistryLockError::Invalid("task path"),
            "{path:?}"
        );
    }
    // Local-authority URLs (file://, bare or relative paths) and forms git itself
    // rejects (query, fragment, missing host, empty repository path) are refused.
    for url in [
        "file:///tmp/tasks",
        "https://example.org/tasks?ref=1",
        "https://example.org/tasks#ref",
        "https://example.org",
        "https://example.org/",
        "https:///tasks",
        "/local/path",
        "../relative/tasks",
        "~/tasks",
        ".private/tasks",
        "tasks/repo",
        "git@example.org",
        "git@example.org:",
        "git@/path",
    ] {
        let bytes = with_tasks(|tasks| tasks[0]["git_url"] = json!(url));
        assert_eq!(
            resolve(&bytes).unwrap_err(),
            HarborRegistryLockError::Invalid("Git URL"),
            "{url:?}"
        );
    }
    for commit in [
        "main".to_owned(),
        "g".repeat(40),
        "a".repeat(39),
        "a".repeat(41),
        "a".repeat(65),
    ] {
        let bytes = with_tasks(|tasks| tasks[0]["git_commit_id"] = json!(commit));
        assert_eq!(
            resolve(&bytes).unwrap_err(),
            HarborRegistryLockError::Invalid("Git commit"),
            "{commit:?}"
        );
    }
    // A pinned lock cannot name a mutable task: the commit field is required even
    // though the oracle's RegistryTaskId allows None (resolved to HEAD later).
    let absent = with_tasks(|tasks| {
        tasks[0]
            .as_object_mut()
            .expect("task")
            .remove("git_commit_id");
    });
    assert_eq!(
        resolve(&absent).unwrap_err(),
        HarborRegistryLockError::InvalidRegistryJson
    );
    // The pinned oracle filters a list of members by name: every match remains.
    let duplicate_name = with_tasks(|tasks| tasks[1]["name"] = tasks[0]["name"].clone());
    let lock = resolve(&duplicate_name).unwrap();
    assert_eq!(lock.members()[0].name(), lock.members()[1].name());
    assert_eq!(lock.members()[0].ordinal(), 0);
    assert_eq!(lock.members()[1].ordinal(), 1);
    assert_eq!(
        HarborDatasetMetadataLockV1::from_json_bytes(&lock.to_json_bytes().unwrap()).unwrap(),
        lock
    );
}

#[test]
fn registry_caps_do_not_bound_harbor_acceptance() {
    // No byte limit on registry input: oversized non-JSON is malformed, never TooLarge.
    assert_eq!(
        resolve(&vec![b' '; 16 * 1024 * 1024 + 1]).unwrap_err(),
        HarborRegistryLockError::InvalidRegistryJson
    );
    // No member cap: the real upstream registry already approaches ten thousand
    // tasks in one release.
    let large = registry(10_001);
    let lock = resolve(&large).expect("release with more than 10,000 members");
    assert_eq!(lock.members().len(), 10_001);
    assert_eq!(lock.members()[10_000].name(), "task-10000");
    // No release-count cap and no description length cap.
    let mut releases = (0..300)
        .map(|index| {
            json!({
                "name": format!("release-{index:03}"), "version": "1.0",
                "description": "d".repeat(5000), "tasks": [task(0)]
            })
        })
        .collect::<Vec<_>>();
    releases.push(json!({
        "name": "swebench-verified", "version": "1.0",
        "description": "Synthetic release", "tasks": [task(0)]
    }));
    let bytes = serde_json::to_vec(&releases).expect("registry JSON");
    assert_eq!(
        resolve(&bytes)
            .expect("release above a release-count cap")
            .name(),
        "swebench-verified"
    );
    // Harbor accepts an empty task list at the registry metadata seam; executable
    // seams decide whether an empty dataset can run.
    assert_eq!(
        resolve(&registry(0))
            .expect("empty release")
            .members()
            .len(),
        0
    );
}

#[test]
fn duplicate_release_rows_follow_the_json_backend_last_wins() {
    // The designated input is registry.json bytes; the oracle's JSON backend keys
    // datasets[name][version] by dict assignment, so the later duplicate row wins,
    // unlike the Git backend's first match, which never applies to this seam.
    let mut value: Value = serde_json::from_slice(&registry(1)).expect("registry");
    let mut duplicate = value[1].clone();
    duplicate["tasks"]
        .as_array_mut()
        .expect("tasks")
        .push(task(1));
    duplicate["metrics"] = json!([{ "type": "max" }]);
    value.as_array_mut().expect("releases").push(duplicate);
    let lock = resolve(&serde_json::to_vec(&value).expect("JSON"))
        .expect("the last duplicate release row wins");
    assert_eq!(lock.members().len(), 2);
    assert_eq!(lock.members()[1].name(), "task-001");
    assert_eq!(lock.metrics()[0].metric_type, HarborMetricType::Max);
}

#[test]
fn refuses_ambiguous_release_and_unpinned_provenance() {
    let mut unrelated: Value = serde_json::from_slice(&registry(1)).expect("registry");
    unrelated[0]["name"] = json!("another/registry-family");
    assert_eq!(
        resolve(&serde_json::to_vec(&unrelated).expect("JSON"))
            .expect("unrelated release does not govern selection")
            .members()
            .len(),
        1
    );
    assert_eq!(
        resolve_metadata_lock(
            &registry(1),
            REGISTRY_URL,
            "main",
            "swebench-verified",
            "1.0"
        )
        .unwrap_err(),
        HarborRegistryLockError::Invalid("Git commit")
    );
    assert_eq!(
        resolve_metadata_lock(
            &registry(1),
            "file:///tmp/registry",
            REGISTRY_COMMIT,
            "swebench-verified",
            "1.0"
        )
        .unwrap_err(),
        HarborRegistryLockError::Invalid("Git URL")
    );
    assert_eq!(
        resolve_metadata_lock(
            &registry(1),
            REGISTRY_URL,
            REGISTRY_COMMIT,
            "swebench-verified",
            "unknown"
        )
        .unwrap_err(),
        HarborRegistryLockError::ReleaseNotFound
    );
}

#[test]
fn reopening_refuses_tampering_unknown_fields_ordinals_and_missing_hashes() {
    let lock = resolve(&registry(2)).expect("release");
    let value: Value =
        serde_json::from_slice(&lock.to_json_bytes().expect("serialize")).expect("lock JSON");
    let mutate = |f: &dyn Fn(&mut Value), expected| {
        let mut changed = value.clone();
        f(&mut changed);
        let bytes = serde_json::to_vec(&changed).expect("changed JSON");
        assert_eq!(
            HarborDatasetMetadataLockV1::from_json_bytes(&bytes).unwrap_err(),
            expected
        );
    };
    mutate(
        &|v| v["members"][0]["name"] = json!("replacement"),
        HarborRegistryLockError::DigestMismatch,
    );
    mutate(
        &|v| v["registry_sha256"] = json!("0".repeat(64)),
        HarborRegistryLockError::DigestMismatch,
    );
    mutate(
        &|v| v["members"][0]["ordinal"] = json!(1),
        HarborRegistryLockError::Invalid("member ordinal"),
    );
    mutate(
        &|v| v["members"][0]["path"] = json!("../escape"),
        HarborRegistryLockError::Invalid("task path"),
    );
    // Reopening never re-normalizes: a stored path that still needs normalization
    // or a URL still bearing credentials is tampering, not input.
    mutate(
        &|v| v["members"][0]["path"] = json!("foo/../bar"),
        HarborRegistryLockError::Invalid("task path"),
    );
    mutate(
        &|v| {
            v["members"][0]["git_url"] = json!(concat!(
                "https://",
                "fixture-user:",
                "fixture-pass@",
                "example.org/tasks"
            ));
        },
        HarborRegistryLockError::Invalid("Git URL"),
    );
    // Commit case is preserved as authored, so a case flip is content tampering.
    mutate(
        &|v| v["members"][0]["git_commit_id"] = json!(TASK_COMMIT.to_uppercase()),
        HarborRegistryLockError::DigestMismatch,
    );
    mutate(
        &|v| v["members"].as_array_mut().expect("members").reverse(),
        HarborRegistryLockError::Invalid("member ordinal"),
    );
    mutate(
        &|v| v["members"][0]["harbor_publisher_sha256"] = json!("fabricated"),
        HarborRegistryLockError::InvalidLockJson,
    );
    mutate(
        &|v| v["members"][0]["new_field"] = json!(1),
        HarborRegistryLockError::InvalidLockJson,
    );
    mutate(
        &|v| v["new_field"] = json!(1),
        HarborRegistryLockError::InvalidLockJson,
    );
    mutate(
        &|v| v["schema"] = json!("harbor-dataset-lock-v1"),
        HarborRegistryLockError::Invalid("metadata lock schema"),
    );
}

#[test]
fn task_registry_source_remains_unavailable() {
    let error =
        NativeSourceAcquirer.acquire(&HarborSource::Registry("swebench-verified@1.0".into()));
    assert!(error.is_err());
}
