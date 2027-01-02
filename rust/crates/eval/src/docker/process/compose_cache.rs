// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Private host-Compose cache diagnostics, never image/platform or parity attestation.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;

/// Private host-query evidence, never an image or platform attestation.
pub enum Observation {
    /// Exact cache keys invalidated by the complete bounded query evidence.
    Invalidated(BTreeSet<String>),
    /// The query does not establish a cache observation.
    Unproven,
}

/// The actual host invocation has neither compatibility flag nor forwarded
/// COMPOSE_COMPATIBILITY. Do not use the configuration helper's separator.
pub(super) fn image_key(project: &str, name: &str, service: &Value) -> Option<String> {
    match service.get("image") {
        Some(Value::String(image)) if !image.is_empty() => Some(image.clone()),
        None | Some(Value::Null) | Some(Value::String(_))
            if service.get("build").is_some_and(Value::is_object) =>
        {
            Some(format!("{project}-{name}"))
        }
        _ => None,
    }
}

/// Only this query copy receives default image names and build-platform defaults.
/// Authored/effect models must retain unnamed services as non-pull services.
pub(super) fn project(
    original: &Value,
    project: &str,
    environment: &BTreeMap<String, String>,
) -> Option<Value> {
    if !project
        .as_bytes()
        .first()
        .is_some_and(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit())
        || !project.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'-' | b'_')
        })
    {
        return None;
    }
    let mut result = original.clone();
    let services = result.get_mut("services")?.as_object_mut()?;
    for (name, service) in services {
        let key = image_key(project, name, service);
        let service = service.as_object_mut()?;
        let Some(build) = service.get("build").filter(|value| !value.is_null()) else {
            continue;
        };
        let build = build.as_object()?;
        let platform = match service.get("platform") {
            Some(Value::String(value)) if !value.is_empty() => value.clone(),
            None | Some(Value::Null) | Some(Value::String(_)) => environment
                .get("DOCKER_DEFAULT_PLATFORM")
                .cloned()
                .unwrap_or_default(),
            _ => return None,
        };
        let platforms = match build.get("platforms") {
            None | Some(Value::Null) => Vec::new(),
            Some(value) => value
                .as_array()?
                .iter()
                .map(|value| value.as_str())
                .collect::<Option<Vec<_>>>()?,
        };
        if !platform.is_empty() && !platforms.is_empty() && !platforms.contains(&platform.as_str())
        {
            return None;
        }
        let count = platforms.len();
        if !platform.is_empty() {
            service.insert("platform".into(), platform.clone().into());
        }
        let build = service.get_mut("build")?.as_object_mut()?;
        if !platform.is_empty() {
            build.insert("platforms".into(), serde_json::json!([platform]));
        } else if count > 1 {
            build.remove("platforms");
        }
        service.insert("image".into(), key?.into());
    }
    Some(result)
}

fn mismatch(image: &str, platform: &str) -> String {
    format!("local image {image} doesn't match expected platform {platform}")
}

/// Decode only a successful complete bounded private stream. Missing diagnostics
/// cannot establish that no key was invalidated: the log channel is not a contract.
pub(super) fn decode(project: &Value, stdout: &[u8], stderr: &[u8]) -> Observation {
    let Some(services) = project.get("services").and_then(Value::as_object) else {
        return Observation::Unproven;
    };
    if !stdout.iter().all(u8::is_ascii_whitespace) || !stderr.ends_with(b"\n") {
        return Observation::Unproven;
    }
    let expected: BTreeMap<_, _> = services
        .values()
        .filter_map(|service| {
            let image = service.get("image")?.as_str()?.to_owned();
            let platform = service.get("platform")?.as_str()?;
            if image.is_empty() || platform.is_empty() {
                return None;
            }
            Some((mismatch(&image, platform), image))
        })
        .collect();
    let mut invalidated = BTreeSet::new();
    let mut has_progress = false;
    for line in stderr
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
    {
        let Ok(Value::Object(record)) = serde_json::from_slice::<Value>(line) else {
            return Observation::Unproven;
        };
        if record.len() == 2
            && record
                .get("id")
                .and_then(Value::as_str)
                .is_some_and(|id| services.contains_key(id))
            && record.get("text").and_then(Value::as_str) == Some("Skipped")
        {
            has_progress = true;
            continue;
        }
        if record.len() != 3
            || record.get("level").and_then(Value::as_str) != Some("debug")
            || !record
                .get("time")
                .and_then(Value::as_str)
                .is_some_and(|time| !time.is_empty() && !time.chars().any(char::is_control))
        {
            return Observation::Unproven;
        }
        let Some(image) = record
            .get("msg")
            .and_then(Value::as_str)
            .and_then(|message| expected.get(message))
        else {
            return Observation::Unproven;
        };
        invalidated.insert(image.clone());
    }
    if has_progress && !invalidated.is_empty() {
        Observation::Invalidated(invalidated)
    } else {
        Observation::Unproven
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn streams(message: Value) -> Vec<u8> {
        format!("{}\n{}\n", message, json!({"id":"main","text":"Skipped"})).into_bytes()
    }

    #[test]
    fn projection_names_builds_without_mutating_authored_model_or_image_only_defaults() {
        let original = json!({"services":{
            "main":{"build":{"context":"."}},
            "peer":{"image":"checker"},
            "builder":{"build":{"context":"."},"platform":"aarch64"}
        }});
        let before = original.clone();
        let projected = project(
            &original,
            "fixture",
            &BTreeMap::from([("DOCKER_DEFAULT_PLATFORM".into(), "linux/amd64".into())]),
        )
        .unwrap();
        assert_eq!(original, before);
        assert_eq!(projected["services"]["main"]["image"], "fixture-main");
        assert_eq!(projected["services"]["main"]["platform"], "linux/amd64");
        assert!(projected["services"]["peer"].get("platform").is_none());
        assert_eq!(projected["services"]["builder"]["platform"], "aarch64");
        assert_eq!(
            projected["services"]["builder"]["build"]["platforms"],
            json!(["aarch64"])
        );
        assert!(project(&original, "INVALID", &BTreeMap::new()).is_none());
    }

    #[test]
    fn unsupported_build_default_is_unknown_not_a_new_benchmark_refusal() {
        let original = json!({"services":{"main":{"build":{"platforms":["linux/arm64"]}}}});
        assert!(
            project(
                &original,
                "fixture",
                &BTreeMap::from([("DOCKER_DEFAULT_PLATFORM".into(), "linux/amd64".into())])
            )
            .is_none()
        );
        assert!(original["services"]["main"].get("platform").is_none());
    }

    #[test]
    fn actual_raw_mismatch_invalidates_the_whole_shared_image_key_once() {
        let project = json!({"services":{
            "main":{"image":"checker","platform":"aarch64"},
            "peer":{"image":"checker","platform":"linux/amd64"}
        }});
        let stderr = streams(
            json!({"level":"debug","msg":mismatch("checker","aarch64"),"time":"2026-10-20T00:00:00Z"}),
        );
        let Observation::Invalidated(keys) = decode(&project, b"", &stderr) else {
            panic!("supported full stream");
        };
        assert_eq!(keys, BTreeSet::from(["checker".into()]));
    }

    #[test]
    fn pinned_compose_2403_synthetic_engine_streams_decode_without_service_inference() {
        // Exact retained stderr from Compose 49b1c1e / binary dba9d98e,
        // synthetic API1.47 controls amd64-v2-cache-v1 and unnamed-default-wrong-peer-projected.
        // This pins diagnostic decoding, not live daemon or Harbor acceptance.
        let cases = [
            (
                json!({"services":{
                    "main":{"image":"registry.example/checker:fixed","platform":"linux/amd64/v2"},
                    "peer":{"image":"registry.example/checker:fixed","pull_policy":"always"}
                }}),
                concat!(
                    "{\"level\":\"debug\",\"msg\":\"local image registry.example/checker:fixed doesn't match expected platform linux/amd64/v2\",\"time\":\"2026-10-20T15:24:09Z\"}\n",
                    "{\"id\":\"main\",\"text\":\"Skipped\"}\n",
                    "{\"id\":\"peer\",\"text\":\"Skipped\"}\n"
                ),
                "registry.example/checker:fixed",
            ),
            (
                json!({"services":{
                    "main":{"image":"spike-cache_pair-main","platform":"linux/arm64/v8"},
                    "peer":{"image":"spike-cache_pair-peer","platform":"linux/arm64/v8"}
                }}),
                concat!(
                    "{\"level\":\"debug\",\"msg\":\"local image spike-cache_pair-peer doesn't match expected platform linux/arm64/v8\",\"time\":\"2026-10-20T15:24:00Z\"}\n",
                    "{\"id\":\"peer\",\"text\":\"Skipped\"}\n",
                    "{\"id\":\"main\",\"text\":\"Skipped\"}\n"
                ),
                "spike-cache_pair-peer",
            ),
        ];
        for (project, stderr, expected) in cases {
            let Observation::Invalidated(keys) = decode(&project, b"", stderr.as_bytes()) else {
                panic!("retained supported complete stream");
            };
            assert_eq!(keys, BTreeSet::from([expected.to_owned()]));
        }
    }

    #[test]
    fn absent_or_forged_diagnostics_never_establish_an_empty_observed_set() {
        let project = json!({"services":{"main":{"image":"checker","platform":"aarch64"}}});
        let valid = streams(
            json!({"level":"debug","msg":mismatch("checker","aarch64"),"time":"2026-10-20T00:00:00Z"}),
        );
        for bytes in [
            Vec::new(),
            b"{\"id\":\"main\",\"text\":\"Skipped\"}\n".to_vec(),
            streams(json!({"id":"main","text":mismatch("checker","aarch64")})),
            streams(json!({"level":"warning","msg":mismatch("checker","aarch64"),"time":"now"})),
            streams(json!({"level":"debug","msg":mismatch("checker","linux/arm64"),"time":"now"})),
            streams(json!({"level":"debug","msg":mismatch("other","aarch64"),"time":"now"})),
            streams(
                json!({"level":"debug","msg":mismatch("checker","aarch64"),"time":"now","extra":true}),
            ),
            valid[..valid.len() - 1].to_vec(),
        ] {
            assert!(matches!(
                decode(&project, b"", &bytes),
                Observation::Unproven
            ));
        }
        assert!(matches!(
            decode(&project, b"unexpected output", &valid),
            Observation::Unproven
        ));
        let unspecified = json!({"services":{"main":{"image":"checker"}}});
        assert!(matches!(
            decode(&unspecified, b"", &valid),
            Observation::Unproven
        ));
    }
}
