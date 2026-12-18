// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Inline-records carrier tombstoning for persisted specs and results routes.
//!
//! Production endpoint, transport, and dataset-secret redaction is owned by
//! `aiperf_core::model::exchange::redact`; this module retains only the
//! inline-records carrier lifecycle owned by the runs index.
//! The policy is deliberately fail-safe: over-redacting a benign header costs
//! readability, while under-redacting leaks a credential into the index, its
//! backups, and every dashboard that reads it.

use aiperf_core::model::exchange::redact::redact_url;
use serde_json::{Map, Value};

/// The closed Kubernetes inline-records carrier key (`spec.inlineRecords`).
pub const INLINE_RECORDS_CARRIER_KEY: &str = "inlineRecords";

/// The tombstone replacing an omitted carrier in a display/persistence copy.
pub const INLINE_RECORDS_OMITTED: &str = "omitted-non-replayable";

/// Return a copy of a CR spec with any inline-records carrier tombstoned.
///
/// The carrier's `json` text is exact workload records and its `digest` is a
/// verification oracle over that text, so persistence and display copies drop
/// the whole entry by name and carry a non-replayable tombstone in its place. A
/// spec without the key is returned unchanged.
pub fn omit_inline_records_carrier(spec: &Value) -> Value {
    let Some(map) = spec.as_object() else {
        return spec.clone();
    };
    if !map.contains_key(INLINE_RECORDS_CARRIER_KEY) {
        return spec.clone();
    }
    let mut out = Map::new();
    for (key, value) in map {
        if key == INLINE_RECORDS_CARRIER_KEY {
            out.insert(
                key.clone(),
                Value::String(INLINE_RECORDS_OMITTED.to_owned()),
            );
        } else {
            out.insert(key.clone(), value.clone());
        }
    }
    Value::Object(out)
}

/// Pull `(model_name, endpoint_url)` out of a CR spec, tolerant of shape
/// variance. The endpoint URL is redacted before it is returned.
pub fn extract_model_endpoint(spec: &Value) -> (Option<String>, Option<String>) {
    let benchmark = spec.get("benchmark").unwrap_or(spec);
    let endpoint_cfg = benchmark
        .get("endpoint")
        .filter(|value| value.is_object())
        .cloned()
        .unwrap_or_else(|| Value::Object(Map::new()));
    let models_cfg = benchmark
        .get("models")
        .filter(|value| value.is_object() || value.is_array())
        .cloned()
        .unwrap_or_else(|| Value::Object(Map::new()));

    let items: Vec<Value> = if let Some(list) = models_cfg.as_array() {
        list.clone()
    } else {
        let candidate = models_cfg
            .get("items")
            .or_else(|| models_cfg.get("modelNames"))
            .cloned()
            .unwrap_or(Value::Array(Vec::new()));
        candidate.as_array().cloned().unwrap_or_default()
    };

    let model = items.first().and_then(|first| {
        if let Some(name) = first.get("name") {
            name.as_str().map(str::to_owned)
        } else {
            first.as_str().map(|text| text.to_owned())
        }
    });

    let urls = endpoint_cfg.get("urls").or_else(|| endpoint_cfg.get("url"));
    let endpoint = match urls {
        Some(Value::Array(list)) => list.first().and_then(Value::as_str).map(str::to_owned),
        Some(Value::String(text)) => Some(text.clone()),
        _ => None,
    };
    (model, endpoint.map(|url| redact_url(&url)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runs_index::RunsIndex;
    use aiperf_core::model::exchange::redact::{
        CREDENTIAL_TRANSPORT_ENV_NAMES, DATASET_SECRET_ENV_NAMES, REDACTED_VALUE,
    };
    use serde_json::json;

    #[test]
    fn query_credentials_are_case_insensitive_and_preserve_names() {
        for name in ["API_KEY", "Api-Key", "X-Amz-Signature"] {
            assert_eq!(
                redact_url(&format!("https://host/v1?{name}=test-secret&model=llama")),
                format!("https://host/v1?{name}=<redacted>&model=llama")
            );
        }
    }

    #[test]
    fn every_python_query_name_is_redacted_in_uppercase() {
        for name in [
            "api_key",
            "apikey",
            "key",
            "token",
            "access_token",
            "auth_token",
            "bearer_token",
            "id_token",
            "refresh_token",
            "secret",
            "client_secret",
            "password",
            "passwd",
            "credential",
            "access_key_id",
            "awsaccesskeyid",
            "sig",
            "signature",
            "x-amz-signature",
            "x-amz-security-token",
            "x-amz-credential",
            "x-goog-signature",
            "x-goog-credential",
        ] {
            let name = name.to_uppercase();
            assert_eq!(
                redact_url(&format!("https://host?{name}=test-secret")),
                format!("https://host?{name}=<redacted>")
            );
        }
    }

    #[test]
    fn query_names_follow_python_unicode_ignorecase() {
        for name in [
            "apİ_key",
            "apı_key",
            "ſig",
            "api_Key",
            "AP%C4%B0_KEY",
            "AP%C4%B1_KEY",
            "%C5%BFig",
            "API_%E2%84%AAEY",
        ] {
            assert_eq!(
                redact_url(&format!("https://host?{name}=test-secret")),
                format!("https://host?{name}=<redacted>")
            );
        }
    }

    #[test]
    fn query_matching_is_on_the_whole_decoded_name_not_the_value() {
        let url = "https://host/path%2fkeep?token_count=5&monkey=banana&model=API_KEY&api_key_suffix=keep&prefix_token=keep&token&empty=#fragment";
        assert_eq!(redact_url(url), url);
    }

    #[test]
    fn query_decoding_preserves_raw_names_and_invalid_utf8() {
        assert_eq!(
            redact_url(
                "https://host?%41PI%5FKEY=test-secret&Api+Key=test-secret&access%20token=test-secret&api%FFkey=keep&api%ZZkey=keep#fragment"
            ),
            "https://host?%41PI%5FKEY=<redacted>&Api+Key=<redacted>&access%20token=<redacted>&api%FFkey=keep&api%ZZkey=keep#fragment"
        );
    }

    #[test]
    fn url_userinfo_replaces_every_match_like_python_sub() {
        assert_eq!(
            redact_url("https://user:pass@one/path?next=postgresql://other:pass@two/db"),
            "https://<redacted>@one/path?next=postgresql://<redacted>@two/db"
        );
        assert_eq!(redact_url("user:pass@host/db"), "<redacted>@host/db");
        let benign = "https://host/users@example.com?email=a@b.com";
        assert_eq!(redact_url(benign), benign);
    }

    #[test]
    fn header_names_use_unicode_lowercase_not_regex_casefolding() {
        let headers = json!({
            "X-API-KEY": ["test-secret"],
            "X-Acme-Token": null,
            "X-Custom-Secret": 7,
            "Content-Type": "application/json",
            "X-API-ſEY": "keep",
            "X-APİ-KEY": "keep"
        });
        assert_eq!(
            aiperf_core::model::exchange::redact::redact_headers(&headers),
            json!({
                "X-API-KEY": "<redacted>",
                "X-Acme-Token": "<redacted>",
                "X-Custom-Secret": "<redacted>",
                "Content-Type": "application/json",
                "X-API-ſEY": "keep",
                "X-APİ-KEY": "keep"
            })
        );
    }

    #[test]
    fn persisted_spec_redacts_profiler_urls_and_whole_start_bodies() {
        for profiler_key in ["serverProfiler", "server_profiler"] {
            for body_key in ["startBody", "start_body"] {
                let mut profiler = json!({
                    "urls": ["http://worker:9090?token=profiler-secret&region=us"],
                    "start_path": "/start"
                });
                profiler.as_object_mut().unwrap().insert(
                    body_key.to_owned(),
                    json!({"num_steps": 2, "token": "body-secret"}),
                );
                let mut endpoint = serde_json::Map::new();
                endpoint.insert(profiler_key.to_owned(), profiler);
                let spec = json!({"benchmark": {"endpoint": endpoint}});
                let safe = aiperf_core::model::exchange::redact::redact_endpoint_spec(&spec);
                assert_eq!(
                    safe["benchmark"]["endpoint"][profiler_key]["urls"][0],
                    "http://worker:9090?token=<redacted>&region=us"
                );
                assert_eq!(
                    safe["benchmark"]["endpoint"][profiler_key][body_key],
                    REDACTED_VALUE
                );
                assert_eq!(
                    spec["benchmark"]["endpoint"][profiler_key][body_key]["token"], "body-secret",
                    "the executable input is not mutated"
                );
            }
        }
    }

    #[test]
    fn persisted_spec_redacts_profiler_secrets_in_additional_endpoint_profiles() {
        let spec = json!({"benchmark": {"endpoint_profiles": {"secondary": {
            "serverProfiler": {
                "urls": ["http://worker:9090?token=profile-url-secret"],
                "startBody": {"profile_prefix": "profile-body-secret"}
            }
        }}}});
        let safe = aiperf_core::model::exchange::redact::redact_endpoint_spec(&spec);
        let profiler = &safe["benchmark"]["endpoint_profiles"]["secondary"]["serverProfiler"];
        assert_eq!(profiler["urls"][0], "http://worker:9090?token=<redacted>");
        assert_eq!(profiler["startBody"], REDACTED_VALUE);
        assert!(!safe.to_string().contains("profile-url-secret"));
        assert!(!safe.to_string().contains("profile-body-secret"));
        assert_eq!(
            spec["benchmark"]["endpoint_profiles"]["secondary"]["serverProfiler"]["startBody"]["profile_prefix"],
            "profile-body-secret",
            "the executable input is not mutated"
        );
    }

    #[test]
    fn persisted_spec_redacts_proxy_credentials_in_default_and_additional_profiles() {
        let spec = json!({"benchmark": {
            "endpoint": {"proxy": "http://user:secret@proxy.test:3128?token=default-canary"},
            "endpoint_profiles": {"secondary": {
                "proxy": "http://user:secret@proxy.test:3129?token=secondary-canary"
            }}
        }});
        let safe = aiperf_core::model::exchange::redact::redact_endpoint_spec(&spec);
        assert_eq!(
            safe["benchmark"]["endpoint"]["proxy"],
            "http://<redacted>@proxy.test:3128?token=<redacted>"
        );
        assert_eq!(
            safe["benchmark"]["endpoint_profiles"]["secondary"]["proxy"],
            "http://<redacted>@proxy.test:3129?token=<redacted>"
        );
        assert!(!safe.to_string().contains("default-canary"));
        assert!(!safe.to_string().contains("secondary-canary"));
    }

    #[test]
    fn endpoint_composition_preserves_shapes_and_omits_inline_records() {
        let benchmark = json!({"endpoint": {
            "apiKey": false,
            "api_key": null,
            "headers": {"Authorization": "test-secret", "Accept": "application/json"},
            "urls": ["https://host?API_KEY=test-secret", 7, null],
            "url": "https://host?Api-Key=test-secret"
        }});
        let expected = json!({"endpoint": {
            "apiKey": "<redacted>",
            "api_key": null,
            "headers": {"Authorization": "<redacted>", "Accept": "application/json"},
            "urls": ["https://host?API_KEY=<redacted>", 7, null],
            "url": "https://host?Api-Key=<redacted>"
        }});
        assert_eq!(
            aiperf_core::model::exchange::redact::redact_endpoint_spec(&benchmark),
            expected
        );
        let spec = json!({"benchmark": benchmark, "inlineRecords": {"json": "private", "digest": "private"}});
        assert_eq!(
            omit_inline_records_carrier(
                &aiperf_core::model::exchange::redact::redact_endpoint_spec(&spec)
            ),
            json!({"benchmark": expected, "inlineRecords": "omitted-non-replayable"})
        );
        assert_eq!(spec["benchmark"]["endpoint"]["apiKey"], false);
        let malformed = json!({"benchmark": null, "endpoint": {"apiKey": "untouched"}});
        assert_eq!(
            aiperf_core::model::exchange::redact::redact_endpoint_spec(&malformed),
            json!({"benchmark": null, "endpoint": {"apiKey": "<redacted>"}})
        );
    }

    #[test]
    fn dataset_paths_are_redacted_in_every_oracle_shape_without_an_endpoint() {
        const SIGNATURE: &str = "fake-dataset-signature";
        let benchmarks = [
            json!({"datasets": [{"name": "main", "path": format!("https://datasets.invalid/input.jsonl?X-Amz-Signature={SIGNATURE}")}]}),
            json!({"datasets": [{"path": {"ref": format!("https://datasets.invalid/input.jsonl?sig={SIGNATURE}&se=2026-11-11"), "resolved_version": "etag:1"}}]}),
            json!({"datasets": {"main": {"path": format!("https://datasets.invalid/input.jsonl?X-Goog-Signature={SIGNATURE}")}}}),
            json!({"dataset": {"path": format!("https://user:{SIGNATURE}@datasets.invalid/input.jsonl")}}),
        ];
        for benchmark in benchmarks {
            let spec = json!({"benchmark": benchmark});
            let safe = aiperf_core::model::exchange::redact::redact_endpoint_spec(&spec);
            assert!(!safe.to_string().contains(SIGNATURE), "{safe}");
            assert!(safe.to_string().contains(REDACTED_VALUE), "{safe}");
            assert!(spec.to_string().contains(SIGNATURE));
        }

        let bare = json!({"dataset": {"path": format!("https://datasets.invalid/input.jsonl?X-Amz-Signature={SIGNATURE}")}});
        assert!(
            !aiperf_core::model::exchange::redact::redact_endpoint_spec(&bare)
                .to_string()
                .contains(SIGNATURE)
        );
        let pinned = json!({"benchmark": {"datasets": [{"path": {"ref": format!("https://datasets.invalid/input.jsonl?sig={SIGNATURE}"), "resolved_version": "etag:1"}}]}});
        let safe = aiperf_core::model::exchange::redact::redact_endpoint_spec(&pinned);
        assert_eq!(
            safe["benchmark"]["datasets"][0]["path"]["resolved_version"],
            "etag:1"
        );

        let public = json!({"benchmark": {"datasets": [
            {"path": "hf://org/repo@main/data/input.jsonl"},
            {"path": {"ref": "s3://bucket/input.jsonl", "resolved_version": "etag:1"}},
            {"path": "./traces/input.jsonl"},
            {"path": "C:/corpus/user@corp.jsonl"},
            {"path": "data:v2/user@corp.jsonl"},
            {"path": {"ref": "C:/corpus/user@corp.jsonl"}},
            {"path": {"ref": "data:v2/user@corp.jsonl"}}
        ]}});
        assert_eq!(
            aiperf_core::model::exchange::redact::redact_endpoint_spec(&public),
            public
        );
    }

    #[test]
    fn persisted_spec_and_endpoint_projection_do_not_retain_credentials() {
        let dir = tempfile::tempdir().expect("temp directory");
        let path = dir.path().join("runs.sqlite");
        let index = RunsIndex::open(&path).expect("open index");
        let url = "https://user:pass@one/path?API_KEY=test-secret&Api-Key=test-secret&X-Amz-Signature=test-secret&model=llama&next=postgresql://other:pass@two/db";
        let safe_url = "https://<redacted>@one/path?API_KEY=<redacted>&Api-Key=<redacted>&X-Amz-Signature=<redacted>&model=llama&next=postgresql://<redacted>@two/db";
        let spec = json!({"benchmark": {
            "endpoint": {
                "urls": [url], "headers": {"X-API-KEY": "test-secret"}
            },
            "datasets": [{"path": "https://datasets.invalid/input.jsonl?X-Amz-Signature=test-secret&part=1"}]
        }, "inlineRecords": {"json": "private-records", "digest": "private-digest"}, "podTemplate": {"env": [
            {"name": "AIPERF_INJECTED_DATASET_URLS", "value": "test-secret"},
            {"name": "UNRELATED", "value": "keep"}
        ]}});
        index
            .upsert_run_created("ns", "job", "1", &spec)
            .expect("persist run");
        drop(index);

        let reader = RunsIndex::open_readonly(&path).expect("reopen persisted index");
        let row = reader
            .get_run("ns", "job", "1")
            .expect("read run")
            .expect("run");
        assert_eq!(row.endpoint.as_deref(), Some(safe_url));
        let stored = reader
            .get_run_spec("ns", "job", Some("1"))
            .expect("read persisted spec")
            .expect("spec");
        assert_eq!(
            stored,
            json!({"benchmark": {
                "endpoint": {
                    "urls": [safe_url], "headers": {"X-API-KEY": "<redacted>"}
                },
                "datasets": [{"path": "https://datasets.invalid/input.jsonl?X-Amz-Signature=<redacted>&part=1"}]
            }, "inlineRecords": "omitted-non-replayable", "podTemplate": {"env": [
                {"name": "AIPERF_INJECTED_DATASET_URLS", "value": "<redacted>"},
                {"name": "UNRELATED", "value": "keep"}
            ]}})
        );
        assert!(!stored.to_string().contains("test-secret"));
        assert!(!stored.to_string().contains("private-records"));
        assert!(!stored.to_string().contains("private-digest"));
    }

    #[test]
    fn transport_env_values_and_malformed_secret_refs_are_redacted() {
        for name in CREDENTIAL_TRANSPORT_ENV_NAMES {
            let spec = json!({"podTemplate": {"env": [{"name": name, "value": "secret"}]}});
            let safe = aiperf_core::model::exchange::redact::redact_endpoint_spec(&spec);
            assert_eq!(safe["podTemplate"]["env"][0]["value"], REDACTED_VALUE);
            assert_eq!(spec["podTemplate"]["env"][0]["value"], "secret");

            for optional in [json!(true), json!("false"), json!(0), Value::Null] {
                let malformed = json!({"podTemplate": {"env": [{"name": name, "valueFrom": {"secretKeyRef": {"name": "n", "key": "k", "optional": optional}}}]}});
                let safe = aiperf_core::model::exchange::redact::redact_endpoint_spec(&malformed);
                assert_eq!(safe["podTemplate"]["env"][0]["valueFrom"], REDACTED_VALUE);
            }

            for optional in [None, Some(json!(false))] {
                let mut reference = json!({"name": "n", "key": "k"});
                if let Some(optional) = optional {
                    reference["optional"] = optional;
                }
                let valid = json!({"podTemplate": {"env": [{"name": name, "valueFrom": {"secretKeyRef": reference}}]}});
                let safe = aiperf_core::model::exchange::redact::redact_endpoint_spec(&valid);
                assert_eq!(safe, valid, "valid Secret references must survive");
            }
        }
        for name in DATASET_SECRET_ENV_NAMES {
            let spec =
                json!({"podTemplate": {"env": [{"name": name, "value": "dataset-secret-canary"}]}});
            let safe = aiperf_core::model::exchange::redact::redact_endpoint_spec(&spec);
            assert_eq!(safe["podTemplate"]["env"][0]["value"], REDACTED_VALUE);
            assert!(!safe.to_string().contains("dataset-secret-canary"));
        }
        let literal_paths = json!({"podTemplate": {"env": [
            {"name": "HF_TOKEN_PATH", "value": "/mnt/hf/token"},
            {"name": "AWS_ROLE_ARN", "value": "arn:aws:iam::123456789012:role/reader"},
            {"name": "AWS_WEB_IDENTITY_TOKEN_FILE", "value": "/mnt/irsa/token"},
            {"name": "AWS_PROFILE", "value": "reader"},
            {"name": "AWS_SHARED_CREDENTIALS_FILE", "value": "/mnt/aws/credentials"},
            {"name": "AWS_CONFIG_FILE", "value": "/mnt/aws/config"},
        ]}});
        assert_eq!(
            aiperf_core::model::exchange::redact::redact_endpoint_spec(&literal_paths),
            literal_paths
        );
        for template in [
            json!({"extraPodSpec": {"env": [{"name": "AWS_SECRET_ACCESS_KEY", "value": "extra-secret"}]}}),
            json!({"initContainers": [{"name": "init", "env": [{"name": "AIPERF_INJECTED_DATASET_URLS", "value": "init-secret"}]}]}),
            json!({"extraPodSpec": {"initContainers": [{"name": "extra-init", "env": [{"name": "HF_TOKEN", "value": "extra-init-secret"}]}]}}),
        ] {
            let safe = aiperf_core::model::exchange::redact::redact_endpoint_spec(&template);
            assert!(
                !safe.to_string().contains("secret"),
                "nested literal leaked: {safe}"
            );
        }
        for (template, canary) in [
            (
                json!({"podTemplate": {"extraPodSpec": {"env": [{"name": "HF_TOKEN", "value": "nested-hf-secret"}]}}}),
                "nested-hf-secret",
            ),
            (
                json!({"podTemplate": {"extraPodSpec": {"initContainers": [{"name": "nested-init", "env": [{"name": "AWS_SECRET_ACCESS_KEY", "value": "nested-aws-secret"}]}]}}}),
                "nested-aws-secret",
            ),
        ] {
            let original = template.clone();
            let safe = aiperf_core::model::exchange::redact::redact_endpoint_spec(&template);
            assert!(
                !safe.to_string().contains(canary),
                "podTemplate.extraPodSpec leaked {canary}"
            );
            assert_eq!(
                template, original,
                "redaction must not mutate the admitted input"
            );
        }
        let nested_selectors = json!({"podTemplate": {"extraPodSpec": {"env": [
            {"name": "HF_TOKEN", "valueFrom": {"secretKeyRef": {"name": "hf", "key": "token", "optional": "false"}}},
            {"name": "AWS_SECRET_ACCESS_KEY", "valueFrom": {"secretKeyRef": {"name": "aws", "key": "secret", "optional": false}}}
        ]}}});
        let safe = aiperf_core::model::exchange::redact::redact_endpoint_spec(&nested_selectors);
        assert_eq!(
            safe["podTemplate"]["extraPodSpec"]["env"][0]["valueFrom"],
            REDACTED_VALUE
        );
        assert_eq!(
            safe["podTemplate"]["extraPodSpec"]["env"][1],
            nested_selectors["podTemplate"]["extraPodSpec"]["env"][1]
        );
        assert_eq!(
            nested_selectors["podTemplate"]["extraPodSpec"]["env"][0]["valueFrom"]["secretKeyRef"]
                ["optional"],
            "false"
        );
        let init_selectors = json!({
            "podTemplate": {
                "initContainers": [{
                    "name": "init",
                    "env": [
                        {"name": "HF_TOKEN", "value": "init-literal-secret"},
                        {"name": "AWS_SECRET_ACCESS_KEY", "valueFrom": {
                            "secretKeyRef": {"name": "aws", "key": "secret", "optional": false}
                        }}
                    ]
                }]
            }
        });
        let safe = aiperf_core::model::exchange::redact::redact_endpoint_spec(&init_selectors);
        assert_eq!(
            safe["podTemplate"]["initContainers"][0]["env"][0]["value"],
            REDACTED_VALUE
        );
        assert_eq!(
            safe["podTemplate"]["initContainers"][0]["env"][1],
            init_selectors["podTemplate"]["initContainers"][0]["env"][1]
        );
        let malformed_init = json!({
            "podTemplate": {
                "initContainers": [{
                    "name": "init",
                    "env": [{
                        "name": "HF_TOKEN",
                        "valueFrom": {
                            "secretKeyRef": {"name": "hf", "key": "token", "optional": "false"}
                        }
                    }]
                }]
            }
        });
        let safe = aiperf_core::model::exchange::redact::redact_endpoint_spec(&malformed_init);
        assert_eq!(
            safe["podTemplate"]["initContainers"][0]["env"][0]["valueFrom"],
            REDACTED_VALUE
        );
        let ordinary = json!({"podTemplate": {"env": [{"name": "UNRELATED", "value": "keep"}]}});
        assert_eq!(
            aiperf_core::model::exchange::redact::redact_endpoint_spec(&ordinary),
            ordinary
        );
        let root_env = json!({
            "env": [{"name": "AIPERF_INJECTED_SECRET_SLOTS", "value": "root-credential-canary"}],
            "unrelated": "preserve-root-data"
        });
        let safe = aiperf_core::model::exchange::redact::redact_endpoint_spec(&root_env);
        assert_eq!(safe["env"][0]["value"], REDACTED_VALUE);
        assert_eq!(safe["unrelated"], "preserve-root-data");
        assert_eq!(root_env["env"][0]["value"], "root-credential-canary");
    }

    #[test]
    fn transport_env_redaction_does_not_depend_on_benchmark_shape() {
        for benchmark in [Value::Null, json!([]), json!("malformed"), json!(7)] {
            let spec = json!({
                "benchmark": benchmark,
                "podTemplate": {"env": [
                    {"name": "AIPERF_INJECTED_SECRET_SLOTS", "value": "secret-canary"},
                    {"name": "AIPERF_INJECTED_DATASET_URLS", "valueFrom": {"secretKeyRef": {"name": "dataset-urls", "key": "urls"}}}
                ]}
            });
            let safe = aiperf_core::model::exchange::redact::redact_endpoint_spec(&spec);
            assert_eq!(safe["podTemplate"]["env"][0]["value"], REDACTED_VALUE);
            assert_eq!(safe["podTemplate"]["env"][1], spec["podTemplate"]["env"][1]);
            assert_eq!(spec["podTemplate"]["env"][0]["value"], "secret-canary");
        }
    }
}
