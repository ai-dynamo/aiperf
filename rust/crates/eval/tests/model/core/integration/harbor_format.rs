// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use aiperf_eval::model::core::harbor_format::{
    HarborFormatError, MAX_RESULT_BYTES, read_job_result, read_job_stats, read_trial_result,
    write_job_result, write_job_stats, write_trial_result,
};
use serde_json::{Value, json};

// Apache-2.0 authored fault archive, SHA-256
// 68344bc862af5e678ad99513b964fef030baf426858e9845057ce5817d1fcb8e.
// Sanitized pinned Harbor v0.23.0 job/trial results, not Terminal-Bench results.
const JOB: &str = include_str!("../fixtures/harbor_v023/job.json");
const TRIAL: &str = include_str!("../fixtures/harbor_v023/trial.json");
const SMOKE: &str = include_str!("../fixtures/harbor_v023/smoke.json");
const MISSING_REWARD: &str = include_str!("../fixtures/harbor_v023/missing-reward.json");
const HTTP500: &str = include_str!("../fixtures/harbor_v023/http500.json");

#[test]
fn pinned_job_and_stats_round_trip_without_embedded_trials() {
    let job = read_job_result(JOB.as_bytes()).unwrap();
    assert_eq!(job.n_total_trials, 1);
    assert_eq!(job.stats.n_errored_trials, 1);
    assert_eq!(job.stats.evals["oracle__adhoc"].n_errors, 1);
    assert!(job.trial_results.is_empty());
    let mut bytes = Vec::new();
    write_job_result(&job, &mut bytes).unwrap();
    assert!(!String::from_utf8_lossy(&bytes).contains("trial_results"));
    assert_eq!(job, read_job_result(bytes.as_slice()).unwrap());

    let mut stats = Vec::new();
    write_job_stats(&job.stats, &mut stats).unwrap();
    assert_eq!(job.stats, read_job_stats(stats.as_slice()).unwrap());
}

#[test]
fn pinned_trial_preserves_score_and_exception_together() {
    let trial = read_trial_result(TRIAL.as_bytes()).unwrap();
    assert_eq!(
        trial.exception_info.as_ref().unwrap().exception_type,
        "AgentTimeoutError"
    );
    assert_eq!(
        trial
            .verifier_result
            .as_ref()
            .unwrap()
            .rewards
            .as_ref()
            .unwrap()["reward"]
            .get(),
        0.0
    );
    let mut bytes = Vec::new();
    write_trial_result(&trial, &mut bytes).unwrap();
    assert_eq!(trial, read_trial_result(bytes.as_slice()).unwrap());

    let mut absent: Value = serde_json::from_str(TRIAL).unwrap();
    absent["exception_info"] = Value::Null;
    absent["verifier_result"] = Value::Null;
    let absent = serde_json::to_vec(&absent).unwrap();
    let trial = read_trial_result(absent.as_slice()).unwrap();
    assert!(trial.exception_info.is_none());
    assert!(trial.verifier_result.is_none());
}

#[test]
fn source_fault_fixtures_keep_absence_distinct_from_zero() {
    for source in [TRIAL, SMOKE, MISSING_REWARD, HTTP500] {
        let trial = read_trial_result(source.as_bytes()).unwrap();
        let mut output = Vec::new();
        write_trial_result(&trial, &mut output).unwrap();
        assert_eq!(trial, read_trial_result(output.as_slice()).unwrap());
    }
    let missing = read_trial_result(MISSING_REWARD.as_bytes()).unwrap();
    assert!(missing.verifier_result.is_none());
    assert_eq!(
        missing.exception_info.unwrap().exception_type,
        "RewardFileNotFoundError"
    );
    let success = read_trial_result(SMOKE.as_bytes()).unwrap();
    assert!(success.exception_info.is_none());
    assert_eq!(
        success.verifier_result.unwrap().rewards.unwrap()["reward"].get(),
        0.0
    );
    let provider = read_trial_result(HTTP500.as_bytes()).unwrap();
    assert!(provider.verifier_result.is_none());
    assert!(
        provider
            .agent_result
            .unwrap()
            .metadata
            .unwrap()
            .contains_key("n_episodes")
    );
}

#[test]
fn model_usage_defaults_omitted_token_counts_but_rejects_null() {
    let mut source: Value = serde_json::from_str(TRIAL).unwrap();
    source["agent_result"] = json!({"model_usage": {"gpt-5.4": {"cost_usd": 0.03}}});
    let trial = read_trial_result(serde_json::to_vec(&source).unwrap().as_slice()).unwrap();
    let usage = &trial.agent_result.unwrap().model_usage.unwrap()["gpt-5.4"];
    assert_eq!(usage.n_input_tokens, 0);
    assert_eq!(usage.n_cache_tokens, 0);
    assert_eq!(usage.n_output_tokens, 0);
    assert_eq!(usage.cost_usd.unwrap().get(), 0.03);

    for field in ["n_input_tokens", "n_cache_tokens", "n_output_tokens"] {
        let mut invalid = source.clone();
        invalid["agent_result"]["model_usage"]["gpt-5.4"][field] = Value::Null;
        assert!(read_trial_result(serde_json::to_vec(&invalid).unwrap().as_slice()).is_err());
    }
}

#[test]
fn partial_rollout_omits_absent_typed_dict_members() {
    let mut source: Value = serde_json::from_str(TRIAL).unwrap();
    source["agent_result"]["rollout_details"] = json!([{"prompt_token_ids": [[1]]}]);
    let trial = read_trial_result(serde_json::to_vec(&source).unwrap().as_slice()).unwrap();
    let mut output = Vec::new();
    write_trial_result(&trial, &mut output).unwrap();
    let emitted: Value = serde_json::from_slice(&output).unwrap();
    assert_eq!(
        emitted["agent_result"]["rollout_details"],
        source["agent_result"]["rollout_details"]
    );
    source["agent_result"]["rollout_details"][0]["logprobs"] = Value::Null;
    assert_eq!(
        read_trial_result(serde_json::to_vec(&source).unwrap().as_slice()).unwrap_err(),
        HarborFormatError::InvalidDocument
    );
}

#[test]
fn rejects_pinned_environment_mount_and_agent_choices() {
    let source: Value = serde_json::from_str(TRIAL).unwrap();
    for (path, value) in [
        ("type", json!("unknown-provider")),
        ("cpu_enforcement_policy", json!("unlimited")),
        ("memory_enforcement_policy", json!("unlimited")),
    ] {
        let mut variant = source.clone();
        variant["config"]["environment"][path] = value;
        assert_eq!(
            read_trial_result(serde_json::to_vec(&variant).unwrap().as_slice()).unwrap_err(),
            HarborFormatError::InvalidDocument
        );
    }
    let mut variant = source.clone();
    variant["config"]["agent"]["n_concurrent"] = json!(0);
    assert_eq!(
        read_trial_result(serde_json::to_vec(&variant).unwrap().as_slice()).unwrap_err(),
        HarborFormatError::InvalidDocument
    );
    let mut variant = source.clone();
    variant["config"]["environment"]["mounts"] =
        json!([{"type":"other","source":"s","target":"t"}]);
    assert_eq!(
        read_trial_result(serde_json::to_vec(&variant).unwrap().as_slice()).unwrap_err(),
        HarborFormatError::InvalidDocument
    );
    let mut variant = source.clone();
    variant["config"]["environment"]["mounts"] =
        json!([{"type":"bind","source":"s","target":"t","read_only":false}]);
    assert_eq!(
        read_trial_result(serde_json::to_vec(&variant).unwrap().as_slice()).unwrap_err(),
        HarborFormatError::InvalidDocument
    );
    let mut variant = source.clone();
    variant["config"]["agent"]["mcp_servers"] =
        json!([{"name":"m","transport":"sse","url":null,"command":null,"args":[]}]);
    assert_eq!(
        read_trial_result(serde_json::to_vec(&variant).unwrap().as_slice()).unwrap_err(),
        HarborFormatError::InvalidDocument
    );
    variant["config"]["agent"]["mcp_servers"][0]["transport"] = json!("stdio");
    assert_eq!(
        read_trial_result(serde_json::to_vec(&variant).unwrap().as_slice()).unwrap_err(),
        HarborFormatError::InvalidDocument
    );

    let mut trial = read_trial_result(TRIAL.as_bytes()).unwrap();
    trial.config.agent.n_concurrent = Some(0);
    assert_eq!(
        write_trial_result(&trial, Vec::new()).unwrap_err(),
        HarborFormatError::InvalidDocument
    );
}

#[test]
fn tpu_hosts_and_sidecar_paths_match_pinned_domains() {
    let source: Value = serde_json::from_str(TRIAL).unwrap();
    for spec in [
        json!({"type":"","topology":"2x4"}),
        json!({"type":"v6e","topology":"0x2"}),
        json!({"type":"v6e","topology":"2x0"}),
    ] {
        let mut invalid = source.clone();
        invalid["config"]["environment"]["override_tpu"] = spec;
        assert_eq!(
            read_trial_result(serde_json::to_vec(&invalid).unwrap().as_slice()).unwrap_err(),
            HarborFormatError::InvalidDocument
        );
    }
    for field in ["agent", "environment", "user_agent"] {
        let mut invalid = source.clone();
        if field == "user_agent" {
            invalid["config"][field] = invalid["config"]["agent"].clone();
            invalid["config"][field]["bridge"] =
                json!({"kind":"acp","prompt_path":null,"kwargs":{}});
        }
        invalid["config"][field]["extra_allowed_hosts"] = json!(["https://example.test/path"]);
        assert_eq!(
            read_trial_result(serde_json::to_vec(&invalid).unwrap().as_slice()).unwrap_err(),
            HarborFormatError::InvalidDocument
        );
    }
    let mut invalid = source.clone();
    invalid["config"]["artifacts"] =
        json!([{"source":"1:/secret","destination":null,"exclude":[],"service":"sidecar"}]);
    assert_eq!(
        read_trial_result(serde_json::to_vec(&invalid).unwrap().as_slice()).unwrap_err(),
        HarborFormatError::InvalidDocument
    );
    let mut valid = source;
    valid["config"]["environment"]["override_tpu"] = json!({"type":"v6e","topology":"2x4"});
    valid["config"]["agent"]["extra_allowed_hosts"] = json!([
        "example.test",
        "*.internal.test",
        "127.0.0.1",
        "10.0.0.0/8",
        "2001:db8::/32"
    ]);
    valid["config"]["artifacts"] =
        json!([{"source":"C:/safe","destination":null,"exclude":[],"service":"sidecar"}]);
    let trial = read_trial_result(serde_json::to_vec(&valid).unwrap().as_slice()).unwrap();
    let mut output = Vec::new();
    write_trial_result(&trial, &mut output).unwrap();
    assert_eq!(trial, read_trial_result(output.as_slice()).unwrap());
}

#[test]
fn valid_mount_and_nested_variants_round_trip_without_null_typed_dict_keys() {
    let mut source: Value = serde_json::from_str(TRIAL).unwrap();
    source["config"]["environment"]["mounts"] = json!([
        {"type":"bind","source":"/host","target":"/mnt","bind":{}},
        {"type":"volume","source":"cache","target":"/cache","volume":{}}
    ]);
    source["config"]["agent"]["mcp_servers"] = json!([
        {"name":"m","transport":"sse","url":"https://example.test/mcp","command":null,"args":[]}
    ]);
    source["config"]["user_agent"] = source["config"]["agent"].clone();
    source["config"]["user_agent"]["bridge"] = json!({"kind":"acp","prompt_path":null,"kwargs":{}});
    source["config"]["user_agent"]["user_persona_path"] = Value::Null;
    source["config"]["user_agent"]["user_prompt_template_path"] = Value::Null;
    source["step_results"] = json!([{
        "step_name":"first","agent_result":null,"verifier_result":null,"exception_info":null,
        "agent_execution":null,"verifier":null
    }]);
    let trial = read_trial_result(serde_json::to_vec(&source).unwrap().as_slice()).unwrap();
    let mut output = Vec::new();
    write_trial_result(&trial, &mut output).unwrap();
    let written: Value = serde_json::from_slice(&output).unwrap();
    assert_eq!(
        written["config"]["environment"]["mounts"],
        source["config"]["environment"]["mounts"]
    );
    assert_eq!(trial, read_trial_result(output.as_slice()).unwrap());

    for path in ["read_only", "bind", "volume", "image"] {
        let mut invalid = source.clone();
        invalid["config"]["environment"]["mounts"][0][path] = Value::Null;
        assert_eq!(
            read_trial_result(serde_json::to_vec(&invalid).unwrap().as_slice()).unwrap_err(),
            HarborFormatError::InvalidDocument
        );
    }
    for (index, key) in [(0, "create_host_path"), (0, "selinux"), (1, "subpath")] {
        let mut invalid = source.clone();
        let nested = if index == 0 { "bind" } else { "volume" };
        invalid["config"]["environment"]["mounts"][index][nested][key] = Value::Null;
        assert_eq!(
            read_trial_result(serde_json::to_vec(&invalid).unwrap().as_slice()).unwrap_err(),
            HarborFormatError::InvalidDocument
        );
    }
}

#[test]
fn rejects_unsafe_environment_values_before_writing_bytes() {
    let mut trial = read_trial_result(TRIAL.as_bytes()).unwrap();
    for field in ["agent", "environment", "verifier"] {
        let mut value: Value = serde_json::from_str(TRIAL).unwrap();
        value["config"][field]["env"] = json!({"API_KEY":"literal-secret-canary"});
        let decoded = read_trial_result(serde_json::to_vec(&value).unwrap().as_slice()).unwrap();
        let mut protected_output = Vec::new();
        assert_eq!(
            write_trial_result(&decoded, &mut protected_output).unwrap_err(),
            HarborFormatError::InvalidDocument
        );
        assert!(protected_output.is_empty());
    }
    trial
        .config
        .agent
        .env
        .insert("API_KEY".into(), "literal-secret-canary".into());
    let mut output = Vec::new();
    assert_eq!(
        write_trial_result(&trial, &mut output).unwrap_err(),
        HarborFormatError::InvalidDocument
    );
    assert!(output.is_empty());
    trial
        .config
        .agent
        .env
        .insert("API_KEY".into(), "${API_KEY}".into());
    write_trial_result(&trial, &mut output).unwrap();
    assert!(!String::from_utf8_lossy(&output).contains("literal-secret-canary"));
    let mut simulated: Value = serde_json::from_str(TRIAL).unwrap();
    simulated["config"]["user_agent"] = simulated["config"]["agent"].clone();
    simulated["config"]["user_agent"]["bridge"] =
        json!({"kind":"acp","prompt_path":null,"kwargs":{}});
    simulated["config"]["user_agent"]["env"] = json!({"AUTH_TOKEN":"literal-secret-canary"});
    let decoded = read_trial_result(serde_json::to_vec(&simulated).unwrap().as_slice()).unwrap();
    assert_eq!(
        write_trial_result(&decoded, Vec::new()).unwrap_err(),
        HarborFormatError::InvalidDocument
    );
}

#[test]
fn rejects_pinned_path_and_cross_field_config_mismatches() {
    let source: Value = serde_json::from_str(TRIAL).unwrap();
    for mutation in [
        ("path", Value::Null),
        ("name", json!("org/task")),
        ("ref", json!("v1")),
        ("git_commit_id", json!("abc")),
    ] {
        let mut invalid = source.clone();
        invalid["config"]["task"][mutation.0] = mutation.1;
        assert_eq!(
            read_trial_result(serde_json::to_vec(&invalid).unwrap().as_slice()).unwrap_err(),
            HarborFormatError::InvalidDocument
        );
    }
    let mut invalid = source.clone();
    invalid["task_id"] =
        json!({"git_url":"https://example.test/repo","git_commit_id":null,"path":"../../outside"});
    assert_eq!(
        read_trial_result(serde_json::to_vec(&invalid).unwrap().as_slice()).unwrap_err(),
        HarborFormatError::InvalidDocument
    );
    let mut invalid = source.clone();
    invalid["config"]["artifacts"] =
        json!([{"source":"/safe","destination":"../outside","exclude":[],"service":null}]);
    assert_eq!(
        read_trial_result(serde_json::to_vec(&invalid).unwrap().as_slice()).unwrap_err(),
        HarborFormatError::InvalidDocument
    );
    let mut invalid = source;
    invalid["config"]["install_only"] = json!(true);
    invalid["config"]["source_trial"] =
        json!({"action":"regrade","type":"local","trial_id":null,"path":"/source"});
    assert_eq!(
        read_trial_result(serde_json::to_vec(&invalid).unwrap().as_slice()).unwrap_err(),
        HarborFormatError::InvalidDocument
    );
}

#[test]
fn git_and_package_task_ids_round_trip() {
    let mut git: Value = serde_json::from_str(TRIAL).unwrap();
    git["task_id"] =
        json!({"git_url":"https://example.test/repo","git_commit_id":null,"path":"tasks/demo"});
    git["config"]["task"]["path"] = json!("tasks/demo");
    git["config"]["task"]["git_url"] = json!("https://example.test/repo");
    let mut package = git.clone();
    package["task_id"] = json!({"org":"org","name":"demo","ref":null});
    package["config"]["task"]["path"] = Value::Null;
    package["config"]["task"]["git_url"] = Value::Null;
    package["config"]["task"]["name"] = json!("org/demo");
    for source in [git, package] {
        let trial = read_trial_result(serde_json::to_vec(&source).unwrap().as_slice()).unwrap();
        let mut bytes = Vec::new();
        write_trial_result(&trial, &mut bytes).unwrap();
        assert_eq!(trial, read_trial_result(bytes.as_slice()).unwrap());
    }
}

#[test]
fn rejects_unknown_fields_at_each_typed_boundary() {
    let job: Value = serde_json::from_str(JOB).unwrap();
    let trial: Value = serde_json::from_str(TRIAL).unwrap();
    let mut unknown_job = job.clone();
    unknown_job["surprise"] = json!(1);
    assert_eq!(
        read_job_result(serde_json::to_vec(&unknown_job).unwrap().as_slice()).unwrap_err(),
        HarborFormatError::InvalidDocument
    );
    let mut unknown_stats = job;
    unknown_stats["stats"]["evals"]["oracle__adhoc"]["surprise"] = json!(1);
    assert_eq!(
        read_job_result(serde_json::to_vec(&unknown_stats).unwrap().as_slice()).unwrap_err(),
        HarborFormatError::InvalidDocument
    );
    let mut unknown_config = trial.clone();
    unknown_config["config"]["agent"]["unexpected"] = json!(true);
    assert_eq!(
        read_trial_result(serde_json::to_vec(&unknown_config).unwrap().as_slice()).unwrap_err(),
        HarborFormatError::InvalidDocument
    );
    let mut unknown_trial = trial;
    unknown_trial["unexpected"] = json!(true);
    assert_eq!(
        read_trial_result(serde_json::to_vec(&unknown_trial).unwrap().as_slice()).unwrap_err(),
        HarborFormatError::InvalidDocument
    );
}

#[test]
fn rejects_byte_depth_and_step_limits_without_leaking_input() {
    let too_large = vec![b' '; MAX_RESULT_BYTES + 1];
    assert_eq!(
        read_job_result(too_large.as_slice()).unwrap_err(),
        HarborFormatError::TooLarge
    );
    let mut job: Value = serde_json::from_str(JOB).unwrap();
    let mut deep = json!(0);
    for _ in 0..40 {
        deep = json!([deep]);
    }
    job["stats"]["evals"]["oracle__adhoc"]["metrics"][0]["deep"] = deep;
    assert_eq!(
        read_job_result(serde_json::to_vec(&job).unwrap().as_slice()).unwrap_err(),
        HarborFormatError::TooComplex
    );

    let mut wide: Value = serde_json::from_str(JOB).unwrap();
    wide["stats"]["evals"]["oracle__adhoc"]["metrics"] = json!(
        (0..101)
            .map(|_| json!({"samples": vec![Value::Null; 1000]}))
            .collect::<Vec<_>>()
    );
    let wide = serde_json::to_vec(&wide).unwrap();
    assert!(wide.len() < MAX_RESULT_BYTES);
    assert_eq!(
        read_job_result(wide.as_slice()).unwrap_err(),
        HarborFormatError::TooComplex
    );

    let mut trial: Value = serde_json::from_str(TRIAL).unwrap();
    trial["step_results"] = json!(vec![Value::Null; 10_001]);
    assert_eq!(
        read_trial_result(serde_json::to_vec(&trial).unwrap().as_slice()).unwrap_err(),
        HarborFormatError::TooComplex
    );
    let secret = b"{\"exception_message\":\"SECRET_CANARY\"}";
    let error = read_trial_result(secret.as_slice())
        .unwrap_err()
        .to_string();
    assert!(!error.contains("SECRET_CANARY"));
}

#[test]
fn write_rejects_oversize_before_touching_destination() {
    let mut trial = read_trial_result(TRIAL.as_bytes()).unwrap();
    trial.exception_info.as_mut().unwrap().exception_message = "x".repeat(MAX_RESULT_BYTES);
    let mut output = Vec::new();
    assert_eq!(
        write_trial_result(&trial, &mut output).unwrap_err(),
        HarborFormatError::TooLarge
    );
    assert!(output.is_empty());
}

#[test]
fn rejects_invalid_identifiers_dates_and_nonfinite_rewards() {
    let mut job: Value = serde_json::from_str(JOB).unwrap();
    job["id"] = json!("not-a-uuid");
    assert_eq!(
        read_job_result(serde_json::to_vec(&job).unwrap().as_slice()).unwrap_err(),
        HarborFormatError::InvalidDocument
    );
    let mut trial: Value = serde_json::from_str(TRIAL).unwrap();
    trial["exception_info"]["occurred_at"] = json!("not-a-date");
    assert_eq!(
        read_trial_result(serde_json::to_vec(&trial).unwrap().as_slice()).unwrap_err(),
        HarborFormatError::InvalidDocument
    );
    let mut trial = read_trial_result(TRIAL.as_bytes()).unwrap();
    assert!(aiperf_eval::model::core::harbor_format::FiniteF64::new(f64::NAN).is_err());
    assert!(aiperf_eval::model::core::harbor_format::FiniteF64::new(f64::INFINITY).is_err());
    trial.config.user_agent =
        Some(json!({"bridge":{"kind":"acp","prompt_path":null,"kwargs":{}}, "unexpected":true}));
    assert_eq!(
        write_trial_result(&trial, Vec::new()).unwrap_err(),
        HarborFormatError::InvalidDocument
    );
}

#[test]
fn regrade_source_requires_a_valid_uuid_and_source_shape() {
    let mut source: Value = serde_json::from_str(TRIAL).unwrap();
    source["config"]["source_trial"] = json!({
        "action": "regrade", "type": "hub", "trial_id": "not-a-uuid", "path": null
    });
    assert_eq!(
        read_trial_result(serde_json::to_vec(&source).unwrap().as_slice()).unwrap_err(),
        HarborFormatError::InvalidDocument
    );
    let mut trial = read_trial_result(TRIAL.as_bytes()).unwrap();
    trial.config.source_trial = Some(
        aiperf_eval::model::core::harbor_format::HarborSourceTrialConfig {
            action: "regrade".into(),
            r#type: "hub".into(),
            trial_id: Some("not-a-uuid".into()),
            path: None,
        },
    );
    assert_eq!(
        write_trial_result(&trial, Vec::new()).unwrap_err(),
        HarborFormatError::InvalidDocument
    );
    source["config"]["source_trial"]["trial_id"] = json!(trial.id);
    assert!(read_trial_result(serde_json::to_vec(&source).unwrap().as_slice()).is_ok());
    source["config"]["source_trial"]["trial_id"] = Value::Null;
    assert_eq!(
        read_trial_result(serde_json::to_vec(&source).unwrap().as_slice()).unwrap_err(),
        HarborFormatError::InvalidDocument
    );
}

#[test]
fn job_file_never_embeds_trial_results() {
    let mut job = read_job_result(JOB.as_bytes()).unwrap();
    job.trial_results
        .push(read_trial_result(TRIAL.as_bytes()).unwrap());
    let mut bytes = Vec::new();
    write_job_result(&job, &mut bytes).unwrap();
    assert!(
        serde_json::from_slice::<Value>(&bytes)
            .unwrap()
            .get("trial_results")
            .is_none()
    );
}
