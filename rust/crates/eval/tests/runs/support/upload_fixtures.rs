// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Fixture job-tree builder for the upload sweep suites: writes Harbor job
//! directories in exactly the shapes the native export produces (the
//! `HarborJobConfigProjection`, `HarborTrialResult`, and `HarborTrialLockProjection`
//! serializations), so the sweep's readers and column dumps are exercised
//! end to end.

use std::fs;
use std::path::Path;
use std::time::Duration;

use aiperf_eval::runs::export::upload::UploadOptions;
use aiperf_eval::source::hub::config::{HubConfig, Service};
use aiperf_eval::source::hub::transport::{HttpTransport, HubRequest, HubResponse, HubTransport};
use aiperf_eval::source::hub::{HubClient, HubError};
use serde_json::{Value, json};

/// The personal key the mock exchange accepts.
pub(crate) const API_KEY: &str = "sk-harbor-mock_secret";

/// A valid digest string for the fixtures (`sha256:` + 64 hex), varied per
/// trial by the seed byte.
pub(crate) fn digest(seed: u8) -> String {
    format!("sha256:{}", format!("{seed:02x}").repeat(32))
}

/// The real HTTP transport with retry sleeps removed, so failure-injection
/// tests stay fast. Sends still go through the production reqwest path.
pub(crate) struct NoSleep(pub(crate) HttpTransport);

impl HubTransport for NoSleep {
    fn send(&self, request: HubRequest) -> Result<HubResponse, HubError> {
        self.0.send(request)
    }

    fn retry_delay(&self, _delay: Duration) {}
}

/// The mock orgs: one personal, one team.
pub(crate) fn orgs() -> Vec<Value> {
    vec![
        json!({"id": "org-personal", "name": "alice", "display_name": "Alice", "kind": "personal", "role": "owner"}),
        json!({"id": "org-team", "name": "team-a", "display_name": "Team A", "kind": "team", "role": "member"}),
    ]
}

/// One fixture trial.
pub(crate) struct TrialDefinition {
    /// Trial name (also the directory name, matching the export).
    pub(crate) name: String,
    /// Trial UUID.
    pub(crate) id: String,
    /// The task content digest seed (varies the lock digest per trial).
    pub(crate) seed: u8,
    /// Scalar reward.
    pub(crate) reward: Option<f64>,
    /// Model identity (`agent_info.model_info`).
    pub(crate) model: Option<(String, Option<String>)>,
    /// Agent token counters (`agent_result`).
    pub(crate) tokens: Option<(u64, u64, u64)>,
    /// Exception type, when the trial errored.
    pub(crate) exception: Option<String>,
    /// Whether `lock.json` is written.
    pub(crate) with_lock: bool,
    /// Whether `lock.json` holds malformed content.
    pub(crate) malformed_lock: bool,
    /// Whether `agent/trajectory.json` is written.
    pub(crate) with_trajectory: bool,
}

impl TrialDefinition {
    /// A minimal passing trial.
    pub(crate) fn new(index: usize) -> Self {
        Self {
            name: format!("task__rep-{index}"),
            id: format!("11111111-1111-4111-8111-{index:012}"),
            seed: index as u8 + 1,
            reward: Some(1.0),
            model: None,
            tokens: None,
            exception: None,
            with_lock: true,
            malformed_lock: false,
            with_trajectory: false,
        }
    }
}

/// The full strict `HarborTrialConfig` block the export embeds in `result.json`.
fn trial_config(job_id: &str, trial_name: &str) -> Value {
    json!({
        "task": {
            "path": null,
            "git_url": null,
            "git_commit_id": null,
            "name": "org/task",
            "ref": null,
            "overwrite": false,
            "download_dir": null,
            "source": null
        },
        "trial_name": trial_name,
        "trials_dir": "urn:aiperf:export:redacted",
        "install_only": false,
        "timeout_multiplier": 1.0,
        "agent_timeout_multiplier": null,
        "verifier_timeout_multiplier": null,
        "agent_setup_timeout_multiplier": null,
        "environment_build_timeout_multiplier": null,
        "agent": {
            "name": "aiperf",
            "import_path": null,
            "model_name": null,
            "n_concurrent": null,
            "concurrency_group": null,
            "skills": [],
            "override_timeout_sec": null,
            "override_setup_timeout_sec": null,
            "max_timeout_sec": null,
            "resume_trajectory": false,
            "load_trajectory": null,
            "extra_allowed_hosts": [],
            "kwargs": {},
            "mcp_servers": []
        },
        "user_agent": null,
        "environment": {
            "type": null,
            "import_path": null,
            "force_build": false,
            "delete": false,
            "cpu_enforcement_policy": "auto",
            "memory_enforcement_policy": "auto",
            "override_cpus": null,
            "override_memory_mb": null,
            "override_storage_mb": null,
            "override_gpus": null,
            "override_tpu": null,
            "mounts": null,
            "extra_docker_compose": [],
            "kwargs": {},
            "extra_allowed_hosts": []
        },
        "verifier": {
            "override_timeout_sec": null,
            "max_timeout_sec": null,
            "disable": false
        },
        "artifacts": [],
        "extra_instruction_paths": [],
        "extra_instructions": [],
        "job_id": job_id,
        "source_trial": null
    })
}

/// The full agent block shared by the lock and config projections.
fn agent_block() -> Value {
    json!({
        "name": "aiperf",
        "import_path": null,
        "model_name": null,
        "n_concurrent": null,
        "concurrency_group": null,
        "skills": [],
        "override_timeout_sec": null,
        "override_setup_timeout_sec": null,
        "max_timeout_sec": null,
        "resume_trajectory": false,
        "load_trajectory": null,
        "extra_allowed_hosts": [],
        "kwargs": {},
        "mcp_servers": []
    })
}

/// The full environment block shared by the lock and config projections.
fn environment_block() -> Value {
    json!({
        "type": null,
        "import_path": null,
        "force_build": false,
        "delete": false,
        "cpu_enforcement_policy": "auto",
        "memory_enforcement_policy": "auto",
        "override_cpus": null,
        "override_memory_mb": null,
        "override_storage_mb": null,
        "override_gpus": null,
        "override_tpu": null,
        "mounts": null,
        "extra_docker_compose": [],
        "kwargs": {},
        "extra_allowed_hosts": []
    })
}

/// Writes one trial directory (`result.json`, `config.json`, optional
/// `lock.json`, optional `agent/trajectory.json`).
pub(crate) fn write_trial(job_dir: &Path, job_id: &str, spec: &TrialDefinition) {
    let trial_dir = job_dir.join(&spec.name);
    fs::create_dir_all(&trial_dir).expect("trial dir");
    let mut result = json!({
        "id": spec.id,
        "task_name": "task",
        "trial_name": spec.name,
        "trial_uri": "urn:aiperf:export:redacted",
        "task_id": {"org": "org", "name": "task"},
        "task_checksum": digest(spec.seed),
        "config": trial_config(job_id, &spec.name),
        "agent_info": {
            "name": "aiperf",
            "version": "0.1.0",
            "model_info": spec.model.as_ref().map(|(name, provider)| {
                json!({"name": name, "provider": provider})
            })
        },
        "agent_result": spec.tokens.map(|(input, cache, output)| {
            json!({
                "n_input_tokens": input,
                "n_cache_tokens": cache,
                "n_output_tokens": output
            })
        }),
        "verifier_result": spec.reward.map(|reward| json!({"rewards": {"reward": reward}})),
        "verifier_environment_mode": "shared",
        "exception_info": spec.exception.as_ref().map(|kind| json!({
            "exception_type": kind,
            "exception_message": "redacted",
            "exception_traceback": "redacted",
            "occurred_at": "2026-10-20T00:01:00Z"
        })),
        "started_at": "2026-10-20T00:00:00Z",
        "finished_at": "2026-10-20T00:01:00Z",
        "environment_setup": {"started_at": "2026-10-20T00:00:01Z", "finished_at": "2026-10-20T00:00:02Z"},
        "agent_setup": {"started_at": "2026-10-20T00:00:03Z", "finished_at": "2026-10-20T00:00:04Z"},
        "agent_execution": {"started_at": "2026-10-20T00:00:05Z", "finished_at": "2026-10-20T00:00:50Z"},
        "verifier": {"started_at": "2026-10-20T00:00:51Z", "finished_at": "2026-10-20T00:00:59Z"}
    });
    // Drop the optional blocks the spec leaves unset so the strict reader
    // sees exactly the export's omit shape.
    for key in ["agent_result", "verifier_result", "exception_info"] {
        if result[key].is_null() {
            result.as_object_mut().expect("object").shift_remove(key);
        }
    }
    fs::write(
        trial_dir.join("result.json"),
        serde_json::to_vec_pretty(&result).expect("json"),
    )
    .expect("write result.json");
    fs::write(
        trial_dir.join("config.json"),
        serde_json::to_vec_pretty(&json!({
            "task": {"name": "org/task"},
            "trial_name": spec.name,
            "trials_dir": "urn:aiperf:export:redacted",
            "agent": {"name": "aiperf"},
            "environment": {"delete": false},
            "job_id": job_id
        }))
        .expect("json"),
    )
    .expect("write config.json");
    if spec.malformed_lock {
        fs::write(trial_dir.join("lock.json"), b"{not a lock").expect("write malformed lock");
    } else if spec.with_lock {
        fs::write(
            trial_dir.join("lock.json"),
            serde_json::to_vec_pretty(&json!({
                "schema_version": 2,
                "task": {"name": "org/task", "type": "package", "digest": digest(spec.seed)},
                "install_only": false,
                "timeout_multiplier": 1.0,
                "agent": agent_block(),
                "environment": environment_block(),
                "verifier": {
                    "override_timeout_sec": null,
                    "max_timeout_sec": null,
                    "disable": false,
                    "environment_mode": "shared"
                }
            }))
            .expect("json"),
        )
        .expect("write lock.json");
    }
    if spec.with_trajectory {
        let agent_dir = trial_dir.join("agent");
        fs::create_dir_all(&agent_dir).expect("agent dir");
        fs::write(
            agent_dir.join("trajectory.json"),
            serde_json::to_vec(&json!({"steps": [], "trial": spec.name})).expect("json"),
        )
        .expect("write trajectory.json");
    }
}

/// Writes a whole job tree in the export's shapes.
pub(crate) fn write_tree(job_dir: &Path, job_id: &str, job_name: &str, trials: &[TrialDefinition]) {
    fs::create_dir_all(job_dir).expect("job dir");
    fs::write(
        job_dir.join("result.json"),
        serde_json::to_vec_pretty(&json!({
            "id": job_id,
            "started_at": "1970-01-01T00:00:00Z",
            "n_total_trials": trials.len(),
            "stats": {}
        }))
        .expect("json"),
    )
    .expect("write job result.json");
    fs::write(
        job_dir.join("config.json"),
        serde_json::to_vec_pretty(&json!({
            "job_name": job_name,
            "n_attempts": 1,
            "agents": [agent_block()],
            "tasks": [{
                "path": null,
                "git_url": null,
                "git_commit_id": null,
                "name": "org/task",
                "ref": null,
                "overwrite": false,
                "download_dir": null,
                "source": null
            }],
            "environment": environment_block(),
            "verifier": {
                "override_timeout_sec": null,
                "max_timeout_sec": null,
                "disable": false
            }
        }))
        .expect("json"),
    )
    .expect("write job config.json");
    for spec in trials {
        write_trial(job_dir, job_id, spec);
    }
}

/// A job id for the fixtures.
pub(crate) fn job_id() -> String {
    "22222222-2222-4222-8222-222222222222".to_owned()
}

/// Default sweep options (deterministic: concurrency 1, fixed "now").
pub(crate) fn options() -> UploadOptions {
    UploadOptions {
        visibility: None,
        org: None,
        concurrency: 1,
        verify_archives: false,
        finished_at_fallback: "2026-10-24T00:00:00Z".to_owned(),
    }
}

/// A real `HubClient` pointed at the loopback mock (loopback `http://` is
/// the config's permitted dev shape), with retry sleeps removed.
pub(crate) fn client(url: &str) -> Result<HubClient<NoSleep>, HubError> {
    let mut config = HubConfig::anonymous()?;
    let publishable = config.packages.publishable_key.clone();
    config.packages = Service::new(url, publishable)?;
    config.api_key = Some(API_KEY.to_owned());
    Ok(HubClient::with_transport(
        config,
        NoSleep(HttpTransport::new()?),
    ))
}
