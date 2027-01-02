// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The suite plan: repetition and trial identities, the interleaved trial
//! order, run-relative record paths and the materialized `plan.json`
//! document whose digest binds the journal.

use std::collections::BTreeMap;

use crate::model::wire::policy::DisclosedNetwork;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use crate::execution::task::harbor::TaskManifest;
use crate::model::wire::task::runtime::{RuntimeDisclosure, TaskBackendClass};
use crate::model::wire::trial::identity::RepetitionKey;
#[cfg(test)]
use crate::model::wire::trial::identity::TrialKey;
use crate::runs::scheduler::run_config::{EVAL_SCHEMA_ID, EvalRunConfig};

use crate::runs::run_plan::classification::SCHEDULED_PLAN_KIND;

/// The interleaved repetition order: repetition-major, then the tasks
/// in a seeded shuffle (one shuffle, ranked by
/// `SHA-256("aiperf:eval-scheduler-order-v1\0" ‖ seed ‖ execution id)`, so it
/// never depends on a library RNG's stream), then every endpoint profile in
/// id order, so the A/B arms of one task run back to back.
pub fn repetition_order(
    tasks: &[(u32, String)],
    profiles: &[String],
    repetitions: u32,
    seed: u64,
) -> Result<Vec<RepetitionKey>, String> {
    let count = tasks
        .len()
        .checked_mul(profiles.len())
        .and_then(|count| count.checked_mul(repetitions as usize))
        .ok_or_else(|| "eval run trial count overflows this host".to_owned())?;
    let mut order = Vec::new();
    order
        .try_reserve_exact(count)
        .map_err(|error| format!("allocating {count} eval run trials: {error}"))?;
    let mut ordinals = std::collections::BTreeSet::new();
    for (ordinal, _) in tasks {
        if !ordinals.insert(*ordinal) {
            return Err("suite members repeat a lock ordinal".to_owned());
        }
    }
    let mut shuffled = crate::model::wire::task::identity::execution_task_ids(
        tasks
            .iter()
            .map(|(ordinal, name)| (name.as_str(), *ordinal)),
    );
    shuffled.sort_by_cached_key(|id| {
        let mut hash = Sha256::new();
        hash.update(b"aiperf:eval-scheduler-order-v1\0");
        hash.update(seed.to_be_bytes());
        hash.update(id.as_bytes());
        (hash.finalize().to_vec(), id.clone())
    });
    for repetition in 0..repetitions {
        for task in &shuffled {
            for profile in profiles {
                order.push(RepetitionKey {
                    endpoint_profile_id: profile.clone(),
                    task_id: task.clone(),
                    repetition_index: repetition,
                });
            }
        }
    }
    Ok(order)
}

/// One planned member's identities, re-verified on resume.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlannedTask {
    /// The member name.
    pub name: String,
    /// The member's lock ordinal.
    pub ordinal: u32,
    /// Harbor-compatible calculated task SHA-256.
    pub harbor_sha256: String,
    /// Raw source-tree identity.
    pub source_digest: String,
    /// Normalized package identity.
    pub normalized_package_digest: String,
}

impl PlannedTask {
    /// Canonical execution IDs keyed by immutable original member ordinals.
    pub fn paths(tasks: &[Self]) -> BTreeMap<u32, String> {
        let ids = crate::model::wire::task::identity::execution_task_ids(
            tasks.iter().map(|task| (task.name.as_str(), task.ordinal)),
        );
        tasks
            .iter()
            .zip(ids)
            .map(|(task, id)| (task.ordinal, id))
            .collect()
    }

    /// The planned identities of a bound member.
    pub fn from_manifest(manifest: &TaskManifest) -> Self {
        Self {
            name: manifest.name.clone(),
            ordinal: manifest.ordinal,
            harbor_sha256: manifest.harbor_sha256.clone(),
            source_digest: manifest.source_digest.as_str().to_owned(),
            normalized_package_digest: manifest.normalized_package_digest.as_str().to_owned(),
        }
    }
}

/// Authored requests recorded as advisory, never a claim of enforcement.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnenforcedRequests {
    /// Requested storage in MiB; no disk quota is applied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub storage_mb: Option<i64>,
    /// Separate verifier's effective signed MiB request; no disk quota is applied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier_storage_mb: Option<i64>,
    /// Requested whole environment-start deadline; the fixed build bound differs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build_timeout_secs: Option<f64>,
    /// Requested startup deadline; not enforced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub startup_timeout_secs: Option<f64>,
}

/// The Shareable disclosure of a recorded image-emulation label, such as a
/// single-task plan's `sandbox.emulation`; `Err` for an unknown label, which
/// is never trusted.
pub fn emulation_disclosure(label: &serde_json::Value) -> Result<String, String> {
    serde_json::from_value::<crate::execution::task::image::ImageEmulation>(label.clone())
        .map(|emulation| emulation.disclosure().into_owned())
        .map_err(|_| "unknown image emulation label".to_owned())
}

/// One task's effective phase networks and E1 advisory requests.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EnvironmentDisclosure {
    /// Effective agent network (same spelling as the single-task summary).
    pub network: DisclosedNetwork,
    /// Effective verifier network, omitted only when equal to the agent network.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier_network: Option<DisclosedNetwork>,
    /// Authored but unenforced requests; empty means none were authored.
    pub unenforced_requests: UnenforcedRequests,
    /// The emulation the Docker daemon runs the prepared task image under, as
    /// its ledger row records it; an image built per trial carries the
    /// suite-start daemon observation bound to the task instead (provision
    /// re-observes the exact image into the trial's own evidence). Omitted
    /// for a native image and when no observation was bound, so native
    /// disclosures and disclosures without an observation keep their bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emulation: Option<crate::execution::task::image::ImageEmulation>,
    /// Separate verifier's recorded relation; explicit `unrecorded` is neither
    /// native execution nor a proven emulation. Absence is retained.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier_emulation: Option<crate::execution::task::image::ImageEmulation>,
    /// Actual verifier Compose cache method; absence is unrecorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier_compose_cache_observation:
        Option<crate::execution::contracts::execution::ComposeCacheObservation>,
    /// Backend/helper and resolved budget identity for new-schema runs only.
    /// Absence stays unrecorded, not inferred during resume.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime: Option<RuntimeDisclosure>,
}

fn resolve_runtime_disclosure(
    config: &EvalRunConfig,
    task_startup_seconds: Option<f64>,
) -> Result<RuntimeDisclosure, String> {
    let backend = match config.sandbox.as_ref().map(|sandbox| sandbox.backend) {
        Some(crate::runs::scheduler::run_config::SandboxBackend::Kubernetes) => {
            TaskBackendClass::Kubernetes
        }
        _ => TaskBackendClass::Docker,
    };
    let startup = match backend {
        TaskBackendClass::Docker => {
            crate::model::wire::task::runtime::TaskStartupDisclosure::docker()
        }
        TaskBackendClass::Kubernetes => {
            crate::model::wire::task::runtime::TaskStartupDisclosure::kubernetes()
        }
    };
    Ok(RuntimeDisclosure {
        backend,
        startup: Some(startup),
        helper_protocol_version: crate::model::wire::task::protocol::VERSION,
        budgets: config
            .resolve_budgets(task_startup_seconds)
            .map_err(|error| error.to_string())?,
    })
}

impl EnvironmentDisclosure {
    /// Whether any recorded role explicitly lacks a selected-platform observation.
    pub fn has_unrecorded_image_platform(&self) -> bool {
        [&self.emulation, &self.verifier_emulation]
            .into_iter()
            .any(|state| {
                matches!(
                    state,
                    Some(crate::execution::task::image::ImageEmulation::Unrecorded)
                )
            })
    }

    /// Resolves disclosure from the bound task before provisioning.
    pub fn from_task(
        task: &crate::execution::task::harbor::BoundHarborTask,
        sandbox: &crate::runs::scheduler::run_config::SandboxConfig,
    ) -> Result<Self, String> {
        let networks = crate::execution::task::policy::attempt_networks(task, sandbox)?;
        let advisory = &task.advisory_environment;
        Ok(Self {
            network: networks.agent.into(),
            verifier_network: (networks.verifier != networks.agent)
                .then(|| networks.verifier.into()),
            unenforced_requests: UnenforcedRequests {
                storage_mb: advisory.storage_mb,
                verifier_storage_mb: task
                    .verifier
                    .as_ref()
                    .and_then(|verifier| verifier.storage_mb),
                build_timeout_secs: advisory.build_timeout.map(|timeout| timeout.as_secs_f64()),
                startup_timeout_secs: advisory
                    .startup_timeout
                    .map(|timeout| timeout.as_secs_f64()),
            },
            emulation: match &task.image {
                crate::execution::task::image::TaskImage::Prepared(image) => {
                    image.emulation.clone()
                }
                crate::execution::task::image::TaskImage::Build => {
                    task.plan_image_emulation().cloned()
                }
                crate::execution::task::image::TaskImage::Registry(_) => None,
            },
            verifier_emulation: crate::execution::task::image::verifier_emulation(task, sandbox),
            verifier_compose_cache_observation: task
                .verifier
                .as_ref()
                .and_then(|verifier| verifier.image.as_ref())
                .and_then(|image| image.compose_cache_observation),
            runtime: None,
        })
    }

    /// Resolve new-schema runtime policy without reconstructing unrecorded data.
    pub fn from_config(
        task: &crate::execution::task::harbor::BoundHarborTask,
        config: &EvalRunConfig,
    ) -> Result<Self, String> {
        let sandbox = config.sandbox.as_ref().ok_or("suite has no sandbox")?;
        if sandbox.backend == crate::runs::scheduler::run_config::SandboxBackend::Kubernetes
            && task.topology().is_none()
            && !matches!(
                task.image,
                crate::execution::task::image::TaskImage::Registry(_)
            )
        {
            return Err(
                "Kubernetes suite tasks require prepared registry image bindings".to_owned(),
            );
        }
        let mut disclosure = Self::from_task(task, sandbox)?;
        if config.schema == crate::runs::scheduler::run_config::EVAL_SCHEMA_V2_ID {
            let mut runtime = resolve_runtime_disclosure(
                config,
                task.advisory_environment
                    .startup_timeout
                    .map(|time| time.as_secs_f64()),
            )?;
            runtime.budgets = config
                .resolve_topology_budgets(
                    task.advisory_environment
                        .startup_timeout
                        .map(|time| time.as_secs_f64()),
                    task.topology().map(|request| &request.topology),
                )
                .map_err(|error| error.to_string())?;
            disclosure.runtime = Some(runtime);
        }
        Ok(disclosure)
    }

    /// Whether advisory requests and any recorded runtime policy are valid.
    pub fn is_valid(&self) -> bool {
        self.runtime
            .as_ref()
            .is_none_or(RuntimeDisclosure::is_valid)
            && [
                self.unenforced_requests.build_timeout_secs,
                self.unenforced_requests.startup_timeout_secs,
            ]
            .into_iter()
            .flatten()
            .all(|seconds| seconds.is_finite() && seconds >= 0.0)
    }
}

/// An eval run's materialized `plan.json` (Protected): the validated input
/// document with its dataset paths resolved absolute, the bound members'
/// identities, the preset's definition digest, the AIPerf version, the
/// comparability key and the report hash key. Strict: `eval resume` parses
/// it back, re-binds the dataset, and refuses a plan whose digest differs
/// from the journal's.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalRunPlanDocument {
    /// The authored `aiperf.eval/1` or `aiperf.eval/2` schema.
    pub schema: String,
    /// Always [`SCHEDULED_PLAN_KIND`].
    pub kind: String,
    /// The validated input document (dataset paths absolute).
    pub config: EvalRunConfig,
    /// The executable lock's digest.
    pub lock_sha256: String,
    /// The selection's digest.
    pub selection_sha256: String,
    /// The bound members in `dataset.tasks` order.
    pub tasks: Vec<PlannedTask>,
    /// The resolved preset's definition digest.
    pub agent_definition_digest: String,
    /// The AIPerf version that planned the run.
    pub aiperf: String,
    /// The image ledger digest over the members' ledger entries, in
    /// member order (`None` when the images are built per trial).
    pub image_ledger_sha256: Option<String>,
    /// The verifier semantics used by this plan. Absence remains omitted from
    /// serialized bytes; reporting interprets it as the original `/1` path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier_version: Option<String>,
    /// Effective reference execution allowances independently bound to ordered original members.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eligibility_task_timing: Option<Vec<crate::model::wire::budget::ReferenceTaskTiming>>,
    /// Compact authored-step reference timing binding; absent singleton plans retain their bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eligibility_program_timing:
        Option<crate::model::wire::budget::ReferenceProgramTimingBinding>,
    /// The score comparability key; metric token provenance never changes it.
    pub comparability_key: String,
    /// Recorded metric token provenance. Missing older data is unrecorded,
    /// never an inferred client/server default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_source: Option<String>,
    /// Separate timing facet bound to the recorded score key and recognized
    /// token provenance; absence is non-comparable, never a default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timing_comparability_key: Option<String>,
    /// Recorded per-task phase networks and advisory requests. Older plans
    /// omit this field: absence is unrecorded, never a claim of enforcement.
    /// Advisory disclosure changes only the plan digest. Recorded verifier
    /// platform state is also bound by the image-ledger/source and report guard.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub environment: Option<BTreeMap<String, EnvironmentDisclosure>>,
    /// 32 OS-RNG bytes (hex) for the private-id report hash.
    pub report_hash_key: String,
}

impl EvalRunPlanDocument {
    /// The plan digest the journal's `Opened` record binds: SHA-256 over a
    /// domain tag and the document's canonical serialization.
    pub fn digest(&self) -> Result<String, serde_json::Error> {
        let mut hash = Sha256::new();
        hash.update(b"aiperf:eval-scheduler-plan-v1\0");
        hash.update(serde_json::to_vec(self)?);
        Ok(format!("{:x}", hash.finalize()))
    }

    /// A validated timing facet only when both provenance and its bound
    /// key were actually recorded. Malformed/missing/unknown data is None.
    pub fn validated_timing_key(&self) -> Option<&str> {
        let expected =
            timing_comparability_key(&self.comparability_key, self.token_source.as_deref())?;
        self.timing_comparability_key
            .as_deref()
            .filter(|key| *key == expected)
    }

    /// Whether the document is a scheduled run plan this release reads.
    pub fn is_scheduled_plan(&self) -> bool {
        matches!(
            self.schema.as_str(),
            EVAL_SCHEMA_ID | crate::runs::scheduler::run_config::EVAL_SCHEMA_V2_ID
        ) && self.schema == self.config.schema
            && self.kind == SCHEDULED_PLAN_KIND
            && self.eligibility_task_timing.as_ref().is_none_or(|timing| {
                crate::model::wire::budget::validate_reference_task_timing(
                    timing,
                    self.tasks
                        .iter()
                        .map(|task| (task.ordinal, task.name.as_str())),
                )
                .is_ok()
            })
            && self
                .eligibility_program_timing
                .as_ref()
                .is_none_or(|timing| {
                    timing.validate(self.tasks.len()).is_ok()
                        && self.eligibility_task_timing.is_some()
                })
    }
}

/// Derives the timing-only facet from the recorded score identity and token
/// provenance, never by reconstructing an authored-limit score hash. Only
/// explicit recognized provenance is comparable; older/unknown labels stay
/// unrecorded/non-comparable. This hash is a consistency binding, not an
/// authentication claim about a producer.
pub fn timing_comparability_key(score_key: &str, token_source: Option<&str>) -> Option<String> {
    let source = match token_source {
        Some("server_reported") => "server_reported",
        Some("client_counted") => "client_counted",
        _ => return None,
    };
    if score_key.len() != 64
        || !score_key
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return None;
    }
    let mut hash = Sha256::new();
    hash.update(b"aiperf:eval-timing-comparability-key-v1\0");
    hash.update(score_key.as_bytes());
    hash.update(b"\0");
    hash.update(source.as_bytes());
    Some(format!("{:x}", hash.finalize()))
}

/// The comparability key's hash domain tag ([`comparability_key`]).
const COMPARABILITY_KEY_DOMAIN: &[u8] = b"aiperf:eval-comparability-key-v6\0";
const TASK_COMPARABILITY_KEY_DOMAIN: &[u8] = b"aiperf:eval-comparability-key-v7\0";

/// The comparability key: lock and selection digests, the preset's
/// definition digest, the complete resolved native agent limit set
/// (including implicit memory, format-feedback and requested child policy,
/// and the physical model-call retry ceiling), the sampling
/// (endpoint-specific fields excluded — the profiles are the A/B variable),
/// the verify mode and verifier egress labels, the image ledger digest (the
/// built image IDs), the verifier path version and the AIPerf version.
///
/// The domain tag is versioned by meaning, so keys of different meanings
/// never compare equal. The key binds these semantics:
/// `verifier_egress` does not imply an offline agent (the agent runs its
/// task's authored network under every egress); the frozen patch is the diff
/// against the provisioned work tree, and fresh verification applies it onto
/// that tree; an oversized patch is labelled and verified (never a score), and
/// only the 64 MiB artifact-payload envelope bounds the freeze's read as
/// infrastructure. Recorded keys are never reconstructed. The metric
/// provenance is a separate timing facet, not this score key. Dataset
/// visibility is disclosure-only and excluded; the complete plan digest
/// still binds it. Task-derived backoff seeds are not policy.
pub fn comparability_key(
    config: &EvalRunConfig,
    lock_sha256: &str,
    selection_sha256: &str,
    agent_definition_digest: &str,
    image_ledger_sha256: Option<&str>,
    aiperf: &str,
) -> Result<String, serde_json::Error> {
    comparability_key_under(
        if config.schema == crate::runs::scheduler::run_config::EVAL_SCHEMA_V2_ID {
            TASK_COMPARABILITY_KEY_DOMAIN
        } else {
            COMPARABILITY_KEY_DOMAIN
        },
        config,
        lock_sha256,
        selection_sha256,
        agent_definition_digest,
        image_ledger_sha256,
        aiperf,
    )
}

/// [`comparability_key`] under an explicit domain tag (tests mint the keys
/// an earlier key version produced).
pub(super) fn comparability_key_under(
    domain: &[u8],
    config: &EvalRunConfig,
    lock_sha256: &str,
    selection_sha256: &str,
    agent_definition_digest: &str,
    image_ledger_sha256: Option<&str>,
    aiperf: &str,
) -> Result<String, serde_json::Error> {
    let sandbox = config.sandbox.as_ref();
    // Compare the full executed native policy, including preset defaults
    // absent from authoring. Per-task wall budgets are bound by the task lock;
    // resolve the common authored policy without inventing a task deadline.
    let limits = if config.agent.kind == crate::runs::scheduler::run_config::AgentKind::Native {
        let spec =
            crate::runs::run_plan::resolve_agent_spec(config, "", None).map_err(|error| {
                serde_json::Error::io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    error.to_string(),
                ))
            })?;
        let aiperf_core::model::agent::spec::AgentProgram::ToolLoop(program) = &spec.program;
        serde_json::json!({
            "session": &spec.limits,
            "requested_child": program.delegation.as_ref().map(|delegation| &delegation.child_limits),
        })
    } else {
        // A third-party external agent has only its authored/task wall; it
        // must never acquire native capture/feedback limits in its identity.
        serde_json::to_value(&config.agent.limits)?
    };
    let model_call_max_attempts = (config.agent.kind
        == crate::runs::scheduler::run_config::AgentKind::Native)
        .then(|| config.run_or_default().retry.model_call_max_attempts);
    let mut key = serde_json::json!({
        "model_call_max_attempts": model_call_max_attempts,
        "lock_sha256": lock_sha256,
        "selection_sha256": selection_sha256,
        "agent_definition_digest": agent_definition_digest,
        "limits": limits,
        "sampling": config.agent.sampling,
        "verify": sandbox.map(|sandbox| sandbox.verify.label()),
        "verifier_egress": sandbox.map(|sandbox| sandbox.verifier_egress.label()),
        "image_ledger_sha256": image_ledger_sha256,
        "verifier_version": crate::runs::trial::eligibility::VERIFIER_VERSION,
        "aiperf": aiperf,
    });
    if config.schema == crate::runs::scheduler::run_config::EVAL_SCHEMA_V2_ID {
        key["runtime"] = serde_json::to_value(
            resolve_runtime_disclosure(config, None)
                .map_err(|error| serde_json::Error::io(std::io::Error::other(error)))?,
        )?;
    }
    let mut hash = Sha256::new();
    hash.update(domain);
    hash.update(serde_json::to_vec(&key)?);
    Ok(format!("{:x}", hash.finalize()))
}

/// Bind the exact per-task effective bounds, not just authored default policy.
/// Old-schema keys keep their original byte identity and reader semantics.
pub(crate) fn bind_runtime_key(
    config: &EvalRunConfig,
    score_key: String,
    environment: Option<&BTreeMap<String, EnvironmentDisclosure>>,
) -> Result<String, String> {
    if config.schema != crate::runs::scheduler::run_config::EVAL_SCHEMA_V2_ID {
        return Ok(score_key);
    }
    let environment = environment.ok_or("new-schema eval run has no runtime disclosure")?;
    let runtime = environment
        .iter()
        .map(|(name, disclosure)| {
            disclosure
                .runtime
                .as_ref()
                .map(|runtime| (name, runtime))
                .ok_or_else(|| format!("task {name} has no runtime disclosure"))
        })
        .collect::<Result<BTreeMap<_, _>, _>>()?;
    let mut hash = Sha256::new();
    hash.update(TASK_COMPARABILITY_KEY_DOMAIN);
    hash.update(score_key.as_bytes());
    hash.update(serde_json::to_vec(&runtime).map_err(|error| error.to_string())?);
    Ok(format!("{:x}", hash.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::wire::task::runtime::TrialKeyExecution;

    #[test]
    fn direct_and_suite_producers_record_the_same_typed_startup_contract() {
        let mut config: EvalRunConfig = serde_json::from_value(serde_json::json!({
            "schema":"aiperf.eval/2", "dataset":{"kind":"local","path":"/task"},
            "endpoint_profiles":{"p":{"urls":["http://127.0.0.1:1/v1"],"model":"m","streaming":true}},
            "agent":{"kind":"native","preset":"aiperf-shell-v1","limits":{"wall_time_seconds":600.0},"sampling":{"temperature":0.0,"max_output_tokens":8}},
            "sandbox":{"backend":"kubernetes","verify":"fresh","verifier_egress":"authored",
                "kubernetes":{"context":"fixture","namespace":"eval-fixture","prepared_images":"/prepared.json",
                "helper":{"image":{"schema":"aiperf.eval.registry-image/1","repository":"registry.example.test/helper",
                    "manifest_digest":format!("sha256:{}", "a".repeat(64)),"config_digest":format!("sha256:{}", "b".repeat(64)),
                    "platform":{"os":"linux","architecture":"amd64"}},"binary_sha256":"c".repeat(64)}}}
        })).unwrap();
        config.validate().unwrap();
        let typed = resolve_runtime_disclosure(&config, Some(1200.0)).unwrap();
        assert!(typed.is_valid());
        let direct = crate::runs::trial::task_runtime_plan(
            &config,
            &config.resolve_budgets(Some(1200.0)).unwrap(),
        )
        .unwrap();
        assert_eq!(direct, serde_json::to_value(&typed).unwrap());
        assert_eq!(
            direct["startup"],
            serde_json::json!({"profile":"kubernetes_root_entrypoint", "identity":{"uid":0,"gid":0}})
        );
        let mut without_startup = direct;
        without_startup.as_object_mut().unwrap().remove("startup");
        let without_startup: RuntimeDisclosure = serde_json::from_value(without_startup).unwrap();
        assert!(without_startup.is_valid());
        assert!(
            without_startup.startup.is_none(),
            "older evidence must not acquire known startup"
        );
        config.sandbox.as_mut().unwrap().backend =
            crate::runs::scheduler::run_config::SandboxBackend::Docker;
        config.sandbox.as_mut().unwrap().kubernetes = None;
        let docker = resolve_runtime_disclosure(&config, None).unwrap();
        assert_eq!(
            serde_json::to_value(docker.startup).unwrap(),
            serde_json::json!({"profile":"docker_image_default"})
        );
    }

    #[test]
    fn comparability_binds_native_physical_retry_policy_not_seed() {
        let mut config: EvalRunConfig = serde_json::from_value(serde_json::json!({
            "schema": "aiperf.eval/1",
            "dataset": {"kind":"instruction","instruction":"echo"},
            "endpoint_profiles": {"p":{"urls":["http://127.0.0.1:1/v1"],"model":"mock","streaming":true}},
            "agent":{"kind":"native","preset":"echo","limits":{"model_calls":1},"sampling":{"temperature":0.0,"max_output_tokens":8}}
        })).unwrap();
        let key = |config: &EvalRunConfig| {
            comparability_key(config, "lock", "selection", "definition", None, "test").unwrap()
        };
        let default_key = key(&config);
        config.run = Some(config.run_or_default());
        assert_eq!(default_key, key(&config));
        let original =
            crate::runs::run_plan::resolve_agent_spec(&config, "first task", None).unwrap();
        config.run.as_mut().unwrap().seed += 1;
        assert_eq!(default_key, key(&config));
        config.run.as_mut().unwrap().retry.model_call_max_attempts =
            std::num::NonZeroU32::new(1).unwrap();
        assert_ne!(default_key, key(&config));
        let changed =
            crate::runs::run_plan::resolve_agent_spec(&config, "first task", None).unwrap();
        assert_eq!(original.definition_digest, changed.definition_digest);
        assert_eq!(original.model_retry.max_attempts.get(), 3);
        assert_eq!(changed.model_retry.max_attempts.get(), 1);
        config.agent.kind = crate::runs::scheduler::run_config::AgentKind::External;
        let external_key = key(&config);
        config.run.as_mut().unwrap().retry.model_call_max_attempts =
            std::num::NonZeroU32::new(3).unwrap();
        assert_eq!(external_key, key(&config));
    }

    #[test]
    fn comparability_distinguishes_server_default_sampling() {
        let mut config: EvalRunConfig = serde_json::from_value(serde_json::json!({
            "schema": "aiperf.eval/1",
            "dataset": {"kind":"instruction","instruction":"echo"},
            "endpoint_profiles": {"p":{"urls":["http://127.0.0.1:1/v1"],"model":"mock","streaming":true}},
            "agent":{"kind":"native","preset":"echo","limits":{"model_calls":1},"sampling":{"temperature":null,"max_output_tokens":null}}
        })).unwrap();
        // An earlier numeric sampling encoding serialized these two fields. Some
        // values preserve those sampling bytes under the current v6 domain.
        #[derive(serde::Serialize)]
        struct NumericSampling {
            temperature: f64,
            max_output_tokens: u32,
        }
        let mut keys = std::collections::BTreeSet::new();
        let mut actual_goldens = Vec::new();
        let mut expected_goldens = Vec::new();
        for temperature in [None, Some(0.0)] {
            for max_output_tokens in [None, Some(8)] {
                config.agent.sampling = Some(crate::runs::scheduler::run_config::SamplingConfig {
                    temperature,
                    max_output_tokens,
                });
                config.validate().unwrap();
                if let (Some(temperature), Some(max_output_tokens)) =
                    (temperature, max_output_tokens)
                {
                    assert_eq!(
                        serde_json::to_vec(config.agent.sampling.as_ref().unwrap()).unwrap(),
                        serde_json::to_vec(&NumericSampling {
                            temperature,
                            max_output_tokens
                        })
                        .unwrap(),
                        "numeric sampling must preserve the pre-HS3 preimage bytes",
                    );
                }
                let key =
                    comparability_key(&config, "lock", "selection", "definition", None, "test")
                        .unwrap();
                // Verifier /0 binds the score preimage, independently of sampling bytes.
                let expected = match (temperature.is_some(), max_output_tokens.is_some()) {
                    (false, false) => {
                        "f47247c3f4009d8afdd050c3a0cb8ce9d124220c1f731c2dcfc95d125fef863c"
                    }
                    (false, true) => {
                        "fb1a33f638a268def0584882be4ec29dcdd2876e78b363f4f009f173c1ace78a"
                    }
                    (true, false) => {
                        "cdc6fe5f247b5619da7df633efd0dec8b2a55059a1f1f53114c6ebaaeda78177"
                    }
                    (true, true) => {
                        "bb930a00fce8623cfee92052722c7bf39ddabaa4eb159cc2cbcf0984090b7c67"
                    }
                };
                actual_goldens.push(key.clone());
                expected_goldens.push(expected);
                keys.insert(key);
            }
        }
        assert_eq!(
            actual_goldens, expected_goldens,
            "sampling identity goldens"
        );
        assert_eq!(
            keys.len(),
            4,
            "each authored sampling policy has its own score identity"
        );
    }

    #[test]
    fn timing_provenance_is_recorded_optional_and_never_changes_score_identity() {
        let config: EvalRunConfig = serde_json::from_value(serde_json::json!({
            "schema": "aiperf.eval/1",
            "dataset": {"kind":"instruction","instruction":"echo"},
            "endpoint_profiles": {"p":{"urls":["http://127.0.0.1:1/v1"],"model":"mock","streaming":true}},
            "agent":{"kind":"native","preset":"echo","limits":{"model_calls":1},"sampling":{"temperature":0.0,"max_output_tokens":8}}
        })).unwrap();
        let score =
            comparability_key(&config, "lock", "selection", "definition", None, "test").unwrap();
        let mut plan = EvalRunPlanDocument {
            schema: EVAL_SCHEMA_ID.to_owned(),
            kind: SCHEDULED_PLAN_KIND.to_owned(),
            config,
            lock_sha256: "lock".to_owned(),
            selection_sha256: "selection".to_owned(),
            tasks: Vec::new(),
            agent_definition_digest: "definition".to_owned(),
            aiperf: "test".to_owned(),
            image_ledger_sha256: None,
            verifier_version: None,
            comparability_key: score.clone(),
            report_hash_key: "00".repeat(32),
            token_source: None,
            timing_comparability_key: None,
            environment: None,
            eligibility_task_timing: None,
            eligibility_program_timing: None,
        };
        let historical_digest = plan.digest().unwrap();
        let old = serde_json::to_value(&plan).unwrap();
        assert!(old.get("verifier_version").is_none());
        assert!(old.get("token_source").is_none());
        assert!(old.get("timing_comparability_key").is_none());
        let old: EvalRunPlanDocument = serde_json::from_value(old).unwrap();
        assert_eq!(old.verifier_version, None);
        assert_eq!(old.digest().unwrap(), historical_digest);
        assert_eq!(old.token_source, None);
        assert_eq!(old.validated_timing_key(), None);
        let server = timing_comparability_key(&score, Some("server_reported")).unwrap();
        let client = timing_comparability_key(&score, Some("client_counted")).unwrap();
        assert_ne!(server, client);
        plan.token_source = Some("server_reported".to_owned());
        plan.timing_comparability_key = Some(server.clone());
        assert_eq!(plan.validated_timing_key(), Some(server.as_str()));
        assert_eq!(plan.comparability_key, score);
        assert_eq!(
            comparability_key(
                &plan.config,
                "lock",
                "selection",
                "definition",
                None,
                "test"
            )
            .unwrap(),
            score
        );
        plan.token_source = Some("client_counted".to_owned());
        assert_eq!(plan.validated_timing_key(), None);
        for source in [None, Some("unknown"), Some("SERVER_REPORTED")] {
            assert_eq!(timing_comparability_key(&score, source), None);
        }
        for bad in ["short".to_owned(), "A".repeat(64), "z".repeat(64)] {
            assert_eq!(
                timing_comparability_key(&bad, Some("server_reported")),
                None
            );
        }
    }

    fn names(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    #[test]
    fn the_order_is_repetition_major_seeded_and_interleaves_profiles() {
        let tasks = vec![
            (0, "a".into()),
            (1, "b".into()),
            (2, "c".into()),
            (3, "d".into()),
        ];
        let profiles = names(&["bf16", "fp8"]);
        let order = repetition_order(&tasks, &profiles, 2, 20261002).unwrap();
        assert_eq!(order.len(), 16);
        // Every repetition visits every (task, profile) once, the profiles
        // of one task back to back, and both repetitions share one shuffle.
        let first: Vec<_> = order[..8].iter().map(|key| key.task_id.clone()).collect();
        let second: Vec<_> = order[8..].iter().map(|key| key.task_id.clone()).collect();
        assert_eq!(first, second);
        for pair in order.chunks(2) {
            assert_eq!(pair[0].task_id, pair[1].task_id);
            assert_eq!(pair[0].endpoint_profile_id, "bf16");
            assert_eq!(pair[1].endpoint_profile_id, "fp8");
        }
        assert!(order[..8].iter().all(|key| key.repetition_index == 0));
        assert!(order[8..].iter().all(|key| key.repetition_index == 1));
        // Deterministic for a seed; another seed reorders (for this input).
        assert_eq!(
            order,
            repetition_order(&tasks, &profiles, 2, 20261002).unwrap()
        );
        let other = repetition_order(&tasks, &profiles, 2, 7).unwrap();
        assert_ne!(
            order.iter().map(|key| &key.task_id).collect::<Vec<_>>(),
            other.iter().map(|key| &key.task_id).collect::<Vec<_>>()
        );
    }

    #[test]
    fn duplicate_names_keep_ordinals_paths_and_custody_distinct() {
        let order = repetition_order(
            &[
                (9, "shared".into()),
                (4, "shared".into()),
                (7, "unique".into()),
            ],
            &["p".into()],
            1,
            0,
        )
        .unwrap();
        let mut duplicates: Vec<_> = order
            .iter()
            .filter(|trial| {
                ["shared.00000004", "shared.00000009"].contains(&trial.task_id.as_str())
            })
            .collect();
        duplicates.sort_by(|left, right| left.task_id.cmp(&right.task_id));
        assert_eq!(duplicates.len(), 2);
        assert!(order.iter().any(|trial| trial.task_id == "unique.00000007"));
        let left = TrialKey {
            repetition: duplicates[0].clone(),
            trial_index: 0,
        };
        let right = TrialKey {
            repetition: duplicates[1].clone(),
            trial_index: 0,
        };
        assert_eq!(
            left.directory().as_str(),
            "trials/p/shared.00000004/rep-0/trial-0"
        );
        assert_ne!(left.directory(), right.directory());
        assert!(
            !left
                .execution_identity(0)
                .same_repetition(&right.execution_identity(0))
        );
        for trial in order {
            assert_eq!(
                serde_json::from_slice::<RepetitionKey>(&serde_json::to_vec(&trial).unwrap())
                    .unwrap(),
                trial
            );
        }
        let unique = RepetitionKey {
            endpoint_profile_id: "p".into(),
            task_id: "unique".into(),
            repetition_index: 0,
        };
        assert_eq!(
            serde_json::to_string(&unique).unwrap(),
            r#"{"endpoint_profile_id":"p","task_id":"unique","repetition_index":0}"#
        );
        assert_eq!(
            TrialKey {
                repetition: unique,
                trial_index: 0
            }
            .directory()
            .as_str(),
            "trials/p/unique/rep-0/trial-0"
        );
    }

    #[test]
    fn wide_repetition_and_retry_ordinals_preserve_execution_identity() {
        let key: TrialKey = serde_json::from_value(serde_json::json!({
            "repetition": { "endpoint_profile_id": "m", "task_id": "t", "repetition_index": 65536 },
            "trial_index": 1000
        }))
        .unwrap();
        let identity = key.execution_identity(0);
        assert_eq!(identity.repetition_index, 65536);
        assert_eq!(identity.trial, 1000);
        assert!(key.directory().as_str().ends_with("rep-65536/trial-1000"));
        let order = repetition_order(&[(0, "t".into())], &names(&["m"]), 65, 0).unwrap();
        assert_eq!(order.len(), 65);
        assert_eq!(order.last().unwrap().repetition_index, 64);
    }
}
