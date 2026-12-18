// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The mechanical lowering-equivalence gate for the eval execution wire
//! projection.
//!
//! Every case strict-decodes or constructs an authored `EvalRunConfig`, lowers
//! it into the wire DTO plus private values, encodes and decodes the DTO,
//! reconstructs the authored model, and compares the two **field by field**.
//! The comparison destructures every authored struct without `..` and matches
//! every enum variant without a wildcard arm, so an added authored field or
//! variant fails compilation here until it is explicitly compared rather than
//! silently disappearing behind a serde round trip or a defaulted mirror field.
//!
//! The comparison never goes through `EvalRunConfig::Serialize`: that view
//! masks credential-bearing values by design and would hide a lost or changed
//! secret.
//!
//! # Uncovered fields
//!
//! This gate covers every field of `EvalRunConfig` and its nested authored
//! types. One thing it does **not** cover mechanically, and which is named here
//! rather than left implicit:
//!
//! - `EvalRunConfig::task_environment` values are `SecretValue`, which exposes
//!   its literal only through `exposed()`; the comparison compares those
//!   literals, which is the strongest check available, but it cannot prove the
//!   redaction discipline of any downstream consumer.
//! - The authored model's own `validate()`/`validate_terminal_product()`
//!   refusal *messages* are not pinned here; only that the documents this gate
//!   uses are admitted.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use aiperf_eval::capture::execution_projection::{
    EvalRunPrivateValue, EvalRunProjection, lower, reconstruct, reconstruct_task_environment,
};
use aiperf_eval::capture::run_config::{
    AgentConfig, AgentKind, AgentPreset, BudgetConfig, CaptureConfig, ConcurrencyConfig,
    DatasetConfig, DatasetVisibility, DelegationConfig, EndpointProfileConfig, EvalRunConfig,
    ExternalAgentProvider, ImagePublicationConfig, KubernetesSandboxConfig, LimitsConfig, PoolSize,
    RetryConfig, RunConfig, RunOrder, SamplingConfig, SandboxBackend, SandboxConfig,
    TimeoutMultipliers, VerifierConfig,
};
use aiperf_eval::model::wire::eval_run::request::{
    EvalRunIntentV2, EvalRunPrivatePhaseV2, EvalRunRequestV2, decode_eval_run_request,
};
use aiperf_eval::model::wire::image::HelperImageIdentity;
use aiperf_eval::model::wire::image::ImagePlatform;
use aiperf_eval::model::wire::image::REGISTRY_IMAGE_SCHEMA;
use aiperf_eval::model::wire::image::RegistryImageIdentity;
use aiperf_eval::model::wire::policy::{VerifierEgress, VerifyMode};
use aiperf_workloads::agent::api::environment::SecretValue;
use serde_json::{Map, json};

/// One gate case: the authored configuration and the intent it lowers into.
struct Case {
    name: &'static str,
    config: EvalRunConfig,
}

fn secret(value: &str) -> SecretValue {
    SecretValue::new(value)
}

fn registry_image(repository: &str) -> RegistryImageIdentity {
    RegistryImageIdentity {
        schema: REGISTRY_IMAGE_SCHEMA.to_owned(),
        repository: repository.to_owned(),
        manifest_digest: format!("sha256:{}", "1".repeat(64)),
        config_digest: format!("sha256:{}", "2".repeat(64)),
        platform: ImagePlatform {
            os: "linux".to_owned(),
            architecture: "amd64".to_owned(),
            variant: None,
        },
    }
}

/// The kitchen-sink case: every authored field non-default, both enum variants
/// where a variant exists, and boundary numeric values.
fn kitchen_sink() -> EvalRunConfig {
    EvalRunConfig {
        schema: "aiperf.eval/2".to_owned(),
        dataset: DatasetConfig::Harbor {
            lock: PathBuf::from("locks/harbor.json"),
            repositories: BTreeMap::from([
                (
                    "https://user:token@example.invalid/a.git".to_owned(),
                    PathBuf::from("/tmp/a"),
                ),
                (
                    "https://example.invalid/b.git".to_owned(),
                    PathBuf::from("/tmp/b"),
                ),
            ]),
            fetch: true,
            max_source_bytes: 4_294_967_296,
            max_source_entries: 65_536,
            visibility: DatasetVisibility::Public,
            tasks: vec!["alpha".to_owned(), "beta".to_owned()],
            selected_ordinals: Some(vec![0, 2]),
        },
        endpoint_profiles: BTreeMap::from([
            (
                "bf16".to_owned(),
                EndpointProfileConfig {
                    // Bearer auth is admitted only for the messages dialect,
                    // and a non-chat dialect requires its modeled streaming
                    // lifecycle.
                    endpoint_id: "messages".to_owned(),
                    urls: vec![
                        "https://user:token@example.invalid/v1".to_owned(),
                        "https://example.invalid/v2?key=value#frag".to_owned(),
                    ],
                    model: "gpt-x".to_owned(),
                    streaming: true,
                    // `use_legacy_max_tokens` applies only to chat.
                    use_legacy_max_tokens: false,
                    // The authored model refuses an API key together with a
                    // bearer token, so this profile takes the bearer arm and
                    // the header arm; the other profile takes the API key.
                    api_key_env: None,
                    auth_type: Some(
                        aiperf_core::model::exchange::endpoint::EndpointAuthType::Bearer,
                    ),
                    bearer_token_env: Some("BEARER".to_owned()),
                    headers_env: BTreeMap::from([("x-org".to_owned(), "ORG_TOKEN".to_owned())]),
                    path: Some("/responses".to_owned()),
                    // Non-reserved keys: the agent session serializes the
                    // envelope's own keys itself.
                    extra: Some(Map::from_iter([
                        ("vendor_flag".to_owned(), json!(0.25)),
                        ("vendor_list".to_owned(), json!(["a", "b"])),
                        (
                            "vendor_nested".to_owned(),
                            json!({"deep": [1, 2, {"leaf": null}]}),
                        ),
                    ])),
                    concurrency: Some(3),
                },
            ),
            (
                "fp8".to_owned(),
                EndpointProfileConfig {
                    endpoint_id: "chat".to_owned(),
                    urls: vec!["https://example.invalid/v1".to_owned()],
                    model: "gpt-y".to_owned(),
                    streaming: true,
                    use_legacy_max_tokens: true,
                    api_key_env: Some("OPENAI_API_KEY".to_owned()),
                    auth_type: None,
                    bearer_token_env: None,
                    headers_env: BTreeMap::new(),
                    path: None,
                    // Absent versus empty object: this profile authors none.
                    extra: None,
                    concurrency: None,
                },
            ),
        ]),
        agent: AgentConfig {
            env: BTreeMap::from([
                ("AGENT_TOKEN".to_owned(), "agent-literal".to_owned()),
                ("ZED".to_owned(), "z-literal".to_owned()),
            ]),
            kind: AgentKind::Native,
            preset: Some(AgentPreset::AiperfShellEditorV1),
            limits: LimitsConfig {
                model_calls: Some(200),
                wall_time_seconds: Some(1_800.5),
                command_timeout_seconds: Some(60.25),
                context_tokens: Some(32_768),
                enable_summarize: Some(true),
                proactive_summarization_threshold: Some(8_000),
                response_allocation_bytes: Some(1_048_576),
                // Authored above the serial default so the round-trip proves the
                // comparability input survives the process boundary; a default
                // would be indistinguishable from the field being dropped.
                max_parallel_tool_calls: Some(4),
            },
            sampling: Some(SamplingConfig {
                temperature: Some(0.5),
                max_output_tokens: Some(4_096),
            }),
            // Delegation enables the echo preset's built-in delegate tool; the
            // aiperf-shell presets have none, so the instruction case owns it.
            delegation: None,
            command: None,
            model_binding: None,
            provider: None,
            version: None,
        },
        verifier: VerifierConfig {
            env: BTreeMap::from([("VERIFIER_TOKEN".to_owned(), "verifier-literal".to_owned())]),
        },
        task_environment: BTreeMap::from([
            ("HARBOR_HOST_TOKEN".to_owned(), secret("host-literal")),
            ("OTHER".to_owned(), secret("other-literal")),
        ]),
        sandbox: Some(SandboxConfig {
            extra_docker_compose: vec![PathBuf::from("compose/a.yaml")],
            force_build: true,
            // A Harbor dataset admits only the backend-agnostic sandbox fields:
            // the image/workdir/backend overrides belong to the local and Git
            // cases below, and the Kubernetes placement has its own case.
            image: None,
            workdir: None,
            kubernetes: None,
            backend: SandboxBackend::Auto,
            verify: VerifyMode::Fresh,
            verifier_egress: VerifierEgress::OfflinePrewarmed,
            // Lock provenance: only a Harbor dataset has a lock to record.
            image_ledger: Some(PathBuf::from("images.jsonl")),
            source_cache: Some(PathBuf::from("cache/sources")),
            // A Docker-daemon acquisition posture, like the ledger: a local or
            // Git task's acquisition is already daemon-local.
            offline_images: Some(true),
        }),
        run: Some(RunConfig {
            repetitions: 3,
            order: RunOrder::Interleaved,
            seed: 42,
            retry: RetryConfig {
                max_trials: 5,
                model_call_max_attempts: std::num::NonZeroU32::new(4).expect("nonzero"),
            },
            concurrency: ConcurrencyConfig {
                trials: PoolSize::Fixed(8),
                verifiers: PoolSize::Auto,
                docker_ops: 4,
            },
            budgets: Some(BudgetConfig {
                policy: Some(aiperf_eval::model::wire::budget::BudgetPolicy::ReadyV2),
                admission_wait_seconds: Some(600.0),
                agent_provision_seconds: Some(120.5),
                verifier_provision_seconds: Some(90.25),
            }),
            timeout_multipliers: Some(TimeoutMultipliers {
                general: Some(1.5),
                agent: Some(2.0),
                verifier: Some(1.25),
                agent_setup: Some(1.0),
                environment_build: Some(3.0),
            }),
        }),
        // The model listener is refused for a native agent, so the
        // external case owns the capture section.
        capture: None,
    }
}

/// The other enum variants: a local, a Git, an Open Lab and an instruction
/// dataset, an external agent with an authored argv, and a Docker sandbox.
fn other_variants() -> Vec<Case> {
    let base = || EvalRunConfig {
        schema: "aiperf.eval/1".to_owned(),
        dataset: DatasetConfig::Local {
            path: PathBuf::from("tasks/alpha"),
        },
        endpoint_profiles: BTreeMap::new(),
        agent: AgentConfig {
            env: BTreeMap::new(),
            kind: AgentKind::Native,
            preset: Some(AgentPreset::Echo),
            limits: LimitsConfig {
                model_calls: Some(1),
                ..LimitsConfig::default()
            },
            sampling: Some(SamplingConfig {
                temperature: None,
                max_output_tokens: None,
            }),
            delegation: None,
            command: None,
            model_binding: None,
            provider: None,
            version: None,
        },
        verifier: VerifierConfig::default(),
        task_environment: BTreeMap::new(),
        sandbox: None,
        run: None,
        capture: None,
    };

    let git = EvalRunConfig {
        sandbox: Some(local_sandbox()),
        agent: shell_agent(),
        endpoint_profiles: one_chat_profile(),
        dataset: DatasetConfig::Git {
            // Authored validation already refuses URL credentials here, so the
            // case exercises the whole-string carriage, not a credential.
            repository: "https://example.invalid/tasks.git".to_owned(),
            revision: "a".repeat(40),
            path: "tasks/alpha".to_owned(),
        },
        ..base()
    };
    let openlab = EvalRunConfig {
        sandbox: Some(local_sandbox()),
        agent: shell_agent(),
        endpoint_profiles: one_chat_profile(),
        dataset: DatasetConfig::Openlab {
            overlay: PathBuf::from("overlays/live"),
            tasks: vec!["alpha".to_owned()],
        },
        ..base()
    };
    let instruction = EvalRunConfig {
        endpoint_profiles: one_chat_profile(),
        dataset: DatasetConfig::Instruction {
            instruction: "Solve alpha\nsee https://user:token@example.invalid/\n".to_owned(),
        },
        agent: AgentConfig {
            delegation: Some(DelegationConfig {
                max_depth: 2,
                max_live: 3,
                max_total: 9,
                child_model_calls: 50,
            }),
            ..base().agent
        },
        ..base()
    };
    let external_provider = EvalRunConfig {
        dataset: external_dataset(),
        endpoint_profiles: one_chat_profile(),
        agent: AgentConfig {
            env: BTreeMap::new(),
            kind: AgentKind::External,
            preset: None,
            limits: LimitsConfig {
                wall_time_seconds: Some(900.0),
                ..LimitsConfig::default()
            },
            sampling: None,
            delegation: None,
            // An installed provider builds the command itself, so the authored
            // argv belongs to the binding case below.
            command: None,
            model_binding: None,
            provider: Some(ExternalAgentProvider::Codex),
            version: Some("1.2.3".to_owned()),
        },
        sandbox: Some(external_sandbox()),
        ..base()
    };

    // A keyless binding instead of an installed provider: the authored model
    // refuses the two together, so each needs its own case.
    let external_claude = EvalRunConfig {
        agent: AgentConfig {
            env: BTreeMap::new(),
            kind: AgentKind::External,
            preset: None,
            limits: LimitsConfig {
                wall_time_seconds: Some(900.0),
                ..LimitsConfig::default()
            },
            sampling: None,
            delegation: None,
            command: None,
            model_binding: None,
            provider: Some(ExternalAgentProvider::ClaudeCode),
            version: Some("2.0.0".to_owned()),
        },
        endpoint_profiles: messages_profile(),
        ..external_provider_case()
    };
    let external_pi = EvalRunConfig {
        agent: AgentConfig {
            env: BTreeMap::new(),
            kind: AgentKind::External,
            preset: None,
            limits: LimitsConfig {
                wall_time_seconds: Some(900.0),
                ..LimitsConfig::default()
            },
            sampling: None,
            delegation: None,
            command: None,
            model_binding: None,
            provider: Some(ExternalAgentProvider::Pi),
            version: None,
        },
        ..external_provider_case()
    };

    let external_binding = EvalRunConfig {
        dataset: external_dataset(),
        agent: AgentConfig {
            env: BTreeMap::new(),
            kind: AgentKind::External,
            preset: None,
            limits: LimitsConfig {
                wall_time_seconds: Some(900.0),
                ..LimitsConfig::default()
            },
            sampling: None,
            delegation: None,
            command: Some(vec!["agent".to_owned(), "run".to_owned()]),
            model_binding: Some(PathBuf::from("binding.toml")),
            provider: None,
            version: None,
        },
        endpoint_profiles: keyless_profile(),
        sandbox: Some(external_sandbox()),
        ..base()
    };

    let kubernetes_sandbox = EvalRunConfig {
        // Kubernetes placement requires the newer schema.
        schema: "aiperf.eval/2".to_owned(),
        agent: shell_agent(),
        endpoint_profiles: one_chat_profile(),
        sandbox: Some(SandboxConfig {
            extra_docker_compose: Vec::new(),
            force_build: false,
            image: None,
            workdir: None,
            kubernetes: Some(KubernetesSandboxConfig {
                context: "kind-aiperf".to_owned(),
                namespace: "aiperf-eval".to_owned(),
                helper: HelperImageIdentity {
                    image: registry_image("registry.example/helper"),
                    binary_sha256: "3".repeat(64),
                },
                prepared_images: PathBuf::from("images.jsonl"),
                image_pull_secrets: vec!["pull-a".to_owned(), "pull-b".to_owned()],
                dind_image: Some(registry_image("registry.example/dind")),
                image_publication: Some(ImagePublicationConfig {
                    repository: "registry.example/team/images".to_owned(),
                    credentials: PathBuf::from("docker-auths.json"),
                }),
            }),
            backend: SandboxBackend::Kubernetes,
            verify: VerifyMode::Authored,
            verifier_egress: VerifierEgress::Authored,
            image_ledger: None,
            source_cache: None,
            offline_images: None,
        }),
        ..base()
    };

    let docker_sandbox = EvalRunConfig {
        agent: shell_agent(),
        endpoint_profiles: one_chat_profile(),
        sandbox: Some(SandboxConfig {
            extra_docker_compose: vec![PathBuf::from("compose/a.yaml")],
            force_build: true,
            image: Some("registry.example/task:authored".to_owned()),
            workdir: Some("/authored".to_owned()),
            kubernetes: None,
            backend: SandboxBackend::Docker,
            verify: VerifyMode::Authored,
            verifier_egress: VerifierEgress::Authored,
            image_ledger: None,
            source_cache: None,
            offline_images: None,
        }),
        ..base()
    };

    let harbor_inplace = EvalRunConfig {
        schema: "aiperf.eval/1".to_owned(),
        dataset: external_dataset(),
        endpoint_profiles: one_chat_profile(),
        agent: shell_agent(),
        verifier: VerifierConfig::default(),
        task_environment: BTreeMap::new(),
        sandbox: Some(SandboxConfig {
            extra_docker_compose: Vec::new(),
            force_build: false,
            image: None,
            workdir: None,
            kubernetes: None,
            backend: SandboxBackend::Auto,
            verify: VerifyMode::InPlace,
            verifier_egress: VerifierEgress::None,
            image_ledger: None,
            source_cache: None,
            offline_images: None,
        }),
        run: None,
        capture: None,
    };

    vec![
        Case {
            name: "git",
            config: git,
        },
        Case {
            name: "harbor_inplace",
            config: harbor_inplace,
        },
        Case {
            name: "docker_sandbox",
            config: docker_sandbox,
        },
        Case {
            name: "kubernetes_sandbox",
            config: kubernetes_sandbox,
        },
        Case {
            name: "openlab",
            config: openlab,
        },
        Case {
            name: "instruction",
            config: instruction,
        },
        Case {
            name: "external_provider",
            config: external_provider,
        },
        Case {
            name: "external_binding",
            config: external_binding,
        },
        Case {
            name: "external_claude_code",
            config: external_claude,
        },
        Case {
            name: "external_pi",
            config: external_pi,
        },
    ]
}

/// The shared dataset, profiles and sandbox for the provider cases.
fn external_provider_case() -> EvalRunConfig {
    EvalRunConfig {
        schema: "aiperf.eval/1".to_owned(),
        dataset: external_dataset(),
        endpoint_profiles: one_chat_profile(),
        agent: AgentConfig {
            env: BTreeMap::new(),
            kind: AgentKind::External,
            preset: None,
            limits: LimitsConfig {
                wall_time_seconds: Some(900.0),
                ..LimitsConfig::default()
            },
            sampling: None,
            delegation: None,
            command: None,
            model_binding: None,
            provider: Some(ExternalAgentProvider::Codex),
            version: None,
        },
        verifier: VerifierConfig::default(),
        task_environment: BTreeMap::new(),
        sandbox: Some(external_sandbox()),
        run: None,
        capture: Some(CaptureConfig { raw: Some(false) }),
    }
}

/// The external-agent cases' shared Harbor dataset.
fn external_dataset() -> DatasetConfig {
    DatasetConfig::Harbor {
        lock: PathBuf::from("locks/harbor.json"),
        repositories: BTreeMap::new(),
        fetch: false,
        max_source_bytes: u64::MAX,
        max_source_entries: usize::MAX,
        visibility: DatasetVisibility::Private,
        tasks: vec!["alpha".to_owned()],
        selected_ordinals: None,
    }
}

/// The single chat profile the local, Git, Open Lab and instruction cases
/// need: an `aiperf.eval/1` non-Harbor dataset runs exactly one.
fn one_chat_profile() -> BTreeMap<String, EndpointProfileConfig> {
    BTreeMap::from([(
        "bf16".to_owned(),
        EndpointProfileConfig {
            endpoint_id: "chat".to_owned(),
            urls: vec!["https://example.invalid/v1".to_owned()],
            model: "gpt-x".to_owned(),
            streaming: true,
            use_legacy_max_tokens: false,
            api_key_env: Some("OPENAI_API_KEY".to_owned()),
            auth_type: None,
            bearer_token_env: None,
            headers_env: BTreeMap::new(),
            path: None,
            extra: None,
            concurrency: None,
        },
    )])
}

/// The agent a sandboxed local/Git/Open Lab case runs.
///
/// A local or Git task sandbox runs an aiperf-shell preset without delegation;
/// the echo preset belongs to the environment-free instruction case.
fn shell_agent() -> AgentConfig {
    AgentConfig {
        env: BTreeMap::new(),
        kind: AgentKind::Native,
        preset: Some(AgentPreset::AiperfShellV1),
        limits: LimitsConfig {
            model_calls: Some(200),
            ..LimitsConfig::default()
        },
        sampling: Some(SamplingConfig {
            temperature: None,
            max_output_tokens: None,
        }),
        delegation: None,
        command: None,
        model_binding: None,
        provider: None,
        version: None,
    }
}

/// The local/Git/Open Lab cases' shared sandbox.
///
/// A local, Git or Open Lab dataset requires a sandbox section; the image,
/// workdir and explicit backend overrides belong to the dedicated Docker case,
/// and an Open Lab dataset refuses the backend override outright.
fn local_sandbox() -> SandboxConfig {
    SandboxConfig {
        extra_docker_compose: Vec::new(),
        force_build: false,
        image: None,
        workdir: None,
        kubernetes: None,
        backend: SandboxBackend::Auto,
        verify: VerifyMode::Authored,
        verifier_egress: VerifierEgress::Authored,
        image_ledger: None,
        source_cache: None,
        offline_images: None,
    }
}

/// The messages-typed profile the Claude Code provider's capture needs.
///
/// The listener replay counts only the paths its CLI actually posts, so the
/// provider's endpoint type must match.
fn messages_profile() -> BTreeMap<String, EndpointProfileConfig> {
    let mut profiles = one_chat_profile();
    for profile in profiles.values_mut() {
        profile.endpoint_id = "messages".to_owned();
        profile.use_legacy_max_tokens = false;
        // The CLI joins `/v1/messages` onto the base URL, so the base is the
        // origin rather than the chat dialect's `/v1` prefix.
        profile.urls = vec!["https://example.invalid".to_owned()];
    }
    profiles
}

/// The keyless profile a keyless external agent binds.
///
/// An upstream key never enters a third-party agent's sandbox, so the authored
/// model refuses a profile that names `api_key_env` there.
fn keyless_profile() -> BTreeMap<String, EndpointProfileConfig> {
    let mut profiles = one_chat_profile();
    for profile in profiles.values_mut() {
        profile.api_key_env = None;
    }
    profiles
}

/// The external-agent cases' shared sandbox.
///
/// A Harbor dataset refuses the backend override, so this takes the auto
/// backend; the explicit backend belongs to the Docker case.
fn external_sandbox() -> SandboxConfig {
    SandboxConfig {
        extra_docker_compose: Vec::new(),
        force_build: false,
        image: None,
        workdir: None,
        kubernetes: None,
        backend: SandboxBackend::Auto,
        verify: VerifyMode::Authored,
        verifier_egress: VerifierEgress::Authored,
        image_ledger: None,
        source_cache: None,
        offline_images: Some(false),
    }
}

/// A default-derived document: every defaulted authored field takes its serde
/// default, so changing one cannot leave a mirror default silently active.
///
/// Decoded as JSON rather than YAML because this crate does not depend on a
/// YAML parser; serde applies the same authored defaults in either format.
fn default_derived() -> EvalRunConfig {
    let document = json!({
        "schema": "aiperf.eval/1",
        "dataset": {"kind": "harbor", "lock": "locks/harbor.json", "tasks": ["alpha"]},
        "endpoint_profiles": {
            "bf16": {
                "urls": ["https://example.invalid/v1"],
                "model": "gpt-x",
                "streaming": true
            }
        },
        "agent": {
            "kind": "native",
            "preset": "aiperf-shell-v1",
            "limits": {"model_calls": 200},
            "sampling": {"temperature": null, "max_output_tokens": null}
        },
        "sandbox": {"verify": "authored"}
    });
    serde_json::from_value(document).expect("the default-derived document decodes strictly")
}

#[test]
fn every_authored_field_lowers_reconstructs_and_compares() {
    let cases: Vec<Case> = std::iter::once(Case {
        name: "kitchen_sink",
        config: kitchen_sink(),
    })
    .chain(other_variants())
    .chain(std::iter::once(Case {
        name: "default_derived",
        config: default_derived(),
    }))
    .collect();

    for case in cases {
        // The authored model must admit the document before it is lowered, and
        // the reconstruction must still admit it: a fixture the authored
        // validator refuses proves nothing about the projection.
        case.config
            .validate()
            .unwrap_or_else(|error| panic!("{}: authored validation: {error}", case.name));
        let projection = lower(
            &case.config,
            Path::new("/work/eval-run"),
            Path::new("/work"),
        )
        .unwrap_or_else(|error| panic!("{}: lowering: {error}", case.name));
        let request = request_for(&projection);
        let encoded = request.encode().expect("the projection encodes");
        let decoded = decode_eval_run_request(encoded.as_bytes()).expect("the projection decodes");
        assert_eq!(
            decoded, request,
            "{}: the wire projection is not round-trip stable",
            case.name
        );
        // The private values travel out-of-band, exactly as the handoff does,
        // so the child reconstructs from the decoded DTO plus those values.
        let decoded_projection = projection_of(&decoded, projection.private.clone());
        let rebuilt = reconstruct(&decoded_projection).expect("the projection reconstructs");
        rebuilt
            .validate()
            .unwrap_or_else(|error| panic!("{}: reconstructed validation: {error}", case.name));
        compare(&case.config, &rebuilt, case.name);
    }
}

/// The request one lowered projection produces, with the surface fields the
/// gate does not exercise held constant.
fn request_for(projection: &EvalRunProjection) -> EvalRunRequestV2 {
    EvalRunRequestV2 {
        protocol_version: 2,
        session_id: "session-gate".to_owned(),
        intent: EvalRunIntentV2::Run(
            aiperf_eval::model::wire::eval_run::request::EvalRunFreshIntentV2 {
                source:
                    aiperf_eval::model::wire::eval_run::request::EvalRunAuthoredSourceV2::Document,
                execution: projection.fields.clone(),
                task_environment: projection.task_environment.clone(),
                private_inputs: projection.private_inputs.clone(),
            },
        ),
        run_dir_ref: Some(
            aiperf_eval::model::wire::eval_run::request::EvalRunTokenV2::new("run-dir")
                .expect("a valid token"),
        ),
        base_ref: Some(
            aiperf_eval::model::wire::eval_run::request::EvalRunTokenV2::new("base")
                .expect("a valid token"),
        ),
        presentation: aiperf_eval::model::wire::eval_run::request::EvalRunPresentationV2 {
            ui: aiperf_eval::model::wire::eval_run::request::EvalRunUiV2::Simple,
            is_explicit: false,
        },
        web: false,
    }
}

/// The projection a decoded request carries, plus the private values the
/// handoff carries alongside it.
fn projection_of(
    request: &EvalRunRequestV2,
    private: Vec<EvalRunPrivateValue>,
) -> EvalRunProjection {
    let EvalRunIntentV2::Run(intent) = &request.intent else {
        panic!("the gate builds fresh intents");
    };
    EvalRunProjection {
        fields: intent.execution.clone(),
        run_dir: request
            .run_dir_ref
            .clone()
            .expect("the gate mints a run-dir reference"),
        base: request
            .base_ref
            .clone()
            .expect("the gate mints a base reference"),
        task_environment: intent.task_environment.clone(),
        private_inputs: intent.private_inputs.clone(),
        private,
    }
}

#[test]
fn the_private_handoff_carries_every_declared_reference() {
    let config = kitchen_sink();
    let projection = lower(&config, Path::new("/work/eval-run"), Path::new("/work"))
        .expect("the kitchen sink lowers");
    let mut keys: Vec<String> = projection
        .private
        .iter()
        .map(private_key)
        .collect::<Vec<_>>();
    let declared: Vec<String> = projection
        .private_inputs
        .iter()
        .map(reference_key)
        .collect();
    keys.sort();
    let mut sorted_declared = declared.clone();
    sorted_declared.sort();
    assert_eq!(
        keys, sorted_declared,
        "every declared reference must have exactly one private value"
    );

    // The values are the authored ones, not masked text.
    assert!(projection.private.iter().any(|value| matches!(
        value,
        EvalRunPrivateValue::Environment { value, .. }
            if value.as_deref() == Some("agent-literal")
    )));
    assert!(projection.private.iter().any(|value| matches!(
        value,
        EvalRunPrivateValue::ProfileUrls { urls, .. }
            if urls.first().is_some_and(|url| url.contains("user:token"))
    )));
    assert!(projection.private.iter().any(|value| matches!(
        value,
        EvalRunPrivateValue::DatasetRepositories { repositories }
            if repositories.keys().any(|key| key.contains("user:token"))
    )));
    assert!(projection.private.iter().any(|value| matches!(
        value,
        EvalRunPrivateValue::EndpointExtra { value, .. }
            if value.get("vendor_nested") == Some(&json!({"deep": [1, 2, {"leaf": null}]}))
    )));

    // A credential slot is declared but carries no authored value: the authored
    // model holds only the variable name, and this pure adapter performs no
    // credential lookup, so the CLI's resolution fills it.
    assert!(projection.private.iter().any(|value| matches!(
        value,
        EvalRunPrivateValue::Environment {
            phase: EvalRunPrivatePhaseV2::Credential,
            value: None,
            ..
        }
    )));

    // The wire projection carries none of them.
    let encoded = request_for(&projection).encode().expect("encodes");
    for literal in [
        "agent-literal",
        "verifier-literal",
        "host-literal",
        "user:token",
        "argv-literal",
    ] {
        assert!(
            !encoded.contains(literal),
            "{literal} must not appear on the wire"
        );
    }
}

#[test]
fn the_handoff_restores_the_runtime_only_task_environment() {
    let config = kitchen_sink();
    let projection = lower(&config, Path::new("/work/eval-run"), Path::new("/work"))
        .expect("the kitchen sink lowers");
    let restored = reconstruct_task_environment(&projection.task_environment, &projection.private)
        .expect("the task environment reconstructs");
    assert_eq!(
        restored.get("HARBOR_HOST_TOKEN").map(SecretValue::exposed),
        Some("host-literal")
    );
    assert_eq!(
        restored.get("OTHER").map(SecretValue::exposed),
        Some("other-literal")
    );
}

#[test]
fn a_reference_without_a_value_is_refused() {
    let config = kitchen_sink();
    let mut projection = lower(&config, Path::new("/work/eval-run"), Path::new("/work"))
        .expect("the kitchen sink lowers");
    projection.private.clear();
    assert!(
        reconstruct(&projection).is_err(),
        "a declared reference with no value must be refused"
    );

    let mut projection = lower(&config, Path::new("/work/eval-run"), Path::new("/work"))
        .expect("the kitchen sink lowers");
    projection.private.push(EvalRunPrivateValue::GitRepository {
        repository: "https://example.invalid/extra.git".to_owned(),
    });
    assert!(
        reconstruct(&projection).is_err(),
        "an unreferenced private value must be refused"
    );
}

// ---- the exhaustive authored comparison ------------------------------------

fn private_key(value: &EvalRunPrivateValue) -> String {
    match value {
        EvalRunPrivateValue::Environment {
            phase,
            name,
            endpoint_profile_id,
            ..
        } => match endpoint_profile_id {
            Some(id) => format!("environment:{}:{}:{name}", phase.as_str(), id.as_str()),
            None => format!("environment:{}:{name}", phase.as_str()),
        },
        EvalRunPrivateValue::EndpointExtra {
            endpoint_profile_id,
            ..
        } => format!("endpoint_extra:{}", endpoint_profile_id.as_str()),
        EvalRunPrivateValue::ProfileUrls {
            endpoint_profile_id,
            ..
        } => format!("urls:{}", endpoint_profile_id.as_str()),
        EvalRunPrivateValue::GitRepository { .. } => "git_repository".to_owned(),
        EvalRunPrivateValue::DatasetRepositories { .. } => "dataset_repositories".to_owned(),
        EvalRunPrivateValue::AgentCommand { .. } => "agent_command".to_owned(),
        EvalRunPrivateValue::DatasetInstruction { .. } => "dataset_instruction".to_owned(),
        EvalRunPrivateValue::ProfileModel {
            endpoint_profile_id,
            ..
        } => format!("profile_model:{}", endpoint_profile_id.as_str()),
        EvalRunPrivateValue::ProfilePath {
            endpoint_profile_id,
            ..
        } => format!("profile_path:{}", endpoint_profile_id.as_str()),
        EvalRunPrivateValue::SandboxImage { .. } => "sandbox_image".to_owned(),
        EvalRunPrivateValue::Field { field, .. } => format!("field:{}", field.as_str()),
    }
}

fn reference_key(
    reference: &aiperf_eval::model::wire::eval_run::request::EvalRunPrivateInputRefV2,
) -> String {
    use aiperf_eval::model::wire::eval_run::request::EvalRunPrivateInputRefV2 as Ref;
    match reference {
        Ref::Environment {
            phase,
            name,
            endpoint_profile_id,
        } => match endpoint_profile_id {
            Some(id) => format!("environment:{}:{}:{name}", phase.as_str(), id.as_str()),
            None => format!("environment:{}:{name}", phase.as_str()),
        },
        Ref::EndpointExtra {
            endpoint_profile_id,
        } => format!("endpoint_extra:{}", endpoint_profile_id.as_str()),
        Ref::ProfileUrls {
            endpoint_profile_id,
        } => format!("urls:{}", endpoint_profile_id.as_str()),
        Ref::GitRepository => "git_repository".to_owned(),
        Ref::DatasetRepositories => "dataset_repositories".to_owned(),
        Ref::AgentCommand => "agent_command".to_owned(),
        Ref::DatasetInstruction => "dataset_instruction".to_owned(),
        Ref::ProfileModel {
            endpoint_profile_id,
        } => format!("profile_model:{}", endpoint_profile_id.as_str()),
        Ref::ProfilePath {
            endpoint_profile_id,
        } => format!("profile_path:{}", endpoint_profile_id.as_str()),
        Ref::SandboxImage => "sandbox_image".to_owned(),
        Ref::Field { field } => format!("field:{}", field.as_str()),
        Ref::AuthoredDocument { sha256 } => format!("authored_document:{sha256}"),
    }
}

/// Compare two authored configurations field by field.
///
/// Every struct is destructured without `..` and every enum is matched without
/// a wildcard arm, so an added authored field or variant fails compilation here
/// until it is explicitly compared.
fn compare(a: &EvalRunConfig, b: &EvalRunConfig, case: &str) {
    let EvalRunConfig {
        schema,
        dataset,
        endpoint_profiles,
        agent,
        verifier,
        task_environment,
        sandbox,
        run,
        capture,
    } = a;
    let EvalRunConfig {
        schema: schema_b,
        dataset: dataset_b,
        endpoint_profiles: endpoint_profiles_b,
        agent: agent_b,
        verifier: verifier_b,
        task_environment: task_environment_b,
        sandbox: sandbox_b,
        run: run_b,
        capture: capture_b,
    } = b;
    assert_eq!(schema, schema_b, "{case}: schema");
    compare_dataset(dataset, dataset_b, case);
    assert_eq!(
        endpoint_profiles.keys().collect::<Vec<_>>(),
        endpoint_profiles_b.keys().collect::<Vec<_>>(),
        "{case}: endpoint profile ids and order"
    );
    for (id, profile) in endpoint_profiles {
        compare_endpoint_profile(
            profile,
            endpoint_profiles_b.get(id).expect("the same profile id"),
            case,
        );
    }
    compare_agent(agent, agent_b, case);
    compare_verifier(verifier, verifier_b, case);
    assert_eq!(
        task_environment.keys().collect::<Vec<_>>(),
        task_environment_b.keys().collect::<Vec<_>>(),
        "{case}: task environment names"
    );
    for (name, value) in task_environment {
        assert_eq!(
            value.exposed(),
            task_environment_b
                .get(name)
                .expect("the same variable")
                .exposed(),
            "{case}: task environment value {name}"
        );
    }
    match (sandbox, sandbox_b) {
        (Some(a), Some(b)) => compare_sandbox(a, b, case),
        (None, None) => {}
        _ => panic!("{case}: sandbox presence"),
    }
    match (run, run_b) {
        (Some(a), Some(b)) => compare_run(a, b, case),
        (None, None) => {}
        _ => panic!("{case}: run presence"),
    }
    match (capture, capture_b) {
        (Some(a), Some(b)) => compare_capture(a, b, case),
        (None, None) => {}
        _ => panic!("{case}: capture presence"),
    }
}

fn compare_dataset(a: &DatasetConfig, b: &DatasetConfig, case: &str) {
    match (a, b) {
        (DatasetConfig::Local { path }, DatasetConfig::Local { path: path_b }) => {
            assert_eq!(path, path_b, "{case}: dataset.path")
        }
        (
            DatasetConfig::Git {
                repository,
                revision,
                path,
            },
            DatasetConfig::Git {
                repository: repository_b,
                revision: revision_b,
                path: path_b,
            },
        ) => {
            assert_eq!(repository, repository_b, "{case}: dataset.repository");
            assert_eq!(revision, revision_b, "{case}: dataset.revision");
            assert_eq!(path, path_b, "{case}: dataset.path");
        }
        (
            DatasetConfig::Instruction { instruction },
            DatasetConfig::Instruction {
                instruction: instruction_b,
            },
        ) => assert_eq!(instruction, instruction_b, "{case}: dataset.instruction"),
        (
            DatasetConfig::Openlab { overlay, tasks },
            DatasetConfig::Openlab {
                overlay: overlay_b,
                tasks: tasks_b,
            },
        ) => {
            assert_eq!(overlay, overlay_b, "{case}: dataset.overlay");
            assert_eq!(tasks, tasks_b, "{case}: dataset.tasks");
        }
        (
            DatasetConfig::Harbor {
                lock,
                repositories,
                fetch,
                max_source_bytes,
                max_source_entries,
                visibility,
                tasks,
                selected_ordinals,
            },
            DatasetConfig::Harbor {
                lock: lock_b,
                repositories: repositories_b,
                fetch: fetch_b,
                max_source_bytes: max_source_bytes_b,
                max_source_entries: max_source_entries_b,
                visibility: visibility_b,
                tasks: tasks_b,
                selected_ordinals: selected_ordinals_b,
            },
        ) => {
            assert_eq!(lock, lock_b, "{case}: dataset.lock");
            assert_eq!(
                repositories.keys().collect::<Vec<_>>(),
                repositories_b.keys().collect::<Vec<_>>(),
                "{case}: dataset.repositories keys and order"
            );
            for (url, path) in repositories {
                assert_eq!(
                    path,
                    repositories_b.get(url).expect("the same repository key"),
                    "{case}: dataset.repositories path for {url}"
                );
            }
            assert_eq!(fetch, fetch_b, "{case}: dataset.fetch");
            assert_eq!(
                max_source_bytes, max_source_bytes_b,
                "{case}: dataset.max_source_bytes"
            );
            assert_eq!(
                max_source_entries, max_source_entries_b,
                "{case}: dataset.max_source_entries"
            );
            assert_eq!(visibility, visibility_b, "{case}: dataset.visibility");
            assert_eq!(tasks, tasks_b, "{case}: dataset.tasks");
            assert_eq!(
                selected_ordinals, selected_ordinals_b,
                "{case}: dataset.selected_ordinals"
            );
        }
        _ => panic!("{case}: dataset variant"),
    }
}

fn compare_endpoint_profile(a: &EndpointProfileConfig, b: &EndpointProfileConfig, case: &str) {
    let EndpointProfileConfig {
        endpoint_id,
        urls,
        model: _,
        streaming,
        use_legacy_max_tokens,
        api_key_env,
        auth_type,
        bearer_token_env,
        headers_env,
        path: _,
        extra,
        concurrency,
    } = a;
    let EndpointProfileConfig {
        endpoint_id: endpoint_id_b,
        urls: urls_b,
        model: _,
        streaming: streaming_b,
        use_legacy_max_tokens: use_legacy_max_tokens_b,
        api_key_env: api_key_env_b,
        auth_type: auth_type_b,
        bearer_token_env: bearer_token_env_b,
        headers_env: headers_env_b,
        path: _,
        extra: extra_b,
        concurrency: concurrency_b,
    } = b;
    assert_eq!(endpoint_id, endpoint_id_b, "{case}: profile.type");
    assert_eq!(urls, urls_b, "{case}: profile.urls and order");
    assert_eq!(streaming, streaming_b, "{case}: profile.streaming");
    assert_eq!(
        use_legacy_max_tokens, use_legacy_max_tokens_b,
        "{case}: profile.use_legacy_max_tokens"
    );
    assert_eq!(api_key_env, api_key_env_b, "{case}: profile.api_key_env");
    assert_eq!(auth_type, auth_type_b, "{case}: profile.auth_type");
    assert_eq!(
        bearer_token_env, bearer_token_env_b,
        "{case}: profile.bearer_token_env"
    );
    assert_eq!(headers_env, headers_env_b, "{case}: profile.headers_env");
    assert_eq!(extra, extra_b, "{case}: profile.extra types and values");
    assert_eq!(concurrency, concurrency_b, "{case}: profile.concurrency");
}

fn compare_agent(a: &AgentConfig, b: &AgentConfig, case: &str) {
    let AgentConfig {
        env,
        kind,
        preset,
        limits,
        sampling,
        delegation,
        command,
        model_binding,
        provider,
        version,
    } = a;
    let AgentConfig {
        env: env_b,
        kind: kind_b,
        preset: preset_b,
        limits: limits_b,
        sampling: sampling_b,
        delegation: delegation_b,
        command: command_b,
        model_binding: model_binding_b,
        provider: provider_b,
        version: version_b,
    } = b;
    assert_eq!(env, env_b, "{case}: agent.env");
    assert_eq!(kind, kind_b, "{case}: agent.kind");
    assert_eq!(preset, preset_b, "{case}: agent.preset");
    compare_limits(limits, limits_b, case);
    match (sampling, sampling_b) {
        (Some(a), Some(b)) => compare_sampling(a, b, case),
        (None, None) => {}
        _ => panic!("{case}: agent.sampling presence"),
    }
    match (delegation, delegation_b) {
        (Some(a), Some(b)) => compare_delegation(a, b, case),
        (None, None) => {}
        _ => panic!("{case}: agent.delegation presence"),
    }
    assert_eq!(command, command_b, "{case}: agent.command and order");
    assert_eq!(
        model_binding, model_binding_b,
        "{case}: agent.model_binding"
    );
    assert_eq!(provider, provider_b, "{case}: agent.provider");
    assert_eq!(version, version_b, "{case}: agent.version");
}

fn compare_limits(a: &LimitsConfig, b: &LimitsConfig, case: &str) {
    let LimitsConfig {
        model_calls,
        wall_time_seconds,
        command_timeout_seconds,
        context_tokens,
        enable_summarize,
        proactive_summarization_threshold,
        response_allocation_bytes,
        max_parallel_tool_calls,
    } = a;
    let LimitsConfig {
        model_calls: model_calls_b,
        wall_time_seconds: wall_time_seconds_b,
        command_timeout_seconds: command_timeout_seconds_b,
        context_tokens: context_tokens_b,
        enable_summarize: enable_summarize_b,
        proactive_summarization_threshold: proactive_summarization_threshold_b,
        response_allocation_bytes: response_allocation_bytes_b,
        max_parallel_tool_calls: max_parallel_tool_calls_b,
    } = b;
    assert_eq!(model_calls, model_calls_b, "{case}: limits.model_calls");
    assert_eq!(
        wall_time_seconds, wall_time_seconds_b,
        "{case}: limits.wall_time_seconds"
    );
    assert_eq!(
        command_timeout_seconds, command_timeout_seconds_b,
        "{case}: limits.command_timeout_seconds"
    );
    assert_eq!(
        context_tokens, context_tokens_b,
        "{case}: limits.context_tokens"
    );
    assert_eq!(
        enable_summarize, enable_summarize_b,
        "{case}: limits.enable_summarize"
    );
    assert_eq!(
        proactive_summarization_threshold, proactive_summarization_threshold_b,
        "{case}: limits.proactive_summarization_threshold"
    );
    assert_eq!(
        response_allocation_bytes, response_allocation_bytes_b,
        "{case}: limits.response_allocation_bytes"
    );
    assert_eq!(
        max_parallel_tool_calls, max_parallel_tool_calls_b,
        "{case}: limits.max_parallel_tool_calls"
    );
}

fn compare_sampling(a: &SamplingConfig, b: &SamplingConfig, case: &str) {
    let SamplingConfig {
        temperature,
        max_output_tokens,
    } = a;
    let SamplingConfig {
        temperature: temperature_b,
        max_output_tokens: max_output_tokens_b,
    } = b;
    assert_eq!(temperature, temperature_b, "{case}: sampling.temperature");
    assert_eq!(
        max_output_tokens, max_output_tokens_b,
        "{case}: sampling.max_output_tokens"
    );
}

fn compare_delegation(a: &DelegationConfig, b: &DelegationConfig, case: &str) {
    let DelegationConfig {
        max_depth,
        max_live,
        max_total,
        child_model_calls,
    } = a;
    let DelegationConfig {
        max_depth: max_depth_b,
        max_live: max_live_b,
        max_total: max_total_b,
        child_model_calls: child_model_calls_b,
    } = b;
    assert_eq!(max_depth, max_depth_b, "{case}: delegation.max_depth");
    assert_eq!(max_live, max_live_b, "{case}: delegation.max_live");
    assert_eq!(max_total, max_total_b, "{case}: delegation.max_total");
    assert_eq!(
        child_model_calls, child_model_calls_b,
        "{case}: delegation.child_model_calls"
    );
}

fn compare_verifier(a: &VerifierConfig, b: &VerifierConfig, case: &str) {
    let VerifierConfig { env } = a;
    let VerifierConfig { env: env_b } = b;
    assert_eq!(env, env_b, "{case}: verifier.env");
}

fn compare_sandbox(a: &SandboxConfig, b: &SandboxConfig, case: &str) {
    let SandboxConfig {
        extra_docker_compose,
        force_build,
        image: _,
        workdir,
        kubernetes,
        backend,
        verify,
        verifier_egress,
        image_ledger,
        source_cache,
        offline_images,
    } = a;
    let SandboxConfig {
        extra_docker_compose: extra_docker_compose_b,
        force_build: force_build_b,
        image: _,
        workdir: workdir_b,
        kubernetes: kubernetes_b,
        backend: backend_b,
        verify: verify_b,
        verifier_egress: verifier_egress_b,
        image_ledger: image_ledger_b,
        source_cache: source_cache_b,
        offline_images: offline_images_b,
    } = b;
    assert_eq!(
        extra_docker_compose, extra_docker_compose_b,
        "{case}: sandbox.extra_docker_compose"
    );
    assert_eq!(force_build, force_build_b, "{case}: sandbox.force_build");
    assert_eq!(workdir, workdir_b, "{case}: sandbox.workdir");
    match (kubernetes, kubernetes_b) {
        (Some(a), Some(b)) => compare_kubernetes(a, b, case),
        (None, None) => {}
        _ => panic!("{case}: sandbox.kubernetes presence"),
    }
    assert_eq!(backend, backend_b, "{case}: sandbox.backend");
    assert_eq!(verify, verify_b, "{case}: sandbox.verify");
    assert_eq!(
        verifier_egress, verifier_egress_b,
        "{case}: sandbox.verifier_egress"
    );
    assert_eq!(image_ledger, image_ledger_b, "{case}: sandbox.image_ledger");
    assert_eq!(source_cache, source_cache_b, "{case}: sandbox.source_cache");
    assert_eq!(
        offline_images, offline_images_b,
        "{case}: sandbox.offline_images"
    );
}

fn compare_kubernetes(a: &KubernetesSandboxConfig, b: &KubernetesSandboxConfig, case: &str) {
    let KubernetesSandboxConfig {
        context,
        namespace,
        helper,
        prepared_images,
        image_pull_secrets,
        dind_image,
        image_publication,
    } = a;
    let KubernetesSandboxConfig {
        context: context_b,
        namespace: namespace_b,
        helper: helper_b,
        prepared_images: prepared_images_b,
        image_pull_secrets: image_pull_secrets_b,
        dind_image: dind_image_b,
        image_publication: image_publication_b,
    } = b;
    assert_eq!(context, context_b, "{case}: kubernetes.context");
    assert_eq!(namespace, namespace_b, "{case}: kubernetes.namespace");
    assert_eq!(helper, helper_b, "{case}: kubernetes.helper");
    assert_eq!(
        prepared_images, prepared_images_b,
        "{case}: kubernetes.prepared_images"
    );
    assert_eq!(
        image_pull_secrets, image_pull_secrets_b,
        "{case}: kubernetes.image_pull_secrets"
    );
    assert_eq!(dind_image, dind_image_b, "{case}: kubernetes.dind_image");
    assert_eq!(
        image_publication, image_publication_b,
        "{case}: kubernetes.image_publication"
    );
}

fn compare_run(a: &RunConfig, b: &RunConfig, case: &str) {
    let RunConfig {
        repetitions,
        order,
        seed,
        retry,
        concurrency,
        budgets,
        timeout_multipliers,
    } = a;
    let RunConfig {
        repetitions: repetitions_b,
        order: order_b,
        seed: seed_b,
        retry: retry_b,
        concurrency: concurrency_b,
        budgets: budgets_b,
        timeout_multipliers: timeout_multipliers_b,
    } = b;
    assert_eq!(repetitions, repetitions_b, "{case}: run.repetitions");
    assert_eq!(order, order_b, "{case}: run.order");
    assert_eq!(seed, seed_b, "{case}: run.seed");
    compare_retry(retry, retry_b, case);
    compare_concurrency(concurrency, concurrency_b, case);
    match (budgets, budgets_b) {
        (Some(a), Some(b)) => compare_budget(a, b, case),
        (None, None) => {}
        _ => panic!("{case}: run.budgets presence"),
    }
    match (timeout_multipliers, timeout_multipliers_b) {
        (Some(a), Some(b)) => compare_timeouts(a, b, case),
        (None, None) => {}
        _ => panic!("{case}: run.timeout_multipliers presence"),
    }
}

fn compare_retry(a: &RetryConfig, b: &RetryConfig, case: &str) {
    let RetryConfig {
        max_trials,
        model_call_max_attempts,
    } = a;
    let RetryConfig {
        max_trials: max_trials_b,
        model_call_max_attempts: model_call_max_attempts_b,
    } = b;
    assert_eq!(max_trials, max_trials_b, "{case}: retry.max_trials");
    assert_eq!(
        model_call_max_attempts, model_call_max_attempts_b,
        "{case}: retry.model_call_max_attempts"
    );
}

fn compare_concurrency(a: &ConcurrencyConfig, b: &ConcurrencyConfig, case: &str) {
    let ConcurrencyConfig {
        trials,
        verifiers,
        docker_ops,
    } = a;
    let ConcurrencyConfig {
        trials: trials_b,
        verifiers: verifiers_b,
        docker_ops: docker_ops_b,
    } = b;
    assert_eq!(trials, trials_b, "{case}: concurrency.trials");
    assert_eq!(verifiers, verifiers_b, "{case}: concurrency.verifiers");
    assert_eq!(docker_ops, docker_ops_b, "{case}: concurrency.docker_ops");
}

fn compare_budget(a: &BudgetConfig, b: &BudgetConfig, case: &str) {
    let BudgetConfig {
        policy,
        admission_wait_seconds,
        agent_provision_seconds,
        verifier_provision_seconds,
    } = a;
    let BudgetConfig {
        policy: policy_b,
        admission_wait_seconds: admission_wait_seconds_b,
        agent_provision_seconds: agent_provision_seconds_b,
        verifier_provision_seconds: verifier_provision_seconds_b,
    } = b;
    assert_eq!(policy, policy_b, "{case}: budgets.policy");
    assert_eq!(
        admission_wait_seconds, admission_wait_seconds_b,
        "{case}: budgets.admission_wait_seconds"
    );
    assert_eq!(
        agent_provision_seconds, agent_provision_seconds_b,
        "{case}: budgets.agent_provision_seconds"
    );
    assert_eq!(
        verifier_provision_seconds, verifier_provision_seconds_b,
        "{case}: budgets.verifier_provision_seconds"
    );
}

fn compare_timeouts(a: &TimeoutMultipliers, b: &TimeoutMultipliers, case: &str) {
    let TimeoutMultipliers {
        general,
        agent,
        verifier,
        agent_setup,
        environment_build,
    } = a;
    let TimeoutMultipliers {
        general: general_b,
        agent: agent_b,
        verifier: verifier_b,
        agent_setup: agent_setup_b,
        environment_build: environment_build_b,
    } = b;
    assert_eq!(general, general_b, "{case}: timeouts.general");
    assert_eq!(agent, agent_b, "{case}: timeouts.agent");
    assert_eq!(verifier, verifier_b, "{case}: timeouts.verifier");
    assert_eq!(agent_setup, agent_setup_b, "{case}: timeouts.agent_setup");
    assert_eq!(
        environment_build, environment_build_b,
        "{case}: timeouts.environment_build"
    );
}

fn compare_capture(a: &CaptureConfig, b: &CaptureConfig, case: &str) {
    let CaptureConfig { raw } = a;
    let CaptureConfig { raw: raw_b } = b;
    assert_eq!(raw, raw_b, "{case}: capture.raw");
}
