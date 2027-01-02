// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real preparation, reactor, reconciliation and directory publication coverage.

use super::scripted_engine::zero_delay_host;
use crate::hosted::*;
use std::collections::BTreeMap;
use std::path::Path;

fn prepared() -> PreparedWorkload {
    prepared_with_secret(None)
}

fn prepared_with_secret(secret: Option<&str>) -> PreparedWorkload {
    prepared_with_host(&HostEnvironment::default(), secret)
}

fn prepared_with_host(host: &HostEnvironment, secret: Option<&str>) -> PreparedWorkload {
    let document = serde_json::json!({
        "schemaVersion":"2.0", "randomSeed":17,
        "benchmark":{
            "model":"mock-model",
            "endpoint":{"type":"chat","url":"http://127.0.0.1:8000"},
            "tokenizer":{"name":"builtin"},
            "dataset":{"type":"synthetic","entries":1,"prompts":{"isl":4,"osl":2}},
            "phases":{"type":"concurrency","concurrency":1,"requests":1}
        }
    });
    let mut document = document;
    if let Some(secret) = secret {
        document["benchmark"]["endpoint"]["apiKey"] = secret.into();
    }
    let document = document.to_string();
    prepare(
        AuthoredRun {
            config: ConfigSource::Text(&document),
            overrides: RunOverrides::default(),
        },
        host,
    )
    .unwrap_or_else(|error| panic!("preparation: {error:?}"))
}

fn disclosure() -> HostDisclosure {
    HostDisclosure {
        label: "stand-in engine".into(),
        facts: BTreeMap::from([("weakened".into(), "no physical GPU timing".into())]),
    }
}

fn evidence() -> EngineEvidence {
    EngineEvidence {
        format: "opaque/a4b".into(),
        body: serde_json::json!({"verdict":"NOT A BENCHMARK", "nested":[null, {"x":"β\n"}], "counter":u64::MAX}),
    }
}

fn completed() -> (HostedWorkload, EngineLedgerDigest) {
    complete_prepared(prepared())
}

fn complete_prepared(prepared: PreparedWorkload) -> (HostedWorkload, EngineLedgerDigest) {
    let mut work = prepared.participant(disclosure()).unwrap();
    let batch = work
        .start(
            SimInstant::from_nanos(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    let batch = zero_delay_host(batch, &mut work);
    assert_eq!(batch.submits.len(), 1);
    let request = &batch.submits[0];
    let id = request.id;
    let end = SimInstant::from_nanos(100);
    let mut observations = vec![Observation::Admitted {
        id,
        at: SimInstant::from_nanos(0),
        reused_tokens: 0,
    }];
    for token_id in 0..request.max_output_tokens {
        observations.push(Observation::Token {
            id,
            at: end,
            token_id,
        });
    }
    observations.push(Observation::Terminal {
        id,
        at: end,
        status: TerminalStatus::Completed,
        echo: TerminalEcho {
            arrival: SimInstant::from_nanos(0),
            input_tokens: request.prompt.ids.len() as u32,
        },
        usage: Usage::default(),
        cause: None,
    });
    let output = request.max_output_tokens;
    let step = work
        .step(StepInput {
            now: end,
            observations: &observations,
            halt: None,
        })
        .unwrap();
    let step = zero_delay_host(step, &mut work);
    assert!(step.submits.is_empty());
    assert!(work.is_finished());
    let mut digest = LedgerDigestBuilder::new();
    digest
        .record(id, TerminalStatus::Completed, end, output)
        .unwrap();
    (work, digest.finish())
}

fn names(dir: &Path) -> Vec<String> {
    let mut names: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_str().unwrap().to_owned())
        .collect();
    names.sort();
    names
}

fn json(path: &Path) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn assert_evidence(dir: &Path, prefix: &str) {
    let raw = json(&dir.join(format!("{prefix}engine-evidence.json")));
    assert_eq!(
        raw["Engine evidence (not benchmark)"]["format"],
        evidence().format
    );
    assert_eq!(
        raw["Engine evidence (not benchmark)"]["body"],
        evidence().body
    );
    assert_eq!(raw["simulated"], true);
    assert_eq!(raw["host"]["facts"]["weakened"], "no physical GPU timing");
    assert!(
        raw["records"].is_null(),
        "engine evidence is not a benchmark artifact"
    );
}

fn assert_publication_receipt(publication: &ArtifactPublication, dir: &Path) {
    assert_eq!(publication.paths.len(), 3);
    assert!(
        publication
            .paths
            .iter()
            .all(|path| path.parent() == Some(dir) && path.is_file())
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        assert_eq!(publication.cleanup_deferred.len(), 1);
        let staging = &publication.cleanup_deferred[0];
        assert_eq!(staging.parent(), dir.parent());
        assert!(!publication.paths.contains(staging));
        assert!(
            staging
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with(".aiperf-staging-")
        );
        assert_eq!(staging.metadata().unwrap().mode() & 0o777, 0o700);
        assert_eq!(std::fs::read_dir(staging).unwrap().count(), 0);
    }
    #[cfg(windows)]
    assert!(publication.cleanup_deferred.is_empty());
}

#[test]
fn successful_run_publishes_report_and_separate_verbatim_evidence() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("success");
    let (work, digest) = completed();
    let report = work
        .finish(digest, evidence())
        .unwrap_or_else(|failed| panic!("{:?}", failed.cause));
    let publication = report.write_artifacts(&dir).unwrap();
    assert_publication_receipt(&publication, &dir);
    assert_eq!(
        names(&dir),
        ["engine-evidence.json", "report.json", "report.txt"]
    );
    let raw = json(&dir.join("report.json"));
    assert_eq!(raw["verdict"], "Ok");
    assert_eq!(raw["records"].as_array().unwrap().len(), 1);
    assert_version_stamps(&raw);
    let tie_rule = raw["stamp"]["deadline_tie_rule"].as_str().unwrap();
    assert!(tie_rule.contains("a workload deadline at instant T wins"));
    assert!(tie_rule.contains("unlike live transports"));
    assert!(tie_rule.contains("refused as a host ContractViolation"));
    assert!(!tie_rule.contains("same batch wins"));
    let text = std::fs::read_to_string(dir.join("report.txt")).unwrap();
    assert!(
        text.contains(tie_rule),
        "both artifacts disclose the same guarantee"
    );
    assert_evidence(&dir, "");
}

#[test]
fn reconciliation_failure_publishes_only_failed_artifacts() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("failure");
    let (work, mut digest) = completed();
    digest.output_tokens += 1;
    let failed = work
        .finish(digest, evidence())
        .err()
        .expect("mismatch must fail");
    let publication = failed.report.write_artifacts(&dir).unwrap();
    assert_publication_receipt(&publication, &dir);
    assert_eq!(
        names(&dir),
        [
            "failed-engine-evidence.json",
            "failed-report.json",
            "failed-report.txt"
        ]
    );
    let raw = json(&dir.join("failed-report.json"));
    assert_eq!(raw["verdict"], "failed");
    assert_eq!(raw["reason"], "ledger mismatch");
    assert!(raw["records"].is_null());
    assert_version_stamps(&raw);
    assert_evidence(&dir, "failed-");
}

#[test]
fn abort_keeps_evidence_and_preparation_stamp() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("aborted");
    let failed = prepared()
        .participant(disclosure())
        .unwrap()
        .abort(AbortCause::Host("host stopped".into()), Some(evidence()));
    failed.report.write_artifacts(&dir).unwrap();
    assert_eq!(
        names(&dir),
        [
            "failed-engine-evidence.json",
            "failed-report.json",
            "failed-report.txt"
        ]
    );
    assert_evidence(&dir, "failed-");
    assert!(json(&dir.join("failed-report.json"))["stamp"]["tokenizer_policy"].is_string());
}

#[test]
fn every_rendering_retains_disclosure_and_report_stamp() {
    let (work, digest) = completed();
    let report = work
        .finish(digest, evidence())
        .unwrap_or_else(|failed| panic!("{:?}", failed.cause));
    let raw = report.to_json();
    let stamp = &raw["stamp"];
    assert_eq!(stamp["tokenizer_policy"], "AsAuthored");
    assert!(stamp["tokenizer"].is_string());
    assert!(stamp["prompt_identity"]["length_only_tokens"].is_u64());
    assert!(stamp["ignored_conditions"].is_array());
    assert!(stamp["refused_conditions"].is_array());
    assert!(stamp["weakened_conditions"].is_array());
    let text = report.render_text();
    for label in [
        "SIMULATED",
        "stand-in engine",
        "no physical GPU timing",
        "Tokenizer policy",
        "Prompt identity",
        "deadline",
        "Superseded cancels",
        "Ignored",
        "Refused",
        "Weakened",
        "Truncated",
        "Aborted",
        "Reconciliation",
        "Engine evidence (not benchmark)",
    ] {
        assert!(text.contains(label), "missing {label}: {text}");
    }
}

/// Version stamps are report-wide, so a successful run and every failed run
/// answer "which AIPerf, which embed contract, which metric definitions"
/// identically. Nothing here may depend on the verdict.
fn assert_version_stamps(raw: &serde_json::Value) {
    let stamp = &raw["stamp"];
    assert_eq!(stamp["aiperf_version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(stamp["embed_contract_version"], 1);
    assert_eq!(
        stamp["embed_contract_version"],
        crate::hosted::EMBED_CONTRACT_VERSION
    );
    assert_eq!(
        stamp["metric_definitions_version"],
        aiperf_core::model::metrics::METRIC_DEFINITIONS_VERSION
    );
    assert!(
        stamp["metric_definitions_version"]
            .as_str()
            .is_some_and(|version| version.starts_with("aiperf-metric-definitions.v")),
        "the metric-definitions version must be a versioned native token: {stamp}"
    );
}

fn assert_version_text(text: &str) {
    for line in [
        format!("AIPerf version: {}", env!("CARGO_PKG_VERSION")),
        format!(
            "Embed contract version: {}",
            crate::hosted::EMBED_CONTRACT_VERSION
        ),
        format!(
            "Metric definitions version: {}",
            aiperf_core::model::metrics::METRIC_DEFINITIONS_VERSION
        ),
    ] {
        assert!(text.contains(&line), "missing {line:?}: {text}");
    }
}

#[test]
fn successful_and_failed_reports_stamp_the_same_versions() {
    let (work, digest) = completed();
    let report = work
        .finish(digest, evidence())
        .unwrap_or_else(|failed| panic!("{:?}", failed.cause));
    assert_version_stamps(&report.to_json());
    assert_version_text(&report.render_text());

    // An explicit abort and a reconciliation failure both take the failed path.
    let aborted = prepared()
        .participant(disclosure())
        .unwrap()
        .abort(AbortCause::Host("host stopped".into()), None);
    assert_version_stamps(&aborted.report.to_json());
    assert_version_text(&aborted.report.render_text());

    let (work, mut digest) = completed();
    digest.output_tokens += 1;
    let mismatched = work
        .finish(digest, evidence())
        .err()
        .expect("a ledger mismatch must fail");
    assert_version_stamps(&mismatched.report.to_json());
    assert_version_text(&mismatched.report.render_text());
}

#[test]
fn cache_only_preparation_discloses_no_credential_source() {
    let (work, digest) = completed();
    let report = work
        .finish(digest, evidence())
        .unwrap_or_else(|failed| panic!("{:?}", failed.cause));
    let raw = report.to_json();
    let sources = &raw["stamp"]["credential_sources"];
    assert_eq!(sources["acquisition_policy"], "cache-only");
    assert_eq!(sources["allowed"], serde_json::json!([]));
    assert!(report.render_text().contains("cache-only"));

    // The failed report carries the same policy disclosure.
    let failed = prepared()
        .participant(disclosure())
        .unwrap()
        .abort(AbortCause::Host("host stopped".into()), None);
    let failed_raw = failed.report.to_json();
    assert_eq!(&failed_raw["stamp"]["credential_sources"], sources);
}

/// A network-capable preparation names the credential sources it is allowed to
/// consult and never publishes their material. The isolated child plants a
/// token value in the ambient environment: a report that later starts echoing
/// a resolved credential fails here instead of shipping it.
#[test]
fn network_preparation_discloses_credential_source_names_never_values() {
    const SECRET: &str = "hf-planted-credential-never-publish";
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::network_preparation_discloses_credential_source_names_never_values"
        ),
        &[
            ("HF_TOKEN", Some(SECRET)),
            ("HUGGING_FACE_HUB_TOKEN", None),
            ("HF_TOKEN_PATH", None),
        ],
    ) {
        return;
    }
    let host = HostEnvironment {
        offline: false,
        allowed_credentials: [
            CredentialSource::HuggingFaceTokenEnv,
            CredentialSource::HuggingFaceTokenFile,
            CredentialSource::AwsDefaultChain,
        ]
        .into_iter()
        .collect(),
        ..HostEnvironment::default()
    };
    let (work, digest) = complete_prepared(prepared_with_host(&host, None));
    let report = work
        .finish(digest, evidence())
        .unwrap_or_else(|failed| panic!("{:?}", failed.cause));
    let raw = report.to_json();
    let sources = &raw["stamp"]["credential_sources"];
    assert_eq!(sources["acquisition_policy"], "network");
    assert_eq!(
        sources["allowed"],
        serde_json::json!([
            "hugging_face_token_env",
            "hugging_face_token_file",
            "aws_default_chain",
        ])
    );
    let rendered = format!("{raw}{}", report.render_text());
    assert!(rendered.contains("hugging_face_token_env"), "{rendered}");
    assert!(
        !rendered.contains(SECRET),
        "a credential value must never reach a report: {rendered}"
    );

    let root = tempfile::tempdir().unwrap();
    let destination = root.path().join("network");
    report.write_artifacts(&destination).unwrap();
    for entry in std::fs::read_dir(&destination).unwrap() {
        let bytes = std::fs::read(entry.unwrap().path()).unwrap();
        assert!(
            !String::from_utf8_lossy(&bytes).contains(SECRET),
            "no published artifact may carry a credential value"
        );
    }
}

#[test]
fn existing_destination_is_refused_byte_unchanged() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("existing");
    std::fs::create_dir(&dir).unwrap();
    let sentinel = b"existing report\0\xff";
    std::fs::write(dir.join("report.json"), sentinel).unwrap();
    let (work, digest) = completed();
    let report = work
        .finish(digest, evidence())
        .unwrap_or_else(|f| panic!("{:?}", f.cause));
    let error = report.write_artifacts(&dir).unwrap_err();
    #[cfg(unix)]
    {
        let cause = std::error::Error::source(&error).unwrap().to_string();
        assert!(cause.contains("staging cleanup deferred"), "{cause}");
        assert!(
            cause.contains("original failure:") && cause.contains("already exists"),
            "{cause}"
        );
        let retained: Vec<_> = std::fs::read_dir(root.path())
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| {
                path.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with(".aiperf-staging-")
            })
            .collect();
        assert_eq!(retained.len(), 1);
        assert_eq!(std::fs::read_dir(&retained[0]).unwrap().count(), 0);
        assert_eq!(
            names(root.path()).len(),
            2,
            "only existing bundle and deferred empty staging remain"
        );
    }
    #[cfg(windows)]
    {
        assert!(
            !std::error::Error::source(&error)
                .unwrap()
                .to_string()
                .contains("cleanup deferred")
        );
        assert_eq!(names(root.path()), ["existing"]);
    }
    assert_eq!(names(&dir), ["report.json"]);
    assert_eq!(std::fs::read(dir.join("report.json")).unwrap(), sentinel);
}

#[test]
fn missing_parent_is_refused_without_creating_anything() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("missing").join("run");
    let (work, digest) = completed();
    let report = work
        .finish(digest, evidence())
        .unwrap_or_else(|f| panic!("{:?}", f.cause));
    assert!(report.write_artifacts(&dir).is_err());
    assert!(names(root.path()).is_empty());
}

#[test]
fn oversized_evidence_is_refused_before_staging() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("oversized");
    let (work, digest) = completed();
    let report = work
        .finish(
            digest,
            EngineEvidence {
                format: "large".into(),
                body: "x".repeat(16 * 1024 * 1024 + 1).into(),
            },
        )
        .unwrap_or_else(|f| panic!("{:?}", f.cause));
    assert!(report.write_artifacts(&dir).is_err());
    assert!(!dir.exists());
    assert!(
        names(root.path()).is_empty(),
        "no .aiperf-staging-* may remain"
    );
}

#[test]
fn oversized_failed_report_text_is_refused_before_staging() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("oversized");
    let failed = prepared()
        .participant(disclosure())
        .unwrap()
        .abort(AbortCause::Host("x".repeat(16 * 1024 * 1024 + 1)), None);
    assert!(failed.report.render_text().len() > 16 * 1024 * 1024);
    assert!(failed.report.write_artifacts(&dir).is_err());
    assert!(!dir.exists());
    assert!(
        names(root.path()).is_empty(),
        "no .aiperf-staging-* may remain"
    );
}

#[cfg(all(test, unix))]
#[test]
fn symlinked_ancestor_is_refused_without_filesystem_effects() {
    let root = tempfile::tempdir().unwrap();
    let actual = root.path().join("actual");
    std::fs::create_dir(&actual).unwrap();
    let link = root.path().join("link");
    std::os::unix::fs::symlink(&actual, &link).unwrap();
    let (work, digest) = completed();
    let report = work
        .finish(digest, evidence())
        .unwrap_or_else(|f| panic!("{:?}", f.cause));
    assert!(report.write_artifacts(&link.join("run")).is_err());
    assert!(names(&actual).is_empty());
    assert_eq!(names(root.path()), ["actual", "link"]);
}

#[test]
fn authored_api_key_never_reaches_any_published_artifact() {
    let secret = "sk-a4b-planted-api_key-917c5af8";
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("scrubbed");
    let (work, digest) = complete_prepared(prepared_with_secret(Some(secret)));
    let report = work
        .finish(digest, evidence())
        .unwrap_or_else(|f| panic!("{:?}", f.cause));
    report.write_artifacts(&dir).unwrap();
    assert_eq!(names(&dir).len(), 3);
    for name in names(&dir) {
        let raw = std::fs::read(dir.join(&name)).unwrap();
        assert!(
            !raw.windows(secret.len())
                .any(|bytes| bytes == secret.as_bytes()),
            "authored secret leaked into {name}"
        );
    }
}

#[test]
fn config_environment_host_values_never_reach_preparation_errors_or_publication() {
    const CHILD: &str = "AIPERF_EMBED_CONFIG_REFERENCE_CHILD";
    const MODEL_VAR: &str = "AIPERF_EMBED_MODEL_HOST_SECRET";
    const PHASE_VAR: &str = "AIPERF_EMBED_PHASE_HOST_SECRET";
    const MODEL_CANARY: &str = "hosted-model-secret-7c41a9";
    const PHASE_CANARY: &str = "hosted-phase-secret-51bd02";

    if std::env::var_os(CHILD).is_some() {
        let missing = serde_json::json!({
            "schemaVersion":"2.0", "randomSeed":17, "benchmark":{
                "model":format!("${{{MODEL_VAR}}}"),
                "endpoint":{"type":"chat","url":"http://127.0.0.1:8000"},
                "tokenizer":{"name":"builtin"},
                "dataset":{"type":"synthetic","entries":1,"prompts":{"isl":4,"osl":2}},
                "phases":{"name":format!("${{{PHASE_VAR}}}"),"type":"concurrency","concurrency":1,"requests":1}
            }
        })
        .to_string();
        let error = prepare(
            AuthoredRun {
                config: ConfigSource::Text(&missing),
                overrides: RunOverrides::default(),
            },
            &HostEnvironment::default(),
        )
        .err()
        .expect("a host-backed reference without a fallback must fail closed");
        let mut diagnostic = format!("{error:?}: {error}");
        let mut source = std::error::Error::source(&error);
        while let Some(cause) = source {
            diagnostic.push_str(&format!(": {cause:?}: {cause}"));
            source = cause.source();
        }
        for canary in [MODEL_CANARY, PHASE_CANARY] {
            assert!(
                !diagnostic.contains(canary),
                "host value reached preparation error: {diagnostic}"
            );
        }
        assert!(diagnostic.contains("without a default"), "{diagnostic}");

        let document = serde_json::json!({
            "schemaVersion":"2.0", "randomSeed":17, "benchmark":{
                "model":format!("${{{MODEL_VAR}:fallback-model}}"),
                "endpoint":{"type":"chat","url":"http://127.0.0.1:8000"},
                "tokenizer":{"name":"builtin"},
                "dataset":{"type":"synthetic","entries":1,"prompts":{"isl":4,"osl":2}},
                "phases":{"name":format!("${{{PHASE_VAR}:profiling}}"),"type":"concurrency","concurrency":1,"requests":1}
            }
        })
        .to_string();
        let prepared = prepare(
            AuthoredRun {
                config: ConfigSource::Text(&document),
                overrides: RunOverrides::default(),
            },
            &HostEnvironment::default(),
        )
        .unwrap_or_else(|error| panic!("fallback-only preparation: {error:?}"));
        assert_eq!(prepared.summary().models[0].as_str(), "fallback-model");
        assert_eq!(prepared.summary().phases[0].name, "profiling");
        assert_eq!(prepared.summary().tokenizer, "builtin");
        let prepared_inventory = format!("{:?}", prepared.summary());
        for canary in [MODEL_CANARY, PHASE_CANARY] {
            assert!(!prepared_inventory.contains(canary));
        }

        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("canary");
        let (work, digest) = complete_prepared(prepared);
        let report = work
            .finish(digest, evidence())
            .unwrap_or_else(|failed| panic!("{:?}", failed.cause));
        report.write_artifacts(&dir).unwrap();
        for name in ["report.json", "report.txt", "engine-evidence.json"] {
            let raw = std::fs::read(dir.join(name)).unwrap();
            for canary in [MODEL_CANARY, PHASE_CANARY] {
                assert!(
                    !raw.windows(canary.len())
                        .any(|bytes| bytes == canary.as_bytes()),
                    "host value {canary} reached {name}"
                );
            }
        }
        return;
    }

    let output = aiperf_test_support::isolation::captured_child_output(
        concat!(
            module_path!(),
            "::config_environment_host_values_never_reach_preparation_errors_or_publication"
        ),
        &[
            (CHILD, Some("1")),
            (MODEL_VAR, Some(MODEL_CANARY)),
            (PHASE_VAR, Some(PHASE_CANARY)),
        ],
    )
    .expect("parent runs the isolated canary child");
    for stream in [&output.stdout, &output.stderr] {
        let text = String::from_utf8_lossy(stream);
        for canary in [MODEL_CANARY, PHASE_CANARY] {
            assert!(
                !text.contains(canary),
                "host value reached child output: {text}"
            );
        }
    }
}

#[test]
fn published_stamp_equals_nonempty_preparation_inventory() {
    let prepared = prepared();
    let ignored = prepared.summary().ignored_fields.clone();
    assert!(!ignored.is_empty());
    assert!(
        ignored
            .iter()
            .any(|field| field.contains("endpoint") && field.ends_with("url"))
    );
    let (work, digest) = complete_prepared(prepared);
    let report = work
        .finish(digest, evidence())
        .unwrap_or_else(|f| panic!("{:?}", f.cause));
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("inventory");
    report.write_artifacts(&dir).unwrap();
    for name in ["report.json", "engine-evidence.json"] {
        assert_eq!(
            json(&dir.join(name))["stamp"]["ignored_conditions"],
            serde_json::json!(ignored)
        );
    }
}

#[cfg(windows)]
#[test]
fn post_install_failure_removes_destination_and_allows_retry() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("retry");
    let (work, digest) = completed();
    let report = work
        .finish(digest, evidence())
        .unwrap_or_else(|f| panic!("{:?}", f.cause));
    let fault = crate::hosted::api::artifacts::inject_install_failure(
        crate::hosted::api::artifacts::InstallFault::Error,
    );
    let error = report.write_artifacts(&dir).unwrap_err();
    assert_eq!(
        std::error::Error::source(&error).unwrap().to_string(),
        "forced post-install failure"
    );
    drop(fault);
    assert!(
        !dir.exists(),
        "post-rename failure must not leave an empty destination"
    );
    assert!(
        names(root.path()).is_empty(),
        "no staging may remain after rollback"
    );
    report.write_artifacts(&dir).unwrap();
    assert_eq!(names(&dir).len(), 3);
}

#[cfg(unix)]
#[test]
fn post_install_failure_retains_incomplete_state_refuses_same_name_and_allows_fresh_destination() {
    use std::os::unix::fs::MetadataExt;
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("retained");
    let (work, digest) = completed();
    let report = work
        .finish(digest, evidence())
        .unwrap_or_else(|f| panic!("{:?}", f.cause));
    let fault = crate::hosted::api::artifacts::inject_install_failure(
        crate::hosted::api::artifacts::InstallFault::Error,
    );
    let error = report.write_artifacts(&dir).unwrap_err();
    let source = std::error::Error::source(&error).unwrap().to_string();
    assert!(source.contains("forced post-install failure"), "{source}");
    assert!(
        source.contains("inode-conditional removal is unavailable"),
        "{source}"
    );
    assert!(
        source.contains("destination may hold an incomplete bundle"),
        "{source}"
    );
    assert!(source.contains("fresh destination"), "{source}");
    assert!(!source.contains(root.path().to_str().unwrap()));
    drop(fault);
    assert!(
        names(&dir).is_empty(),
        "held files were cleaned, not a complete bundle"
    );
    let retained = dir.metadata().unwrap();
    assert!(
        report.write_artifacts(&dir).is_err(),
        "same-name retry must not adopt retained state"
    );
    assert_eq!(dir.metadata().unwrap().ino(), retained.ino());
    assert_eq!(dir.metadata().unwrap().dev(), retained.dev());
    let fresh = root.path().join("fresh");
    report.write_artifacts(&fresh).unwrap();
    assert_eq!(names(&fresh).len(), 3);
}

#[test]
fn failed_rollback_reports_possible_incomplete_bundle() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("blocked");
    let (work, digest) = completed();
    let report = work
        .finish(digest, evidence())
        .unwrap_or_else(|f| panic!("{:?}", f.cause));
    let _fault = crate::hosted::api::artifacts::inject_install_failure(
        crate::hosted::api::artifacts::InstallFault::ObstructCleanup,
    );
    let error = report.write_artifacts(&dir).unwrap_err();
    let source = std::error::Error::source(&error).unwrap().to_string();
    assert!(
        source.contains("destination may hold an incomplete bundle"),
        "{source}"
    );
    assert!(!source.contains(root.path().to_str().unwrap()));
    assert_eq!(names(&dir), ["cleanup-obstruction"]);
    assert!(source.contains("forced post-install failure"), "{source}");
}

#[test]
fn substituted_destination_is_preserved_and_reported_distinctly() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("changed");
    let (work, digest) = completed();
    let report = work
        .finish(digest, evidence())
        .unwrap_or_else(|f| panic!("{:?}", f.cause));
    let _fault = crate::hosted::api::artifacts::inject_install_failure(
        crate::hosted::api::artifacts::InstallFault::ReplaceDestination,
    );
    let error = report.write_artifacts(&dir).unwrap_err();
    let source = std::error::Error::source(&error).unwrap().to_string();
    assert!(source.contains("destination was substituted"), "{source}");
    assert!(!source.contains("incomplete bundle"));
    assert_eq!(std::fs::read(dir.join("successor")).unwrap(), b"not ours");
    assert!(source.contains("forced post-install failure"), "{source}");
}

#[test]
fn empty_disclosure_is_refused_before_execution() {
    let error = prepared()
        .participant(HostDisclosure {
            label: String::new(),
            facts: BTreeMap::new(),
        })
        .err()
        .expect("empty label must be refused");
    assert!(matches!(error, EmbedError::Unsupported { .. }));
}
