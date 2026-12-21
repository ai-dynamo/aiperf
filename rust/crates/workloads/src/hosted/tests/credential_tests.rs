// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The hosted credential boundary: named refusals of ambient credential
//! sources and of network acquisition before lowering, and the explicit allow
//! path. Tests that need a real process environment run in an isolated child;
//! the token values are canaries and are asserted never to be echoed.

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

use crate::hosted::credentials::refuse_ambient_credentials_from;
#[cfg(unix)]
use crate::hosted::credentials::refuse_credential_transmission;

/// The acquisition named as the one that would send the token.
const ROUTE: &str = "public dataset \"org/corpus\"";
use crate::hosted::{
    AuthoredRun, ConfigSource, CredentialSource, EmbedError, HostEnvironment, prepare,
};

/// A fake token value: never a real credential, and never allowed in output.
const CANARY: &str = "hf_canary_9f3b2e7d1c";
/// Carries the child's scratch directory from the parent.
const SCRATCH: &str = "AIPERF_EMBED_CREDENTIAL_TEST_SCRATCH";

fn document(dataset: &str) -> String {
    format!(
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: mock-model\n\
\x20 endpoint: {{type: chat, url: http://127.0.0.1:8000}}\n\
\x20 tokenizer: {{name: builtin}}\n\
\x20 dataset: {dataset}\n\
\x20 phases: {{type: concurrency, concurrency: 1, requests: 2}}\n"
    )
}

const SYNTHETIC: &str = "{type: synthetic, entries: 4, prompts: {isl: 8, osl: 4}}";

fn prepare_document(
    text: &str,
    env: &HostEnvironment,
) -> Result<crate::hosted::PreparedWorkload, EmbedError> {
    prepare(
        AuthoredRun {
            config: ConfigSource::Text(text),
            overrides: crate::hosted::RunOverrides::default(),
        },
        env,
    )
}

fn error_chain(error: &EmbedError) -> String {
    let mut text = error.to_string();
    let mut source = std::error::Error::source(error);
    while let Some(cause) = source {
        text.push_str(": ");
        text.push_str(&cause.to_string());
        source = cause.source();
    }
    text
}

fn allowed(sources: &[CredentialSource]) -> BTreeSet<CredentialSource> {
    sources.iter().copied().collect()
}

fn env_of(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<OsString> {
    let pairs: Vec<(String, OsString)> = pairs
        .iter()
        .map(|(name, value)| ((*name).to_owned(), OsString::from(value)))
        .collect();
    move |name| {
        pairs
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.clone())
    }
}

#[cfg(unix)]
fn file_at(expected: &'static str) -> impl Fn(&Path) -> bool {
    move |path| path == Path::new(expected)
}

fn no_file(_: &Path) -> bool {
    false
}

#[track_caller]
fn assert_refused(
    result: Result<(), EmbedError>,
    expected: CredentialSource,
    names: &str,
) -> String {
    let error = result.expect_err("the ambient source must be refused");
    let text = error_chain(&error);
    match &error {
        EmbedError::CredentialRefused { credential, detail } => {
            assert_eq!(*credential, expected, "{text}");
            assert!(detail.contains(names), "{text} must name {names:?}");
            assert!(
                detail.contains("would send it") && detail.contains(ROUTE),
                "{text} must name the sending acquisition"
            );
        }
        other => panic!("expected CredentialRefused, got {other:?}"),
    }
    assert!(!text.contains(CANARY), "credential material leaked: {text}");
    text
}

// ---------- source selection, injected environment ----------

#[test]
fn ambient_probe_refuses_hf_token_naming_the_variable() {
    let text = assert_refused(
        refuse_ambient_credentials_from(
            &BTreeSet::new(),
            ROUTE,
            env_of(&[("HF_TOKEN", CANARY)]),
            no_file,
        ),
        CredentialSource::HuggingFaceTokenEnv,
        "HF_TOKEN",
    );
    assert!(text.contains("allowed_credentials"), "{text}");
}

#[test]
fn ambient_probe_refuses_the_legacy_hub_token_variable() {
    assert_refused(
        refuse_ambient_credentials_from(
            &BTreeSet::new(),
            ROUTE,
            env_of(&[("HF_TOKEN", ""), ("HUGGING_FACE_HUB_TOKEN", CANARY)]),
            no_file,
        ),
        CredentialSource::HuggingFaceTokenEnv,
        "HUGGING_FACE_HUB_TOKEN",
    );
}

#[cfg(unix)]
#[test]
fn ambient_probe_refuses_every_token_file_fallback() {
    let cases: [(&[(&str, &str)], &'static str); 4] = [
        (&[("HF_TOKEN_PATH", "/creds/token")], "/creds/token"),
        (&[("HF_HOME", "/hf")], "/hf/token"),
        (&[("XDG_CACHE_HOME", "/xdg")], "/xdg/huggingface/token"),
        (&[("HOME", "/home/u")], "/home/u/.cache/huggingface/token"),
    ];
    for (pairs, path) in cases {
        assert_refused(
            refuse_ambient_credentials_from(&BTreeSet::new(), ROUTE, env_of(pairs), file_at(path)),
            CredentialSource::HuggingFaceTokenFile,
            path,
        );
    }
}

#[cfg(unix)]
#[test]
fn ambient_probe_passes_with_no_source_or_an_unusable_value() {
    // Empty and whitespace-only variables resolve to no token, and a missing
    // file is no source.
    for pairs in [
        &[][..],
        &[("HF_TOKEN", "")][..],
        &[("HF_TOKEN", "  \r\n"), ("HF_HOME", "/hf")][..],
    ] {
        refuse_ambient_credentials_from(&BTreeSet::new(), ROUTE, env_of(pairs), no_file)
            .expect("no ambient credential is present");
    }
}

#[cfg(unix)]
#[test]
fn ambient_probe_refuses_only_the_source_the_precedence_selects() {
    // An allowed environment token shadows an unallowed file: the resolver
    // never reads the file.
    refuse_ambient_credentials_from(
        &allowed(&[CredentialSource::HuggingFaceTokenEnv]),
        ROUTE,
        env_of(&[("HF_TOKEN", CANARY), ("HF_HOME", "/hf")]),
        file_at("/hf/token"),
    )
    .expect("the allowed environment token is the selected source");
    // Allowing the environment does not allow the file it falls back to.
    assert_refused(
        refuse_ambient_credentials_from(
            &allowed(&[CredentialSource::HuggingFaceTokenEnv]),
            ROUTE,
            env_of(&[("HF_HOME", "/hf")]),
            file_at("/hf/token"),
        ),
        CredentialSource::HuggingFaceTokenFile,
        "/hf/token",
    );
    refuse_ambient_credentials_from(
        &allowed(&[CredentialSource::HuggingFaceTokenFile]),
        ROUTE,
        env_of(&[("HF_HOME", "/hf")]),
        file_at("/hf/token"),
    )
    .expect("the allowed token file passes");
}

// ---------- through `prepare`, real process environment ----------

const S3_DATASET: &str = "{type: file, format: single_turn, path: s3://bucket/data.jsonl, \
                          sampling: sequential, options: {}}";

/// A dataset whose acquisition reaches the network when permitted.
const HF_DATASET: &str = "{type: public, source: {type: hugging_face, dataset: org/corpus, \
                          subset: default, split: train, revision: main, layout: hf, \
                          textColumn: text, outputLen: 4}}";

/// A loopback address nothing listens on: every network route a child might
/// take, were a refusal missing, fails locally instead of leaving the host.
const DEAD_ENDPOINT: &str = "http://127.0.0.1:9";

/// The child environment: no ambient Hugging Face token anywhere unless a
/// test adds one, an empty `HF_HOME` so the file fallback is absent, and every
/// Hub, S3 and proxy route pointed at a dead loopback port.
fn isolated_environment<'a>(
    scratch: &'a str,
    hf_home: &'a str,
    extra: &[(&'a str, Option<&'a str>)],
) -> Vec<(&'a str, Option<&'a str>)> {
    let mut environment = vec![
        (SCRATCH, Some(scratch)),
        ("HF_TOKEN", None),
        ("HUGGING_FACE_HUB_TOKEN", None),
        ("HF_TOKEN_PATH", None),
        ("HF_HOME", Some(hf_home)),
        ("HF_HUB_CACHE", None),
        ("HUGGINGFACE_HUB_CACHE", None),
        ("HF_ENDPOINT", Some(DEAD_ENDPOINT)),
        ("AWS_ENDPOINT_URL_S3", Some(DEAD_ENDPOINT)),
        ("AWS_ENDPOINT_URL", Some(DEAD_ENDPOINT)),
        ("HTTPS_PROXY", Some(DEAD_ENDPOINT)),
        ("https_proxy", Some(DEAD_ENDPOINT)),
        ("HTTP_PROXY", Some(DEAD_ENDPOINT)),
        ("http_proxy", Some(DEAD_ENDPOINT)),
        ("ALL_PROXY", Some(DEAD_ENDPOINT)),
        ("NO_PROXY", None),
        ("no_proxy", None),
    ];
    for (name, value) in extra {
        environment.retain(|(existing, _)| existing != name);
        environment.push((*name, *value));
    }
    environment
}

/// Run `test` in an isolated child with a fresh scratch directory and assert
/// the canary never reached its output. `extra` may name `{scratch}` paths.
fn run_child(test: &str, extra: &[(&str, ChildValue)]) {
    let scratch = tempfile::tempdir().expect("scratch");
    let hf_home = scratch.path().join("hf-home");
    std::fs::create_dir_all(&hf_home).expect("hf home");
    let scratch_text = scratch.path().to_str().expect("utf-8 scratch").to_owned();
    let hf_home_text = hf_home.to_str().expect("utf-8 hf home").to_owned();
    let resolved: Vec<(&str, Option<String>)> = extra
        .iter()
        .map(|(name, value)| {
            let value = match value {
                ChildValue::Unset => None,
                ChildValue::Literal(text) => Some((*text).to_owned()),
                ChildValue::InScratch(file) => Some(
                    scratch
                        .path()
                        .join(file)
                        .to_str()
                        .expect("utf-8 path")
                        .to_owned(),
                ),
            };
            (*name, value)
        })
        .collect();
    let borrowed: Vec<(&str, Option<&str>)> = resolved
        .iter()
        .map(|(name, value)| (*name, value.as_deref()))
        .collect();
    let output = aiperf_test_support::isolation::captured_child_output(
        test,
        &isolated_environment(&scratch_text, &hf_home_text, &borrowed),
    )
    .expect("the parent runs the isolated child");
    for stream in [&output.stdout, &output.stderr] {
        assert!(
            !String::from_utf8_lossy(stream).contains(CANARY),
            "credential material reached the child's output"
        );
    }
}

/// A child environment value.
enum ChildValue {
    Unset,
    Literal(&'static str),
    /// A path to this file name inside the child's scratch directory.
    InScratch(&'static str),
}

fn in_child() -> Option<PathBuf> {
    std::env::var_os(SCRATCH).map(PathBuf::from)
}

fn online(allowed_credentials: BTreeSet<CredentialSource>) -> HostEnvironment {
    HostEnvironment {
        offline: false,
        allowed_credentials,
        ..HostEnvironment::default()
    }
}

#[track_caller]
fn assert_refused_by_prepare(error: &EmbedError, expected: CredentialSource, names: &[&str]) {
    let text = error_chain(error);
    match error {
        EmbedError::CredentialRefused { credential, detail } => {
            assert_eq!(*credential, expected, "{text}");
            for name in names {
                assert!(detail.contains(name), "{text} must name {name:?}");
            }
        }
        other => panic!("expected CredentialRefused, got {other:?}"),
    }
    assert!(!text.contains(CANARY), "credential material leaked: {text}");
}

/// The run this policy protects: a token variable AND a token file
/// are present, the policy is the default (cache-only, nothing allowed), and
/// preparation still succeeds. The token may have been read by the dataset
/// loader; it is never sent, and the run is not claimed credential-free.
#[test]
fn cache_only_preparation_with_an_ambient_token_still_prepares() {
    if let Some(scratch) = in_child() {
        std::fs::write(scratch.join("token"), CANARY).expect("token file");
        let env = HostEnvironment::default();
        assert!(env.offline && env.allowed_credentials.is_empty());
        let prepared = prepare_document(&document(SYNTHETIC), &env)
            .unwrap_or_else(|error| panic!("cache-only run must prepare: {}", error_chain(&error)));
        assert!(prepared.summary().prompt_tokens > 0, "the run is lowered");
        // A run with a network-capable route is still not credential-refused
        // offline: it reaches the cache-only precheck, which names the miss.
        let error = prepare_document(&document(HF_DATASET), &env)
            .err()
            .expect("an uncached Hub dataset fails offline");
        assert!(
            matches!(error, EmbedError::Dataset(_)),
            "offline, the refusal is the cache miss, not the credential: {}",
            error_chain(&error)
        );
        // Network permitted but no route that can reach it: nothing is sent.
        prepare_document(&document(SYNTHETIC), &online(BTreeSet::new())).unwrap_or_else(|error| {
            panic!("a network-free run must prepare: {}", error_chain(&error))
        });
        return;
    }
    run_child(
        concat!(
            module_path!(),
            "::cache_only_preparation_with_an_ambient_token_still_prepares"
        ),
        &[
            ("HF_TOKEN", ChildValue::Literal(CANARY)),
            ("HF_TOKEN_PATH", ChildValue::InScratch("token")),
        ],
    );
}

#[test]
fn hosted_refuses_credential_transmission_unless_allowed() {
    if in_child().is_some() {
        let error = prepare_document(&document(HF_DATASET), &online(BTreeSet::new()))
            .err()
            .expect("an unallowed token on a network route is refused");
        assert_refused_by_prepare(
            &error,
            CredentialSource::HuggingFaceTokenEnv,
            &["HF_TOKEN", "org/corpus", "would send it"],
        );
        // Allowing the file the variable would shadow does not allow the
        // variable.
        let error = prepare_document(
            &document(HF_DATASET),
            &online(allowed(&[CredentialSource::HuggingFaceTokenFile])),
        )
        .err()
        .expect("the variable is still refused");
        assert_refused_by_prepare(&error, CredentialSource::HuggingFaceTokenEnv, &["HF_TOKEN"]);
        return;
    }
    run_child(
        concat!(
            module_path!(),
            "::hosted_refuses_credential_transmission_unless_allowed"
        ),
        &[("HF_TOKEN", ChildValue::Literal(CANARY))],
    );
}

#[test]
fn hosted_refuses_transmitting_the_hugging_face_token_file() {
    if let Some(scratch) = in_child() {
        let token = scratch.join("token");
        std::fs::write(&token, CANARY).expect("token file");
        // Allowing the variable does not allow the file it falls back to.
        let error = prepare_document(
            &document(HF_DATASET),
            &online(allowed(&[CredentialSource::HuggingFaceTokenEnv])),
        )
        .err()
        .expect("the token file is refused on a network route");
        assert_refused_by_prepare(
            &error,
            CredentialSource::HuggingFaceTokenFile,
            &[token.to_str().unwrap(), "would send it"],
        );
        return;
    }
    run_child(
        concat!(
            module_path!(),
            "::hosted_refuses_transmitting_the_hugging_face_token_file"
        ),
        &[("HF_TOKEN_PATH", ChildValue::InScratch("token"))],
    );
}

#[test]
fn hosted_refuses_the_aws_default_chain_for_an_online_s3_dataset() {
    if in_child().is_some() {
        let error = prepare_document(&document(S3_DATASET), &online(BTreeSet::new()))
            .err()
            .expect("an online s3 dataset is refused without the AWS chain");
        assert_refused_by_prepare(
            &error,
            CredentialSource::AwsDefaultChain,
            &["s3://bucket/data.jsonl"],
        );
        // Cache-only, the chain is never consulted: the refusal is the miss.
        let error = prepare_document(&document(S3_DATASET), &HostEnvironment::default())
            .err()
            .expect("an uncached s3 dataset fails offline");
        assert!(
            !matches!(error, EmbedError::CredentialRefused { .. }),
            "cache-only must not credential-refuse: {}",
            error_chain(&error)
        );
        // An allowed chain passes the gate; whatever fails next is not a
        // credential refusal (no SigV4 loader is installed here, and every S3
        // endpoint is a dead loopback port).
        let error = prepare_document(
            &document(S3_DATASET),
            &online(allowed(&[CredentialSource::AwsDefaultChain])),
        )
        .err()
        .expect("no S3 route works in the child");
        assert!(
            !matches!(error, EmbedError::CredentialRefused { .. }),
            "an allowed source must not be refused: {}",
            error_chain(&error)
        );
        return;
    }
    run_child(
        concat!(
            module_path!(),
            "::hosted_refuses_the_aws_default_chain_for_an_online_s3_dataset"
        ),
        &[
            ("AWS_ACCESS_KEY_ID", ChildValue::Unset),
            ("AWS_SECRET_ACCESS_KEY", ChildValue::Unset),
            ("AWS_SESSION_TOKEN", ChildValue::Unset),
            ("AWS_PROFILE", ChildValue::Unset),
        ],
    );
}

/// A FIFO is a real credential transport the bounded core reader can service,
/// but its presence must not bypass the default transmission refusal. The
/// allowed half uses one writer and one direct core resolution, so it proves
/// the read remains available without leaving a second FIFO open for input.
#[cfg(unix)]
#[test]
fn hosted_refuses_non_regular_token_paths_unless_explicitly_allowed() {
    if let Some(scratch) = in_child() {
        let token = scratch.join("token.fifo");
        let c_path = std::ffi::CString::new(token.clone().into_os_string().into_encoded_bytes())
            .expect("FIFO path contains no NUL");
        // SAFETY: a valid NUL-terminated path; `mkfifo` only reads it.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
        assert!(token.exists());
        assert!(!token.is_file());
        let error = refuse_credential_transmission(
            &aiperf_core::config::model::config::BenchmarkConfig::default(),
            &online(BTreeSet::new()),
        )
        .expect_err("the default policy refuses the FIFO before any open");
        let text = error_chain(&error);
        match &error {
            EmbedError::CredentialRefused { credential, detail } => {
                assert_eq!(*credential, CredentialSource::HuggingFaceTokenFile);
                assert!(detail.contains(token.to_str().expect("UTF-8 FIFO path")));
                assert!(
                    detail.contains("the default tokenizer") && detail.contains("would send it"),
                    "{text} must name the sending acquisition"
                );
            }
            other => panic!("expected CredentialRefused, got {other:?}"),
        }
        assert!(!text.contains(CANARY), "credential material leaked: {text}");

        refuse_credential_transmission(
            &aiperf_core::config::model::config::BenchmarkConfig::default(),
            &online(allowed(&[CredentialSource::HuggingFaceTokenFile])),
        )
        .expect("an explicitly allowed FIFO remains a credential source");
        let writer_path = token.clone();
        let writer = std::thread::spawn(move || {
            std::fs::write(writer_path, CANARY).expect("write the FIFO credential")
        });
        let resolved = aiperf_core::hf_credentials::resolve_hf_token();
        writer.join().expect("the FIFO writer finishes");
        assert!(
            resolved.as_deref() == Some(CANARY),
            "the explicitly allowed FIFO credential was not read"
        );
        return;
    }

    run_child(
        concat!(
            module_path!(),
            "::hosted_refuses_non_regular_token_paths_unless_explicitly_allowed"
        ),
        &[("HF_TOKEN_PATH", ChildValue::InScratch("token.fifo"))],
    );
}

#[test]
fn hosted_refuses_network_acquisition_by_default() {
    if let Some(scratch) = in_child() {
        let env = HostEnvironment {
            cache_dir: Some(scratch.join("empty-remote-cache")),
            ..HostEnvironment::default()
        };
        assert!(env.offline && env.allowed_credentials.is_empty());
        let text = document(
            "{type: file, format: single_turn, path: https://network.invalid/data.jsonl, \
             sampling: sequential, options: {}}",
        );
        let error = prepare_document(&text, &env)
            .err()
            .expect("the default policy refuses network acquisition");
        let chain = error_chain(&error);
        assert!(
            matches!(error, EmbedError::Dataset(_)),
            "expected a named acquisition refusal, got {chain}"
        );
        // Without the capability, refusal precedes cache lookup. Neither
        // feature configuration may fall through to network acquisition.
        #[cfg(feature = "remote-datasets")]
        {
            assert!(chain.contains("network.invalid"), "{chain}");
            assert!(chain.contains("offline mode"), "{chain}");
        }
        #[cfg(not(feature = "remote-datasets"))]
        assert!(
            chain.contains("remote dataset references require the `remote-datasets` feature"),
            "{chain}"
        );
        return;
    }
    run_child(
        concat!(
            module_path!(),
            "::hosted_refuses_network_acquisition_by_default"
        ),
        &[],
    );
}

#[test]
fn hosted_allows_explicitly_permitted_credentials_and_network() {
    if in_child().is_some() {
        let env = online(allowed(&[CredentialSource::HuggingFaceTokenEnv]));
        let prepared = prepare_document(&document(SYNTHETIC), &env)
            .unwrap_or_else(|error| panic!("allowed policy must prepare: {}", error_chain(&error)));
        assert!(prepared.summary().prompt_tokens > 0, "the run is lowered");
        return;
    }
    run_child(
        concat!(
            module_path!(),
            "::hosted_allows_explicitly_permitted_credentials_and_network"
        ),
        &[("HF_TOKEN", ChildValue::Literal(CANARY))],
    );
}

/// Kubernetes and AWS sources are not consulted by a run that does not need
/// them, so they are not refused. This shows the run is not refused; it does
/// not prove the sources are never read.
#[test]
fn hosted_local_run_is_not_refused_for_unconsulted_kubernetes_or_aws_sources() {
    if let Some(scratch) = in_child() {
        std::fs::write(scratch.join("kubeconfig"), "not: a kubeconfig\n").expect("kubeconfig");
        for env in [HostEnvironment::default(), online(BTreeSet::new())] {
            prepare_document(&document(SYNTHETIC), &env).unwrap_or_else(|error| {
                panic!("a local run must prepare: {}", error_chain(&error))
            });
        }
        return;
    }
    run_child(
        concat!(
            module_path!(),
            "::hosted_local_run_is_not_refused_for_unconsulted_kubernetes_or_aws_sources"
        ),
        &[
            ("KUBECONFIG", ChildValue::InScratch("kubeconfig")),
            ("KUBERNETES_SERVICE_HOST", ChildValue::Literal("127.0.0.1")),
            ("KUBERNETES_SERVICE_PORT", ChildValue::Literal("1")),
            ("AWS_ACCESS_KEY_ID", ChildValue::Literal(CANARY)),
            ("AWS_SECRET_ACCESS_KEY", ChildValue::Literal(CANARY)),
        ],
    );
}
