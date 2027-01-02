// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The hosted credential boundary: preparation refuses to let an ambient
//! credential the host environment does not allow be *sent*, by name and
//! before anything is lowered.
//!
//! What is enforced and what is only labelled:
//!
//! * **Enforced: transmission.** With network acquisition permitted
//!   (`offline: false`), [`refuse_credential_transmission`] refuses an unallowed
//!   ambient source that the run's own network acquisitions would present: the
//!   Hugging Face token when the resolved run has an acquisition that sends it
//!   (see [`hf_token_route`]), and the AWS default credential chain for an
//!   `s3://` dataset. Whatever the code does not recognise as sending no
//!   Hugging Face token counts as sending it, so an unrecognised route is
//!   refused, not let through.
//!   Every existing selected token path is detected, including FIFOs, devices,
//!   and `/dev/fd` entries; explicitly allowing the file source preserves the
//!   bounded reader's support for those credential transports.
//! * **Labelled, not enforced: reading.** The dataset loader
//!   (`crate::dataset::LoadConfig::new`) reads the ambient Hugging Face token
//!   eagerly, whatever the policy. A cache-only run (`offline: true`, the
//!   default) has no network route, so it sends nothing and is not refused. The
//!   token may still have been read into memory, so such a run is NOT
//!   credential-free. Never reading an unallowed source is REQUIRED/OPEN: the
//!   loaders need an explicit credential threaded through to them.
//!
//! Source selection reuses `core`'s precedence
//! ([`aiperf_core::hf_credentials::resolve_hf_token_source_from`]). That
//! selection names a variable or a path and never opens the token file.
//! Kubernetes credentials are not resolved by any preparation path and are not
//! refused here. The dependency graph does not exclude them.
//!
//! The ambient `.netrc` Basic-auth credential is not refused here because it
//! is never sent: hosted acquisition runs with
//! [`AcquisitionPolicy::Network`](crate::dataset::loader::AcquisitionPolicy::Network)
//! `ambient_netrc: false`, so no hosted download lane consults it.

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::path::Path;

use aiperf_core::config::model::config::BenchmarkConfig;
use aiperf_core::config::model::dataset::{Dataset, PublicDataset};
use aiperf_core::hf_credentials::HfTokenSource;

use crate::hosted::{CredentialSource, EmbedError, HostEnvironment};

/// Refuse every unallowed ambient credential the resolved run's network
/// acquisitions would send. A cache-only run sends nothing and passes.
///
/// Runs after document resolution and before every acquisition and lowering.
pub fn refuse_credential_transmission(
    cfg: &BenchmarkConfig,
    env: &HostEnvironment,
) -> Result<(), EmbedError> {
    if env.offline {
        // No network route: nothing can be sent. The loader may still have
        // read the token (see the module note); that is labelled, not refused.
        return Ok(());
    }
    refuse_aws_default_chain(cfg, &env.allowed_credentials)?;
    let Some(route) = hf_token_route(cfg) else {
        return Ok(());
    };
    // The bounded token reader deliberately accepts explicitly allowed
    // non-regular sources such as `/dev/fd` entries. Presence, not regular-file
    // type, is therefore the transmission-refusal boundary.
    refuse_ambient_credentials_from(
        &env.allowed_credentials,
        &route,
        |name| std::env::var_os(name),
        Path::exists,
    )
}

/// The injectable seam: refuse the Hugging Face token source the environment
/// selects, unless allowed, naming `route` as the acquisition that would send
/// it.
///
/// `env` returns a raw variable value; `path_exists` reports whether a
/// candidate token path exists, including non-regular files. Neither result is
/// retained, and no path is opened or read.
pub fn refuse_ambient_credentials_from(
    allowed: &BTreeSet<CredentialSource>,
    route: &str,
    env: impl Fn(&str) -> Option<OsString>,
    path_exists: impl Fn(&Path) -> bool,
) -> Result<(), EmbedError> {
    let (credential, source) =
        match aiperf_core::hf_credentials::resolve_hf_token_source_from(env, path_exists) {
            None => return Ok(()),
            Some(HfTokenSource::Environment(name)) => (
                CredentialSource::HuggingFaceTokenEnv,
                format!("environment variable {name} is set"),
            ),
            Some(HfTokenSource::File(path)) => (
                CredentialSource::HuggingFaceTokenFile,
                format!("token file {} exists", path.display()),
            ),
        };
    if allowed.contains(&credential) {
        return Ok(());
    }
    Err(EmbedError::CredentialRefused {
        credential,
        detail: format!("{source} and network acquisition of {route} would send it"),
    })
}

/// The first acquisition in the resolved run that would present the ambient
/// Hugging Face token, or `None` when no acquisition would.
///
/// Admitted, because the acquisition sends no Hugging Face token:
/// * a tokenizer with `server_url`: lowering skips Hub resolution and the
///   server tokenizer carries no Hugging Face credential;
/// * built-in encodings and local tokenizer paths, including the `builtin`
///   a placeholder model name derives;
/// * synthetic datasets, inline records and local files;
/// * `http(s)://` file references: the remote resolver requests them, and
///   their sidecars, with no bearer token;
/// * a public dataset whose source is a plain `http(s)://` URL off the Hugging
///   Face Hub: the download lane attaches no bearer token to a non-Hub host,
///   and the formats that also read the Hub do so only for a Hub source;
/// * `s3://` file references: they present the AWS default chain, which
///   [`refuse_aws_default_chain`] governs.
///
/// Refused, because the acquisition sends the token or is not proven not to:
/// a Hub tokenizer name (authored, per-model, or derived from a model); a
/// derived tokenizer with no model to derive it from; an `hf://` file
/// reference; an unparseable remote reference; and a public dataset whose
/// source is a Hugging Face repository or a URL on a Hugging Face host.
/// Agent-task datasets are admitted: their input is a bounded, no-follow local
/// JSONL path that presents no token.
pub fn hf_token_route(cfg: &BenchmarkConfig) -> Option<String> {
    if let Some(route) = tokenizer_hf_token_route(cfg) {
        return Some(route);
    }
    cfg.datasets
        .as_deref()
        .unwrap_or_default()
        .iter()
        .find_map(|dataset| match dataset {
            Dataset::Synthetic(_) => None,
            Dataset::File(file) => {
                let path = file.path.as_deref()?;
                if !crate::dataset::remote_ref::is_remote_ref_path(Path::new(path)) {
                    return None;
                }
                // Only the redacted form is named: a presigned URL carries its
                // credential in the query string.
                match crate::dataset::remote_ref::RemoteRef::new(path) {
                    Ok(reference) => match reference.scheme() {
                        crate::dataset::remote_ref::RemoteScheme::Hf => {
                            Some(format!("dataset {}", reference.display()))
                        }
                        crate::dataset::remote_ref::RemoteScheme::Http
                        | crate::dataset::remote_ref::RemoteScheme::Https
                        | crate::dataset::remote_ref::RemoteScheme::S3 => None,
                    },
                    Err(_) => Some("a remote dataset reference".to_owned()),
                }
            }
            Dataset::Public(public) => public_hf_token_route(public),
            // Agent-task input is a bounded, no-follow local JSONL path; it
            // never presents the Hugging Face token.
            Dataset::AgentTasks(_) => None,
        })
}

/// The Hugging Face token a public dataset's acquisition presents.
///
/// A public dataset presents the token only when its acquisition reaches the
/// Hub: a Hugging Face source, or a source URL on a Hugging Face host. A plain
/// `http(s)://` source is fetched without it — the download lane attaches an
/// `Authorization` header only for a Hugging Face host
/// ([`crate::dataset::fetch::is_hugging_face`]) — and the one public format that
/// also reads the Hub (SPEED-Bench, which resolves its benchmark corpora there)
/// does so only for a Hugging Face source, which this check already covers. A
/// source that does not decode is not proven credential-free and is refused.
fn public_hf_token_route(public: &PublicDataset) -> Option<String> {
    use crate::input::dataset_input::PublicDatasetSourceSpec;

    let route = || format!("public dataset {:?}", public.name);
    match serde_json::from_value::<PublicDatasetSourceSpec>(public.source.clone()) {
        Ok(PublicDatasetSourceSpec::Url { url }) => {
            crate::dataset::fetch::is_hugging_face(&url).then(route)
        }
        Ok(
            PublicDatasetSourceSpec::HuggingFace { .. }
            | PublicDatasetSourceSpec::HuggingFaceFile { .. },
        ) => Some(route()),
        Err(_) => Some(route()),
    }
}

/// The first tokenizer identity lowering would resolve on the Hub, which
/// presents the Hugging Face token.
///
/// An absent name is derived per model exactly as the runtime derives it: the
/// model name, or `builtin` for a placeholder name. With no model to derive
/// from, the identity is unknown and counts as a Hub identity.
fn tokenizer_hf_token_route(cfg: &BenchmarkConfig) -> Option<String> {
    let tokenizer = cfg.tokenizer.as_ref();
    if tokenizer.is_some_and(|tokenizer| tokenizer.server_url.is_some()) {
        return None;
    }
    let mut names = Vec::new();
    match tokenizer.and_then(|tokenizer| tokenizer.name.as_deref()) {
        Some(name) => names.push(name),
        None => {
            let models = cfg
                .models
                .as_ref()
                .map(|models| models.items.as_slice())
                .unwrap_or_default();
            if models.is_empty() {
                return Some("the default tokenizer".to_owned());
            }
            names.extend(models.iter().map(|model| {
                if aiperf_core::config::model::tokenizer::is_placeholder_model_name(&model.name) {
                    "builtin"
                } else {
                    model.name.as_str()
                }
            }));
        }
    }
    if let Some(tokenizer) = tokenizer {
        names.extend(tokenizer.per_model.values().map(String::as_str));
    }
    // A per-model override is an identity lowering may also resolve.
    names.extend(
        cfg.models
            .iter()
            .flat_map(|models| &models.items)
            .filter_map(|model| model.tokenizer.as_ref())
            .map(|tokenizer| tokenizer.name.as_str()),
    );
    names
        .into_iter()
        .find(|name| {
            name.parse::<aiperf_core::tokenizers::TiktokenEncoding>()
                .is_err()
                && !aiperf_core::tokenizers::is_local_tokenizer_path(name)
        })
        .map(|name| format!("tokenizer {name:?}"))
}

/// Refuse an `s3://` dataset reference unless the AWS default credential
/// chain is allowed: online, the reference is resolved through that chain
/// (environment, shared files, web identity, container and instance
/// metadata), which cannot be probed for presence without a network call.
pub fn refuse_aws_default_chain(
    cfg: &BenchmarkConfig,
    allowed: &BTreeSet<CredentialSource>,
) -> Result<(), EmbedError> {
    if allowed.contains(&CredentialSource::AwsDefaultChain) {
        return Ok(());
    }
    for dataset in cfg.datasets.as_deref().unwrap_or_default() {
        let Dataset::File(file) = dataset else {
            continue;
        };
        let Some(path) = file.path.as_deref() else {
            continue;
        };
        if !crate::dataset::remote_ref::is_remote_ref_path(Path::new(path)) {
            continue;
        }
        // An unparseable reference is the acquisition precheck's to name; a
        // parsed one is displayed in its redacted form only.
        let Ok(reference) = crate::dataset::remote_ref::RemoteRef::new(path) else {
            continue;
        };
        if reference.scheme() == crate::dataset::remote_ref::RemoteScheme::S3 {
            return Err(EmbedError::CredentialRefused {
                credential: CredentialSource::AwsDefaultChain,
                detail: format!(
                    "network acquisition of dataset reference {} would resolve and send AWS \
                     default-chain credentials",
                    reference.display()
                ),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::config::model::tokenizer::Tokenizer;
    use serde_json::json;

    const TOKEN: &str = "hf_canary_credentials_route";

    fn tokenizer(name: Option<&str>) -> Tokenizer {
        Tokenizer {
            name: name.map(str::to_owned),
            revision: "main".to_owned(),
            trust_remote_code: false,
            apply_chat_template: false,
            server_url: None,
            per_model: Default::default(),
        }
    }

    fn config(
        tokenizer: Option<Tokenizer>,
        models: &[&str],
        datasets: &[serde_json::Value],
    ) -> BenchmarkConfig {
        let mut cfg = BenchmarkConfig {
            tokenizer,
            ..BenchmarkConfig::default()
        };
        if !models.is_empty() {
            let items: Vec<_> = models.iter().map(|name| json!({"name": name})).collect();
            cfg.models = Some(
                serde_json::from_value(json!({"strategy": "round_robin", "items": items}))
                    .expect("models fixture"),
            );
        }
        cfg.datasets = Some(
            datasets
                .iter()
                .map(|dataset| serde_json::from_value(dataset.clone()).expect("dataset fixture"))
                .collect(),
        );
        cfg
    }

    fn builtin() -> Option<Tokenizer> {
        Some(tokenizer(Some("builtin")))
    }

    fn file(path: &str) -> serde_json::Value {
        json!({"type": "file", "format": "single_turn", "path": path,
               "sampling": "sequential", "options": {}})
    }

    fn public_hf() -> serde_json::Value {
        json!({"type": "public", "name": "org/corpus", "format": "single_turn",
               "source": {"type": "hugging_face", "dataset": "org/corpus",
                          "subset": "default", "split": "train"},
               "options": {}, "sampling": "sequential"})
    }

    fn public_url() -> serde_json::Value {
        json!({"type": "public", "name": "rows", "format": "sharegpt",
               "source": {"type": "url", "url": "https://example.test/sharegpt.json"},
               "options": {}, "sampling": "sequential"})
    }

    fn public_hub_url() -> serde_json::Value {
        json!({"type": "public", "name": "rows", "format": "sharegpt",
               "source": {"type": "url",
                          "url": "https://huggingface.co/datasets/org/ds/resolve/main/a.json"},
               "options": {}, "sampling": "sequential"})
    }

    fn public_undecodable_source() -> serde_json::Value {
        json!({"type": "public", "name": "rows", "format": "sharegpt",
               "source": {"type": "carrier-pigeon", "coop": "somewhere"},
               "options": {}, "sampling": "sequential"})
    }

    #[test]
    fn credentials_route_admits_acquisitions_that_send_no_hugging_face_token() {
        let mut server = tokenizer(Some("org/model"));
        server.server_url = Some("http://127.0.0.1:9".to_owned());
        let mut server_per_model = server.clone();
        server_per_model
            .per_model
            .insert("m".to_owned(), "org/other".to_owned());
        let cases = [
            ("tokenizer server", config(Some(server), &[], &[])),
            (
                "tokenizer server per model",
                config(Some(server_per_model), &[], &[]),
            ),
            ("builtin", config(builtin(), &[], &[])),
            (
                "placeholder-derived default",
                config(None, &["mock-model"], &[]),
            ),
            (
                "placeholder-derived name",
                config(Some(tokenizer(None)), &["fake"], &[]),
            ),
            (
                "https file",
                config(builtin(), &[], &[file("https://example.test/data.jsonl")]),
            ),
            (
                "http file",
                config(builtin(), &[], &[file("http://example.test/data.jsonl")]),
            ),
            (
                "https Hub-hosted file",
                config(
                    builtin(),
                    &[],
                    &[file(
                        "https://huggingface.co/datasets/org/ds/resolve/main/a.jsonl",
                    )],
                ),
            ),
            (
                "s3 file",
                config(builtin(), &[], &[file("s3://bucket/data.jsonl")]),
            ),
            (
                "local file",
                config(builtin(), &[], &[file("data/local.jsonl")]),
            ),
            // Agent-task input is a local JSONL path and presents no token.
            (
                "agent tasks",
                config(
                    builtin(),
                    &[],
                    &[serde_json::json!({"type": "agent_tasks",
                        "source": {"instructions": "tasks.jsonl"}})],
                ),
            ),
            // The download lane attaches no bearer token off the Hub, so a
            // plain-URL public dataset presents no Hugging Face credential.
            (
                "public plain-URL dataset",
                config(builtin(), &[], &[public_url()]),
            ),
        ];
        for (label, cfg) in cases {
            assert_eq!(
                hf_token_route(&cfg),
                None,
                "{label} sends no Hugging Face token"
            );
        }
    }

    #[test]
    fn credentials_route_refuses_token_sending_and_unknown_acquisitions() {
        let mut per_model = tokenizer(Some("builtin"));
        per_model
            .per_model
            .insert("m".to_owned(), "org/model".to_owned());
        let cases = [
            (
                "absent tokenizer, no model",
                config(None, &[], &[]),
                "the default tokenizer",
            ),
            (
                "absent name, no model",
                config(Some(tokenizer(None)), &[], &[]),
                "the default tokenizer",
            ),
            (
                "derived from a Hub model",
                config(None, &["org/model"], &[]),
                "tokenizer \"org/model\"",
            ),
            (
                "absent name derives a Hub model",
                config(Some(tokenizer(None)), &["org/model"], &[]),
                "tokenizer \"org/model\"",
            ),
            (
                "authored Hub name",
                config(Some(tokenizer(Some("org/model"))), &[], &[]),
                "tokenizer \"org/model\"",
            ),
            (
                "per-model Hub name",
                config(Some(per_model), &[], &[]),
                "tokenizer \"org/model\"",
            ),
            (
                "hf file",
                config(builtin(), &[], &[file("hf://datasets/org/ds/a.jsonl")]),
                "dataset hf://",
            ),
            (
                "unparseable remote",
                config(builtin(), &[], &[file("ftp://example.test/a")]),
                "a remote dataset reference",
            ),
            (
                "public Hugging Face",
                config(builtin(), &[], &[public_hf()]),
                "public dataset \"org/corpus\"",
            ),
            (
                "public Hub URL",
                config(builtin(), &[], &[public_hub_url()]),
                "public dataset \"rows\"",
            ),
            (
                "public undecodable source",
                config(builtin(), &[], &[public_undecodable_source()]),
                "public dataset \"rows\"",
            ),
        ];
        for (label, cfg, expected) in cases {
            let route = hf_token_route(&cfg).unwrap_or_else(|| panic!("{label} must be refused"));
            assert!(
                route.contains(expected),
                "{label}: {route:?} must name {expected:?}"
            );
        }
    }

    #[test]
    fn credentials_hosted_refuses_an_ambient_token_on_a_sending_route_only() {
        let env = |name: &str| (name == "HF_TOKEN").then(|| OsString::from(TOKEN));
        let none = BTreeSet::new();
        let sending = config(builtin(), &[], &[file("hf://datasets/org/ds/a.jsonl")]);
        let route = hf_token_route(&sending).expect("an hf:// file sends the token");
        let error = refuse_ambient_credentials_from(&none, &route, env, |_: &Path| false)
            .expect_err("an unallowed ambient token on a sending route is refused");
        let EmbedError::CredentialRefused { credential, detail } = &error else {
            panic!("expected CredentialRefused, got {error:?}");
        };
        assert_eq!(*credential, CredentialSource::HuggingFaceTokenEnv);
        assert!(
            detail.contains("HF_TOKEN") && detail.contains("hf://"),
            "{detail}"
        );
        assert!(
            !format!("{error:?}{error}").contains(TOKEN),
            "token material leaked"
        );

        // The same ambient token is no reason to refuse a run whose remote
        // acquisition presents none.
        let quiet = config(builtin(), &[], &[file("https://example.test/data.jsonl")]);
        assert_eq!(hf_token_route(&quiet), None);
    }
}
