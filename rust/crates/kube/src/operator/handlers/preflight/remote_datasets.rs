// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Credential-free remote-source diagnostics shared by submission and reconciliation.
//!
//! A probe never reads host tokens, AWS providers, netrc, or response diagnostics.
//! It is not acquisition and cannot establish that pod credentials work.

use std::{collections::BTreeMap, rc::Rc};

use aiperf_core::clock::{Clock, timeout_at};
use aiperf_core::model::exchange::redact::url_has_credential_shape;
use aiperf_workloads::dataset::remote_ref::{RemoteRef, RemoteScheme};
use chrono::{DateTime, Duration, NaiveDate, NaiveDateTime, Utc};
use futures::future::join_all;
use serde_json::Value;
use url::Url;

use super::models::{CheckResult, CheckStatus};
use crate::operator::objects::placement::PodTemplateConfig;

const NAME: &str = "Remote Datasets";
const ACQUISITION: &str = "The controller acquires remote file datasets once and serves verified local bytes to worker groups; dataset credentials are not required on workers. Pin HF to a commit, S3 to versionId, or HTTP to #sha256= before submission for reproducibility across runs and sweep children. Credential declarations do not verify contents, access, or actual acquisition.";

/// Internal evidence stage; authored declarations cannot attest a rendered file.
/// This is never serialized or selected through a user-controlled bypass flag.
#[derive(Clone, Copy)]
pub enum CredentialEvidence<'a> {
    /// Planning/client diagnostics before the actual operator role tree exists.
    DeclarationOnly,
    /// The exact final JobSet from the operator or direct-mode renderer.
    RenderedJobSet(&'a Value),
}

/// Project the sole remote-file acquirer from the final controller PodSpec.
/// Generated mounts and final volume replacements are already present here;
/// workers, sidecars and init containers do not acquire remote file datasets.
fn rendered_controller_templates(jobset: &Value) -> Option<Vec<PodTemplateConfig>> {
    if jobset["kind"] != "JobSet" {
        return None;
    }
    let jobs = jobset.pointer("/spec/replicatedJobs")?.as_array()?;
    if jobs
        .iter()
        .filter(|job| job["name"] == "controller")
        .count()
        != 1
    {
        return None;
    }
    let mut controllers = 0_usize;
    let mut templates = Vec::new();
    for job in jobs {
        if job["name"] != "controller" {
            continue;
        }
        let pod = job.pointer("/template/spec/template/spec")?;
        let containers = pod["containers"].as_array()?;
        for container in containers {
            match container.pointer("/args/0").and_then(Value::as_str) {
                Some("controller") if container["name"] == "controller" => controllers += 1,
                _ => continue,
            }
            if !job["replicas"]
                .as_i64()
                .is_some_and(|replicas| replicas > 0)
            {
                return None;
            }
            let env = container
                .get("env")
                .cloned()
                .unwrap_or_else(|| serde_json::json!([]));
            let mounts = container
                .get("volumeMounts")
                .cloned()
                .unwrap_or_else(|| serde_json::json!([]));
            let volumes = pod
                .get("volumes")
                .cloned()
                .unwrap_or_else(|| serde_json::json!([]));
            if !env.is_array() || !mounts.is_array() || !volumes.is_array() {
                return None;
            }
            templates.push(PodTemplateConfig::from_value(&serde_json::json!({
                "env":env, "volumeMounts":mounts, "volumes":volumes,
                "serviceAccountName":pod.get("serviceAccountName")
            })));
        }
    }
    (controllers == 1).then_some(templates)
}

fn result(status: CheckStatus, message: impl Into<String>) -> CheckResult {
    CheckResult::new(NAME, status, message)
}

/// Inspect the real controller envelope or strict bare run, never guessed wrappers.
/// This diagnostic projection does not depend on the optional acquisition feature.
fn benchmark_from_run_config(bytes: &[u8]) -> Result<Value, &'static str> {
    let run = match aiperf_core::protocol::controller::decode_controller_projection(bytes) {
        Ok(projection) => projection.inspection_run().clone(),
        Err(_) => serde_json::from_slice::<aiperf_core::config::model::BenchmarkRun>(bytes)
            .map_err(|_| "invalid controller run or bare BenchmarkRun")?,
    };
    serde_json::to_value(&run.cfg).map_err(|_| "cannot encode admitted remote dataset view")
}

impl super::checker::OperatorPreflightChecker<'_> {
    /// Check the admitted typed run against the exact rendered controller.
    pub(crate) async fn check_remote_datasets(
        &self,
    ) -> Result<CheckResult, super::error::PreflightError> {
        let benchmark = match benchmark_from_run_config(self.request.run_config) {
            Ok(benchmark) => benchmark,
            Err(message) => return Ok(result(CheckStatus::Fail, message)),
        };
        // Authored expiry must fail before any probe, even when the materialized
        // run carries a credential-free projection of the source URL.
        if let Err(message) = require_unexpired(self.request.benchmark, self.request.now) {
            return Ok(result(CheckStatus::Fail, message));
        }
        Ok(check(
            &benchmark,
            self.request.pod_template,
            CredentialEvidence::RenderedJobSet(self.request.jobset),
            self.clock.clone(),
            DateTime::from_timestamp_nanos(self.utc_now_ns),
        )
        .await)
    }
}

/// Extract only file-reference positions, never URLs in records or endpoint config.
/// Parsing failures intentionally omit the authored value from diagnostics.
pub fn references(benchmark: &Value) -> Result<Vec<RemoteRef>, &'static str> {
    let mut datasets = Vec::new();
    if let Some(dataset) = benchmark.get("dataset") {
        datasets.push(dataset);
    }
    if let Some(items) = benchmark.get("datasets") {
        match items {
            Value::Array(items) => datasets.extend(items),
            Value::Object(items) => datasets.extend(items.values()),
            Value::Null => {}
            _ => return Err("remote dataset declarations have an invalid shape"),
        }
    }
    let mut refs = Vec::new();
    for dataset in datasets {
        if dataset.get("type").is_some_and(|kind| kind != "file") {
            continue;
        }
        let Some(path) = dataset.get("path") else {
            continue;
        };
        let raw = path
            .as_str()
            .or_else(|| path.get("ref").and_then(Value::as_str));
        let Some(raw) = raw else { continue };
        if ["hf://", "s3://", "http://", "https://"]
            .iter()
            .any(|prefix| raw.to_ascii_lowercase().starts_with(prefix))
        {
            let mut reference =
                RemoteRef::new(raw).map_err(|_| "invalid remote dataset reference")?;
            if let Some(version) = path
                .get("resolved_version")
                .or_else(|| dataset.get("resolved_version"))
                .and_then(Value::as_str)
            {
                reference = reference.with_version(version);
            }
            if !refs.contains(&reference) {
                refs.push(reference);
            }
        }
    }
    Ok(refs)
}

/// Expiry stated by S3/GCS V4, epoch `Expires`, or Azure SAS `se`.
/// Malformed or unstated expiries return no deadline; the URL verdict separately
/// rejects malformed recognized expiry metadata on credential-shaped URLs.
pub fn presigned_expiry(raw: &str) -> Option<DateTime<Utc>> {
    let url = Url::parse(raw).ok()?;
    let params: BTreeMap<_, _> = url
        .query_pairs()
        .map(|(key, value)| (key.to_ascii_lowercase(), value.into_owned()))
        .collect();
    for prefix in ["x-amz-", "x-goog-"] {
        let date = params.get(&format!("{prefix}date"));
        let seconds = params.get(&format!("{prefix}expires"));
        if date.is_some() || seconds.is_some() {
            let start = NaiveDateTime::parse_from_str(date?, "%Y%m%dT%H%M%SZ")
                .ok()?
                .and_utc();
            return start.checked_add_signed(Duration::try_seconds(seconds?.trim().parse().ok()?)?);
        }
    }
    if let Some(epoch) = params.get("expires") {
        return DateTime::from_timestamp(epoch.trim().parse().ok()?, 0);
    }
    let expiry = params.get("se")?;
    DateTime::parse_from_rfc3339(expiry)
        .ok()
        .map(|time| time.with_timezone(&Utc))
        .or_else(|| {
            [
                "%Y-%m-%dT%H:%M:%S%.f",
                "%Y-%m-%d %H:%M:%S%.f",
                "%Y-%m-%dT%H:%MZ",
                "%Y-%m-%dT%H:%M",
            ]
            .into_iter()
            .find_map(|format| NaiveDateTime::parse_from_str(expiry, format).ok())
            .map(|time| time.and_utc())
        })
        .or_else(|| {
            NaiveDate::parse_from_str(expiry, "%Y-%m-%d")
                .ok()?
                .and_hms_opt(0, 0, 0)
                .map(|time| time.and_utc())
        })
}

/// Pure URL verdict. Never renders the URL, query, userinfo, or origin response.
pub fn evaluate_url(reference: &RemoteRef, now: DateTime<Utc>) -> CheckResult {
    if !url_has_credential_shape(reference.raw()) {
        return result(
            CheckStatus::Pass,
            "HTTP dataset needs no presigned credential",
        );
    }
    let Some(expiry) = presigned_expiry(reference.raw()) else {
        let states_expiry = Url::parse(reference.raw()).is_ok_and(|url| {
            url.query_pairs().any(|(name, _)| {
                matches!(
                    name.to_ascii_lowercase().as_str(),
                    "x-amz-date"
                        | "x-amz-expires"
                        | "x-goog-date"
                        | "x-goog-expires"
                        | "expires"
                        | "se"
                )
            })
        });
        return if states_expiry {
            result(
                CheckStatus::Fail,
                "Credential-bearing dataset URL states an invalid expiry",
            )
            .with_hints(vec![
                "Generate a new URL with valid expiry metadata and regenerate the resource.".into(),
            ])
        } else {
            result(
                CheckStatus::Pass,
                "Credential-bearing dataset URL states no expiry; validity is not verified",
            )
        };
    };
    if expiry <= now {
        return result(CheckStatus::Fail, format!("Presigned dataset URL expired at {}", expiry.to_rfc3339()))
            .with_hints(vec!["Generate a new URL, update the Secret behind AIPERF_INJECTED_DATASET_URLS, and regenerate the resource with the new URL (rotating only the Secret does not update its expiry binding).".into()]);
    }
    if expiry - now < Duration::hours(1) {
        return result(CheckStatus::Warn, format!("Presigned dataset URL expires in {} min; queueing may delay acquisition past expiry", (expiry - now).num_minutes()))
            .with_hints(vec!["Use a URL valid for the expected queue time plus the run.".into()]);
    }
    result(
        CheckStatus::Pass,
        format!(
            "Presigned dataset URL is valid until {}",
            expiry.to_rfc3339()
        ),
    )
}

/// Reject expired URLs without any source or Kubernetes network call.
pub fn require_unexpired(benchmark: &Value, now: DateTime<Utc>) -> Result<(), String> {
    for reference in references(benchmark).map_err(str::to_owned)? {
        if reference.scheme().is_http() {
            let check = evaluate_url(&reference, now);
            if check.status == CheckStatus::Fail {
                return Err(format!(
                    "{}: {}. {}",
                    check.name,
                    check.message,
                    check.hints.join(" ")
                ));
            }
        }
    }
    Ok(())
}

fn has_secret_env(template: &PodTemplateConfig, name: &str) -> bool {
    let entries: Vec<_> = template
        .env
        .iter()
        .filter(|entry| entry["name"].as_str() == Some(name))
        .collect();
    let [entry] = entries.as_slice() else {
        return false;
    };
    let Some(reference) = entry
        .pointer("/valueFrom/secretKeyRef")
        .and_then(Value::as_object)
    else {
        return false;
    };
    entry.get("value").is_none()
        && entry["valueFrom"]
            .as_object()
            .is_some_and(|source| source.len() == 1)
        && reference.get("optional").is_none_or(|value| value == false)
        && ["name", "key"].into_iter().all(|key| {
            reference
                .get(key)
                .and_then(Value::as_str)
                .is_some_and(|value| !value.is_empty())
        })
}

fn is_canonical_posix_path(path: &str) -> bool {
    path == "/"
        || (path.starts_with('/')
            && !path.contains('\0')
            && path
                .split('/')
                .skip(1)
                .all(|part| !part.is_empty() && !matches!(part, "." | "..")))
}

fn mounts_credential_file(template: &PodTemplateConfig, path: &str) -> bool {
    if path == "/" || !is_canonical_posix_path(path) {
        return false;
    }
    let mut mounts = Vec::new();
    for mount in &template.volume_mounts {
        let Some(root) = mount["mountPath"].as_str() else {
            return false;
        };
        // Do not infer precedence between normalization aliases or malformed
        // roots, including an apparently unrelated root that could normalize in.
        if !is_canonical_posix_path(root) {
            return false;
        }
        if root == "/"
            || path == root
            || path
                .strip_prefix(root)
                .is_some_and(|rest| rest.starts_with('/'))
        {
            mounts.push((mount, root));
        }
    }
    // Inspect ALL coverage before source/subPath eligibility. A unique deepest
    // effective mount supplies the file; an unknown selected source never falls
    // back to an outer Secret. Generated /tmp can host a deeper authored Secret.
    let Some(deepest) = mounts.iter().map(|(_, root)| root.len()).max() else {
        return false;
    };
    mounts.retain(|(_, root)| root.len() == deepest);
    let [(mount, root)] = mounts.as_slice() else {
        return false;
    };
    if mount.get("subPathExpr").is_some() {
        return false;
    }
    let relative = if path == *root {
        mount["subPath"].as_str()
    } else if mount.get("subPath").is_none() {
        if *root == "/" {
            path.strip_prefix('/')
        } else {
            path.strip_prefix(*root)
                .and_then(|rest| rest.strip_prefix('/'))
        }
    } else {
        None
    };
    let Some(relative) = relative else {
        return false;
    };
    let volumes: Vec<_> = template
        .volumes
        .iter()
        .filter(|volume| volume["name"].as_str().is_some() && volume["name"] == mount["name"])
        .collect();
    let [volume] = volumes.as_slice() else {
        return false;
    };
    let secret = match required_file_source(volume) {
        Some(CredentialFileSource::Secret(secret)) => secret,
        Some(CredentialFileSource::External) => {
            // External hostPath/CSI contents are not inspected. Preserve the
            // token file shape without calling these Kubernetes Secrets.
            return relative == "token";
        }
        None => return false,
    };
    if let Some(items) = secret.get("items") {
        let Some(items) = items.as_array() else {
            return false;
        };
        let matching: Vec<_> = items
            .iter()
            .filter(|item| item["path"].as_str() == Some(relative))
            .collect();
        matches!(matching.as_slice(), [item] if item["key"].as_str().is_some_and(|key| !key.is_empty()))
    } else {
        !relative.is_empty() && !relative.contains('/')
    }
}

/// Some is a selected environment token's proof; None selects token-file policy.
fn hf_environment_credential(template: &PodTemplateConfig) -> Option<bool> {
    for name in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        let entries: Vec<_> = template
            .env
            .iter()
            .filter(|entry| entry["name"] == name)
            .collect();
        match entries.as_slice() {
            [] => continue,
            [entry] if entry.get("valueFrom").is_none() => {
                let Some(value) = entry["value"].as_str() else {
                    return Some(false);
                };
                // Raw truthiness precedes cleaning: whitespace shadows legacy
                // and selects the file; exactly empty permits the legacy name.
                if value.is_empty() {
                    continue;
                }
                aiperf_core::hf_credentials::clean_hf_token(value)?;
                return Some(false);
            }
            [_] => return Some(has_secret_env(template, name)),
            _ => return Some(false),
        }
    }
    None
}

fn has_hf_credential(template: &PodTemplateConfig) -> bool {
    if let Some(proven) = hf_environment_credential(template) {
        return proven;
    }
    use aiperf_core::hf_credentials::{HfTokenPathStyle, resolve_hf_token_path_from};
    use std::{cell::Cell, ffi::OsString, path::PathBuf};

    let uncertain = Cell::new(false);
    let env = |name: &str| -> Option<OsString> {
        // This is the final rendered role environment, not authored overrides.
        // Missing image/host variables remain unknown; never invent defaults.
        let entries: Vec<_> = template
            .env
            .iter()
            .filter(|entry| entry["name"].as_str() == Some(name))
            .collect();
        let entry = match entries.as_slice() {
            [] => return None,
            [entry] if entry.get("valueFrom").is_none() => *entry,
            _ => {
                uncertain.set(true);
                return None;
            }
        };
        match entry["value"].as_str() {
            // Kubelet's ordered $(VAR) preprocessing is not native $VAR
            // expansion. Without exact rendered evidence it proves no path.
            Some(value) if !value.contains("$(") => Some(value.into()),
            _ => {
                uncertain.set(true);
                None
            }
        }
    };
    let path = resolve_hf_token_path_from(
        env,
        || {
            env("HOME")
                .filter(|value| !value.is_empty())
                .map(PathBuf::from)
        },
        HfTokenPathStyle::Posix,
    );
    let Some(path) = path.and_then(|path| path.into_os_string().into_string().ok()) else {
        return false;
    };
    // Native resolution deliberately retains unknown variables literally.
    // Such a path cannot establish pod credential authority, even if a mount
    // with that spelling was authored. No host home/passwd/filesystem is read.
    !uncertain.get() && !path.contains('$') && mounts_credential_file(template, &path)
}

/// One unambiguous required Secret source, never a mixed projection or an
/// optional/non-boolean declaration. This does not prove contents or access.
fn required_secret_source(volume: &Value) -> Option<&Value> {
    let object = volume.as_object()?;
    if !volume["name"].as_str().is_some_and(|name| !name.is_empty()) {
        return None;
    }
    let mut sources = object
        .iter()
        .filter(|(name, value)| name.as_str() != "name" && !value.is_null());
    let (kind, source) = sources.next()?;
    if sources.next().is_some() {
        return None;
    }
    let (secret, name_key) = match kind.as_str() {
        "secret" => (source, "secretName"),
        "projected" => {
            let sources = source["sources"].as_array()?;
            let [source] = sources.as_slice() else {
                return None;
            };
            let mut fields = source
                .as_object()?
                .iter()
                .filter(|(_, value)| !value.is_null());
            let (kind, secret) = fields.next()?;
            if kind != "secret" || fields.next().is_some() {
                return None;
            }
            (secret, "name")
        }
        _ => return None,
    };
    (secret
        .get("optional")
        .is_none_or(|value| value.is_null() || value == false)
        && secret[name_key]
            .as_str()
            .is_some_and(|name| !name.is_empty()))
    .then_some(secret)
}

/// The kind of file declaration, never proof of mounted credential contents.
enum CredentialFileSource<'a> {
    Secret(&'a Value),
    External,
}

/// Accept one unambiguous credential-file source without reading mounted data.
fn required_file_source(volume: &Value) -> Option<CredentialFileSource<'_>> {
    if let Some(secret) = required_secret_source(volume) {
        return Some(CredentialFileSource::Secret(secret));
    }
    if !volume["name"].as_str().is_some_and(|name| !name.is_empty()) {
        return None;
    }
    let mut sources = volume
        .as_object()?
        .iter()
        .filter(|(name, value)| name.as_str() != "name" && !value.is_null());
    let (kind, source) = sources.next()?;
    if sources.next().is_some() {
        return None;
    }
    let accepted = match kind.as_str() {
        "hostPath" => source["path"].as_str().is_some_and(is_canonical_posix_path),
        "csi" => source["driver"]
            .as_str()
            .is_some_and(|driver| !driver.is_empty()),
        _ => false,
    };
    accepted.then_some(CredentialFileSource::External)
}

fn has_file_credential_declaration(template: &PodTemplateConfig) -> bool {
    let volumes = match template.extra_pod_spec.get("volumes") {
        Some(value) => value.as_array(),
        None => Some(&template.volumes),
    };
    volumes.is_some_and(|volumes| {
        volumes
            .iter()
            .any(|volume| required_file_source(volume).is_some())
    })
}

fn evaluate_private_hf(
    template: &PodTemplateConfig,
    evidence: CredentialEvidence<'_>,
) -> CheckResult {
    match evidence {
        CredentialEvidence::DeclarationOnly => match hf_environment_credential(template) {
            Some(true) => result(
                CheckStatus::Warn,
                "HF authentication Secret token is declared; final rendered-role credential proof is deferred (access not verified)",
            ),
            None if has_file_credential_declaration(template) => result(
                CheckStatus::Warn,
                "HF token-file declaration needs final rendered controller mount/volume proof; credential proof is deferred, not established",
            ),
            _ => result(
                CheckStatus::Fail,
                "HF dataset is private or gated, but no required Secret-backed token or supported credential-file declaration is available",
            ),
        },
        CredentialEvidence::RenderedJobSet(jobset) => {
            if rendered_controller_templates(jobset)
                .is_some_and(|roles| roles.iter().all(has_hf_credential))
            {
                result(
                    CheckStatus::Pass,
                    "HF dataset needs authentication; the rendered controller declares credential evidence (contents and access not verified)",
                )
            } else {
                result(CheckStatus::Fail, "HF dataset is private or gated, but final rendered controller credentials are missing, ambiguous, or not backed by a supported credential source")
                    .with_hints(vec!["Use required token Secrets or a provable token file in the final controller mount tree; generated mounts and final volume overrides participate. A local host token is not propagated.".into()])
            }
        }
    }
}

/// Pod-credential verdict from anonymous evidence, not the submitter's identity.
pub fn evaluate(
    reference: &RemoteRef,
    needs_auth: Option<bool>,
    template: &PodTemplateConfig,
    evidence: CredentialEvidence<'_>,
    now: DateTime<Utc>,
) -> CheckResult {
    let rendered = match evidence {
        CredentialEvidence::DeclarationOnly => None,
        CredentialEvidence::RenderedJobSet(jobset) => rendered_controller_templates(jobset),
    };
    let unavailable = PodTemplateConfig::default();
    let template = match evidence {
        CredentialEvidence::DeclarationOnly => template,
        CredentialEvidence::RenderedJobSet(_) => rendered
            .as_ref()
            .and_then(|roles| roles.first())
            .unwrap_or(&unavailable),
    };
    match reference.scheme() {
        RemoteScheme::Http | RemoteScheme::Https => evaluate_url(reference, now),
        RemoteScheme::Hf => match needs_auth {
            None => {
                let (message, hint) = if probe_origin_is_unverified(RemoteScheme::Hf, template) {
                    (
                        "Skipped the anonymous HF check: the controller does not select one explicit literal public-Hub HF_ENDPOINT; access and HF_TOKEN requirements remain unverified",
                        "For the public Hub, set --env-vars HF_ENDPOINT=https://huggingface.co or one literal spec.podTemplate.env entry with that value. For a mirror or image-selected endpoint, preserve it and verify access from the controller; a token alone does not establish endpoint access.",
                    )
                } else {
                    (
                        "Could not tell whether the HF dataset needs HF_TOKEN; acquisition is deferred to the controller",
                        "Check public-Hub connectivity from preflight and the controller, and whether offline mode is intentional. Visible credentials do not verify access or token validity.",
                    )
                };
                result(CheckStatus::Warn, message).with_hints(vec![hint.into()])
            }
            Some(true) => evaluate_private_hf(template, evidence),
            Some(false) => result(CheckStatus::Pass, "HF dataset is publicly readable"),
        },
        RemoteScheme::S3 => {
            if needs_auth == Some(false) {
                return result(CheckStatus::Pass, "S3 dataset is publicly readable");
            }
            let static_keys = has_secret_env(template, "AWS_ACCESS_KEY_ID")
                && has_secret_env(template, "AWS_SECRET_ACCESS_KEY")
                && (!template
                    .env
                    .iter()
                    .any(|entry| entry["name"] == "AWS_SESSION_TOKEN")
                    || has_secret_env(template, "AWS_SESSION_TOKEN"));
            let service_account = template
                .service_account_name
                .as_deref()
                .is_some_and(|name| !name.is_empty() && name != "default");
            if static_keys {
                result(
                    CheckStatus::Pass,
                    "S3 dataset declares controller Secret-backed AWS credentials (access not verified)",
                )
            } else if service_account {
                result(
                    CheckStatus::Warn,
                    "S3 anonymous access was not established; the controller uses a non-default service account, but AWS identity and bucket access are not verified",
                )
            } else {
                result(CheckStatus::Warn, "S3 anonymous access was not established and no complete Secret-backed AWS key pair is declared; node roles, IRSA and Pod Identity are not visible to preflight")
                .with_hints(vec!["Provide AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY using valueFrom.secretKeyRef (plus AWS_SESSION_TOKEN when required), or configure pod AWS identity. Only the controller acquires remote file datasets.".into()])
            }
        }
    }
}

fn probe_url(reference: &RemoteRef) -> Option<Url> {
    let parsed = reference.parsed();
    match reference.scheme() {
        RemoteScheme::Hf => {
            let mut url = Url::parse("https://huggingface.co/api/datasets/").ok()?;
            {
                let mut segments = url.path_segments_mut().ok()?;
                segments
                    .pop_if_empty()
                    .extend(parsed.location().split('/'))
                    .push("revision")
                    .push(
                        reference
                            .resolved_version()
                            .or_else(|| parsed.revision())
                            .unwrap_or("main"),
                    );
            }
            Some(url)
        }
        RemoteScheme::S3 => {
            let mut url = Url::parse("https://s3.amazonaws.com/").ok()?;
            {
                let mut segments = url.path_segments_mut().ok()?;
                segments
                    .pop_if_empty()
                    .push(parsed.location())
                    .extend(parsed.path().unwrap_or("").split('/'));
                if parsed.is_container() {
                    segments.pop_if_empty().push("aiperf.json");
                }
            }
            if let Some(version) = parsed.revision() {
                url.query_pairs_mut().append_pair("versionId", version);
            }
            Some(url)
        }
        _ => None,
    }
}

// No redirects, ambient proxies, cookies, netrc or credential providers. Even
// errors and bodies are untrusted; classify bounded metadata without echoing it.
async fn probe_at(client: &reqwest::Client, url: Url, scheme: RemoteScheme) -> Option<bool> {
    let response = if scheme == RemoteScheme::S3 {
        client.head(url)
    } else {
        client.get(url)
    }
    .send()
    .await
    .ok()?;
    let status = response.status();
    if scheme == RemoteScheme::S3 {
        return if status.is_success() {
            Some(false)
        } else if matches!(status.as_u16(), 401 | 403) {
            Some(true)
        } else {
            None
        };
    }
    if response
        .headers()
        .get("x-error-code")
        .is_some_and(|value| value == "RevisionNotFound")
    {
        return None;
    }
    if matches!(status.as_u16(), 401 | 403)
        || (status.as_u16() == 404
            && response
                .headers()
                .get("x-error-code")
                .is_some_and(|code| code == "RepoNotFound"))
    {
        return Some(true);
    }
    if !status.is_success() {
        return None;
    }
    let mut response = response;
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.ok()? {
        if body.len().checked_add(chunk.len())? > 1_048_576 {
            return None;
        }
        body.extend_from_slice(&chunk);
    }
    let value: Value = serde_json::from_slice(&body).ok()?;
    let private = value.get("private")?.as_bool()?;
    let gated = match value.get("gated")? {
        Value::Bool(value) => *value,
        Value::String(value) => !value.is_empty(),
        _ => return None,
    };
    Some(private || gated)
}

#[cfg(any(test, feature = "test-util"))]
type TestRemoteProbe = Rc<dyn Fn(&RemoteRef) -> Option<bool>>;

#[cfg(any(test, feature = "test-util"))]
thread_local! {
    static TEST_REMOTE_PROBE: std::cell::RefCell<Option<TestRemoteProbe>> =
        const { std::cell::RefCell::new(None) };
}

/// Inject anonymous metadata only for an in-process, synchronous test scope.
///
/// Expiry, offline policy, endpoint provenance and credential evaluation still
/// run normally. No environment/CLI switch selects this hook; it is absent
/// without `test-util` in non-test builds and is not inherited by subprocesses.
/// Nested scopes and unwinding restore the previous callback. The action must
/// finish all probe futures before returning and stay on the calling thread.
#[cfg(any(test, feature = "test-util"))]
pub fn with_remote_probe_for_test<T>(
    probe: impl Fn(&RemoteRef) -> Option<bool> + 'static,
    action: impl FnOnce() -> T,
) -> T {
    struct Restore(Option<TestRemoteProbe>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_REMOTE_PROBE.with(|slot| {
                slot.replace(self.0.take());
            });
        }
    }
    let previous = TEST_REMOTE_PROBE.with(|slot| slot.replace(Some(Rc::new(probe))));
    let _restore = Restore(previous);
    action()
}

/// Probe all remote sources anonymously and return one explicit status.
/// Unknown/connection failures defer acquisition to the controller and never claim access.
/// `now` is the caller's wall-clock observation; probe deadlines use its Clock.
pub async fn check(
    benchmark: &Value,
    template: &PodTemplateConfig,
    evidence: CredentialEvidence<'_>,
    clock: Rc<dyn Clock>,
    now: DateTime<Utc>,
) -> CheckResult {
    let offline = ["AIPERF_DATASET_REMOTE_OFFLINE", "HF_HUB_OFFLINE"]
        .into_iter()
        .any(|name| {
            aiperf_core::env::read_raw_os(name)
                .and_then(|value| value.into_string().ok())
                .is_some_and(|value| {
                    matches!(
                        value.trim().to_ascii_lowercase().as_str(),
                        "1" | "true" | "yes" | "on"
                    )
                })
        });
    let client = if offline {
        None
    } else {
        reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .ok()
    };
    let rendered = match evidence {
        CredentialEvidence::DeclarationOnly => None,
        CredentialEvidence::RenderedJobSet(jobset) => rendered_controller_templates(jobset),
    };
    let unavailable = PodTemplateConfig::default();
    let probe_template = match evidence {
        CredentialEvidence::DeclarationOnly => template,
        CredentialEvidence::RenderedJobSet(_) => rendered
            .as_ref()
            .and_then(|roles| roles.first())
            .unwrap_or(&unavailable),
    };
    check_with_probe(benchmark, template, evidence, clock, now, |reference| {
        let client = client.clone();
        let custom_origin = probe_origin_is_unverified(reference.scheme(), probe_template);
        async move {
            if custom_origin {
                return None;
            }
            match (client, probe_url(&reference)) {
                (Some(client), Some(url)) => {
                    #[cfg(any(test, feature = "test-util"))]
                    if let Some(probe) = TEST_REMOTE_PROBE.with(|slot| slot.borrow().clone()) {
                        return probe(&reference);
                    }
                    probe_at(&client, url, reference.scheme()).await
                }
                _ => None,
            }
        }
    })
    .await
}

/// Run the producer check before credential redaction or source acquisition.
/// HTTP is inspected locally; HF/S3 probes are anonymous and offline-aware.
pub fn report_for_runs<'a>(
    runs: impl IntoIterator<Item = &'a aiperf_core::config::model::BenchmarkRun>,
    template: Option<&Value>,
    evidence: CredentialEvidence<'_>,
) -> Result<(), String> {
    let mut refs = Vec::new();
    for run in runs {
        let benchmark = serde_json::to_value(&run.cfg)
            .map_err(|_| "cannot encode remote dataset preflight view".to_owned())?;
        for reference in references(&benchmark).map_err(str::to_owned)? {
            if !refs.contains(&reference) {
                refs.push(reference);
            }
        }
    }
    if refs.is_empty() {
        return Ok(());
    }
    let benchmark = serde_json::json!({"datasets":refs.iter().map(|reference| serde_json::json!({"path":{"ref":reference.raw(),"resolved_version":reference.resolved_version()}})).collect::<Vec<_>>()});
    report_for_benchmark(&benchmark, template, evidence)
}

/// Check authored file-reference positions before planning can acquire sources.
/// Uses the same policy as typed-run and operator checks; the caller must finish
/// transport admission first and supply actual rendered evidence when available.
pub fn report_for_benchmark(
    benchmark: &Value,
    template: Option<&Value>,
    evidence: CredentialEvidence<'_>,
) -> Result<(), String> {
    if references(benchmark).map_err(str::to_owned)?.is_empty() {
        return Ok(());
    }
    require_unexpired(benchmark, Utc::now())?;
    let template = PodTemplateConfig::from_value(template.unwrap_or(&Value::Null));
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|_| "cannot create remote dataset preflight runtime".to_owned())?;
    let check = runtime.block_on(check(
        benchmark,
        &template,
        evidence,
        aiperf_core::clock::RealClock::new(),
        Utc::now(),
    ));
    let message = format!(
        "Remote Datasets: {}. {}",
        check.message,
        check.hints.join(" ")
    );
    match check.status {
        CheckStatus::Fail => Err(message),
        CheckStatus::Warn => aiperf_core::terminal::output::emit_err(&format!("WARN {message}\n"))
            .map_err(|_| "cannot write remote dataset preflight warning".to_owned()),
        _ => Ok(()),
    }
}

/// Read one explicit runtime-binding literal, never image/envFrom or host state.
fn literal_env<'a>(template: &'a PodTemplateConfig, name: &str) -> Option<&'a str> {
    let entries: Vec<_> = template
        .env
        .iter()
        .filter(|entry| entry["name"] == name)
        .collect();
    let [entry] = entries.as_slice() else {
        return None;
    };
    let entry = *entry;
    if entry.get("valueFrom").is_some() {
        return None;
    }
    entry["value"].as_str()
}

/// Missing endpoint provenance is uncertainty, not permission to probe a fallback.
fn probe_origin_is_unverified(scheme: RemoteScheme, template: &PodTemplateConfig) -> bool {
    match scheme {
        RemoteScheme::Hf => literal_env(template, "HF_ENDPOINT")
            .is_none_or(|endpoint| endpoint.trim_end_matches('/') != "https://huggingface.co"),
        RemoteScheme::S3 => {
            // Acquisition selects nonempty service-specific env before global
            // env, then SDK/image config. An explicit empty service override is
            // needed before a global literal can rule out an image override.
            let endpoint = match literal_env(template, "AWS_ENDPOINT_URL_S3") {
                Some("") => literal_env(template, "AWS_ENDPOINT_URL"),
                endpoint => endpoint,
            };
            !matches!(
                endpoint,
                Some("https://s3.amazonaws.com" | "https://s3.amazonaws.com/")
            )
        }
        _ => false,
    }
}

async fn check_with_probe<F, Fut>(
    benchmark: &Value,
    template: &PodTemplateConfig,
    evidence: CredentialEvidence<'_>,
    clock: Rc<dyn Clock>,
    now: DateTime<Utc>,
    probe: F,
) -> CheckResult
where
    F: Fn(RemoteRef) -> Fut,
    Fut: std::future::Future<Output = Option<bool>>,
{
    let refs = match references(benchmark) {
        Ok(refs) => refs,
        Err(message) => return result(CheckStatus::Fail, message),
    };
    if refs.is_empty() {
        return result(CheckStatus::Skip, "No remote dataset references");
    }
    if let Err(message) = require_unexpired(benchmark, now) {
        return result(CheckStatus::Fail, message);
    }
    let checks = join_all(refs.iter().map(|reference| {
        let clock = clock.clone();
        let pending = probe(reference.clone());
        async move {
            let needs_auth = timeout_at(
                &clock,
                clock.now_ns().saturating_add(10_000_000_000),
                pending,
            )
            .await
            .ok()
            .flatten();
            evaluate(reference, needs_auth, template, evidence, now)
        }
    }))
    .await;
    let status = if checks.iter().any(|check| check.status == CheckStatus::Fail) {
        CheckStatus::Fail
    } else if checks.iter().any(|check| check.status == CheckStatus::Warn) {
        CheckStatus::Warn
    } else {
        CheckStatus::Pass
    };
    result(
        status,
        checks
            .iter()
            .map(|check| check.message.as_str())
            .collect::<Vec<_>>()
            .join("; "),
    )
    .with_hints(
        checks
            .into_iter()
            .flat_map(|check| check.hints)
            .chain([ACQUISITION.to_owned()])
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// Use the real role renderer even for focused proof controls: its generated
    /// mounts/default environment and final extraPodSpec merges are inputs.
    fn rendered_spec(
        template: &PodTemplateConfig,
    ) -> crate::operator::objects::jobset::AIPerfJobSetSpec {
        use crate::operator::objects::{
            environment::ManifestEnvironment,
            jobset::{AIPerfJobSetSpec, ResourceMode},
            placement::SchedulingConfig,
        };
        AIPerfJobSetSpec {
            name: "proof-job".into(),
            namespace: "bench".into(),
            job_id: "proof-job".into(),
            incarnation_uid: "uid".into(),
            image: "img:1".into(),
            image_pull_policy: None,
            resource_mode: ResourceMode::Burstable,
            controller_hub_http_bind: None,
            remote_dataset: true,
            worker_replicas: 1,
            ttl_seconds: None,
            keep_failed_pods: false,
            pod_template: template.clone(),
            scheduling: SchedulingConfig::default(),
            name_label: None,
            extra_annotations: BTreeMap::new(),
            environment: ManifestEnvironment::default(),
        }
    }

    fn evaluate(
        reference: &RemoteRef,
        needs_auth: Option<bool>,
        template: &PodTemplateConfig,
        now: DateTime<Utc>,
    ) -> CheckResult {
        let manifest = rendered_spec(template)
            .to_k8s_manifest()
            .expect("final native role manifest");
        super::evaluate(
            reference,
            needs_auth,
            template,
            CredentialEvidence::RenderedJobSet(&manifest),
            now,
        )
    }

    fn has_hf_credential(template: &PodTemplateConfig) -> bool {
        let manifest = rendered_spec(template)
            .to_k8s_manifest()
            .expect("final native role manifest");
        rendered_controller_templates(&manifest)
            .expect("controller role")
            .iter()
            .all(super::has_hf_credential)
    }

    fn now() -> DateTime<Utc> {
        DateTime::parse_from_rfc3339("2026-11-14T00:00:00Z")
            .unwrap()
            .with_timezone(&Utc)
    }
    fn reference(raw: &str) -> RemoteRef {
        RemoteRef::new(raw).unwrap()
    }
    fn secret(name: &str) -> Value {
        json!({"name":name,"valueFrom":{"secretKeyRef":{"name":"dataset-auth","key":name}}})
    }

    #[test]
    fn test_probe_scope_restores_nested_callbacks_and_unwinding() {
        let source = reference("hf://org/repo/data.jsonl");
        assert!(TEST_REMOTE_PROBE.with(|slot| slot.borrow().is_none()));
        with_remote_probe_for_test(
            |_| Some(true),
            || {
                let probe = TEST_REMOTE_PROBE
                    .with(|slot| slot.borrow().clone())
                    .unwrap();
                assert_eq!(probe(&source), Some(true));
                let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    with_remote_probe_for_test(
                        |_| Some(false),
                        || {
                            let probe = TEST_REMOTE_PROBE
                                .with(|slot| slot.borrow().clone())
                                .unwrap();
                            assert_eq!(probe(&source), Some(false));
                            panic!("restore scoped metadata injection");
                        },
                    );
                }));
                assert!(unwind.is_err());
                let restored = TEST_REMOTE_PROBE
                    .with(|slot| slot.borrow().clone())
                    .unwrap();
                assert_eq!(restored(&source), Some(true));
            },
        );
        assert!(TEST_REMOTE_PROBE.with(|slot| slot.borrow().is_none()));
    }

    #[test]
    fn injected_metadata_dispatch_deduplicates_hf_and_s3_without_origin_access() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::injected_metadata_dispatch_deduplicates_hf_and_s3_without_origin_access"
            ),
            &[
                ("HF_HUB_OFFLINE", Some("0")),
                ("AIPERF_DATASET_REMOTE_OFFLINE", Some("0")),
            ],
        ) {
            return;
        }
        crate::operator::handlers::fake_kube::initialize_crypto_provider();
        let counts = Rc::new(std::cell::RefCell::new(BTreeMap::<String, usize>::new()));
        let observed = counts.clone();
        let template = PodTemplateConfig::from_value(&json!({"env":[
            {"name":"HF_ENDPOINT","value":"https://huggingface.co"},
            {"name":"AWS_ENDPOINT_URL_S3","value":"https://s3.amazonaws.com"}
        ]}));
        let benchmark = json!({"datasets":[
            {"path":"hf://org/repo/data.jsonl"}, {"path":"hf://org/repo/data.jsonl"},
            {"path":"s3://bucket/data.jsonl"}, {"path":"s3://bucket/data.jsonl"},
            {"path":"https://must-not-contact.invalid/data"}
        ]});
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        let clock: Rc<dyn Clock> = sim.clone();
        let check = with_remote_probe_for_test(
            move |reference| {
                assert!(matches!(
                    reference.scheme(),
                    RemoteScheme::Hf | RemoteScheme::S3
                ));
                *observed
                    .borrow_mut()
                    .entry(reference.canonical())
                    .or_default() += 1;
                Some(true)
            },
            || {
                aiperf_core::clock::drive_sim_body(
                    sim,
                    check(
                        &benchmark,
                        &template,
                        CredentialEvidence::DeclarationOnly,
                        clock,
                        now(),
                    ),
                )
            },
        );
        assert_eq!(
            check.status,
            CheckStatus::Fail,
            "missing private HF credentials still fail"
        );
        assert_eq!(counts.borrow().len(), 2);
        assert!(counts.borrow().values().all(|count| *count == 1));
    }

    #[test]
    fn injected_probe_cannot_bypass_expiry_or_unknown_endpoint_policy() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::injected_probe_cannot_bypass_expiry_or_unknown_endpoint_policy"
            ),
            &[
                ("HF_HUB_OFFLINE", Some("0")),
                ("AIPERF_DATASET_REMOTE_OFFLINE", Some("0")),
            ],
        ) {
            return;
        }
        crate::operator::handlers::fake_kube::initialize_crypto_provider();
        for (benchmark, expected) in [
            (
                json!({"datasets":[{"path":"hf://org/repo/data.jsonl"},{"path":"s3://bucket/data.jsonl"}]}),
                CheckStatus::Warn,
            ),
            (
                json!({"datasets":[{"path":"https://origin.invalid/data?sig=canary&Expires=1"},{"path":"hf://org/repo/data.jsonl"}]}),
                CheckStatus::Fail,
            ),
        ] {
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            let clock: Rc<dyn Clock> = sim.clone();
            let template = if expected == CheckStatus::Fail {
                PodTemplateConfig::from_value(&json!({"env":[
                    {"name":"HF_ENDPOINT","value":"https://huggingface.co"}
                ]}))
            } else {
                PodTemplateConfig::default()
            };
            let check = with_remote_probe_for_test(
                |_| panic!("metadata dispatch must be gated"),
                || {
                    aiperf_core::clock::drive_sim_body(
                        sim,
                        check(
                            &benchmark,
                            &template,
                            CredentialEvidence::DeclarationOnly,
                            clock,
                            now(),
                        ),
                    )
                },
            );
            assert_eq!(check.status, expected);
        }
    }

    #[test]
    fn injected_probe_cannot_bypass_offline_policy() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::injected_probe_cannot_bypass_offline_policy"
            ),
            &[
                ("HF_HUB_OFFLINE", Some("1")),
                ("AIPERF_DATASET_REMOTE_OFFLINE", Some("1")),
            ],
        ) {
            return;
        }
        let benchmark = json!({"datasets":[
            {"path":"hf://org/repo/data.jsonl"}, {"path":"s3://bucket/data.jsonl"}
        ]});
        let template = PodTemplateConfig::from_value(&json!({"env":[
            {"name":"HF_ENDPOINT","value":"https://huggingface.co"},
            {"name":"AWS_ENDPOINT_URL_S3","value":"https://s3.amazonaws.com"}
        ]}));
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        let clock: Rc<dyn Clock> = sim.clone();
        let check = with_remote_probe_for_test(
            |_| panic!("offline metadata dispatch"),
            || {
                aiperf_core::clock::drive_sim_body(
                    sim,
                    check(
                        &benchmark,
                        &template,
                        CredentialEvidence::DeclarationOnly,
                        clock,
                        now(),
                    ),
                )
            },
        );
        assert_eq!(check.status, CheckStatus::Warn);
    }

    #[test]
    fn typed_run_inspection_covers_bare_and_redacted_controller_inputs() {
        let bytes = serde_json::to_vec(&json!({
            "benchmark_id":"remote", "artifact_dir":"/tmp/remote",
            "cfg":{"datasets":[
                {"type":"file","sampling":"sequential","options":{},"path":"/tmp/local"},
                {"type":"file","sampling":"sequential","options":{},"path":"https://bucket.test/data?X-Amz-Signature=secret-canary"}
            ]},
            "cli_command":null,"label":"","random_seed":null,
            "planned_replay_traces":[],"sweep_id":null,"trial":0,
            "variation":null,"variables":{}
        })).unwrap();
        let bare = references(&benchmark_from_run_config(&bytes).unwrap()).unwrap();
        assert_eq!(bare.len(), 1);
        assert!(!bare[0].display().contains("secret-canary"));
        let run =
            serde_json::from_slice::<aiperf_core::config::model::BenchmarkRun>(&bytes).unwrap();
        let (projection, _) =
            aiperf_core::protocol::controller::join::projection::SecretFreeRun::extract_platform(
                &run,
            )
            .unwrap();
        let encoded =
            aiperf_core::protocol::controller::encode_controller_projection(&projection).unwrap();
        let projected =
            references(&benchmark_from_run_config(encoded.as_bytes()).unwrap()).unwrap();
        assert_eq!(projected.len(), 1);
        assert_eq!(projected[0].canonical(), bare[0].canonical());
        for invalid in [
            b"not json".as_slice(),
            br#"{"run":{"cfg":{"datasets":[]}}}"#,
        ] {
            assert!(benchmark_from_run_config(invalid).is_err());
        }
    }

    #[test]
    fn endpoint_provenance_requires_explicit_runtime_binding_and_precedence() {
        let template = |env| PodTemplateConfig::from_value(&json!({"env":env}));
        for endpoint in ["https://huggingface.co", "https://huggingface.co/"] {
            assert!(!probe_origin_is_unverified(
                RemoteScheme::Hf,
                &template(json!([
                    {"name":"HF_ENDPOINT","value":endpoint}
                ]))
            ));
        }
        for env in [
            json!([]),
            json!([{"name":"HF_ENDPOINT","value":""}]),
            json!([{"name":"HF_ENDPOINT","value":"https://mirror.invalid/private-canary"}]),
            json!([secret("HF_ENDPOINT")]),
            json!([{"name":"HF_ENDPOINT","value":"https://huggingface.co"}, {"name":"HF_ENDPOINT","value":"https://huggingface.co"}]),
        ] {
            assert!(probe_origin_is_unverified(RemoteScheme::Hf, &template(env)));
        }
        for endpoint in ["https://s3.amazonaws.com", "https://s3.amazonaws.com/"] {
            let env = json!([
                {"name":"AWS_ENDPOINT_URL_S3","value":endpoint},
                {"name":"AWS_ENDPOINT_URL","value":"https://unselected.invalid"}
            ]);
            assert!(!probe_origin_is_unverified(
                RemoteScheme::S3,
                &template(env)
            ));
        }
        assert!(!probe_origin_is_unverified(
            RemoteScheme::S3,
            &template(json!([
                {"name":"AWS_ENDPOINT_URL_S3","value":""},
                {"name":"AWS_ENDPOINT_URL","value":"https://s3.amazonaws.com"}
            ]))
        ));
        for env in [
            json!([]),
            json!([{"name":"AWS_ENDPOINT_URL","value":"https://s3.amazonaws.com"}]),
            json!([{"name":"AWS_ENDPOINT_URL_S3","value":"https://mirror.invalid/private-canary"}, {"name":"AWS_ENDPOINT_URL","value":"https://s3.amazonaws.com"}]),
            json!([{"name":"AWS_ENDPOINT_URL_S3","value":"https://s3.amazonaws.com//"}]),
            json!([secret("AWS_ENDPOINT_URL_S3")]),
            json!([{"name":"AWS_ENDPOINT_URL_S3","value":"https://s3.amazonaws.com"}, {"name":"AWS_ENDPOINT_URL_S3","value":"https://s3.amazonaws.com"}]),
        ] {
            assert!(probe_origin_is_unverified(RemoteScheme::S3, &template(env)));
        }
        let template = template(json!([{"name":"HF_ENDPOINT","value":"https://huggingface.co"}]));
        let mut manifest = rendered_spec(&template).to_k8s_manifest().unwrap();
        manifest["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]["spec"]["containers"]
            [0]["env"] = json!([{"name":"HF_ENDPOINT","value":"https://mirror.invalid"}]);
        let rendered = rendered_controller_templates(&manifest).unwrap();
        assert!(probe_origin_is_unverified(RemoteScheme::Hf, &rendered[0]));
    }

    #[test]
    fn malformed_signed_expiry_fails_but_unsigned_business_fields_do_not() {
        for query in [
            "X-Amz-Date=&X-Amz-Expires=&Expires=1794614400&Signature=private-canary",
            "X-Amz-Date=20261114T000000Z&Signature=private-canary",
            "Expires=garbage&sig=private-canary",
            "se=999999999999999999999999&sig=private-canary",
        ] {
            let check = evaluate_url(
                &reference(&format!("https://origin.invalid/data?{query}")),
                now(),
            );
            assert_eq!(check.status, CheckStatus::Fail);
            assert!(
                !serde_json::to_string(&check)
                    .unwrap()
                    .contains("private-canary")
            );
        }
        assert_eq!(
            evaluate_url(
                &reference("https://origin.invalid/data?Expires=garbage"),
                now()
            )
            .status,
            CheckStatus::Pass
        );
    }

    #[test]
    fn invalid_expiry_extremes_fail_for_raw_and_preredacted_signatures() {
        for query in [
            "X-Amz-Date=20261111T000000Z&X-Amz-Expires=9223372036854775807",
            "X-Amz-Date=20261111T000000Z&X-Amz-Expires=-9223372036854775808",
            "X-Goog-Date=20261111T000000Z&X-Goog-Expires=9223372036854775807",
            "X-Goog-Date=20261111T000000Z&X-Goog-Expires=-9223372036854775808",
            "X-Amz-Date=20261111T000000Z&X-Amz-Expires=9223372036854775",
            "X-Amz-Date=not-a-date&X-Amz-Expires=3600",
            "X-Amz-Date=20261111T000000Z&X-Amz-Expires=not-a-duration",
            "X-Amz-Date=20261111T000000Z",
            "X-Amz-Expires=3600",
            "X-Goog-Date=20261111T000000Z",
            "X-Goog-Expires=3600",
            "Expires=9223372036854775807",
            "Expires=-9223372036854775808",
            "Expires=not-an-epoch",
            "se=not-a-date",
        ] {
            for secret in ["expiry-canary", "<redacted>"] {
                let raw = format!("https://origin.invalid/data?{query}&X-Amz-Signature={secret}");
                assert!(presigned_expiry(&raw).is_none());
                let check = evaluate_url(&reference(&raw), now());
                assert_eq!(check.status, CheckStatus::Fail, "{query}");
                assert!(check.message.contains("invalid expiry"));
                assert!(
                    !serde_json::to_string(&check)
                        .unwrap()
                        .contains("expiry-canary")
                );
            }
        }
        for (remaining, expected) in [
            (0, CheckStatus::Fail),
            (3599, CheckStatus::Warn),
            (3600, CheckStatus::Pass),
        ] {
            let source = reference(&format!(
                "https://origin.invalid/data?Signature=<redacted>&Expires={}",
                now().timestamp() + remaining,
            ));
            assert_eq!(evaluate_url(&source, now()).status, expected);
        }
        let no_expiry = evaluate_url(
            &reference("https://origin.invalid/data?Signature=expiry-canary"),
            now(),
        );
        assert_eq!(no_expiry.status, CheckStatus::Pass);
        assert!(no_expiry.message.contains("states no expiry"));
        assert!(
            !serde_json::to_string(&no_expiry)
                .unwrap()
                .contains("expiry-canary")
        );
        assert_eq!(
            evaluate_url(
                &reference("https://origin.invalid/data?se=application-selector"),
                now()
            )
            .status,
            CheckStatus::Pass
        );
    }

    #[test]
    fn unknown_hf_endpoint_hints_preserve_settings_and_redact_authority() {
        let source = reference("hf://org/private/data.jsonl");
        for authored in [
            json!({"image":"nvcr.io/nvidia/aiperf:latest"}),
            json!({"image":"example.test/custom:latest"}),
            json!({"env":[{"name":"HF_ENDPOINT","value":"https://user:hint-canary@mirror.invalid/?token=hint-canary"}]}),
            json!({"envFrom":[{"secretRef":{"name":"hub-settings"}}]}),
        ] {
            let template = PodTemplateConfig::from_value(&authored);
            let before = template.clone();
            let check = super::evaluate(
                &source,
                None,
                &template,
                CredentialEvidence::DeclarationOnly,
                now(),
            );
            assert_eq!(check.status, CheckStatus::Warn);
            assert!(check.message.contains("Skipped"));
            assert!(check.message.contains("unverified"));
            let hints = check.hints.join(" ");
            assert!(hints.contains("HF_ENDPOINT=https://huggingface.co"));
            assert!(hints.contains("preserve"));
            assert!(hints.contains("controller"));
            assert!(
                !serde_json::to_string(&check)
                    .unwrap()
                    .contains("hint-canary")
            );
            assert_eq!(
                template, before,
                "preflight must not rewrite endpoint authority"
            );
        }
        let explicit = PodTemplateConfig::from_value(&json!({"env":[
            {"name":"HF_ENDPOINT","value":"https://huggingface.co"}
        ]}));
        let check = super::evaluate(
            &source,
            None,
            &explicit,
            CredentialEvidence::DeclarationOnly,
            now(),
        );
        assert_eq!(check.status, CheckStatus::Warn);
        assert!(!check.message.contains("Skipped"));
        assert!(check.hints.join(" ").contains("offline"));
    }

    #[test]
    fn required_projected_secret_file_is_provable_but_optional_is_not() {
        let source = reference("hf://org/private/data.jsonl");
        for optional in [false, true] {
            let template = PodTemplateConfig::from_value(&json!({
                "env":[{"name":"HF_TOKEN_PATH","value":"/auth/token"}],
                "volumes":[{"name":"hf","projected":{"sources":[
                    {"secret":{"name":"hf-auth","optional":optional,"items":[{"key":"private","path":"token"}]}}
                ]}}],
                "volumeMounts":[{"name":"hf","mountPath":"/auth"}]
            }));
            assert_eq!(
                evaluate(&source, Some(true), &template, now()).status,
                if optional {
                    CheckStatus::Fail
                } else {
                    CheckStatus::Pass
                }
            );
        }
    }

    #[test]
    fn safe_external_token_mounts_are_evidence_not_secret_content_proof() {
        for source in [
            json!({"hostPath":{"path":"/safe/hf"}}),
            json!({"csi":{"driver":"secrets.example.test"}}),
        ] {
            let mut volume = source;
            volume["name"] = json!("hf");
            let template = PodTemplateConfig::from_value(&json!({
                "env":[{"name":"HF_TOKEN_PATH","value":"/auth/token"}],
                "volumes":[volume],"volumeMounts":[{"name":"hf","mountPath":"/auth"}]
            }));
            assert!(super::has_hf_credential(&template));
            assert_eq!(
                evaluate(
                    &reference("hf://org/repo/data.jsonl"),
                    Some(true),
                    &template,
                    now()
                )
                .status,
                CheckStatus::Pass
            );
        }
        for source in [
            json!({"hostPath":{"path":"relative"}}),
            json!({"hostPath":{"path":"/safe/../other"}}),
            json!({"csi":{"driver":""}}),
            json!({"csi":{"driver":"driver"},"secret":{"secretName":"hf"}}),
        ] {
            let mut volume = source;
            volume["name"] = json!("hf");
            assert!(required_file_source(&volume).is_none());
        }
    }

    #[test]
    fn expiry_formats_and_boundaries_are_oracle_compatible_without_leaking_urls() {
        for query in [
            "X-Amz-Date=20261113T230000Z&X-Amz-Expires=3600&X-Amz-Signature=private-canary",
            "x-goog-date=20261113T230000Z&x-goog-expires=3600&x-goog-signature=private-canary",
            "Expires=1794614400&Signature=private-canary",
            "se=2026-11-14T00%3A00%3A00Z&sig=private-canary",
            "se=2026-11-14&sig=private-canary",
            "se=2026-11-14T00%3A00%3A00.000&sig=private-canary",
            "se=2026-11-14T00%3A00Z&sig=private-canary",
            "se=2026-11-14T00%3A00&sig=private-canary",
            "Expires=%201794614400%20&Signature=private-canary",
        ] {
            let raw = format!("https://origin.invalid/data?{query}");
            assert_eq!(presigned_expiry(&raw), Some(now()));
            let check = evaluate_url(&reference(&raw), now());
            assert_eq!(check.status, CheckStatus::Fail);
            assert!(
                !serde_json::to_string(&check)
                    .unwrap()
                    .contains("private-canary")
            );
            assert!(!check.message.contains("origin.invalid"));
        }
        let check = |seconds| {
            evaluate_url(
                &reference(&format!(
                    "https://origin.invalid/data?sig=private-canary&Expires={}",
                    now().timestamp() + seconds
                )),
                now(),
            )
        };
        assert_eq!(check(3599).status, CheckStatus::Warn);
        assert_eq!(check(3600).status, CheckStatus::Pass);
        assert_eq!(check(0).status, CheckStatus::Fail);
        for expiry in ["garbage", "999999999999999999999999"] {
            assert!(presigned_expiry(&format!("https://o.invalid?Expires={expiry}")).is_none());
        }
        // Non-signing business parameters do not become credential deadlines.
        assert_eq!(
            evaluate_url(&reference("https://o.invalid/data?Expires=1"), now()).status,
            CheckStatus::Pass
        );
    }

    #[test]
    fn all_dataset_positions_but_not_inline_record_urls_are_checked() {
        let benchmark = json!({"dataset":{"path":"hf://org/repo/file.jsonl"},"datasets":[
            {"path":{"ref":"https://origin.invalid/data?sig=private-canary&Expires=1"}},
            {"records":[{"path":"s3://bucket/not-a-source"}]}
        ]});
        assert_eq!(references(&benchmark).unwrap().len(), 2);
        let error = require_unexpired(&benchmark, now()).unwrap_err();
        assert!(error.contains("expired"));
        assert!(!error.contains("private-canary"));
        assert_eq!(
            references(&json!({"datasets":{"named":{"path":"s3://bucket/data"}}}))
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn hf_auth_requires_unambiguous_required_secret_and_actual_mounted_path() {
        let source = reference("hf://org/repo@main/data.jsonl");
        let verdict = |template: Value| {
            evaluate(
                &source,
                Some(true),
                &PodTemplateConfig::from_value(&template),
                now(),
            )
            .status
        };
        assert_eq!(
            verdict(json!({"env":[secret("HF_TOKEN")]})),
            CheckStatus::Pass
        );
        for env in [
            json!([{"name":"HF_TOKEN","value":"private-canary"}]),
            json!([{"name":"HF_TOKEN","valueFrom":{"configMapKeyRef":{"name":"public","key":"token"}}}]),
            json!([{"name":"HF_TOKEN","valueFrom":{"secretKeyRef":{"name":"auth","key":"token","optional":true}}}]),
            json!([{"name":"HF_TOKEN","valueFrom":{"secretKeyRef":{"name":"auth","key":"token","optional":"false"}}}]),
            json!([{"name":"HF_TOKEN","value":"literal","valueFrom":{"secretKeyRef":{"name":"auth","key":"token"}}}]),
            json!([secret("HF_TOKEN"), secret("HF_TOKEN")]),
        ] {
            assert_eq!(verdict(json!({"env":env})), CheckStatus::Fail);
        }
        let mut mounted = json!({"volumes":[{"name":"auth","secret":{"secretName":"hf","items":[{"key":"token","path":"hf-token"}]}}],
            "volumeMounts":[{"name":"auth","mountPath":"/auth","readOnly":true}],
            "env":[{"name":"HF_TOKEN_PATH","value":"/auth/hf-token"}]});
        assert_eq!(verdict(mounted.clone()), CheckStatus::Pass);
        mounted["env"][0]["value"] = json!("/auth/not-the-token");
        assert_eq!(verdict(mounted.clone()), CheckStatus::Fail);
        mounted["env"][0]["value"] = json!("/auth/../token");
        assert_eq!(verdict(mounted), CheckStatus::Fail);
        assert_eq!(
            evaluate(&source, None, &PodTemplateConfig::default(), now()).status,
            CheckStatus::Warn
        );
        assert_eq!(
            evaluate(&source, Some(false), &PodTemplateConfig::default(), now()).status,
            CheckStatus::Pass
        );
    }

    #[test]
    fn hf_secret_proof_counts_masking_mounts_before_subpath_resolution() {
        let base = json!({
            "volumes": [
                {"name":"hf","secret":{"secretName":"hf-auth","items":[{"key":"token","path":"private/token"}]}},
                {"name":"public","configMap":{"name":"public-cache","items":[{"key":"token","path":"cache/token"}]}}
            ],
            "volumeMounts":[{"name":"hf","mountPath":"/auth"}],
            "env":[{"name":"HF_TOKEN_PATH","value":"/auth/private/token"}]
        });
        let source = reference("hf://org/repo/data.jsonl");
        let status = |template: &Value| {
            evaluate(
                &source,
                Some(true),
                &PodTemplateConfig::from_value(template),
                now(),
            )
            .status
        };
        assert_eq!(status(&base), CheckStatus::Pass);
        for masking in [
            json!({"name":"public","mountPath":"/auth/private","subPath":"cache"}),
            json!({"name":"public","mountPath":"/auth/private","subPathExpr":"cache"}),
            json!({"name":"public","mountPath":"/auth/private/token","subPath":"cache/token"}),
            json!({"name":"public","mountPath":"/auth/private/token","subPathExpr":"cache/token"}),
            json!({"name":"public","mountPath":"/auth/private/token"}),
            json!({"name":"public","mountPath":"/auth/private"}),
        ] {
            let mut template = base.clone();
            template["volumeMounts"]
                .as_array_mut()
                .unwrap()
                .push(masking.clone());
            assert_eq!(
                status(&template),
                CheckStatus::Fail,
                "masking mount: {masking}"
            );
            template["volumeMounts"].as_array_mut().unwrap().reverse();
            assert_eq!(
                status(&template),
                CheckStatus::Fail,
                "mount order grants no authority"
            );
        }
        for unrelated in ["/auth/private-backup", "/auth/private/token-copy"] {
            let mut template = base.clone();
            template["volumeMounts"]
                .as_array_mut()
                .unwrap()
                .push(json!({
                    "name":"public", "mountPath":unrelated, "subPathExpr":"cache"
                }));
            assert_eq!(
                status(&template),
                CheckStatus::Pass,
                "path components must match"
            );
        }
        let mut file = base;
        file["volumeMounts"] =
            json!([{"name":"hf","mountPath":"/auth/private/token","subPath":"private/token"}]);
        assert_eq!(
            status(&file),
            CheckStatus::Pass,
            "one exact Secret file subPath remains provable"
        );
        file["volumeMounts"] =
            json!([{"name":"hf","mountPath":"/auth/private/token","subPathExpr":"private/token"}]);
        assert_eq!(
            status(&file),
            CheckStatus::Fail,
            "an unproved subPathExpr is not Secret evidence"
        );
    }

    #[test]
    fn final_role_mounts_mask_ancestor_secrets_and_preserve_deeper_secret_files() {
        let source = reference("hf://org/repo/data.jsonl");
        // These covers are generated by the real renderer, not a manually
        // maintained copy of its role inventory.
        for (root, path, item) in [
            (
                "/run",
                "/run/aiperf/remote-cache/token",
                "aiperf/remote-cache/token",
            ),
            ("/run", "/run/aiperf/bootstrap", "aiperf/bootstrap"),
            ("/etc", "/etc/aiperf/token", "aiperf/token"),
            ("/", "/tmp/token", "tmp/token"),
        ] {
            let template = PodTemplateConfig::from_value(&json!({
                "env":[{"name":"HF_TOKEN_PATH","value":path}],
                "volumeMounts":[{"name":"hf","mountPath":root}],
                "volumes":[{"name":"hf","secret":{"secretName":"hf-auth","items":[{"key":"token","path":item}]}}]
            }));
            assert!(
                super::has_hf_credential(&template),
                "authored-only false positive: {path}"
            );
            assert_eq!(
                evaluate(&source, Some(true), &template, now()).status,
                CheckStatus::Fail,
                "generated masking: {path}"
            );
        }
        // A real deeper Secret wins over the generated /tmp emptyDir; blanket
        // overlap refusal would incorrectly reject this supported declaration.
        for file in [false, true] {
            let mount = if file {
                json!({"name":"hf","mountPath":"/tmp/private/token","subPath":"token"})
            } else {
                json!({"name":"hf","mountPath":"/tmp/private"})
            };
            let template = PodTemplateConfig::from_value(&json!({
                "env":[{"name":"HF_TOKEN_PATH","value":"/tmp/private/token"}],
                "volumeMounts":[mount], "volumes":[{"name":"hf","secret":{"secretName":"hf-auth"}}]
            }));
            assert_eq!(
                evaluate(&source, Some(true), &template, now()).status,
                CheckStatus::Pass
            );
        }
    }

    #[test]
    fn final_volume_replacements_and_role_specific_config_paths_are_evidence() {
        let source = reference("hf://org/repo/data.jsonl");
        let mut template = hf_path_template(
            json!([{"name":"HF_TOKEN_PATH","value":"/auth/token"}]),
            "/auth",
        );
        assert!(has_hf_credential(&template));
        let mut manifest = rendered_spec(&template).to_k8s_manifest().unwrap();
        // Model a complete final volume replacement, retaining framework
        // storage: the authored Secret is no longer credential evidence.
        let volumes = manifest["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]["spec"]
            ["volumes"]
            .as_array_mut()
            .unwrap();
        let hf = volumes
            .iter_mut()
            .find(|volume| volume["name"] == "hf")
            .unwrap();
        *hf = json!({"name":"hf","emptyDir":{}});
        assert_eq!(
            super::evaluate(
                &source,
                Some(true),
                &template,
                CredentialEvidence::RenderedJobSet(&manifest),
                now()
            )
            .status,
            CheckStatus::Fail
        );
        // Incomplete raw full-list replacements are rejected before preflight;
        // no fixture may assume omitted framework storage is
        // silently repaired just to reach the credential checker.
        for volumes in [json!([{"name":"hf","emptyDir":{}}]), json!([])] {
            template.extra_pod_spec = json!({"volumes":volumes});
            assert!(rendered_spec(&template).to_k8s_manifest().is_err());
        }

        let template = hf_path_template(
            json!([{"name":"HF_TOKEN_PATH","value":"/auth/config/token"}]),
            "/auth",
        );
        // Default config mount does not cover /auth. A configured controller
        // path does; only the controller's acquisition authority is relevant.
        let mut spec = rendered_spec(&template);
        spec.pod_template.volumes[0]["secret"]["items"] =
            json!([{"key":"token","path":"config/token"}]);
        let default = spec.to_k8s_manifest().unwrap();
        assert!(
            rendered_controller_templates(&default)
                .unwrap()
                .iter()
                .all(super::has_hf_credential)
        );
        spec.environment.jobset.config_mount_path = "/auth/config".into();
        let final_manifest = spec.to_k8s_manifest().unwrap();
        let roles = rendered_controller_templates(&final_manifest).unwrap();
        assert_eq!(
            roles
                .iter()
                .filter(|role| super::has_hf_credential(role))
                .count(),
            0
        );
        assert_eq!(
            super::evaluate(
                &source,
                Some(true),
                &template,
                CredentialEvidence::RenderedJobSet(&final_manifest),
                now()
            )
            .status,
            CheckStatus::Fail
        );
    }

    #[test]
    fn deepest_mount_requires_canonical_unique_and_known_secret_source() {
        let base = json!({
            "env":[{"name":"HF_TOKEN_PATH","value":"/auth/private/token"}],
            "volumeMounts":[{"name":"public","mountPath":"/auth"},{"name":"hf","mountPath":"/auth/private"}],
            "volumes":[{"name":"public","emptyDir":{}},{"name":"hf","secret":{"secretName":"hf-auth"}}]
        });
        assert!(has_hf_credential(&PodTemplateConfig::from_value(&base)));
        for root in [
            "/auth/private",
            "/auth//private",
            "/auth/./private",
            "/auth/unused/../private",
            "/auth/private/",
        ] {
            let mut value = base.clone();
            value["volumeMounts"]
                .as_array_mut()
                .unwrap()
                .push(json!({"name":"hf","mountPath":root}));
            assert!(
                !has_hf_credential(&PodTemplateConfig::from_value(&value)),
                "duplicate or alias: {root}"
            );
        }
        for source in [
            json!({"emptyDir":{}}),
            json!({"secret":{"secretName":"hf-auth"},"configMap":{"name":"public"}}),
            json!({"projected":{"sources":[{"secret":{"name":"hf-auth"}},{"configMap":{"name":"public"}}]}}),
        ] {
            let mut value = base.clone();
            value["volumes"][1] = source;
            value["volumes"][1]["name"] = json!("hf");
            assert!(
                !has_hf_credential(&PodTemplateConfig::from_value(&value)),
                "selected source cannot fall back"
            );
        }
        let mut value = base;
        value["volumeMounts"][1]["subPathExpr"] = json!("$(PRIVATE)");
        assert!(!has_hf_credential(&PodTemplateConfig::from_value(&value)));
    }

    #[test]
    fn declaration_only_is_not_rendered_role_proof() {
        let source = reference("hf://org/repo/data.jsonl");
        for template in [
            PodTemplateConfig::from_value(&json!({"env":[secret("HF_TOKEN")]})),
            hf_path_template(
                json!([{"name":"HF_TOKEN_PATH","value":"/auth/token"}]),
                "/auth",
            ),
        ] {
            let check = super::evaluate(
                &source,
                Some(true),
                &template,
                CredentialEvidence::DeclarationOnly,
                now(),
            );
            assert_eq!(check.status, CheckStatus::Warn);
            assert!(check.message.contains("deferred"));
            assert_eq!(
                evaluate(&source, Some(true), &template, now()).status,
                CheckStatus::Pass
            );
        }
        assert_eq!(
            super::evaluate(
                &source,
                Some(true),
                &PodTemplateConfig::default(),
                CredentialEvidence::DeclarationOnly,
                now()
            )
            .status,
            CheckStatus::Fail
        );
        // Coalesced cache-root overrides are judged by their one actual final
        // value, while duplicate actual/non-cache variables stay unprovable.
        assert!(has_hf_credential(&hf_path_template(
            json!([{"name":"HF_HOME","value":"/auth"},{"name":"HF_HOME","value":"/auth"}]),
            "/auth"
        )));
    }

    #[test]
    fn rendered_evidence_requires_only_the_actual_controller_acquirer() {
        let template = PodTemplateConfig::from_value(&json!({"env":[secret("HF_TOKEN")]}));
        let manifest = rendered_spec(&template).to_k8s_manifest().unwrap();
        let source = reference("hf://org/repo/data.jsonl");
        assert_eq!(rendered_controller_templates(&manifest).unwrap().len(), 1);
        // Workers receive landed bytes, not dataset-file credentials. Their
        // absence or credential-free/malformed environment cannot deny the
        // controller's provable source access declaration.
        let mut controller_only = manifest.clone();
        controller_only["spec"]["replicatedJobs"]
            .as_array_mut()
            .unwrap()
            .retain(|job| job["name"] == "controller");
        assert_eq!(
            super::evaluate(
                &source,
                Some(true),
                &template,
                CredentialEvidence::RenderedJobSet(&controller_only),
                now()
            )
            .status,
            CheckStatus::Pass
        );
        for mutate in 0..6 {
            let mut value = controller_only.clone();
            match mutate {
                0 => value["spec"]["replicatedJobs"] = json!([]),
                1 => value["spec"]["replicatedJobs"][0]["replicas"] = json!(0),
                2 => {
                    value["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]["spec"]["containers"]
                        [0]["env"] = json!({})
                }
                3 => {
                    value["spec"]["replicatedJobs"][0]["template"]["spec"]["template"]["spec"]["containers"]
                        [0]["args"] = json!(["worker-group"])
                }
                4 => value["kind"] = json!("ConfigMap"),
                _ => {
                    let duplicate = value["spec"]["replicatedJobs"][0].clone();
                    value["spec"]["replicatedJobs"]
                        .as_array_mut()
                        .unwrap()
                        .push(duplicate);
                }
            }
            assert_eq!(
                super::evaluate(
                    &source,
                    Some(true),
                    &template,
                    CredentialEvidence::RenderedJobSet(&value),
                    now()
                )
                .status,
                CheckStatus::Fail,
                "malformed controller evidence case {mutate}"
            );
        }
    }

    #[test]
    fn empty_hf_token_falls_back_to_the_secret_backed_legacy_variable() {
        let source = reference("hf://org/repo/data.jsonl");
        let status = |env: Value| {
            evaluate(
                &source,
                Some(true),
                &PodTemplateConfig::from_value(&json!({"env":env})),
                now(),
            )
            .status
        };
        assert_eq!(
            status(json!([
                {"name":"HF_TOKEN","value":""}, secret("HUGGING_FACE_HUB_TOKEN")
            ])),
            CheckStatus::Pass
        );
        for env in [
            json!([{"name":"HF_TOKEN","value":""},{"name":"HF_TOKEN","value":""},secret("HUGGING_FACE_HUB_TOKEN")]),
            json!([{"name":"HF_TOKEN","value":"","valueFrom":{"secretKeyRef":{"name":"auth","key":"token"}}},secret("HUGGING_FACE_HUB_TOKEN")]),
            // Whitespace is chosen before cleaning; it does not select legacy.
            json!([{"name":"HF_TOKEN","value":" \n"},secret("HUGGING_FACE_HUB_TOKEN")]),
        ] {
            assert_eq!(status(env), CheckStatus::Fail);
        }
    }

    #[test]
    fn empty_hf_token_path_falls_back_to_the_secret_mounted_home_token() {
        let source = reference("hf://org/repo/data.jsonl");
        let mut template = json!({
            "volumes":[{"name":"hf","secret":{"secretName":"hf-auth"}}],
            "volumeMounts":[{"name":"hf","mountPath":"/auth/hf"}],
            "env":[{"name":"HF_TOKEN_PATH","value":""},{"name":"HF_HOME","value":"/auth/hf"}]
        });
        let status = |template: &Value| {
            evaluate(
                &source,
                Some(true),
                &PodTemplateConfig::from_value(template),
                now(),
            )
            .status
        };
        assert_eq!(status(&template), CheckStatus::Pass);
        for value in [" ", "/not-mounted/token"] {
            template["env"][0]["value"] = json!(value);
            assert_eq!(status(&template), CheckStatus::Fail);
        }
        template["env"][0]["value"] = json!("");
        template["env"]
            .as_array_mut()
            .unwrap()
            .push(json!({"name":"HF_TOKEN_PATH","value":""}));
        assert_eq!(status(&template), CheckStatus::Fail);
        template["env"].as_array_mut().unwrap().pop();
        template["env"][0]["valueFrom"] = json!({"secretKeyRef":{"name":"auth","key":"path"}});
        assert_eq!(status(&template), CheckStatus::Fail);
    }

    fn hf_path_template(env: Value, mount_path: &str) -> PodTemplateConfig {
        PodTemplateConfig::from_value(&json!({
            "volumes":[{"name":"hf","secret":{"secretName":"hf-auth"}}],
            "volumeMounts":[{"name":"hf","mountPath":mount_path}], "env":env
        }))
    }

    #[test]
    fn hf_file_proof_shares_empty_path_precedence_and_posix_expansion() {
        for (env, mount) in [
            (
                json!([{"name":"HF_HOME","value":""},{"name":"XDG_CACHE_HOME","value":"/auth"}]),
                "/auth/huggingface",
            ),
            (
                json!([{"name":"HF_HOME","value":""},{"name":"XDG_CACHE_HOME","value":""},{"name":"HOME","value":"/pod"}]),
                "/pod/.cache/huggingface",
            ),
            (json!([]), "/tmp/aiperf/hf_home"),
            (
                json!([{"name":"HF_TOKEN_PATH","value":"$HF_HOME/token"},{"name":"HF_HOME","value":"/auth"}]),
                "/auth",
            ),
            (
                json!([{"name":"HF_TOKEN_PATH","value":"${HF_HOME}/token"},{"name":"HF_HOME","value":"/auth"}]),
                "/auth",
            ),
            (
                json!([{"name":"HF_TOKEN_PATH","value":"$ROOT/token"},{"name":"ROOT","value":"~/hf"},{"name":"HOME","value":"/pod"}]),
                "/pod/hf",
            ),
            (
                json!([{"name":"HF_TOKEN","value":" \r\n"}, secret("HUGGING_FACE_HUB_TOKEN"), {"name":"HF_HOME","value":"/auth"}]),
                "/auth",
            ),
            // Native Windows % expansion must not be applied to Linux pods.
            (
                json!([{"name":"HF_HOME","value":"/auth/%ROOT%"},{"name":"ROOT","value":"elsewhere"}]),
                "/auth/%ROOT%",
            ),
        ] {
            assert!(
                has_hf_credential(&hf_path_template(env.clone(), mount)),
                "{env:?}"
            );
        }
    }

    #[test]
    fn hf_file_proof_refuses_unknown_mixed_duplicate_and_discarded_path_evidence() {
        let ambiguous = [
            json!([{"name":"ROOT","value":"/auth"},{"name":"ROOT","value":"/auth"}]),
            json!([{"name":"ROOT","value":"/auth","valueFrom":{"secretKeyRef":{"name":"hf","key":"path"}}}]),
            json!([{"name":"ROOT","valueFrom":{"configMapKeyRef":{"name":"hf","key":"path"}}}]),
            json!([{"name":"ROOT","value":"$(OTHER)"}]),
        ];
        for entries in ambiguous {
            let mut env = entries.as_array().unwrap().clone();
            env.push(json!({"name":"HF_TOKEN_PATH","value":"$ROOT/token"}));
            assert!(!has_hf_credential(&hf_path_template(json!(env), "/auth")));
        }
        for (env, mount) in [
            (
                json!([{"name":"HF_HOME","value":""}]),
                "/.cache/huggingface",
            ),
            (
                json!([{"name":"HF_HOME","value":"/auth"},{"name":"HF_TOKEN_PATH","valueFrom":{"secretKeyRef":{"name":"hf","key":"path"}}}]),
                "/auth",
            ),
            (
                json!([{"name":"HF_HOME","value":""},{"name":"XDG_CACHE_HOME","value":"/auth","valueFrom":{"fieldRef":{"fieldPath":"metadata.name"}}}]),
                "/auth/huggingface",
            ),
            (
                json!([{"name":"HF_HOME","value":"~/hf"},{"name":"HOME","valueFrom":{"secretKeyRef":{"name":"hf","key":"home"}}}]),
                "/pod/hf",
            ),
            (
                json!([{"name":"HF_TOKEN_PATH","value":"/auth/$MISSING/token"}]),
                "/auth/$MISSING",
            ),
            (
                json!([{"name":"HF_TOKEN_PATH","value":"$(ROOT)/token"},{"name":"ROOT","value":"/auth"}]),
                "/auth",
            ),
            // Renderer drops this authored override; its apparent value is no proof.
            (
                json!([{"name":"HF_TOKEN_PATH","value":"$AIPERF_JOB_ID/token"},{"name":"AIPERF_JOB_ID","value":"/auth"}]),
                "/auth",
            ),
        ] {
            assert!(
                !has_hf_credential(&hf_path_template(env.clone(), mount)),
                "{env:?}"
            );
        }
        // Unknown lower-precedence evidence is irrelevant to a selected explicit path.
        let env = json!([{"name":"HF_TOKEN_PATH","value":"/auth/token"}, {"name":"HF_HOME","valueFrom":{"secretKeyRef":{"name":"hf","key":"path"}}}]);
        assert!(has_hf_credential(&hf_path_template(env, "/auth")));
    }

    #[test]
    fn aws_identity_is_not_claimed_from_arbitrary_aws_environment() {
        let source = reference("s3://bucket/data.jsonl");
        let verdict = |template: Value| {
            evaluate(
                &source,
                Some(true),
                &PodTemplateConfig::from_value(&template),
                now(),
            )
            .status
        };
        assert_eq!(
            verdict(
                json!({"env":[secret("AWS_ACCESS_KEY_ID"),secret("AWS_SECRET_ACCESS_KEY"),secret("AWS_SESSION_TOKEN")]})
            ),
            CheckStatus::Pass
        );
        for template in [
            json!({}),
            json!({"env":[{"name":"AWS_REGION","value":"us-east-1"}]}),
            json!({"env":[secret("AWS_ACCESS_KEY_ID")]}),
            json!({"env":[secret("AWS_ACCESS_KEY_ID"),secret("AWS_SECRET_ACCESS_KEY"),{"name":"AWS_SESSION_TOKEN","value":"inline-canary"}]}),
            json!({"env":[secret("AWS_ACCESS_KEY_ID"),secret("AWS_SECRET_ACCESS_KEY"),{"name":"AWS_SESSION_TOKEN","valueFrom":{"secretKeyRef":{"name":"auth","key":"token","optional":true}}}]}),
            json!({"serviceAccountName":"irsa"}),
        ] {
            assert_eq!(verdict(template), CheckStatus::Warn);
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn anonymous_metadata_probe_never_sends_credentials_or_follows_redirects() {
        crate::operator::handlers::fake_kube::initialize_crypto_provider();
        for (scheme, status, body, expected) in [
            (
                RemoteScheme::Hf,
                "200 OK",
                r#"{"private":false,"gated":false}"#,
                Some(false),
            ),
            (
                RemoteScheme::Hf,
                "200 OK",
                r#"{"private":false,"gated":"auto"}"#,
                Some(true),
            ),
            (
                RemoteScheme::Hf,
                "403 Forbidden",
                "private-canary",
                Some(true),
            ),
            (RemoteScheme::Hf, "503 Unavailable", "private-canary", None),
            (RemoteScheme::Hf, "404 Not Found", "private-canary", None),
            (
                RemoteScheme::Hf,
                "404 Not Found\r\nX-Error-Code: RepoNotFound",
                "",
                Some(true),
            ),
            (
                RemoteScheme::Hf,
                "404 Not Found\r\nX-Error-Code: RevisionNotFound",
                "",
                None,
            ),
            (RemoteScheme::Hf, "302 Found", "", None),
            (RemoteScheme::S3, "200 OK", "", Some(false)),
            (RemoteScheme::S3, "403 Forbidden", "", Some(true)),
            (RemoteScheme::S3, "301 Moved Permanently", "", None),
            (RemoteScheme::S3, "404 Not Found", "", None),
            (RemoteScheme::S3, "503 Unavailable", "", None),
        ] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = Url::parse(&format!(
                "http://{}/metadata",
                listener.local_addr().unwrap()
            ))
            .unwrap();
            let server = tokio::spawn(async move {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut request = Vec::new();
                loop {
                    let mut byte = [0];
                    stream.read_exact(&mut byte).await.unwrap();
                    request.push(byte[0]);
                    if request.ends_with(b"\r\n\r\n") {
                        break;
                    }
                    assert!(request.len() < 8192);
                }
                let request = String::from_utf8(request).unwrap().to_ascii_lowercase();
                assert!(!request.contains("authorization:"));
                assert!(!request.contains("cookie:"));
                assert!(!request.contains("x-amz-security-token:"));
                assert!(request.starts_with(if scheme == RemoteScheme::S3 {
                    "head "
                } else {
                    "get "
                }));
                stream.write_all(format!("HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\nLocation: https://must-not-contact.invalid/private-canary\r\n\r\n{body}",body.len()).as_bytes()).await.unwrap();
            });
            let client = reqwest::Client::builder()
                .no_proxy()
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .unwrap();
            assert_eq!(probe_at(&client, url, scheme).await, expected);
            server.await.unwrap();
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn explicit_remote_status_and_expiry_precede_any_probe() {
        crate::operator::handlers::fake_kube::initialize_crypto_provider();
        let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
        assert_eq!(
            check(
                &Value::Null,
                &PodTemplateConfig::default(),
                CredentialEvidence::DeclarationOnly,
                clock.clone(),
                now()
            )
            .await
            .status,
            CheckStatus::Skip
        );
        let benchmark = json!({"dataset":{"path":"https://must-not-contact.invalid/data?sig=private-canary&Expires=1"},"datasets":[{"path":"hf://must-not-contact/repo"}]});
        let result = check_with_probe(
            &benchmark,
            &PodTemplateConfig::default(),
            CredentialEvidence::DeclarationOnly,
            clock.clone(),
            now(),
            |_| {
                panic!("expired URL must prevent every probe");
                #[allow(unreachable_code)]
                std::future::ready(None)
            },
        )
        .await;
        assert_eq!(result.status, CheckStatus::Fail);
        let public =
            json!({"dataset":{"path":"https://must-not-contact.invalid/data#sha256=deadbeef"}});
        let result = check(
            &public,
            &PodTemplateConfig::default(),
            CredentialEvidence::DeclarationOnly,
            clock,
            now(),
        )
        .await;
        assert_eq!(result.name, "Remote Datasets");
        assert!(
            result
                .hints
                .iter()
                .any(|hint| hint.contains("worker group") && hint.contains("#sha256="))
        );
    }
    #[test]
    fn probe_identity_and_custom_origins_are_not_confused() {
        assert_eq!(
            probe_url(&reference("hf://org/repo@release%2Fv1/data.jsonl"))
                .unwrap()
                .as_str(),
            "https://huggingface.co/api/datasets/org/repo/revision/release%2Fv1"
        );
        assert_eq!(
            probe_url(&reference("s3://bucket/prefix/"))
                .unwrap()
                .as_str(),
            "https://s3.amazonaws.com/bucket/prefix/aiperf.json"
        );
        assert_eq!(
            probe_url(&reference("s3://bucket/key?versionId=v1"))
                .unwrap()
                .as_str(),
            "https://s3.amazonaws.com/bucket/key?versionId=v1"
        );
        for (scheme, name) in [
            (RemoteScheme::Hf, "HF_ENDPOINT"),
            (RemoteScheme::S3, "AWS_ENDPOINT_URL_S3"),
            (RemoteScheme::S3, "AWS_ENDPOINT_URL"),
        ] {
            let template = PodTemplateConfig::from_value(
                &json!({"env":[{"name":name,"value":"http://private.invalid"}]}),
            );
            assert!(probe_origin_is_unverified(scheme, &template));
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn anonymous_uncertainty_warns_without_inventing_a_pod_credential_verdict() {
        let benchmark = json!({"dataset":{"path":"hf://org/repo/data.jsonl"}});
        let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
        let check = check_with_probe(
            &benchmark,
            &PodTemplateConfig::default(),
            CredentialEvidence::DeclarationOnly,
            clock,
            now(),
            |_| std::future::ready(None),
        )
        .await;
        assert_eq!(check.status, CheckStatus::Warn);
        assert!(check.message.contains("HF_TOKEN"));
    }
    #[test]
    fn explicit_hf_token_paths_cannot_fall_back_to_a_different_secret_file() {
        let source = reference("hf://org/repo/data.jsonl");
        let legacy =
            PodTemplateConfig::from_value(&json!({"env":[secret("HUGGING_FACE_HUB_TOKEN")]}));
        assert_eq!(
            evaluate(&source, Some(true), &legacy, now()).status,
            CheckStatus::Pass
        );
        let mut template = json!({"volumes":[{"name":"hf","secret":{"secretName":"hf-auth"}}],
            "volumeMounts":[{"name":"hf","mountPath":"/tmp/aiperf/hf_home"}],
            "env":[{"name":"HF_TOKEN_PATH","value":"/not-mounted/token"}]});
        assert_eq!(
            evaluate(
                &source,
                Some(true),
                &PodTemplateConfig::from_value(&template),
                now()
            )
            .status,
            CheckStatus::Fail
        );
        template["env"] = json!([]);
        template["volumeMounts"][0]["subPathExpr"] = json!("$(SELECTED)");
        assert_eq!(
            evaluate(
                &source,
                Some(true),
                &PodTemplateConfig::from_value(&template),
                now()
            )
            .status,
            CheckStatus::Fail
        );
    }

    #[test]
    fn producer_batch_checks_expiry_before_starting_a_runtime_or_network() {
        use aiperf_core::config::model::{BenchmarkConfig, BenchmarkRun};
        let run=BenchmarkRun {
            benchmark_id:"expiry-control".into(), artifact_dir:"/tmp/artifacts".into(),
            cfg:BenchmarkConfig { datasets:Some(vec![serde_json::from_value(json!({"type":"file","sampling":"sequential","options":{},"path":"https://must-not-contact.invalid/data?sig=private-canary&Expires=1"})).unwrap()]),..Default::default() },
            cli_command:None,label:String::new(),random_seed:None,planned_replay_traces:Default::default(),authored_corpus_bounds:None,sweep_id:None,trial:0,variation:None,variables:Default::default(),
        };
        let error =
            report_for_runs([&run, &run], None, CredentialEvidence::DeclarationOnly).unwrap_err();
        assert!(error.contains("expired"));
        assert!(!error.contains("private-canary"));
        let authored = serde_json::to_value(&run.cfg).unwrap();
        let authored_error =
            report_for_benchmark(&authored, None, CredentialEvidence::DeclarationOnly).unwrap_err();
        assert_eq!(authored_error, error);
        report_for_benchmark(&Value::Null, None, CredentialEvidence::DeclarationOnly).unwrap();
    }
}
