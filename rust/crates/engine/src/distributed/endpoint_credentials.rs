// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Secret-injected endpoint credentials on the Kubernetes workload path.
//!
//! A credentialed `aiperf kube` submission never writes the credential to the
//! AIPerfJob CR: the encoder stores the redaction placeholder
//! ([`aiperf_core::model::exchange::redact::REDACTED_VALUE`]) and the pod template carries the
//! real values through Secret-backed environment variables (checked before
//! submission by `aiperf_kube::jobs::credential_transport::validate_kubernetes_credential_transport`). The native
//! controller pod restores those values onto the decoded benchmark run here,
//! before the run crosses the protocol-v2 boundary
//! (`distributed_role::run_controller`), and fails closed when a placeholder
//! has no injected value — a run must never authenticate with the literal
//! `<redacted>`.
//!
//! Ports the oracle's credential consumption and application
//! (`consume_endpoint_credentials` / `apply_endpoint_credentials`), including
//! its alias discipline: the conventional `OPENAI_API_KEY` shell variable may
//! rehydrate only a key the run authored and the encoder redacted — an
//! ambient alias value must never become the credential of an endpoint that
//! was configured without one.

use aiperf_core::config::model::endpoint::Endpoint;
use aiperf_core::config::model::run::BenchmarkRun;
use aiperf_core::config::validate::refuse_unresolved_endpoint_credentials;
use aiperf_core::model::exchange::redact::{
    ENV_REDACTED_VALUE, LOCAL_SECRET_VALUE, REDACTED_VALUE, redact_url,
};
use anyhow::Result;

/// Secret-backed pod env var carrying the endpoint API key.
pub const INJECTED_API_KEY: &str = "AIPERF_INJECTED_API_KEY";
/// Secret-backed pod env var carrying credential-bearing headers as a JSON
/// object of strings.
pub const INJECTED_HEADERS: &str = "AIPERF_INJECTED_HEADERS";
/// Secret-backed pod env var carrying the full endpoint URL list as a JSON
/// list of strings.
pub const INJECTED_ENDPOINT_URLS: &str = "AIPERF_INJECTED_ENDPOINT_URLS";
/// Secret-backed pod env var carrying a full default or named-profile proxy URL.
pub const INJECTED_PROXY_URL: &str = "AIPERF_INJECTED_PROXY_URL";
/// Secret-backed pod env var carrying the full dataset URL list as a JSON
/// list of strings.
///
/// A presigned dataset URL is a bearer credential, so the encoded CR carries
/// it redacted and the pods restore it here.
pub const INJECTED_DATASET_URLS: &str = "AIPERF_INJECTED_DATASET_URLS";
/// Private exact JSON-pointer slots, supporting independently credentialed named endpoints.
/// Producers must supply this through a private environment or projected Secret.
pub const INJECTED_SECRET_SLOTS: &str = "AIPERF_INJECTED_SECRET_SLOTS";
/// Conventional alias for [`INJECTED_API_KEY`], accepted for hand-replayed
/// direct invocations; it can only rehydrate an authored-then-redacted key.
pub const API_KEY_ALIAS: &str = "OPENAI_API_KEY";

/// The credentials one process's environment injects into a benchmark run.
#[derive(Default)]
pub struct EndpointCredentialInjection {
    api_key: Option<String>,
    /// Whether `api_key` came from the `OPENAI_API_KEY` alias rather than the
    /// private transport: an alias value may fill only a redacted slot.
    api_key_from_alias: bool,
    headers: Option<Vec<(String, String)>>,
    urls: Option<Vec<String>>,
    /// Full forward-proxy URL; fills only an authored, redacted proxy slot.
    proxy: Option<String>,
    /// Full dataset URLs, matched to a redacted dataset path by canonical
    /// reference (never by position, so a Secret's order is not a contract).
    dataset_urls: Option<Vec<String>>,
}

impl std::fmt::Debug for EndpointCredentialInjection {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("EndpointCredentialInjection")
            .field("has_api_key", &self.api_key.is_some())
            .field("header_count", &self.headers.as_ref().map_or(0, Vec::len))
            .field("url_count", &self.urls.as_ref().map_or(0, Vec::len))
            .field("has_proxy", &self.proxy.is_some())
            .field(
                "dataset_url_count",
                &self.dataset_urls.as_ref().map_or(0, Vec::len),
            )
            .finish_non_exhaustive()
    }
}

/// Read the endpoint credential environment variables.
///
/// [`INJECTED_API_KEY`] takes precedence over the [`API_KEY_ALIAS`]
/// compatibility alias. Unlike the oracle (which pops the variables so
/// spawned services never inherit them) this only reads: the controller
/// strips the names from its execution child's environment instead
/// (`std::env::remove_var` is unsafe under this workspace's edition).
pub fn consume_endpoint_credentials() -> Result<EndpointCredentialInjection> {
    // Presence (not non-emptiness) selects the private transport, mirroring
    // the oracle's `name in os.environ` check.
    let private_present = std::env::var_os(INJECTED_API_KEY).is_some();
    let read = |name: &str| -> Result<Option<String>> {
        match std::env::var(name) {
            Ok(value) => Ok(Some(value)),
            Err(std::env::VarError::NotPresent) => Ok(None),
            Err(std::env::VarError::NotUnicode(_)) => {
                anyhow::bail!("{name} is not valid UTF-8")
            }
        }
    };
    let api_key = if private_present {
        read(INJECTED_API_KEY)?
    } else {
        read(API_KEY_ALIAS)?
    };
    Ok(EndpointCredentialInjection {
        api_key,
        api_key_from_alias: !private_present,
        headers: parse_injected_headers(read(INJECTED_HEADERS)?)?,
        urls: parse_injected_urls(INJECTED_ENDPOINT_URLS, read(INJECTED_ENDPOINT_URLS)?)?,
        proxy: read(INJECTED_PROXY_URL)?.filter(|value| !value.trim().is_empty()),
        dataset_urls: parse_injected_urls(INJECTED_DATASET_URLS, read(INJECTED_DATASET_URLS)?)
            .map_err(dataset_credential_error)?,
    })
}

/// Decode a JSON object whose values must all be strings.
fn parse_injected_headers(raw: Option<String>) -> Result<Option<Vec<(String, String)>>> {
    let Some(raw) = raw.filter(|raw| !raw.is_empty()) else {
        return Ok(None);
    };
    let decoded: serde_json::Map<String, serde_json::Value> = serde_json::from_str(&raw)
        .map_err(|_| anyhow::anyhow!("{INJECTED_HEADERS} contains invalid JSON"))?;
    let mut headers = Vec::with_capacity(decoded.len());
    for (name, value) in decoded {
        let Some(value) = value.as_str() else {
            anyhow::bail!("{INJECTED_HEADERS} must decode to a JSON object with string values");
        };
        headers.push((name, value.to_owned()));
    }
    Ok(Some(headers))
}

/// Decode a JSON list whose values must all be strings.
fn parse_injected_urls(name: &str, raw: Option<String>) -> Result<Option<Vec<String>>> {
    let Some(raw) = raw.filter(|raw| !raw.is_empty()) else {
        return Ok(None);
    };
    let decoded: Vec<serde_json::Value> =
        serde_json::from_str(&raw).map_err(|_| anyhow::anyhow!("{name} contains invalid JSON"))?;
    let mut urls = Vec::with_capacity(decoded.len());
    for value in decoded {
        let Some(url) = value.as_str() else {
            anyhow::bail!("{name} must decode to a JSON list of strings");
        };
        urls.push(url.to_owned());
    }
    Ok(Some(urls))
}

/// Whether a nonblank injected proxy reproduces the authored redacted URL and
/// selects the same transport-parsed scheme, host, and port. Textual redaction
/// alone cannot distinguish an authority delimiter from a backslash that the
/// transport parser treats as a path separator.
fn injected_proxy_matches(authored: &str, injected: &str) -> bool {
    if injected.trim().is_empty() || redact_url(injected) != authored {
        return false;
    }
    let (Ok(authored), Ok(injected)) = (url::Url::parse(authored), url::Url::parse(injected))
    else {
        return false;
    };
    let (Some(authored_host), Some(injected_host)) = (authored.host_str(), injected.host_str())
    else {
        return false;
    };
    let (Some(authored_port), Some(injected_port)) = (
        authored.port_or_known_default(),
        injected.port_or_known_default(),
    ) else {
        return false;
    };
    authored.scheme() == injected.scheme()
        && authored_host == injected_host
        && authored_port == injected_port
}

/// Overlay injected endpoint credentials onto `endpoint` in place.
///
/// An API key from the private transport fills an unset or redacted slot; one
/// from the `OPENAI_API_KEY` alias fills only a redacted slot. Injected
/// headers replace same-named authored headers, injected URLs replace the
/// authored URL list, and an injected proxy URL fills only an authored,
/// redacted proxy slot whose public form and transport-parsed scheme, host,
/// and port it reproduces exactly. Empty and whitespace-only injected proxies
/// are absent. With `require_resolved`, any
/// redacted API key, sensitive header, URL, or proxy URL left after the overlay
/// fails closed naming the missing environment variable(s).
pub fn apply_endpoint_credentials(
    endpoint: &mut Endpoint,
    injection: &EndpointCredentialInjection,
    require_resolved: bool,
) -> Result<()> {
    let fillable = match endpoint.api_key.as_deref() {
        Some(REDACTED_VALUE) => true,
        None => !injection.api_key_from_alias,
        Some(_) => false,
    };
    if let (Some(api_key), true) = (&injection.api_key, fillable) {
        endpoint.api_key = Some(api_key.clone());
    }
    if let Some(headers) = &injection.headers {
        for (name, value) in headers {
            endpoint.headers.insert(name.clone(), value.clone());
        }
    }
    // The oracle's truthiness gate: an empty injected list leaves the
    // authored URLs in place rather than clearing them.
    if let Some(urls) = &injection.urls
        && !urls.is_empty()
    {
        endpoint.urls.clone_from(urls);
    }
    if let Some(proxy) = &injection.proxy
        && endpoint.proxy.as_deref().is_some_and(|authored| {
            aiperf_core::config::validate::is_unresolved_credential(authored)
                && injected_proxy_matches(authored, proxy)
        })
    {
        endpoint.proxy = Some(proxy.clone());
    }
    if require_resolved {
        refuse_unresolved_endpoint_credentials(endpoint)?;
    }
    Ok(())
}

/// Secret-restored endpoint values whose names bind their exact slot paths.
#[derive(Default)]
pub struct RestoredEndpointCredentials {
    headers: Vec<(String, String)>,
}

impl RestoredEndpointCredentials {
    /// Merge restored headers into the run's existing slot bundle directly.
    /// Avoiding another whole-run inventory scan keeps short or generic secret
    /// values from rejecting unrelated numeric and boolean content.
    pub fn merge_into(
        self,
        slots: &mut aiperf_core::protocol::controller::join::projection::LocalSecretSlots,
    ) -> Result<(), aiperf_core::protocol::controller::join::JoinRejection> {
        for (name, value) in self.headers {
            let path =
                aiperf_core::protocol::controller::join::projection::endpoint_header_slot_path(
                    &name,
                );
            slots.insert_provenance(&path, value)?;
        }
        Ok(())
    }
}

/// Restore a decoded benchmark run's Secret-injected endpoint credentials.
///
/// The Kubernetes controller role's only step between reading the mounted run
/// config and sending it across the protocol-v2 boundary: fills redacted
/// placeholders from the pod's Secret-backed environment and fails closed on
/// any placeholder left unresolved. A run whose endpoint carries literal
/// credentials (a hand-authored CR) keeps them — an injected value never
/// overwrites one.
///
/// The returned headers bind their values to exact slot paths. A benign-named
/// header has no name or URL-structural redaction signal, so the caller must
/// merge that provenance into the run's slot bundle to keep the restored value
/// out of diagnostics, terminal frames and artifacts.
pub fn restore_run_endpoint_credentials(
    run: &mut BenchmarkRun,
) -> Result<RestoredEndpointCredentials> {
    let injection = consume_endpoint_credentials()?;
    let Some(endpoint) = run.cfg.endpoint.as_mut() else {
        return Ok(RestoredEndpointCredentials::default());
    };
    apply_endpoint_credentials(endpoint, &injection, true)?;
    Ok(RestoredEndpointCredentials {
        headers: injection.headers.unwrap_or_default(),
    })
}

/// Swap each redacted remote dataset reference in `run` for its full URL.
///
/// A URL is matched to the dataset whose canonical reference equals the URL's.
/// The canonical form drops signing parameters and userinfo, so the redacted
/// reference in the serialized run and the full URL in the Secret name the
/// same object. Fails closed on a malformed entry, two different URLs for one
/// dataset, a redacted dataset with no matching URL, and an injected URL that
/// matches no dataset. A malformed entry is named only by its position: it may
/// be a bare token, so even a redacted echo could leak it.
///
/// Only a redaction marker needs rehydration. A raw presigned path already
/// carries its credential (the direct path authors one, and the private
/// bootstrap slots transport it), so it is left untouched exactly like a raw
/// endpoint API key.
pub fn apply_injected_dataset_urls(run: &mut BenchmarkRun, urls: Option<&[String]>) -> Result<()> {
    use aiperf_core::config::model::dataset::Dataset;
    use aiperf_workloads::dataset::remote_ref::RemoteRef;
    use std::collections::{BTreeMap, BTreeSet};

    /// Whether `path` is a scheme-qualified URL whose scheme this fetcher
    /// refuses. The scheme token must start the value, so a whole-value
    /// `${VAR:default}` reference (resolved before this point) and a local path
    /// are not this shape.
    fn unsupported_remote_scheme(path: &str) -> bool {
        const SUPPORTED: [&str; 4] = ["hf://", "s3://", "https://", "http://"];
        let Some((scheme, _)) = path.split_once("://") else {
            return false;
        };
        let mut characters = scheme.chars();
        let is_scheme = characters
            .next()
            .is_some_and(|first| first.is_ascii_alphabetic())
            && characters
                .all(|rest| rest.is_ascii_alphanumeric() || matches!(rest, '+' | '-' | '.'));
        is_scheme
            && !SUPPORTED
                .iter()
                .any(|supported| path.starts_with(*supported))
    }

    let mut by_canonical: BTreeMap<String, RemoteRef> = BTreeMap::new();
    let mut first_index: BTreeMap<String, usize> = BTreeMap::new();
    for (index, url) in urls.unwrap_or_default().iter().enumerate() {
        let reference = RemoteRef::new(url.clone()).map_err(|_| {
            anyhow::anyhow!(
                "{INJECTED_DATASET_URLS} entry {index} (counting from 0) is not a dataset \
                 reference. Each entry must be a full hf://, s3://, https:// or http:// URL."
            )
        })?;
        let canonical = reference.canonical();
        if let Some(existing) = by_canonical.get(&canonical) {
            if existing.raw() == url {
                continue;
            }
            anyhow::bail!(
                "{INJECTED_DATASET_URLS} entries {} and {index} (counting from 0) are \
                 different URLs for the same dataset. Keep one URL per dataset in the Secret.",
                first_index[&canonical]
            );
        }
        first_index.insert(canonical.clone(), index);
        by_canonical.insert(canonical, reference);
    }
    let mut matched: BTreeSet<String> = BTreeSet::new();
    for dataset in run.cfg.datasets.iter_mut().flatten() {
        let Dataset::File(file) = dataset else {
            continue;
        };
        let Some(path) = file.path.as_deref() else {
            continue;
        };
        let Ok(reference) = RemoteRef::new(path.to_owned()) else {
            // Not a remote reference: a local path, a bare marker, or a
            // scheme-qualified URL this fetcher does not accept. A local path is
            // not this function's business (the oracle only considers parsed
            // remote references here). A marker inside a `scheme://` value is a
            // public URL form that exists but can never be fetched, so authoring
            // the full URL (the remedy for a bare marker) would redact straight
            // back to the same marker. Name the reachable remedy instead. A bare
            // marker has no public URL form at all, so it can never be restored;
            // say that here rather than letting a downstream topology check
            // report a rotation that never happened.
            if aiperf_core::config::validate::is_unresolved_credential(path) {
                if unsupported_remote_scheme(path) {
                    anyhow::bail!(
                        "Dataset path uses a URL scheme the dataset fetcher does not accept: only \
                         an hf://, s3://, https:// or http:// dataset URL is fetched, so no \
                         injected URL can restore this path. Its credential stays redacted, but \
                         the run could never fetch it. Author the dataset URL in one of the \
                         supported schemes, then regenerate the Kubernetes manifest."
                    );
                }
                anyhow::bail!(
                    "Dataset path is a bare redaction marker with no public URL form to bind an \
                     injected URL to. Author the full credentialed dataset URL so the manifest \
                     encodes its redacted form, then regenerate the Kubernetes manifest."
                );
            }
            continue;
        };
        let canonical = reference.canonical();
        match by_canonical.get(&canonical) {
            Some(injected) => {
                matched.insert(canonical);
                if aiperf_core::config::validate::is_unresolved_credential(path) {
                    let restored = aiperf_core::model::exchange::redact::restore_url_with_public_pin(
                        injected.raw(),
                        path,
                    )
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "{INJECTED_DATASET_URLS} dataset URL matches the object but not the \
                             encoded URL topology or public content pin. Regenerate the manifest \
                             with the rotated URL."
                        )
                    })?;
                    file.path = Some(restored);
                }
            }
            None if aiperf_core::config::validate::is_unresolved_credential(path) => {
                anyhow::bail!(
                    "Dataset {} is a presigned or credentialed URL, but \
                     {INJECTED_DATASET_URLS} has no URL for it. Add the full URL to the \
                     Secret behind {INJECTED_DATASET_URLS}.",
                    reference.display()
                );
            }
            None => {}
        }
    }
    if let Some((_, reference)) = by_canonical
        .iter()
        .find(|(canonical, _)| !matched.contains(*canonical))
    {
        anyhow::bail!(
            "{INJECTED_DATASET_URLS} holds {}, which matches no dataset in this run. \
             Remove it from the Secret, or fix the dataset path so both name the same object.",
            reference.display()
        );
    }
    Ok(())
}

/// Restore a decoded run's Secret-injected dataset URLs.
///
/// The dataset analogue of [`restore_run_endpoint_credentials`]: fills a
/// redacted dataset path from `AIPERF_INJECTED_DATASET_URLS` and fails closed
/// when a credentialed dataset has no matching URL, so a run never attempts to
/// fetch the literal `<redacted>`.
pub fn restore_run_dataset_urls(run: &mut BenchmarkRun) -> Result<()> {
    let injection = consume_endpoint_credentials()?;
    apply_injected_dataset_urls(run, injection.dataset_urls.as_deref())
}

/// Read the independently provisioned exact-slot bundle from the private environment.
pub fn independent_secret_slots()
-> Result<aiperf_core::protocol::controller::join::projection::LocalSecretSlots> {
    match std::env::var(INJECTED_SECRET_SLOTS) {
        Ok(raw) => {
            aiperf_core::protocol::controller::join::projection::LocalSecretSlots::decode_private(
                raw.as_bytes(),
            )
            .map_err(anyhow::Error::from)
        }
        Err(std::env::VarError::NotPresent) => Ok(Default::default()),
        Err(_) => anyhow::bail!("independent endpoint slot environment is not valid UTF-8"),
    }
}

/// Restored credentials and the independently provisioned exact-slot subset.
/// Both carriers are private runtime state and expose only redacted debug output.
#[derive(Debug)]
pub struct CapturedProjectionCredentials {
    /// Complete restoration bundle bound to the authenticated projection.
    pub slots: aiperf_core::protocol::controller::join::projection::LocalSecretSlots,
    /// Successfully consumed exact Secret entries, not inferred redaction slots.
    pub independently_injected_slots:
        aiperf_core::protocol::controller::join::projection::LocalSecretSlots,
}

/// Resolve independently delivered credentials against authenticated, exact slot requirements.
/// Call only after checking the controller baseline and partition binding. No field absent
/// from the projection is added, and public headers/URL items are never overwritten.
pub fn capture_projection_credentials(
    projection: &aiperf_core::protocol::controller::join::projection::SecretFreeRun,
    local: &aiperf_core::protocol::controller::join::projection::LocalSecretSlots,
) -> Result<CapturedProjectionCredentials> {
    let injection = consume_endpoint_credentials()?;
    let extra = independent_secret_slots()?;
    let slots = capture_with_injection(projection, local, &extra, &injection)?;
    let restored: std::collections::BTreeMap<String, String> =
        serde_json::from_slice(&slots.encode_private()?)?;
    let supplied: std::collections::BTreeMap<String, String> =
        serde_json::from_slice(&extra.encode_private()?)?;
    let mut independently_injected_slots =
        aiperf_core::protocol::controller::join::projection::LocalSecretSlots::default();
    for (path, value) in supplied {
        // Local bootstrap values take precedence during capture. An ignored or
        // transformed extra is not evidence of this exact worker restoration.
        if restored.get(&path) == Some(&value) {
            independently_injected_slots.insert_provenance(&path, value)?;
        }
    }
    Ok(CapturedProjectionCredentials {
        slots,
        independently_injected_slots,
    })
}

/// Whether shared launcher variables can fill this slot without exact-slot proof.
///
/// Named keys, templates, control paths and record credentials need independent
/// exact coverage. Dataset URLs and proxies additionally require their public
/// topology pin, matching worker restoration. Controller-generated paths and
/// unrelated strings cannot acquire authority from their shape.
fn shared_launcher_injectable_slot(
    slot: &aiperf_core::protocol::controller::join::projection::SecretSlot,
) -> bool {
    let segments: Vec<_> = slot
        .path()
        .split('/')
        .skip(1)
        .map(|part| part.replace("~1", "/").replace("~0", "~"))
        .collect();
    let (endpoint, named, fields) = match segments.as_slice() {
        [cfg, endpoint, rest @ ..] if cfg == "cfg" && endpoint == "endpoint" => (true, false, rest),
        [cfg, profiles, _name, rest @ ..] if cfg == "cfg" && profiles == "endpoint_profiles" => {
            (true, true, rest)
        }
        [cfg, datasets, _index, rest @ ..]
            if cfg == "cfg" && (datasets == "datasets" || datasets == "input_config_datasets") =>
        {
            (false, false, rest)
        }
        _ => return false,
    };
    match fields {
        [key] if endpoint && !named && key == "api_key" => true,
        [headers, _name] if endpoint && !named && headers == "headers" => true,
        [urls, index] if endpoint && !named && urls == "urls" => index.parse::<usize>().is_ok(),
        [proxy] if endpoint && proxy == "proxy" => slot.public_url().is_some(),
        [path] if !endpoint && path == "path" => slot.public_url().is_some(),
        _ => false,
    }
}

/// Refuse a cross-host partition whose required values cannot be restored exactly.
///
/// The bootstrap is minted before partitions exist, so a short restored value can
/// turn a controller-generated per-worker path into a slot the run-wide bundle
/// cannot fill. Reject that mismatch before any worker launches instead of
/// restoring a different artifact root or credential. Independently provisioned
/// exact slots can cover a missing bootstrap value only on path/value equality;
/// redaction inventory never supplies this authority. A bootstrap or independent
/// mismatch never falls back to shared variables. Only the slot path is reported;
/// expected and actual values never enter diagnostics.
pub fn validate_cross_host_worker_slots(
    projection: &aiperf_core::protocol::controller::join::projection::SecretFreeRun,
    partition_slots: &aiperf_core::protocol::controller::join::projection::LocalSecretSlots,
    bootstrap_slots: &aiperf_core::protocol::controller::join::projection::LocalSecretSlots,
    independently_injected_slots:
        &aiperf_core::protocol::controller::join::projection::LocalSecretSlots,
) -> Result<()> {
    fn values(
        slots: &aiperf_core::protocol::controller::join::projection::LocalSecretSlots,
    ) -> Result<std::collections::BTreeMap<String, String>> {
        Ok(serde_json::from_slice(&slots.encode_private()?)?)
    }

    let bootstrap = values(bootstrap_slots)?;
    let partition = values(partition_slots)?;
    let independent = values(independently_injected_slots)?;
    let declared: std::collections::BTreeSet<&str> = projection
        .secret_slots()
        .iter()
        .map(|slot| slot.path())
        .collect();
    for path in bootstrap.keys() {
        anyhow::ensure!(
            declared.contains(path.as_str()),
            "cross-host bootstrap contains undeclared slot {path}"
        );
    }
    for path in independent.keys() {
        anyhow::ensure!(
            declared.contains(path.as_str()),
            "cross-host independent injection contains undeclared slot {path}"
        );
    }
    for slot in projection.secret_slots() {
        let path = slot.path();
        let expected = partition.get(path).map(String::as_str).ok_or_else(|| {
            anyhow::anyhow!("cross-host partition is missing required slot {path}")
        })?;
        match bootstrap.get(path).map(String::as_str) {
            Some(actual) if actual == expected => {}
            Some(_) => {
                anyhow::bail!("cross-host worker bootstrap cannot restore required slot {path}")
            }
            None if independent.contains_key(path) => {
                anyhow::ensure!(
                    independent.get(path).map(String::as_str) == Some(expected),
                    "cross-host worker independent injection cannot restore required slot {path}"
                );
            }
            None if shared_launcher_injectable_slot(slot) => {}
            None => {
                anyhow::bail!("cross-host worker bootstrap cannot restore required slot {path}")
            }
        }
    }
    Ok(())
}

/// Capture only non-dataset credentials for a landed worker.
pub fn capture_landed_projection_credentials(
    projection: &aiperf_core::protocol::controller::join::projection::SecretFreeRun,
    local: &aiperf_core::protocol::controller::join::projection::LocalSecretSlots,
) -> Result<aiperf_core::protocol::controller::join::projection::LocalSecretSlots> {
    let injection = consume_endpoint_credentials()?;
    let extra = independent_secret_slots()?;
    capture_with_injection_mode(projection, local, &extra, &injection, true)
}

fn capture_with_injection(
    projection: &aiperf_core::protocol::controller::join::projection::SecretFreeRun,
    local: &aiperf_core::protocol::controller::join::projection::LocalSecretSlots,
    extra: &aiperf_core::protocol::controller::join::projection::LocalSecretSlots,
    injection: &EndpointCredentialInjection,
) -> Result<aiperf_core::protocol::controller::join::projection::LocalSecretSlots> {
    capture_with_injection_mode(projection, local, extra, injection, false)
}

#[derive(Debug)]
struct DatasetCredentialError(anyhow::Error);

impl std::fmt::Display for DatasetCredentialError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(formatter)
    }
}

impl std::error::Error for DatasetCredentialError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.0.source()
    }
}

fn dataset_credential_error(error: anyhow::Error) -> anyhow::Error {
    DatasetCredentialError(error).into()
}

/// Whether a capture failure belongs to the dataset-manager termination contract.
pub fn is_dataset_credential_error(error: &anyhow::Error) -> bool {
    error.downcast_ref::<DatasetCredentialError>().is_some()
}

fn capture_with_injection_mode(
    projection: &aiperf_core::protocol::controller::join::projection::SecretFreeRun,
    local: &aiperf_core::protocol::controller::join::projection::LocalSecretSlots,
    extra: &aiperf_core::protocol::controller::join::projection::LocalSecretSlots,
    injection: &EndpointCredentialInjection,
    landed: bool,
) -> Result<aiperf_core::protocol::controller::join::projection::LocalSecretSlots> {
    use aiperf_core::protocol::controller::join::JoinRejection;
    let decode = |slots: &aiperf_core::protocol::controller::join::projection::LocalSecretSlots|
        -> Result<std::collections::BTreeMap<String, String>, JoinRejection> {
        serde_json::from_slice(&slots.encode_private()?).map_err(|_| JoinRejection::SecretSlots)
    };
    let mut values = decode(local)?;
    for (path, value) in decode(extra)? {
        values.entry(path).or_insert(value);
    }
    if landed {
        // Local and SLURM provisioners may carry the controller's complete
        // bundle. Landed workers intentionally ignore dataset entries rather
        // than rejecting that compatible transport; Kubernetes bootstrap has
        // already filtered them before worker delivery.
        values.retain(|path, _| !is_dataset_path_slot(path));
    }
    if values.keys().any(|path| {
        !projection
            .secret_slots()
            .iter()
            .any(|slot| slot.path() == path)
    }) {
        return Err(JoinRejection::SecretSlots.into());
    }
    // Validate every Secret entry on the live projection path, including when
    // no slot needs it or a private bootstrap value already supplies the slot.
    // Public URL forms replace the codec placeholders only in this inspection
    // clone; exact records and the authenticated projection remain untouched.
    let mut inspection = projection.inspection_run().clone();
    let dataset_fills: Vec<_> = if landed {
        Vec::new()
    } else {
        projection
            .secret_slots()
            .iter()
            .filter(|slot| is_dataset_path_slot(slot.path()))
            .filter_map(|slot| {
                values
                    .get(slot.path())
                    .map(String::as_str)
                    .or_else(|| slot.public_url())
                    .map(|value| (slot.path().to_owned(), value.to_owned()))
            })
            .collect()
    };
    aiperf_core::protocol::controller::join::projection::fill_run_slots_preserving_records(
        &mut inspection,
        &dataset_fills,
    )?;
    if !landed {
        (|| -> Result<()> {
            apply_injected_dataset_urls(&mut inspection, injection.dataset_urls.as_deref())?;
            for slot in projection
                .secret_slots()
                .iter()
                .filter(|slot| is_dataset_path_slot(slot.path()))
            {
                let secret = values
                    .get(slot.path())
                    .map(String::as_str)
                    .or_else(|| injected_slot(slot, injection));
                let Some(secret) = secret
                    .filter(|value| !aiperf_core::config::validate::is_unresolved_credential(value))
                else {
                    anyhow::bail!(
                        "unresolved dataset credential: supply a full URL through \
                         {INJECTED_DATASET_URLS} or the private bootstrap slots"
                    );
                };
                // A bare marker (`path: "<redacted>"`) has no public URL form at all,
                // so it cannot be bound to a Secret URL. Say that instead of reporting
                // a signing-topology mismatch: nothing was matched, so nothing rotated.
                if slot.public_url().is_none() {
                    anyhow::bail!(
                        "unresolved dataset credential: the encoded run carries a bare redaction \
                         marker with no public URL form to bind a Secret URL to. Author the full \
                         credentialed dataset URL in the manifest so its redacted form is encoded, \
                         then regenerate the Kubernetes manifest."
                    );
                }
                anyhow::ensure!(
                    restored_dataset_secret(slot, secret).is_some(),
                    "{INJECTED_DATASET_URLS} dataset URL matches the object but not the encoded URL \
                     topology or public content pin. Regenerate the Kubernetes manifest with the rotated \
                     URL; its redacted form must match the encoded one byte for byte — query parameter \
                     names and order, and the values of every non-credential parameter (a real re-presign \
                     also changes X-Amz-Date, X-Amz-Expires and their provider equivalents)."
                );
            }
            Ok(())
        })()
        .map_err(dataset_credential_error)?;
    }
    let restore = |run: &mut BenchmarkRun| {
        // Guards run on the decoded inspection view; the fill preserves every
        // records byte outside the declared credential token spans.
        let view = aiperf_core::protocol::controller::join::projection::run_inspection_view(run)?;
        let mut fills = Vec::with_capacity(projection.secret_slots().len());
        for slot in projection.secret_slots() {
            if landed && is_dataset_path_slot(slot.path()) {
                continue;
            }
            let secret = values
                .get(slot.path())
                .map(String::as_str)
                .or_else(|| injected_slot(slot, injection))
                .ok_or(JoinRejection::SecretSlots)?;
            if aiperf_core::config::validate::is_unresolved_credential(secret) {
                return Err(JoinRejection::SecretSlots);
            }
            let current = view
                .pointer(slot.path())
                .ok_or(JoinRejection::SecretSlots)?;
            if !current.as_str().is_some_and(|value| {
                aiperf_core::config::validate::is_unresolved_credential(value)
                    || [REDACTED_VALUE, ENV_REDACTED_VALUE, LOCAL_SECRET_VALUE]
                        .iter()
                        .any(|marker| value.contains(marker))
            }) {
                return Err(JoinRejection::SecretSlots);
            }
            let restored = if is_dataset_path_slot(slot.path()) {
                restored_dataset_secret(slot, secret).ok_or(JoinRejection::SecretSlots)?
            } else {
                secret.to_owned()
            };
            fills.push((slot.path().to_owned(), restored));
        }
        aiperf_core::protocol::controller::join::projection::fill_run_slots_preserving_records(
            run, &fills,
        )
    };
    if landed {
        projection.capture_landed_endpoint_slots(restore)
    } else {
        projection.capture_endpoint_slots(restore)
    }
    .map_err(anyhow::Error::from)
}

fn is_dataset_path_slot(path: &str) -> bool {
    aiperf_core::protocol::controller::join::projection::is_dataset_path_slot(path)
}

fn restored_dataset_secret(
    slot: &aiperf_core::protocol::controller::join::projection::SecretSlot,
    secret: &str,
) -> Option<String> {
    let public = slot.public_url()?;
    aiperf_core::model::exchange::redact::restore_url_with_public_pin(secret, public)
}

fn injected_slot<'a>(
    slot: &aiperf_core::protocol::controller::join::projection::SecretSlot,
    injection: &'a EndpointCredentialInjection,
) -> Option<&'a str> {
    if !shared_launcher_injectable_slot(slot) {
        return None;
    }
    let path = slot.path();
    let segments: Vec<_> = path
        .split('/')
        .skip(1)
        .map(|part| part.replace("~1", "/").replace("~0", "~"))
        .collect();
    let (named, fields) = match segments.as_slice() {
        [cfg, endpoint, rest @ ..] if cfg == "cfg" && endpoint == "endpoint" => (false, rest),
        [cfg, profiles, _name, rest @ ..] if cfg == "cfg" && profiles == "endpoint_profiles" => {
            (true, rest)
        }
        // A redacted dataset path is captured at `/cfg/datasets/<i>/path` and,
        // when the run carries authored provenance, at
        // `/cfg/input_config_datasets/<i>/path`. Both name the same source.
        [cfg, datasets, _index, rest @ ..]
            if cfg == "cfg" && (datasets == "datasets" || datasets == "input_config_datasets") =>
        {
            (false, rest)
        }
        _ => return None,
    };
    match fields {
        [key] if key == "api_key" && !named => injection.api_key.as_deref(),
        [headers, name] if headers == "headers" && !named => injection
            .headers
            .as_ref()?
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str()),
        [urls, index] if urls == "urls" && !named => injection
            .urls
            .as_ref()?
            .get(index.parse::<usize>().ok()?)
            .map(String::as_str),
        [proxy] if proxy == "proxy" => {
            let public = slot.public_url()?;
            injection
                .proxy
                .as_deref()
                .filter(|injected| injected_proxy_matches(public, injected))
        }
        // Match by canonical reference, not position: the canonical form drops
        // signing parameters and userinfo, so the redacted public URL and the
        // full Secret URL name the same object.
        [path_key] if path_key == "path" => {
            let public = slot.public_url()?;
            injection
                .dataset_urls
                .as_ref()?
                .iter()
                .find(|url| canonical_reference_matches(url, public))
                .map(String::as_str)
        }
        _ => None,
    }
}

/// Whether two references name the same dataset object once credentials are
/// stripped.
fn canonical_reference_matches(left: &str, right: &str) -> bool {
    match (
        aiperf_workloads::dataset::remote_ref::RemoteRef::new(left.to_owned()),
        aiperf_workloads::dataset::remote_ref::RemoteRef::new(right.to_owned()),
    ) {
        (Ok(left), Ok(right)) => left.canonical() == right.canonical(),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use aiperf_core::protocol::controller::decode_controller_projection;

    use super::*;

    fn endpoint() -> Endpoint {
        Endpoint::materialized("chat", vec!["http://llm.test:8000".to_owned()])
    }

    fn run() -> BenchmarkRun {
        BenchmarkRun {
            benchmark_id: "credential-boundary".into(),
            artifact_dir: "/tmp/artifacts".into(),
            cfg: aiperf_core::config::model::BenchmarkConfig {
                endpoint: Some(endpoint()),
                ..Default::default()
            },
            cli_command: None,
            label: String::new(),
            random_seed: Some(42),
            planned_replay_traces: Default::default(),
            authored_corpus_bounds: None,
            sweep_id: None,
            trial: 0,
            variation: None,
            variables: Default::default(),
        }
    }

    #[test]
    fn projection_capture_preserves_named_credentials_absence_and_header_order() {
        use aiperf_core::protocol::controller::join::projection::{
            LocalSecretSlots, SecretFreeRun,
        };
        let mut authored = run();
        let endpoint = authored.cfg.endpoint.as_mut().unwrap();
        endpoint.headers.insert("X-Trace".into(), "public".into());
        endpoint
            .headers
            .insert("Authorization".into(), REDACTED_VALUE.into());
        authored.cfg.endpoint_profiles.insert(
            "named/~profile".into(),
            serde_json::json!({
                "api_key": "named-credential-canary",
                "headers": {"X-Trace": "public-named"}
            }),
        );
        let (projection, literal) = SecretFreeRun::extract_platform(&authored).unwrap();
        let injection = EndpointCredentialInjection {
            api_key: Some("ambient-must-not-add".into()),
            headers: Some(vec![
                ("Authorization".into(), "Bearer header-canary".into()),
                ("X-Trace".into(), "must-not-overwrite".into()),
            ]),
            ..Default::default()
        };
        let local =
            capture_with_injection(&projection, &literal, &Default::default(), &injection).unwrap();
        let restored = projection.restore(&local).unwrap();
        let endpoint = restored.cfg.endpoint.unwrap();
        assert_eq!(endpoint.api_key, None);
        assert_eq!(
            endpoint
                .headers
                .iter()
                .map(|(key, _)| key.as_str())
                .collect::<Vec<_>>(),
            ["X-Trace", "Authorization"]
        );
        assert_eq!(
            endpoint.headers.get("X-Trace").map(String::as_str),
            Some("public")
        );
        assert_eq!(
            restored.cfg.endpoint_profiles["named/~profile"]["api_key"],
            "named-credential-canary"
        );
        let extra =
            LocalSecretSlots::decode_private(br#"{"/cfg/endpoint/api_key":"undeclared"}"#).unwrap();
        assert!(capture_with_injection(&projection, &literal, &extra, &injection).is_err());
        let public =
            aiperf_core::protocol::controller::encode_controller_projection(&projection).unwrap();
        for canary in [
            "header-canary",
            "named-credential-canary",
            "ambient-must-not-add",
        ] {
            assert!(!public.contains(canary));
        }
        assert!(decode_controller_projection(public.as_bytes()).is_ok());
    }

    #[test]
    fn projection_capture_restores_endpoint_control_paths_without_public_secrets() {
        use aiperf_core::config::model::endpoint::{ResetKvCacheConfig, ServerProfilerConfig};
        use aiperf_core::protocol::controller::join::projection::SecretFreeRun;

        let mut authored = run();
        let endpoint = authored.cfg.endpoint.as_mut().unwrap();
        endpoint.api_key = Some("segment-secret".into());
        endpoint.path = Some("/v1/segment-secret".into());
        endpoint.readiness_path = Some("/ready?token=ready-secret".into());
        endpoint.reset_kv_cache = Some(ResetKvCacheConfig {
            path: Some("/reset/segment-secret?api_key=reset-secret".into()),
            ..Default::default()
        });
        endpoint.server_profiler = Some(ServerProfilerConfig {
            start_path: Some("/start/segment-secret?token=start-secret".into()),
            stop_path: Some("/stop?token=stop-secret".into()),
            ..Default::default()
        });

        let named_endpoint = serde_json::to_value(&*endpoint).unwrap();
        authored
            .cfg
            .endpoint_profiles
            .insert("named".into(), named_endpoint);
        let (_, literal) = SecretFreeRun::extract(&authored).unwrap();
        let mut encoded = serde_json::to_value(&authored).unwrap();
        aiperf_core::config::redact::redact_input_config(&mut encoded["cfg"]);
        assert_eq!(encoded["cfg"]["endpoint"]["path"], "/v1/<redacted>");
        let encoded: BenchmarkRun = serde_json::from_value(encoded).unwrap();
        let (projection, _) = SecretFreeRun::extract_platform(&encoded).unwrap();
        for path in [
            "/cfg/endpoint/path",
            "/cfg/endpoint/readiness_path",
            "/cfg/endpoint/reset_kv_cache/path",
            "/cfg/endpoint/server_profiler/start_path",
            "/cfg/endpoint/server_profiler/stop_path",
        ] {
            let slot = projection
                .secret_slots()
                .iter()
                .find(|slot| slot.path() == path)
                .unwrap_or_else(|| panic!("missing exact control-path slot {path}"));
            assert!(
                slot.public_url().is_none(),
                "control paths restore from exact values, not URL topology"
            );
        }
        let public = serde_json::to_string(projection.inspection_run()).unwrap();
        for secret in [
            "segment-secret",
            "ready-secret",
            "reset-secret",
            "start-secret",
            "stop-secret",
        ] {
            assert!(
                !public.contains(secret),
                "public projection leaked {secret}"
            );
        }

        let local = capture_with_injection(
            &projection,
            &Default::default(),
            &literal,
            &Default::default(),
        )
        .unwrap();
        validate_cross_host_worker_slots(&projection, &local, &Default::default(), &literal)
            .expect("independent exact default and named control slots can restore the partition");
        assert!(
            validate_cross_host_worker_slots(
                &projection,
                &local,
                &Default::default(),
                &Default::default()
            )
            .is_err(),
            "missing exact control-path delivery must fail before launch"
        );
        let mut wrong: std::collections::BTreeMap<String, String> =
            serde_json::from_slice(&literal.encode_private().unwrap()).unwrap();
        wrong.insert(
            "/cfg/endpoint/api_key".into(),
            "wrong-private-canary".into(),
        );
        let wrong =
            aiperf_core::protocol::controller::join::projection::LocalSecretSlots::decode_private(
                &serde_json::to_vec(&wrong).unwrap(),
            )
            .unwrap();
        for (bootstrap, independent) in [(&wrong, &literal), (&Default::default(), &wrong)] {
            let error =
                validate_cross_host_worker_slots(&projection, &local, bootstrap, independent)
                    .expect_err("a present mismatch must not fall back to shared injection");
            let message = format!("{error:#}");
            assert!(!message.contains("wrong-private-canary"));
            assert!(!message.contains("segment-secret"));
        }
        let undeclared =
            aiperf_core::protocol::controller::join::projection::LocalSecretSlots::decode_private(
                br#"{"/undeclared":"private-canary"}"#,
            )
            .unwrap();
        assert!(
            validate_cross_host_worker_slots(&projection, &local, &undeclared, &literal).is_err()
        );
        assert!(
            validate_cross_host_worker_slots(&projection, &local, &Default::default(), &undeclared)
                .is_err()
        );
        let restored = projection.restore(&local).unwrap();
        assert_eq!(
            restored.cfg.endpoint_profiles["named"],
            authored.cfg.endpoint_profiles["named"]
        );
        let endpoint = restored.cfg.endpoint.unwrap();
        assert_eq!(endpoint.api_key.as_deref(), Some("segment-secret"));
        assert_eq!(endpoint.path.as_deref(), Some("/v1/segment-secret"));
        assert_eq!(
            endpoint.readiness_path.as_deref(),
            Some("/ready?token=ready-secret")
        );
        assert_eq!(
            endpoint
                .reset_kv_cache
                .as_ref()
                .and_then(|config| config.path.as_deref()),
            Some("/reset/segment-secret?api_key=reset-secret")
        );
        assert_eq!(
            endpoint
                .server_profiler
                .as_ref()
                .and_then(|config| config.start_path.as_deref()),
            Some("/start/segment-secret?token=start-secret")
        );
        assert_eq!(
            endpoint
                .server_profiler
                .as_ref()
                .and_then(|config| config.stop_path.as_deref()),
            Some("/stop?token=stop-secret")
        );
    }

    #[test]
    fn named_slots_never_fall_back_to_shared_endpoint_credentials() {
        use aiperf_core::protocol::controller::join::projection::{
            LocalSecretSlots, SecretFreeRun,
        };
        let mut authored = run();
        authored.cfg.endpoint_profiles.insert(
            "named".into(),
            serde_json::json!({
                "type": "chat",
                "urls": ["http://named.test:8000/v1"],
                "api_key": REDACTED_VALUE
            }),
        );
        let (projection, literal) = SecretFreeRun::extract_platform(&authored).unwrap();
        let slot = projection
            .secret_slots()
            .iter()
            .find(|slot| slot.path() == "/cfg/endpoint_profiles/named/api_key")
            .expect("named API key slot");
        let injection = EndpointCredentialInjection {
            api_key: Some("default-endpoint-secret".into()),
            ..Default::default()
        };
        assert_eq!(injected_slot(slot, &injection), None);
        assert!(
            capture_with_injection(&projection, &literal, &Default::default(), &injection).is_err()
        );

        let exact = LocalSecretSlots::decode_private(
            br#"{"/cfg/endpoint_profiles/named/api_key":"named-exact-secret"}"#,
        )
        .unwrap();
        let local = capture_with_injection(&projection, &literal, &exact, &injection).unwrap();
        let restored = projection.restore(&local).unwrap();
        assert_eq!(
            restored.cfg.endpoint_profiles["named"]["api_key"],
            "named-exact-secret"
        );
    }

    #[test]
    fn landed_capture_accepts_full_controller_bundle_and_filters_dataset_values() {
        let endpoint_bytes = "plus+/slash/%percent=equals";
        let named_bytes = "named+/slot/%=bytes";
        let mut authored = run();
        authored.cfg.endpoint.as_mut().unwrap().api_key = Some(endpoint_bytes.into());
        authored.cfg.endpoint_profiles.insert(
            "named".into(),
            serde_json::json!({"api_key": REDACTED_VALUE}),
        );
        let dataset_url = "https://bucket.test/data?X-Amz-Signature=dataset-canary#sha256=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        authored.cfg.datasets = Some(vec![
            serde_json::from_value(serde_json::json!({
                "type": "file", "format": "mooncake_trace", "sampling": "sequential",
                "path": dataset_url, "options": {}
            }))
            .expect("remote dataset"),
        ]);
        authored.cfg.input_config_datasets.insert(
            0,
            aiperf_core::config::model::config::InputConfigDataset {
                name: Some("main".into()),
                path: Some(std::path::PathBuf::from(dataset_url)),
            },
        );
        let (projection, literal) =
            aiperf_core::protocol::controller::join::projection::SecretFreeRun::extract_platform(
                &authored,
            )
            .expect("full controller projection");
        let extra =
            aiperf_core::protocol::controller::join::projection::LocalSecretSlots::decode_private(
                format!("{{\"/cfg/endpoint_profiles/named/api_key\":{named_bytes:?}}}").as_bytes(),
            )
            .unwrap();
        let local = capture_with_injection_mode(
            &projection,
            &literal,
            &extra,
            &EndpointCredentialInjection::default(),
            true,
        )
        .expect("full local bundle remains compatible with landed capture");
        assert!(local.contains_path("/cfg/endpoint/api_key"));
        assert!(local.contains_path("/cfg/endpoint_profiles/named/api_key"));
        assert!(!local.has_dataset_credentials());
        let restored = projection.restore_landed(&local).expect("landed restore");
        assert_eq!(
            restored.cfg.endpoint.as_ref().unwrap().api_key.as_deref(),
            Some(endpoint_bytes)
        );
        assert_eq!(
            restored.cfg.endpoint_profiles["named"]["api_key"],
            named_bytes
        );
        let aiperf_core::config::model::dataset::Dataset::File(file) =
            &restored.cfg.datasets.as_ref().unwrap()[0]
        else {
            panic!("file dataset")
        };
        let public = "https://bucket.test/data?X-Amz-Signature=<redacted>#sha256=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        assert_eq!(file.path.as_deref(), Some(public));
        assert_eq!(
            restored.cfg.input_config_datasets[&0].path.as_deref(),
            Some(std::path::Path::new(public))
        );
    }

    #[test]
    fn controller_projection_refuses_unknown_duplicate_and_malformed_framing() {
        use aiperf_core::protocol::controller::join::projection::SecretFreeRun;
        let (projection, _) = SecretFreeRun::extract(&run()).unwrap();
        let public =
            aiperf_core::protocol::controller::encode_controller_projection(&projection).unwrap();
        for altered in [
            public.replacen("\"version\":1", "\"version\":2", 1),
            public.replacen("\"version\":1", "\"version\":1,\"version\":1", 1),
            public.replacen("\"version\":1", "\"version\":1,\"unknown\":true", 1),
            "{\"kind\":\"aiperf.controller-projection\"}".into(),
        ] {
            assert!(decode_controller_projection(altered.as_bytes()).is_err());
        }
    }

    #[test]
    fn private_transport_fills_unset_and_redacted_but_not_literal() {
        let mut injection = EndpointCredentialInjection {
            api_key: Some("sk-real".to_owned()),
            ..Default::default()
        };
        let mut unset = endpoint();
        apply_endpoint_credentials(&mut unset, &injection, true).expect("fill unset");
        assert_eq!(unset.api_key.as_deref(), Some("sk-real"));

        let mut redacted = endpoint();
        redacted.api_key = Some(REDACTED_VALUE.to_owned());
        apply_endpoint_credentials(&mut redacted, &injection, true).expect("fill redacted");
        assert_eq!(redacted.api_key.as_deref(), Some("sk-real"));

        let mut literal = endpoint();
        literal.api_key = Some("sk-authored".to_owned());
        injection.urls = None;
        apply_endpoint_credentials(&mut literal, &injection, true).expect("literal untouched");
        assert_eq!(literal.api_key.as_deref(), Some("sk-authored"));
    }

    #[test]
    fn alias_fills_only_a_redacted_slot() {
        let injection = EndpointCredentialInjection {
            api_key: Some("sk-ambient".to_owned()),
            api_key_from_alias: true,
            ..Default::default()
        };
        let mut unset = endpoint();
        apply_endpoint_credentials(&mut unset, &injection, true).expect("unset stays unset");
        assert_eq!(unset.api_key, None);

        let mut redacted = endpoint();
        redacted.api_key = Some(REDACTED_VALUE.to_owned());
        apply_endpoint_credentials(&mut redacted, &injection, true).expect("rehydrate redacted");
        assert_eq!(redacted.api_key.as_deref(), Some("sk-ambient"));
    }

    #[test]
    fn injected_headers_replace_same_named_and_keep_the_rest() {
        let mut endpoint = endpoint();
        endpoint
            .headers
            .insert("Authorization".to_owned(), REDACTED_VALUE.to_owned());
        endpoint
            .headers
            .insert("X-Trace".to_owned(), "keep-me".to_owned());
        let injection = EndpointCredentialInjection {
            headers: Some(vec![("Authorization".to_owned(), "Bearer real".to_owned())]),
            ..Default::default()
        };
        apply_endpoint_credentials(&mut endpoint, &injection, true).expect("header fill");
        assert_eq!(
            endpoint.headers.get("Authorization").map(String::as_str),
            Some("Bearer real")
        );
        assert_eq!(
            endpoint.headers.get("X-Trace").map(String::as_str),
            Some("keep-me")
        );
    }

    #[test]
    fn injected_urls_replace_the_authored_list() {
        let mut filled = endpoint();
        filled.urls = vec![format!("http://{REDACTED_VALUE}@llm.test:8000")];
        let injection = EndpointCredentialInjection {
            urls: Some(vec!["http://user:pass@llm.test:8000".to_owned()]),
            ..Default::default()
        };
        apply_endpoint_credentials(&mut filled, &injection, true).expect("url fill");
        assert_eq!(filled.urls, ["http://user:pass@llm.test:8000"]);

        // An empty injected list is the oracle's falsy case: no replacement.
        let mut kept = endpoint();
        let injection = EndpointCredentialInjection {
            urls: Some(Vec::new()),
            ..Default::default()
        };
        apply_endpoint_credentials(&mut kept, &injection, true).expect("empty keeps authored");
        assert_eq!(kept.urls, ["http://llm.test:8000"]);
    }

    #[test]
    fn injected_proxy_restores_only_an_authored_redacted_slot() {
        const RAW: &str = "http://user:proxy-secret@proxy.test:3128";
        let injection = EndpointCredentialInjection {
            proxy: Some(RAW.to_owned()),
            ..Default::default()
        };
        let mut redacted = endpoint();
        redacted.proxy = Some("http://<redacted>@proxy.test:3128".to_owned());
        apply_endpoint_credentials(&mut redacted, &injection, true).expect("proxy fill");
        assert_eq!(redacted.proxy.as_deref(), Some(RAW));

        let mut literal = endpoint();
        literal.proxy = Some("http://proxy.test:3129".to_owned());
        apply_endpoint_credentials(&mut literal, &injection, true)
            .expect("literal proxy stays authoritative");
        assert_eq!(literal.proxy.as_deref(), Some("http://proxy.test:3129"));

        let mut absent = endpoint();
        apply_endpoint_credentials(&mut absent, &injection, true)
            .expect("injection cannot add proxy intent");
        assert_eq!(absent.proxy, None);
    }

    fn assert_crafted_proxy_parser_differential(injected: &str) {
        // Non-vacuous control: textual redaction alone accepts both forms, but
        // the transport parser does not select the authored proxy authority.
        assert_eq!(redact_url(injected), "http://<redacted>@proxy.test:3128");
        let transport_mismatch = match url::Url::parse(injected) {
            Ok(parsed) => {
                parsed.host_str() != Some("proxy.test")
                    || parsed.port_or_known_default() != Some(3128)
            }
            Err(_) => true,
        };
        assert!(
            transport_mismatch,
            "crafted proxy Secret unexpectedly selected the authored transport topology"
        );
    }

    #[test]
    fn injected_proxy_blank_mismatched_or_parser_differential_never_fills_the_authored_slot() {
        for invalid in [
            "",
            "   ",
            "http://user:different-secret@other.test:3128",
            r"http://user:crafted-host-secret@other.test\@proxy.test:3128",
            r"http://user:crafted-empty-host-secret@\@proxy.test:3128",
        ] {
            if invalid.contains('\\') {
                assert_crafted_proxy_parser_differential(invalid);
            }
            let injection = EndpointCredentialInjection {
                proxy: Some(invalid.to_owned()),
                ..Default::default()
            };
            let mut unresolved = endpoint();
            unresolved.proxy = Some("http://<redacted>@proxy.test:3128".to_owned());
            let error = apply_endpoint_credentials(&mut unresolved, &injection, true)
                .expect_err("blank, mismatched, or parser-divergent proxy Secret refuses");
            assert_eq!(
                unresolved.proxy.as_deref(),
                Some("http://<redacted>@proxy.test:3128")
            );
            let message = format!("{error:#}");
            assert!(message.contains("AIPERF_INJECTED_PROXY_URL"), "{message}");
            assert!(!message.contains("different-secret"), "{message}");
        }
    }

    #[test]
    fn projection_secret_transport_restores_proxy() {
        use aiperf_core::protocol::controller::join::projection::SecretFreeRun;
        const RAW: &str = "http://user:projection-proxy-secret@proxy.test:3128";
        let mut run = run();
        run.cfg.endpoint.as_mut().unwrap().proxy =
            Some("http://<redacted>@proxy.test:3128".to_owned());
        let (projection, literal) = SecretFreeRun::extract_platform(&run).unwrap();
        assert!(
            projection
                .secret_slots()
                .iter()
                .any(|slot| slot.path() == "/cfg/endpoint/proxy")
        );
        let injection = EndpointCredentialInjection {
            proxy: Some(RAW.to_owned()),
            ..Default::default()
        };
        let local = capture_with_injection(&projection, &literal, &Default::default(), &injection)
            .expect("capture proxy Secret");
        let restored = projection.restore(&local).expect("restore proxy Secret");
        assert_eq!(
            restored
                .cfg
                .endpoint
                .as_ref()
                .and_then(|endpoint| endpoint.proxy.as_deref()),
            Some(RAW)
        );
    }

    #[test]
    fn projection_rejects_blank_mismatched_or_parser_divergent_proxy_secret() {
        use aiperf_core::protocol::controller::join::projection::SecretFreeRun;
        let mut run = run();
        run.cfg.endpoint.as_mut().unwrap().proxy =
            Some("http://<redacted>@proxy.test:3128".to_owned());
        let (projection, literal) = SecretFreeRun::extract_platform(&run).unwrap();
        for invalid in [
            "",
            "   ",
            "http://user:different-secret@other.test:3128",
            r"http://user:crafted-host-secret@other.test\@proxy.test:3128",
            r"http://user:crafted-empty-host-secret@\@proxy.test:3128",
        ] {
            if invalid.contains('\\') {
                assert_crafted_proxy_parser_differential(invalid);
            }
            let injection = EndpointCredentialInjection {
                proxy: Some(invalid.to_owned()),
                ..Default::default()
            };
            let error =
                capture_with_injection(&projection, &literal, &Default::default(), &injection)
                    .expect_err(
                        "projection refuses a blank, mismatched, or parser-divergent proxy Secret",
                    );
            assert!(!format!("{error:#}").contains("different-secret"));
        }
    }

    #[test]
    fn projection_secret_transport_restores_named_proxy() {
        use aiperf_core::protocol::controller::join::projection::SecretFreeRun;
        const RAW: &str = "http://proxyacct:named-projection-secret@proxy.test:3128";
        let mut run = run();
        run.cfg.endpoint_profiles.insert(
            "named".to_owned(),
            serde_json::json!({"proxy": "http://<redacted>@proxy.test:3128"}),
        );
        let (projection, literal) = SecretFreeRun::extract_platform(&run).unwrap();
        let slot = projection
            .secret_slots()
            .iter()
            .find(|slot| slot.path() == "/cfg/endpoint_profiles/named/proxy")
            .expect("named proxy slot");
        let injection = EndpointCredentialInjection {
            proxy: Some(RAW.to_owned()),
            ..Default::default()
        };
        assert_eq!(injected_slot(slot, &injection), Some(RAW));
        aiperf_core::protocol::controller::encode_controller_projection(&projection)
            .expect("named proxy projection encodes");
        let local = capture_with_injection(&projection, &literal, &Default::default(), &injection)
            .expect("capture named proxy Secret");
        let restored = projection
            .restore(&local)
            .expect("restore named proxy Secret");
        assert_eq!(restored.cfg.endpoint_profiles["named"]["proxy"], RAW);
    }

    fn dataset_run(path: &str) -> BenchmarkRun {
        let mut run = run();
        run.cfg.datasets = Some(vec![
            serde_json::from_value(serde_json::json!({
                "type": "file",
                "sampling": "sequential",
                "options": {},
                "path": path,
            }))
            .expect("file dataset fixture"),
        ]);
        run
    }

    fn dataset_path(run: &BenchmarkRun) -> Option<&str> {
        match run.cfg.datasets.as_deref()?.first()? {
            aiperf_core::config::model::dataset::Dataset::File(file) => file.path.as_deref(),
            _ => None,
        }
    }

    const RAW_DATASET: &str =
        "https://bucket.test/data.jsonl?X-Amz-Signature=sig-secret&X-Amz-Credential=AKIA";
    const REDACTED_DATASET: &str =
        "https://bucket.test/data.jsonl?X-Amz-Signature=<redacted>&X-Amz-Credential=<redacted>";

    #[test]
    fn injected_dataset_urls_replace_a_redacted_path_by_canonical() {
        let mut run = dataset_run(REDACTED_DATASET);
        apply_injected_dataset_urls(&mut run, Some(&[RAW_DATASET.to_owned()])).expect("fill");
        assert_eq!(dataset_path(&run), Some(RAW_DATASET));

        // Matching injected entries are accounted for, but never override an
        // authored literal, whether credential-free or already credentialed.
        for path in [
            "https://bucket.test/data.jsonl",
            "https://bucket.test/data.jsonl?X-Amz-Signature=authored",
        ] {
            let mut run = dataset_run(path);
            apply_injected_dataset_urls(&mut run, Some(&[RAW_DATASET.to_owned()]))
                .expect("literal reference matches without replacement");
            assert_eq!(dataset_path(&run), Some(path));
        }
    }

    #[test]
    fn injected_dataset_urls_preserve_the_public_content_pin() {
        let digest = "f".repeat(64);
        let redacted = format!("{REDACTED_DATASET}#sha256={digest}");
        let mut run = dataset_run(&redacted);
        apply_injected_dataset_urls(&mut run, Some(&[RAW_DATASET.to_owned()])).expect("fill");
        assert_eq!(
            dataset_path(&run),
            Some(format!("{RAW_DATASET}#sha256={digest}").as_str())
        );

        let conflicting = format!("{REDACTED_DATASET}#sha256={}", "0".repeat(64));
        let injected = format!("{RAW_DATASET}#sha256={digest}");
        let mut run = dataset_run(&conflicting);
        assert!(
            apply_injected_dataset_urls(&mut run, Some(&[injected])).is_err(),
            "the Secret cannot replace the publicly pinned content"
        );
    }

    #[test]
    fn private_slot_restoration_preserves_the_public_content_pin() {
        use aiperf_core::protocol::controller::join::projection::SecretFreeRun;

        let digest = "d".repeat(64);
        let redacted = format!("{REDACTED_DATASET}#sha256={digest}");
        let run = dataset_run(&redacted);
        let (projection, literal) = SecretFreeRun::extract_platform(&run).unwrap();
        assert!(
            projection
                .secret_slots()
                .iter()
                .any(|slot| slot.path().ends_with("/path"))
        );
        let injection = EndpointCredentialInjection {
            dataset_urls: Some(vec![RAW_DATASET.to_owned()]),
            ..Default::default()
        };
        let local = capture_with_injection(&projection, &literal, &Default::default(), &injection)
            .expect("capture pinned dataset Secret");
        let restored = projection
            .restore(&local)
            .expect("restore pinned dataset Secret");
        assert_eq!(
            dataset_path(&restored),
            Some(format!("{RAW_DATASET}#sha256={digest}").as_str())
        );
    }

    #[test]
    fn injected_dataset_urls_leave_a_benign_local_path() {
        let mut run = dataset_run("/tmp/local.jsonl");
        apply_injected_dataset_urls(&mut run, None).expect("local path needs no transport");
        assert_eq!(dataset_path(&run), Some("/tmp/local.jsonl"));

        // A raw presigned path already carries its credential (the direct
        // path authors one), so it needs no rehydration and is left intact.
        let mut run = dataset_run(RAW_DATASET);
        apply_injected_dataset_urls(&mut run, None).expect("a raw reference needs no transport");
        assert_eq!(dataset_path(&run), Some(RAW_DATASET));
    }

    /// A bare marker (`path: "<redacted>"`) has no public URL form, so no
    /// injected URL can be bound to it. It must be refused by name here rather
    /// than skipped and then reported downstream as a signing-topology
    /// mismatch, which claims an object matched and a signature rotated.
    #[test]
    fn injected_dataset_urls_refuse_a_bare_marker_without_a_public_form() {
        let mut run = dataset_run(REDACTED_VALUE);
        let error = apply_injected_dataset_urls(&mut run, None)
            .expect_err("a bare marker can never be restored");
        let message = format!("{error:#}");
        assert!(message.contains("bare redaction marker"), "{message}");
        assert!(message.contains("no public URL form"), "{message}");
        assert!(!message.contains(INJECTED_DATASET_URLS), "{message}");
        assert_eq!(dataset_path(&run), Some(REDACTED_VALUE));
    }

    /// The writer redacts any `scheme://` credential, but the fetcher accepts
    /// only four schemes. A `gs://` path with a redacted credential therefore
    /// has a public URL form that can never be fetched, so the bare-marker
    /// remedy ("author the full URL") would redact straight back to the same
    /// marker. The refusal must name the reachable cause instead.
    #[test]
    fn injected_dataset_urls_name_an_unsupported_scheme_instead_of_a_bare_marker() {
        let mut run = dataset_run("gs://<redacted>@bucket/x.jsonl");
        let error = apply_injected_dataset_urls(&mut run, None)
            .expect_err("a scheme the fetcher rejects can never be restored");
        let message = format!("{error:#}");
        assert!(
            message.contains("scheme the dataset fetcher does not accept"),
            "{message}"
        );
        assert!(
            message.contains("hf://, s3://, https:// or http://"),
            "the remedy must name a fetchable scheme: {message}"
        );
        assert!(
            !message.contains("bare redaction marker"),
            "a public URL form exists here: {message}"
        );
        assert!(!message.contains("bucket/x.jsonl"), "{message}");
    }

    #[test]
    fn injected_dataset_urls_refuse_an_unmatched_credentialed_dataset() {
        let mut run = dataset_run(REDACTED_DATASET);
        let error =
            apply_injected_dataset_urls(&mut run, None).expect_err("no URL refuses the run");
        let message = format!("{error:#}");
        assert!(
            message.contains("AIPERF_INJECTED_DATASET_URLS"),
            "{message}"
        );
        assert!(
            !message.contains("sig-secret"),
            "the refusal must not echo the credential: {message}"
        );
    }

    #[test]
    fn injected_dataset_urls_refuse_malformed_duplicate_and_unmatched_entries() {
        let mut run = dataset_run("https://bucket.test/data.jsonl");
        let error = apply_injected_dataset_urls(&mut run, Some(&["not a reference".to_owned()]))
            .expect_err("malformed entry refuses");
        assert!(format!("{error:#}").contains("entry 0"), "{error:#}");

        let mut run = dataset_run("https://bucket.test/data.jsonl");
        let error = apply_injected_dataset_urls(
            &mut run,
            Some(&[
                "https://bucket.test/data.jsonl?X-Amz-Signature=a".to_owned(),
                "https://bucket.test/data.jsonl?X-Amz-Signature=b".to_owned(),
            ]),
        )
        .expect_err("two URLs for one dataset refuse");
        assert!(
            format!("{error:#}").contains("different URLs for the same dataset"),
            "{error:#}"
        );

        let mut run = dataset_run("https://bucket.test/data.jsonl");
        let error = apply_injected_dataset_urls(
            &mut run,
            Some(&["https://other.test/other.jsonl".to_owned()]),
        )
        .expect_err("an injected URL matching no dataset refuses");
        assert!(
            format!("{error:#}").contains("matches no dataset"),
            "{error:#}"
        );
    }

    #[test]
    fn injected_dataset_urls_refuse_entries_without_a_dataset_section() {
        for datasets in [None, Some(Vec::new())] {
            let mut run = run();
            run.cfg.datasets = datasets;
            let error = apply_injected_dataset_urls(&mut run, Some(&[RAW_DATASET.to_owned()]))
                .expect_err("a dataset-less run cannot consume an injected URL");
            let message = format!("{error:#}");
            assert!(message.contains("matches no dataset"), "{message}");
            assert!(!message.contains("sig-secret"), "{message}");
        }
    }

    /// The projection path: a redacted dataset path is captured as an
    /// unresolved slot and filled from `AIPERF_INJECTED_DATASET_URLS` by
    /// canonical reference, so the controller/worker never fetches
    /// `<redacted>`.
    #[test]
    fn projection_capture_fills_a_redacted_dataset_path_from_the_injection() {
        use aiperf_core::protocol::controller::join::projection::{
            LocalSecretSlots, SecretFreeRun,
        };
        let run = dataset_run(REDACTED_DATASET);
        let (projection, slots) = SecretFreeRun::extract_platform(&run).expect("project");
        assert!(
            slots.secret_values().is_empty(),
            "a redacted dataset path carries no secret in the bootstrap slots"
        );
        assert!(
            projection
                .secret_slots()
                .iter()
                .any(|slot| slot.path() == "/cfg/datasets/0/path"),
            "the dataset path must be a declared slot"
        );
        let injection = EndpointCredentialInjection {
            dataset_urls: Some(vec![RAW_DATASET.to_owned()]),
            ..Default::default()
        };
        let empty = LocalSecretSlots::default();
        let filled = capture_with_injection(&projection, &empty, &empty, &injection)
            .expect("the injected URL fills the dataset slot");
        let restored = projection.restore(&filled).expect("restore");
        assert_eq!(dataset_path(&restored), Some(RAW_DATASET));
    }

    #[test]
    fn projection_capture_explains_dataset_rotation_and_unresolved_values() {
        use aiperf_core::protocol::controller::join::projection::SecretFreeRun;
        let (projection, local) =
            SecretFreeRun::extract_platform(&dataset_run(REDACTED_DATASET)).unwrap();
        for (url, expected) in [
            (
                format!("{RAW_DATASET}&X-Amz-Security-Token=rotation-token-canary"),
                "Regenerate the manifest with the rotated URL",
            ),
            (REDACTED_DATASET.to_owned(), "unresolved dataset credential"),
        ] {
            let injection = EndpointCredentialInjection {
                dataset_urls: Some(vec![url]),
                ..Default::default()
            };
            let error =
                capture_with_injection(&projection, &local, &Default::default(), &injection)
                    .expect_err("bad dataset delivery needs an actionable refusal");
            let message = format!("{error:#}");
            assert!(message.contains(expected), "{message}");
            assert!(message.contains(INJECTED_DATASET_URLS), "{message}");
            assert!(!message.contains("rotation-token-canary"), "{message}");
            assert!(!message.contains("sig-secret"), "{message}");
        }
    }

    #[test]
    fn projection_capture_enforces_dataset_secret_validation() {
        use aiperf_core::protocol::controller::join::projection::SecretFreeRun;
        for (urls, expected) in [
            (vec!["bare-token-canary".to_owned()], "entry 0"),
            (
                vec![
                    RAW_DATASET.to_owned(),
                    RAW_DATASET.replace("sig-secret", "rotated-canary"),
                ],
                "different URLs for the same dataset",
            ),
            (
                vec![
                    RAW_DATASET.to_owned(),
                    "https://other.test/unused".to_owned(),
                ],
                "matches no dataset",
            ),
            (Vec::new(), "has no URL for it"),
        ] {
            let authored = dataset_run(REDACTED_DATASET);
            let (projection, local) = SecretFreeRun::extract_platform(&authored).unwrap();
            let injection = EndpointCredentialInjection {
                dataset_urls: Some(urls),
                ..Default::default()
            };
            let error =
                capture_with_injection(&projection, &local, &Default::default(), &injection)
                    .expect_err("projection must enforce the same startup rules as a bare run");
            let message = format!("{error:#}");
            assert!(message.contains(expected), "{message}");
            for secret in ["bare-token-canary", "sig-secret", "rotated-canary"] {
                assert!(!message.contains(secret), "{message}");
            }
        }
        // An unrelated entry must fail even if there are no dataset slots.
        let (projection, local) = SecretFreeRun::extract_platform(&run()).unwrap();
        let injection = EndpointCredentialInjection {
            dataset_urls: Some(vec![RAW_DATASET.to_owned()]),
            ..Default::default()
        };
        let error = capture_with_injection(&projection, &local, &Default::default(), &injection)
            .expect_err("unused Secret on a dataset-less projection must refuse");
        assert!(format!("{error:#}").contains("matches no dataset"));
    }

    #[test]
    fn controller_projection_classifies_malformed_dataset_url_json() {
        use aiperf_core::protocol::controller::join::projection::SecretFreeRun;

        const MALFORMED: &str = "{not-json-canary";
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(controller_projection_classifies_malformed_dataset_url_json)
            ),
            &[
                (INJECTED_API_KEY, None),
                (API_KEY_ALIAS, None),
                (INJECTED_HEADERS, None),
                (INJECTED_ENDPOINT_URLS, None),
                (INJECTED_PROXY_URL, None),
                (INJECTED_DATASET_URLS, Some(MALFORMED)),
                (INJECTED_SECRET_SLOTS, None),
            ],
        ) {
            return;
        }
        let (projection, local) =
            SecretFreeRun::extract_platform(&dataset_run(REDACTED_DATASET)).unwrap();
        let error = capture_projection_credentials(&projection, &local)
            .expect_err("malformed dataset URL JSON refuses controller startup");
        assert!(
            is_dataset_credential_error(&error),
            "the controller must report this through the dataset-manager termination path: {error:#}"
        );
        let message = format!("{error:#}");
        assert!(
            message.contains("AIPERF_INJECTED_DATASET_URLS contains invalid JSON"),
            "{message}"
        );
        assert!(!message.contains(MALFORMED), "{message}");
    }

    #[test]
    fn require_resolved_names_each_missing_variable() {
        let mut unresolved = endpoint();
        unresolved.api_key = Some(REDACTED_VALUE.to_owned());
        unresolved
            .headers
            .insert("X-Api-Key".to_owned(), REDACTED_VALUE.to_owned());
        unresolved.urls = vec![format!("https://{REDACTED_VALUE}@llm.test:8000")];
        unresolved.proxy = Some(format!("http://{REDACTED_VALUE}@proxy.test:3128"));
        let error = apply_endpoint_credentials(&mut unresolved, &Default::default(), true)
            .expect_err("all placeholders refuse");
        let message = format!("{error:#}");
        assert!(
            message.contains("AIPERF_INJECTED_API_KEY (or OPENAI_API_KEY)"),
            "{message}"
        );
        assert!(message.contains("AIPERF_INJECTED_HEADERS"), "{message}");
        assert!(
            message.contains("AIPERF_INJECTED_ENDPOINT_URLS"),
            "{message}"
        );
        assert!(message.contains("AIPERF_INJECTED_PROXY_URL"), "{message}");

        let mut clean = endpoint();
        clean.api_key = Some("sk-literal".to_owned());
        apply_endpoint_credentials(&mut clean, &Default::default(), true)
            .expect("literal credentials need no injection");
    }

    #[test]
    fn an_unresolved_placeholder_refuses_without_require_resolved_too() {
        let mut endpoint = endpoint();
        endpoint.api_key = Some(REDACTED_VALUE.to_owned());
        refuse_unresolved_endpoint_credentials(&endpoint).expect_err("placeholder refuses");
        apply_endpoint_credentials(&mut endpoint, &Default::default(), false)
            .expect("overlay alone does not refuse");
    }

    #[test]
    fn restored_header_provenance_binds_exact_slots_without_run_rescanning() {
        let restored = RestoredEndpointCredentials {
            headers: vec![
                ("X-Short".to_owned(), "1".to_owned()),
                ("X/Esc~".to_owned(), "true".to_owned()),
            ],
        };
        let mut slots =
            aiperf_core::protocol::controller::join::projection::LocalSecretSlots::default();
        restored.merge_into(&mut slots).expect("merge provenance");
        let values = slots.secret_values();
        assert!(values.contains_exact_text("1"));
        assert!(values.contains_exact_text("true"));
        let encoded: std::collections::BTreeMap<String, String> =
            serde_json::from_slice(&slots.encode_private().expect("encode private slots"))
                .expect("decode slot paths");
        assert_eq!(encoded["/cfg/endpoint/headers/X-Short"], "1");
        assert_eq!(encoded["/cfg/endpoint/headers/X~1Esc~0"], "true");
    }

    #[test]
    fn parse_rejects_non_string_members() {
        let error = parse_injected_headers(Some(r#"{"Authorization": 1}"#.to_owned()))
            .expect_err("non-string header value refuses");
        assert!(
            format!("{error:#}").contains("must decode to a JSON object with string values"),
            "{error:#}"
        );
        let error = parse_injected_urls(
            INJECTED_ENDPOINT_URLS,
            Some(r#"["http://a", 2]"#.to_owned()),
        )
        .expect_err("non-string url refuses");
        assert!(
            format!("{error:#}").contains("must decode to a JSON list of strings"),
            "{error:#}"
        );
        let error =
            parse_injected_headers(Some("not json".to_owned())).expect_err("invalid JSON refuses");
        assert!(
            format!("{error:#}").contains("AIPERF_INJECTED_HEADERS contains invalid JSON"),
            "{error:#}"
        );
        let error = parse_injected_headers(Some(r#""FAKE-BARE-SECRET""#.to_owned()))
            .expect_err("a JSON string is not a header map");
        let message = format!("{error:#}");
        assert!(message.contains("contains invalid JSON"), "{message}");
        assert!(
            !message.contains("FAKE-BARE-SECRET"),
            "the parser must not retain serde's value-bearing cause: {message}"
        );
        let error = parse_injected_urls(
            INJECTED_ENDPOINT_URLS,
            Some(r#"["https://FAKE-BARE-SECRET""#.to_owned()),
        )
        .expect_err("malformed URL JSON refuses");
        let message = format!("{error:#}");
        assert!(message.contains("contains invalid JSON"), "{message}");
        assert!(
            !message.contains("FAKE-BARE-SECRET"),
            "the URL parser must not retain serde's value-bearing cause: {message}"
        );
    }

    /// Baseline witness: the public ConfigMap-bound controller projection carries the exact
    /// authored record lexemes byte-for-byte and never the credential.
    #[test]
    fn controller_projection_wire_and_injection_keep_exact_wide_records() {
        use aiperf_core::protocol::controller::join::projection::SecretFreeRun;
        const RECORDS: &str = r#"[{"z":0,"hash_ids":[18446744073709551616,18446744073709551617,-18446744073709551617],"a":true}]"#;
        let mut run = run();
        run.cfg.endpoint.as_mut().unwrap().api_key = Some("wire-credential-canary".into());
        run.cfg.datasets.get_or_insert_with(Vec::new).push(
            serde_json::from_str(&format!(
                r#"{{"type":"file","format":"weka_trace","sampling":"sequential","options":{{}},"records":{RECORDS}}}"#
            ))
            .unwrap(),
        );
        let (projection, local) = SecretFreeRun::extract(&run).unwrap();
        let public =
            aiperf_core::protocol::controller::encode_controller_projection(&projection).unwrap();
        assert!(!public.contains("wire-credential-canary"));
        for lexeme in [
            "18446744073709551616",
            "18446744073709551617",
            "-18446744073709551617",
        ] {
            assert!(public.contains(lexeme), "public projection lost {lexeme}");
        }
        let decoded = decode_controller_projection(public.as_bytes()).unwrap();
        let restored = decoded.restore(&local).unwrap();
        let aiperf_core::config::model::dataset::Dataset::File(dataset) =
            &restored.cfg.datasets.as_deref().unwrap()[0]
        else {
            panic!("file dataset")
        };
        assert_eq!(dataset.records.as_ref().unwrap().get(), RECORDS);
        assert_eq!(
            restored.cfg.endpoint.as_ref().unwrap().api_key.as_deref(),
            Some("wire-credential-canary")
        );
    }

    /// Full controller-wrapper plus injected-capture flow: the public ConfigMap-bound
    /// string carries the exact authored records bytes, the declared credential
    /// is restored from private injection, and no records byte changes.
    #[test]
    fn controller_projection_wrapper_and_injected_capture_keep_full_raw_records_bytes() {
        use aiperf_core::protocol::controller::join::projection::SecretFreeRun;
        const RECORDS: &str = "[{\r\n  \"z\": 0,\n  \"hash_ids\": [18446744073709551616, 18446744073709551617, -18446744073709551617, 1e2],\n  \"\\u0061\": \"literal-A and \\u0041 plus \\uD83D\\uDE00\"\n}]";
        let mut run = run();
        run.cfg.endpoint.as_mut().unwrap().api_key = Some(REDACTED_VALUE.into());
        run.cfg.datasets.get_or_insert_with(Vec::new).push(
            serde_json::from_str(&format!(
                r#"{{"type":"file","format":"weka_trace","sampling":"sequential","options":{{}},"records":{RECORDS}}}"#
            ))
            .unwrap(),
        );
        let (projection, local) = SecretFreeRun::extract_platform(&run).unwrap();
        assert!(local.secret_values().is_empty());
        let public =
            aiperf_core::protocol::controller::encode_controller_projection(&projection).unwrap();
        // The public wrapper carries the exact authored records bytes.
        assert!(
            public.contains(RECORDS),
            "public wrapper lost raw records bytes"
        );
        let decoded = decode_controller_projection(public.as_bytes()).unwrap();
        let injection = EndpointCredentialInjection {
            api_key: Some("wrapper-injected-canary".into()),
            ..Default::default()
        };
        let captured =
            capture_with_injection(&decoded, &local, &Default::default(), &injection).unwrap();
        let restored = decoded.restore(&captured).unwrap();
        assert_eq!(
            restored.cfg.endpoint.as_ref().unwrap().api_key.as_deref(),
            Some("wrapper-injected-canary")
        );
        let aiperf_core::config::model::dataset::Dataset::File(dataset) =
            &restored.cfg.datasets.as_deref().unwrap()[0]
        else {
            panic!("file dataset")
        };
        assert_eq!(dataset.records.as_ref().unwrap().get(), RECORDS);
    }

    /// Injected capture traverses the records-local overlay arm: a declared
    /// credential inside records is filled from the private slot bundle while
    /// every untouched records byte (escape spellings, wide lexemes, spacing)
    /// survives.
    #[test]
    fn injected_capture_fills_records_local_slot_and_preserves_all_other_bytes() {
        use aiperf_core::protocol::controller::join::projection::{
            LocalSecretSlots, SecretFreeRun,
        };
        const RECORDS: &str = r#"[{"api_key":"<redacted>","note":"keep \u0041 me","hash_ids":[18446744073709551616, 18446744073709551617]}]"#;
        let mut run = run();
        run.cfg.datasets.get_or_insert_with(Vec::new).push(
            serde_json::from_str(&format!(
                r#"{{"type":"file","format":"weka_trace","sampling":"sequential","options":{{}},"records":{RECORDS}}}"#
            ))
            .unwrap(),
        );
        let (projection, local) = SecretFreeRun::extract_platform(&run).unwrap();
        assert!(local.secret_values().is_empty());
        assert!(
            projection
                .secret_slots()
                .iter()
                .any(|slot| slot.path() == "/cfg/datasets/0/records/0/api_key")
        );
        let extra = LocalSecretSlots::decode_private(
            br#"{"/cfg/datasets/0/records/0/api_key":"injected-record-canary"}"#,
        )
        .unwrap();
        let captured =
            capture_with_injection(&projection, &local, &extra, &Default::default()).unwrap();
        validate_cross_host_worker_slots(&projection, &captured, &local, &extra)
            .expect("independent exact records slots remain launchable");
        assert!(
            validate_cross_host_worker_slots(&projection, &captured, &local, &Default::default())
                .is_err(),
            "records slots without independent delivery must fail closed"
        );
        let restored = projection.restore(&captured).unwrap();
        let aiperf_core::config::model::dataset::Dataset::File(dataset) =
            &restored.cfg.datasets.as_deref().unwrap()[0]
        else {
            panic!("file dataset")
        };
        let expected = RECORDS.replace("\"<redacted>\"", "\"injected-record-canary\"");
        assert_eq!(dataset.records.as_ref().unwrap().get(), expected);
    }

    /// The admission capture retains the injected inventory, and the
    /// worker-side merge preserves it in the source overrides.
    #[test]
    fn captured_slots_retain_injected_inventory_through_worker_merge() {
        use aiperf_core::protocol::controller::join::projection::SecretFreeRun;

        let mut run = run();
        run.cfg.endpoint.as_mut().unwrap().api_key = Some(REDACTED_VALUE.into());
        let (projection, local) = SecretFreeRun::extract_platform(&run).unwrap();
        let injection = EndpointCredentialInjection {
            api_key: Some("injected-inventory-canary".into()),
            ..Default::default()
        };
        let captured =
            capture_with_injection(&projection, &local, &Default::default(), &injection).unwrap();
        assert!(
            captured
                .secret_values()
                .contains_text("injected-inventory-canary"),
            "captured slots must retain the injected inventory"
        );
        let mut overrides =
            aiperf_workloads::input::prepared_source::PreparedSourceOverrides::default();
        overrides.merge_secret_values(&captured.secret_values());
        assert!(
            overrides
                .secret_values()
                .contains_text("injected-inventory-canary"),
            "worker merge must retain the injected inventory"
        );
    }
}
