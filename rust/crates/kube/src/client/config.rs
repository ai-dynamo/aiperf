// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The one kubeconfig resolver, with provenance-aware ambient proxy bypass.
//!
//! [`resolve`] owns every AIPerf Kubernetes configuration resolution; each
//! caller names its [`KubeconfigPolicy`]: the public `kube` commands resolve
//! local-then-in-cluster, the operator in-cluster-first, the public eval
//! commands an explicit kubeconfig context, and the in-pod eval roles only the
//! mounted service account.

use super::credential::retry as credential_retry;
use super::credential::source::{AuthorityChanged, InvalidSelection, ReloadSource};
use anyhow::{Context as _, Result};
use kube::Config;
use kube::config::{KubeConfigOptions, Kubeconfig, KubeconfigError};
use std::io::IsTerminal as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// A resolved authority, its invocation-selected credential reload source and
/// its captured credential provider.
#[derive(Clone)]
pub struct Loaded {
    /// The resolved client configuration.
    pub config: Config,
    pub(super) source: Option<Arc<ReloadSource>>,
    pub(super) provider: Option<Arc<super::credential::process::Authority>>,
    /// The invocation's explicitly selected context, carried for oracle-parity
    /// recovery notices; `None` keeps the oracle's generic phrasing.
    pub(super) notice_context: Option<String>,
}

impl Loaded {
    /// Static custom and in-cluster configurations acquire no ambient source.
    pub(super) fn unmanaged(config: Config) -> Self {
        Self {
            config,
            source: None,
            provider: None,
            notice_context: None,
        }
    }
}

#[derive(Clone, Default)]
struct Selection {
    path: Option<PathBuf>,
    context: Option<String>,
}

/// How [`resolve`] chooses between a kubeconfig and the in-cluster identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KubeconfigPolicy {
    /// Exactly the given kubeconfig file (the standard kubeconfig when no
    /// path is given) and the given context: no in-cluster fallback, no
    /// kube-rs debug overrides or credential reload. Captures the bounded
    /// credential-process provider without enabling authentication retries.
    Explicit,
    /// The public `kube` command order. The path is a `KUBECONFIG`-style
    /// source list (see [`selection_paths`]). A path or context selection is
    /// loaded or refused; without one the local kubeconfig is tried first and
    /// the in-cluster identity is the fallback, except that a parsed local
    /// selection never silently becomes an in-cluster user. Captures the
    /// credential reload source and the credential-process provider.
    LocalThenInCluster,
    /// The operator order. A path or context is an [`Explicit`](Self::Explicit)
    /// override that skips the in-cluster attempt; otherwise the in-cluster
    /// identity (`KUBERNETES_SERVICE_HOST`) loads first and the standard
    /// kubeconfig is the fallback.
    InClusterFirst,
    /// Only the mounted service account at `kubernetes.default.svc`: no
    /// kubeconfig, current-context, credential plugin, environment API
    /// override or proxy inference. A path or context is refused.
    InClusterOnly,
}

/// Why [`resolve`] refused a selection. Kubeconfig and in-cluster variants
/// display exactly their underlying error.
#[derive(Debug)]
pub enum ResolveError {
    /// The selected kubeconfig source could not be read.
    Read(KubeconfigError),
    /// The selected context is not named in the kubeconfig.
    ContextAbsent(KubeconfigError),
    /// The selected context could not be loaded.
    Load(KubeconfigError),
    /// The in-cluster identity could not be loaded.
    InCluster(kube::config::InClusterError),
    /// [`KubeconfigPolicy::InClusterOnly`] was given a path or context.
    SelectionRefused,
    /// Local authority selection or credential-provider capture failed; the
    /// chain keeps its typed authority refusals.
    Local(anyhow::Error),
}

impl ResolveError {
    /// Safe provider-setting refusal, never kubeconfig or credential contents.
    pub fn provider_configuration_diagnostic(&self) -> Option<&str> {
        match self {
            Self::Local(error) => error
                .downcast_ref::<super::credential::process::ProviderConfigurationError>()
                .map(|error| error.message.as_str()),
            _ => None,
        }
    }
}

impl std::fmt::Display for ResolveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Read(error) | Self::ContextAbsent(error) | Self::Load(error) => error.fmt(f),
            Self::InCluster(error) => error.fmt(f),
            Self::SelectionRefused => {
                f.write_str("in-cluster-only resolution accepts no kubeconfig path or context")
            }
            Self::Local(error) if f.alternate() => write!(f, "{error:#}"),
            Self::Local(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for ResolveError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Read(error) | Self::ContextAbsent(error) | Self::Load(error) => error.source(),
            Self::InCluster(error) => error.source(),
            Self::SelectionRefused | Self::Local(_) => None,
        }
    }
}

thread_local! {
    // Public command handlers are synchronous; each builds and drives its own
    // runtime on this thread. Never mutate process-wide KUBECONFIG for one call.
    static SELECTION: std::cell::RefCell<Selection> = std::cell::RefCell::default();
    static PINNED: std::cell::RefCell<Option<Loaded>> = const { std::cell::RefCell::new(None) };
}

/// Keep one resolved authority across submission, observation and collection.
pub struct PinnedConfigGuard {
    previous: Option<Loaded>,
    _not_send: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl Drop for PinnedConfigGuard {
    fn drop(&mut self) {
        PINNED.with(|config| *config.borrow_mut() = self.previous.take());
    }
}

/// Scope the already-resolved authority to this command's root runtime thread.
pub(super) fn pin(config: Loaded) -> PinnedConfigGuard {
    PinnedConfigGuard {
        previous: PINNED.with(|pinned| pinned.replace(Some(config))),
        _not_send: std::marker::PhantomData,
    }
}

/// Restore the previous invocation's client selection, including on failure.
pub struct SelectionGuard {
    previous: Selection,
    _not_send: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl Drop for SelectionGuard {
    fn drop(&mut self) {
        SELECTION.with(|selection| *selection.borrow_mut() = self.previous.clone());
    }
}

/// Select client configuration only for the current synchronous invocation.
pub fn select(path: Option<&str>, context: Option<&str>) -> SelectionGuard {
    let previous = SELECTION.with(|selection| {
        selection.replace(Selection {
            path: path.map(PathBuf::from),
            context: context.map(str::to_owned),
        })
    });
    SelectionGuard {
        previous,
        _not_send: std::marker::PhantomData,
    }
}

/// Namespace from the same captured authority used by nested submission paths.
pub(crate) fn pinned_namespace() -> Option<String> {
    PINNED.with(|pinned| {
        pinned
            .borrow()
            .as_ref()
            .map(|loaded| loaded.config.default_namespace.clone())
    })
}

/// `os.path.expanduser` shape for the user's own home only: a leading `~/`
/// (or bare `~`) expands; `~other` is left unchanged.
fn expand_home(path: std::path::PathBuf) -> std::path::PathBuf {
    let text = path.to_string_lossy();
    if (text == "~" || text.starts_with("~/"))
        && let Some(home) = home::home_dir()
    {
        return home.join(text.trim_start_matches('~').trim_start_matches('/'));
    }
    path
}

/// Oracle-shaped kubeconfig source list (pinned kubernetes_asyncio): an
/// explicit `--kubeconfig` value and the
/// `KUBECONFIG` environment variable both split on the OS path separator,
/// each entry expands a leading `~` to the user's home, an entry that does
/// not exist is skipped while any sibling exists, and when none exist the
/// first entry is kept so the read fails with the not-found refusal instead
/// of silently falling back to the default location. An explicit but empty
/// selection (`--kubeconfig=`, or only separators) is NOT the absent case:
/// it fails closed here rather than silently selecting the ambient default.
/// An empty `Ok` return means no source was selected at all (the caller
/// applies the default).
pub fn selection_paths(selection: Option<&std::ffi::OsStr>) -> Result<Vec<std::path::PathBuf>> {
    let raw: Vec<std::path::PathBuf> = match selection {
        Some(value) => {
            let paths: Vec<std::path::PathBuf> = std::env::split_paths(value)
                .filter(|path| !path.as_os_str().is_empty())
                .map(expand_home)
                .collect();
            anyhow::ensure!(
                !paths.is_empty(),
                "cannot read selected Kubernetes configuration: the selected configuration source is empty"
            );
            paths
        }
        None => std::env::var_os("KUBECONFIG")
            .map(|value| {
                std::env::split_paths(&value)
                    .filter(|path| !path.as_os_str().is_empty())
                    .map(expand_home)
                    .collect()
            })
            .unwrap_or_default(),
    };
    if raw.is_empty() {
        return Ok(raw);
    }
    let existing: Vec<std::path::PathBuf> =
        raw.iter().filter(|path| path.exists()).cloned().collect();
    if existing.is_empty() {
        // Keep the first entry so the read fails with the not-found refusal
        // instead of silently falling back to the default location.
        Ok(raw[..1].to_vec())
    } else {
        Ok(existing)
    }
}

/// Read and merge the selected kubeconfig sources. `paths` comes from
/// [`selection_paths`]; an empty slice selects the kube-rs default read
/// (`KUBECONFIG` env, then `~/.kube/config`) unchanged. Merging follows the
/// oracle (pinned kubernetes_asyncio):
/// named entries keep the first file's definition, while `current-context`
/// is overwritten by each file that sets it (last-wins) — kube-rs' own
/// `merge` retains the first, so it is corrected per document.
pub fn read_selected_merged(paths: &[std::path::PathBuf]) -> Result<Kubeconfig> {
    if paths.is_empty() {
        return Kubeconfig::read().map_err(|error| {
            anyhow::anyhow!(
                "cannot read selected Kubernetes configuration: {}",
                configuration_error(&error)
            )
        });
    }
    let mut merged = Kubeconfig::default();
    for path in paths {
        // One bounded, validated read per source: the typed document and the
        // current-context key presence come from the same decoded bytes
        // (no unbounded or second read).
        let (document, has_key) = super::credential::source::read_document(path)?;
        merged = super::credential::source::merge_document(merged, &document, has_key)?;
    }
    Ok(merged)
}

/// Read the invocation-selected local configuration without contacting a cluster.
pub(crate) fn selected_local() -> Result<(Kubeconfig, KubeConfigOptions)> {
    let selection = SELECTION.with(|selection| selection.borrow().clone());
    let config = read_selected_merged(&selection_paths(
        selection.path.as_deref().map(Path::as_os_str),
    )?)?;
    if selection
        .context
        .as_ref()
        .is_some_and(|name| !config.contexts.iter().any(|context| &context.name == name))
    {
        anyhow::bail!(
            "cannot load selected Kubernetes configuration/context: selected context does not exist"
        );
    }
    Ok((
        config,
        KubeConfigOptions {
            context: selection.context,
            ..Default::default()
        },
    ))
}

fn configuration_error(error: &KubeconfigError) -> &'static str {
    match error {
        KubeconfigError::ReadConfig(error, _) if error.kind() == std::io::ErrorKind::NotFound => {
            "configuration file not found"
        }
        KubeconfigError::ReadConfig(error, _)
            if error.kind() == std::io::ErrorKind::PermissionDenied =>
        {
            "configuration file permission denied"
        }
        KubeconfigError::ReadConfig(_, _) => "configuration file could not be read",
        KubeconfigError::Parse(_) | KubeconfigError::InvalidStructure(_) => {
            "malformed configuration YAML"
        }
        KubeconfigError::LoadContext(_) | KubeconfigError::CurrentContextNotSet => {
            "selected context not found or unset"
        }
        KubeconfigError::LoadClusterOfContext(_) | KubeconfigError::MissingClusterUrl => {
            "selected context has no usable cluster"
        }
        KubeconfigError::LoadCertificateAuthority(_)
        | KubeconfigError::LoadClientCertificate(_)
        | KubeconfigError::LoadClientKey(_)
        | KubeconfigError::ParseCertificates(_) => {
            "certificate or key material could not be loaded"
        }
        _ => "configuration or transport settings are invalid",
    }
}

fn selected_proxy_is_explicit(config: &Kubeconfig, options: &KubeConfigOptions) -> bool {
    let context_name = options.context.as_ref().or(config.current_context.as_ref());
    let context = config
        .contexts
        .iter()
        .find(|entry| Some(&entry.name) == context_name)
        .and_then(|entry| entry.context.as_ref());
    let cluster_name = options
        .cluster
        .as_ref()
        .or(context.map(|entry| &entry.cluster));
    config
        .clusters
        .iter()
        .find(|entry| Some(&entry.name) == cluster_name)
        .and_then(|entry| entry.cluster.as_ref())
        .and_then(|cluster| cluster.proxy_url.as_ref())
        .is_some_and(|proxy| !proxy.is_empty())
}

fn bypass_ambient_loopback_proxy(config: &mut Config, explicit_proxy: bool) {
    if explicit_proxy {
        return;
    }
    let Ok(url) = url::Url::parse(&config.cluster_url.to_string()) else {
        return;
    };
    let is_loopback = match url.host() {
        Some(url::Host::Domain(host)) => host
            .strip_suffix('.')
            .unwrap_or(host)
            .eq_ignore_ascii_case("localhost"),
        Some(url::Host::Ipv4(address)) => address.is_loopback(),
        Some(url::Host::Ipv6(address)) => {
            address.is_loopback()
                || address
                    .to_ipv4_mapped()
                    .is_some_and(|address| address.is_loopback())
        }
        None => false,
    };
    if is_loopback {
        config.proxy_url = None;
    }
}

async fn load_kubeconfig(
    config: Kubeconfig,
    options: &KubeConfigOptions,
) -> Result<(Config, bool), KubeconfigError> {
    // Inspect the same typed input the SDK consumes, before it merges ambient
    // HTTPS_PROXY into proxy_url and loses the authored/ambient distinction.
    let explicit_proxy = selected_proxy_is_explicit(&config, options);
    Ok((
        Config::from_custom_kubeconfig(config, options).await?,
        explicit_proxy,
    ))
}

/// Load exactly the given kubeconfig file (the standard kubeconfig when none
/// is given) and context while preserving authored proxy authority. An absent
/// context is refused by name before any configuration is loaded.
async fn load_explicit(path: Option<&Path>, context: Option<&str>) -> Result<Loaded, ResolveError> {
    let config = match path {
        Some(path) => Kubeconfig::read_from(path),
        None => Kubeconfig::read(),
    }
    .map_err(ResolveError::Read)?;
    if let Some(name) = context
        && !config.contexts.iter().any(|entry| entry.name == name)
    {
        // The same refusal kube-rs reports for an unknown context.
        return Err(ResolveError::ContextAbsent(KubeconfigError::LoadContext(
            name.to_owned(),
        )));
    }
    let options = KubeConfigOptions {
        context: context.map(str::to_owned),
        ..Default::default()
    };
    let (mut config, explicit_proxy) = load_kubeconfig(config, &options)
        .await
        .map_err(ResolveError::Load)?;
    bypass_ambient_loopback_proxy(&mut config, explicit_proxy);
    let provider = super::credential::process::Authority::capture(&config)
        .map_err(ResolveError::Local)?
        .map(Arc::new);
    Ok(Loaded {
        config,
        provider,
        source: None,
        notice_context: context.map(str::to_owned),
    })
}

/// One initial-load attempt: capture the selected files, resolve the
/// authority, and apply the oracle's load-time credential validation.
async fn load_selected_once(
    paths: &[std::path::PathBuf],
    selection: &Selection,
) -> Result<(Loaded, bool)> {
    let (raw, source) = ReloadSource::capture(paths.to_vec(), selection.context.as_deref())?;
    let options = KubeConfigOptions {
        context: selection.context.clone(),
        ..Default::default()
    };
    let (config, explicit_proxy) = load_kubeconfig(raw, &options).await.map_err(|error| {
        anyhow::anyhow!(
            "cannot load selected Kubernetes configuration/context: {}",
            configuration_error(&error)
        )
    })?;
    super::credential::process::validate_static_provider_credentials(&config.auth_info)?;
    Ok((
        Loaded {
            config,
            source: Some(Arc::new(source)),
            provider: None,
            notice_context: selection.context.clone(),
        },
        explicit_proxy,
    ))
}

/// Oracle `_load_kubeconfig`: on an interactive
/// terminal the initial load retries classified authentication rejections
/// forever, announcing the wait once and its resolution; non-authentication
/// failures and non-interactive runs fail immediately. Ctrl-C keeps the
/// process default (terminate), matching the oracle's `KeyboardInterrupt` —
/// no request has been sent and no benchmark resource exists yet.
async fn load_with_credential_wait(
    paths: &[std::path::PathBuf],
    selection: &Selection,
    wait: bool,
    policy: &credential_retry::Policy,
    notify: &(dyn Fn(&str) -> Result<()> + Sync),
) -> Result<(Loaded, bool)> {
    let mut announced = false;
    let mut delay = policy.initial;
    loop {
        match load_selected_once(paths, selection).await {
            Ok(loaded) => {
                if announced {
                    notify(&credential_retry::credentials_restored_notice(
                        selection.context.as_deref(),
                    ))?;
                }
                return Ok(loaded);
            }
            Err(error) => {
                if !wait
                    || !credential_retry::is_kubeconfig_authentication_error(&format!("{error:#}"))
                {
                    return Err(error);
                }
                if !announced {
                    announced = true;
                    notify(&credential_retry::credential_wait_notice(
                        selection.context.as_deref(),
                    ))?;
                }
                tokio::time::sleep(delay).await;
                delay = policy.next(delay);
            }
        }
    }
}

async fn selected_authority(selection: &Selection) -> Result<(Loaded, bool)> {
    let mut paths = selection_paths(selection.path.as_deref().map(Path::as_os_str))?;
    if paths.is_empty() {
        paths.push(
            home::home_dir()
                .context("Kubernetes configuration home is unavailable")?
                .join(".kube/config"),
        );
    }
    // Pinned oracle `interactive_credential_wait_enabled`.
    let wait = std::io::stdin().is_terminal() && std::io::stdout().is_terminal();
    let policy = credential_retry::Policy::load()?;
    let notify = |text: &str| {
        aiperf_core::terminal::output::emit_err(text)
            .context("credential recovery notice could not be written")
    };
    load_with_credential_wait(&paths, selection, wait, &policy, &notify).await
}

/// Chaos-test hook: when `KUBERNETES_SERVICE_HOST` points at an L4 proxy
/// rather than `kubernetes.default.svc`, verify the apiserver certificate
/// against this hostname while still dialing the proxy. The wire name is owned
/// by `aiperf_core::kubernetes_contracts::vocabulary::APISERVER_TLS_SERVER_NAME_OVERRIDE_ENV`.
///
/// Read `AIPERF_K8S_APISERVER_TLS_SERVER_NAME_OVERRIDE` for both in-cluster
/// policies (the CLI fallback and the operator's first attempt). Whitespace is
/// stripped and an empty value is absent, matching the oracle. A non-Unicode
/// value is treated as absent (no override) rather than failing the load.
fn apiserver_tls_server_name_override() -> Option<String> {
    aiperf_core::env::read_raw(APISERVER_TLS_SERVER_NAME_OVERRIDE_ENV)
        .ok()
        .flatten()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

/// `AIPERF_K8S_APISERVER_TLS_SERVER_NAME_OVERRIDE`.
///
/// @env type: string (DNS name)
/// @env default: null
/// @env description: Chaos-test hook, read when the Kubernetes client is built from the in-cluster service account: when `KUBERNETES_SERVICE_HOST` points at an L4 proxy rather than `kubernetes.default.svc`, the apiserver certificate is verified against this hostname while the proxy is still dialed, and a warning names the override. Surrounding whitespace is stripped and an empty or non-Unicode value is unset. A kubeconfig (selected or fallback) never sees it. Production must leave it unset.
pub const APISERVER_TLS_SERVER_NAME_OVERRIDE_ENV: &str =
    aiperf_core::kubernetes_contracts::vocabulary::APISERVER_TLS_SERVER_NAME_OVERRIDE_ENV;

/// Apply the chaos TLS server-name override to an in-cluster configuration.
/// The oracle applies it only after `load_incluster_config()` succeeds,
/// so a kubeconfig (selected or fallback) never sees it.
fn apply_apiserver_tls_server_name_override(config: &mut Config, server_name: Option<&str>) {
    let Some(server_name) = server_name else {
        return;
    };
    tracing::warn!(
        "verifying the apiserver certificate against {server_name} while dialing the configured \
         host ({APISERVER_TLS_SERVER_NAME_OVERRIDE_ENV})"
    );
    config.tls_server_name = Some(server_name.to_owned());
}

/// Resolve the invocation's pinned authority, or its selection under
/// [`KubeconfigPolicy::LocalThenInCluster`], before any transport buffering.
pub(super) async fn infer() -> Result<Loaded> {
    if let Some(loaded) = PINNED.with(|pinned| pinned.borrow().clone()) {
        return Ok(loaded);
    }
    let selection = SELECTION.with(|selection| selection.borrow().clone());
    resolve(
        selection.path.as_deref(),
        selection.context.as_deref(),
        KubeconfigPolicy::LocalThenInCluster,
    )
    .await
    .map_err(|error| match error {
        ResolveError::Local(error) => error,
        other => anyhow::Error::new(other),
    })
}

/// Resolve one Kubernetes client configuration under `policy`.
///
/// `path` and `context` are the caller's explicit selection; their meaning
/// per policy is documented on [`KubeconfigPolicy`]. Every policy removes an
/// ambient (not authored) proxy for a loopback API server. Every kubeconfig
/// policy captures its credential-process provider for bounded execution via
/// [`super::create_scoped_kubernetes_client`]. Only
/// [`KubeconfigPolicy::LocalThenInCluster`] captures a credential reload source;
/// explicit and operator clients never acquire ambient login/replay recovery.
pub async fn resolve(
    path: Option<&Path>,
    context: Option<&str>,
    policy: KubeconfigPolicy,
) -> Result<Loaded, ResolveError> {
    let is_selected = path.is_some() || context.is_some();
    match policy {
        KubeconfigPolicy::Explicit => load_explicit(path, context).await,
        KubeconfigPolicy::LocalThenInCluster => {
            let selection = Selection {
                path: path.map(Path::to_path_buf),
                context: context.map(str::to_owned),
            };
            local_then_in_cluster(&selection)
                .await
                .map_err(ResolveError::Local)
        }
        KubeconfigPolicy::InClusterFirst if is_selected => load_explicit(path, context).await,
        KubeconfigPolicy::InClusterFirst => match Config::incluster() {
            Ok(mut config) => {
                apply_apiserver_tls_server_name_override(
                    &mut config,
                    apiserver_tls_server_name_override().as_deref(),
                );
                Ok(Loaded::unmanaged(config))
            }
            Err(_) => load_explicit(None, None).await,
        },
        KubeconfigPolicy::InClusterOnly if is_selected => Err(ResolveError::SelectionRefused),
        KubeconfigPolicy::InClusterOnly => Config::incluster_dns()
            .map(Loaded::unmanaged)
            .map_err(ResolveError::InCluster),
    }
}

async fn local_then_in_cluster(selection: &Selection) -> Result<Loaded> {
    let explicit = selection.path.is_some() || selection.context.is_some();
    let local = selected_authority(selection).await;
    if explicit {
        let (mut loaded, explicit_proxy) = local?;
        bypass_ambient_loopback_proxy(&mut loaded.config, explicit_proxy);
        loaded.provider =
            super::credential::process::Authority::capture(&loaded.config)?.map(Arc::new);
        return Ok(loaded);
    }
    let (mut loaded, explicit_proxy) = match local {
        Ok(loaded) => loaded,
        // A parsed local selection cannot silently become an in-cluster user.
        Err(error) if error.is::<AuthorityChanged>() || error.is::<InvalidSelection>() => {
            return Err(error);
        }
        Err(local_error) => (
            Loaded::unmanaged({
                let mut config = Config::incluster().map_err(|cluster_error| {
                    anyhow::anyhow!(
                        "load Kubernetes configuration: local: {}; in-cluster: {}",
                        aiperf_core::model::exchange::redact::redact_error_detail(
                            &local_error.to_string()
                        ),
                        aiperf_core::model::exchange::redact::redact_error_detail(
                            &cluster_error.to_string()
                        )
                    )
                })?;
                apply_apiserver_tls_server_name_override(
                    &mut config,
                    apiserver_tls_server_name_override().as_deref(),
                );
                config
            }),
            false,
        ),
    };
    loaded.config.apply_debug_overrides();
    bypass_ambient_loopback_proxy(&mut loaded.config, explicit_proxy);
    loaded.provider = super::credential::process::Authority::capture(&loaded.config)?.map(Arc::new);
    Ok(loaded)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn oidc_document(expiration: i64) -> serde_json::Value {
        use base64::Engine as _;
        let encode = |value: &str| base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(value);
        let token = format!(
            "{}.{}.x",
            encode(r#"{"alg":"none"}"#),
            encode(&format!(r#"{{"exp":{expiration}}}"#))
        );
        json!({"apiVersion":"v1","kind":"Config","current-context":"fixture",
            "contexts":[{"name":"fixture","context":{"cluster":"cluster","user":"user","namespace":"bench"}}],
            "clusters":[{"name":"cluster","cluster":{"server":"http://127.0.0.1:1234"}}],
            "users":[{"name":"user","user":{"auth-provider":{"name":"oidc","config":{
                "id-token": token, "client-id":"fixture-client", "idp-issuer-url":"https://issuer.fixture"}}}}]})
    }

    fn fast_policy() -> credential_retry::Policy {
        credential_retry::Policy {
            initial: std::time::Duration::from_millis(5),
            maximum: std::time::Duration::from_millis(10),
            multiplier: 2.0,
        }
    }

    /// The #A proof: an expired-OIDC kubeconfig enters the initial-load wait
    /// (announcing with the selected context) and recovers after the user
    /// completes a login elsewhere, instead of proceeding to a doomed request.
    #[tokio::test(start_paused = true)]
    async fn initial_load_waits_for_a_classified_rejection_and_recovers() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config");
        std::fs::write(&path, oidc_document(1_000_000_000).to_string()).unwrap();
        let selection = Selection {
            path: None,
            context: Some("fixture".to_owned()),
        };
        let policy = fast_policy();
        let notices = std::sync::Mutex::new(Vec::new());
        let notify = |text: &str| {
            notices.lock().unwrap().push(text.to_owned());
            Ok(())
        };
        let fixer_path = path.clone();
        let fixer = tokio::spawn(async move {
            aiperf_core::clock::test_util::paused_clock::PausedClock::sleep_for(
                std::time::Duration::from_millis(60),
            )
            .await;
            std::fs::write(&fixer_path, oidc_document(4_102_444_800).to_string()).unwrap();
        });
        let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> =
            aiperf_core::clock::test_util::paused_clock::PausedClock::new();
        let (loaded, _) = aiperf_core::clock::timeout(
            &clock,
            10_000_000_000,
            load_with_credential_wait(
                std::slice::from_ref(&path),
                &selection,
                true,
                &policy,
                &notify,
            ),
        )
        .await
        .expect("the load wait must complete after the external login")
        .unwrap();
        fixer.await.unwrap();
        assert_eq!(loaded.notice_context.as_deref(), Some("fixture"));
        let notices = notices.lock().unwrap();
        assert_eq!(notices.len(), 2, "{notices:?}");
        assert!(notices[0].contains("Kubernetes credentials for fixture are not valid"));
        assert!(notices[1].contains("✓ Kubernetes credentials restored for fixture"));
    }

    #[tokio::test(start_paused = true)]
    async fn initial_load_fails_immediately_without_a_terminal_or_on_structural_errors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config");
        std::fs::write(&path, oidc_document(1_000_000_000).to_string()).unwrap();
        let selection = Selection {
            path: None,
            context: Some("fixture".to_owned()),
        };
        let policy = fast_policy();
        let notices = std::sync::Mutex::new(Vec::new());
        let notify = |text: &str| {
            notices.lock().unwrap().push(text.to_owned());
            Ok(())
        };
        let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> =
            aiperf_core::clock::test_util::paused_clock::PausedClock::new();
        // Without an interactive terminal the classified rejection is returned.
        let error = aiperf_core::clock::timeout(
            &clock,
            5_000_000_000,
            load_with_credential_wait(
                std::slice::from_ref(&path),
                &selection,
                false,
                &policy,
                &notify,
            ),
        )
        .await
        .expect("non-interactive load must not wait")
        .err()
        .unwrap();
        assert!(
            format!("{error:#}")
                .contains("No valid id-token, and cannot refresh without refresh-token")
        );
        assert!(notices.lock().unwrap().is_empty());
        // A missing selected file is structural: terminal even interactively.
        let missing = dir.path().join("removed");
        let error = aiperf_core::clock::timeout(
            &clock,
            5_000_000_000,
            load_with_credential_wait(
                std::slice::from_ref(&missing),
                &selection,
                true,
                &policy,
                &notify,
            ),
        )
        .await
        .expect("a structural load failure must not wait")
        .err()
        .unwrap();
        assert!(!credential_retry::is_kubeconfig_authentication_error(
            &format!("{error:#}")
        ));
        assert!(notices.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn pinned_authority_survives_selection_changes_and_restores_nested_scope() {
        let mut first = Config::new("http://127.0.0.1:1234".parse().unwrap());
        first.default_namespace = "first".to_owned();
        let mut second = Config::new("http://127.0.0.1:5678".parse().unwrap());
        second.default_namespace = "second".to_owned();
        let guard = pin(Loaded::unmanaged(first.clone()));
        let _selection = select(Some("/nonexistent"), Some("not-the-selected-context"));
        assert_eq!(pinned_namespace().as_deref(), Some("first"));
        assert_eq!(infer().await.unwrap().config.cluster_url, first.cluster_url);
        {
            let _nested = pin(Loaded::unmanaged(second.clone()));
            assert_eq!(pinned_namespace().as_deref(), Some("second"));
            assert_eq!(
                infer().await.unwrap().config.cluster_url,
                second.cluster_url
            );
        }
        assert_eq!(infer().await.unwrap().config.cluster_url, first.cluster_url);
        drop(guard);
        assert!(PINNED.with(|pinned| pinned.borrow().is_none()));
    }

    #[test]
    fn invocation_selection_is_nested_and_restored_without_environment_mutation() {
        let outer = select(Some("outer.yaml"), Some("outer"));
        {
            let _inner = select(Some("inner.yaml"), Some("inner"));
            SELECTION
                .with(|selection| assert_eq!(selection.borrow().context.as_deref(), Some("inner")));
        }
        SELECTION.with(|selection| {
            assert_eq!(
                selection.borrow().path.as_deref(),
                Some(Path::new("outer.yaml"))
            );
        });
        drop(outer);
        SELECTION.with(|selection| assert!(selection.borrow().path.is_none()));
    }

    #[test]
    fn only_ambient_loopback_proxies_are_removed() {
        for (host, bypass) in [
            ("localhost", true),
            ("LOCALHOST.", true),
            ("127.1", true),
            ("127.0.0.2", true),
            ("[::1]", true),
            ("[::ffff:127.0.0.1]", true),
            ("0.0.0.0", false),
            ("[::]", false),
            ("example.com", false),
            ("localhost.example.com", false),
            ("192.0.2.1", false),
        ] {
            for explicit in [false, true] {
                let mut config = Config::new(format!("http://{host}:1234").parse().unwrap());
                config.proxy_url = Some("http://proxy.example:4321".parse().unwrap());
                bypass_ambient_loopback_proxy(&mut config, explicit);
                assert_eq!(
                    config.proxy_url.is_none(),
                    bypass && !explicit,
                    "{host}, explicit={explicit}"
                );
            }
        }
    }

    #[test]
    fn proxy_provenance_follows_selected_context_and_cluster_override() {
        for proxy in [
            None,
            Some(""),
            Some(" "),
            Some("http://authored.example:8080"),
        ] {
            let config: Kubeconfig = serde_json::from_value(json!({
                "current-context":"direct",
                "contexts":[
                    {"name":"direct","context":{"cluster":"direct"}},
                    {"name":"proxied","context":{"cluster":"proxied"}}
                ],
                "clusters":[
                    {"name":"direct","cluster":{"server":"http://127.0.0.1"}},
                    {"name":"proxied","cluster":{"server":"http://127.0.0.1","proxy-url":proxy}}
                ]
            }))
            .unwrap();
            let explicit = proxy.is_some_and(|value| !value.is_empty());
            assert!(!selected_proxy_is_explicit(
                &config,
                &KubeConfigOptions::default()
            ));
            assert_eq!(
                selected_proxy_is_explicit(
                    &config,
                    &KubeConfigOptions {
                        context: Some("proxied".into()),
                        ..Default::default()
                    }
                ),
                explicit
            );
            assert_eq!(
                selected_proxy_is_explicit(
                    &config,
                    &KubeConfigOptions {
                        cluster: Some("proxied".into()),
                        ..Default::default()
                    }
                ),
                explicit
            );
        }
    }

    /// Serializes tests that mutate `AIPERF_K8S_APISERVER_TLS_SERVER_NAME_OVERRIDE`.
    static TLS_OVERRIDE_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Restores the previous override value on drop.
    struct TlsOverrideRestore {
        previous: Option<std::ffi::OsString>,
    }

    impl TlsOverrideRestore {
        fn set(value: Option<&str>) -> Self {
            let previous = std::env::var_os(APISERVER_TLS_SERVER_NAME_OVERRIDE_ENV);
            // SAFETY: the caller holds TLS_OVERRIDE_ENV_LOCK for this process-env mutation.
            unsafe {
                match value {
                    Some(value) => {
                        std::env::set_var(APISERVER_TLS_SERVER_NAME_OVERRIDE_ENV, value);
                    }
                    None => std::env::remove_var(APISERVER_TLS_SERVER_NAME_OVERRIDE_ENV),
                }
            }
            Self { previous }
        }
    }

    impl Drop for TlsOverrideRestore {
        fn drop(&mut self) {
            // SAFETY: the caller holds TLS_OVERRIDE_ENV_LOCK until this restoration completes.
            unsafe {
                match self.previous.take() {
                    Some(value) => {
                        std::env::set_var(APISERVER_TLS_SERVER_NAME_OVERRIDE_ENV, value);
                    }
                    None => std::env::remove_var(APISERVER_TLS_SERVER_NAME_OVERRIDE_ENV),
                }
            }
        }
    }

    /// The in-cluster branch reads the env override and applies it to the
    /// returned config. `Config::incluster()` needs a mounted service account
    /// (hardcoded `/var/run/secrets/...`), so this pins the same read -> apply
    /// chain against an equivalent base config.
    #[test]
    fn in_cluster_tls_server_name_override_reaches_config() {
        let _guard = TLS_OVERRIDE_ENV_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let _restore = TlsOverrideRestore::set(Some("  kubernetes.default.svc  "));
        let mut config = Config::new("https://10.0.0.1:443".parse().expect("cluster URL"));
        assert_eq!(config.tls_server_name, None);
        apply_apiserver_tls_server_name_override(
            &mut config,
            apiserver_tls_server_name_override().as_deref(),
        );
        assert_eq!(
            config.tls_server_name.as_deref(),
            Some("kubernetes.default.svc")
        );
    }

    /// An unset, empty, or whitespace-only override leaves the config untouched,
    /// matching the oracle's `if not server_name: return`.
    #[test]
    fn absent_or_empty_tls_server_name_override_leaves_config_untouched() {
        let _guard = TLS_OVERRIDE_ENV_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for value in [None, Some(""), Some("   ")] {
            let _restore = TlsOverrideRestore::set(value);
            let mut config = Config::new("https://10.0.0.1:443".parse().expect("cluster URL"));
            apply_apiserver_tls_server_name_override(
                &mut config,
                apiserver_tls_server_name_override().as_deref(),
            );
            assert_eq!(config.tls_server_name, None, "value {value:?}");
        }
    }

    /// Loopback contexts: `direct` (no authored proxy, current) and `proxied`
    /// (authored proxy-url); namespaces identify the selected context.
    fn local_then_in_cluster_kubeconfig(dir: &std::path::Path) -> String {
        let path = dir.join("config");
        std::fs::write(
            &path,
            r#"apiVersion: v1
kind: Config
current-context: direct
contexts:
- name: direct
  context: {cluster: direct, user: user, namespace: direct-ns}
- name: proxied
  context: {cluster: proxied, user: user, namespace: proxied-ns}
clusters:
- name: direct
  cluster: {server: "http://127.0.0.1:1"}
- name: proxied
  cluster: {server: "http://127.0.0.1:2", proxy-url: "http://authored.example:8080"}
users:
- name: user
  user: {token: fixture-token}
"#,
        )
        .expect("write kubeconfig fixture");
        path.to_str().expect("utf-8 path").to_owned()
    }

    fn infer_selected(path: Option<&str>, context: Option<&str>) -> Result<Loaded> {
        let _selection = select(path, context);
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("test runtime")
            .block_on(infer())
    }

    /// Local-then-in-cluster: an explicit selection that cannot load is the
    /// error; the service environment never turns it into an in-cluster user.
    #[test]
    fn explicit_selection_never_falls_back_in_cluster() {
        let dir = tempfile::tempdir().expect("tempdir");
        let missing = dir.path().join("missing");
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(explicit_selection_never_falls_back_in_cluster)
            ),
            &[
                ("KUBERNETES_SERVICE_HOST", Some("10.0.0.1")),
                ("KUBERNETES_SERVICE_PORT", Some("443")),
            ],
        ) {
            return;
        }
        for (path, context) in [
            (Some(missing.to_str().expect("utf-8 path")), None),
            (Some(missing.to_str().expect("utf-8 path")), Some("direct")),
        ] {
            let error = format!(
                "{:#}",
                infer_selected(path, context).err().expect("refused")
            );
            assert!(!error.contains("in-cluster"), "{error}");
        }
    }

    /// Local-then-in-cluster: an ambient selection whose local read fails
    /// tries in-cluster and reports both redacted failures.
    #[test]
    fn ambient_selection_reports_local_and_in_cluster_failures() {
        let dir = tempfile::tempdir().expect("tempdir");
        let missing = dir.path().join("missing");
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(ambient_selection_reports_local_and_in_cluster_failures)
            ),
            &[
                ("KUBECONFIG", Some(missing.to_str().expect("utf-8 path"))),
                ("KUBERNETES_SERVICE_HOST", None),
                ("KUBERNETES_SERVICE_PORT", None),
            ],
        ) {
            return;
        }
        let error = infer_selected(None, None)
            .err()
            .expect("refused")
            .to_string();
        assert!(
            error.starts_with("load Kubernetes configuration: local: "),
            "{error}"
        );
        assert!(error.contains("; in-cluster: "), "{error}");
    }

    /// Local-then-in-cluster: an ambient selection loads the current context,
    /// applies kube-rs debug overrides, removes only ambient loopback proxies
    /// and captures no credential provider for a static token.
    #[test]
    fn ambient_selection_applies_debug_overrides_and_bypasses_ambient_loopback_proxy() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = local_then_in_cluster_kubeconfig(dir.path());
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(
                    ambient_selection_applies_debug_overrides_and_bypasses_ambient_loopback_proxy
                )
            ),
            &[
                ("KUBECONFIG", Some(path.as_str())),
                ("HTTPS_PROXY", Some("http://ambient.example:3128")),
                ("https_proxy", None),
                ("KUBE_RS_DEBUG_OVERRIDE_URL", Some("http://localhost:9")),
            ],
        ) {
            return;
        }
        let loaded = infer_selected(None, None).expect("ambient load");
        assert_eq!(loaded.config.default_namespace, "direct-ns");
        assert_eq!(loaded.config.cluster_url.to_string(), "http://localhost:9/");
        assert!(loaded.config.proxy_url.is_none());
        assert!(loaded.provider.is_none());
        assert!(loaded.source.is_some());
    }

    /// Local-then-in-cluster: an explicit selection keeps an authored proxy,
    /// removes an ambient loopback proxy and applies no debug override.
    #[test]
    fn explicit_selection_keeps_authored_proxy_and_skips_debug_overrides() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = local_then_in_cluster_kubeconfig(dir.path());
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(explicit_selection_keeps_authored_proxy_and_skips_debug_overrides)
            ),
            &[
                ("KUBECONFIG", None),
                ("HTTPS_PROXY", Some("http://ambient.example:3128")),
                ("https_proxy", None),
                ("KUBE_RS_DEBUG_OVERRIDE_URL", Some("http://localhost:9")),
            ],
        ) {
            return;
        }
        let proxied = infer_selected(Some(&path), Some("proxied")).expect("explicit load");
        assert_eq!(proxied.config.default_namespace, "proxied-ns");
        assert_eq!(
            proxied.config.cluster_url.to_string(),
            "http://127.0.0.1:2/"
        );
        assert_eq!(
            proxied.config.proxy_url.map(|proxy| proxy.to_string()),
            Some("http://authored.example:8080/".to_owned())
        );
        let direct = infer_selected(Some(&path), Some("direct")).expect("explicit load");
        assert_eq!(direct.config.default_namespace, "direct-ns");
        assert!(direct.config.proxy_url.is_none());
        assert_eq!(direct.notice_context.as_deref(), Some("direct"));
    }

    fn resolve_now(
        path: Option<&Path>,
        context: Option<&str>,
        policy: KubeconfigPolicy,
    ) -> Result<Loaded, ResolveError> {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("test runtime")
            .block_on(resolve(path, context, policy))
    }

    /// Explicit: the given file and exact context only; an absent context is
    /// refused by name with kube-rs' wording, an unreadable source is a read
    /// refusal, and neither the service environment nor the standard
    /// kubeconfig is a fallback. Static credentials capture no process provider.
    #[test]
    fn explicit_policy_never_falls_back_and_sets_only_the_context_namespace() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = local_then_in_cluster_kubeconfig(dir.path());
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(explicit_policy_never_falls_back_and_sets_only_the_context_namespace)
            ),
            &[
                ("KUBECONFIG", Some(path.as_str())),
                ("KUBERNETES_SERVICE_HOST", Some("10.0.0.1")),
                ("KUBERNETES_SERVICE_PORT", Some("443")),
                ("KUBE_RS_DEBUG_OVERRIDE_URL", Some("http://localhost:9")),
            ],
        ) {
            return;
        }
        let loaded = resolve_now(None, Some("proxied"), KubeconfigPolicy::Explicit)
            .expect("standard kubeconfig");
        assert_eq!(loaded.config.default_namespace, "proxied-ns");
        assert_eq!(loaded.config.cluster_url.to_string(), "http://127.0.0.1:2/");
        assert!(loaded.provider.is_none() && loaded.source.is_none());
        let missing = dir.path().join("missing");
        assert!(matches!(
            resolve_now(Some(&missing), Some("direct"), KubeconfigPolicy::Explicit),
            Err(ResolveError::Read(_))
        ));
        let Err(error @ ResolveError::ContextAbsent(_)) = resolve_now(
            Some(Path::new(&path)),
            Some("absent"),
            KubeconfigPolicy::Explicit,
        ) else {
            panic!("an absent context must be refused by name");
        };
        assert_eq!(error.to_string(), "failed to load current context: absent");
    }

    #[test]
    fn explicit_and_operator_overrides_capture_providers_without_reload_authority() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("exec-config");
        std::fs::write(
            &path,
            json!({"apiVersion":"v1", "kind":"Config", "current-context":"fixture",
            "contexts":[{"name":"fixture", "context":{"cluster":"cluster", "user":"user"}}],
            "clusters":[{"name":"cluster", "cluster":{"server":"http://127.0.0.1:1"}}],
            "users":[{"name":"user", "user":{"exec":{
                "command":"aiperf-nonexistent-test-provider", "interactiveMode":"Never",
                "apiVersion":"client.authentication.k8s.io/v1"
            }}}]})
            .to_string(),
        )
        .expect("write provider fixture");
        for policy in [KubeconfigPolicy::Explicit, KubeconfigPolicy::InClusterFirst] {
            let loaded = resolve_now(Some(&path), Some("fixture"), policy).expect("capture only");
            assert!(loaded.provider.is_some());
            assert!(loaded.source.is_none(), "no ambient login/replay authority");
        }
    }

    /// In-cluster-only: a selection is refused and the standard kubeconfig is
    /// never read when the mounted service account is unavailable.
    #[test]
    fn in_cluster_only_policy_never_reads_a_kubeconfig() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = local_then_in_cluster_kubeconfig(dir.path());
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(in_cluster_only_policy_never_reads_a_kubeconfig)
            ),
            &[("KUBECONFIG", Some(path.as_str()))],
        ) {
            return;
        }
        assert!(matches!(
            resolve_now(
                Some(Path::new(&path)),
                None,
                KubeconfigPolicy::InClusterOnly
            ),
            Err(ResolveError::SelectionRefused)
        ));
        assert!(matches!(
            resolve_now(None, Some("direct"), KubeconfigPolicy::InClusterOnly),
            Err(ResolveError::SelectionRefused)
        ));
        if !Path::new("/var/run/secrets/kubernetes.io/serviceaccount/token").exists() {
            assert!(matches!(
                resolve_now(None, None, KubeconfigPolicy::InClusterOnly),
                Err(ResolveError::InCluster(_))
            ));
        }
    }

    /// In-cluster-first: without the in-cluster identity the standard
    /// kubeconfig's current context is the fallback; a selection skips the
    /// in-cluster attempt.
    #[test]
    fn in_cluster_first_policy_falls_back_to_the_standard_kubeconfig() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = local_then_in_cluster_kubeconfig(dir.path());
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(in_cluster_first_policy_falls_back_to_the_standard_kubeconfig)
            ),
            &[
                ("KUBECONFIG", Some(path.as_str())),
                ("KUBERNETES_SERVICE_HOST", None),
                ("KUBERNETES_SERVICE_PORT", None),
            ],
        ) {
            return;
        }
        let loaded = resolve_now(None, None, KubeconfigPolicy::InClusterFirst).expect("fallback");
        assert_eq!(loaded.config.default_namespace, "direct-ns");
        let loaded =
            resolve_now(None, Some("proxied"), KubeconfigPolicy::InClusterFirst).expect("override");
        assert_eq!(loaded.config.default_namespace, "proxied-ns");
        assert!(loaded.provider.is_none() && loaded.source.is_none());
    }
}
