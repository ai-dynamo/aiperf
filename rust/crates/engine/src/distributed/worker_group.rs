// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Worker-group-mode support for the multi-worker-group distributed runtime.
//!
//! A *worker group* is one `aiperf --worker-group` process (a local subprocess or a k8s
//! pod). It runs the ordinary online scheduled execution over its budget slice,
//! but with the `DistributedAutonomousIssuer` assigning dense global dispatch
//! ordinals from its `(worker_group_id, worker_group_count)` partition, and it ships its captured
//! records to the controller over the velo [`transport`](crate::distributed::transport)
//! seam instead of writing a report. The controller re-ingests every worker group's
//! records in global ordinal order for the single authoritative `aiperf-v2.json`.
//!
//! Worker group behaviour is injected through environment variables:
//! [`WORKER_GROUP_ID_ENV`](crate::distributed::partition::WORKER_GROUP_ID_ENV)
//! / [`WORKER_GROUP_COUNT_ENV`](crate::distributed::partition::WORKER_GROUP_COUNT_ENV) select the
//! issuer's partition, [`DISTRIBUTED_CONTROLLER_ADDR_ENV`] carries the controller's
//! bootstrap coordinate, and
//! [`WORKER_GROUP_PHASE_ORDINAL_BASES_ENV`](aiperf_core::model::distributed::WORKER_GROUP_PHASE_ORDINAL_BASES_ENV)
//! carries each phase's global ordinal base. The launcher sets them on the child; the
//! worker group fetches its sliced canonical run over velo (there is no stdin spec pipe).
//!
//! All Velo operations are marshalled to one process-lifetime reactor. Its listener,
//! subscriptions and credit tasks survive startup and execution runtime teardown;
//! terminal finalization explicitly shuts the host down after all artifact writes.

pub(super) mod host;
pub mod launcher;
pub mod live;

use std::sync::{Arc, OnceLock};

#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;

use crate::distributed::ModuloWorkerGroupPartition;
use crate::distributed::partition::WorkerGroupPartition;
use anyhow::{Context, Result, ensure};

use crate::distributed::artifact_shipping::{ArtifactBearer, ArtifactChannelClient};
use crate::distributed::transport::ArtifactChannelServerConfig;
use crate::distributed::transport::WorkerGroupTransportError;
use std::time::Duration;

static ARTIFACT_CHANNEL: OnceLock<ArtifactChannelClient> = OnceLock::new();
static WORKER_SHUTDOWN: OnceLock<aiperf_core::clock::cancellation::RunCancellation> =
    OnceLock::new();

/// Install process-signal shutdown before acquisition starts. This must remain
/// distinct from controller cancellation, which still ships partial results.
pub fn install_worker_group_shutdown(
    shutdown: aiperf_core::clock::cancellation::RunCancellation,
) -> Result<()> {
    WORKER_SHUTDOWN
        .set(shutdown)
        .map_err(|_| anyhow::anyhow!("worker group shutdown source is already installed"))
}

/// A process-signal shutdown interrupted transfer, not a failed exporter or I/O operation.
#[derive(Debug, thiserror::Error)]
#[error("worker group transfer interrupted by shutdown")]
pub(crate) struct WorkerGroupTransferInterrupted;

async fn worker_transfer_until_shutdown<T>(
    transfer: impl std::future::Future<Output = Result<T>>,
) -> Result<T> {
    if let Some(shutdown) = WORKER_SHUTDOWN.get() {
        transfer_until_signal(transfer, shutdown).await
    } else {
        transfer.await
    }
}

async fn transfer_until_signal<T>(
    transfer: impl std::future::Future<Output = Result<T>>,
    shutdown: &aiperf_core::clock::cancellation::RunCancellation,
) -> Result<T> {
    tokio::select! {
        biased;
        // A ready real I/O/export error outranks a simultaneously-ready signal.
        result = transfer => result,
        _ = shutdown.cancelled() => Err(WorkerGroupTransferInterrupted.into()),
    }
}

#[cfg(test)]
#[tokio::test]
async fn ready_transfer_failure_outranks_signal_interruption() {
    let shutdown = aiperf_core::clock::cancellation::RunCancellation::new();
    shutdown.cancel();
    let error = transfer_until_signal(
        async { Err::<(), _>(anyhow::anyhow!("real transfer failure")) },
        &shutdown,
    )
    .await
    .unwrap_err();
    assert_eq!(error.to_string(), "real transfer failure");
    assert!(
        error
            .downcast_ref::<WorkerGroupTransferInterrupted>()
            .is_none()
    );
    let interrupted = transfer_until_signal(std::future::pending::<Result<()>>(), &shutdown)
        .await
        .unwrap_err();
    assert!(
        interrupted
            .downcast_ref::<WorkerGroupTransferInterrupted>()
            .is_some()
    );
}

// Trusted terminal-gate tests observe the native control receiver's token, not
// a synthetic cancellation or a controller-side broadcast attempt.
#[cfg(debug_assertions)]
static TERMINAL_GATE_CANCELLATION: OnceLock<aiperf_core::clock::cancellation::RunCancellation> =
    OnceLock::new();
static CONTROL_PHASE_REVISIONS: OnceLock<
    std::sync::Arc<crate::distributed::worker_group::live::WorkerGroupControlDrain>,
> = OnceLock::new();

/// Persistent worker-group control receiver and the cancellation source shared with execution.
pub struct WorkerGroupControlReceiver {
    cancellation: aiperf_core::clock::cancellation::RunCancellation,
}

impl WorkerGroupControlReceiver {
    /// Clone the cancellation source to attach to the worker-group application.
    pub fn cancellation(&self) -> aiperf_core::clock::cancellation::RunCancellation {
        self.cancellation.clone()
    }
}

/// Install authenticated controller control-push handling on the process host.
pub fn start_worker_group_control_receiver(
    benchmark_id: String,
    cancellation: aiperf_core::clock::cancellation::RunCancellation,
) -> Result<WorkerGroupControlReceiver> {
    let host = worker_group_host()?;
    #[cfg(debug_assertions)]
    if aiperf_core::env::read_raw_os("AIPERF_E2E_FAULTS").as_deref()
        == Some(std::ffi::OsStr::new("1"))
        && aiperf_core::env::read_raw_os("AIPERF_E2E_WORKER_TERMINAL_GATE").is_some()
    {
        TERMINAL_GATE_CANCELLATION
            .set(cancellation.clone())
            .map_err(|_| anyhow::anyhow!("worker terminal gate cancellation already installed"))?;
    }
    let revisions = std::sync::Arc::new(
        crate::distributed::worker_group::live::WorkerGroupControlDrain::default(),
    );
    CONTROL_PHASE_REVISIONS
        .set(revisions.clone())
        .map_err(|_| anyhow::anyhow!("worker group control receiver already started"))?;
    let receiver_cancellation = cancellation.clone();
    host.blocking(move |session| {
        Box::pin(async move {
            let client = session.client()?;
            client.register_control_push_handler(
                benchmark_id.clone(),
                session.worker_group_id,
                receiver_cancellation,
                revisions,
            )?;
            client
                .advertise_control_receiver(&benchmark_id, session.worker_group_id)
                .await?;
            Ok(())
        })
    })?;
    Ok(WorkerGroupControlReceiver { cancellation })
}

/// Install this worker group's pinned-TLS artifact client once the controller returns its
/// public identity beside the Velo run reply.
pub(crate) fn install_artifact_channel(
    authority: String,
    server_config: ArtifactChannelServerConfig,
    bearer: ArtifactBearer,
) -> Result<()> {
    ARTIFACT_CHANNEL
        .set(ArtifactChannelClient::new(
            authority,
            server_config,
            bearer,
        )?)
        .map_err(|_| anyhow::anyhow!("artifact channel is already installed"))
}

/// Tokenizer-ready signal from the controller (cross-host velo path): authored
/// tokenizer name to the Hub repository id the controller resolved it to (not a
/// directory path; see `TokenizerReadyV1::bundles`).
/// Populated by [`await_tokenizer_ready`] after the authenticated frame arrives.
pub(crate) static VELO_TOKENIZER_BUNDLES: OnceLock<std::collections::BTreeMap<String, String>> =
    OnceLock::new();

/// Tokenizer-ready signal's `name_or_path` decisions (cross-host velo path):
/// authored tokenizer name to the repository id the controller resolved online,
/// or `None` when it resolved offline (see `TokenizerReadyV1::name_or_path`).
/// Populated beside [`VELO_TOKENIZER_BUNDLES`] by [`await_tokenizer_ready`].
pub(crate) static VELO_TOKENIZER_NAME_OR_PATH: OnceLock<
    std::collections::BTreeMap<String, Option<String>>,
> = OnceLock::new();

/// Landed directories of the tokenizer bundles the controller shipped to this
/// worker group over the authenticated artifact plane, keyed by authored
/// tokenizer name. Populated once by [`download_controller_tokenizer_bundles`]
/// after the tokenizer-ready signal; consumed by
/// [`shipped_tokenizer_directory`] so preparation loads the controller's exact
/// files instead of reaching the Hub.
static SHIPPED_TOKENIZER_DIRECTORIES: OnceLock<
    std::collections::BTreeMap<String, std::path::PathBuf>,
> = OnceLock::new();

/// The private landing root that owns every shipped tokenizer directory. Held
/// for the process lifetime: the directories must outlive the fetch that
/// created them, because preparation reads them much later in the run.
///
/// A static is never dropped: process teardown explicitly removes these bundles
/// after execution, including failures between acquisition and engine startup.
/// A failed or cancelled download keeps its owner local and drops it immediately.
static SHIPPED_TOKENIZER_LANDING: OnceLock<Arc<tempfile::TempDir>> = OnceLock::new();

/// The controller-shipped tokenizer directory for `name`, when this worker
/// group landed one.
///
/// `None` before the fetch completes, on a same-host worker group (whose
/// directories arrive through `AIPERF_RESOLVED_TOKENIZERS`), and on a run whose
/// controller registered no bundles.
pub(crate) fn shipped_tokenizer_directory(name: &str) -> Option<String> {
    let directory = SHIPPED_TOKENIZER_DIRECTORIES.get()?.get(name)?;
    match directory.to_str() {
        Some(directory) => Some(directory.to_owned()),
        None => {
            // A non-UTF-8 landing path would otherwise look like "the
            // controller shipped nothing" and silently fall back to the Hub on
            // exactly the host this feature exists for.
            tracing::warn!(
                tokenizer_name = %name,
                "the controller-shipped tokenizer directory is not valid UTF-8; the worker group \
                 will resolve the authored name against the Hub"
            );
            None
        }
    }
}

/// Remove the controller-shipped tokenizer bundles from the worker host.
///
/// Called at worker-group process teardown, after the engine has produced its
/// terminal result and every artifact write has landed: nothing reads the
/// landed directories after that point. Without this, a shared `/tmp` on a
/// SLURM allocation accumulates one bundle set per worker process, because the
/// process-lifetime landing owner is a `static` and a static is never dropped.
/// Idempotent and best-effort: a failure is logged, never fatal.
pub fn cleanup_shipped_tokenizer_bundles() {
    let Some(landing) = SHIPPED_TOKENIZER_LANDING.get() else {
        return;
    };
    match std::fs::remove_dir_all(landing.path()) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => tracing::warn!(
            landing = %landing.path().display(),
            error = %error,
            "failed to remove the controller-shipped tokenizer bundles"
        ),
    }
}

/// Fetch every tokenizer bundle the controller registered and land each under a
/// private worker-group directory.
///
/// A cross-host worker group cannot reach the Hub on an air-gapped or gated
/// network, so the controller serves the files it already resolved. This is a
/// no-op when this process has no authenticated artifact channel (the
/// single-process path, or a run whose controller started no artifact server)
/// or when the controller registered no bundles — each of those is logged with
/// the fallback it implies, because that fallback needs Hub reachability.
///
/// A fetch failure for a registered bundle is an error, not a fallback: unlike
/// the tokenizer-ready repository signal, a fallback here would resolve the
/// authored name against the Hub, so the worker would not be tokenizing with
/// the controller's files at all — and on the network this path exists for, it
/// would have no Hub to reach. Python's worker-pod downloader fails the pod on
/// the same condition.
///
/// The whole download is retried a bounded number of times with backoff, in
/// Python's worker-pod shape: a transient failure on one of several files must
/// not fail the pod. Every attempt shares one landing root, so a retry reuses
/// any bundle the failed attempt already completed (its `.ready` sentinel is
/// present) and only re-fetches the rest.
///
/// Each attempt carries a total deadline. The artifact client bounds DNS
/// recovery only — it has no deadline covering the TLS handshake, response
/// headers, or response-body completion — so a connection that stays open
/// without delivering the rest of a manifest or file would otherwise keep the
/// first attempt pending forever and the remaining attempts would never run.
/// This runs before the control receiver is installed; process shutdown can
/// still cancel the acquisition future, while this deadline bounds a silent peer. Dropping the attempt future on expiry
/// cancels the receive leg; its blocking writer retains staging ownership until
/// its last filesystem access, then removes it before a retry can publish it.
async fn download_controller_tokenizer_bundles() -> anyhow::Result<()> {
    const ATTEMPTS: u32 = 3;
    const INITIAL_BACKOFF: Duration = Duration::from_millis(500);
    // Total budget for one attempt: manifest plus every file of every bundle.
    const ATTEMPT_DEADLINE: Duration = Duration::from_secs(300);

    let Some(client) = installed_artifact_channel() else {
        tracing::debug!(
            "no authenticated artifact channel; controller tokenizer bundles are unavailable and \
             the worker group resolves its authored tokenizer names against the Hub"
        );
        return Ok(());
    };
    let landing = tempfile::Builder::new()
        .prefix("aiperf-worker-group-tokenizers-")
        .tempdir()
        .context("creating private worker group tokenizer landing")?;
    #[cfg(unix)]
    std::fs::set_permissions(landing.path(), std::fs::Permissions::from_mode(0o700))
        .context("securing private worker group tokenizer landing")?;
    let landing = Arc::new(landing);
    let mut backoff = INITIAL_BACKOFF;
    let mut attempt = 1;
    let directories = loop {
        let outcome = with_attempt_deadline(
            ATTEMPT_DEADLINE,
            land_controller_tokenizer_bundles_once(client, Arc::clone(&landing)),
        )
        .await;
        match outcome {
            Ok(Some(directories)) => break directories,
            // A definitive "the controller registered nothing": not transient,
            // so no retry.
            Ok(None) => return Ok(()),
            Err(error) if attempt >= ATTEMPTS => return Err(error),
            Err(error) => {
                tracing::warn!(
                    attempt,
                    attempts = ATTEMPTS,
                    error = %format!("{error:#}"),
                    "retrying the controller tokenizer bundle download"
                );
                tokio::time::sleep(backoff).await;
                backoff *= 2;
                attempt += 1;
            }
        }
    };
    tracing::debug!(
        tokenizer_count = directories.len(),
        "landed controller-shipped tokenizer bundles"
    );
    SHIPPED_TOKENIZER_LANDING
        .set(landing)
        .map_err(|_| anyhow::anyhow!("the tokenizer landing root is already installed"))?;
    SHIPPED_TOKENIZER_DIRECTORIES
        .set(directories)
        .map_err(|_| anyhow::anyhow!("the shipped tokenizer directories are already installed"))?;
    Ok(())
}

/// Run one download attempt under its total deadline.
///
/// The artifact client bounds DNS recovery only — it has no deadline covering
/// the TLS handshake, response headers, or response-body completion — so an
/// attempt that stalls must be bounded here or the retries never run. Dropping
/// the attempt future on expiry cancels the streaming writer; scoped staging
/// is reclaimed after the blocking writer's last access.
async fn with_attempt_deadline<T, F>(deadline: Duration, attempt: F) -> anyhow::Result<T>
where
    F: std::future::Future<Output = anyhow::Result<T>>,
{
    match tokio::time::timeout(deadline, attempt).await {
        Ok(outcome) => outcome,
        Err(_elapsed) => Err(anyhow::anyhow!(
            "controller tokenizer bundle download exceeded its {deadline:?} attempt deadline"
        )),
    }
}

/// One attempt at [`download_controller_tokenizer_bundles`]:
/// `Ok(None)` when the controller registered no bundles, otherwise the landed
/// name-to-directory map.
async fn land_controller_tokenizer_bundles_once(
    client: &'static ArtifactChannelClient,
    landing: Arc<tempfile::TempDir>,
) -> anyhow::Result<Option<std::collections::BTreeMap<String, std::path::PathBuf>>> {
    use anyhow::Context;

    let Some(manifest) =
        crate::distributed::artifact_shipping::fetch_tokenizer_bundle_manifest(client)
            .await
            .context("worker group fetching the controller tokenizer bundle manifest")?
    else {
        // The controller registered no bundles (a same-host run, a run with no
        // Hub tokenizer, or artifact shipping disabled). This is the pre-existing
        // path, and it needs Hub reachability on this host.
        tracing::info!(
            "controller registered no tokenizer bundles; the worker group resolves its authored \
             tokenizer names against the Hub"
        );
        return Ok(None);
    };
    if manifest.bundles.is_empty() {
        tracing::warn!(
            "controller served an empty tokenizer bundle manifest; the worker group resolves its \
             authored tokenizer names against the Hub"
        );
        return Ok(None);
    }
    let mut directories = std::collections::BTreeMap::new();
    for (name, files) in &manifest.bundles {
        let directory = crate::distributed::artifact_shipping::land_tokenizer_bundle(
            client,
            name,
            files,
            Arc::clone(&landing),
        )
        .await
        .with_context(|| format!("landing the controller-shipped tokenizer bundle {name:?}"))?;
        directories.insert(name.clone(), directory);
    }
    Ok(Some(directories))
}

/// The controller's `name_or_path` decision for `name` in a tokenizer-ready
/// signal: `Some(Some(repository))` when it resolved the Hub online,
/// `Some(None)` when it resolved offline and the directory loads under its own
/// path, and `None` when the signal carries no decision for `name` (including
/// every frame from a controller that predates the field). A repository that is
/// not a well-formed Hub id carries no decision rather than selecting a class
/// by an arbitrary string.
pub(crate) fn controller_name_or_path_decision(
    decisions: &std::collections::BTreeMap<String, Option<String>>,
    name: &str,
) -> Option<Option<String>> {
    match decisions.get(name)? {
        None => Some(None),
        Some(repository) if aiperf_core::tokenizers::is_hugging_face_repository_id(repository) => {
            Some(Some(repository.clone()))
        }
        Some(repository) => {
            tracing::warn!(
                tokenizer_name = %name,
                repository = %repository,
                "ignoring malformed controller tokenizer name_or_path"
            );
            None
        }
    }
}

/// The controller-resolved repository for `name` in a tokenizer-ready bundle
/// map. The frame is authenticated, but its value still names a Hub repository
/// and a cache path, so a malformed id is refused rather than fetched.
pub(crate) fn controller_bundle_repository(
    bundles: &std::collections::BTreeMap<String, String>,
    name: &str,
) -> Option<String> {
    let repository = bundles.get(name)?;
    if aiperf_core::tokenizers::is_hugging_face_repository_id(repository) {
        Some(repository.clone())
    } else {
        tracing::warn!(
            tokenizer_name = %name,
            repository = %repository,
            "ignoring malformed controller-resolved tokenizer repository"
        );
        None
    }
}

/// Await the controller's tokenizer-ready broadcast and report whether this is
/// a cross-host worker group.
///
/// Same-host worker groups read [`RESOLVED_TOKENIZERS_ENV`](aiperf_core::model::distributed::RESOLVED_TOKENIZERS_ENV)
/// and return immediately (`false`) — the env var delivers the resolved paths.
/// Cross-host worker groups await the velo handler with a bounded delivery grace
/// ([`TOKENIZER_READY_DELIVERY_GRACE`]),
/// populating [`VELO_TOKENIZER_BUNDLES`] on receipt, and return `true`. On
/// timeout, warn and return `true` — the caller falls back to direct Hub
/// download (the per-repo advisory lock still serializes concurrent downloads
/// within the host).
async fn await_tokenizer_ready(
    tokenizer_ready: tokio::sync::oneshot::Receiver<
        Result<crate::distributed::worker_group::live::TokenizerReadyV1, WorkerGroupTransportError>,
    >,
    worker_group_id: u32,
    timeout: Duration,
) -> bool {
    use aiperf_core::model::distributed::RESOLVED_TOKENIZERS_ENV;
    // Same-host: the env var already carries the resolved paths.
    if std::env::var(RESOLVED_TOKENIZERS_ENV).is_ok() {
        tracing::debug!(
            worker_group_id,
            "same-host: skipping tokenizer-ready await (resolved via env var)"
        );
        return false;
    }
    // Cross-host: wait for the authenticated controller frame.
    // Three Result layers: timeout → oneshot::Receiver → handler's Result<TokenizerReadyV1, ...>.
    // peel all three: Ok(Ok(Ok(msg))) → msg is TokenizerReadyV1.
    match tokio::time::timeout(timeout, tokenizer_ready).await {
        Ok(Ok(Ok(msg))) => {
            tracing::debug!(
                worker_group_id,
                tokenizer_count = msg.bundles.len(),
                "received tokenizer-ready signal from controller"
            );
            VELO_TOKENIZER_BUNDLES.set(msg.bundles).ok();
            VELO_TOKENIZER_NAME_OR_PATH.set(msg.name_or_path).ok();
        }
        Ok(Ok(Err(auth_err))) => {
            tracing::warn!(
                worker_group_id,
                %auth_err,
                "tokenizer-ready frame authentication failed; falling back to direct download"
            );
        }
        Ok(Err(_recv_err)) => {
            tracing::warn!(
                worker_group_id,
                "tokenizer-ready oneshot channel closed without a frame; falling back to direct download"
            );
        }
        Err(_elapsed) => {
            tracing::warn!(
                worker_group_id,
                timeout_ms = timeout.as_millis(),
                "tokenizer-ready signal timed out; falling back to direct download"
            );
        }
    }
    true
}

/// The process-local channel installed during authenticated registration.
pub(crate) fn installed_artifact_channel() -> Option<&'static ArtifactChannelClient> {
    ARTIFACT_CHANNEL.get()
}

/// Env var carrying the controller's bootstrap coordinate (`file:PATH` locally,
/// `tcp://HOST:PORT` in k8s) — where a worker group fetches the controller's `PeerInfo`.
/// The worker group id and count live in [`crate::distributed::partition`]'s env vars.
pub const DISTRIBUTED_CONTROLLER_ADDR_ENV: &str = "AIPERF_DISTRIBUTED_CONTROLLER_ADDR";

/// Acquire this process's private run material once before any network activity.
pub fn acquire_worker_group_bootstrap(worker_group_id: u32) -> Result<()> {
    let partition = ModuloWorkerGroupPartition::from_env()
        .context("worker group bootstrap has no valid partition environment")?;
    ensure!(
        partition.worker_group_id() == worker_group_id,
        "worker group bootstrap role differs from launcher partition"
    );
    crate::distributed::run_bootstrap::acquire_process_worker_bootstrap()?;
    Ok(())
}

/// Env var carrying the controller's artifact upload `host:port`. The
/// operator forwards user-provided `spec.podTemplate.env` entries into k8s pods
/// (or the local launcher sets it to the controller's bound server) so a worker
/// group knows where to POST its per-record artifact files. When absent, a worker
/// group on a `tcp://` (k8s) controller coordinate derives the host from that
/// coordinate and the port from [`DISTRIBUTED_ARTIFACT_PORT_ENV`].
pub const DISTRIBUTED_ARTIFACT_ADDR_ENV: &str = "AIPERF_DISTRIBUTED_ARTIFACT_ADDR";
/// Env var overriding the controller's artifact-server port when a worker group derives the
/// artifact `host:port` from its `tcp://HOST:PORT` velo coordinate. Without an
/// explicit port, authenticated admission supplies the actual bound port. The
/// controller derives this override when its bind is absent, so setting it alone
/// moves both the listener and the dial port.
pub const DISTRIBUTED_ARTIFACT_PORT_ENV: &str = "AIPERF_DISTRIBUTED_ARTIFACT_PORT";

/// Env toggle disabling cross-host HTTP artifact shipping. Default ON; set to
/// `0`/`false`/`off` to use worker-group-local or shared-filesystem writes.
pub const DISTRIBUTED_HTTP_ARTIFACT_SHIPPING_ENV: &str =
    "AIPERF_DISTRIBUTED_HTTP_ARTIFACT_SHIPPING";

/// Pre-admission discovery fallback; transfers use the authenticated bound port.
pub const DEFAULT_ARTIFACT_PORT: u16 = 9600;

/// Env selecting the per-record artifact transport: `http` (default) uses the
/// raw-hyper HTTP/1 + streaming-zstd plane on the artifact port; `velo` collapses
/// artifact shipping onto the shared distributed velo instance/endpoint (no second
/// port), streaming zstd chunks over velo's native backpressured stream primitive;
/// `rendezvous-pull` keeps the shared velo instance but
/// stages each file in the worker's pull engine for the controller to fetch by
/// explicit descriptor. Any unrecognized value keeps the default HTTP behavior
/// (fail-safe, additive).
pub const ARTIFACT_TRANSPORT_ENV: &str = "AIPERF_ARTIFACT_TRANSPORT";

/// Whether per-record artifact shipping should ride the velo plane — either flavor
/// ([`ARTIFACT_TRANSPORT_ENV`] == `velo` or `rendezvous-pull`). Default (unset /
/// `http` / anything else) is `false` — the existing HTTP plane — so this is
/// additive and non-regressing.
pub fn artifact_transport_is_velo() -> bool {
    std::env::var(ARTIFACT_TRANSPORT_ENV)
        .map(|value| {
            value.eq_ignore_ascii_case("velo") || value.eq_ignore_ascii_case("rendezvous-pull")
        })
        .unwrap_or(false)
}

/// Whether per-record artifact shipping rides the rendezvous-pull plane
/// ([`ARTIFACT_TRANSPORT_ENV`] == `rendezvous-pull`): the worker stages each file
/// for an exact-consumer controller pull instead of pushing bytes. Default off.
/// Honest bounds: each staged file is bounded by the engine's staged-bytes cap
/// (64 MiB default) — a larger artifact fails its ship, never partially writes;
/// a completed pull consumes the staged transfer (fetch-and-release), and the
/// staged-entry sweep is storage hygiene, not a serve-time access boundary.
pub fn artifact_transport_velo_pull() -> bool {
    std::env::var(ARTIFACT_TRANSPORT_ENV)
        .map(|value| value.eq_ignore_ascii_case("rendezvous-pull"))
        .unwrap_or(false)
}

/// **Test/dev-only force seam.** Env flag that makes a LOCAL (`--worker-groups N`, same-host)
/// run drive the cross-host HTTP artifact path over loopback instead of direct
/// shared-filesystem concatenation: the controller binds its artifact upload server on
/// `127.0.0.1:0`, injects that authority into each locally-launched worker group, and the
/// worker groups POST their per-record artifact files back over real TCP + streaming zstd —
/// exercising the exact production shipping/upload/concat code that k8s uses, but
/// without a second host. Set to `1`/`true`/`on`/`yes` to enable.
///
/// This lets same-host multi-process tests exercise HTTP+zstd shipping
/// (see the distributed HTTP-shipping end-to-end suite).
/// It is not a product mode; local `--worker-groups N` writes directly to
/// controller-local scratch when the flag is unset.
pub const DISTRIBUTED_ARTIFACT_HTTP_FORCE_ENV: &str = "AIPERF_DISTRIBUTED_ARTIFACT_HTTP_FORCE";

/// Whether the [test/dev HTTP-force seam](DISTRIBUTED_ARTIFACT_HTTP_FORCE_ENV) is enabled
/// (default OFF). When ON, the controller routes a same-host distributed run through the
/// real HTTP+zstd artifact-shipping path over loopback rather than the shared-FS
/// concat, so a same-host multi-process test drives the production shipping code.
pub fn artifact_http_force_enabled() -> bool {
    matches!(
        std::env::var(DISTRIBUTED_ARTIFACT_HTTP_FORCE_ENV)
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "on" | "yes"
    )
}

/// Whether cross-host HTTP artifact shipping is enabled ([`DISTRIBUTED_HTTP_ARTIFACT_SHIPPING_ENV`],
/// default ON). Shared by the controller (whether to start the upload server + run the
/// concat) and the worker group (whether to ship), so the two never disagree.
pub fn http_artifact_shipping_enabled() -> bool {
    !matches!(
        std::env::var(DISTRIBUTED_HTTP_ARTIFACT_SHIPPING_ENV)
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str(),
        "0" | "false" | "off" | "no"
    )
}

/// The controller's artifact upload `host:port` this worker group should POST to, or `None`
/// when HTTP shipping is off or this is a same-host launcher (which concatenates
/// the worker group's own local writes instead — no HTTP). Resolution order:
/// 1. shipping disabled → `None`;
/// 2. [`DISTRIBUTED_ARTIFACT_ADDR_ENV`] set (operator/launcher) → that authority;
/// 3. a `tcp://HOST:PORT` velo controller coordinate with a **routable** `HOST`
///    (k8s) → `HOST` + the [`DISTRIBUTED_ARTIFACT_PORT_ENV`] port (default
///    [`DEFAULT_ARTIFACT_PORT`], or the port named by the controller's
///    `AIPERF_CONTROLLER_ARTIFACT_BIND` when the worker spelling is absent,
///    unparseable or zero);
/// 4. otherwise (a `tcp://` **loopback** or `uds://` local coordinate) → `None`
///    (a co-located run concatenates the worker group's own local writes; no HTTP).
pub fn worker_group_artifact_authority() -> Option<String> {
    configured_artifact_authority(false)
}

// Bootstrap uses this only after a verified reply authorizes the channel. A
// source-only channel remains required even when per-record uploads are off.
fn configured_artifact_authority(verified_channel: bool) -> Option<String> {
    let explicit = std::env::var(DISTRIBUTED_ARTIFACT_ADDR_ENV).ok();
    let coordinate = std::env::var(DISTRIBUTED_CONTROLLER_ADDR_ENV).ok();
    let port = artifact_dial_port();
    if verified_channel {
        channel_authority_for(explicit.as_deref(), coordinate.as_deref(), port)
    } else {
        artifact_authority_for(
            http_artifact_shipping_enabled(),
            explicit.as_deref(),
            coordinate.as_deref(),
            port,
        )
    }
}

/// Only authenticated admission may replace the discovery fallback port.
/// Explicit worker ports/authorities can describe a NAT and keep precedence.
fn admitted_artifact_authority(listen_port: u16) -> Option<String> {
    let explicit = aiperf_core::env::read_raw(DISTRIBUTED_ARTIFACT_ADDR_ENV)
        .ok()
        .flatten();
    let coordinate = aiperf_core::env::read_raw(DISTRIBUTED_CONTROLLER_ADDR_ENV)
        .ok()
        .flatten();
    channel_authority_for(
        explicit.as_deref(),
        coordinate.as_deref(),
        artifact_dial_port().or(Some(listen_port)),
    )
}

/// The artifact port this worker group dials, when a deployment names one.
///
/// [`DISTRIBUTED_ARTIFACT_PORT_ENV`] is the worker-side spelling; the controller's
/// own [`CONTROLLER_ARTIFACT_BIND_ENV`](crate::distributed::controller::CONTROLLER_ARTIFACT_BIND_ENV)
/// names the same port from the other side. A deployment that moves the artifact
/// plane onto an explicit port by setting exactly one of them must still work, so
/// the bind override is read here when the worker's own spelling is absent,
/// unparseable or zero. A zero bind port also supplies no dialable port. The
/// supported launchers propagate the override to both roles (local children and
/// SLURM ranks inherit it; Kubernetes copies the shared pod template environment).
fn artifact_dial_port() -> Option<u16> {
    std::env::var(DISTRIBUTED_ARTIFACT_PORT_ENV)
        .ok()
        .and_then(|value| value.parse::<u16>().ok())
        .filter(|port| *port != 0)
        .or_else(|| {
            aiperf_core::env::read_raw(crate::distributed::controller::CONTROLLER_ARTIFACT_BIND_ENV)
                .ok()
                .flatten()
                .as_deref()
                .and_then(port_from_artifact_bind)
        })
}

/// The nonzero port of a `HOST:PORT` artifact bind value, or `None` when it names none.
///
/// Deliberately looser than the controller's `SocketAddr` parse: this only splits
/// off the trailing port, so it also accepts values the controller rejects (for
/// example `0.0.0.0:+9711`). Every value the controller accepts is a `HOST:PORT`
/// whose trailing port this yields identically, so the two sides agree on the
/// port of every bind the controller accepts.
fn port_from_artifact_bind(value: &str) -> Option<u16> {
    value
        .rsplit_once(':')?
        .1
        .parse::<u16>()
        .ok()
        .filter(|port| *port != 0)
}

/// Authority for the worker's registration bearer. Loopback workers always
/// derive one from the controller coordinate when no explicit/upload authority
/// exists; admission ignores the unused digest on an ordinary no-server run and
/// requires it only when the controller actually returns a channel.
fn registration_channel_authority(
    upload_authority: Option<String>,
    explicit_source: Option<&str>,
    coordinate: Option<&str>,
    port: Option<u16>,
) -> Option<String> {
    upload_authority
        .or_else(|| {
            explicit_source
                .filter(|value| !value.is_empty())
                .map(str::to_owned)
        })
        .or_else(|| {
            let coordinate = coordinate?;
            let address = coordinate.strip_prefix("tcp://")?;
            if coordinate_address_is_loopback(address) {
                channel_authority_for(None, Some(coordinate), port)
            } else {
                None
            }
        })
}

/// Validate a loopback worker's own authority once admission reveals that the
/// controller requires an authenticated channel. The controller cannot preflight
/// the environment of independently launched workers, and its own optional
/// authority setting must not reject a correctly configured worker-only setup.
fn validate_loopback_channel_registration(
    has_artifact_channel: bool,
    channel_authority: Option<&str>,
    coordinate: Option<&str>,
) -> Result<()> {
    let is_loopback = coordinate
        .and_then(|coordinate| coordinate.strip_prefix("tcp://"))
        .is_some_and(coordinate_address_is_loopback);
    ensure!(
        !has_artifact_channel
            || !is_loopback
            || channel_authority.is_some_and(|value| !value.trim().is_empty()),
        "loopback_source_channel_address_required: a loopback worker admitted to an \
         authenticated artifact/source server requires AIPERF_DISTRIBUTED_ARTIFACT_ADDR; set an \
         authority that reaches AIPERF_CONTROLLER_ARTIFACT_BIND, using a matching IPv6 bind for \
         an IPv6 authority"
    );
    Ok(())
}

fn channel_authority_for(
    explicit: Option<&str>,
    coordinate: Option<&str>,
    port: Option<u16>,
) -> Option<String> {
    if let Some(authority) = explicit.filter(|authority| !authority.is_empty()) {
        return Some(authority.to_owned());
    }
    let address = coordinate?.strip_prefix("tcp://")?;
    let host = address.rsplit_once(':').map_or(address, |(host, _)| host);
    Some(format!("{host}:{}", port.unwrap_or(DEFAULT_ARTIFACT_PORT)))
}

/// Whether one host spelling names this machine's loopback interface.
///
/// The single owner of the co-location decision on both sides of the distributed
/// boundary: the controller uses it to decide whether to bind the artifact server
/// and expect uploads, and each worker group uses it to decide whether to resolve
/// an artifact authority at all. They must agree, or the controller waits out its
/// upload barrier for transfers no worker group will ever start.
///
/// A bracketed IPv6 literal is accepted: the hub locator renders
/// `tcp://[::1]:PORT` for an IPv6 controller host, and splitting that on the last
/// `:` yields `[::1]`, which is not an `IpAddr`. Comparing that text directly
/// against `localhost` classified every IPv6 loopback coordinate as remote.
pub(crate) fn host_is_loopback(host: &str) -> bool {
    let host = host
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .unwrap_or(host);
    host.parse::<std::net::IpAddr>()
        .map(|ip| ip.is_loopback())
        .unwrap_or_else(|_| host.eq_ignore_ascii_case("localhost"))
}

/// Whether a `tcp://` coordinate's `HOST:PORT` names this machine's loopback.
///
/// The whole address is parsed as a [`SocketAddr`](std::net::SocketAddr) first,
/// so a numeric IPv4 host and a bracketed IPv6 literal are both classified by
/// the address family itself. Only when that parse fails is the host compared
/// against `localhost` — the one loopback spelling no socket parser accepts, and
/// the one the earlier split-then-`IpAddr`-parse shape misclassified. Callers
/// must pass the whole `HOST:PORT`; [`host_is_loopback`] is the bare-host form.
///
/// An IPv4-mapped IPv6 literal (`[::ffff:127.0.0.1]:PORT`) is remote:
/// `Ipv6Addr::is_loopback` is true only for `::1`. All four predicates therefore
/// agree on that verdict; no supported launcher emits a mapped literal anyway
/// (`tcp_coordinate` brackets whatever host the topology resolved, and a SLURM
/// nodelist or k8s DNS name never produces one).
pub(crate) fn coordinate_address_is_loopback(address: &str) -> bool {
    if let Ok(socket) = address.parse::<std::net::SocketAddr>() {
        return socket.ip().is_loopback();
    }
    host_is_loopback(address.rsplit_once(':').map_or(address, |(host, _)| host))
}

fn artifact_authority_for(
    is_http_shipping_enabled: bool,
    explicit: Option<&str>,
    coordinate: Option<&str>,
    port: Option<u16>,
) -> Option<String> {
    if !is_http_shipping_enabled {
        return None;
    }
    if let Some(addr) = explicit.filter(|addr| !addr.is_empty()) {
        return Some(addr.to_owned());
    }
    let coordinate = coordinate?;
    let host_port = coordinate.strip_prefix("tcp://")?;
    // The velo coordinate host, with the artifact-server port (the velo port is a
    // different service).
    let host = host_port
        .rsplit_once(':')
        .map_or(host_port, |(host, _)| host);
    // A loopback coordinate is a co-located (local) run — the controller runs no
    // HTTP upload server there because worker groups use shared-filesystem writes,
    // so unless an explicit `DISTRIBUTED_ARTIFACT_ADDR_ENV` forced it above, ship nothing.
    if coordinate_address_is_loopback(host_port) {
        return None;
    }
    let port = port.unwrap_or(DEFAULT_ARTIFACT_PORT);
    Some(format!("{host}:{port}"))
}

/// Ship this worker group's per-record artifact files (+ `inputs.json`) to the controller's
/// HTTP upload server with streaming zstd, when shipping
/// is enabled and an artifact authority is resolvable ([`worker_group_artifact_authority`]).
/// A no-op on the same-host launcher, which concatenates the worker group's own writes, or
/// when shipping is disabled.
///
/// Called at worker group finalize AFTER the worker group has written its artifacts to its own
/// `artifact_dir`, before process exit. Blocking by design (off the hot path); the
/// async HTTP work runs on a dedicated thread and runtime so it never touches the
/// caller's execute runtime. The controller waits for every worker group's `/done` marker
/// (posted last by `crate::distributed::artifact_shipping::ship_worker_group_artifacts`)
/// before running its concat, so this must complete before the process exits.
pub fn ship_http_artifacts_if_enabled(
    worker_group_dir: &std::path::Path,
    artifacts: &aiperf_core::protocol::protocol_dto::ArtifactSpec,
    additional_relatives: &[std::path::PathBuf],
) -> Result<()> {
    let Some(partition) = ModuloWorkerGroupPartition::from_env() else {
        return Ok(()); // not a worker group (single-process path)
    };
    let Some(_authority) = worker_group_artifact_authority() else {
        return Ok(()); // same-host or shipping disabled
    };
    let client = installed_artifact_channel()
        .context("worker group has artifact authority but no authenticated artifact channel")?;
    let relatives = crate::distributed::artifact_shipping::shippable_relatives_with_additional(
        artifacts,
        additional_relatives,
    )?;
    if relatives.is_empty() {
        return Ok(()); // metrics-only run with no files to ship
    }
    let worker_group_id = partition.worker_group_id();
    let worker_group_dir = worker_group_dir.to_path_buf();
    std::thread::Builder::new()
        .name("aiperf-wg-artifact-http".to_owned())
        .spawn(move || -> Result<()> {
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()?;
            runtime.block_on(worker_transfer_until_shutdown(
                crate::distributed::artifact_shipping::ship_worker_group_artifacts(
                    client,
                    worker_group_id,
                    &worker_group_dir,
                    &relatives,
                ),
            ))
        })
        .context("spawning worker group artifact-shipping thread")?
        .join()
        .map_err(|_| anyhow::anyhow!("worker group artifact-shipping thread panicked"))?
}

/// Ship this worker group's per-record artifact files (+ `inputs.json`) to the controller
/// over the **velo** streaming plane (the shared distributed velo endpoint), when
/// shipping is enabled and this process is a worker group. Unlike the HTTP path this needs
/// no separate artifact host/port: it dials the controller's velo coordinate
/// ([`DISTRIBUTED_CONTROLLER_ADDR_ENV`]) — the exact same endpoint the control plane already
/// uses — and streams zstd chunks over
/// velo's native backpressured stream primitive (bounded memory).
///
/// Runs on a dedicated thread + runtime (off the caller's execute runtime), mirroring
/// [`ship_http_artifacts_if_enabled`]. A no-op when not a worker group, when shipping is
/// disabled, or when no controller coordinate is set.
pub async fn ship_velo_artifacts_if_enabled(
    worker_group_dir: &std::path::Path,
    artifacts: &aiperf_core::protocol::protocol_dto::ArtifactSpec,
    additional_relatives: &[std::path::PathBuf],
) -> Result<()> {
    let Some(partition) = ModuloWorkerGroupPartition::from_env() else {
        return Ok(()); // not a worker group (single-process path)
    };
    if !http_artifact_shipping_enabled() {
        return Ok(()); // shipping disabled
    }
    let coordinate = controller_artifact_coordinate();
    let Some(coordinate) = coordinate else {
        return Ok(()); // no controller coordinate — nothing to ship to
    };
    let local_receiver = artifact_http_force_enabled()
        || installed_artifact_channel()
            .is_some_and(ArtifactChannelClient::record_receiver_expected);
    if !velo_transfer_required(&coordinate, local_receiver) {
        return Ok(());
    }
    let relatives = crate::distributed::artifact_velo::shippable_relatives_velo(
        artifacts,
        additional_relatives,
    )?;
    if relatives.is_empty() {
        return Ok(()); // metrics-only run with no files to ship
    }
    let worker_group_id = partition.worker_group_id();
    tracing::debug!(
        target: "aiperf_distributed_artifact",
        worker_group_id,
        coordinate = %coordinate,
        files = relatives.len(),
        "velo artifact shipping starting"
    );
    let worker_group_dir = worker_group_dir.to_path_buf();
    worker_group_host()?.run(move |session| {
        Box::pin(async move {
            if artifact_transport_velo_pull() {
                let Some(pull_engine) = session.pull_engine.as_ref() else {
                    anyhow::bail!(
                        "rendezvous-pull artifact transport selected but this worker group has no pull engine"
                    );
                };
                return crate::distributed::artifact_velo::ship_worker_group_artifacts_pull(
                    &session.velo,
                    session.controller.peer(),
                    worker_group_id,
                    &session.guard,
                    pull_engine,
                    &worker_group_dir,
                    &relatives,
                )
                .await;
            }
            crate::distributed::artifact_velo::ship_worker_group_artifacts_velo(
                &session.velo,
                session.controller.peer(),
                worker_group_id,
                &session.guard,
                &worker_group_dir,
                &relatives,
            )
            .await
        })
    })
    .await
}

fn velo_transfer_required(coordinate: &str, local_receiver: bool) -> bool {
    let is_loopback = coordinate
        .strip_prefix("tcp://")
        .map(coordinate_address_is_loopback)
        .unwrap_or(true);
    !is_loopback || local_receiver
}

fn controller_artifact_coordinate() -> Option<String> {
    std::env::var(DISTRIBUTED_CONTROLLER_ADDR_ENV)
        .ok()
        .filter(|value| !value.is_empty())
}

/// Whether this exact worker/artifact set uploads before report release.
/// Shared-filesystem writes, empty artifact sets, and disabled shipping have no
/// controller upload barrier and therefore no added OTLP release allowance.
pub(crate) fn has_artifact_upload_barrier(
    artifacts: &aiperf_core::protocol::protocol_dto::ArtifactSpec,
    additional_relatives: &[std::path::PathBuf],
) -> Result<bool> {
    if ModuloWorkerGroupPartition::from_env().is_none() || !http_artifact_shipping_enabled() {
        return Ok(false);
    }
    if artifact_transport_is_velo() {
        if crate::distributed::artifact_velo::shippable_relatives_velo(
            artifacts,
            additional_relatives,
        )?
        .is_empty()
        {
            return Ok(false);
        }
        let Some(coordinate) = controller_artifact_coordinate() else {
            return Ok(false);
        };
        let local_receiver = artifact_http_force_enabled()
            || installed_artifact_channel()
                .is_some_and(ArtifactChannelClient::record_receiver_expected);
        return Ok(velo_transfer_required(&coordinate, local_receiver));
    }
    if crate::distributed::artifact_shipping::shippable_relatives_with_additional(
        artifacts,
        additional_relatives,
    )?
    .is_empty()
    {
        return Ok(false);
    }
    Ok(worker_group_artifact_authority().is_some())
}

/// Ship this worker group's per-record artifacts over the configured transport
/// ([`ARTIFACT_TRANSPORT_ENV`]): velo when selected, else the default HTTP plane.
/// The single dispatch point the execute finalize tail calls, so the transport
/// choice lives in one place.
pub async fn ship_artifacts_if_enabled(
    worker_group_dir: &std::path::Path,
    artifacts: &aiperf_core::protocol::protocol_dto::ArtifactSpec,
    additional_relatives: &[std::path::PathBuf],
) -> Result<()> {
    if !has_artifact_upload_barrier(artifacts, additional_relatives)? {
        return Ok(());
    }
    #[cfg(debug_assertions)]
    if let Some(partition) = ModuloWorkerGroupPartition::from_env()
        && partition.worker_group_count() > 1
        && std::env::var("AIPERF_TEST_OTEL_UPLOAD_DELAY_GROUP")
            .ok()
            .and_then(|value| value.parse::<u32>().ok())
            == Some(partition.worker_group_id())
    {
        tracing::warn!(
            worker_group_id = partition.worker_group_id(),
            "trusted-test artifact upload delay exceeds the native OTLP drain budget"
        );
        std::thread::sleep(Duration::from_secs(31));
    }
    if artifact_transport_is_velo() {
        worker_transfer_until_shutdown(ship_velo_artifacts_if_enabled(
            worker_group_dir,
            artifacts,
            additional_relatives,
        ))
        .await?;
    } else {
        ship_http_artifacts_if_enabled(worker_group_dir, artifacts, additional_relatives)?;
    }
    Ok(())
}

/// Preserve the opt-in post-terminal writer/fault boundary independently of uploads.
pub(crate) fn wait_for_terminal_write_test_gate(worker_group_dir: &std::path::Path) -> Result<()> {
    if std::env::var_os("AIPERF_E2E_FAULTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
        return Ok(());
    }
    let Some(gate) = std::env::var_os("AIPERF_E2E_WORKER_TERMINAL_GATE") else {
        return Ok(());
    };
    let Some(partition) = ModuloWorkerGroupPartition::from_env() else {
        return Ok(());
    };
    let gate = std::path::PathBuf::from(gate);
    let ready = gate.join(format!("ready-{}", partition.worker_group_id()));
    let pending = gate.join(format!("ready-{}.tmp", partition.worker_group_id()));
    std::fs::write(&pending, worker_group_dir.as_os_str().as_encoded_bytes())?;
    std::fs::rename(pending, ready)?;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while !gate.join("release").is_file() {
        #[cfg(debug_assertions)]
        if TERMINAL_GATE_CANCELLATION
            .get()
            .is_some_and(|cancellation| cancellation.is_cancelled())
        {
            // This gate precedes the coordinator's immutable cancellation
            // snapshot. Releasing only after observing this marker exercises
            // the real cancellation-superseded terminal result (exit 130).
            let cancelled = gate.join(format!("cancelled-{}", partition.worker_group_id()));
            if !cancelled.is_file() {
                std::fs::write(cancelled, b"cancelled")?;
            }
        }
        anyhow::ensure!(
            std::time::Instant::now() < deadline,
            "terminal write test gate timed out"
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    std::fs::write(worker_group_dir.join("terminal-gate-write"), b"released")?;
    #[cfg(debug_assertions)]
    if aiperf_core::env::read_raw_os("AIPERF_E2E_FAIL_AFTER_TERMINAL_WRITE_ID")
        .and_then(|value| value.into_string().ok())
        .and_then(|value| value.parse::<u32>().ok())
        == Some(partition.worker_group_id())
    {
        // Prove that a real worker failure after its terminal partition and
        // artifact writes cannot be hidden by the earlier successful shipment.
        std::fs::write(
            gate.join(format!("failed-{}", partition.worker_group_id())),
            b"failed",
        )?;
        anyhow::bail!(
            "injected post-partition worker failure after terminal artifact writes for worker group {}",
            partition.worker_group_id()
        );
    }
    Ok(())
}

/// Overall bound on the process-terminal finalize signal (connect + send).
/// A controller that already tore down cannot be signalled; the bound keeps a
/// dead controller from delaying this worker group's own exit.
const WORKER_GROUP_FINALIZE_SEND_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// How long a finalized worker group keeps its Velo host up for the controller's
/// terminal seal.
///
/// The controller seals only after its report and export tail and its
/// finalization barrier (`AIPERF_DISTRIBUTED_FINALIZE_TIMEOUT_SECS`, 30s by
/// default), so this bound has to clear that tail rather than race it. Reusing
/// the 10s send bound would let the hold expire first on a slow tail: the
/// group would stop its host, and the controller's terminal push would then dial
/// a dead listener — the refused connection this hold exists to prevent.
///
/// A controller that has already gone is not released by this bound either: the
/// phaser subscription's silence recovery must first exhaust its own retries
/// (six 10s pulls with 500ms ticks, about 63s), and only then does the progress
/// pump close. This bound is a last resort for a controller that stays
/// connected but never seals; it does not make a dead controller's release
/// immediate, and a live controller whose tail exceeds it can still outlive
/// the hold.
const WORKER_GROUP_SEAL_HOLD_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(300);

/// Delivery grace for the controller's tokenizer-ready broadcast.
///
/// Both the broadcast and the START release that follows it ride the
/// messenger's lane 0, and velo orders per `(target, lane)`, so a worker on
/// the live-push path that has observed START has already been delivered the
/// frame. The budget therefore covers only local handoff of an already-arrived
/// frame, which is milliseconds — the specific value below is a generous
/// margin over that, not a derived bound.
///
/// It must be revisited if EITHER premise moves: if either send leaves lane 0,
/// or if the broadcast no longer strictly precedes the START release. Ordering
/// alone does not save a short grace if START is enqueued first. See
/// [`await_tokenizer_ready`] for why it must stay short.
const TOKENIZER_READY_DELIVERY_GRACE: std::time::Duration = std::time::Duration::from_secs(10);

/// Whether this worker group must keep its Velo host open after delivering the
/// `finalized` frame, waiting for the controller's terminal phaser seal.
///
/// Both premises are required. A frame the controller never received cannot be
/// ordered against its teardown, so there is nothing to hold for. And a run that
/// FAILED (exit 1) must not hold, whether it failed before writing its terminal
/// report or after it, on a post-run outcome gate such as
/// `insufficient_profile_metric_coverage`: see [`signal_worker_group_finalized`]
/// for why. A successful run (0) and a cancellation-superseded one (130) both
/// hold, so the controller's terminal phaser broadcast — the last
/// controller-to-worker traffic of every run — still lands on a live listener
/// instead of dialling a stopped port and logging a spurious refused connection.
fn holds_for_seal(frame_delivered: bool, exit_code: i32) -> bool {
    frame_delivered && finalization_exit_is_success_or_cancelled(exit_code)
}

/// Authenticated final-only redemption completed without starting benchmark execution.
/// The CLI exits without emitting a native finalization frame for the predecessor.
#[derive(Debug, thiserror::Error)]
#[error("finalization-only recovery completed")]
pub struct FinalizationOnlyRecoveryComplete;

/// Whether a worker group's terminal exit code is not a worker failure: `0` is
/// success and `130` is a cancellation-superseded run (an operator cancellation
/// or the controller's failure-funnel broadcast, both reported by the engine as
/// its cancelled outcome). The controller's finalization verdict and the
/// worker's seal hold share this one classification.
pub(crate) const fn finalization_exit_is_success_or_cancelled(exit_code: i32) -> bool {
    matches!(exit_code, 0 | 130)
}

/// Signal this worker group's process-terminal completion to the controller over
/// velo: every write this process will ever make into its run-scoped artifact dir
/// precedes this frame. A controller whose private scratch hosts co-located
/// worker-group artifact dirs awaits one signal per launched worker group before
/// that scratch may be released, so this frame is what orders a co-located worker
/// group's terminal report/exporter/results-marker writes before the controller's
/// teardown.
///
/// Best-effort by contract: the caller is the process exit path, the run's own
/// terminal status is already decided, and a controller that tore down early
/// (its run failed before this worker group shipped a partition) makes the
/// signal undeliverable. Failures are returned for the caller to log, never to
/// fail the run over.
///
/// `exit_code` is authenticated into the finalization frame so the controller
/// cannot mistake a failed report/export tail for successful completion. It also
/// selects whether this process then holds its Velo host open for the controller's
/// terminal phaser seal ([`holds_for_seal`] owns the rule).
/// That hold keeps the controller's last pushes landing on a live listener
/// instead of dialling a stopped port. A successful run (0) and a
/// cancellation-superseded one (130) hold. A FAILED run (1) sends the frame and
/// exits at once. A caught internal panic sends the failure frame with exit 70
/// and does not hold; earlier startup failures still bypass this frame.
///
/// A failed run must not linger, whether it failed before writing its terminal
/// report (a preparation or admission refusal) or after it (a post-run outcome
/// gate or exporter). A local controller watches child exits during startup and
/// partition collection; after collection, this frame's authenticated `exit_code`
/// carries the terminal verdict on every launcher, including Kubernetes and
/// SLURM where no child exit status exists. The accepted cost of exiting at once
/// is that the controller's terminal push may dial this stopped listener and log
/// a refused connection: the failure outcome is already recorded and cannot be
/// hidden by that later broadcast.
///
/// A launcher with no child handle (a Kubernetes pod, a SLURM rank) gives the
/// controller no exit status, so the controller detects that same failure from
/// the delivered frame instead: a group that finalizes before the content-server
/// publication gate is released, while another group is still waiting at it, can
/// never report Ready, and the controller fails the run rather than waiting for
/// it. That is why a failed group still sends this frame even though it does not
/// hold.
///
/// A no-op when this process is not a worker group (single-process path). Runs
/// on a dedicated thread + runtime, mirroring
/// [`ship_http_artifacts_if_enabled`], so it never touches the caller's execute
/// runtime.
pub fn signal_worker_group_finalized(exit_code: i32, interrupted_by_sigterm: bool) -> Result<()> {
    let Some(partition) = ModuloWorkerGroupPartition::from_env() else {
        return Ok(()); // not a worker group (single-process path)
    };
    let worker_group_id = partition.worker_group_id();
    let host = worker_group_host()?;
    // Finalize may run after the execution runtime has already been dropped.
    let result = std::thread::scope(|scope| {
        scope
            .spawn(|| -> Result<()> {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()?;
                // Built lazily: it is polled only when `holds_for_seal`
                // selects the hold after the frame's delivery is known.
                //
                // The controller publishes its terminal phaser broadcast (Done
                // through the seal) only after its report tail and its
                // finalization barrier, which this signal helps complete. Keep
                // this process's Velo host up until the seal arrives so those
                // terminal pushes land on a live listener instead of dialling a
                // dead port. A controller that has already gone is released
                // through the pump only after the subscription's silence
                // recovery (about 63s), so this bound is a last resort, not the
                // release path.
                let seal = host.run(|session| {
                    Box::pin(async move {
                        session
                            .await_phaser_terminal(WORKER_GROUP_SEAL_HOLD_TIMEOUT)
                            .await
                    })
                });
                runtime.block_on(finalize_then_hold_for_seal(
                    worker_group_id,
                    send_worker_group_finalized(
                        host,
                        worker_group_id,
                        exit_code,
                        interrupted_by_sigterm,
                        WORKER_GROUP_FINALIZE_SEND_TIMEOUT,
                    ),
                    exit_code,
                    worker_transfer_until_shutdown(seal),
                ))
            })
            .join()
    })
    .map_err(|_| anyhow::anyhow!("worker group finalizer panicked"))?;
    host.stop();
    result
}

/// Send the process-terminal signal, then — only when [`holds_for_seal`]
/// selects the hold for the frame's delivery and the run's `exit_code` — wait for
/// the controller's terminal seal before returning, so the caller stops its
/// Velo host only after the seal. `seal` is the lazily built seal wait and is
/// never polled when the hold is not selected. A seal that closes unclean or
/// fails is logged, never fatal: the signal's own outcome is the result.
pub(crate) async fn finalize_then_hold_for_seal(
    worker_group_id: u32,
    send: impl std::future::Future<Output = Result<()>>,
    exit_code: i32,
    seal: impl std::future::Future<Output = Result<bool>>,
) -> Result<()> {
    let sent = send.await;
    if holds_for_seal(sent.is_ok(), exit_code) {
        match seal.await {
            Ok(true) => {}
            Ok(false) => tracing::warn!(
                worker_group_id,
                "controller phaser closed without a clean terminal seal"
            ),
            Err(error) => tracing::warn!(
                worker_group_id,
                error = format!("{error:#}"),
                "controller phaser terminal wait failed"
            ),
        }
    }
    sent
}

async fn send_worker_group_finalized(
    host: &crate::distributed::worker_group::host::WorkerGroupHost,
    worker_group_id: u32,
    exit_code: i32,
    interrupted_by_sigterm: bool,
    timeout: std::time::Duration,
) -> Result<()> {
    let deadline = tokio::time::Instant::now() + timeout;
    tokio::time::timeout_at(
        deadline,
        host.run(move |session| {
            Box::pin(async move {
                session
                    .client()?
                    .send_finalized(worker_group_id, exit_code, interrupted_by_sigterm, deadline)
                    .await?;
                Ok(())
            })
        }),
    )
    .await
    .map_err(|_| {
        anyhow::anyhow!("worker group {worker_group_id} finalize signal exceeded {timeout:?}")
    })?
}

/// The controller-local absolute path of a `file`-type dataset with a `path`
/// source (the only non-synthetic dataset a cross-host worker group cannot reach), or
/// `None` for synthetic, inline-`records` `file`, or `public` (URL/HF each worker group
/// fetches independently). A remote `--input-file` reference (`https://`, `hf://`,
/// `s3://`) selects the controller's materialized artifact source; the controller
/// resolves it once and workers consume that landed source. This is FORMAT-BLIND:
/// it keys only on `type == "file"` plus a non-empty `path`, so a single-file GRAPH trace
/// (`dag_jsonl`, or a single-file recorded trace such as `weka_trace`/`tracelab`) ALSO
/// returns its path and rides the same serve/download/landing plane. (A graph trace
/// whose `path` is a DIRECTORY or segmented-prefix ships every shard the loader reads
/// over the same plane via the manifest — see [`crate::distributed::controller`]'s
/// `build_dataset_serve_plan` and `download_worker_group_source`.)
/// It reads only the typed canonical dataset list, so the serve allowlist and
/// worker source selection cannot diverge through a wrapper projection.
pub fn distributed_file_dataset_path_for_run(
    run: &aiperf_core::config::model::BenchmarkRun,
) -> Option<std::path::PathBuf> {
    let datasets = run.cfg.datasets.as_deref()?;
    let dataset = datasets
        .iter()
        .find(|dataset| {
            matches!(dataset, aiperf_core::config::model::dataset::Dataset::File(file)
                if file.path.as_deref().is_some_and(aiperf_workloads::dataset::remote_ref::is_remote_ref))
        })
        .or_else(|| datasets.first())?;
    if let aiperf_core::config::model::dataset::Dataset::AgentTasks(tasks) = dataset {
        return (!tasks.source.instructions.as_os_str().is_empty())
            .then(|| tasks.source.instructions.clone());
    }
    let aiperf_core::config::model::dataset::Dataset::File(file) = dataset else {
        return None;
    };
    file.path
        .as_deref()
        .filter(|path| !path.is_empty())
        // Remote references are resolved by the controller before its serve
        // plan is built; they never bypass that materialization boundary here.
        .map(std::path::PathBuf::from)
}

struct RemoteDatasetLandingLease(tempfile::TempDir);

impl RemoteDatasetLandingLease {
    fn path(&self) -> &std::path::Path {
        self.0.path()
    }
}

/// A controller-authored canonical run plus runtime-only landed sources that
/// remain available until execution exits.
///
/// `PreparedSourceOverrides` owns the landing lease and intentionally cannot
/// be serialized back onto the Velo wire or into reports.
pub struct DownloadedWorkerGroupRun {
    run: aiperf_core::config::model::BenchmarkRun,
    source_overrides: aiperf_workloads::input::prepared_source::PreparedSourceOverrides,
}

impl DownloadedWorkerGroupRun {
    fn unchanged(run: aiperf_core::config::model::BenchmarkRun) -> Self {
        Self {
            run,
            source_overrides:
                aiperf_workloads::input::prepared_source::PreparedSourceOverrides::default(),
        }
    }

    /// Split the canonical run from the runtime-only sources immediately
    /// before execution.
    pub fn into_execution_parts(
        self,
    ) -> (
        aiperf_core::config::model::BenchmarkRun,
        aiperf_workloads::input::prepared_source::PreparedSourceOverrides,
    ) {
        (self.run, self.source_overrides)
    }
}

fn worker_dataset_download_error(
    run: &aiperf_core::config::model::BenchmarkRun,
    error: anyhow::Error,
) -> anyhow::Error {
    #[cfg(not(feature = "remote-datasets"))]
    let _ = run;
    #[cfg(feature = "remote-datasets")]
    if let Ok(references) =
        aiperf_workloads::dataset::remote::inspection::remote_dataset_references_for_run(run)
        && let Some(reference) = references.first()
    {
        aiperf_workloads::dataset::remote::startup::write_termination_message(
            reference.raw(),
            &error,
        );
    }
    error
}

fn remote_dataset_landing_lease() -> Result<RemoteDatasetLandingLease> {
    let landing = tempfile::Builder::new()
        .prefix("aiperf-worker-group-dataset-")
        .tempdir()
        .context("creating private worker group dataset landing")?;
    #[cfg(unix)]
    std::fs::set_permissions(landing.path(), std::fs::Permissions::from_mode(0o700))
        .context("securing private worker group dataset landing")?;
    Ok(RemoteDatasetLandingLease(landing))
}

fn manifest_has_local_replay_root(
    manifest: &crate::distributed::artifact_shipping::DatasetManifest,
) -> bool {
    matches!(manifest.kind.as_str(), "replay_root" | "agent_session_set")
}

/// Before the worker group compiles its dataset, ship the controller's `file`/`path`
/// dataset source to the worker group over HTTP + streaming zstd and attach a
/// runtime-only landed-source override. The canonical run remains unchanged.
///
/// A no-op that returns the canonical run unchanged when any of these hold (each is the
/// correct behaviour, not a skip):
/// - the process is not a worker group (single-process path);
/// - the dataset is not a `file`/`path` source (synthetic regenerates from the
///   shared seed; inline `records` are already in the canonical run; `public` URL/HF
///   each worker group fetches independently);
/// - an ordinary dataset has no artifact authority ([`worker_group_artifact_authority`]) —
///   a same-host worker group (the controller-local path is directly readable) or
///   an operator on a shared filesystem with HTTP shipping disabled (the path is
///   shared too). Agent tasks and imported recorded-agent sessions are always
///   controller-custodied and use the authenticated channel instead, even with
///   per-record uploads disabled.
///
/// The blocking download runs on a dedicated thread and runtime rather than entering
/// the caller's runtime.
fn download_worker_group_source(
    run: aiperf_core::config::model::BenchmarkRun,
) -> Result<DownloadedWorkerGroupRun> {
    use anyhow::Context;

    if ModuloWorkerGroupPartition::from_env().is_none() {
        return Ok(DownloadedWorkerGroupRun::unchanged(run)); // not a worker group (single-process path)
    }
    if distributed_file_dataset_path_for_run(&run).is_none() {
        // synthetic / inline-records / public — nothing to ship. A `file`/`path` graph
        // graph trace path IS shipped (the predicate is
        // format-blind), whether its path is a single file, a directory of shards, or a
        // segmented-prefix — the controller's manifest carries the whole file set.
        return Ok(DownloadedWorkerGroupRun::unchanged(run));
    }
    let is_agent = run
        .cfg
        .datasets
        .as_ref()
        .and_then(|datasets| datasets.first())
        .is_some_and(|dataset| {
            matches!(
                dataset,
                aiperf_core::config::model::dataset::Dataset::AgentTasks(_)
            )
        });
    let is_imported_session = !is_agent && imported_session_selected(&run)?;
    match dataset_source_plan(
        is_agent,
        is_imported_session,
        worker_group_artifact_authority().is_some(),
    ) {
        DatasetSourcePlan::Unchanged => {
            // Same-host worker group, or shared-FS with shipping disabled: the controller-local
            // path is directly readable, so leave the canonical run authored.
            Ok(DownloadedWorkerGroupRun::unchanged(run))
        }
        DatasetSourcePlan::Channel(missing_channel) => {
            let client = installed_artifact_channel().context(missing_channel)?;
            download_worker_group_source_from_channel(run, client)
        }
    }
}

/// Where a worker group obtains its `file`/`path` dataset source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DatasetSourcePlan {
    /// Leave the canonical run authored: a same-host worker group (the
    /// controller-local path is directly readable) or an operator on a shared
    /// filesystem with HTTP shipping disabled.
    Unchanged,
    /// Fetch the source over the authenticated artifact channel, failing closed
    /// with this context when the channel is not installed.
    Channel(&'static str),
}

/// The source-fetch decision for one worker group dataset. Agent task sources
/// and imported recorded-agent sessions are controller-custodied: the
/// authenticated source channel resolves independently of the per-record
/// upload toggle, so disabling uploads never downgrades them to a
/// shared-filesystem reopen of the authored path. Only a dataset the
/// controller does not custody falls back to the local read when no upload
/// authority resolves.
fn dataset_source_plan(
    is_agent: bool,
    is_imported_session: bool,
    has_upload_authority: bool,
) -> DatasetSourcePlan {
    if is_agent {
        return DatasetSourcePlan::Channel(
            "distributed agent source requires an authenticated admitted-source channel",
        );
    }
    if is_imported_session {
        return DatasetSourcePlan::Channel(
            "imported recorded-agent session requires the authenticated admitted-source channel",
        );
    }
    if has_upload_authority {
        return DatasetSourcePlan::Channel(
            "worker group has artifact authority but no authenticated artifact channel",
        );
    }
    DatasetSourcePlan::Unchanged
}

/// Whether the run's selected dataset is a controller-custodied imported
/// recorded-agent session. The controller's typed run pins Auto ATIF to its
/// explicit format before admission, so this classification never depends on
/// re-reading a replaced or absent worker-local authored path.
fn imported_session_selected(run: &aiperf_core::config::model::BenchmarkRun) -> Result<bool> {
    let Some(dataset) = run
        .cfg
        .datasets
        .as_ref()
        .and_then(|datasets| datasets.first())
    else {
        return Ok(false);
    };
    Ok(
        aiperf_workloads::input::graph_input::selected_dataset_imported_agent_request(dataset)?
            .is_some(),
    )
}

fn download_worker_group_source_from_channel(
    run: aiperf_core::config::model::BenchmarkRun,
    client: &ArtifactChannelClient,
) -> Result<DownloadedWorkerGroupRun> {
    use anyhow::Context;

    // The controller cannot know this worker group's on-disk layout, so it publishes a
    // manifest describing the trace file set (single file, directory of shards, or
    // segmented-prefix). The worker group fetches the manifest, streams every file over the
    // same HTTP+zstd plane, reconstructs the tree under a worker-group-local dir preserving
    // the (flat) relative names, and attaches a runtime-only source override for the local
    // file/dir/prefix stem — so the graph loader reads the reconstructed tree without
    // changing the authored run.
    let landing_lease = remote_dataset_landing_lease()?;
    let dest_dir = landing_lease.path().to_path_buf();
    // The scope lets the transfer thread borrow the process-installed channel while
    // the immediate join keeps transfer errors and panics synchronous with startup.
    let (local_path, local_replay_root) = std::thread::scope(|scope| {
        scope
            .spawn(move || -> Result<_> {
                use crate::distributed::artifact_shipping::{
                    fetch_dataset_manifest, reconstruct_shipped_dataset,
                };
                let runtime = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .build()?;
                runtime.block_on(worker_transfer_until_shutdown(async move {
                    let manifest = fetch_dataset_manifest(client)
                        .await
                        .context("worker group fetching dataset manifest from controller")?;
                    let has_local_replay_root = manifest_has_local_replay_root(&manifest);
                    let path = reconstruct_shipped_dataset(client, &manifest, &dest_dir)
                        .await
                        .context("worker group reconstructing shipped dataset from controller")?;
                    Ok((path, has_local_replay_root.then_some(dest_dir)))
                }))
            })
            .join()
    })
    .map_err(|_| anyhow::anyhow!("worker group dataset-download thread panicked"))??;

    let source_overrides =
        aiperf_workloads::input::prepared_source::PreparedSourceOverrides::landed_file(
            local_path,
            local_replay_root,
            landing_lease,
        )?;
    Ok(DownloadedWorkerGroupRun {
        run,
        source_overrides,
    })
}

/// The velo bind for this worker group, chosen from the controller coordinate: a `tcp://`
/// coordinate whose host is **loopback** is a co-located (local launcher) run — the
/// worker group binds loopback too so it advertises a loopback endpoint the loopback-bound
/// controller can route back to; a `tcp://` coordinate with a **routable** host is
/// k8s — the worker group binds all interfaces so the controller reaches the pod IP. A
/// `uds://` coordinate is a pure-local Unix run. The process host selects its bind
/// once during initialization and retains any private socket directory for the session.
pub(crate) fn worker_group_bind(
    coordinate: &str,
) -> Result<(
    crate::distributed::transport::connect::BindSpec,
    Option<tempfile::TempDir>,
)> {
    use crate::distributed::transport::connect::BindSpec;
    if let Some(addr) = coordinate.strip_prefix("tcp://") {
        // Same classification the controller and the artifact predicates use, so a
        // `localhost` coordinate binds loopback here instead of falling through to a
        // wildcard bind: the socket parser rejects `localhost:PORT`, so the loopback
        // classification must not depend on it.
        let loopback = coordinate_address_is_loopback(addr);
        let bind = if loopback {
            BindSpec::TcpLoopback
        } else {
            BindSpec::TcpBind(std::net::SocketAddr::from(([0, 0, 0, 0], 0)))
        };
        return Ok((bind, None));
    }
    anyhow::ensure!(
        coordinate.starts_with("uds://"),
        "worker-group controller coordinate must use tcp:// or uds://"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let directory = tempfile::Builder::new()
            .prefix("aiperf-wg-")
            .permissions(std::fs::Permissions::from_mode(0o700))
            .tempdir()
            .context("creating the worker group's private UDS directory")?;
        let socket = directory.path().join("worker-group.sock");
        anyhow::ensure!(
            socket.as_os_str().len() <= 100,
            "worker-group UDS path exceeds the Unix socket path bound"
        );
        socket
            .to_str()
            .context("worker-group UDS path is not valid UTF-8")?;
        Ok((BindSpec::UdsPath(socket), Some(directory)))
    }
    #[cfg(not(unix))]
    {
        anyhow::bail!("worker-group UDS requires a Unix platform")
    }
}

fn worker_group_host() -> Result<&'static crate::distributed::worker_group::host::WorkerGroupHost> {
    let coordinate = std::env::var(DISTRIBUTED_CONTROLLER_ADDR_ENV)
        .context("worker group has no AIPERF_DISTRIBUTED_CONTROLLER_ADDR")?;
    let worker_group_id = ModuloWorkerGroupPartition::from_env()
        .context("worker group has no partition env")?
        .worker_group_id();
    let bootstrap =
        std::sync::Arc::clone(crate::distributed::run_bootstrap::process_worker_bootstrap()?);
    crate::distributed::worker_group::host::WorkerGroupHost::process(
        coordinate,
        worker_group_id,
        bootstrap,
    )
}

/// Select the authenticated controller-delivery path for an admitted run.
/// Direct-read overrides remain runtime-only; prepared corpus and artifact
/// channels are tried in that order when no direct path was selected.
pub(crate) fn prepare_worker_group_dataset(
    run: aiperf_core::config::model::BenchmarkRun,
    delivery: &crate::distributed::run_admission::ControllerDatasetDelivery,
    corpus_url: Option<String>,
) -> Result<DownloadedWorkerGroupRun> {
    prepare_worker_group_dataset_with_error_handler(
        run,
        delivery,
        corpus_url,
        worker_dataset_download_error,
    )
}

/// Hash the exact stream optionally landed in a private worker snapshot.
/// The opened regular file's size bounds the read even if a writer appends.
fn capture_direct_read_file(
    file: std::fs::File,
    destination: Option<&std::path::Path>,
) -> Result<(String, u64)> {
    use sha2::Digest as _;
    use std::io::{Read as _, Write as _};

    let size = file.metadata()?.len();
    let mut input = file.take(size.saturating_add(1));
    let mut output = destination
        .map(aiperf_core::fsio::artifact_file::create_new_file)
        .transpose()?;
    let mut hasher = sha2::Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    let mut copied = 0_u64;
    loop {
        let count = input
            .read(&mut buffer)
            .context("reading controller direct-read bytes for digest verification")?;
        if count == 0 {
            break;
        }
        copied = copied
            .checked_add(count as u64)
            .context("direct-read file size overflow")?;
        ensure!(copied <= size, "direct-read file grew during capture");
        if let Some(output) = &mut output {
            output.write_all(&buffer[..count])?;
        }
        hasher.update(&buffer[..count]);
    }
    ensure!(copied == size, "direct-read file shrank during capture");
    Ok((
        hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect(),
        copied,
    ))
}

fn direct_read_directory_names(directory: &std::fs::File) -> Result<Vec<std::ffi::OsString>> {
    #[cfg(unix)]
    {
        Ok(aiperf_core::fsio::artifact_file::directory::names(
            directory,
        )?)
    }
    #[cfg(windows)]
    {
        Ok(aiperf_core::fsio::windows_nt::directory_names(directory)?)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = directory;
        anyhow::bail!("held direct-read directory enumeration is unavailable")
    }
}

fn direct_read_inventory_path(path: &str) -> bool {
    !path.is_empty()
        && path != "."
        && !path.contains('\\')
        && !path.starts_with('/')
        && !path
            .split('/')
            .any(|part| part.is_empty() || part == "." || part == "..")
        && !path
            .as_bytes()
            .get(1)
            .is_some_and(|separator| *separator == b':')
}

/// Digest a served directory's deterministic path/size/content inventory.
/// Controller and worker both walk the direct-read root, so remote repository
/// names and content-addressed cache names cannot diverge.
pub(crate) fn direct_read_inventory_sha256(
    files: &[aiperf_workloads::dataset::remote::ResolvedFile],
) -> Option<String> {
    use sha2::Digest as _;

    if files.is_empty() {
        return None;
    }
    let mut files = files.to_vec();
    files.sort_by(|left, right| left.path.cmp(&right.path));
    let mut hasher = sha2::Sha256::new();
    hasher.update(b"aiperf.direct-read.inventory.v1\0");
    for (index, file) in files.iter().enumerate() {
        if !direct_read_inventory_path(&file.path)
            || file.sha256.len() != 64
            || !file
                .sha256
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
            || (index > 0 && files[index - 1].path == file.path)
        {
            return None;
        }
        hasher.update((file.path.len() as u64).to_le_bytes());
        hasher.update(file.path.as_bytes());
        hasher.update(file.size_bytes.to_le_bytes());
        hasher.update(file.sha256.as_bytes());
    }
    Some(
        hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect(),
    )
}

pub(crate) fn collect_direct_read_inventory(
    root: &std::path::Path,
) -> Result<Vec<aiperf_workloads::dataset::remote::ResolvedFile>> {
    let directory = aiperf_core::fsio::artifact_file::open_directory_no_follow_read(root)?;
    capture_direct_read_inventory(&directory, None)
}

fn capture_direct_read_inventory(
    directory: &std::fs::File,
    destination: Option<&std::path::Path>,
) -> Result<Vec<aiperf_workloads::dataset::remote::ResolvedFile>> {
    fn walk(
        directory: &std::fs::File,
        relative: &str,
        destination: Option<&std::path::Path>,
        depth: usize,
        files: &mut Vec<aiperf_workloads::dataset::remote::ResolvedFile>,
    ) -> Result<()> {
        use aiperf_core::fsio::artifact_file::{open_directory_at_read, open_regular_file_at};

        ensure!(depth <= 64, "direct-read directory depth exceeds 64");
        for name in direct_read_directory_names(directory)? {
            let name_str = name
                .to_str()
                .context("direct-read inventory path is not valid UTF-8")?;
            let path = if relative.is_empty() {
                name_str.to_owned()
            } else {
                format!("{relative}/{name_str}")
            };
            ensure!(
                direct_read_inventory_path(&path),
                "direct-read inventory path is unsafe"
            );
            let landed = destination.map(|root| root.join(&name));
            // Every open is relative to retained custody. A replacement can
            // select a different regular file, but only its captured digest can
            // authorize it; links, special files and FIFO swaps fail closed.
            if let Ok(child) = open_directory_at_read(directory, &name) {
                if let Some(landed) = &landed {
                    std::fs::create_dir(landed)?;
                }
                walk(&child, &path, landed.as_deref(), depth + 1, files)?;
            } else {
                ensure!(
                    files.len() < 100_000,
                    "direct-read inventory exceeds 100000 files"
                );
                let file = open_regular_file_at(directory, &name).context(
                    "opening a regular direct-read inventory entry without following links",
                )?;
                let (sha256, size_bytes) = capture_direct_read_file(file, landed.as_deref())?;
                files.push(aiperf_workloads::dataset::remote::ResolvedFile {
                    path,
                    sha256,
                    size_bytes,
                });
            }
        }
        Ok(())
    }

    let mut files = Vec::new();
    walk(directory, "", destination, 0, &mut files)?;
    Ok(files)
}

/// Capture once, verify the bytes captured, and retain private custody until
/// execution drains. Loaders must never reopen the mutable shared source.
fn snapshot_direct_read(
    path: &std::path::Path,
    expected: &str,
) -> Result<(tempfile::TempDir, std::path::PathBuf)> {
    use aiperf_core::fsio::artifact_file::{open_directory_no_follow_read, open_regular_file_at};

    let mut builder = tempfile::Builder::new();
    builder.prefix("aiperf-direct-read-");
    // Temp directories inherit the process umask unless permissions are explicit.
    // Create private custody before any captured dataset bytes are written.
    #[cfg(unix)]
    builder.permissions(std::fs::Permissions::from_mode(0o700));
    let snapshot = builder.tempdir()?;
    let name = path
        .file_name()
        .unwrap_or_else(|| std::ffi::OsStr::new("source"));
    let landed = snapshot.path().join(name);
    let actual = if let Ok(directory) = open_directory_no_follow_read(path) {
        std::fs::create_dir(&landed)?;
        let files = capture_direct_read_inventory(&directory, Some(&landed))?;
        direct_read_inventory_sha256(&files)
            .context("controller direct-read directory has an empty or unsafe inventory")?
    } else {
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."));
        let parent = open_directory_no_follow_read(parent)?;
        let file = open_regular_file_at(&parent, name)?;
        capture_direct_read_file(file, Some(&landed))?.0
    };
    ensure!(
        actual == expected,
        "controller direct-read digest mismatch: expected {expected}, got {actual}"
    );
    Ok((snapshot, landed))
}

#[cfg(test)]
mod direct_read_inventory_tests {
    use super::*;

    fn fixture_directory() -> tempfile::TempDir {
        // macOS temp paths can contain a system symlink such as /var. The
        // fixtures exercise source links explicitly, not the host's temp alias.
        let root = std::fs::canonicalize(std::env::temp_dir()).unwrap();
        tempfile::tempdir_in(root).unwrap()
    }

    #[test]
    fn directory_inventory_verifies_and_detects_stale_content() {
        let directory = fixture_directory();
        let root = directory.path();
        std::fs::create_dir(root.join("nested")).expect("nested directory");
        std::fs::write(root.join("a.jsonl"), b"a").expect("first file");
        std::fs::write(root.join("nested/b.jsonl"), b"bb").expect("second file");
        let files = collect_direct_read_inventory(root).expect("directory inventory");
        assert_eq!(files.len(), 2);
        let expected = direct_read_inventory_sha256(&files).expect("inventory digest");
        let (snapshot, landed) =
            snapshot_direct_read(root, &expected).expect("verified direct-read directory");

        std::fs::write(root.join("nested/b.jsonl"), b"changed").expect("change nested file");
        assert_eq!(std::fs::read(landed.join("nested/b.jsonl")).unwrap(), b"bb");
        let error = snapshot_direct_read(root, &expected)
            .expect_err("stale directory content must fail verification");
        assert!(error.to_string().contains("digest mismatch"), "{error}");
        drop(snapshot);
        assert!(!landed.exists(), "snapshot cleanup follows its guard");

        let empty: Vec<aiperf_workloads::dataset::remote::ResolvedFile> = Vec::new();
        assert!(direct_read_inventory_sha256(&empty).is_none());
        let unsafe_file = aiperf_workloads::dataset::remote::ResolvedFile {
            path: "../escape".into(),
            sha256: "0".repeat(64),
            size_bytes: 1,
        };
        assert!(direct_read_inventory_sha256(&[unsafe_file]).is_none());
    }

    #[test]
    fn single_file_snapshot_is_immutable_and_guarded_through_clones() {
        use aiperf_core::fsio::artifact_file::{
            open_directory_no_follow_read, open_regular_file_at,
        };

        let directory = fixture_directory();
        let source = directory.path().join("data.jsonl");
        std::fs::write(&source, b"original").unwrap();
        let parent = open_directory_no_follow_read(directory.path()).unwrap();
        let file = open_regular_file_at(&parent, "data.jsonl").unwrap();
        let (digest, _) = capture_direct_read_file(file, None).unwrap();
        let (snapshot, landed) = snapshot_direct_read(&source, &digest).unwrap();
        assert_eq!(landed.file_name(), source.file_name());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            assert_eq!(
                std::fs::metadata(snapshot.path())
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777,
                0o700
            );
        }
        let overrides =
            aiperf_workloads::input::prepared_source::PreparedSourceOverrides::landed_file(
                landed.clone(),
                None,
                snapshot,
            )
            .unwrap();
        let retained = overrides.clone();
        drop(overrides);
        std::fs::write(&source, b"changed").unwrap();
        assert_eq!(std::fs::read(&landed).unwrap(), b"original");
        assert!(snapshot_direct_read(&source, &digest).is_err());
        drop(retained);
        assert!(
            !landed.exists(),
            "last override clone releases private landing"
        );
    }

    #[cfg(unix)]
    #[test]
    fn inventory_keeps_held_directory_after_path_replacement() {
        use aiperf_core::fsio::artifact_file::open_directory_no_follow_read;

        let fixture = fixture_directory();
        let root = fixture.path().join("root");
        std::fs::create_dir(&root).unwrap();
        std::fs::write(root.join("data"), b"original").unwrap();
        let held = open_directory_no_follow_read(&root).unwrap();
        let original = capture_direct_read_inventory(&held, None).unwrap();
        std::fs::rename(&root, fixture.path().join("retained")).unwrap();
        let replacement = fixture.path().join("replacement");
        std::fs::create_dir(&replacement).unwrap();
        std::fs::write(replacement.join("data"), b"changed").unwrap();
        std::os::unix::fs::symlink(&replacement, &root).unwrap();
        let after = capture_direct_read_inventory(&held, None).unwrap();
        assert_eq!(
            direct_read_inventory_sha256(&original),
            direct_read_inventory_sha256(&after)
        );
        assert!(collect_direct_read_inventory(&root).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn direct_read_rejects_fifo_without_a_writer() {
        use std::os::unix::ffi::OsStrExt as _;

        let fixture = fixture_directory();
        let fifo = fixture.path().join("fifo");
        let name = std::ffi::CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: `name` is a live NUL-terminated path in this test's private directory.
        assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
        assert!(collect_direct_read_inventory(fixture.path()).is_err());
        assert!(snapshot_direct_read(&fifo, &"0".repeat(64)).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn directory_inventory_rejects_symlinks() {
        let directory = fixture_directory();
        let root = directory.path();
        std::fs::write(root.join("data"), b"data").expect("file");
        std::os::unix::fs::symlink(root.join("data"), root.join("link")).expect("symlink fixture");
        assert!(collect_direct_read_inventory(root).is_err());
    }
}

fn prepare_worker_group_dataset_with_error_handler<F>(
    run: aiperf_core::config::model::BenchmarkRun,
    delivery: &crate::distributed::run_admission::ControllerDatasetDelivery,
    corpus_url: Option<String>,
    on_error: F,
) -> Result<DownloadedWorkerGroupRun>
where
    F: Fn(&aiperf_core::config::model::BenchmarkRun, anyhow::Error) -> anyhow::Error,
{
    match delivery {
        crate::distributed::run_admission::ControllerDatasetDelivery::ControllerMaterialized {
            direct_read: Some(path),
            direct_read_sha256,
        } => {
            let source_run = run.clone();
            (|| {
                let expected = direct_read_sha256
                    .as_deref()
                    .filter(|expected| !expected.is_empty())
                    .context("controller direct-read source requires a verified file content or directory inventory digest")?;
                let (snapshot, landed) = snapshot_direct_read(path, expected)
                    .context("capturing controller direct-read source")?;
                Ok(DownloadedWorkerGroupRun {
                    run,
                    source_overrides:
                        aiperf_workloads::input::prepared_source::PreparedSourceOverrides::landed_file(
                            landed,
                            None,
                            snapshot,
                        )?,
                })
            })()
            .map_err(|error| on_error(&source_run, error))
        }
        _ if corpus_url.is_some() => Ok(DownloadedWorkerGroupRun {
            run,
            source_overrides: Default::default(),
        }),
        crate::distributed::run_admission::ControllerDatasetDelivery::ControllerMaterialized {
            direct_read: None,
            direct_read_sha256: _,
        } => {
            let source_run = run.clone();
            let client = installed_artifact_channel()
                .context(
                    "controller materialization requires prepared corpus, direct read, or an authenticated artifact channel",
                )
                .map_err(|error| on_error(&source_run, error))?;
            download_worker_group_source_from_channel(run, client)
                .map_err(|error| on_error(&source_run, error))
                .context("landing controller-materialized dataset bytes")
        }
        crate::distributed::run_admission::ControllerDatasetDelivery::Authored => {
            let source_run = run.clone();
            download_worker_group_source(run)
                .map_err(|error| on_error(&source_run, error))
                .context("landing a replay dataset before distributed preflight")
        }
    }
}

/// Fetch this worker group's sliced canonical run (protocol-v2 JSON bytes) from the
/// controller over velo, replacing the stdin spec pipe. Read the controller
/// coordinate + worker group id from the env the launcher set. Runs on the caller's
/// runtime for validation, with all transport work owned by the process host.
pub async fn fetch_worker_group_run(
    application: &crate::runtime::application::Application,
) -> Result<DownloadedWorkerGroupRun> {
    fetch_worker_group_run_with_registry_factory(
        application,
        &crate::runtime::extensions::BuiltinAIPerfRegistryFactory,
    )
    .await
}

/// Fetch this worker group's run, reconstructing any propagated streaming
/// capability agreement against `registry_factory`.
///
/// The factory must be the one this process will execute with; the stock
/// distribution composes `BuiltinAIPerfRegistryFactory` immediately after this
/// call returns.
pub async fn fetch_worker_group_run_with_registry_factory(
    application: &crate::runtime::application::Application,
    registry_factory: &dyn crate::runtime::extensions::AIPerfRegistryFactory,
) -> Result<DownloadedWorkerGroupRun> {
    use crate::distributed::{WorkerGroupClient, WorkerGroupMessage};
    use anyhow::Context;

    let worker_group_id = ModuloWorkerGroupPartition::from_env()
        .context("worker group has no partition env (AIPERF_WORKER_GROUP_ID/_COUNT)")?
        .worker_group_id();
    let mut startup = crate::distributed::startup::StartupCensus::new(
        "worker_group",
        Some(worker_group_id),
        crate::distributed::startup::WorkerStartup::default(),
    );
    let started = startup.begin("registration");
    let host = worker_group_host()?;
    // Registration and its loopback check use the same process-session identity.
    let controller_coordinate = Some(host.coordinate());
    let (admitted, tokenizer_ready, mut startup) = host.run(move |session| Box::pin(async move {
    startup.timings.connection = Some(session.controller.startup);
    ensure!(!session.registration_started.replace(true), "worker-group run registration already started");
    let client = session.client()?;
    // Register the tokenizer-ready handler before sending preflight so it is
    // installed when the controller broadcasts after all registrations complete.
    // Same-host worker groups read the env var and skip the wait; cross-host
    // worker groups poll with a bounded timeout and fall back to direct download
    // on expiry.
    let tokenizer_ready = client.register_tokenizer_ready_handler().map_err(|error| {
        anyhow::anyhow!("worker group {worker_group_id} tokenizer-ready handler: {error}")
    })?;
    // An explicit source channel is provisioned even for uploads-off agent
    // runs; its capability must be bound during registration, not after it.
    let upload_authority = worker_group_artifact_authority();
    let explicit_source = aiperf_core::env::read_raw(DISTRIBUTED_ARTIFACT_ADDR_ENV)
        .ok()
        .flatten();
    let channel_authority = registration_channel_authority(
        upload_authority,
        explicit_source.as_deref(),
        // Bind the bearer to the coordinate this process host actually connected
        // to, not a second ambient read after the role's bootstrap snapshot.
        controller_coordinate,
        artifact_dial_port(),
    );
    let bearer = channel_authority
        .as_ref()
        .map(|_| ArtifactBearer::generate())
        .transpose()?;
    let artifact_digest = bearer.as_ref().map(ArtifactBearer::digest_bytes);
    let mut admitted = crate::distributed::run_admission::join_worker(
        &session.velo, &session.controller, &session.bootstrap, &session.guard,
        artifact_digest, session.registration_deadline,
        startup.timings.admission.get_or_insert_default(),
    ).await.context("joining the controller's prepared run")?;
    let has_artifact_channel = admitted.header.artifact_channel.is_some();
    validate_loopback_channel_registration(
        has_artifact_channel,
        channel_authority.as_deref(),
        controller_coordinate,
    )?;
    ensure!(
        !has_artifact_channel || bearer.is_some(),
        "worker group artifact registration protocol did not agree on channel identity"
    );
    if let Some(server_config) = admitted.header.artifact_channel.take() {
        ensure!(server_config.listen_port() != 0, "artifact admission advertised port zero");
        let authority = admitted_artifact_authority(server_config.listen_port()).context(
            "worker group received artifact channel identity without a configured channel authority",
        )?;
        let bearer = bearer
            .context("controller enabled artifact transfer without worker group authentication")?;
        tracing::debug!(%authority, "worker artifact authority selected");
        install_artifact_channel(authority, server_config, bearer)?;
    }
    session
        .credit_flow
        .set(admitted.credit_flow.take())
        .map_err(|_| anyhow::anyhow!("worker-group credit resources are already bound"))?;
    startup.timings.registration_ns = Some(crate::distributed::startup::elapsed_ns(started));
    Ok((admitted, tokenizer_ready, startup))
    })).await?;
    let started = startup.begin("validation");
    let crate::distributed::run_admission::RestoredAdmission {
        header: reply,
        run,
        secret_values,
        credit_flow: _, // Moved into the process session before leaving its owner.
    } = admitted;
    // The controller's run-global phase ordinal bases. A same-host launcher also
    // writes them into `AIPERF_WORKER_GROUP_PHASE_ORDINAL_BASES` on the child it
    // spawns; the Kubernetes and SLURM launchers spawn nothing, so this
    // authenticated reply is their only carrier. Install before execution reads
    // them: a worker group that fell back to its own sliced phase budgets would
    // stamp the second phase from a per-group residue share rather than the
    // run-global total and collide with the first phase's ordinals. An empty map
    // (a graph run, which partitions by trace and reads no base) installs
    // nothing, leaving the env path exactly as it was.
    if !reply.phase_ordinal_bases.is_empty() {
        crate::kernel::distributed_hooks::install_controller_phase_ordinal_bases(
            reply.phase_ordinal_bases.clone(),
        );
    }
    if !reply.phase_draw_bases.is_empty() {
        aiperf_core::model::distributed::install_controller_phase_draw_bases(
            reply.phase_draw_bases.clone(),
        );
    }
    let partition = ModuloWorkerGroupPartition::from_env()
        .context("worker group has no partition env after registration")?;
    let role = aiperf_workloads::static_validation::RunRole::WorkerGroup {
        worker_group_id: partition.worker_group_id(),
        worker_group_count: partition.worker_group_count(),
    };
    application
        .validate_run_static(&run, role)
        .context("statically validating authenticated worker-group run")?;
    let corpus_url = run
        .cfg
        .runtime
        .as_ref()
        .and_then(|runtime| runtime.prepared_corpus_base_url.clone());
    let mut worker_group_run =
        prepare_worker_group_dataset(run, &reply.dataset_delivery, corpus_url.clone())?;
    worker_group_run
        .source_overrides
        .merge_secret_values(&secret_values);
    // The controller's planned recorded-corpus digest rides the authenticated
    // admission; preflight and the graph lowering both verify this worker's
    // own acquisition against it.
    worker_group_run.source_overrides = std::mem::take(&mut worker_group_run.source_overrides)
        .with_expected_recorded_corpus_digest(reply.recorded_corpus_digest);
    // Capability negotiation is reported through the same pre-START channel as
    // every other worker-group-local preflight refusal, so a worker group that cannot reproduce
    // the controller's agreement fences the run at the barrier and never issues.
    startup.timings.validation_and_source_ns =
        Some(crate::distributed::startup::elapsed_ns(started));
    let started = startup.begin("preflight");
    let preflight = match negotiate_streaming_capability(
        worker_group_id,
        registry_factory,
        reply.streaming_capability.as_deref(),
    ) {
        Ok(()) => {
            let landed = if let Some(url) = corpus_url.as_deref() {
                land_worker_prepared_corpus(url, &mut worker_group_run.source_overrides)
                    .await
                    .map_err(|error| worker_dataset_download_error(&worker_group_run.run, error))
                    .map_err(|error| format!("prepared corpus HTTP landing refused: {error:#}"))
            } else {
                Ok(())
            };
            match landed {
                Ok(()) => {
                    preflight_worker_group_run(
                        &worker_group_run.run,
                        &mut worker_group_run.source_overrides,
                    )
                    .await
                }
                Err(error) => Err(error),
            }
        }
        Err(error) => Err(error),
    };
    let preflight_report = preflight.clone();
    host.run(move |session| {
        Box::pin(async move {
            session
                .client()?
                .send(&WorkerGroupMessage::Preflight {
                    worker_group_id,
                    result: preflight_report,
                })
                .await
                .map_err(|error| {
                    anyhow::anyhow!("worker group {worker_group_id} preflight report: {error}")
                })?;
            Ok(())
        })
    })
    .await?;
    if let Err(error) = preflight {
        anyhow::bail!("worker group {worker_group_id} preflight refused: {error}");
    }
    startup.timings.preflight_ns = Some(crate::distributed::startup::elapsed_ns(started));
    let started = startup.begin("start_wait");
    // Wait for the explicit START transition, not a generation threshold:
    // dataset publication can advance earlier generations. Finalization or
    // exhausted pending-waiter recovery surfaces as an error, never a START.
    host.run(move |session| {
        Box::pin(async move {
            session.await_phase(None).await?;
            Ok(())
        })
    })
    .await?;
    // The velo START barrier has released for every worker group together: capture THIS
    // instant as the shared cross-worker-group timing origin (opt-in), immediately, before
    // any per-worker-group setup work of variable duration (the tokenizer wait below, then
    // dataset download + run setup) skews each worker group's local run start.
    crate::kernel::worker_group_origin::capture_worker_group_shared_origin();
    startup.timings.start_wait_ns = Some(crate::distributed::startup::elapsed_ns(started));
    let started = startup.begin("tokenizer_ready");
    // Await tokenizer readiness only after START can surface a controller abort.
    // Same-host workers skip (resolved via env var); cross-host workers poll with
    // a bounded timeout and fall back to direct Hub download on expiry. The
    // per-repo advisory lock (hf_hub.rs) serializes downloads within each host.
    // The returned flag says only whether this is a cross-host worker group; the
    // resolved repositories themselves are the VELO_TOKENIZER_BUNDLES side effect
    // await_tokenizer_ready already populates on receipt.
    //
    // The budget is a DELIVERY grace, and the reason it can be short is the
    // transport's ordering, not the send order alone. The controller broadcasts
    // tokenizer-ready for every planned member and only THEN releases START
    // (controller.rs: the `release_tokenizer_ready` loop precedes
    // `phaser.complete_gate(START_GATE_ID)`), and this call runs after
    // `await_phase(None)` observed that release. Awaiting the broadcast proves
    // only that it left the controller -- it is an active message, not an ack.
    // What proves DELIVERY is that both the tokenizer frame and the START push
    // ride the messenger's lane 0, and velo orders per `(target, lane)`
    // ("Frames sent on one `(target, lane)` arrive in order, and nothing is
    // ordered across lanes" -- velo `transports.rs`). So a worker that has
    // observed START on the live-push path has already been delivered the
    // tokenizer frame, and this budget covers only the local handoff after
    // that delivery rather than the send itself.
    //
    // That invariant is what makes a short grace safe, and it is why the value
    // must not be raised to cover a slow send: a longer budget cannot produce a
    // frame that lane ordering has already delivered or that was never sent to
    // this member. It also means the grace must be revisited if either send is
    // ever moved off lane 0, or if the broadcast stops strictly preceding the
    // START release — ordering alone does not save a short grace if START is
    // enqueued first.
    //
    // A replacement may observe START immediately through phaser replay. Its
    // accepted preflight receipt is preceded by a fresh authenticated replay of
    // the controller's frozen tokenizer decisions, so it receives the same
    // repository and class-selection policy as its predecessor, not merely the
    // same tokenizer files. The short grace remains a delivery bound, not a
    // repository-resolution budget. Fallback after a lost delivery is degraded:
    // prepared-corpus restoration still refuses a different effective identity.
    let is_cross_host = await_tokenizer_ready(
        tokenizer_ready,
        worker_group_id,
        TOKENIZER_READY_DELIVERY_GRACE,
    )
    .await;
    startup.timings.tokenizer_wait_ns = Some(crate::distributed::startup::elapsed_ns(started));
    let started = startup.begin("tokenizer_bundles");
    // Cross-host: land the controller's resolved tokenizer files over the
    // authenticated artifact plane, so a worker host with no Hugging Face egress
    // tokenizes from the controller's own bytes. A same-host worker group skips
    // this — `AIPERF_RESOLVED_TOKENIZERS` already carries the directories — and
    // the fetch is a no-op when the controller registered no bundles. A failed
    // fetch for a registered bundle is fatal (see
    // `download_controller_tokenizer_bundles`).
    if is_cross_host {
        download_controller_tokenizer_bundles()
            .await
            .context("landing the controller-shipped tokenizer bundles")?;
    }
    startup.timings.tokenizer_bundles_ns = Some(crate::distributed::startup::elapsed_ns(started));
    startup.ready();
    Ok(worker_group_run)
}

async fn land_worker_prepared_corpus(
    url: &str,
    overrides: &mut aiperf_workloads::input::prepared_source::PreparedSourceOverrides,
) -> Result<()> {
    aiperf_core::config::model::runtime::prepared_corpus_authority(url)?;
    // Kubernetes mounts /tmp as pod-local emptyDir; never share this landing.
    let directory = tempfile::Builder::new()
        .prefix("aiperf-prepared-corpus-")
        .tempdir()
        .context("creating private prepared corpus landing")?;
    // The landed bytes are the zstd wire archive, not an AIPRI file; the name
    // says so for an operator inspecting the pod filesystem during transfer.
    let path = directory.path().join("corpus.zst");
    // No clock is in scope at this call site, so build one here rather than
    // reaching for wall-clock APIs directly. `RealClockAnchor::now()` starts a
    // fresh anchor, so this clock's origin is local to the fetch; it bounds the
    // retry and deadline, and is not comparable with another worker's stamps.
    let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> =
        aiperf_core::clock::RealClock::from_anchor(aiperf_core::clock::RealClockAnchor::now());
    let started_ns = clock.now_ns();
    let snapshot =
        crate::distributed::prepared_corpus::fetch_prepared_corpus(url, &path, &clock).await?;
    tracing::info!(
        transfer_and_verify_seconds = (clock.now_ns() - started_ns) as f64 / 1e9,
        "worker group prepared corpus available locally before START"
    );
    // The verified snapshot is fully decoded in memory and execution never
    // reopens the landed file, so the compressed copy is deleted here rather
    // than held for the whole run.
    drop(directory);
    overrides.attach_prepared_corpus(snapshot)
}

/// Validate the transportable canonical worker-group run before the controller releases START.
///
/// This does not open a workspace or dispatch a request. Driver-specific image and
/// sandbox checks are reported through the same result channel once their resolved
/// recipe is available, so any failure fences warmup behind the controller barrier.
/// Reproduce the controller's streaming capability agreement locally.
///
/// `Ok(())` when the run is not a streaming run, or when this worker group's own
/// registered factories admit exactly the controller's selection. The refusal
/// string is the typed error's `Display`; no payload or digest bytes are logged.
fn negotiate_streaming_capability(
    worker_group_id: u32,
    registry_factory: &dyn crate::runtime::extensions::AIPerfRegistryFactory,
    propagated: Option<&[u8]>,
) -> Result<(), String> {
    #[cfg(feature = "streaming")]
    {
        use crate::distributed::streaming_capability::StreamingCapabilityPropagation;

        let Some(bytes) = propagated else {
            return Ok(());
        };
        let registry = registry_factory
            .build()
            .map_err(|error| format!("compose worker group product registry: {error}"))?;
        let propagation =
            StreamingCapabilityPropagation::decode(bytes).map_err(|error| error.to_string())?;
        match propagation.reconstruct(&registry) {
            Ok(plan) => {
                tracing::debug!(
                    worker_group_id,
                    selected = %plan.selected_ids(),
                    component = "distributed_worker_group",
                    "reconstructed the controller streaming capability agreement locally"
                );
                Ok(())
            }
            Err(error) => {
                tracing::warn!(
                    worker_group_id,
                    error = %error,
                    component = "distributed_worker_group",
                    "worker group cannot reproduce the controller streaming capability agreement"
                );
                Err(error.to_string())
            }
        }
    }
    // Fail-closed cross-build case: a streaming controller must never silently
    // drive a worker group that linked no streaming capability at all.
    #[cfg(not(feature = "streaming"))]
    {
        let _ = (worker_group_id, registry_factory);
        if propagated.is_some() {
            return Err(
                "controller propagated a streaming capability agreement to a worker group built \
                 without the streaming feature"
                    .to_owned(),
            );
        }
        Ok(())
    }
}

struct RecordedAgentPreflightSource {
    graph: aiperf_core::config::model::dataset::RecordedAgentGraphConfig,
    source: aiperf_workloads::graph::recorded_agent::RecordedAgentInputSource,
}

fn recorded_agent_preflight_source(
    run: &aiperf_core::config::model::BenchmarkRun,
    source_overrides: &aiperf_workloads::input::prepared_source::PreparedSourceOverrides,
) -> Result<Option<RecordedAgentPreflightSource>, String> {
    let Some(authored_dataset) = run
        .cfg
        .datasets
        .as_ref()
        .and_then(|datasets| datasets.first())
    else {
        return Ok(None);
    };
    let prepared_dataset = source_overrides
        .dataset_for_preparation(run, authored_dataset)
        .map_err(|error| {
            format!("resolving worker-local source for distributed preflight: {error:#}")
        })?;
    let aiperf_core::config::model::dataset::Dataset::File(dataset) = prepared_dataset else {
        return Ok(None);
    };
    if dataset.format.as_deref() != Some("agent_recording") {
        return Ok(None);
    }
    let Some(graph) = dataset.graph else {
        return Ok(None);
    };
    if !graph.execute_tools {
        return Ok(None);
    }
    let path = dataset
        .path
        .as_ref()
        .map(std::path::PathBuf::from)
        .ok_or_else(|| "recorded-agent distributed preflight needs dataset.path".to_owned())?;
    let source = aiperf_workloads::graph::recorded_agent::classify_recorded_agent_input(
        graph.replay_root.as_deref(),
        &path,
    )
    .map_err(|error| format!("classifying distributed replay source: {error}"))?;
    Ok(Some(RecordedAgentPreflightSource { graph, source }))
}

/// Recompute the request-only recorded-corpus digest from this worker group's
/// own acquisition and refuse before START when it is not the corpus the
/// controller planned against.
///
/// A same-host worker reads the authored path directly, so this is the check
/// that detects a corpus changed between controller planning and worker start;
/// a shipped source is verified over the landed bytes. The graph lowering
/// verifies again over the acquisition it lowers. Every disagreement fails
/// closed: a missing planned digest for a request-only source, a planned digest
/// for any other source, and a differing digest.
fn verify_recorded_corpus_digest(
    run: &aiperf_core::config::model::BenchmarkRun,
    source_overrides: &aiperf_workloads::input::prepared_source::PreparedSourceOverrides,
) -> Result<(), String> {
    let expected = source_overrides.expected_recorded_corpus_digest();
    let authored = run
        .cfg
        .datasets
        .as_ref()
        .and_then(|datasets| datasets.first());
    let actual = match authored {
        Some(authored) => {
            let prepared = source_overrides
                .dataset_for_preparation(run, authored)
                .map_err(|error| {
                    format!(
                        "resolving worker-local recorded corpus for digest verification: {error:#}"
                    )
                })?;
            let dataset = serde_json::to_value(&prepared).map_err(|error| {
                format!("encoding worker-local recorded corpus for digest verification: {error}")
            })?;
            aiperf_workloads::input::graph_input::recorded_corpus_digest(&dataset).map_err(
                |error| {
                    format!(
                        "acquiring worker-local recorded corpus for digest verification: {error:#}"
                    )
                },
            )?
        }
        None => None,
    };
    match (expected, actual) {
        (None, None) => Ok(()),
        (Some(expected), Some(actual)) => expected
            .verify(actual, &recorded_corpus_identity(authored))
            .map_err(|error| error.to_string()),
        (None, Some(_)) => Err(format!(
            "controller omitted the recorded corpus digest for request-only recorded corpus {}; \
             refusing to replay an unverified corpus",
            recorded_corpus_identity(authored)
        )),
        (Some(_), None) => Err(
            "controller planned a recorded corpus digest but this worker's source is not a \
             request-only recorded corpus"
                .to_owned(),
        ),
    }
}

/// Stable, content-free identity of the authored recorded corpus: its source
/// format and authored path, never a worker-local landing location.
fn recorded_corpus_identity(
    authored: Option<&aiperf_core::config::model::dataset::Dataset>,
) -> String {
    match authored {
        Some(aiperf_core::config::model::dataset::Dataset::File(file)) => format!(
            "source_format={} path={:?}",
            file.graph
                .as_ref()
                .map(|graph| graph.source_format)
                .unwrap_or_default(),
            file.path.as_deref().unwrap_or_default()
        ),
        _ => "<non-file dataset>".to_owned(),
    }
}

async fn preflight_worker_group_run(
    run: &aiperf_core::config::model::BenchmarkRun,
    source_overrides: &mut aiperf_workloads::input::prepared_source::PreparedSourceOverrides,
) -> Result<(), String> {
    if crate::kernel::worker_group_origin::shared_origin_enabled() {
        let uses_virtual_clock = match &run.cfg.transport {
            Some(aiperf_core::config::model::transport::Transport::DryRun(config)) => {
                use aiperf_core::clock::dry_run::DryRunClock;
                use serde::Deserialize as _;

                config
                    .clock
                    .as_deref()
                    .map_or(Ok(DryRunClock::default()), |value| {
                        DryRunClock::deserialize(serde::de::value::StrDeserializer::<
                            serde::de::value::Error,
                        >::new(value))
                    })
                    .map_err(|error| {
                        format!("decoding dry-run clock for distributed preflight: {error}")
                    })?
                    .is_virtual()
            }
            _ => false,
        };
        crate::kernel::worker_group_origin::preflight_worker_group_shared_origin(
            uses_virtual_clock,
        )
        .map_err(|error| error.to_string())?;
    }
    verify_recorded_corpus_digest(run, source_overrides)?;
    let Some(RecordedAgentPreflightSource { graph, source }) =
        recorded_agent_preflight_source(run, source_overrides)?
    else {
        return Ok(());
    };
    let corpus = aiperf_workloads::graph::recorded_agent::discover_recorded_agent_input(
        graph.replay_root.as_deref(),
        source,
    )
    .map_err(|error| format!("resolving distributed replay recipes: {error}"))?;
    let runtime = aiperf_workloads::graph::tools::DockerCliRuntime::new(
        aiperf_core::clock::real_clock::RealClock::new(),
    );
    for trace in corpus.traces {
        let Some(identity) = trace.identity.as_ref() else {
            continue;
        };
        let environment = aiperf_workloads::graph::recorded_agent::resolve_recorded_environment(
            identity,
            &trace.recording.metadata,
            aiperf_workloads::graph::recorded_agent::RecordedEnvironmentRequest {
                pinch_image: graph.pinch_image.as_deref().unwrap_or_default(),
                tool_image: graph.tool_image.as_deref(),
                is_scenario: false,
                lifecycle: aiperf_workloads::graph::tools::ContainerLifecycleBounds::from_seconds(
                    graph.container_stop_timeout_seconds,
                    graph.session_close_grace_seconds,
                )
                .map_err(|error| {
                    format!("resolving replay container lifecycle deadlines: {error}")
                })?,
                command_timeout:
                    aiperf_workloads::graph::tools::CommandTimeoutOverride::from_seconds(
                        graph.command_timeout_seconds,
                    )
                    .map_err(|error| {
                        format!("resolving the replay per-command deadline: {error}")
                    })?,
                allow_host_tools: graph.allow_host_tools.unwrap_or(false),
            },
        )
        .map_err(|error| format!("resolving replay recipe for {}: {error}", trace.trace_id))?;
        if environment.backend == aiperf_workloads::graph::tools::ToolExecutionBackend::Local {
            continue;
        }
        aiperf_workloads::graph::tools::preflight_docker_sandbox(&runtime, &environment)
            .await
            .map_err(|error| {
                format!(
                    "worker group replay preflight for {}: {error}",
                    trace.trace_id
                )
            })?;
    }
    Ok(())
}

/// Await a named controller-owned phase gate over the distributed phaser.
///
/// Local waiters share one host-owned subscription and replay/live fan-out.
pub async fn await_controller_phase_advance(phase: &str) -> Result<()> {
    let phase = phase.to_owned();
    worker_group_host()?
        .run(move |session| Box::pin(async move { session.await_phase(Some(&phase)).await }))
        .await
}

/// Read the all-group maximum post-END budget published at warmup START.
pub async fn controller_warmup_budget(phase_name: &str) -> Result<i64> {
    let phase_name = phase_name.to_owned();
    worker_group_host()?
        .run(move |session| Box::pin(async move { session.warmup_budget(&phase_name).await }))
        .await
}

/// Connect this worker group's end of the controller-owned credit lane.
///
/// `Ok(None)` when this process is not a controller child (no controller
/// address, or no worker-group partition env): it keeps its existing autonomous
/// execution path. Everything else fails closed — a controller child that
/// cannot bind the lane must not fall back to running its own schedule, because
/// the controller would then issue credits nobody executes while this group
/// measured a second, uncoordinated workload.
///
/// Velo handlers and outbound sends run on the process host. Only bounded channel
/// handles return here; the !Send consumer is constructed on the execution LocalSet.
pub async fn connect_credit_work_source(
    worker_slots: u32,
) -> Result<Option<std::rc::Rc<dyn aiperf_workloads::scheduling::credit_work::CreditWorkSource>>> {
    use crate::distributed::credit::consumer::CreditLaneWorkSource;
    if std::env::var(DISTRIBUTED_CONTROLLER_ADDR_ENV).is_err() {
        return Ok(None);
    }
    let Some(partition) = ModuloWorkerGroupPartition::from_env() else {
        return Ok(None);
    };
    let worker_group_id = partition.worker_group_id();
    let (commands, events, credit_flow) = worker_group_host()?
        .run(|session| Box::pin(async move { session.credit_handles() }))
        .await?;
    if let Some(binding) = &credit_flow {
        binding.validate()?;
        binding.plan.validate_slots(worker_slots)?;
    }
    // The lane's own timeline. A router tick must be comparable with the
    // controller's, and every other clock in this process is built from the
    // same monotonic real-clock anchor.
    let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> =
        aiperf_core::clock::RealClock::from_anchor(aiperf_core::clock::RealClockAnchor::now());
    tracing::info!(
        component = "distributed_credit",
        worker_group_id,
        worker_slots,
        "worker group bound its controller-owned credit lane"
    );
    Ok(Some(std::rc::Rc::new(
        CreditLaneWorkSource::new(worker_group_id, worker_slots, clock, commands, events)
            .with_run_liveness(
                aiperf_workloads::scheduling::credit_work::heartbeat_interval_ns_from_env(),
            ),
    )))
}

/// Resolve actual issuer widths on the run host, retaining cancellation inside its task.
pub async fn resolve_marker_floors(
    benchmark_id: &str,
    worker_slots: u32,
    cancellation: aiperf_core::clock::cancellation::RunCancellation,
) -> Result<aiperf_core::model::distributed::marker_frontier::ResolvedMarkerFloors> {
    let benchmark_id = benchmark_id.to_owned();
    worker_group_host()?
        .run(move |session| {
            Box::pin(async move {
                Ok(session
                    .client()?
                    .resolve_marker_floors(
                        benchmark_id,
                        session.worker_group_id,
                        worker_slots,
                        cancellation,
                    )
                    .await?)
            })
        })
        .await
}

/// Send a named per-worker-group phase signal back to the controller over the distributed control
/// transport.
pub async fn send_controller_phase_signal(
    phase: &str,
    signal: crate::distributed::transport::WorkerGroupPhaseSignal,
) -> Result<()> {
    use crate::distributed::{WorkerGroupClient, WorkerGroupMessage};
    let phase = phase.to_owned();
    worker_group_host()?
        .run(move |session| {
            Box::pin(async move {
                session
                    .client()?
                    .send(&WorkerGroupMessage::PhaseSignal {
                        worker_group_id: session.worker_group_id,
                        phase,
                        signal,
                    })
                    .await?;
                Ok(())
            })
        })
        .await
}

/// Build this worker group's owned dataset index and dispatch its owned slice. When
/// `AIPERF_DISTRIBUTED_DATASET_FANOUT` is set, the controller has broadcast the dataset's
/// request-ids; the worker group subscribes over velo (replay-on-attach → its full owned shard),
/// builds an index keyed by request_id filtered to its round-robin owned positions
/// using O(1/N) RAM, and issues each request exactly once through `DispatchTracker`.
/// A distribution miss fails the run. The function is a no-op when the flag is unset.
pub async fn verify_dataset_fanout() -> Result<()> {
    use crate::distributed::dispatch_state::{DispatchDecision, DispatchTracker};
    use crate::distributed::transport::dataset_velo::DatasetClient;
    use anyhow::Context;

    let enabled = matches!(
        std::env::var(crate::distributed::controller::DISTRIBUTED_DATASET_FANOUT_ENV)
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "on" | "yes" | "pull"
    );
    if !enabled {
        return Ok(());
    }
    let partition = ModuloWorkerGroupPartition::from_env()
        .context("dataset fan-out: worker group has no partition env")?;
    let worker_group_id = partition.worker_group_id() as u64;
    let worker_group_count = partition.worker_group_count() as u64;

    let index = worker_group_host()?
        .run(move |session| {
            Box::pin(async move {
                DatasetClient::build_owned_index(
                    session.velo.clone(),
                    session.controller.peer(),
                    partition.worker_group_id(),
                    &session.guard,
                    move |id| partition.owns(id),
                    session.pull_engine.as_ref(),
                )
                .await
                .map_err(|error| anyhow::anyhow!("dataset fan-out build index: {error}"))
            })
        })
        .await?;

    // `DispatchTracker` enforces exactly-once issue and counts missing payloads.
    let mut tracker = DispatchTracker::new();
    let mut ok_2xx: u64 = 0;
    for id in index.owned_ids() {
        match tracker.on_issue(id, &index) {
            DispatchDecision::Issue(payload) => {
                let wire: crate::distributed::dispatch_state::WireRequest =
                    rmp_serde::from_slice(&payload)
                        .map_err(|error| anyhow::anyhow!("decode WireRequest {id}: {error}"))?;
                match http_post_json(&wire.url, wire.body).await {
                    Ok(status) if (200..300).contains(&status) => ok_2xx += 1,
                    Ok(status) => {
                        tracing::warn!(request_id = id, status, "controlled-issue non-2xx")
                    }
                    Err(error) => {
                        tracing::warn!(request_id = id, error = %error, "controlled-issue send failed")
                    }
                }
                tracker.on_complete(id);
            }
            other => tracing::warn!(request_id = id, ?other, "unexpected dispatch decision"),
        }
    }
    tracing::info!(
        worker_group_id,
        worker_group_count,
        owned = index.len(),
        issued = tracker.issued(),
        completed = tracker.completed(),
        dispatched_2xx = ok_2xx,
        misses = tracker.distribution_misses(),
        "ControlledIssuer: dispatched this worker group's owned shard from the fan-out index"
    );
    anyhow::ensure!(
        tracker.distribution_misses() == 0,
        "dataset fan-out delivered incompletely: {} distribution misses on worker group {worker_group_id}",
        tracker.distribution_misses()
    );
    Ok(())
}

/// Minimal HTTP/1.1 POST of `body` (as `application/json`) to `url`, returning the
/// response status code. Off the per-request measurement hot path (this is the
/// controlled-issue dispatch of a worker group's owned shard), so a raw hyper client is
/// sufficient and no `Clock` is threaded.
async fn http_post_json(url: &str, body: Vec<u8>) -> anyhow::Result<u16> {
    use anyhow::Context;
    let rest = url
        .strip_prefix("http://")
        .context("controlled-issue URL must be http://")?;
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    let (host, port) = match authority.rsplit_once(':') {
        Some((host, port)) => (host, port.parse::<u16>().unwrap_or(80)),
        None => (authority, 80),
    };
    let stream = tokio::net::TcpStream::connect((host, port))
        .await
        .with_context(|| format!("connect {host}:{port}"))?;
    let io = hyper_util::rt::TokioIo::new(stream);
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
        .await
        .context("http1 handshake")?;
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let request = hyper::Request::builder()
        .method(hyper::Method::POST)
        .uri(path)
        .header(hyper::header::HOST, authority)
        .header(hyper::header::CONTENT_TYPE, "application/json")
        .body(http_body_util::Full::new(bytes::Bytes::from(body)))
        .context("build request")?;
    let response = sender.send_request(request).await.context("send request")?;
    Ok(response.status().as_u16())
}

/// A worker group's terminal partition, captured at the point in the finalize where its
/// contents are correct but shipped only once the worker group's artifact files are on disk.
///
/// Defined in [`crate::distributed_hooks`] (not here) because that module compiles
/// unconditionally and the [`DistributedExecutionHooks`](crate::kernel::distributed_hooks::DistributedExecutionHooks)
/// seam's call sites need the type regardless of which crate provides the hooks.
pub(crate) use crate::kernel::distributed_hooks::WorkerGroupPartitionPayload;

/// Owns the terminal worker-group Velo session while its native OTLP lane awaits release.
pub struct WorkerGroupOtelDrainRelease {
    worker_group_id: u32,
    #[cfg(debug_assertions)]
    wait_started: Option<tokio::sync::oneshot::Sender<()>>,
    release: Option<tokio::sync::oneshot::Receiver<()>>,
    complete: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<Result<()>>>,
}

fn report_release_timeout(
    timeout: std::time::Duration,
    has_artifact_upload_barrier: bool,
) -> std::time::Duration {
    if has_artifact_upload_barrier {
        timeout.saturating_add(crate::distributed::artifact_shipping::artifact_upload_timeout())
    } else {
        timeout
    }
}

impl WorkerGroupOtelDrainRelease {
    /// Wait for the authenticated controller report-commit release. A timeout returns
    /// `false`: telemetry is incomplete, but the already-shipped partition remains valid.
    pub async fn await_report_commit(
        &mut self,
        timeout: std::time::Duration,
        has_artifact_upload_barrier: bool,
    ) -> Result<bool> {
        // Only an actual upload barrier can delay the controller's report commit.
        // Shared-filesystem and no-artifact paths retain the caller's budget.
        let timeout = report_release_timeout(timeout, has_artifact_upload_barrier);
        let release = self
            .release
            .take()
            .ok_or_else(|| anyhow::anyhow!("native OTLP report release was already received"))?;
        #[cfg(debug_assertions)]
        let waiting = async {
            if let Some(started) = self.wait_started.take() {
                let _ = started.send(());
            }
            release.await
        };
        #[cfg(not(debug_assertions))]
        let waiting = release;
        match tokio::time::timeout(timeout, waiting).await {
            Ok(result) => result.map(|()| true).map_err(|_| {
                anyhow::anyhow!("controller closed the native OTLP report-release channel")
            }),
            Err(_) => {
                tracing::warn!(
                    worker_group_id = self.worker_group_id,
                    telemetry_incomplete = true,
                    timeout_seconds = timeout.as_secs_f64(),
                    "native OTLP report release exceeded its budget; abandoning this group's telemetry tail"
                );
                // Dropping the timed-out receiver makes the shipping thread observe
                // the closed channel and return without acknowledging, tearing down
                // the terminal session.
                self.complete.take();
                if let Some(thread) = self.thread.take() {
                    tokio::task::spawn_blocking(move || {
                        thread.join().map_err(|_| {
                            anyhow::anyhow!("worker group native OTLP ship thread panicked")
                        })?
                    })
                    .await
                    .map_err(|error| {
                        anyhow::anyhow!("joining worker group native OTLP ship thread: {error}")
                    })??;
                }
                Ok(false)
            }
        }
    }

    /// Send the authenticated drain acknowledgement and join the terminal transport thread.
    pub async fn acknowledge_drained(mut self) -> Result<()> {
        self.complete
            .take()
            .ok_or_else(|| anyhow::anyhow!("native OTLP drain completion was already sent"))?
            .send(())
            .map_err(|_| {
                anyhow::anyhow!("terminal Velo session closed before native OTLP drain completion")
            })?;
        let thread = self
            .thread
            .take()
            .ok_or_else(|| anyhow::anyhow!("native OTLP terminal transport thread is missing"))?;
        tokio::task::spawn_blocking(move || {
            thread
                .join()
                .map_err(|_| anyhow::anyhow!("worker group native OTLP ship thread panicked"))?
        })
        .await
        .map_err(|error| anyhow::anyhow!("joining worker group native OTLP ship thread: {error}"))?
    }
}

async fn terminal_otel_drain_authorized(
    worker_group_id: u32,
    report_commit: impl std::future::Future<Output = Result<()>>,
    mut release_sender: tokio::sync::oneshot::Sender<()>,
    complete_receiver: tokio::sync::oneshot::Receiver<()>,
) -> Result<bool> {
    tokio::select! {
        biased;
        _ = release_sender.closed() => return Ok(false),
        result = report_commit => result?,
    }
    tracing::info!(
        worker_group_id,
        "received native OTLP report-commit release"
    );
    if release_sender.send(()).is_err() {
        return Ok(false);
    }
    Ok(complete_receiver.await.is_ok())
}

/// Environment variable carrying the run plan's exact-record capture decision to a
/// worker group. Set by the controller when the resolved
/// [`ExportCapturePlan`](aiperf_results::export::capture::ExportCapturePlan) reports
/// `requires_exact_records`; absent means "bundle only".
pub const DISTRIBUTED_CAPTURE_EXACT_RECORDS_ENV: &str = "AIPERF_DISTRIBUTED_CAPTURE_EXACT_RECORDS";

/// Whether this worker group's environment asks it to ship its exact-record chunk stream.
///
/// Only the chunk stream is gated: the closing bundle is unconditional, because
/// its absence is the controller's only signal that a worker group never reported.
fn capture_exact_records_requested() -> bool {
    std::env::var(DISTRIBUTED_CAPTURE_EXACT_RECORDS_ENV)
        .is_ok_and(|value| matches!(value.as_str(), "1" | "true" | "TRUE"))
}

fn retained_records_heartbeat(
    records: &[aiperf_core::model::metrics::RecordIngest],
    run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities,
    epoch_ns: i64,
) -> aiperf_core::model::distributed::heartbeat::MetricsHeartbeat {
    use aiperf_core::model::distributed::heartbeat::{
        HeartbeatAccumulator, HeartbeatCounters, HeartbeatSaturation,
    };
    let mut heartbeat = HeartbeatAccumulator::new();
    let mut counters = HeartbeatCounters::default();
    for record in records {
        crate::kernel::heartbeat_lane::observe_counters(&mut counters, record);
        let _ =
            crate::kernel::heartbeat_lane::observe_ingest(&mut heartbeat, record, run_capabilities);
    }
    heartbeat.snapshot(epoch_ns, counters, HeartbeatSaturation::default())
}

/// Ships a worker group's final records-shard partition + heartbeat to the controller over
/// velo, when this process is a worker group (the controller coordinate is set).
#[derive(Debug)]
pub struct WorkerGroupRecordsShipper {
    worker_group_id: u32,
    /// Whether the run plan's capture decision asked this worker group for exact records.
    /// The closing bundle ships regardless; only the chunk stream is gated.
    capture_exact_records: bool,
}

impl WorkerGroupRecordsShipper {
    /// Builds a shipper when the controller coordinate and worker group partition env vars
    /// are set, else `None` (the ordinary single-process path). A configured worker group
    /// fails when its private process bootstrap has not been installed.
    pub fn from_env() -> Result<Option<Self>> {
        let Some(partition) = ModuloWorkerGroupPartition::from_env() else {
            return Ok(None);
        };
        let worker_group_id = partition.worker_group_id();
        // The coordinate is validated (set and non-empty) but not retained: the
        // shipping path re-derives its endpoint from the process bootstrap's own
        // credentials, never from this env string.
        if Self::ship_target(std::env::var(DISTRIBUTED_CONTROLLER_ADDR_ENV).ok()).is_none() {
            return Ok(None);
        }
        crate::distributed::run_bootstrap::process_worker_bootstrap()?;
        Ok(Some(Self {
            worker_group_id,
            capture_exact_records: capture_exact_records_requested(),
        }))
    }

    /// Returns the controller's terminal partition coordinate.
    fn ship_target(controller_coordinate: Option<String>) -> Option<String> {
        controller_coordinate.filter(|coordinate| !coordinate.is_empty())
    }

    /// The worker group's identifier.
    pub fn worker_group_id(&self) -> u32 {
        self.worker_group_id
    }

    /// Forward a live checkpoint stream on one dedicated authenticated runtime.
    /// Every frame is acknowledged before the next queued row is processed.
    pub(crate) fn ship_request_checkpoint_stream(
        &self,
        receiver: flume::Receiver<crate::distributed::request_checkpoint::CheckpointCommand>,
    ) -> Result<()> {
        use crate::distributed::WorkerGroupClient as _;
        let worker_group_id = self.worker_group_id;
        let host = worker_group_host()?;
        crate::distributed::request_checkpoint::run_checkpoint_transport(
            worker_group_id,
            receiver,
            move |message| {
                host.blocking(move |session| {
                    Box::pin(async move {
                        session.client()?.send(&message).await.map_err(|error| {
                            anyhow::anyhow!(
                                "worker group {worker_group_id} ship request checkpoint: {error}"
                            )
                        })
                    })
                })
            },
        )
    }

    /// Ship a partition captured earlier in the finalize by
    /// [`WorkerGroupPartitionPayload`], dispatching to `ship_records_inner` or
    /// `ship_store_inner` by shape.
    pub fn ship_payload(&self, payload: WorkerGroupPartitionPayload) -> Result<()> {
        self.ship_payload_inner(payload, false).map(|_| ())
    }

    pub(crate) fn ship_payload_waiting_for_report_commit(
        &self,
        payload: WorkerGroupPartitionPayload,
    ) -> Result<WorkerGroupOtelDrainRelease> {
        self.ship_payload_inner(payload, true)?.ok_or_else(|| {
            anyhow::anyhow!("native OTLP terminal ship did not retain a report-release session")
        })
    }

    fn ship_payload_inner(
        &self,
        payload: WorkerGroupPartitionPayload,
        waits_for_report_commit: bool,
    ) -> Result<Option<WorkerGroupOtelDrainRelease>> {
        let (payload, accuracy) = match payload {
            WorkerGroupPartitionPayload::Accuracy {
                partition,
                accuracy,
            } => (*partition, Some(*accuracy)),
            payload => (payload, None),
        };
        match payload {
            WorkerGroupPartitionPayload::Accuracy { .. } => {
                anyhow::bail!("nested accuracy partition custody")
            }
            WorkerGroupPartitionPayload::Records {
                records,
                run_capabilities,
                gpu_telemetry,
                server_metrics,
                epoch_ns,
                graph_supplement,
                graph_allocation,
                expected_replay_traces,
                network_rtt_ns,
                probe_rtt_summary,
                spans,
                media_counters,
                phase_lifecycle,
                phase_errors,
                media_distributions,
                branch_stats,
            } => self.ship_records_inner(
                records,
                run_capabilities,
                gpu_telemetry,
                server_metrics,
                epoch_ns,
                graph_supplement.map(|phase| {
                    aiperf_workloads::graph::supplement::GraphWorkerGroupSupplement::from_phase(
                        self.worker_group_id,
                        phase,
                    )
                    .with_expected_traces(expected_replay_traces)
                }),
                network_rtt_ns,
                probe_rtt_summary,
                spans,
                waits_for_report_commit,
                accuracy,
                graph_allocation,
                media_counters,
                phase_lifecycle,
                phase_errors,
                media_distributions,
                branch_stats,
            ),
            WorkerGroupPartitionPayload::Store {
                store,
                error_summary,
                gpu_telemetry,
                server_metrics,
                counters,
                epoch_ns,
                graph_supplement,
                graph_allocation,
                expected_replay_traces,
                network_rtt_ns,
                probe_rtt_summary,
                spans,
                media_counters,
                phase_lifecycle,
                phase_errors,
                media_distributions,
                branch_stats,
            } => self.ship_store_inner(
                store,
                error_summary,
                gpu_telemetry,
                server_metrics,
                counters,
                epoch_ns,
                graph_supplement.map(|phase| {
                    aiperf_workloads::graph::supplement::GraphWorkerGroupSupplement::from_phase(
                        self.worker_group_id,
                        phase,
                    )
                    .with_expected_traces(expected_replay_traces)
                }),
                network_rtt_ns,
                probe_rtt_summary,
                spans,
                waits_for_report_commit,
                accuracy,
                graph_allocation,
                media_counters,
                phase_lifecycle,
                phase_errors,
                media_distributions,
                branch_stats,
            ),
        }
    }

    /// Builds this worker group's terminal heartbeat from its final records and ships the
    /// records-shard partition + heartbeat to the controller (the RETAIN path). Shared
    /// by the scheduled and graph worker group paths, which differ only in how they derive
    /// `records` and the run-span `epoch_ns`. One end-of-run aggregate (not a
    /// per-tick snapshot); saturation is zero (the run has drained).
    ///
    /// Blocking by design (called once, off the hot path). The velo async work runs
    /// on a dedicated thread + runtime so it never touches the caller's
    /// (possibly `current_thread`) execute runtime.
    ///
    /// `network_rtt_ns` is this worker group's resolved RTT and `probe_rtt_summary`
    /// the probes behind it when measured; the controller stamps every one of these
    /// records with the group's effective (possibly host-pooled) RTT while merging.
    #[allow(clippy::too_many_arguments)]
    fn ship_records_inner(
        &self,
        records: Vec<aiperf_core::model::metrics::RecordIngest>,
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities,
        gpu_telemetry: aiperf_results::gpu_telemetry::accumulator::GpuTelemetryWireState,
        server_metrics: aiperf_results::server_metrics::ServerMetricsWireState,
        epoch_ns: i64,
        graph_supplement: Option<aiperf_workloads::graph::supplement::GraphWorkerGroupSupplement>,
        network_rtt_ns: Option<f64>,
        probe_rtt_summary: Option<aiperf_core::model::distributed::network_rtt::ProbeRttSummary>,
        spans: crate::kernel::distributed_hooks::PartitionSpans,
        waits_for_report_commit: bool,
        accuracy: Option<aiperf_core::model::metrics::accuracy::AccuracyPartition>,
        graph_allocation: Option<aiperf_workloads::graph::placement::PreparedGraphAllocation>,
        media_counters: Option<aiperf_core::model::metrics::report::MediaFetchCounters>,
        phase_lifecycle: Option<
            aiperf_core::model::metrics::phase_lifecycle::TerminalPhaseLifecycleFacts,
        >,
        phase_errors: Option<
            Vec<aiperf_core::model::metrics::phase_errors::TerminalPhaseErrorGroup>,
        >,
        media_distributions: Option<
            aiperf_core::model::metrics::media_fetch::MediaFetchDistributions,
        >,
        branch_stats: Option<aiperf_core::model::report::report_output::BranchStats>,
    ) -> Result<Option<WorkerGroupOtelDrainRelease>> {
        use crate::distributed::{RecordsShardPartition, WorkerGroupMessage};

        let heartbeat = retained_records_heartbeat(&records, run_capabilities, epoch_ns);
        // Build the capture frames before the records move into the partition. The
        // chunk stream is gated on the run plan's capture decision; the closing
        // bundle is unconditional, so the controller can always tell "this worker group had
        // nothing" from "this worker group never reported".
        let capture_bytes = if self.capture_exact_records {
            serde_json::to_vec(&records)
                .context("serializing worker group exact records for capture")?
        } else {
            Vec::new()
        };
        let capture = self
            .capture_messages(
                self.capture_exact_records,
                &capture_bytes,
                crate::distributed::FoldedProjection::Absent,
                crate::distributed::FoldedProjection::Absent,
                replay_terminal_evidence(graph_supplement.as_ref()),
            )
            .map_err(|error| anyhow::anyhow!("building worker group capture frames: {error}"))?;
        let mut partition = RecordsShardPartition::new(self.worker_group_id, records)
            .with_gpu_telemetry(gpu_telemetry)
            .with_server_metrics(server_metrics)
            .with_network_rtt_ns(network_rtt_ns)
            .with_probe_rtt_summary(probe_rtt_summary)
            .with_spans(spans)
            .with_accuracy(accuracy)
            .with_graph_allocation(graph_allocation)
            .with_media_counters(media_counters)
            .with_phase_lifecycle(phase_lifecycle)
            .with_phase_errors(phase_errors)
            .with_media_distributions(media_distributions)
            .with_branch_stats(branch_stats);
        if let Some(supplement) = graph_supplement {
            partition = partition.with_graph_supplement(supplement);
        }
        self.ship(
            heartbeat,
            WorkerGroupMessage::Partition(Box::new(partition)),
            capture,
            waits_for_report_commit,
        )
    }

    /// Ships this worker group's folded exact column store with a counters-only heartbeat.
    /// Exact-fold mode retains no per-record data, so it has no record
    /// `Vec` to ship — it ships the folded store instead, which the controller appends
    /// across worker groups (`merge_store_partitions`) into the merged report.
    ///
    /// The heartbeat carries EXACT counters (`issued`/`completed`/`errored`, supplied by
    /// the caller from canonical all-phase eligible metric outcomes)
    /// but EMPTY latency sketches: the fold dropped the per-record TTFT/ITL/latency
    /// samples the sketches need. The heartbeat is a live-lane diagnostic; the
    /// authoritative percentiles come from the merged store, so empty sketches are honest
    /// rather than a fidelity loss. The counters keep the controller's
    /// `distributed-heartbeat.json` sidecar populated.
    ///
    /// `store`'s rows are unstamped. `network_rtt_ns` is this worker group's resolved
    /// RTT and `probe_rtt_summary` the probes behind it when measured; the controller
    /// stamps the rows with the group's effective (possibly host-pooled) RTT.
    #[allow(clippy::too_many_arguments)]
    fn ship_store_inner(
        &self,
        store: aiperf_results::metrics::store::ColumnStore,
        error_summary: indexmap::IndexMap<
            aiperf_core::model::metrics::accumulator::ErrorSummaryKey,
            aiperf_core::model::metrics::accumulator::ErrorSummaryEntry,
        >,
        gpu_telemetry: aiperf_results::gpu_telemetry::accumulator::GpuTelemetryWireState,
        server_metrics: aiperf_results::server_metrics::ServerMetricsWireState,
        counters: crate::distributed::HeartbeatCounters,
        epoch_ns: i64,
        graph_supplement: Option<aiperf_workloads::graph::supplement::GraphWorkerGroupSupplement>,
        network_rtt_ns: Option<f64>,
        probe_rtt_summary: Option<aiperf_core::model::distributed::network_rtt::ProbeRttSummary>,
        spans: crate::kernel::distributed_hooks::PartitionSpans,
        waits_for_report_commit: bool,
        accuracy: Option<aiperf_core::model::metrics::accuracy::AccuracyPartition>,
        graph_allocation: Option<aiperf_workloads::graph::placement::PreparedGraphAllocation>,
        media_counters: Option<aiperf_core::model::metrics::report::MediaFetchCounters>,
        phase_lifecycle: Option<
            aiperf_core::model::metrics::phase_lifecycle::TerminalPhaseLifecycleFacts,
        >,
        phase_errors: Option<
            Vec<aiperf_core::model::metrics::phase_errors::TerminalPhaseErrorGroup>,
        >,
        media_distributions: Option<
            aiperf_core::model::metrics::media_fetch::MediaFetchDistributions,
        >,
        branch_stats: Option<aiperf_core::model::report::report_output::BranchStats>,
    ) -> Result<Option<WorkerGroupOtelDrainRelease>> {
        use crate::distributed::{
            ColumnStorePartition, HeartbeatAccumulator, HeartbeatSaturation, WorkerGroupMessage,
        };
        let heartbeat = HeartbeatAccumulator::new().snapshot(
            epoch_ns,
            counters,
            HeartbeatSaturation::default(),
        );
        // The fold path retains no per-record data, so it ships no exact-record
        // chunks. Its folded counters are the projection the controller can use.
        let folded_metrics = match serde_json::to_value(counters) {
            Ok(value) => crate::distributed::FoldedProjection::Present(value),
            Err(error) => {
                tracing::debug!(%error, "worker group folded counters not serializable for capture");
                crate::distributed::FoldedProjection::Absent
            }
        };
        let capture = self
            .capture_messages(
                false,
                &[],
                folded_metrics,
                crate::distributed::FoldedProjection::Absent,
                replay_terminal_evidence(graph_supplement.as_ref()),
            )
            .map_err(|error| anyhow::anyhow!("building worker group capture frames: {error}"))?;
        let mut partition = ColumnStorePartition::from_store(self.worker_group_id, store)
            .with_error_summary(error_summary)
            .with_gpu_telemetry(gpu_telemetry)
            .with_server_metrics(server_metrics)
            .with_network_rtt_ns(network_rtt_ns)
            .with_probe_rtt_summary(probe_rtt_summary)
            .with_spans(spans)
            .with_accuracy(accuracy)
            .with_graph_allocation(graph_allocation)
            .with_media_counters(media_counters)
            .with_phase_lifecycle(phase_lifecycle)
            .with_phase_errors(phase_errors)
            .with_media_distributions(media_distributions)
            .with_branch_stats(branch_stats);
        if let Some(supplement) = graph_supplement {
            partition = partition.with_graph_supplement(supplement);
        }
        self.ship(
            heartbeat,
            WorkerGroupMessage::StorePartition(Box::new(partition)),
            capture,
            waits_for_report_commit,
        )
    }

    /// Build this worker group's ordered capture frames for a completed run.
    ///
    /// `requests_exact_records` is the controller's capture decision, taken from
    /// the run plan's
    /// [`ExportCapturePlan`](aiperf_results::export::capture::ExportCapturePlan): when it is
    /// false the worker group emits no [`crate::distributed::transport::WorkerGroupMessage::CaptureChunk`] at all, and
    /// `exact_records` is not read. The closing
    /// [`crate::distributed::transport::WorkerGroupMessage::CaptureBundle`] is emitted unconditionally — including the
    /// all-[`crate::distributed::capture::FoldedProjection::Absent`] shape — because its absence is the
    /// controller's only signal that this worker group never reported.
    pub fn capture_messages(
        &self,
        requests_exact_records: bool,
        exact_records: &[u8],
        folded_metrics: crate::distributed::FoldedProjection<serde_json::Value>,
        folded_summary: crate::distributed::FoldedProjection<serde_json::Value>,
        replay_terminal_evidence: Option<crate::distributed::ReplayTerminalEvidence>,
    ) -> std::result::Result<
        Vec<crate::distributed::WorkerGroupMessage>,
        crate::distributed::CaptureTransferError,
    > {
        use crate::distributed::{
            DEFAULT_CHUNK_BYTES, WorkerGroupCaptureBundleV1, WorkerGroupMessage, chunk_payload,
        };

        let chunks = if requests_exact_records {
            chunk_payload(self.worker_group_id, exact_records, DEFAULT_CHUNK_BYTES)?
        } else {
            Vec::new()
        };
        let bundle = WorkerGroupCaptureBundleV1 {
            worker_group_id: self.worker_group_id,
            exact_chunk_count: chunks.len() as u32,
            exact_byte_length: chunks.iter().map(|chunk| chunk.byte_length).sum(),
            folded_metrics,
            folded_summary,
            replay_terminal_evidence,
        };
        let mut messages: Vec<WorkerGroupMessage> = chunks
            .into_iter()
            .map(|chunk| WorkerGroupMessage::CaptureChunk(Box::new(chunk)))
            .collect();
        messages.push(WorkerGroupMessage::CaptureBundle(Box::new(bundle)));
        Ok(messages)
    }

    /// Ships one heartbeat then one terminal partition message to the controller over a
    /// fresh, dedicated velo runtime. Shared by [`ship_records_inner`](Self::ship_records_inner) and
    /// [`ship_store_inner`](Self::ship_store_inner): they differ only in the heartbeat's sketches and
    /// whether the terminal message is a records or a store partition.
    ///
    /// Blocking by design (called once, off the hot path). The velo async work runs on a
    /// dedicated thread + runtime so it never touches the caller's (possibly
    /// `current_thread`) execute runtime.
    fn ship(
        &self,
        heartbeat: crate::distributed::MetricsHeartbeat,
        terminal: crate::distributed::WorkerGroupMessage,
        capture: Vec<crate::distributed::WorkerGroupMessage>,
        waits_for_report_commit: bool,
    ) -> Result<Option<WorkerGroupOtelDrainRelease>> {
        use crate::distributed::{WorkerGroupClient, WorkerGroupMessage};

        // Explicit trusted test opt-in on one authenticated worker slice. This
        // terminal-partition publication is the real report-commit boundary;
        // the later coordinator transaction has no lifecycle token in production.
        // Release builds contain no failure injection.
        #[cfg(debug_assertions)]
        if let Ok(group) = std::env::var("AIPERF_TEST_REPORT_COMMIT_FAIL_GROUP")
            && let Ok(group_id) = group.parse::<u32>()
            && group_id == self.worker_group_id
            && ModuloWorkerGroupPartition::from_env().is_some_and(|partition| {
                partition.worker_group_count() > 1 && partition.worker_group_id() == group_id
            })
        {
            anyhow::bail!(
                "report_commit_failed: trusted test report-commit failure before partition publication for worker group {group_id}"
            );
        }

        let worker_group_id = self.worker_group_id;

        if waits_for_report_commit {
            let (ready_sender, ready_receiver) = std::sync::mpsc::sync_channel(1);
            let (release_sender, release) = tokio::sync::oneshot::channel();
            let (complete, complete_receiver) = tokio::sync::oneshot::channel();
            #[cfg(debug_assertions)]
            let (wait_started, wait_started_receiver) = tokio::sync::oneshot::channel();
            let ship = move || -> Result<()> {
                worker_group_host()?.blocking(move |session| Box::pin(async move {
                    let mut client = session.client()?;
                    let report_commit = client
                        .register_report_committed_handler()
                        .map_err(|error| anyhow::anyhow!(
                            "worker group {worker_group_id} register report-commit handler: {error}"
                        ))?;
                    client
                        .send(&WorkerGroupMessage::Heartbeat {
                            worker_group_id,
                            heartbeat: Box::new(heartbeat),
                        })
                        .await
                        .map_err(|error| {
                            anyhow::anyhow!(
                                "worker group {worker_group_id} ship heartbeat: {error}"
                            )
                        })?;
                    client.send(&terminal).await.map_err(|error| {
                        anyhow::anyhow!("worker group {worker_group_id} ship partition: {error}")
                    })?;
                    for message in &capture {
                        client.send(message).await.map_err(|error| {
                            anyhow::anyhow!(
                                "worker group {worker_group_id} ship capture frame: {error}"
                            )
                        })?;
                    }
                    ready_sender.send(()).map_err(|_| {
                        anyhow::anyhow!(
                            "native OTLP caller stopped waiting for terminal partition shipment"
                        )
                    })?;
                    tracing::info!(
                        worker_group_id,
                        "waiting for native OTLP report-commit release"
                    );
                    let report_commit = async move {
                        #[cfg(debug_assertions)]
                        if std::env::var("AIPERF_TEST_OTEL_RELEASE_DELAY_GROUP")
                            .ok()
                            .and_then(|value| value.parse::<u32>().ok())
                            == Some(worker_group_id)
                            && ModuloWorkerGroupPartition::from_env().is_some_and(|partition| {
                                partition.worker_group_count() > 1
                                    && partition.worker_group_id() == worker_group_id
                            })
                        {
                            let _ = wait_started_receiver.await;
                            tracing::warn!(worker_group_id, "trusted test: delaying OTLP report release by 31 seconds after wait starts");
                            tokio::time::sleep(std::time::Duration::from_secs(31)).await;
                        }
                        report_commit.await.map_err(|_| {
                            anyhow::anyhow!("controller closed the native OTLP report-release channel")
                        })
                    };
                    if !terminal_otel_drain_authorized(
                        worker_group_id, report_commit, release_sender, complete_receiver,
                    ).await? {
                        return Ok(());
                    }
                    client
                        .send_otel_drain_complete(worker_group_id)
                        .await
                        .map_err(|error| anyhow::anyhow!(
                            "worker group {worker_group_id} acknowledge native OTLP drain: {error}"
                        ))
                }))
            };
            let thread = std::thread::Builder::new()
                .name(format!("aiperf-wg-ship-{worker_group_id}"))
                .spawn(ship)
                .context("spawning worker group partition ship thread")?;
            match ready_receiver.recv() {
                Ok(()) => Ok(Some(WorkerGroupOtelDrainRelease {
                    worker_group_id,
                    #[cfg(debug_assertions)]
                    wait_started: Some(wait_started),
                    release: Some(release),
                    complete: Some(complete),
                    thread: Some(thread),
                })),
                Err(_) => thread
                    .join()
                    .map_err(|_| {
                        anyhow::anyhow!(
                            "worker group {} native OTLP ship thread panicked",
                            self.worker_group_id
                        )
                    })?
                    .map(|_| None),
            }
        } else {
            std::thread::Builder::new()
                .name(format!("aiperf-wg-ship-{worker_group_id}"))
                .spawn(move || -> Result<()> {
                    worker_group_host()?.blocking(move |session| {
                        Box::pin(async move {
                            let mut client = session.client()?;
                            client
                                .send(&WorkerGroupMessage::Heartbeat {
                                    worker_group_id,
                                    heartbeat: Box::new(heartbeat),
                                })
                                .await
                                .map_err(|error| {
                                    anyhow::anyhow!(
                                        "worker group {worker_group_id} ship heartbeat: {error}"
                                    )
                                })?;
                            client.send(&terminal).await.map_err(|error| {
                                anyhow::anyhow!(
                                    "worker group {worker_group_id} ship partition: {error}"
                                )
                            })?;
                            for message in &capture {
                                client.send(message).await.map_err(|error| {
                                    anyhow::anyhow!(
                                        "worker group {worker_group_id} ship capture frame: {error}"
                                    )
                                })?;
                            }
                            Ok(())
                        })
                    })
                })
                .context("spawning worker group partition ship thread")?
                .join()
                .map_err(|_| {
                    anyhow::anyhow!("worker group {} ship thread panicked", self.worker_group_id)
                })??;
            Ok(None)
        }
    }

    /// Sends one [`crate::distributed::transport::WorkerGroupMessage::LiveSnapshot`] and waits for the
    /// controller's admitted enqueue receipt on the shared process host.
    /// A successful local fire-send would only prove
    /// transport enqueue, not remote delivery. Blocking by design; called off
    /// the hot path by [`WorkerGroupLiveSnapshotProducer`]'s periodic loop.
    ///
    /// Sent in addition to — never in place of — the end-of-run heartbeat
    /// `Self::ship` sends: report assembly still depends on that
    /// terminal aggregate.
    pub fn send_live_snapshot(
        &self,
        snapshot: crate::distributed::worker_group::live::WorkerGroupLiveSnapshotV2,
    ) -> Result<()> {
        use crate::distributed::{WorkerGroupClient, WorkerGroupMessage};
        worker_group_host()?.blocking(move |session| {
            Box::pin(async move {
                session
                    .client()?
                    .send(&WorkerGroupMessage::LiveSnapshot(Box::new(snapshot)))
                    .await?;
                Ok(())
            })
        })
    }
}

/// Per-worker-group cadence, revision, and newest-unsent-value bookkeeping for
/// [`WorkerGroupLiveSnapshotV2`](crate::distributed::worker_group::live::WorkerGroupLiveSnapshotV2)
/// production.
///
/// Mirrors two already-landed patterns rather than reinventing either:
///
/// - Cadence gating mirrors
///   `crate::capture::execute::live_publisher::LivePublisherHandle::maybe_snapshot`
///   (`maybe_snapshot`): a snapshot is due once at least `live_interval` has elapsed
///   since the last one was produced. Unlike that shard-local publisher,
///   whose very first call only establishes a cadence baseline without
///   publishing, this producer's first [`observe`](Self::observe) call
///   always produces immediately (revision 0), matching the initial
///   registration snapshot every worker group must send as
///   soon as it starts reporting.
/// - Revision here always increments on every actual production — even when
///   `phases`/`accumulator` are byte-identical to the previous production —
///   because a worker-group live snapshot's revision is a staleness signal
///   ("still alive as of this tick"), not a change signal.
/// - Newest-unsent-value retention mirrors
///   `crate::kernel::event_writer::CoalescingSlot`'s single-slot
///   replacement, adapted to `Mutex` guarding rather than
///   that module's `RefCell`/lock-free-per-thread split: a worker group's
///   periodic-producer thread and the execution thread that supplies
///   updated phase/accumulator state are different OS threads here, unlike
///   `LivePublisherHandle`'s single-threaded shard fold.
pub struct WorkerGroupLiveSnapshotProducer {
    benchmark_id: String,
    worker_group_id: u32,
    live_interval_ns: i64,
    state: parking_lot::Mutex<LiveSnapshotProducerState>,
}

struct LiveSnapshotProducerState {
    /// Next revision to assign; increases by one on every snapshot actually
    /// produced, whether or not the underlying state changed.
    revision: u64,
    /// Clock time of the last snapshot actually produced, or `None` before
    /// the first call to [`WorkerGroupLiveSnapshotProducer::observe`].
    last_emitted_ns: Option<i64>,
    /// The single retained not-yet-sent snapshot, if any. A new production
    /// replaces whatever was retained here — at most one snapshot is ever
    /// pending at a time.
    pending: Option<crate::distributed::worker_group::live::WorkerGroupLiveSnapshotV2>,
}

impl LiveSnapshotProducerState {
    /// The cadence rule shared by [`WorkerGroupLiveSnapshotProducer::observe`]
    /// and its non-mutating [`is_due`](WorkerGroupLiveSnapshotProducer::is_due)
    /// query: due once `live_interval_ns` has elapsed since the last
    /// production, and always due before the first one.
    fn is_due(&self, now_ns: i64, live_interval_ns: i64) -> bool {
        match self.last_emitted_ns {
            None => true,
            Some(last) => now_ns.saturating_sub(last) >= live_interval_ns,
        }
    }
}

impl WorkerGroupLiveSnapshotProducer {
    /// Builds a producer for one worker group. The first
    /// [`observe`](Self::observe) call always produces the initial
    /// registration snapshot (revision 0) regardless of `live_interval`.
    pub fn new(benchmark_id: String, worker_group_id: u32, live_interval: Duration) -> Self {
        Self {
            benchmark_id,
            worker_group_id,
            live_interval_ns: i64::try_from(live_interval.as_nanos()).unwrap_or(i64::MAX),
            state: parking_lot::Mutex::new(LiveSnapshotProducerState {
                revision: 0,
                last_emitted_ns: None,
                pending: None,
            }),
        }
    }

    /// Offers the current local phase lifecycle state and mergeable metrics
    /// accumulator at `now_ns`. If this is the first call, or at least
    /// `live_interval` has elapsed since the last production, builds a new
    /// [`WorkerGroupLiveSnapshotV2`](crate::distributed::worker_group::live::WorkerGroupLiveSnapshotV2),
    /// assigns it the next revision, and retains it in the single unsent
    /// slot — replacing any snapshot still pending from a prior call that
    /// was never taken. Returns whether a snapshot was actually produced.
    pub fn observe(
        &self,
        now_ns: i64,
        phases: Vec<crate::distributed::worker_group::live::WorkerGroupPhaseStateV2>,
        accumulator: crate::distributed::worker_group::live::MergeableAccumulatorV2,
        records_folded: u64,
    ) -> bool {
        self.observe_inner(now_ns, phases, accumulator, records_folded, false)
    }

    /// Whether an observation offered at `now_ns` would be produced, without
    /// producing one. The first observation is always due.
    ///
    /// A caller uses this to skip materializing an observation the cadence
    /// would drop. It never reports not-due for an observation
    /// [`observe`](Self::observe) would produce: `last_emitted_ns` only
    /// advances, so a not-due reading stays not-due.
    pub fn is_due(&self, now_ns: i64) -> bool {
        self.state.lock().is_due(now_ns, self.live_interval_ns)
    }

    /// Produces a snapshot regardless of cadence.
    ///
    /// The runtime uses this for the final whole-worker-group observation so
    /// the best-effort live lane can converge before the terminal partition is
    /// shipped. Revision ordering and latest-only retention remain identical to
    /// ordinary cadence-gated observations.
    pub fn observe_final(
        &self,
        now_ns: i64,
        phases: Vec<crate::distributed::worker_group::live::WorkerGroupPhaseStateV2>,
        accumulator: crate::distributed::worker_group::live::MergeableAccumulatorV2,
        records_folded: u64,
    ) {
        self.observe_inner(now_ns, phases, accumulator, records_folded, true);
    }

    fn observe_inner(
        &self,
        now_ns: i64,
        phases: Vec<crate::distributed::worker_group::live::WorkerGroupPhaseStateV2>,
        accumulator: crate::distributed::worker_group::live::MergeableAccumulatorV2,
        records_folded: u64,
        force: bool,
    ) -> bool {
        let mut state = self.state.lock();
        if !force && !state.is_due(now_ns, self.live_interval_ns) {
            return false;
        }
        let revision = state.revision;
        state.revision += 1;
        state.last_emitted_ns = Some(now_ns);
        state.pending = Some(
            crate::distributed::worker_group::live::WorkerGroupLiveSnapshotV2 {
                protocol_version: 2,
                benchmark_id: self.benchmark_id.clone(),
                worker_group_id: self.worker_group_id,
                revision,
                observed_at_ns: now_ns,
                phases,
                accumulator,
                health: None,
                gpus: Vec::new(),
                stream_chunks_received: None,
                records_folded: Some(records_folded),
                // The sender thread attaches the newest completed census at send
                // time, next to the health sample.
                memory: None,
            },
        );
        true
    }

    /// Takes (and clears) the currently retained unsent snapshot, if any.
    /// The single-slot handoff a periodic sender loop drains before its next
    /// cadence tick.
    pub fn take_pending(
        &self,
    ) -> Option<crate::distributed::worker_group::live::WorkerGroupLiveSnapshotV2> {
        self.state.lock().pending.take()
    }
}

type LiveSnapshotSend = dyn Fn(crate::distributed::worker_group::live::WorkerGroupLiveSnapshotV2) -> Result<()>
    + Send
    + Sync;

#[derive(Default)]
struct LiveSnapshotSenderState {
    pending: Option<crate::distributed::worker_group::live::WorkerGroupLiveSnapshotV2>,
    observations_finished: bool,
    stopping: bool,
    stopped: bool,
}

/// Runtime-facing worker-group live publisher.
///
/// Execution callbacks only update the cadence producer and replace one
/// pending value under a short mutex. All authentication, connection, and
/// transport work runs on a dedicated OS thread, so a slow or unavailable
/// controller cannot stall request dispatch or phase progress. When transport
/// is slower than production, the pending slot keeps only the newest
/// cumulative observation.
pub(crate) struct WorkerGroupLiveSnapshotSession {
    producer: WorkerGroupLiveSnapshotProducer,
    control_drain:
        Option<std::sync::Arc<crate::distributed::worker_group::live::WorkerGroupControlDrain>>,
    /// Best-effort telemetry handoff: every critical section is a whole-field
    /// replacement, so the session's locks are non-poisoning `parking_lot`.
    sender_state: std::sync::Arc<(
        parking_lot::Mutex<LiveSnapshotSenderState>,
        parking_lot::Condvar,
    )>,
    sender_thread: parking_lot::Mutex<Option<std::thread::JoinHandle<()>>>,
    delivery_close_started: std::sync::atomic::AtomicBool,
    /// The group's latest live GPU table, attached to every later snapshot.
    gpus: parking_lot::Mutex<Vec<aiperf_core::protocol::runner_v2::event::GpuTelemetryGpuV2>>,
    /// The group's newest completed retained-structure census, attached to
    /// every later snapshot. Newest-only replacement; `None` until the
    /// group's admission census lands.
    memory: std::sync::Arc<
        parking_lot::Mutex<Option<aiperf_core::protocol::runner_v2::event::MemoryInventoryV2>>,
    >,
}

impl std::fmt::Debug for WorkerGroupLiveSnapshotSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkerGroupLiveSnapshotSession")
            .field("producer", &"<cadence state>")
            .field("sender_state", &"<latest-only slot>")
            .field("sender_thread", &"<redacted transport worker>")
            .finish()
    }
}

impl WorkerGroupLiveSnapshotSession {
    /// Builds a live publisher for the configured worker-group process.
    ///
    /// Returns `None` for ordinary single-process execution. A configured
    /// worker group fails closed when its authenticated process state is
    /// missing, matching [`WorkerGroupRecordsShipper::from_env`].
    pub(crate) fn from_env(benchmark_id: String, live_interval: Duration) -> Result<Option<Self>> {
        let Some(shipper) = WorkerGroupRecordsShipper::from_env()? else {
            return Ok(None);
        };
        let worker_group_id = shipper.worker_group_id();
        let sender = std::sync::Arc::new(move |snapshot| shipper.send_live_snapshot(snapshot));
        let mut session =
            Self::new_with_sender(benchmark_id, worker_group_id, live_interval, sender)?;
        session.control_drain = CONTROL_PHASE_REVISIONS.get().cloned();
        Ok(Some(session))
    }

    fn new_with_sender(
        benchmark_id: String,
        worker_group_id: u32,
        live_interval: Duration,
        sender: std::sync::Arc<LiveSnapshotSend>,
    ) -> Result<Self> {
        let sender_state = std::sync::Arc::new((
            parking_lot::Mutex::new(LiveSnapshotSenderState::default()),
            parking_lot::Condvar::new(),
        ));
        let thread_state = std::sync::Arc::clone(&sender_state);
        let memory = std::sync::Arc::new(parking_lot::Mutex::new(None));
        let thread_memory = std::sync::Arc::clone(&memory);
        let sender_thread = std::thread::Builder::new()
            .name(format!("aiperf-live-wg-{worker_group_id}"))
            .spawn(move || {
                let (state, ready) = &*thread_state;
                // Process health is sampled here, on the sender thread, so the
                // bounded `/proc` reads never run on the execution path. The
                // sampler measures CPU over real elapsed time between sends.
                let health_origin = std::time::Instant::now();
                let mut health = crate::capture::execute::live_presentation::ProcSampler::new(
                    crate::capture::execute::live_presentation::ProcTarget::CurrentProcess,
                );
                // The last snapshot actually sent, retained so the sender can
                // re-offer it as liveness evidence when no new observation is
                // produced. A worker group waiting at a phase-transition
                // barrier or uploading completed artifacts produces no records, so
                // without this resend the controller's last frame would age
                // past the stall timeout and a healthy group would be judged
                // dead. The resend keeps the revision unchanged: the controller
                // treats a same-revision frame as liveness without replacing
                // the stored snapshot, and any genuinely newer observation is
                // still accepted.
                let mut last_sent: Option<
                    crate::distributed::worker_group::live::WorkerGroupLiveSnapshotV2,
                > = None;
                loop {
                    let (snapshot, is_resend) = {
                        let mut state = state.lock();
                        let mut timed_out = false;
                        while state.pending.is_none() && !state.stopping {
                            if ready.wait_for(&mut state, live_interval).timed_out() {
                                timed_out = true;
                                break;
                            }
                        }
                        match state.pending.take() {
                            Some(snapshot) => (Some(snapshot), false),
                            None if state.stopping => (None, false),
                            None if timed_out => (last_sent.clone(), true),
                            None => (None, false),
                        }
                    };
                    let Some(mut snapshot) = snapshot else {
                        if is_resend {
                            // Nothing has been sent yet, so there is no state
                            // to re-offer; keep waiting for the first one.
                            continue;
                        }
                        break;
                    };
                    let sample = health.sample(
                        i64::try_from(health_origin.elapsed().as_nanos()).unwrap_or(i64::MAX),
                    );
                    snapshot.health = Some(
                        crate::distributed::worker_group::live::WorkerGroupHealthV2 {
                            cpu_percent: sample.cpu_percent,
                            rss_bytes: sample.rss_bytes,
                            read_chars: sample.read_chars,
                            write_chars: sample.write_chars,
                        },
                    );
                    // This process's streamed-response progress, sampled at
                    // send time next to health. The controller compares it per
                    // worker group so a restarted group's drop still reads as
                    // activity.
                    snapshot.stream_chunks_received =
                        Some(aiperf_core::model::exchange::measure::STREAM_PROGRESS.received());
                    // The newest completed census rides every later snapshot;
                    // censuses publish at admission/final, not per tick, so
                    // the clone is at most one bounded frame per send.
                    snapshot.memory = thread_memory.lock().clone();
                    // Retain the frame before handing it to the transport so a
                    // later liveness resend can re-offer it unchanged. A resend
                    // is already a clone of `last_sent`, so it is moved rather
                    // than cloned again; the next resend re-samples health from
                    // the retained frame.
                    if !is_resend {
                        last_sent = Some(snapshot.clone());
                    }
                    if let Err(error) = sender(snapshot) {
                        tracing::warn!(
                            worker_group_id,
                            error = %error,
                            "failed to send worker-group live snapshot; continuing benchmark"
                        );
                    }
                }
                let mut state = state.lock();
                state.stopped = true;
                ready.notify_all();
            })
            .context("spawning worker-group live snapshot sender")?;
        Ok(Self {
            producer: WorkerGroupLiveSnapshotProducer::new(
                benchmark_id,
                worker_group_id,
                live_interval,
            ),
            control_drain: None,
            sender_state,
            sender_thread: parking_lot::Mutex::new(Some(sender_thread)),
            delivery_close_started: std::sync::atomic::AtomicBool::new(false),
            gpus: parking_lot::Mutex::new(Vec::new()),
            memory,
        })
    }

    /// Offer the group's newest completed retained-structure census. The
    /// engine's own stream publishes `memory_inventory` at admission/final;
    /// here the newest census rides later live snapshots so the controller
    /// can re-publish it under the group's identity. Newest-only by census
    /// revision: a late or duplicate census never regresses the one already
    /// carried. Called from the execution path, so this is only a revision
    /// check and pointer swap under a short mutex.
    pub(crate) fn offer_memory(
        &self,
        memory: aiperf_core::protocol::runner_v2::event::MemoryInventoryV2,
    ) {
        let mut slot = self.memory.lock();
        if slot
            .as_ref()
            .is_some_and(|current| memory.revision <= current.revision)
        {
            return;
        }
        *slot = Some(memory);
    }

    /// Replace the group's latest live GPU table.
    pub(crate) fn offer_gpus(
        &self,
        gpus: Vec<aiperf_core::protocol::runner_v2::event::GpuTelemetryGpuV2>,
    ) {
        *self.gpus.lock() = gpus;
    }

    /// Whether an observation offered at `now_ns` would be published, without
    /// publishing one. A caller uses this to skip materializing an observation
    /// the cadence would drop.
    pub(crate) fn is_snapshot_due(&self, now_ns: i64) -> bool {
        self.producer.is_due(now_ns)
    }

    /// Track one offer's phase revisions for the controller's final-revision
    /// drain, without publishing a snapshot. Called for offers the cadence
    /// drops, so a non-due observation still advances the drain.
    pub(crate) fn note_phases(
        &self,
        phases: &[crate::distributed::worker_group::live::WorkerGroupPhaseStateV2],
        final_observation: bool,
    ) {
        let Some(revisions) = &self.control_drain else {
            return;
        };
        // PhaseRunner calls on_phase_start before checking cancellation or
        // starting ramps. The first nonempty observation is therefore the
        // actual issuance boundary, not earlier validation/preparation.
        if !phases.is_empty() {
            revisions.begin_execution();
        }
        revisions.observe(phases, final_observation);
    }

    pub(crate) fn offer_snapshot(
        &self,
        now_ns: i64,
        phases: Vec<crate::distributed::worker_group::live::WorkerGroupPhaseStateV2>,
        accumulator: crate::distributed::worker_group::live::MergeableAccumulatorV2,
        records_folded: u64,
        final_observation: bool,
    ) {
        self.note_phases(&phases, final_observation);
        if final_observation {
            self.producer
                .observe_final(now_ns, phases, accumulator, records_folded);
        } else if !self
            .producer
            .observe(now_ns, phases, accumulator, records_folded)
        {
            return;
        }
        let Some(mut snapshot) = self.producer.take_pending() else {
            return;
        };
        // Snapshots go out at most once per live interval, so copying the
        // small per-GPU table here is cheaper than sharing it across threads.
        snapshot.gpus = self.gpus.lock().clone();
        let (state, ready) = &*self.sender_state;
        let mut state = state.lock();
        if state.stopping || state.observations_finished {
            return;
        }
        state.pending = Some(snapshot);
        // Freeze measurement state, but retain the sender's unchanged-snapshot
        // liveness resends until artifact and terminal delivery has completed.
        state.observations_finished = final_observation;
        ready.notify_one();
    }

    /// Close once on successful terminal carriage or the run's fallback unwind.
    pub(crate) fn finish_delivery_once(&self) {
        if !self
            .delivery_close_started
            .swap(true, std::sync::atomic::Ordering::AcqRel)
        {
            self.finish_sender();
        }
    }

    pub(crate) fn finish_sender(&self) {
        let (state, ready) = &*self.sender_state;
        let mut state = state.lock();
        state.stopping = true;
        ready.notify_one();
        ready.wait_while_for(
            &mut state,
            |state| !state.stopped,
            Duration::from_millis(250),
        );
        let stopped = state.stopped;
        drop(state);
        let mut thread = self.sender_thread.lock();
        let sender_present = thread.is_some();
        let sender_finished = thread
            .as_ref()
            .is_some_and(std::thread::JoinHandle::is_finished);
        let sender_running = sender_present && !sender_finished;
        if !stopped && sender_running {
            tracing::warn!(
                target: "aiperf_engine::distributed::worker_group::live_snapshot_shutdown",
                worker_group_id = self.producer.worker_group_id,
                timeout_ms = 250_u64,
                "worker-group live snapshot sender did not stop within bounded shutdown; detaching sender thread"
            );
        }
        if (stopped || sender_finished)
            && let Some(thread) = thread.take()
            && thread.join().is_err()
        {
            tracing::warn!("worker-group live snapshot sender panicked during bounded shutdown");
        }
    }
}

impl Drop for WorkerGroupLiveSnapshotSession {
    fn drop(&mut self) {
        let (state, ready) = &*self.sender_state;
        let mut state = state.lock();
        state.stopping = true;
        ready.notify_one();
    }
}

/// Replay terminal evidence is meaningful only when the controller assigned one or more
/// recorded traces to this worker group. Generic graph receipts retain their v1-only shape.
fn replay_terminal_evidence(
    supplement: Option<&aiperf_workloads::graph::supplement::GraphWorkerGroupSupplement>,
) -> Option<crate::distributed::ReplayTerminalEvidence> {
    supplement
        .filter(|supplement| !supplement.expected_traces.is_empty())
        .map(crate::distributed::ReplayTerminalEvidence::from_supplement)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signal_shutdown_interrupts_a_stalled_inner_network_runtime() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::signal_shutdown_interrupts_a_stalled_inner_network_runtime"
            ),
            &[],
        ) {
            return;
        }
        use std::io::Read;
        let shutdown = aiperf_core::clock::cancellation::RunCancellation::new();
        install_worker_group_shutdown(shutdown.clone()).unwrap();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut byte = [0; 1];
            stream.read_exact(&mut byte).unwrap();
            ready_tx.send(()).unwrap();
            // Deliberately withhold response headers until cancellation closes TCP.
            stream.read_to_end(&mut Vec::new()).unwrap();
        });
        let transfer = std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(worker_transfer_until_shutdown(async move {
                use tokio::io::{AsyncReadExt, AsyncWriteExt};
                let mut stream = tokio::net::TcpStream::connect(address).await?;
                stream
                    .write_all(b"GET / HTTP/1.1\r\nHost: test\r\n\r\n")
                    .await?;
                let mut byte = [0; 1];
                stream.read_exact(&mut byte).await?;
                anyhow::Ok(())
            }))
        });
        ready_rx.recv().unwrap();
        shutdown.cancel();
        assert!(
            transfer
                .join()
                .unwrap()
                .unwrap_err()
                .to_string()
                .contains("shutdown")
        );
        server.join().unwrap();
    }

    #[test]
    fn admitted_port_preserves_ipv6_host_and_explicit_nat_overrides() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::admitted_port_preserves_ipv6_host_and_explicit_nat_overrides"
            ),
            &[],
        ) {
            return;
        }
        // SAFETY: isolated test child, no runtime or worker threads.
        unsafe {
            std::env::remove_var(DISTRIBUTED_ARTIFACT_ADDR_ENV);
            std::env::remove_var(DISTRIBUTED_ARTIFACT_PORT_ENV);
            std::env::remove_var(crate::distributed::controller::CONTROLLER_ARTIFACT_BIND_ENV);
            std::env::set_var(DISTRIBUTED_CONTROLLER_ADDR_ENV, "tcp://[fd00::1]:9500");
        }
        assert_eq!(
            admitted_artifact_authority(43123).as_deref(),
            Some("[fd00::1]:43123")
        );
        unsafe {
            std::env::set_var(DISTRIBUTED_ARTIFACT_PORT_ENV, "9711");
        }
        assert_eq!(
            admitted_artifact_authority(43123).as_deref(),
            Some("[fd00::1]:9711")
        );
        unsafe {
            std::env::remove_var(DISTRIBUTED_ARTIFACT_PORT_ENV);
            std::env::set_var(
                crate::distributed::controller::CONTROLLER_ARTIFACT_BIND_ENV,
                "0.0.0.0:9722",
            );
        }
        assert_eq!(
            admitted_artifact_authority(43123).as_deref(),
            Some("[fd00::1]:9722")
        );
        unsafe {
            std::env::set_var(DISTRIBUTED_ARTIFACT_ADDR_ENV, "proxy:8443");
        }
        assert_eq!(
            admitted_artifact_authority(43123).as_deref(),
            Some("proxy:8443")
        );
    }

    #[test]
    fn shipped_tokenizer_teardown_is_idempotent() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(module_path!(), "::shipped_tokenizer_teardown_is_idempotent"),
            &[],
        ) {
            return;
        }
        let landing = tempfile::tempdir().unwrap();
        let path = landing.path().to_owned();
        std::fs::write(path.join("tokenizer.json"), b"{}").unwrap();
        SHIPPED_TOKENIZER_LANDING.set(Arc::new(landing)).unwrap();
        cleanup_shipped_tokenizer_bundles();
        cleanup_shipped_tokenizer_bundles();
        assert!(!path.exists());
    }
    use crate::distributed::test_isolation::run_isolated_child_test;

    #[test]
    fn dataset_source_plan_keeps_controller_custody_off_the_upload_toggle() {
        // Controller-custodied sources ride the authenticated channel even with
        // per-record uploads disabled: the source channel resolves
        // independently of the upload toggle, so custody never degrades to a
        // shared-filesystem reopen of the authored path.
        assert_eq!(
            dataset_source_plan(false, true, false),
            DatasetSourcePlan::Channel(
                "imported recorded-agent session requires the authenticated admitted-source channel"
            ),
            "an imported recorded-agent session never falls back to the shared-FS read"
        );
        assert_eq!(
            dataset_source_plan(true, false, false),
            DatasetSourcePlan::Channel(
                "distributed agent source requires an authenticated admitted-source channel"
            ),
            "an agent task source never falls back to the shared-FS read"
        );
        // Upload authority alone keeps selecting the channel (unchanged behavior).
        assert_eq!(
            dataset_source_plan(false, false, true),
            DatasetSourcePlan::Channel(
                "worker group has artifact authority but no authenticated artifact channel"
            ),
            "an upload authority keeps selecting the channel"
        );
        // An ordinary dataset the controller does not custody keeps the
        // shared-filesystem read when uploads are disabled.
        assert_eq!(
            dataset_source_plan(false, false, false),
            DatasetSourcePlan::Unchanged,
            "an ordinary dataset keeps the shared-filesystem read with uploads off"
        );
    }

    #[test]
    fn velo_artifact_shipping_has_an_async_execution_boundary() {
        const CHILD_ENV: &str = "AIPERF_TEST_VELO_ARTIFACT_ASYNC_BOUNDARY";
        const TEST_NAME: &str = concat!(
            module_path!(),
            "::velo_artifact_shipping_has_an_async_execution_boundary"
        );
        use crate::distributed::partition::{WORKER_GROUP_COUNT_ENV, WORKER_GROUP_ID_ENV};
        if std::env::var_os(CHILD_ENV).is_none() {
            run_isolated_child_test(TEST_NAME, CHILD_ENV, |command| {
                command
                    .env_remove(WORKER_GROUP_ID_ENV)
                    .env_remove(WORKER_GROUP_COUNT_ENV)
                    .env_remove(DISTRIBUTED_CONTROLLER_ADDR_ENV);
            });
            return;
        }
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                ship_velo_artifacts_if_enabled(
                    std::path::Path::new("unused"),
                    &aiperf_core::protocol::protocol_dto::ArtifactSpec::default(),
                    &[],
                )
                .await
                .unwrap();
            });
    }

    /// A stalled download attempt must be bounded by its deadline, or the
    /// retries never run and the worker group hangs before its control receiver
    /// exists. The paused clock makes the deadline elapse without waiting.
    #[tokio::test(start_paused = true)]
    async fn a_stalled_download_attempt_is_bounded_by_its_deadline() {
        let error = with_attempt_deadline(
            Duration::from_secs(300),
            std::future::pending::<anyhow::Result<()>>(),
        )
        .await
        .expect_err("a stalled attempt must not hang");
        let message = format!("{error:#}");
        assert!(
            message.contains("attempt deadline"),
            "the error must name the deadline: {message}"
        );
    }

    /// A completed attempt passes its value through; the deadline is only a
    /// bound, never a change to the outcome.
    #[tokio::test(start_paused = true)]
    async fn a_completed_download_attempt_passes_through_its_deadline() {
        let value = with_attempt_deadline(Duration::from_secs(300), async { Ok(7u32) })
            .await
            .expect("a completed attempt succeeds");
        assert_eq!(value, 7);
        let error = with_attempt_deadline(Duration::from_secs(300), async {
            Err::<u32, _>(anyhow::anyhow!("controller refused"))
        })
        .await
        .expect_err("an attempt error is preserved");
        assert!(format!("{error:#}").contains("controller refused"));
    }

    /// The seal hold is what a failed worker group must NOT take: the local
    /// controller learns of that failure only from this process's exit. A
    /// group that failed before its report would park the whole run until the
    /// hold expired; one that failed a post-run outcome gate would only
    /// exit after the seal, past the point where the controller watches for
    /// worker exits. Pin the gate against every terminal, including the
    /// cancellation code (130) a superseded run reports.
    #[test]
    fn the_seal_hold_requires_a_delivered_frame_and_a_run_that_is_not_failed() {
        assert!(
            holds_for_seal(true, 0),
            "a successful run holds for the seal"
        );
        assert!(
            holds_for_seal(true, 130),
            "a cancelled run holds too: its controller is still there to seal, and exiting \
             early would make that last terminal push dial a stopped listener"
        );
        assert!(
            !holds_for_seal(true, 1),
            "a failed run — before or after its report — must exit at once so its controller \
             can observe the failure"
        );
        for exit_code in [0, 1, 130] {
            assert!(
                !holds_for_seal(false, exit_code),
                "an undelivered frame holds for nothing ({exit_code})"
            );
        }
    }

    #[test]
    fn worker_group_bind_preserves_tcp_and_rejects_unknown_schemes() {
        use crate::distributed::transport::connect::BindSpec;
        let (bind, guard) = worker_group_bind("tcp://127.0.0.1:8000").unwrap();
        assert!(matches!(bind, BindSpec::TcpLoopback));
        assert!(guard.is_none());
        let (bind, guard) = worker_group_bind("tcp://controller.example:8000").unwrap();
        assert!(matches!(bind, BindSpec::TcpBind(address) if address.ip().is_unspecified()));
        assert!(guard.is_none());
        assert!(worker_group_bind("udp://127.0.0.1:8000").is_err());
    }

    #[cfg(unix)]
    #[test]
    fn worker_group_bind_owns_a_unique_private_uds_directory() {
        use crate::distributed::transport::connect::BindSpec;
        use std::os::unix::fs::PermissionsExt as _;
        let (first, first_guard) = worker_group_bind("uds:///tmp/controller.sock").unwrap();
        let (second, second_guard) = worker_group_bind("uds:///tmp/controller.sock").unwrap();
        let (BindSpec::UdsPath(first), BindSpec::UdsPath(second)) = (first, second) else {
            panic!("UDS coordinates require UDS bindings");
        };
        let directory = first_guard.as_ref().unwrap().path().to_owned();
        assert_eq!(first.parent(), Some(directory.as_path()));
        assert_ne!(first.parent(), second.parent());
        assert_eq!(
            std::fs::metadata(&directory).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert!(first.as_os_str().len() <= 100);
        assert!(first.to_str().is_some());
        assert!(!first.exists());
        drop(first_guard);
        assert!(!directory.exists());
        assert!(second_guard.as_ref().unwrap().path().exists());
    }

    #[cfg(not(unix))]
    #[test]
    fn worker_group_bind_rejects_uds_without_a_unix_platform() {
        assert!(worker_group_bind("uds:///tmp/controller.sock").is_err());
    }

    #[test]
    fn controller_bundle_repository_is_used_verbatim_and_malformed_ids_are_refused() {
        let bundles = std::collections::BTreeMap::from([
            (
                "llama-3.1-8b".to_owned(),
                "meta-llama/Llama-3.1-8B".to_owned(),
            ),
            ("hostile".to_owned(), "../../escape".to_owned()),
        ]);
        assert_eq!(
            controller_bundle_repository(&bundles, "llama-3.1-8b").as_deref(),
            Some("meta-llama/Llama-3.1-8B")
        );
        assert_eq!(controller_bundle_repository(&bundles, "hostile"), None);
        assert_eq!(controller_bundle_repository(&bundles, "absent"), None);
    }

    #[test]
    fn controller_name_or_path_decision_is_three_state_and_refuses_malformed_ids() {
        let decisions = std::collections::BTreeMap::from([
            (
                "online".to_owned(),
                Some("meta-llama/Llama-3.1-8B".to_owned()),
            ),
            ("offline".to_owned(), None),
            ("hostile".to_owned(), Some("../../escape".to_owned())),
        ]);
        assert_eq!(
            controller_name_or_path_decision(&decisions, "online"),
            Some(Some("meta-llama/Llama-3.1-8B".to_owned()))
        );
        assert_eq!(
            controller_name_or_path_decision(&decisions, "offline"),
            Some(None)
        );
        assert_eq!(
            controller_name_or_path_decision(&decisions, "hostile"),
            None
        );
        assert_eq!(controller_name_or_path_decision(&decisions, "absent"), None);
    }

    /// A cross-host tokenizer-ready receipt stores the signal's `name_or_path`
    /// decisions beside its repositories, where the production hooks read them.
    #[test]
    fn tokenizer_ready_receipt_stores_the_controller_name_or_path_decisions() {
        if crate::distributed::test_isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(tokenizer_ready_receipt_stores_the_controller_name_or_path_decisions)
            ),
            &[(
                aiperf_core::model::distributed::RESOLVED_TOKENIZERS_ENV,
                None,
            )],
        ) {
            return;
        }
        let (sender, receiver) = tokio::sync::oneshot::channel();
        let delivered = sender.send(Ok(
            crate::distributed::worker_group::live::TokenizerReadyV1 {
                worker_group_id: 0,
                bundles: std::collections::BTreeMap::from([(
                    "llama".to_owned(),
                    "org/llama".to_owned(),
                )]),
                name_or_path: std::collections::BTreeMap::from([
                    ("llama".to_owned(), Some("org/llama".to_owned())),
                    ("qwen".to_owned(), None),
                ]),
            },
        ));
        assert!(delivered.is_ok());
        let cross_host = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap()
            .block_on(await_tokenizer_ready(receiver, 0, Duration::from_secs(5)));
        assert!(cross_host);
        let decisions = VELO_TOKENIZER_NAME_OR_PATH
            .get()
            .expect("the receipt stores the decisions");
        assert_eq!(
            controller_name_or_path_decision(decisions, "llama"),
            Some(Some("org/llama".to_owned()))
        );
        assert_eq!(
            controller_name_or_path_decision(decisions, "qwen"),
            Some(None)
        );
        assert_eq!(
            VELO_TOKENIZER_BUNDLES
                .get()
                .map(|bundles| bundles["llama"].as_str()),
            Some("org/llama")
        );
    }

    #[test]
    fn distributed_replay_preflight_classifies_landed_overrides_by_content_not_basename() {
        use aiperf_workloads::graph::recorded_agent::RecordedAgentInputSource;

        let root = tempfile::tempdir().expect("temporary distributed replay source");
        let recording = root.path().join("manifest.json");
        std::fs::write(&recording, br#"{"format":"mini-swe-agent-recording-1.0"}"#)
            .expect("write recording with manifest basename");
        let manifest = root.path().join("suite.json");
        std::fs::write(&manifest, br#"{"tasks":[]}"#)
            .expect("write manifest with non-manifest basename");
        let run: aiperf_core::config::model::BenchmarkRun = serde_json::from_value(serde_json::json!({
            "benchmark_id": "distributed-recorded-agent",
            "artifact_dir": "/tmp/distributed-recorded-agent",
            "cfg": {"datasets": [{
                "type": "file",
                "format": "agent_recording",
                "path": "/controller/source.json",
                "sampling": "sequential",
                "options": {},
                "graph": {"source_format": "auto", "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "execute_tools": true}
            }]},
            "cli_command": null,
            "label": "",
            "random_seed": null,
            "planned_replay_traces": [],
            "sweep_id": null,
            "trial": 0,
            "variation": null,
            "variables": {}
        }))
        .expect("typed distributed run");

        for (landed_path, expected) in [
            (
                recording.clone(),
                RecordedAgentInputSource::Recording(recording),
            ),
            (
                manifest.clone(),
                RecordedAgentInputSource::Manifest(manifest),
            ),
        ] {
            let overrides =
                aiperf_workloads::input::prepared_source::PreparedSourceOverrides::landed_file(
                    landed_path,
                    None,
                    (),
                )
                .expect("landed source override");
            let preflight = recorded_agent_preflight_source(&run, &overrides)
                .expect("classify distributed landed source")
                .expect("recorded-agent executable preflight source");
            assert_eq!(preflight.source, expected);
        }
    }

    fn hermes_request_only_trace(content: &str) -> serde_json::Value {
        serde_json::json!({
            "config": "sanitized-config",
            "model": "sanitized-model",
            "hardware": "sanitized-hardware",
            "engine": "sanitized-engine",
            "harness": "sanitized-harness",
            "task_id": "sanitized-task",
            "trial": 1,
            "tools": [],
            "turns": [{
                "prompt_tokens": 1,
                "uncached_prompt_tokens": 1,
                "completion_tokens": 1,
                "input_messages": [{"role": "user", "content": content}],
                "output_message": {"role": "assistant", "content": "recorded"},
                "prefill_s": 0.1,
                "decode_s": 0.1
            }],
            "totals": {
                "prompt_tokens_peak": 1,
                "uncached_prompt_tokens": 1,
                "completion_tokens": 1,
                "prefill_s": 0.1,
                "decode_s": 0.1,
                "total_s": 0.2
            }
        })
    }

    /// A worker-group run over one Hermès request-only source, and the digest
    /// the controller plans against it.
    fn request_only_run(
        temporary: &tempfile::TempDir,
    ) -> (
        std::path::PathBuf,
        aiperf_core::config::model::BenchmarkRun,
        aiperf_workloads::graph::recorded_agent::RecordedCorpusDigest,
    ) {
        let source = temporary.path().join("trace.json");
        std::fs::write(
            &source,
            serde_json::to_vec(&hermes_request_only_trace("controller")).unwrap(),
        )
        .unwrap();
        let run: aiperf_core::config::model::BenchmarkRun = serde_json::from_value(serde_json::json!({
            "benchmark_id": "distributed-request-replay",
            "artifact_dir": temporary.path().join("artifacts"),
            "cfg": {"datasets": [{
                "type": "file",
                "format": "agent_recording",
                "path": source,
                "sampling": "sequential",
                "options": {},
                "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0, "source_format": "hermes"}
            }]},
            "cli_command": null,
            "label": "",
            "random_seed": null,
            "planned_replay_traces": [],
            "sweep_id": null,
            "trial": 0,
            "variation": null,
            "variables": {}
        }))
        .expect("typed worker run");
        let dataset = serde_json::to_value(&run.cfg.datasets.as_ref().unwrap()[0]).unwrap();
        let planned = aiperf_workloads::input::graph_input::recorded_corpus_digest(&dataset)
            .unwrap()
            .expect("a Hermès source plans a corpus digest");
        (source, run, planned)
    }

    #[test]
    fn preflight_worker_group_run_enforces_shared_origin_clock_matrix() {
        const CHILD_ENV: &str = "AIPERF_TEST_WORKER_GROUP_ORIGIN_PREFLIGHT";
        const CASE_ENV: &str = "AIPERF_TEST_WORKER_GROUP_ORIGIN_PREFLIGHT_CASE";
        const TEST_NAME: &str = concat!(
            module_path!(),
            "::preflight_worker_group_run_enforces_shared_origin_clock_matrix"
        );
        use crate::kernel::worker_group_origin::DISTRIBUTED_SHARED_ORIGIN_ENV;

        if std::env::var_os(CHILD_ENV).is_none() {
            for (case, opted_in) in [
                ("dry_run_default", true),
                ("dry_run_sim", true),
                ("dry_run_real", true),
                ("http", true),
                ("opt_in_off", false),
            ] {
                run_isolated_child_test(TEST_NAME, CHILD_ENV, |command| {
                    command.env(CASE_ENV, case);
                    if opted_in {
                        command.env(DISTRIBUTED_SHARED_ORIGIN_ENV, "1");
                    } else {
                        command.env_remove(DISTRIBUTED_SHARED_ORIGIN_ENV);
                    }
                });
            }
            return;
        }

        let case = std::env::var(CASE_ENV).expect("isolated preflight case");
        let (transport, should_reject) = match case.as_str() {
            "dry_run_default" => (serde_json::json!({"type": "dry_run"}), true),
            "dry_run_sim" => (serde_json::json!({"type": "dry_run", "clock": "sim"}), true),
            "dry_run_real" => (
                serde_json::json!({"type": "dry_run", "clock": "real"}),
                false,
            ),
            "http" => (serde_json::json!({"type": "http"}), false),
            "opt_in_off" => (
                serde_json::json!({"type": "dry_run", "clock": "sim"}),
                false,
            ),
            _ => panic!("unknown preflight case {case}"),
        };
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                let temporary = tempfile::tempdir().expect("temporary preflight root");
                let artifact_dir = temporary.path().join("artifacts");
                let run: aiperf_core::config::model::BenchmarkRun =
                    serde_json::from_value(serde_json::json!({
                        "benchmark_id": "distributed-origin-preflight",
                        "artifact_dir": artifact_dir,
                        "cfg": {"transport": transport},
                        "cli_command": null,
                        "label": "",
                        "random_seed": null,
                        "planned_replay_traces": [],
                        "sweep_id": null,
                        "trial": 0,
                        "variation": null,
                        "variables": {}
                    }))
                    .expect("typed worker preflight run");
                let mut overrides =
                    aiperf_workloads::input::prepared_source::PreparedSourceOverrides::default();
                let result = preflight_worker_group_run(&run, &mut overrides).await;
                if should_reject {
                    let error = result.expect_err("virtual shared origin must be refused");
                    assert!(
                        error.contains(
                            "cannot project a real-clock distributed shared origin onto a virtual clock"
                        ),
                        "{case}: {error}"
                    );
                } else {
                    result.expect("compatible or opted-out preflight must succeed");
                }
                assert!(
                    !temporary.path().join("artifacts").exists(),
                    "{case} created an artifact directory"
                );
            });
    }

    #[tokio::test]
    async fn request_only_preflight_accepts_the_planned_corpus() {
        let temporary = tempfile::tempdir().unwrap();
        let (_, run, planned) = request_only_run(&temporary);
        let mut overrides =
            aiperf_workloads::input::prepared_source::PreparedSourceOverrides::default()
                .with_expected_recorded_corpus_digest(Some(planned));

        preflight_worker_group_run(&run, &mut overrides)
            .await
            .expect("an unchanged corpus preflights");
    }

    #[tokio::test]
    async fn request_only_preflight_rejects_a_corpus_changed_after_controller_planning() {
        let temporary = tempfile::tempdir().unwrap();
        let (source, run, planned) = request_only_run(&temporary);
        std::fs::write(
            &source,
            serde_json::to_vec(&hermes_request_only_trace("worker-side change")).unwrap(),
        )
        .unwrap();
        let mut overrides =
            aiperf_workloads::input::prepared_source::PreparedSourceOverrides::default()
                .with_expected_recorded_corpus_digest(Some(planned));

        let error = preflight_worker_group_run(&run, &mut overrides)
            .await
            .expect_err("a corpus changed after planning must fail before START");

        assert!(
            error.contains("changed after controller planning"),
            "{error}"
        );
        assert!(error.contains(&planned.to_string()), "{error}");
        assert!(error.contains("source_format=hermes"), "{error}");
        assert!(!error.contains("worker-side change"), "{error}");
    }

    #[tokio::test]
    async fn request_only_preflight_refuses_a_missing_planned_digest() {
        let temporary = tempfile::tempdir().unwrap();
        let (_, run, _) = request_only_run(&temporary);
        let mut overrides =
            aiperf_workloads::input::prepared_source::PreparedSourceOverrides::default();

        let error = preflight_worker_group_run(&run, &mut overrides)
            .await
            .expect_err("an unverified request-only corpus must fail closed");

        assert!(
            error.contains("omitted the recorded corpus digest"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn preflight_refuses_a_planned_digest_for_a_run_without_a_request_only_corpus() {
        let temporary = tempfile::tempdir().unwrap();
        let (_, mut run, planned) = request_only_run(&temporary);
        run.cfg.datasets = None;
        let mut overrides =
            aiperf_workloads::input::prepared_source::PreparedSourceOverrides::default()
                .with_expected_recorded_corpus_digest(Some(planned));

        let error = preflight_worker_group_run(&run, &mut overrides)
            .await
            .expect_err("a stray planned digest must fail closed");

        assert!(
            error.contains("not a request-only recorded corpus"),
            "{error}"
        );
    }

    #[test]
    fn replay_terminal_evidence_is_absent_for_generic_graph_supplements() {
        let generic = aiperf_workloads::graph::supplement::GraphWorkerGroupSupplement::new(
            0,
            Vec::new(),
            std::collections::BTreeSet::new(),
        );
        assert!(replay_terminal_evidence(Some(&generic)).is_none());

        let identity = aiperf_workloads::graph::supplement::PlannedReplayTraceInstance::new(
            0,
            "trajectory",
            "trace",
        );
        let replay = generic.with_expected_traces(std::collections::BTreeSet::from([identity]));
        assert!(replay_terminal_evidence(Some(&replay)).is_some());
    }

    #[tokio::test(start_paused = true)]
    async fn report_commit_wait_is_bounded() {
        let (_sender, receiver) = tokio::sync::oneshot::channel();
        let mut release = WorkerGroupOtelDrainRelease {
            worker_group_id: 0,
            #[cfg(debug_assertions)]
            wait_started: None,
            release: Some(receiver),
            complete: None,
            thread: None,
        };

        assert!(
            !release
                .await_report_commit(std::time::Duration::from_millis(1), false)
                .await
                .expect("late telemetry release must not fail the benchmark")
        );
    }

    #[test]
    fn report_release_budget_requires_an_actual_upload_barrier() {
        const CHILD_ENV: &str = "AIPERF_TEST_REPORT_RELEASE_BUDGET_CHILD";
        const TEST_NAME: &str = concat!(
            module_path!(),
            "::report_release_budget_requires_an_actual_upload_barrier"
        );
        if std::env::var_os(CHILD_ENV).is_none() {
            run_isolated_child_test(TEST_NAME, CHILD_ENV, |command| {
                command.env("AIPERF_DISTRIBUTED_ARTIFACT_UPLOAD_TIMEOUT", "7");
            });
            return;
        }

        assert_eq!(
            report_release_timeout(std::time::Duration::from_millis(1), false),
            std::time::Duration::from_millis(1)
        );
        assert_eq!(
            report_release_timeout(std::time::Duration::from_millis(1), true),
            std::time::Duration::from_millis(7001)
        );
        assert_eq!(
            report_release_timeout(std::time::Duration::from_secs(30), false),
            std::time::Duration::from_secs(30)
        );
        assert_eq!(
            report_release_timeout(std::time::Duration::from_secs(30), true),
            std::time::Duration::from_secs(37)
        );
    }

    #[test]
    fn artifact_upload_barrier_follows_actual_transfer_configuration() {
        use crate::distributed::partition::{WORKER_GROUP_COUNT_ENV, WORKER_GROUP_ID_ENV};

        const CHILD_ENV: &str = "AIPERF_TEST_REPORT_RELEASE_BARRIER_CHILD";
        const TEST_NAME: &str = concat!(
            module_path!(),
            "::artifact_upload_barrier_follows_actual_transfer_configuration"
        );
        if std::env::var_os(CHILD_ENV).is_none() {
            run_isolated_child_test(TEST_NAME, CHILD_ENV, |_command| {});
            return;
        }

        let env = ScopedWorkerGroupEnv::capture(&[
            WORKER_GROUP_ID_ENV,
            WORKER_GROUP_COUNT_ENV,
            DISTRIBUTED_CONTROLLER_ADDR_ENV,
            DISTRIBUTED_ARTIFACT_ADDR_ENV,
            DISTRIBUTED_HTTP_ARTIFACT_SHIPPING_ENV,
            ARTIFACT_TRANSPORT_ENV,
        ]);
        env.set(WORKER_GROUP_ID_ENV, "0");
        env.set(WORKER_GROUP_COUNT_ENV, "1");
        env.set(DISTRIBUTED_HTTP_ARTIFACT_SHIPPING_ENV, "1");
        env.set(ARTIFACT_TRANSPORT_ENV, "http");
        env.set(DISTRIBUTED_CONTROLLER_ADDR_ENV, "tcp://127.0.0.1:9500");
        env.set(DISTRIBUTED_ARTIFACT_ADDR_ENV, "");
        let artifacts = aiperf_core::protocol::protocol_dto::ArtifactSpec {
            records_path: Some(std::path::PathBuf::from("profile_export.jsonl")),
            inputs_path: Some(std::path::PathBuf::from("inputs.json")),
            ..Default::default()
        };

        assert!(!has_artifact_upload_barrier(&artifacts, &[]).unwrap());
        env.set(DISTRIBUTED_ARTIFACT_ADDR_ENV, "127.0.0.1:9600");
        assert!(has_artifact_upload_barrier(&artifacts, &[]).unwrap());

        env.set(DISTRIBUTED_ARTIFACT_ADDR_ENV, "");
        env.set(DISTRIBUTED_CONTROLLER_ADDR_ENV, "tcp://10.1.2.3:9500");
        assert!(has_artifact_upload_barrier(&artifacts, &[]).unwrap());

        env.set(ARTIFACT_TRANSPORT_ENV, "velo");
        assert!(has_artifact_upload_barrier(&artifacts, &[]).unwrap());
        env.set(DISTRIBUTED_CONTROLLER_ADDR_ENV, "tcp://127.0.0.1:9500");
        assert!(!has_artifact_upload_barrier(&artifacts, &[]).unwrap());
    }

    #[tokio::test]
    async fn no_upload_still_runs_the_terminal_write_gate() {
        use crate::distributed::partition::{WORKER_GROUP_COUNT_ENV, WORKER_GROUP_ID_ENV};

        const CHILD_ENV: &str = "AIPERF_TEST_NO_UPLOAD_TERMINAL_GATE_CHILD";
        const TEST_NAME: &str = concat!(
            module_path!(),
            "::no_upload_still_runs_the_terminal_write_gate"
        );
        if std::env::var_os(CHILD_ENV).is_none() {
            run_isolated_child_test(TEST_NAME, CHILD_ENV, |_command| {});
            return;
        }

        let temporary = tempfile::tempdir().unwrap();
        let env = ScopedWorkerGroupEnv::capture(&[
            WORKER_GROUP_ID_ENV,
            WORKER_GROUP_COUNT_ENV,
            DISTRIBUTED_CONTROLLER_ADDR_ENV,
            DISTRIBUTED_ARTIFACT_ADDR_ENV,
            DISTRIBUTED_HTTP_ARTIFACT_SHIPPING_ENV,
            ARTIFACT_TRANSPORT_ENV,
            "AIPERF_E2E_FAULTS",
            "AIPERF_E2E_WORKER_TERMINAL_GATE",
        ]);
        env.set(WORKER_GROUP_ID_ENV, "0");
        env.set(WORKER_GROUP_COUNT_ENV, "2");
        env.set(DISTRIBUTED_HTTP_ARTIFACT_SHIPPING_ENV, "1");
        env.set(ARTIFACT_TRANSPORT_ENV, "http");
        env.set(DISTRIBUTED_CONTROLLER_ADDR_ENV, "tcp://127.0.0.1:9500");
        env.set(DISTRIBUTED_ARTIFACT_ADDR_ENV, "");
        env.set("AIPERF_E2E_FAULTS", "1");
        env.set("AIPERF_E2E_WORKER_TERMINAL_GATE", temporary.path());
        let artifacts = aiperf_core::protocol::protocol_dto::ArtifactSpec {
            records_path: Some(std::path::PathBuf::from("profile_export.jsonl")),
            inputs_path: Some(std::path::PathBuf::from("inputs.json")),
            ..Default::default()
        };

        std::fs::write(temporary.path().join("release"), []).unwrap();
        ship_artifacts_if_enabled(temporary.path(), &artifacts, &[])
            .await
            .unwrap();
        assert!(
            !temporary.path().join("ready-0").exists(),
            "upload must not run a post-terminal gate"
        );
        wait_for_terminal_write_test_gate(temporary.path()).unwrap();
        assert!(temporary.path().join("ready-0").is_file());
        assert_eq!(
            std::fs::read(temporary.path().join("terminal-gate-write")).unwrap(),
            b"released"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn report_commit_timeout_races_never_authorize_drain() {
        let (sender, receiver) = tokio::sync::oneshot::channel();
        let (_complete, complete_receiver) = tokio::sync::oneshot::channel();
        drop(receiver);
        assert!(
            !terminal_otel_drain_authorized(0, async { Ok(()) }, sender, complete_receiver)
                .await
                .unwrap()
        );

        let (sender, receiver) = tokio::sync::oneshot::channel();
        let (complete, complete_receiver) = tokio::sync::oneshot::channel();
        let (authorized, ()) =
            crate::distributed::testing::paused_timeout(std::time::Duration::from_secs(2), async {
                tokio::join!(
                    terminal_otel_drain_authorized(0, async { Ok(()) }, sender, complete_receiver),
                    async {
                        receiver.await.unwrap();
                        drop(complete);
                    },
                )
            })
            .await
            .expect("release/timeout race deadline");
        assert!(
            !authorized.unwrap(),
            "a release alone cannot authorize drain completion"
        );
    }

    #[tokio::test]
    async fn report_commit_received_and_closed_remain_distinct() {
        let (sender, receiver) = tokio::sync::oneshot::channel();
        sender.send(()).unwrap();
        let mut release = WorkerGroupOtelDrainRelease {
            worker_group_id: 0,
            #[cfg(debug_assertions)]
            wait_started: None,
            release: Some(receiver),
            complete: None,
            thread: None,
        };
        assert!(
            release
                .await_report_commit(std::time::Duration::from_secs(1), false)
                .await
                .unwrap()
        );
        assert!(
            release
                .await_report_commit(std::time::Duration::from_secs(1), false)
                .await
                .is_err()
        );

        let (sender, receiver) = tokio::sync::oneshot::channel::<()>();
        drop(sender);
        let mut release = WorkerGroupOtelDrainRelease {
            worker_group_id: 0,
            #[cfg(debug_assertions)]
            wait_started: None,
            release: Some(receiver),
            complete: None,
            thread: None,
        };
        assert!(
            release
                .await_report_commit(std::time::Duration::from_secs(1), false)
                .await
                .is_err()
        );
    }

    #[test]
    fn retained_terminal_heartbeat_preserves_skips_and_excludes_prewarm_on_wire() {
        use aiperf_core::model::metrics::{Phase, RecordIngest};
        let mut successful = RecordIngest::minimal(0, 140_000_000, Phase::Profiling);
        successful.set_token_arrivals(&[20_000_000, 100_000_000]);
        successful.last_content_ns = Some(100_000_000);
        successful.tokens.output = Some(10);
        successful.tokens.first_content_chunk_tokens = Some(4);
        successful.usage.completion_tokens = Some(99);
        let mut empty = successful.clone();
        empty.first_token_ns = None;
        empty.last_content_ns = None;
        empty.token_frame_count = 0;
        let mut prewarm = successful.clone();
        prewarm.is_prewarm = true;
        let mut skipped = successful.clone();
        skipped.context_overflow_skip = true;
        let heartbeat = retained_records_heartbeat(
            &[successful, empty, prewarm, skipped],
            aiperf_core::model::metrics::capabilities::Capabilities::all(),
            150_000_000,
        );
        let wire = serde_json::to_vec(&heartbeat).unwrap();
        let decoded: aiperf_core::model::distributed::heartbeat::MetricsHeartbeat =
            serde_json::from_slice(&wire).unwrap();
        assert_eq!(decoded.counters.issued, 3);
        assert_eq!(decoded.counters.completed, 1);
        assert_eq!(decoded.counters.errored, 1);
        assert_eq!(decoded.latency_ms.count(), 1);
        assert_eq!(decoded.latency_ms.mean(), Some(100.0));
        assert_eq!(decoded.ttft_ms.mean(), Some(20.0));
        assert!((decoded.itl_ms.mean().unwrap() - 80.0 / 6.0).abs() < 1e-12);
    }

    fn sample_phases() -> Vec<crate::distributed::worker_group::live::WorkerGroupPhaseStateV2> {
        use aiperf_core::protocol::runner_v2::{PhaseKindV2, PhaseLifecycleStateV2};

        vec![
            crate::distributed::worker_group::live::WorkerGroupPhaseStateV2 {
                phase_index: 0,
                phase_name: "profiling".to_string(),
                phase_kind: PhaseKindV2::Profiling,
                revision: 0,
                state: PhaseLifecycleStateV2::Started,
                observed_at_ns: 0,
                completion_reason: None,
                progress: None,
            },
        ]
    }

    fn sample_accumulator() -> crate::distributed::worker_group::live::MergeableAccumulatorV2 {
        use crate::distributed::heartbeat::HeartbeatAccumulator;

        let heartbeat = HeartbeatAccumulator::new().snapshot(
            0,
            crate::distributed::HeartbeatCounters::default(),
            crate::distributed::HeartbeatSaturation::default(),
        );
        crate::distributed::worker_group::live::MergeableAccumulatorV2 {
            schema_version: 1,
            heartbeat,
        }
    }

    #[tokio::test]
    async fn worker_group_phase_observation_defines_cancel_drain_boundary() {
        use futures::FutureExt;

        let sender = std::sync::Arc::new(
            |_snapshot: crate::distributed::worker_group::live::WorkerGroupLiveSnapshotV2| Ok(()),
        ) as std::sync::Arc<LiveSnapshotSend>;
        let idle = std::sync::Arc::new(
            crate::distributed::worker_group::live::WorkerGroupControlDrain::default(),
        );
        let mut idle_session = WorkerGroupLiveSnapshotSession::new_with_sender(
            "bm-idle".into(),
            0,
            Duration::from_millis(250),
            sender.clone(),
        )
        .expect("idle publisher");
        idle_session.control_drain = Some(idle.clone());
        idle_session.offer_snapshot(0, Vec::new(), sample_accumulator(), 0, false);
        idle.complete_if_idle();
        assert!(
            idle.wait_final_revisions()
                .now_or_never()
                .expect("pre-phase ack")
                .is_empty()
        );
        idle_session.finish_sender();

        let active = std::sync::Arc::new(
            crate::distributed::worker_group::live::WorkerGroupControlDrain::default(),
        );
        let mut active_session = WorkerGroupLiveSnapshotSession::new_with_sender(
            "bm-active".into(),
            0,
            Duration::from_millis(250),
            sender,
        )
        .expect("active publisher");
        active_session.control_drain = Some(active.clone());
        active_session.offer_snapshot(0, sample_phases(), sample_accumulator(), 0, false);
        active.complete_if_idle();
        assert!(
            active.wait_final_revisions().now_or_never().is_none(),
            "started phase cannot ack before drain"
        );
        active_session.offer_snapshot(1, sample_phases(), sample_accumulator(), 0, true);
        assert_eq!(
            active
                .wait_final_revisions()
                .now_or_never()
                .expect("post-phase ack")["profiling"],
            0
        );
        active_session.finish_sender();
    }

    /// The adapter's cadence gate must not materialize a heartbeat it will
    /// drop, and must still advance the controller's phase-revision drain on
    /// the offers it drops.
    #[test]
    fn cadence_gate_defers_the_heartbeat_but_still_notes_every_phase() {
        use crate::kernel::distributed_hooks::{
            DistributedWorkerGroupLiveSink, DistributedWorkerGroupPhaseState,
        };
        use aiperf_core::protocol::runner_v2::{PhaseKindV2, PhaseLifecycleStateV2};
        use futures::FutureExt;

        let sender = std::sync::Arc::new(
            |_snapshot: crate::distributed::worker_group::live::WorkerGroupLiveSnapshotV2| Ok(()),
        ) as std::sync::Arc<LiveSnapshotSend>;
        let drain = std::sync::Arc::new(
            crate::distributed::worker_group::live::WorkerGroupControlDrain::default(),
        );
        let mut session = WorkerGroupLiveSnapshotSession::new_with_sender(
            "bm-cadence".into(),
            0,
            Duration::from_millis(1000),
            sender,
        )
        .expect("cadence publisher");
        session.control_drain = Some(drain.clone());

        let phases = |revision: u64| {
            vec![DistributedWorkerGroupPhaseState {
                phase_index: 0,
                phase_name: "profiling".to_string(),
                phase_kind: PhaseKindV2::Profiling,
                revision,
                state: PhaseLifecycleStateV2::Started,
                observed_at_ns: 0,
                completion_reason: None,
                progress: None,
            }]
        };
        let builds = std::cell::Cell::new(0);
        let build = || {
            builds.set(builds.get() + 1);
            sample_accumulator().heartbeat
        };

        // The first offer is always due: it primes the cadence and materializes.
        session.offer(0, phases(7), 0, &mut || build());
        assert_eq!(builds.get(), 1);
        assert!(drain.execution_started());

        // Within the interval the heartbeat is never materialized, but the
        // drain must still record the dropped offer's new revision. The sticky
        // `execution_started` flag is already set, so only the recorded
        // revision can distinguish a drain that saw this offer.
        session.offer(1_000_000, phases(8), 0, &mut || build());
        assert_eq!(
            builds.get(),
            1,
            "an offer the cadence drops must not build a heartbeat"
        );
        drain.observe(&[], true);
        let recorded = drain
            .wait_final_revisions()
            .now_or_never()
            .expect("drain finished by the final observation");
        assert_eq!(
            recorded.get("profiling"),
            Some(&8),
            "the dropped offer's revision must reach the drain"
        );

        // Past one interval the offer is due again.
        session.offer(1_000_000_000, phases(9), 0, &mut || build());
        assert_eq!(builds.get(), 2);
        session.finish_sender();
    }

    /// A worker group waiting at a phase-transition barrier produces no new
    /// observation, so the sender must re-offer its last snapshot unchanged at
    /// the cadence. That same-revision frame is the liveness evidence the
    /// controller's silence judge relies on; without it a healthy group would
    /// age past the stall timeout.
    #[test]
    fn sender_reoffers_the_last_snapshot_as_liveness_when_no_observation_arrives() {
        let frames = std::sync::Arc::new((
            std::sync::Mutex::new(Vec::<
                crate::distributed::worker_group::live::WorkerGroupLiveSnapshotV2,
            >::new()),
            std::sync::Condvar::new(),
        ));
        let sink = std::sync::Arc::clone(&frames);
        let sender = std::sync::Arc::new(
            move |snapshot: crate::distributed::worker_group::live::WorkerGroupLiveSnapshotV2| {
                let (lock, ready) = &*sink;
                lock.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(snapshot);
                ready.notify_all();
                Ok(())
            },
        ) as std::sync::Arc<LiveSnapshotSend>;
        let session = WorkerGroupLiveSnapshotSession::new_with_sender(
            "bm-resend".into(),
            0,
            Duration::from_millis(5),
            sender,
        )
        .expect("resend publisher");

        session.offer_snapshot(0, sample_phases(), sample_accumulator(), 0, false);

        // The first frame is the offered observation; the second is the
        // sender's liveness resend after the cadence elapses with no new
        // observation. Wait on the condvar (a blocking wait, not a timed one)
        // so the test drives no real-time clock of its own.
        let (lock, ready) = &*frames;
        let mut guard = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while guard.len() < 2 {
            guard = ready
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        let first = guard[0].clone();
        let resend = guard[1].clone();
        drop(guard);

        assert_eq!(
            resend.revision, first.revision,
            "a resend keeps the revision"
        );
        assert_eq!(
            resend.phases, first.phases,
            "a resend keeps the observed state"
        );
        assert_eq!(resend.worker_group_id, first.worker_group_id);
        session.finish_sender();
    }

    #[test]
    fn final_measurement_snapshot_is_resent_until_delivery_closes() {
        use crate::capture::execute::worker_group_live::WorkerGroupLiveDeliveryGuard;
        use crate::kernel::distributed_hooks::{
            DistributedWorkerGroupLiveObservation, DistributedWorkerGroupLiveSink,
            DistributedWorkerGroupPhaseState,
        };
        use aiperf_core::protocol::runner_v2::{PhaseKindV2, PhaseLifecycleStateV2};

        let (sent_tx, sent_rx) = std::sync::mpsc::channel();
        let sender = std::sync::Arc::new(
            move |snapshot: crate::distributed::worker_group::live::WorkerGroupLiveSnapshotV2| {
                sent_tx.send(snapshot).map_err(anyhow::Error::from)
            },
        ) as std::sync::Arc<LiveSnapshotSend>;
        let mut session = WorkerGroupLiveSnapshotSession::new_with_sender(
            "final-upload-liveness".into(),
            0,
            Duration::from_millis(5),
            sender,
        )
        .unwrap();
        let drain = std::sync::Arc::new(
            crate::distributed::worker_group::live::WorkerGroupControlDrain::default(),
        );
        session.control_drain = Some(drain.clone());
        let session = std::sync::Arc::new(session);
        let sink: std::sync::Arc<dyn DistributedWorkerGroupLiveSink> = session.clone();
        let delivery = WorkerGroupLiveDeliveryGuard::new(Some(sink.clone()));
        let mut heartbeat = sample_accumulator().heartbeat;
        heartbeat.counters.issued = 3;
        heartbeat.counters.completed = 3;
        sink.finish(DistributedWorkerGroupLiveObservation {
            observed_at_ns: 99,
            records_folded: 3,
            heartbeat,
            phases: vec![DistributedWorkerGroupPhaseState {
                phase_index: 0,
                phase_name: "profiling".into(),
                phase_kind: PhaseKindV2::Profiling,
                revision: 7,
                state: PhaseLifecycleStateV2::Complete,
                observed_at_ns: 99,
                completion_reason: None,
                progress: None,
            }],
        });
        assert!(
            !session.sender_state.0.lock().stopping,
            "final observation must not stop healthy upload liveness"
        );
        let revisions = futures::FutureExt::now_or_never(drain.wait_final_revisions()).unwrap();
        assert_eq!(
            revisions.get("profiling"),
            Some(&7),
            "cancel drain observes final phase immediately"
        );
        let first = sent_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let resend = sent_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(resend.revision, first.revision);
        assert_eq!(resend.phases, first.phases);
        assert_eq!(resend.observed_at_ns, first.observed_at_ns);
        assert_eq!(resend.records_folded, Some(3));
        assert_eq!(resend.phases[0].state, PhaseLifecycleStateV2::Complete);
        assert_eq!(
            serde_json::to_value(&resend.accumulator).unwrap(),
            serde_json::to_value(&first.accumulator).unwrap()
        );
        session.offer_snapshot(100_000_000, Vec::new(), sample_accumulator(), 999, false);
        let later = sent_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(
            later.revision, first.revision,
            "finished measurement state stays frozen"
        );
        assert_eq!(later.records_folded, Some(3));
        drop(delivery);
        assert!(session.sender_state.0.lock().stopping);
    }

    #[test]
    fn worker_group_emits_periodic_live_snapshots_on_the_configured_cadence() {
        let producer = WorkerGroupLiveSnapshotProducer::new(
            "bm-1".to_string(),
            0,
            std::time::Duration::from_millis(100),
        );

        // The first observation always produces immediately: the initial
        // registration snapshot, revision 0.
        assert!(producer.observe(0, sample_phases(), sample_accumulator(), 0));
        let first = producer.take_pending().expect("first snapshot pending");
        assert_eq!(first.revision, 0);
        assert!(producer.take_pending().is_none());

        // Within the interval: not due, nothing produced or retained.
        assert!(!producer.observe(50_000_000, sample_phases(), sample_accumulator(), 0));
        assert!(producer.take_pending().is_none());

        // Past one live interval: exactly one new snapshot, revision 1.
        assert!(producer.observe(150_000_000, sample_phases(), sample_accumulator(), 0));
        let second = producer.take_pending().expect("second snapshot pending");
        assert_eq!(second.revision, 1);

        // A second advance without any state change still produces a new
        // snapshot with an incremented revision -- revision signals
        // staleness ("still alive"), not "state changed".
        assert!(producer.observe(260_000_000, sample_phases(), sample_accumulator(), 0));
        let third = producer.take_pending().expect("third snapshot pending");
        assert_eq!(third.revision, 2);
    }

    #[test]
    fn worker_group_live_snapshot_producer_keeps_only_the_newest_unsent_value() {
        let producer = WorkerGroupLiveSnapshotProducer::new(
            "bm-1".to_string(),
            0,
            std::time::Duration::from_millis(0),
        );

        // Zero interval: every observation after the first is immediately due.
        assert!(producer.observe(0, sample_phases(), sample_accumulator(), 0));
        assert!(producer.observe(1, sample_phases(), sample_accumulator(), 0));
        assert!(producer.observe(2, sample_phases(), sample_accumulator(), 0));

        // Only the newest production is retained -- earlier unsent values were
        // replaced, not queued.
        let pending = producer.take_pending().expect("newest snapshot pending");
        assert_eq!(pending.revision, 2);
        assert!(producer.take_pending().is_none());
    }

    #[test]
    fn worker_group_live_session_keeps_transport_off_the_execution_path() {
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let release_rx = std::sync::Arc::new(std::sync::Mutex::new(release_rx));
        let (sent_tx, sent_rx) = std::sync::mpsc::channel();
        let sender = {
            let release_rx = std::sync::Arc::clone(&release_rx);
            std::sync::Arc::new(
                move |snapshot: crate::distributed::worker_group::live::WorkerGroupLiveSnapshotV2| {
                    sent_tx.send(snapshot.revision).unwrap();
                    if snapshot.revision == 0 {
                        started_tx.send(()).unwrap();
                        release_rx.lock().unwrap().recv().unwrap();
                    }
                    Ok(())
                },
            ) as std::sync::Arc<LiveSnapshotSend>
        };
        let session = WorkerGroupLiveSnapshotSession::new_with_sender(
            "bm-1".to_string(),
            0,
            Duration::ZERO,
            sender,
        )
        .unwrap();

        session.offer_snapshot(0, sample_phases(), sample_accumulator(), 0, false);
        started_rx
            .recv_timeout(Duration::from_secs(1))
            .expect("sender reached the deliberately blocked first transport");

        // These calls execute while transport is blocked. They must return
        // immediately and replace the one pending value rather than queueing
        // every intermediate cumulative snapshot.
        session.offer_snapshot(1, sample_phases(), sample_accumulator(), 0, false);
        session.offer_snapshot(2, sample_phases(), sample_accumulator(), 0, false);
        release_tx.send(()).unwrap();

        assert_eq!(sent_rx.recv_timeout(Duration::from_secs(1)).unwrap(), 0);
        assert_eq!(
            sent_rx.recv_timeout(Duration::from_secs(1)).unwrap(),
            2,
            "the blocked sender must retain only the newest pending snapshot"
        );
        session.finish_sender();
    }

    #[test]
    fn worker_group_live_session_forces_a_final_snapshot_inside_the_cadence_window() {
        let (sent_tx, sent_rx) = std::sync::mpsc::channel();
        let sender = std::sync::Arc::new(
            move |snapshot: crate::distributed::worker_group::live::WorkerGroupLiveSnapshotV2| {
                sent_tx.send(snapshot).unwrap();
                Ok(())
            },
        ) as std::sync::Arc<LiveSnapshotSend>;
        let session = WorkerGroupLiveSnapshotSession::new_with_sender(
            "bm-1".to_string(),
            4,
            Duration::from_secs(60),
            sender,
        )
        .unwrap();

        session.offer_snapshot(0, sample_phases(), sample_accumulator(), 0, false);
        let first = sent_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        session.offer_snapshot(1, sample_phases(), sample_accumulator(), 0, true);
        session.finish_sender();

        let final_snapshot = sent_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        assert_eq!(first.revision, 0);
        assert_eq!(final_snapshot.revision, 1);
        assert_eq!(final_snapshot.observed_at_ns, 1);
        assert_eq!(final_snapshot.worker_group_id, 4);
    }

    #[test]
    fn worker_group_live_session_attaches_the_newest_completed_census() {
        use aiperf_core::protocol::runner_v2::RunEventKindV2;
        use aiperf_core::protocol::runner_v2::event::{
            MemoryInventoryClassV2, MemoryInventoryCoverageV2, MemoryInventoryPointV2,
            MemoryInventoryV2,
        };

        let census = |revision: u64| MemoryInventoryV2 {
            protocol_version: 2,
            event: RunEventKindV2::MemoryInventory,
            sequence: 0,
            benchmark_id: "bm-1".to_owned(),
            worker_group_id: None,
            revision,
            observed_at_ns: 1_700_000_020_000_000_000,
            point: MemoryInventoryPointV2::Admission,
            coverage: MemoryInventoryCoverageV2 {
                classes_present: vec![MemoryInventoryClassV2::PlansArenas],
                classes_absent: vec![MemoryInventoryClassV2::ActiveSinks],
                workers_expected: 1,
                workers_observed: 1,
                workers_unavailable: Vec::new(),
                residency_note: None,
            },
            scopes: Vec::new(),
            omitted_scopes: 0,
        };
        let (sent_tx, sent_rx) = std::sync::mpsc::channel();
        let sender = std::sync::Arc::new(
            move |snapshot: crate::distributed::worker_group::live::WorkerGroupLiveSnapshotV2| {
                sent_tx.send(snapshot).unwrap();
                Ok(())
            },
        ) as std::sync::Arc<LiveSnapshotSend>;
        // Keep idle liveness resends out of this observation-sequence test.
        // A zero interval lets a same-revision resend sampled before the census
        // offer reach the receiver before the next fresh observation.
        let session = WorkerGroupLiveSnapshotSession::new_with_sender(
            "bm-1".to_string(),
            2,
            Duration::from_secs(60),
            sender,
        )
        .unwrap();

        // Before the admission census lands, snapshots carry none.
        session.offer_snapshot(0, sample_phases(), sample_accumulator(), 0, false);
        let initial = sent_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        assert_eq!(initial.revision, 0);
        assert_eq!(initial.memory, None);

        session.offer_memory(census(0));
        session.offer_snapshot(
            60_000_000_000,
            sample_phases(),
            sample_accumulator(),
            0,
            false,
        );
        let carried = sent_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        assert_eq!(carried.revision, 1);
        assert_eq!(carried.memory.as_ref().map(|event| event.revision), Some(0));
        // The producing group's own frames never assert a controller identity.
        assert_eq!(carried.memory.as_ref().unwrap().worker_group_id, None);

        // A newer completed census replaces the one riding later snapshots.
        session.offer_memory(census(1));
        session.offer_snapshot(
            120_000_000_000,
            sample_phases(),
            sample_accumulator(),
            0,
            false,
        );
        let carried = sent_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        assert_eq!(carried.revision, 2);
        assert_eq!(carried.memory.as_ref().map(|event| event.revision), Some(1));

        // A duplicate or late-arriving older census never regresses the one
        // already carried.
        session.offer_memory(census(1));
        session.offer_memory(census(0));
        session.offer_snapshot(
            180_000_000_000,
            sample_phases(),
            sample_accumulator(),
            0,
            false,
        );
        let carried = sent_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        assert_eq!(carried.revision, 3);
        assert_eq!(carried.memory.as_ref().map(|event| event.revision), Some(1));
        session.finish_sender();
    }

    #[test]
    fn worker_group_live_session_warns_when_bounded_shutdown_detaches_sender() {
        struct ShutdownWarningSubscriber(std::sync::Arc<std::sync::atomic::AtomicUsize>);

        impl tracing::Subscriber for ShutdownWarningSubscriber {
            fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
                metadata.level() == &tracing::Level::WARN
                    && metadata.target()
                        == "aiperf_engine::distributed::worker_group::live_snapshot_shutdown"
            }

            fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }

            fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}

            fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}

            fn event(&self, event: &tracing::Event<'_>) {
                if self.enabled(event.metadata()) {
                    self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }

            fn enter(&self, _: &tracing::span::Id) {}

            fn exit(&self, _: &tracing::span::Id) {}
        }

        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let (finished_tx, finished_rx) = std::sync::mpsc::channel();
        let release_rx = std::sync::Arc::new(std::sync::Mutex::new(release_rx));
        let sender = {
            let release_rx = std::sync::Arc::clone(&release_rx);
            std::sync::Arc::new(
                move |_snapshot: crate::distributed::worker_group::live::WorkerGroupLiveSnapshotV2| {
                    started_tx.send(()).unwrap();
                    release_rx.lock().unwrap().recv().unwrap();
                    finished_tx.send(()).unwrap();
                    Ok(())
                },
            ) as std::sync::Arc<LiveSnapshotSend>
        };
        let session = WorkerGroupLiveSnapshotSession::new_with_sender(
            "bm-1".to_string(),
            7,
            Duration::ZERO,
            sender,
        )
        .unwrap();
        session.offer_snapshot(0, sample_phases(), sample_accumulator(), 0, false);
        started_rx
            .recv_timeout(Duration::from_secs(1))
            .expect("injected sender reached its blocking point");

        let warnings = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        tracing::subscriber::with_default(
            ShutdownWarningSubscriber(std::sync::Arc::clone(&warnings)),
            || session.finish_sender(),
        );

        assert_eq!(
            warnings.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "bounded shutdown must warn before detaching a blocked sender"
        );
        release_tx.send(()).unwrap();
        finished_rx
            .recv_timeout(Duration::from_secs(1))
            .expect("injected sender released after the bounded shutdown");
        tracing::subscriber::with_default(
            ShutdownWarningSubscriber(std::sync::Arc::clone(&warnings)),
            || session.finish_sender(),
        );
        assert_eq!(
            warnings.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "repeated shutdown after the sender stops must not report another detach"
        );
    }

    #[tokio::test]
    async fn worker_group_channels_reuse_one_admitted_purpose_sequence() {
        use crate::distributed::join::mac::{MacFrame, MacPurpose};
        use crate::distributed::join::{
            BuildIdentity, CompatibilityDescriptor, JOIN_VERSION, JoinAuthority, JoinRequest,
            MemberId, RUN_PROTOCOL_VERSION,
        };
        use aiperf_core::protocol::controller::join::{RunToken, TrustMode};
        let peer = velo::PeerInfo::new(
            velo::InstanceId::new_v4(),
            velo::WorkerAddress::from_encoded(vec![0x80]),
        );
        let local = velo::PeerInfo::new(
            velo::InstanceId::new_v4(),
            velo::WorkerAddress::from_encoded(vec![0x80]),
        );
        let token = RunToken::generate().unwrap();
        let compatibility = CompatibilityDescriptor {
            join_version: JOIN_VERSION,
            run_protocol_version: RUN_PROTOCOL_VERSION,
            credit_flow: false,
            build: BuildIdentity {
                source_tree: [1; 32],
                lockfile: [2; 32],
                features: [3; 32],
            },
            capabilities: 1,
            config_digest: [4; 32],
        };
        let request = JoinRequest::new(
            [1; 16],
            MemberId::WorkerGroup(0),
            TrustMode::Mac,
            compatibility.clone(),
            crate::distributed::admitted_session::registration_binding(&local, &peer, None)
                .unwrap(),
        )
        .unwrap();
        let authority =
            JoinAuthority::new(request.run_id, TrustMode::Mac, token.clone(), compatibility)
                .unwrap();
        let (_, keys) = authority
            .mac_challenge(&request)
            .unwrap()
            .respond(&token, &request)
            .unwrap();
        let guard =
            crate::distributed::admitted_session::AdmittedSessionGuard::worker(TrustMode::Mac, 0)
                .unwrap();
        guard
            .prepare(request.member, request.session_id, peer, Some(keys))
            .unwrap()
            .commit();
        let shared = std::sync::Arc::clone(&guard);
        let first = guard
            .submit_worker(
                MacPurpose::Heartbeat,
                bytes::Bytes::from_static(&[0]),
                |_, wire| async move { wire },
            )
            .await
            .unwrap();
        let second = shared
            .submit_worker(
                MacPurpose::Heartbeat,
                bytes::Bytes::from_static(&[1]),
                |_, wire| async move { wire },
            )
            .await
            .unwrap();
        assert_eq!(
            MacFrame::decode(&first).unwrap().sequence() + 1,
            MacFrame::decode(&second).unwrap().sequence()
        );
    }

    #[cfg(unix)]
    #[test]
    fn remote_dataset_landing_lease_is_private_and_cleans_up_on_drop() {
        use std::os::unix::fs::PermissionsExt;

        let path = {
            let lease = remote_dataset_landing_lease().unwrap();
            let path = lease.path().to_path_buf();
            assert_eq!(
                std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
                0o700
            );
            path
        };
        assert!(!path.exists());
    }

    #[test]
    fn controller_materialized_setup_failures_emit_dataset_diagnostics() {
        const CHILD_ENV: &str = "AIPERF_TEST_CONTROLLER_DATASET_SETUP_CHILD";
        const TEST_NAME: &str = concat!(
            module_path!(),
            "::",
            "controller_materialized_setup_failures_emit_dataset_diagnostics"
        );
        if std::env::var_os(CHILD_ENV).is_none() {
            run_isolated_child_test(TEST_NAME, CHILD_ENV, |_command| {});
            return;
        }

        let run = || {
            serde_json::from_value::<aiperf_core::config::model::BenchmarkRun>(serde_json::json!({
                "benchmark_id": "controller-dataset-setup",
                "artifact_dir": "/tmp/controller-dataset-setup",
                "cfg": {"datasets": [{
                    "type": "file",
                    "format": "mooncake_trace",
                    "path": "https://bucket.test/data.jsonl",
                    "sampling": "sequential",
                    "options": {}
                }]},
                "cli_command": null,
                "label": "",
                "random_seed": null,
                "planned_replay_traces": [],
                "sweep_id": null,
                "trial": 0,
                "variation": null,
                "variables": {}
            }))
            .expect("remote controller-materialized run")
        };
        let reports = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let on_error = {
            let reports = std::sync::Arc::clone(&reports);
            move |_run: &aiperf_core::config::model::BenchmarkRun, error: anyhow::Error| {
                reports.lock().unwrap().push(format!("{error:#}"));
                error
            }
        };
        let missing = tempfile::tempdir()
            .expect("direct-read parent")
            .path()
            .join("missing.jsonl");
        let direct_read =
            crate::distributed::run_admission::ControllerDatasetDelivery::ControllerMaterialized {
                direct_read: Some(missing),
                direct_read_sha256: Some("0".repeat(64)),
            };
        prepare_worker_group_dataset_with_error_handler(run(), &direct_read, None, &on_error)
            .err()
            .expect("a missing direct-read source fails during setup");
        let artifact_channel =
            crate::distributed::run_admission::ControllerDatasetDelivery::ControllerMaterialized {
                direct_read: None,
                direct_read_sha256: None,
            };
        prepare_worker_group_dataset_with_error_handler(run(), &artifact_channel, None, &on_error)
            .err()
            .expect("a missing artifact channel fails during setup");
        let reports = reports.lock().unwrap();
        assert_eq!(reports.len(), 2, "{reports:?}");
        assert!(
            reports[0].contains("capturing controller direct-read source"),
            "{reports:?}"
        );
        assert!(
            reports[1].contains("authenticated artifact channel"),
            "{reports:?}"
        );
    }

    struct ScopedWorkerGroupEnv(Vec<(&'static str, Option<std::ffi::OsString>)>);

    impl ScopedWorkerGroupEnv {
        fn capture(keys: &[&'static str]) -> Self {
            Self(
                keys.iter()
                    .map(|key| (*key, std::env::var_os(key)))
                    .collect(),
            )
        }

        fn set(&self, key: &'static str, value: impl AsRef<std::ffi::OsStr>) {
            unsafe { std::env::set_var(key, value) };
        }
    }

    impl Drop for ScopedWorkerGroupEnv {
        fn drop(&mut self) {
            for (key, value) in &self.0 {
                unsafe {
                    match value {
                        Some(value) => std::env::set_var(key, value),
                        None => std::env::remove_var(key),
                    }
                }
            }
        }
    }

    #[test]
    fn worker_group_ship_target_is_the_controller_coordinate() {
        assert_eq!(
            WorkerGroupRecordsShipper::ship_target(Some("tcp://controller:9500".to_owned())),
            Some("tcp://controller:9500".to_owned())
        );
    }

    #[test]
    fn configured_worker_group_missing_bootstrap_cannot_silently_disable_shipping() {
        use crate::distributed::partition::{WORKER_GROUP_COUNT_ENV, WORKER_GROUP_ID_ENV};

        const CHILD_ENV: &str = "AIPERF_TEST_MISSING_SHIPPER_SECURITY_CHILD";
        const TEST_NAME: &str = concat!(
            module_path!(),
            "::",
            "configured_worker_group_missing_bootstrap_cannot_silently_disable_shipping"
        );
        if std::env::var_os(CHILD_ENV).is_none() {
            run_isolated_child_test(TEST_NAME, CHILD_ENV, |_command| {});
            return;
        }

        let env = ScopedWorkerGroupEnv::capture(&[
            WORKER_GROUP_ID_ENV,
            WORKER_GROUP_COUNT_ENV,
            DISTRIBUTED_CONTROLLER_ADDR_ENV,
        ]);
        env.set(WORKER_GROUP_ID_ENV, "0");
        env.set(WORKER_GROUP_COUNT_ENV, "1");
        env.set(DISTRIBUTED_CONTROLLER_ADDR_ENV, "tcp://controller:9500");

        let error = match WorkerGroupRecordsShipper::from_env() {
            Err(error) => error,
            Ok(_) => panic!("configured worker group must fail when private bootstrap is missing"),
        };
        assert!(format!("{error:#}").contains("invalid distributed join data"));
    }

    #[test]
    fn detects_only_typed_file_path_datasets_for_ship() {
        let run: aiperf_core::config::model::BenchmarkRun =
            serde_json::from_value(serde_json::json!({
                "benchmark_id": "worker-source", "artifact_dir": "/tmp/worker-source",
                "cfg": {"datasets": [{
                    "type": "file", "format": "dag_jsonl", "path": "/traces/graph.jsonl",
                    "sampling": "sequential", "options": {}
                }]},
                "cli_command": null, "label": "", "random_seed": null,
                "planned_replay_traces": [], "sweep_id": null, "trial": 0,
                "variation": null, "variables": {}
            }))
            .expect("typed file run");
        assert_eq!(
            distributed_file_dataset_path_for_run(&run),
            Some(std::path::PathBuf::from("/traces/graph.jsonl"))
        );
        let mut no_dataset = run;
        no_dataset.cfg.datasets = None;
        assert_eq!(distributed_file_dataset_path_for_run(&no_dataset), None);
    }

    #[test]
    fn remote_selection_uses_the_actual_remote_index() {
        let run = |paths: &[&str]| {
            let datasets: Vec<_> = paths
                .iter()
                .map(|path| {
                    serde_json::json!({
                        "type": "file", "format": "single_turn", "path": path,
                        "sampling": "sequential", "options": {}
                    })
                })
                .collect();
            serde_json::from_value(serde_json::json!({
                "benchmark_id": "remote-index", "artifact_dir": "/tmp/remote-index",
                "cfg": {"datasets": datasets},
                "cli_command": null, "label": "", "random_seed": null,
                "planned_replay_traces": [], "sweep_id": null, "trial": 0,
                "variation": null, "variables": {}
            }))
            .expect("typed mixed run")
        };
        assert_eq!(
            distributed_file_dataset_path_for_run(&run(&[
                "/tmp/local.jsonl",
                "https://bucket.test/remote.jsonl",
            ])),
            Some(std::path::PathBuf::from("https://bucket.test/remote.jsonl"))
        );
        assert_eq!(
            distributed_file_dataset_path_for_run(&run(&[
                "https://bucket.test/remote.jsonl",
                "/tmp/local.jsonl",
            ])),
            Some(std::path::PathBuf::from("https://bucket.test/remote.jsonl"))
        );
    }

    /// Remote references select the controller's materialized serve plane;
    /// workers consume landed bytes instead of independently resolving them.
    #[test]
    fn remote_file_references_select_controller_materialized_sources() {
        for path in [
            "https://bucket.test/trace.parquet?X-Amz-Signature=secret",
            "hf://datasets/org/repo/traces.jsonl",
            "s3://bucket/trace.jsonl",
        ] {
            let run: aiperf_core::config::model::BenchmarkRun =
                serde_json::from_value(serde_json::json!({
                    "benchmark_id": "remote-source", "artifact_dir": "/tmp/remote-source",
                    "cfg": {"datasets": [{
                        "type": "file", "format": "single_turn", "path": path,
                        "sampling": "sequential", "options": {}
                    }]},
                    "cli_command": null, "label": "", "random_seed": null,
                    "planned_replay_traces": [], "sweep_id": null, "trial": 0,
                    "variation": null, "variables": {}
                }))
                .expect("typed remote file run");
            assert_eq!(
                distributed_file_dataset_path_for_run(&run),
                Some(std::path::PathBuf::from(path)),
                "{path} must select controller materialization and landed serving"
            );
        }
    }

    #[test]
    fn agent_session_exact_set_uses_landed_root_as_replay_root() {
        let manifest = crate::distributed::artifact_shipping::DatasetManifest {
            kind: "agent_session_set".to_owned(),
            base_name: "main.jsonl".to_owned(),
            files: vec!["main.jsonl".to_owned()],
        };
        assert!(manifest_has_local_replay_root(&manifest));
    }

    #[test]
    fn verified_source_channel_authority_is_independent_of_record_uploads() {
        assert_eq!(
            artifact_authority_for(false, Some("127.0.0.1:9600"), None, None),
            None
        );
        assert_eq!(
            channel_authority_for(Some("127.0.0.1:9600"), None, None),
            Some("127.0.0.1:9600".to_owned())
        );
        assert_eq!(
            channel_authority_for(None, Some("tcp://127.0.0.1:9999"), Some(9601)),
            Some("127.0.0.1:9601".to_owned())
        );
        assert_eq!(
            channel_authority_for(None, Some("file:/tmp/controller.rmp"), None),
            None
        );
    }

    #[test]
    fn artifact_dial_port_follows_the_controller_bind_when_only_it_is_set() {
        const CHILD_ENV: &str = "AIPERF_TEST_ARTIFACT_BIND_ONLY_CHILD";
        const TEST_NAME: &str = concat!(
            module_path!(),
            "::artifact_dial_port_follows_the_controller_bind_when_only_it_is_set"
        );
        if std::env::var_os(CHILD_ENV).is_none() {
            run_isolated_child_test(TEST_NAME, CHILD_ENV, |command| {
                command.env_remove(DISTRIBUTED_ARTIFACT_PORT_ENV);
                command.env_remove(DISTRIBUTED_ARTIFACT_ADDR_ENV);
            });
            return;
        }

        let env = ScopedWorkerGroupEnv::capture(&[
            crate::distributed::controller::CONTROLLER_ARTIFACT_BIND_ENV,
            DISTRIBUTED_CONTROLLER_ADDR_ENV,
            DISTRIBUTED_HTTP_ARTIFACT_SHIPPING_ENV,
        ]);
        env.set(
            crate::distributed::controller::CONTROLLER_ARTIFACT_BIND_ENV,
            "0.0.0.0:9711",
        );
        env.set(DISTRIBUTED_CONTROLLER_ADDR_ENV, "tcp://10.1.2.3:9500");
        env.set(DISTRIBUTED_HTTP_ARTIFACT_SHIPPING_ENV, "1");

        assert_eq!(artifact_dial_port(), Some(9711));
        for verified_channel in [false, true] {
            assert_eq!(
                configured_artifact_authority(verified_channel),
                Some("10.1.2.3:9711".to_owned())
            );
        }
    }

    #[test]
    fn artifact_dial_port_prefers_its_own_spelling_when_ports_conflict() {
        const CHILD_ENV: &str = "AIPERF_TEST_ARTIFACT_CONFLICTING_PORTS_CHILD";
        const TEST_NAME: &str = concat!(
            module_path!(),
            "::artifact_dial_port_prefers_its_own_spelling_when_ports_conflict"
        );
        if std::env::var_os(CHILD_ENV).is_none() {
            run_isolated_child_test(TEST_NAME, CHILD_ENV, |command| {
                command.env_remove(DISTRIBUTED_ARTIFACT_ADDR_ENV);
            });
            return;
        }

        let env = ScopedWorkerGroupEnv::capture(&[
            crate::distributed::controller::CONTROLLER_ARTIFACT_BIND_ENV,
            DISTRIBUTED_ARTIFACT_PORT_ENV,
            DISTRIBUTED_CONTROLLER_ADDR_ENV,
            DISTRIBUTED_HTTP_ARTIFACT_SHIPPING_ENV,
        ]);
        env.set(
            crate::distributed::controller::CONTROLLER_ARTIFACT_BIND_ENV,
            "0.0.0.0:9700",
        );
        env.set(DISTRIBUTED_ARTIFACT_PORT_ENV, "9711");
        env.set(DISTRIBUTED_CONTROLLER_ADDR_ENV, "tcp://10.1.2.3:9500");
        env.set(DISTRIBUTED_HTTP_ARTIFACT_SHIPPING_ENV, "1");

        assert_eq!(artifact_dial_port(), Some(9711));
        for verified_channel in [false, true] {
            assert_eq!(
                configured_artifact_authority(verified_channel),
                Some("10.1.2.3:9711".to_owned())
            );
        }
    }

    /// The controller's bind override names the same port this side dials. A
    /// deployment that moves the artifact plane off 9600 by setting only
    /// `AIPERF_CONTROLLER_ARTIFACT_BIND` must not leave every worker group dialing
    /// 9600, where nothing listens.
    #[test]
    fn the_controller_bind_names_the_port_this_side_dials() {
        assert_eq!(port_from_artifact_bind("0.0.0.0:9711"), Some(9711));
        assert_eq!(port_from_artifact_bind("127.0.0.1:1"), Some(1));
        // An IPv6 bracket form keeps the port after the last colon.
        assert_eq!(port_from_artifact_bind("[::]:9711"), Some(9711));
        // Values that name no usable port fall back to the default rather than
        // producing a bogus authority.
        assert_eq!(port_from_artifact_bind("0.0.0.0"), None);
        assert_eq!(port_from_artifact_bind(""), None);
        assert_eq!(port_from_artifact_bind("0.0.0.0:99999"), None);
        assert_eq!(port_from_artifact_bind("0.0.0.0:not-a-port"), None);
        assert_eq!(port_from_artifact_bind("0.0.0.0:0"), None);
        assert_eq!(port_from_artifact_bind("[::]:0"), None);

        // The derived port reaches the authority the worker actually dials.
        assert_eq!(
            artifact_authority_for(
                true,
                None,
                Some("tcp://10.1.2.3:9500"),
                port_from_artifact_bind("0.0.0.0:9711")
            ),
            Some("10.1.2.3:9711".to_owned())
        );
        // With neither spelling set the documented default is unchanged.
        assert_eq!(
            artifact_authority_for(true, None, Some("tcp://10.1.2.3:9500"), None),
            Some("10.1.2.3:9600".to_owned())
        );
    }

    #[test]
    fn registration_binds_explicit_source_capability_even_when_uploads_are_off() {
        assert_eq!(
            registration_channel_authority(None, Some("127.0.0.1:9600"), None, None),
            Some("127.0.0.1:9600".to_owned())
        );
        assert_eq!(registration_channel_authority(None, None, None, None), None);
        assert_eq!(
            registration_channel_authority(None, Some(""), None, None),
            None
        );
        assert_eq!(
            registration_channel_authority(None, None, Some("tcp://10.1.2.3:9500"), None),
            None,
            "an external worker without an explicit address offers no bearer"
        );
        assert_eq!(
            registration_channel_authority(Some("uploads:9600".to_owned()), None, None, None),
            Some("uploads:9600".to_owned())
        );
    }

    #[test]
    fn registration_session_coordinate_preserves_loopback_and_authority_precedence() {
        for (coordinate, derived) in [
            ("tcp://127.0.0.1:9601", Some("127.0.0.1:9711")),
            ("tcp://[::1]:9601", Some("[::1]:9711")),
            ("tcp://10.1.2.3:9500", None),
            ("uds:///tmp/controller.sock", None),
        ] {
            let coordinate = Some(coordinate);
            let authority = registration_channel_authority(None, None, coordinate, Some(9711));
            assert_eq!(authority.as_deref(), derived);
            validate_loopback_channel_registration(true, authority.as_deref(), coordinate)
                .expect("the same session coordinate drives registration and loopback validation");
            assert_eq!(
                registration_channel_authority(None, Some(""), coordinate, Some(9711)).as_deref(),
                derived,
                "an empty explicit source preserves coordinate fallback"
            );
            assert_eq!(
                registration_channel_authority(None, Some("source:9733"), coordinate, Some(9711)),
                Some("source:9733".to_owned()),
                "explicit source wins over the session coordinate"
            );
            assert_eq!(
                registration_channel_authority(
                    Some("uploads:9722".to_owned()),
                    Some("source:9733"),
                    coordinate,
                    Some(9711)
                ),
                Some("uploads:9722".to_owned()),
                "upload authority retains precedence over explicit source and coordinate"
            );
        }
    }

    #[test]
    fn explicit_loopback_source_authority_binds_registration_without_enabling_uploads() {
        for (coordinate, address) in [
            ("tcp://127.0.0.1:9601", "127.0.0.1:9600"),
            ("tcp://[::1]:9601", "[::1]:9600"),
        ] {
            for uploads_enabled in [false, true] {
                let upload =
                    artifact_authority_for(uploads_enabled, Some(address), Some(coordinate), None);
                assert_eq!(upload.is_some(), uploads_enabled);
                assert_eq!(
                    registration_channel_authority(upload, Some(address), Some(coordinate), None),
                    Some(address.to_owned()),
                    "the explicit remediation must request a registration bearer"
                );
                assert_eq!(
                    channel_authority_for(Some(address), Some(coordinate), None),
                    Some(address.to_owned()),
                    "the verified source channel must use the same authority"
                );
            }
            // With no explicit address, a loopback worker derives its bearer
            // from the retained controller coordinate and selected artifact port,
            // even when per-record uploads are disabled.
            for port in [None, Some(9711)] {
                for uploads_enabled in [false, true] {
                    assert_eq!(
                        registration_channel_authority(
                            artifact_authority_for(uploads_enabled, None, Some(coordinate), port),
                            None,
                            Some(coordinate),
                            port,
                        ),
                        channel_authority_for(None, Some(coordinate), port)
                    );
                }
            }
        }
    }

    #[test]
    fn loopback_channel_registration_validates_the_admitted_workers_own_authority() {
        for coordinate in ["tcp://127.0.0.1:9601", "tcp://[::1]:9601"] {
            for missing_address in [None, Some(""), Some("  ")] {
                let error =
                    validate_loopback_channel_registration(true, missing_address, Some(coordinate))
                        .expect_err("an admitted loopback channel needs the worker's authority");
                let diagnostic = error.to_string();
                assert!(diagnostic.contains("loopback_source_channel_address_required"));
                assert!(diagnostic.contains("AIPERF_DISTRIBUTED_ARTIFACT_ADDR"));
                assert!(diagnostic.contains("AIPERF_CONTROLLER_ARTIFACT_BIND"));
            }
            for address in ["127.0.0.1:9600", "[::1]:9600"] {
                validate_loopback_channel_registration(true, Some(address), Some(coordinate))
                    .expect("worker-provided authority is sufficient");
            }
            validate_loopback_channel_registration(false, None, Some(coordinate))
                .expect("a plain co-located run stays capability-free");
        }
        validate_loopback_channel_registration(true, None, Some("tcp://node0770:9601"))
            .expect("routable workers retain their independent derivation and protocol check");
        validate_loopback_channel_registration(true, None, None)
            .expect("a missing coordinate is not reclassified as loopback");
    }

    #[test]
    fn local_velo_transfer_matches_the_authenticated_receiver_flow_policy() {
        for coordinate in [
            "tcp://127.0.0.1:9601",
            "tcp://[::1]:9601",
            "tcp://localhost:9601",
            "uds:///tmp/controller.sock",
        ] {
            assert!(
                !velo_transfer_required(coordinate, false),
                "source-only/shared-FS {coordinate}"
            );
            assert!(
                velo_transfer_required(coordinate, true),
                "provisioned receiver {coordinate}"
            );
        }
        assert!(velo_transfer_required("tcp://10.1.2.3:9601", false));
    }

    #[test]
    fn remote_worker_groups_derive_routable_artifact_authority_from_their_controller_coordinate() {
        for (coordinate, expected) in [
            (
                "tcp://aiperf-controller.default.svc.cluster.local:9500",
                "aiperf-controller.default.svc.cluster.local:9600",
            ),
            (
                "tcp://slurm-rank0.cluster.example:9510",
                "slurm-rank0.cluster.example:9600",
            ),
        ] {
            assert_eq!(
                artifact_authority_for(true, None, Some(coordinate), None),
                Some(expected.to_owned()),
            );
        }
    }

    /// Whether this worker group would bind its loopback transport for `coordinate`.
    fn worker_binds_loopback(coordinate: &str) -> bool {
        matches!(
            worker_group_bind(coordinate)
                .expect("a tcp coordinate selects a bind")
                .0,
            crate::distributed::transport::connect::BindSpec::TcpLoopback
        )
    }

    /// Every co-location predicate must agree on the same controller coordinate.
    ///
    /// The controller decides whether to bind the artifact server and expect
    /// uploads, each worker group decides whether to resolve an artifact
    /// authority at all, and the worker group's own listener decides whether to
    /// bind loopback or every interface. All four must agree on a bracketed IPv6
    /// loopback coordinate: splitting `tcp://[::1]:9601` on the last `:` yields
    /// `[::1]`, which is not an `IpAddr`, so a text comparison against
    /// `localhost` would classify it as remote. `localhost:PORT` is the mirror
    /// case — the socket parser rejects it, so a listener predicate alone would
    /// fall through to a wildcard bind. A disagreement leaves the controller
    /// with no upload server while the worker group ships to one, and
    /// advertises every interface on a co-located run.
    #[test]
    fn every_co_location_predicate_agrees_on_a_bracketed_ipv6_loopback_coordinate() {
        for coordinate in [
            "tcp://[::1]:9601",
            "tcp://127.0.0.1:9601",
            "tcp://localhost:9601",
        ] {
            assert!(
                !velo_transfer_required(coordinate, false),
                "{coordinate}: velo treats a loopback coordinate as co-located"
            );
            assert_eq!(
                artifact_authority_for(true, None, Some(coordinate), None),
                None,
                "{coordinate}: a worker group resolves no artifact authority when co-located"
            );
            assert!(
                crate::distributed::controller::controller_coordinate_is_loopback(
                    Some(coordinate),
                    None
                ),
                "{coordinate}: the controller must agree it is co-located"
            );
            assert!(
                worker_binds_loopback(coordinate),
                "{coordinate}: the worker group must bind loopback, not every interface"
            );
        }
        // The SLURM rank-zero host form carries the bare host, never the coordinate.
        assert!(
            crate::distributed::controller::controller_coordinate_is_loopback(None, Some("::1"))
        );
        assert!(
            crate::distributed::controller::controller_coordinate_is_loopback(
                None,
                Some("127.0.0.1")
            )
        );
        assert!(
            crate::distributed::controller::controller_coordinate_is_loopback(
                None,
                Some("localhost")
            )
        );
        // A routable IPv6 controller stays cross-host on every predicate, so the
        // fix does not simply widen "loopback" to "any IPv6 address".
        assert!(velo_transfer_required("tcp://[fd00::1]:9601", false));
        assert_eq!(
            artifact_authority_for(true, None, Some("tcp://[fd00::1]:9601"), None),
            Some("[fd00::1]:9600".to_owned())
        );
        assert!(
            !crate::distributed::controller::controller_coordinate_is_loopback(
                Some("tcp://[fd00::1]:9601"),
                None
            )
        );
        assert!(
            !crate::distributed::controller::controller_coordinate_is_loopback(
                None,
                Some("fd00::1")
            )
        );
        assert!(!worker_binds_loopback("tcp://[fd00::1]:9601"));
        // `Ipv6Addr::is_loopback` recognizes only `::1`, not a mapped IPv4
        // loopback. Pin that deterministic remote verdict and all four consumers.
        let mapped = "tcp://[::ffff:127.0.0.1]:9601";
        let mapped_loopback = coordinate_address_is_loopback("[::ffff:127.0.0.1]:9601");
        assert!(!mapped_loopback);
        assert_eq!(
            !velo_transfer_required(mapped, false),
            mapped_loopback,
            "velo agrees on a v4-mapped literal"
        );
        assert_eq!(
            artifact_authority_for(true, None, Some(mapped), None).is_none(),
            mapped_loopback,
            "the artifact authority agrees on a v4-mapped literal"
        );
        assert_eq!(
            crate::distributed::controller::controller_coordinate_is_loopback(Some(mapped), None),
            mapped_loopback,
            "the controller agrees on a v4-mapped literal"
        );
        assert_eq!(
            worker_binds_loopback(mapped),
            mapped_loopback,
            "the worker listener agrees on a v4-mapped literal"
        );
    }

    #[test]
    fn k8s_injected_artifact_authority_overrides_the_controller_coordinate() {
        assert_eq!(
            artifact_authority_for(
                true,
                Some("artifact-upload.benchmark.svc.cluster.local:9600"),
                Some("tcp://controller.benchmark.svc.cluster.local:9500"),
                Some(9611),
            ),
            Some("artifact-upload.benchmark.svc.cluster.local:9600".to_owned())
        );
    }

    #[test]
    fn absent_propagation_is_not_a_negotiation_failure() {
        assert_eq!(
            super::negotiate_streaming_capability(
                0,
                &crate::runtime::extensions::BuiltinAIPerfRegistryFactory,
                None,
            ),
            Ok(()),
            "a non-streaming distributed run must not be gated by capability negotiation"
        );
    }

    #[cfg(feature = "streaming")]
    #[test]
    fn negotiation_failure_becomes_a_preflight_refusal_string() {
        use crate::distributed::streaming_capability::StreamingCapabilityPropagation;

        let propagation = StreamingCapabilityPropagation {
            version:
                crate::distributed::streaming_capability::STREAMING_CAPABILITY_PROPAGATION_VERSION,
            source: "not-a-registered-source".to_owned(),
            format: "not-a-registered-format".to_owned(),
            session: "not-a-registered-session".to_owned(),
            action_sink: "not-a-registered-sink".to_owned(),
            transport: "not-a-registered-transport".to_owned(),
            endpoint: None,
            source_digest: [0u8; 32],
            format_digest: [0u8; 32],
            session_digest: [0u8; 32],
            action_sink_digest: [0u8; 32],
            transport_digest: [0u8; 32],
            endpoint_digest: None,
            agreed_action_schema: "test.action.v1".to_owned(),
            agreed_fragment_schema: "test.fragment.v1".to_owned(),
            plan_digest: [0u8; 32],
        };
        let bytes = propagation.encode().expect("an owned DTO encodes");

        let refusal = super::negotiate_streaming_capability(
            0,
            &crate::runtime::extensions::BuiltinAIPerfRegistryFactory,
            Some(&bytes),
        )
        .expect_err("the stock registry has none of these factories");
        // This is the exact string that rides `WorkerGroupMessage::Preflight`.
        assert!(refusal.contains("stream_source"), "{refusal}");
        assert!(refusal.contains("not-a-registered-source"), "{refusal}");
    }

    #[cfg(all(unix, feature = "remote-datasets"))]
    #[tokio::test]
    async fn unprepared_remote_graph_static_admission_fails_without_network() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let address = listener.local_addr().unwrap();
        let run: aiperf_core::config::model::BenchmarkRun = serde_json::from_value(
            serde_json::json!({
                "benchmark_id": "worker-unprepared-graph", "artifact_dir": "/tmp/not-created",
                "cfg": {
                    "models": {"strategy": "round_robin", "items": [{"name": "model"}]},
                    "endpoint": {
                        "type": "chat", "urls": ["http://127.0.0.1:8000"],
                        "url_strategy": "round_robin", "streaming": true,
                        "per_chunk_usage": false, "polling_interval_seconds": 0.1,
                        "proxy_from_env": false, "use_legacy_max_tokens": false,
                        "use_server_token_count": false, "timeout_seconds": 21600.0,
                        "connection_reuse": "pooled", "ssl_verify": true,
                        "connection_limit": 2500, "keepalive_timeout": 300.0,
                        "download_video_content": false, "extra": {}, "headers": {},
                        "http2": false, "wait_for_model_timeout": 0.0,
                        "wait_for_model_interval": 5.0, "wait_for_model_mode": "inference"
                    },
                    "tokenizer": {"name": "model", "revision": "main", "trust_remote_code": false, "apply_chat_template": false},
                    "transport": {"type": "http"},
                    "runtime": {"workers": 1, "workers_min": null, "worker_groups": 1, "ui": "none"},
                    "replay_engine": "graph",
                    "datasets": [{"type": "file", "path": format!("http://{address}/small.dag.jsonl"), "sampling": "sequential", "options": {}}],
                    "phases": [{"name": "profiling", "type": "concurrency", "concurrency": 1, "requests": 1, "exclude_from_results": false, "seamless": false}]
                },
                "cli_command": null, "label": "", "random_seed": null,
                "planned_replay_traces": [], "sweep_id": null, "trial": 0,
                "variation": null, "variables": {}
            }),
        )
        .expect("unprepared remote worker run");
        let application =
            crate::runtime::application::Application::stock(format!("blake3:{}", "0".repeat(64)))
                .expect("stock application");
        let error = application
            .validate_run_static(
                &run,
                aiperf_workloads::static_validation::RunRole::WorkerGroup {
                    worker_group_id: 0,
                    worker_group_count: 1,
                },
            )
            .expect_err("worker admission requires a controller-prepared remote format");
        assert!(
            error
                .to_string()
                .contains("prepare and pin it before static admission")
        );
        assert!(
            listener.accept().is_err(),
            "worker admission contacted the origin"
        );
    }
}

#[cfg(feature = "test-util")]
#[doc(hidden)]
pub mod probe;
