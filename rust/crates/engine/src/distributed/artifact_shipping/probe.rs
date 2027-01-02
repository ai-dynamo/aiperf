// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Feature-only access to actual artifact credentials, lifecycle and streaming owners.

use super::*;

/// The production fixed TLS name.
pub const ARTIFACT_TLS_SERVER_NAME: &str = super::ARTIFACT_TLS_SERVER_NAME;
/// The production handshake deadline.
pub const TLS_HANDSHAKE_TIMEOUT: std::time::Duration = super::TLS_HANDSHAKE_TIMEOUT;

/// An injected resolver; its behavior remains authored by the integration suite.
pub type Resolver = Arc<
    dyn Fn(
            String,
        ) -> std::pin::Pin<
            Box<dyn std::future::Future<Output = io::Result<Vec<SocketAddr>>> + Send>,
        > + Send
        + Sync,
>;

/// A real bearer capability, without serialization or display access.
pub struct Bearer(super::ArtifactBearer);
impl Bearer {
    /// Construct a deterministic capability for a fixture.
    pub fn from_test_bytes(bytes: [u8; 32]) -> Self {
        Self(super::ArtifactBearer::from_test_bytes(bytes))
    }
    /// Hash the actual header bytes with the production implementation.
    pub fn digest_bytes(&self) -> [u8; 32] {
        self.0.digest_bytes()
    }
}

/// A real pinned-TLS artifact client.
#[derive(Clone)]
pub struct Client(super::ArtifactChannelClient);
impl Client {
    /// Construct through production pin and bearer validation.
    pub fn new(
        authority: String,
        config: ArtifactChannelServerConfig,
        bearer: Bearer,
    ) -> Result<Self> {
        super::ArtifactChannelClient::new(authority, config, bearer.0).map(Self)
    }
    /// Inject a fixture TLS configuration without changing transport behavior.
    pub fn with_tls(authority: String, tls: Arc<rustls::ClientConfig>) -> Self {
        Self(super::ArtifactChannelClient {
            authority,
            authorization: axum::http::HeaderValue::from_static(
                "Bearer 0000000000000000000000000000000000000000000000000000000000000000",
            ),
            tls,
            record_receiver_expected: false,
            resolver: artifact_resolver(),
            dns_recovery_budget: None,
        })
    }
    /// Read the actual HTTP authority.
    pub fn authority(&self) -> &str {
        &self.0.authority
    }
    /// Replace the authority for malformed-input coverage.
    pub fn set_authority(&mut self, authority: String) {
        self.0.authority = authority;
    }
    /// Borrow the actual pinned TLS configuration.
    pub fn tls(&self) -> &Arc<rustls::ClientConfig> {
        &self.0.tls
    }
    /// Inject the resolver used by the actual connection path.
    pub fn set_resolver(&mut self, resolver: Resolver) {
        self.0.resolver = resolver;
    }
    /// Set the actual cumulative DNS recovery allowance.
    pub fn set_dns_recovery_budget(&mut self, duration: std::time::Duration) {
        self.0.dns_recovery_budget = Some(DnsRecoveryBudget::new(duration));
    }
    /// Build an authenticated request with the production header builder.
    pub fn request<B>(&self, method: &str, path: &str, body: B) -> Result<hyper::Request<B>> {
        self.0.request(method, path, body)
    }
    /// Execute the actual DNS, pinned TLS and HTTP path without polling the body early.
    pub async fn connect_and_send<B>(
        &self,
        request: hyper::Request<B>,
        label: &str,
    ) -> Result<hyper::Response<hyper::body::Incoming>>
    where
        B: hyper::body::Body + Send + 'static,
        B::Data: Send,
        B::Error: Into<Box<dyn std::error::Error + Send + Sync>>,
    {
        self.0.connect_and_send(request, label).await
    }
}

/// The real reservation authority.
pub struct Registrar(super::ArtifactChannelRegistrar);
impl Registrar {
    /// Reserve through the actual uniqueness and range checks.
    pub fn prepare(&self, group: u32, digest: [u8; 32]) -> Result<RegistrationPlan> {
        self.0.prepare(group, digest).map(RegistrationPlan)
    }
    /// Return the production public pin configuration.
    pub fn server_config(&self) -> ArtifactChannelServerConfig {
        self.0.server_config()
    }
}
/// An actual reservation, including its rollback-on-drop ownership.
pub struct RegistrationPlan(super::ArtifactRegistrationPlan);
impl RegistrationPlan {
    /// Commit through the production registration transaction.
    pub fn commit(self) {
        self.0.commit();
    }
}

/// Actual supervisor accounting and retained watch notifications.
pub struct TaskMonitor(super::TestTaskMonitor);
impl TaskMonitor {
    /// Allocate the same monitor used by the server.
    pub fn new() -> Self {
        Self(super::TestTaskMonitor::new())
    }
    /// Wait for the actual live task count.
    pub async fn wait_for_at_least(&self, count: usize) {
        self.0.wait_for_at_least(count).await;
    }
    /// Wait for actual task ownership to drain.
    pub async fn wait_for_idle(&self) {
        self.0.wait_for_idle().await;
    }
    /// Wait for an actual upload writer guard.
    pub async fn wait_for_upload_writer(&self) {
        self.0.wait_for_upload_writer().await;
    }
}
impl Default for TaskMonitor {
    fn default() -> Self {
        Self::new()
    }
}

/// The actual blocking supervisor and cached join ownership.
pub struct BlockingTasks(super::ArtifactBlockingTasks);
impl BlockingTasks {
    /// Start the production supervisor with real monitor accounting.
    pub fn start(monitor: TaskMonitor) -> Self {
        Self(super::ArtifactBlockingTasks::start(monitor.0))
    }
    /// Borrow the actual supervisor task for abort coverage.
    pub fn task(&self) -> Option<&JoinHandle<()>> {
        self.0.task.as_ref()
    }
    /// Join through the production cached-error path.
    pub async fn join(&mut self) -> Result<()> {
        self.0.join().await
    }
}

/// The actual cancellation-safe lifecycle owner.
pub struct Lifecycle(super::ArtifactUploadLifecycle);
impl Lifecycle {
    /// Transfer fixture-created tasks into the real lifecycle owner.
    pub fn from_tasks(
        application: JoinHandle<()>,
        admission: JoinHandle<()>,
        monitor: TaskMonitor,
    ) -> Self {
        Self(super::ArtifactUploadLifecycle {
            runtime: tokio::runtime::Handle::current(),
            can_spawn_reaper: true,
            application_shutdown_tx: None,
            application_force_tx: None,
            admission_shutdown_tx: None,
            application_task: Some(application),
            admission_task: Some(admission),
            application_error: None,
            admission_error: None,
            blocking_tasks: None,
            task_monitor: monitor.0,
        })
    }
    /// Observe the production cached application failure.
    pub fn has_application_error(&self) -> bool {
        self.0.application_error.is_some()
    }
    /// Borrow the actual retained admission task.
    pub fn admission_task(&self) -> Option<&JoinHandle<()>> {
        self.0.admission_task.as_ref()
    }
    /// Join through the production lifecycle implementation.
    pub async fn join(&mut self) -> Result<()> {
        self.0.join().await
    }
}

impl ArtifactUploadServer {
    /// Clone the real registration authority for integration coverage.
    pub fn registrar_for_probe(&self) -> Registrar {
        Registrar(self.registrar())
    }
    /// Read the admitted generation's actual private candidate directory.
    pub fn candidate_dir_for_probe(&self, group: u32) -> Option<PathBuf> {
        match self
            .registrar
            .authorization_state
            .read()
            .slots
            .get(group as usize)
        {
            Some(ArtifactAuthorizationSlot::Authorized(_, generation)) => {
                Some(generation.path.clone())
            }
            _ => None,
        }
    }
    /// Clone the real supervisor monitor.
    pub fn task_monitor_for_probe(&self) -> TaskMonitor {
        TaskMonitor(self.task_monitor.clone())
    }
    /// Borrow the actual retained completion watch sender.
    pub fn done_for_probe(&self) -> &watch::Sender<HashSet<u32>> {
        &self.state.done
    }
}

/// Bind through the actual backlog-preserving listener implementation.
pub async fn bind_artifact_listener(bind: SocketAddr) -> Result<std::net::TcpListener> {
    super::bind_artifact_listener(bind).await
}
/// Read the actual upload timeout policy.
pub fn artifact_upload_timeout() -> std::time::Duration {
    super::artifact_upload_timeout()
}
/// Compute the production atomic-upload temporary path.
pub fn part_path_for(path: &Path) -> PathBuf {
    super::part_path_for(path)
}
/// Ship through the actual bounded streaming producer and done marker.
pub async fn ship_worker_group_artifacts(
    client: &Client,
    group: u32,
    root: &Path,
    relatives: &[String],
) -> Result<()> {
    super::ship_worker_group_artifacts(&client.0, group, root, relatives).await
}
/// Execute one actual streaming artifact upload.
pub async fn upload_one(client: &Client, group: u32, relative: &str, source: &Path) -> Result<()> {
    super::upload_one(&client.0, group, relative, source).await
}
/// Execute the actual status-draining HTTP request.
pub async fn send_request<B>(client: &Client, request: hyper::Request<B>) -> Result<StatusCode>
where
    B: hyper::body::Body + Send + 'static,
    B::Data: Send,
    B::Error: Into<Box<dyn std::error::Error + Send + Sync>>,
{
    super::send_request(&client.0, request).await
}
/// Post the production authenticated completion marker.
pub async fn post_done(client: &Client, group: u32) -> Result<()> {
    super::post_done(&client.0, group).await
}
/// Download through the production bounded decoder and atomic publication.
pub async fn fetch_dataset_to_file(client: &Client, name: &str, destination: &Path) -> Result<()> {
    super::fetch_dataset_to_file(&client.0, name, destination).await
}
/// Fetch and validate the production manifest.
pub async fn fetch_dataset_manifest(client: &Client) -> Result<DatasetManifest> {
    super::fetch_dataset_manifest(&client.0).await
}
/// Reconstruct through the production path and manifest validation.
pub async fn reconstruct_shipped_dataset(
    client: &Client,
    manifest: &DatasetManifest,
    destination: &Path,
) -> Result<PathBuf> {
    super::reconstruct_shipped_dataset(&client.0, manifest, destination).await
}
