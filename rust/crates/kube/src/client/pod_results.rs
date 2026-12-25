// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A result retrieval session pins one controller incarnation and client authority.

use super::results_policy::MAX_ARTIFACT_BYTES;
use super::*;
use http_body_util::BodyExt as _;

fn detached() -> anyhow::Error {
    std::io::Error::new(
        std::io::ErrorKind::Interrupted,
        "result retrieval detached; benchmark was not cancelled",
    )
    .into()
}

/// Read one optional filename field from a controller result listing.
///
/// The sidecar reports `summaryFilename`/`consoleFilename` only when the file
/// is present, so a missing or non-string field means "use the default name",
/// never an empty filename.
fn listing_filename(value: &Value, field: &str) -> Option<String> {
    value
        .get(field)
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
}

/// Client configuration and Pod identity retained across listing and every file.
pub struct Session {
    config: config::Loaded,
    namespace: String,
    pod: String,
    uid: String,
    /// The results-sidecar port this Pod declares. Pinned with the UID so the
    /// listing and every download dial the same incarnation's port.
    results_port: u16,
}

/// The bound on a controller-API refusal body this client will echo.
///
/// The oracle prints `API returned HTTP {status}: {body}`, so the body is part
/// of the user-visible message. A refusal body is a small JSON error document;
/// the bound keeps a hostile or broken peer from streaming an unbounded body
/// into the CLI's stderr.
const MAX_REFUSAL_BODY_BYTES: usize = 64 * 1024;

/// An HTTP refusal is reported normally by the standalone shutdown command.
///
/// The body is retained because the oracle prints it and, since both
/// implementations exit 0 for a refusal, that message is the only signal a
/// user gets that the shutdown did not happen.
#[derive(Debug)]
pub struct ShutdownRefused {
    /// The status the controller API returned.
    pub status: hyper::StatusCode,
    /// The controller API's response body, truncated to 64 KiB and lossily
    /// decoded.
    pub body: String,
}

impl std::fmt::Display for ShutdownRefused {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "controller API returned HTTP {}",
            self.status.as_u16()
        )
    }
}

impl std::error::Error for ShutdownRefused {}

enum Request<'a> {
    Results(&'a str),
    Shutdown,
}

struct HttpConnection(tokio::task::JoinHandle<std::result::Result<(), hyper::Error>>);
impl Drop for HttpConnection {
    fn drop(&mut self) {
        self.0.abort();
    }
}

impl Session {
    pub(super) fn from_pod(config: config::Loaded, namespace: String, pod: &Pod) -> Result<Self> {
        ensure_dns_label(&namespace, "namespace")?;
        ensure_kubernetes_dns_subdomain(
            pod.metadata
                .name
                .as_deref()
                .context("controller has no Pod name")?,
            "controller Pod name",
        )?;
        Ok(Self {
            config,
            namespace,
            pod: pod
                .metadata
                .name
                .clone()
                .context("controller has no Pod name")?,
            uid: pod
                .metadata
                .uid
                .clone()
                .filter(|uid| !uid.is_empty())
                .context("controller has no Pod UID; cannot pin result identity")?,
            results_port: super::results_sidecar_port(pod),
        })
    }

    pub fn open(job_id: &str, namespace: Option<&str>) -> Result<Self> {
        ensure_dns_subdomain(job_id, "job ID")?;
        if let Some(namespace) = namespace {
            ensure_dns_label(namespace, "namespace")?;
        }
        let namespace = super::resolve_benchmark_namespace(namespace)?;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let config = load_client_config().await?;
            ensure_dns_label(&namespace, "namespace")?;
            let client = create_scoped_kubernetes_client(config.clone())?;
            let pods: Api<Pod> = Api::namespaced(client, &namespace);
            let listed = pods.list(&ListParams::default().labels(&controller_pod_selector(job_id)).limit(256)).await?;
            ensure!(listed.metadata.continue_.as_ref().is_none_or(String::is_empty), "controller result discovery truncated");
            let pod = lifecycle::select(&listed.items).ok_or(MissingController)?;
            ensure!(pod.status.as_ref().and_then(|status| status.phase.as_deref()) == Some("Running"),
                "pod-backed results require a Running controller Pod; a terminal Pod cannot be port-forwarded, use retained operator results when available");
            Self::from_pod(config, namespace, pod)
        })
    }

    pub fn files(&self) -> Result<PodResultListing> {
        let policy = results_policy::Policy::load()?;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let client = create_scoped_kubernetes_client(self.config.clone())?;
            let deadline = tokio::time::Instant::now() + policy.request;
            loop {
                let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
                ensure!(!remaining.is_zero(), "controller result readiness deadline exceeded");
                let bytes = self.request(client.clone(), Request::Results("/api/results/list"), MAX_ARTIFACT_BYTES, remaining).await?;
                let value: Value = serde_json::from_slice(&bytes).context("decode pinned controller result listing")?;
                if value.get("ready") == Some(&Value::Bool(true)) {
                    let files = value["files"].as_array().context("controller result listing has no files array")?.iter().map(|entry| {
                        let name = entry["name"].as_str().context("controller result file has no name")?.to_owned();
                        ensure_artifact_path(&name)?;
                        let size = entry["size"].as_u64().filter(|size| *size <= MAX_ARTIFACT_BYTES).context("controller result file size is invalid or exceeds the artifact bound")?;
                        Ok(PodResultFile {name,size})
                    }).collect::<Result<Vec<_>>>()?;
                    // The sidecar resolves the summary/console names from the
                    // run's recorded `artifacts.prefix`; carry them so a
                    // `--summary-only` caller selects the names this run wrote
                    // rather than the default names.
                    return Ok(PodResultListing {
                        files,
                        summary_filename: listing_filename(&value, "summaryFilename"),
                        console_filename: listing_filename(&value, "consoleFilename"),
                    });
                }
                ensure!(value.get("ready") == Some(&Value::Bool(false)), "controller result listing has no readiness verdict");
                tokio::select! {
                    signal = tokio::signal::ctrl_c() => { signal?; return Err(detached()) }
                    _ = tokio::time::sleep(Duration::from_millis(100).min(remaining)) => {}
                }
            }
        })
    }

    pub fn download(&self, filename: &str, expected_bytes: u64) -> Result<Vec<u8>> {
        let path = result_artifact_path(filename)?;
        ensure!(
            expected_bytes <= MAX_ARTIFACT_BYTES,
            "controller artifact exceeds size bound"
        );
        let policy = results_policy::Policy::load()?;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let client = create_scoped_kubernetes_client(self.config.clone())?;
            // Every arm returns on the final attempt, so this is bounded.
            let mut next_attempt = 0;
            loop {
                let attempt = next_attempt;
                next_attempt += 1;
                let outcome = self
                    .request(
                        client.clone(),
                        Request::Results(&path),
                        expected_bytes,
                        policy.download,
                    )
                    .await;
                match outcome {
                    Ok(bytes) if bytes.len() as u64 == expected_bytes => return Ok(bytes),
                    Ok(_) if attempt == policy.retries => {
                        anyhow::bail!("controller artifact length did not match its pinned listing")
                    }
                    Err(error)
                        if attempt == policy.retries
                            || error.downcast_ref::<std::io::Error>().is_some_and(|error| {
                                error.kind() == std::io::ErrorKind::Interrupted
                            }) =>
                    {
                        return Err(error);
                    }
                    _ => {}
                }
            }
        })
    }

    /// Shut down only the incarnation used by this session, without replaying a POST.
    pub fn shutdown(&self) -> Result<()> {
        let policy = results_policy::Policy::load()?;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let client = create_scoped_kubernetes_client(self.config.clone())?;
            self.request(
                client,
                Request::Shutdown,
                MAX_CONTROLLER_API_RESPONSE_BYTES,
                policy.control,
            )
            .await?;
            Ok(())
        })
    }

    async fn verify(&self, client: Client) -> Result<Pod> {
        let pods: Api<Pod> = Api::namespaced(client, &self.namespace);
        let pod = pods
            .get(&self.pod)
            .await
            .context("verify pinned controller Pod before accepting result bytes")?;
        ensure!(
            pod.metadata.uid.as_deref() == Some(self.uid.as_str())
                && pod.metadata.deletion_timestamp.is_none(),
            "controller Pod was replaced or is deleting; refusing to mix result incarnations"
        );
        ensure!(
            pod.status
                .as_ref()
                .and_then(|status| status.phase.as_deref())
                == Some("Running"),
            "pinned controller Pod is no longer Running"
        );
        Ok(pod)
    }

    async fn request(
        &self,
        client: Client,
        request: Request<'_>,
        maximum: u64,
        timeout: Duration,
    ) -> Result<Vec<u8>> {
        let is_shutdown = matches!(&request, Request::Shutdown);
        let transfer = async {
            let pod = self.verify(client.clone()).await?;
            // The controller API port is whatever the operator rendered onto
            // the Pod; the results sidecar dials the port the operator declared
            // for it, never a literal, so an override moves the dial with the
            // bind.
            let (path, port, method, expected_status) = match request {
                Request::Results(path) => (
                    path,
                    self.results_port,
                    hyper::Method::GET,
                    hyper::StatusCode::OK,
                ),
                Request::Shutdown => (
                    "/api/shutdown",
                    super::controller_api_port(&pod),
                    hyper::Method::POST,
                    hyper::StatusCode::OK,
                ),
            };
            let pods: Api<Pod> = Api::namespaced(client.clone(), &self.namespace);
            let mut forwarder = ControllerForwarder(
                pods.portforward(&self.pod, &[port])
                    .await
                    .context("port-forward pinned result controller")?,
            );
            let stream = forwarder
                .take_stream(port)
                .context("result port-forward has no stream")?;
            let (mut sender, connection) =
                hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(stream))
                    .await
                    .context("establish controller result HTTP connection")?;
            let _connection = HttpConnection(tokio::spawn(connection));
            let request = hyper::Request::builder()
                .method(method)
                .uri(path)
                .header("x-aiperf-controller-pod-uid", &self.uid)
                .header("host", "localhost")
                .header("connection", "close")
                .body(http_body_util::Empty::<bytes::Bytes>::new())?;
            let response = sender
                .send_request(request)
                .await
                .context("request pinned controller result")?;
            if is_shutdown && response.status().as_u16() >= 400 {
                // The oracle reports `API returned HTTP {status}: {body}`, and
                // `kube shutdown` exits 0 either way, so the body is the only
                // diagnostic the user gets. Read it bounded and best-effort: a
                // broken body must not replace the status the caller needs.
                let status = response.status();
                let mut body = response.into_body();
                let mut refusal = Vec::new();
                while let Some(frame) = body.frame().await {
                    let Ok(frame) = frame else { break };
                    let Some(data) = frame.data_ref() else {
                        continue;
                    };
                    let remaining = MAX_REFUSAL_BODY_BYTES.saturating_sub(refusal.len());
                    if remaining == 0 {
                        break;
                    }
                    let take = data.len().min(remaining);
                    refusal.extend_from_slice(&data[..take]);
                    if take < data.len() {
                        break;
                    }
                }
                return Err(ShutdownRefused {
                    status,
                    body: String::from_utf8_lossy(&refusal).into_owned(),
                }
                .into());
            }
            ensure!(
                is_shutdown || response.status() == expected_status,
                "controller API did not return expected HTTP {}",
                expected_status.as_u16()
            );
            let mut body = response.into_body();
            let mut bytes = Vec::new();
            while let Some(frame) = body.frame().await {
                let frame = frame.context("read controller result HTTP body")?;
                if let Some(data) = frame.data_ref() {
                    ensure!(
                        (bytes.len() as u64).saturating_add(data.len() as u64) <= maximum,
                        "controller result exceeds its advertised byte bound"
                    );
                    bytes.extend_from_slice(data);
                }
            }
            // Accepted shutdown may immediately terminate the Pod. The server's
            // UID fence is the final identity check for this non-replayed POST.
            if !is_shutdown {
                self.verify(client).await?;
            }
            Ok(bytes)
        };
        tokio::select! {
            signal = tokio::signal::ctrl_c() => { signal?; Err(detached()) }
            result = tokio::time::timeout(timeout, transfer) => result.context("controller result request deadline exceeded")?,
        }
    }
}

fn result_artifact_path(filename: &str) -> Result<String> {
    Ok(format!(
        "/api/results/files/{}",
        super::encoded_artifact_path(filename)?
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use kube::Config;

    fn pod(results_port: Option<i64>) -> Pod {
        let mut container = serde_json::json!({"name": "results-sidecar"});
        if let Some(port) = results_port {
            container["ports"] = serde_json::json!([{"name": "results", "containerPort": port}]);
        }
        serde_json::from_value(serde_json::json!({
            "metadata": {"name": "controller", "uid": "pod-uid"},
            "spec": {"containers": [container]},
        }))
        .expect("pod fixture")
    }

    fn session(results_port: Option<i64>) -> Session {
        let config = Config::new("http://127.0.0.1:1234".parse().unwrap());
        Session::from_pod(
            config::Loaded::unmanaged(config),
            "bench".to_owned(),
            &pod(results_port),
        )
        .expect("valid session")
    }

    #[test]
    fn pod_download_paths_preserve_filename_data() {
        let path = result_artifact_path("sub dir/my bench λ %2F #?.json").unwrap();
        assert_eq!(
            path,
            "/api/results/files/sub%20dir/my%20bench%20%CE%BB%20%252F%20%23%3F.json"
        );
        let request = hyper::Request::builder()
            .uri(path.as_str())
            .body(())
            .unwrap();
        assert_eq!(request.uri().path(), path);
        assert!(request.uri().query().is_none());
        for name in ["../secret", "/absolute", "a//b", "a\n.json"] {
            assert!(result_artifact_path(name).is_err(), "{name:?}");
        }
    }

    #[test]
    fn session_pins_the_declared_results_sidecar_port() {
        // The dialer must use the port the operator rendered onto the Pod, so
        // an override cannot leave result downloads on a dead literal.
        assert_eq!(session(Some(9191)).results_port, 9191);
        // A Pod that declares no results port keeps the documented default.
        assert_eq!(session(None).results_port, 9091);
    }
}
