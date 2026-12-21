// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! In-cluster pod discovery for server-metrics scrape targets.
//!
//! Ports the oracle's `server_metrics/discovery/kubernetes.py`: list eligible
//! `Running` pods through the Kubernetes API and build one scrape URL per
//! advertised metrics path. Discovery is best-effort by contract — the oracle
//! warns and continues with the configured endpoints on every failure, so this
//! module returns an empty list rather than an error and never fails the run.
//!
//! Eligibility (any one is enough): the Dynamo opt-in label
//! `nvidia.com/metrics-enabled=true`, an `aiperf.nvidia.com/metrics-paths`
//! annotation, a container image matching a known inference-server signature,
//! or a user-authored label selector. The broad `prometheus.io/scrape=true`
//! annotation is deliberately not a trigger; `prometheus.io/{port,path,scheme}`
//! are honored only to build the URL of an already-eligible pod.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;

use aiperf_core::clock::Clock;
use k8s_openapi::api::core::v1::Pod;
use kube::api::{Api, ListParams};

/// Dynamo opt-in label marking a pod as a metrics source.
const DYNAMO_METRICS_ENABLED: &str = "nvidia.com/metrics-enabled";
/// Prometheus annotation naming the scrape port.
const PROM_PORT: &str = "prometheus.io/port";
/// Prometheus annotation naming the scrape path.
const PROM_PATH: &str = "prometheus.io/path";
/// Prometheus annotation naming the scrape scheme.
const PROM_SCHEME: &str = "prometheus.io/scheme";
/// AIPerf annotation listing several scrape paths, comma separated.
const AIPERF_METRICS_PATHS: &str = "aiperf.nvidia.com/metrics-paths";
/// Scrape scheme when the pod does not name one.
const DEFAULT_SCHEME: &str = "http";
/// Scrape path when the pod does not name one.
const DEFAULT_PATH: &str = "/metrics";
/// Container port name preferred over the first declared port.
const PREFERRED_PORT_NAME: &str = "metrics";
/// `discovery.namespace` value that lists every namespace.
pub const ALL_NAMESPACES: &str = "*";
/// Discovery budget, matching the oracle's `DEFAULT_DISCOVERY_TIMEOUT_S`.
pub const DEFAULT_DISCOVERY_TIMEOUT_NS: i64 = 30_000_000_000;
/// Namespace file the kubelet projects into every pod.
const SERVICE_ACCOUNT_NAMESPACE_FILE: &str =
    "/var/run/secrets/kubernetes.io/serviceaccount/namespace";
/// Kubernetes-injected marker that the process runs inside a cluster.
const IN_CLUSTER_ENV: &str = "KUBERNETES_SERVICE_HOST";
/// Operator-injected namespace of the pod running this benchmark.
const NAMESPACE_ENV: &str = "AIPERF_NAMESPACE";
/// Upper bound on the projected namespace file; the real file is a few bytes.
const SERVICE_ACCOUNT_NAMESPACE_LIMIT: u64 = 4096;
/// Container-image substrings identifying a supported inference server.
const INFERENCE_SERVER_IMAGE_MARKERS: [&str; 10] = [
    "vllm",
    "sglang",
    "tritonserver",
    "triton-server",
    "triton-inference-server",
    "tensorrt-llm",
    "tensorrtllm",
    "trt-llm",
    "trtllm",
    "dynamo",
];

/// Discovery mode resolved from the run's policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiscoveryMode {
    /// Discover only when running in a cluster.
    Auto,
    /// Require discovery; warn and skip outside a cluster.
    Kubernetes,
    /// Never discover.
    Disabled,
}

/// The discovery policy one run authored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveryPolicy {
    /// Selected mode.
    pub mode: DiscoveryMode,
    /// Namespace to list; `None` means the benchmark pod's own namespace.
    pub namespace: Option<String>,
    /// Label selector applied to the pod list.
    pub label_selector: Option<String>,
}

/// Host facts discovery reads once per run.
///
/// Split from the policy so the rules are testable without a cluster or a
/// process environment.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DiscoveryEnvironment {
    /// `KUBERNETES_SERVICE_HOST` present: the oracle's in-cluster gate.
    pub in_cluster: bool,
    /// `AIPERF_NAMESPACE`, else the projected ServiceAccount namespace.
    pub own_namespace: Option<String>,
}

impl DiscoveryEnvironment {
    /// Read the process environment and the projected namespace file.
    ///
    /// Both variables are injected by Kubernetes or the AIPerf operator rather
    /// than authored by a user running `aiperf`, so they are read through the
    /// env crate but carry no `@env` documentation fields: the generated
    /// environment reference documents AIPerf's own tunables.
    pub fn from_process() -> Self {
        Self {
            // An empty value is not an in-cluster marker; the oracle tests
            // truthiness (`bool(os.environ.get(...))`), not presence.
            in_cluster: aiperf_core::env::read_raw_os(IN_CLUSTER_ENV)
                .is_some_and(|value| !value.is_empty()),
            own_namespace: read_own_namespace(),
        }
    }
}

/// Read this pod's namespace from `AIPERF_NAMESPACE`, else the projected
/// ServiceAccount file.
///
/// The fixed Kubernetes system path is intentionally read through the path
/// the kubelet projected: that mount is a symlink, so a no-follow open would
/// always fail. The read stays bounded and a missing or non-UTF-8 file is
/// simply "unknown" — discovery then warns and skips.
fn read_own_namespace() -> Option<String> {
    let authored = aiperf_core::env::read_raw(NAMESPACE_ENV).ok().flatten();
    let authored = authored.map(|namespace| namespace.trim().to_owned());
    if let Some(namespace) = authored.filter(|namespace| !namespace.is_empty()) {
        return Some(namespace);
    }
    let file = std::fs::File::open(SERVICE_ACCOUNT_NAMESPACE_FILE).ok()?;
    let bytes = aiperf_core::fsio::artifact_file::read_open_file_bounded(
        file,
        SERVICE_ACCOUNT_NAMESPACE_LIMIT,
    )
    .ok()?;
    let namespace = String::from_utf8(bytes).ok()?;
    let namespace = namespace.trim();
    (!namespace.is_empty()).then(|| namespace.to_owned())
}

/// The subset of one Pod the discovery rules read.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PodView {
    /// Pod IP address, absent while the pod has no address yet.
    pub pod_ip: Option<String>,
    /// Pod labels.
    pub labels: BTreeMap<String, String>,
    /// Pod annotations.
    pub annotations: BTreeMap<String, String>,
    /// Containers, in declared order.
    pub containers: Vec<ContainerView>,
}

/// One container of a discovered pod.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ContainerView {
    /// Container image reference.
    pub image: Option<String>,
    /// Declared container ports, in declared order.
    pub ports: Vec<PortView>,
}

/// One declared container port.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PortView {
    /// Port name, when the container names it.
    pub name: Option<String>,
    /// Container port number.
    pub container_port: Option<i32>,
}

/// Lists the `Running` pods discovery considers.
///
/// A boxed future keeps the trait object-safe without an async-trait
/// attribute on every implementation; the production implementation is the
/// API server, and tests supply an in-memory list.
pub trait PodLister {
    /// List `Running` pods in `namespace` (or every namespace for
    /// [`ALL_NAMESPACES`]), optionally filtered by `label_selector`.
    fn list_running_pods<'a>(
        &'a self,
        namespace: &'a str,
        label_selector: Option<&'a str>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<PodView>, String>> + 'a>>;
}

/// Discover scrape URLs for the run's policy, bounded by the fixed budget.
///
/// Returns the sorted, de-duplicated URLs of every eligible pod. Every failure
/// contributes no endpoints; `mode: kubernetes` and an unresolvable namespace
/// warn, while `mode: auto` outside a cluster is deliberately silent (the
/// oracle's `auto` discovers nothing there and says nothing).
pub async fn discover_endpoints(
    policy: &DiscoveryPolicy,
    environment: &DiscoveryEnvironment,
    clock: Rc<dyn Clock>,
) -> Vec<String> {
    if policy.mode == DiscoveryMode::Disabled {
        return Vec::new();
    }
    if !environment.in_cluster {
        if policy.mode == DiscoveryMode::Kubernetes {
            tracing::warn!(
                "Server Metrics: Kubernetes discovery requested but not running in a cluster"
            );
        }
        return Vec::new();
    }
    let Some(namespace) = resolve_namespace(policy, environment) else {
        tracing::warn!(
            "Kubernetes metrics discovery skipped: cannot determine this pod's namespace \
             (AIPERF_NAMESPACE unset and {SERVICE_ACCOUNT_NAMESPACE_FILE} unreadable). Set \
             server_metrics.discovery.namespace explicitly."
        );
        return Vec::new();
    };
    tracing::info!("Server Metrics: Running Kubernetes endpoint discovery...");
    let label_selector = policy.label_selector.as_deref();
    let deadline = clock.clone().sleep(DEFAULT_DISCOVERY_TIMEOUT_NS);
    let listing = discover_with_lister(&KubePodLister, &namespace, label_selector);
    tokio::select! {
        urls = listing => urls,
        () = deadline => {
            tracing::warn!(
                "Server Metrics: Kubernetes discovery timed out after {}s; continuing with \
                 configured endpoints only (the native discovery budget is fixed)",
                DEFAULT_DISCOVERY_TIMEOUT_NS / 1_000_000_000,
            );
            Vec::new()
        }
    }
}

/// The namespace to list: the authored one, else this pod's own.
fn resolve_namespace(
    policy: &DiscoveryPolicy,
    environment: &DiscoveryEnvironment,
) -> Option<String> {
    policy
        .namespace
        .clone()
        .or_else(|| environment.own_namespace.clone())
}

/// Append discovered URLs to the configured ones without duplicates.
///
/// The oracle's `_merge_discovered_endpoints` keeps the configured order and
/// adds each discovered URL once, so a pod that advertises a URL the run
/// already authored does not double-scrape it.
pub fn merge_discovered_urls(urls: &mut Vec<String>, discovered: Vec<String>) -> usize {
    let mut added = 0;
    for url in discovered {
        if !urls.contains(&url) {
            urls.push(url);
            added += 1;
        }
    }
    added
}

/// List pods through `lister` and build their scrape URLs.
async fn discover_with_lister(
    lister: &dyn PodLister,
    namespace: &str,
    label_selector: Option<&str>,
) -> Vec<String> {
    // Python's API query uses truthiness while eligibility uses `is not None`:
    // an explicit empty selector opts in every returned pod without filtering.
    let filter = label_selector.filter(|selector| !selector.is_empty());
    let pods = match lister.list_running_pods(namespace, filter).await {
        Ok(pods) => pods,
        Err(message) => {
            tracing::warn!("{message}");
            return Vec::new();
        }
    };
    let mut urls = BTreeSet::new();
    for pod in &pods {
        urls.extend(pod_to_urls(pod, label_selector));
    }
    urls.into_iter().collect()
}

/// Build every scrape URL one pod advertises, or nothing when ineligible.
pub fn pod_to_urls(pod: &PodView, label_selector: Option<&str>) -> Vec<String> {
    let Some(pod_ip) = pod.pod_ip.as_deref().filter(|ip| !ip.is_empty()) else {
        return Vec::new();
    };
    if !is_eligible(pod, label_selector) {
        return Vec::new();
    }
    let Some(port) = resolve_port(pod, pod.annotations.get(PROM_PORT).map(String::as_str)) else {
        return Vec::new();
    };
    // The scheme is a pod annotation, so anyone who can annotate a pod in the
    // discovered namespace controls it. Pasting it into the URL unchecked would
    // let `http://attacker.example/x?` redirect the benchmark's scrape to
    // another host. Only the two schemes the fetcher speaks are honored; any
    // other value falls back to http with a warning.
    let scheme = match pod.annotations.get(PROM_SCHEME).map(String::as_str) {
        None => DEFAULT_SCHEME,
        Some(scheme) if matches!(scheme, "http" | "https") => scheme,
        Some(other) => {
            tracing::warn!(
                scheme = %other,
                "Kubernetes metrics discovery: ignoring a pod's {PROM_SCHEME} that is not http \
                 or https; using {DEFAULT_SCHEME}"
            );
            DEFAULT_SCHEME
        }
    };
    let paths = match pod
        .annotations
        .get(AIPERF_METRICS_PATHS)
        .filter(|paths| !paths.is_empty())
    {
        Some(multi_paths) => multi_paths
            .split(',')
            .map(str::trim)
            .filter(|path| !path.is_empty())
            .map(normalize_path)
            .collect::<Vec<_>>(),
        None => vec![normalize_path(
            pod.annotations
                .get(PROM_PATH)
                .map_or(DEFAULT_PATH, String::as_str),
        )],
    };
    // A literal IPv6 address must be bracketed to form a valid authority.
    let host = if pod_ip.contains(':') {
        format!("[{pod_ip}]")
    } else {
        pod_ip.to_owned()
    };
    paths
        .into_iter()
        .map(|path| format!("{scheme}://{host}:{port}{path}"))
        .collect()
}

/// Whether the pod was explicitly selected or looks like an inference server.
fn is_eligible(pod: &PodView, label_selector: Option<&str>) -> bool {
    if pod
        .labels
        .get(DYNAMO_METRICS_ENABLED)
        .is_some_and(|value| value.eq_ignore_ascii_case("true"))
    {
        return true;
    }
    if pod
        .annotations
        .get(AIPERF_METRICS_PATHS)
        .is_some_and(|paths| !paths.is_empty())
    {
        return true;
    }
    if has_inference_server_container(pod) {
        return true;
    }
    label_selector.is_some()
}

/// Whether any container image identifies a supported inference server.
fn has_inference_server_container(pod: &PodView) -> bool {
    pod.containers.iter().any(|container| {
        let image = container
            .image
            .as_deref()
            .unwrap_or_default()
            .to_lowercase();
        INFERENCE_SERVER_IMAGE_MARKERS
            .iter()
            .any(|marker| image.contains(*marker))
    })
}

/// Ensure a metrics path begins with a slash.
fn normalize_path(path: &str) -> String {
    if path.starts_with('/') {
        path.to_owned()
    } else {
        format!("/{path}")
    }
}

/// Resolve the annotation port, a named `metrics` port, or the first port.
fn resolve_port(pod: &PodView, annotation_port: Option<&str>) -> Option<i32> {
    if let Some(port) = annotation_port.and_then(|port| port.trim().parse::<i32>().ok()) {
        return Some(port);
    }
    let mut first_port = None;
    for container in &pod.containers {
        for port in &container.ports {
            let Some(container_port) = port.container_port.filter(|port| *port != 0) else {
                continue;
            };
            first_port.get_or_insert(container_port);
            if port.name.as_deref() == Some(PREFERRED_PORT_NAME) {
                return Some(container_port);
            }
        }
    }
    first_port
}

/// The API-server implementation of [`PodLister`].
struct KubePodLister;

impl PodLister for KubePodLister {
    fn list_running_pods<'a>(
        &'a self,
        namespace: &'a str,
        label_selector: Option<&'a str>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<PodView>, String>> + 'a>> {
        Box::pin(list_running_pods(namespace, label_selector))
    }
}

/// List `Running` pods through the in-cluster API server.
async fn list_running_pods(
    namespace: &str,
    label_selector: Option<&str>,
) -> Result<Vec<PodView>, String> {
    let config = kube::Config::incluster().map_err(|_| {
        "Kubernetes metrics discovery could not load in-cluster credentials".to_owned()
    })?;
    let client = kube::Client::try_from(config).map_err(|_| {
        "Kubernetes metrics discovery could not construct the API client".to_owned()
    })?;
    let pods: Api<Pod> = if namespace == ALL_NAMESPACES {
        Api::all(client)
    } else {
        Api::namespaced(client, namespace)
    };
    let mut params = ListParams::default().fields("status.phase=Running");
    if let Some(selector) = label_selector {
        params = params.labels(selector);
    }
    match pods.list(&params).await {
        Ok(listed) => Ok(listed.items.iter().map(pod_view).collect()),
        Err(error) => Err(pod_list_failure(namespace, &error)),
    }
}

/// SDK errors can echo proxy URLs, credentials, or API response bodies. Only
/// the numeric HTTP class is public; do not retain the underlying error chain.
fn pod_list_failure(namespace: &str, error: &kube::Error) -> String {
    match error {
        kube::Error::Api(response) if response.code == 403 => forbidden_message(namespace),
        kube::Error::Api(response) => {
            format!("Kubernetes pod list failed (HTTP {})", response.code)
        }
        _ => "Kubernetes pod list failed".to_owned(),
    }
}

/// Actionable RBAC guidance for a denied pod list.
fn forbidden_message(namespace: &str) -> String {
    if namespace == ALL_NAMESPACES {
        return "Server-metrics discovery was denied 'pods: list' across all namespaces \
                (HTTP 403). discovery.namespace='*' requires a ClusterRole granting \
                'pods: list' bound to the benchmark ServiceAccount. Select one namespace or \
                add the cluster-scoped grant."
            .to_owned();
    }
    format!(
        "Server-metrics discovery was denied 'pods: list' in namespace '{namespace}' \
         (HTTP 403). The benchmark ServiceAccount needs a Role granting pods get/list there. \
         Add the namespace and any custom ServiceAccounts to the chart's \
         serverMetricsDiscoveryNamespaces value."
    )
}

/// Project the API-server pod onto the fields the rules read.
fn pod_view(pod: &Pod) -> PodView {
    PodView {
        pod_ip: pod.status.as_ref().and_then(|status| status.pod_ip.clone()),
        labels: pod.metadata.labels.clone().unwrap_or_default(),
        annotations: pod.metadata.annotations.clone().unwrap_or_default(),
        containers: pod.spec.as_ref().map_or_else(Vec::new, |spec| {
            spec.containers
                .iter()
                .map(|container| ContainerView {
                    image: container.image.clone(),
                    ports: container.ports.as_ref().map_or_else(Vec::new, |ports| {
                        ports
                            .iter()
                            .map(|port| PortView {
                                name: port.name.clone(),
                                container_port: Some(port.container_port),
                            })
                            .collect()
                    }),
                })
                .collect()
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pod(ip: &str) -> PodView {
        PodView {
            pod_ip: Some(ip.to_owned()),
            ..PodView::default()
        }
    }

    fn with_annotation(pod: PodView, key: &str, value: &str) -> PodView {
        let mut pod = pod;
        pod.annotations.insert(key.to_owned(), value.to_owned());
        pod
    }

    fn with_image(pod: PodView, image: &str) -> PodView {
        let mut pod = pod;
        pod.containers.push(ContainerView {
            image: Some(image.to_owned()),
            ports: vec![PortView {
                name: None,
                container_port: Some(8000),
            }],
        });
        pod
    }

    #[test]
    fn inference_image_pod_gets_default_path_and_first_port() {
        let pod = with_image(pod("10.0.0.7"), "nvcr.io/nvidia/vllm:latest");
        assert_eq!(
            pod_to_urls(&pod, None),
            vec!["http://10.0.0.7:8000/metrics".to_owned()]
        );
    }

    #[test]
    fn prometheus_annotations_override_scheme_path_and_port() {
        let pod = with_image(pod("10.0.0.7"), "sglang-server");
        let pod = with_annotation(pod, PROM_PORT, "9090");
        let pod = with_annotation(pod, PROM_PATH, "stats");
        let pod = with_annotation(pod, PROM_SCHEME, "https");
        assert_eq!(
            pod_to_urls(&pod, None),
            vec!["https://10.0.0.7:9090/stats".to_owned()]
        );
    }

    #[test]
    fn a_non_http_scheme_annotation_falls_back_to_http() {
        let pod = with_image(pod("10.0.0.7"), "sglang-server");
        let pod = with_annotation(pod, PROM_SCHEME, "http://attacker.example/x?");
        assert_eq!(
            pod_to_urls(&pod, None),
            vec!["http://10.0.0.7:8000/metrics".to_owned()],
            "a pod annotation must not redirect the scrape to another host"
        );
    }

    #[test]
    fn multi_path_annotation_emits_one_url_per_path() {
        let pod = with_image(pod("10.0.0.7"), "tritonserver");
        let pod = with_annotation(pod, AIPERF_METRICS_PATHS, " /metrics , metrics-2 ,, ");
        let mut urls = pod_to_urls(&pod, None);
        urls.sort();
        assert_eq!(
            urls,
            vec![
                "http://10.0.0.7:8000/metrics".to_owned(),
                "http://10.0.0.7:8000/metrics-2".to_owned(),
            ]
        );
    }

    #[test]
    fn empty_multi_path_annotation_uses_the_single_path_or_default() {
        let pod = with_image(pod("10.0.0.7"), "vllm");
        let pod = with_annotation(pod, AIPERF_METRICS_PATHS, "");
        assert_eq!(pod_to_urls(&pod, None), ["http://10.0.0.7:8000/metrics"]);
        let pod = with_annotation(pod, PROM_PATH, "/custom");
        assert_eq!(pod_to_urls(&pod, None), ["http://10.0.0.7:8000/custom"]);
        // Nonempty delimiter-only input retains the oracle's empty-list semantics.
        let pod = with_annotation(pod, AIPERF_METRICS_PATHS, " , ");
        assert!(pod_to_urls(&pod, None).is_empty());
    }

    #[test]
    fn named_metrics_port_wins_over_the_first_declared_port() {
        let mut pod = pod("10.0.0.7");
        pod.containers.push(ContainerView {
            image: Some("vllm".to_owned()),
            ports: vec![
                PortView {
                    name: Some("http".to_owned()),
                    container_port: Some(8000),
                },
                PortView {
                    name: Some(PREFERRED_PORT_NAME.to_owned()),
                    container_port: Some(9100),
                },
            ],
        });
        assert_eq!(
            pod_to_urls(&pod, None),
            vec!["http://10.0.0.7:9100/metrics".to_owned()]
        );
    }

    #[test]
    fn dynamo_opt_in_label_makes_a_non_inference_pod_eligible() {
        let mut pod = pod("10.0.0.9");
        pod.labels
            .insert(DYNAMO_METRICS_ENABLED.to_owned(), "TRUE".to_owned());
        // A busybox image matches no inference-server marker, so the label is
        // the only path to eligibility here.
        pod.containers.push(ContainerView {
            image: Some("busybox:1.36".to_owned()),
            ports: vec![PortView {
                name: None,
                container_port: Some(8080),
            }],
        });
        assert_eq!(
            pod_to_urls(&pod, None),
            vec!["http://10.0.0.9:8080/metrics".to_owned()]
        );
        // The opt-in value is case-insensitive; anything else is not opt-in.
        pod.labels
            .insert(DYNAMO_METRICS_ENABLED.to_owned(), "yes-please".to_owned());
        assert!(pod_to_urls(&pod, None).is_empty());
    }

    #[test]
    fn unmarked_pod_is_skipped_without_a_label_selector() {
        let mut pod = pod("10.0.0.9");
        pod.containers.push(ContainerView {
            image: Some("busybox".to_owned()),
            ports: vec![PortView {
                name: None,
                container_port: Some(8080),
            }],
        });
        assert!(pod_to_urls(&pod, None).is_empty());
        assert_eq!(
            pod_to_urls(&pod, Some("app=busybox")),
            vec!["http://10.0.0.9:8080/metrics".to_owned()]
        );
    }

    #[test]
    fn pod_without_ip_or_port_is_skipped() {
        let no_ip = with_image(PodView::default(), "vllm");
        assert!(pod_to_urls(&no_ip, None).is_empty());
        let no_port = PodView {
            pod_ip: Some("10.0.0.7".to_owned()),
            containers: vec![ContainerView {
                image: Some("vllm".to_owned()),
                ports: Vec::new(),
            }],
            ..PodView::default()
        };
        assert!(pod_to_urls(&no_port, None).is_empty());
    }

    #[test]
    fn ipv6_pod_ip_is_bracketed() {
        let pod = with_image(pod("fd00::7"), "vllm");
        assert_eq!(
            pod_to_urls(&pod, None),
            vec!["http://[fd00::7]:8000/metrics".to_owned()]
        );
    }

    #[test]
    fn malformed_annotation_port_falls_back_to_the_container_port() {
        let pod = with_image(pod("10.0.0.7"), "vllm");
        let pod = with_annotation(pod, PROM_PORT, "not-a-port");
        assert_eq!(
            pod_to_urls(&pod, None),
            vec!["http://10.0.0.7:8000/metrics".to_owned()]
        );
    }

    #[test]
    fn namespace_resolution_prefers_the_authored_value() {
        let environment = DiscoveryEnvironment {
            in_cluster: true,
            own_namespace: Some("own".to_owned()),
        };
        let authored = DiscoveryPolicy {
            mode: DiscoveryMode::Auto,
            namespace: Some(ALL_NAMESPACES.to_owned()),
            label_selector: None,
        };
        assert_eq!(
            resolve_namespace(&authored, &environment).as_deref(),
            Some(ALL_NAMESPACES)
        );
        let inherited = DiscoveryPolicy {
            mode: DiscoveryMode::Auto,
            namespace: None,
            label_selector: None,
        };
        assert_eq!(
            resolve_namespace(&inherited, &environment).as_deref(),
            Some("own")
        );
        assert!(resolve_namespace(&inherited, &DiscoveryEnvironment::default()).is_none());
    }

    struct FakeLister {
        pods: Vec<PodView>,
        error: Option<String>,
    }

    impl PodLister for FakeLister {
        fn list_running_pods<'a>(
            &'a self,
            _namespace: &'a str,
            _label_selector: Option<&'a str>,
        ) -> Pin<Box<dyn Future<Output = Result<Vec<PodView>, String>> + 'a>> {
            let result = match &self.error {
                Some(error) => Err(error.clone()),
                None => Ok(self.pods.clone()),
            };
            Box::pin(std::future::ready(result))
        }
    }

    #[test]
    fn listing_deduplicates_and_sorts_urls() {
        let lister = FakeLister {
            pods: vec![
                with_image(pod("10.0.0.9"), "vllm"),
                with_image(pod("10.0.0.7"), "vllm"),
                with_image(pod("10.0.0.7"), "vllm"),
            ],
            error: None,
        };
        let urls = block_on(discover_with_lister(&lister, "ns", None));
        assert_eq!(
            urls,
            vec![
                "http://10.0.0.7:8000/metrics".to_owned(),
                "http://10.0.0.9:8000/metrics".to_owned(),
            ]
        );
    }

    #[test]
    fn a_failed_list_contributes_no_endpoints() {
        let lister = FakeLister {
            pods: vec![with_image(pod("10.0.0.9"), "vllm")],
            error: Some("Kubernetes pod list failed: boom".to_owned()),
        };
        assert!(block_on(discover_with_lister(&lister, "ns", None)).is_empty());
    }

    /// Drive a ready future to completion on a current-thread runtime.
    fn block_on<F: Future>(future: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("build test runtime")
            .block_on(future)
    }

    #[test]
    fn public_list_failures_drop_api_message_reason_and_transport_sources() {
        for code in [401, 403, 500] {
            let error = kube::Error::Api(kube::core::ErrorResponse {
                status: "Failure".to_owned(),
                code,
                reason: "proxy-canary".to_owned(),
                message: "https://scrape-user:private-canary@api.invalid/".to_owned(),
            });
            let public = pod_list_failure("bench", &error);
            assert!(!public.contains("canary"));
            assert!(!public.contains("scrape-user"));
            assert!(!public.contains("api.invalid"));
            assert!(public.contains(&code.to_string()));
        }
        let error = kube::Error::Service(Box::new(std::io::Error::other(
            "https://proxy-user:proxy-canary@proxy.invalid/",
        )));
        assert_eq!(
            pod_list_failure("bench", &error),
            "Kubernetes pod list failed"
        );
    }

    #[test]
    fn forbidden_message_names_the_scope() {
        assert!(forbidden_message("bench").contains("namespace 'bench'"));
        assert!(forbidden_message(ALL_NAMESPACES).contains("ClusterRole"));
    }

    #[test]
    fn merging_keeps_configured_order_and_skips_duplicates() {
        let mut urls = vec!["http://authored/metrics".to_owned()];
        let added = merge_discovered_urls(
            &mut urls,
            vec![
                "http://authored/metrics".to_owned(),
                "http://pod-a/metrics".to_owned(),
                "http://pod-b/metrics".to_owned(),
            ],
        );
        assert_eq!(added, 2);
        assert_eq!(
            urls,
            vec![
                "http://authored/metrics".to_owned(),
                "http://pod-a/metrics".to_owned(),
                "http://pod-b/metrics".to_owned(),
            ]
        );
    }

    #[test]
    fn an_empty_selector_explicitly_selects_unmarked_pods_without_filtering() {
        let mut pod = pod("10.0.0.9");
        pod.containers.push(ContainerView {
            image: Some("busybox".to_owned()),
            ports: vec![PortView {
                name: None,
                container_port: Some(8080),
            }],
        });
        assert!(pod_to_urls(&pod, None).is_empty());
        for selector in ["", "   ", "app=x"] {
            assert_eq!(
                pod_to_urls(&pod, Some(selector)),
                ["http://10.0.0.9:8080/metrics"]
            );
        }
        struct UnfilteredLister(PodView);
        impl PodLister for UnfilteredLister {
            fn list_running_pods<'a>(
                &'a self,
                namespace: &'a str,
                label_selector: Option<&'a str>,
            ) -> Pin<Box<dyn Future<Output = Result<Vec<PodView>, String>> + 'a>> {
                assert_eq!(namespace, "ns");
                assert_eq!(
                    label_selector, None,
                    "empty selector must not filter the API list"
                );
                Box::pin(std::future::ready(Ok(vec![self.0.clone()])))
            }
        }
        assert_eq!(
            block_on(discover_with_lister(&UnfilteredLister(pod), "ns", Some(""))),
            ["http://10.0.0.9:8080/metrics"],
        );
    }

    #[test]
    fn a_scrape_annotation_alone_does_not_make_a_pod_eligible() {
        let mut pod = pod("10.0.0.9");
        pod.annotations
            .insert("prometheus.io/scrape".to_owned(), "true".to_owned());
        pod.containers.push(ContainerView {
            image: Some("busybox".to_owned()),
            ports: vec![PortView {
                name: None,
                container_port: Some(8080),
            }],
        });
        assert!(pod_to_urls(&pod, None).is_empty());
    }

    /// A clock that never advances: the gating tests return before any sleep.
    struct NeverSleepingClock;

    impl Clock for NeverSleepingClock {
        fn now_ns(&self) -> i64 {
            0
        }

        fn sleep(self: Rc<Self>, _duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
            Box::pin(std::future::pending())
        }

        fn drive(
            self: Rc<Self>,
            _body: Pin<Box<dyn Future<Output = ()> + '_>>,
        ) -> aiperf_core::clock::RunOutcome {
            panic!("discovery gating never drives this clock")
        }
    }

    fn policy(mode: DiscoveryMode, namespace: Option<&str>) -> DiscoveryPolicy {
        DiscoveryPolicy {
            mode,
            namespace: namespace.map(str::to_owned),
            label_selector: None,
        }
    }

    fn environment(in_cluster: bool, own_namespace: Option<&str>) -> DiscoveryEnvironment {
        DiscoveryEnvironment {
            in_cluster,
            own_namespace: own_namespace.map(str::to_owned),
        }
    }

    fn gate(policy: &DiscoveryPolicy, environment: &DiscoveryEnvironment) -> Vec<String> {
        block_on(discover_endpoints(
            policy,
            environment,
            Rc::new(NeverSleepingClock),
        ))
    }

    #[test]
    fn disabled_mode_never_discovers() {
        assert!(
            gate(
                &policy(DiscoveryMode::Disabled, Some("ns")),
                &environment(true, None)
            )
            .is_empty()
        );
    }

    #[test]
    fn auto_mode_outside_a_cluster_discovers_nothing() {
        assert!(
            gate(
                &policy(DiscoveryMode::Auto, Some("ns")),
                &environment(false, None)
            )
            .is_empty()
        );
    }

    #[test]
    fn kubernetes_mode_outside_a_cluster_discovers_nothing() {
        assert!(
            gate(
                &policy(DiscoveryMode::Kubernetes, Some("ns")),
                &environment(false, None)
            )
            .is_empty()
        );
    }

    #[test]
    fn an_unresolvable_namespace_discovers_nothing() {
        for mode in [DiscoveryMode::Auto, DiscoveryMode::Kubernetes] {
            assert!(gate(&policy(mode, None), &environment(true, None)).is_empty());
        }
    }
}
