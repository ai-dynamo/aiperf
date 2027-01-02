// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kubernetes vocabulary shared by every AIPerf process.
//!
//! These are the accepted external spellings: custom-resource coordinates,
//! label and annotation keys, container names, and the DNS name shapes
//! Kubernetes requires. They live at the workspace's lowest contract layer
//! because the operator writes them, the native `aiperf kube` client reads
//! them, and a mismatch between the two is a silent behavioral divergence
//! rather than a compile error.

/// Custom-resource coordinates for the AIPerf-owned kinds.
pub mod cr {
    /// API group for every AIPerf custom resource.
    pub const GROUP: &str = "aiperf.nvidia.com";
    /// API version for every AIPerf custom resource.
    pub const VERSION: &str = "v1alpha1";

    /// Plural resource name of `AIPerfJob`.
    pub const JOB_PLURAL: &str = "aiperfjobs";
    /// Kind of `AIPerfJob`.
    pub const JOB_KIND: &str = "AIPerfJob";
    /// Plural resource name of `AIPerfSweep`.
    pub const SWEEP_PLURAL: &str = "aiperfsweeps";
    /// Kind of `AIPerfSweep`.
    pub const SWEEP_KIND: &str = "AIPerfSweep";
    /// Plural resource name of `AIPerfEval`.
    pub const EVAL_PLURAL: &str = "aiperfevals";
    /// Kind of `AIPerfEval`.
    pub const EVAL_KIND: &str = "AIPerfEval";
}

/// Coordinates of the external JobSet custom resource.
pub mod jobset {
    /// JobSet API group.
    pub const GROUP: &str = "jobset.x-k8s.io";
    /// JobSet API version.
    pub const VERSION: &str = "v1alpha2";
    /// JobSet plural resource name.
    pub const PLURAL: &str = "jobsets";
}

/// Coordinates of the optional Kueue queueing custom resource.
pub mod kueue {
    /// Kueue API group.
    pub const GROUP: &str = "kueue.x-k8s.io";
    /// Kueue API version.
    pub const VERSION: &str = "v1beta1";
    /// Kueue `LocalQueue` plural resource name.
    pub const LOCAL_QUEUE_PLURAL: &str = "localqueues";
}

/// Label keys written by the JobSet controller.
pub mod jobset_labels {
    /// Pod index within a replicated job.
    pub const POD_INDEX: &str = "jobset.sigs.k8s.io/job-index";
    /// Owning JobSet resource name.
    pub const JOBSET_NAME: &str = "jobset.sigs.k8s.io/jobset-name";
    /// Replicated-job name within the JobSet.
    pub const REPLICATED_JOB_NAME: &str = "jobset.sigs.k8s.io/replicatedjob-name";
}

/// Label keys and values identifying AIPerf-owned resources.
pub mod labels {
    /// Standard application label key.
    pub const APP_KEY: &str = "app";
    /// Standard application label value.
    pub const APP_VALUE: &str = "aiperf";

    /// Unique benchmark job identifier.
    pub const JOB_ID: &str = "aiperf.nvidia.com/job-id";
    /// Human-readable benchmark name.
    pub const NAME: &str = "aiperf.nvidia.com/name";
    /// Parent resource name.
    #[cfg(any(test, feature = "test-util"))]
    pub const PARENT: &str = "aiperf.nvidia.com/parent";
    /// Trial number for repeated runs.
    #[cfg(any(test, feature = "test-util"))]
    pub const TRIAL: &str = "aiperf.nvidia.com/trial";

    /// Owning sweep name on a sweep child.
    pub const SWEEP: &str = "aiperf.nvidia.com/sweep";
    /// Immutable UID of the owning sweep.
    pub const SWEEP_UID: &str = "aiperf.nvidia.com/sweep-uid";
    /// Zero-based variation index of a sweep child.
    #[cfg(any(test, feature = "test-util"))]
    pub const VARIATION_INDEX: &str = "aiperf.nvidia.com/variation-index";
    /// Human-readable variation label of a sweep child.
    #[cfg(any(test, feature = "test-util"))]
    pub const VARIATION_LABEL: &str = "aiperf.nvidia.com/variation-label";
    /// Zero-based trial index of a sweep child.
    pub const TRIAL_INDEX: &str = "aiperf.nvidia.com/trial-index";
    /// Sweep run epoch a child belongs to.
    pub const SWEEP_RUN_EPOCH: &str = "aiperf.nvidia.com/sweep-run-epoch";
    /// Authored variation values carried for display.
    #[cfg(any(test, feature = "test-util"))]
    pub const VARIATION_VALUES: &str = "aiperf.nvidia.com/variation-values";
}

/// Label and annotation keys on per-role distributed-security bootstrap Secrets.
///
/// These must match the native submission shape exactly: both the reconciler
/// and surviving native tooling validate a bootstrap Secret by these keys.
pub mod bootstrap {
    /// Immutable run identity the bundle was minted for.
    pub const RUN_ID: &str = "aiperf.nvidia.com/run-id";
    /// Role the bundle is for: `controller` or `worker-group`.
    pub const ROLE: &str = "aiperf.nvidia.com/role";
    /// Hex sha256 digest of the bundle's `bootstrap` data key.
    #[cfg(any(test, feature = "test-util"))]
    pub const SHA256: &str = "aiperf.nvidia.com/sha256";
    /// Per-key digest annotation prefix; the key name is appended.
    pub const SHA256_PREFIX: &str = "aiperf.nvidia.com/sha256.";
}

/// Label keys for Kueue queue integration.
pub mod kueue_labels {
    /// Kueue local queue name for job admission.
    pub const QUEUE_NAME: &str = "kueue.x-k8s.io/queue-name";
    /// Kueue priority class for scheduling priority.
    pub const PRIORITY_CLASS: &str = "kueue.x-k8s.io/priority-class";
}

/// Annotation keys on AIPerf custom resources.
pub mod annotations {
    /// Target model name for the benchmark.
    pub const MODEL: &str = "aiperf.nvidia.com/model";
    /// Target inference endpoint URL.
    pub const ENDPOINT: &str = "aiperf.nvidia.com/endpoint";
    /// Marks the benchmark as finished.
    pub const BENCHMARK_COMPLETE: &str = "aiperf.nvidia.com/benchmark-complete";
    /// Set when completion handling begins for a job.
    ///
    /// A durable marker that survives operator pod restart, so the completion
    /// branch is not re-entered when a previous run crashed before the phase
    /// reached `Completed`.
    pub const COMPLETION_CLAIMED: &str = "aiperf.nvidia.com/completion-claimed";
    /// Durably assigns stable-startup failure cleanup to the operator.
    ///
    /// The value is the exact `status.startupIssue.fingerprint`. Mutually
    /// exclusive with [`COMPLETION_CLAIMED`] so cleanup cannot race a
    /// successful controller completion path.
    pub const STARTUP_FAILURE_CLAIMED: &str = "aiperf.nvidia.com/startup-failure-claimed";
    /// RFC3339 timestamp of the latest direct controller status push.
    pub const CONTROLLER_HEARTBEAT: &str = "aiperf.nvidia.com/controller-heartbeat";
}

/// Progress annotations patched onto the JobSet during benchmark execution.
///
/// External tools observe benchmark progress through these without connecting
/// to the controller pod's API.
pub mod progress_annotations {
    /// Current benchmark phase name.
    pub const PHASE: &str = "aiperf.nvidia.com/progress-phase";
    /// Completion percentage of the current phase.
    pub const PERCENT: &str = "aiperf.nvidia.com/progress-percent";
    /// Completed and total request counts.
    pub const REQUESTS: &str = "aiperf.nvidia.com/progress-requests";
    /// Human-readable status summary.
    pub const STATUS: &str = "aiperf.nvidia.com/progress-status";
    /// Controller-side outer-lifecycle state.
    ///
    /// One of `initializing`, `configuring`, `ready`, `profiling`,
    /// `processing`, `stopping`, `shutdown`. Mirrors `status.subPhase`, exposed
    /// as an annotation so `kubectl` one-liner watchers can poll without
    /// parsing status objects.
    pub const SYSTEM_STATE: &str = "aiperf.nvidia.com/system-state";
}

/// Annotation keys the sweep controller and operator use on private child objects.
pub mod private_annotations {
    /// Immutable UID of the private child job's source object.
    pub const JOB_UID: &str = "aiperf.nvidia.com/private-job-uid";
    /// Generation of the private child job's source object.
    pub const JOB_GENERATION: &str = "aiperf.nvidia.com/private-job-generation";
    /// Materialization digest of the private child job.
    pub const JOB_MATERIALIZATION: &str = "aiperf.nvidia.com/private-job-materialization";
    /// Digest of the private run configuration.
    pub const RUN_DIGEST: &str = "aiperf.nvidia.com/private-run-digest";
    /// Digest of the private source configuration.
    pub const SOURCE_DIGEST: &str = "aiperf.nvidia.com/private-source-digest";
    /// Name of the owning private sweep.
    pub const SWEEP_NAME: &str = "aiperf.nvidia.com/private-sweep-name";
    /// UID of the owning private sweep.
    pub const SWEEP_UID: &str = "aiperf.nvidia.com/private-sweep-uid";
    /// Generation of the owning private sweep.
    pub const SWEEP_GENERATION: &str = "aiperf.nvidia.com/private-sweep-generation";
    /// Run-config reference carried by a private child.
    pub const RUN_CONFIG: &str = "aiperf.nvidia.com/private-run-config";
    /// Native-derived remote-dataset presence carried by a private child.
    pub const REMOTE_DATASET: &str = "aiperf.nvidia.com/private-remote-dataset";
}

/// Annotation keys on `AIPerfEval` custody objects.
pub mod eval_annotations {
    /// Role a custody object was dispatched for.
    #[cfg(any(test, feature = "test-util"))]
    pub const ROLE_CREATE_DISPATCHED: &str = "aiperf.nvidia.com/eval-role-create-dispatched";
}

/// Label keys on `AIPerfEval` custody objects.
pub mod eval_labels {
    /// Identifies a custody object as belonging to one eval identity.
    #[cfg(any(test, feature = "test-util"))]
    pub const IDENTITY: &str = "aiperf.nvidia.com/eval-identity";
    /// Distinguishes a result receipt from a release receipt.
    #[cfg(any(test, feature = "test-util"))]
    pub const RECEIPT: &str = "aiperf.nvidia.com/eval-receipt";
}

/// Finalizer names the operator installs.
pub mod finalizers {
    /// Finalizer on every reconciled AIPerf custom resource.
    pub const CR: &str = "aiperf.nvidia.com/finalizer";
    /// Finalizer on a custody object holding an eval role.
    #[cfg(any(test, feature = "test-util"))]
    pub const EVAL_ROLE_CUSTODY: &str = "aiperf.nvidia.com/eval-role-custody";
    /// Finalizer on a custody object holding an eval allocation.
    #[cfg(any(test, feature = "test-util"))]
    pub const EVAL_ALLOCATION_CUSTODY: &str = "aiperf.nvidia.com/eval-allocation-custody";
    /// Finalizer on a custody object holding an eval intent.
    #[cfg(any(test, feature = "test-util"))]
    pub const EVAL_INTENT_CUSTODY: &str = "aiperf.nvidia.com/eval-intent-custody";
}

/// Container names used in pod specs and CLI commands.
pub mod containers {
    /// Lightweight sidecar serving exported result artifacts.
    pub const RESULTS_SIDECAR: &str = "results-sidecar";
    /// Native benchmark controller.
    pub const CONTROLLER: &str = "controller";
    /// Native distributed worker group.
    pub const WORKER_GROUP: &str = "worker-group";
}

/// Ports the native controller API and results sidecar expose.
pub mod ports {
    /// The operator's `K8sEnvironment.PORTS.API_SERVICE` default.
    ///
    /// One default for the operator's own client and for the controller role that
    /// binds it, so the two cannot drift apart the way the annotation and the bind
    /// did.
    pub const DEFAULT_API_SERVICE_PORT: u16 = 9090;

    /// Environment variable carrying the native controller API service port.
    ///
    /// One name, one value, three consumers: the operator resolves it into its
    /// port settings, the rendered controller container receives it so the role
    /// binds the same port, and the rendered controller Pod carries it as the
    /// `prometheus.io/port` annotation. The controller role reads this exact
    /// constant, so an override cannot point the annotation and the operator's
    /// progress client at a port nothing listens on.
    pub const API_SERVICE_PORT_ENV: &str = "AIPERF_K8S_PORT_API_SERVICE";

    /// Environment variable carrying the native results-sidecar port into its
    /// container.
    ///
    /// The operator resolves it into its results-sidecar port setting, the
    /// rendered results-sidecar container receives it so the role binds that
    /// port, and the same container declares it as the `results` port the CLI
    /// reads when it dials the sidecar.
    ///
    /// @env type: u16 (1..=65535)
    /// @env default: const
    /// @env description: Port the native controller-pod results sidecar (--kube-results-sidecar) listens on; the operator injects it from its results-sidecar port setting and dials the same port. An unset value silently uses the default; a non-Unicode, unparseable, or out-of-range value falls back with a warning so a malformed override cannot crash-loop the container that preserves the artifacts.
    pub const RESULTS_SIDECAR_PORT_ENV: &str = "AIPERF_RESULTS_SIDECAR_PORT";

    /// The operator's `K8sEnvironment.PORTS.RESULTS_SIDECAR` default.
    ///
    /// One default for the operator's own results client, the rendered
    /// results-sidecar container, the role that binds it, and the CLI's
    /// pod-backed result dialer, so they cannot drift apart.
    pub const DEFAULT_RESULTS_SIDECAR_PORT: u16 = 9091;
}

/// Environment variable selecting the apiserver TLS server name to verify.
///
/// Chaos hook: when `KUBERNETES_SERVICE_HOST` points at an L4 proxy
/// rather than at `kubernetes.default.svc`, the client verifies the apiserver
/// certificate against this hostname while still dialing the proxy host.
///
/// Shared vocabulary: the in-cluster operator engine and the native
/// `aiperf kube` client both read it, so both import this one literal instead
/// of carrying a private copy that could drift.
pub const APISERVER_TLS_SERVER_NAME_OVERRIDE_ENV: &str =
    "AIPERF_K8S_APISERVER_TLS_SERVER_NAME_OVERRIDE";

/// Name of the chaos-only hook that points the operator's progress client at
/// one controller HTTP base URL (`K8sEnvironment.CONTROLLER_HTTP_URL_OVERRIDE`).
///
/// Chaos hook: when set, controller API-port requests ignore the
/// per-job pod DNS and go to this URL (a toxiproxy front), so latency and
/// blackhole faults can be injected. The results-sidecar port keeps direct pod
/// DNS so salvage can bypass API-port faults. Operator scope only: nothing in
/// `profile` or the other roles reads it.
pub const CONTROLLER_HTTP_URL_OVERRIDE_ENV: &str = "AIPERF_K8S_CONTROLLER_HTTP_URL_OVERRIDE";

/// Name of the `coordination.k8s.io/v1` Lease a scoped operator writes into
/// every namespace it claims.
///
/// Shared vocabulary: the operator writes and renews it, and `aiperf kube list`
/// reads it to fill the `OWNER` column.
pub const LEASE_NAME: &str = "aiperf-operator";

/// Default namespace for the `aiperf-operator` Helm install.
///
/// Matches the chart's documented install command. Explicit operator
/// namespace/URL settings override it.
pub const DEFAULT_OPERATOR_NAMESPACE: &str = "aiperf-system";

/// Content type for an RFC 6902 JSON Patch body.
///
/// Every `patch_namespaced_*` call must pass this explicitly rather than
/// relying on a client default, which is JSON Patch for some clients and would
/// turn a merge-patch dict body into a 400.
#[cfg(any(test, feature = "test-util"))]
pub const JSON_PATCH_CONTENT_TYPE: &str = "application/json-patch+json";

/// Content type for an RFC 7386 JSON Merge Patch body.
#[cfg(any(test, feature = "test-util"))]
pub const MERGE_PATCH_CONTENT_TYPE: &str = "application/merge-patch+json";

/// Maximum size of a Kubernetes ConfigMap's serialized data.
pub const CONFIGMAP_MAX_SIZE_BYTES: u64 = 1_048_576;

/// Copy-pasteable JobSet install command surfaced by preflight when the CRD is missing.
pub const JOBSET_INSTALL_HINT: &str = "Install JobSet: kubectl apply --server-side -f https://github.com/kubernetes-sigs/jobset/releases/latest/download/manifests.yaml";

/// Maximum length of one DNS label, in bytes.
pub const DNS_LABEL_MAX: usize = 63;
/// Maximum length of a DNS subdomain, in bytes.
pub const DNS_SUBDOMAIN_MAX: usize = 253;

/// Whether `value` is a valid RFC 1123 DNS label.
///
/// A label is non-empty, at most [`DNS_LABEL_MAX`] bytes, lower-case
/// alphanumeric plus `-`, and must start and end alphanumeric. Kubernetes
/// requires this shape for namespaces and for the label components of an object
/// name.
#[must_use]
pub fn is_dns_label(value: &str) -> bool {
    if value.is_empty() || value.len() > DNS_LABEL_MAX {
        return false;
    }
    let bytes = value.as_bytes();
    if !bytes[0].is_ascii_lowercase() && !bytes[0].is_ascii_digit() {
        return false;
    }
    if !bytes[bytes.len() - 1].is_ascii_lowercase() && !bytes[bytes.len() - 1].is_ascii_digit() {
        return false;
    }
    bytes
        .iter()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-')
}

/// Whether `value` is a valid RFC 1123 DNS subdomain.
///
/// A subdomain is one or more dot-separated DNS labels, at most
/// [`DNS_SUBDOMAIN_MAX`] bytes. Kubernetes requires this shape for object
/// names such as an AIPerfJob, an AIPerfSweep, and a JobSet. Because every
/// dot-separated segment must be a non-empty label, no traversal segment,
/// scheme, port, or credential can match.
#[must_use]
pub fn is_dns_subdomain(value: &str) -> bool {
    if value.is_empty() || value.len() > DNS_SUBDOMAIN_MAX {
        return false;
    }
    value.split('.').all(is_dns_label)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dns_labels_accept_and_reject_the_right_shapes() {
        assert!(is_dns_label("bench"));
        assert!(is_dns_label("a"));
        assert!(is_dns_label("a1-b2"));
        assert!(is_dns_label("0"));
        assert!(is_dns_label(&"a".repeat(DNS_LABEL_MAX)));

        assert!(!is_dns_label(""));
        assert!(!is_dns_label("-a"));
        assert!(!is_dns_label("a-"));
        assert!(!is_dns_label("A"));
        assert!(!is_dns_label("a_b"));
        assert!(!is_dns_label("a.b"));
        assert!(!is_dns_label(&"a".repeat(DNS_LABEL_MAX + 1)));
    }

    #[test]
    fn dns_subdomains_accept_dotted_names_and_reject_traversal() {
        assert!(is_dns_subdomain("bench"));
        assert!(is_dns_subdomain("bench.example"));
        assert!(is_dns_subdomain("a.b.c"));

        assert!(!is_dns_subdomain(""));
        assert!(!is_dns_subdomain("bench."));
        assert!(!is_dns_subdomain(".bench"));
        assert!(!is_dns_subdomain("a..b"));
        // A traversal segment is not a DNS label, so it cannot match.
        assert!(!is_dns_subdomain(".."));
        assert!(!is_dns_subdomain("a/../b"));
        assert!(!is_dns_subdomain("http://host"));
        assert!(!is_dns_subdomain("host:8080"));
    }

    #[test]
    fn cr_coordinates_match_the_accepted_contract() {
        assert_eq!(cr::GROUP, "aiperf.nvidia.com");
        assert_eq!(cr::VERSION, "v1alpha1");
        assert_eq!(cr::JOB_PLURAL, "aiperfjobs");
        assert_eq!(cr::SWEEP_PLURAL, "aiperfsweeps");
        assert_eq!(cr::EVAL_PLURAL, "aiperfevals");
        assert_eq!(jobset::GROUP, "jobset.x-k8s.io");
        assert_eq!(jobset::VERSION, "v1alpha2");
    }

    #[test]
    fn patch_content_types_are_the_explicit_spellings() {
        assert_eq!(JSON_PATCH_CONTENT_TYPE, "application/json-patch+json");
        assert_eq!(MERGE_PATCH_CONTENT_TYPE, "application/merge-patch+json");
    }

    #[test]
    fn every_aiperf_key_uses_the_reserved_prefix() {
        // A key that drifts off the `aiperf.nvidia.com/` prefix silently
        // stops matching what the Python operator writes, and nothing else
        // in the build would catch it.
        let keys = [
            labels::JOB_ID,
            labels::NAME,
            labels::PARENT,
            labels::TRIAL,
            labels::SWEEP,
            labels::SWEEP_UID,
            labels::VARIATION_INDEX,
            labels::VARIATION_LABEL,
            labels::TRIAL_INDEX,
            labels::SWEEP_RUN_EPOCH,
            labels::VARIATION_VALUES,
            bootstrap::RUN_ID,
            bootstrap::ROLE,
            bootstrap::SHA256,
            annotations::MODEL,
            annotations::ENDPOINT,
            annotations::BENCHMARK_COMPLETE,
            annotations::COMPLETION_CLAIMED,
            annotations::STARTUP_FAILURE_CLAIMED,
            annotations::CONTROLLER_HEARTBEAT,
            progress_annotations::PHASE,
            progress_annotations::PERCENT,
            progress_annotations::REQUESTS,
            progress_annotations::STATUS,
            progress_annotations::SYSTEM_STATE,
            private_annotations::JOB_UID,
            private_annotations::JOB_GENERATION,
            private_annotations::JOB_MATERIALIZATION,
            private_annotations::RUN_DIGEST,
            private_annotations::SOURCE_DIGEST,
            private_annotations::SWEEP_NAME,
            private_annotations::SWEEP_UID,
            private_annotations::SWEEP_GENERATION,
            private_annotations::RUN_CONFIG,
            private_annotations::REMOTE_DATASET,
            eval_annotations::ROLE_CREATE_DISPATCHED,
            eval_labels::IDENTITY,
            eval_labels::RECEIPT,
            finalizers::CR,
            finalizers::EVAL_ROLE_CUSTODY,
            finalizers::EVAL_ALLOCATION_CUSTODY,
            finalizers::EVAL_INTENT_CUSTODY,
        ];
        for key in keys {
            assert!(
                key.starts_with("aiperf.nvidia.com/"),
                "{key} lost the reserved prefix"
            );
            assert!(
                key.len() > "aiperf.nvidia.com/".len(),
                "{key} has an empty suffix"
            );
        }
    }

    #[test]
    fn eval_custody_labels_match_the_accepted_spellings() {
        assert_eq!(eval_labels::IDENTITY, "aiperf.nvidia.com/eval-identity");
        assert_eq!(eval_labels::RECEIPT, "aiperf.nvidia.com/eval-receipt");
        assert_eq!(
            eval_annotations::ROLE_CREATE_DISPATCHED,
            "aiperf.nvidia.com/eval-role-create-dispatched"
        );
    }
}

/// The private run-digest spelling carried on operator-authored annotations.
///
/// One owner for this check, so the
/// operator cannot accept a digest in one place and refuse it in another.
pub mod digest {
    /// The algorithm prefix every run digest carries.
    pub const PREFIX: &str = "sha256:";

    /// The lowercase hex digest length.
    pub const HEX_LEN: usize = 64;

    /// Whether `value` is a well-formed run digest.
    ///
    /// Lowercase only: the digest is compared byte-for-byte elsewhere, so an
    /// uppercase spelling that passed here would fail there, and the refusal is
    /// better raised at the boundary that read it.
    #[must_use]
    pub fn is_run_digest(value: &str) -> bool {
        value.strip_prefix(PREFIX).is_some_and(|hex| {
            hex.len() == HEX_LEN
                && hex
                    .bytes()
                    .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
        })
    }
}

#[cfg(test)]
mod digest_tests {
    use super::digest::{HEX_LEN, is_run_digest};

    #[test]
    fn a_well_formed_digest_is_accepted() {
        let digest = format!("sha256:{}", "a1".repeat(32));
        assert_eq!(digest.len(), "sha256:".len() + HEX_LEN);
        assert!(is_run_digest(&digest));
    }

    #[test]
    fn every_malformed_shape_is_refused() {
        let cases: Vec<String> = vec![
            String::new(),
            "sha256:".to_owned(),
            "sha1:".to_owned() + &"a".repeat(HEX_LEN),
            format!("sha256:{}", "a".repeat(HEX_LEN - 1)),
            format!("sha256:{}", "a".repeat(HEX_LEN + 1)),
            // Uppercase hex: the digest is compared byte-for-byte elsewhere, so
            // accepting it here would defer the refusal to a worse place.
            format!("sha256:{}", "A".repeat(HEX_LEN)),
            format!("sha256:{}", "g".repeat(HEX_LEN)),
            format!("sha256:{}", "a".repeat(HEX_LEN - 1) + " "),
        ];
        for value in cases {
            assert!(!is_run_digest(&value), "must refuse {value:?}");
        }
    }
}
