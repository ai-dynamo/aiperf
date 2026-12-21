// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf kube profile` / `kube generate` canonical option declarations.
//!
//! The deployment owner (the oracle's `KubeOptions`) and the kube leaf
//! switches. `crate::kube::deploy` projects the
//! deployment flags onto the AIPerfJob spec; `crate::kube` reads the leaf
//! switches.

use aiperf_core::canonical_options;

use crate::kube::deploy::ImagePullPolicy;

canonical_options! {
    owner = kube;

    /// `--name`: Human-readable name for the benchmark job (DNS label, max 40 chars).
    #[option(
        cli(
            long = "name",
            heading = "Kubernetes",
            order = 1,
            help = "Human-readable name for the benchmark job (DNS label, max 40 chars)",
        ),
    )]
    name: String;

    /// `--image`: AIPerf container image to use for Kubernetes deployment.
    #[option(
        cli(
            long = "image",
            short = 'i',
            heading = "Kubernetes",
            order = 2,
            help = "AIPerf container image to use for Kubernetes deployment",
        ),
    )]
    image: String;

    /// `--image-pull-policy`: Image pull policy (Always, IfNotPresent, Never). Use 'Never' for minikube (or local clusters) with locally loaded images.
    #[option(
        cli(
            long = "image-pull-policy",
            heading = "Kubernetes",
            order = 3,
            value_parser = crate::kube::deploy::parse_image_pull_policy,
            help = "Image pull policy (Always, IfNotPresent, Never). Use 'Never' for minikube (or local clusters) with locally loaded images",
        ),
    )]
    image_pull_policy: ImagePullPolicy;

    /// `--total-workers`: Total number of workers, distributed across pods at the fixed 10-workers-per-pod packing factor; stamped onto the benchmark as runtime.workers.
    #[option(
        cli(
            long = "total-workers",
            heading = "Kubernetes",
            order = 4,
            value_parser = crate::kube::deploy::parse_positive_u32,
            help = "Total number of workers, distributed across pods at the fixed 10-workers-per-pod packing factor; stamped onto the benchmark as runtime.workers",
        ),
    )]
    total_workers: u32;

    /// `--ttl-seconds`: Seconds to keep pods after completion.
    #[option(
        cli(
            long = "ttl-seconds",
            heading = "Kubernetes",
            order = 5,
            help = "Seconds to keep pods after completion",
        ),
    )]
    ttl_seconds: u32;

    /// `--namespace`: Kubernetes namespace.
    #[option(
        cli(
            long = "namespace",
            heading = "Kubernetes",
            order = 6,
            short = 'n',
            help = "Kubernetes namespace",
        ),
    )]
    namespace: String;

    /// `--kubeconfig`: Path to the kubeconfig file.
    #[option(
        cli(
            long = "kubeconfig",
            heading = "Kubernetes",
            order = 7,
            help = "Path to the kubeconfig file for this invocation",
        ),
    )]
    kubeconfig: String;

    /// `--kube-context`: Kubeconfig context to use.
    #[option(
        cli(
            long = "kube-context",
            heading = "Kubernetes",
            order = 8,
            help = "Kubeconfig context to use for this invocation",
        ),
    )]
    kube_context: String;

    /// `--node-selector`: Node selector labels (JSON object or repeated key=value).
    #[option(
        cli(
            long = "node-selector",
            heading = "Kubernetes Node Placement",
            order = 9,
            shape = repeated,
            num_args = 1..,
            action = Append,
            help = "Node selector labels (JSON object or repeated key=value)",
        ),
    )]
    node_selector: Vec<String>;

    /// `--tolerations`: Pod tolerations as JSON object/array or repeated JSON values.
    #[option(
        cli(
            long = "tolerations",
            heading = "Kubernetes Node Placement",
            order = 10,
            shape = repeated,
            num_args = 1..,
            action = Append,
            help = "Pod tolerations as JSON object/array or repeated JSON values",
        ),
    )]
    tolerations: Vec<String>;

    /// `--queue-name`: Kueue LocalQueue name for gang-scheduling.
    #[option(
        cli(
            long = "queue-name",
            heading = "Kubernetes Scheduling",
            order = 11,
            help = "Kueue LocalQueue name for gang-scheduling",
        ),
    )]
    queue_name: String;

    /// `--priority-class`: Kueue WorkloadPriorityClass name for scheduling priority.
    #[option(
        cli(
            long = "priority-class",
            heading = "Kubernetes Scheduling",
            order = 12,
            help = "Kueue WorkloadPriorityClass name for scheduling priority",
        ),
    )]
    priority_class: String;

    /// `--annotations`: Additional pod annotations (KEY=VALUE, JSON object, or --annotations.KEY VALUE).
    #[option(
        cli(
            long = "annotations",
            heading = "Kubernetes Metadata",
            order = 13,
            shape = repeated,
            num_args = 1..,
            action = Append,
            help = "Additional pod annotations (KEY=VALUE, JSON object, or --annotations.KEY VALUE)",
        ),
    )]
    annotations: Vec<String>;

    /// `--labels`: Additional pod labels (KEY=VALUE, JSON object, or --labels.KEY VALUE).
    #[option(
        cli(
            long = "labels",
            heading = "Kubernetes Metadata",
            order = 14,
            shape = repeated,
            num_args = 1..,
            action = Append,
            help = "Additional pod labels (KEY=VALUE, JSON object, or --labels.KEY VALUE)",
        ),
    )]
    labels: Vec<String>;

    /// `--image-pull-secrets`: Image pull secret names.
    #[option(
        cli(
            long = "image-pull-secrets",
            heading = "Kubernetes Secrets",
            order = 15,
            shape = repeated,
            action = Append,
            help = "Image pull secret names",
        ),
    )]
    image_pull_secrets: Vec<String>;

    /// `--env-vars`: Extra environment variables (NAME=value, JSON object, or --env-vars.NAME value).
    #[option(
        cli(
            long = "env-vars",
            heading = "Kubernetes Secrets",
            order = 16,
            shape = repeated,
            num_args = 1..,
            action = Append,
            help = "Extra environment variables (NAME=value, JSON object, or --env-vars.NAME value)",
        ),
    )]
    env_vars: Vec<String>;

    /// `--env-from-secrets`: Environment variables from secrets (ENV_NAME=secret_name/key, JSON object, or --env-from-secrets.ENV_NAME secret_name/key).
    #[option(
        cli(
            long = "env-from-secrets",
            heading = "Kubernetes Secrets",
            order = 17,
            shape = repeated,
            num_args = 1..,
            action = Append,
            help = "Environment variables from secrets (ENV_NAME=secret_name/key, JSON object, or --env-from-secrets.ENV_NAME secret_name/key)",
        ),
    )]
    env_from_secrets: Vec<String>;

    /// `--secret-mounts`: Secret volume mounts as JSON object/array or repeated JSON values.
    #[option(
        cli(
            long = "secret-mounts",
            heading = "Kubernetes Secrets",
            order = 18,
            shape = repeated,
            num_args = 1..,
            action = Append,
            help = "Secret volume mounts as JSON object/array or repeated JSON values",
        ),
    )]
    secret_mounts: Vec<String>;

    /// `--service-account`: Service account name for pods.
    #[option(
        cli(
            long = "service-account",
            heading = "Kubernetes Secrets",
            order = 19,
            help = "Service account name for pods",
        ),
    )]
    service_account: String;

    /// `--operator`: Output or submit an AIPerfJob CR for the operator without probing the cluster for the CRD.
    #[option(
        cli(
            long = "operator",
            heading = "Kubernetes",
            order = 20,
            shape = optional_value,
            require_equals = true,
            value_parser = aiperf_workloads::resolve::options::config::values::parse_cyclopts_bool,
            help = "Output or submit an AIPerfJob CR for the operator without probing the cluster for the CRD",
        ),
    )]
    operator: bool;

    /// `--no-operator`: Render direct-mode manifests (JobSet, ConfigMap, RBAC) instead of an operator CR.
    #[option(
        cli(
            long = "no-operator",
            heading = "Kubernetes",
            order = 21,
            shape = optional_value,
            require_equals = true,
            value_parser = aiperf_workloads::resolve::options::config::values::parse_cyclopts_bool,
            help = "Render direct-mode manifests (JobSet, ConfigMap, RBAC) instead of an operator CR",
        ),
    )]
    no_operator: bool;

    /// `--manifest-dry-run`: Print the rendered manifests instead of submitting them.
    #[option(
        cli(
            long = "manifest-dry-run",
            heading = "Kubernetes",
            order = 22,
            shape = optional_value,
            require_equals = true,
            value_parser = aiperf_workloads::resolve::options::config::values::parse_cyclopts_bool,
            help = "Print the rendered manifests instead of submitting them",
        ),
    )]
    manifest_dry_run: bool;

    /// `--detach`: Return after submission instead of following completion.
    #[option(cli(long = "detach", heading = "Kubernetes", order = 23,
        shape = optional_value, require_equals = true,
        value_parser = aiperf_workloads::resolve::options::config::values::parse_cyclopts_bool,
        negation = "no-detach", negation_overrides = true,
        negation_help = "Follow benchmark completion and collect results",
        help = "Return after submission (default when stdout is not a terminal)"))]
    detach: bool;

    /// `--operator-namespace`: Select the operator results Service for collection.
    #[option(cli(long = "operator-namespace", heading = "Kubernetes", order = 24,
        help = "Operator results Service namespace for foreground collection"))]
    operator_namespace: String;
}
