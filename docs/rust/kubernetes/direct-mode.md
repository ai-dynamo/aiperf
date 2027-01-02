---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Direct Mode (no operator)
---

# Direct Mode (no operator)

Direct mode submits a benchmark without an AIPerf custom resource or the
operator reconciliation loop. The native `aiperf kube` CLI creates the
namespace-scoped Kubernetes resources needed for that run.

```bash
aiperf kube profile --config benchmark.yaml \
  --namespace aiperf-bench --no-operator
```

The target namespace must already exist.

Direct mode defaults the benchmark image to `nvcr.io/nvidia/aiperf:<version>` only
for a release build. A development or prerelease build of `aiperf` (for example
`0.16.0-dev.0`) has no published image to default to, so pass `--image` or set
`spec.image`.

## Resources and roles

The native direct-mode manifest generator creates a Role, RoleBinding,
immutable ConfigMap anchor, one per-run bootstrap Secret, and JobSet. The
controller pod combines the native `controller` with a `results-server`
container that serves the run's results; each worker pod runs one native
`worker-group`. The controller owns benchmark execution and final artifacts;
the `results-server` container exposes them during the terminal retention
window. There are no dataset, timing, records, event-bus, telemetry-manager,
worker-group manager, or record-processor containers.

## What changes without the operator

| Operator mode | Direct mode |
|---|---|
| Native operator watches AIPerf custom resources. | The native CLI creates the per-run Kubernetes resources. |
| Custom-resource lifecycle and operator result retention are available. | There is no AIPerf custom-resource reconciliation for the run. |
| Results may be retrieved through the operator-backed path. | Pod-backed results are retrieved with `aiperf kube results --from-pods`. |

Both modes use the native public CLI and native controller and worker-group
execution roles.

## Typical workflow

```bash
aiperf kube preflight --namespace aiperf-bench
aiperf kube profile --config benchmark.yaml \
  --namespace aiperf-bench --no-operator --detach
aiperf kube attach --job-id <job-id> --namespace aiperf-bench
aiperf kube results --job-id <job-id> --namespace aiperf-bench \
  --from-pods --shutdown
```

Omit `--detach` on a terminal to follow completion, collect artifacts and the
console summary, and shut down result serving automatically. Non-terminal stdout
defaults to detachment; `--no-detach` follows explicitly in automation. Ctrl+C
detaches the local client without cancelling the submitted workload.

> **Check planned inputs before submission.** Use `kube preflight --config
> benchmark.yaml --mode direct -n <namespace> -o json`. No existing AIPerf CR is
> required. Unknown and not-evaluated checks remain explicit in the report;
> a successful exit is not proof of image pulling or cluster-network connectivity.

> **Previews redact key material.** `--manifest-dry-run` and
> `kube generate --no-operator` print the full manifest with every Secret
> `data` value redacted (`<redacted>`) and the endpoint `api_key` redacted
> inside the embedded run config. A printed preview cannot be applied to run
> a benchmark: `<redacted>` is not valid base64, so
> the apiserver rejects the bootstrap Secret document at admission. The preview
> is a review/audit artifact only — submit for real with
> `kube profile --no-operator`, which creates the Secrets with the freshly
> minted material. Preview output is nondeterministic across invocations
> (each render mints fresh run keys).

Native direct submissions create an immutable ConfigMap anchor first, then bind
the generated JobSet, Role, RoleBinding and single `aiperf-<name>-bootstrap` Secret
to its acknowledged Kubernetes UID. `kube list` includes direct JobSets and
`kube list --watch` observes them alongside custom resources.

After retrieving results, remove the complete owned set:

```bash
aiperf kube delete <job-id> --kind direct --namespace aiperf-bench --force
```

Deletion verifies every member before acting, fences each effect with its observed
UID/resourceVersion, waits for the JobSet to disappear before removing bootstrap
material, and removes the anchor last. `kube cleanup` includes terminal direct
JobSets; `--all` also includes active ones. Referenced user Secrets are not owned
and are never deleted. Partial or conflicting teardown fails and retains support
resources for inspection. Resources without the ConfigMap anchor are not
deleted by this command: inspect and clean those manually rather than deleting
by name suffix. A 409 does not by itself imply a different controller owner.

`--from-pods` pins one Running controller Pod UID across listing and downloads.
It uses bounded HTTP requests over Kubernetes port-forward, without shelling out
to `kubectl`. Pod replacement is rejected before accepting transferred bytes.
`--shutdown` sends one UID-fenced terminal shutdown request only after collection;
a conflict fails without discarding downloaded files or retrying the mutation.

The controller API reports the terminal benchmark state while the controller and
results-server containers remain Running for collection. The default results-serving window is
28,800 seconds, set by `AIPERF_K8S_JOBSET_DIRECT_MODE_TTL_SECONDS`. Shutdown or
expiry ends serving; the separate JobSet completion TTL then begins with the
same duration. Without earlier shutdown, resources can therefore remain for two
windows plus Kubernetes cleanup delay. The results-server exit marker is separate
from authored artifacts. Forced termination or marker I/O failure can leave the
results-server container running; use the owned-resource deletion command above to recover.
A terminal Pod cannot be port-forwarded for result retrieval.

## Source anchors

The direct-mode path is owned by the `aiperf` crate's kube module, which drives
the `kube` crate's API client and its JobSet operator object.
