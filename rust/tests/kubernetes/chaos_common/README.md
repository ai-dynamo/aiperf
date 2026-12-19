<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AIPerf Chaos Common — Unified Fault-Injection Module

This module hosts the shared fault-injection primitives (registries, ABCs,
marks, and helpers) that the unified chaos suite uses to express
reproducible fault scenarios across the AIPerf data plane and
control plane.

## Status

The shared injector registry and its hermetic adapter-contract tests are
present and run in the trusted Kubernetes gate. AIPerf cluster fault scenarios
live in `tests/kubernetes/chaos/` and `tests/kubernetes/chaos_aiperf/`.

## Cilium-on-kind

### Why this matters

An egress-blackhole scenario against the Hugging Face Hub needs a
NetworkPolicy-aware CNI to inject the fault it claims to. The default Kind CNI
(`kindnet`) is NOT NetworkPolicy-aware — it silently ignores egress
rules. Without Cilium (or Calico, or a real cluster whose CNI honors
NetworkPolicy), the test cannot actually block the egress it asserts
against, and any "passing" result would be a false positive.

### The decision (option c)

Such a scenario uses `@cilium_on_kind_required` from
`tests/kubernetes/chaos_common/marks.py`, which is
`pytest.mark.xfail(condition=not os.environ.get("KIND_HAS_CILIUM"), strict=True, reason=...)`.
When `KIND_HAS_CILIUM` is unset (the default), the condition is true, so
the test still runs but its failure is recorded as an expected failure —
visibly present in the suite with a documented flip-to-pass condition.
When the env var is set, the condition is false and the mark does not
apply at all: a real failure on a Cilium-enforcing cluster becomes a loud
pytest failure rather than a recorded xfail.

### Recipe to enable an egress-blackhole scenario

Three approaches, in order of preference:

#### Recipe A — Existing real cluster (recommended for CI)

If the test target is a real cluster whose CNI already honors
NetworkPolicy (GKE, EKS, AKS, any Cilium/Calico-equipped cluster),
just set the env var when invoking pytest:

```bash
export KIND_HAS_CILIUM=1
uv run pytest tests/kubernetes/chaos -v
```

One env var, no other changes. The gate is named `KIND_HAS_CILIUM`, but
any CNI that enforces NetworkPolicy egress satisfies the gate.

#### Recipe B — Cilium on Kind

Bring up a dedicated kind cluster with the default CNI disabled, then
install Cilium via Helm:

```bash
kind create cluster --name aiperf-pytest-cilium --config <(cat <<EOF
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
networking:
  disableDefaultCNI: true
  kubeProxyMode: none
EOF
)

helm repo add cilium https://helm.cilium.io/
helm repo update

helm install cilium cilium/cilium --version 1.16.4 \
  --namespace kube-system \
  --set kubeProxyReplacement=true \
  --set k8sServiceHost=aiperf-pytest-cilium-control-plane \
  --set k8sServicePort=6443

kubectl --context kind-aiperf-pytest-cilium \
  wait --for=condition=Ready pod -l k8s-app=cilium \
  -n kube-system --timeout=180s

export KIND_HAS_CILIUM=1
export KUBECONFIG=$HOME/.kube/config
```

Verify Cilium is actually enforcing policy before running such a scenario (a quick
sanity NetworkPolicy that blocks egress and a `kubectl exec ... curl`
against an external IP is sufficient — Cilium should drop the
connection). Bump the Cilium chart version to the current release at the
time of running if 1.16.4 has aged out; the helm repo URL
(`https://helm.cilium.io/`) is the long-term stable location.

#### Recipe C — Document non-coverage

If neither A nor B is feasible (e.g. a developer laptop without
permission to install Cilium and no access to a real cluster), the
scenario stays a recorded xfail and the suite runs one scenario short.
Document this in the run report; do not silently delete the test.

### Verifying the flip

If the env var is set but Cilium is NOT actually enforcing (misconfigured
install, wrong context, kindnet still on the path), the mark does not apply
and the test fails LOUDLY as an ordinary failure. The reverse mistake is
caught too: with the env var unset, `strict=True` turns an unexpected pass
into a failure, so a cluster that quietly does enforce policy cannot
masquerade as an expected failure.

## Running the unified chaos suite

The suite has layers; each requires progressively more infrastructure. Pick the lowest layer that exercises your change.

### Adapter unit tests (no cluster needed)

The injector adapters under `chaos_common/test_*_injector.py` use the
echo-only `faults` fixture from this package's `conftest.py` — they assert
the API contract (dispatch by prefix, LIFO restore, idempotent
`AppliedFault.restore`) without touching a real cluster.

```bash
uv run pytest tests/kubernetes/chaos_common/ -n auto
```

These run on every PR via `rust-kubernetes-tests.yml` (no opt-in marker).

See `tests/kubernetes/chaos_common/FEATURES.md` for the per-`fault_id`
shipped/planned/deferred matrix.
