<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Foreground evals on Docker and Kubernetes

`aiperf eval run CONFIG -o RUN_DIR` runs the native agent, model client, capture,
freeze, verification and reporting in the foreground process. Docker containers
and native Kubernetes Pods supply task commands/files to the **same trial
engine**. Kubernetes does not require an AIPerf operator or eval CRD. This is not
a detached run: keep the trusted foreground process and its protected local
storage alive. For operator-managed single-controller execution and explicit
OCI input publication, use the separate [detached eval](detached-evals.md) flow.

## Choose the supported contract

| Selection | Current behavior |
| --- | --- |
| `schema: aiperf.eval/1` | Existing Docker `current_v1` charging; no `run.budgets` or Kubernetes authoring |
| `schema: aiperf.eval/2` | New Docker and Kubernetes runs default to `ready_v2` |
| `sandbox.backend: auto` or `docker` | Docker; `auto` never discovers a cluster |
| `sandbox.backend: kubernetes` | Explicit native Kubernetes selection, no Docker/current-context fallback; binary needs `eval-kubernetes` (included in default CLI features) |
| One Harbor member, one profile, **no `run` section** | Single task trial |
| Harbor with a `run` section, multiple members or profiles | Journaled foreground eval run, even if `run` is `{}` |
| Local/Git package | Single trial only; same v2 backend selection, no `run` section |
| `sandbox.verify: authored` | Default; follows the task's Harbor mode: a shared verifier grades live agent state, a separate verifier receives only declared artifacts; label `authored` |
| `sandbox.verify: fresh` | Separate verifier filesystem from the same image, reproduced baseline + frozen patch + withheld tests; label `fresh_verify` |
| `sandbox.verify: in_place` | Explicitly retain the agent task and its state for verification; label `in_place`, state-exposed, not independent grading |

The one-command shortcut also defaults to `authored`, except that installed
provider agents (`claude-code`, `codex`, `pi`) default to `fresh`. Neither verifier label alone claims Harbor-provider
or leaderboard parity. Resume/regrade are eval run operations, not a way to attach
to a still-running command or single-trial process.

Kubernetes admits **native agents and registered installed provider agents
(`agent.provider`) on Harbor/local/Git tasks**. Ordinary single-container tasks
require public agent and verifier networks. Harbor Compose tasks, including an
authored no-network posture, run only through the privileged DinD profile
selected by a digest-pinned `sandbox.kubernetes.dind_image`; without it they are
refused. Command-only external agents, Docker image overrides/ledgers and
`sandbox.offline_images` are refused; selected tasks are never silently omitted.
A task secret environment is admitted and delivered only inside the framed
helper stdin of Agent commands over the authenticated exec channel: it never
enters the Pod spec, container argv, annotations or startup environment, and it
stays redacted from retained output.
`verifier_egress: authored` requires the task's authored verifier policy to be
public too. No NetworkPolicy/CNI isolation is claimed. CPU/memory requests and
limits are rendered (including helper init costs); disk limits are not enforced
and remain labelled as such. Do not lower task requirements to manufacture a
successful admission.

## Prerequisites and preparation authority

For both backends, have an existing **executable** Harbor lock
(`harbor-dataset-lock-v1`, or a `harbor-dataset-lock-v2` acquired selection) and
the exact locked source repositories. Optional `dataset.max_source_bytes` and
`max_source_entries` ceilings (no ceiling when absent) must be large enough to
re-acquire the **entire lock**, not only the selected members.
See [dataset locking](../reference/eval-cli.md#aiperf-eval-dataset-lockacquireinspect)
and the [single-task guide](agentic-evals.md). The native CLI revalidates source
and normalized package identity; a metadata-only lock is not executable.
Use a streaming, tool-capable endpoint reachable from the **trusted foreground
host**, not necessarily from task Pods. Credentials stay in that host's explicit
environment-variable binding; examples below take a variable **name**, never its
value. Protect model captures, task identities and raw OCI config metadata.

Docker needs a running daemon and space for as-published task images. Kubernetes
needs all of these, provided **before** running:

- An exact existing kubeconfig context and nonprotected user workload namespace.
  `default`, `dynamo-system`, `kube-*` and the Kubernetes system namespaces are
  refused. Neither namespace creation nor PSA/RBAC changes happen implicitly.
- Appropriate namespaced Pod create/get/delete and exec authority, namespace
  identity reads, and Pod patch authority for the custody finalizer; quota reads
  are necessary to establish structured quota backpressure. The selected namespace
  must permit the root helper/startup profile. Cluster admission that injects
  containers/mounts or changes execution authority can cause refusal.
- Task and helper images already available to kubelet at explicit registry
  repositories and **platform-specific manifest digests**. A multiarch index,
  Docker-local image ID, mutable tag or `docker inspect` output is not that
  identity. Private pulls require independently provisioned cluster pull access.
  `sandbox.kubernetes.image_pull_secrets` selects namespace-local Secret names for
  both task and helper pulls; omitted/empty preserves ServiceAccount defaults.
  These references never mount registry secrets into task containers.
- Original task **manifest and config bytes**, including their exact whitespace,
  and a helper image containing the matching static `/command-authority` binary.
  The init container executes `/command-authority install-helper ...` to copy
  into `/__aiperf_helper/command-authority`, read-only in the workload. Use the
  actual binary's SHA-256, not a guessed checksum. Helper/task platform must match:
  Linux `amd64` or `arm64`, with no variant in the current provider. The helper
  belongs to the matching AIPerf command-authority build, not an arbitrary
  executable with that name.

**Preparation/publication is separately authorized manual work.** Build/export
or publish only the task/helper images and private contents you are authorized to
redistribute; choose repositories, credentials and platforms explicitly. Retrieve
the published platform manifest and its referenced config byte-for-byte using
approved registry tooling, then retain those files privately. Establish that the
helper binary supplied locally is the binary inside the published helper image.
For a separately authorized helper build, the eval crate's build script produces
`command-authority` in that crate's Cargo `OUT_DIR` and verifies its static Linux
ELF architecture; do not pick a stale output from another build/platform. Retain
the exact build receipt and executable bytes. A minimal manually built helper
image can contain only those bytes:

```dockerfile
FROM scratch
COPY --chmod=0755 command-authority /command-authority
```

Place the actual binary at that build context's `command-authority` path. This
recipe is not a build/push authorization or a native AIPerf publication command;
obtain the published platform metadata after the approved external build/push.
The offline generator below hashes bytes, not registry availability, provenance
or permission. It performs no registry request, build, push or credential read.

`aiperf eval images CONFIG` is the **Docker** preparation command for Harbor:
it builds each selected image as published and appends `sandbox.image_ledger`
(`aiperf.eval.image/2`), with resumable worker/disk preflight. Open Lab does not
use this command or a Docker ledger; run its exact descriptor pin directly with
`aiperf eval run`, online or from a confirmed daemon-local image offline.
`eval images` does not publish OCI images. `eval eligibility` also prepares/runs
Docker reference-solution checks, not Kubernetes. Both refuse explicit Kubernetes
configs. A Docker ledger cannot substitute for Kubernetes prepared registry input.

`aiperf eval images CONFIG --publish-repository REPO --registry-credentials FILE`
is the separate **Harbor publication** command, and the only `eval images` form
that admits an explicit Kubernetes config. It acquires each selected task image
locally — the authored `environment/` build, or the task's prebuilt or overridden
image under whatever name it arrived — attaches the content-addressed reference
`REPO:pkg-<first 32 hex of normalized_package_digest>-<os>-<arch>`, pushes it with
`DOCKER_CONFIG` pointed at a private copy of `FILE`, and reads the registry's own
platform manifest and config back into a strict
`aiperf.eval.prepared-registry-images/1` entry. `--prepared-images` (default
`prepared-images.json`, resolved against the config's directory) names the
document it writes; it is written atomically, and only from entries actually read
back, so a partial run never claims a task it did not publish. A reference that
already resolves is read back rather than re-pushed, so an interrupted
publication continues where it stopped. It refuses an authored-step (program)
manifest: one image per task package cannot cover a task's steps.

Publication can also be **lazy**, which is how a run needs it. Author
`sandbox.kubernetes.image_publication: {repository, credentials}` (both required;
`credentials` is a Docker `auths` document path, never a credential value) and
`eval run` publishes only the selected tasks the prepared manifest does not
already cover, then appends the entries it read back and writes the manifest
before reading it. A resumed run therefore reuses what its predecessor published
instead of pushing again. Absent the section nothing is published and a selected
task the manifest does not cover is refused — publication is
an external effect and is never implicit. A failure is reported by task name and
refuses the run; no entry is invented for a task whose registry metadata was not
read back.

## Generate executable configurations from real inputs

The checked-in [offline example generator](examples/foreground-eval/configure.py)
writes strict JSON documents, also accepted by the run command's YAML parser.
It produces all **eight** Docker/Kubernetes × fresh/in_place × task/suite
configurations plus a prepared-registry manifest. There are no fabricated hashes
or built-in endpoint/image bindings. Nothing executes until you separately invoke
`aiperf eval run`.

Bind the following shell variables to your actual retained files/values. These
are required inputs, not literal sample paths or a request to read credentials:

| Variable | Real input |
| --- | --- |
| `LOCK` | Absolute path to the existing executable `harbor-dataset-lock-v1` lock (the generator does not accept v2 locks) |
| `REPOSITORIES_JSON` | JSON object mapping exact locked Git URLs to existing local checkout paths; relative paths resolve from the generator's working directory |
| `TASK` | Exact selected lock member name |
| `TASK_REPOSITORY` | Published registry host/repository, without tag, digest, scheme or credentials |
| `TASK_MANIFEST`, `TASK_CONFIG` | Files containing original platform manifest/config bytes for that image |
| `HELPER_REPOSITORY`, `HELPER_MANIFEST`, `HELPER_CONFIG` | Same three inputs for the already-published helper image |
| `HELPER_BINARY` | The exact static helper executable included in that helper image |
| `KUBE_CONTEXT`, `WORKLOAD_NAMESPACE` | Explicit existing context and nonprotected namespace |
| `MODEL_URL`, `MODEL` | Actual model endpoint base URL and served model ID |
| `MAX_SOURCE_BYTES`, `MAX_SOURCE_ENTRIES` | Positive ceilings sufficient for the full locked source corpus |
| `EXAMPLE_DIR` | A new directory under an existing owner-private parent; must not already exist |
| `KUBE_CONFIG` | An eval document with an explicit Kubernetes placement and `sandbox.kubernetes.image_publication`; the generated `kubernetes-*` documents do not author it |

```bash
python3 -I docs/rust/accuracy/examples/foreground-eval/configure.py \
  --lock "${LOCK:?}" --repositories "${REPOSITORIES_JSON:?}" \
  --task-image "${TASK:?}" "${TASK_REPOSITORY:?}" "${TASK_MANIFEST:?}" "${TASK_CONFIG:?}" \
  --helper-image "${HELPER_REPOSITORY:?}" "${HELPER_MANIFEST:?}" "${HELPER_CONFIG:?}" \
  --helper-binary "${HELPER_BINARY:?}" \
  --context "${KUBE_CONTEXT:?}" --namespace "${WORKLOAD_NAMESPACE:?}" \
  --url "${MODEL_URL:?}" --model "${MODEL:?}" --api-key-env MODEL_API_KEY \
  --max-source-bytes "${MAX_SOURCE_BYTES:?}" --max-source-entries "${MAX_SOURCE_ENTRIES:?}" \
  --output "${EXAMPLE_DIR:?}"
```

Omit `--api-key-env` only for a genuinely keyless endpoint. Repeat `--task-image`
with a different locked member and its image metadata to select more suite tasks;
the task configs select only the first member. One selected member still yields
a suite when `run` is present. Generated documents store absolute source/prepared
paths for stability, `fetch: false`, native raw capture on, and single-worker suite
pools. They leave authored agent/verifier execution limits intact; set tighter
limits deliberately if desired. The generator is a local example utility, **not**
a replacement for native strict config, lock, registry-metadata or provider admission.

The prepared file's actual structure is
`{schema: "aiperf.eval.prepared-registry-images/1", entries: [...]}`. Each entry has
exactly `task`, `source_digest`, `normalized_package_digest`, `image`,
`manifest_json`, `config_json`. The source/package fields are the lock's BLAKE3
artifact digests, **not SHA-256 of the lock file**. `manifest_json` and `config_json`
are JSON **strings containing original bytes**, not nested parsed objects or file
paths. Each `image` has `schema: aiperf.eval.registry-image/1`, `repository`,
`manifest_digest`, `config_digest`, and `platform: {os, architecture, variant?}`.
The first two digests include `sha256:`; `helper.binary_sha256` is bare lowercase
hex. OCI architecture names are `amd64`/`arm64`, not `x86_64`/`aarch64`.

The native reader bounds the outer document to 16 MiB and each raw metadata value
to 4 MiB, verifies SHA-256 against the exact bytes and manifest config descriptor,
checks platform, and binds every selected member atomically to source/package
identity. Extra prepared entries do not select tasks; missing/mismatched selected
entries refuse the run. Helpers also carry immutable image/binary identities.
No build, fetch or push is a fallback for bad registry preparation.

## Run Docker, then explicitly select Kubernetes

These commands have runtime/model effects: execute only the desired case after
preparation approval. `DOCKER_RUN` and `KUBE_RUN` must name distinct **new** output
directories. Do not run all eight examples accidentally or reuse an output root.

```bash
# Docker only: build the selected as-published images into the shared local ledger.
aiperf eval images "${EXAMPLE_DIR:?}/docker-fresh-suite.json"
aiperf eval run "${EXAMPLE_DIR:?}/docker-fresh-task.json" -o "${DOCKER_RUN:?}" --ui none

# Kubernetes: consumes prepared-images.json; never invoke plain eval images here.
aiperf eval run "${EXAMPLE_DIR:?}/kubernetes-fresh-task.json" -o "${KUBE_RUN:?}" --ui none

# Kubernetes with sandbox.kubernetes.image_publication authored: publish the
# selected images the manifest lacks, then run. Same command, same arguments.
aiperf eval run "${KUBE_CONFIG:?}" -o "${KUBE_RUN:?}" --ui none
```

For a suite, select `docker-fresh-suite.json` or
`kubernetes-fresh-suite.json` with a new output root. For state-exposed
verification select the corresponding `*-in_place-task.json` or
`*-in_place-suite.json`. The `docker_ops` concurrency spelling is used in
v2 authoring for the operation pool even on Kubernetes; it is not a claim that
Kubernetes invokes Docker. Per-profile `concurrency` bounds live Agent stages.
There is no eval-document dry-run/config-validation CLI leaf; `aiperf config
validate` validates profiling Config v2, not these eval documents. Parser fixtures
can check the examples without opening a cluster; parsing alone does not prove
source/image availability or execution fidelity.

**Kubernetes root-startup caveat:** the Pod preserves the image ENTRYPOINT but
replaces default arguments with `sleep infinity` and starts that ENTRYPOINT as
UID/GID 0, including images whose OCI `User` is nonroot. The helper resolves the
image/authored agent and verifier identities for command phases; those are
separate from startup identity. This is the explicit Harbor-GKE startup profile,
not equivalence to Docker's image-USER startup, not PSA Restricted and not a
hostile-root isolation boundary. Released background daemons/services may keep
writing while a frozen patch is captured; command quiescence is not a global
filesystem freeze. In-place verification intentionally keeps that state.

New protected v2 runtime metadata records `runtime.startup` separately from
command-phase identity: Kubernetes uses
`{profile: "kubernetes_root_entrypoint", identity: {uid: 0, gid: 0}}`; Docker uses
`{profile: "docker_image_default"}` with numeric startup identity absent, not a
fabricated root/nonroot value. Report caveats aggregate backend, budget policy
and startup qualification without exposing task/user details. Metadata without
a startup identity is reported as **unknown**, never inferred from provider
behavior or relabelled Docker-equivalent.

**Command identity and environment are provider-specific.** Docker resolves context
asynchronously from the exact ready container under the remaining provisioning
allowance. It layers the daemon's Linux PATH and actual container HOSTNAME, image
`Config.Env`, then authored overlays. Explicit/image users use passwd/group lookup;
when neither supplies a nonempty user, Docker instead snapshots its actual
default-exec kernel UID/GID/groups through the fixed `identity-v2` helper mode,
preserving cached initial OCI credentials rather than assuming root or
re-resolving mutated groups.
Explicit later lookups use the task's live passwd/group data. Unsupported helpers
refuse; there is no identity fallback.

Docker derives an absent HOME separately for each resolved phase user. Explicit
HOME values, including empty or relative values, remain unchanged; a verifier does
not inherit the Agent's derived home or Agent-only secret overlays. No helper
ambient environment is copied and shell metadata does not manufacture `SHELL`.
Kubernetes instead preserves admitted image/authored environment, including absent
HOME, and does not implement backend-default identity mode. These distinctions do
not establish complete cross-provider environment parity.

## Budgets, results and custody

`aiperf.eval/2` resolves `ready_v2` before effects. Admission, agent provisioning
and fresh-verifier provisioning each default to the task's environment startup
allowance, or 600 seconds when absent. A suite may override finite positive
`run.budgets.admission_wait_seconds`, `agent_provision_seconds` and
`verifier_provision_seconds`; an omitted `policy` still means `ready_v2`.
Do not add `run` solely for overrides if you intend a single trial: its presence
selects the suite route. Agent time starts once at ready-to-run; fresh-verifier
startup/patch/test staging do not debit verifier execution. Setup, harness/freeze,
command settlement and cleanup have independent bounds. Waiting for the eval run's
own capacity reservation is pacing; the admission allowance starts at first
create and ends at scheduling acceptance, followed by provisioning. Structured
quota evidence, not a 403 string, establishes capacity backpressure. Cleanup
uncertainty is not a terminal admission exclusion, model timeout or numeric zero.

Schema /1 uses `current_v1`; resuming a /1 run never migrates its policy.
Backend, helper protocol, budget policy/bounds and prepared image identity enter
resume/comparability identity. Docker and Kubernetes do not share a comparability
key; a disclosed same-policy witness is needed for a cross-backend score claim,
and timing is never cross-backend comparable. Inspect the saved plan/trial and
raw capture/reward evidence rather than treating successful CLI exit as full
parity or complete measurements. See [eval artifacts and inspection](../reference/eval-cli.md).

### Graceful stop and eval run resume

For a direct native run on Unix, SIGINT/SIGTERM/SIGHUP request cooperative
cancellation; the same future retains ownership while settlement, guard/reaper
cleanup and raw capture drain. Repeated signals do not make cleanup complete;
SIGKILL/process or node failure remains a hard crash with potentially pending
custody. Let graceful draining finish rather than deleting Pods behind it.
Cancellation does not abandon an in-flight create: its outcome must first be
reconciled, and ambiguous create/cleanup retains ownership rather than guaranteeing
fixed shutdown latency. A provider create that outlives the task open budget (a
stalled Docker daemon) is cancelled at that deadline and treated as an unsettled
create, not as exhausted placement capacity: an absent inspect does not release
it, so the open reports uncertain, the trial stays cleanup-pending with its
capacity charged, and it is released in-process only if the container appears
and its exact ID is removed and proven absent. When the daemon never materializes
it, the trial stays cleanup-pending with the custody error and the closing
run-label sweep decides what happens next: a completed sweep confirms run-scope
custody (not exact-generation proof) and the pass may close, while a failed sweep
leaves the journal open so `aiperf eval resume "${SUITE_RUN:?}" --ui none` reruns
the trial and repeats the sweep. Each stall costs
the reaper's close bound before the failure surfaces. Before an Agent outcome exists, cancellation leaves
`stop: null` in the direct summary and returns the signal's shell exit code (130
for SIGINT, 143 for SIGTERM, 129 for SIGHUP); it does not invent a cancelled
Agent outcome.

For an interrupted **eval run**, stop the old foreground writer first, retain its
original protected root and source/image inputs, then use:

```bash
aiperf eval resume "${SUITE_RUN:?}" --ui none
```

Resume keeps validated finished trials and uses controller-durable frozen
patches for eligible verify-only work; it never reattaches/replays an ambiguous
live command. Recovery reconciles the separate protected Kubernetes custody
ledger before new effects, using explicit client/namespace UID and Pod/container
incarnation. Pending-root copies cannot prove that the old writer is fenced and
are refused; finalized roots may be copied for regrade. Keep source and prepared
metadata at their recorded absolute paths. Resume is not detached operator
recovery or a command checkpoint.

### Cleanup after a hard crash of a direct task

A **single-task native Kubernetes** run has a cleanup-only command, not suite
resume and not task re-execution. After the previous process has exited, retain
its original config, helper/prepared metadata and protected output at the original
path, with the same explicit context/namespace and working cluster authentication:

```bash
aiperf eval cleanup "${ORIGINAL_CONFIG:?}" -o "${EXISTING_DIRECT_RUN:?}"
```

The config's relative inputs resolve from its original config directory. Cleanup
validates that original normalized config against the protected plan/binding,
acquires exclusive direct-plan ownership, requires the existing custody journal,
and invokes the provider's exact namespace/Pod UID/finalizer reconciliation.
It makes no model call, creates no task or replacement output, never reattaches a
command, never regrades, and never force-removes a finalizer. It can perform
owned cluster deletion/reconciliation: this is an explicit cleanup action, not
a read-only status command. Success emits `aiperf.eval.cleanup/1` with
`custody: resolved`; unresolved quarantine returns an error and retains custody.
Restore access/termination evidence and retry the same command, not a fresh task.

The provider's recovery sweep shares a 60-second budget across pending intents,
with one-second polling slices and bounded 25-millisecond pauses. An unfinished
API observation survives slice expiry rather than restarting, so valid slow
reads can finish across slices. Completed transient API failures and ambiguous
same-intent cleanup may retry within that budget; identity refusals remain
quarantined without retry.
Namespace HTTP 429/5xx and connection failures are transient; namespace 404 fences
identity, while 401/403 and unclassified failures refuse without retry.
A retained intent produces one warning with the reconciliation phase, last
content-free reason, trials, elapsed/budget and unresolved count. A timeout or
transport reason suggests restoring access and retrying; an identity refusal
requires investigating the original namespace/Pod identity, not removing its
finalizer. Awaiting proof requires actual termination evidence. The sweep budget
excludes binding and final namespace validation: it is not a CLI duration SLA,
and it never shortens ordinary Pod deletion grace or permits forced release.

Direct task runs retain `task-cleanup-binding.json` (protected
`aiperf.eval.direct-task-cleanup/1`) before external custody can start. It binds
the normalized original config and exact protected plan bytes; do not regenerate,
edit or copy pending recovery authority. Outputs without this binding,
missing journals, a changed plan/config, another live writer or unresolved exact
ownership refuse. Eval runs use `eval resume`, not `eval cleanup`.

Normal cleanup belongs to the guard/reaper and exact-owned custody ledger.
Independently owned Docker runs additionally sweep their run label after draining
exact guards, including orphaned capture sidecars and bridges; eval runs own their
shared-label sweep. This backstop does not erase teardown errors or establish
exact-generation release evidence. Kubernetes never uses that sweep. Its Pods retain `eval.aiperf.nvidia.com/task-custody` until
durable release evidence covers an observed deleting Pod with either no assigned
node and no container statuses (`NeverScheduled`), or every expected container
terminated with matching nonempty container IDs and actual `finishedAt`.
Any scheduled Pod missing the expected containers' IDs or complete termination
evidence does not qualify, including `ImagePullBackOff`, `CreateContainerError`
and a slow pull that exceeds the provisioning allowance. Size
`agent_provision_seconds` and `verifier_provision_seconds` for scheduling, cold
pulls and startup. Cancellation can leave leaked/quarantined custody, and
`eval cleanup` then errors without printing `custody: resolved`. A client crash or node outage can also leave
finalizers/resources pending. API absence,
deletion timestamp, forced deletion and exec disconnect do **not** prove process
death. Unresolved executions remain quarantined with reservations held; unrelated
fitting suite trials may proceed. Preserve the protected run root and obtain
administrator investigation/fencing when recovery cannot establish termination.
Do not blindly remove finalizers, delete namespaces, or claim a report means all
resources were released. Such manual abandonment needs separate authorization.

## Source anchors

- The eval crate's capture run-config module: strict schemas, backend/config validation,
  suite selection, verify labels, policy defaults and pool field spellings.
- The aiperf crate's eval entrypoint modules (`run`, `runtime_selection`, `prepare`, `shutdown`):
  run/resume/regrade/cleanup leaves, provider selection, Docker-only preparation
  and direct cooperative signal drain.
- The eval crate's run cleanup and run-plan ownership modules:
  direct cleanup-only admission, original binding and exclusive protected plan.
- The eval crate's wire task-runtime, trial harbor-run and reporting environment modules:
  protected startup disclosure and content-free runtime caveats.
- The eval crate's source-import dataset, wire image and execution task
  image-registry modules: lock identities and strict prepared bytes.
- The eval crate's kubernetes image, pod, mechanism and custody modules: metadata, startup,
  admission and recovery limitations.
- The eval crate's execution task-runtime module and its submodules: shared factory,
  command/transfer/session state and private-constructor evidence.
- The eval crate's run trial module: shared fresh/in-place, network admission and freeze.
