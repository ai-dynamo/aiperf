---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: SLURM Distributed Topology
---

# SLURM Distributed Topology

`aiperf slurm run|generate` runs the same distributed model described in
[Distributed Execution Architecture](rust-distributed.md) under an
`srun`/`sbatch` allocation, with no operator and no cluster control plane.

The organizing idea: **the allocation's batch process mints once, then every
task runs the identical command.** The batch script runs
`aiperf slurm run --launch` before any rank exists; it mints the private run
material and starts `srun aiperf slurm run --config <file>`. Under that step
nothing differentiates the processes at launch, so role selection is derived
from `SLURM_*` environment read once at startup — mirroring the Kubernetes
controller/worker-group split without an operator to inject it.

Each figure names elements by architectural role; the code symbols and file
paths behind them are in the prose and in the [Code evidence](#code-evidence)
section, never in the figure. SLURM and `AIPERF_*` environment names, CLI
spellings, and published file names are external contracts and appear in the
figures; Rust symbols do not.

## 1. One launch step, then ranks pick their role

```mermaid
---
config:
  theme: base
  look: classic
  themeVariables:
    lineColor: '#183153'
    nodeTextColor: '#183153'
    edgeLabelBackground: '#FFFFFF'
    clusterBkg: '#FFFFFF'
    titleColor: '#183153'
---
flowchart TB
    accTitle: Flowchart for the SLURM one-step launch and rank role selection
    accDescr: The batch process mints the run's private material once and starts identical tasks; each task derives its role from the allocation rank, so the config is resolved exactly once.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    BATCH["sbatch batch process (input)\nexec aiperf slurm run --launch --config &lt;file&gt; --run-dir &lt;dir&gt;"]:::src -->|"mints once, before any rank exists"| MINT["One private run bootstrap for the whole allocation (store)"]:::store
    MINT -->|"starts"| STEP["srun --kill-on-bad-exit=1 (stage)\naiperf slurm run --config &lt;file&gt;, identical on every task"]:::stage
    STEP -->|"injects"| ENV["SLURM_* allocation environment (input)"]:::src
    ENV -->|"read once at startup"| RANK{"Task rank (decision)"}

    RANK -->|"rank 0"| CTRL["Controller role (stage)"]:::stage
    RANK -->|"ranks 1..ntasks-1"| WORKER["Worker-group role (stage)\nworker group id = rank - 1"]:::stage

    CTRL -->|"binds the velo hub"| BIND["Bind the velo hub on all interfaces (0.0.0.0)\nat the planned port (stage)"]:::stage
    BIND -->|"publishes the bound endpoint"| PUBLISH["Publish the bound endpoint only after\nvelo is listening — ephemeral case (stage)"]:::stage
    PUBLISH -->|"expects registrations"| EXPECT["Expect registrations; spawn nothing (stage)"]:::stage
    CTRL -->|"projects Config v2"| PROJECT["Project the mounted Config v2 with\n--worker-groups &lt;ntasks - 1&gt; (stage)\nthe allocation overrides any caller value"]:::stage

    WORKER -->|"locates the controller"| LOCATE["Locate the controller from the public endpoint:\nexplicit or reserved port, else the endpoint file (stage)"]:::stage
    LOCATE -->|"fetches the run slice"| FETCH["Fetch its sliced run envelope over velo;\nit never reads --config (stage)"]:::stage
```

"Expects, doesn't spawn" is the key difference from the local launcher. SLURM
has already created the processes; the controller's job is to wait for
registrations, not to fork children. A worker group likewise does not
re-resolve the config — it receives its slice over the wire, so there is exactly
one resolution of the run. `run` sets `AIPERF_DISTRIBUTED_LAUNCHER=slurm` and
the worker-group count from the allocation before dispatching either role.

## 2. Hub endpoint: no inferred default port

```mermaid
---
config:
  theme: base
  look: classic
  themeVariables:
    lineColor: '#183153'
    nodeTextColor: '#183153'
    edgeLabelBackground: '#FFFFFF'
    clusterBkg: '#FFFFFF'
    titleColor: '#183153'
---
flowchart TB
    accTitle: Flowchart for the SLURM hub endpoint plan
    accDescr: Port selection is explicit override, then SLURM-reserved port, then an ephemeral bind published after the listener is up; no default port is ever inferred.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    TOPO["Allocation topology (input)\nrank-0 host: AIPERF_SLURM_CONTROLLER_HOST, else the first host of\nSLURM_STEP_NODELIST, then SLURM_NODELIST, then SLURM_JOB_NODELIST"]:::src -->|"feeds"| PLAN["Hub plan selection (stage)"]:::stage
    PLAN -->|"selects the port"| PORTSEL{"Port selection (decision)\nfirst match wins"}
    PORTSEL -->|"AIPERF_CONTROLLER_PORT set\n(public explicit override)"| FIXED["Fixed port plan (stage)"]:::stage
    PORTSEL -->|"else SLURM_STEP_RESV_PORTS set"| RESERVED["First reserved port (stage)\nstrict list/range parse"]:::stage
    PORTSEL -->|"neither set"| EPHEMERAL["Ephemeral plan (stage)\nbind port 0, keep the listener"]:::stage
    PORTSEL -. "present but malformed or empty value" .-> REFUSED["Fail closed: the launch is refused (result)"]:::out

    FIXED -->|"binds the explicit port"| BINDFIXED["Rank 0 binds it; a failed bind fails the launch (stage)"]:::stage
    RESERVED -->|"binds the reserved port"| BINDFIXED
    BINDFIXED -->|"workers dial tcp://&lt;rank0-host&gt;:&lt;port&gt; directly"| DIALED["Worker reachability (result)"]:::out
    EPHEMERAL -->|"publishes the actual port"| PUBFILE["After velo is up, rank 0 publishes the actual port\nto a public endpoint file in the run directory (store)"]:::store
    PUBFILE -->|"workers poll under AIPERF_DISTRIBUTED_CONNECT_TIMEOUT_SECS (default 300)"| DIALED
```

On the SLURM port-selection path, a present but malformed or empty
`AIPERF_CONTROLLER_PORT` or `SLURM_STEP_RESV_PORTS` fails closed instead of
acting absent. (The Kubernetes cross-host controller reads the same
`AIPERF_CONTROLLER_PORT` with its own default and is likewise strict.) The
generated
script exports `AIPERF_CONTROLLER_PORT` only when `--controller-port` is given.
`AIPERF_DISTRIBUTED_CONTROLLER_ADDR` is removed from the srun environment, so a
stale coordinate cannot steer workers. The endpoint file is public:
`aiperf-hub-j<len>-<job>-s<len>-<step>-r<len>-<run>.endpoint` under the
incarnation directory, written atomically without replacing an existing entry,
at most 4096 bytes, fenced by job, step and run identity and by a freshness
lower bound (`AIPERF_SLURM_LAUNCH_UNIX_MS`, tolerating up to 60 s of
launcher-ahead clock skew). It carries host, port and
timestamp, never a credential.

## 3. Private run material: one mint, common worker handoff

```mermaid
---
config:
  theme: base
  look: classic
  themeVariables:
    lineColor: '#183153'
    nodeTextColor: '#183153'
    edgeLabelBackground: '#FFFFFF'
    clusterBkg: '#FFFFFF'
    titleColor: '#183153'
---
flowchart TB
    accTitle: Flowchart for the SLURM private run material handoff
    accDescr: One mint before srun produces a controller-only key file and one worker handoff shared by every rank; the public run id must match the material on every rank.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    LAUNCH["Allocation launch step (stage)\nslurm run --launch mints once"]:::stage -->|"creates"| DIR["Fresh private launch-* directory under --run-dir (store)\nuser-owned, no group/other access"]:::store
    DIR -->|"holds the controller key file"| CONTF["controller.bin (store)\nexact-0600 create-new no-follow; controller-only,\nincludes the artifact TLS private key"]:::store
    LAUNCH -->|"derives"| WORKMAT["Common worker material, identical for every rank (store)\nrun PSK, execution slots, public TLS pin; no private key"]:::store

    CONTF -->|"named by AIPERF_CONTROLLER_PRIVATE_BOOTSTRAP_FILE"| RANK0["Rank 0 alone opens it (stage)"]:::stage
    WORKMAT -->|"checks the encoded size"| SIZE{"Encoded size (decision)"}
    SIZE -->|"fits the environment bound"| ENVMAT["AIPERF_PRIVATE_BOOTSTRAP (store)\nhex, in the srun environment"]:::store
    SIZE -->|"larger"| WORKFILE["workers.bin, exact-0600 in the same directory (store)\nnamed by AIPERF_PRIVATE_BOOTSTRAP_FILE"]:::store
    ENVMAT -->|"read from the srun environment"| ACQUIRE["Worker ranks acquire it once, before any\nnetwork side effect; they never open the controller override (stage)"]:::stage
    WORKFILE -->|"read from the 0600 file"| ACQUIRE

    RUNID["Public run id AIPERF_RUN_ID (input)"]:::src -->|"must equal the material's public run id on every rank"| CHECK["Identity check before role dispatch (stage)"]:::stage
```

There are no per-rank bundles and no per-rank filenames: every worker rank gets
the same worker-only material and rank 0 alone opens the controller key
override. The private directory is removed only after `srun` exits, so
cancellation cannot delete material under a live task. Worker material
necessarily carries the run PSK and execution slots through the srun
environment (or the 0600 file); it never carries the controller TLS key.
Workers also need to read `workers.bin` and the endpoint file at the same
absolute path, so `--run-dir` must be a path visible to every node.

## 4. Job-script generation

```mermaid
---
config:
  theme: base
  look: classic
  themeVariables:
    lineColor: '#183153'
    nodeTextColor: '#183153'
    edgeLabelBackground: '#FFFFFF'
    clusterBkg: '#FFFFFF'
    titleColor: '#183153'
---
flowchart TB
    accTitle: Flowchart for sbatch job-script generation
    accDescr: Generation is offline and mints nothing; the emitted script always asks for one task more than the worker-group count because rank 0 is the controller.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    GEN["aiperf slurm generate (input)"]:::src -->|"emits"| SCRIPT["sbatch job script (result)"]:::out
    GEN -. "missing or invalid Config v2, or a directive containing a line break" .-> REFUSE["Refused offline; nothing is written (result)"]:::out
    SCRIPT -->|"requests the tasks"| TASKS["Requests worker_groups + 1 tasks (stage)\nrank 0 controller + worker_groups load-generating tasks;\n--nodes defaults to the task count"]:::stage
    SCRIPT -->|"exports the port"| PORTEXP["Exports AIPERF_CONTROLLER_PORT\nonly with --controller-port (stage)"]:::stage
    SCRIPT -->|"execs the launch step"| TAIL["Ends with (stage)\nexec &lt;executable&gt; slurm run --launch --config &lt;abs&gt; --run-dir &lt;abs&gt;"]:::stage
```

`worker_groups + 1` is worth internalizing: the controller occupies a task slot
and does not generate load, so an allocation sized to the worker-group count
alone is one task short. Generation is offline: it reads no SLURM environment,
mints nothing, and refuses a missing, malformed, empty, or structurally invalid
Config v2, or a directive containing a line break. Environment references and
template-bearing sources that require compute-node rendering remain deferred to
launch. `--run-dir` defaults to `<job-name>-slurm-run` beside the config; each
launch creates a fresh private incarnation inside it, so a replayed script never
reuses credentials or a stale endpoint file.

Generation resolves `.`/`..` and every ancestor symlink of `--run-dir` (a shared
filesystem such as `/scratch` is routinely a symlink) but leaves the final
component unresolved, so the launch step's symlink-run-root refusal and its
private-root checks are unchanged. A root the launch step would refuse — a
symlink run root, a non-directory component, a non-private existing root, a
missing intermediate directory, or a parent or existing root this user cannot
write to — is reported at generation time rather than after the allocation is
granted. Both resolution and the writability probe assume the compute node sees
the same ancestor layout *and* admits the same user as the generation host: a
path that is a symlink only on the compute node is still refused there, and a run
root the submitting user can write on the compute node but not on the generation
host is refused here instead.

The script's executable is `aiperf` from the compute node's `PATH` by default,
because this host's binary is not assumed to exist there. `--executable` pins
the compute-node binary; it is made absolute and checked at generation time when
this host can see it, and generation warns when the default `PATH` resolution
cannot be the binary that generated the script. The launch step re-invokes its
own executable for every rank, so one selection covers the whole allocation.

## 5. Where this sits relative to the other launchers

```mermaid
---
config:
  theme: base
  look: classic
  themeVariables:
    lineColor: '#183153'
    nodeTextColor: '#183153'
    edgeLabelBackground: '#FFFFFF'
    clusterBkg: '#FFFFFF'
    titleColor: '#183153'
---
flowchart TB
    accTitle: Flowchart for launcher process-ownership differences
    accDescr: The three launchers differ only in how worker processes come to exist; everything after registration is shared.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    LAUNCHER{"Distributed launcher (decision)"}
    LAUNCHER -->|"local"| LOCAL["Controller spawns aiperf --worker-group children (stage)"]:::stage
    LAUNCHER -->|"slurm"| SLURMR["Tasks already exist; the controller expects registrations (stage)"]:::stage
    LAUNCHER -->|"kubernetes"| KUBER["Pods already exist; the operator injects role environment (stage)"]:::stage

    LOCAL -->|"all three converge on"| SHARED["The same controller, the same registration protocol,\nand the same merge contracts (stage)"]:::stage
    SLURMR -->|"tasks register"| SHARED
    KUBER -->|"pods register"| SHARED
```

The three launchers differ only in how processes come to exist, how the
controller endpoint is located, and how role material is delivered. The
selector is `AIPERF_DISTRIBUTED_LAUNCHER`; `slurm run` sets it to `slurm` for
every rank before dispatch. Everything after registration — phaser generations,
dataset broadcast, dispatch ordinals, the three merge contracts — is shared.

## 6. Security posture

```mermaid
---
config:
  theme: base
  look: classic
  themeVariables:
    lineColor: '#183153'
    nodeTextColor: '#183153'
    edgeLabelBackground: '#FFFFFF'
    clusterBkg: '#FFFFFF'
    titleColor: '#183153'
---
flowchart TB
    accTitle: Flowchart for the SLURM distributed security posture
    accDescr: The SLURM path inherits the distributed layer's posture unchanged: one minted bootstrap, connection-bound registration, transactional admission, and a fenced public endpoint; it adds no _hello authentication, no peer-table control, and no transport confidentiality.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    HAVE["Enforced (stage)"]:::stage -->|"enforces"| H1["One minted run bootstrap; the controller key lives only\nin an exact-0600 no-follow file read by rank 0 (stage)"]:::stage
    HAVE -->|"enforces"| H2["Registration binds a digest over the connection-attributed\nvelo peers, recomputed from the actual connection (stage)"]:::stage
    HAVE -->|"enforces"| H3["Join authenticates run id, session id, client nonce and request\ndigest; admitted frames carry per-purpose MACs with a bounded replay window (stage)"]:::stage
    HAVE -->|"enforces"| H4["Admission commits transactionally across the membership ledger,\nartifact bearer authorization, and route reservation (stage)"]:::stage
    HAVE -->|"enforces"| H5["Public endpoint file: bounded, credential-free,\nrun-fenced, never overwritten (stage)"]:::stage

    NOT["Not provided (result)"]:::out -->|"does not provide"| N1["_hello authentication (result)"]:::out
    NOT -->|"does not provide"| N2["Prevention of velo peer-table insertion (result)"]:::out
    NOT -->|"does not provide"| N3["Transport confidentiality or endpoint attestation (result)"]:::out
    NOT -->|"does not provide"| N5["Proof on a real cluster: this record describes\nsource behavior only (result)"]:::out
```

Same posture as the rest of the distributed layer, which is the point: the SLURM
path does not weaken or strengthen it. Full record in the cross-host distributed
session-trust record.

## Code evidence

- Rank dispatch, worker hub location, controller/worker-group split:
  the CLI crate's SLURM module (`run`, `locate_worker_hub`, `run_controller`,
  `run_worker_group`).
- Launch step, one-mint material, controller file and common worker handoff:
  the CLI crate's SLURM launch module (`run`, `configure_worker_transport`,
  `prepare_run_directory`).
- Job-script generation and offline Config v2 refusal:
  the CLI crate's SLURM job-generation module (`build_sbatch_script`,
  `refuse_structurally_invalid_config`, `resolve_run_dir`).
- Rank-0 host and topology: the core crate's SLURM topology model.
- Port selection, endpoint file, freshness: the core crate's
  distributed hub locator (`SlurmHubPlan::new`/`from_env`,
  `reserved_controller_port`, `EndpointFile`).
- Controller bind and post-velo publication: the engine's distributed SLURM hub
  module, and the controller's publication after the velo build plus its SLURM
  bind selection.
- Launcher seam: `aiperf_engine::distributed::worker_group_launcher::SlurmLauncher`
  in the engine's distributed worker-group launcher; the
  `AIPERF_DISTRIBUTED_LAUNCHER` selector constant stays in
  the engine kernel's worker-group launcher module.
- Shared distributed model: the engine's distributed controller, its join module
  (admission) and its join MAC module (MAC proofs and replay
  windows); see the cross-host distributed session-trust record.
