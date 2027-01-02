---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Controller Pod Sidecar
---

# Controller Pod Sidecar

The benchmark controller pod contains two containers:

- `controller`, the native `aiperf controller` process
- `results-sidecar`, the native results artifact server

The operator pod's `results-server` container is a different service. It hosts
the operator results API described in
[`results-api.md`](results-api.md).

The source of truth for benchmark-pod composition is
the kube crate's operator job-set objects. The sidecar is implemented by the
native `aiperf --kube-results-sidecar` role in the
`aiperf` crate's kube-roles results-sidecar module.

## Results sidecar

The results sidecar runs:

```text
aiperf --kube-results-sidecar
```

It mounts the controller pod's shared `/results` volume read-only and serves it
on the configured results-sidecar port (default `9091`). The sidecar remains
alive after the native controller exits, so
the operator can retrieve artifacts before the JobSet TTL removes the pod.

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/healthz` | Liveness and readiness probe |
| `GET` | `/api/results/list` | List visible result files |
| `GET` | `/api/results/files/{filename}` | Download one result file |

The listing contains `files`, `ready`, `processing`, `partial`, and
`failed_exporters`. This bounded artifact role does not expose the operator's
Kubernetes management, archive, dashboard, or eval API.

### Publication boundary

The controller writes `.aiperf_results_processing.json` while final artifacts
are being assembled and `.aiperf_results_ready.json` when committed terminal
artifacts are available, including cancelled runs and partial exporter failures.
Consumers inspect `was_cancelled`, `partial`, and `failed_exporters` rather than
interpreting marker existence as benchmark success.

- Before the ready marker exists, the sidecar exposes only files under
  `checkpoints/`.
- After the marker exists, it exposes all ordinary files under `/results`.
- The two transaction markers are never downloadable.

Requested paths are resolved beneath `/results`; traversal, absolute paths, and
symlinks that escape the directory are rejected.

### Compression

File downloads honor `Accept-Encoding` quality values and wildcards. The
sidecar streams `zstd` or `gzip` when requested and otherwise returns the file
as stored. A header that refuses every available encoding — for example
`*;q=0` without an explicit identity allowance — is answered
`406 Not Acceptable` with no file body.

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `AIPERF_K8S_RESULTS_SIDECAR_CPU` | `25m` | Kubernetes CPU request, and limit in guaranteed mode |
| `AIPERF_K8S_RESULTS_SIDECAR_MEMORY` | `192Mi` | Kubernetes memory request, and limit in guaranteed mode |
| `AIPERF_K8S_PORT_RESULTS_SIDECAR` | `9091` | Port rendered into the pod |
| `AIPERF_K8S_RESULTS_SIDECAR_LOG_LEVEL` | `info` | Log level injected by the operator |
| `AIPERF_RESULTS_SIDECAR_PORT` | `9091` | Process-local port injected by the JobSet builder |
| `AIPERF_RESULTS_SIDECAR_LOG_LEVEL` | `info` | Process-local log level injected by the JobSet builder |
| `AIPERF_COMPRESSION_GZIP_LEVEL` | `6` | Gzip compression level (`1..=9`); invalid values refuse native startup |
| `AIPERF_COMPRESSION_ZSTD_LEVEL` | `3` | Zstandard compression level (`1..=22`); invalid values refuse native startup |
| `AIPERF_COMPRESSION_CHUNK_SIZE` | `65536` | Read quantum (`1024..=1048576`) used by the sidecar; invalid values refuse native startup |

The port and log-level settings are tolerant: malformed values fall back to
their defaults with a warning. Compression settings are strict: malformed or
out-of-range values refuse startup. The sidecar is always present; there is no
supported disable switch.

The results sidecar runs without Python. The shared image still contains Python
for the numerical planner and QMC helpers.

## Retrieval

The operator's completion handler first asks the native controller for its
run-scoped final artifacts, then always supplements them with the
`results-sidecar` recursive harvest so internal logs, per-phase artifacts, and
raw records are retained. Completed regular files already present are not
downloaded again; checkpoints are refreshed. If the controller has exited or
its key files are missing, the sidecar is also the recovery path.

`aiperf kube results --from-pods` lists and downloads through the results
sidecar on a live controller Pod; `aiperf kube shutdown` uses the controller
API. Operator-side retained storage remains the durable fallback after the
JobSet disappears.

The sidecar port is one resolved value. The JobSet renders the operator's
`AIPERF_K8S_PORT_RESULTS_SIDECAR` setting into the container as both
`AIPERF_RESULTS_SIDECAR_PORT` and the `results` container port; the role binds
it, and `aiperf kube results --from-pods` dials the port the controller Pod
declares. An override therefore moves the bind and the dial together instead of
leaving result downloads on a dead port.

## Troubleshooting

If `/api/results/list` returns only checkpoints, the controller has not yet
published the ready marker. If the controller exited without that marker, it
was interrupted before final export completed. Retrieve the checkpoints and
then check operator-side storage with `aiperf kube results`.
