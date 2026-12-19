<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Serve Synthetic Multimodal Content over HTTP

By default, AIPerf embeds generated images and videos directly in inference
requests as base64 data URIs. The optional content server writes those encoded
objects to disk and replaces them with short HTTP URLs. The inference server
then fetches each object through its ordinary `image_url` or `video_url` path.

The content server is owned by the same engine process as the benchmark:
it binds before endpoint readiness and request execution, remains available
while in-flight requests drain, and shuts down before the child exits. It also
retains a bounded record of complete HTTP transfers, including response status,
headers, bytes, chunks, time to headers, time to first body byte, transfer time,
and total latency.

## Quick start

Create a vision configuration and an existing directory for generated media:

```bash
aiperf config init --template multimodal_vision --output vision.yaml
mkdir -p /tmp/aiperf-content
```

Add a `contentServer` section to `vision.yaml`:

```yaml
benchmark:
  contentServer:
    contentDir: /tmp/aiperf-content
```

and run it:

```bash
aiperf profile --config vision.yaml
```

The equivalent flag-only invocation needs no configuration file:

```bash
aiperf profile --model llava-hf/llava-1.5-7b-hf \
  --endpoint-type chat --url http://localhost:8000 \
  --content-server --content-server-dir /tmp/aiperf-content
```

Generated values look like
`http://127.0.0.1:8090/content/images/img_000001.png`, and the corresponding file
is stored under `/tmp/aiperf-content/images/`. Images use independent,
zero-padded names (`img_000001.png` or `.jpeg`); videos use
`video/vid_000001.mp4` or `.webm`.

Audio remains inline. The OpenAI `input_audio` shape requires encoded audio and
does not accept a URL in place of its base64 data.

## Configuration

| Config-v2 field (`benchmark.contentServer`) | CLI flag | Default | Description |
|---|---|---:|---|
| `enabled` | `--content-server` / `--no-content-server` | `true` when the section is present | Add the run-owned native HTTP sidecar. An absent section leaves it disabled; any `--content-server-*` knob implies enablement. |
| `host` | `--content-server-host` | `127.0.0.1` | Interface to bind and host embedded in generated URLs. Loopback by default; set a reachable address for a remote inference server. |
| `port` | `--content-server-port` | `8090` | Listener port (`1`–`65535`). |
| `contentDir` | `--content-server-dir` | unset | Existing media directory. Setting it activates image/video file publication. |
| `maxTrackedRecords` | `--content-server-max-tracked-records` | `10000` | Recent completed transfers retained in memory (`100`–`1000000`); lifetime counters do not evict. |

File publication activates only when the server is enabled and `contentDir` is
set. If the server is enabled without a directory, AIPerf creates a
run-scoped temporary serving root but deliberately preserves the normal inline
image/video representation.

The directory is resolved to an absolute path by the frontend. Validation does
not create or inspect it; it must exist and be a directory when execution
begins.

## HTTP surface

| Endpoint | Behavior |
|---|---|
| `GET /healthz` | Returns `200 OK` with `ok`. |
| `GET /content/{path}` | Streams a file with an inferred MIME type and supports byte ranges. |

The serving root is canonicalized. Parent traversal, encoded traversal, and
symlink escapes outside that root are rejected. Generated media is published
through same-directory temporary files; modality-directory escapes are refused
and an existing final symlink is replaced rather than followed.

## Network placement

The inference server—not the AIPerf client transport—fetches these URLs. Set
the content-server host to an address the inference server can reach:

- On one host, the default `127.0.0.1` works as is.
- With host-networked containers, use the host address visible in the container.
- Across machines or Kubernetes pods, use a routable pod IP, host IP, or DNS
  name and expose the selected port.

The server binds loopback by default, so nothing beyond the local host can
reach it until you choose a host. Anything else you set exposes the served
directory on that interface without TLS or authentication. `0.0.0.0` binds
every interface but is not a portable remote destination. Because the configured host is also embedded in media URLs, choose
an explicit reachable address when the inference server is not local.

The native sidecar is registered for scheduled, graph, and static-accuracy
online HTTP execution. Agentic, evaluation, native gRPC, WebSocket, and offline
pairs never wire the content-server base into their media publishers, so an
enabled content server is started but remains inert for those paths rather than
rejected.

## Troubleshooting

- **Generated values are still base64:** enable the server and set
  `contentDir` / `--content-server-dir`.
- **The run fails before sending requests:** create the configured directory and
  ensure it is readable and writable by AIPerf.
- **The model server cannot fetch files:** use a reachable advertised host, open
  the port, and verify `curl http://HOST:PORT/healthz` from the model server's
  network namespace.
- **Port already in use:** select another `port` / `--content-server-port`.
