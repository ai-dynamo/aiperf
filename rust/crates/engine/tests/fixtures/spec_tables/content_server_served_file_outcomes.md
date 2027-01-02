<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Content server: served-file outcomes

The HTTP status each `/content` outcome answers. The content-server unit tests
in `src/content_server/server.rs` carry the same table as
`SERVED_FILE_OUTCOMES`; keep the two in step.

<!-- served-file-outcomes:start -->

| Outcome | Condition | Status | Reason |
| --- | --- | --- | --- |
| `method-not-allowed` | A method other than GET or HEAD, on any `/content` target, before decoding or any filesystem access | 405, `Allow: GET,HEAD` | The route only reads; refusing first keeps the answer independent of whether the target exists and spends no filesystem work. |
| `parent-component` | A `..`, root or drive-prefix component, including percent-encoded, before any filesystem access | 403 | Traversal syntax is refused lexically and never reaches the filesystem. |
| `undecodable-path` | A path that is not valid UTF-8 after percent-decoding | 404 | No served file can carry the name, so nothing is named. |
| `missing-entry` | A missing entry at any component | 404 | Nothing is named. |
| `directory` | A directory leaf, including the root and a link to a directory | 404 | Only regular files are served; there is no index or listing. |
| `non-directory-component` | An intermediate component that is not a directory | 404 | A path through a file names no reachable entry. |
| `rejected-name` | A name the descriptor primitive rejects as a single component, such as an embedded NUL | 404 | The name cannot denote one entry, so nothing is named. |
| `windows-refused-name` | On Windows, a name the confined-open primitive refuses (empty, `.`/`..`, a separator, the `:` stream separator, a NUL, or too long for a `UNICODE_STRING`), in the request or in a followed link's resolved target, screened before any open | 404 | Intentional deviation from `overlong-name`: the name cannot exist on the platform, and the server declines to confirm anything about it. The primitive reports these with the error it uses for a reparse point, so they are screened by name rather than classified after the open. |
| `overlong-name` | A name the operating system refuses by its shape at open time (`ENAMETOOLONG` or `EINVAL` on Unix, an invalid or overlong name on Windows) | 403 | A shape refusal, not a lookup: no entry could carry the name, so there is no existence to leak. |
| `link-escape` | A symlink or junction resolving outside the root, including a component swapped for one between requests or after validation | 403 | Confinement: nothing outside the root is served. |
| `link-loop` | A symlink loop, the 41st link of one request, or a resolution leaving more components to walk than the request's own plus 40 × 2048 | 403 | Link refusal with bounded work per request. |
| `reparse-point` | On Windows, a reparse point that is not a symlink or junction, such as a cloud-files placeholder or a deduplicated file | 403 | It cannot be opened without following it. |
| `special-file` | A FIFO, socket or device, opened non-blocking and refused by the regular-file guard, or refused by the open itself with `ENXIO` (a Unix socket, or a device with no driver) or `EOPNOTSUPP` (an XNU Unix socket) | 403 | A type refusal: only regular files are media. |
| `permission-denied` | A component or file the server process may not open | 403 | The operating system refused authorization. |
| `io-failure` | Any other open, metadata or seek failure, such as descriptor exhaustion or a Windows sharing violation | 500, logged | Operational: it proves nothing about the path, so it is not reported as a refusal. The log carries the OS error only. |
| `empty-range` | Any `Range` on an empty file | 416, `Content-Range: bytes */0` | No byte range of an empty representation is satisfiable. |
| `multipart-range` | A `Range` with more than one span | 416, `Content-Range: bytes */<size>` | Multipart byte-range responses are not implemented. |
| `unsatisfiable-range` | A `Range` outside the file | 416, `Content-Range: bytes */<size>` | The requested bytes do not exist. |
| `precondition-failed` | `If-Unmodified-Since` before the modification time, or an unreadable modification time | 412 | Freshness could not be established. |
| `not-modified` | `If-Modified-Since` at or after the modification time | 304 | The client's copy is current. |

<!-- served-file-outcomes:end -->
