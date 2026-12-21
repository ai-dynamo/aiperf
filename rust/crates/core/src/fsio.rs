// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The filesystem and I/O floor: custody-preserving artifact I/O, atomic
//! directory publication, bounded JSON overlays, and the shared path, text and
//! numeric-rendering policy.
//!
//! These modules are the security mechanisms below
//! every artifact writer: create-new, no-follow, owner-only run-directory
//! writers, held-descriptor directory custody, and the handle-relative Windows
//! FFI that keeps a name from being resolved at any point in the install or
//! cleanup arms.
//!
//! - [`artifact_file`] — the create-new, no-follow, owner-only run-directory
//!   artifact writers, held-descriptor directory custody, optional resource-I/O
//!   classification, and the one fail-closed bounded regular-file reader.
//! - [`compression`] — the one owner of the compression-frame magic table:
//!   which codec, if any, opens a byte prefix.
//! - [`net`] — the canonical exact IP-literal bracket strip and the loopback
//!   host predicate applied at every getaddrinfo and cleartext-HTTP boundary.
//! - [`number_format`] — Python-compatible thousands grouping for console
//!   number rendering.
//! - [`path`] — the shared path-resolution policy: `~` expansion and the
//!   symlink-component walk.
//! - [`process`] — the expected-parent kernel death-signal installer shared by
//!   native child-process launchers.
//! - [`quantity`] — typed monotonic time quantities, `Ts` and `Dur`.
//! - [`raw_json`] — bounded byte-span JSON overlays: untouched authored bytes
//!   are never serialized through a decoded value.
//! - [`results_root`] — the prepared results artifact root: retained-identity,
//!   no-replace artifact and readiness-marker publication and the selected
//!   publication commit right.
//! - [`staged_dir`] — atomic **no-replace** publication of a freshly created
//!   private directory.
//! - [`staging_name`] — collision-checked `pid-ordinal` names for staged files
//!   that are renamed or linked into place.
//! - [`text`] — terminal-safety primitives for printing untrusted text.
//! - `test_util` — the fixture-archive decoder, compiled only under the
//!   `test-util` feature for test and benchmark support.
//! - `windows_nt` — the one owner of the handle-relative Windows filesystem
//!   FFI, gated to Windows targets at its declaration below.

pub mod artifact_file;
pub mod atomic_replace;
pub mod compression;
pub mod net;
pub mod number_format;
pub mod path;
pub mod process;
pub mod quantity;
pub mod raw_json;
pub mod results_root;
pub mod staged_dir;
pub mod staging_name;
#[cfg(feature = "test-util")]
pub mod test_util;
pub mod text;
#[cfg(windows)]
pub mod windows_nt;
