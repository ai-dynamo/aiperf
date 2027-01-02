// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kubeconfig credential handling for the native client.
//!
//! [`process`] supervises exec/auth-provider credential processes, [`source`]
//! reloads kubeconfig authority, [`retry`] owns the credential wait and retry
//! policy, and the platform shims ([`terminal`] on unix, [`windows`] on Windows)
//! attach credential processes to a terminal or job object.

pub(super) mod process;
pub(crate) mod retry;
pub(super) mod source;
#[cfg(unix)]
mod terminal;
#[cfg(windows)]
pub(super) mod windows;
