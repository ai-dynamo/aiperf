// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Consolidated eval-source integration proofs: source acquisition and OS
//! custody, Harbor reference resolution, immutable input capture, and the
//! native Harbor Hub protocol and HTTP boundary.

#[cfg(all(unix, feature = "test-util"))]
#[path = "integration/cache_custody.rs"]
mod cache_custody;
#[cfg(all(unix, feature = "test-util"))]
#[path = "integration/git_credentials.rs"]
mod git_credentials;

#[cfg(unix)]
#[path = "integration/lfs.rs"]
mod lfs;
#[cfg(unix)]
#[path = "integration/metadata_cache.rs"]
mod metadata_cache;
#[cfg(unix)]
#[path = "integration/selected.rs"]
mod selected;

#[path = "integration/resolution.rs"]
mod resolution;
#[path = "integration/snapshot.rs"]
mod snapshot;

#[cfg(unix)]
#[path = "integration/bundle.rs"]
mod bundle;
#[path = "integration/oci.rs"]
mod oci;

#[path = "integration/protocol.rs"]
mod protocol;
#[path = "integration/upload_db.rs"]
mod upload_db;
#[path = "integration/upload_rows.rs"]
mod upload_rows;
#[path = "integration/upload_tus.rs"]
mod upload_tus;

#[path = "integration/harbor_executable_dataset_lock.rs"]
mod harbor_executable_dataset_lock;

#[path = "integration/harbor_registry_lock.rs"]
mod harbor_registry_lock;

#[path = "integration/harbor_source_acquisition.rs"]
mod harbor_source_acquisition;
