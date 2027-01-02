// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.
//!
//! These are the custody suites: the
//! no-follow artifact writers, the held-descriptor directory reads and the one
//! fail-closed bounded regular-file reader.

#[path = "integration/artifact_writer.rs"]
mod artifact_writer;
#[path = "integration/bounded_no_follow_read.rs"]
mod bounded_no_follow_read;
#[path = "integration/held_file_read.rs"]
mod held_file_read;
#[path = "integration/regular_following_read.rs"]
mod regular_following_read;
#[cfg(windows)]
#[path = "integration/windows_directory_identity.rs"]
mod windows_directory_identity;
