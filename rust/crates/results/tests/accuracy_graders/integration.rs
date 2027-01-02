// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#[cfg(target_os = "linux")]
#[path = "integration/lcb_stdin_write_deadline.rs"]
mod lcb_stdin_write_deadline;
#[path = "integration/lighteval_oracle_disposition.rs"]
mod lighteval_oracle_disposition;
#[path = "integration/oracle_grader_registration.rs"]
mod oracle_grader_registration;
