// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#[path = "integration/aggregate_publication.rs"]
mod aggregate_publication;
#[path = "integration/console_oracle_parity.rs"]
mod console_oracle_parity;
#[path = "integration/export_exact_records.rs"]
mod export_exact_records;
#[path = "integration/result_honesty.rs"]
mod result_honesty;
#[path = "integration/sweep_aggregate.rs"]
mod sweep_aggregate;
