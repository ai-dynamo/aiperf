// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites for the owning package.

#[path = "integration/eval_health.rs"]
mod eval_health;

#[path = "integration/harbor_health_training.rs"]
mod harbor_health_training;

#[path = "integration/harbor_format.rs"]
mod harbor_format;
