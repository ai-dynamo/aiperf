// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Config-v2 authoring layers beneath the option surface.
//!
//! [`env`] is the environment overlay, [`template`] the template renderer,
//! [`yaml_value`] the authored YAML tree, and [`values`] and [`shapes`] the
//! typed value and section shapes the canonical options decode into.

pub mod env;
pub mod shapes;
pub mod template;
pub mod values;
pub mod yaml_value;
