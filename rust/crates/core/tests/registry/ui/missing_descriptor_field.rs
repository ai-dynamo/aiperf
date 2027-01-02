// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use aiperf_core::registry::descriptor::{PluginDescriptor, PluginFamily};

aiperf_core::register_descriptor!(PluginDescriptor {
    family: PluginFamily::Sampler,
    name: "missing-field",
    aliases: &[],
    options: &[],
});

fn main() {}
