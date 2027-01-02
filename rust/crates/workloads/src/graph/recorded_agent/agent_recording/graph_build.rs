// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared graph-edge construction for recorded-agent lowering.

use aiperf_core::model::graph::model::{GraphRecord, StaticEdge};

pub(super) fn add_edge(
    graph: &mut GraphRecord,
    source: &str,
    target: &str,
    delay_after_predecessor_us: Option<f64>,
) {
    graph.edges.push(StaticEdge {
        source: source.into(),
        target: target.into(),
        delay_after_predecessor_us,
        min_start_delay_us: None,
        delay_after_predecessor_start_us: None,
        delay_after_predecessor_first_token_us: None,
    });
}
