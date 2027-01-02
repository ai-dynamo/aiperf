// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Direct-owner integration coverage for authored conditional-graph parsing.

use aiperf_workloads::graph::conditional::parse_authored_graph;

#[test]
fn conditional_parser_is_available_from_its_direct_owner() {
    let document = parse_authored_graph(b"graph: {}\ntraces: []\n")
        .expect("the direct owner parses a structurally empty authored graph");

    assert!(document.graph.state.is_empty());
    assert!(document.graph.nodes.is_empty());
    assert!(document.graph.edges.is_empty());
    assert!(document.traces.is_empty());
}
