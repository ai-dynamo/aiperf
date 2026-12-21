// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Source-level contract for the one-way graph schema ownership boundary.

use std::path::PathBuf;

fn workspace_path(relative_path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join(relative_path)
}

#[test]
fn graph_schema_has_a_direct_core_owner_without_engine_reexports() {
    let core_lib = std::fs::read_to_string(workspace_path("core/src/model/graph.rs"))
        .expect("graph schema must be owned by aiperf_core::model::graph");
    assert!(core_lib.contains("pub mod model;"));
    assert!(core_lib.contains("pub mod driver;"));

    let core_driver = std::fs::read_to_string(workspace_path("core/src/model/graph/driver.rs"))
        .expect("serializable trace-driver schema must be owned by aiperf_core::model::graph");
    assert!(core_driver.contains("pub struct TraceDriverSpec"));
    assert!(core_driver.contains("pub struct TraceEnvironmentSpec"));
    assert!(core_driver.contains("pub struct ReplayTraceMetadata"));

    let engine_lib = std::fs::read_to_string(workspace_path("workloads/src/graph.rs"))
        .expect("aiperf-graph library source must exist");
    let engine_driver = std::fs::read_to_string(workspace_path("workloads/src/graph/driver.rs"))
        .expect("aiperf-graph execution driver source must exist");
    assert!(!engine_lib.contains("pub mod model;"));
    assert!(!engine_lib.contains("pub use aiperf_core::model::graph::model"));
    assert!(!engine_lib.contains("pub use aiperf_core::model::graph::driver"));
    assert!(!engine_driver.contains("pub use aiperf_core::model::graph::driver"));
}
