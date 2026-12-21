// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites for the owning package.

#[path = "integration/generated_agent_input.rs"]
mod generated_agent_input;

#[path = "integration/graph_input_public_weka.rs"]
mod graph_input_public_weka;

#[path = "integration/graph_input_source_compatibility.rs"]
mod graph_input_source_compatibility;

#[path = "integration/prepared_source_overrides.rs"]
mod prepared_source_overrides;

#[path = "integration/recorded_agent_distributed.rs"]
mod recorded_agent_distributed;

#[path = "integration/recorded_agent_lowering.rs"]
mod recorded_agent_lowering;

#[path = "integration/recorded_agent_pinch_fixture.rs"]
mod recorded_agent_pinch_fixture;

#[path = "integration/recorded_agent_session_lowering.rs"]
mod recorded_agent_session_lowering;

#[path = "integration/recorded_agent_artifacts.rs"]
mod recorded_agent_artifacts;

#[path = "integration/recorded_agent_atif_acceptance.rs"]
mod recorded_agent_atif_acceptance;

#[path = "integration/recorded_agent_atif_import.rs"]
mod recorded_agent_atif_import;

#[path = "integration/recorded_agent_cache.rs"]
mod recorded_agent_cache;

#[path = "integration/recorded_agent_claude_import.rs"]
mod recorded_agent_claude_import;

#[path = "integration/recorded_agent_codex_import.rs"]
mod recorded_agent_codex_import;

#[path = "integration/recorded_agent_driver.rs"]
mod recorded_agent_driver;

#[path = "integration/recorded_agent_environment.rs"]
mod recorded_agent_environment;

#[path = "integration/recorded_agent_lifecycle.rs"]
mod recorded_agent_lifecycle;

#[path = "integration/recorded_agent_metrics.rs"]
mod recorded_agent_metrics;

#[path = "integration/recorded_agent_protocol.rs"]
mod recorded_agent_protocol;

#[path = "integration/recorded_agent_provenance.rs"]
mod recorded_agent_provenance;

#[path = "integration/recorded_agent_resume.rs"]
mod recorded_agent_resume;

#[path = "integration/recorded_agent_scenario.rs"]
mod recorded_agent_scenario;

#[path = "integration/recorded_agent_session_discovery.rs"]
mod recorded_agent_session_discovery;
