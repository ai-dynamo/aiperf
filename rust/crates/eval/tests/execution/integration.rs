// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#[path = "integration/command_authority_build.rs"]
mod command_authority_build;
#[path = "integration/command_authority_launch.rs"]
mod command_authority_launch;
#[path = "integration/eval_semantic.rs"]
mod eval_semantic;
#[path = "integration/harbor_semantic.rs"]
mod harbor_semantic;
// Launches `/bin/sh`, and its cleanup always errors off Unix.
#[cfg(unix)]
#[path = "integration/local_process_stdout.rs"]
mod local_process_stdout;
#[path = "integration/openlab_contracts.rs"]
mod openlab_contracts;
// Requires Docker, stock Alpine/Debian images and public installer egress.
#[cfg(feature = "test-util")]
#[path = "integration/provider_installers.rs"]
mod provider_installers;

#[cfg(all(unix, feature = "test-util"))]
#[path = "integration/artifact_fifo.rs"]
mod artifact_fifo;

#[path = "integration/eval_decode.rs"]
mod eval_decode;

#[path = "integration/eval_identity.rs"]
mod eval_identity;

#[path = "integration/eval_regrade.rs"]
mod eval_regrade;

#[path = "integration/eval_run_event_wire.rs"]
mod eval_run_event_wire;

#[path = "integration/eval_run_request_allowlist.rs"]
mod eval_run_request_allowlist;

#[path = "integration/eval_run_request_wire.rs"]
mod eval_run_request_wire;

#[path = "integration/eval_run_terminal_wire.rs"]
mod eval_run_terminal_wire;

#[path = "integration/eval_verifier.rs"]
mod eval_verifier;

#[path = "integration/eval_verifier_decode.rs"]
mod eval_verifier_decode;

#[path = "integration/harbor_import.rs"]
mod harbor_import;

#[path = "integration/harbor_live_plan.rs"]
mod harbor_live_plan;

#[path = "integration/harbor_manifest_admission.rs"]
mod harbor_manifest_admission;

#[path = "integration/hub_dataset_lock.rs"]
mod hub_dataset_lock;

#[path = "integration/native_graph_artifacts.rs"]
mod native_graph_artifacts;

#[path = "integration/native_graph_package.rs"]
mod native_graph_package;

#[path = "integration/native_graph_protocol.rs"]
mod native_graph_protocol;

#[path = "integration/openlab_sealed_boundary.rs"]
mod openlab_sealed_boundary;

#[path = "integration/resolved_trial.rs"]
mod resolved_trial;
