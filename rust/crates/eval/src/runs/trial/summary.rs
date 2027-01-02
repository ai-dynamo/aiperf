// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The terminal summary of one single-trial `aiperf eval run`
//! ([`EvalRunSummary`]), shared by the native driver and the external
//! agent's driver, with the external trial's capture-plane provenance
//! labels ([`ExternalCapture`]).

use std::path::PathBuf;

use aiperf_core::model::agent::limits::AgentCounters;
use aiperf_core::model::agent::limits::AgentTimeLedger;
use aiperf_core::model::agent::stop::AgentStopReason;

use crate::model::wire::trial::record::VerifyRecord;

/// The terminal summary of one `eval run`.
#[derive(Debug)]
pub struct EvalRunSummary {
    /// The run directory.
    pub run_dir: PathBuf,
    /// Why the agent session stopped (`None` when the trial failed before
    /// the agent ran).
    pub stop: Option<AgentStopReason>,
    /// Observed native session counters; absent for opaque external decisions.
    pub counters: Option<AgentCounters>,
    /// Observed native time ledger; absent when only external wall time is known.
    pub ledger: Option<AgentTimeLedger>,
    /// Observed external command wall time, not a native model/tool time ledger.
    pub external_wall_time_ns: Option<u64>,
    /// Standard records written to the trial's `records.jsonl`.
    pub records_written: usize,
    /// Session retirement faults recorded by the runtime (0 in a healthy run).
    pub session_retire_errors: u64,
    /// The Harbor trial's scalar reward, when one was verified (a patch the
    /// verifier never saw scores 0).
    pub reward: Option<f64>,
    /// The Harbor trial's verification terminal.
    pub verification: Option<VerifyRecord>,
    /// An external agent's command terminal (`None` for a native agent).
    /// Opaque decisions keep `counters` and `ledger` absent; `records_written`
    /// counts retained records, not unobserved model calls.
    pub external: Option<crate::model::wire::external_agent::ExternalTermination>,
    /// Validated terminal reporting facts; never live process or grading authority.
    pub external_terminal: Option<crate::model::wire::external_agent::ExternalTerminalRecord>,
    /// The external trial's capture-plane provenance for the summary
    /// document (`None` for a native run): which plane ran and
    /// what its model metrics are.
    pub external_capture: Option<ExternalCapture>,
    /// The command disposition the route recorded in the trial's
    /// `aiperf.eval.terminal-completion/1` document, carried here so the
    /// stdout summary reports the same fact `trial.json` and the report read.
    /// `None` when the route records no completion disposition: a multi-step
    /// program records its own `program_interrupted` fact instead. Sampling the
    /// live cancellation flag again at the summary would make the two
    /// documents disagree, so the recorded value is carried.
    pub completion: Option<crate::execution::contracts::terminal_result::TerminalCompletionRecord>,
}

/// The external trial's capture-plane provenance labels for the summary
/// document and `trial.json`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
pub struct ExternalCapture {
    /// Always `missing`: this build has no model-listener capture plane.
    pub capture: &'static str,
    /// Always `absent`: no capture plane can observe model metrics.
    pub model_metrics: &'static str,
}

impl ExternalCapture {
    /// The labels for an external trial. No capture plane exists, so the
    /// capture label is always `missing` and no model timing block can be
    /// observed.
    pub fn new() -> Self {
        Self {
            capture: "missing",
            model_metrics: "absent",
        }
    }
}

impl Default for ExternalCapture {
    /// No capture plane: `missing` / `absent`.
    fn default() -> Self {
        Self::new()
    }
}
