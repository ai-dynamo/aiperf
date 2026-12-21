// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Predetermined graph tool-node execution and observation projection.

use crate::graph::execution::{TraceCompletion, TraceCompletionEvidence};
use aiperf_core::model::graph::model::{RecordedToolDisposition, ToolExecutionSemantics, ToolNode};

use super::dispatch::{
    ToolDispatchContext, ToolDispatchError, ToolDispatchRequest, ToolDispatchResult, ToolDispatcher,
};

const OPENLAB_SUBMISSION_MARKER: &str = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT";
/// Evidence identity emitted only after a successful OpenLAB submission marker.
pub const OPENLAB_SUBMISSION_COMPLETION_EVIDENCE: TraceCompletionEvidence =
    TraceCompletionEvidence::registered("aiperf.graph-tools/openlab-submission/v1");
/// Evidence identity emitted when a recorded `submit` disposition ends a trace.
pub const RECORDED_SUBMISSION_COMPLETION_EVIDENCE: TraceCompletionEvidence =
    TraceCompletionEvidence::registered("aiperf.graph-tools/recorded-submit/v1");

/// Per-command replay evidence for one recorded tool call: the declared
/// disposition plus what the run actually did with it. Content-free: command
/// bytes and output text never appear here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordedToolEvidence {
    /// The dispatch correlation identifier.
    pub call_id: String,
    /// The assigned disposition.
    pub disposition: aiperf_core::model::graph::model::ToolDisposition,
    /// BLAKE3 hex of the command text, binding divergence facts to their
    /// recorded call without retaining command content.
    pub command_blake3: String,
    /// Whether the command dispatched live and produced a measured interval.
    pub measured: bool,
    /// Whether the result was a policy-synthetic observation (never
    /// measured CPU work).
    pub is_synthetic_observation: bool,
    /// The live exit code, when the command dispatched.
    pub exit_code: Option<i32>,
    /// The live measured interval, when dispatched.
    pub duration_ns: Option<u64>,
    /// Whether the live outcome diverged from the recorded expectation.
    pub diverged: bool,
}

impl RecordedToolEvidence {
    /// The evidence entry for a recorded control-flow call that never
    /// dispatches (poll, submit, recorded-denied, interrupted).
    fn not_executed(
        call_id: String,
        disposition: aiperf_core::model::graph::model::ToolDisposition,
        command: &str,
    ) -> Self {
        Self {
            call_id,
            disposition,
            command_blake3: blake3::hash(command.as_bytes()).to_hex().to_string(),
            measured: false,
            is_synthetic_observation: false,
            exit_code: None,
            duration_ns: None,
            diverged: false,
        }
    }
}

/// Generic control decision produced by one successful tool-node execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolNodeControl {
    /// Publish the observation and continue along the authored graph.
    Continue,
    /// Publish the observation and complete the enclosing trace successfully.
    CompleteTrace {
        /// Opaque domain evidence carried by generic graph execution.
        evidence: TraceCompletionEvidence,
    },
}

impl ToolNodeControl {
    /// Return evidence when this control explicitly completes its trace.
    pub const fn completion_evidence(self) -> Option<TraceCompletionEvidence> {
        match self {
            Self::Continue => None,
            Self::CompleteTrace { evidence } => Some(evidence),
        }
    }
}

/// Whether a generic graph completion proves an OpenLAB submission marker.
pub fn is_openlab_submission_completion(completion: TraceCompletion) -> bool {
    completion.evidence() == Some(OPENLAB_SUBMISSION_COMPLETION_EVIDENCE)
}

/// Whether a generic graph completion proves a submission action: either the
/// OpenLAB marker or a recorded `submit` disposition that ended the trace.
pub fn is_recorded_submission_completion(completion: TraceCompletion) -> bool {
    completion.evidence() == Some(OPENLAB_SUBMISSION_COMPLETION_EVIDENCE)
        || completion.evidence() == Some(RECORDED_SUBMISSION_COMPLETION_EVIDENCE)
}

/// Successful output of one predetermined graph tool node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolNodeExecution {
    /// Agent-visible output written to the node's graph channel.
    pub output: String,
    /// Generic graph control selected by the execution semantics.
    pub control: ToolNodeControl,
    /// Per-command disposition evidence, in command order. Empty only when
    /// the node carried no commands.
    pub evidence: Vec<RecordedToolEvidence>,
}

/// Execute one complete predetermined tool node through its trace-owned dispatcher.
///
/// `on_result` observes each terminal command result immediately after dispatch,
/// including results preceding a later infrastructure error. This lets the
/// composition layer record timing without owning command or observation semantics.
/// A failure part-way through the node retains the evidence entries for every
/// command that completed before it on the returned error
/// ([`ToolDispatchError::partial_evidence`]), so the measured prefix survives
/// the node's failure.
pub async fn execute_tool_node(
    dispatcher: &dyn ToolDispatcher,
    node_id: &str,
    node: &ToolNode,
    on_result: &dyn Fn(&ToolDispatchResult),
) -> Result<ToolNodeExecution, ToolDispatchError> {
    // A partial disposition table is corrupt evidence, never a default-to-
    // execute license: a truncated table would run poll and submit slots as
    // shell work. Integrity, not sandbox infrastructure: it latches the run.
    if !node.dispositions.is_empty() && node.dispositions.len() != node.commands.len() {
        return Err(ToolDispatchError::integrity(format!(
            "tool node {node_id} declares {} dispositions for {} commands",
            node.dispositions.len(),
            node.commands.len()
        )));
    }
    match node.execution_semantics {
        ToolExecutionSemantics::Standard => {
            execute_standard_tool_node(dispatcher, node_id, node, on_result).await
        }
        ToolExecutionSemantics::OpenlabRecordedReplay => {
            execute_openlab_recorded_replay(dispatcher, node_id, node, on_result).await
        }
    }
}

/// The disposition declared for one command, defaulting to execute. A node
/// without a table executes everything; a partial table was refused at node
/// entry.
fn declared_disposition(node: &ToolNode, index: usize) -> &RecordedToolDisposition {
    static DEFAULT: RecordedToolDisposition = RecordedToolDisposition {
        disposition: aiperf_core::model::graph::model::ToolDisposition::Execute,
        exit_code: None,
        output_blake3: None,
    };
    node.dispositions.get(index).unwrap_or(&DEFAULT)
}

/// Whether a live outcome diverges from the recorded expectation: exit code,
/// or the recorded output digest when one was retained. Divergence is scoped
/// to live outcomes — a policy-synthetic observation never executed, so it
/// cannot diverge; the substitution is already labelled by
/// `is_synthetic_observation` and excluded from the measured figures.
fn diverged(result: &ToolDispatchResult, declared: &RecordedToolDisposition) -> bool {
    if result.is_synthetic_observation {
        return false;
    }
    if let Some(recorded) = declared.exit_code
        && result.exit_code != recorded
    {
        return true;
    }
    if let Some(recorded) = &declared.output_blake3 {
        return blake3::hash(&result.output).to_hex().as_str() != recorded;
    }
    false
}

/// Dispatches one command and builds its measured evidence entry.
async fn dispatch_and_measure(
    dispatcher: &dyn ToolDispatcher,
    node_id: &str,
    node: &ToolNode,
    index: usize,
    on_result: &dyn Fn(&ToolDispatchResult),
) -> Result<(ToolDispatchResult, RecordedToolEvidence), ToolDispatchError> {
    let command = &node.commands[index];
    let declared = declared_disposition(node, index);
    let call_id = tool_dispatch_call_id(node_id, node, index)?;
    let result = dispatcher
        .dispatch(
            ToolDispatchRequest::new(call_id.clone(), command),
            &ToolDispatchContext {
                timeout_ns: node.timeout_ns,
            },
        )
        .await?;
    on_result(&result);
    let evidence = RecordedToolEvidence {
        call_id,
        disposition: aiperf_core::model::graph::model::ToolDisposition::Execute,
        command_blake3: blake3::hash(command.as_bytes()).to_hex().to_string(),
        measured: true,
        is_synthetic_observation: result.is_synthetic_observation,
        exit_code: Some(result.exit_code),
        duration_ns: Some(result.duration_ns),
        diverged: diverged(&result, declared),
    };
    Ok((result, evidence))
}

/// The disposition gate shared by both semantics: returns the evidence entry
/// for a non-executing call, or `None` when the call executes.
fn control_flow_evidence(
    node_id: &str,
    node: &ToolNode,
    index: usize,
) -> Result<Option<(RecordedToolEvidence, Option<ToolNodeControl>)>, ToolDispatchError> {
    let declared = declared_disposition(node, index);
    if declared.disposition == aiperf_core::model::graph::model::ToolDisposition::Execute {
        return Ok(None);
    }
    let call_id = tool_dispatch_call_id(node_id, node, index)?;
    let command = &node.commands[index];
    use aiperf_core::model::graph::model::ToolDisposition as D;
    let evidence = RecordedToolEvidence::not_executed(call_id, declared.disposition, command);
    let control = match declared.disposition {
        D::Execute => return Ok(None),
        D::Poll | D::RecordedDenied => None,
        D::Submit => Some(ToolNodeControl::CompleteTrace {
            evidence: RECORDED_SUBMISSION_COMPLETION_EVIDENCE,
        }),
        D::Interrupted => None,
    };
    Ok(Some((evidence, control)))
}

async fn execute_standard_tool_node(
    dispatcher: &dyn ToolDispatcher,
    node_id: &str,
    node: &ToolNode,
    on_result: &dyn Fn(&ToolDispatchResult),
) -> Result<ToolNodeExecution, ToolDispatchError> {
    let mut output = String::new();
    let mut evidence = Vec::with_capacity(node.commands.len());
    let mut control = ToolNodeControl::Continue;
    for index in 0..node.commands.len() {
        // A failure retains the evidence gathered so far: commands that
        // already ran keep their measurements on the error's partial
        // evidence instead of being dropped with the node.
        if let Some((entry, control_decision)) = control_flow_evidence(node_id, node, index)
            .map_err(|error| error.with_partial_evidence(std::mem::take(&mut evidence)))?
        {
            evidence.push(entry);
            if let Some(decision) = control_decision {
                control = decision;
                break;
            }
            continue;
        }
        let (result, entry) = dispatch_and_measure(dispatcher, node_id, node, index, on_result)
            .await
            .map_err(|error| error.with_partial_evidence(std::mem::take(&mut evidence)))?;
        evidence.push(entry);
        output.push_str(&String::from_utf8_lossy(&result.output));
    }
    Ok(ToolNodeExecution {
        output,
        control,
        evidence,
    })
}

async fn execute_openlab_recorded_replay(
    dispatcher: &dyn ToolDispatcher,
    node_id: &str,
    node: &ToolNode,
    on_result: &dyn Fn(&ToolDispatchResult),
) -> Result<ToolNodeExecution, ToolDispatchError> {
    let mut observations = Vec::with_capacity(node.commands.len());
    let mut evidence = Vec::with_capacity(node.commands.len());
    let mut control = ToolNodeControl::Continue;
    for index in 0..node.commands.len() {
        // Partial evidence is retained on failure exactly as in the standard
        // semantics: the measured prefix travels on the error.
        if let Some((entry, control_decision)) = control_flow_evidence(node_id, node, index)
            .map_err(|error| error.with_partial_evidence(std::mem::take(&mut evidence)))?
        {
            evidence.push(entry);
            if let Some(decision) = control_decision {
                control = decision;
                break;
            }
            continue;
        }
        let (result, entry) = dispatch_and_measure(dispatcher, node_id, node, index, on_result)
            .await
            .map_err(|error| error.with_partial_evidence(std::mem::take(&mut evidence)))?;
        let call_id = entry.call_id.clone();
        evidence.push(entry);
        let raw_output = String::from_utf8_lossy(&result.output).into_owned();
        if let Some(submission) = openlab_submission(&raw_output, result.exit_code) {
            observations.push(serde_json::json!({
                "role": "exit",
                "content": submission,
                "tool_call_id": call_id,
                "extra": {
                    "raw_output": raw_output,
                    "returncode": result.exit_code,
                    "exception_info": "",
                    "is_timed_out": result.is_timed_out,
                    "is_output_truncated": result.is_output_truncated,
                    "exit_status": "Submitted",
                    "submission": submission,
                },
            }));
            control = ToolNodeControl::CompleteTrace {
                evidence: OPENLAB_SUBMISSION_COMPLETION_EVIDENCE,
            };
            break;
        }
        let returncode = if result.is_timed_out {
            -1
        } else {
            result.exit_code
        };
        let exception_info = if result.is_timed_out {
            "An error occurred while executing the command: command timed out"
        } else {
            ""
        };
        observations.push(serde_json::json!({
            "role": "tool",
            "content": openlab_observation_content(&raw_output, returncode, exception_info),
            "tool_call_id": call_id,
            "extra": {
                "raw_output": raw_output,
                "returncode": returncode,
                "exception_info": exception_info,
                "is_timed_out": result.is_timed_out,
                "is_output_truncated": result.is_output_truncated,
            },
        }));
    }
    let output = serde_json::to_string(&observations).map_err(|error| {
        ToolDispatchError::integrity(format!("serializing tool observations: {error}"))
    })?;
    Ok(ToolNodeExecution {
        output,
        control,
        evidence,
    })
}

fn tool_dispatch_call_id(
    node_id: &str,
    node: &ToolNode,
    index: usize,
) -> Result<String, ToolDispatchError> {
    if node.tool_call_ids.is_empty() {
        return Ok(format!("{node_id}:{index}"));
    }
    if node.tool_call_ids.len() != node.commands.len() {
        return Err(ToolDispatchError::integrity(format!(
            "graph tool node {node_id:?} has {} source tool-call IDs for {} commands",
            node.tool_call_ids.len(),
            node.commands.len()
        )));
    }
    let tool_call_id = node.tool_call_ids.get(index).ok_or_else(|| {
        ToolDispatchError::integrity(format!(
            "graph tool node {node_id:?} lacks source tool-call ID at index {index}"
        ))
    })?;
    if tool_call_id.trim().is_empty() {
        return Err(ToolDispatchError::integrity(format!(
            "graph tool node {node_id:?} has an empty source tool-call ID at index {index}"
        )));
    }
    Ok(tool_call_id.clone())
}

fn openlab_submission(output: &str, exit_code: i32) -> Option<&str> {
    if exit_code != 0 {
        return None;
    }
    let output = output.trim_start();
    let (first_line, submission) = output.split_once('\n').unwrap_or((output, ""));
    (first_line.trim() == OPENLAB_SUBMISSION_MARKER).then_some(submission)
}

fn openlab_observation_content(output: &str, returncode: i32, exception_info: &str) -> String {
    let exception = if exception_info.is_empty() {
        String::new()
    } else {
        format!("<exception>{exception_info}</exception>\n")
    };
    format!("{exception}<returncode>{returncode}</returncode>\n<output>\n{output}</output>")
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::VecDeque;

    use crate::graph::driver::TraceIdentity;
    use bytes::Bytes;

    use super::super::dispatch::TraceOpenContext;
    use super::*;

    /// Dispatcher yielding authored terminal outcomes in dispatch order.
    struct ScriptedDispatcher {
        outcomes: RefCell<VecDeque<Result<ToolDispatchResult, ToolDispatchError>>>,
    }

    #[async_trait::async_trait(?Send)]
    impl ToolDispatcher for ScriptedDispatcher {
        async fn open_trace(
            &self,
            _context: TraceOpenContext<'_>,
        ) -> Result<(), ToolDispatchError> {
            Ok(())
        }

        async fn dispatch(
            &self,
            _request: ToolDispatchRequest,
            _context: &ToolDispatchContext,
        ) -> Result<ToolDispatchResult, ToolDispatchError> {
            self.outcomes
                .borrow_mut()
                .pop_front()
                .expect("one scripted outcome per dispatch")
        }

        async fn close_trace(&self, _trace: &TraceIdentity) -> Result<(), ToolDispatchError> {
            Ok(())
        }
    }

    fn standard_node(commands: &[&str], call_ids: &[&str]) -> ToolNode {
        ToolNode {
            output: "observation".into(),
            commands: commands.iter().map(|command| (*command).into()).collect(),
            tool_call_ids: call_ids.iter().map(|call_id| (*call_id).into()).collect(),
            dispositions: Vec::new(),
            execution_semantics: ToolExecutionSemantics::Standard,
            timeout_ns: None,
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_failed_node_retains_its_measured_prefix_on_the_error() {
        let dispatcher = ScriptedDispatcher {
            outcomes: RefCell::new(VecDeque::from([
                Ok(ToolDispatchResult::completed(
                    "call-first",
                    0,
                    Bytes::from_static(b"first"),
                )),
                Err(ToolDispatchError::new("sandbox exec failed")),
            ])),
        };
        let node = standard_node(
            &["first", "second", "third"],
            &["call-first", "call-second", "call-third"],
        );

        let error = execute_tool_node(&dispatcher, "tool", &node, &|_| {})
            .await
            .expect_err("the failing command fails the node");

        assert!(
            !error.is_integrity(),
            "sandbox exec failures stay attempt-local"
        );
        let partial = error.partial_evidence();
        assert_eq!(
            partial.len(),
            1,
            "only commands that completed before the failure are retained"
        );
        assert_eq!(partial[0].call_id, "call-first");
        assert_eq!(
            partial[0].disposition,
            aiperf_core::model::graph::model::ToolDisposition::Execute
        );
        assert!(partial[0].measured);
        assert!(partial[0].duration_ns.is_some());
        assert_eq!(partial[0].exit_code, Some(0));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_failed_node_retains_control_flow_evidence_before_the_failure() {
        use aiperf_core::model::graph::model::ToolDisposition as D;
        let dispatcher = ScriptedDispatcher {
            outcomes: RefCell::new(VecDeque::from([Err(ToolDispatchError::new(
                "sandbox exec failed",
            ))])),
        };
        let mut node = standard_node(&["observe", "work"], &["call-poll", "call-work"]);
        node.dispositions = vec![
            RecordedToolDisposition {
                disposition: D::Poll,
                exit_code: None,
                output_blake3: None,
            },
            RecordedToolDisposition {
                disposition: D::Execute,
                exit_code: None,
                output_blake3: None,
            },
        ];

        let error = execute_tool_node(&dispatcher, "tool", &node, &|_| {})
            .await
            .expect_err("the failing command fails the node");

        let partial = error.partial_evidence();
        assert_eq!(partial.len(), 1);
        assert_eq!(partial[0].call_id, "call-poll");
        assert_eq!(partial[0].disposition, D::Poll);
        assert!(!partial[0].measured);
        assert_eq!(partial[0].duration_ns, None);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_successful_node_carries_no_partial_evidence_channel() {
        let dispatcher = ScriptedDispatcher {
            outcomes: RefCell::new(VecDeque::from([Ok(ToolDispatchResult::completed(
                "call-first",
                0,
                Bytes::from_static(b"first"),
            ))])),
        };
        let node = standard_node(&["first"], &["call-first"]);

        let execution = execute_tool_node(&dispatcher, "tool", &node, &|_| {})
            .await
            .expect("the node completes");

        assert_eq!(execution.evidence.len(), 1);
        assert_eq!(execution.evidence[0].call_id, "call-first");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_live_outcome_divergence_labels_the_evidence() {
        let dispatcher = ScriptedDispatcher {
            outcomes: RefCell::new(VecDeque::from([Ok(ToolDispatchResult::completed(
                "call-work",
                1,
                Bytes::from_static(b"boom"),
            ))])),
        };
        let mut node = standard_node(&["work"], &["call-work"]);
        node.dispositions = vec![RecordedToolDisposition {
            disposition: aiperf_core::model::graph::model::ToolDisposition::Execute,
            exit_code: Some(0),
            output_blake3: None,
        }];

        let execution = execute_tool_node(&dispatcher, "tool", &node, &|_| {})
            .await
            .expect("the node completes");

        assert_eq!(execution.evidence.len(), 1);
        assert!(
            execution.evidence[0].diverged,
            "a live exit 1 against a recorded exit 0 is a divergence"
        );
        assert!(!execution.evidence[0].is_synthetic_observation);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_policy_synthetic_observation_never_diverges() {
        // The recorded command exited 0 live; replay policy refuses it and
        // synthesizes a 127 observation. That is not a live outcome, so it
        // cannot diverge — the substitution stays labelled synthetic.
        let dispatcher = ScriptedDispatcher {
            outcomes: RefCell::new(VecDeque::from([Ok(ToolDispatchResult::from_synthetic(
                "call-install",
                crate::graph::tools::policy::ToolCommandResult::installer_rejected(),
            ))])),
        };
        let mut node = standard_node(&["apt-get install foo"], &["call-install"]);
        node.dispositions = vec![RecordedToolDisposition {
            disposition: aiperf_core::model::graph::model::ToolDisposition::Execute,
            exit_code: Some(0),
            output_blake3: None,
        }];

        let execution = execute_tool_node(&dispatcher, "tool", &node, &|_| {})
            .await
            .expect("the node completes");

        assert_eq!(execution.evidence.len(), 1);
        assert!(execution.evidence[0].is_synthetic_observation);
        assert!(
            !execution.evidence[0].diverged,
            "a policy-synthetic observation is never a divergence"
        );
        assert_eq!(execution.evidence[0].exit_code, Some(127));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_recorded_denied_call_never_executes_and_never_completes_the_trace() {
        use aiperf_core::model::graph::model::ToolDisposition as D;
        // The dispatcher errors on any dispatch: a denied call must not reach it.
        let dispatcher = ScriptedDispatcher {
            outcomes: RefCell::new(VecDeque::from([Err(ToolDispatchError::new(
                "a refused call must never dispatch",
            ))])),
        };
        let mut node = standard_node(&["submit"], &["call-submit"]);
        node.dispositions = vec![RecordedToolDisposition {
            disposition: D::RecordedDenied,
            exit_code: None,
            output_blake3: None,
        }];

        let execution = execute_tool_node(&dispatcher, "tool", &node, &|_| {})
            .await
            .expect("a refused call is evidence, not a dispatch");

        assert_eq!(execution.control, ToolNodeControl::Continue);
        assert_eq!(execution.evidence.len(), 1);
        assert_eq!(execution.evidence[0].disposition, D::RecordedDenied);
        assert!(!execution.evidence[0].measured);
        assert_eq!(execution.evidence[0].exit_code, None);
        assert!(!execution.evidence[0].diverged);
    }
}
