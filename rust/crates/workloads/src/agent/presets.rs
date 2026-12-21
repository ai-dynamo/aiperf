// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Plan-time preset registry and environment-free deterministic echo tools.
//!
//! The registry resolves a preset id into an [`AgentSpec`] at plan time, so
//! `aiperf profile` (runtime) and eval resolve presets without depending on
//! eval. The aiperf-shell presets' prompt templates live beside this crate in
//! `presets/<id>/{system.md, task.md}` and are compiled in; their bytes (with
//! the repository license comment stripped) feed the definition digest.

use crate::agent::api::tool::ToolCallContext;
use crate::agent::api::tool::ToolDispatcher;
use crate::agent::delegation::DELEGATE_TOOL;
use aiperf_core::model::agent::limits::AgentLimits;
use aiperf_core::model::agent::limits::ChildLimits;
use aiperf_core::model::agent::limits::TokenLimits;
use aiperf_core::model::agent::spec::AgentPresetId;
use aiperf_core::model::agent::spec::AgentProgram;
use aiperf_core::model::agent::spec::AgentSpec;
use aiperf_core::model::agent::spec::DelegationSpec;
use aiperf_core::model::agent::spec::ObservationFormat;
use aiperf_core::model::agent::spec::ObservationSpec;
use aiperf_core::model::agent::spec::PromptRef;
use aiperf_core::model::agent::spec::SamplingSpec;
use aiperf_core::model::agent::spec::ToolCatalog;
use aiperf_core::model::agent::spec::ToolConcurrency;
use aiperf_core::model::agent::spec::ToolLoopSpec;
use aiperf_core::model::agent::spec::ToolSpec;
use aiperf_core::model::agent::spec::TrajectoryMode;
use aiperf_core::model::agent::tool::ToolCall;
use aiperf_core::model::agent::tool::ToolOutcome;
use aiperf_core::model::agent::tool::ToolTermination;
use aiperf_core::model::agent::trajectory::AgentDefinitionDigest;
use async_trait::async_trait;
use bytes::Bytes;
use sha2::{Digest, Sha256};
use std::num::{NonZeroU8, NonZeroU32, NonZeroU64};
use std::sync::Arc;

/// A preset is unknown/unbuilt or its required model-call count is zero.
#[derive(Debug, Clone, Copy, thiserror::Error)]
#[error("unknown, unavailable, or invalid agent preset")]
pub struct PresetError;

/// Resolve a built preset at plan time. For the aiperf-shell presets `task` is the
/// issue text, placed inside the task template's `<pr_description>`.
///
/// `delegating` enables the built-in `delegate` tool: the catalog names it and
/// the program carries a [`DelegationSpec`] whose child request defaults to
/// the preset's own limits; the caller narrows the request and sets
/// `limits.children` (zero bounds admit no child). Only the echo preset
/// offers `delegate`; a delegating aiperf-shell preset fails closed.
pub fn resolve(
    preset: AgentPresetId,
    model_calls: u32,
    task: &str,
    delegating: bool,
) -> Result<Arc<AgentSpec>, PresetError> {
    match preset {
        AgentPresetId::HostDefined => Err(PresetError),
        AgentPresetId::Echo => echo_program(model_calls, task, delegating),
        AgentPresetId::AiperfShellV1 | AgentPresetId::AiperfShellEditorV1 if !delegating => {
            aiperf_shell_spec(preset, model_calls, task)
        }
        AgentPresetId::AiperfShellV1 | AgentPresetId::AiperfShellEditorV1 => Err(PresetError),
    }
}

/// The preset's observation policy (what the model reads for each tool
/// outcome), without resolving the task text or limits: the export/replay
/// side re-renders recorded observations with it. The one definition site for
/// each preset's policy; the program builders below call it.
pub fn observation_spec(preset: AgentPresetId) -> ObservationSpec {
    let format = match preset {
        AgentPresetId::HostDefined | AgentPresetId::Echo => ObservationFormat::Plain,
        AgentPresetId::AiperfShellV1 | AgentPresetId::AiperfShellEditorV1 => {
            ObservationFormat::Tagged
        }
    };
    ObservationSpec {
        max_bytes: 10_000,
        head_bytes: 5_000,
        tail_bytes: 5_000,
        format,
    }
}

/// Whether the preset runs the shell turn protocol (`AIPERF_SHELL_PROTOCOL`,
/// below): the first `submit` of a streak is answered with the
/// confirmation observation instead of settling (Harbor bf991e49),
/// and a completion with no tool calls
/// and no text is the dialect's legal no-op wait. The runner gates both
/// behaviors on this; the export/replay side recognizes their recorded forms
/// by the same gate — the one definition site, as for `observation_spec`.
pub fn shell_turn_protocol(preset: AgentPresetId) -> bool {
    matches!(
        preset,
        AgentPresetId::AiperfShellV1 | AgentPresetId::AiperfShellEditorV1
    )
}

/// Per-representation response allocation guard for SWE: 16 MiB.
/// The largest observed HTTP body in the pinned corpus is 1,533,981 B across
/// 1,924 selected calls. Capacity telemetry is unavailable, so the guard
/// provides operational headroom rather than a measured bytes-to-capacity ratio.
pub const AIPERF_SHELL_RESPONSE_ALLOCATION_BYTES: u32 = 16 * 1024 * 1024;

/// The SWE task template's issue placeholder.
const PR_DESCRIPTION_PLACEHOLDER: &str = "{{pr_description}}";
/// The `bash` tool schema. The command text crosses into the task container
/// by staged file handoff, so the schema carries no length bound:
/// Harbor's parser has no keystroke ceiling (bf991e49; tmux paste-buffer
/// chunks) and the kernel's per-argument limit never sees
/// the command. `minLength: 1` is a validity constraint, not a size cap.
const AIPERF_SHELL_PARAMETERS: &[u8] = br#"{"type":"object","properties":{"command":{"type":"string","minLength":1,"description":"The shell command to run in a fresh non-interactive shell in the task working directory."},"duration":{"type":"number","minimum":0,"description":"Seconds to observe the command before the observation returns; the command keeps running. Defaults to 1, capped at 60."}},"required":["command"],"additionalProperties":false}"#;
/// The `submit` tool schema: no arguments.
const AIPERF_SHELL_SUBMIT_PARAMETERS: &[u8] =
    br#"{"type":"object","properties":{},"additionalProperties":false}"#;
/// The `str_replace_editor` tool schema (`aiperf-shell-editor-v1` only).
const AIPERF_SHELL_EDITOR_PARAMETERS: &[u8] = br#"{"type":"object","properties":{"command":{"type":"string","enum":["view","create","str_replace","insert"]},"path":{"type":"string","minLength":1,"description":"Absolute path."},"file_text":{"type":"string"},"old_str":{"type":"string"},"new_str":{"type":"string"},"insert_line":{"type":"integer","minimum":0},"view_range":{"type":"array","items":{"type":"integer"},"minItems":2,"maxItems":2}},"required":["command","path"],"additionalProperties":false}"#;

/// The shell presets' model-visible runner protocol, a definition-digest input.
/// The catalog cannot describe runner behavior by itself, so this marker and
/// the recovery templates participate in the comparability identity. Change
/// the marker only for a deliberate model-visible protocol change; a journal
/// with a different identity refuses with `PlanMismatch`.
///
/// The current protocol requires two consecutive `submit` calls to settle
/// `Submitted`. The first executes the turn's other calls and returns a
/// confirmation observation; a settled turn without `submit` resets the streak (Harbor bf991e49 submit double-confirm).
/// A completion with no tool calls and no text is a legal no-op wait. Length,
/// NoToolCall and TooManyToolCalls format rejections enter history as feedback.
///
/// With `limits.enable_summarize` enabled, provider context-length rejection,
/// pre-issue projection or the proactive free-token threshold compacts history
/// through the three-tier summarization chain. The session continues with a
/// handoff, recorded as `context_compaction`; the model-visible recovery
/// templates participate in the definition digest; the recovery semantics
/// follow Harbor at `bfc6c005`.
///
/// `bash`, `str_replace_editor` and `bash_poll` are `Shared`: independent calls
/// may run concurrently up to `max_parallel_tool_calls`, while `submit` is a
/// barrier. The default limit is one, matching Harbor's sequential command
/// batch (`bf991e49`, `terminus_2.py:1323-1353`)
/// semantics; larger values are an explicit comparability input. `bash_poll {}`
/// observes every running command. Commands are admitted up to the same limit,
/// and observations label command generations when multiple commands may be live.
///
/// `bash.duration` (Harbor bf991e49 `terminus_2.py:1310` parity) controls the observation window in seconds, defaults to one (`terminus_xml_plain_parser.py:337`),
/// and is clamped to the session ceiling and 60 seconds (Harbor's `min(parsed_cmd.duration, 60)`). It never limits command
/// lifetime: a command still active at the window's end is reported `Running`.
/// `bash_poll` and `str_replace_editor` use the session window. Harbor's waitless
/// re-observation (`terminus_2.py:1337-1353`, `tmux_session.py:841-866`) uses an empty command list; the native `bash` schema instead
/// requires a nonempty `command`, so it cannot express that form.
const AIPERF_SHELL_PROTOCOL: &str = "aiperf.agent.shell-protocol/5";

/// The aiperf-shell presets' compiled-in prompt templates.
const AIPERF_SHELL_SYSTEM: &str = include_str!("../presets/aiperf-shell-v1/system.md");
const AIPERF_SHELL_TASK: &str = include_str!("../presets/aiperf-shell-v1/task.md");
const AIPERF_SHELL_EDITOR_SYSTEM: &str =
    include_str!("../presets/aiperf-shell-editor-v1/system.md");
const AIPERF_SHELL_EDITOR_TASK: &str = include_str!("../presets/aiperf-shell-editor-v1/task.md");

/// The repository license comment every Markdown template carries is not
/// prompt text: strip one leading `<!-- … -->` block and the newline after it.
fn strip_license_comment(template: &str) -> &str {
    template
        .strip_prefix("<!--")
        .and_then(|rest| rest.split_once("-->"))
        .map(|(_, body)| body.strip_prefix('\n').unwrap_or(body))
        .unwrap_or(template)
}

/// Resolve `aiperf-shell-v1` or `aiperf-shell-editor-v1`. The definition digest
/// covers the preset id, the model-visible runner protocol marker
/// ([`AIPERF_SHELL_PROTOCOL`]), both templates (not the per-task issue text,
/// so one preset has one comparability identity across tasks), the tool
/// catalog, the observation policy and the context-recovery protocol surface
/// (the unwind/estimate constants and the recovery prompt templates); limits
/// and sampling are separate comparability inputs.
fn aiperf_shell_spec(
    preset: AgentPresetId,
    model_calls: u32,
    issue: &str,
) -> Result<Arc<AgentSpec>, PresetError> {
    let model_calls = NonZeroU32::new(model_calls).ok_or(PresetError)?;
    let (id, system, task_template) = match preset {
        AgentPresetId::AiperfShellV1 => ("aiperf-shell-v1", AIPERF_SHELL_SYSTEM, AIPERF_SHELL_TASK),
        AgentPresetId::AiperfShellEditorV1 => (
            "aiperf-shell-editor-v1",
            AIPERF_SHELL_EDITOR_SYSTEM,
            AIPERF_SHELL_EDITOR_TASK,
        ),
        AgentPresetId::HostDefined | AgentPresetId::Echo => return Err(PresetError),
    };
    let system = strip_license_comment(system);
    let task_template = strip_license_comment(task_template);
    if task_template.matches(PR_DESCRIPTION_PLACEHOLDER).count() != 1 {
        return Err(PresetError);
    }
    let prompt = PromptRef {
        system: system.to_owned(),
        task: task_template.replacen(PR_DESCRIPTION_PLACEHOLDER, issue.trim_end(), 1),
    };
    let mut tools = vec![ToolSpec {
        name: "bash".into(),
        description: Some(
            "Run one shell command in a fresh non-interactive shell in the task working directory. `duration` sets how long the observation waits before returning (default 1, capped at 60); the command keeps running either way."
                .into(),
        ),
        parameters: Bytes::from_static(AIPERF_SHELL_PARAMETERS),
        concurrency: ToolConcurrency::Shared,
    }];
    if preset == AgentPresetId::AiperfShellEditorV1 {
        tools.push(ToolSpec {
            name: "str_replace_editor".into(),
            description: Some(
                "View, create and edit files: view, create, str_replace, insert.".into(),
            ),
            parameters: Bytes::from_static(AIPERF_SHELL_EDITOR_PARAMETERS),
            concurrency: ToolConcurrency::Shared,
        });
    }
    tools.push(ToolSpec {
        name: "bash_poll".into(),
        description: Some("Observe every still-running command for up to the session's observation window without killing it; no new command is launched.".into()),
        parameters: Bytes::from_static(AIPERF_SHELL_SUBMIT_PARAMETERS),
        concurrency: ToolConcurrency::Shared,
    });
    // Harbor bf991e49 submit double-confirm,
    // implemented by the runner for these presets: the first `submit` of a
    // streak executes the turn's other calls, is answered with the
    // confirmation observation ("This will trigger your solution to be
    // graded…"), and yields one more model turn; only a second consecutive
    // `submit` settles the session `Submitted`. A settled turn without a
    // `submit` ends the streak. A completion with no tool calls and no text
    // is the dialect's legal no-op wait (terminus-json-plain's
    // `"commands": []`), not a format
    // error. Neither policy changes this catalog's bytes; both are
    // model-visible, so the definition digest covers them through
    // `AIPERF_SHELL_PROTOCOL` below.
    tools.push(ToolSpec {
        name: "submit".into(),
        description: Some("End the session once the change is complete.".into()),
        parameters: Bytes::from_static(AIPERF_SHELL_SUBMIT_PARAMETERS),
        concurrency: ToolConcurrency::Exclusive,
    });
    let observation = observation_spec(preset);
    let tool_digest_input: Vec<(&str, Option<&str>, &str)> = tools
        .iter()
        .map(|tool| {
            (
                tool.name.as_str(),
                tool.description.as_deref(),
                std::str::from_utf8(&tool.parameters).unwrap_or_default(),
            )
        })
        .collect();
    let definition = serde_json::to_vec(&(
        "aiperf.agent.preset/1",
        id,
        AIPERF_SHELL_PROTOCOL,
        system,
        task_template,
        &tool_digest_input,
        "tagged",
        observation.max_bytes,
        observation.head_bytes,
        observation.tail_bytes,
        // The context-recovery protocol surface: the unwind target and estimate
        // constant decide when compaction occurs; the templates provide the
        // model-visible Harbor bfc6c005 prompt text verbatim.
        (
            "aiperf.agent.context-recovery/1",
            crate::agent::recovery::UNWIND_TARGET_FREE_TOKENS,
            crate::agent::recovery::ESTIMATED_CHARS_PER_TOKEN,
            crate::agent::recovery::SUMMARY_PROMPT_TEMPLATE,
            crate::agent::recovery::QUESTION_PROMPT_TEMPLATE,
            crate::agent::recovery::ANSWER_REQUEST_PREFIX,
            crate::agent::recovery::HANDOFF_PREFIX,
            crate::agent::recovery::HANDOFF_SUFFIX,
            crate::agent::recovery::SHORT_PROMPT_TEMPLATE,
            crate::agent::recovery::SCREEN_ONLY_TEMPLATE,
        ),
    ))
    .map_err(|_| PresetError)?;
    let digest = AgentDefinitionDigest::new(format!("{:x}", Sha256::digest(&definition)))
        .map_err(|_| PresetError)?;
    Ok(Arc::new(AgentSpec {
        program: AgentProgram::ToolLoop(ToolLoopSpec {
            preset,
            completion: aiperf_core::model::agent::spec::CompletionPolicy::SubmitTool,
            prompt,
            tools: ToolCatalog::new(tools).map_err(|_| PresetError)?,
            observation,
            delegation: None,
        }),
        limits: AgentLimits {
            model_calls,
            tool_calls: None,
            // Harbor's command-list parser has no burst count ceiling;
            // response allocation is charged separately from call count.
            max_tool_calls_per_turn: None,
            // The reference-comparable default: one command at a time. The
            // catalog marks the shell tools `Shared` so a caller may raise this
            // to run a turn's independent calls concurrently, but raising it is
            // a deliberate capability the pinned reference harness does not
            // have, so it stays a comparability input rather than a default.
            max_parallel_tool_calls: NonZeroU8::MIN,
            // A native command observation waits at most 60 s; memory guards
            // remain explicit, and the wall limit is resolved from the task.
            command_timeout_ns: NonZeroU64::new(60_000_000_000).ok_or(PresetError)?,
            tokens: TokenLimits::default(),
            context_tokens: None,
            // Harbor bfc6c005 defaults: summarization
            // recovery on, proactive trigger at 8000 estimated free tokens
            // (armed once eval authors the context window via
            // `context_tokens`; the reactive trigger needs none).
            enable_summarize: true,
            proactive_summarization_threshold: NonZeroU32::new(8_000),
            wall_time_ns: None,
            working_time_ns: None,
            // No cumulative history truncation/stop: provider context limits
            // govern full history, matching the Harbor policy.
            history_bytes: None,
            // Measured-corpus allocation envelope; configurable by
            // eval authoring. This is not an output-token/history budget.
            max_response_bytes: NonZeroU32::new(AIPERF_SHELL_RESPONSE_ALLOCATION_BYTES)
                .ok_or(PresetError)?,
            // Harbor bf991e49 returns parse feedback
            // to the model without an error-streak terminal; the runner
            // appends that feedback observation (`runner::format_feedback`).
            // The task wall remains binding.
            consecutive_format_errors: None,
            children: ChildLimits::default(),
        },
        // Eval/profile callers overwrite this sampling placeholder with their
        // authored policy, including eval's explicit server-default nulls.
        sampling: SamplingSpec {
            temperature: Some(0.0),
            max_output_tokens: Some(4096),
        },
        model_retry: Default::default(),
        trajectory: TrajectoryMode::Full,
        definition_digest: digest,
    }))
}
/// Resolve the echo program; definition hashing is plan-time, not runner work.
pub fn echo_spec(model_calls: u32, task: &str) -> Result<Arc<AgentSpec>, PresetError> {
    echo_program(model_calls, task, false)
}
/// The built-in `delegate` tool's argument schema: one non-empty
/// `instruction`, the delegated child's task.
pub const DELEGATE_PARAMETERS: &[u8] = br#"{"type":"object","properties":{"instruction":{"type":"string","minLength":1}},"required":["instruction"],"additionalProperties":false}"#;
fn echo_program(
    model_calls: u32,
    task: &str,
    delegating: bool,
) -> Result<Arc<AgentSpec>, PresetError> {
    let model_calls = NonZeroU32::new(model_calls).ok_or(PresetError)?;
    let prompt = PromptRef {
        system: if delegating {
            "Use echo to inspect observations; delegate subtasks with delegate; call submit when done."
        } else {
            "Use echo to inspect observations; call submit when done."
        }
        .into(),
        task: task.into(),
    };
    let mut entries = vec![
        ToolSpec {
            name: "echo".into(),
            description: None,
            parameters: Bytes::from_static(br#"{"type":"object"}"#),
            concurrency: ToolConcurrency::Shared,
        },
        ToolSpec {
            name: "submit".into(),
            description: None,
            parameters: Bytes::from_static(br#"{"type":"object"}"#),
            concurrency: ToolConcurrency::Exclusive,
        },
    ];
    if delegating {
        // Shared: consecutive delegate calls may run as live siblings, up to
        // `children.max_live`.
        entries.push(ToolSpec {
            name: DELEGATE_TOOL.into(),
            description: None,
            parameters: Bytes::from_static(DELEGATE_PARAMETERS),
            concurrency: ToolConcurrency::Shared,
        });
    }
    let tools = ToolCatalog::new(entries).map_err(|_| PresetError)?;
    // The non-delegating tuple is an existing comparability identity: adding
    // a field here would change every existing echo definition's digest.
    let definition = if delegating {
        serde_json::to_vec(&(
            &prompt.system,
            &prompt.task,
            "echo",
            "submit",
            DELEGATE_TOOL,
            10_000u64,
            5_000u64,
            5_000u64,
        ))
    } else {
        serde_json::to_vec(&(
            &prompt.system,
            &prompt.task,
            "echo",
            "submit",
            10_000u64,
            5_000u64,
            5_000u64,
        ))
    }
    .map_err(|_| PresetError)?;
    let digest = AgentDefinitionDigest::new(format!("{:x}", Sha256::digest(&definition)))
        .map_err(|_| PresetError)?;
    let limits = AgentLimits {
        model_calls,
        tool_calls: None,
        // Literal nonzero constants are invariant by construction.
        max_tool_calls_per_turn: Some(NonZeroU32::new(32).ok_or(PresetError)?),
        // The serial default, like every other session. Echo's tools are pure
        // and zero-duration, so it has no executor to over-subscribe, but one is
        // still the honest value: it serializes absent, so an echo trajectory
        // written before the policy existed stays byte-identical.
        max_parallel_tool_calls: NonZeroU8::MIN,
        command_timeout_ns: NonZeroU64::new(60_000_000_000).ok_or(PresetError)?,
        tokens: TokenLimits::default(),
        context_tokens: None,
        // The echo preset is the harness's own deterministic loop, not a
        // Harbor surface: no summarization recovery.
        enable_summarize: false,
        proactive_summarization_threshold: None,
        wall_time_ns: None,
        working_time_ns: None,
        history_bytes: Some(NonZeroU32::new(8 * 1024 * 1024).ok_or(PresetError)?),
        max_response_bytes: NonZeroU32::new(8 * 1024 * 1024).ok_or(PresetError)?,
        consecutive_format_errors: Some(NonZeroU8::new(3).ok_or(PresetError)?),
        children: ChildLimits::default(),
    };
    Ok(Arc::new(AgentSpec {
        program: AgentProgram::ToolLoop(ToolLoopSpec {
            preset: AgentPresetId::Echo,
            completion: aiperf_core::model::agent::spec::CompletionPolicy::SubmitTool,
            prompt,
            tools,
            observation: observation_spec(AgentPresetId::Echo),
            delegation: delegating.then(|| DelegationSpec {
                child_limits: limits.clone(),
            }),
        }),
        limits,
        sampling: SamplingSpec {
            temperature: Some(0.0),
            max_output_tokens: Some(4096),
        },
        model_retry: Default::default(),
        trajectory: TrajectoryMode::Full,
        definition_digest: digest,
    }))
}

/// A deterministic zero-duration echo dispatcher. It performs no I/O.
pub struct EchoToolDispatcher {
    output: Bytes,
}
impl EchoToolDispatcher {
    /// Use this complete fixture-controlled producer output for every echo call.
    pub fn new(output: Bytes) -> Self {
        Self { output }
    }
}
#[async_trait(?Send)]
impl ToolDispatcher for EchoToolDispatcher {
    fn supports(&self, tool: &str) -> bool {
        tool == "echo"
    }
    fn has_producer_exact_output(&self) -> bool {
        // This dispatcher performs no upstream bounding or transformation: the
        // retained output below is the same buffer as the raw producer output.
        true
    }
    async fn dispatch(&self, call: &ToolCall, cx: &ToolCallContext<'_>) -> ToolOutcome {
        let termination = if cx.stop.source().is_some() {
            ToolTermination::Interrupted
        } else {
            ToolTermination::Exited { code: 0 }
        };
        ToolOutcome {
            call_id: call.call_id.clone(),
            termination,
            output: self.output.clone(),
            raw_output_bytes: self.output.len() as u64,
            duration_ns: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn echo_exact_output_is_explicit_while_host_dispatchers_default_unknown() {
        use crate::agent::api::cancel::CancelLatch;
        use aiperf_core::model::agent::cancel::CancelSource;
        use aiperf_core::model::exchange::wire::ToolCallId;

        struct HostEcho(EchoToolDispatcher);
        #[async_trait::async_trait(?Send)]
        impl ToolDispatcher for HostEcho {
            fn supports(&self, tool: &str) -> bool {
                self.0.supports(tool)
            }
            async fn dispatch(&self, call: &ToolCall, cx: &ToolCallContext<'_>) -> ToolOutcome {
                self.0.dispatch(call, cx).await
            }
        }
        for cancelled in [false, true] {
            let output = Bytes::from_static(b"complete fixture output");
            let echo = EchoToolDispatcher::new(output.clone());
            let host = HostEcho(EchoToolDispatcher::new(output.clone()));
            assert!(echo.has_producer_exact_output());
            assert!(
                !host.has_producer_exact_output(),
                "identical bytes are not producer proof"
            );
            let stop = CancelLatch::default();
            if cancelled {
                stop.fire(CancelSource::Operator);
            }
            let call = ToolCall {
                call_id: ToolCallId::new("call").unwrap(),
                name: "echo".to_owned(),
                args: Bytes::from_static(b"{}"),
            };
            let cx = ToolCallContext {
                stop: &stop,
                timeout_ns: None,
                planned_seq: None,
                max_parallel_tool_calls: Default::default(),
            };
            for outcome in [
                echo.dispatch(&call, &cx).await,
                host.dispatch(&call, &cx).await,
            ] {
                assert_eq!(outcome.output, output);
                assert_eq!(outcome.raw_output_bytes, output.len() as u64);
                assert_eq!(
                    outcome.termination,
                    if cancelled {
                        ToolTermination::Interrupted
                    } else {
                        ToolTermination::Exited { code: 0 }
                    }
                );
            }
        }
    }

    #[test]
    fn dispatcher_output_provenance_defaults_unknown_except_for_echo() {
        struct UnknownOutput;
        #[async_trait(?Send)]
        impl ToolDispatcher for UnknownOutput {
            fn supports(&self, _tool: &str) -> bool {
                false
            }
            async fn dispatch(&self, _call: &ToolCall, _cx: &ToolCallContext<'_>) -> ToolOutcome {
                panic!("the provenance control does not dispatch")
            }
        }

        assert!(!UnknownOutput.has_producer_exact_output());
        assert!(EchoToolDispatcher::new(Bytes::from_static(b"{}")).has_producer_exact_output());
    }

    #[test]
    fn host_defined_program_is_not_a_serializable_or_resolvable_preset() {
        assert!(resolve(AgentPresetId::HostDefined, 1, "task", false).is_err());
        assert!(serde_json::to_value(AgentPresetId::HostDefined).is_err());
        assert!(serde_json::from_str::<AgentPresetId>("\"host-defined\"").is_err());
        assert_eq!(
            observation_spec(AgentPresetId::HostDefined).format,
            ObservationFormat::Plain
        );
        assert!(!shell_turn_protocol(AgentPresetId::HostDefined));
    }

    fn tool_loop(spec: &AgentSpec) -> &ToolLoopSpec {
        let AgentProgram::ToolLoop(program) = &spec.program;
        program
    }

    #[test]
    fn aiperf_shell_presets_resolve_with_their_catalogs_and_tagged_observations() {
        let bash = resolve(AgentPresetId::AiperfShellV1, 250, "Fix the bug.\n", false).unwrap();
        let program = tool_loop(&bash);
        let names: Vec<_> = program
            .tools
            .entries()
            .iter()
            .map(|t| t.name.as_str())
            .collect();
        assert_eq!(names, ["bash", "bash_poll", "submit"]);
        assert_eq!(program.observation.format, ObservationFormat::Tagged);
        assert_eq!(program.observation.max_bytes, 10_000);
        assert_eq!(bash.limits.command_timeout_ns.get(), 60_000_000_000);
        assert!(bash.limits.consecutive_format_errors.is_none());

        let editor = resolve(
            AgentPresetId::AiperfShellEditorV1,
            250,
            "Fix the bug.",
            false,
        )
        .unwrap();
        assert!(editor.limits.consecutive_format_errors.is_none());
        let names: Vec<_> = tool_loop(&editor)
            .tools
            .entries()
            .iter()
            .map(|t| t.name.as_str())
            .collect();
        assert_eq!(names, ["bash", "str_replace_editor", "bash_poll", "submit"]);
        assert_ne!(
            bash.definition_digest, editor.definition_digest,
            "aiperf-shell-editor-v1 has its own comparability key"
        );
    }

    #[test]
    fn the_issue_lands_in_pr_description_and_license_comments_do_not_reach_the_prompt() {
        let spec = resolve(
            AgentPresetId::AiperfShellV1,
            10,
            "The parser drops trailing commas.",
            false,
        )
        .unwrap();
        let program = tool_loop(&spec);
        assert!(
            program
                .prompt
                .task
                .contains("<pr_description>\nThe parser drops trailing commas.\n</pr_description>")
        );
        for text in [&program.prompt.system, &program.prompt.task] {
            assert!(
                !text.contains("SPDX"),
                "license comment leaked into the prompt"
            );
            assert!(!text.contains("{{"), "an unrendered placeholder remains");
        }
    }

    #[test]
    fn swe_prompt_v4_rules_match_task_workdir_network_and_automatic_freeze() {
        let rules = "Rules:\n\n\
    - Do not modify tests, test configuration, or CI files. Change only the source needed to resolve the issue.\n\
    - Network access follows the task's configured policy: it may be public or disabled. You may install packages or reach external services when that policy permits it; do not assume network access is disabled.\n\
    - Your change is collected from the repository's working tree. The harness runs `git add -A` when freezing your patch, collecting tracked changes and non-ignored new files automatically; you do not need to stage them yourself. Ignored untracked files are not included automatically.\n\
    - Do not use interactive programs (editors, pagers, prompts).\n";
        for preset in [
            AgentPresetId::AiperfShellV1,
            AgentPresetId::AiperfShellEditorV1,
        ] {
            let spec = resolve(preset, 10, "Fix the bug.", false).unwrap();
            let system = &tool_loop(&spec).prompt.system;
            assert!(system.contains("Native SWE prompt version: 5.\n"));
            assert!(system.contains(rules), "{preset:?} prompt rules drifted");
            let program = tool_loop(&spec);
            assert!(system.contains("Use `pwd`"));
            assert!(!system.contains("/testbed"));
            assert!(!program.prompt.task.contains("/testbed"));
            for tool in program.tools.entries() {
                assert!(
                    !tool
                        .description
                        .as_deref()
                        .unwrap_or_default()
                        .contains("/testbed")
                );
                assert!(!String::from_utf8_lossy(&tool.parameters).contains("/testbed"));
            }
        }
    }

    #[test]
    fn the_definition_digest_covers_the_templates_not_the_task_text() {
        let a = resolve(AgentPresetId::AiperfShellV1, 10, "issue a", false).unwrap();
        let b = resolve(AgentPresetId::AiperfShellV1, 99, "issue b", false).unwrap();
        assert_eq!(a.definition_digest, b.definition_digest);
    }

    #[test]
    fn aiperf_shell_protocol_v5_definition_digest_goldens() {
        for (preset, golden) in [
            (
                AgentPresetId::AiperfShellV1,
                "aab5352eda9c6d3c67e0150ebe04f3c25994d946c0ffa779221ab8ad6c3c8a71",
            ),
            (
                AgentPresetId::AiperfShellEditorV1,
                "bf01878dc25f49219ea32dd513f02272a17480e6717d1b7ed90c3bd51c80b56a",
            ),
        ] {
            let spec = resolve(preset, 10, "Fix the bug.", false).unwrap();
            assert_eq!(spec.definition_digest.as_str(), golden, "{preset:?}");
        }
    }

    #[test]
    fn zero_model_calls_is_refused() {
        assert!(resolve(AgentPresetId::AiperfShellV1, 0, "x", false).is_err());
    }

    #[test]
    fn a_delegating_swe_preset_fails_closed() {
        // No SWE catalog names the built-in `delegate` tool.
        for preset in [
            AgentPresetId::AiperfShellV1,
            AgentPresetId::AiperfShellEditorV1,
        ] {
            assert!(resolve(preset, 10, "x", true).is_err());
        }
        assert!(resolve(AgentPresetId::Echo, 10, "x", true).is_ok());
    }
}
