// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Private canonical contract between recorded-source discovery and lowering.

use std::collections::BTreeMap;

use serde_json::Value;

use super::schema::RecordedToolCommand;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RecordedRequestSemantics {
    ReplayRecorded,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RecordedResponseSemantics {
    SubstituteRecorded,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RecordedLiveResponseSemantics {
    ObservationOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RecordedReplaySemantics {
    pub(super) request: RecordedRequestSemantics,
    pub(super) response: RecordedResponseSemantics,
    pub(super) live_response: RecordedLiveResponseSemantics,
}

impl Default for RecordedReplaySemantics {
    fn default() -> Self {
        Self {
            request: RecordedRequestSemantics::ReplayRecorded,
            response: RecordedResponseSemantics::SubstituteRecorded,
            live_response: RecordedLiveResponseSemantics::ObservationOnly,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RecordedActionEncoding {
    ShellCommandV1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RecordedActionEvidence {
    ExtraActions,
    OpenAiToolCalls,
    ResponsesFunctionCalls,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct RecordedActionEvidenceSet(u8);

impl RecordedActionEvidenceSet {
    const EXTRA_ACTIONS: u8 = 1 << 0;
    const OPENAI_TOOL_CALLS: u8 = 1 << 1;
    const RESPONSES_FUNCTION_CALLS: u8 = 1 << 2;

    pub(super) fn insert(&mut self, evidence: RecordedActionEvidence) {
        self.0 |= match evidence {
            RecordedActionEvidence::ExtraActions => Self::EXTRA_ACTIONS,
            RecordedActionEvidence::OpenAiToolCalls => Self::OPENAI_TOOL_CALLS,
            RecordedActionEvidence::ResponsesFunctionCalls => Self::RESPONSES_FUNCTION_CALLS,
        };
    }

    pub(super) fn is_empty(self) -> bool {
        self.0 == 0
    }

    fn iter(self) -> impl Iterator<Item = RecordedActionEvidence> {
        [
            RecordedActionEvidence::ExtraActions,
            RecordedActionEvidence::OpenAiToolCalls,
            RecordedActionEvidence::ResponsesFunctionCalls,
        ]
        .into_iter()
        .filter(move |evidence| self.contains(*evidence))
    }

    fn contains(self, evidence: RecordedActionEvidence) -> bool {
        let bit = match evidence {
            RecordedActionEvidence::ExtraActions => Self::EXTRA_ACTIONS,
            RecordedActionEvidence::OpenAiToolCalls => Self::OPENAI_TOOL_CALLS,
            RecordedActionEvidence::ResponsesFunctionCalls => Self::RESPONSES_FUNCTION_CALLS,
        };
        self.0 & bit != 0
    }
}

impl From<RecordedActionEvidence> for RecordedActionEvidenceSet {
    fn from(evidence: RecordedActionEvidence) -> Self {
        let mut set = Self::default();
        set.insert(evidence);
        set
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum RecordedReplayCapability {
    RequestOnly,
    ExecutableRecordedActions {
        encoding: RecordedActionEncoding,
        evidence: RecordedActionEvidenceSet,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum RecordedEnvironmentHint {
    ContainerImage(String),
}

#[derive(Clone, Debug)]
pub(super) struct CanonicalRecordedReplayContract {
    pub(super) semantics: RecordedReplaySemantics,
    pub(super) capability: RecordedReplayCapability,
    pub(super) environment_hint: Option<RecordedEnvironmentHint>,
    pub(super) model_actions: Vec<Vec<RecordedToolCommand>>,
}

impl CanonicalRecordedReplayContract {
    pub(super) fn from_discovery(
        model_actions: Vec<Vec<RecordedToolCommand>>,
        evidence: RecordedActionEvidenceSet,
        environment_hint: Option<RecordedEnvironmentHint>,
    ) -> Result<Self, &'static str> {
        let has_actions = model_actions.iter().any(|actions| !actions.is_empty());
        let capability = match (has_actions, evidence.is_empty()) {
            (false, true) => RecordedReplayCapability::RequestOnly,
            (true, false) => RecordedReplayCapability::ExecutableRecordedActions {
                encoding: RecordedActionEncoding::ShellCommandV1,
                evidence,
            },
            (true, true) => return Err("recorded actions lack source action evidence"),
            (false, false) => return Err("recorded action evidence has no executable actions"),
        };
        Ok(Self {
            semantics: RecordedReplaySemantics::default(),
            capability,
            environment_hint,
            model_actions,
        })
    }

    pub(super) fn permits_tool_nodes(&self) -> bool {
        matches!(
            &self.capability,
            RecordedReplayCapability::ExecutableRecordedActions {
                encoding: RecordedActionEncoding::ShellCommandV1,
                evidence,
            } if !evidence.is_empty()
        )
    }

    pub(super) fn comparability_annotations(&self) -> BTreeMap<String, Value> {
        let mut annotations = BTreeMap::from([
            (
                "recorded_request".into(),
                Value::String(
                    match self.semantics.request {
                        RecordedRequestSemantics::ReplayRecorded => "replay_recorded",
                    }
                    .into(),
                ),
            ),
            (
                "recorded_response".into(),
                Value::String(
                    match self.semantics.response {
                        RecordedResponseSemantics::SubstituteRecorded => "substitute_recorded",
                    }
                    .into(),
                ),
            ),
            (
                "recorded_live_response".into(),
                Value::String(
                    match self.semantics.live_response {
                        RecordedLiveResponseSemantics::ObservationOnly => "observation_only",
                    }
                    .into(),
                ),
            ),
        ]);
        match &self.capability {
            RecordedReplayCapability::RequestOnly => {
                annotations.insert(
                    "recorded_replay_capability".into(),
                    Value::String("request_only".into()),
                );
            }
            RecordedReplayCapability::ExecutableRecordedActions { encoding, evidence } => {
                annotations.insert(
                    "recorded_replay_capability".into(),
                    Value::String("executable_recorded_actions".into()),
                );
                annotations.insert(
                    "recorded_action_encoding".into(),
                    Value::String(match encoding {
                        RecordedActionEncoding::ShellCommandV1 => "shell_command_v1".into(),
                    }),
                );
                annotations.insert(
                    "recorded_action_evidence".into(),
                    Value::Array(
                        evidence
                            .iter()
                            .map(|evidence| {
                                Value::String(
                                    match evidence {
                                        RecordedActionEvidence::ExtraActions => "extra_actions",
                                        RecordedActionEvidence::OpenAiToolCalls => {
                                            "openai_tool_calls"
                                        }
                                        RecordedActionEvidence::ResponsesFunctionCalls => {
                                            "responses_function_calls"
                                        }
                                    }
                                    .into(),
                                )
                            })
                            .collect(),
                    ),
                );
            }
        }
        if let Some(RecordedEnvironmentHint::ContainerImage(image)) = &self.environment_hint {
            annotations.insert(
                "recorded_environment_hint".into(),
                Value::String(image.clone()),
            );
        }
        annotations
    }
}
