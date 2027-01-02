// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Strict Mini-SWE-Agent replay and non-executable imported session discovery.

mod agent_recording {
    mod contract;
    mod corpus_digest;
    mod discovery;
    pub mod export;
    mod fixture;
    mod graph_build;
    mod hermes;
    pub mod import;
    mod lowering;
    mod path_safety;
    mod recipes;
    mod schema;
    mod suite_manifest;

    #[cfg(test)]
    mod tests;

    pub use corpus_digest::{
        InvalidRecordedCorpusDigest, RecordedCorpusDigest, RecordedCorpusDigestMismatch,
    };
    pub use discovery::{
        RecordedAgentInputError, RecordedAgentInputSource, ValidatedRecordedAgentCorpus,
        ValidatedRecordedAgentTrace, classify_recorded_agent_input, discover_recorded_agent_input,
        discover_recorded_agent_input_auto, discover_recorded_agent_recording_bytes,
    };
    pub use fixture::{CanonicalReplayFixture, CanonicalReplayFixtureDigestIndex};
    pub use hermes::{
        HermesMessageHistory, HermesSourceDigest, HermesSourceProvenance, HermesSourceTiming,
        ValidatedHermesReplayCall, ValidatedHermesReplayCorpus,
        discover_hermes_request_replay_input,
    };
    pub use import::{
        ATIF_MAX_BYTES, ImportedAgentError, ImportedAgentReadSet, ImportedAgentSelectionRequest,
        ImportedAgentSession, ImportedAgentSource, ImportedAgentSourceFile, ImportedModelCall,
        ImportedSessionFamily, ImportedSubagentParent, ImportedToolAction, ImportedToolTermination,
        MAX_ATIF_DEPTH, MAX_ATIF_REPLAY_BYTES, MAX_ATIF_STEPS, RawJsonMessage,
        detect_imported_agent_source, discover_imported_agent_read_set,
        lower_imported_agent_sessions, parse_claude_session, parse_codex_session,
        parse_imported_agent_sessions, parse_imported_agent_sessions_with_preloaded,
    };
    pub use lowering::{
        BuiltinReplayRequestProfileResolver, RecordedAgentLoweringError, ReplayRequestProfile,
        ReplayRequestProfileResolver, is_replay_eligible_tool_call,
        lower_hermes_request_replay_corpus, lower_recorded_agent_corpus,
    };
    pub use recipes::{
        DEFAULT_PINCHBENCH_COMMAND_TIMEOUT_NS, DEFAULT_SWEBENCH_COMMAND_TIMEOUT_NS,
        RecordedEnvironmentRequest, resolve_recorded_environment,
    };
    pub use schema::{
        ExpectedCorpusShape, RecordedAgentEvent, RecordedAgentMetadata, RecordedAgentRecording,
        RecordedAgentReplayManifest, RecordedProviderRequest, RecordedToolCommand, ReplayDefaults,
    };
}

pub use agent_recording::*;
