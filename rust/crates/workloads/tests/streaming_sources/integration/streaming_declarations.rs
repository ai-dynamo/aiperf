// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Linked declaration inventory tests for the built-in streaming sources.

use std::{any::TypeId, sync::Arc};

use aiperf_workloads::streaming::{
    action::StreamingActionSinkFactory,
    declaration::{
        BuiltinStreamingActionSinks, BuiltinStreamingSessionPrograms, BuiltinStreamingSources,
        DeclarationOrigin, StreamingRegistrySink, StreamingSourceRegistration,
        apply_source_declarations, register_declared_source,
    },
    format::StreamingDatasetFormatFactory,
    session::StreamingSessionProgramFactory,
    source::StreamingDatasetSourceFactory,
};

#[derive(Clone, Default)]
struct InventorySink {
    sources: Vec<&'static str>,
    formats: Vec<&'static str>,
    sessions: Vec<&'static str>,
    actions: Vec<&'static str>,
}

impl StreamingRegistrySink for InventorySink {
    fn register_stream_source(
        &mut self,
        factory: Arc<dyn StreamingDatasetSourceFactory>,
    ) -> anyhow::Result<()> {
        self.sources.push(factory.descriptor().id);
        Ok(())
    }

    fn register_stream_format(
        &mut self,
        factory: Arc<dyn StreamingDatasetFormatFactory>,
    ) -> anyhow::Result<()> {
        self.formats.push(factory.descriptor().id);
        Ok(())
    }

    fn register_stream_session_program(
        &mut self,
        factory: Arc<dyn StreamingSessionProgramFactory>,
    ) -> anyhow::Result<()> {
        self.sessions.push(factory.descriptor().id);
        Ok(())
    }

    fn register_stream_action_sink(
        &mut self,
        factory: Arc<dyn StreamingActionSinkFactory>,
    ) -> anyhow::Result<()> {
        self.actions.push(factory.descriptor().id);
        Ok(())
    }
}

#[test]
fn builtin_declarations_compose_static_streaming_inventory() {
    let mut sink = InventorySink::default();
    BuiltinStreamingSources::apply(&mut sink).expect("source declarations compose");
    BuiltinStreamingSessionPrograms::apply(&mut sink).expect("session declarations compose");
    BuiltinStreamingActionSinks::apply(&mut sink).expect("action declarations compose");

    #[cfg_attr(not(feature = "streaming-s3"), allow(unused_mut))]
    let mut expected_sources = vec!["local"];
    #[cfg(feature = "streaming-s3")]
    expected_sources.push("s3");
    assert_eq!(sink.sources, expected_sources);

    // Formats live in `crate::streaming::formats`, which this crate does not link.
    assert!(sink.formats.is_empty());
    assert_eq!(
        sink.sessions,
        ["agent_graph", "conversation", "streaming_trie"]
    );
    assert_eq!(sink.actions, ["session_state"]);
}

struct TestBundle;

fn test_bundle_type_id() -> TypeId {
    TypeId::of::<TestBundle>()
}

fn local_source_factory() -> Arc<dyn StreamingDatasetSourceFactory> {
    Arc::new(aiperf_workloads::streaming::sources::local::LocalSourceFactory)
}

fn test_origin() -> DeclarationOrigin {
    DeclarationOrigin {
        module: module_path!(),
        line: line!(),
        column: column!(),
        implementation: "test local source",
    }
}

#[test]
fn source_declarations_reject_normalized_collisions_without_mutating_sink() {
    let registrations = [
        StreamingSourceRegistration {
            bundle_type_id: test_bundle_type_id,
            origin: test_origin(),
            id: "local",
            factory: local_source_factory,
        },
        StreamingSourceRegistration {
            bundle_type_id: test_bundle_type_id,
            origin: test_origin(),
            id: "LOCAL",
            factory: local_source_factory,
        },
    ];
    let mut sink = InventorySink::default();

    let error = apply_source_declarations(&mut sink, test_bundle_type_id(), &registrations)
        .expect_err("normalized duplicate IDs are rejected");

    assert!(error.to_string().contains("duplicate streaming source"));
    assert!(sink.sources.is_empty());
}

#[test]
fn source_declarations_ignore_unselected_bundles() {
    let registrations = [StreamingSourceRegistration {
        bundle_type_id: test_bundle_type_id,
        origin: test_origin(),
        id: "local",
        factory: local_source_factory,
    }];
    let mut sink = InventorySink::default();

    apply_source_declarations(&mut sink, TypeId::of::<()>(), &registrations)
        .expect("unselected declarations are inert");

    assert!(sink.sources.is_empty());
}

#[test]
fn declared_source_id_mismatch_rolls_back_staged_registration() {
    let mut sink = InventorySink::default();

    let error = register_declared_source(&mut sink, "different", local_source_factory())
        .expect_err("mismatched factory descriptor is rejected");

    assert!(error.to_string().contains("does not match"));
    assert!(sink.sources.is_empty());
}

#[test]
fn declared_source_can_register_through_manual_composition() {
    let mut sink = InventorySink::default();

    register_declared_source(&mut sink, "local", local_source_factory())
        .expect("matching manual factory registration succeeds");

    assert_eq!(sink.sources, ["local"]);
}
