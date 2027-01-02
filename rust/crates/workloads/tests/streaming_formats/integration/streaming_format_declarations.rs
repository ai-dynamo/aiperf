// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Linked declaration inventory tests for the built-in streaming formats.

use std::sync::Arc;

use aiperf_workloads::streaming::{
    action::StreamingActionSinkFactory,
    declaration::{BuiltinStreamingFormats, StreamingRegistrySink},
    format::StreamingDatasetFormatFactory,
    session::StreamingSessionProgramFactory,
    source::StreamingDatasetSourceFactory,
};
// The `#[distributed_slice]` format records live in `aiperf-workloads`, which
// this suite links through the streaming declarations it names.

#[derive(Clone, Default)]
struct FormatInventorySink {
    formats: Vec<&'static str>,
}

impl StreamingRegistrySink for FormatInventorySink {
    fn register_stream_source(
        &mut self,
        factory: Arc<dyn StreamingDatasetSourceFactory>,
    ) -> anyhow::Result<()> {
        anyhow::bail!(
            "format declarations registered source {}",
            factory.descriptor().id
        )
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
        anyhow::bail!(
            "format declarations registered session program {}",
            factory.descriptor().id
        )
    }

    fn register_stream_action_sink(
        &mut self,
        factory: Arc<dyn StreamingActionSinkFactory>,
    ) -> anyhow::Result<()> {
        anyhow::bail!(
            "format declarations registered action sink {}",
            factory.descriptor().id
        )
    }
}

#[test]
fn builtin_format_declarations_compose_static_inventory() {
    let mut sink = FormatInventorySink::default();
    BuiltinStreamingFormats::apply(&mut sink).expect("format declarations compose");

    let mut expected_formats = vec!["streaming_dynamo_trace"];
    expected_formats.push("baseten_trace");
    expected_formats.sort_unstable();
    assert_eq!(sink.formats, expected_formats);
}
