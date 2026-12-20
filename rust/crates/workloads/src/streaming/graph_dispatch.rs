// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The streaming side of graph-driven dispatch: the [`GraphWindowSink`]
//! seam a session coordinator folds each window into, and the node-metadata
//! cache shared between window folding and dispatch.
//!
//! The rest of the streaming graph-dispatch path — the executor construction,
//! the dialect-bound [`GraphWindowSink`] implementation, and the
//! `crate::graph::sink::GraphSink` implementation that dispatches
//! through the product's prepared-endpoint `GraphEndpointRuntime` seam — is the
//! engine's live binding, in `aiperf_engine::graph::streaming_graph_dispatch`,
//! because it resolves a runtime `PreparedEndpoint` whose body plan
//! closes over the run's segment arena. This type is the one piece both sides
//! share: the session coordinator (here, in `aiperf-workloads::streaming`)
//! populates it as it discovers nodes, and the engine's dispatch sink reads it
//! back.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt;
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::model::graph::model::{ChannelSpec, ExecutableGraphNode, LlmNode, StaticEdge};
use aiperf_core::segment_store::program::ProgramArena;

/// A window's graph delta that the bound executor rejected.
///
/// Wraps the executor's own error as its source so a caller that needs the
/// typed cause (the graph crate's `TraceError`) can still downcast to it.
#[derive(Debug)]
pub struct GraphWindowError(Box<dyn std::error::Error + Send + Sync + 'static>);

impl GraphWindowError {
    /// Wrap the executor's error.
    pub fn new(source: impl std::error::Error + Send + Sync + 'static) -> Self {
        Self(Box::new(source))
    }
}

impl fmt::Display for GraphWindowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl std::error::Error for GraphWindowError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.0.as_ref())
    }
}

/// Object-safe, wire-message-erased handle onto one running graph executor's
/// window extension.
///
/// Streaming session coordinators (`crate::streaming::session::*`) are dialect-agnostic by
/// construction: they never name a wire-message dialect, a graph sink, or a
/// transport. The dialect-bound executor is generic over that dialect, so a
/// coordinator holds `Rc<dyn GraphWindowSink>` instead and calls
/// [`Self::extend_window`] with plain, dialect-free graph-model types. The
/// streaming module owns this seam because it is the consumer; the engine,
/// which assembles the executor, implements it.
pub trait GraphWindowSink {
    /// Fold one window's newly discovered nodes/edges/channels into the
    /// wrapped executor's trace context.
    fn extend_window(
        &self,
        new_nodes: BTreeMap<String, ExecutableGraphNode>,
        new_edges: Vec<StaticEdge>,
        new_channel_specs: BTreeMap<String, ChannelSpec>,
        new_producers: BTreeMap<String, i64>,
        programs: Arc<ProgramArena>,
        program_channels: Arc<Vec<String>>,
    ) -> Result<(), GraphWindowError>;
}

/// Per-node metadata cache shared between the window-fold call site that
/// discovers a node and the sink that later dispatches it.
///
/// `MaterializedGraphRequest` carries no token count and no conversation
/// identity, and `GraphWindowSink` exposes only `extend_window`, so the sink
/// cannot recover either from its dispatch arguments. The session coordinator
/// inserts each accepted node's [`LlmNode`] here transactionally with the
/// window delta it hands to `extend_window`.
pub type GraphNodeMetadataCache = Rc<RefCell<BTreeMap<String, LlmNode>>>;
