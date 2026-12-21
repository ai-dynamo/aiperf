// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Driver-authored graph stage validation, shared by the engine's staged
//! trace path and the eval-gated NativeGraph lowering.
//!
//! Only a NativeGraph driver authors a staged plan today, but
//! `aiperf_engine::graph::execution` applies the check to every
//! `TraceStageDirective::Execute` a registered driver emits, so it must stay
//! reachable in an `engine` build that carries no `eval` feature.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::error::Error;
use std::fmt::{self, Display};

use aiperf_core::model::graph::model::{GraphTracePlan, START_NODE_ID};

/// Typed refusal at the NativeGraph source boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NativeGraphLoweringError {
    /// The package selected a profile that does not own native graph traversal.
    UnsupportedProfile,
    /// The package did not retain a native graph program source.
    MissingProgram,
    /// The source document is not the supported strict JSON grammar.
    InvalidSource(String),
    /// A declared cycle does not include a finite iteration budget.
    UnboundedCycle {
        /// Source cycle identifier retained for diagnostics.
        cycle: String,
    },
    /// A source model node references no declared package model binding.
    UnknownModelBinding {
        /// Source node identifier.
        node_id: String,
        /// Unresolved model binding identifier.
        binding: String,
    },
    /// A source tool node references no declared tool adapter.
    UnknownToolAdapter {
        /// Source node identifier.
        node_id: String,
        /// Unresolved adapter identifier.
        adapter: String,
    },
    /// A source graph cannot be closed over the shared static graph executor.
    InvalidClosure(String),
}

impl Display for NativeGraphLoweringError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedProfile => {
                formatter.write_str("NativeGraph lowering requires the native_graph profile")
            }
            Self::MissingProgram => formatter.write_str("NativeGraph package has no graph program"),
            Self::InvalidSource(message) => {
                write!(formatter, "invalid NativeGraph source: {message}")
            }
            Self::UnboundedCycle { cycle } => {
                write!(
                    formatter,
                    "NativeGraph cycle {cycle:?} has no finite iteration bound"
                )
            }
            Self::UnknownModelBinding { node_id, binding } => write!(
                formatter,
                "NativeGraph model node {node_id:?} references undeclared binding {binding:?}"
            ),
            Self::UnknownToolAdapter { node_id, adapter } => write!(
                formatter,
                "NativeGraph tool node {node_id:?} references undeclared tool adapter {adapter:?}"
            ),
            Self::InvalidClosure(message) => {
                write!(formatter, "NativeGraph graph is not closed: {message}")
            }
        }
    }
}

impl Error for NativeGraphLoweringError {}

/// Validate closure over one driver-produced NativeGraph stage before execution.
///
/// The validator is intentionally independent of the original source document:
/// every driver-authored rewrite must satisfy these same shared graph facts.
pub fn validate_native_graph_trace_plan(
    plan: &GraphTracePlan,
) -> Result<(), NativeGraphLoweringError> {
    let node_ids = plan.graph.nodes.keys().cloned().collect::<BTreeSet<_>>();
    for (node_id, node) in plan.graph.nodes.iter() {
        if node_id.is_empty() || node_id == START_NODE_ID || node_id == "END" {
            return Err(NativeGraphLoweringError::InvalidClosure(format!(
                "node identifier {node_id:?} is reserved or empty"
            )));
        }
        if !plan.graph.state.contains_key(node.output()) {
            return Err(NativeGraphLoweringError::InvalidClosure(format!(
                "node {node_id:?} writes undeclared channel {:?}",
                node.output()
            )));
        }
        for channel in node
            .read_channels(&plan.graph)
            .map_err(|error| NativeGraphLoweringError::InvalidClosure(error.to_string()))?
        {
            if !plan.graph.state.contains_key(channel) {
                return Err(NativeGraphLoweringError::InvalidClosure(format!(
                    "node {node_id:?} reads undeclared channel {channel:?}"
                )));
            }
        }
    }

    let mut successors = HashMap::<String, Vec<String>>::new();
    let mut predecessors = HashMap::<String, Vec<String>>::new();
    for edge in &plan.graph.edges {
        let source_is_valid = edge.source == START_NODE_ID || node_ids.contains(&edge.source);
        let target_is_valid = edge.target == "END" || node_ids.contains(&edge.target);
        if !source_is_valid
            || !target_is_valid
            || edge.source == "END"
            || edge.target == START_NODE_ID
        {
            return Err(NativeGraphLoweringError::InvalidClosure(format!(
                "edge {:?} -> {:?} references an invalid graph endpoint",
                edge.source, edge.target
            )));
        }
        successors
            .entry(edge.source.clone())
            .or_default()
            .push(edge.target.clone());
        predecessors
            .entry(edge.target.clone())
            .or_default()
            .push(edge.source.clone());
    }
    let reachable = walk_graph(START_NODE_ID, &successors);
    if !node_ids.iter().all(|node_id| reachable.contains(node_id)) {
        let missing = node_ids
            .iter()
            .filter(|node_id| !reachable.contains(*node_id))
            .cloned()
            .collect::<Vec<_>>();
        return Err(NativeGraphLoweringError::InvalidClosure(format!(
            "nodes are unreachable from START: {}",
            missing.join(", ")
        )));
    }
    let reverse = predecessors;
    let reaches_end = walk_graph("END", &reverse);
    if !node_ids.iter().all(|node_id| reaches_end.contains(node_id)) {
        let missing = node_ids
            .iter()
            .filter(|node_id| !reaches_end.contains(*node_id))
            .cloned()
            .collect::<Vec<_>>();
        return Err(NativeGraphLoweringError::InvalidClosure(format!(
            "nodes cannot reach END: {}",
            missing.join(", ")
        )));
    }
    if let Some(cycle) = find_cycle(&node_ids, &successors) {
        return Err(NativeGraphLoweringError::UnboundedCycle { cycle });
    }
    Ok(())
}

pub fn walk_graph(start: &str, edges: &HashMap<String, Vec<String>>) -> HashSet<String> {
    let mut visited = HashSet::new();
    let mut pending = vec![start.to_owned()];
    while let Some(node) = pending.pop() {
        if !visited.insert(node.clone()) {
            continue;
        }
        if let Some(next) = edges.get(&node) {
            pending.extend(next.iter().cloned());
        }
    }
    visited
}

pub(crate) fn find_cycle(
    node_ids: &BTreeSet<String>,
    successors: &HashMap<String, Vec<String>>,
) -> Option<String> {
    fn visit(
        node: &str,
        node_ids: &BTreeSet<String>,
        successors: &HashMap<String, Vec<String>>,
        visiting: &mut BTreeSet<String>,
        visited: &mut BTreeSet<String>,
    ) -> Option<String> {
        if !visiting.insert(node.to_owned()) {
            return Some(node.to_owned());
        }
        if let Some(next) = successors.get(node) {
            for target in next.iter().filter(|target| node_ids.contains(*target)) {
                if !visited.contains(target)
                    && let Some(cycle) = visit(target, node_ids, successors, visiting, visited)
                {
                    return Some(cycle);
                }
            }
        }
        visiting.remove(node);
        visited.insert(node.to_owned());
        None
    }

    let mut visiting = BTreeSet::new();
    let mut visited = BTreeSet::new();
    for node in node_ids {
        if !visited.contains(node)
            && let Some(cycle) = visit(node, node_ids, successors, &mut visiting, &mut visited)
        {
            return Some(cycle);
        }
    }
    None
}
