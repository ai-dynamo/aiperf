// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Trace-local prompt closures at every graph serialization boundary.

use std::collections::{BTreeMap, BTreeSet};

use crate::segment_store::program::{ProgramArena, PromptItem, SpliceKey};
use serde::ser::Error as _;
use serde::{Serialize, Serializer};

use crate::model::graph::model::{ChannelSpec, ExecutableGraphNode, GraphRecord, StaticEdge};

#[derive(Serialize)]
struct GraphWire<'a> {
    #[serde(skip_serializing_if = "ProgramArena::is_empty")]
    programs: ProgramArena,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    program_channels: Vec<&'a str>,
    version: &'a Option<String>,
    system: &'a Option<String>,
    state: &'a BTreeMap<String, ChannelSpec>,
    nodes: BTreeMap<String, ExecutableGraphNode>,
    edges: &'a [StaticEdge],
}

impl Serialize for GraphRecord {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let roots = self
            .nodes
            .values()
            .filter_map(ExecutableGraphNode::as_llm)
            .map(|node| node.program)
            .collect::<Vec<_>>();
        let (programs, mapping) = self.programs.closure(&roots).map_err(S::Error::custom)?;
        let mut keys = BTreeSet::new();
        for id in programs.ids() {
            for item in programs.own_items(id).map_err(S::Error::custom)? {
                if let PromptItem::Splice(key) | PromptItem::Patched { from: key, .. } = item {
                    keys.insert(*key);
                }
            }
        }
        let mut names = Vec::with_capacity(keys.len());
        let mut key_mapping = BTreeMap::new();
        let mut seen_names = BTreeSet::new();
        for key in keys {
            let name = self
                .program_channels
                .get(key.0 as usize)
                .ok_or_else(|| S::Error::custom("unknown graph prompt channel key"))?;
            if !seen_names.insert(name) {
                return Err(S::Error::custom("duplicate graph prompt channel name"));
            }
            let index = u32::try_from(names.len()).map_err(S::Error::custom)?;
            key_mapping.insert(key, SpliceKey(index));
            names.push(name.as_str());
        }
        let programs = programs
            .remap_splices(|key| {
                key_mapping.get(&key).copied().ok_or_else(|| {
                    crate::segment_store::error::SegmentError::Validation(
                        "unknown graph prompt channel key".into(),
                    )
                })
            })
            .map_err(S::Error::custom)?;
        let mut nodes = (*self.nodes).clone();
        for node in nodes
            .values_mut()
            .filter_map(ExecutableGraphNode::as_llm_mut)
        {
            node.program = *mapping
                .get(&node.program)
                .ok_or_else(|| S::Error::custom("unknown graph prompt program"))?;
        }
        GraphWire {
            programs,
            program_channels: names,
            version: &self.version,
            system: &self.system,
            state: &self.state,
            nodes,
            edges: &self.edges,
        }
        .serialize(serializer)
    }
}
