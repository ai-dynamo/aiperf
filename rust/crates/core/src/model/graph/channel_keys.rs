// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Composition-time interning of graph channel names into dense program sources.

use std::collections::HashMap;

use crate::host_probe::memory_footprint::MemoryFootprintSource;
use crate::host_probe::memory_footprint::MemoryTracker;
use crate::segment_store::error::{SegmentError, SegmentResult};
use crate::segment_store::program::SpliceKey;

/// Construction-only name index. Frozen graph owners retain only the name table.
#[derive(Debug, Default)]
pub struct ChannelKeyBuilder {
    names: Vec<String>,
    index: HashMap<String, SpliceKey>,
}

impl ChannelKeyBuilder {
    /// Return the same key for each occurrence of a channel, in insertion order.
    pub fn intern(&mut self, name: &str) -> SegmentResult<SpliceKey> {
        if let Some(key) = self.index.get(name) {
            return Ok(*key);
        }
        let key = SpliceKey(
            u32::try_from(self.names.len())
                .map_err(|_| SegmentError::Validation("too many graph prompt channels".into()))?,
        );
        self.names.push(name.to_owned());
        self.index.insert(name.to_owned(), key);
        Ok(key)
    }

    /// Publish the dense table and discard the construction hash index.
    pub fn finish(self) -> Vec<String> {
        self.names
    }
}

impl MemoryFootprintSource for ChannelKeyBuilder {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        tracker.vector("graph.program_channels.names", &self.names);
        for name in &self.names {
            tracker.string("graph.program_channels.name", name);
        }
        tracker.hash_map("graph.program_channels.index", &self.index);
        for name in self.index.keys() {
            tracker.string("graph.program_channels.index.name", name);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_dense_stable_and_not_lexically_reordered() {
        let mut builder = ChannelKeyBuilder::default();
        let z = builder.intern("z").unwrap();
        let a = builder.intern("a").unwrap();
        assert_eq!(z, SpliceKey(0));
        assert_eq!(a, SpliceKey(1));
        assert_eq!(builder.intern("z").unwrap(), z);
        assert_eq!(builder.finish(), ["z", "a"]);
    }

    #[test]
    fn construction_name_owners_are_included_in_the_inventory() {
        let mut builder = ChannelKeyBuilder::default();
        builder.intern("channel").unwrap();
        let memory = builder.memory_footprint();
        assert!(memory.untracked_owners.is_empty());
        assert!(
            memory
                .components
                .iter()
                .any(|row| row.name == "graph.program_channels.index")
        );
        assert_eq!(builder.finish(), ["channel"]);
    }
}
