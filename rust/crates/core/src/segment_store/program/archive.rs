// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Versioned layered program closures. Derived traversal tries are rebuilt, not trusted.

use super::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct NodeWire {
    prefix: Option<ProgramId>,
    items: Vec<PromptItem>,
    own: PromptCounts,
    minimum: u32,
    trace_block_size: Option<usize>,
}
#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct LayerWire {
    ordinal: u32,
    nodes: Vec<Option<NodeWire>>,
}
#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct ArenaWire {
    version: u32,
    next_layer: u32,
    floor: u32,
    layers: Vec<LayerWire>,
}

fn wire(arena: &ProgramArena) -> SegmentResult<ArenaWire> {
    let mut layers = Vec::new();
    for layer in arena
        .layers
        .iter()
        .map(Arc::as_ref)
        .chain(std::iter::once(&arena.current))
        .filter(|layer| !layer.nodes.is_empty())
    {
        let mut nodes = Vec::with_capacity(layer.nodes.len());
        for (local, node) in layer.nodes.iter().enumerate() {
            let id = ProgramId::from_parts(layer.ordinal, local as u32);
            nodes.push(
                match node
                    .as_ref()
                    .filter(|node| node.min_reachable_layer >= arena.floor)
                {
                    Some(node) => Some(NodeWire {
                        prefix: node.prefix,
                        items: arena.own_items(id)?.to_vec(),
                        own: node.own_counts,
                        minimum: node.min_reachable_layer,
                        trace_block_size: node.trace_block_size,
                    }),
                    None => None,
                },
            );
        }
        layers.push(LayerWire {
            ordinal: layer.ordinal,
            nodes,
        });
    }
    let next_layer = if arena.current.nodes.is_empty() {
        arena.next_layer
    } else {
        arena
            .current
            .ordinal
            .checked_add(1)
            .ok_or_else(|| invalid("program layer capacity exceeded"))?
            .max(arena.next_layer)
    };
    Ok(ArenaWire {
        version: 2,
        next_layer,
        floor: arena.floor,
        layers,
    })
}
impl Serialize for ProgramArena {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        wire(self)
            .map_err(serde::ser::Error::custom)?
            .serialize(serializer)
    }
}
impl<'de> Deserialize<'de> for ProgramArena {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        rebuild(ArenaWire::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}

/// Canonical wire identity: the accessible programs with their prefix
/// structure, exact item content references, derived counts, reachability
/// minima, placement ordinals and high-water/floor marks. Rebuilt hash-cons
/// indexes and splice-trie internals are representation, never identity, and
/// do not participate. An arena whose internal state cannot be wired compares
/// unequal even to itself, so `Eq` is deliberately not claimed.
impl PartialEq for ProgramArena {
    fn eq(&self, other: &Self) -> bool {
        match (wire(self), wire(other)) {
            (Ok(left), Ok(right)) => left == right,
            _ => false,
        }
    }
}

fn rebuild(wire: ArenaWire) -> SegmentResult<ProgramArena> {
    if wire.version != 2 {
        return Err(invalid("unsupported program archive version"));
    }
    if wire.floor > wire.next_layer {
        return Err(invalid(
            "program eviction floor exceeds its high-water mark",
        ));
    }
    let mut arena = ProgramArena {
        floor: wire.floor,
        ..ProgramArena::default()
    };
    let mut previous_layer = None;
    for layer in wire.layers {
        if layer.ordinal < wire.floor
            || layer.ordinal >= wire.next_layer
            || previous_layer.is_some_and(|previous| previous >= layer.ordinal)
        {
            return Err(invalid(
                "program layers are overlapping, unordered or outside their high-water mark",
            ));
        }
        previous_layer = Some(layer.ordinal);
        arena.current.ordinal = layer.ordinal;
        arena.splice_sets.advance_layer(layer.ordinal)?;
        for (local, node) in layer.nodes.into_iter().enumerate() {
            let local = u32::try_from(local).map_err(|_| invalid("too many program slots"))?;
            let id = ProgramId::from_parts(layer.ordinal, local);
            let Some(node) = node else {
                arena.current.nodes.push(None);
                continue;
            };
            if node.minimum < wire.floor || node.minimum > layer.ordinal {
                return Err(invalid("invalid program reachability summary"));
            }
            if node
                .prefix
                .is_some_and(|prefix| prefix == ProgramId::EMPTY || prefix >= id)
            {
                return Err(invalid("archived prompt prefix must precede its child"));
            }
            let prefix = arena.node(node.prefix.unwrap_or_default())?.clone();
            if node.minimum > prefix.min_reachable_layer {
                return Err(invalid("program reachability omits its prefix"));
            }
            let mut visible_bytes = 0_u64;
            let mut visible_groups = 0_u64;
            let mut opaque_transcript = false;
            let mut transcript_only = prefix.transcript_only;
            let mut has_wire = prefix.has_wire;
            let mut has_token_interior = prefix.has_token_interior;
            let mut has_trace = prefix.trace_block_size.is_some();
            let mut splices = prefix.splices;
            let mut dynamic = prefix.dynamic;
            for item in &node.items {
                match item {
                    PromptItem::Seg(view)
                    | PromptItem::TokenIds(view)
                    | PromptItem::Patched { wire: view, .. } => {
                        view.range()?;
                        visible_bytes = visible_bytes
                            .checked_add(view.len() as u64)
                            .ok_or_else(|| invalid("program byte count overflow"))?;
                        visible_groups = visible_groups
                            .checked_add(1)
                            .ok_or_else(|| invalid("program group count overflow"))?;
                        has_wire = true;
                        has_token_interior |= matches!(item, PromptItem::TokenIds(_));
                        if let PromptItem::Patched { holes, .. } = item {
                            validate_holes(view.len(), holes)?;
                        }
                    }
                    PromptItem::Transcript(handle) => {
                        if handle.layer() < node.minimum {
                            return Err(invalid("program summary omits typed content"));
                        }
                        opaque_transcript = true;
                        transcript_only = true;
                        has_wire = true;
                    }
                    PromptItem::TraceHashIds(handle) => {
                        if handle.layer() < node.minimum {
                            return Err(invalid("program summary omits trace content"));
                        }
                        transcript_only = true;
                        has_trace = true;
                    }
                    PromptItem::Splice(_) => has_wire = true,
                }
                if let PromptItem::Splice(key) | PromptItem::Patched { from: key, .. } = item {
                    splices = arena.splice_sets.insert(splices, *key)?;
                    dynamic = id;
                }
            }
            if has_trace && has_wire {
                return Err(invalid("trace identities cannot mix with wire messages"));
            }
            if has_trace != node.trace_block_size.is_some()
                || node.trace_block_size == Some(0)
                || prefix
                    .trace_block_size
                    .is_some_and(|size| Some(size) != node.trace_block_size)
            {
                return Err(invalid("inconsistent archived trace block size"));
            }
            if !opaque_transcript
                && (visible_bytes != node.own.bytes || visible_groups != node.own.messages)
            {
                return Err(invalid(
                    "archived program counts do not match its view lengths",
                ));
            }
            let start = u32::try_from(arena.current.items.len())
                .map_err(|_| invalid("too many program items"))?;
            let end = start
                .checked_add(
                    u32::try_from(node.items.len())
                        .map_err(|_| invalid("too many program items"))?,
                )
                .ok_or_else(|| invalid("too many program items"))?;
            let mut hasher = DefaultHasher::new();
            (node.prefix, &node.items, node.own).hash(&mut hasher);
            arena.current.index.push((hasher.finish(), local));
            arena.current.items.extend(node.items);
            arena.current.nodes.push(Some(ProgramNode {
                prefix: node.prefix,
                items: start..end,
                counts: prefix.counts.checked_add(node.own)?,
                own_counts: node.own,
                splices,
                dynamic,
                depth: prefix
                    .depth
                    .checked_add(1)
                    .ok_or_else(|| invalid("program depth overflow"))?,
                min_reachable_layer: node.minimum,
                transcript_only,
                trace_block_size: node.trace_block_size,
                has_wire,
                has_token_interior,
            }));
        }
        arena.current.index.sort_unstable();
        let index = std::mem::take(&mut arena.current.index);
        arena.current.publish_index(index);
        arena
            .layers
            .push(Arc::new(std::mem::take(&mut arena.current)));
        arena.splice_sets.seal();
    }
    arena.current.ordinal = wire.next_layer;
    arena.next_layer = wire.next_layer;
    arena.splice_sets.advance_layer(wire.next_layer)?;
    arena.refresh_maximum_depth();
    Ok(arena)
}

pub(super) fn remap_splices(
    arena: &ProgramArena,
    mut map: impl FnMut(SpliceKey) -> SegmentResult<SpliceKey>,
) -> SegmentResult<ProgramArena> {
    let mut data = wire(arena)?;
    for layer in &mut data.layers {
        for node in layer.nodes.iter_mut().flatten() {
            for item in &mut node.items {
                if let PromptItem::Splice(key) | PromptItem::Patched { from: key, .. } = item {
                    *key = map(*key)?;
                }
            }
        }
    }
    rebuild(data)
}

/// Place `arena`'s programs onto `target`, remapping every content reference
/// through `relocation`.
///
/// The source arena is deliberately not validated here. Placement rebuilds the
/// arena from its wire form and then validates the *rebuilt* arena against
/// `target`, which re-derives every own count, prefix count and reachability
/// minimum from the remapped items — the identical invariants an
/// `arena.validate(source)` pass proves, on the arena that is actually
/// published. Every content reference is additionally proved exact
/// (`source.bytes == target.bytes`, equal typed metadata, equal canonical id)
/// as it is remapped, and a view the relocation never imported fails there.
/// Validating the source first therefore re-proved the whole arena a second
/// time without covering a failure the pass below does not.
pub(super) fn relocate(
    arena: &ProgramArena,
    source: &dyn SegmentStore,
    target: &dyn SegmentStore,
    relocation: &StoreRelocation,
) -> SegmentResult<ProgramArena> {
    let mut data = wire(arena)?;
    let mut minima = HashMap::<ProgramId, u32>::new();
    for layer in &mut data.layers {
        for (local, node) in layer.nodes.iter_mut().enumerate() {
            let Some(node) = node else {
                continue;
            };
            let mut minimum = layer.ordinal;
            if let Some(prefix) = node.prefix {
                minimum = minimum.min(
                    *minima
                        .get(&prefix)
                        .ok_or_else(|| invalid("relocated prefix is absent"))?,
                );
            }
            for item in &mut node.items {
                match item {
                    PromptItem::Seg(view)
                    | PromptItem::TokenIds(view)
                    | PromptItem::Patched { wire: view, .. } => {
                        let mapped = relocation.view(*view)?;
                        if source.bytes(*view)? != target.bytes(mapped)? {
                            return Err(invalid("program placement changes exact bytes"));
                        }
                        minimum = minimum.min(target.view_layer(mapped)?);
                        *view = mapped;
                    }
                    PromptItem::Transcript(handle) | PromptItem::TraceHashIds(handle) => {
                        let mapped = relocation.handle(*handle)?;
                        if source.required_node(*handle)?.metadata
                            != target.required_node(mapped)?.metadata
                        {
                            return Err(invalid("program placement changes typed metadata"));
                        }
                        if source.canonical_id(*handle)? != target.canonical_id(mapped)? {
                            return Err(invalid("program placement changes semantic content"));
                        }
                        minimum = minimum.min(mapped.layer());
                        *handle = mapped;
                    }
                    PromptItem::Splice(_) => {}
                }
            }
            node.minimum = minimum;
            minima.insert(ProgramId::from_parts(layer.ordinal, local as u32), minimum);
        }
    }
    let remapped = rebuild(data)?;
    remapped.validate(target)?;
    Ok(remapped)
}

pub(super) fn closure(
    arena: &ProgramArena,
    roots: &[ProgramId],
) -> SegmentResult<(ProgramArena, HashMap<ProgramId, ProgramId>)> {
    let mut required = std::collections::BTreeSet::new();
    for root in roots {
        let mut next = (*root != ProgramId::EMPTY).then_some(*root);
        while let Some(id) = next {
            let node = arena.node(id)?;
            if !required.insert(id) {
                break;
            }
            next = node.prefix;
        }
    }
    // Preserve layer ownership while compacting local slots inside each required layer.
    let mut mapping = HashMap::new();
    let mut layers: Vec<LayerWire> = Vec::new();
    for id in required {
        if layers
            .last()
            .is_none_or(|layer| layer.ordinal != id.layer())
        {
            layers.push(LayerWire {
                ordinal: id.layer(),
                nodes: Vec::new(),
            });
        }
        let layer = layers
            .last_mut()
            .ok_or_else(|| invalid("missing closure layer"))?;
        let mapped = ProgramId::from_parts(
            id.layer(),
            u32::try_from(layer.nodes.len()).map_err(|_| invalid("too many closure programs"))?,
        );
        let node = arena.node(id)?;
        let prefix = node
            .prefix
            .map(|prefix| {
                mapping
                    .get(&prefix)
                    .copied()
                    .ok_or_else(|| invalid("closure omitted prefix"))
            })
            .transpose()?;
        layer.nodes.push(Some(NodeWire {
            prefix,
            items: arena.own_items(id)?.to_vec(),
            own: node.own_counts,
            minimum: node.min_reachable_layer,
            trace_block_size: node.trace_block_size,
        }));
        mapping.insert(id, mapped);
    }
    if roots.contains(&ProgramId::EMPTY) {
        mapping.insert(ProgramId::EMPTY, ProgramId::EMPTY);
    }
    let closure = rebuild(ArenaWire {
        version: 2,
        next_layer: arena
            .next_layer
            .max(arena.current.ordinal + u32::from(!arena.current.nodes.is_empty())),
        floor: arena.floor,
        layers,
    })?;
    Ok((closure, mapping))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::segment_store::LayeredSegmentBuilder;
    #[test]
    fn round_trip_rebuilds_prefixes_and_unique_splices_without_builder_indexes() {
        let mut store = LayeredSegmentBuilder::new();
        let handle = store.intern_raw(b"{}").unwrap();
        let view = ByteView::new(&store, handle).unwrap();
        let mut arena = ProgramBuilder::new();
        let root = arena
            .node(None, &[PromptItem::Seg(view)], 1, 0, &store)
            .unwrap();
        let leaf = arena
            .node(
                Some(root),
                &[PromptItem::Splice(SpliceKey(2))],
                0,
                0,
                &store,
            )
            .unwrap();
        let arena = arena.finish();
        let bytes = serde_json::to_vec(arena.as_ref()).unwrap();
        let restored: ProgramArena = serde_json::from_slice(&bytes).unwrap();
        restored.validate(&store).unwrap();
        assert_eq!(
            restored.node(leaf).unwrap().counts,
            arena.node(leaf).unwrap().counts
        );
        assert_eq!(
            restored.splice_keys(leaf).unwrap().collect::<Vec<_>>(),
            [SpliceKey(2)]
        );
        assert!(
            restored
                .memory_footprint()
                .components
                .iter()
                .all(|row| !row.name.starts_with("program.hash_cons"))
        );
        assert_eq!(serde_json::to_vec(&restored).unwrap(), bytes);
    }
    #[test]
    fn arena_equality_is_canonical_wire_structure() {
        let mut store = LayeredSegmentBuilder::new();
        let handle = store.intern_raw(b"{}").unwrap();
        let view = ByteView::new(&store, handle).unwrap();
        let mut builder = ProgramBuilder::new();
        let root = builder
            .node(None, &[PromptItem::Seg(view)], 1, 0, &store)
            .unwrap();
        builder
            .node(
                Some(root),
                &[PromptItem::Splice(SpliceKey(2))],
                0,
                0,
                &store,
            )
            .unwrap();
        let arena = builder.finish();
        // The archive round trip preserves identity exactly.
        let restored: ProgramArena =
            serde_json::from_slice(&serde_json::to_vec(arena.as_ref()).unwrap()).unwrap();
        assert_eq!(arena.as_ref(), &restored);
        // Different item content or derived counts are different programs.
        let mut changed = ProgramBuilder::new();
        changed
            .node(None, &[PromptItem::Seg(view)], 2, 0, &store)
            .unwrap();
        assert_ne!(arena.as_ref(), changed.finish().as_ref());
        let mut unrelated = ProgramBuilder::new();
        unrelated
            .node(None, &[PromptItem::Splice(SpliceKey(9))], 0, 0, &store)
            .unwrap();
        assert_ne!(arena.as_ref(), unrelated.finish().as_ref());
        // A raised eviction floor changes the accessible program set.
        let mut evicting = ProgramBuilder::over(arena.clone(), 1).unwrap();
        evicting.evict_below(1).unwrap();
        assert_ne!(arena.as_ref(), evicting.arena());
    }

    #[test]
    fn placement_closure_omits_other_traces_and_remaps_every_prefix() {
        let store = LayeredSegmentBuilder::new();
        let mut arena = ProgramBuilder::new();
        let unrelated = arena
            .node(None, &[PromptItem::Splice(SpliceKey(99))], 0, 0, &store)
            .unwrap();
        let root = arena
            .node(None, &[PromptItem::Splice(SpliceKey(2))], 0, 0, &store)
            .unwrap();
        let leaf = arena
            .node(
                Some(root),
                &[PromptItem::Splice(SpliceKey(3))],
                0,
                0,
                &store,
            )
            .unwrap();
        let arena = arena.finish();
        let (bounded, mapping) = arena.closure(&[leaf, leaf]).unwrap();
        assert_eq!(bounded.len(), 2);
        assert!(!mapping.contains_key(&unrelated));
        assert_eq!(
            bounded.node(mapping[&leaf]).unwrap().prefix,
            Some(mapping[&root])
        );
        assert_eq!(
            bounded
                .splice_keys(mapping[&leaf])
                .unwrap()
                .collect::<Vec<_>>(),
            [SpliceKey(2), SpliceKey(3)]
        );
        assert_eq!(arena.closure(&[]).unwrap().0.len(), 0);
    }
    #[test]
    fn archive_rejects_forward_or_cyclic_prefixes_and_unknown_fields() {
        let store = LayeredSegmentBuilder::new();
        let mut builder = ProgramBuilder::new();
        builder
            .node(None, &[PromptItem::Splice(SpliceKey(0))], 0, 0, &store)
            .unwrap();
        let arena = builder.finish();
        let valid = serde_json::to_value(arena.as_ref()).unwrap();
        for prefix in [0_u64, 1, u64::MAX] {
            let mut bad = valid.clone();
            bad["layers"][0]["nodes"][0]["prefix"] = prefix.into();
            assert!(serde_json::from_value::<ProgramArena>(bad).is_err());
        }
        let mut bad = valid.clone();
        bad["unknown"] = true.into();
        assert!(serde_json::from_value::<ProgramArena>(bad).is_err());
        let mut bad = valid;
        bad["version"] = 1.into();
        assert!(serde_json::from_value::<ProgramArena>(bad).is_err());
    }

    /// A restored arena must keep sharing programs against its published
    /// layers. The exact-miss pre-filter is rebuilt from the index on restore;
    /// a restored layer with an empty filter would answer every probe
    /// negatively and silently duplicate every program interned over it.
    #[test]
    fn restored_arena_still_shares_programs_against_its_layers() {
        let mut store = LayeredSegmentBuilder::new();
        let handle = store.intern_raw(b"{}").unwrap();
        let view = ByteView::new(&store, handle).unwrap();
        let mut arena = ProgramBuilder::new();
        let first = arena
            .node(None, &[PromptItem::Seg(view)], 1, 0, &store)
            .unwrap();
        let arena = arena.finish();
        let bytes = serde_json::to_vec(arena.as_ref()).unwrap();
        let restored: ProgramArena = serde_json::from_slice(&bytes).unwrap();

        let write_layer = restored.next_layer;
        let mut over = ProgramBuilder::over(Arc::new(restored), write_layer).unwrap();
        let again = over
            .node(None, &[PromptItem::Seg(view)], 1, 0, &store)
            .unwrap();
        assert_eq!(first, again);
    }

    /// The source-side validation pass that placement omits covers nothing
    /// its own rebuild does not: an arena whose recorded counts disagree with
    /// its items cannot even be wired back, so it never reaches placement.
    #[test]
    fn placement_rebuild_rejects_a_count_disagreement_before_any_validation() {
        let mut source = LayeredSegmentBuilder::new();
        let handle = source
            .intern_message("user", br#"{"role":"user","content":"x"}"#, [1_u32, 2])
            .unwrap();
        let view = ByteView::new(&source, handle).unwrap();
        let mut builder = ProgramBuilder::new();
        builder
            .node(None, &[PromptItem::Seg(view)], 0, 0, &source)
            .unwrap();
        let arena = builder.finish();

        let mut data = wire(arena.as_ref()).unwrap();
        data.layers[0].nodes[0].as_mut().unwrap().own.bytes = 999;
        let error = rebuild(data).expect_err("a disagreeing count must not rebuild");
        assert!(
            error
                .to_string()
                .contains("counts do not match its view lengths"),
            "{error}"
        );
    }

    /// Placement still proves the arena it publishes against the target store:
    /// a relocation that never imported the source's content is refused.
    #[test]
    fn placement_refuses_a_relocation_that_never_imported_the_content() {
        let mut source = LayeredSegmentBuilder::new();
        let handle = source
            .intern_message("user", br#"{"role":"user","content":"x"}"#, [1_u32, 2])
            .unwrap();
        let view = ByteView::new(&source, handle).unwrap();
        let mut builder = ProgramBuilder::new();
        builder
            .node(None, &[PromptItem::Seg(view)], 0, 0, &source)
            .unwrap();
        let arena = builder.finish();

        let mut target = LayeredSegmentBuilder::new();
        target.intern_raw(b"null").unwrap();
        let target = target.freeze().unwrap();
        assert!(
            arena
                .relocate(&source, &target, &StoreRelocation::new())
                .is_err(),
            "a relocation with no imported content must refuse placement"
        );
    }

    /// The positive path: a valid arena places onto the merged store and the
    /// published arena validates against it.
    #[test]
    fn placement_publishes_an_arena_that_validates_against_the_target() {
        let mut source = LayeredSegmentBuilder::new();
        let handle = source
            .intern_message("user", br#"{"role":"user","content":"x"}"#, [1_u32, 2])
            .unwrap();
        let view = ByteView::new(&source, handle).unwrap();
        let mut builder = ProgramBuilder::new();
        let id = builder
            .node(None, &[PromptItem::Seg(view)], 0, 0, &source)
            .unwrap();
        let arena = builder.finish();

        let mut target = LayeredSegmentBuilder::new();
        let mut relocation = StoreRelocation::new();
        relocation.import_all(&source, &mut target).unwrap();
        let target = target.freeze().unwrap();
        let placed = arena.relocate(&source, &target, &relocation).unwrap();
        placed.validate(&target).unwrap();
        assert_eq!(
            placed.node(id).unwrap().counts,
            arena.node(id).unwrap().counts
        );
    }
}
