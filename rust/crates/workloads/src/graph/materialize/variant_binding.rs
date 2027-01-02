// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Immutable occurrence-specific channel selection for normalized prompts.

use super::prompt_publication::PromptPublication;
use super::*;
use crate::graph::encoded_message_forms::{CanonicalMessages, EncodedMessageForms};

#[derive(Clone)]
pub(super) struct VariantBinding {
    pub occurrences: Rc<Vec<SpliceKey>>,
    pub marked: Option<(SpliceKey, Rc<MarkedChannel>)>,
    pub publication: Option<Rc<PromptPublication>>,
}

pub(super) struct MarkedChannel {
    wires: Vec<Bytes>,
}

impl MarkedChannel {
    pub fn new(canonical: &CanonicalMessages, marker: &str, role: &str) -> SegmentResult<Self> {
        Ok(Self {
            wires: canonical
                .marked_wires(marker, role)
                .map_err(|error| canonical_error(&error))?,
        })
    }

    pub fn record_owner(owner: &Rc<Self>, tracker: &mut MemoryTracker) {
        if tracker.enter_local(owner) {
            tracker.inline_value("graph.variant.marked_channel_owner", owner.as_ref());
            tracker.vector("graph.variant.marked_channel_slots", &owner.wires);
            for wire in &owner.wires {
                tracker.shared_bytes("graph.variant.marked_channel_bytes", wire);
            }
        }
    }
}

pub(super) fn canonical_error(
    error: &crate::graph::encoded_message_forms::CanonicalMessageError,
) -> SegmentError {
    SegmentError::Validation(format!("invalid graph prompt message wire: {error}"))
}

pub(super) fn channel_forms<'a>(
    inputs: &'a ChannelSnapshot,
    names: &[String],
    key: SpliceKey,
) -> SegmentResult<Option<&'a Arc<EncodedMessageForms>>> {
    let name = names
        .get(key.0 as usize)
        .ok_or_else(|| SegmentError::Validation("unknown graph prompt channel key".into()))?;
    match inputs.get(name).map(Rc::as_ref) {
        Some(ChanVal::EncodedMessages { wires, forms, .. }) => {
            if !forms.is_aligned(wires) {
                return Err(SegmentError::Validation(
                    "graph prompt message forms do not match captured wires".into(),
                ));
            }
            forms.canonical().map_err(canonical_error)?;
            Ok(Some(forms))
        }
        _ => Ok(None),
    }
}

impl VariantBinding {
    pub fn wires<'a>(
        &'a self,
        inputs: &'a ChannelSnapshot,
        names: &[String],
        occurrence: SpliceKey,
    ) -> &'a [Bytes] {
        if let Some((selected, marked)) = &self.marked
            && *selected == occurrence
        {
            return &marked.wires;
        }
        if let Some(publication) = &self.publication {
            return publication
                .canonical()
                .map_or(&[], |canonical| canonical.wires());
        }
        // Binding validated every referenced immutable channel before it was
        // installed. Counts, sizing and emission all read this same selection.
        self.occurrences
            .get(occurrence.0 as usize)
            .and_then(|key| names.get(key.0 as usize))
            .and_then(|name| inputs.get(name))
            .and_then(|value| match value.as_ref() {
                ChanVal::EncodedMessages { forms, .. } => forms.canonical().ok(),
                _ => None,
            })
            .map_or(&[], |canonical| canonical.wires())
    }

    pub fn record_memory(&self, tracker: &mut MemoryTracker) {
        record_occurrences(&self.occurrences, tracker);
        if let Some(publication) = &self.publication {
            PromptPublication::record_owner(publication, tracker);
        }
        if let Some((_, marked)) = &self.marked {
            MarkedChannel::record_owner(marked, tracker);
        }
    }
}

pub(super) fn record_occurrences(occurrences: &Rc<Vec<SpliceKey>>, tracker: &mut MemoryTracker) {
    if tracker.enter_local(occurrences) {
        tracker.inline_value("graph.variant.occurrence_owner", occurrences.as_ref());
        tracker.vector("graph.variant.occurrences", occurrences);
    }
}

pub(super) fn record_variant_catalog(catalog: &Rc<PromptCatalog>, tracker: &mut MemoryTracker) {
    if !tracker.enter_local(catalog) {
        return;
    }
    tracker.inline_value("graph.prompt.catalog_owner", catalog.as_ref());
    record_cursor(&catalog.cursor, tracker);
    if tracker.enter_shared(&catalog.programs) {
        tracker.inline_value("graph.variant.programs_owner", catalog.programs.as_ref());
        catalog.programs.record_memory(tracker);
    }
    if tracker.enter_shared(&catalog.store) {
        tracker.inline_value("graph.variant.store_owner", catalog.store.as_ref());
        catalog.store.record_store_memory(tracker);
    }
    // Both lowered catalogs own fresh stores and pins. Only the channel-name
    // table is borrowed from the root catalog.
    catalog.pin.record_memory(tracker);
    tracker.unknown("graph.variant.channel_names_root_owned");
}
