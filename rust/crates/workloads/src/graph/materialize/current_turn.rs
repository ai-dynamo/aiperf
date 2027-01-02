// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Immutable current-message publication and source-bound prepared media ownership.

use std::cell::RefCell;
use std::fmt;
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::endpoints::models::{EndpointError, EndpointResult, Turn};
use aiperf_core::endpoints::registry::{GraphInputConsumption, PreparedEndpointTable};
use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint::Handle;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::segment_store::segment::{ContentKind, SegmentStore};
use bytes::Bytes;

use super::GraphRequestMaterializationError;

/// Actual prepared binding and presentation selecting one current-media projection.
#[derive(Clone)]
pub struct CurrentTurnMediaKey {
    /// Table identity prevents equal ordinals in different runtimes from aliasing.
    pub table: Rc<PreparedEndpointTable>,
    /// Actual selected endpoint, not the run default.
    pub endpoint: EndpointKey,
    /// Formatter-owned selection semantics.
    pub consumption: GraphInputConsumption,
    /// Actual firing phase, including trace-local warmup.
    pub phase: CreditPhase,
    /// Effective model used by the prepared request.
    pub model: String,
}

impl CurrentTurnMediaKey {
    fn matches(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.table, &other.table)
            && self.endpoint == other.endpoint
            && self.consumption == other.consumption
            && self.phase == other.phase
            && self.model == other.model
    }
}

struct PreparedMedia {
    key: CurrentTurnMediaKey,
    result: EndpointResult<Turn>,
}

/// Full effective identity of one compiled current-input body receipt.
///
/// Beyond the media-projection key (table, endpoint, consumption, phase,
/// model), the final body also depends on the firing's streaming selection and
/// on the node envelopes (tool, system, and extra-body) merged into the formatter
/// turn, so both are part of receipt identity. The frozen prompt presentation
/// cannot affect this body: receipts are only compiled and consulted where the
/// dispatch path formats the current-media projection directly.
#[derive(Clone)]
pub struct CurrentTurnBodyKey {
    /// Actual prepared binding, consumer, phase, and model.
    pub media: CurrentTurnMediaKey,
    /// Unary vs streaming selection of the firing.
    pub streaming: bool,
    /// Exact serialized envelope identity merged into the formatter turn, when
    /// the node carries prepared envelopes.
    pub envelopes: Option<Bytes>,
}

impl CurrentTurnBodyKey {
    fn matches(&self, other: &Self) -> bool {
        self.media.matches(&other.media)
            && self.streaming == other.streaming
            && self.envelopes == other.envelopes
    }
}

/// Immutable compiled current-input body with its cold observation.
///
/// The scalar is measured once from the exact retained wire of THIS body and
/// can never migrate onto another body: the receipt lives on the published
/// carrier and is keyed by the full effective identity.
#[derive(Clone)]
pub struct PreparedCurrentBody {
    /// The final body the same identity materializes at dispatch.
    pub body: Rc<aiperf_core::segment_store::body_plan::BodyPlan>,
    /// Cold measured duration of the body's retained WAV, or absent. Absent is
    /// cached: refires never re-observe or re-decode.
    pub audio_duration_s: Option<f64>,
}

struct PreparedBodyEntry {
    key: CurrentTurnBodyKey,
    /// `None` caches "unavailable": the endpoint declined, the observation
    /// failed, or formatting failed. Dispatch keeps ordinary formatting with
    /// absent metrics; the failure is never retried and never a new refusal.
    receipt: Option<PreparedCurrentBody>,
}

struct CurrentTurnSource {
    store: Arc<dyn SegmentStore>,
    handles: Vec<Handle>,
    wires: Vec<Bytes>,
    prepared: RefCell<Vec<PreparedMedia>>,
    prepared_bodies: RefCell<Vec<PreparedBodyEntry>>,
}

/// Exact authored current-message wires, independent of history and prompt variants.
///
/// An absent carrier means unknown provenance; an empty carrier is authoritative.
/// Clones retain both source bytes and runtime-prepared results across stage changes.
#[derive(Clone)]
pub struct CurrentTurnMessages(Rc<CurrentTurnSource>);

impl fmt::Debug for CurrentTurnMessages {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CurrentTurnMessages")
            .field("message_count", &self.0.wires.len())
            .finish_non_exhaustive()
    }
}

impl CurrentTurnMessages {
    pub(super) fn resolve(
        store: Arc<dyn SegmentStore>,
        handles: &[Handle],
    ) -> Result<Self, GraphRequestMaterializationError> {
        let wires = handles
            .iter()
            .map(|handle| {
                if store.required_node(*handle)?.kind() != ContentKind::Message {
                    return Err(GraphRequestMaterializationError(format!(
                        "current message handle {handle} must contain a compiled message"
                    )));
                }
                store.shared(store.view(*handle)?).map_err(Into::into)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self(Rc::new(CurrentTurnSource {
            store,
            handles: handles.to_vec(),
            wires,
            prepared: RefCell::new(Vec::new()),
            prepared_bodies: RefCell::new(Vec::new()),
        })))
    }

    /// Store identity and exact ordered handles, never a node-id or byte-length key.
    pub fn same_source(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0.store, &other.0.store) && self.0.handles == other.0.handles
    }

    /// Prepare once before publication. The runtime owns the conversion closure;
    /// this carrier only retains its media-only Turn or bounded deferred refusal.
    pub fn prepare_media(
        &self,
        key: CurrentTurnMediaKey,
        prepare: impl FnOnce(&[Bytes]) -> EndpointResult<Turn>,
    ) {
        if self
            .0
            .prepared
            .borrow()
            .iter()
            .any(|entry| entry.key.matches(&key))
        {
            return;
        }
        let result = prepare(&self.0.wires);
        self.0
            .prepared
            .borrow_mut()
            .push(PreparedMedia { key, result });
    }

    /// Read an already prepared projection. Dispatch never parses current messages.
    pub fn prepared_media(&self, key: &CurrentTurnMediaKey) -> EndpointResult<Turn> {
        self.0
            .prepared
            .borrow()
            .iter()
            .find(|entry| entry.key.matches(key))
            .map(|entry| entry.result.clone())
            .unwrap_or_else(|| {
                Err(EndpointError::InvalidRequest(
                    "graph current media was not prepared for the selected binding and phase"
                        .into(),
                ))
            })
    }

    /// Compile once before publication under the full effective identity. The
    /// runtime owns the compilation/measurement closure; this carrier retains
    /// its receipt or its unavailable outcome, and never re-runs either —
    /// including for absent observations.
    pub fn prepare_current_body(
        &self,
        key: CurrentTurnBodyKey,
        prepare: impl FnOnce() -> Option<PreparedCurrentBody>,
    ) {
        if self
            .0
            .prepared_bodies
            .borrow()
            .iter()
            .any(|entry| entry.key.matches(&key))
        {
            return;
        }
        let receipt = prepare();
        self.0
            .prepared_bodies
            .borrow_mut()
            .push(PreparedBodyEntry { key, receipt });
    }

    /// Read an already compiled current-input body receipt. `None` means no
    /// usable receipt (never prepared, declined, or unavailable): the caller
    /// keeps ordinary dispatch formatting with absent metrics.
    pub fn prepared_current_body(&self, key: &CurrentTurnBodyKey) -> Option<PreparedCurrentBody> {
        self.0
            .prepared_bodies
            .borrow()
            .iter()
            .find(|entry| entry.key.matches(key))
            .and_then(|entry| entry.receipt.clone())
    }

    /// Borrow exact held wires without materializing the inherited prompt.
    pub fn wires(&self) -> &[Bytes] {
        &self.0.wires
    }

    /// Account worker-local ownership without rewalking root-owned store bytes.
    pub fn record_worker_scope_memory(&self, tracker: &mut MemoryTracker) {
        if !tracker.enter_local(&self.0) {
            return;
        }
        tracker.inline_value("graph.current_turn.owner", self.0.as_ref());
        tracker.vector("graph.current_turn.handles", &self.0.handles);
        tracker.vector("graph.current_turn.wires", &self.0.wires);
        tracker.unknown("graph.current_turn.store_root_owned");
        match self.0.prepared.try_borrow() {
            Ok(entries) => {
                tracker.vector("graph.current_turn.prepared", &entries);
                for entry in entries.iter() {
                    tracker.string("graph.current_turn.model", &entry.key.model);
                    tracker.unknown("graph.current_turn.endpoint_table_runtime_owned");
                    match &entry.result {
                        Ok(turn) => {
                            for media in [&turn.texts, &turn.images, &turn.audios] {
                                tracker.vector("graph.current_turn.media", media);
                                for item in media {
                                    tracker.string("graph.current_turn.media.name", &item.name);
                                    tracker.vector(
                                        "graph.current_turn.media.contents",
                                        &item.contents,
                                    );
                                    for content in &item.contents {
                                        tracker.string("graph.current_turn.media.content", content);
                                    }
                                }
                            }
                        }
                        Err(
                            EndpointError::InvalidRequest(message)
                            | EndpointError::InvalidConfig(message)
                            | EndpointError::InvalidResponse(message)
                            | EndpointError::ObservedInvalidResponse { message, .. }
                            | EndpointError::Serialization(message),
                        ) => tracker.string("graph.current_turn.error", message),
                    }
                }
            }
            Err(_) => tracker.unknown("graph.current_turn.prepared_busy"),
        }
        match self.0.prepared_bodies.try_borrow() {
            Ok(entries) => {
                tracker.vector("graph.current_turn.prepared_bodies", &entries);
                for entry in entries.iter() {
                    tracker.string("graph.current_turn.body_key.model", &entry.key.media.model);
                    if let Some(envelopes) = &entry.key.envelopes {
                        tracker.shared_bytes("graph.current_turn.body_key.envelopes", envelopes);
                    }
                    match &entry.receipt {
                        Some(receipt) => {
                            // Shared bodies dedup across entries and censuses.
                            if tracker.enter_local(&receipt.body) {
                                tracker.inline_value(
                                    "graph.current_turn.body_receipt.owner",
                                    receipt.body.as_ref(),
                                );
                                receipt.body.record_memory(tracker);
                            }
                        }
                        None => tracker.unknown("graph.current_turn.body_unavailable"),
                    }
                }
            }
            Err(_) => tracker.unknown("graph.current_turn.prepared_bodies_busy"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::segment_store::LayeredSegmentBuilder;
    use std::cell::Cell;

    fn source(text: &str) -> CurrentTurnMessages {
        let mut store = LayeredSegmentBuilder::new();
        let raw = store
            .intern_raw(Bytes::from(format!(r#"[{{"content":"{text}"}}]"#)))
            .unwrap();
        let handles =
            aiperf_core::model::graph::segment::compile_message_array(&mut store, raw).unwrap();
        CurrentTurnMessages::resolve(Arc::new(store.freeze().unwrap()), &handles).unwrap()
    }

    #[test]
    fn current_media_cache_is_source_binding_consumer_phase_and_model_bound() {
        let source = source("A");
        let published = source.clone();
        let calls = Cell::new(0);
        let key = CurrentTurnMediaKey {
            table: Rc::new(PreparedEndpointTable::new()),
            endpoint: EndpointKey::from_index(0),
            consumption: GraphInputConsumption::FirstAudio,
            phase: CreditPhase::Profiling,
            model: "m".into(),
        };
        for _ in 0..3 {
            source.prepare_media(key.clone(), |_| {
                calls.set(calls.get() + 1);
                Ok(Turn::default())
            });
        }
        assert_eq!(calls.get(), 1);
        assert!(published.prepared_media(&key).is_ok());
        for changed in [
            CurrentTurnMediaKey {
                table: Rc::new(PreparedEndpointTable::new()),
                ..key.clone()
            },
            CurrentTurnMediaKey {
                endpoint: EndpointKey::from_index(1),
                ..key.clone()
            },
            CurrentTurnMediaKey {
                consumption: GraphInputConsumption::FirstImageAndText,
                ..key.clone()
            },
            CurrentTurnMediaKey {
                phase: CreditPhase::Warmup,
                ..key.clone()
            },
            CurrentTurnMediaKey {
                model: "other".into(),
                ..key.clone()
            },
        ] {
            assert!(published.prepared_media(&changed).is_err());
        }
        let replacement = self::source("B");
        assert!(!published.same_source(&replacement));
        assert!(replacement.prepared_media(&key).is_err());
        drop(source);
        assert!(published.prepared_media(&key).is_ok());
    }

    #[test]
    fn current_media_refusal_footprint_counts_retained_error_capacity_without_display_prefix() {
        use aiperf_core::host_probe::memory_footprint::MemoryBasis;

        let variants: [fn(String) -> EndpointError; 4] = [
            EndpointError::InvalidRequest,
            EndpointError::InvalidConfig,
            EndpointError::InvalidResponse,
            EndpointError::Serialization,
        ];
        for variant in variants {
            let source = source("refusal");
            let mut message = String::with_capacity(4096);
            message.push_str("bounded refusal");
            let length = message.len() as u64;
            let capacity = message.capacity() as u64;
            assert!(
                capacity > length + 64,
                "spare retained capacity must be observable"
            );
            source.prepare_media(
                CurrentTurnMediaKey {
                    table: Rc::new(PreparedEndpointTable::new()),
                    endpoint: EndpointKey::from_index(0),
                    consumption: GraphInputConsumption::FirstAudio,
                    phase: CreditPhase::Profiling,
                    model: "m".into(),
                },
                |_| Err(variant(message)),
            );
            let published = source.clone();
            let mut tracker = MemoryTracker::default();
            source.record_worker_scope_memory(&mut tracker);
            published.record_worker_scope_memory(&mut tracker);
            let footprint = tracker.finish();
            let row = footprint
                .components
                .iter()
                .find(|row| row.name == "graph.current_turn.error")
                .expect("retained cached refusal");
            assert_eq!(row.elements, length);
            assert_eq!(row.live_bytes, length);
            assert_eq!(row.capacity, capacity);
            assert_eq!(row.accounted_bytes, capacity);
            assert_eq!(row.basis, MemoryBasis::RequestedCapacity);
            assert!(!footprint.overflowed);
        }
    }

    #[test]
    fn current_media_preparation_retains_refusal_without_reexecuting_conversion() {
        let source = source("bad");
        let key = CurrentTurnMediaKey {
            table: Rc::new(PreparedEndpointTable::new()),
            endpoint: EndpointKey::from_index(0),
            consumption: GraphInputConsumption::FirstAudio,
            phase: CreditPhase::Profiling,
            model: "m".into(),
        };
        source.prepare_media(key.clone(), |_| {
            Err(EndpointError::InvalidRequest("bounded refusal".into()))
        });
        source.prepare_media(key.clone(), |_| {
            panic!("a cached refusal must not be retried")
        });
        assert_eq!(
            source.prepared_media(&key).unwrap_err(),
            EndpointError::InvalidRequest("bounded refusal".into())
        );
    }

    fn body_key(envelopes: Option<Bytes>) -> CurrentTurnBodyKey {
        CurrentTurnBodyKey {
            media: CurrentTurnMediaKey {
                table: Rc::new(PreparedEndpointTable::new()),
                endpoint: EndpointKey::from_index(0),
                consumption: GraphInputConsumption::FirstAudio,
                phase: CreditPhase::Profiling,
                model: "m".into(),
            },
            streaming: false,
            envelopes,
        }
    }

    fn receipt(duration: Option<f64>) -> PreparedCurrentBody {
        PreparedCurrentBody {
            body: Rc::new(aiperf_core::segment_store::body_plan::BodyPlan::Prebuilt(
                Bytes::from_static(b"{}"),
            )),
            audio_duration_s: duration,
        }
    }

    #[test]
    fn current_body_receipt_prepares_once_and_caches_unavailable() {
        let source = source("A");
        let key = body_key(None);
        let calls = Cell::new(0);
        for _ in 0..3 {
            source.prepare_current_body(key.clone(), || {
                calls.set(calls.get() + 1);
                Some(receipt(Some(0.01)))
            });
        }
        assert_eq!(calls.get(), 1, "compile/measure never repeats on refire");
        assert_eq!(
            source.prepared_current_body(&key).unwrap().audio_duration_s,
            Some(0.01)
        );
        // An unavailable outcome is cached too: no retried observation.
        let negative = body_key(Some(Bytes::from_static(b"extras")));
        for _ in 0..2 {
            source.prepare_current_body(negative.clone(), || {
                calls.set(calls.get() + 1);
                None
            });
        }
        assert_eq!(calls.get(), 2, "unavailable is cached, not retried");
        assert!(source.prepared_current_body(&negative).is_none());
    }

    #[test]
    fn current_body_receipt_identity_binds_full_formatter_context() {
        let source = source("A");
        let key = body_key(None);
        source.prepare_current_body(key.clone(), || Some(receipt(Some(0.01))));
        // Formatter-context identity variants: streaming selection and the
        // frozen envelope bytes.
        let mut variants = vec![
            CurrentTurnBodyKey {
                streaming: true,
                ..key.clone()
            },
            CurrentTurnBodyKey {
                envelopes: Some(Bytes::from_static(b"other-extras")),
                ..key.clone()
            },
        ];
        let mut media = key.media.clone();
        media.phase = CreditPhase::Warmup;
        variants.push(CurrentTurnBodyKey {
            media,
            ..key.clone()
        });
        let mut media = key.media.clone();
        media.model = "other".into();
        variants.push(CurrentTurnBodyKey {
            media,
            ..key.clone()
        });
        let mut media = key.media.clone();
        media.endpoint = EndpointKey::from_index(1);
        variants.push(CurrentTurnBodyKey {
            media,
            ..key.clone()
        });
        // Table identity is pointer identity: equal endpoint ordinals and
        // visible fields under a different table allocation must not alias.
        let mut media = key.media.clone();
        media.table = Rc::new(PreparedEndpointTable::new());
        variants.push(CurrentTurnBodyKey { media, ..key });
        for changed in variants {
            assert!(
                source.prepared_current_body(&changed).is_none(),
                "a different effective identity never reuses the receipt"
            );
        }
    }

    #[test]
    fn current_body_receipt_footprint_counts_shared_body_once_and_marks_unavailable() {
        let source = source("media");
        let shared = Rc::new(aiperf_core::segment_store::body_plan::BodyPlan::Prebuilt(
            Bytes::from_static(b"{\"file\":\"x\"}"),
        ));
        let key_a = body_key(None);
        let key_b = body_key(Some(Bytes::from_static(b"other-extras")));
        let key_none = body_key(Some(Bytes::from_static(b"negative-extras")));
        source.prepare_current_body(key_a, || {
            Some(PreparedCurrentBody {
                body: shared.clone(),
                audio_duration_s: Some(0.01),
            })
        });
        source.prepare_current_body(key_b, || {
            Some(PreparedCurrentBody {
                body: shared.clone(),
                audio_duration_s: None,
            })
        });
        source.prepare_current_body(key_none, || None);
        let published = source.clone();
        let mut tracker = MemoryTracker::default();
        source.record_worker_scope_memory(&mut tracker);
        published.record_worker_scope_memory(&mut tracker);
        let footprint = tracker.finish();
        // The shared Rc body is walked once across entries and censuses.
        let body_rows: Vec<_> = footprint
            .components
            .iter()
            .filter(|row| row.name == "body_plan.prebuilt")
            .collect();
        assert_eq!(body_rows.len(), 1, "shared receipt body has one row");
        assert_eq!(
            body_rows[0].live_bytes, 12,
            "shared receipt body is counted once, not per entry or census"
        );
        assert!(
            footprint
                .untracked_owners
                .iter()
                .any(|name| name == "graph.current_turn.body_unavailable"),
            "cached unavailable outcomes remain visible"
        );
        assert!(!footprint.overflowed);
    }

    #[test]
    fn current_body_receipt_survives_source_replacement_without_retargeting() {
        let source_a = source("A");
        let published_a = source_a.clone();
        let key = body_key(None);
        source_a.prepare_current_body(key.clone(), || Some(receipt(Some(0.01))));
        // Stage replacement publishes a new carrier for the same node id; the
        // old receipt stays bound to the old source and never retargets.
        let source_b = source("B");
        assert!(!published_a.same_source(&source_b));
        assert!(source_b.prepared_current_body(&key).is_none());
        source_b.prepare_current_body(key.clone(), || Some(receipt(Some(0.02))));
        drop(source_a);
        assert_eq!(
            published_a
                .prepared_current_body(&key)
                .unwrap()
                .audio_duration_s,
            Some(0.01)
        );
        assert_eq!(
            source_b
                .prepared_current_body(&key)
                .unwrap()
                .audio_duration_s,
            Some(0.02)
        );
    }
}
