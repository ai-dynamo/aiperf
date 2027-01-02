// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The observation envelope: every streamed fact's versioned wrapper.
//!
//! The envelope separates transport order (`stream_sequence`), durable order
//! (`journal`), and observer receipt time (`observed_at_ns`) from producer
//! timing. Decoding is bounded and fails closed on schema mismatch.

use serde::{Deserialize, Serialize};

use crate::model::observe::authority::Authority;
use crate::model::observe::bounds;
use crate::model::observe::error::ObserveError;
use crate::model::observe::identity::{
    EntityId, EntityRevision, JournalPosition, ObservationEpoch, StreamSequence,
};
use crate::model::observe::payload::ObservationPayload;
use crate::model::observe::schema::OBSERVE_SCHEMA;

/// Producer-side timing of the observed fact, distinct from the observer's
/// receipt time. Monotonic durations are never subtracted across clocks and
/// never advertised as wall time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProducerTiming {
    /// Producer wall-clock start of the observed span, when the producer owns
    /// one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wall_started_at_ns: Option<i64>,
    /// Producer monotonic duration of the observed span, when measured.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub monotonic_duration_ns: Option<u64>,
}

/// One observation. `kind` arrives with the flattened payload; every other
/// field is fixed. Within one `(run_id, observation_epoch)` the reducer
/// dedupes idempotently per fact dimension, and the two orderings never
/// cross-compare: committed lifecycle facts order by their durable journal
/// position `(generation, seq)`, while provisional facts order per fact
/// dimension by `entity_revision` (newer replaces older, equal is a
/// duplicate, older is stale). A terminal update replaces a running entity
/// without duplicating the row.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ObservationEnvelope {
    /// Always [`OBSERVE_SCHEMA`]; anything else fails closed on decode.
    pub schema: String,
    /// The run this observation belongs to. Cross-run merges are refused.
    pub run_id: String,
    /// The producer's observation epoch.
    pub observation_epoch: ObservationEpoch,
    /// Transport order within the epoch, assigned by the sink.
    pub stream_sequence: StreamSequence,
    /// The entity this observation describes.
    pub entity_id: EntityId,
    /// The entity's revision; terminal updates replace running ones.
    pub entity_revision: EntityRevision,
    /// Which fact class this observation is.
    pub authority: Authority,
    /// Observer receipt wall time, from the producer edge's injected clock.
    pub observed_at_ns: i64,
    /// Producer-side timing, when the producer owns it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub producer: Option<ProducerTiming>,
    /// The durable journal position behind a committed observation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub journal: Option<JournalPosition>,
    /// The typed payload; its `kind` tag flattens to the envelope's top level.
    #[serde(flatten)]
    pub payload: ObservationPayload,
}

/// An observation before the sink stamps its transport sequence.
#[derive(Clone, Debug, PartialEq)]
pub struct EnvelopeDraft {
    /// The run this observation belongs to.
    pub run_id: String,
    /// The producer's observation epoch.
    pub observation_epoch: ObservationEpoch,
    /// The entity this observation describes.
    pub entity_id: EntityId,
    /// The entity's revision.
    pub entity_revision: EntityRevision,
    /// Which fact class this observation is.
    pub authority: Authority,
    /// Observer receipt wall time, from the producer edge's injected clock.
    pub observed_at_ns: i64,
    /// Producer-side timing, when the producer owns it.
    pub producer: Option<ProducerTiming>,
    /// The durable journal position behind a committed observation.
    pub journal: Option<JournalPosition>,
    /// The typed payload.
    pub payload: ObservationPayload,
}

impl EnvelopeDraft {
    /// Stamps `sequence`, completing the envelope.
    pub fn into_envelope(self, sequence: StreamSequence) -> ObservationEnvelope {
        ObservationEnvelope {
            schema: OBSERVE_SCHEMA.to_owned(),
            run_id: self.run_id,
            observation_epoch: self.observation_epoch,
            stream_sequence: sequence,
            entity_id: self.entity_id,
            entity_revision: self.entity_revision,
            authority: self.authority,
            observed_at_ns: self.observed_at_ns,
            producer: self.producer,
            journal: self.journal,
            payload: self.payload,
        }
    }
}

impl ObservationEnvelope {
    /// Bounded, fail-closed decode of one event frame.
    ///
    /// # Errors
    ///
    /// - [`ObserveError::Oversize`] when the frame exceeds
    ///   [`bounds::MAX_EVENT_FRAME_BYTES`];
    /// - [`ObserveError::Malformed`] when the bytes are not a well-formed
    ///   envelope;
    /// - [`ObserveError::SchemaMismatch`] when the declared schema is not
    ///   [`OBSERVE_SCHEMA`] (unknown versions are never partially read);
    /// - [`ObserveError::IdentityMismatch`] when an opaque identity string
    ///   (run id, session id, invocation id, profile or task segment) fails
    ///   its documented bound.
    pub fn decode(bytes: &[u8]) -> Result<Self, ObserveError> {
        if bytes.len() > bounds::MAX_EVENT_FRAME_BYTES {
            return Err(ObserveError::Oversize {
                what: "event frame",
                limit: bounds::MAX_EVENT_FRAME_BYTES,
                actual: bytes.len(),
            });
        }
        let envelope: Self =
            serde_json::from_slice(bytes).map_err(|error| ObserveError::Malformed(error.into()))?;
        if envelope.schema != OBSERVE_SCHEMA {
            return Err(ObserveError::SchemaMismatch {
                expected: OBSERVE_SCHEMA,
                found: ObserveError::bounded_found(&envelope.schema),
            });
        }
        crate::model::observe::identity::validate_run_id(&envelope.run_id)?;
        crate::model::observe::identity::validate_entity_id(&envelope.entity_id)?;
        Ok(envelope)
    }

    /// Serializes the envelope, refusing frames over the documented bound.
    ///
    /// # Errors
    ///
    /// [`ObserveError::Malformed`] on a serialization failure and
    /// [`ObserveError::Oversize`] when the encoded frame exceeds
    /// [`bounds::MAX_EVENT_FRAME_BYTES`].
    pub fn encode(&self) -> Result<String, ObserveError> {
        let encoded =
            serde_json::to_string(self).map_err(|error| ObserveError::Malformed(error.into()))?;
        if encoded.len() > bounds::MAX_EVENT_FRAME_BYTES {
            return Err(ObserveError::Oversize {
                what: "event frame",
                limit: bounds::MAX_EVENT_FRAME_BYTES,
                actual: encoded.len(),
            });
        }
        Ok(encoded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::observe::authority::Authority;
    use crate::model::observe::identity::EntityId;
    use crate::model::observe::payload::ObservationPayload;

    fn draft() -> EnvelopeDraft {
        EnvelopeDraft {
            run_id: "run-1".to_owned(),
            observation_epoch: ObservationEpoch(0),
            entity_id: EntityId::Run,
            entity_revision: EntityRevision(0),
            authority: Authority::CommittedLifecycle,
            observed_at_ns: 42,
            producer: None,
            journal: None,
            payload: ObservationPayload::GenerationClosed { complete: true },
        }
    }

    #[test]
    fn envelopes_round_trip_with_a_top_level_kind() {
        let envelope = draft().into_envelope(StreamSequence(7));
        let encoded = envelope.encode().expect("encodes");
        let value: serde_json::Value = serde_json::from_str(&encoded).expect("valid json");
        assert_eq!(value["schema"], OBSERVE_SCHEMA);
        assert_eq!(value["kind"], "generation_closed");
        assert_eq!(value["stream_sequence"], 7);
        let decoded = ObservationEnvelope::decode(encoded.as_bytes()).expect("decodes");
        assert_eq!(decoded, envelope);
    }

    #[test]
    fn decode_fails_closed_on_unknown_schema() {
        let mut envelope = draft().into_envelope(StreamSequence(0));
        envelope.schema = "aiperf.eval.observe/99".to_owned();
        let encoded = serde_json::to_string(&envelope).expect("encodes");
        let Err(ObserveError::SchemaMismatch { found, .. }) =
            ObservationEnvelope::decode(encoded.as_bytes())
        else {
            panic!("unknown schema must fail closed");
        };
        assert_eq!(found, "aiperf.eval.observe/99");
    }

    #[test]
    fn decode_refuses_oversize_frames() {
        let bytes = vec![b' '; bounds::MAX_EVENT_FRAME_BYTES + 1];
        let Err(ObserveError::Oversize { what, .. }) = ObservationEnvelope::decode(&bytes) else {
            panic!("oversize frame must be refused");
        };
        assert_eq!(what, "event frame");
    }
}
