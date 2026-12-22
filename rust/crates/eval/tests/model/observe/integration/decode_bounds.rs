// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Decode-boundary contracts:
//!
//! - malformed-envelope errors are content-free: the `Display` names the
//!   error class, never the input text (a serde diagnostic can echo
//!   sensitive-looking input, e.g. a `/private/example/token=…` fragment);
//! - opaque identity strings (session ids, invocation ids, profile and task
//!   segments) enforce the documented [`MAX_ID_CHARS`] bound on decode — a
//!   10,000-char session id must fail closed instead of flowing into the
//!   projection.

use aiperf_eval::model::observe::authority::Authority;
use aiperf_eval::model::observe::bounds::MAX_ID_CHARS;
use aiperf_eval::model::observe::envelope::ObservationEnvelope;
use aiperf_eval::model::observe::error::ObserveError;
use aiperf_eval::model::observe::identity::{
    EntityId, EntityRevision, JournalPosition, ObservationEpoch, StreamSequence,
};
use aiperf_eval::model::observe::payload::ObservationPayload;
use aiperf_eval::model::observe::schema::OBSERVE_SCHEMA;

use crate::model_observe::harness::{repetition, trial};

/// A well-formed envelope over the given entity, ready to encode.
fn envelope_over(entity_id: EntityId) -> ObservationEnvelope {
    ObservationEnvelope {
        schema: OBSERVE_SCHEMA.to_owned(),
        run_id: "run-decode-bounds".to_owned(),
        observation_epoch: ObservationEpoch(0),
        stream_sequence: StreamSequence(0),
        entity_id,
        entity_revision: EntityRevision(0),
        authority: Authority::ProvisionalObservation,
        observed_at_ns: 0,
        producer: None,
        journal: None,
        payload: ObservationPayload::AdmissionPaused {
            is_paused: true,
            reason: None,
            generation: 0,
        },
    }
}

/// Malformed-value errors name the error class and never echo input text,
/// however sensitive-looking the bytes were.
#[test]
fn malformed_errors_never_echo_input_content() {
    // A data-class error: a string where the transport sequence belongs.
    // serde_json's diagnostic embeds the offending string verbatim.
    let mut value = serde_json::to_value(envelope_over(EntityId::Run)).expect("serializes");
    value["stream_sequence"] =
        serde_json::Value::String("/private/example/token=hunter2".to_owned());
    let body = serde_json::to_vec(&value).expect("serializes");
    let error = ObservationEnvelope::decode(&body).expect_err("fails closed");
    let shown = format!("{error}");
    assert!(
        matches!(error, ObserveError::Malformed(_)),
        "a type error is malformed input: {shown}"
    );
    assert!(
        !shown.contains("hunter2") && !shown.contains("/private/example"),
        "the malformed error must not echo input content: {shown}"
    );

    // Another typed field echoes just as readily: a string where the
    // receipt timestamp belongs.
    let mut value = serde_json::to_value(envelope_over(EntityId::Run)).expect("serializes");
    value["observed_at_ns"] = serde_json::Value::String("hunter2-token-fragment".to_owned());
    let body = serde_json::to_vec(&value).expect("serializes");
    let error = ObservationEnvelope::decode(&body).expect_err("fails closed");
    let shown = format!("{error}");
    assert!(
        !shown.contains("hunter2-token-fragment"),
        "the malformed error must not echo field content: {shown}"
    );

    // A syntax-class error over secret-looking bytes.
    let garbage = br#"{"schema":"/private/example/token=hunter2""#;
    let error = ObservationEnvelope::decode(garbage).expect_err("malformed");
    let shown = format!("{error}");
    assert!(matches!(error, ObserveError::Malformed(_)));
    assert!(
        !shown.contains("hunter2"),
        "the malformed error must not echo raw bytes: {shown}"
    );
}

/// A session id beyond the identity bound fails closed on decode; the same
/// bound covers invocation ids and the profile/task segments an entity
/// carries.
#[test]
fn opaque_identity_strings_obey_the_decode_bound() {
    let member = repetition("profile-a", "task-1", 0);
    let key = trial(&member, 0);
    let oversized = "s".repeat(10_000);

    let session = envelope_over(EntityId::Session {
        trial: key.clone(),
        session: oversized.clone(),
    });
    let encoded = session.encode().expect("encodes");
    assert!(
        matches!(
            ObservationEnvelope::decode(encoded.as_bytes()),
            Err(ObserveError::IdentityMismatch { .. })
        ),
        "a 10,000-char session id must fail the {MAX_ID_CHARS}-char bound"
    );

    let invocation = envelope_over(EntityId::ToolInvocation {
        trial: key.clone(),
        session: "session-1".to_owned(),
        invocation: oversized.clone(),
    });
    let encoded = invocation.encode().expect("encodes");
    assert!(matches!(
        ObservationEnvelope::decode(encoded.as_bytes()),
        Err(ObserveError::IdentityMismatch { .. })
    ));

    let profile = envelope_over(EntityId::Profile {
        endpoint_profile_id: oversized.clone(),
    });
    let encoded = profile.encode().expect("encodes");
    assert!(matches!(
        ObservationEnvelope::decode(encoded.as_bytes()),
        Err(ObserveError::IdentityMismatch { .. })
    ));

    // Control characters fail the same bounds.
    let control = envelope_over(EntityId::Session {
        trial: key.clone(),
        session: "session-\u{7}".to_owned(),
    });
    let encoded = control.encode().expect("encodes");
    assert!(matches!(
        ObservationEnvelope::decode(encoded.as_bytes()),
        Err(ObserveError::IdentityMismatch { .. })
    ));

    // The boundary itself is admissible: a 256-char session id decodes.
    let at_bound = envelope_over(EntityId::Session {
        trial: key,
        session: "s".repeat(MAX_ID_CHARS),
    });
    let encoded = at_bound.encode().expect("encodes");
    assert_eq!(
        ObservationEnvelope::decode(encoded.as_bytes()).expect("in bounds"),
        at_bound
    );
}

/// The projection's admission gate applies the same identity bounds to
/// envelopes constructed in process (bypassing wire decode).
#[test]
fn the_projection_enforces_identity_bounds_on_apply() {
    use crate::model_observe::harness::{TestClock, capabilities};
    use aiperf_eval::model::observe::identity::RunIdentity;
    use aiperf_eval::model::observe::reducer::Projector;

    let clock = TestClock::new(1_700_000_100_000_000_000);
    let mut projector = Projector::new(
        RunIdentity {
            run_id: "run-decode-bounds".to_owned(),
            deployment: None,
        },
        ObservationEpoch(0),
        capabilities(),
        clock,
    )
    .expect("valid identity");
    let member = repetition("profile-a", "task-1", 0);
    let key = trial(&member, 0);
    let mut seed = envelope_over(EntityId::Run);
    seed.authority = Authority::CommittedLifecycle;
    seed.payload = ObservationPayload::MembershipSeeded {
        repetitions: vec![member],
        concurrency: 1,
    };
    assert!(projector.apply(&seed).is_ok());

    // A provisional stage fact riding an oversized session id: without the
    // identity bound this applies cleanly (the session id is carried, never
    // inspected), so a refusal proves the bound fired.
    let oversized = ObservationEnvelope {
        payload: ObservationPayload::TrialStageChanged {
            stage: aiperf_eval::model::wire::trial::stage::TrialStage::Agent,
        },
        ..envelope_over(EntityId::Session {
            trial: key,
            session: "s".repeat(10_000),
        })
    };
    assert!(matches!(
        projector.apply(&oversized),
        Err(ObserveError::IdentityMismatch { .. })
    ));
}

/// A committed envelope's journal position still decodes beside the identity
/// bounds: the identity walk never disturbs the committed fields.
#[test]
fn committed_envelopes_with_journal_positions_decode_unchanged() {
    let member = repetition("profile-a", "task-1", 0);
    let key = trial(&member, 0);
    let mut envelope = envelope_over(EntityId::Trial { trial: key });
    envelope.authority = Authority::CommittedLifecycle;
    envelope.journal = Some(JournalPosition {
        generation: 2,
        seq: 41,
    });
    envelope.payload = ObservationPayload::TrialStarted { verify_only: true };
    let encoded = envelope.encode().expect("encodes");
    assert_eq!(
        ObservationEnvelope::decode(encoded.as_bytes()).expect("decodes"),
        envelope
    );
}
