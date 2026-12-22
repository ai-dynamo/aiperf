// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-handler progress state: kopf's `progression.State` /
//! `HandlerState` and the `SmartProgressStorage` persistence.
//!
//! Each handler's execution state (started/stopped/delayed timestamps,
//! retry counter, success/failure flags, message, sub-handler refs) is
//! persisted per cause under the `kopf.zalando.org/<handler-id>`
//! annotations — and read back from `status.kopf.progress` too, since
//! kopf's smart storage reads both (writing annotations only). The record
//! JSON keeps kopf's key order and omits unset fields.
//!
//! The state machine is what makes `kopf.TemporaryError(delay=...)` exact:
//! a failed handler is `delayed = now + delay` and stays asleep until the
//! clock passes it; `done` (all active handlers finished) purges the
//! records and stores the diff-base.

use std::collections::BTreeMap;
use std::time::Duration;

use serde_json::{Map, Value};

use crate::operator::engine::clock::ns_duration;
use crate::operator::engine::error::HandlerError;
use crate::operator::engine::essence;
use crate::operator::engine::handler::Reason;
use crate::operator::engine::json_paths;
use crate::operator::engine::patch::Patch;
use crate::operator::engine::timefmt;

/// The status stanza the smart storage reads back (`status.kopf.progress`).
const STATUS_PROGRESS_FIELD: &str = "status.kopf.progress";

/// One execution's outcome, as kopf's `execution.Outcome`.
#[derive(Clone, Debug)]
pub struct Outcome {
    /// Whether the handler finished (succeeded or permanently failed).
    pub final_: bool,
    /// The failure message, when the outcome carries an exception.
    pub exception: Option<String>,
    /// The requeue delay for a non-final outcome (`None` = immediately).
    pub delay: Option<Duration>,
    /// The handler's result (delivered into `status.<handler-id>`).
    pub result: Option<Value>,
    /// A failure to log even when `exception` is suppressed by
    /// `ErrorsMode::Ignored`; this never becomes progress state or an event.
    pub diagnostic: Option<String>,
}

/// kopf's `HandlerState` for one handler id.
#[derive(Clone, Debug)]
pub struct HandlerState {
    /// Whether the handler participates in the current cause's done/delays.
    pub active: bool,
    /// When the current attempt sequence started (UTC ns).
    pub started_utc_ns: i64,
    /// When it finished (UTC ns), if finished.
    pub stopped_utc_ns: Option<i64>,
    /// When a sleeping handler wakes (UTC ns).
    pub delayed_utc_ns: Option<i64>,
    /// The cause purpose (`create`/`update`/`delete`/`resume`).
    pub purpose: Option<String>,
    /// Attempts so far.
    pub retries: u64,
    /// Succeeded (final, no exception).
    pub success: bool,
    /// Failed permanently (final, with exception).
    pub failure: bool,
    /// The last exception's message.
    pub message: Option<String>,
    /// Sub-handler ids executed under this handler (sorted on storage).
    pub subrefs: Vec<String>,
    /// The record as read from storage, for change detection on store.
    origin: Option<Value>,
}

impl HandlerState {
    /// kopf's `from_scratch`: a fresh active state starting now.
    #[must_use]
    pub fn from_scratch(now_utc_ns: i64, purpose: Option<&str>) -> Self {
        Self {
            active: true,
            started_utc_ns: now_utc_ns,
            stopped_utc_ns: None,
            delayed_utc_ns: None,
            purpose: purpose.map(str::to_owned),
            retries: 0,
            success: false,
            failure: false,
            message: None,
            subrefs: Vec::new(),
            origin: None,
        }
    }

    /// kopf's `from_storage`: reconstruct from a stored record. A missing
    /// `started` means now; missing counters mean zero/false.
    #[must_use]
    pub fn from_storage(record: &Value, now_utc_ns: i64) -> Self {
        let parse_time = |key: &str| {
            record
                .get(key)
                .and_then(Value::as_str)
                .and_then(timefmt::parse_iso8601_lenient)
        };
        Self {
            active: false,
            started_utc_ns: parse_time("started").unwrap_or(now_utc_ns),
            stopped_utc_ns: parse_time("stopped"),
            delayed_utc_ns: parse_time("delayed"),
            purpose: record
                .get("purpose")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned),
            retries: record.get("retries").and_then(Value::as_u64).unwrap_or(0),
            success: record
                .get("success")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            failure: record
                .get("failure")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            message: record
                .get("message")
                .and_then(Value::as_str)
                .map(str::to_owned),
            subrefs: record
                .get("subrefs")
                .and_then(Value::as_array)
                .map(|refs| {
                    refs.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default(),
            origin: Some(record.clone()),
        }
    }

    /// Whether the handler finished (succeeded or failed).
    #[must_use]
    pub fn finished(&self) -> bool {
        self.success || self.failure
    }

    /// Whether the handler is sleeping until its `delayed` timestamp.
    #[must_use]
    pub fn sleeping(&self, now_utc_ns: i64) -> bool {
        !self.finished()
            && self
                .delayed_utc_ns
                .is_some_and(|delayed| delayed > now_utc_ns)
    }

    /// kopf's `awakened`: not finished and not sleeping.
    #[must_use]
    pub fn awakened(&self, now_utc_ns: i64) -> bool {
        !self.finished() && !self.sleeping(now_utc_ns)
    }

    /// How long the handler has been retrying.
    #[must_use]
    pub fn runtime(&self, now_utc_ns: i64) -> Duration {
        ns_duration(now_utc_ns.saturating_sub(self.started_utc_ns))
    }

    /// kopf's `with_purpose`.
    #[must_use]
    pub fn with_purpose(&self, purpose: Option<&str>) -> Self {
        let mut clone = self.clone();
        clone.purpose = purpose.map(str::to_owned);
        clone
    }

    /// kopf's `as_active`.
    #[must_use]
    pub fn as_active(&self) -> Self {
        let mut clone = self.clone();
        clone.active = true;
        clone
    }

    /// kopf's `with_outcome`: fold one execution outcome into the state.
    #[must_use]
    pub fn with_outcome(&self, outcome: &Outcome, now_utc_ns: i64) -> Self {
        let mut clone = self.clone();
        if outcome.final_ && clone.stopped_utc_ns.is_none() {
            clone.stopped_utc_ns = Some(now_utc_ns);
        }
        clone.delayed_utc_ns = outcome.delay.map(|delay| {
            now_utc_ns.saturating_add(crate::operator::engine::clock::duration_ns(delay))
        });
        clone.success = outcome.final_ && outcome.exception.is_none();
        clone.failure = outcome.final_ && outcome.exception.is_some();
        clone.retries = clone.retries.saturating_add(1);
        clone.message = outcome.exception.clone();
        clone
    }

    /// kopf's `for_storage`: the full record (unset fields omitted; key
    /// order preserved for byte parity with the Python writer).
    #[must_use]
    pub fn for_storage(&self) -> Value {
        let mut record = Map::new();
        record.insert(
            "started".to_owned(),
            Value::String(timefmt::format_iso8601_micros(self.started_utc_ns)),
        );
        if let Some(stopped) = self.stopped_utc_ns {
            record.insert(
                "stopped".to_owned(),
                Value::String(timefmt::format_iso8601_micros(stopped)),
            );
        }
        if let Some(delayed) = self.delayed_utc_ns {
            record.insert(
                "delayed".to_owned(),
                Value::String(timefmt::format_iso8601_micros(delayed)),
            );
        }
        if let Some(purpose) = &self.purpose {
            record.insert("purpose".to_owned(), Value::String(purpose.clone()));
        }
        record.insert("retries".to_owned(), Value::from(self.retries));
        record.insert("success".to_owned(), Value::from(self.success));
        record.insert("failure".to_owned(), Value::from(self.failure));
        if let Some(message) = &self.message {
            record.insert("message".to_owned(), Value::String(message.clone()));
        }
        if !self.subrefs.is_empty() {
            let mut refs = self.subrefs.clone();
            refs.sort();
            record.insert(
                "subrefs".to_owned(),
                Value::Array(refs.into_iter().map(Value::String).collect()),
            );
        }
        Value::Object(record)
    }
}

/// kopf's `progression.State`: all handler states of one resource for one
/// cause.
#[derive(Clone, Debug, Default)]
pub struct State {
    states: BTreeMap<String, HandlerState>,
    purpose: Option<String>,
}

impl State {
    /// kopf's `from_scratch`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// kopf's `from_storage`: load every registered handler's record from
    /// the body (annotations first, then the `status.kopf.progress` stanza).
    #[must_use]
    pub fn from_storage(body: &Value, handler_ids: &[String], now_utc_ns: i64) -> Self {
        let mut states = BTreeMap::new();
        for id in handler_ids {
            if let Some(record) = fetch_record(body, id) {
                states.insert(id.clone(), HandlerState::from_storage(&record, now_utc_ns));
            }
        }
        Self {
            states,
            purpose: None,
        }
    }

    /// kopf's `with_purpose`: set the cause purpose and re-purpose the
    /// current cause's handlers.
    #[must_use]
    pub fn with_purpose(&self, purpose: Option<&str>, handler_ids: &[String]) -> Self {
        let mut clone = self.clone();
        clone.purpose = purpose.map(str::to_owned);
        for id in handler_ids {
            if let Some(state) = clone.states.get_mut(id) {
                state.purpose = clone.purpose.clone();
            }
        }
        clone
    }

    /// kopf's `with_handlers`: add fresh states for new handlers and mark
    /// carried-over states active.
    #[must_use]
    pub fn with_handlers(&self, handler_ids: &[String], now_utc_ns: i64) -> Self {
        let mut clone = self.clone();
        for id in handler_ids {
            clone
                .states
                .entry(id.clone())
                .and_modify(|state| state.active = true)
                .or_insert_with(|| {
                    HandlerState::from_scratch(now_utc_ns, clone.purpose.as_deref())
                });
        }
        clone
    }

    /// kopf's `with_outcomes`.
    #[must_use]
    pub fn with_outcomes(&self, outcomes: &BTreeMap<String, Outcome>, now_utc_ns: i64) -> Self {
        let mut clone = self.clone();
        for (id, outcome) in outcomes {
            if let Some(state) = clone.states.get_mut(id) {
                *state = state.with_outcome(outcome, now_utc_ns);
            }
        }
        clone
    }

    /// kopf's `done`: every active handler finished (vacuously true with
    /// none).
    #[must_use]
    pub fn done(&self) -> bool {
        self.states
            .values()
            .filter(|state| state.active)
            .all(HandlerState::finished)
    }

    /// kopf's `delays`: per active unfinished handler, the remaining sleep
    /// (0 for a handler runnable now).
    #[must_use]
    pub fn delays(&self, now_utc_ns: i64) -> Vec<Duration> {
        self.states
            .values()
            .filter(|state| state.active && !state.finished())
            .map(|state| {
                state
                    .delayed_utc_ns
                    .map(|delayed| ns_duration(delayed.saturating_sub(now_utc_ns)))
                    .unwrap_or(Duration::ZERO)
            })
            .collect()
    }

    /// The state's single delay (kopf's `state.delay`): the minimum.
    #[must_use]
    pub fn delay(&self, now_utc_ns: i64) -> Option<Duration> {
        self.delays(now_utc_ns).into_iter().min()
    }

    /// The state of one handler (for `awakened` checks and cause kwargs).
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&HandlerState> {
        self.states.get(id)
    }

    /// kopf's `extras`: counters of handler states carried from OTHER
    /// purposes (superseded causes), for the engine's log line.
    #[must_use]
    pub fn extras(&self) -> BTreeMap<String, (u64, u64, u64)> {
        let mut extras: BTreeMap<String, (u64, u64, u64)> = BTreeMap::new();
        for state in self.states.values() {
            let Some(purpose) = &state.purpose else {
                continue;
            };
            if Some(purpose) == self.purpose.as_ref() {
                continue;
            }
            let entry = extras.entry(purpose.clone()).or_default();
            if state.success {
                entry.0 += 1;
            }
            if state.failure {
                entry.1 += 1;
            }
            if !state.finished() {
                entry.2 += 1;
            }
        }
        extras
    }

    /// kopf's `counts`: success/failure/running over the current purpose
    /// (and purpose-less legacy states).
    #[must_use]
    pub fn counts(&self) -> (u64, u64, u64) {
        let mut counts = (0, 0, 0);
        for state in self.states.values() {
            let in_purpose =
                self.purpose.is_none() || state.purpose.is_none() || state.purpose == self.purpose;
            if !in_purpose {
                continue;
            }
            if state.success {
                counts.0 += 1;
            }
            if state.failure {
                counts.1 += 1;
            }
            if !state.finished() {
                counts.2 += 1;
            }
        }
        counts
    }

    /// kopf's `store`: write every CHANGED record to the annotations.
    pub fn store(&self, body: &Value, patch: &mut Patch) {
        for (id, state) in &self.states {
            let record = state.for_storage();
            let changed = state.origin.as_ref() != Some(&record);
            if changed {
                store_record(patch, body, id, &record);
            }
        }
    }

    /// kopf's `purge`: remove the records of all owned handlers, their
    /// subrefs, and any in-state-but-unowned records (e.g. superseded
    /// handlers from a previous registration shape).
    pub fn purge(&self, body: &Value, patch: &mut Patch, owned_handler_ids: &[String]) {
        let mut keys: Vec<String> = owned_handler_ids.to_vec();
        for (id, state) in &self.states {
            if !owned_handler_ids.contains(id) {
                keys.push(id.clone());
            }
            keys.extend(state.subrefs.iter().cloned());
        }
        for id in keys {
            purge_record(patch, body, &id);
        }
    }
}

/// The storage keys for one handler id (kopf's V2 + V1 forms).
fn record_keys(body: &Value, id: &str) -> Vec<String> {
    essence::make_storage_keys(id, body)
}

/// kopf's `SmartProgressStorage.fetch`: annotations (V2 then V1), then the
/// `status.kopf.progress` stanza.
fn fetch_record(body: &Value, id: &str) -> Option<Value> {
    for key in record_keys(body, id) {
        if let Some(encoded) = json_paths::resolve(
            body,
            &json_paths::path_of(&["metadata", "annotations", &key]),
        )
        .and_then(Value::as_str)
            && let Ok(decoded) = serde_json::from_str::<Value>(encoded)
            && !decoded.is_null()
        {
            return Some(decoded);
        }
    }
    json_paths::resolve(
        body,
        &json_paths::path_of(&["status", "kopf", "progress", id]),
    )
    .cloned()
}

/// kopf's `AnnotationsProgressStorage.store`: compact JSON under every
/// storage key.
fn store_record(patch: &mut Patch, _body: &Value, id: &str, record: &Value) {
    // Compact JSON, and no trailing newline on progress records (only the
    // diff-base annotation has one).
    let encoded = record.to_string();
    for key in record_keys_from_patch(id) {
        patch.set_annotation(&key, Value::String(encoded.clone()));
    }
}

/// The storage keys when no body is at hand (patch-side writes): kopf
/// derives the same keys from the patch's target body; the `-ofDRS` marking
/// only applies to ReplicaSets-of-Deployments, which carry no AIPerf
/// handlers, so the unmarked keys are the complete set here.
fn record_keys_from_patch(id: &str) -> Vec<String> {
    essence::make_storage_keys(id, &Value::Object(Map::new()))
}

/// kopf's `purge` for one handler id: delete the annotation(s) present in
/// the body; if absent from the body but present in the patch, drop the
/// pending write. Also clear a status-stanza record (the no-write status
/// storage still purges).
fn purge_record(patch: &mut Patch, body: &Value, id: &str) {
    for key in record_keys(body, id) {
        let in_body = json_paths::resolve(
            body,
            &json_paths::path_of(&["metadata", "annotations", &key]),
        )
        .is_some();
        if in_body {
            patch.set_annotation(&key, Value::Null);
        } else {
            json_paths::remove(
                &mut patch.overlay,
                &json_paths::path_of(&["metadata", "annotations", &key]),
            );
        }
    }
    let status_path = json_paths::parse_field(STATUS_PROGRESS_FIELD);
    let mut record_path = status_path.clone();
    record_path.push(id.to_owned());
    if json_paths::resolve(body, &record_path).is_some() {
        json_paths::ensure(&mut patch.overlay, &record_path, Value::Null);
    }
}

/// kopf's `deliver_results`: a handler's non-`None` result lands in
/// `status.<handler-id>`; mappings merge key-by-key, other values replace.
pub fn deliver_results(outcomes: &BTreeMap<String, Outcome>, patch: &mut Patch) {
    for (id, outcome) in outcomes {
        let Some(result) = &outcome.result else {
            continue;
        };
        if outcome.exception.is_some() {
            continue;
        }
        let status_path = vec!["status".to_owned(), id.clone()];
        match result {
            Value::Object(map) => {
                for (key, value) in map {
                    let mut path = status_path.clone();
                    path.push(key.clone());
                    json_paths::ensure(&mut patch.overlay, &path, value.clone());
                }
            }
            other => {
                json_paths::ensure(&mut patch.overlay, &status_path, other.clone());
            }
        }
    }
}

/// kopf's `execute_handler_once` outcome computation: classify the result
/// of one invocation against the handler's retry policy.
#[must_use]
pub fn outcome_of(
    result: Result<Option<Value>, HandlerError>,
    state: &HandlerState,
    retries_limit: Option<u64>,
    timeout: Option<Duration>,
    backoff: Duration,
    errors: crate::operator::engine::registry::ErrorsMode,
    now_utc_ns: i64,
) -> Outcome {
    let runtime = state.runtime(now_utc_ns);
    let exceeds_timeout = |extra: Option<Duration>| {
        timeout.is_some_and(|t| runtime.saturating_add(extra.unwrap_or_default()) >= t)
    };
    let exceeds_retries = |retries: u64| retries_limit.is_some_and(|limit| retries >= limit);
    match result {
        Ok(result) => Outcome {
            final_: true,
            exception: None,
            delay: None,
            result,
            diagnostic: None,
        },
        Err(HandlerError::Temporary { message, delay }) => {
            if exceeds_timeout(delay) {
                Outcome {
                    final_: true,
                    exception: Some(format!("failed temporarily but will time out: {message}")),
                    delay: None,
                    result: None,
                    diagnostic: None,
                }
            } else if exceeds_retries(state.retries.saturating_add(1)) {
                Outcome {
                    final_: true,
                    exception: Some(format!(
                        "failed temporarily but will exceed the retries: {message}"
                    )),
                    delay: None,
                    result: None,
                    diagnostic: None,
                }
            } else {
                Outcome {
                    final_: false,
                    exception: Some(message),
                    // kopf honors an explicit `delay=None` as an immediate
                    // requeue; the 60 s default applies at raise time, not
                    // here.
                    delay,
                    result: None,
                    diagnostic: None,
                }
            }
        }
        Err(HandlerError::Permanent { message }) => Outcome {
            final_: true,
            exception: Some(message),
            delay: None,
            result: None,
            diagnostic: None,
        },
        Err(HandlerError::Unexpected { message }) => match errors {
            crate::operator::engine::registry::ErrorsMode::Ignored => Outcome {
                final_: true,
                exception: None,
                delay: None,
                result: None,
                diagnostic: Some(message),
            },
            crate::operator::engine::registry::ErrorsMode::Permanent => Outcome {
                final_: true,
                exception: Some(message),
                delay: None,
                result: None,
                diagnostic: None,
            },
            crate::operator::engine::registry::ErrorsMode::Temporary => {
                if exceeds_timeout(Some(backoff))
                    || exceeds_retries(state.retries.saturating_add(1))
                {
                    Outcome {
                        final_: true,
                        exception: Some(message),
                        delay: None,
                        result: None,
                        diagnostic: None,
                    }
                } else {
                    Outcome {
                        final_: false,
                        exception: Some(message),
                        delay: Some(backoff),
                        result: None,
                        diagnostic: None,
                    }
                }
            }
        },
    }
}

/// The purpose string for a cause reason.
#[must_use]
pub fn purpose_of(reason: Reason) -> Option<&'static str> {
    reason.as_purpose()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const T0: i64 = 1_793_018_096_000_000_000;

    #[test]
    fn temporary_error_delays_until_the_exact_timestamp() {
        let state = HandlerState::from_scratch(T0, Some("update"));
        let outcome = outcome_of(
            Err(HandlerError::temporary(
                "not ready",
                Duration::from_secs(30),
            )),
            &state,
            None,
            None,
            Duration::from_secs(60),
            crate::operator::engine::registry::ErrorsMode::Temporary,
            T0,
        );
        assert!(!outcome.final_);
        let state = state.with_outcome(&outcome, T0);
        assert!(!state.awakened(T0));
        assert!(state.sleeping(T0 + 29_000_000_000));
        assert!(state.awakened(T0 + 30_000_000_000));
        assert_eq!(state.retries, 1);
    }

    #[test]
    fn record_round_trips_through_the_annotation() {
        let state = HandlerState {
            active: true,
            started_utc_ns: T0,
            stopped_utc_ns: None,
            delayed_utc_ns: Some(T0 + 30_000_000_000),
            purpose: Some("update".to_owned()),
            retries: 2,
            success: false,
            failure: false,
            message: Some("not ready".to_owned()),
            subrefs: Vec::new(),
            origin: None,
        };
        let record = state.for_storage();
        assert_eq!(
            record,
            json!({
                "started": "2026-10-26T12:34:56.000000+00:00",
                "delayed": "2026-10-26T12:35:26.000000+00:00",
                "purpose": "update",
                "retries": 2,
                "success": false,
                "failure": false,
                "message": "not ready",
            })
        );
        let loaded = HandlerState::from_storage(&record, T0);
        assert_eq!(loaded.started_utc_ns, T0);
        assert_eq!(loaded.delayed_utc_ns, Some(T0 + 30_000_000_000));
        assert_eq!(loaded.retries, 2);
        assert_eq!(loaded.purpose.as_deref(), Some("update"));
    }

    #[test]
    fn store_writes_changed_records_and_purge_removes_them() {
        let mut patch = Patch::new();
        let body = json!({"metadata": {"name": "x", "namespace": "n"}});
        let mut state = State::new().with_purpose(Some("create"), &[]);
        state = state.with_handlers(&["on_create".to_owned()], T0);
        state.store(&body, &mut patch);
        let key = essence::make_storage_keys("on_create", &body);
        let written = patch.overlay.pointer(&format!(
            "/metadata/annotations/{}",
            key[0].replace('/', "~1")
        ));
        assert!(
            written
                .and_then(Value::as_str)
                .is_some_and(|s| s.contains("\"retries\":0"))
        );

        // Purge removes an annotation present in the body.
        let mut body_with = body.clone();
        json_paths::ensure(
            &mut body_with,
            &json_paths::path_of(&["metadata", "annotations", &key[0]]),
            Value::String("{}".to_owned()),
        );
        let mut patch = Patch::new();
        state.purge(&body_with, &mut patch, &["on_create".to_owned()]);
        let removed = patch.overlay.pointer(&format!(
            "/metadata/annotations/{}",
            key[0].replace('/', "~1")
        ));
        assert_eq!(removed, Some(&Value::Null));
    }

    #[test]
    fn fetch_falls_back_to_the_status_stanza() {
        let body = json!({
            "metadata": {"name": "x"},
            "status": {"kopf": {"progress": {"on_create": {"started": "2026-10-26T12:34:56+00:00", "retries": 3}}}},
        });
        let state = State::from_storage(&body, &["on_create".to_owned()], T0);
        let record = state.get("on_create").expect("record from status stanza");
        assert_eq!(record.retries, 3);
    }

    #[test]
    fn done_is_vacuously_true_and_delays_take_the_minimum() {
        let state = State::new();
        assert!(state.done());
        let mut state = state.with_purpose(Some("update"), &[]);
        state = state.with_handlers(&["a".to_owned(), "b".to_owned()], T0);
        let outcomes = BTreeMap::from([
            (
                "a".to_owned(),
                Outcome {
                    final_: false,
                    exception: Some("x".to_owned()),
                    delay: Some(Duration::from_secs(5)),
                    result: None,
                    diagnostic: None,
                },
            ),
            (
                "b".to_owned(),
                Outcome {
                    final_: false,
                    exception: Some("y".to_owned()),
                    delay: Some(Duration::from_secs(30)),
                    result: None,
                    diagnostic: None,
                },
            ),
        ]);
        let state = state.with_outcomes(&outcomes, T0);
        assert!(!state.done());
        assert_eq!(state.delay(T0), Some(Duration::from_secs(5)));
    }
}
