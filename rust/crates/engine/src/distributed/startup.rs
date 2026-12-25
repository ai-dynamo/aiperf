// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Process-local startup diagnostics, never benchmark timing or wire state.

use std::fmt::Debug;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Default)]
pub(crate) struct ConnectionStartup {
    pub(crate) resolve_ns: Option<u64>,
    pub(crate) hello_ns: Option<u64>,
}

impl Debug for ConnectionStartup {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ConnectionStartup")
            .field("resolve_ns", &self.resolve_ns)
            .field("hello_ns", &self.hello_ns)
            .finish()
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct AdmissionStartup {
    pub(crate) metadata_ns: Option<u64>,
    pub(crate) challenge_ns: Option<u64>,
    pub(crate) admission_ns: Option<u64>,
    pub(crate) restore_ns: Option<u64>,
    /// Included in the enclosing metadata/challenge/admission durations, not additive.
    pub(crate) handler_wait_ns: Option<u64>,
    pub(crate) metadata_handler_wait_ns: Option<u64>,
    pub(crate) metadata_refresh_ns: Option<u64>,
    pub(crate) metadata_refresh_attempts: u64,
    pub(crate) challenge_handler_wait_ns: Option<u64>,
    pub(crate) challenge_refresh_ns: Option<u64>,
    pub(crate) challenge_refresh_attempts: u64,
    pub(crate) admission_handler_wait_ns: Option<u64>,
    pub(crate) admission_refresh_ns: Option<u64>,
    pub(crate) admission_refresh_attempts: u64,
    pub(crate) metadata_attempts: u64,
    pub(crate) challenge_attempts: u64,
    pub(crate) admission_attempts: u64,
}

#[derive(Debug, Default)]
pub(crate) struct WorkerStartup {
    pub(crate) connection: Option<ConnectionStartup>,
    pub(crate) admission: Option<AdmissionStartup>,
    pub(crate) registration_ns: Option<u64>,
    pub(crate) validation_and_source_ns: Option<u64>,
    pub(crate) preflight_ns: Option<u64>,
    pub(crate) start_wait_ns: Option<u64>,
    pub(crate) tokenizer_wait_ns: Option<u64>,
    pub(crate) tokenizer_bundles_ns: Option<u64>,
}

#[derive(Debug, Default)]
pub(crate) struct ControllerStartup {
    pub(crate) registered_wait_ns: Option<u64>,
    pub(crate) preflight_wait_ns: Option<u64>,
    pub(crate) tokenizer_publish_ns: Option<u64>,
    pub(crate) start_release_ns: Option<u64>,
}

/// Emits once on readiness, early return, or cancellation. Unfinished stages stay absent.
pub(crate) struct StartupCensus<T: Debug> {
    role: &'static str,
    worker_group_id: Option<u32>,
    started: Instant,
    stage: &'static str,
    is_ready: bool,
    pub(crate) timings: T,
}

impl<T: Debug> StartupCensus<T> {
    pub(crate) fn new(role: &'static str, worker_group_id: Option<u32>, timings: T) -> Self {
        Self {
            role,
            worker_group_id,
            started: Instant::now(),
            stage: "initializing",
            is_ready: false,
            timings,
        }
    }

    pub(crate) fn begin(&mut self, stage: &'static str) -> Instant {
        self.stage = stage;
        Instant::now()
    }

    pub(crate) fn ready(mut self) {
        self.is_ready = true;
    }
}

impl<T: Debug> Drop for StartupCensus<T> {
    fn drop(&mut self) {
        tracing::info!(
            role = self.role,
            worker_group_id = ?self.worker_group_id,
            process_id = std::process::id(),
            outcome = if self.is_ready { "ready" } else { "interrupted" },
            last_stage = self.stage,
            elapsed_ns = elapsed_ns(self.started),
            timings = ?self.timings,
            "distributed startup census"
        );
    }
}

pub(crate) fn elapsed_ns(started: Instant) -> u64 {
    duration_ns(started.elapsed())
}

fn duration_ns(duration: Duration) -> u64 {
    duration.as_nanos().min(u128::from(u64::MAX)) as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use tracing::span::{Attributes, Id, Record};
    use tracing::{Event, Metadata, Subscriber};

    #[derive(Clone, Default)]
    struct Events(Arc<Mutex<Vec<String>>>);

    struct Fields(String);

    impl tracing::field::Visit for Fields {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn Debug) {
            use std::fmt::Write;
            write!(&mut self.0, " {}={value:?}", field.name()).unwrap();
        }
    }

    impl Subscriber for Events {
        fn enabled(&self, _metadata: &Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _attributes: &Attributes<'_>) -> Id {
            Id::from_u64(1)
        }
        fn record(&self, _span: &Id, _values: &Record<'_>) {}
        fn record_follows_from(&self, _span: &Id, _follows: &Id) {}
        fn enter(&self, _span: &Id) {}
        fn exit(&self, _span: &Id) {}
        fn event(&self, event: &Event<'_>) {
            let mut fields = Fields(String::new());
            event.record(&mut fields);
            self.0.lock().unwrap().push(fields.0);
        }
    }

    #[test]
    fn ready_and_interrupted_startups_each_emit_one_bounded_record() {
        let events = Events::default();
        tracing::subscriber::with_default(events.clone(), || {
            let mut census = StartupCensus::new("worker_group", Some(7), WorkerStartup::default());
            census.begin("preflight");
            census.timings.registration_ns = Some(17);
            census.ready();
            {
                let mut census =
                    StartupCensus::new("worker_group", Some(8), WorkerStartup::default());
                census.begin("registration");
                census.timings.admission = Some(AdmissionStartup {
                    metadata_ns: Some(19),
                    metadata_attempts: 2,
                    admission_attempts: 1,
                    ..Default::default()
                });
            }
            let mut census = StartupCensus::new("controller", None, ControllerStartup::default());
            census.begin("all_registered");
        });
        let records = events.0.lock().unwrap();
        assert_eq!(records.len(), 3);
        assert!(records[0].contains("outcome=\"ready\""));
        assert!(records[0].contains("registration_ns: Some(17)"));
        assert!(records[0].contains("start_wait_ns: None"));
        assert!(records[1].contains("outcome=\"interrupted\""));
        assert!(records[1].contains("last_stage=\"registration\""));
        assert!(records[1].contains("metadata_ns: Some(19)"));
        assert!(records[1].contains("admission_ns: None"));
        assert!(records[2].contains("outcome=\"interrupted\""));
        assert!(records[2].contains("last_stage=\"all_registered\""));
        assert!(records[2].contains("registered_wait_ns: None"));
        assert!(records.iter().all(|record| record.len() < 2048));
    }

    #[test]
    fn duration_conversion_saturates_without_wrapping() {
        assert_eq!(duration_ns(Duration::from_nanos(23)), 23);
        assert_eq!(duration_ns(Duration::MAX), u64::MAX);
    }
}
