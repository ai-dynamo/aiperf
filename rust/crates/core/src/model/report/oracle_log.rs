// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed log events for the Python oracle's console log lines.
//!
//! Every native log line that reproduces an oracle line is one named type in
//! this module: its fields carry the values the oracle interpolates, its
//! [`Display`] renders the oracle's message text
//! byte-for-byte (Python spellings included), and [`OracleLogEvent::level`]
//! names the oracle's level. Emitters construct the event and hand it to
//! [`oracle_log!`](crate::oracle_log!), the single mapping onto `tracing`.
//! The CLI's oracle line formatter renders the result.
//!
//! The events are grouped by the oracle subsystem that logs them:
//! [`system`] (controller and CLI runner), [`phase`] (timing manager and
//! phase lifecycle), [`records`] (records manager, metrics, and exporters),
//! [`telemetry`] (server metrics, GPU telemetry, live streaming), [`dataset`]
//! (dataset manager), and [`tokenizer`] (tokenizer validation).
//!
//! A native-only line that must sit beside an oracle line without changing it
//! is also a named type here, documented as such and never presented as oracle
//! text. [`dataset::DatasetLoadedNanos`] is the one such companion: the
//! oracle-compatible `{:.2} seconds` load line quantises to 10 ms, so the exact
//! nanosecond duration is published on a second line.

use std::fmt::Display;

pub mod dataset;
pub mod phase;
pub mod records;
pub mod system;
pub mod telemetry;
pub mod tokenizer;

/// The `tracing` field that raises an INFO event to the oracle's `NOTICE`
/// level (between INFO and WARNING), which `tracing` lacks. The
/// [`oracle_log!`](crate::oracle_log!) macro sets it for
/// [`OracleLevel::Notice`]; the CLI's line formatter reads it.
pub const NOTICE_FIELD: &str = "notice";

/// The `tracing` field declaring an event's payload already sanitised, so the
/// CLI's line formatter must not redact it a second time. Set only by AIPerf's
/// own emitters; never rendered.
pub const ALREADY_REDACTED_FIELD: &str = "already_redacted";

/// The `tracing` field carrying an event's
/// [`OracleLogEvent::bootstrap_logger`]; empty when the oracle logs the line
/// only after its logging handoff. The CLI's line formatters never print it.
pub const BOOTSTRAP_LOGGER_FIELD: &str = "bootstrap_logger";

/// Python logger names of the oracle lines logged before its controller's
/// logging handoff (see [`OracleLogEvent::bootstrap_logger`]).
pub mod python_logger {
    /// The oracle's `AIPerfLogger(__name__)`.
    pub const SINGLE_RUN: &str = "aiperf.cli_runner._single_run";
    /// The oracle's `AIPerfLogger(__name__)`, which the
    /// tokenizer display and validator helpers log through.
    pub const RESOLVERS: &str = "aiperf.config.resolution.resolvers";
    /// The oracle's `AIPerfLogger("aiperf")`.
    pub const CLI_UTILS: &str = "aiperf";
    /// The oracle system controller's module logger before its logging handoff.
    pub const SYSTEM_CONTROLLER: &str = "aiperf.controller.system_controller";
}

/// The oracle's log level for an event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OracleLevel {
    /// `DEBUG`.
    Debug,
    /// `INFO`.
    Info,
    /// `NOTICE`: INFO raised by the [`NOTICE_FIELD`] field.
    Notice,
    /// `WARNING`.
    Warning,
    /// `ERROR`.
    Error,
}

/// One oracle log line: its level and (through `Display`) its message text.
pub trait OracleLogEvent: Display {
    /// The level the oracle logs this line at.
    fn level(&self) -> OracleLevel;

    /// The oracle's Python logger name when it logs this line before its
    /// system controller's logging handoff (`setup_child_process_logging`),
    /// while the oracle's `logging.basicConfig` stderr
    /// handler still echoes every record; `None` for lines logged after it.
    fn bootstrap_logger(&self) -> Option<&'static str> {
        None
    }
}

/// Implement [`OracleLogEvent`] for event types at a fixed level;
/// `$level @ $logger => ...` also names the Python logger of a line the
/// oracle logs before its logging handoff.
macro_rules! oracle_level {
    ($level:ident: $($event:ty),+ $(,)?) => {
        $(
            impl $crate::model::report::oracle_log::OracleLogEvent for $event {
                fn level(&self) -> $crate::model::report::oracle_log::OracleLevel {
                    $crate::model::report::oracle_log::OracleLevel::$level
                }
            }
        )+
    };
    ($level:ident @ $logger:expr => $($event:ty),+ $(,)?) => {
        $(
            impl $crate::model::report::oracle_log::OracleLogEvent for $event {
                fn level(&self) -> $crate::model::report::oracle_log::OracleLevel {
                    $crate::model::report::oracle_log::OracleLevel::$level
                }

                fn bootstrap_logger(&self) -> Option<&'static str> {
                    Some($logger)
                }
            }
        )+
    };
}
pub(crate) use oracle_level;

/// Emit an [`OracleLogEvent`] through `tracing` at its oracle level.
///
/// A macro rather than a function so the event keeps the emitting call
/// site's `file:line` and module target, which the oracle line format
/// prints. `NOTICE` maps to INFO with the [`NOTICE_FIELD`] set.
///
/// `oracle_log!(event, demoted = expr)` logs at DEBUG instead when `expr` is
/// true: a shard of a sharded run demotes the lines its aggregate owns.
///
/// Every event carries the [`BOOTSTRAP_LOGGER_FIELD`] (empty unless the
/// oracle logs the line before its logging handoff).
#[macro_export]
macro_rules! oracle_log {
    ($event:expr) => {
        $crate::oracle_log!($event, demoted = false)
    };
    ($event:expr, demoted = $demoted:expr) => {{
        let event = $event;
        let bootstrap_logger =
            $crate::model::report::oracle_log::OracleLogEvent::bootstrap_logger(&event)
                .unwrap_or_default();
        let level = if $demoted {
            $crate::model::report::oracle_log::OracleLevel::Debug
        } else {
            $crate::model::report::oracle_log::OracleLogEvent::level(&event)
        };
        match level {
            $crate::model::report::oracle_log::OracleLevel::Debug => {
                ::tracing::debug!(bootstrap_logger, "{}", event)
            }
            $crate::model::report::oracle_log::OracleLevel::Info => {
                ::tracing::info!(bootstrap_logger, "{}", event)
            }
            $crate::model::report::oracle_log::OracleLevel::Notice => {
                ::tracing::info!(notice = true, bootstrap_logger, "{}", event)
            }
            $crate::model::report::oracle_log::OracleLevel::Warning => {
                ::tracing::warn!(bootstrap_logger, "{}", event)
            }
            $crate::model::report::oracle_log::OracleLevel::Error => {
                ::tracing::error!(bootstrap_logger, "{}", event)
            }
        }
    }};
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use tracing::field::{Field, Visit};
    use tracing::{Event, Level, Subscriber};
    use tracing_subscriber::Layer;
    use tracing_subscriber::layer::{Context, SubscriberExt as _};

    use super::system::{SystemProfiling, SystemStarting};
    use super::{NOTICE_FIELD, OracleLevel, OracleLogEvent};

    /// Captured `(level, notice, message, line)` per event.
    type Captured = Arc<Mutex<Vec<(Level, bool, String, Option<u32>)>>>;

    struct Capture(Captured);

    #[derive(Default)]
    struct Fields {
        notice: bool,
        message: String,
    }

    impl Visit for Fields {
        fn record_bool(&mut self, field: &Field, value: bool) {
            if field.name() == NOTICE_FIELD {
                self.notice = value;
            }
        }

        fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
            if field.name() == "message" {
                self.message = format!("{value:?}");
            }
        }
    }

    impl<S: Subscriber> Layer<S> for Capture {
        fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
            let mut fields = Fields::default();
            event.record(&mut fields);
            self.0.lock().unwrap_or_else(|e| e.into_inner()).push((
                *event.metadata().level(),
                fields.notice,
                fields.message,
                event.metadata().line(),
            ));
        }
    }

    struct Notice;

    impl std::fmt::Display for Notice {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a notice")
        }
    }

    impl OracleLogEvent for Notice {
        fn level(&self) -> OracleLevel {
            OracleLevel::Notice
        }
    }

    #[test]
    fn bootstrap_events_name_the_oracle_python_logger() {
        use super::python_logger;
        use super::tokenizer::{HfOfflineCacheWarmingSkipped, TokenizersValidated};
        use crate::model::report::oracle_log::system::OslWithoutIgnoreEos;
        assert_eq!(
            SystemStarting.bootstrap_logger(),
            Some(python_logger::SINGLE_RUN)
        );
        assert_eq!(
            OslWithoutIgnoreEos.bootstrap_logger(),
            Some(python_logger::CLI_UTILS)
        );
        assert_eq!(
            super::system::EndConversationOnTruncationEnabled {
                source: "explicitly set".to_owned(),
            }
            .bootstrap_logger(),
            Some(python_logger::SYSTEM_CONTROLLER)
        );
        assert_eq!(
            super::system::IgnoreEosWithEndConversationOnTruncation.bootstrap_logger(),
            Some(python_logger::SYSTEM_CONTROLLER)
        );
        assert_eq!(
            HfOfflineCacheWarmingSkipped.bootstrap_logger(),
            Some(python_logger::RESOLVERS)
        );
        let validated = TokenizersValidated {
            total: 1,
            resolved: 0,
            elapsed_s: Some(0.0),
        };
        assert_eq!(validated.bootstrap_logger(), Some(python_logger::RESOLVERS));
        assert_eq!(SystemProfiling.bootstrap_logger(), None);
    }

    /// The macro records the logger under [`BOOTSTRAP_LOGGER_FIELD`].
    #[test]
    fn oracle_log_records_the_bootstrap_logger_field() {
        #[derive(Default)]
        struct Logger(Vec<String>);
        impl Visit for Logger {
            fn record_str(&mut self, field: &Field, value: &str) {
                if field.name() == super::BOOTSTRAP_LOGGER_FIELD {
                    self.0.push(value.to_owned());
                }
            }
            fn record_debug(&mut self, _field: &Field, _value: &dyn std::fmt::Debug) {}
        }
        struct LoggerCapture(Arc<Mutex<Vec<String>>>);
        impl<S: Subscriber> Layer<S> for LoggerCapture {
            fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
                let mut logger = Logger::default();
                event.record(&mut logger);
                self.0
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend(logger.0);
            }
        }
        let captured = Arc::new(Mutex::new(Vec::new()));
        let subscriber = tracing_subscriber::registry().with(LoggerCapture(captured.clone()));
        tracing::subscriber::with_default(subscriber, || {
            crate::oracle_log!(SystemStarting);
            crate::oracle_log!(SystemProfiling);
        });
        let captured = captured.lock().unwrap_or_else(|e| e.into_inner()).clone();
        assert_eq!(
            captured,
            vec![super::python_logger::SINGLE_RUN.to_owned(), String::new()]
        );
    }

    #[test]
    fn oracle_log_maps_levels_notice_and_demotion_at_the_call_site() {
        let captured = Captured::default();
        let subscriber = tracing_subscriber::registry().with(Capture(captured.clone()));
        let first_line = line!() + 2;
        tracing::subscriber::with_default(subscriber, || {
            crate::oracle_log!(SystemStarting);
            crate::oracle_log!(Notice);
            crate::oracle_log!(Notice, demoted = true);
            crate::oracle_log!(SystemProfiling, demoted = false);
        });
        let events = captured.lock().unwrap_or_else(|e| e.into_inner()).clone();
        assert_eq!(
            events,
            vec![
                (
                    Level::INFO,
                    false,
                    "Starting AIPerf System".to_owned(),
                    Some(first_line)
                ),
                (
                    Level::INFO,
                    true,
                    "a notice".to_owned(),
                    Some(first_line + 1)
                ),
                (
                    Level::DEBUG,
                    false,
                    "a notice".to_owned(),
                    Some(first_line + 2)
                ),
                (
                    Level::INFO,
                    false,
                    "AIPerf System is PROFILING".to_owned(),
                    Some(first_line + 3)
                ),
            ]
        );
    }
}
