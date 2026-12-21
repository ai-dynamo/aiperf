// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Owner-local phase diagnostic observer tests.

use crate::timing::StopConfig;
use aiperf_core::clock::SimClock;

use super::*;

fn config() -> PhaseConfig {
    PhaseConfig::new("phase", PhaseKind::Profiling, StopConfig::default())
}

#[test]
fn phase_diagnostics_keep_shard_lifecycle_at_debug_and_forward_every_event() {
    use std::io::Write;
    use std::sync::{Arc, Mutex};
    use {
        crate::scheduled_phase::runtime::PhaseDiagnostics,
        crate::scheduled_phase::runtime::PhaseDiagnosticsObserver,
    };
    use {
        crate::timing::PhaseBranchStats, crate::timing::PhaseLifecycle,
        crate::timing::PhaseObserver, crate::timing::PhaseProgress, crate::timing::PhaseStats,
        crate::timing::RecordingPhaseObserver,
    };

    struct CaptureWriter(Arc<Mutex<Vec<u8>>>);
    impl Write for CaptureWriter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    for (diagnostics, expected_level) in [
        (PhaseDiagnostics::Aggregate, "INFO"),
        (PhaseDiagnostics::Shard, "DEBUG"),
    ] {
        let bytes = Arc::new(Mutex::new(Vec::new()));
        let writer_bytes = bytes.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::DEBUG)
            .without_time()
            .with_ansi(false)
            .with_writer(move || CaptureWriter(writer_bytes.clone()))
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            let config = config();
            let stats = PhaseStats::snapshot(
                &config,
                &PhaseLifecycle::new(Rc::new(SimClock::new()), &config),
                &PhaseProgress::new(config.stop),
            );
            let delegate = Rc::new(RecordingPhaseObserver::default());
            let observer = PhaseDiagnosticsObserver::new(delegate.clone(), diagnostics);
            let branches = Some(PhaseBranchStats {
                completed: 7,
                ..PhaseBranchStats::default()
            });
            observer.on_phase_start(&config, stats.clone());
            observer.on_progress(stats.clone());
            observer.on_sending_complete(stats.clone());
            observer.on_phase_complete(stats.clone(), branches.clone());
            observer.on_phases_complete(vec![stats.clone()]);
            assert_eq!(
                observer.announced.get(),
                diagnostics == PhaseDiagnostics::Aggregate
            );
            let events = delegate.events();
            assert_eq!(events.len(), 4);
            assert!(events.iter().all(|event| event.stats == stats));
            assert_eq!(events[3].branch_stats, branches);
            assert_eq!(delegate.completed_runs(), vec![vec![stats]]);
        });
        let output = String::from_utf8(bytes.lock().unwrap().clone()).unwrap();
        let lines: Vec<_> = output.lines().collect();
        // Aggregate execution starts once, including a configured warmup;
        // shard observers own neither system-level startup narrative.
        let startup_lines = 4 * usize::from(diagnostics == PhaseDiagnostics::Aggregate);
        assert_eq!(lines.len(), 6 + startup_lines, "{output}");
        for message in [
            "Native profiling execution started",
            "System state: ready -> profiling",
            "AIPerf System is PROFILING",
            "Waiting for native execution results",
        ] {
            assert_eq!(
                output.matches(message).count(),
                startup_lines / 4,
                "{output}"
            );
        }
        assert!(
            lines
                .iter()
                .all(|line| line.trim_start().starts_with(expected_level)),
            "{output}"
        );
        for message in [
            "Phase phase (profiling) started",
            "Phase phase (profiling) sending complete",
            "Phase phase (profiling) complete",
            "Sent 0 requests. Waiting for all to complete...",
            "All requests have completed, please wait for the results to be processed \
             (currently 0 of 0 records processed)...",
            "All credits completed",
        ] {
            assert_eq!(output.matches(message).count(), 1, "{output}");
        }
    }
}

#[test]
fn phase_diagnostics_banner_is_aggregate_only_and_starts_with_warmup() {
    use {
        crate::scheduled_phase::runtime::PhaseDiagnostics,
        crate::scheduled_phase::runtime::PhaseDiagnosticsObserver,
    };
    use {
        crate::timing::NoopPhaseObserver, crate::timing::PhaseLifecycle,
        crate::timing::PhaseObserver, crate::timing::PhaseProgress, crate::timing::PhaseStats,
    };
    for diagnostics in [PhaseDiagnostics::Aggregate, PhaseDiagnostics::Shard] {
        let observer = PhaseDiagnosticsObserver::new(Rc::new(NoopPhaseObserver), diagnostics);
        for kind in [
            PhaseKind::Warmup,
            PhaseKind::Profiling,
            PhaseKind::Profiling,
        ] {
            let config = PhaseConfig::new("phase", kind, StopConfig::default());
            let stats = PhaseStats::snapshot(
                &config,
                &PhaseLifecycle::new(Rc::new(SimClock::new()), &config),
                &PhaseProgress::new(config.stop),
            );
            observer.on_phase_start(&config, stats);
            assert_eq!(
                observer.announced.get(),
                diagnostics == PhaseDiagnostics::Aggregate
            );
        }
    }
}

fn diagnostic_stats(config: &PhaseConfig, sent: u64, completed: u64) -> crate::timing::PhaseStats {
    use crate::timing::{PhaseLifecycle, PhaseProgress, PhaseStats};
    let mut stats = PhaseStats::snapshot(
        config,
        &PhaseLifecycle::new(Rc::new(SimClock::new()), config),
        &PhaseProgress::new(config.stop),
    );
    stats.start_ns = Some(10);
    stats.sent_end_ns = Some(30);
    stats.requests_end_ns = Some(50);
    stats.requests_sent = sent;
    stats.requests_completed = completed;
    stats.requests_cancelled = sent - completed;
    stats.final_requests_sent = Some(sent);
    stats.final_requests_completed = Some(completed);
    stats.final_requests_cancelled = Some(sent - completed);
    stats
}

#[test]
fn shard_phase_diagnostics_observer_sends_only_edges_and_forwards_progress() {
    use {
        crate::scheduled_phase::runtime::ShardPhaseDiagnosticsEvent,
        crate::scheduled_phase::runtime::ShardPhaseDiagnosticsObserver,
    };
    use {crate::timing::PhaseObserver, crate::timing::RecordingPhaseObserver};
    let config = config();
    let stats = diagnostic_stats(&config, 4, 3);
    let delegate = Rc::new(RecordingPhaseObserver::default());
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let observer = ShardPhaseDiagnosticsObserver::new(7, tx, delegate.clone());
    observer.on_phase_start(&config, stats.clone());
    for _ in 0..100 {
        observer.on_progress(stats.clone());
    }
    observer.on_sending_complete(stats.clone());
    observer.on_phase_complete(stats.clone(), None);
    observer.on_phases_complete(vec![stats.clone()]);
    assert!(matches!(
        rx.try_recv().unwrap(),
        ShardPhaseDiagnosticsEvent::Start { shard_id: 7, .. }
    ));
    assert!(matches!(
        rx.try_recv().unwrap(),
        ShardPhaseDiagnosticsEvent::SendingComplete { shard_id: 7, .. }
    ));
    assert!(matches!(
        rx.try_recv().unwrap(),
        ShardPhaseDiagnosticsEvent::Complete { shard_id: 7, .. }
    ));
    assert!(rx.try_recv().is_err());
    assert_eq!(delegate.events().len(), 103);
    assert_eq!(delegate.completed_runs(), vec![vec![stats]]);
}
