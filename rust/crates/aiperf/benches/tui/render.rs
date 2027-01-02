// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dashboard frame-render cost: full `Shell` pages drawn through the
//! runtime's draw path (sync-marked, diffed `terminal.draw`) into a sink
//! instead of a TTY.
//!
//! The render thread draws unconditionally at the oracle's 10 FPS cadence
//! (100 ms budget per frame), so these numbers are the per-frame CPU ceiling
//! of any dashboard session: run page idle and live, sweep page (fixed and
//! 400-cell stress plans), adaptive page, each run-page panel maximized, and
//! the producer->renderer inbox burst. Idle-frame write volume is asserted
//! deterministically in the crate's terminal tests; this bench records the
//! time side.
//!
//! Run with: `cargo bench -p aiperf --bench tui_render`

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::io;
use std::time::Duration;

use aiperf::tui::adaptive::model::{ControllerPhase, MeasurementWindow, SlaObservation, Verdict};
use aiperf::tui::model::{
    GpuBlock, GpuMetricRow, LogRecord, MetricRow, PhaseKind, PhaseStats, WorkerRow, WorkerStatus,
};
use aiperf::tui::panels::PanelId;
use aiperf::tui::panels::logs::MAX_LOG_LINES;
use aiperf::tui::shell::{PageId, Shell};
use aiperf::tui::sweep::model::{
    CellPlan, CellReport, CellStat, RunOutcome, RunReport, RunStart, SweepEvent, SweepOrder,
    SweepPlan,
};
use aiperf::tui::terminal::inbox::Inbox;
use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use crossterm::terminal::{BeginSynchronizedUpdate, EndSynchronizedUpdate};
use crossterm::{execute, queue};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::Rect;
use ratatui::{Terminal, TerminalOptions, Viewport};

const NOW_NS: i64 = 1_760_000_000_000_000_000;

type Term = Terminal<CrosstermBackend<io::Sink>>;

fn fixed_terminal(area: Rect) -> Term {
    Terminal::with_options(
        CrosstermBackend::new(io::sink()),
        TerminalOptions {
            viewport: Viewport::Fixed(area),
        },
    )
    .expect("fixed-viewport terminal")
}

fn metric_rows(n: usize, tick: u64) -> Vec<MetricRow> {
    let tags = [
        ("time_to_first_token", "TTFT (ms)", 100),
        ("inter_token_latency", "ITL (ms)", 200),
        ("request_latency", "Latency (ms)", 300),
        ("output_token_throughput", "Throughput (tokens/sec)", 400),
        ("requests_per_second", "Req/sec", 500),
        ("time_to_second_token", "TTST (ms)", 600),
        ("request_throughput", "Req Throughput (req/sec)", 700),
        ("output_token_count", "Output Tokens", 800),
        ("input_sequence_length", "ISL (tokens)", 900),
        ("output_sequence_length", "OSL (tokens)", 1000),
    ];
    (0..n)
        .map(|i| {
            let (tag, label, order) = tags[i % tags.len()];
            let base = 10.0 + i as f64 + tick as f64 * 0.01;
            MetricRow {
                tag: format!("{tag}_{i}"),
                label: label.to_owned(),
                display_order: Some(order + i as i64),
                values: [
                    Some(base),
                    Some(base * 0.5),
                    Some(base * 2.0),
                    Some(base * 1.9),
                    Some(base * 1.5),
                    Some(base * 0.9),
                    Some(base * 0.2),
                ],
            }
        })
        .collect()
}

fn worker_rows(n: usize) -> Vec<WorkerRow> {
    (0..n)
        .map(|i| WorkerRow {
            worker_id: format!("worker-{i:03}"),
            status: WorkerStatus::ALL[i % WorkerStatus::ALL.len()],
            in_flight: (i * 7 % 64) as u64,
            completed: (i * 1000) as u64,
            failed: (i % 3) as u64,
            cpu_percent: Some(20.0 + (i % 70) as f64),
            memory_bytes: Some(1_000_000_000 + i as u64 * 10_000_000),
            read_bytes: Some(5_000_000 + i as u64 * 1000),
            write_bytes: Some(6_000_000 + i as u64 * 1000),
        })
        .collect()
}

/// One status per worker, as the real producer sends (`dashboard_view.rs`).
fn worker_summary(rows: &[WorkerRow]) -> Vec<WorkerStatus> {
    rows.iter().map(|row| row.status).collect()
}

fn gpu_blocks(n: usize) -> Vec<GpuBlock> {
    (0..n)
        .map(|i| GpuBlock {
            key: format!("localhost:940{i}|gpu-uuid-{i}"),
            endpoint: format!("localhost:940{i}"),
            gpu_index: i as u32,
            model: "NVIDIA H100 80GB HBM3".to_owned(),
            rows: (0..10)
                .map(|r| GpuMetricRow {
                    tag: format!("metric_{r}"),
                    label: format!("Metric {r} (unit)"),
                    values: [
                        Some(50.0 + r as f64),
                        Some(40.0),
                        Some(30.0),
                        Some(90.0),
                        Some(88.0),
                        Some(70.0),
                        Some(55.0),
                        Some(5.0),
                    ],
                })
                .collect(),
        })
        .collect()
}

fn log_record(i: u64) -> LogRecord {
    LogRecord {
        timestamp: "12:34:56.789".to_owned(),
        level: ["INFO", "WARNING", "ERROR", "DEBUG"][(i % 4) as usize].to_owned(),
        message: format!(
            "Processed request batch {i} with {} tokens in {} ms across workers",
            1000 + i,
            20 + i % 50
        ),
        filename: Some("worker.rs".to_owned()),
        lineno: Some(100 + (i % 400) as u32),
    }
}

fn phase_stats(completed: u64, total: u64) -> PhaseStats {
    PhaseStats {
        start_ns: Some(NOW_NS - 60_000_000_000),
        requests_sent: completed + 32,
        requests_completed: completed,
        total_expected_requests: Some(total),
        requests_per_second: Some(123.4),
        requests_eta_sec: Some(42.0),
        ..PhaseStats::default()
    }
}

/// A shell whose run page carries a full live load.
fn live_shell(workers: usize, gpus: usize, logs: u64) -> Shell {
    let mut shell = Shell::new("NVIDIA AIPerf");
    let run = shell.run_mut();
    run.on_phase_progress(PhaseKind::Warmup, phase_stats(500, 500), NOW_NS);
    run.on_phase_progress(PhaseKind::Profiling, phase_stats(5_000, 10_000), NOW_NS);
    run.on_records_progress(phase_stats(4_900, 10_000), NOW_NS);
    run.on_realtime_metrics(metric_rows(20, 0));
    let rows = worker_rows(workers);
    run.on_worker_status_summary(worker_summary(&rows));
    for row in rows {
        run.on_worker_update(row);
    }
    run.on_gpu_telemetry(gpu_blocks(gpus));
    for i in 0..logs {
        run.on_log(log_record(i));
    }
    shell
}

/// A completed fixed sweep plan with `cells` cells x `trials` trials.
fn load_sweep(shell: &mut Shell, cells: usize, trials: u32) {
    let plan = SweepPlan {
        params: vec!["concurrency".to_owned()],
        cells: (0..cells)
            .map(|c| {
                let value = 1_u32 << (c % 10);
                CellPlan {
                    label: format!("concurrency={value}"),
                    values: vec![value.to_string()],
                }
            })
            .collect(),
        trials,
        order: SweepOrder::Repeated,
        confidence_level: 0.95,
        max_cells: None,
    };
    shell.on_sweep_event(SweepEvent::Plan(plan), 0.0);
    for cell in 0..cells {
        for trial in 0..trials {
            shell.on_sweep_event(
                SweepEvent::RunStarted(RunStart {
                    cell,
                    trial,
                    is_realtime_dashboard_mode: false,
                }),
                0.0,
            );
            shell.on_sweep_event(
                SweepEvent::RunFinished(RunReport {
                    cell,
                    trial,
                    outcome: RunOutcome::Succeeded,
                    values: [
                        Some(1000.0 + cell as f64 * 50.0 + trial as f64),
                        Some(40.0 + cell as f64 * 0.5),
                        Some(12.0 + cell as f64 * 0.1),
                        Some(400.0 + cell as f64 * 2.0),
                    ],
                }),
                0.0,
            );
        }
        shell.on_sweep_event(
            SweepEvent::CellComplete(CellReport {
                cell,
                stats: [
                    Some(CellStat {
                        value: 1000.0 + cell as f64 * 50.0,
                        cv: Some(0.02),
                    }),
                    Some(CellStat {
                        value: 40.0 + cell as f64 * 0.5,
                        cv: None,
                    }),
                    None,
                    Some(CellStat {
                        value: 400.0 + cell as f64 * 2.0,
                        cv: Some(0.01),
                    }),
                ],
                is_converged: false,
            }),
            0.0,
        );
    }
    shell.on_sweep_event(SweepEvent::Finished, 0.0);
}

fn adaptive_window(i: u64) -> MeasurementWindow {
    MeasurementWindow {
        phase_name: "profiling".to_owned(),
        iteration: i,
        controller_phase: ControllerPhase::Discover,
        elapsed_s: i as f64 * 10.0,
        duration_s: 10.0,
        control_variable: "concurrency".to_owned(),
        control_value: (8 + i * 4) as f64,
        next_control_value: Some((12 + i * 4) as f64),
        verdict: if i % 5 == 4 {
            Verdict::Fail
        } else {
            Verdict::Pass
        },
        rejection_reason: None,
        slas: vec![
            SlaObservation {
                key: "latency".to_owned(),
                metric: "request_latency".to_owned(),
                stat: "p95".to_owned(),
                is_upper_bound: true,
                is_strict: false,
                threshold: 500.0,
                observed: Some(300.0 + i as f64 * 3.0),
            },
            SlaObservation {
                key: "ttft".to_owned(),
                metric: "time_to_first_token".to_owned(),
                stat: "p95".to_owned(),
                is_upper_bound: true,
                is_strict: false,
                threshold: 100.0,
                observed: Some(50.0 + i as f64),
            },
        ],
        binding_sla: Some("latency".to_owned()),
        completed: 2000 + i * 100,
        errors: i % 3,
        cancelled: 0,
        throughput_rps: Some(100.0 + i as f64 * 5.0),
        latency_p95_ms: Some(300.0 + i as f64 * 3.0),
        ttft_p95_ms: Some(50.0 + i as f64),
        itl_p95_ms: Some(12.0 + i as f64 * 0.05),
        last_passing_value: Some((8 + i * 4) as f64),
        first_failing_value: None,
        outcome: None,
    }
}

/// One frame through the runtime's own draw path (`terminal::draw_frame`):
/// sync markers around a diffed `terminal.draw`. Wall time advances with
/// `tick` like the render loop's per-frame `now_ns()`.
fn draw(terminal: &mut Term, shell: &mut Shell, tick: u64) {
    let now_ns = NOW_NS + tick as i64 * 100_000_000;
    queue!(terminal.backend_mut(), BeginSynchronizedUpdate).expect("sink write cannot fail");
    terminal
        .draw(|frame| {
            let area = frame.area();
            shell.render(area, frame.buffer_mut(), now_ns, tick as f64 * 0.1);
        })
        .expect("draw into sink");
    execute!(terminal.backend_mut(), EndSynchronizedUpdate).expect("sink write cannot fail");
}

fn bench_run_page(c: &mut Criterion) {
    let mut group = c.benchmark_group("run_page");
    for (width, height) in [(120, 30), (190, 50), (240, 100)] {
        for is_live in [false, true] {
            let area = Rect::new(0, 0, width, height);
            let mut shell = live_shell(12, 8, MAX_LOG_LINES as u64);
            let mut terminal = fixed_terminal(area);
            // Paint the first frame outside the measurement.
            draw(&mut terminal, &mut shell, 0);
            let mut tick = 0_u64;
            group.bench_function(
                BenchmarkId::new(
                    if is_live { "live" } else { "idle" },
                    format!("{width}x{height}"),
                ),
                |b| {
                    if is_live {
                        // Producer-side data construction is setup, not render cost.
                        b.iter_batched(
                            || {
                                tick += 1;
                                (
                                    metric_rows(20, tick),
                                    log_record(tick),
                                    phase_stats(5_000 + tick, 10_000),
                                    tick,
                                )
                            },
                            |(rows, log, stats, tick)| {
                                let now_ns = NOW_NS + tick as i64 * 100_000_000;
                                let run = shell.run_mut();
                                run.on_realtime_metrics(rows);
                                run.on_phase_progress(PhaseKind::Profiling, stats, now_ns);
                                run.on_log(log);
                                draw(&mut terminal, &mut shell, tick);
                            },
                            BatchSize::SmallInput,
                        );
                    } else {
                        b.iter(|| {
                            tick += 1;
                            draw(&mut terminal, &mut shell, tick);
                        });
                    }
                },
            );
        }
    }
    group.finish();
}

fn bench_sweep_page(c: &mut Criterion) {
    let mut group = c.benchmark_group("sweep_page");
    for cells in [40, 400] {
        let area = Rect::new(0, 0, 240, 100);
        // The measured page is the sweep page; run-page data is discarded by
        // the first RunStarted, so start from an empty shell.
        let mut shell = Shell::new("NVIDIA AIPerf");
        load_sweep(&mut shell, cells, 2);
        assert_eq!(
            shell.page(),
            PageId::Sweep,
            "the bench must measure the sweep page"
        );
        let mut terminal = fixed_terminal(area);
        draw(&mut terminal, &mut shell, 0);
        let mut tick = 0_u64;
        group.bench_function(BenchmarkId::new("cells", cells), |b| {
            b.iter(|| {
                tick += 1;
                draw(&mut terminal, &mut shell, tick);
            });
        });
    }
    group.finish();
}

fn bench_adaptive_page(c: &mut Criterion) {
    let mut group = c.benchmark_group("adaptive_page");
    let area = Rect::new(0, 0, 240, 100);
    let mut shell = Shell::new("NVIDIA AIPerf");
    for i in 0..60 {
        shell.on_adaptive_window(adaptive_window(i));
    }
    assert_eq!(
        shell.page(),
        PageId::Adaptive,
        "the bench must measure the adaptive page"
    );
    let mut terminal = fixed_terminal(area);
    draw(&mut terminal, &mut shell, 0);
    let mut tick = 0_u64;
    group.bench_function("60_windows_240x100", |b| {
        b.iter(|| {
            tick += 1;
            draw(&mut terminal, &mut shell, tick);
        });
    });
    group.finish();
}

fn bench_panels_maximized(c: &mut Criterion) {
    let mut group = c.benchmark_group("run_page_panel_maximized");
    let area = Rect::new(0, 0, 240, 100);
    for panel in [
        PanelId::Progress,
        PanelId::Metrics,
        PanelId::Workers,
        PanelId::Telemetry,
        PanelId::Logs,
    ] {
        let mut shell = live_shell(64, 8, MAX_LOG_LINES as u64);
        shell.run_mut().toggle(panel);
        let mut terminal = fixed_terminal(area);
        draw(&mut terminal, &mut shell, 0);
        let mut tick = 0_u64;
        group.bench_function(BenchmarkId::new("panel", format!("{panel:?}")), |b| {
            b.iter(|| {
                tick += 1;
                draw(&mut terminal, &mut shell, tick);
            });
        });
    }
    group.finish();
}

fn bench_inbox_burst(c: &mut Criterion) {
    let mut group = c.benchmark_group("inbox_burst");
    let inbox = Inbox::default();
    let mut shell = Shell::new("NVIDIA AIPerf");
    group.bench_function("publish_and_drain_2000_logs_64_workers", |b| {
        // Setup builds the payload (producer-side work); only the publish and
        // drain hand-off is timed.
        b.iter_batched(
            || {
                let logs: Vec<LogRecord> = (0..MAX_LOG_LINES as u64).map(log_record).collect();
                let rows = worker_rows(64);
                let summary = worker_summary(&rows);
                (
                    logs,
                    metric_rows(20, 1),
                    rows,
                    summary,
                    gpu_blocks(8),
                    phase_stats(5_000, 10_000),
                )
            },
            |(logs, metrics, rows, summary, gpus, stats)| {
                for record in logs {
                    inbox.log(record);
                }
                inbox.metrics(metrics);
                inbox.workers(rows, summary);
                inbox.telemetry(gpus);
                inbox.phase(PhaseKind::Profiling, stats, NOW_NS);
                inbox.drain_into(&mut shell, 0.0);
            },
            BatchSize::SmallInput,
        );
    });
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(2))
        .sample_size(50);
    targets =
        bench_run_page,
        bench_sweep_page,
        bench_adaptive_page,
        bench_panels_maximized,
        bench_inbox_burst
}
criterion_main!(benches);
