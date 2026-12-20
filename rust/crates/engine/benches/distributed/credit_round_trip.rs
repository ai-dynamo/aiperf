// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Opt-in Phase 0 credit-lane microbenchmark, not an inference or pacing benchmark.
//!
//! Run from the pinned checkout (the output directory must not exist):
//!
//! ```text
//! AIPERF_VELO_BASELINE_REVISION="$(git rev-parse HEAD)" \
//! AIPERF_VELO_BASELINE_OUT=/absolute/new/results \
//! cargo bench --locked -p aiperf-engine --no-default-features \
//! --features test-util,distributed --bench distributed_credit_round_trip
//! ```
//!
//! `AIPERF_VELO_BASELINE_OUT` must name a new absolute directory. Optional knobs:
//! `AIPERF_VELO_BASELINE_{GROUPS,TRANSPORTS,CREDITS,WARMUP,REPETITIONS,WINDOW,THREADS}`
//! default to `1,8,64`, `tcp,uds` (TCP only off Unix), `10000`, `1000`, `5`, `16`, `2`.
//! Credits/warmup/window are per group. Odd repetitions reverse token/MAC/unsigned
//! order. Every case gets a fresh runtime; no previous case's Velo tasks survive.
//! A one-group smoke uses GROUPS=1, TRANSPORTS=tcp, CREDITS=100, WARMUP=10,
//! REPETITIONS=1; its tails are not performance evidence. The default full matrix
//! writes about 1-2 GiB of raw JSONL; use an appropriately sized output filesystem.
//! Each case also writes a Credit/Return frame-size table and 10,000 encode-only
//! timing samples per direction (100 warmup encodes), outside network measurement.
//! Each encode-only direction has a 30s loop deadline. Trial startup is bounded
//! by 120s fixture + 120s Connected, warmup/measurement by 300s each, and echo
//! shutdown by 10s plus 5s runtime shutdown. An external process timeout remains
//! necessary to bound synchronous filesystem/metadata calls and a stalled runtime.
//! Guard encode-only timings include canonical encoding and actual token/MAC
//! submission custody, not verification or AM dispatch. Sizes exclude Velo framing.
//!
//! The compile-time REVISION value is only a caller assertion. On git-less synced
//! nodes, pair artifacts with an externally recorded build receipt.
//! Embedded hot-path input hashes are checked against disk before and after all
//! trials; they do not substitute for proof of the complete executable's inputs.
//!
//! Token/MAC trials use real connection-attributed admitted guards, canonical
//! binary batches and actual credit_velo handlers. MAC keys come from the real
//! request/challenge/proof APIs; fixture admission is not full controller startup.
//! Unsigned trials keep the same pre-registered peers, codec, channels and echo,
//! but bypass connection admission checks, MAC and replay tracking. Their routes
//! and equal-length handler names are benchmark-only.
//! Both modes run in one process: these numbers are NOT multi-process worker-group
//! scaling, real issuer pacing fidelity, or inference throughput evidence.
//!
//! RTT starts before Credit frame construction/encoding/guard submission and ends after
//! controller receive/decode. Issue rate counts completed AM submissions over the
//! first-issue-to-last-submit interval; round-trip rate includes final drain.
//! A bounded per-group window makes this closed-loop saturation, NOT open-loop
//! scheduled issuance. All RTTs and relative issue/return timestamps are retained;
//! disk I/O and percentile sorting happen after the timed interval.
//!
//! Pin the commit containing this harness and its Cargo.lock when recording
//! results. This harness follows the candidate's real semantic send/receive
//! APIs, not a production compatibility layer. Keep outputs from different
//! pinned commits separate.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use aiperf_workloads::routing::events::{CreditReturnEvent, CreditReturnKind};
use aiperf_workloads::routing::ids::{CorrelationId, CreditId, Tick};
use anyhow::{Context as _, Result, bail, ensure};
use serde::Serialize;
use tokio::task::{JoinSet, LocalSet};

#[path = "../../tests/distributed/support/credit_admission.rs"]
mod credit_admission;
use aiperf_core::protocol::controller::join::TrustMode;
use aiperf_engine::distributed::admitted_session::AdmittedSessionGuard;
use aiperf_engine::distributed::credit::protocol::eager::{self, EagerBudget};
use aiperf_engine::distributed::credit::protocol::{
    ControllerCreditCommand, CreditDispatch, ShutdownReason, WorkerGroupCreditEvent,
    worker_group_worker_id,
};
use aiperf_engine::distributed::credit::protocol::{
    ControllerCreditFrame, CreditProtocolError, RoutedCreditCommand, WorkerGroupCreditFrame,
};
use aiperf_engine::distributed::credit::transport::probe::{CreditSubmission, SubmissionSlot};
use aiperf_engine::distributed::credit::transport::{
    CreditCommandSink, CreditEventSource, CreditTransportError, WorkerGroupCreditClient,
};
use aiperf_engine::distributed::credit::velo::probe::{
    FrameReceiver, LANE_CAPACITY as CREDIT_LANE_CAPACITY, forward_unreceipted, frame_channel,
    register_controller_credit_event_handler,
};
use aiperf_engine::distributed::credit::velo::{
    VeloCreditCommandSink, VeloCreditEventSource, VeloWorkerGroupCreditClient,
};
use aiperf_engine::distributed::join::{MemberId, mac::MacPurpose};
use aiperf_engine::distributed::transport::connect::{BindSpec, build_velo};
use bytes::Bytes;
use credit_admission::admit_pair;
use std::sync::Arc;
use velo::{Context, Handler, PeerInfo, Velo};

const STARTUP_BOUND: Duration = Duration::from_secs(120);
const STAGE_BOUND: Duration = Duration::from_secs(300);
const SHUTDOWN_BOUND: Duration = Duration::from_secs(10);
const ENCODING_BOUND: Duration = Duration::from_secs(30);
// Same byte lengths as the production AM names: do not confound frame overhead.
const UNSIGNED_COMMAND: &str = "biperf.distributed.controller.credit_command";
const UNSIGNED_EVENT: &str = "biperf.distributed.worker_group.credit_event";

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
enum Mode {
    Token,
    Mac,
    Unsigned,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Transport {
    Tcp,
    #[cfg(unix)]
    Uds,
}

#[derive(Serialize)]
struct Options {
    groups: Vec<u32>,
    transports: Vec<Transport>,
    credits_per_group: usize,
    warmup_per_group: usize,
    repetitions: usize,
    window_per_group: usize,
    runtime_threads: usize,
}

fn number(name: &str, default: usize, max: usize) -> Result<usize> {
    let value = std::env::var(name)
        .map(|value| value.parse::<usize>().with_context(|| name.to_owned()))
        .unwrap_or(Ok(default))?;
    ensure!((1..=max).contains(&value), "{name} must be in 1..={max}");
    Ok(value)
}

impl Options {
    fn read() -> Result<Self> {
        let groups = std::env::var("AIPERF_VELO_BASELINE_GROUPS")
            .unwrap_or_else(|_| "1,8,64".into())
            .split(',')
            .map(|item| match item {
                "1" => Ok(1),
                "8" => Ok(8),
                "64" => Ok(64),
                _ => bail!("GROUPS must be a comma-separated subset of 1,8,64"),
            })
            .collect::<Result<Vec<_>>>()?;
        let transports = std::env::var("AIPERF_VELO_BASELINE_TRANSPORTS")
            .unwrap_or_else(|_| if cfg!(unix) { "tcp,uds" } else { "tcp" }.into())
            .split(',')
            .map(|item| match item {
                "tcp" => Ok(Transport::Tcp),
                #[cfg(unix)]
                "uds" => Ok(Transport::Uds),
                _ => bail!("TRANSPORTS accepts tcp and, on Unix, uds only"),
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            groups
                .iter()
                .enumerate()
                .all(|(i, group)| !groups[..i].contains(group)),
            "GROUPS must not contain duplicates"
        );
        ensure!(
            transports
                .iter()
                .enumerate()
                .all(|(i, transport)| !transports[..i].contains(transport)),
            "TRANSPORTS must not contain duplicates"
        );
        Ok(Self {
            groups,
            transports,
            credits_per_group: number("AIPERF_VELO_BASELINE_CREDITS", 10_000, 100_000)?,
            warmup_per_group: number("AIPERF_VELO_BASELINE_WARMUP", 1_000, 100_000)?,
            repetitions: number("AIPERF_VELO_BASELINE_REPETITIONS", 5, 20)?,
            // Conservative saturation window; this is not an authored HTTP cap.
            window_per_group: number("AIPERF_VELO_BASELINE_WINDOW", 16, 32)?,
            runtime_threads: number("AIPERF_VELO_BASELINE_THREADS", 2, 64)?,
        })
    }
}

struct Fixture {
    // Keep admitted process transports alive until every echo stops.
    _controller: Arc<Velo>,
    _clients: Vec<Arc<Velo>>,
    _sockets: tempfile::TempDir,
    guard: Arc<AdmittedSessionGuard>,
    worker_guards: Vec<Arc<AdmittedSessionGuard>>,
    sink: Box<dyn CreditCommandSink>,
    source: Box<dyn CreditEventSource>,
    lanes: Vec<Box<dyn WorkerGroupCreditClient>>,
}

async fn bind(transport: Transport, sockets: &Path, name: &str) -> Result<Arc<Velo>> {
    let spec = match transport {
        Transport::Tcp => BindSpec::TcpLoopback,
        #[cfg(unix)]
        Transport::Uds => BindSpec::UdsPath(sockets.join(name)),
    };
    // Keep unused arguments warning-free on non-Unix builds.
    let _ = (sockets, name);
    build_velo(spec).await
}

impl Fixture {
    async fn start(groups: u32, transport: Transport, mode: Mode) -> Result<Self> {
        let sockets = tempfile::Builder::new().prefix("velo-credit-").tempdir()?;
        let controller_velo = bind(transport, sockets.path(), "c.sock").await?;
        let controller_peer = controller_velo.messenger().peer_info();
        let trust = match mode {
            Mode::Mac => TrustMode::Mac,
            Mode::Token | Mode::Unsigned => TrustMode::Token,
        };
        let guard = AdmittedSessionGuard::controller(trust, groups)?;
        let guarded_source =
            register_controller_credit_event_handler(&controller_velo, Arc::clone(&guard))?;
        let mut worker_guards = Vec::new();
        let (unsigned_events_tx, unsigned_events_rx) = frame_channel(CREDIT_LANE_CAPACITY);
        if matches!(mode, Mode::Unsigned) {
            controller_velo.register_handler(
                Handler::am_handler_async(UNSIGNED_EVENT, move |ctx: Context| {
                    let sender = unsigned_events_tx.clone();
                    async move {
                        match eager::decode_worker_group_batch(&ctx.payload) {
                            Ok(frames) => {
                                for frame in frames {
                                    forward_unreceipted(&sender, Ok(frame), "baseline_event").await;
                                }
                            }
                            Err(error) => {
                                forward_unreceipted(&sender, Err(error), "baseline_event").await;
                            }
                        }
                        Ok(())
                    }
                })
                .build(),
            )?;
        }
        let mut _clients = Vec::new();
        let mut lanes: Vec<Box<dyn WorkerGroupCreditClient>> = Vec::new();
        let mut peers = Vec::new();
        for group in 0..groups {
            let worker = bind(transport, sockets.path(), &format!("w{group}.sock")).await?;
            let worker_guard =
                admit_pair(&controller_velo, &worker, &guard, group, trust, None, false)?;
            peers.push(worker.messenger().peer_info());
            match mode {
                Mode::Token | Mode::Mac => {
                    lanes.push(Box::new(VeloWorkerGroupCreditClient::bind_for_probe(
                        Arc::clone(&worker),
                        Arc::clone(&worker_guard),
                    )?))
                }
                Mode::Unsigned => {
                    let (sender, commands) = frame_channel(CREDIT_LANE_CAPACITY);
                    worker.register_handler(
                        Handler::am_handler_async(UNSIGNED_COMMAND, move |ctx: Context| {
                            let sender = sender.clone();
                            async move {
                                let decoded = eager::decode_controller_batch(&ctx.payload)
                                    .and_then(|frames| {
                                        if frames.iter().any(|frame| frame.worker_group_id != group)
                                        {
                                            return Err(CreditProtocolError::Decode(
                                                "baseline command addressed to another group"
                                                    .into(),
                                            ));
                                        }
                                        Ok(frames)
                                    });
                                match decoded {
                                    Ok(frames) => {
                                        for frame in frames {
                                            forward_unreceipted(
                                                &sender,
                                                Ok(frame),
                                                "baseline_command",
                                            )
                                            .await;
                                        }
                                    }
                                    Err(error) => {
                                        forward_unreceipted(
                                            &sender,
                                            Err(error),
                                            "baseline_command",
                                        )
                                        .await;
                                    }
                                }
                                Ok(())
                            }
                        })
                        .build(),
                    )?;
                    lanes.push(Box::new(UnsignedWorker {
                        velo: Arc::clone(&worker),
                        controller: controller_peer.clone(),
                        group,
                        commands,
                        submission: CreditSubmission::default(),
                    }));
                }
            }
            worker_guards.push(worker_guard);
            _clients.push(worker);
        }
        let (sink, source): (Box<dyn CreditCommandSink>, Box<dyn CreditEventSource>) = match mode {
            Mode::Token | Mode::Mac => (
                Box::new(VeloCreditCommandSink::new_for_probe(
                    Arc::clone(&controller_velo),
                    Arc::clone(&guard),
                )),
                Box::new(guarded_source),
            ),
            Mode::Unsigned => (
                Box::new(UnsignedSink {
                    velo: Arc::clone(&controller_velo),
                    peers: parking_lot::Mutex::new(peers.into_boxed_slice()),
                    submissions: (0..groups)
                        .map(|_| SubmissionSlot::new(CreditSubmission::default()))
                        .collect(),
                }),
                Box::new(VeloCreditEventSource::from_probe_receiver(
                    unsigned_events_rx,
                    groups as usize,
                )),
            ),
        };
        Ok(Self {
            _controller: controller_velo,
            _clients,
            _sockets: sockets,
            guard,
            worker_guards,
            sink,
            source,
            lanes,
        })
    }
}

struct UnsignedSink {
    velo: Arc<Velo>,
    peers: parking_lot::Mutex<Box<[PeerInfo]>>,
    submissions: Vec<SubmissionSlot>,
}

#[async_trait::async_trait(?Send)]
impl CreditCommandSink for UnsignedSink {
    fn send_cursor(
        &mut self,
        command: RoutedCreditCommand,
    ) -> aiperf_engine::distributed::credit::transport::CreditSend {
        let group = command.worker_group_id;
        let peer = self.peers.lock().get(group as usize).cloned();
        let submission = self.submissions.get(group as usize).cloned();
        let velo = self.velo.clone();
        Box::pin(async move {
            let peer = peer.ok_or_else(|| transport_error("baseline route absent"))?;
            let submission =
                submission.ok_or_else(|| transport_error("baseline submission absent"))?;
            let mut custody = submission.acquire().await?;
            let submission = custody.get_mut()?;
            let input = [command.command];
            let mut batches =
                submission.command_batches(group, &input, EagerBudget::new(0, 0, 1)?, None)?;
            while let Some((body, _weight)) = batches.next_batch()? {
                velo.am_send(UNSIGNED_COMMAND)
                    .map_err(transport_error)?
                    .raw_payload(Bytes::from(body))
                    .instance(peer.instance_id())
                    .send()
                    .await
                    .map_err(transport_error)?;
            }
            // End the cursor's borrow before the allocator is touched again.
            drop(batches);
            submission.submitted();
            Ok(())
        })
    }
}

fn transport_error(error: impl std::fmt::Display) -> CreditTransportError {
    CreditTransportError::Io(error.to_string())
}

struct UnsignedWorker {
    velo: Arc<Velo>,
    controller: PeerInfo,
    group: u32,
    commands: FrameReceiver<ControllerCreditFrame>,
    submission: CreditSubmission,
}

#[async_trait::async_trait(?Send)]
impl WorkerGroupCreditClient for UnsignedWorker {
    async fn recv(&mut self) -> Result<Option<ControllerCreditFrame>, CreditTransportError> {
        self.commands.recv().await.transpose().map_err(Into::into)
    }

    async fn send(&mut self, event: &WorkerGroupCreditEvent) -> Result<(), CreditTransportError> {
        let mut batches = self.submission.event_batches(
            self.group,
            std::slice::from_ref(event),
            EagerBudget::new(0, 0, 1)?,
            None,
        )?;
        while let Some((body, _weight)) = batches.next_batch()? {
            self.velo
                .am_send(UNSIGNED_EVENT)
                .map_err(transport_error)?
                .raw_payload(Bytes::from(body))
                .instance(self.controller.instance_id())
                .send()
                .await
                .map_err(transport_error)?;
        }
        // End the cursor's borrow before the allocator is touched again.
        drop(batches);
        self.submission.submitted();
        Ok(())
    }
}

async fn echo(group: u32, mut lane: Box<dyn WorkerGroupCreditClient>) -> Result<()> {
    lane.send(&WorkerGroupCreditEvent::Connected {
        worker: worker_group_worker_id(group),
        worker_slots: 1,
        at: Tick(0),
    })
    .await?;
    while let Some(frame) = lane.recv().await? {
        ensure!(frame.worker_group_id == group, "misrouted command");
        match frame.command {
            ControllerCreditCommand::Credit(dispatch) => {
                lane.send(&WorkerGroupCreditEvent::Return(CreditReturnEvent {
                    worker: worker_group_worker_id(group),
                    credit: dispatch.credit,
                    kind: CreditReturnKind::Normal,
                    at: Tick(0),
                    context_overflow: false,
                    completion_error:
                        aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                    end_conversation_on_truncation: false,
                }))
                .await?;
            }
            ControllerCreditCommand::Shutdown { .. } => return Ok(()),
            _ => bail!("unexpected baseline command"),
        }
    }
    bail!("baseline command stream ended before shutdown")
}

#[derive(Serialize)]
struct Sample {
    credit: u64,
    worker_group: u32,
    issue_ns: u64,
    returned_ns: u64,
    rtt_ns: u64,
}

struct Measurement {
    samples: Vec<Sample>,
    issue_ns: u64,
    elapsed_ns: u64,
}

fn nanos(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).expect("baseline interval fits u64 nanoseconds")
}

async fn drive(
    fixture: &mut Fixture,
    groups: u32,
    credits_per_group: usize,
    window: usize,
) -> Result<Measurement> {
    let total = groups as usize * credits_per_group;
    let mut sent = vec![0_usize; groups as usize];
    let mut returned = vec![0_usize; groups as usize];
    let mut starts = vec![None; total];
    let mut samples = Vec::with_capacity(total);
    // Allocate timestamp/correlation storage before starting the measurement.
    let correlation = CorrelationId::from("velo-credit-baseline-session-00000000");
    let epoch = Instant::now();
    let mut issue_ns = 0;
    while samples.len() < total {
        for group in 0..groups {
            let index = group as usize;
            // One issue per group per sweep avoids a group-0 startup burst.
            if sent[index] == credits_per_group || sent[index] - returned[index] == window {
                continue;
            }
            let ordinal = sent[index] * groups as usize + index;
            let started = Instant::now();
            starts[ordinal] = Some(started);
            let command = dispatch(
                group,
                ordinal as u64,
                Tick(nanos(started.duration_since(epoch))),
                correlation.clone(),
            );
            fixture.sink.send(&command).await?;
            issue_ns = nanos(epoch.elapsed());
            sent[index] += 1;
        }
        // Fill the configured window before waiting for completions, but always
        // drain once all destinations are full or all requested credits are sent.
        if (0..groups as usize)
            .any(|group| sent[group] < credits_per_group && sent[group] - returned[group] < window)
        {
            continue;
        }
        let frame = fixture.source.recv().await?.context("event lane ended")?;
        let now = Instant::now();
        let WorkerGroupCreditEvent::Return(event) = frame.event else {
            bail!("unexpected event during measurement");
        };
        let ordinal = usize::try_from(event.credit.0)?;
        let started = starts
            .get_mut(ordinal)
            .and_then(Option::take)
            .context("duplicate or unknown credit return")?;
        ensure!(
            frame.worker_group_id as usize == ordinal % groups as usize,
            "credit returned by wrong group"
        );
        ensure!(
            event.kind == CreditReturnKind::Normal,
            "non-normal credit return"
        );
        returned[frame.worker_group_id as usize] += 1;
        samples.push(Sample {
            credit: event.credit.0,
            worker_group: frame.worker_group_id,
            issue_ns: nanos(started.duration_since(epoch)),
            returned_ns: nanos(now.duration_since(epoch)),
            rtt_ns: nanos(now.duration_since(started)),
        });
    }
    ensure!(
        returned.iter().all(|count| *count == credits_per_group),
        "missing group returns"
    );
    Ok(Measurement {
        samples,
        issue_ns,
        elapsed_ns: nanos(epoch.elapsed()),
    })
}

fn dispatch(group: u32, ordinal: u64, at: Tick, correlation: CorrelationId) -> RoutedCreditCommand {
    RoutedCreditCommand::new(
        group,
        ControllerCreditCommand::Credit(Box::new(CreditDispatch {
            execution_phase: 0,
            profiling: true,
            cache_bust: None,
            credit: CreditId(ordinal),
            x_correlation_id: correlation,
            parent_correlation_id: None,
            conversation_index: ordinal,
            turn_index: 0,
            is_final_turn: true,
            has_forks: false,
            dispatch_ordinal: ordinal,
            phase_credit_index: ordinal,
            dispatched_at: at,
            dispatched_utc_ns: None,
            agentic: None,
            graph_loop: None,
        })),
    )
}

#[derive(Serialize)]
struct EncodingCost {
    frame: &'static str,
    canonical_bytes: usize,
    payload_bytes_min: usize,
    payload_bytes_max: usize,
    samples: usize,
    total_loop_ns: u64,
    p50_ns: u64,
    p99_ns: u64,
    p999_ns: u64,
    // Raw encode-only timing order, never sorted in the saved artifact.
    raw_encode_ns: Vec<u64>,
}

async fn encoding_cost<F, Fut>(
    name: &'static str,
    canonical_bytes: usize,
    mut encode: F,
) -> Result<EncodingCost>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<Bytes>>,
{
    for _ in 0..100 {
        std::hint::black_box(encode().await?);
    }
    const SAMPLES: usize = 10_000;
    let mut raw_encode_ns = Vec::with_capacity(SAMPLES);
    let mut payload_bytes_min = usize::MAX;
    let mut payload_bytes_max = 0;
    let start = Instant::now();
    for sample in 0..SAMPLES {
        if sample % 256 == 0 {
            ensure!(start.elapsed() < ENCODING_BOUND, "30s encode-only deadline");
        }
        let before = Instant::now();
        let encoded = encode().await?;
        let elapsed = nanos(before.elapsed());
        payload_bytes_min = payload_bytes_min.min(encoded.len());
        payload_bytes_max = payload_bytes_max.max(encoded.len());
        std::hint::black_box(encoded);
        raw_encode_ns.push(elapsed);
    }
    let total_loop_ns = nanos(start.elapsed());
    let mut sorted = raw_encode_ns.clone();
    sorted.sort_unstable();
    Ok(EncodingCost {
        frame: name,
        canonical_bytes,
        payload_bytes_min,
        payload_bytes_max,
        samples: SAMPLES,
        total_loop_ns,
        p50_ns: percentile(&sorted, 50, 100),
        p99_ns: percentile(&sorted, 99, 100),
        p999_ns: percentile(&sorted, 999, 1000),
        raw_encode_ns,
    })
}

async fn encoding_table(fixture: &Fixture, mode: Mode) -> Result<Vec<EncodingCost>> {
    // Representative group 0, with nontrivial integer widths matching sustained
    // traffic. Envelope sequences continue from the measured trial; skipped
    // sequence values are never delivered, and no measured traffic remains.
    let command = ControllerCreditFrame::new(
        0,
        10_000,
        dispatch(
            0,
            10_000,
            Tick(1_000_000_000),
            CorrelationId::from("velo-credit-baseline-session-00000000"),
        )
        .command,
    );
    let event = WorkerGroupCreditFrame::new(
        0,
        10_000,
        WorkerGroupCreditEvent::Return(CreditReturnEvent {
            worker: worker_group_worker_id(0),
            credit: CreditId(10_000),
            kind: CreditReturnKind::Normal,
            at: Tick(0),
            context_overflow: false,
            completion_error: aiperf_workloads::routing::events::CompletionEvidence::Unreported,
            end_conversation_on_truncation: false,
        }),
    );
    let command_bytes = command.encode()?.len();
    let event_bytes = event.encode()?.len();
    let credit = encoding_cost("Credit", command_bytes, || async {
        let body = eager::encode_controller_batches(
            std::slice::from_ref(&command),
            EagerBudget::new(0, 0, 1)?,
        )?
        .remove(0);
        match mode {
            Mode::Token | Mode::Mac => Ok(fixture
                .guard
                .submit_controller(
                    MemberId::WorkerGroup(0),
                    MacPurpose::CreditCommand,
                    Bytes::from(body),
                    |_, wire| async move { wire },
                )
                .await?),
            Mode::Unsigned => Ok(Bytes::from(body)),
        }
    })
    .await?;
    let returned = encoding_cost("Return", event_bytes, || async {
        let body = eager::encode_worker_group_batches(
            std::slice::from_ref(&event),
            EagerBudget::new(0, 0, 1)?,
        )?
        .remove(0);
        match mode {
            Mode::Token | Mode::Mac => Ok(fixture.worker_guards[0]
                .submit_worker(
                    MacPurpose::CreditEvent,
                    Bytes::from(body),
                    |_, wire| async move { wire },
                )
                .await?),
            Mode::Unsigned => Ok(Bytes::from(body)),
        }
    })
    .await?;
    Ok(vec![credit, returned])
}

#[derive(Serialize)]
struct Trial {
    mode: Mode,
    transport: Transport,
    groups: u32,
    repetition: usize,
    order_in_pair: usize,
    samples: usize,
    startup_ns: u64,
    warmup_ns: u64,
    issue_elapsed_ns: u64,
    round_trip_elapsed_ns: u64,
    issue_per_second: f64,
    round_trips_per_second: f64,
    p50_ns: u64,
    p99_ns: u64,
    p999_ns: u64,
    max_ns: u64,
    raw_samples: String,
    encoding_samples: String,
}

async fn measure(
    options: &Options,
    groups: u32,
    transport: Transport,
    mode: Mode,
) -> Result<(Measurement, u64, u64, Vec<EncodingCost>)> {
    let startup = Instant::now();
    let mut fixture = tokio::time::timeout(STARTUP_BOUND, Fixture::start(groups, transport, mode))
        .await
        .context("120s fixture startup deadline")??;
    let mut echoes = JoinSet::new();
    for (group, lane) in std::mem::take(&mut fixture.lanes).into_iter().enumerate() {
        echoes.spawn_local(echo(group as u32, lane));
    }
    tokio::time::timeout(STARTUP_BOUND, async {
        let mut connected = vec![false; groups as usize];
        for _ in 0..groups {
            let frame = fixture
                .source
                .recv()
                .await?
                .context("connected lane closed")?;
            ensure!(
                matches!(frame.event, WorkerGroupCreditEvent::Connected { .. }),
                "expected Connected"
            );
            let slot = connected
                .get_mut(frame.worker_group_id as usize)
                .context("unknown group")?;
            ensure!(!*slot, "duplicate Connected");
            *slot = true;
        }
        Ok::<_, anyhow::Error>(())
    })
    .await
    .context("120s Connected deadline")??;
    let startup_ns = nanos(startup.elapsed());
    let warmup = tokio::time::timeout(
        STAGE_BOUND,
        drive(
            &mut fixture,
            groups,
            options.warmup_per_group,
            options.window_per_group,
        ),
    )
    .await
    .context("300s warmup deadline")??;
    let warmup_ns = warmup.elapsed_ns;
    drop(warmup);
    let measured = tokio::time::timeout(
        STAGE_BOUND,
        drive(
            &mut fixture,
            groups,
            options.credits_per_group,
            options.window_per_group,
        ),
    )
    .await
    .context("300s measurement deadline")??;
    let encoding = encoding_table(&fixture, mode).await?;
    tokio::time::timeout(SHUTDOWN_BOUND, async {
        for group in 0..groups {
            fixture
                .sink
                .send(&RoutedCreditCommand::new(
                    group,
                    ControllerCreditCommand::Shutdown {
                        reason: ShutdownReason::RunComplete,
                    },
                ))
                .await?;
        }
        while let Some(joined) = echoes.join_next().await {
            joined??;
        }
        Ok::<_, anyhow::Error>(())
    })
    .await
    .context("10s echo shutdown deadline")??;
    Ok((measured, startup_ns, warmup_ns, encoding))
}

fn create(path: &Path) -> Result<BufWriter<File>> {
    Ok(BufWriter::new(
        OpenOptions::new().write(true).create_new(true).open(path)?,
    ))
}

fn command_output(program: &str, args: &[&str]) -> Result<String> {
    let output = Command::new(program).args(args).output()?;
    ensure!(
        output.status.success(),
        "metadata command failed: {program}"
    );
    Ok(String::from_utf8(output.stdout)?.trim().to_owned())
}

fn checkout_revision(root: &Path, compiled_revision: &str) -> Result<Option<String>> {
    // A missing .git is expected on verified remote syncs. A broken local Git
    // command is not evidence of a Git-less tree, nor is a parent repo its owner.
    if !root.join(".git").try_exists()? {
        return Ok(None);
    }
    let root = root.to_str().context("non-UTF8 checkout path")?;
    let revision = command_output("git", &["-C", root, "rev-parse", "HEAD"])?;
    ensure!(
        revision == compiled_revision,
        "checkout HEAD differs from compile-time revision assertion"
    );
    ensure!(
        command_output("git", &["-C", root, "status", "--porcelain"])?.is_empty(),
        "benchmark requires a clean committed worktree; pin that revision"
    );
    Ok(Some(revision))
}

fn source_fingerprints(root: &Path) -> Result<serde_json::Value> {
    // Compare the hot-path source and lockfile embedded by rustc with the runtime
    // checkout. Full revision custody on git-less synced nodes remains with the
    // coordinator's verified sync/build receipt, not this caller-supplied stamp.
    let inputs: &[(&str, &[u8])] = &[
        (
            "crates/engine/Cargo.toml",
            include_bytes!("../../Cargo.toml"),
        ),
        (
            "crates/engine/src/distributed/credit/velo/probe.rs",
            include_bytes!("../../src/distributed/credit/velo/probe.rs"),
        ),
        (
            "crates/engine/src/distributed/credit/transport/probe.rs",
            include_bytes!("../../src/distributed/credit/transport/probe.rs"),
        ),
        (
            "crates/engine/src/distributed/credit/transport/flow.rs",
            include_bytes!("../../src/distributed/credit/transport/flow.rs"),
        ),
        ("Cargo.lock", include_bytes!("../../../../Cargo.lock")),
        (
            "crates/engine/src/distributed/admitted_session.rs",
            include_bytes!("../../src/distributed/admitted_session.rs"),
        ),
        (
            "crates/engine/src/distributed/join/mac.rs",
            include_bytes!("../../src/distributed/join/mac.rs"),
        ),
        (
            "crates/engine/src/distributed/join/mac/streams.rs",
            include_bytes!("../../src/distributed/join/mac/streams.rs"),
        ),
        (
            "crates/engine/benches/distributed/credit_round_trip.rs",
            include_bytes!("credit_round_trip.rs"),
        ),
        (
            "crates/engine/tests/distributed/support/credit_admission.rs",
            include_bytes!("../../tests/distributed/support/credit_admission.rs"),
        ),
        (
            "crates/engine/src/distributed/credit/velo.rs",
            include_bytes!("../../src/distributed/credit/velo.rs"),
        ),
        (
            "crates/engine/src/distributed/credit/velo/heartbeat.rs",
            include_bytes!("../../src/distributed/credit/velo/heartbeat.rs"),
        ),
        (
            "crates/engine/src/distributed/credit/protocol.rs",
            include_bytes!("../../src/distributed/credit/protocol.rs"),
        ),
        (
            "crates/engine/src/distributed/run_admission.rs",
            include_bytes!("../../src/distributed/run_admission.rs"),
        ),
        (
            "crates/engine/src/distributed/run_bootstrap.rs",
            include_bytes!("../../src/distributed/run_bootstrap.rs"),
        ),
        (
            "crates/engine/src/distributed/credit/transport.rs",
            include_bytes!("../../src/distributed/credit/transport.rs"),
        ),
        (
            "crates/engine/src/distributed/credit/protocol/binary.rs",
            include_bytes!("../../src/distributed/credit/protocol/binary.rs"),
        ),
        (
            "crates/engine/src/distributed/credit/protocol/scalar.rs",
            include_bytes!("../../src/distributed/credit/protocol/scalar.rs"),
        ),
        (
            "crates/engine/src/distributed/credit/protocol/eager.rs",
            include_bytes!("../../src/distributed/credit/protocol/eager.rs"),
        ),
        (
            "crates/engine/src/distributed/transport/connect.rs",
            include_bytes!("../../src/distributed/transport/connect.rs"),
        ),
        (
            "crates/engine/src/distributed/transport/velo_transport.rs",
            include_bytes!("../../src/distributed/transport/velo_transport.rs"),
        ),
    ];
    let mut hashes = serde_json::Map::new();
    for &(path, compiled) in inputs {
        ensure!(
            fs::read(root.join(path))? == compiled,
            "compiled baseline input changed: {path}"
        );
        hashes.insert(
            path.into(),
            blake3::hash(compiled).to_hex().to_string().into(),
        );
    }
    Ok(hashes.into())
}

/// Read Velo's git repository and resolved revision from the exact lockfile.
fn locked_velo_source(lock: &[u8]) -> Result<serde_json::Value> {
    let lock = std::str::from_utf8(lock)?;
    let source = lock
        .split("[[package]]")
        .find(|package| package.lines().any(|line| line == "name = \"velo\""))
        .and_then(|package| {
            package
                .lines()
                .find_map(|line| line.strip_prefix("source = \"git+"))
        })
        .and_then(|source| source.strip_suffix('"'))
        .context("Cargo.lock has no git source for velo")?;
    let (url, revision) = source
        .rsplit_once('#')
        .context("velo git source has no resolved revision")?;
    let repository = url
        .split_once('?')
        .map_or(url, |(repository, _)| repository);
    Ok(serde_json::json!({
        "repository": repository,
        "revision": revision,
        "custody": "cargo_lock_git_revision",
    }))
}

fn percentile(sorted: &[u64], numerator: usize, denominator: usize) -> u64 {
    // Nearest-rank, no interpolation; raw samples permit other estimators.
    sorted[(sorted.len() * numerator).div_ceil(denominator) - 1]
}

fn credit_round_trip() -> Result<()> {
    ensure!(!cfg!(debug_assertions), "run this benchmark with --release");
    let options = Options::read()?;
    let output = PathBuf::from(
        std::env::var_os("AIPERF_VELO_BASELINE_OUT")
            .context("set AIPERF_VELO_BASELINE_OUT to a new absolute directory")?,
    );
    ensure!(output.is_absolute(), "output directory must be absolute");
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let compiled_revision = option_env!("AIPERF_VELO_BASELINE_REVISION").context(
        "set AIPERF_VELO_BASELINE_REVISION to the source SHA when compiling this benchmark",
    )?;
    ensure!(
        compiled_revision.len() == 40
            && compiled_revision
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit()),
        "compile-time revision must be a full source SHA"
    );
    let git_revision = checkout_revision(&root, compiled_revision)?;
    let source_hashes = source_fingerprints(&root)?;
    let lock = fs::read(root.join("Cargo.lock"))?;
    let velo_source = locked_velo_source(&lock)?;
    let metadata = serde_json::json!({
        "schema": "aiperf.velo_credit_baseline.v4",
        "wire_codec": "binary_credit_v6_eager_batches",
        "token_actual_trust": "committed_connection_roster_raw_trusted_network",
        "mac_actual_trust": "committed_roster_directional_purpose_mac_replay_no_confidentiality",
        "unsigned_actual_trust": "pre_registered_benchmark_only_no_admission_check",
        "cross_am_ordered_dispatch_proven": false,
        "token_framing_bytes": 0,
        "mac_framing_bytes": aiperf_engine::distributed::join::mac::MAC_FRAME_HEADER_BYTES,
        "compile_time_revision_assertion": compiled_revision, "runtime_git_revision": git_revision,
        "revision_provenance": "caller_assertion_at_compile_time_not_an_embedded_verified_build_stamp",
        "source_fingerprints": source_hashes,
        "gitless_full_tree_proof": "requires_external_verified_sync_and_build_receipt",
        "cargo_lock_blake3": blake3::hash(&lock).to_hex().to_string(), "velo_source": velo_source,
        "rustc_on_path_at_run_time": command_output("rustc", &["-Vv"] )?,
        "kernel": command_output("uname", &["-a"]).ok(),
        "cpu_model": fs::read_to_string("/proc/cpuinfo").ok().and_then(|text| text.lines()
            .find_map(|line| line.strip_prefix("model name").and_then(|value| value.split_once(':'))
                .map(|(_, model)| model.trim().to_owned()))),
        "cpu0_scaling_governor": fs::read_to_string("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").ok()
            .map(|value| value.trim().to_owned()),
        "os": std::env::consts::OS, "arch": std::env::consts::ARCH,
        "available_parallelism": std::thread::available_parallelism()?.get(),
        "machine_label": std::env::var("AIPERF_VELO_BASELINE_MACHINE").ok(),
        "options": options, "startup_bound_seconds": 240,
        "warmup_bound_seconds": 300, "measurement_bound_seconds": 300,
        "shutdown_bound_seconds": 10, "runtime_shutdown_bound_seconds": 5,
        "encoding_bound_seconds_per_direction": 30,
        "latency_estimator": "nearest_rank", "latency_unit": "nanoseconds",
        "topology": "single_process_localset_echo_multi_thread_velo",
        "workload": "closed_loop_per_group_window_credit_dispatch_return_no_inference",
        "unsigned_excludes": ["connection_admission_check", "purpose_mac", "replay_tracking"],
        "startup_scope": "real_velo_connection_and_guard_admission_not_full_controller_bootstrap",
    });
    fs::create_dir(&output).context("output directory must not already exist")?;
    let mut metadata_file = create(&output.join("metadata.json"))?;
    serde_json::to_writer_pretty(&mut metadata_file, &metadata)?;
    metadata_file.flush()?;
    let mut results = create(&output.join("results.jsonl"))?;
    let mut trials = Vec::new();
    for &transport in &options.transports {
        for &groups in &options.groups {
            for repetition in 0..options.repetitions {
                let modes = if repetition % 2 == 0 {
                    [Mode::Token, Mode::Mac, Mode::Unsigned]
                } else {
                    [Mode::Unsigned, Mode::Mac, Mode::Token]
                };
                for (order, mode) in modes.into_iter().enumerate() {
                    eprintln!(
                        "velo baseline starting {transport:?} groups={groups} {mode:?} repetition={repetition}"
                    );
                    let runtime = tokio::runtime::Builder::new_multi_thread()
                        .worker_threads(options.runtime_threads)
                        .enable_all()
                        .build()?;
                    let result = runtime.block_on(
                        LocalSet::new().run_until(measure(&options, groups, transport, mode)),
                    );
                    runtime.shutdown_timeout(Duration::from_secs(5));
                    let (measured, startup_ns, warmup_ns, encoding) = result?;
                    let encoding_filename =
                        format!("{transport:?}-{groups}-{repetition}-{mode:?}.encoding.json");
                    let mut encoding_file = create(&output.join(&encoding_filename))?;
                    serde_json::to_writer(&mut encoding_file, &encoding)?;
                    encoding_file.flush()?;
                    let filename =
                        format!("{transport:?}-{groups}-{repetition}-{mode:?}.samples.jsonl");
                    let mut raw = create(&output.join(&filename))?;
                    for sample in &measured.samples {
                        serde_json::to_writer(&mut raw, sample)?;
                        writeln!(raw)?;
                    }
                    raw.flush()?;
                    let mut sorted = measured
                        .samples
                        .iter()
                        .map(|sample| sample.rtt_ns)
                        .collect::<Vec<_>>();
                    sorted.sort_unstable();
                    let trial = Trial {
                        mode,
                        transport,
                        groups,
                        repetition,
                        order_in_pair: order,
                        samples: sorted.len(),
                        startup_ns,
                        warmup_ns,
                        issue_elapsed_ns: measured.issue_ns,
                        round_trip_elapsed_ns: measured.elapsed_ns,
                        issue_per_second: sorted.len() as f64 * 1e9
                            / measured.issue_ns.max(1) as f64,
                        round_trips_per_second: sorted.len() as f64 * 1e9
                            / measured.elapsed_ns.max(1) as f64,
                        p50_ns: percentile(&sorted, 50, 100),
                        p99_ns: percentile(&sorted, 99, 100),
                        p999_ns: percentile(&sorted, 999, 1000),
                        max_ns: sorted[sorted.len() - 1],
                        raw_samples: filename,
                        encoding_samples: encoding_filename,
                    };
                    serde_json::to_writer(&mut results, &trial)?;
                    writeln!(results)?;
                    results.flush()?;
                    println!("{}", serde_json::to_string(&trial)?);
                    trials.push(trial);
                }
            }
        }
    }
    ensure!(
        source_fingerprints(&root)? == metadata["source_fingerprints"],
        "compiled baseline inputs changed during trials"
    );
    ensure!(
        checkout_revision(&root, compiled_revision)? == git_revision,
        "checkout provenance changed during trials"
    );
    let mut summary = create(&output.join("summary.json"))?;
    serde_json::to_writer_pretty(&mut summary, &trials)?;
    summary.flush()?;
    let mut complete = create(&output.join("complete.json"))?;
    serde_json::to_writer(
        &mut complete,
        &serde_json::json!({"complete": true,
        "post_trial_source_check": "matched_embedded_inputs"}),
    )?;
    complete.flush()?;
    Ok(())
}

// Keep the existing opt-in prerequisite when Cargo enumerates all targets.
fn main() -> Result<()> {
    if std::env::var_os("AIPERF_VELO_BASELINE_OUT").is_none() {
        eprintln!(
            "credit_round_trip is opt-in; set AIPERF_VELO_BASELINE_OUT and compile-time AIPERF_VELO_BASELINE_REVISION to execute it"
        );
        return Ok(());
    }
    credit_round_trip()
}
