// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cross-process coverage for a **controller-owned `user_centric` run**.
//!
//! A `user_centric` phase is not an arrival-rate shape: it is a closed-loop
//! simulation of `users` virtual users, each sending its own session's turns
//! `turn_gap = users / rate` apart, seeded at `t = 0` across staggered virtual
//! ages so cache pressure starts at steady state. Controller-owned routing
//! drives it from a per-phase population cursor in the controller.
//!
//! This drives a real `aiperf` controller process that spawns real
//! `aiperf --worker-group` children through the production `LocalLauncher`, over
//! real Velo, against an in-process mock inference server — the same path a user
//! gets from `aiperf profile --config ...` with `runtime.worker_groups > 1` and
//! `runtime.dispatch: centralized`. Nothing is simulated and no transport is
//! stubbed.
//!
//! Sibling file: `test_distributed_centralized_routing.rs`, which covers the
//! rate-paced and multi-turn shapes of the same lane.

use crate::common;
use common::*;

/// Worker-group processes the controller spawns. Two is the smallest topology
/// that can distinguish "the controller placed this" from "one process did
/// everything".
const WORKER_GROUPS: u32 = 2;

/// Total execution workers. Admission divides this by [`WORKER_GROUPS`] and
/// refuses controller-owned routing at one worker per group, because such a
/// group takes the single-thread scheduled arm and would never reach the
/// credit-driven path.
const WORKERS: u32 = 4;

/// Conversations in the corpus, each with [`TURNS`] authored turns. Uniform
/// deliberately — unlike the multi-turn fixture in the sibling file — so the
/// *virtual-history* turn caps are the only thing that can make two users send
/// different numbers of turns.
const CONVERSATIONS: usize = 8;

/// Authored turns per conversation. The corpus mean sets `session_lifetime`
/// (`mean - 1`), so four turns seeds the population with caps of 1, 2, and 3
/// turns plus one fresh user at the full four.
const TURNS: u32 = 4;

/// Simulated users. With [`RATE`] this makes `stagger = 1/rate = 250 ms` and
/// `turn_gap = users/rate = 1 s`, both far above any scheduling noise the
/// assertions below must tolerate.
const USERS: u32 = 4;

/// Aggregate request rate across the whole population, in requests/second.
const RATE: f64 = 4.0;

/// Per-user inter-turn gap implied by [`USERS`] and [`RATE`], in nanoseconds.
const TURN_GAP_NS: i64 = 1_000_000_000;

/// Smallest gap between two users' first turns (`1 / rate`), in nanoseconds.
const STAGGER_NS: i64 = 250_000_000;

/// Turn budget. At an aggregate 4 req/s this is roughly six seconds of run —
/// long enough for seeded users to retire and churn replacements to start,
/// without making the test slow.
const REQUESTS: u32 = 24;

/// Fixed seed. A user-centric run is multi-turn by definition, and
/// controller-owned multi-turn routing requires an authored one: the controller
/// reads each conversation's turn count from the corpus it composes itself.
const SEED: u32 = 20260917;

/// Write a uniform multi-turn corpus for the user-centric run.
fn write_dataset(dir: &std::path::Path) -> std::path::PathBuf {
    let mut lines = String::new();
    for session in 0..CONVERSATIONS {
        let turns: Vec<serde_json::Value> = (0..TURNS)
            .map(|turn| {
                serde_json::json!({
                    "text": format!("user session {session} turn {turn}: describe topic {session}"),
                    "output_length": 8,
                })
            })
            .collect();
        lines.push_str(
            &serde_json::json!({"session_id": format!("u{session}"), "turns": turns}).to_string(),
        );
        lines.push('\n');
    }
    let path = dir.join("user_centric.jsonl");
    std::fs::write(&path, lines).expect("write user-centric dataset");
    path
}

/// A single-phase `user_centric` centralized config.
///
/// No `concurrency`: controller-owned routing refuses a user-centric session cap
/// outright (that cap admits whole sessions, while the issuer's cap bounds
/// credits in flight per turn), and strict open-loop churn is the shape this
/// test is about.
fn config(url: &str, dataset: &std::path::Path) -> String {
    format!(
        "schemaVersion: \"2.0\"\n\
         randomSeed: {SEED}\n\
         benchmark:\n\
        \x20 models: [{DEFAULT_MODEL}]\n\
        \x20 endpoint:\n\
        \x20   urls: [\"{url}\"]\n\
        \x20   type: chat\n\
        \x20   streaming: true\n\
        \x20 dataset:\n\
        \x20   type: file\n\
        \x20   format: multi_turn\n\
        \x20   path: {}\n\
        \x20 phases:\n\
        \x20   - name: profiling\n\
        \x20     type: user_centric\n\
        \x20     users: {USERS}\n\
        \x20     rate: {RATE}\n\
        \x20     requests: {REQUESTS}\n\
        \x20 artifacts:\n\
        \x20   records:\n\
        \x20     - jsonl\n\
         \n\
         runtime:\n\
        \x20 workers: {WORKERS}\n\
        \x20 worker_groups: {WORKER_GROUPS}\n\
        \x20 dispatch: centralized\n\
        \x20 ui: none\n",
        dataset.display(),
    )
}

/// **The proof that a `user_centric` population is driven by the controller.**
///
/// Three assertions carry it, and each fails on a *different* regression:
///
/// 1. **Every session identity is one the controller minted.** The controller's
///    user-centric cursor names sessions `user-p{phase}-{id}`. A regression to
///    the autonomous path would carry the worker groups' own sampler ids, and a
///    regression to the ordinary sequential cursor would carry `session-{draw}`.
///    Neither matches, so this is the structural signal that the population
///    simulation ran *at the controller* rather than anywhere else.
/// 2. **Each user's turns are a full `turn_gap` apart.** That is the closed-loop
///    pacing contract: a user's next turn fires `users/rate` after that user's
///    own previous send, not as fast as the transport allows. A phase that
///    degraded to unpaced issuance would show millisecond gaps.
/// 3. **The users' first turns are staggered, not simultaneous.** That is the
///    virtual-history seeding: `1/rate` apart, so cache pressure begins at
///    steady state. A population seeded all at `t = 0` — which is what a
///    concurrency burst looks like — would show ~zero spread.
#[tokio::test]
async fn distributed_centralized_user_centric_runs_a_paced_simulated_population() {
    if cfg!(target_os = "macos") {
        return; // artifact e2es are flaky on macOS CI
    }
    let h = AIPerfHarness::new().await;
    let dir = tempfile::TempDir::new().unwrap();
    let dataset = write_dataset(dir.path());
    let cfg = dir.path().join("user_centric_centralized.yaml");
    std::fs::write(&cfg, config(&h.mock.url, &dataset)).expect("write user-centric config");
    let r = h.run_timeout(&format!("--config {}", cfg.display()), 240);

    assert!(
        r.success(),
        "distributed centralized user_centric run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    // Admitted as controller-owned, not quietly demoted to the autonomous path.
    assert!(
        r.stdout
            .contains("controller-owned routing: this controller issues every credit"),
        "the controller must have admitted controller-owned routing:\n{}",
        r.stdout
    );

    let records = r.artifacts.jsonl();
    assert_eq!(
        records.len(),
        REQUESTS as usize,
        "the controller's budget bounds turns, and every one must reach the merged artifact"
    );

    // Per session: (turn index, credit issue time), as the controller stamped
    // them — not values this test kept.
    let mut by_session: std::collections::BTreeMap<String, Vec<(u32, i64)>> = Default::default();
    for record in &records {
        let metadata = &record["metadata"];
        let session = metadata["x_correlation_id"]
            .as_str()
            .expect("record metadata carries x_correlation_id")
            .to_string();
        let turn = u32::try_from(
            metadata["turn_index"]
                .as_u64()
                .expect("record metadata carries turn_index"),
        )
        .expect("turn index fits u32");
        let issued = metadata["credit_issued_monotonic_ns"]
            .as_i64()
            .expect("a controller-issued credit carries its issue timestamp");
        by_session.entry(session).or_default().push((turn, issued));
    }

    // (1) Every session identity was minted by the controller's user-centric
    // cursor. `user-p0-` is that cursor's scheme for phase 0.
    for session in by_session.keys() {
        assert!(
            session.starts_with("user-p0-"),
            "session {session:?} was not minted by the controller's user-centric cursor; a run \
             that fell back to the autonomous path or to the ordinary sequential cursor would name \
             sessions differently. All sessions: {:?}",
            by_session.keys().collect::<Vec<_>>()
        );
    }

    // (2) Closed-loop pacing. Checked at 80% of the authored gap, which
    // tolerates scheduling noise while staying an order of magnitude above the
    // millisecond spacing an unpaced phase would produce.
    let floor_ns = TURN_GAP_NS * 4 / 5;
    let mut paced_continuations = 0usize;
    for (session, turns) in &by_session {
        let mut turns = turns.clone();
        turns.sort_by_key(|(turn, _)| *turn);
        for window in turns.windows(2) {
            let gap = window[1].1 - window[0].1;
            assert!(
                gap >= floor_ns,
                "{session} sent turn {} only {gap} ns after turn {} (floor {floor_ns} ns): a \
                 user-centric continuation must wait a full turn_gap after that user's own \
                 previous send, not fire as fast as the transport allows",
                window[1].0,
                window[0].0
            );
            paced_continuations += 1;
        }
    }
    // Non-vacuity: with no continuation anywhere, assertion (2) proved nothing.
    assert!(
        paced_continuations >= 2,
        "no user sent a paced continuation, so the closed-loop pacing assertion was vacuous; \
         sessions: {by_session:?}"
    );

    // (3) Virtual-history seeding staggers the users' first turns. The seeded
    // users take stagger slots 0..N, so their first sends span several
    // staggers; checked at one, to stay far from any timing edge while
    // remaining impossible for a simultaneously-seeded population to satisfy.
    let mut first_sends: Vec<i64> = by_session
        .values()
        .filter_map(|turns| {
            turns
                .iter()
                .find(|(turn, _)| *turn == 0)
                .map(|(_, issued)| *issued)
        })
        .collect();
    first_sends.sort_unstable();
    let seeded: Vec<i64> = first_sends.iter().copied().take(USERS as usize).collect();
    assert!(
        seeded.len() >= 2,
        "fewer than two users started, so the stagger assertion was vacuous: {first_sends:?}"
    );
    let spread = seeded.last().copied().unwrap_or(0) - seeded[0];
    assert!(
        spread >= STAGGER_NS,
        "the first {} users' first turns spanned only {spread} ns (expected at least one \
         {STAGGER_NS} ns stagger): a user-centric population is seeded across staggered virtual \
         ages, not all at once like a concurrency burst",
        seeded.len()
    );
}

/// Session pool authored on the capped variant: fewer slots than [`USERS`].
const SESSION_CAP: usize = 2;

/// A controller-owned `user_centric` phase honours an authored `concurrency`
/// as its session pool: a user holds a slot from its first turn to its last,
/// so at no instant do more than [`SESSION_CAP`] sessions span across the two
/// worker groups.
#[tokio::test]
async fn distributed_centralized_user_centric_honours_its_session_pool() {
    if cfg!(target_os = "macos") {
        return; // artifact e2es are flaky on macOS CI
    }
    let h = AIPerfHarness::new().await;
    let dir = tempfile::TempDir::new().unwrap();
    let dataset = write_dataset(dir.path());
    let cfg = dir.path().join("user_centric_session_pool.yaml");
    let body = config(&h.mock.url, &dataset).replace(
        &format!("      requests: {REQUESTS}\n"),
        &format!("      requests: {REQUESTS}\n      concurrency: {SESSION_CAP}\n"),
    );
    assert!(
        body.contains(&format!("concurrency: {SESSION_CAP}")),
        "{body}"
    );
    std::fs::write(&cfg, body).expect("write user-centric session-pool config");
    let r = h.run_timeout(&format!("--config {}", cfg.display()), 300);
    assert!(
        r.success(),
        "distributed centralized user_centric session-pool run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    let logs = format!("{}{}", r.stdout, r.stderr);
    assert!(
        logs.contains("controller-owned routing: this controller issues every credit"),
        "the controller must have admitted controller-owned routing:\n{logs}"
    );

    let records = r.artifacts.jsonl();
    assert_eq!(records.len(), REQUESTS as usize);
    // Per session: the span from its first credit to its last. A slot is held
    // at least over that span, so the spans may overlap at most SESSION_CAP deep.
    let mut spans: std::collections::BTreeMap<String, (i64, i64)> = Default::default();
    for record in &records {
        let metadata = &record["metadata"];
        let session = metadata["x_correlation_id"].as_str().unwrap().to_owned();
        let issued = metadata["credit_issued_monotonic_ns"]
            .as_i64()
            .expect("a controller-issued credit carries its issue timestamp");
        let span = spans.entry(session).or_insert((issued, issued));
        span.0 = span.0.min(issued);
        span.1 = span.1.max(issued);
    }
    let mut events: Vec<(i64, i32)> = spans
        .values()
        .flat_map(|(start, end)| [(*start, 1), (*end, -1)])
        .collect();
    // Ends sort before starts at the same instant: a released slot is reusable.
    events.sort_by_key(|(at, delta)| (*at, *delta));
    let mut open = 0i32;
    let mut deepest = 0i32;
    for (_, delta) in events {
        open += delta;
        deepest = deepest.max(open);
    }
    assert!(
        deepest as usize <= SESSION_CAP,
        "{deepest} sessions overlapped, past the authored session pool of {SESSION_CAP}: {spans:?}"
    );
    assert!(
        spans.len() > SESSION_CAP,
        "only {} sessions ran, so the pool was never contended: {spans:?}",
        spans.len()
    );
}
