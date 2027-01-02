// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Isolated native process proof for dataset build progress diagnostics.

use aiperf_workloads::dataset::runtime_dataset::probe_build_progress as report_build_progress;

/// A stage emits no INFO line, exactly one completion line at
/// DEBUG, 5% ticks at DEBUG, and per-conversation detail at TRACE — for small builds
/// (step collapses to 1) and large ones alike.
///
/// The capture runs in a CHILD PROCESS (this test binary re-invoked with
/// the env flag below): the process boundary is the only definitive
/// defense against the tracing per-callsite interest race. In-process, a
/// sibling test can hold a Rebuilder::JustOne obtained BEFORE this
/// test's dispatches exist (JustOne holds no registry lock —
/// tracing-core 0.1.36 callsite.rs:534-548, locked in Cargo.lock),
/// compute Interest::never under the no-op default, get preempted
/// before callsite.set_interest (which lands only after for_each
/// returns — :490-506), and resume mid-capture, overwriting healthy
/// interest; no in-process handle count can drain that in-flight
/// computation. In the child the subscriber is the GLOBAL default:
/// set_global_default's Dispatch::new rebuilds every already-registered
/// callsite against the registry (dispatcher.rs:472-479 ->
/// callsite.rs:483-487), every later registration consults the global
/// via get_default's fallback (:379-387), and --exact guarantees no
/// sibling test exists in that process at all.
#[test]
fn build_progress_completion_is_one_debug_line_per_stage() {
    const CHILD_ENV: &str = "AIPERF_DATASET_BUILD_PROGRESS_CHILD";
    if std::env::var_os(CHILD_ENV).is_some() {
        // Child: the global default is the ONLY subscriber this process
        // ever consults. Write to STDERR, never stdout: the harness
        // prints "test <name> ... " without a newline before the body
        // runs, which would glue the first captured line onto that
        // prefix on stdout; stderr carries only this subscriber.
        let subscriber = tracing_subscriber::fmt()
            .with_writer(std::io::stderr)
            .with_ansi(false)
            .with_target(false)
            .without_time()
            .with_max_level(tracing::Level::TRACE)
            .finish();
        tracing::subscriber::set_global_default(subscriber)
            .expect("child installs the global default subscriber");
        // Small build: per-conversation progress must never reach INFO.
        for done in 1..=6 {
            report_build_progress("synthetic", done, 6);
        }
        // Large build: tick at 5% steps, completion at total.
        for done in [1, 5_000, 10_000, 100_000] {
            report_build_progress("body plans", done, 100_000);
        }
        return;
    }

    // Parent: re-run this exact test in a fresh process and assert on
    // its stderr (the child's subscriber stream). --nocapture bypasses
    // the harness's output capture so the fmt writes reach the real
    // pipes. The child is bounded work; reap it (kill + wait) before
    // panicking if it ever wedges.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let _entered = runtime.enter();
    let mut child = tokio::process::Command::new(std::env::current_exe().expect("test binary"))
        .args([
            "--exact",
            &format!(
                "{}::build_progress_completion_is_one_debug_line_per_stage",
                module_path!().split_once("::").expect("qualified module").1
            ),
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD_ENV, "1")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn build-progress capture child");
    // The child is real OS work, so this watchdog remains live. Await its
    // exit and drain both pipes concurrently rather than polling on fixed sleeps.
    let (status, stdout, stderr) = runtime.block_on(async {
        use tokio::io::AsyncReadExt;
        let mut stdout = String::new();
        let mut stderr = String::new();
        let mut out = child.stdout.take().expect("piped child stdout");
        let mut err = child.stderr.take().expect("piped child stderr");
        let captured = tokio::time::timeout(std::time::Duration::from_secs(60), async {
            tokio::join!(
                child.wait(),
                out.read_to_string(&mut stdout),
                err.read_to_string(&mut stderr)
            )
        })
        .await;
        let (status, out_read, err_read) = match captured {
            Ok(captured) => captured,
            Err(_) => {
                let _ = child.kill().await;
                let _ = child.wait().await;
                panic!("build-progress capture child exceeded the 60s deadline");
            }
        };
        out_read.expect("read child stdout");
        err_read.expect("read child stderr");
        (status.expect("wait capture child"), stdout, stderr)
    });
    assert!(
        status.success(),
        "capture child failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    // The captured log stream is the child's stderr (see the child
    // branch); stdout is harness chatter only and never asserted on.
    let output = stderr;

    // Severity labels render padded to five columns: ` INFO ...` is
    // left-padded with a space; `DEBUG ...`/`TRACE ...` fill the width.
    assert!(
        !output.lines().any(|line| line.starts_with(" INFO ")),
        "no INFO dataset build progress:\n{output}"
    );
    let completion_lines: Vec<&str> = output
        .lines()
        .filter(|line| {
            line.starts_with("DEBUG ")
                && (line.contains("done=6 total=6") || line.contains("done=100000 total=100000"))
        })
        .collect();
    assert_eq!(
        completion_lines.len(),
        2,
        "one DEBUG completion line per stage:\n{output}"
    );
    assert!(
        completion_lines[0].contains("dataset build progress")
            && completion_lines[0].contains("synthetic"),
        "{output}"
    );
    assert!(
        completion_lines[1].contains("dataset build progress")
            && completion_lines[1].contains("body plans"),
        "{output}"
    );
    // 5% ticks are DEBUG too — including every intermediate line
    // of the small build, whose step collapses to 1.
    assert!(
        output
            .lines()
            .any(|line| line.starts_with("DEBUG ") && line.contains("done=1 total=6")),
        "{output}"
    );
    assert!(
        output
            .lines()
            .any(|line| line.starts_with("DEBUG ") && line.contains("done=5000 total=100000")),
        "{output}"
    );
    // Per-conversation detail off a tick boundary is TRACE-only.
    assert!(
        output
            .lines()
            .any(|line| line.starts_with("TRACE ") && line.contains("done=1 total=100000")),
        "{output}"
    );
}
