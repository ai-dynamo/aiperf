// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(unix)]
use crate::common;

#[cfg(unix)]
use std::io::Read;
#[cfg(unix)]
use std::process::{Command, Output, Stdio};
#[cfg(unix)]
use std::time::{Duration, Instant};

#[cfg(unix)]
use common::{AIPerfHarness, default_tokenizer, exec_binary};

#[cfg(unix)]
use nix::sys::signal::{Signal, kill};
#[cfg(unix)]
use nix::unistd::Pid;
#[cfg(unix)]
use std::os::unix::process::CommandExt;

#[cfg(unix)]
fn run_with_timeout(command: &mut Command) -> Output {
    command.process_group(0);
    command.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = command.spawn().expect("start SLURM simulator");
    let mut stdout = child.stdout.take().expect("capture simulator stdout");
    let mut stderr = child.stderr.take().expect("capture simulator stderr");
    let stdout_reader = std::thread::spawn(move || {
        let mut output = Vec::new();
        stdout
            .read_to_end(&mut output)
            .expect("read simulator stdout");
        output
    });
    let stderr_reader = std::thread::spawn(move || {
        let mut output = Vec::new();
        stderr
            .read_to_end(&mut output)
            .expect("read simulator stderr");
        output
    });
    let deadline_after = crate::common::scaled_deadline(Duration::from_secs(90));
    let deadline = Instant::now() + deadline_after;
    let status = loop {
        if let Some(status) = child.try_wait().expect("poll SLURM simulator") {
            break status;
        }
        if Instant::now() >= deadline {
            let process_group = Pid::from_raw(-(child.id() as i32));
            kill(process_group, Signal::SIGTERM).expect("terminate timed-out SLURM simulator");
            let grace_deadline = Instant::now() + Duration::from_secs(5);
            let _termination_status = loop {
                if let Some(status) = child.try_wait().expect("poll terminating simulator") {
                    break status;
                }
                if Instant::now() >= grace_deadline {
                    kill(process_group, Signal::SIGKILL)
                        .expect("force-terminate timed-out SLURM simulator");
                    break child.wait().expect("reap timed-out SLURM simulator");
                }
                std::thread::sleep(Duration::from_millis(50));
            };
            let stdout = stdout_reader.join().expect("join simulator stdout reader");
            let stderr = stderr_reader.join().expect("join simulator stderr reader");
            panic!(
                "SLURM simulator exceeded its {}-second deadline:\nstdout:\n{}\nstderr:\n{}",
                deadline_after.as_secs(),
                String::from_utf8_lossy(&stdout),
                String::from_utf8_lossy(&stderr),
            );
        }
        std::thread::sleep(Duration::from_millis(50));
    };

    Output {
        status,
        stdout: stdout_reader.join().expect("join simulator stdout reader"),
        stderr: stderr_reader.join().expect("join simulator stderr reader"),
    }
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn slurm_simulator_completes_without_python() {
    let harness = AIPerfHarness::new().await;
    let work = tempfile::tempdir().expect("create SLURM simulator work directory");
    let unavailable_python = work.path().join("python-is-unavailable");
    let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/slurm_sim.sh");
    let endpoint = harness.mock.url.clone();
    let binary = exec_binary();
    let controller_port = available_controller_port();
    let output = tokio::task::spawn_blocking(move || {
        let mut command = Command::new("bash");
        command
            .arg(script)
            .env("AIPERF_SLURM_SIM_BIN", binary)
            .env(
                "AIPERF_SLURM_SIM_CONTROLLER_PORT",
                controller_port.port().to_string(),
            )
            .env("AIPERF_SLURM_SIM_URL", endpoint)
            .env("AIPERF_SLURM_SIM_WORK", work.path())
            .env("AIPERF_SLURM_SIM_MODEL", default_tokenizer())
            .env("AIPERF_SLURM_SIM_TOKENIZER", default_tokenizer())
            .env("AIPERF_SLURM_SIM_INSPECT_REPORT", "0")
            .env("AIPERF_PYTHON", unavailable_python);
        run_with_timeout(&mut command)
    })
    .await
    .expect("join SLURM simulator task");

    assert!(
        output.status.success(),
        "SLURM simulator failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("===== REPORT FOUND ====="),
        "SLURM simulator did not produce its merged report:\nstdout:\n{}",
        String::from_utf8_lossy(&output.stdout),
    );
}

#[cfg(unix)]
fn available_controller_port() -> SimulatorPortLease {
    for _ in 0..32 {
        let listener =
            std::net::TcpListener::bind("127.0.0.1:0").expect("select simulator controller port");
        let port = listener.local_addr().expect("controller port").port();
        let claim = std::env::temp_dir().join(format!("aiperf-slurm-simulator-port-{port}"));
        match std::fs::create_dir(&claim) {
            Ok(()) => return SimulatorPortLease { port, claim },
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => panic!("claim simulator port: {error}"),
        }
    }
    panic!("no uncontended simulator controller port");
}

// The node-wide claim prevents cooperative simulator processes from selecting
// the same port between selection and bind. It cannot exclude unrelated
// listeners: this shell fixture does not plumb AIPerf's existing inherited-
// listener descriptors through its SLURM/frontend launch path.
#[cfg(unix)]
struct SimulatorPortLease {
    port: u16,
    claim: std::path::PathBuf,
}

#[cfg(unix)]
impl SimulatorPortLease {
    fn port(&self) -> u16 {
        self.port
    }
}

#[cfg(unix)]
impl Drop for SimulatorPortLease {
    fn drop(&mut self) {
        if let Err(error) = std::fs::remove_dir(&self.claim) {
            eprintln!("could not release simulator port claim: {error}");
        }
    }
}

#[cfg(unix)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum TerminalCase {
    Complete,
    Timeout,
    Error,
    Cancel,
}

#[cfg(unix)]
async fn check_terminal_scratch_lifetime(mode: TerminalCase, controller_host: Option<String>) {
    let timeout = mode == TerminalCase::Timeout;
    let expects_http_shipping = controller_host.is_some();
    let harness = AIPerfHarness::new().await;
    let work = tempfile::tempdir().expect("terminal gate work directory");
    let gate = work.path().join("gate");
    std::fs::create_dir(&gate).expect("terminal gate directory");
    let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/slurm_sim.sh");
    let endpoint = harness.mock.url.clone();
    let binary = exec_binary();
    let controller_port = available_controller_port();
    let work_path = work.path().to_path_buf();
    let command_gate = gate.clone();
    let task = tokio::task::spawn_blocking(move || {
        let mut command = Command::new("bash");
        command
            .arg(script)
            .env("AIPERF_SLURM_SIM_BIN", binary)
            .env(
                "AIPERF_SLURM_SIM_CONTROLLER_PORT",
                controller_port.port().to_string(),
            )
            .env("AIPERF_SLURM_SIM_URL", endpoint)
            .env("AIPERF_SLURM_SIM_WORK", &work_path)
            .env("AIPERF_SLURM_SIM_MODEL", default_tokenizer())
            .env("AIPERF_SLURM_SIM_TOKENIZER", default_tokenizer())
            .env("AIPERF_SLURM_SIM_INSPECT_REPORT", "0")
            .env("AIPERF_PYTHON", work_path.join("python-is-unavailable"))
            .env("AIPERF_LOG", "debug")
            .env("AIPERF_E2E_FAULTS", "1")
            .env("AIPERF_E2E_WORKER_TERMINAL_GATE", command_gate)
            .env(
                "AIPERF_E2E_CONTROLLER_TERMINAL_OUTCOME",
                match mode {
                    TerminalCase::Error => "error",
                    TerminalCase::Cancel => "cancel",
                    TerminalCase::Timeout => "timeout",
                    TerminalCase::Complete => "",
                },
            )
            .env(
                "AIPERF_SLURM_SIM_CONTROLLER_HOST",
                controller_host.unwrap_or_else(|| "127.0.0.1".into()),
            )
            .env_remove("AIPERF_CONTROLLER_ARTIFACT_BIND")
            .env_remove("AIPERF_DISTRIBUTED_ARTIFACT_PORT")
            .env_remove("AIPERF_DISTRIBUTED_ARTIFACT_ADDR")
            .env(
                "AIPERF_DISTRIBUTED_FINALIZE_TIMEOUT_SECS",
                if timeout { "0" } else { "30" },
            );
        run_with_timeout(&mut command)
    });
    let ready = gate.join("ready-0");
    tokio::time::timeout(
        crate::common::scaled_deadline(Duration::from_secs(60)),
        async {
            while !ready.is_file() || !gate.join("ready-1").is_file() {
                assert!(
                    !task.is_finished(),
                    "simulator ended before its post-partition gate"
                );
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        },
    )
    .await
    .expect("worker reaches post-partition gate");
    let artifact_dir = std::path::PathBuf::from(
        std::fs::read_to_string(&ready).expect("gated artifact directory"),
    );
    if mode != TerminalCase::Complete {
        tokio::time::timeout(
            crate::common::scaled_deadline(Duration::from_secs(30)),
            async {
                while !gate.join("controller-ready").is_file()
                    || !work.path().join("controller.pid").is_file()
                {
                    assert!(
                        !task.is_finished(),
                        "controller did not reach cancellation gate"
                    );
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            },
        )
        .await
        .expect("controller parked after partition collection");
        if mode == TerminalCase::Cancel {
            let pid = std::fs::read_to_string(work.path().join("controller.pid"))
                .expect("controller pid")
                .trim()
                .parse::<i32>()
                .expect("numeric controller pid");
            kill(Pid::from_raw(pid), Signal::SIGINT).expect("cancel real controller process");
            tokio::time::timeout(
                crate::common::scaled_deadline(Duration::from_secs(30)),
                async {
                    loop {
                        let log = std::fs::read_to_string(work.path().join("controller.log"))
                            .unwrap_or_default();
                        if log.contains("all worker groups acknowledged cancellation") {
                            break;
                        }
                        assert!(
                            !task.is_finished(),
                            "controller did not acknowledge cancellation"
                        );
                        tokio::time::sleep(Duration::from_millis(10)).await;
                    }
                },
            )
            .await
            .expect("real cancellation branch acknowledges worker drain");
        }
        std::fs::write(gate.join("controller-release"), b"release")
            .expect("arm controller outcome after both writers are parked");
    }
    if !timeout {
        tokio::time::timeout(
            crate::common::scaled_deadline(Duration::from_secs(30)),
            async {
                loop {
                    let log = std::fs::read_to_string(work.path().join("controller.log"))
                        .unwrap_or_default();
                    if log.contains("waiting for worker group finalization") {
                        break;
                    }
                    assert!(
                        !task.is_finished(),
                        "simulator ended before controller cleanup barrier"
                    );
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            },
        )
        .await
        .expect("controller enters cleanup barrier");
        // The worker is parked, not merely slowed by a favorable CPU schedule.
        // Observe the cleanup boundary while its final scratch write is pending.
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(
            artifact_dir.is_dir(),
            "controller removed a live writer's scratch"
        );
        assert!(
            !task.is_finished(),
            "controller completed before finalization"
        );
        std::fs::write(gate.join("release"), b"release").expect("release terminal writer");
    } else {
        tokio::time::timeout(
            crate::common::scaled_deadline(Duration::from_secs(30)),
            async {
                loop {
                    let log = std::fs::read_to_string(work.path().join("controller.log"))
                        .unwrap_or_default();
                    if log.contains(
                        "retaining controller sources after incomplete worker group teardown",
                    ) {
                        break;
                    }
                    assert!(
                        !task.is_finished(),
                        "controller exited without retaining pending scratch"
                    );
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            },
        )
        .await
        .expect("missing finalization retains scratch before worker release");
        assert!(
            artifact_dir.is_dir(),
            "finalize deadline removed pending scratch"
        );
        std::fs::write(gate.join("release"), b"release")
            .expect("release writer after retention decision");
    }
    let output = task.await.expect("join gated simulator");
    let controller_log =
        std::fs::read_to_string(work.path().join("controller.log")).expect("controller log");
    if timeout {
        assert!(
            !output.status.success(),
            "missing finalization must not report success"
        );
        assert!(
            controller_log
                .contains("retaining controller sources after incomplete worker group teardown"),
            "{controller_log}"
        );
        assert!(
            artifact_dir.is_dir(),
            "timeout deleted pending terminal writer's scratch"
        );
        std::fs::write(artifact_dir.join("late-terminal-write"), b"still writable")
            .expect("retained scratch accepts late terminal write");
        std::fs::remove_dir_all(artifact_dir.parent().expect("scratch root"))
            .expect("remove retained test scratch");
    } else {
        assert_eq!(
            output.status.success(),
            mode == TerminalCase::Complete,
            "unexpected gated simulator outcome:\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        if mode == TerminalCase::Error {
            assert!(
                controller_log.contains("injected controller post-partition failure"),
                "{controller_log}"
            );
        }
        if mode == TerminalCase::Cancel {
            // The contract: a cancelled run is not a
            // failure — it exits 130 with the cancelled-early presentation and
            // NO `AIPerf run failed:` line (that print is failure-only).
            assert!(
                controller_log.contains("cancelled early"),
                "typed cancellation presentation missing: {controller_log}"
            );
            assert!(
                !controller_log
                    .lines()
                    .any(|line| line.starts_with("AIPerf run failed:")),
                "cancelled run must not be presented as a failure: {controller_log}"
            );
        }
        assert!(
            controller_log.contains("worker group finalized"),
            "missing CLI terminal finalization: {controller_log}"
        );
        if mode == TerminalCase::Complete {
            let report: serde_json::Value = serde_json::from_slice(
                &std::fs::read(work.path().join("artifacts/aiperf-v2.json")).unwrap(),
            )
            .unwrap();
            assert_eq!(
                report["metrics"]["request_count"]["series"][0]["stats"]["total"].as_f64(),
                Some(40.0),
                "{report}"
            );
            if expects_http_shipping {
                let inputs: serde_json::Value = serde_json::from_slice(
                    &std::fs::read(work.path().join("artifacts/inputs.json")).unwrap(),
                )
                .unwrap();
                assert!(!inputs.is_null(), "raw shipped inputs must survive merge");
                for rank in [1, 2] {
                    let log = std::fs::read_to_string(
                        work.path().join(format!("worker-group-{rank}.log")),
                    )
                    .unwrap();
                    assert!(
                        log.contains("shipped authenticated HTTP artifacts"),
                        "rank {rank} did not complete HTTP transfer: {log}"
                    );
                    assert!(
                        !log.contains("shipped_files=0"),
                        "rank {rank} shipped no artifact bodies: {log}"
                    );
                }
            }
        }
        assert!(
            !artifact_dir.exists(),
            "completed run did not release scratch"
        );
    }
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn slurm_terminal_writes_precede_controller_scratch_release() {
    check_terminal_scratch_lifetime(TerminalCase::Complete, None).await;
}

#[cfg(all(unix, debug_assertions))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn slurm_missing_finalization_retains_controller_scratch() {
    check_terminal_scratch_lifetime(TerminalCase::Timeout, None).await;
}

#[cfg(all(unix, debug_assertions))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn slurm_controller_error_preserves_pending_terminal_writes() {
    check_terminal_scratch_lifetime(TerminalCase::Error, None).await;
}

#[cfg(all(unix, debug_assertions))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn slurm_controller_cancel_preserves_pending_terminal_writes() {
    check_terminal_scratch_lifetime(TerminalCase::Cancel, None).await;
}

#[cfg(target_os = "linux")]
fn first_routable_ipv4() -> Option<String> {
    // `hostname -I` without the external binary (absent on minimal
    // environments): enumerate interface addresses directly.
    let mut addrs: *mut libc::ifaddrs = std::ptr::null_mut();
    if unsafe { libc::getifaddrs(&mut addrs) } != 0 {
        return None;
    }
    let mut found = None;
    let mut current = addrs;
    while !current.is_null() {
        let ifa = unsafe { &*current };
        if !ifa.ifa_addr.is_null()
            && unsafe { (*ifa.ifa_addr).sa_family } == libc::AF_INET as libc::sa_family_t
        {
            let sin = unsafe { &*(ifa.ifa_addr.cast::<libc::sockaddr_in>()) };
            let ip = std::net::Ipv4Addr::from(u32::from_be(sin.sin_addr.s_addr));
            if !ip.is_loopback() {
                found = Some(ip.to_string());
                break;
            }
        }
        current = ifa.ifa_next;
    }
    unsafe { libc::freeifaddrs(addrs) };
    found
}

#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn slurm_same_node_routable_controller_preserves_terminal_writes() {
    let host =
        first_routable_ipv4().expect("SLURM co-location fixture needs a routable IPv4 interface");
    check_terminal_scratch_lifetime(TerminalCase::Complete, Some(host)).await;
}
