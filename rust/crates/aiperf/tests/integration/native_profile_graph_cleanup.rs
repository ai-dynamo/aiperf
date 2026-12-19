// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public profile-parent and launcher cleanup with actual child process evidence.
//! Linux process evidence and real-clock deadlines run in the exact serial tier.

#![cfg(target_os = "linux")]

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{Read, Write};
#[cfg(feature = "distributed")]
use std::os::fd::AsFd;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::fs::MetadataExt;
#[cfg(feature = "distributed")]
use std::os::unix::process::CommandExt;
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{ExitStatus, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use axum::{Json, Router, response::IntoResponse};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde::Serialize;
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::sync::{oneshot, watch};

const START: &str = "AIPerf run started";
const COMPLETED: &str = "Native AIPerf run completed";
const EOF_ERROR: &str = "native execution child closed stdout before run_terminal";
/// The fixture authors `artifacts.prefix = "parent_cleanup"`, so the
/// authoritative report is stem-derived rather than the default name.
const REPORT_NAME: &str = "parent_cleanup_aiperf-v2.json";
const FINAL_FILES: [&str; 5] = [
    REPORT_NAME,
    "parent_cleanup.json",
    "parent_cleanup.csv",
    ".aiperf_results_ready.json",
    ".aiperf_artifact_ownership.json",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Action {
    Interrupt,
    Terminate,
    KillParent,
    KillEngine,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
struct Executable {
    dev: u64,
    ino: u64,
}

fn executable(path: impl AsRef<Path>) -> Result<Executable> {
    let metadata = fs::metadata(path)?;
    Ok(Executable {
        dev: metadata.dev(),
        ino: metadata.ino(),
    })
}

#[derive(Clone, Debug, Serialize)]
struct Process {
    pid: u32,
    parent: u32,
    group: u32,
    start_ticks: u64,
    state: char,
    executable: Option<Executable>,
    argv: Vec<String>,
}

fn bounded_file(path: impl AsRef<Path>, limit: u64) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path.as_ref())?
        .take(limit + 1)
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= limit,
        "{} exceeds capture bound",
        path.as_ref().display()
    );
    Ok(bytes)
}

fn process(pid: u32) -> Result<Option<Process>> {
    let stat = match fs::read_to_string(format!("/proc/{pid}/stat")) {
        Ok(stat) => stat,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let (_, tail) = stat
        .rsplit_once(')')
        .context("process stat lacks comm terminator")?;
    let fields: Vec<_> = tail.split_whitespace().collect();
    ensure!(fields.len() > 19, "short process stat for {pid}");
    let state = fields[0].chars().next().context("missing process state")?;
    // Zombies still have a process instance even though /proc/PID/exe is gone.
    let image = match executable(format!("/proc/{pid}/exe")) {
        Ok(image) => Some(image),
        Err(error)
            if error
                .downcast_ref::<std::io::Error>()
                .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound)
                || state == 'Z'
                || !Path::new(&format!("/proc/{pid}")).exists() =>
        {
            None
        }
        Err(error) => return Err(error),
    };
    let argv = match bounded_file(format!("/proc/{pid}/cmdline"), 64 * 1024) {
        Ok(bytes) => bytes
            .split(|byte| *byte == 0)
            .filter(|part| !part.is_empty())
            .map(|part| String::from_utf8(part.to_vec()).context("non-UTF8 owned argv"))
            .collect::<Result<Vec<_>>>()?,
        Err(error)
            if error
                .downcast_ref::<std::io::Error>()
                .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound)
                || state == 'Z'
                || !Path::new(&format!("/proc/{pid}")).exists() =>
        {
            Vec::new()
        }
        Err(error) => return Err(error),
    };
    Ok(Some(Process {
        pid,
        parent: fields[1].parse()?,
        group: fields[2].parse()?,
        start_ticks: fields[19].parse()?,
        state,
        executable: image,
        argv,
    }))
}

struct Target {
    process: Process,
    fd: OwnedFd,
}

impl Target {
    fn open(pid: u32, parent: u32, image: Executable, marker: &str) -> Result<Self> {
        let before = process(pid)?.context("owned process disappeared before pidfd open")?;
        ensure!(
            before.parent == parent
                && before.executable == Some(image)
                && before.argv.iter().any(|arg| arg == marker)
                && before.state != 'Z',
            "unexpected owned process: {before:?}"
        );
        // SAFETY: pidfd_open takes an integer PID and zero flags, no pointers.
        let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
        ensure!(
            fd >= 0,
            "pidfd_open({pid}): {}",
            std::io::Error::last_os_error()
        );
        // SAFETY: successful pidfd_open returned this exclusively owned fd.
        let fd = unsafe { OwnedFd::from_raw_fd(i32::try_from(fd)?) };
        let after = process(pid)?.context("owned process disappeared during pidfd open")?;
        ensure!(
            before.start_ticks == after.start_ticks
                && after.parent == parent
                && after.executable == Some(image)
                && after.argv == before.argv
                && after.state != 'Z',
            "owned process identity changed while pinning PID {pid}"
        );
        Ok(Self { process: after, fd })
    }

    fn signal(&self, signal: i32) -> Result<()> {
        // SAFETY: fd is a live pidfd; a null siginfo and zero flags request the
        // ordinary signal. The descriptor cannot retarget a recycled PID.
        let result = unsafe {
            libc::syscall(
                libc::SYS_pidfd_send_signal,
                self.fd.as_raw_fd(),
                signal,
                std::ptr::null::<libc::siginfo_t>(),
                0,
            )
        };
        ensure!(
            result == 0,
            "pidfd signal {signal} to {}: {}",
            self.process.pid,
            std::io::Error::last_os_error()
        );
        Ok(())
    }

    fn gone(&self) -> Result<bool> {
        Ok(process(self.process.pid)?
            .is_none_or(|observed| observed.start_ticks != self.process.start_ticks))
    }

    #[cfg(any(feature = "distributed", feature = "eval-kubernetes"))]
    fn alive(&self) -> Result<bool> {
        Ok(process(self.process.pid)?.is_some_and(|observed| {
            observed.start_ticks == self.process.start_ticks && observed.state != 'Z'
        }))
    }

    /// Wait until the whole pinned thread group has exited.
    ///
    /// A pidfd becomes readable once every thread of the process has exited,
    /// which is after the kernel reparented its children. From then on the
    /// process can no longer `wait` on (and so steal the status of) a child.
    #[cfg(feature = "distributed")]
    async fn exited(&self, limit: Duration) -> Result<()> {
        // SAFETY: the registered BorrowedFd borrows this Target's owned pidfd,
        // so it stays open and refers to the same pidfd for the AsyncFd's
        // whole (lexically shorter) lifetime and always returns the same fd.
        let fd = unsafe {
            tokio::io::unix::AsyncFd::register_with_interest(
                self.fd.as_fd(),
                tokio::io::Interest::READABLE,
            )
        }
        .map_err(std::io::Error::from)?;
        let _exited = tokio::time::timeout(limit, fd.readable())
            .await
            .with_context(|| format!("process {} did not exit", self.process.pid))??;
        Ok(())
    }
}

#[cfg(feature = "distributed")]
fn cleanup_exact_process(process: &Process, fd: &OwnedFd) {
    // SAFETY: the pidfd addresses only this exact fixture process.
    let _ = unsafe {
        libc::syscall(
            libc::SYS_pidfd_send_signal,
            fd.as_raw_fd(),
            libc::SIGKILL,
            std::ptr::null::<libc::siginfo_t>(),
            0,
        )
    };
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let mut status = 0;
        // SAFETY: reap only this exact fixture PID; ECHILD means the explicit
        // proof path already reaped it and must not be treated as a failure.
        let waited = unsafe { libc::waitpid(process.pid as i32, &mut status, libc::WNOHANG) };
        if waited == process.pid as i32 {
            break;
        }
        if waited < 0 {
            let error = std::io::Error::last_os_error();
            if error.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            break;
        }
        if Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[cfg(feature = "distributed")]
struct FixtureChild {
    child: std::process::Child,
    pidfd: OwnedFd,
}

#[cfg(feature = "distributed")]
impl FixtureChild {
    fn new(child: std::process::Child) -> Self {
        // SAFETY: pidfd_open takes an integer PID and zero flags, no pointers.
        let pidfd = unsafe { libc::syscall(libc::SYS_pidfd_open, child.id(), 0) };
        assert!(
            pidfd >= 0,
            "pidfd_open fixture {}: {}",
            child.id(),
            std::io::Error::last_os_error()
        );
        // SAFETY: successful pidfd_open returned this exclusively owned fd.
        let pidfd = unsafe { OwnedFd::from_raw_fd(i32::try_from(pidfd).unwrap()) };
        Self { child, pidfd }
    }

    fn id(&self) -> u32 {
        self.child.id()
    }

    fn try_wait(&mut self) -> std::io::Result<Option<ExitStatus>> {
        self.child.try_wait()
    }

    fn kill(&mut self) -> std::io::Result<()> {
        // SAFETY: the pidfd cannot retarget a recycled PID after external reaping.
        let result = unsafe {
            libc::syscall(
                libc::SYS_pidfd_send_signal,
                self.pidfd.as_raw_fd(),
                libc::SIGKILL,
                std::ptr::null::<libc::siginfo_t>(),
                0,
            )
        };
        if result == 0 {
            Ok(())
        } else {
            Err(std::io::Error::last_os_error())
        }
    }

    fn wait(&mut self) -> std::io::Result<ExitStatus> {
        self.child.wait()
    }
}

#[cfg(feature = "distributed")]
impl Drop for FixtureChild {
    fn drop(&mut self) {
        let _ = self.kill();
        let _ = self.child.wait();
    }
}

#[cfg(feature = "distributed")]
struct ExactChildGuard {
    process: Process,
    fd: OwnedFd,
}

#[cfg(feature = "distributed")]
impl ExactChildGuard {
    fn from_pid(pid: u32, parent: u32) -> Result<Self> {
        let before = process(pid)?.context("fixture child disappeared before pidfd guard")?;
        ensure!(
            before.parent == parent,
            "fixture child has unexpected parent"
        );
        // SAFETY: pidfd_open takes an integer PID and zero flags, no pointers.
        let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
        ensure!(
            fd >= 0,
            "pidfd_open fixture {pid}: {}",
            std::io::Error::last_os_error()
        );
        // SAFETY: successful pidfd_open returned this exclusively owned fd.
        let fd = unsafe { OwnedFd::from_raw_fd(i32::try_from(fd)?) };
        let after = process(pid)?.context("fixture child disappeared during pidfd guard")?;
        ensure!(
            before.start_ticks == after.start_ticks && after.parent == parent,
            "fixture child identity changed while guarding"
        );
        Ok(Self { process: after, fd })
    }

    fn from_child(child: &FixtureChild) -> Self {
        Self::from_pid(child.id(), std::process::id()).unwrap()
    }
}

#[cfg(feature = "distributed")]
impl Drop for ExactChildGuard {
    fn drop(&mut self) {
        cleanup_exact_process(&self.process, &self.fd);
    }
}

#[cfg(feature = "distributed")]
struct ControllerFixtureGuard {
    controller: ExactChildGuard,
}

#[cfg(feature = "distributed")]
impl ControllerFixtureGuard {
    fn from_child(child: &FixtureChild) -> Self {
        Self {
            controller: ExactChildGuard::from_child(child),
        }
    }
}

#[cfg(feature = "distributed")]
impl Drop for ControllerFixtureGuard {
    fn drop(&mut self) {
        let controller_pid = self.controller.process.pid;
        cleanup_exact_process(&self.controller.process, &self.controller.fd);
        let mut candidates = BTreeSet::new();
        if let Ok(pids) = child_pids(controller_pid) {
            candidates.extend(pids);
        }
        if let Ok(pids) = child_pids(std::process::id()) {
            candidates.extend(pids);
        }
        let mut direct = Vec::new();
        for pid in candidates {
            let observed = match process(pid) {
                Ok(Some(observed)) if observed.group == controller_pid => observed,
                _ => continue,
            };
            if let Ok(worker) = ExactChildGuard::from_pid(pid, observed.parent) {
                direct.push(worker);
            }
        }
        for worker in &direct {
            // SAFETY: each descriptor pins one exact member of this fixture's
            // process group, whether it is still under the controller or adopted.
            let _ = unsafe {
                libc::syscall(
                    libc::SYS_pidfd_send_signal,
                    worker.fd.as_raw_fd(),
                    libc::SIGKILL,
                    std::ptr::null::<libc::siginfo_t>(),
                    0,
                )
            };
        }
        for worker in &direct {
            cleanup_exact_process(&worker.process, &worker.fd);
        }
    }
}

#[cfg(feature = "distributed")]
fn open_target_when_ready(child: &FixtureChild, image: Executable, marker: &str) -> Target {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match Target::open(child.id(), std::process::id(), image, marker) {
            Ok(target) => return target,
            Err(_) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(error) => {
                panic!("owned process did not become ready: {error:#}");
            }
        }
    }
}

fn child_pids(parent: u32) -> Result<BTreeSet<u32>> {
    let mut children = BTreeSet::new();
    for task in fs::read_dir(format!("/proc/{parent}/task"))? {
        let path = task?.path().join("children");
        let ids = match fs::read_to_string(path) {
            Ok(ids) => ids,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        };
        for pid in ids.split_whitespace() {
            children.insert(pid.parse::<u32>()?);
        }
    }
    Ok(children)
}

fn engine_child(parent: u32, image: Executable) -> Result<Option<Target>> {
    let mut engines = Vec::new();
    for pid in child_pids(parent)? {
        if let Some(child) = process(pid)?
            && child.argv.iter().any(|arg| arg == "--execute-v2")
        {
            engines.push(Target::open(pid, parent, image, "--execute-v2")?);
        }
    }
    ensure!(engines.len() <= 1, "ambiguous native engine children");
    Ok(engines.pop())
}

#[cfg(any(feature = "distributed", feature = "eval-kubernetes"))]
fn image_children(parent: u32, image: Executable, marker: &str) -> (Vec<Target>, Vec<String>) {
    let mut children = Vec::new();
    let mut errors = Vec::new();
    let pids = match child_pids(parent) {
        Ok(pids) => pids,
        Err(error) => {
            errors.push(format!("enumerate children of {parent}: {error:#}"));
            return (children, errors);
        }
    };
    for pid in pids {
        match process(pid) {
            Ok(Some(child))
                if child.executable == Some(image)
                    && child.argv.iter().any(|arg| arg == marker) =>
            {
                match Target::open(pid, parent, image, marker) {
                    Ok(target) => children.push(target),
                    Err(error) => errors.push(format!("pin child {pid} of {parent}: {error:#}")),
                }
            }
            Ok(_) => {}
            Err(error) => errors.push(format!("inspect child {pid} of {parent}: {error:#}")),
        }
    }
    if children.len() > 1 {
        errors.push("ambiguous owned image children".to_owned());
    }
    (children, errors)
}

#[cfg(feature = "eval-kubernetes")]
fn image_child(parent: u32, image: Executable, marker: &str) -> Result<Option<Target>> {
    let (mut children, errors) = image_children(parent, image, marker);
    ensure!(
        errors.is_empty(),
        "owned child discovery: {}",
        errors.join("; ")
    );
    ensure!(children.len() <= 1, "ambiguous owned image children");
    Ok(children.pop())
}

#[cfg(any(feature = "distributed", feature = "eval-kubernetes"))]
fn image_child_or_adopted(
    parent: u32,
    image: Executable,
    marker: &str,
) -> (Vec<Target>, Vec<String>) {
    let (mut children, mut errors) = image_children(parent, image, marker);
    let (adopted, adopted_errors) = image_children(std::process::id(), image, marker);
    errors.extend(adopted_errors);
    for child in adopted {
        if !children.iter().any(|known| {
            known.process.pid == child.process.pid
                && known.process.start_ticks == child.process.start_ticks
        }) {
            children.push(child);
        }
    }
    (children, errors)
}

#[cfg(any(feature = "distributed", feature = "eval-kubernetes"))]
fn signal_additional_targets(targets: &[Target], label: &str, errors: &mut Vec<String>) {
    for target in targets {
        match target.alive() {
            Ok(true) => {
                if let Err(error) = target.signal(libc::SIGKILL) {
                    errors.push(format!("cleanup {label} signal: {error:#}"));
                }
            }
            Ok(false) => {}
            Err(error) => errors.push(format!("cleanup {label} liveness: {error:#}")),
        }
    }
}

#[cfg(any(feature = "distributed", feature = "eval-kubernetes"))]
async fn reap_additional_targets(
    targets: Vec<Target>,
    label: &str,
    errors: &mut Vec<String>,
) -> (Vec<Process>, Vec<i32>) {
    let processes = targets
        .iter()
        .map(|target| target.process.clone())
        .collect();
    let mut statuses = Vec::new();
    for target in targets {
        if !target.gone().unwrap_or(false) {
            match reap_adopted(&target).await {
                Ok(status) => statuses.push(status),
                Err(error) => errors.push(format!("cleanup {label} reap: {error:#}")),
            }
        }
    }
    (processes, statuses)
}

#[cfg(feature = "distributed")]
const UNKNOWN_WORKER_GROUP_ID: u32 = u32::MAX;

#[cfg(feature = "distributed")]
struct WorkerGroup {
    id: u32,
    target: Target,
}

#[cfg(feature = "distributed")]
fn merge_worker_groups(workers: &mut Vec<WorkerGroup>, found: Vec<WorkerGroup>) -> Result<()> {
    let mut ambiguous = None;
    for worker in found {
        if workers.iter().any(|known| {
            known.target.process.pid == worker.target.process.pid
                && known.target.process.start_ticks == worker.target.process.start_ticks
        }) {
            continue;
        }
        if workers.iter().any(|known| known.id == worker.id) {
            ambiguous.get_or_insert(worker.id);
        }
        workers.push(worker);
    }
    workers.sort_by_key(|worker| (worker.id, worker.target.process.start_ticks));
    if let Some(id) = ambiguous {
        bail!("worker-group id {id} has different exact process identities");
    }
    Ok(())
}

#[cfg(feature = "distributed")]
fn merge_worker_discovery(
    workers: &mut Vec<WorkerGroup>,
    discovery: (Vec<WorkerGroup>, Vec<String>),
    errors: &mut Vec<String>,
    label: &str,
) {
    let (found, mut discovery_errors) = discovery;
    errors.append(&mut discovery_errors);
    if let Err(error) = merge_worker_groups(workers, found) {
        errors.push(format!("{label}: {error:#}"));
    }
}

#[cfg(feature = "distributed")]
fn ensure_nominal_worker_groups(workers: &[WorkerGroup]) -> Result<()> {
    ensure!(workers.len() <= 2, "ambiguous local worker-group children");
    if workers.len() == 2 {
        ensure!(
            workers.iter().map(|worker| worker.id).eq([0, 1]),
            "local worker-group identities are not exactly 0 and 1"
        );
    }
    Ok(())
}

#[cfg(feature = "distributed")]
fn worker_group_id(pid: u32) -> Result<u32> {
    let environment = bounded_file(format!("/proc/{pid}/environ"), 128 * 1024)?;
    let entry = environment
        .split(|byte| *byte == 0)
        .find_map(|entry| entry.strip_prefix(b"AIPERF_WORKER_GROUP_ID="))
        .context("worker group has no id in its environment")?;
    std::str::from_utf8(entry)?
        .parse()
        .context("invalid worker group id")
}

#[cfg(feature = "distributed")]
fn worker_group_children(parent: u32, image: Executable) -> (Vec<WorkerGroup>, Vec<String>) {
    let mut workers = Vec::new();
    let mut errors = Vec::new();
    let pids = match child_pids(parent) {
        Ok(pids) => pids,
        Err(error) => {
            errors.push(format!("enumerate worker children of {parent}: {error:#}"));
            return (workers, errors);
        }
    };
    for pid in pids {
        match process(pid) {
            Ok(Some(child))
                if child.state != 'Z' && child.argv.iter().any(|arg| arg == "--worker-group") => {}
            Ok(_) => continue,
            Err(error) => {
                errors.push(format!("inspect worker child {pid} of {parent}: {error:#}"));
                continue;
            }
        }
        let target = match Target::open(pid, parent, image, "--worker-group") {
            Ok(target) => target,
            Err(error) => {
                errors.push(format!("pin worker child {pid} of {parent}: {error:#}"));
                continue;
            }
        };
        let id = match worker_group_id(pid) {
            Ok(id) => id,
            Err(error) => {
                errors.push(format!("read worker-group id for {pid}: {error:#}"));
                UNKNOWN_WORKER_GROUP_ID
            }
        };
        match process(pid) {
            Ok(Some(current))
                if current.start_ticks == target.process.start_ticks
                    && current.parent == parent
                    && current.state != 'Z'
                    && current.executable == target.process.executable
                    && current.argv == target.process.argv => {}
            Ok(Some(current)) => errors.push(format!(
                "worker-group identity changed while reading its id: expected {:?}, observed {current:?}",
                target.process
            )),
            Ok(None) => errors.push(format!(
                "worker group {pid} disappeared while reading its id"
            )),
            Err(error) => errors.push(format!(
                "recheck worker-group identity for {pid}: {error:#}"
            )),
        }
        workers.push(WorkerGroup { id, target });
    }
    workers.sort_by_key(|worker| worker.id);
    (workers, errors)
}

#[cfg(feature = "distributed")]
fn expect_worker_group_children(parent: u32, image: Executable) -> Vec<WorkerGroup> {
    let (workers, errors) = worker_group_children(parent, image);
    assert!(errors.is_empty(), "worker discovery failed: {errors:?}");
    workers
}

#[cfg(any(feature = "distributed", feature = "eval-kubernetes"))]
fn ensure_live_child(target: &Target, parent: u32) -> Result<()> {
    let current = process(target.process.pid)?.context("owned child disappeared")?;
    ensure!(
        current.start_ticks == target.process.start_ticks
            && current.parent == parent
            && current.state != 'Z'
            && current.executable == target.process.executable
            && current.argv == target.process.argv,
        "owned child is not the original live direct child: {current:?}"
    );
    Ok(())
}

// Every case is re-executed alone before changing this process-wide setting.
// Normal A/C waits remain the public parent's; adoption is only after its death.
struct Subreaper(i32);
impl Subreaper {
    fn install() -> Result<Self> {
        let mut previous = 0_i32;
        // SAFETY: PR_GET_CHILD_SUBREAPER writes one int to a valid stack pointer.
        ensure!(
            unsafe { libc::prctl(libc::PR_GET_CHILD_SUBREAPER, &mut previous as *mut i32) } == 0,
            "read subreaper: {}",
            std::io::Error::last_os_error()
        );
        // SAFETY: PR_SET_CHILD_SUBREAPER takes a boolean integer, no pointer.
        ensure!(
            unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1) } == 0,
            "set subreaper: {}",
            std::io::Error::last_os_error()
        );
        Ok(Self(previous))
    }
}
impl Drop for Subreaper {
    fn drop(&mut self) {
        // SAFETY: restore the previously read process-local integer setting.
        let _ = unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, self.0) };
    }
}

async fn reap_adopted(engine: &Target) -> Result<i32> {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let mut status = 0;
        // SAFETY: wait only for this exact owned PID after the profile parent
        // has been reaped; never consume arbitrary children with waitpid(-1).
        let waited =
            unsafe { libc::waitpid(engine.process.pid as i32, &mut status, libc::WNOHANG) };
        if waited == engine.process.pid as i32 {
            return Ok(status);
        }
        if waited < 0 {
            return Err(std::io::Error::last_os_error())
                .context(format!("wait for adopted engine {}", engine.process.pid));
        }
        ensure!(waited == 0, "unexpected waitpid result {waited}");
        ensure!(
            Instant::now() < deadline,
            "timed out waiting for exact adopted process {}",
            engine.process.pid
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

async fn drain(mut pipe: impl AsyncRead + Unpin, path: PathBuf) -> std::io::Result<()> {
    let mut retained = File::create(path)?;
    let mut buffer = [0_u8; 8192];
    loop {
        let count = pipe.read(&mut buffer).await?;
        if count == 0 {
            return Ok(());
        }
        retained.write_all(&buffer[..count])?;
    }
}

fn command(binary: &str, root: &Path) -> tokio::process::Command {
    let mut command = tokio::process::Command::new(binary);
    command
        .env_clear()
        .env("HOME", root.join("home"))
        .env("TMPDIR", root.join("tmp"))
        .env("NO_PROXY", "127.0.0.1,localhost")
        .env("no_proxy", "127.0.0.1,localhost")
        .env("AIPERF_DISABLE_FLATGRAPH", "1")
        .stdin(Stdio::null())
        .kill_on_drop(true);
    command
}

fn final_files(artifacts: &Path) -> Vec<String> {
    FINAL_FILES
        .into_iter()
        .filter(|name| artifacts.join(name).exists())
        .map(str::to_owned)
        .collect()
}

fn log_text(artifacts: &Path) -> Result<String> {
    let path = artifacts.join("logs/aiperf.log");
    if !path.exists() {
        return Ok(String::new());
    }
    String::from_utf8(bounded_file(path, 16 * 1024 * 1024)?).context("run log is not UTF8")
}

fn artifact_manifest(root: &Path, path: &Path, entries: &mut Vec<Value>) -> Result<()> {
    if !path.exists() {
        return Ok(());
    }
    let mut paths = fs::read_dir(path)?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    paths.sort();
    for path in paths {
        let metadata = fs::symlink_metadata(&path)?;
        ensure!(
            !metadata.file_type().is_symlink(),
            "unexpected fixture artifact symlink"
        );
        entries.push(json!({"path": path.strip_prefix(root)?, "size": metadata.len(), "directory": metadata.is_dir()}));
        if metadata.is_dir() {
            artifact_manifest(root, &path, entries)?;
        }
    }
    Ok(())
}

struct Witness {
    root: PathBuf,
    artifacts: PathBuf,
    action: Action,
    status: Option<ExitStatus>,
    adopted_status: Option<i32>,
    parent: Option<Process>,
    engine: Option<Process>,
    action_performed: bool,
    original_engine_gone: bool,
    errors: Vec<String>,
    requests: Vec<Value>,
    wav: Vec<u8>,
}

async fn run_fixture(action: Action) -> Witness {
    let root = tempfile::tempdir().unwrap().keep();
    let artifacts = root.join("artifacts");
    for path in [root.join("home"), root.join("tmp")] {
        fs::create_dir(path).unwrap();
    }
    let mut wav = b"RIFF".to_vec();
    wav.extend_from_slice(&196_u32.to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&8_000_u32.to_le_bytes());
    wav.extend_from_slice(&16_000_u32.to_le_bytes());
    wav.extend_from_slice(&2_u16.to_le_bytes());
    wav.extend_from_slice(&16_u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&160_u32.to_le_bytes());
    wav.resize(204, 0);
    wav[44..46].copy_from_slice(&97_i16.to_le_bytes());
    fs::write(root.join("held.wav"), &wav).unwrap();
    let dataset = root.join("graph.jsonl");
    fs::write(&dataset, format!("{}\n", json!({"session_id": "held-graph", "turns": [
        {"streaming": false, "max_tokens": 4, "messages": [{"role": "user", "content": [
            {"type": "text", "text": "public parent held graph"},
            {"type": "input_audio", "input_audio": {"format": "wav", "data": STANDARD.encode(&wav)}}
        ]}]},
        {"streaming": false, "max_tokens": 4, "messages": [{"role": "user", "content": "dependent text"}]}
    ]}))).unwrap();
    let captured = Arc::new(Mutex::new(Vec::<Value>::new()));
    let captures = captured.clone();
    let capture_root = root.clone();
    let (http_seen, http_count) = watch::channel(0_usize);
    let (release, held) = watch::channel(false);
    let app = Router::new().fallback(move |method: axum::http::Method,
        uri: axum::http::Uri, headers: axum::http::HeaderMap, body: axum::body::Bytes| {
        let captured = captures.clone();
        let root = capture_root.clone();
        let seen = http_seen.clone();
        let mut held = held.clone();
        async move {
            let inference = method == axum::http::Method::POST && uri.path() == "/v1/chat/completions";
            let index = {
                let mut requests = captured.lock().unwrap();
                let index = requests.len();
                let body_path = format!("http-{index}.body");
                fs::write(root.join(&body_path), &body).unwrap();
                requests.push(json!({"method": method.as_str(), "uri": uri.to_string(), "body_path": body_path,
                    "headers": headers.iter().map(|(key, value)| (key.as_str(), value.to_str().unwrap()))
                        .collect::<std::collections::BTreeMap<_, _>>()}));
                index
            };
            if !inference { return axum::http::StatusCode::NOT_FOUND.into_response(); }
            seen.send_replace(index + 1);
            let _ = held.wait_for(|released| *released).await;
            Json(json!({"id": "never-completed-before-action", "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "answer"}, "finish_reason": "stop"}]
            })).into_response()
        }
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let config = root.join("config.json");
    fs::write(&config, serde_json::to_vec_pretty(&json!({
        "schemaVersion": "2.0", "randomSeed": 7,
        "benchmark": {
            "model": "fixture-model",
            "endpoint": {"type": "chat", "url": format!("http://{address}/v1/chat/completions"),
                "streaming": false, "timeout": 120.0, "waitForModelTimeout": 0.0, "proxy_from_env": false},
            "dataset": {"type": "file", "path": dataset, "format": "dag_jsonl", "sampling": "sequential"},
            "phases": {"name": "profiling", "type": "concurrency", "concurrency": 1, "sessions": 1},
            "gpu_telemetry": {"enabled": false}, "server_metrics": {"enabled": false},
            "artifacts": {"prefix": "parent_cleanup", "summary": ["json"], "records": ["jsonl"],
                "raw": true, "autoPlot": false, "exportOutputsJson": false}
        },
        "runtime": {"workers": 1, "worker_groups": 1}
    })).unwrap()).unwrap();
    let binary = crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf"));
    let image = executable(binary).unwrap();
    let mut errors = Vec::new();
    // Validate the actual public document through its native schema/authoring
    // command; retain this separately, never as execution/graph-start evidence.
    let mut validation = command(binary, &root)
        .args(["config", "validate"])
        .arg(&config)
        .stdout(Stdio::from(
            File::create(root.join("validation.stdout")).unwrap(),
        ))
        .stderr(Stdio::from(
            File::create(root.join("validation.stderr")).unwrap(),
        ))
        .spawn()
        .unwrap();
    let validated = match tokio::time::timeout(Duration::from_secs(30), validation.wait()).await {
        Ok(Ok(status)) if status.success() => true,
        other => {
            errors.push(format!("public config validation: {other:?}"));
            let _ = validation.start_kill();
            let _ = tokio::time::timeout(Duration::from_secs(5), validation.wait()).await;
            false
        }
    };
    if !validated {
        fs::write(
            root.join("witness.json"),
            serde_json::to_vec_pretty(&json!({
                "action": format!("{action:?}"), "validated": false, "errors": errors,
                "profile_spawned": false
            }))
            .unwrap(),
        )
        .unwrap();
        eprintln!("retained invalid public-parent fixture: {}", root.display());
        return Witness {
            root,
            artifacts,
            action,
            status: None,
            adopted_status: None,
            parent: None,
            engine: None,
            action_performed: false,
            original_engine_gone: false,
            errors,
            requests: Vec::new(),
            wav,
        };
    }
    let (shutdown, stopped) = oneshot::channel();
    let mut server = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = stopped.await;
            })
            .await
    });
    let argv = vec![
        "profile".to_owned(),
        "--config".into(),
        config.display().to_string(),
        "--artifact-dir".into(),
        artifacts.display().to_string(),
        "--ui".into(),
        "none".into(),
        "--log-level".into(),
        "debug".into(),
        "--tokenizer".into(),
        "builtin".into(),
    ];
    fs::write(
        root.join("parent-argv.json"),
        serde_json::to_vec_pretty(&argv).unwrap(),
    )
    .unwrap();
    let mut child = command(binary, &root)
        .args(&argv)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let parent_pid = child.id().unwrap();
    let mut stdout = tokio::spawn(drain(
        child.stdout.take().unwrap(),
        root.join("parent.stdout"),
    ));
    let mut stderr = tokio::spawn(drain(
        child.stderr.take().unwrap(),
        root.join("parent.stderr"),
    ));
    let mut parent: Option<Target> = None;
    let mut engine: Option<Target> = None;
    let mut status = None;
    let mut adopted_status = None;
    let mut action_performed = false;
    let mut original_engine_gone = false;
    let mut actions = Vec::new();
    let mut fallback_signals = Vec::new();
    let mut pre_action_files = Vec::new();
    let start = Instant::now();
    let result = tokio::time::timeout(Duration::from_secs(60), async {
        ensure!(validated, "public authoring validation failed");
        loop {
            if let Some(exited) = child.try_wait()? {
                status = Some(exited);
                bail!("profile exited before causal action");
            }
            // The kernel installs the new image before it publishes the new
            // argument range, so /proc/PID/exe already names `aiperf` while
            // /proc/PID/cmdline still reads empty. Wait for argv to appear
            // before pinning; `Target::open` still enforces the full identity,
            // so a wrong process fails rather than being waited out.
            if parent.is_none()
                && process(parent_pid)?.is_some_and(|process| {
                    process.executable == Some(image) && !process.argv.is_empty()
                })
            {
                parent = Some(Target::open(
                    parent_pid,
                    std::process::id(),
                    image,
                    "profile",
                )?);
            }
            if parent.is_some() && engine.is_none() {
                engine = engine_child(parent_pid, image)?;
            }
            if *http_count.borrow() > 0
                && let Some(target) = engine.as_ref()
                && log_text(&artifacts)?.contains(START)
            {
                pre_action_files = final_files(&artifacts);
                ensure!(
                    pre_action_files.is_empty(),
                    "final commit precedes held-work action"
                );
                ensure!(
                    process(parent_pid)?.is_some_and(
                        |p| p.start_ticks == parent.as_ref().unwrap().process.start_ticks
                    ),
                    "parent identity changed"
                );
                ensure!(
                    process(target.process.pid)?
                        .is_some_and(|p| p.start_ticks == target.process.start_ticks
                            && p.parent == parent_pid
                            && p.state != 'Z'),
                    "engine identity changed"
                );
                return Ok::<_, anyhow::Error>(());
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    match result {
        Ok(Ok(())) => {
            let target = if action == Action::KillEngine {
                engine.as_ref().unwrap()
            } else {
                parent.as_ref().unwrap()
            };
            let signal = match action {
                Action::Interrupt => libc::SIGINT,
                Action::Terminate => libc::SIGTERM,
                Action::KillParent | Action::KillEngine => libc::SIGKILL,
            };
            actions.push(json!({"pid": target.process.pid, "start_ticks": target.process.start_ticks,
                "signal": signal, "elapsed_ms": start.elapsed().as_millis(), "held_posts": *http_count.borrow()}));
            match target.signal(signal) {
                Err(error) => errors.push(format!("intended action: {error:#}")),
                Ok(()) => {
                    action_performed = true;
                    let exited = tokio::time::timeout(Duration::from_secs(30), async {
                        status = Some(child.wait().await?);
                        if action == Action::KillParent {
                            adopted_status = Some(reap_adopted(engine.as_ref().unwrap()).await?);
                        }
                        original_engine_gone = engine.as_ref().unwrap().gone()?;
                        ensure!(
                            original_engine_gone,
                            "owned engine remains present (including zombie) after parent exit"
                        );
                        Ok::<_, anyhow::Error>(())
                    })
                    .await;
                    match exited {
                        Ok(Ok(())) => {}
                        other => errors.push(format!("action exit/reap: {other:?}")),
                    }
                }
            }
        }
        other => errors.push(format!("held-HTTP/log/PID premise: {other:?}")),
    }
    if !errors.is_empty() {
        // Fallback is owned cleanup and ALWAYS leaves the test failed. Pin each
        // descendant before signaling; no process-name/global scan or wait(-1).
        if engine.is_none() && status.is_none() {
            match engine_child(parent_pid, image) {
                Ok(found) => engine = found,
                Err(error) => errors.push(format!("cleanup discovery: {error:#}")),
            }
        }
        if let Some(engine) = &engine
            && !engine.gone().unwrap_or(false)
        {
            fallback_signals.push(json!({"pid": engine.process.pid, "signal": libc::SIGKILL}));
            let _ = engine.signal(libc::SIGKILL);
        }
        if status.is_none() {
            fallback_signals.push(json!({"pid": parent_pid, "signal": libc::SIGKILL}));
            if let Some(parent) = &parent {
                let _ = parent.signal(libc::SIGKILL);
            } else {
                let _ = child.start_kill();
            }
            match tokio::time::timeout(Duration::from_secs(5), child.wait()).await {
                Ok(Ok(exited)) => status = Some(exited),
                other => errors.push(format!("fallback parent reap: {other:?}")),
            }
        }
        if status.is_some()
            && let Some(engine) = &engine
            && !engine.gone().unwrap_or(false)
        {
            match tokio::time::timeout(Duration::from_secs(5), reap_adopted(engine)).await {
                Ok(Ok(reaped)) => adopted_status = Some(reaped),
                other => errors.push(format!("fallback adopted reap: {other:?}")),
            }
        }
    }
    release.send_replace(true);
    let _ = shutdown.send(());
    match tokio::time::timeout(Duration::from_secs(5), &mut server).await {
        Ok(Ok(Ok(()))) => {}
        other => {
            errors.push(format!("server cleanup: {other:?}"));
            server.abort();
            let _ = server.await;
        }
    }
    for (name, reader) in [("stdout", &mut stdout), ("stderr", &mut stderr)] {
        match tokio::time::timeout(Duration::from_secs(5), &mut *reader).await {
            Ok(Ok(Ok(()))) => {}
            other => {
                errors.push(format!("parent {name} drain: {other:?}"));
                reader.abort();
                let _ = reader.await;
            }
        }
    }
    let mut manifest = Vec::new();
    if let Err(error) = artifact_manifest(&artifacts, &artifacts, &mut manifest) {
        errors.push(format!("artifact manifest: {error:#}"));
    }
    let requests = captured.lock().unwrap().clone();
    let parent = parent.map(|target| target.process);
    let engine = engine.map(|target| target.process);
    fs::write(root.join("witness.json"), serde_json::to_vec_pretty(&json!({
        "action": format!("{action:?}"), "validated": validated, "executable": image,
        "parent": parent, "engine": engine, "actions": actions, "fallback_signals": fallback_signals,
        "action_performed": action_performed, "pre_action_final_files": pre_action_files,
        "original_engine_gone": original_engine_gone, "parent_exit_code": status.and_then(|s| s.code()),
        "parent_signal": status.and_then(|s| s.signal()), "adopted_wait_status": adopted_status,
        "errors": errors, "requests": requests, "artifacts": manifest
    })).unwrap()).unwrap();
    eprintln!(
        "retained public-parent graph cleanup witness: {}",
        root.display()
    );
    Witness {
        root,
        artifacts,
        action,
        status,
        adopted_status,
        parent,
        engine,
        action_performed,
        original_engine_gone,
        errors,
        requests,
        wav,
    }
}

fn assert_witness(witness: Witness) {
    assert!(
        witness.errors.is_empty(),
        "{:?}: {}",
        witness.errors,
        witness.root.display()
    );
    assert!(witness.action_performed && witness.original_engine_gone);
    let parent = witness.parent.as_ref().unwrap();
    let engine = witness.engine.as_ref().unwrap();
    assert_eq!(engine.parent, parent.pid);
    assert_eq!(engine.executable, parent.executable);
    assert_eq!(
        witness.requests.len(),
        1,
        "one held root; logical sends are not HTTP count"
    );
    let request = &witness.requests[0];
    assert_eq!(request["method"], "POST");
    assert_eq!(request["uri"], "/v1/chat/completions");
    assert!(uuid::Uuid::parse_str(request["headers"]["x-request-id"].as_str().unwrap()).is_ok());
    let payload: Value = serde_json::from_slice(
        &fs::read(witness.root.join(request["body_path"].as_str().unwrap())).unwrap(),
    )
    .unwrap();
    let audio = &payload["messages"][0]["content"][1]["input_audio"];
    assert_eq!(audio["format"], "wav");
    assert_eq!(
        STANDARD.decode(audio["data"].as_str().unwrap()).unwrap(),
        witness.wav
    );
    let log = log_text(&witness.artifacts).unwrap();
    assert!(log.contains(START));
    assert!(!log.contains(COMPLETED));
    let status = witness.status.unwrap();
    match witness.action {
        Action::Interrupt | Action::Terminate => {
            assert_eq!(
                status.code(),
                Some(if witness.action == Action::Terminate {
                    143
                } else {
                    1
                })
            );
            assert!(log.contains("parent native terminal received"));
            assert!(log.contains("parent native reap complete"));
            let stderr = fs::read_to_string(witness.root.join("parent.stderr")).unwrap();
            assert!(!stderr.contains(EOF_ERROR));
            assert!(!stderr.contains("did not exit within the post-terminal grace period"));
            let report: Value =
                serde_json::from_slice(&fs::read(witness.artifacts.join(REPORT_NAME)).unwrap())
                    .unwrap();
            assert_eq!(report["run"]["workload"], "graph");
            assert_eq!(report["run"]["mode"], "graph");
            assert_eq!(report["summary"]["was_cancelled"], true);
            // The held request produces one cancellation error and no successful
            // response. Keep the native diagnostic report and artifact custody,
            // but not the user-facing summary or readiness marker suppressed by
            // the all-requests-failed export guard.
            assert_eq!(
                final_files(&witness.artifacts),
                [
                    REPORT_NAME.to_owned(),
                    ".aiperf_artifact_ownership.json".to_owned()
                ]
            );
            for name in [
                "parent_cleanup.json",
                "parent_cleanup.csv",
                ".aiperf_results_ready.json",
            ] {
                assert!(!witness.artifacts.join(name).exists(), "unexpected {name}");
            }
            let stdout = fs::read_to_string(witness.root.join("parent.stdout")).unwrap();
            assert!(
                stdout.contains("All 1 inference request(s) failed"),
                "{stdout}"
            );
        }
        Action::KillParent => {
            assert_eq!(status.signal(), Some(libc::SIGKILL));
            let reaped = witness.adopted_status.unwrap();
            assert!(libc::WIFSIGNALED(reaped));
            assert_eq!(libc::WTERMSIG(reaped), libc::SIGKILL);
            // This wait status observes termination by signal9. Kernel PDEATHSIG
            // configuration is source-traced, not inferred from /proc absence.
            assert!(final_files(&witness.artifacts).is_empty());
        }
        Action::KillEngine => {
            assert!(status.code().is_some_and(|code| code != 0));
            let stderr = fs::read_to_string(witness.root.join("parent.stderr")).unwrap();
            assert!(stderr.contains(EOF_ERROR), "{stderr}");
            assert!(final_files(&witness.artifacts).is_empty());
        }
    }
    // Private child pipes are never read here. These cases do not prove wire
    // tails, post-terminal escalation, decode faults, or the second-signal path.
}

#[cfg(feature = "distributed")]
struct LocalDistributedWitness {
    root: PathBuf,
    parent: Option<Process>,
    controller: Option<Process>,
    additional_controllers: Vec<Process>,
    workers: Vec<(u32, Process)>,
    parent_status: Option<ExitStatus>,
    controller_status: Option<i32>,
    additional_controller_statuses: Vec<i32>,
    controller_reaped_by_parent: bool,
    worker_statuses: Vec<(u32, i32)>,
    live_parent_control: bool,
    action_performed: bool,
    errors: Vec<String>,
}

#[cfg(feature = "distributed")]
async fn failure_cleanup_distributed_workers(
    controller: &mut Option<Target>,
    workers: &mut Vec<WorkerGroup>,
    image: Executable,
    mut errors: Vec<String>,
) -> (Option<i32>, Vec<(u32, i32)>, Vec<String>) {
    if let Some(engine) = controller.as_ref() {
        merge_worker_discovery(
            workers,
            worker_group_children(engine.process.pid, image),
            &mut errors,
            "cleanup worker identity union",
        );
    }
    merge_worker_discovery(
        workers,
        worker_group_children(std::process::id(), image),
        &mut errors,
        "cleanup adopted-worker identity union",
    );
    if let Some(engine) = controller.as_ref() {
        match engine.alive() {
            Ok(true) => {
                if let Err(error) = engine.signal(libc::SIGKILL) {
                    errors.push(format!("cleanup controller signal: {error:#}"));
                }
            }
            Ok(false) => {}
            Err(error) => errors.push(format!("cleanup controller liveness: {error:#}")),
        }
        // A live controller still `wait`s on its children: a worker SIGKILLed
        // before the controller has fully exited can be reaped by the
        // controller, losing that worker's status. Signal workers only after
        // the controller's exit has reparented them to this subreaper.
        if let Err(error) = engine.exited(Duration::from_secs(10)).await {
            errors.push(format!("cleanup controller exit: {error:#}"));
        }
    }
    // Confirm controller exit before signaling its workers: until it exits,
    // the controller can reap them and consume the exact wait statuses below.
    let mut controller_status = None;
    if let Some(engine) = controller.as_ref()
        && !engine.gone().unwrap_or(false)
    {
        match reap_adopted(engine).await {
            Ok(status) => controller_status = Some(status),
            Err(error) => errors.push(format!("cleanup controller reap: {error:#}")),
        }
    }
    let mut signaled = BTreeSet::new();
    for worker in workers.iter() {
        match worker.target.alive() {
            Ok(true) => match worker.target.signal(libc::SIGKILL) {
                Ok(()) => {
                    signaled.insert((worker.target.process.pid, worker.target.process.start_ticks));
                }
                Err(error) => errors.push(format!(
                    "cleanup worker-group {} signal: {error:#}",
                    worker.id
                )),
            },
            Ok(false) => {}
            Err(error) => errors.push(format!(
                "cleanup worker-group {} liveness: {error:#}",
                worker.id
            )),
        }
    }
    // The controller exit may have moved more workers to this subreaper.
    // Rescan before exact worker waits so those workers are signaled too.
    merge_worker_discovery(
        workers,
        worker_group_children(std::process::id(), image),
        &mut errors,
        "cleanup post-controller worker union",
    );
    for worker in workers.iter() {
        let identity = (worker.target.process.pid, worker.target.process.start_ticks);
        if signaled.contains(&identity) {
            continue;
        }
        match worker.target.alive() {
            Ok(true) => match worker.target.signal(libc::SIGKILL) {
                Ok(()) => {
                    signaled.insert(identity);
                }
                Err(error) => errors.push(format!(
                    "cleanup worker-group {} signal: {error:#}",
                    worker.id
                )),
            },
            Ok(false) => {}
            Err(error) => errors.push(format!(
                "cleanup worker-group {} liveness: {error:#}",
                worker.id
            )),
        }
    }
    let mut worker_statuses = Vec::new();
    for worker in workers.iter() {
        if !worker.target.gone().unwrap_or(false) {
            match reap_adopted(&worker.target).await {
                Ok(status) => worker_statuses.push((worker.id, status)),
                Err(error) => errors.push(format!(
                    "cleanup worker-group {} reap: {error:#}",
                    worker.id
                )),
            }
        }
    }
    (controller_status, worker_statuses, errors)
}

#[cfg(feature = "distributed")]
fn registered_worker_groups(log: &str, count: u32) -> bool {
    log.lines().any(|line| {
        line.contains("distributed registration count read completed")
            && line.contains(&format!("admitted={count}"))
            && line.contains(&format!("planned={count}"))
    })
}

#[cfg(feature = "distributed")]
async fn run_local_distributed_parent_death() -> LocalDistributedWitness {
    const GROUPS: u32 = 2;

    let root = tempfile::tempdir().unwrap().keep();
    let artifacts = root.join("artifacts");
    for path in [root.join("home"), root.join("tmp")] {
        fs::create_dir(path).unwrap();
    }
    let (http_seen, http_count) = watch::channel(0_usize);
    let (release, held) = watch::channel(false);
    let app = Router::new().fallback(move || {
        let seen = http_seen.clone();
        let mut held = held.clone();
        async move {
            seen.send_replace(1);
            let _ = held.wait_for(|released| *released).await;
            axum::http::StatusCode::OK.into_response()
        }
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let config = root.join("config.json");
    fs::write(
        &config,
        serde_json::to_vec_pretty(&json!({
            "schemaVersion": "2.0", "randomSeed": 7,
            "benchmark": {
                "model": "fixture-model",
                "endpoint": {"type": "chat", "url": format!("http://{address}/v1/chat/completions"),
                    "streaming": false, "timeout": 120.0, "waitForModelTimeout": 0.0,
                    "proxy_from_env": false},
                "dataset": {"type": "synthetic", "entries": 2, "prompts": {"isl": 8, "osl": 4}},
                "phases": {"name": "profiling", "type": "concurrency", "requests": 2,
                    "concurrency": 2},
                "gpu_telemetry": {"enabled": false}, "server_metrics": {"enabled": false}
            },
            "runtime": {"workers": GROUPS, "worker_groups": GROUPS}
        }))
        .unwrap(),
    )
    .unwrap();
    let (shutdown, stopped) = oneshot::channel();
    let mut server = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = stopped.await;
            })
            .await
    });
    let binary = crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf"));
    let image = executable(binary).unwrap();
    let argv = vec![
        "profile".to_owned(),
        "--config".into(),
        config.display().to_string(),
        "--artifact-dir".into(),
        artifacts.display().to_string(),
        "--ui".into(),
        "none".into(),
        "--log-level".into(),
        "debug".into(),
        "--tokenizer".into(),
        "builtin".into(),
    ];
    fs::write(
        root.join("distributed-parent-argv.json"),
        serde_json::to_vec_pretty(&argv).unwrap(),
    )
    .unwrap();
    let mut child = command(binary, &root)
        .args(&argv)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let parent_pid = child.id().unwrap();
    let mut stdout = tokio::spawn(drain(
        child.stdout.take().unwrap(),
        root.join("distributed-parent.stdout"),
    ));
    let mut stderr = tokio::spawn(drain(
        child.stderr.take().unwrap(),
        root.join("distributed-parent.stderr"),
    ));
    let mut errors = Vec::new();
    let mut parent = None;
    let mut controller = None;
    let mut additional_controllers = Vec::new();
    let mut workers = Vec::new();
    let mut parent_status = None;
    let mut controller_status = None;
    let mut additional_controller_statuses = Vec::new();
    let mut additional_controller_processes = Vec::new();
    let mut controller_reaped_by_parent = false;
    let mut worker_statuses = Vec::new();
    let mut live_parent_control = false;
    let mut action_performed = false;
    let result = tokio::time::timeout(Duration::from_secs(90), async {
        loop {
            if let Some(exited) = child.try_wait()? {
                parent_status = Some(exited);
                bail!("distributed profile exited before controller kill");
            }
            if parent.is_none()
                && process(parent_pid)?.is_some_and(|process| {
                    process.executable == Some(image) && !process.argv.is_empty()
                })
            {
                parent = Some(Target::open(
                    parent_pid,
                    std::process::id(),
                    image,
                    "profile",
                )?);
            }
            if parent.is_some() && controller.is_none() {
                controller = engine_child(parent_pid, image)?;
            }
            if let Some(engine) = controller.as_ref()
                && workers.len() < GROUPS as usize
            {
                let (found, discovery_errors) = worker_group_children(engine.process.pid, image);
                ensure!(
                    discovery_errors.is_empty(),
                    "distributed worker discovery: {}",
                    discovery_errors.join("; ")
                );
                ensure_nominal_worker_groups(&found)?;
                workers = found;
            }
            let log = log_text(&artifacts)?;
            if workers.len() == GROUPS as usize
                && *http_count.borrow() > 0
                && log.contains(START)
                && registered_worker_groups(&log, GROUPS)
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let profile = parent.as_ref().context("profile parent was not pinned")?;
        let engine = controller.as_ref().context("controller was not pinned")?;
        ensure_live_child(profile, std::process::id())?;
        ensure_live_child(engine, parent_pid)?;
        for worker in workers.iter() {
            ensure_live_child(&worker.target, engine.process.pid)?;
        }
        // Negative control: both registered groups are live direct children while
        // their actual launching controller is alive and the run has reached work.
        live_parent_control = true;
        engine.signal(libc::SIGKILL)?;
        action_performed = true;
        parent_status = Some(child.wait().await?);
        ensure!(
            parent_status.is_some_and(|status| !status.success()),
            "public profile unexpectedly succeeded after controller SIGKILL"
        );
        match reap_adopted(engine).await {
            Ok(status) => {
                ensure!(
                    libc::WIFSIGNALED(status) && libc::WTERMSIG(status) == libc::SIGKILL,
                    "distributed controller had wait status {status:#x}, expected SIGKILL"
                );
                ensure!(
                    engine.gone()?,
                    "distributed controller remains present (including zombie) after exact reap"
                );
                controller_status = Some(status);
            }
            Err(error)
                if error
                    .downcast_ref::<std::io::Error>()
                    .and_then(|error| error.raw_os_error())
                    == Some(libc::ECHILD) =>
            {
                ensure!(
                    engine.gone()?,
                    "distributed controller remains present after parent-owned reap"
                );
                controller_reaped_by_parent = true;
            }
            Err(error) => return Err(error),
        }
        for worker in workers.iter() {
            let status = reap_adopted(&worker.target).await?;
            ensure!(
                libc::WIFSIGNALED(status) && libc::WTERMSIG(status) == libc::SIGKILL,
                "worker group {} had wait status {status:#x}, expected SIGKILL",
                worker.id
            );
            ensure!(
                worker.target.gone()?,
                "worker group {} remains present (including zombie) after exact reap",
                worker.id
            );
            worker_statuses.push((worker.id, status));
        }
        Ok::<_, anyhow::Error>(())
    })
    .await;
    match result {
        Ok(Ok(())) => {}
        other => errors.push(format!(
            "registered distributed parent-death proof: {other:?}"
        )),
    }

    let workers_remain = workers
        .iter()
        .any(|worker| !worker.target.gone().unwrap_or(false));
    if !errors.is_empty() || parent_status.is_none() || workers_remain {
        // Failure cleanup must not depend on the guard under test. Rediscover
        // exact children even after an early error or timeout, including children
        // already adopted by this subreaper, before killing their controller.
        if controller.is_none() {
            let (mut found, mut discovery_errors) =
                image_child_or_adopted(parent_pid, image, "--execute-v2");
            errors.append(&mut discovery_errors);
            if !found.is_empty() {
                controller = Some(found.remove(0));
                additional_controllers = found;
            }
        }
        if parent_status.is_none() {
            if let Some(profile) = parent.as_ref() {
                let _ = profile.signal(libc::SIGKILL);
            } else {
                let _ = child.start_kill();
            }
            match tokio::time::timeout(Duration::from_secs(5), child.wait()).await {
                Ok(Ok(exited)) => parent_status = Some(exited),
                other => errors.push(format!("fallback distributed parent reap: {other:?}")),
            }
        }
        for additional in &additional_controllers {
            match additional.alive() {
                Ok(true) => {
                    if let Err(error) = additional.signal(libc::SIGKILL) {
                        errors.push(format!("cleanup additional controller signal: {error:#}"));
                    }
                }
                Ok(false) => {}
                Err(error) => {
                    errors.push(format!("cleanup additional controller liveness: {error:#}"))
                }
            }
        }
        let (reaped_controller, reaped_workers, cleanup_errors) =
            failure_cleanup_distributed_workers(&mut controller, &mut workers, image, errors).await;
        if controller_status.is_none() {
            controller_status = reaped_controller;
        }
        worker_statuses.extend(reaped_workers);
        errors = cleanup_errors;
        for additional in additional_controllers {
            additional_controller_processes.push(additional.process.clone());
            let mut additional = Some(additional);
            let (additional_status, reaped_workers, cleanup_errors) =
                failure_cleanup_distributed_workers(&mut additional, &mut workers, image, errors)
                    .await;
            if let Some(status) = additional_status {
                additional_controller_statuses.push(status);
            }
            worker_statuses.extend(reaped_workers);
            errors = cleanup_errors;
        }
    }
    release.send_replace(true);
    let _ = shutdown.send(());
    match tokio::time::timeout(Duration::from_secs(5), &mut server).await {
        Ok(Ok(Ok(()))) => {}
        other => {
            errors.push(format!("distributed server cleanup: {other:?}"));
            server.abort();
            let _ = server.await;
        }
    }
    for (name, reader) in [("stdout", &mut stdout), ("stderr", &mut stderr)] {
        match tokio::time::timeout(Duration::from_secs(5), &mut *reader).await {
            Ok(Ok(Ok(()))) => {}
            other => {
                errors.push(format!("distributed parent {name} drain: {other:?}"));
                reader.abort();
                let _ = reader.await;
            }
        }
    }
    let witness = LocalDistributedWitness {
        parent: parent.map(|target| target.process),
        controller: controller.map(|target| target.process),
        additional_controllers: additional_controller_processes,
        workers: workers
            .into_iter()
            .map(|worker| (worker.id, worker.target.process))
            .collect(),
        parent_status,
        controller_status,
        additional_controller_statuses,
        controller_reaped_by_parent,
        worker_statuses,
        live_parent_control,
        action_performed,
        errors,
        root,
    };
    fs::write(
        witness.root.join("distributed-witness.json"),
        serde_json::to_vec_pretty(&json!({
            "parent": &witness.parent,
            "controller": &witness.controller,
            "additional_controllers": &witness.additional_controllers,
            "workers": &witness.workers,
            "parent_signal": witness.parent_status.and_then(|status| status.signal()),
            "parent_exit_code": witness.parent_status.and_then(|status| status.code()),
            "controller_wait_status": witness.controller_status,
            "additional_controller_wait_statuses": &witness.additional_controller_statuses,
            "controller_reaped_by_parent": witness.controller_reaped_by_parent,
            "worker_wait_statuses": &witness.worker_statuses,
            "live_parent_control": witness.live_parent_control,
            "action_performed": witness.action_performed,
            "errors": &witness.errors,
        }))
        .unwrap(),
    )
    .unwrap();
    eprintln!(
        "retained local distributed parent-death witness: {}",
        witness.root.display()
    );
    witness
}

#[cfg(feature = "distributed")]
fn assert_local_distributed_witness(witness: LocalDistributedWitness) {
    assert!(
        witness.errors.is_empty(),
        "{:?}: {}",
        witness.errors,
        witness.root.display()
    );
    assert!(witness.live_parent_control && witness.action_performed);
    assert!(
        witness
            .parent_status
            .is_some_and(|status| !status.success())
    );
    let controller = witness.controller.as_ref().unwrap();
    assert_eq!(controller.parent, witness.parent.as_ref().unwrap().pid);
    assert!(witness.additional_controllers.is_empty());
    assert!(witness.additional_controller_statuses.is_empty());
    if witness.controller_reaped_by_parent {
        assert!(witness.controller_status.is_none());
    } else {
        let controller_status = witness.controller_status.unwrap();
        assert!(libc::WIFSIGNALED(controller_status));
        assert_eq!(libc::WTERMSIG(controller_status), libc::SIGKILL);
    }
    assert!(
        process(controller.pid)
            .unwrap()
            .is_none_or(|observed| observed.start_ticks != controller.start_ticks),
        "distributed controller remains present after controller reap"
    );
    assert_eq!(witness.workers.len(), 2);
    assert_eq!(witness.worker_statuses.len(), 2);
    for ((id, worker), (reaped_id, status)) in witness.workers.iter().zip(&witness.worker_statuses)
    {
        assert_eq!(id, reaped_id);
        assert_eq!(worker.parent, controller.pid);
        assert_eq!(worker.executable, controller.executable);
        assert!(worker.argv.iter().any(|arg| arg == "--worker-group"));
        assert!(libc::WIFSIGNALED(*status));
        assert_eq!(libc::WTERMSIG(*status), libc::SIGKILL);
    }
}

#[cfg(feature = "distributed")]
async fn unguarded_controller() -> (FixtureChild, Target, ControllerFixtureGuard) {
    // No PR_SET_PDEATHSIG is installed on these fixture workers.
    let child = FixtureChild::new(
        std::process::Command::new("/bin/bash")
            .args([
                "-c",
                "AIPERF_WORKER_GROUP_ID=0 exec -a --worker-group /bin/sleep 31337 & \
             AIPERF_WORKER_GROUP_ID=1 exec -a --worker-group /bin/sleep 31337 & wait",
            ])
            .process_group(0)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let sleep_image = executable("/bin/sleep").unwrap();
    let guard = ControllerFixtureGuard::from_child(&child);
    let target = open_target_when_ready(&child, executable("/bin/bash").unwrap(), "-c");
    let deadline = Instant::now() + Duration::from_secs(5);
    let workers = loop {
        let (workers, discovery_errors) = worker_group_children(target.process.pid, sleep_image);
        if !discovery_errors.is_empty() {
            assert!(
                Instant::now() < deadline,
                "unguarded controller worker discovery failed: {}",
                discovery_errors.join("; ")
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
            continue;
        }
        if workers.len() == 2 {
            ensure_nominal_worker_groups(&workers).unwrap();
            break workers;
        }
        assert!(
            Instant::now() < deadline,
            "unguarded controller workers did not become ready"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    };
    drop(workers);
    (child, target, guard)
}

#[cfg(feature = "distributed")]
async fn unguarded_worker(id: u32) -> (FixtureChild, WorkerGroup, ExactChildGuard) {
    let child = FixtureChild::new(
        std::process::Command::new("/bin/bash")
            .args(["-c", "exec -a --worker-group /bin/sleep 31337"])
            .env("AIPERF_WORKER_GROUP_ID", id.to_string())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let guard = ExactChildGuard::from_child(&child);
    let sleep_image = executable("/bin/sleep").unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let (workers, discovery_errors) = worker_group_children(std::process::id(), sleep_image);
        if !discovery_errors.is_empty() {
            assert!(
                Instant::now() < deadline,
                "unguarded worker {id} discovery failed: {}",
                discovery_errors.join("; ")
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
            continue;
        }
        if let Some(worker) = workers
            .into_iter()
            .find(|worker| worker.id == id && worker.target.process.pid == child.id())
        {
            return (child, worker, guard);
        }
        assert!(
            Instant::now() < deadline,
            "unguarded worker {id} did not become ready"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[cfg(feature = "distributed")]
fn unguarded_sentinel() -> (FixtureChild, ExactChildGuard) {
    let child = FixtureChild::new(
        std::process::Command::new("/bin/sleep")
            .arg("31338")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let guard = ExactChildGuard::from_child(&child);
    let _target = open_target_when_ready(&child, executable("/bin/sleep").unwrap(), "31338");
    (child, guard)
}

#[cfg(feature = "distributed")]
fn finish_sentinel(child: &mut FixtureChild) {
    assert!(child.try_wait().unwrap().is_none());
    child.kill().unwrap();
    child.wait().unwrap();
}

#[cfg(feature = "distributed")]
fn assert_sigkilled(statuses: &[(u32, i32)], expected: usize) {
    assert_eq!(statuses.len(), expected);
    for (_, status) in statuses {
        assert!(libc::WIFSIGNALED(*status));
        assert_eq!(libc::WTERMSIG(*status), libc::SIGKILL);
    }
}

#[cfg(feature = "distributed")]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn cleanup_early_error_recovers_reparented_workers_without_guard() {
    if crate::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(cleanup_early_error_recovers_reparented_workers_without_guard)
        ),
        &[],
    ) {
        return;
    }
    let _subreaper = Subreaper::install().expect("isolated Linux subreaper");
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let (_controller_child, controller, _controller_guards) = unguarded_controller().await;
        controller.signal(libc::SIGKILL).unwrap();
        let status = reap_adopted(&controller).await.unwrap();
        assert!(libc::WIFSIGNALED(status));
        let (mut sentinel, _sentinel_guard) = unguarded_sentinel();
        let mut controller = Some(controller);
        let mut workers = Vec::new();
        let errors = vec!["injected early discovery failure".to_owned()];
        let (controller_status, statuses, errors) = failure_cleanup_distributed_workers(
            &mut controller,
            &mut workers,
            executable("/bin/sleep").unwrap(),
            errors,
        )
        .await;
        assert!(controller_status.is_none());
        assert_sigkilled(&statuses, 2);
        assert!(errors.iter().any(|error| error.contains("injected early")));
        assert!(
            workers
                .iter()
                .all(|worker| worker.target.gone().unwrap_or(false))
        );
        finish_sentinel(&mut sentinel);
    });
}

#[cfg(feature = "distributed")]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn cleanup_timeout_unions_pre_and_post_reparent_workers() {
    if crate::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(cleanup_timeout_unions_pre_and_post_reparent_workers)
        ),
        &[],
    ) {
        return;
    }
    let _subreaper = Subreaper::install().expect("isolated Linux subreaper");
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let (_controller_child, controller, _controller_guards) = unguarded_controller().await;
        let sleep_image = executable("/bin/sleep").unwrap();
        let mut pinned = expect_worker_group_children(controller.process.pid, sleep_image);
        let mut workers = vec![pinned.remove(0)];
        controller.signal(libc::SIGKILL).unwrap();
        let status = reap_adopted(&controller).await.unwrap();
        assert!(libc::WIFSIGNALED(status));
        let (mut sentinel, _sentinel_guard) = unguarded_sentinel();
        let mut controller = Some(controller);
        let errors = vec!["injected outer timeout".to_owned()];
        let (controller_status, statuses, errors) =
            failure_cleanup_distributed_workers(&mut controller, &mut workers, sleep_image, errors)
                .await;
        assert!(controller_status.is_none());
        assert_sigkilled(&statuses, 2);
        let identities: BTreeSet<_> = statuses.iter().map(|(id, _)| *id).collect();
        assert_eq!(identities.len(), 2);
        assert!(errors.iter().any(|error| error.contains("timeout")));
        finish_sentinel(&mut sentinel);
    });
}

#[cfg(feature = "distributed")]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn cleanup_dedups_exact_identity_and_flags_worker_id_ambiguity() {
    if crate::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(cleanup_dedups_exact_identity_and_flags_worker_id_ambiguity)
        ),
        &[],
    ) {
        return;
    }
    let _subreaper = Subreaper::install().expect("isolated Linux subreaper");
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let (_controller_child, controller, _controller_guards) = unguarded_controller().await;
        let sleep_image = executable("/bin/sleep").unwrap();
        let mut workers = expect_worker_group_children(controller.process.pid, sleep_image);
        let first = expect_worker_group_children(controller.process.pid, sleep_image);
        merge_worker_groups(&mut workers, first).unwrap();
        assert_eq!(workers.len(), 2);
        eprintln!("dedup control: first controller and workers ready");

        let (_other_child, other_controller, _other_guards) = unguarded_controller().await;
        eprintln!("dedup control: second controller and workers ready");
        let mut other_workers =
            expect_worker_group_children(other_controller.process.pid, sleep_image);
        assert_eq!(other_workers.len(), 2);
        let error = merge_worker_groups(&mut workers, vec![other_workers.remove(0)]).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("different exact process identities")
        );
        assert_eq!(workers.len(), 3);

        other_controller.signal(libc::SIGKILL).unwrap();
        eprintln!("dedup control: second controller signaled");
        let other_controller_status = reap_adopted(&other_controller).await.unwrap();
        eprintln!("dedup control: second controller reaped");
        assert!(libc::WIFSIGNALED(other_controller_status));
        assert_eq!(libc::WTERMSIG(other_controller_status), libc::SIGKILL);
        let other_error = merge_worker_groups(&mut workers, other_workers).unwrap_err();
        assert!(
            other_error
                .to_string()
                .contains("different exact process identities")
        );
        assert_eq!(workers.len(), 4);

        let (mut sentinel, _sentinel_guard) = unguarded_sentinel();
        let mut controller = Some(controller);
        let errors = vec![error.to_string(), other_error.to_string()];
        eprintln!("dedup control: starting failure cleanup");
        let (controller_status, statuses, errors) = tokio::time::timeout(
            Duration::from_secs(60),
            failure_cleanup_distributed_workers(&mut controller, &mut workers, sleep_image, errors),
        )
        .await
        .expect("dedup control cleanup exceeded sixty seconds");
        eprintln!("dedup control: failure cleanup returned");
        let controller_status = controller_status.unwrap();
        assert!(libc::WIFSIGNALED(controller_status));
        assert_eq!(libc::WTERMSIG(controller_status), libc::SIGKILL);
        assert_sigkilled(&statuses, 4);
        assert_eq!(
            errors
                .iter()
                .filter(|error| error.contains("different exact process identities"))
                .count(),
            2
        );
        assert!(
            workers
                .iter()
                .all(|worker| worker.target.gone().unwrap_or(false))
        );
        assert!(controller.as_ref().unwrap().gone().unwrap_or(false));
        assert!(other_controller.gone().unwrap_or(false));
        finish_sentinel(&mut sentinel);
    });
}

#[cfg(feature = "distributed")]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn cleanup_reaps_pinned_zombie_and_leaves_unrelated_sentinel() {
    if crate::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(cleanup_reaps_pinned_zombie_and_leaves_unrelated_sentinel)
        ),
        &[],
    ) {
        return;
    }
    let _subreaper = Subreaper::install().expect("isolated Linux subreaper");
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let (worker, pinned, _worker_guard) = unguarded_worker(0).await;
        let sleep_image = executable("/bin/sleep").unwrap();
        let mut workers = vec![pinned];
        workers[0].target.signal(libc::SIGKILL).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let current = process(workers[0].target.process.pid)
                .unwrap()
                .expect("pinned worker disappeared before its zombie observation");
            assert_eq!(
                current.start_ticks, workers[0].target.process.start_ticks,
                "pinned worker PID was recycled"
            );
            if current.state == 'Z' {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "pinned worker did not become a zombie within five seconds"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let (mut sentinel, _sentinel_guard) = unguarded_sentinel();
        let mut controller = None;
        let (_, statuses, errors) = failure_cleanup_distributed_workers(
            &mut controller,
            &mut workers,
            sleep_image,
            Vec::new(),
        )
        .await;
        assert_sigkilled(&statuses, 1);
        assert!(errors.is_empty(), "{errors:?}");
        assert!(workers[0].target.gone().unwrap_or(false));
        finish_sentinel(&mut sentinel);
        drop(worker);
    });
}

#[cfg(feature = "distributed")]
#[test]
fn sigkill_local_distributed_controller_reaps_both_worker_groups() {
    if crate::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(sigkill_local_distributed_controller_reaps_both_worker_groups)
        ),
        &[],
    ) {
        return;
    }
    let _subreaper = Subreaper::install().expect("isolated Linux subreaper");
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    assert_local_distributed_witness(runtime.block_on(run_local_distributed_parent_death()));
}

#[cfg(any(feature = "distributed", feature = "eval-kubernetes"))]
struct LocalChildWitness {
    root: PathBuf,
    controller: Option<Process>,
    child: Option<Process>,
    additional_children: Vec<Process>,
    controller_status: Option<ExitStatus>,
    child_status: Option<i32>,
    additional_child_statuses: Vec<i32>,
    live_parent_control: bool,
    action_performed: bool,
    errors: Vec<String>,
}

#[cfg(feature = "distributed")]
async fn run_slurm_launcher_parent_death() -> LocalChildWitness {
    use std::os::unix::fs::PermissionsExt;

    let root = tempfile::tempdir().unwrap().keep();
    for path in [root.join("home"), root.join("tmp")] {
        fs::create_dir(path).unwrap();
    }
    let config = root.join("config.yaml");
    fs::write(
        &config,
        "schemaVersion: '2.0'\nbenchmark:\n  model: mock-model\n\
         \x20 tokenizer: {name: builtin}\n\
         \x20 endpoint: {url: http://127.0.0.1:9}\n\
         \x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
         \x20 phases: {type: concurrency, concurrency: 1, requests: 1}\n",
    )
    .unwrap();
    let pid_file = root.join("srun.pid");
    let stub = root.join("srun");
    fs::write(
        &stub,
        "#!/bin/sh\n\
         printf '%s\\n' \"$$\" > \"$AIPERF_TEST_SRUN_PID\"\n\
         exec /bin/sleep 31337\n",
    )
    .unwrap();
    fs::set_permissions(&stub, fs::Permissions::from_mode(0o755)).unwrap();
    let path = std::env::join_paths([
        root.clone(),
        PathBuf::from("/usr/bin"),
        PathBuf::from("/bin"),
    ])
    .unwrap();
    let binary = crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf"));
    let controller_image = executable(binary).unwrap();
    let sleep_image = executable("/bin/sleep").unwrap();
    let mut child = command(binary, &root)
        .args(["slurm", "run", "--launch", "--config"])
        .arg(&config)
        .arg("--run-dir")
        .arg(root.join("private"))
        .env("PATH", path)
        .env("AIPERF_TEST_SRUN_PID", &pid_file)
        .env("SLURM_JOB_ID", "424242")
        .env("SLURM_NTASKS", "3")
        .env_remove("SLURM_STEP_ID")
        .env_remove("SLURM_STEPID")
        .env_remove("SLURM_TASK_PID")
        .env_remove("SLURM_PROCID")
        .env_remove("SLURM_LOCALID")
        .env_remove("SLURM_NODEID")
        .stdout(Stdio::from(
            File::create(root.join("slurm-launcher.stdout")).unwrap(),
        ))
        .stderr(Stdio::from(
            File::create(root.join("slurm-launcher.stderr")).unwrap(),
        ))
        .spawn()
        .unwrap();
    let controller_pid = child.id().unwrap();
    let mut controller = None;
    let mut srun = None;
    let mut additional_srun = Vec::new();
    let mut additional_children = Vec::new();
    let mut additional_child_statuses = Vec::new();
    let mut controller_status = None;
    let mut child_status = None;
    let mut live_parent_control = false;
    let mut action_performed = false;
    let mut errors = Vec::new();
    let result = tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            if let Some(exited) = child.try_wait()? {
                controller_status = Some(exited);
                bail!("SLURM launcher exited before its local srun child was ready");
            }
            if controller.is_none()
                && process(controller_pid)?.is_some_and(|process| {
                    process.executable == Some(controller_image) && !process.argv.is_empty()
                })
            {
                controller = Some(Target::open(
                    controller_pid,
                    std::process::id(),
                    controller_image,
                    "--launch",
                )?);
            }
            if controller.is_some() && srun.is_none() {
                let pid = fs::read_to_string(&pid_file)
                    .ok()
                    .and_then(|text| text.trim().parse::<u32>().ok());
                if let Some(pid) = pid
                    && process(pid)?.is_some_and(|process| {
                        process.parent == controller_pid
                            && process.executable == Some(sleep_image)
                            && process.argv.iter().any(|arg| arg == "31337")
                    })
                {
                    srun = Some(Target::open(pid, controller_pid, sleep_image, "31337")?);
                }
            }
            if srun.is_some() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let launcher = controller.as_ref().context("launcher was not pinned")?;
        let local_srun = srun.as_ref().context("local srun was not pinned")?;
        ensure_live_child(launcher, std::process::id())?;
        ensure_live_child(local_srun, controller_pid)?;
        // Negative control: the exact local srun process stays alive with its
        // launcher. This proves nothing about ranks on remote SLURM nodes.
        live_parent_control = true;
        launcher.signal(libc::SIGKILL)?;
        action_performed = true;
        controller_status = Some(child.wait().await?);
        let status = reap_adopted(local_srun).await?;
        ensure!(
            libc::WIFSIGNALED(status) && libc::WTERMSIG(status) == libc::SIGKILL,
            "local srun had wait status {status:#x}, expected SIGKILL"
        );
        ensure!(
            local_srun.gone()?,
            "local srun remains present (including zombie) after exact reap"
        );
        child_status = Some(status);
        Ok::<_, anyhow::Error>(())
    })
    .await;
    match result {
        Ok(Ok(())) => {}
        other => errors.push(format!(
            "local SLURM launcher parent-death proof: {other:?}"
        )),
    }
    if !errors.is_empty()
        || controller_status.is_none()
        || srun.as_ref().is_some_and(|s| !s.gone().unwrap_or(false))
    {
        if srun.is_none() {
            let (mut found, mut discovery_errors) =
                image_child_or_adopted(controller_pid, sleep_image, "31337");
            errors.append(&mut discovery_errors);
            if !found.is_empty() {
                srun = Some(found.remove(0));
                additional_srun = found;
            }
        }
        signal_additional_targets(&additional_srun, "additional local srun", &mut errors);
        if let Some(launcher) = controller.as_ref()
            && !launcher.gone().unwrap_or(false)
        {
            let _ = launcher.signal(libc::SIGKILL);
        } else if controller_status.is_none() {
            let _ = child.start_kill();
        }
        if let Some(local_srun) = srun.as_ref()
            && !local_srun.gone().unwrap_or(false)
        {
            let _ = local_srun.signal(libc::SIGKILL);
        }
        if controller_status.is_none() {
            match tokio::time::timeout(Duration::from_secs(5), child.wait()).await {
                Ok(Ok(exited)) => controller_status = Some(exited),
                other => errors.push(format!("fallback SLURM launcher reap: {other:?}")),
            }
        }
        if let Some(local_srun) = srun.as_ref()
            && !local_srun.gone().unwrap_or(false)
        {
            match tokio::time::timeout(Duration::from_secs(5), reap_adopted(local_srun)).await {
                Ok(Ok(status)) => child_status = Some(status),
                other => errors.push(format!("fallback local srun reap: {other:?}")),
            }
        }
        let (processes, statuses) =
            reap_additional_targets(additional_srun, "additional local srun", &mut errors).await;
        additional_children = processes;
        additional_child_statuses = statuses;
    }
    let witness = LocalChildWitness {
        root,
        controller: controller.map(|target| target.process),
        child: srun.map(|target| target.process),
        additional_children,
        controller_status,
        child_status,
        additional_child_statuses,
        live_parent_control,
        action_performed,
        errors,
    };
    fs::write(
        witness.root.join("slurm-witness.json"),
        serde_json::to_vec_pretty(&json!({
            "controller": &witness.controller,
            "local_srun": &witness.child,
            "additional_local_srun": &witness.additional_children,
            "controller_signal": witness.controller_status.and_then(|status| status.signal()),
            "local_srun_wait_status": witness.child_status,
            "additional_local_srun_wait_statuses": &witness.additional_child_statuses,
            "live_parent_control": witness.live_parent_control,
            "action_performed": witness.action_performed,
            "errors": &witness.errors,
            "scope": "local srun only; no remote rank reclaim claim",
        }))
        .unwrap(),
    )
    .unwrap();
    eprintln!(
        "retained local SLURM launcher parent-death witness: {}",
        witness.root.display()
    );
    witness
}

#[cfg(feature = "distributed")]
#[test]
fn sigkill_slurm_launcher_reaps_local_srun_child() {
    if crate::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(sigkill_slurm_launcher_reaps_local_srun_child)
        ),
        &[],
    ) {
        return;
    }
    let _subreaper = Subreaper::install().expect("isolated Linux subreaper");
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    assert_local_child_witness(&runtime.block_on(run_slurm_launcher_parent_death()));
}

#[cfg(any(feature = "distributed", feature = "eval-kubernetes"))]
fn assert_local_child_witness(witness: &LocalChildWitness) {
    assert!(
        witness.errors.is_empty(),
        "{:?}: {}",
        witness.errors,
        witness.root.display()
    );
    assert!(witness.live_parent_control && witness.action_performed);
    assert_eq!(
        witness.controller_status.and_then(|status| status.signal()),
        Some(libc::SIGKILL)
    );
    let controller = witness.controller.as_ref().unwrap();
    let child = witness.child.as_ref().unwrap();
    assert_eq!(controller.parent, std::process::id());
    assert_eq!(child.parent, controller.pid);
    assert!(witness.additional_children.is_empty());
    assert!(witness.additional_child_statuses.is_empty());
    let status = witness.child_status.unwrap();
    assert!(libc::WIFSIGNALED(status));
    assert_eq!(libc::WTERMSIG(status), libc::SIGKILL);
}

#[cfg(feature = "eval-kubernetes")]
const KUBE_ENGINE_CONTROLLER_ENV: &str = "AIPERF_TEST_KUBE_ENGINE_CONTROLLER";

#[cfg(feature = "eval-kubernetes")]
fn kube_engine_controller() {
    let mut command = std::process::Command::new("/bin/sleep");
    command.arg("31337");
    let _engine = aiperf::kube::deployment::process::NativeEngine::spawn(command)
        .expect("spawn exact kube native engine child");
    loop {
        std::thread::park();
    }
}

#[cfg(feature = "eval-kubernetes")]
async fn run_kube_engine_parent_death() -> LocalChildWitness {
    let root = tempfile::tempdir().unwrap().keep();
    for path in [root.join("home"), root.join("tmp")] {
        fs::create_dir(path).unwrap();
    }
    let binary = std::env::current_exe().unwrap();
    let controller_image = executable(&binary).unwrap();
    let engine_image = executable("/bin/sleep").unwrap();
    let test_name = concat!(
        module_path!(),
        "::",
        stringify!(sigkill_kube_controller_reaps_local_engine)
    )
    .split_once("::")
    .unwrap()
    .1;
    let mut child = command(binary.to_str().expect("UTF-8 test executable"), &root)
        .args(["--exact", test_name, "--nocapture", "--test-threads=1"])
        .env(KUBE_ENGINE_CONTROLLER_ENV, "1")
        .stdout(Stdio::from(
            File::create(root.join("kube-controller.stdout")).unwrap(),
        ))
        .stderr(Stdio::from(
            File::create(root.join("kube-controller.stderr")).unwrap(),
        ))
        .spawn()
        .unwrap();
    let controller_pid = child.id().unwrap();
    let mut controller = None;
    let mut engine = None;
    let mut additional_engines = Vec::new();
    let mut additional_children = Vec::new();
    let mut additional_child_statuses = Vec::new();
    let mut controller_status = None;
    let mut child_status = None;
    let mut live_parent_control = false;
    let mut action_performed = false;
    let mut errors = Vec::new();
    let result = tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            if let Some(exited) = child.try_wait()? {
                controller_status = Some(exited);
                bail!("kube controller fixture exited before its engine was ready");
            }
            if controller.is_none()
                && process(controller_pid)?.is_some_and(|process| {
                    process.executable == Some(controller_image) && !process.argv.is_empty()
                })
            {
                controller = Some(Target::open(
                    controller_pid,
                    std::process::id(),
                    controller_image,
                    test_name,
                )?);
            }
            if controller.is_some() && engine.is_none() {
                engine = image_child(controller_pid, engine_image, "31337")?;
            }
            if engine.is_some() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let kube_controller = controller.as_ref().context("controller was not pinned")?;
        let native_engine = engine.as_ref().context("native engine was not pinned")?;
        ensure_live_child(kube_controller, std::process::id())?;
        ensure_live_child(native_engine, controller_pid)?;
        // Negative control: NativeEngine's exact local child stays alive while
        // its controller lives. No remote task Pod reclaim is inferred here.
        live_parent_control = true;
        kube_controller.signal(libc::SIGKILL)?;
        action_performed = true;
        controller_status = Some(child.wait().await?);
        let status = reap_adopted(native_engine).await?;
        ensure!(
            libc::WIFSIGNALED(status) && libc::WTERMSIG(status) == libc::SIGKILL,
            "native engine had wait status {status:#x}, expected SIGKILL"
        );
        ensure!(
            native_engine.gone()?,
            "native engine remains present (including zombie) after exact reap"
        );
        child_status = Some(status);
        Ok::<_, anyhow::Error>(())
    })
    .await;
    match result {
        Ok(Ok(())) => {}
        other => errors.push(format!("kube native engine parent-death proof: {other:?}")),
    }
    if !errors.is_empty()
        || controller_status.is_none()
        || engine.as_ref().is_some_and(|e| !e.gone().unwrap_or(false))
    {
        if engine.is_none() {
            let (mut found, mut discovery_errors) =
                image_child_or_adopted(controller_pid, engine_image, "31337");
            errors.append(&mut discovery_errors);
            if !found.is_empty() {
                engine = Some(found.remove(0));
                additional_engines = found;
            }
        }
        signal_additional_targets(&additional_engines, "additional kube engine", &mut errors);
        if let Some(kube_controller) = controller.as_ref()
            && !kube_controller.gone().unwrap_or(false)
        {
            let _ = kube_controller.signal(libc::SIGKILL);
        } else if controller_status.is_none() {
            let _ = child.start_kill();
        }
        if let Some(native_engine) = engine.as_ref()
            && !native_engine.gone().unwrap_or(false)
        {
            let _ = native_engine.signal(libc::SIGKILL);
        }
        if controller_status.is_none() {
            match tokio::time::timeout(Duration::from_secs(5), child.wait()).await {
                Ok(Ok(exited)) => controller_status = Some(exited),
                other => errors.push(format!("fallback kube controller reap: {other:?}")),
            }
        }
        if let Some(native_engine) = engine.as_ref()
            && !native_engine.gone().unwrap_or(false)
        {
            match tokio::time::timeout(Duration::from_secs(5), reap_adopted(native_engine)).await {
                Ok(Ok(status)) => child_status = Some(status),
                other => errors.push(format!("fallback kube native engine reap: {other:?}")),
            }
        }
        let (processes, statuses) =
            reap_additional_targets(additional_engines, "additional kube engine", &mut errors)
                .await;
        additional_children = processes;
        additional_child_statuses = statuses;
    }
    let witness = LocalChildWitness {
        root,
        controller: controller.map(|target| target.process),
        child: engine.map(|target| target.process),
        additional_children,
        controller_status,
        child_status,
        additional_child_statuses,
        live_parent_control,
        action_performed,
        errors,
    };
    fs::write(
        witness.root.join("kube-witness.json"),
        serde_json::to_vec_pretty(&json!({
            "controller": &witness.controller,
            "local_engine": &witness.child,
            "additional_local_engines": &witness.additional_children,
            "controller_signal": witness.controller_status.and_then(|status| status.signal()),
            "local_engine_wait_status": witness.child_status,
            "additional_local_engine_wait_statuses": &witness.additional_child_statuses,
            "live_parent_control": witness.live_parent_control,
            "action_performed": witness.action_performed,
            "errors": &witness.errors,
            "scope": "NativeEngine local child only; no remote Pod reclaim claim",
        }))
        .unwrap(),
    )
    .unwrap();
    eprintln!(
        "retained kube native engine parent-death witness: {}",
        witness.root.display()
    );
    witness
}

#[cfg(feature = "eval-kubernetes")]
#[test]
fn sigkill_kube_controller_reaps_local_engine() {
    if std::env::var_os(KUBE_ENGINE_CONTROLLER_ENV).is_some() {
        kube_engine_controller();
        return;
    }
    if crate::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(sigkill_kube_controller_reaps_local_engine)
        ),
        &[],
    ) {
        return;
    }
    let _subreaper = Subreaper::install().expect("isolated Linux subreaper");
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    assert_local_child_witness(&runtime.block_on(run_kube_engine_parent_death()));
}

fn run(action: Action) {
    let _subreaper = Subreaper::install().expect("isolated Linux subreaper");
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    assert_witness(runtime.block_on(run_fixture(action)));
}

#[test]
fn sigint_parent_cancels_held_graph_and_reaps_engine() {
    if crate::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(sigint_parent_cancels_held_graph_and_reaps_engine)
        ),
        &[],
    ) {
        return;
    }
    run(Action::Interrupt);
}

#[test]
fn sigterm_parent_cancels_held_graph_and_reaps_engine() {
    if crate::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(sigterm_parent_cancels_held_graph_and_reaps_engine)
        ),
        &[],
    ) {
        return;
    }
    run(Action::Terminate);
}

#[test]
fn sigkill_parent_ends_owned_graph_child_without_final_commit() {
    if crate::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(sigkill_parent_ends_owned_graph_child_without_final_commit)
        ),
        &[],
    ) {
        return;
    }
    run(Action::KillParent);
}

#[test]
fn sigkill_engine_fails_parent_on_eof_and_reaps_child() {
    if crate::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(sigkill_engine_fails_parent_on_eof_and_reaps_child)
        ),
        &[],
    ) {
        return;
    }
    run(Action::KillEngine);
}
