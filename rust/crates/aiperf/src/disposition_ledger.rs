// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The private disposition-ledger grant, its parent-to-engine handoff and its
//! engine adoption.
//!
//! An external launcher
//! grants two inherited descriptors to `aiperf profile`: a writable ledger sink
//! and a bootstrap it writes after spawning, naming the exact process it
//! started. The parent validates that binding, then hands the sink and its
//! validated binding to the `--execute-v2` engine through the same custody
//! pattern as [`crate::execution_credentials`]: an owner-only anonymous file,
//! descriptors at 64 or above, close-on-exec cleared only in that child. The
//! engine re-validates its parent, its executable and its request.
//!
//! Refusals name the failed check and never echo a supplied value. Ordinary
//! profiles never set either variable and construct nothing here.
//!
//! # Portability
//!
//! The mechanism needs inherited descriptors and Linux `/proc` process
//! identity. Every other platform refuses the opt-in rather than running
//! without the requested ledger or with an unvalidated sink.

/// Launcher-facing variable naming the inherited writable ledger descriptor.
pub const LEDGER_FD_ENV: &str = "AIPERF_PRIVATE_DISPOSITION_LEDGER_FD";

/// Launcher-facing variable naming the inherited bootstrap descriptor.
pub const BOOTSTRAP_FD_ENV: &str = "AIPERF_PRIVATE_DISPOSITION_BOOTSTRAP_FD";

/// Parent-to-engine variable naming the private handoff descriptor.
pub const HANDOFF_FD_ENV: &str = "AIPERF_PRIVATE_DISPOSITION_HANDOFF_FD";

/// Launcher bootstrap schema identifier.
pub const BOOTSTRAP_SCHEMA: &str = "aiperf.private-disposition-bootstrap.v1";

#[cfg(target_os = "linux")]
const HANDOFF_SCHEMA: &str = "aiperf.private-disposition-handoff.v1";

#[cfg(target_os = "linux")]
const MAX_BOOTSTRAP_BYTES: u64 = 16 * 1024;

/// How long the parent waits for the launcher to finish writing the bootstrap.
#[cfg(target_os = "linux")]
const BOOTSTRAP_DEADLINE: std::time::Duration = std::time::Duration::from_secs(30);

/// How long the engine waits for the ledger writer after the run.
const CLOSE_DEADLINE: std::time::Duration = std::time::Duration::from_secs(30);

/// Maximum bytes of an opaque external label (`arm`, `launch_receipt_id`).
const MAX_LABEL_BYTES: usize = 128;

/// The launcher's bootstrap document. Unknown fields are refused.
#[derive(Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LauncherBootstrap {
    /// Must equal [`BOOTSTRAP_SCHEMA`].
    pub schema_version: String,
    /// Opaque trial/arm label owned by the launcher.
    pub arm: String,
    /// Opaque external launch receipt identifier.
    pub launch_receipt_id: String,
    /// SHA-256 of the complete executable the launcher started.
    pub executable_sha256: String,
    /// The kernel identity of the exact process the launcher started.
    pub process: aiperf_core::host_probe::process_memory::KernelProcessIdentity,
}

/// The binding the parent validated and forwards to the engine.
#[cfg(target_os = "linux")]
#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct EngineHandoff {
    schema_version: String,
    benchmark_id: String,
    arm: String,
    launch_receipt_id: String,
    executable_sha256: String,
    parent: aiperf_core::host_probe::process_memory::KernelProcessIdentity,
    ledger_fd: i32,
}

/// Validate a bootstrap document's own fields, independent of any process.
///
/// # Errors
///
/// Names the first failed check, never the supplied value.
pub fn validate_bootstrap_fields(bootstrap: &LauncherBootstrap) -> anyhow::Result<()> {
    anyhow::ensure!(
        bootstrap.schema_version == BOOTSTRAP_SCHEMA,
        "the bootstrap schema_version is not {BOOTSTRAP_SCHEMA}"
    );
    anyhow::ensure!(
        is_label(&bootstrap.arm),
        "the bootstrap arm is not a bounded identifier"
    );
    anyhow::ensure!(
        is_label(&bootstrap.launch_receipt_id),
        "the bootstrap launch_receipt_id is not a bounded identifier"
    );
    anyhow::ensure!(
        is_sha256_hex(&bootstrap.executable_sha256),
        "the bootstrap executable_sha256 is not 64 lowercase hexadecimal digits"
    );
    Ok(())
}

/// Non-empty, at most [`MAX_LABEL_BYTES`], `[A-Za-z0-9._:-]` only.
fn is_label(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_LABEL_BYTES
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b':' | b'-'))
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// Decode one bootstrap strictly; malformed content is refused without echo.
///
/// # Errors
///
/// Refuses unknown fields, missing fields and malformed JSON.
pub fn decode_bootstrap(bytes: &[u8]) -> anyhow::Result<LauncherBootstrap> {
    let bootstrap: LauncherBootstrap = serde_json::from_slice(bytes)
        .map_err(|_| anyhow::anyhow!("the private disposition bootstrap is malformed"))?;
    validate_bootstrap_fields(&bootstrap)?;
    Ok(bootstrap)
}

/// The adopted launcher grant, held until exactly one engine consumes it.
#[cfg(target_os = "linux")]
struct ParentGrant {
    ledger: std::fs::File,
    bootstrap: LauncherBootstrap,
    parent: aiperf_core::host_probe::process_memory::KernelProcessIdentity,
}

/// Grant custody: never requested, held, or consumed by the one allowed engine.
#[cfg(target_os = "linux")]
enum GrantState {
    NotRequested,
    Held(Box<ParentGrant>),
    Consumed,
}

#[cfg(target_os = "linux")]
static GRANT: std::sync::Mutex<GrantState> = std::sync::Mutex::new(GrantState::NotRequested);

#[cfg(target_os = "linux")]
fn grant_state() -> std::sync::MutexGuard<'static, GrantState> {
    // The guarded value is replaced whole; a poisoned lock holds a coherent state.
    GRANT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Adopt and validate the launcher's grant, if one was requested.
///
/// Called once at `profile` start, before any subprocess can inherit the
/// descriptors. Both variables absent is an ordinary profile.
///
/// # Errors
///
/// Refuses an ambiguous request (one variable), an invalid descriptor, a
/// malformed or late bootstrap, a process or executable mismatch, or any
/// platform other than Linux.
pub fn adopt_launcher_grant() -> anyhow::Result<()> {
    let ledger = std::env::var_os(LEDGER_FD_ENV);
    let bootstrap = std::env::var_os(BOOTSTRAP_FD_ENV);
    match (ledger, bootstrap) {
        (None, None) => Ok(()),
        (Some(_), None) | (None, Some(_)) => Err(anyhow::anyhow!(
            "private disposition ledger requires both {LEDGER_FD_ENV} and {BOOTSTRAP_FD_ENV}"
        )),
        (Some(ledger), Some(bootstrap)) => adopt_requested_grant(&ledger, &bootstrap),
    }
}

#[cfg(not(target_os = "linux"))]
fn adopt_requested_grant(
    _ledger: &std::ffi::OsStr,
    _bootstrap: &std::ffi::OsStr,
) -> anyhow::Result<()> {
    Err(anyhow::anyhow!(
        "the private disposition ledger requires Linux inherited descriptors and /proc process \
         identity; this platform refuses it"
    ))
}

#[cfg(target_os = "linux")]
fn adopt_requested_grant(
    ledger: &std::ffi::OsStr,
    bootstrap: &std::ffi::OsStr,
) -> anyhow::Result<()> {
    let ledger_fd = parse_descriptor(ledger, 3, LEDGER_FD_ENV)?;
    let bootstrap_fd = parse_descriptor(bootstrap, 3, BOOTSTRAP_FD_ENV)?;
    anyhow::ensure!(
        ledger_fd != bootstrap_fd,
        "{LEDGER_FD_ENV} and {BOOTSTRAP_FD_ENV} name the same descriptor"
    );
    let mut state = grant_state();
    anyhow::ensure!(
        matches!(*state, GrantState::NotRequested),
        "the private disposition grant was already adopted"
    );
    // Close-on-exec first, before any check can return: no other subprocess
    // may inherit either descriptor, accepted or refused.
    let ledger = adopt_descriptor(ledger_fd, LEDGER_FD_ENV)?;
    let bootstrap = adopt_descriptor(bootstrap_fd, BOOTSTRAP_FD_ENV)?;
    require_ledger_sink(&ledger, LEDGER_FD_ENV)?;
    let bytes = read_bootstrap(bootstrap)?;
    let bootstrap = decode_bootstrap(&bytes)?;
    let parent = aiperf_core::host_probe::process_memory::KernelProcessIdentity::current()
        .map_err(|_| anyhow::anyhow!("cannot observe this process's kernel identity"))?;
    anyhow::ensure!(
        bootstrap.process == parent,
        "the bootstrap process identity does not name this process"
    );
    anyhow::ensure!(
        current_executable_sha256()? == bootstrap.executable_sha256,
        "the bootstrap executable_sha256 does not match this executable"
    );
    *state = GrantState::Held(Box::new(ParentGrant {
        ledger,
        bootstrap,
        parent,
    }));
    Ok(())
}

/// Refuse a schedule the single-trial grant cannot attest.
///
/// # Errors
///
/// When a grant is held and the schedule has more than one run.
pub fn require_single_run(runs: usize) -> anyhow::Result<()> {
    #[cfg(target_os = "linux")]
    {
        if matches!(*grant_state(), GrantState::Held(_)) {
            anyhow::ensure!(
                runs == 1,
                "the private disposition ledger attests exactly one local trial; this profile \
                 schedules {runs}"
            );
        }
    }
    let _ = runs;
    Ok(())
}

/// Refuse a grant that no local engine consumed.
///
/// # Errors
///
/// When a grant was adopted but the profile finished without handing it to
/// an engine (for example a distributed or delegated execution path).
pub fn require_consumed() -> anyhow::Result<()> {
    #[cfg(target_os = "linux")]
    {
        anyhow::ensure!(
            !matches!(*grant_state(), GrantState::Held(_)),
            "the private disposition ledger grant was never handed to a local engine"
        );
    }
    Ok(())
}

/// Hand the held grant to this engine child, once.
///
/// Returns the descriptors the caller must keep alive through `spawn`;
/// `None` for an ordinary profile.
///
/// # Errors
///
/// Refuses a second engine for one grant, an unbounded benchmark identifier,
/// or a failure to create the private handoff.
#[cfg(target_os = "linux")]
pub fn prepare_engine_handoff(
    command: &mut std::process::Command,
    benchmark_id: &str,
) -> anyhow::Result<Option<EngineHandoffGuard>> {
    command.env_remove(LEDGER_FD_ENV);
    command.env_remove(BOOTSTRAP_FD_ENV);
    command.env_remove(HANDOFF_FD_ENV);
    let mut state = grant_state();
    let grant = match std::mem::replace(&mut *state, GrantState::Consumed) {
        GrantState::NotRequested => {
            *state = GrantState::NotRequested;
            // A launcher grant that reached an engine spawn without passing
            // adoption came through an entry point that never validated it.
            anyhow::ensure!(
                std::env::var_os(LEDGER_FD_ENV).is_none()
                    && std::env::var_os(BOOTSTRAP_FD_ENV).is_none(),
                "the private disposition ledger grant was not adopted by this command"
            );
            return Ok(None);
        }
        GrantState::Consumed => {
            return Err(anyhow::anyhow!(
                "the private disposition ledger grant attests exactly one engine"
            ));
        }
        GrantState::Held(grant) => grant,
    };
    // The run's identifier is generated during planning, so the launcher
    // cannot pre-bind it; the parent binds it here and the engine refuses a
    // request naming any other benchmark.
    anyhow::ensure!(
        is_label(benchmark_id),
        "the resolved benchmark_id is not a bounded identifier"
    );
    let ledger = duplicate_above_64(&grant.ledger, "ledger")?;
    let handoff = EngineHandoff {
        schema_version: HANDOFF_SCHEMA.to_owned(),
        benchmark_id: benchmark_id.to_owned(),
        arm: grant.bootstrap.arm.clone(),
        launch_receipt_id: grant.bootstrap.launch_receipt_id.clone(),
        executable_sha256: grant.bootstrap.executable_sha256.clone(),
        parent: grant.parent.clone(),
        ledger_fd: std::os::fd::AsRawFd::as_raw_fd(&ledger),
    };
    let handoff = write_private_handoff(&serde_json::to_vec(&handoff)?)?;
    let handoff_fd = std::os::fd::AsRawFd::as_raw_fd(&handoff);
    let ledger_fd = std::os::fd::AsRawFd::as_raw_fd(&ledger);
    command.env(HANDOFF_FD_ENV, handoff_fd.to_string());
    use std::os::unix::process::CommandExt;
    // SAFETY: the closure performs only async-signal-safe fcntl calls; the
    // parent retains both descriptors through spawn, and only this child
    // clears close-on-exec.
    unsafe {
        command.pre_exec(move || {
            for descriptor in [handoff_fd, ledger_fd] {
                if libc::fcntl(descriptor, libc::F_SETFD, 0) == -1 {
                    return Err(std::io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }
    Ok(Some(EngineHandoffGuard {
        _ledger: ledger,
        _handoff: handoff,
    }))
}

/// Descriptors the parent keeps open until the engine child has spawned.
#[cfg(target_os = "linux")]
pub struct EngineHandoffGuard {
    _ledger: std::fs::File,
    _handoff: std::fs::File,
}

/// Non-Linux platforms refuse the grant at adoption, so no handoff exists.
///
/// # Errors
///
/// Never; the variables are still removed from the child environment.
#[cfg(not(target_os = "linux"))]
pub fn prepare_engine_handoff(
    command: &mut std::process::Command,
    _benchmark_id: &str,
) -> anyhow::Result<Option<()>> {
    command.env_remove(LEDGER_FD_ENV);
    command.env_remove(BOOTSTRAP_FD_ENV);
    command.env_remove(HANDOFF_FD_ENV);
    Ok(None)
}

thread_local! {
    static ENGINE_LEDGER: std::cell::RefCell<Option<aiperf_engine::kernel::capture_ledger::CaptureLedger>> =
        const { std::cell::RefCell::new(None) };
}

/// Adopt the parent's handoff in the `--execute-v2` engine, if present.
///
/// The started ledger is retained on this thread for
/// [`run_with_engine_ledger`].
///
/// # Errors
///
/// Refuses a handoff that is not private bounded material, a parent that is
/// not the validated process, a different executable, a different benchmark,
/// an invalid ledger descriptor, or any platform other than Linux.
pub fn adopt_engine_handoff(benchmark_id: &str) -> anyhow::Result<()> {
    let Some(descriptor) = std::env::var_os(HANDOFF_FD_ENV) else {
        return Ok(());
    };
    let ledger = start_engine_ledger(&descriptor, benchmark_id)?;
    ENGINE_LEDGER.with(|slot| *slot.borrow_mut() = Some(ledger));
    Ok(())
}

/// Whether this engine adopted a ledger handoff.
pub fn has_engine_ledger() -> bool {
    ENGINE_LEDGER.with(|slot| slot.borrow().is_some())
}

#[cfg(not(target_os = "linux"))]
fn start_engine_ledger(
    _descriptor: &std::ffi::OsStr,
    _benchmark_id: &str,
) -> anyhow::Result<aiperf_engine::kernel::capture_ledger::CaptureLedger> {
    Err(anyhow::anyhow!(
        "the private disposition ledger requires Linux inherited descriptors and /proc process \
         identity; this platform refuses it"
    ))
}

#[cfg(target_os = "linux")]
fn start_engine_ledger(
    descriptor: &std::ffi::OsStr,
    benchmark_id: &str,
) -> anyhow::Result<aiperf_engine::kernel::capture_ledger::CaptureLedger> {
    use aiperf_core::host_probe::process_memory::KernelProcessIdentity;
    use std::io::Read;
    use std::os::unix::fs::MetadataExt;

    let descriptor = parse_descriptor(descriptor, 64, HANDOFF_FD_ENV)?;
    let mut file = adopt_descriptor(descriptor, HANDOFF_FD_ENV)?;
    let metadata = file
        .metadata()
        .map_err(|_| anyhow::anyhow!("the private disposition handoff is unavailable"))?;
    // SAFETY: geteuid has no preconditions.
    let euid = unsafe { libc::geteuid() };
    anyhow::ensure!(
        metadata.is_file()
            && metadata.uid() == euid
            && metadata.mode() & 0o077 == 0
            && metadata.len() <= MAX_BOOTSTRAP_BYTES,
        "the private disposition handoff is not private bounded material"
    );
    let mut bytes = Vec::new();
    (&mut file)
        .take(MAX_BOOTSTRAP_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| anyhow::anyhow!("the private disposition handoff is unreadable"))?;
    drop(file);
    let handoff: EngineHandoff = serde_json::from_slice(&bytes)
        .map_err(|_| anyhow::anyhow!("the private disposition handoff is malformed"))?;
    anyhow::ensure!(
        handoff.schema_version == HANDOFF_SCHEMA
            && is_label(&handoff.benchmark_id)
            && is_label(&handoff.arm)
            && is_label(&handoff.launch_receipt_id)
            && is_sha256_hex(&handoff.executable_sha256),
        "the private disposition handoff is malformed"
    );
    // The ledger descriptor is adopted (and made close-on-exec) before any
    // further check, so a refused handoff never leaks it to a grandchild.
    let ledger_fd = handoff.ledger_fd;
    anyhow::ensure!(
        ledger_fd >= 64 && ledger_fd != descriptor,
        "the handoff ledger descriptor is invalid"
    );
    let ledger = adopt_descriptor(ledger_fd, "the handoff ledger descriptor")?;
    require_ledger_sink(&ledger, "the handoff ledger descriptor")?;
    let parent_pid = std::os::unix::process::parent_id();
    let parent = KernelProcessIdentity::observe(parent_pid)
        .map_err(|_| anyhow::anyhow!("cannot observe the parent's kernel identity"))?;
    anyhow::ensure!(
        parent == handoff.parent,
        "the private disposition handoff does not come from the validated parent"
    );
    anyhow::ensure!(
        current_executable_sha256()? == handoff.executable_sha256,
        "this engine's executable does not match the validated executable"
    );
    anyhow::ensure!(
        handoff.benchmark_id == benchmark_id,
        "the private disposition handoff names a different benchmark"
    );
    let engine = KernelProcessIdentity::current()
        .map_err(|_| anyhow::anyhow!("cannot observe this engine's kernel identity"))?;
    aiperf_engine::kernel::capture_ledger::CaptureLedger::start(
        ledger,
        aiperf_engine::kernel::capture_ledger::LedgerBinding {
            benchmark_id: handoff.benchmark_id,
            arm: handoff.arm,
            launch_receipt_id: handoff.launch_receipt_id,
            executable_sha256: handoff.executable_sha256,
            launcher_attested_process: handoff.parent,
            engine_process: engine,
        },
    )
    .map_err(|_| anyhow::anyhow!("cannot start the private disposition ledger writer"))
}

/// Run `execute` with this thread's adopted ledger installed, then close it.
///
/// Without an adopted ledger this is exactly `execute()`. The close wait is
/// bounded; an incomplete ledger is logged and never changes the run's
/// result, exit status or artifacts.
pub fn run_with_engine_ledger<T>(execute: impl FnOnce() -> T) -> T {
    let Some(ledger) = ENGINE_LEDGER.with(|slot| slot.borrow_mut().take()) else {
        return execute();
    };
    let result = {
        let _scope = ledger.enter_scope();
        execute()
    };
    match ledger.close_and_wait(CLOSE_DEADLINE) {
        aiperf_engine::kernel::capture_ledger::LedgerClose::Delivered(completion)
            if completion.stream_complete =>
        {
            tracing::debug!(
                accepted = completion.accepted,
                dispositions = completion.dispositions,
                "private disposition ledger delivered"
            );
        }
        outcome => tracing::warn!(
            outcome = ?outcome,
            "private disposition ledger is incomplete; benchmark results are unaffected"
        ),
    }
    result
}

/// Parse an inherited descriptor number at or above `minimum`.
#[cfg(target_os = "linux")]
fn parse_descriptor(value: &std::ffi::OsStr, minimum: i32, name: &str) -> anyhow::Result<i32> {
    value
        .to_str()
        .filter(|text| !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit()))
        .and_then(|text| text.parse::<i32>().ok())
        .filter(|fd| *fd >= minimum)
        .ok_or_else(|| anyhow::anyhow!("{name} is not a descriptor number at or above {minimum}"))
}

/// Take ownership of an inherited descriptor and make it close-on-exec.
#[cfg(target_os = "linux")]
fn adopt_descriptor(descriptor: i32, name: &str) -> anyhow::Result<std::fs::File> {
    use std::os::fd::FromRawFd;
    // SAFETY: F_SETFD on an arbitrary integer is defined; it fails with EBADF
    // for a closed descriptor, which is refused before ownership is taken.
    let is_open = unsafe { libc::fcntl(descriptor, libc::F_SETFD, libc::FD_CLOEXEC) } != -1;
    anyhow::ensure!(is_open, "{name} does not name an open descriptor");
    // SAFETY: this module is the sole consumer of the explicitly granted
    // descriptor, which is open; the returned file owns and closes it.
    Ok(unsafe { std::fs::File::from_raw_fd(descriptor) })
}

/// Accept only a writable regular file or FIFO as a ledger sink.
#[cfg(target_os = "linux")]
fn require_ledger_sink(file: &std::fs::File, name: &str) -> anyhow::Result<()> {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::FileTypeExt;
    let file_type = file
        .metadata()
        .map_err(|_| anyhow::anyhow!("{name} is unavailable"))?
        .file_type();
    anyhow::ensure!(
        file_type.is_file() || file_type.is_fifo(),
        "{name} is not a regular file or FIFO"
    );
    // SAFETY: F_GETFL on an owned open descriptor has no other effect.
    let flags = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFL) };
    anyhow::ensure!(
        flags != -1 && matches!(flags & libc::O_ACCMODE, libc::O_WRONLY | libc::O_RDWR),
        "{name} is not open for writing"
    );
    Ok(())
}

/// Read the launcher's bootstrap to EOF within a size bound and a deadline.
#[cfg(target_os = "linux")]
fn read_bootstrap(file: std::fs::File) -> anyhow::Result<Vec<u8>> {
    use std::io::Read;
    use std::os::fd::AsRawFd;
    let descriptor = file.as_raw_fd();
    // SAFETY: F_GETFL/F_SETFL on an owned open descriptor.
    let flags = unsafe { libc::fcntl(descriptor, libc::F_GETFL) };
    anyhow::ensure!(
        flags != -1 && matches!(flags & libc::O_ACCMODE, libc::O_RDONLY | libc::O_RDWR),
        "{BOOTSTRAP_FD_ENV} is not open for reading"
    );
    // SAFETY: as above.
    let nonblocking = unsafe { libc::fcntl(descriptor, libc::F_SETFL, flags | libc::O_NONBLOCK) };
    anyhow::ensure!(nonblocking != -1, "{BOOTSTRAP_FD_ENV} cannot be read");
    let deadline = std::time::Instant::now() + BOOTSTRAP_DEADLINE;
    let mut bytes = Vec::new();
    let mut reader = file.take(MAX_BOOTSTRAP_BYTES + 1);
    let mut chunk = [0_u8; 4096];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(read) => bytes.extend_from_slice(&chunk[..read]),
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                anyhow::ensure!(
                    !remaining.is_zero(),
                    "the private disposition bootstrap was not closed within {}s",
                    BOOTSTRAP_DEADLINE.as_secs()
                );
                let mut poll = libc::pollfd {
                    fd: descriptor,
                    events: libc::POLLIN,
                    revents: 0,
                };
                let timeout = i32::try_from(remaining.as_millis()).unwrap_or(i32::MAX);
                // SAFETY: one valid pollfd for an owned descriptor.
                let ready = unsafe { libc::poll(&raw mut poll, 1, timeout) };
                anyhow::ensure!(
                    ready != -1
                        || std::io::Error::last_os_error().kind()
                            == std::io::ErrorKind::Interrupted,
                    "the private disposition bootstrap cannot be read"
                );
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => anyhow::bail!("the private disposition bootstrap cannot be read"),
        }
    }
    anyhow::ensure!(
        bytes.len() as u64 <= MAX_BOOTSTRAP_BYTES,
        "the private disposition bootstrap exceeds {MAX_BOOTSTRAP_BYTES} bytes"
    );
    Ok(bytes)
}

/// SHA-256 of the complete bytes of the running executable.
#[cfg(target_os = "linux")]
fn current_executable_sha256() -> anyhow::Result<String> {
    use sha2::Digest;
    use std::io::Read;
    // `/proc/self/exe` resolves to the mapped inode even after a rename.
    let mut file = std::fs::File::open("/proc/self/exe")
        .map_err(|_| anyhow::anyhow!("cannot read this executable"))?;
    let mut hasher = sha2::Sha256::new();
    let mut chunk = vec![0_u8; 1 << 20];
    loop {
        let read = file
            .read(&mut chunk)
            .map_err(|_| anyhow::anyhow!("cannot read this executable"))?;
        if read == 0 {
            break;
        }
        hasher.update(&chunk[..read]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

/// Duplicate `file` at descriptor 64 or above, close-on-exec.
#[cfg(target_os = "linux")]
fn duplicate_above_64(file: &std::fs::File, what: &str) -> anyhow::Result<std::fs::File> {
    use std::os::fd::{AsRawFd, FromRawFd};
    // A free descriptor above the launcher's fixed listener descriptors avoids
    // replacing an already-inherited artifact/control listener in the child.
    // SAFETY: `file` is open; F_DUPFD_CLOEXEC allocates rather than replaces.
    let duplicate = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 64) };
    anyhow::ensure!(
        duplicate >= 0,
        "cannot reserve the private disposition {what} descriptor"
    );
    // SAFETY: the successful duplication returned one newly owned descriptor.
    Ok(unsafe { std::fs::File::from_raw_fd(duplicate) })
}

/// Write the handoff to an owner-only anonymous file above descriptor 64.
#[cfg(target_os = "linux")]
fn write_private_handoff(encoded: &[u8]) -> anyhow::Result<std::fs::File> {
    use anyhow::Context;
    use std::io::{Seek, Write};
    use std::os::unix::fs::PermissionsExt;
    anyhow::ensure!(
        encoded.len() as u64 <= MAX_BOOTSTRAP_BYTES,
        "the private disposition handoff exceeds its bound"
    );
    let mut file = tempfile::tempfile().context("creating the private disposition handoff")?;
    // Secure the inode before writing; the duplicate shares it.
    file.set_permissions(std::fs::Permissions::from_mode(0o600))
        .context("securing the private disposition handoff")?;
    file.write_all(encoded)?;
    file.rewind()?;
    duplicate_above_64(&file, "handoff")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bootstrap_json(overrides: serde_json::Value) -> Vec<u8> {
        let mut value = serde_json::json!({
            "schema_version": BOOTSTRAP_SCHEMA,
            "arm": "native",
            "launch_receipt_id": "receipt-1",
            "executable_sha256": "a".repeat(64),
            "process": {"pid": 1, "boot_id": "00000000-0000-0000-0000-000000000000", "start_ticks": 2},
        });
        if let (Some(base), Some(extra)) = (value.as_object_mut(), overrides.as_object()) {
            for (key, field) in extra {
                base.insert(key.clone(), field.clone());
            }
        }
        serde_json::to_vec(&value).unwrap()
    }

    #[test]
    fn bootstrap_decode_is_strict_and_never_echoes_values() {
        assert!(decode_bootstrap(&bootstrap_json(serde_json::json!({}))).is_ok());
        let unknown = decode_bootstrap(&bootstrap_json(serde_json::json!({"extra": "s3cret"})))
            .unwrap_err()
            .to_string();
        assert!(!unknown.contains("s3cret"), "{unknown}");
        for (field, value) in [
            ("schema_version", "aiperf.other.v1"),
            ("arm", "has space"),
            ("launch_receipt_id", "token=s3cret/../x"),
            ("executable_sha256", "ABC"),
        ] {
            let error = decode_bootstrap(&bootstrap_json(serde_json::json!({ field: value })))
                .unwrap_err()
                .to_string();
            assert!(error.contains(field), "{field}: {error}");
            assert!(!error.contains("s3cret"), "{error}");
        }
        let long = "x".repeat(MAX_LABEL_BYTES + 1);
        assert!(decode_bootstrap(&bootstrap_json(serde_json::json!({ "arm": long }))).is_err());
        assert!(decode_bootstrap(b"not json").is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn descriptor_numbers_are_strict_and_stdio_is_refused() {
        use std::ffi::OsStr;
        assert_eq!(parse_descriptor(OsStr::new("7"), 3, "x").unwrap(), 7);
        for refused in ["", "-1", "0", "1", "2", "+5", " 5", "5x", "99999999999"] {
            assert!(
                parse_descriptor(OsStr::new(refused), 3, "x").is_err(),
                "{refused:?}"
            );
        }
        assert!(parse_descriptor(OsStr::new("63"), 64, "x").is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn ledger_sinks_must_be_writable_files_or_fifos() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("ledger");
        std::fs::write(&path, b"").unwrap();
        let writable = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        assert!(require_ledger_sink(&writable, "x").is_ok());
        let read_only = std::fs::File::open(&path).unwrap();
        assert!(require_ledger_sink(&read_only, "x").is_err());
        let directory_handle = std::fs::File::open(directory.path()).unwrap();
        assert!(require_ledger_sink(&directory_handle, "x").is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn executable_digest_is_the_complete_running_image() {
        use sha2::Digest;
        let expected: String = sha2::Sha256::digest(std::fs::read("/proc/self/exe").unwrap())
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        assert_eq!(current_executable_sha256().unwrap(), expected);
    }
}
