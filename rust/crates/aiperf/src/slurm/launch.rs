// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Allocation-owned private material: one mint before srun, no per-rank bundles.

use std::io::Write;
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;

use aiperf_core::model::distributed::hub_locator::{
    SLURM_HUB_DIRECTORY_ENV, SLURM_LAUNCH_UNIX_MS_ENV,
};
use aiperf_core::protocol::controller::ArtifactTlsIdentity;
use aiperf_core::protocol::controller::PrivateBootstrapMaterial;
use aiperf_core::protocol::controller::join::{
    DISTRIBUTED_TRUST_ENV, TrustMode, projection::SecretFreeRun,
};
use aiperf_engine::distributed::run_bootstrap::{
    CONTROLLER_PRIVATE_BOOTSTRAP_FILE_ENV, PRIVATE_BOOTSTRAP_ENV, PRIVATE_BOOTSTRAP_FILE_ENV,
    RUN_ID_ENV,
};
use anyhow::{Context, Result, ensure};
use clap::Parser;

#[derive(Parser)]
#[command(name = "aiperf slurm run --launch", disable_help_flag = true)]
struct LaunchArgs {
    #[arg(long)]
    config: PathBuf,
    #[arg(long)]
    run_dir: PathBuf,
}

/// Whether this process is a task inside a SLURM job step.
///
/// Rank cannot answer this. `sbatch(1)`'s OUTPUT ENVIRONMENT VARIABLES list —
/// the batch script's own environment — documents `SLURM_PROCID`,
/// `SLURM_LOCALID` and `SLURM_NODEID`, so refusing on rank rejects the one
/// process the generated sbatch script invokes. Step identity is the
/// discriminator: `SLURM_STEP_ID` and its deprecated `SLURM_STEPID` alias are
/// documented for `srun` steps and are absent from that batch list.
///
/// `SLURM_TASK_PID` is deliberately not used: `sbatch(1)` documents it for the
/// batch script as well, so it cannot separate the two shapes.
fn in_job_step(lookup: impl Fn(&str) -> Option<std::ffi::OsString>) -> bool {
    ["SLURM_STEP_ID", "SLURM_STEPID"]
        .iter()
        .any(|name| lookup(name).is_some())
}

/// Best-effort task count of the step `srun` is about to create.
///
/// Ranks take the count from the step environment's `SLURM_NTASKS`; the batch
/// environment is the closest available predictor. When it is absent or not a
/// number, derive the count `srun` would default to: one task per node, or
/// `SLURM_NTASKS_PER_NODE` per node when set. `None` means the width cannot be
/// predicted; the launcher then defers to the per-rank check rather than
/// refusing an allocation `srun` could still run.
fn estimated_task_count(lookup: impl Fn(&str) -> Option<String>) -> Option<u32> {
    let number = |name: &str| lookup(name)?.trim().parse::<u32>().ok();
    if let Some(ntasks) = number("SLURM_NTASKS") {
        return Some(ntasks);
    }
    let nodes = number("SLURM_JOB_NUM_NODES").or_else(|| number("SLURM_NNODES"))?;
    let per_node = number("SLURM_NTASKS_PER_NODE").unwrap_or(1);
    nodes.checked_mul(per_node)
}

/// Run only in the allocation's batch process, before any rank exists.
pub(super) fn run(args: &[String]) -> Result<i32> {
    ensure!(
        !in_job_step(|name| std::env::var_os(name)),
        "SLURM launch cannot recurse inside an srun step"
    );
    ensure!(
        std::env::var_os("SLURM_JOB_ID").is_some(),
        "SLURM launch requires an allocated job"
    );
    // Early refusal only when the width is derivable. Ranks read the step's
    // `SLURM_NTASKS` and repeat the check authoritatively, so an unknown width
    // here is never a refusal of its own.
    if let Some(ntasks) = estimated_task_count(|name| std::env::var(name).ok()) {
        super::validate_allocation_width(ntasks)?;
    }
    // A bad flag is a usage error, so it exits 2 rather than 1 like a runtime
    // failure (exit-code policy; `docs/rust/reference/cli-exit-codes.md`).
    // The sibling `slurm generate` leaf routes its clap error through the same
    // helper, so both leaves of this namespace classify an argv refusal alike.
    let cli = match LaunchArgs::try_parse_from(crate::common::clap_output::invocation_argv(
        "aiperf slurm run --launch",
        args,
    )) {
        Ok(cli) => cli,
        Err(error) => return Ok(crate::common::clap_output::clap_outcome(error)),
    };
    validate_run_directory_arg(&cli.run_dir)?;
    let (resolved, material) =
        aiperf_workloads::resolve::options::config::template::with_secret_scrubbing(|| {
            let (resolved, source) = read_config_source(&cli.config)?;
            let request =
                aiperf_workloads::resolve::config::materialize::materialize_config_v2_source(
                    &source,
                )?;
            let inventory =
                aiperf_workloads::resolve::options::config::template::SecretSnapshot::capture()
                    .inventory();
            let (_, slots) = SecretFreeRun::extract_with_inventory(&request.run, &inventory)?;
            let trust = match std::env::var(DISTRIBUTED_TRUST_ENV) {
                Ok(value) => TrustMode::parse(Some(&value))?,
                Err(std::env::VarError::NotPresent) => TrustMode::Token,
                Err(_) => anyhow::bail!("invalid distributed trust environment encoding"),
            };
            let identity = ArtifactTlsIdentity::generate()?;
            PrivateBootstrapMaterial::generate(trust, slots)?
                .with_artifact_identity(&identity)
                .map(|material| (resolved, material))
                .map_err(anyhow::Error::from)
        })?;
    let run_dir = prepare_run_directory(&cli.run_dir)?;
    let controller = run_dir.path().join("controller.bin");
    run_dir.write_private(c"controller.bin", &material.encode_private()?)?;
    let worker = material.for_worker(material.execution_slots().clone())?;
    let mut command = Command::new("srun");
    command
        .arg("--kill-on-bad-exit=1")
        .arg(std::env::current_exe()?)
        .args(["slurm", "run", "--config"])
        .arg(&resolved)
        .env(CONTROLLER_PRIVATE_BOOTSTRAP_FILE_ENV, &controller)
        .env(RUN_ID_ENV, material.public_run_id())
        .env(
            DISTRIBUTED_TRUST_ENV,
            match material.trust() {
                TrustMode::Token => "token",
                TrustMode::Mac => "mac",
            },
        )
        .env_remove("AIPERF_EXECUTION_CREDENTIALS_FD")
        // Rank bootstrap comes from allocation-owned material, never a stale
        // descriptor selector inherited from an earlier local controller.
        .env_remove("AIPERF_WORKER_GROUP_BOOTSTRAP_FD")
        .env_remove("AIPERF_CONTROLLER_LISTENER_FD")
        .env_remove("AIPERF_CONTROLLER_ARTIFACT_LISTENER_FD")
        .env_remove("AIPERF_CONTROLLER_SCRATCH_HOLD_FD")
        .env(SLURM_HUB_DIRECTORY_ENV, run_dir.path())
        .env(SLURM_LAUNCH_UNIX_MS_ENV, super::unix_ms()?.to_string())
        .env_remove(PRIVATE_BOOTSTRAP_ENV)
        .env_remove(PRIVATE_BOOTSTRAP_FILE_ENV)
        .env_remove("AIPERF_DISTRIBUTED_CONTROLLER_ADDR");
    configure_worker_transport(&mut command, &worker, &run_dir)?;
    aiperf_core::host_probe::process::unblock_signals_in_child(&mut command);
    aiperf_core::fsio::process::set_parent_death_signal(&mut command);
    let child_pid = crate::signals::install();
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            child_pid.clear();
            return Err(error).context("launching SLURM tasks");
        }
    };
    child_pid.set(child.id());
    // Protect finalization before the reap: once the reap clears the slot, a
    // signal must be absorbed while this function still owns `run_dir`, or the
    // resulting exit would skip `drop(run_dir)` and leave private bootstrap
    // material on disk.
    let _finalization = child_pid.protect_finalization();
    // srun owns every writer. Reap it before dropping the private directory so
    // signal/cancellation cleanup cannot remove material beneath a live task.
    // The fenced reap clears the signal target with the exit observation;
    // `clear()` below still covers a wait error.
    let result = child_pid.reap(&mut child);
    if result.is_err() {
        let _ = child.kill();
        let _ = child_pid.reap(&mut child);
    }
    child_pid.clear();
    // Remove private bootstrap material on both wait-success and wait-error
    // paths while finalization is protected.
    drop(run_dir);
    let status = result.context("waiting for SLURM tasks")?;
    Ok(child_pid
        .cancellation_exit_code()
        .unwrap_or_else(|| status.code().unwrap_or(1)))
}

fn configure_worker_transport(
    command: &mut Command,
    worker: &PrivateBootstrapMaterial,
    directory: &PrivateRunDirectory,
) -> Result<()> {
    let bytes = worker.encode_private()?;
    if bytes.len() <= aiperf_core::protocol::controller::MAX_PRIVATE_BOOTSTRAP_ENV_BYTES / 2 {
        command.env(PRIVATE_BOOTSTRAP_ENV, worker.encode_private_environment()?);
    } else {
        let path = directory.path().join("workers.bin");
        directory.write_private(c"workers.bin", &bytes)?;
        command.env(PRIVATE_BOOTSTRAP_FILE_ENV, path);
    }
    Ok(())
}

/// Read the Config v2 source this launch step mints the run from.
///
/// The `--config` path is untrusted at this boundary, and the read happens
/// after `sbatch` has already granted the allocation. Canonicalize all path
/// components, retaining the resolved source for the rank reader, then read
/// through the shared bounded, regular-file-only Config v2 reader that
/// `config validate` and `profile` use, so a symlink, FIFO, device or oversized
/// file is refused with a diagnostic rather than hanging or exhausting the
/// allocation. The generator refuses a non-regular config for the same reason;
/// the launch step enforces the guarantee itself instead of relying on the
/// generator to be the only entry point.
fn read_config_source(path: &Path) -> Result<(PathBuf, String)> {
    let resolved = std::fs::canonicalize(path)
        .with_context(|| format!("resolving SLURM Config v2 source {}", path.display()))?;
    let source = aiperf_workloads::resolve::config::analysis::read_config_v2_bounded(&resolved)
        .with_context(|| format!("reading SLURM Config v2 source --config {}", path.display()))?;
    Ok((resolved, source))
}

struct PrivateRunDirectory {
    directory: tempfile::TempDir,
    handle: std::fs::File,
}

impl PrivateRunDirectory {
    fn open(directory: tempfile::TempDir) -> Result<Self> {
        let handle = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(directory.path())
            .context("opening private SLURM incarnation")?;
        let metadata = handle.metadata()?;
        // SAFETY: geteuid has no preconditions and does not mutate process state.
        ensure!(
            metadata.is_dir()
                && metadata.uid() == unsafe { libc::geteuid() }
                && metadata.mode() & 0o077 == 0,
            "SLURM incarnation must be user-owned and private"
        );
        Ok(Self { directory, handle })
    }

    fn path(&self) -> &Path {
        self.directory.path()
    }

    fn write_private(&self, name: &std::ffi::CStr, bytes: &[u8]) -> Result<()> {
        // Only fixed single-component names are accepted. Anchor writes to the
        // opened private directory even if a shared ancestor is renamed.
        ensure!(
            matches!(name.to_bytes(), b"controller.bin" | b"workers.bin"),
            "invalid private SLURM material name"
        );
        // SAFETY: the owned directory descriptor and NUL-terminated name remain
        // live through openat; O_EXCL refuses replacement and O_NOFOLLOW links.
        let descriptor = unsafe {
            libc::openat(
                self.handle.as_raw_fd(),
                name.as_ptr(),
                libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                // C varargs promote macOS's u16 mode_t to an int-sized argument.
                0o600 as libc::c_uint,
            )
        };
        if descriptor < 0 {
            return Err(std::io::Error::last_os_error()).context("creating private SLURM material");
        }
        // SAFETY: successful openat returned one newly owned descriptor.
        let mut file = unsafe { std::fs::File::from_raw_fd(descriptor) };
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    }
}

fn validate_run_directory_arg(base: &Path) -> Result<()> {
    if !base.is_absolute() {
        return Err(aiperf_core::terminal::output::usage_error(
            "--run-dir: SLURM run directory must be absolute",
        ));
    }
    if !base.components().all(|component| {
        matches!(
            component,
            std::path::Component::RootDir | std::path::Component::Normal(_)
        )
    }) {
        return Err(aiperf_core::terminal::output::usage_error(
            "--run-dir: invalid SLURM run directory",
        ));
    }
    Ok(())
}

fn prepare_run_directory(base: &Path) -> Result<PrivateRunDirectory> {
    validate_run_directory_arg(base)?;
    // Validate every existing component without following symlinks. Parent
    // directory ownership is not a same-UID isolation claim; the final root
    // must be ours and not group- or other-writable, and the incarnation
    // directory is create-new and owner-private.
    let mut current = PathBuf::new();
    for component in base.components() {
        current.push(component);
        match std::fs::symlink_metadata(&current) {
            Ok(metadata) => ensure!(
                metadata.is_dir() && !metadata.file_type().is_symlink(),
                "SLURM run directory has an unsafe component"
            ),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound && current == base => {
                std::fs::DirBuilder::new()
                    .mode(0o700)
                    .create(base)
                    .with_context(|| format!("creating SLURM run directory {}", base.display()))?;
            }
            Err(error) => return Err(error).context("inspecting SLURM run directory"),
        }
    }
    let metadata = std::fs::symlink_metadata(base)
        .with_context(|| format!("inspecting SLURM run directory {}", base.display()))?;
    // The base is a container, not the private material: the fresh incarnation
    // below is created 0700 and every file inside it 0600, so reading or
    // traversing the base reveals nothing protected. Only a writable base lets
    // another user replace the incarnation entry, so group/other *write* bits
    // are the real risk. Requiring 0700 here refused an ordinary pre-created
    // `--run-dir` under the default umask (0755) for no additional protection.
    // SAFETY: geteuid has no preconditions and does not mutate process state.
    ensure!(
        metadata.uid() == unsafe { libc::geteuid() } && metadata.mode() & 0o022 == 0,
        "SLURM run directory must be user-owned and not group- or other-writable"
    );
    let directory = tempfile::Builder::new()
        .prefix("launch-")
        // The privacy check in `open` must hold under any process umask:
        // create the incarnation with explicit owner-only permissions rather
        // than the umask-dependent default.
        .permissions(std::fs::Permissions::from_mode(0o700))
        .tempdir_in(base)
        .with_context(|| {
            format!(
                "creating fresh private SLURM incarnation in {}",
                base.display()
            )
        })?;
    PrivateRunDirectory::open(directory)
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::protocol::controller::join::projection::LocalSecretSlots;

    #[test]
    fn batch_process_is_not_a_job_step_even_with_rank_zero() {
        // `sbatch(1)` documents rank, local id, node id and task pid for the
        // batch script's own environment. Refusing any of them rejects the one
        // process the generated sbatch script invokes.
        let batch = |name: &str| match name {
            "SLURM_PROCID" | "SLURM_LOCALID" | "SLURM_NODEID" | "SLURM_TASK_PID" => {
                Some("0".into())
            }
            _ => None,
        };
        assert!(!in_job_step(batch));
    }

    #[test]
    fn step_identity_marks_a_recursion() {
        for marker in ["SLURM_STEP_ID", "SLURM_STEPID"] {
            let step = |name: &str| (name == marker).then(|| std::ffi::OsString::from("7"));
            assert!(in_job_step(step), "{marker} must mark a job step");
        }
    }

    #[test]
    fn large_common_worker_material_automatically_uses_one_private_file() {
        let directory = PrivateRunDirectory::open(
            tempfile::Builder::new()
                // Same contract `prepare_run_directory` guarantees: owner-only
                // permissions independent of the process umask.
                .permissions(std::fs::Permissions::from_mode(0o700))
                .tempdir()
                .unwrap(),
        )
        .unwrap();
        let slots = LocalSecretSlots::decode_private(
            &serde_json::to_vec(&serde_json::json!({
                "/cfg/endpoint/api_key": "x".repeat(128 * 1024)
            }))
            .unwrap(),
        )
        .unwrap();
        let controller = PrivateBootstrapMaterial::generate(TrustMode::Token, slots).unwrap();
        let worker = controller
            .for_worker(controller.execution_slots().clone())
            .unwrap();
        let mut command = Command::new("true");
        configure_worker_transport(&mut command, &worker, &directory).unwrap();
        assert!(
            command
                .get_envs()
                .any(|(key, _)| key == PRIVATE_BOOTSTRAP_FILE_ENV)
        );
        assert!(
            !command
                .get_envs()
                .any(|(key, value)| key == PRIVATE_BOOTSTRAP_ENV && value.is_some())
        );
        let decoded = aiperf_engine::distributed::run_bootstrap::read_private_file(
            &directory.path().join("workers.bin"),
        )
        .unwrap();
        decoded.validate_worker().unwrap();
        assert!(decoded.artifact_private_key().is_empty());
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
    }

    #[test]
    fn private_writes_remain_anchored_after_path_replacement() {
        use std::os::unix::fs::symlink;
        let parent = tempfile::tempdir().unwrap();
        let directory = prepare_run_directory(&parent.path().join("private")).unwrap();
        let original = directory.path().to_owned();
        let moved = parent.path().join("moved");
        let replacement = parent.path().join("replacement");
        std::fs::create_dir(&replacement).unwrap();
        std::fs::rename(&original, &moved).unwrap();
        symlink(&replacement, &original).unwrap();
        directory
            .write_private(c"controller.bin", b"private-canary")
            .unwrap();
        assert_eq!(
            std::fs::read(moved.join("controller.bin")).unwrap(),
            b"private-canary"
        );
        assert_eq!(std::fs::read_dir(&replacement).unwrap().count(), 0);
        assert!(
            directory
                .write_private(c"controller.bin", b"overwrite")
                .is_err()
        );
        assert!(
            directory
                .write_private(c"../escape", b"private-canary")
                .is_err()
        );
        std::fs::remove_file(&original).unwrap();
        std::fs::rename(&moved, &original).unwrap();
    }

    #[test]
    fn private_root_refuses_symlink_and_world_writable_directory() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let directory = tempfile::tempdir().unwrap();
        let base = directory.path().join("private");
        let first = prepare_run_directory(&base).unwrap();
        let second = prepare_run_directory(&base).unwrap();
        assert_ne!(first.path(), second.path());
        let alias = directory.path().join("alias");
        symlink(&base, &alias).unwrap();
        assert!(prepare_run_directory(&alias).is_err());
        std::fs::set_permissions(&base, std::fs::Permissions::from_mode(0o777)).unwrap();
        assert!(prepare_run_directory(&base).is_err());
    }

    #[test]
    fn private_root_still_refuses_a_symlinked_ancestor() {
        use std::os::unix::fs::symlink;
        let directory = tempfile::tempdir().unwrap();
        // Canonicalize the base so the only symlink under test is `scratch`:
        // macOS reaches its tempdir through `/var`, which is itself a symlink.
        let base = std::fs::canonicalize(directory.path()).unwrap();
        let real = base.join("real");
        std::fs::create_dir(&real).unwrap();
        let scratch = base.join("scratch");
        symlink(&real, &scratch).unwrap();

        // Generation resolves ancestor symlinks so a shared `/scratch` works;
        // the launch step keeps its no-follow component walk as defense in
        // depth, so this protection is unchanged.
        assert!(prepare_run_directory(&scratch.join("private")).is_err());
        assert!(prepare_run_directory(&real.join("private")).is_ok());
    }

    /// A pre-created `--run-dir` under the default umask is 0755. The private
    /// material lives in a fresh 0700 incarnation with 0600 files, so a base
    /// that is merely readable and traversable protects it; only group/other
    /// *write* bits let another user swap the incarnation entry.
    #[test]
    fn private_root_accepts_an_ordinary_0755_base() {
        let directory = tempfile::tempdir().unwrap();
        let base = directory.path().join("run");
        std::fs::create_dir(&base).unwrap();
        std::fs::set_permissions(&base, std::fs::Permissions::from_mode(0o755)).unwrap();

        let run = prepare_run_directory(&base).expect("a 0755 base is usable");
        let incarnation = run.path().to_owned();
        assert_eq!(
            std::fs::symlink_metadata(&incarnation).unwrap().mode() & 0o777,
            0o700,
            "the incarnation stays owner-private"
        );
        run.write_private(c"controller.bin", b"canary").unwrap();
        assert_eq!(
            std::fs::symlink_metadata(incarnation.join("controller.bin"))
                .unwrap()
                .mode()
                & 0o777,
            0o600,
            "files inside the incarnation stay owner-only"
        );
    }

    #[test]
    fn private_root_refuses_a_group_or_other_writable_base() {
        for mode in [0o775, 0o757, 0o777] {
            let directory = tempfile::tempdir().unwrap();
            let base = directory.path().join("run");
            std::fs::create_dir(&base).unwrap();
            std::fs::set_permissions(&base, std::fs::Permissions::from_mode(mode)).unwrap();
            assert!(
                prepare_run_directory(&base).is_err(),
                "mode {mode:o} must be refused"
            );
        }
    }

    /// The `mkdir` that creates the run root runs only after `sbatch` granted
    /// the allocation, so its failure has to name the directory. The launch
    /// step must not report a bare `Permission denied (os error 13)`,
    /// which names nothing and cannot be acted on.
    #[test]
    fn a_refused_run_root_names_the_directory() {
        // A root process (or one holding `CAP_DAC_OVERRIDE`) creates through
        // these mode bits, so the fixture would assert an error that never
        // happens.
        // SAFETY: geteuid takes no arguments and does not mutate process state.
        if unsafe { libc::geteuid() } == 0 {
            return;
        }
        let directory = tempfile::tempdir().unwrap();
        let parent = directory.path().join("runs");
        std::fs::create_dir(&parent).unwrap();
        std::fs::set_permissions(&parent, std::fs::Permissions::from_mode(0o555)).unwrap();
        let base = parent.join("aiperf-slurm-run");

        let outcome = prepare_run_directory(&base).map(|_| ());
        let error = outcome.expect_err("a 0555 parent cannot hold the run root");
        let rendered = format!("{error:#}");
        assert!(
            rendered.contains("creating SLURM run directory"),
            "the failure must be the run-root creation: {rendered}"
        );
        assert!(
            rendered.contains(&base.display().to_string()),
            "the failure must name the directory it could not create: {rendered}"
        );
        assert!(
            rendered.contains("Permission denied"),
            "the failure must keep the underlying cause: {rendered}"
        );
    }

    /// The second `mkdir` — the private incarnation inside an existing root —
    /// names the root it could not write in, for the same reason: this is the
    /// step a read-only but otherwise private-looking run root fails on.
    #[test]
    fn a_refused_incarnation_names_the_run_root() {
        // SAFETY: geteuid takes no arguments and does not mutate process state.
        if unsafe { libc::geteuid() } == 0 {
            return;
        }
        let directory = tempfile::tempdir().unwrap();
        let base = directory.path().join("run");
        std::fs::create_dir(&base).unwrap();
        std::fs::set_permissions(&base, std::fs::Permissions::from_mode(0o555)).unwrap();

        let outcome = prepare_run_directory(&base).map(|_| ());
        let error = outcome.expect_err("a 0555 run root cannot hold the incarnation");
        let rendered = format!("{error:#}");
        assert!(
            rendered.contains("creating fresh private SLURM incarnation"),
            "the failure must be the incarnation creation: {rendered}"
        );
        assert!(
            rendered.contains(&base.display().to_string()),
            "the failure must name the run root: {rendered}"
        );
    }

    /// A character device is not a Config v2 source: a non-regular file is
    /// refused rather than read as an empty document or blocked on after
    /// `sbatch` has already granted the allocation.
    #[test]
    fn config_source_refuses_a_non_regular_file() {
        let error = read_config_source(Path::new("/dev/null"))
            .expect_err("a character device is not a Config v2 source");
        assert!(
            format!("{error:#}").contains("must be a regular file"),
            "{error:#}"
        );
    }

    /// The reader refuses a document past the shared 64 MiB limit instead of
    /// allocating it whole and leaving the YAML guard to reject it afterwards.
    /// A sparse file keeps the test cheap: the bound is decided from the
    /// metadata length before any read.
    #[test]
    fn config_source_refuses_an_oversized_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("huge.yaml");
        std::fs::File::create(&path)
            .unwrap()
            .set_len(aiperf_core::protocol::execute::MAX_EXECUTE_REQUEST_BYTES as u64 + 1)
            .unwrap();
        let error = read_config_source(&path).expect_err("an oversized config is refused");
        assert!(format!("{error:#}").contains("exceeds the"), "{error:#}");
    }

    /// Resolve the launch source once and retain its path for the rank reader.
    #[test]
    fn config_source_still_follows_a_symlinked_config() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("real.yaml");
        std::fs::write(&target, "benchmark: {}\n").unwrap();
        let link = directory.path().join("link.yaml");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let (resolved, source) =
            read_config_source(&link).expect("a symlinked config is still readable");
        assert_eq!(resolved, target.canonicalize().unwrap());
        assert_eq!(source, "benchmark: {}\n");
    }

    fn env(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        move |name| {
            pairs
                .iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| (*value).to_owned())
        }
    }

    #[test]
    fn task_count_prefers_the_batch_ntasks_value() {
        assert_eq!(
            estimated_task_count(env(&[("SLURM_NTASKS", "8"), ("SLURM_JOB_NUM_NODES", "2")])),
            Some(8)
        );
    }

    /// An allocation exporting only a node count is not refused: the count
    /// `srun` would default to is derived instead.
    #[test]
    fn task_count_falls_back_to_the_node_count_when_ntasks_is_missing() {
        assert_eq!(
            estimated_task_count(env(&[("SLURM_JOB_NUM_NODES", "4")])),
            Some(4)
        );
        assert_eq!(estimated_task_count(env(&[("SLURM_NNODES", "3")])), Some(3));
        assert_eq!(
            estimated_task_count(env(&[
                ("SLURM_JOB_NUM_NODES", "4"),
                ("SLURM_NTASKS_PER_NODE", "2"),
            ])),
            Some(8)
        );
    }

    #[test]
    fn task_count_ignores_a_non_numeric_ntasks_and_defers_when_unknown() {
        assert_eq!(
            estimated_task_count(env(&[("SLURM_NTASKS", "many"), ("SLURM_NNODES", "2")])),
            Some(2)
        );
        assert_eq!(estimated_task_count(env(&[("SLURM_NTASKS", "many")])), None);
        assert_eq!(estimated_task_count(env(&[])), None);
    }
}
