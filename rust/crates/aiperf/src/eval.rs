// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
//! Evaluation command namespace and shared bounded source helpers.

pub(crate) mod child;
mod compare;
#[cfg(unix)]
mod dashboard;
pub(crate) mod dataset_command;
mod dataset_metrics;
mod export;
pub mod handoff;
mod harbor_style;
#[cfg(unix)]
pub(crate) mod hub;
mod image_publication;
mod inspect;
mod observation;
mod parent;
mod preparation;
mod prepare;
mod presenter;
pub(crate) mod progress;
mod replay;
mod report;
mod run;
#[cfg(all(feature = "test-util", unix))]
pub use run::integration_support as run_probe;
mod runtime_selection;
#[cfg(unix)]
mod shortcut_pipeline;
#[cfg(unix)]
mod shortcut_sources;
mod shutdown;
mod status;
mod summary;
mod task_environment;
mod upload;
mod view;
pub mod web;

use std::{fs, path::Path, process::Command};

use aiperf_eval::source::import::HarborSource;

const MAX_EVAL_INPUT_BYTES: u64 = 1024 * 1024;

/// One owner for each eval leaf's help tree and execution handler.
struct EvalLeaf {
    name: &'static str,
    command: fn() -> clap::Command,
    run: fn(&[String]) -> anyhow::Result<i32>,
}

const LEAVES: &[EvalLeaf] = &[
    EvalLeaf {
        name: "run",
        command: run::cli_command,
        run: run::run,
    },
    EvalLeaf {
        name: "resume",
        command: run::resume_command,
        run: run::resume,
    },
    EvalLeaf {
        name: "regrade",
        command: run::regrade_command,
        run: run::regrade,
    },
    EvalLeaf {
        name: "cleanup",
        command: run::cleanup_command,
        run: run::cleanup,
    },
    EvalLeaf {
        name: "dataset",
        command: dataset_command::cli_command,
        run: dataset_command::run,
    },
    EvalLeaf {
        name: "images",
        command: prepare::images_cli_command,
        run: prepare::images,
    },
    EvalLeaf {
        name: "eligibility",
        command: prepare::eligibility_cli_command,
        run: prepare::eligibility,
    },
    EvalLeaf {
        name: "status",
        command: status::cli_command,
        run: status::run,
    },
    EvalLeaf {
        name: "view",
        command: view::cli_command,
        run: view::run,
    },
    EvalLeaf {
        name: "report",
        command: report::cli_command,
        run: report::run,
    },
    EvalLeaf {
        name: "inspect",
        command: inspect::cli_command,
        run: inspect::run,
    },
    EvalLeaf {
        name: "export",
        command: export::cli_command,
        run: export::run,
    },
    EvalLeaf {
        name: "upload",
        command: upload::cli_command,
        run: upload::run,
    },
    EvalLeaf {
        name: "compare",
        command: compare::cli_command,
        run: compare::run,
    },
    EvalLeaf {
        name: "replay",
        command: replay::cli_command,
        run: replay::run,
    },
    EvalLeaf {
        name: "replay-compare",
        command: replay::compare_command,
        run: replay::compare,
    },
];

/// The eval namespace shared by help, completion, and generated documentation.
pub(crate) fn cli_command() -> clap::Command {
    let mut command = clap::Command::new("eval")
        .about("Run evaluations, prepare datasets, and inspect evaluation results")
        .bin_name("aiperf eval")
        .disable_help_subcommand(true)
        .subcommand_required(true);
    for (order, leaf) in LEAVES.iter().enumerate() {
        command = command.subcommand((leaf.command)().display_order(order));
    }
    command
}

/// Show namespace help or dispatch an explicit evaluation subcommand.
pub fn run(args: &[String]) -> anyhow::Result<i32> {
    if let Some(leaf) = LEAVES
        .iter()
        .find(|leaf| args.first().is_some_and(|arg| arg == leaf.name))
    {
        // Leaves own pre-parse credential redaction; never parse their argv here.
        return (leaf.run)(&args[1..]);
    }
    match cli_command()
        .try_get_matches_from(["aiperf eval", args.first().map_or("--help", String::as_str)])
    {
        Ok(_) => Err(aiperf_core::terminal::output::usage_error(
            "an evaluation subcommand is required",
        )),
        Err(error) => Ok(crate::common::clap_output::clap_outcome(error)),
    }
}

/// Snapshots the operator's Docker CLI environment for registry publication.
///
/// A non-Unicode `DOCKER_CONTEXT` fails closed rather than being treated as
/// unset: falling back to the config file's selection could push through a
/// different daemon from the one the operator's CLI uses.
fn docker_cli_environment()
-> anyhow::Result<aiperf_eval::runs::trial::images::publish::DockerCliEnvironment> {
    Ok(
        aiperf_eval::runs::trial::images::publish::DockerCliEnvironment {
            docker_config: aiperf_core::env::read_raw_os("DOCKER_CONFIG"),
            docker_context: aiperf_core::env::read_raw("DOCKER_CONTEXT")
                .map_err(|_| anyhow::anyhow!("DOCKER_CONTEXT is not valid Unicode"))?,
            home: aiperf_core::env::read_raw_os("HOME"),
        },
    )
}

fn read_bounded_eval_file(path: &Path, kind: &str) -> anyhow::Result<Vec<u8>> {
    use aiperf_core::fsio::artifact_file::BoundedReadError;
    use aiperf_core::fsio::artifact_file::read_no_follow_bounded;
    read_no_follow_bounded(path, MAX_EVAL_INPUT_BYTES).map_err(|error| match error {
        BoundedReadError::Open(error) if error.kind() == std::io::ErrorKind::InvalidData => {
            anyhow::anyhow!("{kind} {} is not a regular file", path.display())
        }
        BoundedReadError::TooLarge { .. } => {
            anyhow::anyhow!(
                "{kind} {} exceeds {MAX_EVAL_INPUT_BYTES} bytes",
                path.display()
            )
        }
        BoundedReadError::SizeChanged => {
            anyhow::anyhow!("{kind} {} changed size while being read", path.display())
        }
        BoundedReadError::Open(error)
        | BoundedReadError::Metadata(error)
        | BoundedReadError::Read(error) => {
            anyhow::anyhow!("unable to read {kind} {}: {error}", path.display())
        }
    })
}

fn materialize_pinned_directory(
    source: &HarborSource,
) -> anyhow::Result<(Option<tempfile::TempDir>, HarborSource)> {
    let HarborSource::PinnedGit {
        repository,
        revision,
        package_path,
    } = source
    else {
        return Ok((None, source.clone()));
    };
    let root = tempfile::tempdir()?;
    let checkout = root.path().join("repository");
    let initialize =
        git_output_bounded(Command::new("git").args(["init", "--quiet"]).arg(&checkout))?;
    if !initialize.status.success() {
        anyhow::bail!(
            "unable to initialize pinned Git repository: {}",
            String::from_utf8_lossy(&initialize.stderr).trim()
        );
    }
    let fetch = git_output_bounded(Command::new("git").args([
        "-C",
        checkout.to_string_lossy().as_ref(),
        "-c",
        "protocol.version=2",
        "fetch",
        "--depth=1",
        "--filter=blob:none",
        "--no-tags",
        repository,
        revision,
    ]))?;
    if !fetch.status.success() {
        anyhow::bail!(
            "unable to fetch pinned Git revision: {}",
            String::from_utf8_lossy(&fetch.stderr).trim()
        );
    }
    let object_type = git_output_bounded(Command::new("git").args([
        "-C",
        checkout.to_string_lossy().as_ref(),
        "cat-file",
        "-t",
        revision,
    ]))?;
    if !object_type.status.success() || object_type.stdout.trim_ascii() != b"commit" {
        anyhow::bail!("pinned Git revision must identify a commit");
    }
    let checkout_result = git_output_bounded(Command::new("git").args([
        "-C",
        checkout.to_string_lossy().as_ref(),
        "checkout",
        "--detach",
        revision,
    ]))?;
    if !checkout_result.status.success() {
        anyhow::bail!(
            "unable to check out pinned Git revision: {}",
            String::from_utf8_lossy(&checkout_result.stderr).trim()
        );
    }
    let head = git_output_bounded(Command::new("git").args([
        "-C",
        checkout.to_string_lossy().as_ref(),
        "rev-parse",
        "--verify",
        "HEAD",
    ]))?;
    if !head.status.success() || head.stdout.trim_ascii() != revision.as_bytes() {
        anyhow::bail!("checked out Git revision does not match the requested commit");
    }
    fs::remove_dir_all(checkout.join(".git"))?;
    let package = checkout.join(package_path);
    let is_package_manifest = matches!(
        Path::new(package_path).file_name(),
        Some(name) if name == "task.toml" || name == "task.json"
    );
    let location = if is_package_manifest {
        package
            .parent()
            .map_or_else(|| checkout.clone(), std::path::Path::to_path_buf)
    } else {
        package
    };
    Ok((Some(root), HarborSource::local(location.to_string_lossy())?))
}

use aiperf_eval::source::{git_output_bounded, git_output_with_limit};

#[cfg(test)]
mod tests {
    use std::{fs, process::Command, time::Duration};

    #[cfg(unix)]
    use std::os::unix::{ffi::OsStrExt, fs::FileTypeExt};

    use super::{git_output_bounded, materialize_pinned_directory, read_bounded_eval_file};
    use aiperf_eval::source::import::HarborSource;

    #[test]
    fn leaf_registry_names_match_clap_commands() {
        for leaf in super::LEAVES {
            assert_eq!((leaf.command)().get_name(), leaf.name);
        }
    }

    #[test]
    fn live_command_timeout_uses_the_smaller_declared_cap() {
        let policy = aiperf_eval::model::wire::openlab::OpenLabLivePolicyV1::default();
        assert_eq!(
            policy.effective_command_timeout(Some(Duration::from_secs(10))),
            Duration::from_secs(10)
        );
        assert_eq!(
            policy.effective_command_timeout(Some(Duration::from_secs(60))),
            Duration::from_secs(30)
        );
        assert_eq!(
            policy.effective_command_timeout(None),
            Duration::from_secs(30)
        );
        let custom = aiperf_eval::model::wire::openlab::OpenLabLivePolicyV1::parse_toml(
            "command_timeout_ms = 5000",
        )
        .expect("custom timeout");
        assert_eq!(
            custom.effective_command_timeout(Some(Duration::from_secs(10))),
            Duration::from_secs(5)
        );
    }

    #[test]
    fn eval_input_read_rejects_oversize_input() {
        let temporary = tempfile::tempdir().unwrap();
        let request_path = temporary.path().join("request.json");
        fs::write(&request_path, vec![b'x'; 1024 * 1024 + 1]).unwrap();

        let error = read_bounded_eval_file(&request_path, "eval configuration").unwrap_err();

        assert!(error.to_string().contains("exceeds 1048576 bytes"));
    }

    #[cfg(unix)]
    #[test]
    fn eval_input_read_rejects_fifo_without_waiting_for_a_writer() {
        let temporary = tempfile::tempdir().unwrap();
        let request_path = temporary.path().join("request.json");
        let path = std::ffi::CString::new(request_path.as_os_str().as_bytes()).unwrap();
        // SAFETY: `path` is NUL-terminated and this fresh temporary path does not exist.
        assert_eq!(unsafe { libc::mkfifo(path.as_ptr(), 0o600) }, 0);
        assert!(fs::metadata(&request_path).unwrap().file_type().is_fifo());

        let error = read_bounded_eval_file(&request_path, "eval configuration").unwrap_err();

        assert!(error.to_string().contains("not a regular file"));
    }

    #[test]
    fn materializes_a_pinned_standard_task_tree() {
        let temporary = tempfile::tempdir().unwrap();
        let repository = temporary.path().join("tasks");
        fs::create_dir(&repository).unwrap();
        for arguments in [
            ["init"].as_slice(),
            ["config", "user.email", "eval@example.invalid"].as_slice(),
            ["config", "user.name", "Eval"].as_slice(),
        ] {
            assert!(
                Command::new("git")
                    .arg("-C")
                    .arg(&repository)
                    .args(arguments)
                    .status()
                    .unwrap()
                    .success()
            );
        }
        fs::create_dir_all(repository.join("task/environment")).unwrap();
        fs::create_dir_all(repository.join("task/tests")).unwrap();
        fs::write(
            repository.join("task/task.toml"),
            "schema_version = \"1.0\"\n[task]\nname = \"example/pinned\"\n",
        )
        .unwrap();
        fs::write(repository.join("task/instruction.md"), "Do work.\n").unwrap();
        fs::write(
            repository.join("task/environment/Dockerfile"),
            "FROM scratch\n",
        )
        .unwrap();
        fs::write(repository.join("task/tests/test.sh"), "exit 0\n").unwrap();
        assert!(
            Command::new("git")
                .arg("-C")
                .arg(&repository)
                .args(["add", "."])
                .status()
                .unwrap()
                .success()
        );
        assert!(
            Command::new("git")
                .arg("-c")
                .arg("commit.gpgsign=false")
                .arg("-C")
                .arg(&repository)
                .args(["commit", "-m", "task"])
                .status()
                .unwrap()
                .success()
        );
        let revision = String::from_utf8(
            Command::new("git")
                .arg("-C")
                .arg(&repository)
                .args(["rev-parse", "HEAD"])
                .output()
                .unwrap()
                .stdout,
        )
        .unwrap()
        .trim()
        .to_owned();
        let (tree, source) = materialize_pinned_directory(
            &HarborSource::pinned_git(repository.to_string_lossy(), revision, "task/task.toml")
                .unwrap(),
        )
        .unwrap();
        assert!(
            tree.unwrap()
                .path()
                .join("repository/task/task.toml")
                .is_file()
        );
        assert!(matches!(source, HarborSource::Local(_)));
    }

    #[test]
    fn pinned_git_materialization_rejects_an_annotated_tag_object_id() {
        let temporary = tempfile::tempdir().unwrap();
        let repository = temporary.path().join("tasks");
        fs::create_dir(&repository).unwrap();
        for arguments in [
            ["init"].as_slice(),
            ["config", "user.email", "eval@example.invalid"].as_slice(),
            ["config", "user.name", "Eval"].as_slice(),
        ] {
            assert!(
                Command::new("git")
                    .arg("-C")
                    .arg(&repository)
                    .args(arguments)
                    .status()
                    .unwrap()
                    .success()
            );
        }
        fs::write(repository.join("task.json"), "{\"id\":\"pinned\"}").unwrap();
        assert!(
            Command::new("git")
                .arg("-C")
                .arg(&repository)
                .args(["add", "task.json"])
                .status()
                .unwrap()
                .success()
        );
        assert!(
            Command::new("git")
                .arg("-c")
                .arg("commit.gpgsign=false")
                .arg("-C")
                .arg(&repository)
                .args(["commit", "-m", "task"])
                .status()
                .unwrap()
                .success()
        );
        assert!(
            Command::new("git")
                .arg("-C")
                .arg(&repository)
                .args(["tag", "-a", "release", "-m", "release"])
                .status()
                .unwrap()
                .success()
        );
        let tag = String::from_utf8(
            Command::new("git")
                .arg("-C")
                .arg(&repository)
                .args(["rev-parse", "release^{tag}"])
                .output()
                .unwrap()
                .stdout,
        )
        .unwrap()
        .trim()
        .to_owned();

        let error = materialize_pinned_directory(
            &HarborSource::pinned_git(repository.to_string_lossy(), tag, "task.json").unwrap(),
        )
        .expect_err("annotated tags are not immutable commit pins");

        assert!(error.to_string().contains("commit"));
    }

    #[test]
    fn git_materialization_bounds_command_output() {
        let error =
            git_output_bounded(Command::new("sh").args(["-c", "head -c 1048577 /dev/zero"]))
                .expect_err("Git command output must be bounded");

        assert!(error.to_string().contains("output exceeded"));
    }

    #[test]
    fn root_pinned_manifest_materialization_excludes_git_metadata() {
        let temporary = tempfile::tempdir().unwrap();
        let repository = temporary.path().join("tasks");
        fs::create_dir(&repository).unwrap();
        for arguments in [
            ["init"].as_slice(),
            ["config", "user.email", "eval@example.invalid"].as_slice(),
            ["config", "user.name", "Eval"].as_slice(),
        ] {
            assert!(
                Command::new("git")
                    .arg("-C")
                    .arg(&repository)
                    .args(arguments)
                    .status()
                    .unwrap()
                    .success()
            );
        }
        fs::write(
            repository.join("task.toml"),
            "schema_version = \"1.0\"\n[task]\nname = \"example/root\"\n",
        )
        .unwrap();
        fs::write(repository.join("instruction.md"), "Do work.\n").unwrap();
        fs::create_dir_all(repository.join("environment")).unwrap();
        fs::write(repository.join("environment/Dockerfile"), "FROM scratch\n").unwrap();
        fs::create_dir_all(repository.join("tests")).unwrap();
        fs::write(repository.join("tests/test.sh"), "exit 0\n").unwrap();
        assert!(
            Command::new("git")
                .arg("-C")
                .arg(&repository)
                .args(["add", "."])
                .status()
                .unwrap()
                .success()
        );
        assert!(
            Command::new("git")
                .arg("-c")
                .arg("commit.gpgsign=false")
                .arg("-C")
                .arg(&repository)
                .args(["commit", "-m", "root task"])
                .status()
                .unwrap()
                .success()
        );
        let revision = String::from_utf8(
            Command::new("git")
                .arg("-C")
                .arg(&repository)
                .args(["rev-parse", "HEAD"])
                .output()
                .unwrap()
                .stdout,
        )
        .unwrap()
        .trim()
        .to_owned();

        let (tree, source) = materialize_pinned_directory(
            &HarborSource::pinned_git(repository.to_string_lossy(), revision, "task.toml").unwrap(),
        )
        .unwrap();
        let tree = tree.unwrap();
        let source_path = match source {
            HarborSource::Local(location) => std::path::PathBuf::from(location),
            _ => panic!("pinned source must materialize as a local directory"),
        };
        assert_eq!(source_path, tree.path().join("repository"));
        assert!(!source_path.join(".git").exists());
    }
}
