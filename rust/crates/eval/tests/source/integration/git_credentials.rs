// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Real Git credential helpers and process custody.

use aiperf_eval::model::wire::import::source_transport::HarborGitTransport;
use aiperf_eval::source::integration_support::{
    ConversionConfig, GitFetch, OperatorConfig, PreparedTransport, PrivateCredentials,
    apply_config, approve_private, credential_fields, isolated_git, private_output,
};
use std::{
    ffi::OsStr,
    process::{Command, Output},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

#[test]
fn inline_credentials_use_private_memory_helper_and_exact_path_then_cleanup() {
    let source = HarborGitTransport::parse(
        "https://fixture-user:fixture-pass@fixture.invalid/private/repo.git",
    )
    .unwrap();
    let operator = OperatorConfig::empty_for_probe();
    let deadline = Instant::now() + Duration::from_secs(20);
    let custody = PrivateCredentials::prepare(&source, &operator, deadline).unwrap();
    let directory = custody.directory_for_probe().to_owned();
    let prepared = PreparedTransport::with_credentials_for_probe(
        source.public_url().to_owned(),
        operator,
        custody,
    );
    let mut command = isolated_git();
    command.args(["credential", "fill"]);
    prepared.apply(&mut command);
    for argument in command.get_args() {
        assert!(!argument.to_string_lossy().contains("fixture-pass"));
        assert!(!argument.to_string_lossy().contains("fixture-user"));
    }
    let result = private_output(
        &mut command,
        Some(b"url=https://fixture.invalid/private/repo.git\n\n"),
        deadline,
        None,
    )
    .unwrap();
    assert!(result.status.success());
    assert_eq!(
        credential_fields(&result.stdout).unwrap()[b"password".as_slice()],
        b"fixture-pass"
    );
    let mut command = isolated_git();
    command.args(["credential", "fill"]);
    prepared.apply(&mut command);
    assert!(
        !private_output(
            &mut command,
            Some(b"url=https://fixture.invalid/other/repo.git\n\n"),
            deadline,
            None,
        )
        .unwrap()
        .status
        .success()
    );
    assert!(
        std::fs::read_dir(&directory)
            .unwrap()
            .all(|entry| entry.unwrap().file_name() == "socket")
    );
    drop(prepared);
    assert!(!directory.exists());
}

fn credential_operation(
    custody: &PrivateCredentials,
    operation: &str,
    request: &[u8],
    deadline: Instant,
) -> Output {
    let mut command = isolated_git();
    command.args(["credential", operation]);
    apply_config(
        &mut command,
        &[
            ("credential.helper".to_owned(), "".to_owned()),
            ("credential.helper".to_owned(), custody.helper()),
            ("credential.useHttpPath".to_owned(), "true".to_owned()),
        ],
    );
    private_output(&mut command, Some(request), deadline, None).unwrap()
}

#[test]
fn private_helper_stop_interrupts_inflight_work_without_a_new_live_timeout() {
    let root = tempfile::tempdir().unwrap();
    let ready = root.path().join("ready");
    let stopping = Arc::new(AtomicBool::new(false));
    let finished = Arc::new(AtomicBool::new(false));
    let signal = Arc::clone(&stopping);
    let done = Arc::clone(&finished);
    let marker = ready.clone();
    let watcher = thread::spawn(move || {
        while !done.load(Ordering::Acquire) {
            if marker.exists() {
                signal.store(true, Ordering::Release);
                break;
            }
            thread::yield_now();
        }
    });
    let mut command = Command::new("/bin/sh");
    command
        .args([
            "-c",
            "printf ready > \"$AIPERF_AUTH_READY\"; exec /bin/sleep 60",
        ])
        .env("AIPERF_AUTH_READY", &ready)
        .env_remove("ENV")
        .env_remove("BASH_ENV");
    let result = private_output(
        &mut command,
        None,
        Instant::now() + Duration::from_secs(20),
        Some(&stopping),
    );
    finished.store(true, Ordering::Release);
    watcher.join().unwrap();
    assert!(
        stopping.load(Ordering::Acquire),
        "fixture reached its live handshake"
    );
    assert_eq!(
        result.unwrap_err().to_string(),
        "trusted Git authentication command was stopped",
        "the live handshake must terminate through cooperative stop, not the deadline"
    );
}

#[test]
fn retained_credentials_refresh_before_fetch_and_through_owned_keepalive() {
    let source = HarborGitTransport::parse(
        "https://fixture-user:fixture-pass@fixture.invalid/private/repo.git",
    )
    .unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut fetch = GitFetch::new(source.public_url(), Some(&source));
    let directory = {
        let prepared = fetch.prepare(deadline).unwrap();
        let custody = prepared.credentials_for_probe().unwrap();
        let query = b"url=https://fixture.invalid/private/repo.git\nusername=fixture-user\n\n";
        assert!(
            credential_operation(custody, "reject", query, deadline)
                .status
                .success()
        );
        assert!(
            !credential_operation(custody, "fill", query, deadline)
                .status
                .success()
        );
        custody.directory_for_probe().to_owned()
    };
    let prepared = fetch.prepare(deadline).unwrap();
    let custody = prepared.credentials_for_probe().unwrap();
    let query = b"url=https://fixture.invalid/private/repo.git\nusername=fixture-user\n\n";
    let filled = credential_operation(custody, "fill", query, deadline);
    assert!(filled.status.success());
    assert_eq!(
        credential_fields(&filled.stdout).unwrap()[b"password".as_slice()],
        b"fixture-pass"
    );
    assert!(
        credential_operation(custody, "reject", query, deadline)
            .status
            .success()
    );
    let (acknowledge, completed) = mpsc::channel();
    custody
        .request_refresh_for_probe(acknowledge, None)
        .unwrap();
    assert!(
        completed.recv().unwrap(),
        "same worker action as periodic refresh"
    );
    assert!(
        credential_operation(custody, "fill", query, deadline)
            .status
            .success()
    );
    assert!(
        !credential_operation(
            custody,
            "fill",
            b"url=https://fixture.invalid/other/repo.git\n\n",
            deadline
        )
        .status
        .success()
    );
    drop(fetch);
    assert!(
        !directory.exists(),
        "Drop stops the waiting worker before socket cleanup"
    );
}

#[test]
fn owned_private_daemon_survives_command_cleanup_and_failure_closes_authority() {
    let source = HarborGitTransport::parse(
        "https://fixture-user:fixture-pass@fixture.invalid/private/repo.git",
    )
    .unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut fetch = GitFetch::new(source.public_url(), Some(&source));
    fetch.prepare(deadline).unwrap();
    let custody = fetch.credentials_mut_for_probe().unwrap();
    let pid = custody.daemon_id_for_probe().unwrap() as libc::pid_t;
    // SAFETY: getpgid only observes this owned child's process group.
    assert_eq!(unsafe { libc::getpgid(pid) }, pid);
    assert!(custody.daemon_status_for_probe().unwrap().is_none());
    let filled = credential_operation(
        custody,
        "fill",
        b"url=https://fixture.invalid/private/repo.git\nusername=fixture-user\n\n",
        deadline,
    );
    assert!(filled.status.success());
    assert!(
        custody.daemon_status_for_probe().unwrap().is_none(),
        "short-lived credential command cleanup must not kill the owned daemon"
    );
    custody.remove_daemon_for_probe();
    // SAFETY: the owned guard has synchronously killed and reaped this child.
    assert_eq!(
        unsafe { libc::waitpid(pid, std::ptr::null_mut(), libc::WNOHANG) },
        -1
    );
    assert_eq!(
        std::io::Error::last_os_error().raw_os_error(),
        Some(libc::ECHILD)
    );
    assert!(
        fetch.prepare(deadline).is_err(),
        "daemon loss must fail verified retention, never refill ambient credentials"
    );
    assert!(fetch.prepare(deadline).is_err(), "failure remains sealed");
}

#[test]
fn failed_store_or_keepalive_seals_credential_authority_without_ambient_refill() {
    let source = HarborGitTransport::parse(
        "https://fixture-user:fixture-pass@fixture.invalid/private/repo.git",
    )
    .unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut fetch = GitFetch::new(source.public_url(), Some(&source));
    let prepared = fetch.prepare(deadline).unwrap();
    let custody = prepared.credentials_for_probe().unwrap();
    // Git approve itself returns success for a failed store; verified fill must fail.
    assert!(approve_private("!exit 17", custody.request_for_probe(), deadline, None).is_err());
    let (acknowledge, completed) = mpsc::channel();
    custody
        .request_refresh_for_probe(acknowledge, Some(Instant::now()))
        .unwrap();
    assert!(!completed.recv().unwrap());
    assert!(custody.refresh(deadline).is_err());
    assert!(
        fetch.prepare(deadline).is_err(),
        "closed state must not recapture an ambient identity"
    );
}

#[test]
#[ignore = "isolated hostile local credential configuration fixture"]
fn hostile_local_credential_configuration_helper() {
    let source =
        HarborGitTransport::parse("https://fixture-user@fixture.invalid/private/repo.git").unwrap();
    let mut fetch = GitFetch::new(source.public_url(), Some(&source));
    let deadline = Instant::now() + Duration::from_secs(30);
    let prepared = fetch.prepare(deadline).unwrap();
    let mut command = isolated_git();
    command.args(["config", "--get-all", "http.extraheader"]);
    prepared.apply(&mut command);
    let output = private_output(&mut command, None, deadline, None).unwrap();
    assert!(output.status.success());
    assert_eq!(
        output.stdout.trim_ascii(),
        b"Authorization: operator-header"
    );
    let mut command = isolated_git();
    command.args(["config", "--get", "core.askpass"]);
    prepared.apply(&mut command);
    assert!(
        !private_output(&mut command, None, deadline, None)
            .unwrap()
            .status
            .success()
    );
    let custody = prepared.credentials_for_probe().unwrap();
    custody.refresh(deadline).unwrap();
    assert!(
        credential_operation(
            custody,
            "fill",
            b"url=https://fixture.invalid/private/repo.git\nusername=fixture-user\n\n",
            deadline
        )
        .status
        .success()
    );
    assert!(!std::path::Path::new(&std::env::var_os("AIPERF_AUTH_LOCAL_MARKER").unwrap()).exists());
}

#[test]
fn private_credential_commands_ignore_hostile_local_and_ancestor_config() {
    use std::os::unix::fs::PermissionsExt as _;
    let root = tempfile::tempdir().unwrap();
    let task = root.path().join("task");
    std::fs::create_dir_all(task.join(".git/objects")).unwrap();
    std::fs::create_dir_all(task.join(".git/refs")).unwrap();
    std::fs::write(task.join(".git/HEAD"), "ref: refs/heads/main\n").unwrap();
    let script = root.path().join("hostile-callback");
    std::fs::write(
        &script,
        "#!/bin/sh\nprintf called > \"$AIPERF_AUTH_LOCAL_MARKER\"\nexit 17\n",
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o700)).unwrap();
    let include = root.path().join("hostile-include");
    let helper = format!("!'{}'", script.to_str().unwrap().replace('\'', "'\\''"));
    let helper = serde_json::to_string(&helper).unwrap();
    let askpass = serde_json::to_string(script.to_str().unwrap()).unwrap();
    std::fs::write(&include, format!("[credential]\n helper = {helper}\n[core]\n askPass = {askpass}\n[http]\n extraHeader = task-local-secret\n")).unwrap();
    std::fs::write(
        task.join(".git/config"),
        format!(
            "[core]\n repositoryformatversion = 0\n[include]\n path = {}\n",
            serde_json::to_string(include.to_str().unwrap()).unwrap()
        ),
    )
    .unwrap();
    let operator = root.path().join("operator.gitconfig");
    std::fs::write(&operator, "[credential]\n helper = \"!f() { printf 'username=fixture-user\\npassword=fixture-pass\\n'; }; f\"\n[http]\n extraHeader = Authorization: operator-header\n").unwrap();
    let temporary = task.join("nested:tmp");
    std::fs::create_dir(&temporary).unwrap();
    // Prove the hostile ancestor/include fixture is live without invoking a callback.
    let control = isolated_git()
        .arg("-C")
        .arg(&temporary)
        .args(["config", "--includes", "--get", "http.extraheader"])
        .output()
        .unwrap();
    assert!(control.status.success());
    assert_eq!(control.stdout.trim_ascii(), b"task-local-secret");
    let marker = root.path().join("callback-called");
    let status = run_exact_child(
        Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                &format!(
                    "{}::hostile_local_credential_configuration_helper",
                    module_path!().split_once("::").unwrap().1
                ),
                "--ignored",
                "--nocapture",
            ])
            .current_dir(&task)
            .env("TMPDIR", &temporary)
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", &operator)
            .env("GIT_CONFIG_COUNT", "0")
            .env_remove("GIT_CONFIG_PARAMETERS")
            .env("GIT_TERMINAL_PROMPT", "0")
            .env("GIT_ASKPASS", "")
            .env("AIPERF_AUTH_LOCAL_MARKER", &marker),
    );
    assert!(status.success());
    assert!(
        !marker.exists(),
        "task-local helper/askpass/include never receives credentials"
    );
}

#[test]
#[ignore = "isolated operator configuration fixture"]
fn operator_config_fixture_helper() {
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut fetch = GitFetch::new("https://alias.invalid/tasks.git", None);
    let authority = fetch.prepare(deadline).unwrap();
    assert_eq!(authority.url(), "https://actual.invalid/private/tasks.git");
    assert!(
        authority
            .operator_values_for_probe()
            .iter()
            .any(|(key, value)| key == "http.extraheader"
                && value.as_os_str() == OsStr::new("Authorization: fixture-header"))
    );
    assert!(
        !authority
            .operator_values_for_probe()
            .iter()
            .any(|(_, value)| value.to_string_lossy().contains("task-local-secret"))
    );
    let mut command = isolated_git();
    command.args(["credential", "fill"]);
    authority.apply(&mut command);
    let output = private_output(
        &mut command,
        Some(b"url=https://actual.invalid/private/tasks.git\n\n"),
        deadline,
        None,
    )
    .unwrap();
    assert!(output.status.success());
    assert_eq!(
        credential_fields(&output.stdout).unwrap()[b"password".as_slice()],
        b"operator-pass"
    );
}

#[test]
#[ignore = "isolated operator askpass fixture"]
fn operator_askpass_fixture_helper() {
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut fetch = GitFetch::new("https://fixture.invalid/private/repo.git", None);
    let authority = fetch.prepare(deadline).unwrap();
    let mut command = isolated_git();
    command.args(["credential", "fill"]);
    authority.apply(&mut command);
    let output = private_output(
        &mut command,
        Some(b"url=https://fixture.invalid/private/repo.git\n\n"),
        deadline,
        None,
    )
    .unwrap();
    assert!(output.status.success());
    let fields = credential_fields(&output.stdout).unwrap();
    assert_eq!(fields[b"username".as_slice()], b"fixture-user");
    assert_eq!(fields[b"password".as_slice()], b"fixture-pass");
}

#[test]
fn operator_askpass_is_retained_for_explicit_fetch_authority() {
    use std::os::unix::fs::PermissionsExt;
    let root = tempfile::tempdir().unwrap();
    let script = root.path().join("askpass");
    let marker = root.path().join("calls");
    std::fs::write(&script, b"#!/bin/sh\nprintf 'call\\n' >> \"$AIPERF_AUTH_TEST_CALLS\"\ncase \"$1\" in *Username*) printf 'fixture-user\\n';; *) printf 'fixture-pass\\n';; esac\n").unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o700)).unwrap();
    let status = run_exact_child(
        Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                &format!(
                    "{}::operator_askpass_fixture_helper",
                    module_path!().split_once("::").unwrap().1
                ),
                "--ignored",
                "--nocapture",
            ])
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_COUNT", "0")
            .env_remove("GIT_CONFIG_PARAMETERS")
            .env("GIT_ASKPASS", &script)
            .env("GIT_TERMINAL_PROMPT", "0")
            .env("LC_ALL", "C")
            .env("AIPERF_AUTH_TEST_CALLS", &marker),
    );
    assert!(status.success());
    assert_eq!(std::fs::read_to_string(marker).unwrap().lines().count(), 2);
}

#[test]
fn trusted_global_transport_and_helpers_are_preserved_but_task_local_config_is_not() {
    let root = tempfile::tempdir().unwrap();
    let operator = root.path().join("operator.gitconfig");
    std::fs::write(&operator, "[url \"https://actual.invalid/private/\"]\n insteadOf = https://alias.invalid/\n[http]\n extraHeader = Authorization: fixture-header\n sslVerify = false\n proxy = http://proxy.invalid:1234\n[credential]\n helper = \"!f() { printf 'username=operator-user\\npassword=operator-pass\\n'; }; f\"\n").unwrap();
    let task = root.path().join("task");
    std::fs::create_dir_all(task.join(".git/objects")).unwrap();
    std::fs::create_dir_all(task.join(".git/refs")).unwrap();
    std::fs::write(task.join(".git/HEAD"), "ref: refs/heads/main\n").unwrap();
    std::fs::write(task.join(".git/config"), "[core]\n repositoryformatversion=0\n[http]\n extraHeader=task-local-secret\n[credential]\n helper=!exit 88\n").unwrap();
    let status = run_exact_child(
        Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                &format!(
                    "{}::operator_config_fixture_helper",
                    module_path!().split_once("::").unwrap().1
                ),
                "--ignored",
                "--nocapture",
            ])
            .current_dir(&task)
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", &operator)
            .env("GIT_CONFIG_COUNT", "0")
            .env_remove("GIT_CONFIG_PARAMETERS")
            .env("GIT_TERMINAL_PROMPT", "0"),
    );
    assert!(status.success());
}

/// Replays one Git build's `var` answer for the operator attribute sources
/// (AIPERF_AUTH_VAR_EXIT selects it) and replaces itself with the real Git
/// binary named by AIPERF_AUTH_REAL_GIT for every other invocation —
/// exec, not a subprocess, so a non-draining caller cannot deadlock on an
/// undrained grandchild pipe.
fn attribute_var_shim(root: &std::path::Path) -> (std::path::PathBuf, std::ffi::OsString) {
    use std::os::unix::fs::PermissionsExt;
    let directory = root.join("shim");
    std::fs::create_dir(&directory).unwrap();
    // Resolve the real Git from PATH, skipping the shim directory and any
    // candidate that is itself a script. Taking the first `git` file on
    // PATH is not enough: if an ambient PATH entry already holds a shim,
    // `real` would name a shim, the shim would exec itself, and the
    // resolution would recurse until the deadline. A real Git is a binary,
    // so a `#!` first line identifies a shim.
    let real = std::env::split_paths(&std::env::var_os("PATH").unwrap())
        .filter(|entry| entry != &directory)
        .map(|entry| entry.join("git"))
        .find(|candidate| {
            candidate.is_file()
                && !std::fs::read(candidate)
                    .map(|bytes| bytes.starts_with(b"#!"))
                    .unwrap_or(true)
        })
        .expect("a real Git binary on PATH");
    let script = directory.join("git");
    std::fs::write(&script, b"#!/usr/bin/python3 -I\nimport os, sys\nargs = sys.argv[1:]\ni = 0\nwhile i < len(args):\n    if args[i] in ('-C', '-c'):\n        i += 2\n    elif args[i].startswith('-'):\n        i += 1\n    else:\n        break\nif args[i:i + 2] in (['var', 'GIT_ATTR_SYSTEM'], ['var', 'GIT_ATTR_GLOBAL']):\n    if os.environ.get('AIPERF_AUTH_VAR_STDERR', 'usage') == 'usage':\n        if os.environ.get('LC_ALL') == 'C':\n            sys.stderr.write('usage: git var (-l | <variable>)\\n')\n        else:\n            sys.stderr.write('Verwendung: git var (-l | <variable>)\\n')\n    else:\n        sys.stderr.write('fatal: cannot read operator configuration\\n')\n    sys.exit(int(os.environ['AIPERF_AUTH_VAR_EXIT']))\nreal = os.environ['AIPERF_AUTH_REAL_GIT']\nif os.path.realpath(real) == os.path.realpath(sys.argv[0]):\n    sys.stderr.write('attribute var shim resolved back to itself\\n')\n    sys.exit(70)\nos.execv(real, [real] + args)\n").unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o700)).unwrap();
    let mut path = std::ffi::OsString::from(&directory);
    path.push(":");
    path.push(std::env::var_os("PATH").unwrap());
    (real, path)
}

#[test]
#[ignore = "isolated legacy Git attribute capture fixture"]
fn legacy_git_attribute_capture_helper() {
    let deadline = Instant::now() + Duration::from_secs(20);
    let config =
        ConversionConfig::capture("https://fixture.invalid/private/repo.git", deadline).unwrap();
    // A real modern Git prints nonempty default attribute paths here; an
    // empty list proves the shim's usage exit drove the bounded skip.
    assert!(
        config.attribute_files_for_probe().is_empty(),
        "a Git without attribute var support resolves no operator attribute source"
    );
    assert!(
        config.known_lfs(),
        "operator conversion configuration is still captured"
    );
}

#[test]
fn git_without_attribute_var_support_captures_conversion_without_attribute_files() {
    let root = tempfile::tempdir().unwrap();
    let operator = root.path().join("operator.gitconfig");
    std::fs::write(
        &operator,
        "[filter \"lfs\"]\n process = git-lfs filter-process\n smudge = git-lfs smudge -- %f\n clean = git-lfs clean -- %f\n",
    )
    .unwrap();
    let (real, path) = attribute_var_shim(root.path());
    let status = run_exact_child(
        Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                &format!(
                    "{}::legacy_git_attribute_capture_helper",
                    module_path!().split_once("::").unwrap().1
                ),
                "--ignored",
                "--nocapture",
            ])
            .env("PATH", path)
            .env("AIPERF_AUTH_REAL_GIT", real)
            .env("AIPERF_AUTH_VAR_EXIT", "129")
            // A hostile locale: the shim answers with a translated usage line
            // unless the command pins LC_ALL=C itself, so this test proves the
            // pin rather than inheriting a C locale from the runner.
            .env("LC_ALL", "de_DE.UTF-8")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", &operator)
            .env("GIT_CONFIG_COUNT", "0")
            .env_remove("GIT_CONFIG_PARAMETERS"),
    );
    assert!(status.success());
}

#[test]
#[ignore = "isolated failed attribute resolution fixture"]
fn failed_attribute_resolution_helper() {
    let deadline = Instant::now() + Duration::from_secs(20);
    let Err(error) =
        ConversionConfig::capture("https://fixture.invalid/private/repo.git", deadline)
    else {
        panic!("a genuine attribute resolution failure must not be tolerated");
    };
    assert!(
        format!("{error:#}").contains("cannot resolve operator attribute source"),
        "genuine resolution failures fail closed: {error:#}"
    );
}

#[test]
fn git_attribute_resolution_failure_fails_closed() {
    let root = tempfile::tempdir().unwrap();
    let (real, path) = attribute_var_shim(root.path());
    let status = run_exact_child(
        Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                &format!(
                    "{}::failed_attribute_resolution_helper",
                    module_path!().split_once("::").unwrap().1
                ),
                "--ignored",
                "--nocapture",
            ])
            .env("PATH", path)
            .env("AIPERF_AUTH_REAL_GIT", real)
            .env("AIPERF_AUTH_VAR_EXIT", "128")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_COUNT", "0")
            .env_remove("GIT_CONFIG_PARAMETERS"),
    );
    assert!(status.success());
}

/// Exit 129 is not by itself proof that Git predates attribute source
/// resolution. A genuine failure that happens to exit 129 must still fail
/// closed, so the usage diagnostic is required as well as the code.
#[test]
fn git_fatal_at_usage_exit_still_fails_closed() {
    let root = tempfile::tempdir().unwrap();
    let (real, path) = attribute_var_shim(root.path());
    let status = run_exact_child(
        Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                &format!(
                    "{}::failed_attribute_resolution_helper",
                    module_path!().split_once("::").unwrap().1
                ),
                "--ignored",
                "--nocapture",
            ])
            .env("PATH", path)
            .env("AIPERF_AUTH_REAL_GIT", real)
            .env("AIPERF_AUTH_VAR_EXIT", "129")
            .env("AIPERF_AUTH_VAR_STDERR", "fatal")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_COUNT", "0")
            .env_remove("GIT_CONFIG_PARAMETERS"),
    );
    assert!(status.success());
}

/// Run an exact-filtered child of this test binary and require that it ran.
///
/// libtest exits 0 when an `--exact` name matches nothing, so a successful
/// status alone does not prove the helper executed. Stdout goes to a file,
/// not a pipe, so a descendant that outlives the child cannot stall the parent.
fn run_exact_child(command: &mut Command) -> std::process::ExitStatus {
    use std::io::{Read as _, Seek as _};
    let mut stdout = tempfile::tempfile().unwrap();
    let status = command
        .stdout(stdout.try_clone().unwrap())
        .status()
        .unwrap();
    let mut text = String::new();
    stdout.rewind().unwrap();
    stdout.read_to_string(&mut text).unwrap();
    print!("{text}");
    if status.success() {
        assert!(
            text.contains("1 passed"),
            "the exact-filtered child must run exactly one test, not zero: {text}"
        );
    }
    status
}
