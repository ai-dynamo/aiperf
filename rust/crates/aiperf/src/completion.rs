// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! `--install-completion`: generate the shell completion script and install it
//! where the shell loads it.
//!
//! The documented product surface is the oracle's keyword-only command: it
//! takes `--shell <bash|zsh|fish>` (auto-detected when omitted) and
//! `-o/--output <PATH>`, writes the script to the shell's completion
//! directory, and adds the loader to `~/.bashrc` or the `fpath` entry to
//! `~/.zshrc`. The generated script itself comes from the clap command tree
//! built from the dispatch command table, so subcommand flags complete.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use aiperf_core::terminal::output;

/// The program name the generated scripts and installed files are named for.
const PROGRAM_NAME: &str = "aiperf";

/// The bound on an existing shell rc file: a larger file is refused rather
/// than rewritten from a truncated read.
const RC_FILE_LIMIT: u64 = 1024 * 1024;

/// The `--install-completion` help body.
const HELP: &str = "Install shell completion for bash, zsh, or fish.\n\n\
Usage: aiperf --install-completion [--shell <SHELL>] [-o, --output <PATH>]\n\n\
Options:\n\
\x20     --shell <SHELL>  Shell to install completion for: bash, zsh, or fish (auto-detected when omitted)\n\
\x20 -o, --output <PATH>  Output path for the completion script; a relative path is resolved to an absolute one (default: the shell's completion directory)\n\
\x20 -h, --help           Print help\n";

/// A completion shell the surface accepts.
///
/// `clap_complete::Shell` also names elvish and powershell, but the help text,
/// the rejection message, and the completion tree all advertise exactly these
/// three. The parser accepts exactly these three so no surface is broader than
/// the contract it belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shell {
    Bash,
    Zsh,
    Fish,
}

impl Shell {
    fn from_name(name: &str) -> Option<Self> {
        match name {
            "bash" => Some(Self::Bash),
            "zsh" => Some(Self::Zsh),
            "fish" => Some(Self::Fish),
            _ => None,
        }
    }

    fn clap(self) -> clap_complete::Shell {
        match self {
            Self::Bash => clap_complete::Shell::Bash,
            Self::Zsh => clap_complete::Shell::Zsh,
            Self::Fish => clap_complete::Shell::Fish,
        }
    }

    /// The rc file shell an install edits with a loader line, or `None` for
    /// fish, which loads its completions directory itself.
    fn rc_shell(self) -> Option<RcShell> {
        match self {
            Self::Bash => Some(RcShell::Bash),
            Self::Zsh => Some(RcShell::Zsh),
            Self::Fish => None,
        }
    }
}

/// A shell whose rc file an install edits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RcShell {
    Bash,
    Zsh,
}

/// The parsed `--install-completion` argv.
#[derive(Debug)]
struct InstallRequest {
    shell: Option<Shell>,
    output: Option<PathBuf>,
}

#[derive(Debug)]
enum Parsed {
    Help,
    Install(InstallRequest),
}

/// The process inputs the install reads.
///
/// Every field is injected rather than read at the point of use so the unit
/// tests exercise detection, default paths, and rc-file editing without
/// mutating the process environment or the real home directory.
struct InstallEnvironment {
    home: Option<PathBuf>,
    zsh_custom: Option<PathBuf>,
    zsh: Option<PathBuf>,
    shell: Option<OsString>,
    parent_shell: Option<Shell>,
    zsh_version: bool,
    bash_version: bool,
    fish_version: bool,
}

impl InstallEnvironment {
    fn from_process() -> Self {
        Self {
            home: aiperf_core::fsio::path::home_dir(),
            zsh_custom: non_empty_env("ZSH_CUSTOM").map(PathBuf::from),
            zsh: non_empty_env("ZSH").map(PathBuf::from),
            shell: non_empty_env("SHELL"),
            parent_shell: parent_process_shell(),
            zsh_version: non_empty_env("ZSH_VERSION").is_some(),
            bash_version: non_empty_env("BASH_VERSION").is_some(),
            fish_version: non_empty_env("FISH_VERSION").is_some(),
        }
    }
}

/// A variable's value when it is set and non-empty (the oracle treats an empty
/// value as unset for these shell probes).
fn non_empty_env(name: &str) -> Option<OsString> {
    std::env::var_os(name).filter(|value| !value.is_empty())
}

/// What an install produced, for the confirmation report.
struct Installed {
    script_path: PathBuf,
    /// The rc file the loader was written to, as the user refers to it
    /// (`~/.bashrc`), not the resolved write target.
    rc_path: Option<PathBuf>,
}

/// Route `--install-completion` arguments and return the process exit code.
pub(crate) fn run(argv: &[String]) -> anyhow::Result<i32> {
    let request = match parse_argv(argv)? {
        Parsed::Help => {
            output::emit(HELP)?;
            return Ok(0);
        }
        Parsed::Install(request) => request,
    };

    let environment = InstallEnvironment::from_process();
    let shell = match request.shell.or_else(|| detect_shell(&environment)) {
        Some(shell) => shell,
        None => {
            // The oracle exits 1 here: the argv was valid, the environment
            // could not answer. The report is best-effort so a failing stderr
            // device cannot replace the decided code.
            let _ = output::emit_err(
                "Could not auto-detect shell. Please specify --shell explicitly.\n",
            );
            return Ok(1);
        }
    };

    let installed = install(shell, request.output.as_deref(), &environment)?;
    report(shell, &installed, &environment)?;
    Ok(0)
}

/// Parse the arguments that follow `--install-completion`.
fn parse_argv(argv: &[String]) -> anyhow::Result<Parsed> {
    let mut request = InstallRequest {
        shell: None,
        output: None,
    };
    let mut index = 0;
    while let Some(argument) = argv.get(index) {
        match argument.as_str() {
            "-h" | "--help" => return Ok(Parsed::Help),
            "--shell" => {
                let value = argv.get(index + 1).ok_or_else(|| {
                    output::usage_error("--install-completion: `--shell` requires a value")
                })?;
                request.shell = Some(parse_shell_once(request.shell, value)?);
                index += 2;
            }
            "-o" | "--output" => {
                let value = argv.get(index + 1).ok_or_else(|| {
                    output::usage_error("--install-completion: `--output` requires a value")
                })?;
                request.output = Some(parse_output_once(request.output.take(), value)?);
                index += 2;
            }
            other => {
                if let Some(value) = other.strip_prefix("--shell=") {
                    request.shell = Some(parse_shell_once(request.shell, value)?);
                } else if let Some(value) = other.strip_prefix("--output=") {
                    request.output = Some(parse_output_once(request.output.take(), value)?);
                } else if let Some(value) = other.strip_prefix("-o=") {
                    request.output = Some(parse_output_once(request.output.take(), value)?);
                } else if let Some(value) =
                    other.strip_prefix("-o").filter(|value| !value.is_empty())
                {
                    // The oracle's tokenizer also accepts the attached short
                    // form (`-oprinted`).
                    request.output = Some(parse_output_once(request.output.take(), value)?);
                } else {
                    return Err(output::usage_error(format!(
                        "--install-completion: unexpected argument `{other}`"
                    )));
                }
                index += 1;
            }
        }
    }
    Ok(Parsed::Install(request))
}

/// Convert one `--shell` value, rejecting anything outside the documented set.
fn parse_shell(value: &str) -> anyhow::Result<Shell> {
    Shell::from_name(value).ok_or_else(|| {
        output::usage_error(format!(
            "unsupported completion shell `{value}`; supported shells are bash, zsh, and fish"
        ))
    })
}

/// [`parse_shell`] for a scalar option: the oracle rejects a repeated
/// `--shell` rather than letting the last one win.
fn parse_shell_once(previous: Option<Shell>, value: &str) -> anyhow::Result<Shell> {
    if previous.is_some() {
        return Err(output::usage_error(
            "--install-completion: `--shell` may be given only once",
        ));
    }
    parse_shell(value)
}

/// Convert one `--output` value for a scalar option: a repeated `--output` is
/// a usage error, matching the oracle's repeated-scalar rejection.
fn parse_output_once(previous: Option<PathBuf>, value: &str) -> anyhow::Result<PathBuf> {
    if previous.is_some() {
        return Err(output::usage_error(
            "--install-completion: `--output` may be given only once",
        ));
    }
    Ok(PathBuf::from(value))
}

/// Detect the invoking shell the way the oracle does: the shell's own version
/// variable, then the parent process name, then `$SHELL`.
fn detect_shell(environment: &InstallEnvironment) -> Option<Shell> {
    if environment.zsh_version {
        return Some(Shell::Zsh);
    }
    if environment.bash_version {
        return Some(Shell::Bash);
    }
    if environment.fish_version {
        return Some(Shell::Fish);
    }
    if let Some(shell) = environment.parent_shell {
        return Some(shell);
    }
    let shell = environment.shell.as_ref()?;
    shell_from_process_name(Path::new(shell).file_name()?.to_str()?)
}

/// Map a shell process name (`bash`, `-bash`, `/usr/bin/zsh`) to an accepted
/// shell. The probe order matches the oracle's: zsh, then bash, then fish.
fn shell_from_process_name(name: &str) -> Option<Shell> {
    let name = name.to_lowercase();
    if name.contains("zsh") {
        Some(Shell::Zsh)
    } else if name.contains("bash") {
        Some(Shell::Bash)
    } else if name.contains("fish") {
        Some(Shell::Fish)
    } else {
        None
    }
}

/// The invoking shell's parent process name, when `ps` can report it.
///
/// Best effort: a missing `ps`, a non-zero exit, or a non-UTF-8 name all fall
/// through to the `$SHELL` probe.
#[cfg(unix)]
fn parent_process_shell() -> Option<Shell> {
    let parent = nix::unistd::getppid().as_raw().to_string();
    let output = std::process::Command::new("ps")
        .args(["-p", &parent, "-o", "comm="])
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    shell_from_process_name(String::from_utf8_lossy(&output.stdout).trim())
}

#[cfg(not(unix))]
fn parent_process_shell() -> Option<Shell> {
    None
}

/// The oh-my-zsh custom completions directory, when oh-my-zsh is detected.
fn omz_completions_dir(environment: &InstallEnvironment) -> Option<PathBuf> {
    if let Some(custom) = &environment.zsh_custom
        && custom.is_dir()
    {
        return Some(custom.join("completions"));
    }
    let zsh = environment.zsh.as_ref()?;
    zsh.is_dir().then(|| zsh.join("custom").join("completions"))
}

/// The shell-specific default install path.
fn default_completion_path(
    shell: Shell,
    environment: &InstallEnvironment,
) -> anyhow::Result<PathBuf> {
    // The `_cyclopts_` prefix keeps the zsh autoload entry from shadowing a
    // helper of the same name, and matches the oracle's installed name.
    // oh-my-zsh resolves its own directory, so it needs no home.
    if shell == Shell::Zsh
        && let Some(directory) = omz_completions_dir(environment)
    {
        return Ok(directory.join(format!("_cyclopts_{PROGRAM_NAME}")));
    }
    if environment.home.is_none() && shell.rc_shell().is_some() {
        return Err(missing_rc_home());
    }
    let home = home_directory(environment)?;
    Ok(match shell {
        Shell::Zsh => home
            .join(".zsh")
            .join("completions")
            .join(format!("_cyclopts_{PROGRAM_NAME}")),
        Shell::Bash => home
            .join(".local")
            .join("share")
            .join("bash-completion")
            .join("completions")
            .join(PROGRAM_NAME),
        Shell::Fish => home
            .join(".config")
            .join("fish")
            .join("completions")
            .join(format!("{PROGRAM_NAME}.fish")),
    })
}

/// The default script directory's home, or its explicit-output remedy.
fn home_directory(environment: &InstallEnvironment) -> anyhow::Result<&Path> {
    environment.home.as_deref().ok_or_else(|| {
        anyhow::anyhow!(
            "cannot resolve the home directory for the completion install; \
             pass `-o/--output` to choose the script path"
        )
    })
}

/// Generate the completion script for `shell`.
fn completion_script(shell: Shell) -> Vec<u8> {
    let mut script = Vec::new();
    clap_complete::generate(
        shell.clap(),
        &mut completion_root_command(),
        PROGRAM_NAME,
        &mut script,
    );
    if shell == Shell::Zsh {
        // `clap_complete` names the zsh function after the program (`_aiperf`)
        // and expects the installed file to be `_aiperf`. The install path is
        // the oracle's `_cyclopts_aiperf`, and zsh autoloads an fpath file
        // under its basename, so the function must carry the same name or the
        // first completion attempt in a session defines `_aiperf` and returns
        // without completing. The oracle's own zsh generator namespaces the
        // function the same way.
        let namespaced = String::from_utf8_lossy(&script).replace(
            &format!("_{PROGRAM_NAME}"),
            &format!("_cyclopts_{PROGRAM_NAME}"),
        );
        return namespaced.into_bytes();
    }
    script
}

/// Write the script and, for bash and zsh, the rc-file loader.
fn install(
    shell: Shell,
    requested: Option<&Path>,
    environment: &InstallEnvironment,
) -> anyhow::Result<Installed> {
    let script_path = match requested {
        // Deliberate divergence from the pinned oracle (cyclopts 4.23.2), which
        // interpolates the caller's spelling verbatim; only cyclopts 5.x added
        // `output.absolute()`. A caller-supplied `-o` path is resolved with
        // `std::path::absolute` (no symlink canonicalization) before it is
        // written and before the rc-file loader is built. Keeping the caller's
        // spelling would
        // make a relative `-o rel.bash` write `[ -f 'rel.bash' ]` into
        // `~/.bashrc` — a loader that resolves against whatever directory a
        // new shell starts in, so the completion silently never loads. The
        // absolute form is also what the confirmation reports.
        Some(path) => std::path::absolute(path)
            .map_err(|error| anyhow::anyhow!("resolving {}: {error}", path.display()))?,
        None => default_completion_path(shell, environment)?,
    };
    // Validate the rc file before installing anything. An rc file that is over
    // the read bound, not valid UTF-8, or a dangling symlink is refused here,
    // so a failed install does not leave the completion script behind.
    if let Some(rc_shell) = shell.rc_shell() {
        validate_rc_file(rc_shell, environment)?;
    }
    write_script(&script_path, &completion_script(shell))?;
    let rc_path = match shell.rc_shell() {
        Some(rc_shell) => add_to_rc_file(&script_path, rc_shell, environment)?,
        None => None,
    };
    Ok(Installed {
        script_path,
        rc_path,
    })
}

/// Create the script's parent directory and write the script over any existing
/// file.
fn write_script(path: &Path, script: &[u8]) -> anyhow::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|error| anyhow::anyhow!("creating {}: {error}", parent.display()))?;
    }
    write_truncating(path, script)
}

/// Overwrite `path` with `bytes`, refusing a symlink leaf on Unix so the
/// install never writes through a link planted at the completion path.
fn write_truncating(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    use std::io::Write;

    #[cfg(unix)]
    let opened = {
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(path)
    };
    #[cfg(not(unix))]
    let opened = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path);

    let mut file =
        opened.map_err(|error| anyhow::anyhow!("writing {}: {error}", path.display()))?;
    file.write_all(bytes)
        .and_then(|()| file.flush())
        .map_err(|error| anyhow::anyhow!("writing {}: {error}", path.display()))
}

/// Quote `value` as one shell word for bash and zsh.
///
/// Single quotes keep a path inert: a home directory containing a space stays
/// one word, and `$`, backticks, `!` and `"` are never expanded when the rc
/// file is sourced. An embedded single quote is written as `'\''`, the
/// standard close-escape-reopen form.
fn shell_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\\''"))
}

/// The directory the installed script lives in, as the oracle's
/// `str(Path(output).parent)` renders it: a bare filename has the parent `.`,
/// not an empty string.
fn script_directory(script_path: &Path) -> String {
    script_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .display()
        .to_string()
}

fn missing_rc_home() -> anyhow::Error {
    anyhow::anyhow!(
        "cannot resolve the home directory for the completion install; the bash/zsh \
         rc file lives under the home directory, so `-o/--output` does not change where the \
         loader goes — set `HOME`"
    )
}

/// The rc file a shell's install edits.
///
/// The rc file is `.bashrc` or `.zshrc` under the resolved home, so unlike the
/// default script path a missing home cannot be worked around with
/// `-o/--output`: the loader has nowhere to be written. Report that directly
/// rather than repeating the `-o` advice the caller may already have followed.
fn rc_file_path(shell: RcShell, environment: &InstallEnvironment) -> anyhow::Result<PathBuf> {
    let home = environment.home.as_deref().ok_or_else(missing_rc_home)?;
    Ok(match shell {
        RcShell::Bash => home.join(".bashrc"),
        RcShell::Zsh => home.join(".zshrc"),
    })
}

/// Resolve and read the rc file an install would edit, without writing
/// anything. A file that cannot be read is refused before the completion
/// script is installed, so a failed install leaves no partial state.
fn validate_rc_file(shell: RcShell, environment: &InstallEnvironment) -> anyhow::Result<()> {
    // oh-my-zsh already puts the completions directory on `$fpath`, so the
    // install never touches an rc file.
    if shell == RcShell::Zsh && omz_completions_dir(environment).is_some() {
        return Ok(());
    }
    let rc_path = rc_file_path(shell, environment)?;
    read_rc_file(&resolve_existing(&rc_path))?;
    Ok(())
}

/// Add the loader to the shell's rc file, leaving an already-configured file
/// untouched. Returns the rc path as the user refers to it, or `None` when the
/// shell already loads its completions directory (oh-my-zsh).
fn add_to_rc_file(
    script_path: &Path,
    shell: RcShell,
    environment: &InstallEnvironment,
) -> anyhow::Result<Option<PathBuf>> {
    // oh-my-zsh already puts the completions directory on `$fpath`.
    if shell == RcShell::Zsh && omz_completions_dir(environment).is_some() {
        return Ok(None);
    }

    let rc_path = rc_file_path(shell, environment)?;
    let write_path = resolve_existing(&rc_path);
    let existing = read_rc_file(&write_path)?;

    match shell {
        RcShell::Bash => {
            let loader = format!(
                "[ -f {} ] && . {}",
                shell_quote(&script_path.display().to_string()),
                shell_quote(&script_path.display().to_string())
            );
            if bash_loader_present(&existing, script_path) {
                return Ok(Some(rc_path));
            }
            let mut block = String::new();
            if !existing.is_empty() && !existing.ends_with('\n') {
                block.push('\n');
            }
            block.push_str(&format!("# Load {PROGRAM_NAME} completion\n{loader}\n"));
            // Rewrite atomically rather than appending: an append cut short
            // leaves an unterminated quote that breaks every new shell, and the
            // full new contents are already in memory.
            let mut body = existing;
            body.push_str(&block);
            atomic_replace(&write_path, body.as_bytes())?;
        }
        RcShell::Zsh => {
            let directory = shell_quote(&script_directory(script_path));
            if zsh_fpath_present(&existing, script_path, environment) {
                return Ok(Some(rc_path));
            }
            // Prepended so `fpath` is set before any `compinit` call.
            let body =
                format!("# {PROGRAM_NAME} completions\nfpath=({directory} $fpath)\n{existing}");
            atomic_replace(&write_path, body.as_bytes())?;
        }
    }

    Ok(Some(rc_path))
}

/// Whether the bash rc already sources this script, in any form an install or a
/// hand-written line may have used. Matching only the exact loader this code
/// writes would add a duplicate to a file configured by hand or by another
/// install.
fn bash_loader_present(existing: &str, script_path: &Path) -> bool {
    let quoted = shell_quote(&script_path.display().to_string());
    existing.lines().any(|line| {
        let line = line.trim();
        !line.starts_with('#')
            && line.contains(&quoted)
            && (line.contains(". ") || line.contains("source "))
    })
}

/// Whether the zsh rc already puts this completions directory on `$fpath`,
/// matching the absolute path or a `~/`-relative spelling.
fn zsh_fpath_present(existing: &str, script_path: &Path, environment: &InstallEnvironment) -> bool {
    let directory = script_directory(script_path);
    let quoted = shell_quote(&directory);
    let home_relative = home_directory(environment).ok().and_then(|home| {
        Path::new(&directory)
            .strip_prefix(home)
            .ok()
            .map(|rest| format!("~/{}", rest.display()))
    });
    existing.lines().any(|line| {
        let line = line.trim();
        !line.starts_with('#')
            && line.contains("fpath=")
            && (line.contains(&quoted)
                || home_relative
                    .as_deref()
                    .is_some_and(|relative| line.contains(relative)))
    })
}

/// Atomically replace `path` with `bytes`: write a sibling temporary file, copy
/// the target's permissions, fsync, then rename over the target.
///
/// A truncating in-place rewrite loses the original contents if the write is
/// interrupted (a full disk, an I/O error, or a killed process), which for an
/// rc file means the user's shell configuration is gone. The rename publishes
/// the whole new file or leaves the old one in place.
fn atomic_replace(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    use std::io::Write;

    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = path
        .file_name()
        .ok_or_else(|| anyhow::anyhow!("{} has no file name", path.display()))?;
    let temp_path = parent.join(format!(
        ".{}.aiperf-tmp-{}",
        file_name.to_string_lossy(),
        std::process::id()
    ));

    let replaced = (|| -> anyhow::Result<()> {
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
        }
        let mut file = options
            .open(&temp_path)
            .map_err(|error| anyhow::anyhow!("creating {}: {error}", temp_path.display()))?;

        // Carry the target's mode across; a fresh file would otherwise land at
        // the umask default regardless of what the user had.
        #[cfg(unix)]
        if let Ok(metadata) = std::fs::metadata(path) {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(
                &temp_path,
                std::fs::Permissions::from_mode(metadata.permissions().mode()),
            )
            .map_err(|error| {
                anyhow::anyhow!("setting permissions on {}: {error}", temp_path.display())
            })?;
        }

        file.write_all(bytes)
            .and_then(|()| file.sync_all())
            .map_err(|error| anyhow::anyhow!("writing {}: {error}", temp_path.display()))?;
        drop(file);
        std::fs::rename(&temp_path, path)
            .map_err(|error| anyhow::anyhow!("replacing {}: {error}", path.display()))
    })();

    if replaced.is_err() {
        let _ = std::fs::remove_file(&temp_path);
    }
    replaced
}

/// Resolve an existing rc file the way the oracle's `Path.resolve()` does, so
/// a dotfiles symlink is edited at its target. A missing file stays as given.
fn resolve_existing(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// Read an existing rc file, bounded and without following a symlink leaf.
///
/// The file must be valid UTF-8: a rewrite (zsh prepends) would otherwise
/// replace every undecodable byte with U+FFFD and silently corrupt the user's
/// rc file. The oracle's `read_text()` raises on the same input before it
/// writes anything, so this fails closed the same way.
fn read_rc_file(path: &Path) -> anyhow::Result<String> {
    use aiperf_core::fsio::artifact_file::{BoundedReadError, read_no_follow_bounded};

    match read_no_follow_bounded(path, RC_FILE_LIMIT) {
        Ok(bytes) => String::from_utf8(bytes).map_err(|_| {
            anyhow::anyhow!(
                "{} is not valid UTF-8; refusing to rewrite it",
                path.display()
            )
        }),
        Err(BoundedReadError::Open(error)) if error.kind() == std::io::ErrorKind::NotFound => {
            Ok(String::new())
        }
        Err(error) => Err(anyhow::anyhow!("reading {}: {error}", path.display())),
    }
}

/// Print the install confirmation and the shell's follow-up guidance.
fn report(
    shell: Shell,
    installed: &Installed,
    environment: &InstallEnvironment,
) -> anyhow::Result<()> {
    let mut text = format!(
        "✓ Completion script installed to {}\n",
        display_safe(&installed.script_path)
    );
    match shell {
        Shell::Zsh => {
            if omz_completions_dir(environment).is_some() {
                text.push_str(
                    "✓ Detected oh-my-zsh: completions directory is already in $fpath.\n\
                     \nRestart your shell or run: exec zsh\n",
                );
            } else {
                let directory = aiperf_core::fsio::text::terminal_safe(&script_directory(
                    &installed.script_path,
                ));
                let zshrc = installed
                    .rc_path
                    .as_deref()
                    .map(display_safe)
                    .unwrap_or_default();
                text.push_str(&format!(
                    "✓ Added {directory} to fpath in {zshrc}\n\
                     \nNote: Ensure compinit is configured in your .zshrc (most zsh setups \
                     already have this).\nRestart your shell or run: exec zsh\n"
                ));
            }
        }
        Shell::Bash => {
            let bashrc = installed
                .rc_path
                .as_deref()
                .map(display_safe)
                .unwrap_or_default();
            text.push_str(&format!(
                "✓ Added completion loader to {bashrc}\n\
                 \nRestart your shell or run: source ~/.bashrc\n"
            ));
        }
        Shell::Fish => text.push_str(
            "\nCompletions are automatically loaded in fish.\n\
             Restart your shell or run: source ~/.config/fish/config.fish\n",
        ),
    }
    output::emit(&text)?;
    Ok(())
}

/// Render a path for a terminal: control and bidi characters escaped.
fn display_safe(path: &Path) -> String {
    aiperf_core::fsio::text::terminal_safe(&path.display().to_string())
}

/// The clap command tree shell completions are generated from. Commands
/// with a real clap parser (`profile`, `eval`, `playback`, `graph`, `cache`)
/// attach their full option surface so subcommand flags complete;
/// Kubernetes layers its overrides onto the profile surface;
/// `kube` completes every public leaf including `results list-runs`; the
/// remaining hand-parsed namespaces complete their leaf names.
fn completion_root_command() -> clap::Command {
    // Keep the bare package version here: generated completion scripts must
    // stay identical across commits, so the baked-in git revision is not
    // part of this tree.
    let mut root = clap::Command::new(PROGRAM_NAME)
        .version(env!("CARGO_PKG_VERSION"))
        .about("AIPerf inference benchmarking CLI")
        .disable_help_subcommand(true)
        .arg(
            clap::Arg::new("install-completion")
                .long("install-completion")
                .action(clap::ArgAction::SetTrue)
                .help("Install shell completion for bash, zsh, or fish"),
        )
        .arg(
            clap::Arg::new("shell")
                .long("shell")
                .value_name("SHELL")
                .value_parser(["bash", "zsh", "fish"])
                .help("Shell to install completion for (auto-detected when omitted)"),
        )
        .arg(
            clap::Arg::new("output")
                .long("output")
                .short('o')
                .value_name("PATH")
                .help(
                    "Output path for the completion script; a relative path is resolved to an \
                     absolute one",
                ),
        );
    for row in crate::dispatch::command_rows() {
        // `clap_complete` 4.6 collects subcommands without filtering
        // `is_hide_set()` (`clap_complete::aot::generator::utils::subcommands`,
        // and the bash/fish/zsh generators iterate `get_subcommands()` directly),
        // so marking an internal role `.hide(true)` still emitted it into every
        // generated script's top-level candidate list. Omit hidden rows from the
        // tree instead: they stay routable through `dispatch::run` but unlisted,
        // which is what the top-level help listing already does
        // (`dispatch::visible_rows`).
        if row.hidden {
            continue;
        }
        let sub = match row.name {
            "profile" => crate::profile::completion_command(),
            #[cfg(feature = "kube")]
            "kube" => Some(crate::kube::completion_command().about(row.about)),
            #[cfg(feature = "eval")]
            "eval" => Some(crate::eval::cli_command().about(row.about)),
            "playback" => Some(crate::playback::cli_command().about(row.about)),
            "graph" => Some(crate::graph::cli_command().about(row.about)),
            "cache" => Some(crate::cache::cli_command().about(row.about)),
            "config" => Some(nested_completion_command(
                "config",
                &["init", "validate", "expand"],
            )),
            "metrics" => Some(nested_completion_command("metrics", &["list", "describe"])),
            "plugins" => Some(nested_completion_command("plugins", &["list"])),
            #[cfg(feature = "distributed")]
            "slurm" => Some(slurm_completion_command()),
            _ => None,
        }
        .unwrap_or_else(|| {
            clap::Command::new(row.name)
                .about(row.about)
                .disable_help_subcommand(true)
        });
        root = root.subcommand(sub);
    }
    root
}

/// A name-only namespace command completing its hand-parsed leaf names.
fn nested_completion_command(name: &'static str, leaves: &[&'static str]) -> clap::Command {
    let mut command = clap::Command::new(name).disable_help_subcommand(true);
    for leaf in leaves {
        command = command.subcommand(clap::Command::new(*leaf));
    }
    command
}

/// The slurm completion tree: `run` wherever the feature is on, plus the
/// unix-only `generate` leaf.
#[cfg(feature = "distributed")]
fn slurm_completion_command() -> clap::Command {
    let command = clap::Command::new("slurm")
        .disable_help_subcommand(true)
        .subcommand(clap::Command::new("run"));
    // Shadowing instead of `mut`: the `generate` leaf is unix-only, so a
    // mutable binding is unused on Windows (`-D unused_mut` under the
    // warnings-denied CI build).
    #[cfg(unix)]
    let command = command.subcommand(crate::slurm::generate::cli_command());
    command
}

#[cfg(test)]
mod tests {
    use super::*;

    fn environment(home: &Path) -> InstallEnvironment {
        InstallEnvironment {
            home: Some(home.to_path_buf()),
            zsh_custom: None,
            zsh: None,
            shell: None,
            parent_shell: None,
            zsh_version: false,
            bash_version: false,
            fish_version: false,
        }
    }

    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    #[test]
    fn shell_values_are_restricted_to_the_documented_three() {
        // `clap_complete::Shell` also accepts elvish and powershell; the
        // documented surface is bash, zsh, and fish.
        for shell in ["elvish", "powershell", "tcsh", "BASH", ""] {
            let error = parse_shell(shell).expect_err("undocumented shell must be rejected");
            assert!(
                output::is_usage_error(&error),
                "`{shell}` must be a usage error"
            );
            assert!(
                error.to_string().contains("bash, zsh, and fish"),
                "`{shell}` rejection must name the documented shells: {error}"
            );
        }
        for (name, shell) in [
            ("bash", Shell::Bash),
            ("zsh", Shell::Zsh),
            ("fish", Shell::Fish),
        ] {
            assert_eq!(parse_shell(name).expect("documented shell"), shell);
        }
    }

    #[test]
    fn install_arguments_accept_both_spellings_and_reject_strays() {
        let Parsed::Install(request) =
            parse_argv(&args(&["--shell", "zsh", "-o", "/tmp/out"])).expect("parsed")
        else {
            panic!("expected an install request");
        };
        assert_eq!(request.shell, Some(Shell::Zsh));
        assert_eq!(request.output.as_deref(), Some(Path::new("/tmp/out")));

        let Parsed::Install(request) =
            parse_argv(&args(&["--shell=bash", "--output=/tmp/other"])).expect("parsed")
        else {
            panic!("expected an install request");
        };
        assert_eq!(request.shell, Some(Shell::Bash));
        assert_eq!(request.output.as_deref(), Some(Path::new("/tmp/other")));

        assert!(parse_argv(&args(&["tcsh"])).is_err());
        assert!(parse_argv(&args(&["--shell"])).is_err());
        assert!(parse_argv(&args(&["-o"])).is_err());
    }

    #[test]
    fn detection_prefers_the_shell_version_variables_then_the_shell_path() {
        let home = Path::new("/home/tester");
        let mut detected = environment(home);
        detected.shell = Some(OsString::from("/usr/bin/fish"));
        assert_eq!(detect_shell(&detected), Some(Shell::Fish));

        detected.bash_version = true;
        assert_eq!(detect_shell(&detected), Some(Shell::Bash));

        detected.zsh_version = true;
        assert_eq!(detect_shell(&detected), Some(Shell::Zsh));

        let mut unknown = environment(home);
        unknown.shell = Some(OsString::from("/usr/bin/tcsh"));
        assert_eq!(detect_shell(&unknown), None);
    }

    #[test]
    fn default_paths_follow_the_shell_layout() {
        let home = Path::new("/home/tester");
        let detected = environment(home);
        assert_eq!(
            default_completion_path(Shell::Bash, &detected).expect("bash path"),
            home.join(".local/share/bash-completion/completions/aiperf")
        );
        assert_eq!(
            default_completion_path(Shell::Zsh, &detected).expect("zsh path"),
            home.join(".zsh/completions/_cyclopts_aiperf")
        );
        assert_eq!(
            default_completion_path(Shell::Fish, &detected).expect("fish path"),
            home.join(".config/fish/completions/aiperf.fish")
        );
    }

    #[test]
    fn bash_rc_loader_is_added_once_and_keeps_existing_content() {
        let directory = tempfile::tempdir().expect("tempdir");
        let home = directory.path();
        let environment = environment(home);
        let script = home.join(".local/share/bash-completion/completions/aiperf");
        std::fs::write(home.join(".bashrc"), "export PATH=/bin").expect("seed rc");

        let rc = add_to_rc_file(&script, RcShell::Bash, &environment)
            .expect("first install")
            .expect("bash edits its rc file");
        let first = std::fs::read_to_string(&rc).expect("rc");
        assert!(first.starts_with("export PATH=/bin\n"), "{first}");
        assert!(first.contains("# Load aiperf completion"), "{first}");
        assert!(
            first.contains(&format!("[ -f '{0}' ] && . '{0}'", script.display())),
            "{first}"
        );

        add_to_rc_file(&script, RcShell::Bash, &environment).expect("second install");
        assert_eq!(std::fs::read_to_string(&rc).expect("rc"), first);
    }

    #[test]
    fn zsh_rc_fpath_entry_is_prepended_once() {
        let directory = tempfile::tempdir().expect("tempdir");
        let home = directory.path();
        let environment = environment(home);
        let script = home.join(".zsh/completions/_cyclopts_aiperf");
        std::fs::write(home.join(".zshrc"), "autoload -Uz compinit\n").expect("seed rc");

        let rc = add_to_rc_file(&script, RcShell::Zsh, &environment)
            .expect("first install")
            .expect("zsh edits its rc file");
        let first = std::fs::read_to_string(&rc).expect("rc");
        assert!(
            first.starts_with(&format!(
                "# aiperf completions\nfpath=('{}' $fpath)\n",
                home.join(".zsh/completions").display()
            )),
            "{first}"
        );
        assert!(first.ends_with("autoload -Uz compinit\n"), "{first}");

        add_to_rc_file(&script, RcShell::Zsh, &environment).expect("second install");
        assert_eq!(std::fs::read_to_string(&rc).expect("rc"), first);
    }

    #[test]
    fn a_hand_written_home_relative_fpath_entry_is_recognised() {
        let directory = tempfile::tempdir().expect("tempdir");
        let home = directory.path();
        let environment = environment(home);
        let script = home.join(".zsh/completions/_cyclopts_aiperf");
        let seeded = "fpath=(~/.zsh/completions $fpath)\nautoload -Uz compinit\n";
        std::fs::write(home.join(".zshrc"), seeded).expect("seed rc");

        let rc = add_to_rc_file(&script, RcShell::Zsh, &environment)
            .expect("install")
            .expect("zsh edits its rc file");
        assert_eq!(
            std::fs::read_to_string(&rc).expect("rc"),
            seeded,
            "an equivalent fpath entry must not be duplicated"
        );
    }

    #[test]
    fn an_older_bash_source_line_is_recognised() {
        let directory = tempfile::tempdir().expect("tempdir");
        let home = directory.path();
        let environment = environment(home);
        let script = home.join(".local/share/bash-completion/completions/aiperf");
        let seeded = format!("source '{}'\n", script.display());
        std::fs::write(home.join(".bashrc"), &seeded).expect("seed rc");

        let rc = add_to_rc_file(&script, RcShell::Bash, &environment)
            .expect("install")
            .expect("bash edits its rc file");
        assert_eq!(
            std::fs::read_to_string(&rc).expect("rc"),
            seeded,
            "an equivalent loader must not be duplicated"
        );
    }

    #[test]
    fn a_missing_home_names_the_rc_file_not_the_output_flag() {
        // `-o` chooses the script path, but the bash/zsh loader is written to
        // `$HOME/.bashrc`/`.zshrc`, so with no home the install cannot proceed
        // and the advice must not be "pass `-o`" — the caller may already have.
        let directory = tempfile::tempdir().unwrap();
        let script = directory.path().join("completion");
        let mut environment = environment(directory.path());
        environment.home = None;
        let fish_error = install(Shell::Fish, None, &environment)
            .err()
            .expect("fish also requires a home for its default path");
        assert!(fish_error.to_string().contains("pass `-o/--output`"));
        for shell in [Shell::Bash, Shell::Zsh] {
            let error = install(shell, Some(&script), &environment)
                .err()
                .expect("no home means no rc file to edit");
            let message = error.to_string();
            assert!(
                message.contains("rc file") && message.contains("HOME"),
                "the refusal must name the rc file and `HOME`: {message}"
            );
            assert!(
                !message.contains("pass `-o/--output`"),
                "the refusal must not repeat advice the caller already followed: {message}"
            );
            assert!(!message.contains("install for fish"), "{message}");
            assert!(!script.exists());
        }
    }

    #[test]
    fn a_refused_rc_file_leaves_no_completion_script() {
        let directory = tempfile::tempdir().expect("tempdir");
        let home = directory.path();
        let environment = environment(home);
        std::fs::write(home.join(".zshrc"), [0xff, 0xfe]).expect("seed rc");

        let error = install(Shell::Zsh, None, &environment)
            .err()
            .expect("a non-UTF-8 rc file is refused");
        assert!(format!("{error}").contains("not valid UTF-8"), "{error}");
        assert!(
            !default_completion_path(Shell::Zsh, &environment)
                .expect("default path")
                .exists(),
            "the script must not be installed when the rc file is refused"
        );
    }

    #[test]
    fn hidden_internal_roles_are_not_offered_by_completion() {
        // `clap_complete` 4.6 collects subcommands without filtering
        // `is_hide_set()` (`clap_complete::aot::generator::utils::subcommands`,
        // and the bash/fish/zsh generators iterate `get_subcommands()` directly),
        // so `.hide(true)` alone still emitted the internal distributed roles into
        // every generated script. They stay routable through `dispatch::run` but
        // must not be listed, matching the top-level help listing
        // (`dispatch::visible_rows`).
        const HIDDEN: [&str; 2] = ["controller", "worker-group"];

        let root = completion_root_command();
        let offered: Vec<&str> = root
            .get_subcommands()
            .map(clap::Command::get_name)
            .collect();
        for name in HIDDEN {
            assert!(
                !offered.contains(&name),
                "hidden internal role `{name}` leaked into the completion tree: {offered:?}"
            );
        }
        for visible in ["profile", "metrics", "plugins", "config"] {
            assert!(
                offered.contains(&visible),
                "`{visible}` missing from the completion tree: {offered:?}"
            );
        }

        // The bash script is the user-visible end-to-end witness: these function
        // names are generated only from the subcommand tree, so no visible
        // command's help text can produce them.
        let script = String::from_utf8(completion_script(Shell::Bash)).expect("utf-8 script");
        for leaked in [
            "aiperf__subcmd__controller",
            "aiperf__subcmd__worker__subcmd__group",
        ] {
            assert!(
                !script.contains(leaked),
                "hidden internal role `{leaked}` leaked into the bash completion script"
            );
        }
        for visible in ["aiperf__subcmd__profile", "aiperf__subcmd__metrics"] {
            assert!(script.contains(visible), "`{visible}` missing:\n{script}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn an_rc_rewrite_preserves_the_mode_and_leaves_no_temporary_file() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().expect("tempdir");
        let home = directory.path();
        let environment = environment(home);
        let script = home.join(".zsh/completions/_cyclopts_aiperf");
        let rc_path = home.join(".zshrc");
        std::fs::write(&rc_path, "autoload -Uz compinit\n").expect("seed rc");
        std::fs::set_permissions(&rc_path, std::fs::Permissions::from_mode(0o600))
            .expect("chmod rc");

        add_to_rc_file(&script, RcShell::Zsh, &environment).expect("install");

        let mode = std::fs::metadata(&rc_path)
            .expect("rc metadata")
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o600, "the rewrite keeps the user's mode");
        let leftovers: Vec<_> = std::fs::read_dir(home)
            .expect("read home")
            .filter_map(Result::ok)
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains("aiperf-tmp"))
            .collect();
        assert!(
            leftovers.is_empty(),
            "no temporary file is left behind: {leftovers:?}"
        );
    }

    #[test]
    fn fish_needs_no_rc_file() {
        let directory = tempfile::tempdir().expect("tempdir");
        let environment = environment(directory.path());
        let installed = install(Shell::Fish, None, &environment).expect("install");
        assert!(installed.rc_path.is_none());
        assert_eq!(
            installed.script_path,
            directory
                .path()
                .join(".config/fish/completions/aiperf.fish")
        );
        assert!(installed.script_path.is_file());
    }

    #[test]
    fn an_explicit_output_path_skips_the_shell_default() {
        let directory = tempfile::tempdir().expect("tempdir");
        let environment = environment(directory.path());
        let requested = directory.path().join("nested/aiperf.bash");
        let installed = install(Shell::Bash, Some(&requested), &environment).expect("install");
        assert_eq!(installed.script_path, requested);
        assert!(requested.is_file());
        let script = std::fs::read_to_string(&requested).expect("script");
        assert!(script.contains("install-completion"), "{script}");
    }

    #[test]
    fn a_relative_output_path_is_resolved_before_the_rc_loader_is_written() {
        // Deliberate divergence from the pinned oracle (cyclopts 4.23.2, which
        // keeps the caller's spelling; only 5.x resolves it): the path is made
        // absolute before the script is written and before `add_to_rc_file`
        // builds the loader. A relative `-o rel.bash` must therefore
        // land an absolute `[ -f '/abs/cwd/rel.bash' ]` line in `~/.bashrc`,
        // not `[ -f 'rel.bash' ]`, which resolves against a new shell's cwd and
        // silently never loads the completion.
        let cwd = std::env::current_dir().expect("cwd");
        let scratch = tempfile::Builder::new()
            .prefix("aiperf-rel-")
            .tempdir_in(&cwd)
            .expect("tempdir under the cwd");
        let home = tempfile::tempdir().expect("home");
        let environment = environment(home.path());
        let name = scratch
            .path()
            .file_name()
            .expect("tempdir name")
            .to_string_lossy()
            .into_owned();
        let relative = PathBuf::from(&name).join("rel.bash");

        let installed = install(Shell::Bash, Some(&relative), &environment).expect("install");
        assert!(
            installed.script_path.is_absolute(),
            "a relative -o must resolve to an absolute install path: {}",
            installed.script_path.display()
        );
        assert_eq!(installed.script_path, cwd.join(&relative));
        assert!(installed.script_path.is_file());

        let rc = std::fs::read_to_string(home.path().join(".bashrc")).expect("bashrc");
        let quoted = shell_quote(&cwd.join(&relative).display().to_string());
        assert!(
            rc.contains(&format!("[ -f {quoted} ] && . {quoted}")),
            "the bash loader must name the independently expected absolute path: {rc}"
        );
        let relative_quoted = shell_quote(&relative.display().to_string());
        assert!(
            !rc.contains(&relative_quoted),
            "the bash loader must not keep the caller's relative spelling: {rc}"
        );

        // The zsh loader puts the script's *directory* on `fpath`; a relative
        // path would add `.` (the shell's cwd) instead.
        install(Shell::Zsh, Some(&relative), &environment).expect("install");
        let rc = std::fs::read_to_string(home.path().join(".zshrc")).expect("zshrc");
        let directory = shell_quote(&cwd.join(&name).display().to_string());
        assert!(
            rc.contains(&format!("fpath=({directory} $fpath)")),
            "the zsh fpath entry must name the absolute directory {directory}: {rc}"
        );
        assert!(
            !rc.contains(&format!("fpath=('{name}' $fpath)")),
            "the zsh fpath entry must not keep the relative directory: {rc}"
        );
    }

    #[test]
    fn the_zsh_script_defines_the_installed_function_name() {
        // zsh autoloads an fpath file under its basename, so the generated
        // function must be `_cyclopts_aiperf` for the first completion attempt
        // in a session to work; `clap_complete` names it `_aiperf`.
        let directory = tempfile::tempdir().expect("tempdir");
        let environment = environment(directory.path());
        let installed = install(Shell::Zsh, None, &environment).expect("install");
        let script = std::fs::read_to_string(&installed.script_path).expect("script");
        assert!(script.contains("_cyclopts_aiperf() {"), "{script}");
        assert!(
            script.contains("compdef _cyclopts_aiperf aiperf"),
            "{script}"
        );
        assert!(
            !script
                .lines()
                .any(|line| line.trim_start().starts_with("_aiperf(")),
            "the bare `_aiperf` function must not remain:\n{script}"
        );
    }

    #[test]
    fn a_non_utf8_rc_file_is_refused_and_left_untouched() {
        let directory = tempfile::tempdir().expect("tempdir");
        let home = directory.path();
        let environment = environment(home);
        let script = home.join(".local/share/bash-completion/completions/aiperf");
        let original = [0xff_u8, 0xfe, b'\n'];
        std::fs::write(home.join(".bashrc"), original).expect("seed rc");

        let error = add_to_rc_file(&script, RcShell::Bash, &environment)
            .expect_err("a non-UTF-8 rc file must be refused");
        assert!(error.to_string().contains("not valid UTF-8"), "{error}");
        assert_eq!(
            std::fs::read(home.join(".bashrc")).expect("rc"),
            original,
            "the refused rc file must be byte-identical"
        );
    }

    #[test]
    fn oh_my_zsh_installs_into_its_completions_dir_and_skips_the_rc_file() {
        let directory = tempfile::tempdir().expect("tempdir");
        let home = directory.path();
        let custom = home.join("oh-my-zsh/custom");
        std::fs::create_dir_all(&custom).expect("custom dir");
        let mut environment = environment(home);
        environment.zsh_custom = Some(custom.clone());
        // oh-my-zsh resolves the install path without a home directory, and
        // needs no rc edit, so an unset HOME must not fail the install.
        environment.home = None;
        std::fs::write(home.join(".zshrc"), "autoload -Uz compinit\n").expect("seed rc");

        let installed = install(Shell::Zsh, None, &environment).expect("install");
        assert_eq!(
            installed.script_path,
            custom.join("completions/_cyclopts_aiperf")
        );
        assert!(installed.script_path.is_file());
        assert!(
            installed.rc_path.is_none(),
            "oh-my-zsh needs no rc edit, even with HOME unresolved"
        );
        assert_eq!(
            std::fs::read_to_string(home.join(".zshrc")).expect("rc"),
            "autoload -Uz compinit\n",
            "oh-my-zsh already has the directory on $fpath"
        );
    }

    #[test]
    fn a_repeated_scalar_option_is_a_usage_error() {
        // The oracle rejects a repeated scalar keyword rather than letting the
        // last one win.
        for argv in [
            &["--shell", "bash", "--shell", "zsh"][..],
            &["--shell=bash", "--shell=zsh"][..],
            &["-o", "/tmp/a", "--output", "/tmp/b"][..],
            &["--output=/tmp/a", "-o/tmp/b"][..],
        ] {
            let error = parse_argv(&args(argv)).expect_err("a repeated scalar must be rejected");
            assert!(
                output::is_usage_error(&error),
                "`{}` must be a usage error: {error}",
                argv.join(" ")
            );
        }
    }

    #[test]
    fn a_bare_output_filename_has_the_dot_parent() {
        // `Path::new("x").parent()` is `Some("")`; the oracle's
        // `str(Path("x").parent)` is `.`, and that is what the rc line and the
        // confirmation must carry.
        assert_eq!(script_directory(Path::new("_cyclopts_aiperf")), ".");
        assert_eq!(
            script_directory(Path::new("/home/u/.zsh/completions/_cyclopts_aiperf")),
            "/home/u/.zsh/completions"
        );
    }

    #[test]
    fn shell_quoting_keeps_a_path_inert() {
        assert_eq!(shell_quote("/plain/path"), "'/plain/path'");
        assert_eq!(shell_quote("/home/a b/x"), "'/home/a b/x'");
        assert_eq!(
            shell_quote("/home/$(touch pwned)/x"),
            "'/home/$(touch pwned)/x'"
        );
        assert_eq!(shell_quote("/home/o'brien/x"), "'/home/o'\\''brien/x'");
    }

    #[test]
    fn a_path_with_metacharacters_is_written_as_one_inert_shell_word() {
        let directory = tempfile::tempdir().expect("tempdir");
        let home = directory
            .path()
            .join("home with $(touch pwned) and 'quote'");
        std::fs::create_dir_all(&home).expect("home");
        let environment = environment(&home);
        let script = home.join(".zsh/completions/_cyclopts_aiperf");
        std::fs::write(home.join(".zshrc"), "").expect("seed rc");

        let rc = add_to_rc_file(&script, RcShell::Zsh, &environment)
            .expect("install")
            .expect("zsh edits its rc file");
        let written = std::fs::read_to_string(&rc).expect("rc");
        let completions = home.join(".zsh/completions");
        assert!(
            written.contains(&format!(
                "fpath=({} $fpath)",
                shell_quote(&completions.display().to_string())
            )),
            "{written}"
        );
        assert!(
            !written.contains("$(touch pwned) $fpath"),
            "the directory must never be interpolated unquoted:\n{written}"
        );
        // The idempotence check must compare the quoted entry it wrote, or a
        // second install prepends another block.
        add_to_rc_file(&script, RcShell::Zsh, &environment).expect("second install");
        assert_eq!(
            std::fs::read_to_string(&rc).expect("rc"),
            written,
            "a second zsh install must not duplicate the fpath entry"
        );

        let bash_script = home.join(".local/share/bash-completion/completions/aiperf");
        let bash_rc = add_to_rc_file(&bash_script, RcShell::Bash, &environment)
            .expect("install")
            .expect("bash edits its rc file");
        let written = std::fs::read_to_string(&bash_rc).expect("rc");
        assert!(
            written.contains(&format!(
                "[ -f {0} ] && . {0}",
                shell_quote(&bash_script.display().to_string())
            )),
            "{written}"
        );
        add_to_rc_file(&bash_script, RcShell::Bash, &environment).expect("second install");
        assert_eq!(
            std::fs::read_to_string(&bash_rc).expect("rc"),
            written,
            "a second bash install must not duplicate the loader"
        );
    }

    #[test]
    fn the_attached_short_output_form_is_accepted() {
        let Parsed::Install(request) = parse_argv(&args(&["-o/tmp/attached"])).expect("parsed")
        else {
            panic!("expected an install request");
        };
        assert_eq!(request.output.as_deref(), Some(Path::new("/tmp/attached")));

        let Parsed::Install(request) = parse_argv(&args(&["-o=/tmp/equals"])).expect("parsed")
        else {
            panic!("expected an install request");
        };
        assert_eq!(request.output.as_deref(), Some(Path::new("/tmp/equals")));
    }
}
