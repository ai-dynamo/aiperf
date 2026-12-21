// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Top-level command routing.

#[cfg(feature = "eval")]
use crate::eval;
#[cfg(feature = "kube")]
use crate::kube;
#[cfg(feature = "distributed")]
use crate::slurm;
use crate::tools::{synthesize, validate};
use crate::{
    analyze_trace, cache, chat, compare, completion, config, delegate, distributed_role, graph,
    metrics_list, playback, plugins, profile, speed_bench,
};

/// The refusal for a command, flag or role whose product feature this build
/// omits. The name stays routable and listed, so a lean build never reports a
/// shipped command as unknown or silently drops it from help.
#[cfg(any(
    not(feature = "eval"),
    not(feature = "kube"),
    not(feature = "eval-kubernetes"),
    not(feature = "distributed")
))]
pub(crate) fn unavailable_in_this_build(name: &str, feature: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "'{name}' is not available in this build (built without the `{feature}` feature)"
    )
}

/// Refuse a private `--kube-*` in-cluster role flag in a build without
/// `kube`, before logging or public command parsing would treat it as an
/// unknown root option. `None` for every other argv.
#[cfg(not(feature = "kube"))]
pub fn refuse_unavailable_kube_role(argv: &[String]) -> Option<anyhow::Error> {
    argv.first()
        .filter(|flag| flag.starts_with("--kube-"))
        .map(|_| unavailable_in_this_build("kube", "kube"))
}

/// One row of the top-level command table: the routed command name, its
/// one-line help description, and whether it stays hidden from the top-level
/// help listing. Internal distributed roles stay routable but unlisted.
pub(crate) struct CommandRow {
    pub(crate) name: &'static str,
    pub(crate) about: &'static str,
    pub(crate) hidden: bool,
}

/// The top-level command table, shared by help, completions, and docs.
pub(crate) fn command_rows() -> &'static [CommandRow] {
    COMMAND_ROWS
}

const fn row(name: &'static str, about: &'static str) -> CommandRow {
    CommandRow {
        name,
        about,
        hidden: false,
    }
}

const fn hidden_row(name: &'static str, about: &'static str) -> CommandRow {
    CommandRow {
        name,
        about,
        hidden: true,
    }
}

// Public commands are owned by this binary. Hidden execution modes are
// intercepted in `main.rs` before this router sees them.
const COMMAND_ROWS: &[CommandRow] = &[
    row("profile", "Profile an inference endpoint (benchmark run)"),
    row("config", "Author, validate, and expand Config-v2 files"),
    row("cache", "Manage prepared-input cache archives"),
    row("graph", "Validate, explain, and visualize workload graphs"),
    row("kube", "Run and manage benchmarks on Kubernetes"),
    row("eval", "Run Harbor-compatible agentic evaluations"),
    row("playback", "Inspect and render playback bundles"),
    #[cfg(feature = "distributed")]
    row("slurm", "Generate and dispatch SLURM benchmark allocations"),
    row("analyze-trace", "Analyze a recorded request trace"),
    row("compare", "Compare two benchmark result files"),
    row("chat", "Chat with an OpenAI-compatible endpoint"),
    row("validate", "Validate a trace input file"),
    row(
        "speed-bench-report",
        "Build a SPEED-Bench report from run directories",
    ),
    row("synthesize", "Synthesize an agentic session dataset"),
    row("metrics", "List and describe metric definitions"),
    row("plugins", "List registered plugins"),
    row(
        "analyze",
        "Analyze exported benchmark records (Python utility)",
    ),
    row("plot", "Plot exported benchmark records (Python utility)"),
    hidden_row(
        "controller",
        "Run the distributed controller role (internal)",
    ),
    hidden_row(
        "worker-group",
        "Run one distributed worker group role (internal)",
    ),
];

fn visible_rows() -> impl Iterator<Item = &'static CommandRow> {
    COMMAND_ROWS.iter().filter(|row| !row.hidden)
}

/// The top-level command listing shared by `--help` and the unknown-command
/// diagnostic.
fn command_listing() -> String {
    let width = visible_rows().map(|row| row.name.len()).max().unwrap_or(0);
    let mut listing = String::from("Commands:\n");
    for row in visible_rows() {
        listing.push_str(&format!("  {:<width$}  {}\n", row.name, row.about));
    }
    listing
}

/// The version string for `--version` and the help banner: the package
/// version plus the git revision (and `-dirty` marker) baked in by
/// `build.rs`. Outside a git checkout the build script records an empty
/// revision and this falls back to the bare package version.
fn version_string() -> String {
    format_version(
        env!("CARGO_PKG_VERSION"),
        env!("AIPERF_GIT_SHA"),
        env!("AIPERF_GIT_DIRTY") == "1",
    )
}

/// Compose the reported version line from its three build inputs, so every
/// branch of the contract (no revision, clean revision, dirty revision) is
/// reachable in a unit test rather than only through the build environment.
fn format_version(package: &str, revision: &str, is_dirty: bool) -> String {
    if revision.is_empty() {
        return package.to_owned();
    }
    if is_dirty {
        format!("{package} ({revision}-dirty)")
    } else {
        format!("{package} ({revision})")
    }
}

/// Whether `token` is a root version flag. `-V` is the documented native
/// alias for the oracle's `--version` (`docs/cli-options.md`).
fn is_version_flag(token: &str) -> bool {
    matches!(token, "-V" | "--version")
}

/// Whether `token` is a root help flag.
fn is_help_flag(token: &str) -> bool {
    matches!(token, "-h" | "--help")
}

/// The argv the router should see, after the root special-flag precedence.
///
/// Help wins over version in the oracle. cyclopts checks for a help flag first
/// and, when one appears anywhere, removes every help and version flag before
/// dispatching — "When help is requested, it takes priority over version"
/// (`cyclopts/core.py`; the version `elif` follows later in that file).
/// The two scans differ on the end-of-options delimiter: help is only
/// recognized ahead of the first `--` (`cyclopts/core.py`), while the
/// version scan is delimiter-blind. Measured on the pinned oracle,
/// `aiperf --version --help`, `aiperf --help --version`, `aiperf -h --version`,
/// and `aiperf profile --version --help` all print help, but
/// `aiperf profile -- --version --help` and `aiperf -- --help --version` print
/// the version. So a help flag ahead of the delimiter drops every version token
/// and leaves the help flag for the command that owns it; otherwise argv is
/// returned unchanged.
pub fn route_argv(argv: &[String]) -> Vec<String> {
    let help_requested = argv
        .iter()
        .take_while(|token| token.as_str() != "--")
        .any(|token| is_help_flag(token));
    if help_requested {
        argv.iter()
            .filter(|token| !is_version_flag(token))
            .cloned()
            .collect()
    } else {
        argv.to_vec()
    }
}

/// Whether argv asks for the version.
///
/// The oracle's cyclopts root app intercepts its version flag **anywhere** in
/// the token stream, not only as the first token (`cyclopts/core.py`
/// at the pinned `cyclopts>=4,<5`), so `aiperf profile --version`,
/// `aiperf extra --version`, and even `aiperf profile -- --version` all print
/// the version and exit 0. Callers pass the argv `route_argv` returned, so a
/// help flag ahead of the first `--` has already suppressed the version answer.
pub fn is_version_requested(argv: &[String]) -> bool {
    argv.iter().any(|token| is_version_flag(token))
}

/// Print the version string on stdout and return the success exit code.
pub fn print_version() -> anyhow::Result<i32> {
    aiperf_core::terminal::output::emit(&format!("{}\n", version_string()))?;
    Ok(0)
}

fn print_help() -> anyhow::Result<i32> {
    aiperf_core::terminal::output::emit(&format!(
        "AIPerf {}\n\nUsage: aiperf <COMMAND> [ARGS...]\n\n{}\nOptions:\n  -h, --help                       Print help\n  -V, --version                    Print version\n      --install-completion         Install shell completion (bash, zsh, or fish)\n",
        version_string(),
        command_listing(),
    ))?;
    Ok(0)
}

/// The suggestion cutoff the oracle frontend uses: cyclopts builds every
/// "did you mean" hint with `difflib.get_close_matches(..., cutoff=0.6)`.
const SUGGESTION_CUTOFF: f64 = 0.6;

/// The closest candidate to `typed`, using the oracle frontend's matcher.
///
/// cyclopts applies the same `difflib.get_close_matches(..., n=1,
/// cutoff=0.6)` rule to a nested app's subcommands as it does to the root
/// app's (`cyclopts/exceptions.py`), so every namespace that reports an
/// unknown subcommand shares this one matcher rather than re-deriving a
/// cutoff. A caller passes the names its namespace actually routes.
pub(crate) fn closest_name<'a, I>(typed: &str, candidates: I) -> Option<&'a str>
where
    I: IntoIterator<Item = &'a str>,
{
    aiperf_core::cpython_compat::difflib::get_close_matches(typed, candidates, 1, SUGGESTION_CUTOFF)
        .first()
        .copied()
}

/// Names the oracle keeps in its suggestion candidates that are not visible
/// command rows here.
///
/// cyclopts registers `--install-completion` and `service` as commands, so a
/// dash-less `install-completion` typo is offered the flag spelling and a
/// `servic` typo is offered `service`. Native AIPerf owns
/// `--install-completion` as a root flag and `service` as a refusal arm;
/// both are routable, so both hints are actionable. `proxy` is deliberately
/// absent: the oracle suggests it, but the native binary has no
/// `proxy` arm and the hint would name a command that cannot run.
const EXTRA_SUGGESTION_CANDIDATES: &[&str] = &["service", "--install-completion"];

/// The closest visible command to `typed`, when it is plausibly a typo.
///
/// The oracle selects suggestions with CPython `difflib`'s
/// `get_close_matches` (best `SequenceMatcher` ratio at or above 0.6), not an
/// edit-distance budget: a longer typo such as `chatttt` still reaches
/// `chat` there, and the native port must give the same hint.
fn closest_command(typed: &str) -> Option<&'static str> {
    closest_name(
        typed,
        visible_rows()
            .map(|row| row.name)
            .chain(EXTRA_SUGGESTION_CANDIDATES.iter().copied()),
    )
}

/// The closest root-level flag to a typo'd `--flag`, without the leading
/// dashes on either side.
fn closest_root_flag(typed: &str) -> Option<&'static str> {
    const ROOT_FLAGS: &[&str] = &["help", "version", "install-completion"];
    if typed.len() < 3 {
        return None;
    }
    closest_name(typed, ROOT_FLAGS.iter().copied())
}

/// Report an unroutable argv on stderr with a suggestion and the command
/// listing, and return the usage-error exit code.
fn unknown_command(argv: &[String]) -> anyhow::Result<i32> {
    let typed = argv.first().map(String::as_str).unwrap_or_default();
    let safe = aiperf_core::fsio::text::terminal_safe_field(typed);
    let mut message = match typed.strip_prefix("--") {
        Some(flag) => match closest_root_flag(flag) {
            Some(root_flag) => {
                format!("aiperf: unknown option `{safe}`; did you mean `--{root_flag}`?\n\n")
            }
            None => format!(
                "aiperf: unknown option `{safe}`; options must follow a command, e.g. `aiperf profile {safe} …`\n\n"
            ),
        },
        None if typed.starts_with('-') && typed.len() > 1 => format!(
            "aiperf: unknown option `{safe}`; options must follow a command, e.g. `aiperf profile {safe} …`\n\n"
        ),
        None => match closest_command(typed) {
            Some(name) => {
                format!("aiperf: unknown command `{safe}`; did you mean `{name}`?\n\n")
            }
            None => format!("aiperf: unknown command `{safe}`\n\n"),
        },
    };
    message.push_str(&command_listing());
    message.push_str("\nRun `aiperf --help` for usage.\n");
    let _ = aiperf_core::terminal::output::emit_err(&message);
    Ok(2)
}

/// Whether a help flag appears before the end-of-options delimiter.
///
/// The oracle's cyclopts frontend recognizes `-h`/`--help` anywhere ahead of
/// the first `--` and prints the owning app's help instead of reporting an
/// unknown token, so `aiperf extra --help` prints root help and exits 0 there
/// even though `extra` is not a command. Only the unroutable fallback consults
/// this; a known command still owns its own help.
fn help_requested(argv: &[String]) -> bool {
    argv.iter()
        .take_while(|token| token.as_str() != "--")
        .any(|token| token == "-h" || token == "--help")
}

/// Route arguments with the program name removed and return the process exit code.
pub fn run(argv: &[String]) -> anyhow::Result<i32> {
    // The version flag is a root-level special flag the oracle answers
    // wherever it appears, ahead of command resolution, with help taking
    // priority (see `route_argv` and `is_version_requested`). `main` repeats
    // this before its role and `profile` fast paths; keeping it here too makes
    // `run` self-consistent for its direct callers, which bypass `main`.
    let routed = route_argv(argv);
    let argv = routed.as_slice();
    if is_version_requested(argv) {
        return print_version();
    }
    // The generated clap completion tree exposes --shell/--output as root
    // options alongside --install-completion, so accept them on either side of
    // that flag instead of rejecting the ordering the completion advertises.
    if let Some(install_index) = argv
        .iter()
        .take_while(|token| token.as_str() != "--")
        .position(|token| token == "--install-completion")
    {
        let completion_argv = argv
            .iter()
            .enumerate()
            .filter(|(index, _)| *index != install_index)
            .map(|(_, token)| token.clone())
            .collect::<Vec<_>>();
        return completion::run(&completion_argv);
    }
    match argv.first().map(String::as_str) {
        Some("graph") => graph::run(&argv[1..]),
        #[cfg(feature = "kube")]
        Some("kube") => kube::run(&argv[1..]),
        #[cfg(not(feature = "kube"))]
        Some("kube") => Err(unavailable_in_this_build("kube", "kube")),
        Some("config") => config::run(&argv[1..]),
        Some("cache") => cache::run(&argv[1..]),
        #[cfg(feature = "eval")]
        Some("eval") => eval::run(&argv[1..]),
        #[cfg(not(feature = "eval"))]
        Some("eval") => Err(unavailable_in_this_build("eval", "eval")),
        Some("playback") => playback::run(&argv[1..]),
        Some("profile") => profile::run(&argv[1..]),
        Some("controller") => distributed_role::run_controller(&argv[1..]),
        Some("worker-group") => distributed_role::run_worker_group(&argv[1..]),
        #[cfg(not(feature = "distributed"))]
        Some("slurm") => Err(unavailable_in_this_build("slurm", "distributed")),
        #[cfg(feature = "distributed")]
        Some("slurm") => match argv.get(1).map(String::as_str) {
            Some(slurm::RUN_SUBCOMMAND) => slurm::run(&argv[2..]),
            #[cfg(unix)]
            Some(slurm::generate::GENERATE_SUBCOMMAND) => slurm::generate::run(&argv[2..]),
            Some("-h" | "--help") | None => slurm::print_help(),
            Some(other) => {
                let other = aiperf_core::fsio::text::terminal_safe_field(other);
                let _ = aiperf_core::terminal::output::emit_err(&format!(
                    "aiperf: unknown slurm command `{other}`\n\n"
                ));
                // The usage error is decided from argv alone, so neither the
                // stderr notice nor the help body `print_help` writes to stdout
                // may replace the 2 with the runtime-failure 1 when the write
                // fails (ENOSPC/EAGAIN). This matches the root and kube
                // unknown-command arms, which have no stdout write to fail.
                let _ = slurm::print_help();
                Ok(2)
            }
        },
        Some("analyze-trace") => analyze_trace::run(&argv[1..]),
        Some("compare") => compare::run(&argv[1..]),
        Some("chat") => chat::run(&argv[1..]),
        Some("validate") => {
            match crate::command_line::parse_canonical::<
                crate::tools::canonical_options::CanonicalValidateArgs,
            >("aiperf validate", &argv[1..])?
            {
                Some(args) => validate::run(args),
                None => Ok(0),
            }
        }
        Some("speed-bench-report") => speed_bench::run(&argv[1..]),
        Some("synthesize") => {
            match crate::command_line::parse_canonical::<
                crate::tools::canonical_options::CanonicalSynthesizeArgs,
            >("aiperf synthesize", &argv[1..])?
            {
                Some(args) => synthesize::run(args),
                None => Ok(0),
            }
        }
        Some("metrics") => metrics_list::run(&argv[1..]),
        Some("plugins") => plugins::run(&argv[1..]),
        Some(command @ ("analyze" | "plot")) => delegate::exec_python_utility(command, &argv[1..]),
        None => print_help(),
        Some("help") => match argv.get(1) {
            None => print_help(),
            Some(target) => {
                // Re-dispatch with `--help` after the full leading command
                // path and before the first option token: a nested leaf
                // keeps its own help (`aiperf help config validate` behaves
                // as `aiperf config validate --help`), while role commands
                // still see help ahead of their options and recognize it in
                // any position before role setup. A leading
                // option token keeps `--help` trailing so an unknown root
                // flag stays an unknown-flag error.
                let mut forwarded = vec![target.clone()];
                forwarded.extend(argv[2..].iter().cloned());
                let insertion = forwarded
                    .iter()
                    .position(|token| token.starts_with('-'))
                    .unwrap_or(forwarded.len())
                    .max(1);
                forwarded.insert(insertion, "--help".to_owned());
                run(&forwarded)
            }
        },
        Some("-h" | "--help") => print_help(),
        Some("-V" | "--version") => {
            aiperf_core::terminal::output::emit(&format!("{}\n", version_string()))?;
            Ok(0)
        }
        Some("service") => Err(aiperf_core::terminal::output::usage_error(
            "aiperf has no `service` command: native AIPerf runs no Python service mesh. \
             Use `aiperf profile` for benchmarking; Kubernetes (`aiperf kube profile`) and \
             SLURM (`aiperf slurm generate`) runs launch their controller and worker-group \
             roles automatically",
        )),
        Some("proxy") => Err(aiperf_core::terminal::output::usage_error(
            "aiperf has no `proxy` command: native AIPerf runs no ZMQ event bus, so there \
             is nothing to bind. Use `aiperf profile` for benchmarking; Kubernetes \
             (`aiperf kube profile`) and SLURM (`aiperf slurm generate`) runs launch their \
             controller and worker-group roles directly",
        )),
        // The oracle prints root help, exit 0, when a help flag precedes the
        // first `--`, even if the leading token is not a command.
        _ if help_requested(argv) => print_help(),
        _ => unknown_command(argv),
    }
}

/// Map a dispatch error to its process exit code: a usage error (the
/// command line itself is invalid) exits 2; anything else is a runtime
/// failure (1) (exit-code policy).
pub fn error_exit_code(error: &anyhow::Error) -> i32 {
    if aiperf_core::terminal::output::is_usage_error(error) {
        2
    } else {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typo_commands_suggest_the_closest_visible_command() {
        assert_eq!(closest_command("proflie"), Some("profile"));
        assert_eq!(closest_command("profil"), Some("profile"));
        assert_eq!(closest_command("metrcs"), Some("metrics"));
        assert_eq!(closest_command("grahp"), Some("graph"));
        assert_eq!(closest_command("kub"), Some("kube"));
        assert_eq!(closest_command("definitely-not-a-command"), None);
        assert_eq!(closest_command(""), None);
    }

    #[test]
    fn hidden_roles_are_routable_but_never_suggested() {
        assert!(
            COMMAND_ROWS
                .iter()
                .any(|row| row.name == "worker-group" && row.hidden)
        );
        assert_eq!(closest_command("worker-grop"), None);
        let listing = command_listing();
        assert!(!listing.contains("worker-group"));
        assert!(!listing.contains("controller"));
        assert!(listing.contains("profile"));
    }

    #[test]
    fn typo_root_flags_suggest_the_real_flag() {
        assert_eq!(closest_root_flag("versoin"), Some("version"));
        assert_eq!(closest_root_flag("hepl"), Some("help"));
        assert_eq!(closest_root_flag("model"), None);
    }

    #[test]
    fn version_string_reports_the_baked_in_git_revision() {
        let version = version_string();
        let sha = env!("AIPERF_GIT_SHA");
        if sha.is_empty() {
            assert_eq!(version, env!("CARGO_PKG_VERSION"));
        } else if env!("AIPERF_GIT_DIRTY") == "1" {
            assert_eq!(
                version,
                format!("{} ({sha}-dirty)", env!("CARGO_PKG_VERSION"))
            );
        } else {
            assert_eq!(version, format!("{} ({sha})", env!("CARGO_PKG_VERSION")));
        }
    }

    #[test]
    fn version_format_covers_every_build_input() {
        // The three branches `build.rs` can produce: no checkout (empty
        // revision), a clean checkout, and a dirty working tree.
        assert_eq!(format_version("0.14.0", "", false), "0.14.0");
        assert_eq!(format_version("0.14.0", "", true), "0.14.0");
        assert_eq!(
            format_version("0.14.0", "0123456789", false),
            "0.14.0 (0123456789)"
        );
        assert_eq!(
            format_version("0.14.0", "0123456789", true),
            "0.14.0 (0123456789-dirty)"
        );
    }
}
