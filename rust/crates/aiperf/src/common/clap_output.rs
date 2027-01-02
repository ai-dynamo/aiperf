// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! clap outcome handling for the command surface.
//!
//! Prints clap's help, version and parse errors through the quiet emitters of
//! `aiperf_core::terminal::output`, neutralizing the authored values a
//! diagnostic echoes, and keeps the shared exit-code policy for a report whose
//! code is already decided ([`outcome_for_print`]). The argv helpers the
//! hand-parsed leaves use ([`wants_help_anywhere`], [`invocation_argv`]) and
//! the leaf surface parser ([`parse_surface`]) live here too, because each
//! drives clap.

use std::io;

use aiperf_core::terminal::output::{emit, emit_err, usage_error};

/// Print a clap parse outcome — help and version to stdout, errors to
/// stderr — tolerating a closed pipe, and return its process exit code.
///
/// Use this instead of converting a `clap::Error` into `anyhow`, which prints
/// help text on stderr behind an `aiperf: ` prefix and exits 1.
///
/// Error contexts and parser-source messages use [`render_clap_error`], also
/// used by usage-error-returning leaves. A diagnostic that needs no rewriting
/// still prints through clap's own renderer, so the terminal keeps clap's
/// styled `error:` label. Help and version print unchanged.
pub fn clap_outcome(error: clap::Error) -> i32 {
    outcome_for_print(error.exit_code(), print_clap_outcome(error))
}

/// Print one clap outcome after neutralizing the authored values it echoes.
///
/// Styling is in-band in the text a single-line field replaces, so a
/// diagnostic whose authored bytes must be rewritten cannot keep it; it prints
/// through [`render_clap_error`] plain. Every diagnostic the field rule leaves
/// byte-identical keeps clap's terminal styling and its color policy
/// (`NO_COLOR`, `CLICOLOR_FORCE`, TTY detection). In practice only a value or
/// parser-source message that carries a control, format or separator character
/// loses colour.
fn print_clap_outcome(error: clap::Error) -> io::Result<()> {
    if !error.use_stderr() {
        return error.print();
    }
    if clap_rendering_is_already_safe(&error) {
        return sanitized_clap_error(error).print();
    }
    emit_err(&render_clap_error(error))
}

/// Whether neutralizing `error`'s authored values leaves the diagnostic's
/// text byte-identical to the unstyled text clap itself renders — i.e. whether
/// clap's own renderer delivers the sanitized diagnostic and can keep the
/// styling.
///
/// False for a context-free raw error, whose message bytes cannot be separated
/// from clap's layout, and for a value parser whose source message carries a
/// character the field rule replaces. Both must go through
/// [`render_clap_error`], whose output is plain.
fn clap_rendering_is_already_safe(error: &clap::Error) -> bool {
    if error.context().next().is_none() {
        return false;
    }
    let Some(source) = std::error::Error::source(error).map(ToString::to_string) else {
        return true;
    };
    // Clap appends the source's own representation, whose `Display` has already
    // stripped in-band styling, so the printed bytes are `displayed`. The
    // renderer substitutes the raw source for it, so both must already be
    // single-line safe for the two renderings to agree.
    let displayed = clap::builder::StyledStr::from(source.clone()).to_string();
    aiperf_core::fsio::text::terminal_safe_field(&displayed) == displayed
        && aiperf_core::fsio::text::terminal_safe_field(&source) == source
}

/// Render a clap failure with authored contexts and value-parser sources
/// neutralized as single-line fields, retaining clap's structural newlines.
/// Raw errors expose no contexts separating message bytes from layout, so their
/// entire diagnostic is a single safe field. Help and version remain exact.
#[must_use]
pub fn render_clap_error(error: clap::Error) -> String {
    if !error.use_stderr() {
        return error.to_string();
    }
    let has_context = error.context().next().is_some();
    let source = std::error::Error::source(&error).map(ToString::to_string);
    let mut rendered = sanitized_clap_error(error).to_string();
    if !has_context {
        return format!(
            "{}\n",
            aiperf_core::fsio::text::terminal_safe_field(rendered.trim_end_matches('\n'))
        );
    }
    if let Some(source) = source.filter(|source| !source.is_empty()) {
        // Display strips in-band styling from the source along with clap's
        // styling. Match that same representation, not the raw escape bytes.
        let displayed = clap::builder::StyledStr::from(source.clone()).to_string();
        if !displayed.is_empty() {
            rendered = rendered.replace(
                &displayed,
                &aiperf_core::fsio::text::terminal_safe_field(&source),
            );
        }
    }
    rendered
}

/// Replace every authored clap context value with its single-line-safe form.
///
/// The contexts below are the ones clap fills from the user's argv. `Suggested`
/// is included because clap pre-renders the "to pass '…' as a value" tip from
/// the offending argument, so sanitizing only `InvalidArg` would leave the
/// authored newlines in the tip. The remaining kinds (`Usage`, `ValidValue`,
/// `ValidSubcommand`, …) are clap's own text and are left exact.
///
/// A `StyledStr` tip loses its ANSI styling when it is rebuilt from its plain
/// text: the styling is embedded as escape sequences that the sanitizer must
/// not preserve verbatim, because it cannot tell clap's own sequences from an
/// authored one. The text is unchanged, and a diagnostic tip is not a styling
/// contract.
fn sanitized_clap_error(mut error: clap::Error) -> clap::Error {
    use clap::error::ContextKind;
    for kind in [
        ContextKind::InvalidArg,
        ContextKind::InvalidSubcommand,
        ContextKind::InvalidValue,
        ContextKind::PriorArg,
        ContextKind::TrailingArg,
        ContextKind::Suggested,
    ] {
        if let Some(replacement) = error.get(kind).and_then(sanitized_context_value) {
            error.insert(kind, replacement);
        }
    }
    error
}

/// The single-line-safe form of one authored clap context value, or `None`
/// when the value carries no hazard.
fn sanitized_context_value(value: &clap::error::ContextValue) -> Option<clap::error::ContextValue> {
    use clap::builder::StyledStr;
    use clap::error::ContextValue;
    let sanitize = aiperf_core::fsio::text::terminal_safe_field;
    match value {
        ContextValue::String(text) => {
            let safe = sanitize(text);
            (safe != *text).then_some(ContextValue::String(safe))
        }
        ContextValue::Strings(values) => {
            let safe: Vec<String> = values.iter().map(|value| sanitize(value)).collect();
            (safe != *values).then_some(ContextValue::Strings(safe))
        }
        ContextValue::StyledStr(value) => {
            let text = value.to_string();
            let safe = sanitize(&text);
            (safe != text).then(|| ContextValue::StyledStr(StyledStr::from(safe)))
        }
        ContextValue::StyledStrs(values) => {
            let texts: Vec<String> = values.iter().map(ToString::to_string).collect();
            let safe: Vec<String> = texts.iter().map(|text| sanitize(text)).collect();
            (safe != texts)
                .then(|| ContextValue::StyledStrs(safe.into_iter().map(StyledStr::from).collect()))
        }
        _ => None,
    }
}

/// Print a clap parse outcome for a command *namespace* — a command that owns
/// subcommands — and return its process exit code.
///
/// The exit-code policy gives a bare command namespace exit `0` with its help
/// on stdout, exactly like `--help`: "a bare command namespace … printing its
/// help. Help always prints to stdout with no side effects"
/// (the CLI exit-code reference). clap answers that invocation two
/// ways instead — `arg_required_else_help` reports
/// `DisplayHelpOnMissingArgumentOrSubcommand` on stderr with exit 2, and a
/// required-subcommand derive reports `MissingSubcommand` on stderr with exit
/// 2 — so a namespace calls this rather than [`clap_outcome`].
///
/// `argv` is the argv the failed parse consumed, including its program name.
/// The help is re-rendered by re-parsing that argv with `--help` appended, so
/// clap builds the same command path and usage line it would for an explicit
/// `--help` — a nested bare namespace (`aiperf kube eval inputs`) prints its
/// own help, not its parent's. Every other outcome keeps clap's own code and
/// stream.
pub fn clap_namespace_outcome(command: &clap::Command, argv: &[String], error: clap::Error) -> i32 {
    use clap::error::ErrorKind;
    if !matches!(
        error.kind(),
        ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand | ErrorKind::MissingSubcommand
    ) {
        return clap_outcome(error);
    }
    let mut help_argv = argv.to_vec();
    help_argv.push("--help".to_owned());
    match command.clone().try_get_matches_from(help_argv) {
        Err(help) if help.kind() == ErrorKind::DisplayHelp => {
            outcome_for_print(0, emit(&help.render().to_string()))
        }
        // A bare namespace always reaches `DisplayHelp` on the re-parse, so
        // this arm is unreachable in practice; keeping clap's original answer
        // is still the honest fallback — reporting success with nothing
        // delivered would be worse than the usage error it replaces.
        _ => clap_outcome(error),
    }
}

/// The exit code for a print trial whose code is already decided. A clean
/// print keeps the decided code; a closed pipe keeps it too (the reader asked
/// for less output). A genuine output failure must not report success: a
/// would-be-success code becomes the runtime-failure code 1, while an
/// already-failing code (a usage error, an eval verdict, or a terminal code
/// whose report could not be delivered) is kept.
///
/// This is the shared exit-code policy for any call site that has already
/// decided an exit code and then tries to deliver a report for it: pass the
/// decided `code` and the write result. It keeps a decided non-zero code and
/// upgrades a would-be-success 0 to the runtime-failure 1 only on a genuine
/// write failure, so a failing output device can never replace a decided code
/// with a divergent one. [`clap_outcome`] is the clap-print caller; the graph
/// namespace's clap-JSON arm and the eval run/compare stdout summary arms
/// are the others.
pub fn outcome_for_print(code: i32, print: io::Result<()>) -> i32 {
    match print {
        Ok(()) => code,
        Err(write_error) if write_error.kind() == io::ErrorKind::BrokenPipe => code,
        Err(write_error) => {
            let _ = emit_err(&format!("aiperf: unable to write output: {write_error}\n"));
            if code == 0 { 1 } else { code }
        }
    }
}

/// Whether any argument asks for help (`-h` or `--help`), matching the GNU
/// convention that a help flag wins wherever it appears. For hand-parsed
/// leaf commands whose value-taking options never legitimately take `-h`.
///
/// The scan stops at the first end-of-options `--`, so a help token behind the
/// delimiter is the literal operand it spells rather than a help request. That
/// is the same rule every other help scan in the frontend applies
/// (`dispatch::help_requested`, `plugins::help_requested`), and the pinned
/// oracle agrees: `aiperf profile -- --version --help` prints the version, not
/// help. Without the stop, `aiperf analyze swim-lane -- --help` and
/// `aiperf kube results -- --help` answered a real invocation with help and
/// exit 0 instead of keeping the failure a literal operand produces.
pub fn wants_help_anywhere(args: &[String]) -> bool {
    args.iter()
        .take_while(|arg| arg.as_str() != "--")
        .any(|arg| arg == "-h" || arg == "--help")
}

/// Synthetic argv for a leaf command that re-parses after top-level dispatch
/// has consumed the real argv[0] and peeled off the leading command path.
/// clap adopts the first element as the bin name — the text every usage line
/// and parse error prints — so passing the full invocation path (`aiperf
/// eval run`) keeps the `aiperf` prefix that root-parsed leaves (profile,
/// kube, …) get from the process argv[0].
pub fn invocation_argv(path: &str, args: &[String]) -> Vec<String> {
    std::iter::once(path.to_owned())
        .chain(args.iter().cloned())
        .collect()
}

/// Parse a leaf command's argv against its declared surface (a generated
/// canonical `Args` fragment). Help prints to stdout and yields `Ok(None)`;
/// any parse failure is a usage error carrying clap's rendered message.
pub fn parse_surface<A: clap::Args + clap::FromArgMatches>(
    path: &str,
    args: &[String],
) -> anyhow::Result<Option<A>> {
    let command = A::augment_args(
        clap::Command::new(path.to_owned())
            .bin_name(path.to_owned())
            .disable_version_flag(true),
    );
    match command.try_get_matches_from(invocation_argv(path, args)) {
        Ok(matches) => A::from_arg_matches(&matches)
            .map(Some)
            .map_err(|error| usage_error(render_clap_error(error))),
        Err(error) if error.kind() == clap::error::ErrorKind::DisplayHelp => {
            emit(&error.render().to_string())?;
            Ok(None)
        }
        Err(error) => Err(usage_error(render_clap_error(error).trim_end())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clap_usage_errors_carry_exit_code_two() {
        let error = clap::Command::new("demo")
            .arg(clap::Arg::new("model").long("model"))
            .try_get_matches_from(["demo", "--bogus"])
            .expect_err("bogus flag is a usage error");
        assert_eq!(error.exit_code(), 2);
    }

    #[test]
    fn outcome_for_print_keeps_codes_and_upgrades_silent_failures() {
        let broken_pipe = || io::Error::new(io::ErrorKind::BrokenPipe, "test pipe");
        let denied = || io::Error::new(io::ErrorKind::PermissionDenied, "test denial");
        assert_eq!(outcome_for_print(0, Ok(())), 0);
        assert_eq!(outcome_for_print(2, Ok(())), 2);
        assert_eq!(outcome_for_print(0, Err(broken_pipe())), 0);
        assert_eq!(outcome_for_print(2, Err(broken_pipe())), 2);
        // A genuine output failure must not report success...
        assert_eq!(outcome_for_print(0, Err(denied())), 1);
        // ...but keeps an already-failing code intact, including the eval
        // verdict (3/4), terminal (130) and infrastructure (3) codes that
        // decide a summary's exit before it is written.
        assert_eq!(outcome_for_print(2, Err(denied())), 2);
        assert_eq!(outcome_for_print(3, Err(denied())), 3);
        assert_eq!(outcome_for_print(4, Err(denied())), 4);
        assert_eq!(outcome_for_print(130, Err(denied())), 130);
    }

    /// An authored argument value reaches clap's console error verbatim, and
    /// clap's `anstream` print strips ANSI but not newlines. The sanitizer must
    /// replace the hazards so an argument cannot forge a verdict line.
    #[test]
    fn clap_outcome_neutralizes_an_authored_argument_value() {
        const AUTHORED: &str = "--bogus\u{1b}[2J\u{7}\nOK: 0 errors, 0 warning(s).";
        // The positional argument makes clap add its "to pass '…' as a value"
        // tip, which pre-renders the offending argument into a `Suggested`
        // context — the second place the authored value reaches the console.
        let error = clap::Command::new("export-plan")
            .arg(clap::Arg::new("profile"))
            .try_get_matches_from(["export-plan", AUTHORED])
            .expect_err("an unknown argument is a usage error");
        let rendered = render_clap_error(error);

        assert!(
            !rendered.contains('\u{1b}'),
            "an authored escape sequence reached the console: {rendered:?}"
        );
        assert!(
            !rendered.contains('\u{7}'),
            "an authored BEL reached the console: {rendered:?}"
        );
        assert!(
            !rendered.lines().any(|line| line.starts_with("OK:")),
            "an authored newline forged a verdict line: {rendered:?}"
        );
        assert!(
            rendered.contains("--bogus\u{FFFD}[2J"),
            "the authored argument must still be named with the hazard replaced: {rendered:?}"
        );
        assert!(
            rendered.contains("tip:"),
            "the tip must still be rendered: {rendered:?}"
        );
    }

    /// A clean argument value is unchanged, so the sanitizer does not rewrite
    /// ordinary usage errors.
    #[test]
    fn clap_outcome_keeps_an_ordinary_argument_value() {
        let error = clap::Command::new("export-plan")
            .try_get_matches_from(["export-plan", "--bogus"])
            .expect_err("an unknown argument is a usage error");
        let rendered = render_clap_error(error);
        assert!(rendered.contains("--bogus"), "{rendered:?}");
        assert!(!rendered.contains('\u{FFFD}'), "{rendered:?}");
    }

    #[test]
    fn shared_clap_renderer_covers_parser_sources_and_raw_errors() {
        #[derive(clap::Args)]
        struct Surface {
            #[arg(long, value_parser = reject)]
            value: Option<String>,
        }
        fn reject(value: &str) -> Result<String, String> {
            Err(format!("rejected {value}"))
        }
        const AUTHORED: &str = "x\nOK: forged\u{1b}\u{00ad}";
        let error = parse_surface::<Surface>("demo", &[format!("--value={AUTHORED}")])
            .err()
            .expect("parser rejects the value");
        let rendered = error.to_string();
        assert!(
            !rendered.lines().any(|line| line.starts_with("OK:")),
            "{rendered:?}"
        );
        assert!(!rendered.contains('\u{1b}'), "{rendered:?}");
        assert!(!rendered.contains('\u{00ad}'), "{rendered:?}");
        assert!(rendered.contains("rejected x\u{FFFD}OK:"), "{rendered:?}");
        let raw = render_clap_error(clap::Error::raw(
            clap::error::ErrorKind::ValueValidation,
            AUTHORED,
        ));
        assert_eq!(raw.lines().count(), 1, "{raw:?}");
        assert!(!raw.contains('\u{1b}'), "{raw:?}");
        assert!(raw.contains("x\u{FFFD}OK:"), "{raw:?}");
    }

    #[test]
    fn every_authored_context_kind_uses_the_field_rule() {
        use clap::error::{ContextKind, ContextValue};
        for kind in [
            ContextKind::InvalidArg,
            ContextKind::InvalidSubcommand,
            ContextKind::InvalidValue,
            ContextKind::PriorArg,
            ContextKind::TrailingArg,
            ContextKind::Suggested,
        ] {
            let mut error = clap::Error::new(clap::error::ErrorKind::UnknownArgument);
            error.insert(kind, ContextValue::String("x\nOK: forged\u{1b}".to_owned()));
            let sanitized = sanitized_clap_error(error);
            assert_eq!(
                sanitized.get(kind),
                Some(&ContextValue::String(
                    "x\u{FFFD}OK: forged\u{FFFD}".to_owned()
                ))
            );
        }
    }

    #[test]
    fn invocation_argv_drives_full_path_usage_lines() {
        let argv = invocation_argv("aiperf eval status", &["--bogus".to_owned()]);
        let error = clap::Command::new("status")
            .arg(clap::Arg::new("dir"))
            .try_get_matches_from(argv)
            .expect_err("bogus flag is a usage error");
        assert!(
            error.to_string().contains("Usage: aiperf eval status"),
            "clap must adopt the synthetic argv[0] as the bin name: {error}"
        );
    }
}
