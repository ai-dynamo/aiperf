// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Anstream-aligned terminal-color detection for CLI diagnostics, config
//! validation and report renderers, and for the mock server's tracing output.
//!
//! Console logging and exit summaries use the separate `rich` environment
//! policy (`aiperf_results::rich::environment`), which never reads
//! `CLICOLOR_FORCE`; this module is not that policy. The two also differ on
//! `TERM=unknown`: `rich` treats it as dumb (`Console.is_dumb_terminal`,
//! `environment.rs:74-78`) while `anstyle_query` rejects only `dumb`, so on a
//! `TERM=unknown` tty native diagnostics carry SGR and the rich summary stays
//! plain. That divergence is deliberate clap parity, not an oversight.
//!
//! The shared policy reads the environment by OS-string presence: a
//! non-Unicode `NO_COLOR` (a Unix non-UTF-8 byte string, or a Windows
//! unpaired surrogate) still disables color, and a nonempty non-Unicode
//! `CLICOLOR_FORCE` still forces it, where `var(...).ok()` would treat those
//! values as absent.

use std::ffi::OsStr;
use std::io::IsTerminal;

/// Decide whether ANSI color should be emitted for the given stream.
///
/// This is the single color policy the command host's diagnostics and report
/// renderers and the standalone mock server's tracing output all share, so the
/// surfaces agree with each other and with the clap-rendered help on whether a
/// stream can render SGR.
///
/// The precedence is `anstream`'s `AutoStream::choice()` — the policy the help
/// renderer (clap, through `anstream`) applies to `aiperf profile --help` in
/// this same binary — so a clap-rendered help page and a consumer of this
/// module (the `aiperf: error:` reports, `config validate` diagnostics, the
/// `compare` table and the mock server's startup log) agree on whether the
/// terminal can render SGR. Precisely, this reproduces `choice()`'s `Auto`
/// branch: `choice()` returns `ColorChoice::global()` first for any non-`Auto`
/// global, and nothing in this workspace writes that global, so the two
/// cannot diverge today. The rules below are the `Auto` branch in order:
///
/// 1. `NO_COLOR` set to a non-empty value disables color, ahead of everything;
/// 2. `CLICOLOR_FORCE` set to a non-empty value forces color even off a TTY;
/// 3. `CLICOLOR=0` disables it;
/// 4. otherwise color needs a TTY *and* one of: a `TERM` that is set and not
///    `dumb` (on Windows an unset `TERM` is accepted), `CLICOLOR` set to
///    anything other than `0` (including empty), or `CI` present.
///
/// OS strings are kept lossless, matching `anstyle_query` even for non-UTF-8
/// environment values: a non-Unicode `NO_COLOR` (e.g. `NO_COLOR=$'\xff'`)
/// still disables color and a non-empty non-Unicode `CLICOLOR_FORCE` still
/// forces it.
///
/// The root `aiperf --help` is a hand-built plain-text listing
/// (`dispatch::print_help` emits a string), so it never carries SGR; the
/// clap-rendered leaf help (`aiperf profile --help`) is the surface this
/// policy has to agree with.
///
/// An empty `NO_COLOR` does not disable color: the no-color.org convention is
/// "present and not an empty string", and `anstyle_query::no_color()` follows
/// it. `NO_COLOR` also outranks `CLICOLOR_FORCE` here because `anstream` tests
/// it first (`anstream-1.0.0/src/auto.rs:205-208`), and because this
/// repository's `rich` port applies the same order by never consulting
/// `CLICOLOR_FORCE` at all: it suppresses on a non-empty `NO_COLOR`
/// (`aiperf_results::rich::environment`, `no_color()`) and on a dumb
/// or unknown `TERM`, and on nothing else — the exit summary gates styling on
/// exactly `is_terminal && !no_color` (the `aiperf` binary's summary renderer).
/// With the two reversed, a user who exports `NO_COLOR` in their shell profile
/// still got ANSI escapes from `config validate` and every top-level failure,
/// while the clap-rendered help and the console summary in the same process
/// honoured the preference.
pub fn should_use_color(
    is_tty: bool,
    no_color: Option<&OsStr>,
    clicolor_force: Option<&OsStr>,
    clicolor: Option<&OsStr>,
    term: Option<&OsStr>,
    is_ci: bool,
) -> bool {
    if no_color.is_some_and(|value| !value.is_empty()) {
        return false;
    }
    if clicolor_force.is_some_and(|value| !value.is_empty()) {
        return true;
    }
    if clicolor == Some(OsStr::new("0")) {
        return false;
    }
    let term_supports_color = term_supports_color(term);
    let clicolor_enabled = clicolor.is_some_and(|value| value != "0");
    is_tty && (term_supports_color || clicolor_enabled || is_ci)
}

/// `anstyle_query::term_supports_color()`: a non-Windows terminal must name a
/// `TERM`, and it must not be `dumb`. Windows accepts an unset `TERM`, because
/// its console may still render SGR through the console API.
fn term_supports_color(term: Option<&OsStr>) -> bool {
    #[cfg(windows)]
    {
        term != Some(OsStr::new("dumb"))
    }
    #[cfg(not(windows))]
    {
        term.is_some_and(|value| value != "dumb")
    }
}

/// The color decision for a stream whose TTY status the caller already probed.
///
/// Reads the process environment here (this leaf is the owner of these reads)
/// so callers such as the mock server never read it directly. Every value is
/// read losslessly with `var_os`: `var(...).ok()` would treat a present
/// non-Unicode value as absent and silently drop the override.
pub fn color_enabled_for(is_tty: bool) -> bool {
    should_use_color(
        is_tty,
        std::env::var_os("NO_COLOR").as_deref(),
        std::env::var_os("CLICOLOR_FORCE").as_deref(),
        std::env::var_os("CLICOLOR").as_deref(),
        std::env::var_os("TERM").as_deref(),
        std::env::var_os("CI").is_some(),
    )
}

/// Whether stdout report output (`compare`) should be colored.
pub fn stdout_color_enabled() -> bool {
    color_enabled_for(std::io::stdout().is_terminal())
}

/// Whether stderr diagnostic output (CLI failures, `config validate`) should be colored.
pub fn stderr_color_enabled() -> bool {
    color_enabled_for(std::io::stderr().is_terminal())
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;

    // Keep the UTF-8 truth table readable; production accepts lossless OS values.
    fn should_use_color(
        is_tty: bool,
        no_color: Option<&str>,
        clicolor_force: Option<&str>,
        clicolor: Option<&str>,
        term: Option<&str>,
        is_ci: bool,
    ) -> bool {
        super::should_use_color(
            is_tty,
            no_color.map(OsStr::new),
            clicolor_force.map(OsStr::new),
            clicolor.map(OsStr::new),
            term.map(OsStr::new),
            is_ci,
        )
    }

    /// A `TERM` that a terminal can render SGR on.
    const COLOR_TERM: Option<&str> = Some("xterm-256color");

    #[test]
    fn color_follows_tty_with_no_env_overrides() {
        assert!(should_use_color(true, None, None, None, COLOR_TERM, false));
        assert!(!should_use_color(
            false, None, None, None, COLOR_TERM, false
        ));
    }

    #[test]
    fn no_color_disables_even_on_a_tty() {
        // An empty `NO_COLOR` is the separate `empty_no_color_does_not_disable`
        // case: no-color.org and `anstyle_query::no_color()` require a
        // non-empty value.
        assert!(!should_use_color(
            true,
            Some("1"),
            None,
            None,
            COLOR_TERM,
            false
        ));
    }

    #[test]
    fn empty_no_color_does_not_disable() {
        // no-color.org: "present and not an empty string". `anstyle_query::
        // no_color()` agrees, so an empty `NO_COLOR` must leave color on.
        assert!(should_use_color(
            true,
            Some(""),
            None,
            None,
            COLOR_TERM,
            false
        ));
    }

    #[test]
    fn no_color_outranks_clicolor_force() {
        // anstream 1.0.0 tests `no_color()` before `clicolor_force()`
        // (`anstream-1.0.0/src/auto.rs:205-208`), so an explicit `NO_COLOR`
        // preference wins when both are set. Reversing this made
        // `config validate` colour a diagnostic the clap-rendered help in the
        // same binary printed plain.
        assert!(!should_use_color(
            true,
            Some("1"),
            Some("1"),
            None,
            COLOR_TERM,
            false
        ));
    }

    #[test]
    fn no_color_outranks_clicolor_force_and_dumb_term() {
        assert!(!should_use_color(
            true,
            Some("1"),
            Some("1"),
            Some("0"),
            Some("dumb"),
            false
        ));
    }

    #[test]
    fn clicolor_force_enables_even_off_a_tty() {
        assert!(should_use_color(
            false,
            None,
            Some("1"),
            None,
            COLOR_TERM,
            false
        ));
    }

    #[test]
    fn empty_clicolor_force_does_not_force_color() {
        assert!(!should_use_color(
            false,
            None,
            Some(""),
            None,
            COLOR_TERM,
            false
        ));
    }

    // The on-TTY, `NO_COLOR`-absent, `CLICOLOR_FORCE`-present case was a
    // duplicate here: it returns `true` through the final fallback even with
    // the force branch deleted or inverted, so it proved nothing. The force
    // branch is pinned only by the cases where the fallback would disagree —
    // the off-TTY test above and the clicolor-zero/TERM tests below — which is
    // where the discrimination lives.
    #[test]
    fn clicolor_force_outranks_clicolor_zero_without_no_color() {
        assert!(should_use_color(
            true,
            None,
            Some("1"),
            Some("0"),
            None,
            false
        ));
    }

    #[test]
    fn clicolor_force_outranks_dumb_and_unknown_term_without_no_color() {
        for term in ["dumb", "unknown"] {
            assert!(should_use_color(
                true,
                None,
                Some("1"),
                None,
                Some(term),
                false
            ));
        }
    }

    #[test]
    fn clicolor_zero_disables_even_on_a_tty() {
        assert!(!should_use_color(
            true,
            None,
            None,
            Some("0"),
            COLOR_TERM,
            false
        ));
    }

    #[cfg(not(windows))]
    #[test]
    fn unset_term_disables_on_a_tty() {
        // `anstyle_query::term_supports_color()` reports no SGR support when
        // `TERM` is unset on a non-Windows host, so the clap-rendered help is
        // plain and the error reports must be plain too.
        assert!(!should_use_color(true, None, None, None, None, false));
    }

    #[cfg(windows)]
    #[test]
    fn unset_term_supports_color_on_a_windows_tty() {
        assert!(should_use_color(true, None, None, None, None, false));
    }

    #[test]
    fn ci_does_not_enable_color_on_a_pipe() {
        assert!(!should_use_color(false, None, None, None, COLOR_TERM, true));
    }

    #[test]
    fn dumb_term_disables_even_on_a_tty() {
        assert!(!should_use_color(
            true,
            None,
            None,
            None,
            Some("dumb"),
            false
        ));
    }

    #[test]
    fn unknown_term_still_supports_color() {
        // `anstyle_query::term_supports_color()` rejects only `dumb`; a
        // `TERM=unknown` terminal is treated as SGR-capable.
        assert!(should_use_color(
            true,
            None,
            None,
            None,
            Some("unknown"),
            false
        ));
    }

    #[test]
    fn clicolor_enables_color_without_a_term() {
        assert!(should_use_color(true, None, None, Some("1"), None, false));
    }

    #[test]
    fn empty_clicolor_enables_color_without_a_term() {
        // `anstyle_query::clicolor()` is `Some(value != "0")`, so a set but
        // empty `CLICOLOR` enables color — unlike `NO_COLOR` and
        // `CLICOLOR_FORCE`, which both require a non-empty value.
        assert!(should_use_color(true, None, None, Some(""), None, false));
    }

    #[test]
    fn ci_enables_color_without_a_term_even_on_a_dumb_terminal() {
        assert!(should_use_color(true, None, None, None, Some("dumb"), true));
    }

    /// The rules for `NO_COLOR`, `CLICOLOR_FORCE`, `CLICOLOR` and `TERM` are
    /// about OS-string values, so a non-Unicode value must still apply exactly
    /// as its UTF-8 counterpart would.
    #[cfg(unix)]
    #[test]
    fn non_utf8_environment_values_are_not_treated_as_absent() {
        use std::os::unix::ffi::OsStrExt;

        let non_utf8 = OsStr::from_bytes(b"\xff");
        // A present non-Unicode `NO_COLOR` still disables, even against force.
        assert!(!super::should_use_color(
            true,
            Some(non_utf8),
            Some(OsStr::new("1")),
            None,
            Some(OsStr::new("xterm")),
            false,
        ));
        // A non-Unicode `TERM` is set and is not `dumb`, so it supports color.
        assert!(super::should_use_color(
            true,
            None,
            None,
            None,
            Some(non_utf8),
            false
        ));
        // A non-empty non-Unicode `CLICOLOR_FORCE` still forces off a TTY.
        assert!(super::should_use_color(
            false,
            None,
            Some(non_utf8),
            None,
            None,
            false
        ));
        // A non-Unicode `CLICOLOR` is not `"0"`, so it enables color.
        assert!(super::should_use_color(
            true,
            None,
            None,
            Some(non_utf8),
            None,
            false
        ));
    }
}
