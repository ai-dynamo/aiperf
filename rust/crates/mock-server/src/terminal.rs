// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Terminal-color policy for the mock server's tracing output.
//!
//! The policy itself is owned by the workspace-dependency-free
//! [`aiperf_core::terminal::color`] leaf, which the command host shares; this module
//! delegates without copying the policy.
//!
//! Coverage boundary: the `CLICOLOR=0` and `TERM=dumb` regressions below are
//! library-level only, using the real environment with a supplied TTY boolean.
//! They do not exercise `init_tracing` or the real stdout probe under a PTY.
//! The binary integration suite pipes stdout, so it cannot discriminate those
//! two suppression rules from ordinary non-TTY output. No binary-level proof
//! for those rules is claimed here.

/// Whether ANSI color should be emitted for a stream whose TTY status the
/// caller already probed.
///
/// Delegates to [`aiperf_core::terminal::color::color_enabled_for`], which applies
/// the shared anstream-aligned `NO_COLOR` (non-empty) > `CLICOLOR_FORCE` >
/// `CLICOLOR=0` > TTY/`TERM`/`CLICOLOR`/`CI` precedence.
pub fn is_ansi_enabled(is_tty: bool) -> bool {
    aiperf_core::terminal::color::color_enabled_for(is_tty)
}

/// Whether ANSI color should be emitted for the mock server's stdout.
///
/// Probes the real stdout here so the binary's `init_tracing` call site needs
/// no `IsTerminal` import. Tests below cover the environment-backed decision,
/// not this real-stdout probe or its binary call site.
pub fn stdout_is_ansi_enabled() -> bool {
    use std::io::IsTerminal as _;
    is_ansi_enabled(std::io::stdout().is_terminal())
}

#[cfg(test)]
mod tests {
    //! The mock server must obey the same terminal-color policy as the command
    //! host. These assertions guard the drift that let the mock's hand-copied
    //! policy silently ignore `CLICOLOR=0` and `TERM=dumb` while claiming to
    //! match the shared rule.
    //!
    //! They run in a fresh process because they set process-global environment
    //! variables; a piped-stdout integration test cannot observe these rules
    //! (color is already off on a pipe).

    use super::*;

    #[test]
    fn clicolor_zero_disables_color_on_a_tty() {
        if !aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(clicolor_zero_disables_color_on_a_tty)
            ),
            &[
                ("CLICOLOR", Some("0")),
                ("NO_COLOR", None),
                ("CLICOLOR_FORCE", None),
                ("TERM", Some("xterm-256color")),
                ("CI", None),
            ],
        ) {
            assert!(
                !is_ansi_enabled(true),
                "CLICOLOR=0 must disable color even on a TTY"
            );
        }
    }

    #[test]
    fn dumb_term_disables_color_on_a_tty() {
        if !aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(dumb_term_disables_color_on_a_tty)
            ),
            &[
                ("CLICOLOR", None),
                ("NO_COLOR", None),
                ("CLICOLOR_FORCE", None),
                ("TERM", Some("dumb")),
                // `CI` is one of the shared policy's enable arms, so an
                // ambient CI=true (every GitHub Actions runner) would turn
                // color back on and hide the rule under test.
                ("CI", None),
            ],
        ) {
            assert!(
                !is_ansi_enabled(true),
                "TERM=dumb must disable color even on a TTY"
            );
        }
    }

    /// A present non-Unicode `NO_COLOR` must still disable color.
    ///
    /// The shared leaf this module delegates to reads the environment with
    /// `var_os`, so any present `NO_COLOR` counts; a `var(...).ok()` read would
    /// treat a non-Unicode value as absent, and a user who explicitly suppressed
    /// color would get escape sequences. This pins the shared owner against
    /// that read. `ran_in_child` can
    /// only carry `&str` values, so this spawns the isolated child directly and
    /// sets the value as an `OsStr` through `Command::env`.
    #[cfg(unix)]
    #[test]
    fn non_unicode_no_color_disables_color_on_a_tty() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;

        const CHILD: &str = "AIPERF_MOCK_NON_UNICODE_NO_COLOR_CHILD";
        if std::env::var_os(CHILD).is_none() {
            aiperf_test_support::isolation::run_isolated_child_test(
                concat!(
                    module_path!(),
                    "::",
                    stringify!(non_unicode_no_color_disables_color_on_a_tty)
                ),
                CHILD,
                |command| {
                    command
                        .env("NO_COLOR", OsStr::from_bytes(b"\xff"))
                        .env_remove("CLICOLOR_FORCE")
                        .env_remove("CLICOLOR")
                        .env_remove("TERM")
                        .env_remove("CI");
                },
            );
            return;
        }
        assert!(
            !is_ansi_enabled(true),
            "a present non-Unicode NO_COLOR must still disable color on a TTY"
        );
    }

    /// A non-empty non-Unicode `CLICOLOR_FORCE` must still force color.
    ///
    /// The same read applies in the other direction: `var(...).ok()` reports a
    /// non-Unicode value as absent, so the force override stops working off a
    /// TTY. The mock's deleted inline copy used `var_os` and was not affected;
    /// this pins the shared owner that replaced it.
    #[cfg(unix)]
    #[test]
    fn non_unicode_clicolor_force_forces_color_off_a_tty() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;

        const CHILD: &str = "AIPERF_MOCK_NON_UNICODE_CLICOLOR_FORCE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            aiperf_test_support::isolation::run_isolated_child_test(
                concat!(
                    module_path!(),
                    "::",
                    stringify!(non_unicode_clicolor_force_forces_color_off_a_tty)
                ),
                CHILD,
                |command| {
                    command
                        .env("CLICOLOR_FORCE", OsStr::from_bytes(b"\xff"))
                        .env_remove("NO_COLOR")
                        .env_remove("CLICOLOR")
                        .env_remove("TERM")
                        .env_remove("CI");
                },
            );
            return;
        }
        assert!(
            is_ansi_enabled(false),
            "a non-empty non-Unicode CLICOLOR_FORCE must still force color off a TTY"
        );
    }
}
