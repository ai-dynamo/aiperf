// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fresh-process execution for tests that exercise process-cached settings.

use std::process::Command;

/// Names the exact test an isolated child process runs.
const CHILD: &str = "AIPERF_ISOLATED_INTEGRATION_TEST";

/// Execute exactly this test in a fresh process; return true in the parent.
///
/// Pass `concat!(module_path!(), "::", stringify!(test_name))` so relocation
/// cannot silently turn an exact-filtered child into a successful zero-test run.
pub fn ran_in_child(test: &str, environment: &[(&str, Option<&str>)]) -> bool {
    captured_child_output(test, environment).is_some()
}

/// Whether this process is the isolated child [`ran_in_child`] spawned for
/// exactly `test`, the qualified name passed there.
pub fn is_isolated_child(test: &str) -> bool {
    let (_, name) = test.split_once("::").expect("qualified test name");
    std::env::var(CHILD).as_deref() == Ok(name)
}

/// Whether this process is any isolated child [`ran_in_child`] spawned. Such a
/// child runs exactly one test on one test thread, so a helper that mutates
/// process-global environment can assert this instead of trusting a lock that
/// unrelated tests in the same binary never take.
pub fn in_isolated_child() -> bool {
    std::env::var_os(CHILD).is_some()
}

/// Runs the selected isolated child and retains its raw stdout/stderr in the parent.
/// Returns `None` inside that child; the exact nonempty-test guard is shared.
pub fn captured_child_output(
    test: &str,
    environment: &[(&str, Option<&str>)],
) -> Option<std::process::Output> {
    let (_, name) = test.split_once("::").expect("qualified test name");
    if std::env::var(CHILD).as_deref() == Ok(name) {
        return None;
    }
    let mut command = Command::new(std::env::current_exe().expect("test executable"));
    command
        .args([
            "--exact",
            name,
            "--nocapture",
            "--include-ignored",
            "--test-threads=1",
        ])
        .env(CHILD, name);
    for (key, value) in environment {
        match value {
            Some(value) => {
                command.env(key, value);
            }
            None => {
                command.env_remove(key);
            }
        }
    }
    let output = command.output().expect("isolated test");
    assert!(
        output.status.success()
            && String::from_utf8_lossy(&output.stdout).contains("test result: ok. 1 passed;"),
        "isolated test {name} must execute exactly one passing test: {}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    Some(output)
}

/// Run one test in a fresh process (some contexts — process-global security
/// state, process-wide RSS measurement, environment overlays — can only be
/// exercised in a child) and fail loudly unless exactly one test ran: a stale
/// `--exact` name matches zero tests and libtest still exits 0 on a
/// zero-match, so the child's green exit alone proves nothing.
/// Test sites build the name with `concat!(module_path!(), ...)` so a module
/// move re-derives it; this helper strips the leading crate segment, because
/// libtest names tests relative to the crate root while `module_path!()`
/// includes it. Both failure messages carry the child's stdout AND stderr:
/// under `--nocapture` a failing body's panic text goes to the child's
/// stderr, so a stdout-only message would drop the assertion.
pub fn run_isolated_child_test(
    test_name: &str,
    child_env: &str,
    configure: impl FnOnce(&mut std::process::Command),
) {
    let test_name = test_name
        .split_once("::")
        .map(|(_, crate_relative)| crate_relative)
        .unwrap_or(test_name);
    let mut command =
        std::process::Command::new(std::env::current_exe().expect("current test executable"));
    command
        .args(["--exact", test_name, "--nocapture"])
        .env(child_env, "1");
    configure(&mut command);
    let output = command.output().expect("spawn isolated child test");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "isolated child test {test_name} failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("1 passed"),
        "isolated child test {test_name} ran zero tests — a stale --exact \
         name exits 0 on a zero-match\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Environment operations are applied in the order given, so a later
    /// `env_remove` deletes an earlier `env` for the same key.
    ///
    /// Windows environment names are case-insensitive, which is why every
    /// proxy test removes all case variants *before* setting the one it needs.
    /// With the opposite order the removal deletes the value under test, the
    /// child resolves a direct route, and the refusal it asserts never happens.
    #[test]
    fn environment_operations_apply_in_the_order_given() {
        if ran_in_child(
            concat!(
                module_path!(),
                "::environment_operations_apply_in_the_order_given"
            ),
            &[
                // Set then removed: the removal wins.
                ("AIPERF_ENV_ORDER_REMOVED", Some("set-then-removed")),
                ("AIPERF_ENV_ORDER_REMOVED", None),
                // Removed then set: the set wins.
                ("AIPERF_ENV_ORDER_KEPT", None),
                ("AIPERF_ENV_ORDER_KEPT", Some("removed-then-set")),
            ],
        ) {
            return;
        }
        assert!(
            std::env::var_os("AIPERF_ENV_ORDER_REMOVED").is_none(),
            "a removal after a set must win"
        );
        assert_eq!(
            std::env::var("AIPERF_ENV_ORDER_KEPT").as_deref(),
            Ok("removed-then-set"),
            "a set after a removal must win"
        );
    }
}
