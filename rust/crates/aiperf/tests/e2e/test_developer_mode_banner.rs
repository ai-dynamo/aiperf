// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The developer-mode banner.
//!
//! The oracle prints a yellow `AIPerf Developer Mode` panel to stderr from
//! `SystemController` (`print_developer_mode_warning` in
//! the CLI utilities module) when `AIPERF_DEV_MODE` is enabled: once in the
//! controller constructor, before the run starts, and once during shutdown
//! after post-shutdown reporting. These tests inspect the raw child stderr.

use crate::common;
use common::*;

/// The panel exactly as the oracle renders it on a piped stderr at the
/// default 80 columns (captured from the oracle's own
/// `print_developer_mode_warning` against rich).
const BANNER: &str = "╭─ AIPerf Developer Mode ──────────────────────────────────────────────────────╮\n\
│ Developer Mode is active. This is a developer-only feature. Use at your own  │\n\
│ risk.                                                                        │\n\
╰──────────────────────────────────────────────────────────────────────────────╯\n";

async fn harness() -> AIPerfHarness {
    AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 1,
        ..Default::default()
    })
    .await
}

/// `COLUMNS` pins the piped console to the oracle's default 80 columns so the
/// assertion does not depend on whether the host running the suite happens to
/// have a terminal on stdin. `FORCE_COLOR` and `TTY_COMPATIBLE` are removed
/// because either makes rich treat the piped stderr as a terminal and emit
/// styled bytes instead of the plain panel.
fn run_case(h: &AIPerfHarness, env: &[(&str, &str)]) -> RunResult {
    let mut child_env = vec![("COLUMNS", "80")];
    child_env.extend_from_slice(env);
    let result = h.run_env_without(
        &format!(
            "--model test-model --url {} --endpoint-type chat --streaming \
             --request-count 4 --concurrency 1 --workers-max 1 \
             --export-level records --ui simple --tokenizer builtin",
            h.mock.url
        ),
        &child_env,
        &["AIPERF_DEV_MODE", "LINES", "FORCE_COLOR", "TTY_COMPATIBLE"],
    );
    assert!(
        result.success(),
        "profile failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        result.exit_code,
        result.stdout,
        result.stderr
    );
    result
}

#[tokio::test]
async fn developer_mode_banner_is_absent_without_developer_mode() {
    let h = harness().await;
    let result = run_case(&h, &[]);
    assert!(
        !result.stderr.contains("AIPerf Developer Mode"),
        "banner printed without developer mode:\n{}",
        result.stderr
    );
}

#[tokio::test]
async fn developer_mode_banner_prints_at_startup_and_at_shutdown() {
    let h = harness().await;
    let result = run_case(&h, &[("AIPERF_DEV_MODE", "true")]);
    let printed = result.stderr.matches(BANNER).count();
    assert_eq!(
        printed, 2,
        "expected the oracle banner twice (startup and shutdown), got {printed}:\n{}",
        result.stderr
    );
    // The oracle prints the startup banner from `SystemController.__init__`,
    // after its pre-handoff "Starting AIPerf System" line (and the resolver
    // chain's tokenizer lines). The banner must not precede it.
    let first_banner = result
        .stderr
        .find(BANNER)
        .expect("startup banner must be present");
    let starting = result
        .stderr
        .find("Starting AIPerf System")
        .expect("the pre-handoff system start line must reach stderr");
    assert!(
        starting < first_banner,
        "the startup banner must print after `Starting AIPerf System`:\n{}",
        result.stderr
    );
}
