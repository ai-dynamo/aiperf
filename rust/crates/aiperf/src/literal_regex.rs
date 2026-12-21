// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compilation of the binary crate's own regular expressions.
//!
//! The console-log parser, the dotenv reader, the summary text wrapper and the
//! `cli_command` redactor compile patterns that are program text: literals, or
//! formats of crate constants. Such a pattern either always compiles or never
//! does, and every one is compiled by the unit tests that cover its owner, so a
//! failure is a programming error rather than a runtime condition. This helper
//! is the one place that relies on that.

use regex::Regex;

/// Compile a pattern that is program text (a literal or a format of crate
/// constants). Never pass input-derived text; compile that with `Regex::new`
/// and handle the error.
#[expect(
    clippy::expect_used,
    reason = "invariant: callers pass only program-text patterns, each compiled by its \
              owner's unit tests, so compilation cannot fail at runtime"
)]
pub(crate) fn literal_regex(pattern: &str) -> Regex {
    Regex::new(pattern).expect("program-text regex compiles")
}
