// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rust port of the subset of Python `rich==14.1.0` that AIPerf's console
//! output uses. Printable output is byte-exact; embedded terminal controls and
//! Unicode formatting/separator characters are visibly escaped as a deliberate
//! terminal-integrity exception.
//!
//! Layering, bottom up:
//!
//! - [`cells`], [`color`], [`style`], [`theme`]: cell widths, colors, the
//!   style grammar and SGR rendering, named styles.
//! - [`segment`]: styled segments and line cropping/padding.
//! - [`text`], [`markup`], [`emoji`], [`highlighter`], [`wrap`]: rich text,
//!   console markup, `:emoji:` codes, the `ReprHighlighter`, word wrapping.
//! - [`renderable`], [`measure`], [`console`]: the render protocol, width
//!   measurement, and the [`console::Console`] with `print` and encoders.
//! - [`table`], [`panel`], [`padding`], [`group`], [`align`], [`boxes`],
//!   [`ratio`]: layout renderables.
//! - [`document`]: the serde `aiperf.console-document/1` transport model.
//! - [`environment`]: Rich's console environment detection as a pure function.
//! - [`python_literal`]: CPython `ast.literal_eval` verdicts for markup `@` tags.
//!
//! Nothing here reads global state or probes the terminal; callers choose
//! width, color system, and terminal-ness.

pub mod align;
pub mod boxes;
pub mod cells;
pub mod color;
pub mod console;
pub mod document;
pub mod emoji;
pub mod environment;
pub mod error;
mod generated;
pub mod group;
pub mod highlighter;
pub mod markup;
pub mod measure;
pub mod padding;
pub mod panel;
mod pystr;
pub mod python_literal;
pub mod ratio;
pub mod renderable;
pub mod rule;
pub mod segment;
pub mod style;
pub mod table;
pub mod text;
pub mod theme;
pub mod wrap;
