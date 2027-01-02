// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native interactive `--ui dashboard` renderer.
//!
//! A ratatui counterpart of the Python oracle's Textual dashboard (oracle
//! `62510dc2b`, textual 5.3.0, rich 14.1.0) with the identified oracle defects
//! fixed. The crate is protocol-agnostic: hosts translate their live
//! events
//! into [`model`] types, feed them to [`app::Dashboard`], and draw it with
//! [`app::Dashboard::render`].
//!
//! Layout: [`shell`] owns the screen's pages — the run page [`app::Dashboard`]
//! and, during a sweep or multi-run, the [`sweep`] page; [`app`] lays out the
//! run page (view state, input dispatch); [`panels`] and [`sweep::panels`] own
//! per-panel state, handlers, and drawing; [`chrome`] draws the header,
//! footer, and toasts; [`widgets`] are shared primitives (including the Braille
//! [`widgets::plot`]); [`keymap`] holds each page's binding table behind both
//! dispatch and its footer. The [`eval`] page is the `aiperf eval run`
//! screen: an evaluation suite's preparation, live trials, and outcomes.

pub mod adaptive;
pub mod app;
pub mod chrome;
pub mod eval;
pub mod format;
pub mod highlight;
pub mod keymap;
pub mod layout;
pub mod model;
pub mod panels;
pub mod shell;
pub mod style;
pub mod sweep;
pub mod terminal;
pub mod text;
pub mod widgets;
