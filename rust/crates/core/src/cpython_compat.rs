// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Byte-exact CPython semantics for oracle-parity surfaces.
//!
//! This crate owns the emulation of pinned CPython behaviour that AIPerf's wire
//! payloads, diagnostics and artifacts must reproduce byte-for-byte. It is the
//! workspace floor: it depends on no other workspace crate, so every
//! category SDK above it can link it without widening the plugin ABI closure.
//!
//! **Membership rule.** A primitive belongs here only when its correct
//! behaviour is defined by a pinned CPython (or pinned Python-library)
//! implementation. Ordinary shared helpers belong in the crate that owns
//! their domain; this is not a general utility surface.
//!
//! **Version pinning.** The emulated CPython version is pinned per primitive,
//! because the stability guarantees differ. [`repr::python_repr_str`] vendors
//! the CPython 3.13.12 `str.isprintable()` ranges and its `unicodedata` 15.1.0
//! category data, so a CPython bump that changes either must re-run the oracle
//! comparison and re-disclose the skew. [`round::round_digits`]
//! relies on Rust's correctly-rounded decimal formatting and exact parser rather
//! than on vendored data, and was verified differentially against CPython
//! 3.12.10; its behaviour is byte-identical on 3.13.12, so the interpreter move
//! does not touch it. [`difflib`] emulates the pinned Python library's
//! `SequenceMatcher`/`get_close_matches` and was verified against CPython
//! 3.12.16, the interpreter of the oracle venv at the pinned oracle revision.
//! The RNG emulations under [`crate::rng`] are stream-stable
//! across CPython 3.x and carry their own pin.
//!
//! **What is deliberately not here.** A `py_`/`python_` prefix is not by itself
//! a membership claim. Not exhaustive; records the cases already considered:
//!
//! - *Different contracts, not different spelling.* `endpoints::config`'s
//!   `is_truthy_flag` parses `bool | "true"` and is a flag reader, not CPython
//!   truthiness.
//! - *Emulating a Python call that can raise.* `operator-handlers::sweep`'s
//!   `python_int`, `operator-config`'s `parse_python_int` (pydantic's grammar,
//!   with underscores and `.0` fractions), `dataset-public-formats`'
//!   `parse_python_int_string` and `speed_bench::prepare`'s `parse_python_int`
//!   carry `int()`'s error text, which a `bool` predicate cannot express.
//! - *Other CPython methods with no member here yet.* `str.isdigit`,
//!   `str.splitlines`, `str.format`, `str.removeprefix`, negative-slice
//!   indexing, `str.title`, `str.lstrip`, and the `re.IGNORECASE` folding in
//!   `cli::summary::cli_command::py_ignorecase`. These are parity primitives and
//!   are candidates for a future move; they are not duplicates of anything this
//!   crate currently owns.
//! - *Test-only and fixture helpers* under `crates/*/tests/`.
//!
//! [`crate::rng::compat`] remains a second parity home (the CPython
//! `random` and NumPy generator emulations).

mod unicode_nonprintable;

pub mod difflib;
pub mod repr;
pub mod round;

pub use unicode_nonprintable::is_python_non_printable;
