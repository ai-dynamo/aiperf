// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Self-verification for the secret-free allowlist table in
//! `aiperf_eval::model::wire::eval_run::request`.
//!
//! That table is the complete set of authored literals the strict eval request
//! wire admits, and every row names the executable proof that keeps it honest.
//! A proof is worth exactly as much as the test it names, so a renamed or
//! deleted test silently turns a proven row into an unproven one. This suite
//! parses the table straight out of the module docs and asserts every cited
//! test name is still defined.
//!
//! This is a **source-level** check, not a harness-level one. It collects
//! `fn <name>` definitions from this crate's `src/` and `tests/` trees rather
//! than asking the test harness for its registered test names, so it proves the
//! named function still exists, not that the harness still runs it as a test.
//! That is the weaker guarantee, stated plainly here rather than implied.
//!
//! The table's shape is checked as well as its proofs. Every data row must
//! carry exactly [`TABLE_CELLS`] cells, because a row that omits an interior
//! cell still parses — the proof is read from the last cell regardless — and
//! the misalignment only shows up in the rendered markdown. A row that drops
//! its Owner cell is a real defect, so the shape is asserted rather than
//! tolerated.
//!
//! Two conventions from the table's own prose are honored rather than
//! re-decided:
//!
//! - `gate` names `aiperf-eval-capture`'s registered `eval_execution_projection`
//!   suite. A backticked name that follows a `gate` token in the same cell is
//!   attributed to that suite ("proofs are named by their test in this crate
//!   unless the row says otherwise") and is checked against that suite's source.
//!   A name that precedes `gate` stays a proof in this crate.
//! - A row whose proof cell is *explicitly* marked `unproven` is allowed to
//!   carry no proof. A silently blank proof cell is not, and fails.

use std::collections::BTreeSet;
use std::path::Path;

/// The module whose docs carry the allowlist table, read at compile time so the
/// check travels with the source it verifies.
const MODULE_SOURCE: &str = include_str!("../../../src/model/wire/eval_run/request.rs");

/// The gate suite the table's `gate` rows name, relative to this crate root.
const GATE_SUITE_REL: &str = "tests/capture/integration/eval_execution_projection.rs";

/// The allowlist table's header cell, unique to it among the module's tables.
const TABLE_HEADER: &str = "| Field path or variant |";

/// A floor on the parsed row count. If the header text or the table's shape
/// drifts, the parser would otherwise find nothing and pass vacuously.
const MIN_ROWS: usize = 30;

/// A floor on the number of cited proofs actually checked, so a table that
/// stopped citing anything cannot pass.
const MIN_CHECKED: usize = 10;

/// The exact cell count of an allowlist data row: field path/variant, owner,
/// admitted domain, projection, validation rule and executable proof.
const TABLE_CELLS: usize = 6;

/// One parsed allowlist row, reduced to what the check needs.
struct Row {
    label: String,
    proof: String,
    cells: usize,
}

/// A cited proof, attributed to the crate that owns it.
struct ProofName {
    name: String,
    gate_suite: bool,
}

/// The parsed proof cell of one row.
struct Proof {
    unproven: bool,
    names: Vec<ProofName>,
}

/// Extract the allowlist table's data rows from the module docs.
///
/// Rows are the `//! | ... |` lines between the table header and the first
/// non-table line. The proof column is the last cell, in the table's own column
/// order; the row's total cell count is retained so the shape can be checked
/// separately, rather than a malformed row being tolerated here.
fn allowlist_rows(source: &str) -> Vec<Row> {
    let mut rows = Vec::new();
    let mut in_table = false;
    for line in source.lines() {
        let Some(body) = line.strip_prefix("//!") else {
            if in_table {
                break;
            }
            continue;
        };
        if !in_table {
            if body.trim_start().starts_with(TABLE_HEADER) {
                in_table = true;
            }
            continue;
        }
        let trimmed = body.trim();
        if !trimmed.starts_with('|') {
            break;
        }
        let cells: Vec<&str> = trimmed
            .trim_matches('|')
            .split('|')
            .map(str::trim)
            .collect();
        if cells
            .iter()
            .all(|cell| cell.chars().all(|ch| ch == '-' || ch == ' '))
        {
            continue; // The header/body separator.
        }
        rows.push(Row {
            label: cells.first().copied().unwrap_or_default().to_owned(),
            proof: cells.last().copied().unwrap_or_default().to_owned(),
            cells: cells.len(),
        });
    }
    rows
}

/// The allowlist table's own header cell count, so the data-row shape is
/// checked against the table's declaration rather than a second hard-coded
/// number that could drift from it. Returns 0 when the header is not found,
/// which the caller's non-vacuity check turns into a failure.
fn allowlist_header_cells(source: &str) -> usize {
    for line in source.lines() {
        let Some(body) = line.strip_prefix("//!") else {
            continue;
        };
        let trimmed = body.trim();
        if trimmed.starts_with(TABLE_HEADER) {
            return trimmed.trim_matches('|').split('|').count();
        }
    }
    0
}

/// Parse a proof cell into the tests it names, honoring the table's conventions.
fn parse_proof(cell: &str) -> Result<Proof, String> {
    let tokens: Vec<&str> = cell
        .split(';')
        .map(str::trim)
        .filter(|token| !token.is_empty())
        .collect();
    if tokens.is_empty() {
        return Err(
            "proof cell is blank; a row with no proof must be explicitly marked `unproven`"
                .to_owned(),
        );
    }
    if tokens.len() == 1 && tokens[0].trim_matches('*').eq_ignore_ascii_case("unproven") {
        return Ok(Proof {
            unproven: true,
            names: Vec::new(),
        });
    }
    let mut names = Vec::new();
    let mut seen_gate = false;
    for token in tokens {
        if token == "gate" {
            seen_gate = true;
            continue;
        }
        for part in token.split(',') {
            let part = part.trim();
            let Some(name) = part.strip_prefix('`').and_then(|p| p.strip_suffix('`')) else {
                return Err(format!("unrecognized proof token {part:?} in {cell:?}"));
            };
            if name.is_empty() || name.contains('`') {
                return Err(format!("malformed proof name {part:?} in {cell:?}"));
            }
            names.push(ProofName {
                name: name.to_owned(),
                gate_suite: seen_gate,
            });
        }
    }
    Ok(Proof {
        unproven: false,
        names,
    })
}

/// Collect every `fn <name>` identifier defined in one Rust source text.
///
/// This is deliberately a superset: it matches any `fn` token, including trait
/// methods and nested test modules, because the check only asks whether a cited
/// name is still defined somewhere in the tree.
fn collect_fn_names_in(text: &str, out: &mut BTreeSet<String>) {
    for (index, _) in text.match_indices("fn ") {
        let name: String = text[index + 3..]
            .chars()
            .take_while(|ch| ch.is_alphanumeric() || *ch == '_')
            .collect();
        if !name.is_empty() {
            out.insert(name);
        }
    }
}

/// Collect every `fn <name>` identifier defined under one directory tree.
fn collect_fn_names(root: &Path) -> std::io::Result<BTreeSet<String>> {
    let mut names = BTreeSet::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir)? {
            let path = entry?.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().and_then(|ext| ext.to_str()) == Some("rs") {
                collect_fn_names_in(&std::fs::read_to_string(&path)?, &mut names);
            }
        }
    }
    Ok(names)
}

#[test]
fn every_allowlist_proof_names_an_existing_test() {
    let rows = allowlist_rows(MODULE_SOURCE);
    assert!(
        rows.len() >= MIN_ROWS,
        "parsed only {} allowlist rows from the module docs; the table header or shape changed \
         and the parser silently found nothing",
        rows.len()
    );

    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut crate_names = collect_fn_names(&manifest.join("src")).expect("read crate src tree");
    // The `src` walk includes the wire module that carries the allowlist and
    // its in-module proof tests, which the gate's "this crate" column names.
    crate_names.extend(collect_fn_names(&manifest.join("tests")).expect("read crate tests tree"));

    let gate_path = manifest.join(GATE_SUITE_REL);
    let gate_text = std::fs::read_to_string(&gate_path)
        .unwrap_or_else(|err| panic!("gate suite {} is unreadable: {err}", gate_path.display()));
    let mut gate_names = BTreeSet::new();
    collect_fn_names_in(&gate_text, &mut gate_names);

    let mut checked = 0usize;
    let mut checked_gate = 0usize;
    for row in &rows {
        let proof = parse_proof(&row.proof)
            .unwrap_or_else(|err| panic!("allowlist row {}: {err}", row.label));
        if proof.unproven {
            continue;
        }
        for cited in &proof.names {
            let (defined, owner) = if cited.gate_suite {
                (
                    &gate_names,
                    "the eval-capture eval_execution_projection suite",
                )
            } else {
                (&crate_names, "this crate")
            };
            assert!(
                defined.contains(&cited.name),
                "allowlist row {} cites `{}`, which is not defined in {owner} (proof cell: {:?})",
                row.label,
                cited.name,
                row.proof
            );
            checked += 1;
            if cited.gate_suite {
                checked_gate += 1;
            }
        }
    }

    assert!(
        checked >= MIN_CHECKED,
        "only {checked} allowlist proofs were checked; the table stopped citing tests"
    );
    assert!(
        checked_gate >= 1,
        "no gate-suite proof was checked; the gate attribution path is untested"
    );
}

#[test]
fn every_allowlist_row_has_the_declared_column_count() {
    let rows = allowlist_rows(MODULE_SOURCE);
    assert!(
        rows.len() >= MIN_ROWS,
        "parsed only {} allowlist rows from the module docs; the table header or shape changed \
         and the parser silently found nothing",
        rows.len()
    );

    let header_cells = allowlist_header_cells(MODULE_SOURCE);
    assert_eq!(
        header_cells, TABLE_CELLS,
        "the allowlist header declares {header_cells} columns, not {TABLE_CELLS}; the shape check \
         and the table disagree on the column count"
    );

    for row in &rows {
        assert_eq!(
            row.cells, TABLE_CELLS,
            "allowlist row {} has {} cells, not {TABLE_CELLS}; a missing or extra cell misaligns \
             the rendered table",
            row.label, row.cells
        );
    }
}

#[test]
fn an_explicitly_unproven_row_is_allowed_but_a_blank_one_is_not() {
    let unproven = parse_proof("**unproven**").expect("an explicit marker is a valid proof cell");
    assert!(unproven.unproven);
    assert!(unproven.names.is_empty());

    let blank = parse_proof("   ");
    assert!(
        blank.is_err(),
        "a silently blank proof cell must be refused, not treated as unproven"
    );

    let gate_only = parse_proof("gate").expect("a bare gate proof is valid");
    assert!(!gate_only.unproven);
    assert!(gate_only.names.is_empty());

    let gate_attributed =
        parse_proof("gate; `the_handoff_restores_the_runtime_only_task_environment`")
            .expect("a gate-prefixed name is valid");
    assert_eq!(gate_attributed.names.len(), 1);
    assert!(gate_attributed.names[0].gate_suite);

    let crate_local = parse_proof("`a_planned_frame_round_trips_and_refuses_unknown_kinds`; gate")
        .expect("a name before gate is a crate-local proof");
    assert_eq!(crate_local.names.len(), 1);
    assert!(!crate_local.names[0].gate_suite);
}
