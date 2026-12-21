// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Architectural guard: forbidden intra-crate module edges.
//!
//! Each entry names a `use crate::<to>` import that must not appear anywhere
//! under `src/<from>/`. These edges are the back-halves of module cycles that
//! would become Cargo-rejected circular crate dependencies if the modules were
//! split into separate crates. Rust does not reject them inside one crate, so
//! this test is the only thing standing between a fixed cycle and its silent
//! reintroduction.
//!
//! A `from` entry is matched as a path prefix, so `graph` covers
//! `src/graph.rs` and everything under `src/graph/`.

use std::fs;
use std::path::{Path, PathBuf};

/// One forbidden edge: no file under `from` may import from `to`.
struct ForbiddenEdge {
    /// Source module, as a path prefix under `src/`.
    from: &'static str,
    /// Importee module name as it appears after `use crate::`.
    to: &'static str,
    /// Why this edge is forbidden, printed on failure.
    reason: &'static str,
}

const FORBIDDEN: &[ForbiddenEdge] = &[
    ForbiddenEdge {
        from: "export",
        to: "extensions",
        reason: "extensions holds an ExporterRegistry from export; export must \
                 take DuplicateName/RegistryId from aiperf_core::registry instead",
    },
    ForbiddenEdge {
        from: "graph",
        to: "eval",
        reason: "eval drives graph, not the reverse; ArtifactDigest comes from \
                 aiperf_core::digest::artifact_digest and environment_stepper belongs to eval",
    },
    ForbiddenEdge {
        from: "timing",
        to: "phase_runtime",
        reason: "phase_runtime imports ~18 timing types; ScheduledPhaseController \
                 belongs in timing",
    },
    ForbiddenEdge {
        from: "timing",
        to: "ancillary",
        reason: "ancillary imports four timing types; \
                 RATE_RAMP_UPDATE_INTERVAL_NS belongs in timing",
    },
    ForbiddenEdge {
        from: "scheduled",
        to: "phase_runtime",
        reason: "phase_runtime imports eleven scheduled types; the \
                 run_scheduled_workload* helpers belong in phase_runtime",
    },
];

/// Collect every `.rs` file under `root`, recursively.
fn rust_files(root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push(path);
        }
    }
}

/// Every `.rs` file belonging to module prefix `from`, i.e. `src/from.rs` plus
/// everything under `src/from/`.
fn module_files(src: &Path, from: &str) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let flat = src.join(format!("{from}.rs"));
    if flat.is_file() {
        files.push(flat);
    }
    let dir = src.join(from);
    if dir.is_dir() {
        rust_files(&dir, &mut files);
    }
    files
}

#[test]
fn forbidden_module_edges() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/runtime");
    let mut violations = Vec::new();

    for edge in FORBIDDEN {
        for file in module_files(&src, edge.from) {
            let Ok(text) = fs::read_to_string(&file) else {
                continue;
            };
            let needles = [
                format!("use crate::{}", edge.to),
                format!("crate::{}::", edge.to),
            ];
            for (index, line) in text.lines().enumerate() {
                let trimmed = line.trim_start();
                // Re-export shims (`pub use crate::<to>::…`) are the
                // compatibility layer placed at a type or
                // function's former path; they are not a dependency
                // edge and must not be flagged as forbidden imports.
                if trimmed.starts_with("pub use") {
                    continue;
                }
                let hit = needles
                    .iter()
                    .any(|needle| trimmed.contains(needle.as_str()));
                if !hit {
                    continue;
                }
                violations.push(format!(
                    "{}:{}: {} -> {} ({})\n    {}",
                    file.display(),
                    index + 1,
                    edge.from,
                    edge.to,
                    edge.reason,
                    trimmed,
                ));
            }
        }
    }

    assert!(
        violations.is_empty(),
        "forbidden module edges found:\n{}",
        violations.join("\n"),
    );
}
