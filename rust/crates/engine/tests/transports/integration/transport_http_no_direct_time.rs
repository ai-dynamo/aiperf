// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Enforces clock-only time access in the HTTP transport.

use std::fs;
use std::path::Path;

const FORBIDDEN: &[&str] = &[
    "Instant::now",
    "SystemTime::now",
    "tokio::time::sleep",
    "tokio::time::timeout",
    "tokio::time::interval",
    "tokio::time::Instant",
];

fn scan_file(path: &Path, hits: &mut Vec<String>, visited: &mut usize) {
    if path.extension().and_then(|e| e.to_str()) != Some("rs") {
        return;
    }
    *visited += 1;
    let src = fs::read_to_string(path).unwrap();
    for line in src.lines() {
        let code = line.split("//").next().unwrap_or("");
        for pat in FORBIDDEN {
            if code.contains(pat) {
                hits.push(format!("{}: {}", path.display(), line.trim()));
            }
        }
    }
}

fn scan(dir: &Path, hits: &mut Vec<String>, visited: &mut usize) {
    let entries = fs::read_dir(dir).unwrap_or_else(|error| {
        panic!(
            "the scanned root {} must exist: {error}. A root that is absent would \
             otherwise make this control vacuous.",
            dir.display()
        )
    });
    for entry in entries {
        let path = entry.unwrap().path();
        if path.is_dir() {
            scan(&path, hits, visited);
        } else {
            scan_file(&path, hits, visited);
        }
    }
}

#[test]
fn no_direct_time_access_in_src() {
    // Other runtime modules legitimately use wall-clock APIs, so this
    // constraint is scoped to the HTTP transport sink's tree and module root.
    // The HTTP wire client keeps its own control over its whole `src` in
    // aiperf-transport-http-wire.
    let mut hits = Vec::new();
    let mut visited = 0usize;
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    scan(&root.join("src/transports/http"), &mut hits, &mut visited);
    scan_file(
        &root.join("src/transports/http.rs"),
        &mut hits,
        &mut visited,
    );
    assert!(
        visited > 0,
        "the scan must reach at least one source file, or this control is vacuous"
    );
    assert!(
        hits.is_empty(),
        "direct time access found (use Clock):\n{}",
        hits.join("\n")
    );
}
