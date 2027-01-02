// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Architectural guard: workspace crates expose only their own API.
//!
//! The architecture forbids publicly re-exporting a workspace crate's API across a
//! crate boundary ("consumers depend on and import the owning crate directly")
//! and forbids retained compatibility aliases. Two source shapes violate it and
//! are scanned here:
//!
//! - `pub use <crate>::…;` — a public re-export of a workspace crate. Every path
//!   segment in the use tree is inspected, so a foreign crate nested inside a
//!   group (`pub use crate::runtime_integration::x::{Foo, aiperf_core::Bar};`) is caught too.
//! - `pub type <Alias> = <crate>::…;` — a public alias that renames a workspace
//!   crate's type.
//!
//! "Workspace crate" means the `[package]` name of a `crates/**/Cargo.toml`, with
//! `-` normalized to `_` — the spelling a Rust path uses. Matching that set
//! rather than the `aiperf_` prefix alone keeps a local module that merely
//! resembles a crate name (`mod aiperf_trace` in `aiperf-workloads`'s graph module)
//! from being mistaken for one.
//!
//! Both are detected on the whole item, not a single line, so a leading
//! attribute on the same line and a crate path continued onto the next line are
//! still caught. A leading `::` — a valid absolute-path spelling
//! (`pub use ::aiperf_core::Foo;`) — is normalized away before the path is
//! judged, so it cannot be used to slip past the rule. Comments and
//! string/character literals are masked before scanning, so text that merely
//! reads like an item (a doc example, a fixture string) cannot fail the guard.
//!
//! ## What this does not catch
//!
//! - A `pub type <Alias> = crate::<module>::<Type>;` alias is deliberately **not**
//!   flagged. It is intra-crate and usually legitimate; the workspace has real
//!   examples (`registry_option` and `endpoints::metadata` in `aiperf-core`).
//!   Distinguishing an intra-crate alias
//!   that resolves to a re-exported foreign type from one that names a local type
//!   needs name resolution, which a source-text scan does not have. Renaming a
//!   foreign type through a `crate::` path is therefore review-enforced, not
//!   gated here.
//! - A line break, a double space, or a tab between `pub` and `use`
//!   (`pub\nuse …`, `pub  use …`, `pub\tuse …`) is not recognized as an item
//!   start. None of the three is rustfmt output and none occurs.
//! - The item must begin its line (after any leading attributes), so a `pub use`
//!   preceded by other code — `let s = "x"; pub use aiperf_core::Foo;` — is not
//!   seen. That is not rustfmt output either.
//! - Module visibility is not tracked, so a `pub use` inside a private
//!   `mod inner { … }` is flagged even though it is not publicly reachable. No
//!   such case exists today; the rule errs toward reporting.
//!
//! ## Relationship to the repository policy scanner
//!
//! The repository policy gate also rejects a public `pub use` of a
//! workspace crate, with the same masking and the same crate-name set, and it
//! covers the plain, `::`-absolute, and top-level `pub use { … };` spellings. It
//! does **not** cover a workspace crate nested inside a use group
//! (`pub use crate::runtime_integration::x::{Foo, aiperf_core::Bar};`) or the `pub type` alias class,
//! so **both of those are new here and neither half is redundant** — do not drop
//! the `pub use` half believing the policy scanner covers it. When a plain
//! `pub use` shape needs changing, fix the policy scanner; when a nested-group
//! `pub use` or a `pub type` shape does, fix this file.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

/// Every workspace crate identifier (`aiperf_core`, `aiperf_results::metrics`, …),
/// read from the `[package]` name of each `crates/**/Cargo.toml`.
///
/// Discovery walks `crates/` at any depth rather than listing its immediate
/// children: a crate lives at `crates/<topic>/[<sub-topic>/]<crate>/`, so the
/// depth is a layout detail, not a boundary. A directory whose manifest
/// declares `[workspace]` is a nested checkout and is skipped with everything
/// under it, and `target/` is build output.
fn workspace_crate_identifiers(workspace: &Path) -> BTreeSet<String> {
    let mut identifiers = BTreeSet::new();
    let mut manifests = Vec::new();
    workspace_manifests(&workspace.join("crates"), &mut manifests);
    for manifest in manifests {
        let text = fs::read_to_string(&manifest)
            .unwrap_or_else(|error| panic!("read {}: {error}", manifest.display()));
        if let Some(name) = package_name(&text) {
            identifiers.insert(name.replace('-', "_"));
        }
    }
    identifiers
}

/// Every `Cargo.toml` under `root` that declares a `[package]`, at any depth.
/// A `[workspace]` manifest marks a nested checkout and is not descended into.
fn workspace_manifests(root: &Path, manifests: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(root).unwrap_or_else(|error| {
        panic!("read {}: {error}", root.display());
    });
    for entry in entries {
        let path = entry.expect("directory entry").path();
        if !path.is_dir() || path.file_name().is_some_and(|name| name == "target") {
            continue;
        }
        let manifest = path.join("Cargo.toml");
        match fs::read_to_string(&manifest) {
            Ok(text) => {
                if declares_workspace(&text) {
                    // A nested checkout: excluded with everything under it.
                    continue;
                }
                if package_name(&text).is_some() {
                    manifests.push(manifest);
                }
            }
            // No manifest in this directory: nothing to read, keep descending.
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            // A manifest that exists but is unreadable or not UTF-8 would
            // otherwise drop this crate from the identifier set silently,
            // leaving a partial set the non-vacuity assertions cannot see.
            Err(error) => panic!("read {}: {error}", manifest.display()),
        }
        workspace_manifests(&path, manifests);
    }
}

/// Whether a manifest declares a `[workspace]` table.
fn declares_workspace(manifest: &str) -> bool {
    manifest.lines().any(|line| line.trim() == "[workspace]")
}

/// The `[package]` table's `name` in a `Cargo.toml`, or `None` for a manifest
/// with no `[package]` table.
fn package_name(manifest: &str) -> Option<String> {
    let mut in_package = false;
    for line in manifest.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            in_package = line == "[package]";
            continue;
        }
        if !in_package {
            continue;
        }
        let Some(rest) = line.strip_prefix("name") else {
            continue;
        };
        let Some(rest) = rest.trim_start().strip_prefix('=') else {
            continue;
        };
        let Some(value) = rest.trim_start().strip_prefix('"') else {
            continue;
        };
        if let Some(end) = value.find('"') {
            return Some(value[..end].to_owned());
        }
    }
    None
}

/// Blanks out Rust comments and string/character literals while keeping line
/// structure, so literal text cannot be mistaken for a `pub use` item. This is
/// deliberately a small lexer, not a parser; it mirrors the masking that
/// The repository policy gate already applies before its own scan.
fn mask_comments_and_literals(source: &str) -> String {
    let characters: Vec<char> = source.chars().collect();
    let mut masked = String::with_capacity(source.len());
    let mut index = 0;
    let mut block_depth = 0usize;
    while index < characters.len() {
        let character = characters[index];
        if block_depth > 0 {
            if character == '/' && characters.get(index + 1) == Some(&'*') {
                block_depth += 1;
                masked.push_str("  ");
                index += 2;
            } else if character == '*' && characters.get(index + 1) == Some(&'/') {
                block_depth -= 1;
                masked.push_str("  ");
                index += 2;
            } else {
                push_masked(&mut masked, character);
                index += 1;
            }
            continue;
        }
        if character == '/' && characters.get(index + 1) == Some(&'/') {
            while index < characters.len() && characters[index] != '\n' {
                masked.push(' ');
                index += 1;
            }
            continue;
        }
        if character == '/' && characters.get(index + 1) == Some(&'*') {
            block_depth = 1;
            masked.push_str("  ");
            index += 2;
            continue;
        }
        if let Some(end) = raw_string_end(&characters, index) {
            mask_span(&mut masked, &characters, index, end);
            index = end;
            continue;
        }
        if character == '"' {
            let end = quoted_string_end(&characters, index);
            mask_span(&mut masked, &characters, index, end);
            index = end;
            continue;
        }
        if character == '\''
            && let Some(end) = character_literal_end(&characters, index)
        {
            mask_span(&mut masked, &characters, index, end);
            index = end;
            continue;
        }
        masked.push(character);
        index += 1;
    }
    masked
}

/// Copies `characters[start..end]` into `masked` as blanks, keeping newlines so
/// line numbers stay aligned.
fn mask_span(masked: &mut String, characters: &[char], start: usize, end: usize) {
    for character in &characters[start..end] {
        push_masked(masked, *character);
    }
}

fn push_masked(masked: &mut String, character: char) {
    masked.push(if character == '\n' { '\n' } else { ' ' });
}

/// The end of a raw string literal starting at `start` (`r"…"`, `r#"…"#`,
/// `br#"…"#`), or `None` when the characters there are not one.
fn raw_string_end(characters: &[char], start: usize) -> Option<usize> {
    let mut index = start;
    if characters.get(index) == Some(&'b') {
        index += 1;
    }
    if characters.get(index) != Some(&'r') {
        return None;
    }
    index += 1;
    let mut hashes = 0usize;
    while characters.get(index) == Some(&'#') {
        hashes += 1;
        index += 1;
    }
    if characters.get(index) != Some(&'"') {
        return None;
    }
    index += 1;
    while index < characters.len() {
        if characters[index] == '"'
            && (0..hashes).all(|offset| characters.get(index + 1 + offset) == Some(&'#'))
        {
            return Some(index + 1 + hashes);
        }
        index += 1;
    }
    Some(characters.len())
}

/// The end of a `"…"` string literal starting at `start`.
fn quoted_string_end(characters: &[char], start: usize) -> usize {
    let mut index = start + 1;
    while index < characters.len() {
        match characters[index] {
            '\\' => index += 2,
            '"' => return index + 1,
            _ => index += 1,
        }
    }
    characters.len()
}

/// The end of a `'…'` character literal starting at `start`, or `None` when the
/// quote opens a lifetime (`'a`) rather than a literal.
fn character_literal_end(characters: &[char], start: usize) -> Option<usize> {
    let mut index = start + 1;
    match characters.get(index)? {
        '\'' | '\n' => return None,
        '\\' => {
            index += 1;
            match characters.get(index)? {
                'x' => index += 3,
                'u' => {
                    if characters.get(index + 1) != Some(&'{') {
                        return None;
                    }
                    let mut cursor = index + 2;
                    while characters.get(cursor) != Some(&'}') {
                        cursor += 1;
                        if cursor >= characters.len() {
                            return None;
                        }
                    }
                    index = cursor + 1;
                }
                _ => index += 1,
            }
        }
        _ => index += 1,
    }
    (characters.get(index) == Some(&'\'')).then_some(index + 1)
}

fn rust_files(root: &Path, files: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(root).unwrap_or_else(|error| {
        panic!("read {}: {error}", root.display());
    });
    for entry in entries {
        let path = entry.expect("directory entry").path();
        if path.is_dir() {
            rust_files(&path, files);
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            files.push(path);
        }
    }
}

/// Strips any leading `#[…]` attributes so `#[doc(inline)] pub use …` is seen as
/// the `pub use` item it is.
fn strip_leading_attributes(mut line: &str) -> &str {
    loop {
        let trimmed = line.trim_start();
        let Some(rest) = trimmed.strip_prefix("#[") else {
            return trimmed;
        };
        match rest.find(']') {
            Some(end) => line = &rest[end + 1..],
            None => return trimmed,
        }
    }
}

/// Whether a trimmed line begins a `pub use` or `pub type` item.
fn starts_public_item(head: &str) -> bool {
    let Some(after_pub) = head.strip_prefix("pub ") else {
        return false;
    };
    matches!(after_pub, "use" | "type")
        || after_pub.starts_with("use ")
        || after_pub.starts_with("type ")
}

/// Whether a complete `pub use` / `pub type` item publicly exposes a workspace
/// crate. Whitespace is normalized first so an item split across lines is judged
/// as a whole.
fn exposes_foreign_crate(item: &str, crate_identifiers: &BTreeSet<String>) -> bool {
    let normalized = item.split_whitespace().collect::<Vec<_>>().join(" ");
    if let Some(rest) = normalized.strip_prefix("pub use ") {
        // Any path segment in the use tree, so a foreign crate nested inside a
        // group is caught as well as a leading one.
        return path_segments(rest).any(|segment| crate_identifiers.contains(segment));
    }
    if let Some(rest) = normalized.strip_prefix("pub type ") {
        // The aliased type's leading segment: the pure-rename shape. A workspace
        // crate nested deeper (`Vec<aiperf_core::Foo>`) builds a new type rather
        // than renaming one, so it is left to review.
        return rest
            .split_once('=')
            .and_then(|(_, rhs)| leading_path_segment(rhs))
            .is_some_and(|segment| crate_identifiers.contains(segment));
    }
    false
}

/// Identifier tokens in a `use` tree, in order. Splitting on non-identifier
/// characters also drops the `::` separators, so an absolute path, a relative
/// path, and a grouped one are all read the same way.
fn path_segments(text: &str) -> impl Iterator<Item = &str> {
    text.split(|character: char| !(character.is_alphanumeric() || character == '_'))
        .filter(|segment| !segment.is_empty())
}

/// The first identifier of a path, after any leading `::`.
fn leading_path_segment(text: &str) -> Option<&str> {
    let text = text.trim_start().trim_start_matches("::");
    let end = text
        .find(|character: char| !(character.is_alphanumeric() || character == '_'))
        .unwrap_or(text.len());
    (end > 0).then(|| &text[..end])
}

/// Every public re-export violation in one file's source, as `(line, item)`.
/// Masking happens here so no caller can forget it.
fn scan_source(source: &str, crate_identifiers: &BTreeSet<String>) -> Vec<(usize, String)> {
    let masked = mask_comments_and_literals(source);
    let mut violations = Vec::new();
    // Accumulate a `pub use` / `pub type` item until its terminating `;` so a
    // multi-line item is judged whole; `(start_line, text)`.
    let mut pending: Option<(usize, String)> = None;
    for (index, raw) in masked.lines().enumerate() {
        let line_number = index + 1;
        let item = match pending.take() {
            Some((start, mut accumulated)) => {
                accumulated.push(' ');
                accumulated.push_str(raw.trim());
                Some((start, accumulated))
            }
            None => {
                let head = strip_leading_attributes(raw);
                starts_public_item(head).then(|| (line_number, head.to_string()))
            }
        };
        let Some((start, item)) = item else {
            continue;
        };
        if item.contains(';') {
            if exposes_foreign_crate(&item, crate_identifiers) {
                violations.push((start, item));
            }
        } else {
            pending = Some((start, item));
        }
    }
    violations
}

#[test]
fn workspace_crates_do_not_publicly_reexport_workspace_crates() {
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("runtime crate belongs to the workspace");
    let mut files = Vec::new();
    rust_files(&workspace.join("crates"), &mut files);
    let crate_identifiers = workspace_crate_identifiers(workspace);
    // The scan below can only flag a workspace crate whose identifier is in
    // this set, so a truncated or empty set makes the whole guard vacuous —
    // exactly how it went blind when the crates moved a level deeper. Fail
    // loudly on the discovery instead of passing on nothing.
    assert!(
        !crate_identifiers.is_empty(),
        "no workspace crate manifests found under {}/crates",
        workspace.display(),
    );
    // This crate is a workspace crate, so the walk must have reached it; that
    // pins discovery to the depth this test itself lives at.
    let own_crate = env!("CARGO_PKG_NAME").replace('-', "_");
    assert!(
        crate_identifiers.contains(&own_crate),
        "discovery missed this crate ({own_crate}); found {} identifiers",
        crate_identifiers.len(),
    );

    let mut violations = Vec::new();
    for file in files {
        let text = fs::read_to_string(&file)
            .unwrap_or_else(|error| panic!("read {}: {error}", file.display()));
        for (line, item) in scan_source(&text, &crate_identifiers) {
            violations.push(format!("{}:{}: {}", file.display(), line, item));
        }
    }

    assert!(
        violations.is_empty(),
        "public cross-package re-exports found:\n{}",
        violations.join("\n"),
    );
}

/// Proves the rule is not vacuous: it must flag both shim shapes and must not
/// flag the legitimate foreign-type *uses* the rule was warned about.
#[test]
fn reexport_rule_flags_shims_and_spares_legitimate_uses() {
    let identifiers = BTreeSet::from([
        "aiperf_core".to_owned(),
        "aiperf_report_model".to_owned(),
        "aiperf_runtime".to_owned(),
    ]);

    // Shims — must be flagged.
    assert!(exposes_foreign_crate(
        "pub use aiperf_core::model::report::metric_tag::MetricTagId;",
        &identifiers
    ));
    assert!(exposes_foreign_crate(
        "pub use aiperf_runtime::{A, B};",
        &identifiers
    ));
    assert!(exposes_foreign_crate(
        "pub type MetricTag = aiperf_core::model::report::metric_tag::MetricTagId;",
        &identifiers
    ));
    // Multi-line item, as the scanner reassembles it.
    assert!(exposes_foreign_crate(
        "pub use aiperf_core::{ Foo, };",
        &identifiers
    ));
    assert!(exposes_foreign_crate(
        "pub use aiperf_core::Foo;",
        &identifiers
    ));
    // Absolute-path spelling: a leading `::` must not evade the rule.
    assert!(exposes_foreign_crate(
        "pub use ::aiperf_core::Foo;",
        &identifiers
    ));
    assert!(exposes_foreign_crate(
        "pub type X = ::aiperf_core::Foo;",
        &identifiers
    ));
    assert!(exposes_foreign_crate(
        "pub use ::aiperf_core::{ Foo, };",
        &identifiers
    ));
    // A workspace crate nested inside a use group, with and without an alias.
    assert!(exposes_foreign_crate(
        "pub use crate::x::{Foo, aiperf_core::Bar};",
        &identifiers
    ));
    assert!(exposes_foreign_crate(
        "pub use crate::x::{Foo, aiperf_core::Bar as Baz};",
        &identifiers
    ));

    // Legitimate uses — must not be flagged.
    assert!(!exposes_foreign_crate(
        "pub use crate::catalog::CATALOG;",
        &identifiers
    ));
    assert!(!exposes_foreign_crate(
        "pub type EndpointType = crate::type_id::EndpointTypeId;",
        &identifiers
    ));
    assert!(!exposes_foreign_crate(
        "pub use aime::{AIME_SYSTEM_PROMPT, AimeBenchmark};",
        &identifiers
    ));
    assert!(!exposes_foreign_crate(
        "pub const NAME: &str = \"AIPERF_NAME\";",
        &identifiers
    ));
    assert!(!exposes_foreign_crate(
        "pub fn f(x: aiperf_core::rng::RngRoot) {}",
        &identifiers
    ));
    // A local module that merely resembles a crate name is not a crate.
    assert!(!exposes_foreign_crate(
        "pub use crate::aiperf_trace::Foo;",
        &identifiers
    ));
    // A workspace crate nested inside an aliased type builds a new type rather
    // than renaming one, so the alias rule leaves it to review.
    assert!(!exposes_foreign_crate(
        "pub type Handler = Box<dyn Fn(aiperf_core::Event)>;",
        &identifiers
    ));

    // Item-head detection, including a leading attribute and a bare `pub use`.
    assert!(starts_public_item(strip_leading_attributes(
        "#[doc(inline)] pub use aiperf_core::Foo;"
    )));
    assert!(starts_public_item("pub use"));
    assert!(starts_public_item("pub type X = Y;"));
    assert!(!starts_public_item("pub(crate) use aiperf_core::Foo;"));
    assert!(!starts_public_item("pub fn f() {}"));
    assert!(!starts_public_item("pub user_name: String,"));
}

/// Proves the masker hides text that would otherwise be read as an item, and
/// leaves real code alone.
#[test]
fn masking_blanks_comments_and_literals() {
    let source = "/*\npub use aiperf_core::Foo;\n*/\n\
let block = r#\"pub use aiperf_core::Bar;\"#;\n\
let line = \"pub use aiperf_core::Baz;\"; // pub use aiperf_core::Qux;\n\
let quote = 'x';\n\
let lifetime: &'static str = \"\";\n";
    let masked = mask_comments_and_literals(source);
    assert!(
        !masked.contains("pub use"),
        "comments and literals must be blanked, got:\n{masked}"
    );
    // Line structure survives, so a reported line number still points at the
    // right source line.
    assert_eq!(masked.lines().count(), source.lines().count());
    // Real code, including a lifetime, is untouched.
    assert!(masked.contains("let lifetime: &'static str ="));
}

/// Proves the accumulation loop — not just the per-item predicate — reports a
/// violation. A regression in the `pending`/`;` bookkeeping would otherwise
/// surface only if the tree happened to hold a multi-line violation.
#[test]
fn scan_source_reports_a_multi_line_item() {
    let identifiers = BTreeSet::from(["aiperf_core".to_owned()]);

    let source = "// a leading comment\npub use aiperf_core::{\n    Foo,\n    Bar,\n};\n";
    let violations = scan_source(source, &identifiers);
    assert_eq!(
        violations.len(),
        1,
        "expected one violation, got {violations:?}"
    );
    let (line, item) = &violations[0];
    assert_eq!(*line, 2, "the item starts on the `pub use` line");
    assert!(item.contains("aiperf_core"), "got {item}");

    // A single-line item and a nested group are seen too.
    assert_eq!(
        scan_source("pub use aiperf_core::Foo;\n", &identifiers).len(),
        1
    );
    assert_eq!(
        scan_source("pub use crate::x::{Foo, aiperf_core::Bar};\n", &identifiers).len(),
        1
    );
    // A comment or a literal that reads like an item is not one.
    assert!(scan_source("/*\npub use aiperf_core::Foo;\n*/\n", &identifiers).is_empty());
    assert!(scan_source("let s = \"pub use aiperf_core::Foo;\";\n", &identifiers).is_empty());
    // A real item adjacent to a comment on the same line is still seen: masking
    // blanks the comment, not the item beside it.
    assert_eq!(
        scan_source("/* c */ pub use aiperf_core::Foo;\n", &identifiers).len(),
        1
    );
    // A legitimate item is not a violation.
    assert!(scan_source("pub use crate::catalog::CATALOG;\n", &identifiers).is_empty());
}
