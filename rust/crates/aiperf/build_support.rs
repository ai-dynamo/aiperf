// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Architecture-independent distributed executable compatibility stamps.
//!
//! The `aiperf` composition root owns these stamps: they describe the executable,
//! and computing them in a library build script would recompile that library and
//! every dependent on each workspace source edit.

use std::ffi::OsStr;
use std::fs;
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};

fn invalid_root() -> io::Error {
    // Never interpolate input paths or TOML errors into Cargo diagnostics.
    io::Error::new(
        io::ErrorKind::InvalidInput,
        "AIPERF_BUILD_SOURCE_ROOT must name the complete absolute owning source tree for aiperf; invoke Cargo from that tree or set the input explicitly (no symlinks or parent components)",
    )
}

fn checked_text(path: &Path) -> io::Result<&str> {
    let text = path.to_str().ok_or_else(invalid_root)?;
    if text.is_empty() || text.chars().any(char::is_control) {
        return Err(invalid_root());
    }
    Ok(text)
}

fn absolute_route(path: &Path, directory: bool) -> io::Result<PathBuf> {
    checked_text(path)?;
    if !path.is_absolute()
        || path
            .components()
            .any(|part| matches!(part, Component::ParentDir))
    {
        return Err(invalid_root());
    }
    // Inspect the supplied route, not candidate workspace markers. Canonicalizing
    // alone would erase a symlink hop and permit a stale/foreign route.
    let mut route = PathBuf::new();
    for part in path.components() {
        route.push(part.as_os_str());
        if matches!(part, Component::Prefix(_)) {
            continue;
        }
        let metadata = fs::symlink_metadata(&route).map_err(|_| invalid_root())?;
        if metadata.file_type().is_symlink() {
            return Err(invalid_root());
        }
    }
    let metadata = fs::symlink_metadata(path).map_err(|_| invalid_root())?;
    if (directory && !metadata.is_dir()) || (!directory && !metadata.is_file()) {
        return Err(invalid_root());
    }
    let canonical = fs::canonicalize(path).map_err(|_| invalid_root())?;
    checked_text(&canonical)?;
    Ok(canonical)
}

fn relative_binding(value: &str) -> io::Result<&Path> {
    let path = Path::new(value);
    checked_text(path)?;
    if path.is_absolute()
        || value.split(['/', '\\']).any(|part| {
            part.is_empty() || matches!(part, "." | "..") || part.contains(['*', '?', '[', ']'])
        })
        || !path
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
    {
        return Err(invalid_root());
    }
    Ok(path)
}

/// Largest manifest this build script will read.
///
/// The owning root's `Cargo.toml` and the caller's are both a few kilobytes; this
/// cap exists only so that a manifest substituted for the validated one cannot
/// turn a build-script read into an unbounded one.
const MAX_MANIFEST_BYTES: u64 = 1 << 20;

fn manifest_value(path: &Path) -> io::Result<toml::Value> {
    // Validate the route, then read *the path validation returned* through a
    // single open handle, taking the file type from that handle rather than a
    // fresh stat by path. Only the kind check is race-free this way; the open
    // itself still follows a symlink created after validation, which is the
    // replacement-during-compilation limit the distributed record names.
    let canonical = absolute_route(path, false)?;
    let file = fs::File::open(&canonical).map_err(|_| invalid_root())?;
    let metadata = file.metadata().map_err(|_| invalid_root())?;
    if !metadata.is_file() || metadata.len() > MAX_MANIFEST_BYTES {
        return Err(invalid_root());
    }
    let mut text = String::new();
    // Read one byte past the cap: a file that grew after the `metadata` call is
    // then rejected rather than silently truncated into TOML that still parses.
    file.take(MAX_MANIFEST_BYTES + 1)
        .read_to_string(&mut text)
        .map_err(|_| invalid_root())?;
    if text.len() as u64 > MAX_MANIFEST_BYTES {
        return Err(invalid_root());
    }
    text.parse().map_err(|_| invalid_root())
}

/// Package whose build script embeds the executable stamp.
pub const OWNING_PACKAGE: &str = "aiperf";

/// Validate one explicit root against Cargo's actual caller, without discovery.
///
/// The caller must be the `aiperf` package and an exact (non-glob) member of the
/// root workspace.
///
/// This establishes source-tree ownership, not authenticated build attestation or
/// protection against concurrent filesystem replacement during compilation.
/// Root errors must propagate, never become recognized or unavailable stamps.
pub fn owning_source_root(root_input: &OsStr, manifest_dir: &Path) -> io::Result<PathBuf> {
    let root = absolute_route(Path::new(root_input), true)?;
    let caller = absolute_route(manifest_dir, true)?;
    if caller == root || !caller.starts_with(&root) {
        return Err(invalid_root());
    }
    let root_manifest = manifest_value(&root.join("Cargo.toml"))?;
    absolute_route(&root.join("Cargo.lock"), false)?;
    absolute_route(&root.join("crates"), true)?;
    absolute_route(&root.join("contracts"), true)?;
    let caller_manifest = manifest_value(&caller.join("Cargo.toml"))?;
    let package = caller_manifest
        .get("package")
        .and_then(toml::Value::as_table)
        .ok_or_else(invalid_root)?;
    if package.get("name").and_then(toml::Value::as_str) != Some(OWNING_PACKAGE) {
        return Err(invalid_root());
    }
    let workspace = root_manifest
        .get("workspace")
        .and_then(toml::Value::as_table)
        .ok_or_else(invalid_root)?;
    let members = workspace
        .get("members")
        .and_then(toml::Value::as_array)
        .ok_or_else(invalid_root)?;
    let mut is_member = false;
    for member in members {
        let member = relative_binding(member.as_str().ok_or_else(invalid_root)?)?;
        is_member |= root.join(member) == caller;
    }
    if !is_member {
        return Err(invalid_root());
    }
    Ok(root)
}

/// A failed source inventory: the stamps become the unavailable identity, and
/// `watch` (root-relative) names what must change for the build script to rerun
/// and recover. A watched path that does not exist keeps the script rerunning
/// until it does.
pub struct InventoryFailure {
    error: io::Error,
    pub category: FailureCategory,
    pub watch: Vec<PathBuf>,
}

/// Why an inventory failed, as a fixed, path-free label for the Cargo warning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailureCategory {
    /// A shipped source or target root refers into a dev-only package, or a
    /// shipped package contains a symlink.
    Reference,
    /// The package closure could not be read from the manifests.
    Closure,
    /// An input could not be listed, read or hashed.
    Read,
}

impl FailureCategory {
    /// The Cargo warning for an unavailable source identity of this category.
    pub fn warning(self) -> &'static str {
        match self {
            Self::Reference => {
                "distributed source identity unavailable (reference: a shipped source or target reaches a dev-only package); join compatibility must reject unknown identity"
            }
            Self::Closure => {
                "distributed source identity unavailable (closure: unresolvable shipped package manifest); join compatibility must reject unknown identity"
            }
            Self::Read => {
                "distributed source identity unavailable (read: an input could not be listed, read or hashed); join compatibility must reject unknown identity"
            }
        }
    }
}

impl InventoryFailure {
    /// A failure with its recovery watch. A watch path containing a line break
    /// is dropped: Cargo directives are line-based, and the fallback watches
    /// still cover recovery.
    fn new(
        category: FailureCategory,
        error: io::Error,
        watch: impl IntoIterator<Item = PathBuf>,
    ) -> Self {
        Self {
            error,
            category,
            watch: watch
                .into_iter()
                .filter(|path| !path.to_string_lossy().contains(['\n', '\r']))
                .collect(),
        }
    }
}

impl std::fmt::Debug for InventoryFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The error never carries a path; the watch list is root-relative.
        write!(
            formatter,
            "{:?}: {} (watch {:?})",
            self.category, self.error, self.watch
        )
    }
}

/// Dependency tables whose path entries reach the shipped executable. Cargo
/// accepts the underscore spelling of the build table as an alias.
/// `dev-dependencies` are deliberately absent: they build tests, never the binary.
const SHIPPED_DEPENDENCY_TABLES: [&str; 3] =
    ["dependencies", "build-dependencies", "build_dependencies"];

fn invalid_closure() -> io::Error {
    // Never interpolate manifest paths or TOML text into Cargo diagnostics.
    io::Error::new(
        io::ErrorKind::InvalidData,
        "distributed build inputs: unresolvable path dependency in the shipped closure",
    )
}

/// Lexically resolve `dependency` (a manifest `path` value) against `base`, both
/// relative to the owning root. The result stays inside the root.
fn resolve_dependency_path(base: &Path, dependency: &str) -> io::Result<PathBuf> {
    let dependency = Path::new(dependency);
    if dependency.is_absolute() || dependency.as_os_str().is_empty() {
        return Err(invalid_closure());
    }
    let mut resolved = base.to_path_buf();
    for part in dependency.components() {
        match part {
            Component::Normal(name) => resolved.push(name),
            Component::CurDir => {}
            Component::ParentDir => {
                if !resolved.pop() {
                    return Err(invalid_closure());
                }
            }
            Component::RootDir | Component::Prefix(_) => return Err(invalid_closure()),
        }
    }
    if resolved.as_os_str().is_empty() {
        return Err(invalid_closure());
    }
    Ok(resolved)
}

/// The path of one dependency entry relative to the owning root, or `None` for a
/// registry or Git dependency (pinned by `Cargo.lock` instead).
fn dependency_path(
    root_dependencies: Option<&toml::value::Table>,
    package_dir: &Path,
    name: &str,
    entry: &toml::Value,
) -> io::Result<Option<PathBuf>> {
    let Some(entry) = entry.as_table() else {
        // `name = "1.0"`: a registry version requirement.
        return Ok(None);
    };
    if entry.get("workspace").and_then(toml::Value::as_bool) == Some(true) {
        let inherited = root_dependencies
            .and_then(|table| table.get(name))
            .ok_or_else(invalid_closure)?;
        return match inherited.as_table().and_then(|table| table.get("path")) {
            Some(path) => {
                resolve_dependency_path(Path::new(""), path.as_str().ok_or_else(invalid_closure)?)
                    .map(Some)
            }
            None => Ok(None),
        };
    }
    match entry.get("path") {
        Some(path) => {
            resolve_dependency_path(package_dir, path.as_str().ok_or_else(invalid_closure)?)
                .map(Some)
        }
        None => Ok(None),
    }
}

/// Every dependency table of `manifest` that can reach the shipped binary: the
/// top-level normal and build tables and their `[target.<cfg>.*]` counterparts.
fn shipped_dependency_tables(manifest: &toml::Value) -> Vec<&toml::value::Table> {
    let mut tables = Vec::new();
    let mut scopes = vec![manifest];
    if let Some(targets) = manifest.get("target").and_then(toml::Value::as_table) {
        scopes.extend(targets.values());
    }
    for scope in scopes {
        for key in SHIPPED_DEPENDENCY_TABLES {
            if let Some(table) = scope.get(key).and_then(toml::Value::as_table) {
                tables.push(table);
            }
        }
    }
    tables
}

/// Directories (relative to `root`) of every package in the owning package's
/// normal and build path-dependency closure, the owning package included,
/// sorted. A package nested inside another is listed too: it is walked as part
/// of the outer directory, but it is its own `CARGO_MANIFEST_DIR`.
///
/// Only these packages' sources can change the shipped executable, so only they
/// are stamped and watched: an edit to a dev-only package (the mock server, the
/// shared test helpers) neither changes the identity nor reruns this script.
/// Every optional dependency is followed regardless of the selected features,
/// so the closure is a superset of any one feature configuration's. The closure
/// is read from the manifests themselves, not a checked-in list, and an entry
/// that cannot be resolved fails the inventory, watching the package whose
/// manifest names it (or the unreadable package itself).
///
/// `owner` is the owning package's directory relative to `root`, as
/// [`owning_source_root`] validated it.
pub fn shipped_packages(root: &Path, owner: &Path) -> Result<Vec<PathBuf>, InventoryFailure> {
    let root_manifest = manifest_value(&root.join("Cargo.toml"))
        .map_err(|error| InventoryFailure::new(FailureCategory::Closure, error, []))?;
    let root_dependencies = root_manifest
        .get("workspace")
        .and_then(|workspace| workspace.get("dependencies"))
        .and_then(toml::Value::as_table);
    let mut pending = vec![owner.to_path_buf()];
    let mut packages: Vec<PathBuf> = Vec::new();
    while let Some(package) = pending.pop() {
        if packages.contains(&package) {
            continue;
        }
        let watch = || [package.clone()];
        let manifest = manifest_value(&root.join(&package).join("Cargo.toml")).map_err(|_| {
            InventoryFailure::new(FailureCategory::Closure, invalid_closure(), watch())
        })?;
        for table in shipped_dependency_tables(&manifest) {
            for (name, entry) in table {
                let path =
                    dependency_path(root_dependencies, &package, name, entry).map_err(|error| {
                        InventoryFailure::new(FailureCategory::Closure, error, watch())
                    })?;
                pending.extend(path);
            }
        }
        packages.push(package);
    }
    packages.sort();
    Ok(packages)
}

fn invalid_reference() -> io::Error {
    // Never interpolate source paths or text into Cargo diagnostics.
    io::Error::new(
        io::ErrorKind::InvalidData,
        "distributed build inputs: a shipped source, target or link reaches an excluded path",
    )
}

/// The workspace members outside the shipped closure: dev-only packages such
/// as the mock server and the shared test helpers.
fn dev_only_packages(root: &Path, shipped: &[PathBuf]) -> io::Result<Vec<PathBuf>> {
    let manifest = manifest_value(&root.join("Cargo.toml"))?;
    let members = manifest
        .get("workspace")
        .and_then(|workspace| workspace.get("members"))
        .and_then(toml::Value::as_array)
        .ok_or_else(invalid_closure)?;
    let mut dev_only = Vec::new();
    for member in members {
        let member = relative_binding(member.as_str().ok_or_else(invalid_closure)?)?;
        if !shipped.iter().any(|package| package == member) {
            dev_only.push(member.to_path_buf());
        }
    }
    dev_only.sort();
    Ok(dev_only)
}

/// Every target root a shipped package's manifest names (`[lib] path`,
/// `[[bin]] path`, `package.build`) must stay inside that package, so no
/// compiled crate root lives in an excluded directory.
fn checked_target_roots(root: &Path, package: &Path) -> io::Result<()> {
    let manifest = manifest_value(&root.join(package).join("Cargo.toml"))?;
    let mut roots = Vec::new();
    if let Some(path) = manifest.get("lib").and_then(|lib| lib.get("path")) {
        roots.push(path);
    }
    if let Some(bins) = manifest.get("bin").and_then(toml::Value::as_array) {
        roots.extend(bins.iter().filter_map(|bin| bin.get("path")));
    }
    if let Some(build) = manifest
        .get("package")
        .and_then(|package| package.get("build"))
        .filter(|build| !build.is_bool())
    {
        roots.push(build);
    }
    for path in roots {
        let path = path.as_str().ok_or_else(invalid_reference)?;
        if path.contains('\\') {
            return Err(invalid_reference());
        }
        let resolved = resolve_dependency_path(package, path).map_err(|_| invalid_reference())?;
        if !resolved.starts_with(package) {
            return Err(invalid_reference());
        }
    }
    Ok(())
}

/// Whether `relative` (relative to its owning package root, or to the
/// repository root outside every package) is test-only by its path: below a
/// `tests`, `benches` or `examples` directory, which no shipped crate root
/// compiles.
fn test_only(relative: &Path) -> bool {
    relative.components().any(|part| {
        matches!(
            part.as_os_str().to_str(),
            Some("tests" | "benches" | "examples")
        )
    })
}

/// An entry name a Cargo directive or the hash framing cannot carry: a line
/// break would split `rerun-if-changed` output, so such a name fails closed
/// wherever the walk meets it.
fn checked_name(relative: &Path) -> io::Result<()> {
    if relative
        .file_name()
        .is_some_and(|name| name.to_string_lossy().contains(['\n', '\r']))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid build input path",
        ));
    }
    Ok(())
}

/// The root-relative path in the hash framing: components joined with `/`, so
/// a Unix file name holding a literal backslash never collides with a nested
/// path (only Windows, where `\\` is a separator, splits on it).
fn framed(relative: &Path) -> io::Result<String> {
    let mut parts = Vec::new();
    for part in relative.components() {
        let Component::Normal(part) = part else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid build input path",
            ));
        };
        parts.push(part.to_str().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "non-UTF-8 build input path")
        })?);
    }
    Ok(parts.join("/"))
}

/// The packages not nested inside another: the shipped directories walked whole.
fn outermost(packages: &[PathBuf]) -> Vec<PathBuf> {
    let mut outermost: Vec<PathBuf> = Vec::new();
    for package in packages {
        if !outermost.iter().any(|outer| package.starts_with(outer)) {
            outermost.push(package.clone());
        }
    }
    outermost
}

/// Whether a directory entry named `name` directly below `parent` is build
/// output or version-control state: `.git` anywhere (a linked worktree's `.git`
/// is a file holding a checkout-specific `gitdir:` path), and `target` or
/// `.worktrees` directly below the repository root or a package root. A
/// `src/target/` module directory elsewhere is source.
fn skipped(parent: &Path, name: &str, packages: &[PathBuf]) -> bool {
    name == ".git"
        || (matches!(name, "target" | ".worktrees")
            && (parent.as_os_str().is_empty() || packages.iter().any(|package| package == parent)))
}

/// One walked entry.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Entry {
    File,
    /// A symlink outside every shipped package: hashed by its target text,
    /// never followed.
    Symlink,
}

/// A walked entry and its root-relative path.
type WalkedEntry = (PathBuf, Entry);

/// Every entry below the shipped package `directory`, with no ignore rules
/// (tracked-but-ignored compiled sources exist): only `.git`, and `target` and
/// `.worktrees` at a package root, are left out. A symlink fails closed.
fn walk_package(
    root: &Path,
    directory: &Path,
    packages: &[PathBuf],
    entries: &mut Vec<(PathBuf, Entry)>,
) -> Result<(), InventoryFailure> {
    let read = |error| InventoryFailure::new(FailureCategory::Read, error, []);
    for entry in fs::read_dir(root.join(directory)).map_err(read)? {
        let entry = entry.map_err(read)?;
        let relative = directory.join(entry.file_name());
        checked_name(&relative).map_err(read)?;
        let kind = entry.file_type().map_err(read)?;
        if skipped(directory, &entry.file_name().to_string_lossy(), packages) {
            continue;
        }
        if kind.is_symlink() {
            return Err(InventoryFailure::new(
                FailureCategory::Reference,
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "distributed build inputs contain a symlink",
                ),
                [relative],
            ));
        } else if kind.is_dir() {
            walk_package(root, &relative, packages, entries)?;
        } else if kind.is_file() {
            entries.push((relative, Entry::File));
        }
    }
    Ok(())
}

/// Every entry outside the shipped packages and the dev-only packages that the
/// `.gitignore` files present keep, with git's own matching semantics at every
/// depth (no global excludes, no `.git/info/exclude`, no `.ignore` files, and
/// no git repository required, so a gitless copy and every host agree). Every
/// `.gitignore` in a walked directory is itself always an entry, whatever any
/// rule says, so adding or editing one changes the identity. Files it ignores
/// are neither hashed nor watched afterwards: shipped code must not compile a
/// file that a `.gitignore` outside the packages ignores (CI's guard covers
/// tracked rules; an untracked stray rule is a documented limitation).
/// Returns the walked entries and the outermost shipped packages the walk
/// reached; one it did not reach lies under an ignored path.
fn walk_outside(
    root: &Path,
    outer: &[PathBuf],
    dev_only: &[PathBuf],
    packages: &[PathBuf],
) -> Result<(Vec<WalkedEntry>, Vec<PathBuf>), InventoryFailure> {
    let read = |error: io::Error| InventoryFailure::new(FailureCategory::Read, error, []);
    let reached = std::sync::Arc::new(std::sync::Mutex::new(Vec::<PathBuf>::new()));
    let filter_root = root.to_path_buf();
    let filter_outer = outer.to_vec();
    let filter_dev_only = dev_only.to_vec();
    let filter_packages = packages.to_vec();
    let filter_reached = std::sync::Arc::clone(&reached);
    let walker = ignore::WalkBuilder::new(root)
        .hidden(false)
        .parents(false)
        .ignore(false)
        .git_ignore(true)
        .git_global(false)
        .git_exclude(false)
        .require_git(false)
        .follow_links(false)
        .filter_entry(move |entry| {
            let Ok(relative) = entry.path().strip_prefix(&filter_root) else {
                return false;
            };
            let mut parent = relative.to_path_buf();
            parent.pop();
            let name = entry.file_name().to_string_lossy();
            if skipped(&parent, &name, &filter_packages)
                || filter_dev_only.iter().any(|package| package == relative)
            {
                return false;
            }
            if filter_outer.iter().any(|package| package == relative) {
                if let Ok(mut reached) = filter_reached.lock() {
                    reached.push(relative.to_path_buf());
                }
                return false;
            }
            true
        })
        .build();
    let mut entries = Vec::new();
    let mut directories = vec![PathBuf::new()];
    for entry in walker {
        let entry = entry.map_err(|error| read(io::Error::other(error.to_string())))?;
        let relative = entry
            .path()
            .strip_prefix(root)
            .map_err(|_| read(invalid_reference()))?
            .to_path_buf();
        if relative.as_os_str().is_empty() {
            continue;
        }
        checked_name(&relative).map_err(read)?;
        match entry.file_type() {
            Some(kind) if kind.is_symlink() => entries.push((relative, Entry::Symlink)),
            Some(kind) if kind.is_file() => entries.push((relative, Entry::File)),
            Some(kind) if kind.is_dir() => directories.push(relative),
            _ => {}
        }
    }
    // A separate pass, outside the ignore rules: the `.gitignore` of the root
    // and of every walked directory, even one that ignores itself.
    for directory in directories {
        let gitignore = directory.join(".gitignore");
        let kind = match fs::symlink_metadata(root.join(&gitignore)) {
            Ok(metadata) => metadata.file_type(),
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(read(error)),
        };
        let entry = if kind.is_symlink() {
            Entry::Symlink
        } else if kind.is_file() {
            Entry::File
        } else {
            continue;
        };
        if !entries.iter().any(|(path, _)| *path == gitignore) {
            entries.push((gitignore, entry));
        }
    }
    let reached = reached
        .lock()
        .map(|reached| reached.clone())
        .map_err(|_| read(invalid_reference()))?;
    Ok((entries, reached))
}

/// Whether the shipped package directory `relative` holds a skipped entry at
/// a package root inside it, so watching it whole would rerun the script for
/// build output.
fn holds_skipped(root: &Path, relative: &Path, packages: &[PathBuf]) -> io::Result<bool> {
    for entry in fs::read_dir(root.join(relative))? {
        let entry = entry?;
        let child = relative.join(entry.file_name());
        if skipped(relative, &entry.file_name().to_string_lossy(), packages) {
            return Ok(true);
        }
        if entry.file_type()?.is_dir() && holds_skipped(root, &child, packages)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The watches for one outermost shipped package: the directory itself, or its
/// children (recursively) when it holds a `target`, `.worktrees` or `.git`.
fn package_watches(
    root: &Path,
    directory: &Path,
    packages: &[PathBuf],
    watched: &mut Vec<PathBuf>,
) -> io::Result<()> {
    if !holds_skipped(root, directory, packages)? {
        watched.push(directory.to_path_buf());
        return Ok(());
    }
    let mut children = Vec::new();
    for entry in fs::read_dir(root.join(directory))? {
        let entry = entry?;
        if skipped(directory, &entry.file_name().to_string_lossy(), packages) {
            continue;
        }
        children.push((directory.join(entry.file_name()), entry.file_type()?));
    }
    children.sort_by(|left, right| left.0.cmp(&right.0));
    for (child, kind) in children {
        if kind.is_dir() {
            package_watches(root, &child, packages, watched)?;
        } else {
            watched.push(child);
        }
    }
    Ok(())
}

/// Lexically resolve a relative symlink `target` against its link's directory
/// `base` (both relative to the root): `Some` path inside the root (empty for
/// the root itself), or `None` when it climbs out of the root.
fn within_root(base: &Path, target: &Path) -> Option<PathBuf> {
    let mut resolved = base.to_path_buf();
    for part in target.components() {
        match part {
            Component::Normal(name) => resolved.push(name),
            Component::CurDir => {}
            Component::ParentDir => {
                if !resolved.pop() {
                    return None;
                }
            }
            Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    Some(resolved)
}

/// The compatibility inventory of one build.
#[derive(Debug)]
pub struct Inventory {
    /// The dev-only workspace packages the walk and watches leave out; tests
    /// only.
    #[cfg(test)]
    pub dev_only: Vec<PathBuf>,
    /// Root-relative rebuild watches ([`watched_paths`] adds the fixed ones).
    pub watched: Vec<PathBuf>,
    /// Every hashed entry in hash order, relative to the root (tests only: the
    /// build script needs the digest, not the list).
    #[cfg(test)]
    pub inputs: Vec<PathBuf>,
    /// The source identity.
    pub source: [u8; 32],
}

/// Hash one entry with its kind, framed relative path and exact bytes.
fn hash_input(
    hasher: &mut blake3::Hasher,
    kind: u8,
    relative: &Path,
    bytes: &[u8],
) -> io::Result<()> {
    let relative = framed(relative)?;
    if relative.contains(['\n', '\r']) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid build input path",
        ));
    }
    hasher.update(&[kind]);
    hasher.update(&(relative.len() as u64).to_le_bytes());
    hasher.update(relative.as_bytes());
    hasher.update(&(bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
    Ok(())
}

/// Walk and hash the source tree, over-approximating what the binary embeds.
///
/// Inside each shipped package every file is hashed with no ignore rules
/// (only `.git`, and `target`/`.worktrees` at a package root, are left out),
/// because tracked-but-ignored compiled sources exist there. Outside them,
/// every file the `.gitignore` files present keep (and every such
/// `.gitignore` itself, always) is hashed with git's own
/// semantics at every depth, and a symlink is hashed by its target text; the
/// dev-only workspace packages (members outside the shipped closure), `.git`,
/// and the root `target` and `.worktrees` are left out.
///
/// Raw checks fail closed instead of modelling Rust: a shipped package may not
/// lie under an excluded path (a dev-only package, `target`, `.worktrees`,
/// `.git` or an ignored path); its target roots must stay inside it; no non-test
/// file of a shipped package, and no non-test `.rs` file outside the packages,
/// may contain a dev-only package's directory name followed by a separator;
/// a symlink inside a shipped package fails; and a symlink outside them whose
/// lexically resolved target (inside the root) is not an inventoried path or a
/// directory holding one fails. Every failure names a recovery watch.
pub fn inventory(root: &Path, owner: &Path) -> Result<Inventory, InventoryFailure> {
    let packages = shipped_packages(root, owner)?;
    let crates = || [PathBuf::from("crates")];
    let dev_only = dev_only_packages(root, &packages)
        .map_err(|error| InventoryFailure::new(FailureCategory::Closure, error, crates()))?;
    let outer = outermost(&packages);
    let reference = |extra: PathBuf| {
        InventoryFailure::new(FailureCategory::Reference, invalid_reference(), [extra])
    };
    for package in &packages {
        if package.components().any(|part| {
            matches!(
                part.as_os_str().to_str(),
                Some("target" | ".worktrees" | ".git")
            )
        }) || dev_only.iter().any(|dev| package.starts_with(dev))
        {
            return Err(reference(package.clone()));
        }
        checked_target_roots(root, package).map_err(|_| reference(package.join("Cargo.toml")))?;
    }

    let mut entries = Vec::new();
    for package in &outer {
        walk_package(root, package, &packages, &mut entries)?;
    }
    let (outside, reached) = walk_outside(root, &outer, &dev_only, &packages)?;
    if let Some(unreached) = outer.iter().find(|package| !reached.contains(package)) {
        // An ignored ancestor hid this shipped package from the walk.
        return Err(reference(unreached.clone()));
    }
    let outside_set: std::collections::BTreeSet<PathBuf> =
        outside.iter().map(|(path, _)| path.clone()).collect();
    entries.extend(outside.iter().cloned());
    entries.sort_by_cached_key(|(path, _)| framed(path).unwrap_or_default());

    let mut watched = Vec::new();
    for package in &outer {
        package_watches(root, package, &packages, &mut watched).map_err(|error| {
            InventoryFailure::new(FailureCategory::Read, error, [package.clone()])
        })?;
    }
    watched.extend(outside.iter().map(|(path, _)| path.clone()));
    if watched
        .iter()
        .any(|path| path.to_string_lossy().contains(['\n', '\r']))
    {
        return Err(InventoryFailure::new(
            FailureCategory::Read,
            io::Error::new(io::ErrorKind::InvalidData, "invalid build input path"),
            crates(),
        ));
    }
    let fail = |category, error, extra: PathBuf| {
        InventoryFailure::new(
            category,
            error,
            watched.iter().cloned().chain(std::iter::once(extra)),
        )
    };
    let fragments: Vec<Vec<u8>> = dev_only
        .iter()
        .filter_map(|package| package.file_name().and_then(OsStr::to_str))
        .flat_map(|name| [format!("{name}/"), format!("{name}\\")])
        .map(String::into_bytes)
        .collect();
    // An inventoried path, a directory holding one, or a shipped package.
    let known = |target: &Path| {
        outside_set
            .range(target.to_path_buf()..)
            .next()
            .is_some_and(|first| first.starts_with(target))
            || packages
                .iter()
                .any(|package| target.starts_with(package) || package.starts_with(target))
    };

    let mut hasher = blake3::Hasher::new();
    hasher.update(b"aiperf.distributed.build-source.v4\0");
    #[cfg(test)]
    let mut inputs = Vec::new();
    for (relative, entry) in &entries {
        let read = |error| fail(FailureCategory::Read, error, relative.clone());
        match entry {
            Entry::File => {
                let bytes = fs::read(root.join(relative)).map_err(read)?;
                let owner = packages
                    .iter()
                    .filter(|package| relative.starts_with(package))
                    .max_by_key(|package| package.components().count());
                let scanned = match owner {
                    Some(package) => relative
                        .strip_prefix(package)
                        .is_ok_and(|inside| !test_only(inside)),
                    None => {
                        relative.extension().is_some_and(|ext| ext == "rs") && !test_only(relative)
                    }
                };
                if scanned
                    && fragments.iter().any(|fragment| {
                        bytes
                            .windows(fragment.len())
                            .any(|window| window == fragment.as_slice())
                    })
                {
                    return Err(fail(
                        FailureCategory::Reference,
                        invalid_reference(),
                        relative.clone(),
                    ));
                }
                hash_input(&mut hasher, 0, relative, &bytes).map_err(read)?;
            }
            Entry::Symlink => {
                let target = fs::read_link(root.join(relative)).map_err(read)?;
                let text = target.to_str().ok_or_else(|| {
                    read(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "non-UTF-8 symlink target",
                    ))
                })?;
                // Inside the root, the link must land on something inventoried;
                // a target outside the root is the documented limitation.
                let inside = if target.is_absolute() {
                    target.strip_prefix(root).ok().map(Path::to_path_buf)
                } else {
                    let mut parent = relative.clone();
                    parent.pop();
                    within_root(&parent, &target)
                };
                // The root itself holds every excluded region, so a link to it
                // is never "known".
                if let Some(inside) = inside
                    && (inside.as_os_str().is_empty() || !known(&inside))
                {
                    return Err(fail(
                        FailureCategory::Reference,
                        invalid_reference(),
                        relative.clone(),
                    ));
                }
                hash_input(&mut hasher, 1, relative, text.as_bytes()).map_err(read)?;
            }
        }
        #[cfg(test)]
        inputs.push(relative.clone());
    }
    Ok(Inventory {
        #[cfg(test)]
        dev_only,
        watched,
        #[cfg(test)]
        inputs,
        source: *hasher.finalize().as_bytes(),
    })
}

/// The rebuild watches as absolute paths: the fixed roots, then `entries`
/// (from [`Inventory::watched`], or a failure's recovery watch).
pub fn watched_paths(root: &Path, entries: &[PathBuf]) -> Vec<PathBuf> {
    let mut watched = vec![
        root.join("crates/aiperf/build.rs"),
        root.join("Cargo.toml"),
        root.join("Cargo.lock"),
        root.join(".cargo"),
    ];
    for entry in entries {
        let entry = root.join(entry);
        if !watched.contains(&entry) {
            watched.push(entry);
        }
    }
    watched
}

/// Hash the exact dependency resolution separately from source inventory. Git
/// dependencies such as Velo are pinned here by their resolved revision.
pub fn lockfile_identity(root: &Path) -> io::Result<[u8; 32]> {
    let bytes = fs::read(root.join("Cargo.lock"))?;
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"aiperf.distributed.build-lock.v1\0");
    hasher.update(&bytes);
    Ok(*hasher.finalize().as_bytes())
}

const ABSENT_ROOT_WARNING: &str = "distributed source and lockfile identity unavailable without AIPERF_BUILD_SOURCE_ROOT; join compatibility must reject unknown identity";
const LOCKFILE_UNAVAILABLE_WARNING: &str =
    "distributed lockfile identity unavailable; join compatibility must reject unknown identity";

/// Source and lockfile stamps for one build, with the Cargo directives that go with them.
pub struct SourceStamps {
    pub source: [u8; 32],
    pub lockfile: [u8; 32],
    pub provenance: &'static str,
    /// Cargo warnings; each means join compatibility must reject the unknown identity.
    pub warnings: Vec<&'static str>,
    /// Paths whose change must rerun the build script.
    pub watched: Vec<PathBuf>,
}

/// Select the stamps a build embeds from the optional `AIPERF_BUILD_SOURCE_ROOT`.
///
/// An absent variable is the external-dependency case: Cargo does not load a
/// dependency repository's `.cargo/config.toml`, and no root is discovered by
/// parent traversal, so the stamps are the zero `unavailable` identity that join
/// admission rejects. A supplied root is validated and any root-validation error
/// propagates; it never becomes unavailable stamps. Failures reading the source
/// inventory or lockfile after validation still yield unavailable stamps, with
/// the failure's recovery watches.
pub fn source_stamps(root_input: Option<&OsStr>, manifest_dir: &Path) -> io::Result<SourceStamps> {
    let Some(input) = root_input else {
        return Ok(SourceStamps {
            source: [0; 32],
            lockfile: [0; 32],
            provenance: "unavailable",
            warnings: vec![ABSENT_ROOT_WARNING],
            watched: Vec::new(),
        });
    };
    let root = owning_source_root(input, manifest_dir)?;
    let root = root.as_path();
    let owner = absolute_route(manifest_dir, true)?
        .strip_prefix(root)
        .map_err(|_| invalid_root())?
        .to_path_buf();
    let mut warnings = Vec::new();
    let (source, provenance, watched) = match inventory(root, &owner) {
        Ok(inventory) => (
            inventory.source,
            "workspace_source_inventory_v1",
            watched_paths(root, &inventory.watched),
        ),
        Err(failure) => {
            warnings.push(failure.category.warning());
            ([0; 32], "unavailable", watched_paths(root, &failure.watch))
        }
    };
    let lockfile = lockfile_identity(root).unwrap_or_else(|_| {
        warnings.push(LOCKFILE_UNAVAILABLE_WARNING);
        [0; 32]
    });
    Ok(SourceStamps {
        source,
        lockfile,
        provenance,
        warnings,
        // Directory watches include newly added sources, not just files present at the
        // previous build. Generated Cargo targets live outside these source roots.
        watched,
    })
}

/// Hash feature names and package version, deliberately excluding the target architecture.
pub fn feature_identity(version: &str, mut features: Vec<String>) -> [u8; 32] {
    features.sort();
    features.dedup();
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"aiperf.distributed.build-features.v1\0");
    for value in std::iter::once(version.to_owned()).chain(features) {
        hasher.update(&(value.len() as u64).to_le_bytes());
        hasher.update(value.as_bytes());
    }
    *hasher.finalize().as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    const OWNER: &str = "crates/aiperf";

    fn write(root: &Path, relative: &str, text: &str) {
        let path = root.join(relative);
        fs::create_dir_all(path.parent().expect("parent")).expect("fixture directory");
        fs::write(path, text).expect("fixture file");
    }

    /// A workspace whose owner reaches `engine` (an optional workspace
    /// dependency), `core` (transitively, through a relative path), `engine/leaf`
    /// (nested inside `engine`), `leafdep` (reachable only through the nested
    /// `engine/leaf` manifest) and `macros` (a target-specific build
    /// dependency); `mock` and `helpers` are dev-dependencies only.
    fn fixture() -> tempfile::TempDir {
        let root = tempfile::tempdir_in(std::env::temp_dir().canonicalize().expect("temp base"))
            .expect("temporary build inputs");
        let path = root.path();
        fs::create_dir(path.join("contracts")).expect("contracts directory");
        write(
            path,
            "Cargo.toml",
            "[workspace]\nmembers = [\"crates/aiperf\", \"crates/core\", \"crates/engine\", \
             \"crates/macros\", \"crates/mock\", \"crates/helpers\"]\n\
             [workspace.dependencies]\nfixture-engine = { path = \"crates/engine\" }\n\
             fixture-mock = { path = \"crates/mock\" }\nserde = \"1\"\n",
        );
        write(path, "Cargo.lock", "version = 4\n");
        write(
            path,
            "crates/aiperf/Cargo.toml",
            "[package]\nname = \"aiperf\"\n\
             [dependencies]\nfixture-engine = { workspace = true, optional = true }\n\
             serde.workspace = true\n\
             [target.'cfg(unix)'.build-dependencies]\nfixture-macros = { path = \"../macros\" }\n\
             [dev-dependencies]\nfixture-mock.workspace = true\n\
             fixture-helpers = { path = \"../helpers\" }\n",
        );
        write(
            path,
            "crates/engine/Cargo.toml",
            "[package]\nname = \"fixture-engine\"\n\
             [dependencies]\nfixture-core = { path = \"../core\" }\n\
             fixture-leaf = { path = \"leaf\" }\n",
        );
        for package in [
            "aiperf",
            "core",
            "engine",
            "engine/leaf",
            "leafdep",
            "macros",
            "mock",
            "helpers",
        ] {
            if !matches!(package, "aiperf" | "engine" | "engine/leaf") {
                write(
                    path,
                    &format!("crates/{package}/Cargo.toml"),
                    &format!(
                        "[package]\nname = \"fixture-{}\"\n",
                        package.replace('/', "-")
                    ),
                );
            }
            write(
                path,
                &format!("crates/{package}/src/lib.rs"),
                "pub const VALUE: u8 = 1;\n",
            );
        }
        write(
            path,
            "crates/engine/leaf/Cargo.toml",
            "[package]\nname = \"fixture-engine-leaf\"\n\
             [dependencies]\nfixture-leafdep = { path = \"../../leafdep\" }\n",
        );
        write(path, "contracts/wire.json", "{\"version\":1}\n");
        write(path, "deploy/crd.yaml", "kind: CustomResourceDefinition\n");
        write(path, "crates/aiperf/assets/app.js", "export const a = 1;\n");
        write(path, "docs/guide.md", "# Guide\n");
        write(
            path,
            ".gitignore",
            "/artifacts/\nnode_modules/\n*.log\n__pycache__/\n.cache/*\n!.cache/keep\n",
        );
        root
    }

    fn packages(root: &Path) -> Vec<PathBuf> {
        shipped_packages(root, Path::new(OWNER)).expect("shipped closure")
    }

    fn scan(root: &Path) -> Result<Inventory, InventoryFailure> {
        inventory(root, Path::new(OWNER))
    }

    fn identity(root: &Path) -> [u8; 32] {
        scan(root).expect("inventory").source
    }

    fn stamps(root: &Path) -> SourceStamps {
        source_stamps(Some(root.as_os_str()), &root.join(OWNER)).expect("a valid root")
    }

    #[test]
    fn shipped_closure_follows_normal_and_build_edges_only() {
        let root = fixture();
        assert_eq!(
            packages(root.path()),
            [
                "crates/aiperf",
                "crates/core",
                "crates/engine",
                "crates/engine/leaf",
                "crates/leafdep",
                "crates/macros"
            ]
            .map(PathBuf::from)
            .to_vec()
        );
        assert_eq!(
            scan(root.path()).expect("inventory").dev_only,
            ["crates/helpers", "crates/mock"]
                .map(PathBuf::from)
                .to_vec()
        );
    }

    #[test]
    fn dev_only_package_edits_leave_the_identity_unchanged() {
        let root = fixture();
        let initial = identity(root.path());
        for package in ["mock", "helpers"] {
            write(
                root.path(),
                &format!("crates/{package}/src/lib.rs"),
                "pub const VALUE: u8 = 2;\n",
            );
            write(
                root.path(),
                &format!("crates/{package}/assets/new.js"),
                "\n",
            );
        }
        assert_eq!(initial, identity(root.path()));
    }

    #[test]
    fn shipped_sources_assets_templates_and_docs_change_the_identity() {
        for file in [
            "crates/aiperf/src/lib.rs",
            "crates/core/src/lib.rs",
            "crates/engine/leaf/src/lib.rs",
            "crates/leafdep/src/lib.rs",
            "crates/macros/src/lib.rs",
            "crates/aiperf/assets/app.js",
            "deploy/crd.yaml",
            "docs/guide.md",
            "contracts/wire.json",
            "README.md",
        ] {
            let root = fixture();
            let initial = identity(root.path());
            write(root.path(), file, "changed\n");
            assert_ne!(initial, identity(root.path()), "{file}");
        }
    }

    #[test]
    fn build_output_vcs_and_ignored_top_level_entries_are_not_inputs() {
        let first = fixture();
        let second = fixture();
        for file in [
            "target/debug/out.rs",
            "crates/engine/target/debug/generated.rs",
            ".git/HEAD",
            ".worktrees/other/x.rs",
            "artifacts/run/profile_export.json",
            "node_modules/pkg/index.js",
            "run.log",
            "tests/__pycache__/x.pyc",
            "docs/deep/__pycache__/y.pyc",
            "docs/deep/notes.log",
            ".cache/local.json",
        ] {
            write(second.path(), file, "different\n");
        }
        assert_eq!(identity(first.path()), identity(second.path()));
        // `/artifacts/` is anchored: a nested `artifacts` directory is kept.
        write(second.path(), "docs/artifacts/kept.md", "kept\n");
        assert_ne!(identity(first.path()), identity(second.path()));
    }

    #[test]
    fn a_linked_worktree_git_pointer_is_not_an_input() {
        let gitless = fixture();
        let first = fixture();
        let second = fixture();
        write(
            first.path(),
            ".git",
            "gitdir: /checkouts/a/.git/worktrees/one\n",
        );
        write(
            second.path(),
            ".git",
            "gitdir: /elsewhere/b/.git/worktrees/two\n",
        );
        let expected = identity(gitless.path());
        assert_eq!(expected, identity(first.path()));
        assert_eq!(expected, identity(second.path()));
    }

    #[cfg(unix)]
    #[test]
    fn a_line_break_in_any_walked_or_watched_name_fails_closed() {
        // An empty top-level directory: no file of it is hashed. The walk
        // rejects any entry name with a line break, files and directories
        // alike, before a watch list is formed, so none can reach a directive.
        let root = fixture();
        fs::create_dir(root.path().join("\ncargo:rustc-cfg=injected")).expect("directory");
        let failure = scan(root.path()).expect_err("line break in a watched name");
        assert_eq!(failure.category, FailureCategory::Read);
        let stamps = stamps(root.path());
        assert_eq!(stamps.provenance, "unavailable");
        assert!(
            stamps
                .watched
                .iter()
                .all(|path| !path.to_string_lossy().contains(['\n', '\r']))
        );
        // A nested file: the walk rejects it too.
        let root = fixture();
        write(root.path(), "docs/a\rb.md", "x\n");
        assert!(scan(root.path()).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn a_literal_backslash_name_does_not_collide_with_a_nested_path() {
        let nested = fixture();
        let literal = fixture();
        write(nested.path(), "docs/a/b.md", "x\n");
        write(literal.path(), "docs/a\\b.md", "x\n");
        assert_ne!(identity(nested.path()), identity(literal.path()));
    }

    #[test]
    fn the_lockfile_is_stamped_separately() {
        let root = fixture();
        let initial = identity(root.path());
        let lock = lockfile_identity(root.path()).expect("lock identity");
        fs::write(root.path().join("Cargo.lock"), "version = 3\n").expect("changed lock");
        // The lockfile is an ordinary root file of the source walk as well.
        assert_ne!(initial, identity(root.path()));
        assert_ne!(
            lock,
            lockfile_identity(root.path()).expect("changed lock identity")
        );
    }

    #[test]
    fn relative_paths_are_part_of_the_identity() {
        let root = fixture();
        let initial = identity(root.path());
        fs::rename(
            root.path().join("contracts/wire.json"),
            root.path().join("contracts/other.json"),
        )
        .expect("rename fixture");
        assert_ne!(initial, identity(root.path()));
    }

    #[test]
    fn watches_cover_every_input_but_no_dev_only_package_or_build_output() {
        let root = fixture();
        write(root.path(), "crates/engine/target/debug/out", "x\n");
        write(root.path(), "artifacts/run.json", "{}\n");
        write(root.path(), "tests/__pycache__/x.pyc", "x\n");
        write(root.path(), ".cache/local.json", "{}\n");
        let inventory = scan(root.path()).expect("inventory");
        let watched = watched_paths(root.path(), &inventory.watched);
        for input in &inventory.inputs {
            let input = root.path().join(input);
            assert!(
                watched.iter().any(|path| input.starts_with(path)),
                "unwatched build input: {input:?}"
            );
        }
        for excluded in [
            "crates/mock",
            "crates/helpers",
            "crates/engine/target",
            "artifacts",
            ".git",
            "tests/__pycache__/x.pyc",
            ".cache/local.json",
        ] {
            let excluded = root.path().join(excluded);
            assert!(
                !watched
                    .iter()
                    .any(|path| path.starts_with(&excluded) || excluded.starts_with(path)),
                "{excluded:?}"
            );
        }
        // The engine fixture package holds a `target` directory, so it is
        // watched per child.
        assert!(watched.contains(&root.path().join("crates/engine/src")));
        assert!(watched.contains(&root.path().join("crates/core")));
    }

    #[test]
    fn a_target_root_outside_its_package_is_unavailable() {
        for table in [
            "[lib]\npath = \"../helpers/src/lib.rs\"\n",
            "[[bin]]\nname = \"x\"\npath = \"../mock/src/main.rs\"\n",
            "[package.metadata]\n[lib]\npath = \"/abs/lib.rs\"\n",
        ] {
            let root = fixture();
            write(
                root.path(),
                "crates/core/Cargo.toml",
                &format!("[package]\nname = \"fixture-core\"\n{table}"),
            );
            let failure = scan(root.path()).expect_err(table);
            assert_eq!(failure.category, FailureCategory::Reference, "{table}");
            assert!(
                failure
                    .watch
                    .contains(&PathBuf::from("crates/core/Cargo.toml"))
            );
        }
        let root = fixture();
        write(
            root.path(),
            "crates/core/Cargo.toml",
            "[package]\nname = \"fixture-core\"\nbuild = \"../helpers/build.rs\"\n",
        );
        let stamps = stamps(root.path());
        assert_eq!(stamps.provenance, "unavailable");
        assert_eq!(stamps.warnings, [FailureCategory::Reference.warning()]);
    }

    #[test]
    fn a_shipped_source_naming_a_dev_only_package_is_unavailable() {
        let root = fixture();
        write(
            root.path(),
            "crates/engine/src/lib.rs",
            "const A: &str = include_str!(\"../../helpers/data.txt\");\n",
        );
        let failure = scan(root.path()).expect_err("reference into helpers");
        assert_eq!(failure.category, FailureCategory::Reference);
        assert!(
            failure
                .watch
                .contains(&PathBuf::from("crates/engine/src/lib.rs"))
        );
        // The same text under a test-only directory is allowed.
        write(
            root.path(),
            "crates/engine/src/lib.rs",
            "pub const VALUE: u8 = 1;\n",
        );
        write(
            root.path(),
            "crates/engine/tests/support.rs",
            "const A: &str = include_str!(\"../../helpers/data.txt\");\n",
        );
        assert!(scan(root.path()).is_ok());
    }

    #[test]
    fn an_unresolvable_closure_yields_unavailable_stamps() {
        let root = fixture();
        write(
            root.path(),
            "crates/aiperf/Cargo.toml",
            "[package]\nname = \"aiperf\"\n[dependencies]\nfixture-absent = { path = \"../absent\" }\n",
        );
        let stamps = stamps(root.path());
        assert_eq!(stamps.source, [0; 32]);
        assert_ne!(stamps.lockfile, [0; 32]);
        assert_eq!(stamps.provenance, "unavailable");
        assert_eq!(stamps.warnings, [FailureCategory::Closure.warning()]);
        assert_eq!(
            stamps.watched,
            watched_paths(root.path(), &[PathBuf::from("crates/absent")])
        );
    }

    #[test]
    fn unresolvable_shipped_dependencies_fail_the_closure() {
        for dependency in [
            "fixture-missing = { workspace = true }",
            "fixture-escape = { path = \"../../../outside\" }",
            "fixture-absolute = { path = \"/outside\" }",
            "fixture-absent = { path = \"../absent\" }",
            "fixture-typed = { path = 7 }",
        ] {
            let root = fixture();
            write(
                root.path(),
                "crates/aiperf/Cargo.toml",
                &format!("[package]\nname = \"aiperf\"\n[dependencies]\n{dependency}\n"),
            );
            assert!(
                shipped_packages(root.path(), Path::new(OWNER)).is_err(),
                "{dependency}"
            );
        }
    }

    #[test]
    fn a_watch_path_with_a_line_break_is_dropped() {
        let failure = InventoryFailure::new(
            FailureCategory::Read,
            invalid_reference(),
            [
                PathBuf::from("a\nb"),
                PathBuf::from("c\rd"),
                PathBuf::from("ok"),
            ],
        );
        assert_eq!(failure.watch, [PathBuf::from("ok")]);
    }

    #[test]
    fn feature_order_is_irrelevant_but_feature_set_and_version_are_not() {
        let expected = feature_identity("1", vec!["MLFLOW".into(), "STREAMING".into()]);
        assert_eq!(
            expected,
            feature_identity(
                "1",
                vec!["STREAMING".into(), "MLFLOW".into(), "MLFLOW".into()]
            )
        );
        assert_ne!(expected, feature_identity("1", vec!["MLFLOW".into()]));
        assert_ne!(
            expected,
            feature_identity("2", vec!["MLFLOW".into(), "STREAMING".into()])
        );
    }

    #[cfg(unix)]
    #[test]
    fn symlinks_fail_inside_shipped_packages_and_hash_by_target_elsewhere() {
        let root = fixture();
        std::os::unix::fs::symlink(
            "/outside/source.rs",
            root.path().join("crates/engine/src/external.rs"),
        )
        .expect("fixture symlink");
        let failure = scan(root.path()).expect_err("symlink refused");
        assert_eq!(failure.category, FailureCategory::Reference);

        let root = fixture();
        write(root.path(), "LICENSE", "license\n");
        write(root.path(), "NOTICE", "notice\n");
        std::os::unix::fs::symlink("../LICENSE", root.path().join("deploy/LICENSE"))
            .expect("fixture symlink");
        let initial = identity(root.path());
        fs::remove_file(root.path().join("deploy/LICENSE")).expect("unlink");
        std::os::unix::fs::symlink("../NOTICE", root.path().join("deploy/LICENSE"))
            .expect("fixture symlink");
        assert_ne!(initial, identity(root.path()));

        // A link landing in an excluded region, or nowhere, fails closed.
        for target in [
            "../crates/mock/src/lib.rs",
            "../artifacts/run.json",
            "../target/debug/out",
            "../missing.txt",
            // The root itself holds every excluded region.
            "..",
        ] {
            let root = fixture();
            write(root.path(), "artifacts/run.json", "{}\n");
            write(root.path(), "target/debug/out", "x\n");
            std::os::unix::fs::symlink(target, root.path().join("deploy/link"))
                .expect("fixture symlink");
            let failure = scan(root.path()).expect_err(target);
            assert_eq!(failure.category, FailureCategory::Reference, "{target}");
        }
    }

    #[test]
    fn ignore_rules_apply_outside_packages_only() {
        // A tracked-but-ignored compiled source inside a package is hashed.
        let root = fixture();
        write(root.path(), "crates/engine/src/generated.log", "v1\n");
        let initial = identity(root.path());
        write(root.path(), "crates/engine/src/generated.log", "v2\n");
        assert_ne!(initial, identity(root.path()));
        // A nested `.gitignore` applies at its own depth outside packages.
        let first = fixture();
        let second = fixture();
        for root in [&first, &second] {
            write(root.path(), "docs/.gitignore", "*.tmp\n");
        }
        write(second.path(), "docs/sub/draft.tmp", "scratch\n");
        assert_eq!(identity(first.path()), identity(second.path()));
    }

    #[test]
    fn a_gitignore_is_always_an_input_even_one_that_ignores_itself() {
        let clean = fixture();
        let stray = fixture();
        // Ignores itself and the embedded CRD template beside it.
        write(stray.path(), "deploy/.gitignore", "*\n");
        assert_ne!(identity(clean.path()), identity(stray.path()));
        let inventory = scan(stray.path()).expect("inventory");
        let gitignore = PathBuf::from("deploy/.gitignore");
        assert!(inventory.inputs.contains(&gitignore));
        assert!(inventory.watched.contains(&gitignore));
        // Editing it changes the identity again.
        let before = identity(stray.path());
        write(stray.path(), "deploy/.gitignore", "*.yaml\n");
        assert_ne!(before, identity(stray.path()));
    }

    #[test]
    fn target_is_skipped_only_at_the_root_and_package_roots() {
        let root = fixture();
        write(
            root.path(),
            "crates/core/src/target/mod.rs",
            "pub const T: u8 = 1;\n",
        );
        let initial = identity(root.path());
        write(
            root.path(),
            "crates/core/src/target/mod.rs",
            "pub const T: u8 = 2;\n",
        );
        assert_ne!(initial, identity(root.path()));
    }

    #[test]
    fn a_shipped_package_under_an_excluded_path_is_unavailable() {
        for (dependency, package_dir) in [
            ("../helpers/shared", "crates/helpers/shared"),
            ("../../artifacts/pkg", "artifacts/pkg"),
            ("../core/target/pkg", "crates/core/target/pkg"),
        ] {
            let root = fixture();
            write(
                root.path(),
                &format!("{package_dir}/Cargo.toml"),
                "[package]\nname = \"fixture-nested\"\n",
            );
            write(root.path(), &format!("{package_dir}/src/lib.rs"), "\n");
            write(
                root.path(),
                "crates/aiperf/Cargo.toml",
                &format!(
                    "[package]\nname = \"aiperf\"\n[dependencies]\n\
                     fixture-nested = {{ path = \"{dependency}\" }}\n"
                ),
            );
            let failure = scan(root.path()).expect_err(dependency);
            assert_eq!(failure.category, FailureCategory::Reference, "{dependency}");
        }
    }

    #[test]
    fn dev_only_references_are_scanned_everywhere_but_test_directories() {
        // A non-test `.rs` outside the packages (a two-hop include target).
        let root = fixture();
        write(
            root.path(),
            "deploy/gen.rs",
            "const A: &str = include_str!(\"../crates/helpers/data.txt\");\n",
        );
        assert_eq!(
            scan(root.path()).expect_err("deploy/gen.rs").category,
            FailureCategory::Reference
        );
        // Test directories, and non-Rust files outside the packages, are exempt.
        let root = fixture();
        write(
            root.path(),
            "deploy/tests/gen.rs",
            "// crates/helpers/data.txt\n",
        );
        write(root.path(), "docs/notes.md", "see crates/helpers/README\n");
        assert!(scan(root.path()).is_ok());
        // A shipped package below the root `tests/` is judged from its own root.
        let root = fixture();
        write(
            root.path(),
            "tests/fixtures/ext/Cargo.toml",
            "[package]\nname = \"fixture-ext\"\n",
        );
        write(
            root.path(),
            "tests/fixtures/ext/src/lib.rs",
            "const A: &str = include_str!(\"../../../../crates/helpers/x\");\n",
        );
        write(
            root.path(),
            "crates/aiperf/Cargo.toml",
            "[package]\nname = \"aiperf\"\n[dependencies]\n\
             fixture-ext = { path = \"../../tests/fixtures/ext\" }\n",
        );
        assert_eq!(
            scan(root.path()).expect_err("tests/fixtures/ext").category,
            FailureCategory::Reference
        );
    }
}
