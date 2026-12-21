// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Synchronous, opt-in retention of synthetic CLI proof before temporary owners drop.
//!
//! The runner supplies a private existing destination and its source revision.
//! Artifacts and child streams retain original synthetic fixture bytes; provider
//! diagnostics redact credential fields and label every transformed location.
//! These are private test records, not a claim of secret-free publication material.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};

use aiperf_mock_server::request::capture::RequestCapture;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::RunResult;

pub(super) fn retain(
    result: &RunResult,
    selector: &str,
    arm: &str,
    dimensions: Value,
    providers: &[(&str, Vec<RequestCapture>)],
) -> io::Result<()> {
    retain_with_outcome(result, selector, arm, dimensions, providers, None)
}

pub(super) fn retain_shutdown(
    result: &RunResult,
    selector: &str,
    arm: &str,
    dimensions: Value,
    providers: &[(&str, Vec<RequestCapture>)],
    shutdown: Value,
    is_budget_exceeded: bool,
) -> io::Result<()> {
    retain_with_outcome(
        result,
        selector,
        arm,
        dimensions,
        providers,
        Some(json!({
            "status": if is_budget_exceeded { "shutdown-budget-exceeded" } else { "shutdown-budget-met" },
            "benchmark_acceptance": if is_budget_exceeded { "incomplete" } else { "not-established" },
            "shutdown": shutdown,
        })),
    )
}

fn retain_with_outcome(
    result: &RunResult,
    selector: &str,
    arm: &str,
    dimensions: Value,
    providers: &[(&str, Vec<RequestCapture>)],
    outcome: Option<Value>,
) -> io::Result<()> {
    let Some(root) = std::env::var_os("AIPERF_E2E_PROOF_DIR") else {
        return Ok(());
    };
    let root = PathBuf::from(root);
    let revision = std::env::var("AIPERF_E2E_PROOF_SOURCE_REVISION")
        .map_err(|_| invalid("proof capture requires the runner's full source revision"))?;
    capture_with_outcome(
        result, selector, arm, dimensions, providers, &root, &revision, outcome,
    )
}

#[cfg(test)]
fn capture(
    result: &RunResult,
    selector: &str,
    arm: &str,
    dimensions: Value,
    providers: &[(&str, Vec<RequestCapture>)],
    root: &Path,
    revision: &str,
) -> io::Result<()> {
    capture_with_outcome(
        result, selector, arm, dimensions, providers, root, revision, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn capture_with_outcome(
    result: &RunResult,
    selector: &str,
    arm: &str,
    dimensions: Value,
    providers: &[(&str, Vec<RequestCapture>)],
    root: &Path,
    revision: &str,
    outcome: Option<Value>,
) -> io::Result<()> {
    validate_root(root)?;
    if std::fs::canonicalize(root)?.starts_with(std::fs::canonicalize(&result.artifacts.dir)?) {
        return Err(invalid(
            "proof destination cannot be inside its artifact input tree",
        ));
    }
    if revision.len() != 40 || !revision.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(invalid(
            "proof source revision must be forty hexadecimal digits",
        ));
    }
    let stdout = result
        .stdout_bytes
        .as_deref()
        .ok_or_else(|| invalid("proof requires original child stdout bytes"))?;
    let stderr = result
        .stderr_bytes
        .as_deref()
        .ok_or_else(|| invalid("proof requires original child stderr bytes"))?;
    // Keep incomplete captures too: a failure is evidence, never an excuse to
    // delete bytes or publish a complete manifest for a partial copy.
    let directory = tempfile::Builder::new()
        .prefix("cli-proof-")
        .tempdir_in(root)?
        .keep();
    let mut inventory = Vec::new();
    let artifacts = directory.join("artifacts");
    std::fs::create_dir(&artifacts)?;
    copy_tree(
        &result.artifacts.dir,
        &artifacts,
        Path::new(""),
        &mut inventory,
    )?;
    write_bytes(&directory.join("stdout.bin"), stdout)?;
    write_bytes(&directory.join("stderr.bin"), stderr)?;
    write_bytes(
        &directory.join("stderr-display.txt"),
        result.stderr.as_bytes(),
    )?;
    let (provider_views, redactions) = provider_snapshots(providers);
    let provider_bytes = serde_json::to_vec_pretty(&provider_views)?;
    write_bytes(&directory.join("providers.json"), &provider_bytes)?;
    let manifest = json!({
        "schema_version": 2,
        "selector": selector,
        "arm": arm,
        "dimensions": dimensions,
        "harness_outcome": outcome,
        "source_revision_from_runner": revision,
        "source_binding_authority": "runner; this helper does not verify a Git checkout",
        "native_executable": executable(&PathBuf::from(super::exec_binary()))?,
        "libtest_executable": executable(&std::env::current_exe()?)?,
        "child": {
            "exit_code": result.exit_code,
            "stdout": {"path": "stdout.bin", "bytes": stdout.len(), "sha256": hash(stdout)},
            "stderr": {"path": "stderr.bin", "bytes": stderr.len(), "sha256": hash(stderr)},
            "stderr_display": {"path": "stderr-display.txt", "sha256": hash(result.stderr.as_bytes()), "scope": "UTF-8 display plus any harness deadline annotation; not original child bytes"},
        },
        "provider_capture": {
            "path": "providers.json", "sha256": hash(&provider_bytes),
            "clock": "one shared monotonic origin: earliest retained request across every provider",
            "arrival_ns_encoding": "unsigned decimal string; origin is null when no requests were retained",
            "scope": "credential-redacted diagnostic view of actual bounded provider snapshots; not an original-byte or eviction-free complete-history claim",
            "body_capture": "body_captured is false when Content-Length is malformed or differs from the captured byte count, null when Content-Length is absent, and true only for a valid matching length; body_byte_exact is null unless body_captured is true",
            "redactions": redactions,
            "redaction_addressing": "path is a JSON Pointer in providers.json; decoded_json_pointer, when present, addresses JSON decoded from the stored body byte array",
            "policy": "owning sensitive-header and extra-input-key classifiers; numeric provider generation limits preserved; URL credentials redacted; nonempty undecodable or duplicate-key bodies withheld",
        },
        "artifacts": inventory,
    });
    write_bytes(
        &directory.join("manifest.json"),
        &serde_json::to_vec_pretty(&manifest)?,
    )?;
    eprintln!("AIPERF_E2E_PROOF_CAPTURE {}", directory.display());
    Ok(())
}

fn provider_snapshots(providers: &[(&str, Vec<RequestCapture>)]) -> (Vec<Value>, Vec<Value>) {
    let origin = providers
        .iter()
        .flat_map(|(_, captures)| captures.iter().map(|capture| capture.received_at))
        .min();
    let mut redactions = Vec::new();
    let snapshots = providers.iter().enumerate().map(|(provider_index, (name, captures))| {
        let requests: Vec<_> = captures.iter().enumerate().map(|(request_index, capture)| {
            let path = format!("/{provider_index}/requests/{request_index}");
            let headers: Vec<_> = capture.headers.iter().enumerate().map(|(index, (name, value))| {
                let value = if aiperf_core::model::exchange::redact::is_sensitive_header_name(name) {
                    redactions.push(json!({"path": format!("{path}/headers/{index}/1"), "reason": "sensitive-header-value"}));
                    aiperf_core::model::exchange::redact::REDACTED_VALUE.as_bytes().to_vec()
                } else {
                    value.clone()
                };
                (name, value)
            }).collect();
            let body = provider_body_view(&capture.body, &format!("{path}/body"), &mut redactions);
            let body_captured = capture.header("Content-Length").map(|value| {
                std::str::from_utf8(value)
                    .ok()
                    .and_then(|value| value.parse::<usize>().ok())
                    .is_some_and(|declared| declared == capture.body.len())
            });
            let body_byte_exact = body_captured
                .filter(|captured| *captured)
                .map(|_| body == capture.body);
            json!({
                "method": capture.method,
                "route": capture.route,
                "headers": headers,
                "body_captured": body_captured,
                "body_byte_exact": body_byte_exact,
                "body": body,
                "arrival_ns": origin.map(|origin| capture.received_at.duration_since(origin).as_nanos().to_string()),
            })
        }).collect();
        json!({"name": name, "requests": requests})
    }).collect();
    (snapshots, redactions)
}

fn provider_body_view(bytes: &[u8], path: &str, redactions: &mut Vec<Value>) -> Vec<u8> {
    if bytes.is_empty() {
        return Vec::new();
    }
    let parsed = std::str::from_utf8(bytes).ok().and_then(|text| {
        if aiperf_core::model::exchange::redact::json_has_duplicate_keys(text) {
            None
        } else {
            serde_json::from_str::<Value>(text).ok()
        }
    });
    let Some(mut value) = parsed else {
        redactions.push(json!({"path": path, "reason": "opaque-or-duplicate-key-body"}));
        return aiperf_core::model::exchange::redact::REDACTED_VALUE
            .as_bytes()
            .to_vec();
    };
    let mut body_redactions = Vec::new();
    redact_body_fields(&mut value, "", &mut body_redactions);
    if body_redactions.is_empty() {
        bytes.to_vec()
    } else {
        for mut redaction in body_redactions {
            let decoded_pointer = redaction["path"].take();
            redaction["path"] = json!(path);
            redaction["decoded_json_pointer"] = decoded_pointer;
            redaction["address_space"] = json!("decoded-body-json");
            redactions.push(redaction);
        }
        serde_json::to_vec(&value).expect("serialize redacted provider diagnostic JSON")
    }
}

fn redact_body_fields(value: &mut Value, path: &str, redactions: &mut Vec<Value>) {
    match value {
        Value::Object(fields) => {
            for (key, value) in fields {
                let path = format!("{path}/{}", key.replace('~', "~0").replace('/', "~1"));
                // These fixed provider fields are numeric generation limits,
                // not open credential bags despite containing `token`.
                let generation_limit = matches!(
                    key.as_str(),
                    "max_tokens" | "min_tokens" | "max_output_tokens" | "max_completion_tokens"
                ) && value.as_u64().is_some();
                if !generation_limit
                    && aiperf_core::model::exchange::redact::is_sensitive_extra_input_key(key)
                {
                    *value = Value::String(
                        aiperf_core::model::exchange::redact::REDACTED_VALUE.to_owned(),
                    );
                    redactions.push(json!({"path": path, "reason": "sensitive-body-field"}));
                } else {
                    redact_body_fields(value, &path, redactions);
                }
            }
        }
        Value::Array(values) => {
            for (index, value) in values.iter_mut().enumerate() {
                redact_body_fields(value, &format!("{path}/{index}"), redactions);
            }
        }
        Value::String(text) => {
            let redacted = aiperf_core::model::exchange::redact::redact_url(text);
            if redacted != *text {
                *text = redacted;
                redactions.push(json!({"path": path, "reason": "credential-url"}));
            }
        }
        _ => {}
    }
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn validate_root(root: &Path) -> io::Result<()> {
    if !root.is_absolute() {
        return Err(invalid(
            "proof destination must be an existing absolute directory",
        ));
    }
    for ancestor in root.ancestors() {
        let metadata = std::fs::symlink_metadata(ancestor)?;
        if !metadata.is_dir() || metadata.file_type().is_symlink() {
            return Err(invalid(
                "proof destination ancestors must be real directories",
            ));
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let metadata = std::fs::metadata(root)?;
        if metadata.permissions().mode() & 0o077 != 0
            || metadata.uid() != unsafe { libc::geteuid() }
        {
            return Err(invalid(
                "proof destination must be private and owned by the current user",
            ));
        }
    }
    Ok(())
}

fn open_file(path: &Path) -> io::Result<File> {
    let metadata = std::fs::symlink_metadata(path)?;
    if !metadata.is_file() || metadata.file_type().is_symlink() {
        return Err(invalid("proof input must be a regular non-symlink file"));
    }
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC);
    }
    let file = options.open(path)?;
    if !file.metadata()?.is_file() {
        return Err(invalid("proof input must be a regular file"));
    }
    Ok(file)
}

fn copy_tree(
    source: &Path,
    destination: &Path,
    relative: &Path,
    inventory: &mut Vec<Value>,
) -> io::Result<()> {
    let metadata = std::fs::symlink_metadata(source)?;
    if !metadata.is_dir() || metadata.file_type().is_symlink() {
        return Err(invalid("artifact input must be a real directory"));
    }
    let mut entries = std::fs::read_dir(source)?.collect::<io::Result<Vec<_>>>()?;
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let path = entry.path();
        let relative = relative.join(entry.file_name());
        let target = destination.join(entry.file_name());
        let kind = entry.file_type()?;
        if kind.is_dir() {
            std::fs::create_dir(&target)?;
            copy_tree(&path, &target, &relative, inventory)?;
        } else if kind.is_file() {
            let mut source = open_file(&path)?;
            let mut output = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&target)?;
            let mut hasher = Sha256::new();
            let mut count = 0u64;
            let mut buffer = [0u8; 64 * 1024];
            loop {
                let size = source.read(&mut buffer)?;
                if size == 0 {
                    break;
                }
                output.write_all(&buffer[..size])?;
                hasher.update(&buffer[..size]);
                count += size as u64;
            }
            output.sync_all()?;
            inventory.push(json!({"path": relative, "bytes": count, "sha256": format!("{:x}", hasher.finalize())}));
        } else {
            return Err(invalid(
                "artifact symlinks and special files cannot be retained",
            ));
        }
    }
    Ok(())
}

fn write_bytes(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Content identity of one observed file, keying the executable digest memo.
/// On unix the change time cannot be rewound by user-level calls, so a
/// *differing* identity always proves the file changed. The reverse needs a
/// precondition: write-path timestamps are cached per timer tick, so a
/// rewrite landing within the same tick as the observation can leave the
/// change time unadvanced, and a store through a writable shared mapping
/// (MAP_SHARED) changes bytes without touching mtime or ctime at all. The
/// precise guarantee is therefore: a matching identity means the content is
/// byte-identical to what the memo observed unless the file was rewritten
/// within one timestamp tick of the observation or written through a shared
/// mapping. The bound executables are build outputs that nothing rewrites
/// or maps writable during a capture. Windows has no change time and its
/// timestamps can be backdated, so there the binding is only as strong as
/// the filesystem clock.
#[derive(Clone, Copy, PartialEq, Eq)]
struct FileIdentity {
    device: u64,
    file_id: u64,
    len: u64,
    modified: (i64, i64),
    changed: (i64, i64),
}

impl FileIdentity {
    #[cfg(unix)]
    fn of(metadata: &std::fs::Metadata) -> Self {
        use std::os::unix::fs::MetadataExt;
        Self {
            device: metadata.dev(),
            file_id: metadata.ino(),
            len: metadata.len(),
            modified: (metadata.mtime(), metadata.mtime_nsec()),
            changed: (metadata.ctime(), metadata.ctime_nsec()),
        }
    }

    #[cfg(windows)]
    fn of(metadata: &std::fs::Metadata) -> Self {
        use std::os::windows::fs::MetadataExt;
        let written = metadata.last_write_time() as i64;
        Self {
            device: 0,
            file_id: metadata.creation_time(),
            len: metadata.len(),
            modified: (written, 0),
            changed: (written, 0),
        }
    }
}

struct ExecutableDigest {
    identity: FileIdentity,
    bytes: u64,
    sha256: String,
}

/// Per-process memo of observed executable digests keyed by path. Every
/// capture binds the native binary and this libtest binary, each hundreds of
/// MiB, and repeated captures in one process otherwise pay a full software
/// SHA-256 pass over both again. An entry is served only when the file's
/// current identity equals the observed one, so a file replaced or rewritten
/// through filesystem calls is always re-hashed rather than served a stale
/// digest (see [`FileIdentity`] for the shared-mapping boundary).
static EXECUTABLE_DIGESTS: LazyLock<Mutex<HashMap<PathBuf, ExecutableDigest>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn executable(path: &Path) -> io::Result<Value> {
    let metadata = std::fs::symlink_metadata(path)?;
    if !metadata.is_file() || metadata.file_type().is_symlink() {
        return Err(invalid("proof input must be a regular non-symlink file"));
    }
    let identity = FileIdentity::of(&metadata);
    {
        let cache = EXECUTABLE_DIGESTS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(cached) = cache.get(path)
            && cached.identity == identity
        {
            return Ok(json!({"path": path, "bytes": cached.bytes, "sha256": cached.sha256}));
        }
    }
    let mut file = open_file(path)?;
    // The path could have raced to a different inode between the identity
    // observation and the open: an ancestor directory swap changes which file
    // the path resolves to without touching either child's change time. Only
    // a descriptor-level check ties this read to the observed identity.
    let opened = FileIdentity::of(&file.metadata()?);
    let mut hasher = Sha256::new();
    let mut count = 0u64;
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let size = file.read(&mut buffer)?;
        if size == 0 {
            break;
        }
        hasher.update(&buffer[..size]);
        count += size as u64;
    }
    let sha256 = format!("{:x}", hasher.finalize());
    // Memoize only when the opened descriptor is the observed inode and the
    // path still resolves to it after the read. A file that raced the read
    // yields a digest of other or mixed bytes: report it in this manifest, as
    // the unmemoized pass did, but never serve it again. A replacement after
    // these checks is not re-verified before the manifest is written; the
    // unmemoized pass had the same exposure, since its digest also binds the
    // observed bytes, not the path's later content.
    let stable = opened == identity
        && std::fs::symlink_metadata(path).is_ok_and(|after| {
            after.is_file()
                && !after.file_type().is_symlink()
                && FileIdentity::of(&after) == identity
        });
    if stable {
        EXECUTABLE_DIGESTS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(
                path.to_path_buf(),
                ExecutableDigest {
                    identity,
                    bytes: count,
                    sha256: sha256.clone(),
                },
            );
    }
    Ok(json!({"path": path, "bytes": count, "sha256": sha256}))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn private_dir(directory: tempfile::TempDir) -> tempfile::TempDir {
        #[cfg(unix)]
        {
            use std::os::unix::fs::{MetadataExt, PermissionsExt};
            std::fs::set_permissions(directory.path(), std::fs::Permissions::from_mode(0o700))
                .unwrap();
            let metadata = std::fs::metadata(directory.path()).unwrap();
            assert_eq!(metadata.permissions().mode() & 0o777, 0o700);
            assert_eq!(metadata.uid(), unsafe { libc::geteuid() });
        }
        directory
    }

    #[test]
    fn artifact_copy_preserves_binary_bytes_and_sorted_hash_inventory() {
        let source = private_dir(tempfile::tempdir().unwrap());
        let destination = private_dir(tempfile::tempdir().unwrap());
        std::fs::create_dir(source.path().join("nested")).unwrap();
        let bytes = b"PAR1\0\xfforiginal bytes\0PAR1";
        std::fs::write(source.path().join("nested/records.parquet"), bytes).unwrap();
        std::fs::write(source.path().join("raw.jsonl"), b"{\"uuid\":\"actual\"}\n").unwrap();
        let mut inventory = Vec::new();
        copy_tree(
            source.path(),
            destination.path(),
            Path::new(""),
            &mut inventory,
        )
        .unwrap();
        assert_eq!(
            std::fs::read(destination.path().join("nested/records.parquet")).unwrap(),
            bytes
        );
        assert_eq!(inventory[0]["path"], "nested/records.parquet");
        assert_eq!(inventory[0]["sha256"], hash(bytes));
        assert_eq!(inventory[0]["bytes"], bytes.len());
        assert_eq!(inventory[1]["path"], "raw.jsonl");
        assert!(
            copy_tree(
                source.path(),
                destination.path(),
                Path::new(""),
                &mut Vec::new()
            )
            .is_err(),
            "existing proof files must never be overwritten"
        );
    }

    #[test]
    fn credential_fields_are_redacted_and_recursive_roots_are_refused() {
        let source = private_dir(tempfile::tempdir().unwrap());
        let destination = private_dir(tempfile::tempdir().unwrap());
        let result = RunResult {
            exit_code: 1,
            stdout: "original stdout".into(),
            stderr: "original stderr".into(),
            stdout_bytes: Some(b"original stdout".to_vec()),
            stderr_bytes: Some(b"original stderr".to_vec()),
            artifacts: super::super::ArtifactReader {
                dir: source.path().to_owned(),
            },
        };
        for header in aiperf_core::model::exchange::redact::SENSITIVE_HEADER_NAMES
            .iter()
            .copied()
            .chain([
                "X-Api-Key",
                "X-Goog-Api-Key",
                "X-Acme-Token",
                "x-custom-credential",
            ])
        {
            let request = RequestCapture {
                method: "POST".into(),
                route: "/v1/chat/completions".into(),
                headers: vec![(header.into(), b"fixture-not-a-secret".to_vec())],
                body: Vec::new(),
                received_at: std::time::Instant::now(),
            };
            let (snapshots, redactions) = provider_snapshots(&[("primary", vec![request])]);
            assert_eq!(
                snapshots[0]["requests"][0]["headers"],
                json!([[
                    header,
                    aiperf_core::model::exchange::redact::REDACTED_VALUE
                        .as_bytes()
                        .to_vec()
                ]])
            );
            assert_eq!(redactions.len(), 1);
            assert_eq!(redactions[0]["path"], "/0/requests/0/headers/0/1");
            assert_eq!(
                Value::Array(snapshots).pointer(redactions[0]["path"].as_str().unwrap()),
                Some(&json!(
                    aiperf_core::model::exchange::redact::REDACTED_VALUE
                        .as_bytes()
                        .to_vec()
                ))
            );
            assert_eq!(std::fs::read_dir(destination.path()).unwrap().count(), 0);
        }
        let body = br#"{"api_key":"fixture-value","max_tokens":7,"min_tokens":1,"max_output_tokens":9,"max_completion_tokens":8,"nested":{"X-Acme-Token":123},"items":[{"api_key":"fixture-value"}],"credential/~":"fixture-value","url":"https://example.test/?api_key=fixture-value"}"#;
        let mut redactions = Vec::new();
        let view_bytes = provider_body_view(body, "/body", &mut redactions);
        let view: Value = serde_json::from_slice(&view_bytes).unwrap();
        assert_eq!(
            view["api_key"],
            aiperf_core::model::exchange::redact::REDACTED_VALUE
        );
        assert_eq!(
            view["nested"]["X-Acme-Token"],
            aiperf_core::model::exchange::redact::REDACTED_VALUE
        );
        for (key, expected) in [
            ("max_tokens", 7),
            ("min_tokens", 1),
            ("max_output_tokens", 9),
            ("max_completion_tokens", 8),
        ] {
            assert_eq!(view[key], expected);
        }
        assert!(!view["url"].as_str().unwrap().contains("fixture-value"));
        assert_eq!(redactions.len(), 5);
        let stored = json!({"body": view_bytes});
        let pointers: std::collections::BTreeSet<_> = redactions
            .iter()
            .map(|redaction| {
                assert_eq!(redaction["path"], "/body");
                assert_eq!(redaction["address_space"], "decoded-body-json");
                let bytes: Vec<u8> = serde_json::from_value(
                    stored
                        .pointer(redaction["path"].as_str().unwrap())
                        .unwrap()
                        .clone(),
                )
                .unwrap();
                let decoded: Value = serde_json::from_slice(&bytes).unwrap();
                let pointer = redaction["decoded_json_pointer"].as_str().unwrap();
                assert!(
                    decoded
                        .pointer(pointer)
                        .unwrap()
                        .as_str()
                        .unwrap()
                        .contains(aiperf_core::model::exchange::redact::REDACTED_VALUE)
                );
                pointer
            })
            .collect();
        assert_eq!(
            pointers,
            [
                "/api_key",
                "/nested/X-Acme-Token",
                "/items/0/api_key",
                "/credential~1~0",
                "/url"
            ]
            .into_iter()
            .collect()
        );
        for opaque in [
            b"\0\xff".as_slice(),
            br#"{"api_key":"first","api_key":"second"}"#.as_slice(),
        ] {
            assert_eq!(
                provider_body_view(opaque, "/body", &mut Vec::new()),
                aiperf_core::model::exchange::redact::REDACTED_VALUE.as_bytes()
            );
        }
        let complete_destination = private_dir(tempfile::tempdir().unwrap());
        let body = b"{ \"max_tokens\": 1 }\n".to_vec();
        let content_length = body.len().to_string().into_bytes();
        let request = RequestCapture {
            method: "POST".into(),
            route: "/v1/chat/completions".into(),
            headers: vec![
                ("X-Session-Affinity".into(), b"fixture-lineage".to_vec()),
                ("x-correlation-id".into(), b"fixture-lineage".to_vec()),
                ("Content-Length".into(), content_length),
            ],
            body,
            received_at: std::time::Instant::now(),
        };
        capture(
            &result,
            "unit-fixture",
            "redacted-view",
            json!({}),
            &[("primary", vec![request])],
            complete_destination.path(),
            &"a".repeat(40),
        )
        .unwrap();
        let complete = std::fs::read_dir(complete_destination.path())
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let manifest: Value =
            serde_json::from_slice(&std::fs::read(complete.join("manifest.json")).unwrap())
                .unwrap();
        assert_eq!(manifest["schema_version"], 2);
        assert_eq!(
            manifest["provider_capture"]["redactions"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            std::fs::read(complete.join("stdout.bin")).unwrap(),
            b"original stdout"
        );
        let providers: Value =
            serde_json::from_slice(&std::fs::read(complete.join("providers.json")).unwrap())
                .unwrap();
        assert_eq!(
            providers[0]["requests"][0]["headers"][0][1],
            json!(
                aiperf_core::model::exchange::redact::REDACTED_VALUE
                    .as_bytes()
                    .to_vec()
            )
        );
        assert_eq!(
            providers[0]["requests"][0]["headers"][1][1],
            json!(b"fixture-lineage".to_vec())
        );
        assert_eq!(providers[0]["requests"][0]["body_captured"], true);
        assert_eq!(providers[0]["requests"][0]["body_byte_exact"], true);
        assert!(manifest["harness_outcome"].is_null());
        let failed_destination = private_dir(tempfile::tempdir().unwrap());
        std::fs::write(source.path().join("partial.bin"), b"\0\xffpartial").unwrap();
        let outcome = json!({
            "status": "shutdown-budget-exceeded",
            "benchmark_acceptance": "incomplete",
            "shutdown": {"budget_ns": "3000000000", "budget_elapsed_ns": "4000000000"},
        });
        capture_with_outcome(
            &result,
            "unit-fixture",
            "retain",
            json!({"exact_fold": "0"}),
            &[],
            failed_destination.path(),
            &"a".repeat(40),
            Some(outcome.clone()),
        )
        .unwrap();
        let failed = std::fs::read_dir(failed_destination.path())
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let failed_manifest: Value =
            serde_json::from_slice(&std::fs::read(failed.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(failed_manifest["harness_outcome"], outcome);
        assert_eq!(failed_manifest["arm"], "retain");
        assert_eq!(failed_manifest["dimensions"], json!({"exact_fold": "0"}));
        assert_eq!(
            std::fs::read(failed.join("stdout.bin")).unwrap(),
            b"original stdout"
        );
        assert_eq!(
            std::fs::read(failed.join("stderr.bin")).unwrap(),
            b"original stderr"
        );
        assert_eq!(
            std::fs::read(failed.join("artifacts/partial.bin")).unwrap(),
            b"\0\xffpartial"
        );
        assert!(
            capture(
                &result,
                "selector",
                "arm",
                json!({}),
                &[],
                destination.path(),
                "bad-revision"
            )
            .is_err()
        );
        assert_eq!(std::fs::read_dir(destination.path()).unwrap().count(), 0);
        let nested = private_dir(tempfile::tempdir_in(source.path()).unwrap());
        for root in [source.path(), nested.path()] {
            let before = std::fs::read_dir(root).unwrap().count();
            assert!(
                capture(
                    &result,
                    "selector",
                    "arm",
                    json!({}),
                    &[],
                    root,
                    &"a".repeat(40),
                )
                .is_err(),
                "proof cannot copy its own destination"
            );
            assert_eq!(std::fs::read_dir(root).unwrap().count(), before);
        }
    }

    #[test]
    fn providers_keep_actual_bytes_and_one_common_origin() {
        let origin = std::time::Instant::now();
        let body = b"{ \"max_tokens\": 1, \"messages\": [] }\n".to_vec();
        let content_length = body.len().to_string().into_bytes();
        let primary = RequestCapture {
            method: "POST".into(),
            route: "/v1/chat/completions".into(),
            headers: vec![
                ("x-request-id".into(), b"original-id".to_vec()),
                ("Content-Length".into(), content_length),
            ],
            body,
            received_at: origin + std::time::Duration::from_nanos(17),
        };
        let mut secondary = primary.clone();
        secondary.received_at = origin;
        let expected_headers = primary.headers.clone();
        let (snapshots, redactions) =
            provider_snapshots(&[("primary", vec![primary]), ("secondary", vec![secondary])]);
        assert!(redactions.is_empty());
        assert_eq!(snapshots[0]["requests"][0]["arrival_ns"], "17");
        assert_eq!(snapshots[1]["requests"][0]["arrival_ns"], "0");
        assert_eq!(
            snapshots[0]["requests"][0]["body"],
            json!(b"{ \"max_tokens\": 1, \"messages\": [] }\n".to_vec())
        );
        assert_eq!(snapshots[0]["requests"][0]["body_captured"], true);
        assert_eq!(snapshots[0]["requests"][0]["body_byte_exact"], true);
        assert_eq!(
            snapshots[0]["requests"][0]["headers"],
            json!(expected_headers)
        );
        assert_eq!(
            provider_snapshots(&[("empty", Vec::new())]).0[0]["requests"],
            json!([])
        );
    }

    #[test]
    fn content_length_mismatch_is_not_an_exact_empty_body() {
        for body in [Vec::new(), b"partial".to_vec()] {
            let request = RequestCapture {
                method: "POST".into(),
                route: "/v1/chat/completions".into(),
                headers: vec![("Content-Length".into(), b"138".to_vec())],
                body,
                received_at: std::time::Instant::now(),
            };
            let (snapshots, _) = provider_snapshots(&[("head-only", vec![request])]);
            let request = &snapshots[0]["requests"][0];
            assert_eq!(request["body_captured"], false);
            assert!(request["body_byte_exact"].is_null());
        }
        for headers in [
            Vec::new(),
            vec![("Content-Length".into(), b"not-a-length".to_vec())],
        ] {
            let has_content_length = !headers.is_empty();
            let request = RequestCapture {
                method: "POST".into(),
                route: "/v1/chat/completions".into(),
                headers,
                body: Vec::new(),
                received_at: std::time::Instant::now(),
            };
            let (snapshots, _) = provider_snapshots(&[("unknown-body", vec![request])]);
            let request = &snapshots[0]["requests"][0];
            if has_content_length {
                assert_eq!(request["body_captured"], false);
            } else {
                assert!(request["body_captured"].is_null());
            }
            assert!(request["body_byte_exact"].is_null());
        }
    }

    #[cfg(unix)]
    #[test]
    fn artifact_symlinks_and_nonprivate_destinations_are_refused() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let source = private_dir(tempfile::tempdir().unwrap());
        let destination = private_dir(tempfile::tempdir().unwrap());
        symlink("/etc/passwd", source.path().join("linked")).unwrap();
        assert!(
            copy_tree(
                source.path(),
                destination.path(),
                Path::new(""),
                &mut Vec::new()
            )
            .is_err()
        );
        std::fs::set_permissions(destination.path(), std::fs::Permissions::from_mode(0o755))
            .unwrap();
        assert!(validate_root(destination.path()).is_err());
        assert_eq!(std::fs::read_dir(destination.path()).unwrap().count(), 0);
    }

    #[test]
    fn executable_digests_are_rehashed_when_file_identity_changes() {
        let directory = private_dir(tempfile::tempdir().unwrap());
        let file = directory.path().join("executable-fixture.bin");
        // Fixed, distinct modification times keep the identity change
        // deterministic even on filesystems with coarse timestamp granularity.
        let write = |bytes: &[u8], secs: u64| {
            std::fs::write(&file, bytes).unwrap();
            std::fs::File::options()
                .write(true)
                .open(&file)
                .unwrap()
                .set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(secs))
                .unwrap();
        };
        write(b"first-content!", 1000);
        let first = executable(&file).unwrap();
        assert_eq!(first["sha256"], hash(b"first-content!"));
        assert_eq!(first["bytes"], 14);
        // An unchanged file returns the same observation.
        assert_eq!(executable(&file).unwrap(), first);
        // A same-length rewrite has a different identity and is re-hashed,
        // never served the memoized digest.
        write(b"second-content", 2000);
        let second = executable(&file).unwrap();
        assert_eq!(second["sha256"], hash(b"second-content"));
        assert_ne!(second["sha256"], first["sha256"]);
        // A same-length rewrite that restores the cached modification time is
        // still re-hashed: only the change time distinguishes it, so this leg
        // fails against a memo whose key omits the change time. Write-path
        // timestamps are cached per timer tick and can fail to advance
        // between back-to-back writes, so rewrite until the change time has
        // observably moved; the assertion is deterministic once it has.
        // Unix-only: the windows identity arm has no change time to isolate.
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let ctime = || {
                let metadata = std::fs::metadata(&file).unwrap();
                (metadata.ctime(), metadata.ctime_nsec())
            };
            let observed = ctime();
            let mut advanced = false;
            for _ in 0..10_000 {
                write(b"third-content!", 2000);
                if ctime() != observed {
                    advanced = true;
                    break;
                }
            }
            assert!(advanced, "filesystem change time never advanced");
            let third = executable(&file).unwrap();
            assert_eq!(third["sha256"], hash(b"third-content!"));
            assert_ne!(third["sha256"], second["sha256"]);
        }
        // A rename replacement carries a new inode even with the timestamp
        // preserved, so it is re-hashed too.
        let replacement = directory.path().join("replacement.bin");
        std::fs::write(&replacement, b"replaced-file!").unwrap();
        std::fs::File::options()
            .write(true)
            .open(&replacement)
            .unwrap()
            .set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(2000))
            .unwrap();
        std::fs::rename(&replacement, &file).unwrap();
        let fourth = executable(&file).unwrap();
        assert_eq!(fourth["sha256"], hash(b"replaced-file!"));
        // A removed file errors instead of serving the memoized digest.
        std::fs::remove_file(&file).unwrap();
        assert!(executable(&file).is_err());
    }
}
