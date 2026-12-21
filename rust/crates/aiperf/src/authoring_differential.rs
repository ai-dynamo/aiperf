// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Differential-equivalence harness for profile authoring.
//!
//! Every test compilation that goes through `compile_profile_argv` is a corpus
//! case. With `AIPERF_AUTHORING_DIFFERENTIAL_DIR` set, each case records a
//! stable key — the argv with existing files replaced by their normalized
//! content digest, plus the ambient `AIPERF_*` environment — and the digest
//! of its normalized outcome: the base run request, every scheduled static
//! coordinate × trial request, one adaptive suggestion request, and the
//! compilation's non-plan outputs (or the error chain). The full outcome is
//! written next to the record so a mismatch can be diffed.
//!
//! The authoring differential tool folds a record directory into the
//! committed baseline and compares later recordings against it. The key is
//! derived from argv rather than from `ProfileArgs`, so it is independent of
//! how the authoring arguments are represented internally.

use std::io::Write as _;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};

/// Record directory; unset disables recording entirely. Tests that spawn the
/// test binary as a child process must scrub this variable from the child's
/// environment (see `scrub_recording_env`): a child inherits it and would
/// append its own compilations to the shared record file.
pub(crate) const RECORD_DIR_ENV: &str = "AIPERF_AUTHORING_DIFFERENTIAL_DIR";

/// Serializes appends to the shared record file across test threads. This is
/// an in-process lock only; cross-process integrity comes from the single
/// `write_all` append in `record` (below), not from this mutex.
static RECORD_LOCK: Mutex<()> = Mutex::new(());

/// Remove the recording variable from a spawned test child so only the
/// spawning process contributes records.
#[cfg(test)]
pub(crate) fn scrub_recording_env(
    command: &mut std::process::Command,
) -> &mut std::process::Command {
    command.env_remove(RECORD_DIR_ENV)
}

fn record_dir() -> Option<&'static Path> {
    static DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| std::env::var_os(RECORD_DIR_ENV).map(Into::into))
        .as_deref()
}

/// Replace host-specific roots (the temp directory entry and the repository
/// checkout) so the same case keys and digests identically on every run and
/// in every checkout.
pub(crate) fn normalize_text(text: &str) -> String {
    static PATTERNS: OnceLock<Vec<(regex::Regex, &'static str)>> = OnceLock::new();
    let patterns = PATTERNS.get_or_init(|| {
        let temp = std::env::temp_dir();
        let temp = temp.to_string_lossy();
        let temp = temp.trim_end_matches('/');
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .nth(2)
            .expect("crates/aiperf has a repository root");
        // The count above is a claim about this crate's depth, and the
        // expectation this function builds is derived from the same value, so
        // a wrong resolve would still compare equal and the test would pass.
        // Assert the location instead: a move that changes the depth
        // fails here rather than normalizing against something that is not the
        // repository root.
        assert!(
            std::fs::read_to_string(repo_root.join("Cargo.toml"))
                .map(|text| text.lines().any(|line| line.trim() == "[workspace]"))
                .unwrap_or(false),
            "{} is not the workspace root",
            repo_root.display()
        );
        let repo = repo_root.to_string_lossy().into_owned();
        // Sweep directory fragments encode source paths. Only tempfile's
        // random root component is scratch; retain the encoded separator and
        // every child component so different authored files stay different.
        // Match only at a fragment boundary (optionally after its axis-name
        // prefix), never inside a longer encoded, non-temporary source path.
        let encoded_temp =
            aiperf_workloads::resolve::config::materialize::static_directory_fragment(
                &std::env::temp_dir().join(".tmp").to_string_lossy(),
            );
        vec![
            (
                regex::Regex::new(&regex::escape(&repo)).expect("repo pattern"),
                "<REPO>",
            ),
            (
                regex::Regex::new(&format!(
                    "(^|[^A-Za-z0-9%_.-])([A-Za-z0-9_.-]+_)?{}[A-Za-z0-9]{{6}}(%2F|%5C)",
                    regex::escape(&encoded_temp)
                ))
                .expect("encoded temp pattern"),
                "$1$2<TMP>$3",
            ),
            (
                regex::Regex::new(&format!("{}/[^/\\s\"'\\\\]+", regex::escape(temp)))
                    .expect("temp pattern"),
                "<TMP>",
            ),
        ]
    });
    let mut text = text.to_owned();
    for (pattern, replacement) in patterns {
        text = pattern.replace_all(&text, *replacement).into_owned();
    }
    text
}

fn digest(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

fn normalized_file_digest(path: &Path) -> Option<String> {
    let bytes = std::fs::read(path).ok()?;
    Some(digest(
        normalize_text(&String::from_utf8_lossy(&bytes)).as_bytes(),
    ))
}

/// The digest of every other regular file beside `path` when it lives in a
/// temp directory: a test document may reference its siblings (plot
/// envelopes, datasets, user files), which then belong to the case.
fn temp_sibling_digest(path: &Path) -> Option<String> {
    let parent = path.parent()?;
    if !parent.starts_with(std::env::temp_dir()) || parent == std::env::temp_dir() {
        return None;
    }
    let entries = match std::fs::read_dir(parent) {
        Ok(entries) => entries,
        Err(error) => {
            if error.kind() != std::io::ErrorKind::NotFound {
                tracing::warn!(directory = %parent.display(), %error, "failed to list authoring differential siblings");
            }
            return None;
        }
    };
    let mut siblings: Vec<(String, String)> = entries
        .filter_map(|entry| match entry {
            Ok(entry) => Some(entry),
            Err(error) => {
                tracing::warn!(directory = %parent.display(), %error, "failed to read authoring differential sibling entry");
                None
            }
        })
        .map(|entry| entry.path())
        .filter(|sibling| sibling.as_path() != path && sibling.is_file())
        .take(256)
        .filter_map(|sibling| {
            let name = sibling.file_name()?.to_string_lossy().into_owned();
            Some((name, normalized_file_digest(&sibling)?))
        })
        .collect();
    siblings.sort();
    Some(digest(format!("{siblings:?}").as_bytes()))
}

/// One argv token's key form: an existing regular file becomes its name, the
/// digest of its normalized content, and (in a temp directory) the digest of
/// its siblings; anything else is the normalized token.
fn key_token(token: &str) -> String {
    let (prefix, value) = match token.split_once('=') {
        Some((flag, value)) if flag.starts_with("--") => (format!("{flag}="), value),
        _ => (String::new(), token),
    };
    let path = Path::new(value);
    if !value.is_empty()
        && path.is_file()
        && let Some(content) = normalized_file_digest(path)
    {
        let name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        // `tempfile` names (`.tmpAbC123`) are random per run.
        let name = if name.starts_with(".tmp") {
            "<TMPFILE>".to_owned()
        } else {
            name
        };
        let siblings = temp_sibling_digest(path)
            .map(|siblings| format!("+{siblings}"))
            .unwrap_or_default();
        return format!("{prefix}file:{name}:{content}{siblings}");
    }
    normalize_text(token)
}

fn case_key(argv: &[String]) -> (String, Vec<String>) {
    let tokens: Vec<String> = argv.iter().map(|token| key_token(token)).collect();
    // Only the variables compilation reads: other tests mutate unrelated
    // `AIPERF_*` process state concurrently, which would make the key racy.
    let mut environment: Vec<(String, String)> =
        aiperf_workloads::resolve::options::config::env::config_env_fields()
            .map(|field| field.env_var)
            .chain(["AIPERF_RNG_BACKEND", "AIPERF_METRICS_SKETCH"])
            .filter_map(|name| {
                std::env::var(name)
                    .ok()
                    .map(|value| (name.to_owned(), normalize_text(&value)))
            })
            .collect();
    environment.sort();
    let material = json!({ "argv": tokens, "env": environment });
    (digest(material.to_string().as_bytes()), tokens)
}

/// Run one compilation and, when the harness is enabled, record its
/// outcome. The key is taken before compiling: compilation may write beside
/// its inputs, which would otherwise change the sibling digest.
pub(crate) fn observe<T>(
    argv: &[String],
    compile: impl FnOnce() -> T,
    outcome: impl FnOnce(&T) -> Value,
) -> T {
    let Some(dir) = record_dir() else {
        return compile();
    };
    let (key, tokens) = case_key(argv);
    let compiled = compile();
    record(dir, key, tokens, &outcome(&compiled));
    compiled
}

fn record(dir: &Path, key: String, tokens: Vec<String>, outcome: &Value) {
    let outcome = normalize_text(&outcome.to_string());
    let outcome_digest = digest(outcome.as_bytes());
    let test = std::thread::current().name().unwrap_or("").to_owned();
    let _guard = RECORD_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let outcomes = dir.join("outcomes");
    std::fs::create_dir_all(&outcomes).expect("create differential outcome directory");
    let outcome_path = outcomes.join(format!("{outcome_digest}.json"));
    if !outcome_path.exists() {
        std::fs::write(&outcome_path, &outcome).expect("write differential outcome");
    }
    let line = json!({
        "key": key,
        "digest": outcome_digest,
        "test": test,
        "argv": tokens,
    });
    let mut records = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("records.jsonl"))
        .expect("open differential record file");
    // Spawned test children inherit RECORD_DIR_ENV and append to the same
    // file; the in-process lock cannot serialize them. Append the whole line
    // in a single `write_all`: with O_APPEND the kernel keeps one write(2)
    // contiguous, so concurrent processes cannot interleave a record.
    let mut line = line.to_string().into_bytes();
    line.push(b'\n');
    records
        .write_all(&line)
        .expect("append differential record");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compile one corpus case through the recorded test entry point on a
    /// wide stack. The result is not asserted: errors are outcomes too.
    fn compile_case(argv: Vec<String>) {
        // Compilation reads the ambient Config-v2 environment layer; hold the
        // lock per case so the corpus does not serialize the whole suite.
        let _guard = crate::test_env::CONFIG_ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        std::thread::Builder::new()
            .name("authoring-differential-corpus".to_owned())
            .stack_size(16 * 1024 * 1024)
            .spawn(move || {
                crate::profile::compile_profile_argv_for_corpus(&argv);
            })
            .expect("spawn corpus compilation")
            .join()
            .expect("corpus compilation does not panic");
    }

    fn manifest_path(relative: &str) -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join(relative)
    }

    /// The mixed corpus: every shipped template, plain and driven
    /// through a static sweep, a search recipe, and a variant; and every
    /// default-configuration oracle scenario.
    #[test]
    fn mixed_corpus_compiles_through_the_recorded_entry_point() {
        let mut templates: Vec<_> = std::fs::read_dir(manifest_path("templates"))
            .expect("read templates")
            .map(|entry| entry.expect("template entry").path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "yaml"))
            .collect();
        templates.sort();
        assert!(!templates.is_empty());
        for template in &templates {
            let config = template.to_string_lossy().into_owned();
            let base = vec!["--config".to_owned(), config];
            compile_case(base.clone());
            for extra in [
                &["--concurrency", "2,4"][..],
                &["--request-rate", "1.5,3"],
                &["--search-recipe", "concurrency-ramp"],
                &[
                    "--variant",
                    "low:concurrency=2",
                    "--variant",
                    "high:concurrency=8",
                ],
                &[
                    "--search-space",
                    "concurrency:1,16:int",
                    "--search-max-iterations",
                    "3",
                ],
            ] {
                let mut argv = base.clone();
                argv.extend(extra.iter().map(|token| (*token).to_owned()));
                compile_case(argv);
            }
        }

        let fixtures = manifest_path("tests/e2e/fixtures/default_config_oracle");
        let manifest: Value = serde_json::from_slice(
            &std::fs::read(fixtures.join("scenarios.json")).expect("read scenarios"),
        )
        .expect("parse scenarios");
        let trace = fixtures
            .join("mooncake.jsonl")
            .to_string_lossy()
            .into_owned();
        let files = tempfile::tempdir().expect("scenario tempdir");
        let artifact_dir = files
            .path()
            .join("artifacts")
            .to_string_lossy()
            .into_owned();
        let apply = |text: &str| {
            text.replace("{tokenizer}", "gpt2")
                .replace("{trace}", &trace)
                .replace("{url}", "http://127.0.0.1:9")
                .replace("{artifact_dir}", &artifact_dir)
        };
        for scenario in manifest["scenarios"].as_array().expect("scenario list") {
            let name = scenario["name"].as_str().expect("scenario name");
            let mut argv = Vec::new();
            match scenario["yaml"].as_str() {
                Some(yaml) => {
                    let config = files.path().join(format!("{name}.yaml"));
                    std::fs::write(&config, apply(yaml)).expect("write scenario yaml");
                    argv.extend([
                        "--config".to_owned(),
                        config.to_string_lossy().into_owned(),
                        "--tokenizer".to_owned(),
                        "gpt2".to_owned(),
                    ]);
                }
                None => argv.extend(["--url".to_owned(), "http://127.0.0.1:9".to_owned()]),
            }
            argv.extend(
                scenario["cli"]
                    .as_array()
                    .expect("scenario cli")
                    .iter()
                    .map(|token| apply(token.as_str().expect("cli token"))),
            );
            argv.extend(["--artifact-dir".to_owned(), artifact_dir.clone()]);
            compile_case(argv);
        }
    }

    #[test]
    fn temp_and_repository_roots_normalize() {
        let temp = std::env::temp_dir().join(".tmpAbC123").join("config.yaml");
        let text = format!("path: {}", temp.display());
        assert_eq!(normalize_text(&text), "path: <TMP>/config.yaml");
        let repo_file = concat!(env!("CARGO_MANIFEST_DIR"), "/templates/minimal.yaml");
        assert_eq!(
            normalize_text(repo_file),
            "<REPO>/crates/aiperf/templates/minimal.yaml"
        );
    }

    #[test]
    fn encoded_temp_roots_normalize_without_erasing_source_differences() {
        let fragment = |root: &str, file: &str| {
            let path = std::env::temp_dir().join(root).join(file);
            format!(
                "prompt_{}",
                aiperf_workloads::resolve::config::materialize::static_directory_fragment(
                    &path.to_string_lossy()
                )
            )
        };
        let first = fragment(".tmpAbC123", "first.txt");
        let another_root = fragment(".tmpXyZ789", "first.txt");
        let another_file = fragment(".tmpXyZ789", "second.txt");
        let normalized = normalize_text(&first);
        assert_eq!(normalized, normalize_text(&another_root));
        assert!(normalized.starts_with("prompt_<TMP>"));
        assert!(normalized.ends_with("first.txt"));
        assert_ne!(normalized, normalize_text(&another_file));
        assert_ne!(
            normalized,
            normalize_text(&fragment(".tmpNotRandom", "first.txt")),
            "an authored non-scratch directory must not alias a tempfile root"
        );
        let ordinary = "prompt_%2Fdatasets%2Ffirst.txt";
        assert_eq!(normalize_text(ordinary), ordinary);
        let nested_first = first.replacen("prompt_", "prompt_%2Fdatasets", 1);
        let nested_other = another_root.replacen("prompt_", "prompt_%2Fdatasets", 1);
        assert_eq!(normalize_text(&nested_first), nested_first);
        assert_eq!(normalize_text(&nested_other), nested_other);
        assert_ne!(normalize_text(&nested_first), normalize_text(&nested_other));
        assert_eq!(
            normalize_text(&format!("artifacts/{first}")),
            normalize_text(&format!("artifacts/{another_root}")),
            "a real coordinate fragment also normalizes inside an artifact path"
        );
    }

    #[test]
    fn existing_files_key_by_normalized_content() {
        let first = tempfile::tempdir().expect("tempdir");
        let second = tempfile::tempdir().expect("tempdir");
        let body = |dir: &Path| format!("input: {}/rows.jsonl\n", dir.display());
        std::fs::write(first.path().join("a.yaml"), body(first.path())).expect("write");
        std::fs::write(second.path().join("b.yaml"), body(second.path())).expect("write");
        let first_token = key_token(&first.path().join("a.yaml").to_string_lossy());
        let second_token = key_token(&format!(
            "--config={}",
            second.path().join("b.yaml").display()
        ));
        assert!(first_token.starts_with("file:a.yaml:"));
        assert_ne!(second_token, format!("--config={first_token}"));
        assert_eq!(
            second_token
                .split_once(':')
                .map(|(_, rest)| rest.split(':').nth(1)),
            first_token
                .split_once(':')
                .map(|(_, rest)| rest.split(':').nth(1)),
            "same normalized content digests identically"
        );
        assert_eq!(key_token("--model"), "--model");
    }
}
