// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native CLI-to-engine proof of the private disposition ledger.
//!
//! Each test launches the real `aiperf` binary as an external launcher would:
//! it grants an inherited ledger file and a bootstrap pipe, then writes the
//! bootstrap after spawning, naming the exact kernel process it started. The
//! parent validates the grant and hands it to its `--execute-v2` engine child
//! through the private descriptor boundary. Assertions read the raw ledger and
//! the ordinary public artifacts and reconcile them independently.

#![cfg(target_os = "linux")]

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::os::fd::AsRawFd;
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Command, Stdio};

use serde_json::Value;

use crate::common::{
    DEFAULT_MODEL, MockServer, RunResult, exec_binary, spawn_running_profile, tuned_mock_config,
};

const LEDGER_FD_ENV: &str = "AIPERF_PRIVATE_DISPOSITION_LEDGER_FD";
const BOOTSTRAP_FD_ENV: &str = "AIPERF_PRIVATE_DISPOSITION_BOOTSTRAP_FD";
const RECEIPT_CANARY: &str = "receipt-canary-7f3a";

/// How the launcher misbehaves, if at all.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Launch {
    /// A correct grant.
    Valid,
    /// No grant at all: an ordinary profile.
    Disabled,
    /// The bootstrap names a different start time for the launched process.
    WrongProcess,
    /// The bootstrap names a different executable digest.
    WrongExecutable,
    /// Only the ledger variable is set.
    LedgerOnly,
    /// The ledger variable names stdout.
    StdioLedger,
}

struct Launched {
    result: RunResult,
    launched_pid: u32,
    ledger: String,
}

/// Arguments that end the profiling phase by duration with zero grace, so
/// requests still in flight at the deadline are phase-cancelled (discarded)
/// while earlier ones complete (recorded).
fn profile_args(mock: &MockServer, artifact_dir: &Path) -> Vec<String> {
    format!(
        "profile --model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --request-rate 100 --arrival-pattern constant --request-count 400 \
         --concurrency 2 --workers-max 1 --benchmark-duration 2 \
         --benchmark-grace-period 0 --synthetic-input-tokens-mean 8 \
         --output-tokens-mean 4 --tokenizer builtin --export-level raw --ui none",
        mock.url
    )
    .split_whitespace()
    .map(str::to_owned)
    .chain([
        "--artifact-dir".to_owned(),
        artifact_dir.display().to_string(),
    ])
    .collect()
}

fn sha256_hex(path: &Path) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(std::fs::read(path).expect("read the aiperf executable"))
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// Independently parse `/proc/<pid>/stat` field 22 (start ticks) and the boot id.
fn kernel_identity(pid: u32) -> Value {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).expect("launched process stat");
    let after_comm = &stat[stat.rfind(") ").expect("stat command terminator") + 2..];
    let start_ticks: u64 = after_comm
        .split_whitespace()
        .nth(19)
        .expect("stat start ticks")
        .parse()
        .expect("numeric start ticks");
    let boot_id = std::fs::read_to_string("/proc/sys/kernel/random/boot_id")
        .expect("boot id")
        .trim()
        .to_owned();
    serde_json::json!({"pid": pid, "boot_id": boot_id, "start_ticks": start_ticks})
}

fn launch(mock: &MockServer, mode: Launch) -> Launched {
    let artifacts = tempfile::tempdir().expect("artifact dir");
    let artifact_dir = artifacts.keep();
    let ledger_path = artifact_dir.with_extension("ledger.jsonl");
    let ledger = std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&ledger_path)
        .expect("create the launcher-owned ledger file");
    let (bootstrap_reader, mut bootstrap_writer) = std::io::pipe().expect("bootstrap pipe");
    let binary = exec_binary();
    let mut command = Command::new(&binary);
    command
        .args(profile_args(mock, &artifact_dir))
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("MALLOC_ARENA_MAX", "2")
        .env_remove(LEDGER_FD_ENV)
        .env_remove(BOOTSTRAP_FD_ENV)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let ledger_fd = ledger.as_raw_fd();
    let bootstrap_fd = bootstrap_reader.as_raw_fd();
    match mode {
        Launch::Disabled => {}
        Launch::LedgerOnly => {
            command.env(LEDGER_FD_ENV, ledger_fd.to_string());
        }
        Launch::StdioLedger => {
            command
                .env(LEDGER_FD_ENV, "1")
                .env(BOOTSTRAP_FD_ENV, bootstrap_fd.to_string());
        }
        Launch::Valid | Launch::WrongProcess | Launch::WrongExecutable => {
            command
                .env(LEDGER_FD_ENV, ledger_fd.to_string())
                .env(BOOTSTRAP_FD_ENV, bootstrap_fd.to_string());
        }
    }
    if mode != Launch::Disabled {
        // SAFETY: only async-signal-safe fcntl calls; the launcher keeps both
        // descriptors open through spawn. Only this child inherits them.
        unsafe {
            command.pre_exec(move || {
                for descriptor in [ledger_fd, bootstrap_fd] {
                    if libc::fcntl(descriptor, libc::F_SETFD, 0) == -1 {
                        return Err(std::io::Error::last_os_error());
                    }
                }
                Ok(())
            });
        }
    }
    let profile = spawn_running_profile(command, 300, &artifact_dir);
    let launched_pid = profile.id();
    drop(bootstrap_reader);
    drop(ledger);
    if !matches!(mode, Launch::Disabled | Launch::LedgerOnly) {
        let mut process = kernel_identity(launched_pid);
        if mode == Launch::WrongProcess {
            process["start_ticks"] = Value::from(process["start_ticks"].as_u64().unwrap() + 1);
        }
        let executable_sha256 = if mode == Launch::WrongExecutable {
            "0".repeat(64)
        } else {
            sha256_hex(Path::new(&binary))
        };
        let bootstrap = serde_json::json!({
            "schema_version": "aiperf.private-disposition-bootstrap.v1",
            "arm": "native",
            "launch_receipt_id": RECEIPT_CANARY,
            "executable_sha256": executable_sha256,
            "process": process,
        });
        // A refusing parent may already have closed the read end.
        let _ = bootstrap_writer.write_all(bootstrap.to_string().as_bytes());
    }
    drop(bootstrap_writer);
    let result = profile.finish();
    let ledger = std::fs::read_to_string(&ledger_path).expect("read the ledger file");
    Launched {
        result,
        launched_pid,
        ledger,
    }
}

fn rows(ledger: &str) -> Vec<Value> {
    ledger
        .lines()
        .map(|line| serde_json::from_str(line).expect("every ledger line is one JSON object"))
        .collect()
}

fn artifact_names(dir: &Path) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for entry in walk(dir) {
        names.insert(entry.strip_prefix(dir).unwrap().display().to_string());
    }
    names
}

fn walk(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            out.extend(walk(&path));
        } else {
            out.push(path);
        }
    }
    out
}

/// The full proof: identity binding, delivery, exact UUID reconciliation
/// against public records, cancellation origin and body-free rows.
#[test]
fn private_ledger_reconciles_every_accepted_uuid_with_public_records() {
    let mock = MockServer::start_with(tuned_mock_config(300.0, 5.0));
    let launched = launch(&mock, Launch::Valid);
    let run = &launched.result;
    assert_eq!(run.exit_code, 0, "{}", run.output());
    assert!(
        !run.output().contains(RECEIPT_CANARY),
        "the receipt label must not reach logs"
    );
    let rows = rows(&launched.ledger);
    let header = &rows[0];
    let footer = rows.last().unwrap();

    // Header: validated binding and honest capabilities.
    assert_eq!(header["kind"], "header");
    assert_eq!(
        header["schema_version"],
        "aiperf.private-disposition-ledger.v1"
    );
    let binding = &header["binding"];
    assert_eq!(binding["arm"], "native");
    assert_eq!(binding["launch_receipt_id"], RECEIPT_CANARY);
    assert_eq!(
        binding["executable_sha256"],
        sha256_hex(Path::new(&exec_binary()))
    );
    assert_eq!(
        binding["launcher_attested_process"]["pid"],
        launched.launched_pid
    );
    let engine_pid = binding["engine_process"]["pid"].as_u64().unwrap();
    assert_ne!(engine_pid, u64::from(launched.launched_pid));
    assert_eq!(
        binding["engine_process"]["boot_id"],
        binding["launcher_attested_process"]["boot_id"]
    );
    for capability in [
        "body_eof",
        "parser_completion",
        "physical_disconnect",
        "worker_ack",
    ] {
        assert_eq!(header["capabilities"][capability], false, "{capability}");
    }
    assert_eq!(header["identity_reconciliation"], "consumer_required");

    // The header's benchmark binding names the run's public artifacts.
    let summary = run.artifacts.json();
    let public_benchmark = summary["benchmark_id"]
        .as_str()
        .expect("profile_export_aiperf.json names the run");
    assert_eq!(binding["benchmark_id"], public_benchmark);

    // Footer: complete delivery; sequences contiguous from 1.
    assert_eq!(footer["kind"], "footer");
    assert_eq!(footer["delivery"]["stream_complete"], true, "{footer}");
    assert_eq!(footer["delivery"]["lost"], 0);
    let facts = &rows[1..rows.len() - 1];
    for (index, fact) in facts.iter().enumerate() {
        assert_eq!(fact["sequence"], index as u64 + 1, "{fact}");
    }
    assert_eq!(footer["delivery"]["written"], facts.len() as u64);

    // Body-free: only the declared vocabulary appears.
    let allowed: BTreeSet<&str> = [
        "sequence",
        "kind",
        "phase_index",
        "phase_id",
        "phase_kind",
        "credit_id",
        "uuid",
        "issued_clock_ns",
        "issuer_origin_clock_ns",
        "scope",
        "disposition",
        "origin",
        "terminal",
    ]
    .into();
    for fact in facts {
        for key in fact.as_object().unwrap().keys() {
            assert!(
                allowed.contains(key.as_str()),
                "unexpected ledger field {key}"
            );
        }
    }
    assert!(!launched.ledger.contains(&mock.url), "no URL in the ledger");

    // Independent reconciliation: one disposition per accepted UUID, same phase.
    let mut accepted = BTreeMap::new();
    let mut dispositions: BTreeMap<String, &Value> = BTreeMap::new();
    let mut intents = Vec::new();
    for fact in facts {
        match fact["kind"].as_str().unwrap() {
            "phase_attached" => {}
            "accepted" => {
                let uuid = fact["uuid"].as_str().unwrap().to_owned();
                assert!(accepted.insert(uuid, fact["phase_index"].clone()).is_none());
            }
            "disposition" => {
                let uuid = fact["uuid"].as_str().unwrap().to_owned();
                assert!(
                    dispositions.insert(uuid, fact).is_none(),
                    "duplicate disposition {fact}"
                );
            }
            "cancellation_intent" => intents.push(fact),
            other => panic!("unknown ledger kind {other}"),
        }
    }
    assert!(!accepted.is_empty());
    assert_eq!(
        accepted.keys().collect::<BTreeSet<_>>(),
        dispositions.keys().collect::<BTreeSet<_>>(),
        "accepted and final UUID sets must be equal"
    );
    for (uuid, disposition) in &dispositions {
        assert_eq!(disposition["phase_index"], accepted[uuid], "{uuid}");
    }

    // Join with the ordinary public records by native UUID.
    let public: BTreeSet<String> = run
        .artifacts
        .jsonl()
        .iter()
        .map(|record| {
            record["metadata"]["x_request_id"]
                .as_str()
                .expect("public record UUID")
                .to_owned()
        })
        .collect();
    let recorded: BTreeSet<String> = dispositions
        .iter()
        .filter(|(_, fact)| fact["disposition"] == "recorded")
        .map(|(uuid, _)| uuid.clone())
        .collect();
    let discarded: BTreeSet<String> = dispositions
        .iter()
        .filter(|(_, fact)| fact["disposition"] == "discarded")
        .map(|(uuid, _)| uuid.clone())
        .collect();
    assert_eq!(
        recorded, public,
        "recorded dispositions are exactly the public records"
    );
    assert!(
        discarded.is_disjoint(&public),
        "a discarded UUID has no public record"
    );
    assert!(
        !discarded.is_empty(),
        "the zero-grace deadline must phase-cancel in-flight requests"
    );

    // Every discard follows an actual initiator in its phase; none fabricates
    // a completed terminal.
    for uuid in &discarded {
        let fact = dispositions[uuid];
        assert!(
            intents
                .iter()
                .any(|intent| intent["phase_index"] == fact["phase_index"]
                    && intent["sequence"].as_u64() < fact["sequence"].as_u64()),
            "discard {fact} without a preceding cancellation intent"
        );
        assert_ne!(fact["terminal"], "completed", "{fact}");
    }
    assert!(intents.iter().all(|intent| {
        [
            "run",
            "phase",
            "phase_failure",
            "execution_delivery_failure",
        ]
        .contains(&intent["scope"].as_str().unwrap())
    }));

    // Retain the raw evidence shape in the test log.
    let mut origins = BTreeMap::<String, usize>::new();
    for fact in dispositions.values() {
        let key = format!(
            "{}/{}/{}",
            fact["disposition"].as_str().unwrap(),
            fact["origin"].as_str().unwrap(),
            fact["terminal"].as_str().unwrap_or("none")
        );
        *origins.entry(key).or_default() += 1;
    }
    let scopes: Vec<_> = intents
        .iter()
        .map(|intent| intent["scope"].clone())
        .collect();
    eprintln!(
        "ledger proof: accepted={} recorded={} discarded={} public_records={} \
         intents={scopes:?} dispositions={origins:?} delivery={}",
        accepted.len(),
        recorded.len(),
        discarded.len(),
        public.len(),
        footer["delivery"]
    );
}

/// Disabled-path invariance: no grant, no ledger bytes, and the same public
/// artifact inventory as a granted run.
#[test]
fn ordinary_profile_writes_no_ledger_and_the_same_artifact_inventory() {
    let mock = MockServer::start_with(tuned_mock_config(300.0, 5.0));
    let ordinary = launch(&mock, Launch::Disabled);
    assert_eq!(ordinary.result.exit_code, 0, "{}", ordinary.result.output());
    assert!(
        ordinary.ledger.is_empty(),
        "an ordinary profile never writes a ledger"
    );
    let granted = launch(&mock, Launch::Valid);
    assert_eq!(granted.result.exit_code, 0, "{}", granted.result.output());
    assert_eq!(
        artifact_names(&ordinary.result.artifacts.dir),
        artifact_names(&granted.result.artifacts.dir),
        "the private ledger adds no public artifact"
    );
}

/// Ambiguous or mismatched authority is refused before execution, without
/// echoing supplied values, and leaves the granted sink empty.
#[test]
fn mismatched_or_ambiguous_grants_are_refused_without_echo() {
    let mock = MockServer::start();
    for (mode, expected) in [
        (Launch::WrongProcess, "does not name this process"),
        (Launch::WrongExecutable, "does not match this executable"),
        (Launch::LedgerOnly, "requires both"),
        (Launch::StdioLedger, "at or above 3"),
    ] {
        let launched = launch(&mock, mode);
        let output = launched.result.output();
        assert_ne!(launched.result.exit_code, 0, "{output}");
        assert!(
            output.contains(expected),
            "expected {expected:?} in: {output}"
        );
        assert!(
            !output.contains(RECEIPT_CANARY),
            "refusal echoed a value: {output}"
        );
        assert!(launched.ledger.is_empty(), "a refused grant writes nothing");
        assert!(
            launched
                .result
                .artifacts
                .find_file("**/*profile_export.jsonl")
                .is_none(),
            "a refused grant executes nothing"
        );
    }
}
