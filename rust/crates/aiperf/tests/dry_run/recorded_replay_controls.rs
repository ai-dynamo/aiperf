// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Successful native recorded replay must disclose controls it does not apply.
//! File cases cross public profile authoring; Public uses the typed-v2 consumer.

use std::io::{Read as _, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::common;

const HF_DATASET: &str = "fixture-org/replay";
const HF_COMMIT: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const HF_SHARD: &str = "train.jsonl";

fn trace_body(format: &str) -> String {
    if format == "aiperf_trace" {
        return json!({
            "schema": "aiperf.trace.v1", "session_id": 7, "block_size": 16,
            "segments": [
                {"role": "user", "kind": ["text"], "hash_ids": [1], "tokens": 16}
            ],
            "inference_calls": [
                {"ts": 0.0, "model": "m", "ttft_ms": 100.0,
                 "e2e_latency_ms": 200.0, "segment_refs": [0],
                 "usage": {"output_tokens": 3}},
                {"ts": 1000.0, "model": "m", "ttft_ms": 100.0,
                 "e2e_latency_ms": 210.0, "segment_refs": [0], "previous_ref": 0,
                 "usage": {"output_tokens": 5}}
            ]
        })
        .to_string();
    }
    assert_eq!(format, "dynamo_trace");
    [(0, 3, 200), (1000, 5, 210)]
        .into_iter()
        .map(|(start, output, duration)| {
            json!({
                "schema": "dynamo.request.trace.v1", "event_type": "request_end",
                "event_time_unix_ms": start + duration,
                "agent_context": {"session_id": "root"},
                "request": {
                    "request_id": format!("r-{start}"), "model": "m",
                    "request_received_ms": start, "total_time_ms": duration,
                    "ttft_ms": 100.0, "input_tokens": 16, "output_tokens": output,
                    "replay": {"trace_block_size": 16, "input_length": 16,
                               "input_sequence_hashes": [7]}
                }
            })
            .to_string()
        })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n"
}

// The source is finite and local; both the listener lifetime and each socket
// write are bounded, and unwinding a failed premise joins the owned listener.
struct LocalSource {
    url: String,
    hits: Arc<AtomicUsize>,
    rejected: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl LocalSource {
    fn start(body: String) -> Self {
        assert!(body.len() < 4096, "bounded recorded fixture");
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind recorded source");
        listener.set_nonblocking(true).expect("nonblocking source");
        let url = format!("http://{}", listener.local_addr().unwrap());
        let hits = Arc::new(AtomicUsize::new(0));
        let rejected = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let thread = std::thread::spawn({
            let hits = Arc::clone(&hits);
            let rejected = Arc::clone(&rejected);
            let stop = Arc::clone(&stop);
            move || {
                let deadline = Instant::now() + Duration::from_secs(120);
                while !stop.load(Ordering::Relaxed) && Instant::now() < deadline {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            stream
                                .set_write_timeout(Some(Duration::from_secs(2)))
                                .unwrap();
                            stream
                                .set_read_timeout(Some(Duration::from_secs(2)))
                                .unwrap();
                            let mut request = Vec::new();
                            while !request.windows(4).any(|bytes| bytes == b"\r\n\r\n") {
                                assert!(request.len() < 8192, "bounded source request");
                                let mut buffer = [0_u8; 512];
                                let count = stream.read(&mut buffer).expect("read source request");
                                assert!(count > 0, "complete source request headers");
                                request.extend_from_slice(&buffer[..count]);
                            }
                            let request = String::from_utf8(request).expect("HTTP request headers");
                            let mut words = request.lines().next().unwrap().split_whitespace();
                            let method = words.next().unwrap();
                            let path = words.next().unwrap();
                            let shard_path =
                                format!("/datasets/{HF_DATASET}/resolve/{HF_COMMIT}/{HF_SHARD}");
                            if path != shard_path || !matches!(method, "GET" | "HEAD") {
                                // This listener is also the child's rejecting forward proxy.
                                // Never CONNECT, resolve, or forward an external destination.
                                rejected.fetch_add(1, Ordering::Relaxed);
                                stream.write_all(b"HTTP/1.1 502 Bad Gateway\r\ncontent-length: 0\r\nconnection: close\r\n\r\n")
                                    .expect("reject non-fixture request");
                                continue;
                            }
                            let is_probe = request
                                .lines()
                                .any(|line| line.eq_ignore_ascii_case("range: bytes=0-0"));
                            let status = if is_probe {
                                "206 Partial Content"
                            } else {
                                "200 OK"
                            };
                            let payload = if is_probe || method == "HEAD" {
                                ""
                            } else {
                                &body
                            };
                            let length = if method == "HEAD" {
                                body.len()
                            } else {
                                payload.len()
                            };
                            let range = if is_probe {
                                format!("content-range: bytes 0-0/{}\r\n", body.len())
                            } else {
                                String::new()
                            };
                            let response = format!(
                                "HTTP/1.1 {status}\r\ncontent-length: {length}\r\nx-repo-commit: {HF_COMMIT}\r\netag: \"fixture-etag\"\r\n{range}connection: close\r\n\r\n{payload}"
                            );
                            stream
                                .write_all(response.as_bytes())
                                .expect("serve local HF shard");
                            if method == "GET" && !is_probe {
                                hits.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(5));
                        }
                        Err(error) => panic!("recorded source accept: {error}"),
                    }
                }
            }
        });
        Self {
            url,
            hits,
            rejected,
            stop,
            thread: Some(thread),
        }
    }

    fn hits(&self) -> usize {
        self.hits.load(Ordering::Relaxed)
    }

    fn verify_reject_proxy(&self) {
        let mut stream = TcpStream::connect(self.url.strip_prefix("http://").unwrap())
            .expect("connect rejecting fixture proxy");
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        stream
            .set_write_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        stream
            .write_all(b"CONNECT huggingface.co:443 HTTP/1.1\r\nhost: huggingface.co:443\r\n\r\n")
            .expect("probe external-target rejection locally");
        let mut response = String::new();
        stream
            .read_to_string(&mut response)
            .expect("read proxy refusal");
        assert!(response.starts_with("HTTP/1.1 502 Bad Gateway\r\n"));
        assert_eq!(self.rejected.load(Ordering::Relaxed), 1);
    }
}

impl Drop for LocalSource {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let result = thread.join();
            if !std::thread::panicking() {
                result.expect("join recorded source");
            }
        }
    }
}

fn profile_config(format: &str, source: &str, has_controls: bool) -> String {
    let max_osl = if has_controls { "1" } else { "null" };
    format!(
        r#"schemaVersion: "2.0"
randomSeed: 42
benchmark:
  model: m
  tokenizer: {{name: cl100k_base}}
  endpoint:
    type: chat
    url: http://127.0.0.1:9
    streaming: true
  transport:
    type: dry_run
    clock: sim
    ttft_ms: 10
    itl_ms: 2
    ttft_jitter_cv: 0.0
    itl_jitter_cv: 0.0
  dataset:
{source}
    format: {format}
    sampling: sequential
    randomSeed: 91
    synthesis:
      corpus: sonnet
      speedupRatio: 1.0
      prefixLenMultiplier: 1.0
      prefixRootMultiplier: 1
      promptLenMultiplier: 1.0
      outputLenMultiplier: 1.0
      idleGapCapSeconds: null
      maxOsl: {max_osl}
  trajectoryStartMinRatio: 0.0
  trajectoryStartMaxRatio: 0.0
  phases:
    - name: profiling
      type: concurrency
      concurrency: 1
      requests: 2
  artifacts:
    dir: $ARTIFACT_DIR
    exportLevel: raw
    records: [jsonl]
"#
    )
}

fn replay_projection(run: &common::Run, root: &str, is_public: bool) -> Vec<Value> {
    run.assert_success();
    let summary = run.artifacts.summary();
    let synthesis = summary["input_config"]["datasets"][0]["synthesis"]
        .as_object()
        .expect("resolved present synthesis");
    // input_config is the authored artifact view, not the resolved wire:
    // project_authored/project_node omit null typed-model members, and the
    // merged-block reattach keeps that omission: a
    // never-set member stays absent instead of surfacing as a null.
    assert!(
        !synthesis.contains_key("idle_gap_cap_seconds"),
        "null idle cap is omitted from the artifact model: {synthesis:?}"
    );
    // The same reattach still shows the merged block's materialized
    // defaults beside the authored fields (the restoration): the
    // file datasets' `t_star_random_seed` materializes to 0 and is never
    // authored by these fixtures. The public typed-wire payload authors
    // every non-null synthesis member itself (`use_think_time_only`
    // included, typed_public_run), so the null omission above is its only
    // reattach-observable property.
    if !is_public {
        assert_eq!(
            synthesis.get("t_star_random_seed"),
            Some(&json!(0)),
            "the file dataset's materialized default rides the merged block: {synthesis:?}"
        );
    }
    let records = run.artifacts.jsonl();
    let mut raw = run.artifacts.raw_jsonl();
    assert_eq!(records.len(), 2, "both recorded calls execute");
    assert_eq!(raw.len(), 2, "both requests have raw artifacts");
    for record in &records {
        assert!(record["error"].is_null(), "{record}");
    }
    let mut output_lengths = records
        .iter()
        .map(|record| common::Artifacts::metric(record, "output_sequence_length") as u64)
        .collect::<Vec<_>>();
    output_lengths.sort_unstable();
    assert_eq!(output_lengths, [3, 5]);
    raw.sort_by_key(|row| {
        row["metadata"]["x_correlation_id"]
            .as_str()
            .unwrap()
            .to_owned()
    });
    let origin = raw[0]["metadata"]["request_start_monotonic_ns"]
        .as_i64()
        .unwrap();
    let projection = raw
        .iter()
        .enumerate()
        .map(|(turn, row)| {
            let identity = format!("phase-0::{root}::instance-0:{root}:{turn}");
            assert_eq!(row["metadata"]["x_correlation_id"], identity);
            let budget = row["payload"]
                .get("max_completion_tokens")
                .or_else(|| row["payload"].get("max_tokens"))
                .expect("raw endpoint generation budget");
            assert_eq!(*budget, [3, 5][turn]);
            let start = row["metadata"]["request_start_monotonic_ns"]
                .as_i64()
                .unwrap();
            let end = row["metadata"]["request_end_monotonic_ns"]
                .as_i64()
                .unwrap();
            json!({"identity": identity, "budget": budget,
               "start_offset_ns": start - origin, "duration_ns": end - start})
        })
        .collect::<Vec<_>>();
    // Recorded end-to-start gap 800 ms + generated service time 14 ms.
    assert_eq!(projection[1]["start_offset_ns"], 814_000_000);
    projection
}

fn log_typed_fixture_diagnostics(run: &common::Run, has_controls: bool) {
    // Emit evidence before any assertion or artifact content read can unwind
    // the owned temporary directory. Never dump request bodies or environment.
    let redact = |text: &str| aiperf_core::model::exchange::redact::redact_diagnostic(text);
    eprintln!(
        "TYPED_CHILD controls={has_controls} status={} artifact_root={}",
        run.output.status,
        redact(&run.artifacts.dir.display().to_string())
    );
    for (stream, bytes) in [
        ("stdout", &run.output.stdout),
        ("stderr", &run.output.stderr),
    ] {
        let text = redact(&String::from_utf8_lossy(bytes));
        let bounded = text.chars().take(65_536).collect::<String>();
        eprintln!(
            "TYPED_CHILD_{stream} bytes={} truncated={}\n{bounded}",
            bytes.len(),
            text.chars().count() > 65_536
        );
    }
    let terminals = String::from_utf8_lossy(&run.output.stdout)
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .filter(|event| event["event"] == "run_terminal")
        .collect::<Vec<_>>();
    eprintln!("TYPED_TERMINALS {}", redact(&json!(terminals).to_string()));
    let mut listing = Vec::new();
    let mut pending = vec![(run.artifacts.dir.clone(), 0)];
    while let Some((directory, depth)) = pending.pop() {
        if listing.len() >= 128 {
            break;
        }
        let entries = match std::fs::read_dir(&directory) {
            Ok(entries) => entries,
            Err(error) => {
                listing.push(format!("listing_error: {error}"));
                continue;
            }
        };
        let mut entries = entries.take(129).collect::<Vec<_>>();
        entries.sort_by_key(|entry| entry.as_ref().ok().map(|entry| entry.file_name()));
        for entry in entries {
            if listing.len() >= 128 {
                break;
            }
            match entry {
                Ok(entry) => {
                    let path = entry.path();
                    let relative = path.strip_prefix(&run.artifacts.dir).unwrap_or(&path);
                    match std::fs::symlink_metadata(&path) {
                        Ok(metadata) => {
                            listing.push(format!(
                                "{} bytes={} directory={} symlink={}",
                                relative.display(),
                                metadata.len(),
                                metadata.is_dir(),
                                metadata.is_symlink()
                            ));
                            if metadata.is_dir() && depth < 2 {
                                pending.push((path, depth + 1));
                            }
                        }
                        Err(error) => {
                            listing.push(format!("{} metadata_error={error}", relative.display()))
                        }
                    }
                }
                Err(error) => listing.push(format!("entry_error: {error}")),
            }
        }
    }
    listing.sort();
    eprintln!(
        "TYPED_ARTIFACT_LIST bounded_entries=128 bounded_depth=2 {}",
        redact(&json!(listing).to_string())
    );
}

fn typed_public_run(has_controls: bool, env: &[(&str, &str)]) -> common::Run {
    let artifacts = tempfile::tempdir().expect("typed Public artifact directory");
    let dataset = json!({
        "type": "public", "name": "recorded", "format": "aiperf_trace",
        "sampling": "sequential", "options": {}, "random_seed": 91,
        "source": {"type": "hugging_face", "dataset": HF_DATASET,
                   "subset": "default", "split": "train", "revision": HF_COMMIT},
        "synthesis": {
            "corpus": "sonnet", "speedup_ratio": 1.0,
            "prefix_len_multiplier": 1.0, "prefix_root_multiplier": 1,
            "prompt_len_multiplier": 1.0, "output_len_multiplier": 1.0,
            "idle_gap_cap_seconds": null,
            "trajectory_start_min_ratio": 0.0, "trajectory_start_max_ratio": 0.0,
            "use_think_time_only": has_controls,
            "max_osl": if has_controls { Some(1) } else { None }
        }
    });
    let mut request = common::graph_request(dataset.clone(), artifacts.path(), "typed-public");
    request["run"]["random_seed"] = json!(42);
    let cfg = &mut request["run"]["cfg"];
    cfg["models"]["items"][0]["name"] = json!("m");
    cfg["tokenizer"]["name"] = json!("cl100k_base");
    cfg["phases"][0]["requests"] = json!(2);
    cfg["trajectory_start_min_ratio"] = json!(0.0);
    cfg["trajectory_start_max_ratio"] = json!(0.0);
    cfg["transport"] = json!({
        "type": "dry_run", "clock": "sim", "ttft_ms": 10.0, "itl_ms": 2.0,
        "ttft_jitter_cv": 0.0, "itl_jitter_cv": 0.0
    });
    // Preserve the strict seed's required trace/inputs_path members.
    assert_eq!(cfg["artifacts"]["trace"], false);
    assert_eq!(cfg["artifacts"]["inputs_path"], "inputs.json");
    cfg["artifacts"]["records_path"] = json!("profile_export.jsonl");
    cfg["artifacts"]["raw_path"] = json!("profile_export_raw.jsonl");
    cfg["export"]["genai_perf"]["enabled"] = json!(true);
    cfg["export"]["genai_perf"]["json"] = json!(true);
    assert!(cfg["artifacts"].get("export_stem").is_none());
    assert_eq!(
        cfg["datasets"][0], dataset,
        "complete typed dataset is preserved"
    );
    assert_eq!(cfg["runtime"]["worker_groups"], 1);
    // Exercise the child's exact strict DTO/required-field decoder, without
    // replacing the authored request with a default-filled serialization.
    let frame = serde_json::to_vec(&request).expect("serialize complete typed fixture");
    aiperf_core::protocol::runner_v2::decode_run_request_v2(&frame)
        .expect("typed Public fixture satisfies the complete strict run contract");
    let output = common::run_execute_v2_with_env(&request, env);
    let run = common::Run::from_output(output, artifacts);
    log_typed_fixture_diagnostics(&run, has_controls);
    run.assert_success();
    // Every stdout line must remain a protocol event, never a plain warning.
    let terminal = common::terminal_envelope(&run.output);
    assert_eq!(terminal["event"], "run_terminal");
    assert_eq!(terminal["success"], true, "{terminal}");
    run
}

fn assert_native_disclosures(format: &str, is_public: bool) {
    let files = tempfile::tempdir().expect("recorded source directory");
    let body = trace_body(format);
    let server = is_public.then(|| LocalSource::start(body.clone()));
    let hf_home = files.path().join("hf-home");
    let dataset_cache = files.path().join("dataset-cache");
    let mut env = Vec::new();
    let source = if let Some(server) = &server {
        assert_eq!(format, "aiperf_trace", "only the accepted Public route");
        server.verify_reject_proxy();
        std::fs::create_dir_all(&dataset_cache).expect("isolated metadata cache");
        std::fs::create_dir_all(&hf_home).expect("isolated empty HF home");
        // Seed metadata under the same injected endpoint the child's
        // acquisition policy captures; the actual shard must still be fetched
        // locally. Derive the key from its owner so a payload-shape change in
        // the HF loader cannot leave this seed on a stale name (a silent cache
        // miss that would send the run to the network).
        let key = aiperf_workloads::dataset::huggingface::revision_cache_key(
            server.url.as_str(),
            HF_DATASET,
            HF_COMMIT,
        )
        .expect("fixture revision is a 40-hex commit");
        let metadata = json!({"sha": HF_COMMIT, "siblings": [{"rfilename": HF_SHARD}]});
        aiperf_workloads::dataset::fetch::HttpDatasetFetcher::new(dataset_cache.clone())
            .seed_cache_entry(&key, metadata.to_string().as_bytes())
            .expect("seed mock revision metadata only");
        env.extend([
            ("HF_ENDPOINT", server.url.as_str()),
            ("HF_HOME", hf_home.to_str().unwrap()),
            ("AIPERF_DATASET_CACHE_DIR", dataset_cache.to_str().unwrap()),
            // Keep summary exports beside the explicit record/raw paths.
            ("AIPERF_EXPORT_SUBDIR", ""),
            // Native HF gates accept only trimmed, case-insensitive
            // 1/on/yes/true; explicit empty overrides clear inherited values.
            ("HF_HUB_OFFLINE", ""),
            ("TRANSFORMERS_OFFLINE", ""),
            ("HF_TOKEN", ""),
            ("HUGGING_FACE_HUB_TOKEN", ""),
            ("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1"),
            ("HTTP_PROXY", server.url.as_str()),
            ("http_proxy", server.url.as_str()),
            ("HTTPS_PROXY", server.url.as_str()),
            ("https_proxy", server.url.as_str()),
            ("ALL_PROXY", server.url.as_str()),
            ("all_proxy", server.url.as_str()),
            ("NO_PROXY", "127.0.0.1,localhost,::1"),
            ("no_proxy", "127.0.0.1,localhost,::1"),
        ]);
        // Public is authored as a typed RunRequestV2 below, not YAML.
        String::new()
    } else {
        let path = files.path().join("trace.jsonl");
        std::fs::write(&path, body).expect("write native recorded fixture");
        format!("    type: file\n    path: {}", path.display())
    };
    // Explicit zero window bounds preserve the full-replay sentinel. The
    // producer's null idle cap is intentionally omitted by artifact projection.
    let baseline = if is_public {
        typed_public_run(false, &env)
    } else {
        common::run_config_with_env(&profile_config(format, &source, false), &[], &env)
    };
    let root = if format == "aiperf_trace" {
        "7"
    } else {
        "root"
    };
    let baseline_projection = replay_projection(&baseline, root, is_public);
    let baseline_hits = server.as_ref().map_or(0, LocalSource::hits);
    if is_public {
        assert!(
            baseline_hits >= 1,
            "baseline actually fetched the local source"
        );
    }
    // The strict ConfigSynthesis authoring decoder has no think-time field;
    // the public switch supplies the native synthesis overlay instead.
    let authored = if is_public {
        typed_public_run(true, &env)
    } else {
        common::run_config_with_env(
            &profile_config(format, &source, true),
            &["--use-think-time-only"],
            &env,
        )
    };
    assert_eq!(
        replay_projection(&authored, root, is_public),
        baseline_projection
    );
    let authored_summary = authored.artifacts.summary();
    let authored_dataset = &authored_summary["input_config"]["datasets"][0];
    assert_eq!(authored_dataset["format"], format);
    assert_eq!(authored_dataset["synthesis"]["use_think_time_only"], true);
    assert_eq!(authored_dataset["synthesis"]["max_osl"], 1);
    let baseline_summary = baseline.artifacts.summary();
    let mut baseline_synthesis = baseline_summary["input_config"]["datasets"][0]["synthesis"]
        .as_object()
        .expect("baseline synthesis")
        .clone();
    // Absent use_think_time_only is the runtime's false default. Require
    // false (or its absent representation), never a truthy comparison arm.
    assert!(matches!(
        baseline_synthesis.get("use_think_time_only"),
        None | Some(Value::Bool(false))
    ));
    assert!(matches!(
        baseline_synthesis.get("max_osl"),
        None | Some(Value::Null)
    ));
    let mut authored_synthesis = authored_dataset["synthesis"]
        .as_object()
        .expect("authored synthesis")
        .clone();
    for field in ["use_think_time_only", "max_osl"] {
        baseline_synthesis.remove(field);
        authored_synthesis.remove(field);
    }
    assert_eq!(
        authored_synthesis, baseline_synthesis,
        "all other resolved synthesis fields match"
    );
    if let Some(server) = &server {
        assert!(
            server.hits() >= 1,
            "the local HF shard GET actually completed"
        );
        assert_eq!(
            server.rejected.load(Ordering::Relaxed),
            1,
            "only the deliberate guard probe may be rejected; no external request is expected"
        );
        assert_eq!(
            authored_dataset["source"],
            json!({
                "type": "hugging_face", "dataset": HF_DATASET,
                "subset": "default", "split": "train", "revision": HF_COMMIT
            })
        );
        assert_eq!(
            baseline_summary["input_config"]["datasets"][0]["source"],
            authored_dataset["source"]
        );
        eprintln!(
            "MOCK_HF_SOURCE cached_mock_metadata=true dataset={HF_DATASET} revision={HF_COMMIT} shard={HF_SHARD} shard_gets={} reject_proxy_probe=passed unexpected_requests=0",
            server.hits()
        );
    }
    assert!(
        !baseline
            .diagnostics()
            .contains("recorded replay control has no effect")
    );
    let diagnostics = authored.diagnostics();
    let warning_presence = ["synthesis.use_think_time_only", "synthesis.max_osl"].map(|control| {
        diagnostics.lines().any(|line| {
            line.contains("recorded replay control has no effect")
                && line.contains(format)
                && line.contains(control)
        })
    });
    eprintln!(
        "REPLAY_PREMISES format={format} public={is_public} rows=2 budgets=3,5 start_gap_ns=814000000 warning_presence={warning_presence:?}"
    );
    assert_eq!(
        warning_presence,
        [true, true],
        "missing separate replay disclosures:\n{diagnostics}"
    );
}

#[test]
fn dynamo_file_discloses_both_ineffective_replay_controls() {
    assert_native_disclosures("dynamo_trace", false);
}

#[test]
fn aiperf_file_discloses_both_ineffective_replay_controls() {
    assert_native_disclosures("aiperf_trace", false);
}

#[test]
fn aiperf_public_typed_wire_discloses_both_ineffective_replay_controls() {
    assert_native_disclosures("aiperf_trace", true);
}

/// The native execute-v2 path, not only the resolver, downloads local shards
/// for false offline values. Each case starts with both flags explicitly empty
/// so the child helper's default `1` cannot mask the value under test.
#[test]
fn aiperf_public_typed_wire_false_offline_values_download_local_shards() {
    let files = tempfile::tempdir().expect("false-offline execute-v2 fixtures");
    let server = LocalSource::start(trace_body("aiperf_trace"));
    server.verify_reject_proxy();
    let dataset_cache = files.path().join("dataset-cache");
    std::fs::create_dir_all(&dataset_cache).expect("isolated metadata cache");
    let key = aiperf_workloads::dataset::huggingface::revision_cache_key(
        server.url.as_str(),
        HF_DATASET,
        HF_COMMIT,
    )
    .expect("fixture revision is a 40-hex commit");
    let metadata = json!({"sha": HF_COMMIT, "siblings": [{"rfilename": HF_SHARD}]});
    aiperf_workloads::dataset::fetch::HttpDatasetFetcher::new(dataset_cache.clone())
        .seed_cache_entry(&key, metadata.to_string().as_bytes())
        .expect("seed mock revision metadata only");
    let base = vec![
        ("HF_ENDPOINT", server.url.as_str()),
        ("AIPERF_DATASET_CACHE_DIR", dataset_cache.to_str().unwrap()),
        ("AIPERF_EXPORT_SUBDIR", ""),
        ("HF_HUB_OFFLINE", ""),
        ("TRANSFORMERS_OFFLINE", ""),
        ("HF_TOKEN", ""),
        ("HUGGING_FACE_HUB_TOKEN", ""),
        ("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1"),
        ("HTTP_PROXY", server.url.as_str()),
        ("http_proxy", server.url.as_str()),
        ("HTTPS_PROXY", server.url.as_str()),
        ("https_proxy", server.url.as_str()),
        ("ALL_PROXY", server.url.as_str()),
        ("all_proxy", server.url.as_str()),
        ("NO_PROXY", "127.0.0.1,localhost,::1"),
        ("no_proxy", "127.0.0.1,localhost,::1"),
    ];
    for (variable, value) in [
        ("HF_HUB_OFFLINE", "0"),
        ("HF_HUB_OFFLINE", "false"),
        ("HF_HUB_OFFLINE", "off"),
        ("HF_HUB_OFFLINE", "unrelated"),
        ("TRANSFORMERS_OFFLINE", " false "),
        ("TRANSFORMERS_OFFLINE", "0"),
        ("TRANSFORMERS_OFFLINE", "no"),
        ("TRANSFORMERS_OFFLINE", " \t\n "),
    ] {
        let before = server.hits();
        let case_home = tempfile::tempdir().expect("cold HF home per execute-v2 case");
        let mut env = base.clone();
        env.retain(|(key, _)| *key != variable && *key != "HF_HOME");
        env.push(("HF_HOME", case_home.path().to_str().unwrap()));
        env.push((variable, value));
        let _run = typed_public_run(false, &env);
        assert!(
            server.hits() > before,
            "{variable}={value:?} must fetch the local shard through execute-v2"
        );
        assert_eq!(
            server.rejected.load(Ordering::Relaxed),
            1,
            "only the deliberate guard probe may be rejected"
        );
    }
}
