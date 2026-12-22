// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native-binary integration coverage for the opt-in product dataset-load
//! timing record (`AIPERF_DATASET_TIMING`).
//!
//! These tests drive the real `aiperf profile` binary, including its
//! self-spawned `--execute-v2` engine child, so the assertions describe what a
//! user's run actually emits rather than a library-level seam. They read the
//! raw artifact bytes, never a summary.

use crate::common;

use common::{run_config, run_config_with_env};
use serde_json::Value;

const TIMING_ENV: &str = "AIPERF_DATASET_TIMING";
const ALLOCATIONS_ENV: &str = "AIPERF_DATASET_ALLOCATIONS";

/// Rows written by [`fixture`], and therefore the `entries` every config built
/// from it authors. Nothing enforces the pairing: for a `single_turn` file
/// dataset `entries` is not a source-row cap and the only validation is
/// `entries >= 1`. Keeping them equal is a convention so both helpers describe
/// the same fixture.
const FIXTURE_ENTRIES: u32 = 3;

fn dataset_config(path: &std::path::Path) -> String {
    dataset_config_with_entries(path, FIXTURE_ENTRIES)
}

fn dataset_config_with_entries(path: &std::path::Path, entries: u32) -> String {
    dataset_config_impl(path, entries, "")
}

/// The same corpus config, with an authored warmup phase.
///
/// `resident_bind_is_attributed_to_its_children` asserts that the warmup
/// compile pass and its publication freeze are attributed. A run that authors
/// no warmup phase skips that pass by design, so the phase has to be authored
/// for the freeze path to exist at all.
fn dataset_config_with_warmup(path: &std::path::Path) -> String {
    dataset_config_impl(
        path,
        FIXTURE_ENTRIES,
        "  warmup: {type: concurrency, sessions: 1, concurrency: 1}\n",
    )
}

/// `warmup` is an authored phase section inserted ahead of `profiling`; empty
/// leaves the config with no warmup phase.
fn dataset_config_impl(path: &std::path::Path, entries: u32, warmup: &str) -> String {
    format!(
        r#"schemaVersion: "2.0"
randomSeed: 17
benchmark:
  model: m
  tokenizer: {{name: cl100k_base}}
  transport: {{type: dry_run, clock: sim, ttft_ms: 10, itl_ms: 2}}
  endpoint: {{type: chat, url: "http://dry-run.invalid:8000"}}
  dataset: {{type: file, format: single_turn, path: {path}, entries: {entries}}}
{warmup}  profiling: {{type: concurrency, sessions: 1, concurrency: 1}}
  artifacts:
    dir: $ARTIFACT_DIR
    records: [jsonl]
"#,
        path = path.display(),
    )
}

/// Write a small single-turn corpus and return it with the directory that must
/// outlive the run.
fn fixture() -> (tempfile::TempDir, std::path::PathBuf) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("rows.jsonl");
    std::fs::write(
        &path,
        concat!(
            "{\"text\":\"alpha\"}\n",
            "{\"text\":\"beta\"}\n",
            "{\"text\":\"gamma\"}\n",
        ),
    )
    .unwrap();
    (directory, path)
}

/// A corpus large enough that loading it provably requests memory.
///
/// The allocation assertions are about a load that cannot plausibly allocate
/// nothing, so the fixture is hundreds of rows of real text rather than the
/// three rows the timing assertions need. Gated with the test that uses it, so
/// a default build does not carry an unused helper.
#[cfg(feature = "alloc-probe")]
fn non_trivial_fixture(rows: usize) -> (tempfile::TempDir, std::path::PathBuf) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("rows.jsonl");
    let corpus: String = (0..rows)
        .map(|row| {
            format!(
                "{{\"text\":\"row {row}: a sentence the loader has to parse, decode and hold in memory\"}}\n"
            )
        })
        .collect();
    std::fs::write(&path, corpus).unwrap();
    (directory, path)
}

/// Phases the product file-dataset load path records. A format-specific loader
/// may add its own sub-phases.
const REQUIRED_PHASES: &[&str] = &[
    "endpoint_prepare",
    "tokenizer_load",
    "decode_source",
    "detect_format",
    "select_format",
    "read_rows",
    "compose_freeze",
    "validate_endpoint",
    "dataset_load",
    "resident_bind",
];

#[test]
fn product_run_emits_dataset_load_phase_timings() {
    let (_files, path) = fixture();
    let run = run_config_with_env(&dataset_config(&path), &[], &[(TIMING_ENV, "1")]);
    run.assert_success();

    let artifact_path = run.artifacts.dir.join("dataset-load-timings.json");
    let raw = std::fs::read(&artifact_path).unwrap_or_else(|error| {
        panic!(
            "missing {}: {error}\nstdout:\n{}\nstderr:\n{}",
            artifact_path.display(),
            String::from_utf8_lossy(&run.output.stdout),
            String::from_utf8_lossy(&run.output.stderr),
        )
    });
    let text = String::from_utf8_lossy(&raw).into_owned();
    let record: Value = serde_json::from_slice(&raw)
        .unwrap_or_else(|error| panic!("artifact is not JSON ({error}):\n{text}"));

    assert_eq!(record["schema_version"], 1, "{text}");
    assert_eq!(record["artifact"], "dataset-load-timings", "{text}");
    assert_eq!(record["instrument"]["revision"], 12, "{text}");
    assert_eq!(record["unit"], "nanoseconds", "{text}");

    // Input identity, so two legs can be shown to have been given the same
    // input: the authored path, the seed the load composed with, and the size
    // from the fixture's own metadata. A local path has no separate resolved
    // path and no digest is claimed for it.
    let source = &record["source"];
    assert_eq!(source["kind"], "file", "{text}");
    // Option resolution may canonicalize a local dataset path, so accept either
    // spelling of this fixture; both name the same file.
    let authored = path.to_string_lossy().into_owned();
    let canonical = std::fs::canonicalize(&path)
        .ok()
        .and_then(|path| path.to_str().map(str::to_owned));
    let recorded = source["path"].as_str().unwrap_or_default();
    assert!(
        recorded == authored || canonical.as_deref() == Some(recorded),
        "source path {recorded:?} is neither the authored {authored:?} nor its canonical form:\n{text}"
    );
    assert_eq!(source["seed"].as_u64(), Some(17), "{text}");
    assert!(source["resolved_path"].is_null(), "{text}");
    assert_eq!(
        source["content"]["bytes"].as_u64(),
        Some(std::fs::metadata(&path).expect("fixture metadata").len()),
        "{text}"
    );
    assert!(
        source["content"]["digest"].is_null(),
        "an uncomputed digest must not be presented as a measurement:\n{text}"
    );
    assert!(
        source["content"]["digest_status"]
            .as_str()
            .is_some_and(|status| !status.is_empty()),
        "{text}"
    );

    let totals = record["phase_totals_ns"]
        .as_object()
        .unwrap_or_else(|| panic!("phase_totals_ns is not an object:\n{text}"));
    for phase in REQUIRED_PHASES {
        assert!(
            totals.contains_key(*phase),
            "phase {phase:?} missing from the record:\n{text}"
        );
    }

    // No authored warmup is a measured skip, not missing instrumentation.
    assert_eq!(
        totals
            .get("compile_warmup_programs")
            .and_then(Value::as_u64),
        Some(0),
        "no-warmup compilation must be recorded as measured zero:\n{text}"
    );
    assert_eq!(
        record["counters"]["rb_warmup_skipped_no_phase"].as_u64(),
        Some(1),
        "no-warmup compilation must publish its skip reason:\n{text}"
    );

    assert!(
        record["total_ns"].as_u64().unwrap_or_default() > 0,
        "total_ns must cover a real load:\n{text}"
    );
    let spans = record["spans"]
        .as_array()
        .unwrap_or_else(|| panic!("spans is not an array:\n{text}"));
    assert!(!spans.is_empty(), "{text}");
    for span in spans {
        let start = span["start_ns"].as_u64().expect("start_ns is u64");
        let end = span["end_ns"].as_u64().expect("end_ns is u64");
        assert!(end >= start, "span ends before it starts: {span}\n{text}");
        assert!(
            span["phase"].as_str().is_some_and(|name| !name.is_empty()),
            "span has no phase: {span}\n{text}"
        );
    }

    // The registry-owned load phases must nest inside the enclosing dataset
    // load span, so a receipt can attribute time without double counting.
    let load_span = spans
        .iter()
        .find(|span| span["phase"] == "dataset_load")
        .unwrap_or_else(|| panic!("no dataset_load span:\n{text}"));
    let read_span = spans
        .iter()
        .find(|span| span["phase"] == "read_rows")
        .unwrap_or_else(|| panic!("no read_rows span:\n{text}"));
    assert!(
        read_span["start_ns"].as_u64() >= load_span["start_ns"].as_u64()
            && read_span["end_ns"].as_u64() <= load_span["end_ns"].as_u64(),
        "read_rows must nest inside dataset_load:\n{text}"
    );

    // Peak memory is a third axis, not a mode: the kernel RSS watermark is
    // collected in wall-clock mode, while the allocator peak is not requested
    // here and must say so rather than present a zero.
    let peak = &record["peak_memory"];
    assert_eq!(peak["unit"], "bytes", "{text}");
    assert_eq!(peak["process_rss_hwm"]["status"], "measured", "{text}");
    assert!(
        peak["process_rss_hwm"]["bytes"]
            .as_u64()
            .unwrap_or_default()
            > 0,
        "{text}"
    );
    assert!(
        peak["allocator_outstanding_peak"]["bytes"].is_null(),
        "allocation accounting was not requested, so there is no allocator peak:\n{text}"
    );
    assert!(
        peak["allocator_outstanding_peak"]["status"]
            .as_str()
            .is_some_and(|status| status.starts_with("not collected")),
        "the absent allocator peak must name why:\n{text}"
    );
}

/// The dominant `resident_bind` phase is attributed to its children.
///
/// `resident_bind` is the single largest pre-execution phase. The recorder
/// reports each compile pass, each publication
/// freeze, and the arena validation inside it. This asserts the product path
/// emits them and that the direct children cannot sum past their parent.
///
/// There is no `dataset_clone` child: lowering parks the three published
/// handles instead of cloning the dataset, so there is no clone phase.
#[test]
fn resident_bind_is_attributed_to_its_children() {
    let (_files, path) = fixture();
    // A warmup phase is authored deliberately: the warmup compile pass and its
    // publication freeze are part of what `resident_bind` must attribute, and a
    // run without a warmup phase skips that pass by design.
    let run = run_config_with_env(
        &dataset_config_with_warmup(&path),
        &[],
        &[(TIMING_ENV, "1")],
    );
    run.assert_success();
    let (record, text) = timing_record(&run);

    // Rule out the no-warmup-phase skip branch before reading the phase totals:
    // that branch publishes `compile_warmup_programs` as a measured zero but
    // records no `freeze_warmup` span, so the presence loop below would fail on
    // `freeze_warmup` and never reach this diagnostic. Checking the counter
    // first makes the failure name its cause.
    let counters = record["counters"]
        .as_object()
        .unwrap_or_else(|| panic!("counters is not an object:\n{text}"));
    assert!(
        !counters.contains_key("rb_warmup_skipped_no_phase"),
        "the warmup compile pass was skipped; the config must author a warmup phase:\n{text}"
    );
    // Not skipping is not the same as compiling: a pass whose conversations all
    // decline to compile still freezes the base store, so the freeze spans below
    // would describe only the base store. `rb_warmup_conversations` counts
    // attempts, incremented before every decline path, so it cannot prove a
    // program was pushed. `rb_warmup_program_push` is incremented only after
    // `builder.node(...)` succeeds, so a positive value proves at least one
    // warmup program reached the store the freeze publishes.
    assert!(
        counters
            .get("rb_warmup_program_push")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            > 0,
        "the warmup compile pass pushed no program, so the freeze spans below \
         would not describe the warmup path:\n{text}"
    );

    let totals = record["phase_totals_ns"]
        .as_object()
        .unwrap_or_else(|| panic!("phase_totals_ns is not an object:\n{text}"));
    for phase in [
        "resident_bind",
        "compile_bound_programs",
        "compile_static_envelopes",
        "compile_warmup_programs",
        "compile_request_programs",
        "freeze_warmup",
        "validate_warmup_freeze",
        "freeze_request",
        "validate_request_freeze",
    ] {
        assert!(
            totals.contains_key(phase),
            "phase {phase:?} missing from the record:\n{text}"
        );
    }

    // Direct children of `resident_bind`; nested freeze/validate spans are
    // counted inside their compile pass and must not be added again.
    let direct_children = [
        "compile_bound_programs",
        "compile_static_envelopes",
        "compile_warmup_programs",
        "compile_request_programs",
    ];
    let parent = totals["resident_bind"].as_u64().unwrap_or_default();
    let children: u64 = direct_children
        .iter()
        .map(|phase| totals[*phase].as_u64().unwrap_or_default())
        .sum();
    assert!(
        children <= parent,
        "direct children sum to {children}ns, exceeding the {parent}ns resident_bind parent:\n{text}"
    );

    // Publication spans carry the cheap size readings that let a reader see the
    // arena grow and correlate the validation cost with it.
    let spans = record["spans"]
        .as_array()
        .unwrap_or_else(|| panic!("spans is not an array:\n{text}"));
    let freeze = |phase: &str| {
        spans
            .iter()
            .find(|span| span["phase"] == phase)
            .unwrap_or_else(|| panic!("no {phase} span:\n{text}"))
    };
    let warmup = freeze("freeze_warmup");
    let request = freeze("freeze_request");
    for span in [warmup, request] {
        assert!(
            span["arena"]["entries"].as_u64().is_some()
                && span["arena"]["program_nodes"].as_u64().is_some(),
            "publication span must carry arena counts: {span}\n{text}"
        );
    }
    assert!(
        request["arena"]["program_nodes"]
            .as_u64()
            .unwrap_or_default()
            >= warmup["arena"]["program_nodes"]
                .as_u64()
                .unwrap_or_default(),
        "the arena must not shrink between publications:\n{text}"
    );
}

/// The dominant `compose_freeze` phase is attributed to its children.
///
/// `compose_freeze` is the whole compose-and-assemble pipeline. The recorder
/// reports the composer, the common-context pass, the content freeze, the program-arena finish, and
/// dataset assembly, whose own validation/index stages nest under it.
#[test]
fn compose_freeze_is_attributed_to_its_children() {
    let (_files, path) = fixture();
    // Present extra bodies exercise the cold authored-generate decode, rather
    // than timing only the no-handle loop. Keep every row an ordinary request.
    std::fs::write(
        &path,
        concat!(
            "{\"text\":\"alpha\",\"extra\":{\"generate\":true}}\n",
            "{\"text\":\"beta\",\"extra\":{\"generate\":true}}\n",
            "{\"text\":\"gamma\",\"extra\":{\"generate\":true}}\n",
        ),
    )
    .unwrap();
    let run = run_config_with_env(&dataset_config(&path), &[], &[(TIMING_ENV, "1")]);
    run.assert_success();
    let (record, text) = timing_record(&run);
    let totals = record["phase_totals_ns"]
        .as_object()
        .unwrap_or_else(|| panic!("phase_totals_ns is not an object:\n{text}"));
    for phase in [
        "compose_freeze",
        "compose_rows",
        "apply_common_contexts",
        "content_freeze",
        "program_finish",
        "dataset_assemble",
        "compose_state",
        "compose_tokenize",
        "compose_rows_loop",
        "program_validate",
        "message_programs_validate",
        "message_patches_validate",
        "conversation_validate",
        "dag_validate",
        "authored_generate_project",
        "metadata_project",
        "selection_compile",
        "context_roots_compile",
    ] {
        assert!(
            totals.contains_key(phase),
            "phase {phase:?} missing from the record:\n{text}"
        );
    }

    // Direct children of `compose_freeze`; the assembly stages nest inside
    // `dataset_assemble` and must not be added again.
    let direct_children = [
        "compose_rows",
        "apply_common_contexts",
        "content_freeze",
        "program_finish",
        "dataset_assemble",
    ];
    let parent = totals["compose_freeze"].as_u64().unwrap_or_default();
    let children: u64 = direct_children
        .iter()
        .map(|phase| totals[*phase].as_u64().unwrap_or_default())
        .sum();
    assert!(
        children <= parent,
        "direct children sum to {children}ns, exceeding the {parent}ns compose_freeze parent:\n{text}"
    );

    // The assembly stages nest inside `dataset_assemble` and cannot sum past it.
    let assembly_children = [
        "program_validate",
        "message_programs_validate",
        "message_patches_validate",
        "conversation_validate",
        "dag_validate",
        "authored_generate_project",
        "metadata_project",
        "selection_compile",
        "context_roots_compile",
    ];
    let assembly = totals["dataset_assemble"].as_u64().unwrap_or_default();
    let nested: u64 = assembly_children
        .iter()
        .map(|phase| totals[*phase].as_u64().unwrap_or_default())
        .sum();
    assert!(
        nested <= assembly,
        "assembly children sum to {nested}ns, exceeding the {assembly}ns dataset_assemble parent:\n{text}"
    );

    // The composer's own stages nest inside `compose_rows` and cannot sum past it.
    let composer_children = ["compose_state", "compose_tokenize", "compose_rows_loop"];
    let composer = totals["compose_rows"].as_u64().unwrap_or_default();
    let composer_nested: u64 = composer_children
        .iter()
        .map(|phase| totals[*phase].as_u64().unwrap_or_default())
        .sum();
    assert!(
        composer_nested <= composer,
        "composer children sum to {composer_nested}ns, exceeding the {composer}ns compose_rows parent:\n{text}"
    );

    // Both freezes carry the cheap size readings that let a reader correlate
    // cost with the arena they published.
    let spans = record["spans"]
        .as_array()
        .unwrap_or_else(|| panic!("spans is not an array:\n{text}"));
    assert!(
        spans
            .iter()
            .any(|span| span["phase"] == "authored_generate_project"),
        "authored-generate decoding must appear in the raw timing spans:\n{text}"
    );
    for phase in ["content_freeze", "program_finish"] {
        let span = spans
            .iter()
            .find(|span| span["phase"] == phase)
            .unwrap_or_else(|| panic!("no {phase} span:\n{text}"));
        assert!(
            span["arena"]["entries"].as_u64().is_some()
                && span["arena"]["program_nodes"].as_u64().is_some(),
            "{phase} must carry arena counts: {span}\n{text}"
        );
    }
}

/// Checked-in graph corpora, resolved from this crate's manifest directory.
const CONDITIONAL_GRAPH_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/e2e/fixtures/conditional/conditional_shopping.yaml"
);
const DAG_JSONL_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/fixtures/dag/multi_root_single_turn.dag.jsonl"
);

/// A graph dataset authored against `format`, in the same Config-v2 shape the
/// other dry-run suites use.
///
/// `extra` is appended at the `benchmark` level; a WEKA run needs it to select
/// the graph engine, because an unset selector keeps WEKA on the trajectory
/// reconstruction pipeline and never reaches the graph adapter.
fn graph_dataset_config(path: &str, format: &str, extra: &str) -> String {
    format!(
        r#"schemaVersion: "2.0"
randomSeed: 17
benchmark:
  model: m
  tokenizer: {{name: cl100k_base}}
  transport: {{type: dry_run, clock: sim, ttft_ms: 10, itl_ms: 2}}
  endpoint: {{type: chat, url: "http://dry-run.invalid:8000"}}
  dataset: {{type: file, path: {path}, format: {format}}}
  profiling: {{type: concurrency, sessions: 1, concurrency: 1}}
{extra}  artifacts:
    dir: $ARTIFACT_DIR
    records: [jsonl]
"#
    )
}

/// Read and decode the load-timing artifact of a run that must have written it.
fn timing_record(run: &common::Run) -> (Value, String) {
    let artifact_path = run.artifacts.dir.join("dataset-load-timings.json");
    let raw = std::fs::read(&artifact_path).unwrap_or_else(|error| {
        panic!(
            "missing {}: {error}\nstdout:\n{}\nstderr:\n{}",
            artifact_path.display(),
            String::from_utf8_lossy(&run.output.stdout),
            String::from_utf8_lossy(&run.output.stderr),
        )
    });
    let text = String::from_utf8_lossy(&raw).into_owned();
    let record: Value = serde_json::from_slice(&raw)
        .unwrap_or_else(|error| panic!("artifact is not JSON ({error}):\n{text}"));
    assert_eq!(record["instrument"]["revision"], 12, "{text}");
    (record, text)
}

/// The public `--input-file` journey must not persist authored URL credentials
/// in either diagnostic mode. Each run downloads from this loopback-only source
/// with a fresh cache, so a cached or failed materialization cannot pass.
#[test]
fn remote_input_credentials_are_redacted_from_every_timing_artifact() {
    const REMOTE_CORPUS: &str = concat!(
        "{\"text\":\"alpha\"}\n",
        "{\"text\":\"beta\"}\n",
        "{\"text\":\"gamma\"}\n",
    );
    const USER: &str = "dataset-source-user";
    const PASSWORD: &str = "dataset-source-password";
    const SIGNATURE: &str = "dataset-source-signature";

    let server = common::LoopbackFetchCounter::start(REMOTE_CORPUS);
    let authority_and_path = server
        .url
        .strip_prefix("http://")
        .expect("loopback source is HTTP");
    let (_files, local_path) = fixture();
    let cases: [(&str, &[(&str, &str)]); 4] = [
        ("timing", &[(TIMING_ENV, "1")]),
        ("allocations", &[(ALLOCATIONS_ENV, "1")]),
        ("both", &[(TIMING_ENV, "1"), (ALLOCATIONS_ENV, "1")]),
        ("neither", &[]),
    ];
    for (mode, switches) in cases {
        let cache = tempfile::tempdir().expect("isolated remote cache");
        let authored = format!(
            "http://{USER}:{PASSWORD}@{authority_and_path}?X-Amz-Signature={SIGNATURE}&keep=one"
        );
        let mut env = switches.to_vec();
        env.extend([
            ("HF_HUB_OFFLINE", "0"),
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().expect("UTF-8 cache path"),
            ),
        ]);
        let hits_before = server.hits();
        let run = run_config_with_env(
            &dataset_config(&local_path),
            &["--input-file", &authored],
            &env,
        );
        run.assert_success();
        assert!(
            server.hits() > hits_before,
            "{mode} run did not materialize the controlled HTTP source"
        );

        let artifact_path = run.artifacts.dir.join("dataset-load-timings.json");
        if mode == "neither" {
            assert!(
                !artifact_path.exists(),
                "an un-gated run must not collect load timings"
            );
            continue;
        }
        let (record, text) = timing_record(&run);
        for canary in [USER, PASSWORD, SIGNATURE] {
            assert!(
                !text.contains(canary),
                "{mode} artifact leaked {canary:?}: {text}"
            );
        }
        let source = &record["source"];
        assert_eq!(
            source["path"],
            format!("http://<redacted>@{authority_and_path}?X-Amz-Signature=<redacted>&keep=one"),
            "{mode} source path was not redacted honestly: {text}"
        );
        assert_eq!(source["kind"], "file", "{text}");
        assert_eq!(source["is_remote_ref"], true, "{text}");
        assert_eq!(source["seed"].as_u64(), Some(17), "{text}");
        assert_eq!(
            source["content"]["bytes"].as_u64(),
            Some(REMOTE_CORPUS.len() as u64),
            "{text}"
        );
        assert!(
            source["resolved_path"].as_str().is_some_and(|path| {
                std::path::Path::new(path).is_absolute()
                    && !path.starts_with("http://")
                    && !path.starts_with("https://")
            }),
            "resolved path must remain the useful local materialization: {text}"
        );
    }
}

/// A graph adapter that never touched the recorder still records a dataset
/// phase, and the record says the load was measured.
///
/// `conditional_graph` records a dataset phase through the trait default, so
/// the artifact's `timing_collected: true` is backed by a measured phase. The
/// adapter itself knows nothing about timing, so this asserts the trait
/// default, not a per-format opt-in.
#[test]
fn conditional_graph_load_records_a_dataset_phase() {
    let run = run_config_with_env(
        &graph_dataset_config(CONDITIONAL_GRAPH_FIXTURE, "conditional_graph", ""),
        &[],
        &[(TIMING_ENV, "1")],
    );
    run.assert_success();
    let (record, text) = timing_record(&run);
    let totals = record["phase_totals_ns"]
        .as_object()
        .unwrap_or_else(|| panic!("phase_totals_ns is not an object:\n{text}"));
    assert!(
        totals.contains_key("graph_input_load"),
        "the graph adapter must contribute its dataset phase:\n{text}"
    );
    assert!(
        totals.contains_key("tokenizer_load"),
        "preparation phases are still recorded:\n{text}"
    );
    assert_eq!(record["timing_collected"], true, "{text}");
    assert_eq!(record["timing_status"], "collected", "{text}");
}

/// The same property for a second adapter that is not a recorded-trace
/// compiler, so the coverage claim does not rest on one format.
#[test]
fn dag_jsonl_load_records_a_dataset_phase() {
    let run = run_config_with_env(
        &graph_dataset_config(DAG_JSONL_FIXTURE, "dag_jsonl", ""),
        &[],
        &[(TIMING_ENV, "1")],
    );
    run.assert_success();
    let (record, text) = timing_record(&run);
    let totals = record["phase_totals_ns"]
        .as_object()
        .unwrap_or_else(|| panic!("phase_totals_ns is not an object:\n{text}"));
    assert!(
        totals.contains_key("graph_input_load"),
        "the graph adapter must contribute its dataset phase:\n{text}"
    );
    assert_eq!(record["timing_collected"], true, "{text}");
    // A graph load names its input exactly as a scheduled load does: this is a
    // local file, so the record carries a path and the size one metadata read
    // established, and says no digest was computed.
    let source = &record["source"];
    assert_eq!(source["kind"], "file", "{text}");
    assert!(
        source["path"]
            .as_str()
            .is_some_and(|path| path.ends_with("multi_root_single_turn.dag.jsonl")),
        "the graph record must name the authored path:\n{text}"
    );
    assert_eq!(source["seed"].as_u64(), Some(17), "{text}");
    assert!(
        source["content"]["bytes"].as_u64().unwrap_or_default() > 0,
        "{text}"
    );
    assert!(source["content"]["digest"].is_null(), "{text}");
    assert!(
        source["content"]["digest_status"]
            .as_str()
            .is_some_and(|status| !status.is_empty()),
        "{text}"
    );
}

/// Minimal one-trace WEKA corpus (the shape the composition-controls suite
/// uses), so the WEKA leg does not depend on an external fixture.
const WEKA_CORPUS: &str = concat!(
    "{\"id\":\"t\",\"models\":[\"m\"],\"block_size\":16,\"hash_id_scope\":\"local\",",
    "\"tool_tokens\":0,\"system_tokens\":0,",
    "\"requests\":[{\"t\":0.0,\"type\":\"n\",\"model\":\"m\",\"in\":16,\"out\":4,",
    "\"hash_ids\":[1],\"input_types\":[\"text\"],\"output_types\":[\"text\"],",
    "\"stop\":\"end_turn\",\"api_time\":0.05,\"think_time\":0.0}]}\n"
);

/// `weka_trace` publishes its own recorded-trace sub-phases inside the shared
/// envelope.
#[test]
fn weka_trace_keeps_its_recorded_trace_phases() {
    let directory = tempfile::tempdir().expect("WEKA corpus directory");
    let path = directory.path().join("corpus.jsonl");
    std::fs::write(&path, WEKA_CORPUS).expect("write WEKA corpus");
    let run = run_config_with_env(
        &graph_dataset_config(
            &path.display().to_string(),
            "weka_trace",
            "  replay_engine: graph\n",
        ),
        &[],
        &[(TIMING_ENV, "1")],
    );
    run.assert_success();
    let (record, text) = timing_record(&run);
    let totals = record["phase_totals_ns"]
        .as_object()
        .unwrap_or_else(|| panic!("phase_totals_ns is not an object:\n{text}"));
    for phase in [
        "tokenizer_load",
        "load_documents",
        "parse_traces",
        "normalize_timestamps",
        "build_corpus",
        "parallel_lower",
        "merge_pools",
        "graph_input_load",
    ] {
        assert!(
            totals.contains_key(phase),
            "phase {phase:?} missing from the WEKA record:\n{text}"
        );
    }
    assert_eq!(record["timing_collected"], true, "{text}");
    // The graph load names the input it read, so a receipt can classify the
    // source instead of seeing a null and assuming the run consulted caches.
    let source = &record["source"];
    assert_eq!(source["kind"], "file", "{text}");
    let authored = path.display().to_string();
    let canonical = std::fs::canonicalize(&path)
        .ok()
        .and_then(|path| path.to_str().map(str::to_owned));
    let recorded = source["path"].as_str().unwrap_or_default();
    assert!(
        recorded == authored || canonical.as_deref() == Some(recorded),
        "source path {recorded:?} is neither the authored {authored:?} nor its canonical form:\n{text}"
    );
    assert_eq!(source["seed"].as_u64(), Some(17), "{text}");
    assert_eq!(
        source["content"]["bytes"].as_u64(),
        Some(std::fs::metadata(&path).expect("fixture metadata").len()),
        "{text}"
    );
    assert!(source["content"]["digest"].is_null(), "{text}");
    assert_eq!(
        source["content"]["digest_status"],
        "not computed: digesting the source would add a second full read inside the measured load region; record the fixture digest beside this artifact",
        "{text}"
    );
}

/// A directory source — the common recorded-trace shape — reports no byte count
/// and no digest, because the directory's inode length is not the bytes a load
/// consumes and digesting it would mean reading every file inside the measured
/// region.
#[test]
fn weka_trace_directory_source_reports_no_byte_count_or_digest() {
    let directory = tempfile::tempdir().expect("WEKA corpus directory");
    std::fs::write(directory.path().join("corpus.json"), WEKA_CORPUS).expect("write WEKA corpus");
    let run = run_config_with_env(
        &graph_dataset_config(
            &directory.path().display().to_string(),
            "weka_trace",
            "  replay_engine: graph\n",
        ),
        &[],
        &[(TIMING_ENV, "1")],
    );
    run.assert_success();
    let (record, text) = timing_record(&run);
    let source = &record["source"];
    assert_eq!(source["kind"], "file", "{text}");
    let authored = directory.path().display().to_string();
    let canonical = std::fs::canonicalize(directory.path())
        .ok()
        .and_then(|path| path.to_str().map(str::to_owned));
    let recorded = source["path"].as_str().unwrap_or_default();
    assert!(
        recorded == authored || canonical.as_deref() == Some(recorded),
        "the directory source must name the path that was read: {recorded:?}\n{text}"
    );
    assert!(
        source["content"]["bytes"].is_null(),
        "a directory's inode length is not the bytes its load consumed:\n{text}"
    );
    assert!(source["content"]["digest"].is_null(), "{text}");
    assert!(
        source["content"]["digest_status"]
            .as_str()
            .is_some_and(|status| status.contains("directory of files")),
        "the record must name the traversal it did not perform:\n{text}"
    );
}

/// `otel_genai` publishes its own load sub-phases inside the shared envelope.
///
/// One opaque `graph_input_load` span would leave its load unattributable; the
/// sub-phases name the read, grouping, lowering and freeze terms.
#[test]
fn otel_genai_publishes_its_load_sub_phases() {
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/graph_tools/collapsed-replay.otel.json");
    let run = run_config_with_env(
        &graph_dataset_config(&fixture.display().to_string(), "otel_genai", ""),
        &[],
        &[(TIMING_ENV, "1")],
    );
    run.assert_success();
    let (record, text) = timing_record(&run);
    let totals = record["phase_totals_ns"]
        .as_object()
        .unwrap_or_else(|| panic!("phase_totals_ns is not an object:\n{text}"));
    for phase in [
        "tokenizer_load",
        "otel_read_documents",
        "otel_group_traces",
        "otel_lower_traces",
        "otel_freeze",
        "graph_input_load",
    ] {
        assert!(
            totals.contains_key(phase),
            "phase {phase:?} missing from the otel_genai record:\n{text}"
        );
    }
    assert_eq!(record["timing_collected"], true, "{text}");
}

/// A WEKA run on the trajectory reconstruction engine measures its load.
///
/// The trajectory engine is the deliberate default for WEKA inputs, so a
/// default `weka_trace` run takes it. The trajectory arm records its own dataset-phase
/// envelope and sub-phases (not only preparation spans), so `timing_collected`
/// is true and the artifact says the load was measured.
#[test]
fn trajectory_weka_run_records_its_dataset_load_phases() {
    let directory = tempfile::tempdir().expect("WEKA corpus directory");
    let path = directory.path().join("corpus.jsonl");
    std::fs::write(&path, WEKA_CORPUS).expect("write WEKA corpus");
    // No `replay_engine: graph`, so the run keeps the trajectory default and never
    // reaches the graph adapter.
    let run = run_config_with_env(
        &graph_dataset_config(&path.display().to_string(), "weka_trace", ""),
        &[],
        &[(TIMING_ENV, "1")],
    );
    run.assert_success();
    let (record, text) = timing_record(&run);
    assert_eq!(
        record["timing_collected"], true,
        "the trajectory engine must measure its own load:\n{text}"
    );
    assert_eq!(record["timing_status"], "collected", "{text}");
    assert_ne!(record["total_ns"], 0, "{text}");
    let totals = record["phase_totals_ns"]
        .as_object()
        .unwrap_or_else(|| panic!("phase_totals_ns is not an object:\n{text}"));
    for phase in [
        "tokenizer_load",
        "legacy_weka_load",
        "legacy_weka_corpus",
        "legacy_weka_source",
        "legacy_weka_reconstruct",
        "legacy_weka_lanes",
        "legacy_weka_compile",
    ] {
        assert!(
            totals.contains_key(phase),
            "phase {phase:?} missing from the trajectory WEKA record:\n{text}"
        );
    }
    assert!(
        !totals.contains_key("graph_input_load"),
        "the trajectory engine must not borrow the graph adapter's phase names:\n{text}"
    );
    // The routing is observable from the artifact: the trajectory phases above are
    // absent from a graph run, whose record carries `graph_input_load` instead.
}

/// A failed load publishes an honest failure record instead of nothing.
///
/// An empty `weka_trace` corpus fails with `WEKA source contains no traces`.
/// The record is written even when the load fails, so a slow, stuck, or
/// crashed load is distinguishable from one that was never measured.
#[test]
fn failed_load_publishes_an_honest_failure_record() {
    let directory = tempfile::tempdir().expect("WEKA corpus directory");
    let path = directory.path().join("corpus.jsonl");
    // An empty corpus parses to zero documents, which the graph adapter refuses.
    std::fs::write(&path, "").expect("write empty WEKA corpus");
    let run = run_config_with_env(
        &graph_dataset_config(
            &path.display().to_string(),
            "weka_trace",
            "  replay_engine: graph\n",
        ),
        &[],
        &[(TIMING_ENV, "1")],
    );
    assert!(!run.success(), "an empty WEKA corpus must fail the run");
    assert!(
        run.diagnostics().contains("WEKA source contains no traces"),
        "unexpected diagnostics:\n{}",
        run.diagnostics()
    );

    // The artifact must exist, parse, and say the load failed. A record that
    // claimed a completed load for this run would be worse than no record.
    let (record, text) = timing_record(&run);
    assert_eq!(record["load_outcome"], "failed", "{text}");
    assert_eq!(
        record["timing_status"], "failed: the load did not complete",
        "a failed load must never be reported as collected timing:\n{text}"
    );
    assert!(
        record["failure"]
            .as_str()
            .is_some_and(|failure| failure.contains("WEKA source contains no traces")),
        "the record must name the failure it observed:\n{text}"
    );
    // Whatever ran before the failure is still carried, so a reader can see
    // where the load stopped instead of only that it did.
    assert!(
        record["phase_totals_ns"]
            .as_object()
            .is_some_and(|totals| totals.contains_key("tokenizer_load")),
        "the preparation phase this path observed must be recorded:\n{text}"
    );
}

#[test]
fn measured_run_writes_no_timing_artifact() {
    let (_files, path) = fixture();
    // Neither switch set: the instrumentation must stay inert, so no record is
    // written and no clock is read on this path.
    let run = run_config(&dataset_config(&path));
    run.assert_success();
    assert!(
        !run.artifacts.dir.join("dataset-load-timings.json").exists(),
        "an un-gated run must not collect load timings"
    );
}

#[test]
fn allocation_mode_labels_an_uninstrumented_build_honestly() {
    let (_files, path) = fixture();
    let run = run_config_with_env(&dataset_config(&path), &[], &[(ALLOCATIONS_ENV, "1")]);
    run.assert_success();
    let raw = std::fs::read(run.artifacts.dir.join("dataset-load-timings.json"))
        .expect("allocation mode must still write the record");
    let text = String::from_utf8_lossy(&raw).into_owned();
    let record: Value = serde_json::from_slice(&raw).expect("valid JSON");
    let allocations = &record["allocations"];
    assert_eq!(allocations["requested"], true, "{text}");
    // Elapsed measurement and allocation counting must not share a region, so
    // allocation mode skips wall-clock spans entirely.
    assert_eq!(record["timing_collected"], false, "{text}");
    assert_eq!(record["total_ns"], 0, "{text}");
    assert_eq!(record["spans"].as_array().map(Vec::len), Some(0), "{text}");
    // The record must never claim a measured zero for a build that cannot
    // count. The default test binary does not enable `alloc-probe`.
    if allocations["counting_allocator"] == false {
        assert_eq!(
            allocations["status"], "not measured: binary has no counting allocator",
            "{text}"
        );
        assert!(allocations["total"].is_null(), "{text}");
        // The allocator peak is on the same axis and must be absent for the
        // same reason: an un-instrumented build has no peak to report, and a
        // zero would be read as a measurement.
        let allocator_peak = &record["peak_memory"]["allocator_outstanding_peak"];
        assert!(
            allocator_peak["bytes"].is_null(),
            "an un-instrumented build must not report a peak number:\n{text}"
        );
        assert_eq!(
            allocator_peak["status"], "not measured: binary has no counting allocator",
            "{text}"
        );
    }
    // The kernel RSS watermark is independent of the allocator and of the
    // wall-clock mode, so it is collected in allocation mode too.
    assert_eq!(
        record["peak_memory"]["unit"], "bytes",
        "peak memory must state its unit:\n{text}"
    );
    assert_eq!(
        record["peak_memory"]["process_rss_hwm"]["status"], "measured",
        "the kernel watermark is collected alongside allocation accounting:\n{text}"
    );
    assert!(
        record["peak_memory"]["process_rss_hwm"]["bytes"]
            .as_u64()
            .unwrap_or_default()
            > 0,
        "a running process has resident memory:\n{text}"
    );
}

/// Allocation accounting must observe the load the recorder measures.
///
/// Guards against a scope mismatch: the product recorder opens
/// a process-global interval and reads the process-global counters, so an
/// allocator that forwards only to the thread-local scope reports a `measured`
/// zero over a load that parses a real corpus. A 24-second parse cannot request
/// zero bytes, and neither can this fixture.
#[test]
#[cfg(feature = "alloc-probe")]
fn allocation_mode_counts_a_real_load() {
    let (_files, path) = non_trivial_fixture(512);
    let run = run_config_with_env(
        &dataset_config_with_entries(&path, 512),
        &[],
        &[(ALLOCATIONS_ENV, "1")],
    );
    run.assert_success();

    let raw = std::fs::read(run.artifacts.dir.join("dataset-load-timings.json"))
        .expect("allocation mode must write the record");
    let text = String::from_utf8_lossy(&raw).into_owned();
    let record: Value = serde_json::from_slice(&raw)
        .unwrap_or_else(|error| panic!("artifact is not JSON ({error}):\n{text}"));
    let allocations = &record["allocations"];

    assert_eq!(
        allocations["counting_allocator"], true,
        "the test binary must be built with `--features alloc-probe`:\n{text}"
    );
    assert_eq!(
        allocations["status"], "measured",
        "a counting allocator must not report an unmeasured load:\n{text}"
    );
    let total = &allocations["total"];
    let count = total["count"].as_u64().unwrap_or_default();
    let bytes = total["bytes"].as_u64().unwrap_or_default();
    assert!(
        count > 0,
        "a non-trivial load cannot allocate nothing; the allocator is not \
         feeding the scope the recorder reads:\n{text}"
    );
    assert!(
        bytes > 0,
        "a non-trivial load cannot request zero bytes:\n{text}"
    );

    // The per-phase timeline must be real too, not only the final total: a
    // zero mark proves the cumulative readings never observed the load.
    let marks = allocations["cumulative_marks"]
        .as_array()
        .unwrap_or_else(|| panic!("cumulative_marks is not an array:\n{text}"));
    assert!(!marks.is_empty(), "no phase marks recorded:\n{text}");
    assert!(
        marks
            .iter()
            .any(|mark| mark["count"].as_u64().unwrap_or_default() > 0),
        "every cumulative mark is zero over a load that ran phases:\n{text}"
    );
    let last = marks.last().expect("non-empty marks");
    assert!(
        last["count"].as_u64().unwrap_or_default() <= count,
        "the final mark cannot exceed the interval total:\n{text}"
    );
}

/// Peak memory is memory usage; cumulative allocated bytes are not.
///
/// This is the reason the peak field exists. A load allocates and frees
/// repeatedly, so its cumulative total is far above anything it ever held at
/// once. If the reported peak equalled the cumulative total, the instrument
/// would be reporting the wrong thing, so the assertion here is strictly
/// `peak < cumulative`.
#[test]
#[cfg(feature = "alloc-probe")]
fn allocator_peak_is_below_cumulative_allocated_bytes() {
    let (_files, path) = non_trivial_fixture(512);
    let run = run_config_with_env(
        &dataset_config_with_entries(&path, 512),
        &[],
        &[(ALLOCATIONS_ENV, "1")],
    );
    run.assert_success();

    let raw = std::fs::read(run.artifacts.dir.join("dataset-load-timings.json"))
        .expect("allocation mode must write the record");
    let text = String::from_utf8_lossy(&raw).into_owned();
    let record: Value = serde_json::from_slice(&raw)
        .unwrap_or_else(|error| panic!("artifact is not JSON ({error}):\n{text}"));

    let peak_memory = &record["peak_memory"];
    assert_eq!(peak_memory["unit"], "bytes", "{text}");

    let allocator_peak = &peak_memory["allocator_outstanding_peak"];
    assert_eq!(
        allocator_peak["scope"], "allocator_outstanding",
        "the allocator peak must state its scope:\n{text}"
    );
    assert_eq!(
        allocator_peak["status"], "measured",
        "the counting allocator must produce a peak in allocation mode:\n{text}"
    );
    let peak = allocator_peak["bytes"]
        .as_u64()
        .unwrap_or_else(|| panic!("a measured peak must carry bytes:\n{text}"));

    let cumulative = record["allocations"]["total"]["bytes"]
        .as_u64()
        .unwrap_or_else(|| panic!("the cumulative total must be present:\n{text}"));
    assert!(
        cumulative > 0,
        "a non-trivial load cannot request zero bytes:\n{text}"
    );
    assert!(
        peak < cumulative,
        "peak outstanding ({peak} bytes) must be below cumulative allocated \
         ({cumulative} bytes); equality would mean the instrument is reporting \
         cumulative bytes as memory usage:\n{text}"
    );

    // The kernel watermark is collected on the same run and is whole-process.
    let rss = &peak_memory["process_rss_hwm"];
    assert_eq!(rss["status"], "measured", "{text}");
    assert_eq!(rss["scope"], "process_rss_hwm", "{text}");
    assert!(
        rss["bytes"].as_u64().unwrap_or_default() > 0,
        "a running process has resident memory:\n{text}"
    );
}

/// With both switches set, allocation accounting owns the region and wall-clock
/// collection is skipped rather than corrupted by counter contention.
#[test]
fn allocations_take_precedence_over_elapsed_timing() {
    let (_files, path) = fixture();
    let run = run_config_with_env(
        &dataset_config(&path),
        &[],
        &[(TIMING_ENV, "1"), (ALLOCATIONS_ENV, "1")],
    );
    run.assert_success();

    let raw = std::fs::read(run.artifacts.dir.join("dataset-load-timings.json"))
        .expect("allocation mode must write the record");
    let text = String::from_utf8_lossy(&raw).into_owned();
    let record: Value = serde_json::from_slice(&raw).expect("valid JSON");

    assert_eq!(record["allocations"]["requested"], true, "{text}");
    // Wall-clock spans must be skipped, and the record must say so.
    assert_eq!(record["timing_collected"], false, "{text}");
    assert_eq!(record["total_ns"], 0, "{text}");
    assert_eq!(record["spans"].as_array().map(Vec::len), Some(0), "{text}");
    assert_eq!(
        record["phase_totals_ns"]
            .as_object()
            .map(serde_json::Map::len),
        Some(0),
        "no phase total may be reported for a skipped wall-clock collection:\n{text}"
    );
}
