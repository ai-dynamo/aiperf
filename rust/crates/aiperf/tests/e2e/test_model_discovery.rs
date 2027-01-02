// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Endpoint model discovery: an unauthored model, or the reserved `auto`
//! spelling, resolves from the endpoint's model listing.
//!
//! The mock server
//! advertises exactly the models `MockServerConfig::models` names, so these
//! cases pin the adoption and every refusal against a real listing.

use crate::common;
use common::*;

use aiperf_mock_server::config::MockServerConfig;

/// A mock serving exactly the named models, with no warmup or scheduler noise.
fn serving(models: &[&str]) -> MockServerConfig {
    MockServerConfig {
        fast: true,
        workers: 1,
        models: models.iter().map(|model| (*model).to_string()).collect(),
        ..MockServerConfig::default()
    }
}

/// The model the run actually sent, read from the recorded request payloads.
fn sent_model(r: &RunResult) -> String {
    r.artifacts.inputs()["data"][0]["payloads"][0]["model"]
        .as_str()
        .unwrap_or_else(|| panic!("the recorded payload carries no model:\n{}", r.stdout))
        .to_owned()
}

const RUN_ARGS: &str = "--endpoint-type chat --streaming --concurrency 1 \
                        --request-count 2 --workers-max 1 --ui none";

/// An omitted `--model` is not a missing model: the endpoint is asked.
#[tokio::test]
async fn omitted_model_adopts_the_single_served_model() {
    let h = AIPerfHarness::new_with(serving(&["mock-model"])).await;
    let r = h.run_timeout(&format!("--url {} {RUN_ARGS}", h.mock.url), 120);
    assert_eq!(r.exit_code, 0, "stderr:\n{}", r.stderr);
    assert_eq!(sent_model(&r), "mock-model");
}

/// The reserved spelling means the same thing as omitting the flag.
#[tokio::test]
async fn auto_model_adopts_the_single_served_model() {
    let h = AIPerfHarness::new_with(serving(&["mock-model"])).await;
    let r = h.run_timeout(
        &format!("--model auto --url {} {RUN_ARGS}", h.mock.url),
        120,
    );
    assert_eq!(r.exit_code, 0, "stderr:\n{}", r.stderr);
    assert_eq!(sent_model(&r), "mock-model");
}

/// A config file's `model: auto` is the same reserved spelling.
#[tokio::test]
async fn config_auto_model_adopts_the_single_served_model() {
    let h = AIPerfHarness::new_with(serving(&["mock-model"])).await;
    let dir = tempfile::tempdir().expect("temp dir");
    let config = dir.path().join("config.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
             \x20 model: auto\n\
             \x20 endpoint:\n\
             \x20   url: {}\n\
             \x20   type: chat\n\
             \x20 dataset:\n\
             \x20   type: synthetic\n\
             \x20   prompts:\n\
             \x20     isl: 8\n\
             \x20     osl: 4\n\
             \x20 phases:\n\
             \x20   type: concurrency\n\
             \x20   concurrency: 1\n\
             \x20   requests: 2\n",
            h.mock.url
        ),
    )
    .expect("write config");
    let r = h.run_timeout(
        &format!(
            "--config {} --streaming --workers-max 1 --ui none",
            config.display()
        ),
        120,
    );
    assert_eq!(r.exit_code, 0, "stderr:\n{}", r.stderr);
    assert_eq!(sent_model(&r), "mock-model");
}

/// Several served models are ambiguous: nothing is guessed, and the refusal
/// names every candidate so the operator can choose.
#[tokio::test]
async fn ambiguous_listing_is_refused_and_names_every_model() {
    let h = AIPerfHarness::new_with(serving(&["alpha-model", "beta-model"])).await;
    let r = h.run_timeout(&format!("--url {} {RUN_ARGS}", h.mock.url), 120);
    assert_ne!(r.exit_code, 0, "an ambiguous listing must not run");
    assert!(
        r.stderr.contains("serves 2 models"),
        "the refusal must count the candidates; stderr:\n{}",
        r.stderr
    );
    assert!(
        r.stderr.contains("alpha-model") && r.stderr.contains("beta-model"),
        "the refusal must name every candidate; stderr:\n{}",
        r.stderr
    );
    assert!(
        r.stderr.contains("pass --model <name>"),
        "the refusal must carry the remedy; stderr:\n{}",
        r.stderr
    );
}

/// The reserved spelling cannot be mixed with explicit names: it would
/// otherwise silently become a literal model called `auto`.
#[tokio::test]
async fn auto_mixed_with_other_names_is_refused() {
    let h = AIPerfHarness::new_with(serving(&["mock-model"])).await;
    let r = h.run_timeout(
        &format!(
            "--model auto --model mock-model --url {} {RUN_ARGS}",
            h.mock.url
        ),
        120,
    );
    assert_ne!(r.exit_code, 0, "`auto` alongside names must not run");
    assert!(
        r.stderr
            .contains("cannot be combined with other model names"),
        "stderr:\n{}",
        r.stderr
    );
}

/// A served model literally named `auto` collides with the reserved discovery
/// spelling: adopting it would only be refused later by `materialize_models`,
/// blaming a surface that did in fact query this endpoint. The run must refuse
/// where the endpoint that served it is known, and name the real problem.
#[tokio::test]
async fn served_model_named_auto_is_refused() {
    let h = AIPerfHarness::new_with(serving(&["auto"])).await;
    let r = h.run_timeout(
        &format!("--model auto --url {} {RUN_ARGS}", h.mock.url),
        120,
    );
    assert_ne!(
        r.exit_code, 0,
        "a served model named `auto` must not be adopted; stderr:\n{}",
        r.stderr
    );
    assert!(
        r.stderr.contains("serves a model named `auto`"),
        "the refusal must name the served model; stderr:\n{}",
        r.stderr
    );
    assert!(
        r.stderr.contains("reserved spelling"),
        "the refusal must name the reservation; stderr:\n{}",
        r.stderr
    );
    assert!(
        !r.stderr.contains("cannot query the endpoint"),
        "the surface did query this endpoint; stderr:\n{}",
        r.stderr
    );
}

/// A dialect that declares no listing cannot be discovered from, so the run
/// refuses instead of inventing a model.
///
/// A `raw` endpoint is discoverable: the fallback dialects have a
/// chat-compatible probe, which carries OpenAI's `GET /v1/models` and is
/// therefore a real listing. The guard still matters for dialects that declare none, so it
/// is pinned to a dialect that still declares none (`kserve_chat` inherits the
/// default `Unsupported` policy).
#[tokio::test]
async fn dialect_without_a_listing_is_refused() {
    let h = AIPerfHarness::new_with(serving(&["mock-model"])).await;
    let r = h.run_timeout(
        &format!(
            "--url {} --endpoint-type kserve_chat --concurrency 1 \
             --request-count 1 --workers-max 1 --ui none",
            h.mock.url
        ),
        120,
    );
    assert_ne!(r.exit_code, 0, "a listing-less dialect must not run");
    assert!(
        r.stderr.contains("declares no model listing"),
        "stderr:\n{}",
        r.stderr
    );
}

/// An endpoint that cannot be queried is a refusal, not a silent fallback to
/// some other model.
#[tokio::test]
async fn unreadable_listing_is_refused() {
    let cfg = MockServerConfig {
        disable_models_endpoint: true,
        ..serving(&["mock-model"])
    };
    let h = AIPerfHarness::new_with(cfg).await;
    let r = h.run_timeout(&format!("--url {} {RUN_ARGS}", h.mock.url), 120);
    assert_ne!(r.exit_code, 0, "an unreadable listing must not run");
    assert!(
        r.stderr.contains("no model authored"),
        "the refusal must say no model was authored; stderr:\n{}",
        r.stderr
    );
}

/// `--model-names` shares the reserved spelling with `--model`.
#[tokio::test]
async fn model_names_auto_adopts_the_single_served_model() {
    let h = AIPerfHarness::new_with(serving(&["mock-model"])).await;
    let r = h.run_timeout(
        &format!("--model-names auto --url {} {RUN_ARGS}", h.mock.url),
        120,
    );
    assert_eq!(r.exit_code, 0, "stderr:\n{}", r.stderr);
    assert_eq!(sent_model(&r), "mock-model");
}

/// An endpoint that serves nothing is a refusal: there is no model to adopt,
/// and inventing one is exactly what this feature exists to prevent.
#[tokio::test]
async fn empty_listing_is_refused() {
    // The mock advertises its `models` verbatim; a single blank entry trims
    // away to an empty listing rather than falling back to its default set.
    let h = AIPerfHarness::new_with(serving(&[""])).await;
    let r = h.run_timeout(&format!("--url {} {RUN_ARGS}", h.mock.url), 120);
    assert_ne!(r.exit_code, 0, "an endpoint serving nothing must not run");
    assert!(
        r.stderr.contains("serves no models"),
        "the refusal must say the endpoint serves nothing; stderr:\n{}",
        r.stderr
    );
}

/// A surface that materializes a run without querying an endpoint refuses the
/// reserved spelling rather than benchmarking a model literally named `auto`.
/// The Kubernetes direct submission is such a surface: its endpoint lives
/// in-cluster, so nothing there can ask what is served.
#[tokio::test]
async fn kube_direct_submission_refuses_the_reserved_spelling() {
    let h = AIPerfHarness::new().await;
    let dir = tempfile::tempdir().expect("temp dir");
    let config = dir.path().join("auto.yaml");
    std::fs::write(
        &config,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: auto\n  endpoint:\n    url: http://localhost:8000\n    type: chat\n  dataset:\n    type: synthetic\n    prompts:\n      isl: 8\n      osl: 4\n  phases:\n    type: concurrency\n    concurrency: 1\n    requests: 1\n",
    )
    .expect("write config");
    let r = h.run_no_server(&format!(
        "kube profile --no-operator --manifest-dry-run --image aiperf:test --config {}",
        config.display()
    ));
    assert_ne!(
        r.exit_code, 0,
        "the reserved spelling must not be submitted as a literal model; stdout:\n{}",
        r.stdout
    );
    assert!(
        !r.stdout.contains("\"name\":\"auto\"") && !r.stdout.contains("\"name\": \"auto\""),
        "the manifest must not name a literal `auto` model; stdout:\n{}",
        r.stdout
    );
    assert!(
        r.stderr.contains("reserved spelling"),
        "the refusal must name the reservation; stderr:\n{}",
        r.stderr
    );
}

/// `config validate` materializes a run too, and a run naming the reserved
/// spelling cannot be materialized without an endpoint to query.
#[tokio::test]
async fn config_validate_refuses_the_reserved_spelling() {
    let h = AIPerfHarness::new().await;
    let dir = tempfile::tempdir().expect("temp dir");
    let config = dir.path().join("auto.yaml");
    std::fs::write(
        &config,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: auto\n  endpoint:\n    url: http://localhost:8000\n    type: chat\n  dataset:\n    type: synthetic\n    prompts:\n      isl: 8\n      osl: 4\n  phases:\n    type: concurrency\n    concurrency: 1\n    requests: 1\n",
    )
    .expect("write config");
    let r = h.run_no_server(&format!("config validate {}", config.display()));
    assert_ne!(r.exit_code, 0, "stdout:\n{}", r.stdout);
    assert!(
        r.stderr.contains("reserved spelling"),
        "stderr:\n{}",
        r.stderr
    );
}

const SWEEP_CONFIG: &str = "schemaVersion: \"2.0\"\nbenchmark:\n  model: gpt-4\n  endpoint:\n    url: {url}\n    type: chat\n  dataset:\n    prompts:\n      isl: 8\n      osl: 4\n  profiling:\n    type: concurrency\n    requests: 1\n    concurrency: 1\nsweep:\n  type: grid\n  parameters:\n    profiling.concurrency: [1, 2]\n";

/// The sweep surface applies `--model` to the CR *after* the authored config is
/// materialized, so the reserved-spelling guard in `materialize_models` never
/// sees it; the override refuses it itself.
#[tokio::test]
async fn kube_sweep_flag_refuses_the_reserved_spelling() {
    let h = AIPerfHarness::new().await;
    let dir = tempfile::tempdir().expect("temp dir");
    let config = dir.path().join("sweep.yaml");
    std::fs::write(
        &config,
        SWEEP_CONFIG.replace("{url}", "http://localhost:8000"),
    )
    .expect("write config");
    let reserved = h.run_no_server(&format!(
        "kube sweep --manifest-dry-run --namespace default --model auto --config {}",
        config.display()
    ));
    assert_ne!(reserved.exit_code, 0, "stdout:\n{}", reserved.stdout);
    assert!(
        reserved.stderr.contains("reserved spelling"),
        "stderr:\n{}",
        reserved.stderr
    );
    if let Ok(manifest) = serde_json::from_str::<serde_json::Value>(&reserved.stdout) {
        assert_ne!(
            manifest["spec"]["benchmark"]["model"], "auto",
            "the manifest must not name a literal `auto`; stdout:\n{}",
            reserved.stdout
        );
    }
    // Control: an ordinary name still reaches the manifest. The dry-run
    // preview is the oracle's two-space-indented JSON, so
    // compare the decoded value, not a byte spelling.
    let ordinary = h.run_no_server(&format!(
        "kube sweep --manifest-dry-run --namespace default --model gpt-4 --config {}",
        config.display()
    ));
    assert_eq!(ordinary.exit_code, 0, "stderr:\n{}", ordinary.stderr);
    let manifest: serde_json::Value =
        serde_json::from_str(&ordinary.stdout).expect("sweep preview manifest is JSON");
    assert_eq!(
        manifest["spec"]["benchmark"]["model"], "gpt-4",
        "stdout:\n{}",
        ordinary.stdout
    );
}

/// A Kubernetes submission cannot query the endpoint the cluster will dial, so
/// the command-line spelling is refused like the config spelling rather than
/// resolved from the submitting workstation.
#[tokio::test]
async fn kube_profile_flag_refuses_the_reserved_spelling() {
    let h = AIPerfHarness::new().await;
    let reserved = h.run_no_server(
        "kube profile --manifest-dry-run --namespace default --model auto \
         --url http://localhost:8000 --endpoint-type chat",
    );
    assert_ne!(reserved.exit_code, 0, "stdout:\n{}", reserved.stdout);
    assert!(
        reserved.stderr.contains("reserved spelling"),
        "stderr:\n{}",
        reserved.stderr
    );
}

/// A config-authored `auto` plus a sweep
/// that does *not* vary the model must still discover, and every cell must send
/// the discovered name. The discovered value is authored at the `Cli` layer
/// precisely so `reapply_cli_overlays_to` carries it into each coordinate.
#[tokio::test]
async fn config_auto_with_a_non_model_sweep_discovers_in_every_cell() {
    let h = AIPerfHarness::new_with(serving(&["mock-model"])).await;
    let dir = tempfile::tempdir().expect("temp dir");
    let config = dir.path().join("auto-sweep.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: auto\n  endpoint:\n    url: {}\n    type: chat\n  dataset:\n    prompts:\n      isl: 8\n      osl: 4\n  profiling:\n    type: concurrency\n    requests: 1\n    concurrency: 1\nsweep:\n  type: grid\n  parameters:\n    profiling.concurrency: [1, 2]\n",
            h.mock.url
        ),
    )
    .expect("write config");
    let r = h.run_timeout(
        &format!(
            "--config {} --streaming --workers-max 1 --ui none --tokenizer builtin",
            config.display()
        ),
        120,
    );
    assert_eq!(r.exit_code, 0, "stderr:\n{}", r.stderr);
    let cells = cell_models(&r.artifacts.dir);
    assert_eq!(cells.len(), 2, "one cell per swept concurrency: {cells:?}");
    for (cell, model) in &cells {
        assert_eq!(
            model, "mock-model",
            "cell {cell} must send the discovered model"
        );
    }
}

/// A `scenarios` sweep names a whole benchmark per run, so a model there varies
/// the model just as a `parameters` axis does: discovery must be skipped, and
/// an endpoint serving every named model must not be refused as ambiguous.
#[tokio::test]
async fn scenarios_sweep_that_names_models_is_not_probed() {
    let h = AIPerfHarness::new_with(serving(&["alpha-model", "beta-model"])).await;
    let dir = tempfile::tempdir().expect("temp dir");
    let config = dir.path().join("scen.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: auto\n  endpoint:\n    url: {}\n    type: chat\n  dataset:\n    prompts:\n      isl: 8\n      osl: 4\n  profiling:\n    type: concurrency\n    requests: 1\n    concurrency: 1\nsweep:\n  type: scenarios\n  runs:\n    - name: alpha\n      benchmark: {{model: alpha-model}}\n    - name: beta\n      benchmark: {{model: beta-model}}\n",
            h.mock.url
        ),
    )
    .expect("write config");
    let r = h.run_timeout(
        &format!(
            "--config {} --streaming --workers-max 1 --ui none --tokenizer builtin",
            config.display()
        ),
        120,
    );
    assert_eq!(
        r.exit_code, 0,
        "a scenarios sweep naming served models must run; stderr:\n{}",
        r.stderr
    );
    let cells = cell_models(&r.artifacts.dir);
    let sent: Vec<&str> = cells.iter().map(|(_, model)| model.as_str()).collect();
    assert!(
        sent.contains(&"alpha-model") && sent.contains(&"beta-model"),
        "each scenario must send its own model: {cells:?}"
    );
}

/// Every cell's recorded request model, keyed by its artifact subdirectory.
fn cell_models(root: &std::path::Path) -> Vec<(String, String)> {
    let mut cells = Vec::new();
    let Ok(entries) = std::fs::read_dir(root) else {
        return cells;
    };
    for entry in entries.flatten() {
        let inputs = entry.path().join("inputs.json");
        let Ok(text) = std::fs::read_to_string(&inputs) else {
            continue;
        };
        let Ok(document) = serde_json::from_str::<serde_json::Value>(&text) else {
            continue;
        };
        if let Some(model) = document["data"][0]["payloads"][0]["model"].as_str() {
            cells.push((
                entry.file_name().to_string_lossy().into_owned(),
                model.to_owned(),
            ));
        }
    }
    cells.sort();
    cells
}

/// A `parameters` model axis is the shape the defect was about, and it
/// had no test: with the layer protection reverted, the coordinate check is the
/// only thing stopping a cell from running the discovered model under its own
/// label. The endpoint serves only one of the two swept names, so a cell that
/// sent the discovered model would be visible here.
///
/// The `endpoint.streaming` axis needs an authored `streaming` leaf: a static
/// sweep coordinate replaces an existing field and refuses an unknown one
/// (`apply_static_coordinate_segments`), so a base that authors only `url` and
/// `type` never reaches the CSV assertions.
#[tokio::test]
async fn grid_model_axis_sends_each_cells_own_model() {
    let h = AIPerfHarness::new_with(serving(&["alpha-model"])).await;
    let dir = tempfile::tempdir().expect("temp dir");
    let config = dir.path().join("model-axis.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: auto\n  endpoint:\n    url: {}\n    type: chat\n    streaming: false\n  dataset:\n    prompts:\n      isl: 8\n      osl: 4\n  profiling:\n    type: concurrency\n    requests: 1\n    concurrency: 1\nsweep:\n  type: grid\n  parameters:\n    model: [alpha-model, beta-model]\n    endpoint.streaming: [true, false]\n",
            h.mock.url
        ),
    )
    .expect("write config");
    let r = h.run_timeout(
        &format!(
            "--config {} --workers-max 1 --ui none --tokenizer builtin",
            config.display()
        ),
        120,
    );
    assert_eq!(r.exit_code, 0, "stderr:\n{}", r.stderr);
    let cells = cell_models(&r.artifacts.dir);
    assert_eq!(cells.len(), 4, "one cell per model/bool pair: {cells:?}");
    let csv = std::fs::read_to_string(
        r.artifacts
            .dir
            .join("sweep_aggregate/profile_export_aiperf_sweep.csv"),
    )
    .expect("read raw sweep CSV");
    let mut rows = csv.split("\r\n\r\n").next().unwrap().split("\r\n");
    let header: Vec<_> = rows.next().unwrap().split(',').collect();
    let streaming_column = header
        .iter()
        .position(|name| *name == "streaming")
        .expect("authored bool axis reaches the aggregate");
    // These fixture cells contain no commas/quotes; compare the raw field bytes
    // rather than decoding booleans case-insensitively.
    let values: Vec<_> = rows
        .filter(|row| !row.is_empty())
        .map(|row| row.split(',').nth(streaming_column).unwrap())
        .collect();
    assert_eq!(values.len(), 4, "{csv}");
    assert_eq!(
        values.iter().filter(|value| **value == "True").count(),
        2,
        "{csv}"
    );
    assert_eq!(
        values.iter().filter(|value| **value == "False").count(),
        2,
        "{csv}"
    );
    for (cell, model) in &cells {
        assert!(
            cell.contains(model),
            "cell {cell} must send its own model, not the discovered one: {cells:?}"
        );
    }
}

/// A sampling dimension can vary the model through a templated variable, which
/// no reading of the document's shape detects. The rendered coordinate does.
///
/// Ignored because a QMC sweep needs a QMC planner helper that the plain e2e
/// harness does not provision; the grid and scenarios cases above cover the same code path
/// with the helper-free sweep types.
#[tokio::test]
#[ignore = "requires the private QMC planner helper: a python interpreter beside the exec-copied aiperf binary, which the e2e harness never provisions; run by hand with that sibling in place"]
async fn sobol_model_dimension_sends_each_cells_own_model() {
    let h = AIPerfHarness::new_with(serving(&["alpha-model"])).await;
    let dir = tempfile::tempdir().expect("temp dir");
    let config = dir.path().join("sobol.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\nvariables:\n  m: auto\nbenchmark:\n  model: \"{{{{ variables.m }}}}\"\n  endpoint:\n    url: {}\n    type: chat\n  dataset:\n    prompts:\n      isl: 8\n      osl: 4\n  profiling:\n    type: concurrency\n    requests: 1\n    concurrency: 1\nsweep:\n  type: sobol\n  samples: 2\n  seed: 7\n  scramble: false\n  dimensions:\n    - {{path: variables.m, choices: [alpha-model, beta-model]}}\n",
            h.mock.url
        ),
    )
    .expect("write config");
    let r = h.run_timeout(
        &format!(
            "--config {} --streaming --workers-max 1 --ui none --tokenizer builtin",
            config.display()
        ),
        120,
    );
    assert_eq!(r.exit_code, 0, "stderr:\n{}", r.stderr);
    let cells = cell_models(&r.artifacts.dir);
    assert!(!cells.is_empty(), "the sweep must run at least one cell");
    for (cell, model) in &cells {
        assert!(
            cell.contains(model),
            "cell {cell} must send its own model, not the discovered one: {cells:?}"
        );
    }
}
