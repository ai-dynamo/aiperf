// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Default pure online admission, configuration and artifact companions.

use aiperf_core::model::report::export_config::WandbExportConfig;
use serde_json::{Value, json};

use super::pattern_fixture::{md5_b64_to_hex, pattern, pattern_md5_hex};
use super::report_fixture::fixture;
use super::*;

// Parsed from the isolated, synthetic wandb==0.28.0 offline fixture.
// The artifact JSON differs from the separate run-media {columns,data} file.
const SDK_028_IMPLICIT_TABLE: &str = r#"{"_type": "table", "column_types": {"params": {"type_map": {"Metric": {"params": {"allowed_types": [{"wb_type": "none"}, {"wb_type": "string"}]}, "wb_type": "union"}, "avg": {"params": {"allowed_types": [{"wb_type": "none"}, {"wb_type": "number"}]}, "wb_type": "union"}}}, "wb_type": "typedDict"}, "columns": ["Metric", "avg"], "data": [["synthetic (u)", 1.25]], "log_mode": "IMMUTABLE", "ncols": 2, "nrows": 1}"#;

/// Synthetic local settings for admission and configuration companions.
fn settings(base: String) -> OnlineSettings {
    OnlineSettings {
        base,
        key: "dummy-key".to_string(),
        multipart: None,
    }
}

#[test]
fn artifact_selection_matches_the_documented_rule() {
    // Root-level data extensions (TSV is the native failures.tsv extension
    // over the oracle's glob list) and `*_timeslices.*`.
    for name in [
        "a.json",
        "b.csv",
        "failures.tsv",
        "c.jsonl",
        "d.parquet",
        "x_timeslices.csv",
    ] {
        assert!(artifact_selected(true, name), "{name}");
    }
    // Images/HTML at any depth; extensions are case-insensitive (the oracle's
    // glob is case-sensitive — a deliberate, recorded superset).
    for name in ["plots/a.png", "d/e/f.HTML", "g.JPEG"] {
        assert!(artifact_selected(false, name), "{name}");
    }
    // Non-root data files and non-matching names are excluded.
    for name in ["nested/a.json", "nested/notes.txt"] {
        assert!(!artifact_selected(false, name), "{name}");
    }
    for name in ["notes.txt", "root"] {
        assert!(!artifact_selected(true, name), "{name}");
    }
}

#[test]
fn online_config_rejects_invalid_json_before_transport() {
    let dir = tempfile::tempdir().unwrap();
    let (report, mut cfg) = fixture();
    let mut cases = [
        "",
        "{",
        "{} trailing",
        "null",
        "false",
        "[]",
        "\"text\"",
        r#"{"n":NaN}"#,
        r#"{"n":Infinity}"#,
        r#"{"n":1e400}"#,
        r#"{"n":-1e400}"#,
        r#"{"n":01}"#,
        r#"{"text":"\uD800"}"#,
    ]
    .map(str::to_owned)
    .to_vec();
    cases.push(format!(
        "{{\"nested\":{}0{}}}",
        "[".repeat(160),
        "]".repeat(160)
    ));
    cases.push(format!("{{\"n\":{}}}", "9".repeat(400)));
    for source in cases {
        cfg.wandb.config_json = Some(source.clone());
        // Invalid local settings cannot send a request even if config admission regresses.
        let error = export_with_settings(
            &report,
            dir.path(),
            &cfg,
            "sample",
            settings("not-a-url".into()),
        )
        .expect_err("invalid config must fail before transport setup");
        let message = format!("{error:#}");
        assert!(
            message.contains("parsing projected wandb config_json")
                || message.contains("wandb config_json must be a JSON object"),
            "config refusal, not a later settings error, for {source:?}: {message}"
        );
    }
}

#[test]
fn online_config_yaml_preserves_wide_scalar_entries_and_boundaries() {
    let prepared = prepare_config(&WandbExportConfig {
        config_json: Some(r#"{"unsigned":18446744073709551616,"negative":-9223372036854775809,"i64_min":-9223372036854775808,"u64_max":18446744073709551615}"#.into()),
        ..Default::default()
    }).unwrap();
    assert_eq!(
        config_yaml(&prepared).unwrap(),
        concat!(
            "wandb_version: 1\n\n_wandb:\n  desc: null\n  value: {}\n",
            "i64_min:\n  desc: null\n  value: -9223372036854775808\n",
            "negative:\n  desc: null\n  value: -9223372036854775809\n",
            "u64_max:\n  desc: null\n  value: 18446744073709551615\n",
            "unsigned:\n  desc: null\n  value: 18446744073709551616\n",
        )
    );
    assert_eq!(
        config_json(&prepared).unwrap(),
        r#"{"_wandb":{"desc":null,"value":{}},"i64_min":{"desc":null,"value":-9223372036854775808},"negative":{"desc":null,"value":-9223372036854775809},"u64_max":{"desc":null,"value":18446744073709551615},"unsigned":{"desc":null,"value":18446744073709551616}}"#
    );
}

#[test]
fn online_config_ordinary_values_keep_previous_serialization_bytes() {
    let source = r#"{"z":1e2,"nested":{"z":1,"a":"line\n\n","z":2},"floats":[1.2500,-0,1e-10,1e100],"values":[true,null,{},[],"18446744073709551617"],"key\nwith: syntax":"\u0085  \u0000"}"#;
    let cfg = WandbExportConfig {
        config_json: Some(source.into()),
        ..Default::default()
    };
    let prepared = prepare_config(&cfg).unwrap();
    let Value::Object(values) = serde_json::from_str(source).unwrap() else {
        panic!("object fixture");
    };
    let mut baseline = BTreeMap::from([("_wandb".to_owned(), json!({"desc":null,"value":{}}))]);
    baseline.extend(
        values
            .into_iter()
            .map(|(key, value)| (key, json!({"desc":null,"value":value}))),
    );
    assert_eq!(
        config_json(&prepared).unwrap(),
        serde_json::to_string(&baseline).unwrap()
    );
    assert_eq!(
        config_yaml(&prepared).unwrap(),
        format!(
            "wandb_version: 1\n\n{}",
            serde_yaml::to_string(&baseline).unwrap()
        )
    );
}

#[test]
fn online_config_preparation_preserves_admission_and_deepest_wide_values() {
    for source in [
        "{}",
        "null",
        "[]",
        "",
        "{} trailing",
        r#"{"n":1e400}"#,
        r#"{"n":1.2500}"#,
        r#"{"n":18446744073709551617}"#,
        r#"{"n":-9223372036854775809}"#,
    ] {
        let expected = serde_json::from_str::<Value>(source).is_ok_and(|value| value.is_object());
        let cfg = WandbExportConfig {
            config_json: Some(source.into()),
            ..Default::default()
        };
        assert_eq!(
            prepare_config(&cfg).is_ok(),
            expected,
            "same admission for {source:?}"
        );
    }
    for objects in [false, true] {
        let mut payload = "18446744073709551617".to_owned();
        let mut deepest = None;
        let rejected = loop {
            let source = format!(r#"{{"nested":{payload}}}"#);
            assert!(source.len() < 16 * 1024, "bounded Value depth probe");
            if serde_json::from_str::<Value>(&source).is_err() {
                break source;
            }
            deepest = Some((source, payload.clone()));
            payload = if objects {
                format!(r#"{{"next":{payload}}}"#)
            } else {
                format!("[{payload}]")
            };
        };
        let (source, expected) = deepest.unwrap();
        let prepared = prepare_config(&WandbExportConfig {
            config_json: Some(source),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(prepared["nested"].raw.get(), expected);
        let yaml = config_yaml(&prepared).unwrap();
        assert_eq!(yaml.matches("18446744073709551617").count(), 1);
        assert!(!yaml.contains("1.8446744073709552"));
        assert!(
            prepare_config(&WandbExportConfig {
                config_json: Some(rejected),
                ..Default::default()
            })
            .is_err()
        );
    }
}

#[test]
fn online_default_run_name_matches_python_oracle() {
    let (_, mut cfg) = fixture();
    assert_eq!(online_run_name(&cfg.wandb, 123456), "aiperf-example1");
    cfg.wandb.benchmark_id = None;
    assert_eq!(online_run_name(&cfg.wandb, 123456), "aiperf-123456");
    cfg.wandb.run_name = Some("chosen".to_string());
    assert_eq!(online_run_name(&cfg.wandb, 123456), "chosen");
}

#[test]
fn implicit_table_artifact_has_typed_wandb_table_payload() {
    let (report, cfg) = fixture();
    let rows = build_metric_rows(&report, &cfg.console_txt);
    let table: Value = serde_json::from_slice(&artifact_table_json(&rows).unwrap()).unwrap();
    let golden: Value = serde_json::from_str(SDK_028_IMPLICIT_TABLE).unwrap();
    assert_eq!(
        table["column_types"]["params"]["type_map"]["Metric"],
        golden["column_types"]["params"]["type_map"]["Metric"]
    );
    assert_eq!(
        table["column_types"]["params"]["type_map"]["avg"],
        golden["column_types"]["params"]["type_map"]["avg"]
    );
    assert_eq!(table["log_mode"], golden["log_mode"]);
    assert_eq!(table["columns"][0], golden["columns"][0]);
    assert_eq!(table["_type"], "table");
    assert_eq!(table["nrows"], 1);
    assert_eq!(table["ncols"], 8);
    assert_eq!(table["column_types"]["wb_type"], "typedDict");
    assert_eq!(
        table["column_types"]["params"]["type_map"]["Metric"]["params"]["allowed_types"][1]["wb_type"],
        "string"
    );
    assert_eq!(
        table["column_types"]["params"]["type_map"]["avg"]["params"]["allowed_types"][1]["wb_type"],
        "number"
    );
    assert_eq!(
        table["column_types"]["params"]["type_map"]["std"]["params"]["allowed_types"][1]["wb_type"],
        "unknown"
    );
}

// Byte-pinned against wandb 0.28.2 `save_config_file_from_dict`: a
// `wandb_version: 1` header, then one `desc: null` / `value:` mapping per key.
// The SDK preserves user insertion order; we sort keys (BTreeMap) instead.
const SDK_028_CONFIG_YAML: &str = "wandb_version: 1\n\nepochs:\n  desc: null\n  value: 3\nflag:\n  desc: null\n  value: true\nlr:\n  desc: null\n  value: 0.01\nmodel:\n  desc: null\n  value: gpt\n";

#[test]
fn config_yaml_matches_sdk_028_bytes() {
    let mut config = prepare_config(&WandbExportConfig {
        config_json: Some(r#"{"epochs":3,"flag":true,"lr":0.01,"model":"gpt"}"#.into()),
        ..Default::default()
    })
    .unwrap();
    config.remove("_wandb");
    assert_eq!(config_yaml(&config).unwrap(), SDK_028_CONFIG_YAML);
    assert_eq!(
        config_yaml(&std::collections::BTreeMap::new()).unwrap(),
        "wandb_version: 1"
    );
}

#[test]
fn direct_online_config_rejects_sync_receiver_before_side_effects() {
    let dir = tempfile::tempdir().unwrap();
    let uncreated = dir.path().join("should-not-exist");
    let (report, _) = fixture();
    let cfg: ExportConfig = serde_json::from_value(json!({"wandb":{
        "project":"sample","online":true,"sync_url":"http://127.0.0.1:1/receiver"
    }}))
    .unwrap();
    let error = crate::report::model::exporter::Exporter::export(
        &crate::export::wandb::WandbExporter,
        &report,
        &uncreated,
        &cfg,
    )
    .err()
    .unwrap()
    .to_string();
    assert!(error.contains("cannot use the offline sync receiver"));
    assert!(!uncreated.exists());
}

#[test]
fn explicitly_invalid_endpoint_and_key_never_fall_back_or_leak() {
    // `aiperf_core::env::read_raw` reports a non-Unicode value as an `EnvError` whose
    // diagnostic embeds the raw value; both resolvers must replace it with a
    // fixed message instead of echoing what they rejected, and neither may
    // treat it as absent.
    let secret = "secret-bytes";
    let echoed = |var: &'static str| {
        aiperf_core::env::EnvError::new(var, format!("non-Unicode value {secret:?}"))
    };
    let error = resolve_base_url(Err(echoed(BASE_URL_ENV)))
        .err()
        .unwrap()
        .to_string();
    assert_eq!(error, "W&B WANDB_BASE_URL is invalid");
    assert!(!error.contains(secret));
    assert_eq!(resolve_base_url(Ok(None)).unwrap(), "https://api.wandb.ai");
    let key_error = resolve_api_key(Err(echoed(API_KEY_ENV)))
        .err()
        .unwrap()
        .to_string();
    assert_eq!(key_error, "W&B WANDB_API_KEY is invalid");
    assert!(!key_error.contains(secret));
}

#[test]
fn rejects_unsafe_upload_urls_and_headers_without_credential_exposure() {
    // A refusal must also keep the rejected credential out of its message:
    // the guard exists so a hostile or misconfigured URL/header never reaches
    // a log or a diagnostic. Asserting only `is_err()` cannot detect a
    // regression that starts echoing the value.
    for (result, secret) in [
        (
            safe_signed_url("http://remote.example/upload?token=secret"),
            "secret",
        ),
        (
            safe_signed_url("https://api:secret@remote.example/upload"),
            "secret",
        ),
    ] {
        let error = result
            .expect_err("an unsafe signed URL must be refused")
            .to_string();
        assert!(
            !error.contains(secret),
            "the refusal must not echo {secret:?}: {error}"
        );
    }
    for (result, secret) in [
        (
            upload_headers(&json!(["Authorization: api-secret"]), true),
            "api-secret",
        ),
        (upload_headers(&json!(["Cookie: secret"]), true), "secret"),
    ] {
        let error = result
            .expect_err("a prohibited upload header must be refused")
            .to_string();
        assert!(
            !error.contains(secret),
            "the refusal must not echo {secret:?}: {error}"
        );
    }
    assert!(safe_api_base("http://localhost:9000/").is_err());
    assert!(safe_signed_url("http://localhost:9000/upload").is_err());
    assert!(safe_api_base("http://127.0.0.2:9000/").is_ok());
    assert!(safe_signed_url("http://[::1]:9000/upload").is_ok());
    assert!(safe_signed_url("file:///tmp/upload").is_err());
    assert!(upload_headers(&json!(["X-Mock-Wandb-Upload: signed"]), false).is_err());
}

#[test]
fn encode_segment_percent_encodes_path_specials() {
    assert_eq!(encode_segment("my project"), "my%20project");
    assert_eq!(encode_segment("a/b%"), "a%2Fb%25");
    assert_eq!(encode_segment("plain-ok_1.~"), "plain-ok_1.~");
}

#[cfg(unix)]
#[test]
fn selected_scratch_tmp_files_never_enter_the_automatic_upload_set() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("nested")).unwrap();
    let private = ".aiperf_selected_outputs.00000000-0000-0000-0000-000000000001.tmp";
    for path in [
        dir.path().join(private),
        dir.path().join("nested").join(private),
    ] {
        std::fs::write(path, b"private provider text and indexes").unwrap();
    }
    std::fs::write(dir.path().join("ordinary.tmp"), b"ordinary temporary bytes").unwrap();
    std::fs::write(
        dir.path().join("outputs.json"),
        b"published selected document",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("profile_timeslices.tmp"),
        b"authored timeslices",
    )
    .unwrap();
    // The runtime-generated UUID name has neither an accepted extension nor the
    // root timeslice-name exception. No inode-origin/alias guarantee is implied.
    let (_anchor, files) = collect_files(dir.path(), MULTIPART_THRESHOLD, PART_SIZE).unwrap();
    assert_eq!(
        files
            .iter()
            .map(|file| file.name.as_str())
            .collect::<Vec<_>>(),
        ["outputs.json", "profile_timeslices.tmp"]
    );
    assert!(files.iter().all(|file| file.parts.is_empty()));
    assert_eq!(
        std::fs::read(dir.path().join(private)).unwrap(),
        b"private provider text and indexes"
    );
}

#[cfg(unix)]
#[test]
fn symlinked_artifact_file_is_skipped_without_reading_it() {
    let dir = tempfile::tempdir().unwrap();
    std::os::unix::fs::symlink("/etc/passwd", dir.path().join("report.json")).unwrap();
    // O_NOFOLLOW refuses the entry and the advisory sink skips it, so the
    // escape target's bytes never enter the upload set.
    assert!(
        collect_files(dir.path(), MULTIPART_THRESHOLD, PART_SIZE)
            .unwrap()
            .1
            .is_empty()
    );
}

#[cfg(unix)]
#[test]
fn symlinked_artifact_directory_is_skipped_and_symlinked_root_resolves() {
    let dir = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    std::fs::write(outside.path().join("private.json"), b"private").unwrap();
    std::os::unix::fs::symlink(outside.path(), dir.path().join("linked")).unwrap();
    // Below the anchor no symlink is ever followed: the linked directory is
    // skipped and private.json is not read.
    assert!(
        collect_files(dir.path(), MULTIPART_THRESHOLD, PART_SIZE)
            .unwrap()
            .1
            .is_empty()
    );
    // A symlinked root itself is the operator's own path (macOS /tmp is a
    // symlink), so the anchor canonicalizes and walks the real directory.
    let alias = dir.path().join("root-link");
    std::os::unix::fs::symlink(outside.path(), &alias).unwrap();
    let (_anchor, files) = collect_files(&alias, MULTIPART_THRESHOLD, PART_SIZE).unwrap();
    assert_eq!(files.len(), 1);
    assert_eq!(files[0].name, "private.json");
    let UploadBody::File(stat) = &files[0].body else {
        panic!("artifact file body must stream from disk");
    };
    assert_eq!(stat.len, 7);
    assert!(files[0].parts.is_empty());
}

/// Complete-collection parity against the oracle golden's fixture tree: the
/// native collector's full name set must equal the oracle's selection modulo
/// the documented divergences — the oracle follows `link.json` and dedupes it
/// against its target (the native no-follow walk skips the symlink and keeps
/// the target `profile_export_aiperf.json`), the oracle's case-sensitive glob
/// misses `plots/x.PNG`, and the oracle has no root TSV glob (`failures.tsv`).
/// An eligible `wandb/private.html` witnesses the state-directory exclusion,
/// which `wandb/state.run`'s ineligible extension cannot exercise. Unexpected
/// names and duplicates fail: the whole vector is compared, not memberships.
#[cfg(unix)]
#[test]
fn oracle_golden_complete_artifact_collection() {
    let golden: Value = serde_json::from_slice(
        &std::fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/export_wandb/golden/wandb_oracle.json"),
        )
        .expect("read wandb oracle golden"),
    )
    .expect("parse wandb oracle golden");
    let dir = tempfile::tempdir().unwrap();
    for rel in [
        "profile_export_aiperf.json",
        "out.csv",
        "failures.tsv",
        "data.jsonl",
        "m.parquet",
        "run_timeslices.csv",
        "plots/latency.html",
        "plots/x.PNG",
        "nested/deep.json",
        "wandb/state.run",
        "wandb/private.html",
    ] {
        let path = dir.path().join(rel);
        std::fs::create_dir_all(path.parent().expect("fixture parent")).expect("mkdir");
        std::fs::write(path, b"x").expect("write fixture");
    }
    std::os::unix::fs::symlink(
        dir.path().join("profile_export_aiperf.json"),
        dir.path().join("link.json"),
    )
    .expect("fixture symlink");

    let (_anchor, files) =
        collect_files(dir.path(), MULTIPART_THRESHOLD, PART_SIZE).expect("collect fixture tree");
    let mut actual: Vec<&str> = files.iter().map(|file| file.name.as_str()).collect();
    actual.sort_unstable();

    let mut expected: Vec<&str> = golden["artifact_names"]
        .as_array()
        .expect("golden artifact names")
        .iter()
        .map(|name| name.as_str().unwrap())
        .filter(|name| *name != "link.json")
        .collect();
    expected.extend(["profile_export_aiperf.json", "failures.tsv", "plots/x.PNG"]);
    expected.sort_unstable();

    assert_eq!(
        actual, expected,
        "complete native collection must equal the oracle selection modulo documented divergences"
    );
}

#[cfg(unix)]
#[test]
fn digest_open_file_splits_parts_on_exact_boundaries() {
    let dir = tempfile::tempdir().unwrap();
    // Below the threshold there is no part plan.
    let below = dir.path().join("below.bin");
    std::fs::write(&below, pattern(511).collect::<Vec<u8>>()).unwrap();
    let file = std::fs::File::open(&below).unwrap();
    let (digest, parts) = digest_open_file(&file, 511, 512, 256).unwrap();
    assert!(parts.is_empty());
    assert_eq!(md5_b64_to_hex(&digest), pattern_md5_hex(0, 511));
    // Exactly two parts, no tail: the boundary must not emit an empty third.
    let exact = dir.path().join("exact.bin");
    std::fs::write(&exact, pattern(512).collect::<Vec<u8>>()).unwrap();
    let file = std::fs::File::open(&exact).unwrap();
    let (_, parts) = digest_open_file(&file, 512, 512, 256).unwrap();
    let shape: Vec<(u64, u64, u64)> = parts
        .iter()
        .map(|part| (part.number, part.offset, part.len))
        .collect();
    assert_eq!(shape, [(1, 0, 256), (2, 256, 256)]);
    assert_eq!(parts[0].hex_md5, pattern_md5_hex(0, 256));
    assert_eq!(parts[1].hex_md5, pattern_md5_hex(256, 256));
    // One byte past the boundary: a one-byte tail part.
    let tail = dir.path().join("tail.bin");
    std::fs::write(&tail, pattern(513).collect::<Vec<u8>>()).unwrap();
    let file = std::fs::File::open(&tail).unwrap();
    let (_, parts) = digest_open_file(&file, 513, 513, 256).unwrap();
    let shape: Vec<(u64, u64, u64)> = parts
        .iter()
        .map(|part| (part.number, part.offset, part.len))
        .collect();
    assert_eq!(shape, [(1, 0, 256), (2, 256, 256), (3, 512, 1)]);
    assert_eq!(parts[2].hex_md5, pattern_md5_hex(512, 1));
}
