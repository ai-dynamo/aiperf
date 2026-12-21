// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Filesystem-backed fixed-schedule authoring through native profile preparation.

/// Compile on the same larger stack used by the native profile unit harness,
/// then serialize the actual prepared parent-to-engine request.
fn profile_request(args: &[String]) -> anyhow::Result<serde_json::Value> {
    let mut argv = vec!["--model".to_owned(), "mock-model".to_owned()];
    argv.extend_from_slice(args);
    let worker = std::thread::Builder::new()
        .name("fixed-schedule-compilation".to_owned())
        .stack_size(16 * 1024 * 1024)
        .spawn(move || {
            let plan = aiperf::profile::bench_support::compile(&argv)?;
            let request = aiperf::profile::bench_support::prepare(plan)?;
            Ok(serde_json::to_value(request)?)
        })?;
    match worker.join() {
        Ok(request) => request,
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

/// Both timestamp spellings resolve the same phase plan: the lax string
/// form promotes to a fixed-schedule phase exactly like the numeric form.
#[test]
fn bailian_lax_timestamp_resolves_fixed_schedule_like_numeric() {
    let directory = tempfile::tempdir().expect("fixture directory");
    let request_for = |line: &str| {
        let input = directory.path().join("trace.jsonl");
        std::fs::write(&input, format!("{line}\n")).expect("write trace");
        profile_request(&[
            "--input-file".to_owned(),
            input.to_string_lossy().into_owned(),
            "--custom-dataset-type".to_owned(),
            "bailian_trace".to_owned(),
        ])
        .expect("prepare bailian profile")
    };
    let numeric =
        request_for("{\"chat_id\":1001,\"timestamp\":0.0,\"input_length\":60,\"output_length\":8}");
    let lax = request_for(
        "{\"chat_id\":\"1001\",\"timestamp\":\"0.0\",\"input_length\":\"60.0\",\"output_length\":8}",
    );
    for (label, request) in [("numeric", &numeric), ("lax", &lax)] {
        assert_eq!(
            request["run"]["cfg"]["phases"][0]["type"], "fixed_schedule",
            "{label}: a timestamped bailian trace promotes to fixed-schedule"
        );
        assert_eq!(
            request["run"]["cfg"]["phases"][0]["requests"],
            serde_json::Value::Null,
            "{label}: an unauthored bound stays absent; execution counts scheduled roots"
        );
    }
}

#[test]
fn fixed_schedule_authored_config_type_authorizes_cli_offsets() {
    let directory = tempfile::tempdir().unwrap();
    let trace = directory
        .path()
        .join("trace with spaces and 'quotes'.jsonl");
    std::fs::write(
        &trace,
        "{\"timestamp\":0,\"text_input\":\"prompt\",\"output_length\":1}\n",
    )
    .unwrap();
    let trace_path = serde_json::to_string(&trace.to_string_lossy()).unwrap();
    let config = directory.path().join("config.yaml");
    std::fs::write(&config, format!(
        "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint: {{url: http://localhost:8000, type: chat}}\n  dataset: {{type: file, format: mooncake_trace, path: {}}}\n  phases: {{type: fixed_schedule, auto_offset: false, requests: 1}}\n", trace_path
    )).unwrap();
    for (flag, value) in [
        ("--fixed-schedule-start-offset", "0"),
        ("--fixed-schedule-end-offset", "20"),
        ("--fixed-schedule-auto-offset", "true"),
        ("--fixed-schedule-auto-offset", "false"),
    ] {
        let args = [
            "--config".to_owned(),
            config.to_string_lossy().into_owned(),
            flag.to_owned(),
            value.to_owned(),
        ];
        let request = profile_request(&args)
            .unwrap_or_else(|error| panic!("{flag} over authored type: {error:#}"));
        assert_eq!(request["run"]["cfg"]["phases"][0]["type"], "fixed_schedule");
    }
    let mut args = vec![
        "--config".to_owned(),
        config.to_string_lossy().into_owned(),
        "--request-rate".to_owned(),
        "2".to_owned(),
    ];
    let replaced = profile_request(&args).unwrap();
    assert_eq!(replaced["run"]["cfg"]["phases"][0]["type"], "poisson");
    args.extend(["--fixed-schedule-end-offset".to_owned(), "20".to_owned()]);
    let error = profile_request(&args).unwrap_err();
    assert!(
        format!("{error:#}").contains("fixed-schedule offset options require --fixed-schedule")
    );
}

#[test]
fn fixed_schedule_offsets_require_explicit_flag_before_auto_promotion() {
    let directory = tempfile::tempdir().unwrap();
    let input = directory.path().join("trace.jsonl");
    std::fs::write(
        &input,
        "{\"timestamp\":0,\"text_input\":\"prompt\",\"output_length\":1}\n",
    )
    .unwrap();
    let base = vec![
        "--input-file".to_owned(),
        input.to_string_lossy().into_owned(),
        "--custom-dataset-type".to_owned(),
        "mooncake_trace".to_owned(),
    ];
    for (flag, value) in [
        ("--fixed-schedule-start-offset", "20"),
        ("--fixed-schedule-end-offset", "60"),
        ("--fixed-schedule-auto-offset", "true"),
        ("--fixed-schedule-auto-offset", "false"),
    ] {
        let mut args = base.clone();
        args.extend([flag.to_owned(), value.to_owned()]);
        let error =
            profile_request(&args).expect_err("auto-promotion must not authorize CLI offsets");
        assert!(
            format!("{error:#}").contains("fixed-schedule offset options require --fixed-schedule"),
            "{error:#}"
        );
        args.push("--fixed-schedule".to_owned());
        profile_request(&args).expect("explicit replay authorizes offsets");
    }
    let automatic = profile_request(&base).unwrap();
    assert_eq!(
        automatic["run"]["cfg"]["phases"][0]["type"],
        "fixed_schedule"
    );
}

/// The bounded regular-file probe is also executed by the Windows native lane.
#[test]
fn fixed_schedule_bounds_regular_file_timing_probe() {
    let directory = tempfile::tempdir().unwrap();
    let trace = directory.path().join("oversized.jsonl");
    std::fs::File::create(&trace)
        .unwrap()
        .set_len(64 * 1024 * 1024 + 1)
        .unwrap();
    let error = profile_request(&[
        "--fixed-schedule".to_owned(),
        "--input-file".to_owned(),
        trace.to_string_lossy().into_owned(),
        "--custom-dataset-type".to_owned(),
        "mooncake_trace".to_owned(),
    ])
    .unwrap_err();
    assert!(
        format!("{error:#}").contains("AIPERF_DATASET_MAX_TRACE_HEADER_BYTES rejected"),
        "{error:#}"
    );
}
