// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Included only inside endpoint_dispatch's test module. This is an explicit
// retained component capture, never a production option or a fixture updater.
use super::*;
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

const REQUEST_ENV: &str = "AIPERF_AGENTX_ERROR_COMPONENT_CAPTURE_REQUEST";
const GENERATOR_SHA: &str = "b08d1dff2719fb3a29626bd302f551530eebd0883f49a8e27ca61c1bb58da2c0";
const MAX_JSON: u64 = 8 * 1024 * 1024;

#[derive(serde::Deserialize, serde::Serialize, Clone)]
#[serde(deny_unknown_fields)]
struct Pin {
    path: PathBuf,
    bytes: u64,
    sha256: String,
}

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Input {
    case: String,
    phase: String,
    input: Pin,
}

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema: String,
    native_revision: String,
    native_sources: Vec<Pin>,
    test_binary: Pin,
    generator: Pin,
    primitive: Pin,
    input_root: PathBuf,
    output_root: PathBuf,
    inputs: Vec<Input>,
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

// Component-by-component no-follow opens keep an intermediate symlink from
// changing which file a sealed pin authenticates. Capture is Unix-only; normal
// component tests do not require this path or this opt-in.
#[cfg(unix)]
fn open_regular(path: &Path) -> std::fs::File {
    use std::ffi::CString;
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::ffi::OsStrExt;
    use std::path::Component;
    assert!(path.is_absolute());
    let parts = path.components().collect::<Vec<_>>();
    assert!(matches!(parts.first(), Some(Component::RootDir)));
    let mut directory = std::fs::File::open("/").unwrap();
    for (index, part) in parts.iter().enumerate().skip(1) {
        let Component::Normal(name) = part else {
            panic!("non-normal sealed path")
        };
        let name = CString::new(name.as_bytes()).unwrap();
        let last = index + 1 == parts.len();
        let flags = libc::O_RDONLY
            | libc::O_CLOEXEC
            | libc::O_NOFOLLOW
            | if last {
                libc::O_NONBLOCK
            } else {
                libc::O_DIRECTORY
            };
        // SAFETY: the owned parent descriptor and NUL-terminated name stay live;
        // a successful open transfers a fresh descriptor to File exactly once.
        let fd = unsafe { libc::openat(directory.as_raw_fd(), name.as_ptr(), flags) };
        assert!(
            fd >= 0,
            "sealed open failed: {}",
            std::io::Error::last_os_error()
        );
        // SAFETY: fd is a fresh successful openat result, owned only here.
        directory = unsafe { std::fs::File::from_raw_fd(fd) };
    }
    assert!(directory.metadata().unwrap().is_file());
    directory
}

#[cfg(not(unix))]
fn open_regular(_: &Path) -> std::fs::File {
    panic!("explicit AgentX component capture requires Unix")
}

fn read_regular(path: &Path, limit: u64) -> Vec<u8> {
    let mut file = open_regular(path);
    let before = file.metadata().unwrap();
    assert!(before.len() <= limit);
    let mut bytes = Vec::new();
    (&mut file).take(limit + 1).read_to_end(&mut bytes).unwrap();
    assert!(bytes.len() as u64 <= limit);
    assert_eq!(before.len(), bytes.len() as u64);
    let after = file.metadata().unwrap();
    assert_eq!(before.len(), after.len());
    assert_eq!(before.modified().unwrap(), after.modified().unwrap());
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        assert_eq!(
            (
                before.dev(),
                before.ino(),
                before.ctime(),
                before.ctime_nsec()
            ),
            (after.dev(), after.ino(), after.ctime(), after.ctime_nsec())
        );
    }
    bytes
}

fn read_pin(pin: &Pin) -> Vec<u8> {
    let bytes = read_regular(&pin.path, MAX_JSON);
    assert_eq!(bytes.len() as u64, pin.bytes);
    assert_eq!(digest(&bytes), pin.sha256);
    bytes
}

pub(super) struct Capture {
    request: Request,
    request_sha256: String,
    request_path: PathBuf,
    utc_anchor: aiperf_core::clock::UtcMonotonicAnchor,
    rows: Vec<Value>,
    files: Vec<Value>,
    summaries: usize,
    populations: usize,
}

impl Capture {
    pub(super) fn optional(fixture: &Value) -> Option<Self> {
        let path = std::env::var_os(REQUEST_ENV)?;
        let path = PathBuf::from(path);
        let request_bytes = read_regular(&path, MAX_JSON);
        let seal_path = PathBuf::from(format!("{}.sha256", path.display()));
        let seal = read_regular(&seal_path, 65);
        let request_sha256 = digest(&request_bytes);
        assert_eq!(
            std::str::from_utf8(&seal).unwrap(),
            format!("{request_sha256}\n")
        );
        let request: Request = serde_json::from_slice(&request_bytes).unwrap();
        assert_eq!(request.schema, "agentx-native-error-capture-request-v1");
        assert_eq!(request.native_revision.len(), 40);
        assert!(
            request
                .native_revision
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit())
        );
        assert_eq!(request.generator.sha256, GENERATOR_SHA);
        read_pin(&request.generator);
        let primitive = read_pin(&request.primitive);
        assert_eq!(
            primitive,
            include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/transports/fixtures/agentx_error_components.json"
            ))
        );
        assert_eq!(
            serde_json::from_slice::<Value>(&primitive).unwrap(),
            *fixture
        );
        assert_eq!(request.native_sources.len(), 2);
        for (pin, bytes) in request.native_sources.iter().zip([
            include_bytes!("endpoint_dispatch.rs").as_slice(),
            include_bytes!("agentx_error_component_capture.rs").as_slice(),
        ]) {
            assert_eq!(read_pin(pin), bytes);
        }
        // The runner seals the executable after compilation; compare its actual
        // bytes, not a filename or an asserted source-to-binary association.
        let executable = std::env::current_exe().unwrap();
        assert_eq!(executable, request.test_binary.path);
        let mut file = open_regular(&executable);
        let before = file.metadata().unwrap();
        assert_eq!(before.len(), request.test_binary.bytes);
        assert!(before.len() <= 2 * 1024 * 1024 * 1024);
        let mut hasher = Sha256::new();
        let mut total = 0_u64;
        let mut buffer = [0_u8; 65536];
        loop {
            let count = file.read(&mut buffer).unwrap();
            if count == 0 {
                break;
            }
            total += count as u64;
            assert!(total <= request.test_binary.bytes);
            hasher.update(&buffer[..count]);
        }
        assert_eq!(total, before.len());
        assert_eq!(
            format!("{:x}", hasher.finalize()),
            request.test_binary.sha256
        );
        assert_eq!(
            before.modified().unwrap(),
            file.metadata().unwrap().modified().unwrap()
        );
        let cases = fixture["cases"].as_array().unwrap();
        assert_eq!(request.inputs.len(), 28);
        let mut common_origin = None;
        for (index, input) in request.inputs.iter().enumerate() {
            let phase = if index < 14 { "profiling" } else { "warmup" };
            assert_eq!(input.phase, phase);
            assert_eq!(input.case, cases[index % 14]["id"].as_str().unwrap());
            assert_eq!(
                input.input.path,
                request
                    .input_root
                    .join(format!("{phase}-{}/request-input.json", input.case))
            );
            let pinned: Value = serde_json::from_slice(&read_pin(&input.input)).unwrap();
            common_origin = Some(authenticate_start_origin(&pinned, common_origin));
        }
        // An authored replay origin derived only from pinned input starts, not
        // a live UTC-clock sample or a fit to response/end timestamps.
        let utc_anchor = aiperf_core::clock::UtcMonotonicAnchor::new(
            common_origin.expect("all 28 pinned inputs were checked"),
            0,
            0,
        )
        .unwrap();
        assert!(request.output_root.is_absolute());
        let parent = request.output_root.parent().unwrap();
        assert_eq!(std::fs::canonicalize(parent).unwrap(), parent);
        std::fs::create_dir(&request.output_root).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&request.output_root, std::fs::Permissions::from_mode(0o700))
                .unwrap();
        }
        Some(Self {
            request,
            request_sha256,
            request_path: path,
            utc_anchor,
            rows: Vec::new(),
            files: Vec::new(),
            summaries: 0,
            populations: 0,
        })
    }

    pub(super) fn wall_clock(&self) -> aiperf_results::records::writers::OutputsWallClock {
        aiperf_results::records::writers::OutputsWallClock::Anchored(self.utc_anchor)
    }

    /// The pinned input's transport-observed HTTP reason phrase
    /// (`error.type` in the bound `request-input.json`), when the oracle's
    /// record carried one. This is captured transport input, not a guessed or
    /// canonical-table string.
    pub(super) fn pinned_transport_reason(
        &self,
        case: &Value,
        phase: aiperf_core::model::metrics::Phase,
    ) -> Option<String> {
        let id = case["id"].as_str().unwrap();
        let binding = self
            .request
            .inputs
            .iter()
            .find(|row| row.case == id && row.phase == phase_name(phase))?;
        let input: Value = serde_json::from_slice(&read_pin(&binding.input)).unwrap();
        pinned_reason(&input).map(str::to_owned)
    }

    pub(super) fn validate_input(
        &self,
        case: &Value,
        phase: aiperf_core::model::metrics::Phase,
        uuid: uuid::Uuid,
        record: &RequestRecord,
        context: &MeasuredContext,
    ) {
        let phase = phase_name(phase);
        let id = case["id"].as_str().unwrap();
        let binding = self
            .request
            .inputs
            .iter()
            .find(|row| row.case == id && row.phase == phase)
            .unwrap();
        let input: Value = serde_json::from_slice(&read_pin(&binding.input)).unwrap();
        // Authenticity guard: a replayed non-2xx record must carry the pinned
        // input's transport-observed reason phrase as its type override, the
        // custody the live client sets (`http_client.rs` non-2xx path).
        if let Some(error) = &record.error
            && error.kind == aiperf_core::model::exchange::measure::ErrorKind::Http
        {
            assert_eq!(
                error
                    .report_type_override
                    .as_ref()
                    .map(aiperf_core::model::exchange::measure::error::ReportTypeOverride::as_str),
                input["error"]["type"].as_str(),
                "bound HTTP reason-phrase custody mismatch"
            );
        }
        validate_requested_output(
            &input["request_info"],
            context.metadata.requested_output_tokens_authored,
            context.requested_output_length,
        );
        for key in ["x_request_id", "x_correlation_id", "conversation_id"] {
            assert_eq!(input["request_info"][key], id);
        }
        validate_bound_conversation(
            &input["request_info"],
            context.metadata.conversation_id.as_deref(),
        );
        assert_eq!(input["request_info"]["credit_phase"], phase);
        assert_eq!(phase_name(context.metadata.phase), phase);
        let credit_phase = match context.credit_phase {
            aiperf_core::model::exchange::credit::CreditPhase::Warmup => "warmup",
            aiperf_core::model::exchange::credit::CreditPhase::Profiling => "profiling",
        };
        assert_eq!(credit_phase, phase);
        assert_eq!(
            input["request_info"]["turn_index"].as_u64(),
            Some(u64::from(context.metadata.turn_index))
        );
        authenticate_start_origin(&input, Some(self.utc_anchor.utc_ns));
        assert_eq!(
            input["request_info"]["credit_issued_ns"].as_i64(),
            Some(self.utc_anchor.utc_ns_at(context.arrival_ns).unwrap()),
        );
        assert_eq!(
            input["timestamp_ns"].as_i64(),
            Some(self.utc_anchor.utc_ns_at(record.start_ns).unwrap())
        );
        assert_eq!(input["model_name"], "fixture-model");
        assert_eq!(input["start_perf_ns"].as_i64(), Some(record.start_ns));
        assert_eq!(input["end_perf_ns"].as_i64(), record.end_ns);
        assert_eq!(input["status"].as_u64(), record.status.map(u64::from));
        assert_eq!(
            input["cancellation_perf_ns"].as_i64(),
            record.cancellation_ns
        );
        assert_eq!(input["error"].is_null(), record.error.is_none());
        let expected_error = match case["error"].as_str() {
            None => Value::Null,
            Some(kind) => serde_json::json!({
                "type": match kind { "http" => "Internal Server Error", "decode" => "DecodeError", "cancelled" => "CancelledError", _ => panic!("unreviewed input error") },
                "message": case.get("http_error_body").unwrap_or(&case["error"]),
            }),
        };
        if !expected_error.is_null() {
            assert_eq!(input["error"]["type"], expected_error["type"]);
            assert_eq!(input["error"]["message"], expected_error["message"]);
        }
        let responses = input["responses"].as_array().unwrap();
        assert_eq!(responses.len(), record.responses.len());
        for ((actual, oracle), frame) in record
            .responses
            .iter()
            .zip(responses)
            .zip(case["frames"].as_array().unwrap())
        {
            let frame = frame.as_str().unwrap();
            match actual {
                Response::Sse(message) => {
                    assert_eq!(oracle["perf_ns"].as_i64(), Some(message.perf_ns));
                    assert_eq!(*message, SseMessage::parse(frame, message.perf_ns));
                    assert_eq!(
                        oracle["packets"],
                        serde_json::json!([
                        {"name": "data", "value": frame.strip_prefix("data: ").unwrap()}])
                    );
                }
                Response::Text(response) => {
                    assert_eq!(oracle["perf_ns"].as_i64(), Some(response.perf_ns));
                    assert_eq!(oracle["text"], response.text);
                    assert_eq!(response.body.as_ref(), frame.as_bytes());
                }
                Response::AwsEventStream(_) | Response::Binary(_) => {
                    panic!("pinned AgentX error components require SSE or text responses")
                }
            }
        }
        // This is the actual UUID passed to replay and snapshot, not the
        // oracle's authored string request ID or a post-hoc cross-arm pairing.
        assert!(!uuid.is_nil());
    }

    fn write(&mut self, relative: &str, role: &str, value: &impl serde::Serialize) -> Value {
        let path = self.request.output_root.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut bytes = serde_json::to_vec(value).unwrap();
        bytes.push(b'\n');
        assert!(bytes.len() as u64 <= MAX_JSON);
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        file.write_all(&bytes).unwrap();
        file.sync_all().unwrap();
        let pin = serde_json::json!({"path": relative, "role": role,
            "bytes": bytes.len(), "sha256": digest(&bytes)});
        self.files.push(pin.clone());
        pin
    }

    pub(super) fn record(
        &mut self,
        case: &str,
        phase: aiperf_core::model::metrics::Phase,
        uuid: uuid::Uuid,
        row: &Value,
        ingest: &aiperf_core::model::metrics::ingest::RecordIngest,
    ) {
        let phase = phase_name(phase);
        let input = self
            .request
            .inputs
            .iter()
            .find(|input| input.case == case && input.phase == phase)
            .unwrap();
        let pinned: Value = serde_json::from_slice(&read_pin(&input.input)).unwrap();
        let input = serde_json::to_value(input).unwrap();
        assert_eq!(row["metadata"]["x_request_id"], uuid.to_string());
        assert_eq!(
            row["metadata"].get("conversation_id"),
            pinned["request_info"].get("conversation_id")
        );
        assert_eq!(
            row["metadata"].get("benchmark_phase"),
            pinned["request_info"].get("credit_phase")
        );
        assert_eq!(
            row["metadata"].get("turn_index"),
            pinned["request_info"].get("turn_index")
        );
        assert_eq!(
            row["metadata"].get("credit_issued_ns"),
            pinned["request_info"].get("credit_issued_ns")
        );
        assert_eq!(
            row["metadata"].get("request_start_ns"),
            pinned.get("timestamp_ns")
        );
        // Match the actual oracle metadata event: last retained raw response,
        // otherwise transport terminal. This checks writer output, never fits
        // the UTC origin or modifies the emitted JSON.
        let end_perf = pinned["responses"]
            .as_array()
            .unwrap()
            .last()
            .map(|response| response["perf_ns"].as_i64().unwrap())
            .unwrap_or_else(|| pinned["end_perf_ns"].as_i64().unwrap());
        assert_eq!(
            row["metadata"]["request_end_ns"].as_i64(),
            Some(self.utc_anchor.utc_ns_at(end_perf).unwrap())
        );
        let row_pin = self.write(
            &format!("{phase}-{case}/profile_export.jsonl"),
            "metric_record",
            row,
        );
        self.write(
            &format!("{phase}-{case}/ingest.json"),
            "native_ingest",
            ingest,
        );
        self.rows.push(serde_json::json!({"case": case, "phase": phase,
            "input_binding": input, "native_replay_uuid": uuid, "native_snapshot_uuid": uuid,
            "native_captured_uuid": uuid, "exported_uuid": row["metadata"]["x_request_id"],
            "row": row_pin, "identity_scope": "AUTHORED_CASE_PHASE_INPUT_HASH_NOT_ORACLE_UUID_EQUALITY"}));
    }

    pub(super) fn summary(
        &mut self,
        name: &str,
        phase: aiperf_core::model::metrics::Phase,
        summary: &aiperf_core::model::metrics::AccumulatorSummary,
    ) {
        self.write(
            &format!("{name}/{}-typed-summary.json", phase_name(phase)),
            "typed_summary",
            summary,
        );
        self.summaries += 1;
    }

    pub(super) fn population(
        &mut self,
        name: &str,
        members: &Value,
        profiling: &aiperf_core::model::metrics::NativeReport,
        warmup: &aiperf_core::model::metrics::NativeReport,
    ) {
        use aiperf_core::model::report::export_config::ExportConfig;
        use aiperf_core::model::report::profile_contract::ProfileArtifactContract;
        use aiperf_results::report::model::exporter::Exporter;
        let mut report = profiling.clone();
        report.warmup_metrics = Some(warmup.metrics.clone());
        self.write(
            &format!("{name}/native-report.json"),
            "native_report",
            &report,
        );
        for (contract, role) in [
            (ProfileArtifactContract::Native, "native_export"),
            (ProfileArtifactContract::AgentX1_0_12, "selected_export"),
        ] {
            let directory = self.request.output_root.join(name).join(role);
            std::fs::create_dir(&directory).unwrap();
            let mut config = ExportConfig::default();
            config.genai_perf.enabled = true;
            config.genai_perf.json = true;
            config.genai_perf.csv = false;
            config.genai_perf.envelope.profile_contract = contract;
            aiperf_results::export::genai_perf::GenaiPerfV1Exporter
                .export(&report, &directory, &config)
                .unwrap();
            let path = directory.join("profile_export_aiperf.json");
            let bytes = read_regular(&path, MAX_JSON);
            self.files.push(
                serde_json::json!({"path": path.strip_prefix(&self.request.output_root).unwrap(),
                "role": role, "bytes": bytes.len(), "sha256": digest(&bytes)}),
            );
        }
        self.write(
            &format!("{name}/membership.json"),
            "population_membership",
            members,
        );
        self.populations += 1;
    }

    pub(super) fn finish(mut self) {
        assert_eq!(
            (self.rows.len(), self.summaries, self.populations),
            (28, 10, 5)
        );
        for (role, count) in [
            ("metric_record", 28),
            ("typed_summary", 10),
            ("selected_export", 5),
        ] {
            assert_eq!(
                self.files
                    .iter()
                    .filter(|file| file["role"] == role)
                    .count(),
                count
            );
        }
        let uuids = self
            .rows
            .iter()
            .map(|row| row["native_replay_uuid"].as_str().unwrap())
            .collect::<std::collections::HashSet<_>>();
        assert_eq!(uuids.len(), 28);
        for input in &self.request.inputs {
            read_pin(&input.input);
        }
        for pin in &self.request.native_sources {
            read_pin(pin);
        }
        read_pin(&self.request.generator);
        read_pin(&self.request.primitive);
        assert_eq!(
            digest(&read_regular(&self.request_path, MAX_JSON)),
            self.request_sha256
        );
        for file in &self.files {
            let bytes = read_regular(
                &self
                    .request
                    .output_root
                    .join(file["path"].as_str().unwrap()),
                MAX_JSON,
            );
            assert_eq!(bytes.len() as u64, file["bytes"].as_u64().unwrap());
            assert_eq!(digest(&bytes), file["sha256"].as_str().unwrap());
        }
        let receipt = serde_json::json!({"schema": "agentx-native-error-capture-receipt-v1",
            "status": "CAPTURED_NOT_COMPARED_NOT_CLI_OR_CONTROLLER_PROOF",
            "request_sha256": &self.request_sha256, "request": &self.request,
            "utc_origin_ns": self.utc_anchor.utc_ns,
            "utc_origin_basis": "PINNED_INPUT_TIMESTAMP_NS_MINUS_START_PERF_NS_ALL_28_EQUAL_NO_END_FIT",
            "metric_rows": 28, "phase_summaries": 10, "combined_selected_documents": 5,
            "rows": &self.rows, "files": &self.files,
            "scope": "actual replay/parser/observer/record/accumulator/export; constructed transport terminal; raw=None; native integer arithmetic"});
        self.write("receipt.json", "receipt", &receipt);
    }
}

// The authored UTC mapping is a property of the retained input starts only.
fn authenticate_start_origin(input: &Value, expected: Option<i64>) -> i64 {
    let timestamp = input["timestamp_ns"]
        .as_i64()
        .expect("bound input UTC start");
    let start = input["start_perf_ns"]
        .as_i64()
        .expect("bound input monotonic start");
    let origin = timestamp
        .checked_sub(start)
        .expect("bound input start origin overflow");
    assert!(origin >= 0, "bound input origin predates Unix epoch");
    if let Some(expected) = expected {
        assert_eq!(origin, expected, "bound input start origin mismatch");
    }
    origin
}

fn validate_bound_conversation(request_info: &Value, actual: Option<&str>) {
    let expected = request_info["conversation_id"]
        .as_str()
        .expect("bound input conversation");
    assert_eq!(
        actual,
        Some(expected),
        "bound input/context conversation mismatch"
    );
}

#[test]
fn bound_start_origin_uses_only_starts_and_keeps_conversation_identity() {
    let input = serde_json::json!({"timestamp_ns": 10_000, "start_perf_ns": 100,
        "end_perf_ns": 50_000});
    let origin = authenticate_start_origin(&input, None);
    assert_eq!(origin, 9_900);
    authenticate_start_origin(&input, Some(origin));
    let mut different_end = input;
    different_end["end_perf_ns"] = 90_000.into();
    assert_eq!(
        authenticate_start_origin(&different_end, Some(origin)),
        origin
    );
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(origin, 0, 0).unwrap();
    assert_eq!(anchor.utc_ns_at(100).unwrap(), 10_000);
    validate_bound_conversation(
        &serde_json::json!({"conversation_id": "case"}),
        Some("case"),
    );
}

#[test]
fn bound_start_origin_and_conversation_reject_rebinding() {
    assert!(
        std::panic::catch_unwind(|| {
            authenticate_start_origin(
                &serde_json::json!({"timestamp_ns": 10_001, "start_perf_ns": 100}),
                Some(9_900),
            );
        })
        .is_err()
    );
    for actual in [None, Some("different-case")] {
        assert!(
            std::panic::catch_unwind(|| {
                validate_bound_conversation(
                    &serde_json::json!({"conversation_id": "case"}),
                    actual,
                );
            })
            .is_err()
        );
    }
}

// The pinned input's transport-observed HTTP reason phrase: only an actual
// string `error.type` qualifies; absent or null stays unauthored (the plain
// `ErrorDetails::http` path keeps the native `HttpError` vocabulary there).
fn pinned_reason(input: &Value) -> Option<&str> {
    input["error"]["type"].as_str()
}

// Missing and null max_tokens are unauthored; explicit zero remains Some(0).
// Authenticate authoring independently of the native capacity hint.
fn validate_requested_output(request_info: &Value, authored: bool, resolved: usize) {
    let oracle_requested = match request_info.get("max_tokens") {
        None | Some(Value::Null) => None,
        Some(value) => Some(
            value
                .as_u64()
                .and_then(|value| usize::try_from(value).ok())
                .expect("bound max_tokens must be a representable nonnegative integer"),
        ),
    };
    assert_eq!(
        oracle_requested,
        authored.then_some(resolved),
        "bound max_tokens authorship/value mismatch"
    );
}

#[test]
fn bound_max_tokens_preserves_missing_null_and_authored_values() {
    validate_requested_output(&serde_json::json!({}), false, 2);
    validate_requested_output(&serde_json::json!({"max_tokens": null}), false, 2);
    validate_requested_output(&serde_json::json!({"max_tokens": 0}), true, 0);
    validate_requested_output(&serde_json::json!({"max_tokens": 2}), true, 2);
}

#[test]
fn bound_max_tokens_rejects_rebound_authoring_or_value() {
    for (input, authored, resolved) in [
        (serde_json::json!({"max_tokens": 2}), false, 2),
        (serde_json::json!({"max_tokens": 0}), false, 0),
        (serde_json::json!({"max_tokens": null}), true, 2),
        (serde_json::json!({}), true, 2),
        (serde_json::json!({"max_tokens": 2}), true, 3),
    ] {
        assert!(
            std::panic::catch_unwind(|| {
                validate_requested_output(&input, authored, resolved);
            })
            .is_err()
        );
    }
}

#[test]
fn pinned_reason_reads_only_an_actual_string_error_type() {
    assert_eq!(
        pinned_reason(&serde_json::json!({"error": {"type": "Internal Server Error"}})),
        Some("Internal Server Error")
    );
    assert_eq!(
        pinned_reason(&serde_json::json!({"error": {"type": null}})),
        None
    );
    assert_eq!(pinned_reason(&serde_json::json!({"error": {}})), None);
    assert_eq!(pinned_reason(&serde_json::json!({})), None);
}

fn phase_name(phase: aiperf_core::model::metrics::Phase) -> &'static str {
    match phase {
        aiperf_core::model::metrics::Phase::Profiling => "profiling",
        aiperf_core::model::metrics::Phase::Warmup => "warmup",
    }
}
