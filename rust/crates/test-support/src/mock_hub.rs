// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! A stateful loopback mock of the Harbor Hub upload plane (PostgREST
//! tables/RPCs, the small-object storage endpoint, and the TUS resumable
//! endpoint) for upload sweep tests.
//!
//! The mock keeps real state: inserted/upserted rows, storage objects, and
//! TUS upload offsets, so resume and re-upload behavior is exercised
//! honestly. Failure injection covers mid-chunk PATCH disconnects, one-shot
//! bearer 401s, stale-upload 404s, and already-exists conflicts. Every
//! request is recorded for sequence and header assertions.
//!
//! Honest limits (what this mock is NOT):
//! * **No RLS or ownership enforcement.** Any presented bearer token reads
//!   and writes every row and object; the real Hub's row-level security
//!   (RLS-invisible ≡ absent) is not modeled, so tests cannot distinguish
//!   "absent" from "not mine".
//! * **Simplified TUS offset semantics.** PATCH is accepted only when the
//!   presented offset equals the buffered length (409 otherwise); the real
//!   deployment's behavior on offset skew is not probed further.
//! * **Small-upload bodies are stored raw.** The multipart envelope is not
//!   parsed or validated; assertions inspect headers, not the payload's
//!   form fields.
//! * **No `Prefer`/`on_conflict` validation.** Conflict behavior is modeled
//!   (ignore-duplicates returns an empty representation, merge returns the
//!   row), but non-conforming header values are accepted silently.
//!
//! Only `std` and `serde_json` are used so any crate's test target can
//! include the file.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde_json::{Value, json};

/// One recorded request, for sequence and header assertions.
#[derive(Debug, Clone)]
pub struct RecordedCall {
    /// HTTP method.
    pub method: String,
    /// The URL path (no query).
    pub path: String,
    /// The raw query string.
    pub query: String,
    /// Request headers (lower-cased names).
    pub headers: Vec<(String, String)>,
    /// Request body bytes.
    pub body: Vec<u8>,
}

impl RecordedCall {
    /// One decoded query parameter (`eq.` filters and pagination).
    pub fn query_param(&self, name: &str) -> Option<String> {
        self.query.split('&').find_map(|pair| {
            let (key, value) = pair.split_once('=')?;
            (percent_decode(key) == name).then(|| percent_decode(value))
        })
    }

    /// One header's value (case-insensitive).
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }
}

/// Percent-decodes one query component (`%XX` and `+`).
fn percent_decode(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        match bytes[index] {
            b'%' if index + 2 < bytes.len() => {
                let hex = &value[index + 1..index + 3];
                if let Ok(byte) = u8::from_str_radix(hex, 16) {
                    out.push(byte);
                    index += 3;
                } else {
                    out.push(bytes[index]);
                    index += 1;
                }
            }
            b'+' => {
                out.push(b' ');
                index += 1;
            }
            byte => {
                out.push(byte);
                index += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// One in-flight TUS upload.
#[derive(Debug, Clone)]
struct TusUpload {
    object: String,
    length: u64,
    data: Vec<u8>,
}

/// The mock's mutable state.
#[derive(Default)]
struct State {
    jobs: BTreeMap<String, Value>,
    trials: BTreeMap<String, Value>,
    trial_models: Vec<Value>,
    // Dimension rows by their assigned id (the identity-comparison probes
    // read them back by `id=eq.<uuid>`).
    agents: BTreeMap<String, Value>,
    models: BTreeMap<String, Value>,
    orgs: Vec<Value>,
    orgs_undeployed: bool,
    hide_org_embed: bool,
    objects: BTreeMap<String, Vec<u8>>,
    uploads: BTreeMap<String, TusUpload>,
    next_upload: u64,
    // Failure injection.
    fail_patches: usize,
    reject_bearers: usize,
    reject_after: usize,
    bearer_seen: usize,
    // Table-POST failures: path prefix -> remaining 500s (interruption
    // injection, e.g. crash between reserve and trial_model insert).
    fail_table_posts: Vec<(String, usize)>,
    // Schema-drift injection: trial GET responses omit the archive_path key.
    strip_trial_archive_path: bool,
    // The canned dataset read-plane fixture (one package, one task): the
    // archive bytes and the recorded content hash, seeded by `seed_dataset`.
    dataset: Option<DatasetFixture>,
}

/// The canned dataset read-plane fixture: one `example/suite@latest`
/// package with a single `first` task whose archive the run can acquire.
pub struct DatasetFixture {
    /// The task archive bytes (`dist.tar.gz`).
    pub archive: Vec<u8>,
    /// The recorded content hash (64 hex chars).
    pub content_hash: String,
}

/// The stateful loopback mock hub. Dropping stops the accept loop.
pub struct MockHub {
    /// The `http://127.0.0.1:PORT` base URL.
    pub url: String,
    address: SocketAddr,
    state: Arc<Mutex<State>>,
    calls: Arc<Mutex<Vec<RecordedCall>>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl MockHub {
    /// Starts the mock on an ephemeral loopback port. `orgs` is the
    /// `list_my_orgs` payload (`[{id, name, display_name, kind, role}]`).
    pub fn start(api_key: &str, orgs: Vec<Value>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("mock hub bind");
        let address = listener.local_addr().expect("local addr");
        let url = format!("http://{address}");
        let state = Arc::new(Mutex::new(State {
            orgs,
            ..State::default()
        }));
        let calls = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let worker = {
            let state = Arc::clone(&state);
            let calls = Arc::clone(&calls);
            let stop = Arc::clone(&stop);
            let base = url.clone();
            let api_key = api_key.to_owned();
            thread::spawn(move || accept_loop(listener, &base, &api_key, state, calls, stop))
        };
        Self {
            url,
            address,
            state,
            calls,
            stop,
            thread: Some(worker),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|error| error.into_inner())
    }

    /// Stop accepting requests and join the worker; repeated stops are inert.
    pub fn stop(&mut self) {
        let Some(worker) = self.thread.take() else {
            return;
        };
        self.stop.store(true, Ordering::SeqCst);
        // Waking the owned loopback listener is a real shutdown event, not a
        // timer. An already-exited worker needs no wake; other failures must
        // not masquerade as completed fixture cleanup.
        if let Err(error) = TcpStream::connect(self.address) {
            assert!(
                worker.is_finished(),
                "mock hub shutdown wake failed: {error}"
            );
        }
        worker.join().expect("mock hub worker shutdown");
    }

    /// The recorded requests so far.
    pub fn calls(&self) -> Vec<RecordedCall> {
        self.calls.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Forgets the recorded requests (between runs).
    pub fn clear_calls(&self) {
        self.calls.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }

    /// A stored job row (as the mock keeps it).
    pub fn job_row(&self, id: &str) -> Option<Value> {
        self.lock().jobs.get(id).cloned()
    }

    /// A stored trial row.
    pub fn trial_row(&self, id: &str) -> Option<Value> {
        self.lock().trials.get(id).cloned()
    }

    /// Stored `trial_model` rows for one trial.
    pub fn trial_model_rows(&self, trial_id: &str) -> Vec<Value> {
        self.lock()
            .trial_models
            .iter()
            .filter(|row| row.get("trial_id").and_then(Value::as_str) == Some(trial_id))
            .cloned()
            .collect()
    }

    /// A stored object.
    pub fn object(&self, path: &str) -> Option<Vec<u8>> {
        self.lock().objects.get(path).cloned()
    }

    /// Pre-seeds a storage object (the already-exists path).
    pub fn seed_object(&self, path: &str, bytes: &[u8]) {
        self.lock().objects.insert(path.to_owned(), bytes.to_vec());
    }

    /// `list_my_orgs` reports PGRST202 (the fallback for a Hub without the function).
    pub fn set_orgs_undeployed(&self, undeployed: bool) {
        self.lock().orgs_undeployed = undeployed;
    }

    /// Hides the `organization` embed (the bare-`org_id` fallback).
    pub fn set_hide_org_embed(&self, hide: bool) {
        self.lock().hide_org_embed = hide;
    }

    /// Drops the next `n` PATCH connections mid-chunk (a transport-level
    /// failure: the client sees a closed socket).
    pub fn fail_next_patches(&self, n: usize) {
        self.lock().fail_patches = n;
    }

    /// Lets `skip` bearer requests pass, then answers the next `n` 401 — so
    /// a mid-run expiry can be aimed at a specific phase.
    pub fn reject_bearers_after(&self, skip: usize, n: usize) {
        let mut state = self.lock();
        state.reject_after = skip;
        state.reject_bearers = n;
    }

    /// Forgets all in-flight TUS uploads (HEAD then answers 404 — the
    /// stale-sidecar recreation path).
    pub fn expire_uploads(&self) {
        self.lock().uploads.clear();
    }

    /// Answers the next `n` POSTs whose path starts with `prefix` with a 500
    /// (e.g. `"/rest/v1/trial_model"` to crash between the reserve and the
    /// link write).
    pub fn fail_next_table_posts(&self, prefix: &str, n: usize) {
        self.lock().fail_table_posts.push((prefix.to_owned(), n));
    }

    /// Trial GET responses omit the `archive_path` key (schema-drift
    /// injection for the required-key decision-field rule).
    pub fn set_strip_trial_archive_path(&self, strip: bool) {
        self.lock().strip_trial_archive_path = strip;
    }

    /// Seeds the canned dataset read-plane fixture (one `example/suite`
    /// package whose `first` task's archive the run can acquire). Used by the e2e eval-upload test.
    pub fn seed_dataset(&self, archive: Vec<u8>, content_hash: &str) {
        self.lock().dataset = Some(DatasetFixture {
            archive,
            content_hash: content_hash.to_owned(),
        });
    }
}

impl Drop for MockHub {
    fn drop(&mut self) {
        self.stop();
    }
}

/// One connection's request: method, target, headers, body.
struct Request {
    method: String,
    path: String,
    query: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Request {
    /// One decoded query parameter.
    fn query_param(&self, name: &str) -> Option<String> {
        self.query.split('&').find_map(|pair| {
            let (key, value) = pair.split_once('=')?;
            (percent_decode(key) == name).then(|| percent_decode(value))
        })
    }

    /// One header's value (case-insensitive).
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }
}

/// Reads one HTTP/1.1 request from the socket (bounded headers; the body is
/// bounded by the declared Content-Length).
fn read_request(socket: &mut std::net::TcpStream) -> Option<Request> {
    socket
        .set_read_timeout(Some(Duration::from_secs(30)))
        .expect("read timeout");
    let mut bytes = Vec::new();
    let mut buffer = [0_u8; 8192];
    loop {
        let count = socket.read(&mut buffer).ok()?;
        if count == 0 {
            return None;
        }
        bytes.extend_from_slice(&buffer[..count]);
        if bytes.windows(4).any(|window| window == b"\r\n\r\n") {
            break;
        }
        if bytes.len() > 256 * 1024 {
            return None;
        }
    }
    let header_end = bytes.windows(4).position(|window| window == b"\r\n\r\n")? + 4;
    let head = String::from_utf8_lossy(&bytes[..header_end]).into_owned();
    let mut lines = head.lines();
    let request_line = lines.next()?.to_owned();
    let mut parts = request_line.split_whitespace();
    let method = parts.next()?.to_owned();
    let target = parts.next()?.to_owned();
    let (path, query) = match target.split_once('?') {
        Some((path, query)) => (path.to_owned(), query.to_owned()),
        None => (target, String::new()),
    };
    let mut headers = Vec::new();
    let mut length = 0_usize;
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        let name = name.trim().to_lowercase();
        let value = value.trim().to_owned();
        if name == "content-length" {
            length = value.parse().unwrap_or(0);
        }
        headers.push((name, value));
    }
    while bytes.len() < header_end + length {
        let count = socket.read(&mut buffer).ok()?;
        if count == 0 {
            return None;
        }
        bytes.extend_from_slice(&buffer[..count]);
    }
    Some(Request {
        method,
        path,
        query,
        headers,
        body: bytes[header_end..header_end + length].to_vec(),
    })
}

/// Writes one response with `Connection: close`.
fn respond(
    socket: &mut std::net::TcpStream,
    status: u16,
    reason: &str,
    headers: &[(&str, String)],
    body: &[u8],
) {
    let mut response = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    for (name, value) in headers {
        response.push_str(&format!("{name}: {value}\r\n"));
    }
    response.push_str("\r\n");
    let _ = socket.write_all(response.as_bytes());
    let _ = socket.write_all(body);
}

fn json_response(socket: &mut std::net::TcpStream, status: u16, body: &Value) {
    let reason = match status {
        200 => "OK",
        201 => "Created",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        409 => "Conflict",
        500 => "Internal Server Error",
        _ => "Status",
    };
    respond(
        socket,
        status,
        reason,
        &[("Content-Type", "application/json".to_owned())],
        &serde_json::to_vec(body).unwrap_or_default(),
    );
}

/// The accept loop: one request per connection, sequential (test scale).
fn accept_loop(
    listener: TcpListener,
    base: &str,
    api_key: &str,
    state: Arc<Mutex<State>>,
    calls: Arc<Mutex<Vec<RecordedCall>>>,
    stop: Arc<AtomicBool>,
) {
    while !stop.load(Ordering::SeqCst) {
        let (mut socket, _) = match listener.accept() {
            Ok(pair) => pair,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        };
        if stop.load(Ordering::SeqCst) {
            break;
        }
        let Some(request) = read_request(&mut socket) else {
            continue;
        };
        calls
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(RecordedCall {
                method: request.method.clone(),
                path: request.path.clone(),
                query: request.query.clone(),
                headers: request.headers.clone(),
                body: request.body.clone(),
            });
        handle(&mut socket, base, api_key, &state, &request);
    }
}

/// The issued bearer token (deterministic; the JWT's `sub` decodes for the
/// preflight).
fn bearer_token() -> String {
    let payload =
        serde_json::to_vec(&json!({"sub": "mock-user", "exp": 9999999999_i64})).unwrap_or_default();
    let mut token = base64_url(b"eyJhbGciOiJub25lIn0");
    token.push('.');
    token.push_str(&base64_url(&payload));
    token.push_str(".sig");
    token
}

/// Minimal base64url-no-pad encoding for the mock JWT.
fn base64_url(bytes: &[u8]) -> String {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let value = (b0 << 16) | (b1 << 8) | b2;
        out.push(ALPHABET[(value >> 18) as usize & 63] as char);
        out.push(ALPHABET[(value >> 12) as usize & 63] as char);
        if chunk.len() > 1 {
            out.push(ALPHABET[(value >> 6) as usize & 63] as char);
        }
        if chunk.len() > 2 {
            out.push(ALPHABET[value as usize & 63] as char);
        }
    }
    out
}

/// The routing entry point.
fn handle(
    socket: &mut std::net::TcpStream,
    base: &str,
    api_key: &str,
    state: &Arc<Mutex<State>>,
    request: &Request,
) {
    // The token exchange is unauthenticated-bearer: it checks the publishable
    // key and the personal key only.
    if request.path == "/functions/v1/api-key-exchange" {
        let ok = request.headers.iter().any(|(name, _)| name == "apikey")
            && serde_json::from_slice::<Value>(&request.body)
                .ok()
                .and_then(|body| {
                    body.get("api_key")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                })
                .as_deref()
                == Some(api_key);
        if ok {
            json_response(
                socket,
                200,
                &json!({"access_token": bearer_token(), "expires_in": 900}),
            );
        } else {
            json_response(socket, 401, &json!({"message": "invalid api key"}));
        }
        return;
    }
    // Bearer check + one-shot 401 injection.
    let bearer = request
        .headers
        .iter()
        .find(|(name, _)| name == "authorization")
        .and_then(|(_, value)| value.strip_prefix("Bearer ").map(str::to_owned));
    if bearer.as_deref() != Some(bearer_token().as_str()) {
        json_response(socket, 401, &json!({"message": "invalid bearer token"}));
        return;
    }
    {
        let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
        state.bearer_seen += 1;
        if state.reject_bearers > 0 && state.bearer_seen > state.reject_after {
            state.reject_bearers -= 1;
            drop(state);
            json_response(socket, 401, &json!({"message": "token expired"}));
            return;
        }
    }
    if request
        .path
        .starts_with("/rest/v1/rpc/resolve_task_version")
    {
        let state = state.lock().unwrap_or_else(|e| e.into_inner());
        match &state.dataset {
            Some(fixture) => json_response(
                socket,
                200,
                &json!({
                    "id": "one",
                    "archive_path": "example/first/hash/dist.tar.gz",
                    "content_hash": fixture.content_hash,
                }),
            ),
            None => json_response(socket, 404, &json!({"message": "no dataset fixture"})),
        }
    } else if request.path.starts_with("/rest/v1/") {
        handle_rest(socket, state, request);
    } else if request.path.starts_with("/storage/v1/") {
        handle_storage(socket, base, state, request);
    } else {
        json_response(socket, 404, &json!({"message": "unknown path"}));
    }
}

/// The `eq.` filter value of one query parameter.
fn eq_filter(request: &Request, name: &str) -> Option<String> {
    request
        .query_param(name)
        .and_then(|value| value.strip_prefix("eq.").map(str::to_owned))
}

/// PostgREST table/RPC handling.
fn handle_rest(socket: &mut std::net::TcpStream, state: &Arc<Mutex<State>>, request: &Request) {
    let table = request.path.trim_start_matches("/rest/v1/");
    if request.method == "POST" {
        let mut state_guard = state.lock().unwrap_or_else(|e| e.into_inner());
        let mut failed = false;
        for (prefix, remaining) in &mut state_guard.fail_table_posts {
            if request.path.starts_with(prefix.as_str()) && *remaining > 0 {
                *remaining -= 1;
                failed = true;
                break;
            }
        }
        drop(state_guard);
        if failed {
            json_response(socket, 500, &json!({"message": "injected table failure"}));
            return;
        }
    }
    // The canned dataset read-plane fixture (single package, single task).
    if table.starts_with("package") && request.method == "GET" {
        json_response(
            socket,
            200,
            &json!([{"name":"suite","org":{"name":"example"}}]),
        );
        return;
    }
    if table.starts_with("dataset_version_tag") && request.method == "GET" {
        let state = state.lock().unwrap_or_else(|e| e.into_inner());
        let hash = state
            .dataset
            .as_ref()
            .map(|fixture| fixture.content_hash.clone())
            .unwrap_or_else(|| "f".repeat(64));
        json_response(
            socket,
            200,
            &json!([{"dataset_version":{"id":"dataset","content_hash":hash,"revision":1}}]),
        );
        return;
    }
    if table.starts_with("dataset_version_task") && request.method == "GET" {
        let state = state.lock().unwrap_or_else(|e| e.into_inner());
        let hash = state
            .dataset
            .as_ref()
            .map(|fixture| fixture.content_hash.clone())
            .unwrap_or_else(|| "f".repeat(64));
        json_response(
            socket,
            200,
            &json!([{"task_version_id":"one","task_version":{"content_hash":hash,"package":{"name":"first","org":{"name":"example"}}}}]),
        );
        return;
    }
    if table.starts_with("dataset_version_file") && request.method == "GET" {
        json_response(socket, 200, &json!([]));
        return;
    }
    match table {
        "rpc/list_my_orgs" => {
            let state = state.lock().unwrap_or_else(|e| e.into_inner());
            if state.orgs_undeployed {
                json_response(
                    socket,
                    404,
                    &json!({
                        "code": "PGRST202",
                        "message": "Could not find the function public.list_my_orgs() in the schema cache"
                    }),
                );
            } else {
                json_response(socket, 200, &json!(state.orgs));
            }
        }
        "job" => handle_table(socket, state, request, Table::Job),
        "trial" => handle_table(socket, state, request, Table::Trial),
        "trial_model" => handle_table(socket, state, request, Table::TrialModel),
        "agent" => handle_dimension(socket, state, request, Dimension::Agent),
        "model" => handle_dimension(socket, state, request, Dimension::Model),
        "organization" | "org_membership" => {
            json_response(socket, 200, &json!([]));
        }
        _ => json_response(socket, 404, &json!({"message": "unknown table"})),
    }
}

/// The write-plane tables with row state.
enum Table {
    Job,
    Trial,
    TrialModel,
}

/// The merge-upserted dimension tables.
enum Dimension {
    Agent,
    Model,
}

/// Row store access by table.
fn table_rows<'m>(state: &'m mut State, table: &Table) -> &'m mut BTreeMap<String, Value> {
    match table {
        Table::Job => &mut state.jobs,
        Table::Trial => &mut state.trials,
        Table::TrialModel => unreachable!("trial_model is a vec"),
    }
}

/// Materializes the table's NULL column defaults, the way real PostgREST
/// returns every column of a stored row (unset columns come back as explicit
/// nulls — the required-key decision-field rule depends on it).
fn normalize_row(table: &Table, mut row: Value) -> Value {
    let columns: &[&str] = match table {
        Table::Job => &[
            "id",
            "job_name",
            "started_at",
            "config",
            "visibility",
            "org_id",
            "archive_path",
            "finished_at",
            "log_path",
            "n_planned_trials",
        ],
        Table::Trial => &[
            "id",
            "trial_name",
            "task_name",
            "task_content_hash",
            "lock",
            "job_id",
            "agent_id",
            "config",
            "started_at",
            "finished_at",
            "rewards",
            "exception_type",
            "environment_setup_started_at",
            "environment_setup_finished_at",
            "agent_setup_started_at",
            "agent_setup_finished_at",
            "agent_execution_started_at",
            "agent_execution_finished_at",
            "verifier_started_at",
            "verifier_finished_at",
            "archive_path",
            "trajectory_path",
        ],
        Table::TrialModel => &[
            "trial_id",
            "model_id",
            "n_input_tokens",
            "n_cache_tokens",
            "n_output_tokens",
            "cost_usd",
        ],
    };
    if let Some(object) = row.as_object_mut() {
        for column in columns {
            object.entry((*column).to_owned()).or_insert(Value::Null);
        }
    }
    row
}

/// GET/POST/PATCH on one table.
fn handle_table(
    socket: &mut std::net::TcpStream,
    state: &Arc<Mutex<State>>,
    request: &Request,
    table: Table,
) {
    let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
    match request.method.as_str() {
        "GET" => {
            let rows: Vec<Value> = match &table {
                Table::Job => eq_filter(request, "id")
                    .and_then(|id| state.jobs.get(&id).cloned())
                    .into_iter()
                    .collect(),
                Table::Trial => {
                    let job_id = eq_filter(request, "job_id");
                    let mut rows: Vec<Value> = state
                        .trials
                        .values()
                        .filter(|row| {
                            job_id.as_deref().is_none_or(|job_id| {
                                row.get("job_id").and_then(Value::as_str) == Some(job_id)
                            })
                        })
                        .cloned()
                        .collect();
                    rows.sort_by_key(|row| {
                        row.get("trial_name")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned()
                    });
                    let offset = request
                        .query_param("offset")
                        .and_then(|value| value.parse::<usize>().ok())
                        .unwrap_or(0);
                    let limit = request
                        .query_param("limit")
                        .and_then(|value| value.parse::<usize>().ok())
                        .unwrap_or(1000);
                    rows.into_iter().skip(offset).take(limit).collect()
                }
                Table::TrialModel => eq_filter(request, "trial_id")
                    .map(|trial_id| {
                        state
                            .trial_models
                            .iter()
                            .filter(|row| {
                                row.get("trial_id").and_then(Value::as_str) == Some(&*trial_id)
                            })
                            .cloned()
                            .collect()
                    })
                    .unwrap_or_default(),
            };
            // Schema-drift injection: trial rows without the archive_path
            // key (the required-key decision-field rule must fail closed).
            let rows: Vec<Value> = match &table {
                Table::Trial if state.strip_trial_archive_path => rows
                    .into_iter()
                    .map(|mut row| {
                        if let Some(object) = row.as_object_mut() {
                            object.shift_remove("archive_path");
                        }
                        row
                    })
                    .collect(),
                _ => rows,
            };
            // The org embed for the owner-org probe: when the select asks for
            // it, attach the organization object (unless hidden).
            let rows: Vec<Value> = match &table {
                Table::Job
                    if request
                        .query_param("select")
                        .is_some_and(|s| s.contains("organization")) =>
                {
                    rows.into_iter()
                        .map(|mut row| {
                            if !state.hide_org_embed
                                && let Some(org_id) = row.get("org_id").and_then(Value::as_str)
                                && let Some(org) = state.orgs.iter().find(|org| {
                                    org.get("id").and_then(Value::as_str) == Some(org_id)
                                })
                            {
                                row["organization"] = org.clone();
                            }
                            row
                        })
                        .collect()
                }
                _ => rows,
            };
            json_response(socket, 200, &json!(rows));
        }
        "POST" => {
            let body: Value = serde_json::from_slice(&request.body).unwrap_or(Value::Null);
            let rows: Vec<Value> = body.as_array().cloned().unwrap_or_else(|| vec![body]);
            let prefer = request.header("prefer").unwrap_or_default().to_owned();
            let ignore_duplicates = prefer.contains("resolution=ignore-duplicates");
            let on_conflict = request.query_param("on_conflict");
            let mut representation = Vec::new();
            match &table {
                Table::TrialModel => {
                    for row in rows {
                        let key = (
                            row.get("trial_id")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_owned(),
                            row.get("model_id")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_owned(),
                        );
                        let exists = state.trial_models.iter().any(|existing| {
                            existing.get("trial_id").and_then(Value::as_str) == Some(&*key.0)
                                && existing.get("model_id").and_then(Value::as_str) == Some(&*key.1)
                        });
                        if exists && ignore_duplicates {
                            continue;
                        }
                        if !exists {
                            state
                                .trial_models
                                .push(normalize_row(&Table::TrialModel, row));
                        }
                        representation.push(json!({}));
                    }
                }
                _ => {
                    let store = table_rows(&mut state, &table);
                    for row in rows {
                        let row = normalize_row(&table, row);
                        let id = row
                            .get("id")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned();
                        if store.contains_key(&id) && ignore_duplicates && on_conflict.is_some() {
                            continue;
                        }
                        store.insert(id, row.clone());
                        representation.push(row);
                    }
                }
            }
            json_response(socket, 201, &json!(representation));
        }
        "PATCH" => {
            let body: Value = serde_json::from_slice(&request.body).unwrap_or(Value::Null);
            let mut representation = Vec::new();
            match &table {
                Table::Job | Table::Trial => {
                    let store = table_rows(&mut state, &table);
                    if let Some(id) = eq_filter(request, "id")
                        && let Some(existing) = store.get_mut(&id)
                        && let (Some(update), Some(base)) =
                            (body.as_object(), existing.as_object_mut())
                    {
                        for (key, value) in update {
                            base.insert(key.clone(), value.clone());
                        }
                        representation.push(existing.clone());
                    }
                }
                Table::TrialModel => {}
            }
            json_response(socket, 200, &json!(representation));
        }
        _ => json_response(socket, 404, &json!({"message": "unknown method"})),
    }
}

/// The agent/model merge-upserts (returning the row's `id`).
fn handle_dimension(
    socket: &mut std::net::TcpStream,
    state: &Arc<Mutex<State>>,
    request: &Request,
    dimension: Dimension,
) {
    let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
    let (store, key_fields): (&mut BTreeMap<String, Value>, &[&str]) = match &dimension {
        Dimension::Agent => (&mut state.agents, &["added_by", "name", "version"]),
        Dimension::Model => (&mut state.models, &["added_by", "name", "provider"]),
    };
    if request.method == "GET" {
        // The identity-comparison probes read dimensions back by id.
        let row = eq_filter(request, "id").and_then(|id| store.get(&id).cloned());
        json_response(socket, 200, &json!(row.into_iter().collect::<Vec<_>>()));
        return;
    }
    let body: Value = serde_json::from_slice(&request.body).unwrap_or(Value::Null);
    let id = match store.values().find(|row| {
        key_fields
            .iter()
            .all(|field| row_identity_value(row, field) == identity_component(&body, field))
    }) {
        Some(row) => row
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
        None => {
            let id = format!("dim-{:08x}", store.len() + 1);
            let mut row = body.clone();
            row["id"] = json!(id);
            // The DB default the oracle relies on: an omitted provider stores
            // 'unknown'.
            if row.get("provider").is_none() {
                row["provider"] = json!("unknown");
            }
            store.insert(id.clone(), row);
            id
        }
    };
    json_response(socket, 201, &json!([{"id": id}]));
}

/// Storage handling: small-object POSTs, the TUS resumable subset, and the
/// authenticated download.
fn handle_storage(
    socket: &mut std::net::TcpStream,
    base: &str,
    state: &Arc<Mutex<State>>,
    request: &Request,
) {
    let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
    if request.path == "/storage/v1/upload/resumable" && request.method == "POST" {
        // TUS creation.
        let metadata = request.header("upload-metadata").unwrap_or_default();
        let object = metadata
            .split(',')
            .find_map(|part| {
                let mut fields = part.split_whitespace();
                match (fields.next(), fields.next()) {
                    (Some("objectName"), Some(value)) => Some(value.to_owned()),
                    _ => None,
                }
            })
            .and_then(|encoded| base64_url_decode(&encoded));
        let length = request
            .header("upload-length")
            .and_then(|value| value.parse::<u64>().ok())
            .unwrap_or(0);
        let Some(object) = object else {
            json_response(socket, 400, &json!({"message": "missing objectName"}));
            return;
        };
        if state.objects.contains_key(&object) {
            json_response(
                socket,
                400,
                &json!({"message": "The resource already exists"}),
            );
            return;
        }
        state.next_upload += 1;
        let upload_id = format!("upload-{}", state.next_upload);
        state.uploads.insert(
            upload_id.clone(),
            TusUpload {
                object,
                length,
                data: Vec::new(),
            },
        );
        respond(
            socket,
            201,
            "Created",
            &[
                (
                    "Location",
                    format!("{base}/storage/v1/upload/resumable/{upload_id}"),
                ),
                ("Tus-Resumable", "1.0.0".to_owned()),
            ],
            &[],
        );
        return;
    }
    if let Some(upload_id) = request.path.strip_prefix("/storage/v1/upload/resumable/") {
        let upload_id = upload_id.to_owned();
        match request.method.as_str() {
            "HEAD" => {
                let offset = state
                    .uploads
                    .get(&upload_id)
                    .map(|upload| upload.data.len() as u64);
                match offset {
                    Some(offset) => respond(
                        socket,
                        200,
                        "OK",
                        &[
                            ("Upload-Offset", offset.to_string()),
                            ("Tus-Resumable", "1.0.0".to_owned()),
                        ],
                        &[],
                    ),
                    None => json_response(socket, 404, &json!({"message": "upload not found"})),
                }
            }
            "PATCH" => {
                if state.fail_patches > 0 {
                    state.fail_patches -= 1;
                    drop(state);
                    // A mid-chunk transport failure: close without answering.
                    return;
                }
                let offset = request
                    .header("upload-offset")
                    .and_then(|value| value.parse::<u64>().ok());
                let Some(upload) = state.uploads.get_mut(&upload_id) else {
                    json_response(socket, 404, &json!({"message": "upload not found"}));
                    return;
                };
                let new_offset = match offset {
                    Some(offset) if offset == upload.data.len() as u64 => {
                        upload.data.extend_from_slice(&request.body);
                        upload.data.len() as u64
                    }
                    _ => {
                        json_response(socket, 409, &json!({"message": "offset conflict"}));
                        return;
                    }
                };
                let complete = upload.data.len() as u64 >= upload.length;
                let object = complete.then(|| upload.object.clone());
                let data = complete.then(|| upload.data.clone());
                respond(
                    socket,
                    204,
                    "No Content",
                    &[
                        ("Upload-Offset", new_offset.to_string()),
                        ("Tus-Resumable", "1.0.0".to_owned()),
                    ],
                    &[],
                );
                if let (Some(object), Some(data)) = (object, data) {
                    state.objects.insert(object, data);
                    state.uploads.remove(&upload_id);
                }
            }
            _ => json_response(socket, 404, &json!({"message": "unknown method"})),
        }
        return;
    }
    if let Some(object) = request.path.strip_prefix("/storage/v1/object/results/")
        && request.method == "POST"
    {
        // The small multipart endpoint: x-upsert false conflicts.
        if state.objects.contains_key(object) {
            json_response(
                socket,
                409,
                &json!({"message": "The resource already exists"}),
            );
            return;
        }
        state
            .objects
            .insert(object.to_owned(), request.body.clone());
        json_response(socket, 200, &json!({"Key": object}));
        return;
    }
    if request.path == "/storage/v1/object/authenticated/packages/example/first/hash/dist.tar.gz"
        && request.method == "GET"
    {
        match &state.dataset {
            Some(fixture) => {
                let bytes = fixture.archive.clone();
                drop(state);
                respond(socket, 200, "OK", &[], &bytes);
            }
            None => json_response(socket, 404, &json!({"message": "no dataset fixture"})),
        }
        return;
    }
    if let Some(object) = request
        .path
        .strip_prefix("/storage/v1/object/authenticated/results/")
        && request.method == "GET"
    {
        match state.objects.get(object) {
            Some(bytes) => {
                let bytes = bytes.clone();
                drop(state);
                respond(socket, 200, "OK", &[], &bytes);
            }
            None => json_response(socket, 404, &json!({"message": "object not found"})),
        }
        return;
    }
    json_response(socket, 404, &json!({"message": "unknown storage path"}));
}

/// Minimal base64url decoding for the TUS `Upload-Metadata` values.
fn base64_url_decode(value: &str) -> Option<String> {
    let alphabet = |byte: u8| -> Option<u32> {
        match byte {
            b'A'..=b'Z' => Some((byte - b'A') as u32),
            b'a'..=b'z' => Some((byte - b'a' + 26) as u32),
            b'0'..=b'9' => Some((byte - b'0' + 52) as u32),
            b'-' => Some(62),
            b'_' => Some(63),
            _ => None,
        }
    };
    let mut out = Vec::new();
    let mut accumulator = 0_u32;
    let mut bits = 0_u32;
    for byte in value.bytes() {
        if byte == b'=' {
            break;
        }
        accumulator = (accumulator << 6) | alphabet(byte)?;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((accumulator >> bits) as u8);
        }
    }
    String::from_utf8(out).ok()
}

/// A stored row's identity component (`provider` defaults to `'unknown'`,
/// mirroring the DB default the oracle relies on).
fn row_identity_value(row: &Value, field: &str) -> String {
    if field == "provider" {
        return row
            .get("provider")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_owned();
    }
    row.get(field)
        .and_then(Value::as_str)
        .unwrap_or("<default>")
        .to_owned()
}

/// The request body's identity component (a missing `provider` means the
/// `'unknown'` default will fire).
fn identity_component(body: &Value, field: &str) -> String {
    if field == "provider" {
        return body
            .get("provider")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_owned();
    }
    body.get(field)
        .and_then(Value::as_str)
        .unwrap_or("<default>")
        .to_owned()
}
