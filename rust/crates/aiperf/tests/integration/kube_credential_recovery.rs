// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public native credential recovery over real HTTP and controlling terminals.
#![cfg(unix)]

use serde_json::{Value, json};
use std::{
    fs::File,
    io::{Read, Write},
    net::TcpListener,
    os::fd::{AsRawFd, FromRawFd},
    process::{Child, Command, ExitStatus, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

/// A structurally valid OIDC id-token with the given `exp`; the fake cluster
/// never verifies the signature.
fn oidc_token(expiration: i64) -> String {
    use base64::Engine as _;
    let encode = |value: &str| base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(value);
    format!(
        "{}.{}.{}",
        encode(r#"{"alg":"none"}"#),
        encode(&format!(
            r#"{{"exp":{expiration},"iss":"https://issuer.fixture"}}"#
        )),
        encode("fixture-signature")
    )
}

/// An oracle `oidc` auth-provider user whose id-token has the given expiry and
/// no refresh token (pinned kubernetes_asyncio).
fn oidc_user(expiration: i64) -> Value {
    json!({"auth-provider":{"name":"oidc","config":{
        "id-token": oidc_token(expiration),
        "client-id": "fixture-client",
        "idp-issuer-url": "https://issuer.fixture"
    }}})
}

struct Cluster {
    directory: tempfile::TempDir,
    address: std::net::SocketAddr,
    requests: Arc<Mutex<Vec<(String, String)>>>,
    stop: Arc<AtomicBool>,
    server: Option<std::thread::JoinHandle<()>>,
}
impl Cluster {
    fn new() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let address = listener.local_addr().unwrap();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let fresh_oidc_authorization =
            format!("authorization: Bearer {}", oidc_token(4_102_444_800));
        let (recording, stopping) = (requests.clone(), stop.clone());
        let server = std::thread::spawn(move || {
            while !stopping.load(Ordering::Relaxed) {
                let (mut stream, _) = match listener.accept() {
                    Ok(connection) => connection,
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                        continue;
                    }
                    Err(_) => break,
                };
                stream
                    .set_read_timeout(Some(Duration::from_secs(3)))
                    .unwrap();
                let mut bytes = Vec::new();
                let mut buffer = [0; 8192];
                let header = loop {
                    let count = stream.read(&mut buffer).unwrap_or(0);
                    if count == 0 {
                        break None;
                    }
                    bytes.extend_from_slice(&buffer[..count]);
                    assert!(bytes.len() < 1024 * 1024);
                    if let Some(end) = bytes.windows(4).position(|bytes| bytes == b"\r\n\r\n") {
                        break Some(String::from_utf8_lossy(&bytes[..end]).into_owned());
                    }
                };
                let Some(header) = header else {
                    continue;
                };
                let mut words = header.split_whitespace();
                let method = words.next().unwrap().to_owned();
                let path = words.next().unwrap().to_owned();
                let authorized = header.lines().any(|line| {
                    line.eq_ignore_ascii_case("authorization: Bearer fixture-fresh-token")
                        || line.eq_ignore_ascii_case(&fresh_oidc_authorization)
                });
                recording
                    .lock()
                    .unwrap()
                    .push((method.clone(), path.clone()));
                let (code, body) = if !authorized || method != "GET" {
                    (
                        401,
                        json!({"apiVersion":"v1","kind":"Status","code":401,"status":"Failure","reason":"Unauthorized","message":"private-api-auth-detail"}),
                    )
                } else if path
                    .split('?')
                    .next()
                    .unwrap_or(&path)
                    .ends_with("/aiperfjobs/run")
                {
                    (
                        200,
                        json!({"apiVersion":"aiperf.nvidia.com/v1alpha1","kind":"AIPerfJob","metadata":{"name":"run","namespace":"bench","uid":"run-uid","resourceVersion":"1"},"status":{"phase":"Running"}}),
                    )
                } else {
                    (
                        200,
                        json!({"apiVersion":"v1","kind":"List","metadata":{"resourceVersion":"1"},"items":[]}),
                    )
                };
                let body = serde_json::to_vec(&body).unwrap();
                let _ = write!(
                    stream,
                    "HTTP/1.1 {code} Fixture\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(&body);
            }
        });
        let cluster = Self {
            directory: tempfile::tempdir().unwrap(),
            address,
            requests,
            stop,
            server: Some(server),
        };
        cluster.configure(json!({"token":"fixture-old-token"}), address);
        cluster
    }
    fn configure(&self, user: Value, address: std::net::SocketAddr) {
        let document = json!({"apiVersion":"v1","kind":"Config","current-context":"fixture", "clusters":[{"name":"fixture","cluster":{"server":format!("http://{address}")}}], "contexts":[{"name":"fixture","context":{"cluster":"fixture","user":"fixture","namespace":"bench"}}], "users":[{"name":"fixture","user":user}]});
        // Atomic replace: a waiting reload must never observe a torn write —
        // per the oracle a malformed selected file is terminal, not retried.
        let staging = self.directory.path().join("config.staging");
        std::fs::write(&staging, document.to_string()).unwrap();
        std::fs::rename(&staging, self.directory.path().join("config")).unwrap();
    }
    fn command(&self, arguments: &[&str]) -> Command {
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        for (name, _) in std::env::vars_os() {
            if name.to_string_lossy().starts_with("AIPERF_") {
                command.env_remove(name);
            }
        }
        command
            .args(arguments)
            .env("KUBECONFIG", self.directory.path().join("config"))
            .env(
                "AIPERF_LAST_KUBE_BENCHMARK_PATH",
                self.directory.path().join("last.json"),
            )
            .env(
                "AIPERF_K8S_CREDENTIAL_RETRY_INITIAL_BACKOFF_SECONDS",
                "0.05",
            )
            .env("AIPERF_K8S_CREDENTIAL_RETRY_MAX_BACKOFF_SECONDS", "0.1")
            .env("NO_PROXY", "*")
            .env_remove("KUBERNETES_SERVICE_HOST")
            .env_remove("KUBERNETES_SERVICE_PORT");
        command
    }
}
impl Drop for Cluster {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.server.take().unwrap().join().unwrap();
    }
}

struct TerminalChild {
    child: Child,
    master: File,
    bytes: Arc<Mutex<Vec<u8>>>,
    reader: Option<std::thread::JoinHandle<()>>,
}
impl TerminalChild {
    fn spawn(mut command: Command) -> Self {
        use std::os::unix::process::CommandExt;
        let (mut master, mut slave) = (-1, -1);
        // SAFETY: both outputs point to valid descriptor storage.
        assert_eq!(
            unsafe {
                libc::openpty(
                    &mut master,
                    &mut slave,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            },
            0
        );
        // SAFETY: each new descriptor is adopted once.
        let master = unsafe { File::from_raw_fd(master) };
        let slave = unsafe { File::from_raw_fd(slave) };
        for file in [&master, &slave] {
            assert_ne!(
                unsafe { libc::fcntl(file.as_raw_fd(), libc::F_SETFD, libc::FD_CLOEXEC) },
                -1
            );
        }
        command
            .stdin(Stdio::from(slave.try_clone().unwrap()))
            .stdout(Stdio::from(slave.try_clone().unwrap()))
            .stderr(Stdio::from(slave));
        // SAFETY: session and terminal setup only use async-signal-safe syscalls.
        unsafe {
            command.pre_exec(|| {
                if libc::setsid() == -1
                    || libc::ioctl(libc::STDIN_FILENO, libc::TIOCSCTTY as _, 0) == -1
                {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let child = command.spawn().unwrap();
        drop(command);
        let bytes = Arc::new(Mutex::new(Vec::new()));
        let capture = bytes.clone();
        let mut stream = master.try_clone().unwrap();
        let reader = std::thread::spawn(move || {
            let mut buffer = [0; 8192];
            loop {
                match stream.read(&mut buffer) {
                    Ok(0) => break,
                    Ok(count) => {
                        let mut bytes = capture.lock().unwrap();
                        assert!(bytes.len() + count < 4 * 1024 * 1024);
                        bytes.extend_from_slice(&buffer[..count]);
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(error) if error.raw_os_error() == Some(libc::EIO) => break,
                    Err(error) => panic!("terminal read: {error}"),
                }
            }
        });
        Self {
            child,
            master,
            bytes,
            reader: Some(reader),
        }
    }
    fn wait_text(&mut self, expected: &str) {
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            let text = String::from_utf8_lossy(&self.bytes.lock().unwrap()).into_owned();
            if text.contains(expected) {
                return;
            }
            assert!(
                self.child.try_wait().unwrap().is_none(),
                "native command exited before {expected}: {text}"
            );
            assert!(
                Instant::now() < deadline,
                "terminal did not show {expected}: {text}"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    fn finish(&mut self) -> (ExitStatus, String) {
        let deadline = Instant::now() + Duration::from_secs(20);
        let status = loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                break status;
            }
            assert!(
                Instant::now() < deadline,
                "native credential command did not finish"
            );
            std::thread::sleep(Duration::from_millis(5));
        };
        self.reader.take().unwrap().join().unwrap();
        let text = String::from_utf8_lossy(&self.bytes.lock().unwrap()).into_owned();
        for secret in [
            "fixture-old-token",
            "fixture-fresh-token",
            "private-api-auth-detail",
        ] {
            assert!(!text.contains(secret), "credential detail reflected");
        }
        (status, text)
    }
}
impl Drop for TerminalChild {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn interactive_read_resumes_after_selected_token_rotation() {
    let cluster = Cluster::new();
    let mut child = TerminalChild::spawn(cluster.command(&["kube", "list", "-n", "bench"]));
    child.wait_text("Kubernetes credentials for the current Kubernetes context are not valid");
    cluster.configure(json!({"token":"fixture-fresh-token"}), cluster.address);
    let (status, text) = child.finish();
    assert!(status.success(), "{text}");
    assert!(
        text.contains("✓ Kubernetes credentials restored for the current Kubernetes context"),
        "{text}"
    );
    let requests = cluster.requests.lock().unwrap();
    assert!(requests.len() >= 2);
    assert!(requests.iter().all(|(method, _)| method == "GET"));
}

#[test]
fn interactive_load_waits_for_an_expired_oidc_login() {
    let cluster = Cluster::new();
    cluster.configure(oidc_user(1_000_000_000), cluster.address);
    let mut child = TerminalChild::spawn(cluster.command(&[
        "kube",
        "list",
        "-n",
        "bench",
        "--kube-context",
        "fixture",
    ]));
    // The expired id-token is rejected while loading the selected kubeconfig:
    // the wait notice names the selected context and no doomed request is sent
    // (oracle `_load_kubeconfig` in the Python operator).
    child.wait_text("Kubernetes credentials for fixture are not valid");
    assert!(
        cluster.requests.lock().unwrap().is_empty(),
        "the load-time wait must precede any request: {:?}",
        cluster.requests.lock().unwrap()
    );
    cluster.configure(oidc_user(4_102_444_800), cluster.address);
    let (status, text) = child.finish();
    assert!(status.success(), "{text}");
    assert!(
        text.contains("✓ Kubernetes credentials restored for fixture"),
        "{text}"
    );
    assert!(!cluster.requests.lock().unwrap().is_empty());
}

#[test]
fn noninteractive_expired_oidc_fails_at_load_without_a_request() {
    let cluster = Cluster::new();
    cluster.configure(oidc_user(1_000_000_000), cluster.address);
    let output = cluster
        .command(&["kube", "list", "-n", "bench"])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("No valid id-token, and cannot refresh without refresh-token"),
        "{stderr}"
    );
    assert!(
        cluster.requests.lock().unwrap().is_empty(),
        "an expired id-token must fail at load, not at a doomed request"
    );
}

#[test]
fn interactive_recovery_stops_when_the_selected_file_is_removed() {
    let cluster = Cluster::new();
    let mut child = TerminalChild::spawn(cluster.command(&["kube", "list", "-n", "bench"]));
    child.wait_text("Kubernetes credentials for the current Kubernetes context are not valid");
    // A non-authentication reload failure is terminal (as in the Python
    // operator), not retried forever.
    std::fs::remove_file(cluster.directory.path().join("config")).unwrap();
    let (status, text) = child.finish();
    assert!(!status.success(), "{text}");
    assert!(text.contains("could not be reloaded"), "{text}");
    assert!(!text.contains("credentials restored"), "{text}");
}

#[test]
fn gcp_cached_credentials_do_not_require_an_unused_command() {
    for command in [
        "aiperf-fixture-missing-credential-command",
        "/aiperf-fixture-missing-credential-command",
    ] {
        for cached in [
            json!({"id-token":"fixture-fresh-token"}),
            json!({"access-token":"fixture-fresh-token","expiry":"2099-01-01T00:00:00Z"}),
        ] {
            let cluster = Cluster::new();
            let mut config = cached;
            config["cmd-path"] = json!(command);
            cluster.configure(
                json!({"auth-provider":{"name":"gcp","config":config}}),
                cluster.address,
            );
            let output = cluster
                .command(&["kube", "list", "-n", "bench"])
                .stdin(Stdio::null())
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(!cluster.requests.lock().unwrap().is_empty());
        }
        let cluster = Cluster::new();
        cluster.configure(json!({"auth-provider":{"name":"gcp","config":{"cmd-path":command,"access-token":"fixture-old-token","expiry":"2000-01-01T00:00:00Z"}}}), cluster.address);
        let output = cluster
            .command(&["kube", "list", "-n", "bench"])
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(cluster.requests.lock().unwrap().is_empty());
    }
}

/// The watchdog is independent of Tokio and owns only this CLI child. Readers
/// drain both pipes while waiting, so provider output cannot deadlock the test.
fn bounded_output(mut command: Command) -> std::process::Output {
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let drain = |mut pipe: Box<dyn Read + Send>| {
        std::thread::spawn(move || {
            let mut bytes = Vec::new();
            pipe.read_to_end(&mut bytes).unwrap();
            bytes
        })
    };
    let stdout = drain(Box::new(child.stdout.take().unwrap()));
    let stderr = drain(Box::new(child.stderr.take().unwrap()));
    let deadline = Instant::now() + Duration::from_secs(15);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("credential command exceeded its independent real-clock watchdog");
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    std::process::Output {
        status,
        stdout: stdout.join().unwrap(),
        stderr: stderr.join().unwrap(),
    }
}

/// A valid executable whose name contains the `not logged in` phrase an
/// auth-failure classifier keys on.
/// Private output must not escape through any public timeout diagnostic.
fn hanging_provider(cluster: &Cluster) -> std::path::PathBuf {
    use std::os::unix::fs::PermissionsExt as _;
    let executable = cluster.directory.path().join("not logged in-provider");
    std::fs::write(
        &executable,
        "#!/bin/sh\nprintf 'private-provider-stdout'\nprintf 'private-provider-stderr' >&2\nexec sleep 3600\n",
    )
    .unwrap();
    std::fs::set_permissions(&executable, std::fs::Permissions::from_mode(0o700)).unwrap();
    cluster.configure(json!({"exec":{"command":executable,"apiVersion":"client.authentication.k8s.io/v1","interactiveMode":"Never"}}), cluster.address);
    executable
}

#[test]
fn noninteractive_hanging_provider_returns_a_redacted_deadline_without_a_request() {
    let cluster = Cluster::new();
    let executable = hanging_provider(&cluster);
    let mut command = cluster.command(&["kube", "list", "-n", "bench"]);
    command.env("AIPERF_K8S_CREDENTIAL_PROVIDER_TIMEOUT_SECONDS", "0.05");
    let output = bounded_output(command);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains(executable.to_str().unwrap()), "{stderr}");
    assert!(stderr.contains("0.05 seconds"), "{stderr}");
    assert!(stderr.contains("execution deadline"), "{stderr}");
    for bytes in [&output.stdout, &output.stderr] {
        let text = String::from_utf8_lossy(bytes);
        assert!(!text.contains("private-provider-stdout"), "{text}");
        assert!(!text.contains("private-provider-stderr"), "{text}");
        assert!(!text.contains("AIPerf will keep retrying"), "{text}");
    }
    assert!(cluster.requests.lock().unwrap().is_empty());
    assert!(!cluster.directory.path().join("last.json").exists());
}

#[test]
fn explicit_eval_and_operator_fallback_bound_hanging_providers_before_effects() {
    for arguments in [
        #[cfg(feature = "eval-kubernetes")]
        &[
            "kube",
            "eval",
            "status",
            "fixture-eval",
            "--kube-context",
            "fixture",
            "-n",
            "bench",
        ][..],
        &["--kube-operator"][..],
    ] {
        let cluster = Cluster::new();
        let executable = hanging_provider(&cluster);
        let results = cluster.directory.path().join("operator-results");
        let mut command = cluster.command(arguments);
        command
            .env("AIPERF_K8S_CREDENTIAL_PROVIDER_TIMEOUT_SECONDS", "0.05")
            .env("AIPERF_RESULTS_DIR", &results);
        let output = bounded_output(command);
        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("execution deadline"), "{stderr}");
        assert!(stderr.contains("0.05 seconds"), "{stderr}");
        assert!(stderr.contains(executable.to_str().unwrap()), "{stderr}");
        for bytes in [&output.stdout, &output.stderr] {
            let text = String::from_utf8_lossy(bytes);
            assert!(!text.contains("private-provider-stdout"), "{text}");
            assert!(!text.contains("private-provider-stderr"), "{text}");
        }
        assert!(cluster.requests.lock().unwrap().is_empty());
        assert!(
            !results.exists(),
            "operator opened results before credential refusal"
        );
    }
}

#[cfg(feature = "eval-kubernetes")]
#[test]
fn foreground_eval_reports_a_hanging_provider_before_any_api_request() {
    use aiperf_eval::capture::run_config::EvalRunConfig;
    use aiperf_eval::execution::task::image::registry::{
        PREPARED_REGISTRY_IMAGES_SCHEMA, PreparedRegistryImageEntry, PreparedRegistryImages,
    };
    use aiperf_eval::model::wire::image::{
        ImagePlatform, REGISTRY_IMAGE_SCHEMA, RegistryImageIdentity,
    };
    use aiperf_eval::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};
    use sha2::{Digest as _, Sha256};

    let cluster = Cluster::new();
    let executable = hanging_provider(&cluster);
    let task = cluster.directory.path().join("task");
    std::fs::create_dir_all(task.join("environment")).unwrap();
    std::fs::create_dir(task.join("tests")).unwrap();
    std::fs::write(
        task.join("task.toml"),
        "[task]\nname = 'credential-proof'\n[environment]\nworkdir = '/workspace'\n",
    )
    .unwrap();
    std::fs::write(task.join("instruction.md"), "Prove credential refusal.").unwrap();
    std::fs::write(task.join("environment/Dockerfile"), "FROM scratch\n").unwrap();
    std::fs::write(task.join("tests/test.sh"), "exit 0\n").unwrap();
    let prepared_path = cluster.directory.path().join("prepared.json");
    let image_config = r#"{"os":"linux","architecture":"amd64","config":{"WorkingDir":"/workspace","User":"0:0"}}"#;
    let config_digest = format!("sha256:{:x}", Sha256::digest(image_config.as_bytes()));
    let manifest_json = json!({"schemaVersion":2,"mediaType":"application/vnd.oci.image.manifest.v1+json",
        "config":{"mediaType":"application/vnd.oci.image.config.v1+json","digest":config_digest,"size":image_config.len()},"layers":[]}).to_string();
    let image = RegistryImageIdentity {
        schema: REGISTRY_IMAGE_SCHEMA.into(),
        repository: "registry.example/credential-proof".into(),
        manifest_digest: format!("sha256:{:x}", Sha256::digest(manifest_json.as_bytes())),
        config_digest,
        platform: ImagePlatform {
            os: "linux".into(),
            architecture: "amd64".into(),
            variant: None,
        },
    };
    let config: EvalRunConfig = serde_json::from_value(json!({
        "schema":"aiperf.eval/2", "dataset":{"kind":"local","path":task},
        "endpoint_profiles":{"model":{"urls":["http://127.0.0.1:1/v1"],"model":"fixture","streaming":true}},
        "agent":{"kind":"native","preset":"aiperf-shell-v1","limits":{"model_calls":1},
            "sampling":{"temperature":0.0,"max_output_tokens":16}},
        "sandbox":{"backend":"kubernetes","verify":"in_place","workdir":"/workspace",
            "kubernetes":{"context":"fixture","namespace":"bench","prepared_images":prepared_path,
                "helper":{"image":image,"binary_sha256":"c".repeat(64)}}}
    })).unwrap();
    config.validate().unwrap();
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task.to_string_lossy()).unwrap())
        .unwrap();
    let bound = aiperf_eval::execution::task::local::bind_program(
        &imported,
        config.sandbox.as_ref().unwrap(),
        vec![],
    )
    .unwrap();
    let manifest = PreparedRegistryImages {
        schema: PREPARED_REGISTRY_IMAGES_SCHEMA.into(),
        entries: vec![PreparedRegistryImageEntry {
            task: bound.manifest.name.clone(),
            source_digest: bound.manifest.source_digest.clone(),
            normalized_package_digest: bound.manifest.normalized_package_digest.clone(),
            image,
            manifest_json,
            config_json: image_config.into(),
            verifier: None,
            authored_step_ordinal: None,
        }],
    };
    std::fs::write(&prepared_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    let config_path = cluster.directory.path().join("eval.yaml");
    std::fs::write(&config_path, serde_yaml::to_string(&config).unwrap()).unwrap();
    let output_path = cluster.directory.path().join("eval-output");
    let mut command = cluster.command(&[
        "eval",
        "run",
        config_path.to_str().unwrap(),
        "-o",
        output_path.to_str().unwrap(),
    ]);
    command.env("AIPERF_K8S_CREDENTIAL_PROVIDER_TIMEOUT_SECONDS", "0.05");
    let output = bounded_output(command);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("execution deadline"), "{stderr}");
    assert!(stderr.contains("0.05 seconds"), "{stderr}");
    assert!(
        stderr.contains("AIPERF_K8S_CREDENTIAL_PROVIDER_TIMEOUT_SECONDS"),
        "{stderr}"
    );
    assert!(stderr.contains(executable.to_str().unwrap()), "{stderr}");
    for bytes in [&output.stdout, &output.stderr] {
        assert!(!String::from_utf8_lossy(bytes).contains("private-provider-"));
    }
    assert!(cluster.requests.lock().unwrap().is_empty());
}

#[cfg(feature = "eval-kubernetes")]
#[test]
fn explicit_eval_preserves_a_provider_setting_refusal_before_execution() {
    let cluster = Cluster::new();
    hanging_provider(&cluster);
    let mut command = cluster.command(&[
        "kube",
        "eval",
        "status",
        "fixture-eval",
        "--kube-context",
        "fixture",
        "-n",
        "bench",
    ]);
    command.env("AIPERF_K8S_CREDENTIAL_PROVIDER_TIMEOUT_SECONDS", "NaN");
    let output = bounded_output(command);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("AIPERF_K8S_CREDENTIAL_PROVIDER_TIMEOUT_SECONDS"),
        "{stderr}"
    );
    assert!(
        stderr.contains("outside its finite supported range"),
        "{stderr}"
    );
    assert!(!stderr.contains("private-provider-"), "{stderr}");
    assert!(!String::from_utf8_lossy(&output.stdout).contains("private-provider-"));
    assert!(cluster.requests.lock().unwrap().is_empty());
}

#[test]
fn noninteractive_read_does_not_wait_or_replay() {
    let cluster = Cluster::new();
    let output = cluster
        .command(&["kube", "list", "-n", "bench"])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert_eq!(cluster.requests.lock().unwrap().len(), 1);
    assert!(!String::from_utf8_lossy(&output.stderr).contains("private-api-auth-detail"));
}

#[test]
fn cancel_target_spellings_reach_the_same_identity_fenced_mutation() {
    for target in [vec!["run"], vec!["--job-id", "run"], vec!["--name", "run"]] {
        let cluster = Cluster::new();
        cluster.configure(json!({"token":"fixture-fresh-token"}), cluster.address);
        let mut args = vec!["kube", "cancel"];
        args.extend(target);
        args.extend(["--kind", "job", "-n", "bench"]);
        let output = cluster
            .command(&args)
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert_ne!(output.status.code(), Some(2), "cancel target must parse");
        assert!(!output.status.success(), "stub refuses the single mutation");
        let requests = cluster.requests.lock().unwrap();
        assert!(
            requests
                .iter()
                .any(|(method, path)| { method == "GET" && path.ends_with("/aiperfjobs/run") }),
            "{requests:?}"
        );
        assert_eq!(
            requests
                .iter()
                .filter(|(method, _)| method == "PATCH")
                .count(),
            1
        );
    }
}

#[test]
fn cancel_positional_and_named_targets_conflict_before_cluster_access() {
    for flag in ["--job-id", "--name"] {
        let cluster = Cluster::new();
        let output = cluster
            .command(&["kube", "cancel", "run", flag, "other", "-n", "bench"])
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2));
        assert!(cluster.requests.lock().unwrap().is_empty());
    }
}

#[test]
fn interactive_mutation_401_is_never_replayed() {
    let cluster = Cluster::new();
    cluster.configure(json!({"token":"fixture-fresh-token"}), cluster.address);
    let mut child = TerminalChild::spawn(cluster.command(&[
        "kube", "cancel", "--job-id", "run", "--kind", "job", "-n", "bench",
    ]));
    let (status, text) = child.finish();
    assert!(!status.success(), "{text}");
    let requests = cluster.requests.lock().unwrap();
    // Target selection and cancellation both observe the same incarnation before
    // the single, non-replayed mutation.
    assert_eq!(
        requests
            .iter()
            .map(|(method, _)| method.as_str())
            .collect::<Vec<_>>(),
        ["GET", "GET", "PATCH"],
        "{requests:?}"
    );
    assert!(!text.contains("AIPerf will keep retrying"));
}

#[test]
fn interactive_recovery_cannot_follow_a_changed_server() {
    let cluster = Cluster::new();
    let foreign = Cluster::new();
    let mut child = TerminalChild::spawn(cluster.command(&["kube", "list", "-n", "bench"]));
    child.wait_text("Kubernetes credentials for the current Kubernetes context are not valid");
    cluster.configure(json!({"token":"fixture-fresh-token"}), foreign.address);
    let (status, text) = child.finish();
    assert!(!status.success(), "{text}");
    assert!(text.contains("authority changed"), "{text}");
    assert!(foreign.requests.lock().unwrap().is_empty());
}

#[test]
fn gcp_provider_can_read_its_controlling_terminal() {
    use std::os::unix::fs::PermissionsExt as _;
    let cluster = Cluster::new();
    let script = cluster.directory.path().join("provider.sh");
    std::fs::write(&script, "#!/bin/sh\nprintf 'gcp-provider-ready\\n' >/dev/tty\nread -r approval </dev/tty\ntest \"$approval\" = approved || exit 1\nprintf '%s' '{\"credential\":{\"access_token\":\"fixture-fresh-token\"}}'\n").unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o700)).unwrap();
    cluster.configure(json!({"auth-provider":{"name":"gcp","config":{"cmd-path":script.to_str().unwrap(), "token-key":"{.credential.access_token}"}}}), cluster.address);
    let mut child = TerminalChild::spawn(cluster.command(&["kube", "list", "-n", "bench"]));
    child.wait_text("gcp-provider-ready");
    child.master.write_all(b"approved\n").unwrap();
    let (status, text) = child.finish();
    assert!(status.success(), "{text}");
    assert!(!cluster.requests.lock().unwrap().is_empty());
}

#[test]
fn owned_provider_can_read_its_controlling_terminal() {
    let cluster = Cluster::new();
    let script = "printf 'provider-ready\\n' >/dev/tty; read -r approval </dev/tty; test \"$approval\" = approved || exit 1; printf '%s' '{\"apiVersion\":\"client.authentication.k8s.io/v1\",\"kind\":\"ExecCredential\",\"status\":{\"token\":\"fixture-fresh-token\"}}'";
    cluster.configure(json!({"exec":{"command":"/bin/sh","args":["-c",script],"apiVersion":"client.authentication.k8s.io/v1","interactiveMode":"Always"}}), cluster.address);
    let mut child = TerminalChild::spawn(cluster.command(&["kube", "list", "-n", "bench"]));
    child.wait_text("provider-ready");
    child.master.write_all(b"approved\n").unwrap();
    let (status, text) = child.finish();
    assert!(status.success(), "{text}");
    assert!(!cluster.requests.lock().unwrap().is_empty());
}

#[test]
fn interactive_device_login_outlives_the_noninteractive_execution_timeout() {
    let cluster = Cluster::new();
    let script = "sleep 1; printf 'device-login-ready\\n' >/dev/tty; read -r approval </dev/tty; test \"$approval\" = approved || exit 1; printf '%s' '{\"apiVersion\":\"client.authentication.k8s.io/v1\",\"kind\":\"ExecCredential\",\"status\":{\"token\":\"fixture-fresh-token\"}}'";
    cluster.configure(json!({"exec":{"command":"/bin/sh","args":["-c",script],"apiVersion":"client.authentication.k8s.io/v1","interactiveMode":"Always"}}), cluster.address);
    let mut command = cluster.command(&["kube", "list", "-n", "bench"]);
    command.env("AIPERF_K8S_CREDENTIAL_PROVIDER_TIMEOUT_SECONDS", "0.05");
    let mut child = TerminalChild::spawn(command);
    child.wait_text("device-login-ready");
    child.master.write_all(b"approved\n").unwrap();
    let (status, text) = child.finish();
    assert!(status.success(), "{text}");
    assert!(!text.contains("execution deadline"), "{text}");
    assert!(!cluster.requests.lock().unwrap().is_empty());
}

#[test]
fn interactive_exec_and_gcp_stderr_challenges_are_visible_before_input() {
    use std::os::unix::fs::PermissionsExt as _;
    for gcp in [false, true] {
        let cluster = Cluster::new();
        let credential = if gcp {
            r#"{"credential":{"access_token":"fixture-fresh-token"}}"#
        } else {
            r#"{"apiVersion":"client.authentication.k8s.io/v1","kind":"ExecCredential","status":{"token":"fixture-fresh-token"}}"#
        };
        let script = cluster.directory.path().join("stderr-provider.sh");
        std::fs::write(&script, format!("#!/bin/sh\nprintf 'stderr-device-code-challenge\\n' >&2\nread -r approval\ntest \"$approval\" = approved || exit 1\nprintf '%s' '{credential}'\n")).unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o700)).unwrap();
        let user = if gcp {
            json!({"auth-provider":{"name":"gcp","config":{"cmd-path":script.to_str().unwrap(),"token-key":"{.credential.access_token}"}}})
        } else {
            json!({"exec":{"command":script.to_str().unwrap(),"apiVersion":"client.authentication.k8s.io/v1","interactiveMode":"Always"}})
        };
        cluster.configure(user, cluster.address);
        let mut child = TerminalChild::spawn(cluster.command(&["kube", "list", "-n", "bench"]));
        child.wait_text("stderr-device-code-challenge");
        assert!(
            cluster.requests.lock().unwrap().is_empty(),
            "prompt must appear before API access/input"
        );
        child.master.write_all(b"approved\n").unwrap();
        let (status, text) = child.finish();
        assert!(status.success(), "{text}");
        assert!(
            !text.contains("fixture-fresh-token"),
            "credential stdout leaked: {text}"
        );
        assert!(!cluster.requests.lock().unwrap().is_empty());
    }
}

#[test]
fn an_interactive_provider_outlives_the_unattended_deadline() {
    // A device-code or MFA login legitimately waits for the operator, so the
    // unattended deadline must not apply: a three-second login under a
    // one-second deadline still has to succeed.
    let cluster = Cluster::new();
    let credential = r#"{"apiVersion":"client.authentication.k8s.io/v1","kind":"ExecCredential","status":{"token":"fixture-fresh-token"}}"#;
    let script = format!("sleep 3; printf '%s' '{credential}'");
    cluster.configure(
        json!({"exec":{"command":"/bin/sh","args":["-c",script],"apiVersion":"client.authentication.k8s.io/v1","interactiveMode":"Always"}}),
        cluster.address,
    );
    let mut command = cluster.command(&["kube", "list", "-n", "bench"]);
    command.env("AIPERF_K8S_CREDENTIAL_PROVIDER_TIMEOUT_SECONDS", "1");
    let mut child = TerminalChild::spawn(command);
    let (status, text) = child.finish();
    assert!(status.success(), "{text}");
    assert!(!cluster.requests.lock().unwrap().is_empty());
}

#[test]
fn a_silent_unattended_provider_is_reaped_at_its_deadline() {
    // Real-clock companion to the paused-clock deadline test: the provider has
    // to be killed and actually disappear, not merely reported as timed out.
    let cluster = Cluster::new();
    let pid_file = cluster.directory.path().join("provider.pid");
    let script = format!("printf '%s' $$ >'{}'; exec sleep 3600", pid_file.display());
    cluster.configure(
        json!({"exec":{"command":"/bin/sh","args":["-c",script],"apiVersion":"client.authentication.k8s.io/v1","interactiveMode":"Never"}}),
        cluster.address,
    );
    let mut command = cluster.command(&["kube", "list", "-n", "bench"]);
    command.env("AIPERF_K8S_CREDENTIAL_PROVIDER_TIMEOUT_SECONDS", "1");
    let mut child = TerminalChild::spawn(command);
    let started = std::time::Instant::now();
    let provider: i32 = loop {
        if let Ok(text) = std::fs::read_to_string(&pid_file)
            && let Ok(pid) = text.trim().parse()
        {
            break pid;
        }
        assert!(
            started.elapsed() < std::time::Duration::from_secs(10),
            "provider never published its pid (AIPerf may already have exited)"
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    };
    // The provider is observed gone by the time AIPerf exits. That does not
    // separate the deadline kill from teardown (AIPerf exits milliseconds after
    // the reap, so no sampling order can), but it does fail if no deadline is
    // armed at all, and the run's own failure text names the deadline.
    let deadline = started + std::time::Duration::from_secs(10);
    let mut reaped_before_exit = false;
    loop {
        // Probe the provider before the exit status: on an idle machine the
        // reap and AIPerf's unwind can land in the same sampling tick, and
        // checking the exit first would misreport that as teardown.
        // SAFETY: signal 0 only probes for the process.
        if unsafe { libc::kill(provider, 0) } != 0 {
            reaped_before_exit = true;
            break;
        }
        if child.child.try_wait().unwrap().is_some() {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "provider survived its execution deadline"
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(
        reaped_before_exit,
        "provider was still alive when AIPerf exited, so no deadline reaped it"
    );
    let (status, text) = child.finish();
    assert!(!status.success(), "{text}");
    assert!(text.contains("execution deadline"), "{text}");
}

#[test]
fn interactive_provider_stderr_remains_bounded_and_cancellable() {
    let cluster = Cluster::new();
    let script = "head -c 1048577 /dev/zero >&2; sleep 60";
    cluster.configure(json!({"exec":{"command":"/bin/sh","args":["-c",script],"apiVersion":"client.authentication.k8s.io/v1","interactiveMode":"Always"}}), cluster.address);
    let mut child = TerminalChild::spawn(cluster.command(&["kube", "list", "-n", "bench"]));
    let (status, text) = child.finish();
    assert!(!status.success());
    assert!(
        text.contains(
            "Kubernetes credential provider failed or was cancelled; credential output was withheld"
        ),
        "missing redacted public provider failure"
    );
    assert!(cluster.requests.lock().unwrap().is_empty());
}

#[test]
fn ctrl_c_reaps_an_interactive_provider_that_ignores_sigint() {
    let cluster = Cluster::new();
    let pid = cluster.directory.path().join("provider.pid");
    let script = format!(
        "trap '' INT; printf '%s' $$ >'{}'; printf 'provider-waiting\\n' >/dev/tty; exec sleep 60",
        pid.display()
    );
    cluster.configure(json!({"exec":{"command":"/bin/sh","args":["-c",script],"apiVersion":"client.authentication.k8s.io/v1","interactiveMode":"Always"}}), cluster.address);
    let mut child = TerminalChild::spawn(cluster.command(&["kube", "list", "-n", "bench"]));
    child.wait_text("provider-waiting");
    let provider: i32 = std::fs::read_to_string(pid).unwrap().parse().unwrap();
    // The caller, not the provider's foreground group, owns cancellation.
    assert_eq!(
        unsafe { libc::kill(child.child.id() as i32, libc::SIGINT) },
        0
    );
    let (status, text) = child.finish();
    assert!(!status.success(), "{text}");
    assert_eq!(
        unsafe { libc::kill(provider, 0) },
        -1,
        "provider survived cancellation"
    );
    assert_eq!(
        std::io::Error::last_os_error().raw_os_error(),
        Some(libc::ESRCH)
    );
    assert!(cluster.requests.lock().unwrap().is_empty());
}
