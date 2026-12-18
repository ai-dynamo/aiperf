// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Trusted operator Git configuration and invocation-private HTTP credential custody.

use std::{
    ffi::{OsStr, OsString},
    io::{Read, Write},
    os::{
        fd::AsRawFd,
        unix::{ffi::OsStringExt, process::CommandExt},
    },
    process::{Child, Command, Output, Stdio},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread::{self, sleep},
    time::{Duration, Instant},
};

#[cfg(any(test, feature = "test-util"))]
#[path = "git_auth/probes.rs"]
mod probes;

use crate::model::wire::import::source_transport::HarborGitTransport;
use anyhow::Context as _;

/// Lazily prepares transport authority only when an explicit source fetch is needed.
pub struct GitFetch<'a> {
    url: &'a str,
    inline: Option<&'a HarborGitTransport>,
    prepared: Option<PreparedTransport>,
}

impl<'a> GitFetch<'a> {
    pub fn new(url: &'a str, inline: Option<&'a HarborGitTransport>) -> Self {
        Self {
            url,
            inline,
            prepared: None,
        }
    }

    pub fn prepare(&mut self, deadline: Instant) -> anyhow::Result<&PreparedTransport> {
        let is_cached = self.prepared.is_some();
        if !is_cached {
            self.prepared = Some(PreparedTransport::prepare(self.url, self.inline, deadline)?);
        }
        let prepared = self
            .prepared
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Git transport authority is unavailable"))?;
        if let Some(credentials) = &prepared.credentials {
            if is_cached {
                credentials.refresh(deadline)?;
            } else {
                credentials.ensure_open()?;
            }
        }
        Ok(prepared)
    }
}

pub struct PreparedTransport {
    url: String,
    operator: OperatorConfig,
    credentials: Option<PrivateCredentials>,
}

impl PreparedTransport {
    fn prepare(
        url: &str,
        inline: Option<&HarborGitTransport>,
        deadline: Instant,
    ) -> anyhow::Result<Self> {
        let operator = OperatorConfig::capture(url, deadline)?;
        #[cfg(any(test, feature = "test-util"))]
        if url.starts_with("file:///") {
            return Ok(Self {
                url: url.to_owned(),
                operator,
                credentials: None,
            });
        }
        let source = inline
            .cloned()
            .map(Ok)
            .unwrap_or_else(|| HarborGitTransport::parse(url))?;
        if source.public_url() != url {
            anyhow::bail!("Git credential authority does not match the locked source");
        }
        let resolved = source.rewrite(&operator.rewrites())?;
        let credentials = resolved
            .has_credentials()
            .then(|| PrivateCredentials::prepare(&resolved, &operator, deadline))
            .transpose()?;
        Ok(Self {
            url: resolved.public_url().to_owned(),
            operator,
            credentials,
        })
    }

    pub fn url(&self) -> &str {
        &self.url
    }

    pub fn apply(&self, command: &mut Command) {
        let mut config = self.operator.fetch_values(self.credentials.is_some());
        if let Some(credentials) = &self.credentials {
            config.extend([
                ("credential.helper".to_owned(), OsString::new()),
                ("credential.helper".to_owned(), credentials.helper().into()),
                ("credential.useHttpPath".to_owned(), "true".into()),
            ]);
        }
        self.operator.apply_environment(command);
        if self.credentials.is_some() {
            // Explicit inline credentials cannot downgrade to another ambient identity.
            command
                .env("GIT_TERMINAL_PROMPT", "0")
                .env("GIT_ASKPASS", "");
        }
        apply_config(command, &config);
    }
}

pub struct OperatorConfig {
    values: Vec<(String, OsString)>,
    conversion: Vec<(String, OsString)>,
    environment: Vec<(OsString, OsString)>,
}

/// Operator-owned conversion definitions, never a fetch or credential capability.
/// Values may contain private executable arguments and are not diagnostics or wire data.
pub struct ConversionConfig {
    pub(crate) values: Vec<(String, OsString)>,
    pub(crate) attribute_files: Vec<std::path::PathBuf>,
    pub(crate) lfs_environment: Vec<(OsString, OsString)>,
}

impl ConversionConfig {
    pub fn capture(url: &str, deadline: Instant) -> anyhow::Result<Self> {
        let operator = OperatorConfig::capture(url, deadline)?;
        let mut attribute_files = Vec::new();
        for variable in ["GIT_ATTR_SYSTEM", "GIT_ATTR_GLOBAL"] {
            if variable == "GIT_ATTR_SYSTEM" && std::env::var_os("GIT_ATTR_NOSYSTEM").is_some() {
                continue;
            }
            let mut command = Command::new("git");
            command.args(["var", variable]);
            // Git emits its usage prefix through gettext (`usage.c`:
            // `vreportf(_("usage: "), ...)`), so a translated locale would
            // change the diagnostic this check matches on. Pin the C locale on
            // this dedicated probe so the signature is stable regardless of the
            // host's LANG/LC_ALL, and so a real old Git is not misread as a
            // failure purely because the operator runs a non-English locale.
            command.env("LC_ALL", "C").env("LANG", "C");
            bind_operator_origin(&mut command, url)?;
            let output = private_output(&mut command, None, deadline, None)?;
            if !output.status.success() {
                // `git var` answers a fixed variable set; GIT_ATTR_SYSTEM and
                // GIT_ATTR_GLOBAL joined it in Git 2.42. A build that does not
                // know the variable sends it through `usage()`, which exits
                // 129. The exit code alone is not the discriminator: any other
                // failure that happens to exit 129 — including a genuine
                // `fatal:` — must still fail closed, so the usage diagnostic
                // is required as well. Both halves are needed; accepting the
                // code by itself would silently drop operator attribute files
                // on a real failure.
                let unsupported = output.status.code() == Some(129)
                    && String::from_utf8_lossy(&output.stderr).contains("usage: git var");
                anyhow::ensure!(unsupported, "cannot resolve operator attribute source");
                tracing::warn!(
                    variable,
                    "Git predates attribute source resolution; operator attribute file not retained"
                );
                continue;
            }
            let path = output.stdout.strip_suffix(b"\n").unwrap_or(&output.stdout);
            if !path.is_empty() {
                attribute_files.push(std::path::PathBuf::from(OsString::from_vec(path.to_vec())));
            }
        }
        let mut values = operator.conversion;
        values.retain(|(key, _)| !key.eq_ignore_ascii_case("core.attributesfile"));
        let lfs_environment = ["GIT_LFS_SKIP_SMUDGE", "GIT_LFS_SKIP_DOWNLOAD_ERRORS"]
            .into_iter()
            .filter_map(|key| std::env::var_os(key).map(|value| (key.into(), value)))
            .collect();
        Ok(Self {
            values,
            attribute_files,
            lfs_environment,
        })
    }

    pub(crate) fn apply(&self, command: &mut Command) {
        apply_config(command, &self.values);
        for (key, value) in &self.lfs_environment {
            command.env(key, value);
        }
    }

    fn lfs_filter_value(&self, property: &str) -> Option<&std::ffi::OsStr> {
        self.values.iter().rev().find_map(|(key, value)| {
            let (section, rest) = key.split_once('.')?;
            let (subsection, name) = rest.rsplit_once('.')?;
            (section.eq_ignore_ascii_case("filter")
                && subsection == "lfs"
                && name.eq_ignore_ascii_case(property))
            .then_some(value.as_os_str())
        })
    }

    pub fn known_lfs(&self) -> bool {
        let command = |suffix: &str| {
            self.lfs_filter_value(suffix)
                .map(|value| value.to_string_lossy())
        };
        // Git distinguishes an absent process driver from a configured empty one.
        let process = command("process");
        let smudge = command("smudge");
        process
            .as_deref()
            .or(smudge.as_deref())
            .is_some_and(|value| {
                let first = value
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .trim_matches(['\'', '"']);
                (std::path::Path::new(first)
                    .file_name()
                    .is_some_and(|name| name == "git-lfs")
                    || value.starts_with("git lfs "))
                    && !value.split_whitespace().any(|part| part == "--skip")
            })
            && !self.lfs_environment.iter().any(|(key, value)| {
                key == "GIT_LFS_SKIP_SMUDGE"
                    && !matches!(
                        value.to_string_lossy().to_ascii_lowercase().as_str(),
                        "" | "0" | "false" | "no" | "off"
                    )
            })
    }

    pub(crate) fn has_lfs_clean(&self) -> bool {
        self.lfs_filter_value("clean")
            .is_some_and(|value| !value.is_empty())
    }

    pub(crate) fn lfs_required(&self) -> anyhow::Result<bool> {
        let Some(value) = self.lfs_filter_value("required") else {
            return Ok(false);
        };
        let value = value.to_string_lossy().to_ascii_lowercase();
        match value.as_str() {
            "true" | "yes" | "on" => Ok(true),
            "" | "false" | "no" | "off" => Ok(false),
            value => value
                .parse::<i64>()
                .map(|value| value != 0)
                .map_err(|_| anyhow::anyhow!("invalid operator filter requirement")),
        }
    }

    pub(crate) fn disable_lfs(&mut self) {
        self.values.extend([
            ("filter.lfs.process".into(), "".into()),
            ("filter.lfs.smudge".into(), "".into()),
            ("filter.lfs.required".into(), "false".into()),
        ]);
    }
}

/// Credentials obtained for this exact endpoint, never by reusing Git-source custody.
pub(crate) struct EndpointCredentials {
    pub(crate) username: String,
    pub(crate) password: String,
}

pub(crate) fn endpoint_credentials(
    url: &str,
    deadline: Instant,
) -> anyhow::Result<EndpointCredentials> {
    let endpoint = url::Url::parse(url)
        .map_err(|_| anyhow::anyhow!("invalid LFS endpoint credential target"))?;
    let loopback = aiperf_core::fsio::net::is_loopback_url(&endpoint);
    anyhow::ensure!(
        (endpoint.scheme() == "https" || endpoint.scheme() == "http" && loopback)
            && endpoint.host().is_some()
            && endpoint.username().is_empty()
            && endpoint.password().is_none()
            && endpoint.fragment().is_none()
            && !url
                .bytes()
                .any(|byte| matches!(byte, b'\0' | b'\r' | b'\n')),
        "LFS endpoint credentials require an independent exact HTTP target"
    );
    let operator = OperatorConfig::capture(url, deadline)?;
    let mut scope_command = isolated_git();
    scope_command.args([
        "-c",
        "credential.helper=",
        "-c",
        "credential.useHttpPath=true",
        "credential",
        "fill",
    ]);
    let scope_input = format!("url={url}\nusername=aiperf-scope\npassword=aiperf-scope\n\n");
    let scope = private_output(
        &mut scope_command,
        Some(scope_input.as_bytes()),
        deadline,
        None,
    )?;
    if !scope.status.success() {
        anyhow::bail!("cannot establish LFS endpoint credential scope");
    }
    let mut command = isolated_git();
    command.args(["credential", "fill"]);
    operator.apply_environment(&mut command);
    for (key, _) in std::env::vars_os() {
        let name = key.to_string_lossy();
        if name.starts_with("HARBOR_") || name.starts_with("AIPERF_HUB_") {
            command.env_remove(key);
        }
    }
    let mut values = operator.fetch_values(false);
    values.retain(|(key, _)| {
        let key = key.to_ascii_lowercase();
        (key.starts_with("credential.") && !key.ends_with(".usehttppath")) || key == "core.askpass"
    });
    values.push(("credential.useHttpPath".into(), "true".into()));
    apply_config(&mut command, &values);
    let input = format!("url={url}\n\n");
    let output = private_output(&mut command, Some(input.as_bytes()), deadline, None)?;
    if !output.status.success() {
        anyhow::bail!("operator LFS endpoint authentication failed");
    }
    let completed = completed_request(url, input.as_bytes(), &scope.stdout, &output.stdout)?;
    let fields = credential_fields(&completed)?;
    let text = |key: &[u8]| -> anyhow::Result<String> {
        let bytes = fields
            .get(key)
            .context("incomplete LFS endpoint credential response")?;
        Ok(std::str::from_utf8(bytes)
            .map_err(|_| anyhow::anyhow!("LFS HTTP credentials must be UTF-8"))?
            .to_owned())
    };
    Ok(EndpointCredentials {
        username: text(b"username")?,
        password: text(b"password")?,
    })
}

fn bind_operator_origin(command: &mut Command, url: &str) -> anyhow::Result<()> {
    // Append to, rather than replace, explicit operator command-scope values.
    // Action URLs can carry private query tokens; never put the origin in argv.
    let count = match std::env::var("GIT_CONFIG_COUNT") {
        Ok(value) => value
            .parse::<usize>()
            .map_err(|_| anyhow::anyhow!("invalid operator Git configuration count"))?,
        Err(std::env::VarError::NotPresent) => 0,
        Err(_) => anyhow::bail!("invalid operator Git configuration count"),
    };
    command
        .env(
            "GIT_CONFIG_COUNT",
            count
                .checked_add(1)
                .context("operator Git configuration count overflow")?
                .to_string(),
        )
        .env(format!("GIT_CONFIG_KEY_{count}"), "remote.origin.url")
        .env(format!("GIT_CONFIG_VALUE_{count}"), url);
    Ok(())
}

impl OperatorConfig {
    fn capture(url: &str, deadline: Instant) -> anyhow::Result<Self> {
        let mut command = Command::new("git");
        // This public origin is caller-owned transport identity, not authored
        // local configuration. Bind it before Git evaluates operator includeIf.
        command.args(["config", "--null", "--list", "--show-scope", "--includes"]);
        bind_operator_origin(&mut command, url)?;
        // private_output supplies a fresh explicit repository and empty cwd, so
        // only operator-selected system/global/command values enter this capture.
        for (key, _) in std::env::vars_os() {
            let name = key.to_string_lossy();
            if name.starts_with("GIT_") && !name.starts_with("GIT_CONFIG") {
                command.env_remove(key);
            }
        }
        let output = private_output(&mut command, None, deadline, None)?;
        if !output.status.success() {
            anyhow::bail!("cannot read trusted operator Git configuration");
        }
        let records = output
            .stdout
            .split(|byte| *byte == 0)
            .filter(|record| !record.is_empty())
            .collect::<Vec<_>>();
        if records.len() % 2 != 0 {
            anyhow::bail!("invalid trusted Git configuration response");
        }
        let mut values = Vec::new();
        let mut conversion = Vec::new();
        for pair in records.as_chunks::<2>().0 {
            if !matches!(pair[0], b"system" | b"global" | b"command") {
                continue;
            }
            let separator = pair[1].iter().position(|byte| *byte == b'\n');
            let key_bytes = &pair[1][..separator.unwrap_or(pair[1].len())];
            let prefix = key_bytes.to_ascii_lowercase();
            let is_conversion = prefix.starts_with(b"filter.")
                || prefix.starts_with(b"lfs.")
                || matches!(
                    prefix.as_slice(),
                    b"core.autocrlf"
                        | b"core.eol"
                        | b"core.attributesfile"
                        | b"core.checkroundtripencoding"
                        | b"core.bigfilethreshold"
                        | b"remote.origin.lfsurl"
                );
            if !is_conversion
                && !prefix.starts_with(b"http.")
                && !prefix.starts_with(b"credential.")
                && !prefix.starts_with(b"url.")
                && !matches!(
                    prefix.as_slice(),
                    b"core.askpass" | b"core.sshcommand" | b"core.gitproxy" | b"ssh.variant"
                )
            {
                continue;
            }
            let key = std::str::from_utf8(key_bytes).map_err(|_| {
                anyhow::anyhow!("trusted Git transport configuration keys must be UTF-8")
            })?;
            let value = separator.map_or_else(
                || OsString::from("true"),
                |at| OsString::from_vec(pair[1][at + 1..].to_vec()),
            );
            if is_conversion {
                conversion.push((key.to_owned(), value));
            } else {
                values.push((key.to_owned(), value));
            }
        }
        let environment = std::env::vars_os()
            .filter(|(key, _)| {
                let key = key.to_string_lossy();
                matches!(
                    key.as_ref(),
                    "GIT_ASKPASS"
                        | "GIT_SSH"
                        | "GIT_SSH_COMMAND"
                        | "GIT_SSH_VARIANT"
                        | "GIT_TERMINAL_PROMPT"
                        | "GIT_PROXY_COMMAND"
                        | "SSH_ASKPASS"
                        | "SSH_ASKPASS_REQUIRE"
                ) || key.starts_with("GIT_SSL_")
                    || key.starts_with("GIT_HTTP_")
            })
            .collect();
        Ok(Self {
            values,
            conversion,
            environment,
        })
    }

    fn rewrites(&self) -> Vec<(String, String)> {
        self.values
            .iter()
            .filter_map(|(key, value)| {
                let lower = key.to_ascii_lowercase();
                if !lower.starts_with("url.") || !lower.ends_with(".insteadof") {
                    return None;
                }
                // A non-UTF-8 prefix cannot match an authored UTF-8 source URL.
                Some((
                    key[4..key.len() - ".insteadof".len()].to_owned(),
                    value.to_str()?.to_owned(),
                ))
            })
            .collect()
    }

    fn fetch_values(&self, inline: bool) -> Vec<(String, OsString)> {
        self.values
            .iter()
            .filter(|(key, _)| {
                let key = key.to_ascii_lowercase();
                // insteadOf was consumed once before binding credentials to the actual
                // network target. Forwarding it again would apply a second rewrite.
                !key.starts_with("url.") && !(inline && key.starts_with("credential."))
            })
            .cloned()
            .collect()
    }

    fn apply_environment(&self, command: &mut Command) {
        for name in ["GIT_ASKPASS", "GIT_TERMINAL_PROMPT", "SSH_ASKPASS"] {
            command.env_remove(name);
        }
        for (key, value) in &self.environment {
            command.env(key, value);
        }
    }
}

pub fn apply_config<V: AsRef<OsStr>>(command: &mut Command, values: &[(String, V)]) {
    command.env("GIT_CONFIG_COUNT", values.len().to_string());
    for (index, (key, value)) in values.iter().enumerate() {
        command
            .env(format!("GIT_CONFIG_KEY_{index}"), key)
            .env(format!("GIT_CONFIG_VALUE_{index}"), value.as_ref());
    }
}

pub struct PrivateCredentials {
    directory: tempfile::TempDir,
    helper: String,
    request: Arc<[u8]>,
    failed: Arc<AtomicBool>,
    keepalive: Option<CredentialKeepalive>,
    daemon: Option<PrivateCredentialDaemon>,
}

struct PrivateCredentialDaemon {
    _child: PrivateChild,
    _context: tempfile::TempDir,
    _directory: std::fs::File,
}

impl PrivateCredentialDaemon {
    fn start(socket: &std::path::Path, deadline: Instant) -> anyhow::Result<Self> {
        if Instant::now() >= deadline {
            anyhow::bail!("private Git credential daemon exceeded its deadline");
        }
        let mut command = isolated_git();
        command.arg("credential-cache--daemon").arg(socket);
        let (context, directory) = private_git_context(&mut command)?;
        command
            .process_group(0)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut child = PrivateChild(
            command
                .spawn()
                .map_err(|_| anyhow::anyhow!("cannot start private Git credential daemon"))?,
        );
        let mut stdout =
            child.0.stdout.take().ok_or_else(|| {
                anyhow::anyhow!("missing private Git credential daemon handshake")
            })?;
        nonblocking(&stdout)?;
        let mut ready = [0_u8; 3];
        let mut offset = 0;
        loop {
            if Instant::now() >= deadline {
                anyhow::bail!("private Git credential daemon exceeded its deadline");
            }
            match stdout.read(&mut ready[offset..]) {
                Ok(0) => anyhow::bail!("private Git credential daemon did not become ready"),
                Ok(count) => offset += count,
                Err(error)
                    if matches!(
                        error.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
                    ) => {}
                Err(_) => anyhow::bail!("cannot read private Git credential daemon handshake"),
            }
            if offset == ready.len() {
                if ready != *b"ok\n" {
                    anyhow::bail!("invalid private Git credential daemon handshake");
                }
                return Ok(Self {
                    _child: child,
                    _context: context,
                    _directory: directory,
                });
            }
            if child.0.try_wait()?.is_some() {
                anyhow::bail!("private Git credential daemon exited before readiness");
            }
            sleep(Duration::from_millis(5));
        }
    }
}

struct CredentialKeepalive {
    control: mpsc::Sender<CredentialRefresh>,
    stopping: Arc<AtomicBool>,
    worker: thread::JoinHandle<()>,
}

enum CredentialRefresh {
    Stop,
    #[cfg(any(test, feature = "test-util"))]
    Now(mpsc::Sender<bool>, Option<Instant>),
}

struct CloseCredentialWorker(Arc<AtomicBool>);

impl Drop for CloseCredentialWorker {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

impl PrivateCredentials {
    pub fn helper(&self) -> String {
        self.helper.clone()
    }

    pub fn prepare(
        source: &HarborGitTransport,
        operator: &OperatorConfig,
        deadline: Instant,
    ) -> anyhow::Result<Self> {
        use std::os::unix::fs::PermissionsExt;
        let directory = tempfile::Builder::new()
            .permissions(std::fs::Permissions::from_mode(0o700))
            .tempdir()?;
        let socket = directory.path().join("socket");
        // This fixed helper contains only a quoted private socket path, never a secret.
        let path = socket
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("private Git credential path must be UTF-8"))?
            .replace('\'', "'\\''");
        let mut credentials = Self {
            directory,
            helper: format!("cache --timeout=600 --socket='{path}'"),
            request: Arc::from(Vec::<u8>::new()),
            failed: Arc::new(AtomicBool::new(false)),
            keepalive: None,
            daemon: None,
        };
        let mut request = Vec::new();
        source.write_credential_request(&mut request)?;
        if !source.has_complete_credentials() {
            // Reuse Git's credential URL parser (including encoded/trailing path
            // semantics) instead of inventing a second scope normalization engine.
            // Complete dummy credentials prevent any helper or prompt in this probe.
            let mut scope_command = isolated_git();
            scope_command.args([
                "-c",
                "credential.helper=",
                "-c",
                "credential.useHttpPath=true",
                "credential",
                "fill",
            ]);
            let scope_input = format!(
                "url={}\nusername=aiperf-scope\npassword=aiperf-scope\n\n",
                source.public_url()
            );
            let scope = private_output(
                &mut scope_command,
                Some(scope_input.as_bytes()),
                deadline,
                None,
            )?;
            if !scope.status.success() {
                anyhow::bail!("cannot establish exact Git credential scope");
            }
            let mut command = isolated_git();
            command.args(["credential", "fill"]);
            operator.apply_environment(&mut command);
            let mut config = operator.fetch_values(false);
            config.retain(|(key, _)| !key.to_ascii_lowercase().ends_with(".usehttppath"));
            config.push(("credential.useHttpPath".to_owned(), "true".into()));
            apply_config(&mut command, &config);
            let output = private_output(&mut command, Some(&request), deadline, None)?;
            if !output.status.success() {
                anyhow::bail!(
                    "operator Git credentials could not complete explicit HTTP authentication"
                );
            }
            request =
                completed_request(source.public_url(), &request, &scope.stdout, &output.stdout)?;
        }
        // Retain only the completed, authority-checked request. Refresh never
        // repeats ambient fill or approves into an operator's persistent helper.
        credentials.request = Arc::from(request);
        // A lazily spawned cache daemon inherits approve's process group and is
        // killed by command cleanup. Own it separately before storing any secret.
        credentials.daemon = Some(PrivateCredentialDaemon::start(&socket, deadline)?);
        credentials.refresh(deadline)?;
        credentials.start_keepalive(deadline)?;
        Ok(credentials)
    }

    fn ensure_open(&self) -> anyhow::Result<()> {
        if self.failed.load(Ordering::Acquire) {
            anyhow::bail!("private Git credential custody is closed after refresh failure");
        }
        Ok(())
    }

    pub fn refresh(&self, deadline: Instant) -> anyhow::Result<()> {
        self.ensure_open()?;
        if approve_private(&self.helper, &self.request, deadline, None).is_err() {
            self.failed.store(true, Ordering::Release);
            anyhow::bail!("cannot refresh private Git credential custody");
        }
        self.ensure_open()
    }

    fn start_keepalive(&mut self, deadline: Instant) -> anyhow::Result<()> {
        // The captured acquisition deadline bounds this owner's entire lifetime;
        // refresh cannot extend it. Acquisition must refuse completion after it.
        let (control, receive) = mpsc::channel();
        let helper = self.helper.clone();
        let request = Arc::clone(&self.request);
        let failed = Arc::clone(&self.failed);
        let stopping = Arc::new(AtomicBool::new(false));
        let worker_stopping = Arc::clone(&stopping);
        let worker = thread::Builder::new()
            .name("eval-git-credentials".to_owned())
            .spawn(move || {
                // Every worker exit, including ordinary stop or panic, seals authority closed.
                let _closed = CloseCredentialWorker(Arc::clone(&failed));
                loop {
                    // The eviction TTL bounds crash residue, not a live benchmark.
                    // Stop wakes this wait immediately, including during ordinary Drop.
                    let (acknowledge, forced_deadline): (
                        Option<mpsc::Sender<bool>>,
                        Option<Instant>,
                    ) = match receive.recv_timeout(Duration::from_secs(300)) {
                        Ok(CredentialRefresh::Stop) | Err(mpsc::RecvTimeoutError::Disconnected) => {
                            break;
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => (None, None),
                        #[cfg(any(test, feature = "test-util"))]
                        Ok(CredentialRefresh::Now(acknowledge, deadline)) => {
                            (Some(acknowledge), deadline)
                        }
                    };
                    let success = !failed.load(Ordering::Acquire)
                        && approve_private(
                            &helper,
                            &request,
                            forced_deadline.unwrap_or(deadline),
                            Some(&worker_stopping),
                        )
                        .is_ok();
                    if !success {
                        failed.store(true, Ordering::Release);
                    }
                    if let Some(acknowledge) = acknowledge {
                        let _ = acknowledge.send(success);
                    }
                    if !success {
                        break;
                    }
                }
            })
            .map_err(|_| anyhow::anyhow!("cannot start private Git credential custody worker"))?;
        self.keepalive = Some(CredentialKeepalive {
            control,
            stopping,
            worker,
        });
        Ok(())
    }
}

pub fn approve_private(
    helper: &str,
    request: &[u8],
    deadline: Instant,
    stopping: Option<&AtomicBool>,
) -> anyhow::Result<()> {
    let config = [
        ("credential.helper".to_owned(), "".to_owned()),
        ("credential.helper".to_owned(), helper.to_owned()),
        ("credential.useHttpPath".to_owned(), "true".to_owned()),
    ];
    let mut command = isolated_git();
    command.args(["credential", "approve"]);
    apply_config(&mut command, &config);
    if !private_output(&mut command, Some(request), deadline, stopping)?
        .status
        .success()
    {
        anyhow::bail!("private Git credential approval failed");
    }
    // Git's approve command can succeed even when a store helper failed. Probe
    // the private helper without a password and verify the exact retained identity.
    let expected = credential_fields(request)?;
    let mut probe = Vec::new();
    for key in [b"url".as_slice(), b"username".as_slice()] {
        let value = expected
            .get(key)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("incomplete private Git credential request"))?;
        probe.extend_from_slice(key);
        probe.push(b'=');
        probe.extend_from_slice(value);
        probe.push(b'\n');
    }
    probe.push(b'\n');
    let mut command = isolated_git();
    command.args(["credential", "fill"]);
    apply_config(&mut command, &config);
    let output = private_output(&mut command, Some(&probe), deadline, stopping)?;
    if !output.status.success() {
        anyhow::bail!("private Git credential refresh was not retained");
    }
    let observed = credential_fields(&output.stdout)?;
    for key in [b"username".as_slice(), b"password".as_slice()] {
        if !expected.contains_key(key) || expected.get(key) != observed.get(key) {
            anyhow::bail!("private Git credential refresh changed retained identity");
        }
    }
    Ok(())
}

impl Drop for PrivateCredentials {
    fn drop(&mut self) {
        if let Some(keepalive) = self.keepalive.take() {
            keepalive.stopping.store(true, Ordering::Release);
            let _ = keepalive.control.send(CredentialRefresh::Stop);
            let _ = keepalive.worker.join();
        }
        let mut command = isolated_git();
        command
            .arg("credential-cache")
            .arg("--socket")
            .arg(self.directory.path().join("socket"))
            .arg("exit");
        let _ = private_output(
            &mut command,
            None,
            Instant::now() + Duration::from_secs(2),
            None,
        );
        // Reap the separately owned process before releasing its context/socket directory.
        drop(self.daemon.take());
    }
}

pub fn credential_fields(bytes: &[u8]) -> anyhow::Result<std::collections::BTreeMap<&[u8], &[u8]>> {
    let mut fields = std::collections::BTreeMap::new();
    for line in bytes
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
    {
        let at = line
            .iter()
            .position(|byte| *byte == b'=')
            .ok_or_else(|| anyhow::anyhow!("invalid Git credential response"))?;
        let (key, value) = (&line[..at], &line[at + 1..]);
        if !matches!(
            key,
            b"url" | b"protocol" | b"host" | b"path" | b"username" | b"password"
        ) {
            continue;
        }
        if value.iter().any(|byte| matches!(*byte, b'\0' | b'\r'))
            || fields.insert(key, value).is_some()
        {
            anyhow::bail!("ambiguous Git credential response");
        }
    }
    Ok(fields)
}

fn completed_request(
    url: &str,
    original: &[u8],
    expected: &[u8],
    completed: &[u8],
) -> anyhow::Result<Vec<u8>> {
    let original = credential_fields(original)?;
    let expected = credential_fields(expected)?;
    let fields = credential_fields(completed)?;
    let get = |key: &[u8]| {
        fields
            .get(key)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("incomplete Git credential response"))
    };
    for key in [b"protocol".as_slice(), b"host".as_slice()] {
        let scope = expected
            .get(key)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("incomplete trusted Git credential scope"))?;
        if get(key)? != scope {
            anyhow::bail!("operator credential response changed explicit source authority or path");
        }
    }
    // Git omits path for a root URL. An absent or empty path denotes only that
    // root scope; neither may satisfy or replace any nonempty expected path.
    if fields.get(b"path".as_slice()).copied().unwrap_or_default()
        != expected
            .get(b"path".as_slice())
            .copied()
            .unwrap_or_default()
    {
        anyhow::bail!("operator credential response changed explicit source authority or path");
    }
    if original
        .get(b"username".as_slice())
        .is_some_and(|username| *username != get(b"username").unwrap_or_default())
    {
        anyhow::bail!("operator credential response changed explicit source authority or identity");
    }
    let mut request = format!("url={url}\nusername=").into_bytes();
    request.extend_from_slice(get(b"username")?);
    request.extend_from_slice(b"\npassword=");
    request.extend_from_slice(get(b"password")?);
    request.extend_from_slice(b"\n\n");
    Ok(request)
}

pub fn isolated_git() -> Command {
    let mut command = Command::new("git");
    super::isolate_git(&mut command);
    command
}

struct PrivateChild(Child);

impl Drop for PrivateChild {
    fn drop(&mut self) {
        // SAFETY: each child starts in its own process group; no shared process is signalled.
        unsafe {
            libc::kill(-(self.0.id() as i32), libc::SIGKILL);
        }
        let _ = self.0.wait();
    }
}

fn nonblocking(file: &impl AsRawFd) -> std::io::Result<()> {
    // SAFETY: the live pipe descriptor is borrowed and its flags are not ownership.
    let flags = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFL) };
    if flags < 0
        || unsafe { libc::fcntl(file.as_raw_fd(), libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0
    {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

fn read_pipe(reader: &mut impl Read, output: &mut Vec<u8>) -> std::io::Result<(bool, bool)> {
    let mut bytes = [0_u8; 8192];
    match reader.read(&mut bytes) {
        Ok(0) => Ok((true, false)),
        Ok(count) => {
            output.extend_from_slice(&bytes[..count]);
            Ok((false, true))
        }
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
            ) =>
        {
            Ok((false, false))
        }
        Err(error) => Err(error),
    }
}

/// Pin an empty Git context even when TMPDIR is inside an authored repository.
/// Explicit Git directories avoid upward discovery and ceiling-list path encoding.
fn private_git_context(
    command: &mut Command,
) -> anyhow::Result<(tempfile::TempDir, std::fs::File)> {
    use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};
    let directory = tempfile::Builder::new()
        .permissions(std::fs::Permissions::from_mode(0o700))
        .tempdir()?;
    let pinned = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(directory.path())?;
    pinned.set_permissions(std::fs::Permissions::from_mode(0o700))?;
    let root = super::pinned_dir::anchored_path(&pinned)?;
    for name in ["cwd", "repository", "repository/objects", "repository/refs"] {
        let path = root.join(name);
        std::fs::create_dir(&path)?;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700))?;
    }
    for (name, bytes) in [
        ("HEAD", &b"ref: refs/heads/private-empty\n"[..]),
        (
            "config",
            &b"[core]\nrepositoryformatversion = 0\nbare = true\n"[..],
        ),
    ] {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(root.join("repository").join(name))?;
        file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        file.write_all(bytes)?;
    }
    command
        .current_dir(root.join("cwd"))
        .env("GIT_DIR", root.join("repository"))
        .env("GIT_COMMON_DIR", root.join("repository"))
        .env_remove("GIT_WORK_TREE");
    Ok((directory, pinned))
}

/// Captures sensitive config/helper output in memory, never a tempfile or diagnostic.
pub fn private_output(
    command: &mut Command,
    input: Option<&[u8]>,
    deadline: Instant,
    stopping: Option<&AtomicBool>,
) -> anyhow::Result<Output> {
    if stopping.is_some_and(|stop| stop.load(Ordering::Acquire)) || Instant::now() >= deadline {
        anyhow::bail!("trusted Git authentication command is no longer active");
    }
    // Keep the context and its descriptor alive until the child group is settled.
    let (_context, _directory) = private_git_context(command)?;
    command
        .process_group(0)
        .stdin(if input.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = PrivateChild(
        command
            .spawn()
            .map_err(|_| anyhow::anyhow!("cannot start trusted Git authentication command"))?,
    );
    let mut stdin = child.0.stdin.take();
    let mut stdout = child
        .0
        .stdout
        .take()
        .ok_or_else(|| anyhow::anyhow!("missing private Git output"))?;
    let mut stderr = child
        .0
        .stderr
        .take()
        .ok_or_else(|| anyhow::anyhow!("missing private Git diagnostics"))?;
    nonblocking(&stdout)?;
    nonblocking(&stderr)?;
    if let Some(stdin) = &stdin {
        nonblocking(stdin)?;
    }
    let mut offset = 0;
    let mut out = Vec::new();
    let mut err = Vec::new();
    let mut status = None;
    loop {
        if stopping.is_some_and(|stop| stop.load(Ordering::Acquire)) {
            anyhow::bail!("trusted Git authentication command was stopped");
        }
        if Instant::now() >= deadline {
            anyhow::bail!("trusted Git authentication command exceeded its deadline");
        }
        let (out_eof, out_progress) = read_pipe(&mut stdout, &mut out)?;
        let (err_eof, err_progress) = read_pipe(&mut stderr, &mut err)?;
        let mut progress = out_progress || err_progress;
        if let Some(writer) = stdin.as_mut() {
            let bytes = input.unwrap_or_default();
            if offset < bytes.len() {
                match writer.write(&bytes[offset..]) {
                    Ok(count) => {
                        offset += count;
                        progress |= count > 0;
                    }
                    Err(error)
                        if matches!(
                            error.kind(),
                            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
                        ) => {}
                    Err(_) => anyhow::bail!("cannot provide private Git authentication input"),
                }
            }
            if offset == bytes.len() {
                stdin.take();
            }
        }
        if status.is_none() {
            status = child.0.try_wait()?;
            if status.is_some() {
                // SAFETY: this is the same invocation-private process group as the guard.
                unsafe {
                    libc::kill(-(child.0.id() as i32), libc::SIGKILL);
                }
            }
        }
        if let Some(status) = status
            && out_eof
            && err_eof
        {
            return Ok(Output {
                status,
                stdout: out,
                stderr: err,
            });
        }
        if !progress {
            sleep(Duration::from_millis(5));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lfs_conversion_distinguishes_absent_empty_and_checkout_drivers() {
        let mut config = ConversionConfig {
            values: vec![("filter.lfs.smudge".into(), "git-lfs smudge -- %f".into())],
            attribute_files: Vec::new(),
            lfs_environment: Vec::new(),
        };
        assert!(config.known_lfs());
        assert!(!config.has_lfs_clean());
        config.values.push(("filter.lfs.process".into(), "".into()));
        assert!(!config.known_lfs());
        config.values.push(("filter.lfs.clean".into(), "".into()));
        assert!(!config.has_lfs_clean());
        config
            .values
            .push(("filter.lfs.clean".into(), "git-lfs clean -- %f".into()));
        assert!(config.has_lfs_clean());
        assert!(
            !config.known_lfs(),
            "clean enables checkout, not smudge fallback"
        );
        config
            .values
            .push(("filter.lfs.process".into(), "git-lfs filter-process".into()));
        assert!(config.known_lfs());
        config.values.push(("filter.lfs.clean".into(), "".into()));
        assert!(
            !config.has_lfs_clean(),
            "last effective clean definition wins"
        );
    }

    #[test]
    fn lfs_driver_subsection_is_case_sensitive() {
        let mut config = ConversionConfig {
            values: vec![
                ("filter.LFS.process".into(), "git-lfs filter-process".into()),
                ("FILTER.LFS.SMUDGE".into(), "git-lfs smudge -- %f".into()),
                ("Filter.LFS.CLEAN".into(), "git-lfs clean -- %f".into()),
                ("filter.LFS.required".into(), "true".into()),
            ],
            attribute_files: Vec::new(),
            lfs_environment: Vec::new(),
        };
        assert!(!config.known_lfs());
        assert!(!config.has_lfs_clean());
        assert!(!config.lfs_required().unwrap());
        config.values.extend([
            ("FILTER.lfs.SMUDGE".into(), "git-lfs smudge -- %f".into()),
            ("Filter.lfs.CLEAN".into(), "git-lfs clean -- %f".into()),
            ("FILTER.lfs.REQUIRED".into(), "true".into()),
        ]);
        assert!(config.known_lfs());
        assert!(config.has_lfs_clean());
        assert!(config.lfs_required().unwrap());
    }

    #[test]
    fn completed_credentials_cannot_change_authority_path_or_explicit_username() {
        let original = b"url=https://host/private/repo.git\nusername=explicit\n\n";
        let valid = b"protocol=https\nhost=host\npath=private/repo.git\nusername=explicit\npassword=fixture-pass\n\n";
        assert!(completed_request("https://host/private/repo.git", original, valid, valid).is_ok());
        for response in [
            &b"protocol=https\nhost=other\npath=private/repo.git\nusername=explicit\npassword=x\n\n"[..],
            &b"protocol=https\nhost=host\npath=other/repo.git\nusername=explicit\npassword=x\n\n"[..],
            &b"protocol=https\nhost=host\npath=private/repo.git\nusername=other\npassword=x\n\n"[..],
        ] {
            assert!(completed_request("https://host/private/repo.git", original, valid, response).is_err());
        }
    }

    #[test]
    fn completed_endpoint_credentials_preserve_optional_root_path_scope() {
        let root =
            b"protocol=https\nhost=objects.example\nusername=endpoint\npassword=fixture-pass\n\n";
        let empty = b"protocol=https\nhost=objects.example\npath=\nusername=endpoint\npassword=fixture-pass\n\n";
        let changed = b"protocol=https\nhost=objects.example\npath=other\nusername=endpoint\npassword=fixture-pass\n\n";
        let original = b"url=https://objects.example/\n\n";
        assert!(completed_request("https://objects.example/", original, root, root).is_ok());
        assert!(completed_request("https://objects.example/", original, root, empty).is_ok());
        assert!(completed_request("https://objects.example/", original, root, changed).is_err());
        assert!(
            completed_request("https://objects.example/other", original, changed, root).is_err()
        );
    }

    #[test]
    fn completed_endpoint_credentials_cannot_change_query_scope() {
        let original = b"url=https://host/blob?token=fixture\n\n";
        let expected = b"protocol=https\nhost=host\npath=blob?token=fixture\nusername=endpoint\npassword=fixture-pass\n\n";
        let changed = b"protocol=https\nhost=host\npath=blob?token=other\nusername=endpoint\npassword=fixture-pass\n\n";
        assert!(
            completed_request(
                "https://host/blob?token=fixture",
                original,
                expected,
                expected
            )
            .is_ok()
        );
        assert!(
            completed_request(
                "https://host/blob?token=fixture",
                original,
                expected,
                changed
            )
            .is_err()
        );
    }
}
