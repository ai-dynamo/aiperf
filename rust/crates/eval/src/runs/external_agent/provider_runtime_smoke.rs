// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real installed-CLI routing/auth proof; deliberately no model completion or grading.

use std::collections::BTreeMap;
use std::process::Command;

use crate::capture::run_config::ExternalAgentProvider;
use crate::capture::shell::shell_quote as quote;
use crate::execution::environment::provider_registration::{
    PI_MCP_CONFIG_VARIABLE, SKILLS_DIR_VARIABLE, task_registration,
};
use crate::execution::environment::provider_setup::{dependencies, installer, path_setup};
use crate::model::wire::mcp::{McpServerSpec, McpTransport};

use crate::runs::external_agent::provider::{
    INSTRUCTION_VARIABLE, ProviderSpec, build, codex_auth_json,
};

const KEY: &str = "aiperf-smoke-not-a-secret";
const TIMEOUT_GUARD: &str = r#"case "$status" in 124|137) exit 1;; esac"#;

fn append_probe(
    script: &mut String,
    spec: ProviderSpec,
    credentials: BTreeMap<String, String>,
    label: &str,
    require_auth: bool,
) {
    let provider = if spec.environment.contains_key("ANTHROPIC_BASE_URL") {
        "claude-code"
    } else if spec.environment.contains_key("AIPERF_PI_MODELS_JSON") {
        "pi"
    } else {
        "codex"
    };
    let mut env = spec.environment;
    env.extend(credentials);
    env.insert(
        INSTRUCTION_VARIABLE.to_owned(),
        "Say hello without tools.".to_owned(),
    );
    let env = env
        .iter()
        .map(|(key, value)| format!("{key}={}", quote(value)))
        .collect::<Vec<_>>()
        .join(" ");
    script.push_str(&format!(
        "rm -f /tmp/aiperf-smoke-{provider}\nstatus=0\n\
         timeout 90 env -u OPENAI_API_KEY -u CODEX_API_KEY -u AIPERF_CODEX_AUTH_JSON -u CODEX_HOME {env} sh -c {} || status=$?\n\
         authenticated=false\n[ ! -f /tmp/aiperf-smoke-{provider} ] || authenticated=true\n\
         printf 'AIPERF-CARRIER label=%s authenticated=%s status=%s\\n' {} \"$authenticated\" \"$status\"\n\
         {TIMEOUT_GUARD}\n",
        quote(&spec.invocation.shell_fixture()), quote(label)
    ));
    if require_auth {
        script.push_str(&format!("test -f /tmp/aiperf-smoke-{provider}\n"));
    }
}

/// Shell canary (host `sh` only; a fake `pi` records its argv): the adapter
/// extension flag derives from the task's authored registration carrier, not
/// from filesystem discovery (Harbor `c3cc0d2` gates on
/// `self.mcp_servers`), and the skills copy tolerates an unwritable $HOME
/// (Harbor's register-skills command groups `mkdir && cp || true`).
/// The no-MCP leg discriminates against a `[ -f mcp.json ]` discovery shape
/// when a stale mcp.json exists, and against a fatal `mkdir` when $HOME is
/// not a directory.
#[test]
fn pi_extension_flag_and_skills_copy_shell_canary() {
    let scratch = tempfile::tempdir().unwrap();
    let sandbox = scratch.path();
    let bin = sandbox.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let capture = sandbox.join("argv");
    std::fs::write(
        bin.join("pi"),
        "#!/bin/sh\nprintf '%s\\n' \"$@\" > \"$PI_CANARY_CAPTURE\"\n",
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(bin.join("pi"), std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    // $HOME is a regular file: `mkdir -p "$HOME/.agents/skills"` fails and
    // must be tolerated, not fatal to the run.
    let home_file = sandbox.join("home-not-a-directory");
    std::fs::write(&home_file, "occupied").unwrap();
    let skills = sandbox.join("skills");
    std::fs::create_dir_all(&skills).unwrap();
    std::fs::write(skills.join("SKILL.md"), "canary").unwrap();
    // Shell-shaping control only: a stale file in this owned fixture cannot
    // select MCP. Actual create-new-root authority is tested through TaskRuntime.
    let fixture_root = sandbox.join("provider-root");
    std::fs::create_dir_all(fixture_root.join("pi")).unwrap();
    std::fs::write(fixture_root.join("pi/mcp.json"), "{}").unwrap();

    let spec = build(
        ExternalAgentProvider::Pi,
        "http://127.0.0.1:9/v1",
        "test-model",
        Some("SMOKE_PI_KEY"),
        None,
        "chat",
    )
    .expect("pi builds");
    let run = |mcp_config: Option<String>| {
        let mut command = Command::new("sh");
        command.arg("-c").arg(spec.invocation.shell_fixture());
        command
            .env_clear()
            .env("AIPERF_PROVIDER_FIXTURE_ROOT", &fixture_root)
            .envs([
                (
                    "PATH".to_owned(),
                    format!("{}:/usr/bin:/bin", bin.display()),
                ),
                ("HOME".to_owned(), home_file.display().to_string()),
                (
                    "PI_CANARY_CAPTURE".to_owned(),
                    capture.display().to_string(),
                ),
                ("OPENAI_API_KEY".to_owned(), KEY.to_owned()),
                (INSTRUCTION_VARIABLE.to_owned(), "Say hello.".to_owned()),
                (SKILLS_DIR_VARIABLE.to_owned(), skills.display().to_string()),
            ]);
        for (key, value) in &spec.environment {
            command.env(key, value);
        }
        if let Some(config) = mcp_config {
            command.env(PI_MCP_CONFIG_VARIABLE, config);
        }
        command.output().unwrap()
    };

    let output = run(None);
    assert!(
        output.status.success(),
        "no-MCP run failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let argv = std::fs::read_to_string(&capture).unwrap();
    assert!(
        !argv.contains("--extension"),
        "a stale mcp.json enabled the adapter: {argv}"
    );

    let registration = task_registration(
        ExternalAgentProvider::Pi,
        &[McpServerSpec {
            name: "tools".to_owned(),
            transport: McpTransport::Stdio,
            url: None,
            command: Some("mcp-server".to_owned()),
            args: Vec::new(),
            headers: BTreeMap::new(),
        }],
        None,
    );
    let document = registration.environment[PI_MCP_CONFIG_VARIABLE].clone();
    let output = run(Some(document));
    assert!(
        output.status.success(),
        "MCP run failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let argv = std::fs::read_to_string(&capture).unwrap();
    assert!(
        argv.contains(
            "--extension\n/tmp/harbor-pi-mcp-adapter/node_modules/pi-mcp-adapter/index.ts"
        ),
        "authored MCP servers did not enable the pinned adapter: {argv}"
    );
}

#[test]
fn timeout_guard_rejects_timeout_and_kill_without_errexit_ambiguity() {
    for status in [124, 137, 1] {
        let output = Command::new("/bin/sh")
            .args([
                "-c",
                &format!("set -e; status={status}; {TIMEOUT_GUARD}; printf survived"),
            ])
            .output()
            .unwrap();
        assert_eq!(output.status.success(), status == 1);
        assert_eq!(output.stdout.is_empty(), status != 1);
    }
}

#[test]
#[ignore = "requires Docker, public installers and a stock Node 22 Debian image"]
fn installed_clis_reach_the_authenticating_mock_endpoint() {
    struct Container(String);
    impl Drop for Container {
        fn drop(&mut self) {
            let _ = Command::new("docker").args(["rm", "-f", &self.0]).output();
        }
    }
    let name = format!("provider-runtime-{}", std::process::id());
    let _container = Container(name.clone());
    let mut script = String::from("set -e\n");
    for provider in [
        ExternalAgentProvider::ClaudeCode,
        ExternalAgentProvider::Codex,
        ExternalAgentProvider::Pi,
    ] {
        script.push_str(&format!(
            "sh -c {}\nbash -c {}\n",
            quote(&dependencies(provider)),
            quote(&installer(provider, None, false))
        ));
    }
    let mock = r#"
const http = require('node:http');
const fs = require('node:fs');
http.createServer((req, res) => {
  const provider = req.url.includes('/responses') ? 'codex' : req.url.includes('/messages') ? 'claude-code' : req.url.includes('/chat/completions') ? 'pi' : 'other';
  const authenticated = provider === 'codex' || provider === 'pi' ? req.headers.authorization === 'Bearer aiperf-smoke-not-a-secret' : req.headers['x-api-key'] === 'aiperf-smoke-not-a-secret';
  if (provider !== 'other' && authenticated) fs.writeFileSync('/tmp/aiperf-smoke-' + provider, 'ok');
  console.error('AIPERF-RUNTIME-REQUEST provider=' + provider + ' path=' + req.url + ' authenticated=' + authenticated);
  req.resume();
  res.writeHead(400, {'content-type': 'application/json'});
  res.end(JSON.stringify({error: {type: 'invalid_request_error', message: 'Intentional AIPerf routing/auth smoke rejection'}}));
}).listen(8765, '127.0.0.1', () => fs.writeFileSync('/tmp/aiperf-smoke-ready', 'ok'));
"#;
    script.push_str(path_setup(ExternalAgentProvider::Codex));
    script.push_str(&format!(
        "node -e {} &\nserver_pid=$!\ntrap 'kill \"$server_pid\" 2>/dev/null || true' EXIT\n",
        quote(mock)
    ));
    script.push_str("for attempt in $(seq 1 100); do [ ! -f /tmp/aiperf-smoke-ready ] || break; sleep 0.1; done\ntest -f /tmp/aiperf-smoke-ready\n");
    append_probe(
        &mut script,
        build(
            ExternalAgentProvider::ClaudeCode,
            "http://127.0.0.1:8765",
            "gpt-5.3-codex",
            Some("SMOKE_KEY"),
            None,
            "messages",
        )
        .expect("claude-code builds"),
        BTreeMap::from([("ANTHROPIC_API_KEY".to_owned(), KEY.to_owned())]),
        "claude-production",
        true,
    );
    append_probe(
        &mut script,
        build(
            ExternalAgentProvider::Codex,
            "http://127.0.0.1:8765/v1",
            "gpt-5.3-codex",
            Some("SMOKE_KEY"),
            None,
            "responses",
        )
        .expect("codex builds"),
        BTreeMap::from([
            ("OPENAI_API_KEY".to_owned(), KEY.to_owned()),
            ("AIPERF_CODEX_AUTH_JSON".to_owned(), codex_auth_json(KEY)),
        ]),
        "codex-production",
        true,
    );
    // Pi over its `openai-completions` custom-provider style (the chat
    // profile dialect): the bearer header carries the referenced key.
    append_probe(
        &mut script,
        build(
            ExternalAgentProvider::Pi,
            "http://127.0.0.1:8765/v1",
            "gpt-5.3-codex",
            Some("SMOKE_KEY"),
            None,
            "chat",
        )
        .expect("pi builds"),
        BTreeMap::from([("OPENAI_API_KEY".to_owned(), KEY.to_owned())]),
        "pi-production",
        true,
    );
    for pin in [None, Some("0.118.0")] {
        if pin.is_some() {
            script.push_str(&format!(
                "bash -c {}\n",
                quote(&installer(ExternalAgentProvider::Codex, pin, false))
            ));
        }
        let version = pin.unwrap_or("latest");
        script.push_str("codex --version\n");
        for carrier in ["auth-json-only", "openai-env-only", "codex-env-only"] {
            let spec = build(
                ExternalAgentProvider::Codex,
                "http://127.0.0.1:8765/v1",
                "gpt-5.3-codex",
                None,
                (carrier == "auth-json-only").then_some("SMOKE_AUTH"),
                "responses",
            )
            .expect("codex builds");
            let (name, value) = match carrier {
                "auth-json-only" => ("AIPERF_CODEX_AUTH_JSON", codex_auth_json(KEY)),
                "openai-env-only" => ("OPENAI_API_KEY", KEY.to_owned()),
                _ => ("CODEX_API_KEY", KEY.to_owned()),
            };
            append_probe(
                &mut script,
                spec,
                BTreeMap::from([(name.to_owned(), value)]),
                &format!("{version}/{carrier}"),
                carrier == "auth-json-only",
            );
        }
    }
    let output = Command::new("docker")
        .args([
            "run",
            "--rm",
            "--name",
            &name,
            "--network",
            "bridge",
            "--entrypoint",
            "/bin/sh",
            "node:22-bookworm-slim",
            "-c",
            &script,
        ])
        .output()
        .unwrap();
    eprintln!(
        "stdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.status.success(),
        "real CLI did not reach its authenticated local mock"
    );
}
