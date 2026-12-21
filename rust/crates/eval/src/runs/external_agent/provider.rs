// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The installed third-party CLI providers (`agent.provider`): the command
//! argv, container environment and credential mapping for `claude-code`,
//! `codex` and `pi`, matching Harbor's installed-agent invocation
//! (harbor-upstream `bf991e4903` and `36232c20`).
//!
//! A provider is a `kind: external` agent whose command is built here rather
//! than authored as `agent.command`. The agent's model endpoint is the run's
//! one endpoint profile: Claude uses `ANTHROPIC_BASE_URL`; Codex uses
//! `$CODEX_HOME/config.toml` — `openai_base_url`, Harbor's shape; Pi uses the
//! custom `harbor-endpoint` provider in its `PI_CODING_AGENT_DIR/models.json`.
//! API keys reach `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` (Codex adds a
//! private `auth.json`; Pi's models.json references the variable by name).
//! The original Agent environment delivers credentials through protected helper
//! stdin, not Docker process argv. Public output is redacted under the original
//! private-value scope; original private RAW can contain echoed credentials and
//! is never a public transcript. Third-party CLI code still receives credentials
//! and may exfiltrate them (see the agent-workload record's residual risk).
//! The task instruction reaches the agent through the fixed
//! [`INSTRUCTION_VARIABLE`] environment variable, which the provider command
//! pipes to stdin (Claude Code) or expands as the prompt argument (Codex, Pi)
//! — Claude uses the same stdin carrier as Harbor. Codex and Pi receive one
//! expanded prompt argument rather than Harbor's shell-quoted literal.

pub mod archive_sink;
pub mod invocation;
pub mod public_output;

use invocation::{InvocationTemplate, archive::ProviderArchiveSelection};
use public_output::PublicOutputKind;
use std::collections::BTreeMap;

use crate::execution::environment::provider_setup::{PI_MCP_ADAPTER_DIR, path_setup};
use anyhow::{Result, anyhow};

use crate::capture::run_config::ExternalAgentProvider;
use crate::capture::shell::shell_quote;

/// The environment variable the task instruction reaches the agent as. It is
/// public task content, not a credential; the provider command reads it.
pub const INSTRUCTION_VARIABLE: &str = "AIPERF_INSTRUCTION";

/// The built provider invocation: the command argv, the public environment
/// additions and the host→container credential mapping. The credential
/// mapping names the *host* environment variable and the *container* variable
/// it is delivered under; the value is resolved at run time through the
/// secret-environment seam.
#[derive(Debug, PartialEq, Eq)]
pub struct ProviderSpec {
    /// Separate trusted bootstrap and actual CLI invocation, consumed once.
    pub invocation: InvocationTemplate,
    /// Public environment additions (base URL, model, fixed non-interactive
    /// variables), keyed by container variable name.
    pub environment: BTreeMap<String, String>,
    /// The host→container credential mapping (empty for a keyless endpoint).
    /// Each entry maps a container variable to its host environment-variable
    /// name. Codex API-key JSON is derived after resolving the secret.
    pub credential_env: BTreeMap<String, String>,
}

/// Builds the provider invocation for `provider` reaching `base_url` with the
/// endpoint profile's `model` label and `endpoint_id` wire dialect (`chat`,
/// `responses` or `messages` — the run config's profile validation refuses
/// any other). `api_key_env` is the host environment
/// variable holding an API-key credential (delivered under the provider's key
/// variable); `auth_token_env` is the host environment variable holding an
/// OAuth/bearer credential — `ANTHROPIC_AUTH_TOKEN` for Claude Code, and the
/// ChatGPT `auth.json` contents for Codex (written into `$CODEX_HOME/auth.json`,
/// Harbor's `CODEX_AUTH_JSON_PATH` shape). Either may be `None` (keyless);
/// Pi instead requires `api_key_env` (Harbor: "Pi custom endpoints require an
/// API-key environment-variable reference" — a bearer token has no Pi custom
/// provider carrier) and fails the build without it.
pub fn build(
    provider: ExternalAgentProvider,
    base_url: &str,
    model: &str,
    api_key_env: Option<&str>,
    auth_token_env: Option<&str>,
    endpoint_id: &str,
) -> Result<ProviderSpec> {
    match provider {
        ExternalAgentProvider::ClaudeCode => {
            Ok(claude_code(base_url, model, api_key_env, auth_token_env))
        }
        ExternalAgentProvider::Codex => Ok(codex(base_url, model, api_key_env, auth_token_env)),
        ExternalAgentProvider::Pi => pi(base_url, model, api_key_env, auth_token_env, endpoint_id),
    }
}

/// Claude Code: `claude --verbose --output-format=stream-json --print`, the
/// instruction piped to stdin, the endpoint under `ANTHROPIC_BASE_URL` and the
/// credential under `ANTHROPIC_API_KEY` (an API key) or `ANTHROPIC_AUTH_TOKEN`
/// (OAuth, matching Harbor's Claude Code provider).
fn claude_code(
    base_url: &str,
    model: &str,
    api_key_env: Option<&str>,
    auth_token_env: Option<&str>,
) -> ProviderSpec {
    let mut environment = fixed_non_interactive();
    environment.insert("ANTHROPIC_BASE_URL".to_owned(), base_url.to_owned());
    // A custom base URL keeps the full model name (harbor-upstream
    // `_resolved_model_name` strips the provider prefix only
    // for the official API or Bedrock); a hosted single-model endpoint serves
    // whatever id the CLI requests, so the profile's label is sent verbatim.
    environment.insert("ANTHROPIC_MODEL".to_owned(), model.to_owned());
    // Harbor pins the subagent/small-model aliases to the one served model
    // under a custom base URL, so a hosted single-model endpoint answers every
    // role the CLI requests.
    for alias in [
        "ANTHROPIC_DEFAULT_SONNET_MODEL",
        "ANTHROPIC_DEFAULT_OPUS_MODEL",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL",
        "CLAUDE_CODE_SUBAGENT_MODEL",
    ] {
        environment.insert(alias.to_owned(), model.to_owned());
    }
    // A headless agent has no one to answer permission prompts: run with the
    // permission mode bypassed. The task container runs as root, where Claude
    // Code refuses the bypass flags unless IS_SANDBOX is set, so both are
    // applied together (the probe proved `--permission-mode bypassPermissions`
    // + IS_SANDBOX=1 as root writes files; without it the agent stops at a
    // Write prompt, exits 0 and authors an empty patch). Harbor sets both the
    // same way (`permission_mode` default `bypassPermissions`, `IS_SANDBOX=1`).
    environment.insert("IS_SANDBOX".to_owned(), "1".to_owned());
    environment.insert(
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC".to_owned(),
        "1".to_owned(),
    );
    let prefix = path_setup(ExternalAgentProvider::ClaudeCode);
    // The authored skills directory copies into `$CLAUDE_CONFIG_DIR/skills/`
    // (harbor-upstream `c3cc0d2` `_build_register_skills_command`)
    // and the authored MCP servers write as user-scoped `mcpServers` in
    // `$CLAUDE_CONFIG_DIR/.claude.json`
    // (`_build_register_mcp_servers_command`), both carried by
    // the public environment and consumed conditionally so the argv stays
    // task-independent. Harbor writes the document with `echo`; the carrier
    // uses `printf '%s\n'` because a POSIX `echo` interprets backslash
    // escapes that JSON string content can hold.
    let setup = r#"umask 077;
mkdir -p "$CLAUDE_CONFIG_DIR/debug" \
    "$CLAUDE_CONFIG_DIR/shell-snapshots" "$CLAUDE_CONFIG_DIR/statsig" \
    "$CLAUDE_CONFIG_DIR/todos" "$CLAUDE_CONFIG_DIR/skills" &&
if [ -d "$HOME/.claude/skills" ]; then
    cp -R "$HOME/.claude/skills/." "$CLAUDE_CONFIG_DIR/skills/" 2>/dev/null || true
fi &&
if [ -n "${AIPERF_SKILLS_DIR:-}" ]; then
    (cp -r "$AIPERF_SKILLS_DIR"/* "$CLAUDE_CONFIG_DIR/skills/" 2>/dev/null || true) && unset AIPERF_SKILLS_DIR
fi &&
if [ -n "${AIPERF_CLAUDE_MCP_CONFIG:-}" ]; then
    printf '%s\n' "$AIPERF_CLAUDE_MCP_CONFIG" > "$CLAUDE_CONFIG_DIR/.claude.json" && unset AIPERF_CLAUDE_MCP_CONFIG
fi"#;
    // The instruction is piped to stdin from the fixed variable, exactly as
    // Harbor pipes it (`printf "%s" "$instruction" | claude ...`).
    let argv = vec![
        "sh".to_owned(),
        "-c".to_owned(),
        format!(
            "instruction=\"${INSTRUCTION_VARIABLE}\"; unset {INSTRUCTION_VARIABLE}; printf '%s' \"$instruction\" | claude --verbose --output-format=stream-json --print --permission-mode bypassPermissions"
        ),
    ];
    let mut credential_env = BTreeMap::new();
    if let Some(host) = api_key_env {
        credential_env.insert("ANTHROPIC_API_KEY".to_owned(), host.to_owned());
    }
    if let Some(host) = auth_token_env {
        credential_env.insert("ANTHROPIC_AUTH_TOKEN".to_owned(), host.to_owned());
    }
    ProviderSpec {
        invocation: InvocationTemplate {
            bootstrap: setup.to_owned(),
            output_name: "claude-code.txt",
            output_kind: PublicOutputKind::ClaudeStreamJson,
            argv,
            archive_selections: vec![
                ProviderArchiveSelection {
                    source: "claude/projects",
                    destination: "sessions/projects",
                },
                ProviderArchiveSelection {
                    source: "claude/debug",
                    destination: "sessions/debug",
                },
                ProviderArchiveSelection {
                    source: "claude/shell-snapshots",
                    destination: "sessions/shell-snapshots",
                },
                ProviderArchiveSelection {
                    source: "claude/statsig",
                    destination: "sessions/statsig",
                },
                ProviderArchiveSelection {
                    source: "claude/todos",
                    destination: "sessions/todos",
                },
                ProviderArchiveSelection {
                    source: "claude/skills",
                    destination: "sessions/skills",
                },
            ],
            assignments: format!(
                "{prefix}export CLAUDE_CONFIG_DIR=\"$AIPERF_PROVIDER_ROOT/claude\"; "
            ),
        },
        environment,
        credential_env,
    }
}

/// Codex: `codex exec --dangerously-bypass-approvals-and-sandbox
/// --skip-git-repo-check --json -m MODEL --enable unified_exec --`, the
/// instruction as the prompt argument, the endpoint in `$CODEX_HOME/config.toml`,
/// and the credential in a private `auth.json` (Harbor's `CODEX_AUTH_JSON_PATH`
/// shape, written for both an API key and the authored ChatGPT OAuth JSON).
/// The model label selects the served model with `-m` (the ChatGPT OAuth
/// backend otherwise falls back to the codex config default, which is not the
/// operator's arm).
///
/// The generated config writes `openai_base_url` (Harbor's Codex shape).
fn codex(
    base_url: &str,
    model: &str,
    api_key_env: Option<&str>,
    auth_token_env: Option<&str>,
) -> ProviderSpec {
    let mut environment = fixed_non_interactive();
    // Older pinned CLIs read this variable; current versions use config.toml.
    environment.insert("OPENAI_BASE_URL".to_owned(), base_url.to_owned());
    // Codex splits the provider prefix from the model (harbor-upstream
    // `run`), unlike Claude Code which keeps the full name on a
    // custom base URL.
    let model = strip_provider_prefix(model);
    let mut credential_env = BTreeMap::new();
    // Keep the endpoint outside argv: it is the A/B variable, not agent identity.
    // JSON string escaping is TOML basic-string escaping except for U+007F,
    // which serde_json leaves raw and TOML forbids; escape it explicitly.
    let base_url = serde_json::Value::String(base_url.to_owned())
        .to_string()
        .replace('\u{7f}', "\\u007f");
    let config = format!("openai_base_url = {base_url}");
    environment.insert("AIPERF_CODEX_CONFIG".to_owned(), config);
    // Authored MCP servers merge into the generated config.toml as
    // `[mcp_servers]` tables (harbor-upstream `c3cc0d2`
    // `_build_effective_config`) and the authored skills directory
    // copies into `$HOME/.agents/skills`
    // (`_build_register_skills_command`), both carried by the public
    // environment and consumed conditionally so the argv stays
    // task-independent.
    // Harbor tolerates failure of the whole skills copy
    // (`_build_register_skills_command` groups `mkdir && cp ||
    // true`): a usable CLI with an authored skills directory must still run
    // when $HOME is unwritable. The MCP config write stays fatal — a
    // registered server the CLI never sees would silently change the run.
    let mut setup = r#"umask 077;
mkdir -p "$CODEX_HOME" &&
printf '%s\n' "$AIPERF_CODEX_CONFIG" > "$CODEX_HOME/config.toml" && unset AIPERF_CODEX_CONFIG &&
if [ -n "${AIPERF_CODEX_MCP_CONFIG:-}" ]; then
    printf '%s\n' "$AIPERF_CODEX_MCP_CONFIG" >> "$CODEX_HOME/config.toml" && unset AIPERF_CODEX_MCP_CONFIG
fi &&
if [ -n "${AIPERF_SKILLS_DIR:-}" ]; then
    (mkdir -p "$HOME/.agents/skills" && cp -r "$AIPERF_SKILLS_DIR"/* "$HOME/.agents/skills/" 2>/dev/null || true) && unset AIPERF_SKILLS_DIR
fi"#
        .to_owned();
    if let Some(host) = auth_token_env {
        credential_env.insert("AIPERF_CODEX_AUTH_JSON".to_owned(), host.to_owned());
    } else if let Some(host) = api_key_env {
        credential_env.insert("OPENAI_API_KEY".to_owned(), host.to_owned());
    }
    if auth_token_env.is_some() || api_key_env.is_some() {
        // Both credential modes use Harbor's secrets-file/symlink layout.
        // The exec user owns the private directory and mode-0600 file.
        setup.push_str(
            r#" && mkdir -p "$AIPERF_CODEX_SECRETS_DIR" &&
(umask 077; printf '%s' "$AIPERF_CODEX_AUTH_JSON" > "$AIPERF_CODEX_SECRETS_DIR/auth.json") &&
ln -sf "$AIPERF_CODEX_SECRETS_DIR/auth.json" "$CODEX_HOME/auth.json" &&
unset AIPERF_CODEX_AUTH_JSON"#,
        );
    }
    // `--skip-git-repo-check` lets codex run in a task directory that is not a
    // git repo; `--enable unified_exec` and the `--` separator match Harbor's
    // exec (the instruction is a positional prompt, never a flag). The model
    // is single-quoted so a label with a space or shell metacharacter cannot
    // change the command.
    let model = shell_quote(&model);
    let prefix = path_setup(ExternalAgentProvider::Codex);
    let argv = vec![
        "sh".to_owned(),
        "-c".to_owned(),
        format!(
            "unset OPENAI_API_KEY CODEX_API_KEY; codex exec --dangerously-bypass-approvals-and-sandbox --skip-git-repo-check --json -m {model} --enable unified_exec -- \"${INSTRUCTION_VARIABLE}\" </dev/null"
        ),
    ];
    ProviderSpec {
        invocation: InvocationTemplate {
            bootstrap: setup,
            argv,
            assignments: format!(
                "{prefix}export CODEX_HOME=\"$AIPERF_PROVIDER_ROOT/codex\"; AIPERF_CODEX_SECRETS_DIR=\"$AIPERF_PROVIDER_ROOT/secrets\"; "
            ),
            output_name: "codex.txt",
            output_kind: PublicOutputKind::Generic,
            archive_selections: vec![ProviderArchiveSelection {
                source: "codex/sessions",
                destination: "sessions",
            }],
        },
        environment,
        credential_env,
    }
}

/// The MCP adapter extension path inside the install arm's pinned prefix
/// (harbor-upstream `c3cc0d2` `_REMOTE_PI_MCP_ADAPTER_EXTENSION`).
fn pi_mcp_adapter_extension() -> String {
    format!("{PI_MCP_ADAPTER_DIR}/node_modules/pi-mcp-adapter/index.ts")
}

/// The custom provider name in Pi's `models.json` (Harbor's
/// `_CUSTOM_PROVIDER`); Pi-internal, never operator-facing.
const PI_CUSTOM_PROVIDER: &str = "harbor-endpoint";

/// The container variable Pi's `models.json` `apiKey` references — Harbor's
/// `OPENAI_API_KEY` candidate name. The credential value enters only through
/// the secret-environment seam; the document carries the `$` reference.
const PI_API_KEY_VARIABLE: &str = "OPENAI_API_KEY";

/// Pi's custom-provider `models.json` document (harbor-upstream `36232c20`
/// `_build_custom_models_json`), rendered as Harbor writes it
/// (`json.dumps(models_json, indent=2)` plus a trailing newline). The
/// endpoint URL, api style and model id are public profile content; the
/// `apiKey` member is the literal `$OPENAI_API_KEY` reference, never a value.
fn pi_models_json(base_url: &str, api: &str, model_id: &str) -> String {
    let base_url = serde_json::Value::String(base_url.to_owned());
    let api = serde_json::Value::String(api.to_owned());
    let model_id = serde_json::Value::String(model_id.to_owned());
    format!(
        r#"{{
  "providers": {{
    "{PI_CUSTOM_PROVIDER}": {{
      "baseUrl": {base_url},
      "apiKey": "${PI_API_KEY_VARIABLE}",
      "api": {api},
      "models": [
        {{
          "id": {model_id}
        }}
      ]
    }}
  }}
}}
"#
    )
}

/// Pi: `pi --print --mode json --provider harbor-endpoint --model MODEL`,
/// the instruction as the positional prompt, and the endpoint wired through
/// the CLI's custom provider in `$PI_CODING_AGENT_DIR/models.json`
/// (harbor-upstream `36232c20`): Harbor's isolated config directory
/// (0700) holds the document (0600), and the referenced `OPENAI_API_KEY`
/// variable carries the credential. `api` is the profile's wire dialect —
/// `chat` → `openai-completions`, `responses` → `openai-responses`,
/// `messages` → `anthropic-messages` — Harbor's required `model_api` for a
/// custom endpoint. The model id follows Harbor's `parse_model_name`
/// (harbor-upstream `36232c20`), which runs
/// LiteLLM's `get_llm_provider` and keeps the tail after the first `/` only
/// for a recognized LiteLLM provider prefix; bare ids and unrecognized
/// prefixes pass through unchanged ([`pi_model_id`]). The profile's bearer
/// credential has no Pi custom-provider carrier: Harbor admits only an
/// API-key reference there (its `ANTHROPIC_OAUTH_TOKEN` forwarding applies to
/// the real Anthropic provider), and Pi's Anthropic client would otherwise
/// send the token as `x-api-key`, so a bearer token is refused.
///
/// The CLI uses `--session-dir` under its original private root; native capture
/// selects those session logs and the unfiltered stdout JSONL separately. The
/// original command tee also receives stderr; its public projection is distinct
/// from bounded diagnostics. Selected SDK resume and the thinking/max_turns
/// options remain unqualified (no aiperf authoring surface). Authored
/// `environment.skills_dir` copies into `$HOME/.agents/skills` above;
/// authored `environment.mcp_servers` write as `mcp.json` consumed by
/// Harbor's pinned pi-mcp-adapter extension (installed by the setup phase
/// when the task declares servers; header-bearing servers stay refused —
/// Pi declares no `mcp_http_headers` capability). The transcript filter
/// materializes at command exit rather than streaming (a hard-killed trial
/// retains no filtered stdout; model traffic is not recorded there).
fn pi(
    base_url: &str,
    model: &str,
    api_key_env: Option<&str>,
    auth_token_env: Option<&str>,
    endpoint_id: &str,
) -> Result<ProviderSpec> {
    let api = match endpoint_id {
        "chat" => "openai-completions",
        "responses" => "openai-responses",
        "messages" => "anthropic-messages",
        other => {
            return Err(anyhow!(
                "agent.provider: pi needs the endpoint profile's type in chat|responses|messages, \
                 not {other:?} (Pi custom endpoints require the model_api agent argument, \
                 harbor-upstream `36232c20` `pi.py`)"
            ));
        }
    };
    // Harbor admits only an API-key reference for a custom endpoint
    // (`check_model_credentials`); its `ANTHROPIC_OAUTH_TOKEN` forwarding
    // applies to the real Anthropic provider, not a custom one, so a bearer
    // credential has no Pi carrier and is refused rather than sent as
    // `x-api-key`.
    let Some(host) = api_key_env else {
        return Err(anyhow!(
            "agent.provider: pi requires an API-key credential environment reference: \
             Pi custom endpoints require an API-key environment-variable reference \
             (harbor-upstream `36232c20` `pi.py`)"
        ));
    };
    let _ = auth_token_env;
    let model_id = pi_model_id(model);
    let mut environment = fixed_non_interactive();
    // Keep the endpoint outside argv: it is the A/B variable, not agent
    // identity (the same seam Codex's config.toml content rides).
    environment.insert(
        "AIPERF_PI_MODELS_JSON".to_owned(),
        pi_models_json(base_url, api, model_id),
    );
    // Harbor's `_ensure_config_dir` (mkdir 0700) and `_write_custom_models_json`
    // (write, then chmod 0600), then the run with the isolated config dir
    // exported for the CLI process only. The authored skills directory copies
    // into `$HOME/.agents/skills` (harbor-upstream `c3cc0d2`
    // `_build_register_skills_command`), and the authored MCP servers
    // write as `mcp.json` in the same isolated directory
    // (`_write_mcp_config`), consumed by the pinned adapter extension
    // below.
    // The adapter extension flag derives from the task's authored MCP
    // registration — the carrier's presence before it is unset — exactly as
    // Harbor gates on `self.mcp_servers` (`c3cc0d2`). It never
    // comes from filesystem discovery: a stale mcp.json in a reused image must
    // not enable the adapter for a task that declared no servers. The config
    // write itself stays fatal — a registered server the CLI never sees would
    // silently change the run. Harbor tolerates failure of the whole skills
    // copy (`_build_register_skills_command` groups `mkdir && cp ||
    // true`): a usable CLI with an authored skills directory must still run
    // when $HOME is unwritable.
    let mcp_extension_target = pi_mcp_adapter_extension();
    let setup = format!(
        r#"umask 077;
mkdir -p "$PI_CODING_AGENT_DIR" "$AIPERF_PROVIDER_ROOT/pi-sessions" && chmod 700 "$PI_CODING_AGENT_DIR" "$AIPERF_PROVIDER_ROOT/pi-sessions" &&
printf '%s' "$AIPERF_PI_MODELS_JSON" > "$PI_CODING_AGENT_DIR/models.json" && unset AIPERF_PI_MODELS_JSON &&
chmod 600 "$PI_CODING_AGENT_DIR/models.json" &&
mcp_extension= &&
if [ -n "${{AIPERF_PI_MCP_CONFIG:-}}" ]; then
    printf '%s\n' "$AIPERF_PI_MCP_CONFIG" > "$PI_CODING_AGENT_DIR/mcp.json" && unset AIPERF_PI_MCP_CONFIG && mcp_extension="--extension {mcp_extension_target}"
fi &&
if [ -n "${{AIPERF_SKILLS_DIR:-}}" ]; then
    (mkdir -p "$HOME/.agents/skills" && cp -r "$AIPERF_SKILLS_DIR"/* "$HOME/.agents/skills/" 2>/dev/null || true) && unset AIPERF_SKILLS_DIR
fi"#
    );
    let prefix = path_setup(ExternalAgentProvider::Pi);
    // The model is single-quoted so a label with a space or shell
    // metacharacter cannot change the command (the Codex arm's rule).
    // `$mcp_extension` holds fixed flag text (or nothing) and splits into
    // exactly the two words intentionally.
    let model = shell_quote(model_id);
    let argv = vec![
        "sh".to_owned(),
        "-c".to_owned(),
        format!(
            "instruction=\"${INSTRUCTION_VARIABLE}\"; unset {INSTRUCTION_VARIABLE}; pi --print --mode json --session-dir \"$AIPERF_PROVIDER_ROOT/pi-sessions\" $mcp_extension --provider {PI_CUSTOM_PROVIDER} --model {model} \"$instruction\" </dev/null > \"$PI_CODING_AGENT_DIR/pi.stdout.jsonl\"; status=$?; grep -v '\"type\":\"message_update\"' \"$PI_CODING_AGENT_DIR/pi.stdout.jsonl\" || true; exit $status"
        ),
    ];
    let mut credential_env = BTreeMap::new();
    credential_env.insert(PI_API_KEY_VARIABLE.to_owned(), host.to_owned());
    Ok(ProviderSpec {
        invocation: InvocationTemplate {
            bootstrap: setup,
            argv,
            assignments: format!(
                "{prefix}export PI_CODING_AGENT_DIR=\"$AIPERF_PROVIDER_ROOT/pi\"; mcp_extension=; if [ -n \"${{AIPERF_PI_MCP_CONFIG:-}}\" ]; then mcp_extension=\"--extension {mcp_extension_target}\"; fi; "
            ),
            output_name: "pi.txt",
            output_kind: PublicOutputKind::Generic,
            archive_selections: vec![
                ProviderArchiveSelection {
                    source: "pi-sessions",
                    destination: "pi/sessions",
                },
                ProviderArchiveSelection {
                    source: "pi/pi.stdout.jsonl",
                    destination: "pi/full-stdout.jsonl",
                },
            ],
        },
        environment,
        credential_env,
    })
}

/// Harbor's API-key auth.json shape, escaped on the host.
pub(crate) fn codex_auth_json(api_key: &str) -> String {
    serde_json::json!({ "OPENAI_API_KEY": api_key }).to_string()
}

/// LiteLLM 1.93.0's recognized prefixes: `provider_list` plus the
/// `openai_like/providers.json` registry names (checked before provider_list),
/// minus `ragflow` (its branch restores the prefix). Sorted for binary search.
const LITELLM_PROVIDERS: &[&str] = &[
    "a2a",
    "a2a_agent",
    "abliteration",
    "ai21",
    "ai21_chat",
    "aihubmix",
    "aiml",
    "aiohttp_openai",
    "amazon_nova",
    "anthropic",
    "anthropic_text",
    "apertis",
    "assemblyai",
    "auto_router",
    "aws_polly",
    "azure",
    "azure_ai",
    "azure_text",
    "baseten",
    "bedrock",
    "bedrock_mantle",
    "black_forest_labs",
    "bytez",
    "cerebras",
    "charity_engine",
    "chatgpt",
    "chutes",
    "clarifai",
    "cloudflare",
    "codestral",
    "cohere",
    "cohere_chat",
    "cometapi",
    "compactifai",
    "crusoe",
    "cursor",
    "custom",
    "custom_openai",
    "darkbloom",
    "dashscope",
    "databricks",
    "datarobot",
    "deepgram",
    "deepinfra",
    "deepseek",
    "docker_model_runner",
    "dotprompt",
    "elevenlabs",
    "empiriolabs",
    "empower",
    "fal_ai",
    "featherless_ai",
    "fireworks_ai",
    "friendliai",
    "galadriel",
    "gdc",
    "gemini",
    "gigachat",
    "github",
    "github_copilot",
    "gmi",
    "gradient_ai",
    "groq",
    "helicone",
    "heroku",
    "hosted_vllm",
    "huggingface",
    "humanloop",
    "hyperbolic",
    "inception",
    "infinity",
    "jina_ai",
    "lambda_ai",
    "langflow",
    "langfuse",
    "langgraph",
    "lemonade",
    "libertai",
    "litellm_agent",
    "litellm_proxy",
    "llamafile",
    "llamagate",
    "lm_studio",
    "manus",
    "maritalk",
    "meta",
    "meta_llama",
    "milvus",
    "minimax",
    "mistral",
    "modelscope",
    "moonshot",
    "morph",
    "nano-gpt",
    "nebius",
    "neosantara",
    "nlp_cloud",
    "novita",
    "nscale",
    "nvidia_nim",
    "nvidia_riva",
    "oci",
    "ollama",
    "ollama_chat",
    "oobabooga",
    "openai",
    "openai_like",
    "openrouter",
    "ovhcloud",
    "parasail",
    "perplexity",
    "petals",
    "pg_vector",
    "pinstripes",
    "poe",
    "predibase",
    "publicai",
    "recraft",
    "reducto",
    "replicate",
    "runwayml",
    "s3_vectors",
    "sagemaker",
    "sagemaker_chat",
    "sagemaker_nova",
    "sambanova",
    "sap",
    "sarvam",
    "scaleway",
    "snowflake",
    "soniox",
    "stability",
    "synthetic",
    "tencent",
    "tensormesh",
    "text-completion-codestral",
    "text-completion-inception",
    "text-completion-openai",
    "together_ai",
    "topaz",
    "triton",
    "v0",
    "veniceai",
    "vercel_ai_gateway",
    "vertex_ai",
    "vertex_ai_beta",
    "vllm",
    "volcengine",
    "voyage",
    "wandb",
    "watsonx",
    "watsonx_text",
    "xai",
    "xiaomi_mimo",
    "xinference",
    "zai",
];

/// The model id Pi sends to a custom endpoint (harbor-upstream `36232c20`
/// `run` → `parse_model_name`): a
/// `provider/model` slug keeps the tail after the first `/` when the prefix
/// is a recognized LiteLLM provider; unresolved names — bare ids and
/// unrecognized prefixes — pass through unchanged. Azure is the one catalog
/// exception (`_is_non_openai_azure_model`):
/// `azure/<cohere|mistral catalog id>` returns the full slug.
fn pi_model_id(model: &str) -> &str {
    match model.split_once('/') {
        Some(("azure", id)) if AZURE_CATALOG_IDS.binary_search(&id).is_ok() => model,
        Some((prefix, id)) if LITELLM_PROVIDERS.binary_search(&prefix).is_ok() => id,
        _ => model,
    }
}

/// The catalog ids behind litellm 1.93.0's `_is_non_openai_azure_model`:
/// `cohere_chat_models` plus the `mistral/`-prefixed `mistral_chat_models`
/// tails — the Azure names that resolve without stripping the `azure/`
/// prefix. Sorted for binary search.
const AZURE_CATALOG_IDS: &[&str] = &[
    "c4ai-aya-expanse-32b",
    "codestral-2508",
    "codestral-embed",
    "codestral-embed-2505",
    "codestral-latest",
    "codestral-mamba-latest",
    "command-a-03-2025",
    "command-a-plus-05-2026",
    "command-r-08-2024",
    "command-r-plus-08-2024",
    "command-r7b-12-2024",
    "devstral-latest",
    "devstral-medium-latest",
    "devstral-small-latest",
    "glm-5-2",
    "labs-leanstral-1-5",
    "labs-leanstral-1-5-1",
    "magistral-medium-latest",
    "magistral-small-latest",
    "ministral-14b-2512",
    "ministral-14b-latest",
    "ministral-3-14b-2512",
    "ministral-3-3b-2512",
    "ministral-3-8b-2512",
    "ministral-3b-2512",
    "ministral-3b-latest",
    "ministral-8b-2512",
    "ministral-8b-latest",
    "mistral-code-agent-latest",
    "mistral-code-fim-latest",
    "mistral-code-latest",
    "mistral-embed",
    "mistral-embed-2312",
    "mistral-large-2512",
    "mistral-large-3",
    "mistral-large-4",
    "mistral-large-4-0",
    "mistral-large-latest",
    "mistral-medium",
    "mistral-medium-2604",
    "mistral-medium-3",
    "mistral-medium-3-5",
    "mistral-medium-3.5",
    "mistral-medium-latest",
    "mistral-moderation-2603",
    "mistral-ocr-2512",
    "mistral-ocr-3",
    "mistral-ocr-3-0",
    "mistral-ocr-4",
    "mistral-ocr-4-0",
    "mistral-ocr-4-1",
    "mistral-ocr-latest",
    "mistral-small",
    "mistral-small-2603",
    "mistral-small-latest",
    "mistral-tiny",
    "mistral-vibe-cli-fast",
    "mistral-vibe-cli-latest",
    "mistral-vibe-cli-with-tools",
    "open-mistral-nemo",
    "pixtral-large-latest",
    "voxtral-mini-2602",
    "voxtral-mini-latest",
    "voxtral-mini-realtime-2602",
    "voxtral-mini-realtime-latest",
    "voxtral-mini-transcribe-realtime-2602",
    "voxtral-mini-transcribe-realtime-latest",
    "voxtral-mini-tts-2603",
    "voxtral-mini-tts-latest",
    "voxtral-small-2507",
    "voxtral-small-latest",
    "zai-glm-5",
    "zai-glm-5-2",
    "zai-glm-5-3",
    "zai-glm-latest",
];

/// The fixed non-interactive command variables every provider command carries
/// (matching the landed external-agent environment: `PAGER`, `MANPAGER`,
/// `PIP_PROGRESS_BAR`, `TQDM_DISABLE`).
fn fixed_non_interactive() -> BTreeMap<String, String> {
    BTreeMap::from([
        ("PAGER".to_owned(), "cat".to_owned()),
        ("MANPAGER".to_owned(), "cat".to_owned()),
        ("PIP_PROGRESS_BAR".to_owned(), "0".to_owned()),
        ("TQDM_DISABLE".to_owned(), "1".to_owned()),
    ])
}

/// Strips a `provider/model` prefix, keeping the tail; a bare model name is
/// unchanged. Codex splits the prefix unconditionally (harbor-upstream
/// `run`); Claude Code keeps the full name on a custom base URL and
/// does not use this helper.
fn strip_provider_prefix(model: &str) -> String {
    model.rsplit('/').next().unwrap_or(model).to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn claude_code_pipes_the_instruction_and_binds_the_anthropic_variables() {
        let spec = build(
            ExternalAgentProvider::ClaudeCode,
            "https://model.example/v1",
            "hosted/org/claude-model",
            Some("ANTHROPIC_API_KEY"),
            None,
            "messages",
        )
        .expect("claude-code builds");
        assert_eq!(
            spec.invocation.output_kind,
            PublicOutputKind::ClaudeStreamJson
        );
        assert_eq!(&spec.invocation.argv[..2], ["sh", "-c"]);
        assert!(
            spec.invocation
                .assignments
                .starts_with("export PATH=\"$HOME/.local/bin:$PATH\"; ")
        );
        assert!(spec.invocation.argv[2].ends_with("instruction=\"$AIPERF_INSTRUCTION\"; unset AIPERF_INSTRUCTION; printf '%s' \"$instruction\" | claude --verbose --output-format=stream-json --print --permission-mode bypassPermissions"));
        assert_eq!(
            spec.environment["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"],
            "1"
        );
        assert_eq!(
            spec.environment["ANTHROPIC_BASE_URL"],
            "https://model.example/v1"
        );
        // A custom base URL keeps the full model name (harbor-upstream
        // `_resolved_model_name`): no provider-prefix strip.
        assert_eq!(
            spec.environment["ANTHROPIC_MODEL"],
            "hosted/org/claude-model"
        );
        assert_eq!(spec.environment["IS_SANDBOX"], "1");
        assert_eq!(
            spec.environment["ANTHROPIC_DEFAULT_SONNET_MODEL"],
            "hosted/org/claude-model"
        );
        assert_eq!(
            spec.environment["CLAUDE_CODE_SUBAGENT_MODEL"],
            "hosted/org/claude-model"
        );
        assert_eq!(
            spec.credential_env,
            BTreeMap::from([(
                "ANTHROPIC_API_KEY".to_owned(),
                "ANTHROPIC_API_KEY".to_owned()
            )])
        );
    }

    #[test]
    fn claude_code_delivers_an_oauth_bearer_token_under_the_auth_token_variable() {
        let spec = build(
            ExternalAgentProvider::ClaudeCode,
            "https://model.example/v1",
            "hosted/org/claude-model",
            None,
            Some("ANTHROPIC_AUTH_TOKEN"),
            "messages",
        )
        .expect("claude-code builds");
        assert_eq!(
            spec.credential_env,
            BTreeMap::from([(
                "ANTHROPIC_AUTH_TOKEN".to_owned(),
                "ANTHROPIC_AUTH_TOKEN".to_owned()
            )])
        );
    }

    #[test]
    fn codex_expands_the_instruction_and_binds_the_openai_variables() {
        let spec = build(
            ExternalAgentProvider::Codex,
            "https://model.example/v1",
            "org/model",
            Some("OPENAI_API_KEY"),
            None,
            "responses",
        )
        .expect("codex builds");
        assert_eq!(spec.invocation.output_kind, PublicOutputKind::Generic);
        assert_eq!(&spec.invocation.argv[..2], ["sh", "-c"]);
        assert!(
            spec.invocation
                .assignments
                .starts_with(path_setup(ExternalAgentProvider::Codex))
        );
        // The direct provider writes Harbor's `openai_base_url` shape.
        assert_eq!(
            spec.environment["AIPERF_CODEX_CONFIG"],
            "openai_base_url = \"https://model.example/v1\""
        );
        assert!(!spec.invocation.argv[2].contains("https://model.example/v1"));
        assert!(spec.invocation.argv[2].ends_with("codex exec --dangerously-bypass-approvals-and-sandbox --skip-git-repo-check --json -m 'model' --enable unified_exec -- \"$AIPERF_INSTRUCTION\" </dev/null"));
        assert_eq!(
            spec.environment["OPENAI_BASE_URL"],
            "https://model.example/v1"
        );
        assert_eq!(
            spec.credential_env,
            BTreeMap::from([("OPENAI_API_KEY".to_owned(), "OPENAI_API_KEY".to_owned())])
        );
    }

    #[test]
    fn codex_writes_the_chatgpt_auth_json_from_the_oauth_secret() {
        let spec = build(
            ExternalAgentProvider::Codex,
            "https://model.example/v1",
            "org/model",
            None,
            Some("CODEX_AUTH_JSON"),
            "responses",
        )
        .expect("codex builds");
        assert_eq!(
            spec.credential_env,
            BTreeMap::from([(
                "AIPERF_CODEX_AUTH_JSON".to_owned(),
                "CODEX_AUTH_JSON".to_owned()
            )])
        );
        assert!(
            spec.invocation
                .bootstrap
                .contains("umask 077; printf '%s' \"$AIPERF_CODEX_AUTH_JSON\"")
        );
        assert!(
            spec.invocation.bootstrap.contains(
                "ln -sf \"$AIPERF_CODEX_SECRETS_DIR/auth.json\" \"$CODEX_HOME/auth.json\""
            )
        );
        assert!(
            spec.invocation
                .bootstrap
                .contains("unset AIPERF_CODEX_AUTH_JSON")
        );
    }

    #[cfg(unix)]
    #[test]
    fn claude_shell_initializes_config_and_preserves_stdin_and_exit() {
        use std::os::unix::fs::PermissionsExt;

        let root = tempfile::tempdir().unwrap();
        let bin = root.path().join(".local/bin");
        let skills = root.path().join(".claude/skills");
        std::fs::create_dir_all(&bin).unwrap();
        std::fs::create_dir_all(&skills).unwrap();
        std::fs::write(skills.join("fixture"), "skill").unwrap();
        let claude = bin.join("claude");
        std::fs::write(&claude, "#!/bin/sh\nprintf '%s\\n' \"$CLAUDE_CONFIG_DIR\" \"$CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC\"\ncat > \"$HOME/prompt\"\nexit 23\n").unwrap();
        std::fs::set_permissions(&claude, std::fs::Permissions::from_mode(0o755)).unwrap();
        let spec = build(
            ExternalAgentProvider::ClaudeCode,
            "https://model.example",
            "model",
            None,
            None,
            "messages",
        )
        .expect("claude-code builds");
        let prompt = "fix 'quotes'\n$(not-a-command)";
        let output = std::process::Command::new("sh")
            .args(["-c", &spec.invocation.shell_fixture()])
            .envs(&spec.environment)
            .env("HOME", root.path())
            .env("PATH", "/usr/bin:/bin")
            .env(INSTRUCTION_VARIABLE, prompt)
            .output()
            .unwrap();
        assert_eq!(
            output.status.code(),
            Some(23),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        let mut lines = stdout.lines();
        let config = std::path::Path::new(lines.next().unwrap());
        assert_eq!(lines.next(), Some("1"));
        for directory in ["debug", "shell-snapshots", "statsig", "todos", "skills"] {
            assert!(config.join(directory).is_dir());
        }
        assert_eq!(
            std::fs::read_to_string(config.join("skills/fixture")).unwrap(),
            "skill"
        );
        assert_eq!(
            std::fs::read_to_string(root.path().join("prompt")).unwrap(),
            prompt
        );
        std::fs::remove_dir_all(config.parent().unwrap()).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn provider_runtime_config_failure_never_invokes_the_cli() {
        use std::os::unix::fs::PermissionsExt;

        let root = tempfile::tempdir().unwrap();
        for (name, script) in [
            ("mktemp", "#!/bin/sh\nexit 1\n"),
            // Required provider configuration permissions must remain fatal.
            ("chmod", "#!/bin/sh\nexit 1\n"),
            ("claude", "#!/bin/sh\ntouch \"$HOME/called\"\n"),
            ("codex", "#!/bin/sh\ntouch \"$HOME/called\"\n"),
            ("pi", "#!/bin/sh\ntouch \"$HOME/called\"\n"),
        ] {
            let path = root.path().join(name);
            std::fs::write(&path, script).unwrap();
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        for provider in [
            ExternalAgentProvider::ClaudeCode,
            ExternalAgentProvider::Codex,
        ] {
            let spec = build(
                provider,
                "https://model.example",
                "model",
                None,
                None,
                "messages",
            )
            .expect("the provider builds");
            let output = std::process::Command::new("sh")
                .args(["-c", &spec.invocation.shell_fixture()])
                .envs(&spec.environment)
                .env("HOME", root.path())
                .env("PATH", format!("{}:/usr/bin:/bin", root.path().display()))
                .output()
                .unwrap();
            assert!(!output.status.success());
            assert!(!root.path().join("called").exists());
        }
        // Pi needs a credential to build (Harbor's custom-endpoint rule), so
        // its shell-failure case carries one.
        let spec = build(
            ExternalAgentProvider::Pi,
            "https://model.example",
            "model",
            Some("PI_KEY"),
            None,
            "chat",
        )
        .expect("pi builds");

        let output = std::process::Command::new("sh")
            .args(["-c", &spec.invocation.shell_fixture()])
            .envs(&spec.environment)
            .env("HOME", root.path())
            .env("PATH", format!("{}:/usr/bin:/bin", root.path().display()))
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(!root.path().join("called").exists());
    }

    #[cfg(unix)]
    #[test]
    fn codex_shell_writes_endpoint_config_and_preserves_prompt_and_exit() {
        use std::os::unix::fs::PermissionsExt;

        let root = tempfile::tempdir().unwrap();
        let bin = root.path().join("bin");
        std::fs::create_dir(&bin).unwrap();
        let codex = bin.join("codex");
        std::fs::write(&codex, "#!/bin/sh\n[ -z \"${AIPERF_CODEX_CONFIG+x}\" ] && [ -z \"${AIPERF_CODEX_AUTH_JSON+x}\" ] || exit 99\nprintf '%s\\n' \"$CODEX_HOME\"\ncat \"$CODEX_HOME/config.toml\"\ncat \"$CODEX_HOME/auth.json\"\nfor arg; do printf '%s\\0' \"$arg\"; done > \"$HOME/args\"\nexit 127\n").unwrap();
        std::fs::set_permissions(&codex, std::fs::Permissions::from_mode(0o755)).unwrap();
        let endpoint = "https://model.example/v1/\"'\\\n\u{7f}";
        let prompt = "fix 'quotes'\n$(not-a-command)\n--not-a-flag";
        let key = "key'\"\\\nwith escaping";
        let spec = build(
            ExternalAgentProvider::Codex,
            endpoint,
            "org/model",
            Some("KEY"),
            None,
            "responses",
        )
        .expect("codex builds");
        let output = std::process::Command::new("sh")
            .args(["-c", &spec.invocation.shell_fixture()])
            .envs(&spec.environment)
            .env("HOME", root.path())
            .env("PATH", format!("{}:/usr/bin:/bin", bin.display()))
            .env(INSTRUCTION_VARIABLE, prompt)
            .env("OPENAI_API_KEY", key)
            .env("AIPERF_CODEX_AUTH_JSON", codex_auth_json(key))
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(127));
        let stdout = String::from_utf8(output.stdout).unwrap();
        let mut lines = stdout.lines();
        let home = lines.next().unwrap();
        // The direct arm writes Harbor's `openai_base_url` shape.
        let base_line = lines.next().unwrap();
        let config = base_line.strip_prefix("openai_base_url = ").unwrap();
        assert_eq!(serde_json::from_str::<String>(config).unwrap(), endpoint);
        let auth: serde_json::Value = serde_json::from_str(lines.next().unwrap()).unwrap();
        assert_eq!(auth["OPENAI_API_KEY"], key);
        let auth_path = std::fs::read_link(std::path::Path::new(home).join("auth.json")).unwrap();
        assert_eq!(
            std::fs::metadata(&auth_path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(
            std::fs::metadata(auth_path.parent().unwrap())
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o700
        );
        let args = std::fs::read(root.path().join("args")).unwrap();
        let args: Vec<_> = args
            .split(|byte| *byte == 0)
            .filter(|arg| !arg.is_empty())
            .collect();
        assert_eq!(args.last().copied(), Some(prompt.as_bytes()));
        assert_eq!(args[args.len() - 2], b"--");
        std::fs::remove_dir_all(std::path::Path::new(home).parent().unwrap()).unwrap();
    }

    #[test]
    fn a_keyless_endpoint_carries_no_credential() {
        let spec = build(
            ExternalAgentProvider::ClaudeCode,
            "https://keyless.example/v1",
            "org/model",
            None,
            None,
            "messages",
        )
        .expect("claude-code builds");
        assert!(spec.credential_env.is_empty());
    }

    #[test]
    fn the_provider_prefix_is_stripped_for_the_served_model_id() {
        assert_eq!(strip_provider_prefix("hosted/org/model"), "model");
        assert_eq!(strip_provider_prefix("model"), "model");
    }

    #[test]
    fn the_codex_model_is_shell_quoted_against_metacharacters() {
        let spec = build(
            ExternalAgentProvider::Codex,
            "https://model.example/v1",
            "org/mo'del",
            Some("OPENAI_API_KEY"),
            None,
            "responses",
        )
        .expect("codex builds");
        let command = spec.invocation.argv[2].as_str();
        assert!(
            command.contains(" -m 'mo'\\''del' "),
            "an embedded quote is escaped, not a shell break: {command}"
        );
        // The escaped form is a valid single POSIX shell word.
        assert_eq!(shell_quote("mo'del"), "'mo'\\''del'");
    }

    /// Harbor parity (harbor-upstream `36232c20`): the custom provider
    /// document, the referenced credential variable, and the
    /// `--provider/--model` invocation.
    #[test]
    fn pi_wires_the_harbor_endpoint_provider_and_the_referenced_key() {
        let spec = build(
            ExternalAgentProvider::Pi,
            "https://model.example/v1",
            "hosted_vllm/org/pi-model",
            Some("PI_HOST_KEY"),
            None,
            "chat",
        )
        .expect("pi builds");

        assert_eq!(&spec.invocation.argv[..2], ["sh", "-c"]);
        assert!(
            spec.invocation
                .assignments
                .starts_with(path_setup(ExternalAgentProvider::Pi))
        );
        // The endpoint is the A/B variable: it rides the models.json
        // environment carrier, never the argv.
        assert!(!spec.invocation.argv[2].contains("https://model.example/v1"));
        assert!(spec.invocation.argv[2].ends_with(
            "instruction=\"$AIPERF_INSTRUCTION\"; unset AIPERF_INSTRUCTION; \
             pi --print --mode json --session-dir \"$AIPERF_PROVIDER_ROOT/pi-sessions\" \
             $mcp_extension --provider harbor-endpoint --model 'org/pi-model' \"$instruction\" </dev/null \
             > \"$PI_CODING_AGENT_DIR/pi.stdout.jsonl\"; status=$?; \
             grep -v '\"type\":\"message_update\"' \"$PI_CODING_AGENT_DIR/pi.stdout.jsonl\" || true; \
             exit $status"
        ));
        // A recognized LiteLLM provider prefix (hosted_vllm) strips at the
        // first '/'; unrecognized prefixes and bare names pass through
        // unchanged (Harbor's `parse_model_name` via LiteLLM). The document
        // is asserted byte-for-byte against Harbor's `json.dumps(indent=2)`
        // rendering, not the builder's own output.
        assert_eq!(
            spec.environment["AIPERF_PI_MODELS_JSON"],
            r#"{
  "providers": {
    "harbor-endpoint": {
      "baseUrl": "https://model.example/v1",
      "apiKey": "$OPENAI_API_KEY",
      "api": "openai-completions",
      "models": [
        {
          "id": "org/pi-model"
        }
      ]
    }
  }
}
"#
        );
        let document: serde_json::Value =
            serde_json::from_str(&spec.environment["AIPERF_PI_MODELS_JSON"]).unwrap();
        let provider = &document["providers"]["harbor-endpoint"];
        assert_eq!(provider["baseUrl"], "https://model.example/v1");
        assert_eq!(provider["apiKey"], "$OPENAI_API_KEY");
        assert_eq!(provider["api"], "openai-completions");
        assert_eq!(provider["models"][0]["id"], "org/pi-model");
        assert_eq!(
            spec.credential_env,
            BTreeMap::from([("OPENAI_API_KEY".to_owned(), "PI_HOST_KEY".to_owned())])
        );
    }

    #[test]
    fn pi_maps_each_wire_dialect_to_harbors_api_style() {
        for (endpoint_id, api) in [
            ("chat", "openai-completions"),
            ("responses", "openai-responses"),
            ("messages", "anthropic-messages"),
        ] {
            let spec = build(
                ExternalAgentProvider::Pi,
                "http://127.0.0.1:8765/v1",
                "model",
                Some("PI_HOST_KEY"),
                None,
                endpoint_id,
            )
            .expect("pi builds");

            let document: serde_json::Value =
                serde_json::from_str(&spec.environment["AIPERF_PI_MODELS_JSON"]).unwrap();
            assert_eq!(
                document["providers"]["harbor-endpoint"]["api"], api,
                "{endpoint_id}"
            );
        }
        let error = build(
            ExternalAgentProvider::Pi,
            "http://127.0.0.1:8765/v1",
            "model",
            Some("PI_HOST_KEY"),
            None,
            "embeddings",
        )
        .expect_err("an unmappable dialect fails the build (validation refuses it first)");
        assert!(error.to_string().contains("model_api"), "{error}");
    }

    #[test]
    fn pi_refuses_keyless_and_bearer_endpoints() {
        let error = build(
            ExternalAgentProvider::Pi,
            "https://model.example/v1",
            "org/model",
            None,
            None,
            "chat",
        )
        .expect_err("Harbor refuses a keyless Pi custom endpoint");
        assert!(
            error
                .to_string()
                .contains("API-key environment-variable reference"),
            "{error}"
        );
        // A bearer credential has no Pi custom-provider carrier (it would
        // reach the wire as `x-api-key`): refused like the keyless form.
        let error = build(
            ExternalAgentProvider::Pi,
            "https://model.example/v1",
            "model",
            None,
            Some("PI_HOST_TOKEN"),
            "messages",
        )
        .expect_err("Harbor admits only an API-key reference for a custom endpoint");
        assert!(
            error
                .to_string()
                .contains("API-key environment-variable reference"),
            "{error}"
        );
        // A bare model label is the served id verbatim (no provider prefix to
        // split), matching Harbor's unresolved-name fall-through.
        let spec = build(
            ExternalAgentProvider::Pi,
            "https://model.example/v1",
            "model",
            Some("PI_HOST_KEY"),
            None,
            "messages",
        )
        .expect("pi builds");

        let document: serde_json::Value =
            serde_json::from_str(&spec.environment["AIPERF_PI_MODELS_JSON"]).unwrap();
        assert_eq!(
            document["providers"]["harbor-endpoint"]["models"][0]["id"],
            "model"
        );
    }

    /// The model-id rule reproduces LiteLLM 1.93.0's `get_llm_provider` (the
    /// designated Harbor revision's locked dependency): recognized provider
    /// prefixes strip through the first '/', everything else is verbatim.
    /// The cases are the parity-checked table.
    #[test]
    fn pi_model_id_follows_litellm_provider_recognition() {
        assert_eq!(pi_model_id("openai/gpt-4o"), "gpt-4o");
        assert_eq!(pi_model_id("hosted_vllm/Qwen/Qwen3-32B"), "Qwen/Qwen3-32B");
        assert_eq!(pi_model_id("vllm/org/model"), "org/model");
        // "hosted" and "meta-llama" (dash) are not LiteLLM provider names;
        // "ragflow" restores its prefix. The rest reach the generic split.
        assert_eq!(pi_model_id("hosted/org/pi-model"), "hosted/org/pi-model");
        assert_eq!(pi_model_id("ragflow/org/model"), "ragflow/org/model");
        assert_eq!(pi_model_id("github/org/model"), "org/model");
        assert_eq!(pi_model_id("bedrock_mantle/org/model"), "org/model");
        assert_eq!(pi_model_id("chatgpt/org/model"), "org/model");
        // Azure's catalog models keep the full slug; others strip.
        assert_eq!(
            pi_model_id("azure/mistral-large-latest"),
            "azure/mistral-large-latest"
        );
        assert_eq!(
            pi_model_id("azure/c4ai-aya-expanse-32b"),
            "azure/c4ai-aya-expanse-32b"
        );
        assert_eq!(
            pi_model_id("azure/mistral-large-2407"),
            "mistral-large-2407"
        );
        assert_eq!(
            pi_model_id("meta-llama/Llama-3.1-8B-Instruct"),
            "meta-llama/Llama-3.1-8B-Instruct"
        );
        assert_eq!(pi_model_id("haiku"), "haiku");
        assert_eq!(pi_model_id("model"), "model");
    }

    #[cfg(unix)]
    #[test]
    fn pi_shell_writes_the_models_document_and_preserves_prompt_and_exit() {
        use std::os::unix::fs::PermissionsExt;

        let root = tempfile::tempdir().unwrap();
        let bin = root.path().join("bin");
        std::fs::create_dir(&bin).unwrap();
        let pi = bin.join("pi");
        std::fs::write(&pi, "#!/bin/sh\nprintf '%s\\n' \"$PI_CODING_AGENT_DIR\"\ncat \"$PI_CODING_AGENT_DIR/models.json\"\nprintf '%s\\n' '{\"type\":\"message_update\",\"dropped\":true}'\nprintf 'carrier:%s\\n' \"${AIPERF_PI_MODELS_JSON+set}\"\nprintf 'carrier:%s\\n' \"${AIPERF_INSTRUCTION+set}\"\nfor arg; do printf '%s\\0' \"$arg\"; done > \"$HOME/args\"\nexit 41\n").unwrap();
        std::fs::set_permissions(&pi, std::fs::Permissions::from_mode(0o755)).unwrap();
        let endpoint = "https://model.example/v1/\"'\\\n";
        let prompt = "fix 'quotes'\n$(not-a-command)\n--not-a-flag";
        let spec = build(
            ExternalAgentProvider::Pi,
            endpoint,
            "org/pi'model",
            Some("PI_HOST_KEY"),
            None,
            "responses",
        )
        .expect("pi builds");

        let output = std::process::Command::new("sh")
            .args(["-c", &spec.invocation.shell_fixture()])
            .envs(&spec.environment)
            .env("HOME", root.path())
            .env("PATH", format!("{}:/usr/bin:/bin", bin.display()))
            .env(INSTRUCTION_VARIABLE, prompt)
            .output()
            .unwrap();
        assert_eq!(
            output.status.code(),
            Some(41),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        // The fake CLI's stdout is the config dir, the models.json content,
        // then one `carrier:` line per carrier variable, each empty when the
        // setup unset it before invoking the CLI.
        assert!(
            stdout.ends_with("carrier:\ncarrier:\n"),
            "both carrier variables unset before the CLI runs: {stdout}"
        );
        // The buffered filter drops per-token `message_update` deltas (Harbor's
        // `grep -v '"type":"message_update"'` shaping) while preserving the
        // CLI's own exit status (41 above).
        assert!(!stdout.contains("message_update"), "{stdout}");
        let config_dir = stdout.lines().next().unwrap();
        assert!(config_dir.ends_with("/pi"));
        // The document sits between the config-dir line and the carrier
        // markers.
        let rest = &stdout[config_dir.len() + 1..];
        let document: serde_json::Value =
            serde_json::from_str(rest[..rest.find("carrier:").unwrap()].trim_end()).unwrap();
        let provider = &document["providers"]["harbor-endpoint"];
        assert_eq!(provider["baseUrl"], endpoint);
        assert_eq!(provider["api"], "openai-responses");
        assert_eq!(provider["models"][0]["id"], "org/pi'model");
        // Harbor's permissions: the config directory is 0700, the
        // credential-referencing document 0600.
        let models_path = std::path::Path::new(config_dir).join("models.json");
        assert_eq!(
            std::fs::metadata(config_dir).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert_eq!(
            std::fs::metadata(&models_path)
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
        // The instruction reaches the CLI as the final positional argument,
        // and the shell-quoted model id dequotes intact.
        let args = std::fs::read(root.path().join("args")).unwrap();
        let args: Vec<_> = args
            .split(|byte| *byte == 0)
            .filter(|arg| !arg.is_empty())
            .collect();
        assert_eq!(args.last().copied(), Some(prompt.as_bytes()));
        assert_eq!(args[args.len() - 2], b"org/pi'model");
        std::fs::remove_dir_all(std::path::Path::new(config_dir).parent().unwrap()).unwrap();
    }

    #[test]
    fn pi_extension_flag_is_task_derived_not_filesystem_discovery() {
        let spec = build(
            ExternalAgentProvider::Pi,
            "http://localhost:8000/v1",
            "test-model",
            Some("PI_TEST_API_KEY"),
            None,
            "chat",
        )
        .unwrap();
        let command = spec.invocation.definition().join("\n");
        // A no-MCP task on a reused image with a stale mcp.json must not
        // enable the adapter (Harbor gates on `self.mcp_servers`).
        assert!(!command.contains("[ -f"), "{command}");
        // The flag comes from the registration carrier's presence before the
        // carrier is unset, and the extension path is the pinned adapter's.
        assert!(
            command.contains(
                "if [ -n \"${AIPERF_PI_MCP_CONFIG:-}\" ]; then\n    printf '%s\\n' \"$AIPERF_PI_MCP_CONFIG\" > \"$PI_CODING_AGENT_DIR/mcp.json\" && unset AIPERF_PI_MCP_CONFIG && mcp_extension=\"--extension /tmp/harbor-pi-mcp-adapter/node_modules/pi-mcp-adapter/index.ts\"\nfi"
            ),
            "{command}"
        );
        assert!(command.contains("mcp_extension= &&"), "{command}");
        assert!(
            command.contains(
                "pi --print --mode json --session-dir \"$AIPERF_PROVIDER_ROOT/pi-sessions\" $mcp_extension --provider"
            ),
            "{command}"
        );
    }

    #[test]
    fn skills_copy_groups_mkdir_with_cp_best_effort() {
        // Harbor groups `mkdir && cp || true`
        // (`_build_register_skills_command`): a usable CLI
        // with an authored skills directory must still run when $HOME is
        // unwritable, while the MCP config write stays fatal.
        for provider in [ExternalAgentProvider::Codex, ExternalAgentProvider::Pi] {
            let spec = build(
                provider,
                "http://localhost:8000/v1",
                "test-model",
                Some("PROVIDER_TEST_API_KEY"),
                None,
                "chat",
            )
            .unwrap();
            let command = spec.invocation.definition().join("\n");
            assert!(
                command.contains(
                    "(mkdir -p \"$HOME/.agents/skills\" && cp -r \"$AIPERF_SKILLS_DIR\"/* \"$HOME/.agents/skills/\" 2>/dev/null || true) && unset AIPERF_SKILLS_DIR"
                ),
                "{provider:?}: {command}"
            );
            assert!(
                !command.contains("mkdir -p \"$HOME/.agents/skills\" && (cp"),
                "{provider:?}: {command}"
            );
        }
    }

    #[test]
    fn claude_setup_consumes_the_registration_carriers() {
        // The setup consumes both registration carriers conditionally, so the
        // argv stays task-independent.
        let spec = build(
            ExternalAgentProvider::ClaudeCode,
            "https://model.example/v1",
            "model",
            None,
            None,
            "messages",
        )
        .expect("claude-code builds");
        assert!(
            spec.invocation
                .bootstrap
                .contains("cp -r \"$AIPERF_SKILLS_DIR\"/* \"$CLAUDE_CONFIG_DIR/skills/\"")
        );
        assert!(spec.invocation.bootstrap.contains(
            "printf '%s\\n' \"$AIPERF_CLAUDE_MCP_CONFIG\" > \"$CLAUDE_CONFIG_DIR/.claude.json\""
        ));
    }

    #[test]
    fn codex_setup_consumes_the_registration_carriers() {
        let spec = build(
            ExternalAgentProvider::Codex,
            "https://model.example/v1",
            "model",
            Some("OPENAI_API_KEY"),
            None,
            "responses",
        )
        .expect("codex builds");
        assert!(
            spec.invocation
                .bootstrap
                .contains(">> \"$CODEX_HOME/config.toml\"")
        );
        assert!(
            spec.invocation
                .bootstrap
                .contains("cp -r \"$AIPERF_SKILLS_DIR\"/* \"$HOME/.agents/skills/\"")
        );
    }

    #[test]
    fn pi_setup_consumes_the_registration_carriers() {
        // The setup writes mcp.json and the run loads the pinned adapter
        // extension only when the task authored servers (the registration
        // carrier's presence), keeping the argv task-independent.
        let spec = build(
            ExternalAgentProvider::Pi,
            "https://model.example/v1",
            "model",
            Some("PI_HOST_KEY"),
            None,
            "responses",
        )
        .expect("pi builds");
        assert!(
            spec.invocation
                .bootstrap
                .contains("cp -r \"$AIPERF_SKILLS_DIR\"/* \"$HOME/.agents/skills/\"")
        );
        assert!(spec.invocation.bootstrap.contains(
            "printf '%s\\n' \"$AIPERF_PI_MCP_CONFIG\" > \"$PI_CODING_AGENT_DIR/mcp.json\""
        ));
        assert!(spec.invocation.bootstrap.contains(
            "mcp_extension=\"--extension /tmp/harbor-pi-mcp-adapter/node_modules/pi-mcp-adapter/index.ts\""
        ));
    }
}
