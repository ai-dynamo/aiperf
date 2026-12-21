// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Task registration for the installed third-party CLI providers
//! (`agent.provider`): the capability gate (harbor-upstream `c3cc0d2`), the
//! public registration carriers — the authored `environment.mcp_servers`
//! documents and the `environment.skills_dir` path — and the run-time MCP
//! header resolution with its credential provenance. The provider
//! invocation itself (argv, endpoint environment, credential mapping) lives
//! in `aiperf-eval-external-agent`'s `provider` module, which consumes these
//! carriers.

use std::collections::{BTreeMap, BTreeSet};

use crate::capture::run_config::ExternalAgentProvider;
use crate::model::wire::mcp::{
    McpServerSpec, McpTransport, embedded_templates, is_bool_env_value, is_sensitive_env_key,
    is_sensitive_header_name, resolve_embedded_templates, sensitive_header_secrets,
};
use aiperf_workloads::agent::api::environment::SecretValue;

use crate::execution::environment::provider_setup::pi_mcp_adapter_version;

/// The public environment variable carrying the authored in-environment
/// skills directory (`environment.skills_dir`) to the provider setup, which
/// copies its contents into the CLI's skills configuration directory
/// (harbor-upstream `c3cc0d2`). Task content, not a credential.
pub const SKILLS_DIR_VARIABLE: &str = "AIPERF_SKILLS_DIR";

/// Claude Code's registration document carrier: the `mcpServers` JSON written
/// to `$CLAUDE_CONFIG_DIR/.claude.json` (harbor-upstream `c3cc0d2`). Header
/// values in the document are `${VAR}` references, never resolved credentials.
pub const CLAUDE_MCP_CONFIG_VARIABLE: &str = "AIPERF_CLAUDE_MCP_CONFIG";

/// Codex's registration carrier: the `[mcp_servers]` TOML fragment appended
/// to the generated `$CODEX_HOME/config.toml` (harbor-upstream `c3cc0d2`).
pub const CODEX_MCP_CONFIG_VARIABLE: &str = "AIPERF_CODEX_MCP_CONFIG";

/// Pi's registration carrier: the `mcp.json` document written into the
/// isolated config directory (harbor-upstream `c3cc0d2`).
pub const PI_MCP_CONFIG_VARIABLE: &str = "AIPERF_PI_MCP_CONFIG";

/// The deterministic MCP header variable prefix; values ride the secret
/// environment seam (see [`McpHeaderTemplate`]).
pub const MCP_HEADER_VARIABLE_PREFIX: &str = "AIPERF_MCP_AUTH_";

/// Whether a container variable is a public registration carrier — the exact
/// set the gateway override merges from the bind-time provider environment
/// (the task's authored registration is orthogonal to model routing,
/// harbor-upstream `c3cc0d2`; the original model
/// credentials are never part of it).
pub fn is_registration_carrier(variable: &str) -> bool {
    matches!(
        variable,
        SKILLS_DIR_VARIABLE
            | CLAUDE_MCP_CONFIG_VARIABLE
            | CODEX_MCP_CONFIG_VARIABLE
            | PI_MCP_CONFIG_VARIABLE
    )
}

/// One MCP HTTP header to resolve at run time through the secret environment
/// seam: the deterministic container variable and the authored `${VAR}`
/// template, never the value. The variable's `AUTH` infix keeps the shared
/// credential-name matcher redacting it — Harbor generates
/// `HARBOR_MCP_AUTH_<uuid>_<i>_<j>` (`c3cc0d2`) for
/// the same reason; AIPerf needs no per-agent uuid namespace (one trial per
/// container) and the comparability identity requires determinism.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct McpHeaderTemplate {
    /// Container variable the registration document references.
    pub variable: String,
    /// Server name, for diagnostics that must not carry the template.
    pub server: String,
    /// Header name, for the same diagnostics.
    pub header: String,
    /// Authored header value template (`${VAR}` / `${VAR:-default}` forms).
    pub template: String,
}

/// The deterministic container variable for one header
/// (`AIPERF_MCP_AUTH_<server index>_<header index>`).
fn mcp_header_variable(server_index: usize, header_index: usize) -> String {
    format!("AIPERF_MCP_AUTH_{server_index}_{header_index}")
}

/// The per-task provider registration: public environment additions (task
/// content only) plus the header templates the caller resolves through the
/// secret environment seam.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProviderTaskRegistration {
    /// Public environment additions, keyed by container variable name.
    pub environment: BTreeMap<String, String>,
    /// Authored header templates to resolve into container variables.
    pub header_templates: Vec<McpHeaderTemplate>,
}

/// A TOML basic string; JSON string escaping is TOML basic-string escaping
/// except for U+007F, which serde_json leaves raw and TOML forbids.
fn toml_basic_string(value: &str) -> String {
    serde_json::Value::String(value.to_owned())
        .to_string()
        .replace('\u{7f}', "\\u007f")
}

/// Claude Code's `mcpServers` document (harbor-upstream `c3cc0d2`):
/// `{"mcpServers": {name: entry}}` where a stdio
/// entry is `{type: "stdio", command, args}` and an HTTP entry is
/// `{type: "http"|"sse", url, headers?}` — Claude Code spells streamable-http
/// `http`, and header values reference the generated variables.
fn claude_mcp_config(servers: &[McpServerSpec]) -> (String, Vec<McpHeaderTemplate>) {
    let mut document = serde_json::Map::new();
    let mut templates = Vec::new();
    for (server_index, server) in servers.iter().enumerate() {
        let mut entry = serde_json::Map::new();
        match server.transport {
            McpTransport::Stdio => {
                entry.insert("type".to_owned(), "stdio".into());
                entry.insert(
                    "command".to_owned(),
                    server.command.clone().unwrap_or_default().into(),
                );
                entry.insert("args".to_owned(), server.args.clone().into());
            }
            _ => {
                let transport = match server.transport {
                    McpTransport::StreamableHttp => "http",
                    _ => "sse",
                };
                entry.insert("type".to_owned(), transport.into());
                entry.insert(
                    "url".to_owned(),
                    server.url.clone().unwrap_or_default().into(),
                );
                if !server.headers.is_empty() {
                    let mut headers = serde_json::Map::new();
                    for (header_index, (name, template)) in server.headers.iter().enumerate() {
                        let variable = mcp_header_variable(server_index, header_index);
                        templates.push(McpHeaderTemplate {
                            variable: variable.clone(),
                            server: server.name.clone(),
                            header: name.clone(),
                            template: template.clone(),
                        });
                        headers.insert(name.clone(), format!("${{{variable}}}").into());
                    }
                    entry.insert("headers".to_owned(), headers.into());
                }
            }
        }
        document.insert(server.name.clone(), entry.into());
    }
    let mut root = serde_json::Map::new();
    root.insert("mcpServers".to_owned(), document.into());
    // Key order is serde_json's sorted order rather than Harbor's insertion
    // order; the CLI parses the document, so the contract is structural.
    // `{:#}` is serde_json's pretty printer, identical to `to_string_pretty`.
    let document = format!("{:#}", serde_json::Value::Object(root));
    (document, templates)
}

/// Codex's `[mcp_servers]` TOML fragment (harbor-upstream `c3cc0d2`):
/// a stdio server is a `{command, args}` table; an HTTP
/// server is `{url}` plus an `env_http_headers` sub-table mapping each header
/// name to the environment variable holding its value.
fn codex_mcp_config(servers: &[McpServerSpec]) -> (String, Vec<McpHeaderTemplate>) {
    let mut document = String::new();
    let mut templates = Vec::new();
    for (server_index, server) in servers.iter().enumerate() {
        let name = toml_basic_string(&server.name);
        document.push_str(&format!("[mcp_servers.{name}]\n"));
        match server.transport {
            McpTransport::Stdio => {
                document.push_str(&format!(
                    "command = {}\n",
                    toml_basic_string(server.command.as_deref().unwrap_or_default())
                ));
                let args = server
                    .args
                    .iter()
                    .map(|argument| toml_basic_string(argument))
                    .collect::<Vec<_>>()
                    .join(", ");
                document.push_str(&format!("args = [{args}]\n"));
            }
            _ => {
                document.push_str(&format!(
                    "url = {}\n",
                    toml_basic_string(server.url.as_deref().unwrap_or_default())
                ));
                if !server.headers.is_empty() {
                    document.push_str(&format!("[mcp_servers.{name}.env_http_headers]\n"));
                    for (header_index, (header, template)) in server.headers.iter().enumerate() {
                        let variable = mcp_header_variable(server_index, header_index);
                        templates.push(McpHeaderTemplate {
                            variable: variable.clone(),
                            server: server.name.clone(),
                            header: header.clone(),
                            template: template.clone(),
                        });
                        document.push_str(&format!(
                            "{} = {}\n",
                            toml_basic_string(header),
                            toml_basic_string(&variable)
                        ));
                    }
                }
            }
        }
    }
    (document, templates)
}

/// Pi's `mcp.json` document (harbor-upstream `c3cc0d2`):
/// adapter settings plus `mcpServers` entries — stdio `{command, args}` or
/// HTTP `{url}`. Pi declares no `mcp_http_headers` capability, so
/// header-bearing servers never reach this builder (the capability gate
/// refuses them).
fn pi_mcp_config(servers: &[McpServerSpec]) -> String {
    let mut mcp_servers_document = serde_json::Map::new();
    for server in servers {
        let mut entry = serde_json::Map::new();
        match server.transport {
            McpTransport::Stdio => {
                entry.insert(
                    "command".to_owned(),
                    server.command.clone().unwrap_or_default().into(),
                );
                entry.insert("args".to_owned(), server.args.clone().into());
            }
            _ => {
                entry.insert(
                    "url".to_owned(),
                    server.url.clone().unwrap_or_default().into(),
                );
            }
        }
        mcp_servers_document.insert(server.name.clone(), entry.into());
    }
    let mut settings = serde_json::Map::new();
    settings.insert("hostConfigDiscovery".to_owned(), "off".into());
    settings.insert("notifyOnStartupConnect".to_owned(), false.into());
    settings.insert("scriptMode".to_owned(), false.into());
    let mut root = serde_json::Map::new();
    root.insert("settings".to_owned(), settings.into());
    root.insert("mcpServers".to_owned(), mcp_servers_document.into());
    // Key order is serde_json's sorted order rather than Harbor's insertion
    // order; the CLI parses the document, so the contract is structural.
    // `{:#}` is serde_json's pretty printer, identical to `to_string_pretty`.
    format!("{:#}", serde_json::Value::Object(root))
}

/// Builds the provider's registration for the task's authored MCP servers and
/// skills directory. [`check_task_registration_support`] gates the
/// combination first.
pub fn task_registration(
    provider: ExternalAgentProvider,
    mcp_servers: &[McpServerSpec],
    skills_dir: Option<&str>,
) -> ProviderTaskRegistration {
    let mut registration = ProviderTaskRegistration::default();
    if let Some(skills_dir) = skills_dir {
        registration
            .environment
            .insert(SKILLS_DIR_VARIABLE.to_owned(), skills_dir.to_owned());
    }
    if mcp_servers.is_empty() {
        return registration;
    }
    let (variable, (document, templates)) = match provider {
        ExternalAgentProvider::ClaudeCode => {
            (CLAUDE_MCP_CONFIG_VARIABLE, claude_mcp_config(mcp_servers))
        }
        ExternalAgentProvider::Codex => (CODEX_MCP_CONFIG_VARIABLE, codex_mcp_config(mcp_servers)),
        // Pi's document has no header arm, so it yields no
        // header templates.
        ExternalAgentProvider::Pi => (
            PI_MCP_CONFIG_VARIABLE,
            (pi_mcp_config(mcp_servers), Vec::new()),
        ),
    };
    registration
        .environment
        .insert(variable.to_owned(), document);
    registration.header_templates = templates;
    registration
}

/// Harbor's agent capability gate (`c3cc0d2`): the installed providers
/// register skills and MCP servers; Pi declares no `mcp_http_headers`
/// capability, so header-bearing servers are refused, and Pi's adapter arm
/// pins a supported Pi version range; an authored command registers neither.
pub fn check_task_registration_support(
    provider: Option<ExternalAgentProvider>,
    version: Option<&str>,
    mcp_servers: &[McpServerSpec],
    skills_dir: Option<&str>,
) -> Result<(), String> {
    match provider {
        Some(ExternalAgentProvider::ClaudeCode | ExternalAgentProvider::Codex) => Ok(()),
        Some(ExternalAgentProvider::Pi) => {
            if let Some(server) = mcp_servers.iter().find(|server| !server.headers.is_empty()) {
                return Err(format!(
                    "agent.provider: pi cannot forward HTTP MCP headers for server {:?} \
                     (Harbor's Pi declares no mcp_http_headers capability)",
                    server.name
                ));
            }
            if !mcp_servers.is_empty() {
                pi_mcp_adapter_version(version)
                    .map_err(|error| format!("agent.provider: {error}"))?;
            }
            Ok(())
        }
        None if !mcp_servers.is_empty() || skills_dir.is_some() => Err(
            "an authored agent command does not register environment.mcp_servers or \
             environment.skills_dir; select an installed provider (agent.provider)"
                .to_owned(),
        ),
        None => Ok(()),
    }
}

/// The resolved MCP header registration, mirroring Harbor's `MCPHeaderEnv`
/// (`c3cc0d2`).
pub struct McpHeaderResolution {
    /// Delivery map: generated carrier variable -> resolved header value
    /// (`MCPHeaderEnv.env`). Every carrier enters the container only through
    /// the secret environment seam; a carrier name is never secret by itself
    /// (Harbor excludes carrier keys from name-based inference).
    pub carriers: BTreeMap<String, SecretValue>,
    /// The exact credential set Harbor scrubs from persisted trial output
    /// (`MCPHeaderEnv.secrets` with its boolean-literal filter): raw values of
    /// sensitive-named template variables plus, for
    /// credential-named headers, the stripped composed value and the bare
    /// credential after any auth scheme. Public header values (a tenant id,
    /// a static numeral) are deliberately absent — retaining them would make
    /// ordinary text such as a version number redact (Harbor's test suite
    /// expects the tenant numeral NOT to become a global needle). Consumers
    /// seed live masking and diagnostic scrubbing from exactly this set.
    pub secrets: Vec<SecretValue>,
}

/// Resolves each header template against the host environment exactly as
/// Harbor's `resolve_mcp_header_env` (`c3cc0d2`):
/// `${VAR}`/`${VAR:-default}` expansion with a missing variable failing
/// before environment setup, and a resolved newline refused. Carriers enter
/// the container only through the secret environment seam; `secrets` is the
/// diagnostic provenance retained for live masking and output scrubbing.
pub fn resolve_mcp_header_templates(
    templates: &[McpHeaderTemplate],
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<McpHeaderResolution, String> {
    let mut carriers = BTreeMap::new();
    let mut secrets = BTreeSet::new();
    for header in templates {
        // Harbor's `get_header_env` retains each referenced sensitive-named
        // variable's raw value, independent of the
        // header's own name.
        for template in embedded_templates(&header.template).map_err(|error| {
            format!(
                "MCP server {:?} header {:?}: {error}",
                header.server, header.header
            )
        })? {
            if let Some(value) = lookup(&template.name)
                && !value.is_empty()
                && is_sensitive_env_key(&template.name)
            {
                secrets.insert(value);
            }
        }
        let value = resolve_embedded_templates(&header.template, &lookup).map_err(|error| {
            format!(
                "MCP server {:?} header {:?}: {error}",
                header.server, header.header
            )
        })?;
        if value.contains(['\r', '\n']) {
            return Err(format!(
                "MCP server {:?} header {:?} must not contain newlines",
                header.server, header.header
            ));
        }
        if is_sensitive_header_name(&header.header) {
            secrets.extend(sensitive_header_secrets(&value));
        }
        carriers.insert(header.variable.clone(), SecretValue::new(value));
    }
    // Harbor's boolean-literal rule: a boolean-looking literal never becomes a scrub needle.
    secrets.retain(|secret| !is_bool_env_value(secret));
    Ok(McpHeaderResolution {
        carriers,
        secrets: secrets.into_iter().map(SecretValue::new).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mcp_servers_fixture() -> Vec<McpServerSpec> {
        vec![
            McpServerSpec {
                name: "docs".to_owned(),
                transport: McpTransport::Sse,
                url: Some("https://mcp.example/sse".to_owned()),
                command: None,
                args: Vec::new(),
                headers: BTreeMap::new(),
            },
            McpServerSpec {
                name: "tools".to_owned(),
                transport: McpTransport::StreamableHttp,
                url: Some("https://mcp.example/http".to_owned()),
                command: None,
                args: Vec::new(),
                headers: BTreeMap::from([(
                    "Authorization".to_owned(),
                    "Bearer ${MCP_TOKEN}".to_owned(),
                )]),
            },
            McpServerSpec {
                name: "local".to_owned(),
                transport: McpTransport::Stdio,
                url: None,
                command: Some("mcp-serve".to_owned()),
                args: vec!["--quiet".to_owned()],
                headers: BTreeMap::new(),
            },
        ]
    }

    #[test]
    fn claude_registration_writes_user_scoped_mcp_servers_and_copies_skills() {
        let registration = task_registration(
            ExternalAgentProvider::ClaudeCode,
            &mcp_servers_fixture(),
            Some("/skills"),
        );
        assert_eq!(registration.environment[SKILLS_DIR_VARIABLE], "/skills");
        let document: serde_json::Value =
            serde_json::from_str(&registration.environment[CLAUDE_MCP_CONFIG_VARIABLE]).unwrap();
        let servers = &document["mcpServers"];
        assert_eq!(
            servers["docs"],
            serde_json::json!({"type": "sse", "url": "https://mcp.example/sse"})
        );
        // Claude Code spells streamable-http `http`; the header references
        // the generated variable, never the credential (harbor-upstream
        // `c3cc0d2`).
        assert_eq!(
            servers["tools"],
            serde_json::json!({
                "type": "http",
                "url": "https://mcp.example/http",
                "headers": {"Authorization": "${AIPERF_MCP_AUTH_1_0}"},
            })
        );
        assert_eq!(
            servers["local"],
            serde_json::json!({"type": "stdio", "command": "mcp-serve", "args": ["--quiet"]})
        );
        assert_eq!(registration.header_templates.len(), 1);
        assert_eq!(
            registration.header_templates[0].template,
            "Bearer ${MCP_TOKEN}"
        );
    }

    #[test]
    fn codex_registration_merges_mcp_servers_into_the_config_and_copies_skills() {
        let registration = task_registration(
            ExternalAgentProvider::Codex,
            &mcp_servers_fixture(),
            Some("/skills"),
        );
        // harbor-upstream `c3cc0d2`:
        // stdio servers as {command, args}, HTTP servers as {url} with
        // env_http_headers naming the variable that holds each value.
        assert_eq!(
            registration.environment[CODEX_MCP_CONFIG_VARIABLE],
            concat!(
                "[mcp_servers.\"docs\"]\nurl = \"https://mcp.example/sse\"\n",
                "[mcp_servers.\"tools\"]\nurl = \"https://mcp.example/http\"\n",
                "[mcp_servers.\"tools\".env_http_headers]\n\"Authorization\" = \"AIPERF_MCP_AUTH_1_0\"\n",
                "[mcp_servers.\"local\"]\ncommand = \"mcp-serve\"\nargs = [\"--quiet\"]\n",
            )
        );
    }

    #[test]
    fn pi_copies_skills_and_registers_mcp_servers_through_the_adapter() {
        let servers = vec![
            McpServerSpec {
                name: "docs".to_owned(),
                transport: McpTransport::Sse,
                url: Some("https://mcp.example/sse".to_owned()),
                command: None,
                args: Vec::new(),
                headers: BTreeMap::new(),
            },
            McpServerSpec {
                name: "local".to_owned(),
                transport: McpTransport::Stdio,
                url: None,
                command: Some("mcp-serve".to_owned()),
                args: vec!["--quiet".to_owned()],
                headers: BTreeMap::new(),
            },
        ];
        let registration = task_registration(ExternalAgentProvider::Pi, &servers, Some("/skills"));
        assert_eq!(registration.environment[SKILLS_DIR_VARIABLE], "/skills");
        // harbor-upstream `c3cc0d2`: settings plus
        // `mcpServers` — stdio `{command, args}`, HTTP `{url}`, no headers.
        let document: serde_json::Value =
            serde_json::from_str(&registration.environment[PI_MCP_CONFIG_VARIABLE]).unwrap();
        assert_eq!(
            document["settings"],
            serde_json::json!({
                "hostConfigDiscovery": "off",
                "notifyOnStartupConnect": false,
                "scriptMode": false,
            })
        );
        assert_eq!(
            document["mcpServers"]["docs"],
            serde_json::json!({"url": "https://mcp.example/sse"})
        );
        assert_eq!(
            document["mcpServers"]["local"],
            serde_json::json!({"command": "mcp-serve", "args": ["--quiet"]})
        );
        assert!(registration.header_templates.is_empty());
    }

    #[test]
    fn registration_support_gate_matches_harbor_capabilities() {
        let servers = mcp_servers_fixture();
        // Claude Code and Codex register servers and skills (`c3cc0d2`
        // capabilities: skills + mcp_servers + mcp_http_headers).
        for provider in [
            ExternalAgentProvider::ClaudeCode,
            ExternalAgentProvider::Codex,
        ] {
            check_task_registration_support(Some(provider), None, &servers, Some("/skills"))
                .unwrap_or_else(|error| panic!("{provider:?}: {error}"));
        }
        // Pi registers servers through the adapter arm (an unset version pins
        // the adapter default) and provisions skills.
        check_task_registration_support(
            Some(ExternalAgentProvider::Pi),
            None,
            &[],
            Some("/skills"),
        )
        .unwrap();
        check_task_registration_support(
            Some(ExternalAgentProvider::Pi),
            Some("0.85.1"),
            &servers[..1],
            None,
        )
        .unwrap();
        // Pi declares no mcp_http_headers capability — the fixture's second
        // server bears a header.
        let error =
            check_task_registration_support(Some(ExternalAgentProvider::Pi), None, &servers, None)
                .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("cannot forward HTTP MCP headers"),
            "{error}"
        );
        // The adapter range excludes out-of-range, unparseable and `latest`
        // pins — the range gate applies only when the task
        // declares servers, so the negative cases use the headerless one.
        for version in ["0.84.0", "0.86.0", "latest", "not-a-version"] {
            let error = check_task_registration_support(
                Some(ExternalAgentProvider::Pi),
                Some(version),
                &servers[..1],
                None,
            )
            .unwrap_err();
            assert!(
                error.to_string().contains(">=0.84.1,<0.86.0"),
                "{version}: {error}"
            );
        }
        // An authored command registers neither.
        let error = check_task_registration_support(None, None, &[], Some("/skills")).unwrap_err();
        assert!(
            error.to_string().contains("authored agent command"),
            "{error}"
        );
        check_task_registration_support(None, None, &[], None).unwrap();
    }

    #[test]
    fn mcp_header_resolution_uses_the_host_environment_and_stays_secret() {
        let registration = task_registration(
            ExternalAgentProvider::ClaudeCode,
            &[McpServerSpec {
                name: "tools".to_owned(),
                transport: McpTransport::Sse,
                url: Some("https://mcp.example/sse".to_owned()),
                command: None,
                args: Vec::new(),
                headers: BTreeMap::from([
                    ("Authorization".to_owned(), "Bearer ${MCP_TOKEN}".to_owned()),
                    ("X-Trace".to_owned(), "t-${TRACE:-none}".to_owned()),
                ]),
            }],
            None,
        );
        let resolved =
            resolve_mcp_header_templates(&registration.header_templates, |name| match name {
                "MCP_TOKEN" => Some("s3cret".to_owned()),
                _ => None,
            })
            .unwrap();
        assert_eq!(
            resolved.carriers["AIPERF_MCP_AUTH_0_0"].exposed(),
            "Bearer s3cret"
        );
        assert_eq!(resolved.carriers["AIPERF_MCP_AUTH_0_1"].exposed(), "t-none");
        // A missing variable without a default fails before provisioning
        // (Harbor resolves `mcp_header_env` before environment setup).
        // (`err().expect`, not `unwrap_err`: the resolution's carriers hold
        // secret values, so it deliberately has no `Debug`.)
        let error = resolve_mcp_header_templates(&registration.header_templates, |_| None)
            .err()
            .expect("a missing variable without a default fails");
        assert!(error.to_string().contains("MCP_TOKEN"), "{error}");
        // A resolved newline is refused (`resolve_mcp_header_env`).
        let error =
            resolve_mcp_header_templates(&registration.header_templates, |name| match name {
                "MCP_TOKEN" => Some("has\nnewline".to_owned()),
                _ => None,
            })
            .err()
            .expect("a resolved newline is refused");
        assert!(
            error.to_string().contains("must not contain newlines"),
            "{error}"
        );
    }

    #[test]
    fn mcp_header_provenance_retains_bare_credentials_not_public_values() {
        let registration = task_registration(
            ExternalAgentProvider::ClaudeCode,
            &[McpServerSpec {
                name: "tools".to_owned(),
                transport: McpTransport::StreamableHttp,
                url: Some("https://mcp.example/mcp".to_owned()),
                command: None,
                args: Vec::new(),
                headers: BTreeMap::from([
                    // Sensitive-named variable under a credential header: both
                    // the raw reference and the stripped atom are retained.
                    ("Authorization".to_owned(), "Bearer ${MCP_TOKEN}".to_owned()),
                    // Public header with a public reference: delivered but
                    // never a redaction needle (Harbor's test suite expects
                    // the tenant numeral not to redact version-like text).
                    ("X-Tenant".to_owned(), "${TENANT_ID}".to_owned()),
                    ("X-Static".to_owned(), "1".to_owned()),
                    // A boolean-looking literal under a sensitive name is
                    // filtered by Harbor's boolean-literal rule.
                    ("X-Auth-Mode".to_owned(), "${AUTH_MODE}".to_owned()),
                ]),
            }],
            None,
        );
        let resolved =
            resolve_mcp_header_templates(&registration.header_templates, |name| match name {
                "MCP_TOKEN" => Some("sk-live-token".to_owned()),
                "TENANT_ID" => Some("1".to_owned()),
                "AUTH_MODE" => Some("yes".to_owned()),
                _ => None,
            })
            .unwrap();
        // Delivery is intact for every header, public ones included (headers
        // iterate in authored-map order: Authorization, X-Auth-Mode,
        // X-Static, X-Tenant).
        assert_eq!(
            resolved.carriers["AIPERF_MCP_AUTH_0_0"].exposed(),
            "Bearer sk-live-token"
        );
        assert_eq!(resolved.carriers["AIPERF_MCP_AUTH_0_1"].exposed(), "yes");
        assert_eq!(resolved.carriers["AIPERF_MCP_AUTH_0_2"].exposed(), "1");
        assert_eq!(resolved.carriers["AIPERF_MCP_AUTH_0_3"].exposed(), "1");
        // Provenance holds exactly the credential spellings: the composed
        // value, the bare atom after the scheme, and the raw referenced value
        // (deduplicated, deterministically ordered). Public numerals and
        // boolean literals are absent.
        let secrets: Vec<&str> = resolved
            .secrets
            .iter()
            .map(|secret| secret.exposed())
            .collect();
        assert_eq!(secrets, ["Bearer sk-live-token", "sk-live-token"]);
    }
}
