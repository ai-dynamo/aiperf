// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Harbor installed-provider setup, before the agent workspace baseline
//! (Claude Code and Codex at `bf991e4903`; Pi at `36232c20`).

use std::cmp::Ordering;
use std::time::Duration;

use crate::capture::provider_version;
use crate::capture::run_config::ExternalAgentProvider;
use crate::capture::shell::shell_quote;
use aiperf_core::clock::Clock;
use serde::{Deserialize, Serialize};

use crate::execution::{Deadline, task_runtime::TaskRuntime};
use crate::model::wire::task::protocol::CommandPurpose;
use crate::model::wire::task::runtime::{
    CommandState, SettlementCause, TaskCommandContext, TaskRuntimeError,
};

/// Harbor's default setup budget, independent of the agent wall.
const SETUP_TIMEOUT: Duration = Duration::from_secs(360);

const OUTPUT_CAP: usize = 8 * 1024;
const SETUP_PROCEDURE: &str = "harbor-installed-setup-bf991e4903-v2";

fn elapsed_ns(clock: &dyn Clock, started: i64) -> u64 {
    u64::try_from(clock.now_ns().saturating_sub(started)).unwrap_or(0)
}

fn output_tail(bytes: &[u8]) -> String {
    let mut start = bytes.len().saturating_sub(OUTPUT_CAP);
    while start < bytes.len() && bytes[start] & 0xc0 == 0x80 {
        start += 1;
    }
    String::from_utf8_lossy(&bytes[start..]).into_owned()
}

/// Recorded setup provenance, retained on failures as well as success.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ProviderSetupRecord {
    /// Installed provider.
    pub provider: ExternalAgentProvider,
    /// Authored version or channel; absent follows Harbor's current default.
    pub requested_version: Option<String>,
    /// Observed CLI version, never inferred from the requested pin.
    pub installed_version: Option<String>,
    /// Task-authored agent network; setup never widens it.
    pub network: String,
    /// Total setup time under the injected clock.
    pub wall_time_ns: u64,
    /// Commands in execution order, including failed probes.
    pub commands: Vec<SetupCommand>,
    /// Content-free failure reason; absent only on success.
    pub failure: Option<String>,
}

/// A bounded setup command and its result. Setup receives no model credential.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SetupCommand {
    /// Command purpose.
    pub name: String,
    /// Explicit exec argv (versions and discovered paths are shell quoted).
    pub argv: Vec<String>,
    /// Resolved numeric task UID, or `root` for explicitly root setup operations.
    /// Absent when identity resolution failed; never authorizes an identity fallback.
    pub user: Option<String>,
    /// Authenticated exit status; absent on runtime failure.
    pub exit_code: Option<i32>,
    /// Content-free runtime error category; raw exception text may contain secrets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_error: Option<String>,
    /// Content-free settlement failure category, retained beside the primary error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cleanup_error: Option<String>,
    /// Bounded stdout tail.
    pub stdout: String,
    /// Bounded stderr tail.
    pub stderr: String,
    /// Whether record retention clipped either stream.
    pub output_truncated: bool,
}

/// Shared task setup inputs. No model credential crosses this boundary.
/// Setup runs as Harness before the trial activates Agent admission.
pub struct TaskSetupTarget<'a> {
    /// The guarded, Harness-ready task runtime.
    pub task: &'a TaskRuntime,
    /// The runtime's worker clock.
    pub clock: std::rc::Rc<dyn Clock>,
    /// Authored network policy, retained as setup provenance.
    pub network: &'a str,
    /// Explicit resolved setup budget; absent uses Harbor's default.
    pub timeout: Option<Duration>,
}

struct SetupRunner<'a, 'b> {
    target: &'a TaskSetupTarget<'b>,
    root_context: Result<TaskCommandContext, TaskRuntimeError>,
    started: i64,
}

impl SetupRunner<'_, '_> {
    fn user(&self) -> Option<String> {
        self.target
            .task
            .command_context()
            .ok()
            .map(|cx| cx.uid.to_string())
    }

    fn elapsed_ns(&self) -> u64 {
        elapsed_ns(self.target.clock.as_ref(), self.started)
    }
}

/// Restores install-time executable discovery in every fresh provider shell.
pub fn path_setup(provider: ExternalAgentProvider) -> &'static str {
    match provider {
        ExternalAgentProvider::ClaudeCode => "export PATH=\"$HOME/.local/bin:$PATH\"; ",
        // Codex and Pi install through nvm (harbor-upstream at `36232c20`, whose
        // version command is `. ~/.nvm/nvm.sh; pi --version`).
        ExternalAgentProvider::Codex | ExternalAgentProvider::Pi => {
            "if [ -s \"$HOME/.nvm/nvm.sh\" ]; then export NVM_DIR=\"$HOME/.nvm\"; . \"$NVM_DIR/nvm.sh\" || true; fi; "
        }
    }
}

fn executable(provider: ExternalAgentProvider) -> &'static str {
    match provider {
        ExternalAgentProvider::ClaudeCode => "claude",
        ExternalAgentProvider::Codex => "codex",
        ExternalAgentProvider::Pi => "pi",
    }
}

/// Harbor's parsed version, preserving prerelease suffixes rather than silently
/// treating a prerelease as the final release with the same numeric components.
fn parse_version(provider: ExternalAgentProvider, output: &str) -> Option<String> {
    // Harbor parses Pi's version as the output's last line verbatim
    // (harbor-upstream `36232c20`'s parse-version: `pi --version`
    // prints nvm/banner noise before the version), so Pi scans last line
    // first; the other providers scan from the top. Unlike Harbor's verbatim
    // last line, the line must still be release-shaped here — the same
    // deliberate hardening the other providers get (a trailing npm notice
    // would otherwise be recorded as the observed version).
    let parse = |line: &str| {
        let line = line.trim();
        let line = match provider {
            ExternalAgentProvider::Codex => line.strip_prefix("codex-cli ").unwrap_or(line),
            ExternalAgentProvider::ClaudeCode => line.strip_prefix("claude ").unwrap_or(line),
            ExternalAgentProvider::Pi => line,
        };
        let word = line.split_whitespace().next()?;
        let suffix = line[word.len()..].trim();
        if !suffix.is_empty()
            && !(provider == ExternalAgentProvider::ClaudeCode && suffix == "(Claude Code)")
        {
            return None;
        }
        provider_version::release(word).map(str::to_owned)
    };
    if provider == ExternalAgentProvider::Pi {
        output.lines().rev().find_map(parse)
    } else {
        output.lines().find_map(parse)
    }
}

/// The release an authored pin actually installs and the CLI reports: npm
/// resolves exact pins through `semver.clean(wanted, { loose: true })`
/// (`npm-pick-manifest` `lib/index.js:112`; `node-semver`
/// `functions/clean.js` trims, strips a leading `=`/`v` run, then parses and
/// re-serializes). The loose parse numberifies release components and numeric
/// prerelease identifiers (`classes/semver.js:43-46,62-75`) and drops build
/// metadata, so `npm install pkg@00.085.01+local` installs and prints
/// `0.85.1` — comparing the literal pin would falsely reject the installed
/// CLI. A partial pin (`0.85`) is an npm range rather than an exact release
/// and carries no exact expectation here.
fn expected_installed_release(pin: &str) -> Option<String> {
    let pin = pin.trim();
    let pin = pin.trim_start_matches(['=', 'v']);
    let pin = pin.split_once('+').map_or(pin, |(base, _)| base);
    let (core, prerelease) = pin
        .split_once('-')
        .map_or((pin, None), |(core, pre)| (core, Some(pre)));
    let components: Option<Vec<String>> = core.split('.').map(normalized_decimal).collect();
    let mut normalized = components?.join(".");
    if let Some(prerelease) = prerelease {
        let identifiers: Vec<String> = prerelease
            .split('.')
            .map(|identifier| {
                if identifier.bytes().all(|b| b.is_ascii_digit()) {
                    normalized_decimal(identifier).unwrap_or_else(|| identifier.to_owned())
                } else {
                    identifier.to_owned()
                }
            })
            .collect();
        normalized.push('-');
        normalized.push_str(&identifiers.join("."));
    }
    provider_version::release(&normalized).map(str::to_owned)
}

/// Root dependency installation with Harbor's package names and presence
/// probes. The curl/bash probes are the shared floor (the nvm installer runs
/// under bash); node/npm probes cover Claude's apk path and Codex's musl
/// fallback. Pi's upstream ensures curl only (harbor-upstream `36232c20`'s
/// install `ensure_system_dependencies(("curl",))`) and its Node
/// arrives through nvm, so it takes the floor without the node/npm probes.
pub fn dependencies(provider: ExternalAgentProvider) -> String {
    // Keeping node/npm in the extra position preserves the Claude Code and
    // Codex scripts byte-for-byte.
    let node_npm = match provider {
        ExternalAgentProvider::Pi => "",
        _ => "node:nodejs:nodejs:nodejs npm:npm:npm:npm ",
    };
    let extra = match provider {
        ExternalAgentProvider::ClaudeCode => "pgrep:procps:procps-ng:procps",
        ExternalAgentProvider::Codex => "rg:ripgrep:ripgrep:ripgrep",
        ExternalAgentProvider::Pi => "",
    };
    format!(
        r#"set -eu
manager=''
for candidate in apt-get dnf yum apk; do
    if command -v "$candidate" >/dev/null 2>&1; then manager=$candidate; break; fi
done
if [ -z "$manager" ]; then printf '%s\n' 'No supported package manager; trying existing dependencies' >&2; exit 0; fi
packages=''
for dependency in curl:curl:curl:curl bash:bash:bash:bash {node_npm}{extra}; do
    probe=${{dependency%%:*}}; names=${{dependency#*:}}
    if command -v "$probe" >/dev/null 2>&1; then continue; fi
    apt=${{names%%:*}}; names=${{names#*:}}; rpm=${{names%%:*}}; apk=${{names#*:}}
    case "$manager" in apt-get) package=$apt;; apk) package=$apk;; *) package=$rpm;; esac
    packages="$packages $package"
done
if [ -n "$packages" ]; then
    case "$manager" in
        apt-get) DEBIAN_FRONTEND=noninteractive apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y $packages;;
        apk) apk add --no-cache $packages;;
        *) "$manager" install -y $packages;;
    esac
fi"#
    )
}

/// Harbor's pinned Pi MCP adapter package and its supported Pi range
/// (harbor-upstream `c3cc0d2`).
const PI_MCP_ADAPTER_PACKAGE: &str = "pi-mcp-adapter@2.34.0";
const PI_MCP_ADAPTER_DEFAULT_PI_VERSION: &str = "0.85.1";

/// The adapter's install prefix in the task container (harbor-upstream
/// `c3cc0d2`'s remote-adapter-dir constant); the run side loads
/// `<dir>/node_modules/pi-mcp-adapter/index.ts` as the `--extension`.
pub const PI_MCP_ADAPTER_DIR: &str = "/tmp/harbor-pi-mcp-adapter";

/// One PEP 440 numeric component as a normalized decimal string (leading
/// zeros stripped, empty meaning zero). Python's `packaging` uses arbitrary
/// precision integers, so a component larger than `u64::MAX` (for example
/// `0.85.1.18446744073709551616`) is still a valid version; the string form
/// keeps the range check exact without a bignum dependency (the workspace's
/// `pep440_rs` stores release components as `u64` and cannot).
fn normalized_decimal(part: &str) -> Option<String> {
    if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let trimmed = part.trim_start_matches('0');
    Some(if trimmed.is_empty() {
        "0".to_owned()
    } else {
        trimmed.to_owned()
    })
}

/// Numeric comparison of normalized decimal strings: length first, then
/// lexicographic.
fn cmp_decimal(a: &str, b: &str) -> std::cmp::Ordering {
    a.len().cmp(&b.len()).then_with(|| a.cmp(b))
}

/// Parses the PEP 440 fields the adapter range needs, in the same acceptance
/// shape as [`pi_package`]; anything not PEP 440 returns `None` (Harbor's
/// `InvalidVersion` fall-through, which the MCP arm turns into a hard error).
/// Epoch and release components are normalized
/// decimal strings (arbitrary precision, as `packaging`).
fn pep440_release_fields(version: &str) -> Option<(String, Vec<String>, bool, bool)> {
    let version = version.trim();
    let version = version.strip_prefix(['v', 'V']).unwrap_or(version);
    let (version, epoch) = match version.split_once('!') {
        Some((epoch, rest)) => (rest, normalized_decimal(epoch)?),
        None => (version, "0".to_owned()),
    };
    let (version, local) = match version.split_once('+') {
        Some((rest, local)) => (rest, Some(local)),
        None => (version, None),
    };
    if let Some(local) = local {
        let valid = !local.is_empty()
            && local
                .split(['-', '.', '_'])
                .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_alphanumeric()));
        if !valid {
            return None;
        }
    }
    let end = version
        .char_indices()
        .find(|(i, c)| {
            *c == '-'
                || *c == '_'
                || c.is_ascii_alphabetic()
                || (*c == '.'
                    && version[*i + 1..]
                        .chars()
                        .next()
                        .is_some_and(|n| !n.is_ascii_digit()))
        })
        .map(|(i, _)| i)
        .unwrap_or(version.len());
    let release: Option<Vec<String>> = version[..end].split('.').map(normalized_decimal).collect();
    let release = release?;
    if release.is_empty() {
        return None;
    }
    let mut suffix = &version[end..];
    let mut has_pre = false;
    let mut has_post = false;
    let mut has_dev = false;
    while !suffix.is_empty() {
        let had_dash = suffix.starts_with('-');
        let after_sep = suffix.strip_prefix(['-', '.', '_']).unwrap_or(suffix);
        let alpha = after_sep
            .bytes()
            .take_while(|b| b.is_ascii_alphabetic())
            .count();
        let run = &after_sep[..alpha];
        let run_lower = run.to_ascii_lowercase();
        let known = [
            "preview", "alpha", "beta", "post", "pre", "dev", "rev", "rc", "a", "b", "c", "r",
        ];
        let marker = known
            .iter()
            .filter(|m| run_lower.starts_with(**m))
            .max_by_key(|m| m.len())
            .copied()
            .unwrap_or("");
        let after_marker = &after_sep[marker.len()..];
        // A named marker permits one `[-._]` before its number (`post-1`);
        // packaging's implicit post-release is exactly `-N` — a single dash
        // directly before the digits — so `--1`, `-_1` and `-.1` are invalid
        // (`packaging.version.VERSION_PATTERN`'s `-(?P<postN1>[0-9]+)`).
        let rest = if marker.is_empty() {
            after_marker
        } else {
            after_marker
                .strip_prefix(['-', '.', '_'])
                .unwrap_or(after_marker)
        };
        let digits = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
        let next = &rest[digits..];
        match marker {
            "a" | "alpha" | "b" | "beta" | "c" | "rc" | "pre" | "preview"
                if !has_pre && !has_post && !has_dev =>
            {
                has_pre = true;
            }
            "dev" if !has_dev => {
                has_dev = true;
            }
            "post" | "rev" | "r" if !has_post && !has_dev => {
                has_post = true;
            }
            // `-1`: an implicit post-release.
            "" if had_dash && digits > 0 && !has_post && !has_dev => {
                has_post = true;
            }
            _ => return None,
        }
        suffix = next;
    }
    Some((epoch, release, has_pre, has_dev))
}

/// Harbor's Pi MCP adapter version gate (harbor-upstream `c3cc0d2`): with
/// task MCP servers an unset version pins the
/// adapter-default Pi, and an explicit version must parse as PEP 440 and sit
/// in `>=0.84.1,<0.86.0`; pre/dev segments never satisfy the range, matching
/// `packaging.SpecifierSet`'s default prerelease exclusion, while post and
/// local segments keep their release's membership.
pub fn pi_mcp_adapter_version(version: Option<&str>) -> Result<&str, String> {
    let Some(version) = version else {
        return Ok(PI_MCP_ADAPTER_DEFAULT_PI_VERSION);
    };
    // Components past the third never move this range's membership (any
    // 0.85.1.x is >= 0.84.1 and < 0.86.0; 0.86.0.0 pads to the excluded
    // boundary), so a three-component lexicographic decimal comparison is
    // exact.
    let in_range = pep440_release_fields(version).is_some_and(|(epoch, release, pre, dev)| {
        let padded = [
            release.first().map(String::as_str).unwrap_or("0"),
            release.get(1).map(String::as_str).unwrap_or("0"),
            release.get(2).map(String::as_str).unwrap_or("0"),
        ];
        let cmp3 = |bound: [&str; 3]| {
            padded
                .into_iter()
                .zip(bound)
                .find_map(|(component, bound)| match cmp_decimal(component, bound) {
                    Ordering::Equal => None,
                    ordering => Some(ordering),
                })
                .unwrap_or(Ordering::Equal)
        };
        epoch == "0"
            && !pre
            && !dev
            && cmp3(["0", "84", "1"]) != Ordering::Less
            && cmp3(["0", "86", "0"]) == Ordering::Less
    });
    if in_range {
        Ok(version)
    } else {
        Err(format!(
            "Pi MCP adapter {PI_MCP_ADAPTER_PACKAGE} requires Pi >=0.84.1,<0.86.0; got {version}"
        ))
    }
}

/// Agent-user install command. Platform selection happens inside the task,
/// never from host libc or host package-manager facts. `mcp_adapter` adds
/// Harbor's pinned Pi MCP adapter install (`c3cc0d2`) and is set only for Pi
/// with task MCP servers.
pub fn installer(
    provider: ExternalAgentProvider,
    version: Option<&str>,
    mcp_adapter: bool,
) -> String {
    let version = version.map(|pin| provider_version::release(pin).unwrap_or(pin));
    match provider {
        ExternalAgentProvider::ClaudeCode => {
            let package = shell_quote(&format!(
                "@anthropic-ai/claude-code{}",
                version.map(|v| format!("@{v}")).unwrap_or_default()
            ));
            let pin = version
                .map(|v| format!(" {}", shell_quote(v)))
                .unwrap_or_default();
            format!(
                r#"set -euo pipefail
if command -v apk >/dev/null 2>&1; then
    npm install -g {package}
else
    curl -fsSL https://downloads.claude.ai/claude-code-releases/bootstrap.sh | bash -s --{pin}
fi
echo 'export PATH="$HOME/.local/bin:$PATH"' >> "$HOME/.bashrc"
export PATH="$HOME/.local/bin:$PATH"
claude --version"#
            )
        }
        ExternalAgentProvider::Codex => {
            let package = shell_quote(&format!("@openai/codex@{}", version.unwrap_or("latest")));
            format!(
                r#"set -euo pipefail
export NVM_NODEJS_ORG_MIRROR=https://nodejs.org/dist
if (ldd --version 2>&1 || true) | grep -qi musl || [ -f /etc/alpine-release ]; then
    npm install -g {package}
else
    curl -fsSL https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.2/install.sh | env -u NODE_VERSION bash
    export NVM_DIR="$HOME/.nvm"
    . "$NVM_DIR/nvm.sh" || true
    command -v nvm >/dev/null 2>&1 || {{ echo 'Error: NVM failed to load' >&2; exit 1; }}
    nvm install 22
    nvm alias default 22
    npm -v
    npm install -g {package}
fi
codex --version"#
            )
        }
        ExternalAgentProvider::Pi => {
            // harbor-upstream `36232c20`'s install, chaining the nvm snippet
            // verbatim (including its `curl -o-`); with task MCP servers the
            // same install pins the adapter-default Pi when the operator left
            // the version unset and appends the pinned adapter package
            // (`c3cc0d2`). Like Harbor, there is no musl fallback: nvm's
            // official Node binaries need glibc.
            let version = if mcp_adapter && version.is_none() {
                Some(PI_MCP_ADAPTER_DEFAULT_PI_VERSION)
            } else {
                version
            };
            let version_spec = match version {
                Some(version) => format!("@{version}"),
                None => "@latest".to_owned(),
            };
            let package = shell_quote(&format!("{}{}", pi_package(version), version_spec));
            let adapter = if mcp_adapter {
                format!(
                    " &&\nnpm install --prefix {PI_MCP_ADAPTER_DIR} --ignore-scripts {PI_MCP_ADAPTER_PACKAGE}"
                )
            } else {
                String::new()
            };
            format!(
                r#"set -euo pipefail
curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.2/install.sh | env -u NODE_VERSION bash &&
export NVM_DIR="$HOME/.nvm" &&
\. "$NVM_DIR/nvm.sh" || true &&
command -v nvm &>/dev/null || {{ echo 'Error: NVM failed to load' >&2; exit 1; }} &&
nvm install 22 &&
nvm alias default 22 &&
npm -v &&
npm install -g --ignore-scripts {package}{adapter} &&
pi --version"#
            )
        }
    }
}

/// harbor-upstream `36232c20`'s package-name resolution: the pi-coding-agent
/// package moved scopes at 0.74.0; older release pins install from the legacy
/// scope. Harbor compares with `packaging.Version`, so the boundary is
/// reproduced with PEP 440 semantics: a leading `v`/`V`, epochs (`1!`),
/// multi-component releases, pre/dev markers in any separator form (`rc1`,
/// `-beta.2`, `.dev1`, `dev1`), and implicit/explicit posts (`-1`, `.post1`).
/// A pre or dev marker on the boundary orders below the final (compound
/// `rc1.post1` included); a post on the boundary orders above. Anything not
/// PEP 440 — channels like `latest`, invalid suffixes like `-nightly`,
/// malformed locals like `+foo..bar` — takes Harbor's `InvalidVersion`
/// fall-through to the current package.
fn pi_package(version: Option<&str>) -> &'static str {
    const CURRENT: &str = "@earendil-works/pi-coding-agent";
    const LEGACY: &str = "@mariozechner/pi-coding-agent";
    let Some(version) = version else {
        return CURRENT;
    };
    let version = version.trim();
    let version = version.strip_prefix(['v', 'V']).unwrap_or(version);
    let (version, epoch_ok) = match version.split_once('!') {
        Some((epoch, rest)) if !epoch.is_empty() && epoch.bytes().all(|b| b.is_ascii_digit()) => {
            // Any nonzero epoch orders above the 0.x boundary.
            (rest, epoch.bytes().all(|b| b == b'0'))
        }
        Some(_) => return CURRENT,
        None => (version, true),
    };
    if !epoch_ok {
        return CURRENT;
    }
    // Local versions (`+...`) never change ordering but must be well-formed.
    let (version, local) = match version.split_once('+') {
        Some((rest, local)) => (rest, Some(local)),
        None => (version, None),
    };
    if let Some(local) = local {
        let valid = !local.is_empty()
            && local
                .split(['-', '.', '_'])
                .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_alphanumeric()));
        if !valid {
            return CURRENT;
        }
    }
    // The numeric release prefix: the suffix starts at the first letter or
    // '-'/'_', or at a '.' followed by a non-digit (so `0.74.0.dev1` keeps
    // its core but `0.74.0.1` is a four-component release).
    let end = version
        .char_indices()
        .find(|(i, c)| {
            *c == '-'
                || *c == '_'
                || c.is_ascii_alphabetic()
                || (*c == '.'
                    && version[*i + 1..]
                        .chars()
                        .next()
                        .is_some_and(|n| !n.is_ascii_digit()))
        })
        .map(|(i, _)| i)
        .unwrap_or(version.len());
    let release: Option<Vec<u64>> = version[..end]
        .split('.')
        .map(|part| part.parse::<u64>().ok())
        .collect();
    let Some(release) = release else {
        return CURRENT;
    };
    if release.is_empty() {
        return CURRENT;
    }
    // Then optional pre/dev (below the final) and post (above the final)
    // segments, in PEP 440's order (pre, then post, then dev), each with an
    // optional separator and numeric run. Deviating from that order, or
    // repeating a segment, is not PEP 440 and takes Harbor's fall-through.
    let mut suffix = &version[end..];
    let mut has_pre = false;
    let mut has_post = false;
    let mut has_dev = false;
    while !suffix.is_empty() {
        let had_dash = suffix.starts_with('-');
        let after_sep = suffix.strip_prefix(['-', '.', '_']).unwrap_or(suffix);
        // Segments after the first need no separator before a marker
        // (`rc1post1`); an unmarked numeric segment only follows '-'.
        let alpha = after_sep
            .bytes()
            .take_while(|b| b.is_ascii_alphabetic())
            .count();
        let run = &after_sep[..alpha];
        let run_lower = run.to_ascii_lowercase();
        // The marker is the longest known marker prefixing the letter run
        // (`adev1` is pre `a` then dev `dev1`, not a marker "adev").
        let known = [
            "preview", "alpha", "beta", "post", "pre", "dev", "rev", "rc", "a", "b", "c", "r",
        ];
        let marker = known
            .iter()
            .filter(|m| run_lower.starts_with(**m))
            .max_by_key(|m| m.len())
            .copied()
            .unwrap_or("");
        let rest = after_sep[marker.len()..]
            .strip_prefix(['-', '.', '_'])
            .unwrap_or(&after_sep[marker.len()..]);
        let digits = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
        let next = &rest[digits..];
        match marker {
            "a" | "alpha" | "b" | "beta" | "c" | "rc" | "pre" | "preview"
                if !has_pre && !has_post && !has_dev =>
            {
                has_pre = true;
            }
            "dev" if !has_dev => {
                // A post's dev line still orders above the original final.
                has_dev = true;
            }
            "post" | "rev" | "r" if !has_post && !has_dev => {
                has_post = true;
            }
            // `-1`: an implicit post-release.
            "" if had_dash && digits > 0 && !has_post && !has_dev => {
                has_post = true;
            }
            _ => return CURRENT,
        }
        suffix = next;
    }
    // Below the boundary release, or exactly on it with a pre (or a dev and
    // no post), installs the legacy scope.
    let below = has_pre || (has_dev && !has_post);
    let n = release.len().max(4);
    let mut padded = release.clone();
    padded.resize(n, 0);
    let mut boundary = [0, 74, 0, 0].to_vec();
    boundary.resize(n, 0);
    match (padded.as_slice().cmp(&boundary), below) {
        (std::cmp::Ordering::Less, _) => LEGACY,
        (std::cmp::Ordering::Equal, true) => LEGACY,
        _ => CURRENT,
    }
}

impl SetupRunner<'_, '_> {
    async fn exec(
        &self,
        record: &mut ProviderSetupRecord,
        name: &str,
        user: Option<&str>,
        shell: &str,
        script: String,
    ) -> Option<String> {
        if record.failure.is_some() {
            return None;
        }
        let target = self.target;
        let remaining = self
            .target
            .timeout
            .unwrap_or(SETUP_TIMEOUT)
            .saturating_sub(Duration::from_nanos(self.elapsed_ns()));
        let argv = vec![
            shell.to_owned(),
            "-c".to_owned(),
            format!("# aiperf-provider-setup:{name}\n{script}"),
        ];
        let deadline = Deadline::from_timeout(target.clock.clone(), remaining);
        let prepared = target
            .task
            .command(CommandPurpose::Harness, argv.clone())
            .and_then(|mut command| {
                // Only Harbor's explicit root setup operations select this
                // pre-mutation resolved identity. Other steps keep the authored
                // Agent identity; environment and cwd always come from the task.
                if user == Some("root") {
                    let root = self.root_context.as_ref().map_err(|error| *error)?;
                    command.uid = root.uid;
                    command.gid = root.gid;
                    command.groups = root.groups.clone();
                }
                command.lifetime = Some(remaining);
                Ok(command)
            });
        let result = async {
            if remaining.is_zero() {
                return Err(crate::model::wire::task::runtime::TaskRuntimeError::Deadline);
            }
            let command = prepared?;
            let mut session = target.task.start(command, &deadline).await?;
            loop {
                let wait = deadline
                    .remaining()
                    .map_err(|_| crate::model::wire::task::runtime::TaskRuntimeError::Deadline)?;
                let observation = session.observe(wait).await?;
                if observation.state != CommandState::Running {
                    let diagnostic = session.observe_diagnostic(Duration::ZERO).await?;
                    return Ok((observation, diagnostic));
                }
            }
        }
        .await;
        let mut command = SetupCommand {
            name: name.to_owned(),
            argv,
            user: user.map(str::to_owned),
            exit_code: None,
            runtime_error: None,
            cleanup_error: None,
            stdout: String::new(),
            stderr: String::new(),
            output_truncated: false,
        };
        let mut semantic_stdout = None;
        let is_success = match result {
            Ok((output, diagnostic)) => {
                // Parse versions/paths from the semantic result, but redact the
                // retained copy before output_tail introduces another cut.
                semantic_stdout = Some(output_tail(&output.stdout));
                command.stdout = output_tail(&diagnostic.stdout);
                command.stderr = output_tail(&diagnostic.stderr);
                command.output_truncated = output.is_truncated
                    || output.stdout.len() > OUTPUT_CAP
                    || output.stderr.len() > OUTPUT_CAP
                    || diagnostic.stdout.len() > OUTPUT_CAP
                    || diagnostic.stderr.len() > OUTPUT_CAP;
                match output.state {
                    CommandState::Exited { exit_code } => {
                        command.exit_code = Some(exit_code);
                        exit_code == 0
                    }
                    CommandState::Settled { exit_code, cause } => {
                        command.exit_code = Some(exit_code);
                        record.failure = Some(
                            if cause == SettlementCause::Deadline {
                                "provider setup timed out"
                            } else {
                                "provider setup interrupted"
                            }
                            .to_owned(),
                        );
                        false
                    }
                    CommandState::Running => false,
                }
            }
            Err(error) => {
                use crate::model::wire::task::runtime::TaskRuntimeError;
                let kind = match error {
                    TaskRuntimeError::Deadline => "timeout",
                    TaskRuntimeError::Admission => "unsupported_capability",
                    TaskRuntimeError::Uncertain => "terminal_uncertainty",
                    TaskRuntimeError::UncertainStorage(_) => "terminal_uncertainty",
                    _ => "runtime_failure",
                };
                command.runtime_error = Some(kind.to_owned());
                record.failure = Some(if error == TaskRuntimeError::Deadline {
                    "provider setup timed out".to_owned()
                } else {
                    format!("provider setup {name} failed: {kind}")
                });
                false
            }
        };
        record.commands.push(command);
        is_success.then_some(semantic_stdout).flatten()
    }
}

fn version_probe(provider: ExternalAgentProvider) -> String {
    format!(
        "{}command -v {} >/dev/null 2>&1 && {} --version",
        path_setup(provider),
        executable(provider),
        executable(provider)
    )
}

fn binary_paths(provider: ExternalAgentProvider) -> String {
    format!(
        "{}readlink -f \"$(command -v node)\" && readlink -f \"$(command -v codex)\"",
        path_setup(provider)
    )
}

fn root_symlinks(paths: &[&str]) -> String {
    ["node", "codex"]
        .into_iter()
        .zip(paths)
        .map(|(bin, path)| {
            format!(
                "target=$(readlink -f {}) && [ -n \"$target\" ] && \
             if [ \"$target\" != /usr/local/bin/{bin} ]; then \
             ln -sf \"$target\" /usr/local/bin/{bin}; fi",
                shell_quote(path)
            )
        })
        .collect::<Vec<_>>()
        .join(" && ")
}

/// Complete setup script templates bound into provider plan identity. Resolved
/// binary paths remain trial-local inputs to the shared symlink builder.
pub fn definition_scripts(provider: ExternalAgentProvider, version: Option<&str>) -> Vec<String> {
    let mut scripts = vec![
        format!("{SETUP_PROCEDURE}; timeout_ns={}", SETUP_TIMEOUT.as_nanos()),
        version_probe(provider),
        dependencies(provider),
        // The definition digest is config-level: a task's MCP servers ride
        // the task's normalized-package digest, so the digested install stays
        // the adapter-free definition.
        installer(provider, version, false),
    ];
    if provider == ExternalAgentProvider::Codex {
        scripts.push(binary_paths(provider));
        scripts.push(root_symlinks(&["/resolved/node", "/resolved/codex"]));
    }
    scripts
}

/// Installs a provider through the shared runtime's Harness command slot.
/// Cancellation leaves command custody in the runtime; the guard remains the
/// sole cleanup owner. Model-key delivery is not supported by this task seam.
pub async fn setup_task(
    target: TaskSetupTarget<'_>,
    provider: ExternalAgentProvider,
    version: Option<&str>,
    mcp_adapter: bool,
) -> ProviderSetupRecord {
    let started = target.clock.now_ns();
    let deadline = Deadline::from_timeout(
        target.clock.clone(),
        target.timeout.unwrap_or(SETUP_TIMEOUT),
    );
    let root_context = match target.task.command_context() {
        Ok(_) => target.task.resolve_user("0", &deadline).await,
        Err(error) => Err(error),
    };
    let runner = SetupRunner {
        target: &target,
        root_context,
        started,
    };
    setup_with_runner(runner, provider, version, mcp_adapter).await
}

async fn setup_with_runner(
    runner: SetupRunner<'_, '_>,
    provider: ExternalAgentProvider,
    version: Option<&str>,
    mcp_adapter: bool,
) -> ProviderSetupRecord {
    let user = runner.user();
    let mut record = ProviderSetupRecord {
        provider,
        requested_version: version.map(str::to_owned),
        installed_version: None,
        network: runner.target.network.to_owned(),
        wall_time_ns: 0,
        commands: Vec::new(),
        failure: None,
    };
    // Harbor's adapter arm pins its default Pi when the task declares MCP
    // servers and the operator left the version unset (`c3cc0d2`), so the reuse
    // probe must compare against that effective pin — a preinstalled Pi outside
    // the adapter range is not reusable for an MCP task. The arm also installs
    // the pinned adapter unconditionally when the task declares servers, so a
    // satisfying preinstalled CLI alone never short-circuits the install: the
    // run would otherwise miss the pinned extension.
    let version = if mcp_adapter && provider == ExternalAgentProvider::Pi && version.is_none() {
        Some(PI_MCP_ADAPTER_DEFAULT_PI_VERSION)
    } else {
        version
    };
    let installed = runner
        .exec(
            &mut record,
            "version_check",
            user.as_deref(),
            "/bin/sh",
            version_probe(provider),
        )
        .await
        .and_then(|stdout| parse_version(provider, &stdout));
    let satisfies = installed.as_deref().is_some_and(|installed| {
        version.is_none_or(|pin| expected_installed_release(pin).as_deref() == Some(installed))
    });
    if satisfies && !mcp_adapter {
        record.installed_version = installed;
    } else if runner
        .exec(
            &mut record,
            "system_dependencies",
            Some("root"),
            "/bin/sh",
            dependencies(provider),
        )
        .await
        .is_none()
    {
        record
            .failure
            .get_or_insert_with(|| "provider system dependency installation failed".to_owned());
    } else if runner
        .exec(
            &mut record,
            "install",
            user.as_deref(),
            "bash",
            installer(provider, version, mcp_adapter),
        )
        .await
        .is_none()
    {
        record
            .failure
            .get_or_insert_with(|| "provider installation failed".to_owned());
    } else {
        if provider == ExternalAgentProvider::Codex {
            let script = runner
                .exec(
                    &mut record,
                    "binary_paths",
                    user.as_deref(),
                    "/bin/sh",
                    binary_paths(provider),
                )
                .await
                .and_then(|stdout| {
                    let paths: Vec<_> = stdout.lines().collect();
                    (paths.len() == 2 && paths.iter().all(|path| path.starts_with('/')))
                        .then(|| root_symlinks(&paths))
                });
            if let Some(script) = script {
                if runner
                    .exec(
                        &mut record,
                        "root_symlinks",
                        Some("root"),
                        "/bin/sh",
                        script,
                    )
                    .await
                    .is_none()
                {
                    record
                        .failure
                        .get_or_insert_with(|| "provider binary symlink setup failed".to_owned());
                }
            } else {
                record
                    .failure
                    .get_or_insert_with(|| "provider binary paths unavailable".to_owned());
            }
        }
        if record.failure.is_none() {
            record.installed_version = runner
                .exec(
                    &mut record,
                    "version_probe",
                    user.as_deref(),
                    "/bin/sh",
                    version_probe(provider),
                )
                .await
                .and_then(|stdout| parse_version(provider, &stdout));
            if let Some(expected) = version.and_then(expected_installed_release)
                && record
                    .installed_version
                    .as_ref()
                    .is_some_and(|installed| *installed != expected)
            {
                record.failure.get_or_insert_with(|| {
                    "installed provider version does not match requested release".to_owned()
                });
            }
            if record.installed_version.is_none() {
                record.failure.get_or_insert_with(|| {
                    "provider CLI missing or version probe failed after install".to_owned()
                });
            }
        }
    }
    record.wall_time_ns = runner.elapsed_ns();
    record
}

/// Pure provider operations used by the external installer proof.
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod installer_probe {
    use super::ExternalAgentProvider;

    /// Exact executable selected by production setup.
    pub fn executable(provider: ExternalAgentProvider) -> &'static str {
        super::executable(provider)
    }

    /// Parse the observed fresh-shell CLI output with the production parser.
    pub fn parse_version(provider: ExternalAgentProvider, output: &str) -> Option<String> {
        super::parse_version(provider, output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::task_runtime::{
        EvalTaskFactory, PreparedTaskOpen,
        test_support::{FakeCommand, FakeMechanism},
    };
    use crate::model::wire::task::runtime::{OwnedTaskIdentity, TaskRole};
    use aiperf_workloads::agent::api::environment::{
        EnvLabel, EnvironmentOpenContext, EnvironmentReaper,
    };
    use std::rc::Rc;

    #[test]
    fn setup_templates_select_provider_packages_and_normalize_release_pins() {
        for (provider, package, dependency) in [
            (
                ExternalAgentProvider::ClaudeCode,
                "@anthropic-ai/claude-code@2.1.0",
                "pgrep:procps:procps-ng:procps",
            ),
            (
                ExternalAgentProvider::Codex,
                "@openai/codex@2.1.0",
                "rg:ripgrep:ripgrep:ripgrep",
            ),
        ] {
            assert!(installer(provider, Some("v2.1.0"), false).contains(package));
            assert!(dependencies(provider).contains(dependency));
        }
        assert!(installer(ExternalAgentProvider::ClaudeCode, Some("2.1.0"), false)
            .contains("curl -fsSL https://downloads.claude.ai/claude-code-releases/bootstrap.sh | bash -s -- '2.1.0'"));
        let codex = installer(ExternalAgentProvider::Codex, None, false);
        assert!(codex.contains(
            "(ldd --version 2>&1 || true) | grep -qi musl || [ -f /etc/alpine-release ]"
        ));
        assert!(codex.contains("curl -fsSL https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.2/install.sh | env -u NODE_VERSION bash"));
        assert!(codex.contains("'@openai/codex@latest'"));
        // harbor-upstream `36232c20`'s install: nvm snippet,
        // `npm install -g --ignore-scripts`, no musl fallback.
        let pi = installer(ExternalAgentProvider::Pi, None, false);
        assert!(
            pi.contains("npm install -g --ignore-scripts '@earendil-works/pi-coding-agent@latest'")
        );
        assert!(pi.contains("curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.2/install.sh | env -u NODE_VERSION bash"));
        assert!(!pi.contains("alpine-release"));
        // Pi keeps the curl/bash floor and skips the node/npm probes (Harbor
        // ensures curl only; its Node arrives through nvm).
        let pi_deps = dependencies(ExternalAgentProvider::Pi);
        assert!(pi_deps.contains("curl:curl:curl:curl"));
        assert!(pi_deps.contains("bash:bash:bash:bash"));
        assert!(!pi_deps.contains("node:nodejs"));
        assert!(
            installer(ExternalAgentProvider::Pi, Some("0.85.1"), false)
                .contains("'@earendil-works/pi-coding-agent@0.85.1'")
        );
    }

    /// harbor-upstream `c3cc0d2`: with task MCP servers an unset
    /// version installs the adapter default, and explicit pins must sit
    /// in `>=0.84.1,<0.86.0` with prereleases excluded (packaging's default).
    #[test]
    fn pi_mcp_adapter_version_gates_harbors_adapter_range() {
        assert_eq!(pi_mcp_adapter_version(None), Ok("0.85.1"));
        for pin in [
            "0.84.1",
            "0.85",
            "0.85.1",
            "v0.85.1",
            "0.85.1.post1",
            "0.85.1+build",
            // `-1` is an implicit post-release of the in-range final.
            "0.85.1-1",
            // `packaging` integers are arbitrary precision: a release
            // component past `u64::MAX` is still a valid version, and
            // components past the third never move this range's membership.
            "0.85.1.18446744073709551616",
        ] {
            assert_eq!(pi_mcp_adapter_version(Some(pin)), Ok(pin), "{pin}");
        }
        for pin in [
            "latest",
            "0.84.0",
            "0.86.0",
            "0.85.1rc1",
            "0.85.1.dev1",
            "1!0.85.1",
            // An implicit post-release is exactly `-N`: a second separator
            // makes the version invalid, matching `packaging.Version`.
            "0.85.1--1",
            "0.85.1-_1",
            "0.85.1-.1",
            "0.85.1+bad..local",
            "not-a-version",
        ] {
            assert!(pi_mcp_adapter_version(Some(pin)).is_err(), "{pin}");
        }
    }

    #[test]
    fn pi_installer_appends_the_pinned_adapter_only_for_mcp_tasks() {
        let plain = installer(ExternalAgentProvider::Pi, None, false);
        assert!(!plain.contains("pi-mcp-adapter"));
        assert!(plain.contains("'@earendil-works/pi-coding-agent@latest'"));
        let with_mcp = installer(ExternalAgentProvider::Pi, None, true);
        // An unset version pins the adapter-default Pi...
        assert!(with_mcp.contains("'@earendil-works/pi-coding-agent@0.85.1'"));
        // ...and the install appends the pinned adapter.
        assert!(with_mcp.contains(
            "npm install --prefix /tmp/harbor-pi-mcp-adapter --ignore-scripts pi-mcp-adapter@2.34.0"
        ));
        let pinned = installer(ExternalAgentProvider::Pi, Some("0.85.0"), true);
        assert!(pinned.contains("'@earendil-works/pi-coding-agent@0.85.0'"));
        assert!(pinned.contains("pi-mcp-adapter@2.34.0"));
        // The definition digest keeps the adapter-free definition; a task's
        // MCP servers ride the task's normalized-package digest.
        assert!(!installer(ExternalAgentProvider::Pi, None, false).contains("pi-mcp-adapter"));
    }

    /// harbor-upstream `36232c20`'s package-name resolution: the package moved
    /// scopes at 0.74.0; older releases (including its prereleases) install
    /// from the legacy scope, channels install the current package.
    #[test]
    fn pi_package_follows_harbors_scope_rename_boundary() {
        assert_eq!(pi_package(None), "@earendil-works/pi-coding-agent");
        assert_eq!(
            pi_package(Some("latest")),
            "@earendil-works/pi-coding-agent"
        );
        // `-nightly` is not a PEP 440 suffix (packaging rejects it, and
        // Harbor's InvalidVersion fall-through installs current); `-1` is an
        // implicit post-release above the final.
        for pin in [
            "0.74.0",
            "0.85.1",
            "v1.0.0",
            "0.74.0+build",
            "0.74.0.1",
            "0.74.0-nightly",
            "0.73.0-nightly",
            "0.73.0+foo..bar",
            "0.74.0-1",
            "0.74.0.post1",
            "0.74.0.post1.dev1",
            "0.74.0.0.1rc1",
            "0.73.0.dev1.post1",
            "0.73.0rc1.rc2",
            "0.73.0-1-1",
            "0.74.0.post1-1",
        ] {
            assert_eq!(
                pi_package(Some(pin)),
                "@earendil-works/pi-coding-agent",
                "{pin}"
            );
        }
        // PEP 440 ordering: two-component releases, and dashed, dotted or
        // bare prereleases of 0.74.0, all order below the rename.
        for pin in [
            "0.73",
            "0.73.9",
            "v0.73",
            "V0.73",
            "0.73.0.0.0",
            "0.74.0rc1",
            "0.74.0-beta.2",
            "0.74.0.dev1",
            "0.74.0dev1",
            "0.74.0-dev1",
            "0.74.0rc_1",
            "0.74.0alpha-1",
            "0.74.0rc1.post1",
            "0.74.0rc1post1",
            "0.74.0adev1",
            "0.74.0apost1",
            "0.74.0DEV1",
            "0.0.1",
        ] {
            assert_eq!(
                pi_package(Some(pin)),
                "@mariozechner/pi-coding-agent",
                "{pin}"
            );
        }
    }

    #[test]
    fn versions_preserve_prereleases_and_ignore_codex_banner_lines() {
        assert_eq!(
            parse_version(ExternalAgentProvider::ClaudeCode, "claude v1.2.3-beta.1\n"),
            Some("1.2.3-beta.1".into())
        );
        assert_eq!(
            parse_version(ExternalAgentProvider::ClaudeCode, "2.1.0 (Claude Code)\n"),
            Some("2.1.0".into())
        );
        assert_eq!(
            parse_version(
                ExternalAgentProvider::Codex,
                "\ncodex-cli 0.46.0-beta.2\nextra"
            ),
            Some("0.46.0-beta.2".into())
        );
        assert_eq!(parse_version(ExternalAgentProvider::Codex, "\n"), None);
        assert_eq!(
            parse_version(
                ExternalAgentProvider::ClaudeCode,
                "Warning: wrapper initializing\n2.1.0 (Claude Code)"
            ),
            Some("2.1.0".into())
        );
        assert_eq!(
            parse_version(ExternalAgentProvider::ClaudeCode, "warning only"),
            None
        );
        // Harbor parses Pi's version as the output's last line
        // (`pi --version` prints nvm/banner noise first).
        assert_eq!(
            parse_version(
                ExternalAgentProvider::Pi,
                "Warning: node v20.1.0 is deprecated\n0.85.1\n"
            ),
            Some("0.85.1".into())
        );
        assert_eq!(
            parse_version(
                ExternalAgentProvider::Pi,
                "0.85.1\nnpm notice trailing noise"
            ),
            Some("0.85.1".into())
        );
        assert_eq!(parse_version(ExternalAgentProvider::Pi, "\n"), None);
        for provider in [
            ExternalAgentProvider::ClaudeCode,
            ExternalAgentProvider::Codex,
        ] {
            assert_eq!(
                parse_version(provider, "Warning: node v20.1.0 is deprecated\n2.1.0"),
                Some("2.1.0".into())
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn codex_fresh_posix_shell_exports_nvm_directory_before_sourcing() {
        use std::os::unix::fs::PermissionsExt;
        let home = tempfile::tempdir().unwrap();
        let nvm = home.path().join(".nvm");
        let bin = nvm.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        std::fs::write(
            nvm.join("nvm.sh"),
            "[ -n \"${NVM_DIR:-}\" ] && export PATH=\"$NVM_DIR/bin:$PATH\"\n",
        )
        .unwrap();
        std::fs::write(
            bin.join("codex"),
            "#!/bin/sh\nprintf 'codex-cli 0.46.0\\n'\n",
        )
        .unwrap();
        std::fs::set_permissions(bin.join("codex"), std::fs::Permissions::from_mode(0o755))
            .unwrap();
        let output = std::process::Command::new("/bin/sh")
            .args([
                "-c",
                &format!(
                    "{}codex --version",
                    path_setup(ExternalAgentProvider::Codex)
                ),
            ])
            .env("HOME", home.path())
            .env_remove("NVM_DIR")
            .env("PATH", "/usr/bin:/bin")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(output.stdout, b"codex-cli 0.46.0\n");
    }

    #[test]
    fn versions_are_shell_words_not_instructions() {
        let script = installer(ExternalAgentProvider::ClaudeCode, Some("a'b; false"), false);
        assert!(script.contains("bash -s -- 'a'\\''b; false'"));
    }

    async fn run_script(
        outputs: Vec<(i32, &'static str)>,
        version: Option<&str>,
    ) -> (ProviderSetupRecord, Rc<FakeMechanism>) {
        run_provider_script(outputs, version, ExternalAgentProvider::ClaudeCode, None).await
    }

    async fn run_provider_script(
        outputs: Vec<(i32, &'static str)>,
        version: Option<&str>,
        provider: ExternalAgentProvider,
        timeout: Option<Duration>,
    ) -> (ProviderSetupRecord, Rc<FakeMechanism>) {
        run_provider_setup(outputs, version, provider, timeout, false).await
    }

    async fn run_provider_script_with_adapter(
        outputs: Vec<(i32, &'static str)>,
        version: Option<&str>,
        mcp_adapter: bool,
    ) -> (ProviderSetupRecord, Rc<FakeMechanism>) {
        run_provider_setup(
            outputs,
            version,
            ExternalAgentProvider::Pi,
            None,
            mcp_adapter,
        )
        .await
    }

    async fn run_provider_setup(
        outputs: Vec<(i32, &'static str)>,
        version: Option<&str>,
        provider: ExternalAgentProvider,
        timeout: Option<Duration>,
        mcp_adapter: bool,
    ) -> (ProviderSetupRecord, Rc<FakeMechanism>) {
        tokio::task::LocalSet::new()
            .run_until(async move {
                let mechanism = Rc::new(FakeMechanism::new());
                mechanism.set_context(TaskCommandContext {
                    cwd: "/testbed".to_owned(),
                    environment: [("HOME".to_owned(), "/home/agent".to_owned())].into(),
                    uid: 1000,
                    gid: 1000,
                    groups: vec![1000, 42],
                });
                for (exit_code, stdout) in outputs {
                    mechanism.push_command(FakeCommand {
                        stdout: stdout.as_bytes().to_vec(),
                        stdout_file: None,
                        stderr: Vec::new(),
                        output_loss: Default::default(),
                        exit_code: exit_code as u32,
                        is_held: false,
                        omit_terminal: false,
                        is_interactive: false,
                    });
                }
                let clock: Rc<dyn Clock> =
                    crate::execution::environment::test_clock::FixtureClock::new();
                let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
                let label = EnvLabel::new("provider-setup-test").unwrap();
                let prepared = PreparedTaskOpen {
                    source_install: None,
                    topology: None,
                    identity: OwnedTaskIdentity {
                        task_id: "provider-setup".into(),
                        backend: "fixture".into(),
                        site: "local".into(),
                        resource: "task".into(),
                        generation: "generation-1".into(),
                        container_generation: None,
                        container: "task".into(),
                        image: "fixture-image".into(),
                    },
                    role: TaskRole::Agent,
                    inputs: Default::default(),
                    provider: Rc::new(()),
                };
                let factory = EvalTaskFactory::new(mechanism.clone());
                let opened = factory
                    .open_task(
                        &prepared,
                        EnvironmentOpenContext {
                            reaper: &reaper,
                            clock: &clock,
                            label: &label,
                            agent_deadline: None,
                        },
                        crate::execution::task_runtime::OpenTaskBudget::CurrentV1(
                            Deadline::from_timeout(clock.clone(), Duration::from_secs(5)),
                        ),
                    )
                    .await
                    .unwrap();
                let record = setup_task(
                    TaskSetupTarget {
                        task: opened.task.as_ref(),
                        clock,
                        network: "none",
                        timeout,
                    },
                    provider,
                    version,
                    mcp_adapter,
                )
                .await;
                opened.guard.close().await.unwrap();
                (record, mechanism)
            })
            .await
    }

    /// harbor-upstream `c3cc0d2`: with task MCP servers the setup
    /// installs the pinned adapter unconditionally — a preinstalled
    /// satisfying CLI alone is not enough.
    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn pi_mcp_setup_reinstalls_when_the_adapter_is_missing() {
        // Preinstalled Pi 0.85.1 without the adapter: the CLI satisfies the
        // effective pin, but the install (which carries the adapter arm) must
        // still run, or the run would miss the pinned extension.
        let (record, _) = run_provider_script_with_adapter(
            vec![(0, "0.85.1"), (0, ""), (0, ""), (0, "0.85.1")],
            None,
            true,
        )
        .await;
        assert_eq!(record.failure, None);
        assert_eq!(record.requested_version, None);
        assert_eq!(record.installed_version.as_deref(), Some("0.85.1"));
        let install = record
            .commands
            .iter()
            .find(|command| command.name == "install")
            .expect("the adapter arm requires the install even when the CLI is reusable");
        assert!(
            install
                .argv
                .iter()
                .any(|argument| argument.contains("pi-mcp-adapter@2.34.0")),
            "{install:?}"
        );

        // An explicit pin matching the preinstalled CLI likewise still
        // installs (the adapter must be ensured).
        let (record, _) = run_provider_script_with_adapter(
            vec![(0, "0.85.1"), (0, ""), (0, ""), (0, "0.85.1")],
            Some("0.85.1"),
            true,
        )
        .await;
        assert_eq!(record.failure, None);
        assert!(
            record
                .commands
                .iter()
                .any(|command| command.name == "install"),
            "{record:?}"
        );
    }

    /// The reuse probe compares against the effective adapter pin
    /// (Harbor pins the default when the operator left the version unset):
    /// a preinstalled Pi outside the adapter range is not reusable
    /// for an MCP task.
    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn pi_mcp_setup_repins_a_preinstalled_out_of_range_cli() {
        let (record, _) = run_provider_script_with_adapter(
            vec![(0, "0.90.0"), (0, ""), (0, ""), (0, "0.85.1")],
            None,
            true,
        )
        .await;
        assert_eq!(record.failure, None);
        assert!(
            record
                .commands
                .iter()
                .any(|command| command.name == "install"),
            "{record:?}"
        );
        // The post-install probe observes the pinned default, not the
        // preinstalled out-of-range CLI.
        assert_eq!(record.installed_version.as_deref(), Some("0.85.1"));
    }

    /// Without task MCP servers a satisfying preinstalled CLI still
    /// short-circuits the install — no adapter is needed.
    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn pi_setup_without_mcp_reuses_a_satisfying_cli() {
        let (record, _) = run_provider_script_with_adapter(vec![(0, "0.90.0")], None, false).await;
        assert_eq!(record.failure, None);
        assert!(
            !record
                .commands
                .iter()
                .any(|command| command.name == "install"),
            "{record:?}"
        );
        assert_eq!(record.installed_version.as_deref(), Some("0.90.0"));
    }

    /// npm's selector drops build metadata (`semver.clean`: trim, strip a
    /// leading `=`/`v` run, parse and re-serialize — `node-semver`
    /// `functions/clean.js`), so a `+local` pin installs and reports the bare
    /// release: both the reuse probe and the post-install match compare the
    /// cleaned release, while a genuine mismatch still fails.
    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn npm_cleaned_pin_matches_the_installed_release() {
        // Reuse probe: preinstalled 0.85.1 satisfies the `+local` pin.
        let (record, _) =
            run_provider_script_with_adapter(vec![(0, "0.85.1")], Some("0.85.1+localtag"), false)
                .await;
        assert_eq!(record.failure, None);
        assert_eq!(record.installed_version.as_deref(), Some("0.85.1"));
        assert!(
            !record
                .commands
                .iter()
                .any(|command| command.name == "install"),
            "{record:?}"
        );
        // Post-install: the CLI reports the cleaned release after installing
        // the build-metadata pin.
        let (record, _) = run_provider_script_with_adapter(
            vec![(127, ""), (0, ""), (0, ""), (0, "0.85.1")],
            Some("0.85.1+localtag"),
            false,
        )
        .await;
        assert_eq!(record.failure, None);
        assert_eq!(record.installed_version.as_deref(), Some("0.85.1"));
        // A leading `v` pin (npm clean strips it) reuses the installed CLI.
        let (record, _) =
            run_provider_script_with_adapter(vec![(0, "0.85.1")], Some("v0.85.1"), false).await;
        assert_eq!(record.failure, None);
        assert!(
            !record
                .commands
                .iter()
                .any(|command| command.name == "install"),
            "{record:?}"
        );
        // A genuine mismatch still fails the post-install probe.
        let (record, _) = run_provider_script_with_adapter(
            vec![(127, ""), (0, ""), (0, ""), (0, "0.85.1")],
            Some("0.85.2"),
            false,
        )
        .await;
        assert_eq!(
            record.failure.as_deref(),
            Some("installed provider version does not match requested release")
        );
        // A partial pin is an npm range, not an exact release: the observed
        // release is recorded without a mismatch refusal.
        let (record, _) = run_provider_script_with_adapter(
            vec![(127, ""), (0, ""), (0, ""), (0, "0.85.1")],
            Some("0.85"),
            false,
        )
        .await;
        assert_eq!(record.failure, None);
        assert_eq!(record.installed_version.as_deref(), Some("0.85.1"));
        // npm's loose clean numberifies release components (`00.085.01`
        // installs and reports `0.85.1`): both compare sites use the
        // canonical release.
        let (record, _) =
            run_provider_script_with_adapter(vec![(0, "0.85.1")], Some("00.085.01"), false).await;
        assert_eq!(record.failure, None);
        assert!(
            !record
                .commands
                .iter()
                .any(|command| command.name == "install"),
            "{record:?}"
        );
        let (record, _) = run_provider_script_with_adapter(
            vec![(127, ""), (0, ""), (0, ""), (0, "0.85.1")],
            Some("00.085.01"),
            false,
        )
        .await;
        assert_eq!(record.failure, None);
        assert_eq!(record.installed_version.as_deref(), Some("0.85.1"));
        // Numeric prerelease identifiers canonicalize the same way.
        let (record, _) = run_provider_script_with_adapter(
            vec![(127, ""), (0, ""), (0, ""), (0, "0.85.1-1")],
            Some("0.85.1-01"),
            false,
        )
        .await;
        assert_eq!(record.failure, None);
        assert_eq!(record.installed_version.as_deref(), Some("0.85.1-1"));
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn zero_setup_allowance_expires_before_any_provider_command() {
        // Signed multipliers resolve to an explicit zero, not None/default.
        let (record, runtime) = run_provider_script(
            vec![],
            Some("2.1.0"),
            ExternalAgentProvider::ClaudeCode,
            Some(Duration::ZERO),
        )
        .await;
        assert_eq!(record.failure.as_deref(), Some("provider setup timed out"));
        assert!(
            runtime.commands().is_empty(),
            "no version probe or installer can run"
        );
        assert!(
            record
                .commands
                .iter()
                .all(|command| command.exit_code.is_none())
        );
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn successful_setup_issues_a_harness_command() {
        let (record, runtime) = run_provider_script(
            vec![(0, "2.1.0 (Claude Code)")],
            Some("2.1.0"),
            ExternalAgentProvider::ClaudeCode,
            Some(Duration::from_secs(720)),
        )
        .await;
        assert!(record.failure.is_none());
        // Observed fact only: the setup issued exactly one command, as a
        // Harness-phase request. The wire request carries no timing field.
        let commands = runtime.commands();
        assert_eq!(commands.len(), 1);
        assert_eq!(commands[0].purpose, CommandPurpose::Harness);
    }

    /// The setup budget is the command's runtime-enforced lifetime
    /// (`TaskCommand.lifetime`, settled by the shared runtime — the helper
    /// protocol carries no timing field): with a held first command, the
    /// runtime stops it exactly at the authored deadline under the injected
    /// clock, and the guard stays open throughout so cleanup cannot explain
    /// the Stop.
    #[tokio::test(flavor = "current_thread")]
    async fn held_command_settles_by_runtime_lifetime_at_the_deadline() {
        use aiperf_core::clock::SimClock;
        tokio::task::LocalSet::new()
            .run_until(async {
                let mechanism = Rc::new(FakeMechanism::new());
                mechanism.set_context(TaskCommandContext {
                    cwd: "/testbed".to_owned(),
                    environment: [("HOME".to_owned(), "/home/agent".to_owned())].into(),
                    uid: 1000,
                    gid: 1000,
                    groups: vec![1000, 42],
                });
                // The first (version probe) command stays live until the
                // runtime settles it.
                mechanism.push_command(FakeCommand {
                    is_held: true,
                    ..Default::default()
                });
                let sim = Rc::new(SimClock::new());
                let clock: Rc<dyn Clock> = sim.clone();
                let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
                let label = EnvLabel::new("provider-setup-lifetime").unwrap();
                let prepared = PreparedTaskOpen {
                    source_install: None,
                    topology: None,
                    identity: OwnedTaskIdentity {
                        task_id: "provider-setup".into(),
                        backend: "fixture".into(),
                        site: "local".into(),
                        resource: "task".into(),
                        generation: "generation-1".into(),
                        container_generation: None,
                        container: "task".into(),
                        image: "fixture-image".into(),
                    },
                    role: TaskRole::Agent,
                    inputs: Default::default(),
                    provider: Rc::new(()),
                };
                let factory = EvalTaskFactory::new(mechanism.clone());
                let opened = factory
                    .open_task(
                        &prepared,
                        EnvironmentOpenContext {
                            reaper: &reaper,
                            clock: &clock,
                            label: &label,
                            agent_deadline: None,
                        },
                        crate::execution::task_runtime::OpenTaskBudget::CurrentV1(
                            Deadline::from_timeout(clock.clone(), Duration::from_secs(5)),
                        ),
                    )
                    .await
                    .unwrap();
                let target = TaskSetupTarget {
                    task: opened.task.as_ref(),
                    clock: clock.clone(),
                    network: "none",
                    timeout: Some(Duration::from_secs(720)),
                };
                let setup = setup_task(
                    target,
                    ExternalAgentProvider::ClaudeCode,
                    Some("2.1.0"),
                    false,
                );
                let control = async {
                    let mut yields = 0;
                    while mechanism.commands().is_empty() {
                        tokio::task::yield_now().await;
                        yields += 1;
                        assert!(yields < 128, "setup never issued its first command");
                    }
                    assert_eq!(mechanism.commands()[0].purpose, CommandPurpose::Harness);
                    assert_eq!(mechanism.stops(), 0);
                    // Just before the authored deadline the command is still
                    // live and unsettled.
                    sim.advance_to(719_999_999_999);
                    for _ in 0..32 {
                        tokio::task::yield_now().await;
                    }
                    let mut session = opened
                        .task
                        .active_session()
                        .expect("the held command is still live before the deadline");
                    let observation = session.observe(Duration::ZERO).await.unwrap();
                    assert_eq!(observation.state, CommandState::Running);
                    assert_eq!(mechanism.stops(), 0);
                    // At the deadline the runtime settles the command by Stop.
                    sim.advance_to(720_000_000_000);
                    for _ in 0..32 {
                        tokio::task::yield_now().await;
                    }
                    let mut session = opened
                        .task
                        .active_session()
                        .expect("the settled command stays retained");
                    let observation = session.observe(Duration::ZERO).await.unwrap();
                    assert!(
                        matches!(
                            observation.state,
                            CommandState::Settled {
                                cause: SettlementCause::Deadline,
                                ..
                            }
                        ),
                        "expected runtime deadline settlement, got {:?}",
                        observation.state
                    );
                    assert_eq!(mechanism.stops(), 1);
                };
                let (record, ()) = tokio::join!(setup, control);
                assert_eq!(record.failure.as_deref(), Some("provider setup timed out"));
                assert_eq!(record.wall_time_ns, 720_000_000_000);
                assert_eq!(mechanism.commands().len(), 1);
                opened.guard.close().await.unwrap();
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn codex_install_resolves_agent_binaries_before_root_links_and_probe() {
        let (record, _) = run_provider_script(
            vec![
                (127, ""),
                (0, ""),
                (0, "codex-cli 0.46.0"),
                (0, "/home/agent/.nvm/node\n/home/agent/.nvm/codex\n"),
                (0, ""),
                (0, "codex-cli 0.46.0"),
            ],
            Some("0.46.0"),
            ExternalAgentProvider::Codex,
            None,
        )
        .await;
        assert!(record.failure.is_none());
        assert_eq!(record.installed_version.as_deref(), Some("0.46.0"));
        let steps: Vec<_> = record
            .commands
            .iter()
            .map(|command| (command.name.as_str(), command.user.as_deref()))
            .collect();
        assert_eq!(
            &steps[3..],
            &[
                ("binary_paths", record.commands[0].user.as_deref()),
                ("root_symlinks", Some("root")),
                ("version_probe", record.commands[0].user.as_deref())
            ]
        );
    }

    #[test]
    fn retained_output_keeps_failure_tail_on_a_utf8_boundary() {
        let bytes = format!("{}npm ERR install failed", "α".repeat(OUTPUT_CAP));
        let tail = output_tail(bytes.as_bytes());
        assert!(tail.len() <= OUTPUT_CAP);
        assert!(!tail.starts_with('\u{fffd}'));
        assert!(tail.ends_with("npm ERR install failed"));
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn existing_cli_is_probed_and_skips_install_only_if_pin_matches() {
        let (record, runtime) = run_script(vec![(0, "2.1.0 (Claude Code)")], Some("v2.1.0")).await;
        assert!(record.failure.is_none());
        assert_eq!(record.installed_version.as_deref(), Some("2.1.0"));
        assert_eq!(runtime.commands().len(), 1);
        assert_eq!(runtime.commands()[0].purpose, CommandPurpose::Harness);
        let (record, runtime) = run_script(
            vec![(0, "2.0.0"), (0, ""), (0, "2.1.0"), (0, "2.1.0")],
            Some("2.1.0"),
        )
        .await;
        assert!(record.failure.is_none());
        let commands = runtime.commands();
        assert_eq!(
            commands[1].uid, 0,
            "only the explicit root dependency step changes identity"
        );
        assert_eq!(
            commands[0].uid, commands[2].uid,
            "installer retains the authored user"
        );
        assert!(
            commands
                .iter()
                .all(|command| command.purpose == CommandPurpose::Harness)
        );
        let (record, _) = run_script(
            vec![(0, "2.1.0"), (0, ""), (0, "2.1.0"), (0, "2.1.0")],
            Some("latest"),
        )
        .await;
        assert!(record.failure.is_none());
        assert!(
            record
                .commands
                .iter()
                .any(|command| command.name == "install")
        );
        assert_eq!(record.installed_version.as_deref(), Some("2.1.0"));
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn authored_exit_124_is_not_a_deadline_and_wrong_release_is_retained() {
        let (record, _) = run_script(vec![(127, ""), (124, "")], None).await;
        assert_eq!(
            record.failure.as_deref(),
            Some("provider system dependency installation failed")
        );
        assert_eq!(record.commands[1].exit_code, Some(124));
        let (record, _) = run_script(
            vec![(127, ""), (0, ""), (0, "2.2.0"), (0, "2.2.0")],
            Some("2.1.0"),
        )
        .await;
        assert_eq!(record.installed_version.as_deref(), Some("2.2.0"));
        assert_eq!(
            record.failure.as_deref(),
            Some("installed provider version does not match requested release")
        );
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn failed_installer_is_recorded_and_never_claims_a_version() {
        let (record, _) =
            run_script(vec![(127, ""), (0, ""), (1, "installation failed")], None).await;
        assert_eq!(
            record.failure.as_deref(),
            Some("provider installation failed")
        );
        assert!(record.installed_version.is_none());
        assert_eq!(record.commands.last().unwrap().exit_code, Some(1));
    }

    #[tokio::test(flavor = "current_thread", start_paused = true)]
    async fn successful_installer_with_missing_cli_is_still_a_setup_failure() {
        let (record, _) = run_script(vec![(127, ""), (0, ""), (0, ""), (127, "")], None).await;
        assert!(record.failure.is_some());
        assert!(record.installed_version.is_none());
        assert_eq!(record.commands.last().unwrap().name, "version_probe");
    }
}
