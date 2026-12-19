// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hugging Face bearer-token resolution, matching `huggingface_hub.get_token`.
//!
//! The `hf-hub` tokenizer downloader, the pinned-revision tokenizer fetcher,
//! the finite dataset loader, and the streaming credential authority resolve
//! their token here so one precedence cannot drift into several. The accuracy
//! dataset resolver (`aiperf_workloads::accuracy::dataset`) is
//! deliberately not a consumer: every accuracy manifest repository is public,
//! so it has no gated source today, and it documents a single `HF_TOKEN` read
//! through the `aiperf-env` registry. A gated accuracy source would need to
//! migrate here.
//!
//! The contract is `huggingface_hub` 1.16.1 `utils/_auth.py`, the version the
//! pinned oracle checkout at revision `62510dc2b` pins and uses through `transformers`.
//! The Python support lock pins 2.2.0, whose `get_token` adds
//! OIDC-first (`HF_OIDC_RESOURCE`) and OAuth refresh of near-expiry on-disk
//! tokens; the precedence for the sources here is identical, and native
//! implements neither extra.
//!
//! Its precedence is:
//!
//! ```text
//! get_token() = colab_secret or environment or token_file
//! environment = clean(HF_TOKEN or HUGGING_FACE_HUB_TOKEN)
//! token_file  = clean(read(HF_TOKEN_PATH))
//! HF_TOKEN_PATH = HF_TOKEN_PATH or HF_HOME/token
//! HF_HOME       = HF_HOME or (XDG_CACHE_HOME or ~/.cache)/huggingface
//! clean(t)      = t.replace("\r", "").replace("\n", "").strip() or None
//! ```
//!
//! Two details of that contract are load-bearing rather than cosmetic:
//!
//! * Python's `or` tests truthiness *before* cleaning. An empty `HF_TOKEN` is
//!   falsy, so `HUGGING_FACE_HUB_TOKEN` is consulted; a whitespace-only
//!   `HF_TOKEN` is truthy but cleans to nothing, so it shadows
//!   `HUGGING_FACE_HUB_TOKEN` and resolution falls through to the token file.
//! * Cleaning removes every CR and LF, not just leading and trailing ones. A
//!   token file ending in `\r\n` would otherwise become an HTTP header
//!   injection vector when the value is stamped into `Authorization`. The
//!   streaming authority's `HfSecret` rejects such material instead of cleaning
//!   it; both refuse to stamp a header with an embedded newline.
//!
//! Deliberate deviations from the oracle, all toward a safer outcome:
//!
//! * An empty `HF_TOKEN_PATH`/`HF_HOME`/`XDG_CACHE_HOME` counts as unset. The
//!   oracle passes the empty string through (`Path("")` is the working
//!   directory), which is never what a user means.
//! * `~` and `$VAR`/`${VAR}` are expanded in path values, but `~user` is not:
//!   that needs a container-safe passwd lookup). On Windows
//!   the platform forms are used too: `%VAR%` expansion, and `USERPROFILE`
//!   then `HOMEDRIVE`+`HOMEPATH` for the home directory, matching `ntpath`.
//!   Expansion runs variables-then-tilde, so a variable whose value starts
//!   with `~` is also expanded; the oracle runs `expanduser` then `expandvars`
//!   and would leave that `~` literal. The direction is more capable, never
//!   less.
//! * The shared token-file read is bounded to [`MAX_TOKEN_FILE_BYTES`], and an
//!   unreadable or oversized file resolves to `None` (anonymous access) rather
//!   than failing the run. The oracle raises for a non-`FileNotFoundError`; the
//!   call sites here treat "no usable token" as "public repositories only". The
//!   streaming authority reads its own pinned file, bounded to its own
//!   `MAX_TOKEN_BYTES`, and bounds acceptance in `HfSecret` instead.
//!
//! The Google Colab secret vault is deliberately out of scope: it is a Python
//! notebook runtime facility with no native equivalent.
//!
//! No type here renders, serializes, or logs token material. [`HfTokenSource`]
//! carries only a variable name or a path, and [`resolve_hf_token`] returns the
//! value to the caller that will stamp it.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// Largest token file accepted, in bytes. Real tokens are well under 128 bytes;
/// the bound stops a mis-pointed path from pulling an arbitrary file into
/// memory.
pub const MAX_TOKEN_FILE_BYTES: u64 = 4096;

/// Environment variable carrying a Hugging Face access token.
pub const HF_TOKEN_ENV: &str = "HF_TOKEN";
/// Fallback environment variable name honored by the Python client.
pub const HF_TOKEN_ENV_LEGACY: &str = "HUGGING_FACE_HUB_TOKEN";
/// Environment variable naming the on-disk token file.
pub const HF_TOKEN_PATH_ENV: &str = "HF_TOKEN_PATH";
/// Hugging Face home directory; its `token` file is the default token path.
pub const HF_HOME_ENV: &str = "HF_HOME";
/// XDG cache root used when `HF_HOME` is unset.
pub const XDG_CACHE_HOME_ENV: &str = "XDG_CACHE_HOME";
/// Home directory used when neither `HF_HOME` nor `XDG_CACHE_HOME` is set.
pub const HOME_ENV: &str = "HOME";

/// Path-selecting Kubernetes environment settings that must be literal.
pub const KUBERNETES_LITERAL_PATH_ENV_NAMES: &[&str] = &[
    HF_TOKEN_PATH_ENV,
    HF_HOME_ENV,
    XDG_CACHE_HOME_ENV,
    HOME_ENV,
    "AWS_WEB_IDENTITY_TOKEN_FILE",
    "AWS_SHARED_CREDENTIALS_FILE",
    "AWS_CONFIG_FILE",
];

/// Writable Hugging Face cache root shared by direct and operator pod rendering.
pub const KUBERNETES_DEFAULT_HF_HOME: &str = "/tmp/aiperf/hf_home";
/// Home fallback used for pod credential analysis when HOME is unset or empty.
pub const KUBERNETES_DEFAULT_HOME: &str = "/app";

/// Whether a path is statically known without image or kubelet state.
///
/// Empty means unset. Otherwise the accepted form is an absolute POSIX literal
/// with no variable expansion, leading tilde, or parent traversal.
#[must_use]
pub fn is_static_kubernetes_path(value: &str) -> bool {
    value.is_empty()
        || (value.starts_with('/')
            && !value.contains('$')
            && value.split('/').all(|component| component != ".."))
}
/// Windows user-profile directory, the platform's `expanduser("~")` source.
#[cfg(windows)]
pub const USERPROFILE_ENV: &str = "USERPROFILE";
/// Windows home drive, joined with `HOMEPATH` when `USERPROFILE` is unset.
#[cfg(windows)]
pub const HOMEDRIVE_ENV: &str = "HOMEDRIVE";
/// Windows home path, joined with `HOMEDRIVE` when `USERPROFILE` is unset.
#[cfg(windows)]
pub const HOMEPATH_ENV: &str = "HOMEPATH";

/// Where a Hugging Face bearer token is read from.
///
/// Deliberately carries no material: only the variable name or the file path,
/// so a descriptor or a diagnostic can hold it without holding the secret.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HfTokenSource {
    /// One of the two token environment variables.
    Environment(&'static str),
    /// The on-disk token file written by `hf auth login`.
    File(PathBuf),
}

/// Resolve the token source from the process environment.
///
/// The source is returned only when it would produce a non-empty token: a
/// whitespace-only variable or an absent token file resolves to `None` so the
/// caller can fall back to anonymous access instead of pinning a dead source.
#[must_use]
pub fn resolve_hf_token_source() -> Option<HfTokenSource> {
    resolve_hf_token_source_from(|name| std::env::var_os(name), |path| path.is_file())
}

/// The injectable seam behind [`resolve_hf_token_source`].
///
/// `env` returns the raw variable value (`None` when unset); `is_present`
/// reports whether the candidate token source exists. Neither reads token
/// material from a file, so source selection stays a cheap names-and-paths
/// decision. The predicate is presence, not regular-file type: normal
/// resolution checks the file type, while the hosted boundary deliberately
/// accepts any present source (a `/dev/fd` entry, for example).
pub fn resolve_hf_token_source_from(
    env: impl Fn(&str) -> Option<OsString>,
    is_present: impl Fn(&Path) -> bool,
) -> Option<HfTokenSource> {
    if let Some((name, _)) = environment_token(&env) {
        return Some(HfTokenSource::Environment(name));
    }
    let path = token_file_path(&env)?;
    is_present(&path).then_some(HfTokenSource::File(path))
}

/// Resolve and read the token from the process environment.
#[must_use]
pub fn resolve_hf_token() -> Option<String> {
    resolve_hf_token_from(|name| std::env::var_os(name), read_token_file)
}

/// The injectable seam behind [`resolve_hf_token`].
///
/// `env` returns the raw variable value (`None` when unset); `read` returns the
/// file's contents (`None` when unreadable). The returned token is cleaned with
/// the oracle's rule and is never empty.
pub fn resolve_hf_token_from(
    env: impl Fn(&str) -> Option<OsString>,
    read: impl Fn(&Path) -> Option<String>,
) -> Option<String> {
    if let Some((_, token)) = environment_token(&env) {
        return Some(token);
    }
    let path = token_file_path(&env)?;
    read(&path).and_then(|value| clean_hf_token(&value))
}

/// The environment-variable half of the precedence, returning the chosen name
/// and its cleaned token.
///
/// Reproduces Python's `os.environ.get("HF_TOKEN") or
/// os.environ.get("HUGGING_FACE_HUB_TOKEN")` followed by `_clean_token`: an
/// empty `HF_TOKEN` falls through to the fallback name, while a whitespace-only
/// one is chosen and then cleans to nothing, so the caller moves on to the
/// token file. The raw value is read once.
fn environment_token(env: &impl Fn(&str) -> Option<OsString>) -> Option<(&'static str, String)> {
    let (name, value) = match env(HF_TOKEN_ENV) {
        Some(value) if !value.is_empty() => (HF_TOKEN_ENV, value),
        _ => (
            HF_TOKEN_ENV_LEGACY,
            env(HF_TOKEN_ENV_LEGACY).filter(|value| !value.is_empty())?,
        ),
    };
    let token = clean_hf_token(value.to_str()?)?;
    Some((name, token))
}

/// Adapt an ordered Kubernetes-style environment array to process-env lookup.
///
/// The last entry for a name wins, including an entry without a literal value.
/// This mirrors duplicate environment handling without allowing an earlier
/// literal path to leak through a later `valueFrom` entry.
pub fn env_lookup<'a>(
    entries: impl IntoIterator<Item = (&'a str, Option<&'a str>)>,
) -> impl Fn(&str) -> Option<OsString> + 'a {
    let entries: BTreeMap<&str, Option<&str>> = entries.into_iter().collect();
    move |name| {
        entries
            .get(name)
            .and_then(|value| (*value).map(OsString::from))
    }
}

/// One Kubernetes environment entry projected for credential-path analysis.
#[derive(Clone, Copy, Debug)]
pub struct KubernetesEnvEntry<'a> {
    /// Environment variable name.
    pub name: &'a str,
    /// String literal value, or `None` for an absent or non-string value.
    pub value: Option<&'a str>,
    /// Whether the entry uses `valueFrom` or a non-string `value`.
    pub has_nonliteral_value: bool,
}

/// Ordered pod environment and the static evidence needed by both preflight and
/// worker-volume custody.
#[derive(Clone, Debug)]
pub struct KubernetesCredentialEnv<'a> {
    entries: Vec<(&'a str, Option<&'a str>)>,
    /// Every path-selecting entry is a safe literal or empty.
    pub path_env_is_static: bool,
    /// The last authored HOME entry has a nonempty literal value.
    pub has_authored_home: bool,
}

impl<'a> KubernetesCredentialEnv<'a> {
    /// Look up an environment value with last-entry-wins semantics.
    pub fn lookup(&self) -> impl Fn(&str) -> Option<OsString> + 'a {
        env_lookup(self.entries.iter().copied())
    }

    /// Look up the environment used to synthesize the default HF token path,
    /// excluding an authored `HF_TOKEN_PATH` override.
    pub fn default_hf_lookup(&self) -> impl Fn(&str) -> Option<OsString> + 'a {
        env_lookup(
            self.entries
                .iter()
                .filter(|(name, _)| *name != HF_TOKEN_PATH_ENV)
                .copied(),
        )
    }
}

/// Apply the shared pod credential defaults and validate every path-selecting
/// entry. Direct rendering, preflight evidence, and worker custody all use these
/// same values so their interpretation cannot drift.
#[must_use]
pub fn kubernetes_credential_env<'a>(
    entries: impl IntoIterator<Item = KubernetesEnvEntry<'a>>,
) -> KubernetesCredentialEnv<'a> {
    kubernetes_credential_env_impl(entries, true)
}

/// Analyze declared init-container paths without synthesizing workload HF_HOME
/// or HOME defaults. Framework-owned init containers do not inherit those
/// workload settings; unknown-HOME AWS protection remains at the consumer.
#[must_use]
pub fn kubernetes_credential_env_without_defaults<'a>(
    entries: impl IntoIterator<Item = KubernetesEnvEntry<'a>>,
) -> KubernetesCredentialEnv<'a> {
    kubernetes_credential_env_impl(entries, false)
}

fn kubernetes_credential_env_impl<'a>(
    entries: impl IntoIterator<Item = KubernetesEnvEntry<'a>>,
    inject_defaults: bool,
) -> KubernetesCredentialEnv<'a> {
    let mut ordered = Vec::new();
    let mut has_hf_home = false;
    let mut path_env_is_static = true;
    for entry in entries {
        has_hf_home |= entry.name == HF_HOME_ENV;
        if KUBERNETES_LITERAL_PATH_ENV_NAMES.contains(&entry.name) {
            path_env_is_static &=
                !entry.has_nonliteral_value && entry.value.is_none_or(is_static_kubernetes_path);
        }
        ordered.push((entry.name, entry.value));
    }
    if inject_defaults && !has_hf_home {
        ordered.push((HF_HOME_ENV, Some(KUBERNETES_DEFAULT_HF_HOME)));
    }
    let has_authored_home = ordered
        .iter()
        .rev()
        .find(|(name, _)| *name == HOME_ENV)
        .and_then(|(_, value)| *value)
        .is_some_and(|value| !value.is_empty());
    if inject_defaults && !has_authored_home {
        ordered.push((HOME_ENV, Some(KUBERNETES_DEFAULT_HOME)));
    }
    KubernetesCredentialEnv {
        entries: ordered,
        path_env_is_static,
        has_authored_home,
    }
}

/// The token-file path: `HF_TOKEN_PATH`, else `HF_HOME/token`, else
/// `$XDG_CACHE_HOME/huggingface/token`, else `~/.cache/huggingface/token`.
///
/// `$VAR`/`${VAR}` and a leading `~` are expanded like the oracle's
/// `expandvars`/`expanduser`; `~user` is not (see the module docs). An empty
/// value counts as unset, keeping a stray `HF_TOKEN_PATH=` from naming the
/// process working directory.
fn token_file_path(env: &impl Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    resolve_hf_token_path_from(env, || home_directory(env), HfTokenPathStyle::Native)
}

/// Path rules of the process that will read the token, not of a preflight host.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HfTokenPathStyle {
    /// Native separators and, on Windows, percent-variable expansion.
    Native,
    /// POSIX pod paths, even when submission runs on Windows.
    Posix,
}

impl HfTokenPathStyle {
    fn is_windows(self) -> bool {
        self == Self::Native && cfg!(windows)
    }

    fn join(self, base: PathBuf, component: &str) -> PathBuf {
        if self == Self::Native {
            return base.join(component);
        }
        let mut path = base.into_os_string();
        if !path.is_empty() && !path.as_encoded_bytes().ends_with(b"/") {
            path.push("/");
        }
        path.push(component);
        PathBuf::from(path)
    }
}

/// Select and expand a token path using only explicitly supplied evidence.
///
/// This policy does not read process environment, passwd, files, or credentials.
/// `home` is consulted lazily, only for a default cache root or leading tilde;
/// the native adapter supplies its platform home lookup, while pod preflight
/// supplies only a declared pod home. Empty path variables count as unset.
/// Unresolved variables/tilde and non-Unicode values remain literal at runtime;
/// a caller proving a credential mount must reject unresolved/unknown evidence.
#[must_use]
pub fn resolve_hf_token_path_from(
    env: impl Fn(&str) -> Option<OsString>,
    home: impl Fn() -> Option<PathBuf>,
    style: HfTokenPathStyle,
) -> Option<PathBuf> {
    let non_empty = |name: &str| env(name).filter(|value| !value.is_empty());
    if let Some(path) = non_empty(HF_TOKEN_PATH_ENV) {
        return Some(expand_path(&path, &env, &home, style));
    }
    if let Some(root) = non_empty(HF_HOME_ENV) {
        return Some(style.join(expand_path(&root, &env, &home, style), "token"));
    }
    let cache = non_empty(XDG_CACHE_HOME_ENV)
        .map(|cache| expand_path(&cache, &env, &home, style))
        .or_else(|| home().map(|home| style.join(home, ".cache")))?;
    Some(style.join(style.join(cache, "huggingface"), "token"))
}

/// The current user's home directory, matching `os.path.expanduser("~")`.
///
/// Windows uses `USERPROFILE`, then `HOMEDRIVE`+`HOMEPATH`; POSIX uses `HOME`,
/// then the passwd database. The oracle's `default_home` is
/// `expanduser("~")/.cache`, so this is the same source that decides whether
/// `hf auth login`'s default token file is found.
fn home_directory(env: &impl Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    #[cfg(windows)]
    {
        if let Some(profile) = env(USERPROFILE_ENV).filter(|value| !value.is_empty()) {
            return Some(PathBuf::from(profile));
        }
        let path = env(HOMEPATH_ENV).filter(|value| !value.is_empty())?;
        let mut home = env(HOMEDRIVE_ENV)
            .filter(|value| !value.is_empty())
            .unwrap_or_default();
        home.push(path);
        Some(PathBuf::from(home))
    }
    #[cfg(unix)]
    {
        env(HOME_ENV)
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
            .or_else(passwd_home)
    }
    #[cfg(all(not(unix), not(windows)))]
    {
        env(HOME_ENV)
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
    }
}

/// The POSIX passwd-database home, the fallback `os.path.expanduser("~")` uses
/// when `HOME` is unset (for example in some service or container contexts).
#[cfg(unix)]
pub fn passwd_home() -> Option<PathBuf> {
    use std::ffi::{CStr, OsStr};
    use std::os::unix::ffi::OsStrExt as _;
    // SAFETY: `getpwuid_r` writes only into the caller-owned `pwd` and `buffer`.
    // `result` is checked before `pw_dir` is dereferenced, and the `CStr` borrows
    // `buffer`, which outlives the copy into `PathBuf`.
    unsafe {
        let mut pwd: libc::passwd = std::mem::zeroed();
        // `c_char` is `i8` on some targets and `u8` on others (e.g. Linux
        // AArch64), so the buffer must be typed as `libc::c_char`.
        let mut buffer = vec![0 as libc::c_char; 1024];
        loop {
            let mut result: *mut libc::passwd = std::ptr::null_mut();
            let status = libc::getpwuid_r(
                libc::getuid(),
                &mut pwd,
                buffer.as_mut_ptr(),
                buffer.len(),
                &mut result,
            );
            if status == libc::ERANGE && buffer.len() < 65_536 {
                buffer.resize(buffer.len() * 2, 0 as libc::c_char);
                continue;
            }
            if status != 0 || result.is_null() || pwd.pw_dir.is_null() {
                return None;
            }
            let bytes = CStr::from_ptr(pwd.pw_dir).to_bytes();
            return (!bytes.is_empty()).then(|| PathBuf::from(OsStr::from_bytes(bytes)));
        }
    }
}

/// Expand `$VAR`/`${VAR}` (the oracle's `os.path.expandvars`) and a leading
/// `~`/`~/` (plus `~\` on Windows), matching `os.path.expanduser` for the
/// current user.
///
/// An unset variable and an unmatched `$` are left literal, matching CPython.
/// A non-Unicode value is used literally: the oracle's environment is text.
fn expand_path(
    raw: &std::ffi::OsStr,
    env: &impl Fn(&str) -> Option<OsString>,
    home: &impl Fn() -> Option<PathBuf>,
    style: HfTokenPathStyle,
) -> PathBuf {
    let Some(raw) = raw.to_str() else {
        return PathBuf::from(raw);
    };
    let expanded = expand_vars(raw, env, style);
    let rest = match expanded.strip_prefix('~') {
        Some(rest)
            if rest.is_empty()
                || rest.starts_with('/')
                || (style.is_windows() && rest.starts_with('\\')) =>
        {
            rest
        }
        _ => return PathBuf::from(expanded),
    };
    match home() {
        Some(home) => {
            let rest =
                rest.trim_start_matches(|ch| ch == '/' || (style.is_windows() && ch == '\\'));
            if rest.is_empty() {
                home
            } else {
                style.join(home, rest)
            }
        }
        // No home: leave the tilde form literal.
        None => PathBuf::from(expanded),
    }
}

/// Resolve a pod token-file path using the shared policy and declared pod HOME.
///
/// Never consult the CLI host's passwd database or Windows profile, and keep
/// POSIX separators even when submission runs on Windows. Callers proving a
/// credential mount must still reject unresolved or nonliteral path evidence.
#[must_use]
pub fn token_file_path_posix(env: &impl Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    resolve_hf_token_path_from(
        env,
        || {
            env(HOME_ENV)
                .filter(|value| !value.is_empty())
                .map(PathBuf::from)
        },
        HfTokenPathStyle::Posix,
    )
}

/// The subset of `os.path.expandvars` that applies to the target process.
fn expand_vars(
    raw: &str,
    env: &impl Fn(&str) -> Option<OsString>,
    style: HfTokenPathStyle,
) -> String {
    let expanded = expand_dollar_vars(raw, env);
    if style.is_windows() {
        expand_percent_vars(&expanded, env)
    } else {
        expanded
    }
}

/// POSIX `$VAR`/`${VAR}` expansion.
fn expand_dollar_vars(raw: &str, env: &impl Fn(&str) -> Option<OsString>) -> String {
    if !raw.contains('$') {
        return raw.to_owned();
    }
    let bytes = raw.as_bytes();
    let mut expanded = String::with_capacity(raw.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] != b'$' {
            let Some(ch) = raw[index..].chars().next() else {
                break;
            };
            expanded.push(ch);
            index += ch.len_utf8();
            continue;
        }
        if bytes.get(index + 1) == Some(&b'{') {
            if let Some(close) = raw[index + 2..].find('}') {
                let name = &raw[index + 2..index + 2 + close];
                match env(name) {
                    Some(value) => expanded.push_str(&value.to_string_lossy()),
                    None => expanded.push_str(&raw[index..=index + 2 + close]),
                }
                index += 2 + close + 1;
                continue;
            }
            expanded.push('$');
            index += 1;
            continue;
        }
        let start = index + 1;
        let mut end = start;
        while end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
            end += 1;
        }
        if end == start {
            expanded.push('$');
            index += 1;
            continue;
        }
        match env(&raw[start..end]) {
            Some(value) => expanded.push_str(&value.to_string_lossy()),
            None => expanded.push_str(&raw[index..end]),
        }
        index = end;
    }
    expanded
}

/// Windows `%VAR%` expansion, the other syntax `ntpath.expandvars` accepts.
fn expand_percent_vars(raw: &str, env: &impl Fn(&str) -> Option<OsString>) -> String {
    let mut expanded = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(start) = rest.find('%') {
        expanded.push_str(&rest[..start]);
        let after = &rest[start + 1..];
        let Some(end) = after.find('%') else {
            expanded.push('%');
            expanded.push_str(after);
            return expanded;
        };
        let name = &after[..end];
        match env(name) {
            Some(value) => expanded.push_str(&value.to_string_lossy()),
            None => {
                expanded.push('%');
                expanded.push_str(name);
                expanded.push('%');
            }
        }
        rest = &after[end + 1..];
    }
    expanded.push_str(rest);
    expanded
}

/// Read a token file with the [`MAX_TOKEN_FILE_BYTES`] bound.
///
/// An unreadable, non-Unicode, or oversized file resolves to `None`; the
/// caller treats that as anonymous access (see the module docs).
fn read_token_file(path: &Path) -> Option<String> {
    use std::io::Read as _;
    let file = std::fs::File::open(path).ok()?;
    let mut bytes = Vec::new();
    file.take(MAX_TOKEN_FILE_BYTES + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() as u64 > MAX_TOKEN_FILE_BYTES {
        return None;
    }
    String::from_utf8(bytes).ok()
}

/// `huggingface_hub.utils._auth._clean_token`: drop every CR and LF, then trim,
/// and treat an empty result as absent.
#[must_use]
pub fn clean_hf_token(value: &str) -> Option<String> {
    let cleaned = value.replace(['\r', '\n'], "");
    let cleaned = cleaned.trim_matches(is_python_space);
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned.to_owned())
    }
}

/// `str.isspace()` for the characters `char::is_whitespace` does not cover: the
/// ASCII information separators U+001C..=U+001F. Without them a token could
/// keep a leading/trailing control byte that Python would strip.
fn is_python_space(ch: char) -> bool {
    ch.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&ch)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build an `env` closure from pairs; unlisted names are unset.
    fn env_of(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<OsString> {
        move |name| {
            pairs
                .iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| OsString::from(*value))
        }
    }

    /// Every candidate path is reported absent.
    fn no_file(_: &Path) -> bool {
        false
    }

    #[test]
    fn hf_token_wins_over_the_legacy_name() {
        let env = env_of(&[(HF_TOKEN_ENV, "primary"), (HF_TOKEN_ENV_LEGACY, "fallback")]);
        assert_eq!(
            resolve_hf_token_from(env, |_| None).as_deref(),
            Some("primary")
        );
    }

    #[test]
    fn legacy_name_is_honored_when_hf_token_is_absent_or_empty() {
        let legacy_only = env_of(&[(HF_TOKEN_ENV_LEGACY, "fallback")]);
        assert_eq!(
            resolve_hf_token_from(legacy_only, |_| None).as_deref(),
            Some("fallback")
        );

        // An empty HF_TOKEN is falsy in Python's `or`, so the fallback name wins.
        let empty_primary = env_of(&[(HF_TOKEN_ENV, ""), (HF_TOKEN_ENV_LEGACY, "fallback")]);
        assert_eq!(
            resolve_hf_token_from(empty_primary, |_| None).as_deref(),
            Some("fallback")
        );
    }

    #[test]
    fn whitespace_only_hf_token_shadows_legacy_and_falls_through_to_the_file() {
        let env = env_of(&[
            (HF_TOKEN_ENV, "   "),
            (HF_TOKEN_ENV_LEGACY, "fallback"),
            (HF_TOKEN_PATH_ENV, "/tmp/hf/token"),
        ]);
        let read = |path: &Path| (path == Path::new("/tmp/hf/token")).then(|| "from-file".into());
        assert_eq!(
            resolve_hf_token_from(env, read).as_deref(),
            Some("from-file")
        );
    }

    #[cfg(unix)]
    #[test]
    fn token_file_path_precedence() {
        assert_eq!(
            token_file_path(&env_of(&[
                (HF_TOKEN_PATH_ENV, "/explicit/token"),
                (HF_HOME_ENV, "/home/hf"),
                (XDG_CACHE_HOME_ENV, "/xdg"),
                (HOME_ENV, "/home/user"),
            ])),
            Some(PathBuf::from("/explicit/token"))
        );
        assert_eq!(
            token_file_path(&env_of(&[
                (HF_HOME_ENV, "/home/hf"),
                (XDG_CACHE_HOME_ENV, "/xdg"),
                (HOME_ENV, "/home/user"),
            ])),
            Some(PathBuf::from("/home/hf/token"))
        );
        assert_eq!(
            token_file_path(&env_of(&[
                (XDG_CACHE_HOME_ENV, "/xdg"),
                (HOME_ENV, "/home/user"),
            ])),
            Some(PathBuf::from("/xdg/huggingface/token"))
        );
        assert_eq!(
            token_file_path(&env_of(&[(HOME_ENV, "/home/user")])),
            Some(PathBuf::from("/home/user/.cache/huggingface/token"))
        );
        // With no path variables, the default is the user's home; on Unix that
        // falls back to the passwd database when HOME is unset.
        assert_eq!(
            token_file_path(&env_of(&[])),
            home_directory(&env_of(&[])).map(|home| home.join(".cache/huggingface/token"))
        );
    }

    #[cfg(unix)]
    #[test]
    fn empty_paths_count_as_unset() {
        assert_eq!(
            token_file_path(&env_of(&[
                (HF_TOKEN_PATH_ENV, ""),
                (HF_HOME_ENV, ""),
                (XDG_CACHE_HOME_ENV, ""),
                (HOME_ENV, "/home/user"),
            ])),
            Some(PathBuf::from("/home/user/.cache/huggingface/token"))
        );
    }

    #[test]
    fn ordered_env_lookup_preserves_runtime_path_precedence() {
        let env = env_lookup([
            (HF_TOKEN_PATH_ENV, Some("/wrong/token")),
            (HF_TOKEN_PATH_ENV, Some("")),
            (HF_HOME_ENV, Some("/first")),
            (HF_HOME_ENV, Some("~/hf/")),
            (HOME_ENV, Some("/home/user/")),
        ]);
        assert_eq!(
            token_file_path_posix(&env),
            Some(PathBuf::from("/home/user/hf/token"))
        );

        let env = env_lookup([
            (HF_TOKEN_PATH_ENV, Some("/wrong/token")),
            (HF_TOKEN_PATH_ENV, Some("")),
            (HF_HOME_ENV, Some("/mnt/hf")),
        ]);
        assert_eq!(
            token_file_path_posix(&env),
            Some(PathBuf::from("/mnt/hf/token"))
        );
    }

    #[test]
    fn static_kubernetes_paths_do_not_depend_on_image_state() {
        assert!(is_static_kubernetes_path(""));
        assert!(is_static_kubernetes_path("/mnt/hf/token"));
        assert!(is_static_kubernetes_path("/mnt/hf/"));
        for value in [
            "secrets/token",
            "~/token",
            "$HF_HOME/token",
            "$(HF_HOME)/token",
            "../token",
            "/mnt/../token",
        ] {
            assert!(!is_static_kubernetes_path(value), "accepted {value}");
        }
    }

    #[test]
    fn kubernetes_credential_env_owns_pod_defaults_and_the_literal_gate() {
        let credential = kubernetes_credential_env([KubernetesEnvEntry {
            name: HF_TOKEN_PATH_ENV,
            value: Some("/explicit/token"),
            has_nonliteral_value: false,
        }]);
        assert!(credential.path_env_is_static);
        assert!(!credential.has_authored_home);
        let env = credential.lookup();
        assert_eq!(
            env(HF_HOME_ENV),
            Some(OsString::from(KUBERNETES_DEFAULT_HF_HOME))
        );
        assert_eq!(env(HOME_ENV), Some(OsString::from(KUBERNETES_DEFAULT_HOME)));
        assert_eq!(
            token_file_path_posix(&credential.default_hf_lookup()),
            Some(PathBuf::from(KUBERNETES_DEFAULT_HF_HOME).join("token"))
        );

        let invalid = kubernetes_credential_env([KubernetesEnvEntry {
            name: HF_HOME_ENV,
            value: None,
            has_nonliteral_value: true,
        }]);
        assert!(!invalid.path_env_is_static);
        assert_eq!(invalid.lookup()(HF_HOME_ENV), None);

        let declared = kubernetes_credential_env_without_defaults([KubernetesEnvEntry {
            name: "SHARED_CONFIG",
            value: Some("kept"),
            has_nonliteral_value: false,
        }]);
        let declared_env = declared.lookup();
        assert_eq!(declared_env(HF_HOME_ENV), None);
        assert_eq!(declared_env(HOME_ENV), None);
        assert_eq!(declared_env("SHARED_CONFIG"), Some(OsString::from("kept")));
    }

    #[test]
    fn kubernetes_posix_paths_do_not_use_the_host_profile() {
        let env = env_lookup([
            (HF_HOME_ENV, Some("~/hf/")),
            (HOME_ENV, Some("/home/pod/")),
            ("USERPROFILE", Some(r"C:\Users\host")),
        ]);
        assert_eq!(
            token_file_path_posix(&env).unwrap().to_str(),
            Some("/home/pod/hf/token")
        );

        let env = env_lookup([("USERPROFILE", Some(r"C:\Users\host"))]);
        assert_eq!(token_file_path_posix(&env), None);

        let env = env_lookup([
            (HF_HOME_ENV, Some("/auth/%ROOT%")),
            ("ROOT", Some("host-only")),
        ]);
        assert_eq!(
            token_file_path_posix(&env).unwrap().to_str(),
            Some("/auth/%ROOT%/token")
        );

        let env = env_lookup([(HOME_ENV, Some("/home/pod"))]);
        assert_eq!(
            token_file_path_posix(&env).unwrap().to_str(),
            Some("/home/pod/.cache/huggingface/token")
        );
    }

    #[cfg(unix)]
    #[test]
    fn path_values_expand_variables_and_tilde() {
        // Deliberate deviation: variables expand before the tilde, so a
        // variable whose value starts with `~` is also expanded. The oracle
        // applies `expanduser` then `expandvars` and would leave `~/hf/token`
        // literal; this direction is more capable, never less.
        let env = env_of(&[
            (HF_TOKEN_PATH_ENV, "$HF_HOME/token"),
            (HF_HOME_ENV, "~/hf"),
            (HOME_ENV, "/home/user"),
        ]);
        assert_eq!(
            token_file_path(&env),
            Some(PathBuf::from("/home/user/hf/token"))
        );

        let env = env_of(&[
            (HF_TOKEN_PATH_ENV, "${CUSTOM}/token"),
            ("CUSTOM", "/custom"),
        ]);
        assert_eq!(token_file_path(&env), Some(PathBuf::from("/custom/token")));

        // An unset variable is left literal, as CPython does.
        let env = env_of(&[(HF_TOKEN_PATH_ENV, "$UNSET/token")]);
        assert_eq!(token_file_path(&env), Some(PathBuf::from("$UNSET/token")));

        // `~user` is not expanded, and a backslash is not a POSIX separator.
        let env = env_of(&[(HF_TOKEN_PATH_ENV, "~bob/token"), (HOME_ENV, "/home/user")]);
        assert_eq!(token_file_path(&env), Some(PathBuf::from("~bob/token")));
        let env = env_of(&[(HF_TOKEN_PATH_ENV, r"~\hf\token"), (HOME_ENV, "/home/user")]);
        assert_eq!(token_file_path(&env), Some(PathBuf::from(r"~\hf\token")));
    }

    #[test]
    fn explicit_posix_policy_is_lazy_and_does_not_use_native_home_or_separators() {
        for (pairs, expected) in [
            (&[(HF_TOKEN_PATH_ENV, "/auth/token")][..], "/auth/token"),
            (&[(HF_HOME_ENV, "/auth")][..], "/auth/token"),
            (
                &[(HF_HOME_ENV, ""), (XDG_CACHE_HOME_ENV, "/auth")][..],
                "/auth/huggingface/token",
            ),
            (
                &[(HF_TOKEN_PATH_ENV, "${ROOT}/token"), ("ROOT", "/auth")][..],
                "/auth/token",
            ),
            (&[(HF_TOKEN_PATH_ENV, "/auth/%ROOT%")][..], "/auth/%ROOT%"),
        ] {
            let env = |name: &str| {
                pairs
                    .iter()
                    .find(|(key, _)| *key == name)
                    .map(|(_, value)| OsString::from(*value))
            };
            let path = resolve_hf_token_path_from(
                env,
                || panic!("explicit path needs no home lookup"),
                HfTokenPathStyle::Posix,
            )
            .unwrap();
            assert_eq!(path.to_str(), Some(expected));
        }
        assert_eq!(
            resolve_hf_token_path_from(|_| None, || None, HfTokenPathStyle::Posix),
            None
        );
        let path = resolve_hf_token_path_from(
            env_of(&[(HF_HOME_ENV, ""), (XDG_CACHE_HOME_ENV, "")]),
            || Some(PathBuf::from("/pod/home")),
            HfTokenPathStyle::Posix,
        )
        .unwrap();
        assert_eq!(path.to_str(), Some("/pod/home/.cache/huggingface/token"));
    }

    #[test]
    fn explicit_posix_policy_expands_variables_before_tilde_and_retains_unknowns() {
        let path = resolve_hf_token_path_from(
            env_of(&[(HF_TOKEN_PATH_ENV, "$ROOT/token"), ("ROOT", "~/hf")]),
            || Some(PathBuf::from("/pod")),
            HfTokenPathStyle::Posix,
        )
        .unwrap();
        assert_eq!(path.to_str(), Some("/pod/hf/token"));
        for raw in [
            "/auth/$MISSING/token",
            "~user/token",
            "~/token",
            r"~\hf\token",
        ] {
            let path = resolve_hf_token_path_from(
                |name| (name == HF_TOKEN_PATH_ENV).then(|| raw.into()),
                || None,
                HfTokenPathStyle::Posix,
            )
            .unwrap();
            assert_eq!(path.to_str(), Some(raw));
        }
    }

    #[cfg(unix)]
    #[test]
    fn native_non_unicode_explicit_path_stays_literal_without_home_lookup() {
        use std::os::unix::ffi::OsStringExt as _;
        let raw = OsString::from_vec(b"/auth/\xff$HOME".to_vec());
        let path = resolve_hf_token_path_from(
            |name| (name == HF_TOKEN_PATH_ENV).then(|| raw.clone()),
            || panic!("non-Unicode explicit path is literal"),
            HfTokenPathStyle::Native,
        )
        .unwrap();
        assert_eq!(path.into_os_string(), raw);
    }

    #[test]
    fn oversized_or_unreadable_token_files_are_ignored() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("token");
        std::fs::write(&path, "x".repeat((MAX_TOKEN_FILE_BYTES + 1) as usize)).unwrap();
        assert_eq!(read_token_file(&path), None);
        assert_eq!(read_token_file(&directory.path().join("missing")), None);

        std::fs::write(&path, "  bounded-token \n").unwrap();
        let path_str = path.to_str().unwrap();
        let env = |name: &str| (name == HF_TOKEN_PATH_ENV).then(|| OsString::from(path_str));
        assert_eq!(
            resolve_hf_token_from(env, read_token_file).as_deref(),
            Some("bounded-token")
        );
    }

    #[test]
    fn source_selection_reports_the_chosen_kind() {
        let env = env_of(&[(HF_TOKEN_ENV_LEGACY, "fallback")]);
        assert_eq!(
            resolve_hf_token_source_from(env, no_file),
            Some(HfTokenSource::Environment(HF_TOKEN_ENV_LEGACY))
        );

        let env = env_of(&[(HF_TOKEN_PATH_ENV, "/tmp/hf/token")]);
        assert_eq!(
            resolve_hf_token_source_from(env, |path| path == Path::new("/tmp/hf/token")),
            Some(HfTokenSource::File(PathBuf::from("/tmp/hf/token")))
        );

        // A named path that does not exist is not a source.
        assert_eq!(
            resolve_hf_token_source_from(env_of(&[(HF_TOKEN_PATH_ENV, "/tmp/hf/token")]), no_file),
            None
        );
    }

    #[test]
    fn clean_token_matches_the_oracle() {
        assert_eq!(clean_hf_token("  hf_token \n"), Some("hf_token".into()));
        // Interior CR/LF are removed, not merely trimmed.
        assert_eq!(clean_hf_token("hf_\r\ntoken"), Some("hf_token".into()));
        assert_eq!(clean_hf_token("   \r\n\t "), None);
        assert_eq!(clean_hf_token(""), None);
    }

    #[test]
    fn clean_token_strips_python_whitespace_including_ascii_separators() {
        // Python's `str.strip()` treats U+001C..=U+001F as whitespace; Rust's
        // `char::is_whitespace` does not.
        assert_eq!(clean_hf_token("\u{1c}tok\u{1f}"), Some("tok".into()));
    }

    #[cfg(unix)]
    #[test]
    fn home_directory_falls_back_to_passwd_when_home_is_unset() {
        // Containers may have no passwd entry for the current UID; the fallback
        // must match the platform lookup, including its absence.
        assert_eq!(home_directory(&env_of(&[])), passwd_home());
    }

    #[cfg(windows)]
    #[test]
    fn windows_home_and_percent_expansion_match_ntpath() {
        let env = env_of(&[(USERPROFILE_ENV, r"C:\Users\me")]);
        assert_eq!(home_directory(&env), Some(PathBuf::from(r"C:\Users\me")));

        let env = env_of(&[(HOMEDRIVE_ENV, "C:"), (HOMEPATH_ENV, r"\Users\me")]);
        assert_eq!(home_directory(&env), Some(PathBuf::from(r"C:\Users\me")));

        let env = env_of(&[
            (HF_TOKEN_PATH_ENV, r"%CUSTOM%\token"),
            ("CUSTOM", r"C:\custom"),
        ]);
        assert_eq!(
            token_file_path(&env),
            Some(PathBuf::from(r"C:\custom\token"))
        );
    }

    #[cfg(windows)]
    #[test]
    fn windows_backslash_tilde_token_path_reads_expanded_file() {
        let env = env_of(&[
            (HF_TOKEN_PATH_ENV, r"~\hf\token"),
            (USERPROFILE_ENV, r"C:\Users\me"),
        ]);
        let expected = PathBuf::from(r"C:\Users\me\hf\token");
        assert_eq!(token_file_path(&env), Some(expected.clone()));

        let read =
            |path: &Path| (path == expected.as_path()).then(|| "from-windows-profile".to_owned());
        assert_eq!(
            resolve_hf_token_from(env, read).as_deref(),
            Some("from-windows-profile")
        );
    }

    #[test]
    fn source_debug_never_carries_material() {
        let source = HfTokenSource::Environment(HF_TOKEN_ENV);
        assert_eq!(format!("{source:?}"), "Environment(\"HF_TOKEN\")");
        let source = HfTokenSource::File(PathBuf::from("/tmp/hf/token"));
        assert_eq!(format!("{source:?}"), "File(\"/tmp/hf/token\")");
    }
}
