// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ambient `.netrc` Basic-auth credentials for dataset downloads.
//!
//! This module is the native equivalent of aiohttp's netrc lookup for the
//! public-dataset download lane ([`crate::dataset::fetch::HttpDatasetFetcher`]). That
//! lane is opt-in, exactly like the oracle's: the oracle builds its
//! public-dataset `AioHttpClient` without an explicit `trust_env`, so the
//! session uses `AioHttpDefaults.TRUST_ENV`
//! (the oracle's `aiohttp_client` transport), which is
//! `Environment.HTTP.TRUST_ENV` — `False` by default
//! (the oracle's `environment` defaults). aiohttp therefore reads
//! `.netrc` for a public dataset only when `AIPERF_HTTP_TRUST_ENV=true`, and
//! [`crate::dataset::fetch`] applies the same gate before calling into this module.
//!
//! The oracle's *remote `--input-file`* lane is a different session: it opens
//! with `trust_env=True` unconditionally
//! (the oracle's remote `http_fetch` lane). A lane that the oracle opens
//! that way opts in explicitly with `HttpDatasetFetcher::with_trust_env(true)`
//! instead of the public lane's operator opt-in; the remote `--input-file`
//! lane (`crate::dataset::remote`) is the one such lane.
//!
//! Scope and safety:
//!
//! - A credential is resolved once, for the authored dataset URL's host, and
//!   composed into that request's headers. The dataset redirect policy
//!   (`RedirectMode::DatasetDownload`) drops the whole header map on the first
//!   foreign hop and never restores a credential header — only the
//!   origin-independent `Range` and `Accept-Encoding` are re-derived — so a
//!   netrc credential can never follow
//!   a server-chosen origin — the same bound the oracle's media lane enforces
//!   with `trust_env=False` on foreign hops
//!   (the oracle's `aiohttp_transport` media lane). The oracle's
//!   *dataset* lane instead re-derives netrc per hop; that divergence is
//!   deliberate.
//! - A request that already carries an `Authorization` header (the Hugging
//!   Face bearer) never gets a netrc credential. That is aiohttp's
//!   `auth is None` precondition, and it also avoids the oracle's
//!   `Cannot combine AUTHORIZATION header with AUTH argument` failure when a
//!   caller supplies both.
//! - A URL carrying its own userinfo is never given a netrc credential: the
//!   URL is the credential source there, exactly as `strip_auth_from_url`
//!   precedes aiohttp's netrc lookup (`aiohttp/client.py`).
//! - Nothing here logs, errors on, or renders the credential. An absent,
//!   unreadable, oversized or malformed file yields no credential, which is
//!   the oracle's `netrc_from_env` outcome (`helpers.py`). A non-UTF-8
//!   file also yields nothing: CPython additionally retries it in the locale
//!   encoding, which this reader does not.
//!
//! The grammar is CPython's `netrc` module (`Python 3.11+` `_netrclex` and
//! `_parse`): whitespace-separated tokens, `"`-quoted tokens, `\` escapes, a
//! bare `#` token starting a line comment, `machine`/`default` entries with
//! `login`/`user`/`account`/`password` followers, and `macdef` bodies skipped
//! up to their blank-line terminator. `authenticators(host)` is an exact
//! machine-name lookup that falls back to the `default` entry. Newlines are
//! normalized before lexing, matching CPython's text-mode read.

use std::io::Read;
use std::path::{Path, PathBuf};

/// Longest netrc file read. A `.netrc` is a handful of lines; the ceiling keeps
/// an accidental or hostile multi-gigabyte file from being read into memory.
const MAX_NETRC_BYTES: u64 = 1 << 20;

/// The `NETRC` override aiohttp reads before falling back to the home file
/// (`aiohttp/helpers.py`).
///
/// @env type: path
/// @env default: null
/// @env description: Credential file for HTTP Basic authentication of public-dataset downloads, consulted only when `AIPERF_HTTP_TRUST_ENV` is true (Python AIPerf's `AioHttpClient` default is `trust_env=False`). When set, this path is the only source (a missing or empty value means no credentials, with no home fallback); unset falls back to `$HOME/.netrc` (`_netrc` on Windows, resolved from `USERPROFILE`). Only an exact `machine <host>` entry for the download URL's host, or a `default` entry, supplies credentials, and they are sent only to the authored dataset origin: the dataset redirect policy drops every request header on the first foreign hop. `AIPERF_*` benchmark traffic never consults this file.
const NETRC_ENV: &str = "NETRC";

/// The `Authorization` header value and the secret it was derived from.
///
/// The secret is the password as written in the file, kept so the caller can
/// register it with the transport's [`aiperf_core::model::exchange::redact::SecretValues`]
/// provenance and have it redacted from request artifacts and transport errors.
/// A response body lifted into a dataset error is outside that path.
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct NetrcCredentials {
    /// The complete `Authorization` header value (`Basic <base64>`).
    pub(crate) authorization: String,
    /// The password component, for secret provenance. Never logged.
    pub(crate) secret: String,
}

/// Count-only rendering: the base64 header is trivially reversible, so a
/// derived `Debug` would print the password to any `{:?}` sink.
impl std::fmt::Debug for NetrcCredentials {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("NetrcCredentials")
            .field(
                "authorization",
                &aiperf_core::model::exchange::redact::REDACTED_VALUE,
            )
            .field(
                "secret",
                &aiperf_core::model::exchange::redact::REDACTED_VALUE,
            )
            .finish()
    }
}

/// The netrc credential for `host`, when the ambient file has a usable entry.
///
/// `host` is the URL host without brackets or port, matching aiohttp's
/// `url.host` lookup. Returns `None` when no file is configured or readable,
/// when the file is malformed, when no `machine <host>` or `default` entry
/// exists, or when the entry cannot be encoded as RFC 7617 Basic.
#[must_use]
pub(crate) fn credentials_for_host(host: &str) -> Option<NetrcCredentials> {
    let path = netrc_path()?;
    let Some(text) = read_netrc(&path) else {
        // A file that exists but cannot be read is a degraded condition, not a
        // silent one. Only the path is named: never the contents.
        if path.is_file() {
            tracing::warn!(
                path = %path.display(),
                "unreadable .netrc credential file; dataset downloads continue without Basic auth"
            );
        }
        return None;
    };
    let Some(file) = parse(&text) else {
        tracing::warn!(
            path = %path.display(),
            "unparseable .netrc credential file; dataset downloads continue without Basic auth"
        );
        return None;
    };
    let entry = file.entry_for(host)?;
    basic_authorization(entry)
}

/// `NETRC` when set (a missing or empty value then means no credentials, with
/// no home fallback, matching aiohttp), else `$HOME/.netrc` (`_netrc` on
/// Windows, resolved from `USERPROFILE` as CPython's `Path.home()` does).
fn netrc_path() -> Option<PathBuf> {
    if let Some(raw) = aiperf_core::env::read_raw_os(NETRC_ENV) {
        return Some(PathBuf::from(raw));
    }
    let home = if cfg!(windows) {
        aiperf_core::env::read_raw_os("USERPROFILE")
            .or_else(|| aiperf_core::env::read_raw_os("HOME"))
    } else {
        aiperf_core::env::read_raw_os("HOME")
    }?;
    let name = if cfg!(windows) { "_netrc" } else { ".netrc" };
    Some(PathBuf::from(home).join(name))
}

/// Read the credential file, bounded and UTF-8 only.
///
/// A symlinked `.netrc` is followed, as the oracle and the Hugging Face token
/// file reader do: dotfile managers commonly link these into a home directory.
/// A non-regular file is refused without opening it: `NETRC` naming a FIFO
/// would otherwise block the download forever waiting for a writer. Newlines
/// are normalized to `\n` first, reproducing CPython's text-mode read
/// (`newline=None`): without it a CRLF file's `\r` terminates tokens as plain
/// whitespace and desynchronizes the comment and `macdef` rules.
fn read_netrc(path: &Path) -> Option<String> {
    let file = open_regular_file(path)?;
    let mut bytes = Vec::new();
    file.take(MAX_NETRC_BYTES + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() as u64 > MAX_NETRC_BYTES {
        return None;
    }
    let text = String::from_utf8(bytes).ok()?;
    Some(text.replace("\r\n", "\n").replace('\r', "\n"))
}

/// Open `path` for reading only when it is a regular file.
///
/// `metadata` follows a symlink (dotfile managers link `.netrc`), so a symlink
/// to a regular file is accepted and a symlink to a FIFO or device is refused.
/// On Unix the open is `O_NONBLOCK` and the check is `fstat` on the opened
/// descriptor, so a FIFO can never block the open and a swap between the check
/// and the read cannot redirect it to a non-regular file.
#[cfg(unix)]
fn open_regular_file(path: &Path) -> Option<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    let file = std::fs::OpenOptions::new()
        .read(true)
        // Harmless for a regular file; keeps a FIFO open from blocking.
        .custom_flags(libc::O_NONBLOCK)
        .open(path)
        .ok()?;
    file.metadata().ok()?.is_file().then_some(file)
}

#[cfg(not(unix))]
fn open_regular_file(path: &Path) -> Option<std::fs::File> {
    // No FIFO concept on Windows; a named pipe is not a regular file and is
    // refused by the metadata check without being opened.
    if !std::fs::metadata(path).ok()?.is_file() {
        return None;
    }
    std::fs::File::open(path).ok()
}

/// One `machine`/`default` entry's credential fields.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct Entry {
    login: String,
    account: String,
    password: String,
}

/// The parsed file: named entries in first-seen order (a repeated `machine`
/// replaces its entry in place, like CPython's `dict`) plus the `default` entry.
#[derive(Debug, Default)]
struct NetrcFile {
    machines: Vec<(String, Entry)>,
    default: Option<Entry>,
}

impl NetrcFile {
    /// CPython's `authenticators(host)`: an exact name match, then `default`.
    ///
    /// The comparison is exact because that is what CPython's `dict` lookup
    /// does, and the URL layer has already lowercased and IDNA-encoded the
    /// host. A machine name written in Unicode therefore does not match; the
    /// divergence and its workaround are deliberate.
    fn entry_for(&self, host: &str) -> Option<&Entry> {
        self.machines
            .iter()
            .find(|(name, _)| name == host)
            .map(|(_, entry)| entry)
            .or(self.default.as_ref())
    }
}

/// RFC 7617 Basic auth from one entry, or `None` when the pair is unencodable.
///
/// `basicauth_from_netrc` resolves the login as `login or account` and the
/// password as `password or ""`; `BasicAuth.encode` then latin-1 encodes
/// `login:password` and rejects a `:` in the login (`helpers.py`).
/// Both failures are pre-wire errors in the oracle, so this
/// fails closed instead of sending a malformed credential.
fn basic_authorization(entry: &Entry) -> Option<NetrcCredentials> {
    let login = if entry.login.is_empty() {
        entry.account.as_str()
    } else {
        entry.login.as_str()
    };
    if login.contains(':') {
        return None;
    }
    let mut raw = Vec::with_capacity(login.len() + entry.password.len() + 1);
    for ch in login.chars().chain([':']).chain(entry.password.chars()) {
        let code = u32::from(ch);
        let byte = u8::try_from(code).ok()?;
        raw.push(byte);
    }
    let encoded = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, raw);
    Some(NetrcCredentials {
        authorization: format!("Basic {encoded}"),
        secret: entry.password.clone(),
    })
}

/// CPython's netrc tokenizer (`_netrclex`).
struct Lexer {
    chars: Vec<char>,
    index: usize,
    /// Whether a newline was consumed while reading the last token — CPython's
    /// `lineno != saved_lineno`, which decides whether a bare `#` still has a
    /// line left to skip. A newline in the leading whitespace counts, so a
    /// blank line before a comment makes the `#` swallow nothing and the
    /// comment's words parse as entry tokens (a CPython quirk this reproduces).
    consumed_newline: bool,
}

fn is_netrc_whitespace(ch: char) -> bool {
    matches!(ch, '\n' | '\t' | '\r' | ' ')
}

impl Lexer {
    fn new(text: &str) -> Self {
        Self {
            chars: text.chars().collect(),
            index: 0,
            consumed_newline: false,
        }
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.index).copied()
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.index += 1;
        if ch == '\n' {
            self.consumed_newline = true;
        }
        Some(ch)
    }

    /// The next token, or `None` at end of input.
    fn next_token(&mut self) -> Option<String> {
        self.consumed_newline = false;
        loop {
            match self.peek() {
                Some(ch) if is_netrc_whitespace(ch) => {
                    self.bump();
                }
                Some(_) => break,
                None => return None,
            }
        }
        let mut token = String::new();
        if self.peek() == Some('"') {
            self.bump();
            loop {
                match self.bump() {
                    None => return Some(token),
                    Some('"') => return Some(token),
                    Some('\\') => match self.bump() {
                        None => return Some(token),
                        Some(escaped) => token.push(escaped),
                    },
                    Some(ch) => token.push(ch),
                }
            }
        }
        loop {
            match self.peek() {
                None => return Some(token),
                Some(ch) if is_netrc_whitespace(ch) => {
                    self.bump();
                    return Some(token);
                }
                Some('\\') => {
                    self.bump();
                    match self.bump() {
                        None => return Some(token),
                        Some(escaped) => token.push(escaped),
                    }
                }
                Some(ch) => {
                    token.push(ch);
                    self.bump();
                }
            }
        }
    }

    /// Discard the rest of the current line, including its newline.
    fn skip_line(&mut self) {
        while let Some(ch) = self.bump() {
            if ch == '\n' {
                return;
            }
        }
    }

    /// Skip a `macdef` body: whole lines from the current position until the
    /// blank line that terminates the macro. `false` when the input ends first,
    /// which CPython treats as a parse error.
    ///
    /// The first line is checked like every other one: CPython's `readline()`
    /// starts right after the character that terminated the macro name, so
    /// `macdef init \n` (a space before the newline) already reads a blank
    /// terminator line and the next `machine` entry still parses.
    fn skip_macro(&mut self) -> bool {
        loop {
            let start = self.index;
            let mut saw_newline = false;
            while let Some(ch) = self.bump() {
                if ch == '\n' {
                    saw_newline = true;
                    break;
                }
            }
            if !saw_newline {
                return false;
            }
            if self.index - start == 1 && self.chars[start] == '\n' {
                return true;
            }
        }
    }
}

/// CPython's `netrc._parse`, returning `None` for any syntax error.
fn parse(text: &str) -> Option<NetrcFile> {
    let mut lexer = Lexer::new(text);
    let mut file = NetrcFile::default();
    let mut pending: Option<String> = None;
    loop {
        let token = match pending.take() {
            Some(token) => token,
            None => match lexer.next_token() {
                Some(token) => token,
                None => break,
            },
        };
        if token.starts_with('#') {
            if token == "#" && !lexer.consumed_newline {
                lexer.skip_line();
            }
            continue;
        }
        let (name, is_default) = match token.as_str() {
            "machine" => (lexer.next_token()?, false),
            "default" => (String::from("default"), true),
            "macdef" => {
                // CPython tolerates a nameless `macdef` (it only stores the
                // macro), so a missing name is not a parse failure here.
                lexer.next_token();
                if !lexer.skip_macro() {
                    return None;
                }
                continue;
            }
            _ => return None,
        };
        if !is_default && name.is_empty() {
            return None;
        }
        let mut entry = Entry::default();
        while let Some(token) = lexer.next_token() {
            if token.starts_with('#') {
                // Unlike the top-level loop, CPython's follower loop drops the
                // rest of the line for any `#`-prefixed token, not only a bare
                // `#`, so `machine h #note login u password p` yields an entry
                // with empty fields.
                if !lexer.consumed_newline {
                    lexer.skip_line();
                }
                continue;
            }
            match token.as_str() {
                "machine" | "default" | "macdef" => {
                    pending = Some(token);
                    break;
                }
                "login" | "user" => entry.login = lexer.next_token().unwrap_or_default(),
                "account" => entry.account = lexer.next_token().unwrap_or_default(),
                "password" => entry.password = lexer.next_token().unwrap_or_default(),
                _ => return None,
            }
        }
        // CPython stores `machine default` and the `default` keyword in the one
        // `hosts['default']` slot, last write winning.
        if is_default || name == "default" {
            file.default = Some(entry);
        } else if let Some(slot) = file
            .machines
            .iter_mut()
            .find(|(existing, _)| *existing == name)
        {
            slot.1 = entry;
        } else {
            file.machines.push((name, entry));
        }
    }
    Some(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    use aiperf_test_support::env_guard::{EnvVarRestore, env_lock};

    fn credentials_from(text: &str, host: &str) -> Option<NetrcCredentials> {
        parse(text)?.entry_for(host).and_then(basic_authorization)
    }

    #[test]
    fn machine_entry_yields_rfc7617_basic_authorization() {
        let credentials = credentials_from(
            "machine example.test login user password pass\n",
            "example.test",
        )
        .expect("an exact machine entry must resolve");
        assert_eq!(credentials.authorization, "Basic dXNlcjpwYXNz");
        assert_eq!(credentials.secret, "pass");
    }

    #[test]
    fn absent_machine_and_absent_default_yield_no_credentials() {
        assert!(
            credentials_from("machine other.test login u password p\n", "example.test").is_none()
        );
    }

    #[test]
    fn default_entry_matches_any_host() {
        let credentials = credentials_from("default login user password pass\n", "any.test")
            .expect("the default entry must resolve for an unmatched host");
        assert_eq!(credentials.authorization, "Basic dXNlcjpwYXNz");
    }

    #[test]
    fn account_supplies_the_login_when_login_is_absent() {
        let credentials = credentials_from("machine h account user password pass\n", "h")
            .expect("account must fall back as the login");
        assert_eq!(credentials.authorization, "Basic dXNlcjpwYXNz");
    }

    #[test]
    fn user_keyword_is_login_and_quoted_values_and_comments_parse() {
        let credentials = credentials_from(
            "# a bare hash starts a line comment\n\
             machine h user \"quoted user\" password \"p#ss word\" # trailing\n",
            "h",
        )
        .expect("quoted values and comments must parse");
        assert_eq!(credentials.secret, "p#ss word");
        assert_eq!(
            credentials.authorization,
            format!(
                "Basic {}",
                base64::Engine::encode(
                    &base64::engine::general_purpose::STANDARD,
                    b"quoted user:p#ss word"
                )
            )
        );
    }

    #[test]
    fn macdef_body_is_skipped_up_to_its_blank_line() {
        let credentials = credentials_from(
            "macdef init\nmachine ignored login x password y\n\n\
             machine h login user password pass\n",
            "h",
        )
        .expect("the entry after a macro body must resolve");
        assert_eq!(credentials.authorization, "Basic dXNlcjpwYXNz");
        assert!(
            parse(
                "macdef init\nmachine ignored login x password y\n\n\
                   machine h login user password pass\n"
            )
            .unwrap()
            .entry_for("ignored")
            .is_none(),
            "a macro body is not an entry"
        );
    }

    /// CPython's `readline()` starts right after the character that terminated
    /// the macro name, so a space before the newline makes that newline the
    /// blank terminator line and the next entry still parses. Verified against
    /// CPython 3.13, which yields `{'h': ('user', '', 'pass')}`.
    #[test]
    fn a_macdef_name_followed_by_a_space_still_terminates_on_that_line() {
        let credentials =
            credentials_from("macdef init \nmachine h login user password pass\n", "h")
                .expect("the newline after the space is the macro terminator");
        assert_eq!(credentials.authorization, "Basic dXNlcjpwYXNz");
    }

    #[test]
    fn malformed_files_yield_no_credentials() {
        assert!(parse("nonsense h login u password p\n").is_none());
        assert!(parse("machine h bogus u\n").is_none());
        assert!(parse("machine\n").is_none());
        assert!(parse("macdef unterminated\nmachine h login u password p\n").is_none());
    }

    /// CPython's comment rule is "skip the rest of the line only when no
    /// newline was consumed while reading the `#` token", so a blank line
    /// before a comment makes the comment's words parse as entry tokens and
    /// fails the whole file. Verified against CPython 3.13:
    /// `netrc.netrc(path)` raises `bad follower token 'note'`.
    #[test]
    fn a_blank_line_before_a_comment_fails_the_whole_file_like_cpython() {
        assert!(
            parse("machine a login u password p\n\n# note\nmachine b login u password q\n")
                .is_none(),
            "a blank line before a comment must fail the file, as CPython does"
        );
        assert!(
            parse("machine a login u password p\n# note\nmachine b login u password q\n").is_some(),
            "a comment on the line right after an entry parses"
        );
        assert!(
            parse("machine a login u password p\n  # note\nmachine b login u password q\n")
                .is_some(),
            "an indented comment parses"
        );
    }

    /// CPython's two comment rules differ: at the top level only a bare `#`
    /// swallows its line, so `#comment machine x …` still parses the entry,
    /// while the follower loop swallows the line for any `#`-prefixed token,
    /// leaving `machine h #comment login u password p` with empty fields.
    /// Verified against CPython 3.13 (`hosts` is `{'x': ('u', '', 'p')}` and
    /// `{'h': ('', '', '')}` respectively).
    #[test]
    fn top_level_and_follower_hash_tokens_follow_cpython() {
        let credentials = credentials_from("#comment machine x login u password p\n", "x")
            .expect("a top-level multi-character hash token swallows no line");
        assert_eq!(credentials.authorization, "Basic dTpw");

        let credentials = credentials_from("machine h #comment login user password pass\n", "h")
            .expect("the entry itself still exists");
        assert_eq!(
            credentials.authorization, "Basic Og==",
            "the follower hash token swallows the rest of the line, leaving empty fields"
        );
    }

    /// CPython reads the file in text mode with universal newlines, so a CRLF
    /// file lexes exactly like an LF one. Without the normalization the `\r`
    /// terminates tokens as plain whitespace and the comment rule desyncs,
    /// rejecting the whole file. Verified against CPython 3.13, where both
    /// entries below parse.
    #[test]
    fn crlf_newlines_lex_like_lf() {
        let _lock = env_lock();
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("netrc");
        std::fs::write(
            &path,
            "machine a login u password p\r\n# note\r\nmachine b login user password pass\r\n",
        )
        .unwrap();
        let _netrc = EnvVarRestore::set("NETRC", &path);
        assert_eq!(
            credentials_for_host("a").unwrap().authorization,
            "Basic dTpw"
        );
        assert_eq!(
            credentials_for_host("b").unwrap().authorization,
            "Basic dXNlcjpwYXNz"
        );
    }

    /// CPython stores `machine default` and the `default` keyword in the one
    /// `hosts['default']` slot, last write winning. Verified against CPython
    /// 3.13, where the second line below wins for every unmatched host.
    #[test]
    fn a_machine_named_default_fills_the_default_slot() {
        let credentials = credentials_from(
            "default login c password d\nmachine default login user password pass\n",
            "any.test",
        )
        .expect("the last default write must win");
        assert_eq!(credentials.authorization, "Basic dXNlcjpwYXNz");
    }

    #[test]
    fn unencodable_pairs_fail_closed() {
        let colon = Entry {
            login: "us:er".into(),
            password: "pass".into(),
            ..Entry::default()
        };
        assert!(basic_authorization(&colon).is_none());
        let wide = Entry {
            login: "user".into(),
            password: "p\u{20ac}ss".into(),
            ..Entry::default()
        };
        assert!(basic_authorization(&wide).is_none());
    }

    #[test]
    fn a_repeated_machine_keeps_the_last_entry() {
        let credentials = credentials_from(
            "machine h login first password one\nmachine h login user password pass\n",
            "h",
        )
        .expect("the repeated machine must resolve");
        assert_eq!(credentials.authorization, "Basic dXNlcjpwYXNz");
    }

    /// A `NETRC` naming a FIFO must not block the download: the reader refuses
    /// a non-regular file without opening it for a blocking read.
    #[cfg(unix)]
    #[test]
    fn a_fifo_netrc_is_refused_without_blocking() {
        use std::os::unix::ffi::OsStrExt;
        let _lock = env_lock();
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("netrc-fifo");
        let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
        // SAFETY: `c_path` is a valid NUL-terminated path and `mkfifo` has no
        // aliasing requirements.
        let created = unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) };
        assert_eq!(created, 0, "mkfifo must create the FIFO");
        let _netrc = EnvVarRestore::set("NETRC", &path);
        assert!(
            credentials_for_host("h").is_none(),
            "a FIFO must yield no credential instead of blocking"
        );
    }

    #[test]
    fn netrc_env_overrides_the_home_file_and_a_missing_file_means_no_credentials() {
        // `HOME` is process-global and another test in this workspace reads it
        // without a lock, so the guard below cannot serialize against that reader.
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::netrc_env_overrides_the_home_file_and_a_missing_file_means_no_credentials"
            ),
            &[],
        ) {
            return;
        }
        let _lock = env_lock();
        let directory = tempfile::tempdir().unwrap();
        let home = directory.path().join("home");
        std::fs::create_dir(&home).unwrap();
        // The home file's name and the variable that resolves it are
        // platform-specific: the production path prefers `USERPROFILE` and
        // `_netrc` on Windows.
        let (home_var, home_file) = if cfg!(windows) {
            ("USERPROFILE", "_netrc")
        } else {
            ("HOME", ".netrc")
        };
        std::fs::write(
            home.join(home_file),
            "machine h login home password homepass\n",
        )
        .unwrap();
        let explicit = directory.path().join("explicit-netrc");
        std::fs::write(&explicit, "machine h login user password pass\n").unwrap();

        let _home = EnvVarRestore::set(home_var, &home);
        let _netrc = EnvVarRestore::set("NETRC", &explicit);
        assert_eq!(
            credentials_for_host("h").unwrap().authorization,
            "Basic dXNlcjpwYXNz"
        );

        let missing = directory.path().join("absent-netrc");
        let _missing = EnvVarRestore::set("NETRC", &missing);
        assert!(
            credentials_for_host("h").is_none(),
            "a set NETRC path that does not exist must not fall back to the home file"
        );

        let _unset = EnvVarRestore::unset("NETRC");
        assert_eq!(
            credentials_for_host("h").unwrap().authorization,
            "Basic aG9tZTpob21lcGFzcw==",
            "an unset NETRC must read the home file"
        );
    }

    #[test]
    fn files_over_the_read_ceiling_yield_no_credentials() {
        let _lock = env_lock();
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("netrc");
        let mut text = String::from("machine h login user password pass\n");
        text.push_str(&"#".repeat(MAX_NETRC_BYTES as usize));
        std::fs::write(&path, text).unwrap();
        let _netrc = EnvVarRestore::set("NETRC", &path);
        assert!(credentials_for_host("h").is_none());
    }
}
