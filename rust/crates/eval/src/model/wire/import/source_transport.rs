// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The parsed Harbor Git transport value: HTTP userinfo is invocation-private
//! and never enters the public URL or Debug. The per-invocation credential
//! store and registry resolution stay in `aiperf-eval-execution`.
//!
//! Temporary model-tier host pending the planned `eval-model` fold.

use std::{
    fmt,
    io::{self, Write},
};

use super::registry::HarborRegistryLockError;

/// One parsed network source. HTTP credentials never enter its public URL or Debug.
#[derive(Clone, PartialEq, Eq)]
pub struct HarborGitTransport {
    public_url: String,
    credentials: Option<HttpCredentials>,
}

#[derive(Clone, PartialEq, Eq)]
struct HttpCredentials {
    encoded_userinfo: String,
    username: Vec<u8>,
    password: Option<Vec<u8>>,
}

impl fmt::Debug for HarborGitTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HarborGitTransport")
            .field("public_url", &self.public_url)
            .field(
                "credentials",
                &self.credentials.as_ref().map(|_| "<redacted>"),
            )
            .finish()
    }
}

impl HarborGitTransport {
    /// Parses Harbor's network Git forms, preserving SSH usernames as identity.
    pub fn parse(value: &str) -> Result<Self, HarborRegistryLockError> {
        let invalid = || HarborRegistryLockError::Invalid("Git URL");
        if value.is_empty() || value.bytes().any(|byte| byte.is_ascii_control()) {
            return Err(invalid());
        }
        if let Some(scheme_end) = value.find("://") {
            let url = url::Url::parse(value).map_err(|_| invalid())?;
            if !matches!(url.scheme(), "https" | "http" | "ssh" | "git")
                || url.host().is_none()
                || url.host_str().is_some_and(|host| host.starts_with('-'))
                || url.query().is_some()
                || url.fragment().is_some()
                || matches!(url.path(), "" | "/")
            {
                return Err(invalid());
            }
            if !matches!(url.scheme(), "https" | "http") {
                let username =
                    percent_encoding::percent_decode_str(url.username()).collect::<Vec<_>>();
                if username.first() == Some(&b'-') || username.iter().any(u8::is_ascii_control) {
                    return Err(invalid());
                }
                if url.password().is_some() {
                    return Err(HarborRegistryLockError::Invalid(
                        "password-bearing non-HTTP Git URL",
                    ));
                }
                return Ok(Self {
                    public_url: value.to_owned(),
                    credentials: None,
                });
            }
            let authority_end = value[scheme_end + 3..]
                .find('/')
                .map_or(value.len(), |index| scheme_end + 3 + index);
            let Some(at) = value[scheme_end + 3..authority_end].rfind('@') else {
                return Ok(Self {
                    public_url: value.to_owned(),
                    credentials: None,
                });
            };
            let at = scheme_end + 3 + at;
            let encoded_userinfo = value[scheme_end + 3..at].to_owned();
            let username = percent_encoding::percent_decode_str(url.username()).collect::<Vec<_>>();
            let password = url
                .password()
                .map(|value| percent_encoding::percent_decode_str(value).collect::<Vec<_>>());
            if username
                .iter()
                .chain(password.iter().flatten())
                .any(|byte| matches!(*byte, b'\0' | b'\r' | b'\n'))
            {
                return Err(HarborRegistryLockError::Invalid(
                    "Git credential protocol bytes",
                ));
            }
            Ok(Self {
                public_url: format!("{}{}", &value[..scheme_end + 3], &value[at + 1..]),
                credentials: Some(HttpCredentials {
                    encoded_userinfo,
                    username,
                    password,
                }),
            })
        } else {
            let (authority, path) = if let Some(end) = value.find("]:") {
                (&value[..=end], &value[end + 2..])
            } else {
                value.split_once(':').ok_or_else(invalid)?
            };
            let host = authority
                .rsplit_once('@')
                .map_or(authority, |(_, host)| host);
            if authority.starts_with(['-', '/', '.', '~'])
                || authority.contains(['/', '\\'])
                || authority.bytes().any(|byte| byte.is_ascii_whitespace())
                || host.is_empty()
                || host.starts_with('-')
                || path.is_empty()
                || path.starts_with(':')
                || (host.contains(':')
                    && host
                        .strip_prefix('[')
                        .and_then(|host| host.strip_suffix(']'))
                        .is_none_or(|host| host.parse::<std::net::Ipv6Addr>().is_err()))
            {
                return Err(invalid());
            }
            Ok(Self {
                public_url: value.to_owned(),
                credentials: None,
            })
        }
    }

    /// Public credential-redacted URL; SSH usernames remain intact.
    pub fn public_url(&self) -> &str {
        &self.public_url
    }

    /// Whether this invocation supplied HTTP userinfo.
    pub fn has_credentials(&self) -> bool {
        self.credentials.is_some()
    }

    /// Whether both username and password are available without a helper lookup.
    pub fn has_complete_credentials(&self) -> bool {
        self.credentials
            .as_ref()
            .is_some_and(|credentials| credentials.password.is_some())
    }

    /// Applies Git's longest-prefix, first-equivalent `url.*.insteadOf` rewrite once.
    /// Secret authored URL material exists only in temporary private memory here.
    pub fn rewrite(&self, rules: &[(String, String)]) -> Result<Self, HarborRegistryLockError> {
        let authored = if let Some(credentials) = &self.credentials {
            let (scheme, rest) = self
                .public_url
                .split_once("://")
                .ok_or(HarborRegistryLockError::Invalid("HTTP Git transport"))?;
            format!("{scheme}://{}@{rest}", credentials.encoded_userinfo)
        } else {
            self.public_url.clone()
        };
        let mut selected: Option<(&str, &str)> = None;
        for (base, prefix) in rules {
            if authored.starts_with(prefix)
                && selected.is_none_or(|(_, best)| prefix.len() > best.len())
            {
                selected = Some((base, prefix));
            }
        }
        let Some((base, prefix)) = selected else {
            return Ok(self.clone());
        };
        let rewritten_url = format!("{base}{}", &authored[prefix.len()..]);
        let mut rewritten = Self::parse(&rewritten_url)?;
        if let Some(credentials) = &self.credentials {
            // A scheme-only rewrite can move authored userinfo into a path. Never
            // mistake those still-secret bytes for a public URL suitable for argv.
            let start = authored.find("://").map_or(0, |index| index + 3);
            let end = start + credentials.encoded_userinfo.len();
            let retained = start.max(prefix.len());
            if retained < end {
                let authority_start = rewritten_url.find("://").map_or(0, |index| index + 3);
                let authority_end = rewritten_url[authority_start..]
                    .find('/')
                    .map_or(rewritten_url.len(), |index| authority_start + index);
                let userinfo_end = rewritten_url[authority_start..authority_end]
                    .rfind('@')
                    .map(|index| authority_start + index);
                if userinfo_end.is_none_or(|userinfo_end| {
                    base.len() + retained - prefix.len() < authority_start
                        || base.len() + end - prefix.len() > userinfo_end
                }) {
                    return Err(HarborRegistryLockError::Invalid(
                        "Git URL rewrite exposes private userinfo",
                    ));
                }
            }
            if !rewritten.public_url.starts_with("https://")
                && !rewritten.public_url.starts_with("http://")
            {
                return Err(HarborRegistryLockError::Invalid(
                    "HTTP credential transport rewrite",
                ));
            }
            if rewritten.credentials.as_ref().is_some_and(|other| {
                other.username != credentials.username
                    || other
                        .password
                        .as_ref()
                        .zip(credentials.password.as_ref())
                        .is_some_and(|(left, right)| left != right)
            }) {
                return Err(HarborRegistryLockError::Invalid(
                    "conflicting Git transport credentials",
                ));
            }
            let mut effective = credentials.clone();
            if effective.password.is_none()
                && let Some(other) = rewritten.credentials.as_ref()
                && other.password.is_some()
            {
                effective.password = other.password.clone();
                effective.encoded_userinfo = other.encoded_userinfo.clone();
            }
            rewritten.credentials = Some(effective);
        }
        Ok(rewritten)
    }

    /// Writes a Git credential-protocol request to a private subprocess stdin.
    /// This material must never be logged, serialized, or placed in an argv/config.
    pub fn write_credential_request(&self, output: &mut impl Write) -> io::Result<()> {
        writeln!(output, "url={}", self.public_url)?;
        if let Some(credentials) = &self.credentials {
            output.write_all(b"username=")?;
            output.write_all(&credentials.username)?;
            output.write_all(b"\n")?;
            if let Some(password) = &credentials.password {
                output.write_all(b"password=")?;
                output.write_all(password)?;
                output.write_all(b"\n")?;
            }
        }
        output.write_all(b"\n")
    }
}
