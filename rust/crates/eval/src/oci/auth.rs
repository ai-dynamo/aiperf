// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit credential authority and bounded HTTP authentication challenges.

use std::{collections::BTreeMap, fs::File, path::Path};
#[cfg(unix)]
use std::{
    fs::OpenOptions,
    os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt},
};

#[cfg(unix)]
use serde::Deserialize;

use base64::Engine;
use reqwest::header::{HeaderMap, HeaderValue, WWW_AUTHENTICATE};
use url::Url;

use crate::oci::RegistryError;

/// Explicit Basic credentials and the exact HTTPS origins authorized to receive them.
/// These values are never serialized, loaded from ambient environment or logged.
pub struct RegistryCredentials {
    pub(crate) registry: Url,
    pub(crate) basic: HeaderValue,
    pub(crate) token_origins: Vec<Url>,
}

impl std::fmt::Debug for RegistryCredentials {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("RegistryCredentials(<redacted>)")
    }
}

impl RegistryCredentials {
    /// Admit one explicit Docker `config.json` / imagePullSecret `auths` file.
    /// Select exactly one entry matching the expected HTTPS registry origin; never
    /// discover files, inspect environment variables, or execute credential helpers.
    /// Token-service credential authority is supplied separately by the caller.
    /// Final symlinks, nonregular/writable-by-others files, oversized JSON, missing
    /// entries and ambiguous aliases fail closed without exposing file contents/paths.
    /// Platforms without Unix descriptor admission refuse with `CredentialFile`.
    pub fn from_file(
        path: &Path,
        registry_origin: &str,
        token_origins: &[&str],
    ) -> Result<Self, RegistryError> {
        #[cfg(not(unix))]
        {
            let _ = (path, registry_origin, token_origins);
            Err(RegistryError::CredentialFile)
        }
        #[cfg(unix)]
        {
            parse_origin(registry_origin)?;
            let file = OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
                .open(path)
                .map_err(|_| RegistryError::CredentialFile)?;
            Self::from_open_file(&file, registry_origin, token_origins)
        }
    }

    /// Parse an explicitly admitted regular descriptor without reopening its path
    /// or changing its shared offset. The caller owns provenance admission (for
    /// example, a beneath-root verified Kubernetes `..data` Secret projection).
    /// This is not permission to follow arbitrary untrusted symlinks. Parsing,
    /// bounds, mode checks, origin selection and errors match `from_file` exactly.
    pub fn from_open_file(
        file: &File,
        registry_origin: &str,
        token_origins: &[&str],
    ) -> Result<Self, RegistryError> {
        #[cfg(not(unix))]
        {
            let _ = (file, registry_origin, token_origins);
            Err(RegistryError::CredentialFile)
        }
        #[cfg(unix)]
        {
            let origin = parse_origin(registry_origin)?;
            let metadata = file.metadata().map_err(|_| RegistryError::CredentialFile)?;
            if !metadata.is_file() || metadata.len() > 128 * 1024 || metadata.mode() & 0o022 != 0 {
                return Err(RegistryError::CredentialFile);
            }
            let mut bytes = Vec::new();
            let mut chunk = [0; 4096];
            loop {
                let count = match file.read_at(&mut chunk, bytes.len() as u64) {
                    Ok(count) => count,
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => return Err(RegistryError::CredentialFile),
                };
                if count == 0 {
                    break;
                }
                if bytes.len().saturating_add(count) > 128 * 1024 {
                    return Err(RegistryError::CredentialFile);
                }
                bytes.extend_from_slice(&chunk[..count]);
            }
            let config: DockerConfig =
                serde_json::from_slice(&bytes).map_err(|_| RegistryError::CredentialFile)?;
            if config
                .creds_store
                .as_ref()
                .is_some_and(|value| !value.is_empty())
                || !config.cred_helpers.is_empty()
            {
                return Err(RegistryError::UnsupportedCredentials);
            }
            let mut selected = None;
            for (key, entry) in config.auths {
                let candidate = if key.contains("://") {
                    key
                } else {
                    format!("https://{key}")
                };
                if parse_origin(&candidate).is_ok_and(|candidate| same_origin(&candidate, &origin))
                {
                    if selected.is_some() {
                        return Err(RegistryError::CredentialFile);
                    }
                    selected = Some(entry);
                }
            }
            let entry = selected.ok_or(RegistryError::CredentialFile)?;
            if entry
                .identitytoken
                .as_ref()
                .is_some_and(|value| !value.is_empty())
                || entry
                    .registrytoken
                    .as_ref()
                    .is_some_and(|value| !value.is_empty())
            {
                return Err(RegistryError::UnsupportedCredentials);
            }
            let (username, password) = match (entry.auth, entry.username, entry.password) {
                (Some(auth), username, password) => {
                    let decoded = base64::engine::general_purpose::STANDARD
                        .decode(auth)
                        .map_err(|_| RegistryError::CredentialFile)?;
                    let decoded =
                        String::from_utf8(decoded).map_err(|_| RegistryError::CredentialFile)?;
                    let (decoded_user, decoded_password) = decoded
                        .split_once(':')
                        .ok_or(RegistryError::CredentialFile)?;
                    // kubectl-created imagePullSecrets commonly retain both forms.
                    // Accept redundant agreement, never choose between contradictory secrets.
                    if username.as_ref().is_some_and(|value| value != decoded_user)
                        || password
                            .as_ref()
                            .is_some_and(|value| value != decoded_password)
                    {
                        return Err(RegistryError::CredentialFile);
                    }
                    (decoded_user.to_owned(), decoded_password.to_owned())
                }
                (None, Some(username), Some(password)) => (username, password),
                _ => return Err(RegistryError::CredentialFile),
            };
            Self::basic(registry_origin, &username, &password, token_origins)
                .map_err(|_| RegistryError::CredentialFile)
        }
    }

    /// Bind credentials to one registry and explicitly trusted token-service origins.
    /// The registry's own origin is always eligible; cross-origin credential delivery
    /// requires a separate entry, never authority inferred from a server challenge.
    pub fn basic(
        registry: &str,
        username: &str,
        password: &str,
        token_origins: &[&str],
    ) -> Result<Self, RegistryError> {
        let registry = parse_origin(registry)?;
        if username.is_empty()
            || username.contains(':')
            || username.chars().any(char::is_control)
            || password.chars().any(char::is_control)
            || username.len().saturating_add(password.len()) > 64 * 1024
            || token_origins.len() > 32
        {
            return Err(RegistryError::Request);
        }
        let encoded =
            base64::engine::general_purpose::STANDARD.encode(format!("{username}:{password}"));
        let mut basic = HeaderValue::from_str(&format!("Basic {encoded}"))
            .map_err(|_| RegistryError::Request)?;
        basic.set_sensitive(true);
        let token_origins = token_origins
            .iter()
            .map(|origin| parse_origin(origin))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            registry,
            basic,
            token_origins,
        })
    }

    pub(crate) fn authorizes_token(&self, url: &Url) -> bool {
        same_origin(&self.registry, url)
            || self
                .token_origins
                .iter()
                .any(|origin| same_origin(origin, url))
    }
}

#[cfg(unix)]
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct DockerConfig {
    #[serde(deserialize_with = "unique_auths")]
    auths: BTreeMap<String, DockerEntry>,
    creds_store: Option<String>,
    #[serde(default)]
    cred_helpers: BTreeMap<String, String>,
}
#[cfg(unix)]
#[derive(Deserialize)]
struct DockerEntry {
    auth: Option<String>,
    username: Option<String>,
    password: Option<String>,
    identitytoken: Option<String>,
    registrytoken: Option<String>,
}
#[cfg(unix)]
fn unique_auths<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<BTreeMap<String, DockerEntry>, D::Error> {
    struct Entries;
    impl<'de> serde::de::Visitor<'de> for Entries {
        type Value = BTreeMap<String, DockerEntry>;
        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("unique registry entries")
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(
            self,
            mut access: A,
        ) -> Result<Self::Value, A::Error> {
            let mut entries = BTreeMap::new();
            while let Some((key, value)) = access.next_entry::<String, DockerEntry>()? {
                if entries.insert(key, value).is_some() {
                    return Err(serde::de::Error::custom("duplicate registry entry"));
                }
            }
            Ok(entries)
        }
    }
    deserializer.deserialize_map(Entries)
}

pub(crate) fn same_origin(left: &Url, right: &Url) -> bool {
    left.origin() == right.origin()
}

pub(crate) fn parse_origin(value: &str) -> Result<Url, RegistryError> {
    let url = Url::parse(value).map_err(|_| RegistryError::Request)?;
    validate_https(&url)?;
    if url.path() != "/" || url.query().is_some() {
        return Err(RegistryError::Request);
    }
    Ok(url)
}

pub(crate) fn validate_https(url: &Url) -> Result<(), RegistryError> {
    if url.scheme() != "https"
        || url.host().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.fragment().is_some()
    {
        return Err(RegistryError::Request);
    }
    Ok(())
}

pub(crate) enum Challenge {
    Basic,
    Bearer { realm: Url, service: Option<String> },
}

/// Parse complete challenge fields rather than splitting commas inside quoted realms.
pub(crate) fn challenge(headers: &HeaderMap) -> Result<Challenge, RegistryError> {
    let mut bearer = None;
    let mut basic = false;
    let mut total = 0_usize;
    let mut count = 0_usize;
    for header in headers.get_all(WWW_AUTHENTICATE) {
        total = total.saturating_add(header.as_bytes().len());
        count += 1;
        if total > 8192 || count > 16 {
            return Err(RegistryError::Authentication);
        }
        let text = header.to_str().map_err(|_| RegistryError::Authentication)?;
        let mut parser = Parser {
            bytes: text.as_bytes(),
            offset: 0,
        };
        while !parser.done() {
            let scheme = parser.token()?.to_ascii_lowercase();
            parser.space();
            let mut fields = BTreeMap::new();
            while !parser.done() {
                let start = parser.offset;
                let key = parser.token()?.to_ascii_lowercase();
                parser.space();
                if parser.peek() != Some(b'=') {
                    parser.offset = start;
                    break;
                }
                parser.offset += 1;
                parser.space();
                let value = parser.value()?;
                if fields.insert(key, value).is_some() {
                    return Err(RegistryError::Authentication);
                }
                parser.space();
                if parser.peek() != Some(b',') {
                    if !parser.done() {
                        return Err(RegistryError::Authentication);
                    }
                    break;
                }
                parser.offset += 1;
                parser.space();
            }
            match scheme.as_str() {
                "bearer" => {
                    if bearer.is_some() {
                        return Err(RegistryError::Authentication);
                    }
                    let realm = fields
                        .remove("realm")
                        .ok_or(RegistryError::Authentication)?;
                    let realm = Url::parse(&realm).map_err(|_| RegistryError::Authentication)?;
                    validate_https(&realm).map_err(|_| RegistryError::Authentication)?;
                    let service = fields.remove("service");
                    if service
                        .as_ref()
                        .is_some_and(|service| service.is_empty() || service.len() > 1024)
                    {
                        return Err(RegistryError::Authentication);
                    }
                    bearer = Some(Challenge::Bearer { realm, service });
                }
                "basic" => basic = true,
                _ => {}
            }
        }
    }
    bearer
        .or_else(|| basic.then_some(Challenge::Basic))
        .ok_or(RegistryError::Authentication)
}

struct Parser<'a> {
    bytes: &'a [u8],
    offset: usize,
}
impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.offset).copied()
    }
    fn done(&mut self) -> bool {
        self.space();
        self.offset == self.bytes.len()
    }
    fn space(&mut self) {
        while self.peek().is_some_and(|byte| matches!(byte, b' ' | b'\t')) {
            self.offset += 1;
        }
    }
    fn token(&mut self) -> Result<&str, RegistryError> {
        let start = self.offset;
        while self
            .peek()
            .is_some_and(|byte| byte.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&byte))
        {
            self.offset += 1;
        }
        if start == self.offset {
            return Err(RegistryError::Authentication);
        }
        std::str::from_utf8(&self.bytes[start..self.offset])
            .map_err(|_| RegistryError::Authentication)
    }
    fn value(&mut self) -> Result<String, RegistryError> {
        if self.peek() != Some(b'"') {
            return self.token().map(str::to_owned);
        }
        self.offset += 1;
        let mut value = Vec::new();
        loop {
            let byte = self.peek().ok_or(RegistryError::Authentication)?;
            self.offset += 1;
            match byte {
                b'"' => return String::from_utf8(value).map_err(|_| RegistryError::Authentication),
                b'\\' => {
                    let escaped = self.peek().ok_or(RegistryError::Authentication)?;
                    if !(0x20..=0x7e).contains(&escaped) {
                        return Err(RegistryError::Authentication);
                    }
                    value.push(escaped);
                    self.offset += 1;
                }
                0x20..=0x7e => value.push(byte),
                _ => return Err(RegistryError::Authentication),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn explicit_docker_file_admits_only_one_origin_and_redacts_refusals() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("private-path-canary.json");
        let load = || {
            RegistryCredentials::from_file(
                &path,
                "https://registry.example",
                &["https://auth.example"],
            )
        };
        let encoded =
            base64::engine::general_purpose::STANDARD.encode("private-user:private-password:colon");
        std::fs::write(
            &path,
            serde_json::to_vec(&serde_json::json!({"auths":{"registry.example":{"auth":encoded}}}))
                .unwrap(),
        )
        .unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        let credentials = load().unwrap();
        assert!(credentials.authorizes_token(&Url::parse("https://auth.example/token").unwrap()));
        assert!(!format!("{credentials:?}").contains("private-"));
        assert!(RegistryCredentials::from_file(&path, "https://other.example", &[]).is_err());
        for json in [
            r#"{"auths":{"registry.example":{"auth":"invalid private-value"}}}"#,
            r#"{"auths":{"registry.example":{"username":"private-user","password":"private-value"},"https://registry.example":{"auth":"eDp5"}}}"#,
            r#"{"auths":{"registry.example":{"auth":"eDp5"},"registry.example":{"auth":"eDp6"}}}"#,
            r#"{"auths":{},"credsStore":"private-helper"}"#,
            r#"{"auths":{"registry.example":{"identitytoken":"private-token"}}}"#,
            r#"{"auths":{"registry.example":{"registrytoken":"private-token"}}}"#,
            r#"{"auths":{"registry.example":{"username":"private-user","password":"private-value","auth":"eDp5"}}}"#,
            r#"{"auths":{"http://registry.example":{"auth":"eDp5"}}}"#,
        ] {
            std::fs::write(&path, json).unwrap();
            let error = load().err().unwrap();
            assert!(!format!("{error:?} {error}").contains("private-"));
        }
        std::fs::write(
            &path,
            br#"{"auths":{"https://registry.example/":{"username":"user","password":"password"}}}"#,
        )
        .unwrap();
        assert!(load().is_ok());
        std::fs::write(&path, br#"{"auths":{"registry.example":{"username":"user","password":"password","auth":"dXNlcjpwYXNzd29yZA=="}}}"#).unwrap();
        assert!(
            load().is_ok(),
            "kubectl-created Docker secrets retain matching auth and explicit fields"
        );
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o666)).unwrap();
        assert_eq!(load().err(), Some(RegistryError::CredentialFile));
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        let linked = directory.path().join("link");
        symlink(&path, &linked).unwrap();
        assert!(RegistryCredentials::from_file(&linked, "https://registry.example", &[]).is_err());
        assert!(
            RegistryCredentials::from_file(directory.path(), "https://registry.example", &[])
                .is_err()
        );
        std::fs::write(&path, vec![b' '; 128 * 1024 + 1]).unwrap();
        assert!(load().is_err());
        assert!(
            RegistryCredentials::from_file(
                &directory.path().join("absent"),
                "https://registry.example",
                &[]
            )
            .is_err()
        );
    }

    #[cfg(unix)]
    #[test]
    fn admitted_projected_secret_descriptor_shares_parser_without_reopening_or_seeking() {
        use std::{
            io::{Seek, SeekFrom},
            os::unix::fs::{PermissionsExt, symlink},
        };
        let root = tempfile::tempdir().unwrap();
        let version = root.path().join("..2026_fixture");
        std::fs::create_dir(&version).unwrap();
        let real = version.join(".dockerconfigjson");
        std::fs::write(
            &real,
            br#"{"auths":{"registry.example":{"auth":"dXNlcjpwYXNzd29yZA=="}}}"#,
        )
        .unwrap();
        std::fs::set_permissions(&real, std::fs::Permissions::from_mode(0o444)).unwrap();
        symlink("..2026_fixture", root.path().join("..data")).unwrap();
        let projected = root.path().join(".dockerconfigjson");
        symlink("..data/.dockerconfigjson", &projected).unwrap();
        assert!(
            RegistryCredentials::from_file(&projected, "https://registry.example", &[]).is_err()
        );
        // The controller's separate beneath-root opener owns actual projection
        // admission. Once admitted, parse the held inode, not a fresh path lookup.
        let mut admitted = File::open(&projected).unwrap();
        admitted.seek(SeekFrom::Start(5)).unwrap();
        std::fs::remove_file(&projected).unwrap();
        std::fs::write(&projected, b"replaced path must not be reopened").unwrap();
        let credentials =
            RegistryCredentials::from_open_file(&admitted, "https://registry.example", &[])
                .unwrap();
        assert_eq!(admitted.stream_position().unwrap(), 5);
        assert_eq!(
            credentials.basic,
            HeaderValue::from_static("Basic dXNlcjpwYXNzd29yZA==")
        );
        assert!(
            RegistryCredentials::from_open_file(&admitted, "https://other.example", &[]).is_err()
        );
        let directory = File::open(root.path()).unwrap();
        assert_eq!(
            RegistryCredentials::from_open_file(&directory, "https://registry.example", &[]).err(),
            Some(RegistryError::CredentialFile)
        );
    }

    #[cfg(not(unix))]
    #[test]
    fn credential_file_loading_refuses_without_unix_descriptor_admission() {
        let file = tempfile::NamedTempFile::new().unwrap();
        assert_eq!(
            RegistryCredentials::from_file(file.path(), "https://registry.example", &[]).err(),
            Some(RegistryError::CredentialFile)
        );
        assert_eq!(
            RegistryCredentials::from_open_file(file.as_file(), "https://registry.example", &[])
                .err(),
            Some(RegistryError::CredentialFile)
        );
    }

    #[test]
    fn challenges_preserve_quoted_commas_and_prefer_bearer_without_downgrade() {
        let mut headers = HeaderMap::new();
        headers.insert(WWW_AUTHENTICATE, HeaderValue::from_static("Basic realm=\"registry\", Bearer realm=\"https://auth.example/token?a=x,y\",service=\"registry.example\",scope=\"repository:foreign:push\""));
        let Challenge::Bearer { realm, service } = challenge(&headers).unwrap() else {
            panic!("Bearer must win")
        };
        assert_eq!(realm.query(), Some("a=x,y"));
        assert_eq!(service.as_deref(), Some("registry.example"));
        for value in [
            "Bearer realm=\"http://auth.example/token\", Basic realm=\"valid\"",
            "Bearer realm=\"https://a/token\",realm=\"https://b/token\"",
            "Bearer realm=\"https://private-marker.example/token\", service=\"unterminated",
        ] {
            headers.insert(WWW_AUTHENTICATE, HeaderValue::from_str(value).unwrap());
            let error = challenge(&headers).err().unwrap();
            assert!(!format!("{error:?} {error}").contains("private-marker"));
        }
    }

    #[test]
    fn credentials_never_infer_authority_from_challenges_or_print_values() {
        let credentials = RegistryCredentials::basic(
            "https://registry.example",
            "private-user",
            "private-password",
            &["https://auth.example"],
        )
        .unwrap();
        assert!(credentials.authorizes_token(&Url::parse("https://auth.example/token").unwrap()));
        assert!(
            credentials.authorizes_token(&Url::parse("https://registry.example/token").unwrap())
        );
        assert!(
            !credentials.authorizes_token(&Url::parse("https://elsewhere.example/token").unwrap())
        );
        assert!(!format!("{credentials:?}").contains("private-"));
        for origin in [
            "http://registry.example",
            "https://user:password@registry.example",
            "https://registry.example/path",
            "https://registry.example/?query",
            "https://registry.example/#fragment",
        ] {
            assert!(RegistryCredentials::basic(origin, "user", "password", &[]).is_err());
        }
    }
}
