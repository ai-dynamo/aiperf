// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Harbor's separate legacy/package service defaults and credential precedence.

use std::{fs::OpenOptions, io::Read, path::Path};

use url::Url;

use crate::source::hub::{HubError, transport::service_url};

/// Harbor compatibility oracle for the Hub wire protocols.
pub const HARBOR_REVISION: &str = "357c5e74020fc0890d69fb3a7db610896b9ce57d";
/// Harbor compatibility oracle for the Hub *upload* wire protocol (the write
/// plane).
/// Deliberately newer than [`HARBOR_REVISION`] (the read plane) and the
/// document-format pin in `harbor_format`; the three pins are independent by design.
pub const HARBOR_UPLOAD_REVISION: &str = "bfc6c005e9a572ba22fd7e2d3b414bf014ae1ab0";
/// The anonymous legacy dataset registry, not the package service.
pub const LEGACY_URL: &str = "https://hlqxxzsirfrgeqasvaps.supabase.co";
/// The package registry, authentication and storage service.
pub const PACKAGE_URL: &str = "https://ofhuhcpkvzjlejydnvyd.supabase.co";
/// The hosted viewer/registry web origin;
/// job pages are `{website}/jobs/{id}` and the username-claim remedy is
/// `{website}/onboarding/username`.
pub const DEFAULT_REGISTRY_WEBSITE_URL: &str = "https://hub.harborframework.com";
// The two keys below are Supabase publishable (anonymous) keys for Harbor Hub's
// public Supabase projects. They are client-safe by design, grant only the
// anonymous role's row-level-security-limited access, and are not AIPerf
// credentials; the hosted service requires them on every request.
const LEGACY_KEY: &str = "sb_publishable_RGMKhIM1NKzZ8bL3qCVNuA_5TsD6rbF";
const PACKAGE_KEY: &str = "sb_publishable_Z-vuQbpvpG-PStjbh4yE0Q_e-d3MTIH";

/// One service's origin and public routing key. Intentionally not Debug.
#[derive(Clone)]
pub struct Service {
    /// Canonical service base URL.
    pub url: Url,
    /// Published anonymous API key, not a personal credential.
    pub publishable_key: String,
}

impl Service {
    /// Admits an explicit TLS or loopback-development service.
    pub fn new(url: &str, publishable_key: String) -> Result<Self, HubError> {
        Ok(Self {
            url: service_url(url)?,
            publishable_key,
        })
    }

    /// The TUS resumable-upload endpoint on the storage origin:
    /// a `*.supabase.co` host moves
    /// to `*.storage.supabase.co`; any other host (loopback dev) is used
    /// as-is. Never carries userinfo, query or fragment.
    pub fn storage_resumable_endpoint(&self) -> Result<Url, HubError> {
        let mut url = self.url.clone();
        if let Some(host) = url.host_str()
            && host.ends_with(".supabase.co")
            && !host.ends_with(".storage.supabase.co")
        {
            let storage = format!(
                "{}.storage.supabase.co",
                host.strip_suffix(".supabase.co").unwrap_or(host)
            );
            url.set_host(Some(&storage))
                .map_err(|_| HubError::Protocol("storage service host"))?;
        }
        url.set_path("/storage/v1/upload/resumable");
        Ok(url)
    }
}

/// Where the resolved personal API key came from: environment before the
/// stored login. The upload path's definitive-rejection remedy names the source —
/// and retains a file-sourced login rather than deleting it (an accepted
/// retain-and-report tradeoff).
#[derive(Clone, Debug)]
pub enum KeySource {
    /// The `HARBOR_API_KEY` environment override.
    Env,
    /// The stored `harbor auth login` file, at this exact path.
    File(std::path::PathBuf),
}

/// Service routing and an optional private package API key. Never format this value.
pub struct HubConfig {
    /// Bare-name legacy dataset service.
    pub legacy: Service,
    /// Namespaced package service, distinct by default.
    pub packages: Service,
    /// Private Harbor API key, resolved from the explicit environment or Harbor login.
    pub api_key: Option<String>,
    /// Viewer/registry web origin (`HARBOR_REGISTRY_WEBSITE_URL` override).
    pub website_url: String,
    credentials_path: Option<std::path::PathBuf>,
}

impl HubConfig {
    /// Anonymous defaults, with no environment or credential-file reads.
    pub fn anonymous() -> Result<Self, HubError> {
        Ok(Self {
            legacy: Service::new(LEGACY_URL, LEGACY_KEY.to_owned())?,
            packages: Service::new(PACKAGE_URL, PACKAGE_KEY.to_owned())?,
            api_key: None,
            website_url: DEFAULT_REGISTRY_WEBSITE_URL.to_owned(),
            credentials_path: None,
        })
    }

    /// Uses Harbor's endpoint overrides and environment-before-stored-login precedence.
    pub fn from_env() -> Result<Self, HubError> {
        let mut config = Self::anonymous()?;
        if let Some(url) = env("HARBOR_SUPABASE_URL")? {
            config.legacy.url = service_url(&url)?;
            config.packages.url = service_url(&url)?;
        }
        if let Some(key) = env("HARBOR_SUPABASE_PUBLISHABLE_KEY")? {
            config.legacy.publishable_key = key.clone();
            config.packages.publishable_key = key;
        }
        if let Some(website) = env("HARBOR_REGISTRY_WEBSITE_URL")? {
            let website = website.trim();
            if !website.is_empty() {
                config.website_url = website.trim_end_matches('/').to_owned();
            }
        }
        config.api_key = env("HARBOR_API_KEY")?.and_then(|key| {
            let key = key.trim();
            (!key.is_empty()).then(|| key.to_owned())
        });
        config.credentials_path =
            std::env::var_os("HOME").map(|home| Path::new(&home).join(".harbor/credentials.json"));
        Ok(config)
    }

    pub(crate) fn personal_key(&self) -> Result<Option<String>, HubError> {
        Ok(self.personal_key_with_source()?.map(|(key, _)| key))
    }

    /// The resolved personal API key with its source. The source drives the
    /// definitive-rejection remedy: a rejected file-sourced login is *retained*
    /// and reported with the re-login remedy (deleting it is not race-safe
    /// against Harbor's atomic login writer —
    /// an accepted tradeoff), while an env-sourced key never touches
    /// the file in either design.
    pub(crate) fn personal_key_with_source(&self) -> Result<Option<(String, KeySource)>, HubError> {
        if let Some(key) = &self.api_key {
            return Ok(Some((key.clone(), KeySource::Env)));
        }
        let Some(path) = self.credentials_path.as_deref() else {
            return Ok(None);
        };
        Ok(stored_key(path)?.map(|key| (key, KeySource::File(path.to_owned()))))
    }
}

fn env(name: &str) -> Result<Option<String>, HubError> {
    match std::env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => Err(HubError::Protocol(
            "Harbor environment setting is not UTF-8",
        )),
    }
}

fn stored_key(path: &Path) -> Result<Option<String>, HubError> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK);
    }
    let file = match options.open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(_) => {
            return Err(HubError::Protocol(
                "unable to read Harbor stored credentials",
            ));
        }
    };
    if !file
        .metadata()
        .map_err(|_| HubError::Protocol("unable to inspect Harbor stored credentials"))?
        .is_file()
    {
        return Err(HubError::Protocol(
            "Harbor stored credentials must be a regular file",
        ));
    }
    let mut bytes = Vec::new();
    file.take(65_537)
        .read_to_end(&mut bytes)
        .map_err(|_| HubError::Protocol("unable to read Harbor stored credentials"))?;
    if bytes.len() > 65_536 {
        return Err(HubError::Protocol(
            "Harbor stored credentials exceed the bounded credential document size",
        ));
    }
    // Harbor treats malformed and pre-personal-key login files as absent.
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return Ok(None);
    };
    Ok(value
        .get("api_key")
        .and_then(serde_json::Value::as_str)
        .filter(|key| key.starts_with("sk-harbor-"))
        .map(str::to_owned))
}
