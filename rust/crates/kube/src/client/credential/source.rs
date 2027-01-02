// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Selected-file credential reload without reselecting transport or authority.

use anyhow::{Context as _, Result, ensure};
use kube::Config;
use kube::config::{AuthInfo, Kubeconfig};
use serde_json::{Value, json};
use std::io::Read as _;
use std::path::{Path, PathBuf};

const MAX_CONFIG_BYTES: u64 = 4 * 1024 * 1024;

/// Private provenance captured from the exact reads used for initial resolution.
/// Credential-bearing state deliberately has no Debug or serialization surface.
#[derive(Clone)]
pub(in super::super) struct ReloadSource {
    paths: Vec<PathBuf>,
    context: String,
    authority: Value,
}

/// The initial selected configuration has no complete authority binding.
#[derive(Debug)]
pub(in super::super) struct InvalidSelection;

impl std::fmt::Display for InvalidSelection {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .write_str("cannot load selected Kubernetes configuration/context: selected context, cluster or user binding is missing or invalid")
    }
}
impl std::error::Error for InvalidSelection {}

/// A complete reload no longer describes the invocation's selected authority.
#[derive(Debug)]
pub(in super::super) struct AuthorityChanged;

impl std::fmt::Display for AuthorityChanged {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(
            "selected Kubernetes authority changed; restart with the intended configuration",
        )
    }
}

impl std::error::Error for AuthorityChanged {}

struct Files {
    documents: Vec<Kubeconfig>,
    merged: Kubeconfig,
}

fn decode(bytes: Vec<u8>) -> Result<String> {
    match bytes.as_slice() {
        [0xff, 0xfe, rest @ ..] | [0xfe, 0xff, rest @ ..] => {
            ensure!(
                rest.len() % 2 == 0,
                "invalid Kubernetes configuration encoding"
            );
            let little_endian = bytes[0] == 0xff;
            let units: Vec<_> = rest
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| {
                    let pair = *pair;
                    if little_endian {
                        u16::from_le_bytes(pair)
                    } else {
                        u16::from_be_bytes(pair)
                    }
                })
                .collect();
            String::from_utf16(&units)
                .map_err(|_| anyhow::anyhow!("invalid Kubernetes configuration encoding"))
        }
        [0xef, 0xbb, 0xbf, rest @ ..] => String::from_utf8(rest.to_vec())
            .map_err(|_| anyhow::anyhow!("invalid Kubernetes configuration encoding")),
        _ => String::from_utf8(bytes)
            .map_err(|_| anyhow::anyhow!("invalid Kubernetes configuration encoding")),
    }
}

/// One bounded, validated read of a selected kubeconfig source: the typed
/// document AND its `current-context` key presence both come from the same
/// decoded bytes, so a FIFO never hangs the probe, an oversized file is
/// rejected before allocation, and presence metadata cannot come from a
/// different file version than the merged values.
pub(in super::super) fn read_document(path: &Path) -> Result<(Kubeconfig, bool)> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    // A selected symlink remains supported, as in kube-rs. Nonblocking open
    // lets us reject a FIFO before reading; reload still checks the full graph.
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC);
    }
    let file = options
        .open(path)
        .map_err(|_| anyhow::anyhow!("selected Kubernetes configuration is unreadable"))?;
    let metadata = file.metadata().map_err(|_| {
        anyhow::anyhow!("selected Kubernetes configuration metadata is unavailable")
    })?;
    ensure!(
        metadata.is_file() && metadata.len() <= MAX_CONFIG_BYTES,
        "selected Kubernetes configuration is not a bounded regular file"
    );
    let mut bytes = Vec::new();
    file.take(MAX_CONFIG_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| anyhow::anyhow!("selected Kubernetes configuration could not be read"))?;
    ensure!(
        bytes.len() as u64 <= MAX_CONFIG_BYTES,
        "selected Kubernetes configuration exceeds the read bound"
    );
    let decoded = decode(bytes)?;
    let has_current_context_key = current_context_key_present(decoded.as_bytes());
    let mut config = Kubeconfig::from_yaml(&decoded)
        .map_err(|_| anyhow::anyhow!("selected Kubernetes configuration is malformed"))?;
    // Match read_from's relative-path interpretation without a second file read.
    let parent = path
        .parent()
        .context("selected Kubernetes configuration has no parent")?;
    fn absolute(parent: &Path, value: &mut Option<String>) -> Result<()> {
        if let Some(path) = value
            .as_ref()
            .filter(|value| Path::new(value).is_relative())
        {
            *value = Some(
                parent
                    .join(path)
                    .to_str()
                    .context("credential path is not Unicode")?
                    .to_owned(),
            );
        }
        Ok(())
    }
    for entry in &mut config.clusters {
        if let Some(cluster) = &mut entry.cluster {
            absolute(parent, &mut cluster.certificate_authority)?;
        }
    }
    for entry in &mut config.auth_infos {
        if let Some(auth) = &mut entry.auth_info {
            absolute(parent, &mut auth.client_certificate)?;
            absolute(parent, &mut auth.client_key)?;
            absolute(parent, &mut auth.token_file)?;
        }
    }
    Ok((config, has_current_context_key))
}

/// Whether the YAML document carries the `current-context` KEY at all. The
/// oracle overwrites the merged current-context whenever the key is present
/// — including an explicit null (pinned kubernetes_asyncio) — while serde
/// decodes both absent and null to `None`, so presence must be checked on the
/// raw mapping.
pub(super) fn current_context_key_present(bytes: &[u8]) -> bool {
    let Ok(value) = serde_yaml::from_slice::<serde_yaml::Value>(bytes) else {
        return false;
    };
    value
        .as_mapping()
        .is_some_and(|mapping| mapping.contains_key("current-context"))
}

/// Merge one document into the accumulated kubeconfig. Named entries keep
/// the first file's definition (kube-rs `merge`), while `current-context`
/// follows the oracle: each file whose YAML carries the key overwrites it
/// (an explicit null clears it, and later resolution refuses), so the last
/// writer wins — kube-rs' own `merge` retains the first.
pub(in super::super) fn merge_document(
    mut merged: Kubeconfig,
    document: &Kubeconfig,
    has_current_context_key: bool,
) -> Result<Kubeconfig> {
    merged = merged
        .merge(document.clone())
        .map_err(|_| anyhow::anyhow!("selected Kubernetes configurations cannot be merged"))?;
    if has_current_context_key {
        merged.current_context = document.current_context.clone();
    }
    Ok(merged)
}

impl Files {
    fn read(paths: &[PathBuf]) -> Result<Self> {
        let mut documents = Vec::with_capacity(paths.len());
        let mut merged = Kubeconfig::default();
        for path in paths {
            let (document, has_key) = read_document(path)?;
            merged = merge_document(merged, &document, has_key)?;
            documents.push(document);
        }
        Ok(Self { documents, merged })
    }

    fn selected(&self, context: &str) -> Result<(Value, AuthInfo)> {
        let (context_file, context) = self
            .documents
            .iter()
            .enumerate()
            .find_map(|(index, file)| {
                file.contexts
                    .iter()
                    .find(|entry| entry.name == context)
                    .map(|entry| (index, entry))
            })
            .context("pinned Kubernetes context is missing")?;
        let context = context
            .context
            .as_ref()
            .context("pinned Kubernetes context is empty")?;
        let (cluster_file, cluster) = self
            .documents
            .iter()
            .enumerate()
            .find_map(|(index, file)| {
                file.clusters
                    .iter()
                    .find(|entry| entry.name == context.cluster)
                    .map(|entry| (index, entry))
            })
            .context("pinned Kubernetes cluster is missing")?;
        let cluster = cluster
            .cluster
            .as_ref()
            .context("pinned Kubernetes cluster is empty")?;
        let (user_file, auth) = if let Some(user) = &context.user {
            let (index, entry) = self
                .documents
                .iter()
                .enumerate()
                .find_map(|(index, file)| {
                    file.auth_infos
                        .iter()
                        .find(|entry| &entry.name == user)
                        .map(|entry| (index, entry))
                })
                .context("pinned Kubernetes user binding is missing")?;
            (
                Some(index),
                entry
                    .auth_info
                    .clone()
                    .context("pinned Kubernetes user binding is empty")?,
            )
        } else {
            (None, AuthInfo::default())
        };
        let mut fixed = auth.clone();
        fixed.token = fixed.token.map(|_| "present".to_owned().into());
        fixed.password = fixed.password.map(|_| "present".to_owned().into());
        fixed.client_certificate_data = fixed.client_certificate_data.map(|_| "present".to_owned());
        fixed.client_key_data = fixed.client_key_data.map(|_| "present".to_owned().into());
        if let Some(provider) = &mut fixed.auth_provider {
            let keys: &[&str] = match provider.name.as_str() {
                "oidc" => &["id-token", "refresh-token", "client-secret"],
                "gcp" => &["id-token", "access-token", "expiry"],
                _ => &[],
            };
            for key in keys {
                if let Some(value) = provider.config.get_mut(*key) {
                    *value = "present".to_owned();
                }
            }
        }
        // File decoding cannot supply exec.drop_env or derived exec.cluster.
        // Reload never replaces the effective exec object, so neither is lost.
        let fixed = serde_json::to_value(fixed).map_err(|_| {
            anyhow::anyhow!("Kubernetes authentication authority could not be captured")
        })?;
        Ok((
            json!({"contextFile":context_file,"context":context,"clusterFile":cluster_file,"cluster":cluster,"userFile":user_file,"auth":fixed}),
            auth,
        ))
    }
}

impl ReloadSource {
    /// Read once and return the exact merged input for SDK configuration loading.
    pub(in super::super) fn capture(
        paths: Vec<PathBuf>,
        selected: Option<&str>,
    ) -> Result<(Kubeconfig, Self)> {
        ensure!(
            !paths.is_empty() && paths.len() <= 64,
            "selected Kubernetes source count is outside the capture bound"
        );
        let cwd = std::env::current_dir().context("working directory is unavailable")?;
        let paths: Vec<_> = paths
            .into_iter()
            .map(|path| {
                if path.is_absolute() {
                    path
                } else {
                    cwd.join(path)
                }
            })
            .collect();
        let files = Files::read(&paths)?;
        let context = selected
            .or(files.merged.current_context.as_deref())
            .filter(|name| !name.is_empty())
            .context("selected Kubernetes context is unset")?
            .to_owned();
        let (authority, _) = files.selected(&context).map_err(|_| InvalidSelection)?;
        Ok((
            files.merged,
            Self {
                paths,
                context,
                authority,
            },
        ))
    }

    /// Rotate only approved credential values, preserving resolved transport bytes.
    pub(super) fn reload(&self, effective: &Config) -> Result<Config> {
        let files = Files::read(&self.paths)?;
        let (authority, auth) = files
            .selected(&self.context)
            .map_err(|_| AuthorityChanged)?;
        if authority != self.authority {
            return Err(AuthorityChanged.into());
        }
        let mut config = effective.clone();
        config.auth_info.token = auth.token;
        config.auth_info.password = auth.password;
        config.auth_info.client_certificate_data = auth.client_certificate_data;
        config.auth_info.client_key_data = auth.client_key_data;
        config.auth_info.auth_provider = auth.auth_provider;
        Ok(config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document(token: &str) -> Value {
        json!({"apiVersion":"v1","kind":"Config","current-context":"chosen",
            "contexts":[{"name":"chosen","context":{"cluster":"cluster","user":"user","namespace":"bench"}}],
            "clusters":[{"name":"cluster","cluster":{"server":"http://127.0.0.1:1234"}}],
            "users":[{"name":"user","user":{"token":token}}]})
    }

    #[test]
    fn invalid_initial_binding_is_not_reported_as_a_later_authority_change() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config");
        std::fs::write(&path, document("private-token").to_string()).unwrap();
        let error = ReloadSource::capture(vec![path], Some("missing-context"))
            .err()
            .unwrap();
        assert!(error.is::<InvalidSelection>());
        assert!(!error.is::<AuthorityChanged>());
        assert!(error.to_string().contains("context"));
        assert!(!error.to_string().contains("private-token"));
    }

    #[tokio::test]
    async fn rotation_keeps_transport_and_rejects_graph_or_mechanism_changes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config");
        std::fs::write(&path, document("old").to_string()).unwrap();
        let (raw, source) = ReloadSource::capture(vec![path.clone()], None).unwrap();
        let mut effective = Config::from_custom_kubeconfig(raw, &Default::default())
            .await
            .unwrap();
        effective.proxy_url = Some("http://captured-proxy:1234".parse().unwrap());
        std::fs::write(&path, document("new").to_string()).unwrap();
        let fresh = source.reload(&effective).unwrap();
        assert_eq!(fresh.cluster_url, effective.cluster_url);
        assert_eq!(fresh.proxy_url, effective.proxy_url);
        assert_ne!(
            serde_json::to_value(fresh.auth_info).unwrap(),
            serde_json::to_value(&effective.auth_info).unwrap()
        );
        for pointer in [
            "/clusters/0/cluster/server",
            "/contexts/0/context/namespace",
            "/contexts/0/context/user",
        ] {
            let mut changed = document("do-not-reflect");
            *changed.pointer_mut(pointer).unwrap() = json!("do-not-reflect");
            std::fs::write(&path, changed.to_string()).unwrap();
            let error = source.reload(&effective).err().unwrap();
            assert!(!format!("{error:#?}").contains("do-not-reflect"));
        }
        let mut changed = document("new");
        changed["users"][0]["user"]["exec"] = json!({"command":"do-not-execute"});
        std::fs::write(&path, changed.to_string()).unwrap();
        assert!(source.reload(&effective).is_err());
    }

    #[test]
    fn oidc_rotates_credentials_but_not_issuer_or_client_identity() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config");
        let mut original = document("unused");
        original["users"][0]["user"] = json!({"auth-provider":{"name":"oidc","config":{
            "id-token":"old", "refresh-token":"old", "client-secret":"old",
            "client-id":"fixed-client", "idp-issuer-url":"https://issuer.example"
        }}});
        std::fs::write(&path, original.to_string()).unwrap();
        let (raw, source) = ReloadSource::capture(vec![path.clone()], None).unwrap();
        let mut effective = Config::new("http://127.0.0.1:1234".parse().unwrap());
        effective.auth_info = raw.auth_infos[0].auth_info.clone().unwrap();
        let mut rotated = original;
        for key in ["id-token", "refresh-token", "client-secret"] {
            rotated["users"][0]["user"]["auth-provider"]["config"][key] = json!("new");
        }
        std::fs::write(&path, rotated.to_string()).unwrap();
        assert!(source.reload(&effective).is_ok());
        for key in ["client-id", "idp-issuer-url"] {
            let mut changed = rotated.clone();
            changed["users"][0]["user"]["auth-provider"]["config"][key] = json!("different");
            std::fs::write(&path, changed.to_string()).unwrap();
            assert!(
                source
                    .reload(&effective)
                    .err()
                    .unwrap()
                    .is::<AuthorityChanged>()
            );
        }
    }

    #[test]
    fn selected_binding_cannot_move_to_a_later_file_or_become_anonymous() {
        let dir = tempfile::tempdir().unwrap();
        let first = dir.path().join("first");
        let second = dir.path().join("second");
        std::fs::write(&first, document("old").to_string()).unwrap();
        std::fs::write(&second, document("new").to_string()).unwrap();
        let (_, source) = ReloadSource::capture(vec![first.clone(), second], None).unwrap();
        let mut moved = document("old");
        moved["users"] = json!([]);
        std::fs::write(&first, moved.to_string()).unwrap();
        let config = Config::new("http://127.0.0.1:1234".parse().unwrap());
        assert!(source.reload(&config).is_err());
        assert!(ReloadSource::capture(vec![first], None).is_err());
    }
}
