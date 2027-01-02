// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `kube profile` deployment owner: the oracle's `KubeOptions` flags
//! (pinned at 62510dc2b) and their projection onto the
//! AIPerfJob deployment spec (`DeploymentConfig.model_dump(by_alias,
//! exclude_unset)` in the oracle). Only authored flags reach the spec, so a
//! CR's own deployment fields survive unless a flag overrides them.

use std::collections::BTreeMap;

use anyhow::{Context, Result, bail};
use serde_json::{Map, Value, json};

use crate::canonical_options::kube::CanonicalKubeArgs;

/// Kubernetes image pull policies (oracle `CaseInsensitiveStrEnum`), matched
/// case-insensitively.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ImagePullPolicy {
    Always,
    IfNotPresent,
    Never,
}

impl ImagePullPolicy {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Always => "Always",
            Self::IfNotPresent => "IfNotPresent",
            Self::Never => "Never",
        }
    }
}

pub(crate) fn parse_image_pull_policy(value: &str) -> std::result::Result<ImagePullPolicy, String> {
    match value.to_ascii_lowercase().as_str() {
        "always" => Ok(ImagePullPolicy::Always),
        "ifnotpresent" => Ok(ImagePullPolicy::IfNotPresent),
        "never" => Ok(ImagePullPolicy::Never),
        _ => Err(format!(
            "invalid image pull policy {value:?}: expected Always, IfNotPresent, or Never"
        )),
    }
}

/// Rewrite an authored `imagePullPolicy` (either spelling of the key) to the
/// canonical `Always`/`IfNotPresent`/`Never` before it reaches a CR.
///
/// The CRD and the typed decoder admit any ASCII casing, but the Python
/// operator accepts only the canonical spellings, and a
/// lowercase policy rendered into a PodSpec is refused by Kubernetes. Writing
/// the canonical spelling keeps a native-written CR portable across a rollback
/// and valid for every consumer. A value that is not a known policy is left
/// verbatim so the typed validation still refuses it by name.
pub(crate) fn canonicalize_image_pull_policy(spec: &mut Map<String, Value>) {
    for key in ["imagePullPolicy", "image_pull_policy"] {
        let Some(value) = spec.get_mut(key) else {
            continue;
        };
        if let Some(policy) = value
            .as_str()
            .and_then(|text| parse_image_pull_policy(text).ok())
        {
            *value = Value::String(policy.as_str().to_owned());
        }
    }
}

pub(crate) fn parse_positive_u32(value: &str) -> std::result::Result<u32, String> {
    match value.parse::<u32>() {
        Ok(0) | Err(_) => Err(format!("must be an integer greater than 0, got {value:?}")),
        Ok(parsed) => Ok(parsed),
    }
}

/// Map flags accepting the oracle's cyclopts dotted-key form
/// (`--labels.KEY VALUE`).
const DOTTED_MAP_FLAGS: &[&str] = &[
    "--annotations",
    "--labels",
    "--env-vars",
    "--env-from-secrets",
];

/// Rewrite the cyclopts dotted-key spelling `--labels.KEY VALUE` (and
/// `--labels.KEY=VALUE`) into the `--labels KEY=VALUE` token clap parses.
pub(crate) fn rewrite_dotted_map_flags(argv: &[String]) -> Result<Vec<String>> {
    let mut rewritten = Vec::with_capacity(argv.len());
    let mut index = 0;
    while index < argv.len() {
        let token = &argv[index];
        let dotted = DOTTED_MAP_FLAGS.iter().find_map(|flag| {
            token
                .strip_prefix(flag)
                .and_then(|rest| rest.strip_prefix('.'))
                .map(|rest| (*flag, rest))
        });
        if let Some((flag, rest)) = dotted {
            let (key, value) = match rest.split_once('=') {
                Some((key, value)) => (key.to_owned(), value.to_owned()),
                None => {
                    index += 1;
                    let value = argv
                        .get(index)
                        .with_context(|| format!("{flag}.{rest} requires a value"))?;
                    (rest.to_owned(), value.clone())
                }
            };
            if key.is_empty() {
                bail!("{flag}. requires a key");
            }
            rewritten.push(flag.to_owned());
            rewritten.push(format!("{key}={value}"));
        } else {
            rewritten.push(token.clone());
        }
        index += 1;
    }
    Ok(rewritten)
}

fn parse_json_cli_value(raw: &str, field: &str, expected: &str) -> Result<Value> {
    serde_json::from_str(raw).map_err(|_| anyhow::anyhow!("{field} must be valid {expected}"))
}

fn string_map(value: &Map<String, Value>, field: &str) -> Result<BTreeMap<String, String>> {
    value
        .iter()
        .map(|(key, item)| match item {
            Value::String(item) => Ok((key.clone(), item.clone())),
            _ => bail!("{field} keys and values must be strings"),
        })
        .collect()
}

/// Oracle `_merge_node_selector_entries`: JSON objects merge, `key=value`
/// entries set one label; later entries win.
fn node_selector(entries: &[String]) -> Result<BTreeMap<String, String>> {
    let mut selector = BTreeMap::new();
    for entry in entries {
        let stripped = entry.trim();
        if stripped.starts_with('{') {
            let parsed =
                parse_json_cli_value(stripped, "node_selector", "JSON object or key=value")?;
            let Value::Object(object) = parsed else {
                bail!("node_selector JSON must be an object");
            };
            selector.extend(string_map(&object, "node_selector")?);
        } else if let Some((key, value)) = stripped.split_once('=') {
            if key.is_empty() {
                bail!("node_selector key=value entries require a key");
            }
            selector.insert(key.to_owned(), value.to_owned());
        } else {
            bail!("node_selector must be a JSON object or key=value");
        }
    }
    Ok(selector)
}

/// Oracle `_coerce_tolerations` / `_coerce_secret_mounts`: each token is a
/// JSON object or an array of objects.
fn json_object_list(entries: &[String], flag: &str, example: &str) -> Result<Vec<Value>> {
    let mut objects = Vec::new();
    for entry in entries {
        let expected = format!("JSON object or array, e.g. '{example}'");
        let parsed = parse_json_cli_value(entry.trim(), flag, &expected)?;
        let items = match parsed {
            Value::Array(items) => items,
            other => vec![other],
        };
        for item in items {
            if !item.is_object() {
                bail!("{flag} must be a JSON object or array of objects, e.g. '{example}'");
            }
            objects.push(item);
        }
    }
    Ok(objects)
}

/// Oracle cyclopts `dict[str, str]` flags: `KEY=VALUE` tokens or JSON
/// objects; later entries win.
fn key_value_map(entries: &[String], field: &str) -> Result<BTreeMap<String, String>> {
    let mut map = BTreeMap::new();
    for entry in entries {
        let stripped = entry.trim();
        if stripped.starts_with('{') {
            let Value::Object(object) =
                parse_json_cli_value(stripped, field, "JSON object or KEY=VALUE")?
            else {
                bail!("{field} JSON must be an object");
            };
            map.extend(string_map(&object, field)?);
        } else if let Some((key, value)) = entry.split_once('=') {
            if key.is_empty() {
                bail!("{field} KEY=VALUE entries require a key");
            }
            map.insert(key.to_owned(), value.to_owned());
        } else {
            bail!("{field} must be KEY=VALUE or a JSON object, got {entry:?}");
        }
    }
    Ok(map)
}

impl CanonicalKubeArgs {
    /// Oracle `KubeOptions.apply_total_workers_override`: an authored
    /// `--total-workers` becomes the document's `runtime.workers`. The
    /// override lands in the document's own runtime location — Config v2
    /// refuses `runtime` at both the envelope and the benchmark level, so an
    /// envelope-level `runtime:` keeps the override at the envelope.
    pub(crate) fn apply_total_workers(&self, document: &mut Map<String, Value>) -> Result<()> {
        let Some(total) = self.total_workers else {
            return Ok(());
        };
        let envelope_runtime = document.contains_key("runtime");
        let parent = if envelope_runtime {
            &mut *document
        } else {
            document
                .entry("benchmark")
                .or_insert_with(|| Value::Object(Map::new()))
                .as_object_mut()
                .context("Kubernetes worker override requires benchmark mapping")?
        };
        let runtime = parent
            .entry("runtime")
            .or_insert_with(|| Value::Object(Map::new()))
            .as_object_mut()
            .context("Kubernetes worker override requires runtime mapping")?;
        runtime.insert("workers".to_owned(), json!(total));
        Ok(())
    }

    /// Oracle `KubeOptions.to_deployment_config().model_dump(by_alias,
    /// exclude_unset)` plus the `connectionsPerWorker` derivation from an
    /// authored `--total-workers` and the run's largest phase concurrency.
    pub(crate) fn deployment_spec(&self, max_concurrency: u64) -> Result<Map<String, Value>> {
        let mut spec = Map::new();
        if let Some(image) = &self.image {
            if image.is_empty() {
                bail!("--image must not be empty");
            }
            spec.insert("image".to_owned(), json!(image));
        }
        if let Some(policy) = self.image_pull_policy {
            spec.insert("imagePullPolicy".to_owned(), json!(policy.as_str()));
        }
        if let Some(ttl) = self.ttl_seconds {
            spec.insert("ttlSecondsAfterFinished".to_owned(), json!(ttl));
        }
        let pod_template = self.pod_template()?;
        if !pod_template.is_empty() {
            spec.insert("podTemplate".to_owned(), Value::Object(pod_template));
        }
        let mut scheduling = Map::new();
        if let Some(queue) = &self.queue_name {
            scheduling.insert("queueName".to_owned(), json!(queue));
        }
        if let Some(priority) = &self.priority_class {
            scheduling.insert("priorityClass".to_owned(), json!(priority));
        }
        if !scheduling.is_empty() {
            spec.insert("scheduling".to_owned(), Value::Object(scheduling));
        }
        if let Some(total) = self.total_workers {
            let per_worker = max_concurrency.max(1).div_ceil(u64::from(total)).max(1);
            spec.insert("connectionsPerWorker".to_owned(), json!(per_worker));
        }
        Ok(spec)
    }

    /// The CLI-authored pod-template projection (the oracle's
    /// `DeploymentConfig.pod_template`). Direct mode renders it into its own
    /// JobSet pods; the operator path carries it on the AIPerfJob CR.
    pub(crate) fn pod_template(&self) -> Result<Map<String, Value>> {
        let mut pod = Map::new();
        let env_vars = key_value_map(&self.env_vars, "env_vars")?;
        let env_from_secrets = key_value_map(&self.env_from_secrets, "env_from_secrets")?;
        let invalid: Vec<&str> = env_from_secrets
            .iter()
            .filter(|(_, reference)| !reference.contains('/'))
            .map(|(name, _)| name.as_str())
            .collect();
        if !invalid.is_empty() {
            bail!(
                "env_from_secrets values must use 'secret_name/key' format. Missing '/' in entries: {}",
                invalid.join(", ")
            );
        }
        if !self.env_vars.is_empty() || !self.env_from_secrets.is_empty() {
            let mut env: Vec<Value> = env_vars
                .iter()
                .map(|(name, value)| json!({"name": name, "value": value}))
                .collect();
            env.extend(env_from_secrets.iter().map(|(name, reference)| {
                let (secret, key) = reference.split_once('/').unwrap_or((reference, ""));
                json!({"name": name, "valueFrom": {"secretKeyRef": {"name": secret, "key": key}}})
            }));
            pod.insert("env".to_owned(), Value::Array(env));
        }
        if !self.secret_mounts.is_empty() {
            let mounts = json_object_list(
                &self.secret_mounts,
                "--secret-mounts",
                r#"{"name": "llm-api-key", "mount_path": "/etc/secrets"}"#,
            )?;
            let mut volumes = Vec::new();
            let mut volume_mounts = Vec::new();
            for mount in mounts {
                let field = |key: &str| mount.get(key).and_then(Value::as_str);
                let name =
                    field("name").context("--secret-mounts entries require a string name")?;
                let mount_path = field("mount_path")
                    .context("--secret-mounts entries require a string mount_path")?;
                volumes.push(
                    json!({"name": format!("secret-{name}"), "secret": {"secretName": name}}),
                );
                let mut volume_mount = json!({
                    "name": format!("secret-{name}"),
                    "mountPath": mount_path,
                    "readOnly": true,
                });
                if let Some(sub_path) = field("sub_path").filter(|sub_path| !sub_path.is_empty()) {
                    volume_mount["subPath"] = json!(sub_path);
                }
                volume_mounts.push(volume_mount);
            }
            pod.insert("volumes".to_owned(), Value::Array(volumes));
            pod.insert("volumeMounts".to_owned(), Value::Array(volume_mounts));
        }
        if !self.node_selector.is_empty() {
            pod.insert(
                "nodeSelector".to_owned(),
                json!(node_selector(&self.node_selector)?),
            );
        }
        if !self.tolerations.is_empty() {
            let tolerations = json_object_list(
                &self.tolerations,
                "--tolerations",
                r#"{"key": "nvidia.com/gpu", "operator": "Exists"}"#,
            )?;
            pod.insert("tolerations".to_owned(), Value::Array(tolerations));
        }
        if !self.annotations.is_empty() {
            pod.insert(
                "annotations".to_owned(),
                json!(key_value_map(&self.annotations, "annotations")?),
            );
        }
        if !self.labels.is_empty() {
            pod.insert(
                "labels".to_owned(),
                json!(key_value_map(&self.labels, "labels")?),
            );
        }
        if !self.image_pull_secrets.is_empty() {
            let secrets: Vec<Value> = self
                .image_pull_secrets
                .iter()
                .map(|name| json!({"name": name}))
                .collect();
            pod.insert("imagePullSecrets".to_owned(), Value::Array(secrets));
        }
        if let Some(account) = &self.service_account {
            pod.insert("serviceAccountName".to_owned(), json!(account));
        }
        Ok(pod)
    }
}

/// Deep-merge `overlay` into `base` (oracle `resolver.deep_merge`): nested
/// mappings merge, every other value replaces.
pub(crate) fn deep_merge(base: &mut Map<String, Value>, overlay: Map<String, Value>) {
    for (key, value) in overlay {
        match (base.get_mut(&key), value) {
            (Some(Value::Object(existing)), Value::Object(value)) => deep_merge(existing, value),
            (_, value) => {
                base.insert(key, value);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(argv: &[&str]) -> CanonicalKubeArgs {
        #[derive(clap::Parser)]
        struct Probe {
            #[command(flatten)]
            deploy: crate::command_line::CanonicalArgs<CanonicalKubeArgs>,
        }
        let argv: Vec<String> = argv.iter().map(|token| (*token).to_owned()).collect();
        let argv = rewrite_dotted_map_flags(&argv).unwrap();
        <Probe as clap::Parser>::try_parse_from(std::iter::once("probe".to_owned()).chain(argv))
            .unwrap()
            .deploy
            .0
    }

    #[test]
    fn unauthored_flags_project_nothing() {
        assert!(args(&[]).deployment_spec(8).unwrap().is_empty());
    }

    #[test]
    fn deployment_flags_project_the_oracle_spec_shape() {
        let spec = args(&[
            "--image",
            "img:1",
            "--image-pull-policy",
            "never",
            "--ttl-seconds",
            "60",
            "--total-workers",
            "3",
            "--node-selector",
            "gpu=true",
            r#"{"zone": "a"}"#,
            "--tolerations",
            r#"[{"key": "nvidia.com/gpu", "operator": "Exists"}]"#,
            "--labels.team",
            "perf",
            "--annotations",
            "a=b",
            "--env-vars",
            "X=1",
            "--env-from-secrets",
            "TOKEN=hf/token",
            "--secret-mounts",
            r#"{"name": "key", "mount_path": "/etc/key", "sub_path": "k"}"#,
            "--image-pull-secrets",
            "regcred",
            "--service-account",
            "runner",
            "--queue-name",
            "q",
            "--priority-class",
            "high",
        ])
        .deployment_spec(8)
        .unwrap();
        assert_eq!(
            Value::Object(spec),
            json!({
                "image": "img:1",
                "imagePullPolicy": "Never",
                "ttlSecondsAfterFinished": 60,
                "podTemplate": {
                    "env": [
                        {"name": "X", "value": "1"},
                        {"name": "TOKEN", "valueFrom": {"secretKeyRef": {"name": "hf", "key": "token"}}},
                    ],
                    "volumes": [{"name": "secret-key", "secret": {"secretName": "key"}}],
                    "volumeMounts": [{"name": "secret-key", "mountPath": "/etc/key", "readOnly": true, "subPath": "k"}],
                    "nodeSelector": {"gpu": "true", "zone": "a"},
                    "tolerations": [{"key": "nvidia.com/gpu", "operator": "Exists"}],
                    "annotations": {"a": "b"},
                    "labels": {"team": "perf"},
                    "imagePullSecrets": [{"name": "regcred"}],
                    "serviceAccountName": "runner",
                },
                "scheduling": {"queueName": "q", "priorityClass": "high"},
                "connectionsPerWorker": 3,
            })
        );
    }

    #[test]
    fn env_from_secrets_requires_a_secret_key_reference() {
        let error = args(&["--env-from-secrets", "TOKEN=hf"])
            .deployment_spec(1)
            .unwrap_err();
        assert!(
            error.to_string().contains("Missing '/' in entries: TOKEN"),
            "{error}"
        );
    }

    #[test]
    fn total_workers_stamps_runtime_workers() {
        let mut spec = Map::new();
        args(&["--total-workers", "4"])
            .apply_total_workers(&mut spec)
            .unwrap();
        assert_eq!(
            Value::Object(spec),
            json!({"benchmark": {"runtime": {"workers": 4}}})
        );
    }

    #[test]
    fn total_workers_follows_an_envelope_runtime() {
        // Config v2 refuses runtime at both levels; the override lands in
        // the envelope location the document authored.
        let mut spec = json!({"runtime": {"statsInterval": 30}, "benchmark": {"model": "m"}})
            .as_object()
            .cloned()
            .unwrap();
        args(&["--total-workers", "4"])
            .apply_total_workers(&mut spec)
            .unwrap();
        assert_eq!(
            Value::Object(spec),
            json!({"runtime": {"statsInterval": 30, "workers": 4}, "benchmark": {"model": "m"}})
        );
    }

    #[test]
    fn deep_merge_keeps_unrelated_pod_template_fields() {
        let mut base = json!({"podTemplate": {"affinity": {"x": 1}, "nodeSelector": {"a": "1"}}})
            .as_object()
            .cloned()
            .unwrap();
        let overlay = json!({"podTemplate": {"nodeSelector": {"b": "2"}}})
            .as_object()
            .cloned()
            .unwrap();
        deep_merge(&mut base, overlay);
        assert_eq!(
            Value::Object(base),
            json!({"podTemplate": {"affinity": {"x": 1}, "nodeSelector": {"a": "1", "b": "2"}}})
        );
    }
}
