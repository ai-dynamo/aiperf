// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `artifacts.user_files` plan-layer support: authored entry validation and the
//! Jinja render shared by the local plan path and the Kubernetes roles.
//!
//! Authored entries ride the plan unrendered because the render context's run
//! identity (`artifact_dir`, `job_name`) is final only once the per-trial
//! `CanonicalOverlay::ArtifactDir` lands, matching the Python oracle's run-start
//! render (`aiperf.config.user_files`).

use std::path::{Path, PathBuf};

use aiperf_core::config::model::artifacts::UserFile;
use aiperf_core::config::model::config::BenchmarkConfig;
use aiperf_core::model::exchange::redact::redact_url;
use anyhow::{Context, Result, bail, ensure};
use minijinja::Environment;
use serde_json::Value;

/// Closed serialization format set for one user file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UserFileFormat {
    Json,
    Yaml,
    Text,
}

impl UserFileFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Json => "json",
            Self::Yaml => "yaml",
            Self::Text => "text",
        }
    }
}

/// One authored `user_files` entry carried through the plan with its Jinja
/// markers intact; rendered into a typed [`UserFile`] at run preparation.
#[derive(Clone, Debug)]
pub struct UserFileTemplate {
    pub path: String,
    pub format: UserFileFormat,
    pub content: Value,
}

/// Oracle path rules (`UserFile._validate_path`): non-empty, no C0 controls or
/// DEL, POSIX-relative, and no `..` segment. Returns the `PurePosixPath`
/// spelling (`.` and empty segments dropped) so the engine's all-Normal
/// component rule accepts every path the oracle accepts.
pub fn validate_user_file_path(path: &str, field: &str) -> Result<String> {
    ensure!(!path.is_empty(), "{field} cannot be empty");
    ensure!(
        !path.chars().any(|c| (c as u32) < 0x20 || c == '\x7f'),
        "{field} must not contain control characters"
    );
    ensure!(!path.starts_with('/'), "{field} must be relative");
    ensure!(
        !path.split('/').any(|segment| segment == ".."),
        "{field} must not contain '..' segments"
    );
    let normalized = path
        .split('/')
        .filter(|segment| !segment.is_empty() && *segment != ".")
        .collect::<Vec<_>>()
        .join("/");
    ensure!(!normalized.is_empty(), "{field} must name a file");
    Ok(normalized)
}

/// Resolve an authored or omitted format against the content type, mirroring
/// `UserFile._resolve_format`: omitted infers `text` for string content and
/// `json` otherwise; structured formats reject string content and `text`
/// requires it.
pub fn resolve_user_file_format(
    format: Option<&str>,
    content: &Value,
    field: &str,
) -> Result<UserFileFormat> {
    let format = match format {
        Some("json") => UserFileFormat::Json,
        Some("yaml") => UserFileFormat::Yaml,
        Some("text") => UserFileFormat::Text,
        Some(other) => bail!("{field}.format must be json, yaml, or text; found {other:?}"),
        None if content.is_string() => UserFileFormat::Text,
        None => UserFileFormat::Json,
    };
    match format {
        UserFileFormat::Json | UserFileFormat::Yaml => ensure!(
            !content.is_string(),
            "{field} format {:?} requires structured content; use format 'text' for string content",
            format.as_str()
        ),
        UserFileFormat::Text => ensure!(
            content.is_string(),
            "{field} format 'text' requires string content"
        ),
    }
    Ok(format)
}

/// Oracle `EPOCH_RE` (`\A\d{9,10}(\d{6})?\Z`), restricted to ASCII digits.
fn is_epoch_leaf(leaf: &str) -> bool {
    matches!(leaf.len(), 9 | 10 | 15 | 16) && leaf.bytes().all(|b| b.is_ascii_digit())
}

/// Lexically resolve `.`/`..` components of an absolute path, mirroring the
/// oracle's `Path.resolve()` for symlink-free layouts (`std::path::absolute`
/// keeps `..`). `..` past the root stays at the root, as on POSIX.
fn normalize_absolute_components(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::ParentDir => {
                normalized.pop();
            }
            std::path::Component::CurDir => {}
            component => normalized.push(component),
        }
    }
    normalized
}

/// Render authored entries against the local run identity and attach them to
/// the typed artifacts. Runs once per prepared run, after the final per-trial
/// artifact directory is known.
pub(crate) fn render_local_user_files(
    cfg: &mut BenchmarkConfig,
    variables: &serde_json::Map<String, Value>,
    artifact_dir: &Path,
    templates: Vec<UserFileTemplate>,
) -> Result<()> {
    let mut context = variables.clone();
    // Injected keys shadow same-named user variables, matching the Kubernetes
    // render and the oracle's "injected wins" rule, which warns per shadow.
    for name in [
        "epoch",
        "job_name",
        "namespace",
        "model",
        "endpoint_url",
        "artifact_dir",
    ] {
        if context.contains_key(name) {
            tracing::warn!(
                variable = name,
                "artifacts.user_files context variable shadowed by system-injected name; rename to avoid"
            );
        }
    }
    let absolute_dir = normalize_absolute_components(
        &std::path::absolute(artifact_dir)
            .context("resolve artifacts.user_files artifact_dir context")?,
    );
    let leaf = absolute_dir
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    // Oracle `_derive_run_meta`: an epoch-shaped (or "legacy") leaf means the
    // operator layout `<base>/<name>/<epoch>`, so the leaf is the epoch and
    // the parent names the job. Otherwise the leaf is the job name and the
    // epoch is wall-clock seconds at preparation.
    let (epoch, job_name) = if is_epoch_leaf(&leaf) || leaf == "legacy" {
        let parent = absolute_dir
            .parent()
            .and_then(Path::file_name)
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        (leaf, parent)
    } else {
        (chrono::Utc::now().timestamp().to_string(), leaf)
    };
    context.insert("epoch".to_owned(), Value::String(epoch));
    context.insert("job_name".to_owned(), Value::String(job_name));
    context.insert("namespace".to_owned(), Value::String(String::new()));
    context.insert(
        "model".to_owned(),
        Value::String(
            cfg.models
                .as_ref()
                .and_then(|models| models.items.first())
                .map(|model| model.name.clone())
                .unwrap_or_default(),
        ),
    );
    context.insert(
        "endpoint_url".to_owned(),
        Value::String(
            cfg.endpoint
                .as_ref()
                .and_then(|endpoint| endpoint.urls.first())
                .map(|url| redact_url(url))
                .unwrap_or_default(),
        ),
    );
    context.insert(
        "artifact_dir".to_owned(),
        Value::String(absolute_dir.display().to_string()),
    );

    let files = crate::resolve::options::config::template::run_template_within_deadline(
        "artifacts.user_files",
        crate::resolve::options::config::template::MAX_TEMPLATE_DURATION,
        move || {
            let environment =
                crate::resolve::options::config::template::bounded_user_files_environment();
            let mut files = Vec::with_capacity(templates.len());
            for template in templates {
                crate::resolve::options::config::template::template_worker_checkpoint()?;
                let rendered = render_user_file_value(
                    template.content,
                    &environment,
                    &context,
                    template.format != UserFileFormat::Text,
                )
                .with_context(|| {
                    format!("render artifacts.user_files entry {:?}", template.path)
                })?;
                let content = match template.format {
                    UserFileFormat::Json => serde_json::to_string_pretty(&rendered)
                        .context("serialize artifacts.user_files JSON"),
                    UserFileFormat::Yaml => serde_yaml::to_string(&rendered)
                        .context("serialize artifacts.user_files YAML"),
                    UserFileFormat::Text => rendered
                        .as_str()
                        .map(str::to_owned)
                        .context("artifacts.user_files text content must render to a string"),
                }
                .with_context(|| {
                    format!("serialize artifacts.user_files entry {:?}", template.path)
                })?;
                files.push(UserFile {
                    path: template.path,
                    format: template.format.as_str().to_owned(),
                    content,
                });
            }
            Ok(files)
        },
    )?;
    cfg.artifacts
        .as_mut()
        .context("canonical run artifacts")?
        .user_files = Some(files);
    Ok(())
}

/// Recursively render Jinja string leaves under strict undefined, coercing
/// scalars for structured formats (the oracle's `_render_recursive` and
/// `_coerce_scalar`). Strings without Jinja markers pass through untouched so
/// an authored literal like `"42"` stays a string.
pub(crate) fn render_user_file_value(
    value: Value,
    environment: &Environment<'_>,
    context: &serde_json::Map<String, Value>,
    coerce: bool,
) -> Result<Value> {
    crate::resolve::options::config::template::template_worker_checkpoint()?;
    match value {
        Value::String(content) => {
            if !content.contains("{{") && !content.contains("{%") && !content.contains("{#") {
                return Ok(Value::String(content));
            }
            let template = environment
                .template_from_str(&content)
                .context("parse artifacts.user_files template")?;
            let rendered = crate::resolve::options::config::template::render_within_output_bound(
                &template,
                minijinja::value::Serde(context),
            )
            .map_err(|error| {
                // The oracle names the available context keys when a render
                // hits an undefined variable.
                if error.kind() == minijinja::ErrorKind::UndefinedError {
                    let mut keys: Vec<&str> = context.keys().map(String::as_str).collect();
                    keys.sort_unstable();
                    anyhow::Error::new(error).context(format!(
                        "render artifacts.user_files template; available context keys: {}",
                        keys.join(", ")
                    ))
                } else {
                    anyhow::Error::new(error).context("render artifacts.user_files template")
                }
            })?;
            if !coerce {
                return Ok(Value::String(rendered));
            }
            crate::resolve::options::config::template::coerce_rendered(rendered)
        }
        Value::Array(values) => values
            .into_iter()
            .map(|value| render_user_file_value(value, environment, context, coerce))
            .collect::<Result<Vec<_>>>()
            .map(Value::Array),
        Value::Object(values) => values
            .into_iter()
            .map(|(key, value)| {
                render_user_file_value(value, environment, context, coerce)
                    .map(|value| (key, value))
            })
            .collect::<Result<serde_json::Map<_, _>>>()
            .map(Value::Object),
        value => Ok(value),
    }
}

/// Render raw authoring entries against an injected run-identity context and
/// decode the typed files. `scope` names the calling surface in diagnostics
/// (`Kubernetes`, `AIPerfSweep`). Entries that are not objects or lack
/// `content` pass through unrendered so the typed decode fails them with the
/// schema error; the resolved format is written back because the typed
/// [`UserFile`] requires it. The render runs in the bounded environment under
/// the shared template deadline: these entries are CR-author controlled but
/// execute inside the shared operator pod.
pub fn render_user_file_entries(
    entries: &mut Vec<Value>,
    context: &serde_json::Map<String, Value>,
    scope: &str,
) -> Result<Vec<UserFile>> {
    render_user_file_entries_within(
        std::mem::take(entries),
        context.clone(),
        scope.to_owned(),
        crate::resolve::options::config::template::MAX_TEMPLATE_DURATION,
    )
}

pub fn render_user_file_entries_within(
    mut entries: Vec<Value>,
    context: serde_json::Map<String, Value>,
    scope: String,
    deadline: std::time::Duration,
) -> Result<Vec<UserFile>> {
    let what = format!("{scope} artifacts.user_files");
    crate::resolve::options::config::template::run_template_within_deadline(
        &what,
        deadline,
        move || {
            let environment =
                crate::resolve::options::config::template::bounded_user_files_environment();
            for (index, entry) in entries.iter_mut().enumerate() {
                crate::resolve::options::config::template::template_worker_checkpoint()?;
                let Some(map) = entry.as_object_mut() else {
                    continue;
                };
                let Some(content) = map.get("content").cloned() else {
                    continue;
                };
                let field = format!("{scope} artifacts.user_files[{index}]");
                let format = resolve_user_file_format(
                    map.get("format").and_then(Value::as_str),
                    &content,
                    &field,
                )?;
                let rendered = render_user_file_value(
                    content,
                    &environment,
                    &context,
                    format != UserFileFormat::Text,
                )
                .with_context(|| {
                    format!(
                        "render {scope} artifacts.user_files entry {:?}",
                        map.get("path").and_then(Value::as_str).unwrap_or_default()
                    )
                })?;
                let serialized = match format {
                    UserFileFormat::Json => serde_json::to_string_pretty(&rendered)
                        .with_context(|| format!("serialize {scope} artifacts.user_files JSON"))?,
                    UserFileFormat::Yaml => serde_yaml::to_string(&rendered)
                        .with_context(|| format!("serialize {scope} artifacts.user_files YAML"))?,
                    UserFileFormat::Text => {
                        rendered.as_str().map(str::to_owned).with_context(|| {
                            format!(
                                "{scope} artifacts.user_files text content must render to a string"
                            )
                        })?
                    }
                };
                map.insert("content".to_owned(), Value::String(serialized));
                map.insert(
                    "format".to_owned(),
                    Value::String(format.as_str().to_owned()),
                );
            }
            serde_json::from_value(Value::Array(entries))
                .with_context(|| format!("decode rendered {scope} artifacts.user_files"))
        },
    )
}
