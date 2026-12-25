// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit online W&B API-key export, separate from the offline datastore.

#[cfg(feature = "test-util")]
#[doc(hidden)]
pub mod integration_support;

#[cfg(test)]
#[path = "../../../tests/export_wandb/support/pattern_fixture.rs"]
mod pattern_fixture;
#[cfg(test)]
#[path = "../../../tests/export_wandb/support/report_fixture.rs"]
mod report_fixture;
#[cfg(test)]
#[path = "online_tests.rs"]
mod tests;

use std::cell::OnceCell;
use std::collections::BTreeMap;
#[cfg(unix)]
use std::ffi::{CStr, CString, OsStr, OsString};
#[cfg(unix)]
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::fd::{AsRawFd, FromRawFd};
#[cfg(unix)]
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::os::unix::fs::MetadataExt;
#[cfg(unix)]
use std::path::Component;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use base64::Engine;
use md5::{Digest as _, Md5};
use percent_encoding::{AsciiSet, CONTROLS, utf8_percent_encode};
use reqwest::blocking::Client;
use reqwest::header::{ETAG, HeaderMap, HeaderName, HeaderValue};
use serde_json::{Value, json};
use tracing::{debug, info};
use url::Url;

use super::{
    ExportConfig, MetricRow, ReportView, STAT_COLUMN_KEYS, WandbExportConfig, build_config_items,
    build_metric_rows, build_metric_scalars, build_tags, cell_json, generate_run_id,
    table_file_json, table_file_value, table_media_name,
};
use crate::export::wandb::proto;

const MAX_RESPONSE: u64 = 1024 * 1024;
/// `Content-MD5` has no precomputed constant in reqwest's header table.
const CONTENT_MD5: HeaderName = HeaderName::from_static("content-md5");
const ARTIFACT_FILES_BATCH: usize = 128;
/// In-memory generated payloads (summary table, config.yaml, manifest) are
/// small by construction; 64 MiB is far above any legitimate one.
const MAX_GENERATED: u64 = 64 * 1024 * 1024;
/// Artifact files at or above this size use the SDK's multipart lane
/// (`S3MinMultiUploadSize`, wandb core/pkg/artifacts/multipart.go).
const MULTIPART_THRESHOLD: u64 = 2 << 30;
/// Largest accepted artifact file: the SDK's `S3MaxMultiUploadSize` (5 TiB).
/// Larger files fail closed.
const MAX_ARTIFACT_FILE: u64 = 5 << 40;
/// Default multipart part size (`S3DefaultChunkSize`); grows above ~1 TiB so
/// the part count stays within `MAX_PARTS`, rounded up to a 4096 multiple.
const PART_SIZE: u64 = 100 << 20;
/// S3 multipart part ceiling (`S3MaxParts`).
const MAX_PARTS: u64 = 10000;
/// Sanity bound on collected artifact files; GraphQL registration batches.
const MAX_FILES: usize = 8192;
const MAX_SCAN_ENTRIES: usize = 100_000;
const MAX_DEPTH: usize = 32;
const TIMEOUT: Duration = Duration::from_secs(20);
/// Minimum accepted effective throughput for a signed PUT before timeout.
const MIN_UPLOAD_RATE: u64 = 1024 * 1024;
/// Upper bound on any single signed-PUT window.
const MAX_PUT_TIMEOUT_SECS: u64 = 3600;

// Selection sets and variable names follow W&B SDK core/internal/gql/gql_gen.go.
const UPSERT: &str = "mutation UpsertBucket($name:String,$project:String,$entity:String,$displayName:String,$config:JSONString,$tags:[String!]) { upsertBucket(input:{name:$name,modelName:$project,entityName:$entity,displayName:$displayName,config:$config,tags:$tags}) { bucket { id name project { name entity { name } } historyLineCount } inserted } }";
const RUN_FILES: &str = "mutation CreateRunFiles($entity:String!,$project:String!,$run:String!,$files:[String!]!) { createRunFiles(input:{entityName:$entity,projectName:$project,runName:$run,files:$files}) { runID uploadHeaders files { name uploadUrl } } }";
const CREATE_ARTIFACT: &str = "mutation CreateArtifact($input:CreateArtifactInput!) { createArtifact(input:$input) { artifact { id state artifactSequence { latestArtifact { id } } } } }";
const CREATE_MANIFEST: &str = "mutation CreateArtifactManifest($artifactID:ID!,$baseArtifactID:ID,$name:String!,$digest:String!,$entityName:String!,$projectName:String!,$runName:String!,$manifestType:ArtifactManifestType!,$includeUpload:Boolean!) { createArtifactManifest(input:{artifactID:$artifactID,baseArtifactID:$baseArtifactID,name:$name,digest:$digest,entityName:$entityName,projectName:$projectName,runName:$runName,type:$manifestType}) { artifactManifest { id file { id uploadUrl @include(if:$includeUpload) uploadHeaders @include(if:$includeUpload) } } } }";
const CREATE_FILES: &str = "mutation CreateArtifactFiles($input:CreateArtifactFilesInput!) { createArtifactFiles(input:$input) { files { edges { node { displayName storagePath uploadUrl uploadHeaders uploadMultipartUrls { uploadID uploadUrlParts { partNumber uploadUrl } } artifact { id } } } } } }";
const COMMIT: &str = "mutation CommitArtifact($artifactID:ID!) { commitArtifact(input:{artifactID:$artifactID}) { artifact { id digest } } }";
const COMPLETE_MULTIPART: &str = "mutation CompleteMultipartUploadArtifact($completeMultipartAction:CompleteMultipartAction!,$completedParts:[UploadPartsInput!]!,$artifactID:ID!,$storagePath:String!,$uploadID:String!) { completeMultipartUploadArtifact(input:{completeMultipartAction:$completeMultipartAction,completedParts:$completedParts,artifactID:$artifactID,storagePath:$storagePath,uploadID:$uploadID}) { digest } }";

struct OnlineClient {
    api: Client,
    upload: Client,
    upload_loopback: OnceCell<Client>,
    base: Url,
    auth: String,
    multipart_threshold: u64,
    part_size: u64,
}

struct OnlineSettings {
    base: String,
    key: String,
    /// Test-only multipart lane override: (threshold, part size) in bytes.
    #[cfg(any(test, feature = "test-util"))]
    multipart: Option<(u64, u64)>,
}

struct OnlinePrepared {
    rows: Vec<MetricRow>,
    is_complete: bool,
    artifact_dir: PathBuf,
    project: String,
    entity: Option<String>,
    display_name: String,
    config: BTreeMap<String, ConfigValue>,
    tags: Vec<String>,
}

struct ConfigValue {
    raw: Box<serde_json::value::RawValue>,
    admitted: Value,
}

struct RunIdentity {
    entity: String,
    project: String,
    run: String,
    storage_id: String,
}

struct ArtifactRefs {
    client_id: String,
    sequence_client_id: String,
}

struct UploadFile {
    name: String,
    body: UploadBody,
    /// Whole-file MD5, base64: the `md5` spec field, sent for both the
    /// single-PUT and multipart lanes (SDK `MANIFEST_MD5` behavior).
    digest: String,
    /// Multipart descriptors, populated only for file bodies at or above the
    /// multipart threshold; empty selects the single-PUT lane.
    parts: Vec<PartSpec>,
}

enum UploadBody {
    /// Small in-memory payloads generated by the exporter itself.
    Bytes(Vec<u8>),
    /// An artifact file streamed from disk: re-opened under the collection
    /// anchor and verified against this stat immediately before upload.
    File(FileStat),
}

struct FileStat {
    relative: PathBuf,
    len: u64,
    inode: u64,
    modified: (i64, i64),
}

struct PartSpec {
    /// 1-indexed, matching the SDK's `uploadPartsInput` numbering.
    number: u64,
    offset: u64,
    len: u64,
    /// Lowercase hex MD5 of the part, sent in `uploadPartsInput`.
    hex_md5: String,
    /// Raw part MD5 bytes; sent base64-encoded as the part PUT's Content-MD5.
    raw_md5: [u8; 16],
}

impl UploadFile {
    fn new_bytes(name: String, bytes: Vec<u8>) -> Self {
        let digest = base64::engine::general_purpose::STANDARD.encode(Md5::digest(&bytes));
        Self {
            name,
            body: UploadBody::Bytes(bytes),
            digest,
            parts: Vec::new(),
        }
    }

    fn len(&self) -> u64 {
        match &self.body {
            UploadBody::Bytes(bytes) => bytes.len() as u64,
            UploadBody::File(stat) => stat.len,
        }
    }
}

impl UploadBody {
    /// Materialize the signed-PUT body. File bodies are re-opened under the
    /// collection anchor and fail closed when the on-disk file changed since
    /// its digest pass.
    fn into_request(self, anchor: Option<&File>) -> Result<(reqwest::blocking::Body, u64)> {
        match self {
            Self::Bytes(bytes) => {
                let len = bytes.len() as u64;
                Ok((reqwest::blocking::Body::from(bytes), len))
            }
            Self::File(stat) => {
                let anchor = anchor.context("W&B artifact upload lost its directory anchor")?;
                let file = reopen_verified(anchor, &stat)?;
                Ok((reqwest::blocking::Body::from(file), stat.len))
            }
        }
    }
}

pub(super) fn export_online(
    report: &dyn ReportView,
    artifact_dir: &Path,
    cfg: &ExportConfig,
    project: &str,
) -> Result<()> {
    let settings = OnlineSettings::from_env()?;
    export_with_settings(report, artifact_dir, cfg, project, settings)
}

fn export_with_settings(
    report: &dyn ReportView,
    artifact_dir: &Path,
    cfg: &ExportConfig,
    project: &str,
    settings: OnlineSettings,
) -> Result<()> {
    let config = prepare_config(&cfg.wandb)?;
    let prepared = OnlinePrepared {
        rows: build_metric_rows(report, &cfg.console_txt),
        is_complete: report.run_summary().effective_incomplete_reason().is_none(),
        artifact_dir: artifact_dir.to_owned(),
        project: project.to_owned(),
        entity: cfg.wandb.entity.clone(),
        display_name: online_run_name(&cfg.wandb, chrono::Utc::now().timestamp()),
        config,
        tags: build_tags(report, &cfg.wandb),
    };
    // reqwest::blocking creates an internal runtime and panics inside Tokio.
    // Own every blocking client and upload on one bounded, joined OS thread.
    std::thread::Builder::new()
        .name("aiperf-wandb-online".into())
        .spawn(move || export_prepared(prepared, settings))
        .context("W&B online export thread unavailable")?
        .join()
        .map_err(|payload| {
            let message = payload
                .downcast_ref::<&str>()
                .map(|message| (*message).to_owned())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "non-string panic payload".to_owned());
            anyhow::anyhow!("W&B online export thread panicked: {message}")
        })?
}

fn export_prepared(prepared: OnlinePrepared, settings: OnlineSettings) -> Result<()> {
    let client = OnlineClient::new(settings)?;
    let run_id = generate_run_id();
    let config_json = config_json(&prepared.config)?;
    let init = client.graphql(
        "UpsertBucket",
        UPSERT,
        json!({
            "name":run_id,"project":prepared.project,"entity":prepared.entity,
            "displayName":prepared.display_name,"config":config_json,"tags":prepared.tags
        }),
    )?;
    let bucket = &init["upsertBucket"]["bucket"];
    let run = required_str(bucket, "name", "UpsertBucket")?;
    let entity = required_str(&bucket["project"]["entity"], "name", "UpsertBucket")?;
    let project = required_str(&bucket["project"], "name", "UpsertBucket")?;
    let storage_id = required_str(bucket, "id", "UpsertBucket")?;
    let identity = RunIdentity {
        entity,
        project,
        run,
        storage_id,
    };
    if identity.run != run_id {
        let _ = client.stream(
            &identity.entity,
            &identity.project,
            &identity.run,
            json!({"complete":true,"exitcode":1}),
        );
        bail!("W&B UpsertBucket returned a different run identity");
    }
    debug!(
        entity = %identity.entity,
        project = %identity.project,
        run = %identity.run,
        "W&B run upserted"
    );
    let result = export_initialized(&client, &prepared, &identity);
    if result.is_err() {
        // A failed initialized run must not be presented as successfully completed.
        let _ = client.stream(
            &identity.entity,
            &identity.project,
            &identity.run,
            json!({"complete":true,"exitcode":1}),
        );
    } else {
        info!(
            entity = %identity.entity,
            project = %identity.project,
            run = %identity.run,
            base = %client.base,
            "W&B online export complete"
        );
    }
    result
}

fn export_initialized(
    client: &OnlineClient,
    prepared: &OnlinePrepared,
    identity: &RunIdentity,
) -> Result<()> {
    let RunIdentity {
        entity,
        project,
        run,
        ..
    } = identity;
    let rows = &prepared.rows;
    let table = table_file_json(rows)?.into_bytes();
    if table.len() as u64 > MAX_GENERATED {
        bail!("W&B table exceeds generated payload limit");
    }
    let (table_name, sha) = table_media_name(&table);
    let table_file = UploadFile::new_bytes(table_name.clone(), table);
    let table_size = table_file.len() as usize;
    // The implicit run_table entry uses Table.to_json(artifact), not the run-media JSON.
    let artifact_table = artifact_table_json(rows)?;
    if artifact_table.len() as u64 > MAX_GENERATED {
        bail!("W&B artifact table exceeds generated payload limit");
    }
    let refs = client.upload_artifact(
        identity,
        &format!("run-{run}-summary_metrics"),
        "run_table",
        vec![UploadFile::new_bytes(
            "summary_metrics.table.json".to_string(),
            artifact_table,
        )],
        None,
    )?;
    client.run_files(identity, vec![table_file])?;
    debug!("W&B summary metrics table uploaded");
    let descriptor = json!({
        "_type":"table-file","path":table_name,"sha256":sha,"size":table_size,
        "ncols":STAT_COLUMN_KEYS.len()+1,"nrows":rows.len(),"log_mode":"IMMUTABLE",
        "artifact_path":format!("wandb-client-artifact://{}/summary_metrics.table.json", refs.client_id),
        "_latest_artifact_path":format!("wandb-client-artifact://{}:latest/summary_metrics.table.json", refs.sequence_client_id)
    });
    let mut history = serde_json::Map::new();
    history.insert("summary_metrics".to_string(), descriptor.clone());
    let mut summary_fields = serde_json::Map::new();
    summary_fields.insert("summary_metrics".to_string(), descriptor);
    for (key, value) in build_metric_scalars(rows, prepared.is_complete) {
        let value = cell_json(Some(value));
        history.insert(key.clone(), value.clone());
        summary_fields.insert(key, value);
    }
    history.insert("_step".to_string(), json!(0));
    let line = serde_json::to_string(&Value::Object(history))?;
    let summary = serde_json::to_string(&Value::Object(summary_fields))?;
    client.stream(
        entity,
        project,
        run,
        json!({"files":{
            "wandb-history.jsonl":{"offset":0,"content":[line]},
            "wandb-summary.json":{"offset":0,"content":[summary.clone()]}
        }}),
    )?;

    let (anchor, files) = collect_files(
        &prepared.artifact_dir,
        client.multipart_threshold,
        client.part_size,
    )?;
    debug!(files = files.len(), "W&B artifact files collected");
    if !files.is_empty() {
        client.upload_artifact(
            identity,
            &format!("aiperf-{run}"),
            "aiperf-run",
            files,
            Some(&anchor),
        )?;
    }
    let config_yaml = config_yaml(&prepared.config)?;
    if config_yaml.len() as u64 > MAX_GENERATED || summary.len() as u64 > MAX_GENERATED {
        bail!("W&B final run file exceeds generated payload limit");
    }
    client.run_files(
        identity,
        vec![
            UploadFile::new_bytes("wandb-summary.json".to_string(), summary.into_bytes()),
            UploadFile::new_bytes("config.yaml".to_string(), config_yaml.into_bytes()),
        ],
    )?;
    client.stream(entity, project, run, json!({"complete":true,"exitcode":0}))?;
    Ok(())
}

fn online_run_name(cfg: &WandbExportConfig, epoch_seconds: i64) -> String {
    cfg.run_name
        .clone()
        .unwrap_or_else(|| match cfg.benchmark_id.as_deref() {
            Some(id) if !id.is_empty() => {
                format!("aiperf-{}", id.chars().take(8).collect::<String>())
            }
            _ => format!("aiperf-{epoch_seconds}"),
        })
}

fn prepare_config(cfg: &WandbExportConfig) -> Result<BTreeMap<String, ConfigValue>> {
    build_config_items(cfg)?
        .into_iter()
        .map(|item| {
            // ConfigItem owns normalization and exact wide integer tokens. Keep
            // the ordinary decoder as admission, not as the numeric wire owner.
            let admitted =
                serde_json::from_str(&item.value_json).context("W&B config value invalid")?;
            let raw =
                serde_json::from_str(&item.value_json).context("W&B config JSON text invalid")?;
            Ok((item.key, ConfigValue { raw, admitted }))
        })
        .collect()
}

fn config_json(config: &BTreeMap<String, ConfigValue>) -> Result<String> {
    let entries = config
        .iter()
        .map(|(key, value)| {
            Ok(format!(
                "{}:{{\"desc\":null,\"value\":{}}}",
                serde_json::to_string(key)?,
                value.raw.get(),
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(format!("{{{}}}", entries.join(",")))
}

/// Serialize the SDK's config.yaml shape without narrowing integer tokens.
/// Top-level keys stay sorted; ordinary entries keep their existing YAML bytes.
fn config_yaml(config: &BTreeMap<String, ConfigValue>) -> Result<String> {
    if config.is_empty() {
        return Ok("wandb_version: 1".to_string());
    }
    let mut output = "wandb_version: 1\n\n".to_string();
    for (key, value) in config {
        // ConfigItem text is already normalized. Only restored wide integers
        // can differ from this ordinary Value serialization.
        if value.raw.get() == serde_json::to_string(&value.admitted)? {
            let entry = BTreeMap::from([(key, json!({"desc":null,"value":value.admitted}))]);
            output.push_str(
                &serde_yaml::to_string(&entry).context("W&B config YAML serialization failed")?,
            );
            continue;
        }
        output.push_str(&config_yaml_key(key)?.join("\n"));
        output.push_str("\n  desc: null\n  value:");
        let lines = config_yaml_lines(&value.raw, &value.admitted)?;
        let indent = match &value.admitted {
            Value::Object(map) if !map.is_empty() => 4,
            Value::Array(array) if !array.is_empty() => 2,
            _ => {
                output.push(' ');
                output.push_str(&lines[0]);
                output.push('\n');
                continue;
            }
        };
        output.push('\n');
        for line in lines {
            output.push_str(&" ".repeat(indent));
            output.push_str(&line);
            output.push('\n');
        }
    }
    Ok(output)
}

fn config_yaml_lines(raw: &serde_json::value::RawValue, admitted: &Value) -> Result<Vec<String>> {
    // Every branch emits at least one line: one scalar/empty container, or
    // the first entry of a nonempty collection. Parents can inline that head.
    match admitted {
        Value::Object(map) if !map.is_empty() => {
            let mut fields: BTreeMap<String, Box<serde_json::value::RawValue>> =
                serde_json::from_str(raw.get())?;
            let mut lines = Vec::new();
            for (key, value) in map {
                let raw = fields
                    .remove(key)
                    .context("admitted config member missing")?;
                let children = config_yaml_lines(&raw, value)?;
                let mut key_lines = config_yaml_key(key)?;
                match value {
                    Value::Object(map) if !map.is_empty() => {
                        lines.extend(key_lines);
                        lines.extend(children.into_iter().map(|line| format!("  {line}")));
                    }
                    Value::Array(array) if !array.is_empty() => {
                        lines.extend(key_lines);
                        lines.extend(children);
                    }
                    _ => {
                        key_lines
                            .last_mut()
                            .context("config YAML key missing")?
                            .push_str(&format!(" {}", children[0]));
                        lines.extend(key_lines);
                    }
                }
            }
            Ok(lines)
        }
        Value::Array(array) if !array.is_empty() => {
            let elements: Vec<Box<serde_json::value::RawValue>> = serde_json::from_str(raw.get())?;
            anyhow::ensure!(
                elements.len() == array.len(),
                "admitted config array changed"
            );
            let mut lines = Vec::new();
            for (raw, value) in elements.iter().zip(array) {
                let children = config_yaml_lines(raw, value)?;
                lines.push(format!("- {}", children[0]));
                lines.extend(children.into_iter().skip(1).map(|line| format!("  {line}")));
            }
            Ok(lines)
        }
        Value::String(text) => Ok(vec![config_yaml_string(text)?]),
        Value::Number(_) => {
            let exact = super::exact_config_value(raw, admitted)?;
            if exact != serde_json::to_string(admitted)? {
                return Ok(vec![exact]);
            }
            Ok(vec![
                serde_yaml::to_string(admitted)?
                    .trim_end_matches('\n')
                    .to_owned(),
            ])
        }
        _ => Ok(vec![
            serde_yaml::to_string(admitted)?
                .trim_end_matches('\n')
                .to_owned(),
        ]),
    }
}

fn config_yaml_key(key: &str) -> Result<Vec<String>> {
    let scalar = config_yaml_string(key)?;
    // YAML simple keys have a 1024-character bound. Counting encoded bytes
    // conservatively selects explicit-key syntax without narrowing JSON keys.
    if scalar.len() > 1024 {
        Ok(vec![format!("? {scalar}"), ":".to_owned()])
    } else {
        Ok(vec![format!("{scalar}:")])
    }
}

fn config_yaml_string(text: &str) -> Result<String> {
    let scalar = serde_yaml::to_string(text)?;
    let scalar = scalar.trim_end_matches('\n');
    if !scalar.contains(['\n', '\r'])
        && !text.contains(['\n', '\r'])
        && !text.chars().any(config_yaml_escape)
    {
        return Ok(scalar.to_owned());
    }
    // JSON quoting supplies the ordinary control escapes. YAML additionally
    // treats NEL/LS/PS as line breaks and excludes raw C1/non-printable scalars.
    let mut escaped = String::new();
    for character in serde_json::to_string(text)?.chars() {
        if config_yaml_escape(character) {
            escaped.push_str(&format!("\\u{:04x}", u32::from(character)));
        } else {
            escaped.push(character);
        }
    }
    Ok(escaped)
}

fn config_yaml_escape(character: char) -> bool {
    matches!(
        character,
        '\u{7f}'..='\u{9f}' | '\u{2028}' | '\u{2029}' | '\u{feff}' | '\u{fffe}' | '\u{ffff}'
    )
}

/// The `Table.to_json(artifact)` payload form for the implicit `run_table`
/// artifact: the run-media columns/data plus the SDK's typed column map.
pub(crate) fn artifact_table_json(rows: &[MetricRow]) -> Result<Vec<u8>> {
    let mut types = BTreeMap::new();
    types.insert("Metric".to_string(), "string");
    for (index, name) in STAT_COLUMN_KEYS.iter().enumerate() {
        let kind = if rows.iter().any(|row| row.cells[index].is_some()) {
            "number"
        } else {
            "unknown"
        };
        types.insert((*name).to_string(), kind);
    }
    let type_map: BTreeMap<_, _> = types
        .into_iter()
        .map(|(column, kind)| {
            (
                column,
                json!({"wb_type":"union","params":{"allowed_types":[
                    {"wb_type":"none"},{"wb_type":kind}
                ]}}),
            )
        })
        .collect();
    let table = table_file_value(rows);
    serde_json::to_vec(&json!({
        "_type":"table","columns":table["columns"],"data":table["data"],
        "ncols":STAT_COLUMN_KEYS.len()+1,"nrows":rows.len(),
        "column_types":{"wb_type":"typedDict","params":{"type_map":type_map}},
        "log_mode":"IMMUTABLE"
    }))
    .context("W&B artifact table serialization failed")
}

/// Hex MD5 manifest digest over name-sorted `name:b64md5` lines — the SDK's
/// `wandb-artifact-manifest-v1` digest algorithm.
pub(crate) fn manifest_digest_hex<'a>(entries: impl Iterator<Item = (&'a str, &'a str)>) -> String {
    let mut digest = Md5::new();
    digest.update(b"wandb-artifact-manifest-v1\n");
    for (name, file_digest) in entries {
        digest.update(format!("{name}:{file_digest}\n").as_bytes());
    }
    format!("{:x}", digest.finalize())
}

/// A 128-character lowercase alphanumeric client id, matching the SDK's
/// artifact client/sequence id shape.
fn generate_client_id() -> String {
    use rand::Rng;
    const ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789";
    let mut rng = rand::rng();
    (0..128)
        .map(|_| ALPHABET[rng.random_range(0..ALPHABET.len())] as char)
        .collect()
}

/// Manifest with the SDK's storage-policy v1 / V2 layout stamps, contents
/// sorted by logical path.
fn artifact_manifest(mut contents: Vec<proto::ArtifactManifestEntry>) -> proto::ArtifactManifest {
    contents.sort_by(|a, b| a.path.cmp(&b.path));
    proto::ArtifactManifest {
        version: 1,
        storage_policy: "wandb-storage-policy-v1".to_string(),
        storage_policy_config: vec![proto::StoragePolicyConfigItem {
            key: "storageLayout".to_string(),
            value_json: "\"V2\"".to_string(),
        }],
        contents,
    }
}

/// One finalized artifact record with the `latest` alias and fresh client ids.
pub(crate) fn artifact_record(
    run_id: &str,
    project: &str,
    entity: &str,
    kind: &str,
    name: &str,
    contents: Vec<proto::ArtifactManifestEntry>,
) -> proto::ArtifactRecord {
    let digest = manifest_digest_hex(
        contents
            .iter()
            .map(|entry| (entry.path.as_str(), entry.digest.as_str())),
    );
    proto::ArtifactRecord {
        run_id: run_id.to_string(),
        project: project.to_string(),
        entity: entity.to_string(),
        r#type: kind.to_string(),
        name: name.to_string(),
        digest,
        aliases: vec!["latest".to_string()],
        manifest: Some(artifact_manifest(contents)),
        finalize: true,
        client_id: generate_client_id(),
        sequence_client_id: generate_client_id(),
    }
}

/// Open or create one directory component with no-follow semantics: a fresh
/// `mkdirat`, else an `O_NOFOLLOW` open that fails closed (`ELOOP`) on a
/// pre-existing symlink. A non-directory entry fails closed.
#[cfg(unix)]
fn open_or_create_dir(parent: &File, name: &OsStr) -> Result<File> {
    let cname = CString::new(name.as_bytes()).context("W&B staging name invalid")?;
    let rc = unsafe { libc::mkdirat(parent.as_raw_fd(), cname.as_ptr(), 0o700) };
    if rc != 0 {
        let error = std::io::Error::last_os_error();
        if error.raw_os_error() != Some(libc::EEXIST) {
            return Err(error).context("W&B staging directory creation failed");
        }
    }
    let dir = open_child(parent, name)?;
    if !dir
        .metadata()
        .context("W&B staging metadata unavailable")?
        .is_dir()
    {
        bail!("W&B staging path is not a directory");
    }
    Ok(dir)
}

/// Create a staging leaf with `O_CREAT | O_EXCL | O_NOFOLLOW`: a pre-existing
/// file or symlink at the leaf fails closed.
#[cfg(unix)]
fn create_leaf_no_follow(dir: &File, name: &OsStr) -> Result<File> {
    let cname = CString::new(name.as_bytes()).context("W&B staging name invalid")?;
    let fd = unsafe {
        libc::openat(
            dir.as_raw_fd(),
            cname.as_ptr(),
            libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            0o600,
        )
    };
    if fd < 0 {
        bail!("W&B staging leaf exists or is unsafe");
    }
    Ok(unsafe { File::from_raw_fd(fd) })
}

/// Create `<root>/wandb/artifacts/staging/export-<run_id>/` under the
/// canonicalized artifact anchor — every component, including the per-export
/// directory, is opened or created with no-follow semantics; the exclusively
/// created leaves fail closed on any pre-planted content — returning its
/// absolute path and open handle.
#[cfg(unix)]
fn open_staging_dir(root: &Path, run_id: &str) -> Result<(PathBuf, File)> {
    let absolute = if root.is_absolute() {
        root.to_path_buf()
    } else {
        std::env::current_dir()
            .context("W&B current directory unavailable")?
            .join(root)
    };
    let absolute =
        std::fs::canonicalize(&absolute).context("W&B artifact directory unavailable")?;
    let anchor = open_root_no_symlinks(root)?;
    let mut dir = open_or_create_dir(&anchor, OsStr::new("wandb"))?;
    dir = open_or_create_dir(&dir, OsStr::new("artifacts"))?;
    dir = open_or_create_dir(&dir, OsStr::new("staging"))?;
    let export = format!("export-{run_id}");
    let export_dir = open_or_create_dir(&dir, OsStr::new(&export))?;
    Ok((
        absolute
            .join("wandb")
            .join("artifacts")
            .join("staging")
            .join(&export),
        export_dir,
    ))
}

/// Stage one exporter-generated payload under the per-export staging dir at
/// `relative` (a reserved sub-namespace such as `run_table/`, so an eligible
/// benchmark file of the same name cannot collide with it); the leaf is
/// exclusively created. Returns the absolute path the manifest's `local_path`
/// names.
#[cfg(unix)]
pub(crate) fn stage_generated_payload(
    root: &Path,
    run_id: &str,
    relative: &Path,
    bytes: &[u8],
) -> Result<PathBuf> {
    let (abs, export_dir) = open_staging_dir(root, run_id)?;
    let mut parent = export_dir;
    let mut components = relative.iter().peekable();
    while let Some(component) = components.next() {
        if components.peek().is_none() {
            let mut leaf = create_leaf_no_follow(&parent, component)?;
            leaf.write_all(bytes)
                .context("W&B staging payload write failed")?;
        } else {
            parent = open_or_create_dir(&parent, component)?;
        }
    }
    Ok(abs.join(relative))
}

/// Collect the eligible artifact bundle and stage a copy of each file into
/// the per-export staging dir's reserved `aiperf-run/` namespace (the SDK's
/// mutable-policy semantics): bytes are read from a verified anchored re-open
/// — the digest pass's identity is re-verified at copy time — and written to
/// exclusively created leaves, so a pre-sync symlink swap of a source file
/// cannot redirect the later `wandb sync` upload. The generated-payload
/// namespace (`run_table/`) stays disjoint from collected relative paths, so
/// no eligible source layout can collide with it. Manifest entries name the
/// staged copies.
#[cfg(unix)]
pub(crate) fn stage_artifact_manifest_entries(
    root: &Path,
    run_id: &str,
) -> Result<Vec<proto::ArtifactManifestEntry>> {
    let (anchor, files) = collect_files(root, MULTIPART_THRESHOLD, PART_SIZE)?;
    if files.is_empty() {
        return Ok(Vec::new());
    }
    let (abs, export_dir) = open_staging_dir(root, run_id)?;
    let bundle_dir = open_or_create_dir(&export_dir, OsStr::new("aiperf-run"))?;
    let bundle_abs = abs.join("aiperf-run");
    let mut entries = Vec::with_capacity(files.len());
    for file in files {
        let UploadFile {
            name, body, digest, ..
        } = file;
        let UploadBody::File(stat) = body else {
            bail!("W&B collector returned a generated payload");
        };
        let mut source = reopen_verified(&anchor, &stat)?;
        let mut components = stat.relative.iter().peekable();
        let mut parent = bundle_dir
            .try_clone()
            .context("W&B staging directory unavailable")?;
        while let Some(component) = components.next() {
            if components.peek().is_none() {
                let mut leaf = create_leaf_no_follow(&parent, component)?;
                // Copy with a live digest: the manifest must describe the
                // staged bytes, so a mid-copy source modification fails
                // closed instead of publishing a mismatched manifest.
                let mut hasher = Md5::new();
                let mut buffer = vec![0_u8; 1024 * 1024];
                let mut copied = 0_u64;
                loop {
                    let read = source
                        .read(&mut buffer)
                        .context("W&B artifact read failed")?;
                    if read == 0 || copied + read as u64 > stat.len {
                        break;
                    }
                    hasher.update(&buffer[..read]);
                    leaf.write_all(&buffer[..read])
                        .context("W&B staging copy failed")?;
                    copied += read as u64;
                }
                if copied != stat.len
                    || base64::engine::general_purpose::STANDARD.encode(hasher.finalize()) != digest
                {
                    bail!("W&B artifact file changed during staging");
                }
                // Post-copy identity re-check of the source.
                verify_stat(&source, &stat)?;
            } else {
                parent = open_or_create_dir(&parent, component)?;
            }
        }
        let Some(local_path) = bundle_abs.join(&stat.relative).to_str().map(str::to_owned) else {
            debug!(path = %stat.relative.display(), "skipping artifact entry with a non-UTF-8 anchor");
            continue;
        };
        entries.push(proto::ArtifactManifestEntry {
            path: name,
            digest,
            size: stat.len as i64,
            local_path,
        });
    }
    entries.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(entries)
}

/// Name of the environment variable carrying the W&B API key.
///
/// @env type: string (secret)
/// @env default: null
/// @env description: W&B API key for the native online upload (`--wandb-online`). Unset or empty means no request; a non-Unicode value is rejected with a fixed diagnostic that does not echo it.
pub(crate) const API_KEY_ENV: &str = "WANDB_API_KEY";

/// Name of the environment variable carrying the W&B API origin.
///
/// @env type: string
/// @env default: const
/// @env description: W&B API origin for the native online upload. Unset uses the default origin; a malformed or non-Unicode explicit value fails rather than silently falling back.
pub(crate) const BASE_URL_ENV: &str = "WANDB_BASE_URL";
const DEFAULT_WANDB_BASE_URL: &str = "https://api.wandb.ai";

impl OnlineSettings {
    fn from_env() -> Result<Self> {
        let key = resolve_api_key(aiperf_core::env::read_raw(API_KEY_ENV))?;
        let base = resolve_base_url(aiperf_core::env::read_raw(BASE_URL_ENV))?;
        Ok(Self {
            base,
            key,
            #[cfg(any(test, feature = "test-util"))]
            multipart: None,
        })
    }
}

/// Resolve the API key from the environment owner's read.
///
/// A non-Unicode value fails closed, as it did when the read was a direct
/// `std::env::var`. `read_raw`'s own non-Unicode diagnostic embeds the raw
/// value, so it is replaced with a fixed message: this is a credential read and
/// must never echo what it rejected.
fn resolve_api_key(
    value: std::result::Result<Option<String>, aiperf_core::env::EnvError>,
) -> Result<String> {
    match value {
        Ok(Some(value)) if !value.trim().is_empty() => Ok(value),
        Ok(_) => bail!("W&B online export requires WANDB_API_KEY"),
        Err(_) => bail!("W&B WANDB_API_KEY is invalid"),
    }
}

/// Resolve the API origin from the environment owner's read.
///
/// Unset (and a non-Unicode value, which fails closed) keeps the documented
/// contract that only an absent `WANDB_BASE_URL` falls back to the default
/// origin; an explicit but unusable one is an error, not a silent downgrade.
fn resolve_base_url(
    value: std::result::Result<Option<String>, aiperf_core::env::EnvError>,
) -> Result<String> {
    match value {
        Ok(Some(value)) => Ok(value),
        Ok(None) => Ok(DEFAULT_WANDB_BASE_URL.to_string()),
        Err(_) => bail!("W&B WANDB_BASE_URL is invalid"),
    }
}

fn client_builder() -> reqwest::blocking::ClientBuilder {
    Client::builder()
        .timeout(TIMEOUT)
        .connect_timeout(Duration::from_secs(5))
        .redirect(reqwest::redirect::Policy::none())
}

impl OnlineClient {
    fn new(settings: OnlineSettings) -> Result<Self> {
        let base = safe_api_base(&settings.base)?;
        let api_builder = client_builder();
        let api = if is_loopback_ip(&base) {
            api_builder.no_proxy()
        } else {
            api_builder
        }
        .build()
        .context("W&B API client initialization failed")?;
        let upload = client_builder()
            .build()
            .context("W&B upload client initialization failed")?;
        let auth =
            base64::engine::general_purpose::STANDARD.encode(format!("api:{}", settings.key));
        #[cfg(any(test, feature = "test-util"))]
        let (multipart_threshold, part_size) = settings
            .multipart
            .unwrap_or((MULTIPART_THRESHOLD, PART_SIZE));
        #[cfg(not(any(test, feature = "test-util")))]
        let (multipart_threshold, part_size) = (MULTIPART_THRESHOLD, PART_SIZE);
        Ok(Self {
            api,
            upload,
            upload_loopback: OnceCell::new(),
            base,
            auth,
            multipart_threshold,
            part_size,
        })
    }

    // The loopback no-proxy client only serves mock-server signed URLs, so it is
    // built on first use rather than paying a runtime thread on every export.
    fn loopback_upload(&self) -> Result<&Client> {
        if let Some(client) = self.upload_loopback.get() {
            return Ok(client);
        }
        let client = client_builder()
            .no_proxy()
            .build()
            .context("W&B loopback upload client initialization failed")?;
        Ok(self.upload_loopback.get_or_init(|| client))
    }

    fn api_url(&self, path: &str) -> Result<Url> {
        // Only paths constructed here reach the API-authenticated client.
        self.base.join(path).context("W&B API path invalid")
    }

    fn graphql(&self, operation: &str, query: &str, variables: Value) -> Result<Value> {
        let response = self
            .api
            .post(self.api_url("graphql")?)
            .header("Authorization", format!("Basic {}", self.auth))
            .json(&json!({"operationName":operation,"query":query,"variables":variables}))
            .send()
            .map_err(|error| {
                anyhow::anyhow!(
                    "W&B {operation} request failed ({})",
                    send_failure_class(&error)
                )
            })?;
        let value = read_response(response, operation)?;
        if value
            .get("errors")
            .is_some_and(|e| e.as_array().is_none_or(|a| !a.is_empty()))
        {
            bail!("W&B {operation} returned GraphQL errors");
        }
        value
            .get("data")
            .filter(|v| v.is_object())
            .cloned()
            .with_context(|| format!("W&B {operation} missing data"))
    }

    fn stream(&self, entity: &str, project: &str, run: &str, body: Value) -> Result<()> {
        let path = format!(
            "files/{}/{}/{}/file_stream",
            encode_segment(entity),
            encode_segment(project),
            encode_segment(run)
        );
        let response = self
            .api
            .post(self.api_url(&path)?)
            .header("Authorization", format!("Basic {}", self.auth))
            .json(&body)
            .send()
            .map_err(|error| {
                anyhow::anyhow!(
                    "W&B file stream request failed ({})",
                    send_failure_class(&error)
                )
            })?;
        let reply = read_response(response, "file stream")?;
        if reply["stopped"] == true {
            bail!("W&B run stopped by server");
        }
        Ok(())
    }

    /// Single signed PUT with a caller-built header set and a floor-throughput
    /// timeout scaled to the body length. Returns the response ETag verbatim;
    /// the multipart completion mutation requires it.
    fn put(
        &self,
        signed: &str,
        headers: HeaderMap,
        body: reqwest::blocking::Body,
        len: u64,
    ) -> Result<Option<String>> {
        let url = safe_signed_url(signed)?;
        let upload = if is_loopback_ip(&url) {
            self.loopback_upload()?
        } else {
            &self.upload
        };
        let response = upload
            .put(url)
            .timeout(put_timeout(len))
            .headers(headers)
            .body(body)
            .send()
            .map_err(|error| {
                anyhow::anyhow!("W&B signed upload failed ({})", send_failure_class(&error))
            })?;
        // Never include signed URLs or response bodies in errors.
        if !response.status().is_success() {
            bail!(
                "W&B signed upload rejected (HTTP {})",
                response.status().as_u16()
            );
        }
        response
            .headers()
            .get(ETAG)
            .map(|value| {
                value
                    .to_str()
                    .map(str::to_owned)
                    .context("W&B signed upload ETag invalid")
            })
            .transpose()
    }

    /// SDK-shaped multipart upload (wandb core `multipart.go`/`saver.go`):
    /// each part PUT carries Content-MD5 (base64 of the raw part MD5) and the
    /// file-level Content-Type only; the verbatim per-part ETags then complete
    /// the upload through `CompleteMultipartUploadArtifact`. The SDK has no
    /// abort call: a failed upload is simply never completed.
    fn upload_multipart(
        &self,
        node: &Value,
        stat: &FileStat,
        parts: &[PartSpec],
        anchor: Option<&File>,
    ) -> Result<()> {
        let anchor = anchor.context("W&B artifact upload lost its directory anchor")?;
        let multipart = &node["uploadMultipartUrls"];
        let upload_id = required_str(multipart, "uploadID", "CreateArtifactFiles")?;
        let offered = multipart["uploadUrlParts"]
            .as_array()
            .context("W&B CreateArtifactFiles missing multipart URLs")?;
        if offered.len() != parts.len() {
            bail!("W&B CreateArtifactFiles returned wrong multipart part count");
        }
        let mut urls = BTreeMap::new();
        for part in offered {
            let number = part["partNumber"]
                .as_u64()
                .filter(|number| *number >= 1)
                .context("W&B CreateArtifactFiles returned invalid part number")?;
            let url = required_str(part, "uploadUrl", "CreateArtifactFiles")?;
            if urls.insert(number, url).is_some() {
                bail!("W&B CreateArtifactFiles returned duplicate part number");
            }
        }
        let mut completed = Vec::with_capacity(parts.len());
        for spec in parts {
            let url = urls
                .get(&spec.number)
                .context("W&B CreateArtifactFiles omitted a part URL")?;
            // Every part re-walks the anchor and re-verifies the stat: a file
            // replaced mid-upload fails closed instead of mixing bytes.
            let mut file = reopen_verified(anchor, stat)?;
            file.seek(SeekFrom::Start(spec.offset))
                .context("W&B artifact file seek failed")?;
            let loopback = is_loopback_ip(&safe_signed_url(url)?);
            let headers = part_headers(&node["uploadHeaders"], loopback, &spec.raw_md5)?;
            let body = reqwest::blocking::Body::sized(file.take(spec.len), spec.len);
            let etag = self
                .put(url, headers, body, spec.len)?
                .context("W&B multipart part response missing ETag")?;
            completed.push(json!({"partNumber":spec.number,"hexMD5":etag}));
        }
        self.graphql(
            "CompleteMultipartUploadArtifact",
            COMPLETE_MULTIPART,
            json!({
                "completeMultipartAction":"Complete","completedParts":completed,
                "artifactID":required_str(&node["artifact"], "id", "CreateArtifactFiles")?,
                "storagePath":required_str(node, "storagePath", "CreateArtifactFiles")?,
                "uploadID":upload_id
            }),
        )?;
        Ok(())
    }

    fn run_files(&self, identity: &RunIdentity, files: Vec<UploadFile>) -> Result<()> {
        let RunIdentity {
            entity,
            project,
            run,
            storage_id,
        } = identity;
        let names: Vec<_> = files.iter().map(|f| f.name.as_str()).collect();
        let response = self.graphql(
            "CreateRunFiles",
            RUN_FILES,
            json!({"entity":entity,"project":project,"run":run,"files":names}),
        )?;
        let payload = &response["createRunFiles"];
        if required_str(payload, "runID", "CreateRunFiles")? != *storage_id {
            bail!("W&B CreateRunFiles returned unexpected run identity");
        }
        let listed = payload["files"]
            .as_array()
            .context("W&B CreateRunFiles missing files")?;
        if listed.len() != files.len() {
            bail!("W&B CreateRunFiles returned wrong file count");
        }
        let mut returned = BTreeMap::new();
        for item in listed {
            let name = required_str(item, "name", "CreateRunFiles")?;
            if returned.insert(name, item).is_some() {
                bail!("W&B CreateRunFiles returned duplicate file name");
            }
        }
        for expected in files {
            let item = returned
                .get(&expected.name)
                .context("W&B CreateRunFiles returned unexpected file name")?;
            let signed = match item.get("uploadUrl") {
                // An explicit null means the server already holds the bytes.
                Some(Value::Null) => continue,
                Some(Value::String(url)) if !url.is_empty() => url,
                None => bail!("W&B CreateRunFiles reply omitted the upload URL"),
                _ => bail!("W&B CreateRunFiles returned invalid upload URL"),
            };
            let UploadFile { name, body, .. } = expected;
            let (body, len) = body.into_request(None)?;
            let loopback = is_loopback_ip(&safe_signed_url(signed)?);
            let headers = upload_headers(&payload["uploadHeaders"], loopback)?;
            self.put(signed, headers, body, len)?;
            self.stream(entity, project, run, json!({"uploaded":[name]}))?;
        }
        Ok(())
    }

    fn upload_artifact(
        &self,
        identity: &RunIdentity,
        name: &str,
        kind: &str,
        mut files: Vec<UploadFile>,
        anchor: Option<&File>,
    ) -> Result<ArtifactRefs> {
        let RunIdentity {
            entity,
            project,
            run,
            ..
        } = identity;
        // The manifest digest is computed over name-sorted files.
        files.sort_by(|a, b| a.name.cmp(&b.name));
        let digest = manifest_digest_hex(
            files
                .iter()
                .map(|file| (file.name.as_str(), file.digest.as_str())),
        );
        let refs = ArtifactRefs {
            client_id: generate_client_id(),
            sequence_client_id: generate_client_id(),
        };
        let response = self.graphql("CreateArtifact", CREATE_ARTIFACT, json!({"input":{
            "entityName":entity,"projectName":project,"runName":run,
            "artifactTypeName":kind,"artifactCollectionName":name,
            "digest":digest,"digestAlgorithm":"MANIFEST_MD5",
            "enableDigestDeduplication":true,"aliases":[{"artifactCollectionName":name,"alias":"latest"}],
            "clientID":&refs.client_id,"sequenceClientID":&refs.sequence_client_id
        }}))?;
        let art = &response["createArtifact"]["artifact"];
        let id = required_str(art, "id", "CreateArtifact")?;
        match required_str(art, "state", "CreateArtifact")?.as_str() {
            "COMMITTED" => return Ok(refs),
            "PENDING" | "DELETED" => (),
            _ => bail!("W&B CreateArtifact returned unsupported state"),
        }
        let base_id = art["artifactSequence"]["latestArtifact"]["id"].as_str();
        let pending = self.create_manifest(identity, &id, base_id, "", false)?;
        let pending_id = required_str(&pending, "id", "CreateArtifactManifest")?;
        let mut contents = BTreeMap::new();
        let mut remaining = files.into_iter();
        loop {
            let batch: Vec<UploadFile> = remaining.by_ref().take(ARTIFACT_FILES_BATCH).collect();
            if batch.is_empty() {
                break;
            }
            let specs: Vec<_> = batch
                .iter()
                .map(|file| {
                    json!({
                        "artifactID":id,"artifactManifestID":pending_id,"name":file.name,
                        "md5":file.digest,
                        "uploadPartsInput":file.parts.iter().map(|part| json!({
                            "partNumber":part.number,"hexMD5":part.hex_md5
                        })).collect::<Vec<_>>()
                    })
                })
                .collect();
            let response = self.graphql(
                "CreateArtifactFiles",
                CREATE_FILES,
                json!({"input":{
                    "artifactFiles":specs,"storageLayout":"V2"
                }}),
            )?;
            let edges = response["createArtifactFiles"]["files"]["edges"]
                .as_array()
                .context("W&B CreateArtifactFiles missing edges")?;
            if edges.len() != batch.len() {
                bail!("W&B CreateArtifactFiles returned wrong file count");
            }
            let mut returned = BTreeMap::new();
            for edge in edges {
                let node = &edge["node"];
                let name = required_str(node, "displayName", "CreateArtifactFiles")?;
                if returned.insert(name, node).is_some() {
                    bail!("W&B CreateArtifactFiles returned duplicate file name");
                }
            }
            if batch.iter().any(|file| !returned.contains_key(&file.name)) {
                bail!("W&B CreateArtifactFiles returned unexpected file name");
            }
            for file in batch {
                let node = returned
                    .get(&file.name)
                    .context("W&B CreateArtifactFiles returned unexpected file name")?;
                let birth = required_str(&node["artifact"], "id", "CreateArtifactFiles")?;
                let UploadFile {
                    name,
                    body,
                    digest,
                    parts,
                } = file;
                let size = match &body {
                    UploadBody::Bytes(bytes) => bytes.len() as u64,
                    UploadBody::File(stat) => stat.len,
                };
                match node.get("uploadUrl") {
                    Some(Value::String(signed)) if !signed.is_empty() => {
                        if parts.is_empty() {
                            let loopback = is_loopback_ip(&safe_signed_url(signed)?);
                            let headers = upload_headers(&node["uploadHeaders"], loopback)?;
                            let (body, len) = body.into_request(anchor)?;
                            self.put(signed, headers, body, len)?;
                        } else {
                            let UploadBody::File(stat) = body else {
                                bail!("W&B generated payload cannot use multipart upload");
                            };
                            self.upload_multipart(node, &stat, &parts, anchor)?;
                        }
                    }
                    // An explicit null means the server already holds the bytes.
                    Some(Value::Null) => {}
                    None => bail!("W&B CreateArtifactFiles reply omitted the upload URL"),
                    _ => bail!("W&B CreateArtifactFiles returned invalid upload URL"),
                }
                contents.insert(
                    name,
                    json!({"digest":digest,"size":size,"birthArtifactID":birth}),
                );
            }
        }
        let manifest_bytes = serde_json::to_vec(&json!({
            "version":1,"storagePolicy":"wandb-storage-policy-v1",
            "storagePolicyConfig":{"storageLayout":"V2"},"contents":contents
        }))
        .context("W&B manifest serialization failed")?;
        if manifest_bytes.len() as u64 > MAX_GENERATED {
            bail!("W&B manifest exceeds generated payload limit");
        }
        let manifest_digest =
            base64::engine::general_purpose::STANDARD.encode(Md5::digest(&manifest_bytes));
        let completed = self.create_manifest(identity, &id, base_id, &manifest_digest, true)?;
        let signed = required_str(&completed["file"], "uploadUrl", "CreateArtifactManifest")?;
        let loopback = is_loopback_ip(&safe_signed_url(&signed)?);
        let headers = upload_headers(&completed["file"]["uploadHeaders"], loopback)?;
        let manifest_len = manifest_bytes.len() as u64;
        self.put(&signed, headers, manifest_bytes.into(), manifest_len)?;
        let committed = self.graphql("CommitArtifact", COMMIT, json!({"artifactID":id}))?;
        if required_str(
            &committed["commitArtifact"]["artifact"],
            "id",
            "CommitArtifact",
        )? != id
        {
            bail!("W&B CommitArtifact returned unexpected identity");
        }
        Ok(refs)
    }

    fn create_manifest(
        &self,
        identity: &RunIdentity,
        id: &str,
        base_id: Option<&str>,
        digest: &str,
        upload: bool,
    ) -> Result<Value> {
        let RunIdentity {
            entity,
            project,
            run,
            ..
        } = identity;
        let response = self.graphql(
            "CreateArtifactManifest",
            CREATE_MANIFEST,
            json!({
                "artifactID":id,"baseArtifactID":base_id,"name":"wandb_manifest.json",
                "digest":digest,"entityName":entity,"projectName":project,"runName":run,
                "manifestType":"FULL","includeUpload":upload
            }),
        )?;
        let result = &response["createArtifactManifest"]["artifactManifest"];
        required_str(result, "id", "CreateArtifactManifest")?;
        required_str(&result["file"], "id", "CreateArtifactManifest")?;
        Ok(result.clone())
    }
}

fn required_str(value: &Value, field: &str, stage: &str) -> Result<String> {
    value
        .get(field)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .with_context(|| format!("W&B {stage} missing {field}"))
}

// Redacted transport-failure class: URLs, headers, and bodies are never logged.
fn send_failure_class(error: &reqwest::Error) -> &'static str {
    if error.is_timeout() {
        "timeout"
    } else if error.is_connect() {
        "connect/TLS"
    } else if error.is_request() {
        "request"
    } else if error.is_decode() {
        "decode"
    } else {
        "transport"
    }
}

fn read_response(response: reqwest::blocking::Response, stage: &str) -> Result<Value> {
    let status = response.status();
    if !status.is_success() {
        bail!("W&B {stage} rejected (HTTP {})", status.as_u16());
    }
    if response.content_length().is_some_and(|n| n > MAX_RESPONSE) {
        bail!("W&B {stage} response too large");
    }
    let mut bytes = Vec::new();
    response
        .take(MAX_RESPONSE + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| anyhow::anyhow!("W&B {stage} response read failed ({})", error.kind()))?;
    if bytes.len() as u64 > MAX_RESPONSE {
        bail!("W&B {stage} response too large");
    }
    serde_json::from_slice(&bytes).with_context(|| format!("W&B {stage} invalid JSON response"))
}

fn is_loopback_ip(url: &Url) -> bool {
    match url.host() {
        Some(url::Host::Ipv4(address)) => address.is_loopback(),
        Some(url::Host::Ipv6(address)) => address.is_loopback(),
        _ => false,
    }
}

fn safe_api_base(value: &str) -> Result<Url> {
    check_url(value, true)
}

fn safe_signed_url(value: &str) -> Result<Url> {
    check_url(value, false)
}

fn check_url(value: &str, is_api_base: bool) -> Result<Url> {
    let url = Url::parse(value).map_err(|_| anyhow::anyhow!("W&B URL invalid"))?;
    let is_loopback = is_loopback_ip(&url);
    if !(url.scheme() == "https" || (url.scheme() == "http" && is_loopback))
        || url.host_str().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.fragment().is_some()
        || (is_api_base && (url.query().is_some() || !url.path().ends_with('/')))
    {
        bail!("W&B URL rejected by transport policy");
    }
    Ok(url)
}

fn upload_headers(value: &Value, is_loopback: bool) -> Result<HeaderMap> {
    let mut result = HeaderMap::new();
    if value.is_null() {
        return Ok(result);
    }
    let list = value.as_array().context("W&B upload headers invalid")?;
    for line in list {
        let line = line.as_str().context("W&B upload header invalid")?;
        let (key, val) = line.split_once(':').context("W&B upload header invalid")?;
        let name =
            HeaderName::from_bytes(key.trim().as_bytes()).context("W&B upload header invalid")?;
        // x-mock-wandb-upload is the mock server's routing-assertion header; it is
        // honored only when the signed URL already targets a numeric loopback address.
        let allowed = matches!(
            name.as_str(),
            "content-type" | "content-md5" | "content-disposition" | "cache-control"
        ) || name.as_str().starts_with("x-amz-")
            || name.as_str().starts_with("x-goog-")
            || name.as_str().starts_with("x-ms-")
            || (is_loopback && name.as_str() == "x-mock-wandb-upload");
        if !allowed {
            bail!("W&B upload header prohibited");
        }
        let header = HeaderValue::from_str(val.trim()).context("W&B upload header invalid")?;
        result.insert(name, header);
    }
    Ok(result)
}

/// Part PUT headers follow the SDK: Content-MD5 (from our own computed part
/// hash) plus the file-level Content-Type; no other file-level headers are
/// forwarded to part URLs. The loopback-only mock routing header is the test
/// affordance exception, mirroring `upload_headers`.
fn part_headers(value: &Value, is_loopback: bool, raw_md5: &[u8; 16]) -> Result<HeaderMap> {
    let mut result = HeaderMap::new();
    result.insert(
        CONTENT_MD5,
        HeaderValue::from_str(&base64::engine::general_purpose::STANDARD.encode(raw_md5))
            .context("W&B part Content-MD5 invalid")?,
    );
    if value.is_null() {
        return Ok(result);
    }
    let list = value.as_array().context("W&B upload headers invalid")?;
    for line in list {
        let line = line.as_str().context("W&B upload header invalid")?;
        let (key, val) = line.split_once(':').context("W&B upload header invalid")?;
        let name =
            HeaderName::from_bytes(key.trim().as_bytes()).context("W&B upload header invalid")?;
        let forward = name.as_str() == "content-type"
            || (is_loopback && name.as_str() == "x-mock-wandb-upload");
        if !forward {
            continue;
        }
        let header = HeaderValue::from_str(val.trim()).context("W&B upload header invalid")?;
        result.insert(name, header);
    }
    Ok(result)
}

/// Floor-throughput PUT timeout: at least `TIMEOUT`, scaled so a body of
/// `len` bytes may trickle at `MIN_UPLOAD_RATE`, capped at one hour.
fn put_timeout(len: u64) -> Duration {
    TIMEOUT
        .max(Duration::from_secs(len / MIN_UPLOAD_RATE))
        .min(Duration::from_secs(MAX_PUT_TIMEOUT_SECS))
}

/// SDK `getChunkSize`: the configured part size unless the file would exceed
/// the part ceiling, then the smallest 4096-multiple that fits `MAX_PARTS`.
fn part_size_for(len: u64, part_size: u64) -> u64 {
    if len < part_size * MAX_PARTS {
        part_size
    } else {
        len.div_ceil(MAX_PARTS).div_ceil(4096) * 4096
    }
}

// A path segment decodes `+` as a literal plus, so form serialization is the
// wrong encoder here; the SDK's requests-based client percent-encodes spaces
// as `%20`. `/` and `%` are encoded so one segment cannot split the path.
const PATH_SEGMENT: &AsciiSet = &CONTROLS
    .add(b' ')
    .add(b'"')
    .add(b'#')
    .add(b'%')
    .add(b'/')
    .add(b'<')
    .add(b'>')
    .add(b'?')
    .add(b'`')
    .add(b'{')
    .add(b'}');

fn encode_segment(value: &str) -> String {
    utf8_percent_encode(value, PATH_SEGMENT).to_string()
}

/// Collect eligible artifact files and the no-follow directory anchor they
/// were read under. The anchor stays open until the last upload so every
/// re-open walks from a directory the traversal already verified.
#[cfg(unix)]
fn collect_files(
    root: &Path,
    multipart_threshold: u64,
    part_size: u64,
) -> Result<(File, Vec<UploadFile>)> {
    let directory = open_root_no_symlinks(root)?;
    let mut files = Vec::new();
    let mut scanned = 0;
    visit(
        &directory,
        Path::new(""),
        0,
        multipart_threshold,
        part_size,
        &mut scanned,
        &mut files,
    )?;
    Ok((directory, files))
}

#[cfg(unix)]
fn open_root_no_symlinks(root: &Path) -> Result<File> {
    let absolute = if root.is_absolute() {
        root.to_path_buf()
    } else {
        std::env::current_dir()
            .context("W&B current directory unavailable")?
            .join(root)
    };
    // Resolve platform-symlinked ancestors (macOS /tmp -> /private/tmp) before
    // the walk; each resolved component is still opened with O_NOFOLLOW below.
    let absolute =
        std::fs::canonicalize(&absolute).context("W&B artifact directory unavailable")?;
    let mut directory = File::open("/").context("W&B artifact root unavailable")?;
    for component in absolute.components() {
        match component {
            Component::RootDir | Component::CurDir => continue,
            Component::Normal(name) => {
                let next = open_child(&directory, name)?;
                if !next
                    .metadata()
                    .context("W&B artifact directory metadata unavailable")?
                    .is_dir()
                {
                    bail!("W&B artifact directory unsafe");
                }
                directory = next;
            }
            Component::ParentDir | Component::Prefix(_) => bail!("W&B artifact root path unsafe"),
        }
    }
    Ok(directory)
}

#[cfg(unix)]
fn open_child(directory: &File, name: &OsStr) -> Result<File> {
    let name = CString::new(name.as_bytes()).context("W&B artifact filename invalid")?;
    let flags =
        libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_NOCTTY;
    // The directory handle, not a pathname, anchors every traversal step.
    let fd = unsafe { libc::openat(directory.as_raw_fd(), name.as_ptr(), flags) };
    if fd < 0 {
        if std::io::Error::last_os_error().raw_os_error() == Some(libc::ELOOP) {
            bail!("W&B artifact symlink rejected");
        }
        bail!("W&B artifact file unsafe or unavailable");
    }
    Ok(unsafe { File::from_raw_fd(fd) })
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn errno_slot() -> *mut libc::c_int {
    unsafe { libc::__errno_location() }
}

#[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd"))]
fn errno_slot() -> *mut libc::c_int {
    unsafe { libc::__error() }
}

#[cfg(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd"
))]
fn directory_names(directory: &File) -> Result<Vec<OsString>> {
    struct DirHandle(*mut libc::DIR);
    impl Drop for DirHandle {
        fn drop(&mut self) {
            unsafe { libc::closedir(self.0) };
        }
    }
    let fd = unsafe { libc::dup(directory.as_raw_fd()) };
    if fd < 0 {
        bail!("W&B artifact directory unavailable");
    }
    let raw = unsafe { libc::fdopendir(fd) };
    if raw.is_null() {
        unsafe { libc::close(fd) };
        bail!("W&B artifact directory unavailable");
    }
    let dir = DirHandle(raw);
    let mut names = Vec::new();
    loop {
        unsafe { *errno_slot() = 0 };
        let entry = unsafe { libc::readdir(dir.0) };
        if entry.is_null() {
            if unsafe { *errno_slot() } != 0 {
                bail!("W&B artifact directory read failed");
            }
            break;
        }
        let name = unsafe { CStr::from_ptr((*entry).d_name.as_ptr()) }.to_bytes();
        if name != b"." && name != b".." {
            names.push(OsString::from_vec(name.to_vec()));
            if names.len() > MAX_SCAN_ENTRIES {
                bail!("W&B artifact directory entry count exceeds limit");
            }
        }
    }
    names.sort();
    Ok(names)
}

#[cfg(all(
    unix,
    not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd"
    ))
))]
fn directory_names(_directory: &File) -> Result<Vec<OsString>> {
    bail!("W&B online artifact directory traversal unsupported on this Unix target")
}

#[cfg(unix)]
fn visit(
    directory: &File,
    relative: &Path,
    depth: usize,
    multipart_threshold: u64,
    part_size: u64,
    scanned: &mut usize,
    files: &mut Vec<UploadFile>,
) -> Result<()> {
    if depth > MAX_DEPTH {
        bail!("W&B artifact directory depth exceeds limit");
    }
    for name in directory_names(directory)? {
        *scanned += 1;
        if *scanned > MAX_SCAN_ENTRIES {
            bail!("W&B artifact directory entry count exceeds limit");
        }
        if relative.as_os_str().is_empty() && name == OsStr::new("wandb") {
            continue;
        }
        let path = relative.join(&name);
        // Advisory sink: a symlinked or unreadable entry is skipped rather than
        // failing the export; O_NOFOLLOW already refused to follow it.
        let child = match open_child(directory, &name) {
            Ok(child) => child,
            Err(error) => {
                debug!(path = %path.display(), error = %error, "skipping artifact entry");
                continue;
            }
        };
        let meta = child
            .metadata()
            .context("W&B artifact metadata unavailable")?;
        if meta.is_dir() {
            visit(
                &child,
                &path,
                depth + 1,
                multipart_threshold,
                part_size,
                scanned,
                files,
            )?;
        } else if meta.is_file() {
            let is_root = relative.as_os_str().is_empty();
            let Some(name) = path
                .to_str()
                .map(|name| name.replace(std::path::MAIN_SEPARATOR, "/"))
            else {
                debug!(path = %path.display(), "skipping non-UTF-8 artifact entry");
                continue;
            };
            if artifact_selected(is_root, &name) {
                if meta.len() > MAX_ARTIFACT_FILE {
                    bail!("W&B artifact file exceeds upload limit");
                }
                let stat = FileStat {
                    relative: path.clone(),
                    len: meta.len(),
                    inode: meta.ino(),
                    modified: (meta.mtime(), meta.mtime_nsec()),
                };
                let (digest, parts) =
                    digest_open_file(&child, stat.len, multipart_threshold, part_size)?;
                // Re-stat after the digest pass: fail closed on a mid-read change.
                verify_stat(&child, &stat)?;
                files.push(UploadFile {
                    name,
                    body: UploadBody::File(stat),
                    digest,
                    parts,
                });
                if files.len() > MAX_FILES {
                    bail!("W&B artifact file count exceeds limit");
                }
            }
        }
    }
    Ok(())
}

/// Whether a regular file joins the artifact bundle: image/HTML files at any
/// depth, plus root-level data files (JSON/CSV/TSV/JSONL/Parquet and
/// `*_timeslices.*`). Extensions compare case-insensitively; the root `wandb/`
/// state directory is refused by the caller before this predicate. The TSV
/// arm is the native `failures.tsv` lineage extension over the oracle's glob
/// list (the oracle's `_ARTIFACT_GLOBS` has no `*.tsv`).
pub(crate) fn artifact_selected(is_root: bool, name: &str) -> bool {
    let extension = std::path::Path::new(name)
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    matches!(extension.as_str(), "png" | "jpg" | "jpeg" | "svg" | "html")
        || (is_root
            && (matches!(
                extension.as_str(),
                "json" | "csv" | "tsv" | "jsonl" | "parquet"
            ) || name.contains("_timeslices.")))
}

/// One streaming pass computing the whole-file MD5 (base64) and, for files at
/// or above the multipart threshold, the SDK's per-part MD5s (hex and raw).
#[cfg(unix)]
fn digest_open_file(
    mut file: &File,
    len: u64,
    multipart_threshold: u64,
    part_size: u64,
) -> Result<(String, Vec<PartSpec>)> {
    let multipart = len >= multipart_threshold;
    let part_size = part_size_for(len, part_size);
    let mut whole = Md5::new();
    let mut part = Md5::new();
    let mut part_start = 0_u64;
    let mut parts = Vec::new();
    let mut buffer = vec![0_u8; 1024 * 1024];
    let mut fed = 0_u64;
    while fed < len {
        let want = (len - fed).min(buffer.len() as u64) as usize;
        file.read_exact(&mut buffer[..want])
            .context("W&B artifact file read failed")?;
        let mut slice = &buffer[..want];
        while !slice.is_empty() {
            let room = if multipart {
                (part_start + part_size - fed).min(slice.len() as u64) as usize
            } else {
                slice.len()
            };
            whole.update(&slice[..room]);
            if multipart {
                part.update(&slice[..room]);
            }
            fed += room as u64;
            slice = &slice[room..];
            if multipart && (fed == part_start + part_size || fed == len) {
                let digest = part.finalize_reset();
                let raw: [u8; 16] = digest.into();
                parts.push(PartSpec {
                    number: parts.len() as u64 + 1,
                    offset: part_start,
                    len: fed - part_start,
                    hex_md5: format!("{digest:x}"),
                    raw_md5: raw,
                });
                part_start = fed;
            }
        }
    }
    if parts.len() as u64 > MAX_PARTS {
        bail!("W&B artifact file exceeds multipart part limit");
    }
    let digest = base64::engine::general_purpose::STANDARD.encode(whole.finalize());
    Ok((digest, parts))
}

/// The digest pass and the upload re-open both fail closed when the file's
/// identity or content metadata moved under us. (A byte-for-byte in-place
/// rewrite that preserves inode, length, and nanosecond mtime remains
/// undetectable.)
#[cfg(unix)]
fn verify_stat(file: &File, stat: &FileStat) -> Result<()> {
    let meta = file
        .metadata()
        .context("W&B artifact metadata unavailable")?;
    if !meta.is_file()
        || meta.ino() != stat.inode
        || meta.len() != stat.len
        || meta.mtime() != stat.modified.0
        || meta.mtime_nsec() != stat.modified.1
    {
        bail!("W&B artifact file changed during export");
    }
    Ok(())
}

/// Re-open a collected artifact file by walking its relative path from the
/// collection anchor with O_NOFOLLOW at every component, then require the
/// post-digest stat to match exactly.
#[cfg(unix)]
fn reopen_verified(anchor: &File, stat: &FileStat) -> Result<File> {
    let mut components = stat.relative.iter();
    let Some(file_name) = components.next_back() else {
        bail!("W&B artifact file path invalid");
    };
    let mut current: Option<File> = None;
    for component in components {
        let parent = current.as_ref().unwrap_or(anchor);
        let next = open_child(parent, component)?;
        if !next
            .metadata()
            .context("W&B artifact directory metadata unavailable")?
            .is_dir()
        {
            bail!("W&B artifact directory unsafe");
        }
        current = Some(next);
    }
    let parent = current.as_ref().unwrap_or(anchor);
    let file = open_child(parent, file_name)?;
    verify_stat(&file, stat)?;
    Ok(file)
}
