// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Native LFS data routing and operator-host source preparation. HTTP authentication
//! uses independent exact-endpoint lookup, never Git-fetch or Hub credentials.

use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
    time::{Duration, Instant},
};

use crate::model::wire::import::{HarborDatasetSourceLimits, HarborImportError};
use crate::source::import::{AcquiredSource, HarborSource};
use aiperf_core::fsio::net::is_loopback_url;
use anyhow::Context as _;
use reqwest::{
    blocking::{Client, Response},
    header::{HeaderMap, HeaderName, HeaderValue},
    redirect::Policy,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use url::Url;

use crate::source::cache::CacheOptions;

const POINTER_BYTES: u64 = 1024;
const METADATA_BYTES: u64 = 1024 * 1024;

#[derive(Clone, Debug, Serialize)]
pub(crate) struct Pointer {
    pub(crate) oid: String,
    pub(crate) size: u64,
}

// Basic transport facts describe the stored object, not extension-smudged output.
pub(crate) fn pointer(bytes: &[u8]) -> Option<Pointer> {
    if bytes.is_empty() || bytes.len() as u64 >= POINTER_BYTES {
        return None;
    }
    let text = std::str::from_utf8(bytes).ok()?.trim();
    let mut lines = text.lines().filter(|line| !line.is_empty());
    let version = lines.next()?.strip_prefix("version ")?;
    if !matches!(
        version,
        "https://git-lfs.github.com/spec/v1"
            | "https://hawser.github.com/spec/v1"
            | "http://git-media.io/v/2"
    ) {
        return None;
    }
    let oid = lines.next()?.strip_prefix("oid sha256:")?;
    if oid.len() != 64
        || !oid
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return None;
    }
    let size = lines.next()?.strip_prefix("size ")?.parse::<i64>().ok()?;
    if size < 0 || lines.next().is_some() {
        return None;
    }
    Some(Pointer {
        oid: oid.to_owned(),
        size: size as u64,
    })
}

/// Extract only stored-object facts after the actual Git LFS decoder accepts the pointer.
/// The projection is private transport input, never authored filter input or source bytes.
pub(crate) fn validated_transport_pointer(bytes: &[u8]) -> anyhow::Result<Pointer> {
    let mut basic = Vec::new();
    for line in bytes.trim_ascii().split(|byte| *byte == b'\n') {
        if !line.starts_with(b"ext-") {
            basic.extend_from_slice(line);
            basic.push(b'\n');
        }
    }
    pointer(&basic).context("validated Git LFS pointer has no stored-object facts")
}

impl Pointer {
    pub(crate) fn transport_bytes(&self) -> Vec<u8> {
        format!(
            "version https://git-lfs.github.com/spec/v1\noid sha256:{}\nsize {}\n",
            self.oid, self.size
        )
        .into_bytes()
    }
}

/// Acquire a Git task with verified LFS content before links or identities are captured.
pub fn acquire(
    source: &HarborSource,
    url: &str,
    options: &CacheOptions,
    limits: HarborDatasetSourceLimits,
) -> anyhow::Result<AcquiredSource> {
    anyhow::ensure!(
        matches!(source, HarborSource::PinnedGit { .. }),
        "LFS acquisition requires a pinned Git source"
    );
    if options.offline {
        return crate::source::checkout::reopen(source, url, options, limits, None)?
            .ok_or_else(|| OfflineMiss.into());
    }
    let mut preparation_error = None;
    let acquired = crate::source::import::acquire_git_tree_with(source, |root, files| {
        crate::source::checkout::prepare(source, url, options, root, files).map_err(|error| {
            preparation_error = Some(error);
            HarborImportError::Unavailable("Git source preparation failed".into())
        })
    });
    if let Some(error) = preparation_error {
        return Err(error);
    }
    let acquired = acquired?;
    let (bytes, entries) = acquired.source_usage();
    anyhow::ensure!(
        bytes <= limits.bytes && entries <= limits.entries,
        "prepared source exceeds acquisition budget"
    );
    crate::source::checkout::retain(source, url, options, &acquired)?;
    Ok(acquired)
}

/// Reopens the exact locked representation before considering hydration. A raw
/// digest match never upgrades with cache warmth or downgrades a hydrated lock.
pub fn acquire_locked(
    source: &HarborSource,
    url: &str,
    options: &CacheOptions,
    limits: HarborDatasetSourceLimits,
    expected_source: &aiperf_core::digest::artifact_digest::ArtifactDigest,
) -> anyhow::Result<AcquiredSource> {
    use crate::source::import::SourceAcquirer as _;
    anyhow::ensure!(
        matches!(source, HarborSource::PinnedGit { .. }),
        "LFS acquisition requires a pinned Git source"
    );
    let raw = crate::source::import::NativeSourceAcquirer.acquire_artifact(source)?;
    if raw.source_digest() == *expected_source {
        let (bytes, entries) = raw.source_usage();
        anyhow::ensure!(
            bytes <= limits.bytes && entries <= limits.entries,
            "locked raw source exceeds acquisition budget"
        );
        return Ok(raw);
    }
    drop(raw);
    if let Some(prepared) =
        crate::source::checkout::reopen(source, url, options, limits, Some(expected_source))?
    {
        return Ok(prepared);
    }
    anyhow::ensure!(
        !options.offline,
        "--offline: exact prepared Git source is not cached"
    );
    let acquired = acquire(source, url, options, limits)?;
    anyhow::ensure!(
        acquired.source_digest() == *expected_source,
        "re-acquired Git LFS source differs from locked source"
    );
    Ok(acquired)
}

#[derive(Debug)]
struct Unavailable(&'static str);
impl std::fmt::Display for Unavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for Unavailable {}

pub(crate) fn unavailable(error: &anyhow::Error) -> bool {
    error.is::<Unavailable>()
}

pub(crate) fn admit_endpoint(url: &Url) -> anyhow::Result<()> {
    admit_url(url, is_loopback_url(url))?;
    anyhow::ensure!(url.query().is_none(), "LFS endpoint cannot contain a query");
    Ok(())
}
#[derive(Debug)]
struct OfflineMiss;
impl std::fmt::Display for OfflineMiss {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("--offline: verified Git LFS content is not cached")
    }
}
impl std::error::Error for OfflineMiss {}

pub(crate) fn uses_lfs(repository: &Path, revision: &str, offline: bool) -> anyhow::Result<bool> {
    let listing =
        crate::source::git_output_bounded(crate::source::registry_git(repository).args([
            "ls-tree",
            "-z",
            revision,
            "--",
            ".gitattributes",
        ]))?;
    anyhow::ensure!(
        listing.status.success(),
        "unable to inspect pinned Git LFS gate"
    );
    let Some(entry) = listing
        .stdout
        .split(|byte| *byte == 0)
        .find(|entry| !entry.is_empty())
    else {
        return Ok(false);
    };
    let header = entry
        .split(|byte| *byte == b'\t')
        .next()
        .unwrap_or_default();
    let fields = std::str::from_utf8(header)?
        .split_whitespace()
        .collect::<Vec<_>>();
    anyhow::ensure!(fields.len() == 3, "invalid pinned Git attributes entry");
    if !matches!(fields[0], "100644" | "100755") || fields[1] != "blob" {
        return Ok(false);
    }
    let output = crate::source::git_output_with_limit(
        crate::source::registry_git(repository).args(["cat-file", "blob", fields[2]]),
        METADATA_BYTES as usize,
    )?;
    if !output.status.success() && offline {
        return Err(OfflineMiss.into());
    }
    anyhow::ensure!(
        output.status.success(),
        "pinned root Git attributes blob unavailable"
    );
    // Harbor's read_text failure is a false gate, not lossy matching.
    Ok(std::str::from_utf8(&output.stdout).is_ok_and(|text| text.contains("filter=lfs")))
}

/// Populate private basic-pointer seeds with verified stored objects. Final source
/// accounting happens after Git's conversion/extension chain, not on encoded objects.
pub(crate) fn hydrate(
    root: &Path,
    files: &[&Path],
    url: &str,
    revision: &str,
    options: &CacheOptions,
    endpoint_override: Option<&Url>,
) -> anyhow::Result<()> {
    let mut pointers = BTreeMap::<String, Pointer>::new();
    let mut targets = Vec::new();
    for relative in files {
        let path = root.join(relative);
        let parsed = pointer(&crate::source::read_bounded_lock(&path, POINTER_BYTES)?)
            .context("invalid private Git LFS transport seed")?;
        if let Some(existing) = pointers.get(&parsed.oid) {
            anyhow::ensure!(
                existing.size == parsed.size,
                "conflicting Git LFS pointer sizes"
            );
        }
        targets.push((path, parsed.oid.clone()));
        pointers.insert(parsed.oid.clone(), parsed);
    }
    if pointers.is_empty() {
        return Ok(());
    }
    let cache = crate::source::cache::open_root(&options.root)?;
    let anchor = crate::source::pinned_dir::anchored_path(&cache)?;
    let namespace = format!("{:x}", Sha256::digest(url.as_bytes()));
    let cache_path = |oid: &str| anchor.join(format!("lfs-{namespace}-{oid}"));
    // One private spool retains verified bytes, not mutable cache pathnames or
    // one open descriptor per object. Repeated targets reuse the retained span.
    let mut objects = tempfile::tempfile()?;
    objects.set_permissions(fs::Permissions::from_mode(0o600))?;
    let mut offsets = BTreeMap::new();
    let mut missing = Vec::new();
    for pointer in pointers.values() {
        match read_object(&cache_path(&pointer.oid), pointer, &mut objects) {
            Ok(offset) => {
                tracing::debug!(
                    oid = %pointer.oid,
                    bytes = pointer.size,
                    "git LFS object cache hit"
                );
                offsets.insert(pointer.oid.clone(), offset);
            }
            Err(error) if is_missing(&error) => {
                tracing::debug!(
                    oid = %pointer.oid,
                    bytes = pointer.size,
                    "git LFS object cache miss"
                );
                missing.push(pointer.clone());
            }
            Err(error) => return Err(error.context("Git LFS cache verification failed")),
        }
    }
    if options.offline && !missing.is_empty() {
        return Err(OfflineMiss.into());
    }
    if !missing.is_empty() {
        let missing_total = missing.len();
        let missing_bytes = missing
            .iter()
            .fold(0_u64, |total, pointer| total.saturating_add(pointer.size));
        // Downloads can stall; the aggregate start is visible at info and each
        // object reports at debug below.
        tracing::info!(
            objects = missing_total,
            bytes = missing_bytes,
            "hydrating git LFS objects"
        );
        let endpoint = match endpoint_override {
            Some(endpoint) => {
                admit_endpoint(endpoint)?;
                endpoint.clone()
            }
            None => endpoint(url)?,
        };
        let client = Client::builder()
            .redirect(Policy::none())
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(120))
            .build()
            .map_err(|_| anyhow::anyhow!("Git LFS HTTP client setup failed"))?;
        let loopback = Client::builder()
            .no_proxy()
            .redirect(Policy::none())
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(120))
            .build()
            .map_err(|_| anyhow::anyhow!("Git LFS loopback client setup failed"))?;
        let http = Http {
            client,
            loopback,
            development: is_loopback_url(&endpoint),
            reference: revision.to_owned(),
            deadline: Instant::now() + Duration::from_secs(600),
        };
        let mut hydrated = 0_usize;
        for batch in missing.chunks(100) {
            let actions = http.batch(&endpoint, batch)?;
            for pointer in batch {
                let action = actions
                    .get(&pointer.oid)
                    .context("Git LFS batch omitted requested object")?;
                let started = Instant::now();
                let response = http.get(action)?;
                let mut staged = tempfile::NamedTempFile::new_in(&anchor)?;
                let offset = objects.stream_position()?;
                let mut limited = response.take(pointer.size.saturating_add(1));
                let mut hash = Sha256::new();
                let mut count = 0_u64;
                let mut buffer = [0_u8; 65536];
                loop {
                    let n = limited.read(&mut buffer).map_err(|_| {
                        anyhow::Error::new(Unavailable("Git LFS object read failed"))
                    })?;
                    if n == 0 {
                        break;
                    }
                    count += n as u64;
                    anyhow::ensure!(
                        count <= pointer.size,
                        "Git LFS object exceeds declared size"
                    );
                    staged.write_all(&buffer[..n])?;
                    objects.write_all(&buffer[..n])?;
                    hash.update(&buffer[..n]);
                }
                anyhow::ensure!(
                    count == pointer.size && format!("{:x}", hash.finalize()) == pointer.oid,
                    "Git LFS object size/SHA-256 mismatch"
                );
                staged.as_file().sync_all()?;
                let offset = match staged.persist_noclobber(cache_path(&pointer.oid)) {
                    Ok(_) => offset,
                    Err(error) => {
                        // A concurrent publisher's inode must pass the same checks;
                        // downloaded bytes cannot conceal a poisoned cache winner.
                        read_object(&cache_path(&pointer.oid), pointer, &mut objects)
                            .context(error.error)?
                    }
                };
                offsets.insert(pointer.oid.clone(), offset);
                cache.sync_all()?;
                hydrated += 1;
                tracing::debug!(
                    oid = %pointer.oid,
                    bytes = pointer.size,
                    elapsed_ms = started.elapsed().as_millis(),
                    "hydrated git LFS object"
                );
                if hydrated.is_multiple_of(25) || hydrated == missing_total {
                    tracing::info!(
                        completed = hydrated,
                        total = missing_total,
                        "git LFS object hydration progress"
                    );
                }
            }
        }
    }
    for (path, oid) in targets {
        let offset = offsets
            .get(&oid)
            .context("verified Git LFS object missing")?;
        objects.seek(SeekFrom::Start(*offset))?;
        let mut output = fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
            .open(path)?;
        let copied = std::io::copy(
            &mut Read::by_ref(&mut objects).take(pointers[&oid].size),
            &mut output,
        )?;
        anyhow::ensure!(
            copied == pointers[&oid].size,
            "retained Git LFS object changed size"
        );
    }
    Ok(())
}

fn is_missing(error: &anyhow::Error) -> bool {
    error
        .downcast_ref::<std::io::Error>()
        .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound)
}

fn read_object(path: &Path, pointer: &Pointer, objects: &mut File) -> anyhow::Result<u64> {
    if pointer.size == 0 {
        anyhow::ensure!(
            pointer.oid == format!("{:x}", Sha256::digest([])),
            "Git LFS empty object SHA-256 mismatch"
        );
        return Ok(objects.stream_position()?);
    }
    let mut input = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
        .open(path)?;
    let measured = input.metadata()?;
    anyhow::ensure!(
        measured.is_file() && measured.len() == pointer.size,
        "Git LFS cached object is not a regular file of the declared size"
    );
    retain_object(&mut input, pointer, objects)
}

fn retain_object(input: &mut File, pointer: &Pointer, objects: &mut File) -> anyhow::Result<u64> {
    let offset = objects.stream_position()?;
    let mut remaining = pointer.size;
    let mut hash = Sha256::new();
    let mut buffer = [0_u8; 65536];
    while remaining > 0 {
        let capacity = remaining.min(buffer.len() as u64) as usize;
        let n = input.read(&mut buffer[..capacity])?;
        anyhow::ensure!(n != 0, "Git LFS cached object shrank during capture");
        objects.write_all(&buffer[..n])?;
        hash.update(&buffer[..n]);
        remaining -= n as u64;
    }
    anyhow::ensure!(
        input.read(&mut [0; 1])? == 0 && input.metadata()?.len() == pointer.size,
        "Git LFS cached object grew or changed size during capture"
    );
    anyhow::ensure!(
        format!("{:x}", hash.finalize()) == pointer.oid,
        "Git LFS cached object SHA-256 mismatch"
    );
    Ok(offset)
}

fn admit_url(url: &Url, development: bool) -> anyhow::Result<()> {
    anyhow::ensure!(
        url.scheme() == "https" || development && url.scheme() == "http" && is_loopback_url(url),
        "Git LFS URL requires HTTPS (loopback HTTP only for explicit development sources)"
    );
    anyhow::ensure!(
        url.host().is_some()
            && url.username().is_empty()
            && url.password().is_none()
            && url.fragment().is_none(),
        "Git LFS URL contains invalid authority"
    );
    Ok(())
}

fn endpoint(source: &str) -> anyhow::Result<Url> {
    let mut url = Url::parse(source).map_err(|_| anyhow::anyhow!("invalid Git LFS source URL"))?;
    admit_url(&url, is_loopback_url(&url))?;
    anyhow::ensure!(
        url.query().is_none(),
        "Git LFS source URL cannot contain a query"
    );
    let path = url.path().trim_end_matches('/');
    let path = if path.ends_with(".git") {
        format!("{path}/info/lfs")
    } else {
        format!("{path}.git/info/lfs")
    };
    url.set_path(&path);
    Ok(url)
}

#[derive(Deserialize)]
struct Batch {
    objects: Vec<Object>,
    transfer: Option<String>,
    hash_algo: Option<String>,
}
#[derive(Deserialize)]
struct Object {
    oid: String,
    size: Option<u64>,
    actions: Option<Actions>,
    error: Option<serde_json::Value>,
}
#[derive(Deserialize)]
struct Actions {
    download: Option<Action>,
}
#[derive(Deserialize)]
struct Action {
    href: String,
    #[serde(default)]
    header: BTreeMap<String, String>,
}

struct Http {
    client: Client,
    loopback: Client,
    development: bool,
    reference: String,
    deadline: Instant,
}
impl Http {
    fn remaining(&self) -> anyhow::Result<Duration> {
        let remaining = self.deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(Unavailable("Git LFS acquisition deadline exceeded").into());
        }
        Ok(remaining.min(Duration::from_secs(120)))
    }

    fn client(&self, url: &Url) -> &Client {
        if is_loopback_url(url) {
            &self.loopback
        } else {
            &self.client
        }
    }

    fn batch(
        &self,
        endpoint: &Url,
        pointers: &[Pointer],
    ) -> anyhow::Result<BTreeMap<String, Action>> {
        let mut url = endpoint.clone();
        url.set_path(&format!("{}/objects/batch", endpoint.path()));
        let body = serde_json::json!({"operation":"download", "transfers":["basic"], "hash_algo":"sha256", "ref":{"name":self.reference}, "objects":pointers});
        let request = || -> anyhow::Result<_> {
            Ok(self
                .client(&url)
                .post(url.clone())
                .timeout(self.remaining()?)
                .header("Accept", "application/vnd.git-lfs+json")
                .header("Content-Type", "application/vnd.git-lfs+json")
                .json(&body))
        };
        let mut response = request()?
            .send()
            .map_err(|_| anyhow::Error::new(Unavailable("Git LFS batch request failed")))?;
        if response.status() == reqwest::StatusCode::UNAUTHORIZED {
            let credentials =
                crate::source::git_auth::endpoint_credentials(url.as_str(), self.deadline)?;
            response = request()?
                .basic_auth(credentials.username, Some(credentials.password))
                .send()
                .map_err(|_| {
                    anyhow::Error::new(Unavailable("Git LFS endpoint authentication failed"))
                })?;
        }
        if !response.status().is_success() && !response.status().is_redirection() {
            return Err(Unavailable("Git LFS batch HTTP request refused").into());
        }
        anyhow::ensure!(
            !response.status().is_redirection(),
            "Git LFS batch authority redirect refused"
        );
        let mut bytes = Vec::new();
        response
            .take(METADATA_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| anyhow::Error::new(Unavailable("Git LFS batch read failed")))?;
        anyhow::ensure!(
            bytes.len() as u64 <= METADATA_BYTES,
            "Git LFS batch response exceeds metadata bound"
        );
        let batch: Batch = serde_json::from_slice(&bytes)
            .map_err(|_| anyhow::anyhow!("invalid Git LFS batch response"))?;
        anyhow::ensure!(
            batch
                .transfer
                .as_deref()
                .is_none_or(|transfer| transfer.is_empty() || transfer == "basic")
                && batch
                    .hash_algo
                    .as_deref()
                    .is_none_or(|hash| hash.is_empty() || hash == "sha256"),
            "unsupported Git LFS transfer/hash algorithm"
        );
        let mut actions = BTreeMap::new();
        let mut seen = BTreeSet::new();
        for object in batch.objects {
            let expected = pointers
                .iter()
                .find(|pointer| pointer.oid == object.oid)
                .context("Git LFS batch returned unrequested object")?;
            anyhow::ensure!(
                seen.insert(object.oid.clone()),
                "Git LFS batch returned duplicate object"
            );
            if object.error.is_some() {
                return Err(Unavailable("Git LFS object is unavailable").into());
            }
            anyhow::ensure!(
                object.size == Some(expected.size),
                "Git LFS batch object size mismatch"
            );
            let action = object
                .actions
                .and_then(|actions| actions.download)
                .context("Git LFS download action missing")?;
            actions.insert(object.oid, action);
        }
        anyhow::ensure!(
            actions.len() == pointers.len(),
            "Git LFS batch membership mismatch"
        );
        Ok(actions)
    }

    fn get(&self, action: &Action) -> anyhow::Result<Response> {
        let mut url =
            Url::parse(&action.href).map_err(|_| anyhow::anyhow!("invalid Git LFS object URL"))?;
        let mut headers = HeaderMap::new();
        for (name, value) in &action.header {
            let name = HeaderName::from_bytes(name.as_bytes())
                .map_err(|_| anyhow::anyhow!("invalid Git LFS object header"))?;
            anyhow::ensure!(
                !matches!(
                    name.as_str(),
                    "host"
                        | "content-length"
                        | "transfer-encoding"
                        | "connection"
                        | "proxy-authorization"
                ),
                "unsafe Git LFS object header"
            );
            let mut value = HeaderValue::from_str(value)
                .map_err(|_| anyhow::anyhow!("invalid Git LFS object header"))?;
            value.set_sensitive(true);
            headers.insert(name, value);
        }
        for _ in 0..3 {
            admit_url(&url, self.development)?;
            let request = || -> anyhow::Result<_> {
                Ok(self
                    .client(&url)
                    .get(url.clone())
                    .timeout(self.remaining()?)
                    .headers(headers.clone()))
            };
            let mut response = request()?
                .send()
                .map_err(|_| anyhow::Error::new(Unavailable("Git LFS object request failed")))?;
            if response.status() == reqwest::StatusCode::UNAUTHORIZED
                && !headers.contains_key(reqwest::header::AUTHORIZATION)
            {
                let credentials =
                    crate::source::git_auth::endpoint_credentials(url.as_str(), self.deadline)?;
                response = request()?
                    .basic_auth(credentials.username, Some(credentials.password))
                    .send()
                    .map_err(|_| {
                        anyhow::Error::new(Unavailable(
                            "Git LFS object endpoint authentication failed",
                        ))
                    })?;
            }
            if response.status().is_redirection() {
                let location = response
                    .headers()
                    .get(reqwest::header::LOCATION)
                    .context("Git LFS redirect has no location")?
                    .to_str()
                    .map_err(|_| anyhow::anyhow!("invalid Git LFS redirect"))?;
                let next = url
                    .join(location)
                    .map_err(|_| anyhow::anyhow!("invalid Git LFS redirect URL"))?;
                if next.origin() != url.origin() {
                    headers.clear();
                }
                url = next;
            } else {
                if !response.status().is_success() {
                    return Err(Unavailable("Git LFS object HTTP request refused").into());
                }
                return Ok(response);
            }
        }
        anyhow::bail!("Git LFS redirect limit exceeded")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pointer_for(bytes: &[u8]) -> Pointer {
        Pointer {
            oid: format!("{:x}", Sha256::digest(bytes)),
            size: bytes.len() as u64,
        }
    }

    #[test]
    fn cached_snapshot_retains_verified_bytes_after_cache_mutation_and_replacement() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("object");
        let content = b"verified cached bytes";
        fs::write(&path, content).unwrap();
        let mut objects = tempfile::tempfile().unwrap();
        objects.write_all(b"prefix").unwrap();
        let offset = read_object(&path, &pointer_for(content), &mut objects).unwrap();
        assert_eq!(offset, 6);
        fs::write(&path, b"mutated cache content").unwrap();
        fs::remove_file(&path).unwrap();
        let replacement = root.path().join("replacement");
        fs::write(&replacement, b"unverified replacement").unwrap();
        std::os::unix::fs::symlink(&replacement, &path).unwrap();
        objects.seek(SeekFrom::Start(offset)).unwrap();
        let mut retained = [0_u8; 21];
        objects.read_exact(&mut retained).unwrap();
        assert_eq!(&retained, content);
        assert!(read_object(&path, &pointer_for(content), &mut objects).is_err());
    }

    #[test]
    fn cached_snapshot_refuses_nonregular_size_and_hash_mismatches() {
        let root = tempfile::tempdir().unwrap();
        let mut objects = tempfile::tempfile().unwrap();
        let pointer = pointer_for(b"expected");
        assert!(read_object(root.path(), &pointer, &mut objects).is_err());
        let path = root.path().join("object");
        for content in [b"short".as_slice(), b"wrong!!!".as_slice()] {
            fs::write(&path, content).unwrap();
            assert!(read_object(&path, &pointer, &mut objects).is_err());
        }
    }

    #[test]
    fn cached_retention_detects_growth_and_shrink_after_opened_measurement() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("object");
        let content = b"expected";
        let pointer = pointer_for(content);
        for length in [pointer.size - 1, pointer.size + 1] {
            fs::write(&path, content).unwrap();
            let mut input = File::open(&path).unwrap();
            assert_eq!(input.metadata().unwrap().len(), pointer.size);
            fs::OpenOptions::new()
                .write(true)
                .open(&path)
                .unwrap()
                .set_len(length)
                .unwrap();
            let mut objects = tempfile::tempfile().unwrap();
            let error = retain_object(&mut input, &pointer, &mut objects).unwrap_err();
            assert!(error.to_string().contains(if length < pointer.size {
                "shrank"
            } else {
                "grew"
            }));
        }
    }

    #[test]
    fn empty_cached_object_requires_the_empty_content_hash() {
        let root = tempfile::tempdir().unwrap();
        let missing = root.path().join("absent");
        let mut objects = tempfile::tempfile().unwrap();
        assert_eq!(
            read_object(&missing, &pointer_for(b""), &mut objects).unwrap(),
            0
        );
        assert!(
            read_object(
                &missing,
                &Pointer {
                    oid: "f".repeat(64),
                    size: 0
                },
                &mut objects
            )
            .is_err()
        );
    }
}
