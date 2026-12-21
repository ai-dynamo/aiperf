// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit digest-only publication with verified adoption and bounded upload chunks.

use std::io::{Read, Seek, SeekFrom};

use reqwest::{Method, Response, StatusCode, header::LOCATION};
use sha2::{Digest, Sha256};
use url::Url;

use crate::oci::{
    BlobRequest, RegistryClient, RegistryError, auth,
    client::{RegistryRequest, sha256},
    valid_digest, valid_repository,
};

const UPLOAD_CHUNK: usize = 1024 * 1024;

impl RegistryClient {
    /// Explicitly publish or adopt one exact blob. Local bytes are length/hash checked
    /// before network effects; existing and uploaded blobs are read back and verified.
    /// No tags, cross-repository mounts, redirects or ambient credentials are used.
    pub async fn publish_blob(
        &self,
        repository: &str,
        blob: BlobRequest<'_>,
        input: &mut (impl Read + Seek),
    ) -> Result<(), RegistryError> {
        if !valid_repository(repository)
            || !valid_digest(blob.digest)
            || blob.size == 0
            || blob.size > blob.maximum
            || blob.maximum > i64::MAX as u64
        {
            return Err(RegistryError::Request);
        }
        input
            .seek(SeekFrom::Start(0))
            .map_err(|_| RegistryError::Staging)?;
        let mut hash = Sha256::new();
        let mut received = 0_u64;
        let mut chunk = vec![0; UPLOAD_CHUNK];
        loop {
            let count = input.read(&mut chunk).map_err(|_| RegistryError::Staging)?;
            if count == 0 {
                break;
            }
            received = received
                .checked_add(count as u64)
                .ok_or(RegistryError::Integrity)?;
            if received > blob.size {
                return Err(RegistryError::Integrity);
            }
            hash.update(&chunk[..count]);
        }
        if received != blob.size || format!("sha256:{:x}", hash.finalize()) != blob.digest {
            return Err(RegistryError::Integrity);
        }
        match self
            .blob_to(
                repository,
                BlobRequest {
                    digest: blob.digest,
                    size: blob.size,
                    maximum: blob.maximum,
                },
                &mut std::io::sink(),
            )
            .await
        {
            Ok(()) => return Ok(()),
            Err(RegistryError::Http(404)) => {}
            Err(error) => return Err(error),
        }
        input
            .seek(SeekFrom::Start(0))
            .map_err(|_| RegistryError::Staging)?;
        let start = self
            .origin
            .join(&format!("/v2/{repository}/blobs/uploads/"))
            .map_err(|_| RegistryError::Request)?;
        let response = self
            .registry_request(
                repository,
                RegistryRequest {
                    url: start.clone(),
                    method: Method::POST,
                    media_type: "application/octet-stream",
                    body: Some(&[]),
                    push: true,
                },
            )
            .await?;
        require_status(&response, StatusCode::ACCEPTED)?;
        let mut location = self.upload_location(repository, &start, &response)?;
        let result = async {
            let mut remaining = blob.size;
            while remaining > 0 {
                let count = remaining.min(UPLOAD_CHUNK as u64) as usize;
                input
                    .read_exact(&mut chunk[..count])
                    .map_err(|_| RegistryError::Staging)?;
                let response = self
                    .registry_request(
                        repository,
                        RegistryRequest {
                            url: location.clone(),
                            method: Method::PATCH,
                            media_type: "application/octet-stream",
                            body: Some(&chunk[..count]),
                            push: true,
                        },
                    )
                    .await?;
                require_status(&response, StatusCode::ACCEPTED)?;
                location = self.upload_location(repository, &location, &response)?;
                remaining -= count as u64;
            }
            let retained = location
                .query_pairs()
                .filter(|(key, _)| key != "digest")
                .map(|(key, value)| (key.into_owned(), value.into_owned()))
                .collect::<Vec<_>>();
            let mut completion = location.clone();
            completion.set_query(None);
            completion
                .query_pairs_mut()
                .extend_pairs(retained)
                .append_pair("digest", blob.digest);
            let response = self
                .registry_request(
                    repository,
                    RegistryRequest {
                        url: completion,
                        method: Method::PUT,
                        media_type: "application/octet-stream",
                        body: Some(&[]),
                        push: true,
                    },
                )
                .await?;
            require_status(&response, StatusCode::CREATED)?;
            require_digest(&response, blob.digest)?;
            self.blob_to(repository, blob, &mut std::io::sink()).await
        }
        .await;
        if result.is_err() {
            // An incomplete session is not an accepted blob. Cleanup grants no delete
            // authority outside the exact same-origin repository upload namespace.
            let _ = self
                .registry_request(
                    repository,
                    RegistryRequest {
                        url: location,
                        method: Method::DELETE,
                        media_type: "application/octet-stream",
                        body: None,
                        push: true,
                    },
                )
                .await;
        }
        result
    }

    /// Explicitly publish or adopt exact manifest bytes by digest, then read them back.
    /// The caller owns artifact semantics and authorizes disclosure before invoking this.
    pub async fn publish_manifest(
        &self,
        repository: &str,
        digest: &str,
        bytes: &[u8],
        maximum: u64,
        media_type: &str,
    ) -> Result<(), RegistryError> {
        if bytes.is_empty() || bytes.len() as u64 > maximum || sha256(bytes) != digest {
            return Err(RegistryError::Integrity);
        }
        match self.manifest(repository, digest, maximum, media_type).await {
            Ok(existing) if existing == bytes => return Ok(()),
            Ok(_) => return Err(RegistryError::Integrity),
            Err(RegistryError::Http(404)) => {}
            Err(error) => return Err(error),
        }
        let url = self
            .origin
            .join(&format!("/v2/{repository}/manifests/{digest}"))
            .map_err(|_| RegistryError::Request)?;
        let response = self
            .registry_request(
                repository,
                RegistryRequest {
                    url,
                    method: Method::PUT,
                    media_type,
                    body: Some(bytes),
                    push: true,
                },
            )
            .await?;
        require_status(&response, StatusCode::CREATED)?;
        require_digest(&response, digest)?;
        if self
            .manifest(repository, digest, maximum, media_type)
            .await?
            != bytes
        {
            return Err(RegistryError::Integrity);
        }
        Ok(())
    }

    fn upload_location(
        &self,
        repository: &str,
        base: &Url,
        response: &Response,
    ) -> Result<Url, RegistryError> {
        let location = response
            .headers()
            .get(LOCATION)
            .ok_or(RegistryError::Integrity)?;
        if location.as_bytes().len() > 8192 {
            return Err(RegistryError::Integrity);
        }
        let url = base
            .join(location.to_str().map_err(|_| RegistryError::Integrity)?)
            .map_err(|_| RegistryError::Integrity)?;
        auth::validate_https(&url).map_err(|_| RegistryError::CredentialOrigin)?;
        let prefix = format!("/v2/{repository}/blobs/uploads/");
        let suffix = url
            .path()
            .strip_prefix(&prefix)
            .ok_or(RegistryError::CredentialOrigin)?;
        if !auth::same_origin(&self.origin, &url)
            || suffix.is_empty()
            || suffix.contains('/')
            || suffix.contains('%')
            || suffix == "."
            || suffix == ".."
        {
            return Err(RegistryError::CredentialOrigin);
        }
        Ok(url)
    }
}

fn require_status(response: &Response, expected: StatusCode) -> Result<(), RegistryError> {
    if response.status() != expected {
        return Err(RegistryError::Http(response.status().as_u16()));
    }
    Ok(())
}
fn require_digest(response: &Response, expected: &str) -> Result<(), RegistryError> {
    if response
        .headers()
        .get("Docker-Content-Digest")
        .and_then(|value| value.to_str().ok())
        != Some(expected)
    {
        return Err(RegistryError::Integrity);
    }
    Ok(())
}
