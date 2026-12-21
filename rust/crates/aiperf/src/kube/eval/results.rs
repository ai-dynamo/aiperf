// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Receipt-bound immutable public report retrieval; never protected run-root access.

use std::fs::File;
use std::io::{Seek as _, Write as _};
use std::time::Duration;

use crate::kube::deployment::contracts::receipt::ResultReceipt;
use aiperf_eval::model::report::generation::{PublicMember, ReportGeneration};
use anyhow::{Context, Result, ensure};
use sha2::{Digest as _, Sha256};

use super::transport::Transport;
use super::{MAX_DOCUMENT, Results, emit, result_receipt};

pub(super) async fn download(args: Results) -> Result<i32> {
    ensure!(
        !args.output.exists(),
        "eval result output must be a new directory"
    );
    let transport = Transport::new(&args.target.selection).await?;
    let observed = transport.observe(&args.target).await?;
    let receipt = result_receipt(&transport, &observed)
        .await?
        .context("eval results are not sealed; public uploads remain provisional or pending")?;
    let slot = transport.slot_descriptor(&observed.resource).await?;
    let mut origin =
        url::Url::parse(&slot.results.url).context("invalid admitted eval results URL")?;
    ensure!(
        matches!(origin.scheme(), "http" | "https")
            && origin.host_str().is_some()
            && origin.username().is_empty()
            && origin.password().is_none()
            && origin.query().is_none()
            && origin.fragment().is_none(),
        "invalid admitted eval results origin"
    );
    origin.set_path("/");
    let base = format!(
        "api/v1/evals/{}/{}/{}/generations/{}",
        args.target.selection.namespace, args.target.name, observed.uid, receipt.report.generation
    );
    let proxy = match (&args.results_service, &args.results_service_namespace) {
        (Some(service), Some(namespace)) => {
            ensure!(
                crate::kube::deployment::contracts::is_dns_label(service)
                    && crate::kube::deployment::contracts::is_workload_namespace(namespace),
                "invalid explicit eval results Service binding"
            );
            Some(format!(
                "/api/v1/namespaces/{namespace}/services/{service}:{}/proxy",
                args.results_service_port
            ))
        }
        (None, None) => None,
        _ => anyhow::bail!("eval results Service proxy requires exact Service and namespace"),
    };
    let client = unproxied_client(proxy.as_deref(), &origin)?;
    let manifest_path = format!("{base}/manifest/{}", receipt.report.manifest_sha256);
    let manifest = match &proxy {
        Some(proxy) => {
            transport
                .public_bytes(&format!("{proxy}/{manifest_path}"), MAX_DOCUMENT)
                .await?
        }
        None => {
            let client = client.as_ref().context("direct eval results client")?;
            fetch(client, origin.join(&manifest_path)?, MAX_DOCUMENT).await?
        }
    };
    let generation = validate_manifest(&receipt, &manifest)?;
    let mut members = Vec::new();
    for (member, identity) in &generation.projection.members {
        let path = format!("{base}/members/{}", member.filename());
        let mut file = tokio::fs::File::from_std(tempfile::tempfile()?);
        match &proxy {
            Some(proxy) => {
                transport
                    .public_file(&format!("{proxy}/{path}"), identity, &mut file)
                    .await?
            }
            None => {
                let client = client.as_ref().context("direct eval results client")?;
                fetch_file(client, origin.join(&path)?, identity, &mut file).await?
            }
        }
        members.push((*member, file.into_std().await));
    }
    // Detect replacement/semantic changes during the multi-object read. Advancing
    // current or cleanup epochs is allowed and cannot change this sealed generation.
    let current = transport
        .observe_bound(&args.target.name, &observed.uid)
        .await?;
    ensure!(
        current.resource.spec.semantic_digest()? == observed.resource.spec.semantic_digest()?,
        "eval semantic identity changed during results retrieval"
    );
    publish(&args.output, &receipt, &manifest, &mut members)?;
    emit(
        &serde_json::json!({"uid": observed.uid, "generation": receipt.report.generation,
        "manifestSha256": receipt.report.manifest_sha256, "verified": true,
        "notice": "verified results do not establish resource release", "output": args.output}),
    )?;
    Ok(0)
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn validate_manifest(receipt: &ResultReceipt, bytes: &[u8]) -> Result<ReportGeneration> {
    receipt.validate()?;
    ensure!(
        bytes.len() as u64 <= MAX_DOCUMENT && digest(bytes) == receipt.report.manifest_sha256,
        "eval result manifest does not match immutable receipt"
    );
    let generation: ReportGeneration = serde_json::from_slice(bytes)
        .map_err(|_| anyhow::anyhow!("invalid strict eval result manifest"))?;
    generation.validate().map_err(anyhow::Error::msg)?;
    ensure!(
        generation.generation == receipt.report.generation
            && generation.projection.journal_prefixes == receipt.journal_prefixes,
        "eval result manifest generation or accepted journal lineage differs"
    );
    Ok(generation)
}

/// The direct client, built only when no Service proxy is bound: the proxy
/// path goes through the Kubernetes API client, so it never loads the results
/// trust policy or dials the origin.
fn unproxied_client(proxy: Option<&str>, origin: &url::Url) -> Result<Option<reqwest::Client>> {
    proxy.is_none().then(|| direct_client(origin)).transpose()
}

/// The direct results-service client `download` uses when no Service proxy is
/// bound. Redirects are never followed and a loopback origin (`localhost` or
/// `localhost.` in any case, or a loopback IP literal, as the reachability
/// probe classifies it) bypasses ambient proxies.
///
/// An HTTPS origin verifies against the shared transport-SDK trust store, the
/// roots the inference transports use; `SSL_CERT_FILE`/`SSL_CERT_DIR` replace
/// it fail-closed. A results service has no `ssl_verify` opt-out. reqwest
/// refuses to build if it cannot use this rustls policy, so a mismatch fails
/// closed instead of reverting to its WebPKI roots.
fn direct_client(origin: &url::Url) -> Result<reqwest::Client> {
    let mut client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(30));
    let is_loopback = crate::kube::is_loopback_origin(origin);
    if is_loopback {
        client = client.no_proxy();
    }
    client = if is_loopback && origin.scheme() == "http" {
        // Plaintext loopback bypasses proxies and refuses redirects, so it can
        // never handshake: no store load, and no anchors at all.
        client.tls_built_in_root_certs(false)
    } else {
        // A plaintext non-loopback origin keeps the policy: an ambient HTTPS
        // proxy is reached over TLS.
        let tls = aiperf_core::transport_sdk::tls::client_config(
            true,
            vec![b"h2".to_vec(), b"http/1.1".to_vec()],
        );
        client.use_preconfigured_tls((*tls).clone())
    };
    client
        .build()
        .map_err(|_| anyhow::anyhow!("cannot initialize native eval results transport"))
}

async fn fetch(client: &reqwest::Client, url: url::Url, maximum: u64) -> Result<Vec<u8>> {
    let mut response = client
        .get(url)
        .header(reqwest::header::ACCEPT_ENCODING, "identity")
        .send()
        .await
        .map_err(|_| {
            anyhow::anyhow!("eval public results unavailable; sealed evidence is unchanged")
        })?;
    ensure!(
        response.status().is_success(),
        "eval public results pending, stale or unavailable; sealed evidence is unchanged"
    );
    ensure!(
        response
            .content_length()
            .is_none_or(|length| length <= maximum),
        "eval public result exceeds byte limit"
    );
    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|_| anyhow::anyhow!("eval public result transfer failed"))?
    {
        ensure!(
            (bytes.len() as u64)
                .checked_add(chunk.len() as u64)
                .is_some_and(|length| length <= maximum),
            "eval public result exceeds byte limit"
        );
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

async fn fetch_file(
    client: &reqwest::Client,
    url: url::Url,
    expected: &aiperf_eval::model::report::generation::PublicBlob,
    output: &mut tokio::fs::File,
) -> Result<()> {
    use tokio::io::AsyncWriteExt as _;
    let mut response = client
        .get(url)
        .header(reqwest::header::ACCEPT_ENCODING, "identity")
        .send()
        .await
        .map_err(|_| anyhow::anyhow!("eval public results unavailable"))?;
    ensure!(
        response.status().is_success(),
        "eval public results pending, stale or unavailable"
    );
    ensure!(
        response
            .content_length()
            .is_none_or(|length| length == expected.bytes),
        "eval public report member length differs"
    );
    let mut remaining = expected.bytes;
    let mut hash = Sha256::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|_| anyhow::anyhow!("eval public result transfer failed"))?
    {
        ensure!(
            chunk.len() as u64 <= remaining,
            "eval public result exceeds its declared length"
        );
        output.write_all(&chunk).await?;
        hash.update(&chunk);
        remaining -= chunk.len() as u64;
    }
    ensure!(
        remaining == 0 && format!("{:x}", hash.finalize()) == expected.sha256,
        "eval public report member digest or length differs"
    );
    output.flush().await?;
    Ok(())
}

fn publish(
    output: &std::path::Path,
    receipt: &ResultReceipt,
    manifest: &[u8],
    members: &mut [(PublicMember, File)],
) -> Result<()> {
    // No output path is touched before all remote bytes verify. A successful
    // receipt file is written last; interruption cannot produce that marker early.
    let directory = std::fs::DirBuilder::new();
    #[cfg(unix)]
    let mut directory = directory;
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        directory.mode(0o700);
    }
    directory
        .create(output)
        .context("create new eval results directory")?;
    for (member, input) in members {
        input.rewind()?;
        let mut file = create_new(&output.join(member.filename()))?;
        std::io::copy(input, &mut file)?;
        file.sync_all()?;
    }
    write_new(&output.join("manifest.json"), manifest)?;
    #[cfg(unix)]
    std::fs::File::open(output)?.sync_all()?;
    write_new(
        &output.join("result-receipt.json"),
        &serde_json::to_vec_pretty(receipt)?,
    )?;
    #[cfg(unix)]
    std::fs::File::open(output)?.sync_all()?;
    Ok(())
}

fn write_new(path: &std::path::Path, bytes: &[u8]) -> Result<()> {
    let mut file = create_new(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

fn create_new(path: &std::path::Path) -> Result<File> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.custom_flags(libc::O_NOFOLLOW).mode(0o600);
    }
    options
        .open(path)
        .context("create immutable eval result file")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kube::deployment::contracts::receipt::{
        EvalCoverage, ReceiptBinding, ResultDisposition, WriterIdentity,
    };
    use aiperf_eval::model::report::generation::{
        GENERATION_SCHEMA, JournalPrefix, POINTER_SCHEMA, PROJECTOR, ProjectionIdentity,
        PublicBlob, ReportPointer,
    };
    use std::io::Read as _;

    fn repeated_identity(bytes: u64, byte: u8) -> PublicBlob {
        let mut hash = Sha256::new();
        let block = [byte; 64 * 1024];
        let mut remaining = bytes;
        while remaining != 0 {
            let count = remaining.min(block.len() as u64) as usize;
            hash.update(&block[..count]);
            remaining -= count as u64;
        }
        PublicBlob {
            bytes,
            sha256: format!("{:x}", hash.finalize()),
        }
    }

    fn receipt_and_manifest(json: PublicBlob) -> (ResultReceipt, Vec<u8>) {
        let prefixes = vec![JournalPrefix {
            generation: 0,
            content: PublicBlob {
                bytes: 8,
                sha256: digest(b"journal!"),
            },
        }];
        let manifest = ReportGeneration {
            schema: GENERATION_SCHEMA.to_owned(),
            generation: 0,
            projection: ProjectionIdentity {
                projector: PROJECTOR.to_owned(),
                rendering_version: "0.1.0".to_owned(),
                auxiliary_sha256: digest(b"auxiliary"),
                plan_sha256: digest(b"plan"),
                journal_prefixes: prefixes.clone(),
                members: [
                    (PublicMember::ReportJson, json),
                    (
                        PublicMember::ReportMarkdown,
                        PublicBlob {
                            bytes: 6,
                            sha256: digest(b"report"),
                        },
                    ),
                ]
                .into_iter()
                .collect(),
            },
        };
        let manifest = serde_json::to_vec(&manifest).unwrap();
        let writer = WriterIdentity {
            epoch: 7,
            pod_uid: "fixture-writer-pod-uid".to_owned(),
        };
        let receipt = ResultReceipt {
            schema: crate::kube::deployment::contracts::receipt::RESULT_RECEIPT_SCHEMA.to_owned(),
            binding: ReceiptBinding {
                eval_uid: "fixture-eval-uid".to_owned(),
                spec_sha256: digest(b"spec"),
                slot_sha256: digest(b"slot"),
                sealing_writer: writer.clone(),
                publishing_writer: writer,
            },
            seal_sha256: digest(b"seal"),
            report: ReportPointer {
                schema: POINTER_SCHEMA.to_owned(),
                generation: 0,
                manifest_sha256: digest(&manifest),
            },
            journal_prefixes: prefixes,
            custody_sha256: digest(b"custody"),
            coverage: EvalCoverage {
                requested: 1,
                inflight: 0,
                terminal: 1,
                scored: 1,
                excluded: 0,
                no_terminal: 0,
            },
            disposition: ResultDisposition::Completed,
            cleanup_unresolved: 0,
            cleanup_manifest_sha256: digest(b"cleanup"),
        };
        (receipt, manifest)
    }

    async fn serve_member(
        bytes: u64,
        byte: u8,
        declared: Option<u64>,
    ) -> (url::Url, tokio::task::JoinHandle<()>) {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
            .await
            .unwrap();
        let url =
            url::Url::parse(&format!("http://{}/member", listener.local_addr().unwrap())).unwrap();
        let task = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut head = Vec::new();
            let mut byte_buffer = [0];
            while !head.ends_with(b"\r\n\r\n") {
                assert!(head.len() < 8192);
                if socket.read_exact(&mut byte_buffer).await.is_err() {
                    return;
                }
                head.push(byte_buffer[0]);
            }
            let framing = declared.map_or_else(
                || "transfer-encoding: chunked".to_owned(),
                |length| format!("content-length: {length}"),
            );
            if socket
                .write_all(
                    format!("HTTP/1.1 200 OK\r\n{framing}\r\nconnection: close\r\n\r\n").as_bytes(),
                )
                .await
                .is_err()
            {
                return;
            }
            let block = [byte; 64 * 1024];
            let mut remaining = bytes;
            while remaining != 0 {
                let count = remaining.min(block.len() as u64) as usize;
                if declared.is_none()
                    && socket
                        .write_all(format!("{count:x}\r\n").as_bytes())
                        .await
                        .is_err()
                {
                    return;
                }
                if socket.write_all(&block[..count]).await.is_err() {
                    return;
                }
                if declared.is_none() && socket.write_all(b"\r\n").await.is_err() {
                    return;
                }
                remaining -= count as u64;
            }
            if declared.is_none() {
                let _ = socket.write_all(b"0\r\n\r\n").await;
            }
        });
        (url, task)
    }

    /// The production direct client, bound to a loopback origin.
    fn client() -> reqwest::Client {
        direct_client(&url::Url::parse("http://127.0.0.1/").unwrap()).unwrap()
    }

    /// A bound Service proxy needs no direct client; without one the
    /// production direct client is built.
    #[test]
    fn only_the_unproxied_download_builds_a_direct_client() {
        let origin = url::Url::parse("https://results.example/").unwrap();
        assert!(
            unproxied_client(
                Some("/api/v1/namespaces/ns/services/svc:8080/proxy"),
                &origin
            )
            .unwrap()
            .is_none()
        );
        let plaintext = url::Url::parse("http://127.0.0.1/").unwrap();
        assert!(unproxied_client(None, &plaintext).unwrap().is_some());
    }

    /// Fetch one manifest-sized document from a private-CA HTTPS peer with the
    /// production client, in a child whose only trust source is
    /// `SSL_CERT_FILE` naming `selection`. Returns `None` in the parent.
    fn fetch_over_private_tls(
        test: &str,
        selection: aiperf_test_support::private_tls::TrustSelection,
    ) -> Option<(Result<Vec<u8>>, aiperf_test_support::private_tls::TlsPeer)> {
        let pki = aiperf_test_support::private_tls::isolated(test, selection, &[])?;
        let peer =
            aiperf_test_support::private_tls::TlsPeer::serve(pki.server_config(false), |_, _| {
                (200, b"manifest".to_vec())
            });
        let origin = url::Url::parse(&format!("{}/", peer.origin())).unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let fetched = runtime.block_on(fetch(
            &direct_client(&origin).unwrap(),
            origin.join("manifest").unwrap(),
            MAX_DOCUMENT,
        ));
        Some((fetched, peer))
    }

    /// A results service that only a private CA anchors is trusted when
    /// `SSL_CERT_FILE` names that CA; the reqwest WebPKI roots never held it.
    #[test]
    fn direct_download_trusts_the_private_ca_named_by_ssl_cert_file() {
        let Some((fetched, peer)) = fetch_over_private_tls(
            concat!(
                module_path!(),
                "::direct_download_trusts_the_private_ca_named_by_ssl_cert_file"
            ),
            aiperf_test_support::private_tls::TrustSelection::PrivateCa,
        ) else {
            return;
        };
        assert_eq!(fetched.unwrap(), b"manifest");
        assert_eq!(peer.requests().len(), 1);
    }

    /// An emptied `SSL_CERT_FILE` replaces the store with no fallback: the
    /// handshake fails and the peer receives no request.
    #[test]
    fn direct_download_with_an_empty_ssl_cert_file_sends_no_request() {
        let Some((fetched, peer)) = fetch_over_private_tls(
            concat!(
                module_path!(),
                "::direct_download_with_an_empty_ssl_cert_file_sends_no_request"
            ),
            aiperf_test_support::private_tls::TrustSelection::Empty,
        ) else {
            return;
        };
        assert!(fetched.is_err());
        assert!(peer.connections() > 0);
        assert!(peer.requests().is_empty());
    }

    /// A valid CA that did not sign the peer does not anchor it.
    #[test]
    fn direct_download_with_an_unrelated_ssl_cert_file_sends_no_request() {
        let Some((fetched, peer)) = fetch_over_private_tls(
            concat!(
                module_path!(),
                "::direct_download_with_an_unrelated_ssl_cert_file_sends_no_request"
            ),
            aiperf_test_support::private_tls::TrustSelection::UnrelatedCa,
        ) else {
            return;
        };
        assert!(fetched.is_err());
        assert!(peer.connections() > 0);
        assert!(peer.requests().is_empty());
    }

    #[tokio::test]
    async fn direct_download_streams_large_report_to_private_file_then_publishes_receipt() {
        let identity = repeated_identity((32 << 20) + 1, b'x');
        let (receipt, manifest) = receipt_and_manifest(identity.clone());
        validate_manifest(&receipt, &manifest).unwrap();
        let (url, server) = serve_member(identity.bytes, b'x', None).await;
        let mut json = tokio::fs::File::from_std(tempfile::tempfile().unwrap());
        fetch_file(&client(), url, &identity, &mut json)
            .await
            .unwrap();
        server.await.unwrap();
        let mut markdown = tempfile::tempfile().unwrap();
        markdown.write_all(b"report").unwrap();
        let mut members = [
            (PublicMember::ReportJson, json.into_std().await),
            (PublicMember::ReportMarkdown, markdown),
        ];
        let root = tempfile::tempdir().unwrap();
        let output = root.path().join("verified");
        publish(&output, &receipt, &manifest, &mut members).unwrap();
        assert_eq!(
            std::fs::read(output.join("manifest.json")).unwrap(),
            manifest
        );
        let saved: ResultReceipt =
            serde_json::from_slice(&std::fs::read(output.join("result-receipt.json")).unwrap())
                .unwrap();
        assert_eq!(saved.report, receipt.report);
        let mut file = File::open(output.join("report.json")).unwrap();
        let mut hash = Sha256::new();
        let mut buffer = [0; 64 * 1024];
        loop {
            let count = file.read(&mut buffer).unwrap();
            if count == 0 {
                break;
            }
            hash.update(&buffer[..count]);
        }
        assert_eq!(file.metadata().unwrap().len(), identity.bytes);
        assert_eq!(format!("{:x}", hash.finalize()), identity.sha256);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            assert_eq!(
                std::fs::metadata(&output).unwrap().permissions().mode() & 0o777,
                0o700
            );
            assert_eq!(file.metadata().unwrap().permissions().mode() & 0o777, 0o600);
        }
        assert!(publish(&output, &receipt, &manifest, &mut members).is_err());
    }

    #[tokio::test]
    async fn direct_download_rejects_truncation_excess_digest_and_declared_length() {
        let identity = repeated_identity(9, b'x');
        for (bytes, byte, declared) in [
            (8, b'x', None),
            (10, b'x', None),
            (9, b'y', None),
            (9, b'x', Some(10)),
            (8, b'x', Some(9)),
        ] {
            let root = tempfile::tempdir().unwrap();
            let staging = root.path().join("staging");
            std::fs::create_dir(&staging).unwrap();
            let temporary = tempfile::NamedTempFile::new_in(&staging).unwrap();
            let mut output = tokio::fs::File::from_std(temporary.reopen().unwrap());
            let (url, server) = serve_member(bytes, byte, declared).await;
            assert!(
                fetch_file(&client(), url, &identity, &mut output)
                    .await
                    .is_err()
            );
            server.await.unwrap();
            drop(output);
            temporary.close().unwrap();
            assert_eq!(std::fs::read_dir(&staging).unwrap().count(), 0);
            assert!(!root.path().join("result-receipt.json").exists());
        }
    }

    #[test]
    fn receipt_manifest_digest_and_lineage_are_required_not_just_ordinal() {
        let (mut receipt, manifest) = receipt_and_manifest(repeated_identity(2, b'x'));
        validate_manifest(&receipt, &manifest).unwrap();
        receipt.report.manifest_sha256 = digest(b"other manifest at the same ordinal");
        assert!(validate_manifest(&receipt, &manifest).is_err());
        let (mut receipt, manifest) = receipt_and_manifest(repeated_identity(2, b'x'));
        receipt.journal_prefixes[0].content.sha256 = digest(b"different prefix");
        assert!(validate_manifest(&receipt, &manifest).is_err());
        assert!(validate_manifest(&receipt, &vec![b'x'; MAX_DOCUMENT as usize + 1]).is_err());
    }

    #[test]
    fn interrupted_publication_never_writes_a_success_receipt() {
        let (receipt, manifest) = receipt_and_manifest(repeated_identity(2, b'x'));
        let root = tempfile::tempdir().unwrap();
        let output = root.path().join("incomplete");
        let mut first = tempfile::tempfile().unwrap();
        first.write_all(b"xx").unwrap();
        // Duplicate destination simulates a failure after the first member.
        let mut members = [
            (PublicMember::ReportJson, first),
            (PublicMember::ReportJson, tempfile::tempfile().unwrap()),
        ];
        assert!(publish(&output, &receipt, &manifest, &mut members).is_err());
        assert_eq!(std::fs::read(output.join("report.json")).unwrap(), b"xx");
        assert!(!output.join("result-receipt.json").exists());
    }
}
