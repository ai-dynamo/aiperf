// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! TLS peer-verification policy shared by every transport.
//!
//! `--ssl-verify false` is one authored decision that has to mean the same
//! thing on every wire a run can use. It lives here rather than in whichever
//! transport happened to implement it first for a linkage reason as well as a
//! correctness one: a plugin `cdylib` cannot link another plugin's `rlib` —
//! both export `aiperf_plugin_entry_v1` — so anything two transports share
//! belongs in this crate, which every transport links and which exports no
//! entry symbol.

pub mod openssl_hash;

use std::cell::RefCell;
use std::sync::Arc;

use self::openssl_hash::{openssl_certificate_names_are_decodable, openssl_subject_hash};
use rustls::NamedGroup;
use rustls::client::{ClientSessionStore, Tls12ClientSessionValue, Tls13ClientSessionValue};
use rustls::pki_types::{CertificateDer, ServerName, pem::PemObject};

/// Largest single certificate or PEM bundle admitted from a trust path.
const MAX_CERTIFICATE_SOURCE_BYTES: u64 = 16 * 1024 * 1024;

/// OpenSSL's CA bundle override, read by [`native_root_cert_store`].
///
/// @env type: path
/// @env default: null
/// @env description: OpenSSL's CA bundle override, honoured by every verifying inference transport (HTTP, gRPC `grpcs://` and WebSocket `wss://`) and by `aiperf chat`. Setting it, or `SSL_CERT_DIR`, replaces the whole default trust store: nothing is combined with the platform store, with OpenSSL's other default location or with compiled-in WebPKI roots. An unusable value fails closed: an empty, missing, unreadable, malformed or non-regular file contributes no trust anchors; with no usable `SSL_CERT_DIR`, every verified connection is refused. The warning names the variable and never its path. Presence selects the override, so an empty value counts as set. `ssl_verify=false` never loads the store, and an endpoint's authored `ssl_ca_bundle_path` replaces it for that endpoint. The path is read as an OS string, so non-Unicode paths work.
const SSL_CERT_FILE_ENV: &str = "SSL_CERT_FILE";
/// OpenSSL's CA hash-directory override, read by [`native_root_cert_store`].
///
/// @env type: path list
/// @env default: null
/// @env description: OpenSSL's CA hash-directory override: one or more directories separated by the platform path-list separator (`:` on Unix, `;` on Windows), with empty entries ignored. Only hash-indexed entries count, as in OpenSSL: a certificate is trusted from `<subject-hash>.<n>` when the eight hex digits are its actual subject hash and `n` is a canonical decimal collision index counted from `0` and incremented by one. A non-regular entry terminates that hash chain; a regular entry that cannot be parsed is skipped, matching current OpenSSL 3.0 behavior. An unindexed `.pem` file in the directory is not a trust anchor. Symlinked entries are followed, as `c_rehash` writes them. Setting it, or `SSL_CERT_FILE`, replaces the whole default trust store, and an unusable value fails closed: an empty value or a missing or unreadable directory contributes no trust anchors; with no usable `SSL_CERT_FILE`, every verified connection is refused, with no fallback to the platform store or WebPKI roots. A root published by both variables is loaded once. Read by the same verifying clients as `SSL_CERT_FILE`.
const SSL_CERT_DIR_ENV: &str = "SSL_CERT_DIR";

fn read_certificates(path: &std::path::Path) -> Result<Vec<CertificateDer<'static>>, ()> {
    // Trust paths are legitimately symlinks (hash directories, Secret
    // volumes), so the read follows them but accepts only a regular file and
    // never blocks on a FIFO or device.
    let bytes = crate::fsio::artifact_file::read_regular_following_bounded(
        path,
        MAX_CERTIFICATE_SOURCE_BYTES,
    )
    .map_err(|_| ())?;
    let certificates = CertificateDer::pem_slice_iter(&bytes)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| ())?;
    // OpenSSL rejects the whole CA file when any certificate in it is corrupt.
    // Validate every DER payload and both X.501 names before retaining any
    // anchor from this source; a valid prefix must not mask a malformed
    // certificate later in the bundle. `x509-parser` preserves raw name values,
    // while OpenSSL rejects invalid UTF-8 and invalid BMPString surrogates.
    for certificate in &certificates {
        let (_, parsed) =
            x509_parser::parse_x509_certificate(certificate.as_ref()).map_err(|_| ())?;
        if !openssl_certificate_names_are_decodable(&parsed) {
            return Err(());
        }
    }
    Ok(certificates)
}

fn load_certificate_file(
    path: &std::path::Path,
    certificates: &mut Vec<CertificateDer<'static>>,
    errors: &mut usize,
) {
    match read_certificates(path) {
        Ok(parsed) => certificates.extend(parsed),
        Err(()) => *errors += 1,
    }
}

/// Drop byte-identical certificates, keeping the first occurrence in load order.
///
/// A bundle file and a hash directory often publish the same roots (a Debian
/// `ca-certificates.crt` beside its `<hash>.0` links, or an explicit
/// `SSL_CERT_FILE` plus `SSL_CERT_DIR`). OpenSSL's store holds one copy of each;
/// deduplicating keeps each root a single trust anchor, matching that view.
fn dedupe_certificates(certificates: &mut Vec<CertificateDer<'static>>) {
    let mut seen = std::collections::HashSet::new();
    certificates.retain(|certificate| seen.insert(certificate.as_ref().to_vec()));
}

/// Load only the entries OpenSSL's hash-directory lookup can select. The
/// filename is never trusted on its own: it must name the certificate's actual
/// `X509_subject_name_hash` followed by a decimal collision index.
fn load_hash_directory(
    path: &std::path::Path,
    certificates: &mut Vec<CertificateDer<'static>>,
    errors: &mut usize,
) {
    let entries = match std::fs::read_dir(path) {
        Ok(entries) => entries,
        Err(_) => {
            *errors += 1;
            return;
        }
    };
    let mut candidates =
        std::collections::BTreeMap::<String, Vec<(u32, std::path::PathBuf)>>::new();
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(_) => {
                *errors += 1;
                continue;
            }
        };
        let path = entry.path();
        if !std::fs::metadata(&path).is_ok_and(|metadata| metadata.is_file()) {
            continue;
        }
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        let Some((expected_hash, index)) = name.split_once('.') else {
            continue;
        };
        if expected_hash.len() != 8
            || !expected_hash.bytes().all(|byte| byte.is_ascii_hexdigit())
            || index.is_empty()
            || !index.bytes().all(|byte| byte.is_ascii_digit())
            // OpenSSL looks up `<hash>.<n>` with `n` in canonical decimal, so a
            // non-canonical spelling such as `.00` is never one of its entries
            // and must not shadow `.0` in the index ordering below.
            || (index.len() > 1 && index.starts_with('0'))
        {
            continue;
        }
        let Ok(index) = index.parse::<u32>() else {
            continue;
        };
        candidates
            .entry(expected_hash.to_owned())
            .or_default()
            .push((index, path));
    }
    for (hash, mut candidates) in candidates {
        candidates.sort_by_key(|(index, _)| *index);
        let mut expected_index = 0;
        for (index, path) in candidates {
            if index != expected_index {
                break;
            }
            match read_certificates(&path) {
                Ok(parsed) => {
                    for certificate in parsed {
                        let Some(actual_hash) = openssl_subject_hash(certificate.as_ref()) else {
                            *errors += 1;
                            continue;
                        };
                        if format!("{actual_hash:08x}") == hash {
                            certificates.push(certificate);
                        }
                    }
                }
                Err(()) => *errors += 1,
            }
            expected_index += 1;
        }
    }
}

/// Load the platform default trust store when no OpenSSL override is set.
#[cfg(any(windows, target_os = "macos"))]
fn load_default_root_certificates() -> (Vec<CertificateDer<'static>>, usize) {
    let native = rustls_native_certs::load_native_certs();
    (native.certs, native.errors.len())
}

/// Approximate OpenSSL's default CA file and hash directory when no override is
/// set. `openssl-probe` selects the first existing well-known bundle and every
/// existing well-known hash directory, whereas OpenSSL consults only the pair
/// compiled into the library, so this default can be wider than the host
/// OpenSSL's on a host populating several of those directories.
#[cfg(not(any(windows, target_os = "macos")))]
fn load_default_root_certificates() -> (Vec<CertificateDer<'static>>, usize) {
    let defaults = openssl_probe::probe();
    let mut certificates = Vec::new();
    let mut errors = 0;
    if let Some(path) = defaults.cert_file {
        load_certificate_file(&path, &mut certificates, &mut errors);
    }
    for path in defaults.cert_dir {
        load_hash_directory(&path, &mut certificates, &mut errors);
    }
    (certificates, errors)
}

/// Load verified CA certificates through OpenSSL's own file and hash-directory
/// semantics, including `SSL_CERT_FILE` and `SSL_CERT_DIR`.
///
/// Either explicit variable replaces the whole default store. This is
/// deliberately narrower than OpenSSL's `set_default_verify_paths`, which
/// resolves the file and directory independently: with only `SSL_CERT_FILE`
/// set OpenSSL still adds the default CA directory, and with only
/// `SSL_CERT_DIR` set it still adds the default CA file. Native adds neither,
/// so an unusable explicit override can never be backfilled by the platform
/// store. An empty directory override without a file selects no roots.
fn load_openssl_root_certificates() -> (Vec<CertificateDer<'static>>, usize, TrustSource) {
    // OpenSSL's own variables, read under their exact process-environment
    // semantics (path-typed, presence-based) through the environment owner.
    let cert_file = crate::env::read_raw_os(SSL_CERT_FILE_ENV);
    let cert_dir = crate::env::read_raw_os(SSL_CERT_DIR_ENV);
    let source = TrustSource::selected(cert_file.is_some(), cert_dir.is_some());
    if source == TrustSource::PlatformDefault {
        let (certificates, errors) = load_default_root_certificates();
        return (certificates, errors, source);
    }
    let mut certificates = Vec::new();
    let mut errors = 0;
    if let Some(path) = cert_file.map(std::path::PathBuf::from) {
        load_certificate_file(&path, &mut certificates, &mut errors);
    }
    if let Some(directories) = cert_dir {
        let directories = std::env::split_paths(&directories)
            .filter(|path| !path.as_os_str().is_empty())
            .collect::<Vec<_>>();
        for path in directories {
            load_hash_directory(&path, &mut certificates, &mut errors);
        }
    }
    (certificates, errors, source)
}

/// Which trust source the process store was loaded from. Diagnostics name the
/// source (an environment variable name, never its path value) so an operator
/// can tell which override to fix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TrustSource {
    PlatformDefault,
    CertFile,
    CertDir,
    CertFileAndDir,
}

impl TrustSource {
    const fn selected(cert_file: bool, cert_dir: bool) -> Self {
        match (cert_file, cert_dir) {
            (false, false) => Self::PlatformDefault,
            (true, false) => Self::CertFile,
            (false, true) => Self::CertDir,
            (true, true) => Self::CertFileAndDir,
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::PlatformDefault => "the platform default trust store",
            Self::CertFile => "SSL_CERT_FILE",
            Self::CertDir => "SSL_CERT_DIR",
            Self::CertFileAndDir => "SSL_CERT_FILE and SSL_CERT_DIR",
        }
    }
}

/// Load the platform-native system trust store, including its `SSL_CERT_FILE` and
/// hash-indexed `SSL_CERT_DIR` overrides, once per process.
///
/// There is deliberately no WebPKI or default-store fallback after an explicit
/// selection fails. Loader diagnostics never expose certificate or path contents.
pub fn native_root_cert_store() -> Arc<rustls::RootCertStore> {
    static ROOTS: std::sync::OnceLock<Arc<rustls::RootCertStore>> = std::sync::OnceLock::new();
    Arc::clone(ROOTS.get_or_init(|| {
        let (mut certificates, errors, source) = load_openssl_root_certificates();
        dedupe_certificates(&mut certificates);
        let trust_source = source.label();
        if errors > 0 {
            tracing::warn!(
                trust_source,
                error_count = errors,
                "some trust entries from {trust_source} could not be loaded; no fallback roots \
                 will be added"
            );
        }
        let mut roots = rustls::RootCertStore::empty();
        let (added, ignored) = roots.add_parsable_certificates(certificates);
        if ignored > 0 {
            tracing::warn!(
                trust_source,
                ignored_count = ignored,
                "some CA certificates from {trust_source} were not parsable as rustls trust \
                 anchors"
            );
        }
        if added == 0 {
            tracing::warn!(
                trust_source,
                "{trust_source} contains no usable CA certificates; TLS verification will \
                 reject every peer"
            );
        }
        Arc::new(roots)
    }))
}

/// The `ssl_verify = false` verifier.
///
/// Handshake signatures remain verified against the supplied provider;
/// certificate-chain and hostname validation are skipped. This is the whole
/// meaning of the authored opt-out — it accepts a self-signed peer, it does not
/// disable cryptography.
#[derive(Debug)]
pub struct NoCertificateVerification {
    provider: Arc<rustls::crypto::CryptoProvider>,
}

impl NoCertificateVerification {
    /// Build a verifier that still checks handshake signatures with `provider`.
    pub const fn new(provider: Arc<rustls::crypto::CryptoProvider>) -> Self {
        Self { provider }
    }
}

impl rustls::client::danger::ServerCertVerifier for NoCertificateVerification {
    fn verify_server_cert(
        &self,
        _end_entity: &rustls::pki_types::CertificateDer<'_>,
        _intermediates: &[rustls::pki_types::CertificateDer<'_>],
        _server_name: &rustls::pki_types::ServerName<'_>,
        _ocsp_response: &[u8],
        _now: rustls::pki_types::UnixTime,
    ) -> Result<rustls::client::danger::ServerCertVerified, rustls::Error> {
        Ok(rustls::client::danger::ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        signed: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            signed,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        signed: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            signed,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        self.provider
            .signature_verification_algorithms
            .supported_schemes()
    }
}

/// The `ssl_verify = false` verifier over the default aws-lc-rs provider.
///
/// Feature unification links more than one crypto provider into the process, so
/// the provider is selected explicitly here rather than through rustls'
/// process-global inference, which would depend on link order.
pub fn insecure_server_cert_verifier() -> Arc<dyn rustls::client::danger::ServerCertVerifier> {
    Arc::new(NoCertificateVerification::new(Arc::new(
        rustls::crypto::aws_lc_rs::default_provider(),
    )))
}

/// A session store that never retains and never returns a session.
///
/// `Resumption::disabled()` is not equivalent to a freshly built
/// configuration: it also selects `Tls12Resumption::Disabled`, which suppresses
/// the TLS 1.2 session-ticket request extension that a fresh default
/// `ClientConfig` sends (`rustls` `client/hs.rs`, `prepare_resumption`). This
/// store keeps the default `Tls12Resumption::SessionIdOrTickets` — so the
/// ClientHello carries the same ticket request a fresh configuration sends —
/// while every insert is discarded and every lookup returns `None`, so no
/// later connection can resume a session an earlier one stored.
#[derive(Debug)]
struct NoRetainingSessionStore;

impl ClientSessionStore for NoRetainingSessionStore {
    fn set_kx_hint(&self, _server_name: ServerName<'static>, _group: NamedGroup) {}

    fn kx_hint(&self, _server_name: &ServerName<'_>) -> Option<NamedGroup> {
        None
    }

    fn set_tls12_session(
        &self,
        _server_name: ServerName<'static>,
        _value: Tls12ClientSessionValue,
    ) {
    }

    fn tls12_session(&self, _server_name: &ServerName<'_>) -> Option<Tls12ClientSessionValue> {
        None
    }

    fn remove_tls12_session(&self, _server_name: &ServerName<'static>) {}

    fn insert_tls13_ticket(
        &self,
        _server_name: ServerName<'static>,
        _value: Tls13ClientSessionValue,
    ) {
    }

    fn take_tls13_ticket(
        &self,
        _server_name: &ServerName<'static>,
    ) -> Option<Tls13ClientSessionValue> {
        None
    }
}

/// The resumption policy for a memoised configuration whose baseline built a
/// fresh one per call.
///
/// A fresh configuration starts with an empty session cache and is dropped after
/// the call, so it could never resume. Sharing a memoised policy with rustls'
/// default in-memory cache would add that resumption and change measured
/// handshake cost. This policy keeps the ClientHello equivalent to a fresh
/// configuration's — nothing is retained or returned, and the TLS 1.2
/// ticket-request extension is still sent — so the memoisation changes only the
/// root-store rebuild it exists for. (Per-handshake randomness still differs, as
/// it does between any two fresh configurations; the policy and extension
/// behaviour match.) See [`NoRetainingSessionStore`].
pub(crate) fn resumption_without_retention() -> rustls::client::Resumption {
    rustls::client::Resumption::store(Arc::new(NoRetainingSessionStore))
}

/// Build a client TLS configuration for one verification mode and ALPN list.
///
/// The crypto provider is selected explicitly for the reason given on
/// [`insecure_server_cert_verifier`]. `ssl_verify = false` keeps handshake
/// signatures verified and skips chain and hostname validation.
///
/// The policy depends only on `(ssl_verify, alpn_protocols)` and, for a
/// verifying policy, the process-wide trust store that
/// [`native_root_cert_store`] loads once per process from the environment (an
/// `ssl_verify = false` policy never loads it). The result is memoised per
/// thread: a transport that establishes a connection per request (or one gRPC
/// channel per target on each worker) otherwise rebuilt the provider-backed
/// configuration every time. `ssl_verify` is part of the key, so a verifying caller can never
/// receive a policy built with verification disabled.
///
/// The memoisation must not change handshake cost. Before it, every call built
/// its own configuration, so no connection could resume ACROSS separate
/// `client_config` calls. rustls keeps resumption state in an
/// interior-mutable cache, and sharing one configuration with the default
/// cache would let a later connection resume a session an earlier one stored.
/// [`resumption_without_retention`] keeps the ClientHello identical to a fresh
/// configuration's while retaining nothing.
///
/// The standing constraint: a memoised configuration retains no sessions, so a
/// channel that drops and re-dials pays a full handshake rather than resuming
/// the session its own configuration would otherwise have stored. `Reconnect`
/// clones the dial target, so a re-dial reuses this configuration and inherits
/// that behaviour. Normal requests are unaffected; only re-dials after a
/// dropped connection differ.
pub fn client_config(ssl_verify: bool, alpn_protocols: Vec<Vec<u8>>) -> Arc<rustls::ClientConfig> {
    let cached = CLIENT_CONFIGS.with(|cache| {
        cache
            .borrow()
            .iter()
            .find(|cached| cached.matches(ssl_verify, &alpn_protocols))
            .map(|cached| Arc::clone(&cached.config))
    });
    if let Some(config) = cached {
        return config;
    }
    let config = build_client_config(ssl_verify, alpn_protocols.clone());
    CLIENT_CONFIGS.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.len() < MAX_CACHED_CLIENT_CONFIGS {
            cache.push(CachedClientConfig {
                ssl_verify,
                alpn_protocols,
                config: Arc::clone(&config),
            });
        }
    });
    config
}

/// Most TLS policies memoised per thread. A build is a handful of calls, so the
/// bound only keeps a caller introducing a new ALPN list per connection from
/// growing the cache without limit.
const MAX_CACHED_CLIENT_CONFIGS: usize = 8;

/// One memoised client policy and the exact inputs it was built from.
struct CachedClientConfig {
    ssl_verify: bool,
    alpn_protocols: Vec<Vec<u8>>,
    config: Arc<rustls::ClientConfig>,
}

impl CachedClientConfig {
    fn matches(&self, ssl_verify: bool, alpn_protocols: &[Vec<u8>]) -> bool {
        self.ssl_verify == ssl_verify && self.alpn_protocols.as_slice() == alpn_protocols
    }
}

thread_local! {
    /// Immutable client policies already built on this thread, keyed by their
    /// exact policy inputs. Callers only ever receive an `Arc`, and no cached
    /// policy retains or returns a resumption session, so sharing one instance
    /// cannot change what is negotiated or how much handshake work a connection
    /// does.
    static CLIENT_CONFIGS: RefCell<Vec<CachedClientConfig>> = const { RefCell::new(Vec::new()) };
}

#[expect(
    clippy::expect_used,
    reason = "invariant: the aws-lc provider supports rustls' safe default protocol versions"
)]
fn build_client_config(
    ssl_verify: bool,
    alpn_protocols: Vec<Vec<u8>>,
) -> Arc<rustls::ClientConfig> {
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    // The opt-out verifier never consults trust anchors, so it neither loads
    // the native store (blocking I/O) nor warns about a store it will not use.
    let roots = if ssl_verify {
        native_root_cert_store()
    } else {
        Arc::new(rustls::RootCertStore::empty())
    };
    let mut config = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .expect("aws-lc supports rustls safe default protocol versions")
        .with_root_certificates(roots)
        .with_no_client_auth();
    if !ssl_verify {
        config
            .dangerous()
            .set_certificate_verifier(insecure_server_cert_verifier());
    }
    // The memoised configuration is shared by every connection on this thread.
    // rustls' session-resumption cache is interior-mutable, so a shared policy
    // would let a later connection resume a session an earlier one stored. A
    // freshly built policy never resumed anything, and benchmark handshake cost
    // must stay comparable, so resumption is made impossible without changing
    // the ClientHello.
    config.resumption = resumption_without_retention();
    config.alpn_protocols = alpn_protocols;
    Arc::new(config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;
    use rustls::pki_types::{CertificateDer, pem::PemObject};

    // Self-signed private test CA from tokio-rustls's public test fixture.
    const PRIVATE_CA: &str = r#"-----BEGIN CERTIFICATE-----
MIIBiTCCATCgAwIBAgIUHWiVYIvMMWoZEFYvSz46COf2FqowCgYIKoZIzj0EAwIw
HTEbMBkGA1UEAwwSUnVzdGxzIFJvYnVzdCBSb290MCAXDTc1MDEwMTAwMDAwMFoY
DzQwOTYwMTAxMDAwMDAwWjAmMSQwIgYDVQQDDBtSdXN0bHMgUm9idXN0IFJvb3Qg
LSBSdW5nIDIwWTATBgcqhkjOPQIBBggqhkjOPQMBBwNCAATAOCcBD7dXjmAZ3te5
D47cCJ9ec93PWv7BKYIL826CJsKfXQOGrBTthLm77hXLhHu6uv8E5QXNLZpfowLQ
Do1ao0MwQTAPBgNVHQ8BAf8EBQMDB4QAMB0GA1UdDgQWBBRdza76r11Ok9vRmlg6
Nn/wL/N+jTAPBgNVHRMBAf8EBTADAQH/MAoGCCqGSM49BAMCA0cAMEQCIFmZrXeK
hnfkahocvkhhNT3cDv1LWf6WBoFaCiBwZXFPAiARaKRiSCMG7PCHmSqFe82TBVmL
odHGogAVax1Dh/aYAA==
-----END CERTIFICATE-----
"#;

    #[test]
    fn native_root_cert_store_honors_ssl_cert_file() {
        let directory = tempfile::tempdir().unwrap();
        let bundle = directory.path().join("private-ca.pem");
        std::fs::write(&bundle, PRIVATE_CA).unwrap();
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::native_root_cert_store_honors_ssl_cert_file"
            ),
            &[("SSL_CERT_FILE", bundle.to_str()), ("SSL_CERT_DIR", None)],
        ) {
            return;
        }

        let mut expected = rustls::RootCertStore::empty();
        expected
            .add(CertificateDer::from_pem_slice(PRIVATE_CA.as_bytes()).unwrap())
            .unwrap();
        let actual = native_root_cert_store();
        assert_eq!(actual.roots.as_slice(), expected.roots.as_slice());
    }

    #[test]
    fn empty_native_root_override_has_no_webpki_fallback() {
        let directory = tempfile::tempdir().unwrap();
        let bundle = directory.path().join("empty-ca.pem");
        std::fs::write(&bundle, "").unwrap();
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::empty_native_root_override_has_no_webpki_fallback"
            ),
            &[("SSL_CERT_FILE", bundle.to_str()), ("SSL_CERT_DIR", None)],
        ) {
            return;
        }

        assert!(native_root_cert_store().is_empty());
    }

    #[test]
    fn default_native_root_store_is_not_empty() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(module_path!(), "::default_native_root_store_is_not_empty"),
            &[("SSL_CERT_FILE", None), ("SSL_CERT_DIR", None)],
        ) {
            return;
        }
        assert!(!native_root_cert_store().is_empty());
    }

    #[test]
    fn missing_ssl_cert_file_has_no_fallback() {
        let directory = tempfile::tempdir().unwrap();
        let missing = directory.path().join("missing.pem");
        if aiperf_test_support::isolation::ran_in_child(
            concat!(module_path!(), "::missing_ssl_cert_file_has_no_fallback"),
            &[("SSL_CERT_FILE", missing.to_str()), ("SSL_CERT_DIR", None)],
        ) {
            return;
        }
        assert!(native_root_cert_store().is_empty());
    }

    /// A FIFO named by `SSL_CERT_FILE` must neither block the loader waiting
    /// for a writer nor be read: it selects no roots, with no fallback.
    #[cfg(unix)]
    #[test]
    fn fifo_ssl_cert_file_is_refused_without_blocking() {
        let directory = tempfile::tempdir().unwrap();
        let fifo = directory.path().join("trust.fifo");
        let c_path = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
        // SAFETY: `c_path` is a valid NUL-terminated path for the call.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::fifo_ssl_cert_file_is_refused_without_blocking"
            ),
            &[("SSL_CERT_FILE", fifo.to_str()), ("SSL_CERT_DIR", None)],
        ) {
            return;
        }
        assert!(native_root_cert_store().is_empty());
    }

    /// The warning for an unusable override names the variable to fix and
    /// never the path it holds.
    #[test]
    fn unusable_override_warning_names_the_variable_not_the_path() {
        let directory = tempfile::tempdir().unwrap();
        let missing = directory.path().join("missing-trust-canary.pem");
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::unusable_override_warning_names_the_variable_not_the_path"
            ),
            &[("SSL_CERT_FILE", missing.to_str()), ("SSL_CERT_DIR", None)],
        ) {
            return;
        }
        #[derive(Clone, Default)]
        struct Captured(Arc<std::sync::Mutex<Vec<u8>>>);
        impl std::io::Write for Captured {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let captured = Captured::default();
        let output = Arc::clone(&captured.0);
        let subscriber = tracing_subscriber::fmt()
            .without_time()
            .with_ansi(false)
            .with_writer(move || captured.clone())
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            assert!(native_root_cert_store().is_empty());
        });
        let output = String::from_utf8(output.lock().unwrap().clone()).unwrap();
        assert!(
            output.contains("some trust entries from SSL_CERT_FILE could not be loaded"),
            "{output}"
        );
        assert!(
            output.contains("SSL_CERT_FILE contains no usable CA certificates"),
            "{output}"
        );
        assert!(!output.contains("missing-trust-canary"), "{output}");
    }

    #[test]
    fn trust_source_names_each_selection() {
        assert_eq!(
            TrustSource::selected(false, false).label(),
            "the platform default trust store"
        );
        assert_eq!(TrustSource::selected(true, false).label(), "SSL_CERT_FILE");
        assert_eq!(TrustSource::selected(false, true).label(), "SSL_CERT_DIR");
        assert_eq!(
            TrustSource::selected(true, true).label(),
            "SSL_CERT_FILE and SSL_CERT_DIR"
        );
    }

    /// `ssl_verify = false` never consults trust anchors, so building that
    /// policy must not load (or warn about) the process trust store. The
    /// bundle is emptied after the insecure build: a store loaded by that build
    /// would still hold the private CA, one loaded afterwards cannot.
    #[test]
    fn insecure_policy_does_not_load_the_trust_store() {
        let directory = tempfile::tempdir().unwrap();
        let bundle = directory.path().join("private-ca.pem");
        std::fs::write(&bundle, PRIVATE_CA).unwrap();
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::insecure_policy_does_not_load_the_trust_store"
            ),
            &[("SSL_CERT_FILE", bundle.to_str()), ("SSL_CERT_DIR", None)],
        ) {
            return;
        }
        let selected = crate::env::read_raw_os(SSL_CERT_FILE_ENV).expect("child trust override");
        let _insecure = build_client_config(false, Vec::new());
        std::fs::write(&selected, "").unwrap();
        assert!(native_root_cert_store().is_empty());
    }

    /// CA hash directories are symlink farms (`c_rehash` links `<hash>.0` to
    /// the certificate file), so a symlinked hash entry must still load.
    #[cfg(unix)]
    #[test]
    fn ssl_cert_dir_follows_a_symlinked_hash_entry() {
        let directory = tempfile::tempdir().unwrap();
        let certificate = directory.path().join("private-ca.pem");
        std::fs::write(&certificate, PRIVATE_CA).unwrap();
        let der = CertificateDer::from_pem_slice(PRIVATE_CA.as_bytes()).unwrap();
        let hashed = directory.path().join(format!(
            "{:08x}.0",
            openssl_subject_hash(der.as_ref()).unwrap()
        ));
        std::os::unix::fs::symlink(&certificate, &hashed).unwrap();
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::ssl_cert_dir_follows_a_symlinked_hash_entry"
            ),
            &[
                ("SSL_CERT_FILE", None),
                ("SSL_CERT_DIR", directory.path().to_str()),
            ],
        ) {
            return;
        }
        let mut expected = rustls::RootCertStore::empty();
        expected.add(der).unwrap();
        assert_eq!(
            native_root_cert_store().roots.as_slice(),
            expected.roots.as_slice()
        );
    }

    /// A non-canonical `<hash>.00` is not an OpenSSL entry and must not shadow
    /// the canonical `<hash>.0` that `read_dir` order may list after it.
    #[test]
    fn non_canonical_hash_index_does_not_shadow_the_canonical_entry() {
        let directory = tempfile::tempdir().unwrap();
        let der = CertificateDer::from_pem_slice(PRIVATE_CA.as_bytes()).unwrap();
        let hash = format!("{:08x}", openssl_subject_hash(der.as_ref()).unwrap());
        std::fs::write(directory.path().join(format!("{hash}.0")), PRIVATE_CA).unwrap();
        std::fs::write(
            directory.path().join(format!("{hash}.00")),
            "not a certificate",
        )
        .unwrap();
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::non_canonical_hash_index_does_not_shadow_the_canonical_entry"
            ),
            &[
                ("SSL_CERT_FILE", None),
                ("SSL_CERT_DIR", directory.path().to_str()),
            ],
        ) {
            return;
        }
        let mut expected = rustls::RootCertStore::empty();
        expected.add(der).unwrap();
        assert_eq!(
            native_root_cert_store().roots.as_slice(),
            expected.roots.as_slice()
        );
    }

    /// A bundle file and a hash directory that publish the same root must load
    /// it once, as OpenSSL's store keeps one copy.
    #[test]
    fn overlapping_bundle_and_hash_directory_load_each_root_once() {
        let directory = tempfile::tempdir().unwrap();
        let bundle = directory.path().join("bundle.pem");
        std::fs::write(&bundle, PRIVATE_CA).unwrap();
        let hashed = directory.path().join("hashed");
        std::fs::create_dir(&hashed).unwrap();
        let der = CertificateDer::from_pem_slice(PRIVATE_CA.as_bytes()).unwrap();
        let hash = openssl_subject_hash(der.as_ref()).unwrap();
        std::fs::write(hashed.join(format!("{hash:08x}.0")), PRIVATE_CA).unwrap();
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::overlapping_bundle_and_hash_directory_load_each_root_once"
            ),
            &[
                ("SSL_CERT_FILE", bundle.to_str()),
                ("SSL_CERT_DIR", hashed.to_str()),
            ],
        ) {
            return;
        }
        let mut expected = rustls::RootCertStore::empty();
        expected.add(der).unwrap();
        assert_eq!(
            native_root_cert_store().roots.as_slice(),
            expected.roots.as_slice()
        );
    }

    #[test]
    fn malformed_ssl_cert_file_has_no_fallback() {
        let directory = tempfile::tempdir().unwrap();
        let malformed = directory.path().join("malformed.pem");
        std::fs::write(&malformed, b"not a PEM certificate").unwrap();
        if aiperf_test_support::isolation::ran_in_child(
            concat!(module_path!(), "::malformed_ssl_cert_file_has_no_fallback"),
            &[
                ("SSL_CERT_FILE", malformed.to_str()),
                ("SSL_CERT_DIR", None),
            ],
        ) {
            return;
        }
        assert!(native_root_cert_store().is_empty());
    }

    #[test]
    fn partly_malformed_ssl_cert_file_loads_no_anchors() {
        let directory = tempfile::tempdir().unwrap();
        let bundle = directory.path().join("mixed.pem");
        std::fs::write(
            &bundle,
            format!("{PRIVATE_CA}\n-----BEGIN CERTIFICATE-----\nAA==\n-----END CERTIFICATE-----\n"),
        )
        .unwrap();
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::partly_malformed_ssl_cert_file_loads_no_anchors"
            ),
            &[("SSL_CERT_FILE", bundle.to_str()), ("SSL_CERT_DIR", None)],
        ) {
            return;
        }
        assert!(
            native_root_cert_store().is_empty(),
            "a valid certificate must not mask a corrupt certificate later in the same file"
        );
    }

    fn mutate_private_ca_name(name: &[u8], mutate: impl FnOnce(&mut [u8])) -> String {
        let mut der = CertificateDer::from_pem_slice(PRIVATE_CA.as_bytes())
            .unwrap()
            .as_ref()
            .to_vec();
        let start = der
            .windows(name.len())
            .position(|window| window == name)
            .expect("test certificate contains the selected X.501 name");
        mutate(&mut der[start..start + name.len()]);
        format!(
            "-----BEGIN CERTIFICATE-----\n{}\n-----END CERTIFICATE-----\n",
            base64::engine::general_purpose::STANDARD.encode(der)
        )
    }

    fn private_ca_with_invalid_utf8(name: &[u8]) -> String {
        mutate_private_ca_name(name, |value| {
            let last = value.len() - 1;
            value[last] = 0xff;
        })
    }

    fn private_ca_with_subject_tag(tag: u8) -> String {
        mutate_private_ca_name(b"\x0c\x1bRustls Robust Root - Rung 2", |value| {
            value[0] = tag;
        })
    }

    fn assert_invalid_name_rejects_whole_bundle(test_name: &str, invalid_certificate: String) {
        let directory = tempfile::tempdir().unwrap();
        let bundle = directory.path().join("mixed-invalid-name.pem");
        std::fs::write(&bundle, format!("{PRIVATE_CA}\n{invalid_certificate}")).unwrap();
        if aiperf_test_support::isolation::ran_in_child(
            test_name,
            &[("SSL_CERT_FILE", bundle.to_str()), ("SSL_CERT_DIR", None)],
        ) {
            return;
        }
        assert!(
            native_root_cert_store().is_empty(),
            "a valid prefix must not mask an X.501 name OpenSSL cannot decode"
        );
    }

    #[test]
    fn openssl_invalid_utf8_subject_rejects_whole_bundle() {
        assert_invalid_name_rejects_whole_bundle(
            concat!(
                module_path!(),
                "::openssl_invalid_utf8_subject_rejects_whole_bundle"
            ),
            private_ca_with_invalid_utf8(b"\x0c\x1bRustls Robust Root - Rung 2"),
        );
    }

    #[test]
    fn openssl_invalid_utf8_issuer_rejects_whole_bundle() {
        assert_invalid_name_rejects_whole_bundle(
            concat!(
                module_path!(),
                "::openssl_invalid_utf8_issuer_rejects_whole_bundle"
            ),
            private_ca_with_invalid_utf8(b"\x0c\x12Rustls Robust Root"),
        );
    }

    #[test]
    fn openssl_visible_string_subject_rejects_whole_bundle() {
        assert_invalid_name_rejects_whole_bundle(
            concat!(
                module_path!(),
                "::openssl_visible_string_subject_rejects_whole_bundle"
            ),
            private_ca_with_subject_tag(0x1a), // VisibleString
        );
    }

    fn assert_tagged_subject_bundle_loads_both_anchors(test_name: &str, tag: u8) {
        let directory = tempfile::tempdir().unwrap();
        let bundle = directory.path().join("accepted-name-tag.pem");
        std::fs::write(
            &bundle,
            format!("{PRIVATE_CA}\n{}", private_ca_with_subject_tag(tag)),
        )
        .unwrap();
        if aiperf_test_support::isolation::ran_in_child(
            test_name,
            &[("SSL_CERT_FILE", bundle.to_str()), ("SSL_CERT_DIR", None)],
        ) {
            return;
        }
        assert_eq!(
            native_root_cert_store().len(),
            2,
            "an OpenSSL-admitted name tag must preserve both bundle anchors"
        );
    }

    #[test]
    fn openssl_printable_string_subject_bundle_loads_both_anchors() {
        assert_tagged_subject_bundle_loads_both_anchors(
            concat!(
                module_path!(),
                "::openssl_printable_string_subject_bundle_loads_both_anchors"
            ),
            0x13, // PrintableString
        );
    }

    #[test]
    fn openssl_ia5_string_subject_bundle_loads_both_anchors() {
        assert_tagged_subject_bundle_loads_both_anchors(
            concat!(
                module_path!(),
                "::openssl_ia5_string_subject_bundle_loads_both_anchors"
            ),
            0x16, // IA5String
        );
    }

    fn assert_empty_ssl_cert_dir_override(test_name: &str, value: &str) {
        if aiperf_test_support::isolation::ran_in_child(
            test_name,
            &[("SSL_CERT_FILE", None), ("SSL_CERT_DIR", Some(value))],
        ) {
            return;
        }
        assert!(native_root_cert_store().is_empty());
    }

    #[test]
    fn empty_ssl_cert_dir_override_has_no_platform_fallback() {
        assert_empty_ssl_cert_dir_override(
            concat!(
                module_path!(),
                "::empty_ssl_cert_dir_override_has_no_platform_fallback"
            ),
            "",
        );
    }

    #[test]
    fn separator_only_ssl_cert_dir_override_has_no_platform_fallback() {
        let separators = std::env::join_paths(["", ""]).unwrap();
        assert_empty_ssl_cert_dir_override(
            concat!(
                module_path!(),
                "::separator_only_ssl_cert_dir_override_has_no_platform_fallback"
            ),
            separators.to_str().unwrap(),
        );
    }
}
