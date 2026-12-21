// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Socket-free construction gate for the shared streaming AWS S3 client.
//!
//! Every case here exercises construction, `Debug` rendering, proxy resolution,
//! and refresh identity. None opens a socket or reaches AWS.

#![cfg(feature = "streaming-s3")]

use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_workloads::streaming::sources::aws::{
    AwsClientError, AwsClientSettings, AwsCredentialProviderAuthority, AwsCredentialSourceKind,
    AwsProxySelection, AwsS3ClientFactory, AwsSecret,
};
use aws_credential_types::provider::ProvideCredentials;

const SECRET: &str = "authored-secret-value";
const ACCESS_KEY_ID: &str = "AKIAAIPERFTESTONLY";

fn settings(endpoint: &str, proxy: AwsProxySelection) -> AwsClientSettings {
    AwsClientSettings {
        region: Some("us-east-1".to_owned()),
        endpoint_url: Some(endpoint.to_owned()),
        force_path_style: true,
        proxy,
        operation_timeout_ns: 30_000_000_000,
        connect_timeout_ns: 5_000_000_000,
    }
}

fn authority() -> Arc<AwsCredentialProviderAuthority> {
    Arc::new(AwsCredentialProviderAuthority::from_authored(
        ACCESS_KEY_ID,
        &AwsSecret::new(SECRET),
        None,
        Some("us-east-1"),
    ))
}

#[tokio::test(flavor = "current_thread")]
async fn client_factory_honors_endpoint_and_redacts_credentials() {
    let authority = authority();
    let factory = AwsS3ClientFactory::prepare(
        settings("http://127.0.0.1:9000", AwsProxySelection::Disabled),
        authority.clone(),
    )
    .await
    .expect("authored MinIO settings prepare");

    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    // `aws_sdk_s3::config::Config` exposes no `endpoint_url` getter, so the
    // authored endpoint is asserted on the retained settings the factory
    // installs into every client it builds.
    let (_client, _projection) = factory.build_client(clock);
    assert_eq!(
        factory.settings().endpoint_url.as_deref(),
        Some("http://127.0.0.1:9000")
    );
    assert!(factory.settings().force_path_style);
    assert_eq!(authority.kind(), AwsCredentialSourceKind::AuthoredStatic);

    for rendered in [format!("{factory:?}"), format!("{authority:?}")] {
        assert!(!rendered.contains(SECRET), "credential leaked: {rendered}");
        assert!(
            !rendered.contains(ACCESS_KEY_ID),
            "access key leaked: {rendered}"
        );
    }
    assert_eq!(format!("{:?}", AwsSecret::new(SECRET)), "<redacted>");
    assert_eq!(format!("{}", AwsSecret::new(SECRET)), "<redacted>");
}

#[tokio::test(flavor = "current_thread")]
async fn credential_refresh_rebuilds_client_without_changing_source_authority() {
    let authority = authority();
    let before = authority.source_id();
    let factory = AwsS3ClientFactory::prepare(
        settings("http://127.0.0.1:9000", AwsProxySelection::Disabled),
        authority.clone(),
    )
    .await
    .expect("settings prepare");

    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let (_first, _first_projection) = factory.build_client(clock.clone());
    authority.invalidate();
    let (_second, _second_projection) = factory.build_client(clock);

    assert_eq!(authority.source_id(), before);
    assert!(Arc::ptr_eq(factory.authority(), &authority));
}

/// An authored profile uses only its own profile-file chain, even when ambient
/// environment credentials and `AWS_PROFILE` select a different default. An
/// undefined authored profile fails closed, while the unauthored default chain
/// retains normal environment credential precedence.
#[test]
fn authored_profile_selects_shared_credentials_over_ambient_default() {
    const CHILD: &str = "AIPERF_AWS_AUTHORED_PROFILE_CHILD";
    const AMBIENT_ACCESS_KEY_ID: &str = "AKIAAMBIENTTESTONLY";
    const DEFAULT_ACCESS_KEY_ID: &str = "AKIADEFAULTTESTONLY";
    const BENCHMARK_ACCESS_KEY_ID: &str = "AKIABENCHMARKTESTONLY";

    if std::env::var_os(CHILD).is_none() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        let directory = std::env::temp_dir().join(format!(
            "aiperf-streaming-aws-profile-{}-{nonce}",
            std::process::id()
        ));
        std::fs::create_dir(&directory).expect("unique AWS fixture directory");
        let config_path = directory.join("config");
        let credentials_path = directory.join("credentials");
        std::fs::write(
            &config_path,
            "[default]\nregion = us-east-1\n\n[profile benchmark]\nregion = us-east-1\n",
        )
        .expect("AWS config fixture");
        std::fs::write(
            &credentials_path,
            format!(
                "[default]\naws_access_key_id = {DEFAULT_ACCESS_KEY_ID}\n\
                 aws_secret_access_key = default-test-secret\n\n\
                 [benchmark]\naws_access_key_id = {BENCHMARK_ACCESS_KEY_ID}\n\
                 aws_secret_access_key = benchmark-test-secret\n"
            ),
        )
        .expect("AWS shared-credentials fixture");

        let mut child = std::process::Command::new(std::env::current_exe().expect("test binary"));
        let module = module_path!().split_once("::").expect("qualified module").1;
        child.args([
            "--exact",
            &format!("{module}::authored_profile_selects_shared_credentials_over_ambient_default"),
            "--nocapture",
        ]);
        for key in [
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
            "AWS_PROFILE",
            "AWS_DEFAULT_PROFILE",
            "AWS_CONFIG_FILE",
            "AWS_SHARED_CREDENTIALS_FILE",
            "AWS_ROLE_ARN",
            "AWS_WEB_IDENTITY_TOKEN_FILE",
            "AWS_CONTAINER_CREDENTIALS_FULL_URI",
            "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
            "AWS_CONTAINER_AUTHORIZATION_TOKEN",
            "AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE",
        ] {
            child.env_remove(key);
        }
        let output = child
            .env(CHILD, "1")
            .env("AWS_ACCESS_KEY_ID", AMBIENT_ACCESS_KEY_ID)
            .env("AWS_SECRET_ACCESS_KEY", "ambient-test-secret")
            .env("AWS_PROFILE", "default")
            .env("AWS_CONFIG_FILE", &config_path)
            .env("AWS_SHARED_CREDENTIALS_FILE", &credentials_path)
            .env("AWS_EC2_METADATA_DISABLED", "true")
            .output()
            .expect("authored profile child executes");
        std::fs::remove_dir_all(&directory).expect("remove AWS fixture directory");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed; 0 failed"),
            "{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current-thread runtime");
    let factory = runtime
        .block_on(AwsS3ClientFactory::prepare_default_chain(
            settings("http://127.0.0.1:9000", AwsProxySelection::Disabled),
            Some("benchmark"),
        ))
        .expect("authored profile prepares");
    let credentials = runtime
        .block_on(factory.authority().provide_credentials())
        .expect("shared profile credentials resolve");
    assert_eq!(credentials.access_key_id(), BENCHMARK_ACCESS_KEY_ID);
    assert_eq!(factory.authority().kind(), AwsCredentialSourceKind::Profile);

    let missing = runtime
        .block_on(AwsS3ClientFactory::prepare_default_chain(
            settings("http://127.0.0.1:9000", AwsProxySelection::Disabled),
            Some("missing"),
        ))
        .expect("undefined authored profile prepares lazily");
    runtime
        .block_on(missing.authority().provide_credentials())
        .expect_err("undefined authored profile must not use ambient credentials");

    let default_chain = runtime
        .block_on(AwsS3ClientFactory::prepare_default_chain(
            settings("http://127.0.0.1:9000", AwsProxySelection::Disabled),
            None,
        ))
        .expect("unauthored default chain prepares");
    let ambient = runtime
        .block_on(default_chain.authority().provide_credentials())
        .expect("default chain retains environment credentials");
    assert_eq!(ambient.access_key_id(), AMBIENT_ACCESS_KEY_ID);
    assert_eq!(
        default_chain.authority().kind(),
        AwsCredentialSourceKind::DefaultChain
    );
}

#[tokio::test(flavor = "current_thread")]
async fn ambient_proxy_never_applies_to_a_loopback_endpoint() {
    // `endpoint.proxy_from_env` against http://127.0.0.1:9000 must resolve to no proxy
    // even with an ambient HTTP_PROXY set; the SDK's default HTTPS client would
    // have proxied it, which is why this module installs its own connector.
    let probe = url::Url::parse("http://127.0.0.1:9000").expect("probe parses");
    assert_eq!(
        aiperf_core::transport_sdk::proxy::ProxyConfig::from_env_for(&probe),
        Ok(None)
    );

    // The whole loopback path still prepares, with the ambient environment opted
    // into, and never fails on a proxy it must not use.
    let factory = AwsS3ClientFactory::prepare(
        settings("http://127.0.0.1:9000", AwsProxySelection::FromEnvironment),
        authority(),
    )
    .await
    .expect("loopback endpoint prepares under endpoint.proxy_from_env");
    assert!(!format!("{factory:?}").contains(SECRET));
}

/// An ambient proxy that applies to the S3 endpoint but cannot be honoured must
/// refuse preparation. Disabling the proxy there would connect straight to the
/// origin and silently bypass the configured intermediary and any egress
/// inspection it represents.
///
/// The resolver reads the process environment, so this runs in a fresh child
/// with every uppercase and lowercase proxy variable controlled.
#[test]
fn ambient_unsupported_proxy_refuses_s3_client_preparation() {
    const CHILD: &str = "AIPERF_AWS_AMBIENT_PROXY_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let mut child = std::process::Command::new(std::env::current_exe().expect("test binary"));
        let module = module_path!().split_once("::").expect("qualified module").1;
        child.args([
            "--exact",
            &format!("{module}::ambient_unsupported_proxy_refuses_s3_client_preparation"),
            "--nocapture",
        ]);
        for key in [
            "HTTPS_PROXY",
            "https_proxy",
            "HTTP_PROXY",
            "http_proxy",
            "ALL_PROXY",
            "all_proxy",
            "NO_PROXY",
            "no_proxy",
        ] {
            child.env_remove(key);
        }
        let output = child
            .env(CHILD, "1")
            .env("HTTPS_PROXY", "https://proxy.example:3128")
            .output()
            .expect("ambient proxy child executes");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed; 0 failed"),
            "{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current-thread runtime");
    // The default regional S3 endpoint is `https://`, so `HTTPS_PROXY` applies.
    let error = runtime
        .block_on(AwsS3ClientFactory::prepare(
            settings(
                "https://s3.us-east-1.amazonaws.com",
                AwsProxySelection::FromEnvironment,
            ),
            authority(),
        ))
        .expect_err("an unhonourable ambient proxy must refuse preparation");
    assert_eq!(error, AwsClientError::UnsupportedAmbientProxy);
    // The closed error carries no URL or credential by construction.
    let rendered = error.to_string();
    for leaked in ["proxy.example", "3128", SECRET] {
        assert!(!rendered.contains(leaked), "leaked {leaked:?}: {rendered}");
    }
}
