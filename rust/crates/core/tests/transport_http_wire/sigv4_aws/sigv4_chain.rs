// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The installed AWS SDK credential chain end to end through `HttpTransport`:
//! profile-scoped file credentials resolve and sign, and an unknown profile
//! fails closed before anything is sent. These exercise the real `aws-config`
//! load this crate installs, so each runs in a fresh child process with a
//! scripted AWS environment.

use std::rc::Rc;
use std::time::Duration;

use aiperf_core::clock::SimClock;
use aiperf_core::clock::UtcMonotonicAnchor;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::sigv4::SigV4Request;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use bytes::Bytes;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

fn set_aws_environment(variables: &[(&str, Option<std::ffi::OsString>)]) {
    for (name, value) in variables {
        // SAFETY: callers run alone in a child process, before starting the runtime.
        unsafe {
            match value {
                Some(value) => std::env::set_var(name, value),
                None => std::env::remove_var(name),
            }
        }
    }
}

/// Accept one HTTP request, answer a bare 200, and return the raw request.
async fn accept_one_request(listener: tokio::net::TcpListener) -> String {
    let (mut stream, _) = listener.accept().await.unwrap();
    let mut request = Vec::new();
    loop {
        let mut chunk = [0_u8; 1024];
        let read = stream.read(&mut chunk).await.unwrap();
        if read == 0 {
            break;
        }
        request.extend_from_slice(&chunk[..read]);
        if request.windows(4).any(|window| window == b"\r\n\r\n") {
            break;
        }
    }
    stream
        .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
        .await
        .unwrap();
    String::from_utf8(request).unwrap()
}

#[test]
fn authored_profile_loads_profile_credentials_without_ambient_profile_env() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::authored_profile_loads_profile_credentials_without_ambient_profile_env"
        ),
        &[],
    ) {
        return;
    }
    aiperf_core::transport_http_wire::sigv4_aws::install();

    let directory = tempfile::tempdir().unwrap();
    let config_path = directory.path().join("config");
    let credentials_path = directory.path().join("credentials");
    std::fs::write(
        &config_path,
        "[profile aiperf-explicit]\nregion = eu-west-1\n",
    )
    .unwrap();
    std::fs::write(
        &credentials_path,
        "[aiperf-explicit]\naws_access_key_id = AKIDEXAMPLE\naws_secret_access_key = wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY\n",
    )
    .unwrap();
    set_aws_environment(&[
        ("AWS_CONFIG_FILE", Some(config_path.into_os_string())),
        (
            "AWS_SHARED_CREDENTIALS_FILE",
            Some(credentials_path.into_os_string()),
        ),
        ("AWS_PROFILE", None),
        ("AWS_REGION", None),
        ("AWS_DEFAULT_REGION", None),
        ("AWS_ACCESS_KEY_ID", None),
        ("AWS_SECRET_ACCESS_KEY", None),
        ("AWS_SESSION_TOKEN", None),
        ("AWS_EC2_METADATA_DISABLED", Some("true".into())),
    ]);

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(accept_one_request(listener));

        let anchor =
            UtcMonotonicAnchor::new(1_440_938_160_000_000_000, 0, 0).expect("valid anchor");
        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default())
            .with_sigv4_utc_anchor(anchor);
        let config = RequestConfig::new(format!("http://{address}/invocations")).sigv4(
            SigV4Request::explicit("eu-west-1", "sagemaker", Some("aiperf-explicit".to_owned()))
                .unwrap(),
        );
        let record = transport
            .send_request_bytes(&config, Bytes::from_static(b"{}"), false, |_| {})
            .await;

        assert_eq!(record.status, Some(200), "{:?}", record.error);
        let request = server.await.unwrap();
        assert!(
            request.contains("Credential=AKIDEXAMPLE/20150830/eu-west-1/sagemaker/aws4_request"),
            "{request}"
        );
        assert!(
            request.contains("X-Amz-Date: 20150830T123600Z"),
            "{request}"
        );
    });
}

#[test]
fn unknown_profile_fails_closed_without_sending() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::unknown_profile_fails_closed_without_sending"
        ),
        &[],
    ) {
        return;
    }
    aiperf_core::transport_http_wire::sigv4_aws::install();

    let directory = tempfile::tempdir().unwrap();
    let config_path = directory.path().join("config");
    let credentials_path = directory.path().join("credentials");
    std::fs::write(
        &config_path,
        "[profile aiperf-explicit]\nregion = eu-west-1\n",
    )
    .unwrap();
    std::fs::write(
        &credentials_path,
        "[aiperf-explicit]\naws_access_key_id = AKIDEXAMPLE\naws_secret_access_key = wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY\n",
    )
    .unwrap();
    set_aws_environment(&[
        ("AWS_CONFIG_FILE", Some(config_path.into_os_string())),
        (
            "AWS_SHARED_CREDENTIALS_FILE",
            Some(credentials_path.into_os_string()),
        ),
        ("AWS_PROFILE", None),
        ("AWS_REGION", None),
        ("AWS_DEFAULT_REGION", None),
        ("AWS_ACCESS_KEY_ID", None),
        ("AWS_SECRET_ACCESS_KEY", None),
        ("AWS_SESSION_TOKEN", None),
        ("AWS_EC2_METADATA_DISABLED", Some("true".into())),
    ]);

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let accepted = tokio::spawn(async move {
            tokio::time::timeout(Duration::from_millis(300), listener.accept())
                .await
                .is_ok()
        });

        let anchor =
            UtcMonotonicAnchor::new(1_440_938_160_000_000_000, 0, 0).expect("valid anchor");
        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default())
            .with_sigv4_utc_anchor(anchor);
        let config = RequestConfig::new(format!("http://{address}/invocations")).sigv4(
            SigV4Request::explicit("eu-west-1", "sagemaker", Some("does-not-exist".to_owned()))
                .unwrap(),
        );
        let record = transport
            .send_request_bytes(&config, Bytes::from_static(b"{}"), false, |_| {})
            .await;

        assert_eq!(record.status, None);
        let error = format!("{:?}", record.error);
        assert!(error.contains("credential"), "{error}");
        assert!(!accepted.await.unwrap());
    });
}
