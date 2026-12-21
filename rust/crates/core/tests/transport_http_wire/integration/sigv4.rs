// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::rc::Rc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use aiperf_core::clock::SimClock;
use aiperf_core::clock::UtcMonotonicAnchor;
use aiperf_core::transport_http_wire::client::wire_headers::{WireHeaders, WireName};
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::sigv4::{
    SigV4Credentials, SigV4Request, SigV4Scope, sign_request,
};
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use bytes::Bytes;
use http::{HeaderValue, Method};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use url::Url;

const ACCESS_KEY: &str = "AKIDEXAMPLE";
const SECRET_KEY: &str = "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY";

fn aws_example_time() -> SystemTime {
    UNIX_EPOCH + Duration::from_secs(1_440_938_160)
}

/// The instant the botocore S3 reference vectors were signed at
/// (`2026-01-01T00:00:00Z`).
fn s3_vector_time() -> SystemTime {
    UNIX_EPOCH + Duration::from_secs(1_767_225_600)
}

fn credentials(session_token: Option<&str>) -> SigV4Credentials {
    SigV4Credentials::new(
        ACCESS_KEY,
        SECRET_KEY,
        session_token.map(str::to_owned),
        None,
    )
    .expect("valid fixture credentials")
}

#[test]
fn fixed_clock_matches_the_aws_iam_documentation_vector() {
    let url = Url::parse("https://iam.amazonaws.com/?Action=ListUsers&Version=2010-05-08").unwrap();
    let mut headers = WireHeaders::new();
    headers.insert(
        WireName::parse("Content-Type").unwrap(),
        HeaderValue::from_static("application/x-www-form-urlencoded; charset=utf-8"),
    );

    sign_request(
        &Method::GET,
        &url,
        &mut headers,
        &[],
        &SigV4Scope::new("us-east-1", "iam").unwrap(),
        &credentials(None),
        aws_example_time(),
    )
    .unwrap();
    let spellings: Vec<_> = headers
        .entries()
        .map(|(name, _)| String::from_utf8_lossy(name.spelling()).into_owned())
        .collect();
    // botocore's `SigV4Auth` spellings, appended after the composed headers.
    assert_eq!(spellings, ["Content-Type", "X-Amz-Date", "Authorization"]);
    let headers = headers.to_header_map();

    assert_eq!(
        headers["authorization"].to_str().unwrap(),
        "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/iam/aws4_request, SignedHeaders=content-type;host;x-amz-date, Signature=5d672d79c15b13162d9279b0855cfba6789a8edb4c82c400e06b5924a6f2b5d7"
    );
    assert_eq!(headers["x-amz-date"], "20150830T123600Z");
    assert!(headers["authorization"].is_sensitive());
}

/// S3's canonical request takes the request path as already encoded once and
/// does not normalize it, so the S3 style must reproduce botocore's
/// `S3SigV4Auth` signature exactly — including for a key that needs
/// percent-encoding, where the generic style diverges.
#[test]
fn s3_style_matches_botocore_s3_sigv4_auth() {
    // Reference vectors computed with botocore 1.43.123:
    //   signer = S3SigV4Auth(Credentials("AKIDEXAMPLE", SECRET_KEY), "s3", "us-east-1")
    //   AWSRequest(method="GET", url=<below>), add_auth() frozen at 2026-01-01T00:00:00Z
    // `X-Amz-Content-SHA256` is the empty-body digest botocore's S3 signer adds.
    const EMPTY_SHA256: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
    let sign = |scope: &SigV4Scope, url: &str| {
        let url = Url::parse(url).unwrap();
        let mut headers = WireHeaders::new();
        headers.insert(
            WireName::parse("X-Amz-Content-SHA256").unwrap(),
            HeaderValue::from_static(EMPTY_SHA256),
        );
        sign_request(
            &Method::GET,
            &url,
            &mut headers,
            &[],
            scope,
            &credentials(None),
            s3_vector_time(),
        )
        .unwrap();
        headers.to_header_map()["authorization"]
            .to_str()
            .unwrap()
            .to_owned()
    };
    let s3 = SigV4Scope::s3("us-east-1").unwrap();
    let generic = SigV4Scope::new("us-east-1", "s3").unwrap();

    assert_eq!(
        sign(
            &s3,
            "https://my-bucket.s3.amazonaws.com/traces/chat.jsonl?versionId=v1"
        ),
        "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20260101/us-east-1/s3/aws4_request, \
         SignedHeaders=host;x-amz-content-sha256;x-amz-date, \
         Signature=8b0fefafe9b1c0b6fa02b75536e0aa28e7ad00133bb3cd16eb2fea6447ce6c0e"
    );
    assert_eq!(
        sign(
            &s3,
            "https://my-bucket.s3.amazonaws.com/traces/chat%202026.jsonl"
        ),
        "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20260101/us-east-1/s3/aws4_request, \
         SignedHeaders=host;x-amz-content-sha256;x-amz-date, \
         Signature=35b540d5b92666fd513db21c504e53b95c63593e83c69fae3e486e0ed058cac4"
    );
    // The generic style re-encodes `%` and normalizes the path, so it cannot
    // stand in for S3 on a key that needs encoding.
    assert_ne!(
        sign(
            &s3,
            "https://my-bucket.s3.amazonaws.com/traces/chat%202026.jsonl"
        ),
        sign(
            &generic,
            "https://my-bucket.s3.amazonaws.com/traces/chat%202026.jsonl"
        )
    );
}

#[test]
fn temporary_credentials_sign_and_mark_the_session_token_sensitive() {
    let url =
        Url::parse("https://runtime.sagemaker.us-west-2.amazonaws.com/endpoints/model/invocations")
            .unwrap();
    let mut headers = WireHeaders::new();

    sign_request(
        &Method::POST,
        &url,
        &mut headers,
        br#"{"prompt":"hello"}"#,
        &SigV4Scope::new("us-west-2", "sagemaker").unwrap(),
        &credentials(Some("temporary-session-secret")),
        aws_example_time(),
    )
    .unwrap();
    let headers = headers.to_header_map();

    assert_eq!(headers["x-amz-security-token"], "temporary-session-secret");
    assert!(headers["x-amz-security-token"].is_sensitive());
    assert!(
        headers["authorization"]
            .to_str()
            .unwrap()
            .contains("x-amz-security-token")
    );
}

#[test]
fn exact_body_bytes_and_duplicate_query_values_affect_the_signature() {
    let first = Url::parse("https://example.amazonaws.com/a%2Fb?z=2&a=3&a=1&space=a%20b").unwrap();
    let reordered =
        Url::parse("https://example.amazonaws.com/a%2Fb?space=a%20b&a=1&z=2&a=3").unwrap();
    let scope = SigV4Scope::new("us-east-1", "execute-api").unwrap();

    let authorization = |url: &Url, body: &[u8]| {
        let mut headers = WireHeaders::new();
        sign_request(
            &Method::POST,
            url,
            &mut headers,
            body,
            &scope,
            &credentials(None),
            aws_example_time(),
        )
        .unwrap();
        headers.to_header_map()["authorization"]
            .to_str()
            .unwrap()
            .to_owned()
    };

    assert_eq!(
        authorization(&first, b"multipart\r\nbody"),
        authorization(&reordered, b"multipart\r\nbody")
    );
    assert_ne!(
        authorization(&first, b"multipart\r\nbody"),
        authorization(&first, b"multipart\nbody")
    );
}

#[test]
fn rejects_reserved_headers_and_expired_credentials_without_secret_text() {
    let url = Url::parse("https://runtime.sagemaker.us-east-1.amazonaws.com/").unwrap();
    let scope = SigV4Scope::new("us-east-1", "sagemaker").unwrap();
    let expired = SigV4Credentials::new(
        "SHOULD_NOT_LEAK_ACCESS",
        "SHOULD_NOT_LEAK_SECRET",
        Some("SHOULD_NOT_LEAK_TOKEN".to_owned()),
        Some(aws_example_time() - Duration::from_secs(1)),
    )
    .unwrap();
    let mut headers = WireHeaders::new();
    headers.insert(
        WireName::parse("authorization").unwrap(),
        HeaderValue::from_static("hostile"),
    );

    let error = sign_request(
        &Method::POST,
        &url,
        &mut headers,
        b"{}",
        &scope,
        &expired,
        aws_example_time(),
    )
    .unwrap_err()
    .to_string();

    assert!(
        error.contains("reserved signing header") || error.contains("expired"),
        "{error}"
    );
    for secret in [
        "SHOULD_NOT_LEAK_ACCESS",
        "SHOULD_NOT_LEAK_SECRET",
        "SHOULD_NOT_LEAK_TOKEN",
        "hostile",
    ] {
        assert!(!error.contains(secret), "{error}");
    }
    let debug = format!("{expired:?}");
    assert!(!debug.contains("SHOULD_NOT_LEAK"));
}

#[test]
fn signed_redirect_is_returned_without_forwarding_credentials() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let redirected = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .unwrap();
        let redirected_address = redirected.local_addr().unwrap();
        let redirected_attempt = tokio::spawn(async move {
            tokio::time::timeout(Duration::from_millis(300), redirected.accept())
                .await
                .is_ok()
        });

        let origin = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .unwrap();
        let origin_address = origin.local_addr().unwrap();
        let origin_request = tokio::spawn(async move {
            let (mut stream, _) = origin.accept().await.unwrap();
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
            let response = format!(
                "HTTP/1.1 302 Found\r\nLocation: http://{redirected_address}/stolen\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            stream.write_all(response.as_bytes()).await.unwrap();
            String::from_utf8(request).unwrap()
        });

        let anchor =
            UtcMonotonicAnchor::new(1_440_938_160_000_000_000, 0, 0).expect("valid fixed anchor");
        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default())
            .with_sigv4_utc_anchor(anchor)
            .with_sigv4_credentials(credentials(Some("temporary-session-secret")));
        let config = RequestConfig::new(format!(
            "http://127.0.0.1:{}/endpoints/model/invocations",
            origin_address.port()
        ))
        .sigv4(SigV4Request::explicit("us-west-2", "sagemaker", None).unwrap());
        let record = transport
            .send_request_bytes(
                &config,
                Bytes::from_static(br#"{"prompt":"hello"}"#),
                false,
                |_| {},
            )
            .await;

        let wire_request = origin_request.await.unwrap();
        assert!(wire_request.contains("Authorization: AWS4-HMAC-SHA256"));
        assert!(wire_request.contains("X-Amz-Security-Token: temporary-session-secret"));
        assert_eq!(record.status, Some(302));
        assert_eq!(record.response_headers["location"], "<redacted>");
        assert_eq!(record.request_headers["authorization"], "<redacted>");
        assert_eq!(record.request_headers["x-amz-security-token"], "<redacted>");
        assert!(!format!("{record:?}").contains("temporary-session-secret"));
        assert!(!redirected_attempt.await.unwrap());
    });
}

#[test]
fn explicit_scope_is_authoritative_over_the_request_host() {
    let request = SigV4Request::explicit("us-west-2", "sagemaker", None).unwrap();
    // The authored scope never consults the request host: with the host
    // recognizer removed, resolution takes no URL at all.
    assert_eq!(
        request.resolve_scope().unwrap(),
        SigV4Scope::new("us-west-2", "sagemaker").unwrap()
    );
    assert_eq!(request.aws_profile(), None);

    let profiled =
        SigV4Request::explicit("eu-west-1", "sagemaker", Some("bench".to_owned())).unwrap();
    assert_eq!(profiled.aws_profile(), Some("bench"));

    for (region, service) in [
        ("", "sagemaker"),
        ("us-west-2", ""),
        ("US-WEST-2", "sagemaker"),
        ("us-west-2", "SageMaker"),
    ] {
        assert!(
            SigV4Request::explicit(region, service, None).is_err(),
            "{region}/{service} must be rejected"
        );
    }
    assert!(SigV4Request::explicit("us-west-2", "sagemaker", Some("  ".to_owned())).is_err());
}

#[test]
fn explicit_sagemaker_matches_fixed_signature_vectors() {
    let url =
        Url::parse("https://runtime.sagemaker.us-west-2.amazonaws.com/endpoints/model/invocations")
            .unwrap();
    let scope = SigV4Request::explicit("us-west-2", "sagemaker", None)
        .unwrap()
        .resolve_scope()
        .unwrap();
    let signed = |credentials: &SigV4Credentials| {
        let mut headers = WireHeaders::new();
        headers.insert(
            WireName::parse("Content-Type").unwrap(),
            HeaderValue::from_static("application/json"),
        );
        sign_request(
            &Method::POST,
            &url,
            &mut headers,
            br#"{"prompt":"hello"}"#,
            &scope,
            credentials,
            aws_example_time(),
        )
        .unwrap();
        headers.to_header_map()
    };

    // Vectors computed with an independent SigV4 implementation validated
    // against the AWS IAM documentation vector above.
    let long_term = signed(&credentials(None));
    assert_eq!(
        long_term["authorization"].to_str().unwrap(),
        "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-west-2/sagemaker/aws4_request, SignedHeaders=content-type;host;x-amz-date, Signature=fb18728ab84daad4df56a6cfe2ed4fe645b218a92dbd750a0d99fac7d10f0d46"
    );

    let temporary = signed(&credentials(Some("temporary-session-secret")));
    assert_eq!(
        temporary["authorization"].to_str().unwrap(),
        "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-west-2/sagemaker/aws4_request, SignedHeaders=content-type;host;x-amz-date;x-amz-security-token, Signature=d5e7538530f4028a16952af5900dc6fdb35fb79e3392652251b4ce521d983edb"
    );
    assert_eq!(
        temporary["x-amz-security-token"],
        "temporary-session-secret"
    );
    assert!(temporary["x-amz-security-token"].is_sensitive());
}

/// An authored `aws_service` other than `sagemaker` is the credential scope
/// verbatim, so the signature must match botocore's — the signer the oracle
/// uses (`sigv4_signer.py`, `SigV4Auth(credentials,
/// service, region).add_auth(request)`).
///
/// The expected headers were produced by botocore 1.43.123 with the same
/// credentials, body, headers, and pinned timestamp (`20150830T123600Z`).
/// The same harness reproduces the `sagemaker` vector asserted by
/// `explicit_sagemaker_matches_fixed_signature_vectors`, which is what makes
/// these two vectors comparable rather than self-referential.
#[test]
fn non_sagemaker_scopes_match_the_botocore_oracle_vectors() {
    let signed = |region: &str, service: &str, url: &str| {
        let url = Url::parse(url).unwrap();
        let scope = SigV4Request::explicit(region, service, None)
            .unwrap()
            .resolve_scope()
            .unwrap();
        let mut headers = WireHeaders::new();
        headers.insert(
            WireName::parse("Content-Type").unwrap(),
            HeaderValue::from_static("application/json"),
        );
        sign_request(
            &Method::POST,
            &url,
            &mut headers,
            br#"{"prompt":"hello"}"#,
            &scope,
            &credentials(None),
            aws_example_time(),
        )
        .unwrap();
        headers
            .to_header_map()
            .get("authorization")
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned()
    };

    assert_eq!(
        signed(
            "us-east-1",
            "bedrock",
            "https://bedrock-runtime.us-east-1.amazonaws.com/model/anthropic.claude-3/converse",
        ),
        "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/bedrock/aws4_request, SignedHeaders=content-type;host;x-amz-date, Signature=4f4d25e8c3bbc8c0d055afe7b43ac50caebaaba9bdc2a5aef4e3441b99a5a369"
    );
    assert_eq!(
        signed(
            "us-east-1",
            "execute-api",
            "https://abc123.execute-api.us-east-1.amazonaws.com/prod/invoke",
        ),
        "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/execute-api/aws4_request, SignedHeaders=content-type;host;x-amz-date, Signature=27de0d2980932f6d0018ff4f249364a5365dea002ca32d64033d50cc4a077739"
    );
}
