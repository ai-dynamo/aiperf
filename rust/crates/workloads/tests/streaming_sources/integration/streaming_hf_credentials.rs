// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Behavior suite for the redacted Hugging Face credential authority and its
//! loopback-safe HTTP client.
#![allow(dead_code, unused_imports)]

use std::time::Duration;

use aiperf_workloads::streaming::sources::hf_credentials::{
    HfCredentialError, HfCredentialMaterialReader, HfCredentialProvider, HfCredentialSettings,
    HfCredentialSourceDescriptor, HfHttpClientFactory, HfHttpSettings, HfProxySelection,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use url::Url;

const SECRET: &str = "hf_supersecrettokenvalue0001";
const ROTATED_SECRET: &str = "hf_supersecrettokenvalue0002";

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

fn hub_endpoint() -> Url {
    Url::parse("https://huggingface.co").expect("endpoint")
}

/// Settings that pin an environment-variable descriptor without reading it: the
/// injected reader supplies material, so no process variable is consulted.
fn pinned_settings() -> HfCredentialSettings {
    let mut settings = HfCredentialSettings::new(hub_endpoint());
    settings.authored_env_var = Some("AIPERF_TEST_HF_TOKEN".to_owned());
    settings.allow_anonymous = false;
    settings.refresh_backoff_base_ns = 1_000;
    settings.refresh_backoff_cap_ns = 1_000;
    settings
}

/// Bind one loopback listener that records the first request and answers 200.
async fn recording_listener(host: &str) -> (u16, tokio::sync::oneshot::Receiver<String>) {
    let listener = tokio::net::TcpListener::bind((host, 0))
        .await
        .expect("bind loopback listener");
    let port = listener.local_addr().expect("listener address").port();
    let (sender, receiver) = tokio::sync::oneshot::channel();
    tokio::spawn(async move {
        if let Ok((mut socket, _)) = listener.accept().await {
            let mut buffer = vec![0_u8; 4096];
            let read = socket.read(&mut buffer).await.unwrap_or(0);
            let _ = sender.send(String::from_utf8_lossy(&buffer[..read]).into_owned());
            let _ = socket
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nContent-Type: text/plain\r\n\r\nok",
                )
                .await;
            let _ = socket.flush().await;
            socket
                .shutdown()
                .await
                .expect("the complete response closes cleanly");
        }
    });
    (port, receiver)
}

// ---------------------------------------------------------------------------
// Source identity
// ---------------------------------------------------------------------------

#[test]
fn descriptor_change_produces_a_different_source_id() {
    let host = "huggingface.co";
    let ids = [
        HfCredentialSourceDescriptor::anonymous(host).source_id(),
        HfCredentialSourceDescriptor::environment("HF_TOKEN", host).source_id(),
        HfCredentialSourceDescriptor::environment("OTHER_TOKEN", host).source_id(),
        HfCredentialSourceDescriptor::token_file("/etc/hf/token", host).source_id(),
        HfCredentialSourceDescriptor::token_file("/etc/hf/other", host).source_id(),
        HfCredentialSourceDescriptor::environment("HF_TOKEN", "hub.internal").source_id(),
    ];
    for (index, left) in ids.iter().enumerate() {
        for right in &ids[index + 1..] {
            assert_ne!(left.as_bytes(), right.as_bytes());
        }
    }
    assert_eq!(
        HfCredentialSourceDescriptor::environment("HF_TOKEN", host)
            .source_id()
            .short_hex()
            .len(),
        16
    );
}

// ---------------------------------------------------------------------------
// HTTP client
// ---------------------------------------------------------------------------

#[test]
fn explicit_proxy_wins_and_its_authorization_is_never_rendered() {
    let mut settings = HfHttpSettings::new(hub_endpoint());
    settings.proxy = Some("http://proxyuser:sekritproxypass@proxy.example:3128".to_owned());
    settings.proxy_from_env = false;
    let factory = HfHttpClientFactory::resolve(&settings).expect("factory");

    assert_eq!(factory.proxy_selection(), HfProxySelection::Explicit);
    assert_eq!(factory.endpoint_host(), "huggingface.co");
    let rendering = format!("{factory:?}");
    assert!(!rendering.contains("sekritproxypass"), "{rendering}");
    assert!(!rendering.contains("proxyuser"), "{rendering}");
    assert!(rendering.contains("explicit"), "{rendering}");

    let mut invalid = HfHttpSettings::new(hub_endpoint());
    invalid.proxy = Some("not a url".to_owned());
    assert_eq!(
        HfHttpClientFactory::resolve(&invalid).unwrap_err(),
        HfCredentialError::InvalidSettings
    );
}
