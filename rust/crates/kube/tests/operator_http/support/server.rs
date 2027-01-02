// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A canned controller HTTP server for progress-client integration tests.
//!
//! One real `hyper` HTTP/1 server on a loopback ephemeral port, driven by a
//! route closure the test supplies. Every request's `(method, path)` is
//! recorded so tests can assert retry counts and methods. The `Hang` route
//! answer parks forever, letting the client's own clock-driven deadline fire
//! without any test-side timer.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use http_body_util::{BodyExt as _, Full};
use hyper::service::service_fn;
use hyper_util::rt::TokioIo;
use tokio::net::TcpListener;

/// What the canned server answers for a request.
pub enum Answer {
    /// `status`, headers, and a body.
    Reply(u16, Vec<(String, String)>, Vec<u8>),
    /// Never respond — the client must time out.
    Hang,
    /// `status` and headers, then one body chunk, then nothing — ever.
    /// Exercises mid-body stalls and client-side cancellation.
    PartialBody(u16, Vec<(String, String)>, Vec<u8>),
    /// Send a JSON body prefix, then wait for an explicit test-side release.
    GatedBody(Arc<BodyGate>),
}

/// Server-side accounting and release control for stalled response bodies.
pub struct BodyGate {
    /// Bodies that have started sending their prefix.
    pub entered: tokio::sync::Semaphore,
    /// One permit completes one stalled body.
    pub release: tokio::sync::Semaphore,
    active: AtomicUsize,
    /// Maximum simultaneous bodies observed by the server.
    pub peak: AtomicUsize,
}

impl BodyGate {
    /// Start with no bodies admitted or released.
    pub fn new() -> Self {
        Self {
            entered: tokio::sync::Semaphore::new(0),
            release: tokio::sync::Semaphore::new(0),
            active: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
        }
    }
}

/// Account for cancellation as well as normal completion of a gated body.
struct ActiveBody(Arc<BodyGate>);

impl Drop for ActiveBody {
    fn drop(&mut self) {
        self.0.active.fetch_sub(1, Ordering::SeqCst);
    }
}

/// A running test server.
pub struct TestServer {
    /// `http://127.0.0.1:<port>`.
    pub base_url: String,
    /// The bound port.
    pub port: u16,
    hits: Arc<Mutex<Vec<(String, String)>>>,
    task: tokio::task::JoinHandle<()>,
}

impl TestServer {
    /// Start a server whose routes are `handler(method, path)`.
    pub async fn start(handler: impl Fn(&str, &str) -> Answer + Send + Sync + 'static) -> Self {
        Self::start_with_request_headers(move |method, path, _| handler(method, path)).await
    }

    /// Start a server whose routes are `handler(method, path, headers)`, so a
    /// test can assert on the request headers the client sent.
    pub async fn start_with_request_headers(
        handler: impl Fn(&str, &str, &hyper::HeaderMap) -> Answer + Send + Sync + 'static,
    ) -> Self {
        let listener = TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("bind loopback");
        let port = listener.local_addr().expect("local addr").port();
        let hits = Arc::new(Mutex::new(Vec::new()));
        let task = {
            let hits = Arc::clone(&hits);
            let handler = Arc::new(handler);
            tokio::spawn(async move {
                loop {
                    let Ok((stream, _)) = listener.accept().await else {
                        return;
                    };
                    let hits = Arc::clone(&hits);
                    let handler = Arc::clone(&handler);
                    tokio::spawn(async move {
                        let service =
                            service_fn(move |request: hyper::Request<hyper::body::Incoming>| {
                                let handler = Arc::clone(&handler);
                                let hits = Arc::clone(&hits);
                                async move {
                                    hits.lock().expect("hits").push((
                                        request.method().to_string(),
                                        request.uri().path().to_owned(),
                                    ));
                                    let answer = handler(
                                        request.method().as_str(),
                                        request.uri().path(),
                                        request.headers(),
                                    );
                                    let (status, headers, body): (
                                        u16,
                                        Vec<(String, String)>,
                                        http_body_util::combinators::BoxBody<Bytes, std::io::Error>,
                                    ) = match answer {
                                        Answer::Reply(status, headers, body) => (
                                            status,
                                            headers,
                                            http_body_util::BodyExt::boxed(
                                                Full::new(Bytes::from(body))
                                                    .map_err(|never| match never {}),
                                            ),
                                        ),
                                        Answer::Hang => {
                                            std::future::pending::<()>().await;
                                            unreachable!("a hanging route never answers")
                                        }
                                        Answer::GatedBody(gate) => {
                                            let active =
                                                gate.active.fetch_add(1, Ordering::SeqCst) + 1;
                                            gate.peak.fetch_max(active, Ordering::SeqCst);
                                            let active_body = ActiveBody(Arc::clone(&gate));
                                            let prefix = futures::stream::once(async move {
                                                gate.entered.add_permits(1);
                                                Ok(hyper::body::Frame::data(Bytes::from_static(
                                                    b"{",
                                                )))
                                            });
                                            let suffix = futures::stream::once(async move {
                                                active_body
                                                    .0
                                                    .release
                                                    .acquire()
                                                    .await
                                                    .expect("body gate stays open")
                                                    .forget();
                                                drop(active_body);
                                                Ok(hyper::body::Frame::data(Bytes::from_static(
                                                    b"}",
                                                )))
                                            });
                                            (
                                                200,
                                                vec![(
                                                    "content-type".to_owned(),
                                                    "application/json".to_owned(),
                                                )],
                                                http_body_util::BodyExt::boxed(
                                                    http_body_util::StreamBody::new(
                                                        futures::StreamExt::chain(prefix, suffix),
                                                    ),
                                                ),
                                            )
                                        }
                                        Answer::PartialBody(status, headers, chunk) => {
                                            let (mut sender, stream) =
                                                futures::channel::mpsc::channel::<
                                                    Result<
                                                        hyper::body::Frame<Bytes>,
                                                        std::io::Error,
                                                    >,
                                                >(1);
                                            let send = sender.try_send(Ok(
                                                hyper::body::Frame::data(Bytes::from(chunk)),
                                            ));
                                            assert!(send.is_ok(), "the first chunk fits");
                                            // `pending` keeps the body open
                                            // forever after the chunk; the
                                            // sender may drop.
                                            drop(sender);
                                            (
                                                status,
                                                headers,
                                                http_body_util::BodyExt::boxed(
                                                    http_body_util::StreamBody::new(
                                                        futures::StreamExt::chain(
                                                            stream,
                                                            futures::stream::pending(),
                                                        ),
                                                    ),
                                                ),
                                            )
                                        }
                                    };
                                    let mut builder = hyper::Response::builder().status(status);
                                    for (name, value) in headers {
                                        builder = builder.header(name, value);
                                    }
                                    Ok::<_, std::convert::Infallible>(
                                        builder.body(body).expect("response"),
                                    )
                                }
                            });
                        let _ = hyper::server::conn::http1::Builder::new()
                            .serve_connection(TokioIo::new(stream), service)
                            .await;
                    });
                }
            })
        };
        Self {
            base_url: format!("http://127.0.0.1:{port}"),
            port,
            hits,
            task,
        }
    }

    /// How many requests the server has seen.
    pub fn hit_count(&self) -> usize {
        self.hits.lock().expect("hits").len()
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// Increment-and-read for a route-closure counter (flappy endpoints).
pub fn bump(counter: &AtomicUsize) -> usize {
    counter.fetch_add(1, Ordering::SeqCst) + 1
}
