// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The engine's fetch-client port implemented over the progress client pool.
//!
//! [`crate::operator::engine::fetch_client`] defines the exact call shapes the
//! completion pipeline needs; this module binds them to [`ProgressClient`]
//! and [`ClientCache`]. The operator's startup installs the cache with
//! `crate::operator::engine::fetch_client::install_fetch_clients`.
//!
//! # The `get_progress` projection
//!
//! The handler reads the `/api/progress` payload as a raw `Value` (the
//! `connection_error` and `phases` keys). [`ProgressClient::get_progress`]
//! returns the typed [`crate::operator::http::progress_models::JobProgress`], and this
//! adapter projects it back with `serde_json::to_value`. The projection is
//! lossless for everything the Python handler could see: the Python client's
//! `_parse_progress_response` pre-filters each phase entry to the declared
//! model fields before construction, so the typed model already carries every
//! wire key the handler reads — and the `connection_error` envelope is a
//! first-class field on the model, serialized as `null` exactly when the
//! Python attribute is `None`.
//!
//! Error strings handed to [`FetchError`] pass through
//! `aiperf_core::model::exchange::redact::redact_error_detail`, matching the engine's
//! redaction convention for transport diagnostics.

use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::rc::Rc;

use crate::operator::engine::fetch_client::{
    FetchError, ResultsFetchClient, ResultsFetchClients, ResultsList,
};
use aiperf_core::model::exchange::redact::redact_error_detail;
use serde_json::Value;

use crate::operator::http::client_cache::ClientCache;
use crate::operator::http::progress_client::{DownloadError, ProgressClient, ProgressRequestError};

/// Redact a failure into the fetch surface's message contract.
fn fetch_error(error: &impl std::fmt::Display) -> FetchError {
    FetchError::other(redact_error_detail(&error.to_string()))
}

/// Redact a decode/contract failure, keeping its class: the Python callers'
/// `except` tuples never catch it, so the harvest handlers propagate it for
/// a retry rather than degrading it to a zero-file result.
fn fetch_decode_error(error: &impl std::fmt::Display) -> FetchError {
    FetchError::decode(redact_error_detail(&error.to_string()))
}

/// Redact an unavailable-listing failure, keeping its class: the file set is
/// unknown, so the harvest must not degrade it to an empty success.
fn fetch_unavailable_error(error: &impl std::fmt::Display) -> FetchError {
    FetchError::unavailable(redact_error_detail(&error.to_string()))
}

impl ResultsFetchClient for ProgressClient {
    fn get_metrics<'a>(
        &'a self,
        host: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Option<Value>, FetchError>> + 'a>> {
        Box::pin(async move {
            self.get_metrics(host)
                .await
                .map_err(|error| fetch_error(&error))
        })
    }

    fn get_results_list<'a>(
        &'a self,
        host: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<ResultsList, FetchError>> + 'a>> {
        Box::pin(async move {
            self.get_results_list(host)
                .await
                .map_err(|error| match error {
                    // The only variants `get_results_list` surfaces as `Err`:
                    // a listing that could not be obtained is explicit, and a
                    // decode/contract failure keeps its own class.
                    error @ ProgressRequestError::ListingUnavailable(..) => {
                        fetch_unavailable_error(&error)
                    }
                    error @ (ProgressRequestError::BodyDecode(..)
                    | ProgressRequestError::Parse(..)) => fetch_decode_error(&error),
                    error => fetch_error(&error),
                })
        })
    }

    fn download_all_results<'a>(
        &'a self,
        host: &'a str,
        dest_dir: &'a Path,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<String>, FetchError>> + 'a>> {
        Box::pin(async move {
            self.download_all_results(host, dest_dir, None)
                .await
                .map_err(|error| match error {
                    // The internal re-listing's decode channel; the
                    // destination `mkdir` (`OSError`) and transport failures
                    // stay `Other`, the classes the Python callers catch.
                    error @ DownloadError::ListingDecode(..) => fetch_decode_error(&error),
                    // An unavailable listing is not an empty download.
                    error @ DownloadError::ListingUnavailable(..) => {
                        fetch_unavailable_error(&error)
                    }
                    error => fetch_error(&error),
                })
        })
    }

    fn get_progress<'a>(
        &'a self,
        host: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Value, FetchError>> + 'a>> {
        Box::pin(async move {
            let progress = self
                .get_progress(host)
                .await
                .map_err(|error| fetch_error(&error))?;
            let mut value = serde_json::to_value(&progress).map_err(|error| {
                FetchError::other(format!("progress payload projection: {error}"))
            })?;
            // `JobProgress.is_complete` is a computed property on the Python
            // model — part of its public value surface — so project it into
            // the payload for value-side readers (the orphan-claim gate).
            if let Value::Object(map) = &mut value {
                map.insert(
                    "is_complete".to_owned(),
                    Value::Bool(progress.is_complete()),
                );
            }
            Ok(value)
        })
    }

    fn send_shutdown<'a>(
        &'a self,
        host: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<bool, FetchError>> + 'a>> {
        Box::pin(async move {
            ProgressClient::send_shutdown(self, host)
                .await
                .map_err(|error| fetch_error(&error))
        })
    }
}

impl ResultsFetchClients for ClientCache {
    fn acquire<'a>(
        &'a self,
        key: &'a str,
    ) -> Pin<Box<dyn Future<Output = Rc<dyn ResultsFetchClient>> + 'a>> {
        Box::pin(async move {
            let client: Rc<dyn ResultsFetchClient> = self.acquire_progress_client(key);
            client
        })
    }

    fn release<'a>(&'a self, key: &'a str) -> Pin<Box<dyn Future<Output = ()> + 'a>> {
        Box::pin(async move { self.release_progress_client(key) })
    }

    fn sidecar_client(&self) -> Rc<dyn ResultsFetchClient> {
        // The sidecar port is the recovery channel when the controller API
        // is blackholed; it bypasses the pool and the API-port URL override.
        self.fresh_client(Some(self.manifest().ports.results_sidecar))
    }

    fn close<'a>(&'a self, key: &'a str) -> Pin<Box<dyn Future<Output = ()> + 'a>> {
        Box::pin(async move { self.close_progress_client(key) })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::operator::config::OperatorConfig;
    use crate::operator::engine::clock::EngineClock;
    use crate::operator::engine::fetch_client::{
        fetch_clients, install_fetch_clients, uninstall_fetch_clients,
    };
    use crate::operator::objects::environment::ManifestEnvironment;

    use super::*;

    fn cache() -> ClientCache {
        let config = OperatorConfig::from_map(&BTreeMap::new()).expect("config");
        let manifest = ManifestEnvironment::from_map(&BTreeMap::new());
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        let clock = EngineClock::simulated(sim, 1_792_972_800_000_000_000).expect("anchor");
        ClientCache::new(clock, &config, &manifest)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn the_pool_serves_the_fetch_clients_port() {
        let cache = cache();
        let clients: Rc<dyn ResultsFetchClients> = Rc::new(cache);
        install_fetch_clients(Rc::clone(&clients));
        assert!(fetch_clients().is_some());

        // Acquire leases through the trait: both are the pooled client.
        let first = clients.acquire("ns/job").await;
        let second = clients.acquire("ns/job").await;
        assert!(
            Rc::ptr_eq(&first, &second),
            "the pool hands out the same leased client"
        );
        drop(first);
        drop(second);
        clients.release("ns/job").await;
        clients.release("ns/job").await;

        // The sidecar channel is a fresh client on the results-sidecar port.
        let _sidecar = clients.sidecar_client();

        uninstall_fetch_clients();
        assert!(fetch_clients().is_none());
    }
}
