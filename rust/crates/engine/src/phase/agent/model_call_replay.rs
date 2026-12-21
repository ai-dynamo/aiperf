// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host-side replay of model calls the transparent listener captured.
//!
//! The listener does not compute metrics. The host turns
//! each spooled exchange into an `aiperf_core::model::exchange` `RequestRecord` and hands it to
//! [`ModelCallReplay`], which drives it through the client plane's own
//! shared dispatch/reduction path: the worker sink uses the profile HTTP
//! constructor and reducers. Each tracked replay task retains its own pending
//! report outside the operation, freezes original terminal facts, and completes
//! native accounting through the shared report helpers. Per-call receipts do
//! not wait a global barrier; finalization joins the accepted replay cohort
//! before native extraction. Listener timing/count semantics come from the
//! same [`NativeMetricsObserver`], not a parallel measurement definition.

use std::collections::BTreeSet;
use std::rc::Rc;
use std::sync::Arc;

use anyhow::{Context, Result};
use uuid::Uuid;

use aiperf_core::clock::Clock;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::model::exchange::measure::RequestRecord;
use aiperf_core::model::report::export_config::ExportConfig;
use aiperf_core::model::report::export_config::GenaiPerfExportConfig;
use aiperf_core::model::report::report_output::ReportSummary;
use aiperf_results::metrics::MetricsAccumulator;
use aiperf_results::report::model::exporter::Exporter as _;
use futures::FutureExt;
use {
    aiperf_core::model::metrics::AccumulatorSummary, aiperf_core::model::metrics::MetricsConfig,
    aiperf_core::model::metrics::ModelEndpoint, aiperf_core::model::metrics::NativeReport,
    aiperf_core::model::metrics::Phase, aiperf_core::model::metrics::RunOutcome,
};
use {
    aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata,
    aiperf_results::metrics::observer::NativeMetricsCollection,
};
use {
    aiperf_core::request_execution::dispatch::IngestDemand,
    aiperf_core::request_execution::dispatch::OperationControlPolicy,
    aiperf_core::request_execution::dispatch::PendingRequestReport,
    aiperf_core::request_execution::dispatch::ReportDemand,
};
use {
    aiperf_core::request_execution::measure::begin_measured_request,
    aiperf_core::request_execution::measure::complete_request_report,
    aiperf_core::request_execution::measure::freeze_request_report,
    aiperf_core::request_execution::measure::reconcile_failed_request_report,
};
use {
    aiperf_core::request_execution::token_accounting::AuthoredInputTokenCounter,
    aiperf_core::request_execution::token_accounting::RecordTokenAccounting,
};

use aiperf_core::request_execution::dispatch::MeasuredContext;
use aiperf_results::metrics::observer::NativeMetricsObserver;
use {
    crate::request::turn_execution::prepare_transport_sink,
    aiperf_core::endpoints::PreparedEndpointTableFactory,
};
use {
    crate::transports::endpoint_binding::HttpEndpointBinding as _,
    crate::transports::endpoint_binding::MetadataHttpEndpointBinding,
};
use {
    crate::transports::http::sink::RecordReplayRequest,
    crate::transports::http::sink::TransportSink,
    crate::transports::http::sink::TransportSinkConfig,
};

use crate::phase::agent::plane::TrialEndpointTableFactory;
use aiperf_core::endpoints::profile_validation::PreparedEndpointProfile;

/// How replayed calls count tokens. The listener sees only wire bytes, so a
/// replay must name its token source; there is no silent zero.
#[derive(Clone)]
pub enum ReplayTokenAccounting {
    /// Count input and visible output text with this tokenizer, exactly as a
    /// profile run configured with the same tokenizer does.
    Tokenizer(Arc<dyn aiperf_core::model::exchange::TextTokenizer>),
    /// Use the endpoint's reported `usage` counts (`use_server_token_count`);
    /// a call whose response carries no usage keeps its counts absent.
    ServerReported,
}

impl ReplayTokenAccounting {
    /// The metrics configuration this token source implies: the profile
    /// default for a tokenizer, `use_server_token_count` for reported usage.
    /// Row projection must use it too, so the diagnostic families the
    /// profile path gates on that flag are gated the same way.
    #[must_use]
    pub fn metrics_config(&self) -> MetricsConfig {
        match self {
            Self::Tokenizer(_) => MetricsConfig::default(),
            Self::ServerReported => MetricsConfig {
                use_server_token_count: true,
                ..MetricsConfig::default()
            },
        }
    }
}

impl std::fmt::Debug for ReplayTokenAccounting {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Tokenizer(_) => "Tokenizer",
            Self::ServerReported => "ServerReported",
        })
    }
}

/// One captured model call, already rebased onto the replay clock timeline.
pub struct ReplayedModelCall<'a> {
    /// Dispatch identity assigned by the host.
    pub uuid: Uuid,
    /// The call's `X-Correlation-ID`, when the client sent one.
    pub correlation_id: Option<String>,
    /// The forwarded request body (the listener retained it completely).
    pub request_body: &'a [u8],
    /// The request path, for diagnostics.
    pub request_path: &'a str,
    /// The captured record on the replay clock's timeline.
    pub record: RequestRecord,
}

/// The client plane's measured path, opened over one endpoint profile for
/// replaying listener-captured calls.
pub struct ModelCallReplay {
    sink: Rc<TransportSink>,
    observer: Rc<NativeMetricsObserver>,
    tasks: std::cell::RefCell<Vec<tokio::task::JoinHandle<Result<()>>>>,
    issued: std::cell::RefCell<BTreeSet<Uuid>>,
    endpoint: PreparedEndpointReference,
    model: String,
    origin_ns: i64,
    tokenizer: Option<Arc<dyn aiperf_core::model::exchange::TextTokenizer>>,
    metrics: MetricsConfig,
    prepared: Rc<aiperf_core::endpoints::PreparedEndpointTable>,
    /// Request paths the endpoint profile dispatches inference to.
    model_call_paths: BTreeSet<String>,
    next_index: std::cell::Cell<usize>,
    /// The run's context-overflow matching policy, resolved once when the
    /// plane opens. It is derived from the environment and is constant for the
    /// whole replay, so rebuilding it per call only re-read the variable and
    /// re-allocated the allowlist.
    control_policy: OperationControlPolicy,
}

impl ModelCallReplay {
    /// Opens the replay plane for `profile` on `clock`, with `origin_ns` (on
    /// that clock's timeline) as relative zero.
    ///
    /// The sink is built by the profile path's worker sink constructor over
    /// the profile's prepared endpoint and client policy; nothing dials.
    pub fn open(
        profile: &PreparedEndpointProfile,
        clock: Rc<dyn Clock>,
        origin_ns: i64,
        accounting: ReplayTokenAccounting,
    ) -> Result<Self> {
        let metrics = accounting.metrics_config();
        let tokenizer = match accounting {
            ReplayTokenAccounting::Tokenizer(tokenizer) => Some(tokenizer),
            ReplayTokenAccounting::ServerReported => None,
        };
        let table_factory = TrialEndpointTableFactory {
            config: profile.profile.config.clone(),
            endpoint_id: profile.profile.endpoint_id.clone(),
        };
        let prepared = Rc::new(table_factory.prepare_worker()?);
        // The listener's record replays SSE and plain bodies; an NDJSON
        // stream would arrive as one undecodable text body, so it is refused
        // rather than measured wrong.
        let endpoint = prepared.get(EndpointKey::from_index(0))?;
        anyhow::ensure!(
            matches!(
                endpoint.response_framing(),
                aiperf_core::endpoints::ResponseFraming::Sse
            ),
            "listener replay supports SSE and non-streaming endpoints; {:?} streams NDJSON",
            endpoint.descriptor().id
        );
        let model_call_paths =
            model_call_paths(endpoint, &profile.profile.config.urls, &profile.model)?;
        let sink = prepare_transport_sink(
            clock.clone(),
            origin_ns,
            &profile.profile.config.urls,
            profile.model.clone(),
            TransportSinkConfig {
                client: profile.profile.client.clone(),
                connection_reuse: profile.profile.connection_reuse,
                session_header: profile.profile.session_header.clone(),
                session_affinity_default: true,
                content_server_base: None,
                capture_raw: false,
                trace_export: false,
            },
            Some(&table_factory),
            // Replay writes no raw artifact; only the live path reads this.
            false,
            // This plane derives its own input count from the forwarded
            // request (`Self::input_tokens`), so the sink keeps it unchanged.
            tokenizer.clone().map(|tokenizer| {
                RecordTokenAccounting::new(tokenizer, Arc::new(AuthoredInputTokenCounter))
            }),
        )?;
        let observer = NativeMetricsObserver::new(clock, origin_ns, metrics.clone());
        // Resolved once for the whole replay plane. The allowlist is an
        // environment-derived run constant: the live paced loop resolves it
        // once per run for the same reason.
        let control_policy = OperationControlPolicy {
            context_overflow_substrings:
                aiperf_workloads::agentx::scenario::context_overflow_substrings_from_environment()
                    .into(),
            classify_context_overflow:
                aiperf_workloads::agentx::scenario::is_context_overflow_response,
        };
        Ok(Self {
            sink: Rc::new(sink),
            observer: Rc::new(observer),
            tasks: std::cell::RefCell::new(Vec::new()),
            issued: std::cell::RefCell::new(BTreeSet::new()),
            endpoint: PreparedEndpointReference {
                key: EndpointKey::from_index(0),
                endpoint_id: profile.profile.endpoint_id.clone(),
            },
            model: profile.model.clone(),
            origin_ns,
            tokenizer,
            metrics,
            prepared,
            model_call_paths,
            next_index: std::cell::Cell::new(0),
            control_policy,
        })
    }

    /// Whether an exchange is an inference call of this endpoint profile:
    /// a `POST` to a path the profile dispatches to (streaming or not, any
    /// configured URL). Anything else the listener forwarded (a model
    /// listing, a health probe, a metrics scrape) is not a model call.
    #[must_use]
    pub fn is_model_call(&self, method: &str, path: &str) -> bool {
        method.eq_ignore_ascii_case("POST") && self.model_call_paths.contains(path)
    }

    /// Replays one call through the measured dispatch path.
    ///
    /// Input tokens are the tokenizer's count of the request's extracted text
    /// (the endpoint's own payload extraction) when accounting by tokenizer;
    /// the requested output length is the body's `max_completion_tokens` or
    /// `max_tokens`, marked unauthored when the body names neither.
    pub async fn replay(&self, call: ReplayedModelCall<'_>) -> Result<()> {
        let ReplayedModelCall {
            uuid,
            correlation_id,
            request_body,
            request_path,
            record,
        } = call;
        let payload = serde_json::from_slice::<serde_json::Value>(request_body).ok();
        let input_length = match (&self.tokenizer, &payload) {
            (Some(tokenizer), Some(payload)) => self.input_tokens(tokenizer.as_ref(), payload)?,
            (Some(_), None) => {
                anyhow::bail!(
                    "a replayed model call body is not JSON; its input tokens are unknown"
                )
            }
            (None, _) => 0,
        };
        let requested_output = payload.as_ref().and_then(|payload| {
            ["max_completion_tokens", "max_tokens"]
                .into_iter()
                .find_map(|key| payload.get(key).and_then(serde_json::Value::as_u64))
        });
        let index = self.next_index.get();
        self.next_index.set(index + 1);
        let context = MeasuredContext {
            credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            arrival_ns: record.start_ns.saturating_sub(self.origin_ns),
            input_length,
            requested_output_length: requested_output
                .and_then(|value| usize::try_from(value).ok())
                .unwrap_or(0),
            metadata: RequestMetricMetadata {
                request_index: Some(index),
                phase: Phase::Profiling,
                correlation_id,
                dimensions: ModelEndpoint {
                    endpoint_url: None,
                    model: Some(self.model.clone()),
                },
                // The listener has no credit-issuance phase: the call's own
                // request head is its arrival.
                has_credit_timestamp: false,
                requested_output_tokens_authored: requested_output.is_some(),
                ..RequestMetricMetadata::default()
            },
            report: ReportDemand {
                ingest: IngestDemand::None,
                raw_exchange: false,
                response_capture: false,
            },
            control_policy: self.control_policy.clone(),
        };
        // Reject invalid authoring before registering an accepted obligation.
        anyhow::ensure!(
            record.end_ns.is_some(),
            "a replayed listener record has no terminal instant"
        );
        let _ = self.prepared.get(self.endpoint.key)?;
        anyhow::ensure!(
            self.issued.borrow_mut().insert(uuid),
            "duplicate replayed model-call UUID"
        );
        let sink = self.sink.clone();
        let observer = self.observer.clone();
        let endpoint = self.endpoint.clone();
        let model = self.model.clone();
        let request_body = request_body.to_vec();
        let request_path = request_path.to_owned();
        let (completed, completion) = tokio::sync::oneshot::channel();
        // The tracked task, not this per-call waiter, owns both the operation
        // and its reporting tail. Other calls never wait a global barrier.
        let task = tokio::task::spawn_local(async move {
            let mut pending =
                PendingRequestReport::new(uuid, context.report, context.control_policy.clone());
            begin_measured_request(observer.as_ref(), uuid, &context);
            let operation = std::panic::AssertUnwindSafe(sink.replay_record(
                observer.as_ref(),
                RecordReplayRequest {
                    uuid,
                    endpoint: &endpoint,
                    model: &model,
                    request_body: Some(&request_body),
                    request_path: &request_path,
                    record,
                },
                input_length,
                &mut pending,
            ))
            .catch_unwind()
            .await;
            let operation = operation
                .map_err(|_| anyhow::anyhow!("model-call replay operation panicked"))
                .and_then(|result| result);
            let report = std::panic::AssertUnwindSafe(async {
                let settlement = pending.settlement.ok_or_else(|| {
                    anyhow::anyhow!("model-call replay did not freeze its original terminal")
                })?;
                if let Err(error) =
                    aiperf_core::request_execution::dispatch::Dispatcher::finalize_dispatch_report(
                        sink.as_ref(),
                        &mut pending,
                        settlement,
                    )
                {
                    pending.latch_report_error(error);
                }
                freeze_request_report(observer.as_ref(), &mut pending, settlement)?;
                complete_request_report(observer.as_ref(), &mut pending).await?;
                Ok::<_, anyhow::Error>(())
            })
            .catch_unwind()
            .await
            .map_err(|_| anyhow::anyhow!("model-call replay report panicked"))
            .and_then(|result| result);
            if report.is_err() {
                let _ = reconcile_failed_request_report(observer.as_ref(), &mut pending);
            }
            let report = report.context("completing model-call replay report");
            let call_result = match operation {
                Ok(_) => report
                    .as_ref()
                    .map(|_| ())
                    .map_err(|error| anyhow::anyhow!("{error:#}")),
                Err(error) => {
                    // A replay refusal is not a timed model call. Discard only
                    // after this UUID's reporting tail has reconciled.
                    if report.is_ok() {
                        let _ = observer.drain_terminal_record(uuid, 0);
                    }
                    Err(error)
                }
            };
            let _ = completed.send(call_result);
            report
        });
        self.tasks.borrow_mut().push(task);
        completion
            .await
            .context("model-call replay task lost its completion receipt")?
    }

    fn input_tokens(
        &self,
        tokenizer: &dyn aiperf_core::model::exchange::TextTokenizer,
        payload: &serde_json::Value,
    ) -> Result<usize> {
        let endpoint = self.prepared.get(self.endpoint.key)?;
        let extracted = endpoint.extract_payload_inputs(payload);
        let mut total = usize::try_from(extracted.pretokenised_token_count).unwrap_or(usize::MAX);
        for text in extracted.texts.iter().chain(&extracted.tool_texts) {
            let count = tokenizer
                .count(text)
                .map_err(|error| anyhow::anyhow!("counting replayed input tokens: {error}"))?;
            total = total.saturating_add(count);
        }
        Ok(total)
    }

    /// Finalizes every replayed call into the native summary and its records,
    /// in replay order.
    ///
    /// Under [`ReplayTokenAccounting::ServerReported`] no client-side input
    /// count exists, so each record's `client_input` is absent rather than
    /// the observer's zero placeholder.
    pub async fn finish(self) -> Result<NativeMetricsCollection> {
        // Consuming self seals admission. Listener replay opens no wire/socket
        // lifecycle, so these tracked tasks are its complete report cohort.
        let mut failure = None;
        for task in self.tasks.into_inner() {
            let result = task
                .await
                .context("joining model-call replay task")
                .and_then(|result| result);
            if let Err(error) = result {
                failure.get_or_insert(error);
            }
        }
        if let Some(error) = failure {
            return Err(error);
        }
        let mut collection = self.observer.finish_with_records();
        if self.tokenizer.is_none() {
            // Re-reduce the summary over the corrected records so the error
            // input-length series cannot carry the placeholder either.
            let mut accumulator = MetricsAccumulator::with_config(self.metrics);
            for (_, record) in &mut collection.records {
                record.tokens.client_input = None;
                accumulator.process_record(record);
            }
            collection.summary = accumulator.summarize();
        }
        Ok(collection)
    }
}

/// Every request path `endpoint` dispatches inference to over `urls`.
fn model_call_paths(
    endpoint: &dyn aiperf_core::endpoints::PreparedEndpoint,
    urls: &[String],
    model: &str,
) -> Result<BTreeSet<String>> {
    let base_urls: Vec<String> = urls
        .iter()
        .map(|url| url.trim_end_matches('/').to_owned())
        .collect();
    let binding = MetadataHttpEndpointBinding::from_prepared(endpoint, &base_urls, model);
    let mut paths = BTreeSet::new();
    for index in 0..base_urls.len() {
        let index = u32::try_from(index).context("too many endpoint URLs")?;
        for streaming in [true, false] {
            let policy = binding
                .request_policy(None, streaming, Some(index))
                .map_err(|error| anyhow::anyhow!("resolving the model-call URL: {error}"))?;
            let url = url::Url::parse(&policy.url)
                .with_context(|| format!("parsing the model-call URL {:?}", policy.url))?;
            paths.insert(url.path().to_owned());
        }
    }
    Ok(paths)
}

/// Writes the replayed calls' summary as the profile path's JSON summary
/// artifact (`<stem>.json`, the `genai_perf_v1` exporter) into `directory`.
///
/// `directory` must be a fresh directory the caller owns: the exporter writes
/// by path.
pub fn write_replay_summary(
    summary: &AccumulatorSummary,
    run_origin_utc_ns: Option<i64>,
    directory: &std::path::Path,
    stem: &str,
) -> Result<()> {
    let report = NativeReport::from_outcome(
        summary,
        &RunOutcome {
            summary: ReportSummary {
                run_origin_utc_ns,
                ..ReportSummary::default()
            },
            ..RunOutcome::default()
        },
    );
    let config = ExportConfig {
        genai_perf: GenaiPerfExportConfig {
            enabled: true,
            json: true,
            csv: false,
            stem: Some(stem.to_owned()),
            ..GenaiPerfExportConfig::default()
        },
        ..ExportConfig::default()
    };
    aiperf_results::export::genai_perf::GenaiPerfV1Exporter
        .export(&report, directory, &config)
        .context("writing the replayed model-call summary")
}

#[cfg(test)]
#[path = "model_call_replay/report_tests.rs"]
mod report_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// The eval-capture provider validation compares the CLI's naive
    /// `{base}/{path}` join against `dedup_path_overlap(base, "v1/{type}")`;
    /// pin that formula to the registry's actual dispatch paths so a renamed
    /// endpoint path breaks here rather than silently miscounting replays.
    #[test]
    fn model_call_paths_match_the_provider_validation_formula() {
        for (endpoint_id, request_path) in
            [("messages", "v1/messages"), ("responses", "v1/responses")]
        {
            let id = aiperf_core::registry::registry_id::RegistryId::new(endpoint_id).unwrap();
            let endpoint = aiperf_core::endpoints::EndpointRegistry::builtin()
                .unwrap()
                .prepare(&id, aiperf_core::endpoints::RawEndpointConfig::default())
                .unwrap();
            for base in [
                "https://model.example",
                "https://model.example/api",
                "https://model.example/api/v1",
            ] {
                let paths = model_call_paths(endpoint.as_ref(), &[base.to_owned()], "m").unwrap();
                let parsed = url::Url::parse(base).unwrap();
                let base_path = parsed.path().trim_end_matches('/');
                let expected = aiperf_core::transport_http_wire::transport::url::dedup_path_overlap(
                    base_path,
                    request_path,
                );
                assert_eq!(
                    paths,
                    BTreeSet::from([expected.clone()]),
                    "{endpoint_id} on {base}: expected exactly {expected}"
                );
            }
        }
    }
}
