// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! OpenTelemetry OTLP live-streaming metrics service.
//!
//! Emits the OpenTelemetry GenAI semantic-convention client histograms
//! (`gen_ai.client.operation.duration`,
//! `gen_ai.client.operation.time_to_first_chunk`,
//! `gen_ai.client.operation.time_per_output_chunk`,
//! `gen_ai.client.token.usage`) plus native timing/phase metrics over OTLP/HTTP
//! to the configured collector as the run executes, with the configured
//! resource attributes (`service.name`, `service.instance.id`,
//! `aiperf.benchmark.id`, `aiperf.endpoint.type`, `aiperf.model.name`, …), the
//! per-datapoint GenAI attributes (`gen_ai.operation.name`,
//! `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.token.type`), and
//! explicit histogram bucket boundaries.
//!
//! # Live streaming
//! The [`OtelLiveServiceFactory`] registers as the sole OTLP capability
//! (frozen under [`OTEL_LIVE_SERVICE_ID`]); there is no post-report one-shot
//! export path. [`stream::OtelStreamService`] accumulates cumulative
//! per-record histograms from bounded producer lanes and flushes populated
//! `bucket_counts` OTLP snapshots on the run's own delivery cadence, over the
//! reusable connection in `http::OtelHttpClient`.
//!
//! # Wire format
//! Encodes the OTLP `ExportMetricsServiceRequest` protobuf (`proto`, a minimal
//! hand-written subset over the crate's existing `prost` — no OTel SDK is
//! linked into the shipped runner) and POSTs it as `application/x-protobuf`.
//! Time fields use the run's own timeline timestamps; the sink never calls
//! `SystemTime::now`.
//!
//! # Configuration
//! The runner decodes `OtelExportConfig` from the `cfg.export.otel` wire block.
//! The wire block supplies:
//! - `enabled`  = `cfg.otel.metrics_url is not None`
//! - `endpoint` = the normalized OTLP/HTTP metrics URL (`…/v1/metrics`)
//! - `provider` = optional provider override, otherwise `_OTHER`
//! - `resource_attributes` = `service.instance.id`, benchmark, endpoint, model,
//!   and custom attributes. The sink adds `service.name=aiperf`.

/// Instrumentation scope name.
const SCOPE_NAME: &str = "aiperf.records";

/// Maximum collector response body retained for decoding or diagnostics.
const MAX_RESPONSE_BODY_BYTES: usize = 64 * 1024;

/// Operation-duration histogram boundaries.
const DURATION_BOUNDS: &[f64] = &[
    0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56, 5.12, 10.24, 20.48, 40.96, 81.92,
];

/// Time-to-first-chunk histogram boundaries.
const TTFT_BOUNDS: &[f64] = &[
    0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.25, 0.3, 0.35,
    0.4, 0.45, 0.5, 0.75, 1.0, 2.0, 5.0,
];

/// Time-per-output-chunk histogram boundaries.
const TIME_PER_OUTPUT_CHUNK_BOUNDS: &[f64] = &[
    0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.25, 0.3, 0.35,
    0.4, 0.45, 0.5, 0.75, 1.0, 2.0, 5.0,
];

/// Token-usage histogram boundaries.
const TOKEN_USAGE_BOUNDS: &[f64] = &[
    1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0, 16384.0, 65536.0, 262144.0, 1048576.0, 4194304.0,
    16777216.0,
];

/// A string-valued OTLP `KeyValue`.
fn key_value(key: &str, value: &str) -> proto::KeyValue {
    proto::KeyValue {
        key: key.to_string(),
        value: Some(proto::AnyValue {
            value: Some(proto::any_value::Value::StringValue(value.to_string())),
        }),
    }
}

/// An integer-valued OTLP `KeyValue`.
fn key_value_int(key: &str, value: i64) -> proto::KeyValue {
    proto::KeyValue {
        key: key.to_string(),
        value: Some(proto::AnyValue {
            value: Some(proto::any_value::Value::IntValue(value)),
        }),
    }
}

/// A double-valued OTLP `KeyValue`.
fn key_value_double(key: &str, value: f64) -> proto::KeyValue {
    proto::KeyValue {
        key: key.to_string(),
        value: Some(proto::AnyValue {
            value: Some(proto::any_value::Value::DoubleValue(value)),
        }),
    }
}

/// OTLP/HTTP response retained after bounded body collection.
pub(crate) struct OtelHttpResponse {
    pub(crate) status: hyper::StatusCode,
    pub(crate) retry_after_ns: Option<i64>,
    pub(crate) body: Vec<u8>,
}

/// Read at most [`MAX_RESPONSE_BODY_BYTES`] from a collector response.
pub(crate) async fn read_response_body(
    response: hyper::Response<hyper::body::Incoming>,
) -> anyhow::Result<Vec<u8>> {
    use http_body_util::BodyExt as _;

    if let Some(length) = response.headers().get(hyper::header::CONTENT_LENGTH) {
        let length = length
            .to_str()
            .map_err(|error| anyhow::anyhow!("otel: invalid response content length: {error}"))?
            .parse::<usize>()
            .map_err(|error| anyhow::anyhow!("otel: invalid response content length: {error}"))?;
        if length > MAX_RESPONSE_BODY_BYTES {
            anyhow::bail!(
                "otel: response body exceeds {} bytes",
                MAX_RESPONSE_BODY_BYTES
            );
        }
    }

    let mut body = response.into_body();
    let mut bytes = Vec::new();
    while let Some(frame) = body.frame().await {
        let frame = frame.map_err(|error| anyhow::anyhow!("otel: read response: {error}"))?;
        if let Some(data) = frame.data_ref() {
            let length = bytes.len().saturating_add(data.len());
            if length > MAX_RESPONSE_BODY_BYTES {
                anyhow::bail!(
                    "otel: response body exceeds {} bytes",
                    MAX_RESPONSE_BODY_BYTES
                );
            }
            bytes.extend_from_slice(data);
        }
    }
    Ok(bytes)
}

/// Wrap a TCP stream using the shared webpki and rustls configuration.
pub(crate) async fn tls_connect(
    tcp: tokio::net::TcpStream,
    host: &str,
) -> anyhow::Result<tokio_rustls::client::TlsStream<tokio::net::TcpStream>> {
    use std::sync::Arc;

    let mut roots = rustls::RootCertStore::empty();
    roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    let config = rustls::ClientConfig::builder()
        .with_root_certificates(roots)
        .with_no_client_auth();
    let connector = tokio_rustls::TlsConnector::from(Arc::new(config));
    let server_name = rustls::pki_types::ServerName::try_from(host.to_string())
        .map_err(|error| anyhow::anyhow!("otel: invalid TLS server name {host:?}: {error}"))?;
    connector
        .connect(server_name, tcp)
        .await
        .map_err(|error| anyhow::anyhow!("otel: TLS handshake: {error}"))
}

pub mod declaration;
mod http;
pub(crate) use http::OtelHttpClient;
pub mod stream;

pub use declaration::{
    OTEL_LIVE_SERVICE_REGISTRATIONS, OtelLiveServiceDeclarationOrigin, OtelLiveServiceRegistration,
    OtelLiveServiceRegistrySink, apply_otel_live_service_bundle,
    apply_otel_live_service_declarations,
};

/// Package handle applying every OTLP live service declared in this crate.
#[derive(Clone, Copy, Debug, Default)]
pub struct BuiltinOtelLiveServices;

/// Private marker selecting this crate's OTLP live-service registrations.
struct BuiltinOtelLiveServicesMarker;

impl BuiltinOtelLiveServices {
    /// Apply this crate's OTLP live-service registrations to `registry`.
    pub fn apply<R>(registry: &mut R) -> anyhow::Result<()>
    where
        R: OtelLiveServiceRegistrySink + Clone,
    {
        apply_otel_live_service_bundle::<BuiltinOtelLiveServicesMarker, R>(registry)
    }
}

/// Frozen registry identifier of the native OTLP live-streaming capability,
/// the sole discovery point for OTLP: a run can never be admitted through a
/// registration execution cannot construct.
pub const OTEL_LIVE_SERVICE_ID: &str = "otel_live";

/// The prepared live service, its run-transaction control handle, and one
/// producer per declared lane.
pub type PreparedOtelLiveService = (
    stream::OtelStreamService,
    stream::OtelStreamControl,
    Vec<stream::OtelProducer<stream::LiveStreamEvent>>,
);

/// Statically registered capability that validates and prepares one run's
/// native OTLP live-streaming service.
///
/// Registration is the single discovery point for live OTLP: the frozen
/// application inventory exposes this factory through
/// `Application::product_registry()`, from which config validation could
/// resolve it. Execution composition (the engine's `execute::sidecars` module)
/// is today's one production reader, and it fails closed when a registry was
/// composed without the factory registered.
pub trait OtelLiveServiceFactory: Send + Sync {
    /// Frozen identifier this factory registers under.
    fn id(&self) -> &str;

    /// Validate the resolved policy and allocate bounded ingress without
    /// performing IO.
    ///
    /// A successful return guarantees a normalized HTTP(S) endpoint, nonzero
    /// bounds, a valid UTC projection, and exactly one producer per declared
    /// lane. No socket is opened here; the service establishes its reusable
    /// client only at activation.
    fn prepare(
        &self,
        config: stream::OtelStreamConfig,
        anchor: aiperf_core::clock::UtcMonotonicAnchor,
        run_origin_ns: i64,
        producer_count: usize,
    ) -> Result<PreparedOtelLiveService, stream::OtelStreamError>;
}

/// The in-tree live-service factory, registered as [`OTEL_LIVE_SERVICE_ID`].
#[derive(Debug, Clone, Copy, Default)]
pub struct BuiltinOtelLiveServiceFactory;

impl OtelLiveServiceFactory for BuiltinOtelLiveServiceFactory {
    fn id(&self) -> &str {
        OTEL_LIVE_SERVICE_ID
    }

    fn prepare(
        &self,
        config: stream::OtelStreamConfig,
        anchor: aiperf_core::clock::UtcMonotonicAnchor,
        run_origin_ns: i64,
        producer_count: usize,
    ) -> Result<PreparedOtelLiveService, stream::OtelStreamError> {
        stream::OtelStreamService::prepare(config, anchor, run_origin_ns, producer_count)
    }
}

crate::register_otel_live_service!(crate::export::otel::OtelLiveServiceRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::export::otel::BuiltinOtelLiveServicesMarker>(),
    origin: crate::export::otel::OtelLiveServiceDeclarationOrigin {
        package: env!("CARGO_PKG_NAME"),
        version: aiperf_core::version::VERSION,
        module: module_path!(),
        line: line!(),
        column: column!(),
        implementation: "BuiltinOtelLiveServiceFactory",
    },
    id: "otel_live",
    register: |registry| {
        registry.register_declared_otel_live_service(
            "otel_live",
            std::sync::Arc::new(BuiltinOtelLiveServiceFactory),
        )
    },
});

/// Minimal OTLP metrics protobuf subset (OTLP v1) needed to encode an
/// `ExportMetricsServiceRequest` of `Histogram` metrics.
///
/// Hand-written over the crate's existing `prost` so the shipped runner links no
/// OpenTelemetry SDK. Field numbers are fixed by the OTLP proto contract
/// (`opentelemetry/proto/{collector/metrics,metrics,common,resource}/v1`); the
/// module test decodes emitted bytes with the authoritative `opentelemetry-proto`
/// crate, which validates every tag here.
mod proto {
    /// OTLP `AggregationTemporality::CUMULATIVE`.
    pub const AGGREGATION_TEMPORALITY_CUMULATIVE: i32 = 2;

    /// `ExportMetricsServiceRequest`.
    #[derive(Clone, PartialEq, prost::Message)]
    pub struct ExportMetricsServiceRequest {
        /// One entry per resource; the sink emits exactly one.
        #[prost(message, repeated, tag = "1")]
        pub resource_metrics: Vec<ResourceMetrics>,
    }

    /// `ExportMetricsServiceResponse`.
    #[derive(Clone, PartialEq, prost::Message)]
    pub struct ExportMetricsServiceResponse {
        #[prost(message, optional, tag = "1")]
        pub partial_success: Option<ExportMetricsPartialSuccess>,
    }

    /// `ExportMetricsPartialSuccess`.
    #[derive(Clone, PartialEq, prost::Message)]
    pub struct ExportMetricsPartialSuccess {
        #[prost(int64, tag = "1")]
        pub rejected_data_points: i64,
        #[prost(string, tag = "2")]
        pub error_message: String,
    }

    /// `metrics.v1.ResourceMetrics`.
    #[derive(Clone, PartialEq, prost::Message)]
    pub struct ResourceMetrics {
        /// Resource attributes for every contained metric.
        #[prost(message, optional, tag = "1")]
        pub resource: Option<Resource>,
        /// Scoped metric groups.
        #[prost(message, repeated, tag = "2")]
        pub scope_metrics: Vec<ScopeMetrics>,
        /// Resource schema URL (unused).
        #[prost(string, tag = "3")]
        pub schema_url: String,
    }

    /// `resource.v1.Resource`.
    #[derive(Clone, PartialEq, prost::Message)]
    pub struct Resource {
        /// Resource-level attributes.
        #[prost(message, repeated, tag = "1")]
        pub attributes: Vec<KeyValue>,
        /// Count of dropped attributes (always 0 here).
        #[prost(uint32, tag = "2")]
        pub dropped_attributes_count: u32,
    }

    /// `metrics.v1.ScopeMetrics`.
    #[derive(Clone, PartialEq, prost::Message)]
    pub struct ScopeMetrics {
        /// Instrumentation scope identity.
        #[prost(message, optional, tag = "1")]
        pub scope: Option<InstrumentationScope>,
        /// Metrics in this scope.
        #[prost(message, repeated, tag = "2")]
        pub metrics: Vec<Metric>,
        /// Scope schema URL (unused).
        #[prost(string, tag = "3")]
        pub schema_url: String,
    }

    /// `common.v1.InstrumentationScope`.
    #[derive(Clone, PartialEq, prost::Message)]
    pub struct InstrumentationScope {
        /// Meter name.
        #[prost(string, tag = "1")]
        pub name: String,
        /// Meter version.
        #[prost(string, tag = "2")]
        pub version: String,
        /// Scope attributes (unused).
        #[prost(message, repeated, tag = "3")]
        pub attributes: Vec<KeyValue>,
        /// Count of dropped attributes (always 0 here).
        #[prost(uint32, tag = "4")]
        pub dropped_attributes_count: u32,
    }

    /// `metrics.v1.Metric` with the `data` oneof limited to the variants this
    /// sink emits (histogram and sum).
    #[derive(Clone, PartialEq, prost::Message)]
    pub struct Metric {
        /// Spec metric name.
        #[prost(string, tag = "1")]
        pub name: String,
        /// Human-readable description.
        #[prost(string, tag = "2")]
        pub description: String,
        /// Metric unit.
        #[prost(string, tag = "3")]
        pub unit: String,
        /// The metric data payload.
        #[prost(oneof = "metric::Data", tags = "7, 9")]
        pub data: Option<metric::Data>,
    }

    /// `Metric.data` oneof.
    pub mod metric {
        /// The metric data variants this sink emits.
        #[derive(Clone, PartialEq, prost::Oneof)]
        pub enum Data {
            #[prost(message, tag = "7")]
            Sum(super::Sum),
            /// Explicit-bucket histogram.
            #[prost(message, tag = "9")]
            Histogram(super::Histogram),
        }
    }

    /// `metrics.v1.Sum`.
    #[derive(Clone, PartialEq, prost::Message)]
    pub struct Sum {
        #[prost(message, repeated, tag = "1")]
        pub data_points: Vec<NumberDataPoint>,
        #[prost(int32, tag = "2")]
        pub aggregation_temporality: i32,
        #[prost(bool, tag = "3")]
        pub is_monotonic: bool,
    }

    /// `metrics.v1.NumberDataPoint`.
    #[derive(Clone, PartialEq, prost::Message)]
    pub struct NumberDataPoint {
        #[prost(message, repeated, tag = "7")]
        pub attributes: Vec<KeyValue>,
        #[prost(fixed64, tag = "2")]
        pub start_time_unix_nano: u64,
        #[prost(fixed64, tag = "3")]
        pub time_unix_nano: u64,
        #[prost(oneof = "number_data_point::Value", tags = "4, 6")]
        pub value: Option<number_data_point::Value>,
        #[prost(uint32, tag = "8")]
        pub flags: u32,
    }

    /// `NumberDataPoint.value` oneof.
    pub mod number_data_point {
        #[derive(Clone, PartialEq, prost::Oneof)]
        pub enum Value {
            #[prost(double, tag = "4")]
            AsDouble(f64),
            #[prost(sfixed64, tag = "6")]
            AsInt(i64),
        }
    }

    /// `metrics.v1.Histogram`.
    #[derive(Clone, PartialEq, prost::Message)]
    pub struct Histogram {
        /// Histogram data points.
        #[prost(message, repeated, tag = "1")]
        pub data_points: Vec<HistogramDataPoint>,
        /// Aggregation temporality enum value.
        #[prost(int32, tag = "2")]
        pub aggregation_temporality: i32,
    }

    /// `metrics.v1.HistogramDataPoint`.
    #[derive(Clone, PartialEq, prost::Message)]
    pub struct HistogramDataPoint {
        /// Per-datapoint attributes.
        #[prost(message, repeated, tag = "9")]
        pub attributes: Vec<KeyValue>,
        /// Window start in unix nanoseconds.
        #[prost(fixed64, tag = "2")]
        pub start_time_unix_nano: u64,
        /// Window end in unix nanoseconds.
        #[prost(fixed64, tag = "3")]
        pub time_unix_nano: u64,
        /// Total observation count.
        #[prost(fixed64, tag = "4")]
        pub count: u64,
        /// Optional observation sum.
        #[prost(double, optional, tag = "5")]
        pub sum: Option<f64>,
        /// Per-bucket counts (`explicit_bounds.len() + 1`).
        #[prost(fixed64, repeated, tag = "6")]
        pub bucket_counts: Vec<u64>,
        /// Explicit bucket boundaries.
        #[prost(double, repeated, tag = "7")]
        pub explicit_bounds: Vec<f64>,
        /// Data-point flags (0).
        #[prost(uint32, tag = "10")]
        pub flags: u32,
        /// Optional minimum observation.
        #[prost(double, optional, tag = "11")]
        pub min: Option<f64>,
        /// Optional maximum observation.
        #[prost(double, optional, tag = "12")]
        pub max: Option<f64>,
    }

    /// `common.v1.KeyValue`.
    #[derive(Clone, PartialEq, prost::Message)]
    pub struct KeyValue {
        /// Attribute key.
        #[prost(string, tag = "1")]
        pub key: String,
        /// Attribute value.
        #[prost(message, optional, tag = "2")]
        pub value: Option<AnyValue>,
    }

    /// `common.v1.AnyValue` scalar subset.
    #[derive(Clone, PartialEq, prost::Message)]
    pub struct AnyValue {
        /// The wrapped value.
        #[prost(oneof = "any_value::Value", tags = "1, 2, 3, 4")]
        pub value: Option<any_value::Value>,
    }

    /// `AnyValue.value` scalar variants.
    pub mod any_value {
        #[allow(clippy::enum_variant_names)]
        #[derive(Clone, PartialEq, prost::Oneof)]
        pub enum Value {
            #[prost(string, tag = "1")]
            StringValue(String),
            #[prost(bool, tag = "2")]
            BoolValue(bool),
            #[prost(int64, tag = "3")]
            IntValue(i64),
            #[prost(double, tag = "4")]
            DoubleValue(f64),
        }
    }
}

#[cfg(test)]
mod tests;
