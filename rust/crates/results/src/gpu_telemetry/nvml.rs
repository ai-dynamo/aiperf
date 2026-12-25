// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native NVML telemetry collected on the dedicated vendor worker thread.

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use nvml_wrapper::Nvml;
use nvml_wrapper::enum_wrappers::device::{PerformancePolicy, TemperatureSensor};
use nvml_wrapper::error::NvmlError;
use nvml_wrapper_sys::bindings::{
    NVML_GPM_METRICS_GET_VERSION, nvmlGpmMetricId_t_NVML_GPM_METRIC_SM_UTIL, nvmlGpmMetricsGet_t,
    nvmlGpmSample_t, nvmlReturn_enum_NVML_ERROR_FUNCTION_NOT_FOUND, nvmlReturn_enum_NVML_SUCCESS,
    nvmlReturn_t,
};

use crate::gpu_telemetry::model::{GpuMetadata, GpuTelemetryRecord, NVIDIA_GPU_TELEMETRY_PLATFORM};
use crate::gpu_telemetry::source::GpuTelemetryError;
use crate::gpu_telemetry::vendor_worker::{VendorWorker, VendorWorkerSource};
use aiperf_core::clock::Clock;

const NVML_ENDPOINT_URL: &str = "pynvml://localhost";

/// Native local NVIDIA telemetry source backed by NVML's runtime-loaded library.
pub struct NvmlTelemetrySource {
    worker: VendorWorkerSource,
}

impl NvmlTelemetrySource {
    /// Initializes NVML on its dedicated vendor worker thread.
    pub async fn spawn(
        clock: Rc<dyn Clock>,
        request_timeout_ns: i64,
    ) -> Result<Self, GpuTelemetryError> {
        Ok(Self {
            worker: VendorWorkerSource::spawn_with_timeout(
                clock,
                NVML_ENDPOINT_URL,
                request_timeout_ns,
                || {
                    Ok(Box::new(NvmlWorker {
                        nvml: None,
                        gpm_samples: BTreeMap::new(),
                        process_utilization_timestamps: BTreeMap::new(),
                        energy_unsupported: BTreeSet::new(),
                        identities: BTreeMap::new(),
                        device_count: 0,
                    }))
                },
            )
            .await?,
        })
    }
}

#[async_trait::async_trait(?Send)]
impl crate::gpu_telemetry::source::GpuTelemetrySource for NvmlTelemetrySource {
    fn endpoint_url(&self) -> &str {
        self.worker.endpoint_url()
    }

    async fn scrape(
        &self,
        mode: crate::gpu_telemetry::source::GpuScrapeMode,
    ) -> Result<Option<crate::gpu_telemetry::model::GpuScrape>, GpuTelemetryError> {
        self.worker.scrape(mode).await
    }

    async fn shutdown(&self) -> Result<(), GpuTelemetryError> {
        self.worker.shutdown().await
    }
}

/// Immutable identity of one device, resolved once at initialization.
///
/// UUID, product name, and PCI bus id never change for a device, so re-reading
/// them on every cadence tick is pure driver traffic. The AMD SMI source caches
/// the same three fields at initialization for the same reason.
struct NvmlDeviceIdentity {
    gpu_uuid: Option<String>,
    gpu_model_name: Option<String>,
    pci_bus_id: Option<String>,
}

struct NvmlWorker {
    gpm_samples: BTreeMap<u32, (usize, usize)>,
    process_utilization_timestamps: BTreeMap<u32, u64>,
    /// Devices whose total-energy counter can never answer in this process,
    /// established by the probe at init (upstream ai-dynamo/aiperf#1350).
    energy_unsupported: BTreeSet<u32>,
    /// Per-index identity resolved once by [`NvmlWorker::initialize_nvml`].
    identities: BTreeMap<u32, NvmlDeviceIdentity>,
    /// Device count observed at initialization; the visible set is fixed for
    /// the run, so the scrape loop does not re-enumerate it every tick.
    device_count: u32,
    nvml: Option<Nvml>,
}

impl NvmlWorker {
    fn initialize_nvml(&mut self) -> Result<(), GpuTelemetryError> {
        let nvml = Nvml::init().map_err(nvml_error)?;
        let device_count = nvml.device_count().map_err(nvml_error)?;
        if device_count == 0 {
            return Err(GpuTelemetryError::Worker(
                "NVML initialized but no NVIDIA devices are available".to_string(),
            ));
        }
        for index in 0..device_count {
            let Ok(device) = nvml.device_by_index(index) else {
                continue;
            };
            if let Some(samples) = initialize_gpm_samples(&nvml, &device) {
                self.gpm_samples.insert(index, samples);
            }
            self.probe_energy_counter(&nvml, &device, index);
            self.identities.insert(
                index,
                NvmlDeviceIdentity {
                    gpu_uuid: device.uuid().ok(),
                    gpu_model_name: device.name().ok(),
                    pci_bus_id: device.pci_info().ok().map(|pci| pci.bus_id),
                },
            );
        }
        self.device_count = device_count;
        self.nvml = Some(nvml);
        Ok(())
    }

    /// Probes the NVML total-energy counter once for this device, warning and
    /// recording it as energy-unsupported where the device cannot provide the
    /// counter, so the scrape loop stops querying a counter that will never
    /// answer instead of finishing the run silently without energy.
    fn probe_energy_counter(&mut self, nvml: &Nvml, device: &nvml_wrapper::Device<'_>, index: u32) {
        let (unsupported, error) = match classify_energy_probe(device.total_energy_consumption()) {
            EnergyCounterProbe::Supported => return,
            EnergyCounterProbe::Unsupported(error) => (true, error),
            EnergyCounterProbe::Transient(error) => (false, error),
        };
        let model = device.name().unwrap_or_else(|_| "Unknown GPU".to_string());
        let error_text = probe_error_text(nvml, error);
        if unsupported {
            self.energy_unsupported.insert(index);
        }
        warn_energy_probe(index, &model, &error_text, unsupported);
    }

    fn gpm_sm_utilization(
        gpm_samples: &mut BTreeMap<u32, (usize, usize)>,
        nvml: &Nvml,
        device: &nvml_wrapper::Device<'_>,
        index: u32,
    ) -> Option<f64> {
        let (previous, current) = gpm_samples.get_mut(&index)?;
        let current_handle = *current as nvmlGpmSample_t;
        let sm_utilization = (|| {
            let get = nvml.lib().nvmlGpmSampleGet.as_ref().ok()?;
            // SAFETY: `device` belongs to this loaded NVML instance and the
            // worker owns `current_handle` for the duration of this call.
            if unsafe { get(device.handle(), current_handle) } != nvmlReturn_enum_NVML_SUCCESS {
                return None;
            }
            let metrics_get = nvml.lib().nvmlGpmMetricsGet.as_ref().ok()?;
            let mut request =
                unsafe { std::mem::MaybeUninit::<nvmlGpmMetricsGet_t>::zeroed().assume_init() };
            request.version = NVML_GPM_METRICS_GET_VERSION;
            request.numMetrics = 1;
            request.sample1 = *previous as nvmlGpmSample_t;
            request.sample2 = current_handle;
            request.metrics[0].metricId = nvmlGpmMetricId_t_NVML_GPM_METRIC_SM_UTIL;
            // SAFETY: NVML owns the metric request ABI and all sample pointers
            // were allocated by this worker from the same loaded library.
            if unsafe { metrics_get(&mut request) } != nvmlReturn_enum_NVML_SUCCESS {
                return None;
            }
            (request.metrics[0].nvmlReturn == nvmlReturn_enum_NVML_SUCCESS)
                .then_some(request.metrics[0].value)
        })();
        // PyNVML rotates samples after each attempted GPM read, including a
        // failed read, so the next interval always uses the latest buffer.
        std::mem::swap(previous, current);
        sm_utilization
    }
}

impl VendorWorker for NvmlWorker {
    fn initialize(&mut self) -> Result<(), GpuTelemetryError> {
        self.initialize_nvml()
    }

    fn scrape(&mut self, timestamp_ns: i64) -> Result<Vec<GpuTelemetryRecord>, GpuTelemetryError> {
        let (gpm_samples, process_utilization_timestamps, energy_unsupported, identities) = (
            &mut self.gpm_samples,
            &mut self.process_utilization_timestamps,
            &self.energy_unsupported,
            &self.identities,
        );
        let nvml = self.nvml.as_ref().ok_or_else(|| {
            GpuTelemetryError::Worker("NVML scrape requested before initialization".to_string())
        })?;
        // Snapshot from initialization: this is a fixed set of devices for the
        // run, so a scrape does not re-query the count. A count query that
        // fails at scrape time is therefore not surfaced as a scrape error; the
        // per-device `device_by_index` below still fails closed for a device it
        // cannot reach.
        let count = self.device_count;
        let mut records = Vec::with_capacity(count as usize);
        for index in 0..count {
            let device = match nvml.device_by_index(index) {
                Ok(device) => device,
                Err(error) => {
                    tracing::debug!(error = %error, gpu_index = index, component = "gpu_nvml", "skipping inaccessible NVML device");
                    continue;
                }
            };
            let gpm_sm_utilization = Self::gpm_sm_utilization(gpm_samples, nvml, &device, index);
            if let Some(record) = record_from_observation(
                timestamp_ns,
                observe_device(
                    nvml,
                    &device,
                    index,
                    gpm_sm_utilization,
                    process_utilization_timestamps,
                    energy_unsupported,
                    identities.get(&index),
                ),
            ) {
                records.push(record);
            }
        }
        Ok(records)
    }

    fn shutdown(&mut self) -> Result<(), GpuTelemetryError> {
        let gpm_samples = std::mem::take(&mut self.gpm_samples);
        if let Some(nvml) = self.nvml.as_ref()
            && let Ok(free) = nvml.lib().nvmlGpmSampleFree.as_ref()
        {
            for (previous, current) in gpm_samples.into_values() {
                // SAFETY: these pointers were allocated by this worker from
                // this NVML instance and have not previously been freed.
                let _ = unsafe { free(previous as nvmlGpmSample_t) };
                // SAFETY: see the preceding free for the paired sample.
                let _ = unsafe { free(current as nvmlGpmSample_t) };
            }
        }
        if let Some(nvml) = self.nvml.take() {
            nvml.shutdown().map_err(nvml_error)?;
        }
        Ok(())
    }
}

struct NvmlDeviceObservation {
    index: u32,
    gpu_uuid: Option<String>,
    gpu_model_name: Option<String>,
    pci_bus_id: Option<String>,
    power_millwatts: Option<u32>,
    energy_millijoules: Option<u64>,
    utilization: Option<(u32, u32)>,
    memory_used_bytes: Option<u64>,
    temperature_celsius: Option<u32>,
    encoder_utilization: Option<u32>,
    decoder_utilization: Option<u32>,
    gpm_sm_utilization: Option<f64>,
    sm_utilization: Option<Vec<u32>>,
    jpg_utilization: Option<u32>,
    power_violation_nanoseconds: Option<u64>,
}

fn initialize_gpm_samples(
    nvml: &Nvml,
    device: &nvml_wrapper::Device<'_>,
) -> Option<(usize, usize)> {
    device.gpm_support().ok().filter(|supported| *supported)?;
    let allocate = nvml.lib().nvmlGpmSampleAlloc.as_ref().ok()?;
    let free = nvml.lib().nvmlGpmSampleFree.as_ref().ok()?;
    let sample_get = nvml.lib().nvmlGpmSampleGet.as_ref().ok()?;
    let mut previous = std::ptr::null_mut();
    let mut current = std::ptr::null_mut();
    if unsafe { allocate(&mut previous) } != nvmlReturn_enum_NVML_SUCCESS
        || unsafe { allocate(&mut current) } != nvmlReturn_enum_NVML_SUCCESS
        || unsafe { sample_get(device.handle(), previous) } != nvmlReturn_enum_NVML_SUCCESS
    {
        if !previous.is_null() {
            let _ = unsafe { free(previous) };
        }
        if !current.is_null() {
            let _ = unsafe { free(current) };
        }
        return None;
    }
    Some((previous as usize, current as usize))
}

/// Outcome of the one-time energy-counter probe, carrying the NVML error for
/// rendering in the init warning. Mirrors the oracle's classification
/// (`_init_energy_for_device`): `NotSupported` (pre-Volta
/// hardware) and a missing `nvmlDeviceGetTotalEnergyConsumption` export
/// (pynvml's `NVMLError_FunctionNotFound`; nvml-wrapper's `FunctionNotFound`
/// or `FailedToLoadSymbol`) cannot start working later in this process, while
/// any other failure may be transient.
enum EnergyCounterProbe {
    Supported,
    Unsupported(NvmlError),
    Transient(NvmlError),
}

fn classify_energy_probe(result: Result<u64, NvmlError>) -> EnergyCounterProbe {
    match result {
        Ok(_) => EnergyCounterProbe::Supported,
        Err(
            error @ (NvmlError::NotSupported
            | NvmlError::FunctionNotFound
            | NvmlError::FailedToLoadSymbol(_)),
        ) => EnergyCounterProbe::Unsupported(error),
        Err(error) => EnergyCounterProbe::Transient(error),
    }
}

/// Maps the probe error to its NVML return code for pynvml's error-text
/// lookup (`_errcode_to_string` table, then `nvmlErrorString`). pynvml raises
/// `NVMLError_FunctionNotFound` when the driver does not export a symbol;
/// nvml-wrapper surfaces the same condition as `FailedToLoadSymbol`, which its
/// own code mapping would report as UNKNOWN instead.
fn energy_error_code(error: NvmlError) -> nvmlReturn_t {
    match error {
        NvmlError::FailedToLoadSymbol(_) => nvmlReturn_enum_NVML_ERROR_FUNCTION_NOT_FOUND,
        other => other.into(),
    }
}

/// pynvml's `NVMLError._errcode_to_string` table (nvidia-ml-py), which
/// `NVMLError.__str__` answers from for known codes without asking the
/// driver. Several entries differ from the driver's
/// own `nvmlErrorString` text (e.g. GPU_IS_LOST is "GPU is lost" here but "GPU
/// has fallen off the bus" from the driver), so the oracle's `{e}` is this
/// table first; codes outside it fall through to `nvmlErrorString`, and a
/// failing lookup renders as "NVML Error with code N".
fn nvml_error_table(code: nvmlReturn_t) -> Option<&'static str> {
    use nvml_wrapper_sys::bindings::{
        nvmlReturn_enum_NVML_ERROR_ALREADY_INITIALIZED as ALREADY_INITIALIZED,
        nvmlReturn_enum_NVML_ERROR_CORRUPTED_INFOROM as CORRUPTED_INFOROM,
        nvmlReturn_enum_NVML_ERROR_DRIVER_NOT_LOADED as DRIVER_NOT_LOADED,
        nvmlReturn_enum_NVML_ERROR_FUNCTION_NOT_FOUND as FUNCTION_NOT_FOUND,
        nvmlReturn_enum_NVML_ERROR_GPU_IS_LOST as GPU_IS_LOST,
        nvmlReturn_enum_NVML_ERROR_INSUFFICIENT_POWER as INSUFFICIENT_POWER,
        nvmlReturn_enum_NVML_ERROR_INSUFFICIENT_SIZE as INSUFFICIENT_SIZE,
        nvmlReturn_enum_NVML_ERROR_INVALID_ARGUMENT as INVALID_ARGUMENT,
        nvmlReturn_enum_NVML_ERROR_IRQ_ISSUE as IRQ_ISSUE,
        nvmlReturn_enum_NVML_ERROR_LIB_RM_VERSION_MISMATCH as LIB_RM_VERSION_MISMATCH,
        nvmlReturn_enum_NVML_ERROR_LIBRARY_NOT_FOUND as LIBRARY_NOT_FOUND,
        nvmlReturn_enum_NVML_ERROR_MEMORY as MEMORY,
        nvmlReturn_enum_NVML_ERROR_NO_PERMISSION as NO_PERMISSION,
        nvmlReturn_enum_NVML_ERROR_NOT_FOUND as NOT_FOUND,
        nvmlReturn_enum_NVML_ERROR_NOT_SUPPORTED as NOT_SUPPORTED,
        nvmlReturn_enum_NVML_ERROR_OPERATING_SYSTEM as OPERATING_SYSTEM,
        nvmlReturn_enum_NVML_ERROR_RESET_REQUIRED as RESET_REQUIRED,
        nvmlReturn_enum_NVML_ERROR_TIMEOUT as TIMEOUT,
        nvmlReturn_enum_NVML_ERROR_UNINITIALIZED as UNINITIALIZED,
        nvmlReturn_enum_NVML_ERROR_UNKNOWN as UNKNOWN,
    };
    Some(match code {
        UNINITIALIZED => "Uninitialized",
        INVALID_ARGUMENT => "Invalid Argument",
        NOT_SUPPORTED => "Not Supported",
        NO_PERMISSION => "Insufficient Permissions",
        ALREADY_INITIALIZED => "Already Initialized",
        NOT_FOUND => "Not Found",
        INSUFFICIENT_SIZE => "Insufficient Size",
        INSUFFICIENT_POWER => "Insufficient External Power",
        DRIVER_NOT_LOADED => "Driver Not Loaded",
        TIMEOUT => "Timeout",
        IRQ_ISSUE => "Interrupt Request Issue",
        LIBRARY_NOT_FOUND => "NVML Shared Library Not Found",
        FUNCTION_NOT_FOUND => "Function Not Found",
        CORRUPTED_INFOROM => "Corrupted infoROM",
        GPU_IS_LOST => "GPU is lost",
        RESET_REQUIRED => "GPU requires restart",
        OPERATING_SYSTEM => "The operating system has blocked the request.",
        LIB_RM_VERSION_MISMATCH => "RM has detected an NVML/RM version mismatch.",
        MEMORY => "Insufficient Memory",
        UNKNOWN => "Unknown Error",
        _ => return None,
    })
}

/// Renders the probe error exactly as the oracle's `str(NVMLError)` does:
/// pynvml's static table for known codes, the driver's `nvmlErrorString` for
/// untabled ones, "NVML Error with code N" when even that lookup fails.
fn probe_error_text(nvml: &Nvml, error: NvmlError) -> String {
    let code = energy_error_code(error);
    if let Some(text) = nvml_error_table(code) {
        return text.to_string();
    }
    nvml_error_string(nvml, code).unwrap_or_else(|| format!("NVML Error with code {code}"))
}

/// Renders an NVML return code through the driver's own `nvmlErrorString`.
/// None when the loaded library lacks the symbol (a core export since the
/// first NVML release) or the driver answers with a null pointer.
fn nvml_error_string(nvml: &Nvml, code: nvmlReturn_t) -> Option<String> {
    let error_string = nvml.lib().nvmlErrorString.as_ref().ok()?;
    // SAFETY: `error_string` is this loaded NVML instance's own symbol; for
    // any code it returns NVML-owned static storage, copied out before return.
    let text = unsafe { error_string(code) };
    if text.is_null() {
        return None;
    }
    // SAFETY: `text` is non-null and references NVML-owned static storage.
    Some(
        unsafe { std::ffi::CStr::from_ptr(text) }
            .to_string_lossy()
            .into_owned(),
    )
}

/// Samples the energy counter unless the init probe established that this
/// device will never answer, in which case the field stays absent without
/// querying again (`gpu.energy_counter_supported` gate;
/// a supported device's per-sample failure still degrades to absent).
fn energy_sample(
    energy_unsupported: &BTreeSet<u32>,
    index: u32,
    query: impl FnOnce() -> Option<u64>,
) -> Option<u64> {
    if energy_unsupported.contains(&index) {
        None
    } else {
        query()
    }
}

/// Emits the one-time probe warning at WARN, with the oracle's message text
/// (pinned c7864409): the warning is the deliverable,
/// so a downgrade to a quieter level is a behavior regression.
fn warn_energy_probe(index: u32, model: &str, error_text: &str, unsupported: bool) {
    let message = if unsupported {
        format!(
            "GPU {index} ({model}): NVML total energy counter not available ({error_text}). \
             Energy metrics will be absent for this GPU; the counter requires Volta or \
             newer and a driver that exports nvmlDeviceGetTotalEnergyConsumption."
        )
    } else {
        format!(
            "GPU {index} ({model}): energy counter probe failed ({error_text}); \
             keeping it enabled in case the failure is transient."
        )
    };
    tracing::warn!(
        gpu_index = index,
        gpu_model_name = %model,
        component = "gpu_nvml",
        "{message}"
    );
}

fn observe_device(
    nvml: &Nvml,
    device: &nvml_wrapper::Device<'_>,
    index: u32,
    gpm_sm_utilization: Option<f64>,
    process_utilization_timestamps: &mut BTreeMap<u32, u64>,
    energy_unsupported: &BTreeSet<u32>,
    identity: Option<&NvmlDeviceIdentity>,
) -> NvmlDeviceObservation {
    // Identity was resolved at initialization. A device that `device_by_index`
    // could not resolve then has no cached entry and keeps the per-scrape
    // query, so its record is unchanged.
    //
    // A device that *was* resolvable but whose individual `uuid()`/`name()`/
    // `pci_info()` query failed at init caches `None` for the rest of the run;
    // the previous per-scrape queries could have recovered such a field on a
    // later scrape. That is the same choice the AMD SMI sibling already makes.
    let (gpu_uuid, gpu_model_name, pci_bus_id) = match identity {
        Some(identity) => (
            identity.gpu_uuid.clone(),
            identity.gpu_model_name.clone(),
            identity.pci_bus_id.clone(),
        ),
        None => (
            device.uuid().ok(),
            device.name().ok(),
            device.pci_info().ok().map(|pci| pci.bus_id),
        ),
    };
    NvmlDeviceObservation {
        index,
        gpu_uuid,
        gpu_model_name,
        pci_bus_id,
        power_millwatts: device.power_usage().ok(),
        energy_millijoules: energy_sample(energy_unsupported, index, || {
            device.total_energy_consumption().ok()
        }),
        utilization: device
            .utilization_rates()
            .ok()
            .map(|value| (value.gpu, value.memory)),
        memory_used_bytes: device.memory_info().ok().map(|value| value.used),
        temperature_celsius: device.temperature(TemperatureSensor::Gpu).ok(),
        encoder_utilization: device
            .encoder_utilization()
            .ok()
            .map(|value| value.utilization),
        decoder_utilization: device
            .decoder_utilization()
            .ok()
            .map(|value| value.utilization),
        gpm_sm_utilization,
        sm_utilization: gpm_sm_utilization
            .is_none()
            .then(|| {
                process_sm_utilization(process_utilization_timestamps, index, |timestamp| {
                    device.process_utilization_stats(timestamp).map(|samples| {
                        samples
                            .into_iter()
                            .map(|sample| (sample.timestamp, sample.sm_util))
                            .collect()
                    })
                })
            })
            .flatten(),
        jpg_utilization: jpg_utilization(nvml, device),
        power_violation_nanoseconds: device
            .violation_status(PerformancePolicy::Power)
            .ok()
            .map(|value| value.violation_time),
    }
}

fn process_sm_utilization<E>(
    timestamps: &mut BTreeMap<u32, u64>,
    index: u32,
    query: impl FnOnce(Option<u64>) -> Result<Vec<(u64, u32)>, E>,
) -> Option<Vec<u32>> {
    let samples = query(timestamps.get(&index).copied()).ok()?;
    if let Some(timestamp) = samples.iter().map(|(timestamp, _)| *timestamp).max() {
        timestamps.insert(index, timestamp);
    }
    Some(
        samples
            .into_iter()
            .map(|(_, sm_utilization)| sm_utilization)
            .collect(),
    )
}

fn record_from_observation(
    timestamp_ns: i64,
    observation: NvmlDeviceObservation,
) -> Option<GpuTelemetryRecord> {
    let mut metrics = BTreeMap::new();
    insert_finite(
        &mut metrics,
        "nvidia_power_usage",
        observation.power_millwatts.map(milliwatts_to_watts),
    );
    insert_finite(
        &mut metrics,
        "nvidia_energy_consumption",
        observation
            .energy_millijoules
            .map(millijoules_to_megajoules),
    );
    if let Some((gpu, memory)) = observation.utilization {
        insert_finite(&mut metrics, "nvidia_gpu_utilization", Some(gpu as f64));
        insert_finite(
            &mut metrics,
            "nvidia_memory_utilization",
            Some(memory as f64),
        );
    }
    insert_finite(
        &mut metrics,
        "nvidia_memory_used",
        observation.memory_used_bytes.map(bytes_to_gigabytes),
    );
    insert_finite(
        &mut metrics,
        "nvidia_temperature",
        observation.temperature_celsius.map(f64::from),
    );
    insert_finite(
        &mut metrics,
        "nvidia_encoder_utilization",
        observation.encoder_utilization.map(f64::from),
    );
    insert_finite(
        &mut metrics,
        "nvidia_decoder_utilization",
        observation.decoder_utilization.map(f64::from),
    );
    insert_finite(
        &mut metrics,
        "nvidia_sm_utilization",
        // Python clamps to 100.0 after either
        // source resolves a value, not just the process-fallback path.
        observation
            .gpm_sm_utilization
            .or_else(|| {
                observation
                    .sm_utilization
                    .map(|samples| samples.into_iter().map(f64::from).sum::<f64>())
            })
            .map(|value| value.min(100.0)),
    );
    insert_finite(
        &mut metrics,
        "nvidia_jpg_utilization",
        observation.jpg_utilization.map(f64::from),
    );
    insert_finite(
        &mut metrics,
        "nvidia_power_violation",
        observation
            .power_violation_nanoseconds
            .map(nanoseconds_to_microseconds),
    );
    (!metrics.is_empty()).then_some(GpuTelemetryRecord {
        timestamp_ns,
        endpoint_url: NVML_ENDPOINT_URL.to_string(),
        metadata: metadata_from_parts(
            observation.index,
            observation
                .gpu_uuid
                .unwrap_or_else(|| format!("GPU-unknown-{}", observation.index)),
            observation
                .gpu_model_name
                .unwrap_or_else(|| "Unknown GPU".to_string()),
            observation.pci_bus_id,
        ),
        metrics,
    })
}

fn metadata_from_parts(
    index: u32,
    gpu_uuid: String,
    gpu_model_name: String,
    pci_bus_id: Option<String>,
) -> GpuMetadata {
    GpuMetadata {
        gpu_index: index.min(i32::MAX as u32) as i32,
        gpu_uuid,
        gpu_model_name,
        pci_bus_id,
        device: Some(format!("nvidia{index}")),
        hostname: Some("localhost".to_string()),
        namespace: None,
        pod_name: None,
        platform: NVIDIA_GPU_TELEMETRY_PLATFORM.to_string(),
    }
}

fn milliwatts_to_watts(value: u32) -> f64 {
    value as f64 * 1e-3
}

fn millijoules_to_megajoules(value: u64) -> f64 {
    value as f64 * 1e-9
}

fn bytes_to_gigabytes(value: u64) -> f64 {
    value as f64 * 1e-9
}

fn nanoseconds_to_microseconds(value: u64) -> f64 {
    value as f64 * 1e-3
}

fn jpg_utilization(nvml: &Nvml, device: &nvml_wrapper::Device<'_>) -> Option<u32> {
    let symbol = nvml.lib().nvmlDeviceGetJpgUtilization.as_ref().ok()?;
    let mut utilization = 0_u32;
    let mut sampling_period_us = 0_u32;
    // SAFETY: `device` was resolved from `nvml`, the dynamically loaded symbol
    // has the exact `nvmlDeviceGetJpgUtilization` signature, and both output
    // pointers reference initialized writable local storage for this call.
    let status = unsafe { symbol(device.handle(), &mut utilization, &mut sampling_period_us) };
    (status == nvmlReturn_enum_NVML_SUCCESS).then_some(utilization)
}

fn insert_finite(metrics: &mut BTreeMap<String, f64>, name: &str, value: Option<f64>) {
    if let Some(value) = value.filter(|value| value.is_finite()) {
        metrics.insert(name.to_string(), value);
    }
}

fn nvml_error(error: NvmlError) -> GpuTelemetryError {
    GpuTelemetryError::Worker(format!("NVML: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;
    use std::io::Write;
    use std::sync::{Arc, Mutex};

    /// WARN-channel capture, same pattern as
    /// the results `server_metrics` `warn_sources` integration suite.
    #[derive(Clone, Default)]
    struct Capture(Arc<Mutex<Vec<u8>>>);

    impl Write for Capture {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[derive(Deserialize)]
    struct FixtureRecord {
        timestamp_ns: i64,
        telemetry_source_url: String,
        gpu_index: i32,
        gpu_uuid: String,
        gpu_model_name: String,
        pci_bus_id: Option<String>,
        device: Option<String>,
        hostname: Option<String>,
        platform: String,
        telemetry_data: BTreeMap<String, f64>,
    }

    impl FixtureRecord {
        fn into_record(self) -> GpuTelemetryRecord {
            GpuTelemetryRecord {
                timestamp_ns: self.timestamp_ns,
                endpoint_url: self.telemetry_source_url,
                metadata: GpuMetadata {
                    gpu_index: self.gpu_index,
                    gpu_uuid: self.gpu_uuid,
                    gpu_model_name: self.gpu_model_name,
                    pci_bus_id: self.pci_bus_id,
                    device: self.device,
                    hostname: self.hostname,
                    namespace: None,
                    pod_name: None,
                    platform: self.platform,
                },
                metrics: self.telemetry_data,
            }
        }
    }

    #[test]
    fn origin_main_fixture_assembles_complete_native_nvml_record() {
        let fixture = serde_json::from_str::<Vec<FixtureRecord>>(include_str!(
            "../../tests/gpu_telemetry/data/gpu_telemetry/nvml_origin_main.json"
        ))
        .unwrap()
        .pop()
        .unwrap();
        let actual = record_from_observation(
            fixture.timestamp_ns,
            NvmlDeviceObservation {
                index: 0,
                gpu_uuid: Some("GPU-nvml".to_string()),
                gpu_model_name: Some("H100".to_string()),
                pci_bus_id: Some("0000:01:00.0".to_string()),
                power_millwatts: Some(250_000),
                energy_millijoules: Some(3_000_000),
                utilization: Some((80, 40)),
                memory_used_bytes: Some(12_000_000_000),
                temperature_celsius: Some(65),
                encoder_utilization: Some(34),
                decoder_utilization: Some(12),
                gpm_sm_utilization: None,
                sm_utilization: Some(vec![25]),
                jpg_utilization: Some(56),
                power_violation_nanoseconds: Some(4_000),
            },
        );
        assert_eq!(actual, Some(fixture.into_record()));
    }

    #[test]
    fn gpm_sm_utilization_precedes_process_fallback() {
        let record = record_from_observation(
            123,
            NvmlDeviceObservation {
                index: 0,
                gpu_uuid: None,
                gpu_model_name: None,
                pci_bus_id: None,
                power_millwatts: None,
                energy_millijoules: None,
                utilization: None,
                memory_used_bytes: None,
                temperature_celsius: None,
                encoder_utilization: None,
                decoder_utilization: None,
                gpm_sm_utilization: Some(41.5),
                sm_utilization: Some(vec![80, 40]),
                jpg_utilization: None,
                power_violation_nanoseconds: None,
            },
        )
        .expect("GPM SM utilization produces a telemetry record");

        assert_eq!(record.metrics["nvidia_sm_utilization"], 41.5);
    }

    #[test]
    fn gpm_sm_utilization_above_100_is_clamped_same_as_the_fallback_path() {
        // Python clamps `min(sm_util, 100.0)`
        // after either the GPM or the process-fallback path resolves a value;
        // a transient GPM reading above 100 (rounding, MIG/vGPU edge cases)
        // must be clamped exactly like the fallback path already is.
        let record = record_from_observation(
            123,
            NvmlDeviceObservation {
                index: 0,
                gpu_uuid: None,
                gpu_model_name: None,
                pci_bus_id: None,
                power_millwatts: None,
                energy_millijoules: None,
                utilization: None,
                memory_used_bytes: None,
                temperature_celsius: None,
                encoder_utilization: None,
                decoder_utilization: None,
                gpm_sm_utilization: Some(103.2),
                sm_utilization: None,
                jpg_utilization: None,
                power_violation_nanoseconds: None,
            },
        )
        .expect("GPM SM utilization produces a telemetry record");

        assert_eq!(record.metrics["nvidia_sm_utilization"], 100.0);
    }

    #[test]
    fn process_utilization_cursor_only_returns_new_samples() {
        let mut timestamps = BTreeMap::new();
        let first = process_sm_utilization(&mut timestamps, 0, |timestamp| {
            assert_eq!(timestamp, None);
            Ok::<_, ()>(vec![(100, 40), (120, 60)])
        });
        assert_eq!(first, Some(vec![40, 60]));
        assert_eq!(timestamps.get(&0), Some(&120));

        let second = process_sm_utilization(&mut timestamps, 0, |timestamp| {
            assert_eq!(timestamp, Some(120));
            Ok::<_, ()>(vec![(140, 75)])
        });
        assert_eq!(second, Some(vec![75]));
        assert_eq!(timestamps.get(&0), Some(&140));
    }

    #[test]
    fn process_utilization_cursor_preserves_timestamp_on_empty_or_error() {
        let mut timestamps = BTreeMap::from([(0, 120)]);
        assert_eq!(
            process_sm_utilization(&mut timestamps, 0, |_| Ok::<_, ()>(Vec::new())),
            Some(Vec::new())
        );
        assert_eq!(timestamps.get(&0), Some(&120));
        assert_eq!(
            process_sm_utilization(&mut timestamps, 0, |_| Err::<Vec<(u64, u32)>, _>(())),
            None
        );
        assert_eq!(timestamps.get(&0), Some(&120));
    }

    #[test]
    fn process_sm_utilization_is_used_without_gpm() {
        let record = record_from_observation(
            123,
            NvmlDeviceObservation {
                index: 0,
                gpu_uuid: None,
                gpu_model_name: None,
                pci_bus_id: None,
                power_millwatts: None,
                energy_millijoules: None,
                utilization: None,
                memory_used_bytes: None,
                temperature_celsius: None,
                encoder_utilization: None,
                decoder_utilization: None,
                gpm_sm_utilization: None,
                sm_utilization: Some(vec![80, 40]),
                jpg_utilization: None,
                power_violation_nanoseconds: None,
            },
        )
        .expect("process SM utilization produces a telemetry record");

        assert_eq!(record.metrics["nvidia_sm_utilization"], 100.0);
    }

    #[test]
    fn energy_probe_classification_matches_oracle_permanence() {
        // Oracle (`_init_energy_for_device`): only
        // NVMLError_NotSupported and NVMLError_FunctionNotFound disable the
        // counter; every other NVMLError keeps it enabled for retry.
        assert!(matches!(
            classify_energy_probe(Ok(5_000_000)),
            EnergyCounterProbe::Supported
        ));
        for error in [
            NvmlError::NotSupported,
            NvmlError::FunctionNotFound,
            // A driver that does not export the symbol reaches pynvml as
            // NVMLError_FunctionNotFound and nvml-wrapper as
            // FailedToLoadSymbol; both are permanent.
            NvmlError::FailedToLoadSymbol("nvmlDeviceGetTotalEnergyConsumption".to_string()),
        ] {
            let label = format!("{error:?}");
            assert!(
                matches!(
                    classify_energy_probe(Err(error)),
                    EnergyCounterProbe::Unsupported(_)
                ),
                "permanent: {label}"
            );
        }
        for error in [NvmlError::Unknown, NvmlError::GpuLost] {
            let label = format!("{error:?}");
            assert!(
                matches!(
                    classify_energy_probe(Err(error)),
                    EnergyCounterProbe::Transient(_)
                ),
                "transient: {label}"
            );
        }
    }

    #[test]
    fn energy_error_code_maps_missing_symbol_to_function_not_found() {
        use nvml_wrapper_sys::bindings::{
            nvmlReturn_enum_NVML_ERROR_NOT_SUPPORTED, nvmlReturn_enum_NVML_ERROR_UNKNOWN,
        };
        assert_eq!(
            energy_error_code(NvmlError::FailedToLoadSymbol(
                "nvmlDeviceGetTotalEnergyConsumption".to_string()
            )),
            nvmlReturn_enum_NVML_ERROR_FUNCTION_NOT_FOUND
        );
        assert_eq!(
            energy_error_code(NvmlError::NotSupported),
            nvmlReturn_enum_NVML_ERROR_NOT_SUPPORTED
        );
        assert_eq!(
            energy_error_code(NvmlError::Unknown),
            nvmlReturn_enum_NVML_ERROR_UNKNOWN
        );
    }

    #[test]
    fn nvml_error_table_matches_pynvml_for_known_codes() {
        use nvml_wrapper_sys::bindings::{
            nvmlReturn_enum_NVML_ERROR_GPU_IS_LOST, nvmlReturn_enum_NVML_ERROR_IN_USE,
            nvmlReturn_enum_NVML_ERROR_NOT_SUPPORTED, nvmlReturn_enum_NVML_ERROR_UNKNOWN,
        };
        // The codes the probe warnings actually print.
        assert_eq!(
            nvml_error_table(nvmlReturn_enum_NVML_ERROR_NOT_SUPPORTED),
            Some("Not Supported")
        );
        assert_eq!(
            nvml_error_table(nvmlReturn_enum_NVML_ERROR_FUNCTION_NOT_FOUND),
            Some("Function Not Found")
        );
        assert_eq!(
            nvml_error_table(nvmlReturn_enum_NVML_ERROR_UNKNOWN),
            Some("Unknown Error")
        );
        // The table is pynvml's text, not the driver's ("GPU has fallen off
        // the bus"), which is why the table answers first.
        assert_eq!(
            nvml_error_table(nvmlReturn_enum_NVML_ERROR_GPU_IS_LOST),
            Some("GPU is lost")
        );
        // Codes outside pynvml's table fall through to the driver.
        assert_eq!(nvml_error_table(nvmlReturn_enum_NVML_ERROR_IN_USE), None);
    }

    #[test]
    fn energy_sample_skips_unsupported_device_without_querying() {
        let energy_unsupported = BTreeSet::from([1]);
        assert_eq!(
            energy_sample(&energy_unsupported, 1, || {
                panic!("an unsupported device's counter must not be queried")
            }),
            None
        );
        assert_eq!(energy_sample(&energy_unsupported, 0, || Some(42)), Some(42));
        // A supported device whose sample fails still reports absent, matching
        // the oracle's per-sample `contextlib.suppress(NVMLError)`.
        assert_eq!(energy_sample(&energy_unsupported, 0, || None), None);
    }

    #[test]
    fn energy_unsupported_device_record_omits_energy_keeps_other_metrics() {
        let record = record_from_observation(
            123,
            NvmlDeviceObservation {
                index: 0,
                gpu_uuid: None,
                gpu_model_name: None,
                pci_bus_id: None,
                power_millwatts: Some(250_000),
                energy_millijoules: None,
                utilization: Some((80, 40)),
                memory_used_bytes: Some(12_000_000_000),
                temperature_celsius: Some(65),
                encoder_utilization: None,
                decoder_utilization: None,
                gpm_sm_utilization: Some(41.5),
                sm_utilization: None,
                jpg_utilization: None,
                power_violation_nanoseconds: None,
            },
        )
        .expect("a device without an energy counter still produces a record");

        assert!(!record.metrics.contains_key("nvidia_energy_consumption"));
        assert_eq!(record.metrics["nvidia_power_usage"], 250.0);
        assert_eq!(record.metrics["nvidia_gpu_utilization"], 80.0);
        assert_eq!(record.metrics["nvidia_sm_utilization"], 41.5);
    }

    #[test]
    fn energy_probe_warnings_use_oracle_text_on_warn_channel() {
        // Oracle test `TestPyNVMLEnergyCounterProbe` asserts one WARNING per
        // unsupported GPU naming Volta; the warning, not just the skip, is
        // the deliverable.
        let capture = Capture::default();
        {
            let _guard = tracing::subscriber::set_default(
                tracing_subscriber::fmt()
                    .with_ansi(false)
                    .with_max_level(tracing::Level::WARN)
                    .with_writer({
                        let capture = capture.clone();
                        move || capture.clone()
                    })
                    .finish(),
            );
            warn_energy_probe(0, "Tesla P100", "Not Supported", true);
            warn_energy_probe(1, "H100 NVL", "Function Not Found", true);
            warn_energy_probe(2, "H100 NVL", "Unknown Error", false);
        }
        let output = String::from_utf8(capture.0.lock().unwrap().clone()).unwrap();
        assert_eq!(
            output.matches("energy counter").count(),
            3,
            "one warning per probed failure: {output}"
        );
        assert!(output.contains(
            "GPU 0 (Tesla P100): NVML total energy counter not available (Not Supported). \
             Energy metrics will be absent for this GPU; the counter requires Volta or \
             newer and a driver that exports nvmlDeviceGetTotalEnergyConsumption."
        ));
        assert!(output.contains(
            "GPU 1 (H100 NVL): NVML total energy counter not available (Function Not Found). \
             Energy metrics will be absent for this GPU; the counter requires Volta or \
             newer and a driver that exports nvmlDeviceGetTotalEnergyConsumption."
        ));
        assert!(output.contains(
            "GPU 2 (H100 NVL): energy counter probe failed (Unknown Error); \
             keeping it enabled in case the failure is transient."
        ));
    }
}
