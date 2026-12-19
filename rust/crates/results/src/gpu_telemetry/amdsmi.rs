// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native AMD SMI telemetry collected on the dedicated vendor worker thread.

use std::collections::BTreeMap;
use std::ffi::{c_char, c_void};
use std::rc::Rc;

use libloading::Library;

use crate::gpu_telemetry::model::{AMD_GPU_TELEMETRY_PLATFORM, GpuMetadata, GpuTelemetryRecord};
use crate::gpu_telemetry::source::{GpuScrapeMode, GpuTelemetryError, GpuTelemetrySource};
use crate::gpu_telemetry::vendor_worker::{VendorWorker, VendorWorkerSource};
use aiperf_core::clock::Clock;

const AMDSMI_ENDPOINT_URL: &str = "amdsmi://localhost";
const AMDSMI_SUCCESS: u32 = 0;
const AMDSMI_INIT_AMD_GPUS: u64 = 1 << 1;
const AMDSMI_UUID_LENGTH: u32 = 38;
/// How a generation's `amdsmi_get_power_info` treats `socket_power`.
///
/// A member's presence and its population are separate facts: ROCm 6.4
/// declares `socket_power` first, which moves the `u32` fields to offsets 8
/// and 12, but never writes it. Modelling only presence would read the
/// caller's zeroed buffer as a `0 W` reading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SocketPowerField {
    /// The struct has no `socket_power` member (ROCm 6.0-6.3.3).
    Absent,
    /// The member exists but the library never writes it (ROCm 6.4.x).
    NeverPopulated,
    /// The library writes the member (ROCm 7.x).
    Populated,
}

/// One AMD SMI ABI generation this file can decode, with the C layout it uses.
///
/// Python's collector reaches the vendor through the `amdsmi` Python bindings,
/// which are built against the installed library and therefore decode whichever
/// release ships with it. This file hand-declares the vendor's C structs, so it
/// carries each supported release's layout and selects one at runtime from the
/// version the library reports.
///
/// Only four declarations move between generations, read from the real
/// `include/amd_smi/amdsmi.h` at each ROCm tag:
///
/// | ROCm | `AMDSMI_LIB_VERSION_MAJOR` | SOVERSION | `amdsmi_version_t` | `product_name` | `market_name` | `socket_power` |
/// | --- | --- | --- | --- | --- | --- | --- |
/// | 6.0 | 4 | 23 | leads with `year` | 129 | 64 | absent |
/// | 6.1 | 5 | 24 | leads with `year` | 96 | 64 | absent |
/// | 6.2 | 6 | 24 | leads with `year` | 320 | 256 | absent |
/// | 6.3 | 7 | 24 | leads with `year` | 320 | 256 | absent |
/// | 6.3.3 | 1 | 24 | leads with `year` | 320 | 256 | absent |
/// | 6.4 | 25 | 25 | leads with `year` | 768 | 256 | declared, never written |
/// | 7.0-7.2 | 26 | 26 | leads with `major` | 768 | 256 | populated |
///
/// ROCm 6.3.3 reports major 1 rather than 6.3's 7 while carrying the same
/// structs, so it needs its own row.
///
/// ROCm 6.4's `amdsmi_power_info_t` *declares* `socket_power` first
/// (`amdsmi.h` at `rocm-6.4.0`), which moves `current_socket_power` and
/// `average_socket_power` to offsets 8 and 12, but its
/// `amdsmi_get_power_info_v2` never writes that member: the function
/// pre-fills only the `u32` fields and returns (`amd_smi.cc` at
/// `rocm-6.4.0` and `rocm-6.4.4`). The oracle's docstring calling
/// `socket_power` a ROCm 7.0 addition is therefore right in effect, and the
/// field must be treated as present-but-unpopulated rather than read from the
/// caller's zeroed buffer, which would report a plausible `0 W`.
///
/// Every other field this file reads sits at the same offset in all of them,
/// so those structs are declared once at their largest size and read unchanged.
/// A generation outside this table is refused rather than guessed at: a
/// misdecoded layout would report plausible-looking garbage as telemetry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AmdsmiLayout {
    /// `AMDSMI_LIB_VERSION_MAJOR` reported by this generation.
    library_major: u32,
    /// ROCm releases this generation covers, for diagnostics.
    releases: &'static str,
    /// Offset of `product_name` in `amdsmi_board_info_t`.
    board_product_name_offset: usize,
    /// Length of that `product_name` array.
    board_product_name_length: usize,
    /// Length of `market_name` in `amdsmi_asic_info_t`, which is always first.
    asic_market_name_length: usize,
    /// Whether `amdsmi_power_info_t` declares `socket_power` and whether the
    /// library populates it.
    socket_power: SocketPowerField,
}

/// The supported generations, newest first.
const AMDSMI_LAYOUTS: &[AmdsmiLayout] = &[
    AmdsmiLayout {
        library_major: 26,
        releases: "ROCm 7.0-7.2",
        board_product_name_offset: 768,
        board_product_name_length: 256,
        asic_market_name_length: 256,
        socket_power: SocketPowerField::Populated,
    },
    AmdsmiLayout {
        library_major: 25,
        releases: "ROCm 6.4",
        board_product_name_offset: 768,
        board_product_name_length: 256,
        asic_market_name_length: 256,
        socket_power: SocketPowerField::NeverPopulated,
    },
    AmdsmiLayout {
        library_major: 7,
        releases: "ROCm 6.3",
        board_product_name_offset: 320,
        board_product_name_length: 256,
        asic_market_name_length: 256,
        socket_power: SocketPowerField::Absent,
    },
    AmdsmiLayout {
        library_major: 1,
        releases: "ROCm 6.3.3",
        board_product_name_offset: 320,
        board_product_name_length: 256,
        asic_market_name_length: 256,
        socket_power: SocketPowerField::Absent,
    },
    AmdsmiLayout {
        library_major: 6,
        releases: "ROCm 6.2",
        board_product_name_offset: 320,
        board_product_name_length: 256,
        asic_market_name_length: 256,
        socket_power: SocketPowerField::Absent,
    },
    AmdsmiLayout {
        library_major: 5,
        releases: "ROCm 6.1",
        board_product_name_offset: 96,
        board_product_name_length: 128,
        asic_market_name_length: 64,
        socket_power: SocketPowerField::Absent,
    },
    AmdsmiLayout {
        library_major: 4,
        releases: "ROCm 6.0",
        board_product_name_offset: 129,
        board_product_name_length: 128,
        asic_market_name_length: 64,
        socket_power: SocketPowerField::Absent,
    },
];

/// Shared-object names to try, newest ABI first, then the unversioned
/// development symlink.
///
/// The SOVERSION is the AMD SMI *package* version major, which is not the
/// `AMDSMI_LIB_VERSION_MAJOR` the version query reports (ROCm 6.3.3 reports
/// major 1 while shipping `libamd_smi.so.24`). The versioned names are tried
/// first because they are the sonames the library itself provides; the
/// unversioned `libamd_smi.so` symlink is present in the packaged install but
/// is not guaranteed, so it stays as the last resort.
const AMDSMI_LIBRARY_NAMES: &[&str] = &[
    "libamd_smi.so.26",
    "libamd_smi.so.25",
    "libamd_smi.so.24",
    "libamd_smi.so.23",
    "libamd_smi.so",
];

/// `amdsmi_version_t` is 24 bytes on every supported generation: three or four
/// 32-bit words then the 8-byte `build` pointer, which lands at offset 16 in
/// both shapes.
const AMDSMI_VERSION_STRUCT_SIZE: usize = 24;
/// Buffer size for the version query.
///
/// Headroom over the struct, not a guarantee. The query runs before the
/// generation is known, so it cannot be sized from the library, and the C
/// function receives no capacity and executes before any rejection: a future
/// release that grows `amdsmi_version_t` past this buffer would overrun it
/// regardless of what this file declares. 64 bytes comfortably covers every
/// declaration checked from ROCm 6.0 through 7.2 (all 24 bytes) and leaves room
/// for a plausible addition; only the first 16 bytes are ever read.
const AMDSMI_VERSION_BUFFER_SIZE: usize = 64;
/// The buffer must never be smaller than the struct it receives, or the version
/// query would overrun it.
const _: () = assert!(AMDSMI_VERSION_BUFFER_SIZE >= AMDSMI_VERSION_STRUCT_SIZE);
/// Largest `amdsmi_board_info_t` across the supported generations (ROCm 7.x;
/// ROCm 6.4 is 1536 bytes).
const AMDSMI_BOARD_INFO_SIZE: usize = 1792;
/// Largest `amdsmi_power_info_t` across the supported generations (ROCm 7.x).
const AMDSMI_POWER_INFO_SIZE: usize = 192;
/// The value `amdsmi_get_power_info` leaves in a power field it could not
/// read.
///
/// The library pre-fills every `amdsmi_power_info_t` field with `0xFFFF`
/// before probing and leaves the pre-fill in place when the probe fails
/// (`amd_smi.cc` at `rocm-6.4.0` and `rocm-7.2.4`). Python's binding maps it
/// to `'N/A'`, so it is not a `65535 W` reading.
const AMDSMI_UNSUPPORTED_POWER: u64 = 0xFFFF;
/// The largest `amdsmi_engine_usage_t` activity that is a reading.
///
/// The fields are `uint32_t` percentages that the library widens from the
/// `uint16_t` `average_*_activity` metrics, so an unsupported engine reads
/// `0xFFFF` (e.g. `mm_activity` on Instinct parts). The Python binding's
/// `amdsmi_get_gpu_activity` maps exactly `0xFFFF` to `'N/A'`
/// (`amdsmi_interface.py` at `rocm-6.1.0` through `rocm-7.2.4`). Rejecting
/// every value above 100 is a deliberate native tightening: it mirrors the
/// binding's `amdsmi_get_gpu_metrics_info` handling of the same metrics via
/// `_validate_if_max_uint(..., isActivity=True)` (`rocm-6.3.0` and later), and
/// is stricter than the Python AIPerf collector, which would emit such a value.
/// Such a value is absent, not a percentage.
const AMDSMI_MAX_ACTIVITY_PERCENT: u32 = 100;
/// `AMDSMI_MEM_TYPE_VRAM`, the first discriminant of `amdsmi_memory_type_t`.
/// Python names it `amdsmi.AmdSmiMemoryType.VRAM`.
const AMDSMI_MEM_TYPE_VRAM: u32 = 0;
/// `AMDSMI_TEMPERATURE_TYPE_HOTSPOT` from `amdsmi_temperature_type_t`.
///
/// The header defines `AMDSMI_TEMPERATURE_TYPE_JUNCTION` as an alias of this
/// value, commented "Synonymous with HOTSPOT" (`amdsmi.h:465-466`, ROCm 7.2.4).
/// Python's JUNCTION-then-HOTSPOT fallback is
/// therefore two trials at one sensor, and this single read matches it.
const AMDSMI_TEMPERATURE_TYPE_HOTSPOT: u32 = 1;
/// `AMDSMI_TEMP_CURRENT`, the metric selector of `amdsmi_temperature_metric_t`.
const AMDSMI_TEMP_CURRENT: u32 = 0;

/// Native local AMD telemetry source backed by the runtime-loaded AMD SMI library.
pub struct AmdSmiTelemetrySource {
    worker: VendorWorkerSource,
}

impl AmdSmiTelemetrySource {
    /// Initializes AMD SMI on its dedicated vendor worker thread.
    pub async fn spawn(
        clock: Rc<dyn Clock>,
        request_timeout_ns: i64,
    ) -> Result<Self, GpuTelemetryError> {
        Ok(Self {
            worker: VendorWorkerSource::spawn_with_timeout(
                clock,
                AMDSMI_ENDPOINT_URL,
                request_timeout_ns,
                || Ok(Box::new(AmdSmiWorker::new()?)),
            )
            .await?,
        })
    }
}

#[async_trait::async_trait(?Send)]
impl GpuTelemetrySource for AmdSmiTelemetrySource {
    fn endpoint_url(&self) -> &str {
        self.worker.endpoint_url()
    }

    async fn scrape(
        &self,
        mode: GpuScrapeMode,
    ) -> Result<Option<crate::gpu_telemetry::GpuScrape>, GpuTelemetryError> {
        self.worker.scrape(mode).await
    }

    async fn shutdown(&self) -> Result<(), GpuTelemetryError> {
        self.worker.shutdown().await
    }
}

type SocketHandle = *mut c_void;
type ProcessorHandle = *mut c_void;
type InitFn = unsafe extern "C" fn(u64) -> u32;
type ShutdownFn = unsafe extern "C" fn() -> u32;
type VersionFn = unsafe extern "C" fn(*mut AmdsmiVersion) -> u32;
type SocketHandlesFn = unsafe extern "C" fn(*mut u32, *mut SocketHandle) -> u32;
type ProcessorHandlesFn = unsafe extern "C" fn(SocketHandle, *mut u32, *mut ProcessorHandle) -> u32;
type UuidFn = unsafe extern "C" fn(ProcessorHandle, *mut u32, *mut c_char) -> u32;
type BdfFn = unsafe extern "C" fn(ProcessorHandle, *mut AmdsmiBdf) -> u32;
type AsicInfoFn = unsafe extern "C" fn(ProcessorHandle, *mut AmdsmiAsicInfo) -> u32;
type BoardInfoFn = unsafe extern "C" fn(ProcessorHandle, *mut AmdsmiBoardInfo) -> u32;
type PowerInfoFn = unsafe extern "C" fn(ProcessorHandle, *mut AmdsmiPowerInfo) -> u32;
type EnergyCountFn = unsafe extern "C" fn(ProcessorHandle, *mut u64, *mut f32, *mut u64) -> u32;
type ActivityFn = unsafe extern "C" fn(ProcessorHandle, *mut AmdsmiEngineUsage) -> u32;
type MemoryUsageFn = unsafe extern "C" fn(ProcessorHandle, u32, *mut u64) -> u32;
type TemperatureFn = unsafe extern "C" fn(ProcessorHandle, u32, u32, *mut i64) -> u32;
type EccCountFn = unsafe extern "C" fn(ProcessorHandle, *mut AmdsmiErrorCount) -> u32;
type GpuMetricsFn = unsafe extern "C" fn(ProcessorHandle, *mut AmdsmiGpuMetrics) -> u32;

/// `amdsmi_version_t`, held as raw bytes because its shape depends on the
/// generation being detected: ROCm 6.x leads with `year`, ROCm 7.x with
/// `major`.
#[repr(C, align(8))]
struct AmdsmiVersion {
    bytes: [u8; AMDSMI_VERSION_BUFFER_SIZE],
}

/// `amdsmi_board_info_t`, held at the largest supported size. A shorter
/// generation writes only its own prefix, so the zeroed tail keeps the
/// remaining bytes defined and terminates the bounded string read.
#[repr(C, align(8))]
struct AmdsmiBoardInfo {
    bytes: [u8; AMDSMI_BOARD_INFO_SIZE],
}

/// `amdsmi_power_info_t`, held at the largest supported size for the same
/// reason as [`AmdsmiBoardInfo`].
#[repr(C, align(8))]
struct AmdsmiPowerInfo {
    bytes: [u8; AMDSMI_POWER_INFO_SIZE],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AmdsmiBdf {
    as_uint: u64,
}

/// `amdsmi_asic_info_t`, declared at its largest supported size (ROCm 6.4+).
/// `market_name` is first in every generation, so only its length varies; the
/// layout carries that length and the read stays inside it.
#[repr(C)]
#[derive(Clone, Copy)]
struct AmdsmiAsicInfo {
    market_name: [c_char; 256],
    vendor_id: u32,
    vendor_name: [c_char; 256],
    subvendor_id: u32,
    device_id: u64,
    rev_id: u32,
    asic_serial: [c_char; 256],
    oam_id: u32,
    num_of_compute_units: u32,
    target_graphics_version: u64,
    subsystem_id: u32,
    reserved: [u32; 21],
}

/// `amdsmi_engine_usage_t`. Identical in every supported generation.
#[repr(C)]
#[derive(Clone, Copy)]
struct AmdsmiEngineUsage {
    gfx_activity: u32,
    umc_activity: u32,
    mm_activity: u32,
    reserved: [u32; 13],
}

/// `amdsmi_error_count_t`, declared at its largest supported size. The 64-byte
/// shape with `deferred_count` starts at ROCm 6.1; ROCm 6.0 is 32 bytes.
/// `uncorrectable_count` sits at the same offset in every generation, and a
/// shorter write leaves the tail zeroed.
#[repr(C)]
#[derive(Clone, Copy)]
struct AmdsmiErrorCount {
    correctable_count: u64,
    uncorrectable_count: u64,
    deferred_count: u64,
    reserved: [u64; 5],
}

/// `amdsmi_gpu_metrics_t`. The two throttle fields sit at the same offset in
/// every supported generation, so only the padding is hand-computed.
#[repr(C, align(8))]
struct AmdsmiGpuMetrics {
    common_header: [u8; 4],
    _prefix: [u8; 64],
    throttle_status: u32,
    _to_independent_throttle_status: [u8; 40],
    independent_throttle_status: u64,
    _remaining: [u8; 4424],
}

/// One enumerated GPU plus the identity resolved for it once at initialization.
///
/// UUID, product name, and BDF are fixed for the lifetime of the process, so
/// they are read during `initialize` and reused on every scrape rather than
/// re-queried per cycle, matching Python's `_build_gpu_state`.
struct AmdSmiDevice {
    // Opaque C handles never leave this dedicated worker thread. Store their
    // address representation so the worker object itself remains movable into it.
    address: usize,
    metadata: GpuMetadata,
}

struct AmdSmiWorker {
    library: Library,
    /// The generation this library reported once `amdsmi_init` ran; every
    /// struct read below is decoded with it.
    ///
    /// Resolved in `initialize_devices` rather than at construction because
    /// `amdsmi_get_lib_version` is init-gated on ROCm 6.0-6.3.
    layout: Option<AmdsmiLayout>,
    devices: Vec<AmdSmiDevice>,
    is_initialized: bool,
}

impl AmdSmiWorker {
    fn new() -> Result<Self, GpuTelemetryError> {
        Ok(Self {
            library: load_library()?,
            layout: None,
            devices: Vec::new(),
            is_initialized: false,
        })
    }

    fn symbol<T>(&self, name: &[u8]) -> Result<libloading::Symbol<'_, T>, GpuTelemetryError> {
        unsafe { self.library.get(name) }
            .map_err(|error| GpuTelemetryError::Worker(format!("loading AMD SMI symbol: {error}")))
    }

    fn initialize_devices(&mut self) -> Result<(), GpuTelemetryError> {
        let init = self.symbol::<InitFn>(b"amdsmi_init\0")?;
        status(
            unsafe { init(AMDSMI_INIT_AMD_GPUS) },
            "initializing AMD SMI",
        )?;
        self.is_initialized = true;
        // `amdsmi_get_lib_version` opens with `AMDSMI_CHECK_INIT()` on ROCm
        // 6.0-6.3 (`amd_smi.cc`), so the version query can only run after
        // `amdsmi_init`. ROCm 6.4 dropped the gate, which is why the ordering
        // was invisible while only major 26 was accepted.
        let layout = detect_layout(&self.library)?;
        self.layout = Some(layout);
        let sockets = enumerate_sockets(&self.library)?;
        for socket in sockets {
            for handle in enumerate_processors(&self.library, socket)? {
                let index = self.devices.len();
                self.devices.push(AmdSmiDevice {
                    address: handle as usize,
                    metadata: observe_device_identity(&self.library, layout, handle, index),
                });
            }
        }
        if self.devices.is_empty() {
            return Err(GpuTelemetryError::Worker(
                "AMD SMI initialized but no AMD GPUs are available".to_string(),
            ));
        }
        Ok(())
    }
}

/// Loads the AMD SMI shared object, newest supported ABI first.
fn load_library() -> Result<Library, GpuTelemetryError> {
    let mut failures = Vec::with_capacity(AMDSMI_LIBRARY_NAMES.len());
    for name in AMDSMI_LIBRARY_NAMES {
        match unsafe { Library::new(name) } {
            Ok(library) => return Ok(library),
            Err(error) => failures.push(format!("{name}: {error}")),
        }
    }
    // Every attempt is reported: the newest name can fail for a reason worth
    // reading (a broken transitive dependency) while the older names simply do
    // not exist, and keeping only the last would hide the actionable one.
    Err(GpuTelemetryError::Worker(format!(
        "loading AMD SMI: {}",
        failures.join("; ")
    )))
}

/// Names every supported release in a refusal, so the reader knows which ROCm
/// to install.
fn unsupported_abi_message(major: u32, minor: u32, release: u32) -> String {
    let supported = AMDSMI_LAYOUTS
        .iter()
        .map(|layout| layout.releases)
        .collect::<Vec<_>>()
        .join(", ");
    format!("unsupported AMD SMI ABI {major}.{minor}.{release}; supported releases are {supported}")
}

/// Selects the layout for a reported `amdsmi_version_t` image.
///
/// Both shapes are 24 bytes, so the shape is inferred from the leading word:
/// every ROCm 6.x release leads with a two-digit `year` (23 for 6.0, 24 for
/// 6.1-6.3, 25 for 6.4) and ROCm 7.0 dropped that word, leading with a
/// `major` of 26 or higher. ROCm 6.4 is the last 6.x release, so no supported
/// `year` reaches 26 and the split is unambiguous for the whole release line.
/// A generation outside the table is refused, and the refusal names the decoded
/// triple so a misdecode stays visible instead of silently reporting a
/// different release.
fn layout_for_version(bytes: &[u8]) -> Result<AmdsmiLayout, GpuTelemetryError> {
    let leading = read_u32(bytes, 0).unwrap_or(0);
    let major_offset = if leading < 26 { 4 } else { 0 };
    let major = read_u32(bytes, major_offset).unwrap_or(0);
    AMDSMI_LAYOUTS
        .iter()
        .copied()
        .find(|layout| layout.library_major == major)
        .ok_or_else(|| {
            GpuTelemetryError::Worker(unsupported_abi_message(
                major,
                read_u32(bytes, major_offset + 4).unwrap_or(0),
                read_u32(bytes, major_offset + 8).unwrap_or(0),
            ))
        })
}

/// Queries the library version and selects the layout it reports.
fn detect_layout(library: &Library) -> Result<AmdsmiLayout, GpuTelemetryError> {
    let version =
        unsafe { library.get::<VersionFn>(b"amdsmi_get_lib_version\0") }.map_err(|error| {
            GpuTelemetryError::Worker(format!("loading AMD SMI version query: {error}"))
        })?;
    let mut reported = AmdsmiVersion {
        bytes: [0; AMDSMI_VERSION_BUFFER_SIZE],
    };
    status(
        unsafe { version(&mut reported) },
        "querying AMD SMI library version",
    )?;
    layout_for_version(&reported.bytes)
}

impl VendorWorker for AmdSmiWorker {
    fn initialize(&mut self) -> Result<(), GpuTelemetryError> {
        self.initialize_devices()
    }

    fn scrape(&mut self, timestamp_ns: i64) -> Result<Vec<GpuTelemetryRecord>, GpuTelemetryError> {
        let Some(layout) = self.layout else {
            return Err(GpuTelemetryError::Worker(
                "AMD SMI scraped before initialization resolved the ABI generation".to_string(),
            ));
        };
        let mut records = Vec::with_capacity(self.devices.len());
        for device in &self.devices {
            let observation =
                observe_device(&self.library, layout, device.address as ProcessorHandle);
            if let Some(record) =
                record_from_observation(timestamp_ns, &device.metadata, observation)
            {
                records.push(record);
            }
        }
        Ok(records)
    }

    fn shutdown(&mut self) -> Result<(), GpuTelemetryError> {
        self.devices.clear();
        if self.is_initialized {
            let shutdown = self.symbol::<ShutdownFn>(b"amdsmi_shut_down\0")?;
            status(unsafe { shutdown() }, "shutting down AMD SMI")?;
            self.is_initialized = false;
        }
        Ok(())
    }
}

fn enumerate_sockets(library: &Library) -> Result<Vec<SocketHandle>, GpuTelemetryError> {
    let get = unsafe { library.get::<SocketHandlesFn>(b"amdsmi_get_socket_handles\0") }.map_err(
        |error| GpuTelemetryError::Worker(format!("loading AMD SMI socket enumeration: {error}")),
    )?;
    let mut count = 0;
    status(
        unsafe { get(&mut count, std::ptr::null_mut()) },
        "counting AMD SMI sockets",
    )?;
    let mut sockets = vec![std::ptr::null_mut(); count as usize];
    status(
        unsafe { get(&mut count, sockets.as_mut_ptr()) },
        "enumerating AMD SMI sockets",
    )?;
    sockets.truncate(count as usize);
    Ok(sockets)
}

fn enumerate_processors(
    library: &Library,
    socket: SocketHandle,
) -> Result<Vec<ProcessorHandle>, GpuTelemetryError> {
    let get = unsafe { library.get::<ProcessorHandlesFn>(b"amdsmi_get_processor_handles\0") }
        .map_err(|error| {
            GpuTelemetryError::Worker(format!("loading AMD SMI processor enumeration: {error}"))
        })?;
    let mut count = 0;
    status(
        unsafe { get(socket, &mut count, std::ptr::null_mut()) },
        "counting AMD SMI processors",
    )?;
    let mut processors = vec![std::ptr::null_mut(); count as usize];
    status(
        unsafe { get(socket, &mut count, processors.as_mut_ptr()) },
        "enumerating AMD SMI processors",
    )?;
    processors.truncate(count as usize);
    Ok(processors)
}

/// The mutable readings taken on every scrape. GPU identity is deliberately
/// absent: it is resolved once by `observe_device_identity` and cached.
struct AmdSmiDeviceObservation {
    power_candidates: Option<[u64; 3]>,
    activity: Option<(u32, u32, u32)>,
    memory_used_bytes: Option<u64>,
    temperature: Option<i64>,
    ecc_uncorrectable: Option<u64>,
    throttle_status: Option<(u32, u64)>,
    energy: Option<(u64, f32)>,
}

/// Reads the fixed identity of one GPU: UUID, product name, and PCI address.
///
/// Called once per device during worker initialization. Each field falls back
/// to the same placeholder Python uses when the vendor query fails.
fn observe_device_identity(
    library: &Library,
    layout: AmdsmiLayout,
    device: ProcessorHandle,
    index: usize,
) -> GpuMetadata {
    // `c_char` is signed on Linux x86_64 and unsigned on Linux aarch64. The AMD SMI ABI
    // expects a `c_char` buffer, so derive its element type from the ABI
    // rather than assuming the host's signedness.
    let mut uuid = [0 as c_char; AMDSMI_UUID_LENGTH as usize];
    let mut uuid_length = AMDSMI_UUID_LENGTH;
    let gpu_uuid = unsafe { library.get::<UuidFn>(b"amdsmi_get_gpu_device_uuid\0") }
        .ok()
        .filter(|function| unsafe { function(device, &mut uuid_length, uuid.as_mut_ptr()) } == AMDSMI_SUCCESS)
        .and_then(|_| c_string(&uuid));
    let mut board = AmdsmiBoardInfo {
        bytes: [0; AMDSMI_BOARD_INFO_SIZE],
    };
    let gpu_model_name = unsafe { library.get::<BoardInfoFn>(b"amdsmi_get_gpu_board_info\0") }
        .ok()
        .filter(|function| unsafe { function(device, &mut board) } == AMDSMI_SUCCESS)
        .and_then(|_| {
            c_string_bounded(
                &board.bytes,
                layout.board_product_name_offset,
                layout.board_product_name_length,
            )
        })
        .or_else(|| {
            let mut asic: AmdsmiAsicInfo = unsafe { std::mem::zeroed() };
            unsafe { library.get::<AsicInfoFn>(b"amdsmi_get_gpu_asic_info\0") }
                .ok()
                .filter(|function| unsafe { function(device, &mut asic) } == AMDSMI_SUCCESS)
                .and_then(|_| {
                    asic.market_name
                        .get(..layout.asic_market_name_length)
                        .and_then(c_string)
                })
        });
    let mut bdf = AmdsmiBdf { as_uint: 0 };
    let bdf = unsafe { library.get::<BdfFn>(b"amdsmi_get_gpu_device_bdf\0") }
        .ok()
        .filter(|function| unsafe { function(device, &mut bdf) } == AMDSMI_SUCCESS)
        .map(|_| bdf);
    metadata_from_parts(
        index,
        gpu_uuid.unwrap_or_else(|| format!("GPU-unknown-{index}")),
        gpu_model_name.unwrap_or_else(|| "Unknown AMD GPU".to_string()),
        bdf.map(pci_bus_id),
    )
}

/// Reads the per-scrape metrics of one GPU. Identity is not re-queried here.
fn observe_device(
    library: &Library,
    layout: AmdsmiLayout,
    device: ProcessorHandle,
) -> AmdSmiDeviceObservation {
    let mut power = AmdsmiPowerInfo {
        bytes: [0; AMDSMI_POWER_INFO_SIZE],
    };
    let power_candidates = unsafe { library.get::<PowerInfoFn>(b"amdsmi_get_power_info\0") }
        .ok()
        .filter(|function| unsafe { function(device, &mut power) } == AMDSMI_SUCCESS)
        .and_then(|_| decode_power_candidates(&power, layout));
    let mut activity: AmdsmiEngineUsage = unsafe { std::mem::zeroed() };
    let activity = unsafe { library.get::<ActivityFn>(b"amdsmi_get_gpu_activity\0") }
        .ok()
        .filter(|function| unsafe { function(device, &mut activity) } == AMDSMI_SUCCESS)
        .map(|_| {
            (
                activity.gfx_activity,
                activity.umc_activity,
                activity.mm_activity,
            )
        });
    let mut memory_used_bytes = 0_u64;
    let memory_used_bytes =
        unsafe { library.get::<MemoryUsageFn>(b"amdsmi_get_gpu_memory_usage\0") }
            .ok()
            .filter(|function| unsafe {
                function(device, AMDSMI_MEM_TYPE_VRAM, &mut memory_used_bytes)
            } == AMDSMI_SUCCESS)
            .map(|_| memory_used_bytes);
    let mut temperature = 0_i64;
    let temperature = unsafe { library.get::<TemperatureFn>(b"amdsmi_get_temp_metric\0") }
        .ok()
        .filter(|function| unsafe {
            function(
                device,
                AMDSMI_TEMPERATURE_TYPE_HOTSPOT,
                AMDSMI_TEMP_CURRENT,
                &mut temperature,
            )
        } == AMDSMI_SUCCESS)
        .map(|_| temperature);
    let mut ecc: AmdsmiErrorCount = unsafe { std::mem::zeroed() };
    let ecc_uncorrectable =
        unsafe { library.get::<EccCountFn>(b"amdsmi_get_gpu_total_ecc_count\0") }
            .ok()
            .filter(|function| unsafe { function(device, &mut ecc) } == AMDSMI_SUCCESS)
            .map(|_| ecc.uncorrectable_count);
    let mut gpu_metrics: AmdsmiGpuMetrics = unsafe { std::mem::zeroed() };
    let throttle_status = unsafe { library.get::<GpuMetricsFn>(b"amdsmi_get_gpu_metrics_info\0") }
        .ok()
        .filter(|function| unsafe { function(device, &mut gpu_metrics) } == AMDSMI_SUCCESS)
        .map(|_| {
            (
                gpu_metrics.throttle_status,
                gpu_metrics.independent_throttle_status,
            )
        });
    let mut energy = 0_u64;
    let mut resolution = 0_f32;
    let mut timestamp = 0_u64;
    let energy = unsafe { library.get::<EnergyCountFn>(b"amdsmi_get_energy_count\0") }
        .ok()
        .filter(|function| unsafe { function(device, &mut energy, &mut resolution, &mut timestamp) } == AMDSMI_SUCCESS)
        .map(|_| (energy, resolution));
    AmdSmiDeviceObservation {
        power_candidates,
        activity,
        memory_used_bytes,
        temperature,
        ecc_uncorrectable,
        throttle_status,
        energy,
    }
}

fn record_from_observation(
    timestamp_ns: i64,
    metadata: &GpuMetadata,
    observation: AmdSmiDeviceObservation,
) -> Option<GpuTelemetryRecord> {
    let mut metrics = BTreeMap::new();
    insert_finite(
        &mut metrics,
        "amd_power",
        observation.power_candidates.and_then(|values| {
            // Python's `_numeric` accepts a genuine 0.0 reading from any of
            // the three candidate fields as valid, and maps only the vendor's
            // `0xFFFF` sentinel (surfaced as the 'N/A' string) to "absent".
            // Do not exclude a real 0 here; `is_supported_power_reading`
            // rejects only the sentinel and out-of-range values.
            values
                .into_iter()
                .find(|value| is_supported_power_reading(*value))
                .map(|value| value as f64)
        }),
    );
    if let Some((gfx, umc, mm)) = observation.activity {
        insert_finite(
            &mut metrics,
            "amd_gfx_activity",
            valid_activity(gfx).map(f64::from),
        );
        insert_finite(
            &mut metrics,
            "amd_umc_activity",
            valid_activity(umc).map(f64::from),
        );
        insert_finite(
            &mut metrics,
            "amd_mm_activity",
            valid_activity(mm).map(f64::from),
        );
    }
    insert_finite(
        &mut metrics,
        "amd_memory_used",
        observation
            .memory_used_bytes
            .filter(|value| *value != u64::MAX)
            .map(bytes_to_gigabytes),
    );
    insert_finite(
        &mut metrics,
        "amd_temperature",
        observation
            .temperature
            .filter(|value| *value != i64::MAX)
            .map(|value| {
                let value = value as f64;
                if value > 200.0 { value * 1e-3 } else { value }
            }),
    );
    insert_finite(
        &mut metrics,
        "amd_ecc_uncorrectable",
        observation
            .ecc_uncorrectable
            .filter(|value| *value != u64::MAX)
            .map(|value| value as f64),
    );
    insert_finite(
        &mut metrics,
        "amd_throttle_status",
        observation
            .throttle_status
            .and_then(|(status, independent)| throttle_status_value(status, independent)),
    );
    insert_finite(
        &mut metrics,
        "amd_energy_consumption",
        observation
            .energy
            .map(|(count, resolution)| energy_count_to_megajoules(count, resolution)),
    );
    (!metrics.is_empty()).then_some(GpuTelemetryRecord {
        timestamp_ns,
        endpoint_url: AMDSMI_ENDPOINT_URL.to_string(),
        metadata: metadata.clone(),
        metrics,
    })
}

fn metadata_from_parts(
    index: usize,
    gpu_uuid: String,
    gpu_model_name: String,
    pci_bus_id: Option<String>,
) -> GpuMetadata {
    GpuMetadata {
        gpu_index: index.min(i32::MAX as usize) as i32,
        gpu_uuid,
        gpu_model_name,
        pci_bus_id,
        device: Some(format!("amd{index}")),
        hostname: Some("localhost".to_string()),
        namespace: None,
        pod_name: None,
        platform: AMD_GPU_TELEMETRY_PLATFORM.to_string(),
    }
}

fn pci_bus_id(bdf: AmdsmiBdf) -> String {
    format!(
        "{:04x}:{:02x}:{:02x}.{}",
        bdf.as_uint >> 16,
        (bdf.as_uint >> 8) & 0xff,
        (bdf.as_uint >> 3) & 0x1f,
        bdf.as_uint & 0x7,
    )
}

fn valid_activity(value: u32) -> Option<u32> {
    (value <= AMDSMI_MAX_ACTIVITY_PERCENT).then_some(value)
}

fn bytes_to_gigabytes(value: u64) -> f64 {
    value as f64 * 1e-9
}

fn energy_count_to_megajoules(count: u64, resolution: f32) -> f64 {
    count as f64 * resolution as f64 * 1e-12
}

fn is_throttled(status: u32, independent_status: u64) -> bool {
    status != 0 || independent_status != 0
}

fn throttle_status_value(status: u32, independent_status: u64) -> Option<f64> {
    let status = (status != u32::MAX).then_some(status);
    let independent_status = (independent_status != u64::MAX).then_some(independent_status);
    match (status, independent_status) {
        (None, None) => None,
        (status, independent_status) => Some(f64::from(is_throttled(
            status.unwrap_or(0),
            independent_status.unwrap_or(0),
        ))),
    }
}

fn insert_finite(metrics: &mut BTreeMap<String, f64>, name: &str, value: Option<f64>) {
    if let Some(value) = value.filter(|value| value.is_finite() && *value < u32::MAX as f64) {
        metrics.insert(name.to_string(), value);
    }
}

fn c_string(value: &[c_char]) -> Option<String> {
    // `byte.to_ne_bytes()[0]` preserves the C-string byte on signed/unsigned `c_char`,
    // avoiding `clippy::unnecessary_cast` on Linux aarch64.
    let bytes = value
        .iter()
        .map(|byte| byte.to_ne_bytes()[0])
        .collect::<Vec<_>>();
    c_string_bytes(&bytes)
}

/// Decodes a NUL-terminated string from `offset`, reading at most `length`
/// bytes so a full field cannot run into the next one.
fn c_string_bounded(buffer: &[u8], offset: usize, length: usize) -> Option<String> {
    c_string_bytes(buffer.get(offset..offset.checked_add(length)?)?)
}

fn c_string_bytes(bytes: &[u8]) -> Option<String> {
    let end = bytes.iter().position(|byte| *byte == 0)?;
    std::str::from_utf8(&bytes[..end])
        .ok()
        .map(ToOwned::to_owned)
}

/// Reads a native-endian `u32` from a vendor-written struct image.
///
/// The AMD SMI ABI is a native C ABI, so the read is native-endian to match
/// however the vendor library wrote the field. Returns `None` rather than
/// panicking when the offset falls outside the buffer.
fn read_u32(buffer: &[u8], offset: usize) -> Option<u32> {
    let bytes: [u8; 4] = buffer
        .get(offset..offset.checked_add(4)?)?
        .try_into()
        .ok()?;
    Some(u32::from_ne_bytes(bytes))
}

/// Reads a native-endian `u64` from a vendor-written struct image.
fn read_u64(buffer: &[u8], offset: usize) -> Option<u64> {
    let bytes: [u8; 8] = buffer
        .get(offset..offset.checked_add(8)?)?
        .try_into()
        .ok()?;
    Some(u64::from_ne_bytes(bytes))
}

/// Reads the three power candidates in Python's probe order.
///
/// Python looks up the `socket_power` key first, but that key only exists in
/// the binding's dict when the generation's `amdsmi_power_info_t` declares the
/// member. ROCm 6.4 declares it without ever populating it, so the lookup
/// yields the value the caller's buffer holds rather than a reading; this
/// function therefore fills both the absent and the never-populated slot with
/// the ABI's own unsupported sentinel, keeping one probe order for every
/// generation while never treating unpopulated bytes as a wattage.
///
/// The `u32` fields sit at offsets 8 and 12 whenever `socket_power` is
/// declared, even on ROCm 6.4 where the member is never written, because its
/// 8-byte slot still precedes them.
fn decode_power_candidates(power: &AmdsmiPowerInfo, layout: AmdsmiLayout) -> Option<[u64; 3]> {
    let (current_offset, average_offset) = match layout.socket_power {
        SocketPowerField::Absent => (0, 4),
        SocketPowerField::NeverPopulated | SocketPowerField::Populated => (8, 12),
    };
    let socket_power = match layout.socket_power {
        SocketPowerField::Populated => read_u64(&power.bytes, 0)?,
        SocketPowerField::Absent | SocketPowerField::NeverPopulated => AMDSMI_UNSUPPORTED_POWER,
    };
    let current = u64::from(read_u32(&power.bytes, current_offset)?);
    let average = u64::from(read_u32(&power.bytes, average_offset)?);
    Some([socket_power, current, average])
}

/// Whether a decoded power candidate is a reading rather than an
/// unsupported-value marker.
///
/// The vendor's own marker is `0xFFFF`; the upper bound additionally rejects a
/// value that cannot be a wattage in the field's `u32` range. A genuine `0` is
/// a real reading and stays a candidate.
fn is_supported_power_reading(value: u64) -> bool {
    value != AMDSMI_UNSUPPORTED_POWER && value < u32::MAX as u64
}

fn status(result: u32, operation: &str) -> Result<(), GpuTelemetryError> {
    (result == AMDSMI_SUCCESS).then_some(()).ok_or_else(|| {
        GpuTelemetryError::Worker(format!("AMD SMI {operation} failed with status {result}"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;
    use std::mem::offset_of;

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

    /// Identity a device gets when every vendor identity query fails.
    fn unknown_metadata() -> GpuMetadata {
        metadata_from_parts(
            0,
            "GPU-unknown-0".to_string(),
            "Unknown AMD GPU".to_string(),
            None,
        )
    }

    #[test]
    fn origin_main_fixture_assembles_complete_native_amdsmi_record() {
        let fixture = serde_json::from_str::<Vec<FixtureRecord>>(include_str!(
            "../../tests/gpu_telemetry/data/gpu_telemetry/amdsmi_origin_main.json"
        ))
        .unwrap()
        .pop()
        .unwrap();
        let actual = record_from_observation(
            fixture.timestamp_ns,
            &metadata_from_parts(
                0,
                "GPU-amd".to_string(),
                "MI300X".to_string(),
                Some(pci_bus_id(AmdsmiBdf {
                    as_uint: (0x41_u64 << 8),
                })),
            ),
            AmdSmiDeviceObservation {
                power_candidates: Some([300, 0, 0]),
                activity: Some((70, 30, 0xFFFF)),
                memory_used_bytes: Some(16_000_000_000),
                temperature: Some(72),
                ecc_uncorrectable: Some(3),
                throttle_status: Some((0, 1)),
                energy: Some((2_000_000, 2.0)),
            },
        );
        assert_eq!(actual, Some(fixture.into_record()));
    }

    #[test]
    fn genuine_zero_power_reading_is_kept_not_skipped_to_the_next_candidate() {
        // Python's `_numeric` accepts a genuine 0.0 power
        // reading as valid, not "unsupported" -- only a non-numeric sentinel
        // (e.g. the 'N/A' string) maps to None there. The first candidate
        // (`socket_power`) reading exactly 0 must be reported as 0, not
        // silently skipped in favor of the second candidate.
        let record = record_from_observation(
            1,
            &unknown_metadata(),
            AmdSmiDeviceObservation {
                power_candidates: Some([0, 250, 0]),
                activity: None,
                memory_used_bytes: None,
                temperature: None,
                ecc_uncorrectable: None,
                throttle_status: None,
                energy: None,
            },
        )
        .unwrap();
        assert_eq!(record.metrics.get("amd_power"), Some(&0.0));
    }

    /// The library widens the `uint16_t` activity metrics into the
    /// `uint32_t` fields, so an unsupported engine reads `0xFFFF` (MI300X
    /// `mm_activity`), which the binding's `amdsmi_get_gpu_activity` maps to
    /// `'N/A'`. Any other value above 100 is also dropped, a native tightening
    /// matching the binding's `amdsmi_get_gpu_metrics_info` handling
    /// (`rocm-6.3.0`+) and stricter than the Python AIPerf collector. Neither is
    /// a percentage, so the field is left out; 0 and 100 are readings.
    #[test]
    fn unsupported_or_out_of_range_activity_is_absent_not_a_percentage() {
        let activity_metrics = |activity: (u32, u32, u32)| {
            record_from_observation(
                1,
                &unknown_metadata(),
                AmdSmiDeviceObservation {
                    power_candidates: Some([300, 0, 0]),
                    activity: Some(activity),
                    memory_used_bytes: None,
                    temperature: None,
                    ecc_uncorrectable: None,
                    throttle_status: None,
                    energy: None,
                },
            )
            .unwrap()
            .metrics
            .into_iter()
            .filter(|(name, _)| name.ends_with("_activity"))
            .collect::<Vec<_>>()
        };
        for unsupported in [0xFFFF, 101, u32::MAX] {
            assert_eq!(
                activity_metrics((unsupported, unsupported, unsupported)),
                [],
                "{unsupported:#x} is not an activity reading"
            );
        }
        assert_eq!(
            activity_metrics((100, 0, 0xFFFF)),
            [
                ("amd_gfx_activity".to_owned(), 100.0),
                ("amd_umc_activity".to_owned(), 0.0),
            ]
        );
    }

    #[test]
    fn throttle_uses_each_supported_status_independently() {
        let primary_unsupported = record_from_observation(
            1,
            &unknown_metadata(),
            AmdSmiDeviceObservation {
                power_candidates: None,
                activity: None,
                memory_used_bytes: None,
                temperature: None,
                ecc_uncorrectable: None,
                throttle_status: Some((u32::MAX, 1)),
                energy: None,
            },
        )
        .unwrap();
        assert_eq!(
            primary_unsupported.metrics.get("amd_throttle_status"),
            Some(&1.0)
        );

        let independent_unsupported = record_from_observation(
            1,
            &unknown_metadata(),
            AmdSmiDeviceObservation {
                power_candidates: None,
                activity: None,
                memory_used_bytes: None,
                temperature: None,
                ecc_uncorrectable: None,
                throttle_status: Some((0, u64::MAX)),
                energy: None,
            },
        )
        .unwrap();
        assert_eq!(
            independent_unsupported.metrics.get("amd_throttle_status"),
            Some(&0.0)
        );
    }

    #[test]
    fn formats_bdf_from_the_documented_bit_layout() {
        let bdf = AmdsmiBdf {
            as_uint: (0x1234_u64 << 16) | (0xab_u64 << 8) | (0x1c_u64 << 3) | 0x5,
        };
        assert_eq!(pci_bus_id(bdf), "1234:ab:1c.5");
    }

    #[test]
    fn independent_throttle_signal_is_authoritative() {
        assert!(is_throttled(0, 1));
        assert!(is_throttled(1, 0));
        assert!(!is_throttled(0, 0));
    }

    /// The two throttle fields are reached through hand-computed padding rather
    /// than by naming the ~90 intervening fields of `amdsmi_gpu_metrics_t`
    /// (`amdsmi.h:1826-2028` at ROCm tag `rocm-7.2.4`). Expected values are what
    /// GCC computes from that header.
    #[test]
    fn gpu_metrics_padding_reaches_the_verified_throttle_offsets() {
        assert_eq!(size_of::<AmdsmiGpuMetrics>(), 4544);
        assert_eq!(align_of::<AmdsmiGpuMetrics>(), 8);
        assert_eq!(offset_of!(AmdsmiGpuMetrics, throttle_status), 68);
        assert_eq!(
            offset_of!(AmdsmiGpuMetrics, independent_throttle_status),
            112
        );
    }

    /// `amdsmi_version_t` has two shapes and both are 24 bytes: ROCm 6.x leads
    /// with `year` (`amdsmi.h:1611-1617` at `rocm-6.4.0`), ROCm 7.x dropped it
    /// and leads with `major` (`amdsmi.h:1734-1738` at `rocm-7.2.4`).
    ///
    /// The buffer is larger than the struct on purpose: it is headroom for a
    /// future release that grows the declaration, not a guarantee against
    /// arbitrary growth, since the C function receives no capacity.
    #[test]
    fn version_struct_holds_both_shapes_at_their_documented_size() {
        assert_eq!(AMDSMI_VERSION_STRUCT_SIZE, 24);
        assert_eq!(size_of::<AmdsmiVersion>(), AMDSMI_VERSION_BUFFER_SIZE);
        assert!(size_of::<AmdsmiVersion>() >= AMDSMI_VERSION_STRUCT_SIZE);
        assert_eq!(align_of::<AmdsmiVersion>(), 8);
    }

    /// The byte-buffer sizes must cover the largest generation of each struct,
    /// or the vendor write would run past the buffer.
    #[test]
    fn board_and_power_buffers_cover_every_supported_generation() {
        // `amdsmi_board_info_t` is 257 (6.0), 384 (6.1), 768 (6.2/6.3/6.3.3),
        // 1536 (6.4) and 1792 (7.x) bytes.
        assert_eq!(size_of::<AmdsmiBoardInfo>(), 1792);
        // `amdsmi_power_info_t` is 68 (6.0-6.3.3), 40 (6.4) and 192 (7.x).
        assert_eq!(size_of::<AmdsmiPowerInfo>(), 192);
    }

    /// Pins the generation table to the layouts read from each release's real
    /// `amdsmi.h`. `product_name` sits at 129 in ROCm 6.0 (`is_master` then
    /// four 32-byte strings), 96 in 6.1 (three 32-byte strings), 320 in
    /// 6.2/6.3/6.3.3 (a 256-byte `model_number` first) and 768 from 6.4 on.
    ///
    /// ROCm 6.3.3 reports major 1 rather than 6.3's 7 (`amdsmi.h:177-183` at
    /// `rocm-6.3.3`) while carrying 6.3's structs, so it has its own row.
    ///
    /// ROCm 6.4 declares `socket_power` but `amdsmi_get_power_info` never
    /// writes it (`amd_smi.cc` at `rocm-6.4.0` and `rocm-6.4.4`), so its row
    /// records `NeverPopulated`, not `Populated`.
    #[test]
    fn layout_table_matches_the_vendor_headers() {
        let expected = [
            (26, 768, 256, 256, SocketPowerField::Populated),
            (25, 768, 256, 256, SocketPowerField::NeverPopulated),
            (7, 320, 256, 256, SocketPowerField::Absent),
            (1, 320, 256, 256, SocketPowerField::Absent),
            (6, 320, 256, 256, SocketPowerField::Absent),
            (5, 96, 128, 64, SocketPowerField::Absent),
            (4, 129, 128, 64, SocketPowerField::Absent),
        ];
        assert_eq!(
            AMDSMI_LAYOUTS
                .iter()
                .map(|layout| (
                    layout.library_major,
                    layout.board_product_name_offset,
                    layout.board_product_name_length,
                    layout.asic_market_name_length,
                    layout.socket_power,
                ))
                .collect::<Vec<_>>(),
            expected
        );
    }

    fn version_image(words: [u32; 4]) -> [u8; AMDSMI_VERSION_BUFFER_SIZE] {
        let mut bytes = [0; AMDSMI_VERSION_BUFFER_SIZE];
        for (index, word) in words.into_iter().enumerate() {
            bytes[index * 4..index * 4 + 4].copy_from_slice(&word.to_ne_bytes());
        }
        bytes
    }

    /// Every release's real `amdsmi_version_t` image selects its own layout.
    #[test]
    fn every_release_image_selects_its_own_generation() {
        let cases = [
            ([23, 4, 0, 0], 4),
            ([24, 5, 4, 0], 5),
            ([24, 6, 6, 2], 6),
            ([24, 7, 1, 0], 7),
            // ROCm 6.3.3: year 25, major 1, same structs as 6.3.
            ([25, 1, 0, 0], 1),
            ([25, 25, 3, 0], 25),
            ([26, 0, 0, 0], 26),
            ([26, 2, 0, 0], 26),
        ];
        for (words, expected_major) in cases {
            let layout = layout_for_version(&version_image(words)).unwrap();
            assert_eq!(layout.library_major, expected_major, "image {words:?}");
        }
    }

    /// A generation outside the table is refused, and the refusal names the
    /// decoded version so a misdecode cannot pass for a different release.
    #[test]
    fn an_unsupported_generation_is_refused_with_its_decoded_version() {
        let supported =
            "ROCm 7.0-7.2, ROCm 6.4, ROCm 6.3, ROCm 6.3.3, ROCm 6.2, ROCm 6.1, ROCm 6.0";
        // ROCm 5.7 leads with its year, so the pre-7.0 shape decodes major 2.
        assert_eq!(
            layout_for_version(&version_image([22, 2, 0, 0]))
                .unwrap_err()
                .to_string(),
            format!(
                "GPU telemetry worker failed: unsupported AMD SMI ABI 2.0.0; supported releases are {supported}"
            )
        );
        // A future 8.0 leads with its major, so it decodes as 27.
        assert_eq!(
            layout_for_version(&version_image([27, 0, 0, 0]))
                .unwrap_err()
                .to_string(),
            format!(
                "GPU telemetry worker failed: unsupported AMD SMI ABI 27.0.0; supported releases are {supported}"
            )
        );
    }

    /// `product_name` is read at the generation's own offset, so a name written
    /// where that release puts it is found for every supported generation.
    #[test]
    fn board_product_name_is_read_at_its_generation_offset() {
        for layout in AMDSMI_LAYOUTS.iter().copied() {
            let mut board = AmdsmiBoardInfo {
                bytes: [0; AMDSMI_BOARD_INFO_SIZE],
            };
            let name = b"MI300X";
            board.bytes
                [layout.board_product_name_offset..layout.board_product_name_offset + name.len()]
                .copy_from_slice(name);
            assert_eq!(
                c_string_bounded(
                    &board.bytes,
                    layout.board_product_name_offset,
                    layout.board_product_name_length,
                )
                .as_deref(),
                Some("MI300X"),
                "{}",
                layout.releases
            );
        }
    }

    #[test]
    fn c_string_preserves_bytes_across_c_char_signedness() {
        let ascii = b"AMD\0".map(|byte| c_char::from_ne_bytes([byte]));
        assert_eq!(c_string(&ascii).as_deref(), Some("AMD"));

        let utf8 = b"\xc3\xa9\0".map(|byte| c_char::from_ne_bytes([byte]));
        assert_eq!(c_string(&utf8).as_deref(), Some("é"));

        let unterminated = b"AMD".map(|byte| c_char::from_ne_bytes([byte]));
        assert_eq!(c_string(&unterminated), None);
    }

    /// The bounded read is what makes a per-generation offset safe: it must
    /// refuse an offset past the buffer and must not run past the field when the
    /// vendor left it unterminated.
    #[test]
    fn bounded_string_reads_stop_at_the_field_and_the_buffer() {
        let mut buffer = [0_u8; 16];
        buffer[4..9].copy_from_slice(b"ABCD\0");
        assert_eq!(c_string_bounded(&buffer, 4, 5).as_deref(), Some("ABCD"));
        // An offset past the end is refused rather than panicking.
        assert_eq!(c_string_bounded(&buffer, 12, 8), None);
        assert_eq!(c_string_bounded(&buffer, 17, 1), None);

        // A field with no NUL of its own must not read into the next one.
        let mut full = [b'X'; 16];
        full[8] = 0;
        assert_eq!(c_string_bounded(&full, 0, 8), None);
    }

    /// Pre-6.4 has no `socket_power` member, so the probe starts at
    /// `current_socket_power`; 6.4 and later declare it first, so the `u32`
    /// fields start at offset 8. Only ROCm 7.x actually populates
    /// `socket_power`, so ROCm 6.4's candidate is the unsupported sentinel.
    /// Both match Python's `socket_power` -> `current_socket_power` ->
    /// `average_socket_power` order.
    #[test]
    fn power_candidates_follow_python_probe_order_per_generation() {
        for layout in AMDSMI_LAYOUTS.iter().copied() {
            let mut power = AmdsmiPowerInfo {
                bytes: [0; AMDSMI_POWER_INFO_SIZE],
            };
            let (current_offset, average_offset) = match layout.socket_power {
                SocketPowerField::Absent => (0, 4),
                SocketPowerField::NeverPopulated | SocketPowerField::Populated => (8, 12),
            };
            if layout.socket_power == SocketPowerField::Populated {
                power.bytes[0..8].copy_from_slice(&300_u64.to_ne_bytes());
            }
            power.bytes[current_offset..current_offset + 4].copy_from_slice(&250_u32.to_ne_bytes());
            power.bytes[average_offset..average_offset + 4].copy_from_slice(&200_u32.to_ne_bytes());
            let expected_socket_power = match layout.socket_power {
                SocketPowerField::Populated => 300,
                SocketPowerField::Absent | SocketPowerField::NeverPopulated => {
                    AMDSMI_UNSUPPORTED_POWER
                }
            };
            assert_eq!(
                decode_power_candidates(&power, layout),
                Some([expected_socket_power, 250, 200]),
                "{}",
                layout.releases
            );
        }
    }

    /// ROCm 6.4's `amdsmi_get_power_info` never writes `socket_power`, so the
    /// zeroed buffer must not be read as a genuine `0 W`. The real
    /// `current_socket_power` has to win instead.
    #[test]
    fn rocm_64_reports_the_real_current_power_not_the_unwritten_socket_field() {
        let layout = AMDSMI_LAYOUTS
            .iter()
            .copied()
            .find(|layout| layout.library_major == 25)
            .expect("ROCm 6.4 layout is in the table");
        let mut power = AmdsmiPowerInfo {
            bytes: [0; AMDSMI_POWER_INFO_SIZE],
        };
        power.bytes[8..12].copy_from_slice(&250_u32.to_ne_bytes());
        power.bytes[12..16].copy_from_slice(&200_u32.to_ne_bytes());
        let candidates = decode_power_candidates(&power, layout).expect("candidates decode");
        assert_eq!(candidates, [AMDSMI_UNSUPPORTED_POWER, 250, 200]);

        let record = record_from_observation(
            1,
            &unknown_metadata(),
            AmdSmiDeviceObservation {
                power_candidates: Some(candidates),
                activity: None,
                memory_used_bytes: None,
                temperature: None,
                ecc_uncorrectable: None,
                throttle_status: None,
                energy: None,
            },
        )
        .expect("a power reading keeps the record non-empty");
        assert_eq!(record.metrics.get("amd_power"), Some(&250.0));
    }

    /// `0xFFFF` is the library's "could not read" pre-fill, surfaced as
    /// `'N/A'` by the Python binding. It must never be reported as a
    /// `65535 W` reading, and the probe must fall through to the next
    /// candidate.
    #[test]
    fn vendor_unsupported_power_sentinel_is_absent_not_65535_watts() {
        let all_unsupported = record_from_observation(
            1,
            &unknown_metadata(),
            AmdSmiDeviceObservation {
                power_candidates: Some([
                    AMDSMI_UNSUPPORTED_POWER,
                    AMDSMI_UNSUPPORTED_POWER,
                    AMDSMI_UNSUPPORTED_POWER,
                ]),
                activity: None,
                memory_used_bytes: None,
                temperature: Some(72),
                ecc_uncorrectable: None,
                throttle_status: None,
                energy: None,
            },
        )
        .expect("the temperature reading keeps the record non-empty");
        assert_eq!(all_unsupported.metrics.get("amd_power"), None);
        assert!(!all_unsupported.metrics.contains_key("amd_power"));

        let socket_unsupported = record_from_observation(
            1,
            &unknown_metadata(),
            AmdSmiDeviceObservation {
                power_candidates: Some([AMDSMI_UNSUPPORTED_POWER, 250, AMDSMI_UNSUPPORTED_POWER]),
                activity: None,
                memory_used_bytes: None,
                temperature: None,
                ecc_uncorrectable: None,
                throttle_status: None,
                energy: None,
            },
        )
        .expect("a power reading keeps the record non-empty");
        assert_eq!(socket_unsupported.metrics.get("amd_power"), Some(&250.0));
    }
}
