// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Engine-owned native libsndfile loading for ASR dataset normalization.
//!
//! `aiperf-workloads` owns the format decision and canonical WAV construction;
//! this module supplies only the live native decoder registered with that seam.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use aiperf_workloads::dataset::asr::audio::{
    DependencyClass, NormalizationError, NormalizeResult, Wav, dependency, invalid,
};
use libloading::Library;

/// Decode audio through the engine's native libsndfile binding.
///
/// The workload normalization entry point handles plain PCM/IEEE WAV before it
/// invokes this decoder for compressed or otherwise non-canonical input.
pub fn decode(raw: &[u8], library: Option<&Path>) -> NormalizeResult {
    decode_sndfile(raw, library)
}

/// Link anchor for the native decoder registration.
#[inline(never)]
pub fn link() {
    std::hint::black_box(decode as fn(&[u8], Option<&Path>) -> NormalizeResult);
}

aiperf_core::register! {
    slice: aiperf_workloads::dataset::asr::audio::NATIVE_DECODER_REGISTRATIONS,
    ty: aiperf_workloads::dataset::asr::audio::NativeDecoderRegistration,
    value: aiperf_workloads::dataset::asr::audio::NativeDecoderRegistration {
        decode,
        resolved_version: resolved_decoder_version,
    }
}

#[repr(C)]
#[derive(Default)]
struct Info {
    frames: i64,
    rate: c_int,
    channels: c_int,
    format: c_int,
    sections: c_int,
    seekable: c_int,
}

#[repr(C)]
struct VirtualIo {
    len: unsafe extern "C" fn(*mut c_void) -> i64,
    seek: unsafe extern "C" fn(i64, c_int, *mut c_void) -> i64,
    read: unsafe extern "C" fn(*mut c_void, i64, *mut c_void) -> i64,
    write: unsafe extern "C" fn(*const c_void, i64, *mut c_void) -> i64,
    tell: unsafe extern "C" fn(*mut c_void) -> i64,
}

struct Input<'a> {
    raw: &'a [u8],
    cursor: usize,
}

// SAFETY for all callbacks: sf_open_virtual receives this exact Input as its
// user_data; it remains live until sf_close. Callbacks do not allocate or panic.
unsafe extern "C" fn io_len(user: *mut c_void) -> i64 {
    let input = unsafe { &*(user.cast::<Input<'_>>()) };
    input.raw.len() as i64
}
unsafe extern "C" fn io_tell(user: *mut c_void) -> i64 {
    let input = unsafe { &*(user.cast::<Input<'_>>()) };
    input.cursor as i64
}
unsafe extern "C" fn io_seek(offset: i64, whence: c_int, user: *mut c_void) -> i64 {
    let input = unsafe { &mut *(user.cast::<Input<'_>>()) };
    let base = match whence {
        0 => 0,
        1 => input.cursor as i64,
        2 => input.raw.len() as i64,
        _ => return -1,
    };
    let Some(position) = base
        .checked_add(offset)
        .and_then(|value| usize::try_from(value).ok())
    else {
        return -1;
    };
    if position > input.raw.len() {
        return -1;
    }
    input.cursor = position;
    position as i64
}
unsafe extern "C" fn io_read(buffer: *mut c_void, count: i64, user: *mut c_void) -> i64 {
    let input = unsafe { &mut *(user.cast::<Input<'_>>()) };
    let Ok(count) = usize::try_from(count) else {
        return 0;
    };
    let count = count.min(input.raw.len() - input.cursor);
    if count != 0 {
        // libsndfile supplies writable storage of at least the requested size.
        unsafe {
            std::ptr::copy_nonoverlapping(
                input.raw.as_ptr().add(input.cursor),
                buffer.cast::<u8>(),
                count,
            )
        };
        input.cursor += count;
    }
    count as i64
}
unsafe extern "C" fn io_write(_: *const c_void, _: i64, _: *mut c_void) -> i64 {
    0
}

static IO: VirtualIo = VirtualIo {
    len: io_len,
    seek: io_seek,
    read: io_read,
    write: io_write,
    tell: io_tell,
};
type Open = unsafe extern "C" fn(*const VirtualIo, c_int, *mut Info, *mut c_void) -> *mut c_void;
type Read = unsafe extern "C" fn(*mut c_void, *mut f64, i64) -> i64;
type Close = unsafe extern "C" fn(*mut c_void) -> c_int;
type Error = unsafe extern "C" fn(*mut c_void) -> c_int;
type Seek = unsafe extern "C" fn(*mut c_void, i64, c_int) -> i64;
type Command = unsafe extern "C" fn(*mut c_void, c_int, *mut c_void, c_int) -> c_int;

struct Decoder<'a> {
    handle: *mut c_void,
    close: Close,
    // Box keeps the callback state at one address through close, even on errors.
    _input: Box<Input<'a>>,
}
impl Drop for Decoder<'_> {
    fn drop(&mut self) {
        // SAFETY: the nonnull handle was opened with this library, which outlives
        // Decoder; no other owner closes it, and user_data still exists.
        unsafe { (self.close)(self.handle) };
    }
}

/// A resolved libsndfile decoder: the library handle plus the entry points
/// reached through it.
///
/// The library is a process-static dependency, so resolving it — the package
/// scan behind [`library_path`], `dlopen`, the symbol lookups, and the version
/// check — is per-process work. Repeating it per clip made every compressed
/// ASR row pay a `dlopen`/`dlclose` pair and a site-packages directory walk;
/// the handle is therefore resolved once and shared. The struct holds no
/// per-clip state: libsndfile is re-entrant across independent handles, and
/// every field is immutable after construction.
struct DecoderLibrary {
    open: Open,
    read: Read,
    close: Close,
    error: Error,
    seek: Seek,
    command: Command,
    /// Declared last so the handle outlives the pointers taken from it.
    _library: Library,
}

/// Why a decoder library could not be resolved.
///
/// Cloneable so a cached failure can be re-reported for every row that needed
/// the decoder, which is what the per-class omission counters consume.
#[derive(Clone)]
struct DecoderFailure {
    class: DependencyClass,
    detail: String,
}

impl DecoderFailure {
    fn into_error(self) -> NormalizationError {
        dependency(self.class, self.detail)
    }
}

/// How many times this process resolved a decoder library.
///
/// The whole point of [`DecoderLibrary`] is that this stays at one for any
/// number of clips; the counter lets a test prove that rather than infer it
/// from timing.
#[cfg(test)]
static DECODER_RESOLUTIONS: AtomicUsize = AtomicUsize::new(0);

/// The version string of the library this process resolved, recorded so the
/// oracle-parity test can decline to compare bytes against a different
/// libsndfile build.
static DECODER_VERSION: OnceLock<String> = OnceLock::new();

/// Resolve one library path into a ready decoder.
fn load_decoder(path: &Path) -> std::result::Result<DecoderLibrary, DecoderFailure> {
    // SAFETY: this loads a user-installed native dependency, not dataset-provided
    // code. An explicit override is trusted process configuration, like plugins.
    let library = unsafe { Library::new(path) }.map_err(|error| DecoderFailure {
        class: DependencyClass::Unloadable,
        detail: format!("cannot load ASR libsndfile: {error}"),
    })?;
    let incompatible = |error: libloading::Error| DecoderFailure {
        class: DependencyClass::Incompatible,
        detail: format!("ASR libsndfile API is incompatible: {error}"),
    };
    // SAFETY: these signatures and layouts are libsndfile's stable C API. The
    // Library stays live until after Decoder closes on every return path.
    let (open, read, close, error, seek, command) = unsafe {
        (
            *library
                .get::<Open>(b"sf_open_virtual\0")
                .map_err(incompatible)?,
            *library
                .get::<Read>(b"sf_readf_double\0")
                .map_err(incompatible)?,
            *library.get::<Close>(b"sf_close\0").map_err(incompatible)?,
            *library.get::<Error>(b"sf_error\0").map_err(incompatible)?,
            *library.get::<Seek>(b"sf_seek\0").map_err(incompatible)?,
            *library
                .get::<Command>(b"sf_command\0")
                .map_err(incompatible)?,
        )
    };
    let version = unsafe {
        *library
            .get::<unsafe extern "C" fn() -> *const c_char>(b"sf_version_string\0")
            .map_err(incompatible)?
    };
    let version = unsafe { CStr::from_ptr(version()) }.to_string_lossy();
    let _ = DECODER_VERSION.set(version.to_string());
    if version != "libsndfile-1.2.2" {
        tracing::warn!(%version, "ASR decoder differs from Python AIPerf's libsndfile 1.2.2; byte parity is not established");
    }
    Ok(DecoderLibrary {
        open,
        read,
        close,
        error,
        seek,
        command,
        _library: library,
    })
}

/// The process-wide decoder, resolved on first use.
///
/// A resolution failure is cached too: a missing or incompatible library is a
/// property of the process environment, and re-running the search per row only
/// repeated the same failing syscalls. The caller still reports the failure
/// once per affected row through its omission counters.
fn default_decoder() -> std::result::Result<&'static DecoderLibrary, NormalizationError> {
    static DECODER: OnceLock<std::result::Result<DecoderLibrary, DecoderFailure>> = OnceLock::new();
    let resolved = DECODER.get_or_init(|| {
        // Counted here rather than in `load_decoder` so an unresolvable
        // library — the common case in a test environment with no packaged
        // SoundFile — is still one resolution attempt, not zero.
        #[cfg(test)]
        DECODER_RESOLUTIONS.fetch_add(1, Ordering::Relaxed);
        load_decoder(&library_path()?)
    });
    match resolved {
        Ok(decoder) => Ok(decoder),
        Err(failure) => Err(failure.clone().into_error()),
    }
}

/// How many decoder libraries this process resolved.
#[cfg(test)]
pub(crate) fn decoder_resolutions() -> usize {
    DECODER_RESOLUTIONS.load(Ordering::Relaxed)
}

/// The resolved decoder's version string, or `None` when no library resolves.
pub fn resolved_decoder_version() -> Option<String> {
    default_decoder().ok()?;
    DECODER_VERSION.get().cloned()
}

fn decode_sndfile(raw: &[u8], override_library: Option<&Path>) -> NormalizeResult {
    if raw.len() > i64::MAX as usize {
        return Err(invalid("audio input exceeds decoder seek range").into());
    }
    match override_library {
        // An explicit override is a test/configuration seam rather than the
        // shipped path, so it resolves per call and never populates the cache.
        Some(path) => {
            let decoder = load_decoder(path).map_err(DecoderFailure::into_error)?;
            decode_with(&decoder, raw)
        }
        None => decode_with(default_decoder()?, raw),
    }
}

fn decode_with(library: &DecoderLibrary, raw: &[u8]) -> NormalizeResult {
    let (open, read, close, error, seek, command) = (
        library.open,
        library.read,
        library.close,
        library.error,
        library.seek,
        library.command,
    );
    let mut input = Box::new(Input { raw, cursor: 0 });
    let mut info = Info::default();
    let handle = unsafe {
        open(
            &IO,
            0x10,
            &mut info,
            (input.as_mut() as *mut Input<'_>).cast(),
        )
    };
    if handle.is_null() {
        return Err(invalid("libsndfile cannot decode ASR audio").into());
    }
    let decoder = Decoder {
        handle,
        close,
        _input: input,
    };
    // SoundFile.__init__ enables clipping, and sf.read's _prepare_read seeks
    // to frame zero even on a newly opened stream. MPEG decoder state can
    // otherwise differ by an LSB, so the apparently redundant seek matters.
    unsafe { command(decoder.handle, 0x10C0, std::ptr::null_mut(), 1) };
    if unsafe { seek(decoder.handle, 0, 0) } != 0 || info.frames < 0 {
        return Err(invalid("libsndfile cannot seek ASR audio to frame zero").into());
    }
    let channels =
        u16::try_from(info.channels).map_err(|_| invalid("invalid decoded channel count"))?;
    let rate = u32::try_from(info.rate).map_err(|_| invalid("invalid decoded sample rate"))?;
    // `sf_open` already reported the frame count, so the output size is known
    // before the first block is read: size the canonical buffer once instead
    // of growing it block by block, which copied the whole clip several times
    // and left the `Vec` with up to twice the payload's capacity. The decode
    // loop below never reads past `info.frames`, so this reservation is exact.
    let decoded_samples = usize::try_from(info.frames)
        .ok()
        .and_then(|frames| frames.checked_mul(usize::from(channels)))
        .ok_or_else(|| invalid("decoded sample count overflow"))?;
    let mut wav = Wav::with_samples(channels, rate, decoded_samples)?;
    let sample_count = 4096 * usize::from(channels);
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(sample_count)
        .map_err(|_| invalid("cannot allocate ASR decoder buffer"))?;
    samples.resize(sample_count, 0.0_f64);
    let mut remaining = info.frames;
    while remaining > 0 {
        // Match sf.read's frame bound; decode in bounded interleaved blocks.
        let requested = remaining.min(4096);
        let frames = unsafe { read(decoder.handle, samples.as_mut_ptr(), requested) };
        if !(0..=requested).contains(&frames) || unsafe { error(decoder.handle) } != 0 {
            return Err(invalid("libsndfile failed while decoding ASR audio").into());
        }
        if frames == 0 {
            break;
        }
        remaining -= frames;
        let count = frames as usize * usize::from(channels);
        // `with_samples` reserved exactly `info.frames * channels`, and the
        // loop never decodes past `info.frames`, so this append cannot grow.
        for sample in &samples[..count] {
            wav.push(*sample);
        }
    }
    Ok(wav.finish())
}

/// Native ASR decoder library override; the path is trusted process configuration.
///
/// @env type: path
/// @env default: null
/// @env description: Explicit trusted libsndfile path for compressed ASR audio; otherwise uses SoundFile's library in the active/executable venv. Normalization has no host-library or FFmpeg decoder fallback; WAV and native FLAC durations are read natively, and ffprobe is required only for other formats (a missing ffprobe fails the load rather than dropping rows). Same-artifact libsndfile 1.2.2 is required for Python AIPerf byte parity.
const SNDFILE_LIBRARY_ENV: &str = "AIPERF_SNDFILE_LIBRARY";

fn library_path() -> std::result::Result<PathBuf, DecoderFailure> {
    if let Some(path) = aiperf_core::env::read_raw_os(SNDFILE_LIBRARY_ENV) {
        if path.is_empty() {
            return Err(DecoderFailure {
                class: DependencyClass::Missing,
                detail: format!("{SNDFILE_LIBRARY_ENV} must not be empty"),
            });
        }
        return Ok(PathBuf::from(path));
    }
    let mut prefixes = Vec::new();
    if let Some(prefix) = aiperf_core::env::read_raw_os("VIRTUAL_ENV") {
        prefixes.push(PathBuf::from(prefix));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(prefix) = exe.parent().and_then(Path::parent)
    {
        prefixes.push(prefix.to_path_buf());
    }
    for prefix in prefixes {
        let roots = [prefix.join("lib"), prefix.join("Lib")];
        for root in roots {
            if let Some(path) = packaged_library(&root.join("site-packages")) {
                return Ok(path);
            }
            match std::fs::read_dir(&root) {
                Ok(entries) => {
                    let mut paths: Vec<_> = entries
                        .filter_map(|entry| match entry {
                            Ok(entry) => Some(entry),
                            Err(error) => {
                                tracing::warn!(directory = %root.display(), %error, "failed to read packaged Python directory entry");
                                None
                            }
                        })
                        .filter(|entry| entry.file_name().to_string_lossy().starts_with("python"))
                        .map(|entry| entry.path())
                        .collect();
                    paths.sort();
                    for path in paths {
                        if let Some(path) = packaged_library(&path.join("site-packages")) {
                            return Ok(path);
                        }
                    }
                }
                Err(error) => {
                    if error.kind() != std::io::ErrorKind::NotFound {
                        tracing::warn!(directory = %root.display(), %error, "failed to list packaged Python directory");
                    }
                }
            }
        }
    }
    Err(DecoderFailure {
        class: DependencyClass::Missing,
        detail:
            "ASR compressed or non-PCM/IEEE WAV audio requires SoundFile 0.13.1's native library"
                .into(),
    })
}

fn packaged_library(site_packages: &Path) -> Option<PathBuf> {
    let name = if cfg!(target_os = "windows") {
        if cfg!(target_arch = "x86") {
            "libsndfile_x86.dll"
        } else {
            "libsndfile_x64.dll"
        }
    } else if cfg!(target_os = "macos") {
        if cfg!(target_arch = "aarch64") {
            "libsndfile_arm64.dylib"
        } else {
            "libsndfile_x86_64.dylib"
        }
    } else if cfg!(target_arch = "aarch64") {
        "libsndfile_arm64.so"
    } else {
        "libsndfile_x86_64.so"
    };
    let path = site_packages.join("_soundfile_data").join(name);
    path.is_file().then_some(path)
}

#[cfg(test)]
mod tests {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use serde_json::Value;

    use super::{decode, decoder_resolutions, resolved_decoder_version};

    const ORACLE_FIXTURE: &[u8] =
        include_bytes!("../../../workloads/tests/dataset_asr/fixtures/hf_asr.json.zst");

    fn oracle_fixture() -> Value {
        serde_json::from_slice(&aiperf_core::fsio::test_util::decode(ORACLE_FIXTURE))
            .expect("the oracle fixture is valid JSON")
    }

    /// The oracle's compressed-audio cases must decode to its recorded bytes
    /// through the workload normalization seam and this native registration.
    ///
    /// The comparison is only meaningful against the oracle's own libsndfile,
    /// so a different resolved build declines rather than asserting a parity
    /// the code itself reports as unestablished.
    #[test]
    fn compressed_oracle_cases_normalize_identically() {
        let fixture = oracle_fixture();
        let Some(version) = resolved_decoder_version() else {
            eprintln!(
                "skipping compressed oracle parity: no libsndfile decoder resolves in this environment"
            );
            return;
        };
        if version != "libsndfile-1.2.2" {
            eprintln!(
                "skipping compressed oracle parity: resolved decoder is {version}, not the oracle's libsndfile-1.2.2"
            );
            return;
        }

        let mut checked = 0;
        for case in fixture["cases"].as_array().expect("fixture cases") {
            if case["requires_decoder"].as_bool() != Some(true) {
                continue;
            }
            let name = case["name"].as_str().expect("case name");
            let source = STANDARD
                .decode(case["source"].as_str().expect("case source"))
                .expect("canonical base64 source");
            let payload = case["payload"].as_str().expect("case payload");
            let payload = payload
                .strip_prefix("wav,")
                .expect("the oracle payload is a normalized WAV");
            let expected = STANDARD.decode(payload).expect("canonical base64 payload");
            let (normalized, _) = aiperf_workloads::dataset::asr::audio::normalize(&source)
                .unwrap_or_else(|error| panic!("oracle case {name} must decode: {error}"));
            assert_eq!(
                normalized.to_vec(),
                expected,
                "oracle case {name} must normalize to the recorded bytes"
            );
            checked += 1;
        }
        assert!(checked > 0, "the fixture carries compressed oracle cases");
    }

    /// Resolving the decoder library is per-process work, not per-clip work.
    ///
    /// The counter lives in a process-wide cache, so the assertion runs in a
    /// fresh child rather than racing every other test that decodes audio.
    #[test]
    fn the_decoder_library_is_resolved_once_for_many_clips() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::the_decoder_library_is_resolved_once_for_many_clips"
            ),
            &[],
        ) {
            return;
        }
        let fixture = oracle_fixture();
        let clip = fixture["cases"]
            .as_array()
            .expect("fixture cases")
            .iter()
            .find(|case| case["name"] == "flac_pcm_24_1ch")
            .and_then(|case| STANDARD.decode(case["source"].as_str()?).ok())
            .expect("the fixture carries a FLAC clip");

        for _ in 0..8 {
            // Whether the library is present is not the property under test:
            // a cached resolution failure is still one resolution.
            let _ = decode(&clip, None);
        }
        assert_eq!(
            decoder_resolutions(),
            1,
            "the decoder library must be resolved once, not once per clip"
        );
    }
}
