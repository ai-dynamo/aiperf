// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! FFmpeg-backed synthetic video generator.

use std::f64::consts::PI;
use std::fs;
use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use aiperf_core::rng::namespace::{DATASET_VIDEO_AUDIO, DATASET_VIDEO_NOISE};
use aiperf_core::rng::{ConfiguredRandomGenerator, RngRoot, RuntimeRandomGenerator};
use bytes::Bytes;

use super::audio::generate_noise_wav;
use super::{
    GeneratedMedia, SyntheticMediaGenerator, SyntheticVideoConfig, SyntheticVideoFormat,
    SyntheticVideoPattern,
};
use crate::dataset::error::{DatasetError, Result};
#[cfg(any(test, feature = "test-util"))]
use crate::dataset::media::synthetic::InlineSyntheticMediaPublisher;
use crate::dataset::media::synthetic::{SyntheticMediaFormat, SyntheticMediaPublisher};
use crate::dataset::media::{MAX_MEDIA_BODY_BYTES, read_local_media};
use aiperf_core::segment_store::segment::MediaKind;

/// Rust-native frame synthesizer and FFmpeg encoder.
pub struct NativeVideoGenerator {
    config: SyntheticVideoConfig,
    noise_rng: ConfiguredRandomGenerator,
    audio_rng: ConfiguredRandomGenerator,
    publisher: Arc<dyn SyntheticMediaPublisher>,
}

impl NativeVideoGenerator {
    /// Validate video/audio geometry and initialize deterministic RNG streams.
    #[cfg(any(test, feature = "test-util"))]
    pub fn new(config: SyntheticVideoConfig, root: RngRoot) -> Result<Self> {
        Self::new_with_publisher(config, root, Arc::new(InlineSyntheticMediaPublisher))
    }

    /// Validate video/audio geometry and bind an injected final publication policy.
    pub fn new_with_publisher(
        config: SyntheticVideoConfig,
        root: RngRoot,
        publisher: Arc<dyn SyntheticMediaPublisher>,
    ) -> Result<Self> {
        validate(&config)?;
        Ok(Self {
            config,
            noise_rng: root.derive_generator(DATASET_VIDEO_NOISE),
            audio_rng: root.derive_generator(DATASET_VIDEO_AUDIO),
            publisher,
        })
    }

    /// Compute the frame count for this generator's configured duration/fps.
    ///
    /// A count of zero is a valid outcome (matches Python's
    /// `int(duration * fps)` flooring to zero frames). The oracle's zero-frame
    /// outcome is pattern-dependent: grid clock and noise fall through to
    /// `_encode_frames_to_base64([])` returning `""`, which the composer
    /// skips, while moving shapes divides by `total_frames` during shape
    /// construction and raises `ZeroDivisionError`. Native returns `Ok(None)`
    /// for every pattern --
    /// reproducing the crash would serve no contract. Only a non-finite,
    /// negative, or overflowing product is a genuine error.
    fn frame_count(&self) -> Result<usize> {
        let frames = self.config.duration_seconds * f64::from(self.config.frames_per_second);
        if !frames.is_finite() || frames < 0.0 || frames >= usize::MAX as f64 {
            return Err(DatasetError::Validation(format!(
                "video duration/fps produces invalid frame count {frames}"
            )));
        }
        Ok(frames.floor() as usize)
    }

    fn raw_frames(&mut self) -> Result<Bytes> {
        let frame_count = self.frame_count()?;
        let frame_bytes = usize::try_from(self.config.width)
            .ok()
            .and_then(|width| {
                usize::try_from(self.config.height)
                    .ok()
                    .and_then(|height| width.checked_mul(height))
            })
            .and_then(|pixels| pixels.checked_mul(3))
            .ok_or_else(|| DatasetError::Validation("video frame size overflow".into()))?;
        let total = frame_bytes
            .checked_mul(frame_count)
            .ok_or_else(|| DatasetError::Validation("video frame buffer overflow".into()))?;
        // The geometry and duration are authored, so the frame stream can be
        // any size up to `usize`. There is no fixed ceiling here (the oracle
        // also holds every frame, and a large host can encode a long 1080p
        // clip); instead both buffers are reserved fallibly, so a stream the
        // host cannot hold is a validation error rather than an allocator
        // abort of the whole process.
        let mut frames = Vec::new();
        frames
            .try_reserve_exact(total)
            .map_err(|error| raw_frame_reservation_error(total, &error))?;
        let mut frame = Vec::new();
        frame
            .try_reserve_exact(frame_bytes)
            .map_err(|error| raw_frame_reservation_error(frame_bytes, &error))?;
        frame.resize(frame_bytes, 0);
        for frame_index in 0..frame_count {
            // One frame buffer is reused; every pattern draws onto black.
            frame.fill(0);
            match self.config.pattern {
                SyntheticVideoPattern::MovingShapes => draw_moving_shapes(
                    &mut frame,
                    self.config.width,
                    self.config.height,
                    frame_index,
                    frame_count,
                ),
                SyntheticVideoPattern::GridClock => draw_grid_clock(
                    &mut frame,
                    self.config.width,
                    self.config.height,
                    frame_index,
                    frame_count,
                ),
                SyntheticVideoPattern::Noise => self.noise_rng.fill_bytes(&mut frame),
            }
            frames.extend_from_slice(&frame);
        }
        // `Bytes::from(Vec<u8>)` takes the allocation over rather than copying
        // it, so the encoder thread can share these frames by handle.
        Ok(Bytes::from(frames))
    }

    fn encode(&mut self, frames: &Bytes) -> Result<Bytes> {
        let directory = tempfile::tempdir()?;
        let output_path = directory
            .path()
            .join(format!("output.{}", self.config.format.extension()));
        let mut command = Command::new("ffmpeg");
        command.args([
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            &format!("{}x{}", self.config.width, self.config.height),
            "-framerate",
            &self.config.frames_per_second.to_string(),
            "-i",
            "pipe:0",
        ]);

        if self.config.audio.channels > 0 {
            let audio_path = directory.path().join("audio.wav");
            let wav = generate_noise_wav(
                &mut self.audio_rng,
                self.config.duration_seconds,
                self.config.audio.sample_rate_hz,
                self.config.audio.bit_depth,
                self.config.audio.channels,
            )?;
            fs::write(&audio_path, wav)?;
            command.arg("-i").arg(&audio_path).arg("-shortest");
            let codec = self
                .config
                .audio
                .codec
                .as_deref()
                .unwrap_or(match self.config.format {
                    SyntheticVideoFormat::Mp4 => "libopus",
                    SyntheticVideoFormat::WebM => "libvorbis",
                });
            command.arg("-c:a").arg(codec);
        }

        // MP4 gets `faststart` like the oracle: the `moov` box
        // moves ahead of `mdat` so consumers can start decoding before the
        // whole file arrives. WebM needs no equivalent flag.
        if self.config.format == SyntheticVideoFormat::Mp4 {
            command.args(["-movflags", "+faststart"]);
        }

        command
            .arg("-c:v")
            .arg(&self.config.codec)
            .args(["-pix_fmt", "yuv420p"])
            .arg(&output_path)
            .stdin(Stdio::piped())
            // FFmpeg writes the container to `output_path`; stdout carries
            // nothing, and a piped-but-undrained stdout is itself a
            // fill-and-block hazard, so close it off.
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        run_ffmpeg_encode(
            &mut command,
            frames,
            FFMPEG_ENCODE_TIMEOUT,
            FFMPEG_PIPE_GRACE,
            &self.config.codec,
            Some(OutputWatch {
                path: &output_path,
                limit: MAX_MEDIA_BODY_BYTES,
            }),
        )?;
        read_encoded_video(&output_path, MAX_MEDIA_BODY_BYTES)
    }
}

fn raw_frame_reservation_error(
    bytes: usize,
    error: &std::collections::TryReserveError,
) -> DatasetError {
    DatasetError::Validation(format!(
        "video geometry and duration need a {bytes}-byte raw frame buffer that this host \
         cannot allocate ({error}); reduce width, height, duration or frame rate"
    ))
}

/// The encoder's temporary output file and the size it may reach.
///
/// The output is later read back under the same `limit`
/// ([`read_encoded_video`]), but an encoder that keeps writing would fill the
/// temporary directory's disk long before that read refuses it. The custody
/// loop stats the file each poll and kills the encoder once it passes `limit`,
/// so disk use is bounded by `limit` plus one poll interval of writes.
#[derive(Clone, Copy)]
struct OutputWatch<'a> {
    path: &'a std::path::Path,
    limit: u64,
}

impl OutputWatch<'_> {
    /// The current output size when it exceeds the limit. A missing file (not
    /// yet created) or a failed stat is not a violation: the bounded read-back
    /// remains the authority on the final file.
    fn exceeded(self) -> Option<u64> {
        fs::metadata(self.path)
            .ok()
            .map(|metadata| metadata.len())
            .filter(|&size| size > self.limit)
    }
}

/// Stderr bytes retained for FFmpeg diagnostics. `-v error` keeps a healthy
/// encode silent and a failing one to a few lines, so 64 KiB holds every
/// useful diagnostic while bounding a chatty or wedged encoder (or a wrapper
/// that ignores `-v`) to a fixed allocation.
const FFMPEG_STDERR_RETAINED_BYTES: usize = 64 * 1024;

/// Read `reader` to EOF, keeping only its first `retained` bytes.
///
/// The pipe is drained to the end rather than closed at the bound: closing it
/// would turn the encoder's next diagnostic into SIGPIPE/EPIPE (killing or
/// failing an otherwise healthy encode), and leaving it unread would park the
/// encoder on a full pipe until the timeout. Returns the retained prefix and
/// the number of bytes read past it and discarded.
fn drain_retaining_prefix(mut reader: impl Read, retained: usize) -> (Vec<u8>, u64) {
    let mut prefix = Vec::new();
    let mut discarded = 0u64;
    let mut buffer = [0u8; 8192];
    loop {
        let read = match reader.read(&mut buffer) {
            Ok(0) => break,
            Ok(read) => read,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        };
        let keep = read.min(retained.saturating_sub(prefix.len()));
        prefix.extend_from_slice(&buffer[..keep]);
        discarded = discarded.saturating_add((read - keep) as u64);
    }
    (prefix, discarded)
}

/// Render retained stderr for an error message, labelling a truncation.
fn stderr_diagnostic(prefix: &[u8], discarded: u64) -> String {
    let text = String::from_utf8_lossy(prefix).trim().to_string();
    if discarded == 0 {
        text
    } else {
        format!("{text} [... {discarded} further stderr bytes discarded]")
    }
}

/// Read FFmpeg's output container back, bounded by `limit`.
///
/// The encoder is an external process (possibly a wrapper script) writing into
/// a directory it can also modify, so its output is admitted only as a regular
/// file within the media body bound: a FIFO, device or oversized output is
/// refused without blocking or exhausting memory.
fn read_encoded_video(path: &std::path::Path, limit: u64) -> Result<Bytes> {
    let bytes = read_local_media(path, limit).map_err(|error| {
        DatasetError::Io(std::io::Error::new(
            error.kind(),
            format!("failed to read FFmpeg output: {error}"),
        ))
    })?;
    if bytes.is_empty() {
        return Err(DatasetError::Validation(
            "FFmpeg produced an empty video".into(),
        ));
    }
    Ok(Bytes::from(bytes))
}

/// Upper bound for one FFmpeg invocation. The synthetic encodes here are a
/// few seconds of small frames and finish in well under a second; this is a
/// hang guard for a wedged encoder, not a performance budget.
const FFMPEG_ENCODE_TIMEOUT: Duration = Duration::from_secs(600);

/// Grace for the pipe threads to report once the encoder's process group is
/// dead. Both threads unblock as soon as every inherited copy of the pipes
/// closes; the grace only bounds a wrapper that backgrounded its encoder
/// into a session the group kill cannot reach.
const FFMPEG_PIPE_GRACE: Duration = Duration::from_secs(10);

/// Kill the encoder's whole process group, then reap the direct child. The
/// group kill (not `Child::kill`) is what closes the pipes when `ffmpeg` was
/// reached through a non-exec wrapper — a distro shim or a shell script that
/// runs the encoder without `exec` — whose surviving encoder child inherits
/// stdin/stderr. Every exit path runs this, so no zombie and no orphaned
/// encoder survives an error return.
fn terminate_encoder(child: &mut std::process::Child, process_group: i32) {
    #[cfg(unix)]
    {
        // SAFETY: a plain signal send; ESRCH (the group is already gone) is
        // the benign outcome.
        let _ = unsafe { libc::kill(-process_group, libc::SIGKILL) };
    }
    #[cfg(not(unix))]
    // Process-group signalling is unix-only; elsewhere the direct-child kill
    // below is the whole cleanup. Consume the parameter so `-D warnings`
    // Non-unix builds do not trip `unused_variables`.
    let _ = process_group;
    let _ = child.kill();
    let _ = child.wait();
}

/// Whether any member of the encoder's process group is still alive.
///
/// `kill(-pgid, 0)` sends no signal: it succeeds while at least one member
/// remains in the group and fails with `ESRCH` once the group is empty. Any
/// other failure (notably `EPERM`) means a member exists that this process may
/// not signal, which is still a survivor.
#[cfg(unix)]
fn process_group_survives(process_group: i32) -> bool {
    // SAFETY: signal 0 performs only the existence and permission check.
    let probe = unsafe { libc::kill(-process_group, 0) };
    probe == 0 || std::io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH)
}

/// ETXTBSY is a unix exec transient (a just-published or concurrently
/// replaced binary mid-writeback); other platforms have no equivalent class.
#[cfg(unix)]
fn is_transient_exec_busy(error: &std::io::Error) -> bool {
    error.raw_os_error() == Some(libc::ETXTBSY)
}

/// Non-unix platforms have no exec-busy transient; nothing retries.
#[cfg(not(unix))]
fn is_transient_exec_busy(_: &std::io::Error) -> bool {
    false
}

/// An FFmpeg pipe thread the OS refused to start; the spawn's own
/// `io::Error` is the `source()`, so `kind()` and `raw_os_error()` survive.
#[derive(Debug, thiserror::Error)]
#[error("failed to start FFmpeg pipe thread")]
struct PipeThreadStartError {
    source: std::io::Error,
}

/// Spawn `command` (an FFmpeg encode reading raw frames from stdin) and run
/// it to completion with full child custody. The frame write and the stderr
/// drain run on detached threads so an encoder that fills its stderr pipe
/// before consuming stdin cannot deadlock the write, and the encoder's own
/// diagnostics survive a broken stdin pipe: an early codec/argument failure
/// surfaces as EPIPE on the write, which must not discard stderr or skip
/// reaping. A child still running at `timeout` is group-killed and reaped.
/// The threads are collected through channels with a bounded grace after the
/// process group is dead, so a wrapper that outlives the kill with an
/// inherited pipe cannot park the caller past the guard. Stderr is drained to
/// EOF but only its first [`FFMPEG_STDERR_RETAINED_BYTES`] are kept, and an
/// `output` watch kills the encoder once its file passes the media bound.
///
/// Custody outlives the direct child on unix: the child leads its own process
/// group, so after it exits the group is probed. A surviving member means a
/// wrapper backgrounded the real encoder with the pipes redirected — the pipe
/// threads then see a clean EOF and cannot detect it — and the group is killed
/// and the encode refused rather than accepting a container the descendant is
/// still writing. Non-unix platforms have no process group here, so the direct
/// child's exit is the whole custody signal.
fn run_ffmpeg_encode(
    command: &mut Command,
    frames: &Bytes,
    timeout: Duration,
    pipe_grace: Duration,
    codec: &str,
    output: Option<OutputWatch<'_>>,
) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // Own process group so timeout cleanup can reach a non-exec wrapper's
        // surviving encoder child (`terminate_encoder`). Side effect:
        // terminal signals no longer propagate into the encoder — an orphaned
        // encode is bounded work that finishes and exits.
        command.process_group(0);
    }
    // A just-published or concurrently replaced encoder binary can
    // transiently refuse exec (ETXTBSY) on a loaded host; the class is
    // transient by definition, so retry on a short bounded backoff and let a
    // persistent failure surface unchanged.
    let mut child = {
        let mut trials = 0u32;
        loop {
            match command.spawn() {
                Ok(child) => break child,
                Err(error) if is_transient_exec_busy(&error) && trials < 8 => {
                    trials += 1;
                    std::thread::sleep(Duration::from_millis(25 * u64::from(trials)));
                }
                Err(error) => {
                    return Err(DatasetError::Io(std::io::Error::new(
                        error.kind(),
                        format!("failed to launch FFmpeg: {error}"),
                    )));
                }
            }
        }
    };
    // With `process_group(0)` the child leads its own group, so its pid is
    // the pgid the cleanup signals.
    #[cfg(unix)]
    let process_group = child.id() as i32;
    #[cfg(not(unix))]
    let process_group = 0;
    let (Some(mut stdin), Some(mut stderr)) = (child.stdin.take(), child.stderr.take()) else {
        terminate_encoder(&mut child, process_group);
        return Err(DatasetError::Validation(
            "FFmpeg was spawned without piped stdin and stderr".into(),
        ));
    };
    // Output-size violation observed by the custody loop, if any.
    let mut oversized_output = None;
    let (write_tx, write_rx) = std::sync::mpsc::channel();
    let (error_tx, error_rx) = std::sync::mpsc::channel();
    // The detached writer thread needs a `'static` handle, not a copy of the
    // buffer: cloning `Bytes` is a refcount bump, where `to_vec()` memcpied the
    // whole frame stream (hundreds of MB at 1080p).
    let frames = frames.clone();
    let writer = std::thread::Builder::new()
        .name("aiperf-ffmpeg-stdin".to_owned())
        .spawn(move || {
            let result = stdin.write_all(&frames);
            let _ = write_tx.send(result);
        });
    let drainer = writer.and_then(|_| {
        std::thread::Builder::new()
            .name("aiperf-ffmpeg-stderr".to_owned())
            .spawn(move || {
                let _ = error_tx.send(drain_retaining_prefix(
                    &mut stderr,
                    FFMPEG_STDERR_RETAINED_BYTES,
                ));
            })
    });
    if let Err(error) = drainer {
        // Killing the group closes the pipes, so a writer that did start ends.
        terminate_encoder(&mut child, process_group);
        return Err(DatasetError::Io(std::io::Error::new(
            error.kind(),
            PipeThreadStartError { source: error },
        )));
    }
    let deadline = Instant::now() + timeout;
    // Poll rather than block in `wait` so the deadline also covers a child
    // that never reads stdin: the writer stays parked on the full pipe until
    // the group kill below breaks it.
    let outcome = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Ok(status),
            Ok(None) if let Some(size) = output.and_then(OutputWatch::exceeded) => {
                oversized_output = Some(size);
                terminate_encoder(&mut child, process_group);
                break Err(None);
            }
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(10));
            }
            Ok(None) => {
                terminate_encoder(&mut child, process_group);
                break Err(None);
            }
            Err(error) => {
                terminate_encoder(&mut child, process_group);
                break Err(Some(error));
            }
        }
    };
    // Collect the pipe threads, bounded: their pipes close when the process
    // group dies. On the timeout path this only feeds the error message; on
    // the normal-exit path a lapse means a wrapper outlived the direct child
    // with an inherited pipe, which is a custody failure, not a success.
    let write_result = write_rx.recv_timeout(pipe_grace);
    let stderr_result = error_rx.recv_timeout(pipe_grace);
    let custody_lapsed = write_result.is_err() || stderr_result.is_err();
    let (stderr_prefix, stderr_discarded) = stderr_result.unwrap_or_default();
    let stderr_text = stderr_diagnostic(&stderr_prefix, stderr_discarded);
    let status = match outcome {
        Ok(status) => status,
        Err(None) if let (Some(size), Some(watch)) = (oversized_output, output) => {
            return Err(DatasetError::Validation(format!(
                "FFmpeg output for codec {codec:?} reached {size} bytes, past the {}-byte \
                 media bound, and the encoder was killed: {stderr_text}",
                watch.limit
            )));
        }
        Err(None) => {
            return Err(DatasetError::Validation(format!(
                "FFmpeg video encoding for codec {codec:?} exceeded {timeout:?} and was killed: {stderr_text}"
            )));
        }
        Err(Some(error)) => return Err(DatasetError::Io(error)),
    };
    let write_result = match write_result {
        Ok(write_result) if !custody_lapsed => write_result,
        _ => {
            terminate_encoder(&mut child, process_group);
            return Err(DatasetError::Validation(format!(
                "FFmpeg pipe custody lapsed for codec {codec:?}: a wrapper left an \
                 encoder holding the pipes past {pipe_grace:?} after the direct child exited"
            )));
        }
    };
    // Every refusal below still owes the group its cleanup: a wrapper can
    // background the real encoder with the pipes redirected and then fail (or
    // exit 0 without consuming the frames), leaving a survivor that would keep
    // writing after the caller removes the temporary directory.
    if let Err(error) = write_result {
        #[cfg(unix)]
        if process_group_survives(process_group) {
            // SAFETY: a plain signal send; ESRCH is the benign outcome.
            let _ = unsafe { libc::kill(-process_group, libc::SIGKILL) };
        }
        return Err(DatasetError::Validation(format!(
            "FFmpeg exited before consuming all frames for codec {codec:?} ({error}): {stderr_text}"
        )));
    }
    if !status.success() {
        #[cfg(unix)]
        if process_group_survives(process_group) {
            // SAFETY: a plain signal send; ESRCH is the benign outcome.
            let _ = unsafe { libc::kill(-process_group, libc::SIGKILL) };
        }
        return Err(DatasetError::Validation(format!(
            "FFmpeg video encoding failed for codec {codec:?}: {stderr_text}"
        )));
    }
    // The direct child exited 0, but on unix it led its own process group: a
    // wrapper can exit 0 while a descendant it backgrounded — with the pipes
    // redirected, so `custody_lapsed` stays false — keeps writing the output
    // file. Accepting the direct child's status there would hand
    // `read_encoded_video` a partial container that keeps growing after the
    // read and after the temporary directory is unlinked. Probe the group and
    // refuse instead of trusting the wrapper's exit.
    #[cfg(unix)]
    if process_group_survives(process_group) {
        // SAFETY: a plain signal send; ESRCH (the group is already gone) is
        // the benign outcome.
        let _ = unsafe { libc::kill(-process_group, libc::SIGKILL) };
        return Err(DatasetError::Validation(format!(
            "FFmpeg process group {process_group} survived for codec {codec:?}: a wrapper \
             exited 0 while a descendant kept the encode alive; the surviving group was \
             killed and its output refused: {stderr_text}"
        )));
    }
    Ok(())
}

impl SyntheticMediaGenerator for NativeVideoGenerator {
    fn generate(&mut self) -> Result<Option<GeneratedMedia>> {
        // Zero-frame configs (`duration * fps < 1`, e.g. duration=0.1, fps=1)
        // produce no video. The oracle's outcome is pattern-dependent: grid
        // clock and noise return `""` via `_encode_frames_to_base64([])`,
        // which the composer skips via `if data:`, while moving shapes raises
        // `ZeroDivisionError` before encoding. Native returns `Ok(None)` for
        // all patterns — the recorded accepted divergence from the oracle's
        // moving-shapes crash.
        if self.frame_count()? == 0 {
            return Ok(None);
        }
        let frames = self.raw_frames()?;
        let encoded = self.encode(&frames)?;
        let format = match self.config.format {
            SyntheticVideoFormat::Mp4 => SyntheticMediaFormat::VideoMp4,
            SyntheticVideoFormat::WebM => SyntheticMediaFormat::VideoWebM,
        };
        Ok(Some(GeneratedMedia {
            kind: MediaKind::Video,
            wire: self.publisher.publish(format, encoded)?,
            duration_seconds: Some(self.config.duration_seconds),
        }))
    }
}

fn validate(config: &SyntheticVideoConfig) -> Result<()> {
    if config.batch_size == 0 {
        return Err(DatasetError::Validation(
            "a video generator requires batch_size > 0".into(),
        ));
    }
    if config.width == 0 || config.height == 0 {
        return Err(DatasetError::Validation(
            "video width and height must be positive".into(),
        ));
    }
    if config.frames_per_second == 0
        || !config.duration_seconds.is_finite()
        || config.duration_seconds <= 0.0
    {
        return Err(DatasetError::Validation(
            "video duration and frame rate must be finite and positive".into(),
        ));
    }
    if config.codec.trim().is_empty() {
        return Err(DatasetError::Validation(
            "video codec cannot be empty".into(),
        ));
    }
    if config.audio.channels > 2 {
        return Err(DatasetError::Validation(
            "video audio channels must be 0, 1, or 2".into(),
        ));
    }
    if config.audio.channels == 0 && config.audio.codec.is_some() {
        return Err(DatasetError::Validation(
            "video audio codec is set while the audio track is disabled".into(),
        ));
    }
    if config.audio.channels > 0
        && (config.audio.sample_rate_hz == 0 || !matches!(config.audio.bit_depth, 8 | 16 | 24 | 32))
    {
        return Err(DatasetError::Validation(
            "enabled video audio requires a positive sample rate and 8/16/24/32-bit depth".into(),
        ));
    }
    Ok(())
}

fn draw_moving_shapes(
    frame: &mut [u8],
    width: u32,
    height: u32,
    frame_index: usize,
    frame_count: usize,
) {
    let progress = frame_index as f64 / frame_count as f64;
    let red_x = (progress * f64::from(width) * 2.0) as i32;
    let red_y = (height / 2) as i32;
    draw_circle(frame, width, height, red_x, red_y, 15, [255, 0, 0]);
    let green_x = (width / 2) as i32;
    let green_y = (progress * f64::from(height) * 2.0) as i32;
    draw_rectangle(frame, width, height, green_x, green_y, 12, [0, 255, 0]);
    let blue_x = (f64::from(width) * (1.0 - progress * 1.5)) as i32;
    let blue_y = (f64::from(height) * (1.0 - progress * 1.5)) as i32;
    draw_circle(frame, width, height, blue_x, blue_y, 10, [0, 0, 255]);
}

fn draw_grid_clock(
    frame: &mut [u8],
    width: u32,
    height: u32,
    frame_index: usize,
    frame_count: usize,
) {
    for pixel in frame.as_chunks_mut::<3>().0 {
        pixel.copy_from_slice(&[32, 32, 32]);
    }
    for x in (0..width).step_by(32) {
        draw_line(
            frame,
            width,
            height,
            x as i32,
            0,
            x as i32,
            height as i32 - 1,
            [64, 64, 64],
        );
    }
    for y in (0..height).step_by(32) {
        draw_line(
            frame,
            width,
            height,
            0,
            y as i32,
            width as i32 - 1,
            y as i32,
            [64, 64, 64],
        );
    }
    let center_x = width as i32 / 2;
    let center_y = height as i32 / 2;
    let radius = f64::from(width.min(height)) / 4.0;
    let angle = frame_index as f64 / frame_count as f64 * 2.0 * PI;
    let minute_x = center_x + (radius * 0.9 * (angle - PI / 2.0).cos()) as i32;
    let minute_y = center_y + (radius * 0.9 * (angle - PI / 2.0).sin()) as i32;
    draw_line(
        frame,
        width,
        height,
        center_x,
        center_y,
        minute_x,
        minute_y,
        [255, 255, 255],
    );
    let hour = angle / 12.0;
    let hour_x = center_x + (radius * 0.6 * (hour - PI / 2.0).cos()) as i32;
    let hour_y = center_y + (radius * 0.6 * (hour - PI / 2.0).sin()) as i32;
    draw_line(
        frame,
        width,
        height,
        center_x,
        center_y,
        hour_x,
        hour_y,
        [255, 255, 0],
    );
    draw_circle(frame, width, height, center_x, center_y, 3, [255, 0, 0]);
}

fn draw_circle(
    frame: &mut [u8],
    width: u32,
    height: u32,
    center_x: i32,
    center_y: i32,
    radius: i32,
    color: [u8; 3],
) {
    for y in -radius..=radius {
        for x in -radius..=radius {
            if x * x + y * y <= radius * radius {
                put_wrapped(frame, width, height, center_x + x, center_y + y, color);
            }
        }
    }
}

fn draw_rectangle(
    frame: &mut [u8],
    width: u32,
    height: u32,
    center_x: i32,
    center_y: i32,
    half_size: i32,
    color: [u8; 3],
) {
    for y in -half_size..=half_size {
        for x in -half_size..=half_size {
            put_wrapped(frame, width, height, center_x + x, center_y + y, color);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_line(
    frame: &mut [u8],
    width: u32,
    height: u32,
    mut x0: i32,
    mut y0: i32,
    x1: i32,
    y1: i32,
    color: [u8; 3],
) {
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut error = dx + dy;
    loop {
        put(frame, width, height, x0, y0, color);
        if x0 == x1 && y0 == y1 {
            break;
        }
        let twice = 2 * error;
        if twice >= dy {
            error += dy;
            x0 += sx;
        }
        if twice <= dx {
            error += dx;
            y0 += sy;
        }
    }
}

fn put_wrapped(frame: &mut [u8], width: u32, height: u32, x: i32, y: i32, color: [u8; 3]) {
    put(
        frame,
        width,
        height,
        x.rem_euclid(width as i32),
        y.rem_euclid(height as i32),
        color,
    );
}

fn put(frame: &mut [u8], width: u32, height: u32, x: i32, y: i32, color: [u8; 3]) {
    if x < 0 || y < 0 || x >= width as i32 || y >= height as i32 {
        return;
    }
    let offset = (y as usize * width as usize + x as usize) * 3;
    frame[offset..offset + 3].copy_from_slice(&color);
}

#[cfg(any(test, feature = "test-util"))]
impl NativeVideoGenerator {
    /// Exercise the production encoder child-custody path with an authored command.
    #[doc(hidden)]
    pub fn probe_encode(
        command: &mut Command,
        frames: &[u8],
        timeout: Duration,
        pipe_grace: Duration,
        codec: &str,
    ) -> Result<()> {
        run_ffmpeg_encode(
            command,
            &Bytes::copy_from_slice(frames),
            timeout,
            pipe_grace,
            codec,
            None,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::process::Command;

    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;

    use super::*;

    /// Oracle-coupled parity probe. Prints one `PROBE <json>` line
    /// per case for comparison against the Python oracle at 62510dc2b
    /// running the same configs and seed; the
    /// oracle half lives outside the repository, because it needs the pinned
    /// Python checkout. ffmpeg/ffprobe are probed on PATH at runtime so the
    /// raw-frame and WAV hashes still print without them.
    #[test]
    #[ignore = "oracle-coupled parity probe; run on demand"]
    fn parity_probe() {
        use sha2::{Digest, Sha256};

        fn sha256_hex(bytes: &[u8]) -> String {
            let mut hasher = Sha256::new();
            hasher.update(bytes);
            format!("{:x}", hasher.finalize())
        }

        fn probe_available(binary: &str) -> bool {
            Command::new(binary)
                .arg("-version")
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map(|status| status.success())
                .unwrap_or(false)
        }

        let ffmpeg_available = probe_available("ffmpeg");
        let ffprobe_available = probe_available("ffprobe");

        let probe_case = |pattern: SyntheticVideoPattern,
                          format: SyntheticVideoFormat,
                          audio: super::super::SyntheticVideoAudioConfig,
                          seed: u64| {
            let config = SyntheticVideoConfig {
                batch_size: 1,
                dimensions_enabled: true,
                width: 64,
                height: 48,
                duration_seconds: 0.5,
                frames_per_second: 4,
                format,
                codec: "libvpx-vp9".into(),
                pattern,
                audio,
            };
            let mut generator =
                NativeVideoGenerator::new(config.clone(), RngRoot::new(Some(seed))).unwrap();
            let frames = generator.raw_frames().unwrap();
            let mut record = serde_json::json!({
                // Match the oracle's enum values (`VideoSynthType`/`VideoFormat`
                // lowercase strings) so the two halves diff cleanly.
                "pattern": match pattern {
                    SyntheticVideoPattern::MovingShapes => "moving_shapes",
                    SyntheticVideoPattern::GridClock => "grid_clock",
                    SyntheticVideoPattern::Noise => "noise",
                },
                "format": format.extension(),
                "seed": seed,
                "audio_channels": config.audio.channels,
                "frame_count": generator.frame_count().unwrap(),
                "raw_frames_sha256": sha256_hex(&frames),
            });
            if config.audio.channels > 0 {
                // Replay the audio draw on a fresh generator: the audio stream
                // is an independent namespace, so its first draw equals the one
                // `encode` performs on the original generator.
                let mut audio_gen =
                    NativeVideoGenerator::new(config.clone(), RngRoot::new(Some(seed))).unwrap();
                let wav = super::super::audio::generate_noise_wav(
                    &mut audio_gen.audio_rng,
                    config.duration_seconds,
                    config.audio.sample_rate_hz,
                    config.audio.bit_depth,
                    config.audio.channels,
                )
                .unwrap();
                record["audio_wav_sha256"] = serde_json::json!(sha256_hex(&wav));
            }
            if ffmpeg_available {
                let encoded = generator.encode(&frames).unwrap();
                record["container_sha256"] = serde_json::json!(sha256_hex(&encoded));
                // Optional artifact dump for cross-engine decode-compare and
                // repeat-run determinism checks (evidence collection only).
                if let Some(outdir) = std::env::var_os("AIPERF_PROBE_OUTDIR") {
                    let suffix = if config.audio.channels > 0 {
                        "_audio"
                    } else {
                        ""
                    };
                    fs::write(
                        std::path::Path::new(&outdir).join(format!(
                            "{pattern:?}_{}{suffix}.{}",
                            format.extension(),
                            format.extension()
                        )),
                        &encoded,
                    )
                    .unwrap();
                }
                let wire = generator
                    .publisher
                    .publish(
                        match format {
                            SyntheticVideoFormat::Mp4 => SyntheticMediaFormat::VideoMp4,
                            SyntheticVideoFormat::WebM => SyntheticMediaFormat::VideoWebM,
                        },
                        encoded.clone(),
                    )
                    .unwrap();
                let wire = String::from_utf8(wire.to_vec()).unwrap();
                record["wire_prefix"] =
                    serde_json::json!(wire.split_once(',').map(|(prefix, _)| prefix).unwrap());
                if format == SyntheticVideoFormat::Mp4 {
                    // Walk top-level MP4 boxes to locate `moov`: the oracle
                    // sets `movflags=faststart` (moov ahead of mdat), so this
                    // offset is the observable of that behavior.
                    let mut offset = 0usize;
                    let mut moov_offset = None;
                    while offset + 8 <= encoded.len() {
                        let size =
                            u32::from_be_bytes(encoded[offset..offset + 4].try_into().unwrap())
                                as usize;
                        let kind = &encoded[offset + 4..offset + 8];
                        if kind == b"moov" {
                            moov_offset = Some(offset);
                            break;
                        }
                        if size < 8 {
                            break;
                        }
                        offset += size;
                    }
                    record["moov_offset"] = serde_json::json!(moov_offset);
                }
                if ffprobe_available {
                    let directory = tempfile::tempdir().unwrap();
                    let path = directory
                        .path()
                        .join(format!("probe.{}", format.extension()));
                    fs::write(&path, &encoded).unwrap();
                    let output = Command::new("ffprobe")
                        .args([
                            "-v",
                            "error",
                            "-print_format",
                            "json",
                            "-show_format",
                            "-show_streams",
                        ])
                        .arg(&path)
                        .output()
                        .unwrap();
                    assert!(output.status.success());
                    record["ffprobe"] = serde_json::from_slice(&output.stdout).unwrap();
                }
            }
            println!("PROBE {record}");
        };

        let no_audio = super::super::SyntheticVideoAudioConfig::default();
        for pattern in [
            SyntheticVideoPattern::MovingShapes,
            SyntheticVideoPattern::GridClock,
            SyntheticVideoPattern::Noise,
        ] {
            probe_case(pattern, SyntheticVideoFormat::WebM, no_audio.clone(), 42);
        }
        probe_case(
            SyntheticVideoPattern::Noise,
            SyntheticVideoFormat::WebM,
            super::super::SyntheticVideoAudioConfig {
                channels: 1,
                sample_rate_hz: 44_100,
                bit_depth: 16,
                codec: None,
            },
            42,
        );
        probe_case(
            SyntheticVideoPattern::MovingShapes,
            SyntheticVideoFormat::Mp4,
            no_audio,
            42,
        );
    }

    #[test]
    #[ignore = "requires ffmpeg for generation and ffprobe for stream inspection"]
    fn ffmpeg_encodes_a_real_video_with_audio() {
        let config = SyntheticVideoConfig {
            batch_size: 1,
            dimensions_enabled: true,
            width: 16,
            height: 16,
            duration_seconds: 0.25,
            frames_per_second: 8,
            format: SyntheticVideoFormat::WebM,
            codec: "libvpx-vp9".into(),
            pattern: SyntheticVideoPattern::GridClock,
            audio: super::super::SyntheticVideoAudioConfig {
                channels: 1,
                sample_rate_hz: 8_000,
                bit_depth: 16,
                codec: Some("libvorbis".into()),
            },
        };
        let mut generator = NativeVideoGenerator::new(config, RngRoot::new(Some(7))).unwrap();
        let generated = generator.generate().unwrap().unwrap();
        let video = STANDARD
            .decode(generated.wire.split(|byte| *byte == b',').nth(1).unwrap())
            .unwrap();
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("generated.webm");
        fs::write(&path, video).unwrap();
        let output = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "csv=p=0",
            ])
            .arg(&path)
            .output()
            .unwrap();
        assert!(output.status.success());
        let streams = String::from_utf8(output.stdout).unwrap();
        assert!(streams.lines().any(|line| line == "video"));
        assert!(streams.lines().any(|line| line == "audio"));
    }

    /// FFmpeg's output is read back only as a bounded regular file: an
    /// encoder (or wrapper) that leaves a FIFO, a device symlink or an
    /// oversized file at the output path is refused without blocking.
    #[test]
    fn encoded_output_media_is_read_bounded_and_regular_only() {
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("output.mp4");
        fs::write(&output, b"container").unwrap();
        assert_eq!(
            read_encoded_video(&output, 64).unwrap(),
            Bytes::from_static(b"container")
        );
        let error = read_encoded_video(&output, 4).unwrap_err();
        assert!(
            matches!(&error, DatasetError::Io(io) if io.kind() == std::io::ErrorKind::FileTooLarge),
            "{error}"
        );
        fs::write(&output, b"").unwrap();
        assert!(matches!(
            read_encoded_video(&output, 64),
            Err(DatasetError::Validation(_))
        ));

        #[cfg(unix)]
        {
            let fifo = directory.path().join("fifo.mp4");
            let c_path = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
            // SAFETY: `c_path` is a valid NUL-terminated path for the call.
            assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
            let device = directory.path().join("device.mp4");
            std::os::unix::fs::symlink("/dev/zero", &device).unwrap();
            for path in [&fifo, &device] {
                let error = read_encoded_video(path, MAX_MEDIA_BODY_BYTES).unwrap_err();
                assert!(
                    matches!(&error, DatasetError::Io(io) if io.to_string().contains("not a regular file")),
                    "{error:?}"
                );
            }
        }
    }

    /// The drain reads to EOF but keeps only the bounded prefix, counting the
    /// rest, and a short stream is kept whole with nothing discarded.
    #[test]
    fn stderr_drain_retains_a_bounded_prefix_and_reads_to_eof() {
        let stream = vec![b'x'; 4 * FFMPEG_STDERR_RETAINED_BYTES + 17];
        let mut reader = std::io::Cursor::new(&stream);
        let (prefix, discarded) = drain_retaining_prefix(&mut reader, FFMPEG_STDERR_RETAINED_BYTES);
        assert_eq!(prefix.len(), FFMPEG_STDERR_RETAINED_BYTES);
        assert_eq!(
            discarded as usize,
            stream.len() - FFMPEG_STDERR_RETAINED_BYTES
        );
        assert_eq!(reader.position() as usize, stream.len(), "drained to EOF");
        assert!(
            stderr_diagnostic(&prefix, discarded)
                .ends_with(&format!("[... {discarded} further stderr bytes discarded]"))
        );

        let (prefix, discarded) =
            drain_retaining_prefix(&b"  codec failed\n"[..], FFMPEG_STDERR_RETAINED_BYTES);
        assert_eq!(
            (prefix.as_slice(), discarded),
            (&b"  codec failed\n"[..], 0)
        );
        assert_eq!(stderr_diagnostic(&prefix, discarded), "codec failed");
    }

    /// An encoder that writes far more stderr than the retained prefix (and
    /// far more than a pipe buffer) still runs to exit: the drain keeps
    /// reading, so the child never parks on a full pipe and the custody
    /// deadline is not what ends it. The error carries only the bounded prefix.
    #[cfg(unix)]
    #[test]
    fn chatty_encoder_stderr_is_drained_without_deadlock_and_retained_bounded() {
        let chatter = 64 * FFMPEG_STDERR_RETAINED_BYTES;
        let mut command = Command::new("sh");
        command
            .arg("-c")
            .arg(format!(
                "head -c {chatter} /dev/zero | tr '\\0' e >&2; exit 3"
            ))
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        let error = run_ffmpeg_encode(
            &mut command,
            &Bytes::from_static(b"frame"),
            Duration::from_secs(120),
            Duration::from_secs(10),
            "chatty",
            None,
        )
        .unwrap_err()
        .to_string();
        let head: String = error.chars().take(200).collect();
        assert!(
            !error.contains("was killed"),
            "the child deadlocked: {head}"
        );
        assert!(
            error.contains(&format!(
                "[... {} further stderr bytes discarded]",
                chatter - FFMPEG_STDERR_RETAINED_BYTES
            )),
            "{head}"
        );
        assert!(
            error.len() < FFMPEG_STDERR_RETAINED_BYTES + 512,
            "retained stderr is bounded, got {} bytes",
            error.len()
        );
    }

    /// An encoder whose output file grows past the media bound is killed by
    /// the custody loop instead of filling the temporary directory's disk, and
    /// the failure names the bound rather than the hang guard.
    #[cfg(unix)]
    #[test]
    fn encoder_output_past_the_media_bound_is_killed() {
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("output.mp4");
        let mut command = Command::new("sh");
        command
            .arg("-c")
            .arg("head -c 65536 /dev/zero > \"$0\"; exec sleep 600")
            .arg(&output)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        let error = run_ffmpeg_encode(
            &mut command,
            &Bytes::from_static(b"frame"),
            Duration::from_secs(300),
            Duration::from_secs(10),
            "growing",
            Some(OutputWatch {
                path: &output,
                limit: 1024,
            }),
        )
        .unwrap_err()
        .to_string();
        // `head` writes in chunks and the watch polls, so the observed size
        // is any point past the bound up to the full 65536 bytes.
        let reached: u64 = error
            .split_once("reached ")
            .and_then(|(_, rest)| rest.split_once(" bytes, past the 1024-byte media bound"))
            .and_then(|(size, _)| size.parse().ok())
            .unwrap_or_else(|| panic!("{error}"));
        assert!((1025..=65536).contains(&reached), "{error}");
        assert!(error.contains("and the encoder was killed"), "{error}");
    }

    /// A wrapper that consumes the frames, redirects both pipes, backgrounds a
    /// descendant holding the output file and exits 0 must not yield success:
    /// the pipe threads see a clean EOF, so only the process-group probe can
    /// notice the survivor. The encode is refused and the error names the
    /// surviving group, killing it before any read-back could accept a partial
    /// container the descendant is still writing.
    #[cfg(unix)]
    #[test]
    fn detached_descendant_holding_the_output_cannot_yield_success() {
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("output.mp4");
        let mut command = Command::new("sh");
        command
            .arg("-c")
            // `exec 2>/dev/null` closes the stderr pipe in the wrapper before
            // the sleeper inherits it, so the drain thread reaches EOF; `cat`
            // consumes the frames so the writer reports success; the sleeper
            // holds the output file open past the wrapper's exit.
            .arg("exec 2>/dev/null; sleep 600 > \"$0\" & cat >/dev/null; exit 0")
            .arg(&output)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        let error = run_ffmpeg_encode(
            &mut command,
            &Bytes::from_static(b"frame"),
            Duration::from_secs(60),
            Duration::from_secs(10),
            "detached",
            Some(OutputWatch {
                path: &output,
                limit: MAX_MEDIA_BODY_BYTES,
            }),
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("process group") && error.contains("survived"),
            "a detached descendant holding the output must be rejected: {error}"
        );
    }

    /// Exact-process custody proof for the two post-exit refusal arms of
    /// `run_ffmpeg_encode` (the stdin write error and the nonzero wrapper
    /// status). Each case runs in its own isolated test process that becomes a
    /// `PR_SET_CHILD_SUBREAPER`, so the wrapper's detached writer is reparented
    /// to the test instead of init and its fate is observable with `waitpid`:
    /// the writer must die by SIGKILL, the wrapper must already be reaped
    /// (`ECHILD`), the process group must be empty (`ESRCH`), and the writer's
    /// delayed write must never land. That delayed write is the writer's only
    /// write after readiness and is gated behind a bounded `sleep`, so a
    /// missing kill fails the assertions instead of hanging. This proves the
    /// writer was stopped before its delayed write; it does not bound a write
    /// already in flight at the instant of the kill. Every signal sent by the
    /// code under test targets the test-created group only. An unrelated
    /// `sleep` in a separate group, owned by the outer test, must survive each
    /// refusal arm and is then explicitly killed and reaped by that outer test.
    /// A descendant that calls `setsid` leaves the group and stays outside this
    /// custody.
    #[cfg(target_os = "linux")]
    mod subreaper_custody {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::process::{CommandExt, ExitStatusExt};
        use std::path::Path;

        use super::*;

        /// Seconds the detached writer sleeps before its late write; bounds a
        /// regression (missing kill) to a failed assertion, never a hang.
        const LATE_WRITE_DELAY_SECS: u32 = 30;

        /// Passes only the owned fake survivor's identity into the isolated child.
        const SURVIVOR_PID_ENV: &str = "AIPERF_TEST_FFMPEG_UNRELATED_SURVIVOR_PID";

        /// Bounded polling attempts for both checked and fallback survivor reaping.
        const SURVIVOR_REAP_ATTEMPTS: usize = 100_000;

        /// A real process outside the encoder group, owned by the outer test.
        ///
        /// The isolated inner test receives only the survivor's pid through the
        /// environment and never holds this guard, so only the outer test may
        /// assert survival and then kill/reap it. Its drop gives a panic unwind
        /// bounded cleanup without signalling any process the test did not spawn.
        struct UnrelatedSurvivor {
            child: std::process::Child,
            owner: u32,
            reaped: bool,
        }

        impl UnrelatedSurvivor {
            fn spawn() -> Self {
                let mut command = Command::new("sleep");
                command
                    .arg("600")
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .process_group(0);
                let child = command.spawn().unwrap();
                let pid = child.id() as i32;
                // SAFETY: getpgid only inspects the child this test just spawned.
                let group = unsafe { libc::getpgid(pid) };
                assert_eq!(group, pid, "the fake survivor must lead a separate group");
                Self {
                    child,
                    owner: std::process::id(),
                    reaped: false,
                }
            }

            fn for_isolated_test() -> (Option<Self>, String) {
                // ran_in_child re-enters this same test with the outer pid in
                // the environment. Only that outer invocation may spawn a
                // survivor; an inner child would otherwise hold a live direct
                // child that blocks the existing waitpid(-1) custody checks.
                if let Ok(pid) = std::env::var(SURVIVOR_PID_ENV) {
                    return (None, pid);
                }
                let survivor = Self::spawn();
                let pid = survivor.pid().to_string();
                (Some(survivor), pid)
            }

            fn pid(&self) -> i32 {
                self.child.id() as i32
            }

            fn report_fallback(arguments: std::fmt::Arguments<'_>) {
                let _ = std::io::Write::write_fmt(&mut std::io::stderr().lock(), arguments);
            }

            fn reap_bounded(&mut self) -> std::io::Result<Option<std::process::ExitStatus>> {
                for _ in 0..SURVIVOR_REAP_ATTEMPTS {
                    if let Some(status) = self.child.try_wait()? {
                        return Ok(Some(status));
                    }
                    std::thread::yield_now();
                }
                Ok(None)
            }

            fn assert_alive_and_reap(mut self) {
                let pid = self.pid();
                assert_eq!(
                    self.child.try_wait().unwrap(),
                    None,
                    "FFmpeg group cleanup killed unrelated survivor {pid}"
                );
                self.child
                    .kill()
                    .unwrap_or_else(|error| panic!("kill fake survivor {pid}: {error}"));
                let status = self
                    .reap_bounded()
                    .unwrap_or_else(|error| panic!("reap fake survivor {pid}: {error}"))
                    .unwrap_or_else(|| {
                        panic!(
                            "fake survivor {pid} was not reaped within {SURVIVOR_REAP_ATTEMPTS} attempts"
                        )
                    });
                assert_eq!(
                    status.signal(),
                    Some(libc::SIGKILL),
                    "fake survivor {pid} has unexpected exit status {status}"
                );
                let mut raw_status = 0;
                // SAFETY: the Child handle already reaped this exact pid, so a
                // second nonblocking wait must report no such child, not a zombie.
                let reaped = unsafe { libc::waitpid(pid, &mut raw_status, libc::WNOHANG) };
                assert_eq!(
                    (reaped, std::io::Error::last_os_error().raw_os_error()),
                    (-1, Some(libc::ECHILD)),
                    "fake survivor {pid} must be reaped, not left as a zombie"
                );
                self.reaped = true;
            }
        }

        impl Drop for UnrelatedSurvivor {
            fn drop(&mut self) {
                if std::process::id() != self.owner || self.reaped {
                    return;
                }
                // Panic fallback only: the normal path above checks the kill,
                // bounded reap, SIGKILL status and absence of a zombie. Never
                // block in wait or panic while unwinding; report best-effort.
                if let Err(error) = self.child.kill() {
                    Self::report_fallback(format_args!(
                        "fallback kill of fake survivor {} failed: {error}\n",
                        self.pid()
                    ));
                    return;
                }
                match self.reap_bounded() {
                    Ok(Some(status)) if status.signal() == Some(libc::SIGKILL) => {}
                    Ok(Some(status)) => Self::report_fallback(format_args!(
                        "fallback reap of fake survivor {} returned unexpected status {status}\n",
                        self.pid()
                    )),
                    Ok(None) => Self::report_fallback(format_args!(
                        "fallback reap of fake survivor {} exhausted {SURVIVOR_REAP_ATTEMPTS} attempts\n",
                        self.pid()
                    )),
                    Err(error) => Self::report_fallback(format_args!(
                        "fallback reap of fake survivor {} failed: {error}\n",
                        self.pid()
                    )),
                }
            }
        }

        /// Restores the isolated test process's previous subreaper setting.
        struct Subreaper {
            previous: i32,
            active: bool,
        }

        impl Subreaper {
            fn install() -> Self {
                let mut previous = 0_i32;
                // SAFETY: PR_GET_CHILD_SUBREAPER writes to a valid stack integer.
                let read =
                    unsafe { libc::prctl(libc::PR_GET_CHILD_SUBREAPER, &mut previous as *mut i32) };
                assert_eq!(read, 0, "{}", std::io::Error::last_os_error());
                // SAFETY: PR_SET_CHILD_SUBREAPER takes an integer, not a pointer.
                let set = unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1) };
                assert_eq!(set, 0, "{}", std::io::Error::last_os_error());
                Self {
                    previous,
                    active: true,
                }
            }

            fn restore(mut self) {
                // SAFETY: PR_SET_CHILD_SUBREAPER takes an integer, not a pointer.
                let set = unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, self.previous) };
                assert_eq!(set, 0, "{}", std::io::Error::last_os_error());
                let mut current = -1_i32;
                // SAFETY: PR_GET_CHILD_SUBREAPER writes to a valid stack integer.
                let read =
                    unsafe { libc::prctl(libc::PR_GET_CHILD_SUBREAPER, &mut current as *mut i32) };
                assert_eq!(read, 0, "{}", std::io::Error::last_os_error());
                assert_eq!(current, self.previous, "subreaper setting was not restored");
                self.active = false;
            }
        }

        impl Drop for Subreaper {
            fn drop(&mut self) {
                if !self.active {
                    return;
                }
                // Panic fallback only: checked normal-path restoration above
                // verifies the readback. Never panic inside Drop during unwinding.
                // SAFETY: restores this isolated process's previous integer setting.
                let _ = unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, self.previous) };
            }
        }

        fn read_pid(path: &Path) -> i32 {
            let text = fs::read_to_string(path).unwrap();
            text.trim()
                .parse()
                .unwrap_or_else(|_| panic!("pid file {path:?}: {text:?}"))
        }

        /// Run a wrapper that starts a detached writer in its own process group
        /// (stdin/stdout/stderr redirected, so the pipe threads see a clean EOF),
        /// waits on a FIFO until that writer has written `early`, then runs
        /// `tail`. Returns the encode error after asserting full group custody.
        fn refused_with_detached_writer(tail: &str, frames: &[u8]) -> String {
            let subreaper = Subreaper::install();
            let directory = tempfile::tempdir().unwrap();
            let sync = directory.path().join("sync");
            let fifo = CString::new(sync.as_os_str().as_bytes()).unwrap();
            // SAFETY: a valid NUL-terminated path and a plain mode integer.
            let made = unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) };
            assert_eq!(made, 0, "{}", std::io::Error::last_os_error());
            // The writer forks its `sleep` before signalling readiness, so every
            // group member's pid is allocated while the wrapper is still alive.
            let script = format!(
                "exec 2>/dev/null; dir=$0; printf %s $$ > \"$dir/wrapper.pid\"; \
                 sh -c 'sleep {LATE_WRITE_DELAY_SECS} & s=$!; printf early >> \"$1/output\"; \
                 printf ready > \"$1/sync\"; wait $s; printf late >> \"$1/output\"' \
                 sh \"$dir\" </dev/null >/dev/null & \
                 printf %s $! > \"$dir/writer.pid\"; read _ < \"$dir/sync\"; {tail}"
            );
            let mut command = Command::new("sh");
            command
                .arg("-c")
                .arg(script)
                .arg(directory.path())
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::piped());
            let error = run_ffmpeg_encode(
                &mut command,
                &Bytes::copy_from_slice(frames),
                Duration::from_secs(60),
                Duration::from_secs(10),
                "detached-writer",
                None,
            )
            .unwrap_err()
            .to_string();
            let output = directory.path().join("output");
            let at_return = fs::read(&output).unwrap();
            let wrapper = read_pid(&directory.path().join("wrapper.pid"));
            let writer = read_pid(&directory.path().join("writer.pid"));
            assert_ne!(wrapper, writer);

            // The direct child was reaped by the encode itself, not by us.
            let mut status = 0;
            // SAFETY: waitpid with a valid status pointer and WNOHANG.
            let reaped = unsafe { libc::waitpid(wrapper, &mut status, libc::WNOHANG) };
            assert_eq!(
                (reaped, std::io::Error::last_os_error().raw_os_error()),
                (-1, Some(libc::ECHILD)),
                "the wrapper {wrapper} must already be reaped"
            );

            // The detached writer, adopted by this subreaper, died by SIGKILL.
            // SAFETY: blocking waitpid on an adopted child with a valid pointer;
            // bounded by the writer's own sleep if the kill regressed.
            let reaped = unsafe { libc::waitpid(writer, &mut status, 0) };
            assert_eq!(reaped, writer, "{}", std::io::Error::last_os_error());
            assert!(
                libc::WIFSIGNALED(status) && libc::WTERMSIG(status) == libc::SIGKILL,
                "the detached writer {writer} must die by SIGKILL, got {status:#x}"
            );
            // Reap any other adopted group member (the writer's `sleep`), each
            // of which must also have been killed. There may be none: the
            // writer's shell can reap its own SIGKILLed `sleep` in `wait`
            // before its own SIGKILL lands, so the count is not asserted.
            loop {
                // SAFETY: blocking waitpid on any adopted child, valid pointer.
                let reaped = unsafe { libc::waitpid(-1, &mut status, 0) };
                if reaped == -1 {
                    assert_eq!(
                        std::io::Error::last_os_error().raw_os_error(),
                        Some(libc::ECHILD)
                    );
                    break;
                }
                assert!(
                    libc::WIFSIGNALED(status) && libc::WTERMSIG(status) == libc::SIGKILL,
                    "adopted group member {reaped} must die by SIGKILL, got {status:#x}"
                );
            }

            // The whole group is gone.
            // SAFETY: signal 0 only checks existence of the test-created group.
            let probe = unsafe { libc::kill(-wrapper, 0) };
            assert_eq!(
                (probe, std::io::Error::last_os_error().raw_os_error()),
                (-1, Some(libc::ESRCH)),
                "process group {wrapper} must be empty"
            );

            // The unrelated fixture is still in its own distinct group. The
            // outer parent separately proves it is alive (not a zombie) after
            // this inner test returns, then performs its exact-pid cleanup.
            let survivor = std::env::var(SURVIVOR_PID_ENV)
                .unwrap()
                .parse::<i32>()
                .unwrap();
            assert_ne!(survivor, wrapper);
            // SAFETY: getpgid only inspects the outer test's fake survivor.
            let survivor_group = unsafe { libc::getpgid(survivor) };
            assert_eq!(survivor_group, survivor);
            assert_ne!(survivor_group, wrapper);

            // Every group member is dead and reaped, so the output is final:
            // the writer ran before the refusal and its delayed write never
            // landed.
            let after_reap = fs::read(&output).unwrap();
            assert_eq!(at_return, b"early", "the writer ran before the refusal");
            assert_eq!(after_reap, b"early", "the delayed write must never land");

            let directory_path = directory.path().to_path_buf();
            directory.close().unwrap();
            assert!(
                !directory_path.exists(),
                "temporary artifact directory must be removed: {directory_path:?}"
            );
            subreaper.restore();
            error
        }

        /// The wrapper consumes every frame, leaves a detached writer and exits
        /// nonzero: the `!status.success()` arm must kill the surviving group.
        #[test]
        fn nonzero_wrapper_after_detached_writer_kills_the_group() {
            let (survivor, survivor_pid) = UnrelatedSurvivor::for_isolated_test();
            if aiperf_test_support::isolation::ran_in_child(
                concat!(
                    module_path!(),
                    "::nonzero_wrapper_after_detached_writer_kills_the_group"
                ),
                &[(SURVIVOR_PID_ENV, Some(survivor_pid.as_str()))],
            ) {
                survivor.unwrap().assert_alive_and_reap();
                return;
            }
            let error = refused_with_detached_writer("cat >/dev/null; exit 3", b"frame");
            assert!(
                error.contains("FFmpeg video encoding failed for codec \"detached-writer\""),
                "{error}"
            );
        }

        /// The wrapper leaves a detached writer and exits 0 without reading
        /// stdin: a frame stream larger than any default pipe buffer makes the
        /// write fail with a broken pipe, and that arm must kill the group.
        #[test]
        fn early_stdin_broken_pipe_after_detached_writer_kills_the_group() {
            let (survivor, survivor_pid) = UnrelatedSurvivor::for_isolated_test();
            if aiperf_test_support::isolation::ran_in_child(
                concat!(
                    module_path!(),
                    "::early_stdin_broken_pipe_after_detached_writer_kills_the_group"
                ),
                &[(SURVIVOR_PID_ENV, Some(survivor_pid.as_str()))],
            ) {
                survivor.unwrap().assert_alive_and_reap();
                return;
            }
            let frames = vec![0_u8; 4 << 20];
            let error = refused_with_detached_writer("exit 0", &frames);
            assert!(
                error.contains("FFmpeg exited before consuming all frames")
                    && error.contains("Broken pipe"),
                "{error}"
            );
        }
    }

    /// An authored geometry whose raw frame stream the host cannot hold is a
    /// validation error, not an allocator abort.
    #[test]
    fn unallocatable_raw_frame_stream_is_a_validation_error() {
        let config = SyntheticVideoConfig {
            batch_size: 1,
            dimensions_enabled: true,
            width: u32::MAX,
            height: u32::MAX / 4,
            duration_seconds: 1.0,
            frames_per_second: 1,
            format: SyntheticVideoFormat::Mp4,
            codec: "libx264".into(),
            pattern: SyntheticVideoPattern::GridClock,
            audio: super::super::SyntheticVideoAudioConfig {
                channels: 0,
                sample_rate_hz: 8_000,
                bit_depth: 16,
                codec: None,
            },
        };
        let mut generator = NativeVideoGenerator::new(config, RngRoot::new(Some(7))).unwrap();
        let error = generator.raw_frames().unwrap_err();
        assert!(
            matches!(&error, DatasetError::Validation(message) if message.contains("cannot allocate")),
            "{error:?}"
        );
    }

    #[test]
    fn generate_returns_none_when_duration_times_fps_floors_to_zero_frames() {
        // Python ground truth, confirmed by real execution
        // (`uv run python`) against
        // VideoConfig(duration=0.1, fps=1, width=8, height=6,
        // synth_type="grid_clock"): `_generate_frames` computes
        // `total_frames = int(duration * fps) == 0`, the grid_clock
        // and noise synth types return an empty frame list without error,
        // and `_encode_frames_to_base64` returns `""` for an empty list --
        // this is a fully valid config under Pydantic's `duration: gt=0.0` and
        // `fps: ge=1` constraints, not dead code. Rust's `frame_count()`
        // must report zero frames for this case (`frames < 1.0`), and
        // `generate()` must return `Ok(None)` without invoking FFmpeg at all
        // -- so this test needs no ffmpeg/ffprobe binary.
        let config = SyntheticVideoConfig {
            batch_size: 1,
            dimensions_enabled: true,
            width: 8,
            height: 6,
            duration_seconds: 0.1,
            frames_per_second: 1,
            format: SyntheticVideoFormat::Mp4,
            codec: "libx264".into(),
            pattern: SyntheticVideoPattern::GridClock,
            audio: super::super::SyntheticVideoAudioConfig {
                channels: 0,
                sample_rate_hz: 8_000,
                bit_depth: 16,
                codec: None,
            },
        };
        let mut generator = NativeVideoGenerator::new(config, RngRoot::new(Some(7))).unwrap();

        assert_eq!(
            generator.frame_count().unwrap(),
            0,
            "duration=0.1 * fps=1 floors to zero frames"
        );
        assert_eq!(
            generator.generate().unwrap(),
            None,
            "a generator that floors to zero frames must decline to produce media, \
             matching Python's VideoGenerator.generate() returning \"\" for this config"
        );
    }
}
