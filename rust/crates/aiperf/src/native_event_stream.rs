// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The bounded protocol-v2 event frame reader for a native execution child's
//! stdout.
//!
//! Every native parent that observes an `--execute-v2` child — the profile
//! parent and the distributed controller — reads the same newline-framed
//! event stream with the same discipline: a hard per-frame byte budget, UTF-8
//! admission, and a cooperative stop flag so a blocked read never stalls child
//! reaping or the control writer. This module owns that framing layer; each
//! parent keeps its own envelope admission and dispatch policy above it.

use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, ensure};

/// The fields every native execution event carries, read before the kind's
/// strict decode. `Cow` borrows unescaped strings from the frame.
#[derive(serde::Deserialize)]
pub(crate) struct NativeEventEnvelope<'a> {
    pub(crate) protocol_version: Option<u64>,
    pub(crate) sequence: Option<u64>,
    #[serde(borrow)]
    pub(crate) event: Option<std::borrow::Cow<'a, str>>,
    #[serde(borrow)]
    pub(crate) benchmark_id: Option<std::borrow::Cow<'a, str>>,
}

/// Strictly decode one event frame as `T`, naming the kind on failure.
pub(crate) fn decode_native_event<T: serde::de::DeserializeOwned>(
    frame: &[u8],
    kind: &str,
) -> Result<T> {
    serde_json::from_slice(frame)
        .with_context(|| format!("decode native execution {kind} event strictly"))
}

pub(crate) struct NativeEventFrameBuffer {
    frame: Vec<u8>,
    chunk: [u8; 8192],
    next: usize,
    end: usize,
}

impl Default for NativeEventFrameBuffer {
    fn default() -> Self {
        Self {
            frame: Vec::new(),
            chunk: [0; 8192],
            next: 0,
            end: 0,
        }
    }
}

/// Discard stdout after framing is lost, retaining a constant memory bound.
/// Keep reading until EOF or the owner's stop flag so the child cannot block
/// on a full pipe while its parent waits to reap it.
pub(crate) fn drain_native_event_stream(stdout: &mut impl Read, stop: &AtomicBool) {
    let mut chunk = [0_u8; 8192];
    while !stop.load(Ordering::SeqCst) {
        match stdout.read(&mut chunk) {
            Ok(0) => break,
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            Err(_) => break,
        }
    }
}

pub(crate) fn read_native_event_frame(
    stdout: &mut impl Read,
    buffered: &mut NativeEventFrameBuffer,
    stop: &AtomicBool,
    max_bytes: usize,
) -> Result<Option<Vec<u8>>> {
    loop {
        while buffered.next < buffered.end {
            let byte = buffered.chunk[buffered.next];
            buffered.next += 1;
            if byte == b'\n' {
                ensure!(
                    !buffered.frame.is_empty(),
                    "native execution event frame is blank"
                );
                let frame = std::mem::take(&mut buffered.frame);
                std::str::from_utf8(&frame).context("decode native execution event as UTF-8")?;
                return Ok(Some(frame));
            }
            ensure!(
                buffered.frame.len() < max_bytes,
                "native execution event frame exceeds {max_bytes} bytes"
            );
            buffered.frame.push(byte);
        }
        if stop.load(Ordering::SeqCst) {
            return Ok(None);
        }
        match stdout.read(&mut buffered.chunk) {
            Ok(0) => {
                if buffered.frame.is_empty() {
                    return Ok(None);
                }
                let frame = std::mem::take(&mut buffered.frame);
                std::str::from_utf8(&frame).context("decode native execution event as UTF-8")?;
                return Ok(Some(frame));
            }
            Ok(count) => {
                buffered.next = 0;
                buffered.end = count;
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            Err(error) => return Err(error).context("read native execution event frame"),
        }
    }
}
