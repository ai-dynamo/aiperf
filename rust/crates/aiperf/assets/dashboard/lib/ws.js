// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Projection connection lifecycle.
 *
 * Owns: connect / reconnect / close, the `aiperf.live.view.v1` subprotocol
 * selection, frame dispatch into ./ws-dispatch.js, and the connection-state
 * signal the status bar renders.
 *
 * There is no subscribe frame. Selecting the subprotocol on a fresh connection
 * *is* the subscription, so a resync is a reconnect: the server bootstraps the
 * new socket with a snapshot and the client installs it atomically.
 *
 * Reconnect uses bounded exponential backoff with jitter. A refusal the server
 * will repeat (`schema_mismatch`, `identity_mismatch`, or
 * `snapshot_unavailable`) stops the loop instead of hammering the endpoint.
 */

import { connection, log } from './state.js';
import { handleFrame } from './ws-dispatch.js';
import {
  LIVE_VIEW_SUBPROTOCOL,
  MAX_DIFF_FRAME_BYTES,
  liveViewWsUrl,
  subjectFromLocation,
} from './api.js';

const BACKOFF_BASE_MS = 1000;
const BACKOFF_CAP_MS = 30000;

let currentWs = null;
let reconnectTimer = null;
let reconnectEnabled = true;
let retryAttempt = 0;

function clearReconnectTimer() {
  if (reconnectTimer !== null) {
    clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }
}

/** Byte length of one received frame, or 0 when it cannot be measured. */
function frameByteLength(data) {
  if (typeof data === 'string') return new TextEncoder().encode(data).length;
  if (data instanceof ArrayBuffer) return data.byteLength;
  if (ArrayBuffer.isView(data)) return data.byteLength;
  if (typeof Blob !== 'undefined' && data instanceof Blob) return data.size;
  return 0;
}

/**
 * Open the projection socket for `subject` (default: the page's own subject).
 *
 * A page that names no subject is refused rather than pointed at an unscoped
 * root endpoint: guessing would silently subscribe to the wrong run.
 */
export function connectWebSocket({ subject = subjectFromLocation(), onOpen } = {}) {
  reconnectEnabled = true;
  clearReconnectTimer();

  if (!subject) {
    connection.value = 'error';
    log({ severity: 'error', category: 'connection',
          message: 'this page names no run or sweep; refusing to guess an unscoped endpoint' });
    return;
  }

  const url = liveViewWsUrl(subject);
  connection.value = 'connecting';
  log(`connecting to ${url}`);

  let ws;
  try {
    ws = new WebSocket(url, [LIVE_VIEW_SUBPROTOCOL]);
  } catch (error) {
    connection.value = 'error';
    log({ severity: 'error', category: 'connection', message: `connect failed: ${error.message}` });
    return;
  }
  currentWs = ws;

  ws.onopen = () => {
    if (currentWs !== ws) return;
    // Selecting the subprotocol is the whole subscription, so a server that
    // did not negotiate it is not speaking this contract. Retrying would
    // repeat the mismatch: fail terminally and say so.
    const negotiated = ws.protocol;
    if (negotiated !== LIVE_VIEW_SUBPROTOCOL) {
      reconnectEnabled = false;
      connection.value = 'error';
      log({ severity: 'error', category: 'connection',
            message: `server did not negotiate ${LIVE_VIEW_SUBPROTOCOL}`
              + ` (got ${negotiated ? JSON.stringify(negotiated) : 'none'});`
              + ' refusing to interpret the stream' });
      try { ws.close(); } catch (_) { /* best effort */ }
      return;
    }
    retryAttempt = 0;
    connection.value = 'connected';
    log(`connected (${LIVE_VIEW_SUBPROTOCOL})`);
    if (onOpen) onOpen(subject);
  };

  ws.onmessage = (event) => {
    if (currentWs !== ws) return;

    // Bound the frame before parsing it: an oversized payload is refused with
    // a labelled resync rather than becoming a parse cost.
    const size = frameByteLength(event.data);
    if (size > MAX_DIFF_FRAME_BYTES) {
      log({ severity: 'warn', category: 'ws',
            message: `frame of ${size} bytes exceeds the ${MAX_DIFF_FRAME_BYTES}-byte budget; resyncing` });
      try { ws.close(); } catch (_) { /* best effort */ }
      return;
    }

    let frame;
    try {
      frame = JSON.parse(event.data);
    } catch (error) {
      log({ severity: 'warn', category: 'ws', message: `unparseable frame dropped: ${error.message}` });
      return;
    }
    let directive;
    try {
      directive = handleFrame(frame, subject);
    } catch (error) {
      log({ severity: 'error', category: 'ws', message: `frame handling failed: ${error.message}` });
      return;
    }
    if (!directive?.resync) return;

    if (directive.terminal) {
      // Reconnecting would be refused identically; stop and say so.
      reconnectEnabled = false;
      connection.value = 'error';
      log({ severity: 'error', category: 'connection',
            message: `not reconnecting (${directive.resync})` });
      return;
    }
    // A resync is a reconnect — there is no client→server frame to send.
    log({ severity: 'warn', category: 'connection',
          message: `resyncing (${directive.resync})` });
    try { ws.close(); } catch (_) { /* best effort */ }
  };

  ws.onclose = () => {
    if (currentWs !== ws) return;
    currentWs = null;
    if (!reconnectEnabled) {
      if (connection.value !== 'error') connection.value = 'disconnected';
      log('disconnected');
      return;
    }
    connection.value = 'disconnected';
    scheduleReconnect(subject, onOpen);
  };

  ws.onerror = () => {
    if (currentWs !== ws) return;
    connection.value = 'error';
    log({ severity: 'error', category: 'connection', message: 'WebSocket error' });
  };
}

function scheduleReconnect(subject, onOpen) {
  clearReconnectTimer();
  const attempt = Math.min(retryAttempt++, 5);
  const backoff = Math.min(BACKOFF_BASE_MS * 2 ** attempt, BACKOFF_CAP_MS);
  // Jitter fills at most 25% of the remaining headroom, so the total wait
  // never exceeds the documented cap.
  const jitter = Math.floor(Math.random() * (BACKOFF_CAP_MS - backoff) * 0.25);
  log(`reconnecting in ${Math.round((backoff + jitter) / 1000)}s`);
  reconnectTimer = setTimeout(() => {
    reconnectTimer = null;
    if (reconnectEnabled) connectWebSocket({ subject, onOpen });
  }, backoff + jitter);
}

/** Tear down the current socket (used by window beforeunload and unmount). */
export function teardownWebSocket() {
  reconnectEnabled = false;
  clearReconnectTimer();
  if (currentWs) {
    const ws = currentWs;
    currentWs = null;
    try { ws.close(); } catch (_) { /* best effort */ }
  }
}
