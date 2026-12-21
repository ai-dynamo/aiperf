// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The detached observation edge's login handoff: exchange a Kubernetes
// credential for the session cookie via the existing mint route, then
// navigate to the run page. The credential crosses once, in the POST's
// Authorization header — never in the URL, referrer, or storage.
//
// Both routes resolve against the page's serving base, so a gateway that
// serves the observatory under a path prefix keeps the mint POST and the
// post-login navigation inside that prefix.

import {
  evalPageRoute,
  evalRunRefFromLocation,
  evalSessionRoute,
} from './lib/base.js';

const runRef = evalRunRefFromLocation();

// The detached carrier is `kube-{namespace}~{name}~{uid}`; `~` appears in
// neither DNS-1123 names nor UIDs, so the split is unambiguous.
const triple = (() => {
  const parts = (runRef ?? '').split('~');
  if (!parts[0]?.startsWith('kube-') || parts.length !== 3) return null;
  return { namespace: parts[0].slice('kube-'.length), name: parts[1] };
})();

const form = document.getElementById('login');
const field = document.getElementById('credential');
const button = document.getElementById('submit');
const errorBox = document.getElementById('error');

function showError(message) {
  errorBox.textContent = message;
}

if (!triple) {
  button.disabled = true;
  showError('This page does not name a cluster eval run.');
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  if (!triple) return;
  const credential = field.value;
  if (!credential) return;
  button.disabled = true;
  showError('');
  try {
    const response = await fetch(evalSessionRoute(), {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        authorization: `Bearer ${credential}`,
      },
      body: JSON.stringify({ namespace: triple.namespace, name: triple.name }),
    });
    // The credential is never echoed back or retained; clear it before any
    // outcome is handled.
    field.value = '';
    if (response.ok) {
      window.location.assign(evalPageRoute(runRef));
      return;
    }
    if (response.status === 401) {
      showError('The credential was refused.');
    } else if (response.status === 403) {
      showError('This credential is not authorized to observe that run.');
    } else if (response.status === 503) {
      showError('The observation service is unavailable; try again shortly.');
    } else {
      showError(`Sign-in failed (HTTP ${response.status}).`);
    }
  } catch {
    field.value = '';
    showError('The observation service is unreachable.');
  } finally {
    button.disabled = false;
  }
});
