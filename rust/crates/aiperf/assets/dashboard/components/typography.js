// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Named text styles for Canvas charts. DOM typography uses the corresponding
 * `--font-size-*` CSS tokens in style.css; Chart.js requires numeric pixels.
 *
 * Verbatim port of `crates/kube/operator/ui/assets/operator-ui/lib/typography.js` (kept under
 * `components/` because the dashboard's `lib/` belongs to the projection
 * client).
 */
export const CHART_TYPOGRAPHY = Object.freeze({
  AXIS_TICK: 12,
  AXIS_LABEL: 14,
  QUADRANT_LABEL_FONT: '12px Inter, system-ui, sans-serif',
});
