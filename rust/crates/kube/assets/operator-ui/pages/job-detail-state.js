// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const COMPLETED_PHASES = new Set(['completed', 'succeeded']);
const CANCELLED_PHASES = new Set(['cancelled', 'canceled']);
const TERMINAL_PHASES = new Set([
  ...COMPLETED_PHASES,
  ...CANCELLED_PHASES,
  'failed',
  'error',
  'partiallyfailed',
  'archived',
]);

// An archived row is a retained run that already ended, whatever its phase.
// An `Unknown` archived phase means "artifacts available; terminal outcome
// not recorded" — not a live run — so it must stop polling and hide the live
// panels. A live CR whose status has no phase yet also reads `Unknown`, which
// is why this keys on the row's source rather than adding `unknown` to the
// terminal phases.
export function deriveJobRunState({ phase, epoch, runEpoch, source }) {
  const phaseLower = (phase ?? 'Unknown').toLowerCase();
  const selectedRunEpoch = epoch != null ? String(epoch) : null;
  const liveRunEpoch = runEpoch != null ? String(runEpoch) : null;
  const viewingCurrentRun = epoch === undefined
    || (liveRunEpoch != null && selectedRunEpoch === liveRunEpoch);

  const isTerminal = TERMINAL_PHASES.has(phaseLower) || source === 'archived';
  return {
    phaseLower,
    isRunning: phaseLower === 'running',
    isCompleted: COMPLETED_PHASES.has(phaseLower),
    isCancelled: CANCELLED_PHASES.has(phaseLower),
    isPartiallyFailed: phaseLower === 'partiallyfailed',
    isArchived: phaseLower === 'archived',
    isFinal: COMPLETED_PHASES.has(phaseLower)
      || phaseLower === 'archived'
      || source === 'archived',
    isTerminal,
    viewingCurrentRun,
    pollingDone: isTerminal,
    showLiveRunPanels: !isTerminal,
  };
}
