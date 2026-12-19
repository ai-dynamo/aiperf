// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The controller-owned credit lane.

// Whether a run is driven by the controller's credit issuer, and with what
// per-phase admission.
pub mod activation;
// The worker-group credit lane adapted to `aiperf_workloads::scheduling::credit_work`'s
// execution seam.
pub mod consumer;
// The controller's single credit-issuing loop: cursor, phase pacing, and
// concurrency admission above the router.
pub mod issuer;
/// Fenced, deterministic accounting for controller-owned credit leases.
pub mod lease;
pub mod protocol;
pub mod router;
pub mod transport;
// Velo carriage for the controller-owned credit lane.
pub mod velo;
