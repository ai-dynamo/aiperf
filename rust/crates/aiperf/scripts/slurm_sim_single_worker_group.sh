#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The one-worker case uses the same real automatic bootstrap as the multi-rank
# proof; only scheduler placement and requested count differ.
export AIPERF_SLURM_SIM_WORKER_GROUPS=1
export AIPERF_SLURM_SIM_REQUESTS=20
exec bash "$(dirname "${BASH_SOURCE[0]}")/slurm_sim.sh"
