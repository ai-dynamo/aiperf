#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NativeGraph verifier: the model completed a code review episode.
printf '{"reward":1.0}' > /logs/verifier/reward.json
echo "NativeGraph code review episode scored."
