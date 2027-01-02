#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

set -eu
command_artifact=/testbed/command-result.txt
test -f "$command_artifact"
case "$(cat "$command_artifact")" in
  accepted) reward=1.0 ;;
  rejected) reward=0.0 ;;
  *) exit 96 ;;
esac
printf '{"reward":%s}\n' "$reward" > /logs/verifier/reward.json
