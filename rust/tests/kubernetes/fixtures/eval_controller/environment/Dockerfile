# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The fixture replaces this selector with its resolved RepoDigest before locking/building.
FROM alpine:3.20
RUN apk add --no-cache git patch && mkdir -p /testbed /logs/verifier && chmod 0777 /logs/verifier
WORKDIR /testbed
RUN touch result.txt && git init -q && git add result.txt && git -c user.name=fixture -c user.email=fixture@example.invalid commit -qm base
