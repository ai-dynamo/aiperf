# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

FROM alpine:3.20@sha256:d9e853e87e55526f6b2917df91a2115c36dd7c696a35be12163d44e6e2a4b6bc
RUN apk add --no-cache git patch \
 && mkdir -p /testbed /logs/verifier && chmod 0777 /logs/verifier
WORKDIR /testbed
RUN touch command-result.txt \
 && git init -q && git add command-result.txt \
 && git -c user.name=fixture -c user.email=fixture@example.invalid commit -qm base
