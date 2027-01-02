# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
FROM alpine:3.20
COPY case.txt buggy.txt /fixture/
RUN mkdir -p /work /logs/verifier && chmod 0777 /work /logs/verifier
WORKDIR /work
