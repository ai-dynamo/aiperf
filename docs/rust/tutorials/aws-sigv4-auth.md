<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Benchmarking AWS Endpoints

This guide walks you through benchmarking inference endpoints protected by AWS IAM authentication. With `--auth-type sigv4`, AIPerf signs every HTTP request with your AWS credentials -- you tell it the AWS region, and the signing name comes from the transport or `--aws-service`.

## What's Supported

| Scenario | Non-Streaming | Streaming | Notes |
|----------|:---:|:---:|-------|
| SageMaker + vLLM/LMI container | Yes | Yes | Use the SageMaker transport (`--sagemaker-endpoint-name`), which derives the URL, invocation path, and signing name, and decodes SageMaker's eventstream framing. See [AWS SageMaker](aws-sagemaker.md). |
| SageMaker via the plain HTTP transport | Yes | Yes, with care | Explicit `--url` + `--endpoint` path; see below. |
| API Gateway + vLLM/TGI/NIM | Untested | Untested | SigV4 signing with the `execute-api` scope is supported (`--aws-service execute-api`); the full path has not been verified against a deployed API Gateway. |
| Bedrock Converse / InvokeModel | No | No | Different request/response schema -- not OpenAI-compatible. Signing itself is supported (`--aws-service bedrock`). |

Endpoints that send `multipart/form-data` (`image_edit`, `video_generation`) are
not supported: signing a multipart body is not implemented, so AIPerf rejects
`--auth-type sigv4` for them at startup rather than sending unauthenticated
requests. `--aws-region` is required with `--auth-type sigv4`. `--aws-service` is
required too, unless the transport supplies the signing name itself -- the SageMaker
transport does. The `--aws-*` flags are rejected if `--auth-type sigv4` is not set,
since they would otherwise be silently ignored.

## Before You Start

Make sure your AWS credentials are working:

```bash
aws sts get-caller-identity
```

If that prints your account and role info, you're good to go. If not, see [Setting Up Credentials](#setting-up-credentials).

## Quick Start

The key flags are `--auth-type sigv4` and `--aws-region`, plus `--aws-service`
where the transport does not supply the signing name. Add these to any
`aiperf profile` command and AIPerf will sign every request automatically.

### SageMaker with vLLM or LMI

Use the SageMaker transport: `--sagemaker-endpoint-name` derives the URL, the
invocation path, the signing name and the streaming operation, and supports
`--streaming`. See [AWS SageMaker](aws-sagemaker.md).

The plain HTTP transport can also reach a SageMaker endpoint through an explicit
`--endpoint` path:

```bash
aiperf profile \
    --model my-model \
    --url https://runtime.sagemaker.us-east-1.amazonaws.com \
    --endpoint /endpoints/my-endpoint/invocations \
    --endpoint-type chat \
    --auth-type sigv4 \
    --aws-region us-east-1 \
    --aws-service sagemaker \
    --request-count 100
```

This `/invocations` route is non-streaming. To stream, add `--streaming` and
change `--endpoint` to `/endpoints/my-endpoint/invocations-response-stream`;
AIPerf decodes the AWS eventstream response on either transport. Keep the two
in step by hand: `--streaming` against `/invocations` gets one buffered
response, so TTFT equals total latency.

## Figuring Out Your Region and Service Name

The `--aws-region` should match the region in your endpoint URL:

```text
https://runtime.sagemaker.us-west-2.amazonaws.com/...
                    ^^^^^^^^^
                    this is your --aws-region
```

The `--aws-service` is the service's *signing name*, which is not always its
API id: the `sagemaker-runtime` API signs as `sagemaker`. Any legal signing name
is accepted and used verbatim as the credential scope (`sagemaker`, `bedrock`,
`execute-api`, ...); it must contain only lowercase letters, digits, and `-`.
The SageMaker transport supplies `sagemaker` for you, so omit `--aws-service`
there — an authored value other than `sagemaker` is refused, because it would
sign every request in a scope the transport is not calling.

## Setting Up Credentials

If `aws sts get-caller-identity` already works, you can skip this section -- AIPerf will pick up the same credentials automatically.

### Environment Variables (simplest)

Good for quick local testing:

```bash
export AWS_ACCESS_KEY_ID="AKIA..."
export AWS_SECRET_ACCESS_KEY="wJal..."
export AWS_SESSION_TOKEN="FwoG..."  # only if using temporary credentials

aiperf profile \
    --model my-model \
    --sagemaker-endpoint-name my-endpoint \
    --aws-region us-west-2 \
    --endpoint-type chat \
    --request-count 100
```

### Named Profiles (multiple accounts)

If you work with more than one AWS account, you probably already have profiles set up in `~/.aws/credentials`. Point AIPerf at the right one with `--aws-profile`:

```bash
aiperf profile \
    --model my-model \
    --sagemaker-endpoint-name my-endpoint \
    --aws-region us-west-2 \
    --aws-profile staging \
    --endpoint-type chat \
    --request-count 100
```

Without `--aws-profile`, AIPerf uses whichever credentials the AWS CLI would use by default (environment variables first, then `[default]` profile, then IAM roles).

### SSO

If your team uses AWS IAM Identity Center (SSO), log in first, then pass the profile:

```bash
aws sso login --profile my-sso-profile

aiperf profile \
    --model my-model \
    --sagemaker-endpoint-name my-endpoint \
    --aws-region us-west-2 \
    --aws-profile my-sso-profile \
    --endpoint-type chat \
    --request-count 100
```

### Kubernetes (EKS)

On EKS, credentials are typically injected into your pod automatically via IRSA or Pod Identity. You don't need `--aws-profile` -- just make sure your pod's service account has the right IAM role attached.

One thing to watch: if your pod has `AWS_ACCESS_KEY_ID` set as an environment variable (e.g., from a Kubernetes Secret), that takes priority over IRSA/Pod Identity. If you're hitting the wrong account, check for stale env vars.

## Long-Running Benchmarks

AIPerf resolves AWS credentials through the SDK's default chain as requests are
signed, so temporary credentials (from SSO, assumed roles, or IRSA) that the
chain refreshes keep working mid-benchmark. If you're running a long benchmark
with thousands of requests, you don't need to do anything special.

The one exception: if your SSO session itself expires (they typically last 8-12 hours), you'll need to re-run `aws sso login` and restart the benchmark.

## Requests Other Than the Benchmark Itself

A benchmark run makes more than just inference requests, and under the plain
HTTP transport all of them are signed with the same credential chain, region,
and service:

| Request | When it fires | Flags |
|---|---|---|
| Readiness probe (`/v1/models`, then a minimal inference request) | Before the run starts | `--wait-for-model-mode`, `--wait-for-model-timeout`, `--wait-for-model-interval` |
| KV-cache reset hook | Before each run | `--reset-kv-cache`, `--reset-kv-cache-path` |
| Server profiler start/stop hooks | At profiling phase start and end | `--server-profiler`, `--server-profiler-start-path`, `--server-profiler-stop-path` |

Two details matter behind an IAM-protected endpoint:

- **Each attempt is signed fresh.** A SigV4 signature embeds `x-amz-date` and
  AWS rejects it outside a five-minute skew window. Readiness polling and
  control-hook retry backoff both routinely run longer than that, so signing
  once per URL would start failing partway through the wait.
- **`--api-key` is suppressed on these paths when `--auth-type sigv4` is set**,
  exactly as it is on the request path. The signer owns the `Authorization`
  header; a stray `Authorization: Bearer ...` or `x-api-key` would overwrite or
  conflict with it.

Under the SageMaker transport none of these auxiliary requests exist: the
readiness probe and the control hooks target OpenAI control-plane routes that a
SageMaker endpoint does not serve, so AIPerf rejects `--wait-for-model-timeout`,
`--reset-kv-cache`, and the server-profiler hooks at startup.

If the probe were unsigned, an IAM-protected endpoint would answer `403`, and the
readiness rule treats any status below `500` as "the server is up" -- so the run
would start against an endpoint that rejects every request. Signing the probe
closes that gap: when a signer is configured, a `401`/`403` response is
never treated as "ready". Preflight stops there and reports the likely causes.
Most of them -- a wrong region or service, a WAF rule, an unrouted path -- are
not fixed by retrying; the one exception is a just-changed IAM policy or role,
whose grant can take seconds to propagate, so wait for that to settle and
re-run.

A rejection is not proof that the signature is wrong. An IAM policy denial, a
WAF rule, or a path the endpoint does not route all return `401`/`403` on a
perfectly valid signature.

A `400` is fatal too when the response body names an AWS credential error code
(`ExpiredTokenException`, `IncompleteSignature`, ...) in a structured
error-code field — expired session credentials are the common case — while any
other `400` keeps the ordinary "the server is up" acceptance, so a rejected
probe payload is not misreported as a credential failure.

## Examples

### SageMaker with Custom Dataset

```bash
aiperf profile \
    --model my-model \
    --sagemaker-endpoint-name my-endpoint \
    --aws-region us-west-2 \
    --endpoint-type chat \
    --input-file prompts.jsonl \
    --custom-dataset-type single_turn
```

### Plain HTTP Transport Against a SageMaker Endpoint

```bash
aiperf profile \
    --model my-model \
    --url https://runtime.sagemaker.us-west-2.amazonaws.com \
    --endpoint /endpoints/my-endpoint/invocations-response-stream \
    --endpoint-type chat \
    --streaming \
    --auth-type sigv4 \
    --aws-region us-west-2 \
    --aws-service sagemaker \
    --request-count 100
```

## Troubleshooting

### "SignatureDoesNotMatch"

This is the most common error. Check these in order:

1. **Is `--aws-region` correct?** It must match the region in the URL.
2. **Is `--aws-service` correct?** For SageMaker endpoints the signing name is `sagemaker`, not `sagemaker-runtime`.
3. **Is your system clock accurate?** AWS rejects signatures that are more than 5 minutes off. Docker containers and VMs are especially prone to clock drift. Run `date -u` and compare to actual UTC.

### "The security token included in the request is expired"

Your temporary credentials have expired. Re-authenticate:

```bash
# For SSO
aws sso login --profile my-profile
```

### "No AWS credentials found"

AIPerf can't find any credentials. Verify with:

```bash
aws sts get-caller-identity
```

If that also fails, you need to set up credentials -- see [Setting Up Credentials](#setting-up-credentials).

## See Also

- [AWS SageMaker](aws-sagemaker.md) -- the SageMaker transport, which derives
  everything on this page from `--sagemaker-endpoint-name`.
- [SageMaker Data Capture](../../tutorials/sagemaker-data-capture.md) -- replaying captured
  SageMaker traffic.
