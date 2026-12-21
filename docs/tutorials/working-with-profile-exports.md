---
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Working with Profile Export Files
---

# Working with Profile Export Files

This guide demonstrates how to programmatically work with AIPerf benchmark output files using the native Pydantic data models.

## Overview

AIPerf generates multiple output formats after each benchmark run, each optimized for different analysis workflows:

- [**`inputs.json`**](#input-dataset-json) - Complete input dataset with formatted payloads for each request
- [**`profile_export.jsonl`**](#per-request-records-jsonl) - Per-request metric records in JSON Lines format with one record per line
- [**`profile_export_raw.jsonl`**](#raw-request-and-response-records) - Full retained request/response records, written with `--export-level raw`
- [**`profile_export_aiperf.json`**](#aggregated-statistics-json) - Aggregated statistics and user configuration as a single JSON object
- [**`profile_export_aiperf.csv`**](#aggregated-statistics-csv) - Aggregated statistics in CSV format
- **`outputs.json`** - Generated response text per request, with a small set of per-request metrics. Written when `--export-outputs-json` is set, which `--export-level raw` implies. See [`outputs.json` schema](../reference/json-export-schema.md#outputsjson-schema).

## Data Models

AIPerf uses Pydantic models for type-safe parsing and validation of all benchmark output files. These models ensure data integrity and provide IDE autocompletion support.

### Core Models

```python
from aiperf.common.models import (
    MetricRecordInfo,
    MetricRecordMetadata,
    MetricValue,
    ErrorDetails,
    InputsFile,
    SessionPayloads,
)
```

| Model | Description | Source |
|-------|-------------|--------|
| `MetricRecordInfo` | Complete per-request record including metadata, metrics, and error information | [record_models.py](https://github.com/ai-dynamo/aiperf/blob/main/src/aiperf/common/models/record_models.py) |
| `MetricRecordMetadata` | Request metadata: timestamps, IDs, worker identifiers, and phase information | [record_models.py](https://github.com/ai-dynamo/aiperf/blob/main/src/aiperf/common/models/record_models.py) |
| `MetricValue` | Individual metric value with associated unit of measurement | [record_models.py](https://github.com/ai-dynamo/aiperf/blob/main/src/aiperf/common/models/record_models.py) |
| `ErrorDetails` | Error information including HTTP code, error type, and descriptive message | [error_models.py](https://github.com/ai-dynamo/aiperf/blob/main/src/aiperf/common/models/error_models.py) |
| `InputsFile` | Container for all input dataset sessions with formatted payloads for each turn | [dataset_models.py](https://github.com/ai-dynamo/aiperf/blob/main/src/aiperf/common/models/dataset_models.py) |
| `SessionPayloads` | Single conversation session with session ID and list of formatted request payloads | [dataset_models.py](https://github.com/ai-dynamo/aiperf/blob/main/src/aiperf/common/models/dataset_models.py) |

## Output File Formats

### Input Dataset (JSON)

**File:** `artifacts/my-run/inputs.json`

A structured representation of all input datasets converted to the payload format used by the endpoint.

**Structure:**
```json
{
  "data": [
    {
      "session_id": "a5cdb1fe-19a3-4ed0-9e54-ed5ed6dc5578",
      "payloads": [
        { ... }  // formatted payload based on the endpoint type.
      ]
    }
  ]
}
```

**Key fields:**
- `session_id`: Unique identifier for the conversation. This can be used to correlate inputs with results.
- `payloads`: Array of formatted request payloads (one per turn in multi-turn conversations)

### Per-Request Records (JSONL)

**File:** `artifacts/my-run/profile_export.jsonl`

The JSONL output contains one record per line, for each request sent during the benchmark. Each record includes request metadata, computed metrics, and error information if the request failed.

The built-in HTTP client records `metadata.response_body_eof_ns` when it observes
the complete response body, for ordinary profiling and finite replay, including
fully read non-2xx error responses. This is a transport observation in the
corrected controller clock frame; it does not make an unsuccessful request
successful. Finite replay still requires a successful request before releasing
completion dependencies.

Compatibility note: ordinary HTTP runs now populate the existing optional
`metadata.response_body_eof_ns` and raw `response_body_eof_perf_ns` fields too.
Consumers that compare export keys exactly should allow these fields when EOF
is observed. Existing metric definitions are unchanged.

The field is omitted from JSONL when EOF was not observed, including timeouts or cancellations
before EOF, connection failures, and intentionally unread redirect bodies.
An error after EOF was observed does not erase the timestamp. This includes a
final SSE error or an incomplete AWS eventstream frame detected after the HTTP
body was fully consumed. These requests remain failed and do not release finite
replay completion dependencies; unfinished bodies are not drained to obtain EOF.
`metadata.request_end_ns` keeps its existing last-response semantics. At raw
export level, `response_body_eof_perf_ns` can be compared directly with the raw
record's `start_perf_ns` on the same worker. EOF is captured after the body is
consumed, even when an SSE `[DONE]` event arrives earlier.

#### Successful Request Record

```json
{
  "metadata": {
    "session_num": 45,
    "x_request_id": "7609a2e7-aa53-4ab1-98f4-f35ecafefd25",
    "x_correlation_id": "32ee4f33-cfca-4cfc-988f-79b45408b909",
    "conversation_id": "77aa5b0e-b305-423f-88d5-c00da1892599",
    "turn_index": 0,
    "request_start_ns": 1759813207532900363,
    "request_ack_ns": 1759813207650730976,
    "request_end_ns": 1759813207838764604,
    "response_body_eof_ns": 1759813208088764604,
    "worker_id": "worker_359d423a",
    "target_url_index": 0,
    "record_processor_id": "record_processor_1fa47cd7",
    "benchmark_phase": "profiling",
    "was_cancelled": false,
    "cancellation_time_ns": null
  },
  "metrics": {
    "input_sequence_length": {"value": 550, "unit": "tokens"},
    "time_to_first_token": {"value": 255.88656799999998, "unit": "ms"},
    "request_latency": {"value": 297.52522799999997, "unit": "ms"},
    "output_token_count": {"value": 9, "unit": "tokens"},
    "time_to_first_token": {"value": 4.8984369999999995, "unit": "ms"},
    "inter_chunk_latency": {"value": [4.898437, 5.316006, 4.801489, 5.674918, 4.811467, 5.097998, 5.504797, 5.533548], "unit": "ms"},
    "output_sequence_length": {"value": 9, "unit": "tokens"},
    "inter_token_latency": {"value": 5.2048325, "unit": "ms"},
    "output_token_throughput_per_user": {"value": 192.1291415237666, "unit": "tokens/sec/user"}
  },
  "error": null
}
```

**Metadata Fields:**
- `session_num`: Sequential request number across the entire benchmark (0-indexed).
  - For single-turn conversations, this will be the request index across all requests in the benchmark.
  - For multi-turn conversations, this will be the index of the user session across all sessions in the benchmark.
- `x_request_id`: Unique identifier for this specific request. This is sent to the endpoint as the X-Request-ID header.
- `x_correlation_id`: Unique identifier for the user session. This is the same for all requests in the same user session for multi-turn conversations. This is sent to the endpoint as the X-Correlation-ID header.
- `conversation_id`: ID of the input dataset conversation. This can be used to correlate inputs with results.
- `turn_index`: Position within a multi-turn conversation (0-indexed), or 0 for single-turn conversations.
- `request_start_ns`: Epoch time in nanoseconds when request was initiated by AIPerf.
- `request_ack_ns`: Epoch time in nanoseconds when server acknowledged the request. This is only applicable to streaming requests.
- `request_end_ns`: Epoch time in nanoseconds when the last response was received from the endpoint.
- `response_body_eof_ns`: Optional epoch time in nanoseconds when the built-in HTTP client observed the complete response body, corrected into the controller clock frame. Omitted when EOF was not observed; its presence does not imply success.
- `worker_id`: ID of the AIPerf worker that executed the request against the endpoint.
- `target_url_index`: Zero-based index into the configured URL list (`--url`), after default and wrap-around resolution. A single URL has index `0`. This identifies the selected target for both successful and failed inference attempts; it is `null` or absent when no target is known (including older exports). It does not identify individual backends behind a load balancer or proxy. No URL or credentials are included in the field. Group records by this index to compare per-target latency and error rates independently of AIPerf worker IDs.
- `record_processor_id`: ID of the AIPerf record processor that processed the results from the server.
- `benchmark_phase`: Phase of the benchmark. Currently only `profiling` is supported.
- `was_cancelled`: Whether the request was cancelled during execution (such as when `--request-cancellation-rate` is enabled).
- `cancellation_time_ns`: Epoch time in nanoseconds when the request was cancelled (if applicable).

**Metrics:**
See the [Complete Metrics Reference](../metrics-reference.md) page for a list of all metrics and their descriptions. Will always be null for failed requests.

#### Failed Request Record

```json
{
  "metadata": {
    "session_num": 80,
    "x_request_id": "c35e4b1b-6775-4750-b875-94cd68e5ec15",
    "x_correlation_id": "77ecf78d-b848-4efc-9579-cd695c6e89c4",
    "conversation_id": "9526b41d-5dbc-41a5-a353-99ae06a53bc5",
    "turn_index": 0,
    "request_start_ns": 1759879161119147826,
    "request_ack_ns": null,
    "request_end_ns": 1759879161119772754,
    "worker_id": "worker_6006099d",
    "record_processor_id": "record_processor_fdeeec8f",
    "benchmark_phase": "profiling",
    "was_cancelled": true,
    "cancellation_time_ns": 1759879161119772754
  },
  "metrics": {
    "error_isl": {"value": 550, "unit": "tokens"}
  },
  "error": {
    "code": 499,
    "type": "RequestCancellationError",
    "message": "Request was cancelled after 0.000 seconds"
  }
}
```

**Error Fields:**
- `code`: HTTP status code or custom error code
- `type`: Classification of the error (e.g., timeout, cancellation, server error). Typically the python exception class name.
- `message`: Human-readable error description


### Aggregated Statistics (JSON)

**File:** `artifacts/my-run/profile_export_aiperf.json`

A single JSON object containing statistical summaries (min, max, mean, percentiles) for all metrics across the entire benchmark run, as well as the user configuration used for the benchmark.

### Aggregated Statistics (CSV)

**File:** `artifacts/my-run/profile_export_aiperf.csv`

Contains the same aggregated statistics as the JSON format, but in a spreadsheet-friendly structure with one metric per row.

## Working with Output Data

AIPerf output files can be parsed using the native Pydantic models for type-safe data handling and analysis.

### Synchronous Loading
```python
from pathlib import Path
from aiperf.common.models import MetricRecordInfo

def load_records(file_path: Path) -> list[MetricRecordInfo]:
    """Load artifacts/my-run/profile_export.jsonl file into structured Pydantic models in sync mode."""
    records = []
    with open(file_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record = MetricRecordInfo.model_validate_json(line)
                records.append(record)
    return records
```

### Asynchronous Loading

For large benchmark runs with thousands of requests, use async file I/O for better performance:

```python
from pathlib import Path
import aiofiles
from aiperf.common.models import MetricRecordInfo

async def process_streaming_records_async(file_path: Path) -> None:
    """Load artifacts/my-run/profile_export.jsonl file into structured Pydantic models in async mode and process the streaming records."""
    async with aiofiles.open(file_path, encoding="utf-8") as f:
        async for line in f:
            if line.strip():
                record = MetricRecordInfo.model_validate_json(line)
                # ... Process the streaming records here ...
```

### Raw Request and Response Records

Use `--export-level raw` to write `profile_export_raw.jsonl`. Binary responses store
`raw_bytes` as a padded URL-safe base64 string in JSON. For example, a response
containing the bytes `b"\xff\xfe"` appears as:

```json
{"perf_ns":123,"raw_bytes":"__4=","content_type":"image/png"}
```

All binary bodies use this encoding, including bodies that happen to be valid
UTF-8. Empty bytes serialize as `""`. The in-memory `BinaryResponse.raw_bytes`
and `get_raw()` values remain bytes. Updated `RawRecordInfo` readers decode the
base64 string automatically:

```python
from pathlib import Path
from aiperf.common.models import BinaryResponse
from aiperf.common.models.record_models import RawRecordInfo

with Path("artifacts/my-run/profile_export_raw.jsonl").open(encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        record = RawRecordInfo.model_validate_json(line)
        for response in record.responses:
            if isinstance(response, BinaryResponse):
                body = response.raw_bytes
```

If you read JSON dictionaries directly, decode binary response fields explicitly:

```python
import base64
import orjson

record = orjson.loads(line)
for response in record["responses"]:
    if "raw_bytes" in response:
        body = base64.urlsafe_b64decode(response["raw_bytes"])
```

Legacy binary-response exports produced before this encoding change used UTF-8
text for serializable `raw_bytes` values. Choose a legacy migration using the
producer's version; do not infer the encoding from the string. For example,
`"abcd"` can be either legacy text or base64 for different bytes. Updated model
readers interpret strings as base64 and cannot automatically recover untagged
legacy text. Use matching application versions for workers and record processors.

#### Response-body timing

For a streaming response, the last recorded event and body EOF can happen at
different times. The successful record above has a 250 ms gap between
`request_end_ns` and `response_body_eof_ns`. This can happen when the server
sends `[DONE]` and keeps the HTTP body open before closing it.

For non-streaming text responses, EOF is recorded after the body is read and
before text decoding and the recorded response timestamp. Therefore,
`response_body_eof_ns` can precede `request_end_ns`. Their difference can be
slightly negative and must not be interpreted as a nonnegative tail duration
across all response types. To measure elapsed time from request start to body
EOF, subtract `request_start_ns` from `response_body_eof_ns`.

These examples show elapsed time from HTTP start for readability; the exported
fields contain timestamps in **nanoseconds**, not elapsed milliseconds:

| Request outcome | Last recorded response | Observed body EOF | Export and finite replay behavior |
|---|---|---|---|
| Successful stream with a delayed body close | 500 ms | 750 ms | EOF is present. Completion dependencies wait until 750 ms. |
| Successful non-streaming text response | 500.013 ms | 500 ms | EOF is present before text decoding and the recorded response timestamp. The -0.013 ms difference is valid. |
| HTTP 500 with its error body fully read | Depends on the error path | 750 ms | EOF is present and the error is retained. Finite replay fails; the timestamp does not release completion dependencies. |
| SSE error or incomplete AWS frame detected after HTTP body completion | May contain partial responses | 750 ms | EOF is present and the parsing error is retained. Finite replay fails without releasing completion dependencies. |
| Timeout before the body finishes | May contain partial responses | Not observed | The EOF field is omitted. Finite replay fails. |

The raw and processed exports express the same EOF observation in different
clock frames:

| Field | Clock frame | Comparison |
|---|---|---|
| Processed `metadata.response_body_eof_ns` | Controller-corrected epoch time | Subtract `metadata.request_start_ns` to measure time from request start to EOF. |
| Raw `response_body_eof_perf_ns` | Worker monotonic performance clock | Subtract that raw record's `start_perf_ns` to measure time from request start to EOF. |

Divide a nanosecond difference by `1_000_000` to get milliseconds. Do not subtract
a raw performance timestamp from an epoch timestamp, or compare raw performance
timestamps across Kubernetes workers.

EOF is a client-side transport observation. It does not identify the engine's
final-token time or replace the existing `request_end_ns` field.
[Full Decode Duration](../metrics-reference.md#full-decode-duration) has its own
content and request-completion requirements; it is not defined as EOF minus
request start.

### Records from failed runs

A failed run can leave useful per-request records even when final exports are
unavailable. In particular, when all requests fail, AIPerf exits nonzero and
skips final result export because there are no successful responses to summarize.

- Check the run logs for the first request, replay, or worker error.
- Inspect `profile_export.jsonl` for records flushed before shutdown.
- With `--export-level raw`, inspect `raw_records/raw_records_*.jsonl` if the
  combined `profile_export_raw.jsonl` was not produced. These are per-processor
  fragments written during the run.

A failure before request processing may leave no per-request records. Partial
files describe only the work that reached the writer; they do not prove that
every root or descendant completed.

### Working with Input Datasets

Load and analyze the `inputs.json` file to understand what data was sent during the benchmark:

```python
from pathlib import Path
from aiperf.common.models import InputsFile

def load_inputs_file(file_path: Path) -> InputsFile:
    """Load inputs.json file into structured Pydantic model."""
    with open(file_path, encoding="utf-8") as f:
        return InputsFile.model_validate_json(f.read())

inputs = load_inputs_file(Path("artifacts/my-run/inputs.json"))
```

### Correlating Inputs with Results

Combine `artifacts/my-run/inputs.json` with `artifacts/my-run/profile_export.jsonl` for deeper analysis:

```python
from pathlib import Path
from aiperf.common.models import InputsFile, MetricRecordInfo

def correlate_inputs_and_results(inputs_path: Path, results_path: Path):
    """Correlate input prompts with performance metrics."""
    # Load inputs
    with open(inputs_path, encoding="utf-8") as f:
        inputs = InputsFile.model_validate_json(f.read())

    # Create session lookup
    session_inputs = {session.session_id: session for session in inputs.data}

    # Process results and correlate
    with open(results_path, encoding="utf-8") as f:
        for line in f:
          if not line.strip():
            continue

          record = MetricRecordInfo.model_validate_json(line)

          # Find corresponding input
          conv_id = record.metadata.conversation_id
          if conv_id not in session_inputs:
              raise ValueError(f"Conversation ID {conv_id} not found in inputs")

          session = session_inputs[conv_id]
          turn_idx = record.metadata.turn_index

          if turn_idx >= len(session.payloads):
              raise ValueError(f"Turn index {turn_idx} is out of range for session {conv_id}")

          # Assign the raw request payload to the record, and print it out
          # You can do this because AIPerf models allow extra fields to be added to the model.
          payload = session.payloads[turn_idx]
          record.payload = payload
          print(record.model_dump_json(indent=2))

correlate_inputs_and_results(
    Path("artifacts/my-run/inputs.json"),
    Path("artifacts/my-run/profile_export.jsonl")
)
```

## Related Documentation

- [HTTP Trace Metrics Guide](./http-trace-metrics.md) - Detailed HTTP request lifecycle timing (DNS, TCP/TLS, TTFB) with k6 and HAR conventions
- [Source: record_models.py](https://github.com/ai-dynamo/aiperf/blob/main/src/aiperf/common/models/record_models.py) - `MetricRecordInfo`, `MetricRecordMetadata`, and `MetricValue` model definitions
- [Source: dataset_models.py](https://github.com/ai-dynamo/aiperf/blob/main/src/aiperf/common/models/dataset_models.py) - `InputsFile` and `SessionPayloads` model definitions
