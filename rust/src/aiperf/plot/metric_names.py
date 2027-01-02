# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Metric display name resolution for plotting.

This module provides artifact-facing display names for standard metrics, GPU
telemetry metrics, and derived metrics.
"""

from collections.abc import Mapping

from aiperf.plot.telemetry_constants import (
    GPU_TELEMETRY_METRICS_CONFIG,
    NVIDIA_TELEMETRY_FIELD_ALIASES,
)

# The registry-derived metric names below are FROZEN from the pinned Python
# oracle's MetricRegistry content at ai-dynamo/aiperf@62510dc2b2 (the
# dependency-slimmed fork deliberately does not import the registry). The
# retained lists ARE the oracle's computed lists (134 aggregated / 72 request,
# deduplicated; 141 registry-derived display names plus the one entry from
# oracle commit e1daadd10faa, giving 142 names / 176 total with GPU, alias, and
# derived entries; the 134/72 lists are unchanged).

_REGISTRY_METRIC_NAMES: dict[str, str] = {
    "audio_duration": "Audio Duration",
    "request_latency": "Request Latency",
    "max_response_timestamp": "Maximum Response Timestamp",
    "min_request_timestamp": "Minimum Request Timestamp",
    "benchmark_duration": "Benchmark Duration",
    "error_request_count": "Error Request Count",
    "request_count": "Request Count",
    "completed_request_count": "Completed Requests (Success + Error)",
    "context_overflow_count": "Context Overflow Count",
    "credit_drop_latency": "Credit Drop Latency",
    "time_to_first_token": "Time to First Token",
    "decode_duration": "Decode Duration",
    "output_sequence_length": "Output Sequence Length",
    "total_osl": "Total Output Sequence Length",
    "e2e_normalized_interactivity_p90": "E2E Normalized Interactivity p90",
    "e2e_normalized_interactivity_p75": "E2E Normalized Interactivity p75",
    "e2e_output_token_throughput": "E2E Output Token Throughput",
    "good_request_count": "Good Request Count",
    "good_request_fraction": "GoodRequestFraction",
    "goodput": "Goodput",
    "http_req_blocked": "HTTP Blocked",
    "http_req_connection_reused": "HTTP Connection Reused",
    "http_req_connecting": "HTTP Connecting",
    "http_req_dns_lookup": "HTTP DNS Lookup",
    "http_req_sending": "HTTP Sending",
    "http_req_waiting": "HTTP Waiting (TTFB)",
    "http_req_receiving": "HTTP Receiving",
    "http_req_duration": "HTTP Duration (excl. conn)",
    "http_req_data_sent": "HTTP Data Sent",
    "http_req_data_received": "HTTP Data Received",
    "http_req_chunks_sent": "HTTP Chunks Sent",
    "http_req_chunks_received": "HTTP Chunks Received",
    "http_req_connection_overhead": "HTTP Connection Overhead",
    "http_req_total": "HTTP Total Time",
    "num_images": "Number of Images",
    "image_throughput": "Image Throughput",
    "image_latency": "Image Latency",
    "input_sequence_length": "Input Sequence Length",
    "total_isl": "Total Input Sequence Length",
    "error_isl": "Error Input Sequence Length",
    "total_error_isl": "Total Error Input Sequence Length",
    "input_token_throughput": "Input Token Throughput",
    "inter_chunk_latency": "Inter Chunk Latency",
    "inter_token_latency": "Inter Token Latency",
    "time_to_first_output_token": "Time to First Output Token",
    "network_adjusted_request_latency": "Network-Adjusted Request Latency",
    "network_adjusted_time_to_first_token": "Network-Adjusted Time to First Token",
    "network_adjusted_time_to_first_output_token": "Network-Adjusted Time to First Output Token",
    "network_rtt": "Network RTT",
    "requested_osl": "Requested OSL",
    "osl_mismatch_diff_pct": "OSL Mismatch Diff %",
    "osl_mismatch_count": "OSL Mismatch Count",
    "output_token_count": "Output Token Count",
    "total_output_tokens": "Total Output Tokens",
    "output_token_throughput": "Output Token Throughput",
    "output_token_throughput_per_user": "Output Token Throughput Per User",
    "nvidia_energy_delay_product": "Energy Delay Product",
    "nvidia_performance_per_watt": "Performance per Watt",
    "nvidia_output_tps_per_watt": "Output Tokens per Second per Watt",
    "nvidia_goodput_per_watt": "Goodput per Watt",
    "nvidia_average_gpu_power": "Average GPU Power",
    "nvidia_total_gpu_energy": "Total GPU Energy",
    "nvidia_total_gpu_power": "Total GPU Power",
    "nvidia_energy_per_total_token": "Energy per Total Token",
    "nvidia_energy_per_output_token": "Energy per Output Token",
    "nvidia_energy_per_request": "Energy per Request",
    "nvidia_output_tokens_per_joule": "Output Tokens per Joule",
    "nvidia_energy_per_user": "Energy per User",
    "amd_energy_delay_product": "Energy Delay Product",
    "amd_performance_per_watt": "Performance per Watt",
    "amd_output_tps_per_watt": "Output Tokens per Second per Watt",
    "amd_goodput_per_watt": "Goodput per Watt",
    "amd_average_gpu_power": "Average GPU Power",
    "amd_total_gpu_energy": "Total GPU Energy",
    "amd_total_gpu_power": "Total GPU Power",
    "amd_energy_per_total_token": "Energy per Total Token",
    "amd_energy_per_output_token": "Energy per Output Token",
    "amd_energy_per_request": "Energy per Request",
    "amd_output_tokens_per_joule": "Output Tokens per Joule",
    "amd_energy_per_user": "Energy per User",
    "prefill_throughput_per_user": "Prefill Throughput Per User",
    "reasoning_token_count": "Reasoning Token Count",
    "total_reasoning_tokens": "Total Reasoning Tokens",
    "replay_send_schedule_offset": "Replay Send Schedule Offset",
    "replay_sched_lag_p50": "Replay Schedule Lag p50",
    "replay_sched_lag_p90": "Replay Schedule Lag p90",
    "replay_sched_lag_p99": "Replay Schedule Lag p99",
    "replay_sched_degraded": "Replay Schedule Degraded",
    "request_error_rate": "Request Error Rate",
    "request_throughput": "Request Throughput",
    "rtfx": "Inverse Real-Time Factor (RTFx)",
    "spec_decode_acceptance_length": "Acceptance Length",
    "spec_decode_draft_acceptance_rate": "Draft Acceptance Rate",
    "spec_decode_accepted_per_verified": "Accepted per Verified",
    "spec_decode_steps": "Spec Decode Steps",
    # This entry alone comes from ai-dynamo/aiperf@e1daadd10faa, not the
    # pinned registry revision above.
    "spec_decode_zero_step_requests": "Zero-Step Requests",
    "spec_decode_accepted_draft_tokens": "Accepted Draft Tokens",
    "spec_decode_draft_tokens": "Draft Tokens",
    "total_spec_decode_steps": "Total Spec Decode Steps",
    "total_accepted_draft_tokens": "Total Accepted Draft Tokens",
    "total_draft_tokens": "Total Draft Tokens",
    "spec_decode_token_weighted_acceptance_length": "Token-Weighted Acceptance Length",
    "spec_decode_overall_draft_acceptance_rate": "Overall Draft Acceptance Rate",
    "stream_setup_latency": "Stream Setup Latency",
    "stream_prefill_latency": "Stream Prefill Latency",
    "thinking_efficiency": "Thinking Efficiency",
    "overall_thinking_efficiency": "Overall Thinking Efficiency",
    "total_token_throughput": "Total Token Throughput",
    "time_to_second_token": "Time to Second Token",
    "usage_prompt_cache_read_tokens": "Usage Prompt Cache Read Tokens",
    "usage_prompt_cache_write_tokens": "Usage Prompt Cache Write Tokens",
    "usage_prompt_cache_miss_tokens": "Usage Prompt Cache Miss Tokens",
    "usage_prompt_tokens": "Usage Prompt Tokens",
    "usage_completion_tokens": "Usage Completion Tokens",
    "usage_total_tokens": "Usage Total Tokens",
    "usage_reasoning_tokens": "Usage Reasoning Tokens",
    "usage_prompt_audio_tokens": "Usage Prompt Audio Tokens",
    "usage_completion_audio_tokens": "Usage Completion Audio Tokens",
    "usage_accepted_prediction_tokens": "Usage Accepted Prediction Tokens",
    "usage_rejected_prediction_tokens": "Usage Rejected Prediction Tokens",
    "usage_prompt_tokens_diff_pct": "Usage Prompt Diff %",
    "usage_completion_tokens_diff_pct": "Usage Completion Diff %",
    "usage_reasoning_tokens_diff_pct": "Usage Reasoning Diff %",
    "usage_discrepancy_count": "Usage Discrepancy Count",
    "usage_tool_use_prompt_tokens": "Usage Tool Use Prompt Tokens",
    "usage_prompt_audio_seconds": "Usage Prompt Audio Seconds",
    "total_usage_prompt_tokens": "Total Usage Prompt Tokens",
    "total_usage_completion_tokens": "Total Usage Completion Tokens",
    "total_usage_total_tokens": "Total Usage Total Tokens",
    "total_usage_reasoning_tokens": "Total Usage Reasoning Tokens",
    "total_usage_prompt_cache_read_tokens": "Total Usage Prompt Cache Read Tokens",
    "total_usage_prompt_cache_write_tokens": "Total Usage Prompt Cache Write Tokens",
    "total_usage_prompt_audio_tokens": "Total Usage Prompt Audio Tokens",
    "total_usage_completion_audio_tokens": "Total Usage Completion Audio Tokens",
    "total_usage_accepted_prediction_tokens": "Total Usage Accepted Prediction Tokens",
    "total_usage_rejected_prediction_tokens": "Total Usage Rejected Prediction Tokens",
    "total_usage_prompt_cache_miss_tokens": "Total Usage Prompt Cache Miss Tokens",
    "total_usage_tool_use_prompt_tokens": "Total Usage Tool Use Prompt Tokens",
    "total_usage_prompt_audio_seconds": "Total Usage Prompt Audio Seconds",
    "overall_usage_prompt_cache_read_pct": "Overall Usage Prompt Cache Read %",
    "video_inference_time": "Video Inference Time",
    "video_peak_memory": "Video Peak Memory",
}

_AGGREGATED_METRICS: list[str] = [
    "audio_duration",
    "request_latency",
    "benchmark_duration",
    "completed_request_count",
    "credit_drop_latency",
    "time_to_first_token",
    "decode_duration",
    "output_sequence_length",
    "total_osl",
    "e2e_normalized_interactivity_p90",
    "e2e_normalized_interactivity_p75",
    "e2e_output_token_throughput",
    "good_request_fraction",
    "goodput",
    "http_req_blocked",
    "http_req_connection_reused",
    "http_req_connecting",
    "http_req_dns_lookup",
    "http_req_sending",
    "http_req_waiting",
    "http_req_receiving",
    "http_req_duration",
    "http_req_data_sent",
    "http_req_data_received",
    "http_req_chunks_sent",
    "http_req_chunks_received",
    "http_req_connection_overhead",
    "http_req_total",
    "num_images",
    "image_throughput",
    "image_latency",
    "input_sequence_length",
    "total_isl",
    "error_isl",
    "total_error_isl",
    "input_token_throughput",
    "inter_chunk_latency",
    "inter_token_latency",
    "time_to_first_output_token",
    "network_adjusted_request_latency",
    "network_adjusted_time_to_first_token",
    "network_adjusted_time_to_first_output_token",
    "network_rtt",
    "requested_osl",
    "osl_mismatch_diff_pct",
    "output_token_count",
    "total_output_tokens",
    "output_token_throughput",
    "output_token_throughput_per_user",
    "nvidia_energy_delay_product",
    "nvidia_performance_per_watt",
    "nvidia_output_tps_per_watt",
    "nvidia_goodput_per_watt",
    "nvidia_average_gpu_power",
    "nvidia_total_gpu_energy",
    "nvidia_total_gpu_power",
    "nvidia_energy_per_total_token",
    "nvidia_energy_per_output_token",
    "nvidia_energy_per_request",
    "nvidia_output_tokens_per_joule",
    "nvidia_energy_per_user",
    "amd_energy_delay_product",
    "amd_performance_per_watt",
    "amd_output_tps_per_watt",
    "amd_goodput_per_watt",
    "amd_average_gpu_power",
    "amd_total_gpu_energy",
    "amd_total_gpu_power",
    "amd_energy_per_total_token",
    "amd_energy_per_output_token",
    "amd_energy_per_request",
    "amd_output_tokens_per_joule",
    "amd_energy_per_user",
    "prefill_throughput_per_user",
    "reasoning_token_count",
    "total_reasoning_tokens",
    "replay_send_schedule_offset",
    "replay_sched_lag_p50",
    "replay_sched_lag_p90",
    "replay_sched_lag_p99",
    "replay_sched_degraded",
    "request_error_rate",
    "request_throughput",
    "rtfx",
    "spec_decode_acceptance_length",
    "spec_decode_draft_acceptance_rate",
    "spec_decode_accepted_per_verified",
    "spec_decode_steps",
    "spec_decode_accepted_draft_tokens",
    "spec_decode_draft_tokens",
    "total_spec_decode_steps",
    "total_accepted_draft_tokens",
    "total_draft_tokens",
    "spec_decode_token_weighted_acceptance_length",
    "spec_decode_overall_draft_acceptance_rate",
    "stream_setup_latency",
    "stream_prefill_latency",
    "thinking_efficiency",
    "overall_thinking_efficiency",
    "total_token_throughput",
    "time_to_second_token",
    "usage_prompt_cache_read_tokens",
    "usage_prompt_cache_write_tokens",
    "usage_prompt_cache_miss_tokens",
    "usage_prompt_tokens",
    "usage_completion_tokens",
    "usage_total_tokens",
    "usage_reasoning_tokens",
    "usage_prompt_audio_tokens",
    "usage_completion_audio_tokens",
    "usage_accepted_prediction_tokens",
    "usage_rejected_prediction_tokens",
    "usage_prompt_tokens_diff_pct",
    "usage_completion_tokens_diff_pct",
    "usage_reasoning_tokens_diff_pct",
    "usage_tool_use_prompt_tokens",
    "usage_prompt_audio_seconds",
    "total_usage_prompt_tokens",
    "total_usage_completion_tokens",
    "total_usage_total_tokens",
    "total_usage_reasoning_tokens",
    "total_usage_prompt_cache_read_tokens",
    "total_usage_prompt_cache_write_tokens",
    "total_usage_prompt_audio_tokens",
    "total_usage_completion_audio_tokens",
    "total_usage_accepted_prediction_tokens",
    "total_usage_rejected_prediction_tokens",
    "total_usage_prompt_cache_miss_tokens",
    "total_usage_tool_use_prompt_tokens",
    "total_usage_prompt_audio_seconds",
    "overall_usage_prompt_cache_read_pct",
    "video_inference_time",
    "video_peak_memory",
    "output_token_throughput_per_gpu",
]

_REQUEST_METRICS: list[str] = [
    "audio_duration",
    "request_latency",
    "credit_drop_latency",
    "time_to_first_token",
    "decode_duration",
    "output_sequence_length",
    "e2e_output_token_throughput",
    "http_req_blocked",
    "http_req_connection_reused",
    "http_req_connecting",
    "http_req_dns_lookup",
    "http_req_sending",
    "http_req_waiting",
    "http_req_receiving",
    "http_req_duration",
    "http_req_data_sent",
    "http_req_data_received",
    "http_req_chunks_sent",
    "http_req_chunks_received",
    "http_req_connection_overhead",
    "http_req_total",
    "num_images",
    "image_throughput",
    "image_latency",
    "input_sequence_length",
    "error_isl",
    "inter_chunk_latency",
    "inter_token_latency",
    "time_to_first_output_token",
    "requested_osl",
    "osl_mismatch_diff_pct",
    "output_token_count",
    "output_token_throughput_per_user",
    "prefill_throughput_per_user",
    "reasoning_token_count",
    "replay_send_schedule_offset",
    "rtfx",
    "spec_decode_acceptance_length",
    "spec_decode_draft_acceptance_rate",
    "spec_decode_accepted_per_verified",
    "spec_decode_steps",
    "spec_decode_accepted_draft_tokens",
    "spec_decode_draft_tokens",
    "stream_setup_latency",
    "stream_prefill_latency",
    "thinking_efficiency",
    "time_to_second_token",
    "usage_prompt_cache_read_tokens",
    "usage_prompt_cache_write_tokens",
    "usage_prompt_cache_miss_tokens",
    "usage_prompt_tokens",
    "usage_completion_tokens",
    "usage_total_tokens",
    "usage_reasoning_tokens",
    "usage_prompt_audio_tokens",
    "usage_completion_audio_tokens",
    "usage_accepted_prediction_tokens",
    "usage_rejected_prediction_tokens",
    "usage_prompt_tokens_diff_pct",
    "usage_completion_tokens_diff_pct",
    "usage_reasoning_tokens_diff_pct",
    "usage_tool_use_prompt_tokens",
    "usage_prompt_audio_seconds",
    "video_inference_time",
    "video_peak_memory",
    "request_number",
    "timestamp",
    "timestamp_s",
    "request_start_ns",
    "request_end_ns",
    "throughput_tokens_per_sec",
    "active_requests",
]

_GPU_DISPLAY_NAMES: dict[str, str] = {
    field_name: display_name
    for display_name, field_name, _ in GPU_TELEMETRY_METRICS_CONFIG
}

# Pre-compute all metric display names at module load time
_ALL_METRIC_NAMES: dict[str, str] = {
    # Standard artifact-facing metric display names, followed by GPU
    # telemetry metrics
    **_REGISTRY_METRIC_NAMES,
    **_GPU_DISPLAY_NAMES,
    **{
        legacy_name: _GPU_DISPLAY_NAMES[nvidia_name]
        for legacy_name, nvidia_name in NVIDIA_TELEMETRY_FIELD_ALIASES.items()
        if nvidia_name in _GPU_DISPLAY_NAMES
    },
    # Derived metrics calculated during data processing
    "output_token_throughput_per_gpu": "Output Token Throughput Per GPU",  # nosec
}

# The aggregated/request lists above ARE the oracle's registry-derived
# lists verbatim (the derived per-GPU metric is included once, as in the
# oracle); they are pre-computed at module load time.

_TIMESLICE_METRICS: list[str] = [
    "Timeslice",
    "Time to First Token",
    "Inter Token Latency",
    "Request Throughput",
    "Request Latency",
]

_GPU_METRICS: list[str] = [
    field_name for _, field_name, _ in GPU_TELEMETRY_METRICS_CONFIG
]

_GPU_METRIC_UNITS: dict[str, str] = {
    field_name: unit_enum.info.tag if hasattr(unit_enum, "info") else str(unit_enum)
    for _, field_name, unit_enum in GPU_TELEMETRY_METRICS_CONFIG
}
_GPU_METRIC_UNITS.update(
    {
        legacy_name: _GPU_METRIC_UNITS[nvidia_name]
        for legacy_name, nvidia_name in NVIDIA_TELEMETRY_FIELD_ALIASES.items()
        if nvidia_name in _GPU_METRIC_UNITS
    }
)


def get_all_metric_display_names() -> Mapping[str, str]:
    """
    Get display names for all metrics (standard + GPU telemetry + derived).

    Returns:
        Dictionary mapping metric tag/field to display name

    Examples:
        >>> names = get_all_metric_display_names()
        >>> names["time_to_first_token"]
        'Time to First Token'
        >>> names["nvidia_power_usage"]
        'NVIDIA GPU Power Usage'
        >>> names["output_token_throughput_per_gpu"]
        'Output Token Throughput Per GPU'
    """
    return dict(_ALL_METRIC_NAMES)


def get_metric_display_name(metric_tag: str) -> str:
    """
    Get display name for a metric tag with fallback to title-cased tag.

    Args:
        metric_tag: The metric identifier (e.g., "time_to_first_token")

    Returns:
        Human-readable display name

    Examples:
        >>> get_metric_display_name("time_to_first_token")
        'Time to First Token'
        >>> get_metric_display_name("unknown_metric")
        'Unknown Metric'
    """
    return _ALL_METRIC_NAMES.get(metric_tag, metric_tag.replace("_", " ").title())


def get_aggregated_metrics() -> list[str]:
    """
    Get metrics available in aggregated statistics (RECORD + DERIVED types).

    These are metrics that have aggregated statistics like avg, min, max, std, and
    percentiles computed across all requests.

    Returns:
        List of metric tags available in aggregated data

    Examples:
        >>> metrics = get_aggregated_metrics()
        >>> 'request_latency' in metrics
        True
        >>> 'time_to_first_token' in metrics
        True
    """
    return _AGGREGATED_METRICS


def get_request_metrics() -> list[str]:
    """
    Get metrics available in per-request data (RECORD type + computed columns).

    These are metrics available in the requests DataFrame, including both metrics
    from native artifacts and computed columns added during data preparation.

    Returns:
        List of metric/column names available in requests data

    Examples:
        >>> metrics = get_request_metrics()
        >>> 'request_number' in metrics
        True
        >>> 'timestamp' in metrics
        True
        >>> 'request_latency' in metrics
        True
    """
    return _REQUEST_METRICS


def get_timeslice_metrics() -> list[str]:
    """
    Get display names of metrics available in timeslice data.

    These are the human-readable column names used in the timeslice CSV exports.

    Returns:
        List of display names for timeslice metrics

    Examples:
        >>> metrics = get_timeslice_metrics()
        >>> 'Timeslice' in metrics
        True
        >>> 'Time to First Token' in metrics
        True
    """
    return _TIMESLICE_METRICS


def get_gpu_metrics() -> list[str]:
    """
    Get field names of metrics available in GPU telemetry data.

    These are the field names used in GPU telemetry DataFrames.

    Returns:
        List of GPU telemetry metric field names

    Examples:
        >>> metrics = get_gpu_metrics()
        >>> 'nvidia_gpu_utilization' in metrics
        True
        >>> 'nvidia_memory_used' in metrics
        True
    """
    return _GPU_METRICS


def get_gpu_metric_unit(metric_name: str) -> str | None:
    """
    Get the unit string for a GPU telemetry metric.

    Args:
        metric_name: The GPU metric field name (e.g., "nvidia_gpu_utilization")

    Returns:
        Unit string (e.g., "%", "W", "°C") or None if not a GPU metric

    Examples:
        >>> get_gpu_metric_unit("nvidia_gpu_utilization")
        '%'
        >>> get_gpu_metric_unit("nvidia_power_usage")
        'W'
        >>> get_gpu_metric_unit("unknown_metric")
        None
    """
    return _GPU_METRIC_UNITS.get(metric_name)


def get_metric_display_name_with_unit(metric_name: str) -> str:
    """
    Get display name for a metric with unit suffix if available.

    Args:
        metric_name: The metric identifier (e.g., "nvidia_gpu_utilization")

    Returns:
        Human-readable display name with unit (e.g., "NVIDIA GPU Utilization (%)")

    Examples:
        >>> get_metric_display_name_with_unit("nvidia_gpu_utilization")
        'NVIDIA GPU Utilization (%)'
        >>> get_metric_display_name_with_unit("nvidia_memory_utilization")
        'NVIDIA Memory Utilization (%)'
        >>> get_metric_display_name_with_unit("request_latency")
        'Request Latency'
    """
    display_name = get_metric_display_name(metric_name)
    unit = get_gpu_metric_unit(metric_name)
    # Heuristic: metrics with "utilization" in the name are percentages
    if not unit and "utilization" in metric_name.lower():
        unit = "%"
    if unit:
        return f"{display_name} ({unit})"
    return display_name


def _format_server_metric_name(metric_name: str) -> str:
    """
    Format server metric name for display with pretty prefix.

    Preserves and prettifies the server/namespace prefix (vLLM, SGLang, Dynamo, etc.)
    to help identify metric source when plotting multiple servers together.
    Strips unit suffixes and converts to title case.

    Args:
        metric_name: Raw metric name (e.g., "vllm:kv_cache_usage_perc")

    Returns:
        Formatted display name (e.g., "vLLM: KV Cache Usage")

    Examples:
        >>> _format_server_metric_name("vllm:kv_cache_usage_perc")
        'vLLM: KV Cache Usage'
        >>> _format_server_metric_name("sglang:time_to_first_token_seconds")
        'SGLang: Time to First Token'
        >>> _format_server_metric_name("nv_inference_request_duration_us")
        'Triton: Inference Request Duration'
        >>> _format_server_metric_name("nv_gpu_utilization")
        'Triton GPU: Utilization'
        >>> _format_server_metric_name("dynamo_frontend_requests_total")
        'Dynamo: Frontend Requests'
        >>> _format_server_metric_name("dynamo_component_requests{component='prefill'}")
        'Dynamo: Component Requests'
        >>> _format_server_metric_name("http_requests_total")
        'HTTP: Requests'
    """
    # Map of prefixes to pretty names (order matters - most specific first!)
    prefix_map = {
        # Inference servers (namespace convention)
        "vllm:": "vLLM: ",
        "sglang:": "SGLang: ",
        "trtllm:": "TensorRT-LLM: ",
        # Dynamo (all components use same prefix, labels differentiate)
        "dynamo_": "Dynamo: ",
        # Triton Inference Server (uses nv_ prefix)
        "nv_inference_": "Triton: ",
        "nv_gpu_": "Triton GPU: ",
        "nv_": "Triton: ",  # Fallback for other nv_ metrics
        # Generic HTTP/HTTPS
        "http_": "HTTP: ",
        "https_": "HTTPS: ",
        # NVIDIA/DCGM (more general)
        "nvidia_": "NVIDIA: ",
        "dcgm_": "DCGM: ",
        "gpu_": "GPU: ",
    }

    # Find and replace prefix
    pretty_prefix = ""
    name = metric_name
    for prefix, pretty in prefix_map.items():
        if name.startswith(prefix):
            pretty_prefix = pretty
            name = name[len(prefix) :]
            break

    # Remove common suffixes (unit-related)
    for suffix in [
        "_seconds",
        "_milliseconds",
        "_microseconds",
        "_nanoseconds",
        "_us",  # Triton uses _us for microseconds
        "_ms",  # Triton uses _ms for milliseconds
        "_ns",
        "_bytes",
        "_total",
        "_count",
        "_perc",
        "_percent",
        "_percentage",
    ]:
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break

    # Convert to title case
    formatted_name = name.replace("_", " ").title()

    # Combine prefix and name
    return f"{pretty_prefix}{formatted_name}" if pretty_prefix else formatted_name
