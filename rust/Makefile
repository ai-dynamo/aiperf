# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Rust-first developer toolbox. `make` is deliberately read-only.
# Examples:
#   make build PROFILE=release FEATURES=full
#   make test PACKAGE=aiperf-engine FILTER=dispatch TEST_ARGS=--nocapture
#   make measure PACKAGE=aiperf-engine BENCH=runtime_chat_dispatch_bench
#   make run ARGS='profile --help'
# Cargo's own CARGO_TARGET_DIR, CARGO_BUILD_JOBS and RUSTFLAGS remain authoritative.

# Load-bearing: bash execs the last `-c` command, so the proof process keeps
# `make` as its parent and its owner-process watch ends the lease with the step;
# dash forks instead, orphaning that shell so the watch stays live (rust-e2e-tests.yml).
# The proof recipes below make that explicit with `$(proof_owner)` (`exec` plus
# the declared owner), so a multi-command recipe cannot silently fall back to a
# forked shell whose death does not release the lease.
SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help
.DELETE_ON_ERROR:

CARGO ?= cargo
CARGO_DENY ?= cargo-deny
UV ?= uv
PYTHON ?= python3
# Match the locked developer tools; uv caches isolated tool environments.
RUFF ?= $(UV) tool run --from ruff==0.14.14 ruff
PRE_COMMIT ?= $(UV) tool run --from pre-commit==4.6.2 pre-commit
MATURIN ?= $(UV) tool run --from 'maturin>=1.13,<2' maturin
VENV_PATH ?= .venv
VENV_PYTHON ?= $(VENV_PATH)/bin/python
# Empty preserves Cargo's defaults: dev for build, test for tests, bench for benches.
PROFILE ?=
PACKAGE ?=
FEATURES ?=
ALL_FEATURES ?= 0
NO_DEFAULT_FEATURES ?= 0
FILTER ?=
BENCH ?=
ARGS ?= $(args)
PYTHON_VERSION ?= 3.13
# Directory holding the prebuilt aiperf wheel consumed by ci-install-wheel
# (the Dockerfile `wheel-artifact` export in the Kubernetes CI jobs).
WHEEL_DIR ?= wheel-raw
HELM_DIST_DIR ?= dist/helm
HELM ?= helm
# The container image the Kubernetes docs deploy (`docker build -t aiperf:local .`).
DOCKER ?= docker
DOCKER_IMAGE_NAME ?= aiperf
DOCKER_IMAGE_TAG ?= local
TEST_ARGS ?=
CARGO_ARGS ?=
# Cooperative proof writers must not share the ordinary Cargo target namespace.
RUST_TARGET ?= $(if $(strip $(CARGO_TARGET_DIR)),$(CARGO_TARGET_DIR),target)
RUST_PROOF_TARGET ?= $(RUST_TARGET)/aiperf-proof
E2E_TEST_THREADS ?= 4
TEST_THREADS ?= $(E2E_TEST_THREADS)
BASE ?= origin/main
INSTALL_ROOT ?= $(HOME)/.local
PY_PATHS ?= src tests tools
PYTEST_PATHS ?= tests/unit
CLI_SUITES_RESULTS ?= target/cli-suites-nightly
COV ?= 0
PYTEST_WORKERS ?= auto

# Command fragments intentionally accept shell words, like Cargo's CLI itself.
# Quote paths containing spaces in ARGS/CARGO_ARGS; do not pass untrusted input.
selection = $(if $(strip $(PACKAGE)),-p $(PACKAGE),--workspace)
features = $(if $(filter 1,$(ALL_FEATURES)),--all-features,$(if $(strip $(FEATURES)),--features $(FEATURES))) $(if $(filter 1,$(NO_DEFAULT_FEATURES)),--no-default-features)
cargo_flags = --locked $(if $(strip $(PROFILE)),--profile $(PROFILE)) $(features) $(CARGO_ARGS)
# Standard-library scripts inherit the caller's interpreter (including hook envs).
# YAML scripts use an isolated, cached dependency env, NEVER project discovery.
source_python = $(PYTHON)
isolated_python = $(UV) run --no-project --isolated --no-build --python "$(PYTHON)"
markdown_python = $(isolated_python) --with 'markdown-it-py==4.2.0' --with 'cmarkgfm==2025.10.22' python
yaml_python = $(isolated_python) --with 'pyyaml==6.0.3' python
rich_python = $(isolated_python) --with 'rich==14.1.0' python
ruff_python = $(isolated_python) --with 'ruff==0.14.14' --with 'orjson==3.11.9' python
# Snapshot/freshness ownership requires literal `cargo test` (Linux only).
# Select its executable/toolchain through PATH and RUSTUP_TOOLCHAIN, not CARGO.
proof_target_guard = $(if $(filter --target-dir --target-dir=%,$(CARGO_ARGS)),$(error Set RUST_PROOF_TARGET instead of CARGO_ARGS --target-dir for snapshot proofs))
# Every proof recipe that spawns the lease holder states the pid that owns the
# run, so the harness binds its owner-process watch to an explicit identity
# instead of trusting `getppid()` (tools/build_input_freshness.py). `$$PPID` is
# `make` only because `exec` replaces the recipe shell with the proof command:
# the two belong together, and dropping either lets the lease outlive the step.
proof_owner = exec env AIPERF_TEST_PROOF_LEASE_OWNER_PID=$$PPID
native_test = $(proof_target_guard)CARGO_TARGET_DIR="$(RUST_PROOF_TARGET)" $(PYTHON) tools/native_executable_snapshot.py --cargo-test --
include tools/ci_docker_tests.mk
# Named suite gates own exact harness filters; use test for ad-hoc FILTER/TEST_ARGS.
suite_args_guard = $(if $(strip $(FILTER) $(TEST_ARGS)),$(error Named suite gates own exact filters; use test for FILTER or TEST_ARGS))
owned_suite_test = $(suite_args_guard)$(proof_target_guard)$(proof_owner) CARGO_TARGET_DIR="$(RUST_PROOF_TARGET)" $(source_python) tools/cargo_test_suites.py $(foreach suite,$(1),--suite $(suite)) --test-threads $(TEST_THREADS) -- $(source_python) tools/native_executable_snapshot.py --cargo-test -- cargo test -p aiperf --test integration $(cargo_flags)
# Every allowlisted case must match exactly one ignored test. libtest with
# `--exact` and a filter matching nothing exits 0 reporting "0 tests", so a
# typo would run nothing and report success, and the list would rot silently.
# The guard applies to the timing-serial list and both Docker lists.
# The guard's own listing call runs inside a command substitution, whose shell
# is the lease holder's parent; it declares no owner and keeps the fallback
# guard. Only the final proof command is `exec`-replaced by `$(proof_owner)`.
docker_allowlist_guard = listed="$$( $(native_test) cargo test -p aiperf --test e2e $(cargo_flags) -- --list --ignored)"; for case in $(1); do selected="$$(printf '%s\n' "$$listed" | grep -Fxc "$$case: test" || true)"; [[ "$$selected" == 1 ]] || { printf 'Expected exactly one ignored Docker case for %s; found %s\n%s\n' "$$case" "$$selected" "$$listed" >&2; exit 1; }; done;
docker_test = $(if $(strip $(1)),,$(error Docker proof requires a nonempty exact-case allowlist))$(docker_allowlist_guard)$(proof_owner) $(native_test) cargo test -p aiperf --test e2e $(cargo_flags) -- --ignored --exact $(1) --test-threads=$(TEST_THREADS) $(TEST_ARGS)
# Python support tests must use an explicitly prepared environment, without sync.
# Ruff/pre-commit/maturin above are standalone tools, not project installations.

.PHONY: help help-config doctor setup build build-cli build-mock release install-mock release-fat-lto docker docker-run check clippy fmt fmt-check lint verify ci run mock install uninstall clean fetch metadata tree outdated update test test-lib test-lib-fast test-doc test-dry-run test-e2e test-python bench bench-check doc doc-open coverage coverage-html python-lint python-fmt python-fmt-check precommit check-fixture-provenance check-core-metadata check-licenses check-chart-consistency check-vendor-ui-deps check-crds check-capabilities-full check-unused-deps check-native-contracts-source check-config-schema check-benchmark-run-schema check-env-docs check-cli-docs generate-config-schema generate-benchmark-run-schema generate-crds generate-cli-docs add-copyright wheel wheel-major-release

help: ## Show targets grouped by purpose (no build or installation)
	@$(PYTHON) -c 'import pathlib,re; text=pathlib.Path("Makefile").read_text(); print("AIPerf Rust developer toolbox\n"); [print(line[3:]) if line.startswith("## ") else print("  {:<32} {}".format(*m.groups())) for line in text.splitlines() if line.startswith("## ") or (m:=re.match(r"^([a-zA-Z0-9_-]+):.*?## (.*)$$",line))]; print("\nUse make help-config for knobs and examples.\nSnapshot-backed product tests require Linux and cargo on PATH.")'

help-config: ## Show configurable variables and usage
	@printf '%s\n' 'PACKAGE=<crate>       Scope Cargo operations (default: workspace)' 'PROFILE=dev|release|release_fat_lto  Override the native Cargo command default' 'FEATURES=a,b         Enable selected features' 'ALL_FEATURES=1       Enable every feature' 'NO_DEFAULT_FEATURES=1  Disable default features' 'FILTER=<substring>   Test or benchmark name filter' 'BENCH=<target>       Select one benchmark target' 'TEST_ARGS="..."      Arguments after the test harness --' 'TEST_THREADS=4       Integration-test parallelism' 'CARGO_ARGS="..."     Additional Cargo options' 'RUST_PROOF_TARGET=<path>  Owned snapshot-build target (default: Cargo target/aiperf-proof)' 'ARGS="..."           Arguments for run/mock/docker targets and Python tests' 'DOCKER_RUN_FLAGS    Flags for docker-run (default: -it --rm; drop -it without a TTY)' '                     docker-run passes ARGS as ONE shell command: ARGS="aiperf profile --help"' 'INSTALL_ROOT=<path>  Install prefix (default: ~/.local)' 'DOCKER_IMAGE_NAME/TAG  Image built by make docker (default: aiperf:local)' 'BASE=origin/main     Documentation guard comparison base' 'PY_PATHS="..."       Ruff paths (default: src tests tools)' 'PYTEST_PATHS="..."   Python test paths (default: tests/unit)' 'CARGO               Override direct Cargo commands (not snapshot runners)' 'UV/PYTHON           Override Python tooling executables' 'PREFETCH_ARGS="--model NAME"  Limit make prefetch-test-tokenizers to selected models' 'TOKENIZER_PREFLIGHT=check|skip  Gate make test-e2e on the offline tokenizer cache' 'Snapshot tests require Linux and cargo on PATH; use RUSTUP_TOOLCHAIN to select Rust' 'RUFF/PRE_COMMIT/MATURIN  Override cached isolated tool commands' 'VENV_PYTHON=<path>   Prepared Python support-test interpreter' '' 'Examples:' '  make build-cli PROFILE=release FEATURES=full' '  make test-lib PACKAGE=aiperf-results FILTER=config TEST_ARGS=--nocapture' '  make prefetch-test-tokenizers PREFETCH_ARGS="--model gpt2"' '  make test-e2e FILTER=streaming TEST_THREADS=2' '  make measure PACKAGE=aiperf-engine BENCH=runtime_chat_dispatch_bench' '' 'clean removes Cargo build artifacts; uninstall removes installed Cargo binaries.' 'update changes Cargo.lock; setup installs the Python development environment.' 'coverage requires cargo-llvm-cov; Docker-backed tests require Docker.'

## Build and run
build: ## Build selected crates, or the workspace
	$(CARGO) build $(selection) $(cargo_flags)

build-cli: ## Build the native aiperf executable
	$(CARGO) build -p aiperf --bin aiperf $(cargo_flags)

build-mock: ## Build the native mock server executable
	$(CARGO) build -p aiperf-mock-server --bin aiperf-mock-server $(cargo_flags)

release: ## Build a release CLI and install it to ~/.cargo/bin
	@$(MAKE) build-cli PROFILE=release
	install -d "$(HOME)/.cargo/bin" && install -m755 "$(RUST_TARGET)/release/aiperf" "$(HOME)/.cargo/bin/aiperf"

install-mock: ## Build a release mock server and install it to ~/.cargo/bin
	@$(MAKE) build-mock PROFILE=release
	install -d "$(HOME)/.cargo/bin" && install -m755 "$(RUST_TARGET)/release/aiperf-mock-server" "$(HOME)/.cargo/bin/aiperf-mock-server"

release-fat-lto: ## Build the fat-LTO CLI reserved for major PyPI releases
	@$(MAKE) build-cli PROFILE=release_fat_lto

check: ## Type-check selected crates and every target
	$(CARGO) check $(selection) --all-targets $(cargo_flags)

run: ## Run aiperf; pass CLI arguments with ARGS
	$(CARGO) run -p aiperf --bin aiperf $(cargo_flags) -- $(ARGS)

mock: ## Run the mock server in the foreground; pass ARGS
	$(CARGO) run -p aiperf-mock-server $(cargo_flags) -- $(ARGS)

install: ## Install the native CLI under INSTALL_ROOT
	$(CARGO) install --path crates/aiperf --bin aiperf --root "$(INSTALL_ROOT)" $(cargo_flags)

uninstall: ## Remove the CLI installed under INSTALL_ROOT
	$(CARGO) uninstall --root "$(INSTALL_ROOT)" aiperf

wheel: ## Build a Python wheel containing the native Rust CLI (release profile)
	$(MATURIN) build --locked --profile release --features full

wheel-major-release: ## Build the fat-LTO wheel for a fully released major PyPI version
	$(MATURIN) build --locked --profile release_fat_lto --features full

docker: ## Build the container image (DOCKER_IMAGE_NAME:DOCKER_IMAGE_TAG)
	$(DOCKER) build -t "$(DOCKER_IMAGE_NAME):$(DOCKER_IMAGE_TAG)" $(ARGS) .

# The runtime stage's ENTRYPOINT is `bash -c`, so the trailing argument must be
# ONE shell command string, not a plain argument list: `ARGS="aiperf profile
# --help"` reaches the container intact, while a bare `make docker-run` prints
# the CLI help instead of invoking `bash -c` with no command (which exits 2).
# Override DOCKER_RUN_FLAGS to drop `-it` where no TTY is attached (CI, pipes).
DOCKER_RUN_FLAGS ?= -it --rm
docker-run: ## Run the container image (DOCKER_IMAGE_NAME:DOCKER_IMAGE_TAG); pass ARGS
	$(DOCKER) run $(DOCKER_RUN_FLAGS) "$(DOCKER_IMAGE_NAME):$(DOCKER_IMAGE_TAG)" '$(if $(strip $(ARGS)),$(ARGS),aiperf --help)'

## Rust quality and verification
.PHONY: check-fmt test-rust-lib test-rust-workspace-no-cli test-runtime-timing-serial test-config-schema-codegen test-clap-surface-grammar test-config-wire-declaration-coverage test-accuracy-parity test-multiturn-integration test-e2e-rust-eval-fake test-e2e-rust-eval-observe-interference test-e2e-rust-eval-docker test-e2e-rust-eval-replay-docker test-e2e-rust-harbor-docker test-ignored-python-env-qmc test-ignored-python-env-accuracy test-ignored-native-playback test-e2e-rust-timing-serial check-env-vars-docs-rust check-public-dataset-catalogs test-cli-suites-nightly test-cli-suites-major-release

check-fmt: fmt-check ## Check Rust formatting (automation entrypoint)

test-rust-lib: test-lib ## Execute workspace in-crate unit suites

test-rust-workspace-no-cli: ALL_FEATURES = 1
test-rust-workspace-no-cli: ## Execute all-feature workspace tests except CLI
	$(CARGO) test --workspace --exclude aiperf --no-fail-fast $(cargo_flags) -- $(TEST_ARGS)

.PHONY: test-core-authoring-ui
test-core-authoring-ui: ALL_FEATURES = 1
test-core-authoring-ui: ## Prove the `canonical_options!` compile-time contract
	$(CARGO) test -p aiperf-core --test authoring_ui $(cargo_flags) -- $(TEST_ARGS)

.PHONY: test-core-clock-serial
test-core-clock-serial: override FEATURES = test-util
test-core-clock-serial: override ALL_FEATURES = 0
test-core-clock-serial: override NO_DEFAULT_FEATURES = 0
core_pooled_clock_suites = $(if $(filter Linux,$(RUNTIME_TIMING_OS)),--suite clock_integration::real_clock::real_clock_reused_positive_waits_preserve_monotonic_lower_bound --suite clock_integration::real_clock::sleep_until_wakes_at_or_after_its_absolute_deadline --suite clock_integration::real_clock::absolute_timerfd_arm_pins_the_deadline_across_arm_latency)
test-core-clock-serial: ## Prove operating-system clock bounds in an exact serial tier
	$(if $(core_pooled_clock_suites),,@printf '%s\n' 'SKIP pooled timerfd lower bound: Linux timerfd evidence unavailable (not PASS)')
	$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite clock_integration::real_clock::sleep_ns_waits_at_least_requested --suite clock_integration::real_clock::sleep_ns_zero_returns_fast --suite clock_integration::real_clock::clocks_from_one_anchor_share_a_timeline $(core_pooled_clock_suites) --test-threads 1 -- $(CARGO) test -p aiperf-core --test integration $(cargo_flags)

RUNTIME_TIMING_OS ?= $(shell uname -s)
runtime_raw_pipe_suites = $(if $(filter Linux,$(RUNTIME_TIMING_OS)),--suite kernel_integration::event_writer_raw_pipe::writer_thread_hits_deadline_against_a_genuinely_stalled_raw_pipe --suite kernel_integration::event_writer_raw_pipe::finish_returns_promptly_even_with_another_handle_clone_still_alive --suite kernel_integration::event_writer_raw_pipe::a_stalled_reliable_frame_never_delivers_the_terminal_frame)

.PHONY: test-runtime-calibration-serial
test-runtime-timing-serial: ## Run existing calibration and native serial proofs together
	@$(MAKE) test-runtime-calibration-serial
	@$(MAKE) test-native-unit-timing-serial

test-runtime-calibration-serial: ## Run existing load-sensitive calibration and advisory native proofs
	@$(MAKE) build-mock FEATURES= ALL_FEATURES=0 NO_DEFAULT_FEATURES=0
	$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite phase_integration::scheduled_real_mock --suite phase_integration::request_rate_real --test-threads 1 -- $(CARGO) test -p aiperf-engine --test integration $(cargo_flags) --features test-util
	@$(MAKE) test-eval-native-timeout-serial
	@$(MAKE) test-operator-native-role-serial

.PHONY: test-operator-native-role-serial
test-operator-native-role-serial: ## Prove the private-role child is terminated and reaped, serially
	$(suite_args_guard)$(source_python) tools/cargo_test_suites.py \
		--suite operator_engine_integration::native_role_lifecycle::cancelled_caller_runs_term_cleanup_and_reaps_child \
		--suite operator_engine_integration::native_role_lifecycle::oversized_output_is_reaped_before_the_caller_observes_failure \
		--test-threads 1 -- $(CARGO) test -p aiperf-kube --test integration $(cargo_flags)

.PHONY: test-native-unit-timing-serial test-runtime-native-timing-serial
test-native-unit-timing-serial: ## Retain hard CI ownership for native unit-test bounds
	@$(MAKE) test-runtime-native-timing-serial
	@$(MAKE) test-core-clock-serial
	@$(MAKE) test-eval-process-timing-serial
	@$(MAKE) test-native-resource-timing-serial
	@$(MAKE) test-eval-control-timing-serial
	@$(MAKE) test-native-thread-timing-serial
	@$(MAKE) test-cli-endpoint-timing-serial
	@$(MAKE) test-http-wire-timing-serial
	@$(MAKE) test-hf-cache-timing-serial
	@$(MAKE) test-chat-deadline-timing-serial
	@$(MAKE) test-hf-lock-timing-serial
	@$(MAKE) test-cli-supervision-timing-serial
	@$(MAKE) test-cli-native-parent-cleanup-serial

.PHONY: test-cli-supervision-timing-serial
test-cli-supervision-timing-serial: override FEATURES = test-util
test-cli-supervision-timing-serial: override ALL_FEATURES = 0
test-cli-supervision-timing-serial: override NO_DEFAULT_FEATURES = 0
profile_supervision_unix_suites = $(if $(filter Linux Darwin,$(RUNTIME_TIMING_OS)),--suite profile_native_supervision::failed_typed_cancel_unblocks_the_terminal_wait_and_reaps_the_child --suite profile_native_supervision::signal_first_broken_cancel_pipe_preserves_confirmed_terminal --suite profile_native_supervision::parent_reaper_terminates_a_child_that_misses_its_terminal_wait --suite profile_native_supervision::escalated_post_terminal_reap_rejects_failed_and_cancelled_terminals --suite profile_native_supervision::terminal_exit_code_must_match_the_typed_outcome --suite profile_native_supervision::stderr_capture_does_not_wait_for_a_descendant_holding_the_pipe --suite profile_native_supervision::stderr_capture_timeout_reclaims_each_trial_reader --suite profile_native_supervision::the_event_reader_ends_when_stop_is_set_though_the_pipe_stays_open --suite profile_native_supervision::an_exited_child_with_a_silent_reader_sets_reader_stop_and_fails_bounded --suite profile_native_supervision::an_exited_child_with_a_progressing_reader_is_not_force_stopped --suite profile_native_supervision::stop_notice_wakes_the_cancel_writer_without_waiting_for_the_control_interval --suite profile_native_supervision::dropping_the_cancel_writer_joins_without_sending_a_cancel --suite profile_native_supervision::interrupt_queued_before_stop_is_still_forwarded --suite profile_native_supervision::control_interval_timeout_keeps_the_writer_healthy --suite profile_native_supervision::closed_control_pipe_fails_the_cancel_writer_join)
profile_supervision_windows_suites = $(if $(filter Windows% MINGW% MSYS% CYGWIN%,$(RUNTIME_TIMING_OS)),--suite profile_native_supervision::windows_stderr_capture_timeout_reclaims_reader_with_open_writer)
console_sink_timing_suites = $(if $(filter Linux,$(RUNTIME_TIMING_OS)),--suite console_sinks::child_sink_stalled_pipe_is_bounded_and_does_not_change_inherited_flags)
console_sink_ordinary_suites = $(if $(filter Linux,$(RUNTIME_TIMING_OS)),console_sinks::child_sink_redirected_file_shares_offset_and_preserves_append)
delegate_group_timing_suites = $(if $(filter Linux,$(RUNTIME_TIMING_OS)),--suite delegate_preflight_native::preflight_probe_timeout_kills_the_whole_process_group)
eval_cache_ordinary_suites = $(if $(filter Linux Darwin,$(RUNTIME_TIMING_OS)),eval_cache_native)
test-cli-supervision-timing-serial: ## Prove native cancellation, interpreter, terminal, stderr and hostile-path bounds serially
	$(if $(filter Linux Darwin,$(RUNTIME_TIMING_OS)),,@printf '%s\n' 'SKIP Unix supervision bounds: Unix process evidence unavailable (not PASS)')
	$(if $(profile_supervision_windows_suites),,@printf '%s\n' 'SKIP Windows stderr bound: Windows pipe evidence unavailable (not PASS)')
	$(if $(console_sink_timing_suites),,@printf '%s\n' 'SKIP console pipe bound: Linux pipe evidence unavailable (not PASS)')
	$(if $(delegate_group_timing_suites),,@printf '%s\n' 'SKIP interpreter process-group bound: Linux /proc evidence unavailable (not PASS)')
	$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite profile_native_supervision::sent_typed_cancel_remains_healthy_until_a_later_terminal $(profile_supervision_unix_suites) $(profile_supervision_windows_suites) $(console_sink_timing_suites) --suite delegate_preflight_native::preflight_probe_times_out_kills_and_reaps $(delegate_group_timing_suites) --test-threads 1 -- $(CARGO) test -p aiperf --test integration $(cargo_flags)

.PHONY: test-hf-lock-timing-serial
test-hf-lock-timing-serial: override FEATURES = hub-download
test-hf-lock-timing-serial: override ALL_FEATURES = 0
test-hf-lock-timing-serial: override NO_DEFAULT_FEATURES = 0
test-hf-lock-timing-serial: ## Prove the native tokenizer lock timeout window serially
	$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite tokenizers_integration::hub_lock_waiters::waiter_times_out_when_done_marker_never_appears --suite tokenizers_integration::hub_lock_waiters::active_download_heartbeat_prevents_stale_takeover --test-threads 1 -- $(CARGO) test -p aiperf-core --test integration $(cargo_flags)

.PHONY: test-hf-lock-integration
test-hf-lock-integration: override FEATURES = hub-download
test-hf-lock-integration: override ALL_FEATURES = 0
test-hf-lock-integration: override NO_DEFAULT_FEATURES = 0
test-hf-lock-integration: ## Require deterministic tokenizer holder publication in ordinary integration
	$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite tokenizers_integration::hub_lock_waiters::waiter_adopts_result_from_production_holder -- $(CARGO) test -p aiperf-core --test integration $(cargo_flags)

.PHONY: test-kube-release-image
# The checked-in version is a development build, which refuses to default the
# direct-mode image, so ordinary CI exercises only that arm. This target stamps
# a synthetic release version so the release arm (the published default image
# reaching the rendered JobSet) is proven before a release commit.
test-kube-release-image: export AIPERF_BUILD_VERSION = 9.9.9
test-kube-release-image: override FEATURES =
test-kube-release-image: override ALL_FEATURES = 0
test-kube-release-image: override NO_DEFAULT_FEATURES = 0
test-kube-release-image: ## Prove a release build pins its published image in direct-mode previews
	$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite kube_profile_fallback::direct_preview_without_an_image_pins_the_default_image --suite kube_native_surface::profile_direct_manifest_dry_run_pins_the_default_image_for_a_cr_without_one_without_python -- $(CARGO) test -p aiperf --test integration $(cargo_flags)

.PHONY: test-chat-deadline-timing-serial
test-chat-deadline-timing-serial: override FEATURES = test-util
test-chat-deadline-timing-serial: override ALL_FEATURES = 0
test-chat-deadline-timing-serial: override NO_DEFAULT_FEATURES = 0
test-chat-deadline-timing-serial: ## Prove native chat connect and read deadlines serially
	$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite chat_native::chat_connect_deadline_fires_when_the_tls_handshake_stalls --suite chat_native::chat_read_deadline_fires_when_the_stream_stalls --suite chat_native::chat_read_deadline_fires_awaiting_the_response_head --test-threads 1 -- $(CARGO) test -p aiperf --test integration $(cargo_flags)

.PHONY: test-hf-cache-timing-serial
test-hf-cache-timing-serial: override FEATURES =
test-hf-cache-timing-serial: override ALL_FEATURES = 0
test-hf-cache-timing-serial: override NO_DEFAULT_FEATURES = 0
test-hf-cache-timing-serial: ## Prove stalled Hub revalidation returns the authored cache within its bound
	$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite dataset_huggingface_integration::hub_revalidation::a_stalled_hub_times_out_and_serves_the_cache --test-threads 1 -- $(CARGO) test -p aiperf-workloads --test integration --features test-util $(cargo_flags)

.PHONY: test-engine-virtual-deadlines
test-engine-virtual-deadlines: override FEATURES = test-util,streaming,distributed
test-engine-virtual-deadlines: override ALL_FEATURES = 0
test-engine-virtual-deadlines: override NO_DEFAULT_FEATURES = 0
test-engine-virtual-deadlines: ## Prove native issuer and transport deadlines with virtual time
	$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite runtime_integration::streaming_issuer_deadline_native::build_issuer_honors_the_prepared_timeout_contract --suite distributed_integration::control_transport::finalization_silence_exhausts_one_absolute_deadline -- $(CARGO) test -p aiperf-engine --test integration $(cargo_flags)

.PHONY: test-cli-endpoint-timing-serial test-http-wire-timing-serial
test-cli-endpoint-timing-serial: override FEATURES = test-util
test-cli-endpoint-timing-serial: override ALL_FEATURES = 0
test-cli-endpoint-timing-serial: override NO_DEFAULT_FEATURES = 0
test-cli-endpoint-timing-serial: ## Prove native DNS teardown and HTTP endpoint deadlines serially
	$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite kube_role_endpoint::endpoint_probe_blocking_dns_child_exits_within_bound --suite kube_role_endpoint::endpoint_probe_http_timeout_changes_real_probe_result --test-threads 1 -- $(CARGO) test -p aiperf --test integration $(cargo_flags)

test-http-wire-timing-serial: override FEATURES =
test-http-wire-timing-serial: override ALL_FEATURES = 0
test-http-wire-timing-serial: override NO_DEFAULT_FEATURES = 0
test-http-wire-timing-serial: ## Prove the retained live video content-download wire policies serially
	$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite transport_http_wire_integration::native_polling::video_content_wire_policy_signed_unsigned_and_redirect_hops --suite transport_http_wire_integration::native_polling::video_content_redirect_crosses_to_a_foreign_origin_without_credentials --suite transport_http_wire_integration::native_polling::video_content_redirect_chain_stops_at_the_oracle_budget --suite transport_http_wire_integration::native_polling::video_content_download_failure_keeps_the_observed_status_code --test-threads 1 -- $(CARGO) test -p aiperf-core --test integration $(cargo_flags)

.PHONY: test-http-wire-integration
test-http-wire-integration: override FEATURES =
test-http-wire-integration: override ALL_FEATURES = 0
test-http-wire-integration: override NO_DEFAULT_FEATURES = 0
test-http-wire-integration: ## Require virtual download-chain and poll-cancellation boundaries in ordinary integration
	$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite transport_http_wire_integration::native_polling::video_content_chain_timeout_stamps_the_failure_instant --suite transport_http_wire_integration::native_polling::cancelled_poll_attempt_redacts_a_server_selected_location -- $(CARGO) test -p aiperf-core --test integration $(cargo_flags)

test-runtime-native-timing-serial: override FEATURES = test-util
test-runtime-native-timing-serial: override ALL_FEATURES = 0
test-runtime-native-timing-serial: override NO_DEFAULT_FEATURES = 0
test-runtime-native-timing-serial: ## Prove native runtime deadlines and authored pacing contracts serially
	$(if $(filter Linux,$(RUNTIME_TIMING_OS)),,@printf '%s\n' 'SKIP raw-pipe writer timing: Linux pipe evidence unavailable (not PASS)')
	$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite phase_integration::agent_plane_terminal_capture::raw_capture_wall_limit_keeps_the_in_flight_sent_request --suite phase_integration::controller_credit_native::a_named_cancel_tears_down_the_in_flight_request_instead_of_waiting_it_out --suite phase_integration::controller_credit_native::a_covering_cancel_under_credit_dispatch_abandons_every_in_flight_request --suite phase_integration::controller_credit_native::a_long_running_request_keeps_proving_liveness_while_it_is_still_in_flight --suite phase_integration::controller_credit_native::an_idle_driver_keeps_proving_liveness_despite_continuous_commands --suite phase_integration::controller_credit_native::each_lost_local_worker_is_reported_to_the_controller_exactly_once --test-threads 1 -- $(CARGO) test -p aiperf-engine --test integration $(subst test-support,test-util,$(cargo_flags)) --features test-util,distributed
	$(suite_args_guard)$(source_python) tools/cargo_test_suites.py $(runtime_raw_pipe_suites) --suite kernel_integration::event_writer_stamp_order::a_coalesced_frame_waits_behind_a_reliable_stamp_in_progress --test-threads 1 -- $(CARGO) test -p aiperf-engine --test integration $(subst test-support,test-util,$(cargo_flags))
	$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite runtime_integration::workers_native::independent_worker_group_flat_series_preserves_authored_aggregate_rate --suite runtime_integration::workers_native::independent_paces_constant_arrivals_on_the_single_issuer_grid --suite runtime_integration::workers_native::centralized_paces_true_aggregate_rate --test-threads 1 -- $(CARGO) test -p aiperf-engine --test integration $(subst test-support,test-util,$(cargo_flags))

.PHONY: test-native-thread-timing-serial
test-native-thread-timing-serial: override FEATURES = test-util
test-native-thread-timing-serial: override ALL_FEATURES = 0
test-native-thread-timing-serial: override NO_DEFAULT_FEATURES = 0
test-native-thread-timing-serial: ## Prove native signal, terminal and grader teardown bounds serially
	$(if $(filter Linux Darwin,$(RUNTIME_TIMING_OS)),$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite signal_terminalization::profile_signal_action_cannot_interleave_with_slot_clear --suite signal_terminalization::direct_cancellation_waits_for_terminalization_boundary --test-threads 1 -- $(CARGO) test -p aiperf --test integration $(cargo_flags),@printf '%s\n' 'SKIP signal timing: Unix signal evidence unavailable (not PASS)')
	$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite tui_integration::terminal_restore::restore_never_deadlocks_behind_a_held_frame --test-threads 1 -- $(CARGO) test -p aiperf --test integration $(cargo_flags)
	$(if $(filter Linux Darwin,$(RUNTIME_TIMING_OS)),$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite accuracy_integration::grader_process::fault_path_teardown_closes_stdin_so_a_healthy_member_exits_promptly --test-threads 1 -- $(CARGO) test -p aiperf-results --test integration --locked $(if $(strip $(PROFILE)),--profile $(PROFILE)) --features test-util $(CARGO_ARGS),@printf '%s\n' 'SKIP grader teardown timing: Unix process evidence unavailable (not PASS)')

.PHONY: test-eval-control-timing-serial
test-eval-control-timing-serial: override FEATURES = test-util
test-eval-control-timing-serial: override ALL_FEATURES = 0
test-eval-control-timing-serial: override NO_DEFAULT_FEATURES = 0
test-eval-control-timing-serial: ## Prove observation flush and source retry bounds serially
	$(if $(filter Linux,$(RUNTIME_TIMING_OS)),$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite kube_deployment_integration::observation_bridge::the_close_flush_is_time_bounded_and_counts_the_drop --suite kube_deployment_integration::observation_bridge::the_close_flush_deadline_cancels_a_hanging_delivery --test-threads 1 -- $(CARGO) test -p aiperf --test integration $(cargo_flags),@printf '%s\n' 'SKIP observation flush timing: Linux fixture evidence unavailable (not PASS)')
	$(if $(filter Linux Darwin,$(RUNTIME_TIMING_OS)),$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite source_integration::cache_custody::transient_fetch_retries_are_bounded_and_backed_off --test-threads 1 -- $(CARGO) test -p aiperf-eval --test integration $(subst test-support,test-util,$(cargo_flags)),@printf '%s\n' 'SKIP source retry timing: Unix fixture evidence unavailable (not PASS)')

.PHONY: test-native-resource-timing-serial
test-native-resource-timing-serial: override FEATURES = test-util
test-native-resource-timing-serial: override ALL_FEATURES = 0
test-native-resource-timing-serial: override NO_DEFAULT_FEATURES = 0
native_encoder_timing_suites = $(if $(filter Linux Darwin,$(RUNTIME_TIMING_OS)),--suite dataset_synthesis_integration::video_encoder::wedged_encoder_is_killed_and_reaped_at_the_timeout --suite dataset_synthesis_integration::video_encoder::wedged_non_exec_wrapper_is_group_killed_and_reaped --suite dataset_synthesis_integration::video_encoder::wrapper_that_backgrounds_its_encoder_fails_closed)
test-native-resource-timing-serial: ## Prove native rendering, encoder, fetch, readiness and helper-frame bounds serially
	$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite config_template_timing::native_string_repetition_limit_rejects_gigabyte_amplifier --suite config_template_timing::set_doubling_bomb_exhausts_fuel_after_bounded_growth --suite config_template_timing::composition_statements_cannot_read_files_without_a_loader --suite config_template_timing::materializing_filters_reject_lazily_repeated_sequences --suite config_template_timing::size_predictable_string_filters_reject_amplification --suite config_template_timing::deadline_bounds_native_containment --suite config_template_timing::undefined_attribute_and_name_are_reported_like_python --suite user_file_timing::deadline_bounds_native_containment --test-threads 1 -- $(CARGO) test -p aiperf --test integration $(cargo_flags)
	$(if $(filter Linux Darwin,$(RUNTIME_TIMING_OS)),$(suite_args_guard)$(source_python) tools/cargo_test_suites.py $(native_encoder_timing_suites) --test-threads 1 -- $(CARGO) test -p aiperf-workloads --test integration --features test-util $(subst test-support,test-util,$(cargo_flags)),@printf '%s\n' 'SKIP encoder timing: Unix process evidence unavailable (not PASS)')
	$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite dataset_integration::media_sockets::prefetch_fetch_times_out_on_hung_server --suite dataset_integration::media_sockets::prefetch_pass_budget_does_not_restart_for_each_wave --test-threads 1 -- $(CARGO) test -p aiperf-workloads --test integration --features test-util $(subst test-support,test-util,$(cargo_flags))
	$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite planner_integration::helper_frame::oversized_helper_frame_terminates_before_its_tail_can_be_reused --test-threads 1 -- $(CARGO) test -p aiperf-workloads --test integration --features test-util $(subst test-support,test-util,$(cargo_flags))

.PHONY: test-eval-process-timing-serial
test-eval-process-timing-serial: override FEATURES = test-util
test-eval-process-timing-serial: override ALL_FEATURES = 0
test-eval-process-timing-serial: override NO_DEFAULT_FEATURES = 0
eval_process_pipe_suites = $(if $(filter Linux Darwin,$(RUNTIME_TIMING_OS)),--suite docker_integration::bounded_provider_pipes::bounded_provider_output_rejects_exited_parent_with_held_pipes --suite docker_integration::bounded_provider_pipes::bounded_provider_output_observes_operator_cancellation --suite docker_integration::bounded_provider_pipes::bounded_archive_and_compose_lookup_stop_descendant_held_pipes --suite docker_integration::bounded_provider_pipes::docker_exec_settles_by_its_deadline_while_a_descendant_holds_stderr --suite docker_integration::bounded_provider_pipes::docker_exec_drains_sustained_stderr_without_poll_throttling --suite docker_integration::engine_bridge::descendant_retaining_stdout_cannot_block_bridge_shutdown --suite docker_integration::engine_bridge::rejects_fifo_and_symlink_config_without_waiting_for_a_writer)
eval_process_linux_pipe_suites = $(if $(filter Linux,$(RUNTIME_TIMING_OS)),--suite docker_integration::compose_identity::compose_lookup_without_deadline_terminates_descendant_holding_pipes)
test-eval-process-timing-serial: ## Prove native provider cancellation, singleflight and pipe bounds serially
	$(if $(filter Linux Darwin,$(RUNTIME_TIMING_OS)),,@printf '%s\n' 'SKIP provider pipe timing: Unix pipe evidence unavailable (not PASS)')
	$(suite_args_guard)$(source_python) tools/cargo_test_suites.py $(eval_process_pipe_suites) $(eval_process_linux_pipe_suites) --suite docker_integration::image_build_singleflight::concurrent_same_tag_builds_collapse_onto_one_process --suite docker_integration::image_build_singleflight::a_waiter_beyond_its_own_build_allowance_times_out_instead_of_parking --suite docker_integration::image_build_singleflight::a_cancelled_waiter_leaves_the_flight_promptly --suite docker_integration::lifecycle_threads::permanently_absent_incumbent_settles_without_removal --test-threads 1 -- $(CARGO) test -p aiperf-eval --test integration $(subst test-support,test-util,$(cargo_flags))
	$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite runs_integration::pool::shutdown_during_ledger_lock_wait_is_e_stop_not_e_docker --test-threads 1 -- $(CARGO) test -p aiperf-eval --test integration $(subst test-support,test-util,$(cargo_flags))
	$(if $(filter Linux Darwin,$(RUNTIME_TIMING_OS)),$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite execution_integration::local_process_stdout::local_process_retains_a_partial_frame_across_a_deadline_error --test-threads 1 -- $(CARGO) test -p aiperf-eval --test integration $(subst test-support,test-util,$(cargo_flags)),@printf '%s\n' 'SKIP partial-frame stdout timing: Unix process evidence unavailable (not PASS)')
	$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite distributed_integration::control_transport::authenticated_control_push_cancels_and_returns_strict_ack --suite distributed_integration::artifact_transport::wait_for_worker_groups_returns_when_completed_before_waiter_registers --suite distributed_integration::artifact_dns_retry::later_connections_do_not_reset_the_shipping_dns_recovery_budget --test-threads 1 -- $(CARGO) test -p aiperf-engine --test integration $(subst test-support,test-util,$(cargo_flags))

.PHONY: test-docker-retry-integration
test-docker-retry-integration: override FEATURES = test-util
test-docker-retry-integration: override ALL_FEATURES = 0
test-docker-retry-integration: override NO_DEFAULT_FEATURES = 0
test-docker-retry-integration: ## Require virtual executable retry boundaries in ordinary integration
	$(if $(filter Linux Darwin,$(RUNTIME_TIMING_OS)),$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite graph_tools_integration::docker_cli::docker_spawn_absorbs_a_transient_etxtbsy_window --suite graph_tools_integration::docker_cli::docker_spawn_reports_etxtbsy_after_the_bounded_retries -- $(CARGO) test -p aiperf-workloads --test integration $(cargo_flags),@printf '%s\n' 'SKIP executable retry controls: Unix executable evidence unavailable (not PASS)')

.PHONY: test-eval-native-timeout-serial
test-eval-native-timeout-serial: override FEATURES = test-util
test-eval-native-timeout-serial: override ALL_FEATURES = 0
test-eval-native-timeout-serial: override NO_DEFAULT_FEATURES = 0
test-eval-native-timeout-serial: ## Prove native first-step timeout and healthy successor serially
	$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite runs_integration::native_composition::multi_step_actual_wall_timeout_grade_does_not_cancel_successful_successor --test-threads 1 -- $(CARGO) test -p aiperf-eval --test integration $(cargo_flags)

NATIVE_PARENT_CLEANUP_OS ?= $(shell uname -s)
NATIVE_PARENT_CLEANUP_UNSHARE ?= unshare
.PHONY: test-cli-native-parent-cleanup-serial
test-cli-native-parent-cleanup-serial: override FEATURES = test-util
test-cli-native-parent-cleanup-serial: override ALL_FEATURES = 0
test-cli-native-parent-cleanup-serial: override NO_DEFAULT_FEATURES = 0
test-cli-native-parent-cleanup-serial: override TEST_THREADS = 1
test-cli-native-parent-cleanup-serial: ## Prove native parent-death cleanup serially on Linux
	$(suite_args_guard)$(if $(filter Linux,$(NATIVE_PARENT_CLEANUP_OS)),$(call owned_suite_test,native_profile_graph_cleanup),@printf '%s\n' 'SKIP native profile-parent cleanup: Linux process evidence unavailable (not PASS)')
	$(if $(filter Linux,$(NATIVE_PARENT_CLEANUP_OS)),if $(NATIVE_PARENT_CLEANUP_UNSHARE) --user --map-root-user --pid --fork true >/dev/null 2>&1; then $(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite fsio::process::tests::live_pid1_parent_does_not_trigger_parent_death_guard --test-threads 1 -- $(CARGO) test -p aiperf-core --lib $(cargo_flags); else if [ "$${CI:-}" = "true" ]; then printf '%s\n' 'FAIL live PID-1 parent-death control: user/PID namespace capability unavailable on a required CI lane (not PASS)'; exit 1; else printf '%s\n' 'SKIP live PID-1 parent-death control: user/PID namespace capability unavailable (not PASS)'; fi; fi,@printf '%s\n' 'SKIP live PID-1 parent-death control: Linux PID namespace evidence unavailable (not PASS)')

test-config-schema-codegen: ## Byte-check native Config v2 schema generation
	$(call owned_suite_test,config_schema_codegen)

# The comprehensive per-argument pin of the clap *value grammar*. The
# declaration inventories and the clap surface are generated from the same
# declarations, so a flipped `require_equals`, a dropped delimiter or a changed
# `num_args` moves both together and fails nothing; this fixture records every
# parse-relevant setting and is what sees it. Narrower independent guards exist
# (`cli_surface_goldens` pins help/rejection output, `declared_surface_grammar`
# pins repetition and hyphen behavior), but neither sees an argument whose
# settings moved without changing the output it checks. It runs as its own
# target rather than only through the nightly suite sweep, so a grammar drift
# fails before merge instead of surfacing the next night.
test-clap-surface-grammar: ## Byte-check the declared clap value grammar against its fixture
	$(call owned_suite_test,clap_surface_grammar)

test-config-wire-declaration-coverage: ## Check every wire BenchmarkConfig root field has a canonical declaration
	$(call owned_suite_test,config_wire_declaration_coverage)

cli_eval_kube_suites = eval_command eval_dataset_executable_lock eval_dataset_source eval_dataset_lock \
	kube_eval kube_eval_roles dataset_gate4 pool_truthiness_raw pool_review_raw \
	kube_benchmark_encoding kube_cleanup_preview kube_crypto_provider kube_debug_readiness kube_delete kube_direct_jobset \
	kube_identity_mutations kube_inventory_pagination kube_logs_children kube_manage_config_flags kube_native_surface kube_preflight_projection kube_profile_fallback kube_resubmit

# `owned_suite_test` hard-codes `-p aiperf --test integration`, so every
# selector passed to it must name a suite in that package. A selector whose module
# moved to another crate matches nothing, and `tools/cargo_test_suites.py` fails the
# whole target with "no compiled tests in the test listing" rather than skipping
# it. `artifact_publication`, for example, lives in crates/aiperf/tests/sweep/ and is
# not selected here: test-rust-workspace-no-cli does not exclude the sweep tests of
# `aiperf`, so rust-ci's "workspace lib + integration excluding CLI" job owns it. Do not pass a suite from
# another package to this macro; give it a target that names that package.
.PHONY: test-cli-native-unit-integration
test-cli-native-unit-integration: override FEATURES = test-util,bench-support
test-cli-native-unit-integration: override ALL_FEATURES = 0
test-cli-native-unit-integration: override NO_DEFAULT_FEATURES = 0
test-cli-native-unit-integration: ## Execute native CLI unit proofs without forcing timing ignores
	$(if $(eval_cache_ordinary_suites),,@printf '%s\n' 'SKIP eval cache controls: Unix filesystem evidence unavailable (not PASS)')
	$(call owned_suite_test,mock_hub_shutdown user_file_timing::loop_bomb_exhausts_the_render_fuel user_file_timing::materializing_filters_reject_lazily_repeated_sequences kube_client_proxy kube_credential_process kube_role_endpoint::websocket_http_upgrade_routes_to_controller_and_forwards_frames live_web_sweep profile_fixed_schedule chat_native::chat_command_matches_pinned_oracle_golden chat_native::chat_command_production_turn_path_matches_oracle profile_native_supervision::detached_stderr_capture_keeps_late_output_in_its_own_trial_log profile_native_supervision::native_stderr_slow_consumer_drains_burst_before_summary_ack profile_native_supervision::native_terminal_failure_follows_late_child_stderr_on_console_and_file $(console_sink_ordinary_suites) $(eval_cache_ordinary_suites) sweep_publisher_native sweep_table_emitter)

.PHONY: test-cli-eval-kube-integration
test-cli-eval-kube-integration: ## Execute eval, shared kube client and request-envelope regression suites
	$(call owned_suite_test,$(cli_eval_kube_suites))

test-accuracy-parity: ## Execute fixture-based accuracy loader and grader tests
	# The accuracy code lives in `aiperf_results::accuracy`
	# (graders, grader process, worker) and `aiperf_workloads::accuracy`
	# (benchmark loaders, dataset acquisition), so select exactly those
	# modules; the rest of both crates runs in the in-crate unit lane. Anchored
	# nonempty selection: a renamed module fails instead of running zero tests.
	# `--skip-ignored` keeps the default: the ignored cases need
	# bubblewrap user namespaces or the serial real-clock tier. The integration
	# target carries `required-features = ["test-util"]`, and Cargo skips a
	# target whose required features are unmet, so the feature is named here.
	$(suite_args_guard)$(proof_owner) $(source_python) tools/cargo_test_suites.py --skip-ignored --suite accuracy --suite accuracy_integration --suite accuracy_graders_integration -- $(CARGO) test -p aiperf-results --lib --test integration --features test-util $(cargo_flags)
	$(suite_args_guard)$(proof_owner) $(source_python) tools/cargo_test_suites.py --skip-ignored --suite accuracy -- $(CARGO) test -p aiperf-workloads --lib $(cargo_flags)

test-multiturn-integration: ## Execute continuation-contract integration tests
	$(CARGO) test -p aiperf-workloads --test integration --features test-util $(cargo_flags) $(or $(FILTER),multiturn_integration_tests::) -- $(TEST_ARGS)

# Anchored (nonempty exact selection) like every other named suite gate: the
# old bare substring filter ran zero tests on a typo and exited 0. The three
# `test_eval_hub` cases, `test_eval_upload::run_upload_smoke` and
# `test_eval_report_compare::resume_hash` are `fake-container-runtime`-gated
# and were compiled by rust-ci's --all-features build while no lane executed
# them.
test-e2e-rust-eval-fake: ## Execute eval suites with the fake container runtime
	$(suite_args_guard)$(proof_target_guard)$(proof_owner) CARGO_TARGET_DIR="$(RUST_PROOF_TARGET)" $(source_python) tools/cargo_test_suites.py \
		--suite e2e::test_eval_suite_fake \
		--suite e2e::test_eval_prepare_fake \
		--suite e2e::test_eval_cancel_resume_fake \
		--suite e2e::test_openlab_overlay::openlab_eval_run_resolves_descriptor_pin_with_fake_runtime \
		--suite test_eval_hub::native_hub_prepare_uses_existing_pipeline_without_a_model_or_score \
		--suite test_eval_hub::native_hub_authored_lock_reselection_retains_original_prepared_and_oracle_bytes \
		--suite test_eval_hub::native_hub_scored_run_resumes_banked_artifacts_with_registry_unavailable \
		--suite test_eval_upload::run_upload_smoke \
		--suite e2e::test_eval_report_compare::resume_hash \
		--test-threads $(TEST_THREADS) -- $(source_python) tools/native_executable_snapshot.py --cargo-test -- cargo test -p aiperf --test e2e $(cargo_flags) --features fake-container-runtime

# Anchored (nonempty exact selection) and serial: the measurement protocol
# interleaves its observer arms inside one test and records wall/CPU/RSS, so
# it must not share the harness with parallel cases; it asserts no real-clock
# bounds, so it is not a quiet-host timing case either.
test-e2e-rust-eval-observe-interference: ## Prove observer off/drained/stalled arms leave identical eval artifacts (anchored, serial)
	$(suite_args_guard)$(proof_target_guard)$(proof_owner) CARGO_TARGET_DIR="$(RUST_PROOF_TARGET)" $(source_python) tools/cargo_test_suites.py --suite e2e::test_eval_observe_interference --test-threads 1 -- $(source_python) tools/native_executable_snapshot.py --cargo-test -- cargo test -p aiperf --test e2e $(cargo_flags) --features fake-container-runtime

test-e2e-rust-eval-docker: ## Execute ignored Docker-backed eval tests (Docker/network required)
	$(call docker_test,$(eval_docker_cases))

test-e2e-rust-eval-replay-docker: ## Execute recorded-agent replay Docker journeys
	$(call docker_test,$(replay_docker_cases))

test-e2e-rust-harbor-docker: ## Execute ignored Harbor Docker acceptance tests
	$(call docker_test,$(harbor_docker_cases))

# Ignored tests that need the locked Python environment `make ci-install`
# provisions (SciPy behind the QMC planner helper, the `aiperf` Python package
# behind the accuracy worker). Anchored exact selectors like every named gate;
# the venv is required, never assumed. The `aiperf plot` PNG e2e cases are not
# here: kaleido needs Chrome/Chromium, which no lane provisions.
python_env_guard = test -x "$(VENV_PYTHON)" || { printf 'Missing %s: run make ci-install first\n' "$(VENV_PYTHON)" >&2; exit 1; };
python_env_vars = AIPERF_TEST_PYTHON="$(abspath $(VENV_PYTHON))" PYTHON="$(abspath $(VENV_PYTHON))"

# One lease-owning command per target, like every other proof recipe: the step
# `exec`s `make`, the recipe `exec`s the driver, so the lease cannot outlive it.
test-ignored-python-env-qmc: ## Execute the ignored SciPy QMC-shim planner tests (ci-install first)
	$(python_env_guard)
	$(suite_args_guard)$(proof_owner) $(python_env_vars) $(source_python) tools/cargo_test_suites.py --suite resolve::planner::tests::real_qmc_shim_matches_pinned_scipy_vectors --suite resolve::planner::tests::real_qmc_shim_accepts_nullable_seed_without_assuming_random_values --suite resolve::planner::tests::real_qmc_shim_preserves_large_seed_and_sobol_dimension_domain --test-threads 1 -- $(CARGO) test -p aiperf-workloads --lib $(cargo_flags)

test-ignored-python-env-accuracy: ## Execute the ignored accuracy-worker source-deletion test (ci-install first)
	$(python_env_guard)
	$(suite_args_guard)$(proof_owner) $(python_env_vars) $(source_python) tools/cargo_test_suites.py --suite runtime_integration::accuracy_cache_worker_roundtrip::private_grading_truth_survives_source_deletion_between_processes --test-threads 1 -- $(CARGO) test -p aiperf-engine --test integration $(cargo_flags) --features test-util

# The round trip drives a built native CLI through AIPERF_NATIVE_PLAYBACK_CLI.
# By default the binary is built first; NATIVE_PLAYBACK_CLI=<path> instead runs
# against an already-built executable (CI passes the hash-verified e2e bundle's
# `aiperf`) and skips that build. It relies on the native-records fixture's hang
# watchdog rather than a tight settle bound.
NATIVE_PLAYBACK_CLI ?=
native_playback_cli = $(if $(strip $(NATIVE_PLAYBACK_CLI)),$(abspath $(NATIVE_PLAYBACK_CLI)),$(abspath $(RUST_TARGET))/$(if $(filter-out dev test,$(PROFILE)),$(PROFILE),debug)/aiperf)
test-ignored-native-playback: ## Execute the ignored native playback CLI round trip (builds aiperf unless NATIVE_PLAYBACK_CLI=<path>)
	$(suite_args_guard)$(if $(strip $(NATIVE_PLAYBACK_CLI)),test -f "$(native_playback_cli)" && test -x "$(native_playback_cli)" || { printf 'NATIVE_PLAYBACK_CLI is not an executable file: %s\n' "$(native_playback_cli)" >&2; exit 1; },$(CARGO) build -p aiperf $(cargo_flags))
	$(suite_args_guard)$(proof_owner) AIPERF_NATIVE_PLAYBACK_CLI="$(native_playback_cli)" $(source_python) tools/cargo_test_suites.py --suite suite_integration::native_records::native_attempt_bundles_round_trip_through_current_native_cli --test-threads 1 -- $(CARGO) test -p aiperf-eval --test integration $(cargo_flags) --features test-util

TIMING_SERIAL_SKIP_QUIET_HOST ?= 0
serial_timing_cases := \
	e2e::test_tuned_raw_timing::tuned_scheduled_single_turn_raw_timing \
	e2e::test_tuned_raw_timing::tuned_distributed_raw_timing_survives_merge \
	e2e::test_tuned_raw_timing::tuned_distributed_multi_turn_raw_timing \
	e2e::test_tuned_raw_timing::tuned_graph_distributed_raw_timing \
	e2e::test_tuned_raw_timing::duration_cutoff_stops_admission_and_drains_slow_streams \
	e2e::test_trailing_usage_chunk_latency::distributed_retained_heartbeat_excludes_trailing_usage_delay \
	e2e::test_trailing_usage_chunk_latency::request_latency_excludes_trailing_usage_chunk_delay \
	e2e::test_new_routes::responses_streaming_raw_records_carry_deltas_and_usage \
	e2e::test_websocket_agentic::agentic_metadata_echo_created_only_completes_with_timing \
	e2e::test_websocket_agentic::agentic_correlation_none_baseline \
	e2e::test_aiperf_trajectory_replay::replay_paces_sessions_on_the_seeded_poisson_schedule \
	e2e::test_aiperf_trajectory_replay::replay_honors_an_injected_logged_gap \
	e2e::test_eval_run_echo::eval_run_parallel_echo_capture_attributes_shared_zero_duration_tools \
	e2e::test_streaming_shadow_replay::relative_time_mode_paces_requests_at_recorded_offsets
quiet_host_cases := \
	e2e::test_tuned_raw_timing::tuned_distributed_multi_turn_raw_timing \

test-e2e-rust-timing-serial: ## Isolate exact timing cases; CI can explicitly skip quiet-host-only cases
	@for case in $(serial_timing_cases); do \
		if [[ "$(TIMING_SERIAL_SKIP_QUIET_HOST)" == 1 && " $(quiet_host_cases) " == *" $$case "* ]]; then \
			printf 'SKIP quiet-host-only %s\n' "$$case"; continue; \
		fi; \
		listed="$$( $(native_test) cargo test -p aiperf --test e2e $(cargo_flags) -- --list --exact "$$case")"; \
		selected="$$(printf '%s\n' "$$listed" | grep -Fxc "$$case: test" || true)"; \
		[[ "$$selected" == 1 ]] || { printf 'Expected exactly one serial timing test for %s; found %s\n%s\n' "$$case" "$$selected" "$$listed" >&2; exit 1; }; \
		ignored="$$( $(native_test) cargo test -p aiperf --test e2e $(cargo_flags) -- --list --ignored --exact "$$case")"; \
		ignored_count="$$(printf '%s\n' "$$ignored" | grep -Fxc "$$case: test" || true)"; \
		[[ "$$ignored_count" == 0 ]] || { printf 'Serial timing test must not be ignored: %s\n%s\n' "$$case" "$$ignored" >&2; exit 1; }; \
		AIPERF_E2E_TIMING_TIER=serial $(native_test) cargo test -p aiperf --test e2e $(cargo_flags) -- --exact "$$case" --test-threads=1 $(TEST_ARGS); \
	done

check-env-vars-docs-rust: check-env-docs ## Check generated native environment docs

check-public-dataset-catalogs: ## Check generated public dataset catalogs
	$(source_python) tools/public_dataset_catalogs.py --check

.PHONY: generate-public-dataset-catalogs generate-env-vars-docs-rust
generate-public-dataset-catalogs: ## Regenerate catalogs using the command named by CI drift errors
	$(source_python) tools/public_dataset_catalogs.py --write

generate-env-vars-docs-rust: generate-rust-env-docs ## Regenerate native environment docs

test-cli-suites-nightly: ## Execute primary PROFILE (debug default) and release-profile fixture pass
	@status=0; \
	CARGO_TARGET_DIR="$(RUST_PROOF_TARGET)" $(source_python) tools/cli_suites_nightly.py run --profile $(if $(filter dev test,$(PROFILE)),debug,$(or $(PROFILE),debug)) --results-dir "$(CLI_SUITES_RESULTS)" $(ARGS) || status=$$?; \
	$(source_python) tools/cli_suites_nightly.py gate --results-dir "$(CLI_SUITES_RESULTS)" || status=$$?; \
	CARGO_TARGET_DIR="$(RUST_PROOF_TARGET)" $(source_python) tools/cli_suites_nightly.py run --profile release --features full,declaration-retention-fixture --only declaration_retention --results-dir "$(CLI_SUITES_RESULTS)-fixture" || status=$$?; \
	$(source_python) tools/cli_suites_nightly.py gate --allow-incomplete --results-dir "$(CLI_SUITES_RESULTS)-fixture" || status=$$?; \
	exit $$status

test-cli-suites-major-release: ## Gate a major PyPI release: declaration fixture pass under the fat-LTO profile
	@status=0; \
	CARGO_TARGET_DIR="$(RUST_PROOF_TARGET)" $(source_python) tools/cli_suites_nightly.py run --profile release_fat_lto --features full,declaration-retention-fixture --only declaration_retention --results-dir "$(CLI_SUITES_RESULTS)-major-release" || status=$$?; \
	$(source_python) tools/cli_suites_nightly.py gate --allow-incomplete --results-dir "$(CLI_SUITES_RESULTS)-major-release" || status=$$?; \
	exit $$status

fmt: ## Format all Rust sources
	$(CARGO) fmt --all

fmt-check: ## Check Rust formatting without modifying files
	$(CARGO) fmt --all -- --check

clippy: ## Lint selected crates and all targets; deny warnings
	$(CARGO) clippy $(selection) --all-targets $(cargo_flags) -- -D warnings

lint: ## Check Rust formatting and Clippy sequentially
	@$(MAKE) fmt-check
	@$(MAKE) clippy

verify: ## Fail-fast local Rust gate: formatting, Clippy, unit tests
	@$(MAKE) fmt-check
	@$(MAKE) clippy
	@$(MAKE) test-lib

ci: ## All-feature Rust gate, source checks, license gate, dry-run and e2e tests
	@$(MAKE) verify ALL_FEATURES=1
	@$(MAKE) check-licenses
	@$(MAKE) test-dry-run ALL_FEATURES=1
	@$(MAKE) test-e2e ALL_FEATURES=1

## Tests and benchmarks
.PHONY: test-dry-run-rust test-e2e-rust prefetch-test-tokenizers check-native-contracts generate-rust-env-docs
# Existing automation entrypoints remain bound to the owning integration suites.
test-dry-run-rust: test-dry-run ## Run native CLI dry-run integration tests

test-e2e-rust: test-e2e ## Run native CLI end-to-end integration tests

# Unit tests are the default; CLI integration suites need an explicitly built CLI.
test: ## Run unit tests (PACKAGE and FILTER supported)
	$(CARGO) test $(selection) --lib $(cargo_flags) $(FILTER) -- $(TEST_ARGS)

test-lib: ## Run selected crate or workspace unit tests
	$(CARGO) test $(selection) --lib $(cargo_flags) $(FILTER) -- $(TEST_ARGS)

# Developer-side fast loop only. `cargo test` runs the workspace's ~10 lib test
# binaries one after another, each on `nproc` threads; cargo-nextest runs every
# test in its own process and schedules across binaries, which is markedly
# faster on a many-crate workspace. The CI gate stays on `cargo test`
# (`test-rust-lib`) so the two never have to agree on scheduling, and this
# target refuses rather than silently falling back to the slower runner.
test-lib-fast: ## Run unit tests with cargo-nextest (faster; requires cargo-nextest)
	@command -v cargo-nextest >/dev/null 2>&1 || { \
		printf '%s\n' 'cargo-nextest is not installed; run: cargo install cargo-nextest --locked' >&2; \
		exit 1; \
	}
	$(CARGO) nextest run $(selection) --lib $(cargo_flags) $(TEST_ARGS)

test-doc: ## Run Rust documentation tests
	$(CARGO) test $(selection) --doc $(cargo_flags) $(FILTER) -- $(TEST_ARGS)

test-dry-run: ## Build the CLI and run socket-free CLI integration tests
	$(proof_owner) $(native_test) cargo test -p aiperf --test dry_run $(cargo_flags) $(FILTER) -- --test-threads=$(TEST_THREADS) $(TEST_ARGS)

# The e2e children run with HF_HUB_OFFLINE=1, so every tokenizer the suite names
# must be resident before the tests start. `tools/prefetch_test_tokenizers.py`
# owns that list, its pin and its download; a cold cache otherwise fails the
# first tokenizer-dependent test with a cache miss, not a product defect.
TRANSFORMERS_REQUIREMENT = $(shell $(PYTHON) tools/prefetch_test_tokenizers.py --print-requirement 2>/dev/null)
TOKENIZER_PREFLIGHT ?= check
PREFETCH_ARGS ?=
prefetch-test-tokenizers: ## Warm the HF tokenizer cache the offline e2e suites need
	@test -n "$(TRANSFORMERS_REQUIREMENT)" || { \
		printf '%s\n' "ERROR: cannot read the transformers requirement from tools/prefetch_test_tokenizers.py (PYTHON=$(PYTHON))" >&2; \
		exit 1; \
	}
	@if command -v $(UV) >/dev/null 2>&1; then \
		$(UV) run --no-project --with "$(TRANSFORMERS_REQUIREMENT)" python tools/prefetch_test_tokenizers.py $(PREFETCH_ARGS); \
	elif $(PYTHON) tools/prefetch_test_tokenizers.py --requirement-satisfied; then \
		$(PYTHON) tools/prefetch_test_tokenizers.py $(PREFETCH_ARGS); \
	elif $(PYTHON) -m pip --version >/dev/null 2>&1; then \
		$(PYTHON) -m pip install "$(TRANSFORMERS_REQUIREMENT)" && $(PYTHON) tools/prefetch_test_tokenizers.py $(PREFETCH_ARGS); \
	else \
		printf '%s\n' "ERROR: uv or $(TRANSFORMERS_REQUIREMENT) is required to warm the tokenizer cache" >&2; \
		exit 1; \
	fi

test-e2e: ## Build the CLI and run product integration tests (run `make prefetch-test-tokenizers` first)
	@if [ "$(TOKENIZER_PREFLIGHT)" != "skip" ]; then \
		$(PYTHON) tools/prefetch_test_tokenizers.py --preflight || { \
			printf '%s\n' "Run 'make prefetch-test-tokenizers' first; the e2e children are offline." "Set TOKENIZER_PREFLIGHT=skip to compile anyway." >&2; \
			exit 1; \
		}; \
	fi
	$(proof_owner) $(native_test) cargo test -p aiperf --test e2e $(cargo_flags) $(FILTER) -- --test-threads=$(TEST_THREADS) $(TEST_ARGS)

test-python: ## Run Python support tests; requires make setup first
	"$(VENV_PYTHON)" -m pytest $(PYTEST_PATHS) $(ARGS)

bench: ## Run Cargo benchmark harnesses (use measure for #[test] measurement loops)
	$(CARGO) bench $(selection) $(cargo_flags) $(if $(strip $(BENCH)),--bench $(BENCH)) $(FILTER) -- $(TEST_ARGS)

.PHONY: measure
measure: PROFILE = release
measure: ## Run an explicit #[test] BENCH serially (release default; use bench for Criterion)
	$(if $(strip $(BENCH)),,$(error Set BENCH to a libtest measurement target; use bench for Criterion))
	$(CARGO) test $(selection) $(cargo_flags) --bench $(BENCH) $(FILTER) -- --nocapture --test-threads=1 $(TEST_ARGS)

bench-check: ## Compile benchmarks without running them
	$(CARGO) bench $(selection) $(cargo_flags) $(if $(strip $(BENCH)),--bench $(BENCH)) --no-run

coverage: ## Produce Rust LCOV coverage (requires cargo-llvm-cov)
	mkdir -p target/llvm-cov
	$(CARGO) llvm-cov $(selection) --lib $(cargo_flags) --lcov --output-path target/llvm-cov/lcov.info

coverage-html: ## Produce an HTML Rust coverage report
	$(CARGO) llvm-cov $(selection) --lib $(cargo_flags) --html

## Documentation and contracts
doc: ## Build rustdoc without dependency documentation
	$(CARGO) doc $(selection) $(cargo_flags) --no-deps

doc-open: ## Build rustdoc and open it in a browser
	$(CARGO) doc $(selection) $(cargo_flags) --no-deps --open

check-core-metadata: ## Gate the resolved Cargo graph for denied direct dependencies of core (needs cargo; offline)
	@metadata="$$(mktemp)" && trap 'rm -f "$$metadata"' EXIT && \
		$(CARGO) metadata --locked --offline --format-version 1 --all-features > "$$metadata" && \
		$(source_python) tools/check_model_metadata.py "$$metadata"

.PHONY: check-phase-preparation
check-phase-preparation: ## Build, lint and doctest aiperf-engine with no optional feature (the engine has no preparation-only feature)
	$(CARGO) build --locked -p aiperf-engine --no-default-features
	$(CARGO) clippy --locked -p aiperf-engine --no-default-features --all-targets -- -D warnings
	$(CARGO) test --locked -p aiperf-engine --no-default-features --doc

.PHONY: check-package-selectors
check-package-selectors: ## Reject stale Cargo package, target, feature, suite, filter and manifest selectors (source only)
	$(source_python) tools/check_package_selectors.py

check-fixture-provenance: ## Check that committed fixtures carry no host path (source only)
	$(source_python) tools/check_fixture_provenance.py

check-licenses: ## Check third-party licenses and banned crates against deny.toml
	@command -v $(CARGO_DENY) >/dev/null 2>&1 || { \
		printf '%s\n' '$(CARGO_DENY) is not installed; run: cargo install cargo-deny@0.20.2 --locked' >&2; \
		exit 1; \
	}
	$(CARGO_DENY) --locked --all-features check licenses bans

check-unused-deps: ## Check for declared-but-unused workspace dependencies (cargo-machete)
	$(CARGO) machete --with-metadata

check-chart-consistency: ## Check Helm chart defaults against the native operator's config defaults
	$(suite_args_guard)$(source_python) tools/cargo_test_suites.py \
		--suite operator::config::tests::helm_chart_values_match_the_operator_defaults \
		--test-threads 1 -- $(CARGO) test -p aiperf-kube --lib operator::config:: $(cargo_flags)

check-vendor-ui-deps: ## Check vendored dashboard assets (source only)
	$(source_python) tools/vendor_ui_deps.py --check

check-crds: ## Check generated Kubernetes CRDs against a built `aiperf --features full` (not source only)
	$(yaml_python) tools/generate_crds.py --check

# `full` enables every `default` feature (through `streaming-s3` for
# `streaming`), so this default-on build selects exactly the feature set the
# wheel's `--no-default-features --features full` selects. The fixture is the
# shipped catalog either way, and keeping the default-on invocation means this
# target shares the build `check-native-contracts` already needs.
#
# The build and the check must agree on where the executable landed: `$(CARGO)`
# honours `CARGO_TARGET_DIR`, so both lines name `$(RUST_TARGET)` and the tool
# resolves the artifact from it (including the platform's executable suffix)
# instead of falling back to `target/debug` and comparing a stale binary.
check-capabilities-full: ## Byte-check the full-feature capability catalog against its fixture (not source only)
	CARGO_TARGET_DIR="$(RUST_TARGET)" $(CARGO) build --locked -p aiperf --features full
	CARGO_TARGET_DIR="$(RUST_TARGET)" $(source_python) tools/check_capabilities_catalog.py

check-native-contracts-source: ## Check native boundary contracts without compiling
	$(source_python) -m json.tool contracts/config/v2/aiperf-config.schema.json >/dev/null
	$(source_python) -m json.tool contracts/runner/v2/benchmark-run.schema.json >/dev/null
	$(source_python) -m json.tool contracts/runner/v2/run-terminal.schema.json >/dev/null

# `check-crds` and `check-capabilities-full` read the capability catalog from
# the built CLI, so they belong here rather than in the source-only target above.
check-native-contracts: ## Verify schemas and native producer/consumer contracts
	@$(MAKE) check-native-contracts-source
	$(CARGO) build --locked -p aiperf --features full
	@$(MAKE) check-crds
	@$(MAKE) check-capabilities-full
	$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite protocol::runner_v2::request::tests::direct_config_required_field_inventory_matches_the_generated_schema -- $(CARGO) test --locked -p aiperf-core --lib
	$(suite_args_guard)$(source_python) tools/cargo_test_suites.py --suite protocol_benchmark_run_schema -- $(CARGO) test --locked -p aiperf-core --test integration
	PYTHONPATH=.:src "$(VENV_PYTHON)" -m pytest --noconftest -o addopts='' tests/unit/kubernetes/test_cr_refs.py

check-config-schema: ## Check Config v2 JSON Schema (may compile Rust generators)
	$(source_python) tools/generate_config_schema.py --check

check-benchmark-run-schema: ## Check BenchmarkRun JSON Schema (may compile Rust generators)
	$(source_python) tools/generate_benchmark_run_schema.py --check

check-env-docs: ## Check native environment variable documentation
	$(source_python) tools/rust_env_docs.py --check

check-cli-docs: ## Check generated CLI documentation (may compile generators)
	$(source_python) tools/rust_cli_docs.py --check

generate-config-schema: ## Regenerate the Config v2 JSON Schema
	$(source_python) tools/generate_config_schema.py

generate-benchmark-run-schema: ## Regenerate the BenchmarkRun JSON Schema
	$(source_python) tools/generate_benchmark_run_schema.py

generate-crds: ## Regenerate Kubernetes CRDs
	$(yaml_python) tools/generate_crds.py

generate-rust-env-docs: ## Regenerate native environment docs from Rust source
	$(source_python) tools/rust_env_docs.py --write

generate-cli-docs: ## Regenerate native CLI documentation
	$(source_python) tools/rust_cli_docs.py --write

add-copyright: ## Add missing headers; pass shell-quoted paths using ARGS
	$(if $(filter-out $@,$(MAKECMDGOALS)),$(error Pass copyright paths using ARGS instead of Make goals))
	$(source_python) tools/add_copyright.py $(ARGS)

## Python support and developer tools
setup: ## Install the locked Python development environment (builds native wheel)
	UV_PROJECT_ENVIRONMENT="$(VENV_PATH)" $(UV) sync --locked --extra dev --python "$(PYTHON_VERSION)"

.PHONY: ci-install ci-install-wheel first-time-setup test-ci integration-tests-ci accuracy-witness-ci kubernetes-tests-ci kubernetes-audit-tests-ci helm-lint helm-template helm-package crd-release

ci-install: setup ## Explicitly provision the locked CI environment

# CI-only install path for jobs that already build the Dockerfile anyway:
# sync the locked dependencies WITHOUT building the project (--no-install-project),
# then install the wheel exported from the Dockerfile `wheel-artifact` stage
# (`docker buildx build --target wheel-artifact --output type=local,dest=$(WHEEL_DIR)`).
# The wheel is `py3-none-manylinux` (bin bindings, no compiled extension), so the
# 3.13-based image build installs on the CI runner's 3.12. It carries the
# production `--features full` binary — a superset of the default-feature binary
# `uv sync` builds in place — matching the artifact the cluster pods run.
ci-install-wheel: ## Provision the locked CI venv from the prebuilt wheel in WHEEL_DIR
	UV_PROJECT_ENVIRONMENT="$(VENV_PATH)" $(UV) sync --locked --extra dev --no-install-project --python "$(PYTHON_VERSION)"
	wheel="$$(ls "$(WHEEL_DIR)"/aiperf-*.whl)" \
		&& $(UV) pip install --python "$(VENV_PYTHON)" --no-deps "$${wheel}"

first-time-setup: setup ## Explicitly provision a development environment

test-ci: ## Run parallel Python unit/UI tests; COV=1 writes coverage.xml
	"$(VENV_PYTHON)" -m pytest tests/unit tests/ui -n $(PYTEST_WORKERS) --dist=worksteal $(if $(filter 1,$(COV)),--cov=src/aiperf --cov-report=xml:coverage.xml --cov-report=term) $(ARGS)

integration-tests-ci: build-mock ## Run the Python integration tier and live recipe/confidence/plot contracts
	AIPERF_MOCK_SERVER_BIN="$(RUST_TARGET)/$(if $(filter-out dev test,$(PROFILE)),$(or $(PROFILE),debug),debug)/aiperf-mock-server" "$(VENV_PYTHON)" -m pytest tests/component_integration \
		tests/integration/kubernetes tests/integration/accuracy tests/integration/plot \
		tests/integration/test_search_recipes.py tests/integration/test_multi_run_confidence.py tests/integration/test_plot_integration.py \
		-m 'integration or component_integration' $(ARGS)

accuracy-witness-ci: ## Run the LCB codegen worker witnesses with the pinned accuracy extra
	UV_PROJECT_ENVIRONMENT="$(VENV_PATH)" $(UV) sync --locked --extra dev --extra accuracy --python "$(PYTHON_VERSION)"
	"$(VENV_PYTHON)" -m pytest tests/component_integration/test_lcb_codegen_worker_e2e.py \
		tests/component_integration/test_codegen_worker_supervisor.py \
		-m component_integration --tb=short $(ARGS)

kubernetes-tests-ci: ## Run Kubernetes integration tests (cluster required)
	# --ignore is load-bearing, not a speed knob: `-m 'not gpu'` deselects GPU
	# tests but pytest still COLLECTS tests/kubernetes/gpu/conftest.py, whose
	# pytest_configure runs a GPU preflight and raises pytest.UsageError on a
	# GPU-less runner — aborting the whole session before a single test runs.
	# The symptom is "collected N items / 1 error", exit 2, "Preflight checks
	# failed". This matches the target's own documented invocation
	# (tests/kubernetes/conftest.py:9) and the repository root Makefile's
	# Python kubernetes-tests-ci target.
	#
	# `not k8s_slow` deselects four classes: TestLargeBenchmarks
	# (tests/kubernetes/test_benchmark.py), TestHelmScaling (test_helm.py),
	# TestOperatorScaling (test_operator.py), and
	# test_high_concurrency_with_multiple_workers (test_scaling.py). No CI
	# target runs them; that root target deselects them too. Named here so a
	# reader knows they are unowned rather than passing.
	K8S_TEST_NODE_CPU_OVERCOMMIT=0 K8S_TEST_OPERATOR_STRICT_PREFLIGHT=1 K8S_TEST_KIND_SIZED_JOB_PODS=true "$(VENV_PYTHON)" -m pytest tests/kubernetes \
		--ignore=tests/kubernetes/gpu \
		--ignore=tests/kubernetes/audit \
		--ignore=tests/kubernetes/chaos \
		--ignore=tests/kubernetes/chaos_aiperf \
		-m 'k8s and not gpu and not k8s_slow and not k8s_audit and not slow' \
		-n 0 -v --tb=long $(ARGS)

kubernetes-audit-tests-ci: ## Run Kubernetes audit tests (cluster required)
	K8S_TEST_NODE_CPU_OVERCOMMIT=0 K8S_TEST_OPERATOR_STRICT_PREFLIGHT=1 K8S_TEST_KIND_SIZED_JOB_PODS=true "$(VENV_PYTHON)" -m pytest tests/kubernetes/audit -m k8s_audit $(ARGS)

# Capacity opt-ins for the 2 vCPU / ~8 GiB ubuntu-latest runner, set by all
# four cluster CI make targets (the base and audit suites above and the two
# chaos suites below); without them each lane hits the failure class the
# chaos lane diagnosed:
# K8S_TEST_NODE_CPU_OVERCOMMIT=0: keep the real CPU admission budget. Faking
# the Node status only races kubelet's capacity rewrite: a chaos run
# admitted a 2000m mock beside fixed tenants, then rejected the operator with
# OutOfcpu (350m requested, 3550m used, 2000m capacity). No test is skipped;
# opted-in fixtures reduce CPU requests instead of inventing node capacity.
# K8S_TEST_OPERATOR_STRICT_PREFLIGHT=1: turn the operator's resource-capacity
# preflight WARN into a fail-fast FAIL when the cluster provably cannot fit
# the job, so a scheduling-capacity regression fails in seconds with a clear
# message instead of hanging at Pending until the test timeout.
# K8S_TEST_KIND_SIZED_JOB_PODS=true: right-size job-pod CPU/memory requests
# and managed Kind mock/JobSet CPU shares for the real 2 vCPU / ~8 GiB node.
# Production requests, limits, security contexts and strict preflight are not
# weakened. These are contended resilience tests, not production performance
# or CPU-isolation proof. See tests/unit/kubernetes/test_kind_sized_job_pods.py
# for the real-budget arithmetic, including two jobs and bootstrap hook pods.
.PHONY: kubernetes-chaos-tests-ci kubernetes-chaos-aiperf-tests-ci
kubernetes-chaos-tests-ci: ## Run Kubernetes chaos tests (dedicated cluster required)
	K8S_TEST_NODE_CPU_OVERCOMMIT=0 K8S_TEST_OPERATOR_STRICT_PREFLIGHT=1 K8S_TEST_KIND_SIZED_JOB_PODS=true "$(VENV_PYTHON)" -m pytest tests/kubernetes/chaos -m k8s $(ARGS)

kubernetes-chaos-aiperf-tests-ci: ## Run unified-API chaos tests (dedicated cluster required)
	K8S_TEST_NODE_CPU_OVERCOMMIT=0 K8S_TEST_OPERATOR_STRICT_PREFLIGHT=1 K8S_TEST_KIND_SIZED_JOB_PODS=true "$(VENV_PYTHON)" -m pytest tests/kubernetes/chaos_aiperf -m k8s $(ARGS)

FERN ?= fern

helm-lint: ## Lint the operator Helm chart
	$(HELM) lint deploy/helm/aiperf-operator

helm-template: ## Render the operator Helm chart to stdout
	$(HELM) template aiperf deploy/helm/aiperf-operator

helm-package: ## Package the operator chart into HELM_DIST_DIR
	mkdir -p "$(HELM_DIST_DIR)"
	$(HELM) package deploy/helm/aiperf-operator --destination "$(HELM_DIST_DIR)"

# Renders the committed CRDs only. Their drift check (`check-crds`) needs a
# built CLI, so it is enforced by the `Native Contracts` workflow on every
# change to its inputs rather than by this render-only target.
crd-release: ## Render the committed CRDs into HELM_DIST_DIR
	mkdir -p "$(HELM_DIST_DIR)"
	$(HELM) template aiperf deploy/helm/aiperf-operator --show-only templates/crd-aiperfjob.yaml > "$(HELM_DIST_DIR)/crd-aiperfjob.yaml"
	$(HELM) template aiperf deploy/helm/aiperf-operator --show-only templates/crd-aiperfsweep.yaml > "$(HELM_DIST_DIR)/crd-aiperfsweep.yaml"

.PHONY: check-ruff-baselined
check-ruff-baselined: ## Enforce baselined Python rules; ARGS optionally selects files
	$(ruff_python) tools/ruff_baselined.py $(ARGS)

python-lint: ## Run Ruff over PY_PATHS without project compilation
	$(RUFF) check $(PY_PATHS)

python-fmt: ## Format Python support sources with Ruff
	$(RUFF) format $(PY_PATHS)

python-fmt-check: ## Check Python formatting without changes
	$(RUFF) format --check $(PY_PATHS)

precommit: ## Run hooks on all files without temporary Git stashing
	cd .. && $(PRE_COMMIT) run --all-files

doctor: ## Show required tools and optional developer utilities
	@for tool in "$(CARGO)" rustc "$(UV)" "$(PYTHON)" git; do command -v "$$tool" || exit 1; done
	@case "$$(uname -s):$$(uname -m)" in Linux:x86_64) command -v clang && command -v mold ;; Linux:aarch64) command -v clang && command -v ld.lld ;; esac
	@$(CARGO) --version
	@rustc --version
	@printf '%s\n' 'Optional: cargo-llvm-cov (coverage), cargo-outdated (dependency report), cargo-deny (license gate; make check-licenses), Docker (container tests).' 'Keep --cfg tokio_unstable when overriding RUSTFLAGS; see .cargo/config.toml.'

fetch: ## Fetch locked Cargo dependencies
	$(CARGO) fetch --locked

metadata: ## Print locked Cargo workspace metadata as JSON
	$(CARGO) metadata --locked --no-deps --format-version 1

tree: ## Show dependency tree for selected crates
	$(CARGO) tree $(selection) --locked $(features) $(CARGO_ARGS)

outdated: ## Report outdated dependencies (requires cargo-outdated)
	$(CARGO) outdated $(selection)

update: ## Update Cargo.lock within manifest constraints (modifies lockfile)
	$(CARGO) update $(if $(strip $(PACKAGE)),-p $(PACKAGE)) $(CARGO_ARGS)

clean: ## Remove Cargo build artifacts (honors CARGO_TARGET_DIR)
	$(CARGO) clean
