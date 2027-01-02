// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Isolated native orchestration for LiveCodeBench Python execution.
//!
//! The payload/test semantics are ported from the Python grader. Execution is an
//! injectable trait; the trusted judge stays in the Rust parent's PID namespace
//! and launches only the candidate inside bubblewrap with no network or
//! workspace mount plus `prlimit` CPU/address-space/process limits.
//!
//! Parity covers the candidate's *execution environment*, not just the payload
//! and comparison logic: the embedded runner reproduces the pinned oracle's
//! `reliability_guard` neutralizations, its module blocks, its environment
//! assignments and its raised integer/string conversion ceiling, so a snippet
//! that raises on the oracle raises here and one that passes there passes here
//! for those behaviours. Parity is scoped to those behaviours, not asserted in
//! general: the isolation substrate is deliberately different and stronger
//! (bubblewrap namespaces with a cleared environment vs lighteval's fork
//! sandbox, which its own source calls "NOT a security sandbox"), so a
//! candidate that can observe the substrate itself may still differ.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::LazyLock;
use std::time::Duration;

use aiperf_core::model::metrics::accuracy::GradingResult;
use async_trait::async_trait;
use base64::Engine;
use flate2::read::ZlibDecoder;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;

use crate::accuracy::Grader;
use crate::accuracy::graders::GraderError;

const PYTHON_RUNNER: &str = r#"
import ast
import builtins
import io
import json
import os
import select
import shutil
import signal
import subprocess
import sys
import time
from decimal import Decimal

IMPORTS = '''from string import *
from re import *
from datetime import *
from collections import *
from heapq import *
from bisect import *
from copy import *
from math import *
from random import *
from statistics import *
from itertools import *
from functools import *
from operator import *
from io import *
from sys import *
from json import *
from builtins import *
from typing import *
import string
import re
import datetime
import collections
import heapq
import bisect
import copy
import math
import random
import statistics
import itertools
import functools
import operator
import io
import sys
import json
sys.setrecursionlimit(50000)
'''

class TimeoutException(Exception):
    pass

def timeout_handler(_signum, _frame):
    raise TimeoutException("alarm went off")

def reliability_guard():
    os.environ["OMP_NUM_THREADS"] = "1"
    # Set at import time by the oracle module (`codegen_metrics.py:49`); a
    # candidate that reads it must see the same value.
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    # The neutralized set is exactly lighteval's `reliability_guard`
    # (`lighteval/tasks/tasks/lcb/codegen_metrics.py:418-494`, pinned 0.13.0):
    # a candidate that calls one of these raises TypeError on the oracle, so
    # leaving any of them callable would let native pass a snippet the oracle
    # fails. `getcwd`/`chdir` are easy to overlook because they read as benign.
    for name in ("kill", "system", "putenv", "remove", "removedirs", "rmdir",
                 "fchdir", "setuid", "fork", "forkpty", "killpg", "rename",
                 "renames", "truncate", "replace", "unlink", "fchmod", "fchown",
                 "chmod", "chown", "chroot", "lchflags", "lchmod", "lchown",
                 "getcwd", "chdir"):
        if hasattr(os, name):
            setattr(os, name, None)
    shutil.rmtree = None
    shutil.move = None
    shutil.chown = None
    subprocess.Popen = None
    builtins.quit = None
    builtins.help = None
    # The oracle runs with `site` loaded, so `builtins.exit` exists and raises
    # SystemExit; it deliberately leaves it callable (`codegen_metrics.py:441`
    # comments the neutralization out). This runner starts with `-S`, where
    # `builtins.exit` does not exist. A bare `exit()` still resolves here
    # because `IMPORTS` does `from sys import *`, but `builtins.exit()` — and
    # anything that inspects `builtins` — would raise AttributeError instead.
    def _exit(code=None):
        raise SystemExit(code)
    builtins.exit = _exit
    # `sys.modules[name] = None` makes a later `import name` raise ImportError
    # ("import of X halted; None in sys.modules"), which is how the oracle
    # blocks these modules. `resource` matters most: it exposes rlimit setters.
    # This is oracle parity, not containment: `del sys.modules[name]` followed
    # by `import name` gets the module back here exactly as it does there. What
    # actually contains the candidate is the bubblewrap namespace, not this
    # list.
    for name in ("ipdb", "joblib", "resource", "psutil", "tkinter"):
        sys.modules[name] = None

def clean_if_name(code):
    try:
        tree = ast.parse(code)
        last = tree.body[-1]
        if isinstance(last, ast.If) and ast.unparse(last.test).strip() == "__name__ == '__main__'":
            code = ast.unparse(tree.body[:-1]) + "\n" + ast.unparse(last.body)
    except Exception:
        pass
    return code

def make_function(code):
    try:
        imports = []
        body = []
        tree = ast.parse(code)
        for statement in tree.body:
            (imports if isinstance(statement, (ast.Import, ast.ImportFrom)) else body).append(statement)
        function = ast.FunctionDef(
            name="wrapped_function",
            args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
            body=body,
            decorator_list=[],
            lineno=1,
            col_offset=0,
        )
        ast.fix_missing_locations(function)
        return IMPORTS + "\n" + ast.unparse(imports) + "\n" + ast.unparse(function)
    except Exception:
        return code

def compile_callable(code, fn_name, timeout):
    signal.alarm(timeout)
    try:
        namespace = {"__name__": "tmp_sol"}
        if fn_name:
            exec(compile(IMPORTS + "\n\n" + code, "<candidate>", "exec"), namespace, namespace)
            owner = namespace["Solution"]() if "class Solution" in code else namespace
            method = getattr(owner, fn_name) if not isinstance(owner, dict) else owner.get(fn_name)
        else:
            exec(compile(make_function(clean_if_name(code)), "<candidate>", "exec"), namespace, namespace)
            method = namespace.get("wrapped_function")
        if method is None:
            raise AttributeError("candidate has no function " + (fn_name or "wrapped_function"))
        return method
    finally:
        signal.alarm(0)

def call_inputs(raw):
    if not isinstance(raw, str):
        raise TypeError("call-based input must be a newline-delimited JSON string")
    return [json.loads(line) for line in raw.split("\n")]

def expected_call_output(raw):
    return json.loads(raw) if isinstance(raw, str) else raw

def run_call_case(method, case):
    prediction = method(*call_inputs(case.get("input")))
    if type(prediction) is tuple:
        prediction = list(prediction)
    return prediction

def stripped_lines(value):
    return [line.strip() for line in str(value).strip().split("\n")]

def decimal_line(value):
    try:
        return [Decimal(item) for item in value.split()]
    except Exception:
        return None

def stdout_equal(actual, expected):
    predicted = stripped_lines(actual)
    expected = stripped_lines(expected)
    if len(predicted) != len(expected):
        return False
    for predicted_line, expected_line in zip(predicted, expected):
        if predicted_line == expected_line:
            continue
        predicted_decimal = decimal_line(predicted_line)
        expected_decimal = decimal_line(expected_line)
        if predicted_decimal is None or expected_decimal is None or predicted_decimal != expected_decimal:
            return False
    return True

def run_stdio_case(method, case):
    raw = case.get("input", "")
    if isinstance(raw, list):
        raw = "\n".join(raw)
    raw = str(raw)
    old_stdin, old_stdout, old_open = sys.stdin, sys.stdout, builtins.open
    capture = io.StringIO()
    # lighteval's call_method appears to patch stdin.read/readline/readlines
    # with argument-ignoring lambdas, but those attribute patches land on the
    # pre-rebinding sys.stdin (decorators enter bottom-up; the StringIO
    # replacement applies last), so the candidate observes real StringIO
    # semantics. Verified empirically against pinned lighteval 0.13.0:
    # read(1) returns one character, readline keeps the newline.
    try:
        sys.stdin = io.StringIO(raw)
        sys.stdout = capture
        builtins.open = lambda *_args, **_kwargs: io.StringIO(raw)
        try:
            method()
        except SystemExit:
            pass
        return capture.getvalue()
    finally:
        sys.stdin, sys.stdout, builtins.open = old_stdin, old_stdout, old_open

def encode_prediction(value):
    # Preserve the Python types that participate in `==`. Plain JSON would turn
    # nested tuples into lists and integer dictionary keys into strings. Tags
    # are arrays rather than sentinel objects, so user dictionaries cannot
    # collide with the encoding. Integers and floats use text to avoid JSON's
    # own coercions; no pickle is accepted by the judge. Refuse subclasses:
    # their str/repr, iteration or equality can differ from the encoded value.
    value_type = type(value)
    if value is None:
        return ["none"]
    if value_type is bool:
        return ["bool", value]
    if value_type is int:
        return ["int", str(value)]
    if value_type is float:
        return ["float", repr(value)]
    if value_type is str:
        return ["str", value]
    if value_type is tuple:
        return ["tuple", [encode_prediction(item) for item in value]]
    if value_type is list:
        return ["list", [encode_prediction(item) for item in value]]
    if value_type is dict:
        return ["dict", [[encode_prediction(key), encode_prediction(item)] for key, item in value.items()]]
    raise TypeError("unsupported prediction type: expected exact NoneType, bool, int, float, str, tuple, list, or dict")

def decode_prediction(value):
    if type(value) is not list or not value or type(value[0]) is not str:
        raise ValueError("malformed prediction value")
    tag = value[0]
    if tag == "none" and len(value) == 1:
        return None
    if tag == "bool" and len(value) == 2 and type(value[1]) is bool:
        return value[1]
    if tag == "int" and len(value) == 2 and type(value[1]) is str:
        decoded = int(value[1])
        if int.__repr__(decoded) != value[1]:
            raise ValueError("noncanonical prediction integer")
        return decoded
    if tag == "float" and len(value) == 2 and type(value[1]) is str:
        decoded = float(value[1])
        if float.__repr__(decoded) != value[1]:
            raise ValueError("noncanonical prediction float")
        return decoded
    if tag == "str" and len(value) == 2 and type(value[1]) is str:
        return value[1]
    if tag in ("tuple", "list") and len(value) == 2 and type(value[1]) is list:
        items = [decode_prediction(item) for item in value[1]]
        return tuple(items) if tag == "tuple" else items
    if tag == "dict" and len(value) == 2 and type(value[1]) is list:
        result = {}
        for entry in value[1]:
            if type(entry) is not list or len(entry) != 2:
                raise ValueError("malformed prediction dictionary entry")
            key = decode_prediction(entry[0])
            if key in result:
                raise ValueError("duplicate prediction dictionary key")
            result[key] = decode_prediction(entry[1])
        return result
    raise ValueError("malformed prediction value")

def emit_line(payload, result_fd):
    # The judge reads only the dedicated result pipe. Raw candidate stdout is
    # discarded, and the Python-level `sys.stdout` the candidate may have
    # rebound is bypassed.
    os.write(result_fd, (json.dumps(payload) + "\n").encode("utf-8"))

def candidate_main(request):
    # This process receives only the snippet, call target, inputs and its result
    # descriptor: expected outputs and the outer verdict tag stay in the judge.
    # Raw fd 1 is not a prediction channel. The descriptor remains inherited by
    # this interpreter, so a deliberately introspective candidate can still
    # discover and write it; the separation prevents raw-stdout injection, not
    # a same-interpreter capability attack. The sandbox is the security boundary.
    code = request["code"]
    fn_name = request.get("fn_name")
    inputs = request["inputs"]
    result_fd = request["result_fd"]
    timeout = max(1, int(request.get("timeout_seconds", 6)))
    try:
        signal.signal(signal.SIGALRM, timeout_handler)
        reliability_guard()
        method = compile_callable(code, fn_name, timeout)
    except BaseException as error:
        # The snippet failed before any case ran (a module-level import the
        # oracle blocks, a syntax error). The oracle reports this as a runner
        # failure with no case index, so it travels on its own channel rather
        # than as a prediction for case 0.
        emit_line({"runner_error": type(error).__name__ + ": " + str(error)}, result_fd)
        os._exit(0)
    for index in range(len(inputs)):
        case = {"input": inputs[index]}
        signal.alarm(timeout)
        try:
            prediction = run_call_case(method, case) if fn_name else run_stdio_case(method, case)
            try:
                emit_line({"index": index, "value": encode_prediction(prediction)}, result_fd)
            except (TypeError, ValueError, RecursionError):
                # Refusal is a supported-type limit, not a claim that arbitrary
                # Python objects cannot compare equal to a JSON expectation.
                # Carry only a closed disposition, never candidate error text.
                emit_line({"index": index, "refusal": "unsupported_prediction"}, result_fd)
        except BaseException as error:
            emit_line({"index": index, "error": type(error).__name__ + ": " + str(error)}, result_fd)
            break
        finally:
            signal.alarm(0)
    os._exit(0)

def parse_prediction(line, total):
    # Only harness records from the dedicated result pipe reach this parser.
    try:
        result = json.loads(line)
    except Exception:
        return None
    if not isinstance(result, dict):
        return None
    if "runner_error" in result:
        if not isinstance(result["runner_error"], str):
            return None
        return -1, {"runner_error": result["runner_error"]}
    index = result.get("index")
    if not isinstance(index, int) or isinstance(index, bool):
        return None
    if index < 0 or index >= total:
        return None
    if "error" in result:
        if not isinstance(result["error"], str):
            return None
        return index, {"error": result["error"]}
    if "refusal" in result:
        if result["refusal"] != "unsupported_prediction":
            return None
        return index, {"refusal": "unsupported_prediction"}
    if "value" in result:
        try:
            value = decode_prediction(result["value"])
        except (TypeError, ValueError, RecursionError):
            return index, {"refusal": "unsupported_prediction"}
        return index, {"value": value}
    return None

def prediction_matches(outcome, case, fn_name):
    if fn_name:
        return outcome["value"] == expected_call_output(case.get("output"))
    return stdout_equal(outcome["value"], case.get("output", ""))

def run_judge(request):
    cases = request["cases"]
    fn_name = request.get("fn_name")
    timeout = max(1, int(request.get("timeout_seconds", 6)))
    result_read_fd, result_write_fd = os.pipe()
    child_request = {
        "role": "candidate",
        "code": request["code"],
        "fn_name": fn_name,
        "inputs": [case.get("input", "") for case in cases],
        "timeout_seconds": timeout,
        "result_fd": result_write_fd,
    }
    try:
        process = subprocess.Popen(
            request["candidate_command"],
            stdin=subprocess.PIPE,
            # Candidate stdout is untrusted chatter, never harness telemetry.
            # Discarding it also prevents an unread pipe from blocking a chatty
            # candidate while the judge drains the separate result pipe.
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            pass_fds=(result_write_fd,),
        )
    except BaseException:
        os.close(result_read_fd)
        os.close(result_write_fd)
        raise
    # Only the candidate retains the write end; closing it here lets result EOF
    # prove candidate exit. The read end was never inherited by the candidate.
    os.close(result_write_fd)
    verdict = None
    try:
        process.stdin.write(json.dumps(child_request).encode("utf-8"))
        process.stdin.close()
        stream = result_read_fd
        buffer = b""
        seen = 0
        deadline = time.monotonic() + (timeout + 1) * max(len(cases), 1) + 5
        while seen < len(cases):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                verdict = {"passed": False, "failed_case": None,
                           "error": "runner: TimeoutException: alarm went off"}
                break
            ready, _, _ = select.select([stream], [], [], remaining)
            if not ready:
                verdict = {"passed": False, "failed_case": None,
                           "error": "runner: TimeoutException: alarm went off"}
                break
            chunk = os.read(stream, 65536)
            if not chunk:
                break
            buffer += chunk
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                parsed = parse_prediction(line, len(cases))
                if parsed is None:
                    continue
                index, outcome = parsed
                if "runner_error" in outcome:
                    verdict = {"passed": False, "failed_case": None,
                               "error": "runner: " + outcome["runner_error"]}
                    break
                if index != seen:
                    # A duplicate or out-of-order prediction is ambiguous;
                    # fail closed rather than guess which one is real.
                    verdict = {"passed": False, "failed_case": seen,
                               "error": "runner: ambiguous prediction"}
                    break
                if "refusal" in outcome:
                    verdict = {"passed": False, "failed_case": index,
                               "refusal": "unsupported_prediction",
                               "error": "unsupported prediction type: expected exact built-in types and canonical encoding"}
                    break
                if "error" in outcome:
                    verdict = {"passed": False, "failed_case": index,
                               "error": outcome["error"]}
                    break
                if not prediction_matches(outcome, cases[index], fn_name):
                    verdict = {"passed": False, "failed_case": index,
                               "error": "output mismatch"}
                    break
                seen += 1
            if verdict is not None:
                break
        if verdict is None:
            if seen == len(cases):
                verdict = {"passed": True, "failed_case": None, "error": None}
            else:
                verdict = {"passed": False, "failed_case": seen,
                           "error": "runner: candidate reported no prediction"}
    finally:
        try:
            os.close(result_read_fd)
        except Exception:
            pass
        try:
            process.kill()
        except Exception:
            pass
        try:
            process.wait(timeout=5)
        except Exception:
            pass
    return verdict

def hide_from_ptrace():
    # The tag and expected outputs live in this judge, outside the candidate's
    # bubblewrap PID namespace. Mark the judge non-dumpable as defense in depth
    # for any same-uid host route to `/proc/<pid>/mem`.
    #
    # Best effort: `PR_SET_DUMPABLE` does not restrict a process running as
    # root, which can read any process's memory regardless. This is not a
    # verified guarantee.
    try:
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        # `prctl` is variadic, so ctypes would pass `arg2` as a 32-bit int and
        # leave the upper half of the register undefined; a non-zero garbage
        # value sets dumpable *on*. Declare the signature before calling.
        libc.prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
        libc.prctl.restype = ctypes.c_int
        libc.prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE = 4
    except Exception:
        pass

def encoded_verdict(nonce, verdict):
    # This private diagnostic must not make the otherwise-valid tagged verdict
    # exceed Rust's 64 KiB retained stdout prefix. JSON's worst-case escaping
    # uses 12 ASCII bytes per Unicode code point; 1024 leaves ample envelope room.
    error = verdict.get("error")
    if type(error) is str and len(error) > 1024:
        verdict = dict(verdict)
        verdict["error"] = error[:1024] + " [diagnostic truncated]"
    return ("\n" + nonce + " " + json.dumps(verdict) + "\n").encode("utf-8")

def judge_main(request):
    nonce = request["nonce"]
    hide_from_ptrace()
    try:
        verdict = run_judge(request)
    except BaseException as error:
        verdict = {"passed": False, "failed_case": None,
                   "error": "runner: " + type(error).__name__ + ": " + str(error)}
    # The tag never leaves this process: the candidate runs in a separate
    # interpreter that is never sent it, so this is the only tagged line on fd 1
    # and the candidate cannot write one. The leading newline terminates any
    # unterminated line left behind, so noise cannot swallow the verdict.
    os.write(1, encoded_verdict(nonce, verdict))

try:
    # lighteval raises the CPython integer/string conversion ceiling to 50000
    # digits at module import (`codegen_metrics.py:44-47`, pinned 0.13.0), and
    # both processes must apply it before parsing: CPython applies the same
    # ceiling inside `json`, so a test case carrying a very large integer
    # literal (a call-based expected output, say) parses on the oracle and would
    # raise ValueError here. Guarded like the oracle's own copy so a pre-3.11
    # interpreter still runs (it simply keeps its default).
    try:
        sys.set_int_max_str_digits(50000)
    except AttributeError:
        pass
    request = json.load(sys.stdin)
except BaseException:
    # A request that never parsed carries no tag, so nothing is emitted and the
    # parent fails closed on the missing verdict.
    sys.exit(0)

if request.get("role") == "candidate":
    candidate_main(request)
else:
    judge_main(request)
"#;

/// One public or private code-execution test case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CodeTestCase {
    /// Serialized stdin or function arguments.
    pub input: Value,
    /// Expected stdout or return value.
    pub output: Value,
}

/// Fully decoded execution request.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CodeExecutionRequest {
    /// Extracted Python candidate.
    pub code: String,
    /// Public plus private test cases.
    pub cases: Vec<CodeTestCase>,
    /// Function name for call-based problems; absent for stdin/stdout problems.
    pub fn_name: Option<String>,
}

/// Allowlisted execution refusals safe to disclose in persistent grade artifacts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CodeExecutionRefusal {
    /// A prediction is outside the exact built-in type/canonical encoding subset.
    UnsupportedPrediction,
}

/// Result returned by a code-execution backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeExecutionOutcome {
    /// Whether every test passed.
    pub passed: bool,
    /// First failing case, when reported.
    pub failed_case: Option<usize>,
    /// Typed refusal rendered as fixed public text, independently of diagnostics.
    pub refusal: Option<CodeExecutionRefusal>,
    /// Backend/candidate diagnostic; never forwarded as a refusal explanation.
    pub diagnostic: Option<String>,
}

/// Isolation backend seam for code-generation graders.
#[async_trait(?Send)]
pub trait CodeExecutor {
    /// Validate backend prerequisites before a run begins.
    fn check_available(&self) -> Result<(), GraderError>;
    /// Execute one candidate against all decoded cases.
    async fn execute(
        &self,
        request: &CodeExecutionRequest,
    ) -> Result<CodeExecutionOutcome, GraderError>;
}

/// Linux bubblewrap + prlimit Python execution backend.
#[derive(Debug, Clone)]
pub struct BubblewrapPythonExecutor {
    bubblewrap: PathBuf,
    prlimit: PathBuf,
    python: PathBuf,
    timeout: Duration,
    address_space_bytes: u64,
}

impl BubblewrapPythonExecutor {
    /// Builds the standard no-network, no-workspace sandbox.
    pub fn new() -> Self {
        Self {
            bubblewrap: PathBuf::from("/usr/bin/bwrap"),
            prlimit: PathBuf::from("/usr/bin/prlimit"),
            python: PathBuf::from("/usr/bin/python3"),
            timeout: Duration::from_secs(6),
            address_space_bytes: 512 * 1024 * 1024,
        }
    }

    /// Overrides the per-test timeout; the enclosing wall limit scales with case count.
    #[cfg(any(test, feature = "test-util"))]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Replaces the bubblewrap, prlimit and Python executables, so resource
    /// tests can stand a fixture in for the judge's outer launcher.
    #[cfg(feature = "test-util")]
    #[doc(hidden)]
    pub fn with_tool_paths(
        mut self,
        bubblewrap: PathBuf,
        prlimit: PathBuf,
        python: PathBuf,
    ) -> Self {
        self.bubblewrap = bubblewrap;
        self.prlimit = prlimit;
        self.python = python;
        self
    }

    fn resource_command(&self, case_count: usize) -> Result<Command, GraderError> {
        #[cfg(target_os = "linux")]
        let process_limit = {
            let mut inherited = libc::rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };
            // SAFETY: inherited is a valid, writable rlimit for this resource.
            if unsafe { libc::getrlimit(libc::RLIMIT_NPROC, &mut inherited) } != 0 {
                return Err(GraderError::GraderExecution(format!(
                    "reading inherited process limit: {}",
                    std::io::Error::last_os_error()
                )));
            }
            inherited.rlim_max.min(65_536)
        };
        #[cfg(not(target_os = "linux"))]
        let process_limit = 65_536;
        let per_case_seconds = self.timeout.as_secs().max(1);
        let cpu_seconds = per_case_seconds
            .saturating_add(1)
            .saturating_mul(case_count.max(1) as u64)
            .saturating_add(5);
        let mut command = Command::new(&self.prlimit);
        command
            .arg(format!("--as={}", self.address_space_bytes))
            .arg(format!("--cpu={cpu_seconds}"))
            // RLIMIT_NPROC is charged against the host UID, including processes
            // outside a container's PID namespace. A low-looking value can make
            // bubblewrap itself fail before isolation on shared CI hosts. Never
            // raise an inherited hard limit: unprivileged prlimit would refuse
            // before starting bubblewrap, turning every grade into a false zero.
            .arg(format!("--nproc={process_limit}"))
            .arg("--nofile=128")
            .arg("--");
        Ok(command)
    }

    fn command(&self, case_count: usize) -> Result<Command, GraderError> {
        let mut command = self.resource_command(case_count)?;
        command.arg(&self.bubblewrap).args([
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--ro-bind",
            "/usr",
            "/usr",
        ]);
        for path in ["/lib", "/lib64", "/etc"] {
            if Path::new(path).exists() {
                command.args(["--ro-bind", path, path]);
            }
        }
        command
            .args([
                "--proc",
                "/proc",
                "--dev",
                "/dev",
                "--tmpfs",
                "/tmp",
                "--chdir",
                "/tmp",
                "--clearenv",
                "--setenv",
                "PATH",
                "/usr/bin",
            ])
            .arg(&self.python)
            .args(["-I", "-S", "-c", PYTHON_RUNNER]);
        Ok(command)
    }
}

impl Default for BubblewrapPythonExecutor {
    fn default() -> Self {
        Self::new()
    }
}

/// Name of the environment variable overriding the wall-clock ceiling for one
/// LiveCodeBench grade.
///
/// @env type: f64 (seconds, > 0)
/// @env default: const
/// @env description: Client-side wall-clock ceiling in seconds for one LiveCodeBench grade. Unset, unparseable, or non-positive values fall back to the Python default. Read once per process and cached.
pub const ACCURACY_LCB_GRADE_TIMEOUT_MAX_S_ENV: &str = "AIPERF_ACCURACY_LCB_GRADE_TIMEOUT_MAX_S";
const DEFAULT_ACCURACY_LCB_GRADE_TIMEOUT_MAX_S: f64 = 300.0;

/// Client-side wall-clock ceiling for one LiveCodeBench grade.
///
/// Mirrors the oracle's `_derive_grade_timeout`:
/// lighteval caps a problem at `(6 + 1) * num_cases + 5` seconds internally, so
/// this adds a 30s margin and hard-caps the result so one wedged execution
/// cannot stall the run without firing on merely slow ones. The cap is
/// configurable via `AIPERF_ACCURACY_LCB_GRADE_TIMEOUT_MAX_S`, matching the
/// Python default.
static GRADE_TIMEOUT_MAX_S: LazyLock<f64> = LazyLock::new(grade_timeout_max_s_from_environment);

/// Reads and parses [`ACCURACY_LCB_GRADE_TIMEOUT_MAX_S_ENV`] without caching,
/// so unit tests can exercise it directly; [`GRADE_TIMEOUT_MAX_S`] caches this
/// behind a `LazyLock` on the hot path.
fn grade_timeout_max_s_from_environment() -> f64 {
    aiperf_core::env::read_raw(ACCURACY_LCB_GRADE_TIMEOUT_MAX_S_ENV)
        .ok()
        .flatten()
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|value| *value > 0.0)
        .unwrap_or(DEFAULT_ACCURACY_LCB_GRADE_TIMEOUT_MAX_S)
}

fn derive_grade_timeout(num_cases: usize) -> Duration {
    let raw_seconds = 7.0 * num_cases.max(1) as f64 + 5.0 + 30.0;
    Duration::from_secs_f64(raw_seconds.min(*GRADE_TIMEOUT_MAX_S))
}

#[derive(Debug, Deserialize)]
struct RunnerResponse {
    passed: bool,
    failed_case: Option<usize>,
    refusal: Option<CodeExecutionRefusal>,
    error: Option<String>,
}

/// A per-execution tag that separates the judge's verdict from anything else
/// on fd 1.
///
/// The graded code runs in a separate interpreter (the *candidate* process)
/// that is never sent this tag, so it cannot write a tagged line; the judge
/// process — which never executes candidate code — is the only writer. The tag
/// is generated here, in the Rust parent, and reaches the judge on stdin. The
/// judge prefixes its verdict line with it and this side reads only a tagged
/// line, so even a candidate that could reach the judge's stdout would still
/// fail to produce a verdict.
///
/// `RandomState` is seeded from the OS on first use, and each instance mixes in
/// a per-thread counter, so successive executions get distinct tags. The
/// candidate process cannot read this process's memory, and the tag is not
/// forwarded to it.
fn execution_nonce() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};

    let mut first = RandomState::new().build_hasher();
    first.write_u8(0);
    let mut second = RandomState::new().build_hasher();
    second.write_u8(1);
    format!("{:016x}{:016x}", first.finish(), second.finish())
}

/// Reads the judge's tagged verdict out of its stdout.
///
/// Exactly one line may carry the tag; zero means the judge never reported (a
/// request that failed to parse) and more than one means the tag leaked, which
/// is treated as a failure rather than a guess. Untagged lines are ignored.
fn parse_runner_response(stdout: &[u8], nonce: &str) -> Result<RunnerResponse, GraderError> {
    let text = String::from_utf8_lossy(stdout);
    let prefix = format!("{nonce} ");
    let mut tagged = text
        .lines()
        .filter_map(|line| line.strip_prefix(prefix.as_str()));
    let Some(payload) = tagged.next() else {
        return Err(GraderError::GraderExecution(
            "isolated Python reported no verdict".to_string(),
        ));
    };
    if tagged.next().is_some() {
        return Err(GraderError::GraderExecution(
            "isolated Python reported more than one verdict".to_string(),
        ));
    }
    // Captured bytes and serde diagnostics may contain candidate error text.
    // Only the fixed protocol category is safe for persistent grade artifacts.
    serde_json::from_str(payload).map_err(|_| {
        GraderError::GraderExecution("decoding isolated Python response failed".to_string())
    })
}

const RUNNER_OUTPUT_CAPTURE_LIMIT: usize = 64 * 1024;

/// Drains a runner stream to EOF while retaining only a bounded diagnostic
/// prefix. Continuing past the cap prevents a verbose child from blocking on a
/// full pipe without allowing its output to grow the judge parent's memory.
async fn read_runner_output<R>(mut output: R) -> std::io::Result<Vec<u8>>
where
    R: tokio::io::AsyncRead + Unpin,
{
    let mut retained = Vec::new();
    let mut buffer = [0u8; 8192];
    loop {
        let read = output.read(&mut buffer).await?;
        if read == 0 {
            return Ok(retained);
        }
        let remaining = RUNNER_OUTPUT_CAPTURE_LIMIT.saturating_sub(retained.len());
        let keep = remaining.min(read);
        retained.extend_from_slice(&buffer[..keep]);
    }
}

#[async_trait(?Send)]
impl CodeExecutor for BubblewrapPythonExecutor {
    fn check_available(&self) -> Result<(), GraderError> {
        for (name, path) in [
            ("bubblewrap", &self.bubblewrap),
            ("prlimit", &self.prlimit),
            ("python", &self.python),
        ] {
            if !path.is_file() {
                return Err(GraderError::GraderExecution(format!(
                    "code-execution backend requires {name} at {}",
                    path.display()
                )));
            }
        }
        Ok(())
    }

    async fn execute(
        &self,
        request: &CodeExecutionRequest,
    ) -> Result<CodeExecutionOutcome, GraderError> {
        self.check_available()?;
        let nonce = execution_nonce();
        let candidate_command = {
            let command = self.command(request.cases.len())?;
            std::iter::once(command.as_std().get_program())
                .chain(command.as_std().get_args())
                .map(|argument| {
                    argument.to_str().map(str::to_owned).ok_or_else(|| {
                        GraderError::GraderExecution(
                            "candidate command is not valid UTF-8".to_string(),
                        )
                    })
                })
                .collect::<Result<Vec<_>, _>>()?
        };
        let input = serde_json::to_vec(&serde_json::json!({
            "code": request.code,
            "cases": request.cases,
            "fn_name": request.fn_name,
            "timeout_seconds": self.timeout.as_secs().max(1),
            "nonce": nonce,
            // The judge and expected outputs stay outside bubblewrap. The judge
            // launches the candidate through this sandboxed argv (which embeds
            // the same runner script); the candidate's child request contains
            // neither expected outputs nor the nonce.
            "candidate_command": candidate_command,
        }))
        .map_err(|error| {
            GraderError::GraderExecution(format!("serializing code execution request: {error}"))
        })?;
        // The trusted judge retains the same prlimit envelope but runs in the
        // Rust parent's PID namespace. Its stdout/stderr are drained
        // concurrently below while the request write and child wait share the
        // existing whole-grade wall deadline.
        let mut command = self.resource_command(request.cases.len())?;
        command
            .arg(&self.python)
            .args(["-I", "-S", "-c", PYTHON_RUNNER]);
        command
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);
        let mut child = command.spawn().map_err(|error| {
            GraderError::GraderExecution(format!("spawning isolated Python: {error}"))
        })?;
        let mut stdin = child.stdin.take().ok_or_else(|| {
            GraderError::GraderExecution("isolated Python had no stdin pipe".to_string())
        })?;
        let stdout = child.stdout.take().ok_or_else(|| {
            GraderError::GraderExecution("isolated Python had no stdout pipe".to_string())
        })?;
        let stderr = child.stderr.take().ok_or_else(|| {
            GraderError::GraderExecution("isolated Python had no stderr pipe".to_string())
        })?;
        let stdout_task = tokio::spawn(read_runner_output(stdout));
        let stderr_task = tokio::spawn(read_runner_output(stderr));
        let wall_timeout = derive_grade_timeout(request.cases.len());
        let outcome = tokio::time::timeout(wall_timeout, async {
            stdin
                .write_all(&input)
                .await
                .map_err(|error| format!("writing isolated Python input: {error}"))?;
            drop(stdin);
            child
                .wait()
                .await
                .map_err(|error| format!("waiting for isolated Python: {error}"))
        })
        .await;
        let outcome = outcome.unwrap_or_else(|_| {
            Err(format!(
                "isolated candidate exceeded {wall_timeout:?} wall timeout"
            ))
        });
        let status = match outcome {
            Ok(status) => status,
            Err(error) => {
                // A write/wait failure and the wall timeout share one custody:
                // the judge may still be alive and must not outlive this
                // execute, so kill and reap it before reporting either.
                let reap_result = child.kill().await;
                stdout_task.abort();
                stderr_task.abort();
                let _ = stdout_task.await;
                let _ = stderr_task.await;
                return Err(GraderError::GraderExecution(match reap_result {
                    Ok(()) => error,
                    Err(reap_error) => {
                        format!("{error}; killing/reaping the isolated judge failed: {reap_error}")
                    }
                }));
            }
        };
        let stdout = match stdout_task.await {
            Ok(Ok(bytes)) => bytes,
            Ok(Err(error)) => {
                return Err(GraderError::GraderExecution(format!(
                    "reading isolated Python stdout: {error}"
                )));
            }
            Err(error) => {
                return Err(GraderError::GraderExecution(format!(
                    "joining isolated Python stdout reader: {error}"
                )));
            }
        };
        let stderr = match stderr_task.await {
            Ok(Ok(bytes)) => bytes,
            Ok(Err(error)) => {
                return Err(GraderError::GraderExecution(format!(
                    "reading isolated Python stderr: {error}"
                )));
            }
            Err(error) => {
                return Err(GraderError::GraderExecution(format!(
                    "joining isolated Python stderr reader: {error}"
                )));
            }
        };
        if !status.success() {
            return Err(GraderError::GraderExecution(format!(
                "isolated Python exited {}: {}",
                status,
                truncate(&String::from_utf8_lossy(&stderr), 1_000)
            )));
        }
        let response = parse_runner_response(&stdout, &nonce)?;
        Ok(CodeExecutionOutcome {
            passed: response.passed,
            failed_case: response.failed_case,
            refusal: response.refusal,
            diagnostic: response.error,
        })
    }
}

/// LiveCodeBench pass@1 grader over an injected isolation backend.
pub struct CodeExecutionGrader {
    executor: Rc<dyn CodeExecutor>,
}

impl CodeExecutionGrader {
    /// Builds a grader with an explicit execution backend.
    pub fn new(executor: Rc<dyn CodeExecutor>) -> Self {
        Self { executor }
    }

    /// Builds the standard Linux bubblewrap-backed grader.
    pub fn bubblewrap() -> Self {
        Self::new(Rc::new(BubblewrapPythonExecutor::new()))
    }

    /// Checks isolation prerequisites for CLI preflight.
    pub fn check_available(&self) -> Result<(), GraderError> {
        self.executor.check_available()
    }

    /// Extracts the contents between the final pair of fence-bearing lines.
    ///
    /// This is byte-equivalent to Lighteval's `extract_code` for
    /// newline-delimited model output; the fence language is deliberately not
    /// restricted because the reference does not restrict it.
    pub fn extract_code(&self, response_text: &str) -> String {
        let lines = response_text.split('\n').collect::<Vec<_>>();
        let fences = lines
            .iter()
            .enumerate()
            .filter_map(|(index, line)| line.contains("```").then_some(index))
            .collect::<Vec<_>>();
        if fences.len() < 2 {
            return String::new();
        }
        lines[fences[fences.len() - 2] + 1..fences[fences.len() - 1]].join("\n")
    }
}

impl Default for CodeExecutionGrader {
    fn default() -> Self {
        Self::bubblewrap()
    }
}

#[async_trait(?Send)]
impl Grader for CodeExecutionGrader {
    fn name(&self) -> &'static str {
        "code-execution"
    }

    fn export_name(&self) -> &'static str {
        "code_execution"
    }

    fn check_available(&self) -> Result<(), GraderError> {
        self.executor.check_available()
    }

    async fn grade(
        &self,
        response_text: &str,
        ground_truth: &str,
    ) -> Result<GradingResult, GraderError> {
        // Validate the ground-truth payload before the empty-snippet
        // short-circuit: the oracle's `grade` parses and decodes
        // `ground_truth` first, so a response with no code block AND a
        // malformed payload reports the payload failure rather than the
        // no-code outcome (`grade`).
        let payload: Value = match serde_json::from_str(ground_truth) {
            Ok(payload) => payload,
            Err(error) => {
                return Ok(grading_failure(
                    &format!("ground truth is not JSON: {error}"),
                    response_text,
                ));
            }
        };
        let (cases, function) = match decode_payload(&payload) {
            Ok(decoded) => decoded,
            Err(error) => return Ok(grading_failure(&error.to_string(), response_text)),
        };
        let code = self.extract_code(response_text);
        if code.is_empty() {
            // Byte-identical to the Python grader's no-code path.
            return Ok(GradingResult {
                correct: false,
                unparsed: true,
                confidence: Some(0.0),
                extracted: Some(String::new()),
                ground_truth: Some("<lcb test cases>".to_string()),
                reasoning: Some(
                    "lighteval codegen_metrics pass@1=0.000 (snippet length=0) \
                     (no code block extracted)"
                        .to_string(),
                ),
            });
        }
        let request = CodeExecutionRequest {
            code: code.clone(),
            cases,
            fn_name: function,
        };
        let outcome = match self.executor.execute(&request).await {
            Ok(outcome) => outcome,
            Err(error) => return Ok(grading_failure(&error.to_string(), response_text)),
        };
        if let Some(CodeExecutionRefusal::UnsupportedPrediction) = outcome.refusal {
            // A supported-type refusal is not an ordinary wrong answer. Keep
            // the persisted explanation fixed: diagnostics are candidate-owned
            // and may contain private data or arbitrary error text.
            return Ok(grading_failure(
                "unsupported prediction type or encoding",
                response_text,
            ));
        }
        // Ordinary outcomes remain byte-identical to the Python grader
        // (lighteval `codegen_metrics`): binary pass@1 formatted `.3f`, with
        // extracted code's character count and no backend diagnostic suffix.
        Ok(GradingResult {
            correct: outcome.passed,
            unparsed: false,
            confidence: Some(if outcome.passed { 1.0 } else { 0.0 }),
            extracted: Some(code.clone()),
            ground_truth: Some("<lcb test cases>".to_string()),
            reasoning: Some(format!(
                "lighteval codegen_metrics pass@1={} (snippet length={})",
                if outcome.passed { "1.000" } else { "0.000" },
                code.chars().count()
            )),
        })
    }
}

fn decode_payload(payload: &Value) -> Result<(Vec<CodeTestCase>, Option<String>), GraderError> {
    let object = payload.as_object().ok_or_else(|| {
        GraderError::GraderExecution("LCB ground truth must be a JSON object".to_string())
    })?;
    let mut cases = parse_cases(object.get("public_test_cases"), false)?;
    cases.extend(parse_cases(object.get("private_test_cases"), true)?);
    if cases.is_empty() {
        return Err(GraderError::GraderExecution(
            "LCB payload has no public or private test cases".to_string(),
        ));
    }
    let metadata = object.get("metadata").cloned().unwrap_or(Value::Null);
    let metadata = match metadata {
        // A non-empty metadata string that is not valid JSON fails the grade
        // on the oracle (`orjson.loads` raises inside `_payload_to_test_cases`,
        // surfaced as a "malformed test cases" grading failure); it must not be
        // silently ignored here.
        Value::String(text) if !text.is_empty() => serde_json::from_str(&text)
            .map_err(|error| GraderError::GraderExecution(format!("decoding metadata: {error}")))?,
        value => value,
    };
    let function = metadata
        .as_object()
        .and_then(|metadata| metadata.get("func_name"))
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .map(str::to_string);
    Ok((cases, function))
}

fn parse_cases(
    value: Option<&Value>,
    encoded_private: bool,
) -> Result<Vec<CodeTestCase>, GraderError> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    let decoded = match value {
        Value::Null => return Ok(Vec::new()),
        Value::Array(_) => value.clone(),
        Value::String(text) if text.is_empty() => return Ok(Vec::new()),
        Value::String(text) => {
            if encoded_private {
                decode_private_blob(text)
                    .or_else(|_| serde_json::from_str(text))
                    .map_err(|error| {
                        GraderError::GraderExecution(format!(
                            "decoding private test cases: {error}"
                        ))
                    })?
            } else {
                serde_json::from_str(text).map_err(|error| {
                    GraderError::GraderExecution(format!("decoding public test cases: {error}"))
                })?
            }
        }
        _ => {
            return Err(GraderError::GraderExecution(
                "LCB test cases must be an array or JSON/encoded string".to_string(),
            ));
        }
    };
    serde_json::from_value(decoded).map_err(|error| {
        GraderError::GraderExecution(format!("validating LCB test cases: {error}"))
    })
}

/// Decodes LCB's `private_test_cases` upstream encoding: base64 -> zlib ->
/// pickle -> JSON.
///
/// Scope: upstream LCB release blobs are produced with CPython's default
/// pickle protocol (4/5), whose string payloads are SHORT_BINUNICODE /
/// BINUNICODE(8). Protocol-0 text pickles (UNICODE `V` opcode, possibly
/// raw-unicode-escaped) are accepted by the oracle's `pickle.loads` but are
/// deliberately NOT decoded here — the walker bails and the grade fails
/// closed. That is a recorded, accepted divergence on encodings the pinned
/// dataset never carries.
///
/// Parity target: `lighteval.tasks.tasks.lcb.codegen_metrics
/// .translate_private_test_cases`, which is exactly
/// `json.loads(pickle.loads(zlib.decompress(base64.b64decode(encoded))))` —
/// i.e. the pickled payload is always a single top-level Python `str`, never
/// a list/dict/tuple or any other container. `pickled_unicode` therefore
/// accepts only the exact bare-string opcode sequence, CPython's memo trailer
/// and a final `STOP`; it never builds a general pickle-to-JSON walker.
/// The Rust implementation does not depend on lighteval or execute arbitrary
/// pickle opcodes; its restricted decoder follows the documented shape of
/// `translate_private_test_cases`'s payload.
fn decode_private_blob(text: &str) -> Result<Value, serde_json::Error> {
    let compressed = base64::engine::general_purpose::STANDARD
        .decode(text)
        .map_err(|error| json_error(error.to_string()))?;
    let mut pickle = Vec::new();
    ZlibDecoder::new(compressed.as_slice())
        .read_to_end(&mut pickle)
        .map_err(|error| json_error(error.to_string()))?;
    let json =
        pickled_unicode(&pickle).ok_or_else(|| json_error("pickle contains no Unicode string"))?;
    serde_json::from_str(json)
}

/// Decodes exactly one top-level `SHORT_BINUNICODE`/`BINUNICODE`/
/// `BINUNICODE8`, optionally preceded by `PROTO`/`FRAME` and followed only by
/// CPython's memo bookkeeping and a final `STOP`. Containers, additional
/// values, trailing bytes and every other opcode fail closed. This accepts the
/// bare-string protocol 1-5 shapes emitted by `pickle.dumps(str)` without
/// interpreting a general pickle or scanning payload bytes for magic opcodes.
fn pickled_unicode(pickle: &[u8]) -> Option<&str> {
    let mut cursor = 0usize;
    loop {
        match *pickle.get(cursor)? {
            0x80 => {
                // PROTO versions outside the documented 1-5 subset are not
                // evidence of a supported bare-string encoding.
                if !matches!(*pickle.get(cursor.checked_add(1)?)?, 1..=5) {
                    return None;
                }
                cursor = cursor.checked_add(2)?;
            }
            0x95 => cursor = cursor.checked_add(9)?, // FRAME + eight-byte length
            _ => break,
        }
    }

    let opcode = *pickle.get(cursor)?;
    cursor = cursor.checked_add(1)?;
    let (len_bytes, length) = match opcode {
        // SHORT_BINUNICODE
        0x8c => (1, *pickle.get(cursor)? as usize),
        // BINUNICODE
        b'X' => (
            4,
            u32::from_le_bytes(pickle.get(cursor..cursor + 4)?.try_into().ok()?) as usize,
        ),
        // BINUNICODE8
        0x8d => (
            8,
            usize::try_from(u64::from_le_bytes(
                pickle.get(cursor..cursor + 8)?.try_into().ok()?,
            ))
            .ok()?,
        ),
        _ => return None, // includes every container opcode
    };
    let start = cursor.checked_add(len_bytes)?;
    let end = start.checked_add(length)?;
    let json = std::str::from_utf8(pickle.get(start..end)?).ok()?;
    cursor = end;

    loop {
        match *pickle.get(cursor)? {
            0x94 => cursor = cursor.checked_add(1)?, // MEMOIZE
            b'q' => cursor = cursor.checked_add(2)?, // BINPUT + one-byte index
            b'r' => cursor = cursor.checked_add(5)?, // LONG_BINPUT + four-byte index
            b'.' => return (cursor + 1 == pickle.len()).then_some(json),
            _ => return None,
        }
    }
}

fn json_error(message: impl Into<String>) -> serde_json::Error {
    <serde_json::Error as serde::de::Error>::custom(message.into())
}

fn grading_failure(reason: &str, response_text: &str) -> GradingResult {
    GradingResult {
        correct: false,
        unparsed: true,
        confidence: Some(0.0),
        // The oracle reports the raw response on failure paths
        // (`response_text.strip()[:200]`), not the extracted snippet, and the
        // field is always present — possibly as the empty string. Python's
        // strip also removes the four ASCII information separators, so use the
        // shared CPython-semantics helper rather than `str::trim`.
        extracted: Some(truncate(super::pystr::strip(response_text), 200)),
        ground_truth: Some("<lcb test cases>".to_string()),
        reasoning: Some(format!("LCB grader failed: {reason}")),
    }
}

fn truncate(value: &str, max_chars: usize) -> String {
    value.chars().take(max_chars).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn process_limit_respects_inherited_hard_ceiling() {
        if crate::accuracy::graders::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::process_limit_respects_inherited_hard_ceiling"
            ),
            &[],
        ) {
            return;
        }
        // Just below the executor cap, but high enough not to exhaust the host
        // UID's existing threads on shared development machines.
        let mut ceiling = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: ceiling is a valid writable rlimit.
        assert_eq!(
            unsafe { libc::getrlimit(libc::RLIMIT_NPROC, &mut ceiling) },
            0
        );
        ceiling.rlim_max = ceiling.rlim_max.min(65_535);
        ceiling.rlim_cur = ceiling.rlim_max;
        // SAFETY: this isolated test child owns its process limits; ceiling is
        // a valid rlimit and no other tests run in this process.
        assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_NPROC, &ceiling) }, 0);
        let executor = BubblewrapPythonExecutor::new();
        let command = executor.command(1).unwrap();
        let limits: Vec<_> = command
            .as_std()
            .get_args()
            .take_while(|arg| *arg != "--")
            .collect();
        let expected = format!("--nproc={}", ceiling.rlim_max);
        assert!(limits.contains(&std::ffi::OsStr::new(&expected)));
        // Exercise the production prlimit prefix without needing namespaces.
        // This sentinel is never used to execute a model-supplied candidate.
        let output = std::process::Command::new(&executor.prlimit)
            .args(limits)
            .args(["--", "/usr/bin/true"])
            .output()
            .unwrap();
        assert!(output.status.success(), "{:?}", output);
    }

    #[test]
    fn decodes_plain_and_upstream_encoded_private_cases() {
        let encoded = "eJxrYJmqxAABPXLR1UqZeQWlJUpWSoYxeUo6SvmlJVCuUm3sFD0A934MFQ==";
        let decoded = decode_private_blob(encoded).unwrap();
        assert_eq!(decoded[0]["input"], "1\n");
        assert_eq!(decoded[0]["output"], "1");
        let plain = parse_cases(
            Some(&serde_json::json!([{"input":"x","output":"y"}])),
            false,
        )
        .unwrap();
        assert_eq!(plain.len(), 1);
    }

    /// Realistic multi-opcode pickle blob: a 30-case, ~1KB JSON payload
    /// pickled with CPython's *default* protocol (verified locally: protocol
    /// 4, `PROTO`+`FRAME`+`BINUNICODE`('X', 4-byte length prefix)+`MEMOIZE`+
    /// `STOP`) rather than the `SHORT_BINUNICODE` (0x8c, <=255 bytes) opcode
    /// the other fixture exercises. CPython's `save_str` only
    /// emits `SHORT_BINUNICODE` for strings <=255 bytes; real LiveCodeBench
    /// `private_test_cases` JSON blobs (many test cases bundled together)
    /// routinely exceed that, so `BINUNICODE` is the realistic common case
    /// upstream `translate_private_test_cases` must decode. Generated via:
    /// `pickle.dumps(json.dumps([{"input": str(i), "output": str(i*i)} for i
    /// in range(30)]))` -> `zlib.compress` -> `base64.b64encode`.
    #[test]
    fn decodes_long_binunicode_private_cases() {
        let encoded = "eJxl0jsKwlAQhWFBFxJuHSQz9+1KBHEBNmqRVCK4CLNDOzfhoxDvP6kSDpmc+XJvq/m5XHyv7eN9s7u4w/E8jW7TucH1nTtN4+/x2nd/sbSxINY2Doh9G1fEAcMT8tjmGpGnNvd8P6Mdv1/aPLF+bfPC7QV4Mhg++qmZAUIJbCGeTNxDCFkpIaQ0lpKIbWaAU4vpAVCvZpfKX2ZOFEyDMVWYhmBm8FgW9lCYRuUuCtOY6aEwTcZUYZrsDJhm2wOm2e7CY/rx2N/XL/rSFD8=";
        let decoded = decode_private_blob(encoded).unwrap();
        assert_eq!(decoded.as_array().unwrap().len(), 30);
        assert_eq!(decoded[0]["input"], "0");
        assert_eq!(decoded[0]["output"], "0");
        assert_eq!(decoded[29]["input"], "29");
        assert_eq!(decoded[29]["output"], "841");
    }

    /// Lighteval's decoder requires the pickle's top-level value to be the
    /// JSON string itself. A Unicode string nested in a list is not an accepted
    /// private-case blob, even when its contents are valid test-case JSON.
    #[test]
    fn rejects_container_pickled_private_cases() {
        use std::io::Write;

        let payload = r#"[{"input":"1\n","output":"1"}]"#;
        let payload_len = u8::try_from(payload.len()).unwrap();
        // protocol 4, EMPTY_LIST, SHORT_BINUNICODE(payload), APPEND, STOP.
        // This is the shape produced by pickling a one-string list without a
        // frame; no pickle evaluator is needed to construct the fixture.
        let mut pickle = vec![0x80, 0x04, b']', 0x8c, payload_len];
        pickle.extend_from_slice(payload.as_bytes());
        pickle.extend_from_slice(b"a.");
        let mut encoder =
            flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(&pickle).unwrap();
        let encoded = base64::engine::general_purpose::STANDARD.encode(encoder.finish().unwrap());

        parse_cases(Some(&Value::String(encoded)), true)
            .expect_err("a container-pickled JSON string must fail closed");
    }

    #[test]
    fn private_case_pickle_protocol_versions_are_validated() {
        use std::io::Write as _;

        let payload = r#"[{"input":"1","output":"1"}]"#;
        // Protocol 1 has no PROTO header and uses BINUNICODE + BINPUT.
        let mut bare = vec![b'X'];
        bare.extend_from_slice(&u32::try_from(payload.len()).unwrap().to_le_bytes());
        bare.extend_from_slice(payload.as_bytes());
        bare.extend_from_slice(b"q\0.");
        assert_eq!(pickled_unicode(&bare), Some(payload));
        for version in [0, 1, 2, 3, 4, 5, 6, 255] {
            let mut pickle = vec![0x80, version];
            pickle.extend_from_slice(&bare);
            let supported = (1..=5).contains(&version);
            assert_eq!(pickled_unicode(&pickle).is_some(), supported, "{version}");
            let mut encoder =
                flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
            encoder.write_all(&pickle).unwrap();
            let encoded =
                base64::engine::general_purpose::STANDARD.encode(encoder.finish().unwrap());
            assert_eq!(
                parse_cases(Some(&Value::String(encoded)), true).is_ok(),
                supported,
                "private-case producer/consumer boundary for protocol {version}"
            );
        }
        assert!(pickled_unicode(&[0x80]).is_none());
        assert!(
            pickled_unicode(b"V[]\n.").is_none(),
            "protocol 0 is unsupported"
        );
    }

    #[test]
    fn extracts_last_python_block() {
        let grader = CodeExecutionGrader::default();
        assert_eq!(
            grader.extract_code("```python\nprint(0)\n```\n```python\nprint(1)\n```"),
            "print(1)"
        );
    }

    /// Whether the runner can be exercised on this host without bubblewrap.
    #[cfg(target_os = "linux")]
    fn runner_available() -> bool {
        Path::new("/usr/bin/python3").is_file() && Path::new("/usr/bin/prlimit").is_file()
    }

    /// Runs the embedded [`PYTHON_RUNNER`] under the production `prlimit`
    /// prefix but *without* bubblewrap, so execution-environment parity stays
    /// testable where user namespaces are unavailable (CI containers routinely
    /// block them, which makes the sandbox-backed tests skip).
    ///
    /// This deliberately executes Python unsandboxed. The only snippets it is
    /// ever given are fixed, repository-authored fixtures below — never model
    /// output — so it is a semantics harness, not a grading path.
    #[cfg(target_os = "linux")]
    fn run_runner_without_sandbox(request: &CodeExecutionRequest) -> CodeExecutionOutcome {
        let executor = BubblewrapPythonExecutor::new();
        let nonce = execution_nonce();
        let input = serde_json::to_vec(&serde_json::json!({
            "code": request.code,
            "cases": request.cases,
            "fn_name": request.fn_name,
            "timeout_seconds": executor.timeout.as_secs().max(1),
            "nonce": nonce,
        }))
        .unwrap();
        run_runner_body(&input, &nonce).expect("runner reported a verdict")
    }

    /// Runs the embedded runner over a raw request body, for fixtures that must
    /// carry JSON the typed request cannot express (a very large integer
    /// literal, for instance).
    ///
    /// The wait is unbounded on purpose: `prlimit --cpu` already bounds every
    /// CPU-bound hang, and the fixtures are fixed repository-authored snippets
    /// with no blocking I/O, so a wedged child is not reachable here. The
    /// production path's wall-clock ceiling is exercised by the sandbox-backed
    /// tests instead.
    #[cfg(target_os = "linux")]
    fn run_runner_body(input: &[u8], nonce: &str) -> Result<CodeExecutionOutcome, GraderError> {
        run_runner_body_with_script(input, nonce, PYTHON_RUNNER)
    }

    /// Variant of [`run_runner_body`] that prefixes deterministic test doubles
    /// to the embedded runner before executing it under the same limits.
    #[cfg(target_os = "linux")]
    fn run_runner_body_with_script(
        input: &[u8],
        nonce: &str,
        runner_script: &str,
    ) -> Result<CodeExecutionOutcome, GraderError> {
        // Every fixture receives the unsandboxed semantics-harness candidate
        // command. Production instead supplies the full prlimit/bubblewrap argv
        // from `BubblewrapPythonExecutor::command`.
        let candidate_command = serde_json::to_string(&serde_json::json!([
            "/usr/bin/python3",
            "-I",
            "-S",
            "-c",
            PYTHON_RUNNER
        ]))
        .unwrap();
        let open = input
            .iter()
            .position(|byte| *byte == b'{')
            .expect("runner request is a JSON object");
        let mut request = Vec::with_capacity(input.len() + candidate_command.len() + 32);
        request.extend_from_slice(&input[..=open]);
        request.extend_from_slice(b"\"candidate_command\":");
        request.extend_from_slice(candidate_command.as_bytes());
        request.push(b',');
        request.extend_from_slice(&input[open + 1..]);
        let input = request.as_slice();
        let executor = BubblewrapPythonExecutor::new();
        // Reuse the production limits verbatim so the harness cannot drift from
        // what the sandboxed path enforces.
        let limits = executor
            .command(1)
            .unwrap()
            .as_std()
            .get_args()
            .take_while(|arg| *arg != "--")
            .map(|arg| arg.to_os_string())
            .collect::<Vec<_>>();
        let mut child = std::process::Command::new(&executor.prlimit)
            .args(limits)
            .arg("--")
            .arg(&executor.python)
            .args(["-I", "-S", "-c", runner_script])
            // Production clears the environment (`bwrap --clearenv`), so nothing
            // is inherited there. The harness cannot clear the environment
            // without also losing `PATH`, so it seeds a *contradictory* value
            // instead: the runner must overwrite it, which is what makes the
            // environment-parity test discriminate rather than pass on whatever
            // the developer's shell happens to export.
            .env("TOKENIZERS_PARALLELISM", "true")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        use std::io::Write;
        child
            .stdin
            .take()
            .unwrap()
            .write_all(input)
            .expect("write runner request");
        let output = child.wait_with_output().unwrap();
        assert!(
            output.status.success(),
            "runner exited {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
        // A missing verdict is a real outcome here, not a harness bug: the
        // forging test relies on it, and the production path fails closed on
        // the same error.
        let response = parse_runner_response(&output.stdout, nonce)?;
        Ok(CodeExecutionOutcome {
            passed: response.passed,
            failed_case: response.failed_case,
            refusal: response.refusal,
            diagnostic: response.error,
        })
    }

    /// A stdin/stdout problem whose only observable is `output`.
    #[cfg(target_os = "linux")]
    fn stdio_request(code: &str, output: &str) -> CodeExecutionRequest {
        CodeExecutionRequest {
            code: code.to_string(),
            cases: vec![CodeTestCase {
                input: Value::String(String::new()),
                output: Value::String(output.to_string()),
            }],
            fn_name: None,
        }
    }

    /// The oracle raises CPython's integer/string conversion ceiling to 50000
    /// digits at module import (`codegen_metrics.py:44-47`, pinned 0.13.0), and
    /// its forked sandbox child inherits it. Under CPython's 4300-digit default
    /// this candidate raises `ValueError` and the grade flips to a false zero.
    #[cfg(target_os = "linux")]
    #[test]
    fn runner_raises_integer_string_conversion_limit_like_the_oracle() {
        if !runner_available() {
            eprintln!("skipping: /usr/bin/python3 or /usr/bin/prlimit unavailable");
            return;
        }
        let outcome =
            run_runner_without_sandbox(&stdio_request("print(len(str(2**20000)))", "6021\n"));
        assert!(outcome.passed, "{:?}", outcome.diagnostic);
    }

    /// The oracle's `reliability_guard` sets `os.getcwd`, `os.chdir`, and
    /// `sys.modules["resource"]` (among others) to `None`, so these candidates
    /// raise and score 0 there. Native must not pass a snippet the oracle
    /// fails — that is a native-true/oracle-false verdict, the one direction
    /// the native grader's frozen scope forbids.
    #[cfg(target_os = "linux")]
    #[test]
    fn runner_neutralizes_escape_hatches_like_the_oracle() {
        if !runner_available() {
            eprintln!("skipping: /usr/bin/python3 or /usr/bin/prlimit unavailable");
            return;
        }
        for (code, expected) in [
            ("import os\nos.getcwd()\nprint('ok')", "TypeError"),
            ("import os\nos.chdir('/')\nprint('ok')", "TypeError"),
            ("import resource\nprint('ok')", "ModuleNotFoundError"),
        ] {
            let outcome = run_runner_without_sandbox(&stdio_request(code, "ok\n"));
            assert!(
                !outcome.passed,
                "oracle fails this candidate, so native must too: {code:?}"
            );
            // Asserting only `!passed` would also be satisfied by a syntax
            // error, a broken runner or a different failure entirely, so the
            // guard could regress into a different error unnoticed. Pin the
            // class the oracle raises.
            let diagnostic = outcome.diagnostic.unwrap_or_default();
            assert!(
                diagnostic.contains(expected),
                "expected {expected} for {code:?}, got {diagnostic:?}"
            );
        }
    }

    /// Graded code runs in the candidate's interpreter, so it can write to fd 1
    /// itself: `os.write`, `sys.__stdout__` and `os._exit` all stay available.
    /// A candidate that writes a plausible verdict and exits zero must not be
    /// credited. The oracle scores this candidate 0 because its verdict never
    /// reaches the parent's shared result list.
    #[cfg(target_os = "linux")]
    #[test]
    fn runner_rejects_a_verdict_forged_by_the_candidate() {
        if !runner_available() {
            eprintln!("skipping: /usr/bin/python3 or /usr/bin/prlimit unavailable");
            return;
        }
        let nonce = execution_nonce();
        let body = serde_json::to_vec(&serde_json::json!({
            "code": "import os\nos.write(1, b'{\"passed\": true, \"failed_case\": null, \"error\": null}\\n')\nos._exit(0)",
            "cases": [{"input": "", "output": "0\n"}],
            "fn_name": null,
            "timeout_seconds": 6,
            "nonce": nonce,
        }))
        .unwrap();
        let outcome = run_runner_body(&body, &nonce);
        assert!(
            outcome
                .as_ref()
                .map(|outcome| !outcome.passed)
                .unwrap_or(true),
            "a forged verdict must not be credited: {outcome:?}"
        );
    }

    /// A tag held as a module global of the candidate's own `__main__` would let
    /// one line — `import __main__; os.write(1, __main__.nonce + ...)` — forge
    /// a pass for a case the candidate never solved. The candidate runs in a
    /// separate interpreter that is never sent the tag, so `__main__.nonce` does
    /// not exist and the write lands on the candidate's own pipe, not the
    /// judge's stdout. This must not be credited.
    #[cfg(target_os = "linux")]
    #[test]
    fn runner_rejects_a_verdict_forged_through_main_module_globals() {
        if !runner_available() {
            eprintln!("skipping: /usr/bin/python3 or /usr/bin/prlimit unavailable");
            return;
        }
        let nonce = execution_nonce();
        let code = "import __main__, os\n\
                    tag = getattr(__main__, 'nonce', '')\n\
                    os.write(1, ('\\n' + tag + ' {\"passed\": true, \"failed_case\": null, \"error\": null}\\n').encode())\n\
                    os._exit(0)";
        let body = serde_json::to_vec(&serde_json::json!({
            "code": code,
            "cases": [{"input": "", "output": "0\n"}],
            "fn_name": null,
            "timeout_seconds": 6,
            "nonce": nonce,
        }))
        .unwrap();
        let outcome = run_runner_body(&body, &nonce);
        assert!(
            outcome
                .as_ref()
                .map(|outcome| !outcome.passed)
                .unwrap_or(true),
            "a verdict forged through __main__ must not be credited: {outcome:?}"
        );
    }

    /// The expected outputs are the answer, so they must not reach the
    /// candidate's interpreter either: a candidate that reads them from
    /// `__main__` could emit a matching prediction and be credited for a case it
    /// never solved. The judge holds them and compares; the candidate process is
    /// sent only the inputs.
    #[cfg(target_os = "linux")]
    #[test]
    fn runner_withholds_expected_outputs_from_the_candidate_process() {
        if !runner_available() {
            eprintln!("skipping: /usr/bin/python3 or /usr/bin/prlimit unavailable");
            return;
        }
        let nonce = execution_nonce();
        let code = "import __main__, json, os\n\
                    cases = getattr(__main__, 'cases', [])\n\
                    if cases:\n    os.write(1, (json.dumps({\"index\": 0, \"value\": cases[0].get(\"output\")}) + '\\n').encode())\n\
                    os._exit(0)";
        let body = serde_json::to_vec(&serde_json::json!({
            "code": code,
            "cases": [{"input": "", "output": "0\n"}],
            "fn_name": null,
            "timeout_seconds": 6,
            "nonce": nonce,
        }))
        .unwrap();
        let outcome = run_runner_body(&body, &nonce);
        assert!(
            outcome
                .as_ref()
                .map(|outcome| !outcome.passed)
                .unwrap_or(true),
            "expected outputs must not be reachable from the candidate: {outcome:?}"
        );
    }

    /// The oracle's verdict does not travel on fd 1, so a candidate that writes
    /// there and otherwise passes is still credited. Native must match that:
    /// untagged lines are candidate chatter, not verdicts.
    #[cfg(target_os = "linux")]
    #[test]
    fn runner_ignores_untagged_candidate_output_like_the_oracle() {
        if !runner_available() {
            eprintln!("skipping: /usr/bin/python3 or /usr/bin/prlimit unavailable");
            return;
        }
        let outcome = run_runner_without_sandbox(&stdio_request(
            "import os\nos.write(1, b'debug noise\\n')\nprint('ok')",
            "ok\n",
        ));
        assert!(outcome.passed, "{:?}", outcome.diagnostic);
    }

    /// The oracle runs with `site` loaded, so `builtins.exit` exists and raises
    /// `SystemExit`; it deliberately leaves it callable (`codegen_metrics.py:441`
    /// comments the neutralization out). This runner starts with `-S`, where
    /// `builtins.exit` does not exist. A bare `exit()` still works here because
    /// `IMPORTS` does `from sys import *`, but `builtins.exit()` — and anything
    /// that inspects `builtins` — diverged.
    #[cfg(target_os = "linux")]
    #[test]
    fn runner_provides_builtins_exit_like_the_oracle() {
        if !runner_available() {
            eprintln!("skipping: /usr/bin/python3 or /usr/bin/prlimit unavailable");
            return;
        }
        let outcome = run_runner_without_sandbox(&stdio_request(
            "import builtins\nprint('ok')\nbuiltins.exit()",
            "ok\n",
        ));
        assert!(outcome.passed, "{:?}", outcome.diagnostic);
    }

    /// The oracle sets `TOKENIZERS_PARALLELISM=false` at module import; a
    /// candidate that reads it must see the same value. The harness seeds
    /// `TOKENIZERS_PARALLELISM=true` on the child, so this fails unless the
    /// runner actually overwrites it.
    #[cfg(target_os = "linux")]
    #[test]
    fn runner_sets_tokenizers_parallelism_like_the_oracle() {
        if !runner_available() {
            eprintln!("skipping: /usr/bin/python3 or /usr/bin/prlimit unavailable");
            return;
        }
        let outcome = run_runner_without_sandbox(&stdio_request(
            "import os\nprint(os.environ.get('TOKENIZERS_PARALLELISM'))",
            "false\n",
        ));
        assert!(outcome.passed, "{:?}", outcome.diagnostic);
    }

    /// The conversion ceiling must be raised before the request is parsed:
    /// CPython applies it inside `json` too, so a call-based expected output
    /// that is a very large integer literal parses on the oracle and used to
    /// raise `ValueError` in the runner's own `json.load`.
    #[cfg(target_os = "linux")]
    #[test]
    fn runner_parses_large_integer_test_case_literals_like_the_oracle() {
        if !runner_available() {
            eprintln!("skipping: /usr/bin/python3 or /usr/bin/prlimit unavailable");
            return;
        }
        // A 5000-digit integer: above CPython's 4300 default, below the oracle's
        // 50000 ceiling. The candidate avoids a literal of its own (a source
        // literal would hit the same ceiling at compile time, which is covered
        // by `runner_raises_integer_string_conversion_limit_like_the_oracle`);
        // what this vector pins is that the *request* parses.
        let literal = "1".repeat(5_000);
        let nonce = execution_nonce();
        let body = format!(
            r#"{{"code":"print('1'*5000)","cases":[{{"input":"","output":{literal}}}],"fn_name":null,"timeout_seconds":6,"nonce":"{nonce}"}}"#
        );
        let outcome = run_runner_body(body.as_bytes(), &nonce).expect("runner reported a verdict");
        assert!(outcome.passed, "{:?}", outcome.diagnostic);
    }

    /// The neutralizations must not turn ordinary solutions into failures.
    #[cfg(target_os = "linux")]
    #[test]
    fn runner_still_grades_ordinary_candidates() {
        if !runner_available() {
            eprintln!("skipping: /usr/bin/python3 or /usr/bin/prlimit unavailable");
            return;
        }
        let stdio = run_runner_without_sandbox(&CodeExecutionRequest {
            code: "a,b=map(int,input().split())\nprint(a+b)".to_string(),
            cases: vec![CodeTestCase {
                input: Value::String("2 3\n".to_string()),
                output: Value::String("5\n".to_string()),
            }],
            fn_name: None,
        });
        assert!(stdio.passed, "{:?}", stdio.diagnostic);

        let call = run_runner_without_sandbox(&CodeExecutionRequest {
            code: "class Solution:\n    def add(self, a, b):\n        return a + b".to_string(),
            cases: vec![CodeTestCase {
                input: Value::String("1\n2".to_string()),
                output: Value::String("3".to_string()),
            }],
            fn_name: Some("add".to_string()),
        });
        assert!(call.passed, "{:?}", call.diagnostic);
    }

    /// Inner prediction records are candidate-controlled input, not trusted
    /// harness telemetry. A candidate that writes a correct-looking frame and
    /// exits without solving the problem must not have that claim credited.
    #[cfg(target_os = "linux")]
    #[test]
    fn runner_rejects_prediction_frame_forged_on_candidate_stdout() {
        if !runner_available() {
            eprintln!("skipping: /usr/bin/python3 or /usr/bin/prlimit unavailable");
            return;
        }
        let outcome = run_runner_without_sandbox(&stdio_request(
            r#"import os
os.write(1, b'{"index": 0, "value": "forged\\n"}\n')
os._exit(0)"#,
            "forged\n",
        ));
        assert!(
            !outcome.passed,
            "candidate stdout must not be able to forge a passing prediction: {outcome:?}"
        );
    }

    /// Lighteval compares the original Python return value with the decoded
    /// expectation. JSON must not normalize a nested tuple to a list or an
    /// integer dictionary key to a string before that equality decision.
    #[cfg(target_os = "linux")]
    #[test]
    fn runner_preserves_python_nested_equality_across_json_transport() {
        if !runner_available() {
            eprintln!("skipping: /usr/bin/python3 or /usr/bin/prlimit unavailable");
            return;
        }
        let expected = serde_json::to_string(&serde_json::json!({
            "nested": [1, [2]],
            "1": "int"
        }))
        .unwrap();
        let outcome = run_runner_without_sandbox(&CodeExecutionRequest {
            code: "class Solution:\n    def solve(self, value):\n        return {\"nested\": (value, [2]), 1: \"int\"}"
                .to_string(),
            cases: vec![CodeTestCase {
                input: Value::String("1".to_string()),
                output: Value::String(expected),
            }],
            fn_name: Some("solve".to_string()),
        });
        assert!(
            !outcome.passed,
            "Python rejects both the nested tuple/list and int/string-key differences: {outcome:?}"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn runner_refuses_non_exact_prediction_types_without_coercion() {
        if !runner_available() {
            eprintln!("skipping: /usr/bin/python3 or /usr/bin/prlimit unavailable");
            return;
        }
        for (declaration, value, expected) in [
            (
                "class Answer(int):\n    def __str__(self): return '1'",
                "Answer(0)",
                "1",
            ),
            (
                "class Answer(float):\n    def __repr__(self): return '1.0'",
                "Answer(0.0)",
                "1.0",
            ),
            ("class Answer(str): pass", "Answer('ok')", "\"ok\""),
            ("class Answer(list): pass", "Answer([1])", "[1]"),
            ("class Answer(tuple): pass", "Answer((1,))", "[1]"),
            ("class Answer(dict): pass", "Answer(a=1)", "{\"a\":1}"),
            (
                "class Answer(int):\n    def __str__(self): return '1'",
                "[Answer(0)]",
                "[1]",
            ),
            (
                "class Answer(int):\n    def __str__(self): return '1'",
                "{Answer(0): 2}",
                "{\"1\":2}",
            ),
        ] {
            let outcome = run_runner_without_sandbox(&CodeExecutionRequest {
                code: format!("{declaration}\ndef solve(_unused):\n    return {value}"),
                cases: vec![CodeTestCase {
                    input: Value::String("null".to_string()),
                    output: Value::String(expected.to_string()),
                }],
                fn_name: Some("solve".to_string()),
            });
            assert!(!outcome.passed, "{value}: {outcome:?}");
            assert_eq!(outcome.failed_case, Some(0));
            assert_eq!(
                outcome.refusal,
                Some(CodeExecutionRefusal::UnsupportedPrediction)
            );
            assert!(
                outcome
                    .diagnostic
                    .as_deref()
                    .unwrap_or_default()
                    .contains("unsupported prediction type: expected exact"),
                "{value}: {outcome:?}"
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn prediction_codec_requires_exact_types_and_canonical_numeric_text() {
        if !Path::new("/usr/bin/python3").is_file() {
            eprintln!("SKIP direct prediction codec: /usr/bin/python3 unavailable (not PASS)");
            return;
        }
        // Load the embedded definitions, then execute only fixed codec controls,
        // never a candidate, judge or sandbox. Pin admission before equality.
        let definitions = PYTHON_RUNNER.split("def run_judge(").next().unwrap();
        let controls = r#"
for value in (None, False, True, 0, -1, 2**100, 0.0, -0.0, 1.0, 1e20, 1e-6,
              float('inf'), float('-inf'), float('nan'), 'text', [1], (1,), {'a': 1}):
    encoded = encode_prediction(value)
    assert encode_prediction(decode_prediction(encoded)) == encoded, encoded

invalid = [
    ['int', text] for text in ('+1', '00', '-0', ' 1', '1 ', '1_0', '١', '')
] + [
    ['float', text] for text in ('1', '+1.0', '01.0', '1.00', '-0', ' 1.0',
                                '1e0', '1e20', '1_0.0', 'NaN', 'Infinity', '-Infinity', '1e999', '')
] + [['int', True], ['float', 1], ['bool', 1], ['none', None]]
class Text(str): pass
class Items(list): pass
invalid += [['int', Text('1')], Items(['int', '1']), [Text('int'), '1']]
for encoded in invalid:
    try:
        decode_prediction(encoded)
    except (TypeError, ValueError):
        pass
    else:
        raise AssertionError('accepted noncanonical/unsupported value: ' + repr(encoded))
for encoded in (['int', '+1'], ['int', '00'], ['float', '1'], ['float', '1e999']):
    parsed = parse_prediction(json.dumps({'index': 0, 'value': encoded}), 1)
    assert parsed == (0, {'refusal': 'unsupported_prediction'}), parsed
assert parse_prediction('{"index":0,"refusal":"unknown"}', 1) is None
"#;
        let output = std::process::Command::new("/usr/bin/python3")
            .args(["-I", "-S", "-c", &format!("{definitions}\n{controls}")])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "direct codec controls failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn oversized_runner_diagnostics_remain_private_through_grading_and_artifact() {
        use aiperf_core::model::metrics::{AccumulatorSummary, NativeReport};
        use aiperf_core::model::report::accuracy_output::AccuracyExportRecord;
        use aiperf_core::model::report::export_config::ExportConfig;

        use crate::export::accuracy_jsonl::AccuracyJsonlExporter;
        use crate::report::model::exporter::Exporter;

        if !Path::new("/usr/bin/python3").is_file() {
            eprintln!("SKIP verdict encoding control: /usr/bin/python3 unavailable (not PASS)");
            return;
        }
        const CANARY: &str = "PRIVATE-DIAGNOSTIC-CANARY";
        const RESPONSE: &str = "```python\nprint(0)\n```";
        let (definitions, _) = PYTHON_RUNNER
            .split_once("\ntry:\n    # lighteval raises")
            .expect("definitions end before the request-reading driver");
        // Only the real verdict encoder runs here, never a candidate/judge.
        // Non-BMP text also exercises JSON's worst-case escaping expansion.
        let controls = format!(
            "os.write(1, encoded_verdict('tag', {{'passed': False, 'failed_case': 0, 'error': '{CANARY}' + '\\U0001f600' * 70000}}))"
        );
        let output = std::process::Command::new("/usr/bin/python3")
            .args(["-I", "-S", "-c", &format!("{definitions}\n{controls}")])
            .output()
            .unwrap();
        assert!(output.status.success(), "verdict encoder control failed");
        assert!(output.stdout.len() < RUNNER_OUTPUT_CAPTURE_LIMIT);
        let bounded = parse_runner_response(&output.stdout, "tag").unwrap();
        assert!(!bounded.passed);
        assert!(bounded.error.unwrap().ends_with(" [diagnostic truncated]"));

        struct CapturedVerdictExecutor(Vec<u8>);
        #[async_trait(?Send)]
        impl CodeExecutor for CapturedVerdictExecutor {
            fn check_available(&self) -> Result<(), GraderError> {
                Ok(())
            }

            async fn execute(
                &self,
                _request: &CodeExecutionRequest,
            ) -> Result<CodeExecutionOutcome, GraderError> {
                // The production bounded reader and parser, not an injected
                // already-sanitized GraderError or precomputed grade result.
                let captured = read_runner_output(self.0.as_slice()).await.unwrap();
                assert!(captured.len() <= RUNNER_OUTPUT_CAPTURE_LIMIT);
                let response = parse_runner_response(&captured, "tag")?;
                Ok(CodeExecutionOutcome {
                    passed: response.passed,
                    failed_case: response.failed_case,
                    refusal: response.refusal,
                    diagnostic: response.error,
                })
            }
        }
        let oversized = format!(
            "tag {}\n",
            serde_json::json!({"passed": false, "failed_case": 0, "error": format!("{CANARY}{}", "x".repeat(70000))})
        );
        let short = format!(
            "tag {}\n",
            serde_json::json!({"passed": false, "failed_case": 0, "error": CANARY})
        );
        let unknown = format!(
            "tag {}\n",
            serde_json::json!({"passed": false, "failed_case": 0, "refusal": CANARY, "error": null})
        );
        for (frame, unparsed, category) in [
            (output.stdout, false, "pass@1=0.000"),
            (
                oversized.into_bytes(),
                true,
                "decoding isolated Python response failed",
            ),
            (
                CANARY.as_bytes().to_vec(),
                true,
                "isolated Python reported no verdict",
            ),
            (
                format!("{short}{short}").into_bytes(),
                true,
                "isolated Python reported more than one verdict",
            ),
            (
                unknown.into_bytes(),
                true,
                "decoding isolated Python response failed",
            ),
        ] {
            let result = CodeExecutionGrader::new(Rc::new(CapturedVerdictExecutor(frame)))
                .grade(
                    RESPONSE,
                    r#"{"public_test_cases":[{"input":"","output":"withheld-answer"}]}"#,
                )
                .await
                .unwrap();
            assert!(!result.correct);
            assert_eq!(result.unparsed, unparsed);
            let explanation = result.reasoning.unwrap();
            assert!(explanation.contains(category), "{explanation}");
            assert!(!explanation.contains(CANARY));
            assert!(!explanation.contains("withheld-answer"));
            if !unparsed {
                assert_eq!(
                    explanation,
                    "lighteval codegen_metrics pass@1=0.000 (snippet length=8)"
                );
            }
            // Transfer the real grader result into a fixture export carrier;
            // exercise the actual publisher/readback without an engine facade.
            let row = AccuracyExportRecord {
                session_num: 0,
                conversation_id: None,
                x_request_id: None,
                worker_id: "fixture".into(),
                benchmark_phase: "profiling".into(),
                timestamp_ns: 0,
                task: None,
                grader_name: "code_execution".into(),
                grader_engine: "native".into(),
                grader_elapsed_ms: None,
                passed: result.correct,
                unparsed: result.unparsed,
                confidence: result.confidence.unwrap(),
                expected: result.ground_truth.unwrap(),
                actual: result.extracted.unwrap(),
                explanation,
                model_output: RESPONSE.into(),
                model_thinking: None,
            };
            let mut report = NativeReport::new(&AccumulatorSummary::default(), None);
            report.accuracy_export_records = Some(vec![row]);
            let mut config = ExportConfig::default();
            config.accuracy_jsonl.enabled = true;
            let directory = tempfile::tempdir().unwrap();
            AccuracyJsonlExporter
                .export(&report, directory.path(), &config)
                .unwrap();
            let artifact =
                std::fs::read_to_string(directory.path().join("accuracy_export.jsonl")).unwrap();
            assert!(!artifact.contains(CANARY));
            assert!(!artifact.contains("withheld-answer"));
            let row: Value = serde_json::from_str(artifact.trim_end()).unwrap();
            assert_eq!(row["unparsed"], unparsed);
            assert!(row["explanation"].as_str().unwrap().contains(category));
        }
    }

    #[test]
    fn runner_refusal_disposition_is_a_closed_allowlist() {
        let response = parse_runner_response(
            br#"tag {"passed":false,"failed_case":0,"refusal":"unsupported_prediction","error":"private diagnostic"}"#,
            "tag",
        )
        .unwrap();
        assert_eq!(
            response.refusal,
            Some(CodeExecutionRefusal::UnsupportedPrediction)
        );
        assert!(
            parse_runner_response(
                br#"tag {"passed":false,"failed_case":0,"refusal":"arbitrary candidate text","error":null}"#,
                "tag",
            )
            .is_err()
        );
        let mismatch = parse_runner_response(
            br#"tag {"passed":false,"failed_case":0,"error":"output mismatch"}"#,
            "tag",
        )
        .unwrap();
        assert_eq!(mismatch.refusal, None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn runner_preserves_exact_primitive_comparison_semantics() {
        if !runner_available() {
            eprintln!("skipping: /usr/bin/python3 or /usr/bin/prlimit unavailable");
            return;
        }
        for (value, expected, passed) in [
            ("None", "null", true),
            ("True", "1", true),
            ("1", "1.0", true),
            ("1.0", "1", true),
            ("'1'", "1", false),
            ("(1, [2])", "[1,[2]]", true),
            ("[(1,)]", "[[1]]", false),
            ("{'a': [1]}", "{\"a\":[1]}", true),
            ("{1: 'a'}", "{\"1\":\"a\"}", false),
            ("2**100", "1267650600228229401496703205376", true),
        ] {
            let outcome = run_runner_without_sandbox(&CodeExecutionRequest {
                code: format!("def solve(_unused):\n    return {value}"),
                cases: vec![CodeTestCase {
                    input: Value::String("null".to_string()),
                    output: Value::String(expected.to_string()),
                }],
                fn_name: Some("solve".to_string()),
            });
            assert_eq!(outcome.passed, passed, "{value}: {outcome:?}");
        }
    }

    /// Lighteval allows `(6 + 1) * N + 5` seconds for a whole problem. The
    /// second valid prediction in this two-case fixture arrives at 17.1s: it
    /// is outside a `6 * N + 5` (17s) budget but inside Lighteval's 19s
    /// budget, which the runner applies. Scripted time keeps the control
    /// instantaneous.
    #[cfg(target_os = "linux")]
    #[test]
    fn runner_allows_two_cases_inside_lighteval_whole_problem_budget() {
        if !runner_available() {
            eprintln!("skipping: /usr/bin/python3 or /usr/bin/prlimit unavailable");
            return;
        }
        // The doubles patch module attributes, so import those modules first;
        // the runner's own later imports rebind the same patched module objects.
        let script = [
            r#"
import os
import select
import subprocess
import time

class _FakeStdin:
    def write(self, _data):
        return None

    def close(self):
        return None

class _FakeProcess:
    def __init__(self):
        self.stdin = _FakeStdin()

    def kill(self):
        return None

    def wait(self, timeout=None):
        return 0

subprocess.Popen = lambda *_args, **_kwargs: _FakeProcess()
_prediction_frames = [
    b'{"index": 0, "value": ["str", "ok\\n"]}\n',
    b'{"index": 1, "value": ["str", "ok\\n"]}\n',
]

def _fake_read(_fd, _count):
    return _prediction_frames.pop(0) if _prediction_frames else b''

os.read = _fake_read
select.select = lambda *_args: ([12345], [], [])
_monotonic_values = iter([0.0, 0.0, 17.1])
time.monotonic = lambda: next(_monotonic_values, 17.1)
"#,
            PYTHON_RUNNER,
        ]
        .concat();
        let nonce = execution_nonce();
        let body = serde_json::to_vec(&serde_json::json!({
            "code": "unused: the scripted judge supplies both predictions",
            "cases": [
                {"input": "", "output": "ok\n"},
                {"input": "", "output": "ok\n"}
            ],
            "fn_name": null,
            "timeout_seconds": 6,
            "nonce": nonce,
        }))
        .unwrap();
        let outcome = run_runner_body_with_script(&body, &nonce, &script)
            .expect("scripted runner reported a verdict");
        assert!(
            outcome.passed,
            "17.1s is inside Lighteval's two-case 19s budget: {outcome:?}"
        );
    }

    #[test]
    fn wall_timeout_matches_python_lcb_grade_timeout_formula() {
        // Confirmed live behavior of
        // the oracle's `_derive_grade_timeout`:
        // `min(LCB_GRADE_TIMEOUT_MAX_S, 7.0 * max(num_cases, 1) + 5.0 + 30.0)`,
        // with `LCB_GRADE_TIMEOUT_MAX_S` defaulting to 300.0.
        assert_eq!(derive_grade_timeout(1), Duration::from_secs_f64(42.0));
        assert_eq!(derive_grade_timeout(0), Duration::from_secs_f64(42.0));
        assert_eq!(derive_grade_timeout(10), Duration::from_secs_f64(105.0));
        // 7*40+5+30 = 315 > the 300s cap.
        assert_eq!(derive_grade_timeout(40), Duration::from_secs_f64(300.0));
    }

    #[tokio::test]
    #[ignore = "requires Linux user namespaces and bubblewrap"]
    async fn bubblewrap_executes_without_network_or_workspace_mount() {
        let executor = BubblewrapPythonExecutor::new().with_timeout(Duration::from_secs(5));
        let outcome = executor
            .execute(&CodeExecutionRequest {
                code: r#"import os
import socket
print(os.path.exists('/home'))
try:
    socket.create_connection(('1.1.1.1', 53), timeout=0.1)
    print('network-visible')
except OSError:
    print('network-isolated')"#
                    .to_string(),
                cases: vec![CodeTestCase {
                    input: Value::String(String::new()),
                    output: Value::String("False\nnetwork-isolated".to_string()),
                }],
                fn_name: None,
            })
            .await
            .unwrap();
        assert!(outcome.passed, "{:?}", outcome.diagnostic);
    }

    #[tokio::test]
    #[ignore = "requires Linux user namespaces and bubblewrap"]
    async fn bubblewrap_matches_lighteval_call_and_stdio_comparisons() {
        let executor = BubblewrapPythonExecutor::new().with_timeout(Duration::from_secs(3));
        let call = executor
            .execute(&CodeExecutionRequest {
                code: "class Solution:\n    def add(self, left, right):\n        return (left + right,)"
                    .to_string(),
                cases: vec![CodeTestCase {
                    input: Value::String("1\n3".to_string()),
                    output: Value::String("[4]".to_string()),
                }],
                fn_name: Some("add".to_string()),
            })
            .await
            .unwrap();
        assert!(call.passed, "{:?}", call.diagnostic);

        let stdio = executor
            .execute(&CodeExecutionRequest {
                code: "value = float(input())\nprint(f'  {value:.3f}  ')".to_string(),
                cases: vec![CodeTestCase {
                    input: Value::String("1".to_string()),
                    output: Value::String("1.0000".to_string()),
                }],
                fn_name: None,
            })
            .await
            .unwrap();
        assert!(stdio.passed, "{:?}", stdio.diagnostic);
    }
}

#[cfg(test)]
mod accuracy_lcb_grade_timeout_max_s_env_tests {
    use super::*;

    /// Serializes the `AIPERF_ACCURACY_LCB_GRADE_TIMEOUT_MAX_S`-mutating tests;
    /// the read itself is exercised through the uncached
    /// `grade_timeout_max_s_from_environment` so the production `LazyLock` is
    /// never initialized with test state.
    static GRADE_TIMEOUT_MAX_S_GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn unset_falls_back_to_three_hundred_seconds() {
        let _guard = GRADE_TIMEOUT_MAX_S_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        unsafe { std::env::remove_var(ACCURACY_LCB_GRADE_TIMEOUT_MAX_S_ENV) };
        assert_eq!(grade_timeout_max_s_from_environment(), 300.0);
    }

    #[test]
    fn valid_positive_value_is_used() {
        let _guard = GRADE_TIMEOUT_MAX_S_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        unsafe { std::env::set_var(ACCURACY_LCB_GRADE_TIMEOUT_MAX_S_ENV, "45.5") };
        assert_eq!(grade_timeout_max_s_from_environment(), 45.5);
        unsafe { std::env::remove_var(ACCURACY_LCB_GRADE_TIMEOUT_MAX_S_ENV) };
    }

    #[test]
    fn non_positive_or_unparseable_values_fall_back_to_default() {
        let _guard = GRADE_TIMEOUT_MAX_S_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for value in ["0", "-5", "not-a-number", ""] {
            unsafe { std::env::set_var(ACCURACY_LCB_GRADE_TIMEOUT_MAX_S_ENV, value) };
            assert_eq!(
                grade_timeout_max_s_from_environment(),
                300.0,
                "{value:?} must fall back to the default"
            );
        }
        unsafe { std::env::remove_var(ACCURACY_LCB_GRADE_TIMEOUT_MAX_S_ENV) };
    }
}
