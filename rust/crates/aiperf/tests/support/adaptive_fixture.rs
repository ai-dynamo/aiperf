// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Protocol-v2 fixture planner behind a fake sibling `python`, shared across
//! test targets. The installed planner-helper launch resolves
//! `<directory of current exe>/python -I -m aiperf.planner_shim`, so copying
//! the native binary beside this wrapper routes planner traffic to the
//! fixture without a Python environment; `installed_real_shim` instead runs
//! the repository's real shim and needs a Python 3.11+ interpreter. Include
//! via `#[path]` from each target that needs it.

#![allow(dead_code)]

use std::fs;
use std::path::{Path, PathBuf};

// The suggestion list and dotted path are parameterized; placeholders keep
// Python dict braces out of `format!` reach.
const FIXTURE_SCRIPT: &str = "import json, sys\n\
     suggestions = @SUGGESTIONS@\n\
     init_log = @INIT_LOG@\n\
     asks = 0\n\
     for line in sys.stdin:\n\
     \x20   request = json.loads(line)\n\
     \x20   base = {\n\
     \x20       \"protocol_version\": 2,\n\
     \x20       \"request_id\": request[\"request_id\"],\n\
     \x20       \"session_id\": request[\"session_id\"],\n\
     \x20   }\n\
     \x20   if request[\"op\"] == \"init\":\n\
     \x20       if init_log is not None:\n\
     \x20           with open(init_log, \"w\") as stream:\n\
     \x20               json.dump(request, stream)\n\
     \x20       base.update(op=\"ready\", build_identity=\"adaptive-fixture\", dependencies={})\n\
     \x20   elif request[\"op\"] == \"ask\":\n\
     \x20       base.update(\n\
     \x20           op=\"suggestion\",\n\
     \x20           trial_id=request[\"trial_id\"],\n\
     \x20           parameters={@PATH@: suggestions[asks % len(suggestions)]},\n\
     \x20       )\n\
     \x20       asks += 1\n\
     \x20   elif request[\"op\"] == \"tell\":\n\
     \x20       base.update(op=\"acknowledged\", trial_id=request[\"trial_id\"])\n\
     \x20   elif request[\"op\"] == \"shutdown\":\n\
     \x20       base.update(op=\"acknowledged\", trial_id=None)\n\
     \x20   print(json.dumps(base), flush=True)\n";

/// Same fixture, but it ends the search itself: after `complete_after` asks it
/// answers `search_complete` with `reason` instead of another suggestion. Used
/// to pin the consumer half of the terminal contract — a helper-decided
/// completion must reach the journal as that reason, not as a native budget
/// verdict.
const COMPLETING_FIXTURE_SCRIPT: &str = "import json, os, sys\n\
     sys.path.insert(0, @SOURCE_ROOT@)\n\
     from aiperf.planner_shim import _history_digest\n\
     suggestions = @SUGGESTIONS@\n\
     complete_after = @COMPLETE_AFTER@\n\
     reason = @REASON@\n\
     asks = 0\n\
     history = []\n\
     collision = @COLLISION@\n\
     collision_marker = @COLLISION_MARKER@\n\
     collision_contents = @CONTENTS@\n\
     for line in sys.stdin:\n\
     \x20   request = json.loads(line)\n\
     \x20   base = {\n\
     \x20       \"protocol_version\": 2,\n\
     \x20       \"request_id\": request[\"request_id\"],\n\
     \x20       \"session_id\": request[\"session_id\"],\n\
     \x20   }\n\
     \x20   if request[\"op\"] == \"init\":\n\
     \x20       base.update(op=\"ready\", build_identity=\"adaptive-fixture\", dependencies={})\n\
     \x20   elif request[\"op\"] == \"restore_begin\":\n\
     \x20       base.update(op=\"acknowledged\", trial_id=None)\n\
     \x20   elif request[\"op\"] == \"restore_trial\":\n\
     \x20       history.append({key: request[key] for key in (\"trial_id\", \"state\", \"parameters\", \"objectives\", \"constraint_violations\", \"trial_constraint_violations\")})\n\
     \x20       base.update(op=\"acknowledged\", trial_id=request[\"trial_id\"])\n\
     \x20   elif request[\"op\"] == \"restore_complete\":\n\
     \x20       base.update(op=\"restore_complete\", history_digest=_history_digest(history))\n\
     \x20       asks = len(history)\n\
     \x20   elif request[\"op\"] == \"ask\":\n\
     \x20       if asks >= complete_after:\n\
     \x20           if collision is not None and not os.path.exists(collision_marker):\n\
     \x20               os.makedirs(os.path.dirname(collision), exist_ok=True)\n\
     \x20               with open(collision, \"wb\") as stream:\n\
     \x20                   stream.write(collision_contents)\n\
     \x20               with open(collision_marker, \"wb\") as stream:\n\
     \x20                   stream.write(b\"injected\")\n\
     \x20           base.update(op=\"search_complete\", reason=reason@BOUNDARY@)\n\
     \x20       else:\n\
     \x20           base.update(\n\
     \x20               op=\"suggestion\",\n\
     \x20               trial_id=request[\"trial_id\"],\n\
     \x20               parameters={\"phases.profiling.concurrency\": suggestions[asks % len(suggestions)]},\n\
     \x20           )\n\
     \x20       asks += 1\n\
     \x20   elif request[\"op\"] == \"tell\":\n\
     \x20       base.update(op=\"acknowledged\", trial_id=request[\"trial_id\"])\n\
     \x20   elif request[\"op\"] == \"shutdown\":\n\
     \x20       base.update(op=\"acknowledged\", trial_id=None)\n\
     \x20   print(json.dumps(base), flush=True)\n";

/// Install the repository's real `aiperf.planner_shim` behind the fake sibling
/// `python`, so a test drives the actual proposal logic instead of replaying a
/// fixed suggestion list.
///
/// The shim's non-Optuna planners guard on SciPy at construction (the
/// planner's SciPy import guard) even though the multi-tier path never calls it,
/// so the wrapper registers empty `scipy` modules before importing. That keeps
/// the multi-tier planner under test in an environment without the optional
/// dependency and does not replace any planner behavior.
#[cfg(unix)]
pub fn installed_real_shim() -> (tempfile::TempDir, PathBuf) {
    let source_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../src");
    let source_root = serde_json::to_string(&source_root.to_string_lossy())
        .expect("encode repository source root");
    let script = format!(
        "import sys, types\n\
         if sys.version_info < (3, 11):\n\
         \x20   sys.exit(\"real planner shim fixture requires Python 3.11+; set AIPERF_VENV_PYTHON or use the project .venv\")\n\
         for name in (\"scipy\", \"scipy.interpolate\", \"scipy.optimize\"):\n\
         \x20   sys.modules[name] = types.ModuleType(name)\n\
         sys.modules[\"scipy\"].interpolate = sys.modules[\"scipy.interpolate\"]\n\
         sys.modules[\"scipy\"].optimize = sys.modules[\"scipy.optimize\"]\n\
         sys.modules[\"scipy.interpolate\"].PchipInterpolator = object\n\
         sys.modules[\"scipy.optimize\"].isotonic_regression = object\n\
         sys.modules[\"scipy.optimize\"].brentq = object\n\
         sys.path.insert(0, {source_root})\n\
         from aiperf.planner_shim import main\n\
         main()\n"
    );
    install_fixture(&script)
}

/// Copy the native binary into a private directory beside a fake sibling
/// `python` so the installed-helper launch (`<binary dir>/python -m
/// aiperf.planner_shim`) resolves to a protocol-v2 fixture planner. Each
/// `ask` cycles `suggestions` through as the `phases.profiling.concurrency`
/// parameter.
#[cfg(unix)]
pub fn installed_adaptive_fixture(suggestions: &[u32]) -> (tempfile::TempDir, PathBuf) {
    install_fixture(
        &FIXTURE_SCRIPT
            .replace("@SUGGESTIONS@", &suggestion_list(suggestions))
            .replace("@INIT_LOG@", "None")
            .replace("@PATH@", "\"phases.profiling.concurrency\""),
    )
}

/// Same as [`installed_adaptive_fixture`], but the fixture writes the raw
/// `init` request it received to `init_log`, so a test can assert the exact
/// planner configuration the native control plane sent across the helper wire.
#[cfg(unix)]
pub fn installed_adaptive_fixture_recording_init(
    suggestions: &[u32],
    init_log: &Path,
) -> (tempfile::TempDir, PathBuf) {
    install_fixture(
        &FIXTURE_SCRIPT
            .replace("@SUGGESTIONS@", &suggestion_list(suggestions))
            .replace(
                "@INIT_LOG@",
                &serde_json::to_string(&init_log.to_string_lossy()).expect("encode init log path"),
            )
            .replace("@PATH@", "\"phases.profiling.concurrency\""),
    )
}

/// Install the same protocol fixture for an arbitrary numeric dotted path.
#[cfg(unix)]
pub fn installed_adaptive_fixture_with_path(
    suggestions: &[u32],
    path: &str,
) -> (tempfile::TempDir, PathBuf) {
    install_fixture(
        &FIXTURE_SCRIPT
            .replace("@SUGGESTIONS@", &suggestion_list(suggestions))
            .replace("@INIT_LOG@", "None")
            .replace(
                "@PATH@",
                &serde_json::to_string(path).expect("encode adaptive fixture path"),
            ),
    )
}

/// Copy the native binary into a private directory beside a fake sibling
/// `python` running a fixture planner that serves `suggestions` for the first
/// `complete_after` asks and then answers `search_complete` with `reason`.
#[cfg(unix)]
pub fn installed_adaptive_fixture_completing(
    suggestions: &[u32],
    complete_after: usize,
    reason: &str,
) -> (tempfile::TempDir, PathBuf) {
    let script = COMPLETING_FIXTURE_SCRIPT
        .replace("@SUGGESTIONS@", &suggestion_list(suggestions))
        .replace("@COMPLETE_AFTER@", &complete_after.to_string())
        // JSON string encoding yields a valid Python string literal for the
        // same text.
        .replace(
            "@REASON@",
            &serde_json::to_string(reason).expect("encode fixture reason"),
        )
        .replace("@BOUNDARY@", "")
        .replace("@COLLISION@", "None")
        .replace("@COLLISION_MARKER@", "None")
        .replace("@CONTENTS@", "None");
    install_fixture(&script)
}

/// Inject a foreign artifact pair member from the planner process at the
/// terminal `ask`: fresh-run rotation and the trial have completed, but terminal
/// aggregation cannot start until the fixture replies. The caller places the
/// one-shot marker outside the deleted collision generation, so a resumed
/// invocation exercises byte-identical recovery without another injection.
#[cfg(unix)]
pub fn installed_adaptive_fixture_completing_with_collision(
    suggestions: &[u32],
    complete_after: usize,
    reason: &str,
    collision: &Path,
    marker: &Path,
    contents: &[u8],
) -> (tempfile::TempDir, PathBuf) {
    let collision_json =
        serde_json::to_string(&collision.to_string_lossy()).expect("encode collision path");
    let marker_json =
        serde_json::to_string(&marker.to_string_lossy()).expect("encode collision marker path");
    let contents = format!(
        "bytes({})",
        serde_json::to_string(contents).expect("encode collision contents")
    );
    let script = COMPLETING_FIXTURE_SCRIPT
        .replace("@SUGGESTIONS@", &suggestion_list(suggestions))
        .replace("@COMPLETE_AFTER@", &complete_after.to_string())
        .replace(
            "@REASON@",
            &serde_json::to_string(reason).expect("encode fixture reason"),
        )
        .replace("@BOUNDARY@", "")
        .replace("@COLLISION@", &collision_json)
        .replace("@COLLISION_MARKER@", &marker_json)
        .replace("@CONTENTS@", &contents);
    install_fixture(&script)
}

/// Same as [`installed_adaptive_fixture_completing`], but the terminal
/// `search_complete` also carries the smooth-isotonic planner-latched boundary
/// facts (`boundary_type` / `binding_constraint`), so a test can assert the
/// artifact-boundary projection from the raw `search_history.json`.
#[cfg(unix)]
pub fn installed_adaptive_fixture_completing_with_boundary(
    suggestions: &[u32],
    complete_after: usize,
    reason: &str,
    boundary_type: &str,
    binding_constraint: &str,
) -> (tempfile::TempDir, PathBuf) {
    let boundary = format!(
        ", boundary_type={}, binding_constraint={}",
        serde_json::to_string(boundary_type).expect("encode fixture boundary type"),
        serde_json::to_string(binding_constraint).expect("encode fixture binding constraint"),
    );
    let script = COMPLETING_FIXTURE_SCRIPT
        .replace("@SUGGESTIONS@", &suggestion_list(suggestions))
        .replace("@COMPLETE_AFTER@", &complete_after.to_string())
        .replace(
            "@REASON@",
            &serde_json::to_string(reason).expect("encode fixture reason"),
        )
        .replace("@BOUNDARY@", &boundary)
        .replace("@COLLISION@", "None")
        .replace("@COLLISION_MARKER@", "None")
        .replace("@CONTENTS@", "None");
    install_fixture(&script)
}

#[cfg(unix)]
fn suggestion_list(suggestions: &[u32]) -> String {
    assert!(
        !suggestions.is_empty(),
        "fixture planner needs at least one suggestion"
    );
    let list = suggestions
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    format!("[{list}]")
}

#[cfg(unix)]
fn install_fixture(script: &str) -> (tempfile::TempDir, PathBuf) {
    use std::os::unix::fs::PermissionsExt;

    let directory = tempfile::tempdir().expect("create installed adaptive fixture");
    let binary = directory.path().join("aiperf");
    fs::copy(
        crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf")),
        &binary,
    )
    .expect("copy native binary beside helper");
    let helper = directory.path().join("adaptive_fixture.py");
    // Reuse the real wire digest, including its canonical float encoding; plain
    // json.dumps is frame JSON, not the protocol's recovery digest JSON.
    let script = script.replace(
        "@SOURCE_ROOT@",
        &serde_json::to_string(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../src"))
            .expect("encode planner fixture source root"),
    );
    fs::write(&helper, script).expect("write adaptive protocol fixture");
    // Prefer the project environment, as the real shim needs modern Python.
    // The helper launch clears the environment, so the bare `python3` fallback
    // resolves through `/bin/sh`'s default PATH and never sees an activated
    // venv; set `AIPERF_VENV_PYTHON` (or create the repository `.venv`) to
    // select the interpreter explicitly.
    let interpreter = std::env::var_os("AIPERF_VENV_PYTHON")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let project_python =
                Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.venv/bin/python");
            if project_python.is_file() {
                project_python
            } else {
                PathBuf::from("python3")
            }
        });
    let python = directory.path().join("python");
    fs::write(
        &python,
        format!(
            "#!/bin/sh\nexec '{}' '{}'\n",
            interpreter.to_string_lossy().replace('\'', "'\\''"),
            helper.to_string_lossy().replace('\'', "'\\''"),
        ),
    )
    .expect("write sibling Python wrapper");
    fs::set_permissions(&python, fs::Permissions::from_mode(0o755))
        .expect("make sibling Python wrapper executable");
    (directory, binary)
}
