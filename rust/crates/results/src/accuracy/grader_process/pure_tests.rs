// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure grader framing and batching invariants.

use super::*;

fn grade_items(count: u32) -> Vec<GradeItem> {
    (0..count)
        .map(|index| GradeItem {
            index,
            response: format!("response {index}"),
            ground_truth: format!("gold {index}"),
        })
        .collect()
}

#[tokio::test]
async fn sub_batching_respects_the_count_cap() {
    let items = grade_items(130);
    let batches = split_into_sub_batches(&items, MAX_ITEMS_PER_REQUEST);
    assert_eq!(batches.len(), 3);
    assert_eq!(batches[0].len(), 64);
    assert_eq!(batches[1].len(), 64);
    assert_eq!(batches[2].len(), 2);
    // Contiguity: indices stay ordered across batch boundaries.
    let flat: Vec<u32> = batches
        .iter()
        .flat_map(|batch| batch.iter().map(|item| item.index))
        .collect();
    assert_eq!(flat, (0..130).collect::<Vec<u32>>());
}

#[tokio::test]
async fn sub_batching_respects_the_byte_budget() {
    let big = "x".repeat(1024 * 1024);
    let items: Vec<GradeItem> = (0..64)
        .map(|index| GradeItem {
            index,
            response: big.clone(),
            ground_truth: String::new(),
        })
        .collect();
    let batches = split_into_sub_batches(&items, MAX_ITEMS_PER_REQUEST);
    // 64 x ~1 MiB items must split well before the (frame cap / 3) budget.
    assert!(batches.len() >= 2);
    for batch in &batches {
        let bytes: usize = batch
            .iter()
            .map(|item| item.response.len() + item.ground_truth.len())
            .sum();
        assert!(bytes <= REQUEST_BYTE_BUDGET);
    }
}

#[test]
fn encoded_json_string_len_matches_serde_json() {
    // The budget must be the encoded truth: quotes, backslashes, short and
    // long control escapes, multibyte UTF-8, and NULs all pinned against the
    // serializer.
    for probe in [
        "",
        "plain ascii",
        "quote \" and backslash \\",
        "tab\tnewline\ncarriage\ronly",
        "nul\u{0}bytes\u{1}here\u{1F}",
        "unicode 中=5 θβ \u{1D7D8}💾",
        "\u{7F}del-and-edge\u{1F}\u{0}",
    ] {
        assert_eq!(
            encoded_json_string_len(probe),
            serde_json::to_vec(probe).expect("encode probe").len(),
            "{probe:?}"
        );
    }
}

#[test]
fn sub_batching_budgets_encoded_bytes_not_raw() {
    // Repro shape: twelve 1 MiB all-NUL responses are ~12.7 MB raw
    // but ~75.5 MB on the wire (\u0000 is six bytes per raw byte). Raw
    // budgeting would ship one oversized request and fault the pool.
    let nul_heavy = "\u{0}".repeat(1024 * 1024);
    let items: Vec<GradeItem> = (0..12)
        .map(|index| GradeItem {
            index,
            response: nul_heavy.clone(),
            ground_truth: String::new(),
        })
        .collect();
    let batches = split_into_sub_batches(&items, MAX_ITEMS_PER_REQUEST);
    assert!(
        batches.len() >= 2,
        "12 escape-heavy 1 MiB items must split; got {}",
        batches.len()
    );
    for batch in batches {
        let encoded: usize = batch
            .iter()
            .map(|item| {
                encoded_json_string_len(&item.response)
                    + encoded_json_string_len(&item.ground_truth)
            })
            .sum();
        assert!(
            encoded <= REQUEST_BYTE_BUDGET,
            "encoded batch {encoded} exceeds the budget"
        );
    }
}

#[test]
fn sub_batching_partitions_by_pool_width() {
    // 128 items over an 8-member pool: the width target (ceil(128/8) = 16)
    // beats the 64-item protocol cap so every member works each wave.
    let items = grade_items(128);
    let batches = split_into_sub_batches(&items, 16);
    assert_eq!(batches.len(), 8);
    assert!(batches.iter().all(|batch| batch.len() == 16));
    let flat: Vec<u32> = batches
        .iter()
        .flat_map(|batch| batch.iter().map(|item| item.index))
        .collect();
    assert_eq!(flat, (0..128).collect::<Vec<u32>>());
    // The protocol cap still wins when the width target exceeds it.
    let capped = split_into_sub_batches(&grade_items(130), MAX_ITEMS_PER_REQUEST);
    assert_eq!(capped.len(), 3);
}

#[test]
fn default_pool_size_retains_the_subprocess_ceiling() {
    for (width, expected) in [(0, 1), (1, 1), (4, 4), (8, 8), (64, 8), (usize::MAX, 8)] {
        assert_eq!(pool_size_for_parallelism(width), expected, "width={width}");
    }
    assert!((1..=8).contains(&default_pool_size()));
}

/// The crate-wide guard shared with the worker's resolver tests.
fn guard() -> std::sync::MutexGuard<'static, ()> {
    crate::accuracy::ACCURACY_PYTHON_TEST_GUARD
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Owns the variable for the duration of one test and restores it.
struct AccuracyPythonEnv(Option<OsString>);

impl AccuracyPythonEnv {
    fn set(value: &str) -> Self {
        let previous = aiperf_core::env::read_raw_os("AIPERF_ACCURACY_PYTHON");
        // SAFETY: serialized by the crate-wide ACCURACY_PYTHON_TEST_GUARD;
        // restored on drop.
        unsafe { std::env::set_var("AIPERF_ACCURACY_PYTHON", value) };
        Self(previous)
    }

    fn unset() -> Self {
        let previous = aiperf_core::env::read_raw_os("AIPERF_ACCURACY_PYTHON");
        // SAFETY: see `set`.
        unsafe { std::env::remove_var("AIPERF_ACCURACY_PYTHON") };
        Self(previous)
    }
}

impl Drop for AccuracyPythonEnv {
    fn drop(&mut self) {
        match self.0.take() {
            // SAFETY: see `set`.
            Some(previous) => unsafe { std::env::set_var("AIPERF_ACCURACY_PYTHON", previous) },
            // SAFETY: see `set`.
            None => unsafe { std::env::remove_var("AIPERF_ACCURACY_PYTHON") },
        }
    }
}

#[test]
fn the_grader_pool_defaults_to_the_sibling_interpreter() {
    let _guard = guard();
    let _env = AccuracyPythonEnv::unset();
    let expected = std::env::current_exe()
        .expect("current exe")
        .parent()
        .expect("parent")
        .join(sibling_python_name());
    assert_eq!(installed_shim_invocation().expect("resolve"), expected);
}

#[test]
fn a_set_accuracy_python_overrides_the_grader_pool_interpreter() {
    let _guard = guard();
    let dir = tempfile::tempdir().expect("tempdir");
    let interpreter = dir.path().join("venv-python");
    std::fs::write(&interpreter, b"#!/bin/sh\nexit 0\n").expect("write");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mut permissions = std::fs::metadata(&interpreter)
            .expect("metadata")
            .permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(&interpreter, permissions).expect("chmod");
    }
    let _env = AccuracyPythonEnv::set(&interpreter.to_string_lossy());
    assert_eq!(
        installed_shim_invocation().expect("resolve"),
        interpreter,
        "the pool must honor the operator's interpreter override"
    );
}

#[cfg(unix)]
fn relative_from(cwd: &Path, target: &Path) -> PathBuf {
    let cwd_parts: Vec<_> = cwd.components().collect();
    let target_parts: Vec<_> = target.components().collect();
    let shared = cwd_parts
        .iter()
        .zip(&target_parts)
        .take_while(|(left, right)| left == right)
        .count();
    let mut relative = PathBuf::new();
    for _ in shared..cwd_parts.len() {
        relative.push("..");
    }
    for component in &target_parts[shared..] {
        relative.push(component.as_os_str());
    }
    relative
}

#[cfg(unix)]
#[test]
fn a_relative_accuracy_python_is_rebased_without_canonicalizing() {
    use std::os::unix::fs::{PermissionsExt as _, symlink};

    let _guard = guard();
    let cwd = std::env::current_dir().expect("invoking process cwd");
    let target_dir = tempfile::tempdir().expect("interpreter target directory");
    let target = target_dir.path().join("python");
    std::fs::write(&target, b"#!/bin/sh\nexit 0\n").expect("write interpreter target");
    let mut permissions = std::fs::metadata(&target)
        .expect("target metadata")
        .permissions();
    permissions.set_mode(0o755);
    std::fs::set_permissions(&target, permissions).expect("make target executable");

    let link_dir = tempfile::tempdir().expect("relative override directory");
    let link = link_dir.path().join("venv/bin/python");
    std::fs::create_dir_all(link.parent().expect("link parent")).expect("create venv bin");
    symlink(&target, &link).expect("create interpreter symlink");
    let relative = relative_from(&cwd, &link);
    let _env = AccuracyPythonEnv::set(&relative.to_string_lossy());

    let resolved = installed_shim_invocation().expect("resolve relative interpreter");
    assert_eq!(resolved, cwd.join(relative));
    assert_eq!(
        std::fs::read_link(resolved).expect("preserve interpreter symlink"),
        target,
        "resolving the link would discard the virtual environment"
    );
}

#[test]
fn an_unusable_accuracy_python_refuses_the_grader_pool_by_name() {
    let _guard = guard();
    let dir = tempfile::tempdir().expect("tempdir");
    let missing = dir.path().join("no-such-interpreter");
    let _env = AccuracyPythonEnv::set(&missing.to_string_lossy());
    let error = installed_shim_invocation().expect_err("a missing interpreter must refuse");
    assert!(matches!(error, GraderProcessError::PythonProgram(_)));
    assert!(
        error.to_string().contains("AIPERF_ACCURACY_PYTHON"),
        "{error}"
    );
}
