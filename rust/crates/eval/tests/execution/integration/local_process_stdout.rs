// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Chunked local-adapter stdout framing: one read serves a whole chunk of the
//! child's output, so the frame cap, the terminator rule and the single absolute
//! deadline hold for a chunked read.

use std::collections::BTreeMap;
use std::time::Duration;

use aiperf_eval::execution::LocalAdapterSpawner;
use aiperf_eval::execution::contracts::adapter_supervision::{
    AdapterLifecycleDeadlines, AdapterProcess, AdapterSpawnRequest, AdapterSpawner, CancelReason,
};

/// Spawns one local adapter whose stdout is the supplied shell script.
///
/// The returned lease keeps the fixture root alive for the child's lifetime.
async fn spawn(
    script: &str,
    max_stdout_bytes: usize,
) -> (Box<dyn AdapterProcess>, tempfile::TempDir) {
    let root = tempfile::tempdir().expect("temporary local adapter root");
    let request = AdapterSpawnRequest::for_non_model_adapter(
        ["/bin/sh".to_owned(), "-c".to_owned(), script.to_owned()],
        BTreeMap::new(),
        AdapterLifecycleDeadlines::default(),
    )
    .expect("fixture local spawn request is valid")
    .with_output_limits(max_stdout_bytes, 8)
    .expect("fixture output cap is valid");
    let mut transaction = LocalAdapterSpawner::new(root.path())
        .begin_spawn(request)
        .expect("local adapter starts");
    let process = transaction
        .await_process()
        .await
        .expect("local adapter launch completes");
    (process, root)
}

/// Releases the fixture child and its lease after a framing assertion.
async fn retire(mut process: Box<dyn AdapterProcess>) {
    process
        .close_stdin()
        .await
        .expect("local adapter stdin closes");
    process
        .cancel(CancelReason::HostShutdown, Duration::from_secs(1))
        .await
        .expect("local adapter cancellation succeeds");
    process
        .reap(Duration::from_secs(1))
        .await
        .expect("local adapter reaps");
}

/// One child writes two frames before the reader asks for either.
#[tokio::test(flavor = "current_thread")]
async fn local_process_retains_a_second_frame_consumed_by_one_read() {
    let (mut process, _root) = spawn("printf 'one\\ntwo\\n'; IFS= read -r hold", 64).await;
    assert_eq!(
        process
            .read_stdout_frame(64, Duration::from_secs(2))
            .await
            .expect("first frame is framed"),
        b"one\n"
    );
    assert_eq!(
        process
            .read_stdout_frame(64, Duration::from_secs(2))
            .await
            .expect("the retained second frame is not lost"),
        b"two\n"
    );
    retire(process).await;
}

/// A frame larger than one read chunk is reassembled, not truncated.
#[tokio::test(flavor = "current_thread")]
async fn local_process_reassembles_a_frame_across_read_chunks() {
    let (mut process, _root) = spawn(
        "printf '%20000s' '' | tr ' ' x; printf '\\n'; IFS= read -r hold",
        32768,
    )
    .await;
    let frame = process
        .read_stdout_frame(32768, Duration::from_secs(5))
        .await
        .expect("a multi-chunk frame is framed");
    assert_eq!(frame.len(), 20001);
    assert!(frame[..20000].iter().all(|byte| *byte == b'x'));
    assert_eq!(frame[20000], b'\n');
    retire(process).await;
}

/// The frame budget is one absolute deadline, and the partial frame it
/// interrupted is retained for the retry instead of being discarded.
#[tokio::test(flavor = "current_thread")]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
async fn local_process_retains_a_partial_frame_across_a_deadline_error() {
    let (mut process, _root) = spawn(
        "printf 'ab'; sleep 0.30; printf 'cd\\n'; IFS= read -r hold",
        64,
    )
    .await;
    let error = process
        .read_stdout_frame(64, Duration::from_millis(150))
        .await
        .expect_err("the frame cannot renew its deadline per read");
    assert!(error.to_string().contains("stdout deadline elapsed"));
    assert_eq!(
        process
            .read_stdout_frame(64, Duration::from_secs(2))
            .await
            .expect("the interrupted partial frame is retained, not discarded"),
        b"abcd\n"
    );
    retire(process).await;
}

/// The cap still refuses a frame one byte past the limit, and the retained
/// buffer does not turn an unterminated long frame into a success.
#[tokio::test(flavor = "current_thread")]
async fn local_process_still_enforces_the_frame_cap_on_a_chunked_read() {
    let (mut process, _root) = spawn("head -c 1024 /dev/zero; IFS= read -r hold", 8).await;
    let error = process
        .read_stdout_frame(8, Duration::from_secs(2))
        .await
        .expect_err("unterminated stdout must fail at max plus one byte");
    assert!(
        error
            .to_string()
            .contains("stdout frame exceeds 8 bytes (9 bytes)"),
        "the cap error must report exactly max_bytes + 1 observed bytes, not the \
         retained buffer length: {error}"
    );
    retire(process).await;
}
