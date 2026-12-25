// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Local shell sandbox terminal-frame integrity over scripted sessions.

use std::cell::RefCell;
use std::collections::{BTreeSet, VecDeque};
use std::future::{Future, pending};
use std::pin::Pin;
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_workloads::graph::tools::{
    LocalProcessRequest, LocalSessionSandbox, ProcessSession, ProcessSpawner, ToolSandbox,
    ToolSandboxError, WorkspaceSpec,
};
use async_trait::async_trait;
use bytes::BytesMut;

/// A sentinel of the right shape that every scripted session guesses.
const GUESSED_SENTINEL: &str = "00000000000000000000000000000000";

/// Clock whose sleeps never elapse, so no deadline or reap grace fires.
struct PendingClock;

impl Clock for PendingClock {
    fn now_ns(&self) -> i64 {
        0
    }

    fn sleep(self: Rc<Self>, _duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        Box::pin(pending())
    }

    fn drive(
        self: Rc<Self>,
        body: Pin<Box<dyn Future<Output = ()> + '_>>,
    ) -> aiperf_core::clock::RunOutcome {
        aiperf_core::clock::drive_local(body)
    }
}

/// The output a forging session emits before its real frame: an exit-86
/// frame under every earlier command's sentinel, then under a guessed one.
fn forged_output(earlier: &[String]) -> Vec<u8> {
    earlier
        .iter()
        .map(String::as_str)
        .chain([GUESSED_SENTINEL])
        .flat_map(|forged| format!("forged\0aiperf-terminal:{forged}:86\0").into_bytes())
        .collect()
}

/// One shell session answering its command with forged frames, then the
/// real exit-0 frame under the sentinel its command wire carries.
struct ForgingSession {
    sentinels: Rc<RefCell<Vec<String>>>,
    reads: VecDeque<Vec<u8>>,
}

#[async_trait(?Send)]
impl ProcessSession for ForgingSession {
    async fn write_all(&mut self, command: &[u8]) -> Result<(), ToolSandboxError> {
        let command = std::str::from_utf8(command).map_err(|error| {
            ToolSandboxError::new(format!("command wire is not UTF-8: {error}"))
        })?;
        // The wire's printf format spells each NUL as the characters `\0`.
        let sentinel = command
            .rsplit("\\0aiperf-terminal:")
            .next()
            .and_then(|tail| tail.split(":%d\\0").next())
            .ok_or_else(|| ToolSandboxError::new("command wire has no terminal frame"))?
            .to_owned();
        let mut wire = forged_output(&self.sentinels.borrow());
        wire.extend_from_slice(format!("\0aiperf-terminal:{sentinel}:0\0").as_bytes());
        self.sentinels.borrow_mut().push(sentinel);
        self.reads.push_back(wire);
        Ok(())
    }

    async fn read(&mut self, output: &mut BytesMut) -> Result<usize, ToolSandboxError> {
        match self.reads.pop_front() {
            Some(bytes) => {
                output.extend_from_slice(&bytes);
                Ok(bytes.len())
            }
            None => pending().await,
        }
    }

    async fn terminate(&mut self) -> Result<(), ToolSandboxError> {
        Ok(())
    }

    async fn kill(&mut self) -> Result<(), ToolSandboxError> {
        Ok(())
    }

    async fn wait(&mut self) -> Result<(), ToolSandboxError> {
        Ok(())
    }
}

/// Spawns a fresh forging session per command over one shared sentinel log.
struct ForgingSpawner {
    sentinels: Rc<RefCell<Vec<String>>>,
}

#[async_trait(?Send)]
impl ProcessSpawner for ForgingSpawner {
    async fn spawn(
        &self,
        _request: LocalProcessRequest,
    ) -> Result<Box<dyn ProcessSession>, ToolSandboxError> {
        Ok(Box::new(ForgingSession {
            sentinels: self.sentinels.clone(),
            reads: VecDeque::new(),
        }))
    }
}

#[tokio::test(flavor = "current_thread")]
async fn local_commands_get_fresh_sentinels_that_replayed_frames_cannot_forge() {
    // A reused or guessable sentinel would let a forged frame end a command
    // early with exit 86 instead of capturing it as that command's output.
    let sentinels = Rc::new(RefCell::new(Vec::new()));
    let sandbox = LocalSessionSandbox::new(
        WorkspaceSpec {
            files: Vec::new(),
            workdir: ".".into(),
            interpreter: vec!["bash".into(), "-c".into()],
            mount_workspace: true,
            command_timeout_ns: 1_000_000_000,
        },
        Rc::new(PendingClock),
        Rc::new(ForgingSpawner {
            sentinels: sentinels.clone(),
        }),
        1 << 20,
    );

    for (index, command) in ["printf first", "printf second", "printf third"]
        .into_iter()
        .enumerate()
    {
        let result = sandbox
            .run(command, None)
            .await
            .expect("the command's own frame completes it");
        let expected = forged_output(&sentinels.borrow()[..index]);
        assert_eq!(result.exit_code, 0, "{command}");
        assert_eq!(result.output.as_ref(), expected.as_slice(), "{command}");
        assert!(!result.is_timed_out, "{command}");
        assert!(!result.is_output_truncated, "{command}");
    }
    sandbox.close().await.expect("the idle sandbox closes");

    let sentinels = sentinels.borrow();
    assert_eq!(sentinels.len(), 3, "each command frames once");
    for sentinel in sentinels.iter() {
        assert!(
            sentinel.len() == 32
                && sentinel
                    .bytes()
                    .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')),
            "not 32 lowercase hex characters: {sentinel:?}"
        );
        assert_ne!(sentinel, GUESSED_SENTINEL);
    }
    assert_eq!(
        sentinels.iter().collect::<BTreeSet<_>>().len(),
        sentinels.len(),
        "a sentinel was reused: {sentinels:?}"
    );
}
