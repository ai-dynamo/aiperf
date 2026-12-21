// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Windows job-object control: a suspended provider job owns and terminates
//! descendant pipe writers.

use aiperf_kube::client::integration_support::windows_job::JobProbe as Job;
use std::{process::Stdio, time::Duration};
use tokio::io::AsyncReadExt as _;

#[tokio::test]
async fn suspended_provider_job_owns_and_terminates_descendant_pipe_writers() {
    use windows_sys::Win32::System::Threading::CREATE_SUSPENDED;
    let mut child = tokio::process::Command::new("cmd.exe")
        .args(["/D", "/C", "ping -n 60 127.0.0.1"])
        .creation_flags(CREATE_SUSPENDED)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let job = match Job::attach(&child) {
        Ok(job) => job,
        Err(error) => {
            let _ = child.kill().await;
            panic!("{error}");
        }
    };
    let mut stdout = child.stdout.take().unwrap();
    let mut first = [0];
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(15), stdout.read(&mut first))
            .await
            .unwrap()
            .unwrap(),
        1
    );
    job.kill();
    let status = tokio::time::timeout(Duration::from_secs(15), child.wait())
        .await
        .unwrap()
        .unwrap();
    assert!(!status.success());
    // A surviving ping descendant would keep the inherited pipe open.
    let mut remainder = Vec::new();
    tokio::time::timeout(Duration::from_secs(15), stdout.read_to_end(&mut remainder))
        .await
        .unwrap()
        .unwrap();
}
