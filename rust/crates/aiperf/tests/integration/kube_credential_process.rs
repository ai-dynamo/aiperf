// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native kernel and transport timing controls for credential-process observation.

use aiperf_kube::client::integration_support::credentials::{
    AuthorityProbe as Authority, GroupProbe as Group, observe_exit,
};
use kube::Config;

fn exec(script: &str) -> (Config, Authority) {
    let mut config = Config::new("http://127.0.0.1:1234".parse().unwrap());
    config.auth_info.exec = Some(serde_json::from_value(serde_json::json!({
        "command":"/bin/sh", "args":["-c", script], "apiVersion":"client.authentication.k8s.io/v1", "interactiveMode":"Never"
    })).unwrap());
    let authority = Authority::capture(&config).unwrap().unwrap();
    (config, authority)
}

#[tokio::test]
async fn exit_observation_keeps_the_child_waitable_until_group_cleanup() {
    let mut exits = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::child()).unwrap();
    let mut child = tokio::process::Command::new("/bin/sh")
        .args(["-c", "exit 7"])
        .process_group(0)
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let group = Group::for_child(&child).unwrap();
    for _ in 0..2 {
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            observe_exit(group.pid(), &mut exits),
        )
        .await
        .unwrap()
        .unwrap();
    }
    // A second WNOWAIT observation would fail with ECHILD if the first reaped.
    group.kill();
    assert_eq!(child.wait().await.unwrap().code(), Some(7));
    assert!(observe_exit(group.pid(), &mut exits).await.is_err());
}

#[tokio::test]
async fn successful_provider_exit_kills_descendants_holding_output_pipes() {
    let (_, authority) = exec("sleep 60 & printf 'provider-result'");
    assert_eq!(
        tokio::time::timeout(std::time::Duration::from_secs(5), authority.run())
            .await
            .unwrap()
            .unwrap(),
        b"provider-result"
    );
}

#[tokio::test(start_paused = true)]
async fn silent_provider_times_out_and_reaps_its_process_group() {
    let directory = tempfile::tempdir().unwrap();
    let provider_file = directory.path().join("provider.pid");
    let descendant_file = directory.path().join("descendant.pid");
    let (_, authority) = exec(&format!(
        "printf '%s' $$ >'{}'; sleep 3600 & printf '%s' $! >'{}'; wait",
        provider_file.display(),
        descendant_file.display()
    ));
    let started = tokio::time::Instant::now();

    // Tokio's paused clock cannot watchdog a regression in the timeout being
    // tested. This real-thread watchdog covers process startup, the virtual
    // deadline, and process-group reaping independently.
    let (expired_sender, expired_receiver) = tokio::sync::oneshot::channel();
    let (finished_sender, finished_receiver) = std::sync::mpsc::channel();
    let watchdog = std::thread::spawn(move || {
        if finished_receiver
            .recv_timeout(std::time::Duration::from_secs(15))
            .is_err()
        {
            let _ = expired_sender.send(());
        }
    });
    let observed = async {
        let running = tokio::spawn(async move { authority.run().await });
        let (provider, descendant): (i32, i32) = loop {
            assert!(
                !running.is_finished(),
                "provider exited before publishing its pids"
            );
            let provider = std::fs::read_to_string(&provider_file)
                .ok()
                .and_then(|text| text.trim().parse().ok());
            let descendant = std::fs::read_to_string(&descendant_file)
                .ok()
                .and_then(|text| text.trim().parse().ok());
            if let (Some(provider), Some(descendant)) = (provider, descendant) {
                break (provider, descendant);
            }
            tokio::task::yield_now().await;
        };
        let error = running.await.unwrap().unwrap_err();
        (error, provider, descendant)
    };
    let (error, provider, descendant) = tokio::select! {
        observed = observed => observed,
        _ = expired_receiver => panic!("credential deadline regression escaped its real-clock watchdog"),
    };
    let _ = finished_sender.send(());
    watchdog.join().unwrap();

    let diagnostic = format!("{error:#}");
    assert!(diagnostic.contains("/bin/sh"), "{diagnostic}");
    assert!(diagnostic.contains("60 seconds"), "{diagnostic}");
    assert!(!diagnostic.contains("provider.pid"), "{diagnostic}");
    // The provider deadline and separate bounded caller reap both advance the
    // paused clock.
    assert!(started.elapsed() <= std::time::Duration::from_secs(65));
    for (role, pid) in [("provider", provider), ("descendant", descendant)] {
        let gone_by = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            if unsafe { libc::kill(pid, 0) } == -1
                && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
            {
                break;
            }
            assert!(
                std::time::Instant::now() < gone_by,
                "{role} survived its execution deadline or was not reaped"
            );
            // Let the eventual-reap task run on this current-thread runtime.
            tokio::task::yield_now().await;
        }
    }
}
