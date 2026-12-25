// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A hub plugin slot abandoned by a panicked holder is distributed
//! coordination state: registration refuses it with a typed error naming the
//! slot, before any of the plugin's handlers reach the shared velo.

use std::collections::{BTreeSet, HashSet};

use aiperf_core::protocol::controller::join::TrustMode;
use aiperf_engine::distributed::admitted_session::AdmittedSessionGuard;
use aiperf_engine::distributed::hub::{ARTIFACT_PREFIX, ArtifactHubPlugin, Hub, HubError};
use aiperf_engine::distributed::transport::connect::{BindSpec, build_velo};

fn artifact_plugin(root: &std::path::Path) -> ArtifactHubPlugin {
    ArtifactHubPlugin::new_for_probe(
        root.join("landing"),
        HashSet::from(["inputs.json".to_owned()]),
        AdmittedSessionGuard::controller(TrustMode::Token, 1).expect("controller guard"),
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_poisoned_artifact_receiver_slot_refuses_registration_before_installing_handlers() {
    let dir = tempfile::tempdir().expect("artifact scratch");
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("hub listener");
    let velo = build_velo(BindSpec::TcpListener(listener))
        .await
        .expect("hub velo");

    let poisoned = artifact_plugin(dir.path());
    let slot = poisoned.receiver_slot();
    let poisoner = std::sync::Arc::clone(&slot);
    let _ = std::thread::spawn(move || {
        let _guard = poisoner.lock().expect("fresh slot");
        panic!("poison the artifact receiver slot for the test");
    })
    .join();
    assert!(slot.is_poisoned());

    // Velo registers handlers by plain map insert (a duplicate name
    // overwrites), so only the handler set itself can show that a refused
    // registration installed nothing.
    let handlers = |velo: &velo::Velo| -> BTreeSet<String> {
        velo.list_local_handlers().into_iter().collect()
    };
    let shared = std::sync::Arc::clone(&velo);
    let before = handlers(&shared);
    let mut hub = Hub::new(velo);
    match hub.register(Box::new(poisoned)) {
        Err(HubError::PoisonedState { prefix, state }) => {
            assert_eq!(prefix, ARTIFACT_PREFIX);
            assert_eq!(state, "artifact receiver slot");
        }
        other => panic!("expected PoisonedState, got {other:?}"),
    }
    assert_eq!(
        hub.prefixes().count(),
        0,
        "the refused prefix is rolled back"
    );

    assert_eq!(
        handlers(&shared),
        before,
        "a refused registration leaves no handler on the shared velo"
    );

    // Positive control: a healthy registration on the same velo does install
    // artifact handlers, so the unchanged set above is not vacuous.
    let healthy = artifact_plugin(dir.path());
    let healthy_slot = healthy.receiver_slot();
    hub.register(Box::new(healthy))
        .expect("a healthy artifact plugin registers on the same velo");
    assert!(
        healthy_slot.lock().expect("healthy slot").is_some(),
        "the healthy registration captured its receiver"
    );
    let installed = handlers(&shared);
    assert!(
        installed.is_superset(&before) && installed.len() > before.len(),
        "a healthy registration installs artifact handlers: {before:?} -> {installed:?}"
    );
}
