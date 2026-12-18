// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use aiperf_eval::source::hub::{
    HubClient, HubError,
    config::HubConfig,
    transport::{HubRequest, HubResponse, HubTransport},
};
use aiperf_eval::source::registry::{
    GitRefResolver, RegistryError,
    snapshot::{SnapshotStore, resolve_cached},
};
use std::{cell::RefCell, collections::HashMap};

struct Wire(RefCell<usize>);
impl HubTransport for &Wire {
    fn send(&self, _: HubRequest) -> Result<HubResponse, HubError> {
        *self.0.borrow_mut() += 1;
        Ok(HubResponse {
            status: 200,
            body: br#"{"name":"suite","version":"1","tasks":[]}"#.to_vec(),
            retry_after: None,
            location: None,
            upload_offset: None,
        })
    }
}
struct NoRefs;
impl GitRefResolver for NoRefs {
    fn resolve(&mut self, _: &str, _: &str) -> Result<String, RegistryError> {
        panic!("unexpected Git ref resolution")
    }
}
#[derive(Default)]
struct Store(RefCell<HashMap<String, Vec<u8>>>);
impl SnapshotStore for Store {
    fn read(&self, key: &str) -> Result<Option<Vec<u8>>, RegistryError> {
        Ok(self.0.borrow().get(key).cloned())
    }
    fn write(&self, key: &str, bytes: &[u8]) -> Result<(), RegistryError> {
        self.0.borrow_mut().insert(key.into(), bytes.into());
        Ok(())
    }
}

/// A store that names a cache location, as the file-backed CLI store does.
struct LocatedStore {
    inner: Store,
    location: String,
}
impl SnapshotStore for LocatedStore {
    fn read(&self, key: &str) -> Result<Option<Vec<u8>>, RegistryError> {
        self.inner.read(key)
    }
    fn write(&self, key: &str, bytes: &[u8]) -> Result<(), RegistryError> {
        self.inner.write(key, bytes)
    }
    fn describe_location(&self) -> Option<String> {
        Some(self.location.clone())
    }
}

#[test]
fn offline_miss_names_the_selector_the_cache_root_and_the_remediation() {
    let wire = Wire(RefCell::new(0));
    let hub = HubClient::with_transport(HubConfig::anonymous().unwrap(), &wire);
    let store = LocatedStore {
        inner: Store::default(),
        location: "/var/cache/aiperf/eval".to_owned(),
    };
    let error = resolve_cached(&hub, "acme/nowhere", &mut NoRefs, &store, true)
        .err()
        .expect("an uncached offline selector must refuse");
    let message = error.to_string();
    assert_eq!(
        message,
        "Harbor dataset source: --offline: no validated cached snapshot for selector \
         'acme/nowhere' under /var/cache/aiperf/eval; run once online to populate the cache"
    );
    assert_eq!(
        *wire.0.borrow(),
        0,
        "an offline miss must not contact the Hub to discover it is uncached"
    );
}

#[test]
fn offline_miss_without_a_named_location_still_names_the_selector() {
    let wire = Wire(RefCell::new(0));
    let hub = HubClient::with_transport(HubConfig::anonymous().unwrap(), &wire);
    let store = Store::default();
    let error = resolve_cached(&hub, "suite@9", &mut NoRefs, &store, true)
        .err()
        .expect("an uncached offline selector must refuse");
    let message = error.to_string();
    assert_eq!(
        message,
        "Harbor dataset source: --offline: no validated cached snapshot for selector \
         'suite@9'; run once online to populate the cache"
    );
    assert_eq!(*wire.0.borrow(), 0, "an offline miss must not contact Hub");
}

#[test]
fn exact_selector_offline_snapshot_never_contacts_hub_or_git() {
    let wire = Wire(RefCell::new(0));
    let hub = HubClient::with_transport(HubConfig::anonymous().unwrap(), &wire);
    let store = Store::default();
    let online = resolve_cached(&hub, "suite@1", &mut NoRefs, &store, false).unwrap();
    let offline = resolve_cached(&hub, "suite@1", &mut NoRefs, &store, true).unwrap();
    assert_eq!(online.release, offline.release);
    assert_eq!(*wire.0.borrow(), 1);
    assert!(resolve_cached(&hub, "suite@2", &mut NoRefs, &store, true).is_err());
    assert_eq!(*wire.0.borrow(), 1);
    for bytes in store.0.borrow_mut().values_mut() {
        *bytes = b"corrupt snapshot".to_vec();
    }
    assert!(resolve_cached(&hub, "suite@1", &mut NoRefs, &store, true).is_err());
    assert_eq!(*wire.0.borrow(), 1);
}
