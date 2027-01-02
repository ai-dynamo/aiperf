// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use aiperf_eval::source::{cache::CacheOptions, hub_cache::MetadataCache};

#[test]
fn snapshots_refresh_atomically_but_never_follow_symlink_targets() {
    let root = tempfile::tempdir().unwrap();
    let options = CacheOptions {
        root: root.path().join("cache"),
        offline: false,
        allow_full_tree: false,
    };
    let cache = MetadataCache::open(&options).unwrap();
    assert_eq!(cache.root(), options.root.as_path());
    let key = "a".repeat(64);
    assert!(cache.read(&key).unwrap().is_none());
    cache.write(&key, b"first").unwrap();
    assert_eq!(cache.read(&key).unwrap().unwrap(), b"first");
    cache.write(&key, b"second").unwrap();
    assert_eq!(cache.read(&key).unwrap().unwrap(), b"second");
    assert!(cache.write("../escape", b"unsafe").is_err());
    let outside = root.path().join("outside");
    std::fs::write(&outside, b"untouched").unwrap();
    let path = options.root.join(format!("hub-metadata-{key}.json"));
    std::fs::remove_file(&path).unwrap();
    std::os::unix::fs::symlink(&outside, &path).unwrap();
    assert!(cache.read(&key).is_err());
    assert!(cache.write(&key, b"unsafe").is_err());
    assert_eq!(std::fs::read(outside).unwrap(), b"untouched");
}
