// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use aiperf_eval::model::wire::dataset::DatasetTaskSource;
use aiperf_eval::source::hub::models::{LegacyDataset, LegacyTask};
use aiperf_eval::source::registry::{
    GitRefResolver, RegistryError, default_version, resolve_legacy,
};

#[derive(Default)]
struct Refs(usize);
impl GitRefResolver for Refs {
    fn resolve(&mut self, _: &str, reference: &str) -> Result<String, RegistryError> {
        assert_eq!(reference, "HEAD");
        self.0 += 1;
        Ok("a".repeat(40))
    }
}

#[test]
fn namespaced_references_never_probe_the_legacy_service() {
    use aiperf_eval::source::hub::{
        HubClient, HubError,
        config::{HubConfig, PACKAGE_URL},
        transport::{HubRequest, HubResponse, HubTransport},
    };
    struct PackageOnly(std::cell::Cell<usize>);
    impl HubTransport for &PackageOnly {
        fn send(&self, request: HubRequest) -> Result<HubResponse, HubError> {
            assert!(request.url.as_str().starts_with(&format!("{PACKAGE_URL}/")));
            self.0.set(self.0.get() + 1);
            Ok(HubResponse {
                status: 404,
                body: b"{}".to_vec(),
                retry_after: None,
                location: None,
                upload_offset: None,
            })
        }
    }
    for reference in ["org/dataset", "org/dataset@latest"] {
        let transport = PackageOnly(std::cell::Cell::new(0));
        let client = HubClient::with_transport(HubConfig::anonymous().unwrap(), &transport);
        let mut refs = Refs::default();
        assert!(aiperf_eval::source::registry::resolve(&client, reference, &mut refs).is_err());
        assert_eq!(transport.0.get(), 1);
        assert_eq!(refs.0, 0);
    }
}

#[test]
fn version_order_matches_harbor_including_equivalent_spelling() {
    for (input, expected) in [
        (vec!["2", "head", "99"], "head"),
        (vec!["release-z", "1.0", "2.0rc1"], "2.0rc1"),
        (vec!["1.0.0", "1.0"], "1.0.0"),
        (vec!["z", "a"], "z"),
    ] {
        assert_eq!(
            default_version(&input.into_iter().map(str::to_owned).collect::<Vec<_>>()).unwrap(),
            expected
        );
    }
    assert!(default_version(&[]).is_err());
}

#[test]
fn real_harbor_names_refs_duplicate_rules_and_root_paths_are_preserved() {
    let task = LegacyTask {
        name: "vue.$destroy".into(),
        git_url: Some("https://example.invalid/tasks.git".into()),
        git_commit_id: Some("HEAD".into()),
        path: "./".into(),
    };
    let mut other = task.clone();
    other.path = "tasks/other".into();
    let dataset = LegacyDataset {
        name: "scale-ai/swe-atlas-qna".into(),
        version: "head".into(),
        description: None,
        tasks: vec![task.clone(), task, other],
        metrics: Vec::new(),
    };
    let mut refs = Refs::default();
    let resolved = resolve_legacy(dataset, "https://example.invalid", &mut refs).unwrap();
    assert_eq!(refs.0, 1, "pin one shared unresolved ref only once");
    assert_eq!(resolved.release.members().len(), 2);
    assert_eq!(resolved.warnings.len(), 1);
    assert_eq!(resolved.release.members()[0].name, "vue.$destroy");
    assert!(
        matches!(&resolved.release.members()[0].source, DatasetTaskSource::Git { path, commit, .. } if path == "." && commit == &"a".repeat(40))
    );
    assert_eq!(resolved.release.members()[1].name, "vue.$destroy");
    let root = &resolved.release.members()[0];
    let nested = &resolved.release.members()[1];
    assert_eq!(nested.filter_name(), "other");
    assert_eq!(
        root.filter_name(),
        aiperf_eval::model::wire::import::source_name::git_task_cache_name(
            "https://example.invalid/tasks.git",
            Some("HEAD"),
            ".",
        ),
        "a repository-root task keeps Harbor's GitTaskId-derived root identity"
    );
    assert_ne!(root.filter_name(), nested.filter_name());
}

#[test]
fn root_task_filter_names_are_non_empty_and_distinguish_repositories() {
    let root_task = |url: &str| LegacyDataset {
        name: "root-tasks".into(),
        version: "1".into(),
        description: None,
        tasks: vec![LegacyTask {
            name: "same-authored-name".into(),
            git_url: Some(url.into()),
            git_commit_id: Some("a".repeat(40)),
            path: "./".into(),
        }],
        metrics: Vec::new(),
    };
    let resolve = |url: &str| {
        let resolved = resolve_legacy(
            root_task(url),
            "https://example.invalid",
            &mut Refs::default(),
        )
        .unwrap();
        let name = resolved.release.members()[0].filter_name().into_owned();
        let expected = aiperf_eval::model::wire::import::source_name::git_task_cache_name(
            url,
            Some(&"a".repeat(40)),
            ".",
        );
        assert_eq!(
            name, expected,
            "root identity is the locked source identity"
        );
        name
    };
    let first = resolve("https://example.invalid/one.git");
    let second = resolve("https://example.invalid/two.git");
    assert!(
        !first.is_empty(),
        "a root task needs a name filter identity"
    );
    assert!(
        !second.is_empty(),
        "a root task needs a name filter identity"
    );
    assert_ne!(
        first, second,
        "root tasks in different repositories must stay distinguishable"
    );
}

#[test]
fn root_filter_context_survives_ref_pinning_reopening_and_tamper_checks() {
    use aiperf_eval::model::wire::dataset::DatasetRelease;
    use aiperf_eval::model::wire::import::source_name::git_task_cache_name;

    struct SamePin;
    impl GitRefResolver for SamePin {
        fn resolve(&mut self, _: &str, _: &str) -> Result<String, RegistryError> {
            Ok("a".repeat(40))
        }
    }
    let uppercase = "A".repeat(40);
    let authored = [
        Some(uppercase.as_str()),
        Some("HEAD"),
        Some("release"),
        None,
    ];
    let dataset = LegacyDataset {
        name: "root-context".into(),
        version: "1".into(),
        description: None,
        tasks: authored
            .iter()
            .enumerate()
            .map(|(ordinal, reference)| LegacyTask {
                name: format!("root-{ordinal}"),
                git_url: Some("https://example.invalid/tasks.git".into()),
                git_commit_id: reference.map(str::to_owned),
                path: "nested/..".into(),
            })
            .collect(),
        metrics: Vec::new(),
    };
    let resolved = resolve_legacy(dataset, "https://example.invalid", &mut SamePin).unwrap();
    let bytes = resolved.release.to_json_bytes().unwrap();
    let reopened = DatasetRelease::from_json_bytes(&bytes).unwrap();
    let mut names = std::collections::HashSet::new();
    for (member, reference) in reopened.members().iter().zip(authored) {
        let expected = git_task_cache_name("https://example.invalid/tasks.git", reference, ".");
        assert_eq!(member.filter_name(), expected);
        assert_eq!(member.root_filter_name.as_deref(), Some(expected.as_str()));
        assert!(!member.uses_resolved_root_filter_name());
        assert!(names.insert(expected));
        assert!(
            matches!(&member.source, DatasetTaskSource::Git { commit, path, .. }
            if commit == &"a".repeat(40) && path == ".")
        );
    }
    let mut tampered: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    tampered["members"][0]["root_filter_name"] = tampered["members"][1]["root_filter_name"].clone();
    assert!(DatasetRelease::from_json_bytes(&serde_json::to_vec(&tampered).unwrap()).is_err());

    // Old external snapshots remain readable without silently claiming authored provenance.
    let mut old_member = reopened.members()[0].clone();
    old_member.root_filter_name = None;
    let old = DatasetRelease::new(
        "root-context".into(),
        "1".into(),
        reopened.provenance().clone(),
        vec![old_member.clone()],
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    let old_bytes = old.to_json_bytes().unwrap();
    assert!(!String::from_utf8_lossy(&old_bytes).contains("root_filter_name"));
    let old_reopened = DatasetRelease::from_json_bytes(&old_bytes).unwrap();
    assert_eq!(old_reopened.to_json_bytes().unwrap(), old_bytes);
    assert!(old_reopened.members()[0].uses_resolved_root_filter_name());
    assert_eq!(
        old_reopened.members()[0].filter_name(),
        git_task_cache_name(
            "https://example.invalid/tasks.git",
            Some(&"a".repeat(40)),
            "."
        )
    );
    // Naming context is only meaningful for roots and must be an opaque ShortUUID.
    for invalid_name in ["", "not-a-shortuuid", "0000000000000000000000"] {
        let mut invalid = old_member.clone();
        invalid.root_filter_name = Some(invalid_name.to_owned());
        assert!(
            DatasetRelease::new(
                "root-context".into(),
                "1".into(),
                reopened.provenance().clone(),
                vec![invalid],
                Vec::new(),
                Vec::new(),
            )
            .is_err()
        );
    }
    let mut nested = reopened.members()[0].clone();
    if let DatasetTaskSource::Git { path, .. } = &mut nested.source {
        *path = "nested".into();
    }
    assert!(
        DatasetRelease::new(
            "root-context".into(),
            "1".into(),
            reopened.provenance().clone(),
            vec![nested],
            Vec::new(),
            Vec::new(),
        )
        .is_err()
    );
}

#[test]
fn legacy_git_paths_normalize_contained_parents_and_reject_escapes() {
    let dataset = |path: &str| LegacyDataset {
        name: "paths".into(),
        version: "1".into(),
        description: None,
        tasks: vec![LegacyTask {
            name: "task".into(),
            git_url: Some("https://example.invalid/tasks.git".into()),
            git_commit_id: Some("a".repeat(40)),
            path: path.into(),
        }],
        metrics: Vec::new(),
    };
    for (authored, expected) in [
        ("tasks/example/../example", "tasks/example"),
        ("tasks/example/nested/../../other", "tasks/other"),
        ("nested/./child/..", "nested"),
        ("nested/..", "."),
    ] {
        let resolved = resolve_legacy(
            dataset(authored),
            "https://example.invalid",
            &mut Refs::default(),
        )
        .unwrap();
        let DatasetTaskSource::Git { path, .. } = &resolved.release.members()[0].source else {
            panic!("legacy resolution must retain a Git source");
        };
        assert_eq!(path, expected, "{authored:?}");
    }
    for (authored, expected) in [
        ("../escape", "escaping Git task path"),
        ("tasks/../../escape", "escaping Git task path"),
        ("nested/../..", "escaping Git task path"),
        ("/absolute/task", "unsafe Git task path"),
        (r"..\escape", "unsafe Git task path"),
        ("C:/absolute/task", "unsafe Git task path"),
    ] {
        assert!(
            matches!(
                resolve_legacy(
                    dataset(authored),
                    "https://example.invalid",
                    &mut Refs::default()
                ),
                Err(RegistryError::Source(reason)) if reason == expected
            ),
            "{authored:?}"
        );
    }
}

#[test]
fn empty_metadata_is_valid_but_an_unresolved_source_is_not_invented() {
    let mut dataset = LegacyDataset {
        name: "empty".into(),
        version: "1".into(),
        description: None,
        tasks: Vec::new(),
        metrics: Vec::new(),
    };
    assert!(
        resolve_legacy(
            dataset.clone(),
            "https://example.invalid",
            &mut Refs::default()
        )
        .is_ok()
    );
    dataset.tasks.push(LegacyTask {
        name: "task".into(),
        git_url: None,
        git_commit_id: None,
        path: "task".into(),
    });
    assert!(resolve_legacy(dataset, "https://example.invalid", &mut Refs::default()).is_err());
}
