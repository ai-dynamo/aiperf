// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shareable environment caveats: aggregate recorded labels without task identities.

use std::collections::BTreeMap;

use crate::model::wire::policy::DisclosedNetwork;
use crate::runs::scheduler::plan::EnvironmentDisclosure;

/// Only validated enum labels and numeric requests cross the report boundary.
/// `seed_emulation` is a single-task (seed) plan's validated emulation
/// disclosure; that plan shape has no per-task disclosure map.
pub(super) fn caveats(
    environment: Option<&BTreeMap<String, EnvironmentDisclosure>>,
    seed_emulation: Option<&str>,
) -> Vec<String> {
    let Some(environment) = environment else {
        let mut caveats = vec!["environment: phase networks and unenforced requests unrecorded; absence does not establish enforcement".to_owned()];
        if let Some(disclosure) = seed_emulation {
            caveats.push(format!("environment: 1 task(s): {disclosure}"));
        }
        return caveats;
    };
    let mut groups = BTreeMap::new();
    for label in environment.values() {
        let network = |network| match network {
            DisclosedNetwork::Public => "public",
            DisclosedNetwork::NoNetwork => "no-network",
        };
        let requests = &label.unenforced_requests;
        let mut advisory = Vec::new();
        if let Some(storage) = requests.storage_mb {
            advisory.push(format!("storage_mb={storage}"));
        }
        if let Some(storage) = requests.verifier_storage_mb {
            advisory.push(format!("verifier_storage_mb={storage}"));
        }
        if let Some(seconds) = requests.startup_timeout_secs {
            advisory.push(format!("startup_timeout_secs={seconds}"));
        }
        // The authored build timeout IS enforced as the image build (and
        // prebuilt acquisition) deadline, so it never joins the
        // recorded-not-enforced list. Harbor bounds the whole environment
        // start — build, container open and upload — by it as one umbrella;
        // AIPerf bounds the open and upload phases
        // separately, so the claim stays scoped to the build.
        let enforced = requests.build_timeout_secs.map(|seconds| {
            format!(
                "build_timeout_secs={seconds} enforced as the image build deadline, not a whole environment-start umbrella"
            )
        });
        let requests = match (advisory.is_empty(), enforced) {
            (true, None) => "no unenforced requests authored".to_owned(),
            (false, None) => format!("{} recorded, not enforced", advisory.join(", ")),
            (true, Some(enforced)) => enforced,
            (false, Some(enforced)) => {
                format!("{} recorded, not enforced; {enforced}", advisory.join(", "))
            }
        };
        let mut text = format!(
            "agent network {}; verifier network {}; {requests}",
            network(label.network),
            network(label.verifier_network.unwrap_or(label.network)),
        );
        if let Some(emulation) = &label.emulation {
            text.push_str("; ");
            text.push_str(&emulation.disclosure());
        }
        if let Some(emulation) = &label.verifier_emulation {
            text.push_str("; verifier: ");
            text.push_str(&emulation.disclosure());
        }
        *groups.entry(text).or_insert(0usize) += 1;
    }
    groups
        .into_iter()
        .map(|(text, count)| format!("environment: {count} task(s): {text}"))
        .collect()
}

/// Fixed cache-method caveats without private image, task or diagnostic strings.
/// Unrecorded observations never become a claim of a fallback or equivalence.
pub(super) fn cache_caveats(
    environment: Option<&BTreeMap<String, EnvironmentDisclosure>>,
    seed: Option<crate::execution::contracts::execution::ComposeCacheObservation>,
) -> Vec<String> {
    let mut groups = BTreeMap::new();
    if let Some(environment) = environment {
        for disclosure in environment.values() {
            let text = disclosure.verifier_compose_cache_observation.map_or(
                "verifier Compose cache: observation not recorded; absence does not establish cache eligibility or Harbor equivalence",
                |state| state.disclosure(),
            );
            *groups.entry(text).or_insert(0usize) += 1;
        }
    } else {
        let text = seed.map_or(
            "verifier Compose cache: observation not recorded; absence does not establish cache eligibility or Harbor equivalence",
            |state| state.disclosure(),
        );
        return vec![text.to_owned()];
    }
    groups
        .into_iter()
        .map(|(text, count)| format!("cache: {count} task(s): {text}"))
        .collect()
}

/// Aggregate only recognized runtime policies, without exposing task identifiers,
/// namespaces, image references or authored environment/identity strings.
pub(super) fn runtime_caveats(
    environment: Option<&BTreeMap<String, EnvironmentDisclosure>>,
    seed_runtime: Option<&crate::model::wire::task::runtime::RuntimeDisclosure>,
) -> Vec<String> {
    let qualification = |runtime: Option<&crate::model::wire::task::runtime::RuntimeDisclosure>| {
        let Some(runtime) = runtime else {
            return "backend, budget policy and startup profile/identity unrecorded; absence is unknown".to_owned();
        };
        let backend = match runtime.backend {
            crate::model::wire::task::runtime::TaskBackendClass::Docker => "docker",
            crate::model::wire::task::runtime::TaskBackendClass::Kubernetes => "kubernetes",
        };
        let policy = match runtime.budgets.policy {
            crate::model::wire::budget::BudgetPolicy::CurrentV1 => "current_v1",
            crate::model::wire::budget::BudgetPolicy::ReadyV2 => "ready_v2",
        };
        let startup = runtime.startup.map_or(
            "startup profile/identity unrecorded; absence is unknown",
            |startup| startup.qualification(),
        );
        format!("backend {backend}; budget policy {policy}; {startup}")
    };
    let mut groups = BTreeMap::new();
    if let Some(environment) = environment {
        for label in environment.values() {
            *groups
                .entry(qualification(label.runtime.as_ref()))
                .or_insert(0usize) += 1;
        }
        return groups
            .into_iter()
            .map(|(text, count)| format!("runtime: {count} task(s): {text}"))
            .collect();
    }
    // Only a seed (single-task) plan carries a runtime here, so its count is
    // one. A run that recorded no runtime identity at all — a suite
    // without a disclosure map or a seed plan without a runtime record —
    // discloses the absence without a fabricated task count, mirroring the
    // count-less unrecorded environment caveat above.
    let Some(seed_runtime) = seed_runtime else {
        return vec![format!("runtime: {}", qualification(None))];
    };
    vec![format!(
        "runtime: 1 task(s): {}",
        qualification(Some(seed_runtime))
    )]
}

/// Selected terminal networks are recorded; unknown resource enforcement is never called absent.
pub(super) fn terminal_network_caveats(
    policy: &crate::execution::contracts::terminal_identity::policy::TerminalPolicyV1,
) -> Vec<String> {
    let network = |value| match value {
        DisclosedNetwork::Public => "public",
        DisclosedNetwork::NoNetwork => "no-network",
    };
    vec![format!(
        "environment: 1 task(s): selected agent network {}; selected verifier network {}; resource-enforcement and image-platform observations unrecorded; absence does not establish enforcement or native execution",
        network(policy.fields().agent_network),
        network(policy.fields().verifier_network)
    )]
}

/// Actual selected scripted/container facts, not live provider or model-measurement evidence.
pub(super) fn terminal_runtime_caveats(
    runtime: &crate::execution::contracts::terminal_identity::TerminalRuntimeV1,
) -> Vec<String> {
    use crate::model::wire::task::runtime::{TaskBackendClass, TaskMechanismBackend};
    let backend = match runtime.mechanism().backend {
        TaskMechanismBackend::Scripted => "scripted",
        TaskMechanismBackend::Container(TaskBackendClass::Docker) => "docker",
        TaskMechanismBackend::Container(TaskBackendClass::Kubernetes) => "kubernetes",
    };
    let policy = match runtime.budgets().policy {
        crate::model::wire::budget::BudgetPolicy::CurrentV1 => "current_v1",
        crate::model::wire::budget::BudgetPolicy::ReadyV2 => "ready_v2",
    };
    let startup = runtime
        .mechanism()
        .startup
        .map_or("no container startup identity applies", |startup| {
            startup.qualification()
        });
    vec![format!("runtime: 1 task(s): selected backend {backend}; budget policy {policy}; {startup}; selected facts are not live-provider qualification"), "external Agent: model capture missing; model counters and model metrics absent; protocol completion is not model capture".into()]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runs::scheduler::plan::UnenforcedRequests;

    #[test]
    fn cache_caveats_retain_unknown_history_and_never_expose_private_task_names() {
        use crate::execution::contracts::execution::ComposeCacheObservation;
        for state in [
            ComposeCacheObservation::HostInvalidationObserved,
            ComposeCacheObservation::PhysicalExistenceFallbackUnproven,
        ] {
            let disclosure: EnvironmentDisclosure = serde_json::from_value(serde_json::json!({
                "network":"public", "unenforced_requests":{}, "verifier_compose_cache_observation":state
            })).unwrap();
            let environment = BTreeMap::from([("PRIVATE_TASK_CANARY".into(), disclosure)]);
            let caveats = cache_caveats(Some(&environment), None);
            assert_eq!(
                caveats,
                vec![format!("cache: 1 task(s): {}", state.disclosure())]
            );
            assert!(!caveats.join(" ").contains("PRIVATE_TASK_CANARY"));
            assert_eq!(cache_caveats(None, Some(state)), vec![state.disclosure()]);
        }
        let absent = cache_caveats(None, None).join(" ");
        assert!(absent.contains("not recorded"));
        assert!(!absent.contains("fallback"));
    }

    #[test]
    fn runtime_caveats_disclose_kubernetes_startup_and_preserve_unknown_history() {
        let runtime: crate::model::wire::task::runtime::RuntimeDisclosure =
            serde_json::from_value(serde_json::json!({
                "backend":"kubernetes", "helper_protocol_version":2,
                "budgets":{"policy":"ready_v2", "admission_wait_seconds":600.0,
                    "agent_provision_seconds":600.0, "verifier_provision_seconds":600.0,
                    "sources":["harbor_default", "harbor_default", "harbor_default"]},
                "startup":{"profile":"kubernetes_root_entrypoint", "identity":{"uid":0,"gid":0}}
            }))
            .unwrap();
        assert!(runtime.is_valid());
        let direct = runtime_caveats(None, Some(&runtime));
        assert_eq!(direct.len(), 1);
        assert!(
            direct[0].starts_with("runtime: 1 task(s): "),
            "a seed plan's runtime caveat counts its single task: {direct:?}"
        );
        assert!(direct[0].contains("backend kubernetes; budget policy ready_v2"));
        assert!(direct[0].contains("UID/GID 0"));
        assert!(direct[0].contains("not Docker image-USER equivalent"));
        let label = EnvironmentDisclosure {
            network: DisclosedNetwork::Public,
            verifier_network: None,
            unenforced_requests: Default::default(),
            emulation: None,
            verifier_emulation: None,
            verifier_compose_cache_observation: None,
            runtime: Some(runtime.clone()),
        };
        let suite = runtime_caveats(
            Some(&BTreeMap::from([("private-task".into(), label)])),
            None,
        );
        assert_eq!(direct, suite);
        assert!(!suite[0].contains("private-task"));
        let mut old = runtime;
        old.startup = None;
        let unknown = runtime_caveats(None, Some(&old));
        assert!(unknown[0].contains("startup profile/identity unrecorded; absence is unknown"));
        assert!(!unknown[0].contains("UID/GID 0"));
        assert_eq!(
            runtime_caveats(None, None),
            [
                "runtime: backend, budget policy and startup profile/identity unrecorded; absence is unknown"
            ],
            "an unrecorded runtime discloses absence without a fabricated task count"
        );
    }

    #[test]
    fn disclosure_caveats_aggregate_without_private_ids() {
        let label = EnvironmentDisclosure {
            network: DisclosedNetwork::Public,
            verifier_network: Some(DisclosedNetwork::NoNetwork),
            unenforced_requests: UnenforcedRequests {
                storage_mb: Some(10240),
                verifier_storage_mb: Some(-1),
                build_timeout_secs: Some(1800.0),
                startup_timeout_secs: Some(120.0),
            },
            emulation: None,
            verifier_emulation: None,
            verifier_compose_cache_observation: None,
            runtime: None,
        };
        let labels = BTreeMap::from([
            ("secret-task-alpha".to_owned(), label.clone()),
            ("secret-task-beta".to_owned(), label),
        ]);
        assert_eq!(
            caveats(Some(&labels), None),
            [
                "environment: 2 task(s): agent network public; verifier network no-network; storage_mb=10240, verifier_storage_mb=-1, startup_timeout_secs=120 recorded, not enforced; build_timeout_secs=1800 enforced as the image build deadline, not a whole environment-start umbrella"
            ]
        );
        assert_eq!(caveats(None, None).len(), 1);
        assert!(caveats(None, None)[0].contains("unrecorded"));
    }

    #[test]
    fn verifier_unrecorded_is_disclosed_without_private_names_or_native_inference() {
        let native: EnvironmentDisclosure = serde_json::from_value(serde_json::json!({
            "network": "public", "unenforced_requests": {},
        }))
        .unwrap();
        let unknown: EnvironmentDisclosure = serde_json::from_value(serde_json::json!({
            "network": "public", "unenforced_requests": {}, "verifier_emulation": "unrecorded",
        }))
        .unwrap();
        assert!(!native.has_unrecorded_image_platform());
        assert!(unknown.has_unrecorded_image_platform());
        let groups = caveats(
            Some(&BTreeMap::from([
                ("PRIVATE_NATIVE_TASK".into(), native.clone()),
                ("PRIVATE_CHECKER_TASK".into(), unknown),
            ])),
            None,
        );
        assert_eq!(groups.len(), 2);
        let disclosure = groups
            .iter()
            .find(|text| text.contains("UNRECORDED"))
            .unwrap();
        assert!(disclosure.contains("verifier:"));
        assert!(
            disclosure.contains("neither native execution nor timing comparability is established")
        );
        assert!(groups.iter().all(|text| !text.contains("PRIVATE_")));
        assert!(
            serde_json::to_value(native)
                .unwrap()
                .get("verifier_emulation")
                .is_none()
        );
    }

    #[test]
    fn emulated_images_are_a_separate_disclosed_group() {
        let native = EnvironmentDisclosure {
            network: DisclosedNetwork::Public,
            verifier_network: None,
            unenforced_requests: UnenforcedRequests::default(),
            emulation: None,
            verifier_emulation: None,
            verifier_compose_cache_observation: None,
            runtime: None,
        };
        // The plan's serialized spelling, exactly as `plan.json` records it.
        let emulated: EnvironmentDisclosure = serde_json::from_value(serde_json::json!({
            "network": "public",
            "unenforced_requests": {},
            "emulation": "amd64_on_arm64",
        }))
        .unwrap();
        assert!(emulated.emulation.is_some());
        assert_eq!(
            serde_json::to_value(&native).unwrap().get("emulation"),
            None,
            "a native disclosure keeps its pre-emulation bytes"
        );
        // A single-task (seed) plan has no disclosure map; its emulation still
        // reaches the report.
        let disclosure = emulated
            .emulation
            .as_ref()
            .map(|emulation| emulation.disclosure());
        let seed = caveats(None, disclosure.as_deref());
        assert!(seed[0].contains("unrecorded"), "{seed:?}");
        assert!(
            seed[1].starts_with(
                "environment: 1 task(s): linux/amd64 image emulated by a linux/arm64 Docker daemon"
            ),
            "{seed:?}"
        );
        // An image override of any other platform carries both platforms.
        let cross: EnvironmentDisclosure = serde_json::from_value(serde_json::json!({
            "network": "public",
            "unenforced_requests": {},
            "emulation": "linux/386_on_linux/amd64",
        }))
        .unwrap();
        let labels = BTreeMap::from([
            ("secret-task-alpha".to_owned(), emulated.clone()),
            ("secret-task-beta".to_owned(), emulated),
            ("secret-task-gamma".to_owned(), native),
            ("secret-task-delta".to_owned(), cross),
        ]);
        let caveats = caveats(Some(&labels), None);
        assert_eq!(caveats.len(), 3, "{caveats:?}");
        assert_eq!(
            caveats[0],
            "environment: 1 task(s): agent network public; verifier network public; no unenforced requests authored"
        );
        assert!(
            caveats[1].starts_with(
                "environment: 1 task(s): agent network public; verifier network public; no unenforced requests authored; linux/386 image run by a linux/amd64 Docker daemon"
            ),
            "{caveats:?}"
        );
        assert!(
            caveats[2].starts_with(
                "environment: 2 task(s): agent network public; verifier network public; no unenforced requests authored; linux/amd64 image emulated by a linux/arm64 Docker daemon"
            ),
            "{caveats:?}"
        );
        assert!(
            caveats[1..]
                .iter()
                .all(|caveat| caveat.contains("timing is not comparable")),
            "{caveats:?}"
        );
        assert!(caveats.iter().all(|caveat| !caveat.contains("secret-task")));
    }
}
