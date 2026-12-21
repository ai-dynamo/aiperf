// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Task-name safety and selection execution identifiers shared by trial
//! identities: canonical authored task names, their selection execution ids,
//! and the direct singleton storage id.

/// Whether an authored task name can be retained as one run-directory component.
/// Punctuation, spaces and Unicode are names, not endpoint/profile identifiers.
pub fn is_safe_task_name(value: &str) -> bool {
    !value.is_empty()
        && value.trim() == value
        && value != "."
        && value != ".."
        && !value.chars().any(char::is_control)
        && !value.contains(['/', '\\', ':'])
}

/// The execution ids of a selection's members, in selection order: the
/// authored member name, or — when the selection repeats a name — every name
/// qualified with the member's immutable original registry ordinal
/// (`name.00000042`).
///
/// A release may carry distinct members under one authored name, so consumers
/// that key run-directory segments, journal trial keys or runtime maps by task
/// must key by this execution id instead of the bare name. Qualifying *every*
/// member keeps the mapping injective: a qualified id ends in the fixed
/// `.{8-digit ordinal}` suffix and ordinals are unique within a selection, so
/// two distinct (name, ordinal) pairs never share an id — even when an
/// authored name itself ends in that shape. A qualified id stays one path
/// component; a name whose qualification would exceed the 255-byte component
/// limit falls back to the bounded ordinal-only `member-{ordinal:08}` form,
/// whose fixed `-` before the ordinal digits keeps it disjoint from every
/// ordinary `name.{ordinal:08}` qualification. Qualification preserves
/// [`is_safe_task_name`]
/// (the suffix adds no separator, control or traversal).
/// Selections whose names are unique keep their bare-name
/// identities byte for byte.
pub fn execution_task_ids<'a>(members: impl IntoIterator<Item = (&'a str, u32)>) -> Vec<String> {
    let members: Vec<(&'a str, u32)> = members.into_iter().collect();
    let mut names = std::collections::BTreeSet::new();
    let duplicated = members.iter().any(|(name, _)| !names.insert(name));
    members
        .into_iter()
        .map(|(name, ordinal)| {
            if !duplicated {
                return name.to_owned();
            }
            let qualified = format!("{name}.{ordinal:08}");
            if qualified.len() > 255 {
                format!("member-{ordinal:08}")
            } else {
                qualified
            }
        })
        .collect()
}

/// Direct singleton storage identity derived from the already content-addressed task.
/// Raw authored names remain unchanged in the trial; separators and long names
/// cannot become path syntax or trigger a new task-admission restriction.
/// This does not rename existing suite/local paths or derive a run namespace.
pub fn direct_execution_task_id(task: &crate::model::core::EvalTaskRef) -> String {
    format!("task-{}", task.digest.as_str().replace(':', "-"))
}

#[cfg(test)]
mod tests {
    use super::{execution_task_ids, is_safe_task_name};

    fn ids(members: &[(&str, u32)]) -> Vec<String> {
        execution_task_ids(members.iter().copied())
    }

    #[test]
    fn unique_names_keep_their_bare_identities() {
        let members = [("zeta", 0), ("alpha", 1), ("vue.$destroy", 2), ("任 务", 3)];
        let expected: Vec<String> = members.iter().map(|(name, _)| (*name).to_owned()).collect();
        assert_eq!(ids(&members), expected);
        assert_eq!(ids(&members), ids(&members), "stable for a selection");
    }

    #[test]
    fn a_repeated_name_qualifies_every_member_with_its_original_ordinal() {
        let members = [("other", 0), ("dup", 3), ("dup", 7)];
        assert_eq!(
            ids(&members),
            ["other.00000000", "dup.00000003", "dup.00000007"]
        );
    }

    #[test]
    fn qualification_is_injective_against_lookalike_authored_names() {
        // An authored name that itself ends in the qualification shape must
        // not collide with another member's qualified id.
        let members = [("a.00000001", 9), ("a", 1), ("a", 5)];
        let ids = ids(&members);
        assert_eq!(ids, ["a.00000001.00000009", "a.00000001", "a.00000005"]);
        let unique: std::collections::BTreeSet<_> = ids.iter().collect();
        assert_eq!(unique.len(), ids.len());
    }

    #[test]
    fn qualified_ids_stay_valid_task_path_components() {
        let members = [("任 务", 0), ("任 务", 3), ("a=b+@", 4), ("a=b+@", 6)];
        for id in ids(&members) {
            assert!(is_safe_task_name(&id), "{id:?}");
        }
    }

    #[test]
    fn qualification_never_exceeds_one_255_byte_component() {
        // A name whose qualification would overflow the component limit
        // falls back to the bounded ordinal-only form; a 246-byte name is
        // the longest that still qualifies in place (246 + 9 = 255).
        let long = "任".repeat(83);
        let members = [("a", 0), (long.as_str(), 2), (long.as_str(), 4)];
        assert_eq!(
            ids(&members),
            ["a.00000000", "member-00000002", "member-00000004"]
        );
        let boundary = "b".repeat(246);
        let members = [("a", 0), (boundary.as_str(), 1), ("a", 2)];
        let ids = ids(&members);
        assert_eq!(ids[1], format!("{boundary}.00000001"));
        assert_eq!(ids[1].len(), 255);
        let unique: std::collections::BTreeSet<_> = ids.iter().collect();
        assert_eq!(unique.len(), ids.len());
    }

    #[test]
    fn the_ordinal_only_fallback_is_disjoint_from_ordinary_qualification() {
        // An authored name matching the fallback shape qualifies with its own
        // ordinal suffix instead of colliding with another member's fallback.
        let long = "任".repeat(83);
        let members = [
            ("member-00000001", 9),
            (long.as_str(), 1),
            (long.as_str(), 5),
        ];
        let ids = ids(&members);
        assert_eq!(
            ids,
            [
                "member-00000001.00000009",
                "member-00000001",
                "member-00000005"
            ]
        );
        let unique: std::collections::BTreeSet<_> = ids.iter().collect();
        assert_eq!(unique.len(), ids.len());
    }
    #[test]
    fn direct_storage_ids_preserve_raw_names_without_path_restrictions() {
        for name in [
            "example/task".to_owned(),
            "colon:value".into(),
            "back\\slash".into(),
            "..".into(),
            "任 务".into(),
            "long".repeat(100),
        ] {
            let digest =
                aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(name.as_bytes());
            let task = crate::model::core::EvalTaskRef::new(name.clone(), digest.clone()).unwrap();
            let id = super::direct_execution_task_id(&task);
            assert!(is_safe_task_name(&id));
            assert!(id.len() <= 255);
            assert_eq!(task.id.as_str(), name);
            assert_eq!(task.digest, digest);
            assert_eq!(id, super::direct_execution_task_id(&task));
            let foreign = crate::model::core::EvalTaskRef::new(
                "other",
                aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(b"other-source"),
            )
            .unwrap();
            assert_ne!(id, super::direct_execution_task_id(&foreign));
        }
    }
}
