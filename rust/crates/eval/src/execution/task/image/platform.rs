// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The platform decision every acquisition of a task's image on a Docker
//! daemon honors, shared by the eager images pool (`aiperf eval images`,
//! `aiperf-eval-trial`'s `images`) and the lazy per-trial build or pull
//! ([`crate::execution::task::image::build_task_image_observed`]): an image pinned to amd64
//! bases builds for `linux/amd64` — natively on an amd64 daemon, under
//! explicit, recorded emulation on an arm64 daemon — and is refused on any
//! other daemon. Every other image builds for the daemon's native platform.

use std::collections::BTreeSet;
use std::io::Read as _;

use crate::execution::contracts::execution::DockerRuntime;

use super::{IMAGE_INSPECTION_TIMEOUT, ImageEmulation};
use crate::execution::task::harbor::BoundHarborTask;

/// The task's `environment/Dockerfile` text, read no-follow and bounded at
/// 64 KiB, when the context carries one.
fn dockerfile(task: &BoundHarborTask) -> Option<String> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK);
    }
    let file = options
        .open(task.inputs.environment_context()?.join("Dockerfile"))
        .ok()?;
    if !file.metadata().ok()?.is_file() {
        return None;
    }
    let mut text = String::new();
    file.take(64 * 1024 + 1).read_to_string(&mut text).ok()?;
    (text.len() <= 64 * 1024).then_some(text)
}

/// Logical Dockerfile instructions: line continuations folded, comments and
/// heredoc bodies dropped, so a `FROM`-shaped word inside a script body is
/// never mistaken for a base reference.
fn dockerfile_instructions(text: &str) -> Vec<String> {
    let mut instructions = Vec::new();
    let mut continuation = String::new();
    let mut heredocs = std::collections::VecDeque::new();
    let mut escape = '\\';
    for line in text.lines() {
        if let Some(marker) = heredocs.front() {
            if line.trim() == marker {
                heredocs.pop_front();
            }
            continue;
        }
        let line = line.trim();
        if line.starts_with('#') {
            if instructions.is_empty()
                && continuation.is_empty()
                && let Some(value) = line.strip_prefix("# escape=")
                && matches!(value, "\\" | "`")
            {
                escape = value.chars().next().unwrap_or('\\');
            }
            continue;
        }
        if let Some(prefix) = line.strip_suffix(escape) {
            continuation.push_str(prefix);
            continuation.push(' ');
            continue;
        } else {
            continuation.push_str(line);
        }
        let instruction = std::mem::take(&mut continuation);
        let is_heredoc_instruction = instruction.split_whitespace().next().is_some_and(|word| {
            word.eq_ignore_ascii_case("run") || word.eq_ignore_ascii_case("copy")
        });
        if is_heredoc_instruction {
            for field in instruction.split_whitespace() {
                let Some(rest) = field.strip_prefix("<<") else {
                    continue;
                };
                // `<<<` is a here-string: its text is on this line and there
                // is no body to skip.
                if rest.starts_with('<') {
                    continue;
                }
                // The terminator is the word after `<<` (and an optional `-`)
                // up to the first operator or metacharacter; `<<EOF>file`
                // terminates at EOF with its output redirected, so its body
                // still ends at EOF. Quoted forms are unquoted.
                let rest = rest.trim_start_matches('-');
                let end = rest
                    .find(|ch: char| {
                        matches!(ch, '<' | '>' | '&' | ';' | '|' | '(' | ')' | '{' | '}')
                    })
                    .unwrap_or(rest.len());
                let marker = rest[..end].trim_matches(['\'', '"']);
                if !marker.is_empty() {
                    heredocs.push_back(marker.to_owned());
                }
            }
        }
        instructions.push(instruction);
    }
    instructions
}

/// The task image's literal `FROM` base references from a bounded best-effort
/// Dockerfile parse (an image override or authored prebuilt reference stands
/// alone); dynamic references are not inferred, and this is not a build-input
/// attestation.
pub fn base_references(task: &BoundHarborTask) -> Vec<String> {
    qualified_base_references(task)
        .into_iter()
        .map(|(reference, _)| reference)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// [`base_references`] with each instruction's authored `--platform=`
/// qualifier preserved (`None` when unqualified). The qualifier value is
/// data, never a CLI argument: callers compare it against the validated build
/// platform and skip anything else, so an authored qualifier can suppress a
/// pre-pull but never redirect one to an arbitrary value.
pub(crate) fn qualified_base_references(task: &BoundHarborTask) -> Vec<(String, Option<String>)> {
    if let Some(reference) = task
        .openlab_image_pin()
        .or(task.inputs.image_override())
        .or(task.authored_prebuilt_image())
    {
        return vec![(reference.to_owned(), None)];
    }
    let Some(text) = dockerfile(task) else {
        return Vec::new();
    };
    let mut stages = BTreeSet::new();
    let mut refs = BTreeSet::new();
    for line in dockerfile_instructions(&text) {
        let mut fields = line.split_whitespace();
        if !fields
            .next()
            .is_some_and(|word| word.eq_ignore_ascii_case("from"))
        {
            continue;
        }
        let Some(mut reference) = fields.next() else {
            continue;
        };
        let mut qualifier = None;
        if let Some(value) = reference.strip_prefix("--platform=") {
            qualifier = Some(value.to_owned());
            let Some(next) = fields.next() else {
                continue;
            };
            reference = next;
        }
        let safe = !reference.starts_with('-')
            && reference.len() <= 512
            && reference
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._/:@-".contains(&b))
            && !reference.contains("://")
            && reference.split_once('@').is_none_or(|(_, digest)| {
                digest.strip_prefix("sha256:").is_some_and(|hex| {
                    hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit())
                })
            });
        if safe && reference != "scratch" && !stages.contains(&reference.to_ascii_lowercase()) {
            refs.insert((reference.to_owned(), qualifier));
        }
        if fields
            .next()
            .is_some_and(|word| word.eq_ignore_ascii_case("as"))
            && let Some(stage) = fields.next()
        {
            stages.insert(stage.to_ascii_lowercase());
        }
    }
    refs.into_iter().collect()
}

/// Whether the task's image is pinned to amd64 bases: a SWE-bench Verified
/// member or a base reference to the x86_64 SWE-bench images.
pub fn requires_amd64(task: &BoundHarborTask) -> bool {
    task.manifest.dataset_name == "swebench-verified"
        || base_references(task)
            .iter()
            .any(|reference| reference.contains("swebench/sweb.eval.x86_64."))
}

/// A daemon that can neither run an amd64-pinned task image natively nor
/// under recordable emulation: no silent emulation is supported. The message
/// is the eager pool's `E-ARCH` refusal verbatim so both acquisition postures
/// refuse identically.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error(
    "E-ARCH: amd64-pinned Harbor task images need a Linux amd64 Docker daemon, or a Linux arm64 daemon that runs them under recorded emulation; this daemon is {os}/{architecture}; no silent emulation is supported"
)]
pub struct UnsupportedDaemonPlatform {
    /// Daemon OS, as `docker version` reports it.
    pub os: String,
    /// Daemon architecture, as `docker version` reports it.
    pub architecture: String,
}

/// One task image's platform decision on the preparing Docker daemon.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct TaskPlatform {
    /// The daemon's `os` and `architecture`, as `docker version` reports them.
    pub daemon: (String, String),
    /// The emulation the image is built for and run under; `None` builds for
    /// the daemon's native platform.
    pub emulation: Option<ImageEmulation>,
}

impl TaskPlatform {
    /// Decides `task`'s platform on an `os/architecture` daemon. Images pinned
    /// to amd64 bases build for `linux/amd64`: natively on an amd64 daemon,
    /// under explicit, recorded emulation on an arm64 daemon (Harbor's builds
    /// pass no `--platform`, so Docker emulates them there silently), and are
    /// refused on any other daemon. Every other image builds natively.
    pub fn decide(
        task: &BoundHarborTask,
        os: &str,
        architecture: &str,
    ) -> Result<Self, UnsupportedDaemonPlatform> {
        let emulation = if requires_amd64(task) {
            match ImageEmulation::between(("linux", "amd64"), (os, architecture)) {
                Ok(emulation @ (None | Some(ImageEmulation::Amd64OnArm64))) => emulation,
                _ => {
                    return Err(UnsupportedDaemonPlatform {
                        os: os.to_owned(),
                        architecture: architecture.to_owned(),
                    });
                }
            }
        } else {
            None
        };
        Ok(Self {
            daemon: (os.to_owned(), architecture.to_owned()),
            emulation,
        })
    }

    /// The platform `task`'s image actually runs under, from which emulation
    /// warnings and remedies follow. A built image matches the decided
    /// platform (its identity binding refuses any other). An image override is
    /// resolved as is, so its inspected platform decides the emulation label,
    /// whatever the pair; only Docker's own failure to run it fails its
    /// preparation. An override that cannot be inspected keeps the decision
    /// and fails its own preparation.
    pub fn effective(
        task: &BoundHarborTask,
        os: &str,
        architecture: &str,
        runtime: &dyn DockerRuntime,
    ) -> Result<Self, UnsupportedDaemonPlatform> {
        let decided = Self::decide(task, os, architecture)?;
        let Some(image) = task
            .openlab_image_pin()
            .or(task.inputs.image_override())
            .or(task.authored_prebuilt_image())
        else {
            return Ok(decided);
        };
        let Ok(identity) = runtime.inspect_local_image(image, IMAGE_INSPECTION_TIMEOUT) else {
            return Ok(decided);
        };
        match ImageEmulation::between((identity.os(), identity.architecture()), (os, architecture))
        {
            Ok(emulation) => Ok(Self {
                daemon: (os.to_owned(), architecture.to_owned()),
                emulation,
            }),
            Err(_) => Ok(decided),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::task::harbor::TaskManifest;
    use crate::model::wire::policy::PhaseNetwork;

    fn task(name: &str) -> BoundHarborTask {
        let digest = crate::execution::task::ArtifactDigest::from_bytes(name.as_bytes());
        BoundHarborTask::synthetic(
            TaskManifest {
                name: name.to_owned(),
                ordinal: 0,
                dataset_name: "d".to_owned(),
                lock_sha256: "1".repeat(64),
                selection_sha256: "2".repeat(64),
                harbor_sha256: "3".repeat(64),
                source_digest: digest.clone(),
                normalized_package_digest: digest,
                workdir: "/testbed".to_owned(),
                user: None,
                verifier_user: None,
                environment: std::collections::BTreeMap::new(),
                verifier_environment: std::collections::BTreeMap::new(),
                resources: None,
                agent_network: PhaseNetwork::NoNetwork,
                verifier_network: PhaseNetwork::NoNetwork,
                agent_timeout: None,
                verifier_timeout: None,
            },
            "fix it",
            tempfile::tempdir().expect("tempdir"),
        )
    }

    #[test]
    fn references_skip_heredocs_continuations_and_case_insensitive_stage_names() {
        let task = task("references");
        let context = task.inputs.environment_context().unwrap();
        std::fs::create_dir_all(context).unwrap();
        std::fs::write(context.join("Dockerfile"), "FROM alpine:3.21 AS Builder\nRUN <<'PY'\nfrom os import path\nFROM swebench/sweb.eval.x86_64.fake\nPY\nRUN echo hello \\\nFROM not-an-instruction\nFROM BUILDER AS final\nFROM \\\n busybox:1.37\nFROM -hostile\n").unwrap();
        assert_eq!(base_references(&task), ["alpine:3.21", "busybox:1.37"]);
        assert!(!requires_amd64(&task));
    }

    #[test]
    fn here_strings_and_redirected_heredocs_do_not_swallow_later_instructions() {
        // `<<<` is a here-string (no body follows) and `<<EOF>file` is a
        // heredoc whose body ends at EOF; neither may push a marker that
        // silently skips the rest of the file.
        let here_string = task("n4-herestring");
        let context = here_string.inputs.environment_context().unwrap();
        std::fs::create_dir_all(context).unwrap();
        std::fs::write(
            context.join("Dockerfile"),
            "FROM alpine:3.21\nRUN cat <<<\"from os import path\"\nFROM busybox:1.37\n",
        )
        .unwrap();
        assert_eq!(
            base_references(&here_string),
            ["alpine:3.21", "busybox:1.37"]
        );

        let redirected = task("n4-redirected");
        let context = redirected.inputs.environment_context().unwrap();
        std::fs::create_dir_all(context).unwrap();
        std::fs::write(
            context.join("Dockerfile"),
            "FROM alpine:3.21\nRUN cat <<EOF>/tmp/out\nfrom os import path\nEOF\nFROM ubuntu:24.04\n",
        )
        .unwrap();
        assert_eq!(
            base_references(&redirected),
            ["alpine:3.21", "ubuntu:24.04"]
        );
    }

    #[test]
    fn an_x86_64_swebench_base_reference_pins_the_task_to_amd64() {
        let pinned = task("pinned-by-reference");
        let context = pinned.inputs.environment_context().unwrap();
        std::fs::create_dir_all(context).unwrap();
        std::fs::write(
            context.join("Dockerfile"),
            "FROM swebench/sweb.eval.x86_64.fake\n",
        )
        .unwrap();
        assert!(requires_amd64(&pinned));
        assert_eq!(
            TaskPlatform::decide(&pinned, "linux", "arm64")
                .unwrap()
                .emulation,
            Some(ImageEmulation::Amd64OnArm64)
        );
    }

    #[test]
    fn amd64_pinned_tasks_build_natively_on_amd64_emulated_on_arm64_and_refuse_elsewhere() {
        let mut pinned = task("pinned-by-dataset");
        pinned.manifest.dataset_name = "swebench-verified".into();
        assert_eq!(
            TaskPlatform::decide(&pinned, "linux", "amd64")
                .unwrap()
                .emulation,
            None
        );
        let on_arm64 = TaskPlatform::decide(&pinned, "linux", "arm64").unwrap();
        assert_eq!(on_arm64.daemon, ("linux".to_owned(), "arm64".to_owned()));
        assert_eq!(on_arm64.emulation, Some(ImageEmulation::Amd64OnArm64));
        for (os, architecture) in [("linux", "s390x"), ("windows", "amd64")] {
            let error = TaskPlatform::decide(&pinned, os, architecture).unwrap_err();
            assert_eq!(error.os, os);
            assert_eq!(error.architecture, architecture);
            assert!(error.to_string().contains("no silent emulation"), "{error}");
        }
        // An unpinned task builds natively on every daemon.
        let generic = task("generic");
        assert_eq!(
            TaskPlatform::decide(&generic, "linux", "arm64")
                .unwrap()
                .emulation,
            None
        );
    }
}
