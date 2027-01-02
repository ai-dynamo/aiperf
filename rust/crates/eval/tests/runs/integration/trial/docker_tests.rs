// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real-daemon general preparation and oracle deadline fixtures.

use std::process::Command;

use aiperf_core::clock::RealClock;

use crate::model::wire::policy::VerifyMode;
use crate::model::wire::trial::record::VerifyRecord;
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use aiperf_eval::execution::task::harbor::BoundHarborTask;
use aiperf_eval::execution::task::harbor::TaskManifest;
use aiperf_eval::execution::task::image::{TaskImage, task_image_tag};
use aiperf_eval::runs::trial::images::prepare_task_image;
use aiperf_eval::runs::trial::{HarborWorker, LocalProvider};
use aiperf_eval::runs::trial::{OracleRun, TrialPlan, run_oracle_attempt};

/// The host Docker CLI composed the way production composes it: its
/// `TaskMechanismSource` injected as the provider's `Task` route.
pub(super) fn docker_provider() -> LocalProvider {
    LocalProvider::Task(std::sync::Arc::new(
        aiperf_eval::docker::task_mechanism::DockerTaskMechanismSource::new(),
    ))
}

/// A SWE-shaped image whose base (`main`, `answer() == 41`) has the upstream
/// fix (`answer() == 42`) on a branch and a tag, plus a deleted branch's
/// commit reachable only through the reflog.
pub(super) const LEAKY_DOCKERFILE: &str = r#"FROM alpine:3.21
RUN apk add --no-cache git python3 && mkdir -p /testbed /logs/verifier && chmod 0777 /logs/verifier
WORKDIR /testbed
RUN G() { git -c user.name=fixture -c user.email=fixture@example.invalid "$@"; } \
 && G init -q -b main \
 && printf 'def answer():\n    return 41\n' > app.py && G add -A && G commit -qm base \
 && G checkout -q -b upstream-fix \
 && printf 'def answer():\n    return 42\n' > app.py && G commit -qam fix && G tag v-fix \
 && G checkout -q -b scratch main && echo scratch > scratch.txt && G add scratch.txt \
 && G commit -qm scratch && G checkout -q main && G branch -q -D scratch
"#;

const TEST_SH: &str = r#"#!/bin/sh
cd /testbed || exit 91
if python3 -c 'import sys; sys.path.insert(0, "/testbed"); import app; sys.exit(0 if app.answer() == 42 else 1)'; then
    reward=1
else
    reward=0
fi
mkdir -p /logs/verifier
printf '%s' "$reward" > /logs/verifier/reward.txt
"#;

const SOLVE_SH: &str = "#!/bin/sh\nsed -i 's/return 41/return 42/' /testbed/app.py\n";

pub(super) fn task_from(nonce: &str, dockerfile: &str, workdir: &str) -> BoundHarborTask {
    task_from_parts(
        nonce,
        dockerfile,
        workdir,
        SOLVE_SH,
        std::time::Duration::from_secs(300),
    )
}

fn task_from_parts(
    nonce: &str,
    dockerfile: &str,
    workdir: &str,
    solve_sh: &str,
    agent_timeout: std::time::Duration,
) -> BoundHarborTask {
    let root = tempfile::tempdir().expect("tempdir");
    for (path, content) in [
        ("environment/Dockerfile", dockerfile),
        ("tests/test.sh", TEST_SH),
        ("solution/solve.sh", solve_sh),
    ] {
        let path = root.path().join(path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, content).unwrap();
    }
    let name = format!("s6b-image-{nonce}");
    let digest = ArtifactDigest::from_bytes(name.as_bytes());
    BoundHarborTask::synthetic(
        TaskManifest {
            name,
            ordinal: 0,
            dataset_name: "s6b-docker-fixture".to_owned(),
            lock_sha256: "1".repeat(64),
            selection_sha256: "2".repeat(64),
            harbor_sha256: "3".repeat(64),
            source_digest: digest.clone(),
            normalized_package_digest: digest,
            workdir: workdir.to_owned(),
            user: None,
            verifier_user: None,
            environment: Default::default(),
            verifier_environment: Default::default(),
            resources: None,
            agent_timeout: Some(agent_timeout),
            verifier_timeout: Some(std::time::Duration::from_secs(120)),
            agent_network: crate::model::wire::policy::PhaseNetwork::NoNetwork,
            verifier_network: crate::model::wire::policy::PhaseNetwork::NoNetwork,
        },
        "fix answer()",
        root,
    )
}

fn docker(args: &[&str]) -> (bool, String) {
    let output = Command::new("docker").args(args).output().expect("docker");
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).trim().to_owned(),
    )
}

struct RemoveTags(Vec<String>);

impl Drop for RemoveTags {
    fn drop(&mut self) {
        for tag in &self.0 {
            let _ = docker(&["image", "rm", "--no-prune", tag]);
        }
    }
}

/// the terminal-launcher wall contract for the oracle, on a real
/// daemon: a `solve.sh` that outlives its window ends in a proven exit-124
/// (its deadline is the remaining Agent budget less the termination
/// reserve) with the container kept, and the trial is still frozen and
/// verified. Dropping the exec at the full-budget terminal deadline would let
/// cancellation cleanup remove the container and fail the freeze as
/// infrastructure.
#[test]
#[ignore = "requires a Docker daemon, the static command authority, alpine:3.21 and apk network access at image build"]
fn the_oracle_timeout_is_a_proven_exit_124_that_is_frozen_and_verified() {
    let nonce = uuid::Uuid::new_v4().simple().to_string()[..12].to_owned();
    let mut task = task_from_parts(
        &nonce,
        LEAKY_DOCKERFILE,
        "/testbed",
        "#!/bin/sh\nsleep 600\n",
        std::time::Duration::from_secs(45),
    );
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let plan = TrialPlan {
        verify: VerifyMode::Fresh,
        agent_budget: Some(std::time::Duration::from_secs(45)),
        networks: crate::model::wire::policy::TrialNetworks {
            agent: crate::model::wire::policy::PhaseNetwork::NoNetwork,
            verifier: crate::model::wire::policy::PhaseNetwork::NoNetwork,
        },
    };
    let _cleanup = RemoveTags(vec![task_image_tag(&task)]);

    tokio::task::LocalSet::new().block_on(&runtime, async {
        let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> = RealClock::new();
        let worker =
            HarborWorker::open_on(&docker_provider(), &clock, None).expect("local services");
        let svc = worker.services(&clock);
        let (os, architecture) = svc
            .image_runtime
            .as_deref()
            .expect("the Docker integration worker has an image runtime")
            .build_platform()
            .expect("the daemon reports its platform");
        let platform =
            aiperf_eval::execution::task::image::TaskPlatform::decide(&task, &os, &architecture)
                .expect("the daemon admits the fixture platform");
        let prepared = prepare_task_image(&task, &svc, &platform, None)
            .await
            .expect("the unmodified image is prepared");
        task.image = TaskImage::Prepared(prepared.entry.prepared_image().unwrap());
        let OracleRun::Ran { record, solve } =
            run_oracle_attempt(&task, plan, &svc, None, None).await
        else {
            panic!("the fixture has a solution");
        };
        assert!(
            matches!(
                solve,
                Some(aiperf_core::model::agent::tool::ToolTermination::TimedOut { .. })
            ),
            "a proven exit-124 at the reserved deadline, not {solve:?}"
        );
        // The container survived the wall: the freeze diffed the intact
        // workspace and the verifier graded it (reward 0 — the sleeping
        // solve.sh never applied the fix).
        assert!(
            matches!(record.verification, VerifyRecord::Verified { .. }),
            "the timed-out oracle still froze and verified: {:?}",
            record.verification
        );
        assert_eq!(record.reward(), Some(0.0), "{:?}", record.verification);
        worker.close().await;
    });
}
