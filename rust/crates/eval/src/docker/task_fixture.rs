// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Canonical cross-crate export of the fixture-backed Docker CLI harness: a scripted
//! `docker` binary (real process spawn and pipes, no daemon) driving the actual
//! `DockerTaskMechanism` trusted-helper transport. The in-crate `task_mechanism/tests`
//! witnesses and sibling crates' tests both consume this module instead of keeping
//! private copies. Fixture-only protocol qualification (`FixtureInteractiveMechanism`)
//! never changes production admission: the real mechanism keeps refusing
//! `supports_agent_protocol`.

use std::path::{Path, PathBuf};
use std::rc::Rc;

use crate::capture::shell::shell_quote;
use crate::execution::contracts::execution::{
    AUTHORITY_SOURCE_DIRECTORY, AUTHORITY_TARGET, RUN_LABEL,
};
use crate::execution::task_runtime::{
    HelperTransport, LocalBoxFuture, PreparedTaskOpen, TaskAdmissionRequest, TaskContextRequest,
    TaskMechanism,
};
#[cfg(target_os = "linux")]
use crate::model::wire::task::protocol as task_protocol;
use crate::model::wire::task::runtime::{
    DeletionObservation, HelperMode, OwnedTaskIdentity, TargetObservation, TaskPathProtections,
    TaskRuntimeError,
};
use aiperf_core::clock::Clock;

use crate::docker::command_authority_available;
use crate::docker::task_mechanism::{DockerTaskMechanism, TASK_LABEL};

/// Writes the scripted fixture CLI: resource calls are recorded under
/// `fixture/calls`, read-only connection probes under `fixture/connection-calls`.
/// It serves recorded Docker documents and dispatches `exec` to the real staged
/// command authority (or `cat`). No ambient credential values are recorded.
pub fn write_fixture_cli(fixture: &Path) -> PathBuf {
    let script = format!(
        r#"#!/bin/sh
fixture={fixture}
ledger=calls
counter=counter
case "$1" in context|info) ledger=connection-calls; counter=connection-counter;; esac
mkdir -p "$fixture/$ledger"
# The long-lived exec is spawned concurrently with the runtime's own work, so
# serialize the counter's read-modify-write for prologues to record distinct
# unmangled slots. The lock is released before dispatch — it is never held
# through the echoing exec.
(
  flock -x 9
  n=0
  if [ -f "$fixture/$counter" ]; then n=$(cat "$fixture/$counter"); fi
  printf '%s\n' "$@" > "$fixture/$ledger/$n"
  n=$((n+1))
  printf '%s\n' "$n" > "$fixture/$counter"
) 9>"$fixture/calls.lock"
# Opt-in controlled fixture values prove selector forwarding without logging
# any actual inherited environment or credential contents.
assert_selection() {{
  [ ! -f "$fixture/expect-$1" ] || [ "$2" = "$(cat "$fixture/expect-$1")" ]
}}
assert_selection host "${{DOCKER_HOST-}}" || exit 1
assert_selection config "${{DOCKER_CONFIG-}}" || exit 1
assert_selection cert-path "${{DOCKER_CERT_PATH-}}" || exit 1
assert_selection tls-verify "${{DOCKER_TLS_VERIFY-}}" || exit 1
assert_selection ssh-sock "${{SSH_AUTH_SOCK-}}" || exit 1
assert_selection cwd "$PWD" || exit 1
if [ "$1" != context ]; then
  assert_selection context "${{DOCKER_CONTEXT-}}" || exit 1
fi
last=""
for a in "$@"; do last="$a"; done
case "$1" in
  context)
    [ "$2" = show ] || exit 1
    if [ -f "$fixture/current-context" ]; then cat "$fixture/current-context";
    else printf 'fixture-original-context\n'; fi
    ;;
  info)
    if [ -f "$fixture/info-error" ]; then exit 1; fi
    if [ -f "$fixture/info.json" ]; then cat "$fixture/info.json";
    else printf '%s\n' '{{"ID":"fixture-original-daemon"}}'; fi
    ;;
  image)
    if [ "$2" = inspect ] && [ "$4" = '{{{{json .Config}}}}' ]; then
      if [ "$last" = "$(cat "$fixture/image-id")" ]; then
        cat "$fixture/image-config.json"
      elif [ -f "$fixture/tag-address" ] && [ -f "$fixture/tag-config.json" ] && [ "$last" = "$(cat "$fixture/tag-address")" ]; then
        cat "$fixture/tag-config.json"
      else
        exit 1
      fi
    else
      exit 1
    fi
    ;;
  network)
    case "$2" in
      inspect)
        if [ -f "$fixture/network-state" ]; then
          cat "$fixture/network-state"
        else
          echo "Error response from daemon: network not found" >&2
          exit 1
        fi
        ;;
      create)
        if [ -f "$fixture/network-race-state" ]; then
          cp "$fixture/network-race-state" "$fixture/network-state"
          exit 1
        fi
        if [ -f "$fixture/network-create-error" ]; then exit 1; fi
        printf 'bridge false\n' > "$fixture/network-state"
        touch "$fixture/network-created"
        ;;
    esac
    ;;
  container)
    # The format! template quadruple-escapes the literal double-brace selector.
    if [ -f "$fixture/stall-config-inspect" ] && [ "$4" = '{{{{json .Config}}}}' ]; then
      exec sleep 300
    fi
    known=""
    if [ -f "$fixture/record-id" ] && [ "$last" = "$(cat "$fixture/record-id")" ]; then known=1; fi
    if [ -f "$fixture/record-name" ] && [ "$last" = "$(cat "$fixture/record-name")" ]; then known=1; fi
    if [ -f "$fixture/alive" ] && [ -f "$fixture/record.json" ] && [ -n "$known" ]; then
      if [ "$4" = '{{{{json .Config}}}}' ]; then
        cat "$fixture/record-config.json"
      else
        cat "$fixture/record.json"
      fi
    else
      # Real Docker (29.x) still writes the `--format` document newline to
      # stdout when the lookup fails; the exact error rides stderr.
      printf '\n'
      echo "Error response from daemon: No such container: $last" >&2
      exit 1
    fi
    ;;
  create)
    # A stalled daemon: the client never returns, so a cancelled create leaves its
    # daemon-side effect undecided until a test materializes it by hand.
    if [ -f "$fixture/stall-create" ]; then exec sleep 3600; fi
    if [ -f "$fixture/create-error" ]; then
      echo "Error response from daemon: create refused" >&2
      exit 1
    fi
    touch "$fixture/alive"
    if [ -f "$fixture/record-template.json" ]; then
      auth=""
      for a in "$@"; do
        case "$a" in
          type=bind,*command-authority*,readonly) auth="$a";;
        esac
      done
      # Extract the bind source byte-safely: it ends at the first comma (the
      # --mount field separator, refused by production like Docker's own
      # syntax); raw control bytes are not commas and pass through intact.
      case "$auth" in
        type=bind,source=*)
          src=${{auth#type=bind,source=}}
          src=${{src%%,*}}
          ;;
        *)
          src=""
          ;;
      esac
      # JSON-encode the path byte-exactly: od renders every byte as hex, so
      # control bytes and trailing newlines survive (no command substitution
      # ever holds the raw path), and the template splice below is literal.
      hex=$(printf '%s' "$src" | od -An -v -tx1 | tr -d ' \n')
      json_src=""
      while [ -n "$hex" ]; do
        byte=${{hex%"${{hex#??}}"}}
        hex=${{hex#??}}
        case "$byte" in
          22) json_src="$json_src\\\"" ;;
          5c) json_src="$json_src\\\\" ;;
          08) json_src="$json_src\\b" ;;
          09) json_src="$json_src\\t" ;;
          0a) json_src="$json_src\\n" ;;
          0c) json_src="$json_src\\f" ;;
          0d) json_src="$json_src\\r" ;;
          0[0-9a-f]|1[0-9a-f]) json_src="$json_src\\u00$byte" ;;
          *) json_src="$json_src$(printf "\\$(printf '%03o' "0x$byte")")" ;;
        esac
      done
      template=$(cat "$fixture/record-template.json")
      case "$template" in
        *@SOURCE@*)
          # The template carries exactly one placeholder (the mount source).
          printf '%s%s%s\n' "${{template%%@SOURCE@*}}" "$json_src" "${{template#*@SOURCE@}}" > "$fixture/record.json"
          ;;
        *)
          printf '%s\n' "$template" > "$fixture/record.json"
          ;;
      esac
    fi
    ;;
  rm)
    touch "$fixture/rm-started"
    if [ -f "$fixture/rm-error" ]; then exit 1; fi
    rm -f "$fixture/alive"
    ;;
  exec)
    if [ -f "$fixture/real-command-authority" ]; then
      helper=$(cat "$fixture/real-command-authority")
      if [ -f "$fixture/helper-transport-fails" ]; then
        "$helper" "$last"
        exit 79
      fi
      exec "$helper" "$last"
    fi
    exec cat
    ;;
esac
exit 0
"#,
        // Single-quote the fixture directory for the generated shell: quotes,
        // $, backticks, backslashes and control bytes stay literal.
        fixture = shell_quote(&fixture.to_string_lossy()),
    );
    let path = fixture.join("docker-fixture");
    std::fs::write(&path, script).expect("write fixture CLI");
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
            .expect("executable fixture");
    }
    path
}

/// Reads one recorded fixture CLI invocation as its original argument lines.
pub fn read_call(fixture: &Path, index: usize) -> Vec<String> {
    std::fs::read_to_string(fixture.join("calls").join(index.to_string()))
        .unwrap_or_default()
        .lines()
        .map(str::to_owned)
        .collect()
}

/// Separate container/image Config responses. Ordinary fixtures share image
/// defaults; cwd-selection controls replace the image response independently.
/// The full record serves image/labels/state/mounts, not command configuration.
pub fn write_record_config(fixture: &Path, config: &str) {
    std::fs::write(fixture.join("record-config.json"), config).expect("container config fixture");
    std::fs::write(fixture.join("image-config.json"), config).expect("image config fixture");
}

/// Exact container addresses and the immutable image ID resolved at creation.
pub fn write_record_addresses(fixture: &Path, name: &str, id: &str, image: &str) -> String {
    std::fs::write(fixture.join("record-id"), id).expect("record id fixture");
    std::fs::write(fixture.join("record-name"), name).expect("record name fixture");
    let resolved_image = if crate::model::wire::image::is_sha256_digest(image) {
        image.to_owned()
    } else {
        format!("sha256:{}", "a".repeat(64))
    };
    std::fs::write(fixture.join("image-id"), &resolved_image).expect("resolved image fixture");
    resolved_image
}

/// Ownership/run labels stamped on the fixture container record.
fn record_labels(task_id: &str) -> serde_json::Map<String, serde_json::Value> {
    let mut labels = serde_json::Map::new();
    labels.insert(TASK_LABEL.to_owned(), task_id.into());
    labels.insert(RUN_LABEL.to_owned(), "runlab1".into());
    labels
}

/// The container record fixture, shaped exactly like the daemon's
/// `{{json .}}` document and referencing the real staged authority source
/// under the task workspace. serde_json owns all string escaping, so any
/// representable workspace path stays valid JSON.
pub fn write_record(
    fixture: &Path,
    name: &str,
    id: &str,
    image: &str,
    workspace: &Path,
    task_id: &str,
) {
    let resolved_image = write_record_addresses(fixture, name, id, image);
    write_record_config(fixture, "{\"User\":\"\",\"Hostname\":\"\",\"Env\":null}");
    let source = workspace.join(AUTHORITY_SOURCE_DIRECTORY);
    let mut tmpfs = serde_json::Map::new();
    tmpfs.insert(
        format!("/work/{AUTHORITY_SOURCE_DIRECTORY}"),
        "ro,nosuid,nodev,noexec,size=4096".into(),
    );
    let record = serde_json::json!({
        "Id": id,
        "Name": format!("/{name}"),
        "Image": resolved_image,
        "RestartCount": 0,
        "State": { "Running": true, "StartedAt": "2026-10-23T00:00:00Z" },
        "Config": {
            "Image": image,
            "User": "",
            "Labels": record_labels(task_id),
        },
        "HostConfig": {
            "Privileged": false,
            "PidMode": "",
            "CapAdd": null,
            "CapDrop": null,
            "SecurityOpt": null,
            "Tmpfs": tmpfs,
        },
        "Mounts": [
            {
                "Type": "bind",
                "Source": source.to_string_lossy(),
                "Destination": AUTHORITY_TARGET,
                "RW": false,
            },
            {
                "Type": "bind",
                "Source": workspace.to_string_lossy(),
                "Destination": "/work",
                "RW": true,
            },
        ],
    });
    std::fs::write(fixture.join("record.json"), record.to_string())
        .expect("container record fixture");
}

/// The workspace-less record template: the environment-owned authority staging
/// path is known only once creation assembles the create argv, so the fixture
/// CLI substitutes `@SOURCE@` from the argv it records. No workspace bind and
/// no alias mask exist without a declared workspace.
pub fn write_record_template(fixture: &Path, name: &str, id: &str, image: &str, task_id: &str) {
    let resolved_image = write_record_addresses(fixture, name, id, image);
    write_record_config(fixture, "{\"User\":\"\",\"Hostname\":\"\",\"Env\":null}");
    let template = serde_json::json!({
        "Id": id,
        "Name": format!("/{name}"),
        "Image": resolved_image,
        "RestartCount": 0,
        "State": { "Running": true, "StartedAt": "2026-10-23T00:00:00Z" },
        "Config": {
            "Image": image,
            "User": "",
            "Labels": record_labels(task_id),
        },
        "HostConfig": {
            "Privileged": false,
            "PidMode": "",
            "CapAdd": null,
            "CapDrop": null,
            "SecurityOpt": null,
        },
        "Mounts": [
            {
                "Type": "bind",
                "Source": "@SOURCE@",
                "Destination": AUTHORITY_TARGET,
                "RW": false,
            },
        ],
    });
    std::fs::write(fixture.join("record-template.json"), template.to_string())
        .expect("container record template fixture");
}

/// Fixture root, recorded CLI invocations and the real mechanism under test.
pub struct Harness {
    _root: tempfile::TempDir,
    /// The fixture directory the scripted CLI records into.
    pub fixture: PathBuf,
    /// The real mechanism driving the fixture CLI.
    pub mechanism: DockerTaskMechanism,
    /// The caller-injected clock the mechanism was built with.
    pub clock: Rc<dyn Clock>,
}

/// Builds the fixture CLI and the real mechanism, or skips on degraded builds
/// without the embedded command authority.
pub fn harness(clock: Rc<dyn Clock>) -> Option<Harness> {
    if !command_authority_available() {
        eprintln!("degraded build carries no static authority; authority-backed pin not exercised");
        return None;
    }
    let root = tempfile::tempdir().expect("fixture root");
    let fixture = root.path().join("fixture");
    std::fs::create_dir_all(&fixture).expect("fixture directory");
    let cli = write_fixture_cli(&fixture);
    let mechanism = DockerTaskMechanism::with_cli_for_test(&cli.to_string_lossy(), clock.clone())
        .expect("authority present on this build");
    Some(Harness {
        _root: root,
        fixture,
        mechanism,
        clock,
    })
}

/// Host group list when representable in a framed command request, else the
/// caller skips: the fixture witness never runs with a degraded identity.
#[cfg(target_os = "linux")]
pub fn host_fixture_groups() -> Option<Vec<libc::gid_t>> {
    let groups = loop {
        // SAFETY: a null buffer with size zero reports the current group count.
        let count = unsafe { libc::getgroups(0, std::ptr::null_mut()) };
        assert!(count >= 0);
        let mut groups = vec![0; usize::try_from(count).unwrap()];
        // SAFETY: the writable buffer covers the advertised count.
        let filled = unsafe { libc::getgroups(count, groups.as_mut_ptr()) };
        if filled >= 0 && filled <= count {
            groups.truncate(usize::try_from(filled).unwrap());
            break groups;
        }
        if filled < 0 {
            assert_eq!(
                std::io::Error::last_os_error().raw_os_error(),
                Some(libc::EINVAL)
            );
        }
    };
    let groups = admitted_fixture_groups(groups);
    if groups.is_none() {
        eprintln!("docker-helper-witness-unavailable=host-groups-not-representable");
    }
    groups
}

/// The group list admitted by framed command-request validation, when the host
/// list is representable at all.
#[cfg(target_os = "linux")]
pub fn admitted_fixture_groups(groups: Vec<libc::gid_t>) -> Option<Vec<libc::gid_t>> {
    let request = task_protocol::CommandRequest {
        task: "fixture-preflight".into(),
        command: "fixture-preflight".into(),
        purpose: task_protocol::CommandPurpose::Agent,
        argv: vec!["/bin/sh".into()],
        cwd: "/".into(),
        environment: std::collections::BTreeMap::new(),
        uid: 0,
        gid: 0,
        groups,
    };
    request.validate().ok()?;
    Some(request.groups)
}

/// Explicit fixture-only qualification; production admission remains unavailable.
/// Fields stay public so existing in-crate fixture constructions keep their shape.
pub struct FixtureInteractiveMechanism {
    /// The real mechanism every effect delegates to.
    pub inner: Rc<DockerTaskMechanism>,
    /// Fixture-only interactive Agent protocol qualification.
    pub has_interactive_support: bool,
}

impl TaskMechanism for FixtureInteractiveMechanism {
    fn supports_agent_protocol(&self) -> bool {
        self.has_interactive_support
    }
    fn admit(
        &self,
        request: TaskAdmissionRequest<'_>,
    ) -> Result<PreparedTaskOpen, TaskRuntimeError> {
        self.inner.admit(request)
    }

    fn qualify_preparation<'a>(
        &'a self,
        open: &'a PreparedTaskOpen,
        scope: Option<&'a crate::execution::task_custody::recording::TaskResourceAdmissionScope>,
    ) -> LocalBoxFuture<'a, Result<PreparedTaskOpen, TaskRuntimeError>> {
        self.inner.qualify_preparation(open, scope)
    }

    fn retire_preparation(
        &self,
        retirement: crate::execution::task_runtime::TaskPreparationRetirement,
    ) -> Result<(), TaskRuntimeError> {
        self.inner.retire_preparation(retirement)
    }

    fn create<'a>(
        &'a self,
        open: &'a PreparedTaskOpen,
    ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>> {
        self.inner.create(open)
    }

    fn inspect<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>> {
        self.inner.inspect(target)
    }

    fn path_protections(
        &self,
        target: &OwnedTaskIdentity,
    ) -> Result<TaskPathProtections, TaskRuntimeError> {
        self.inner.path_protections(target)
    }

    fn command_context_base<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<TaskContextRequest, TaskRuntimeError>> {
        self.inner.command_context_base(target)
    }

    fn open_helper_stream<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
        mode: HelperMode,
    ) -> LocalBoxFuture<'a, Result<HelperTransport, TaskRuntimeError>> {
        self.inner.open_helper_stream(target, mode)
    }

    fn delete<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<DeletionObservation, TaskRuntimeError>> {
        self.inner.delete(target)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The create-time authority-source substitution splices the bind path
    /// literally and byte-exactly: shell/sed metacharacters, JSON-significant
    /// bytes and raw control bytes (newline, tab, trailing newline in the leaf)
    /// round-trip through the generated record document — with the fixture
    /// directory itself carrying shell metacharacters through the generated
    /// script's own embedding.
    #[test]
    fn record_template_substitution_preserves_special_character_paths() {
        let root = tempfile::tempdir().unwrap();
        let fixture = root.path().join("we'ird $`\\dir \"q\" x").join("fixture");
        std::fs::create_dir_all(&fixture).unwrap();
        let cli = write_fixture_cli(&fixture);
        write_record_template(
            &fixture,
            "aiperf-task-runlab1-t1",
            &"b".repeat(64),
            "sha256:proof",
            "t1",
        );
        for leaf in [
            "we'ird \"quo\\e&d|ir",
            "new\nline\ttab",
            "trailing-newline\n",
        ] {
            let special = root.path().join(leaf).join(AUTHORITY_SOURCE_DIRECTORY);
            let mount = format!(
                "type=bind,source={},target={AUTHORITY_TARGET},readonly",
                special.display()
            );
            let output = std::process::Command::new(&cli)
                .arg("create")
                .arg("--mount")
                .arg(&mount)
                .output()
                .unwrap();
            assert!(output.status.success());
            let bytes = std::fs::read(fixture.join("record.json")).unwrap();
            let record: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(
                record["Mounts"][0]["Source"],
                serde_json::Value::String(special.to_string_lossy().into_owned()),
                "record.json must carry the exact bind source, JSON-escaped: {leaf:?}"
            );
        }
    }
}
