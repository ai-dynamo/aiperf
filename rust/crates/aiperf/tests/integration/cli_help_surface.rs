// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Top-level routing and help-surface e2e coverage.

use std::process::{Command, Output};

#[cfg(unix)]
#[test]
fn delegated_utility_uses_executable_sibling_before_path() {
    use std::os::unix::fs::PermissionsExt;

    let directory = tempfile::tempdir().expect("installed CLI fixture");
    let sibling_dir = directory.path().join("installed");
    let path_dir = directory.path().join("path");
    std::fs::create_dir_all(&sibling_dir).unwrap();
    std::fs::create_dir_all(&path_dir).unwrap();
    let binary = sibling_dir.join("aiperf");
    std::fs::copy(
        crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf")),
        &binary,
    )
    .expect("copy native binary beside interpreter");
    let sibling_log = directory.path().join("sibling-argv");
    let path_log = directory.path().join("path-argv");
    for (directory, log) in [(&sibling_dir, &sibling_log), (&path_dir, &path_log)] {
        let script = format!(
            "#!/bin/sh\n{{ printf 'CALL\\n'; printf '<%s>\\n' \"$@\"; }} >> '{}'\nprintf 'sibling utility help\\n'\n",
            log.to_string_lossy().replace('\'', "'\\''")
        );
        for name in ["python3", "python"] {
            let python = directory.join(name);
            std::fs::write(&python, &script).unwrap();
            std::fs::set_permissions(&python, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
    }
    let output = Command::new(&binary)
        .args(["analyze", "--help"])
        .env_remove("AIPERF_PYTHON")
        .env("PATH", &path_dir)
        .output()
        .expect("run installed CLI without activating its environment");
    assert!(output.status.success(), "{}", stderr_of(&output));
    let argv = std::fs::read_to_string(&sibling_log).expect("sibling interpreter ran");
    assert_eq!(argv.lines().filter(|line| *line == "CALL").count(), 3);
    assert!(
        argv.contains("<-I>\n<-m>\n<aiperf.analyze>\n<--help>"),
        "{argv}"
    );
    assert_eq!(stdout_of(&output), "sibling utility help\n");
    assert!(!path_log.exists(), "PATH interpreter must not run");
}

#[cfg(unix)]
#[test]
fn delegated_plot_dependency_hint_only_appears_for_exit_one() {
    use std::os::unix::fs::PermissionsExt;

    let directory = tempfile::tempdir().unwrap();
    let python = directory.path().join("python");
    for code in [1, 2, 130, 143] {
        std::fs::write(
            &python,
            format!("#!/bin/sh\nif [ \"$2\" = -c ]; then exit 0; fi\nexit {code}\n"),
        )
        .unwrap();
        std::fs::set_permissions(&python, std::fs::Permissions::from_mode(0o755)).unwrap();
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .arg("plot")
        .env("AIPERF_PYTHON", &python)
        .output()
        .unwrap();
        assert_eq!(output.status.code(), Some(code));
        assert_eq!(
            stderr_of(&output).contains("If plotting dependencies are missing"),
            code == 1
        );
    }
}

fn aiperf(args: &[&str]) -> Output {
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(args)
    // `analyze`/`plot` delegate to a Python interpreter; keep these tests
    // independent of the host Python environment.
    .env("AIPERF_PYTHON", "this-python-does-not-exist")
    .output()
    .expect("spawn aiperf")
}

fn stdout_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

/// Spawn `aiperf <args>` with `HOME` pointed at `home` and every shell probe
/// cleared, so a completion install writes only inside the temp directory and
/// resolves the same shell-specific paths on every host.
fn aiperf_in_home(args: &[&str], home: &std::path::Path) -> Output {
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(args)
    .env("AIPERF_PYTHON", "this-python-does-not-exist")
    .env("HOME", home)
    .env_remove("USERPROFILE")
    .env_remove("SHELL")
    .env_remove("ZSH")
    .env_remove("ZSH_CUSTOM")
    .env_remove("ZSH_VERSION")
    .env_remove("BASH_VERSION")
    .env_remove("FISH_VERSION")
    .output()
    .expect("spawn aiperf")
}

fn stderr_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// A zero phase count authored in the document is refused by the Config-v2
/// decode, not by the plain-CLI positivity refusals that classify
/// `--concurrency 0` / `--request-count 0` as usage errors at exit 2: the value
/// comes from the file, so it keeps exit 1.
///
/// The decode refusal is `validate_positive_phase_count` and its diagnostic is
/// the generic `phase count must be >= 1` — it does not name the field (the
/// field-named `Phase '<name>': <field> must be >= 1` belongs to the later
/// resolved-config validator). The fixture paths therefore carry no field
/// name, so this assertion can only be satisfied by the diagnostic itself and
/// not by the `parse Config-v2 YAML <path>` context line that echoes the file
/// name.
#[test]
fn document_authored_zero_phase_values_remain_runtime_errors() {
    let directory = tempfile::tempdir().unwrap();
    for (index, (concurrency, requests)) in [(0, 1), (1, 0)].into_iter().enumerate() {
        let path = directory
            .path()
            .join(format!("zero-phase-value-{index}.json"));
        let config = serde_json::json!({
            "schemaVersion": "2.0",
            "benchmark": {
                "model": "mock-model",
                "endpoint": {"type": "chat", "url": "http://127.0.0.1:9"},
                "tokenizer": {"name": "builtin"},
                "dataset": {"type": "synthetic", "prompts": {"isl": 8, "osl": 4}},
                "phases": [{"name": "profiling", "type": "concurrency",
                    "concurrency": concurrency, "requests": requests}],
            },
        });
        std::fs::write(&path, serde_json::to_vec(&config).unwrap()).unwrap();
        let output = aiperf(&["profile", "--config", path.to_str().unwrap(), "--dry-run"]);
        assert_eq!(output.status.code(), Some(1), "{}", stderr_of(&output));
        let text = stderr_of(&output);
        assert!(
            text.contains("must be >= 1"),
            "a document-authored zero count is a decode refusal at exit 1, not a \
             usage error, and must report the count bound: {text}"
        );
    }
}

/// Local `profile` keeps refusing an explicit `sweep: null`: only `kube
/// generate` renders it as a plain job (Python AIPerf never runs
/// `_check_no_sweep_keys` there), so the shared Config-v2 compile must not
/// change.
#[test]
fn local_profile_refuses_an_explicit_null_sweep() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("null-sweep.yaml");
    std::fs::write(
        &path,
        r#"schemaVersion: "2.0"
benchmark:
  model: mock-model
  endpoint: {type: chat, url: "http://127.0.0.1:9"}
  tokenizer: {name: builtin}
  dataset: {type: synthetic, prompts: {isl: 8, osl: 4}}
  phases: [{name: profiling, type: concurrency, concurrency: 1, requests: 1}]
sweep: ~
"#,
    )
    .unwrap();
    let output = aiperf(&["profile", "--config", path.to_str().unwrap(), "--dry-run"]);
    let text = stderr_of(&output);
    assert_eq!(output.status.code(), Some(1), "{text}");
    assert!(
        text.contains("sweep: must be a mapping"),
        "an explicit null sweep is refused as an invalid sweep: {text}"
    );
}

/// Spawn `aiperf <args>` with the colour environment pinned, so a host that
/// exports `NO_COLOR` or `CLICOLOR_FORCE` cannot change what a diagnostic
/// looks like. `CLICOLOR_FORCE` is the switch clap's colour policy reads on a
/// piped stderr (`anstream`'s `Auto` choice), so it is how a test observes
/// whether clap's own renderer or the plain field renderer produced the text.
fn aiperf_coloured(args: &[&str], force_colour: bool) -> Output {
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args(args)
        .env("AIPERF_PYTHON", "this-python-does-not-exist")
        .env_remove("NO_COLOR");
    if force_colour {
        command.env("CLICOLOR_FORCE", "1");
    } else {
        command.env_remove("CLICOLOR_FORCE");
    }
    command.output().expect("spawn aiperf")
}

/// Drive the executable, not just the sanitizer, so deleting the print or
/// usage-error wiring reintroduces a forged line and fails this contract.
#[test]
fn authored_argv_cannot_forge_console_verdict_lines() {
    const AUTHORED: &str = "x\nOK: forged\u{1b}\u{7}\u{00ad}";
    let detach = format!("--detach={AUTHORED}");
    let operator = format!("--operator={AUTHORED}");
    let output = format!("--output={AUTHORED}");
    let unknown = format!("--bogus-{AUTHORED}");
    let invalid_format = format!("--format={AUTHORED}");
    let cases = [
        vec!["kube", "profile", detach.as_str()],
        vec!["kube", "generate", operator.as_str()],
        vec!["kube", "list", output.as_str()],
        vec!["eval", "status", unknown.as_str()],
        vec!["eval", "status", "unused", invalid_format.as_str()],
        vec![AUTHORED],
        vec!["kube", AUTHORED],
    ];
    let cases = cases.into_iter();
    #[cfg(feature = "distributed")]
    let cases = cases.chain([vec!["slurm", AUTHORED]]);
    for args in cases {
        let output = aiperf_coloured(&args, false);
        assert_eq!(output.status.code(), Some(2), "{args:?}: {output:?}");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains("OK: forged"), "{args:?}: {stderr:?}");
        assert!(
            !stderr.lines().any(|line| line.starts_with("OK:")),
            "{args:?}: {stderr:?}"
        );
        for hazard in ['\u{1b}', '\u{7}', '\u{00ad}'] {
            assert!(!stderr.contains(hazard), "{args:?}: {stderr:?}");
        }
    }
    let clean = aiperf_coloured(&["eval", "status", "--ordinary-unknown"], false);
    assert_eq!(clean.status.code(), Some(2));
    let stderr = String::from_utf8(clean.stderr).unwrap();
    assert!(stderr.contains("--ordinary-unknown"), "{stderr:?}");
    assert!(!stderr.contains('\u{FFFD}'), "{stderr:?}");
}

/// Neutralizing the authored values must not cost clap its styling: a
/// diagnostic the field rule leaves byte-identical still goes through clap's
/// own renderer, so a terminal keeps the styled `error:` label, while a
/// hazardous authored value is still flattened under exactly that colour
/// policy. Forcing colour on a piped stderr is what makes both observable.
#[test]
fn clap_diagnostics_keep_their_styling_and_still_neutralize_authored_values() {
    let forced = aiperf_coloured(&["eval", "status", "--bogus"], true);
    assert_eq!(forced.status.code(), Some(2));
    let stderr = stderr_of(&forced);
    assert!(
        stderr.contains('\u{1b}'),
        "clap's renderer keeps the styled `error:` label:\n{stderr:?}"
    );

    let piped = aiperf_coloured(&["eval", "status", "--bogus"], false);
    assert_eq!(piped.status.code(), Some(2));
    let stderr = stderr_of(&piped);
    assert!(
        !stderr.contains('\u{1b}'),
        "a piped stderr without CLICOLOR_FORCE stays plain:\n{stderr:?}"
    );

    let authored = "--bogus-x\nOK: forged";
    let forged = aiperf_coloured(&["eval", "status", authored], true);
    assert_eq!(forged.status.code(), Some(2));
    let stderr = stderr_of(&forged);
    assert!(stderr.contains("OK: forged"), "{stderr:?}");
    assert!(
        !stderr.lines().any(|line| line.starts_with("OK:")),
        "styling must not reopen the forged-line class:\n{stderr:?}"
    );
}

#[test]
fn top_level_help_describes_public_commands_and_hides_internal_roles() {
    let output = aiperf(&["--help"]);
    assert_eq!(output.status.code(), Some(0));
    let stdout = stdout_of(&output);
    assert!(stdout.contains("Usage: aiperf <COMMAND>"), "{stdout}");
    for (name, fragment) in [
        ("profile", "inference endpoint"),
        ("kube", "Kubernetes"),
        ("metrics", "metric definitions"),
    ] {
        let line = stdout
            .lines()
            .find(|line| line.trim_start().starts_with(name))
            .unwrap_or_else(|| panic!("`{name}` must be listed:\n{stdout}"));
        assert!(
            line.contains(fragment),
            "the `{name}` row must carry a one-line description: {line}"
        );
    }
    for internal in ["controller", "worker-group"] {
        assert!(
            !stdout
                .lines()
                .any(|line| line.trim_start().starts_with(internal)),
            "internal role `{internal}` must stay hidden from top-level help:\n{stdout}"
        );
    }
}

/// The root command table, in help order. Pinned here so the rendered root
/// surface below is an exact contract rather than a substring check: a new or
/// renamed command, or a changed one-line description, must update this table
/// deliberately. The name column width is derived from this table, so the
/// longest visible name (`speed-bench-report`) also fixes the alignment.
const ROOT_COMMAND_ROWS: &[(&str, &str)] = &[
    ("profile", "Profile an inference endpoint (benchmark run)"),
    ("config", "Author, validate, and expand Config-v2 files"),
    ("cache", "Manage prepared-input cache archives"),
    ("graph", "Validate, explain, and visualize workload graphs"),
    ("kube", "Run and manage benchmarks on Kubernetes"),
    ("eval", "Run Harbor-compatible agentic evaluations"),
    ("playback", "Inspect and render playback bundles"),
    #[cfg(feature = "distributed")]
    ("slurm", "Generate and dispatch SLURM benchmark allocations"),
    ("analyze-trace", "Analyze a recorded request trace"),
    ("compare", "Compare two benchmark result files"),
    ("chat", "Chat with an OpenAI-compatible endpoint"),
    ("validate", "Validate a trace input file"),
    (
        "speed-bench-report",
        "Build a SPEED-Bench report from run directories",
    ),
    ("synthesize", "Synthesize an agentic session dataset"),
    ("metrics", "List and describe metric definitions"),
    ("plugins", "List registered plugins"),
    (
        "analyze",
        "Analyze exported benchmark records (Python utility)",
    ),
    ("plot", "Plot exported benchmark records (Python utility)"),
];

/// The three root option lines exactly as `print_help` renders them. Kept as
/// a literal so the alignment columns are part of the pinned contract.
///
/// `--install-completion` installs the generated script where the shell loads
/// it and takes the keyword-only `--shell <bash|zsh|fish>` (auto-detected when
/// omitted) plus `-o/--output <PATH>`; it never accepts a positional shell
/// (`completion::parse_argv` rejects one). The root row therefore advertises
/// the install action and the accepted shells, not a printed script.
const ROOT_OPTIONS: &str = concat!(
    "  -h, --help                       Print help\n",
    "  -V, --version                    Print version\n",
    "      --install-completion         Install shell completion (bash, zsh, or fish)\n",
);

/// The complete rendered root help, byte for byte: the version banner, the
/// usage line, the command table, and the three root options. The banner's
/// version is taken from `--version` so the pin survives a version bump while
/// still fixing the banner shape.
#[test]
fn root_help_pins_the_exact_rendered_surface() {
    let version = aiperf(&["--version"]);
    assert_eq!(version.status.code(), Some(0));
    let version = stdout_of(&version);
    let version = version.strip_suffix('\n').unwrap_or(&version);

    let mut rows = String::new();
    let width = ROOT_COMMAND_ROWS
        .iter()
        .map(|(name, _)| name.len())
        .max()
        .unwrap_or(0);
    for (name, about) in ROOT_COMMAND_ROWS {
        rows.push_str(&format!("  {name:<width$}  {about}\n"));
    }
    let expected = format!(
        "AIPerf {version}\n\nUsage: aiperf <COMMAND> [ARGS...]\n\nCommands:\n{rows}\nOptions:\n{ROOT_OPTIONS}"
    );

    let output = aiperf(&["--help"]);
    assert_eq!(output.status.code(), Some(0));
    assert!(output.stderr.is_empty(), "{}", stderr_of(&output));
    assert_eq!(stdout_of(&output), expected);
}

/// `-h`, `--help`, bare `aiperf`, and `aiperf help` (no target) are one
/// surface: the root router sends all four to the same printer, and the
/// documented policy gives each exit 0 on stdout. Pin the byte equality so a
/// new arm cannot drift one form.
#[test]
fn bare_short_and_help_render_the_same_surface() {
    let long = aiperf(&["--help"]);
    assert_eq!(long.status.code(), Some(0));
    let expected = stdout_of(&long);
    assert!(
        expected.starts_with("AIPerf "),
        "root help must lead with the banner:\n{expected}"
    );

    for args in [&[][..], &["-h"][..], &["help"][..]] {
        let output = aiperf(args);
        assert_eq!(
            output.status.code(),
            Some(0),
            "`aiperf {}` must exit 0",
            args.join(" ")
        );
        assert!(output.stderr.is_empty(), "{}", stderr_of(&output));
        assert_eq!(
            stdout_of(&output),
            expected,
            "`aiperf {}` must render the same root help as `aiperf --help`",
            args.join(" ")
        );
    }
}

#[test]
fn eval_help_examples_lead_with_shortcut_and_preserve_leaf_guidance() {
    let output = aiperf(&["eval", "run", "--help"]);
    assert_eq!(output.status.code(), Some(0));
    assert!(output.stderr.is_empty(), "{}", stderr_of(&output));
    let stdout = stdout_of(&output);
    let examples = "Examples:\n  Run SWE-bench Verified with an OpenAI-compatible model (Linux + Docker):\n    aiperf eval run -d swebench-verified -m MODEL --url URL --api-key-env OPENAI_API_KEY\n  Export OPENAI_API_KEY in your shell first; replace MODEL and URL with your model id and endpoint.\n  To select tasks, append --include-task-name 'TASK_GLOB' (repeat for more patterns).\n\n  Run a YAML configuration instead:\n    aiperf eval run eval.yaml -o eval-run\n  CONFIG and shortcut flags cannot be combined.";
    assert!(stdout.contains(examples), "{stdout}");
    assert!(
        stdout.contains("do not put secrets or hostnames in a profile id."),
        "{stdout}"
    );
    for (leaf, example) in [
        ("resume", "aiperf eval resume jobs/my-run"),
        ("regrade", "aiperf eval regrade jobs/my-run"),
        ("status", "aiperf eval status jobs/my-run --format json"),
        ("report", "aiperf eval report jobs/my-run"),
        (
            "inspect",
            "aiperf eval inspect jobs/my-run --trial default/TASK/rep-0 --redact",
        ),
        (
            "compare",
            "aiperf eval compare jobs/baseline jobs/candidate",
        ),
    ] {
        let output = aiperf(&["eval", leaf, "--help"]);
        assert_eq!(output.status.code(), Some(0), "{leaf}");
        let stdout = stdout_of(&output);
        assert!(stdout.contains(example), "{stdout}");
        if leaf == "inspect" {
            assert!(stdout.contains("Validation always runs first:"), "{stdout}");
            assert!(
                stdout.contains("Without --redact the output is Sensitive"),
                "{stdout}"
            );
        }
    }
    let output = aiperf(&["eval", "--help"]);
    let stdout = stdout_of(&output);
    assert!(
        stdout.contains("Run an evaluation from a configuration document or shortcut flags"),
        "{stdout}"
    );
    assert!(stdout.contains("ATIF trajectory projection"), "{stdout}");
}

#[test]
fn unknown_commands_get_a_suggestion_and_the_command_listing() {
    let output = aiperf(&["proflie"]);
    assert_eq!(output.status.code(), Some(2));
    let stderr = stderr_of(&output);
    assert!(
        stderr.contains("unknown command `proflie`; did you mean `profile`?"),
        "{stderr}"
    );
    assert!(stderr.contains("Commands:"), "{stderr}");
    assert!(!stderr.contains("Python utilities"), "{stderr}");
}

#[test]
fn a_forgotten_command_word_is_called_out() {
    let output = aiperf(&["-m", "X", "--url", "http://localhost:8000"]);
    assert_eq!(output.status.code(), Some(2));
    let stderr = stderr_of(&output);
    assert!(stderr.contains("options must follow a command"), "{stderr}");
    assert!(stderr.contains("aiperf profile"), "{stderr}");
}

#[test]
fn a_typo_root_flag_suggests_the_real_flag() {
    let output = aiperf(&["--versoin"]);
    assert_eq!(output.status.code(), Some(2));
    let stderr = stderr_of(&output);
    assert!(stderr.contains("did you mean `--version`?"), "{stderr}");
}

/// The suggestion is the oracle's: cyclopts selects it with CPython
/// `difflib.get_close_matches(cutoff=0.6)`, not an edit-distance budget, so a
/// longer typo still reaches the command and a distant one still gets no
/// hint. Expected values were executed against the pinned oracle
/// (`aiperf <token>`, cyclopts 4.x): `chatttt` -> `chat`, `pluginsssss` ->
/// `plugins`, `kube-profil` -> `profile`, `install-completion` ->
/// `--install-completion`, `servic` -> `service`, `xyzzy` -> no suggestion.
#[test]
fn unknown_command_suggestions_follow_the_oracle_matcher() {
    for (typed, expected) in [
        ("chatttt", "chat"),
        ("pluginsssss", "plugins"),
        ("kube-profil", "profile"),
        ("install-completion", "--install-completion"),
        // `service` is a refusal arm, not a visible row; the hint
        // still names a routable command, as the oracle's does.
        ("servic", "service"),
    ] {
        let output = aiperf(&[typed]);
        assert_eq!(output.status.code(), Some(2), "`aiperf {typed}`");
        let stderr = stderr_of(&output);
        assert!(
            stderr.contains(&format!(
                "unknown command `{typed}`; did you mean `{expected}`?"
            )),
            "`aiperf {typed}` must suggest `{expected}`:\n{stderr}"
        );
    }
    // No close match: the plain diagnostic, with no invented suggestion.
    for typed in ["xyzzy", "prox"] {
        let output = aiperf(&[typed]);
        assert_eq!(output.status.code(), Some(2));
        let stderr = stderr_of(&output);
        assert!(
            stderr.contains(&format!("unknown command `{typed}`\n")),
            "{stderr}"
        );
        assert!(!stderr.contains("did you mean"), "{stderr}");
    }
}

/// The oracle's cyclopts frontend recognizes `-h`/`--help` anywhere ahead of
/// the first `--` and prints the owning app's help, so an unknown leading
/// token still yields root help and exit 0.
#[test]
fn help_on_an_unknown_command_prints_root_help() {
    for argv in [
        &["extra", "--help"][..],
        &["extra", "-h"][..],
        &["extra", "--version", "--help"][..],
        &["--versoin", "--help"][..],
    ] {
        let output = aiperf(argv);
        assert_eq!(
            output.status.code(),
            Some(0),
            "`aiperf {}` must print root help",
            argv.join(" ")
        );
        let stdout = stdout_of(&output);
        assert!(
            stdout.contains("Usage: aiperf <COMMAND>"),
            "`aiperf {}` must print root help:\n{stdout}",
            argv.join(" ")
        );
        let stderr = stderr_of(&output);
        assert!(
            !stderr.contains("unknown command"),
            "`aiperf {}` must not report an unknown command:\n{stderr}",
            argv.join(" ")
        );
    }
}

/// The root version flag consumes the whole command line: tokens after
/// `--version` are unused and ignored, so the version still prints and the
/// process still exits 0.
///
/// This is the pinned oracle's behaviour, not a native concession. The oracle
/// registers `--version` through cyclopts' default `version_flags`, which
/// installs `App.version_print` as a command taking no positional parameters
/// (`cyclopts/core.py:553-561` registration, `:812-815` signature, at the
/// oracle's locked cyclopts 4.23.2), so unused tokens after the flag are
/// discarded. Measured against `ai-dynamo/aiperf@62510dc2b` (aiperf 0.13.0):
/// `aiperf --version extra`,
/// `--version profile`, `--version --bogus`, and `--version extra one` each
/// print `0.13.0` on stdout with empty stderr and exit 0. The native router
/// matches on `argv[0]` alone (`aiperf::dispatch`), so it
/// agrees; this test pins the agreement so a "reject trailing argv" change
/// cannot silently diverge from the oracle.
///
/// `-V` is a deliberate native superset: the oracle rejects it as an
/// unknown command, so there is no oracle trailing-token behaviour to match
/// for that spelling.
#[test]
fn version_flag_ignores_trailing_arguments_like_the_oracle() {
    let bare = aiperf(&["--version"]);
    assert_eq!(bare.status.code(), Some(0));
    let expected = stdout_of(&bare);
    assert!(
        !expected.is_empty(),
        "`aiperf --version` must print a version"
    );

    for trailing in [
        &["extra"][..],
        &["extra", "one"][..],
        &["profile"][..],
        &["--bogus"][..],
    ] {
        let mut args = vec!["--version"];
        args.extend_from_slice(trailing);
        let output = aiperf(&args);
        assert_eq!(
            output.status.code(),
            Some(0),
            "`aiperf {args:?}` must exit 0 like the oracle; stderr:\n{}",
            stderr_of(&output)
        );
        assert!(
            output.stderr.is_empty(),
            "`aiperf {args:?}` must keep stderr empty: {}",
            stderr_of(&output)
        );
        assert_eq!(
            stdout_of(&output),
            expected,
            "`aiperf {args:?}` must print the same version line as `aiperf --version`"
        );
    }
}

/// A help flag after the end-of-options delimiter belongs to the command, not
/// the root, so it must not turn an unknown leading token into root help.
#[test]
fn help_after_the_end_of_options_delimiter_does_not_claim_root_help() {
    let output = aiperf(&["extra", "--", "--help"]);
    assert_eq!(output.status.code(), Some(2));
    let stderr = stderr_of(&output);
    assert!(stderr.contains("unknown command `extra`"), "{stderr}");
}

/// The documented root version contract: both root spellings print one line on
/// stdout and exit 0. The line is the package version, followed by the git
/// revision `build.rs` baked in when the binary was built inside a checkout
/// (`build.rs`); outside a checkout the revision is empty and
/// the bare package version is printed instead of an error. The oracle
/// (`ai-dynamo/aiperf`) prints the bare installed package version and rejects
/// `-V` outright; the native surface is deliberately wider.
#[test]
fn version_flags_print_the_package_version_and_exit_zero() {
    let long = aiperf(&["--version"]);
    let short = aiperf(&["-V"]);
    for (flag, output) in [("--version", &long), ("-V", &short)] {
        assert_eq!(
            output.status.code(),
            Some(0),
            "`aiperf {flag}` must exit 0; stderr:\n{}",
            stderr_of(output)
        );
        assert!(
            output.stderr.is_empty(),
            "`aiperf {flag}` must keep stderr empty: {}",
            stderr_of(output)
        );
        let stdout = stdout_of(output);
        assert!(
            stdout.ends_with('\n'),
            "`aiperf {flag}` must terminate the line: {stdout:?}"
        );
        assert_eq!(
            stdout.lines().count(),
            1,
            "`aiperf {flag}` must print exactly one line: {stdout:?}"
        );
        assert_exact_version_line(stdout.trim_end_matches('\n'), flag);
    }
    assert_eq!(
        stdout_of(&long),
        stdout_of(&short),
        "both root spellings must report the same version"
    );
}

/// Require exactly the line `build.rs` baked into this build: the bare package
/// version when the build had no git revision, otherwise the package version
/// with the short revision and the `-dirty` marker when the tree was dirty.
/// The integration test target belongs to the same package as the binary, so
/// it sees the same `AIPERF_GIT_SHA`/`AIPERF_GIT_DIRTY` values.
fn assert_exact_version_line(line: &str, flag: &str) {
    let package = env!("CARGO_PKG_VERSION");
    let revision = env!("AIPERF_GIT_SHA");
    let expected = if revision.is_empty() {
        package.to_owned()
    } else if env!("AIPERF_GIT_DIRTY") == "1" {
        format!("{package} ({revision}-dirty)")
    } else {
        format!("{package} ({revision})")
    };
    assert_eq!(
        line, expected,
        "`aiperf {flag}` must print exactly the version line this build baked in"
    );
}

/// `--help` leads with the same version line, so a bug-report transcript shows
/// which build produced the help text.
#[test]
fn help_banner_leads_with_the_version_line() {
    let help = aiperf(&["--help"]);
    assert_eq!(help.status.code(), Some(0));
    let version = aiperf(&["--version"]);
    let banner = stdout_of(&help)
        .lines()
        .next()
        .unwrap_or_default()
        .to_owned();
    assert_eq!(
        banner,
        format!("AIPerf {}", stdout_of(&version).trim_end()),
        "the help banner must lead with the reported version"
    );
}

#[test]
fn help_forwards_to_the_named_command() {
    for target in ["profile", "kube", "graph", "cache"] {
        let output = aiperf(&["help", target]);
        assert_eq!(
            output.status.code(),
            Some(0),
            "`aiperf help {target}` stderr:\n{}",
            stderr_of(&output)
        );
        let stdout = stdout_of(&output);
        assert!(
            stdout.contains("Usage:"),
            "`aiperf help {target}` must print usage on stdout:\n{stdout}"
        );
    }
}

/// `aiperf help <cmd> <args>` re-dispatches with `--help` after the leading
/// command path and before the forwarded options: the role guards recognize
/// help in any position and resolve it before any role setup, so the role
/// never starts instead of printing help.
#[test]
fn help_forwarding_never_starts_a_role() {
    for target in ["controller", "worker-group"] {
        let output = aiperf(&["help", target, "--anything"]);
        assert_eq!(
            output.status.code(),
            Some(0),
            "`aiperf help {target} --anything` stderr:\n{}",
            stderr_of(&output)
        );
        let stdout = stdout_of(&output);
        assert!(
            stdout.contains("Usage: aiperf"),
            "`aiperf help {target} --anything` must print role help:\n{stdout}"
        );
    }
    #[cfg(feature = "distributed")]
    {
        let output = aiperf(&["help", "slurm", "run", "--config", "file"]);
        assert_eq!(
            output.status.code(),
            Some(0),
            "`aiperf help slurm run --config file` stderr:\n{}",
            stderr_of(&output)
        );
        let stdout = stdout_of(&output);
        assert!(
            stdout.contains("Usage: aiperf slurm"),
            "`aiperf help slurm run ...` must print help, not run the role:\n{stdout}"
        );
        let stderr = stderr_of(&output);
        assert!(
            !stderr.contains("topology") && !stderr.contains("SLURM"),
            "`aiperf help slurm run ...` must not resolve the allocation:\n{stderr}"
        );
    }
}

/// The direct form must be as safe as the forwarded form: role guards
/// recognize `-h`/`--help` in any position, before topology resolution,
/// environment mutation, bootstrap reads, or execution.
#[test]
fn direct_trailing_help_never_starts_a_role() {
    for (args, marker) in [
        (
            &["controller", "--benchmark-run", "run.json", "--help"][..],
            "Usage: aiperf controller",
        ),
        (
            &["worker-group", "--config", "file", "--help"][..],
            "Usage: aiperf worker-group",
        ),
    ] {
        let output = aiperf(args);
        assert_eq!(
            output.status.code(),
            Some(0),
            "`aiperf {}` stderr:\n{}",
            args.join(" "),
            stderr_of(&output)
        );
        let stdout = stdout_of(&output);
        assert!(
            stdout.contains(marker),
            "`aiperf {}` must print `{marker}`, not start the role:\n{stdout}",
            args.join(" ")
        );
    }
    #[cfg(feature = "distributed")]
    for args in [
        &["slurm", "run", "--config", "file", "--help"][..],
        &["slurm", "run", "--config", "file", "-h"][..],
    ] {
        let output = aiperf(args);
        assert_eq!(
            output.status.code(),
            Some(0),
            "`aiperf {}` stderr:\n{}",
            args.join(" "),
            stderr_of(&output)
        );
        let stdout = stdout_of(&output);
        assert!(
            stdout.contains("Usage: aiperf slurm"),
            "`aiperf {}` must print help, not run the role:\n{stdout}",
            args.join(" ")
        );
        let stderr = stderr_of(&output);
        assert!(
            !stderr.contains("topology") && !stderr.contains("SLURM"),
            "`aiperf {}` must not resolve the allocation:\n{stderr}",
            args.join(" ")
        );
    }
}

#[test]
fn allow_empty_content_help_explains_timeline_ttfo_and_tokens() {
    let output = aiperf(&["profile", "--help"]);
    assert_eq!(output.status.code(), Some(0));
    let stdout = stdout_of(&output);
    let normalized = stdout.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        normalized.contains(
            "Retain explicitly empty content or reasoning strings as timed responses for streaming \
             OpenAI Chat Completions. This changes TTFT and all metrics using the shared response \
             timeline, but TTFO still requires non-empty output and empty strings add no tokens."
        ),
        "full --allow-empty-content help missing:\n{stdout}"
    );
}

/// Forwarded help keeps the requested leaf: `aiperf help <path>` prints
/// exactly what `aiperf <path> --help` prints, for two- and three-level
/// commands alike.
#[test]
fn help_forwarding_preserves_the_requested_leaf() {
    for path in [
        &["kube", "list"][..],
        &["kube", "results", "list-runs"][..],
        &["metrics", "list"][..],
        &["config", "validate"][..],
        &["eval", "run"][..],
    ] {
        let mut via_help = vec!["help"];
        via_help.extend_from_slice(path);
        let forwarded = aiperf(&via_help);
        let mut direct_args = path.to_vec();
        direct_args.push("--help");
        let direct = aiperf(&direct_args);
        assert_eq!(
            forwarded.status.code(),
            Some(0),
            "`aiperf {}` stderr:\n{}",
            via_help.join(" "),
            stderr_of(&forwarded)
        );
        assert_eq!(
            direct.status.code(),
            Some(0),
            "`aiperf {}` stderr:\n{}",
            direct_args.join(" "),
            stderr_of(&direct)
        );
        assert_eq!(
            stdout_of(&forwarded),
            stdout_of(&direct),
            "`aiperf {}` must print the same help as `aiperf {}`",
            via_help.join(" "),
            direct_args.join(" ")
        );
    }
}

#[test]
fn relative_completion_output_reports_the_resolved_absolute_path() {
    let directory = tempfile::tempdir().expect("tempdir");
    let cwd = std::fs::canonicalize(directory.path()).expect("absolute cwd");
    let home = tempfile::tempdir().expect("home");
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["--install-completion", "--shell", "bash", "-o", "rel.bash"])
    .current_dir(&cwd)
    .env("HOME", home.path())
    .env_remove("USERPROFILE")
    .env_remove("ZSH")
    .env_remove("ZSH_CUSTOM")
    .output()
    .expect("spawn aiperf");
    assert_eq!(output.status.code(), Some(0), "{}", stderr_of(&output));
    let stdout = stdout_of(&output);
    let expected = cwd.join("rel.bash");
    assert!(
        stdout.contains(&format!(
            "Completion script installed to {}",
            expected.display()
        )),
        "confirmation must contain the resolved absolute path: {stdout}"
    );
    assert!(!stdout.contains("installed to rel.bash"), "{stdout}");
    assert!(expected.is_file());
}

#[test]
fn completion_root_options_work_before_the_install_flag() {
    let home = tempfile::tempdir().expect("home");
    let output_path = home.path().join("root-order.fish");
    let output = aiperf_in_home(
        &[
            "--shell",
            "fish",
            "--output",
            output_path.to_str().expect("UTF-8 output path"),
            "--install-completion",
        ],
        home.path(),
    );

    assert_eq!(output.status.code(), Some(0), "{}", stderr_of(&output));
    assert!(output_path.is_file());
}

#[test]
fn completion_scripts_cover_subcommand_flags() {
    for shell in ["bash", "zsh", "fish"] {
        let home = tempfile::tempdir().expect("tempdir");
        let output = aiperf_in_home(&["--install-completion", "--shell", shell], home.path());
        assert_eq!(
            output.status.code(),
            Some(0),
            "{shell}: {}",
            stderr_of(&output)
        );
        let installed = match shell {
            "bash" => home
                .path()
                .join(".local/share/bash-completion/completions/aiperf"),
            "zsh" => home.path().join(".zsh/completions/_cyclopts_aiperf"),
            _ => home.path().join(".config/fish/completions/aiperf.fish"),
        };
        let script = std::fs::read_to_string(&installed)
            .unwrap_or_else(|error| panic!("{shell} script at {}: {error}", installed.display()));
        assert!(
            stdout_of(&output).contains("✓ Completion script installed to"),
            "{shell} must confirm the install:\n{}",
            stdout_of(&output)
        );
        if shell == "zsh" {
            // zsh autoloads an fpath file under its basename, so the function
            // must match the installed `_cyclopts_aiperf` name.
            assert!(
                script.contains("_cyclopts_aiperf() {"),
                "the installed zsh script must define the autoloaded name:\n{script}"
            );
        }
        assert!(
            script.contains("concurrency"),
            "{shell} completion must complete profile flags:\n{}",
            &script[..script.len().min(600)]
        );
        assert!(script.contains("profile"), "{shell}:\n{script}");
        // The root flag itself completes, restricted to the three shells.
        assert!(
            script.contains("install-completion"),
            "{shell} completion must offer --install-completion:\n{script}"
        );
        // Nested leaves complete too.
        assert!(
            script.contains("list-runs"),
            "{shell} completion must complete `kube results list-runs`:\n{script}"
        );
        // The eval subcommand tree completes, down to nested subcommand
        // flags. (`eval dataset lock --harbor-dataset` is one level deeper
        // than clap_complete's fish generator emits flags for, so the
        // pinned flag belongs to a direct eval subcommand.)
        assert!(
            script.contains("regrade"),
            "{shell} completion must complete `eval regrade`:\n{script}"
        );
        assert!(
            script.contains("eligibility"),
            "{shell} completion must complete `eval eligibility`:\n{script}"
        );
        assert!(
            script.contains("tolerance"),
            "{shell} completion must complete `eval compare --tolerance`:\n{script}"
        );
    }
}

/// With no home directory the bash/zsh install cannot write the rc-file
/// loader, and the refusal must name that. It must not tell the caller to pass
/// `-o/--output`: they may already have, and `-o` moves the script, never the
/// rc file.
#[test]
fn install_completion_without_a_home_names_the_rc_file() {
    let directory = tempfile::tempdir().expect("tempdir");
    let script = directory.path().join("aiperf.bash");
    for (shell, requested) in [
        ("bash", true),
        ("bash", false),
        ("zsh", true),
        ("zsh", false),
    ] {
        let mut args = vec!["--install-completion", "--shell", shell];
        if requested {
            args.extend(["-o", script.to_str().expect("utf-8 temp path")]);
        }
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(args)
        .env("AIPERF_PYTHON", "this-python-does-not-exist")
        .env_remove("HOME")
        .env_remove("USERPROFILE")
        .env_remove("SHELL")
        .env_remove("ZSH")
        .env_remove("ZSH_CUSTOM")
        .env_remove("ZSH_VERSION")
        .env_remove("BASH_VERSION")
        .env_remove("FISH_VERSION")
        .output()
        .expect("spawn aiperf");
        assert_eq!(
            output.status.code(),
            Some(1),
            "{shell}: {}",
            stderr_of(&output)
        );
        let stderr = stderr_of(&output);
        assert!(
            stderr.contains("rc file") && stderr.contains("HOME"),
            "{shell} refusal must name the rc file and `HOME`:\n{stderr}"
        );
        assert!(
            !stderr.contains("pass `-o/--output`"),
            "{shell} must not repeat advice the caller already followed:\n{stderr}"
        );
        assert!(!stderr.contains("install for fish"), "{stderr}");
        assert!(!script.exists());
    }
}

#[test]
fn exit_codes_follow_the_documented_policy() {
    // 0: success, including help output and bare namespaces. `plugins` is not
    // a help path: the oracle's default view is the installed package table
    // (`cli_commands/plugins.py`), which also exits 0.
    #[allow(unused_mut)]
    let mut help_paths: Vec<&[&str]> = vec![
        &["--help"][..],
        &["config"][..],
        &["metrics"][..],
        &["plugins"][..],
        &["kube", "--help"][..],
    ];
    #[cfg(feature = "distributed")]
    help_paths.push(&["slurm"][..]);
    for args in help_paths {
        assert_eq!(
            aiperf(args).status.code(),
            Some(0),
            "`aiperf {}`",
            args.join(" ")
        );
    }
    // 2: usage errors — the command line itself is invalid, decided from
    // argv alone (unknown command/subcommand/option, bad arity or value,
    // rejected combination, clap parse error).
    for args in [
        &["definitely-unknown"][..],
        &["metrics", "nope"][..],
        &["plugins", "nope"][..],
        &["profile", "--definitely-not-a-flag"][..],
        // Hand-parsed leaves reject unknown options as usage errors too.
        &["kube", "shutdown", "--bogus"][..],
        &["config", "validate", "--bogus"][..],
        // Arity and value rejections on hand-parsed paths.
        &["compare", "one.json"][..],
        // `--install-completion` takes the keyword-only `--shell` the oracle
        // documents; a stray positional, a missing value, and a shell outside
        // bash/zsh/fish are all argv-alone rejections.
        &["--install-completion", "tcsh"][..],
        &["--install-completion", "--shell"][..],
        &["--install-completion", "--shell", "tcsh"][..],
        // `clap_complete` can also generate elvish and powershell scripts, but
        // the help text, the rejection message, and the completion tree's
        // `value_parser` all advertise exactly bash/zsh/fish, so the parser
        // accepts exactly those.
        &["--install-completion", "--shell", "elvish"][..],
        &["--install-completion", "--shell", "powershell"][..],
        // `service` is not a native command; naming it is a usage error.
        &["service"][..],
        // The remaining hand-parsed command parsers classify argv-alone
        // rejections the same way: unknown options, missing values, invalid
        // values, and missing required arguments or targets.
        &["chat", "--bogus"][..],
        &["chat"][..],
        &["analyze-trace"][..],
        &["analyze-trace", "in.json", "--block-size", "abc"][..],
        &["validate"][..],
        &["validate", "bogus-target"][..],
        &["synthesize"][..],
        &["synthesize", "bogus"][..],
        &["speed-bench-report"][..],
        &["speed-bench-report", "--bogus"][..],
        &["speed-bench-report", "--format", "yaml"][..],
        // A `--log-level` value outside the oracle `AIPerfLogLevel` set is an
        // argv-alone rejection.
        &["profile", "--log-level", "bogus"][..],
        // The cyclopts dotted map-flag spelling (`--labels.KEY VALUE`) is
        // rewritten before clap parses. A malformed spelling is decided from
        // argv alone, so every kube leaf that rewrites it answers the usage
        // code 2 — `kube sweep` must not propagate the rewrite error as the
        // runtime-failure 1 while `kube profile`/`kube generate` answer 2.
        &["kube", "sweep", "--labels.", "x"][..],
        &["kube", "sweep", "--labels.foo"][..],
        &["kube", "profile", "--labels.", "x"][..],
        &["kube", "generate", "--labels.", "x"][..],
        // `--workers 0` is rejected from argv alone on `kube preflight`.
        &["kube", "preflight", "--workers", "0"][..],
        // The profile surface's own argv-alone rejections — an invalid option
        // value and a rejected option combination — are the same usage class
        // the policy names. Each needs no file, environment, or cluster state: the
        // value came from argv and the refusal reads only argv.
        &["profile", "--request-rate", "-1"][..],
        &["profile", "--sweep-type", "bogus"][..],
        &["profile", "--warmup-arrival-pattern", "bogus"][..],
        &["profile", "--replay-engine", "bogus"][..],
        &["profile", "--scenario", "bogus"][..],
        &["profile", "--model", "auto", "--model", "foo"][..],
        &["profile", "--dry-run", "--transport", "http"][..],
        &["profile", "--no-content-server", "--content-server"][..],
        &[
            "profile",
            "--no-server-metrics",
            "--server-metrics",
            "http://x/metrics",
        ][..],
    ] {
        assert_eq!(
            aiperf(args).status.code(),
            Some(2),
            "`aiperf {}`",
            args.join(" ")
        );
    }
    // 1: runtime failure after argv parsing succeeds — these failures
    // require inspecting the filesystem, so they are not usage errors.
    for args in [
        &[
            "compare",
            "/definitely/not/a.json",
            "/definitely/not/b.json",
        ][..],
        &["analyze-trace", "/definitely/not/a.json"][..],
        &[
            "validate",
            "mooncake-trace",
            "--input",
            "/definitely/not/a.json",
        ][..],
    ] {
        assert_eq!(
            aiperf(args).status.code(),
            Some(1),
            "`aiperf {}`",
            args.join(" ")
        );
    }
    // 1: `--install-completion` with no `--shell` and no detectable shell is a
    // runtime failure — the argv was valid, the environment could not answer.
    let home = tempfile::tempdir().expect("tempdir");
    let output = aiperf_in_home(&["--install-completion"], home.path());
    assert_eq!(
        output.status.code(),
        Some(1),
        "`aiperf --install-completion` without a detectable shell: {}",
        stderr_of(&output)
    );
    assert!(
        stderr_of(&output).contains("Could not auto-detect shell"),
        "{}",
        stderr_of(&output)
    );
}

#[test]
fn bogus_log_level_names_the_valid_values() {
    // The rejection must tell the operator which values are valid,
    // matching the oracle's `AIPerfLogLevel` set.
    let output = aiperf(&["profile", "--log-level", "bogus"]);
    assert_eq!(output.status.code(), Some(2));
    let stderr = stderr_of(&output);
    assert!(
        stderr.contains("invalid value 'bogus'"),
        "names the rejected value:\n{stderr}"
    );
    for value in ["trace", "debug", "info", "warning", "error", "critical"] {
        assert!(stderr.contains(value), "lists `{value}`:\n{stderr}");
    }
}

/// The `--model auto` mixed-with-names rejection is classified by the surface
/// that authored the model list: an argv-authored list is a usage error (2),
/// while a Config-v2 document authoring the same mix is a runtime failure (1),
/// because deciding it requires reading the document.
///
/// Both cases assert the identical diagnostic, so the exit code is the only
/// difference — a bare exit-code assertion could not tell which path produced
/// it.
#[test]
fn profile_model_auto_mix_classifies_by_model_source() {
    const MESSAGE: &str = "--model auto cannot be combined with other model names";

    // argv-authored: the value came from the command line, so the rejection is
    // decided from argv alone.
    let argv_output = aiperf(&["profile", "--model", "auto", "--model", "foo"]);
    assert_eq!(
        argv_output.status.code(),
        Some(2),
        "an argv-authored mix must be a usage error: {}",
        stderr_of(&argv_output)
    );
    assert!(
        stderr_of(&argv_output).contains(MESSAGE),
        "argv-authored diagnostic: {}",
        stderr_of(&argv_output)
    );

    // document-authored: a Config-v2 document authors the same mix with no CLI
    // model override. Reading the document is required to see it, so it stays a
    // runtime failure even though the message is identical.
    let dir = tempfile::tempdir().expect("tempdir");
    let config = dir.path().join("run.yaml");
    std::fs::write(
        &config,
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 models: [auto, foo]\n\
\x20 tokenizer: {name: builtin}\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:9\", streaming: true}\n\
\x20 dataset: {type: synthetic, prompts: {isl: 8, osl: 4}}\n\
\x20 phases: {type: concurrency, requests: 1, concurrency: 1}\n",
    )
    .expect("write config");
    let document_output = aiperf(&[
        "profile",
        "--config",
        config.to_str().expect("UTF-8 config path"),
    ]);
    assert_eq!(
        document_output.status.code(),
        Some(1),
        "a document-authored mix must stay a runtime failure: {}",
        stderr_of(&document_output)
    );
    assert!(
        stderr_of(&document_output).contains(MESSAGE),
        "document-authored diagnostic: {}",
        stderr_of(&document_output)
    );
}

#[cfg(feature = "distributed")]
#[test]
fn bare_slurm_prints_its_namespace_help() {
    let output = aiperf(&["slurm"]);
    assert_eq!(output.status.code(), Some(0));
    let stdout = stdout_of(&output);
    assert!(stdout.contains("Usage: aiperf slurm <COMMAND>"), "{stdout}");
    assert!(stdout.contains("generate"), "{stdout}");

    let output = aiperf(&["slurm", "--help"]);
    assert_eq!(output.status.code(), Some(0));
    assert!(stdout_of(&output).contains("Usage: aiperf slurm"));
}

/// The native command paths whose help surface is gated below.
/// `analyze`/`plot` delegate to Python and are covered by their own harness.
const NATIVE_COMMANDS: &[&[&str]] = &[
    &["profile"],
    &["config"],
    &["config", "init"],
    &["config", "validate"],
    &["config", "expand"],
    &["cache"],
    &["graph"],
    &["kube"],
    &["eval"],
    &["eval", "run"],
    &["eval", "status"],
    &["eval", "dataset"],
    &["playback"],
    &["controller"],
    &["worker-group"],
    #[cfg(feature = "distributed")]
    &["slurm"],
    #[cfg(feature = "distributed")]
    &["slurm", "run"],
    #[cfg(all(feature = "distributed", unix))]
    &["slurm", "generate"],
    &["analyze-trace"],
    &["compare"],
    &["chat"],
    &["validate"],
    &["speed-bench-report"],
    &["synthesize"],
    &["metrics"],
    &["metrics", "list"],
    &["metrics", "describe"],
    &["plugins"],
    &["plugins", "list"],
];

/// Every native command — including the hidden internal roles — must answer
/// `-h` and `--help` on stdout with exit 0 and no side effects.
#[test]
fn every_command_answers_help_on_stdout_with_exit_zero() {
    for command in NATIVE_COMMANDS {
        for help_flag in ["-h", "--help"] {
            let cwd = tempfile::tempdir().expect("empty cwd");
            let mut argv: Vec<&str> = command.to_vec();
            argv.push(help_flag);
            let output = Command::new(crate::native_executable::binary(env!(
                "CARGO_BIN_EXE_aiperf"
            )))
            .args(&argv)
            .current_dir(cwd.path())
            .env("AIPERF_PYTHON", "this-python-does-not-exist")
            .output()
            .unwrap_or_else(|error| panic!("spawn aiperf {}: {error}", argv.join(" ")));
            let invocation = argv.join(" ");
            assert_eq!(
                output.status.code(),
                Some(0),
                "`aiperf {invocation}` must exit 0; stderr:\n{}",
                stderr_of(&output)
            );
            let stdout = stdout_of(&output);
            assert!(
                stdout.contains("Usage:"),
                "`aiperf {invocation}` must print usage on stdout; got:\n{stdout}"
            );
            let stderr = stderr_of(&output);
            assert!(
                !stderr.contains("ERROR") && !stderr.contains("panicked"),
                "`aiperf {invocation}` must have no side effects or panics; stderr:\n{stderr}"
            );
            assert!(
                cwd.path().read_dir().expect("read cwd").next().is_none(),
                "`aiperf {invocation}` must not write artifacts"
            );
        }
    }
}

/// A help flag wins over the JSON output selector on the same command line.
///
/// The CLI exit-codes reference requires every `-h`/`--help` to print
/// its help on stdout with exit 0 and no side effects, and the graph
/// namespace reports only an *argument-parse failure* as an
/// `aiperf.graph.error.v1` document. Consulting the `--output-format json`
/// selector before the clap error kind would answer a help request that
/// carried the selector with an error document — exit 0, no usage line, and
/// nothing the reader asked for.
/// The same selector must still produce the documented envelope for a real
/// parse failure, which is the other half of the contract.
#[test]
fn graph_help_wins_over_the_json_output_selector() {
    for leaf in ["", "validate", "explain", "visualize", "export-plan"] {
        for help_flag in ["-h", "--help"] {
            let mut cases = Vec::new();
            for selector in [
                &["--output-format", "json"][..],
                &["--output-format=json"][..],
            ] {
                let mut command = vec!["graph"];
                if !leaf.is_empty() {
                    command.push(leaf);
                }
                let mut help_first = command.clone();
                help_first.push(help_flag);
                help_first.extend_from_slice(selector);
                cases.push(help_first);
                // These two leaves accept the selector before help. The other
                // surfaces correctly fail parsing before reaching a later help.
                if matches!(leaf, "validate" | "explain") {
                    command.extend_from_slice(selector);
                    command.push(help_flag);
                    cases.push(command);
                }
            }
            for argv in cases {
                let invocation = argv.join(" ");
                let cwd = tempfile::tempdir().expect("empty graph help cwd");
                let output = Command::new(crate::native_executable::binary(env!(
                    "CARGO_BIN_EXE_aiperf"
                )))
                .args(&argv)
                .current_dir(cwd.path())
                .env("AIPERF_PYTHON", "this-python-does-not-exist")
                .output()
                .expect("spawn native graph help");
                assert!(output.stderr.is_empty(), "{invocation}: {output:?}");
                assert!(
                    cwd.path().read_dir().unwrap().next().is_none(),
                    "{invocation} wrote artifacts"
                );
                assert_eq!(
                    output.status.code(),
                    Some(0),
                    "`aiperf {invocation}` must exit 0; stderr:\n{}",
                    stderr_of(&output)
                );
                let stdout = stdout_of(&output);
                assert!(
                    stdout
                        .lines()
                        .any(|line| { line.starts_with(&format!("Usage: aiperf graph {leaf}")) }),
                    "`aiperf {invocation}` must print its own help; got:\n{stdout}"
                );
                // The `explain` long help legitimately names the
                // `aiperf.graph.error.v1` envelope in prose, so the token
                // itself is not a discriminator. The document is a JSON
                // object on stdout; help never is.
                assert!(
                    !stdout.trim_start().starts_with('{'),
                    "`aiperf {invocation}` must not print an error document before help: {stdout}"
                );
            }
        }
    }

    // A genuine parse failure still owes the machine-readable envelope, in
    // both spellings of the selector. `requested_json` has a separated arm and
    // an `=` arm; every `--output-format=json` row above is a help invocation,
    // and a help request short-circuits the JSON arm before either arm is
    // consulted, so only a genuine parse error pins the `=` arm. Without this
    // row, deleting that arm would leave the suite green while a real usage
    // error lost its documented envelope.
    for selector in [
        &["--output-format", "json"][..],
        &["--output-format=json"][..],
    ] {
        let mut argv = vec!["graph", "validate"];
        argv.extend_from_slice(selector);
        argv.push("--definitely-not-a-flag");
        let invocation = argv.join(" ");
        let output = aiperf(&argv);
        assert_eq!(
            output.status.code(),
            Some(2),
            "`aiperf {invocation}` must exit 2; stderr:\n{}",
            stderr_of(&output)
        );
        let document: serde_json::Value = match serde_json::from_slice(&output.stdout) {
            Ok(document) => document,
            Err(error) => panic!("`aiperf {invocation}` must emit one JSON document: {error}"),
        };
        assert_eq!(
            document["schema_version"], "aiperf.graph.error.v1",
            "`aiperf {invocation}` envelope: {document}"
        );
        assert_eq!(
            document["code"], "invalid-arguments",
            "`aiperf {invocation}` envelope: {document}"
        );
    }
}

/// The help-text regression gate: every option line in every
/// command's `--help` output must carry a description, either inline
/// (short-help layout and the hand-written helps) or as a deeper-indented
/// following line (clap long-help layout).
#[test]
fn every_visible_option_of_every_command_has_a_description() {
    for command in NATIVE_COMMANDS {
        let mut argv: Vec<&str> = command.to_vec();
        argv.push("--help");
        let output = aiperf(&argv);
        let invocation = argv.join(" ");
        assert_eq!(output.status.code(), Some(0), "`aiperf {invocation}`");
        let stdout = stdout_of(&output);
        let lines: Vec<&str> = stdout.lines().collect();
        let mut undocumented = Vec::new();
        for (i, line) in lines.iter().enumerate() {
            if is_flag_line(line) && !flag_line_is_documented(&lines, i) {
                undocumented.push(line.trim());
            }
        }
        assert!(
            undocumented.is_empty(),
            "`aiperf {invocation}` lists options without descriptions: {undocumented:?}"
        );
    }
}

/// `--record-processors` remains accepted and ignored.
/// Processor threads exist, but their count is selected by the native runtime,
/// not this option.
#[test]
fn record_processors_help_states_it_is_accepted_and_ignored() {
    let command = &["profile"][..];
    let mut argv = command.to_vec();
    argv.push("--help");
    let invocation = argv.join(" ");
    let output = aiperf(&argv);
    assert_eq!(output.status.code(), Some(0), "`aiperf {invocation}`");
    // clap may wrap a long description across lines, so compare on a
    // whitespace-collapsed view of the whole help surface.
    let stdout = stdout_of(&output);
    let collapsed = stdout.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        collapsed.contains("--record-processors"),
        "`aiperf {invocation}` must list --record-processors:\n{stdout}"
    );
    assert!(
        collapsed.contains("Accepted and ignored"),
        "`aiperf {invocation}` must state that the option is accepted and ignored:\n{stdout}"
    );
    assert!(
        collapsed.contains("thread count is selected by the native runtime"),
        "`aiperf {invocation}` must describe native thread-count ownership:\n{stdout}"
    );
    assert!(
        !collapsed.contains("has no separate record-processor service"),
        "`aiperf {invocation}` must not deny the processor topology:\n{stdout}"
    );
    assert!(
        collapsed.contains("has no effect"),
        "`aiperf {invocation}` must state the value has no effect:\n{stdout}"
    );
    assert!(
        !collapsed.contains("parallel metric computation"),
        "`aiperf {invocation}` must not promise parallel metric computation:\n{stdout}"
    );
}

/// A line introducing an option: `--flag` or `-x, --flag`.
fn is_flag_line(line: &str) -> bool {
    let trimmed = line.trim_start();
    if trimmed.starts_with("--") {
        return trimmed
            .chars()
            .nth(2)
            .is_some_and(|c| c.is_ascii_alphabetic());
    }
    trimmed.len() > 4
        && trimmed.starts_with('-')
        && trimmed.as_bytes()[1].is_ascii_alphabetic()
        && trimmed[2..].starts_with(", --")
}

/// The flag line's remainder after the flag name and its value
/// placeholders: non-empty means an inline description.
fn has_inline_description(line: &str) -> bool {
    let trimmed = line.trim_start();
    let trimmed = match trimmed.find(", --") {
        Some(pos) => &trimmed[pos + 2..],
        None => trimmed,
    };
    let mut rest = trimmed.trim_start_matches('-');
    let name_len = rest
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '-' || c == '_'))
        .unwrap_or(rest.len());
    rest = &rest[name_len..];
    // Consume value placeholders: `<...>`, `[...]`, `=VALUE`.
    loop {
        let skipped = rest.trim_start_matches(' ');
        if skipped.starts_with('<') {
            match skipped.find('>') {
                Some(end) => rest = &skipped[end + 1..],
                None => return true,
            }
        } else if skipped.starts_with('[') {
            match skipped.find(']') {
                Some(end) => rest = &skipped[end + 1..],
                None => return true,
            }
        } else if let Some(after) = skipped.strip_prefix('=') {
            rest = after;
        } else {
            rest = skipped;
            break;
        }
    }
    let remainder = rest.trim();
    !remainder.is_empty() && remainder != "..."
}

fn flag_line_is_documented(lines: &[&str], index: usize) -> bool {
    if has_inline_description(lines[index]) {
        return true;
    }
    // clap long-help layout: the description is the next non-empty line,
    // indented deeper than the option column.
    lines[index + 1..]
        .iter()
        .find(|line| !line.trim().is_empty())
        .map(|next| next.starts_with("          ") && !is_flag_line(next))
        .unwrap_or(false)
}

/// `--dataset-sampling-strategy` help must name every spelling
/// `GraphSamplingStrategy::parse` accepts.
///
/// The help is hand-written next to the accepted set, and
/// `make generate-cli-docs --check` compares the committed doc against the
/// current help, so both drift identically and no check catches a dropped
/// `shuffle`, the same defect class as an eval `--ak` help that
/// under-reports its key list. This pins the *rendered* help to the
/// single-source accepted list, so adding or removing a spelling fails here
/// until the help is updated.
///
/// The assertion is scoped to the option's own help block, not the whole
/// `profile --help` surface: `random` and `sequential` also occur in unrelated
/// help (`--fixed-schedule*` registry-applicability lines), so a whole-surface
/// `contains` would keep passing with a spelling missing from *this*
/// option's description.
#[test]
fn accepted_wire_spellings_are_listed_in_the_profile_help() {
    let output = aiperf(&["profile", "--help"]);
    assert_eq!(output.status.code(), Some(0), "`aiperf profile --help`");
    let stdout = stdout_of(&output);

    // The option's block runs from its own line to the next option line.
    let lines: Vec<&str> = stdout.lines().collect();
    let start = lines
        .iter()
        .position(|line| line.contains("--dataset-sampling-strategy"))
        .unwrap_or_else(|| {
            panic!("`aiperf profile --help` must list --dataset-sampling-strategy:\n{stdout}")
        });
    let end = lines[start + 1..]
        .iter()
        .copied()
        .position(is_flag_line)
        .map_or(lines.len(), |offset| start + 1 + offset);
    // clap may wrap a long description across lines, so compare on a
    // whitespace-collapsed view of just this option's block.
    let block = lines[start..end]
        .join(" ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");

    for spelling in aiperf_workloads::graph::tstar::GraphSamplingStrategy::ACCEPTED_WIRE_SPELLINGS {
        assert!(
            block.contains(spelling),
            "the --dataset-sampling-strategy help must name {spelling:?}: {block}"
        );
    }
}

/// The native forward proxy is a Config-v2 authoring surface
/// (`benchmark.endpoint.proxy` / `benchmark.endpoint.proxy_from_env`), not a
/// CLI flag and not an ambient-only switch: the run consumes an authored proxy
/// URL and never starts a proxy of its own. The Python controller's ZMQ
/// `ProxyManager` lifecycle has no native CLI twin, so `profile` must reject a
/// `--proxy` argument instead of accepting it and silently doing nothing.
#[test]
fn endpoint_proxy_is_config_v2_only_and_has_no_cli_flag() {
    let help = aiperf(&["profile", "--help"]);
    assert_eq!(help.status.code(), Some(0), "`aiperf profile --help`");
    let stdout = stdout_of(&help);
    assert!(
        !stdout.contains("--proxy"),
        "`profile` must not advertise a --proxy flag; the surface is \
         Config-v2 endpoint.proxy:\n{stdout}"
    );

    let refused = aiperf(&[
        "profile",
        "--proxy",
        "http://127.0.0.1:3128",
        "--model",
        "m",
        "--url",
        "http://127.0.0.1:8000",
    ]);
    assert_eq!(
        refused.status.code(),
        Some(2),
        "an unknown --proxy argument must be a usage error:\n{}",
        stderr_of(&refused)
    );
    let stderr = stderr_of(&refused);
    assert!(
        stderr.contains("unexpected argument '--proxy'"),
        "the refusal must name the rejected flag: {stderr}"
    );
}

/// Assert `stdout` is exactly the one-line version report: the package
/// version, plus the git revision the build script bakes in outside a bare
/// package build.
fn assert_version_report(stdout: &str, args: &[&str]) {
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(
        lines.len(),
        1,
        "`aiperf {}` must print exactly one line: {stdout:?}",
        args.join(" ")
    );
    assert!(
        lines[0].starts_with(env!("CARGO_PKG_VERSION")),
        "`aiperf {}` must print the package version: {stdout:?}",
        args.join(" ")
    );
}

/// The oracle's cyclopts root app intercepts its version flag anywhere in the
/// token stream, not only as the first token (`cyclopts/core.py:1679-1686` at
/// the pinned `cyclopts>=4,<5`), so every argv below prints the version and
/// exits 0 instead of reporting an unknown command or an unknown option.
///
/// Measured against the pinned oracle (`aiperf 0.13.0`, cyclopts 4.23.2):
/// `aiperf extra --version`, `aiperf profile --version`,
/// `aiperf profile --model foo --version`, `aiperf profile -- --version`, and
/// `aiperf help --version` each print `0.13.0` on stdout with exit 0 and an
/// empty stderr. `aiperf --install-completion bash --version` is intercepted
/// too, but prints cyclopts' own `4.23.2` there (the nested-app version
/// fallback defect); the native frontend prints AIPerf's
/// version. `-V` is the documented native alias for the same flag
/// (the CLI options reference), so it follows the same rule even though the oracle
/// registers only `--version`.
#[test]
fn version_flag_is_answered_anywhere_in_argv() {
    for args in [
        &["--version"][..],
        &["-V"][..],
        &["extra", "--version"][..],
        &["extra", "-V"][..],
        &["--version", "extra"][..],
        &["profile", "--version"][..],
        &["profile", "--model", "foo", "--version"][..],
        &["profile", "--", "--version"][..],
        // The help scan stops at `--` while the version scan does not, so a
        // help token behind the delimiter does not suppress the version
        // (measured on the pinned oracle: `profile -- --version --help` and
        // `-- --help --version` both print the version).
        &["profile", "--", "--version", "--help"][..],
        &["profile", "--version", "--", "--help"][..],
        &["--", "--help", "--version"][..],
        &["help", "--version"][..],
        &["--install-completion", "bash", "--version"][..],
        // A nested leaf answers the root version flag too. The oracle's
        // nested app prints cyclopts' own version here instead of AIPerf's
        // (its `App.version` fallback resolves the constructing package);
        // that is an oracle defect, not a surface to copy.
        &["config", "validate", "--version"][..],
    ] {
        let output = aiperf(args);
        assert_eq!(
            output.status.code(),
            Some(0),
            "`aiperf {}` must exit 0, stderr:\n{}",
            args.join(" "),
            stderr_of(&output)
        );
        assert!(
            output.stderr.is_empty(),
            "`aiperf {}` must not write stderr:\n{}",
            args.join(" "),
            stderr_of(&output)
        );
        assert_version_report(&stdout_of(&output), args);
    }
}

/// Only the exact flag tokens are intercepted: cyclopts tests membership of
/// the whole token, so `--version=1` and `--Version` stay ordinary invalid
/// argv and never print the version.
#[test]
fn version_lookalikes_are_not_intercepted() {
    for args in [
        &["--version=1"][..],
        &["--Version"][..],
        &["profile", "--version=1"][..],
    ] {
        let output = aiperf(args);
        assert_ne!(
            output.status.code(),
            Some(0),
            "`aiperf {}` must not succeed:\n{}",
            args.join(" "),
            stdout_of(&output)
        );
        assert!(
            !stdout_of(&output).starts_with(env!("CARGO_PKG_VERSION")),
            "`aiperf {}` must not print the version:\n{}",
            args.join(" "),
            stdout_of(&output)
        );
    }
}

/// Help wins over the version flag, as it does in the oracle: cyclopts checks
/// for a help flag first and removes every help and version flag when one is
/// present anywhere (`cyclopts/core.py:1663-1678`). Measured on the pinned
/// oracle, `aiperf --version --help`, `aiperf --help --version`,
/// `aiperf -h --version`, `aiperf profile --version --help`, and
/// `aiperf profile --help --version` all print help with exit 0.
#[test]
fn help_takes_priority_over_the_version_flag() {
    for (args, root_help) in [
        (&["--version", "--help"][..], true),
        (&["--help", "--version"][..], true),
        (&["-h", "--version"][..], true),
        (&["profile", "--version", "--help"][..], false),
        (&["profile", "--help", "--version"][..], false),
    ] {
        let output = aiperf(args);
        assert_eq!(
            output.status.code(),
            Some(0),
            "`aiperf {}` must exit 0, stderr:\n{}",
            args.join(" "),
            stderr_of(&output)
        );
        let stdout = stdout_of(&output);
        assert!(
            stdout.contains("Usage:"),
            "`aiperf {}` must print help:\n{stdout}",
            args.join(" ")
        );
        if root_help {
            assert!(
                stdout.contains("Usage: aiperf <COMMAND>"),
                "`aiperf {}` must print the root help:\n{stdout}",
                args.join(" ")
            );
        } else {
            assert!(
                stdout.contains("profile"),
                "`aiperf {}` must print the profile help:\n{stdout}",
                args.join(" ")
            );
        }
        assert!(
            !stdout.trim_end().starts_with(env!("CARGO_PKG_VERSION")),
            "`aiperf {}` must not print the version:\n{stdout}",
            args.join(" ")
        );
    }
}

/// Every bare command namespace prints its help on stdout and exits 0.
///
/// The CLI exit-codes reference states the rule for the whole command
/// surface: exit `0` covers "a bare command namespace … printing its help.
/// Help always prints to stdout with no side effects." Seven namespaces already
/// follow it, so a namespace whose parser answers a missing subcommand with a
/// usage error breaks the rule for its own subtree — and inconsistently, since
/// bare `aiperf kube` and `aiperf kube eval` must both exit 0.
#[test]
fn bare_namespaces_print_help_on_stdout_with_exit_zero() {
    #[allow(unused_mut)]
    let mut namespaces: Vec<&[&str]> = vec![
        // The namespaces that already conform, pinned so the rule stays whole.
        &["config"][..],
        &["metrics"][..],
        &["kube"][..],
        &["eval"][..],
        // The namespaces that answered a bare invocation with a usage error.
        &["graph"][..],
        &["cache"][..],
        &["playback"][..],
        &["eval", "dataset"][..],
    ];
    #[cfg(feature = "eval-kubernetes")]
    namespaces.extend([&["kube", "eval"][..], &["kube", "eval", "inputs"][..]]);
    #[cfg(feature = "distributed")]
    namespaces.push(&["slurm"][..]);
    for namespace in namespaces {
        let output = aiperf(namespace);
        let invocation = format!("aiperf {}", namespace.join(" "));
        assert_eq!(
            output.status.code(),
            Some(0),
            "`{invocation}` must exit 0; stderr:\n{}",
            stderr_of(&output)
        );
        let stdout = stdout_of(&output);
        assert!(
            stdout.contains("Usage:"),
            "`{invocation}` must print usage on stdout; got:\n{stdout}"
        );
        let stderr = stderr_of(&output);
        assert!(
            !stderr.contains("Usage:") && !stderr.contains("error:"),
            "`{invocation}` must not print its help or a usage error on stderr; got:\n{stderr}"
        );
    }
}

/// Reduced eval+kube binaries refuse both public Kubernetes eval entry points
/// before provider admission, with the setting and enabling feature named.
#[cfg(all(feature = "eval", feature = "kube", not(feature = "eval-kubernetes")))]
#[test]
fn kubernetes_eval_commands_refuse_a_reduced_build_before_provider_admission() {
    let unavailable = aiperf(&["kube", "eval"]);
    assert!(!unavailable.status.success());
    let stderr = stderr_of(&unavailable);
    assert!(
        stderr.contains("'kube eval' is not available in this build")
            && stderr.contains("`eval-kubernetes` feature"),
        "{stderr}"
    );

    let root = tempfile::tempdir().expect("reduced eval fixture");
    let config = root.path().join("kubernetes.yaml");
    std::fs::write(
        &config,
        r#"schema: aiperf.eval/2
dataset:
  kind: local
  path: task
endpoint_profiles:
  model:
    urls: [http://127.0.0.1:8000/v1]
    model: test
    streaming: true
agent:
  kind: native
  preset: aiperf-shell-v1
  limits:
    wall_time_seconds: 60.0
  sampling: {temperature: 0.0, max_output_tokens: 64}
sandbox:
  backend: kubernetes
  verify: in_place
  verifier_egress: authored
  kubernetes:
    context: explicit-context
    namespace: eval-proof
    prepared_images: prepared.json
    helper:
      image:
        schema: aiperf.eval.registry-image/1
        repository: registry.example/eval/helper
        manifest_digest: sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
        config_digest: sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
        platform: {os: linux, architecture: amd64}
      binary_sha256: cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
"#,
    )
    .expect("write Kubernetes eval configuration");
    let config = config.to_str().expect("UTF-8 config path");
    let output = root.path().join("output");
    let output_dir = output.to_str().expect("UTF-8 output path");
    let disabled = aiperf(&["eval", "run", config, "--output", output_dir]);
    assert!(!disabled.status.success());
    assert!(!output.exists(), "refusal created {}", output.display());
    let stderr = stderr_of(&disabled);
    assert!(
        stderr.contains(
            "sandbox.backend: kubernetes requires a binary built with --features eval-kubernetes"
        ),
        "{stderr}"
    );
    assert!(
        !stderr.contains("reading prepared registry images")
            && !stderr.contains("not admitted on the Kubernetes task provider"),
        "{stderr}"
    );
}

/// A help request on a delegated Python utility never requires the package.
///
/// The CLI exit-codes reference gives every `-h`/`--help` exit `0` on
/// stdout. `analyze` and `plot` are Python delegations, and the preflight that
/// turns a missing package into an actionable install error ran before the help
/// flag was considered, so a machine without the optional Python extra answered
/// `aiperf analyze --help` with exit 1 and an install error instead of help.
#[test]
fn delegated_utility_help_does_not_require_the_python_package() {
    for command in ["analyze", "plot"] {
        for help_flag in ["-h", "--help"] {
            let output = aiperf(&[command, help_flag]);
            let invocation = format!("aiperf {command} {help_flag}");
            assert_eq!(
                output.status.code(),
                Some(0),
                "`{invocation}` must exit 0 without the Python package; stderr:\n{}",
                stderr_of(&output)
            );
            let stdout = stdout_of(&output);
            assert!(
                stdout.contains("Usage:") && stdout.contains(command),
                "`{invocation}` must print its usage on stdout; got:\n{stdout}"
            );
        }
    }
    // The install refusal still names the remedy for a real invocation.
    let output = aiperf(&["analyze", "swim-lane"]);
    assert_eq!(
        output.status.code(),
        Some(1),
        "a real `analyze` invocation without the package stays a runtime failure"
    );
    assert!(
        stderr_of(&output).contains("AIPERF_PYTHON"),
        "the refusal keeps its actionable remedy:\n{}",
        stderr_of(&output)
    );
}

/// A help token behind the end-of-options delimiter is a literal operand, so
/// the delegated utilities keep the failure a real invocation produces.
///
/// The help interception above scans argv for `-h`/`--help`, and it ignored the
/// delimiter: `aiperf analyze swim-lane -- --help` answered with help and exit
/// 0 instead of the exit-1 install refusal `aiperf analyze swim-lane` produces.
/// Every other help scan in the frontend stops at the first `--`
/// (`dispatch::help_requested`, `plugins::help_requested`), and the pinned
/// oracle agrees (`aiperf profile -- --version --help` prints the version).
#[test]
fn delegated_utility_help_after_the_delimiter_keeps_the_failure() {
    for args in [
        &["analyze", "--", "--help"][..],
        &["analyze", "--", "-h"][..],
        &["analyze", "swim-lane", "--", "--help"][..],
        &["plot", "--", "--help"][..],
        &["plot", "timeline", "--", "--help"][..],
    ] {
        let output = aiperf(args);
        let invocation = format!("aiperf {}", args.join(" "));
        assert_eq!(
            output.status.code(),
            Some(1),
            "`{invocation}` must keep the delegation failure; stdout:\n{}\nstderr:\n{}",
            stdout_of(&output),
            stderr_of(&output)
        );
        assert!(
            stderr_of(&output).contains("AIPERF_PYTHON"),
            "`{invocation}` must keep the actionable remedy:\n{}",
            stderr_of(&output)
        );
    }
}

/// `aiperf kube results -- --help` binds `--help` as the literal `job`
/// operand, and is not intercepted as a help request.
///
/// `results` declares a positional `job`
/// (the binary's `canonical_options` kube leaves), so a help
/// token behind the `--` delimiter is that operand's value: the download
/// surface accepts it and the run proceeds to job-id validation. The
/// assertions are hermetic — `--namespace` short-circuits namespace
/// resolution, so nothing reads the ambient kubeconfig or contacts a cluster —
/// and they fail if the token is intercepted instead (help on stdout, exit 0)
/// or rejected at parse time (exit 2 "unexpected argument").
#[test]
fn kube_results_help_after_the_delimiter_binds_as_the_job_operand() {
    for (args, operand) in [
        (
            &["kube", "results", "--namespace", "bench", "--", "--help"][..],
            "--help",
        ),
        (
            &["kube", "results", "--namespace", "bench", "--", "-h"][..],
            "-h",
        ),
    ] {
        let output = aiperf(args);
        let invocation = format!("aiperf {}", args.join(" "));
        // The literal operand reaches the runtime job-id validation, which
        // rejects a value that is not a DNS label. A help request would have
        // printed help and exited 0; a rejected positional would have exited 2.
        assert_eq!(
            output.status.code(),
            Some(1),
            "`{invocation}` must run with `{operand}` as the job operand; stdout:\n{}\nstderr:\n{}",
            stdout_of(&output),
            stderr_of(&output)
        );
        assert!(
            stderr_of(&output).contains("invalid Kubernetes result target"),
            "`{invocation}` must fail on the `{operand}` job id, not on parsing:\n{}",
            stderr_of(&output)
        );
        assert!(
            !stdout_of(&output).contains("Usage:"),
            "`{invocation}` must not print help on stdout:\n{}",
            stdout_of(&output)
        );
    }
}

/// The same binding, proved independently by clap's own conflict rule: the
/// positional `job` and `--job-id` name one operand, so a help token behind
/// the delimiter that fills `job` conflicts with an explicit `--job-id`.
///
/// This is cluster-free and kubeconfig-free — the conflict is decided by the
/// parser before any runtime resolution — and it cannot pass if the help token
/// is intercepted or left unbound.
#[test]
fn kube_results_help_after_the_delimiter_fills_the_positional_slot() {
    for args in [
        &["kube", "results", "--job-id", "bench", "--", "--help"][..],
        &["kube", "results", "--job-id", "bench", "--", "-h"][..],
    ] {
        let output = aiperf(args);
        let invocation = format!("aiperf {}", args.join(" "));
        assert_eq!(
            output.status.code(),
            Some(2),
            "`{invocation}` must report the operand conflict; stdout:\n{}",
            stdout_of(&output)
        );
        let stderr = stderr_of(&output);
        assert!(
            stderr.contains("--job-id") && stderr.contains("cannot be used with"),
            "`{invocation}` must name the conflicting operand:\n{stderr}"
        );
        assert!(
            !stdout_of(&output).contains("Usage:"),
            "`{invocation}` must not print help on stdout:\n{}",
            stdout_of(&output)
        );
    }
}

/// `aiperf kube results --help` lists the `list-runs` leaf it dispatches.
///
/// `aiperf::kube` routes `results list-runs`, but the help
/// came from the download option fragment alone, so the only way to discover a
/// working leaf was to read the source.
#[test]
fn kube_results_help_lists_the_list_runs_leaf() {
    let output = aiperf(&["kube", "results", "--help"]);
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr:\n{}",
        stderr_of(&output)
    );
    let stdout = stdout_of(&output);
    assert!(
        stdout.contains("list-runs"),
        "`aiperf kube results --help` must name its `list-runs` leaf:\n{stdout}"
    );
    assert!(
        stdout.contains("--job-id") || stdout.contains("--output"),
        "the download options must stay documented:\n{stdout}"
    );
}
